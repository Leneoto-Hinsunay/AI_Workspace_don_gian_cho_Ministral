#!/usr/bin/env python3
"""Ministral local desktop launcher.

Run from the project root:
    source .venv/bin/activate
    python launch.py

The UI owns presentation and persistence. Model and Weaviate failures are
reported without silently changing to a remote service or executing commands
on the host.
"""
from __future__ import annotations

import base64
import mimetypes
import os
import queue
import json
import re
import uuid
import threading
import tkinter as tk
from datetime import datetime, timezone
from pathlib import Path
from tkinter import filedialog, messagebox
from tkinter.scrolledtext import ScrolledText
import tomllib

import torch
import weaviate
from weaviate.classes.config import Property, DataType
from weaviate.classes.init import AdditionalConfig, Timeout
from transformers import Mistral3ForConditionalGeneration, MistralCommonBackend


PROJECT_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = PROJECT_ROOT / "config" / "agent.toml"


def load_config() -> dict:
    if not CONFIG_PATH.is_file():
        raise FileNotFoundError(f"Không tìm thấy cấu hình: {CONFIG_PATH}")
    with CONFIG_PATH.open("rb") as stream:
        return tomllib.load(stream)


def resolve_path(value: str) -> Path:
    """Giải đường dẫn trong config.

    Hỗ trợ đường dẫn tuyệt đối, ~ và $BIEN. Đường dẫn tương đối được thử theo thứ tự:
    thư mục project, rồi thư mục CHA của project. Nhờ vậy model/weaviate đã bỏ ra
    ngoài project (ví dụ ../Ministral-3-3B) vẫn tìm thấy mà không cần sửa config.
    """
    expanded = Path(os.path.expandvars(os.path.expanduser(str(value))))
    if expanded.is_absolute():
        return expanded.resolve()
    candidates = [PROJECT_ROOT / expanded, PROJECT_ROOT.parent / expanded]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return candidates[0].resolve()


CONFIG = load_config()
APP = CONFIG.get("app", {})
MODEL_CFG = CONFIG.get("model", {})
MEMORY_CFG = CONFIG.get("memory", {})
STATE_CFG = CONFIG.get("state", {})
UI_CFG = CONFIG.get("ui", {})

MODEL_PATH = resolve_path(MODEL_CFG.get("path", "Ministral-3-3B"))
STATE_DIR = (PROJECT_ROOT / STATE_CFG.get("directory", "state")).resolve()
MAX_CHECKPOINTS = int(STATE_CFG.get("max_checkpoints", 50))  # 0 = không giới hạn


def locate_system_prompt() -> Path:
    configured = APP.get("system_prompt")
    if not configured:
        return MODEL_PATH / "SYSTEM_PROMPT.txt"
    path = resolve_path(configured)
    if not path.is_file():
        # Model đã được chuyển đi chỗ khác: tìm file cùng tên ngay trong thư mục model.
        alternative = MODEL_PATH / Path(str(configured)).name
        if alternative.is_file():
            return alternative
    return path


SYSTEM_PROMPT_PATH = locate_system_prompt()
IMAGE_ONLY_TEXT = "(Đã gửi ảnh)"
MAX_NEW_TOKENS = int(MODEL_CFG.get("max_new_tokens", 512))
TEMPERATURE = float(MODEL_CFG.get("temperature", 0.7))
TOP_P = float(MODEL_CFG.get("top_p", 0.9))
DEVICE = str(MODEL_CFG.get("device", "cpu"))
DTYPE_NAME = str(MODEL_CFG.get("dtype", "bfloat16")).lower()
DTYPE = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}.get(DTYPE_NAME)
if DTYPE is None:
    raise ValueError(f"Kiểu dữ liệu không hỗ trợ: {DTYPE_NAME}")

STATE_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# JSON / JSONL state (no SQL database)
# ---------------------------------------------------------------------------
SESSIONS_DIR = STATE_DIR / "sessions"
AGENT_STATE_PATH = STATE_DIR / "agent.json"
SESSIONS_DIR.mkdir(parents=True, exist_ok=True)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_write_json(path: Path, payload: dict) -> None:
    """Write JSON atomically so an interrupted save won't corrupt the old file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def read_json(path: Path, fallback: dict | None = None) -> dict:
    if not path.is_file():
        return {} if fallback is None else fallback
    try:
        with path.open("r", encoding="utf-8") as stream:
            value = json.load(stream)
        return value if isinstance(value, dict) else ({} if fallback is None else fallback)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"[State] Không đọc được {path}: {exc}")
        return {} if fallback is None else fallback


def image_to_data_uri(path: str) -> str:
    mime_type, _ = mimetypes.guess_type(path)
    if not mime_type or not mime_type.startswith("image/"):
        raise ValueError("Không xác định được định dạng ảnh.")
    with open(path, "rb") as stream:
        encoded = base64.b64encode(stream.read()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def write_agent_state(session_id: str) -> None:
    atomic_write_json(AGENT_STATE_PATH, {
        "version": 1,
        "active_session": session_id,
        "updated_at": utc_now(),
    })


def create_session(title: str = "Cuộc trò chuyện mới") -> tuple[str, Path]:
    session_id = uuid.uuid4().hex
    session_dir = SESSIONS_DIR / session_id
    (session_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    stamp = utc_now()
    atomic_write_json(session_dir / "session.json", {
        "version": 1,
        "id": session_id,
        "title": title,
        "created_at": stamp,
        "updated_at": stamp,
        "message_count": 0,
    })
    (session_dir / "messages.jsonl").touch(exist_ok=True)
    write_agent_state(session_id)
    return session_id, session_dir


def open_active_session() -> tuple[str, Path]:
    state = read_json(AGENT_STATE_PATH)
    session_id = str(state.get("active_session", "")).strip()
    if session_id:
        # UUID hex only: don't allow a state file to redirect writes outside sessions/.
        if re.fullmatch(r"[0-9a-f]{32}", session_id):
            session_dir = SESSIONS_DIR / session_id
            if (session_dir / "session.json").is_file():
                return session_id, session_dir
    return create_session()


SESSION_ID, SESSION_DIR = open_active_session()
MESSAGES_PATH = SESSION_DIR / "messages.jsonl"


def load_history(session_id: str) -> list[dict]:
    session_dir = SESSIONS_DIR / session_id
    messages_path = session_dir / "messages.jsonl"
    if not messages_path.is_file():
        return []

    history: list[dict] = []
    with messages_path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                print(f"[State] Bỏ qua JSONL lỗi tại dòng {line_number}: {messages_path}")
                continue

            role = item.get("role")
            content = str(item.get("content", ""))
            if role not in ("user", "assistant"):
                continue

            parts = [{"type": "text", "text": content}]
            image_path = item.get("image_path")
            if role == "user" and image_path:
                try:
                    image_file = Path(str(image_path))
                    if image_file.is_file():
                        parts.append({
                            "type": "image_url",
                            "image_url": {"url": image_to_data_uri(str(image_file))},
                        })
                except (OSError, ValueError) as exc:
                    print(f"[State] Không khôi phục được ảnh {image_path}: {exc}")
            history.append({"role": role, "content": parts})
    return drop_unanswered_turns(history)


def drop_unanswered_turns(history: list[dict]) -> list[dict]:
    """Giữ lịch sử xen kẽ user/assistant.

    Một lượt user chưa có câu trả lời (model lỗi, hoặc tắt app giữa chừng) sẽ tạo ra
    hai tin user liền nhau ở lượt sau. Lượt user lặp liền kề chỉ giữ bản mới nhất,
    lượt user cuối cùng chưa được trả lời thì bỏ.
    """
    cleaned: list[dict] = []
    for item in history:
        if cleaned and item["role"] == "user" and cleaned[-1]["role"] == "user":
            cleaned[-1] = item
        else:
            cleaned.append(item)
    if cleaned and cleaned[-1]["role"] == "user":
        cleaned.pop()
    return cleaned


def persist_message(role: str, content: str, image_path: str | None = None) -> None:
    if role not in ("user", "assistant"):
        raise ValueError(f"Vai trò không hợp lệ: {role}")

    stamp = utc_now()
    record = {
        "role": role,
        "content": content,
        "image_path": image_path,
        "created_at": stamp,
    }
    MESSAGES_PATH.parent.mkdir(parents=True, exist_ok=True)
    with MESSAGES_PATH.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())

    metadata = read_json(SESSION_DIR / "session.json")
    metadata["updated_at"] = stamp
    metadata["message_count"] = int(metadata.get("message_count", 0)) + 1
    atomic_write_json(SESSION_DIR / "session.json", metadata)


def _checkpoint_files(checkpoint_dir: Path) -> list[Path]:
    numbered = []
    for path in checkpoint_dir.glob("checkpoint_*.json"):
        match = re.fullmatch(r"checkpoint_(\d+)", path.stem)
        if match:
            numbered.append((int(match.group(1)), path))
    return [path for _, path in sorted(numbered)]


def _strip_images(content):
    """Ảnh được lưu dưới dạng data URI base64; không chép vào từng checkpoint."""
    if not isinstance(content, list):
        return content
    return [
        {"type": "text", "text": "[ảnh đã lược khỏi checkpoint]"}
        if isinstance(part, dict) and part.get("type") == "image_url" else part
        for part in content
    ]


def create_checkpoint(label: str = "Tự động lưu") -> Path:
    checkpoint_dir = SESSION_DIR / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    existing = _checkpoint_files(checkpoint_dir)
    last_number = int(existing[-1].stem.split("_")[1]) if existing else 0
    checkpoint_path = checkpoint_dir / f"checkpoint_{last_number + 1:04d}.json"
    snapshot = {
        "version": 1,
        "session_id": SESSION_ID,
        "label": label,
        "created_at": utc_now(),
        "messages": [
            {"role": item.get("role"), "content": _strip_images(item.get("content", []))}
            for item in conversation
        ],
    }
    atomic_write_json(checkpoint_path, snapshot)
    if MAX_CHECKPOINTS > 0:
        for stale in _checkpoint_files(checkpoint_dir)[:-MAX_CHECKPOINTS]:
            try:
                stale.unlink()
            except OSError as exc:
                print(f"[State] Không xoá được checkpoint cũ {stale}: {exc}")
    return checkpoint_path


# ---------------------------------------------------------------------------
# Optional long-term memory (Weaviate HTTPS)
# ---------------------------------------------------------------------------
memory_client = None
memory_collection = None


def connect_memory():
    global memory_client, memory_collection
    if not MEMORY_CFG.get("enabled", True):
        print("[Memory] Đã tắt trong config.")
        return
    try:
        cert_value = MEMORY_CFG.get("ca_cert", "")
        if cert_value:
            cert_path = resolve_path(cert_value)
            if cert_path.is_file():
                os.environ["SSL_CERT_FILE"] = str(cert_path)
                os.environ["GRPC_DEFAULT_SSL_ROOTS_FILE_PATH"] = str(cert_path)
            else:
                print(f"[Memory] Không thấy CA cert: {cert_path} "
                      "(sửa [memory].ca_cert trong config/agent.toml). "
                      "Kết nối TLS có thể thất bại.")

        memory_client = weaviate.connect_to_custom(
            http_host=str(MEMORY_CFG.get("http_host", "127.0.0.1")),
            http_port=int(MEMORY_CFG.get("http_port", 8080)),
            http_secure=bool(MEMORY_CFG.get("http_secure", True)),
            grpc_host=str(MEMORY_CFG.get("grpc_host", "127.0.0.1")),
            grpc_port=int(MEMORY_CFG.get("grpc_port", 50051)),
            grpc_secure=bool(MEMORY_CFG.get("grpc_secure", True)),
            additional_config=AdditionalConfig(
                trust_env=True,
                timeout=Timeout(
                    init=int(MEMORY_CFG.get("timeout_seconds", 30)),
                    query=int(MEMORY_CFG.get("timeout_seconds", 30)),
                    insert=int(MEMORY_CFG.get("timeout_seconds", 30)),
                ),
            ),
        )
        if not memory_client.is_ready():
            raise RuntimeError("Weaviate chưa sẵn sàng.")
        collection_name = str(MEMORY_CFG.get("collection", "Memory"))
        if not memory_client.collections.exists(collection_name):
            memory_collection = memory_client.collections.create(
                collection_name,
                properties=[
                    Property(name="content", data_type=DataType.TEXT),
                    Property(name="memory_type", data_type=DataType.TEXT),
                    Property(name="source", data_type=DataType.TEXT),
                    Property(name="created_at", data_type=DataType.DATE),
                ],
            )
        else:
            memory_collection = memory_client.collections.get(collection_name)
        print("[Memory] Đã kết nối Weaviate qua TLS.")
    except Exception as exc:
        if memory_client is not None:
            try:
                memory_client.close()
            except Exception:
                pass
        memory_client = None
        memory_collection = None
        print(f"[Memory] Không khả dụng: {type(exc).__name__}: {exc}")


def search_memory(query: str) -> list[dict]:
    if memory_collection is None or not query.strip():
        return []
    try:
        result = memory_collection.query.bm25(
            query=query,
            query_properties=["content"],
            limit=int(MEMORY_CFG.get("limit", 5)),
        )
        found = []
        for obj in result.objects:
            props = obj.properties or {}
            content = props.get("content", "")
            if content:
                found.append({
                    "content": str(content),
                    "memory_type": str(props.get("memory_type", "memory")),
                })
        return found
    except Exception as exc:
        print(f"[Memory] Lỗi tìm kiếm: {type(exc).__name__}: {exc}")
        return []


def save_memory(content: str, memory_type: str = "conversation") -> None:
    if memory_collection is None or not content.strip():
        return
    try:
        memory_collection.data.insert(properties={
            "content": content.strip(),
            "memory_type": memory_type,
            "source": "desktop-chat",
            "created_at": datetime.now(timezone.utc),
        })
    except Exception as exc:
        print(f"[Memory] Lỗi ghi: {type(exc).__name__}: {exc}")


def read_system_prompt() -> str:
    if not SYSTEM_PROMPT_PATH.is_file():
        print(f"[Prompt] Không thấy system prompt: {SYSTEM_PROMPT_PATH} - chạy không có system prompt.")
        return ""
    return SYSTEM_PROMPT_PATH.read_text(encoding="utf-8").strip()


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
print(f"[Model] Đang nạp từ: {MODEL_PATH}")
if not MODEL_PATH.is_dir():
    raise FileNotFoundError(
        f"Không tìm thấy thư mục model: {MODEL_PATH}\n"
        "Hãy sửa [model].path trong config/agent.toml."
    )

tokenizer = MistralCommonBackend.from_pretrained(str(MODEL_PATH))
model = Mistral3ForConditionalGeneration.from_pretrained(
    str(MODEL_PATH),
    device_map=DEVICE,
    dtype=DTYPE,
)
model.eval()
print("[Model] Đã nạp model.")

connect_memory()
conversation = load_history(SESSION_ID)
system_prompt = read_system_prompt()


def generate_answer(user_text: str, image_path: str | None) -> str:
    # A system message, when configured, is always the first message.
    model_messages = []
    if system_prompt:
        model_messages.append({
            "role": "system",
            "content": [{"type": "text", "text": system_prompt}],
        })
    # send_message() has already appended the current user turn to the in-memory
    # history. Exclude that final turn here because it is rebuilt below with
    # retrieved memory attached; otherwise the prompt would contain it twice.
    prior_messages = conversation[:-1] if conversation and conversation[-1].get("role") == "user" else conversation
    model_messages.extend(prior_messages)

    # Retrieved memory is attached to this user turn. Never inject a new
    # system-role message after assistant messages in the existing history.
    memory_items = search_memory(user_text) if user_text != IMAGE_ONLY_TEXT else []
    user_content = []
    if memory_items:
        memory_text = "\n".join(f"- {item['content']}" for item in memory_items)
        user_content.append({
            "type": "text",
            "text": "[Thông tin bộ nhớ liên quan]\n" + memory_text
                    + "\n\n[Câu hỏi hiện tại]\n",
        })
    user_content.append({"type": "text", "text": user_text})
    if image_path:
        user_content.append({
            "type": "image_url",
            "image_url": {"url": image_to_data_uri(image_path)},
        })
    model_messages.append({"role": "user", "content": user_content})

    batch = tokenizer.apply_chat_template(
        model_messages,
        return_tensors="pt",
        return_dict=True,
    )
    for key in ("input_ids", "attention_mask"):
        if key in batch:
            batch[key] = batch[key].to(DEVICE)
    if "pixel_values" in batch:
        batch["pixel_values"] = batch["pixel_values"].to(
            device=DEVICE, dtype=DTYPE
        )

    # Một cặp (H, W) cho MỖI ảnh trong prompt (lịch sử có thể chứa nhiều ảnh).
    extra_args = {}
    if "pixel_values" in batch and "image_sizes" not in batch:
        pixel_values = batch["pixel_values"]
        if pixel_values.ndim == 3:
            pixel_values = pixel_values.unsqueeze(0)
        extra_args["image_sizes"] = [tuple(image.shape[-2:]) for image in pixel_values]

    generation_args = {
        "max_new_tokens": MAX_NEW_TOKENS,
        "do_sample": TEMPERATURE > 0,
    }
    if TEMPERATURE > 0:
        generation_args["temperature"] = TEMPERATURE
        generation_args["top_p"] = TOP_P

    with torch.inference_mode():
        output = model.generate(
            **batch,
            **generation_args,
            **extra_args,
        )[0]

    prompt_len = batch["input_ids"].shape[-1]
    answer = tokenizer.decode(output[prompt_len:], skip_special_tokens=True).strip()
    return answer or "(Model không tạo ra nội dung.)"


# ---------------------------------------------------------------------------
# Tkinter UI
# ---------------------------------------------------------------------------
BG = str(UI_CFG.get("background", "#1e1e1e"))
CHAT_BG = str(UI_CFG.get("chat_background", "#252526"))
INPUT_BG = str(UI_CFG.get("input_background", "#333333"))
FG = str(UI_CFG.get("foreground", "#eeeeee"))
USER_COLOR = str(UI_CFG.get("user_color", "#8ab4f8"))
AI_COLOR = str(UI_CFG.get("assistant_color", "#a8d08d"))
MUTED = str(UI_CFG.get("muted_color", "#aaaaaa"))
BUTTON_BG = str(UI_CFG.get("button_background", "#3a3a3a"))

root = tk.Tk()
root.title(str(APP.get("title", "Ministral 3 3B — Local AI")))
root.geometry(str(UI_CFG.get("geometry", "1000x700")))
root.minsize(700, 500)
root.configure(bg=BG)

header = tk.Frame(root, bg=BG)
header.pack(fill="x", padx=15, pady=(12, 5))
title_label = tk.Label(header, text=str(APP.get("title", "Ministral 3 3B")),
                       font=("Sans", 18, "bold"), fg=FG, bg=BG)
title_label.pack(side="left")
status_label = tk.Label(header, text="● Ready", font=("Sans", 10),
                        fg=AI_COLOR, bg=BG)
status_label.pack(side="right")

chat = ScrolledText(root, wrap="word", font=("Sans", 11), bg=CHAT_BG,
                    fg=FG, insertbackground=FG, relief="flat", padx=15, pady=15)
chat.pack(fill="both", expand=True, padx=15, pady=(5, 10))
chat.configure(state="disabled")
chat.tag_configure("user", foreground=USER_COLOR, font=("Sans", 11, "bold"))
chat.tag_configure("assistant", foreground=AI_COLOR, font=("Sans", 11, "bold"))
chat.tag_configure("normal", foreground=FG, font=("Sans", 11))
chat.tag_configure("muted", foreground=MUTED, font=("Sans", 9))

selected_image: str | None = None
generating = False
worker_results: queue.Queue = queue.Queue()


def add_chat(prefix: str, text: str, tag: str) -> None:
    chat.configure(state="normal")
    chat.insert("end", prefix, tag)
    chat.insert("end", text + "\n\n", "normal")
    chat.see("end")
    chat.configure(state="disabled")


def set_status(text: str, color: str = AI_COLOR) -> None:
    status_label.configure(text=f"● {text}", fg=color)


def choose_image() -> None:
    global selected_image
    path = filedialog.askopenfilename(
        title="Chọn ảnh",
        filetypes=[("Ảnh", "*.png *.jpg *.jpeg *.webp *.bmp"), ("Tất cả", "*.*")],
    )
    if path:
        selected_image = path
        image_label.configure(text=Path(path).name)


def clear_chat() -> None:
    global conversation, selected_image, SESSION_ID, SESSION_DIR, MESSAGES_PATH
    if generating:
        return
    if not messagebox.askyesno(
        "Cuộc trò chuyện mới",
        "Tạo phiên chat mới? Lịch sử phiên hiện tại sẽ được giữ nguyên.",
    ):
        return
    SESSION_ID, SESSION_DIR = create_session()
    MESSAGES_PATH = SESSION_DIR / "messages.jsonl"
    conversation = []
    selected_image = None
    image_label.configure(text="Chưa chọn ảnh")
    chat.configure(state="normal")
    chat.delete("1.0", "end")
    chat.configure(state="disabled")
    set_status("Ready")


def set_controls_enabled(enabled: bool) -> None:
    state = "normal" if enabled else "disabled"
    send_button.configure(state=state)
    image_button.configure(state=state)
    clear_button.configure(state=state)


def handle_worker_result(kind: str, payload: str, sent_text: str, sent_image: str | None) -> None:
    global selected_image
    if kind == "ok":
        answer = payload
        conversation.append({
            "role": "assistant",
            "content": [{"type": "text", "text": answer}],
        })
        persist_message("assistant", answer)
        if sent_text != IMAGE_ONLY_TEXT:
            # Ghi memory ở luồng riêng: Weaviate có thể chậm tới timeout_seconds.
            threading.Thread(
                target=save_memory,
                args=(f"User: {sent_text}\nAssistant: {answer}",),
                daemon=True,
            ).start()
        add_chat("Ministral\n", answer, "assistant")
        if sent_image == selected_image:
            selected_image = None
            image_label.configure(text="Chưa chọn ảnh")
        create_checkpoint()
        set_status("Ready")
    else:
        # Lượt user chưa có câu trả lời: gỡ khỏi bộ nhớ để lượt sau không bị hai tin user liền nhau.
        if conversation and conversation[-1].get("role") == "user":
            conversation.pop()
        add_chat("ERROR\n", str(payload), "assistant")
        set_status("Error", "#e06c75")


def poll_worker() -> None:
    global generating
    try:
        while True:
            try:
                kind, payload, sent_text, sent_image = worker_results.get_nowait()
            except queue.Empty:
                break
            try:
                handle_worker_result(kind, payload, sent_text, sent_image)
            except Exception as exc:  # lỗi ghi đĩa, UI...: không được làm kẹt giao diện
                add_chat("ERROR\n", f"{type(exc).__name__}: {exc}", "assistant")
                set_status("Error", "#e06c75")
            finally:
                generating = False
                set_controls_enabled(True)
                input_box.focus_set()
    finally:
        root.after(120, poll_worker)


def send_message(event=None):
    global generating
    if generating:
        return "break" if event else None
    text_value = input_box.get("1.0", "end").strip()
    if not text_value and not selected_image:
        return "break" if event else None

    image_path = selected_image
    stored_text = text_value or IMAGE_ONLY_TEXT
    user_parts = [{"type": "text", "text": stored_text}]
    # Mọi bước có thể lỗi (đọc ảnh, ghi đĩa) làm TRƯỚC khi khoá giao diện.
    try:
        if image_path:
            user_parts.append({
                "type": "image_url",
                "image_url": {"url": image_to_data_uri(image_path)},
            })
        # Lưu lượt user trước khi chạy model để không mất nếu model lỗi.
        persist_message("user", stored_text, image_path)
    except (OSError, ValueError) as exc:
        messagebox.showerror("Không gửi được", f"{type(exc).__name__}: {exc}")
        return "break" if event else None

    input_box.delete("1.0", "end")
    generating = True
    set_controls_enabled(False)
    set_status("Thinking...", "#e6c07b")
    add_chat("You\n", stored_text, "user")
    conversation.append({"role": "user", "content": user_parts})
    thread = threading.Thread(
        target=_worker,
        args=(stored_text, image_path),
        daemon=True,
    )
    thread.start()
    return "break" if event else None


def _worker(text_value: str, image_path: str | None) -> None:
    try:
        answer = generate_answer(text_value, image_path)
        worker_results.put(("ok", answer, text_value, image_path))
    except Exception as exc:
        worker_results.put(("error", f"{type(exc).__name__}: {exc}", text_value, image_path))


bottom = tk.Frame(root, bg=BG)
bottom.pack(fill="x", padx=15, pady=(0, 15))
image_row = tk.Frame(bottom, bg=BG)
image_row.pack(fill="x", pady=(0, 5))

image_button = tk.Button(image_row, text="📎 Ảnh", command=choose_image,
                          bg=BUTTON_BG, fg=FG, activebackground="#4a4a4a",
                          activeforeground=FG, relief="flat", padx=12, pady=5)
image_button.pack(side="left")
image_label = tk.Label(image_row, text="Chưa chọn ảnh", fg=MUTED, bg=BG,
                       font=("Sans", 9))
image_label.pack(side="left", padx=10)
clear_button = tk.Button(image_row, text="Xóa chat", command=clear_chat,
                          bg=BUTTON_BG, fg=FG, activebackground="#4a4a4a",
                          activeforeground=FG, relief="flat", padx=12, pady=5)
clear_button.pack(side="right")

input_row = tk.Frame(bottom, bg=BG)
input_row.pack(fill="x")
input_box = tk.Text(input_row, height=4, wrap="word", font=("Sans", 11),
                    bg=INPUT_BG, fg=FG, insertbackground=FG, relief="flat",
                    padx=10, pady=10)
input_box.pack(side="left", fill="both", expand=True)
send_button = tk.Button(input_row, text="Gửi", command=send_message,
                         bg=BUTTON_BG, fg=FG, activebackground="#4a4a4a",
                         activeforeground=FG, relief="flat", padx=20, pady=10)
send_button.pack(side="right", padx=(8, 0))


def handle_enter(event):
    if event.state & 0x0001:  # Shift+Enter inserts a newline.
        return None
    return send_message(event)


input_box.bind("<Return>", handle_enter)
add_chat(
    "Ministral\n",
    "Xin chào! Ministral 3 3B đang chạy local. "
    "Lịch sử chat được lưu cục bộ trong state/sessions/ dưới dạng JSONL.",
    "assistant",
)


def render_history() -> None:
    for item in conversation:
        parts = item.get("content", [])
        text = "\n".join(p.get("text", "") for p in parts if p.get("type") == "text")
        if any(p.get("type") == "image_url" for p in parts):
            text += "\n[kèm ảnh]"
        if item.get("role") == "user":
            add_chat("You\n", text, "user")
        else:
            add_chat("Ministral\n", text, "assistant")


render_history()
input_box.focus_set()
root.after(120, poll_worker)


def on_close() -> None:
    try:
        if memory_client is not None:
            memory_client.close()
    except Exception as exc:
        print(f"[Memory] Lỗi đóng kết nối: {exc}")
    root.destroy()


root.protocol("WM_DELETE_WINDOW", on_close)
root.mainloop()

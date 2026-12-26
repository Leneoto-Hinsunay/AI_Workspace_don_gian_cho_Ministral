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

from runtime import Agent, AgentConfig, CheckpointStore, ConversationContext
from runtime.dispatcher import ToolDispatcher
from runtime.filesystem import ProjectFilesystem
from runtime.command_runner import BubblewrapCommandRunner
from runtime.tool_parser import parse_ministral_tool_calls
from sandbox.runner import SandboxConfig, SandboxError


PROJECT_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = PROJECT_ROOT / "config" / "agent.toml"


def load_config() -> dict:
    if not CONFIG_PATH.is_file():
        raise FileNotFoundError(f"Không tìm thấy cấu hình: {CONFIG_PATH}")
    with CONFIG_PATH.open("rb") as stream:
        return tomllib.load(stream)


CONFIG = load_config()
APP = CONFIG.get("app", {})
MODEL_CFG = CONFIG.get("model", {})
MEMORY_CFG = CONFIG.get("memory", {})
STATE_CFG = CONFIG.get("state", {})
UI_CFG = CONFIG.get("ui", {})

MODEL_PATH = (PROJECT_ROOT / MODEL_CFG.get("path", "Ministral-3-3B")).resolve()
STATE_DIR = (PROJECT_ROOT / STATE_CFG.get("directory", "state")).resolve()
SYSTEM_PROMPT_PATH = (PROJECT_ROOT / APP.get("system_prompt", "SYSTEM_PROMPT.txt")).resolve()
CHAT_TEMPLATE_PATH = PROJECT_ROOT / "chat_template.jinja"
SANDBOX_CONFIG_PATH = PROJECT_ROOT / "sandbox" / "profile.toml"
WORKSPACE_CFG = CONFIG.get("workspace", {})
DEFAULT_WORKSPACE = (PROJECT_ROOT / WORKSPACE_CFG.get("default", "workspace")).resolve()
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


def write_agent_state(session_id: str) -> None:
    workspace_path = globals().get("selected_workspace", DEFAULT_WORKSPACE)
    atomic_write_json(AGENT_STATE_PATH, {
        "version": 2,
        "active_session": session_id,
        "workspace": str(workspace_path),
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
            # New sessions store a list of attachments; image_path remains
            # supported so older session histories continue to load.
            attachments = item.get("attachments") or []
            legacy_image = item.get("image_path")
            if legacy_image and legacy_image not in attachments:
                attachments.append(legacy_image)
            if role == "user":
                for attachment in attachments:
                    try:
                        path = Path(str(attachment))
                        if path.is_file():
                            parts.extend(attachment_to_model_parts(path))
                    except (OSError, ValueError) as exc:
                        print(f"[State] Không khôi phục được tệp {attachment}: {exc}")
            history.append({"role": role, "content": parts})
    return history


def persist_message(role: str, content: str, attachments: list[str] | None = None) -> None:
    if role not in ("user", "assistant"):
        raise ValueError(f"Vai trò không hợp lệ: {role}")

    stamp = utc_now()
    record = {
        "role": role,
        "content": content,
        "attachments": attachments or [],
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


def create_checkpoint(label: str = "Tự động lưu") -> Path:
    checkpoint_dir = SESSION_DIR / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(checkpoint_dir.glob("checkpoint_*.json"))
    checkpoint_number = len(existing) + 1
    checkpoint_path = checkpoint_dir / f"checkpoint_{checkpoint_number:04d}.json"
    snapshot = {
        "version": 1,
        "session_id": SESSION_ID,
        "label": label,
        "created_at": utc_now(),
        "messages": [
            {
                "role": item.get("role"),
                "content": item.get("content", []),
            }
            for item in conversation
        ],
    }
    atomic_write_json(checkpoint_path, snapshot)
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
        cert_path = (PROJECT_ROOT / cert_value).resolve() if cert_value else None
        if cert_path and cert_path.is_file():
            os.environ["SSL_CERT_FILE"] = str(cert_path)
            os.environ["GRPC_DEFAULT_SSL_ROOTS_FILE_PATH"] = str(cert_path)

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
# The project template explicitly defines the tool-call format used by Agent.
if CHAT_TEMPLATE_PATH.is_file():
    tokenizer.chat_template = CHAT_TEMPLATE_PATH.read_text(encoding="utf-8")
model = Mistral3ForConditionalGeneration.from_pretrained(
    str(MODEL_PATH),
    device_map=DEVICE,
    torch_dtype=DTYPE,
)
model.eval()
print("[Model] Đã nạp model.")

connect_memory()
system_prompt = read_system_prompt()


def image_to_data_uri(path: str) -> str:
    mime_type, _ = mimetypes.guess_type(path)
    if not mime_type or not mime_type.startswith("image/"):
        raise ValueError("Không xác định được định dạng ảnh.")
    with open(path, "rb") as stream:
        encoded = base64.b64encode(stream.read()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def attachment_to_model_parts(path: Path) -> list[dict]:
    """Convert an attachment to model-readable content when possible.

    Images are passed through the model's vision input. UTF-8 text files are
    embedded with a size limit. Other/binary formats remain selectable and
    are represented by filename, MIME type and size instead of being decoded
    as if they were text.
    """
    if not path.is_file():
        return []
    mime_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    size = path.stat().st_size
    if mime_type.startswith("image/"):
        return [{
            "type": "image_url",
            "image_url": {"url": image_to_data_uri(str(path))},
        }]

    max_text_bytes = 1_000_000
    if size <= max_text_bytes and (mime_type.startswith("text/") or path.suffix.lower() in {
        ".txt", ".md", ".rst", ".py", ".c", ".h", ".cpp", ".hpp", ".cc",
        ".js", ".ts", ".jsx", ".tsx", ".html", ".css", ".json", ".toml",
        ".yaml", ".yml", ".xml", ".csv", ".ini", ".cfg", ".sh", ".bash",
        ".rs", ".java", ".go", ".sql", ".cmake", ".log", ".diff", ".patch",
    }):
        try:
            text = path.read_text(encoding="utf-8-sig")
            return [{"type": "text", "text": (
                f"\n\n[Tệp đính kèm: {path.name}]\n{text}\n[Hết tệp]"
            )}]
        except UnicodeDecodeError:
            pass

    return [{"type": "text", "text": (
        f"\n\n[Tệp đính kèm: {path.name}; định dạng: {mime_type}; "
        f"kích thước: {size} byte. Nội dung nhị phân/định dạng này chưa được "
        "trích xuất tự động trong phiên bản hiện tại.]"
    )}]


# Load history only after attachment conversion helpers are defined.
conversation = load_history(SESSION_ID)

# Workspace is deliberately separate from the application source by default.
DEFAULT_WORKSPACE.mkdir(parents=True, exist_ok=True)
_workspace_state = read_json(AGENT_STATE_PATH).get("workspace")
try:
    selected_workspace = Path(_workspace_state).expanduser().resolve(strict=True) if _workspace_state else DEFAULT_WORKSPACE
    if not selected_workspace.is_dir():
        selected_workspace = DEFAULT_WORKSPACE
except (OSError, TypeError, ValueError):
    selected_workspace = DEFAULT_WORKSPACE
checkpoint_store = CheckpointStore(STATE_DIR / "agent-runtime.db")
# Bind runtime checkpoints to the visible desktop session so unfinished agent
# turns can be recovered after an application restart.
agent_context = checkpoint_store.load_session(SESSION_ID) or ConversationContext(
    session_id=SESSION_ID,
    messages=[
        *([{"role": "system", "content": system_prompt}] if system_prompt else []),
        *conversation,
    ],
)


def _build_agent(workspace_path: Path) -> Agent:
    """Create a workspace-scoped agent; command execution requires Bubblewrap."""
    filesystem = ProjectFilesystem(workspace_path)
    command_runner = None
    try:
        sandbox_config = SandboxConfig.from_toml(SANDBOX_CONFIG_PATH)
        command_runner = BubblewrapCommandRunner(
            workspace_path,
            config=sandbox_config,
        )
        print(f"[Workspace] Bubblewrap khả dụng: {workspace_path}")
    except (OSError, SandboxError, ValueError) as exc:
        print(f"[Workspace] Không có Bubblewrap; chỉ bật thao tác tệp: {exc}")
    dispatcher = ToolDispatcher(filesystem, command_runner)
    return Agent(
        model_callable=_model_tool_adapter,
        dispatcher=dispatcher,
        checkpoint_store=checkpoint_store,
        config=AgentConfig(
            max_steps_per_turn=int(WORKSPACE_CFG.get("max_steps_per_turn", 8)),
            checkpoint_each_step=True,
            system_prompt=(system_prompt or AgentConfig().system_prompt),
        ),
    )



def _model_tool_adapter(messages: list[dict], tools: list[dict]) -> dict:
    """Run one inference step and translate Ministral's native tool syntax."""
    template_args = {
        "return_tensors": "pt",
        "return_dict": True,
    }
    if tools:
        template_args["tools"] = tools
    batch = tokenizer.apply_chat_template(messages, **template_args)
    for key in ("input_ids", "attention_mask"):
        if key in batch:
            batch[key] = batch[key].to(DEVICE)
    if "pixel_values" in batch:
        batch["pixel_values"] = batch["pixel_values"].to(device=DEVICE, dtype=DTYPE)

    image_sizes = None
    if "pixel_values" in batch:
        image_sizes = [batch["pixel_values"].shape[-2:]]
    generation_args = {"max_new_tokens": MAX_NEW_TOKENS, "do_sample": TEMPERATURE > 0}
    if TEMPERATURE > 0:
        generation_args.update({"temperature": TEMPERATURE, "top_p": TOP_P})
    with torch.inference_mode():
        output = model.generate(
            **batch,
            **generation_args,
            **({"image_sizes": image_sizes} if image_sizes is not None else {}),
        )[0]

    prompt_len = batch["input_ids"].shape[-1]
    generated = output[prompt_len:]
    raw = tokenizer.decode(generated, skip_special_tokens=False)
    if "[TOOL_CALLS]" in raw:
        content, tool_calls = parse_ministral_tool_calls(raw)
        return {"content": content, "tool_calls": tool_calls}
    answer = tokenizer.decode(generated, skip_special_tokens=True).strip()
    return {"content": answer, "tool_calls": []}


agent = _build_agent(selected_workspace)


def generate_answer(user_text: str, attachment_paths: list[str]) -> str:
    # The user message is added by Agent exactly once. Attachments and retrieved
    # memory are included in that same turn, preserving multimodal chat history.
    user_content = []
    memory_items = search_memory(user_text)
    if memory_items:
        memory_text = "\n".join(f"- {item['content']}" for item in memory_items)
        user_content.append({"type": "text", "text": "[Thông tin bộ nhớ liên quan]\n" + memory_text + "\n\n[Câu hỏi hiện tại]\n"})
    user_content.append({"type": "text", "text": user_text or "(Đã gửi tệp đính kèm)"})
    for attachment_path in attachment_paths:
        user_content.extend(attachment_to_model_parts(Path(attachment_path)))
    agent_context.metadata["workspace"] = str(selected_workspace)
    return agent.run_turn(user_content, agent_context)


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
workspace_button = tk.Button(
    header, text=f"Workspace: {selected_workspace.name}",
    command=lambda: choose_workspace(), bg=BUTTON_BG, fg=FG,
    activebackground="#4a4a4a", activeforeground=FG, relief="flat", padx=10, pady=4,
)
workspace_button.pack(side="right", padx=(0, 12))

chat = ScrolledText(root, wrap="word", font=("Sans", 11), bg=CHAT_BG,
                    fg=FG, insertbackground=FG, relief="flat", padx=15, pady=15)
chat.pack(fill="both", expand=True, padx=15, pady=(5, 10))
chat.configure(state="disabled")
chat.tag_configure("user", foreground=USER_COLOR, font=("Sans", 11, "bold"))
chat.tag_configure("assistant", foreground=AI_COLOR, font=("Sans", 11, "bold"))
chat.tag_configure("normal", foreground=FG, font=("Sans", 11))
chat.tag_configure("muted", foreground=MUTED, font=("Sans", 9))

selected_files: list[str] = []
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


def choose_workspace() -> None:
    global selected_workspace, agent
    if generating:
        return
    selected = filedialog.askdirectory(
        title="Chọn thư mục workspace cho AI",
        initialdir=str(selected_workspace),
        mustexist=True,
    )
    if not selected:
        return
    try:
        new_root = Path(selected).expanduser().resolve(strict=True)
        if not new_root.is_dir():
            raise NotADirectoryError(new_root)
        # Rebuild the dispatcher so every filesystem and sandbox operation is
        # rooted at the folder the user explicitly selected.
        selected_workspace = new_root
        agent = _build_agent(selected_workspace)
        agent_context.metadata["workspace"] = str(selected_workspace)
        write_agent_state(SESSION_ID)
        workspace_button.configure(text=f"Workspace: {selected_workspace.name}")
        set_status("Workspace ready")
    except Exception as exc:
        messagebox.showerror("Workspace error", f"Không thể mở workspace:\n{exc}")


def choose_files() -> None:
    global selected_files
    paths = filedialog.askopenfilenames(
        title="Chọn tệp đính kèm",
        filetypes=[("Tất cả tệp", "*"), ("Ảnh", "*.png *.jpg *.jpeg *.webp *.bmp *.gif *.tif *.tiff")],
    )
    if paths:
        # Keep the selection order while avoiding duplicate paths.
        selected_files = list(dict.fromkeys([*selected_files, *paths]))
        names = [Path(path).name for path in selected_files]
        display = ", ".join(names)
        if len(display) > 90:
            display = f"{len(names)} tệp đã chọn"
        attachment_label.configure(text=display)


def clear_chat() -> None:
    global conversation, selected_files, SESSION_ID, SESSION_DIR, MESSAGES_PATH, agent_context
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
    agent_context = ConversationContext(
        session_id=SESSION_ID,
        messages=([{"role": "system", "content": system_prompt}] if system_prompt else []),
    )
    selected_files = []
    attachment_label.configure(text="Chưa chọn tệp")
    chat.configure(state="normal")
    chat.delete("1.0", "end")
    chat.configure(state="disabled")
    set_status("Ready")


def set_controls_enabled(enabled: bool) -> None:
    state = "normal" if enabled else "disabled"
    send_button.configure(state=state)
    attachment_button.configure(state=state)
    clear_button.configure(state=state)
    workspace_button.configure(state=state)


def poll_worker() -> None:
    global generating, selected_files
    try:
        while True:
            kind, payload, sent_text, sent_files = worker_results.get_nowait()
            if kind == "ok":
                answer = payload
                conversation.append({
                    "role": "assistant",
                    "content": [{"type": "text", "text": answer}],
                })
                persist_message("assistant", answer)
                save_memory(f"User: {sent_text}\nAssistant: {answer}")
                add_chat("Ministral\n", answer, "assistant")
                if sent_files == selected_files:
                    selected_files = []
                    attachment_label.configure(text="Chưa chọn tệp")
                create_checkpoint()
                set_status("Ready")
            else:
                add_chat("ERROR\n", str(payload), "assistant")
                set_status("Error", "#e06c75")
            generating = False
            set_controls_enabled(True)
            input_box.focus_set()
    except queue.Empty:
        pass
    root.after(120, poll_worker)


def send_message(event=None):
    global generating, selected_files
    if generating:
        return "break" if event else None
    text_value = input_box.get("1.0", "end").strip()
    if not text_value and not selected_files:
        return "break" if event else None

    attachment_paths = list(selected_files)
    input_box.delete("1.0", "end")
    generating = True
    set_controls_enabled(False)
    set_status("Thinking...", "#e6c07b")
    attachment_names = [Path(path).name for path in attachment_paths]
    display_text = text_value or "(Đã gửi tệp đính kèm)"
    if attachment_names:
        display_text += "\nTệp: " + ", ".join(attachment_names)
    add_chat("You\n", display_text, "user")

    # Save the user turn before inference. A failed generation remains recoverable.
    stored_text = text_value or "(Đã gửi tệp đính kèm)"
    persist_message("user", stored_text, attachment_paths)
    user_parts = [{"type": "text", "text": stored_text}]
    for attachment_path in attachment_paths:
        user_parts.extend(attachment_to_model_parts(Path(attachment_path)))
    conversation.append({"role": "user", "content": user_parts})
    thread = threading.Thread(
        target=_worker,
        args=(text_value, attachment_paths),
        daemon=True,
    )
    thread.start()
    return "break" if event else None


def _worker(text_value: str, attachment_paths: list[str]) -> None:
    try:
        answer = generate_answer(text_value, attachment_paths)
        worker_results.put(("ok", answer, text_value, attachment_paths))
    except Exception as exc:
        worker_results.put(("error", f"{type(exc).__name__}: {exc}", text_value, attachment_paths))


bottom = tk.Frame(root, bg=BG)
bottom.pack(fill="x", padx=15, pady=(0, 15))
image_row = tk.Frame(bottom, bg=BG)
image_row.pack(fill="x", pady=(0, 5))

attachment_button = tk.Button(image_row, text="📎 Đính kèm tệp", command=choose_files,
                                bg=BUTTON_BG, fg=FG, activebackground="#4a4a4a",
                                activeforeground=FG, relief="flat", padx=12, pady=5)
attachment_button.pack(side="left")
attachment_label = tk.Label(image_row, text="Chưa chọn tệp", fg=MUTED, bg=BG,
                            font=("Sans", 9))
attachment_label.pack(side="left", padx=10)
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

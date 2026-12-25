"""Các thao tác trên hệ thống tệp tin được giới hạn trong một thư mục dự án duy nhất."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import os
import tempfile


class ProjectPathError(ValueError):
    pass


class ProjectFilesystem:
    """Một API hệ thống tệp dựa trên dự án. 
    Đây là cơ chế kiểm soát ở cấp ứng dụng, không phải là ranh giới bảo mật thực thụ. 
    Bubblewrap vẫn phải đảm bảo chỉ gắn (mount) dự án được chọn ở chế độ đọc-ghi.
    """

    def __init__(self, project_root: str | Path, max_read_bytes: int = 2_000_000):
        self.root = Path(project_root).expanduser().resolve(strict=True)
        if not self.root.is_dir():
            raise NotADirectoryError(self.root)
        protected_roots = {
            Path("/"), Path.home().resolve(), Path("/home"), Path("/root"),
            Path("/etc"), Path("/usr"), Path("/var"), Path("/run"),
            Path("/boot"), Path("/mnt"), Path("/media"), Path("/dev"),
            Path("/proc"), Path("/sys"),
        }
        if self.root in protected_roots:
            raise ProjectPathError(
                "Choose a dedicated project folder, not a system or home root"
            )
        self.max_read_bytes = max_read_bytes

    def resolve(self, relative_path: str | Path = ".") -> Path:
        raw = Path(relative_path)
        if raw.is_absolute():
            raise ProjectPathError("Absolute paths are not allowed")
        if any(part == ".." for part in raw.parts):
            raise ProjectPathError("Parent-directory traversal is not allowed")
        candidate = (self.root / raw).resolve(strict=False)
        try:
            candidate.relative_to(self.root)
        except ValueError as exc:
            raise ProjectPathError("Path escapes the project directory") from exc
        return candidate

    def read_text(self, path: str, encoding: str = "utf-8") -> str:
        target = self.resolve(path)
        if not target.is_file():
            raise FileNotFoundError(path)
        size = target.stat().st_size
        if size > self.max_read_bytes:
            raise ProjectPathError(
                f"File is {size} bytes; limit is {self.max_read_bytes}"
            )
        return target.read_text(encoding=encoding)

    def write_text(
        self, path: str, content: str, encoding: str = "utf-8"
    ) -> dict[str, Any]:
        target = self.resolve(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        # Thực hiện phân giải lại sau khi tạo các thư mục cha để ngăn chặn việc thoát khỏi phạm vi thông qua liên kết tượng trưng (symlink).
        target = self.resolve(path)
        if target.exists() and target.is_dir():
            raise IsADirectoryError(path)
        # Hãy sử dụng một tệp tạm thời được tạo riêng với tên gọi không thể đoán trước. 
        # Nếu dùng một tên cố định như ``.agent-tmp``, tệp này có thể bị tạo trước dưới dạng liên kết tượng trưng (symlink) bởi dữ liệu dự án.
        fd, temporary_name = tempfile.mkstemp(
            prefix=f".{target.name}.", suffix=".agent-tmp", dir=target.parent
        )
        temporary = Path(temporary_name)
        try:
            with os.fdopen(fd, "w", encoding=encoding, newline="") as stream:
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
            # Kiểm tra lại đích đến ngay trước khi thay thế nó.
            checked_target = self.resolve(path)
            if checked_target != target:
                raise ProjectPathError("Target changed while preparing the write")
            if target.exists() and target.is_dir():
                raise IsADirectoryError(path)
            os.replace(temporary, target)
        except Exception:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        return {"path": path, "bytes_written": len(content.encode(encoding))}

    def list_dir(self, path: str = ".") -> list[dict[str, Any]]:
        target = self.resolve(path)
        if not target.is_dir():
            raise NotADirectoryError(path)
        entries = []
        for item in sorted(target.iterdir(), key=lambda p: p.name.casefold()):
            # Giải quyết các liên kết tượng trưng (symlink) và loại bỏ những liên kết trỏ ra ngoài phạm vi dự án.
            try:
                self.resolve(str(item.relative_to(self.root)))
                safe = True
            except ProjectPathError:
                safe = False
            entries.append({
                "name": item.name,
                "type": "directory" if item.is_dir() else "file",
                "is_symlink": item.is_symlink(),
                "accessible_within_project": safe,
            })
        return entries

    def exists(self, path: str) -> bool:
        return self.resolve(path).exists()

    def mkdir(self, path: str) -> str:
        target = self.resolve(path)
        target.mkdir(parents=True, exist_ok=True)
        return str(target.relative_to(self.root))

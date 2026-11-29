"""Thực thi lệnh thông qua Bubblewrap.

Các lệnh được truyền dưới dạng mảng đối số. Không có cơ chế dự phòng sử dụng shell của máy chủ (host-shell).
Trình thực thi chỉ cho phép ghi dữ liệu vào thư mục làm việc tại đường dẫn `/workspace`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence
import shutil
import subprocess


@dataclass
class CommandResult:
    command: list[str]
    returncode: int
    stdout: str
    stderr: str

    def to_dict(self) -> dict[str, object]:
        return {
            "command": self.command,
            "returncode": self.returncode,
            "stdout": self.stdout,
            "stderr": self.stderr,
        }


class BubblewrapCommandRunner:
    def __init__(
        self,
        project_root: str | Path,
        bwrap_path: str = "bwrap",
        timeout_seconds: int = 120,
        max_output_chars: int = 20000,
    ):
        self.project_root = Path(project_root).expanduser().resolve(strict=True)
        if not self.project_root.is_dir():
            raise NotADirectoryError(self.project_root)
        resolved_bwrap = shutil.which(bwrap_path)
        if resolved_bwrap is None:
            raise FileNotFoundError(f"Cannot find Bubblewrap executable: {bwrap_path}")
        self.bwrap_path = resolved_bwrap
        self.timeout_seconds = timeout_seconds
        self.max_output_chars = max_output_chars

    def run(
        self,
        argv: Sequence[str],
        cwd: str = ".",
        timeout_seconds: int | None = None,
    ) -> CommandResult:
        if not argv or not all(isinstance(arg, str) for arg in argv):
            raise ValueError("argv must be a non-empty sequence of strings")
        if any("\\x00" in arg for arg in argv):
            raise ValueError("NUL bytes are not allowed in arguments")

        workdir = (self.project_root / cwd).resolve(strict=True)
        try:
            workdir.relative_to(self.project_root)
        except ValueError as exc:
            raise ValueError("Working directory escapes the project") from exc
        if not workdir.is_dir():
            raise NotADirectoryError(cwd)

        command = [
            self.bwrap_path,
            "--die-with-parent",
            "--new-session",
            "--unshare-net",
            "--ro-bind", "/usr", "/usr",
            "--ro-bind", "/etc", "/etc",
            "--proc", "/proc",
            "--tmpfs", "/tmp",
            "--dir", "/workspace",
            "--bind", str(self.project_root), "/workspace",
            "--clearenv",
            "--setenv", "PATH", "/usr/bin",
            "--setenv", "HOME", "/workspace",
            "--setenv", "TMPDIR", "/tmp",
            "--setenv", "LANG", "C.UTF-8",
            "--chdir", str(Path("/workspace") / workdir.relative_to(self.project_root)),
            "--",
            *argv,
        ]

        timeout = timeout_seconds or self.timeout_seconds
        try:
            completed = subprocess.run(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                check=False,
            )
            return CommandResult(
                command=list(argv),
                returncode=completed.returncode,
                stdout=completed.stdout[-self.max_output_chars:],
                stderr=completed.stderr[-self.max_output_chars:],
            )
        except subprocess.TimeoutExpired as exc:
            stdout = exc.stdout or ""
            stderr = exc.stderr or ""
            if isinstance(stdout, bytes):
                stdout = stdout.decode("utf-8", errors="replace")
            if isinstance(stderr, bytes):
                stderr = stderr.decode("utf-8", errors="replace")
            return CommandResult(
                command=list(argv),
                returncode=124,
                stdout=str(stdout)[-self.max_output_chars:],
                stderr=(str(stderr) + "\\nCommand timed out.")[-self.max_output_chars:],
            )

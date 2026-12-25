"""Bộ chuyển đổi tương thích dành cho trình chạy sandbox Bubblewrap tiêu chuẩn."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

try:  # Package import (tests / ``python -m ministral.launch``).
    from ..sandbox.runner import (
        BubblewrapSandbox, SandboxConfig, SandboxError, SandboxResult,
    )
except ImportError:  # Script entry point: ``python launch.py`` from project root.
    from sandbox.runner import (
        BubblewrapSandbox, SandboxConfig, SandboxError, SandboxResult,
    )


CommandResult = SandboxResult


class BubblewrapCommandRunner(BubblewrapSandbox):
    """Backward-compatible runner used by ToolDispatcher."""

    def __init__(
        self,
        project_root: str | Path,
        bwrap_path: str = "bwrap",
        timeout_seconds: int = 120,
        max_output_chars: int = 20000,
        config: SandboxConfig | None = None,
    ) -> None:
        if config is None:
            config = SandboxConfig(
                bwrap_path=bwrap_path,
                timeout_seconds=timeout_seconds,
                max_output_chars=max_output_chars,
            )
        super().__init__(project_root, config=config)

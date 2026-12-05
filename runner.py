"""Restricted command execution using Bubblewrap.

Security model:
- The selected project is the only writable host directory mounted in the sandbox.
- /usr and /etc are mounted read-only for program/runtime support.
- /home, /root, /boot, /run, /mnt, /media, and the rest of the host root are
  not mounted.
- /dev is created by Bubblewrap as a minimal private device filesystem. The
  host's /dev is never bind-mounted.
- Network and selected process namespaces are isolated.
- Commands are always argv arrays; there is no shell=True or host fallback.
- The project is writable at /workspace EXCEPT `protected_paths` (the launcher, config,
  runtime/sandbox code and state), which are re-mounted read-only on top. Otherwise a
  command could rewrite launch.py or this profile and run with host privileges on the
  next start.

This is a defense-in-depth boundary, not a virtual machine. Keep Bubblewrap and
the host kernel patched, and do not expose privileged sockets/devices.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Mapping, Sequence
import os
import shutil
import subprocess
import tomllib


class SandboxError(RuntimeError):
    """Raised when the sandbox cannot be configured or started."""


# Project-relative paths the sandboxed command may read but never modify.
DEFAULT_PROTECTED_PATHS = ("launch.py", "config", "runtime", "sandbox", "state", ".venv", ".git")

# Conventional top-level dirs. On usr-merged systems they are symlinks into /usr and the
# link TARGET differs per distro (Arch: lib64 -> usr/lib, Debian/Ubuntu/Fedora:
# lib64 -> usr/lib64), so we mirror whatever the host has instead of hard-coding it.
COMPAT_ROOT_DIRS = ("/bin", "/sbin", "/lib", "/lib32", "/lib64")


@dataclass(frozen=True)
class SandboxConfig:
    bwrap_path: str = "bwrap"
    read_only_system_paths: tuple[str, ...] = ("/usr", "/etc")
    workspace_path: str = "/workspace"
    network_isolation: bool = True
    pid_isolation: bool = True
    ipc_isolation: bool = True
    uts_isolation: bool = True
    private_dev: bool = True
    private_proc: bool = True
    private_tmp: bool = True
    new_session: bool = True
    die_with_parent: bool = True
    timeout_seconds: int = 120
    max_output_chars: int = 20000
    protected_paths: tuple[str, ...] = DEFAULT_PROTECTED_PATHS
    environment: Mapping[str, str] = field(default_factory=lambda: {
        "PATH": "/usr/bin",
        "HOME": "/workspace",
        "TMPDIR": "/tmp",
        "XDG_CACHE_HOME": "/tmp/.cache",
        "LANG": "C.UTF-8",
    })

    @classmethod
    def from_toml(cls, path: str | Path) -> "SandboxConfig":
        config_path = Path(path).expanduser().resolve(strict=True)
        with config_path.open("rb") as stream:
            raw = tomllib.load(stream)

        isolation = raw.get("isolation", {})
        filesystem = raw.get("filesystem", {})
        execution = raw.get("execution", {})
        env = execution.get("environment", {
            "PATH": "/usr/bin",
            "HOME": "/workspace",
            "TMPDIR": "/tmp",
            "XDG_CACHE_HOME": "/tmp/.cache",
            "LANG": "C.UTF-8",
        })

        return cls(
            bwrap_path=raw.get("bubblewrap", {}).get("executable", "bwrap"),
            read_only_system_paths=tuple(
                filesystem.get("read_only_system_paths", ["/usr", "/etc"])
            ),
            workspace_path=filesystem.get("workspace_path", "/workspace"),
            network_isolation=isolation.get("network", True),
            pid_isolation=isolation.get("pid", True),
            ipc_isolation=isolation.get("ipc", True),
            uts_isolation=isolation.get("uts", True),
            private_dev=filesystem.get("private_dev", True),
            private_proc=filesystem.get("private_proc", True),
            private_tmp=filesystem.get("private_tmp", True),
            new_session=isolation.get("new_session", True),
            die_with_parent=isolation.get("die_with_parent", True),
            timeout_seconds=execution.get("timeout_seconds", 120),
            max_output_chars=execution.get("max_output_chars", 20000),
            protected_paths=tuple(
                filesystem.get("protected_paths", DEFAULT_PROTECTED_PATHS)
            ),
            environment=env,
        )


@dataclass
class SandboxResult:
    argv: list[str]
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.timed_out

    def to_dict(self) -> dict[str, object]:
        return {
            "argv": self.argv,
            "returncode": self.returncode,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "timed_out": self.timed_out,
            "ok": self.ok,
        }


class BubblewrapSandbox:
    def __init__(
        self,
        project_root: str | Path,
        config: SandboxConfig | None = None,
    ):
        self.project_root = Path(project_root).expanduser().resolve(strict=True)
        if not self.project_root.is_dir():
            raise NotADirectoryError(self.project_root)

        self.config = config or SandboxConfig()
        executable = shutil.which(self.config.bwrap_path)
        if executable is None:
            raise SandboxError(
                f"Bubblewrap executable not found: {self.config.bwrap_path}"
            )
        self.bwrap = executable

        workspace = PurePosixPath(self.config.workspace_path)
        if not workspace.is_absolute() or str(workspace) == "/":
            raise SandboxError("workspace_path must be an absolute non-root path")
        if ".." in workspace.parts:
            raise SandboxError("workspace_path cannot contain '..'")
        self.workspace_path = str(workspace)

        if self.config.timeout_seconds < 1:
            raise SandboxError("timeout_seconds must be positive")
        if self.config.max_output_chars < 100:
            raise SandboxError("max_output_chars must be at least 100")

        for host_path in self.config.read_only_system_paths:
            if not Path(host_path).exists():
                raise SandboxError(f"Required host path does not exist: {host_path}")

    def _resolve_cwd(self, cwd: str) -> Path:
        relative = Path(cwd)
        if relative.is_absolute() or ".." in relative.parts:
            raise SandboxError("cwd must be a project-relative path")
        target = (self.project_root / relative).resolve(strict=True)
        try:
            target.relative_to(self.project_root)
        except ValueError as exc:
            raise SandboxError("cwd escapes the project directory") from exc
        if not target.is_dir():
            raise NotADirectoryError(target)
        return target

    def _usr_compat_args(self) -> list[str]:
        """Recreate /bin, /lib, /lib64... exactly as the host has them (no extra exposure)."""
        explicit = {str(PurePosixPath(path)) for path in self.config.read_only_system_paths}
        if "/usr" not in explicit:
            return []
        args: list[str] = []
        for link in COMPAT_ROOT_DIRS:
            if link in explicit:
                continue
            host = Path(link)
            if host.is_symlink():
                args.extend(["--symlink", os.readlink(host), link])
            elif host.is_dir():  # not usr-merged: expose the real directory read-only
                args.extend(["--ro-bind", link, link])
        return args

    def _protected_args(self) -> list[str]:
        """Read-only overlays for protected project paths that exist."""
        args: list[str] = []
        for relative in self.config.protected_paths:
            pure = PurePosixPath(relative)
            if pure.is_absolute() or ".." in pure.parts or str(pure) == ".":
                raise SandboxError(f"Invalid protected path: {relative!r}")
            host = self.project_root / pure.as_posix()
            if not host.exists():
                continue
            try:
                host.resolve(strict=True).relative_to(self.project_root)
            except ValueError:
                continue  # symlink pointing outside the project: never mounted at all
            args.extend([
                "--ro-bind", str(host),
                str(PurePosixPath(self.workspace_path) / pure),
            ])
        return args

    def build_argv(self, argv: Sequence[str], cwd: str = ".") -> list[str]:
        if (
            not isinstance(argv, (list, tuple))
            or not argv
            or not all(isinstance(item, str) for item in argv)
        ):
            # A bare string would otherwise be split into single characters.
            raise SandboxError("Command must be a non-empty list of strings")
        if any("\x00" in item for item in argv):
            raise SandboxError("NUL bytes are not allowed in command arguments")

        workdir = self._resolve_cwd(cwd)
        command = [self.bwrap, "--die-with-parent"] if self.config.die_with_parent else [self.bwrap]

        if self.config.new_session:
            command.append("--new-session")
        if self.config.network_isolation:
            command.append("--unshare-net")
        if self.config.pid_isolation:
            command.append("--unshare-pid")
        if self.config.ipc_isolation:
            command.append("--unshare-ipc")
        if self.config.uts_isolation:
            command.append("--unshare-uts")

        # Only explicit system runtime directories are exposed, read-only.
        for host_path in self.config.read_only_system_paths:
            command.extend(["--ro-bind", host_path, host_path])

        command.extend(self._usr_compat_args())

        if self.config.private_proc:
            command.extend(["--proc", "/proc"])
        if self.config.private_dev:
            # --dev creates a minimal private /dev; it does NOT bind host /dev.
            command.extend(["--dev", "/dev"])
        if self.config.private_tmp:
            command.extend(["--tmpfs", "/tmp"])

        command.extend([
            "--dir", self.workspace_path,
            "--bind", str(self.project_root), self.workspace_path,
        ])
        # Must come after the writable bind so the overlays are not shadowed by it.
        command.extend(self._protected_args())
        command.append("--clearenv")

        for key, value in self.config.environment.items():
            value = str(value)
            if not key or "=" in key or "\x00" in key or "\x00" in value:
                raise SandboxError(f"Invalid environment variable: {key!r}")
            command.extend(["--setenv", key, value])

        relative_workdir = workdir.relative_to(self.project_root).as_posix()
        sandbox_cwd = self.workspace_path
        if relative_workdir != ".":
            sandbox_cwd = str(PurePosixPath(self.workspace_path) / relative_workdir)

        command.extend(["--chdir", sandbox_cwd, "--", *argv])
        return command

    def run(
        self,
        argv: Sequence[str],
        cwd: str = ".",
        timeout_seconds: int | None = None,
    ) -> SandboxResult:
        command = self.build_argv(argv, cwd=cwd)
        # A caller (the model, via the dispatcher) may ask for less time, never more.
        timeout = self.config.timeout_seconds if timeout_seconds is None else int(timeout_seconds)
        timeout = min(timeout, self.config.timeout_seconds)
        if timeout < 1:
            raise SandboxError("timeout_seconds must be positive")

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
                close_fds=True,
            )
            return SandboxResult(
                argv=list(argv),
                returncode=completed.returncode,
                stdout=completed.stdout[-self.config.max_output_chars:],
                stderr=completed.stderr[-self.config.max_output_chars:],
            )
        except subprocess.TimeoutExpired as exc:
            stdout = exc.stdout or ""
            stderr = exc.stderr or ""
            if isinstance(stdout, bytes):
                stdout = stdout.decode("utf-8", errors="replace")
            if isinstance(stderr, bytes):
                stderr = stderr.decode("utf-8", errors="replace")
            return SandboxResult(
                argv=list(argv),
                returncode=124,
                stdout=str(stdout)[-self.config.max_output_chars:],
                stderr=(str(stderr) + "\nSandbox command timed out.")[
                    -self.config.max_output_chars:
                ],
                timed_out=True,
            )
        except OSError as exc:
            # Deliberately do not execute argv directly on the host.
            raise SandboxError(f"Could not start Bubblewrap sandbox: {exc}") from exc

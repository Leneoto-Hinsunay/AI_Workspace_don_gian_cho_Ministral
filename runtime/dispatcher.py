"""Xác thực và điều phối tập hợp nhỏ các công cụ được cung cấp cho mô hình."""

from __future__ import annotations

import json
import re
from typing import Any

from .filesystem import ProjectFilesystem
from .command_runner import BubblewrapCommandRunner


class ToolError(RuntimeError):
    pass


def _object_schema(properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }


class ToolDispatcher:
    def __init__(
        self,
        filesystem: ProjectFilesystem,
        command_runner: BubblewrapCommandRunner | None = None,
    ) -> None:
        self.filesystem = filesystem
        self.command_runner = command_runner

    def tool_schemas(self) -> list[dict[str, Any]]:
        """Trả về lược đồ hàm tương thích với OpenAI mà mẫu (template) đó sử dụng."""
        tools = [
            {"type": "function", "function": {
                "name": "fs_list_dir",
                "description": "List entries in a directory inside the selected project workspace.",
                "parameters": _object_schema({"path": {"type": "string", "description": "Project-relative directory; defaults to the project root."}}, []),
            }},
            {"type": "function", "function": {
                "name": "fs_read_text",
                "description": "Read a UTF-8 text file inside the selected project workspace.",
                "parameters": _object_schema({"path": {"type": "string"}}, ["path"]),
            }},
            {"type": "function", "function": {
                "name": "fs_write_text",
                "description": "Create or replace a UTF-8 text file inside the selected project workspace.",
                "parameters": _object_schema({"path": {"type": "string"}, "content": {"type": "string"}}, ["path", "content"]),
            }},
            {"type": "function", "function": {
                "name": "fs_mkdir",
                "description": "Create a directory inside the selected project workspace.",
                "parameters": _object_schema({"path": {"type": "string"}}, ["path"]),
            }},
        ]
        if self.command_runner is not None:
            tools.append({"type": "function", "function": {
                "name": "command_run",
                "description": "Run a program inside the isolated Bubblewrap workspace sandbox. argv must be an array; do not use a host shell.",
                "parameters": _object_schema({
                    "argv": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                    "cwd": {"type": "string", "description": "Project-relative working directory; defaults to the project root."},
                    "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 600},
                }, ["argv"]),
            }})
        return tools

    def dispatch(self, name: str, arguments: dict[str, Any]) -> Any:
        # Function names are restricted by the model/tool API: letters, digits,
        # underscores and hyphens only (maximum 64 characters).
        if not isinstance(name, str) or len(name) > 64 or not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            raise ToolError(f"Invalid tool name: {name!r}")
        if not isinstance(arguments, dict):
            raise ToolError("Tool arguments must be an object")
        try:
            if name == "fs_list_dir":
                self._allow_keys(arguments, {"path"})
                return self.filesystem.list_dir(arguments.get("path", "."))
            if name == "fs_read_text":
                self._allow_keys(arguments, {"path"})
                return {"content": self.filesystem.read_text(self._string(arguments, "path"))}
            if name == "fs_write_text":
                self._allow_keys(arguments, {"path", "content"})
                return self.filesystem.write_text(
                    self._string(arguments, "path"), self._string(arguments, "content")
                )
            if name == "fs_mkdir":
                self._allow_keys(arguments, {"path"})
                return {"created": self.filesystem.mkdir(self._string(arguments, "path"))}
            if name == "command_run":
                if self.command_runner is None:
                    raise ToolError("Bubblewrap chưa khả dụng; lệnh bị vô hiệu hóa.")
                self._allow_keys(arguments, {"argv", "cwd", "timeout_seconds"})
                argv = arguments.get("argv")
                if not isinstance(argv, list) or not argv or not all(isinstance(x, str) for x in argv):
                    raise ToolError("argv phải là mảng không rỗng gồm các chuỗi")
                timeout = arguments.get("timeout_seconds")
                if timeout is not None and (not isinstance(timeout, int) or isinstance(timeout, bool) or not 1 <= timeout <= 600):
                    raise ToolError("timeout_seconds phải nằm trong khoảng 1..600")
                result = self.command_runner.run(
                    argv, cwd=arguments.get("cwd", "."), timeout_seconds=timeout
                )
                return result.to_dict()
        except ToolError:
            raise
        except (KeyError, TypeError, ValueError, OSError) as exc:
            raise ToolError(str(exc)) from exc
        raise ToolError(f"Unknown tool: {name}")

    @staticmethod
    def _allow_keys(arguments: dict[str, Any], allowed: set[str]) -> None:
        unknown = set(arguments) - allowed
        if unknown:
            raise ToolError("Tham số không được hỗ trợ: " + ", ".join(sorted(unknown)))

    @staticmethod
    def _string(arguments: dict[str, Any], key: str) -> str:
        value = arguments[key]
        if not isinstance(value, str):
            raise ToolError(f"{key} phải là chuỗi")
        return value

    def dispatch_json(self, name: str, arguments_json: str) -> str:
        try:
            arguments = json.loads(arguments_json)
        except json.JSONDecodeError as exc:
            raise ToolError(f"Invalid JSON arguments: {exc}") from exc
        return json.dumps(self.dispatch(name, arguments), ensure_ascii=False)

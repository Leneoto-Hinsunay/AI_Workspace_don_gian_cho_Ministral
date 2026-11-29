"""Xác thực và điều phối tập hợp nhỏ các công cụ được cung cấp cho mô hình."""

from __future__ import annotations

import json
from typing import Any

from .filesystem import ProjectFilesystem
from .command_runner import BubblewrapCommandRunner


class ToolError(RuntimeError):
    pass


class ToolDispatcher:
    def __init__(
        self,
        filesystem: ProjectFilesystem,
        command_runner: BubblewrapCommandRunner,
    ):
        self.filesystem = filesystem
        self.command_runner = command_runner

    def tool_schemas(self) -> list[dict[str, Any]]:
        """Các mô tả công cụ mang tính trung lập; hãy điều chỉnh chúng cho phù hợp với định dạng công cụ của mô hình AI."""
        return [
            {
                "name": "fs.list_dir",
                "description": "List entries in a project directory.",
                "parameters": {"path": "string, optional"},
            },
            {
                "name": "fs.read_text",
                "description": "Read a UTF-8 text file inside the project.",
                "parameters": {"path": "string"},
            },
            {
                "name": "fs.write_text",
                "description": "Create or replace a UTF-8 text file inside the project.",
                "parameters": {"path": "string", "content": "string"},
            },
            {
                "name": "fs.mkdir",
                "description": "Create a directory inside the project.",
                "parameters": {"path": "string"},
            },
            {
                "name": "command.run",
                "description": "Run an executable inside the Bubblewrap project sandbox.",
                "parameters": {
                    "argv": "array of strings",
                    "cwd": "project-relative directory, optional",
                },
            },
        ]

    def dispatch(self, name: str, arguments: dict[str, Any]) -> Any:
        if not isinstance(arguments, dict):
            raise ToolError("Tool arguments must be an object")
        try:
            if name == "fs.list_dir":
                return self.filesystem.list_dir(arguments.get("path", "."))
            if name == "fs.read_text":
                return {"content": self.filesystem.read_text(arguments["path"])}
            if name == "fs.write_text":
                return self.filesystem.write_text(
                    arguments["path"], arguments["content"]
                )
            if name == "fs.mkdir":
                return {"created": self.filesystem.mkdir(arguments["path"])}
            if name == "command.run":
                result = self.command_runner.run(
                    arguments["argv"],
                    cwd=arguments.get("cwd", "."),
                    timeout_seconds=arguments.get("timeout_seconds"),
                )
                return result.to_dict()
        except (KeyError, TypeError, ValueError, OSError) as exc:
            raise ToolError(str(exc)) from exc
        raise ToolError(f"Unknown tool: {name}")

    def dispatch_json(self, name: str, arguments_json: str) -> str:
        try:
            arguments = json.loads(arguments_json)
        except json.JSONDecodeError as exc:
            raise ToolError(f"Invalid JSON arguments: {exc}") from exc
        result = self.dispatch(name, arguments)
        return json.dumps(result, ensure_ascii=False)

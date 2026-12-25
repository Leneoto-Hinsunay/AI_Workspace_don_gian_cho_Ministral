"""Bộ phân tích các ký hiệu đánh dấu lệnh gọi hàm được biểu diễn dưới dạng văn bản của Ministral"""

from __future__ import annotations

import json
from typing import Any


TOOL_CALL_MARKER = "[TOOL_CALLS]"
ARGS_MARKER = "[ARGS]"


def parse_ministral_tool_calls(raw_text: str) -> tuple[str, list[dict[str, Any]]]:
    """Trả về văn bản AI hiển thị và các lệnh gọi đã được phân tích cú pháp từ đầu ra của mô hình.
    Dạng lệnh gọi dự kiến: ``[TOOL_CALLS]tool.name[ARGS]{"key":"value"}``.
    Nhiều lệnh gọi có thể được nối với nhau mà không cần dấu phân cách.
    """
    first = raw_text.find(TOOL_CALL_MARKER)
    if first < 0:
        return raw_text.strip(), []

    visible_text = raw_text[:first].strip()
    decoder = json.JSONDecoder()
    calls: list[dict[str, Any]] = []
    cursor = first

    while True:
        start = raw_text.find(TOOL_CALL_MARKER, cursor)
        if start < 0:
            break
        name_start = start + len(TOOL_CALL_MARKER)
        args_marker = raw_text.find(ARGS_MARKER, name_start)
        if args_marker < 0:
            raise ValueError("Tool call is missing the [ARGS] marker")

        name = raw_text[name_start:args_marker].strip()
        if not name or any(char.isspace() for char in name):
            raise ValueError("Invalid tool name in model output")

        args_start = args_marker + len(ARGS_MARKER)
        while args_start < len(raw_text) and raw_text[args_start].isspace():
            args_start += 1
        arguments, end_index = decoder.raw_decode(raw_text, args_start)
        if not isinstance(arguments, dict):
            raise ValueError("Tool arguments must be a JSON object")

        calls.append({
            "id": f"ministral-call-{len(calls) + 1}",
            "name": name,
            "arguments": arguments,
        })
        cursor = end_index
        while cursor < len(raw_text) and raw_text[cursor].isspace():
            cursor += 1
        if raw_text.find(TOOL_CALL_MARKER, cursor) < 0:
            break

    return visible_text, calls

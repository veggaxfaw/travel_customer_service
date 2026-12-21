"""JSON 工具：兼容 MongoDB ObjectId/datetime，以及从 LLM 文本中稳健提取 JSON。"""
from __future__ import annotations

import json
import re
from datetime import date, datetime
from typing import Any

try:
    from bson import ObjectId
except Exception:  # pragma: no cover - bson 一定由 pymongo 带入，这里只做防御
    ObjectId = ()

try:
    from pydantic import BaseModel
except Exception:  # pragma: no cover
    BaseModel = ()


class CustomJSONEncoder(json.JSONEncoder):
    def default(self, obj: Any) -> Any:
        if ObjectId and isinstance(obj, ObjectId):
            return str(obj)
        if isinstance(obj, (datetime, date)):
            return obj.isoformat()
        if BaseModel and isinstance(obj, BaseModel):
            return obj.model_dump()
        if isinstance(obj, set):
            return list(obj)
        return super().default(obj)


def format_json(data: Any, indent: int = 4, ensure_ascii: bool = False) -> str:
    return json.dumps(data, indent=indent, ensure_ascii=ensure_ascii, cls=CustomJSONEncoder)


def extract_json(text: Any, default: Any = None) -> Any:
    """从 LLM 输出中解析 JSON 对象/数组，兼容 ```json 代码块和前后解释文字。"""
    if isinstance(text, (dict, list)):
        return text
    if not isinstance(text, str):
        return default
    raw = text.strip()
    if not raw:
        return default
    candidates = [raw]
    fence = re.search(r"```(?:json)?\s*(.*?)```", raw, flags=re.S | re.I)
    if fence:
        candidates.insert(0, fence.group(1).strip())
    for opener, closer in (("{", "}"), ("[", "]")):
        start, end = raw.find(opener), raw.rfind(closer)
        if start != -1 and end > start:
            candidates.append(raw[start : end + 1])
    for candidate in candidates:
        try:
            return json.loads(candidate)
        except (ValueError, TypeError):
            continue
    return default

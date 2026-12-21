"""SSE（Server-Sent Events）工具：按 session_id 维护 asyncio 队列，解耦生成与推送。

流程：
    POST /api/chat（stream=true） → create_sse_queue(session_id) 建队列
    run_query 节点通过 push_event → metadata["emit"] → push_to_session 把事件放进队列
    前端 GET /api/stream/{session_id} → sse_generator 从队列取事件并按 SSE 协议输出
    后台任务结束 → close_sse_session 放入哨兵，生成器退出并清理队列
    sse_generator 每 15 秒无事件时发送注释行 ": ping" 保活并检测客户端断开
"""
from __future__ import annotations

import asyncio
import json
from typing import Any

from utils.json_format_utils import CustomJSONEncoder

_queues: dict[str, asyncio.Queue] = {}
_SENTINEL = object()


def create_sse_queue(session_id: str) -> asyncio.Queue:
    queue: asyncio.Queue = asyncio.Queue()
    _queues[session_id] = queue
    return queue


def get_sse_queue(session_id: str) -> asyncio.Queue | None:
    return _queues.get(session_id)


def remove_sse_queue(session_id: str) -> None:
    _queues.pop(session_id, None)


async def push_to_session(session_id: str, event: str, data: dict[str, Any]) -> None:
    queue = _queues.get(session_id)
    if queue is not None:
        await queue.put((event, data))


async def close_sse_session(session_id: str) -> None:
    queue = _queues.get(session_id)
    if queue is not None:
        await queue.put((None, None))


def sse_pack(event: str, data: dict[str, Any] | None) -> str:
    payload = json.dumps(data or {}, ensure_ascii=False, cls=CustomJSONEncoder)
    return f"event: {event}\ndata: {payload}\n\n"


async def sse_generator(session_id: str, request):
    queue = _queues.get(session_id)
    if queue is None:
        yield sse_pack("error", {"error": "没有找到对应的会话数据流"})
        return
    try:
        while True:
            try:
                event, data = await asyncio.wait_for(queue.get(), timeout=15)
            except asyncio.TimeoutError:
                if await request.is_disconnected():
                    break
                yield ": ping\n\n"
                continue
            if event is _SENTINEL or event is None:
                break
            yield sse_pack(event, data)
            if await request.is_disconnected():
                break
    finally:
        # 队列可能已被新的请求覆盖，只清理自己
        if _queues.get(session_id) is queue:
            _queues.pop(session_id, None)

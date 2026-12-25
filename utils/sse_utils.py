"""SSE（Server-Sent Events）工具：按 session_id 维护 asyncio 队列，解耦生成与推送。

流程：
    POST /api/chat（stream=true） → create_sse_queue(session_id) 建队列
    run_query 节点通过 push_event → metadata["emit"] → push_to_session 把事件放进队列
    前端 GET /api/stream/{session_id} → sse_generator 从队列取事件并按 SSE 协议输出
    后台任务结束 → close_sse_session 放入哨兵，生成器退出并清理队列
    sse_generator 每 15 秒无事件时发送注释行 ": ping" 保活并检测客户端断开

内存治理（一期）：
    - 为每个队列记录元信息（created_at / consumed / closed_at）；
    - 后台任务结束但前端从未订阅时，队列不会立即可回收（前端可能稍后才连上），
      而是标记 closed_at，超过 SSE_QUEUE_TTL_SECONDS（默认 60s）后在下一次队列操作时惰性清理；
    - 已被前端订阅的队列由 sse_generator 的 finally 负责清理；
    - 同一 session 重复创建队列时先销毁旧队列，避免旧队列无人回收。
"""
from __future__ import annotations

import asyncio
import json
import time
from typing import Any

from config.app_config import load_app_config
from utils.json_format_utils import CustomJSONEncoder

_queues: dict[str, asyncio.Queue] = {}
_queue_meta: dict[str, dict[str, Any]] = {}
_SENTINEL = object()


def _purge_stale_queues() -> None:
    """清理超过 TTL 仍未被前端订阅（或已关闭但无人消费）的队列。"""
    ttl = load_app_config().sse_queue_ttl_seconds
    if ttl <= 0:
        return
    now = time.time()
    for session_id, meta in list(_queue_meta.items()):
        if meta.get("consumed"):
            # 前端已连接，由 sse_generator 的 finally 负责清理
            continue
        ended_at = meta.get("closed_at") or meta.get("created_at") or now
        if now - ended_at > ttl:
            _queues.pop(session_id, None)
            _queue_meta.pop(session_id, None)


def create_sse_queue(session_id: str) -> asyncio.Queue:
    _purge_stale_queues()
    old_queue = _queues.get(session_id)
    if old_queue is not None:
        old_meta = _queue_meta.get(session_id, {})
        if old_meta.get("consumed"):
            # 唤醒旧的生成器让它退出，再替换为新队列
            try:
                old_queue.put_nowait((None, None))
            except Exception:
                pass
        _queues.pop(session_id, None)
        _queue_meta.pop(session_id, None)
    queue: asyncio.Queue = asyncio.Queue()
    _queues[session_id] = queue
    _queue_meta[session_id] = {"created_at": time.time(), "consumed": False, "closed_at": None}
    return queue


def get_sse_queue(session_id: str) -> asyncio.Queue | None:
    _purge_stale_queues()
    return _queues.get(session_id)


def remove_sse_queue(session_id: str) -> None:
    _queues.pop(session_id, None)
    _queue_meta.pop(session_id, None)


async def push_to_session(session_id: str, event: str, data: dict[str, Any]) -> None:
    queue = _queues.get(session_id)
    if queue is not None:
        await queue.put((event, data))


async def close_sse_session(session_id: str) -> None:
    queue = _queues.get(session_id)
    if queue is None:
        return
    meta = _queue_meta.get(session_id)
    if meta is not None and not meta.get("consumed"):
        # 前端尚未连接：保留队列等待短时间 TTL 内连接消费，超过 TTL 后由 _purge_stale_queues 回收
        meta["closed_at"] = meta.get("closed_at") or time.time()
        _purge_stale_queues()
    await queue.put((None, None))


def sse_pack(event: str, data: dict[str, Any] | None) -> str:
    payload = json.dumps(data or {}, ensure_ascii=False, cls=CustomJSONEncoder)
    return f"event: {event}\ndata: {payload}\n\n"


async def sse_generator(session_id: str, request):
    queue = _queues.get(session_id)
    if queue is None:
        yield sse_pack("error", {"error": "没有找到对应的会话数据流"})
        return
    meta = _queue_meta.get(session_id)
    if meta is not None and _queues.get(session_id) is queue:
        meta["consumed"] = True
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
            _queue_meta.pop(session_id, None)


def sse_queue_size() -> int:
    _purge_stale_queues()
    return len(_queues)

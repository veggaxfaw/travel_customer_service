"""查询节点共用约定和 SSE 事件构造。"""
from __future__ import annotations

import inspect
from abc import ABC, abstractmethod


class QueryNode(ABC):
    name = "query_node"

    @abstractmethod
    async def run(self, state):
        ...


def emit_event(event_type: str, payload: dict) -> dict:
    return {"event": event_type, "data": payload}


async def push_event(state, event_type: str, payload: dict) -> None:
    """记录事件；若 API 层注入了 emit 回调（SSE 队列），则实时推送。"""
    event = emit_event(event_type, payload)
    state.events.append(event)
    emit = (state.metadata or {}).get("emit")
    if emit is not None:
        result = emit(event_type, payload)
        if inspect.isawaitable(result):
            await result

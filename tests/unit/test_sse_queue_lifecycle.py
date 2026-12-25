"""SSE 队列生命周期测试：未消费队列 TTL 回收、已消费队列由生成器清理、重复创建替换旧队列。"""
from __future__ import annotations

import asyncio
import time

import pytest

from config.app_config import load_app_config
import utils.sse_utils as sse_utils
from utils.sse_utils import (
    close_sse_session,
    create_sse_queue,
    get_sse_queue,
    push_to_session,
    remove_sse_queue,
    sse_generator,
    sse_queue_size,
)


class FakeRequest:
    async def is_disconnected(self) -> bool:
        return False


@pytest.fixture(autouse=True)
def _cleanup(monkeypatch):
    for sid in list(sse_utils._queues.keys()):
        remove_sse_queue(sid)
    load_app_config.cache_clear()
    yield
    for sid in list(sse_utils._queues.keys()):
        remove_sse_queue(sid)
    load_app_config.cache_clear()


def test_unconsumed_closed_queue_is_purged_after_ttl(monkeypatch):
    monkeypatch.setenv("SSE_QUEUE_TTL_SECONDS", "60")
    load_app_config.cache_clear()
    create_sse_queue("s1")
    assert get_sse_queue("s1") is not None
    asyncio.run(close_sse_session("s1"))
    # 关闭后短时间内仍保留，允许前端稍后连上消费事件
    assert get_sse_queue("s1") is not None
    # 模拟超过 TTL 无人订阅
    sse_utils._queue_meta["s1"]["closed_at"] = time.time() - 3600
    assert get_sse_queue("s1") is None
    assert sse_queue_size() == 0


def test_consumed_queue_is_removed_by_generator():
    async def scenario():
        create_sse_queue("s2")
        await push_to_session("s2", "delta", {"delta": "你好"})
        await close_sse_session("s2")
        chunks = []
        async for chunk in sse_generator("s2", FakeRequest()):
            chunks.append(chunk)
        return chunks

    chunks = asyncio.run(scenario())
    assert any("event: delta" in c for c in chunks)
    assert get_sse_queue("s2") is None
    assert sse_queue_size() == 0


def test_create_replaces_existing_queue_and_cleans_stale():
    q1 = create_sse_queue("s3")
    q2 = create_sse_queue("s3")
    assert q2 is not q1
    assert get_sse_queue("s3") is q2
    assert sse_queue_size() == 1
    remove_sse_queue("s3")
    assert sse_queue_size() == 0

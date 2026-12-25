"""一期内存治理接口测试：导入完成后释放 ImportState、未知任务不创建条目、聊天不写任务存储。"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

MD_CONTENT = """# 西湖景点指南

## 预约规则

西湖景区实行分时预约制度，节假日及旺季建议提前 1 至 3 天预约。

## 门票价格

雷峰塔门票约 40 元，飞来峰景区门票约 45 元。
"""


@pytest.fixture
def client(fake_env, monkeypatch):
    import web.api.import_service as import_mod
    import web.api.query_service as query_mod
    import utils.task_utils as task_utils

    monkeypatch.setattr(import_mod, "build_dependencies", lambda: fake_env["deps"])
    monkeypatch.setattr(query_mod, "build_dependencies", lambda: fake_env["deps"])
    from main import app

    with TestClient(app) as test_client:
        yield test_client
    import_mod._states.clear()
    with import_mod._documents_lock:
        import_mod._documents.clear()
    task_utils.clear_all_tasks()


def test_upload_releases_import_state_and_keeps_lightweight_summary(client):
    import web.api.import_service as import_mod

    res = client.post("/api/upload", files=[("files", ("西湖景点指南.md", MD_CONTENT.encode("utf-8"), "text/markdown"))])
    assert res.status_code == 200
    task_id = res.json()["task_ids"][0]

    # 导入完成后完整 ImportState（含原始字节/全文/切片）已释放
    assert task_id not in import_mod._states
    assert task_id in import_mod._documents
    record = import_mod._documents[task_id]
    assert "content" not in record and "markdown" not in record and "chunks" not in record
    assert record["chunk_count"] >= 2
    assert len(record["chunks_preview"]) <= 5

    # 详情接口仍可用：来自轻量摘要
    detail = client.get(f"/api/documents/{task_id}").json()
    assert detail["status"] == "completed"
    assert detail["result"]["chunk_count"] >= 2
    assert detail["chunks_preview"] and detail["chunks_preview"][0]["content"]

    docs = client.get("/api/documents").json()["items"]
    assert any(d["task_id"] == task_id and d["status"] == "completed" for d in docs)

    # 删除后摘要也被移除
    assert client.delete(f"/api/documents/{task_id}").status_code == 200
    assert task_id not in import_mod._documents
    assert client.get(f"/api/documents/{task_id}").status_code == 404


def test_unknown_status_returns_404_and_does_not_create_task(client):
    from utils.task_utils import task_store_size

    before = task_store_size()
    assert client.get("/api/status/not-exist-task").status_code == 404
    assert task_store_size() == before


def test_chat_does_not_write_session_into_task_store(client):
    from utils.task_utils import task_store_size

    before = task_store_size()
    res = client.post("/api/chat", json={"query": "你好", "session_id": "mem-chat-session", "stream": False})
    assert res.status_code == 200
    assert res.json()["intent"] == "chitchat"
    assert task_store_size() == before

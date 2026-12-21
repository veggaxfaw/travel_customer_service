"""导入 API 集成测试：上传 → 节点进度 → 文档列表 → 检索调试。"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client(fake_env, monkeypatch):
    import web.api.import_service as import_mod
    import web.api.query_service as query_mod

    monkeypatch.setattr(import_mod, "build_dependencies", lambda: fake_env["deps"])
    monkeypatch.setattr(query_mod, "build_dependencies", lambda: fake_env["deps"])
    from main import app

    with TestClient(app) as test_client:
        yield test_client


MD_CONTENT = """# 西湖景点指南

## 预约规则

西湖景区实行分时预约制度，节假日及旺季建议提前 1 至 3 天预约。

## 门票价格

雷峰塔门票约 40 元，飞来峰景区门票约 45 元。
"""


def test_upload_markdown_then_search(client, fake_env):
    res = client.post("/api/upload", files=[("files", ("西湖景点指南.md", MD_CONTENT.encode("utf-8"), "text/markdown"))])
    assert res.status_code == 200
    task_ids = res.json()["task_ids"]
    assert len(task_ids) == 1
    task_id = task_ids[0]

    status = client.get(f"/api/status/{task_id}").json()
    assert status["status"] == "completed"
    assert "写入 Milvus" in status["done_list"]
    result = status["result"]
    assert result["file_title"] == "西湖景点指南"
    assert result["chunk_count"] >= 2
    assert result["entity_count"] >= 1

    docs = client.get("/api/documents").json()["items"]
    assert any(d["task_id"] == task_id and d["status"] == "completed" for d in docs)

    detail = client.get(f"/api/documents/{task_id}").json()
    assert detail["chunks_preview"] and detail["chunks_preview"][0]["content"]

    search = client.post("/api/kb/search", json={"query": "西湖景区预约", "top_k": 3}).json()
    assert search["items"]
    assert "西湖" in search["items"][0]["content"]


def test_upload_txt_is_wrapped_as_markdown(client):
    res = client.post("/api/upload", files=[("files", ("出行须知.txt", "请提前预约景点。".encode("utf-8"), "text/plain"))])
    task_id = res.json()["task_ids"][0]
    status = client.get(f"/api/status/{task_id}").json()
    assert status["status"] == "completed"
    assert status["result"]["chunk_count"] >= 1


def test_upload_unsupported_format_marks_failed(client):
    res = client.post("/api/upload", files=[("files", ("病毒.exe", b"MZ fake", "application/octet-stream"))])
    assert res.status_code == 200
    task_id = res.json()["task_ids"][0]
    status = client.get(f"/api/status/{task_id}").json()
    assert status["status"] == "failed"
    assert "不支持的文件格式" in status["error"]


def test_upload_multiple_files(client):
    res = client.post("/api/upload", files=[
        ("files", ("a.md", "# A\n\n## 小节\n\n内容一。".encode("utf-8"), "text/markdown")),
        ("files", ("b.md", "# B\n\n## 小节\n\n内容二。".encode("utf-8"), "text/markdown")),
    ])
    ids = res.json()["task_ids"]
    assert len(ids) == 2
    assert all(client.get(f"/api/status/{tid}").json()["status"] == "completed" for tid in ids)

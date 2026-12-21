"""对话 API 集成测试（Fake 依赖，不访问外部服务）。"""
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


def test_kb_qa_with_citations(client):
    res = client.post("/api/chat", json={
        "query": "西湖景区需要提前预约吗？", "session_id": "it-qa", "stream": False,
    })
    assert res.status_code == 200
    data = res.json()
    assert data["intent"] == "kb_qa"
    assert data["refused"] is False
    assert "分时预约" in data["answer"] and "[1]" in data["answer"]
    assert len(data["citations"]) >= 1
    local_citations = [c for c in data["citations"] if c["source"] == "local"]
    assert local_citations, "知识库切片应出现在引用来源中"
    citation = local_citations[0]
    assert citation["file_title"] == "西湖景点指南"
    assert citation["number"] >= 1
    assert citation["snippet"]
    assert any(c["source"] == "web" and c["url"] for c in data["citations"])


def test_refusal_when_no_relevant_docs(client):
    res = client.post("/api/chat", json={
        "query": "今天股票市场行情怎么样", "session_id": "it-refuse", "stream": False,
    })
    data = res.json()
    assert data["refused"] is True
    assert "转人工" in data["answer"]
    assert data["citations"] == []


def test_chitchat_branch(client):
    res = client.post("/api/chat", json={"query": "你好", "session_id": "it-chat", "stream": False})
    data = res.json()
    assert data["intent"] == "chitchat"
    assert "你好" in data["answer"]
    assert data["citations"] == []
    assert data["refused"] is False


def test_multi_turn_followup_and_history(client):
    r1 = client.post("/api/chat", json={"query": "西湖景区需要提前预约吗？", "session_id": "it-multi", "stream": False})
    assert r1.json()["refused"] is False
    r2 = client.post("/api/chat", json={"query": "它需要预约吗？", "session_id": "it-multi", "stream": False})
    d2 = r2.json()
    assert "西湖景区" in d2["rewritten_query"]
    assert d2["refused"] is False

    history = client.get("/api/history/it-multi").json()["items"]
    roles = [m["role"] for m in history]
    assert roles.count("user") == 2 and roles.count("assistant") == 2
    assert history[-1]["citations"]

    deleted = client.delete("/api/history/it-multi").json()
    assert deleted["deleted"] >= 4
    assert client.get("/api/history/it-multi").json()["items"] == []


def test_handoff_via_chat(client):
    res = client.post("/api/chat", json={"query": "我要转人工客服", "session_id": "it-handoff", "stream": False})
    data = res.json()
    assert data["intent"] == "handoff"
    ticket = data["handoff_ticket"]
    assert ticket["ticket_id"].startswith("T")
    assert ticket["ticket_id"] in data["answer"]


def test_sse_stream_emits_events(client):
    res = client.post("/api/chat", json={
        "query": "西湖景区需要提前预约吗？", "session_id": "it-sse", "stream": True,
    })
    assert res.status_code == 200
    assert res.json()["session_id"] == "it-sse"
    stream = client.get("/api/stream/it-sse")
    assert stream.status_code == 200
    body = stream.text
    assert "event: delta" in body
    assert "event: citations" in body
    assert "event: final" in body
    assert "分时预约" in body

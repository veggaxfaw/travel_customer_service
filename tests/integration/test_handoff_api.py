"""人工转接 API 集成测试：投诉转人工 → 工单列表 → 坐席接单/回复/关闭。"""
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


def test_complaint_creates_ticket_and_agent_full_flow(client):
    # 1. 用户投诉 -> 自动转人工并生成高优先级工单
    res = client.post("/api/chat", json={
        "query": "你们服务太差了，我要投诉导游", "session_id": "it-agent", "stream": False,
    })
    assert res.status_code == 200
    data = res.json()
    assert data["intent"] == "complaint"
    ticket = data["handoff_ticket"]
    ticket_id = ticket["ticket_id"]
    assert ticket["priority"] == "high"
    assert ticket_id in data["answer"]

    # 2. 坐席查询工单列表
    tickets = client.get("/api/handoffs").json()["items"]
    assert any(t["ticket_id"] == ticket_id and t["status"] == "queued" for t in tickets)

    # 3. 接单
    accepted = client.post(f"/api/handoffs/{ticket_id}/accept", json={"agent_id": "agent-001"}).json()["ticket"]
    assert accepted["status"] == "accepted"
    assert accepted["assigned_agent"] == "agent-001"

    # 4. 坐席回复 -> 写入会话历史
    reply = client.post(f"/api/handoffs/{ticket_id}/messages", json={
        "content": "您好，我是人工客服小王，非常抱歉给您带来不好的体验，正在为您处理。",
        "agent_id": "agent-001",
    })
    assert reply.status_code == 200
    assert reply.json()["ticket"]["messages"][-1]["content"].startswith("您好，我是人工客服小王")

    history = client.get("/api/history/it-agent").json()["items"]
    agent_msgs = [m for m in history if m["role"] == "agent"]
    assert len(agent_msgs) == 1 and "人工客服小王" in agent_msgs[0]["content"]

    # 5. 关闭工单并交还机器人
    closed = client.post(f"/api/handoffs/{ticket_id}/close", json={
        "resolution": "已向用户致歉并补偿", "resume_bot": True,
    }).json()["ticket"]
    assert closed["status"] == "closed"
    assert closed["resolution"] == "已向客户致歉并补偿" or closed["resolution"] == "已向用户致歉并补偿"

    history = client.get("/api/history/it-agent").json()["items"]
    assert "人工客服已结束本次服务" in history[-1]["content"]


def test_handoff_button_endpoint(client):
    # 先产生一条用户消息
    client.post("/api/chat", json={"query": "我想问一下西湖", "session_id": "it-btn", "stream": False})
    res = client.post("/api/sessions/it-btn/handoff")
    assert res.status_code == 200
    data = res.json()
    assert data["intent"] == "handoff"
    assert data["handoff_ticket"]["ticket_id"] in data["answer"]


def test_missing_ticket_returns_404(client):
    assert client.post("/api/handoffs/NOT-EXIST/accept", json={}).status_code == 404
    assert client.post("/api/handoffs/NOT-EXIST/messages", json={"content": "hi"}).status_code == 404
    assert client.post("/api/handoffs/NOT-EXIST/close", json={}).status_code == 404

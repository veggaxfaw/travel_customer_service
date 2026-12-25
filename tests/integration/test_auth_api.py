"""权限集成测试：普通用户会话隔离 + 坐席/管理员接口保护（AUTH_ENABLED=true）。"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

AUTH_ENV = {
    "AUTH_ENABLED": "true",
    "AUTH_SECRET": "test-secret-please-change",
    "AUTH_COOKIE_NAME": "travel_cs_user",
    "AUTH_COOKIE_TTL_DAYS": "7",
    "AUTH_COOKIE_SECURE": "false",
    "ADMIN_API_KEY": "admin-test-key",
    "AGENT_API_KEY": "agent-test-key",
    "AGENT_ID": "agent-001",
}

ADMIN_HEADERS = {"X-API-Key": "admin-test-key"}
AGENT_HEADERS = {"X-API-Key": "agent-test-key"}
USER_COOKIE = "travel_cs_user"


@pytest.fixture
def auth_client(fake_env, monkeypatch):
    for key, value in AUTH_ENV.items():
        monkeypatch.setenv(key, value)
    from config.auth_config import load_auth_config

    load_auth_config.cache_clear()
    import web.api.import_service as import_mod
    import web.api.query_service as query_mod

    monkeypatch.setattr(import_mod, "build_dependencies", lambda: fake_env["deps"])
    monkeypatch.setattr(query_mod, "build_dependencies", lambda: fake_env["deps"])
    from main import app

    with TestClient(app) as test_client:
        yield test_client
    load_auth_config.cache_clear()


def test_anonymous_user_gets_signed_cookie_and_stable_identity(auth_client):
    res = auth_client.get("/api/auth/me")
    assert res.status_code == 200
    data = res.json()
    assert data["auth_enabled"] is True
    assert data["role"] == "user"
    assert data["anonymous"] is True
    assert data["user_id"].startswith("u-")
    assert USER_COOKIE in auth_client.cookies
    # 再次请求身份保持不变
    assert auth_client.get("/api/auth/me").json()["user_id"] == data["user_id"]
    # Cookie 被篡改后不再被信任：视为新用户签发新身份
    from main import app

    token = auth_client.cookies.get(USER_COOKIE)
    with TestClient(app) as other:
        res = other.get("/api/auth/me", headers={"Cookie": f"{USER_COOKIE}={token}tampered"})
        assert res.status_code == 200
        assert res.json()["user_id"] != data["user_id"]


def test_user_can_only_access_own_sessions(auth_client, fake_env):
    sid = auth_client.post("/api/sessions").json()["session_id"]
    assert sid.startswith("sess-")
    assert fake_env["history"].sessions[sid]  # 创建时即绑定归属

    res = auth_client.post("/api/chat", json={
        "query": "西湖景区需要提前预约吗？", "session_id": sid, "stream": False,
    })
    assert res.status_code == 200
    assert auth_client.get(f"/api/history/{sid}").json()["items"]

    # 没有任何凭证的新用户：不能读/删/订阅/转人工/冒用别人的会话
    from main import app

    with TestClient(app) as other:
        assert other.get(f"/api/history/{sid}").status_code == 404
        assert other.delete(f"/api/history/{sid}").status_code == 404
        assert other.get(f"/api/stream/{sid}").status_code == 404
        assert other.post(f"/api/sessions/{sid}/handoff").status_code == 404
        assert other.post("/api/chat", json={
            "query": "西湖", "session_id": sid, "stream": False,
        }).status_code == 404
        # 未创建的会话 id 同样不可读
        assert other.get("/api/history/sess-not-exist").status_code == 404

    # 原用户的数据未被越权操作破坏，仍可正常清空自己的历史
    assert auth_client.get(f"/api/history/{sid}").json()["items"]
    assert auth_client.delete(f"/api/history/{sid}").status_code == 200


def test_user_created_session_owned_by_cookie_identity(auth_client, fake_env):
    res = auth_client.post("/api/chat", json={
        "query": "你好", "session_id": "sess-client-chosen", "stream": False,
    })
    assert res.status_code == 200
    uid = auth_client.get("/api/auth/me").json()["user_id"]
    assert fake_env["history"].sessions["sess-client-chosen"] == uid
    # 该会话再次被其他会话 id 不同的用户使用会被拒绝（claim 不覆盖原归属）
    from main import app

    with TestClient(app) as other:
        assert other.post("/api/chat", json={
            "query": "你好", "session_id": "sess-client-chosen", "stream": False,
        }).status_code == 404


def test_sse_stream_requires_session_owner(auth_client):
    sid = auth_client.post("/api/sessions").json()["session_id"]
    res = auth_client.post("/api/chat", json={
        "query": "西湖景区需要提前预约吗？", "session_id": sid, "stream": True,
    })
    assert res.status_code == 200
    assert res.json()["session_id"] == sid

    from main import app

    with TestClient(app) as other:
        assert other.get(f"/api/stream/{sid}").status_code == 404

    stream = auth_client.get(f"/api/stream/{sid}")
    assert stream.status_code == 200
    assert "event: delta" in stream.text
    assert "event: final" in stream.text


def test_admin_endpoints_require_admin_key(auth_client, fake_env):
    # 无凭证访问管理员接口 -> 401
    assert auth_client.post("/api/kb/search", json={"query": "西湖"}).status_code == 401
    # 匿名用户 Cookie 没有管理员权限 -> 403
    auth_client.get("/api/auth/me")
    assert auth_client.post("/api/kb/search", json={"query": "西湖"}).status_code == 403
    # 错误 / 坐席 Key -> 401 / 403
    assert auth_client.post(
        "/api/kb/search", json={"query": "西湖"}, headers={"X-API-Key": "wrong-key"}
    ).status_code == 401
    assert auth_client.post(
        "/api/kb/search", json={"query": "西湖"}, headers=AGENT_HEADERS
    ).status_code == 403
    # 管理员 Key 放行
    search = auth_client.post(
        "/api/kb/search", json={"query": "西湖景区预约", "top_k": 2}, headers=ADMIN_HEADERS
    )
    assert search.status_code == 200 and search.json()["items"]
    # 健康检查：详细 401/403，公开 /healthz
    assert auth_client.get("/health").status_code == 403
    assert auth_client.get("/healthz").status_code == 200
    # 知识图谱接口同样受保护
    assert auth_client.get("/api/kg/stats").status_code == 403


def test_ordinary_user_can_upload_and_view_documents_but_not_delete(auth_client, fake_env):
    md = "# 西湖景点指南\n\n## 预约规则\n\n西湖景区实行分时预约制度，旺季建议提前 1 至 3 天预约。\n"
    res = auth_client.post(
        "/api/upload",
        files=[("files", ("西湖景点指南.md", md.encode("utf-8"), "text/markdown"))],
    )
    assert res.status_code == 200
    task_id = res.json()["task_ids"][0]
    status = auth_client.get(f"/api/status/{task_id}")
    assert status.status_code == 200 and status.json()["status"] == "completed"
    docs = auth_client.get("/api/documents")
    assert docs.status_code == 200
    assert any(d["task_id"] == task_id for d in docs.json()["items"])
    detail = auth_client.get(f"/api/documents/{task_id}")
    assert detail.status_code == 200 and detail.json()["chunks_preview"]
    # 删除仍需管理员 Key
    assert auth_client.delete(f"/api/documents/{task_id}").status_code == 403
    assert auth_client.delete(f"/api/documents/{task_id}", headers=AGENT_HEADERS).status_code == 403
    assert auth_client.delete(f"/api/documents/{task_id}", headers=ADMIN_HEADERS).status_code == 200


def test_agent_endpoints_require_agent_key_and_identity_cannot_be_spoofed(auth_client, fake_env):
    sid = auth_client.post("/api/sessions").json()["session_id"]
    res = auth_client.post("/api/chat", json={
        "query": "你们服务太差了，我要投诉导游", "session_id": sid, "stream": False,
    })
    assert res.status_code == 200
    ticket_id = res.json()["handoff_ticket"]["ticket_id"]

    # 无凭证 401；匿名用户 403；错误 Key 401
    from main import app

    with TestClient(app) as anon:
        assert anon.get("/api/handoffs").status_code == 401
    assert auth_client.get("/api/handoffs").status_code == 403
    assert auth_client.get("/api/handoffs", headers={"X-API-Key": "wrong"}).status_code == 401
    # 普通用户 Cookie + 坐席接口（未带 Key）不能操作
    assert auth_client.post(f"/api/handoffs/{ticket_id}/accept", json={}).status_code == 403

    # 坐席 Key 可查询并接单；请求体冒充 agent_id 被忽略，以凭证身份为准
    listed = auth_client.get("/api/handoffs", headers=AGENT_HEADERS)
    assert listed.status_code == 200
    assert any(t["ticket_id"] == ticket_id for t in listed.json()["items"])

    accepted = auth_client.post(
        f"/api/handoffs/{ticket_id}/accept", json={"agent_id": "冒充坐席"}, headers=AGENT_HEADERS
    )
    assert accepted.status_code == 200
    assert accepted.json()["ticket"]["assigned_agent"] == "agent-001"

    reply = auth_client.post(
        f"/api/handoffs/{ticket_id}/messages",
        json={"content": "您好，正在为您处理", "agent_id": "冒充坐席"},
        headers=AGENT_HEADERS,
    )
    assert reply.status_code == 200
    assert reply.json()["ticket"]["messages"][-1]["agent_id"] == "agent-001"

    closed = auth_client.post(
        f"/api/handoffs/{ticket_id}/close",
        json={"resolution": "已处理", "resume_bot": True},
        headers=AGENT_HEADERS,
    )
    assert closed.status_code == 200
    assert closed.json()["ticket"]["status"] == "closed"


def test_agent_cannot_operate_other_agents_ticket(auth_client, fake_env):
    sid = auth_client.post("/api/sessions").json()["session_id"]
    res = auth_client.post("/api/chat", json={
        "query": "我要转人工客服", "session_id": sid, "stream": False,
    })
    assert res.status_code == 200
    ticket_id = res.json()["handoff_ticket"]["ticket_id"]

    # 模拟工单已被其他坐席接单
    ticket = fake_env["handoff"].tickets[ticket_id]
    ticket["status"] = "accepted"
    ticket["assigned_agent"] = "agent-002"

    assert auth_client.post(
        f"/api/handoffs/{ticket_id}/accept", json={}, headers=AGENT_HEADERS
    ).status_code == 409
    assert auth_client.post(
        f"/api/handoffs/{ticket_id}/messages", json={"content": "越权回复"}, headers=AGENT_HEADERS
    ).status_code == 403
    assert auth_client.post(
        f"/api/handoffs/{ticket_id}/close", json={}, headers=AGENT_HEADERS
    ).status_code == 403

    # 管理员 Key 可代为操作
    assert auth_client.post(
        f"/api/handoffs/{ticket_id}/messages", json={"content": "管理员回复"}, headers=ADMIN_HEADERS
    ).status_code == 200


def test_agent_cannot_close_unassigned_ticket(auth_client, fake_env):
    sid = auth_client.post("/api/sessions").json()["session_id"]
    res = auth_client.post("/api/chat", json={
        "query": "我要转人工客服", "session_id": sid, "stream": False,
    })
    ticket_id = res.json()["handoff_ticket"]["ticket_id"]
    assert auth_client.post(
        f"/api/handoffs/{ticket_id}/close", json={}, headers=AGENT_HEADERS
    ).status_code == 403

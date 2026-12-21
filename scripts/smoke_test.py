"""启动服务后的冒烟测试：python scripts/smoke_test.py [--base-url http://127.0.0.1:8000]"""
from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
from pathlib import Path

import httpx
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--skip-chat", action="store_true")
    args = parser.parse_args()
    base = args.base_url.rstrip("/")
    client = httpx.Client(base_url=base, timeout=120.0)
    admin_key = (os.getenv("ADMIN_API_KEY") or "").strip()
    admin_headers = {"X-API-Key": admin_key} if admin_key else {}

    print("== 1. /health（管理员） ==")
    res = client.get("/health", headers=admin_headers)
    if res.status_code in (401, 403):
        print(res.status_code, "未配置或 ADMIN_API_KEY 不正确，改测公开 /healthz")
        res = client.get("/healthz")
    print(res.status_code, json.dumps(res.json(), ensure_ascii=False)[:400])
    if res.status_code != 200:
        return 1

    print("\n== 2. /api/kb/search（检索 西湖预约，管理员） ==")
    res = client.post(
        "/api/kb/search",
        json={"query": "西湖景区需要预约吗？", "top_k": 3},
        headers=admin_headers,
    )
    print(res.status_code, json.dumps(res.json(), ensure_ascii=False)[:500])

    if args.skip_chat:
        return 0

    session_id = "smoke-" + uuid.uuid4().hex[:8]
    print("\n== 3. /api/chat（知识问答，非流式） ==")
    res = client.post("/api/chat", json={"query": "西湖景区需要提前预约吗？", "session_id": session_id, "stream": False})
    data = res.json()
    print(res.status_code, data.get("intent"), "refused=", data.get("refused"))
    print("answer:", (data.get("answer") or "")[:300])
    print("citations:", len(data.get("citations") or []))

    print("\n== 4. /api/chat（陪聊） ==")
    res = client.post("/api/chat", json={"query": "你好呀", "session_id": "smoke-" + uuid.uuid4().hex[:8], "stream": False})
    data = res.json()
    print(res.status_code, data.get("intent"), "answer:", (data.get("answer") or "")[:120])

    print("\n== 5. /api/chat（转人工） ==")
    res = client.post("/api/chat", json={"query": "我要转人工客服", "session_id": "smoke-" + uuid.uuid4().hex[:8], "stream": False})
    data = res.json()
    print(res.status_code, data.get("intent"), "ticket:", (data.get("handoff_ticket") or {}).get("ticket_id"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

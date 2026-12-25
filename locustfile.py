"""Locust 压测入口（旅游智能客服系统）。

虚拟用户：
    ChatUser      普通用户：on_start 获取匿名 Cookie 并创建会话；随机提问（非流式权重 3、SSE 流式权重 1）
    KbSearchUser  管理员：携带 X-API-Key 调 /api/kb/search（需 .env 配置 ADMIN_API_KEY，默认权重 1）

启动前先启动服务（uvicorn main:app --host 0.0.0.0 --port 8000），然后：

    # 1) Web UI 模式（推荐，可实时看 RPS / 响应时间 / 失败率，并勾选用户类型）
    .venv\\Scripts\\locust.exe -f locustfile.py --host http://127.0.0.1:8000
    # 浏览器打开 http://localhost:8089 ，User classes 可只勾 ChatUser
    # 想只跑某一类用户可加 --class-picker

    # 2) 无界面模式：20 并发，每秒启动 2 个，持续 2 分钟
    .venv\\Scripts\\locust.exe -f locustfile.py --headless -u 20 -r 2 -t 2m --host http://127.0.0.1:8000

    # 3) 只压问答 / 只压检索（用环境变量选择用户类型）
    # PowerShell:  $env:LOCUST_PROFILE="chat";  .venv\\Scripts\\locust.exe -f locustfile.py --headless -u 10 -r 2 -t 1m
    # PowerShell:  $env:LOCUST_PROFILE="search"; .venv\\Scripts\\locust.exe -f locustfile.py --headless -u 5 -r 1 -t 1m

    # 4) 生成 HTML 报告 / CSV 数据
    .venv\\Scripts\\locust.exe -f locustfile.py --headless -u 20 -r 5 -t 2m --html data/locust_report.html --csv data/locust

可选环境变量：
    LOAD_TEST_HOST / --host            服务地址（默认 http://127.0.0.1:8000）
    LOAD_CHAT_QUERIES_FILE             自定义问答问题文件（每行一条，# 开头忽略）
    LOAD_SEARCH_QUERIES_FILE           自定义检索问题文件
    LOCUST_CHAT_WEIGHT / LOCUST_SEARCH_WEIGHT  两类用户权重（默认 8 / 1）
    LOCUST_WAIT_MIN / LOCUST_WAIT_MAX  思考等待秒数范围（默认 1~3）
    LOCUST_TIMEOUT                     单请求超时秒数（默认 120）
    LOCUST_STREAM_TASK_WEIGHT          流式任务权重（默认 1，设为 0 关闭流式任务）
注意：
    - 默认问题不含“转人工/投诉”，避免压测生成大量工单；
    - 每次问答都会真实调用 LLM/检索/Web 搜索，会产生费用，先用 -u 2 -t 10s 小流量验证。
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from locust import HttpUser, between, tag, task

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

HOST = os.getenv("LOAD_TEST_HOST", "http://127.0.0.1:8000").strip().rstrip("/")
ADMIN_API_KEY = (os.getenv("ADMIN_API_KEY") or "").strip()
TIMEOUT = float(os.getenv("LOCUST_TIMEOUT", "120"))
WAIT_MIN = float(os.getenv("LOCUST_WAIT_MIN", "1"))
WAIT_MAX = float(os.getenv("LOCUST_WAIT_MAX", "3"))
STREAM_TASK_WEIGHT = int(os.getenv("LOCUST_STREAM_TASK_WEIGHT", "1"))
PROFILE = os.getenv("LOCUST_PROFILE", "all").strip().lower()

DEFAULT_CHAT_QUERIES = [
    "西湖景区需要提前预约吗？",
    "雷峰塔门票多少钱？",
    "去三亚玩几天比较合适？",
    "成都有什么必吃的美食？",
    "酒店退改签政策是怎样的？",
    "你好呀",
    "谢谢你的帮助",
]

DEFAULT_SEARCH_QUERIES = [
    "西湖景区预约",
    "三亚旅游路线",
    "成都美食推荐",
    "酒店退改签政策",
    "雷峰塔门票",
]


def load_queries(env_name: str, defaults: list[str]) -> list[str]:
    path = (os.getenv(env_name) or "").strip()
    if not path:
        return list(defaults)
    file_path = Path(path)
    if not file_path.is_absolute():
        file_path = ROOT / file_path
    if not file_path.is_file():
        return list(defaults)
    items = [
        line.strip()
        for line in file_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    return items or list(defaults)


def extract_sse_final(body: str) -> dict[str, Any] | None:
    """从 SSE 文本中解析 event: final 的 data JSON。"""
    event = ""
    for line in body.splitlines():
        if line.startswith("event:"):
            event = line.split(":", 1)[1].strip()
        elif line.startswith("data:") and event == "final":
            try:
                return json.loads(line[5:].strip())
            except Exception:
                return None
    return None


class ChatUser(HttpUser):
    """普通用户：匿名 Cookie 身份 + 会话归属，模拟问答（含多轮复用同一会话）。"""

    host = HOST
    weight = int(os.getenv("LOCUST_CHAT_WEIGHT", "8"))
    wait_time = between(WAIT_MIN, WAIT_MAX)

    def on_start(self) -> None:
        self.queries = load_queries("LOAD_CHAT_QUERIES_FILE", DEFAULT_CHAT_QUERIES)
        self.session_id = ""
        # 首次访问让后端签发匿名用户 HttpOnly Cookie（Locust 的 Session 会自动保存）
        with self.client.get("/api/auth/me", name="/api/auth/me", timeout=TIMEOUT, catch_response=True) as resp:
            if resp.status_code != 200:
                resp.failure(f"HTTP {resp.status_code}: {resp.text[:120]}")
                return
            resp.success()
        self._create_session()

    def _create_session(self) -> str:
        with self.client.post(
            "/api/sessions", name="/api/sessions [新建会话]", timeout=TIMEOUT, catch_response=True
        ) as resp:
            if resp.status_code != 200:
                resp.failure(f"HTTP {resp.status_code}: {resp.text[:120]}")
                return ""
            try:
                sid = str(resp.json().get("session_id") or "")
            except Exception:
                resp.failure("响应非 JSON")
                return ""
            if not sid:
                resp.failure("缺少 session_id")
                return ""
            resp.success()
            return sid

    @tag("chat", "ask")
    @task(3)
    def chat_ask(self) -> None:
        """非流式问答：POST /api/chat（stream=false）。"""
        query = random.choice(self.queries)
        with self.client.post(
            "/api/chat",
            json={"query": query, "session_id": self.session_id, "stream": False},
            name="/api/chat [非流式]",
            timeout=TIMEOUT,
            catch_response=True,
        ) as resp:
            if resp.status_code != 200:
                resp.failure(f"HTTP {resp.status_code}: {resp.text[:150]}")
                return
            try:
                data = resp.json()
            except Exception:
                resp.failure("响应非 JSON")
                return
            if data.get("status") == "failed" or data.get("error"):
                resp.failure(f"业务失败: {data.get('error') or 'status=failed'}")
                return
            if not isinstance(data.get("answer"), str) or not data.get("answer"):
                resp.failure("缺少 answer")
                return
            # 兼容 on_start 中未成功创建会话的情况
            if not self.session_id and data.get("session_id"):
                self.session_id = str(data["session_id"])
            resp.success()

    @tag("chat", "stream")
    @task(STREAM_TASK_WEIGHT)
    def chat_stream(self) -> None:
        """SSE 流式问答：新建会话 → POST /api/chat(stream=true) → GET /api/stream/{sid} 等到 final。"""
        sid = self._create_session()
        if not sid:
            return
        query = random.choice(self.queries)
        with self.client.post(
            "/api/chat",
            json={"query": query, "session_id": sid, "stream": True},
            name="/api/chat [流式发起]",
            timeout=TIMEOUT,
            catch_response=True,
        ) as resp:
            if resp.status_code != 200:
                resp.failure(f"HTTP {resp.status_code}: {resp.text[:150]}")
                return
            try:
                sid = str(resp.json().get("session_id") or sid)
            except Exception:
                resp.failure("响应非 JSON")
                return
            resp.success()
        with self.client.get(
            f"/api/stream/{sid}",
            name="/api/stream [SSE 全程]",
            timeout=TIMEOUT,
            catch_response=True,
        ) as resp:
            if resp.status_code != 200:
                resp.failure(f"HTTP {resp.status_code}: {resp.text[:150]}")
                return
            final = extract_sse_final(resp.text)
            if final is None:
                resp.failure("未收到 final 事件")
            elif final.get("status") == "failed":
                resp.failure(f"业务失败: {final.get('error') or 'status=failed'}")
            else:
                resp.success()


class KbSearchUser(HttpUser):
    """管理员：携带 X-API-Key 调检索调试接口。"""

    host = HOST
    weight = int(os.getenv("LOCUST_SEARCH_WEIGHT", "1"))
    wait_time = between(WAIT_MIN, WAIT_MAX)
    headers = {"X-API-Key": ADMIN_API_KEY} if ADMIN_API_KEY else {}

    def on_start(self) -> None:
        self.queries = load_queries("LOAD_SEARCH_QUERIES_FILE", DEFAULT_SEARCH_QUERIES)

    @tag("search")
    @task
    def kb_search(self) -> None:
        query = random.choice(self.queries)
        with self.client.post(
            "/api/kb/search",
            json={"query": query, "top_k": 5},
            headers=self.headers,
            name="/api/kb/search [管理员]",
            timeout=TIMEOUT,
            catch_response=True,
        ) as resp:
            if resp.status_code != 200:
                resp.failure(f"HTTP {resp.status_code}: {resp.text[:150]}")
                return
            try:
                data = resp.json()
            except Exception:
                resp.failure("响应非 JSON")
                return
            if not isinstance(data.get("items"), list):
                resp.failure("缺少 items")
                return
            resp.success()


# 按环境变量选择用户类型：LOCUST_PROFILE=chat / search / all（默认 all）
if PROFILE == "chat":
    del KbSearchUser
elif PROFILE == "search":
    del ChatUser

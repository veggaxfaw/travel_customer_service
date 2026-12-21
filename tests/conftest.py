"""测试公共夹具：所有外部依赖（LLM/Milvus/Embedding/Mongo/MinIO/MinerU/MCP）都用 Fake 实现。"""
from __future__ import annotations

import copy
import json
import re
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class FakeLLM:
    def __init__(self, answer_text: str = "西湖景区实行分时预约制度[1]。"):
        self.answer_text = answer_text
        self.calls: list[dict] = []

    @staticmethod
    def _last_user_text(messages) -> str:
        if isinstance(messages, str):
            return messages
        for msg in reversed(messages):
            content = msg.get("content", "")
            if isinstance(content, list):
                content = " ".join(str(x.get("text", "")) for x in content if isinstance(x, dict))
            if msg.get("role") == "user":
                return str(content)
        return ""

    async def chat(self, messages, json_mode: bool = False, **kwargs) -> str:
        text = self._last_user_text(messages)
        self.calls.append({"kind": "chat", "json_mode": json_mode, "text": text[:200]})
        if json_mode and "旅游资料片段" in text:
            m = re.search(r"文件名：(.+)", text)
            title = (m.group(1).strip() if m else "旅游资料")
            if "西湖" in title or "西湖" in text:
                entity = {"name": "西湖景区", "type": "attraction", "aliases": ["西湖"]}
                return json.dumps({"entities": [entity], "category": "attraction", "city": "杭州"}, ensure_ascii=False)
            return json.dumps({
                "entities": [{"name": title, "type": "other", "aliases": []}],
                "category": "other", "city": "",
            }, ensure_ascii=False)
        if json_mode and "当前用户问题" in text:
            m = re.search(r"当前用户问题：\n(.*?)\n\n请完成", text, flags=re.S)
            query = (m.group(1).strip() if m else "")
            intent = "kb_qa"
            if any(w in query for w in ("转人工", "人工客服", "真人")):
                intent = "handoff"
            elif any(w in query for w in ("投诉", "赔偿", "太差", "生气")):
                intent = "complaint"
            elif query.strip("，。！？!? ") in {"你好", "您好", "谢谢", "再见", "在吗", "嗨"}:
                intent = "chitchat"
            elif any(w in query for w in ("股票", "股市", "编程", "写诗", "天气")):
                intent = "other"
            entities = ["西湖景区"] if "西湖" in query else []
            rewritten = query.replace("它", "西湖景区") if ("它" in query and "西湖" not in query) else query
            return json.dumps({
                "intent": intent, "confidence": 0.9, "entities": entities,
                "rewritten_query": rewritten,
                "sentiment": "negative" if intent == "complaint" else "neutral",
            }, ensure_ascii=False)
        if "回答范文" in text:
            return "西湖景区需要提前预约，旺季建议提前 1-3 天预约。"
        if "交接摘要" in text or "人工坐席交接摘要" in text:
            return "用户咨询西湖景区预约问题，希望转人工协助处理。"
        return "好的，已收到。"

    async def chat_stream(self, messages, **kwargs):
        text = self._last_user_text(messages)
        system = ""
        if isinstance(messages, list) and messages:
            system = str(messages[0].get("content", ""))
        self.calls.append({"kind": "stream", "text": text[:200]})
        if "旅游客服助手" in system and "参考内容" not in text:
            for piece in ["你好呀！", "我是旅游客服助手，", "可以帮你查景点和出行信息～"]:
                yield piece
            return
        for start in range(0, len(self.answer_text), 8):
            yield self.answer_text[start:start + 8]

    async def describe(self, image_bytes: bytes, prompt: str, **kwargs) -> str:
        return "西湖断桥风景图"


class FakeEmbedding:
    dim = 1024

    async def embed(self, texts, is_query: bool = False):
        dense, sparse = [], []
        for text in texts:
            seed = abs(hash(text)) % 1000 + 1
            vec = [0.0] * self.dim
            vec[seed % self.dim] = 1.0
            vec[(seed * 7) % self.dim] = 0.5
            dense.append(vec)
            sparse.append({seed % 500: 1.0})
        return {"dense": dense, "sparse": sparse}

    async def embed_dense(self, texts):
        return (await self.embed(texts))["dense"]

    async def embed_sparse(self, texts):
        return (await self.embed(texts))["sparse"]

    async def ping(self) -> bool:
        return True


def _token_score(query: str, content: str) -> float:
    """中文 bigram 覆盖率，作为 Fake 检索/重排的相关度分数。"""
    q = re.sub(r"[\s，。！？、,.!?;；:：（）()\"“”]+", "", query or "")
    content = content or ""
    if not q:
        return 0.0
    if len(q) == 1:
        return 1.0 if q in content else 0.0
    bigrams = [q[i:i + 2] for i in range(len(q) - 1)]
    overlap = sum(1 for bg in bigrams if bg in content)
    return round(overlap / len(bigrams), 4)


class FakeMilvus:
    def __init__(self):
        self.chunks: list[dict] = []
        self.entities: list[dict] = []
        self.replace_calls: list[str] = []

    async def replace_by_file_title(self, file_title: str, rows: list[dict]) -> int:
        self.replace_calls.append(file_title)
        self.chunks = [c for c in self.chunks if c.get("file_title") != file_title]
        self.chunks.extend(copy.deepcopy(rows))
        return len(rows)

    async def upsert_entities(self, records: list[dict]) -> int:
        titles = {r.get("file_title") for r in records}
        self.entities = [e for e in self.entities if e.get("file_title") not in titles]
        self.entities.extend(copy.deepcopy(records))
        return len(records)

    async def hybrid_search(self, query_text: str, filters: dict | None = None, top_k: int = 8, embedder=None, **kwargs):
        filters = filters or {}
        entity_names = filters.get("entity_names") or []
        rows = []
        for row in self.chunks:
            if entity_names and row.get("entity_name") not in entity_names:
                continue
            if filters.get("city") and row.get("city") != filters["city"]:
                continue
            if filters.get("category") and row.get("category") != filters["category"]:
                continue
            score = _token_score(query_text, row.get("content", ""))
            if score <= 0.12:
                continue
            rows.append({**row, "score": score, "source": "local"})
        rows.sort(key=lambda r: r["score"], reverse=True)
        return rows[:top_k]

    async def dense_search(self, text, filters=None, top_k=8, embedder=None):
        return await self.hybrid_search(text, filters=filters, top_k=top_k, embedder=embedder)

    async def search_entities(self, query_text: str, top_k: int = 5, embedder=None):
        results = []
        for entity in self.entities:
            name = entity.get("name") or entity.get("entity_name", "")
            aliases = entity.get("aliases") or []
            score = 0.0
            if name == query_text or query_text in aliases:
                score = 0.95
            elif any(name in query_text or query_text in name for name in [name, *aliases] if name):
                score = 0.7
            else:
                s = _token_score(query_text, name)
                if s >= 0.5:
                    score = 0.65
            if score:
                results.append({"entity_name": name, "aliases": aliases, "file_title": entity.get("file_title", ""), "score": score})
        results.sort(key=lambda r: r["score"], reverse=True)
        return results[:top_k]

    async def ping(self) -> bool:
        return True


class FakeReranker:
    def __init__(self, configured: bool = True, boost: dict | None = None):
        self.configured = configured
        self.boost = boost or {}

    async def rerank(self, query: str, candidates: list[dict]):
        out = []
        for row in candidates:
            key = row.get("chunk_id") or row.get("url") or ""
            score = self.boost.get(key, _token_score(query, row.get("content") or row.get("snippet") or ""))
            out.append({**row, "rerank_score": round(float(score), 4)})
        return sorted(out, key=lambda r: r["rerank_score"], reverse=True)


class FakeHistoryStore:
    def __init__(self):
        self.messages: dict[str, list[dict]] = {}
        self.sessions: dict[str, str] = {}  # session_id -> owner_id
        self._counter = 0

    async def claim_session(self, session_id: str, owner_id: str) -> bool:
        owner = self.sessions.setdefault(session_id, owner_id)
        return owner == owner_id

    async def get_session_owner(self, session_id: str) -> str | None:
        return self.sessions.get(session_id)

    async def save_message(self, session_id, role, content, **kwargs) -> str:
        self._counter += 1
        doc = {"id": f"m{self._counter}", "role": role, "content": content, "text": content, "ts": time.time(), **kwargs}
        self.messages.setdefault(session_id, []).append(doc)
        return doc["id"]

    async def append_turn(self, session_id, user_message, answer, citations=None, **kwargs) -> None:
        await self.save_message(session_id, "user", user_message)
        await self.save_message(session_id, "assistant", answer, citations=citations or [], **kwargs)

    async def get_messages(self, session_id, limit: int = 100):
        return copy.deepcopy(self.messages.get(session_id, [])[-limit:])

    async def get_history(self, session_id, limit: int = 12):
        out = []
        for doc in self.messages.get(session_id, [])[-limit:]:
            role = "assistant" if doc.get("role") == "agent" else doc.get("role")
            if role in {"user", "assistant"} and doc.get("content"):
                out.append({"role": role, "content": doc["content"]})
        return out

    async def count_consecutive_refusals(self, session_id) -> int:
        count = 0
        for doc in reversed(self.messages.get(session_id, [])):
            if doc.get("role") == "user":
                continue
            if doc.get("role") == "assistant" and doc.get("refused"):
                count += 1
            else:
                break
        return count

    async def clear_history(self, session_id) -> int:
        data = self.messages.pop(session_id, [])
        return len(data)

    async def ping(self) -> bool:
        return True


class FakeHandoffStore:
    def __init__(self):
        self.tickets: dict[str, dict] = {}
        self._counter = 0

    async def create_ticket(self, session_id, reason, summary, context=None, priority="normal"):
        self._counter += 1
        ticket = {
            "ticket_id": f"T20260101{self._counter:04d}",
            "session_id": session_id, "reason": reason, "priority": priority,
            "status": "queued", "summary": summary, "context": context or {},
            "messages": [], "assigned_agent": None, "resolution": "",
            "created_at": time.time(), "accepted_at": None, "closed_at": None,
        }
        self.tickets[ticket["ticket_id"]] = ticket
        return copy.deepcopy(ticket)

    async def get_ticket(self, ticket_id):
        ticket = self.tickets.get(ticket_id)
        return copy.deepcopy(ticket) if ticket else None

    async def list_tickets(self, status=None, limit=50):
        items = [copy.deepcopy(t) for t in self.tickets.values() if not status or t["status"] == status]
        return items[:limit]

    async def accept_ticket(self, ticket_id, agent_id="agent"):
        ticket = self.tickets.get(ticket_id)
        if not ticket:
            return None
        if ticket["status"] == "closed":
            raise ValueError("工单已关闭，无法接单")
        accepted_by = ticket.get("assigned_agent")
        if ticket["status"] == "accepted" and accepted_by and accepted_by != agent_id:
            raise ValueError(f"工单已被其他坐席（{accepted_by}）接单")
        ticket["status"] = "accepted"
        ticket["assigned_agent"] = agent_id
        ticket["accepted_at"] = ticket.get("accepted_at") or time.time()
        return copy.deepcopy(ticket)

    async def add_agent_message(self, ticket_id, content, agent_id="agent"):
        ticket = self.tickets.get(ticket_id)
        if not ticket:
            return None
        ticket["messages"].append({"role": "agent", "content": content, "agent_id": agent_id, "ts": time.time()})
        return copy.deepcopy(ticket)

    async def close_ticket(self, ticket_id, resolution="", resume_bot=True):
        ticket = self.tickets.get(ticket_id)
        if not ticket:
            return None
        ticket.update({"status": "closed", "resolution": resolution, "resume_bot": resume_bot, "closed_at": time.time()})
        return copy.deepcopy(ticket)


class FakeMinio:
    def __init__(self):
        self.objects: dict[str, bytes] = {}

    async def upload(self, object_key, data, content_type=None):
        self.objects[object_key] = data
        return f"http://minio.test/knowledge-base/{object_key}"

    async def upload_file(self, object_name, file_path, content_type=None):
        return f"http://minio.test/knowledge-base/{object_name}"

    async def delete_prefix(self, prefix):
        removed = [k for k in self.objects if k.startswith(prefix)]
        for k in removed:
            self.objects.pop(k, None)
        return len(removed)

    async def ping(self) -> bool:
        return True


class FakeMineru:
    def __init__(self, markdown: str | None = None):
        self.markdown = markdown or "# 西湖景点指南\n\n## 预约规则\n\n西湖景区实行分时预约制度，旺季建议提前 1-3 天预约。\n"

    async def convert(self, content, file_name):
        from utils.mineru_utils import MineruResult

        return MineruResult(markdown=self.markdown, images={"images/demo.png": b"fake-png"}, batch_id="batch-test")

    async def convert_file(self, content, file_name):
        return await self.convert(content, file_name)


class FakeMCP:
    def __init__(self, pages: list[dict] | None = None):
        self.pages = pages if pages is not None else [
            {"title": "西湖旅游官网", "url": "https://example.com/xihu", "snippet": "西湖景区分时预约，节假日建议提前预约。"}
        ]

    async def search(self, query: str, timeout=None):
        return list(self.pages)


@pytest.fixture
def tmp_data_root(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_BASED_ROOT_DIR", str(tmp_path))
    from config.app_config import load_app_config

    load_app_config.cache_clear()
    yield tmp_path
    load_app_config.cache_clear()


@pytest.fixture
def fake_env(tmp_data_root, monkeypatch):
    # 默认关闭鉴权，保持既有测试无需携带凭证；鉴权用例在 test_auth_api.py 中显式开启
    monkeypatch.setenv("AUTH_ENABLED", "false")
    from config.auth_config import load_auth_config

    load_auth_config.cache_clear()
    history = FakeHistoryStore()
    handoff = FakeHandoffStore()
    milvus = FakeMilvus()
    # 预置一条西湖知识切片与实体，供检索测试使用
    milvus.chunks.append({
        "chunk_id": "西湖景点指南#0", "file_title": "西湖景点指南", "title": "预约规则",
        "heading_path": "西湖景区游览指南 / 预约规则", "parent_title": "西湖景区游览指南 / 预约规则",
        "part": 1, "chunk_index": 0, "content": "西湖景区实行分时预约制度，节假日及旺季建议提前 1 至 3 天预约。雷峰塔门票约 40 元。",
        "entity_name": "西湖景区", "category": "attraction", "city": "杭州", "source": "西湖景点指南.md",
    })
    milvus.entities.append({
        "name": "西湖景区", "type": "attraction", "aliases": ["西湖", "杭州西湖"],
        "file_title": "西湖景点指南", "category": "attraction", "city": "杭州",
    })
    deps = {
        "config": None,
        "mineru": FakeMineru(),
        "vl_client": FakeLLM(),
        "minio": FakeMinio(),
        "llm": FakeLLM(),
        "embedding": FakeEmbedding(),
        "embedder": FakeEmbedding(),
        "milvus": milvus,
        "kb_milvus": milvus,
        "reranker": FakeReranker(),
        "mcp": FakeMCP(),
        "history_store": history,
        "handoff_store": handoff,
        "image_enabled": True,
        "batch_size": 4,
        "top_k": 8, "hyde_top_k": 8, "hyde_enabled": True,
        "web_search_enabled": True, "web_timeout": 8,
        "rrf_k": 60, "top_n": 5,
    }
    yield {"deps": deps, "history": history, "handoff": handoff, "milvus": milvus}
    load_auth_config.cache_clear()

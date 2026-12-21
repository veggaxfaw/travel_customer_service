"""MongoDB 会话历史存储（chat_message 集合），沿用上个项目并扩展引用/转人工字段。

文档结构：
    session_id / role(user|assistant|agent) / content(兼容旧字段 text) /
    intent / rewritten_query / entities / citations / image_urls /
    refused(bool，是否拒答) / ticket_id(转人工工单) / ts(时间戳)

主要方法（均为 async，内部 asyncio.to_thread 执行同步 pymongo）：
    save_message(session_id, role, content, **extra) -> 消息 id
    get_history(session_id, limit)  -> 按时间正序的 [{role, content}]（agent 映射为 assistant，供 LLM 使用）
    get_messages(session_id, limit) -> 完整文档列表（供 /api/history 前端渲染，含引用/图片/工单）
    count_consecutive_refusals(session_id) -> 最近连续拒答次数（用于连续拒答自动转人工）
    clear_history(session_id)
    ping()
索引为 (session_id 升序, ts 降序)，按会话查最新 N 条效率高。
"""
from __future__ import annotations

import asyncio
import os
import time
from typing import Any

from dotenv import load_dotenv
from pymongo import ASCENDING, DESCENDING, MongoClient, ReturnDocument
from pymongo.errors import DuplicateKeyError

from config.app_config import ROOT_DIR
from utils.logger import get_logger

load_dotenv(ROOT_DIR / ".env")
logger = get_logger("utils.mongo_history")


def _serialize(doc: dict) -> dict:
    doc = dict(doc)
    if "_id" in doc:
        doc["id"] = str(doc.pop("_id"))
    return doc


class MongoHistoryStore:
    def __init__(self, mongo_url: str | None = None, db_name: str | None = None):
        self.mongo_url = mongo_url or os.getenv("MONGO_URL", "mongodb://localhost:27017")
        self.db_name = db_name or os.getenv("MONGO_DB_NAME", "travel_kb")
        self._client = None
        self._collection = None
        self._sessions_collection = None

    def _get_sessions_collection(self):
        if self._sessions_collection is None:
            if self._collection is None:
                self._get_collection()
            self._sessions_collection = self._client[self.db_name]["chat_sessions"]
            self._sessions_collection.create_index([("session_id", ASCENDING)], unique=True)
            self._sessions_collection.create_index([("owner_id", ASCENDING)])
        return self._sessions_collection

    def _get_collection(self):
        if self._collection is None:
            self._client = MongoClient(self.mongo_url, serverSelectionTimeoutMS=3000, connectTimeoutMS=3000)
            db = self._client[self.db_name]
            self._collection = db["chat_message"]
            self._collection.create_index([("session_id", ASCENDING), ("ts", DESCENDING)])
        return self._collection

    # ---------- 会话归属（chat_sessions 集合） ----------
    def claim_session_sync(self, session_id: str, owner_id: str) -> bool:
        """将会话绑定到 owner_id；已绑定给他人返回 False（幂等，不覆盖原归属）。"""
        col = self._get_sessions_collection()
        try:
            doc = col.find_one_and_update(
                {"session_id": session_id},
                {"$setOnInsert": {"session_id": session_id, "owner_id": owner_id, "created_at": time.time()}},
                upsert=True,
                return_document=ReturnDocument.AFTER,
            )
        except DuplicateKeyError:
            doc = col.find_one({"session_id": session_id})
        return bool(doc and doc.get("owner_id") == owner_id)

    async def claim_session(self, session_id: str, owner_id: str) -> bool:
        return await asyncio.to_thread(self.claim_session_sync, session_id, owner_id)

    def get_session_owner_sync(self, session_id: str) -> str | None:
        doc = self._get_sessions_collection().find_one({"session_id": session_id}, {"owner_id": 1})
        return (doc or {}).get("owner_id")

    async def get_session_owner(self, session_id: str) -> str | None:
        return await asyncio.to_thread(self.get_session_owner_sync, session_id)

    # ---------- 写入 ----------
    def save_message_sync(
        self,
        session_id: str,
        role: str,
        content: str,
        *,
        intent: str = "",
        rewritten_query: str = "",
        entities: list | None = None,
        citations: list | None = None,
        image_urls: list | None = None,
        refused: bool = False,
        ticket_id: str | None = None,
        extra: dict | None = None,
    ) -> str:
        col = self._get_collection()
        doc: dict[str, Any] = {
            "session_id": session_id,
            "role": role,
            "content": content,
            "text": content,  # 兼容旧字段
            "intent": intent,
            "rewritten_query": rewritten_query,
            "entities": entities or [],
            "citations": citations or [],
            "image_urls": image_urls or [],
            "refused": bool(refused),
            "ticket_id": ticket_id,
            "ts": time.time(),
        }
        if extra:
            doc.update(extra)
        result = col.insert_one(doc)
        return str(result.inserted_id)

    async def save_message(self, session_id: str, role: str, content: str, **kwargs) -> str:
        return await asyncio.to_thread(self.save_message_sync, session_id, role, content, **kwargs)

    async def append_turn(self, session_id: str, user_message: str, answer: str, citations: list | None = None, **kwargs) -> None:
        await self.save_message(session_id, "user", user_message)
        await self.save_message(session_id, "assistant", answer, citations=citations or [], **kwargs)

    # ---------- 读取 ----------
    def get_messages_sync(self, session_id: str, limit: int = 100) -> list[dict]:
        col = self._get_collection()
        cursor = col.find({"session_id": session_id}).sort("ts", DESCENDING).limit(limit)
        docs = [_serialize(d) for d in cursor]
        docs.reverse()
        return docs

    async def get_messages(self, session_id: str, limit: int = 100) -> list[dict]:
        return await asyncio.to_thread(self.get_messages_sync, session_id, limit)

    def get_history_sync(self, session_id: str, limit: int = 12) -> list[dict]:
        """返回按时间正序的 [{role, content}]，agent 角色映射为 assistant 供 LLM 使用。"""
        docs = self.get_messages_sync(session_id, limit)
        history = []
        for doc in docs:
            role = doc.get("role")
            if role == "agent":
                role = "assistant"
            if role not in {"user", "assistant"}:
                continue
            content = doc.get("content") or doc.get("text") or ""
            if content:
                history.append({"role": role, "content": content})
        return history

    async def get_history(self, session_id: str, limit: int = 12) -> list[dict]:
        return await asyncio.to_thread(self.get_history_sync, session_id, limit)

    async def count_consecutive_refusals(self, session_id: str) -> int:
        docs = await asyncio.to_thread(self.get_messages_sync, session_id, 12)
        count = 0
        for doc in reversed(docs):
            if doc.get("role") == "user":
                continue
            if doc.get("role") == "assistant" and doc.get("refused"):
                count += 1
            else:
                break
        return count

    async def clear_history(self, session_id: str) -> int:
        def _clear() -> int:
            result = self._get_collection().delete_many({"session_id": session_id})
            return int(result.deleted_count)

        return await asyncio.to_thread(_clear)

    async def ping(self) -> bool:
        def _check() -> bool:
            self._client = MongoClient(self.mongo_url, serverSelectionTimeoutMS=2000, connectTimeoutMS=2000)
            self._client.admin.command("ping")
            return True

        try:
            return await asyncio.to_thread(_check)
        except Exception as exc:
            logger.warning("MongoDB 连接失败：%s", exc)
            return False


_history_store: MongoHistoryStore | None = None


def get_history_store() -> MongoHistoryStore:
    global _history_store
    if _history_store is None:
        _history_store = MongoHistoryStore()
    return _history_store

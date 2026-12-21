"""MongoDB 人工转接工单存储（handoff_tickets 集合）。

工单字段：
    ticket_id(唯一，T+时间+随机) / session_id / reason / priority(high|normal) /
    status(queued → accepted → closed) / summary(转接摘要) / context(query+transcript) /
    messages(坐席回复列表) / assigned_agent / resolution / resume_bot /
    created_at / accepted_at / closed_at

主要方法（async，内部 to_thread）：
    create_ticket / get_ticket / list_tickets(status, limit)
    accept_ticket(ticket_id, agent_id)   : 已关闭工单/已被其他坐席接单拒绝（ValueError），重复接单保留首次时间
    add_agent_message(ticket_id, content, agent_id)
    close_ticket(ticket_id, resolution, resume_bot)
    ping()
"""
from __future__ import annotations

import asyncio
import os
import time
import uuid
from datetime import datetime

from dotenv import load_dotenv
from pymongo import DESCENDING, MongoClient

from config.app_config import ROOT_DIR
from utils.logger import get_logger

load_dotenv(ROOT_DIR / ".env")
logger = get_logger("utils.mongo_handoff")


def _serialize(doc: dict | None) -> dict | None:
    if not doc:
        return None
    doc = dict(doc)
    if "_id" in doc:
        doc["id"] = str(doc.pop("_id"))
    return doc


class MongoHandoffStore:
    def __init__(self, mongo_url: str | None = None, db_name: str | None = None):
        self.mongo_url = mongo_url or os.getenv("MONGO_URL", "mongodb://localhost:27017")
        self.db_name = db_name or os.getenv("MONGO_DB_NAME", "travel_kb")
        self._client = None
        self._collection = None

    def _get_collection(self):
        if self._collection is None:
            self._client = MongoClient(self.mongo_url, serverSelectionTimeoutMS=3000, connectTimeoutMS=3000)
            self._collection = self._client[self.db_name]["handoff_tickets"]
            self._collection.create_index([("session_id", 1), ("created_at", DESCENDING)])
            self._collection.create_index([("ticket_id", 1)], unique=True)
        return self._collection

    def create_ticket_sync(
        self,
        session_id: str,
        reason: str,
        summary: str,
        context: dict | None = None,
        priority: str = "normal",
    ) -> dict:
        col = self._get_collection()
        ticket_id = "T" + datetime.now().strftime("%Y%m%d%H%M%S") + uuid.uuid4().hex[:4].upper()
        doc = {
            "ticket_id": ticket_id,
            "session_id": session_id,
            "reason": reason,
            "priority": priority,
            "status": "queued",
            "summary": summary,
            "context": context or {},
            "messages": [],
            "assigned_agent": None,
            "resolution": "",
            "resume_bot": True,
            "created_at": time.time(),
            "accepted_at": None,
            "closed_at": None,
        }
        col.insert_one(doc)
        doc.pop("_id", None)
        return doc

    async def create_ticket(self, session_id: str, reason: str, summary: str, context: dict | None = None, priority: str = "normal") -> dict:
        return await asyncio.to_thread(self.create_ticket_sync, session_id, reason, summary, context, priority)

    async def get_ticket(self, ticket_id: str) -> dict | None:
        def _get():
            return _serialize(self._get_collection().find_one({"ticket_id": ticket_id}))

        return await asyncio.to_thread(_get)

    async def list_tickets(self, status: str | None = None, limit: int = 50) -> list[dict]:
        def _list():
            query = {"status": status} if status else {}
            cursor = self._get_collection().find(query).sort("created_at", DESCENDING).limit(limit)
            return [_serialize(d) for d in cursor]

        return await asyncio.to_thread(_list)

    async def accept_ticket(self, ticket_id: str, agent_id: str = "agent") -> dict | None:
        def _accept():
            col = self._get_collection()
            doc = col.find_one({"ticket_id": ticket_id})
            if not doc:
                return None
            if doc.get("status") == "closed":
                raise ValueError("工单已关闭，无法接单")
            assigned = doc.get("assigned_agent")
            if doc.get("status") == "accepted" and assigned and assigned != agent_id:
                raise ValueError(f"工单已被其他坐席（{assigned}）接单")
            col.update_one(
                {"ticket_id": ticket_id},
                {"$set": {"status": "accepted", "assigned_agent": agent_id, "accepted_at": doc.get("accepted_at") or time.time()}},
            )
            return _serialize(col.find_one({"ticket_id": ticket_id}))

        return await asyncio.to_thread(_accept)

    async def add_agent_message(self, ticket_id: str, content: str, agent_id: str = "agent") -> dict | None:
        def _add():
            col = self._get_collection()
            message = {"role": "agent", "content": content, "agent_id": agent_id, "ts": time.time()}
            result = col.update_one({"ticket_id": ticket_id}, {"$push": {"messages": message}})
            if result.matched_count == 0:
                return None
            return _serialize(col.find_one({"ticket_id": ticket_id}))

        return await asyncio.to_thread(_add)

    async def close_ticket(self, ticket_id: str, resolution: str = "", resume_bot: bool = True) -> dict | None:
        def _close():
            col = self._get_collection()
            result = col.update_one(
                {"ticket_id": ticket_id},
                {"$set": {"status": "closed", "resolution": resolution, "resume_bot": resume_bot, "closed_at": time.time()}},
            )
            if result.matched_count == 0:
                return None
            return _serialize(col.find_one({"ticket_id": ticket_id}))

        return await asyncio.to_thread(_close)

    async def ping(self) -> bool:
        def _check() -> bool:
            client = MongoClient(self.mongo_url, serverSelectionTimeoutMS=2000, connectTimeoutMS=2000)
            try:
                client.admin.command("ping")
                return True
            finally:
                client.close()

        try:
            return await asyncio.to_thread(_check)
        except Exception as exc:
            logger.warning("MongoDB 连接失败：%s", exc)
            return False


_handoff_store: MongoHandoffStore | None = None


def get_handoff_store() -> MongoHandoffStore:
    global _handoff_store
    if _handoff_store is None:
        _handoff_store = MongoHandoffStore()
    return _handoff_store

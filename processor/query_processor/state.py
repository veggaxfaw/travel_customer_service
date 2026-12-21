"""查询流程共享状态。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class QueryState:
    query: str
    session_id: str = ""
    request_id: str = ""
    history: list[dict[str, Any]] = field(default_factory=list)
    intent: str = ""
    entities: list[dict[str, Any]] = field(default_factory=list)
    filters: dict[str, Any] = field(default_factory=dict)
    rewritten_query: str = ""
    dense_sparse_results: list[dict[str, Any]] = field(default_factory=list)
    hyde_results: list[dict[str, Any]] = field(default_factory=list)
    web_results: list[dict[str, Any]] = field(default_factory=list)
    fused_results: list[dict[str, Any]] = field(default_factory=list)
    reranked_results: list[dict[str, Any]] = field(default_factory=list)
    answer: str = ""
    citations: list[dict[str, Any]] = field(default_factory=list)
    image_urls: list[str] = field(default_factory=list)
    refused: bool = False
    handoff_ticket: dict[str, Any] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)
    status: str = "received"
    error: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_request(cls, request: dict) -> "QueryState":
        return cls(
            query=str(request.get("query", request.get("message", "")) or "").strip(),
            session_id=str(request.get("session_id", "") or ""),
            request_id=str(request.get("request_id", "") or ""),
        )

    def add_candidates(self, source: str, rows: list[dict]):
        mapping = {"dense": "dense_sparse_results", "hyde": "hyde_results", "web": "web_results"}
        setattr(self, mapping.get(source, "fused_results"), rows)

    def to_response(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "request_id": self.request_id,
            "intent": self.intent,
            "entities": [e.get("name", "") for e in self.entities],
            "rewritten_query": self.rewritten_query,
            "answer": self.answer,
            "citations": self.citations,
            "image_urls": self.image_urls,
            "refused": self.refused,
            "handoff_ticket": self.handoff_ticket,
            "status": self.status,
            "error": self.error,
        }

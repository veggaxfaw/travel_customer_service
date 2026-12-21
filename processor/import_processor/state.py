"""导入流程共享状态：每个节点读取和补充同一个状态对象。"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4


@dataclass
class ImportState:
    task_id: str
    file_title: str = ""
    file_name: str = ""
    file_type: str = ""
    content: bytes = b""
    source_path: str = ""
    markdown: str = ""
    markdown_path: str = ""
    image_assets: list[dict[str, Any]] = field(default_factory=list)
    chunks: list[dict[str, Any]] = field(default_factory=list)
    entities: list[dict[str, Any]] = field(default_factory=list)
    status: str = "pending"
    current_node: str = ""
    error: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    @classmethod
    def from_upload(cls, file_name: str, content: bytes, task_id: str = ""):
        return cls(
            task_id=task_id or str(uuid4()),
            file_name=file_name,
            file_title=file_name.rsplit(".", 1)[0],
            content=content,
        )

    def update_status(self, status: str, **data):
        self.status, self.updated_at = status, datetime.now(timezone.utc).isoformat()
        for key, value in data.items():
            setattr(self, key, value)
        return self

    def to_result(self) -> dict[str, Any]:
        """返回适合 API 展示的摘要，不包含原始文件字节。"""
        return {
            "task_id": self.task_id,
            "file_name": self.file_name,
            "file_title": self.file_title,
            "file_type": self.file_type,
            "status": self.status,
            "current_node": self.current_node,
            "chunk_count": len(self.chunks),
            "entity_count": len(self.entities),
            "image_count": len(self.image_assets),
            "entities": [e.get("name", "") for e in self.entities],
            "category": self.metadata.get("category", ""),
            "city": self.metadata.get("city", ""),
            "error": self.error,
            "source_path": self.source_path,
        }

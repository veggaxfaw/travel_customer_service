"""Milvus 封装：kb_chunks / kb_entities 两个集合的建表、幂等写入与混合检索。

集合设计（与上个项目一致）：
    travel_kb_chunks：切片正文 + 元数据（file_title/heading_path/entity_name/category/city）
                      + dense_vector(1024, COSINE) + sparse_vector(IP)
    travel_kb_entities：旅游实体名称/类型/别名/文档信息 + dense/sparse 向量（用于查询时实体对齐）

核心方法：
    replace_by_file_title(file_title, rows) : 先按 file_title 删除旧切片再批量插入（幂等覆盖）
    upsert_entities(records)                : 先按 file_title 删除旧实体再插入
    hybrid_search(query_text, filters, top_k, embedder)
        : 内部把查询文本向量化，dense 用 COSINE、sparse 用 IP，
          通过 WeightedRanker(0.8, 0.2, norm_score=True) 融合后返回 Top-K；
          filters 支持 entity_names（entity_name in [...]）、city、category、file_title
    search_entities(query_text, top_k, embedder) : 在实体集合上做同样的混合检索

注意：返回给检索管线的每行会把 source 统一标为 "local"，原文件来源保留在 file_name 字段；
这样与网页结果（source="web"）区分，同时引用卡片仍能展示文件名。
"""
from __future__ import annotations

import asyncio
import json
from typing import Any

from config.milvus_config import MilvusConfig, load_milvus_config
from utils.logger import get_logger

logger = get_logger("utils.milvus")

CHUNK_OUTPUT_FIELDS = [
    "chunk_id", "content", "title", "heading_path", "parent_title", "part",
    "chunk_index", "file_title", "source", "entity_name", "category", "city",
]
ENTITY_OUTPUT_FIELDS = ["entity_name", "entity_type", "aliases", "file_title", "category", "city"]


def escape_milvus_string(value: Any) -> str:
    return str(value).replace("\\", "\\\\").replace('"', '\\"').replace("'", "\\'")


def _truncate(value: Any, limit: int) -> str:
    text = "" if value is None else str(value)
    return text[:limit]


def _sparse_to_dict(sparse: Any) -> dict[int, float]:
    if isinstance(sparse, dict):
        return {int(k): float(v) for k, v in sparse.items()}
    if hasattr(sparse, "indices") and hasattr(sparse, "data"):
        return {int(k): float(v) for k, v in zip(sparse.indices, sparse.data)}
    return {}


def _hit_field(hit: Any, field: str) -> Any:
    entity = getattr(hit, "entity", None)
    if entity is not None:
        if hasattr(entity, "get"):
            value = entity.get(field)
            if value is not None:
                return value
        try:
            return entity[field]
        except Exception:
            pass
    if isinstance(hit, dict):
        if field in hit:
            return hit[field]
        nested = hit.get("entity")
        if isinstance(nested, dict):
            return nested.get(field)
    return getattr(hit, field, None)


def _hit_distance(hit: Any) -> float:
    if isinstance(hit, dict):
        return float(hit.get("distance", hit.get("score", 0.0)) or 0.0)
    try:
        return float(hit.get("distance", 0.0))
    except Exception:
        return float(getattr(hit, "distance", 0.0) or 0.0)


class MilvusStore:
    def __init__(self, config: MilvusConfig | None = None, dim: int = 1024):
        self.config = config or load_milvus_config()
        self.dim = dim
        self._client = None

    # ---------- 连接与建表 ----------
    def _get_client(self):
        if self._client is None:
            try:
                from pymilvus import MilvusClient
            except ImportError as exc:  # pragma: no cover
                raise RuntimeError("缺少依赖 pymilvus，请执行 pip install -r requirements.txt") from exc
            self._client = MilvusClient(uri=self.config.uri)
        return self._client

    def _build_sparse_index(self, index_params, field_name: str = "sparse_vector"):
        index_params.add_index(
            field_name=field_name,
            index_name=f"{field_name}_index",
            index_type="SPARSE_INVERTED_INDEX",
            metric_type="IP",
            params={"inverted_index_algo": "DAAT_MAXSCORE", "normalize": True, "quantization": "none"},
        )

    def _ensure_chunks_collection_sync(self, dim: int | None = None):
        from pymilvus import DataType

        client = self._get_client()
        name = self.config.chunks_collection
        if client.has_collection(name):
            return
        dim = dim or self.dim
        schema = client.create_schema(auto_id=True, enable_dynamic_field=True)
        schema.add_field(field_name="pk", datatype=DataType.INT64, is_primary=True, auto_id=True)
        schema.add_field(field_name="chunk_id", datatype=DataType.VARCHAR, max_length=256)
        schema.add_field(field_name="content", datatype=DataType.VARCHAR, max_length=65535)
        schema.add_field(field_name="title", datatype=DataType.VARCHAR, max_length=512)
        schema.add_field(field_name="heading_path", datatype=DataType.VARCHAR, max_length=1024)
        schema.add_field(field_name="parent_title", datatype=DataType.VARCHAR, max_length=1024)
        schema.add_field(field_name="part", datatype=DataType.INT32)
        schema.add_field(field_name="chunk_index", datatype=DataType.INT32)
        schema.add_field(field_name="file_title", datatype=DataType.VARCHAR, max_length=512)
        schema.add_field(field_name="source", datatype=DataType.VARCHAR, max_length=512)
        schema.add_field(field_name="entity_name", datatype=DataType.VARCHAR, max_length=512)
        schema.add_field(field_name="category", datatype=DataType.VARCHAR, max_length=64)
        schema.add_field(field_name="city", datatype=DataType.VARCHAR, max_length=64)
        schema.add_field(field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=dim)
        schema.add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR)

        index_params = client.prepare_index_params()
        index_params.add_index(
            field_name="dense_vector", index_name="dense_vector_index", index_type="AUTOINDEX",
            metric_type="COSINE",
        )
        self._build_sparse_index(index_params)
        client.create_collection(collection_name=name, schema=schema, index_params=index_params)

    def _ensure_entities_collection_sync(self, dim: int | None = None):
        from pymilvus import DataType

        client = self._get_client()
        name = self.config.entity_collection
        if client.has_collection(name):
            return
        dim = dim or self.dim
        schema = client.create_schema(auto_id=True, enable_dynamic_field=True)
        schema.add_field(field_name="pk", datatype=DataType.INT64, is_primary=True, auto_id=True)
        schema.add_field(field_name="entity_name", datatype=DataType.VARCHAR, max_length=512)
        schema.add_field(field_name="entity_type", datatype=DataType.VARCHAR, max_length=64)
        schema.add_field(field_name="aliases", datatype=DataType.VARCHAR, max_length=1024)
        schema.add_field(field_name="file_title", datatype=DataType.VARCHAR, max_length=512)
        schema.add_field(field_name="category", datatype=DataType.VARCHAR, max_length=64)
        schema.add_field(field_name="city", datatype=DataType.VARCHAR, max_length=64)
        schema.add_field(field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=dim)
        schema.add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR)

        index_params = client.prepare_index_params()
        index_params.add_index(
            field_name="dense_vector", index_name="dense_vector_index", index_type="AUTOINDEX",
            metric_type="COSINE",
        )
        self._build_sparse_index(index_params)
        client.create_collection(collection_name=name, schema=schema, index_params=index_params)

    # ---------- 写入 ----------
    @staticmethod
    def _chunk_row(row: dict) -> dict:
        return {
            "chunk_id": _truncate(row.get("chunk_id") or f"{row.get('file_title', '')}#{row.get('chunk_index', 0)}", 256),
            "content": _truncate(row.get("content", ""), 65500),
            "title": _truncate(row.get("title") or row.get("heading_path", ""), 500),
            "heading_path": _truncate(row.get("heading_path", ""), 1000),
            "parent_title": _truncate(row.get("parent_title") or row.get("heading_path", ""), 1000),
            "part": int(row.get("part", 0) or 0),
            "chunk_index": int(row.get("chunk_index", 0) or 0),
            "file_title": _truncate(row.get("file_title", ""), 500),
            "source": _truncate(row.get("source", ""), 500),
            "entity_name": _truncate(row.get("entity_name", ""), 500),
            "category": _truncate(row.get("category", ""), 64),
            "city": _truncate(row.get("city", ""), 64),
            "dense_vector": [float(v) for v in row.get("dense_vector", [])],
            "sparse_vector": _sparse_to_dict(row.get("sparse_vector", {})),
        }

    def replace_by_file_title_sync(self, file_title: str, rows: list[dict]) -> int:
        if not rows:
            return 0
        dim = len(rows[0].get("dense_vector") or []) or self.dim
        self._ensure_chunks_collection_sync(dim)
        client = self._get_client()
        safe = escape_milvus_string(file_title)
        try:
            client.delete(collection_name=self.config.chunks_collection, filter=f'file_title == "{safe}"')
        except Exception as exc:
            logger.warning("清理旧切片失败（可忽略）：%s", exc)
        data = [self._chunk_row(row) for row in rows]
        client.insert(collection_name=self.config.chunks_collection, data=data)
        return len(data)

    def upsert_entities_sync(self, records: list[dict]) -> int:
        if not records:
            return 0
        dim = len(records[0].get("dense_vector") or []) or self.dim
        self._ensure_entities_collection_sync(dim)
        client = self._get_client()
        file_titles = {str(r.get("file_title", "")) for r in records if r.get("file_title")}
        for title in file_titles:
            try:
                client.delete(
                    collection_name=self.config.entity_collection,
                    filter=f'file_title == "{escape_milvus_string(title)}"',
                )
            except Exception as exc:
                logger.warning("清理旧实体失败（可忽略）：%s", exc)
        data = []
        for r in records:
            data.append({
                "entity_name": _truncate(r.get("name") or r.get("entity_name", ""), 500),
                "entity_type": _truncate(r.get("type") or r.get("entity_type", ""), 64),
                "aliases": _truncate(json.dumps(r.get("aliases") or [], ensure_ascii=False), 1000),
                "file_title": _truncate(r.get("file_title", ""), 500),
                "category": _truncate(r.get("category", ""), 64),
                "city": _truncate(r.get("city", ""), 64),
                "dense_vector": [float(v) for v in r.get("dense_vector", [])],
                "sparse_vector": _sparse_to_dict(r.get("sparse_vector", {})),
            })
        client.insert(collection_name=self.config.entity_collection, data=data)
        return len(data)

    async def replace_by_file_title(self, file_title: str, rows: list[dict]) -> int:
        return await asyncio.to_thread(self.replace_by_file_title_sync, file_title, rows)

    async def upsert_entities(self, records: list[dict]) -> int:
        return await asyncio.to_thread(self.upsert_entities_sync, records)

    # ---------- 检索 ----------
    def _build_filter(self, filters: dict | None) -> str | None:
        if not filters:
            return None
        parts: list[str] = []
        entity_names = filters.get("entity_names")
        if entity_names is None and filters.get("entities"):
            entity_names = filters.get("entities")
        if entity_names:
            values = ", ".join(f'"{escape_milvus_string(v)}"' for v in entity_names if v)
            if values:
                parts.append(f"entity_name in [{values}]")
        for field in ("city", "category", "file_title"):
            value = filters.get(field)
            if value:
                parts.append(f'{field} == "{escape_milvus_string(value)}"')
        return " and ".join(parts) if parts else None

    def _hybrid_search_sync(
        self,
        collection_name: str,
        dense_vector: list[float],
        sparse_vector: dict[int, float],
        expr: str | None,
        top_k: int,
        output_fields: list[str],
    ) -> list[dict]:
        from pymilvus import AnnSearchRequest, WeightedRanker

        client = self._get_client()
        if not client.has_collection(collection_name):
            return []
        dense_req = AnnSearchRequest(
            data=[dense_vector], anns_field="dense_vector",
            param={"metric_type": "COSINE"}, expr=expr, limit=top_k,
        )
        sparse_req = AnnSearchRequest(
            data=[sparse_vector], anns_field="sparse_vector",
            param={"metric_type": "IP"}, expr=expr, limit=top_k,
        )
        ranker = WeightedRanker(
            self.config.dense_weight, self.config.sparse_weight, norm_score=True
        )
        res = client.hybrid_search(
            collection_name=collection_name,
            reqs=[dense_req, sparse_req],
            ranker=ranker,
            limit=top_k,
            output_fields=output_fields,
        )
        if not res:
            return []
        rows = []
        for hit in res[0]:
            row = {field: _hit_field(hit, field) for field in output_fields}
            row["score"] = _hit_distance(hit)
            rows.append(row)
        return rows

    async def _embed_query(self, query: str, embedder) -> tuple[list[float], dict[int, float]]:
        if embedder is None:
            from utils.embedding_utils import get_embedding_client

            embedder = get_embedding_client()
        embedded = await embedder.embed([query], is_query=False)
        return embedded["dense"][0], embedded["sparse"][0]

    async def hybrid_search(
        self, query_text: str, filters: dict | None = None, top_k: int = 8, embedder=None,
        *, dense_vector: list[float] | None = None, sparse_vector: dict | None = None,
    ) -> list[dict]:
        if dense_vector is None or sparse_vector is None:
            dense_vector, sparse_vector = await self._embed_query(query_text, embedder)
        expr = self._build_filter(filters)
        rows = await asyncio.to_thread(
            self._hybrid_search_sync, self.config.chunks_collection,
            dense_vector, _sparse_to_dict(sparse_vector), expr, top_k, CHUNK_OUTPUT_FIELDS,
        )
        normalized = []
        for r in rows:
            file_name = r.get("file_name") or r.get("source") or ""
            normalized.append({**r, "source": "local", "file_name": file_name})
        return normalized

    async def dense_search(self, text: str, filters: dict | None = None, top_k: int = 8, embedder=None) -> list[dict]:
        """兼容接口：单路检索也走混合检索，保证召回质量。"""
        return await self.hybrid_search(text, filters=filters, top_k=top_k, embedder=embedder)

    async def search_entities(self, query_text: str, top_k: int = 5, embedder=None) -> list[dict]:
        dense_vector, sparse_vector = await self._embed_query(query_text, embedder)
        rows = await asyncio.to_thread(
            self._hybrid_search_sync, self.config.entity_collection,
            dense_vector, _sparse_to_dict(sparse_vector), None, top_k, ENTITY_OUTPUT_FIELDS,
        )
        for row in rows:
            try:
                row["aliases"] = json.loads(row.get("aliases") or "[]")
            except Exception:
                row["aliases"] = []
        return rows

    async def ping(self) -> bool:
        def _check() -> bool:
            client = self._get_client()
            client.list_collections()
            return True

        try:
            return await asyncio.to_thread(_check)
        except Exception as exc:
            logger.warning("Milvus 连接失败：%s", exc)
            return False


_milvus_store: MilvusStore | None = None


def get_milvus_store() -> MilvusStore:
    global _milvus_store
    if _milvus_store is None:
        _milvus_store = MilvusStore()
    return _milvus_store

"""Neo4j 图数据库封装：连接、建表约束、图谱写入与查询。"""
from __future__ import annotations

import asyncio
import json
from typing import Any

from config.neo4j_config import Neo4jConfig, load_neo4j_config
from processor.kg_processor.schema import NODE_TYPES, REL_TYPES
from utils.logger import get_logger

logger = get_logger("utils.neo4j")


class Neo4jGraphStore:
    def __init__(self, config: Neo4jConfig | None = None):
        self.config = config or load_neo4j_config()
        self._driver = None

    # ---------- 连接 ----------
    def _get_driver(self):
        if self._driver is None:
            try:
                from neo4j import GraphDatabase
            except ImportError as exc:  # pragma: no cover
                raise RuntimeError("缺少依赖 neo4j，请执行 pip install neo4j") from exc
            self._driver = GraphDatabase.driver(
                self.config.uri, auth=(self.config.user, self.config.password)
            )
        return self._driver

    def _run_sync(self, query: str, params: dict | None = None) -> list[dict]:
        with self._get_driver().session(database=self.config.database) as session:
            result = session.run(query, params or {})
            return [row.data() for row in result]

    async def run(self, query: str, params: dict | None = None) -> list[dict]:
        return await asyncio.to_thread(self._run_sync, query, params)

    async def ping(self) -> bool:
        def _check() -> bool:
            self._get_driver().verify_connectivity()
            self._run_sync("RETURN 1 AS ok")
            return True

        try:
            return await asyncio.to_thread(_check)
        except Exception as exc:
            logger.warning("Neo4j 连接失败：%s", exc)
            return False

    # ---------- 结构与写入 ----------
    async def init_schema(self) -> None:
        """创建唯一约束与名称索引，保证幂等写入。"""
        await self.run(
            "CREATE CONSTRAINT entity_id IF NOT EXISTS "
            "FOR (n:Entity) REQUIRE n.id IS UNIQUE"
        )
        await self.run(
            "CREATE INDEX entity_name IF NOT EXISTS FOR (n:Entity) ON (n.name)"
        )

    async def clear_graph(self) -> None:
        await self.run("MATCH (n:Entity) DETACH DELETE n")

    async def replace_graph(self, nodes: list[dict], edges: list[dict]) -> dict[str, int]:
        """清空现有旅游图谱并写入新的节点与关系。"""
        await self.init_schema()
        await self.clear_graph()

        by_type: dict[str, list[dict]] = {}
        for node in nodes:
            ntype = str(node.get("type") or "other").lower()
            if ntype not in NODE_TYPES:
                ntype = "other"
            by_type.setdefault(ntype, []).append({
                "id": node.get("id") or f"{ntype}:{node.get('name', '')}",
                "name": node.get("name", ""),
                "type": ntype,
                "description": node.get("description", ""),
                "aliases": list(node.get("aliases") or []),
                "attributes_json": json.dumps(node.get("attributes") or {}, ensure_ascii=False),
                "sources_json": json.dumps(node.get("sources") or [], ensure_ascii=False),
            })

        for ntype, rows in by_type.items():
            label = NODE_TYPES[ntype]
            await self.run(
                f"UNWIND $rows AS row "
                f"MERGE (n:Entity {{id: row.id}}) "
                f"SET n.name = row.name, n.type = row.type, n.description = row.description, "
                f"n.aliases = row.aliases, n.attributes_json = row.attributes_json, "
                f"n.sources_json = row.sources_json, n:{label}",
                {"rows": rows},
            )

        by_rel: dict[str, list[dict]] = {}
        for edge in edges:
            rtype = str(edge.get("type") or "RELATED_TO").upper()
            if rtype not in REL_TYPES:
                rtype = "RELATED_TO"
            by_rel.setdefault(rtype, []).append({
                "source": edge.get("source", ""),
                "target": edge.get("target", ""),
                "description": edge.get("description", ""),
                "properties_json": json.dumps(edge.get("properties") or {}, ensure_ascii=False),
                "sources_json": json.dumps(edge.get("sources") or [], ensure_ascii=False),
            })

        for rtype, rows in by_rel.items():
            await self.run(
                f"UNWIND $rows AS row "
                f"MATCH (a:Entity {{id: row.source}}), (b:Entity {{id: row.target}}) "
                f"MERGE (a)-[r:{rtype}]->(b) "
                f"SET r.description = row.description, r.properties_json = row.properties_json, "
                f"r.sources_json = row.sources_json",
                {"rows": rows},
            )

        return {"nodes": len(nodes), "edges": len(edges)}

    # ---------- 查询 ----------
    @staticmethod
    def _node_row(row: dict) -> dict:
        alias = row.get("aliases") or []
        if isinstance(alias, str):
            alias = []
        try:
            attributes = json.loads(row.get("attributes_json") or "{}")
        except Exception:
            attributes = {}
        try:
            sources = json.loads(row.get("sources_json") or "[]")
        except Exception:
            sources = []
        return {
            "id": row.get("id"),
            "name": row.get("name"),
            "type": row.get("type"),
            "description": row.get("description") or "",
            "aliases": alias,
            "attributes": attributes,
            "sources": sources,
            "degree": row.get("degree", 0),
        }

    @staticmethod
    def _edge_row(row: dict) -> dict:
        try:
            properties = json.loads(row.get("properties_json") or "{}")
        except Exception:
            properties = {}
        try:
            sources = json.loads(row.get("sources_json") or "[]")
        except Exception:
            sources = []
        return {
            "source": row.get("source"),
            "target": row.get("target"),
            "type": row.get("type"),
            "description": row.get("description") or "",
            "properties": properties,
            "sources": sources,
        }

    async def get_graph(self, limit: int = 500) -> dict[str, Any]:
        limit = max(1, min(int(limit or 500), 2000))
        node_rows = await self.run(
            "MATCH (n:Entity) "
            "OPTIONAL MATCH (n)-[r]-() "
            "WITH n, count(r) AS degree "
            "RETURN n.id AS id, n.name AS name, n.type AS type, n.description AS description, "
            "n.aliases AS aliases, n.attributes_json AS attributes_json, "
            "n.sources_json AS sources_json, degree "
            "ORDER BY n.type, n.name LIMIT $limit",
            {"limit": limit},
        )
        nodes = [self._node_row(r) for r in node_rows]
        node_ids = {n["id"] for n in nodes}
        edge_rows = await self.run(
            "MATCH (a:Entity)-[r]->(b:Entity) "
            "RETURN a.id AS source, b.id AS target, type(r) AS type, r.description AS description, "
            "r.properties_json AS properties_json, r.sources_json AS sources_json LIMIT $limit",
            {"limit": max(limit * 4, 1000)},
        )
        edges = [
            e for e in (self._edge_row(r) for r in edge_rows)
            if e["source"] in node_ids and e["target"] in node_ids
        ]
        return {"nodes": nodes, "edges": edges}

    async def get_stats(self) -> dict[str, Any]:
        node_rows = await self.run(
            "MATCH (n:Entity) RETURN n.type AS type, count(*) AS count ORDER BY count DESC"
        )
        rel_rows = await self.run(
            "MATCH (:Entity)-[r]->(:Entity) RETURN type(r) AS type, count(*) AS count ORDER BY count DESC"
        )
        node_types = {row["type"]: row["count"] for row in node_rows}
        rel_types = {row["type"]: row["count"] for row in rel_rows}
        return {
            "node_count": sum(node_types.values()),
            "edge_count": sum(rel_types.values()),
            "node_types": node_types,
            "edge_types": rel_types,
        }

    async def search_entities(self, keyword: str, limit: int = 20) -> list[dict]:
        kw = (keyword or "").strip()
        if not kw:
            return []
        rows = await self.run(
            "MATCH (n:Entity) "
            "WHERE toLower(n.name) CONTAINS toLower($kw) "
            "OR toLower(coalesce(n.description, '')) CONTAINS toLower($kw) "
            "OPTIONAL MATCH (n)-[r]-() "
            "WITH n, count(r) AS degree "
            "RETURN n.id AS id, n.name AS name, n.type AS type, n.description AS description, "
            "n.aliases AS aliases, n.attributes_json AS attributes_json, "
            "n.sources_json AS sources_json, degree "
            "ORDER BY CASE WHEN toLower(n.name) = toLower($kw) THEN 0 "
            "WHEN toLower(n.name) STARTS WITH toLower($kw) THEN 1 ELSE 2 END, degree DESC "
            "LIMIT $limit",
            {"kw": kw, "limit": max(1, min(int(limit or 20), 100))},
        )
        return [self._node_row(r) for r in rows]

    async def get_entity_detail(self, name: str) -> dict[str, Any] | None:
        rows = await self.run(
            "MATCH (n:Entity) WHERE n.name = $name OR n.id = $name "
            "RETURN n.id AS id, n.name AS name, n.type AS type, n.description AS description, "
            "n.aliases AS aliases, n.attributes_json AS attributes_json, "
            "n.sources_json AS sources_json LIMIT 1",
            {"name": name},
        )
        if not rows:
            return None
        node = self._node_row(rows[0])
        out_rows = await self.run(
            "MATCH (n:Entity {id: $id})-[r]->(m:Entity) "
            "RETURN m.id AS id, m.name AS name, m.type AS type, m.description AS description, "
            "type(r) AS rel_type, r.description AS rel_description, r.properties_json AS properties_json, "
            "r.sources_json AS sources_json",
            {"id": node["id"]},
        )
        in_rows = await self.run(
            "MATCH (m:Entity)-[r]->(n:Entity {id: $id}) "
            "RETURN m.id AS id, m.name AS name, m.type AS type, m.description AS description, "
            "type(r) AS rel_type, r.description AS rel_description, r.properties_json AS properties_json, "
            "r.sources_json AS sources_json",
            {"id": node["id"]},
        )
        neighbors = []
        for row in out_rows:
            neighbors.append({
                "direction": "out",
                "relation": row.get("rel_type"),
                "relation_description": row.get("rel_description") or "",
                "node": {"id": row.get("id"), "name": row.get("name"), "type": row.get("type"), "description": row.get("description") or ""},
            })
        for row in in_rows:
            neighbors.append({
                "direction": "in",
                "relation": row.get("rel_type"),
                "relation_description": row.get("rel_description") or "",
                "node": {"id": row.get("id"), "name": row.get("name"), "type": row.get("type"), "description": row.get("description") or ""},
            })
        return {"node": node, "neighbors": neighbors}

    async def close(self) -> None:
        if self._driver is not None:
            await asyncio.to_thread(self._driver.close)
            self._driver = None


_neo4j_store: Neo4jGraphStore | None = None


def get_neo4j_store() -> Neo4jGraphStore:
    global _neo4j_store
    if _neo4j_store is None:
        _neo4j_store = Neo4jGraphStore()
    return _neo4j_store

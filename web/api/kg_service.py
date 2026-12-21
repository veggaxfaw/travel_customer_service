"""知识图谱 API 路由：统计、整图、搜索与实体详情。"""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query

from utils.neo4j_utils import get_neo4j_store
from web.security import ROLE_ADMIN, require_roles

router = APIRouter(
    prefix="/api/kg",
    tags=["知识图谱"],
    dependencies=[Depends(require_roles(ROLE_ADMIN))],
)


def _store():
    return get_neo4j_store()


@router.get("/stats")
async def kg_stats():
    try:
        stats = await _store().get_stats()
        return {"code": 200, **stats}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Neo4j 查询失败：{exc}") from exc


@router.get("/graph")
async def kg_graph(limit: int = Query(500, ge=1, le=2000)):
    try:
        graph = await _store().get_graph(limit=limit)
        stats = await _store().get_stats()
        return {"code": 200, **stats, **graph}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Neo4j 查询失败：{exc}") from exc


@router.get("/search")
async def kg_search(q: str = Query("", max_length=200), limit: int = Query(20, ge=1, le=100)):
    try:
        items = await _store().search_entities(q, limit=limit)
        return {"code": 200, "query": q, "items": items}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Neo4j 查询失败：{exc}") from exc


@router.get("/entity/{name}")
async def kg_entity(name: str):
    try:
        detail = await _store().get_entity_detail(name)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Neo4j 查询失败：{exc}") from exc
    if not detail:
        raise HTTPException(status_code=404, detail=f"未找到实体：{name}")
    return {"code": 200, **detail}

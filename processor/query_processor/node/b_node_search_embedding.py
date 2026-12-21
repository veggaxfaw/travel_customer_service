"""常规 dense+sparse 混合召回节点 b_node_search_embedding（检索管线三路召回之一）。

流程（沿用上个项目）：
    1. 用改写后的独立问题（无改写则用原问题）；若已对齐出实体名且问题里没出现实体名，
       把实体名拼到查询串后面，提升命中率；
    2. 调用 MilvusStore.hybrid_search：
         - 内部先用 embedding 客户端把查询文本编码成 dense + sparse 向量；
         - dense 走 COSINE、sparse 走 IP，WeightedRanker(0.8, 0.2, norm_score=True) 融合；
         - 若 state.filters 有 entity_names（实体高置信对齐），用 expr 过滤 entity_name in [...]；
           没有实体时 filters 为空 → 全局检索（旅游通用问题/政策类问题的兜底）。
    3. 结果写入 state.dense_sparse_results，参与后续 RRF 融合。
"""
from __future__ import annotations


async def build_hybrid_query(query: str, entities: list[dict]) -> str:
    """构造混合检索查询文本：问题中未包含已确认实体名时，补充实体名关键词。"""
    names = [e.get("name", "") for e in (entities or []) if e.get("name")]
    if names and not any(name in query for name in names):
        return f"{query} {' '.join(names)}"
    return query


async def search_dense_sparse(query: str, filters: dict, top_k: int, milvus, embedder=None) -> list[dict]:
    """调用向量库做混合检索，并统一标记 source=local（用于引用来源区分本地/网页）。"""
    rows = await milvus.hybrid_search(query, filters=filters or {}, top_k=top_k, embedder=embedder)
    return [{**row, "source": row.get("source") or "local"} for row in (rows or [])]


async def search_embedding_node(state, milvus=None, top_k: int = 5, embedder=None):
    """节点入口：构造查询 → 混合检索 → 写入 state.dense_sparse_results。"""
    if milvus is None:
        raise RuntimeError("Milvus 检索客户端未配置")
    query = await build_hybrid_query(state.rewritten_query or state.query, state.entities)
    state.dense_sparse_results = await search_dense_sparse(query, state.filters, top_k, milvus, embedder)
    state.status = "retrieved"
    return state

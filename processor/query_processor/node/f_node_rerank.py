"""重排节点 f_node_rerank（完全沿用上个项目 `f_node_rerank.py` 的方法）。

流程：
    1. 合并多源文档：
         - 本地切片：来自 e_node_rrf 的 fused_results（已含 chunk_id/content），
           整理为 {content, title, chunk_id, url=None, source="local", ...原字段}；
         - 网页结果：来自 d_node_web_search_mcp 的 web_results（title/url/snippet），
           整理为 {content=snippet, title, chunk_id=None, url, source="web"}；
    2. 调用 DashScope qwen3-rerank（经注入的 reranker 适配器）对合并文档逐条打分；
       再按来源加权：本地知识库切片（source=local，官方指南）权重 0.8，联网结果
       （source=web）权重 0.2，最终分 = 模型相关性分 × 来源权重，按最终分降序排序；
    3. 断崖截断（_step_3_cliff_cutoff）：
         - 只在第 3~10 名之间检查相邻分差；
         - 绝对分差 ≥0.5 或相对分差 ≥25% 视为"断崖"，在该位置截断；
         - 无论是否找到断崖，至少保留前 3 条（候选不足 3 条时全部保留）。
    不额外设置最低分阈值 / 不降级为 RRF 分数（与上个项目一致；重排失败会抛出异常）。
"""
from __future__ import annotations

from utils.logger import get_logger

logger = get_logger("query.rerank")

# 断崖判定阈值（与上个项目完全一致）
CLIFF_ABS_GAP = 0.5    # 绝对分差阈值
CLIFF_REL_GAP = 0.25   # 相对分差阈值（分差 / 当前分数）

# 来源权重：本地知识库切片（官方指南）: 联网结果 = 8 : 2
LOCAL_SOURCE_WEIGHT = 0.8
WEB_SOURCE_WEIGHT = 0.2


def _merge_multi_source_docs(state) -> list[dict]:
    """合并本地 RRF 结果与 Web 搜索结果，统一成重排模型需要的字段格式。"""
    merged_docs: list[dict] = []

    # 本地 RRF 结果：source=local，无 url
    for rrf in state.fused_results or []:
        merged_docs.append({
            **rrf,
            "content": rrf.get("content", ""),
            "title": rrf.get("title") or rrf.get("entity_name") or rrf.get("file_title") or "",
            "chunk_id": rrf.get("chunk_id"),
            "url": None,
            "source": "local",
        })

    # 网页搜索结果：content 取 snippet，source=web，带 url
    for web_doc in state.web_results or []:
        snippet = web_doc.get("snippet") or web_doc.get("content") or ""
        merged_docs.append({
            **web_doc,
            "content": snippet,
            "snippet": snippet,
            "title": web_doc.get("title", ""),
            "chunk_id": None,
            "url": web_doc.get("url"),
            "source": "web",
        })

    return merged_docs


async def rerank_candidates(query: str, candidates: list[dict], reranker) -> list[dict]:
    """调用重排适配器（DashScopeReranker → dashscope.TextReRank），结合内容判断相关度。"""
    return await reranker.rerank(query, candidates)


def _source_weight(doc: dict) -> float:
    """返回候选来源权重：联网结果 0.2，其余（本地知识库切片）0.8。"""
    return WEB_SOURCE_WEIGHT if (doc.get("source") or "local") == "web" else LOCAL_SOURCE_WEIGHT


def apply_source_weights(reranked_docs: list[dict]) -> list[dict]:
    """按来源权重（本地 0.8 / 联网 0.2）对重排结果加权并降序排序。

    - 保留模型原始分到 raw_rerank_score，来源权重到 source_weight；
    - rerank_score 写入加权后的最终分（model_score * source_weight），供后续截断与引用使用。
    """
    weighted: list[dict] = []
    for doc in reranked_docs or []:
        raw_score = float(doc.get("rerank_score", doc.get("score", 0)) or 0)
        weight = _source_weight(doc)
        weighted.append({
            **doc,
            "raw_rerank_score": raw_score,
            "source_weight": weight,
            "rerank_score": round(raw_score * weight, 6),
        })
    return sorted(weighted, key=lambda x: float(x.get("rerank_score", 0) or 0), reverse=True)


def truncate_score_cliff(reranked_docs: list[dict]) -> list[dict]:
    """断崖截断（与上个项目 _step_3_cliff_cutoff 一致）。

    在已按分数降序排列的结果中，从第 3 名开始检查到第 10 名：
        abs_gap = current_score - next_score
        rel_gap = abs_gap / (abs(current_score) + 1e-6)
        若 abs_gap >= 0.5 或 rel_gap >= 0.25，则在 index+1 处截断。
    没有断崖时默认保留前 min(3, len) 条。
    """
    if not reranked_docs:
        return []
    upper_bound = min(len(reranked_docs), 10)
    lower_bound = min(3, len(reranked_docs))

    cutoff_pos = lower_bound
    for index in range(lower_bound - 1, upper_bound - 1):
        current_score = float(reranked_docs[index].get("rerank_score", reranked_docs[index].get("score", 0)) or 0)
        next_score = float(reranked_docs[index + 1].get("rerank_score", reranked_docs[index + 1].get("score", 0)) or 0)
        abs_gap = current_score - next_score
        rel_gap = abs_gap / (abs(current_score) + 1e-6)
        if abs_gap >= CLIFF_ABS_GAP or rel_gap >= CLIFF_REL_GAP:
            cutoff_pos = index + 1
            break
    return reranked_docs[:cutoff_pos]


async def rerank_node(state, reranker=None, top_n: int = 5, **_ignored):
    """节点入口：合并本地+网页文档 → 重排打分 → 降序 → 断崖截断 → state.reranked_results。

    参数说明：
        reranker：必须注入的重排适配器（需实现 async rerank(query, candidates) -> 带 rerank_score 的列表）；
        top_n   ：截断后再取前 top_n 条送入答案生成；
        **_ignored：兼容旧调用参数（min_score/cliff_delta 等不再使用，与上个项目一致）。
    """
    if reranker is None:
        raise RuntimeError("重排组件未配置（需要注入 DashScope reranker）")

    # 1. 合并本地 RRF 结果 + Web 结果
    merged_docs = _merge_multi_source_docs(state)
    if not merged_docs:
        state.reranked_results = []
        return state

    # 2. 调用重排模型打分（失败时直接抛异常，与上个项目一致，不静默降级），再按来源 8:2 加权排序
    query = state.rewritten_query or state.query
    reranked_docs = await rerank_candidates(query, merged_docs, reranker)
    reranked_docs = apply_source_weights(reranked_docs)

    # 3. 断崖截断，再取 Top-N
    cutoff_docs = truncate_score_cliff(reranked_docs)
    state.reranked_results = cutoff_docs[:top_n]
    state.status = "reranked"
    return state

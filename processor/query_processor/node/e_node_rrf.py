"""RRF（Reciprocal Rank Fusion）融合节点 e_node_rrf。

完全沿用上个项目 `e_node_rrf.py` 的做法：
    - 只融合两路本地召回结果：常规 dense+sparse 混合检索（b 节点）与 HyDE 检索（c 节点）；
    - 两路权重都为 1.0，k=60，最多保留 max_results=5 条；
    - Web 搜索（d 节点）不参与 RRF，而是在 f 节点重排时与本地 RRF 结果合并后统一打分。

计算方式：
    score(doc) = Σ 1.0 / (k + rank_source(doc))
    用 chunk_id 作为去重键；同一 chunk 被两路同时召回时只保留一份，分数累加。
"""
from __future__ import annotations


def _rrf_merge(rrf_inputs: list[tuple[list[dict], float]], k: int = 60, max_results: int | None = 5) -> list[dict]:
    """通用 RRF 合并（与上个项目的 _rrf_merge 逻辑一致）。

    rrf_inputs：[([文档列表], 权重), ...]，文档需带 chunk_id。
    返回按 RRF 分数降序排列的文档列表，每项带 rrf_score 字段。
    """
    chunk_scores: dict[str, float] = {}
    chunk_data: dict[str, dict] = {}

    for docs, weight in rrf_inputs:
        for rank, doc in enumerate(docs or []):
            # 去重键：优先 chunk_id；没有时退化为 (file_title, content)
            chunk_id = doc.get("chunk_id") or str((doc.get("file_title"), doc.get("content")))
            # rank 从 0 开始：1/(k+0) 为单路第一名得分
            chunk_scores[chunk_id] = chunk_scores.get(chunk_id, 0.0) + weight / (k + rank)
            chunk_data.setdefault(chunk_id, doc)

    unsorted = [(chunk_data[cid], score) for cid, score in chunk_scores.items()]
    sorted_results = sorted(unsorted, key=lambda x: x[1], reverse=True)
    merged = [{**doc, "rrf_score": score} for doc, score in sorted_results]
    return merged[:max_results] if max_results else merged


def rrf_node(state, k: int = 60):
    """节点入口：把常规检索与 HyDE 两路结果做 RRF 融合，写入 state.fused_results（最多 5 条）。"""
    dense_list = [row for row in (state.dense_sparse_results or [])]
    hyde_list = [row for row in (state.hyde_results or [])]
    state.fused_results = _rrf_merge([(dense_list, 1.0), (hyde_list, 1.0)], k=k, max_results=5)
    state.status = "fused"
    return state

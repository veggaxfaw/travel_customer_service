"""HyDE（Hypothetical Document Embedding）召回节点 c_node_search_hyde。

思路（沿用上个项目）：
    用户问题往往很短、口语化，直接向量化与知识库正文的向量分布差距较大。
    先让 LLM 写一段"假设性的标准回答"（HYDE_PROMPT），再把「改写问题 + 假设答案」
    拼在一起做 dense+sparse 混合检索，更容易召回语义相近的知识切片。

容错：
    HyDE 只是补充召回通道，LLM 或向量库失败时只记录 metadata["hyde_error"] 并置空结果，
    不影响常规检索分支继续回答。
"""
from __future__ import annotations

from processor.query_processor.prompt.hyde import HYDE_PROMPT
from utils.logger import get_logger

logger = get_logger("query.hyde")


async def generate_hypothetical_answer(query: str, entities: list[dict], llm) -> str:
    """让 LLM 生成一段针对该问题的假设性回答范文（不超过 300 字）。"""
    prompt = HYDE_PROMPT.format(query=query)
    return await llm.chat(prompt)


async def search_hyde(context_text: str, filters: dict, top_k: int, milvus, embedder=None) -> list[dict]:
    """用「问题 + 假设答案」文本做混合检索，与常规检索使用相同的实体过滤条件。"""
    rows = await milvus.hybrid_search(context_text, filters=filters or {}, top_k=top_k, embedder=embedder)
    return [{**row, "source": row.get("source") or "local"} for row in (rows or [])]


async def search_hyde_node(state, llm=None, milvus=None, enabled: bool = True, top_k: int = 5, embedder=None):
    """节点入口：生成假设答案 → 拼接上下文 → 混合检索 → state.hyde_results。"""
    # 开关关闭 / 无 LLM / 无向量库时直接跳过，返回空召回
    if not enabled or llm is None or milvus is None:
        state.hyde_results = []
        return state
    try:
        query = state.rewritten_query or state.query
        hypothesis = await generate_hypothetical_answer(query, state.entities, llm)
        state.metadata["hyde_doc"] = hypothesis  # 记录假设答案，便于调试
        # 关键：把原问题与假设答案拼在一起再向量化（与上个项目一致）
        context_text = f"{query} {hypothesis}"
        state.hyde_results = await search_hyde(context_text, state.filters, top_k, milvus, embedder)
    except Exception as exc:
        logger.warning("HyDE 通道失败，已跳过：%s", exc)
        state.metadata["hyde_error"] = str(exc)
        state.hyde_results = []
    return state

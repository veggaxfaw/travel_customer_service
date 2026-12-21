"""百炼 WebSearch MCP 联网召回节点 d_node_web_search_mcp（沿用上个项目 `d_node_web_search_mcp.py`）。

职责：
    调用百炼 WebSearch MCP 工具 `bailian_web_search`，把返回的 pages 归一化成
    上个项目约定的结构：[{title, url, snippet}]（过滤空 snippet）。
    Web 结果不参与 RRF，直接交给 f_node_rerank 与本地 RRF 结果合并后一起重排。

容错：
    未开启开关、未配置 MCP、调用超时或异常时只记录 metadata["web_search_error"]，
    返回空列表，不阻断知识库回答。
"""
from __future__ import annotations

from utils.logger import get_logger

logger = get_logger("query.web")


async def build_web_search_query(query: str, entities: list[dict]) -> str:
    """构造联网搜索 query：问题里没出现已确认实体名时补充实体名，提高搜索结果相关性。"""
    names = [e.get("name", "") for e in (entities or []) if e.get("name")]
    if names and not any(name in query for name in names):
        return f"{query} {' '.join(names)}"
    return query


def normalize_web_results(items: list[dict]) -> list[dict]:
    """把 MCP 返回的网页结果统一成 {title, url, snippet}，过滤没有摘要的条目。"""
    docs = []
    for item in items or []:
        snippet = str(item.get("snippet") or item.get("content") or "").strip()
        url = str(item.get("url") or "").strip()
        title = str(item.get("title") or "").strip()
        if not snippet:
            continue
        docs.append({"title": title, "url": url, "snippet": snippet})
    return docs


async def web_search_mcp_node(state, mcp=None, enabled: bool = False, timeout: int = 10):
    """节点入口：开关/配置检查 → 调用 MCP → 归一化 → 写入 state.web_results。"""
    state.web_results = []
    if not enabled or mcp is None:
        return state
    try:
        # 使用改写后的问题（结合历史消解指代）+ 实体名 作为搜索 query
        query = await build_web_search_query(state.rewritten_query or state.query, state.entities)
        items = await mcp.search(query, timeout=timeout)
        state.web_results = normalize_web_results(items)
        state.metadata["web_count"] = len(state.web_results)
    except Exception as exc:
        logger.warning("Web 搜索跳过：%s", exc)
        state.metadata["web_search_error"] = str(exc)
        state.web_results = []
    return state

"""查询管线编排入口：路由分发 + 三路并行召回 + RRF 融合 + 重排 + 生成。

整体流程（与上个项目 KBQueryWorkflow 的节点对应）：
    START
      └─ a_node_route_and_entity（读历史 / 路由 / 实体抽取与向量对齐 / 追问改写 / 保存用户消息）
           ├─ intent ∈ {handoff, complaint} → h_node_handoff（建工单 + 摘要 + 排队提示）
           ├─ intent == chitchat            → i_node_chitchat（陪聊）
           ├─ state.answer 已有预设值        → g_node_answer（输出实体歧义反问选项）
           ├─ intent == other               → g_node_answer（无候选，直接拒答）
           └─ kb_qa（默认）                 → 并行三路召回：
                 b_node_search_embedding（常规混合检索）
                 c_node_search_hyde（HyDE）
                 d_node_web_search_mcp（Web MCP，可开关）
               → e_node_rrf（RRF 融合）
               → f_node_rerank（qwen3-rerank + 断崖截断 + 阈值）
               → g_node_answer（带引用生成 / 校验 / 拒答 / 落库 / 事件）

任务进度：
    每个节点通过 _run_node / add_running_task / add_done_task 记录到 task_utils，
    便于调试与测试；耗时写入 state.metadata["node_ms"]。
"""
from __future__ import annotations

import asyncio
import time

from processor.query_processor.node.a_node_route_and_entity import route_and_entity_node
from processor.query_processor.node.b_node_search_embedding import search_embedding_node
from processor.query_processor.node.c_node_search_hyde import search_hyde_node
from processor.query_processor.node.d_node_web_search_mcp import web_search_mcp_node
from processor.query_processor.node.e_node_rrf import rrf_node
from processor.query_processor.node.f_node_rerank import rerank_node
from processor.query_processor.node.g_node_answer import answer_node
from processor.query_processor.node.h_node_handoff import handoff_node
from processor.query_processor.node.i_node_chitchat import chitchat_node
from processor.query_processor.state import QueryState
from config.app_config import load_app_config
from utils.logger import get_logger
from utils.task_utils import add_done_task, add_running_task

logger = get_logger("query.graph")


def build_query_graph(dependencies=None):
    """返回依赖字典（保留函数名以兼容统一调用风格）。"""
    return dependencies or {}


async def _run_node(state, task_key: str, name: str, coro_factory):
    """执行单个节点的包装器：记录 running/done 进度与耗时（毫秒）。"""
    add_running_task(task_key, name)
    started = time.perf_counter()
    result = await coro_factory()
    (state.metadata.setdefault("node_ms", {}))[name] = round((time.perf_counter() - started) * 1000, 2)
    add_done_task(task_key, name)
    return result


async def run_query(state: QueryState, dependencies=None) -> QueryState:
    """执行完整查询管线并返回 QueryState。

    state：QueryState（包含 query / session_id / request_id；API 层会注入 metadata["emit"]
           用于把事件实时推到 SSE 队列）
    dependencies：见 web/api/dependencies.py（llm / embedder / milvus / kb_milvus / reranker /
                  mcp / history_store / handoff_store 以及 top_k/hyde_enabled/web_search_enabled 等开关）
    """
    deps = build_query_graph(dependencies)
    config = load_app_config()
    task_key = state.session_id or state.request_id or "query"

    # 空问题直接失败（API 层也会校验一次）
    if not state.query or not state.query.strip():
        state.status = "failed"
        state.error = "问题不能为空"
        raise ValueError("问题不能为空")

    try:
        state.status = "processing"

        # ---------- 节点 a：读历史 → 路由 → 实体对齐 → 改写 → 用户消息落库 ----------
        state = await _run_node(state, task_key, "a_route", lambda: route_and_entity_node(
            state,
            history_store=deps.get("history_store"),
            llm=deps.get("llm"),
            kb_milvus=deps.get("kb_milvus", deps.get("milvus")),
            embedder=deps.get("embedder", deps.get("embedding")),
        ))

        # ---------- 分支 1：转人工 / 投诉 ----------
        if state.intent in {"handoff", "complaint"}:
            state = await _run_node(state, task_key, "h_handoff", lambda: handoff_node(
                state, deps.get("llm"), deps.get("handoff_store"), deps.get("history_store"),
            ))

        # ---------- 分支 2：陪聊 ----------
        elif state.intent == "chitchat":
            state = await _run_node(state, task_key, "i_chitchat", lambda: chitchat_node(
                state, deps.get("llm"), deps.get("history_store"),
            ))

        # ---------- 分支 3：a_node 已生成预设答案（实体中置信度 → 反问选项） ----------
        elif state.answer:
            state = await _run_node(state, task_key, "g_answer", lambda: answer_node(
                state, deps.get("llm"), deps.get("history_store"),
            ))

        # ---------- 分支 4：与旅游无关 / 超出服务范围 → 不检索，直接拒答 ----------
        elif state.intent == "other":
            state.reranked_results = []          # 清空候选，answer_node 会走拒答模板
            state.metadata["refusal_reason"] = "out_of_scope"
            state = await _run_node(state, task_key, "g_answer", lambda: answer_node(
                state, deps.get("llm"), deps.get("history_store"),
            ))

        # ---------- 分支 5：知识问答（kb_qa）主流程 ----------
        else:
            embedder = deps.get("embedder", deps.get("embedding"))
            milvus = deps.get("milvus")

            # 三路召回并行执行：总耗时约等于最慢一路，而不是三路相加
            add_running_task(task_key, "b_search")
            add_running_task(task_key, "c_hyde")
            add_running_task(task_key, "d_web")
            started = time.perf_counter()
            b_state, c_state, d_state = await asyncio.gather(
                # b：常规 dense+sparse 混合检索
                search_embedding_node(state, milvus, deps.get("top_k", config.retrieve_top_k), embedder),
                # c：HyDE 假设答案混合检索（内部失败会自降级为空结果）
                search_hyde_node(
                    state, deps.get("llm"), milvus,
                    deps.get("hyde_enabled", config.hyde_enabled),
                    deps.get("hyde_top_k", config.hyde_top_k), embedder,
                ),
                # d：百炼 WebSearch MCP（开关 + 失败跳过，不阻断）
                web_search_mcp_node(
                    state, deps.get("mcp"),
                    deps.get("web_search_enabled", config.web_search_enabled),
                    deps.get("web_timeout", config.web_search_timeout),
                ),
            )
            # 三路节点共享同一个 state 对象，但各自只写自己的结果字段；这里按字段显式合并
            state.dense_sparse_results = b_state.dense_sparse_results
            state.hyde_results = c_state.hyde_results
            state.web_results = d_state.web_results
            # 合并三路节点写入的 metadata（hyde_doc / web_count / hyde_error 等）
            state.metadata.update({k: v for k, v in {**b_state.metadata, **c_state.metadata, **d_state.metadata}.items()})
            for node_name in ("b_search", "c_hyde", "d_web"):
                state.metadata.setdefault("node_ms", {})[node_name] = round((time.perf_counter() - started) * 1000, 2)
                add_done_task(task_key, node_name)

            # e：RRF 融合（只融合常规检索 + HyDE，最多 5 条；Web 结果在 f 节点与 RRF 结果合并后一起重排）
            state = await _run_node(state, task_key, "e_rrf", lambda: _sync_to_async(rrf_node(state, deps.get("rrf_k", config.rrf_k))))
            # f：合并本地 RRF 结果 + Web 结果 → qwen3-rerank 重排 → 断崖截断（3~10 名，绝对差≥0.5 或相对差≥25%）
            state = await _run_node(state, task_key, "f_rerank", lambda: rerank_node(
                state, deps.get("reranker"), deps.get("top_n", config.rerank_top_n),
            ))
            # g：带引用生成 / 引用校验 / 拒答 / 落库 / SSE 事件
            state = await _run_node(state, task_key, "g_answer", lambda: answer_node(
                state, deps.get("llm"), deps.get("history_store"),
            ))

        state.status = "done"
        return state
    except Exception as exc:
        # 任意节点异常：标记失败并保留原异常信息（API 层会转成 error 事件或 HTTP 响应）
        state.status = "failed"
        state.error = f"{state.error or str(exc)}"
        logger.exception("查询管线执行失败 session=%s", state.session_id)
        raise


async def _sync_to_async(value):
    """把同步函数结果包成 awaitable，便于统一用 _run_node 记录进度。"""
    return value


async def query(request: dict, dependencies=None) -> QueryState:
    """便于脚本/测试直接调用的字典请求入口。"""
    return await run_query(QueryState.from_request(request), dependencies)

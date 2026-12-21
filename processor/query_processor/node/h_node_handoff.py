"""人工转接节点 h_node_handoff。

触发场景（由 a_node 路由或连续拒答规则决定）：
    - 用户明确要求"转人工/人工客服/真人" → intent = handoff
    - 投诉 / 强烈负面情绪 → intent = complaint
    - 连续拒答 ≥ 2 次 → intent = handoff（metadata["handoff_reason"]="consecutive_refusals"）

节点流程：
    1. 从 history_store 读取最近 50 条真实对话（含当前用户消息）作为完整上下文 transcript；
    2. 用 LLM（HANDOFF_SUMMARY_TEMPLATE）生成 100~200 字转接摘要；失败时用模板兜底摘要；
    3. 优先级：投诉 / 负面情绪 / 原因=complaint → high，其余 normal；
    4. 调用 handoff_store.create_ticket 写入 MongoDB handoff_tickets，得到 ticket_id；
    5. 流式输出排队提示（含工单号），推送 handoff / citations / done / final 事件；
    6. 把助手回复（带 ticket_id）写入会话历史；用户侧页面显示工单卡片并开始轮询坐席回复。
"""
from __future__ import annotations

from processor.query_processor.base import push_event
from processor.query_processor.prompt.handoff_summary import (
    HANDOFF_SUMMARY_SYSTEM_PROMPT,
    HANDOFF_SUMMARY_TEMPLATE,
)
from utils.logger import get_logger

logger = get_logger("query.handoff")


async def build_handoff_context(history: list[dict], query: str) -> dict:
    """整理最近会话记录为转接上下文（保留 role 与 content，去掉空消息）。"""
    transcript = []
    for item in history or []:
        role = item.get("role", "")
        content = item.get("content") or item.get("text") or ""
        if content:
            transcript.append({"role": role, "content": content})
    return {"query": query, "transcript": transcript}


async def create_handoff_ticket(session_id, reason, summary, context, handoff_store, priority="normal"):
    """调用工单存储创建工单（生产：MongoDB；测试：FakeHandoffStore）。"""
    return await handoff_store.create_ticket(
        session_id=session_id, reason=reason, summary=summary, context=context, priority=priority
    )


def _format_transcript(messages: list[dict]) -> str:
    """把消息列表格式化成给 LLM 看的纯文本对话记录（最多最近 30 条、4000 字）。"""
    lines = []
    for item in messages[-30:]:
        role = item.get("role", "")
        label = {"user": "用户", "assistant": "助手", "agent": "人工客服"}.get(role, role)
        content = str(item.get("content") or item.get("text") or "").strip()
        if content:
            lines.append(f"{label}：{content[:400]}")
    return "\n".join(lines)[-4000:]


async def handoff_node(state, llm=None, handoff_store=None, history_store=None):
    """节点入口：生成摘要 → 建工单 → 流式告知用户 → 推送事件 → 落库。"""
    if handoff_store is None:
        raise RuntimeError("人工工单存储未配置")

    # 1. 读取完整会话记录（a_node 已把当前用户消息写入历史，因此 transcript 包含本次消息）
    messages = []
    if history_store is not None and state.session_id:
        try:
            messages = await history_store.get_messages(state.session_id, limit=50)
        except Exception as exc:
            logger.warning("读取会话记录失败：%s", exc)
    context = await build_handoff_context(messages, state.query)

    # 2. 判定转接原因与优先级
    reason = state.metadata.get("handoff_reason") or state.intent or "user_request"
    sentiment = state.metadata.get("sentiment", "neutral")
    priority = "high" if state.intent == "complaint" or sentiment == "negative" or reason == "complaint" else "normal"

    # 3. 生成转接摘要（LLM 失败时使用兜底模板，保证工单能创建）
    transcript_text = _format_transcript(messages)
    summary = ""
    if llm is not None:
        try:
            prompt = HANDOFF_SUMMARY_TEMPLATE.format(reason=reason, transcript=transcript_text or state.query)
            summary = await llm.chat([
                {"role": "system", "content": HANDOFF_SUMMARY_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ])
        except Exception as exc:
            logger.warning("转接摘要生成失败，使用兜底摘要：%s", exc)
    if not summary:
        summary = f"用户请求人工协助（原因：{reason}）。用户问题：{state.query}"

    # 4. 创建工单（ticket_id / status=queued / summary / context / priority 等）
    ticket = await create_handoff_ticket(
        state.session_id, reason, summary, context, handoff_store, priority=priority
    )
    state.handoff_ticket = ticket
    ticket_id = ticket.get("ticket_id", "")

    # 5. 生成并流式推送用户可见的排队提示（含工单号）
    state.answer = (
        f"已为您转接人工客服，工单号 {ticket_id}，当前正在排队，请稍候。"
        "人工客服接入后会查看我们的对话记录并继续为您服务。"
    )
    state.refused = False
    state.citations = []
    for start in range(0, len(state.answer), 24):
        piece = state.answer[start:start + 24]
        await push_event(state, "delta", {"delta": piece, "text": piece})

    # 6. 推送 handoff 事件（前端渲染工单卡片），并推送收尾事件
    await push_event(state, "handoff", {
        "ticket_id": ticket_id,
        "status": ticket.get("status", "queued"),
        "priority": priority,
        "reason": reason,
        "summary": summary,
    })

    # 7. 助手回复写入会话历史（带 ticket_id，刷新页面后也能恢复工单卡片）
    if history_store is not None and state.session_id:
        try:
            await history_store.save_message(
                state.session_id, "assistant", state.answer,
                intent=state.intent, rewritten_query=state.rewritten_query,
                ticket_id=ticket_id,
            )
        except Exception as exc:
            logger.warning("保存转人工消息失败：%s", exc)

    # 8. 统一收尾事件：citations(空) → done → final（final 含完整 answer 与 handoff_ticket）
    await push_event(state, "citations", {"items": []})
    await push_event(state, "done", {"refused": False, "status": "completed", "ticket_id": ticket_id})
    await push_event(state, "final", {
        "answer": state.answer,
        "citations": [],
        "refused": False,
        "image_urls": [],
        "handoff_ticket": ticket,
        "intent": state.intent,
        "status": "completed",
    })
    state.status = "done"
    return state

"""陪聊节点 i_node_chitchat。

职责：
    处理寒暄、感谢、告别、闲聊等不涉及知识检索的消息。使用旅游客服助手人设，
    不挂知识库、不产生引用，不编造票价/开放时间等业务事实；遇到负面情绪时
    在回复末尾追加"可转人工"的提示。

降级：
    LLM 不可用或流式调用失败时，使用 CHITCHAT_FALLBACK 中的固定模板
    （问候 / 感谢 / 告别 / 默认引导）逐段推送，保证页面有正常回复。

输出：
    state.answer 写入回复，citations=[]、refused=False，推送 delta / citations / done / final，
    并把助手回复写入会话历史。
"""
from __future__ import annotations

from processor.query_processor.base import push_event
from processor.query_processor.prompt.chitchat import CHITCHAT_FALLBACK, CHITCHAT_SYSTEM_PROMPT
from utils.logger import get_logger

logger = get_logger("query.chitchat")

# 用于兜底模板分类与负面情绪识别的小词表
THANKS_WORDS = ("谢谢", "感谢", "多谢", "thanks", "thank")
BYE_WORDS = ("再见", "拜拜", "晚安", "bye", "回头见")
GREETING_WORDS = ("你好", "您好", "在吗", "嗨", "哈喽", "hello", "hi", "早上好", "下午好", "晚上好")
NEGATIVE_WORDS = ("生气", "失望", "无语", "太差", "气死", "没人管", "垃圾")


def fallback_reply(query: str) -> str:
    """无 LLM 时的模板回复：按关键词分成 感谢 / 告别 / 问候 / 默认 四类。"""
    q = (query or "").lower()
    if any(w in q for w in THANKS_WORDS):
        return CHITCHAT_FALLBACK["thanks"]
    if any(w in q for w in BYE_WORDS):
        return CHITCHAT_FALLBACK["bye"]
    if any(w in q for w in GREETING_WORDS):
        return CHITCHAT_FALLBACK["greeting"]
    return CHITCHAT_FALLBACK["default"]


async def stream_chitchat(query: str, history: list[dict], llm):
    """调用 LLM 流式生成陪聊回复：system 人设 + 最近 6 轮历史 + 当前用户消息。"""
    messages = [{"role": "system", "content": CHITCHAT_SYSTEM_PROMPT}]
    for msg in (history or [])[-6:]:
        role = msg.get("role", "")
        content = msg.get("content") or msg.get("text") or ""
        if role in {"user", "assistant", "agent"} and content:
            # 人工客服消息按 assistant 角色喂给模型，保持对话角色连续
            messages.append({"role": "assistant" if role != "user" else "user", "content": content})
    messages.append({"role": "user", "content": query})
    async for token in llm.chat_stream(messages):
        if token:
            yield token


async def persist_chitchat_turn(session_id, query, answer, history_store, intent="chitchat"):
    """把陪聊回复写入会话历史（用户消息已在 a_node 统一落库，这里只存 assistant）。"""
    if history_store and session_id:
        try:
            await history_store.save_message(session_id, "assistant", answer, intent=intent)
        except Exception as exc:
            logger.warning("保存陪聊消息失败：%s", exc)


async def chitchat_node(state, llm=None, history_store=None):
    """节点入口：生成回复（LLM 或模板）→ 逐段推送 delta → 保存历史 → 收尾事件。"""
    pieces: list[str] = []

    if llm is None:
        # 无 LLM：模板兜底，按 24 字一段推送，前端体验与流式一致
        state.answer = fallback_reply(state.query)
        for start in range(0, len(state.answer), 24):
            piece = state.answer[start:start + 24]
            await push_event(state, "delta", {"delta": piece, "text": piece})
    else:
        try:
            async for token in stream_chitchat(state.query, state.history, llm):
                pieces.append(token)
                await push_event(state, "delta", {"delta": token, "text": token})
            state.answer = "".join(pieces).strip()
        except Exception as exc:
            # LLM 调用失败：降级为模板回复
            logger.warning("陪聊 LLM 调用失败，使用模板兜底：%s", exc)
            state.answer = fallback_reply(state.query)
            for start in range(0, len(state.answer), 24):
                piece = state.answer[start:start + 24]
                await push_event(state, "delta", {"delta": piece, "text": piece})
        if not state.answer:
            state.answer = fallback_reply(state.query)

    # 负面情绪：在陪聊回复末尾提示可转人工（不改变本轮 intent，由用户决定是否转接）
    if any(w in (state.query or "") for w in NEGATIVE_WORDS):
        state.answer += " 如果问题一直没有解决，您可以说“转人工”联系人工客服。"

    state.refused = False
    state.citations = []
    await persist_chitchat_turn(state.session_id, state.query, state.answer, history_store)

    # 与其他分支保持相同的收尾事件顺序：citations → done → final
    await push_event(state, "citations", {"items": []})
    await push_event(state, "done", {"refused": False, "status": "completed"})
    await push_event(state, "final", {
        "answer": state.answer,
        "citations": [],
        "refused": False,
        "image_urls": [],
        "handoff_ticket": {},
        "intent": state.intent or "chitchat",
        "status": "completed",
    })
    state.status = "done"
    return state

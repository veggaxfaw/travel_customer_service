"""路由与实体确认节点 a_node_route_and_entity（检索管线第 1 步）。

职责（对应上个项目的 a_node_item_name_confirm，旅游场景化改造）：
    1. 读取 MongoDB 最近 12 条会话历史，作为多轮上下文；
    2. 意图路由：LLM JSON 分类为主（kb_qa / chitchat / handoff / complaint / other），
       强关键词规则兜底并纠偏（转人工、投诉、纯问候等）；
    3. 连续拒答检测：历史里最近连续 2 次助手回复被标记 refused → 自动转人工；
    4. 旅游实体抽取与对齐：LLM 抽出的实体名调用 kb_entities 做向量检索
         - 高分（≥0.8）→ 确认实体，写入 state.filters = {"entity_names": [...]}；
         - 中分（0.6~0.8）→ 不检索，生成澄清反问"您是想咨询以下哪项：…？"；
         - 低分/无实体 → 不做实体过滤，走全局检索（旅游通用问题/政策问题）；
    5. 追问改写：用 LLM 返回的 rewritten_query（结合历史消解"它/那边/那"等指代）；
       无 LLM 时对短追问做"此前对话 + 追问"的简单拼接；
    6. 把用户消息（含 intent / rewritten_query / entities）写入会话历史 —— 在分支执行前落库，
       保证后续失败也能保留上下文。

输入：state.query / state.session_id / state.history（初始为空）
输出：
    state.history / intent / entities / filters / rewritten_query / answer（可能的澄清反问）
    state.metadata["route_confidence"] / ["sentiment"] / ["handoff_reason"] / ["clarify_options"]
"""
from __future__ import annotations

import re

from processor.query_processor.prompt.query_route import (
    QUERY_ROUTE_SYSTEM_PROMPT,
    QUERY_ROUTE_USER_TEMPLATE,
)
from utils.json_format_utils import extract_json
from utils.logger import get_logger

logger = get_logger("query.route")

# 路由允许的意图集合
ALLOWED_INTENTS = {"kb_qa", "chitchat", "handoff", "complaint", "other"}
# 强关键词表：规则优先于 LLM 结果（避免模型漏判）
HANDOFF_WORDS = ("转人工", "人工客服", "真人客服", "找客服", "接客服", "转接客服", "人工服务", "转接人工")
COMPLAINT_WORDS = ("投诉", "举报", "赔偿", "差评", "骗人", "欺诈", "坑人", "乱收费")
NEGATIVE_WORDS = ("太差", "垃圾", "气死", "无语", "很失望", "态度恶劣", "没人管", "生气")
GREETING_WORDS = (
    "你好", "您好", "在吗", "嗨", "哈喽", "hello", "hi", "早上好", "上午好",
    "中午好", "下午好", "晚上好", "谢谢", "感谢", "再见", "拜拜", "晚安",
)
# 实体对齐阈值：与上个项目一致（高置信确认 / 中置信反问）
HIGH_THRESHOLD = 0.8
MID_THRESHOLD = 0.6


def _strip_smalltalk(query: str) -> str:
    """去掉标点与问候/感谢/告别词，返回"剩余实质内容"。

    用于判断"你好，西湖门票怎么预约？"这类带问候的真实问题——去掉"你好"后仍有内容，
    就不应判成 chitchat（这是对早期版本误判问题的修复）。
    """
    text = query.lower().strip()
    text = re.sub(r"[\s,，。.!！?？~～、…:：;；'\"“”‘’（）()]+", "", text)
    for word in sorted(GREETING_WORDS, key=len, reverse=True):
        text = text.replace(word, "")
    return text


def rule_route(query: str) -> str:
    """关键词规则路由（无 LLM 兜底 / 强信号纠偏）。

    优先级：转人工 > 投诉/强烈负面 > 纯问候陪聊 > 知识问答（默认）。
    """
    q = (query or "").lower()
    if any(w in q for w in HANDOFF_WORDS):
        return "handoff"
    if any(w in q for w in COMPLAINT_WORDS):
        return "complaint"
    # 短句中的强烈负面情绪视为投诉倾向（交给转人工分支安抚）
    if any(w in q for w in NEGATIVE_WORDS) and len(q) <= 40:
        return "complaint"
    # 去掉问候语后没有任何实质内容，且原句含问候/感谢词 → 陪聊
    remainder = _strip_smalltalk(query)
    if not remainder and any(w in q for w in GREETING_WORDS):
        return "chitchat"
    return "kb_qa"


def _format_history_text(history: list[dict]) -> str:
    """把最近 6 条历史格式化成给路由 LLM 的文本（用户/助手）。"""
    lines = []
    for msg in (history or [])[-6:]:
        role = msg.get("role", "")
        content = msg.get("content") or msg.get("text") or ""
        if not content:
            continue
        lines.append(f"{'用户' if role == 'user' else '助手'}：{content}")
    return "\n".join(lines) or "（无）"


async def route_query(query: str, history: list[dict], llm=None) -> dict:
    """一次 LLM JSON 调用完成：意图 + 置信度 + 实体列表 + 追问改写 + 情绪。

    返回 dict：{intent, confidence, entities, rewritten_query, sentiment}。
    LLM 不可用/解析失败时退回 rule_route 的结果。之后强制用强关键词规则纠偏。
    """
    rule_intent = rule_route(query)
    result = {
        "intent": rule_intent,
        "confidence": 0.6 if rule_intent != "kb_qa" else 0.5,
        "entities": [],
        "rewritten_query": query,
        "sentiment": "negative" if rule_intent == "complaint" else "neutral",
    }

    if llm is not None:
        messages = [
            {"role": "system", "content": QUERY_ROUTE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": QUERY_ROUTE_USER_TEMPLATE.format(
                    history_text=_format_history_text(history), query=query
                ),
            },
        ]
        try:
            raw = await llm.chat(messages, json_mode=True)
            parsed = extract_json(raw, default=None)
            if isinstance(parsed, dict):
                intent = str(parsed.get("intent", "")).strip()
                if intent in ALLOWED_INTENTS:
                    result["intent"] = intent
                entities = parsed.get("entities") or []
                if isinstance(entities, list):
                    result["entities"] = [str(e).strip() for e in entities if str(e).strip()]
                rewritten = str(parsed.get("rewritten_query", "") or "").strip()
                if rewritten:
                    result["rewritten_query"] = rewritten
                result["confidence"] = float(parsed.get("confidence", 0.7) or 0.7)
                result["sentiment"] = str(parsed.get("sentiment", "neutral") or "neutral")
        except Exception as exc:
            logger.warning("路由 LLM 调用失败，使用规则结果：%s", exc)

    # 强关键词优先：明确说"转人工"/"投诉"时不接受 LLM 判成其他意图
    if rule_intent in {"handoff", "complaint"}:
        result["intent"] = rule_intent
        if rule_intent == "complaint":
            result["sentiment"] = "negative"
    return result


async def recognize_query_entities(query: str, llm=None) -> list[dict]:
    """兼容旧接口的实体识别函数；当前实体列表直接由 route_query 的 LLM JSON 给出。"""
    if llm is None:
        return []
    try:
        result = await llm.extract_entities(query)
        return result if isinstance(result, list) else []
    except Exception:
        return []


async def align_entities(entities: list[str], kb_milvus=None, embedder=None) -> dict:
    """实体向量对齐：把用户抽取的实体名与 kb_entities 做混合检索比对。

    每个实体分别检索 Top3：
      - 最高分 ≥0.8 → confirmed（优先取同名，否则取最高分实体）；
      - 最高分在 [0.6, 0.8) → 收集到 options（用于反问用户"您是想咨询哪项"）；
      - 低于 0.6 或检索失败 → 忽略（后续走无过滤全局检索）。
    返回 {"confirmed": [...], "options": [...]}。
    """
    confirmed: list[str] = []
    options: list[str] = []
    for name in entities or []:
        name = str(name).strip()
        if not name:
            continue
        matches = []
        if kb_milvus is not None and hasattr(kb_milvus, "search_entities"):
            try:
                matches = await kb_milvus.search_entities(name, top_k=3, embedder=embedder)
            except Exception as exc:
                logger.warning("实体向量对齐失败：%s", exc)
        matches = sorted(matches or [], key=lambda x: float(x.get("score", 0) or 0), reverse=True)
        high = [m for m in matches if float(m.get("score", 0) or 0) >= HIGH_THRESHOLD]
        mid = [m for m in matches if MID_THRESHOLD <= float(m.get("score", 0) or 0) < HIGH_THRESHOLD]
        if high:
            exact = next((m for m in high if m.get("entity_name") == name), None)
            chosen = (exact or high[0]).get("entity_name")
            if chosen and chosen not in confirmed:
                confirmed.append(chosen)
        elif mid:
            for m in mid:
                candidate = m.get("entity_name")
                if candidate and candidate not in options:
                    options.append(candidate)
        # 低分/无匹配：忽略，后续走无过滤全局检索
    return {"confirmed": confirmed, "options": options[:5]}


async def rewrite_followup(query: str, history: list[dict], entities=None, llm=None, llm_rewrite: str = "") -> str:
    """多轮追问改写：优先使用路由 LLM 返回的 rewritten_query；否则对短追问做上下文拼接。

    兜底触发条件：存在历史，且当前问题很短（<14 字）或以指代词开头（那/这个/它/还有/具体…）。
    """
    if llm_rewrite and llm_rewrite.strip():
        return llm_rewrite.strip()
    entity_text = "、".join(entities or [])
    if history and (len(query) < 14 or re.match(r"^(那|这个|它|还有|具体|那边|那里)", query)):
        recent = []
        for msg in history[-4:]:
            content = msg.get("content") or msg.get("text") or ""
            if content:
                recent.append(content[:120])
        context = "；".join(recent)
        prefix = f"关于{entity_text}，" if entity_text else ""
        return f"{prefix}（此前对话：{context}）追问：{query}"
    return query


async def route_and_entity_node(state, history_store=None, llm=None, kb_milvus=None, embedder=None):
    """节点入口：加载历史 → 路由 → 连续拒答检查 → 实体对齐 → 追问改写 → 保存用户消息。"""
    # 1. 读取最近 12 条会话历史（MongoDB chat_message，Fake 用于测试）
    history = await history_store.get_history(state.session_id, 12) if (history_store and state.session_id) else []
    state.history = history

    # 2. 意图路由（LLM + 规则兜底）
    route = await route_query(state.query, history, llm)
    state.intent = route["intent"]
    state.metadata["route_confidence"] = route.get("confidence", 0.0)
    state.metadata["sentiment"] = route.get("sentiment", "neutral")

    # 3. 连续拒答 ≥2 次：自动转人工，并记录原因供 h_node 生成摘要
    if state.intent == "kb_qa" and history_store is not None and state.session_id:
        try:
            refused_streak = await history_store.count_consecutive_refusals(state.session_id)
        except Exception:
            refused_streak = 0
        if refused_streak >= 2:
            state.intent = "handoff"
            state.metadata["handoff_reason"] = "consecutive_refusals"

    # 4. 实体列表来源：路由 LLM 的 entities（无 LLM 时为空）
    extracted_names = route.get("entities") or []
    if not extracted_names:
        extracted_names = [e.get("name", "") for e in await recognize_query_entities(state.query, None)]

    # 5. 仅知识问答/其他分支做实体对齐（转人工/陪聊不需要）
    confirmed, options = [], []
    if state.intent in {"kb_qa", "other"} and extracted_names:
        aligned = await align_entities(extracted_names, kb_milvus=kb_milvus, embedder=embedder)
        confirmed, options = aligned["confirmed"], aligned["options"]

    if state.intent in {"kb_qa", "other"} and not confirmed and options:
        # 中置信度歧义：不检索，直接生成反问选项（由 g_node_answer 流式输出并落库）
        state.entities = []
        state.filters = {}
        state.rewritten_query = route.get("rewritten_query") or state.query
        state.answer = f"您是想咨询以下哪项：{'、'.join(options)}？请明确一下具体名称，我再为您查询。"
        state.metadata["clarify_options"] = options
    else:
        if confirmed:
            # 高置信度实体：写入检索过滤条件 entity_name in [...]
            state.entities = [{"name": name, "type": "aligned"} for name in confirmed]
            state.filters = {"entity_names": confirmed}
        else:
            # 无实体或未对齐：不做实体过滤 = 全局检索；保留抽取到的名称用于查询扩展
            state.entities = [{"name": name, "type": "raw"} for name in extracted_names if name]
            state.filters = {}
        state.rewritten_query = await rewrite_followup(
            state.query, history, [e["name"] for e in state.entities], llm,
            llm_rewrite=route.get("rewritten_query", ""),
        )

    # 6. 用户消息先落库（带 intent / rewritten_query / entities）；assistant 消息由各分支落库
    if history_store is not None and state.session_id:
        try:
            await history_store.save_message(
                state.session_id, "user", state.query,
                intent=state.intent,
                rewritten_query=state.rewritten_query,
                entities=[e["name"] for e in state.entities],
            )
        except Exception as exc:
            logger.warning("保存用户消息失败：%s", exc)

    state.status = "routed"
    return state

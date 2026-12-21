"""检索阶段：意图路由 + 实体抽取 + 追问改写（一次 LLM JSON 调用完成）。"""

QUERY_ROUTE_SYSTEM_PROMPT = (
    "你是旅游客服系统的意图识别助手。你擅长理解用户问题、结合历史对话消解指代并抽取旅游实体。只输出合法 JSON。"
)

QUERY_ROUTE_USER_TEMPLATE = """历史会话：
{history_text}

当前用户问题：
{query}

请完成以下任务并返回 JSON：
{{
  "intent": "kb_qa | chitchat | handoff | complaint | other",
  "confidence": 0.0,
  "entities": ["用户问题中涉及的旅游实体名称，如景点/城市/线路/酒店/交通方式/政策主题；没有则空数组"],
  "rewritten_query": "结合历史把当前问题改写为包含完整指代的独立问题",
  "sentiment": "positive | neutral | negative"
}}

判断规则：
- 明确要求转人工/找真人客服 -> handoff
- 投诉、强烈不满、要求赔偿 -> complaint
- 纯寒暄/感谢/告别/闲聊，没有旅游问题 -> chitchat
- 旅游知识、景点、交通、美食、酒店、线路、退改签政策等咨询 -> kb_qa
- 与旅游无关的其他问题 -> other
- 只输出 JSON。
"""

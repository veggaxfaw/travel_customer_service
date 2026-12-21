"""旅游知识图谱的类型、标签与提示词定义。"""
from __future__ import annotations

# 实体类型 -> Neo4j 标签名（同时作为 :Entity 之外的附加标签）
NODE_TYPES: dict[str, str] = {
    "city": "City",
    "region": "Region",
    "attraction": "Attraction",
    "food": "Food",
    "transport": "Transport",
    "festival": "Festival",
    "policy": "Policy",
    "route": "Route",
    "hotel": "Hotel",
    "season": "Season",
    "other": "Other",
}

# 关系类型（全部大写，作为 Neo4j 关系类型）
REL_TYPES: tuple[str, ...] = (
    "LOCATED_IN",     # 景区/美食/区县 -> 城市/地区
    "PART_OF",        # 子景点/区县 -> 所属景区/城市
    "INCLUDES",       # 景区/线路 -> 子景点/项目/美食/酒店
    "SERVES_FOOD",    # 城市/地区 -> 美食
    "HAS_FESTIVAL",   # 城市/景区 -> 节庆
    "REACHABLE_BY",   # 景区/城市 -> 交通方式
    "HAS_POLICY",     # 城市/景区/线路/酒店 -> 政策/规则
    "RECOMMENDS",     # 线路 -> 景区/美食/酒店
    "SUITABLE_FOR",   # 线路/景区 -> 适用人群/主题
    "NEAR",           # 景区 <-> 邻近景区/地点
    "RELATED_TO",     # 其他关联
)

NODE_TYPE_LABELS: dict[str, str] = {
    "city": "城市",
    "region": "地区/区县",
    "attraction": "景区/景点",
    "food": "美食",
    "transport": "交通",
    "festival": "节庆",
    "policy": "政策/规则",
    "route": "线路",
    "hotel": "住宿",
    "season": "季节/气候",
    "other": "其他",
}

EXTRACTION_SYSTEM_PROMPT = (
    "你是旅游知识图谱抽取助手。只根据给定资料抽取实体与关系，不编造资料中没有的事实。"
    "只输出合法 JSON，不要输出解释文字。"
)

EXTRACTION_USER_TEMPLATE = """请从下面的旅游资料片段中抽取知识图谱实体和关系。

资料标题：{doc_title}
片段位置：{section}

资料内容：
{content}

实体类型只能是：
city（城市）、region（地区/区县）、attraction（景区/景点）、food（美食）、transport（交通方式/线路/车站/机场）、festival（节庆）、policy（政策/规则/价格说明）、route（旅游线路）、hotel（酒店/住宿）、season（季节/气候）、other（其他）。

关系类型只能是：
LOCATED_IN（位于）、PART_OF（属于/位于）、INCLUDES（包含）、SERVES_FOOD（美食）、HAS_FESTIVAL（节庆）、REACHABLE_BY（可通过某交通到达）、HAS_POLICY（适用政策/规则）、RECOMMENDS（推荐）、SUITABLE_FOR（适合人群）、NEAR（邻近）、RELATED_TO（其他关联）。

请返回 JSON：
{{
  "nodes": [
    {{"name": "实体名称", "type": "实体类型", "description": "一句话说明", "aliases": ["别名"], "attributes": {{"price": "门票价格", "duration": "时长", "opening_time": "开放时间"}}}}
  ],
  "edges": [
    {{"source": "起点实体名称", "target": "终点实体名称", "type": "关系类型", "description": "关系说明（可含价格/时间等关键信息）"}}
  ]
}}

要求：
1. 只抽取资料明确提到的实体与关系；实体名称简洁规范，例如“西湖景区”“雷峰塔”“杭州地铁1号线”。
2. 同一实体只出现一次；别名放入 aliases；价格、时长等信息放入 attributes 或关系 description。
3. edges 的 source/target 必须出现在 nodes 中。
4. 没有可抽取内容时返回 {{"nodes": [], "edges": []}}。"""

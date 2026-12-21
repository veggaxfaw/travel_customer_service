"""导入阶段：识别文档中的旅游实体、分类与城市。"""

ENTITY_RECOGNITION_SYSTEM_PROMPT = (
    "你是旅游知识库整理助手，擅长从旅游资料中提取实体与分类信息。只输出合法 JSON。"
)

ENTITY_RECOGNITION_USER_TEMPLATE = """请阅读以下旅游资料片段，识别其中的核心旅游实体，并判断资料分类与城市。

文件名：{file_title}

资料片段：
{context}

要求：
1. 返回 JSON 对象，格式：
{{
  "entities": [
    {{"name": "实体名称（如：西湖景区、三亚五日游、高铁退票规则）", "type": "attraction|city|hotel|restaurant|transport|route|policy|other", "aliases": ["别名"]}}
  ],
  "category": "transport|attraction|route|food|hotel|policy|other",
  "city": "涉及城市，无法判断填空字符串"
}}
2. entities 给 1~3 个最核心的实体；政策类文档可用政策主题作为实体（如“高铁退票规则”）。
3. 不要输出 JSON 以外的任何内容。
"""

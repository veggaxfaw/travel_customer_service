"""旅游实体识别节点 e_node_entity_recognition（导入管线第 5 步）。

对应上个项目的"商品名识别"，在旅游场景下改为识别**旅游实体/主题**：
    - 实体示例：西湖景区、雷峰塔、三亚五日游、高铁退票规则、成都美食指南……
    - 同时让 LLM 判断文档分类 category（transport/attraction/route/food/hotel/policy/other）
      与涉及城市 city。

本节点做了四件事：
    1. 取前 3 个切片（最多 2500 字）拼成上下文，调用 LLM（JSON 模式）识别实体/分类/城市；
       LLM 不可用或解析失败时，回退为"用文件名作为实体"，绝不伪造实体；
    2. 把主实体名/分类/城市回填到每个 chunk 的 entity_name/category/city 字段
       （检索时按 entity_name 过滤就是依赖这个字段）；
    3. 构造 kb_entities 实体记录（名称、类型、别名、关联 chunk、文档信息）；
    4. 若注入了 embedding 客户端，为每个实体生成 dense+sparse 向量
       （查询阶段用向量检索 kb_entities 做实体对齐）。
"""
from __future__ import annotations

from typing import Any

from processor.query_processor.prompt.entity_recognition import (
    ENTITY_RECOGNITION_SYSTEM_PROMPT,
    ENTITY_RECOGNITION_USER_TEMPLATE,
)
from utils.json_format_utils import extract_json
from utils.logger import get_logger

logger = get_logger("import.entity")

# 允许的实体类型与文档分类（与 Prompt 约定一致）
TRAVEL_TYPES = {"city", "attraction", "hotel", "restaurant", "transport", "route", "policy", "time", "other"}
CATEGORIES = {"transport", "attraction", "route", "food", "hotel", "policy", "other"}


def normalize_entity_name(entity: dict) -> dict:
    """规范化单个实体：去空白、截断长度、统一类型、别名去重并限制数量。"""
    aliases = entity.get("aliases") or []
    if isinstance(aliases, str):
        aliases = [aliases]
    entity_type = str(entity.get("type", "other")).strip().lower()
    return {
        "name": str(entity.get("name", "")).strip()[:200],
        "type": entity_type if entity_type in TRAVEL_TYPES else "other",
        "aliases": list(dict.fromkeys(str(a).strip() for a in aliases if str(a).strip()))[:10],
    }


def build_entity_records(
    chunks: list[dict],
    entities: list[dict],
    *,
    file_title: str = "",
    category: str = "",
    city: str = "",
) -> list[dict]:
    """把实体列表转换为 kb_entities 记录。

    - 对每个实体，扫描所有 chunk，记录实体名或别名出现过的 chunk_index；
    - 文档级信息（file_title/category/city）冗余写入每条实体记录，
      Milvus 写入时按 file_title 幂等删除旧记录。
    """
    records = []
    for raw in entities:
        entity = normalize_entity_name(raw)
        if not entity["name"]:
            continue
        names = [entity["name"], *entity["aliases"]]
        chunk_ids = [
            c.get("chunk_index") for c in chunks
            if any(n and n in (c.get("content") or "") for n in names)
        ]
        records.append({
            **entity,
            "file_title": file_title,
            "category": category,
            "city": city,
            "chunk_ids": chunk_ids,
        })
    return records


async def extract_travel_entities(state, llm=None) -> dict[str, Any]:
    """调用 LLM 识别文档实体/分类/城市；任何失败都回退到基于文件名的安全结果。

    上下文只取前 3 个切片且总长度不超过 2500 字，控制 token 成本（与上个项目一致）。
    """
    chunks = state.chunks[:3]
    parts, total = [], 0
    for idx, chunk in enumerate(chunks, start=1):
        piece = f"[切片{idx}] 标题：{chunk.get('heading_path') or chunk.get('title', '')}\n内容：{chunk.get('content', '')}"
        parts.append(piece)
        total += len(piece)
        if total >= 2500:
            break
    context = "\n\n".join(parts)[:2500]

    # 兜底结果：实体名 = 文件名，类型 other；分类/城市沿用已有 metadata
    fallback = {
        "entities": [{"name": state.file_title or "未命名资料", "type": "other", "aliases": []}],
        "category": state.metadata.get("category", ""),
        "city": state.metadata.get("city", ""),
    }
    if llm is None:
        return fallback

    messages = [
        {"role": "system", "content": ENTITY_RECOGNITION_SYSTEM_PROMPT},
        {"role": "user", "content": ENTITY_RECOGNITION_USER_TEMPLATE.format(file_title=state.file_title, context=context)},
    ]
    try:
        raw = await llm.chat(messages, json_mode=True)
        result = extract_json(raw, default=None)
        if not isinstance(result, dict):
            return fallback
        entities = result.get("entities") or []
        if not entities:
            return fallback
        return {
            "entities": entities,
            "category": str(result.get("category", "") or "").strip().lower(),
            "city": str(result.get("city", "") or "").strip(),
        }
    except Exception as exc:
        logger.warning("实体识别 LLM 调用失败，回退文件名：%s", exc)
        return fallback


async def entity_recognition_node(state, llm=None, embedding=None):
    """节点入口：识别实体 → 回填 chunk 字段 → 构造实体记录 → 向量化实体。"""
    if not state.chunks:
        raise ValueError("chunks 为空，无法识别实体")

    # 1. LLM 识别（或兜底）
    result = await extract_travel_entities(state, llm)
    entities = [normalize_entity_name(e) for e in result["entities"] if isinstance(e, dict)]
    entities = [e for e in entities if e["name"]]
    if not entities:
        entities = [normalize_entity_name({"name": state.file_title, "type": "other", "aliases": []})]

    # 2. 分类与城市校验；非法分类归为 other
    category = result.get("category") or state.metadata.get("category", "") or ""
    if category and category not in CATEGORIES:
        category = "other"
    city = result.get("city") or state.metadata.get("city", "") or ""
    primary = entities[0]["name"]  # 主实体（第一个识别出的实体）

    # 3. 回填每个 chunk：
    #    - 如果 chunk 正文出现某个实体名/别名，就把该 chunk 归属到这个实体；
    #    - 否则归属到主实体（保证 entity_name 永远非空，Milvus 过滤才有意义）。
    for chunk in state.chunks:
        content = chunk.get("content", "")
        matched = next(
            (e["name"] for e in entities if e["name"] in content or any(a in content for a in e["aliases"])),
            primary,
        )
        chunk["entity_name"] = matched
        chunk["category"] = category or chunk.get("category", "")
        chunk["city"] = city or chunk.get("city", "")

    # 4. 构造 kb_entities 记录
    records = build_entity_records(state.chunks, entities, file_title=state.file_title, category=category, city=city)

    # 5. 实体向量化：查询阶段用 BGE/兜底 embedding 检索 kb_entities 做相似度对齐
    if embedding is not None and records:
        texts = [f"{r['name']} {' '.join(r.get('aliases') or [])}".strip() for r in records]
        try:
            embedded = await embedding.embed(texts, is_query=False)
            for record, dense, sparse in zip(records, embedded["dense"], embedded["sparse"]):
                record["dense_vector"] = dense
                record["sparse_vector"] = sparse
        except Exception as exc:
            # 向量化失败不阻断导入：实体名仍保存，但查询时无法向量对齐（g_node 会跳过无向量实体）
            logger.warning("实体向量化失败（实体仍会保存名称，但无法向量对齐）：%s", exc)

    # 6. 写回状态
    state.entities = records
    state.metadata["category"] = category
    state.metadata["city"] = city
    state.metadata["primary_entity"] = primary
    state.status = "entities"
    return state

"""写入 Milvus 节点 g_node_import_milvus（导入管线第 7 步，最后一步）。

职责：
    1. 给每个 chunk 生成确定性的 chunk_id（"{file_title}#{chunk_index}"），
       作为 RRF 融合去重键与引用来源编号的稳定标识；
    2. 调用 MilvusStore.replace_by_file_title：先按 file_title 删除旧切片，再批量插入
       —— 实现"同一文档重新导入幂等覆盖"，不会累积重复数据；
    3. 有向量化的实体记录时，调用 upsert_entities 写入 kb_entities（同样按 file_title 幂等）；
    4. 记录插入数量并置 state.status="done"。

注入依赖：
    milvus：需要实现 replace_by_file_title(file_title, rows) 与 upsert_entities(records)
            （生产实现见 utils/milvus_utils.py，测试用 FakeMilvus）。
"""
from __future__ import annotations

from utils.logger import get_logger

logger = get_logger("import.milvus")


def build_chunk_rows(chunks: list[dict]) -> list[dict]:
    """为切片补齐确定性 chunk_id，返回待写入行（不改动传入对象）。"""
    rows = []
    for chunk in chunks:
        row = dict(chunk)
        if not row.get("chunk_id"):
            row["chunk_id"] = f"{row.get('file_title', '')}#{row.get('chunk_index', 0)}"
        rows.append(row)
    return rows


async def import_milvus_node(state, milvus=None):
    """节点入口：校验向量 → 幂等写入 chunks → 写入 entities → 更新状态。"""
    if milvus is None:
        raise RuntimeError("需要注入 Milvus 客户端")
    if not state.chunks:
        raise ValueError("chunks 为空，无数据可导入")

    # 1. 构造待写入行并检查向量是否齐全（防止跳过 f_node 导致写入失败）
    rows = build_chunk_rows(state.chunks)
    for row in rows:
        if not row.get("dense_vector") or not row.get("sparse_vector"):
            raise ValueError("切片缺少向量，请先执行向量化节点")

    # 2. 写入 kb_chunks：内部按 file_title 先删后插（幂等覆盖），返回插入条数
    inserted = await milvus.replace_by_file_title(state.file_title, rows)
    state.chunks = rows

    # 3. 写入 kb_entities：只有带 dense+sparse 向量的实体才写（查询对齐需要向量）
    entity_records = [e for e in state.entities if e.get("dense_vector") and e.get("sparse_vector")]
    if entity_records:
        await milvus.upsert_entities(entity_records)
    elif state.entities:
        logger.warning("存在 %d 个实体但没有向量，已跳过 kb_entities 写入", len(state.entities))

    # 4. 回写统计信息并标记完成
    state.metadata["inserted_chunks"] = inserted
    state.status = "done"
    return state

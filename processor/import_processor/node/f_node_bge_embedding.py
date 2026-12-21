"""向量化节点 f_node_bge_embedding（导入管线第 6 步）。

职责：
    调用注入的 embedding 客户端（本地 BGE-M3 模型，与上个项目一致），
    把每个 chunk 的文本一次性转成「稠密向量 dense + 稀疏向量 sparse」，写回 chunk 字段，
    供 g_node 写入 Milvus 做混合检索。

沿用上个项目的细节：
    - 向量化文本 = 实体名 + 换行 + 切片正文（让向量携带实体语义）；
    - 一次 embed 调用同时得到 dense 与 sparse（BGE-M3 一次前向）；
    - 小批量（默认 4）以适配 4GB 显存，并记录进度日志。

输入：state.chunks（已由 d/e 节点补齐 content、entity_name 等）
输出：state.chunks 每项新增 dense_vector / sparse_vector；state.status="embedded"
"""
from __future__ import annotations

from utils.logger import get_logger

logger = get_logger("import.embedding")


def _embedding_text(chunk: dict) -> str:
    """拼接用于向量化的文本：有实体名时放在正文前，提升"实体相关但正文未出现实体名"的召回。"""
    entity_name = (chunk.get("entity_name") or "").strip()
    content = chunk.get("content", "")
    return f"{entity_name}\n{content}" if entity_name else content


async def embed_chunks_dense_sparse(chunks: list[dict], client, batch_size: int = 4) -> list[dict]:
    """批量向量化所有切片。

    client.embed(texts, is_query=False) 需返回 {"dense": [[...]], "sparse": [{dim: weight}]}。
    每批都会校验返回数量是否与输入一致，避免错位绑定向量。
    """
    if not chunks:
        return []
    output: list[dict] = []
    batch_size = max(1, int(batch_size or 4))

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start:start + batch_size]
        texts = [_embedding_text(chunk) for chunk in batch]
        # 一次调用同时拿到稠密+稀疏向量（BGE-M3 一次前向 / 兜底方案内部生成两类向量）
        embedded = await client.embed(texts, is_query=False)
        dense_list, sparse_list = embedded["dense"], embedded["sparse"]

        # 防御：请求 4 条就必须返回 4 条，否则直接抛错终止导入
        if len(dense_list) != len(batch) or len(sparse_list) != len(batch):
            raise ValueError("Embedding 响应数量与输入块数量不一致")

        # 向量绑定回原切片（保留原字段，新增 dense_vector / sparse_vector）
        output.extend(
            {**row, "dense_vector": dense, "sparse_vector": sparse}
            for row, dense, sparse in zip(batch, dense_list, sparse_list)
        )
        logger.info("BGE-M3 向量化进度：%d/%d", min(start + len(batch), len(chunks)), len(chunks))

    return output


async def bge_embedding_node(state, client=None, batch_size: int = 4):
    """节点入口：要求必须注入 embedding 客户端，处理完成后推进状态。"""
    if client is None:
        raise RuntimeError("需要注入 BGE-M3 embedding client")
    state.chunks = await embed_chunks_dense_sparse(state.chunks, client, batch_size)
    state.status = "embedded"
    return state

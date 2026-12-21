"""BGE-M3 本地向量化（沿用上个项目：pymilvus.model.hybrid.BGEM3EmbeddingFunction）。

核心接口：
    await client.embed(texts, is_query=False) -> {"dense": [[1024 维]], "sparse": [{维度: 权重}]}
    await client.embed_dense(texts) / embed_sparse(texts)
    await client.ping()

实现说明（与上个项目 utils/embedding_utils.py 保持一致）：
    - 使用 BGEM3EmbeddingFunction(model_name=BGE_M3_PATH, device=BGE_DEVICE, use_fp16=BGE_FP16)；
    - 统一调用 encode_documents(texts)（上个项目查询与文档都走 encode_documents）；
    - 一次前向同时得到 dense 向量与 sparse CSR 矩阵：
        dense  -> list[list[float]]
        sparse -> list[dict[int, float]]（把 CSR 的 indices/data 按行转成字典，适配 Milvus SPARSE_FLOAT_VECTOR）
    - 模型懒加载（首次调用时在线程中加载），异步接口用 asyncio.to_thread 避免阻塞事件循环；
    - 使用 asyncio.Lock 保证同一时刻只有一个推理任务占用 GPU。
"""
from __future__ import annotations

import asyncio
import threading
from typing import Iterable

from config.embedding_config import EmbeddingConfig, load_embedding_config
from utils.logger import get_logger

logger = get_logger("utils.embedding")


class BGE_M3EmbeddingClient:
    def __init__(self, config: EmbeddingConfig | None = None):
        self.config = config or load_embedding_config()
        self._model = None
        self._lock = threading.Lock()       # 模型加载互斥（线程池中执行）
        self._async_lock = asyncio.Lock()   # 推理串行化（保护 GPU）

    def _load_model(self):
        """懒加载 BGEM3EmbeddingFunction；依赖缺失时给出明确安装提示。"""
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is not None:
                return self._model
            try:
                from pymilvus.model.hybrid import BGEM3EmbeddingFunction
            except ImportError as exc:
                raise RuntimeError(
                    "缺少 BGE-M3 依赖（pymilvus[model] / FlagEmbedding / torch），请安装 requirements.txt"
                ) from exc
            model_name = self.config.bge_m3_path or self.config.bge_m3
            # 设备兜底：.env 配置 cuda:0 但当前 torch 为 CPU 版 / 无可用 GPU 时，自动改用 cpu + 关闭 fp16
            device, use_fp16 = self.config.device, self.config.fp16
            if str(device).lower().startswith("cuda"):
                try:
                    import torch

                    if not torch.cuda.is_available():
                        logger.warning("BGE_DEVICE=%s 但当前 torch 不支持 CUDA（torch=%s），自动改用 CPU 推理", device, torch.__version__)
                        device, use_fp16 = "cpu", False
                except Exception:
                    device, use_fp16 = "cpu", False
            logger.info("加载 BGE-M3 模型：%s (device=%s, fp16=%s)", model_name, device, use_fp16)
            self._model = BGEM3EmbeddingFunction(
                model_name=model_name,
                device=device,
                use_fp16=use_fp16,
            )
            return self._model

    def _encode_sync(self, texts: list[str]) -> dict:
        """同步推理：encode_documents 同时产出 dense 与 sparse 向量并转换格式。"""
        model = self._load_model()
        embeddings = model.encode_documents(texts)
        # dense：numpy ndarray 每行转成 Python list
        dense = [d.tolist() if hasattr(d, "tolist") else list(d) for d in embeddings["dense"]]
        # sparse：CSR 矩阵按行拆成 {列索引: 权重} 字典（与上个项目 generate_embeddings 一致）
        sparse_matrix = embeddings["sparse"]
        sparse: list[dict[int, float]] = []
        for i in range(len(texts)):
            start, end = sparse_matrix.indptr[i], sparse_matrix.indptr[i + 1]
            indices = sparse_matrix.indices[start:end].tolist()
            data = sparse_matrix.data[start:end].tolist()
            sparse.append({int(k): float(v) for k, v in zip(indices, data)})
        return {"dense": dense, "sparse": sparse}

    async def embed(self, texts: Iterable[str], *, is_query: bool = False) -> dict:
        """异步向量化入口；is_query 参数保留用于接口兼容，统一走 encode_documents（与上个项目一致）。"""
        items = [str(t) for t in texts]
        if not items:
            return {"dense": [], "sparse": []}
        async with self._async_lock:
            return await asyncio.to_thread(self._encode_sync, items)

    async def embed_dense(self, texts: Iterable[str]) -> list[list[float]]:
        return (await self.embed(texts))["dense"]

    async def embed_sparse(self, texts: Iterable[str]) -> list[dict[int, float]]:
        return (await self.embed(texts))["sparse"]

    async def ping(self) -> bool:
        """轻量健康检查：模型目录存在且已安装 pymilvus（不触发模型加载）。"""
        if not self.config.model_path_ready and self.config.bge_m3_path:
            return False
        try:
            import importlib.util

            return importlib.util.find_spec("pymilvus") is not None
        except Exception:
            return False


_embedding_client: BGE_M3EmbeddingClient | None = None


def get_embedding_client() -> BGE_M3EmbeddingClient:
    """返回进程内单例的本地 BGE-M3 客户端。"""
    global _embedding_client
    if _embedding_client is None:
        _embedding_client = BGE_M3EmbeddingClient()
    return _embedding_client

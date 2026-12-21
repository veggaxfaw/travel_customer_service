"""BGE-M3 本地向量模型配置（与上个项目一致，只使用本地 BGE-M3）。"""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

from config.app_config import ROOT_DIR

load_dotenv(ROOT_DIR / ".env")


@dataclass(frozen=True)
class EmbeddingConfig:
    bge_m3_path: str      # 本地 BGE-M3 模型目录（ModelScope 缓存下的 snapshots/master）
    bge_m3: str           # 模型名（BAAI/bge-m3）
    device: str           # 运行设备（cuda:0 / cpu）
    fp16: bool            # 是否半精度
    dim: int = 1024       # dense 向量维度（BGE-M3 固定 1024）
    batch_size: int = 4   # 导入向量化批大小（适配 4GB 显存）

    @property
    def model_path_ready(self) -> bool:
        """本地模型目录是否存在（健康检查用，不加载模型）。"""
        return bool(self.bge_m3_path) and Path(self.bge_m3_path).exists()


@lru_cache(maxsize=1)
def load_embedding_config() -> EmbeddingConfig:
    return EmbeddingConfig(
        bge_m3_path=os.getenv("BGE_M3_PATH", ""),
        bge_m3=os.getenv("BGE_M3", "BAAI/bge-m3"),
        device=os.getenv("BGE_DEVICE", "cuda:0"),
        fp16=os.getenv("BGE_FP16", "True").strip().lower() in {"1", "true", "yes"},
        dim=int(os.getenv("EMBEDDING_DIM", "1024") or 1024),
        batch_size=int(os.getenv("EMBEDDING_BATCH_SIZE", "4") or 4),
    )

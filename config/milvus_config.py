"""Milvus 连接与集合配置。"""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

from dotenv import load_dotenv

from config.app_config import ROOT_DIR

load_dotenv(ROOT_DIR / ".env")


@dataclass(frozen=True)
class MilvusConfig:
    uri: str
    chunks_collection: str
    entity_collection: str
    metric_type: str = "COSINE"
    dense_weight: float = 0.8
    sparse_weight: float = 0.2


@lru_cache(maxsize=1)
def load_milvus_config() -> MilvusConfig:
    return MilvusConfig(
        uri=os.getenv("MILVUS_URL", "http://192.168.10.150:19530"),
        chunks_collection=os.getenv("CHUNKS_COLLECTION", "travel_kb_chunks"),
        entity_collection=os.getenv(
            "ENTITY_NAME_COLLECTION", os.getenv("ITEM_NAME_COLLECTION", "travel_kb_entities")
        ),
        metric_type=os.getenv("MILVUS_METRIC_TYPE", "COSINE"),
        dense_weight=float(os.getenv("MILVUS_DENSE_WEIGHT", "0.8") or 0.8),
        sparse_weight=float(os.getenv("MILVUS_SPARSE_WEIGHT", "0.2") or 0.2),
    )

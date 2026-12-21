"""DashScope TextReRank 重排配置。"""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

from dotenv import load_dotenv

from config.app_config import ROOT_DIR

load_dotenv(ROOT_DIR / ".env")


@dataclass(frozen=True)
class RerankerConfig:
    api_key: str
    model: str
    instruct: str
    enabled: bool = True

    @property
    def configured(self) -> bool:
        key = (self.api_key or "").strip()
        return self.enabled and bool(key) and "xxxx" not in key.lower() and bool(self.model)


@lru_cache(maxsize=1)
def load_reranker_config() -> RerankerConfig:
    return RerankerConfig(
        api_key=os.getenv("OPENAI_API_KEY", ""),
        model=os.getenv("TEXT_RERANK_MODEL", "qwen3-rerank"),
        instruct=os.getenv(
            "TEXT_RERANK_INSTRUCT",
            "针对给定的查询，检索能够解答该查询的相关段落",
        ),
        enabled=os.getenv("RERANK_ENABLED", "true").strip().lower() in {"1", "true", "yes", "on"},
    )

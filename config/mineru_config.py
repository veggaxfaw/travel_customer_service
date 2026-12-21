"""MinerU 在线文档转换 API 配置。"""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

from dotenv import load_dotenv

from config.app_config import ROOT_DIR

load_dotenv(ROOT_DIR / ".env")


@dataclass(frozen=True)
class MineruConfig:
    base_url: str
    api_token: str
    timeout: int = 300
    poll_interval: int = 3
    model_version: str = "pipeline"

    @property
    def configured(self) -> bool:
        return bool(self.api_token and self.base_url)


@lru_cache(maxsize=1)
def load_mineru_config() -> MineruConfig:
    return MineruConfig(
        base_url=os.getenv("MINERU_BASE_URL", "https://mineru.net/api/v4").rstrip("/"),
        api_token=os.getenv("MINERU_API_TOKEN", ""),
        timeout=int(os.getenv("MINERU_TIMEOUT", "300") or 300),
        poll_interval=int(os.getenv("MINERU_POLL_INTERVAL", "3") or 3),
        model_version=os.getenv("MINERU_MODEL_VERSION", "pipeline"),
    )

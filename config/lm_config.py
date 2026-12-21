"""LLM / VL 模型配置（DashScope OpenAI 兼容接口）。"""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

from dotenv import load_dotenv

from config.app_config import ROOT_DIR

load_dotenv(ROOT_DIR / ".env")


@dataclass(frozen=True)
class LMConfig:
    base_url: str
    api_key: str
    llm_model: str
    vl_model: str
    item_model: str
    temperature: float
    timeout: float = 60.0

    @property
    def configured(self) -> bool:
        key = (self.api_key or "").strip()
        return bool(key) and "xxxx" not in key.lower()


@lru_cache(maxsize=1)
def load_lm_config() -> LMConfig:
    return LMConfig(
        base_url=os.getenv("OPENAI_API_BASE", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
        api_key=os.getenv("OPENAI_API_KEY", ""),
        llm_model=os.getenv("LLM_DEFAULT_MODEL", "qwen-flash"),
        vl_model=os.getenv("VL_MODEL", "qwen3-vl-plus"),
        item_model=os.getenv("ITEM_MODEL", os.getenv("LLM_DEFAULT_MODEL", "qwen-flash")),
        temperature=float(os.getenv("LLM_DEFAULT_TEMPERATURE", "0.1") or 0.1),
        timeout=float(os.getenv("LLM_TIMEOUT", "60") or 60),
    )

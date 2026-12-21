"""百炼 WebSearch MCP 配置。"""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

from dotenv import load_dotenv

from config.app_config import ROOT_DIR

load_dotenv(ROOT_DIR / ".env")


@dataclass(frozen=True)
class McpConfig:
    base_url: str
    api_key: str
    enabled: bool = True
    timeout: int = 10
    tool_name: str = "bailian_web_search"

    @property
    def configured(self) -> bool:
        return self.enabled and bool(self.base_url) and bool(self.api_key)


@lru_cache(maxsize=1)
def load_mcp_config() -> McpConfig:
    return McpConfig(
        base_url=os.getenv("MCP_DASHSCOPE_BASE_URL", ""),
        api_key=os.getenv("OPENAI_API_KEY", ""),
        enabled=os.getenv("WEB_SEARCH_ENABLED", "true").strip().lower() in {"1", "true", "yes", "on"},
        timeout=int(os.getenv("WEB_SEARCH_TIMEOUT", "10") or 10),
    )

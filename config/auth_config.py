"""鉴权与权限配置（全部来自 .env，可覆盖）。

字段说明：
    enabled          : AUTH_ENABLED，是否开启鉴权（默认开启；测试中可设为 false 跳过所有校验）
    secret           : AUTH_SECRET，签名普通用户会话 Cookie 的 HMAC 密钥（生产务必改为随机长串）
    cookie_name      : AUTH_COOKIE_NAME，普通用户匿名身份 Cookie 名称
    cookie_ttl_days  : AUTH_COOKIE_TTL_DAYS，普通用户 Cookie 有效期（天）
    cookie_secure    : AUTH_COOKIE_SECURE，是否仅 HTTPS 发送 Cookie（生产 https 部署时设为 true）
    admin_api_key    : ADMIN_API_KEY，知识库管理员密钥（请求头 X-API-Key）
    agent_api_key    : AGENT_API_KEY，人工坐席密钥（请求头 X-API-Key）
    agent_id         : AGENT_ID，坐席密钥对应的坐席标识（写入工单 assigned_agent / 回复 agent_id）
    cors_origins     : CORS_ORIGINS，允许跨域的前端来源（逗号分隔）
环境变量在模块导入时通过 dotenv 从项目根目录 .env 加载；load_auth_config 使用 lru_cache 缓存单例。
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

from dotenv import load_dotenv

from config.app_config import ROOT_DIR

load_dotenv(ROOT_DIR / ".env")

DEFAULT_SECRET = "dev-insecure-change-me"
DEFAULT_CORS_ORIGINS = "http://localhost:8000,http://127.0.0.1:8000"


def _bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class AuthConfig:
    enabled: bool = True
    secret: str = DEFAULT_SECRET
    cookie_name: str = "travel_cs_user"
    cookie_ttl_days: int = 30
    cookie_secure: bool = False
    admin_api_key: str = ""
    agent_api_key: str = ""
    agent_id: str = "agent-001"
    cors_origins: tuple[str, ...] = ("http://localhost:8000", "http://127.0.0.1:8000")

    @property
    def using_default_secret(self) -> bool:
        return not self.secret or self.secret == DEFAULT_SECRET


@lru_cache(maxsize=1)
def load_auth_config() -> AuthConfig:
    origins = tuple(
        item.strip()
        for item in os.getenv("CORS_ORIGINS", DEFAULT_CORS_ORIGINS).split(",")
        if item.strip()
    )
    return AuthConfig(
        enabled=_bool("AUTH_ENABLED", True),
        secret=os.getenv("AUTH_SECRET", "").strip() or DEFAULT_SECRET,
        cookie_name=os.getenv("AUTH_COOKIE_NAME", "travel_cs_user").strip() or "travel_cs_user",
        cookie_ttl_days=_int("AUTH_COOKIE_TTL_DAYS", 30),
        cookie_secure=_bool("AUTH_COOKIE_SECURE", False),
        admin_api_key=os.getenv("ADMIN_API_KEY", "").strip(),
        agent_api_key=os.getenv("AGENT_API_KEY", "").strip(),
        agent_id=os.getenv("AGENT_ID", "agent-001").strip() or "agent-001",
        cors_origins=origins,
    )

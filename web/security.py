"""鉴权与权限校验：签名 Cookie（普通用户）+ API Key（坐席 / 管理员）。

角色：
    user  : 普通客户。首次访问由后端签发匿名身份 Cookie（HMAC 签名的 uid），
            只能访问归属于该 uid 的会话（chat / stream / history / handoff）。
    agent : 人工坐席，通过请求头 X-API-Key 携带 AGENT_API_KEY 认证。
    admin : 知识库管理员，通过请求头 X-API-Key 携带 ADMIN_API_KEY 认证。

要点：
    - 每个请求由 get_identity 解析身份：X-API-Key 优先，其次签名 Cookie；
    - require_user 用于普通用户接口：无身份时自动签发匿名 Cookie 并绑定到本次响应；
    - require_roles 用于坐席/管理员接口：无凭证 401、角色不足 403、无效 API Key 401；
    - AUTH_ENABLED=false 时所有校验直接放行（返回 admin 身份），便于测试或本地关闭鉴权；
    - token 实现仅依赖标准库（HMAC-SHA256 + base64url），不引入额外依赖。
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
import uuid
from typing import Callable

from fastapi import Depends, HTTPException, Request, Response
from fastapi.security import APIKeyHeader

from config.auth_config import load_auth_config
from utils.logger import get_logger

logger = get_logger("web.security")

ROLE_USER = "user"
ROLE_AGENT = "agent"
ROLE_ADMIN = "admin"

_api_key_scheme = APIKeyHeader(name="X-API-Key", auto_error=False)


def _b64encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64decode(text: str) -> bytes:
    padding = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode(text + padding)


def sign_token(payload: dict, secret: str) -> str:
    body = _b64encode(json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
    signature = _b64encode(hmac.new(secret.encode("utf-8"), body.encode("ascii"), hashlib.sha256).digest())
    return f"{body}.{signature}"


def verify_token(token: str, secret: str) -> dict | None:
    if not token or "." not in token:
        return None
    body, signature = token.rsplit(".", 1)
    expected = _b64encode(hmac.new(secret.encode("utf-8"), body.encode("ascii"), hashlib.sha256).digest())
    if not hmac.compare_digest(signature, expected):
        return None
    try:
        payload = json.loads(_b64decode(body).decode("utf-8"))
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None
    exp = payload.get("exp")
    if exp is not None and int(exp) < int(time.time()):
        return None
    return payload


class Identity:
    """当前请求身份。role ∈ {user, agent, admin}；anonymous 表示由系统签发的匿名普通用户。"""

    __slots__ = ("user_id", "role", "anonymous")

    def __init__(self, user_id: str, role: str, anonymous: bool = False):
        self.user_id = user_id
        self.role = role
        self.anonymous = anonymous or role == ROLE_USER

    def __repr__(self) -> str:
        return f"Identity(user_id={self.user_id!r}, role={self.role!r}, anonymous={self.anonymous})"


def _api_key_identity(api_key: str | None) -> Identity | None:
    key = (api_key or "").strip()
    if not key:
        return None
    cfg = load_auth_config()
    if cfg.admin_api_key and hmac.compare_digest(key, cfg.admin_api_key):
        return Identity(user_id="admin", role=ROLE_ADMIN)
    if cfg.agent_api_key and hmac.compare_digest(key, cfg.agent_api_key):
        return Identity(user_id=cfg.agent_id, role=ROLE_AGENT)
    return None


def _cookie_identity(request: Request) -> Identity | None:
    cfg = load_auth_config()
    token = request.cookies.get(cfg.cookie_name)
    if not token:
        return None
    payload = verify_token(token, cfg.secret)
    if not payload or not payload.get("uid"):
        return None
    role = payload.get("role") or ROLE_USER
    if role != ROLE_USER:
        # 只有后端签发的匿名用户 Cookie 走本通道；坐席/管理员必须使用 API Key
        return None
    return Identity(user_id=str(payload["uid"]), role=ROLE_USER, anonymous=bool(payload.get("anon", True)))


def get_identity(request: Request) -> Identity | None:
    return _api_key_identity(request.headers.get("X-API-Key")) or _cookie_identity(request)


def _issue_user_cookie(response: Response) -> Identity:
    cfg = load_auth_config()
    if cfg.using_default_secret and not getattr(_issue_user_cookie, "_warned", False):
        _issue_user_cookie._warned = True  # type: ignore[attr-defined]
        logger.warning("AUTH_SECRET 未配置，正在使用默认开发密钥；生产环境请在 .env 设置随机长串")
    uid = "u-" + uuid.uuid4().hex
    ttl_seconds = max(1, cfg.cookie_ttl_days) * 86400
    token = sign_token(
        {"uid": uid, "role": ROLE_USER, "anon": True, "exp": int(time.time()) + ttl_seconds},
        cfg.secret,
    )
    response.set_cookie(
        key=cfg.cookie_name,
        value=token,
        max_age=ttl_seconds,
        path="/",
        httponly=True,
        samesite="lax",
        secure=cfg.cookie_secure,
    )
    return Identity(user_id=uid, role=ROLE_USER, anonymous=True)


def require_user(request: Request, response: Response) -> Identity:
    """普通用户接口依赖：已有身份直接返回，否则签发匿名用户 Cookie。"""
    cfg = load_auth_config()
    if not cfg.enabled:
        return Identity(user_id="local", role=ROLE_ADMIN)
    identity = get_identity(request)
    if identity is not None:
        return identity
    return _issue_user_cookie(response)


def require_roles(*roles: str) -> Callable:
    """坐席/管理员接口依赖工厂：校验 X-API-Key 对应的角色。"""
    allowed = set(roles)

    def _dependency(request: Request, api_key: str | None = Depends(_api_key_scheme)) -> Identity:
        cfg = load_auth_config()
        if not cfg.enabled:
            return Identity(user_id="local", role=ROLE_ADMIN)
        header_key = (request.headers.get("X-API-Key") or "").strip()
        identity = _api_key_identity(api_key)
        if identity is None and header_key:
            raise HTTPException(
                status_code=401,
                detail="无效的 API Key",
                headers={"WWW-Authenticate": "ApiKey"},
            )
        if identity is None:
            # 普通用户 Cookie 不是坐席/管理员凭证
            identity = _cookie_identity(request)
        if identity is None:
            raise HTTPException(
                status_code=401,
                detail="需要 X-API-Key 凭证",
                headers={"WWW-Authenticate": "ApiKey"},
            )
        if identity.role not in allowed:
            raise HTTPException(status_code=403, detail="权限不足：当前身份无权访问该接口")
        return identity

    return _dependency

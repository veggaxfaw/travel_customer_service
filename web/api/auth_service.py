"""认证 API 路由：/api/auth/me。

普通用户无需登录：首次访问 /api/auth/me（或任何普通用户接口）时，
后端签发 HttpOnly 签名 Cookie 作为匿名身份（uid），后续请求凭该 Cookie 识别。
坐席/管理员不在此登录，使用请求头 X-API-Key（AGENT_API_KEY / ADMIN_API_KEY）。
"""
from __future__ import annotations

from fastapi import APIRouter, Depends

from config.auth_config import load_auth_config
from web.security import Identity, require_user

router = APIRouter(prefix="/api/auth", tags=["认证"])


@router.get("/me")
async def me(identity: Identity = Depends(require_user)):
    cfg = load_auth_config()
    return {
        "code": 200,
        "auth_enabled": cfg.enabled,
        "user_id": identity.user_id,
        "role": identity.role,
        "anonymous": identity.anonymous,
    }

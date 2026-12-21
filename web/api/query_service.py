"""会话 API 路由（对话、SSE、历史、转人工、人工坐席工单）。

对话流程（两种模式）：
    流式：POST /api/chat {query, session_id, stream:true}
            → 创建 session 对应的 asyncio 队列，后台任务运行 run_query
            → 节点通过 metadata["emit"] 把 delta/citations/handoff/final 推入队列
            → 前端 EventSource 连接 GET /api/stream/{session_id} 接收事件
            → 任务结束 finally 关闭队列（推送哨兵）
    非流式：POST /api/chat {stream:false} → 直接 await run_query 并返回完整 JSON

会话与人工坐席：
    - GET/DELETE /api/history/{session_id}：读取/清空 MongoDB 会话历史
    - POST /api/sessions/{session_id}/handoff：页面「转人工」按钮，走转人工节点创建工单
    - GET /api/handoffs、POST /{id}/accept|messages|close：坐席在 Swagger 演示接单、回复、关闭；
      坐席回复会写入 chat_message（role=agent），并尽力通过 SSE 推 agent_message 事件
"""
from __future__ import annotations

import uuid

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from config.auth_config import load_auth_config
from processor.query_processor.main_graph import run_query
from processor.query_processor.state import QueryState
from utils.logger import get_logger
from utils.sse_utils import (
    close_sse_session,
    create_sse_queue,
    get_sse_queue,
    push_to_session,
    sse_generator,
)
from utils.task_utils import get_task_result, set_task_result, update_task_status
from web.api.dependencies import build_dependencies
from web.security import ROLE_ADMIN, ROLE_AGENT, Identity, require_roles, require_user

logger = get_logger("api.query")
# 普通用户接口（会话 / 历史 / 转人工）：匿名 Cookie 身份 + 会话归属校验
router = APIRouter(prefix="/api", tags=["会话"])
# 坐席接口（工单）：必须携带 X-API-Key（AGENT_API_KEY 或 ADMIN_API_KEY）
agent_router = APIRouter(
    prefix="/api",
    tags=["人工坐席"],
    dependencies=[Depends(require_roles(ROLE_AGENT, ROLE_ADMIN))],
)
_require_staff = require_roles(ROLE_AGENT, ROLE_ADMIN)


def _auth_enabled() -> bool:
    return load_auth_config().enabled


async def _check_session_owner(session_id: str, identity: Identity, *, claim: bool = False) -> None:
    """普通用户只能访问归属于自己 uid 的会话；管理员或关闭鉴权时放行。

    claim=True 用于首次写入（/api/chat）：未绑定的会话会绑定到当前用户，已绑定他人返回 404。
    claim=False 用于读取/删除/SSE/转人工：必须已归属于当前用户，否则返回 404（不暴露会话是否存在）。
    """
    if not _auth_enabled() or identity.role == ROLE_ADMIN:
        return
    store = build_dependencies()["history_store"]
    if claim:
        allowed = await store.claim_session(session_id, identity.user_id)
    else:
        allowed = (await store.get_session_owner(session_id)) == identity.user_id
    if not allowed:
        raise HTTPException(status_code=404, detail="会话不存在或无权访问")


def _resolve_agent_id(req_agent_id: str, identity: Identity) -> str:
    """坐席身份以凭证为准，忽略请求体里的 agent_id，防止冒充其他坐席。"""
    if not _auth_enabled():
        return (req_agent_id or "").strip() or "agent"
    if identity.role == ROLE_AGENT:
        return identity.user_id
    return (req_agent_id or "").strip() or identity.user_id


def _ensure_ticket_assignee(ticket: dict, identity: Identity, *, require_assigned: bool = False) -> None:
    """坐席只能操作未分配或分配给自己的工单；管理员放行。"""
    if not _auth_enabled() or identity.role == ROLE_ADMIN:
        return
    assigned = ticket.get("assigned_agent")
    if require_assigned and not assigned:
        raise HTTPException(status_code=403, detail="请先接单后再操作该工单")
    if assigned and assigned != identity.user_id:
        raise HTTPException(status_code=403, detail="工单已由其他坐席接单，无法操作")


class ChatRequest(BaseModel):
    query: str
    session_id: str = ""
    stream: bool = True
    is_stream: bool | None = None


class AgentReplyRequest(BaseModel):
    content: str
    agent_id: str = "agent"


class AcceptRequest(BaseModel):
    agent_id: str = "agent"


class CloseRequest(BaseModel):
    resolution: str = ""
    resume_bot: bool = True


def _resolve_stream(req: ChatRequest) -> bool:
    return req.is_stream if req.is_stream is not None else req.stream


async def _run_query_task(state: QueryState, stream: bool) -> None:
    deps = build_dependencies()
    if stream:
        deps["history_store"]  # noqa: B018  确认依赖已构造
        state.metadata["emit"] = lambda event, data: push_to_session(state.session_id, event, data)
    else:
        state.metadata.pop("emit", None)
    try:
        result = await run_query(state, deps)
        set_task_result(state.session_id, "answer", result.answer)
        set_task_result(state.session_id, "image_urls", result.image_urls)
        update_task_status(state.session_id, "completed")
    except Exception as exc:
        logger.exception("查询任务失败 session=%s", state.session_id)
        state.status = "failed"
        state.error = str(exc)
        update_task_status(state.session_id, "failed", error=str(exc))
        if stream:
            await push_to_session(state.session_id, "error", {"error": str(exc)})
            await push_to_session(state.session_id, "final", {
                "answer": f"抱歉，处理您的问题时出现异常：{exc}",
                "citations": [], "refused": True, "image_urls": [], "status": "failed",
            })
    finally:
        if stream:
            await close_sse_session(state.session_id)


@router.post("/sessions")
async def create_session(identity: Identity = Depends(require_user)):
    """为当前普通用户创建一个新的会话（服务端生成随机 session_id 并绑定归属）。"""
    session_id = f"sess-{uuid.uuid4().hex[:16]}"
    if _auth_enabled():
        await build_dependencies()["history_store"].claim_session(session_id, identity.user_id)
    return {"code": 200, "session_id": session_id}


@router.post("/chat")
async def chat(
    req: ChatRequest,
    background_tasks: BackgroundTasks,
    identity: Identity = Depends(require_user),
):
    query = (req.query or "").strip()
    if not query:
        raise HTTPException(status_code=400, detail="问题不能为空")
    session_id = (req.session_id or "").strip() or f"sess-{uuid.uuid4().hex[:12]}"
    await _check_session_owner(session_id, identity, claim=True)
    stream = _resolve_stream(req)
    state = QueryState.from_request({
        "query": query, "session_id": session_id, "request_id": uuid.uuid4().hex,
    })
    update_task_status(session_id, "processing")
    if stream:
        create_sse_queue(session_id)
        background_tasks.add_task(_run_query_task, state, True)
        return {"message": "结果正在处理中...", "session_id": session_id, "request_id": state.request_id}
    result = await _run_query_task_return(state, False)
    return {"message": "处理完成", "session_id": session_id, **result.to_response()}


async def _run_query_task_return(state: QueryState, stream: bool = False) -> QueryState:
    deps = build_dependencies()
    if stream:
        state.metadata["emit"] = lambda event, data: push_to_session(state.session_id, event, data)
    try:
        return await run_query(state, deps)
    except Exception as exc:
        logger.exception("查询任务失败 session=%s", state.session_id)
        state.status = "failed"
        state.error = str(exc)
        return state


@router.get("/stream/{session_id}")
async def stream(session_id: str, request: Request, identity: Identity = Depends(require_user)):
    await _check_session_owner(session_id, identity)
    if get_sse_queue(session_id) is None:
        raise HTTPException(status_code=404, detail="没有找到对应的数据流，可能已结束")
    return StreamingResponse(
        sse_generator(session_id, request),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/history/{session_id}")
async def get_history(session_id: str, identity: Identity = Depends(require_user)):
    await _check_session_owner(session_id, identity)
    deps = build_dependencies()
    try:
        items = await deps["history_store"].get_messages(session_id, limit=200)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"读取历史失败：{exc}") from exc
    return {
        "session_id": session_id,
        "items": [
            {
                "id": item.get("id"),
                "role": item.get("role"),
                "content": item.get("content") or item.get("text") or "",
                "text": item.get("content") or item.get("text") or "",
                "intent": item.get("intent", ""),
                "citations": item.get("citations", []),
                "image_urls": item.get("image_urls", []),
                "refused": item.get("refused", False),
                "ticket_id": item.get("ticket_id"),
                "ts": item.get("ts"),
            }
            for item in items
        ],
    }


@router.delete("/history/{session_id}")
async def clear_history(session_id: str, identity: Identity = Depends(require_user)):
    await _check_session_owner(session_id, identity)
    deps = build_dependencies()
    try:
        deleted = await deps["history_store"].clear_history(session_id)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"清空历史失败：{exc}") from exc
    return {"code": 200, "deleted": deleted}


@router.post("/sessions/{session_id}/handoff")
async def request_handoff(session_id: str, identity: Identity = Depends(require_user)):
    """页面「转人工」按钮：走转人工节点创建工单并返回排队信息。"""
    await _check_session_owner(session_id, identity)
    state = QueryState.from_request({
        "query": "转人工", "session_id": session_id, "request_id": uuid.uuid4().hex,
    })
    result = await _run_query_task_return(state, False)
    if result.status == "failed":
        raise HTTPException(status_code=500, detail=result.error or "转人工失败")
    return {"code": 200, **result.to_response()}


# ---------------- 人工坐席工单接口（需 X-API-Key：AGENT_API_KEY / ADMIN_API_KEY） ----------------

@agent_router.get("/handoffs")
async def list_handoffs(status: str | None = None):
    deps = build_dependencies()
    items = await deps["handoff_store"].list_tickets(status=status)
    return {"code": 200, "items": items}


@agent_router.get("/handoffs/{ticket_id}")
async def get_handoff(ticket_id: str):
    deps = build_dependencies()
    ticket = await deps["handoff_store"].get_ticket(ticket_id)
    if not ticket:
        raise HTTPException(status_code=404, detail="工单不存在")
    return {"code": 200, "ticket": ticket}


@agent_router.post("/handoffs/{ticket_id}/accept")
async def accept_handoff(
    ticket_id: str,
    req: AcceptRequest = AcceptRequest(),
    identity: Identity = Depends(_require_staff),
):
    deps = build_dependencies()
    agent_id = _resolve_agent_id(req.agent_id, identity)
    try:
        ticket = await deps["handoff_store"].accept_ticket(ticket_id, agent_id)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if not ticket:
        raise HTTPException(status_code=404, detail="工单不存在")
    return {"code": 200, "ticket": ticket}


@agent_router.post("/handoffs/{ticket_id}/messages")
async def reply_handoff(
    ticket_id: str,
    req: AgentReplyRequest,
    identity: Identity = Depends(_require_staff),
):
    content = (req.content or "").strip()
    if not content:
        raise HTTPException(status_code=400, detail="回复内容不能为空")
    deps = build_dependencies()
    handoff_store = deps["handoff_store"]
    ticket = await handoff_store.get_ticket(ticket_id)
    if not ticket:
        raise HTTPException(status_code=404, detail="工单不存在")
    _ensure_ticket_assignee(ticket, identity)
    agent_id = _resolve_agent_id(req.agent_id, identity)
    if ticket.get("status") == "queued":
        # 坐席直接回复时自动接单
        try:
            ticket = await handoff_store.accept_ticket(ticket_id, agent_id) or ticket
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
    ticket = await handoff_store.add_agent_message(ticket_id, content, agent_id)
    session_id = (ticket or {}).get("session_id", "")
    if session_id:
        try:
            await deps["history_store"].save_message(
                session_id, "agent", content, ticket_id=ticket_id, intent="agent_reply"
            )
        except Exception as exc:
            logger.warning("保存坐席回复到历史失败：%s", exc)
        await push_to_session(session_id, "agent_message", {
            "ticket_id": ticket_id, "content": content, "agent_id": agent_id,
        })
    return {"code": 200, "ticket": ticket}


@agent_router.post("/handoffs/{ticket_id}/close")
async def close_handoff(
    ticket_id: str,
    req: CloseRequest = CloseRequest(),
    identity: Identity = Depends(_require_staff),
):
    deps = build_dependencies()
    ticket = await deps["handoff_store"].get_ticket(ticket_id)
    if not ticket:
        raise HTTPException(status_code=404, detail="工单不存在")
    _ensure_ticket_assignee(ticket, identity, require_assigned=True)
    ticket = await deps["handoff_store"].close_ticket(ticket_id, req.resolution, req.resume_bot)
    session_id = ticket.get("session_id", "") if ticket else ""
    if session_id:
        text = "人工客服已结束本次服务。" + ("已为您切回智能客服，欢迎继续提问。" if req.resume_bot else "")
        try:
            await deps["history_store"].save_message(
                session_id, "assistant", text, ticket_id=ticket_id, intent="handoff_closed"
            )
        except Exception as exc:
            logger.warning("保存工单关闭消息失败：%s", exc)
        await push_to_session(session_id, "final", {
            "answer": text, "citations": [], "refused": False, "image_urls": [],
            "handoff_ticket": ticket, "intent": "handoff_closed", "status": "completed",
        })
    return {"code": 200, "ticket": ticket}

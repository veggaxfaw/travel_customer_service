"""导入 API 路由（/api/upload、/api/status、/api/documents、/api/kb/search）。

数据流：
    前端 upload.html 选择文件 → POST /api/upload（multipart，多文件）
      → 为每个文件创建 ImportState 与 task_id，原文件尽力上传 MinIO
      → BackgroundTasks 异步执行 run_import（导入管线 a→g）
      → 前端轮询 GET /api/status/{task_id} 查看 done_list / running_list / status / error
      → GET /api/documents 查看历史文档列表；POST /api/kb/search 做纯检索调试

说明：
    - _states 仅保存正在导入中的 ImportState，导入结束后立即压缩为 _documents 中的轻量摘要并释放
      （不再长期驻留原始文件字节 / Markdown 全文 / 全量切片）；
    - _documents 保存文档摘要与前 5 条切片预览，使用 OrderedDict + TTL + 容量上限（DOCUMENT_MAX_ENTRIES /
      DOCUMENT_TTL_SECONDS）防止内存无限增长；
    - task_utils 保存任务进度摘要（自身也带 TTL 与容量上限）；
    - 所有外部依赖通过 web/api/dependencies.build_dependencies() 统一装配，测试时可整体替换。
"""
from __future__ import annotations

import threading
import time
import uuid
from collections import OrderedDict
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, UploadFile
from pydantic import BaseModel

from config.app_config import load_app_config
from processor.import_processor.main_graph import run_import
from processor.import_processor.state import ImportState
from utils.logger import get_logger
from utils.task_utils import (
    TASK_STATUS_FAILED,
    TASK_STATUS_PROCESSING,
    add_done_task,
    add_running_task,
    clear_task,
    get_task_progress,
    update_task_status,
)
from web.api.dependencies import build_dependencies
from web.security import Identity, ROLE_ADMIN, require_roles, require_user

logger = get_logger("api.import")
# 按 PRD：普通游客即可上传文档、查看任务进度/文档列表与详情（匿名 Cookie 身份即可）；
# 删除文档、检索调试涉及知识库写操作/调试，仍需要管理员密钥（X-API-Key: ADMIN_API_KEY）。
router = APIRouter(prefix="/api", tags=["导入"])
_require_admin = require_roles(ROLE_ADMIN)

# task_id -> ImportState：仅保存正在导入中的任务，完成后压缩进 _documents 并释放
_states: dict[str, ImportState] = {}
# task_id -> 轻量文档摘要（含前 5 条切片预览），有界内存存储
_documents: "OrderedDict[str, dict[str, Any]]" = OrderedDict()
_documents_lock = threading.RLock()
_TERMINAL_DOC_STATUSES = {"completed", "failed"}


def _chunks_preview(chunks: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    return [
        {
            "chunk_index": c.get("chunk_index"),
            "title": c.get("title", ""),
            "heading_path": c.get("heading_path", ""),
            "entity_name": c.get("entity_name", ""),
            "content": (c.get("content") or "")[:300],
        }
        for c in (chunks or [])[:5]
    ]


def _build_document_record(state: ImportState) -> dict[str, Any]:
    """把完整 ImportState 压缩为文档详情/列表所需的轻量记录，不保留全文。"""
    result = state.to_result()
    status = "completed" if state.status == "done" else (state.status or "pending")
    return {
        "task_id": state.task_id,
        "file_name": result.get("file_name", ""),
        "file_title": result.get("file_title", ""),
        "file_type": result.get("file_type", ""),
        "status": status,
        "current_node": result.get("current_node", ""),
        "chunk_count": result.get("chunk_count", 0),
        "entity_count": result.get("entity_count", 0),
        "image_count": result.get("image_count", 0),
        "entities": result.get("entities", []),
        "category": result.get("category", ""),
        "city": result.get("city", ""),
        "error": result.get("error", ""),
        "source_path": result.get("source_path", ""),
        "chunks_preview": _chunks_preview(state.chunks),
        "done_list": [],
        "running_list": [],
        "created_at": state.created_at,
        "updated_ts": time.time(),
    }


def _documents_purge_locked() -> None:
    cfg = load_app_config()
    max_entries = max(1, cfg.document_max_entries)
    ttl_seconds = cfg.document_ttl_seconds
    now = time.time()
    if ttl_seconds > 0:
        for tid, rec in list(_documents.items()):
            if rec.get("status") in _TERMINAL_DOC_STATUSES and now - float(rec.get("updated_ts") or 0) > ttl_seconds:
                _documents.pop(tid, None)
    while len(_documents) > max_entries:
        evicted = False
        for tid, rec in list(_documents.items()):
            if rec.get("status") in _TERMINAL_DOC_STATUSES:
                _documents.pop(tid, None)
                evicted = True
                break
        if not evicted:
            _documents.popitem(last=False)


def _store_document(record: dict[str, Any]) -> None:
    with _documents_lock:
        tid = record["task_id"]
        record["updated_ts"] = time.time()
        _documents[tid] = record
        _documents.move_to_end(tid)
        _documents_purge_locked()


def _documents_snapshot() -> list[dict[str, Any]]:
    with _documents_lock:
        _documents_purge_locked()
        return [dict(rec) for rec in _documents.values()]


def document_store_size() -> int:
    with _documents_lock:
        _documents_purge_locked()
        return len(_documents)


async def _run_import_task(state: ImportState) -> None:
    deps = build_dependencies()
    update_task_status(state.task_id, TASK_STATUS_PROCESSING)
    try:
        await run_import(state, deps)
    except Exception as exc:
        logger.error("导入任务失败 task_id=%s: %s", state.task_id, exc)
        update_task_status(state.task_id, TASK_STATUS_FAILED, error=state.error or str(exc), result=state.to_result())
    finally:
        # 压缩为轻量文档摘要并释放完整 ImportState（原始字节 / Markdown 全文 / 全量切片）
        progress = get_task_progress(state.task_id) or {}
        record = _build_document_record(state)
        if progress:
            record["status"] = progress.get("status") or record["status"]
            record["done_list"] = list(progress.get("done_list") or [])
            record["running_list"] = list(progress.get("running_list") or [])
        _store_document(record)
        _states.pop(state.task_id, None)


@router.post("/upload")
async def upload_files(
    background_tasks: BackgroundTasks,
    files: list[UploadFile] = File(...),
    identity: Identity = Depends(require_user),
):
    task_ids: list[str] = []
    now = datetime.now()
    for file in files:
        file_name = Path(file.filename or "unnamed").name
        content = await file.read()
        task_id = str(uuid.uuid4())
        state = ImportState.from_upload(file_name, content, task_id=task_id)
        _states[task_id] = state
        _store_document(_build_document_record(state))
        add_running_task(task_id, "upload_file")

        # 原始文件尽力上传 MinIO（失败不影响本地流程）
        try:
            deps = build_dependencies()
            minio = deps.get("minio")
            if minio is not None and content:
                object_name = f"travel_files/{now.strftime('%Y%m%d%H%M%S')}/{file_name}"
                await minio.upload(object_name, content, file.content_type)
        except Exception as exc:
            logger.warning("原始文件上传 MinIO 失败（继续本地流程）：%s", exc)

        add_done_task(task_id, "upload_file")
        update_task_status(task_id, TASK_STATUS_PROCESSING)
        background_tasks.add_task(_run_import_task, state)
        task_ids.append(task_id)

    return {"code": 200, "message": "文件上传成功", "task_ids": task_ids}


@router.get("/status/{task_id}")
async def task_status(task_id: str, identity: Identity = Depends(require_user)):
    progress = get_task_progress(task_id)
    if progress is None:
        raise HTTPException(status_code=404, detail="任务不存在或已过期")
    return {"code": 200, **progress}


@router.get("/documents")
async def list_documents(identity: Identity = Depends(require_user)):
    items = []
    records = sorted(_documents_snapshot(), key=lambda r: r.get("updated_ts", 0), reverse=True)
    for rec in records:
        progress = get_task_progress(rec["task_id"])
        if progress:
            status = progress["status"]
            done_list = progress["done_list"]
            running_list = progress["running_list"]
        else:
            status = rec.get("status", "")
            done_list = rec.get("done_list", [])
            running_list = rec.get("running_list", [])
        items.append({
            "task_id": rec["task_id"],
            "file_name": rec.get("file_name", ""),
            "file_title": rec.get("file_title", ""),
            "file_type": rec.get("file_type", ""),
            "status": status,
            "done_list": done_list,
            "running_list": running_list,
            "chunk_count": rec.get("chunk_count", 0),
            "entity_count": rec.get("entity_count", 0),
            "image_count": rec.get("image_count", 0),
            "entities": rec.get("entities", []),
            "category": rec.get("category", ""),
            "city": rec.get("city", ""),
            "error": rec.get("error", ""),
        })
    return {"code": 200, "items": items}


@router.get("/documents/{task_id}")
async def document_detail(task_id: str, identity: Identity = Depends(require_user)):
    progress = get_task_progress(task_id)
    state = _states.get(task_id)
    with _documents_lock:
        _documents_purge_locked()
        rec = dict(_documents[task_id]) if task_id in _documents else None
    if rec is None and state is None and progress is None:
        raise HTTPException(status_code=404, detail="文档任务不存在")
    if progress and progress.get("result"):
        detail = progress["result"]
    else:
        detail = {
            k: v for k, v in (rec or {}).items()
            if k not in {"chunks_preview", "done_list", "running_list", "updated_ts"}
        }
    chunks_preview = (rec or {}).get("chunks_preview") or []
    if not chunks_preview and state is not None:
        chunks_preview = _chunks_preview(state.chunks)
    status = (progress or {}).get("status") or (rec or {}).get("status", "")
    return {"code": 200, "task_id": task_id, "status": status, "result": detail, "chunks_preview": chunks_preview}


@router.delete("/documents/{task_id}", dependencies=[Depends(_require_admin)])
async def delete_document(task_id: str):
    clear_task(task_id)
    _states.pop(task_id, None)
    with _documents_lock:
        _documents.pop(task_id, None)
    return {"code": 200, "message": "已移除任务记录"}


class KbSearchRequest(BaseModel):
    query: str
    top_k: int = 5
    entity_names: list[str] | None = None
    city: str | None = None


@router.post("/kb/search", dependencies=[Depends(_require_admin)])
async def kb_search(req: KbSearchRequest):
    query = (req.query or "").strip()
    if not query:
        raise HTTPException(status_code=400, detail="query 不能为空")
    deps = build_dependencies()
    filters = {}
    if req.entity_names:
        filters["entity_names"] = req.entity_names
    if req.city:
        filters["city"] = req.city
    try:
        rows = await deps["milvus"].hybrid_search(
            query, filters=filters, top_k=req.top_k, embedder=deps["embedder"]
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"检索失败：{exc}") from exc
    items = [
        {
            "chunk_id": r.get("chunk_id"),
            "file_title": r.get("file_title"),
            "heading_path": r.get("heading_path"),
            "entity_name": r.get("entity_name"),
            "category": r.get("category"),
            "city": r.get("city"),
            "score": round(float(r.get("score", 0) or 0), 4),
            "content": (r.get("content") or "")[:400],
        }
        for r in rows
    ]
    return {"code": 200, "query": query, "items": items}

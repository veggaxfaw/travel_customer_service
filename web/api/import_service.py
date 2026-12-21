"""导入 API 路由（/api/upload、/api/status、/api/documents、/api/kb/search）。

数据流：
    前端 upload.html 选择文件 → POST /api/upload（multipart，多文件）
      → 为每个文件创建 ImportState 与 task_id，原文件尽力上传 MinIO
      → BackgroundTasks 异步执行 run_import（导入管线 a→g）
      → 前端轮询 GET /api/status/{task_id} 查看 done_list / running_list / status / error
      → GET /api/documents 查看历史文档列表；POST /api/kb/search 做纯检索调试

说明：
    - _states 保存内存中的 ImportState（用于查看切分预览）；task_utils 保存任务进度摘要；
    - 所有外部依赖通过 web/api/dependencies.build_dependencies() 统一装配，测试时可整体替换。
"""
from __future__ import annotations

import uuid
from datetime import datetime
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, UploadFile
from pydantic import BaseModel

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
    list_tasks,
    update_task_status,
)
from web.api.dependencies import build_dependencies
from web.security import ROLE_ADMIN, require_roles

logger = get_logger("api.import")
# 知识库导入/文档管理/检索调试均需要管理员密钥（X-API-Key: ADMIN_API_KEY）
router = APIRouter(
    prefix="/api",
    tags=["导入"],
    dependencies=[Depends(require_roles(ROLE_ADMIN))],
)

# task_id -> ImportState（用于文档详情；列表使用 task_utils 摘要）
_states: dict[str, ImportState] = {}


async def _run_import_task(state: ImportState) -> None:
    deps = build_dependencies()
    update_task_status(state.task_id, TASK_STATUS_PROCESSING)
    try:
        await run_import(state, deps)
    except Exception as exc:
        logger.error("导入任务失败 task_id=%s: %s", state.task_id, exc)
        update_task_status(state.task_id, TASK_STATUS_FAILED, error=state.error or str(exc), result=state.to_result())


@router.post("/upload")
async def upload_files(background_tasks: BackgroundTasks, files: list[UploadFile] = File(...)):
    task_ids: list[str] = []
    now = datetime.now()
    for file in files:
        file_name = Path(file.filename or "unnamed").name
        content = await file.read()
        task_id = str(uuid.uuid4())
        state = ImportState.from_upload(file_name, content, task_id=task_id)
        _states[task_id] = state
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
async def task_status(task_id: str):
    progress = get_task_progress(task_id)
    return {"code": 200, **progress}


@router.get("/documents")
async def list_documents():
    items = []
    for task in list_tasks():
        result = task.get("result") or {}
        if not result and task["task_id"] not in _states:
            continue
        items.append({
            "task_id": task["task_id"],
            "file_name": result.get("file_name", ""),
            "file_title": result.get("file_title", ""),
            "file_type": result.get("file_type", ""),
            "status": task["status"],
            "done_list": task["done_list"],
            "running_list": task["running_list"],
            "chunk_count": result.get("chunk_count", 0),
            "entity_count": result.get("entity_count", 0),
            "image_count": result.get("image_count", 0),
            "entities": result.get("entities", []),
            "category": result.get("category", ""),
            "city": result.get("city", ""),
            "error": task.get("error", ""),
        })
    return {"code": 200, "items": items}


@router.get("/documents/{task_id}")
async def document_detail(task_id: str):
    state = _states.get(task_id)
    progress = get_task_progress(task_id)
    if state is None and task_id not in _states:
        raise HTTPException(status_code=404, detail="文档任务不存在")
    detail = progress.get("result") or {}
    chunks_preview = [
        {
            "chunk_index": c.get("chunk_index"),
            "title": c.get("title", ""),
            "heading_path": c.get("heading_path", ""),
            "entity_name": c.get("entity_name", ""),
            "content": (c.get("content") or "")[:300],
        }
        for c in (state.chunks if state else [])[:5]
    ]
    return {"code": 200, "task_id": task_id, "status": progress["status"], "result": detail, "chunks_preview": chunks_preview}


@router.delete("/documents/{task_id}")
async def delete_document(task_id: str):
    clear_task(task_id)
    _states.pop(task_id, None)
    return {"code": 200, "message": "已移除任务记录"}


class KbSearchRequest(BaseModel):
    query: str
    top_k: int = 5
    entity_names: list[str] | None = None
    city: str | None = None


@router.post("/kb/search")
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

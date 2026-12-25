"""旅游领域智能客服系统 — FastAPI 单服务入口。

启动方式：
    uvicorn main:app --host 0.0.0.0 --port 8000

挂载内容：
    - GET /        文件导入解析页（web/page/upload.html）
    - GET /chat    客服会话页（web/page/chat.html）
    - /api/*       导入接口（upload/status/documents/kb/search）与对话接口（chat/stream/history/handoffs）
    - GET /docs    Swagger 接口文档
    - GET /health  组件配置与连通性检查（LLM/BGE/MinerU/Reranker/MCP/Milvus/MongoDB/MinIO）

实现要点：
    - create_app() 组装 FastAPI 应用、CORS、路由与页面；
    - health() 用 _safe_ping 给每个外部依赖 5s 超时，依赖不可达时返回 reachable=false 而不让健康检查挂住；
    - startup 事件确保 DATA_BASED_ROOT_DIR 目录存在。
"""
from __future__ import annotations

import asyncio
from pathlib import Path

import uvicorn
from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from config.app_config import ROOT_DIR, load_app_config
from config.auth_config import load_auth_config
from config.embedding_config import load_embedding_config
from config.lm_config import load_lm_config
from config.mcp_config import load_mcp_config
from config.mineru_config import load_mineru_config
from config.milvus_config import load_milvus_config
from config.minio_config import load_minio_config
from config.neo4j_config import load_neo4j_config
from config.reranker_config import load_reranker_config
from utils.logger import get_logger, setup_logging
from web.api import auth_service, import_service, kg_service, query_service
from web.security import ROLE_ADMIN, require_roles

logger = get_logger("main")
PAGE_DIR = ROOT_DIR / "web" / "page"


async def _safe_ping(coro, timeout: float = 5.0) -> bool:
    try:
        return bool(await asyncio.wait_for(coro, timeout=timeout))
    except Exception:
        return False


def create_app() -> FastAPI:
    setup_logging()
    app = FastAPI(
        title="旅游领域智能客服系统",
        description="MinerU 在线文档导入 + BGE-M3/Milvus 混合检索 RAG + 陪聊 + 人工转接",
        version="1.0.0",
    )
    auth_cfg = load_auth_config()
    origins = list(auth_cfg.cors_origins)
    allow_all_origins = "*" in origins
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"] if allow_all_origins else origins,
        # 浏览器规范不允许 "*" 与 credentials 同时生效，通配时不携带 Cookie
        allow_credentials=not allow_all_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(auth_service.router)
    app.include_router(import_service.router)
    app.include_router(query_service.router)
    app.include_router(query_service.agent_router)
    app.include_router(kg_service.router)

    @app.get("/", include_in_schema=False)
    async def upload_page():
        return FileResponse(PAGE_DIR / "upload.html")

    @app.get("/chat", include_in_schema=False)
    async def chat_page():
        return FileResponse(PAGE_DIR / "chat.html")

    @app.get("/graph", include_in_schema=False)
    async def graph_page():
        return FileResponse(PAGE_DIR / "graph.html")

    @app.get("/healthz", tags=["系统"])
    async def healthz():
        """对外极简健康检查：不暴露任何内部地址与依赖细节。"""
        return {"status": "ok"}

    @app.get("/health", tags=["系统"], dependencies=[Depends(require_roles(ROLE_ADMIN))])
    async def health():
        app_config = load_app_config()
        lm = load_lm_config()
        embedding = load_embedding_config()
        milvus = load_milvus_config()
        minio = load_minio_config()
        mineru = load_mineru_config()
        reranker = load_reranker_config()
        mcp = load_mcp_config()
        neo4j = load_neo4j_config()

        from utils.embedding_utils import get_embedding_client
        from utils.milvus_utils import get_milvus_store
        from utils.minio_utils import get_minio_storage
        from utils.mongo_handoff_utils import get_handoff_store
        from utils.neo4j_utils import get_neo4j_store
        from utils.sse_utils import sse_queue_size
        from utils.task_utils import task_store_size

        milvus_ok, mongo_ok, minio_ok, neo4j_ok = await asyncio.gather(
            _safe_ping(get_milvus_store().ping()),
            _safe_ping(get_handoff_store().ping()),
            _safe_ping(get_minio_storage().ping()),
            _safe_ping(get_neo4j_store().ping()),
        )
        return {
            "status": "ok",
            "components": {
                "llm": {"configured": lm.configured, "model": lm.llm_model, "vl_model": lm.vl_model},
                "embedding": {
                    "model_path_ready": embedding.model_path_ready,
                    "path": embedding.bge_m3_path,
                    "dim": embedding.dim,
                    "client_ready": await _safe_ping(get_embedding_client().ping()),
                },
                "mineru": {"configured": mineru.configured, "base_url": mineru.base_url},
                "reranker": {"configured": reranker.configured, "model": reranker.model},
                "web_search": {"configured": mcp.configured, "enabled": mcp.enabled},
                "milvus": {"uri": milvus.uri, "reachable": milvus_ok, "chunks": milvus.chunks_collection, "entities": milvus.entity_collection},
                "mongodb": {"reachable": mongo_ok},
                "minio": {"endpoint": minio.endpoint, "reachable": minio_ok, "bucket": minio.bucket_name},
                "neo4j": {"uri": neo4j.uri, "reachable": neo4j_ok},
                "data_root": str(app_config.data_root_path),
            },
            # 内存态缓存条数，便于观察是否封顶（一期内存治理）
            "runtime": {
                "tasks": task_store_size(),
                "documents": import_service.document_store_size(),
                "sse_queues": sse_queue_size(),
            },
        }

    @app.on_event("startup")
    async def _startup():
        app_config = load_app_config()
        app_config.data_root_path.mkdir(parents=True, exist_ok=True)
        logger.info("服务启动：导入页 http://localhost:%s/  会话页 /chat  文档 /docs", app_config.port)

    return app


app = create_app()


if __name__ == "__main__":
    cfg = load_app_config()
    uvicorn.run("main:app", host=cfg.host, port=cfg.port, reload=False)

"""检查 .env 配置与依赖服务连通性：python scripts/check_env.py"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config.app_config import load_app_config  # noqa: E402
from config.embedding_config import load_embedding_config  # noqa: E402
from config.lm_config import load_lm_config  # noqa: E402
from config.mcp_config import load_mcp_config  # noqa: E402
from config.mineru_config import load_mineru_config  # noqa: E402
from config.milvus_config import load_milvus_config  # noqa: E402
from config.minio_config import load_minio_config  # noqa: E402
from config.reranker_config import load_reranker_config  # noqa: E402


async def _ping(coro, timeout: float = 3.0) -> bool:
    try:
        return bool(await asyncio.wait_for(coro, timeout=timeout))
    except Exception:
        return False


async def main() -> int:
    from utils.milvus_utils import get_milvus_store
    from utils.minio_utils import get_minio_storage
    from utils.mongo_handoff_utils import get_handoff_store

    app_cfg = load_app_config()
    lm = load_lm_config()
    emb = load_embedding_config()
    milvus_cfg = load_milvus_config()
    minio_cfg = load_minio_config()
    mineru = load_mineru_config()
    reranker = load_reranker_config()
    mcp = load_mcp_config()

    milvus_ok, mongo_ok, minio_ok = await asyncio.gather(
        _ping(get_milvus_store().ping()),
        _ping(get_handoff_store().ping()),
        _ping(get_minio_storage().ping()),
    )

    rows = [
        ("LLM Key 已配置", lm.configured, f"model={lm.llm_model}, vl={lm.vl_model}"),
        ("BGE-M3 模型目录存在", emb.model_path_ready, emb.bge_m3_path),
        ("MinerU Token 已配置", mineru.configured, mineru.base_url),
        ("Reranker 已配置", reranker.configured, reranker.model),
        ("WebSearch MCP 已配置", mcp.configured, mcp.base_url),
        ("Milvus 可连接", milvus_ok, f"{milvus_cfg.uri} chunks={milvus_cfg.chunks_collection} entities={milvus_cfg.entity_collection}"),
        ("MongoDB 可连接", mongo_ok, "history + handoff_tickets"),
        ("MinIO 可连接", minio_ok, f"{minio_cfg.endpoint}/{minio_cfg.bucket_name}"),
    ]
    failed = 0
    for name, ok, detail in rows:
        print(f"[{'OK' if ok else 'FAIL'}] {name}  {detail}")
        if not ok and name in {"Milvus 可连接", "MongoDB 可连接"}:
            failed += 1
    print(f"数据目录：{app_cfg.data_root_path}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))

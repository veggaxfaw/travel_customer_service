"""应用依赖装配中心：一次性构造导入/检索节点所需的全部适配器。

build_dependencies(overrides) 返回字典：
    导入：mineru（MinerU 在线）、vl_client（VL 摘要）、minio（对象存储）、llm（实体识别）、
          embedding（实体/切片向量化）、milvus（写入）、image_enabled、batch_size
    检索：kb_milvus（实体对齐）、embedder、reranker（qwen3-rerank）、mcp（百炼 WebSearch）、
          history_store（Mongo 历史）、handoff_store（Mongo 工单）、top_k/hyde_top_k/
          hyde_enabled/web_search_enabled/web_timeout/rrf_k/top_n
所有客户端都是懒加载（首次真正调用时才连接/加载模型），所以服务可以在依赖暂不可达时照常启动。
测试通过 overrides 或 monkeypatch 该函数注入 Fake 实现，不访问外部服务。
"""
from __future__ import annotations

from config.app_config import load_app_config
from utils.embedding_utils import get_embedding_client
from utils.llm_utils import get_llm_client, get_vl_client
from utils.mcp_utils import get_mcp_client
from utils.milvus_utils import get_milvus_store
from utils.mineru_utils import get_mineru_client
from utils.minio_utils import get_minio_storage
from utils.mongo_handoff_utils import get_handoff_store
from utils.mongo_history_utils import get_history_store
from utils.reranker_http_utils import DashScopeReranker


def build_dependencies(overrides: dict | None = None) -> dict:
    config = load_app_config()
    llm = get_llm_client()
    embedding = get_embedding_client()
    milvus = get_milvus_store()
    deps = {
        # 导入管线
        "config": None,  # 由 run_import 读取 load_import_config()
        "mineru": get_mineru_client(),
        "vl_client": get_vl_client(),
        "minio": get_minio_storage(),
        "llm": llm,
        "embedding": embedding,
        "milvus": milvus,
        "image_enabled": config.image_enabled,
        "batch_size": config.embedding_batch_size,
        # 检索管线
        "kb_milvus": milvus,
        "embedder": embedding,
        "reranker": DashScopeReranker(),
        "mcp": get_mcp_client(),
        "history_store": get_history_store(),
        "handoff_store": get_handoff_store(),
        "top_k": config.retrieve_top_k,
        "hyde_top_k": config.hyde_top_k,
        "hyde_enabled": config.hyde_enabled,
        "web_search_enabled": config.web_search_enabled,
        "web_timeout": config.web_search_timeout,
        "rrf_k": config.rrf_k,
        "top_n": config.rerank_top_n,
    }
    if overrides:
        deps.update(overrides)
    return deps

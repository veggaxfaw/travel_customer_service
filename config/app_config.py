"""应用级配置（全部来自 .env，可覆盖）：路径、上传限制、切分与检索开关。

字段说明：
    host / port / log_level          : 服务监听地址、端口、日志级别
    data_root                        : 原始文件/Markdown 落盘根目录（DATA_BASED_ROOT_DIR，默认 ./data）
    max_upload_bytes                 : 单文件大小上限（默认 50MB）
    chunk_size / chunk_overlap / min_chunk_size : 切分目标长度 / 重叠 / 短块合并阈值
    image_enabled                    : 是否启用 VL 图片摘要 + MinIO 上传
    mineru_timeout / mineru_poll_interval : MinerU 在线转换超时与轮询间隔（秒）
    embedding_batch_size             : 向量化批大小（4GB 显存建议 4）
    retrieve_top_k / hyde_top_k      : 常规混合检索、HyDE 的召回条数
    rrf_k                            : RRF 公式 k 值（默认 60）
    rerank_top_n                     : 重排后最多送入答案生成的候选数
    hyde_enabled / web_search_enabled / web_search_timeout : 两个增强召回通道开关与超时
环境变量在模块导入时通过 dotenv 从项目根目录 .env 加载；load_app_config 使用 lru_cache 缓存单例。
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")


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


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class AppConfig:
    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "INFO"
    data_root: str = "./data"
    max_upload_bytes: int = 50 * 1024 * 1024
    chunk_size: int = 700
    chunk_overlap: int = 100
    min_chunk_size: int = 120
    image_enabled: bool = True
    mineru_timeout: int = 300
    mineru_poll_interval: int = 3
    embedding_batch_size: int = 4
    retrieve_top_k: int = 5
    hyde_top_k: int = 5
    rrf_k: int = 60
    rerank_top_n: int = 5
    hyde_enabled: bool = True
    web_search_enabled: bool = True
    web_search_timeout: int = 10
    # 内存态状态的生命周期上限：防止长期运行时内存无限增长
    task_max_entries: int = 500          # task_utils 最多保留的任务数
    task_ttl_seconds: int = 3600         # 终态任务（completed/failed）保留时长
    document_max_entries: int = 200      # 导入页文档摘要记录最多保留条数
    document_ttl_seconds: int = 86400    # 终态文档摘要保留时长
    sse_queue_ttl_seconds: int = 60      # 未被前端订阅的 SSE 队列保留时长

    @property
    def data_root_path(self) -> Path:
        path = Path(self.data_root)
        if not path.is_absolute():
            path = ROOT_DIR / path
        return path


@lru_cache(maxsize=1)
def load_app_config() -> AppConfig:
    return AppConfig(
        host=os.getenv("APP_HOST", "0.0.0.0"),
        port=_int("APP_PORT", 8000),
        log_level=os.getenv("LOG_LEVEL", "INFO"),
        data_root=os.getenv("DATA_BASED_ROOT_DIR", "./data"),
        max_upload_bytes=_int("MAX_UPLOAD_BYTES", 50 * 1024 * 1024),
        chunk_size=_int("CHUNK_SIZE", 700),
        chunk_overlap=_int("CHUNK_OVERLAP", 100),
        min_chunk_size=_int("MIN_CHUNK_SIZE", 120),
        image_enabled=_bool("IMAGE_PROCESSING_ENABLED", True),
        mineru_timeout=_int("MINERU_TIMEOUT", 300),
        mineru_poll_interval=_int("MINERU_POLL_INTERVAL", 3),
        embedding_batch_size=_int("EMBEDDING_BATCH_SIZE", 4),
        retrieve_top_k=_int("RETRIEVE_TOP_K", 5),
        hyde_top_k=_int("HYDE_TOP_K", 5),
        rrf_k=_int("RRF_K", 60),
        rerank_top_n=_int("RERANK_TOP_N", 5),
        hyde_enabled=_bool("HYDE_ENABLED", True),
        web_search_enabled=_bool("WEB_SEARCH_ENABLED", True),
        web_search_timeout=_int("WEB_SEARCH_TIMEOUT", 10),
        task_max_entries=_int("TASK_MAX_ENTRIES", 500),
        task_ttl_seconds=_int("TASK_TTL_SECONDS", 3600),
        document_max_entries=_int("DOCUMENT_MAX_ENTRIES", 200),
        document_ttl_seconds=_int("DOCUMENT_TTL_SECONDS", 86400),
        sse_queue_ttl_seconds=_int("SSE_QUEUE_TTL_SECONDS", 60),
    )

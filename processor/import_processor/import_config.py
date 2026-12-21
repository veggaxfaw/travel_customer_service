"""导入参数配置，支持通过环境变量覆盖默认值。"""
from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

from config.app_config import ROOT_DIR

load_dotenv(ROOT_DIR / ".env")


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


@dataclass
class ImportConfig:
    max_upload_bytes: int = 50 * 1024 * 1024
    chunk_size: int = 700
    chunk_overlap: int = 100
    min_chunk_size: int = 120
    image_enabled: bool = True
    mineru_timeout: int = 300
    item_name_chunk_k: int = 3
    item_name_chunk_size: int = 2500


def load_import_config() -> ImportConfig:
    return ImportConfig(
        max_upload_bytes=_int("MAX_UPLOAD_BYTES", 50 * 1024 * 1024),
        chunk_size=_int("CHUNK_SIZE", 700),
        chunk_overlap=_int("CHUNK_OVERLAP", 100),
        min_chunk_size=_int("MIN_CHUNK_SIZE", 120),
        image_enabled=os.getenv("IMAGE_PROCESSING_ENABLED", "true").lower() == "true",
        mineru_timeout=_int("MINERU_TIMEOUT", 300),
    )

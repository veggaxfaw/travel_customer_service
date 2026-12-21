"""MinIO 对象存储配置（原文件与文档图片）。"""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

from dotenv import load_dotenv

from config.app_config import ROOT_DIR

load_dotenv(ROOT_DIR / ".env")


@dataclass(frozen=True)
class MinIOConfig:
    endpoint: str
    access_key: str
    secret_key: str
    bucket_name: str
    img_dir: str
    secure: bool = False

    def object_url(self, object_name: str) -> str:
        protocol = "https://" if self.secure else "http://"
        return f"{protocol}{self.endpoint}/{self.bucket_name}/{object_name.lstrip('/')}"


@lru_cache(maxsize=1)
def load_minio_config() -> MinIOConfig:
    return MinIOConfig(
        endpoint=os.getenv("MINIO_ENDPOINT", "192.168.10.150:9000"),
        access_key=os.getenv("MINIO_ACCESS_KEY", ""),
        secret_key=os.getenv("MINIO_SECRET_KEY", ""),
        bucket_name=os.getenv("MINIO_BUCKET_NAME", "knowledge-base"),
        img_dir=os.getenv("MINIO_IMG_DIR", "images"),
        secure=os.getenv("MINIO_SECURE", "false").strip().lower() in {"1", "true", "yes"},
    )

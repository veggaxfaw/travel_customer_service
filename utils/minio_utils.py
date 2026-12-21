"""MinIO 对象存储工具：默认桶公开只读，支持上传字节/文件、按前缀清理。"""
from __future__ import annotations

import asyncio
import io
import json
import mimetypes

from config.minio_config import MinIOConfig, load_minio_config
from utils.logger import get_logger

logger = get_logger("utils.minio")


class MinioStorage:
    def __init__(self, config: MinIOConfig | None = None):
        self.config = config or load_minio_config()
        self._client = None
        self._bucket_ready = False

    def _get_client(self):
        if self._client is None:
            try:
                from minio import Minio
            except ImportError as exc:  # pragma: no cover
                raise RuntimeError("缺少依赖 minio，请执行 pip install -r requirements.txt") from exc
            self._client = Minio(
                endpoint=self.config.endpoint,
                access_key=self.config.access_key,
                secret_key=self.config.secret_key,
                secure=self.config.secure,
            )
        return self._client

    def _ensure_bucket(self):
        client = self._get_client()
        if self._bucket_ready:
            return
        bucket = self.config.bucket_name
        if not client.bucket_exists(bucket):
            client.make_bucket(bucket)
        policy = {
            "Version": "2012-10-17",
            "Statement": [{
                "Effect": "Allow",
                "Principal": {"AWS": ["*"]},
                "Action": ["s3:GetObject"],
                "Resource": [f"arn:aws:s3:::{bucket}/*"],
            }],
        }
        try:
            client.set_bucket_policy(bucket, json.dumps(policy))
        except Exception as exc:
            logger.warning("设置 MinIO 桶公开策略失败（不影响上传）：%s", exc)
        self._bucket_ready = True

    def upload_bytes_sync(self, object_name: str, data: bytes, content_type: str | None = None) -> str:
        self._ensure_bucket()
        client = self._get_client()
        content_type = content_type or mimetypes.guess_type(object_name)[1] or "application/octet-stream"
        client.put_object(
            bucket_name=self.config.bucket_name,
            object_name=object_name.lstrip("/"),
            data=io.BytesIO(data),
            length=len(data),
            content_type=content_type,
        )
        return self.config.object_url(object_name)

    def upload_file_sync(self, object_name: str, file_path: str, content_type: str | None = None) -> str:
        self._ensure_bucket()
        client = self._get_client()
        content_type = content_type or mimetypes.guess_type(file_path)[1] or "application/octet-stream"
        client.fput_object(
            bucket_name=self.config.bucket_name,
            object_name=object_name.lstrip("/"),
            file_path=file_path,
            content_type=content_type,
        )
        return self.config.object_url(object_name)

    def delete_prefix_sync(self, prefix: str) -> int:
        self._ensure_bucket()
        client = self._get_client()
        objects = list(client.list_objects(self.config.bucket_name, prefix=prefix.lstrip("/"), recursive=True))
        names = [obj.object_name for obj in objects]
        if names:
            try:
                errors = list(client.remove_objects(self.config.bucket_name, names))
                return len(names) - len(errors)
            except Exception as exc:
                logger.warning("清理 MinIO 旧对象失败：%s", exc)
                return 0
        return 0

    async def upload(self, object_key: str, data: bytes, content_type: str | None = None) -> str:
        return await asyncio.to_thread(self.upload_bytes_sync, object_key, data, content_type)

    async def upload_file(self, object_name: str, file_path: str, content_type: str | None = None) -> str:
        return await asyncio.to_thread(self.upload_file_sync, object_name, file_path, content_type)

    async def delete_prefix(self, prefix: str) -> int:
        return await asyncio.to_thread(self.delete_prefix_sync, prefix)

    async def ping(self) -> bool:
        def _check() -> bool:
            return bool(self._get_client().bucket_exists(self.config.bucket_name))

        try:
            return await asyncio.to_thread(_check)
        except Exception as exc:
            logger.warning("MinIO 连接失败：%s", exc)
            return False


_minio_storage: MinioStorage | None = None


def get_minio_storage() -> MinioStorage:
    global _minio_storage
    if _minio_storage is None:
        _minio_storage = MinioStorage()
    return _minio_storage

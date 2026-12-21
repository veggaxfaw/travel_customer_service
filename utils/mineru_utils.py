"""MinerU 在线 API 客户端：把 PDF/Word/PPT/Excel/图片统一转换成 Markdown。

接口流程（与上个项目 b_node_pdf_to_md 一致，mineru.net/api/v4）：
    1. POST {base}/file-urls/batch  提交文件名与 model_version=pipeline，得到 file_urls[0] 与 batch_id；
    2. PUT  file_urls[0]            上传原始文件内容；
    3. GET  {base}/extract-results/batch/{batch_id} 每 poll_interval 秒轮询，直到 state=done/failed；
    4. GET  full_zip_url            下载结果 zip；
    5. 在内存中解压：优先取 full.md 作为 Markdown，收集 images/ 下图片字节
       （同时提供完整路径与 basename 两种 key，便于按 Markdown 中的引用查找）。

MineruResult：markdown / images（dict[路径, bytes]）/ batch_id。
所有网络请求同步执行，异步入口 convert() 用 asyncio.to_thread 包装。
"""
from __future__ import annotations

import asyncio
import io
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import PurePosixPath

import requests

from config.mineru_config import MineruConfig, load_mineru_config
from utils.logger import get_logger

logger = get_logger("utils.mineru")

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}


@dataclass
class MineruResult:
    markdown: str
    images: dict[str, bytes] = field(default_factory=dict)
    batch_id: str = ""


class MineruError(RuntimeError):
    pass


class MineruClient:
    def __init__(self, config: MineruConfig | None = None):
        self.config = config or load_mineru_config()

    @property
    def configured(self) -> bool:
        return self.config.configured

    def _headers(self) -> dict:
        return {"Content-Type": "application/json", "Authorization": f"Bearer {self.config.api_token}"}

    def convert_sync(self, content: bytes, file_name: str) -> MineruResult:
        if not self.config.configured:
            raise MineruError("未配置 MINERU_API_TOKEN / MINERU_BASE_URL，无法转换非 Markdown 文档")
        base = self.config.base_url
        # 1. 申请上传链接与 batch_id
        resp = requests.post(
            f"{base}/file-urls/batch",
            headers=self._headers(),
            json={"files": [{"name": file_name}], "model_version": self.config.model_version},
            timeout=30,
        )
        if resp.status_code != 200:
            raise MineruError(f"获取上传链接失败：HTTP {resp.status_code} {resp.text[:200]}")
        payload = resp.json()
        if payload.get("code") != 0:
            raise MineruError(f"获取上传链接失败：{payload}")
        url = payload["data"]["file_urls"][0]
        batch_id = payload["data"]["batch_id"]

        # 2. PUT 上传文件内容
        upload_resp = requests.put(url, data=content, timeout=120)
        if upload_resp.status_code != 200:
            raise MineruError(f"MinerU 文件上传失败：HTTP {upload_resp.status_code}")

        # 3. 轮询结果
        poll_url = f"{base}/extract-results/batch/{batch_id}"
        deadline = time.time() + self.config.timeout
        zip_url = None
        while True:
            if time.time() > deadline:
                raise MineruError(f"MinerU 任务轮询超时（{self.config.timeout}s），batch_id={batch_id}")
            try:
                poll = requests.get(poll_url, headers=self._headers(), timeout=15)
            except requests.RequestException as exc:
                logger.warning("MinerU 轮询网络异常，稍后重试：%s", exc)
                time.sleep(self.config.poll_interval)
                continue
            if poll.status_code != 200:
                raise MineruError(f"MinerU 轮询失败：HTTP {poll.status_code} {poll.text[:200]}")
            result = poll.json()
            if result.get("code") != 0:
                raise MineruError(f"MinerU 轮询业务错误：{result}")
            extract_results = (result.get("data") or {}).get("extract_result") or []
            if not extract_results:
                time.sleep(self.config.poll_interval)
                continue
            item = next((x for x in extract_results if x.get("file_name") == file_name), extract_results[0])
            state = item.get("state")
            if state == "done":
                zip_url = item.get("full_zip_url")
                if not zip_url:
                    raise MineruError("MinerU 返回 done 但没有 full_zip_url")
                break
            if state == "failed":
                raise MineruError(f"MinerU 解析失败：{item.get('err_msg') or item}")
            time.sleep(self.config.poll_interval)

        # 4. 下载结果 zip 并在内存中解析
        zip_resp = requests.get(zip_url, timeout=120)
        if zip_resp.status_code != 200:
            raise MineruError(f"下载 MinerU 结果失败：HTTP {zip_resp.status_code}")
        return self._extract_zip(zip_resp.content, batch_id)

    @staticmethod
    def _extract_zip(zip_bytes: bytes, batch_id: str = "") -> MineruResult:
        try:
            archive = zipfile.ZipFile(io.BytesIO(zip_bytes))
        except zipfile.BadZipFile as exc:
            raise MineruError("MinerU 结果不是合法 zip 文件") from exc
        images: dict[str, bytes] = {}
        md_candidates: list[tuple[int, str, bytes]] = []
        with archive:
            for info in archive.infolist():
                if info.is_dir():
                    continue
                name = PurePosixPath(info.filename.replace("\\", "/"))
                suffix = name.suffix.lower()
                data = archive.read(info)
                if suffix in {".md", ".markdown"}:
                    priority = 0 if name.name.lower() == "full.md" else 1
                    md_candidates.append((priority, str(name), data))
                elif suffix in IMAGE_SUFFIXES:
                    images[str(name)] = data
                    images.setdefault(name.name, data)
        if not md_candidates:
            raise MineruError("MinerU 结果 zip 中没有 Markdown 文件")
        md_candidates.sort(key=lambda item: item[0])
        markdown = md_candidates[0][2].decode("utf-8-sig", errors="replace")
        return MineruResult(markdown=markdown, images=images, batch_id=batch_id)

    async def convert(self, content: bytes, file_name: str) -> MineruResult:
        return await asyncio.to_thread(self.convert_sync, content, file_name)

    async def convert_file(self, content: bytes, file_name: str) -> MineruResult:
        return await self.convert(content, file_name)

    async def ping(self) -> bool:
        return self.config.configured


_mineru_client: MineruClient | None = None


def get_mineru_client() -> MineruClient:
    global _mineru_client
    if _mineru_client is None:
        _mineru_client = MineruClient()
    return _mineru_client

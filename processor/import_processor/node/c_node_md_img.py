"""Markdown 图片处理节点 c_node_md_img（导入管线第 3 步）。

职责（沿用上个项目的图片理解思路）：
    1. 用正则扫描 Markdown 中引用的图片 `![alt](url)`；
    2. 从 MinerU 结果（image_bytes_map）或本地目录读取图片字节；
    3. 取图片前后各 100 字上下文，连同文件名一起交给 VL 模型生成中文摘要；
    4. 把图片上传到 MinIO（路径 images/{file_title}/{原文件名}）；
    5. 将 Markdown 中的图片替换为 `![摘要](MinIO URL)`，让图片描述也能进入文本检索。

降级策略：
    - 未启用图片处理、Markdown 里没有图片 → 直接返回；
    - 未注入 VL/MinIO 客户端 → 跳过并记录 metadata["image_processing_skipped"]；
    - 某张图片读取/摘要/上传失败 → 只记录日志，保留原图链接，不阻塞文本入库。
"""
from __future__ import annotations

import mimetypes
import re
from pathlib import Path
from urllib.parse import unquote

from config.minio_config import load_minio_config
from utils.logger import get_logger

logger = get_logger("import.md_img")

# 匹配 Markdown 图片语法：![alt](url)
IMAGE_RE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")


def extract_markdown_images(markdown: str) -> list[dict]:
    """提取 Markdown 中所有图片的 alt 文本与 URL（测试与调试用）。"""
    return [{"alt": m.group(1), "url": m.group(2)} for m in IMAGE_RE.finditer(markdown)]


def _clean_summary(text: str, fallback: str = "图片") -> str:
    """清洗 VL 模型返回的图片摘要，作为 Markdown 图片 alt 文本使用。

    - 去掉换行/制表符，避免破坏 Markdown 行结构；
    - 把方括号替换成中文括号，避免 alt 文本中的 `]` 提前结束图片语法；
    - 限制最大 120 字。
    """
    summary = re.sub(r"[\r\n\t]+", " ", str(text or "")).strip()
    summary = summary.replace("[", "（").replace("]", "）")
    return summary[:120] or fallback


async def _resolve_image_bytes(state, url: str) -> bytes | None:
    """根据 Markdown 中的图片引用 URL 找到对应图片字节。

    查找顺序：
    1. state.metadata["image_loader"]：应用层可注入的自定义加载器（支持同步/异步）；
    2. state.metadata["image_bytes_map"]：b_node 从 MinerU 结果 zip 解析出的图片映射；
       依次按原路径、去掉 ./ 的路径、basename 匹配（兼容 zip 内目录层级差异）；
    3. 相对 markdown_path 所在目录的本地文件。
    找不到时返回 None，调用方会跳过该图片。
    """
    loader = state.metadata.get("image_loader")
    if loader is not None:
        try:
            result = loader(url)
            if hasattr(result, "__await__"):
                result = await result
            if result:
                return result
        except Exception:
            pass

    # 去掉 URL 参数并做 URL 解码（如 %20 空格）
    ref = unquote(url.split("?")[0])
    image_map: dict[str, bytes] = state.metadata.get("image_bytes_map") or {}
    candidates = [ref, ref.lstrip("./"), ref.replace("\\", "/"), Path(ref).name]
    for key in candidates:
        if key in image_map:
            return image_map[key]

    # 按文件名兜底匹配（MinerU zip 中的图片可能位于 full/images/x.png）
    basename = Path(ref).name
    for key, value in image_map.items():
        if Path(key).name == basename:
            return value

    # 最后尝试本地 Markdown 同目录下的相对路径
    if state.markdown_path:
        local = Path(state.markdown_path).parent / ref
        if local.is_file():
            return local.read_bytes()
    return None


def _build_vl_prompt(file_title: str, pre_text: str, post_text: str) -> str:
    """构造 VL 图片理解 Prompt：带上文档标题与图片上下文，让摘要更贴合原文语义。"""
    return (
        f"这是旅游资料《{file_title}》中的一张图片。\n"
        f"图片上文：{pre_text or '（无）'}\n图片下文：{post_text or '（无）'}\n"
        "请用中文简要描述这张图片的内容（用于 Markdown 图片标题），不超过 40 字，不要换行。"
    )


async def md_image_node(state, vl_client=None, minio=None, enabled=True):
    """节点入口：扫描图片 → 摘要 → 上传 MinIO → 原地替换 Markdown 图片链接。"""
    # 开关关闭或没有 Markdown 内容时直接跳过
    if not enabled or not state.markdown:
        return state

    matches = list(IMAGE_RE.finditer(state.markdown))
    if not matches:
        return state  # 文档里没有图片，无需处理

    # 未配置 VL 或 MinIO 时不做处理，只记录原因（文本仍可正常入库检索）
    if vl_client is None or minio is None:
        state.metadata["image_processing_skipped"] = "VL/MinIO 未配置"
        return state

    minio_config = load_minio_config()
    # 图片在 MinIO 中的目录前缀：{MINIO_IMG_DIR}/{file_title}
    img_dir = (minio_config.img_dir or "images").strip("/")
    prefix = f"{img_dir}/{state.file_title}"

    # 重新导入同一文档时先清理旧图片目录，避免残留上次的孤儿图片
    try:
        await minio.delete_prefix(prefix)
    except Exception as exc:
        logger.warning("清理 MinIO 旧图片目录失败：%s", exc)

    summaries_by_url: dict[str, str] = {}  # 原 URL -> 摘要
    urls_by_url: dict[str, str] = {}       # 原 URL -> MinIO 新 URL
    count = 0                              # 成功处理的图片数量

    for match in matches:
        alt, raw_url = match.group(1).strip(), match.group(2).strip()
        # 跳过已经是外链/data URL 的图片，只处理文档自带资源
        if raw_url.startswith(("http://", "https://", "data:")):
            continue

        # 读取图片字节；读不到则跳过并告警
        data = await _resolve_image_bytes(state, raw_url)
        if not data:
            logger.warning("未能读取图片资源：%s", raw_url)
            continue

        # 取图片前后各 100 字符作为上下文，帮助 VL 模型理解图片在文档中的作用
        pre_text = state.markdown[max(0, match.start() - 100):match.start()].strip()
        post_text = state.markdown[match.end():match.end() + 100].strip()
        prompt = _build_vl_prompt(state.file_title, pre_text, post_text)

        # 调用 VL 模型生成摘要；失败时退回原 alt 文本
        try:
            summary = await vl_client.describe(data, prompt)
        except Exception as exc:
            logger.warning("VL 图片摘要失败（使用原 alt）：%s", exc)
            summary = alt
        summary = _clean_summary(summary, fallback=alt or "图片")

        # 保留原文件名与扩展名，正确设置 Content-Type（保证浏览器可直接展示）
        filename = Path(unquote(raw_url.split("?")[0])).name or f"image_{len(state.image_assets)}.png"
        object_name = f"{prefix}/{filename}"
        content_type = mimetypes.guess_type(filename)[0] or "image/jpeg"
        try:
            url = await minio.upload(object_name, data, content_type)
        except Exception as exc:
            logger.warning("图片上传 MinIO 失败（保留原链接）：%s", exc)
            continue

        summaries_by_url[raw_url] = summary
        urls_by_url[raw_url] = url
        count += 1
        # 记录图片资产，便于任务结果展示与后续扩展
        state.image_assets.append({"url": url, "alt": alt, "summary": summary, "original": raw_url})

    def _replace(match: re.Match) -> str:
        """正则替换回调：把 `![原alt](原url)` 替换为 `![VL摘要](MinIO URL)`。"""
        alt, raw_url = match.group(1).strip(), match.group(2).strip()
        if raw_url in urls_by_url:
            return f"![{summaries_by_url[raw_url]}]({urls_by_url[raw_url]})"
        return match.group(0)  # 未成功处理的图片保持原样

    # 原地替换：摘要进入图片 alt，会随正文一起被切分、向量化，从而支持"按图片内容检索"
    state.markdown = IMAGE_RE.sub(_replace, state.markdown)
    state.metadata["image_processing"] = f"processed {count}/{len(matches)}"

    # 把更新后的 Markdown 覆盖写回磁盘（b_node 落盘的 md 文件）
    if state.markdown_path:
        Path(state.markdown_path).write_text(state.markdown, encoding="utf-8")

    state.status = "images_processed"
    return state

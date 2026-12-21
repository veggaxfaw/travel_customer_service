"""文档转 Markdown 节点（导入管线第 2 步 b_node）。

职责：
    把任意支持的上传文件统一转换成 Markdown 文本，供后续图片处理、切分、向量化使用。
    - .md 文件：直接解码读取（无需外部服务）。
    - .txt 文件：用 "# 文件名" 作为一级标题包一层 Markdown。
    - 其余格式（pdf/docx/doc/pptx/xlsx/图片）：调用 MinerU 在线 API 统一转换。

输入（ImportState）：
    state.file_type    : 文件类型（md / txt / pdf / docx ...）
    state.content      : 原始文件字节
    state.file_name    : 原始文件名（传给 MinerU 用于识别类型）
    state.file_title   : 不含扩展名的标题（用于保存后的 md 文件名）
    state.metadata["task_dir"] : 本任务的工作目录（a_node 已创建）

输出（ImportState）：
    state.markdown         : 转换后的 Markdown 文本
    state.markdown_path    : Markdown 落盘路径（data/YYYYMMDD/task_id/{file_title}.md）
    state.metadata["image_bytes_map"] : MinerU 结果 zip 里的图片 {zip 内路径或文件名: 图片字节}
                                        供 c_node_md_img 做 VL 摘要和 MinIO 上传
    state.status           : 置为 "converted"
"""
from __future__ import annotations

from pathlib import Path


def _decode_text(content: bytes) -> str:
    """按常见中文编码依次尝试解码纯文本文件。

    优先 utf-8-sig（自动去掉 BOM），其次 utf-8，再尝试 Windows 常见的 gb18030；
    全部失败时用 utf-8 + errors="replace" 兜底，保证不会因为个别乱码字节导致导入中断。
    """
    for encoding in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue
    return content.decode("utf-8", errors="replace")


async def doc_to_md_node(state, mineru=None):
    """节点入口：按文件类型分流，最终都产出 state.markdown 并写入磁盘。

    参数 mineru：MinerU 客户端适配器，需要提供 async convert(content, file_name)
    或 convert_file(content, file_name)，返回 MineruResult(markdown, images, batch_id)
    或直接返回 Markdown 字符串（兼容简单实现）。
    """
    file_type = (state.file_type or "").lower()

    # ---------- 分支 1：Markdown 直通 ----------
    if file_type == "md":
        state.markdown = _decode_text(state.content)

    # ---------- 分支 2：TXT 简单包装成 Markdown ----------
    elif file_type == "txt":
        # 加一级标题，保证后续切分节点至少有一个标题层级可用
        state.markdown = f"# {state.file_title}\n\n{_decode_text(state.content)}"

    # ---------- 分支 3：调用 MinerU 在线统一转换 ----------
    else:
        if mineru is None:
            # 没有注入 MinerU 客户端时明确报错，避免静默产出空内容
            raise RuntimeError("非 Markdown 文件需要配置 MinerU 客户端")

        # 兼容两种适配器方法名：推荐 convert，旧命名 convert_file 也支持
        if hasattr(mineru, "convert"):
            result = await mineru.convert(state.content, state.file_name)
        elif hasattr(mineru, "convert_file"):
            result = await mineru.convert_file(state.content, state.file_name)
        else:
            raise RuntimeError("MinerU 客户端缺少 convert/convert_file 方法")

        # 适配器返回字符串（只有正文）或 MineruResult（正文 + 图片 + batch_id）
        if isinstance(result, str):
            state.markdown = result
        else:
            state.markdown = getattr(result, "markdown", "") or ""
            # MinerU 结果 zip 里的图片先保存在内存映射中，由 c_node 按 Markdown 中的引用路径查找
            images = getattr(result, "images", None) or {}
            state.metadata["image_bytes_map"] = dict(images)
            state.metadata["mineru_batch_id"] = getattr(result, "batch_id", "")

    # 所有格式统一校验：转换结果为空视为失败，提前抛出便于任务状态标记 failed
    if not state.markdown or not state.markdown.strip():
        raise ValueError("转换结果为空")

    # 把 Markdown 写入任务工作目录，便于排查问题（data/YYYYMMDD/{task_id}/{file_title}.md）
    task_dir = Path(state.metadata.get("task_dir") or ".")
    task_dir.mkdir(parents=True, exist_ok=True)
    md_path = task_dir / f"{state.file_title}.md"
    md_path.write_text(state.markdown, encoding="utf-8")
    state.markdown_path = str(md_path.resolve())

    # 状态推进：converted，便于导入页展示节点进度
    state.status = "converted"
    return state

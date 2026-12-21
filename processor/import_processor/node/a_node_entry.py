"""入口节点 a_node_entry（导入管线第 1 步）。

职责：
    1. 校验上传文件（文件名、大小、格式白名单）；
    2. 判断文件类型与处理路由（md/txt 直通；pdf/docx/doc/pptx/xlsx/图片走 MinerU）；
    3. 计算文件 SHA-256（记录在 metadata，便于去重/追踪）；
    4. 在本地数据目录保存原始文件：DATA_BASED_ROOT_DIR/YYYYMMDD/{task_id}/{file_name}。

输入（ImportState）：
    state.task_id / file_name / content（由 API 从上传文件构造）
输出（ImportState）：
    state.file_type / file_title / source_path / status="processing"
    state.metadata["route"] / ["file_hash"] / ["task_dir"]
"""
from __future__ import annotations

import hashlib
from datetime import datetime
from pathlib import Path

from config.app_config import load_app_config

# 支持的文件后缀（小写）。md/txt 直通，其余由 MinerU 在线转换
SUPPORTED = {
    ".md", ".markdown", ".txt", ".docx", ".doc", ".pdf",
    ".pptx", ".xlsx", ".png", ".jpg", ".jpeg", ".webp",
}


def validate_upload(file_name: str, content: bytes, config) -> bool:
    """上传文件校验：任何不合法情况直接抛 ValueError，由管线统一标记任务失败。"""
    if not file_name or not str(file_name).strip():
        raise ValueError("文件名不能为空")
    # 防止客户端传入带路径的文件名（如 ../a.md、C:\fakepath\a.md）
    if Path(str(file_name)).name != str(file_name):
        raise ValueError("文件名不能包含路径")
    if len(str(file_name)) > 200:
        raise ValueError("文件名过长")
    if not content:
        raise ValueError("上传文件为空")
    if len(content) > config.max_upload_bytes:
        raise ValueError(f"上传文件超过大小限制（{config.max_upload_bytes} 字节）")
    if Path(file_name).suffix.lower() not in SUPPORTED:
        raise ValueError(f"不支持的文件格式：{Path(file_name).suffix or '(无扩展名)'}")
    return True


def detect_file_type(file_name: str, content: bytes) -> str:
    """根据扩展名识别文件类型；.markdown 统一归一化成 md。"""
    ext = Path(file_name).suffix.lower().lstrip(".")
    if ext == "markdown":
        return "md"
    return ext


def _decode_text(content: bytes) -> str:
    """文本解码工具（保留供后续扩展使用：utf-8-sig → utf-8 → gb18030）。"""
    for encoding in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue
    return content.decode("utf-8", errors="replace")


async def entry_node(state, config=None):
    """入口节点：校验 → 打标 → 落盘原文件 → 设置状态。"""
    from processor.import_processor.import_config import load_import_config

    # 允许外部注入配置（测试时可自定义上传大小限制）
    config = config or load_import_config()

    # 1. 校验上传内容
    validate_upload(state.file_name, state.content, config)

    # 2. 识别类型与标题（file_title 用于后续 md 文件名、Milvus 的 file_title 字段、幂等删除键）
    state.file_type = detect_file_type(state.file_name, state.content)
    state.file_title = Path(state.file_name).stem

    # 3. 记录哈希与路由：md/txt 不需要 MinerU，其余走 MinerU
    state.metadata["file_hash"] = hashlib.sha256(state.content).hexdigest()
    state.metadata["route"] = "markdown_direct" if state.file_type in {"md", "txt"} else "mineru"

    # 4. 在 DATA_BASED_ROOT_DIR 下按日期 + task_id 建独立目录，保存原始文件
    #    目录结构：data/YYYYMMDD/{task_id}/{file_name}
    app_config = load_app_config()
    day_dir = app_config.data_root_path / datetime.now().strftime("%Y%m%d")
    task_dir = day_dir / state.task_id
    task_dir.mkdir(parents=True, exist_ok=True)
    source_path = task_dir / state.file_name
    source_path.write_bytes(state.content)

    # 5. 把路径写回状态，供后续节点（b/c/d 落盘 md、排查问题）使用
    state.source_path = str(source_path.resolve())
    state.metadata["task_dir"] = str(task_dir.resolve())
    state.status = "processing"
    return state

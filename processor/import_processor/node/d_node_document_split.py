"""文档切分节点 d_node_document_split（导入管线第 4 步）。

沿用上个项目的三级切分思路：
    1. 按 Markdown 标题（# ~ ######）初切成"章节"，忽略围栏代码块里的 #；
    2. 超长章节用 RecursiveCharacterTextSplitter 递归切分（优先段落/换行/中文句末标点），
       每个子块都保留章节标题行作为上下文前缀；
    3. 同标题下过短的相邻块合并，且合并后不超过最大长度。

每个 chunk 附带元数据，供 Milvus 过滤、实体对齐、引用展示：
    chunk_index / title / parent_title / heading_path / part /
    file_title / source / city / category / entity_name（占位，由 e_node 回填）

注意：本节点是 async def —— 编排器 main_graph 中统一 `await node(state)`。
"""
from __future__ import annotations

import re

TITLE_RE = re.compile(r"^(#{1,6})\s+(.+)")
# 递归切分的分隔符优先级：从粗到细（段落 → 换行 → 中文句末 → 英文句末 → 空格）
SEPARATORS = ["\n\n", "\n", "。", "！", "？", "；", ".", "!", "?", ";", " "]


def split_by_headings(markdown: str) -> list[dict]:
    """按 Markdown 标题层级初切，返回 [{heading_path, title, content}]。

    - heading_path：从一级标题到当前标题的路径，用 " / " 拼接（如 "西湖指南 / 预约规则"）；
    - 用 in_code_block 标记围栏代码块（``` 或 ~~~），代码块中的 "# xxx" 不会被当作标题；
    - 每个章节 content 包含标题行本身（子块也会带标题前缀，便于独立检索）。
    """
    markdown = markdown.replace("\r\n", "\n").replace("\r", "\n")
    sections: list[dict] = []
    path: list[str] = []        # 当前标题层级栈
    current_title = ""         # 当前标题文本
    buf: list[str] = []         # 当前章节缓冲行
    in_code_block = False       # 是否在围栏代码块内

    def _flush():
        """把当前缓冲区内容整理成一个章节并追加到 sections。"""
        if buf:
            content = "\n".join(buf).strip()
            if content:
                sections.append({
                    "heading_path": " / ".join(path),
                    "title": current_title,
                    "content": content,
                })

    for line in markdown.split("\n"):
        stripped = line.strip()
        # 围栏代码块开关（``` 或 ~~~），整行保留
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_code_block = not in_code_block
            buf.append(line)
            continue

        # 非代码块内匹配标题行
        match = TITLE_RE.match(line) if not in_code_block else None
        if match:
            _flush()  # 先把上一章节收尾
            level = len(match.group(1))
            title = match.group(2).strip()
            # 根据标题级别维护路径栈：遇到 2 级标题就替换掉上一条 2 级及更深层级
            path = path[: max(0, level - 1)] + [title]
            current_title = title
            buf = [line]  # 新章节从标题行开始收集
        else:
            buf.append(line)
    _flush()  # 收尾最后一个章节
    return sections


def _recursive_split(text: str, chunk_size: int, overlap: int) -> list[str]:
    """把长正文按语义分隔符递归切成不超过 chunk_size 的片段。

    优先使用 langchain_text_splitters.RecursiveCharacterTextSplitter；
    若环境未安装/导入失败，则退化为固定窗口 + overlap 的字符切分。
    """
    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=max(50, chunk_size),
            # overlap 不超过 chunk_size 的一半，防止重复内容占比过高
            chunk_overlap=max(0, min(overlap, chunk_size // 2)),
            separators=SEPARATORS,
        )
        return [c.strip() for c in splitter.split_text(text) if c.strip()]
    except Exception:
        # 兜底：字符窗口切分
        parts, start = [], 0
        step = max(1, chunk_size - overlap)
        while start < len(text):
            parts.append(text[start:start + chunk_size].strip())
            if start + chunk_size >= len(text):
                break
            start += step
        return [p for p in parts if p]


def split_long_section(section: dict, max_length: int = 700, overlap: int = 100) -> list[dict]:
    """对单个章节做"长切"：长度未超限直接返回；超限则递归切分并给每个子块加标题前缀。"""
    heading_path = section.get("heading_path", "")
    title = section.get("title", "")
    content = section.get("content", "")

    # 短章节无需切分
    if len(content) <= max_length:
        return [{**section, "part": 1}]

    # 取出章节第一行的标题（如果有），后续每个子块都拼上它，避免子块脱离上下文
    heading_line = content.split("\n", 1)[0].strip() if content.lstrip().startswith("#") else ""
    body = content[len(heading_line):].strip() if heading_line else content
    prefix = f"{heading_line}\n\n" if heading_line else ""
    # 预留标题前缀的长度，正文可用长度至少 100
    available = max(100, max_length - len(prefix))
    pieces = _recursive_split(body, available, overlap)

    if len(pieces) <= 1:
        return [{**section, "part": 1}]

    return [
        {
            "heading_path": heading_path,
            "title": title,
            "content": (prefix + piece).strip(),  # 子块 = 标题前缀 + 正文片段
            "part": idx,                           # 子块序号（从 1 开始），用于溯源
        }
        for idx, piece in enumerate(pieces, start=1)
    ]


def merge_short_chunks(chunks: list[dict], min_length: int = 120, max_length: int = 700) -> list[dict]:
    """短块合并：仅合并同一标题路径下的相邻块，且合并后不能超过最大长度。"""
    merged: list[dict] = []
    for chunk in chunks:
        if (
            merged
            and merged[-1].get("heading_path") == chunk.get("heading_path")
            and len(merged[-1].get("content", "")) < min_length
            and len(merged[-1].get("content", "")) + len(chunk.get("content", "")) + 1 <= max_length
        ):
            # 用换行拼接内容，并保留后一个块的子块序号
            merged[-1]["content"] = merged[-1]["content"] + "\n" + chunk["content"]
            merged[-1]["part"] = chunk.get("part", merged[-1].get("part", 1))
        else:
            merged.append(dict(chunk))
    return merged


def build_chunk_metadata(chunk: dict, document: dict, index: int = 0) -> dict:
    """为切分块补全统一元数据字段，作为后续 Milvus 存储与检索过滤的依据。"""
    heading_path = chunk.get("heading_path", "")
    return {
        **chunk,
        "chunk_index": index,                                   # 在文档内的全局序号
        "title": chunk.get("title") or document.get("file_title", ""),
        "parent_title": heading_path or document.get("file_title", ""),
        "file_title": document.get("file_title", ""),           # 文档标题（Milvus 幂等键）
        "source": document.get("file_name", ""),                # 源文件名
        "city": document.get("city", "") or "",
        "category": document.get("category", "") or "",
        "entity_name": "",                                      # 由 e_node_entity_recognition 回填
    }


async def document_split_node(state, config=None):
    """节点入口：初切 → 长切 → 短合 → 补元数据 → 写回 state.chunks。"""
    from processor.import_processor.import_config import load_import_config

    config = config or load_import_config()
    if not state.markdown or not state.markdown.strip():
        raise ValueError("Markdown 内容为空，无法切分")

    # 1. 按标题初切；整篇没有任何标题时，把全文当成一个章节（标题用文件名）
    sections = split_by_headings(state.markdown)
    if not sections:
        sections = [{"heading_path": "", "title": state.file_title, "content": state.markdown.strip()}]

    # 2. 逐章节长切（子块保留标题前缀）
    raw: list[dict] = []
    for section in sections:
        raw.extend(split_long_section(section, config.chunk_size, config.chunk_overlap))
    if not raw:
        raw = [{"heading_path": "", "title": state.file_title, "content": state.markdown.strip()}]

    # 3. 同标题下过短的相邻块合并
    raw = merge_short_chunks(raw, config.min_chunk_size, config.chunk_size)

    # 4. 附加文档级元数据（城市/分类可由上游 metadata 传入，实体节点还会再校正）
    document = {
        "file_title": state.file_title,
        "file_name": state.file_name,
        "city": state.metadata.get("city", ""),
        "category": state.metadata.get("category", ""),
    }
    state.chunks = [build_chunk_metadata(chunk, document, i) for i, chunk in enumerate(raw)]
    state.status = "split"
    return state

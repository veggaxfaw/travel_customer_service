"""从项目旅游文档中抽取实体与关系，合并生成知识图谱。

流程：
    1. 发现知识库 Markdown 文档（seeds/、eval/eval_doc/、data/ 去重）；
    2. 按 Markdown 二级标题切分章节，超长章节再按段落切块；
    3. 调用百炼 LLM（JSON 模式）抽取 nodes / edges；
    4. 归一化实体类型、关系类型与属性，按名称合并去重；
    5. 输出可直接写入 Neo4j 的 nodes / edges 列表。
"""
from __future__ import annotations

import asyncio
import re
from pathlib import Path
from typing import Any, Iterable

from processor.kg_processor.schema import (
    EXTRACTION_SYSTEM_PROMPT,
    EXTRACTION_USER_TEMPLATE,
    NODE_TYPES,
    REL_TYPES,
)
from utils.json_format_utils import extract_json
from utils.logger import get_logger

logger = get_logger("kg.builder")

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
REL_TYPE_SET = set(REL_TYPES)


def _norm_key(name: str) -> str:
    return re.sub(r"\s+", "", str(name or "")).strip().lower()


def discover_documents(extra_paths: Iterable[str | Path] | None = None) -> list[Path]:
    """发现用于建图的 Markdown 文档，按文件名去重（seeds > eval > data）。"""
    candidates: list[Path] = []
    for pattern in ("seeds/*.md", "eval/eval_doc/*.md", "data/**/*.md"):
        matches = sorted(ROOT_DIR.glob(pattern))
        candidates.extend(matches)
    if extra_paths:
        candidates.extend(Path(p) for p in extra_paths)

    seen_stems: set[str] = set()
    seen_hashes: set[int] = set()
    docs: list[Path] = []
    for path in candidates:
        if not path.is_file() or path.suffix.lower() != ".md":
            continue
        stem = path.stem.lower()
        if stem in seen_stems:
            continue
        try:
            content = path.read_text(encoding="utf-8-sig")
        except Exception as exc:
            logger.warning("读取文档失败 %s: %s", path, exc)
            continue
        h = hash(content)
        if h in seen_hashes:
            continue
        seen_stems.add(stem)
        seen_hashes.add(h)
        docs.append(path)
    return docs


def document_title(path: Path) -> str:
    try:
        text = path.read_text(encoding="utf-8-sig")
    except Exception:
        return path.stem
    for line in text.splitlines():
        m = re.match(r"^#\s+(.+?)\s*$", line)
        if m:
            return m.group(1).strip()
    return path.stem


def split_document(path: Path, max_chars: int = 3000) -> list[tuple[str, str]]:
    """按 Markdown 标题切分文档为若干 (章节标题, 文本) 片段。"""
    text = path.read_text(encoding="utf-8-sig").replace("\r\n", "\n")
    title = document_title(path)

    # 以任意标题行切分，保留标题作为 section
    sections: list[tuple[str, str]] = []
    current_title = title
    buf: list[str] = []
    for line in text.splitlines():
        if re.match(r"^#{1,6}\s+", line):
            if buf and "".join(buf).strip():
                sections.append((current_title, "\n".join(buf).strip()))
            current_title = re.sub(r"^#{1,6}\s+", "", line).strip()
            buf = [line]
        else:
            buf.append(line)
    if buf and "".join(buf).strip():
        sections.append((current_title, "\n".join(buf).strip()))

    chunks: list[tuple[str, str]] = []
    for sec_title, body in sections:
        if len(body) <= max_chars:
            chunks.append((sec_title, body))
            continue
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
        buf_text: list[str] = []
        used = 0
        for para in paragraphs:
            if buf_text and used + len(para) > max_chars:
                chunks.append((sec_title, "\n\n".join(buf_text)))
                buf_text, used = [], 0
            buf_text.append(para)
            used += len(para) + 2
        if buf_text:
            chunks.append((sec_title, "\n\n".join(buf_text)))
    return chunks


def normalize_extraction(data: Any, doc_title: str) -> dict[str, list[dict]]:
    """校验并归一化单次 LLM 抽取结果。"""
    if not isinstance(data, dict):
        return {"nodes": [], "edges": []}

    nodes: dict[str, dict] = {}
    for raw in data.get("nodes") or []:
        if not isinstance(raw, dict):
            continue
        name = str(raw.get("name") or "").strip()[:200]
        if not name:
            continue
        key = _norm_key(name)
        ntype = str(raw.get("type") or "other").strip().lower()
        if ntype not in NODE_TYPES:
            ntype = "other"
        description = str(raw.get("description") or "").strip()[:1000]
        aliases = [str(a).strip() for a in (raw.get("aliases") or []) if str(a).strip()][:10] if isinstance(raw.get("aliases"), list) else []
        attrs = raw.get("attributes") if isinstance(raw.get("attributes"), dict) else {}
        attrs = {str(k).strip()[:64]: str(v).strip()[:300] for k, v in attrs.items() if str(v).strip()}
        existing = nodes.get(key)
        if existing is None:
            nodes[key] = {
                "name": name, "type": ntype, "description": description,
                "aliases": aliases, "attributes": attrs, "sources": [doc_title],
            }
        else:
            if existing["type"] == "other" and ntype != "other":
                existing["type"] = ntype
            if len(description) > len(existing["description"]):
                existing["description"] = description
            existing["aliases"] = list(dict.fromkeys([*existing["aliases"], *aliases]))[:10]
            existing["attributes"].update(attrs)
            if doc_title not in existing["sources"]:
                existing["sources"].append(doc_title)

    name_to_key = {node["name"]: key for key, node in nodes.items()}
    name_to_key.update({_norm_key(node["name"]): key for key, node in nodes.items()})

    edges: dict[tuple[str, str, str], dict] = {}
    for raw in data.get("edges") or []:
        if not isinstance(raw, dict):
            continue
        source_name = str(raw.get("source") or "").strip()
        target_name = str(raw.get("target") or "").strip()
        if not source_name or not target_name:
            continue
        skey = name_to_key.get(source_name) or name_to_key.get(_norm_key(source_name))
        tkey = name_to_key.get(target_name) or name_to_key.get(_norm_key(target_name))
        # 端点不在节点列表时补一个 other 占位节点，避免丢失关系
        if skey is None:
            skey = _norm_key(source_name)
            nodes[skey] = {
                "name": source_name, "type": "other", "description": "",
                "aliases": [], "attributes": {}, "sources": [doc_title],
            }
            name_to_key[source_name] = skey
        if tkey is None:
            tkey = _norm_key(target_name)
            nodes[tkey] = {
                "name": target_name, "type": "other", "description": "",
                "aliases": [], "attributes": {}, "sources": [doc_title],
            }
            name_to_key[target_name] = tkey
        if skey == tkey:
            continue
        rtype = str(raw.get("type") or "RELATED_TO").strip().upper()
        if rtype not in REL_TYPE_SET:
            rtype = "RELATED_TO"
        description = str(raw.get("description") or "").strip()[:500]
        ekey = (skey, rtype, tkey)
        existing = edges.get(ekey)
        if existing is None:
            edges[ekey] = {
                "source": skey, "target": tkey, "type": rtype,
                "description": description, "sources": [doc_title],
            }
        else:
            if len(description) > len(existing["description"]):
                existing["description"] = description
            if doc_title not in existing["sources"]:
                existing["sources"].append(doc_title)

    return {"nodes": list(nodes.values()), "edges": list(edges.values())}


class GraphMerger:
    """跨文档/分块合并节点与关系。"""

    def __init__(self):
        self.nodes: dict[str, dict] = {}
        self.edges: dict[tuple[str, str, str], dict] = {}

    def add(self, doc_title: str, extraction: dict[str, list[dict]]) -> None:
        for node in extraction.get("nodes") or []:
            key = _norm_key(node.get("name", ""))
            if not key:
                continue
            existing = self.nodes.get(key)
            if existing is None:
                self.nodes[key] = {
                    "key": key,
                    "name": node.get("name", ""),
                    "type": node.get("type", "other"),
                    "description": node.get("description", ""),
                    "aliases": list(node.get("aliases") or []),
                    "attributes": dict(node.get("attributes") or {}),
                    "sources": list(node.get("sources") or [doc_title]),
                }
            else:
                if existing["type"] == "other" and node.get("type") not in (None, "", "other"):
                    existing["type"] = node["type"]
                if len(node.get("description", "")) > len(existing["description"]):
                    existing["description"] = node.get("description", "")
                existing["aliases"] = list(dict.fromkeys([*existing["aliases"], *(node.get("aliases") or [])]))[:10]
                existing["attributes"].update(node.get("attributes") or {})
                for src in node.get("sources") or [doc_title]:
                    if src not in existing["sources"]:
                        existing["sources"].append(src)
        for edge in extraction.get("edges") or []:
            skey = _norm_key(edge.get("source", ""))
            tkey = _norm_key(edge.get("target", ""))
            rtype = str(edge.get("type") or "RELATED_TO").upper()
            if not skey or not tkey or skey == tkey:
                continue
            if skey not in self.nodes:
                self.nodes[skey] = {
                    "key": skey, "name": edge.get("source", ""), "type": "other", "description": "",
                    "aliases": [], "attributes": {}, "sources": [doc_title],
                }
            if tkey not in self.nodes:
                self.nodes[tkey] = {
                    "key": tkey, "name": edge.get("target", ""), "type": "other", "description": "",
                    "aliases": [], "attributes": {}, "sources": [doc_title],
                }
            ekey = (skey, rtype, tkey)
            existing = self.edges.get(ekey)
            if existing is None:
                self.edges[ekey] = {
                    "source_key": skey, "target_key": tkey, "type": rtype,
                    "description": edge.get("description", ""),
                    "sources": list(edge.get("sources") or [doc_title]),
                }
            else:
                if len(edge.get("description", "")) > len(existing["description"]):
                    existing["description"] = edge.get("description", "")
                for src in edge.get("sources") or [doc_title]:
                    if src not in existing["sources"]:
                        existing["sources"].append(src)

    def to_graph(self) -> tuple[list[dict], list[dict]]:
        nodes: list[dict] = []
        key_to_id: dict[str, str] = {}
        for key, node in self.nodes.items():
            ntype = node.get("type") or "other"
            if ntype not in NODE_TYPES:
                ntype = "other"
            node_id = f"{ntype}:{node['name']}"
            key_to_id[key] = node_id
            nodes.append({
                "id": node_id,
                "name": node["name"],
                "type": ntype,
                "description": node.get("description", ""),
                "aliases": node.get("aliases", []),
                "attributes": node.get("attributes", {}),
                "sources": node.get("sources", []),
            })

        edges: list[dict] = []
        for edge in self.edges.values():
            source_id = key_to_id.get(edge["source_key"])
            target_id = key_to_id.get(edge["target_key"])
            if not source_id or not target_id or source_id == target_id:
                continue
            edges.append({
                "source": source_id,
                "target": target_id,
                "type": edge["type"],
                "description": edge.get("description", ""),
                "sources": edge.get("sources", []),
            })
        nodes.sort(key=lambda n: (n["type"], n["name"]))
        edges.sort(key=lambda e: (e["type"], e["source"], e["target"]))
        return nodes, edges


async def extract_with_llm(llm, doc_title: str, section: str, content: str) -> dict[str, list[dict]]:
    messages = [
        {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
        {"role": "user", "content": EXTRACTION_USER_TEMPLATE.format(
            doc_title=doc_title, section=section, content=content,
        )},
    ]
    raw = await llm.chat(messages, json_mode=True)
    data = extract_json(raw, default=None)
    if not isinstance(data, dict):
        logger.warning("LLM 图谱抽取返回非 JSON（%s / %s），已跳过", doc_title, section)
        return {"nodes": [], "edges": []}
    return normalize_extraction(data, doc_title)


async def build_graph_from_documents(
    paths: list[Path], llm=None, max_chars: int = 3000, concurrency: int = 6,
) -> tuple[list[dict], list[dict]]:
    """从文档列表并行抽取并合并构建图谱 (nodes, edges)。"""
    if llm is None:
        from utils.llm_utils import get_llm_client

        llm = get_llm_client()

    jobs: list[tuple[int, Path, str, int, str, str]] = []
    for path in paths:
        title = document_title(path)
        chunks = split_document(path, max_chars=max_chars)
        print(f"[KG] {path.name}: {len(chunks)} 个片段")
        for idx, (section, content) in enumerate(chunks, start=1):
            jobs.append((len(jobs), path, title, idx, section, content))

    semaphore = asyncio.Semaphore(max(1, int(concurrency or 1)))

    async def _run(job):
        order, path, title, idx, section, content = job
        async with semaphore:
            try:
                extraction = await extract_with_llm(llm, title, section, content)
            except Exception as exc:
                logger.warning("图谱抽取失败 %s#%d：%s", path.name, idx, exc)
                print(f"  - 片段抽取失败 {path.name}#{idx}：{type(exc).__name__}: {str(exc)[:120]}")
                return order, path, title, idx, section, None
        print(f"  - {path.name} #{idx} [{section}] nodes={len(extraction['nodes'])} edges={len(extraction['edges'])}")
        return order, path, title, idx, section, extraction

    results = await asyncio.gather(*[_run(job) for job in jobs])
    merger = GraphMerger()
    for _, _, title, _, _, extraction in sorted(results, key=lambda r: r[0]):
        if extraction:
            merger.add(title, extraction)
    return merger.to_graph()

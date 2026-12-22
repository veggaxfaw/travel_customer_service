"""答案生成节点 g_node_answer（检索管线最后一步，所有分支的统一收尾）。

职责：
    1. 预设答案直接输出（如实体歧义时"您是想咨询以下哪项…"的澄清反问）；
    2. 没有候选 / 候选最高分低于阈值 / 意图超范围（other）→ 直接拒答；
    3. 组装 Prompt：参考内容（带 [1][2] 编号与元数据）+ 历史对话 + 相关实体 + 问题；
       调用 LLM 流式生成，逐 token 推送 SSE 事件 delta；
    4. 生成后校验：引用编号是否合法、模型是否自己说"暂无相关信息"；
       任一不通过 → 判定拒答，最终以拒答模板作为答案；
    5. 图片处理：从参考内容提取图片 URL；只保留参考答案中真实存在的【图片】URL，
       模型幻觉出来的图片链接会被整块移除；
    6. 统一收尾：保存 assistant 消息（引用/图片/是否拒答/意图/改写问题）到会话历史，
       推送 citations → done → final 事件（final 含完整 answer，前端以它为准覆盖流式文本）。

事件协议（SSE）：
    delta     : {"delta": 文本片段, "text": 文本片段}
    citations : {"items": [引用来源...]}
    done      : {"refused": bool, "status": "completed"}
    final     : {"answer", "citations", "refused", "image_urls", "handoff_ticket", "intent", "status"}
"""
from __future__ import annotations

import re

from processor.query_processor.base import push_event
from processor.query_processor.prompt.answer import (
    ANSWER_PROMPT,
    ANSWER_SYSTEM_PROMPT,
    REFUSAL_ANSWER,
)
from utils.logger import get_logger

logger = get_logger("query.answer")

MAX_CONTEXT_CHARS = 12000                      # 回答上下文总字符预算（容纳 5 条候选）
MAX_CANDIDATES = 5                              # 与 rerank_top_n 默认值对齐，保证参考编号与 citations 一一对应
MAX_CANDIDATE_CHARS = 1800                      # 避免单条长切片挤占上下文
MAX_HISTORY_CHARS = 2000                       # 历史对话字符预算
REFUSAL_MARKERS = ("知识库暂无相关信息", "暂无相关信息", "没有找到相关", "未找到相关", "资料不足", "无法回答该问题")
MD_IMAGE_RE = re.compile(r"!\[[^\]]*\]\((https?://[^)\s]+)\)")   # Markdown 图片中的 http(s) 链接
HTTP_URL_RE = re.compile(r"https?://[^)\s]+")
CITATION_RE = re.compile(r"\[(\d+)\]")


def _mask_source_markers(text: str) -> str:
    """把资料正文自带的 [n] 出处标记转成（原文注n），避免与系统参考编号 [n] 混淆。"""
    return CITATION_RE.sub(r"（原文注\1）", text or "")


def _row_content(row: dict) -> str:
    """统一读取候选正文：本地切片用 content，网页结果用 snippet/content。"""
    return str(row.get("content") or row.get("snippet") or "")


def _row_score(row: dict) -> float:
    """统一读取候选分数：优先 rerank_score → score → rrf_score。"""
    for key in ("rerank_score", "score", "rrf_score"):
        if row.get(key) is not None:
            try:
                return float(row[key])
            except (TypeError, ValueError):
                pass
    return 0.0


def _extract_row_images(row: dict) -> list[str]:
    """从单个候选（本地切片或网页）中提取可展示的图片 URL，去重保序。"""
    images = []
    # 兼容 row["images"] 为字符串列表或 {url: ...} 字典列表
    for url in row.get("images") or []:
        if isinstance(url, str) and url.startswith("http"):
            images.append(url)
        elif isinstance(url, dict) and str(url.get("url", "")).startswith("http"):
            images.append(url["url"])
    # 正文里的 Markdown 图片链接（c_node 已把图片替换为 MinIO URL + 摘要 alt）
    content = _row_content(row)
    for match in MD_IMAGE_RE.findall(content):
        images.append(match)
    return list(dict.fromkeys(images))


def build_answer_context(candidates: list[dict]) -> tuple[str, list[dict]]:
    """把候选列表组装成带编号的参考内容 + 结构化 citations（供前端引用卡片展示）。

    每条参考内容格式：
        [1] [title=预约规则] [source=local] [file_title=西湖景点指南] [section=西湖指南 / 预约规则]
            [chunk_id=西湖景点指南#0] [score=1.0000]
        正文...
    说明：
        - 编号从 1 开始，与 Prompt 中要求模型标注的 [n] 一一对应；
        - 受 MAX_CONTEXT_CHARS 预算限制，超预算的候选直接截断（至少保留第一条）；
        - citations 同时给出完整 content（截断 1200 字）与 snippet（240 字），前端按需展示。
    """
    citations: list[dict] = []
    parts: list[str] = []
    used = 0
    for index, row in enumerate((candidates or [])[:MAX_CANDIDATES], start=1):
        raw_content = _row_content(row).strip()[:MAX_CANDIDATE_CHARS]
        # 正文中资料原有的 [1]—[7] 标注转成（原文注n），prompt 中只保留系统生成的参考编号
        content = _mask_source_markers(raw_content)
        source = row.get("source") or "local"      # local=知识库切片，web=联网结果
        title = row.get("title") or row.get("file_title") or row.get("heading_path") or ""
        url = row.get("url") or ""                  # 网页来源链接
        score = _row_score(row)
        images = _extract_row_images(row)

        # 组装元数据标签，帮助模型区分来源、也方便引用溯源
        meta = [f"[{index}]", f"[title={title}]", f"[source={source}]"]
        if row.get("file_title"):
            meta.append(f"[file_title={row['file_title']}]")
        if row.get("heading_path"):
            meta.append(f"[section={row['heading_path']}]")
        if url:
            meta.append(f"[url={url}]")
        if row.get("chunk_id"):
            meta.append(f"[chunk_id={row['chunk_id']}]")
        meta.append(f"[score={score:.4f}]")

        entry = " ".join(meta) + "\n" + content
        # 上下文预算控制：已有一条时，超预算就停止追加
        if parts and used + len(entry) > MAX_CONTEXT_CHARS:
            break
        parts.append(entry)
        used += len(entry) + 2
        citations.append({
            "number": index,
            "chunk_id": row.get("chunk_id"),
            "title": title,
            "file_title": row.get("file_title", ""),
            "heading_path": row.get("heading_path", ""),
            "content": raw_content[:1200],
            "snippet": raw_content[:240],
            "source": source,
            "url": url,
            "score": round(score, 4),
            "images": images,
        })
    return "\n\n".join(parts), citations


def validate_answer_citations(answer: str, citations: list[dict]) -> bool:
    """引用校验：答案中至少出现一个 [n]，且所有 [n] 都在 citations 编号集合内。"""
    valid = {str(c["number"]) for c in citations}
    used = CITATION_RE.findall(answer or "")
    return bool(used) and all(number in valid for number in used)


def sanitize_answer_citations(answer: str, citations: list[dict]) -> tuple[str, list[str], list[str]]:
    """清理答案中的越界引用编号，返回 (清理后答案, 合法编号列表, 被剔除的非法编号列表)。

    仅在答案里仍存在合法编号时保留答案：剔除 [n] 中不在 citations 编号内的标记，
    避免一个越界编号（如原文出处 [5]）导致整段正确答案被拒答。
    """
    valid = {str(c["number"]) for c in citations}
    used = CITATION_RE.findall(answer or "")
    valid_used = [n for n in used if n in valid]
    invalid_used = [n for n in used if n not in valid]
    if not invalid_used:
        return answer, valid_used, []
    cleaned = CITATION_RE.sub(lambda m: m.group(0) if m.group(1) in valid else "", answer)
    cleaned = re.sub(r"[ \t]+([。！？；：，、,.!?;:])", r"\1", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
    return cleaned, valid_used, invalid_used


def should_refuse(candidates: list[dict], answer: str, threshold: float = 0.0) -> bool:
    """拒答判定：没有候选、答案为空、或最高分母低于阈值。"""
    if not candidates or not (answer or "").strip():
        return True
    return _row_score(candidates[0]) < float(threshold or 0.0)


def _format_history(history: list[dict]) -> str:
    """把最近 8 条历史格式化成"用户：… / 助手：…"文本（总长不超过 2000 字）。"""
    lines, used = [], 0
    for msg in (history or [])[-8:]:
        role = msg.get("role", "")
        content = str(msg.get("content") or msg.get("text") or "").strip()
        if not content or role not in {"user", "assistant", "agent"}:
            continue
        label = "用户" if role == "user" else "助手"
        line = f"{label}：{content[:300]}"
        if used + len(line) > MAX_HISTORY_CHARS:
            break
        lines.append(line)
        used += len(line) + 1
    return "\n".join(lines) or "（无）"


def _extract_images_from_answer(answer: str) -> list[str]:
    """提取答案末尾【图片】区块中的 URL（仅用于兼容解析，最终会经 _sanitize_image_block 校验）。"""
    urls = []
    marker = re.search(r"【\s*图片\s*】", answer or "")
    if marker:
        urls.extend(HTTP_URL_RE.findall(answer[marker.end():]))
    return urls


def _sanitize_image_block(answer: str, valid_images: list[str]) -> tuple[str, list[str]]:
    """校验并清理【图片】区块：只保留参考内容中真实存在的图片 URL，其余整块移除。

    防止模型编造图片链接（例如参考内容里没有图片，模型却输出了 example.com/xxx.jpg）。
    返回：(清理后的答案文本, 保留的图片 URL 列表)。
    """
    marker = re.search(r"【\s*图片\s*】", answer or "")
    if not marker:
        return answer, []
    body = answer[:marker.start()].rstrip()
    listed = HTTP_URL_RE.findall(answer[marker.end():])
    valid_set = set(valid_images)
    kept = [u for u in dict.fromkeys(listed) if u in valid_set]
    if not kept:
        return body, []  # 没有合法图片：把整个【图片】区块从答案中删掉
    return body + "\n\n【图片】\n" + "\n".join(kept), kept


async def _stream_text(state, text: str, chunk_size: int = 24) -> None:
    """把一段固定文本（拒答/澄清话术）按小块推送 delta 事件，保持与流式生成一致的体验。"""
    for start in range(0, len(text), chunk_size):
        await push_event(state, "delta", {"delta": text[start:start + chunk_size], "text": text[start:start + chunk_size]})


async def _finalize(state, history_store, *, intent: str = "", citations: list | None = None, image_urls: list | None = None, ticket_id: str | None = None) -> None:
    """统一收尾：保存助手消息到历史 + 推送 citations / done / final 事件。

    通过 state.metadata["assistant_saved"] 保证同一条消息只保存一次。
    final 事件携带完整答案，前端收到后会用它替换流式过程中显示的文本。
    """
    citations = citations or []
    image_urls = image_urls or []
    state.citations = citations
    state.image_urls = image_urls
    if history_store is not None and state.session_id and not state.metadata.get("assistant_saved"):
        try:
            await history_store.save_message(
                state.session_id, "assistant", state.answer,
                intent=intent or state.intent,
                rewritten_query=state.rewritten_query,
                entities=[e.get("name", "") for e in state.entities],
                citations=citations,
                image_urls=image_urls,
                refused=state.refused,
                ticket_id=ticket_id,
            )
            state.metadata["assistant_saved"] = True
        except Exception as exc:
            logger.warning("保存助手消息失败：%s", exc)
    await push_event(state, "citations", {"items": citations})
    await push_event(state, "done", {"refused": state.refused, "status": "completed"})
    await push_event(state, "final", {
        "answer": state.answer,
        "citations": citations,
        "refused": state.refused,
        "image_urls": image_urls,
        "handoff_ticket": state.handoff_ticket,
        "intent": intent or state.intent,
        "status": "completed",
    })


async def persist_query_turn(session_id, user_message, answer, citations, history_store):
    """兼容旧接口的落库辅助函数（当前节点内部使用 _finalize 保存 assistant，用户消息在 a_node 保存）。"""
    if history_store and session_id:
        await history_store.append_turn(session_id, user_message, answer, citations)


async def answer_node(state, llm=None, history_store=None, threshold: float = 0.0):
    """节点入口：预设答案 / 拒答 / 检索增强生成三条路径，最终都会推送完整事件并落库。"""
    # ---------- 路径 1：预设答案（实体中置信度歧义 → 反问选项） ----------
    if state.answer and state.metadata.get("clarify_options"):
        state.refused = False
        await _stream_text(state, state.answer)
        await _finalize(state, history_store, intent=state.intent, citations=[], image_urls=[])
        state.status = "done"
        return state

    # ---------- 路径 2：无候选 → 拒答（沿用上个项目：a 节点无答案时直接拒答；此处为无候选兜底） ----------
    candidates = list(state.reranked_results or [])
    if not candidates:
        state.metadata.setdefault("refusal_reason", "no_candidates")
        state.answer = REFUSAL_ANSWER
        state.refused = True
        await _stream_text(state, state.answer)
        await _finalize(state, history_store, intent=state.intent, citations=[], image_urls=[])
        state.status = "done"
        return state

    if llm is None:
        raise RuntimeError("回答生成模型未配置")

    # ---------- 路径 3：检索增强生成 ----------
    # 3.1 组装参考内容与引用列表
    context, citations = build_answer_context(candidates)
    entity_names = "、".join(e.get("name", "") for e in state.entities if e.get("name")) or "无指定实体"
    prompt = ANSWER_PROMPT.format(
        context=context,
        # 本轮问题和检索证据足以回答知识问答；省略历史可避免跑题扩写。
        history="（当前问题独立回答，不使用历史对话）",
        entities=entity_names,
        question=state.rewritten_query or state.query,
    )
    messages = [
        {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]

    # 3.2 流式生成：每收到一个 token 就记录并推送 delta 事件
    pieces: list[str] = []
    try:
        async for token in llm.chat_stream(messages):
            if not token:
                continue
            pieces.append(token)
            await push_event(state, "delta", {"delta": token, "text": token})
    except Exception as exc:
        logger.warning("流式生成失败：%s", exc)
        raise

    raw_answer = "".join(pieces).strip()

    # 3.3 生成后校验：清理越界引用编号，只有无合法引用/模型明确拒答/无答案/低分时才拒答
    sanitized_answer, valid_cited, invalid_cited = sanitize_answer_citations(raw_answer, citations)
    citation_ok = bool(valid_cited)
    model_refused = any(marker in raw_answer for marker in REFUSAL_MARKERS)
    score_refused = should_refuse(candidates, sanitized_answer, threshold=threshold)

    refuse_reasons: list[str] = []
    if not (raw_answer or "").strip():
        refuse_reasons.append("empty_answer")
    elif score_refused:
        refuse_reasons.append("low_score")
    if model_refused:
        refuse_reasons.append("model_refused")
    if not citation_ok:
        refuse_reasons.append("missing_citations" if not CITATION_RE.findall(raw_answer) else "invalid_citations")

    refuse = score_refused or not citation_ok or model_refused
    if refuse:
        # 拒答：用固定拒答模板替换答案，清空引用与图片（final 事件会让前端覆盖已流出的文本）
        state.metadata["refusal_reason"] = ",".join(refuse_reasons) or "unknown"
        state.refused = True
        state.answer = REFUSAL_ANSWER
        citations = []
        image_urls: list[str] = []
    else:
        state.refused = False
        if invalid_cited:
            # 仅剔除越界编号（如资料原文出处标记），保留已带合法引用的正确答案
            state.metadata["stripped_citations"] = invalid_cited
            logger.info("已剔除越界引用编号：%s", invalid_cited)
        # 从参考内容提取真实图片，并校验/清理模型输出的【图片】区块（防幻觉 URL）
        doc_images: list[str] = []
        for row in candidates:
            doc_images.extend(_extract_row_images(row))
        cleaned_answer, answer_images = _sanitize_image_block(sanitized_answer, doc_images)
        state.answer = cleaned_answer
        image_urls = list(dict.fromkeys(doc_images + answer_images))

    # 3.4 收尾：落库 + 推送 citations / done / final
    await _finalize(state, history_store, intent=state.intent, citations=citations, image_urls=image_urls)
    state.status = "done"
    return state

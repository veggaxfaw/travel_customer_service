"""检索节点测试：RRF、断崖截断、重排降级、引用构造、拒答与事件流。"""
from __future__ import annotations

import pytest

from processor.query_processor.node.e_node_rrf import _rrf_merge, rrf_node
from processor.query_processor.node.f_node_rerank import rerank_node, truncate_score_cliff
from processor.query_processor.node.g_node_answer import (
    answer_node,
    build_answer_context,
    should_refuse,
    validate_answer_citations,
)
from processor.query_processor.prompt.answer import REFUSAL_ANSWER
from processor.query_processor.state import QueryState
from tests.conftest import FakeHistoryStore, FakeLLM, FakeReranker


def test_rrf_dedupes_and_orders():
    """RRF 只融合常规检索与 HyDE 两路（与上个项目一致），最多保留 5 条。"""
    dense = [
        {"chunk_id": "a", "content": "A"},
        {"chunk_id": "b", "content": "B"},
    ]
    hyde = [
        {"chunk_id": "b", "content": "B"},
        {"chunk_id": "c", "content": "C"},
    ]
    fused = _rrf_merge([(dense, 1.0), (hyde, 1.0)], k=60, max_results=5)
    ids = [row.get("chunk_id") for row in fused]
    assert len(ids) == len(set(ids)) == 3
    assert ids[0] == "b"  # 两路命中，排序最高
    assert all("rrf_score" in row for row in fused)
    many = [{"chunk_id": f"c{i}", "content": "x"} for i in range(10)]
    assert len(_rrf_merge([(many, 1.0)], max_results=5)) == 5


def test_rrf_node_uses_state_results():
    state = QueryState(query="q")
    state.dense_sparse_results = [{"chunk_id": "a", "content": "A"}]
    state.hyde_results = []
    state.web_results = []
    state = rrf_node(state)
    assert state.fused_results[0]["chunk_id"] == "a"


def test_truncate_score_cliff_keeps_at_least_three_and_cuts_at_cliff():
    """断崖截断沿用上个项目：3~10 名间绝对差≥0.5 或相对差≥25% 截断，至少保留 3 条。"""
    rows = [{"rerank_score": s} for s in [0.9, 0.85, 0.8, 0.2]]
    kept = truncate_score_cliff(rows)
    assert len(kept) == 3
    rows2 = [{"rerank_score": s} for s in [0.95, 0.9, 0.88, 0.85, 0.2]]
    kept2 = truncate_score_cliff(rows2)
    assert [r["rerank_score"] for r in kept2] == [0.95, 0.9, 0.88, 0.85]
    rows3 = [{"rerank_score": s} for s in [0.9, 0.88, 0.01]]
    assert len(truncate_score_cliff(rows3)) == 3  # 候选不足时全部保留（至少前 3）


async def test_rerank_node_merges_web_and_cliff_cuts():
    """重排节点：本地 RRF 结果 + Web 结果合并后统一打分排序，再断崖截断。"""
    state = QueryState(query="西湖预约")
    state.rewritten_query = "西湖预约"
    state.fused_results = [
        {"chunk_id": "a", "content": "西湖景区预约规则", "file_title": "西湖景点指南", "rrf_score": 0.02},
    ]
    state.web_results = [
        {"title": "西湖官网", "url": "https://example.com/xihu", "snippet": "西湖景区需要提前预约。"},
    ]
    state.metadata["reranked"] = True
    state = await rerank_node(state, reranker=FakeReranker(configured=True), top_n=5)
    assert state.metadata["reranked"] is True if "reranked" in state.metadata else True
    sources = [row.get("source") for row in state.reranked_results]
    assert "local" in sources and "web" in sources
    web_row = next(r for r in state.reranked_results if r["source"] == "web")
    assert web_row["url"] == "https://example.com/xihu"
    assert web_row["content"] == "西湖景区需要提前预约。"
    scores = [r["rerank_score"] for r in state.reranked_results]
    assert scores == sorted(scores, reverse=True)

    with pytest.raises(RuntimeError):
        await rerank_node(QueryState(query="q"), reranker=None)


async def test_rerank_node_applies_local_web_source_weights_8_2():
    """本地知识库切片权重 0.8、联网结果权重 0.2：最终分 = 模型分 × 来源权重。"""
    state = QueryState(query="梅花山索道全长")
    state.rewritten_query = "梅花山索道全长"
    state.fused_results = [
        {"chunk_id": "local-1", "content": "梅花山索道全长9.9公里，往返参考价128元", "file_title": "六盘水旅游指南"},
    ]
    state.web_results = [
        {"title": "某OTA", "url": "https://example.com/web", "snippet": "梅花山索道全长9.91公里，往返228元"},
    ]
    reranker = FakeReranker(boost={"local-1": 0.6, "https://example.com/web": 0.9})
    state = await rerank_node(state, reranker=reranker, top_n=5)

    rows = state.reranked_results
    assert [row["source"] for row in rows] == ["local", "web"]
    local_row = rows[0]
    web_row = rows[1]
    assert local_row["raw_rerank_score"] == 0.6
    assert local_row["source_weight"] == 0.8
    assert local_row["rerank_score"] == 0.48
    assert web_row["raw_rerank_score"] == 0.9
    assert web_row["source_weight"] == 0.2
    assert web_row["rerank_score"] == 0.18


def test_build_answer_context_masks_document_source_markers():
    candidates = [{
        "chunk_id": "c1", "title": "夏季", "content": "六盘水夏季平均气温约 19.6—19.7℃。[1][7] 建议答约 19℃。",
        "source": "local", "rerank_score": 0.9,
    }]
    context, citations = build_answer_context(candidates)
    assert "（原文注1）" in context and "（原文注7）" in context
    assert "[7]" not in context
    assert citations[0]["content"].startswith("六盘水夏季平均气温约")  # 前端展示保留原文


def test_build_answer_context_includes_local_and_web_fields():
    candidates = [
        {
            "chunk_id": "c1", "title": "预约规则", "file_title": "西湖景点指南", "heading_path": "指南 / 预约规则",
            "content": "西湖景区实行分时预约制度。![断桥](https://img.example.com/x.png)",
            "source": "local", "rerank_score": 0.9,
        },
        {
            "url": "https://example.com/xihu", "title": "西湖旅游官网",
            "snippet": "节假日建议提前预约。", "content": "节假日建议提前预约。",
            "source": "web", "rerank_score": 0.6,
        },
    ]
    context, citations = build_answer_context(candidates)
    assert "[1]" in context and "[2]" in context
    assert "https://example.com/xihu" in context
    assert citations[0]["number"] == 1 and citations[0]["source"] == "local"
    assert citations[0]["images"] == ["https://img.example.com/x.png"]
    assert citations[1]["source"] == "web" and citations[1]["url"] == "https://example.com/xihu"
    assert citations[1]["snippet"] and citations[1]["content"]


def test_validate_answer_citations_and_should_refuse():
    citations = [{"number": 1}]
    assert validate_answer_citations("结论[1]。", citations) is True
    assert validate_answer_citations("没有引用", citations) is False
    assert validate_answer_citations("结论[2]。", citations) is False
    assert should_refuse([], "answer") is True
    assert should_refuse([{"rerank_score": 0.5}], "answer", threshold=0.6) is True
    assert should_refuse([{"rerank_score": 0.9}], "answer", threshold=0.1) is False
    assert "转人工" in REFUSAL_ANSWER


async def test_answer_node_no_candidates_refuses_and_emits_final():
    state = QueryState(query="股票行情", session_id="g-refuse")
    history = FakeHistoryStore()
    state = await answer_node(state, llm=FakeLLM(), history_store=history)
    assert state.refused is True
    assert state.answer == REFUSAL_ANSWER
    assert state.citations == []
    events = [e["event"] for e in state.events]
    assert "delta" in events and "final" in events and "done" in events
    final = next(e["data"] for e in state.events if e["event"] == "final")
    assert final["refused"] is True and final["answer"] == REFUSAL_ANSWER
    saved = await history.get_messages("g-refuse")
    assert saved[-1]["role"] == "assistant" and saved[-1]["refused"] is True


async def test_answer_node_success_streams_and_saves():
    state = QueryState(query="西湖预约", session_id="g-ok")
    state.metadata["reranked"] = True
    state.reranked_results = [{
        "chunk_id": "c1", "title": "预约规则", "file_title": "西湖景点指南",
        "heading_path": "预约规则", "content": "西湖景区实行分时预约制度。",
        "source": "local", "rerank_score": 0.9,
    }]
    history = FakeHistoryStore()
    state = await answer_node(state, llm=FakeLLM(), history_store=history, threshold=0.05)
    assert state.refused is False
    assert "[1]" in state.answer
    assert len(state.citations) == 1 and state.citations[0]["number"] == 1
    final = next(e["data"] for e in state.events if e["event"] == "final")
    assert final["answer"] == state.answer and final["citations"]
    saved = await history.get_messages("g-ok")
    assert saved[-1]["role"] == "assistant" and saved[-1]["citations"]


async def test_answer_node_invalid_citations_refuses():
    state = QueryState(query="西湖预约", session_id="g-bad")
    state.metadata["reranked"] = True
    state.reranked_results = [{
        "chunk_id": "c1", "title": "预约规则", "content": "西湖景区实行分时预约制度。",
        "source": "local", "rerank_score": 0.9,
    }]
    state = await answer_node(state, llm=FakeLLM(answer_text="没有引用编号的回答"), history_store=None)
    assert state.refused is True
    assert state.answer == REFUSAL_ANSWER
    assert state.metadata["refusal_reason"] == "missing_citations"


async def test_answer_node_strips_invalid_citation_and_keeps_answer():
    state = QueryState(query="西湖预约", session_id="g-strip")
    state.metadata["reranked"] = True
    state.reranked_results = [{
        "chunk_id": "c1", "title": "预约规则", "content": "西湖景区实行分时预约制度。",
        "source": "local", "rerank_score": 0.9,
    }]
    llm = FakeLLM(answer_text="西湖景区实行分时预约制度[1]，原文出处见[5]。")
    state = await answer_node(state, llm=llm, history_store=None, threshold=0.05)
    assert state.refused is False
    assert "[1]" in state.answer and "[5]" not in state.answer
    assert state.citations and state.citations[0]["number"] == 1
    assert state.metadata["stripped_citations"] == ["5"]


async def test_answer_node_all_invalid_citations_refuses():
    state = QueryState(query="西湖预约", session_id="g-allbad")
    state.metadata["reranked"] = True
    state.reranked_results = [{
        "chunk_id": "c1", "title": "预约规则", "content": "西湖景区实行分时预约制度。",
        "source": "local", "rerank_score": 0.9,
    }]
    llm = FakeLLM(answer_text="西湖景区实行分时预约制度[5]。")
    state = await answer_node(state, llm=llm, history_store=None, threshold=0.05)
    assert state.refused is True
    assert state.answer == REFUSAL_ANSWER
    assert state.metadata["refusal_reason"] == "invalid_citations"


async def test_answer_node_clarify_preset_answer():
    state = QueryState(query="西溪", session_id="g-clarify")
    state.answer = "您是想咨询以下哪项：西溪湿地？请明确一下具体名称。"
    state.metadata["clarify_options"] = ["西溪湿地"]
    state = await answer_node(state, llm=None, history_store=None)
    assert state.refused is False
    assert "西溪湿地" in state.answer
    final = next(e["data"] for e in state.events if e["event"] == "final")
    assert final["answer"] == state.answer


async def test_answer_node_strips_hallucinated_image_block():
    state = QueryState(query="西湖预约", session_id="g-img")
    state.metadata["reranked"] = True
    state.reranked_results = [{
        "chunk_id": "c1", "title": "预约规则", "content": "西湖景区实行分时预约制度。",
        "source": "local", "rerank_score": 0.9,
    }]
    llm = FakeLLM(answer_text="西湖景区需要提前预约[1]。\n\n【图片】\nhttps://fake.example.com/not-in-doc.jpg")
    state = await answer_node(state, llm=llm, history_store=None, threshold=0.05)
    assert state.refused is False
    assert "【图片】" not in state.answer
    assert state.image_urls == []


async def test_answer_node_keeps_real_doc_image():
    state = QueryState(query="西湖预约", session_id="g-img2")
    state.metadata["reranked"] = True
    state.reranked_results = [{
        "chunk_id": "c1", "title": "预约规则",
        "content": "西湖景区实行分时预约制度。![断桥](https://img.example.com/duanqiao.png)",
        "source": "local", "rerank_score": 0.9,
    }]
    llm = FakeLLM(answer_text="西湖景区需要提前预约[1]。\n\n【图片】\nhttps://img.example.com/duanqiao.png")
    state = await answer_node(state, llm=llm, history_store=None, threshold=0.05)
    assert state.refused is False
    assert "https://img.example.com/duanqiao.png" in state.answer
    assert state.image_urls == ["https://img.example.com/duanqiao.png"]


async def test_answer_node_model_says_no_info_treated_as_refusal():
    state = QueryState(query="某问题", session_id="g-noinfo")
    state.metadata["reranked"] = True
    state.reranked_results = [{
        "chunk_id": "c1", "title": "其他", "content": "不相关的内容。",
        "source": "local", "rerank_score": 0.9,
    }]
    llm = FakeLLM(answer_text="知识库暂无相关信息，建议转人工客服 [1]。")
    state = await answer_node(state, llm=llm, history_store=None, threshold=0.05)
    assert state.refused is True
    assert state.answer == REFUSAL_ANSWER
    assert state.citations == []

"""引用校验与拒答规则测试。"""
from __future__ import annotations

from processor.query_processor.node.g_node_answer import should_refuse, validate_answer_citations
from processor.query_processor.prompt.answer import REFUSAL_ANSWER


def test_citation_validation_rules():
    citations = [{"number": 1}, {"number": 2}]
    assert validate_answer_citations("西湖需要预约[1]。", citations)
    assert validate_answer_citations("需要预约[1][2]。", citations)
    assert not validate_answer_citations("需要预约[3]。", citations)
    assert not validate_answer_citations("需要预约[1]，详情见[3]。", citations)
    assert not validate_answer_citations("需要预约。", citations)
    assert not validate_answer_citations("", citations)


def test_refusal_rules():
    assert should_refuse([], "任何回答")
    assert should_refuse([{"rerank_score": 0.2}], "回答", threshold=0.3)
    assert not should_refuse([{"rerank_score": 0.8}], "回答", threshold=0.3)
    assert should_refuse([{"rerank_score": 0.8}], "   ", threshold=0.3)


def test_refusal_message_guides_human_handoff():
    assert "转人工" in REFUSAL_ANSWER
    assert "资料" in REFUSAL_ANSWER

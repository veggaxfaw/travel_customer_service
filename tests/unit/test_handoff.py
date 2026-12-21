"""陪聊与人工转接节点测试。"""
from __future__ import annotations

from processor.query_processor.node.h_node_handoff import handoff_node
from processor.query_processor.node.i_node_chitchat import chitchat_node
from processor.query_processor.state import QueryState
from tests.conftest import FakeHandoffStore, FakeHistoryStore, FakeLLM


async def test_handoff_node_creates_ticket_with_summary_and_events():
    history = FakeHistoryStore()
    handoff = FakeHandoffStore()
    await history.save_message("h1", "user", "我要投诉导游态度差")
    state = QueryState(query="我要投诉导游态度差", session_id="h1", intent="complaint")
    state.metadata["sentiment"] = "negative"
    state = await handoff_node(state, llm=FakeLLM(), handoff_store=handoff, history_store=history)
    ticket = state.handoff_ticket
    assert ticket["ticket_id"].startswith("T")
    assert ticket["priority"] == "high"
    assert ticket["status"] == "queued"
    assert "西湖" in ticket["summary"] or "人工" in ticket["summary"]
    assert ticket["ticket_id"] in state.answer
    events = [e["event"] for e in state.events]
    assert "handoff" in events and "delta" in events and "final" in events
    final = next(e["data"] for e in state.events if e["event"] == "final")
    assert final["handoff_ticket"]["ticket_id"] == ticket["ticket_id"]
    saved = await history.get_messages("h1")
    assert saved[-1]["role"] == "assistant" and saved[-1].get("ticket_id") == ticket["ticket_id"]
    transcript = ticket["context"]["transcript"]
    assert any(item["content"] == "我要投诉导游态度差" for item in transcript)


async def test_handoff_node_without_llm_uses_fallback_summary():
    handoff = FakeHandoffStore()
    state = QueryState(query="转人工", session_id="h2", intent="handoff")
    state = await handoff_node(state, llm=None, handoff_store=handoff, history_store=None)
    assert state.handoff_ticket["priority"] == "normal"
    assert "转人工" in state.handoff_ticket["summary"] or "人工协助" in state.handoff_ticket["summary"]


async def test_chitchat_fallback_when_no_llm():
    history = FakeHistoryStore()
    for query, expect in [("你好", "你好呀"), ("谢谢", "不客气"), ("再见", "再见"), ("嗯嗯", "我在这儿")]:
        state = QueryState(query=query, session_id="c-" + query, intent="chitchat")
        state = await chitchat_node(state, llm=None, history_store=history)
        assert expect in state.answer
        assert state.citations == [] and state.refused is False
        final = next(e["data"] for e in state.events if e["event"] == "final")
        assert final["answer"] == state.answer
        saved = await history.get_messages("c-" + query)
        assert saved[-1]["role"] == "assistant"


async def test_chitchat_with_llm_streams_and_appends_handoff_hint_on_negative():
    history = FakeHistoryStore()
    state = QueryState(query="你好，我有点生气", session_id="c-llm", intent="chitchat")
    state = await chitchat_node(state, llm=FakeLLM(), history_store=history)
    assert state.answer.startswith("你好呀")
    assert "转人工" in state.answer
    events = [e["event"] for e in state.events]
    assert "delta" in events and "final" in events

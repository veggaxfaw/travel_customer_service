"""实体对齐与路由节点测试：高/中/低分三档、无实体全局检索、连续拒答转人工。"""
from __future__ import annotations

from processor.query_processor.node.a_node_route_and_entity import align_entities, route_and_entity_node
from processor.query_processor.state import QueryState
from tests.conftest import FakeEmbedding, FakeHistoryStore, FakeLLM


class StubEntityStore:
    def __init__(self, results):
        self.results = results

    async def search_entities(self, query_text, top_k=5, embedder=None):
        return list(self.results)


async def test_align_entities_high_mid_low():
    high = StubEntityStore([{"entity_name": "西湖景区", "score": 0.92}])
    result = await align_entities(["西湖"], kb_milvus=high)
    assert result["confirmed"] == ["西湖景区"] and result["options"] == []

    mid = StubEntityStore([{"entity_name": "西溪湿地", "score": 0.7}])
    result = await align_entities(["西溪"], kb_milvus=mid)
    assert result["confirmed"] == [] and result["options"] == ["西溪湿地"]

    low = StubEntityStore([{"entity_name": "无关实体", "score": 0.3}])
    result = await align_entities(["随便"], kb_milvus=low)
    assert result["confirmed"] == [] and result["options"] == []


async def test_route_and_entity_high_confidence_sets_filter(fake_env):
    deps = fake_env["deps"]
    # FakeMilvus 中预置了 "西湖景区"，FakeLLM 对含“西湖”的问题抽取实体 ["西湖景区"]
    state = QueryState(query="西湖景区需要提前预约吗？", session_id="s-align")
    state = await route_and_entity_node(
        state, history_store=deps["history_store"], llm=deps["llm"],
        kb_milvus=deps["kb_milvus"], embedder=deps["embedder"],
    )
    assert state.intent == "kb_qa"
    assert state.entities and state.entities[0]["name"] == "西湖景区"
    assert state.filters == {"entity_names": ["西湖景区"]}
    assert state.answer == ""
    # 用户消息在入口即落库
    messages = await deps["history_store"].get_messages("s-align")
    assert messages[0]["role"] == "user" and messages[0]["intent"] == "kb_qa"


async def test_route_and_entity_mid_confidence_asks_clarification(fake_env):
    deps = fake_env["deps"]

    class ClarifyLLM(FakeLLM):
        async def chat(self, messages, json_mode=False, **kwargs):
            import json as _json

            return _json.dumps({
                "intent": "kb_qa", "confidence": 0.8, "entities": ["西溪"],
                "rewritten_query": "西溪有什么好玩的", "sentiment": "neutral",
            }, ensure_ascii=False)

    class MidStore:
        async def search_entities(self, query_text, top_k=5, embedder=None):
            return [{"entity_name": "西溪国家湿地公园", "score": 0.68}]

    state = QueryState(query="西溪有什么好玩的", session_id="s-clarify")
    state = await route_and_entity_node(
        state, history_store=deps["history_store"], llm=ClarifyLLM(),
        kb_milvus=MidStore(), embedder=FakeEmbedding(),
    )
    assert state.answer.startswith("您是想咨询以下哪项")
    assert "西溪国家湿地公园" in state.answer
    assert state.metadata["clarify_options"] == ["西溪国家湿地公园"]
    assert state.filters == {}


async def test_route_and_entity_no_entity_uses_global_search(fake_env):
    deps = fake_env["deps"]
    state = QueryState(query="高铁退票手续费怎么算？", session_id="s-global")
    state = await route_and_entity_node(
        state, history_store=deps["history_store"], llm=deps["llm"],
        kb_milvus=deps["kb_milvus"], embedder=deps["embedder"],
    )
    assert state.intent == "kb_qa"
    assert state.filters == {}
    assert state.entities == []
    assert state.answer == ""


async def test_consecutive_refusals_trigger_handoff(fake_env):
    deps = fake_env["deps"]
    history = FakeHistoryStore()
    await history.save_message("s-refuse", "user", "第一次问题")
    await history.save_message("s-refuse", "assistant", "抱歉，没有找到资料。", refused=True)
    await history.save_message("s-refuse", "user", "第二次问题")
    await history.save_message("s-refuse", "assistant", "抱歉，没有找到资料。", refused=True)

    state = QueryState(query="再问一个问题", session_id="s-refuse")
    state = await route_and_entity_node(
        state, history_store=history, llm=deps["llm"],
        kb_milvus=deps["kb_milvus"], embedder=deps["embedder"],
    )
    assert state.intent == "handoff"
    assert state.metadata["handoff_reason"] == "consecutive_refusals"

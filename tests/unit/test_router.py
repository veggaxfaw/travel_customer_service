"""轻量路由与追问改写测试。"""
from __future__ import annotations

from processor.query_processor.node.a_node_route_and_entity import (
    rewrite_followup,
    route_query,
    rule_route,
)
from tests.conftest import FakeLLM


def test_rule_route_cases():
    assert rule_route("我要转人工") == "handoff"
    assert rule_route("找人工客服") == "handoff"
    assert rule_route("我要投诉你们导游") == "complaint"
    assert rule_route("你们服务太差了") == "complaint"
    assert rule_route("你好") == "chitchat"
    assert rule_route("谢谢！") == "chitchat"
    # 带问候的真实问题不能误判为陪聊
    assert rule_route("你好，西湖门票怎么预约？") == "kb_qa"
    assert rule_route("高铁退票手续费怎么算") == "kb_qa"


async def test_route_query_with_llm_and_without():
    result = await route_query("我要转人工", [], llm=None)
    assert result["intent"] == "handoff"

    result = await route_query("你好，西湖门票怎么预约？", [], llm=FakeLLM())
    assert result["intent"] == "kb_qa"
    assert result["entities"] == ["西湖景区"]

    result = await route_query("我要投诉导游", [], llm=FakeLLM())
    assert result["intent"] == "complaint"
    assert result["sentiment"] == "negative"


async def test_route_query_llm_failure_falls_back_to_rules():
    class BrokenLLM:
        async def chat(self, *args, **kwargs):
            raise RuntimeError("boom")

    result = await route_query("我要转人工", [], llm=BrokenLLM())
    assert result["intent"] == "handoff"
    result = await route_query("西湖门票怎么预约", [], llm=BrokenLLM())
    assert result["intent"] == "kb_qa"


async def test_rewrite_followup_uses_llm_result_or_history_fallback():
    history = [
        {"role": "user", "content": "西湖景区需要预约吗？"},
        {"role": "assistant", "content": "需要提前预约[1]。"},
    ]
    rewritten = await rewrite_followup("它几点关门？", history, ["西湖景区"], llm=FakeLLM(), llm_rewrite="西湖景区几点关门？")
    assert rewritten == "西湖景区几点关门？"

    fallback = await rewrite_followup("它几点关门？", history, ["西湖景区"], llm=None)
    assert "西湖景区" in fallback and "它几点关门" in fallback
    assert await rewrite_followup("高铁退票怎么收费", [], llm=None) == "高铁退票怎么收费"

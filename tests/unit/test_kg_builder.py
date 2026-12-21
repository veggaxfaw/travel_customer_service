"""知识图谱抽取、归一化与合并逻辑测试（不依赖 Neo4j/LLM 网络）。"""
from __future__ import annotations

from processor.kg_processor.graph_builder import (
    GraphMerger,
    document_title,
    normalize_extraction,
    split_document,
)


def test_normalize_extraction_filters_and_merges():
    raw = {
        "nodes": [
            {"name": "西湖景区", "type": "ATTRACTION", "description": "杭州著名景区", "aliases": ["西湖"], "attributes": {"ticket": "免费"}},
            {"name": "杭州", "type": "city", "description": "浙江省省会"},
            {"name": "西湖景区", "type": "attraction", "description": "更长的一段描述", "attributes": {"open_time": "全天"}},
        ],
        "edges": [
            {"source": "西湖景区", "target": "杭州", "type": "located_in", "description": "位于杭州"},
            {"source": "西湖景区", "target": "不存在实体", "type": "BAD_TYPE", "description": "测试非法关系"},
            {"source": "西湖景区", "target": "西湖景区", "type": "RELATED_TO", "description": "自环应被忽略"},
        ],
    }
    result = normalize_extraction(raw, "西湖指南")
    names = {n["name"]: n for n in result["nodes"]}
    assert "西湖景区" in names and "杭州" in names
    assert names["西湖景区"]["type"] == "attraction"
    assert names["西湖景区"]["description"] == "更长的一段描述"
    assert names["西湖景区"]["attributes"] == {"ticket": "免费", "open_time": "全天"}
    rel_types = {e["type"] for e in result["edges"]}
    assert "LOCATED_IN" in rel_types and "RELATED_TO" in rel_types
    assert len(result["edges"]) == 2  # 自环被过滤
    assert any(n["name"] == "不存在实体" and n["type"] == "other" for n in result["nodes"])


def test_graph_merger_dedupes_across_chunks_and_builds_ids():
    merger = GraphMerger()
    merger.add("文档A", {
        "nodes": [
            {"name": "雷峰塔", "type": "attraction", "description": "西湖景点", "aliases": ["黄妃塔"], "attributes": {"price": "40元"}, "sources": ["文档A"]},
            {"name": "西湖景区", "type": "attraction", "description": "杭州景区", "aliases": [], "attributes": {}, "sources": ["文档A"]},
        ],
        "edges": [
            {"source": "雷峰塔", "target": "西湖景区", "type": "PART_OF", "description": "位于西湖景区内", "sources": ["文档A"]},
        ],
    })
    merger.add("文档B", {
        "nodes": [
            {"name": "雷峰塔", "type": "attraction", "description": "西湖标志性景点", "aliases": ["白娘子塔"], "attributes": {"opening_time": "8:00"}, "sources": ["文档B"]},
        ],
        "edges": [
            {"source": "雷峰塔", "target": "西湖景区", "type": "PART_OF", "description": "属于西湖风景名胜区", "sources": ["文档B"]},
        ],
    })
    nodes, edges = merger.to_graph()
    node_map = {n["name"]: n for n in nodes}
    assert len(nodes) == 2 and len(edges) == 1
    assert node_map["雷峰塔"]["id"] == "attraction:雷峰塔"
    assert node_map["雷峰塔"]["attributes"] == {"price": "40元", "opening_time": "8:00"}
    assert set(node_map["雷峰塔"]["aliases"]) == {"黄妃塔", "白娘子塔"}
    assert set(node_map["雷峰塔"]["sources"]) == {"文档A", "文档B"}
    assert edges[0]["source"] == "attraction:雷峰塔"
    assert edges[0]["target"] == "attraction:西湖景区"
    assert set(edges[0]["sources"]) == {"文档A", "文档B"}


def test_split_document_and_title(tmp_path):
    p = tmp_path / "demo.md"
    p.write_text("# 测试指南\n\n## 第一节\n西湖景区位于杭州。\n\n## 第二节\n雷峰塔门票40元。", encoding="utf-8")
    assert document_title(p) == "测试指南"
    chunks = split_document(p, max_chars=200)
    assert len(chunks) >= 2
    assert any(sec == "第一节" and "西湖景区" in body for sec, body in chunks)
    assert any(sec == "第二节" and "雷峰塔" in body for sec, body in chunks)

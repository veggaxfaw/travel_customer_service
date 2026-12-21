"""导入管线节点单元测试。"""
from __future__ import annotations

import pytest

from processor.import_processor.import_config import ImportConfig
from processor.import_processor.main_graph import run_import
from processor.import_processor.node.a_node_entry import entry_node, validate_upload
from processor.import_processor.node.b_node_doc_to_md import doc_to_md_node
from processor.import_processor.node.c_node_md_img import md_image_node
from processor.import_processor.node.d_node_document_split import (
    document_split_node,
    split_by_headings,
    split_long_section,
)
from processor.import_processor.node.e_node_entity_recognition import entity_recognition_node
from processor.import_processor.node.f_node_bge_embedding import bge_embedding_node
from processor.import_processor.node.g_node_import_milvus import import_milvus_node
from processor.import_processor.state import ImportState
from tests.conftest import (
    FakeEmbedding,
    FakeLLM,
    FakeMineru,
    FakeMilvus,
    FakeMinio,
)


def test_validate_upload_rejects_empty_and_unsupported():
    config = ImportConfig(max_upload_bytes=10)
    with pytest.raises(ValueError):
        validate_upload("a.md", b"", config)
    with pytest.raises(ValueError):
        validate_upload("a.exe", b"123", config)
    with pytest.raises(ValueError):
        validate_upload("a.md", b"12345678901", config)
    assert validate_upload("a.docx", b"123", config) is True
    with pytest.raises(ValueError):
        validate_upload("../a.md", b"123", config)


async def test_entry_node_saves_source_and_routes(tmp_data_root):
    state = ImportState.from_upload("西湖景点指南.md", "# 标题\n\n内容".encode("utf-8"))
    state = await entry_node(state)
    assert state.file_type == "md"
    assert state.metadata["route"] == "markdown_direct"
    assert state.source_path and state.source_path.endswith("西湖景点指南.md")
    assert state.status == "processing"

    pdf_state = ImportState.from_upload("手册.pdf", b"%PDF-1.4 fake")
    pdf_state = await entry_node(pdf_state)
    assert pdf_state.metadata["route"] == "mineru"


async def test_doc_to_md_md_txt_and_mineru(tmp_data_root):
    md_state = ImportState.from_upload("测试.md", "# 标题\n\n正文".encode("utf-8"))
    md_state = await entry_node(md_state)
    md_state = await doc_to_md_node(md_state)
    assert "正文" in md_state.markdown
    assert md_state.markdown_path.endswith("测试.md")

    txt_state = ImportState.from_upload("须知.txt", "请提前预约".encode("utf-8"))
    txt_state = await entry_node(txt_state)
    txt_state = await doc_to_md_node(txt_state)
    assert txt_state.markdown.startswith("# 须知")
    assert "请提前预约" in txt_state.markdown

    doc_state = ImportState.from_upload("攻略.docx", b"fake-docx")
    doc_state = await entry_node(doc_state)
    doc_state = await doc_to_md_node(doc_state, mineru=FakeMineru())
    assert "西湖景区实行分时预约制度" in doc_state.markdown
    assert "images/demo.png" in doc_state.metadata["image_bytes_map"]

    with pytest.raises(RuntimeError):
        missing = ImportState.from_upload("攻略.pdf", b"fake-pdf")
        missing = await entry_node(missing)
        await doc_to_md_node(missing, mineru=None)


async def test_md_image_node_summarizes_replaces_and_uploads(tmp_data_root):
    state = ImportState.from_upload("西湖景点指南.md", b"")
    state.markdown = "# 西湖景点指南\n\n## 断桥\n\n![断桥原图](images/demo.png)\n\n断桥位于白堤东端。"
    state.metadata["image_bytes_map"] = {"images/demo.png": b"fake-png"}
    minio = FakeMinio()
    state = await md_image_node(state, vl_client=FakeLLM(), minio=minio, enabled=True)

    assert len(state.image_assets) == 1
    asset = state.image_assets[0]
    assert asset["summary"] == "西湖断桥风景图"
    assert asset["url"].startswith("http://minio.test/knowledge-base/images/西湖景点指南/")
    assert "![西湖断桥风景图](http://minio.test" in state.markdown
    assert "images/demo.png" not in state.markdown
    assert minio.objects

    # 未配置 VL/MinIO 时保持原样并记录跳过原因
    raw = ImportState.from_upload("a.md", b"")
    raw.markdown = "![图](images/a.png)"
    raw = await md_image_node(raw, vl_client=None, minio=None, enabled=True)
    assert raw.markdown == "![图](images/a.png)"
    assert "image_processing_skipped" in raw.metadata


def test_split_by_headings_ignores_code_fence():
    markdown = "# 一\n\n```python\n# 不是标题\nprint(1)\n```\n\n## 二\n\n正文"
    sections = split_by_headings(markdown)
    assert len(sections) == 2
    assert sections[0]["heading_path"] == "一"
    assert sections[1]["heading_path"] == "一 / 二"
    assert "# 不是标题" in sections[0]["content"]


def test_split_long_section_keeps_heading_and_overlap():
    content = "# 长章节\n\n" + "。".join(f"第{i}句内容" for i in range(80)) + "。"
    pieces = split_long_section({"heading_path": "长章节", "title": "长章节", "content": content}, max_length=200, overlap=20)
    assert len(pieces) > 1
    assert all(piece["content"].startswith("# 长章节") for piece in pieces)
    assert all(piece["heading_path"] == "长章节" for piece in pieces)


async def test_document_split_node_builds_metadata(tmp_data_root):
    state = ImportState.from_upload("西湖景点指南.md", b"")
    state.metadata.update({"city": "杭州", "category": "attraction"})
    state.markdown = "# 西湖景点指南\n\n## 预约规则\n\n西湖景区实行分时预约制度。\n\n## 门票\n\n雷峰塔门票约 40 元。"
    state = await document_split_node(state)
    assert len(state.chunks) >= 2
    assert state.chunks[0]["file_title"] == "西湖景点指南"
    assert state.chunks[0]["city"] == "杭州"
    assert state.chunks[0]["category"] == "attraction"
    assert any("预约规则" in c["heading_path"] for c in state.chunks)
    assert [c["chunk_index"] for c in state.chunks] == list(range(len(state.chunks)))


async def test_entity_recognition_attaches_entity_name_and_vectors(tmp_data_root):
    state = ImportState.from_upload("西湖景点指南.md", b"")
    state.chunks = [
        {"chunk_index": 0, "content": "西湖景区实行分时预约制度。", "heading_path": "预约规则", "file_title": "西湖景点指南"},
        {"chunk_index": 1, "content": "雷峰塔门票约 40 元。", "heading_path": "门票", "file_title": "西湖景点指南"},
    ]
    embedding = FakeEmbedding()
    state = await entity_recognition_node(state, llm=FakeLLM(), embedding=embedding)
    assert state.entities[0]["name"] == "西湖景区"
    assert state.entities[0]["dense_vector"] and state.entities[0]["sparse_vector"]
    assert state.chunks[0]["entity_name"] == "西湖景区"
    assert state.chunks[1]["entity_name"] == "西湖景区"  # 未出现实体内容时使用主实体
    assert state.metadata["category"] == "attraction"
    assert state.metadata["city"] == "杭州"

    fallback = ImportState.from_upload("未知资料.md", b"")
    fallback.chunks = [{"chunk_index": 0, "content": "无关内容", "file_title": "未知资料"}]
    fallback = await entity_recognition_node(fallback, llm=None, embedding=None)
    assert fallback.entities[0]["name"] == "未知资料"


async def test_embedding_and_milvus_nodes(tmp_data_root):
    state = ImportState.from_upload("西湖景点指南.md", b"")
    state.chunks = [
        {"chunk_index": 0, "content": "西湖景区实行分时预约制度。", "entity_name": "西湖景区", "file_title": "西湖景点指南"},
        {"chunk_index": 1, "content": "雷峰塔门票约 40 元。", "entity_name": "西湖景区", "file_title": "西湖景点指南"},
    ]
    state = await bge_embedding_node(state, client=FakeEmbedding(), batch_size=1)
    assert all(c["dense_vector"] and c["sparse_vector"] for c in state.chunks)
    state.entities = [
        {"name": "西湖景区", "type": "attraction", "aliases": ["西湖"], "file_title": "西湖景点指南",
         "dense_vector": state.chunks[0]["dense_vector"], "sparse_vector": state.chunks[0]["sparse_vector"]}
    ]
    milvus = FakeMilvus()
    state = await import_milvus_node(state, milvus=milvus)
    assert state.status == "done"
    assert state.chunks[0]["chunk_id"] == "西湖景点指南#0"
    assert milvus.replace_calls == ["西湖景点指南"]
    assert len(milvus.chunks) == 2 and len(milvus.entities) == 1


async def test_run_import_end_to_end_md_and_docx(tmp_data_root, fake_env):
    deps = fake_env["deps"]
    md_content = "# 西湖景点指南\n\n## 预约规则\n\n西湖景区实行分时预约制度，旺季建议提前预约。\n\n## 门票\n\n雷峰塔门票约 40 元。\n"
    state = ImportState.from_upload("西湖景点指南.md", md_content.encode("utf-8"))
    state = await run_import(state, deps)
    assert state.status == "done"
    assert len(state.chunks) >= 2
    assert all(c.get("dense_vector") for c in state.chunks)
    assert state.entities[0]["name"] == "西湖景区"

    docx_state = ImportState.from_upload("攻略文档.docx", b"fake-docx-bytes")
    docx_state = await run_import(docx_state, deps)
    assert docx_state.status == "done"
    assert "西湖景区" in docx_state.markdown
    assert len(docx_state.chunks) >= 1

"""导入管线编排入口：按 a→g 顺序执行节点，并记录节点级任务进度与耗时。

执行顺序（与文件编号对应关系见 docs/PROJECT_TREE.md）：
    a_entry      入口校验、保存原文件、判断路由（md/txt 直通 / 其他走 MinerU）
    b_doc_to_md  MinerU 在线统一转 Markdown（或直通解码），保存图片资源映射
    c_md_img     VL 模型图片摘要 + 上传 MinIO + 原地替换 Markdown 图片链接
    d_split      标题切分 + 长块递归切分 + 短块合并 + 元数据
    e_entity     LLM 识别旅游实体/分类/城市 → 回填 chunk.entity_name + 实体向量化
    f_embedding  批量生成 dense + sparse 向量
    g_milvus     幂等写入 Milvus kb_chunks / kb_entities

依赖注入（dependencies 字典，见 web/api/dependencies.py）：
    mineru / vl_client / minio / llm / embedding / milvus / batch_size / image_enabled / config
未传的依赖用 None（对应节点会给出明确报错或降级）。

失败处理：
    任一节点抛异常 → state.status="failed"、state.error="{节点}: {原因}"，
    同步更新 task_utils 中的任务状态（导入页轮询可看到 failed + error），然后继续向上抛出。
"""
from __future__ import annotations

import time

from processor.import_processor.import_config import load_import_config
from processor.import_processor.node.a_node_entry import entry_node
from processor.import_processor.node.b_node_doc_to_md import doc_to_md_node
from processor.import_processor.node.c_node_md_img import md_image_node
from processor.import_processor.node.d_node_document_split import document_split_node
from processor.import_processor.node.e_node_entity_recognition import entity_recognition_node
from processor.import_processor.node.f_node_bge_embedding import bge_embedding_node
from processor.import_processor.node.g_node_import_milvus import import_milvus_node
from utils.logger import get_logger
from utils.task_utils import (
    TASK_STATUS_FAILED,
    add_done_task,
    add_running_task,
    update_task_status,
)

logger = get_logger("import.graph")


def build_import_graph(dependencies=None):
    """返回依赖字典（保留该函数名以兼容与检索管线/上个项目一致的调用方式）。"""
    return dependencies or {}


async def run_import(state, dependencies=None):
    """执行完整导入管线，返回最终 ImportState。

    state：ImportState（通常由 ImportState.from_upload 创建）
    dependencies：依赖字典，缺省字段在下面各 lambda 中用 deps.get 取到 None
    """
    deps = build_import_graph(dependencies)
    config = deps.get("config") or load_import_config()

    # 用 (节点标识, 执行函数) 列表显式排列流程，方便对照每一步的输入输出
    steps = [
        # 第 1 步：入口校验，保存原文件到 data/日期/task_id/，决定 md/txt 直通还是 MinerU
        ("a_entry", lambda s: entry_node(s, config)),
        # 第 2 步：统一转 Markdown（MinerU 结果里的图片字节放进 metadata["image_bytes_map"]）
        ("b_doc_to_md", lambda s: doc_to_md_node(s, deps.get("mineru"))),
        # 第 3 步：图片 VL 摘要 + MinIO 上传 + 替换 Markdown 图片链接（未配置时自动跳过）
        ("c_md_img", lambda s: md_image_node(
            s, deps.get("vl_client"), deps.get("minio"),
            # image_enabled 未显式传入时，使用导入配置里的开关
            config.image_enabled if deps.get("image_enabled") is None else deps.get("image_enabled"),
        )),
        # 第 4 步：标题切分 → 长切 → 短合 → 元数据（注意该节点是 async def）
        ("d_split", lambda s: document_split_node(s, config)),
        # 第 5 步：旅游实体识别（LLM）+ 回填 chunk.entity_name + 实体向量化
        ("e_entity", lambda s: entity_recognition_node(s, deps.get("llm"), deps.get("embedding"))),
        # 第 6 步：向量化（默认批大小 4，适配 4GB 显存）
        ("f_embedding", lambda s: bge_embedding_node(
            s, deps.get("embedding"), deps.get("batch_size") or 4,
        )),
        # 第 7 步：写入 Milvus（按 file_title 幂等覆盖 kb_chunks，写入 kb_entities）
        ("g_milvus", lambda s: import_milvus_node(s, deps.get("milvus"))),
    ]

    node_ms: dict[str, float] = {}  # 记录每个节点耗时（毫秒），写入 state.metadata 便于排查性能
    try:
        for name, node in steps:
            state.current_node = name                 # 当前执行节点（失败时用于定位）
            add_running_task(state.task_id, name)     # 导入页节点进度：加入运行中列表
            started = time.perf_counter()
            state = await node(state)                 # 所有节点统一 async，必须 await
            node_ms[name] = round((time.perf_counter() - started) * 1000, 2)
            add_done_task(state.task_id, name)        # 导入页节点进度：移入已完成列表

        state.metadata["node_ms"] = node_ms
        state.status = "done"
        # 任务状态置为 completed，并把 to_result() 摘要存给 /api/status、/api/documents 使用
        update_task_status(state.task_id, "completed", result=state.to_result())
        return state
    except Exception as exc:
        # 任何节点失败：记录出错节点与原因，保证页面能看到明确错误信息
        state.status = "failed"
        state.error = f"{state.current_node}: {exc}"
        state.metadata["node_ms"] = node_ms
        logger.exception("导入管线执行失败 task_id=%s", getattr(state, "task_id", ""))
        update_task_status(state.task_id, TASK_STATUS_FAILED, error=state.error, result=state.to_result())
        raise

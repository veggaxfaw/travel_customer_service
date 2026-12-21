"""内存任务状态管理：导入页节点进度轮询 + 查询任务结果暂存。

每个 task_id（导入任务）或 session_id（对话任务）对应一条记录：
    status       : pending / processing / completed / failed
    done_list    : 已完成的节点中文名（用于页面步骤高亮）
    running_list : 正在运行的节点中文名
    result       : 导入摘要（文件信息、切片数、实体等）或查询结果
    error        : 失败原因（含出错节点名）

_NODE_CN 把内部节点标识（a_entry、b_doc_to_md…）翻译成页面展示的中文步骤名。
数据保存在进程内存中，重启后清空（文档/会话真实数据在 Milvus/MongoDB）。
"""
from __future__ import annotations

import time
from typing import Any

TASK_STATUS_PENDING = "pending"
TASK_STATUS_PROCESSING = "processing"
TASK_STATUS_COMPLETED = "completed"
TASK_STATUS_FAILED = "failed"

_NODE_CN = {
    "upload_file": "上传文件",
    "a_entry": "入口校验",
    "b_doc_to_md": "文档转 Markdown",
    "c_md_img": "图片理解与上传",
    "d_split": "文档切分",
    "e_entity": "旅游实体识别",
    "f_embedding": "向量化",
    "g_milvus": "写入 Milvus",
    "a_route": "意图理解与实体对齐",
    "b_search": "向量检索",
    "c_hyde": "HyDE 检索",
    "d_web": "联网搜索",
    "e_rrf": "多路融合",
    "f_rerank": "重排序",
    "g_answer": "生成答案",
    "h_handoff": "转接人工",
    "i_chitchat": "陪聊",
}

_tasks: dict[str, dict[str, Any]] = {}


def _ensure(task_id: str) -> dict[str, Any]:
    return _tasks.setdefault(
        task_id,
        {
            "task_id": task_id,
            "status": TASK_STATUS_PENDING,
            "done_list": [],
            "running_list": [],
            "result": {},
            "error": "",
            "created_at": time.time(),
            "updated_at": time.time(),
        },
    )


def to_cn(node_name: str) -> str:
    return _NODE_CN.get(node_name, node_name)


def add_running_task(task_id: str, node_name: str) -> None:
    task = _ensure(task_id)
    label = to_cn(node_name)
    if label not in task["running_list"]:
        task["running_list"].append(label)
    task["updated_at"] = time.time()


def add_done_task(task_id: str, node_name: str) -> None:
    task = _ensure(task_id)
    label = to_cn(node_name)
    if label in task["running_list"]:
        task["running_list"].remove(label)
    if label not in task["done_list"]:
        task["done_list"].append(label)
    task["updated_at"] = time.time()


def update_task_status(task_id: str, status: str, error: str = "", result: dict | None = None) -> None:
    task = _ensure(task_id)
    task["status"] = status
    if error:
        task["error"] = error
    if result is not None:
        task["result"] = result
    if status in {TASK_STATUS_COMPLETED, TASK_STATUS_FAILED}:
        task["running_list"] = []
    task["updated_at"] = time.time()


def get_task_status(task_id: str) -> str:
    return _ensure(task_id)["status"]


def get_done_task_list(task_id: str) -> list[str]:
    return list(_ensure(task_id)["done_list"])


def get_running_task_list(task_id: str) -> list[str]:
    return list(_ensure(task_id)["running_list"])


def set_task_result(task_id: str, key: str, value: Any) -> None:
    _ensure(task_id)["result"][key] = value


def get_task_result(task_id: str, key: str, default: Any = "") -> Any:
    return _ensure(task_id)["result"].get(key, default)


def get_task_progress(task_id: str) -> dict[str, Any]:
    task = _ensure(task_id)
    return {
        "task_id": task_id,
        "status": task["status"],
        "done_list": list(task["done_list"]),
        "running_list": list(task["running_list"]),
        "result": dict(task["result"]),
        "error": task["error"],
    }


def list_tasks() -> list[dict[str, Any]]:
    return [get_task_progress(tid) for tid in sorted(_tasks, key=lambda x: _tasks[x]["created_at"], reverse=True)]


def clear_task(task_id: str) -> None:
    _tasks.pop(task_id, None)


def clear_all_tasks() -> None:
    _tasks.clear()

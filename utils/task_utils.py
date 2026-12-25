"""内存任务状态管理：导入页节点进度轮询（带容量上限与 TTL 淘汰）。

每个 task_id（导入任务）对应一条记录：
    status       : pending / processing / completed / failed
    done_list    : 已完成的节点中文名（用于页面步骤高亮）
    running_list : 正在运行的节点中文名
    result       : 导入摘要（文件信息、切片数、实体等）
    error        : 失败原因（含出错节点名）

_NODE_CN 把内部节点标识（a_entry、b_doc_to_md…）翻译为页面展示的中文步骤名。

内存治理（一期）：
    - 使用 OrderedDict 保存记录，按最近写入顺序排列；
    - 超过 TASK_MAX_ENTRIES 时优先淘汰最旧的终态记录（completed/failed），其次最旧记录；
    - 终态记录超过 TASK_TTL_SECONDS 后在下一次读写时惰性清理；进行中任务不按 TTL 淘汰；
    - **读接口不再创建记录**：查询不存在的 task_id 返回 None/空值，避免被无效查询撑爆内存；
    - 聊天会话不再写入本存储（聊天进度通过 SSE 与历史接口提供）。
配置来自 .env（见 config/app_config.py）：TASK_MAX_ENTRIES / TASK_TTL_SECONDS。
"""
from __future__ import annotations

import threading
import time
from collections import OrderedDict
from typing import Any

from config.app_config import load_app_config

TASK_STATUS_PENDING = "pending"
TASK_STATUS_PROCESSING = "processing"
TASK_STATUS_COMPLETED = "completed"
TASK_STATUS_FAILED = "failed"
_TERMINAL_STATUSES = {TASK_STATUS_COMPLETED, TASK_STATUS_FAILED}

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


class TaskStore:
    """有界任务状态存储：OrderedDict + 线程锁 + 终态 TTL + 容量淘汰。"""

    def __init__(self) -> None:
        self._tasks: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._lock = threading.RLock()

    # ---------- 内部清理 ----------
    @staticmethod
    def _limits() -> tuple[int, int]:
        cfg = load_app_config()
        return max(1, cfg.task_max_entries), cfg.task_ttl_seconds

    @staticmethod
    def _is_expired(task: dict[str, Any], ttl_seconds: int, now: float) -> bool:
        if ttl_seconds <= 0 or task.get("status") not in _TERMINAL_STATUSES:
            return False
        return now - float(task.get("updated_at") or 0) > ttl_seconds

    def _purge_expired_locked(self, ttl_seconds: int, now: float) -> None:
        for tid in list(self._tasks.keys()):
            if self._is_expired(self._tasks[tid], ttl_seconds, now):
                self._tasks.pop(tid, None)

    def _trim_locked(self, max_entries: int) -> None:
        if len(self._tasks) <= max_entries:
            return
        overflow = len(self._tasks) - max_entries
        # 优先淘汰最旧的终态记录，保护进行中的任务
        for tid, task in list(self._tasks.items()):
            if overflow <= 0:
                break
            if task.get("status") in _TERMINAL_STATUSES:
                self._tasks.pop(tid, None)
                overflow -= 1
        # 仍然超限（都是进行中任务）：淘汰最旧记录
        while len(self._tasks) > max_entries:
            self._tasks.popitem(last=False)

    def _cleanup_locked(self) -> None:
        max_entries, ttl_seconds = self._limits()
        now = time.time()
        self._purge_expired_locked(ttl_seconds, now)
        self._trim_locked(max_entries)

    # ---------- 内部读写 ----------
    def _ensure(self, task_id: str) -> dict[str, Any]:
        with self._lock:
            self._cleanup_locked()
            task = self._tasks.get(task_id)
            if task is None:
                task = {
                    "task_id": task_id,
                    "status": TASK_STATUS_PENDING,
                    "done_list": [],
                    "running_list": [],
                    "result": {},
                    "error": "",
                    "created_at": time.time(),
                    "updated_at": time.time(),
                }
                self._tasks[task_id] = task
            else:
                self._tasks.move_to_end(task_id)
            self._cleanup_locked()
            return task

    def _peek(self, task_id: str) -> dict[str, Any] | None:
        with self._lock:
            self._cleanup_locked()
            task = self._tasks.get(task_id)
            if task is not None:
                self._tasks.move_to_end(task_id)
            return task

    # ---------- 公开 API ----------
    def to_cn(self, node_name: str) -> str:
        return _NODE_CN.get(node_name, node_name)

    def add_running_task(self, task_id: str, node_name: str) -> None:
        task = self._ensure(task_id)
        label = self.to_cn(node_name)
        with self._lock:
            if label not in task["running_list"]:
                task["running_list"].append(label)
            task["updated_at"] = time.time()
            self._tasks.move_to_end(task_id)

    def add_done_task(self, task_id: str, node_name: str) -> None:
        task = self._ensure(task_id)
        label = self.to_cn(node_name)
        with self._lock:
            if label in task["running_list"]:
                task["running_list"].remove(label)
            if label not in task["done_list"]:
                task["done_list"].append(label)
            task["updated_at"] = time.time()
            self._tasks.move_to_end(task_id)

    def update_task_status(self, task_id: str, status: str, error: str = "", result: dict | None = None) -> None:
        task = self._ensure(task_id)
        with self._lock:
            task["status"] = status
            if error:
                task["error"] = error
            if result is not None:
                task["result"] = result
            if status in _TERMINAL_STATUSES:
                task["running_list"] = []
            task["updated_at"] = time.time()
            self._tasks.move_to_end(task_id)

    def get_task_status(self, task_id: str) -> str | None:
        task = self._peek(task_id)
        return task["status"] if task else None

    def get_done_task_list(self, task_id: str) -> list[str]:
        task = self._peek(task_id)
        return list(task["done_list"]) if task else []

    def get_running_task_list(self, task_id: str) -> list[str]:
        task = self._peek(task_id)
        return list(task["running_list"]) if task else []

    def set_task_result(self, task_id: str, key: str, value: Any) -> None:
        task = self._ensure(task_id)
        with self._lock:
            task["result"][key] = value
            task["updated_at"] = time.time()
            self._tasks.move_to_end(task_id)

    def get_task_result(self, task_id: str, key: str, default: Any = "") -> Any:
        task = self._peek(task_id)
        if task is None:
            return default
        return task["result"].get(key, default)

    def get_task_progress(self, task_id: str) -> dict[str, Any] | None:
        task = self._peek(task_id)
        if task is None:
            return None
        with self._lock:
            return {
                "task_id": task_id,
                "status": task["status"],
                "done_list": list(task["done_list"]),
                "running_list": list(task["running_list"]),
                "result": dict(task["result"]),
                "error": task["error"],
            }

    def list_tasks(self) -> list[dict[str, Any]]:
        with self._lock:
            self._cleanup_locked()
            ordered = sorted(self._tasks.items(), key=lambda kv: kv[1].get("created_at", 0), reverse=True)
            items = []
            for tid, task in ordered:
                items.append({
                    "task_id": tid,
                    "status": task["status"],
                    "done_list": list(task["done_list"]),
                    "running_list": list(task["running_list"]),
                    "result": dict(task["result"]),
                    "error": task["error"],
                })
            return items

    def clear_task(self, task_id: str) -> None:
        with self._lock:
            self._tasks.pop(task_id, None)

    def clear_all_tasks(self) -> None:
        with self._lock:
            self._tasks.clear()

    def size(self) -> int:
        with self._lock:
            self._cleanup_locked()
            return len(self._tasks)


_store = TaskStore()


def to_cn(node_name: str) -> str:
    return _store.to_cn(node_name)


def add_running_task(task_id: str, node_name: str) -> None:
    _store.add_running_task(task_id, node_name)


def add_done_task(task_id: str, node_name: str) -> None:
    _store.add_done_task(task_id, node_name)


def update_task_status(task_id: str, status: str, error: str = "", result: dict | None = None) -> None:
    _store.update_task_status(task_id, status, error=error, result=result)


def get_task_status(task_id: str) -> str | None:
    return _store.get_task_status(task_id)


def get_done_task_list(task_id: str) -> list[str]:
    return _store.get_done_task_list(task_id)


def get_running_task_list(task_id: str) -> list[str]:
    return _store.get_running_task_list(task_id)


def set_task_result(task_id: str, key: str, value: Any) -> None:
    _store.set_task_result(task_id, key, value)


def get_task_result(task_id: str, key: str, default: Any = "") -> Any:
    return _store.get_task_result(task_id, key, default=default)


def get_task_progress(task_id: str) -> dict[str, Any] | None:
    return _store.get_task_progress(task_id)


def list_tasks() -> list[dict[str, Any]]:
    return _store.list_tasks()


def clear_task(task_id: str) -> None:
    _store.clear_task(task_id)


def clear_all_tasks() -> None:
    _store.clear_all_tasks()


def task_store_size() -> int:
    return _store.size()

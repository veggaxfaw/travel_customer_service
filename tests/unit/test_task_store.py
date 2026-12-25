"""task_utils 有界任务存储测试：容量上限、终态优先淘汰、TTL 清理、读不创建。"""
from __future__ import annotations

import time

import pytest

from config.app_config import load_app_config
import utils.task_utils as task_utils
from utils.task_utils import (
    TASK_STATUS_COMPLETED,
    TASK_STATUS_FAILED,
    TASK_STATUS_PROCESSING,
    clear_all_tasks,
    get_done_task_list,
    get_running_task_list,
    get_task_progress,
    get_task_result,
    get_task_status,
    task_store_size,
    update_task_status,
)


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    clear_all_tasks()
    load_app_config.cache_clear()
    yield
    clear_all_tasks()
    load_app_config.cache_clear()


def test_read_interfaces_do_not_create_entries():
    assert get_task_progress("missing") is None
    assert get_task_status("missing") is None
    assert get_done_task_list("missing") == []
    assert get_running_task_list("missing") == []
    assert get_task_result("missing", "answer", default="x") == "x"
    assert task_store_size() == 0


def test_capacity_evicts_oldest_terminal_before_processing(monkeypatch):
    monkeypatch.setenv("TASK_MAX_ENTRIES", "3")
    monkeypatch.setenv("TASK_TTL_SECONDS", "3600")
    load_app_config.cache_clear()
    update_task_status("a", TASK_STATUS_COMPLETED)
    update_task_status("b", TASK_STATUS_FAILED)
    update_task_status("c", TASK_STATUS_COMPLETED)
    # 第 4 个是进行中任务：应淘汰最旧的终态 a，保留进行中任务
    update_task_status("d", TASK_STATUS_PROCESSING)
    assert task_store_size() == 3
    assert get_task_status("a") is None
    assert get_task_status("b") == TASK_STATUS_FAILED
    assert get_task_status("c") == TASK_STATUS_COMPLETED
    assert get_task_status("d") == TASK_STATUS_PROCESSING
    # 再写入一个终态任务：淘汰剩余终态中最旧的 b
    update_task_status("e", TASK_STATUS_COMPLETED)
    assert task_store_size() == 3
    assert get_task_status("b") is None
    assert get_task_status("d") == TASK_STATUS_PROCESSING
    assert get_task_status("e") == TASK_STATUS_COMPLETED


def test_ttl_expires_terminal_task_but_not_processing(monkeypatch):
    monkeypatch.setenv("TASK_MAX_ENTRIES", "10")
    monkeypatch.setenv("TASK_TTL_SECONDS", "60")
    load_app_config.cache_clear()
    update_task_status("done-old", TASK_STATUS_COMPLETED)
    update_task_status("run-old", TASK_STATUS_PROCESSING)
    old = time.time() - 3600
    task_utils._store._tasks["done-old"]["updated_at"] = old
    task_utils._store._tasks["run-old"]["updated_at"] = old
    assert task_store_size() == 1
    assert get_task_status("done-old") is None
    assert get_task_status("run-old") == TASK_STATUS_PROCESSING


def test_result_and_progress_written_only_on_write_calls():
    task_utils.set_task_result("t1", "answer", "hello")
    assert get_task_progress("t1")["result"]["answer"] == "hello"
    assert get_task_progress("t1")["status"] == "pending"
    update_task_status("t1", TASK_STATUS_COMPLETED)
    task_utils.add_done_task("t1", "g_answer")
    assert get_task_result("t1", "answer") == "hello"
    assert get_task_progress("t1")["done_list"] == ["生成答案"]
    clear_all_tasks()
    assert task_store_size() == 0

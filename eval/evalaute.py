"""RAGAS 评估脚本：运行项目 RAG 管线获取 answer/contexts，再用百炼裁判模型计算五项指标。

流程：
    1. 读取 eval/eval_doc/test.csv（question / ground_truth）；
    2. 逐条调用项目现有 RAG 查询管线（processor.query_processor.main_graph.run_query），
       得到 answer 与重排后的 contexts；
    3. 使用 .env 中百炼 OpenAI 兼容接口配置与裁判模型（默认 qwen4-max）及向量模型
       （默认 text-embedding-v4）计算 RAGAS 指标：
       Faithfulness / Answer Relevancy / Answer Correctness / Context Precision / Context Recall；
    4. None / NaN / 异常 / 非数值的指标统一记为 0，并裁剪到 [0, 1]；
    5. 结果写入 eval/eval_doc/test_result.csv（UTF-8 BOM）。

运行：
    python eval/evalaute.py
"""
from __future__ import annotations

import asyncio
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

# 允许直接 `python eval/evalaute.py` 运行：把项目根目录加入 sys.path，再导入项目模块
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dotenv import load_dotenv

load_dotenv(ROOT_DIR / ".env")

from openai import AsyncOpenAI
from ragas.embeddings import OpenAIEmbeddings
from ragas.llms import llm_factory
from ragas.metrics.collections import (
    AnswerCorrectness,
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    Faithfulness,
)

from config.lm_config import load_lm_config
from processor.query_processor.main_graph import run_query
from processor.query_processor.state import QueryState
from web.api.dependencies import build_dependencies

EVAL_DIR = ROOT_DIR / "eval"
INPUT_CSV = EVAL_DIR / "eval_doc" / "test.csv"
OUTPUT_CSV = EVAL_DIR / "eval_doc" / "test_result.csv"

# 裁判模型（百炼 API，OpenAI 兼容）与向量模型配置
JUDGE_MODEL = os.getenv("RAGAS_JUDGE_MODEL", "qwen4-max")
JUDGE_EMBEDDING_MODEL = os.getenv(
    "RAGAS_EMBEDDING_MODEL", os.getenv("EMBEDDING_MODEL", "text-embedding-v4")
)
JUDGE_MAX_TOKENS = int(os.getenv("RAGAS_JUDGE_MAX_TOKENS", "4096"))
RAGAS_MAX_CONCURRENCY = max(1, int(os.getenv("RAGAS_MAX_CONCURRENCY", "4")))
RAG_TIMEOUT = float(os.getenv("RAG_EVAL_TIMEOUT", "180"))

RESULT_COLUMNS = [
    "question",
    "ground_truth",
    "answer",
    "contexts",
    "Faithfulness",
    "Answer Relevancy",
    "Answer Correctness",
    "Context Precision",
    "Context Recall",
]
METRIC_NAMES = RESULT_COLUMNS[4:]


def load_dataset() -> list[dict[str, str]]:
    """读取测试集（兼容 UTF-8 BOM），只保留 question 非空的样本。"""
    rows: list[dict[str, str]] = []
    with open(INPUT_CSV, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            question = (row.get("question") or "").strip()
            ground_truth = (row.get("ground_truth") or "").strip()
            if question:
                rows.append({"question": question, "ground_truth": ground_truth})
    return rows


async def run_rag(deps: dict, question: str, index: int) -> tuple[str, list[str]]:
    """运行 RAG 查询管线，返回 (answer, contexts)。

    contexts 取自重排后的最终候选（本地切片 + 联网结果）。
    管线异常或超时时不中断整体评估，返回空答案与空上下文（后续指标按 0 处理）。
    """
    state = QueryState.from_request({"query": question, "request_id": f"ragas-eval-{index}"})
    try:
        result = await asyncio.wait_for(run_query(state, deps), timeout=RAG_TIMEOUT)
    except Exception as exc:
        print(f"  [RAG] 查询失败，answer/contexts 记为空：{type(exc).__name__}: {exc}")
        return "", []

    answer = (result.answer or "").strip()
    contexts: list[str] = []
    for row in result.reranked_results or []:
        content = str(row.get("content") or row.get("snippet") or "").strip()
        if content:
            contexts.append(content)
    return answer, contexts


def clean_score(value) -> float:
    """把指标值规范为 [0, 1] 浮点数；None / NaN / 无穷 / 非数值统一记为 0。"""
    if value is None:
        return 0.0
    try:
        score = float(value)
    except (TypeError, ValueError):
        return 0.0
    if math.isnan(score) or math.isinf(score):
        return 0.0
    score = min(1.0, max(0.0, score))
    return round(score, 4)


def build_metrics(llm, embeddings) -> dict:
    """构造五项 RAGAS 指标实例。"""
    return {
        "Faithfulness": Faithfulness(llm=llm),
        "Answer Relevancy": AnswerRelevancy(llm=llm, embeddings=embeddings),
        "Answer Correctness": AnswerCorrectness(llm=llm, embeddings=embeddings),
        "Context Precision": ContextPrecision(llm=llm),
        "Context Recall": ContextRecall(llm=llm),
    }


async def _run_metric(semaphore: asyncio.Semaphore, name: str, factory) -> tuple[str, float]:
    """在并发限制下执行单个指标，失败或无效值统一降级为 0。"""
    if factory is None:
        return name, 0.0
    async with semaphore:
        try:
            result = await factory()
            value = getattr(result, "value", result)
            return name, clean_score(value)
        except Exception as exc:
            print(f"  [RAGAS] {name} 计算失败，记为 0：{type(exc).__name__}: {exc}")
            return name, 0.0


async def score_sample(
    metrics: dict,
    semaphore: asyncio.Semaphore,
    question: str,
    ground_truth: str,
    answer: str,
    contexts: list[str],
) -> dict[str, float]:
    """对一个样本并发计算五项指标（按各指标 RAGAS API 所需参数传参）。"""
    jobs = [
        (
            "Faithfulness",
            (lambda: metrics["Faithfulness"].ascore(
                user_input=question, response=answer, retrieved_contexts=contexts
            )) if (answer and contexts) else None,
        ),
        (
            "Answer Relevancy",
            (lambda: metrics["Answer Relevancy"].ascore(
                user_input=question, response=answer
            )) if answer else None,
        ),
        (
            "Answer Correctness",
            (lambda: metrics["Answer Correctness"].ascore(
                user_input=question, response=answer, reference=ground_truth
            )) if (answer and ground_truth) else None,
        ),
        (
            "Context Precision",
            (lambda: metrics["Context Precision"].ascore(
                user_input=question, reference=ground_truth, retrieved_contexts=contexts
            )) if (contexts and ground_truth) else None,
        ),
        (
            "Context Recall",
            (lambda: metrics["Context Recall"].ascore(
                user_input=question, retrieved_contexts=contexts, reference=ground_truth
            )) if (contexts and ground_truth) else None,
        ),
    ]
    results = await asyncio.gather(
        *[_run_metric(semaphore, name, factory) for name, factory in jobs]
    )
    return {name: score for name, score in results}


def write_results(records: list[dict], scores_list: list[dict[str, float]]) -> None:
    """写出 test_result.csv（UTF-8 BOM）；contexts 以 JSON 数组字符串保存。

    先写同目录临时文件再原子替换，避免文件被编辑器占用时直接截断旧结果。
    """
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    tmp_csv = OUTPUT_CSV.with_name(OUTPUT_CSV.name + ".tmp")
    with open(tmp_csv, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(RESULT_COLUMNS)
        for record, scores in zip(records, scores_list):
            writer.writerow([
                record["question"],
                record["ground_truth"],
                record["answer"],
                json.dumps(record["contexts"], ensure_ascii=False),
                *[clean_score(scores.get(name)) for name in METRIC_NAMES],
            ])
    try:
        os.replace(tmp_csv, OUTPUT_CSV)
    except PermissionError as exc:
        print(f"[WARN] 无法覆盖 {OUTPUT_CSV}（文件可能被其他程序占用）：{exc}")
        print(f"[WARN] 评估结果已保存到临时文件：{tmp_csv}")
        raise


def build_judge_components():
    """基于 .env 的百炼配置构造裁判 LLM 与向量模型。"""
    lm_config = load_lm_config()
    api_key = lm_config.api_key or os.getenv("OPENAI_API_KEY", "")
    base_url = lm_config.base_url or os.getenv("OPENAI_API_BASE", "")
    if not api_key or "xxxx" in api_key.lower():
        raise RuntimeError("OPENAI_API_KEY 未配置，无法调用百炼裁判模型")
    client = AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=180)
    llm = llm_factory(JUDGE_MODEL, client=client, max_tokens=JUDGE_MAX_TOKENS)
    embeddings = OpenAIEmbeddings(client=client, model=JUDGE_EMBEDDING_MODEL)
    return llm, embeddings


async def main() -> None:
    started = time.perf_counter()
    dataset = load_dataset()
    if not dataset:
        raise SystemExit(f"测试集为空或不存在：{INPUT_CSV}")
    print(f"读取测试集 {len(dataset)} 条：{INPUT_CSV}")

    # ---------- 1. 运行 RAG 管线，获取 answer / contexts ----------
    deps = build_dependencies()
    # 评估不写入会话历史，避免污染 MongoDB
    deps["history_store"] = None
    # RAGAS 测试题均为明确的单考点问题，不走“实体歧义澄清反问”分支：
    # 关闭实体对齐（kb_milvus=None），让问题直接进入完整的混合检索 → HyDE → RRF → 重排 → 生成链路
    deps["kb_milvus"] = None
    records: list[dict] = []
    for index, item in enumerate(dataset, start=1):
        print(f"[RAG {index}/{len(dataset)}] {item['question']}")
        answer, contexts = await run_rag(deps, item["question"], index)
        records.append({**item, "answer": answer, "contexts": contexts})
        print(f"    answer_len={len(answer)} contexts={len(contexts)}")

    # ---------- 2. 构造 RAGAS 裁判模型与指标 ----------
    print(f"\n初始化 RAGAS：judge={JUDGE_MODEL}, embeddings={JUDGE_EMBEDDING_MODEL}")
    llm, embeddings = build_judge_components()
    metrics = build_metrics(llm, embeddings)
    semaphore = asyncio.Semaphore(RAGAS_MAX_CONCURRENCY)

    # ---------- 3. 逐样本评估五项指标（受并发信号量限制） ----------
    print(f"开始评估 {len(records)} 条样本（并发上限 {RAGAS_MAX_CONCURRENCY}）...")
    scores_list = await asyncio.gather(*[
        score_sample(
            metrics, semaphore,
            record["question"], record["ground_truth"], record["answer"], record["contexts"],
        )
        for record in records
    ])

    # ---------- 4. 保存结果 ----------
    write_results(records, scores_list)
    print(f"\n结果已保存：{OUTPUT_CSV}")

    print("\n指标均值：")
    for name in METRIC_NAMES:
        avg = sum(scores.get(name, 0.0) for scores in scores_list) / len(scores_list)
        print(f"  {name}: {avg:.4f}")
    print(f"总耗时：{time.perf_counter() - started:.1f}s")


if __name__ == "__main__":
    asyncio.run(main())

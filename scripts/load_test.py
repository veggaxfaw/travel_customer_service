"""旅游智能客服系统压测脚本（asyncio + httpx，无需额外依赖）。

特点：
    - 每个并发 worker 使用独立 httpx.Client，因而拥有独立的匿名用户 Cookie 和会话；
    - 支持 4 种压测模式：
        chat         POST /api/chat（非流式，默认复用会话模拟多轮）
        chat-stream  POST /api/chat(stream=true) + GET /api/stream/{sid}，统计到 final 事件的整轮耗时
        kb-search    POST /api/kb/search（需要管理员 X-API-Key，自动读 .env 的 ADMIN_API_KEY）
        healthz      GET /healthz（纯连通性/框架基线）
    - 支持按总请求数（--total）或按时长（--duration 秒）压测、并发数、爬坡（--ramp）、预热（--warmup）
    - 输出 QPS、成功率、平均/P50/P90/P95/P99/MAX 延迟、意图分布、拒答数、错误分布，可保存 JSON 结果

用法示例（先启动服务：uvicorn main:app --host 0.0.0.0 --port 8000）：
    # 1) 客服问答非流式，20 并发共 200 次请求
    python scripts/load_test.py --mode chat -c 20 -n 200

    # 2) 真实前端同款 SSE 流式，10 并发持续 60 秒
    python scripts/load_test.py --mode chat-stream -c 10 -d 60

    # 3) 检索调试接口（需管理员 Key，默认读取 .env 的 ADMIN_API_KEY）
    python scripts/load_test.py --mode kb-search -c 10 -n 100

    # 4) 指定问题与自定义输出文件
    python scripts/load_test.py --mode chat -c 5 -n 20 --query "西湖景区需要提前预约吗？" --output data/load_result.json

注意：
    - 压测 chat 会真实调用 LLM / 向量检索 / Web 搜索，产生费用，建议先用小并发确认服务和依赖连通；
    - 默认问题不含“转人工/投诉”，避免在 MongoDB 里生成大量工单；需要测转人工时用 --query 指定；
    - chat 模式默认每个 worker 复用一个会话（多轮），加 --new-session 时每次请求新建会话；
    - chat-stream 模式每次请求都会新建会话（SSE 队列按 session_id 隔离，避免互相覆盖）。
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import httpx
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DEFAULT_QUERIES = [
    "西湖景区需要提前预约吗？",
    "雷峰塔门票多少钱？",
    "去三亚玩几天比较合适？",
    "成都有什么必吃的美食？",
    "酒店退改签政策是怎样的？",
    "你好呀",
    "谢谢你的帮助",
]


@dataclass
class Sample:
    ok: bool
    latency: float
    status: int = 0
    error: str = ""
    intent: str = ""
    refused: bool = False
    answer_len: int = 0


@dataclass
class Stats:
    samples: list[Sample] = field(default_factory=list)
    fatal_errors: list[str] = field(default_factory=list)


def _percentile(sorted_values: list[float], ratio: float) -> float:
    if not sorted_values:
        return 0.0
    pos = (len(sorted_values) - 1) * ratio
    low = math.floor(pos)
    high = math.ceil(pos)
    if low == high:
        return sorted_values[low]
    return sorted_values[low] + (sorted_values[high] - sorted_values[low]) * (pos - low)


def load_queries(args: argparse.Namespace) -> list[str]:
    queries: list[str] = []
    if args.queries_file:
        path = Path(args.queries_file)
        queries.extend(
            line.strip() for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        )
    for item in args.query or []:
        for part in item.split("|"):
            if part.strip():
                queries.append(part.strip())
    return queries or list(DEFAULT_QUERIES)


class Worker:
    def __init__(self, wid: int, args: argparse.Namespace, queries: list[str]):
        self.wid = wid
        self.args = args
        self.queries = queries
        # 只有 kb-search 需要管理员 Key；chat/chat-stream 走匿名用户 Cookie，
        # 避免带上管理员 Key 导致身份变成 admin 而 Cookie 未签发、SSE 校验失败
        self.headers = {}
        if args.mode == "kb-search" and getattr(args, "api_key", ""):
            self.headers = {"X-API-Key": args.api_key}
        self.session_id = ""
        self.client = httpx.AsyncClient(
            base_url=args.base_url,
            timeout=httpx.Timeout(args.timeout, connect=min(args.timeout, 10.0)),
            limits=httpx.Limits(max_connections=8, max_keepalive_connections=8),
            follow_redirects=False,
        )

    async def aclose(self) -> None:
        await self.client.aclose()

    async def prepare(self) -> None:
        if self.args.mode in {"chat", "chat-stream"}:
            # 首次访问让后端签发匿名用户 Cookie（AUTH_ENABLED=false 时也兼容）
            resp = await self.client.get("/api/auth/me", headers=self.headers)
            resp.raise_for_status()
            if self.args.mode == "chat" and not self.args.new_session:
                self.session_id = await self.create_session()

    async def create_session(self) -> str:
        resp = await self.client.post("/api/sessions", headers=self.headers)
        resp.raise_for_status()
        return str(resp.json().get("session_id") or "")

    async def request_one(self, query: str) -> Sample:
        mode = self.args.mode
        t0 = time.perf_counter()
        try:
            if mode == "healthz":
                resp = await self.client.get("/healthz")
                elapsed = time.perf_counter() - t0
                if resp.status_code == 200:
                    return Sample(True, elapsed, resp.status_code)
                return Sample(False, elapsed, resp.status_code, error=f"HTTP {resp.status_code}: {resp.text[:120]}")
            if mode == "kb-search":
                resp = await self.client.post(
                    "/api/kb/search",
                    json={"query": query, "top_k": self.args.top_k},
                    headers=self.headers,
                )
                elapsed = time.perf_counter() - t0
                if resp.status_code != 200:
                    return Sample(False, elapsed, resp.status_code, error=f"HTTP {resp.status_code}: {resp.text[:120]}")
                data = resp.json()
                return Sample(True, elapsed, resp.status_code, answer_len=len(data.get("items") or []))
            if mode == "chat":
                sid = self.session_id
                if self.args.new_session:
                    sid = await self.create_session()
                resp = await self.client.post(
                    "/api/chat",
                    json={"query": query, "session_id": sid, "stream": False},
                    headers=self.headers,
                )
                elapsed = time.perf_counter() - t0
                if resp.status_code != 200:
                    return Sample(False, elapsed, resp.status_code, error=f"HTTP {resp.status_code}: {resp.text[:120]}")
                try:
                    data = resp.json()
                except Exception as exc:
                    return Sample(False, elapsed, resp.status_code, error=f"非 JSON 响应: {exc}")
                if data.get("status") == "failed" or data.get("error"):
                    return Sample(False, elapsed, resp.status_code, error=str(data.get("error") or "status=failed")[:200])
                return Sample(
                    True, elapsed, resp.status_code,
                    intent=str(data.get("intent") or ""),
                    refused=bool(data.get("refused")),
                    answer_len=len(data.get("answer") or ""),
                )
            if mode == "chat-stream":
                sid = await self.create_session()
                resp = await self.client.post(
                    "/api/chat",
                    json={"query": query, "session_id": sid, "stream": True},
                    headers=self.headers,
                )
                if resp.status_code != 200:
                    elapsed = time.perf_counter() - t0
                    return Sample(False, elapsed, resp.status_code, error=f"HTTP {resp.status_code}: {resp.text[:120]}")
                sid = str(resp.json().get("session_id") or sid)
                final = await self._consume_stream(sid)
                elapsed = time.perf_counter() - t0
                if final is None:
                    return Sample(False, elapsed, 200, error="未收到 final 事件")
                if final.get("status") == "failed":
                    return Sample(False, elapsed, 200, error=str(final.get("error") or "status=failed")[:200])
                return Sample(
                    True, elapsed, 200,
                    intent=str(final.get("intent") or ""),
                    refused=bool(final.get("refused")),
                    answer_len=len(final.get("answer") or ""),
                )
            return Sample(False, 0.0, error=f"未知模式: {mode}")
        except httpx.TimeoutException:
            return Sample(False, time.perf_counter() - t0, error=f"timeout>{self.args.timeout}s")
        except Exception as exc:  # 网络/解析等异常，记录并继续
            return Sample(False, time.perf_counter() - t0, error=f"{type(exc).__name__}: {exc}"[:200])

    async def _consume_stream(self, sid: str) -> dict | None:
        async def _read() -> dict | None:
            event = ""
            async with self.client.stream("GET", f"/api/stream/{sid}", headers=self.headers) as resp:
                if resp.status_code != 200:
                    return None
                async for line in resp.aiter_lines():
                    if line.startswith("event:"):
                        event = line.split(":", 1)[1].strip()
                    elif line.startswith("data:") and event == "final":
                        try:
                            return json.loads(line[5:].strip())
                        except Exception:
                            return None
            return None

        try:
            return await asyncio.wait_for(_read(), timeout=self.args.timeout)
        except (asyncio.TimeoutError, httpx.TimeoutException):
            return None


async def worker_loop(
    wid: int,
    args: argparse.Namespace,
    queries: list[str],
    stats: Stats,
    deadline: float | None,
    count: int | None,
) -> None:
    worker = Worker(wid, args, queries)
    try:
        await worker.prepare()
        if args.ramp > 0 and args.concurrency > 1:
            await asyncio.sleep(args.ramp * wid / (args.concurrency - 1))
        done = 0
        while True:
            if deadline is not None and time.perf_counter() >= deadline:
                break
            if count is not None and done >= count:
                break
            query = queries[(wid + done) % len(queries)]
            sample = await worker.request_one(query)
            stats.samples.append(sample)
            done += 1
    except Exception as exc:  # prepare 失败：服务未启动、连接被拒绝等
        stats.fatal_errors.append(f"worker-{wid}: {type(exc).__name__}: {exc}"[:300])
    finally:
        await worker.aclose()


async def run_warmup(args: argparse.Namespace, queries: list[str]) -> None:
    if args.warmup <= 0:
        return
    print(f"== 预热 {args.warmup} 次（不计入统计）==", flush=True)
    worker = Worker(0, args, queries)
    try:
        await worker.prepare()
        for i in range(args.warmup):
            sample = await worker.request_one(queries[i % len(queries)])
            print(f"  warmup {i + 1}/{args.warmup}: ok={sample.ok} {sample.latency * 1000:.0f}ms {sample.error}", flush=True)
        if worker.session_id:
            print(f"  warmup session: {worker.session_id}", flush=True)
    except Exception as exc:
        print(f"  预热失败: {type(exc).__name__}: {exc}", flush=True)
    finally:
        await worker.aclose()


async def progress_printer(stats: Stats, interval: float, stop_event: asyncio.Event) -> None:
    last_n = 0
    last_t = time.perf_counter()
    while not stop_event.is_set():
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=interval)
            return
        except asyncio.TimeoutError:
            pass
        n = len(stats.samples)
        now = time.perf_counter()
        recent = n - last_n
        rate = recent / max(now - last_t, 1e-6)
        failed = sum(1 for s in stats.samples if not s.ok)
        print(f"[进度] 完成 {n} | 成功 {n - failed} | 失败 {failed} | 最近吞吐 {rate:.2f} req/s", flush=True)
        last_n, last_t = n, now


def build_summary(args: argparse.Namespace, stats: Stats, elapsed: float) -> dict:
    samples = stats.samples
    total = len(samples)
    ok_samples = [s for s in samples if s.ok]
    ok = len(ok_samples)
    failed = total - ok
    latencies = sorted(s.latency for s in samples)
    lat_ms = {
        "avg": round(sum(latencies) / len(latencies) * 1000, 1) if latencies else 0.0,
        "p50": round(_percentile(latencies, 0.50) * 1000, 1),
        "p90": round(_percentile(latencies, 0.90) * 1000, 1),
        "p95": round(_percentile(latencies, 0.95) * 1000, 1),
        "p99": round(_percentile(latencies, 0.99) * 1000, 1),
        "max": round((latencies[-1] if latencies else 0.0) * 1000, 1),
        "min": round((latencies[0] if latencies else 0.0) * 1000, 1),
    }
    intents = Counter(s.intent for s in ok_samples if s.intent)
    errors = Counter(
        f"status={s.status} {s.error}".strip() for s in samples if not s.ok
    )
    answer_lens = [s.answer_len for s in ok_samples if s.answer_len]
    return {
        "base_url": args.base_url,
        "mode": args.mode,
        "concurrency": args.concurrency,
        "total_requests": total,
        "completed_requests": ok,
        "failed_requests": failed,
        "success_rate": round(ok / total * 100, 2) if total else 0.0,
        "elapsed_seconds": round(elapsed, 2),
        "qps": round(total / elapsed, 2) if elapsed > 0 and total else 0.0,
        "latency_ms": lat_ms,
        "refused_count": sum(1 for s in ok_samples if s.refused),
        "intent_distribution": dict(intents),
        "avg_answer_length": round(sum(answer_lens) / len(answer_lens), 1) if answer_lens else 0,
        "error_distribution": dict(errors.most_common(20)),
        "fatal_errors": stats.fatal_errors[:10],
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def print_summary(summary: dict) -> None:
    mode_label = {
        "chat": "POST /api/chat（非流式）",
        "chat-stream": "POST /api/chat + GET /api/stream（SSE 流式）",
        "kb-search": "POST /api/kb/search",
        "healthz": "GET /healthz",
    }.get(summary["mode"], summary["mode"])
    lat = summary["latency_ms"]
    print("\n==================== 压测结果 ====================")
    print(f"目标      : {summary['base_url']}  {mode_label}")
    print(f"并发 / 请求: {summary['concurrency']} 并发，共 {summary['total_requests']} 次请求，耗时 {summary['elapsed_seconds']}s")
    print(f"成功 / 失败: {summary['completed_requests']} / {summary['failed_requests']}  成功率 {summary['success_rate']}%")
    print(f"吞吐量    : {summary['qps']} req/s")
    print(f"延迟(ms)  : min {lat['min']} | avg {lat['avg']} | P50 {lat['p50']} | P90 {lat['p90']} | P95 {lat['p95']} | P99 {lat['p99']} | max {lat['max']}")
    if summary["intent_distribution"]:
        print(f"意图分布  : {summary['intent_distribution']}")
        print(f"拒答次数  : {summary['refused_count']}  平均答案长度: {summary['avg_answer_length']}")
    if summary["error_distribution"]:
        print("错误分布  :")
        for err, cnt in summary["error_distribution"].items():
            print(f"  [{cnt}x] {err}")
    if summary["fatal_errors"]:
        print("初始化错误（服务/依赖可能不可用）:")
        for err in summary["fatal_errors"]:
            print(f"  - {err}")
    print("===================================================")


async def run(args: argparse.Namespace) -> None:
    queries = load_queries(args)
    args.base_url = args.base_url.rstrip("/")

    print(f"压测目标 : {args.base_url}  模式: {args.mode}")
    print(f"并发 {args.concurrency} | 问题 {len(queries)} 条 | 超时 {args.timeout}s | 预热 {args.warmup}")
    if args.mode == "chat":
        print("会话模式 : " + ("每次请求新建会话" if args.new_session else "每个并发用户复用一个会话（多轮）"))
    if args.mode == "kb-search" and not args.api_key:
        print("提示: 未设置 ADMIN_API_KEY 或 --api-key，检索调试接口可能返回 401")

    await run_warmup(args, queries)

    stats = Stats()
    duration_mode = args.duration > 0
    concurrency = args.concurrency
    counts: list[int | None] | None = None
    deadline: float | None = None
    if duration_mode:
        deadline = time.perf_counter() + args.duration
    else:
        per_base, extra = divmod(args.total, concurrency)
        counts = [per_base + (1 if i < extra else 0) for i in range(concurrency)]

    stop_event = asyncio.Event()
    progress_task = asyncio.create_task(progress_printer(stats, args.progress_interval, stop_event))
    started = time.perf_counter()
    try:
        await asyncio.gather(*(
            worker_loop(i, args, queries, stats, deadline, None if counts is None else counts[i])
            for i in range(concurrency)
        ))
    finally:
        elapsed = time.perf_counter() - started
        stop_event.set()
        await progress_task

    summary = build_summary(args, stats, elapsed)
    print_summary(summary)
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"结果已保存到 {output_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="旅游智能客服系统压测脚本（asyncio + httpx）")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="服务地址，默认 http://127.0.0.1:8000")
    parser.add_argument(
        "--mode", choices=["chat", "chat-stream", "kb-search", "healthz"], default="chat",
        help="压测接口：chat 非流式对话(默认) / chat-stream SSE 流式 / kb-search 检索调试 / healthz 健康检查",
    )
    parser.add_argument("-c", "--concurrency", type=int, default=10, help="并发数，默认 10")
    parser.add_argument("-n", "--total", type=int, default=100, help="总请求数（--duration=0 时生效），默认 100")
    parser.add_argument("-d", "--duration", type=float, default=0, help="压测时长（秒），>0 时忽略 --total")
    parser.add_argument("--ramp", type=float, default=0, help="爬坡时间（秒），在此时间内逐步启动全部并发，默认 0")
    parser.add_argument("--timeout", type=float, default=120, help="单请求超时（秒），默认 120")
    parser.add_argument("--warmup", type=int, default=2, help="预热请求数（不计入统计），默认 2，0 表示关闭")
    parser.add_argument("--query", action="append", help="自定义问题，可重复传或使用 | 分隔多个问题")
    parser.add_argument("--queries-file", default="", help="从文件读取问题（每行一条，# 开头忽略）")
    parser.add_argument("--top-k", type=int, default=5, help="kb-search 模式的 top_k，默认 5")
    parser.add_argument("--api-key", default=(os.getenv("ADMIN_API_KEY") or "").strip(),
                        help="管理员 X-API-Key（kb-search 模式需要），默认读取 .env 的 ADMIN_API_KEY")
    parser.add_argument("--new-session", action="store_true", help="chat 模式每次请求新建会话（默认每 worker 复用一个）")
    parser.add_argument("--progress-interval", type=float, default=5, help="进度打印间隔（秒），默认 5")
    parser.add_argument("--output", default="", help="将统计结果保存为 JSON 文件")
    return parser


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    args = build_parser().parse_args()
    if args.concurrency < 1:
        print("--concurrency 必须 >= 1")
        return 2
    if args.duration <= 0 and args.total < 1:
        print("--total 必须 >= 1（或使用 --duration）")
        return 2
    try:
        asyncio.run(run(args))
    except KeyboardInterrupt:
        print("\n已手动中断压测")
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

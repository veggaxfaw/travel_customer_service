"""Locust 并发梯度压测脚本：按并发档位依次压测，解析统计并自动寻找性能拐点。

原理：
    固定压测时长，把并发数从低到高逐档提高（思考时间设为 0，闭式压测），
    每档用 Locust headless 跑一次并导出 CSV，提取目标接口的 RPS / P50 / P90 / P95 / P99 / 错误率；
    然后：
      1) 吞吐拐点（Kneedle）：对 (并发数, RPS) 归一化后计算到首尾连线的距离，距离最大处即吞吐开始饱和的拐点；
      2) 延迟/错误拐点：P95 相对上一档涨幅 ≥ 50% 或错误率 > 1% 的档位；
      3) 输出逐档对比表（含边际吞吐增益 ΔRPS、RPS/并发、P95 倍数），并生成 report.md / summary.json / results.csv。

用法：
    # 检索接口（快，无 LLM，适合测检索链路容量）
    python scripts/locust_sweep.py --profile search --levels 1,2,4,8,16,32,64 --duration 15

    # 问答接口（非流式，闭式压测，会真实调用 LLM）
    python scripts/locust_sweep.py --profile chat --stream-weight 0 --levels 1,4,8,12,16 --duration 35

输出默认在 data/locust/sweep_<profile>/ 下。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TARGETS = {
    "search": "/api/kb/search [管理员]",
    "chat": "/api/chat [非流式]",
}


def locust_base_cmd() -> list[str]:
    exe = Path(sys.executable).parent / ("locust.exe" if os.name == "nt" else "locust")
    if exe.exists():
        return [str(exe)]
    return [sys.executable, "-m", "locust"]


def run_one_level(args: argparse.Namespace, level: int, out_dir: Path) -> dict | None:
    csv_prefix = out_dir / f"c{level}"
    log_path = out_dir / f"c{level}.log"
    spawn_rate = max(1.0, min(float(level), max(1.0, level / 2.0)))
    cmd = locust_base_cmd() + [
        "-f", "locustfile.py",
        "--headless",
        "-u", str(level),
        "-r", f"{spawn_rate:g}",
        "-t", f"{args.duration}s",
        "--host", args.host,
        "--only-summary",
        "--csv", str(csv_prefix),
    ]
    env = os.environ.copy()
    env.update({
        "LOCUST_PROFILE": args.profile,
        "LOCUST_WAIT_MIN": "0",
        "LOCUST_WAIT_MAX": "0",
        "LOCUST_STREAM_TASK_WEIGHT": str(args.stream_weight),
        "LOCUST_TIMEOUT": str(args.timeout),
        "PYTHONIOENCODING": "utf-8",
    })
    started = time.time()
    proc = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    elapsed = time.time() - started
    log_path.write_text((proc.stdout or "") + "\n" + (proc.stderr or ""), encoding="utf-8")
    if proc.returncode != 0:
        print(f"  [并发 {level}] Locust 退出码 {proc.returncode}，详见 {log_path}", flush=True)
        return None
    stats_path = Path(f"{csv_prefix}_stats.csv")
    if not stats_path.is_file():
        print(f"  [并发 {level}] 未找到统计文件 {stats_path}", flush=True)
        return None
    with stats_path.open(encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    target = None
    for row in rows:
        if row.get("Name") == args.target:
            target = row
            break
    if target is None:
        print(f"  [并发 {level}] 统计中找不到接口 {args.target!r}，可用: {[r.get('Name') for r in rows]}", flush=True)
        return None

    def num(key: str) -> float:
        try:
            return float(target.get(key) or 0)
        except (TypeError, ValueError):
            return 0.0

    reqs = int(float(target.get("Request Count") or 0))
    fails = int(float(target.get("Failure Count") or 0))
    result = {
        "concurrency": level,
        "requests": reqs,
        "failures": fails,
        "error_rate": round(fails / reqs * 100, 2) if reqs else 0.0,
        "rps": round(num("Requests/s"), 3),
        "avg_ms": round(num("Average Response Time"), 1),
        "min_ms": round(num("Min Response Time"), 1),
        "max_ms": round(num("Max Response Time"), 1),
        "p50_ms": round(num("50%"), 1),
        "p90_ms": round(num("90%"), 1),
        "p95_ms": round(num("95%"), 1),
        "p99_ms": round(num("99%"), 1),
        "wall_seconds": round(elapsed, 1),
    }
    print(
        f"  [并发 {level:>3}] 请求 {reqs:>4} | 失败 {fails:>3} | RPS {result['rps']:>6.2f} | "
        f"P50 {result['p50_ms']:>7.0f}ms | P95 {result['p95_ms']:>7.0f}ms | P99 {result['p99_ms']:>7.0f}ms | "
        f"错误率 {result['error_rate']:.1f}%",
        flush=True,
    )
    return result


def analyze(results: list[dict]) -> dict:
    """拐点判定：
    1) 吞吐拐点（主）：从最低并发开始逐档计算 RPS 相对上一档增益，首次增益 <20% 或错误率 >1% 的档位视为进入平台期；
       若全程增益都 ≥20%，则取吞吐峰值所在档位；同时给出 Kneedle 距离辅助值。
    2) 延迟/错误拐点：P95 相对上一档涨幅 ≥50% 或错误率 >1% 的首个档位。
    3) 吞吐峰值：RPS 最大的一档（之后若 RPS 下降说明已经过载）。
    """
    n = len(results)
    if n < 2:
        return {
            "knee_index": None, "knee_concurrency": None, "knee_score": 0.0, "has_clear_knee": False,
            "knee_reason": "档位不足", "peak_rps": results[0]["rps"] if results else 0.0,
            "peak_concurrency": results[0]["concurrency"] if results else None,
            "latency_or_error_inflection_concurrency": None, "all_latency_or_error_flags": [],
        }
    for i, r in enumerate(results):
        prev = results[i - 1] if i > 0 else None
        r["delta_rps"] = round(r["rps"] - prev["rps"], 3) if prev else None
        r["rps_gain_pct"] = (
            round((r["rps"] - prev["rps"]) / prev["rps"] * 100, 2)
            if prev and prev["rps"] else None
        )
        r["rps_per_concurrency"] = round(r["rps"] / r["concurrency"], 4) if r["concurrency"] else None
        r["p95_ratio_vs_prev"] = round(r["p95_ms"] / prev["p95_ms"], 2) if prev and prev["p95_ms"] else None

    peak_i = max(range(n), key=lambda i: results[i]["rps"])
    peak = results[peak_i]

    saturation_i = None
    for i in range(1, peak_i + 1):
        r = results[i]
        gain = r["rps_gain_pct"]
        if gain is not None and (gain < 20.0 or r["error_rate"] > 1.0):
            saturation_i = i
            break
    knee_i = saturation_i if saturation_i is not None else peak_i

    # Kneedle 辅助：只在 0..peak 前缀（吞吐上升段）内计算到首尾连线的距离
    prefix = results[: peak_i + 1]
    if len(prefix) >= 3:
        c_min, c_max = prefix[0]["concurrency"], prefix[-1]["concurrency"]
        r_lo, r_hi = min(x["rps"] for x in prefix), max(x["rps"] for x in prefix)
        scores = []
        for x in prefix:
            xn = (x["concurrency"] - c_min) / (c_max - c_min) if c_max > c_min else 0.0
            yn = (x["rps"] - r_lo) / (r_hi - r_lo) if r_hi > r_lo else 0.0
            scores.append(max(0.0, (xn - yn) / math.sqrt(2)))
        interior = range(1, len(prefix) - 1)
        knee_score = round(max(scores[i] for i in interior), 4) if interior else 0.0
    else:
        knee_score = 0.0

    latency_flags = [
        r["concurrency"] for i, r in enumerate(results)
        if i > 0 and ((r["p95_ratio_vs_prev"] or 0) >= 1.5 or r["error_rate"] > 1.0)
    ]
    if saturation_i is not None:
        reason = "RPS 相对上一档增益 <20% 或错误率 >1%"
    else:
        reason = "全程 RPS 增益均 ≥20%，取吞吐峰值档位"
    return {
        "knee_index": knee_i,
        "knee_concurrency": results[knee_i]["concurrency"],
        "knee_score": knee_score,
        "knee_reason": reason,
        "has_clear_knee": bool(saturation_i is not None or knee_score >= 0.05),
        "peak_rps": peak["rps"],
        "peak_concurrency": peak["concurrency"],
        "latency_or_error_inflection_concurrency": latency_flags[0] if latency_flags else None,
        "all_latency_or_error_flags": latency_flags,
    }


def write_outputs(args: argparse.Namespace, results: list[dict], analysis: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "results.csv"
    fieldnames = list(results[0].keys()) if results else []
    with csv_path.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    summary = {
        "host": args.host,
        "profile": args.profile,
        "target": args.target,
        "duration_per_level": args.duration,
        "levels": [r["concurrency"] for r in results],
        "analysis": analysis,
        "results": results,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = []
    lines.append(f"# Locust 并发梯度压测（{args.profile}）\n")
    lines.append(f"- 目标接口：`{args.target}`")
    lines.append(f"- 服务地址：`{args.host}`")
    lines.append(f"- 每档时长：{args.duration}s（闭式压测，思考时间 0）")
    lines.append(f"- 并发档位：{', '.join(str(r['concurrency']) for r in results)}\n")
    lines.append("## 逐档数据\n")
    lines.append("| 并发 | 请求数 | 失败 | 错误率 | RPS | RPS/并发 | ΔRPS | RPS增益 | Avg(ms) | P50(ms) | P90(ms) | P95(ms) | P99(ms) | P95倍数 |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in results:
        delta = "" if r["delta_rps"] is None else f"{r['delta_rps']:+.2f}"
        gain = "" if r.get("rps_gain_pct") is None else f"{r['rps_gain_pct']:+.1f}%"
        ratio = "" if r["p95_ratio_vs_prev"] is None else f"{r['p95_ratio_vs_prev']:.2f}x"
        lines.append(
            f"| {r['concurrency']} | {r['requests']} | {r['failures']} | {r['error_rate']:.1f}% | {r['rps']:.2f} | "
            f"{r['rps_per_concurrency']:.3f} | {delta} | {gain} | "
            f"{r['avg_ms']:.0f} | {r['p50_ms']:.0f} | {r['p90_ms']:.0f} | {r['p95_ms']:.0f} | {r['p99_ms']:.0f} | "
            f"{ratio} |"
        )
    lines.append("")
    lines.append("## 拐点判定\n")
    if analysis.get("peak_concurrency") is not None:
        lines.append(f"- 吞吐峰值：{analysis['peak_rps']:.2f} req/s（{analysis['peak_concurrency']} 并发）")
    if analysis.get("knee_concurrency") is not None:
        lines.append(f"- **吞吐拐点：{analysis['knee_concurrency']} 并发**（判定：{analysis['knee_reason']}；Kneedle 辅助距离 {analysis['knee_score']:.4f}）")
    if analysis["latency_or_error_inflection_concurrency"]:
        lines.append(f"- **延迟/错误拐点：{analysis['latency_or_error_inflection_concurrency']} 并发**（P95 相对上一档涨幅 ≥50% 或错误率 >1%）。")
    else:
        lines.append("- 各档位 P95 相对上一档涨幅均 <50%，错误率均 ≤1%，测试范围内未出现延迟/错误拐点。")
    lines.append("")
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\n结果已输出：{out_dir}（results.csv / report.md / summary.json）", flush=True)


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    parser = argparse.ArgumentParser(description="Locust 并发梯度压测与拐点分析")
    parser.add_argument("--host", default="http://127.0.0.1:8000")
    parser.add_argument("--profile", choices=["chat", "search"], default="search", help="chat=问答；search=检索")
    parser.add_argument("--target", default="", help="统计的接口名称，默认按 profile 自动选择")
    parser.add_argument("--levels", default="1,2,4,8,16,32,64", help="并发档位，逗号分隔")
    parser.add_argument("--duration", type=int, default=15, help="每档压测时长（秒）")
    parser.add_argument("--stream-weight", type=int, default=0, help="chat 流式任务权重（默认 0：只压非流式）")
    parser.add_argument("--timeout", type=float, default=120, help="单请求超时（秒）")
    parser.add_argument("--out-dir", default="", help="输出目录，默认 data/locust/sweep_<profile>")
    args = parser.parse_args()
    args.target = args.target or DEFAULT_TARGETS[args.profile]
    args.levels_list = [int(x) for x in args.levels.split(",") if x.strip()]
    out_dir = Path(args.out_dir) if args.out_dir else ROOT / "data" / "locust" / f"sweep_{args.profile}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"并发梯度压测：profile={args.profile} target={args.target} levels={args.levels_list} duration={args.duration}s", flush=True)
    results: list[dict] = []
    for level in args.levels_list:
        row = run_one_level(args, level, out_dir)
        if row is not None:
            results.append(row)
    if not results:
        print("没有取得有效压测结果")
        return 1
    analysis = analyze(results)
    write_outputs(args, results, analysis, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""从项目旅游文档构建知识图谱并写入 Neo4j。

用法：
    python scripts/build_kg.py                 # 自动发现 seeds/ + eval/eval_doc/ + data/ 下的 Markdown
    python scripts/build_kg.py seeds/01_xihu_attraction.md
    python scripts/build_kg.py --dry-run       # 只抽取并打印统计，不写入 Neo4j
    python scripts/build_kg.py --output data/kg_snapshot.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from processor.kg_processor.graph_builder import build_graph_from_documents, discover_documents  # noqa: E402
from utils.neo4j_utils import get_neo4j_store  # noqa: E402


async def main() -> int:
    parser = argparse.ArgumentParser(description="从旅游文档构建 Neo4j 知识图谱")
    parser.add_argument("docs", nargs="*", help="指定要抽取的 Markdown 文档，不传则自动发现")
    parser.add_argument("--dry-run", action="store_true", help="只抽取不写入 Neo4j")
    parser.add_argument("--output", default="", help="将图谱 JSON 保存到指定路径")
    args = parser.parse_args()

    started = time.perf_counter()
    paths = [Path(p) for p in args.docs] if args.docs else discover_documents()
    if not paths:
        print("没有发现可用的 Markdown 文档")
        return 1
    print(f"共发现 {len(paths)} 篇文档：")
    for p in paths:
        print(f"  - {p}")

    nodes, edges = await build_graph_from_documents(paths)
    if not nodes:
        print("未抽取到任何实体，请检查 LLM 配置或文档内容")
        return 1

    node_types = Counter(n["type"] for n in nodes)
    rel_types = Counter(e["type"] for e in edges)
    print(f"\n抽取结果：节点 {len(nodes)} 个，关系 {len(edges)} 条")
    print("节点类型：", dict(node_types))
    print("关系类型：", dict(rel_types))

    if args.output:
        out_path = Path(args.output)
        if not out_path.is_absolute():
            out_path = ROOT / out_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps({"nodes": nodes, "edges": edges}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"图谱 JSON 已保存：{out_path}")

    if args.dry_run:
        print(f"dry-run 完成，耗时 {time.perf_counter() - started:.1f}s")
        return 0

    store = get_neo4j_store()
    if not await store.ping():
        print("无法连接 Neo4j，请检查 NEO4J_URI / NEO4J_USER / NEO4J_PASSWORD，或先启动 Neo4j 服务")
        return 1
    result = await store.replace_graph(nodes, edges)
    stats = await store.get_stats()
    print(f"\n已写入 Neo4j：{result}")
    print(f"图数据库统计：节点 {stats['node_count']}，关系 {stats['edge_count']}")
    print(f"总耗时 {time.perf_counter() - started:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))

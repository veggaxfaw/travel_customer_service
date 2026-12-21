"""将 seeds/ 下的示例旅游文档导入知识库（直接调用导入管线）。

用法：
  python scripts/seed_kb.py                 # 导入 seeds/ 全部 .md
  python scripts/seed_kb.py seeds/01_xihu_attraction.md
  python scripts/seed_kb.py --no-llm        # 跳过 LLM 实体识别（回退文件名）
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from processor.import_processor.main_graph import run_import  # noqa: E402
from processor.import_processor.state import ImportState  # noqa: E402
from utils.task_utils import clear_task  # noqa: E402
from web.api.dependencies import build_dependencies  # noqa: E402


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="*", help="要导入的文件，默认 seeds/*.md")
    parser.add_argument("--no-llm", action="store_true", help="不调用 LLM 做实体识别")
    parser.add_argument("--no-web", action="store_true", help="保留参数（导入不使用 web）")
    args = parser.parse_args()

    files = [Path(f) for f in args.files] if args.files else sorted((ROOT / "seeds").glob("*.md"))
    if not files:
        print("没有找到要导入的文件")
        return 1
    deps = build_dependencies()
    if args.no_llm:
        deps["llm"] = None
    failed = 0
    for path in files:
        if not path.is_file():
            print(f"[跳过] 文件不存在：{path}")
            failed += 1
            continue
        state = ImportState.from_upload(path.name, path.read_bytes())
        try:
            state = await run_import(state, deps)
            print(f"[成功] {path.name} -> 切片 {len(state.chunks)}，实体 {[e.get('name') for e in state.entities]}，分类 {state.metadata.get('category')}，城市 {state.metadata.get('city')}")
        except Exception as exc:
            failed += 1
            print(f"[失败] {path.name}: {exc}")
        finally:
            clear_task(state.task_id)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))

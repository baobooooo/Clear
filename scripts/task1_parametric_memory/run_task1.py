from __future__ import annotations

import sys
from pathlib import Path
_here = Path(__file__).resolve()
for _parent in _here.parents:
    if (_parent / "configs").exists():
        sys.path.insert(0, str(_parent))
        break

import argparse
from pathlib import Path
from scripts.common.io_utils import read_jsonl, write_jsonl
from scripts.common.prompts import prompt_task1

def main() -> None:
    parser = argparse.ArgumentParser(description="Task 1: build parametric-memory prompts from translated QA subsets.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    rows = [{**row, "task": "task1_parametric_memory", "prompt": prompt_task1(row)} for row in read_jsonl(args.input)]
    if args.dry_run:
        print(rows[0]["prompt"] if rows else "no_rows")
        return
    write_jsonl(args.output, rows)
    print(f"wrote={args.output} rows={len(rows)}")

if __name__ == "__main__":
    main()

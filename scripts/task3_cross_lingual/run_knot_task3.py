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
from scripts.common.prompts import prompt_task3

def main() -> None:
    parser = argparse.ArgumentParser(description="KNOT Task 3 prompt builder for simple, explicit, and implicit question types.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--question-type", choices=["simple", "explicit", "implicit"], required=True)
    args = parser.parse_args()
    rows = [{**row, "task": "knot_task3", "question_type": args.question_type, "prompt": prompt_task3(row)} for row in read_jsonl(args.input)]
    write_jsonl(args.output, rows)
    print(f"wrote={args.output} rows={len(rows)}")

if __name__ == "__main__":
    main()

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

def summarize_passages(passages: list[str], max_chars: int) -> str:
    return " ".join(str(p).replace("\n", " ") for p in passages)[:max_chars]

def main() -> None:
    parser = argparse.ArgumentParser(description="Build deterministic ConflictingQA yes/no side summaries for smoke runs.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-chars", type=int, default=800)
    args = parser.parse_args()
    rows = []
    for row in read_jsonl(args.input):
        row["yes_summary"] = summarize_passages(row.get("yes", []), args.max_chars)
        row["no_summary"] = summarize_passages(row.get("no", []), args.max_chars)
        rows.append(row)
    write_jsonl(args.output, rows)
    print(f"wrote={args.output} rows={len(rows)}")

if __name__ == "__main__":
    main()

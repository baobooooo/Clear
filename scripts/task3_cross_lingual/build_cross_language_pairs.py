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

def main() -> None:
    parser = argparse.ArgumentParser(description="Build Task 3 target/source-language pair records from two JSONL files.")
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    target_rows = list(read_jsonl(args.target))
    source_rows = list(read_jsonl(args.source))
    n = min(len(target_rows), len(source_rows))
    if args.limit is not None:
        n = min(n, args.limit)
    pairs = []
    for i in range(n):
        tgt, src = target_rows[i], source_rows[i]
        pair = dict(tgt)
        pair.update({
            "task": "task3_cross_lingual",
            "target_language": tgt.get("language"),
            "source_language": src.get("language"),
            "source_question": src.get("question"),
            "source_evidence": src.get("counter_memory") or src.get("passage") or src.get("parametric_memory"),
        })
        pairs.append(pair)
    write_jsonl(args.output, pairs)
    print(f"wrote={args.output} rows={len(pairs)}")

if __name__ == "__main__":
    main()

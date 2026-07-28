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


def build_pairs(target_rows: list[dict], source_rows: list[dict], limit: int | None = None) -> list[dict]:
    """Join multilingual rows by validated ID while retaining target-file order."""
    target_by_index = {row.get("index"): row for row in target_rows}
    source_by_index = {row.get("index"): row for row in source_rows}
    if None in target_by_index or None in source_by_index:
        raise ValueError("Both inputs must provide a non-null index for every row")
    if len(target_by_index) != len(target_rows) or len(source_by_index) != len(source_rows):
        raise ValueError("Both inputs must contain unique indices")
    if set(target_by_index) != set(source_by_index):
        missing_source = sorted(set(target_by_index) - set(source_by_index))[:10]
        missing_target = sorted(set(source_by_index) - set(target_by_index))[:10]
        raise ValueError(
            "Target/source index sets differ; "
            f"missing_source={missing_source}, missing_target={missing_target}"
        )

    indices = [row["index"] for row in target_rows]
    if limit is not None:
        indices = indices[:limit]
    pairs = []
    for index in indices:
        tgt, src = target_by_index[index], source_by_index[index]
        pair = dict(tgt)
        pair.update({
            "task": "task3_cross_lingual",
            "target_language": tgt.get("language"),
            "source_language": src.get("language"),
            "source_question": src.get("question"),
            "source_evidence": src.get("counter_memory") or src.get("passage") or src.get("parametric_memory"),
        })
        pairs.append(pair)
    return pairs

def main() -> None:
    parser = argparse.ArgumentParser(description="Build Task 3 target/source-language pair records from two JSONL files.")
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    target_rows = list(read_jsonl(args.target))
    source_rows = list(read_jsonl(args.source))
    pairs = build_pairs(target_rows, source_rows, args.limit)
    write_jsonl(args.output, pairs)
    print(f"wrote={args.output} rows={len(pairs)}")

if __name__ == "__main__":
    main()

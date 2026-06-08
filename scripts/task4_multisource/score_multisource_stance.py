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
from scripts.common.template_match import detect_bool_label

def main() -> None:
    parser = argparse.ArgumentParser(description="Rule-based stance label extraction for Task 4 smoke checks.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--generation-field", default="generation")
    args = parser.parse_args()
    rows = []
    for row in read_jsonl(args.input):
        row["stance_bool"] = detect_bool_label(row.get(args.generation_field))
        rows.append(row)
    write_jsonl(args.output, rows)
    print(f"wrote={args.output} rows={len(rows)}")

if __name__ == "__main__":
    main()

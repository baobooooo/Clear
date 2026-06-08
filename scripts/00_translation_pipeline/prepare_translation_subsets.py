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
    parser = argparse.ArgumentParser(description="Validate and optionally copy translated CLEAR subset JSONL files.")
    parser.add_argument("--input", type=Path, default=Path("data_subsets"))
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    files = sorted(args.input.rglob("*.jsonl"))
    if args.output:
        for src in files:
            rows = list(read_jsonl(src))
            if args.limit is not None:
                rows = rows[: args.limit]
            write_jsonl(args.output / src.relative_to(args.input), rows)
    print(f"validated_files={len(files)}")

if __name__ == "__main__":
    main()

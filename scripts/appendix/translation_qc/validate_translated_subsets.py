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
from scripts.common.io_utils import read_jsonl

def main() -> None:
    parser = argparse.ArgumentParser(description="Validate required metadata fields in translated subset JSONL files.")
    parser.add_argument("--root", type=Path, default=Path("data_subsets"))
    args = parser.parse_args()
    files = sorted(args.root.rglob("*.jsonl"))
    total = 0
    missing = 0
    for path in files:
        for row in read_jsonl(path):
            total += 1
            if any(field not in row for field in ["dataset", "translator", "language"]):
                missing += 1
    print(f"files={len(files)} rows={total} missing_metadata={missing}")
    if missing:
        raise SystemExit(1)

if __name__ == "__main__":
    main()

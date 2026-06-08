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
import pandas as pd

def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize language-level proxy metrics without rendering figures.")
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    args = parser.parse_args()
    summary = pd.read_csv(args.input_csv).describe(include="all").transpose().reset_index().rename(columns={"index": "field"})
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output_csv, index=False)
    print(f"wrote={args.output_csv} rows={len(summary)}")

if __name__ == "__main__":
    main()

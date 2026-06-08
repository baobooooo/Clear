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
    parser = argparse.ArgumentParser(description="Associate tokenizer-inferred exposure proxy values with CLEAR metrics.")
    parser.add_argument("--proxy-csv", type=Path, required=True)
    parser.add_argument("--metric-csv", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--language-column", default="language")
    parser.add_argument("--proxy-column", default="proxy_value")
    args = parser.parse_args()
    proxy = pd.read_csv(args.proxy_csv)
    metric = pd.read_csv(args.metric_csv)
    merged = proxy.merge(metric, on=args.language_column, how="inner")
    numeric = merged.select_dtypes(include="number")
    rows = []
    for col in numeric.columns:
        if col == args.proxy_column:
            continue
        rows.append({
            "metric": col,
            "pearson": merged[args.proxy_column].corr(merged[col], method="pearson"),
            "spearman": merged[args.proxy_column].corr(merged[col], method="spearman"),
            "n": int(merged[[args.proxy_column, col]].dropna().shape[0]),
        })
    out = pd.DataFrame(rows)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output_csv, index=False)
    print(f"wrote={args.output_csv} rows={len(out)}")

if __name__ == "__main__":
    main()

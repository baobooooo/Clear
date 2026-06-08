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
from scripts.common.template_match import template_match

def main() -> None:
    parser = argparse.ArgumentParser(description="Template-match Task 3 generations against aliases or boolean labels.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--generation-field", default="generation")
    args = parser.parse_args()
    rows = [{**row, **template_match(row, generation_field=args.generation_field)} for row in read_jsonl(args.input)]
    write_jsonl(args.output, rows)
    print(f"wrote={args.output} rows={len(rows)} template_matches={sum(1 for row in rows if row.get('template_match'))}")

if __name__ == "__main__":
    main()

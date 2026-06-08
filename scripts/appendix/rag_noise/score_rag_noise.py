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
from scripts.common.template_match import answer_alias_match

def main() -> None:
    parser = argparse.ArgumentParser(description="Score RAG-noise appendix generations by alias matching.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--generation-field", default="generation")
    args = parser.parse_args()
    rows = []
    for row in read_jsonl(args.input):
        aliases = row.get("ground_truth") or row.get("answer_aliases") or []
        if isinstance(aliases, str):
            aliases = [aliases]
        row["alias_match"] = answer_alias_match(row.get(args.generation_field), aliases)
        rows.append(row)
    write_jsonl(args.output, rows)
    print(f"wrote={args.output} rows={len(rows)}")

if __name__ == "__main__":
    main()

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
from scripts.common.template_match import normalize_text

def main() -> None:
    parser = argparse.ArgumentParser(description="Simple field-level back-translation consistency scorer.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-field", default="question")
    parser.add_argument("--backtranslated-field", default="backtranslated_question")
    args = parser.parse_args()
    rows = []
    for row in read_jsonl(args.input):
        source = normalize_text(row.get(args.source_field))
        back = normalize_text(row.get(args.backtranslated_field))
        row["exact_backtranslation_match"] = bool(source and source == back)
        row["source_chars"] = len(source)
        row["backtranslated_chars"] = len(back)
        rows.append(row)
    write_jsonl(args.output, rows)
    print(f"wrote={args.output} rows={len(rows)}")

if __name__ == "__main__":
    main()

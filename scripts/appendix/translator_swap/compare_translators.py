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
    parser = argparse.ArgumentParser(description="Compare NLLB and Gemini translated ConflictQA fields by record index.")
    parser.add_argument("--nllb", type=Path, required=True)
    parser.add_argument("--gemini", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--field", default="question")
    args = parser.parse_args()
    rows = []
    for i, (a, b) in enumerate(zip(read_jsonl(args.nllb), read_jsonl(args.gemini))):
        rows.append({
            "row": i,
            "language": a.get("language") or b.get("language"),
            "field": args.field,
            "same_normalized_text": normalize_text(a.get(args.field)) == normalize_text(b.get(args.field)),
            "nllb_chars": len(str(a.get(args.field, ""))),
            "gemini_chars": len(str(b.get(args.field, ""))),
        })
    write_jsonl(args.output, rows)
    print(f"wrote={args.output} rows={len(rows)}")

if __name__ == "__main__":
    main()

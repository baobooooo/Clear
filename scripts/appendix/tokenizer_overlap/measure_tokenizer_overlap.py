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

def char_ngrams(text: str, n: int) -> set[str]:
    text = str(text)
    return {text[i:i+n] for i in range(max(0, len(text) - n + 1))}

def main() -> None:
    parser = argparse.ArgumentParser(description="Lightweight tokenizer-overlap proxy using character n-gram overlap.")
    parser.add_argument("--left", type=Path, required=True)
    parser.add_argument("--right", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--field", default="question")
    parser.add_argument("--n", type=int, default=3)
    args = parser.parse_args()
    rows = []
    for i, (a, b) in enumerate(zip(read_jsonl(args.left), read_jsonl(args.right))):
        ga = char_ngrams(a.get(args.field, ""), args.n)
        gb = char_ngrams(b.get(args.field, ""), args.n)
        rows.append({"row": i, "jaccard": len(ga & gb) / (len(ga | gb) or 1)})
    write_jsonl(args.output, rows)
    print(f"wrote={args.output} rows={len(rows)}")

if __name__ == "__main__":
    main()

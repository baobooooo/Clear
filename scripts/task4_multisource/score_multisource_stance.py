#!/usr/bin/env python3
"""Compatibility entry point for the ConflictingQA-Summ NLI stance stage."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root))
    sys.argv = ["scripts.task4_multisource.run_conflictingqa_task4_summ", "--stages", "nli", *sys.argv[1:]]
    runpy.run_module("scripts.task4_multisource.run_conflictingqa_task4_summ", run_name="__main__")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Dispatch a complete Task 4 workflow.

Use ``popqa`` for JSON answer generation plus Gemini judging, ``strategyqa``
for boolean template judging, or ``summ`` for ConflictingQA summarization,
back-translation, NLI, overlap, pair-win, and report stages.
"""

from __future__ import annotations

import argparse
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


MODULES = {
    "popqa": "scripts.task4_multisource.run_popqa_task4",
    "strategyqa": "scripts.task4_multisource.run_strategyqa_task4",
    "summ": "scripts.task4_multisource.run_conflictingqa_task4_summ",
}


def main() -> None:
    if len(sys.argv) == 1 or sys.argv[1] in {"-h", "--help"}:
        parser = argparse.ArgumentParser(description="Run a complete Task 4 evaluation workflow.")
        parser.add_argument("benchmark", choices=MODULES)
        parser.print_help()
        return
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("benchmark", choices=MODULES)
    args, remainder = parser.parse_known_args()
    sys.argv = [MODULES[args.benchmark], *remainder]
    runpy.run_module(MODULES[args.benchmark], run_name="__main__")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Dispatch a complete Task 3 cross-lingual evaluation.

Task 3 reuses the judged Task 1 output (and Task 2 for PopQA diagonal cells)
under the same ``--output-root``.
"""

from __future__ import annotations

import argparse
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


MODULES = {
    "popqa": "scripts.task1_parametric_memory.run_popqa_task1_2_3",
    "strategyqa": "scripts.task1_parametric_memory.run_strategyqa_task1_2_3",
    "knot": "scripts.task3_cross_lingual.run_knot_task1_task3",
}


def main() -> None:
    if len(sys.argv) == 1 or sys.argv[1] in {"-h", "--help"}:
        parser = argparse.ArgumentParser(description="Run complete Task 3 cross-lingual evaluation.")
        parser.add_argument("benchmark", choices=MODULES)
        parser.print_help()
        return
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("benchmark", choices=MODULES)
    args, remainder = parser.parse_known_args()
    sys.argv = [MODULES[args.benchmark], "--stages", "task3", *remainder]
    runpy.run_module(MODULES[args.benchmark], run_name="__main__")


if __name__ == "__main__":
    main()

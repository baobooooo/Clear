#!/usr/bin/env python3
"""Compatibility entry point for the complete KNOT Task 3 rescue workflow."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root))
    sys.argv = ["scripts.task3_cross_lingual.run_knot_task1_task3", "--stages", "task3", *sys.argv[1:]]
    runpy.run_module("scripts.task3_cross_lingual.run_knot_task1_task3", run_name="__main__")


if __name__ == "__main__":
    main()

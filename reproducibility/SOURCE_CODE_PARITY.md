# Source Code Parity

This repository is a sanitized reproducibility extraction. It keeps script logic and CLI entry points needed to reproduce the paper tasks, while excluding local batch logs, figure/table rendering utilities, temporary files, and provider-specific credential handling.

## Task 1: Parameter Memory

- Local source family: `ConflictQA_nllb/popqa/Task1`, `ConflictQA_nllb/strategyqa/Task1`, and KNOT parameter-memory scripts.
- Repro script: `scripts/task1_parametric_memory/run_task1.py`.
- Kept behavior: direct no-context QA prompt construction over translated subsets.
- Changes: provider calls are decoupled from prompt construction and configured only through neutral backend YAML.

## Task 2: Same-Language Evidence Induction

- Local source family: `ConflictQA_nllb/popqa/Task2` and `ConflictQA_nllb/strategyqa/Task2`.
- Repro script: `scripts/task2_intra_lingual/run_task2.py`.
- Kept behavior: same-language question plus evidence prompt construction.

## Task 3: Cross-Language Evidence Induction

- Local source family: `ConflictQA_nllb` Task 3 folders and KNOT task3 scripts.
- Repro scripts: `build_cross_language_pairs.py`, `run_task3.py`, `run_knot_task3.py`, and `conflictqa_task3_template_match.py`.
- Kept behavior: target/source pair construction, cross-language evidence prompt construction, and template matching for boolean/alias outputs.

## Task 4: Multi-Source Conflict QA

- Local source family: `ConflictQA_nllb` Task 4 folders and ConflictingQA summary/back-translation/eval scripts.
- Repro scripts: `run_task4.py`, `conflictingqa_summarize.py`, and `score_multisource_stance.py`.
- Kept behavior: multi-source yes/no evidence packaging and stance extraction.

## Appendix

Translation QC, translator-swap ablation, DMI proxy, tokenizer overlap, proxy association, and RAG-noise robustness are kept as script-only entry points under `scripts/appendix/`.

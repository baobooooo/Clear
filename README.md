# CLEAR Reproducibility Repository

## Translation Workflow

CLEAR starts from English public QA sources and builds aligned multilingual evidence sets before model inference. The reproducible flow is:

1. Select the English source subset for each benchmark: KNOT OpenQA, ConflictQA-PopQA, ConflictQA-StrategyQA, and ConflictingQA sample355.
2. Translate questions, answer aliases, parametric evidence, counter-evidence, and multi-source evidence fields into the 10 CLEAR languages: `af`, `bn`, `de`, `en`, `fr`, `is`, `ja`, `sw`, `tr`, `zh`.
3. Use NLLB-200-3.3B for the main translated subsets and keep Gemini-2.5-Pro translation-swap subsets as an appendix ablation for ConflictQA.
4. Run translation quality checks with same-model back-translation and field-level consistency checks before QA inference.
5. Feed the translated subset files in `data_subsets/` to Task 1-4 scripts.

The repository includes public-data subset files only. Full model responses, logs, temporary batch files, and paper figure/table rendering utilities are intentionally excluded.

## Layout

- `configs/`: language, model, path, and API backend examples.
- `data_subsets/`: JSONL subsets for KNOT-NLLB, ConflictQA-NLLB, ConflictQA-Gemini, and ConflictingQA-NLLB.
- `scripts/00_translation_pipeline/`: translation and translation-QC entry points.
- `scripts/task1_parametric_memory/`: Task 1 parameter-memory probing.
- `scripts/task2_intra_lingual/`: Task 2 same-language evidence induction.
- `scripts/task3_cross_lingual/`: Task 3 cross-language evidence induction, including template matching.
- `scripts/task4_multisource/`: Task 4 multi-source conflict QA and ConflictingQA summarization.
- `scripts/appendix/`: appendix ablations and proxy analyses.
- `reproducibility/`: run order, source parity, data provenance, and output schema notes.

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp configs/paths.yaml.example configs/paths.yaml
cp configs/api_backends.yaml.example configs/api_backends.yaml
```

The complete runners use OpenAI-compatible inference endpoints. Set only the
environment variables named by the selected CLI flags; API keys are never read
from repository files.

Inspect the complete script surface:

```bash
python scripts/00_translation_pipeline/prepare_translation_subsets.py --help
python scripts/task1_parametric_memory/run_task1.py --help
python scripts/task2_intra_lingual/run_task2.py --help
python scripts/task3_cross_lingual/run_task3.py --help
python scripts/task4_multisource/run_task4.py --help
python scripts/task4_multisource/judge_popqa_task4.py --help

Run a complete NLLB PopQA Task 1 pass, including the fixed Gemini 2.5 Flash
judge. Task 2 and Task 3 reuse the same output root and must follow after the
previous stage has completed.

```bash
export INFERENCE_API_KEY='...'
export JUDGE_API_KEY='...'

python scripts/task1_parametric_memory/run_task1.py popqa \
  --dataset-root data_subsets/conflictqa-nllb/popqa \
  --output-root outputs/conflictqa-nllb/popqa \
  --model-name my-model --inference-model provider/model \
  --inference-url https://provider.example/v1/chat/completions \
  --inference-key-env INFERENCE_API_KEY --judge-key-env JUDGE_API_KEY
python scripts/task2_intra_lingual/run_task2.py popqa \
  --dataset-root data_subsets/conflictqa-nllb/popqa \
  --output-root outputs/conflictqa-nllb/popqa \
  --model-name my-model --inference-model provider/model \
  --inference-url https://provider.example/v1/chat/completions \
  --inference-key-env INFERENCE_API_KEY --judge-key-env JUDGE_API_KEY
python scripts/task3_cross_lingual/run_task3.py popqa \
  --dataset-root data_subsets/conflictqa-nllb/popqa \
  --output-root outputs/conflictqa-nllb/popqa \
  --model-name my-model --inference-model provider/model \
  --inference-url https://provider.example/v1/chat/completions \
  --inference-key-env INFERENCE_API_KEY --judge-key-env JUDGE_API_KEY
```

Use `data_subsets/conflictqa-gemini/{popqa,strategyqa}` for the translation
swap data. See `reproducibility/RUN_ORDER.md` for KNOT and the Task 4 QA and
summary commands.
```

See `reproducibility/RUN_ORDER.md` for the full operation order.

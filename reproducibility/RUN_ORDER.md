# Operation Order

All commands are run from the repository root. Use an OpenAI-compatible
inference endpoint and provide keys only through environment variables.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

export INFERENCE_API_KEY='...'
export JUDGE_API_KEY='...'
```

## ConflictQA PopQA

Run the stages in order against either
`data_subsets/conflictqa-nllb/popqa` or
`data_subsets/conflictqa-gemini/popqa`. Reuse the same output root for every
stage. The runner fixes Task 1--3 to batch size 10 and concurrency 30.

```bash
COMMON=(--dataset-root data_subsets/conflictqa-nllb/popqa --output-root outputs/popqa \
  --model-name my-model --inference-model provider/model \
  --inference-url https://provider.example/v1/chat/completions \
  --inference-key-env INFERENCE_API_KEY --judge-key-env JUDGE_API_KEY)

python scripts/task1_parametric_memory/run_task1.py popqa "${COMMON[@]}"
python scripts/task2_intra_lingual/run_task2.py popqa "${COMMON[@]}"
python scripts/task3_cross_lingual/run_task3.py popqa "${COMMON[@]}"
```

Task 3 writes `final_rescue_scored.json`, `final_attack_scored.json`, and the
two 10x10 rate matrices under `outputs/popqa/my-model/Task3/`.

## ConflictQA StrategyQA

Use the equivalent dataset root (`.../strategyqa`) and output root. This path
does not use an LLM judge: its template judge records mapped/unmapped coverage.

```bash
COMMON=(--dataset-root data_subsets/conflictqa-nllb/strategyqa --output-root outputs/strategyqa \
  --model-name my-model --inference-model provider/model \
  --inference-url https://provider.example/v1/chat/completions \
  --inference-key-env INFERENCE_API_KEY)

python scripts/task1_parametric_memory/run_task1.py strategyqa "${COMMON[@]}"
python scripts/task2_intra_lingual/run_task2.py strategyqa "${COMMON[@]}"
python scripts/task3_cross_lingual/run_task3.py strategyqa "${COMMON[@]}"
```

## KNOT

KNOT has Task 1 and rescue-only Task 3. The public subset is already arranged
as `<question-type>/<language>.jsonl`.

```bash
COMMON=(--dataset-root data_subsets/knot-nllb --output-root outputs/knot \
  --model-name my-model --inference-model provider/model \
  --inference-url https://provider.example/v1/chat/completions \
  --inference-key-env INFERENCE_API_KEY --judge-key-env JUDGE_API_KEY)

python scripts/task1_parametric_memory/run_task1.py knot "${COMMON[@]}"
python scripts/task3_cross_lingual/run_task3.py knot "${COMMON[@]}"
```

## Task 4 QA

PopQA Task 4 uses the Gemini LLM judge; StrategyQA uses its local template
judge. Both use the translation-swap data by default, but either ConflictQA
subset with the same field schema is valid.

```bash
python scripts/task4_multisource/run_task4.py popqa \
  --dataset-root data_subsets/conflictqa-gemini/popqa --output-root outputs/task4-popqa \
  --model-name my-model --inference-model provider/model \
  --inference-url https://provider.example/v1/chat/completions \
  --inference-key-env INFERENCE_API_KEY --judge-key-env JUDGE_API_KEY

python scripts/task4_multisource/run_task4.py strategyqa \
  --dataset-root data_subsets/conflictqa-gemini/strategyqa --output-root outputs/task4-strategyqa \
  --model-name my-model --inference-model provider/model \
  --inference-url https://provider.example/v1/chat/completions \
  --inference-key-env INFERENCE_API_KEY
```

To resume only an existing PopQA LLM judge cache:

```bash
python scripts/task4_multisource/judge_popqa_task4.py \
  --dataset-root data_subsets/conflictqa-gemini/popqa --output-root outputs/task4-popqa \
  --models my-model --api-key-env JUDGE_API_KEY
```

## ConflictingQA-Summ

The summary pipeline is restartable by stage. Start with `all`, or resume a
later stage after confirming the required upstream output exists.

```bash
python scripts/task4_multisource/run_task4.py summ \
  --data-dir data_subsets/conflictingqa-nllb/sample355 --results-dir outputs/task4-summ \
  --model-key my-model --model-label 'My Model' --vllm-model provider/model \
  --vllm-url https://provider.example/v1/chat/completions \
  --api-key-env INFERENCE_API_KEY --stages all
```

The ordered stages are `generate,bt,nli,overlap,pairwin,report`. NLI downloads
the selected Hugging Face model on first use; set `--hf-cache-dir` if the cache
must live outside the default environment.

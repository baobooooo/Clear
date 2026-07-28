# Source Code Parity

The complete public Task 1--4 runners are a refactor of the private CLKC
experiment snapshot documented in
[`TASK_PIPELINES_PORT_20260729.md`](TASK_PIPELINES_PORT_20260729.md). The
record contains the source SHA-256 values, so this extraction is auditable
without publishing private infrastructure or experiment outputs.

## Task 1--3

| Benchmark | Public runner | Preserved behavior |
| --- | --- | --- |
| ConflictQA PopQA | `scripts/task1_parametric_memory/run_popqa_task1_2_3.py` | Task 1 no-context entity inference; Task 2 support/conflict inference and Gemini 2.5 Flash scoring; Task 3 rescue and attack construction, scoring, and matrices. |
| ConflictQA StrategyQA | `scripts/task1_parametric_memory/run_strategyqa_task1_2_3.py` | StrategyQA-specific prompts, target-language boolean template judge, high-temperature retry for unmapped answers, rescue and attack Task 3 runs. |
| KNOT | `scripts/task3_cross_lingual/run_knot_task1_task3.py` | Simple/Explicit/Implicit Task 1 entity inference plus Task 1-error-gated Task 3 rescue matrices. |

`run_task1.py`, `run_task2.py`, and `run_task3.py` dispatch to those complete
runners. `build_cross_language_pairs.py` validates IDs before joining rows;
this is a safety check added to prevent a reordered language file from silently
changing the experimental pairing.

## Task 4

| Workflow | Public runner | Preserved behavior |
| --- | --- | --- |
| PopQA QA | `scripts/task4_multisource/run_popqa_task4.py` | Deterministic ordered two-evidence prompts, strict JSON entity output, restartable inference, Gemini 2.5 Flash LLM judge. |
| StrategyQA QA | `scripts/task4_multisource/run_strategyqa_task4.py` | Ordered two-evidence prompts, local multilingual boolean cleanup and template judge. |
| PopQA QA judge-only recovery | `scripts/task4_multisource/judge_popqa_task4.py` | Async checkpointed Gemini 2.5 Flash judge over existing Task 4 PopQA responses. |
| ConflictingQA-Summ | `scripts/task4_multisource/run_conflictingqa_task4_summ.py` | Summary generation, same-model English back-translation, NLI stance, source-overlap, pair-win, and report stages. |

`run_task4.py` dispatches to these workflows.

## Public refactor boundaries

- All dataset/output roots are required CLI arguments. Runners accept both the
  historical nested JSON layout and the public flat JSONL layout.
- API keys are loaded only from explicitly named environment variables.
- No model weight path, GPU launcher, batch controller, run log, checkpoint,
  private dataset directory, or key file is included.
- Task 1--3 retain their fixed paper defaults of batch size 10 and concurrency
  30. The Task 4 runners retain their independent restart/checkpoint controls.
- The public suite tests prompt/runtime helpers, flat JSONL layout, failure
  gates, aliases, and script imports. It intentionally does not make network
  calls or download an NLI model.

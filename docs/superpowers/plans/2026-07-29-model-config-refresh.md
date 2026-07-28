# Model Configuration Refresh Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace all public reproduction model selections with the requested OpenRouter, DashScope, vLLM, and judge models while preserving Task 1-4 processing logic.

**Architecture:** Model identifiers remain centralized in `configs/models.yaml` and `configs/api_backends.yaml.example`. The shared OpenAI-compatible client owns the fixed generation temperature. The imported Task 3 SCD/CD2 runner retains its existing decoding implementation but exposes immutable experiment constants for the contrastive weight, language penalty, and temperature.

**Tech Stack:** Python 3.10+, PyYAML, requests, pytest, PyTorch/Transformers for the optional Task 3 runner.

## Global Constraints

- Do not retain old model configuration aliases.
- Do not alter Task 1-4 prompt construction, input/output schemas, scoring, or template-matching logic.
- Every API or local inference request uses `temperature = 0.01`.
- Judge model is exactly `gemini-2.5-flash`.
- Task 3 constants are exactly `CD2_ALPHA = 0.2` and `SCD_PENALTY = 1.0`.

---

### Task 1: Replace model configuration

**Files:**
- Modify: `configs/models.yaml`
- Modify: `configs/api_backends.yaml.example`
- Create: `tests/test_model_configuration.py`

**Interfaces:**
- Produces model keys consumed by users through YAML configuration.
- Keeps `local_vllm`, `openrouter`, `dashscope`, and `aistudio` configuration sections.

- [x] Write assertions for the requested provider model IDs and exact judge model.
- [x] Replace legacy model keys and IDs in both configuration files.
- [x] Run the configuration test.

### Task 2: Fix API inference temperature

**Files:**
- Modify: `scripts/common/api_clients.py`
- Create: `tests/test_api_client_temperature.py`

**Interfaces:**
- `call_openai_compatible(backend, messages) -> str` sends the immutable temperature in the request JSON.

- [x] Write a mocked `requests.post` test that observes `temperature == 0.01`.
- [x] Replace the optional temperature argument with an immutable module constant.
- [x] Run the API client test.

### Task 3: Add the fixed-parameter Task 3 SCD/CD2 runner

**Files:**
- Create: `scripts/task3_cross_lingual/run_task3_scd_cd2.py`
- Modify: `scripts/task3_cross_lingual/README.md`
- Create: `tests/test_task3_scd_cd2_configuration.py`

**Interfaces:**
- CLI preserves the imported source script's dataset, model, batch, and output arguments.
- The runner exports `INFERENCE_TEMPERATURE`, `CD2_ALPHA`, and `SCD_PENALTY` constants.

- [x] Copy the requested server script without changing its decoding flow.
- [x] Replace overridable decoding parameters with fixed constants.
- [x] Add a source-level regression test for the fixed constants and SCD mask application.
- [x] Document the command and exact constraint semantics.

### Task 4: Verify and publish

**Files:**
- Modify: `reproducibility/RUN_ORDER.md`
- Modify: `reproducibility/SOURCE_CODE_PARITY.md`

**Interfaces:**
- Documents the Task 3 runner and fixed reproducibility parameters.

- [x] Run unittest and Python compilation for modified Python files.
- [x] Scan for old configuration keys and unexpected temperature values.
- [ ] Commit on `codex/model-config-refresh` and push the branch.

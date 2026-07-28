# Task 3: Cross-Lingual Evidence

`run_task3.py` dispatches complete cross-language evaluation:

- `popqa`: builds both rescue and attack inputs gated by actual Task 1
  correctness, runs inference, LLM-judges answers, and writes 10x10 matrices.
  Diagonal cells come from Task 2.
- `strategyqa`: builds both rescue and attack inputs gated by Task 1 template
  scores and writes coverage/source reports after local template judging.
- `knot`: builds Task 1-error rescue inputs for Simple, Explicit, and Implicit
  data and writes per-setting 10x10 rescue matrices.

`build_cross_language_pairs.py` is retained for small, explicit pair jobs. It
validates non-null, unique, identical IDs before joining target and source
rows; it no longer joins by accidental file position.

`run_task3_scd_cd2.py` is the logits-level CD2/SCD decoder imported from the
experiment runner. Its decoding parameters are fixed for reproducibility:
`CD2_ALPHA = 0.2`, `SCD_PENALTY = 1.0`, and `INFERENCE_TEMPERATURE = 0.01`.
SCD builds a script-based allowed vocabulary for each target language and
subtracts the fixed penalty from logits for incompatible tokens.

```bash
python scripts/task3_cross_lingual/run_task3_scd_cd2.py \
  --source-json task3_rows.json \
  --out-dir outputs/task3_scd_cd2 \
  --model-key qwen35_9b \
  --model-path /path/to/Qwen3.5-9B \
  --methods cd2,scd
```

The model path is explicit so this public runner can use local checkpoints or
Hugging Face cache paths without carrying a private server location.

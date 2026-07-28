# Task3 Cross Lingual

Task 3 cross-language evidence induction entry points, including KNOT OpenQA and ConflictQA template matching.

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
  --methods cd2,scd
```

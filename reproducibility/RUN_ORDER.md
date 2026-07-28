# Operation Order

1. Create environment and install dependencies.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Prepare local configuration.

```bash
cp configs/paths.yaml.example configs/paths.yaml
cp configs/api_backends.yaml.example configs/api_backends.yaml
```

3. Validate translated subsets.

```bash
python scripts/appendix/translation_qc/validate_translated_subsets.py --root data_subsets
```

4. Run Task 1, Task 2, Task 3, and Task 4 in order.

```bash
python scripts/task1_parametric_memory/run_task1.py --input data_subsets/conflictqa-nllb/popqa/en.jsonl --output outputs/task1_popqa_en_prompts.jsonl
python scripts/task2_intra_lingual/run_task2.py --input data_subsets/conflictqa-nllb/strategyqa/en.jsonl --output outputs/task2_strategyqa_en_prompts.jsonl
python scripts/task3_cross_lingual/build_cross_language_pairs.py --target data_subsets/conflictqa-nllb/strategyqa/de.jsonl --source data_subsets/conflictqa-nllb/strategyqa/en.jsonl --output outputs/task3_strategyqa_de_by_en_pairs.jsonl
python scripts/task3_cross_lingual/run_task3.py --input outputs/task3_strategyqa_de_by_en_pairs.jsonl --output outputs/task3_strategyqa_de_by_en_prompts.jsonl
python scripts/task3_cross_lingual/conflictqa_task3_template_match.py --input outputs/task3_strategyqa_de_by_en_generations.jsonl --output outputs/task3_strategyqa_de_by_en_scored.jsonl --generation-field generation
python scripts/task3_cross_lingual/run_task3_scd_cd2.py --source-json task3_rows.json --out-dir outputs/task3_scd_cd2 --model-key qwen35_9b --methods cd2,scd
python scripts/task3_cross_lingual/run_knot_task3.py --input data_subsets/knot-nllb/explicit/en.jsonl --question-type explicit --output outputs/knot_task3_explicit_en_prompts.jsonl
python scripts/task4_multisource/conflictingqa_summarize.py --input data_subsets/conflictingqa-nllb/sample355/en.jsonl --output outputs/conflictingqa_en_summaries.jsonl
python scripts/task4_multisource/run_task4.py --input outputs/conflictingqa_en_summaries.jsonl --output outputs/conflictingqa_en_prompts.jsonl
```

5. Run appendix checks as needed: translation QC, translator-swap comparison, tokenizer overlap, DMI proxy association, and RAG-noise scoring.

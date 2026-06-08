# DMI Proxy Appendix

This appendix uses tokenizer-derived signals as a `tokenizer-inferred exposure proxy` for language/resource representation. It is a proxy analysis only. It does not recover true pretraining data mixtures and should not be described as a direct estimate of a model's pretraining distribution.

## Related Work

The proxy motivation follows work on tokenizer evidence for training-data mixture analysis, especially:

- Ali et al., "Data Mixture Inference: What do BPE Tokenizers Reveal about their Training Data?", arXiv:2407.16607.

CLEAR uses this as an appendix-side representational/resource proxy to test whether language-level tokenizer signals are associated with cross-lingual conflict behavior. The analysis should be read as correlational and diagnostic, not causal.

## Inputs

Expected inputs are language-level CSV files with columns such as `language`, `model`, `proxy_value`, and optional task metrics such as `task3_attack_rate` or `task3_rescue_rate`.

## Output

The script emits association summaries between tokenizer-inferred exposure proxy values and task metrics. It does not generate paper figures or paper tables.

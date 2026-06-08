# Data Subsets

Included JSONL subsets:

- `knot-nllb/{simple,explicit,implicit}/{lang}.jsonl`: KNOT OpenQA sample300 translated with NLLB-200-3.3B.
- `conflictqa-nllb/{popqa,strategyqa}/{lang}.jsonl`: ConflictQA PopQA/StrategyQA translated with NLLB-200-3.3B.
- `conflictqa-gemini/{popqa,strategyqa}/{lang}.jsonl`: ConflictQA PopQA/StrategyQA translated with Gemini-2.5-Pro for translator-swap ablation.
- `conflictingqa-nllb/sample355/{lang}.jsonl`: ConflictingQA balanced sample355 translated with NLLB-200-3.3B.

Each record carries `dataset`, `translator`, and `language` fields added during export. Original fields are kept when available.

# Data Sources

The CLEAR10 language set is `af`, `bn`, `de`, `en`, `fr`, `is`, `ja`, `sw`, `tr`, and `zh`.

- KNOT OpenQA: Task 1 and Task 3 open-domain QA variants. Included subset: NLLB-translated sample300 for simple, explicit, and implicit questions.
- ConflictQA-PopQA: Task 1-4 conflict QA experiments. Included subsets: NLLB-translated and Gemini-translated PopQA sample898.
- ConflictQA-StrategyQA: Task 1-4 conflict QA experiments. Included subsets: NLLB-translated and Gemini-translated StrategyQA sample1000.
- ConflictingQA: Task 4 multi-source conflict QA. Included subset: NLLB-translated balanced sample355.

Main pipeline uses NLLB-200-3.3B translated subsets. Translator-swap appendix uses Gemini-2.5-Pro translated ConflictQA PopQA/StrategyQA subsets.

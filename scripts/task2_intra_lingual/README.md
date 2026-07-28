# Task 2: Intra-Lingual Evidence

`run_task2.py` dispatches PopQA or StrategyQA same-language evidence
inference. It reuses the judged Task 1 results from the same output root:

- PopQA generates support and conflict answers, judges both with Gemini 2.5
  Flash, and writes `SPrate_metrics.json`.
- StrategyQA generates support and conflict answers and template-judges their
  multilingual true/false outputs, regenerating unmapped answers at the
  configured retry temperature.

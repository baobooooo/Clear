# Task 1: Parametric Memory

`run_task1.py` dispatches complete Task 1 inference and scoring:

- `popqa`: LLM inference plus the fixed Gemini 2.5 Flash entity judge.
- `strategyqa`: LLM inference plus the established multilingual boolean
  template judge and retry rounds for unmapped responses.
- `knot`: LLM inference plus the Gemini 2.5 Flash entity judge for each
  Simple, Explicit, and Implicit subset.

The detailed runners are `run_popqa_task1_2_3.py` and
`run_strategyqa_task1_2_3.py`. Both accept either the server's historical
`<root>/<lang>/<lang>.json` layout or the public `<root>/<lang>.jsonl` layout.

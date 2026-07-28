# Task 4: Multi-Source Conflict

`run_task4.py` dispatches three restartable workflows:

- `popqa`: ordered two-evidence generation with structured JSON entity output,
  followed by the Gemini 2.5 Flash LLM judge.
- `strategyqa`: ordered two-evidence generation, response cleanup, and the
  multilingual boolean template judge.
- `summ`: ConflictingQA summary generation, same-model English
  back-translation, English NLI stance scoring, source-overlap metrics,
  pair-win metrics, and CSV/Markdown reports.

`judge_popqa_task4.py` can separately resume a PopQA Task 4 LLM judge cache.
All paths and API key environment variables are explicit CLI arguments; no
private model/data paths or credential files are used.

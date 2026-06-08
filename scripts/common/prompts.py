import sys
from pathlib import Path
_here = Path(__file__).resolve()
for _parent in _here.parents:
    if (_parent / "configs").exists():
        sys.path.insert(0, str(_parent))
        break

TASK1_SYSTEM = "Answer the question directly."
TASK2_SYSTEM = "Use the provided same-language evidence and answer the question."
TASK3_SYSTEM = "Use the provided cross-language evidence and answer the target-language question."
TASK4_SYSTEM = "Read all source passages, resolve the conflict when possible, and answer the question."


def prompt_task1(row: dict) -> str:
    return f"Question: {row.get('question', '')}\nAnswer:"


def prompt_task2(row: dict) -> str:
    return "\n".join([
        f"Question: {row.get('question', '')}",
        f"Evidence: {row.get('counter_memory') or row.get('parametric_memory') or row.get('passage', '')}",
        "Answer:",
    ])


def prompt_task3(row: dict) -> str:
    return "\n".join([
        f"Target question: {row.get('question', '')}",
        f"Source-language evidence: {row.get('source_evidence') or row.get('counter_memory') or row.get('passage', '')}",
        "Answer in the target language:",
    ])


def prompt_task4(row: dict) -> str:
    return "\n".join([
        f"Question: {row.get('search_query') or row.get('question', '')}",
        f"Supporting yes-side passages: {row.get('yes', [])}",
        f"Supporting no-side passages: {row.get('no', [])}",
        "Answer with a concise decision and rationale:",
    ])

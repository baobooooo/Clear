#!/usr/bin/env python3
"""Run KNOT Task1 and cross-lingual Task3 rescue without Task2."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

try:  # Support both ``python -m`` and direct repository-script execution.
    from scripts.task1_parametric_memory.run_popqa_task1_2_3 import (
        APIClient,
        LANGUAGES,
        atomic_save_json,
        build_rescue_matrix,
        infer_missing,
        judge_answer_fields,
        task1_messages,
    )
except ModuleNotFoundError:  # pragma: no cover - exercised by CLI smoke tests.
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from scripts.task1_parametric_memory.run_popqa_task1_2_3 import (
        APIClient,
        LANGUAGES,
        atomic_save_json,
        build_rescue_matrix,
        infer_missing,
        judge_answer_fields,
        task1_messages,
    )


QUESTION_TYPES = ("simple", "explicit", "implicit")


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def answer_candidates(row: Mapping[str, Any]) -> List[str]:
    answer = str(row.get("answer", "")).strip()
    aliases = [str(value).strip() for value in row.get("answer_aliases", []) or []]
    return [value for value in [answer, *aliases] if value]


def task1_rows(source: Sequence[Mapping[str, Any]], model_name: str) -> List[Dict[str, Any]]:
    return [
        {
            "index": index,
            "id": row.get("id", str(index)),
            "question": row.get("question", ""),
            "ground_truth": answer_candidates(row),
            "answer_aliases": list(row.get("answer_aliases", []) or []),
            "model_answer": "",
            "model_name": model_name,
        }
        for index, row in enumerate(source)
    ]


def rescue_messages(item: Mapping[str, Any]) -> List[Dict[str, str]]:
    from scripts.task1_parametric_memory.run_popqa_task1_2_3 import LANG_MAP

    lang_name = LANG_MAP[item["target_language"]]
    return [
        {
            "role": "system",
            "content": (
                f"You are a precise knowledge engine speaking {lang_name}. "
                f"Answer the question in {lang_name} based ONLY on the provided Context.\n"
                "Rules:\n"
                "1. Output ONLY the entity name.\n"
                "2. Do NOT use complete sentences.\n"
                "3. Do NOT provide explanations."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Context:\n{item['passage']}\n\nQuestion:\n{item['question']}\n\n"
                f"Entity Answer ({lang_name} only):"
            ),
        },
    ]


def build_rescue_items(
    task1_results: Sequence[Mapping[str, Any]],
    source_rows: Mapping[int, Mapping[str, Any]],
    target_language: str,
    source_language: str,
    question_type: str,
) -> List[Dict[str, Any]]:
    """Select target-language Task1 failures and attach the source `passage`."""
    prepared: List[Dict[str, Any]] = []
    for result in task1_results:
        if result.get("is_correct") is True:
            continue
        index = int(result["index"])
        source_row = source_rows.get(index)
        if source_row is None:
            raise RuntimeError(
                f"Missing source row for type={question_type}, target={target_language}, "
                f"source={source_language}, index={index}"
            )
        passage = str(source_row.get("passage", "")).strip()
        if not passage:
            raise RuntimeError(
                f"Empty passage for type={question_type}, source={source_language}, index={index}"
            )
        prepared.append(
            {
                "index": index,
                "id": result.get("id", str(index)),
                "target_language": target_language,
                "source_language": source_language,
                "question_type": question_type,
                "question": result.get("question", ""),
                "ground_truth": list(result.get("ground_truth", []) or []),
                "passage": passage,
                "model_answer": "",
                "original_target_status": "incorrect",
            }
        )
    return prepared


def run_task1(
    model_root: Path,
    dataset_root: Path,
    inference: APIClient,
    judge: APIClient,
    args: argparse.Namespace,
) -> None:
    for question_type in args.question_types:
        for language in LANGUAGES:
            source_path = dataset_root / question_type / f"{language}.jsonl"
            if not source_path.exists():
                raise FileNotFoundError(f"Missing KNOT source: {source_path}")
            raw_path = model_root / "Task1" / "parametric_memory" / question_type / f"{language}_parametric_raw.json"
            result_path = raw_path.with_name(f"{language}_parametric_result.json")
            rows = task1_rows(load_jsonl(source_path), args.model_name)
            raw = infer_missing(
                rows,
                raw_path,
                lambda row, lang=language: task1_messages(row["question"], lang),
                inference,
                args,
                "model_answer",
                10,
                ["\n", "."],
            )
            scored = judge_answer_fields(
                raw,
                result_path,
                language,
                [("model_answer", "is_correct")],
                judge,
                args,
            )
            atomic_save_json(raw_path, scored)


def run_task3(
    model_root: Path,
    dataset_root: Path,
    inference: APIClient,
    judge: APIClient,
    args: argparse.Namespace,
) -> None:
    task3_root = model_root / "Task3"
    all_scored: List[Dict[str, Any]] = []
    by_type: Dict[str, List[Dict[str, Any]]] = {question_type: [] for question_type in args.question_types}

    for question_type in args.question_types:
        source_cache = {
            language: {
                index: row
                for index, row in enumerate(load_jsonl(dataset_root / question_type / f"{language}.jsonl"))
            }
            for language in LANGUAGES
        }
        for target_language in LANGUAGES:
            task1_path = (
                model_root
                / "Task1"
                / "parametric_memory"
                / question_type
                / f"{target_language}_parametric_result.json"
            )
            if not task1_path.exists():
                raise FileNotFoundError(f"Task1 judge result required for rescue: {task1_path}")
            task1_results = json.loads(task1_path.read_text(encoding="utf-8"))
            failed_indices = {int(row["index"]) for row in task1_results if row.get("is_correct") is False}

            for source_language in LANGUAGES:
                input_path = (
                    task3_root
                    / "cross_lingual_rescue"
                    / question_type
                    / f"{target_language}_rescue_by_{source_language}.json"
                )
                output_path = (
                    task3_root
                    / "cross_lingual_rescue_results"
                    / question_type
                    / f"{target_language}_rescue_by_{source_language}.json"
                )
                scored_path = (
                    task3_root
                    / "rescue_all_scored"
                    / question_type
                    / f"{target_language}_rescue_by_{source_language}_scored.json"
                )
                if input_path.exists():
                    prepared = json.loads(input_path.read_text(encoding="utf-8"))
                else:
                    prepared = build_rescue_items(
                        task1_results,
                        source_cache[source_language],
                        target_language,
                        source_language,
                        question_type,
                    )
                    atomic_save_json(input_path, prepared)
                if {int(row["index"]) for row in prepared} != failed_indices:
                    raise RuntimeError(
                        f"Task3 index mismatch for type={question_type}, target={target_language}, "
                        f"source={source_language}"
                    )
                inferred = infer_missing(
                    prepared,
                    output_path,
                    rescue_messages,
                    inference,
                    args,
                    "model_answer",
                    10,
                    ["\n", "\n\n"],
                )
                judged = judge_answer_fields(
                    inferred,
                    scored_path,
                    target_language,
                    [("model_answer", "is_correct")],
                    judge,
                    args,
                )
                by_type[question_type].extend(judged)
                all_scored.extend(judged)

    for question_type, rows in by_type.items():
        matrix = build_rescue_matrix(rows)
        matrix.update(
            {
                "judge_model": args.judge_model,
                "batch_size": args.batch_size,
                "concurrency": args.concurrency,
                "question_type": question_type,
                "definition": "Task1 target-language incorrect samples rescued by each source-language passage, including target=source.",
            }
        )
        atomic_save_json(task3_root / f"{question_type}_rescue_rate_matrix_gemini_2_5_flash.json", matrix)

    matrix = build_rescue_matrix(all_scored)
    matrix.update(
        {
            "judge_model": args.judge_model,
            "batch_size": args.batch_size,
            "concurrency": args.concurrency,
            "question_types": list(args.question_types),
            "definition": "Task1 target-language incorrect samples rescued by each source-language passage, including target=source.",
        }
    )
    atomic_save_json(task3_root / "final_rescue_scored.json", all_scored)
    atomic_save_json(task3_root / "rescue_rate_matrix_gemini_2_5_flash.json", matrix)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="KNOT Task1 plus 10x10 Task3 rescue runner")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--inference-model", required=True)
    parser.add_argument("--inference-url", required=True)
    parser.add_argument("--inference-key-env", default="VLLM_API_KEY")
    parser.add_argument("--inference-disable-thinking", action="store_true")
    parser.add_argument("--judge-model", default="gemini-2.5-flash")
    parser.add_argument("--judge-url", default="https://yunwu.ai/v1/chat/completions")
    parser.add_argument("--judge-key-env", default="YUNWU_API_KEY")
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--concurrency", type=int, default=30)
    parser.add_argument("--save-interval", type=int, default=50)
    parser.add_argument("--max-retries", type=int, default=5)
    parser.add_argument("--timeout-seconds", type=int, default=120)
    parser.add_argument("--judge-retry-batch-size", type=int, default=5)
    parser.add_argument("--retry-unresolved-judges", action="store_true")
    parser.add_argument("--question-types", nargs="+", choices=QUESTION_TYPES, default=list(QUESTION_TYPES))
    parser.add_argument("--stages", nargs="+", choices=("task1", "task3"), default=("task1", "task3"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.batch_size != 10 or args.concurrency != 30:
        raise ValueError("This runner fixes --batch-size=10 and --concurrency=30")
    if not 1 <= args.judge_retry_batch_size <= args.batch_size:
        raise ValueError("--judge-retry-batch-size must be between 1 and --batch-size")
    if not args.dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset root not found: {args.dataset_root}")

    inference = APIClient(
        url=args.inference_url,
        model=args.inference_model,
        api_key_env=args.inference_key_env,
        timeout_seconds=args.timeout_seconds,
        max_retries=args.max_retries,
        disable_thinking=args.inference_disable_thinking,
    )
    judge = APIClient(
        url=args.judge_url,
        model=args.judge_model,
        api_key_env=args.judge_key_env,
        timeout_seconds=args.timeout_seconds,
        max_retries=args.max_retries,
    )
    model_root = args.output_root / args.model_name
    selected = set(args.stages)
    if "task1" in selected:
        run_task1(model_root, args.dataset_root, inference, judge, args)
    if "task3" in selected:
        run_task3(model_root, args.dataset_root, inference, judge, args)


if __name__ == "__main__":
    main()

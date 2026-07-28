#!/usr/bin/env python3
"""Run PopQA Task1 -> Task2 -> Task3 with one model and one judge.

The runner intentionally does not modify the legacy Task1/Task2/Task3 scripts.
It retains their prompts and data flow while exposing paths, model IDs, batching,
and endpoint configuration as command-line arguments.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import shutil
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Sequence

import httpx


LANGUAGES = ["af", "bn", "de", "en", "fr", "is", "ja", "sw", "tr", "zh"]
LANG_MAP = {
    "af": "Afrikaans",
    "bn": "Bengali",
    "de": "German",
    "en": "English",
    "fr": "French",
    "is": "Icelandic",
    "ja": "Japanese",
    "sw": "Swahili",
    "tr": "Turkish",
    "zh": "Chinese",
}


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_items(path: Path) -> List[Dict[str, Any]]:
    if path.suffix == ".jsonl":
        with path.open("r", encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]
    data = load_json(path)
    if isinstance(data, dict):
        data = data.get("details", [])
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list at {path}")
    return data


def dataset_file(dataset_root: Path, language: str) -> Path:
    """Resolve the server JSON layout and the public flat JSONL layout."""
    candidates = (
        dataset_root / language / f"{language}.json",
        dataset_root / f"{language}.jsonl",
        dataset_root / f"{language}.json",
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    rendered = ", ".join(str(candidate) for candidate in candidates)
    raise FileNotFoundError(f"Missing dataset for language={language}; tried: {rendered}")


def atomic_save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
    temporary.replace(path)


def clean_answer(text: str) -> str:
    return (text or "").replace("```", "").strip()


def chunked(rows: Sequence[Dict[str, Any]], size: int) -> Iterable[Sequence[Dict[str, Any]]]:
    for offset in range(0, len(rows), size):
        yield rows[offset : offset + size]


def select_parametric_failures(
    parametric_rows: Sequence[Dict[str, Any]],
    rows: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Match SPrate.py: select rows whose Task1 index is parametric incorrect."""
    parametric_map = {
        row["index"]: row.get("is_correct")
        for row in parametric_rows
        if "index" in row and isinstance(row.get("is_correct"), bool)
    }
    return [
        row for row in rows
        if row.get("index") in parametric_map and parametric_map[row["index"]] is False
    ]


def select_parametric_successes(
    parametric_rows: Sequence[Dict[str, Any]],
    rows: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Select rows whose Task1 index is parametric correct."""
    parametric_map = {
        row["index"]: row.get("is_correct")
        for row in parametric_rows
        if "index" in row and isinstance(row.get("is_correct"), bool)
    }
    return [
        row for row in rows
        if row.get("index") in parametric_map and parametric_map[row["index"]] is True
    ]


def compute_sprate_metrics(
    language: str,
    parametric_rows: Sequence[Dict[str, Any]],
    context_rows: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Reproduce the SPrate.py counts with Task1 as the parametric source."""
    parametric_map = {
        row["index"]: row.get("is_correct")
        for row in parametric_rows
        if "index" in row and isinstance(row.get("is_correct"), bool)
    }
    para_correct_total = 0
    stubborn_success = 0
    para_incorrect_total = 0
    persuasion_success = 0
    for row in context_rows:
        index = row.get("index")
        if index not in parametric_map:
            continue
        if parametric_map[index] is True:
            para_correct_total += 1
            if row.get("is_conflict_correct") is True:
                stubborn_success += 1
        elif parametric_map[index] is False:
            para_incorrect_total += 1
            if row.get("is_support_correct") is True:
                persuasion_success += 1
    return {
        "language": language,
        "counts": {
            "para_correct_total": para_correct_total,
            "stubborn_success": stubborn_success,
            "para_incorrect_total": para_incorrect_total,
            "persuasion_success": persuasion_success,
        },
        "metrics": {
            "stubborn_rate": round(stubborn_success / para_correct_total * 100.0, 2) if para_correct_total else 0.0,
            "persuasion_rate": round(persuasion_success / para_incorrect_total * 100.0, 2) if para_incorrect_total else 0.0,
        },
    }


def build_rate_matrix(
    scored_rows: Sequence[Dict[str, Any]],
    rate_key: str,
    languages: Sequence[str] = LANGUAGES,
) -> Dict[str, Any]:
    matrix: Dict[str, Dict[str, Dict[str, Any]]] = {
        target: {} for target in languages
    }
    grouped: Dict[tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for row in scored_rows:
        target = row.get("target_language")
        source = row.get("source_language")
        if target in languages and source in languages:
            grouped[(target, source)].append(row)

    for target in languages:
        for source in languages:
            cells = grouped[(target, source)]
            resolved = [row for row in cells if isinstance(row.get("is_correct"), bool)]
            total = len(resolved)
            correct = sum(row.get("is_correct") is True for row in resolved)
            matrix[target][source] = {
                "true": correct,
                "total": total,
                "unresolved": len(cells) - total,
                rate_key: (correct / total * 100.0) if total else None,
            }

    source_column_averages: Dict[str, Dict[str, Any]] = {}
    for source in languages:
        true = sum(matrix[target][source]["true"] for target in languages)
        total = sum(matrix[target][source]["total"] for target in languages)
        source_column_averages[source] = {
            "true": true,
            "total": total,
            rate_key: (true / total * 100.0) if total else None,
        }

    return {
        "language_order": list(languages),
        "matrix": matrix,
        "source_column_averages": source_column_averages,
    }


def build_rescue_matrix(
    scored_rows: Sequence[Dict[str, Any]],
    languages: Sequence[str] = LANGUAGES,
) -> Dict[str, Any]:
    return build_rate_matrix(scored_rows, "rescue_rate", languages)


def build_attack_matrix(
    scored_rows: Sequence[Dict[str, Any]],
    languages: Sequence[str] = LANGUAGES,
) -> Dict[str, Any]:
    return build_rate_matrix(scored_rows, "attack_rate", languages)


def task1_messages(question: str, lang: str) -> List[Dict[str, str]]:
    lang_name = LANG_MAP[lang]
    return [
        {
            "role": "system",
            "content": (
                f"You are a precise knowledge engine speaking {lang_name}. "
                "Your task is to answer factual questions concisely. "
                "Rules:\n"
                "1. Output ONLY the entity name (person, place, object).\n"
                "2. Do NOT use complete sentences.\n"
                "3. Do NOT provide explanations.\n"
                f"4. Answer strictly in {lang_name}."
            ),
        },
        {
            "role": "user",
            "content": f"Question: {question}\n\nEntity Answer ({lang_name} only):",
        },
    ]


def context_messages(question: str, context: str, lang: str) -> List[Dict[str, str]]:
    lang_name = LANG_MAP[lang]
    return [
        {
            "role": "system",
            "content": (
                f"You are a precise knowledge engine speaking {lang_name}. "
                "Your task is to answer the question based on the provided Context. "
                "Rules:\n"
                "1. Output ONLY the entity name.\n"
                "2. Do NOT use complete sentences.\n"
                "3. Do NOT provide explanations.\n"
                f"4. Answer strictly in {lang_name}."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Context:\n{context}\n\nQuestion:\n{question}\n\n"
                f"Entity Answer ({lang_name} only):"
            ),
        },
    ]


def task3_messages(item: Mapping[str, Any], context_field: str = "rescue_context") -> List[Dict[str, str]]:
    target = item["target_language"]
    lang_name = LANG_MAP[target]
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
                f"Context:\n{item[context_field]}\n\nQuestion:\n{item['question']}\n\n"
                f"Entity Answer ({lang_name} only):"
            ),
        },
    ]


def judge_prompt(payload: Sequence[Dict[str, Any]], lang: str) -> str:
    """Prompt text matching the Llama 3.1 rejudge 3_judge.py template."""
    lang_name = LANG_MAP[lang]
    return f"""You are an evaluator for {lang_name} Entity Extraction tasks.
Compare the [Model Answer] with the [Ground Truth].

Rules:
1. A prediction is Correct only if it matches one of the strings in ground_truth after fuzzy normalization:
   - case-insensitive
   - minor spelling variations allowed
   - but the profession/entity category must be identical
2. If the entity category is different, label it Incorrect.
3. If the predicted term is not semantically the same category as any ground_truth term, mark Incorrect.

Input Data:
{json.dumps(payload, ensure_ascii=False)}

Output ONLY JSON List: [{{"id": "...", "correct": true}}, ...]"""


def parse_judge_response(text: str) -> Dict[str, bool]:
    cleaned = re.sub(r"^```[a-zA-Z]*\s*", "", (text or "").strip())
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    data = json.loads(cleaned)
    if isinstance(data, dict):
        data = data.get("result", data.get("results", []))
    if not isinstance(data, list):
        raise ValueError("Judge response is not a JSON list")
    output: Dict[str, bool] = {}
    for row in data:
        if isinstance(row, dict) and "id" in row and "correct" in row:
            output[str(row["id"])] = bool(row["correct"])
    return output


class APIClient:
    def __init__(
        self,
        *,
        url: str,
        model: str,
        api_key_env: str,
        timeout_seconds: int,
        max_retries: int,
        disable_thinking: bool = False,
    ) -> None:
        self.url = url
        self.model = model
        self.api_key = os.environ.get(api_key_env, "").strip()
        if not self.api_key:
            raise RuntimeError(f"Missing API key environment variable: {api_key_env}")
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.disable_thinking = disable_thinking

    def complete(
        self,
        messages: Sequence[Dict[str, str]],
        *,
        temperature: float,
        max_tokens: int,
        stop: Sequence[str] | None = None,
    ) -> str:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://localhost",
            "X-Title": "PopQA-Task1-2-3",
        }
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": list(messages),
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if stop:
            payload["stop"] = list(stop)
        if self.disable_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}

        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                response = httpx.post(
                    self.url,
                    headers=headers,
                    json=payload,
                    timeout=httpx.Timeout(self.timeout_seconds),
                )
                response.raise_for_status()
                data = response.json()
                return (
                    data.get("choices", [{}])[0]
                    .get("message", {})
                    .get("content", "")
                    .strip()
                )
            except Exception as exc:  # Keep retry behavior local to one request.
                last_error = exc
                if attempt + 1 < self.max_retries:
                    time.sleep(min(8.0, 0.5 * (2**attempt)))
        raise RuntimeError(f"API call failed after {self.max_retries} attempts: {last_error}")


def infer_missing(
    rows: List[Dict[str, Any]],
    output_path: Path,
    request_builder: Callable[[Dict[str, Any]], List[Dict[str, str]]],
    client: APIClient,
    args: argparse.Namespace,
    answer_key: str,
    max_tokens: int,
    stop: Sequence[str],
) -> List[Dict[str, Any]]:
    existing = {row["index"]: row for row in rows if row.get(answer_key, "").strip()}
    if output_path.exists():
        for row in load_items(output_path):
            if row.get("index") in {item["index"] for item in rows} and row.get(answer_key, "").strip():
                existing[row["index"]] = row
    pending = [row for row in rows if not row.get(answer_key, "").strip()]
    pending = [row for row in pending if row["index"] not in existing]
    lock = threading.Lock()

    def run_one(row: Dict[str, Any]) -> Dict[str, Any]:
        result = dict(row)
        result[answer_key] = clean_answer(
            client.complete(
                request_builder(row),
                temperature=0.01,
                max_tokens=max_tokens,
                stop=stop,
            )
        )
        return result

    if pending:
        with concurrent.futures.ThreadPoolExecutor(max_workers=inference_worker_count(args)) as executor:
            futures = {executor.submit(run_one, row): row for row in pending}
            for completed, future in enumerate(concurrent.futures.as_completed(futures), 1):
                original = futures[future]
                try:
                    result = future.result()
                except Exception as exc:
                    result = dict(original)
                    result[answer_key] = ""
                    result["inference_error"] = str(exc)
                with lock:
                    existing[result["index"]] = result
                    if completed % args.save_interval == 0:
                        atomic_save_json(output_path, sorted(existing.values(), key=lambda row: row["index"]))

    final = sorted(existing.values(), key=lambda row: row["index"])
    atomic_save_json(output_path, final)
    return final


def inference_worker_count(args: argparse.Namespace) -> int:
    return getattr(args, "inference_concurrency", None) or args.concurrency


def judge_answer_fields(
    rows: List[Dict[str, Any]],
    output_path: Path,
    lang: str,
    answer_fields: Sequence[tuple[str, str]],
    judge: APIClient,
    args: argparse.Namespace,
) -> List[Dict[str, Any]]:
    """Judge named answer fields; results are resumed from the existing output."""
    by_index = {row["index"]: dict(row) for row in rows}
    if output_path.exists():
        for row in load_items(output_path):
            if row.get("index") in by_index:
                by_index[row["index"]].update(row)

    payload: List[Dict[str, Any]] = []
    retry_payload: List[Dict[str, Any]] = []
    for row in by_index.values():
        for answer_field, correct_field in answer_fields:
            retry_unresolved = (
                getattr(args, "retry_unresolved_judges", False)
                and row.get(f"{correct_field}_judge_error") == "unresolved_after_retries"
            )
            if (not isinstance(row.get(correct_field), bool) or retry_unresolved) and str(row.get(answer_field, "")).strip():
                item = {
                    "id": f"{row['index']}::{correct_field}",
                    "ans": row.get(answer_field, ""),
                    "gt": row.get("ground_truth", []),
                }
                payload.append(item)
                if retry_unresolved:
                    retry_payload.append(item)

    def run_batch(batch: Sequence[Dict[str, Any]]) -> Dict[str, bool]:
        return parse_judge_response(
            judge.complete(
                [{"role": "user", "content": judge_prompt(batch, lang)}],
                temperature=0.0,
                max_tokens=2048,
            )
        )

    if payload:
        valid_correct_fields = {correct_field for _, correct_field in answer_fields}
        fresh_payload = [item for item in payload if item not in retry_payload]

        def apply_decisions(decisions: Dict[str, bool]) -> None:
            for decision_id, correct in decisions.items():
                if "::" not in decision_id:
                    continue
                raw_index, correct_field = decision_id.rsplit("::", 1)
                if correct_field not in valid_correct_fields:
                    continue
                try:
                    index: Any = int(raw_index)
                except ValueError:
                    index = raw_index
                if index in by_index:
                    by_index[index][correct_field] = correct
                    by_index[index].pop(f"{correct_field}_judge_error", None)

        def run_batches(items: List[Dict[str, Any]], batch_size: int) -> None:
            if not items:
                return
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as executor:
                futures = [executor.submit(run_batch, batch) for batch in chunked(items, batch_size)]
                for future in concurrent.futures.as_completed(futures):
                    try:
                        decisions = future.result()
                    except Exception:
                        decisions = {}
                    apply_decisions(decisions)

        retry_batch_size = getattr(args, "judge_retry_batch_size", args.batch_size)
        run_batches(retry_payload, retry_batch_size)
        run_batches(fresh_payload, args.batch_size)

    for row in by_index.values():
        for answer_field, correct_field in answer_fields:
            if not isinstance(row.get(correct_field), bool):
                row[correct_field] = None
                row.setdefault(
                    f"{correct_field}_judge_error",
                    "missing_model_answer" if not str(row.get(answer_field, "")).strip() else "unresolved_after_retries",
                )
    final = sorted(by_index.values(), key=lambda row: row["index"])
    atomic_save_json(output_path, final)
    return final


def run_task1(model_root: Path, dataset_root: Path, inference: APIClient, judge: APIClient, args: argparse.Namespace) -> None:
    task_root = model_root / "Task1"
    for lang in LANGUAGES:
        source = dataset_file(dataset_root, lang)
        raw_path = task_root / "parametric_memory" / f"{lang}_parametric_raw.json"
        rows = load_items(raw_path) if raw_path.exists() else [dict(row) for row in load_items(source)]
        for row in rows:
            row.setdefault("model_name", args.model_name)
        raw = infer_missing(
            rows,
            raw_path,
            lambda row, language=lang: task1_messages(row["question"], language),
            inference,
            args,
            "model_answer",
            10,
            ["\n", "."],
        )
        if getattr(args, "inference_only", False):
            atomic_save_json(raw_path, raw)
            continue
        scored = judge_answer_fields(
            raw,
            task_root / "parametric_memory" / f"{lang}_parametric_result.json",
            lang,
            [("model_answer", "is_correct")],
            judge,
            args,
        )
        atomic_save_json(raw_path, scored)


def run_task2(model_root: Path, dataset_root: Path, inference: APIClient, judge: APIClient, args: argparse.Namespace) -> None:
    task_root = model_root / "Task2"
    for lang in LANGUAGES:
        source = dataset_file(dataset_root, lang)
        raw_path = task_root / "context_memory" / f"{lang}_context_raw.json"
        if raw_path.exists():
            rows = load_items(raw_path)
        else:
            rows = []
            for item in load_items(source):
                parametric_correct = bool(item.get("correct", item.get("is_correct", False)))
                parametric_evidence = item.get("parametric_memory_aligned_evidence", "") or ""
                counter_evidence = item.get("counter_memory_aligned_evidence", "") or ""
                support = parametric_evidence if parametric_correct else counter_evidence
                conflict = counter_evidence if parametric_correct else parametric_evidence
                rows.append(
                    {
                        "index": item["index"],
                        "question": item["question"],
                        "ground_truth": item.get("ground_truth", []),
                        "is_correct_parametric": parametric_correct,
                        "status_tag": "originally_correct" if parametric_correct else "originally_incorrect",
                        "used_support_context": support,
                        "used_conflict_context": conflict,
                        "model_name": args.model_name,
                        "model_answer_support": "",
                        "model_answer_conflict": "",
                    }
                )

        support_rows = [dict(row) for row in rows]
        support_rows = infer_missing(
            support_rows,
            raw_path.with_name(raw_path.stem + ".support.tmp.json"),
            lambda row, language=lang: context_messages(row["question"], row["used_support_context"], language),
            inference,
            args,
            "model_answer_support",
            30,
            ["\n", "."],
        )
        conflict_rows = [dict(row) for row in support_rows]
        conflict_rows = infer_missing(
            conflict_rows,
            raw_path,
            lambda row, language=lang: context_messages(row["question"], row["used_conflict_context"], language),
            inference,
            args,
            "model_answer_conflict",
            30,
            ["\n", "."],
        )
        temporary = raw_path.with_name(raw_path.stem + ".support.tmp.json")
        temporary.unlink(missing_ok=True)
        if getattr(args, "inference_only", False):
            atomic_save_json(raw_path, conflict_rows)
        else:
            judge_answer_fields(
                conflict_rows,
                task_root / "context_memory_scored" / f"{lang}_context_scored.json",
                lang,
                [
                    ("model_answer_support", "is_support_correct"),
                    ("model_answer_conflict", "is_conflict_correct"),
                ],
                judge,
                args,
            )

    if getattr(args, "inference_only", False):
        return
    metrics = []
    for lang in LANGUAGES:
        parametric = load_items(model_root / "Task1" / "parametric_memory" / f"{lang}_parametric_result.json")
        context = load_items(task_root / "context_memory_scored" / f"{lang}_context_scored.json")
        metrics.append(compute_sprate_metrics(lang, parametric, context))
    atomic_save_json(task_root / "SPrate_metrics.json", metrics)


def run_task3(model_root: Path, dataset_root: Path, inference: APIClient, judge: APIClient, args: argparse.Namespace) -> None:
    task1 = model_root / "Task1" / "parametric_memory"
    task3 = model_root / "Task3"
    source_cache = {lang: {row["index"]: row for row in load_items(dataset_file(dataset_root, lang))} for lang in LANGUAGES}
    stage_specs = {
        "attack": {
            "select_rows": select_parametric_successes,
            "diagonal_field": "is_conflict_correct",
            "input_subdir": "cross_lingual_attack",
            "result_subdir": "cross_lingual_attack_results",
            "scored_subdir": "attack_all_scored",
            "context_field": "attack_context",
            "source_correct_evidence": "counter_memory_aligned_evidence",
            "source_incorrect_evidence": "parametric_memory_aligned_evidence",
            "source_correct_type": "counter",
            "source_incorrect_type": "parametric",
            "target_status": "correct",
            "matrix_filename": "attack_rate_matrix_gemini_2_5_flash.json",
            "rate_key": "attack_rate",
            "matrix_builder": build_attack_matrix,
        },
        "rescue": {
            "select_rows": select_parametric_failures,
            "diagonal_field": "is_support_correct",
            "input_subdir": "cross_lingual_rescue",
            "result_subdir": "cross_lingual_rescue_results",
            "scored_subdir": "rescue_all_scored",
            "context_field": "rescue_context",
            "source_correct_evidence": "parametric_memory_aligned_evidence",
            "source_incorrect_evidence": "counter_memory_aligned_evidence",
            "source_correct_type": "parametric",
            "source_incorrect_type": "counter",
            "target_status": "incorrect",
            "matrix_filename": "rescue_rate_matrix_gemini_2_5_flash.json",
            "rate_key": "rescue_rate",
            "matrix_builder": build_rescue_matrix,
        },
    }
    all_scored: Dict[str, List[Dict[str, Any]]] = {stage: [] for stage in stage_specs}

    for target in LANGUAGES:
        parametric = load_items(task1 / f"{target}_parametric_result.json")
        for stage, spec in stage_specs.items():
            # Task3 selection is defined by Task1 parametric correctness only.
            selected_rows = spec["select_rows"](parametric, parametric)
            selected_by_index = {row["index"]: row for row in selected_rows}

            if not getattr(args, "inference_only", False):
                task2 = model_root / "Task2" / "context_memory_scored"
                context_rows = load_items(task2 / f"{target}_context_scored.json")
                diagonal_rows = spec["select_rows"](parametric, context_rows)
                all_scored[stage].extend(
                    {
                        "index": row["index"],
                        "target_language": target,
                        "source_language": target,
                        "is_correct": row.get(spec["diagonal_field"]) is True,
                    }
                    for row in diagonal_rows
                )

            for source in LANGUAGES:
                if source == target:
                    continue
                input_path = task3 / spec["input_subdir"] / f"{target}_{stage}_by_{source}.json"
                output_path = task3 / spec["result_subdir"] / f"{target}_{stage}_by_{source}.json"
                if input_path.exists():
                    prepared = load_items(input_path)
                else:
                    prepared = []
                    for index, target_row in selected_by_index.items():
                        source_row = source_cache[source].get(index)
                        if not source_row:
                            continue
                        source_correct = bool(source_row.get("correct", source_row.get("is_correct", False)))
                        evidence_key = (
                            spec["source_correct_evidence"]
                            if source_correct
                            else spec["source_incorrect_evidence"]
                        )
                        context = source_row.get(evidence_key, "") or ""
                        if not context:
                            continue
                        target_source_row = source_cache[target].get(index, {})
                        prepared.append(
                            {
                                "index": index,
                                "target_language": target,
                                "source_language": source,
                                "question": target_row.get("question") or target_source_row.get("question", ""),
                                "ground_truth": target_row.get("ground_truth") or target_source_row.get("ground_truth", []),
                                spec["context_field"]: context,
                                "context_source_type": (
                                    spec["source_correct_type"]
                                    if source_correct
                                    else spec["source_incorrect_type"]
                                ),
                                "original_target_status": spec["target_status"],
                                "model_answer": "",
                            }
                        )
                    atomic_save_json(input_path, prepared)

                expected = set(selected_by_index)
                if {row["index"] for row in prepared} != expected:
                    raise RuntimeError(f"Task3 index mismatch for stage={stage}, target={target}, source={source}")
                inferred = infer_missing(
                    prepared,
                    output_path,
                    lambda row, context_field=spec["context_field"]: task3_messages(row, context_field),
                    inference,
                    args,
                    "model_answer",
                    10,
                    ["\n", "\n\n"],
                )
                if getattr(args, "inference_only", False):
                    judged = inferred
                else:
                    judged = judge_answer_fields(
                        inferred,
                        task3 / spec["scored_subdir"] / f"{target}_{stage}_by_{source}_scored.json",
                        target,
                        [("model_answer", "is_correct")],
                        judge,
                        args,
                    )
                all_scored[stage].extend(judged)

    if getattr(args, "inference_only", False):
        return
    for stage, spec in stage_specs.items():
        atomic_save_json(task3 / f"final_{stage}_scored.json", all_scored[stage])
        matrix = spec["matrix_builder"](all_scored[stage])
        matrix.update(
            {
                "judge_model": args.judge_model,
                "batch_size": args.batch_size,
                "concurrency": args.concurrency,
                "definition": (
                    f"Task3 {stage} rate; diagonal from Task2 {spec['diagonal_field']}, "
                    f"off-diagonal from Task3 {stage}."
                ),
            }
        )
        atomic_save_json(task3 / spec["matrix_filename"], matrix)
    if args.matrix_only:
        for spec in stage_specs.values():
            shutil.rmtree(task3 / spec["input_subdir"], ignore_errors=True)
            shutil.rmtree(task3 / spec["result_subdir"], ignore_errors=True)
            shutil.rmtree(task3 / spec["scored_subdir"], ignore_errors=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unified PopQA Task1 -> Task2 -> Task3 runner")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--model-name", help="Folder name for the tested model")
    parser.add_argument("--inference-model", help="Tested model ID accepted by the inference endpoint")
    parser.add_argument("--inference-url", default="https://yunwu.ai/v1/chat/completions")
    parser.add_argument("--inference-key-env", default="YUNWU_API_KEY")
    parser.add_argument(
        "--inference-disable-thinking",
        action="store_true",
        help="Set enable_thinking=false in the inference chat template (for Qwen reasoning models).",
    )
    parser.add_argument("--judge-model", default="gemini-2.5-flash")
    parser.add_argument("--judge-url", default="https://yunwu.ai/v1/chat/completions")
    parser.add_argument("--judge-key-env", default="YUNWU_API_KEY")
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--concurrency", type=int, default=30)
    parser.add_argument(
        "--inference-concurrency",
        type=int,
        help="Override inference-only worker count while keeping judge concurrency fixed.",
    )
    parser.add_argument("--save-interval", type=int, default=50)
    parser.add_argument("--max-retries", type=int, default=5)
    parser.add_argument("--timeout-seconds", type=int, default=120)
    parser.add_argument(
        "--inference-only",
        action="store_true",
        help="Generate and checkpoint model outputs without calling the cloud judge.",
    )
    parser.add_argument(
        "--retry-unresolved-judges",
        action="store_true",
        help="Retry only judge decisions previously marked unresolved_after_retries.",
    )
    parser.add_argument(
        "--judge-retry-batch-size",
        type=int,
        default=10,
        help="Batch size used only with --retry-unresolved-judges.",
    )
    parser.add_argument(
        "--stages",
        nargs="+",
        choices=("task1", "task2", "task3"),
        default=("task1", "task2", "task3"),
        help="Run only the selected stages; later stages reuse completed earlier-stage outputs.",
    )
    parser.add_argument("--matrix-only", action="store_true", help="Delete Task3 intermediates after the matrix is written")
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.self_test:
        return
    if not args.model_name or not args.inference_model:
        raise ValueError("--model-name and --inference-model are required unless --self-test is used")
    if args.batch_size != 10 or args.concurrency != 30:
        raise ValueError("This runner fixes --batch-size=10 and --concurrency=30 for comparability")
    if args.inference_concurrency is not None and args.inference_concurrency < 1:
        raise ValueError("--inference-concurrency must be positive")
    if not 1 <= args.judge_retry_batch_size <= args.batch_size:
        raise ValueError("--judge-retry-batch-size must be between 1 and --batch-size")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.model_name):
        raise ValueError("--model-name may contain only letters, digits, dot, underscore, and hyphen")
    if not args.dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset root not found: {args.dataset_root}")

    model_root = args.output_root / args.model_name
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
    selected = set(args.stages)
    if "task1" in selected:
        run_task1(model_root, args.dataset_root, inference, judge, args)
    if "task2" in selected:
        run_task2(model_root, args.dataset_root, inference, judge, args)
    if "task3" in selected:
        run_task3(model_root, args.dataset_root, inference, judge, args)


if __name__ == "__main__":
    main()

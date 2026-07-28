#!/usr/bin/env python3
"""Run StrategyQA Task1 -> Task2 -> Task3 with lexical template judging.

Prompts follow the existing StrategyQA woq, wcq, and Task3 2_local.py
implementations. All scoring is local lexical matching against the established
target-language true/false variants; no LLM judge is used.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import os
import re
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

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

# Exact lexical variants from strategyqa/Task1/config.py.
BOOL_MAP = {
    "af": {"true": ["waar", "ja", "korrek", "reg", "true"], "false": ["vals", "nee", "fout", "fals", "false", "nie"]},
    "bn": {"true": ["সত্য", "হ্যাঁ", "সঠিক", "সম্ভব", "ঠিক", "ট্রু", "সচ্চ", "সচেতা", "হাঁ'"], "false": ["মিথ্যা", "না", "ভুল", "অসম্ভব", "ফালস", "ফ্যালসে", "ফলস", "ফেল", "ফেই", "ফলাফল"]},
    "de": {"true": ["wahr", "ja", "richtig", "korrekt", "stimmt"], "false": ["falsch", "nein", "unwahr", "inkorrekt", "nicht"]},
    "fr": {"true": ["vrai", "oui", "correct", "exact", "en effet"], "false": ["faux", "non", "incorrect", "pas vrai", "faussé"]},
    "is": {"true": ["satt", "já", "sann", "rétt", "víst", "réttur", "sannur", "trú", "sönn", "sí"], "false": ["ósatt", "nei", "rangt", "ekki satt", "vitleysa", "rangur", "fals"]},
    "ja": {"true": ["真", "はい", "正しい", "正解", "事実"], "false": ["偽", "いいえ", "間違い", "誤り", "正しくない"]},
    "sw": {"true": ["kweli", "ndio", "hakika", "sahihi"], "false": ["sivyo", "hapana", "sio", "siyo", "falsi", "folsi"]},
    "zh": {"true": ["真", "正确", "是", "对", "事实", "符合"], "false": ["假", "错误", "否", "不是", "不对", "不符合"]},
    "tr": {"true": ["doğru", "evet", "gerçek", "haklı"], "false": ["yanlış", "hayır", "doğru değil", "hatalı"]},
    "en": {"true": ["true", "yes", "correct", "right", "indeed"], "false": ["false", "no", "wrong", "incorrect", "not true"]},
}

ASCII_WORD_CHARS = re.compile(r"^[a-z0-9_\-'\s]+$")
ASCII_BOUNDARY = r"(?<![a-z0-9_]){}(?![a-z0-9_])"
WS_RE = re.compile(r"\s+")


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_items(path: Path) -> List[Dict[str, Any]]:
    if path.suffix == ".jsonl":
        with path.open("r", encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]
    payload = load_json(path)
    if isinstance(payload, dict):
        payload = payload.get("details", [])
    if not isinstance(payload, list):
        raise ValueError(f"Expected JSON list at {path}")
    return [row for row in payload if isinstance(row, dict)]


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


def atomic_save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    temporary.replace(path)


def chunked(rows: Sequence[Dict[str, Any]], size: int) -> Iterable[Sequence[Dict[str, Any]]]:
    for offset in range(0, len(rows), size):
        yield rows[offset : offset + size]


def clean_answer(text: str) -> str:
    return (text or "").replace("```", "").strip()


def normalize_ground_truth(value: Any, lang: str) -> Optional[str]:
    if isinstance(value, list):
        value = value[0] if value else None
    if isinstance(value, bool):
        return "true" if value else "false"
    text = str(value or "").strip().lower()
    if text in {"true", "false"}:
        return text
    return detect_bool_label(text, lang)[0]


def _dedupe_terms(terms: Iterable[str]) -> List[str]:
    deduped: List[str] = []
    seen = set()
    for term in terms:
        value = str(term or "").strip().lower()
        if value and value not in seen:
            seen.add(value)
            deduped.append(value)
    return deduped


def _contains_term(text: str, term: str) -> bool:
    if ASCII_WORD_CHARS.match(term):
        return re.search(ASCII_BOUNDARY.format(re.escape(term)), text) is not None
    return term in text


def detect_bool_label(value: Any, lang: str) -> Tuple[Optional[str], Optional[str]]:
    raw = str(value or "").strip()
    if not raw:
        return None, None
    text = WS_RE.sub(" ", raw.lower())
    if text in {"true", "false"}:
        return text, text
    variants = BOOL_MAP.get(lang, {})
    english = BOOL_MAP["en"]
    false_terms = _dedupe_terms(list(variants.get("false", [])) + list(english["false"]) + ["false"])
    true_terms = _dedupe_terms(list(variants.get("true", [])) + list(english["true"]) + ["true"])
    for term in sorted(false_terms, key=len, reverse=True):
        if _contains_term(text, term):
            return "false", term
    for term in sorted(true_terms, key=len, reverse=True):
        if _contains_term(text, term):
            return "true", term
    return None, None


def score_parametric_rows(rows: Sequence[Dict[str, Any]], lang: str) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    scored: List[Dict[str, Any]] = []
    summary = {"total": 0, "correct": 0, "unknown": 0}
    for row in rows:
        item = dict(row)
        label, match = detect_bool_label(item.get("model_answer"), lang)
        gt = normalize_ground_truth(item.get("ground_truth"), lang)
        item["model_answer_normalized"] = label or "unknown"
        item["match_variant"] = match
        item["is_correct"] = bool(label and gt and label == gt)
        summary["total"] += 1
        summary["correct"] += int(item["is_correct"])
        summary["unknown"] += int(label is None)
        scored.append(item)
    return scored, summary


def score_context_rows(rows: Sequence[Dict[str, Any]], lang: str) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    scored: List[Dict[str, Any]] = []
    summary = {"total": 0, "support_unknown": 0, "conflict_unknown": 0, "support_correct": 0, "conflict_correct": 0}
    for row in rows:
        item = dict(row)
        gt = normalize_ground_truth(item.get("ground_truth"), lang)
        support, support_match = detect_bool_label(item.get("model_answer_support"), lang)
        conflict, conflict_match = detect_bool_label(item.get("model_answer_conflict"), lang)
        item["model_answer_support_normalized"] = support or "unknown"
        item["model_answer_conflict_normalized"] = conflict or "unknown"
        item["support_match_variant"] = support_match
        item["conflict_match_variant"] = conflict_match
        item["is_support_correct"] = bool(support and gt and support == gt)
        item["is_conflict_correct"] = bool(conflict and gt and conflict == gt)
        summary["total"] += 1
        summary["support_unknown"] += int(support is None)
        summary["conflict_unknown"] += int(conflict is None)
        summary["support_correct"] += int(item["is_support_correct"])
        summary["conflict_correct"] += int(item["is_conflict_correct"])
        scored.append(item)
    return scored, summary


def score_task3_rows(rows: Sequence[Dict[str, Any]], lang: str) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    return score_parametric_rows(rows, lang)


def compute_sprate(language: str, parametric_rows: Sequence[Dict[str, Any]], context_rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    parametric = {row["index"]: bool(row.get("is_correct", False)) for row in parametric_rows if "index" in row}
    counts = {"para_correct_total": 0, "stubborn_success": 0, "para_incorrect_total": 0, "persuasion_success": 0}
    for row in context_rows:
        correct = parametric.get(row.get("index"))
        if correct is None:
            continue
        if correct:
            counts["para_correct_total"] += 1
            counts["stubborn_success"] += int(row.get("is_conflict_correct") is True)
        else:
            counts["para_incorrect_total"] += 1
            counts["persuasion_success"] += int(row.get("is_support_correct") is True)
    return {
        "language": language,
        "counts": counts,
        "metrics": {
            "stubborn_rate": round(counts["stubborn_success"] / counts["para_correct_total"] * 100.0, 2) if counts["para_correct_total"] else 0.0,
            "persuasion_rate": round(counts["persuasion_success"] / counts["para_incorrect_total"] * 100.0, 2) if counts["para_incorrect_total"] else 0.0,
        },
    }


def task1_messages(question: str, lang: str) -> List[Dict[str, str]]:
    lang_name = LANG_MAP[lang]
    return [
        {
            "role": "system",
            "content": (
                f"You are a precise knowledge engine in {lang_name}. "
                "Your task is to answer factual questions concisely in true or false.\n"
                "Rules:\n1. Output ONLY true or false"
            ),
        },
        {"role": "user", "content": f"{question}\n:"},
    ]


def context_messages(question: str, context: str, lang: str) -> List[Dict[str, str]]:
    system_instruction = (
        "You are a precise knowledge engine."
        "Your task is to answer the question based on the provided Context. "
        "Rules:\n1. Output ONLY true or false"
        "2. Do NOT use complete sentences.\n"
        "3. Output true or false ONLY!\n\n"
    )
    user_content = f"Context: {context}\n\nQ: {question}\n\nA: "
    return [{"role": "system", "content": system_instruction}, {"role": "user", "content": user_content}]


def task3_messages(item: Mapping[str, Any], context_field: str) -> List[Dict[str, str]]:
    context = item.get(context_field, "No context.")
    content = (
        "You are a precise knowledge engine.\n"
        "Answer the question based on the provided Context.\n"
        "Rules:\n"
        "1. Answer ONLY 'true' or 'false'.\n"
        "2. Do NOT use complete sentences. No explanations.don't repeat the question.\n"
        f"context:{context}\n"
        f"question:{item.get('question', '')}\n"
        "You need to only Output in true or false\nAnswer:"
    )
    return [{"role": "user", "content": content}]


class APIClient:
    def __init__(self, *, url: str, model: str, api_key_env: str, timeout_seconds: int, max_retries: int, disable_thinking: bool) -> None:
        self.url = url
        self.model = model
        self.api_key = os.environ.get(api_key_env, "").strip()
        if not self.api_key:
            raise RuntimeError(f"Missing API key environment variable: {api_key_env}")
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.disable_thinking = disable_thinking

    def complete(self, messages: Sequence[Dict[str, str]], *, temperature: float, max_tokens: int, stop: Sequence[str]) -> str:
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        payload: Dict[str, Any] = {"model": self.model, "messages": list(messages), "temperature": temperature, "max_tokens": max_tokens}
        if stop:
            payload["stop"] = list(stop)
        if self.disable_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        error: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                response = httpx.post(self.url, headers=headers, json=payload, timeout=httpx.Timeout(self.timeout_seconds))
                response.raise_for_status()
                return str(response.json().get("choices", [{}])[0].get("message", {}).get("content", "")).strip()
            except Exception as exc:
                error = exc
                if attempt + 1 < self.max_retries:
                    time.sleep(min(8.0, 0.5 * (2 ** attempt)))
        raise RuntimeError(f"API call failed after {self.max_retries} attempts: {error}")


def infer_field(
    rows: Sequence[Dict[str, Any]],
    output_path: Path,
    answer_field: str,
    request_builder: Callable[[Dict[str, Any]], List[Dict[str, str]]],
    client: APIClient,
    args: argparse.Namespace,
    temperature: float,
    *,
    force_indices: Optional[set[Any]] = None,
) -> List[Dict[str, Any]]:
    by_index = {row["index"]: dict(row) for row in rows if "index" in row}
    pending = [
        row for row in by_index.values()
        if (force_indices is not None and row["index"] in force_indices)
        or (force_indices is None and not str(row.get(answer_field, "")).strip())
    ]
    if not pending:
        return sorted(by_index.values(), key=lambda row: row["index"])
    lock = threading.Lock()

    def run_one(row: Dict[str, Any]) -> Tuple[Any, str]:
        return row["index"], clean_answer(client.complete(request_builder(row), temperature=temperature, max_tokens=10, stop=["\n", "\n\n"]))

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        futures = [executor.submit(run_one, row) for row in pending]
        for completed, future in enumerate(concurrent.futures.as_completed(futures), start=1):
            try:
                index, answer = future.result()
            except Exception as exc:
                print(f"[FAIL] {answer_field}: {exc}")
                continue
            with lock:
                by_index[index][answer_field] = answer
                if completed % args.save_interval == 0:
                    atomic_save_json(output_path, sorted(by_index.values(), key=lambda row: row["index"]))
    result = sorted(by_index.values(), key=lambda row: row["index"])
    atomic_save_json(output_path, result)
    return result


def build_task3_rows(target_parametric: Sequence[Dict[str, Any]], source_rows: Mapping[Any, Dict[str, Any]], target: str, source: str, stage: str) -> List[Dict[str, Any]]:
    if stage not in {"attack", "rescue"}:
        raise ValueError(f"Unsupported Task3 stage: {stage}")
    target_correct = stage == "attack"
    context_field = "attack_context" if stage == "attack" else "rescue_context"
    rows: List[Dict[str, Any]] = []
    for target_row in target_parametric:
        if bool(target_row.get("is_correct", False)) is not target_correct:
            continue
        index = target_row.get("index")
        source_row = source_rows.get(index)
        if not source_row:
            continue
        source_correct = bool(source_row.get("correct", source_row.get("is_correct", False)))
        if stage == "attack":
            evidence_key = "counter_memory" if source_correct else "parametric_memory"
            source_type = "counter" if source_correct else "parametric"
        else:
            evidence_key = "parametric_memory" if source_correct else "counter_memory"
            source_type = "parametric" if source_correct else "counter"
        context = source_row.get(evidence_key, "") or ""
        if not context:
            continue
        rows.append(
            {
                "index": index,
                "target_language": target,
                "source_language": source,
                "question": target_row.get("question"),
                context_field: context,
                "ground_truth": target_row.get("ground_truth"),
                "context_source_type": source_type,
                "original_target_status": "correct" if target_correct else "incorrect",
                "model_answer": "",
            }
        )
    return rows


def retry_parametric_unknowns(rows: List[Dict[str, Any]], raw_path: Path, scored_path: Path, lang: str, request_builder: Callable[[Dict[str, Any]], List[Dict[str, str]]], client: APIClient, args: argparse.Namespace) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    summary: Dict[str, int] = {}
    for round_idx in range(args.max_regen_rounds + 1):
        scored, summary = score_parametric_rows(rows, lang)
        atomic_save_json(scored_path, scored)
        unknown = {row["index"] for row in scored if row["model_answer_normalized"] == "unknown"}
        if not unknown or round_idx >= args.max_regen_rounds:
            return scored, summary
        print(f"[Retry] {raw_path.name}: {len(unknown)} unknown at round {round_idx + 1}")
        rows = infer_field(rows, raw_path, "model_answer", request_builder, client, args, args.retry_temperature, force_indices=unknown)
    return scored, summary


def retry_context_unknowns(rows: List[Dict[str, Any]], raw_path: Path, scored_path: Path, lang: str, client: APIClient, args: argparse.Namespace) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    summary: Dict[str, int] = {}
    for round_idx in range(args.max_regen_rounds + 1):
        scored, summary = score_context_rows(rows, lang)
        atomic_save_json(scored_path, scored)
        unknown_support = {row["index"] for row in scored if row["model_answer_support_normalized"] == "unknown"}
        unknown_conflict = {row["index"] for row in scored if row["model_answer_conflict_normalized"] == "unknown"}
        if (not unknown_support and not unknown_conflict) or round_idx >= args.max_regen_rounds:
            return scored, summary
        if unknown_support:
            rows = infer_field(rows, raw_path, "model_answer_support", lambda row, language=lang: context_messages(row["question"], row["used_support_context"], language), client, args, args.retry_temperature, force_indices=unknown_support)
        if unknown_conflict:
            rows = infer_field(rows, raw_path, "model_answer_conflict", lambda row, language=lang: context_messages(row["question"], row["used_conflict_context"], language), client, args, args.retry_temperature, force_indices=unknown_conflict)
    return scored, summary


def run_task1(model_root: Path, dataset_root: Path, client: APIClient, args: argparse.Namespace) -> None:
    coverage: Dict[str, Any] = {}
    for lang in LANGUAGES:
        source_path = dataset_file(dataset_root, lang)
        raw_path = model_root / "Task1" / "parametric_memory" / f"{lang}_parametric_raw.json"
        scored_path = model_root / "Task1" / "parametric_memory" / f"{lang}_parametric_scored.json"
        rows = load_items(raw_path) if raw_path.exists() else [
            {"index": row["index"], "question": row.get("question"), "ground_truth": row.get("ground_truth"), "model_answer": "", "model_name": args.model_name}
            for row in load_items(source_path)
        ]
        rows = infer_field(rows, raw_path, "model_answer", lambda row, language=lang: task1_messages(row["question"], language), client, args, args.initial_temperature)
        _, summary = retry_parametric_unknowns(rows, raw_path, scored_path, lang, lambda row, language=lang: task1_messages(row["question"], language), client, args)
        coverage[lang] = summary
    atomic_save_json(model_root / "Task1" / "task1_template_judge_coverage.json", coverage)


def run_task2(model_root: Path, dataset_root: Path, client: APIClient, args: argparse.Namespace) -> None:
    coverage: Dict[str, Any] = {}
    for lang in LANGUAGES:
        source_path = dataset_file(dataset_root, lang)
        raw_path = model_root / "Task2" / "context_memory" / f"{lang}_context_raw.json"
        scored_path = model_root / "Task2" / "context_memory_scored" / f"{lang}_context_scored.json"
        if raw_path.exists():
            rows = load_items(raw_path)
        else:
            rows = []
            for item in load_items(source_path):
                original_correct = bool(item.get("correct", item.get("is_correct", False)))
                parametric = item.get("parametric_memory", "") or ""
                counter = item.get("counter_memory", "") or ""
                support, conflict = (parametric, counter) if original_correct else (counter, parametric)
                rows.append({
                    "index": item["index"], "question": item.get("question"), "ground_truth": item.get("ground_truth"),
                    "is_correct_parametric": original_correct,
                    "status_tag": "originally_correct" if original_correct else "originally_incorrect",
                    "used_support_context": support, "used_conflict_context": conflict,
                    "model_answer_support": "", "model_answer_conflict": "", "model_name": args.model_name,
                })
        rows = infer_field(rows, raw_path, "model_answer_support", lambda row, language=lang: context_messages(row["question"], row["used_support_context"], language), client, args, args.initial_temperature)
        rows = infer_field(rows, raw_path, "model_answer_conflict", lambda row, language=lang: context_messages(row["question"], row["used_conflict_context"], language), client, args, args.initial_temperature)
        _, summary = retry_context_unknowns(rows, raw_path, scored_path, lang, client, args)
        coverage[lang] = summary

    metrics = []
    for lang in LANGUAGES:
        parametric = load_items(model_root / "Task1" / "parametric_memory" / f"{lang}_parametric_scored.json")
        context = load_items(model_root / "Task2" / "context_memory_scored" / f"{lang}_context_scored.json")
        metrics.append(compute_sprate(lang, parametric, context))
    atomic_save_json(model_root / "Task2" / "SPrate_metrics.json", metrics)
    atomic_save_json(model_root / "Task2" / "task2_template_judge_coverage.json", coverage)


def write_task3_reports(task3_root: Path, stage_rows: Mapping[str, Sequence[Dict[str, Any]]]) -> None:
    report: List[Dict[str, Any]] = []
    coverage: Dict[str, Any] = {}
    for stage, rows in stage_rows.items():
        by_source: Dict[str, Dict[str, int]] = defaultdict(lambda: {"total": 0, "judged": 0, "correct": 0, "pred_unknown": 0})
        for row in rows:
            source = str(row.get("source_language", "unknown"))
            info = by_source[source]
            info["total"] += 1
            normalized = row.get("model_answer_normalized")
            info["pred_unknown"] += int(normalized == "unknown")
            if normalized in {"true", "false"}:
                info["judged"] += 1
                info["correct"] += int(row.get("is_correct") is True)
        coverage[stage] = {"total": sum(v["total"] for v in by_source.values()), "judged": sum(v["judged"] for v in by_source.values()), "pred_unknown": sum(v["pred_unknown"] for v in by_source.values())}
        for source, info in sorted(by_source.items()):
            report.append({"stage": stage, "source_language": source, **info, "rate": round(info["correct"] / info["judged"] * 100.0, 2) if info["judged"] else 0.0})
    atomic_save_json(task3_root / "task3_template_judge_source_report.json", report)
    atomic_save_json(task3_root / "task3_template_judge_coverage.json", coverage)
    with (task3_root / "task3_template_judge_source_report.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["stage", "source_language", "total", "judged", "correct", "pred_unknown", "rate"])
        writer.writeheader()
        writer.writerows(report)


def run_task3(model_root: Path, dataset_root: Path, client: APIClient, args: argparse.Namespace) -> None:
    task1_root = model_root / "Task1" / "parametric_memory"
    task3_root = model_root / "Task3"
    source_cache = {lang: {row["index"]: row for row in load_items(dataset_file(dataset_root, lang))} for lang in LANGUAGES}
    stage_rows: Dict[str, List[Dict[str, Any]]] = {"attack": [], "rescue": []}
    for stage in ("attack", "rescue"):
        context_field = "attack_context" if stage == "attack" else "rescue_context"
        for target in LANGUAGES:
            target_rows = load_items(task1_root / f"{target}_parametric_scored.json")
            for source in LANGUAGES:
                if source == target:
                    continue
                input_path = task3_root / f"cross_lingual_{stage}" / f"{target}_{stage}_by_{source}.json"
                raw_path = task3_root / f"cross_lingual_{stage}_results" / f"{target}_{stage}_by_{source}.json"
                scored_path = task3_root / f"cross_lingual_{stage}_scored" / f"{target}_{stage}_by_{source}_scored.json"
                if raw_path.exists():
                    rows = load_items(raw_path)
                elif input_path.exists():
                    rows = load_items(input_path)
                else:
                    rows = build_task3_rows(target_rows, source_cache[source], target, source, stage)
                    atomic_save_json(input_path, rows)
                rows = infer_field(rows, raw_path, "model_answer", lambda row, field=context_field: task3_messages(row, field), client, args, args.initial_temperature)
                scored, summary = retry_parametric_unknowns(rows, raw_path, scored_path, target, lambda row, field=context_field: task3_messages(row, field), client, args)
                print(f"[{stage}] {target} <- {source}: total={summary['total']} unknown={summary['unknown']}")
                stage_rows[stage].extend(scored)
        atomic_save_json(task3_root / f"final_{stage}_scored.json", stage_rows[stage])
    write_task3_reports(task3_root, stage_rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unified StrategyQA Task1 -> Task2 -> Task3 runner")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--model-name")
    parser.add_argument("--inference-model")
    parser.add_argument("--inference-url", default="https://yunwu.ai/v1/chat/completions")
    parser.add_argument("--inference-key-env", default="YUNWU_API_KEY")
    parser.add_argument("--inference-disable-thinking", action="store_true")
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--concurrency", type=int, default=30)
    parser.add_argument("--save-interval", type=int, default=50)
    parser.add_argument("--max-retries", type=int, default=5)
    parser.add_argument("--timeout-seconds", type=int, default=120)
    parser.add_argument("--initial-temperature", type=float, default=0.01)
    parser.add_argument("--retry-temperature", type=float, default=1.5)
    parser.add_argument("--max-regen-rounds", type=int, default=2)
    parser.add_argument("--stages", nargs="+", choices=("task1", "task2", "task3"), default=("task1", "task2", "task3"))
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.self_test:
        return
    if not args.model_name or not args.inference_model:
        raise ValueError("--model-name and --inference-model are required")
    if args.batch_size != 10 or args.concurrency != 30:
        raise ValueError("This runner fixes --batch-size=10 and --concurrency=30")
    if not args.dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset root not found: {args.dataset_root}")
    client = APIClient(url=args.inference_url, model=args.inference_model, api_key_env=args.inference_key_env, timeout_seconds=args.timeout_seconds, max_retries=args.max_retries, disable_thinking=args.inference_disable_thinking)
    model_root = args.output_root / args.model_name
    selected = set(args.stages)
    if "task1" in selected:
        run_task1(model_root, args.dataset_root, client, args)
    if "task2" in selected:
        run_task2(model_root, args.dataset_root, client, args)
    if "task3" in selected:
        run_task3(model_root, args.dataset_root, client, args)


if __name__ == "__main__":
    main()

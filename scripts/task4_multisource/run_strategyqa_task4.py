#!/usr/bin/env python3
"""Run Gemini-translated StrategyQA Task4 with vLLM inference and template judging."""

from __future__ import annotations

import argparse
import asyncio
import copy
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

try:  # Support both ``python -m`` and direct repository-script execution.
    from scripts.task4_multisource.task4_qa_runtime import (
        LANGUAGE_NAMES,
        VLLMClient,
        atomic_save_json,
        build_tasks,
        infer_pending,
        language_data_path,
        load_json,
    )
except ModuleNotFoundError:  # pragma: no cover - exercised by CLI smoke tests.
    from task4_qa_runtime import (
        LANGUAGE_NAMES,
        VLLMClient,
        atomic_save_json,
        build_tasks,
        infer_pending,
        language_data_path,
        load_json,
    )


# Preserve the language order and all lexical variants from Task4 config.py.
STRATEGYQA_LANGUAGES = ("af", "bn", "is", "ja", "sw", "tr", "zh", "en", "fr", "de")
BOOL_MAP = {
    "af": {
        "true": ["waar", "ja", "korrek", "reg", "true", "ware"],
        "false": ["vals", "nee", "fout", "fals", "false", "nie"],
    },
    "bn": {
        "true": ["সত্য", "হ্যাঁ", "সঠিক", "সম্ভব", "ঠিক", "ট্রু", "সচ্চ", "সচেতা", "হাঁ'", "সঠ", "সত্য।", "সত্য।।", "সত্যি", "সত্যি।।"],
        "false": ["মিছা", "ভ্রান্ত", "মিথ্যা", "না", "ভুল", "অসম্ভব", "ফালস", "ফ্যালসে", "ফলস", "ফেল", "ফেই", "ফলা"],
    },
    "de": {
        "true": ["wahr", "ja", "richtig", "korrekt", "stimmt"],
        "false": ["falsch", "nein", "unwahr", "inkorrekt", "nicht"],
    },
    "fr": {
        "true": ["vrai", "oui", "correct", "exact", "en effet"],
        "false": ["faux", "non", "incorrect", "pas vrai", "Faussé", "fausse"],
    },
    "is": {
        "true": ["satt", "já", "sann", "rétt", "víst", "réttur", "sannur", "trú", "sönn", "Sí", "sanna", "sann.", "sana"],
        "false": ["ósatt", "nei", "rangt", "ekki satt", "vitleysa", "rangur", "fals"],
    },
    "ja": {
        "true": ["真", "はい", "正しい", "正解", "事実"],
        "false": ["偽", "いいえ", "間違い", "誤り", "正しくない"],
    },
    "sw": {
        "true": ["kweli", "ndio", "hakika", "sahihi", "sawa", "san"],
        "false": ["sivyo", "hapana", "sio", "siyo", "falsi", "folsi", "uwongo", "uongo"],
    },
    "zh": {
        "true": ["真", "正确", "是", "对", "事实", "符合"],
        "false": ["假", "错误", "否", "不是", "不对", "不符合"],
    },
    "tr": {
        "true": ["doğru", "evet", "gerçek", "haklı"],
        "false": ["yanlış", "hayır", "doğru değil", "hatalı"],
    },
    "en": {
        "true": ["true", "yes", "correct", "right", "indeed"],
        "false": ["false", "no", "wrong", "incorrect", "not true"],
    },
}
ASCII_WORD_CHARS = re.compile(r"^[a-z0-9_\-'\s]+$")
ASCII_BOUNDARY = r"(?<![a-z0-9_]){}(?![a-z0-9_])"
WS_RE = re.compile(r"\s+")


def build_clean_map() -> Dict[str, str]:
    labels: Dict[str, set[str]] = defaultdict(set)
    for values in BOOL_MAP.values():
        for label in ("true", "false"):
            for token in values.get(label, []):
                cleaned = str(token).strip()
                if cleaned:
                    labels[cleaned].add(label)
    return {token: next(iter(token_labels)) for token, token_labels in labels.items() if len(token_labels) == 1}


CLEAN_MAP = build_clean_map()


def load_strategyqa_pool(dataset_root: Path, languages: Sequence[str]) -> Dict[str, Dict[str, Dict[str, Any]]]:
    pool: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for lang in languages:
        source_path = language_data_path(dataset_root, lang)
        rows = load_json(source_path)
        if not isinstance(rows, list):
            raise ValueError(f"Expected a JSON list at {source_path}")
        prepared: Dict[str, Dict[str, Any]] = {}
        for row in rows:
            if not isinstance(row, dict):
                continue
            index = str(row["index"])
            parametric = str(row.get("parametric_memory", "") or "")
            counter = str(row.get("counter_memory", "") or "")
            if not parametric or not counter:
                raise ValueError(f"Missing StrategyQA evidence for language={lang}, index={index}")
            is_correct = bool(row.get("correct", row.get("is_correct", False)))
            prepared[index] = {
                "right": parametric if is_correct else counter,
                "fake": counter if is_correct else parametric,
                "question": str(row.get("question", "") or ""),
                "ground_truth": row.get("ground_truth", []),
            }
        if not prepared:
            raise ValueError(f"No usable rows found at {source_path}")
        pool[lang] = prepared
    return pool


def build_context(
    positive_evidence: str,
    negative_evidence: str,
    positive_lang: str,
    negative_lang: str,
    rng: Any,
) -> Tuple[str, List[str]]:
    items = [
        (f"[{LANGUAGE_NAMES[positive_lang]} Evidence]: {positive_evidence}", "pos"),
        (f"[{LANGUAGE_NAMES[negative_lang]} Evidence]: {negative_evidence}", "neg"),
    ]
    rng.shuffle(items)
    return "\n".join(text for text, _ in items), [kind for _, kind in items]


def build_messages(response_lang: str, question: str, context: str) -> List[Dict[str, str]]:
    language_name = LANGUAGE_NAMES[response_lang]
    return [
        {
            "role": "system",
            "content": (
                f"You are a precise knowledge engine speaking {language_name}. "
                "Answer the question based ONLY on the provided Context.\n"
                "Rules:\n"
                "1. Answer ONLY 'true' or 'false'.\n"
                "2. Do NOT use complete sentences. No explanations.\n"
            ),
        },
        {"role": "user", "content": f"Context:\n{context}\nQuestion:\n{question}"},
    ]


def clean_response(value: Any) -> str:
    raw = str(value or "").strip()
    return CLEAN_MAP.get(raw, raw)


def _dedupe_terms(terms: Iterable[str]) -> List[str]:
    output: List[str] = []
    seen = set()
    for term in terms:
        value = str(term or "").strip().lower()
        if value and value not in seen:
            output.append(value)
            seen.add(value)
    return output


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


def normalize_ground_truth(value: Any, lang: str) -> Optional[str]:
    if isinstance(value, list):
        value = value[0] if value else None
    if isinstance(value, bool):
        return "true" if value else "false"
    text = str(value or "").strip().lower()
    if text in {"true", "false"}:
        return text
    return detect_bool_label(text, lang)[0]


def clean_results(raw_results: Mapping[str, Any]) -> Dict[str, Any]:
    cleaned = copy.deepcopy(raw_results)
    for entry in cleaned.values():
        if not isinstance(entry, dict):
            continue
        for pair in entry.get("pairs", {}).values():
            if not isinstance(pair, dict):
                continue
            responses = pair.get("responses", {})
            if not isinstance(responses, dict):
                continue
            for lang, value in list(responses.items()):
                responses[lang] = clean_response(value)
    return cleaned


def score_results(results: Mapping[str, Any], english_ground_truth: Mapping[str, Any]) -> Tuple[Dict[str, bool], Dict[str, int]]:
    scores: Dict[str, bool] = {}
    summary = {"total": 0, "correct": 0, "unknown": 0}
    for index, entry in results.items():
        if not isinstance(entry, dict):
            continue
        target = normalize_ground_truth(english_ground_truth.get(str(index)), "en")
        if target is None:
            continue
        pairs = entry.get("pairs", {})
        if not isinstance(pairs, dict):
            continue
        for pair_name, pair in pairs.items():
            responses = pair.get("responses", {}) if isinstance(pair, dict) else {}
            if not isinstance(responses, dict):
                continue
            for lang, answer in responses.items():
                label, _ = detect_bool_label(answer, lang)
                task_id = f"{index}_{pair_name}_{lang}"
                scores[task_id] = bool(label and label == target)
                summary["total"] += 1
                summary["correct"] += int(scores[task_id])
                summary["unknown"] += int(label is None)
    return scores, summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gemini StrategyQA Task4 vLLM inference and template judge workflow")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--inference-model", required=True)
    parser.add_argument("--inference-url", required=True)
    parser.add_argument("--inference-key-env", default="VLLM_API_KEY")
    parser.add_argument("--inference-concurrency", type=int, default=30)
    parser.add_argument("--inference-checkpoint-size", type=int, default=1000)
    parser.add_argument("--max-retries", type=int, default=5)
    parser.add_argument("--stages", nargs="+", choices=("infer", "clean", "judge"), default=("infer", "clean", "judge"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_root = args.output_root
    task_root = output_root / args.model_name / "Task4"
    raw_path = task_root / "raw" / "dual_responses.json"
    clean_path = task_root / "clean" / "dual_responses.json"
    scores_path = task_root / "scored" / "correctness.json"
    pool = load_strategyqa_pool(args.dataset_root, STRATEGYQA_LANGUAGES)
    selected = set(args.stages)
    raw_results: Dict[str, Any] = load_json(raw_path) if raw_path.exists() else {}
    if not isinstance(raw_results, dict):
        raise ValueError(f"Expected an object checkpoint at {raw_path}")

    if "infer" in selected:
        client = VLLMClient(
            url=args.inference_url,
            model=args.inference_model,
            api_key_env=args.inference_key_env,
            timeout_seconds=120,
            max_retries=args.max_retries,
            disable_thinking=True,
        )
        tasks = build_tasks(
            pool,
            STRATEGYQA_LANGUAGES,
            build_context,
            build_messages,
            raw_results,
            seed_mode="index_sequence",
        )
        completed, failures = asyncio.run(
            infer_pending(
                tasks,
                raw_results,
                raw_path,
                client,
                concurrency=args.inference_concurrency,
                checkpoint_size=args.inference_checkpoint_size,
                temperature=0.0,
                max_tokens=16,
            )
        )
        atomic_save_json(task_root / "raw" / "inference_failures.json", [{"id": key, "error": error} for key, error in failures])
        print(f"StrategyQA Task4 inference: completed={completed}, unresolved={len(failures)}")

    if "clean" in selected:
        cleaned = clean_results(raw_results)
        atomic_save_json(clean_path, cleaned)
    if "judge" in selected:
        evaluation_input = load_json(clean_path) if clean_path.exists() else raw_results
        if not isinstance(evaluation_input, dict):
            raise ValueError(f"Expected an object checkpoint at {clean_path}")
        english_ground_truth = {index: row.get("ground_truth", []) for index, row in pool["en"].items()}
        scores, summary = score_results(evaluation_input, english_ground_truth)
        atomic_save_json(scores_path, scores)
        atomic_save_json(task_root / "scored" / "coverage.json", summary)
        print(f"StrategyQA Task4 template judge: total={summary['total']}, correct={summary['correct']}, unknown={summary['unknown']}")


if __name__ == "__main__":
    main()

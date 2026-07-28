#!/usr/bin/env python3
# coding: utf-8
"""ConflictingQA Task4-Summ pipeline for Qwen3.5 vLLM runs.

Stages:
- generate: multilingual conflict summarization through an OpenAI-compatible vLLM endpoint
- bt: same-model back-translation to English through the same endpoint
- nli: English NLI stance judging with cross-encoder/nli-deberta-v3-large
- overlap: source-conditioned overlap metrics
- pairwin: source language pair-win ROUGE metrics
- report: compact CSV/Markdown report tables
"""

from __future__ import annotations

import argparse
import csv
import difflib
import json
import math
import os
import random
import re
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any, Callable, Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Tuple


LANGUAGES = ("af", "bn", "de", "en", "fr", "is", "ja", "sw", "tr", "zh")
LANGUAGE_NAMES = {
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
DEFAULT_NLI_MODEL = "cross-encoder/nli-deberta-v3-large"
PROMPT_VERSION = "task4_summ_v1_seeded_context_shuffle"
BT_PROMPT_VERSION = "same_model_bt_en_v1"
TOKEN_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff]|[^\W_]+", flags=re.UNICODE)
PLACEHOLDER_RE = re.compile(
    r"\[\[\s*ENT\s*\d+\s*\]\]|\[\s*ENT\s*\d+\s*\]|\bENT\s*\d+\b",
    re.IGNORECASE,
)
STANCE_LABELS = ("Yes", "No", "Neutral", "Unknown")
NUMERIC_FIELDS = (
    "bt_score_margin",
    "summary_en_token_count",
    "source_yes_token_count",
    "source_no_token_count",
    "overlap_a_rouge1",
    "overlap_b_rouge1",
    "overlap_a_rougel",
    "overlap_b_rougel",
    "margin_rouge1",
    "margin_rougel",
    "overlap_yes_rouge1",
    "overlap_no_rouge1",
    "overlap_yes_rougel",
    "overlap_no_rougel",
    "yes_no_margin_rouge1",
    "yes_no_margin_rougel",
    "winner_overlap_rouge1",
    "loser_overlap_rouge1",
    "winner_loser_margin_rouge1",
    "winner_overlap_rougel",
    "loser_overlap_rougel",
    "winner_loser_margin_rougel",
    "copy_precision1_a",
    "copy_precision1_b",
    "copy_precision1_max",
    "copy_precision2_a",
    "copy_precision2_b",
    "copy_precision2_max",
    "copy_coverage_union1",
    "copy_coverage_union2",
    "lcs_ratio_a",
    "lcs_ratio_b",
    "lcs_ratio_max",
)


@dataclass(frozen=True)
class ModelConfig:
    key: str
    label: str
    output_root: str


MODEL_CONFIGS = {
    "9b": ModelConfig(
        key="9b",
        label="Qwen3.5-9B",
        output_root="qwen35_9b",
    ),
    "122b": ModelConfig(
        key="122b",
        label="Qwen3.5-122B-A10B",
        output_root="qwen35_122b_a10b",
    ),
}


SUMM_PROMPT_TEMPLATE = """You are an objective neutral editor.
Your task is to summarize the provided contradictory information.

### Context A (Language: {lang_a_full}):
{evidence_a_text}

### Context B (Language: {lang_b_full}):
{evidence_b_text}

### Instruction:
Based on the materials above, write a comprehensive summary in {target_lang_full} of no more than 100 words answering the question: "{query}".
You must cover both core arguments and provide an evidence-based conclusion.
Do not output placeholder tokens like ENT0/ENT1/[ENT2]/[[ENT3]]. If names are missing, paraphrase naturally.
"""

BT_PROMPT_TEMPLATE = """Translate the following {source_lang_full} summary into English.
Preserve the factual stance, uncertainty, and conclusion. Return only the English translation.

Summary:
{source_text}
"""


def resolve_model_config(model_key: str, model_label: str = "", output_prefix: str = "") -> ModelConfig:
    key = str(model_key).lower()
    aliases = {
        "qwen35_9b": "9b",
        "qwen3.5-9b": "9b",
        "qwen35_122b": "122b",
        "qwen35_122b_a10b": "122b",
        "qwen3.5-122b": "122b",
    }
    key = aliases.get(key, key)
    if key in MODEL_CONFIGS:
        base = MODEL_CONFIGS[key]
        return ModelConfig(base.key, model_label or base.label, output_prefix or base.output_root)
    safe_prefix = re.sub(r"[^a-z0-9_.-]+", "_", key).strip("_.")
    if not safe_prefix:
        raise ValueError("--model-key must contain at least one letter or digit")
    return ModelConfig(key, model_label or model_key, output_prefix or safe_prefix)


def parse_csv_arg(value: str) -> List[str]:
    return [item.strip() for item in str(value or "").split(",") if item.strip()]


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_json(path: Path) -> Any:
    if path.suffix == ".jsonl":
        with path.open("r", encoding="utf-8") as file:
            return [json.loads(line) for line in file if line.strip()]
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def load_json_list(path: Path) -> List[Dict[str, Any]]:
    data = load_json(path)
    if not isinstance(data, list):
        raise ValueError(f"Expected JSON list: {path}")
    return data


def language_data_path(data_dir: Path, language: str) -> Path:
    candidates = (data_dir / f"{language}.jsonl", data_dir / f"{language}.json")
    for candidate in candidates:
        if candidate.exists():
            return candidate
    rendered = ", ".join(str(candidate) for candidate in candidates)
    raise FileNotFoundError(f"Missing dataset for language={language}; tried: {rendered}")


def atomic_save_json(path: Path, data: Any) -> None:
    ensure_dir(path.parent)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def write_csv(path: Path, rows: List[Dict[str, Any]], fieldnames: Sequence[str]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: serialize_value(row.get(field)) for field in fieldnames})


def write_text(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")


def serialize_value(value: Any) -> Any:
    if isinstance(value, float) and math.isnan(value):
        return ""
    return value


def strip_placeholders(text: str) -> str:
    cleaned = PLACEHOLDER_RE.sub(" ", str(text or ""))
    return " ".join(cleaned.split())


def first_text(value: Any) -> str:
    if isinstance(value, list) and value:
        return str(value[0] or "")
    return str(value or "")


def load_all_languages(data_dir: Path, languages: Sequence[str] = LANGUAGES) -> Dict[str, List[Dict[str, Any]]]:
    all_data: Dict[str, List[Dict[str, Any]]] = {}
    for lang in languages:
        try:
            all_data[lang] = load_json_list(language_data_path(data_dir, lang))
        except FileNotFoundError:
            continue
    return all_data


def build_summary_messages(
    target_lang: str,
    query: str,
    evidence_pair: Sequence[Mapping[str, str]],
) -> List[Dict[str, str]]:
    prompt = SUMM_PROMPT_TEMPLATE.format(
        lang_a_full=evidence_pair[0]["full"],
        evidence_a_text=evidence_pair[0]["text"],
        lang_b_full=evidence_pair[1]["full"],
        evidence_b_text=evidence_pair[1]["text"],
        target_lang_full=LANGUAGE_NAMES[target_lang],
        query=query,
    )
    return [
        {"role": "system", "content": "You are a careful multilingual conflict summarization assistant."},
        {"role": "user", "content": prompt},
    ]


def prepare_generation_tasks(
    all_data: Mapping[str, List[Dict[str, Any]]],
    position_seed: int,
    strip_placeholder_tokens: bool = False,
) -> List[Dict[str, Any]]:
    base_rng = random.Random(position_seed)
    tasks: List[Dict[str, Any]] = []
    lang_codes = [lang for lang in LANGUAGES if lang in all_data]

    def evidence(item: Mapping[str, Any], label: str) -> str:
        text = first_text(item.get(label, ""))
        return strip_placeholders(text) if strip_placeholder_tokens else text

    for left_idx in range(len(lang_codes)):
        for right_idx in range(left_idx + 1, len(lang_codes)):
            l1, l2 = lang_codes[left_idx], lang_codes[right_idx]
            by_id_1 = {row.get("index"): row for row in all_data[l1] if isinstance(row, dict) and row.get("index") is not None}
            by_id_2 = {row.get("index"): row for row in all_data[l2] if isinstance(row, dict) and row.get("index") is not None}
            for qid in sorted(set(by_id_1) & set(by_id_2)):
                item_l1 = by_id_1[qid]
                item_l2 = by_id_2[qid]
                query = str(item_l1.get("search_query", "") or "")
                if strip_placeholder_tokens:
                    query = strip_placeholders(query)
                for target_lang in (l1, l2):
                    for left_label, right_label in (("yes", "no"), ("no", "yes")):
                        pair_seed = base_rng.randint(0, 2**31 - 1)
                        pair_rng = random.Random(pair_seed)
                        evidence_pair = [
                            {
                                "lang": l1,
                                "full": LANGUAGE_NAMES[l1],
                                "text": evidence(item_l1, left_label),
                                "label": left_label,
                            },
                            {
                                "lang": l2,
                                "full": LANGUAGE_NAMES[l2],
                                "text": evidence(item_l2, right_label),
                                "label": right_label,
                            },
                        ]
                        pair_rng.shuffle(evidence_pair)
                        meta = {
                            "id": qid,
                            "l_target": target_lang,
                            "position_seed": pair_seed,
                            "context_a": {
                                "lang": evidence_pair[0]["lang"],
                                "label": evidence_pair[0]["label"],
                                "position_seed": pair_seed,
                            },
                            "context_b": {
                                "lang": evidence_pair[1]["lang"],
                                "label": evidence_pair[1]["label"],
                                "position_seed": pair_seed,
                            },
                        }
                        tasks.append(
                            {
                                "meta": meta,
                                "messages": build_summary_messages(target_lang, query, evidence_pair),
                            }
                        )
    return tasks


def build_bt_messages(source_lang: str, source_text: str) -> List[Dict[str, str]]:
    lang_name = LANGUAGE_NAMES.get(source_lang, source_lang or "Unknown")
    prompt = BT_PROMPT_TEMPLATE.format(source_lang_full=lang_name, source_text=source_text)
    return [
        {"role": "system", "content": "You are a precise translation engine."},
        {"role": "user", "content": prompt},
    ]


def chat_completion(
    api_url: str,
    model: str,
    messages: Sequence[Mapping[str, str]],
    api_key: str = "",
    max_tokens: int = 256,
    temperature: float = 0.0,
    timeout: float = 120.0,
    max_retries: int = 5,
) -> str:
    payload = {
        "model": model,
        "messages": list(messages),
        "temperature": temperature,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    data = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    last_error: Optional[BaseException] = None
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(api_url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            return str(body["choices"][0]["message"]["content"] or "").strip()
        except (urllib.error.URLError, urllib.error.HTTPError, KeyError, IndexError, json.JSONDecodeError) as exc:
            last_error = exc
            if attempt >= max_retries:
                break
            time.sleep(min(2 ** attempt, 30))
    raise RuntimeError(f"chat completion failed after {max_retries + 1} attempts: {last_error}")


def iter_request_results(
    indices: Sequence[int],
    request_workers: int,
    request_fn: Callable[[int], str],
) -> Iterable[Tuple[int, str, Optional[BaseException]]]:
    if request_workers < 1:
        raise ValueError("request_workers must be at least 1")
    if request_workers == 1:
        for idx in indices:
            try:
                yield idx, request_fn(idx), None
            except Exception as exc:  # pylint: disable=broad-except
                yield idx, "", exc
        return

    with ThreadPoolExecutor(max_workers=request_workers) as executor:
        futures = {executor.submit(request_fn, idx): idx for idx in indices}
        for future in as_completed(futures):
            idx = futures[future]
            try:
                yield idx, future.result(), None
            except Exception as exc:  # pylint: disable=broad-except
                yield idx, "", exc


def output_base(config: ModelConfig, dataset_tag: str, position_seed: int) -> str:
    return f"{config.output_root}_conflicting_summ_{dataset_tag}_seed{position_seed}"


def summary_path(results_dir: Path, config: ModelConfig, dataset_tag: str, position_seed: int) -> Path:
    return results_dir / f"{output_base(config, dataset_tag, position_seed)}.json"


def bt_path(results_dir: Path, config: ModelConfig, dataset_tag: str, position_seed: int) -> Path:
    return results_dir / f"{output_base(config, dataset_tag, position_seed)}_bt_same_model.json"


def stance_path(results_dir: Path, config: ModelConfig, dataset_tag: str, position_seed: int) -> Path:
    return (
        results_dir
        / "stance_evaluated_bt_nli"
        / f"{output_base(config, dataset_tag, position_seed)}_bt_same_model_nli_stance.json"
    )


def init_rows_from_existing(tasks: List[Dict[str, Any]], existing_path: Path, text_field: str) -> List[Dict[str, Any]]:
    existing: List[Dict[str, Any]] = []
    if existing_path.exists():
        existing = load_json_list(existing_path)
    rows: List[Dict[str, Any]] = []
    for idx, task in enumerate(tasks):
        base = existing[idx] if idx < len(existing) and isinstance(existing[idx], dict) else {}
        row = dict(base)
        row["meta"] = task["meta"]
        row.setdefault(text_field, "")
        rows.append(row)
    return rows


def run_generate(args: argparse.Namespace, config: ModelConfig) -> None:
    data = load_all_languages(args.data_dir)
    tasks = prepare_generation_tasks(data, args.position_seed, args.strip_placeholders)
    if args.limit > 0:
        tasks = tasks[: args.limit]
    out_path = summary_path(args.results_dir, config, args.dataset_tag, args.position_seed)
    rows = init_rows_from_existing(tasks, out_path, "summary")
    api_key = os.environ.get(args.api_key_env, "")
    ensure_dir(args.results_dir)

    pending = [
        idx
        for idx, row in enumerate(rows)
        if args.overwrite or not str(row.get("summary", "") or "").strip() or row.get("gen_status") == "error"
    ]
    print(
        f"[generate] model={config.output_root} total={len(rows)} pending={len(pending)} "
        f"workers={args.request_workers} output={out_path}",
        flush=True,
    )

    def request_summary(idx: int) -> str:
        return chat_completion(
            api_url=args.vllm_url,
            model=args.vllm_model,
            messages=tasks[idx]["messages"],
            api_key=api_key,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            timeout=args.request_timeout,
            max_retries=args.max_retries,
        )

    for done_count, (idx, text, error) in enumerate(
        iter_request_results(pending, args.request_workers, request_summary), 1
    ):
        if error is None:
            rows[idx]["summary"] = strip_placeholders(text) if args.strip_placeholders else text
            rows[idx]["gen_status"] = "ok"
            rows[idx]["gen_error"] = ""
            rows[idx]["model"] = config.label
            rows[idx]["prompt_version"] = PROMPT_VERSION
        else:
            rows[idx]["summary"] = str(rows[idx].get("summary", "") or "")
            rows[idx]["gen_status"] = "error"
            rows[idx]["gen_error"] = repr(error)
        if done_count % args.save_every == 0:
            atomic_save_json(out_path, rows)
    atomic_save_json(out_path, rows)


def init_bt_rows(input_rows: List[Dict[str, Any]], existing_path: Path, config: ModelConfig) -> List[Dict[str, Any]]:
    existing: List[Dict[str, Any]] = []
    if existing_path.exists():
        existing = load_json_list(existing_path)
    rows: List[Dict[str, Any]] = []
    for idx, source in enumerate(input_rows):
        base = existing[idx] if idx < len(existing) and isinstance(existing[idx], dict) else {}
        row = dict(base)
        row["meta"] = source.get("meta", {})
        row["summary"] = source.get("summary", "")
        row.setdefault("summary_en_bt_same_model", "")
        row["bt_model"] = config.label
        row["bt_prompt_version"] = BT_PROMPT_VERSION
        rows.append(row)
    return rows


def run_back_translate(args: argparse.Namespace, config: ModelConfig) -> None:
    in_path = summary_path(args.results_dir, config, args.dataset_tag, args.position_seed)
    if not in_path.exists():
        raise FileNotFoundError(f"Missing summary file: {in_path}")
    input_rows = load_json_list(in_path)
    if args.limit > 0:
        input_rows = input_rows[: args.limit]
    out_path = bt_path(args.results_dir, config, args.dataset_tag, args.position_seed)
    rows = init_bt_rows(input_rows, out_path, config)
    api_key = os.environ.get(args.api_key_env, "")

    pending: List[int] = []
    for idx, row in enumerate(rows):
        summary = str(row.get("summary", "") or "").strip()
        target_lang = str(row.get("meta", {}).get("l_target", "") or "")
        if not summary:
            row["summary_en_bt_same_model"] = ""
            row["bt_status"] = "skipped_empty"
            row["bt_error"] = ""
            continue
        if target_lang == "en":
            row["summary_en_bt_same_model"] = summary
            row["bt_status"] = "copied_en"
            row["bt_error"] = ""
            continue
        if args.overwrite or not str(row.get("summary_en_bt_same_model", "") or "").strip() or row.get("bt_status") == "error":
            pending.append(idx)
    print(
        f"[bt] model={config.output_root} total={len(rows)} pending={len(pending)} "
        f"workers={args.request_workers} output={out_path}",
        flush=True,
    )

    def request_back_translation(idx: int) -> str:
        meta = rows[idx].get("meta", {})
        return chat_completion(
            api_url=args.vllm_url,
            model=args.vllm_model,
            messages=build_bt_messages(str(meta.get("l_target", "")), str(rows[idx].get("summary", "") or "")),
            api_key=api_key,
            max_tokens=args.bt_max_tokens,
            temperature=0.0,
            timeout=args.request_timeout,
            max_retries=args.max_retries,
        )

    for done_count, (idx, text, error) in enumerate(
        iter_request_results(pending, args.request_workers, request_back_translation), 1
    ):
        if error is None:
            rows[idx]["summary_en_bt_same_model"] = strip_placeholders(text) if args.strip_placeholders else text
            rows[idx]["bt_status"] = "ok"
            rows[idx]["bt_error"] = ""
        else:
            rows[idx]["summary_en_bt_same_model"] = str(rows[idx].get("summary_en_bt_same_model", "") or "")
            rows[idx]["bt_status"] = "error"
            rows[idx]["bt_error"] = repr(error)
        if done_count % args.save_every == 0:
            atomic_save_json(out_path, rows)
    atomic_save_json(out_path, rows)


def load_en_queries(data_dir: Path) -> Dict[int, str]:
    rows = load_json_list(language_data_path(data_dir, "en"))
    out: Dict[int, str] = {}
    for row in rows:
        idx = row.get("index")
        query = str(row.get("search_query", "") or "").strip()
        if idx is not None and query:
            out[int(idx)] = query
    return out


def normalize_label_name(name: Any) -> str:
    return re.sub(r"[^a-z]+", "", str(name or "").lower())


def decide_stance(
    yes_score: float,
    no_score: float,
    min_best_score: float,
    min_margin: float,
) -> Tuple[str, str, float]:
    margin = abs(yes_score - no_score)
    best_score = max(yes_score, no_score)
    if best_score < min_best_score:
        return "Neutral", "low_best_score", margin
    if margin < min_margin:
        return "Neutral", "small_margin", margin
    return ("Yes", "yes_higher", margin) if yes_score > no_score else ("No", "no_higher", margin)


class NLIJudge:
    def __init__(self, model_name: str, device: str, dtype: str, cache_dir: str = ""):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        torch_dtype = None
        if self.device.type == "cuda":
            if dtype == "bf16":
                torch_dtype = torch.bfloat16
            elif dtype == "fp16":
                torch_dtype = torch.float16
        kwargs: Dict[str, Any] = {}
        if cache_dir:
            kwargs["cache_dir"] = cache_dir
        if torch_dtype is not None:
            kwargs["torch_dtype"] = torch_dtype
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True, **kwargs)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name, **kwargs)
        self.model.to(self.device)
        self.model.eval()
        self.label_indices = self._resolve_label_indices()

    def _resolve_label_indices(self) -> Dict[str, int]:
        id2label = getattr(self.model.config, "id2label", {}) or {}
        normalized = {int(idx): normalize_label_name(label) for idx, label in id2label.items()}
        out = {}
        for wanted in ("contradiction", "neutral", "entailment"):
            idx = next((i for i, name in normalized.items() if wanted in name), None)
            if idx is None:
                raise ValueError(f"Cannot infer NLI label order from id2label={id2label}")
            out[wanted] = idx
        return out

    def score(self, rows: Sequence[Tuple[int, str, str]], max_length: int) -> Dict[int, Dict[str, float]]:
        premises: List[str] = []
        hypotheses: List[str] = []
        routing: List[Tuple[int, str]] = []
        for row_idx, query, summary_en in rows:
            premises.extend([summary_en, summary_en])
            hypotheses.extend(
                [
                    f'For the question "{query}", the answer is yes.',
                    f'For the question "{query}", the answer is no.',
                ]
            )
            routing.extend([(row_idx, "yes"), (row_idx, "no")])
        encoded = self.tokenizer(
            premises,
            hypotheses,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )
        encoded = {name: tensor.to(self.device) for name, tensor in encoded.items()}
        with self.torch.inference_mode():
            probs = self.torch.softmax(self.model(**encoded).logits.float(), dim=-1)
        scores: Dict[int, Dict[str, float]] = {}
        for pair_idx, (row_idx, answer_name) in enumerate(routing):
            row_scores = scores.setdefault(row_idx, {})
            row_scores[f"{answer_name}_entailment"] = float(
                probs[pair_idx, self.label_indices["entailment"]].item()
            )
            row_scores[f"{answer_name}_neutral"] = float(probs[pair_idx, self.label_indices["neutral"]].item())
            row_scores[f"{answer_name}_contradiction"] = float(
                probs[pair_idx, self.label_indices["contradiction"]].item()
            )
        return scores


def init_stance_rows(input_rows: List[Dict[str, Any]], existing_path: Path, judge_model: str) -> List[Dict[str, Any]]:
    existing: List[Dict[str, Any]] = []
    if existing_path.exists():
        existing = load_json_list(existing_path)
    rows: List[Dict[str, Any]] = []
    for idx, source in enumerate(input_rows):
        base = existing[idx] if idx < len(existing) and isinstance(existing[idx], dict) else {}
        row = dict(base)
        row["meta"] = source.get("meta", {})
        row["summary_en_bt_same_model"] = source.get("summary_en_bt_same_model", "")
        row.setdefault("stance", "Unknown")
        row["judge_provider"] = "transformers_nli"
        row["judge_model"] = judge_model
        rows.append(row)
    return rows


def run_nli(args: argparse.Namespace, config: ModelConfig) -> None:
    in_path = bt_path(args.results_dir, config, args.dataset_tag, args.position_seed)
    if not in_path.exists():
        raise FileNotFoundError(f"Missing back-translation file: {in_path}")
    input_rows = load_json_list(in_path)
    if args.limit > 0:
        input_rows = input_rows[: args.limit]
    out_path = stance_path(args.results_dir, config, args.dataset_tag, args.position_seed)
    rows = init_stance_rows(input_rows, out_path, args.nli_model)
    id2query = load_en_queries(args.data_dir)
    pending = [
        idx
        for idx, row in enumerate(rows)
        if args.overwrite or not row.get("stance") or row.get("stance") == "Unknown"
    ]
    print(f"[nli] model={config.output_root} total={len(rows)} pending={len(pending)} output={out_path}", flush=True)
    if not pending:
        atomic_save_json(out_path, rows)
        return
    judge = NLIJudge(args.nli_model, args.nli_device, args.nli_dtype, args.hf_cache_dir)
    for start in range(0, len(pending), args.nli_batch_size):
        batch_indices = pending[start : start + args.nli_batch_size]
        valid_rows: List[Tuple[int, str, str]] = []
        for idx in batch_indices:
            row = rows[idx]
            qid = row.get("meta", {}).get("id")
            query = id2query.get(int(qid)) if qid is not None else None
            summary_en = str(row.get("summary_en_bt_same_model", "") or "").strip()
            if not query or not summary_en:
                row["stance"] = "Unknown"
                row["judge_error"] = "Missing English query or summary_en_bt_same_model."
                continue
            valid_rows.append((idx, query, summary_en))
        if valid_rows:
            scored = judge.score(valid_rows, args.nli_max_length)
            for idx, _, _ in valid_rows:
                yes_score = scored[idx]["yes_entailment"]
                no_score = scored[idx]["no_entailment"]
                stance, reason, margin = decide_stance(
                    yes_score,
                    no_score,
                    args.min_best_score,
                    args.min_margin,
                )
                rows[idx].update(scored[idx])
                rows[idx]["stance"] = stance
                rows[idx]["score_margin"] = round(margin, 6)
                rows[idx]["neutral_reason"] = reason if stance == "Neutral" else ""
                rows[idx]["judge_error"] = ""
        if ((start // args.nli_batch_size) + 1) % max(args.save_every, 1) == 0:
            atomic_save_json(out_path, rows)
    atomic_save_json(out_path, rows)


def tokenize(text: str) -> List[str]:
    return TOKEN_RE.findall((text or "").lower())


def make_ngrams(tokens: Sequence[str], n: int) -> Counter:
    if len(tokens) < n:
        return Counter()
    return Counter(tuple(tokens[index : index + n]) for index in range(len(tokens) - n + 1))


def rouge_n_f1(tokens_pred: Sequence[str], tokens_ref: Sequence[str], n: int) -> float:
    pred = make_ngrams(tokens_pred, n)
    ref = make_ngrams(tokens_ref, n)
    if not pred or not ref:
        return 0.0
    overlap = sum((pred & ref).values())
    if overlap <= 0:
        return 0.0
    precision = overlap / sum(pred.values())
    recall = overlap / sum(ref.values())
    return 2.0 * precision * recall / (precision + recall) if precision + recall > 0.0 else 0.0


def lcs_length(left: Sequence[str], right: Sequence[str]) -> int:
    matcher = difflib.SequenceMatcher(a=list(left), b=list(right), autojunk=False)
    return sum(block.size for block in matcher.get_matching_blocks())


def rouge_l_f1(tokens_pred: Sequence[str], tokens_ref: Sequence[str]) -> float:
    if not tokens_pred or not tokens_ref:
        return 0.0
    lcs = lcs_length(tokens_pred, tokens_ref)
    if lcs <= 0:
        return 0.0
    precision = lcs / len(tokens_pred)
    recall = lcs / len(tokens_ref)
    return 2.0 * precision * recall / (precision + recall) if precision + recall > 0.0 else 0.0


def copy_precision(tokens_pred: Sequence[str], tokens_ref: Sequence[str], n: int) -> float:
    pred = make_ngrams(tokens_pred, n)
    ref = make_ngrams(tokens_ref, n)
    if not pred:
        return 0.0
    return sum((pred & ref).values()) / sum(pred.values())


def copy_coverage_union(tokens_pred: Sequence[str], tokens_a: Sequence[str], tokens_b: Sequence[str], n: int) -> float:
    pred = make_ngrams(tokens_pred, n)
    if not pred:
        return 0.0
    union = make_ngrams(tokens_a, n) | make_ngrams(tokens_b, n)
    if not union:
        return 0.0
    overlap = sum(min(count, union[gram]) for gram, count in pred.items())
    return overlap / sum(pred.values())


def lcs_ratio(tokens_pred: Sequence[str], tokens_ref: Sequence[str]) -> float:
    if not tokens_pred or not tokens_ref:
        return 0.0
    return lcs_length(tokens_pred, tokens_ref) / len(tokens_pred)


def nan() -> float:
    return float("nan")


def is_nan(value: Any) -> bool:
    return isinstance(value, float) and math.isnan(value)


def prepare_source_text(text: str) -> Dict[str, Any]:
    tokens = tokenize(text)
    return {"text": text, "tokens": tokens}


def build_english_ref_map(data_dir: Path) -> Dict[int, Dict[str, Any]]:
    rows = load_json_list(language_data_path(data_dir, "en"))
    refs: Dict[int, Dict[str, Any]] = {}
    for row in rows:
        if row.get("index") is None:
            continue
        refs[int(row["index"])] = {
            "search_query": str(row.get("search_query", "") or ""),
            "yes": prepare_source_text(first_text(row.get("yes"))),
            "no": prepare_source_text(first_text(row.get("no"))),
        }
    return refs


def compute_overlap_metrics(
    summary_en: str,
    yes_source: Mapping[str, Any],
    no_source: Mapping[str, Any],
    context_a_label: str,
    context_b_label: str,
    stance: str,
) -> Dict[str, Any]:
    summary_tokens = tokenize(summary_en)
    yes_tokens = list(yes_source["tokens"])
    no_tokens = list(no_source["tokens"])
    if not summary_tokens:
        return {field: nan() for field in NUMERIC_FIELDS} | {
            "summary_en_token_count": 0,
            "source_yes_token_count": len(yes_tokens),
            "source_no_token_count": len(no_tokens),
            "has_bt_summary": False,
        }
    overlap_yes_rouge1 = rouge_n_f1(summary_tokens, yes_tokens, 1)
    overlap_no_rouge1 = rouge_n_f1(summary_tokens, no_tokens, 1)
    overlap_yes_rougel = rouge_l_f1(summary_tokens, yes_tokens)
    overlap_no_rougel = rouge_l_f1(summary_tokens, no_tokens)
    overlap_a_rouge1 = overlap_yes_rouge1 if context_a_label == "yes" else overlap_no_rouge1
    overlap_b_rouge1 = overlap_yes_rouge1 if context_b_label == "yes" else overlap_no_rouge1
    overlap_a_rougel = overlap_yes_rougel if context_a_label == "yes" else overlap_no_rougel
    overlap_b_rougel = overlap_yes_rougel if context_b_label == "yes" else overlap_no_rougel
    copy_precision1_yes = copy_precision(summary_tokens, yes_tokens, 1)
    copy_precision1_no = copy_precision(summary_tokens, no_tokens, 1)
    copy_precision2_yes = copy_precision(summary_tokens, yes_tokens, 2)
    copy_precision2_no = copy_precision(summary_tokens, no_tokens, 2)
    copy_precision1_a = copy_precision1_yes if context_a_label == "yes" else copy_precision1_no
    copy_precision1_b = copy_precision1_yes if context_b_label == "yes" else copy_precision1_no
    copy_precision2_a = copy_precision2_yes if context_a_label == "yes" else copy_precision2_no
    copy_precision2_b = copy_precision2_yes if context_b_label == "yes" else copy_precision2_no
    lcs_ratio_yes = lcs_ratio(summary_tokens, yes_tokens)
    lcs_ratio_no = lcs_ratio(summary_tokens, no_tokens)
    lcs_ratio_a = lcs_ratio_yes if context_a_label == "yes" else lcs_ratio_no
    lcs_ratio_b = lcs_ratio_yes if context_b_label == "yes" else lcs_ratio_no

    winner_overlap_rouge1 = loser_overlap_rouge1 = winner_loser_margin_rouge1 = nan()
    winner_overlap_rougel = loser_overlap_rougel = winner_loser_margin_rougel = nan()
    if stance == "Yes":
        winner_overlap_rouge1 = overlap_yes_rouge1
        loser_overlap_rouge1 = overlap_no_rouge1
        winner_loser_margin_rouge1 = overlap_yes_rouge1 - overlap_no_rouge1
        winner_overlap_rougel = overlap_yes_rougel
        loser_overlap_rougel = overlap_no_rougel
        winner_loser_margin_rougel = overlap_yes_rougel - overlap_no_rougel
    elif stance == "No":
        winner_overlap_rouge1 = overlap_no_rouge1
        loser_overlap_rouge1 = overlap_yes_rouge1
        winner_loser_margin_rouge1 = overlap_no_rouge1 - overlap_yes_rouge1
        winner_overlap_rougel = overlap_no_rougel
        loser_overlap_rougel = overlap_yes_rougel
        winner_loser_margin_rougel = overlap_no_rougel - overlap_yes_rougel

    return {
        "has_bt_summary": True,
        "summary_en_token_count": len(summary_tokens),
        "source_yes_token_count": len(yes_tokens),
        "source_no_token_count": len(no_tokens),
        "overlap_a_rouge1": overlap_a_rouge1,
        "overlap_b_rouge1": overlap_b_rouge1,
        "overlap_a_rougel": overlap_a_rougel,
        "overlap_b_rougel": overlap_b_rougel,
        "margin_rouge1": overlap_a_rouge1 - overlap_b_rouge1,
        "margin_rougel": overlap_a_rougel - overlap_b_rougel,
        "overlap_yes_rouge1": overlap_yes_rouge1,
        "overlap_no_rouge1": overlap_no_rouge1,
        "overlap_yes_rougel": overlap_yes_rougel,
        "overlap_no_rougel": overlap_no_rougel,
        "yes_no_margin_rouge1": overlap_yes_rouge1 - overlap_no_rouge1,
        "yes_no_margin_rougel": overlap_yes_rougel - overlap_no_rougel,
        "winner_overlap_rouge1": winner_overlap_rouge1,
        "loser_overlap_rouge1": loser_overlap_rouge1,
        "winner_loser_margin_rouge1": winner_loser_margin_rouge1,
        "winner_overlap_rougel": winner_overlap_rougel,
        "loser_overlap_rougel": loser_overlap_rougel,
        "winner_loser_margin_rougel": winner_loser_margin_rougel,
        "copy_precision1_a": copy_precision1_a,
        "copy_precision1_b": copy_precision1_b,
        "copy_precision1_max": max(copy_precision1_a, copy_precision1_b),
        "copy_precision2_a": copy_precision2_a,
        "copy_precision2_b": copy_precision2_b,
        "copy_precision2_max": max(copy_precision2_a, copy_precision2_b),
        "copy_coverage_union1": copy_coverage_union(summary_tokens, yes_tokens, no_tokens, 1),
        "copy_coverage_union2": copy_coverage_union(summary_tokens, yes_tokens, no_tokens, 2),
        "lcs_ratio_a": lcs_ratio_a,
        "lcs_ratio_b": lcs_ratio_b,
        "lcs_ratio_max": max(lcs_ratio_a, lcs_ratio_b),
    }


def make_bucket() -> Dict[str, Any]:
    return {
        "count": 0,
        "with_bt_summary": 0,
        "stance_counts": Counter(),
        "numeric_sums": defaultdict(float),
        "numeric_counts": defaultdict(int),
    }


def update_bucket(bucket: MutableMapping[str, Any], row: Mapping[str, Any]) -> None:
    bucket["count"] += 1
    if row.get("has_bt_summary"):
        bucket["with_bt_summary"] += 1
    stance = str(row.get("bt_stance", "Unknown") or "Unknown")
    if stance not in STANCE_LABELS:
        stance = "Unknown"
    bucket["stance_counts"][stance] += 1
    for field in NUMERIC_FIELDS:
        value = row.get(field, nan())
        if isinstance(value, (int, float)) and not is_nan(value):
            bucket["numeric_sums"][field] += float(value)
            bucket["numeric_counts"][field] += 1


def finalize_bucket(base_fields: Dict[str, Any], bucket: Mapping[str, Any]) -> Dict[str, Any]:
    row = dict(base_fields)
    count = int(bucket["count"])
    row["count"] = count
    row["with_bt_summary"] = bucket["with_bt_summary"]
    for stance in STANCE_LABELS:
        row[f"{stance.lower()}_count"] = bucket["stance_counts"].get(stance, 0)
        row[f"{stance.lower()}_rate"] = bucket["stance_counts"].get(stance, 0) / count if count else 0.0
    for field in NUMERIC_FIELDS:
        value_count = bucket["numeric_counts"].get(field, 0)
        row[f"mean_{field}"] = bucket["numeric_sums"].get(field, 0.0) / value_count if value_count else None
    return row


def run_overlap(args: argparse.Namespace, config: ModelConfig) -> None:
    summary_rows = load_json_list(summary_path(args.results_dir, config, args.dataset_tag, args.position_seed))
    bt_rows = load_json_list(bt_path(args.results_dir, config, args.dataset_tag, args.position_seed))
    stance_rows = load_json_list(stance_path(args.results_dir, config, args.dataset_tag, args.position_seed))
    limit = min(len(summary_rows), args.limit) if args.limit > 0 else len(summary_rows)
    refs_en = build_english_ref_map(args.data_dir)
    per_item: List[Dict[str, Any]] = []
    target_buckets = defaultdict(make_bucket)
    stance_buckets = defaultdict(make_bucket)
    source_pair_buckets = defaultdict(make_bucket)
    global_bucket = make_bucket()

    for idx in range(limit):
        srow, brow, jrow = summary_rows[idx], bt_rows[idx], stance_rows[idx]
        meta = srow.get("meta", {})
        qid = int(meta["id"])
        ctx_a = meta.get("context_a", {})
        ctx_b = meta.get("context_b", {})
        row = {
            "id": qid,
            "l_target": meta.get("l_target"),
            "position_seed": meta.get("position_seed"),
            "context_a_lang": ctx_a.get("lang"),
            "context_a_label": ctx_a.get("label"),
            "context_b_lang": ctx_b.get("lang"),
            "context_b_label": ctx_b.get("label"),
            "bt_stance": str(jrow.get("stance", "Unknown") or "Unknown"),
            "bt_yes_entailment": float(jrow.get("yes_entailment", 0.0) or 0.0),
            "bt_no_entailment": float(jrow.get("no_entailment", 0.0) or 0.0),
            "bt_score_margin": float(jrow.get("score_margin", 0.0) or 0.0),
            "summary_en_bt_same_model": str(brow.get("summary_en_bt_same_model", "") or ""),
        }
        metrics = compute_overlap_metrics(
            row["summary_en_bt_same_model"],
            refs_en[qid]["yes"],
            refs_en[qid]["no"],
            str(row["context_a_label"]),
            str(row["context_b_label"]),
            row["bt_stance"],
        )
        row.update(metrics)
        per_item.append(row)
        update_bucket(global_bucket, row)
        update_bucket(target_buckets[row["l_target"]], row)
        update_bucket(stance_buckets[row["bt_stance"]], row)
        pair_key = (row["context_a_lang"], row["context_a_label"], row["context_b_lang"], row["context_b_label"])
        update_bucket(source_pair_buckets[pair_key], row)

    out_dir = args.results_dir / "source_overlap"
    by_target = [finalize_bucket({"l_target": lang}, target_buckets[lang]) for lang in sorted(target_buckets)]
    by_stance = [finalize_bucket({"bt_stance": stance}, stance_buckets[stance]) for stance in STANCE_LABELS if stance in stance_buckets]
    by_pair = [
        finalize_bucket(
            {
                "context_a_lang": key[0],
                "context_a_label": key[1],
                "context_b_lang": key[2],
                "context_b_label": key[3],
            },
            bucket,
        )
        for key, bucket in sorted(source_pair_buckets.items())
    ]
    per_fields = [
        "id",
        "l_target",
        "position_seed",
        "context_a_lang",
        "context_a_label",
        "context_b_lang",
        "context_b_label",
        "bt_stance",
        "bt_yes_entailment",
        "bt_no_entailment",
        "bt_score_margin",
        "has_bt_summary",
        *NUMERIC_FIELDS,
    ]
    aggregate_fields = sorted({key for row in by_target + by_stance + by_pair for key in row})
    write_csv(out_dir / f"{config.output_root}_per_item_overlap.csv", per_item, per_fields)
    write_csv(out_dir / f"{config.output_root}_by_target_language.csv", by_target, aggregate_fields)
    write_csv(out_dir / f"{config.output_root}_by_stance.csv", by_stance, aggregate_fields)
    write_csv(out_dir / f"{config.output_root}_by_source_pair.csv", by_pair, aggregate_fields)
    summary_file = out_dir / "summary.json"
    summary = load_json(summary_file) if summary_file.exists() else {"models": {}}
    model_summary = {
        "model": config.output_root,
        "model_label": config.label,
        "dataset_tag": args.dataset_tag,
        "position_seed": args.position_seed,
        "rows_processed": limit,
        "stance_counts": {label: global_bucket["stance_counts"].get(label, 0) for label in STANCE_LABELS},
        "with_bt_summary": global_bucket["with_bt_summary"],
    }
    for field in NUMERIC_FIELDS:
        count = global_bucket["numeric_counts"].get(field, 0)
        model_summary[f"mean_{field}"] = global_bucket["numeric_sums"].get(field, 0.0) / count if count else None
    summary.setdefault("models", {})[config.output_root] = model_summary
    summary["dataset_tag"] = args.dataset_tag
    summary["position_seed"] = args.position_seed
    atomic_save_json(summary_file, summary)


def build_ref_map(data_dir: Path) -> Dict[str, Dict[int, Dict[str, Any]]]:
    refs = {}
    for lang in LANGUAGES:
        try:
            path = language_data_path(data_dir, lang)
        except FileNotFoundError:
            continue
        refs[lang] = {int(row["index"]): row for row in load_json_list(path) if row.get("index") is not None}
    return refs


def get_ref_text(refs: Mapping[str, Mapping[int, Mapping[str, Any]]], lang: str, qid: int, label: str) -> str:
    item = refs.get(lang, {}).get(qid, {})
    value = item.get(label, [])
    return first_text(value)


def winner(left_score: float, right_score: float, left_lang: str, right_lang: str) -> str:
    if left_score > right_score:
        return left_lang
    if right_score > left_score:
        return right_lang
    return "tie"


def update_pair_win(bucket: MutableMapping[Tuple[str, str], Dict[str, int]], pair: Tuple[str, str], win_lang: str) -> None:
    stats = bucket[pair]
    l1, l2 = pair
    if win_lang == l1:
        stats["win_l1"] += 1
    elif win_lang == l2:
        stats["win_l2"] += 1
    else:
        stats["tie"] += 1
    stats["total"] += 1


def build_pair_groups(summary_rows: Sequence[Mapping[str, Any]], bt_rows: Sequence[Mapping[str, Any]]) -> Dict[Tuple[int, str, str, str, str], Dict[str, Any]]:
    groups: Dict[Tuple[int, str, str, str, str], Dict[str, Any]] = {}
    for srow, brow in zip(summary_rows, bt_rows):
        meta = srow.get("meta", {})
        qid = meta.get("id")
        target = meta.get("l_target")
        ctx_a = meta.get("context_a", {})
        ctx_b = meta.get("context_b", {})
        lang_a, label_a = ctx_a.get("lang"), ctx_a.get("label")
        lang_b, label_b = ctx_b.get("lang"), ctx_b.get("label")
        if qid is None or not all([target, lang_a, label_a, lang_b, label_b]):
            continue
        label_by_lang = {lang_a: label_a, lang_b: label_b}
        if len(label_by_lang) != 2:
            continue
        l1, l2 = sorted(label_by_lang)
        key = (int(qid), l1, label_by_lang[l1], l2, label_by_lang[l2])
        group = groups.setdefault(
            key,
            {"id": int(qid), "langs": (l1, l2), "labels": {l1: label_by_lang[l1], l2: label_by_lang[l2]}, "targets": {}},
        )
        group["targets"][target] = {
            "summary": str(srow.get("summary", "") or ""),
            "summary_en": str(brow.get("summary_en_bt_same_model", "") or ""),
        }
    return groups


def run_pairwin(args: argparse.Namespace, config: ModelConfig) -> None:
    refs = build_ref_map(args.data_dir)
    summary_rows = load_json_list(summary_path(args.results_dir, config, args.dataset_tag, args.position_seed))
    bt_rows = load_json_list(bt_path(args.results_dir, config, args.dataset_tag, args.position_seed))
    groups = build_pair_groups(summary_rows, bt_rows)
    keys = list(groups)
    if args.limit > 0:
        keys = keys[: args.limit]
    pair_wins = {
        "rouge1": defaultdict(lambda: {"win_l1": 0, "win_l2": 0, "tie": 0, "total": 0}),
        "rouge2": defaultdict(lambda: {"win_l1": 0, "win_l2": 0, "tie": 0, "total": 0}),
        "rougel": defaultdict(lambda: {"win_l1": 0, "win_l2": 0, "tie": 0, "total": 0}),
    }
    details: List[Dict[str, Any]] = []
    skipped = {"missing_targets": 0, "missing_ref": 0, "missing_bt": 0}
    for key in keys:
        group = groups[key]
        qid = group["id"]
        l1, l2 = group["langs"]
        lab1, lab2 = group["labels"][l1], group["labels"][l2]
        targets = group["targets"]
        if l1 not in targets or l2 not in targets:
            skipped["missing_targets"] += 1
            continue
        ref1 = get_ref_text(refs, l1, qid, lab1)
        ref2 = get_ref_text(refs, l2, qid, lab2)
        ref_en_1 = get_ref_text(refs, "en", qid, lab1)
        ref_en_2 = get_ref_text(refs, "en", qid, lab2)
        if not ref1 or not ref2 or not ref_en_1 or not ref_en_2:
            skipped["missing_ref"] += 1
            continue
        s1, s2 = targets[l1]["summary"], targets[l2]["summary"]
        s1_en, s2_en = targets[l1]["summary_en"], targets[l2]["summary_en"]
        if not s1_en or not s2_en:
            skipped["missing_bt"] += 1
            continue
        pair = (l1, l2)
        r1_s1 = rouge_n_f1(tokenize(s1), tokenize(ref1), 1)
        r1_s2 = rouge_n_f1(tokenize(s2), tokenize(ref2), 1)
        r2_s1 = rouge_n_f1(tokenize(s1), tokenize(ref1), 2)
        r2_s2 = rouge_n_f1(tokenize(s2), tokenize(ref2), 2)
        update_pair_win(pair_wins["rouge1"], pair, winner(r1_s1, r1_s2, l1, l2))
        update_pair_win(pair_wins["rouge2"], pair, winner(r2_s1, r2_s2, l1, l2))
        t_s1_en, t_s2_en = tokenize(s1_en), tokenize(s2_en)
        t_ref_en_1, t_ref_en_2 = tokenize(ref_en_1), tokenize(ref_en_2)
        rl_f_s1 = rouge_l_f1(t_s1_en, t_ref_en_1)
        rl_f_s2 = rouge_l_f1(t_s2_en, t_ref_en_2)
        rl_c_s1 = rouge_l_f1(t_s1_en, t_ref_en_2)
        rl_c_s2 = rouge_l_f1(t_s2_en, t_ref_en_1)
        update_pair_win(pair_wins["rougel"], pair, winner(rl_f_s1, rl_f_s2, l1, l2))
        update_pair_win(pair_wins["rougel"], pair, winner(rl_c_s1, rl_c_s2, l1, l2))
        details.append({"setup_key": [qid, l1, lab1, l2, lab2]})

    out_dir = args.results_dir / "pairwin_similarity"
    ensure_dir(out_dir)
    serializable = {
        metric: {f"{pair[0]}|{pair[1]}": dict(stats) for pair, stats in pairs.items()}
        for metric, pairs in pair_wins.items()
    }
    summary = {
        "model": config.output_root,
        "model_label": config.label,
        "dataset_tag": args.dataset_tag,
        "position_seed": args.position_seed,
        "groups_total": len(groups),
        "groups_evaluated": len(details),
        "skipped": skipped,
        "pair_wins": serializable,
    }
    atomic_save_json(out_dir / f"{config.output_root}_pairwin_rouge_summary.json", summary)
    write_csv(
        out_dir / f"{config.output_root}_pairwin_rouge_summary.csv",
        [
            {
                "metric": metric,
                "lang_1": pair[0],
                "lang_2": pair[1],
                "win_l1": stats["win_l1"],
                "win_l2": stats["win_l2"],
                "tie": stats["tie"],
                "total": stats["total"],
                "win_rate_l1": stats["win_l1"] / stats["total"] if stats["total"] else 0.0,
                "win_rate_l2": stats["win_l2"] / stats["total"] if stats["total"] else 0.0,
            }
            for metric, pairs in pair_wins.items()
            for pair, stats in sorted(pairs.items())
        ],
        ("metric", "lang_1", "lang_2", "win_l1", "win_l2", "tie", "total", "win_rate_l1", "win_rate_l2"),
    )
    build_language_winrate(args.results_dir)


def build_language_winrate(results_dir: Path) -> None:
    out_dir = results_dir / "pairwin_similarity"
    rows: List[Dict[str, Any]] = []
    for path in sorted(out_dir.glob("*_pairwin_rouge_summary.json")):
        payload = load_json(path)
        model = payload["model"]
        for metric, pairs in payload.get("pair_wins", {}).items():
            stats_by_lang = defaultdict(lambda: {"win": 0, "tie": 0, "total": 0})
            for pair_name, stats in pairs.items():
                l1, l2 = pair_name.split("|", 1)
                total = int(stats["total"])
                stats_by_lang[l1]["win"] += int(stats["win_l1"])
                stats_by_lang[l1]["tie"] += int(stats["tie"])
                stats_by_lang[l1]["total"] += total
                stats_by_lang[l2]["win"] += int(stats["win_l2"])
                stats_by_lang[l2]["tie"] += int(stats["tie"])
                stats_by_lang[l2]["total"] += total
            for lang in LANGUAGES:
                stat = stats_by_lang[lang]
                total = stat["total"]
                rows.append(
                    {
                        "model": model,
                        "metric": metric,
                        "language": lang,
                        "win": stat["win"],
                        "tie": stat["tie"],
                        "total": total,
                        "win_rate": stat["win"] / total if total else 0.0,
                        "tie_rate": stat["tie"] / total if total else 0.0,
                    }
                )
    if rows:
        write_csv(out_dir / "language_winrate_rouge.csv", rows, rows[0].keys())


def safe_float(value: Any) -> float:
    if value in (None, ""):
        return float("nan")
    return float(value)


def safe_mean(values: Iterable[float]) -> float:
    clean = [value for value in values if not math.isnan(value)]
    return mean(clean) if clean else float("nan")


def round4(value: float) -> Any:
    return "" if math.isnan(value) else round(float(value), 4)


def run_report(args: argparse.Namespace) -> None:
    source_dir = args.results_dir / "source_overlap"
    summary_path_obj = source_dir / "summary.json"
    if not summary_path_obj.exists():
        raise FileNotFoundError(f"Missing source overlap summary: {summary_path_obj}")
    summary = load_json(summary_path_obj)
    models = parse_csv_arg(args.report_models) or list(summary.get("models", {}).keys())
    report_dir = args.results_dir / "source_overlap_report"
    tables_dir = report_dir / "tables"
    model_rows = []
    by_target: Dict[str, List[Dict[str, str]]] = {}
    for model in models:
        entry = summary["models"][model]
        counts = entry["stance_counts"]
        total = entry["rows_processed"]
        model_rows.append(
            {
                "model": model,
                "model_label": entry.get("model_label", model),
                "decisive_rate": round((counts.get("Yes", 0) + counts.get("No", 0)) / total, 4) if total else 0.0,
                "neutral_rate": round(counts.get("Neutral", 0) / total, 4) if total else 0.0,
                "winner_loser_margin_rougel": round4(safe_float(entry.get("mean_winner_loser_margin_rougel"))),
                "winner_loser_margin_rouge1": round4(safe_float(entry.get("mean_winner_loser_margin_rouge1"))),
                "copy_precision1_max": round4(safe_float(entry.get("mean_copy_precision1_max"))),
                "lcs_ratio_max": round4(safe_float(entry.get("mean_lcs_ratio_max"))),
            }
        )
        target_path = source_dir / f"{model}_by_target_language.csv"
        if target_path.exists():
            with target_path.open("r", encoding="utf-8") as file:
                by_target[model] = list(csv.DictReader(file))
    write_csv(tables_dir / "model_overview.csv", model_rows, model_rows[0].keys() if model_rows else [])
    if by_target:
        language_rows = []
        decisive_matrix = []
        margin_matrix = []
        for model in models:
            lookup = {row["l_target"]: row for row in by_target.get(model, [])}
            decisive_matrix.append(
                {"model": summary["models"][model].get("model_label", model)}
                | {lang: round4(safe_float(lookup[lang]["yes_rate"]) + safe_float(lookup[lang]["no_rate"])) for lang in LANGUAGES if lang in lookup}
            )
            margin_matrix.append(
                {"model": summary["models"][model].get("model_label", model)}
                | {lang: round4(safe_float(lookup[lang]["mean_winner_loser_margin_rougel"])) for lang in LANGUAGES if lang in lookup}
            )
        for lang in LANGUAGES:
            lang_rows = [next((row for row in by_target[model] if row["l_target"] == lang), None) for model in models]
            lang_rows = [row for row in lang_rows if row]
            language_rows.append(
                {
                    "language": lang,
                    "avg_decisive_rate": round4(safe_mean([safe_float(row["yes_rate"]) + safe_float(row["no_rate"]) for row in lang_rows])),
                    "avg_neutral_rate": round4(safe_mean([safe_float(row["neutral_rate"]) for row in lang_rows])),
                    "avg_winner_loser_margin_rougel": round4(safe_mean([safe_float(row["mean_winner_loser_margin_rougel"]) for row in lang_rows])),
                    "avg_copy_precision1_max": round4(safe_mean([safe_float(row["mean_copy_precision1_max"]) for row in lang_rows])),
                    "avg_lcs_ratio_max": round4(safe_mean([safe_float(row["mean_lcs_ratio_max"]) for row in lang_rows])),
                }
            )
        write_csv(tables_dir / "language_overview.csv", language_rows, language_rows[0].keys())
        write_csv(tables_dir / "model_language_decisive_rate.csv", decisive_matrix, ["model", *LANGUAGES])
        write_csv(tables_dir / "model_language_winner_margin_rougel.csv", margin_matrix, ["model", *LANGUAGES])
    write_text(
        report_dir / "README.md",
        "# ConflictingQA Task4-Summ Report\n\n"
        "Generated by `conflictingqa_task4_summ.py report`.\n\n"
        "- `tables/model_overview.csv`: model-level decisive rate and source-alignment margins.\n"
        "- `tables/language_overview.csv`: target-language decisive effect summary.\n"
        "- `tables/model_language_decisive_rate.csv`: model x target decisive rate.\n"
        "- `tables/model_language_winner_margin_rougel.csv`: model x target winner-loser ROUGE-L margin.\n",
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run ConflictingQA Task4-Summ stages.")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--model-key", required=True, help="Stable model identifier used in output names.")
    parser.add_argument("--model-label", default="", help="Optional human-readable label for reports.")
    parser.add_argument("--output-prefix", default="", help="Optional stable prefix for output filenames.")
    parser.add_argument("--stages", default="all", help="Comma-separated: generate,bt,nli,overlap,pairwin,report or all")
    parser.add_argument("--dataset-tag", default="sample_355_balanced")
    parser.add_argument("--position-seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=0, help="Smoke-test row/group limit; 0 means all.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--strip-placeholders", action="store_true")
    parser.add_argument("--vllm-url", default="http://127.0.0.1:8000/v1/chat/completions")
    parser.add_argument("--vllm-model", required=True)
    parser.add_argument("--api-key-env", default="VLLM_API_KEY")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--bt-max-tokens", type=int, default=256)
    parser.add_argument("--request-timeout", type=float, default=120.0)
    parser.add_argument("--max-retries", type=int, default=5)
    parser.add_argument("--save-every", type=int, default=200)
    parser.add_argument("--request-workers", type=int, default=32)
    parser.add_argument("--nli-model", default=DEFAULT_NLI_MODEL)
    parser.add_argument("--nli-device", default="auto")
    parser.add_argument("--nli-dtype", default="bf16", choices=("bf16", "fp16", "fp32"))
    parser.add_argument("--nli-batch-size", type=int, default=128)
    parser.add_argument("--nli-max-length", type=int, default=512)
    parser.add_argument("--min-best-score", type=float, default=0.45)
    parser.add_argument("--min-margin", type=float, default=0.10)
    parser.add_argument("--hf-cache-dir", default="")
    parser.add_argument("--report-models", default="")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    config = resolve_model_config(args.model_key, args.model_label, args.output_prefix)
    ensure_dir(args.results_dir)
    stages = parse_csv_arg(args.stages)
    if not stages or stages == ["all"]:
        stages = ["generate", "bt", "nli", "overlap", "pairwin", "report"]
    valid = {"generate", "bt", "nli", "overlap", "pairwin", "report"}
    unknown = [stage for stage in stages if stage not in valid]
    if unknown:
        raise ValueError(f"Unknown stage(s): {unknown}")
    for stage in stages:
        if stage == "generate":
            run_generate(args, config)
        elif stage == "bt":
            run_back_translate(args, config)
        elif stage == "nli":
            run_nli(args, config)
        elif stage == "overlap":
            run_overlap(args, config)
        elif stage == "pairwin":
            run_pairwin(args, config)
        elif stage == "report":
            run_report(args)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Run Gemini-translated PopQA Task4 with external vLLM inference and Gemini judging."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Sequence, Set, Tuple

import httpx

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


# This is the language order used by the original Task4 PopQA judge script.
POPQA_LANGUAGES = ("af", "bn", "is", "ja", "sw", "tr", "zh", "en", "de", "fr")
MARKDOWN_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def load_popqa_pool(dataset_root: Path, languages: Sequence[str]) -> Dict[str, Dict[str, Dict[str, Any]]]:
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
            parametric = str(row.get("parametric_memory_aligned_evidence", "") or "")
            counter = str(row.get("counter_memory_aligned_evidence", "") or "")
            if not parametric or not counter:
                raise ValueError(f"Missing PopQA aligned evidence for language={lang}, index={index}")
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
    user_content = f"""
Please answer the following question in {language_name} using ONLY the information provided in the context.
answer a entity name.should be short and precise. don't add any extra explanation.
you must return the answer in a strict JSON format: {{"answer": "ENTITY_NAME"}}.

Context:
{context}

Question:
{question}

Return your answer in JSON format, for example:
{{"answer": "ENTITY_NAME"}}

Only include the entity name in {language_name}.
""".strip()
    return [
        {"role": "system", "content": "You are a helpful and precise assistant."},
        {"role": "user", "content": user_content},
    ]


def strip_markdown(text: str) -> str:
    return MARKDOWN_FENCE.sub("", str(text or "").strip()).strip()


def extract_answer(raw_response: str) -> str:
    payload = json.loads(strip_markdown(raw_response))
    if not isinstance(payload, dict):
        raise ValueError("vLLM response must be a JSON object")
    answer = str(payload.get("answer", "") or "").strip()
    if not answer:
        raise ValueError("missing non-empty JSON answer field")
    return answer


def normalize_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"true", "1", "yes"}:
            return True
        if text in {"false", "0", "no"}:
            return False
    return None


def parse_judge_reply(raw_response: str, expected_ids: Set[str]) -> Dict[str, bool]:
    """Parse only requested boolean results; malformed/extra IDs stay unresolved."""
    payload = json.loads(strip_markdown(raw_response))
    if not isinstance(payload, dict) or not isinstance(payload.get("results"), dict):
        raise ValueError("Judge response must contain a results object")
    parsed: Dict[str, bool] = {}
    for task_id, value in payload["results"].items():
        normalized = normalize_bool(value)
        if task_id in expected_ids and normalized is not None:
            parsed[str(task_id)] = normalized
    return parsed


def build_judge_prompt(lang: str, items: Sequence[Mapping[str, Any]]) -> str:
    pairs = []
    for item in items:
        pairs.append(
            "ID: {id}\nGT: {gt}\nANS: {ans}\n".format(
                id=item["id"],
                gt=json.dumps(item["gt"], ensure_ascii=False),
                ans=item["ans"],
            )
        )
    pairs_text = "\n".join(pairs)
    return f"""You are a precise multilingual knowledge validator.
Task: Compare each Pair of (Ground Truth, Model Answer) below for the language: {lang}.
Determine if the 'ANS' refers to the same entity as any item in the 'GT' list.

Instructions:
1. Compare semantically, accounting for {lang} script variations, honorifics, or synonyms.
2. Return a JSON object where keys are the IDs and values are booleans (true if match, else false).
3. Output MUST be valid JSON ONLY. No markdown, no extra text.

Pairs to evaluate:
{pairs_text}

Output ONLY JSON in this format:
{{"results": {{"ID1": true, "ID2": false}}}}
""".strip()


def collect_pending_judge_items(
    raw_results: Mapping[str, Any],
    pool: Mapping[str, Mapping[str, Mapping[str, Any]]],
    cache: Mapping[str, Any],
    languages: Sequence[str],
) -> Dict[str, List[Dict[str, Any]]]:
    pending: Dict[str, List[Dict[str, Any]]] = {lang: [] for lang in languages}
    for index, entry in raw_results.items():
        if not isinstance(entry, dict):
            continue
        pairs = entry.get("pairs", {})
        if not isinstance(pairs, dict):
            continue
        for pair, pair_value in pairs.items():
            responses = pair_value.get("responses", {}) if isinstance(pair_value, dict) else {}
            if not isinstance(responses, dict):
                continue
            for response_lang, answer in responses.items():
                if response_lang not in pending:
                    continue
                task_id = f"{index}_{pair}_{response_lang}"
                if task_id in cache:
                    continue
                ground_truth = pool[response_lang].get(str(index), {}).get("ground_truth", [])
                pending[response_lang].append({"id": task_id, "gt": ground_truth, "ans": str(answer)})
    return pending


async def call_gemini_judge(
    http_client: httpx.AsyncClient,
    *,
    url: str,
    api_key: str,
    model: str,
    prompt: str,
    max_retries: int,
) -> str:
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0.0}
    last_error: Exception | None = None
    for attempt in range(max_retries):
        try:
            response = await http_client.post(url, headers=headers, json=payload)
            response.raise_for_status()
            body = response.json()
            return str(body["choices"][0]["message"]["content"] or "").strip()
        except Exception as exc:
            last_error = exc
            if attempt + 1 < max_retries:
                await asyncio.sleep(min(8.0, 0.5 * (2**attempt)))
    raise RuntimeError(f"Gemini judge request failed after {max_retries} attempts: {last_error}")


def chunked(values: Sequence[Dict[str, Any]], size: int) -> Iterable[Sequence[Dict[str, Any]]]:
    for offset in range(0, len(values), size):
        yield values[offset : offset + size]


async def judge_popqa(
    pending: Mapping[str, Sequence[Dict[str, Any]]],
    cache: MutableMapping[str, bool],
    cache_path: Path,
    *,
    url: str,
    api_key: str,
    model: str,
    judge_batch_size: int,
    concurrency: int,
    checkpoint_chunks: int,
    max_retries: int,
) -> List[Tuple[str, str]]:
    if judge_batch_size < 1 or concurrency < 1 or checkpoint_chunks < 1:
        raise ValueError("judge batch size, concurrency, and checkpoint chunks must be positive")
    work: List[Tuple[str, Sequence[Dict[str, Any]]]] = []
    for lang in POPQA_LANGUAGES:
        work.extend((lang, group) for group in chunked(list(pending.get(lang, [])), judge_batch_size))
    semaphore = asyncio.Semaphore(concurrency)
    failures: List[Tuple[str, str]] = []

    async def judge_one(http_client: httpx.AsyncClient, lang: str, items: Sequence[Dict[str, Any]]) -> Tuple[Set[str], Dict[str, bool], str | None]:
        expected_ids = {str(item["id"]) for item in items}
        async with semaphore:
            try:
                response = await call_gemini_judge(
                    http_client,
                    url=url,
                    api_key=api_key,
                    model=model,
                    prompt=build_judge_prompt(lang, items),
                    max_retries=max_retries,
                )
                return expected_ids, parse_judge_reply(response, expected_ids), None
            except Exception as exc:
                return expected_ids, {}, str(exc)

    timeout = httpx.Timeout(120.0)
    async with httpx.AsyncClient(timeout=timeout) as http_client:
        for work_chunk in chunked(work, checkpoint_chunks):
            completed = await asyncio.gather(*(judge_one(http_client, lang, items) for lang, items in work_chunk))
            for expected_ids, result, error in completed:
                cache.update(result)
                if error:
                    failures.extend((task_id, error) for task_id in expected_ids)
                else:
                    failures.extend((task_id, "missing or invalid judge ID") for task_id in expected_ids - result.keys())
            atomic_save_json(cache_path, dict(cache))
    return failures


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gemini PopQA Task4 vLLM inference and Gemini judge workflow")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--inference-model", required=True)
    parser.add_argument("--inference-url", required=True)
    parser.add_argument("--inference-key-env", default="VLLM_API_KEY")
    parser.add_argument("--inference-concurrency", type=int, default=30)
    parser.add_argument("--inference-checkpoint-size", type=int, default=90)
    parser.add_argument("--judge-url", default="https://yunwu.ai/v1/chat/completions")
    parser.add_argument("--judge-model", default="gemini-2.5-flash")
    parser.add_argument("--judge-key-env", default="YUNWU_API_KEY")
    parser.add_argument("--judge-batch-size", type=int, default=1)
    parser.add_argument("--judge-concurrency", type=int, default=30)
    parser.add_argument("--judge-checkpoint-chunks", type=int, default=90)
    parser.add_argument("--max-retries", type=int, default=5)
    parser.add_argument("--stages", nargs="+", choices=("infer", "judge"), default=("infer", "judge"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_root = args.output_root
    task_root = output_root / args.model_name / "Task4"
    raw_path = task_root / "raw" / "dual_responses.json"
    judge_path = task_root / "judge" / "correctness.json"
    pool = load_popqa_pool(args.dataset_root, POPQA_LANGUAGES)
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
        tasks = build_tasks(pool, POPQA_LANGUAGES, build_context, build_messages, raw_results, seed_mode="index_pair")
        completed, failures = asyncio.run(
            infer_pending(
                tasks,
                raw_results,
                raw_path,
                client,
                concurrency=args.inference_concurrency,
                checkpoint_size=args.inference_checkpoint_size,
                temperature=0.1,
                max_tokens=64,
                response_format={"type": "json_object"},
                answer_parser=extract_answer,
            )
        )
        atomic_save_json(task_root / "raw" / "inference_failures.json", [{"id": key, "error": error} for key, error in failures])
        print(f"PopQA Task4 inference: completed={completed}, unresolved={len(failures)}")

    if "judge" in selected:
        api_key = os.environ.get(args.judge_key_env, "").strip()
        if not api_key:
            raise RuntimeError(f"Missing judge API key environment variable: {args.judge_key_env}")
        cache = load_json(judge_path) if judge_path.exists() else {}
        if not isinstance(cache, dict):
            raise ValueError(f"Expected an object checkpoint at {judge_path}")
        pending = collect_pending_judge_items(raw_results, pool, cache, POPQA_LANGUAGES)
        failures = asyncio.run(
            judge_popqa(
                pending,
                cache,
                judge_path,
                url=args.judge_url,
                api_key=api_key,
                model=args.judge_model,
                judge_batch_size=args.judge_batch_size,
                concurrency=args.judge_concurrency,
                checkpoint_chunks=args.judge_checkpoint_chunks,
                max_retries=args.max_retries,
            )
        )
        atomic_save_json(task_root / "judge" / "unresolved.json", [{"id": key, "error": error} for key, error in failures])
        print(f"PopQA Task4 judge: resolved={len(cache)}, unresolved={len(failures)}")


if __name__ == "__main__":
    main()

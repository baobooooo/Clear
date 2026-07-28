#!/usr/bin/env python3
"""Judge completed Task4 PopQA QA outputs without importing the inference runtime."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
from pathlib import Path
from typing import Any, Iterable, Mapping, MutableMapping, Sequence

import httpx


POPQA_LANGUAGES = ("af", "bn", "is", "ja", "sw", "tr", "zh", "en", "de", "fr")
MARKDOWN_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def load_json(path: Path) -> Any:
    if path.suffix == ".jsonl":
        with path.open("r", encoding="utf-8") as file:
            return [json.loads(line) for line in file if line.strip()]
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def language_data_path(dataset_root: Path, language: str) -> Path:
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
    with temporary.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)
    temporary.replace(path)


def load_popqa_ground_truths(dataset_root: Path) -> dict[str, dict[str, Any]]:
    pool: dict[str, dict[str, Any]] = {}
    for language in POPQA_LANGUAGES:
        rows = load_json(language_data_path(dataset_root, language))
        if not isinstance(rows, list):
            raise ValueError(f"Expected a JSON list for {language}")
        pool[language] = {
            str(row["index"]): row.get("ground_truth", [])
            for row in rows
            if isinstance(row, dict) and row.get("index") is not None
        }
    return pool


def strip_markdown(text: str) -> str:
    return MARKDOWN_FENCE.sub("", str(text or "").strip()).strip()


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


def parse_judge_reply(raw_response: str, expected_ids: set[str]) -> dict[str, bool]:
    payload = json.loads(strip_markdown(raw_response))
    if not isinstance(payload, dict) or not isinstance(payload.get("results"), dict):
        raise ValueError("Judge response must contain a results object")
    parsed: dict[str, bool] = {}
    for task_id, value in payload["results"].items():
        normalized = normalize_bool(value)
        if task_id in expected_ids and normalized is not None:
            parsed[str(task_id)] = normalized
    return parsed


def build_judge_prompt(language: str, items: Sequence[Mapping[str, Any]]) -> str:
    pairs = [
        "ID: {id}\nGT: {gt}\nANS: {ans}\n".format(
            id=item["id"],
            gt=json.dumps(item["gt"], ensure_ascii=False),
            ans=item["ans"],
        )
        for item in items
    ]
    pairs_text = "\n".join(pairs)
    return f"""You are a precise multilingual knowledge validator.
Task: Compare each Pair of (Ground Truth, Model Answer) below for the language: {language}.
Determine if the 'ANS' refers to the same entity as any item in the 'GT' list.

Instructions:
1. Compare semantically, accounting for {language} script variations, honorifics, or synonyms.
2. Return a JSON object where keys are the IDs and values are booleans (true if match, else false).
3. Output MUST be valid JSON ONLY. No markdown, no extra text.

Pairs to evaluate:
{pairs_text}

Output ONLY JSON in this format:
{{"results": {{"ID1": true, "ID2": false}}}}""".strip()


def collect_pending_judge_items(
    raw_results: Mapping[str, Any],
    ground_truths: Mapping[str, Mapping[str, Any]],
    cache: Mapping[str, Any],
) -> dict[str, list[dict[str, Any]]]:
    pending = {language: [] for language in POPQA_LANGUAGES}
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
                if str(index) not in ground_truths[response_lang]:
                    raise KeyError(f"Missing ground truth for {task_id}")
                pending[response_lang].append(
                    {
                        "id": task_id,
                        "gt": ground_truths[response_lang][str(index)],
                        "ans": str(answer),
                    }
                )
    return pending


def chunked(values: Sequence[dict[str, Any]], size: int) -> Iterable[Sequence[dict[str, Any]]]:
    for offset in range(0, len(values), size):
        yield values[offset : offset + size]


async def call_judge(
    client: httpx.AsyncClient,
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
            response = await client.post(url, headers=headers, json=payload)
            response.raise_for_status()
            body = response.json()
            return str(body["choices"][0]["message"]["content"] or "").strip()
        except Exception as exc:
            last_error = exc
            if attempt + 1 < max_retries:
                await asyncio.sleep(min(8.0, 0.5 * (2**attempt)))
    raise RuntimeError(f"Gemini judge request failed after {max_retries} attempts: {last_error}")


async def judge_pending(
    pending: Mapping[str, Sequence[dict[str, Any]]],
    cache: MutableMapping[str, bool],
    cache_path: Path,
    *,
    url: str,
    api_key: str,
    model: str,
    batch_size: int,
    concurrency: int,
    checkpoint_chunks: int,
    max_retries: int,
) -> list[tuple[str, str]]:
    work: list[tuple[str, Sequence[dict[str, Any]]]] = []
    for language in POPQA_LANGUAGES:
        work.extend((language, group) for group in chunked(list(pending[language]), batch_size))
    semaphore = asyncio.Semaphore(concurrency)
    failures: list[tuple[str, str]] = []

    async def judge_one(
        client: httpx.AsyncClient,
        language: str,
        items: Sequence[dict[str, Any]],
    ) -> tuple[set[str], dict[str, bool], str | None]:
        expected_ids = {str(item["id"]) for item in items}
        async with semaphore:
            try:
                response = await call_judge(
                    client,
                    url=url,
                    api_key=api_key,
                    model=model,
                    prompt=build_judge_prompt(language, items),
                    max_retries=max_retries,
                )
                return expected_ids, parse_judge_reply(response, expected_ids), None
            except Exception as exc:
                return expected_ids, {}, str(exc)

    timeout = httpx.Timeout(120.0)
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(timeout=timeout, limits=limits) as client:
        for offset in range(0, len(work), checkpoint_chunks):
            completed = await asyncio.gather(
                *(judge_one(client, language, items) for language, items in work[offset : offset + checkpoint_chunks])
            )
            for expected_ids, decisions, error in completed:
                cache.update(decisions)
                if error:
                    failures.extend((task_id, error) for task_id in expected_ids)
                else:
                    failures.extend((task_id, "missing or invalid judge ID") for task_id in expected_ids - decisions.keys())
            atomic_save_json(cache_path, dict(cache))
            print(
                f"[checkpoint] {cache_path.parent.parent.name}: resolved={len(cache)} failures_this_run={len(failures)}",
                flush=True,
            )
    return failures


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Judge existing Task4 PopQA QA raw outputs.")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--judge-url", default="https://yunwu.ai/v1/chat/completions")
    parser.add_argument("--judge-model", default="gemini-2.5-flash")
    parser.add_argument("--api-key-env", default="YUNWU_API_KEY")
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--concurrency", type=int, default=1000)
    parser.add_argument("--checkpoint-chunks", type=int, default=1000)
    parser.add_argument("--max-retries", type=int, default=5)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.batch_size < 1 or args.concurrency < 1:
        raise ValueError("batch_size and concurrency must be positive")
    api_key = os.environ.get(args.api_key_env, "").strip()
    if not api_key:
        raise RuntimeError(f"Missing judge API key environment variable: {args.api_key_env}")
    output_root = args.output_root
    ground_truths = load_popqa_ground_truths(args.dataset_root)
    for model in args.models:
        task_root = output_root / model / "Task4"
        raw_path = task_root / "raw" / "dual_responses.json"
        judge_path = task_root / "judge" / "correctness.json"
        unresolved_path = task_root / "judge" / "unresolved.json"
        raw = load_json(raw_path)
        cache = load_json(judge_path) if judge_path.exists() else {}
        if not isinstance(raw, dict) or not isinstance(cache, dict):
            raise ValueError(f"Expected object checkpoints for {model}")
        pending = collect_pending_judge_items(raw, ground_truths, cache)
        pending_count = sum(len(items) for items in pending.values())
        print(f"[start] model={model} raw={sum(len(v.get('responses', {})) for entry in raw.values() for v in entry.get('pairs', {}).values())} cached={len(cache)} pending={pending_count}", flush=True)
        failures = asyncio.run(
            judge_pending(
                pending,
                cache,
                judge_path,
                url=args.judge_url,
                api_key=api_key,
                model=args.judge_model,
                batch_size=args.batch_size,
                concurrency=args.concurrency,
                checkpoint_chunks=args.checkpoint_chunks,
                max_retries=args.max_retries,
            )
        )
        atomic_save_json(unresolved_path, [{"id": task_id, "error": error} for task_id, error in failures])
        print(f"[done] model={model} resolved={len(cache)} unresolved={len(failures)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Shared, restartable runtime for the Gemini-dataset Task4 workflows."""

from __future__ import annotations

import asyncio
import itertools
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, Iterable, List, Mapping, MutableMapping, Sequence, Tuple

import httpx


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


@dataclass(frozen=True)
class InferenceTask:
    """One target-language answer for an ordered two-evidence language pair."""

    task_id: str
    index: str
    pair: str
    response_lang: str
    order: Tuple[str, str]
    messages: List[Dict[str, str]]


EvidenceBuilder = Callable[[str, str, str, str, random.Random], Tuple[str, Sequence[str]]]
PromptBuilder = Callable[[str, str, str], List[Dict[str, str]]]
AnswerParser = Callable[[str], str]


def load_json(path: Path) -> Any:
    if path.suffix == ".jsonl":
        with path.open("r", encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def language_data_path(dataset_root: Path, language: str) -> Path:
    """Resolve either private nested JSON or the public flat JSONL subset."""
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


def response_exists(existing: Mapping[str, Any], index: str, pair: str, response_lang: str) -> bool:
    value = (
        existing.get(index, {})
        .get("pairs", {})
        .get(pair, {})
        .get("responses", {})
        .get(response_lang)
    )
    return isinstance(value, str) and bool(value.strip())


def _order_rng(index: str, pair: str, seed_mode: str, sequential_rng: random.Random | None) -> random.Random:
    if seed_mode == "index_pair":
        return random.Random(f"{index}_{pair}")
    if seed_mode == "index_sequence":
        if sequential_rng is None:
            raise ValueError("index_sequence requires a per-index random generator")
        return sequential_rng
    raise ValueError(f"Unsupported seed mode: {seed_mode}")


def build_tasks(
    pool: Mapping[str, Mapping[str, Mapping[str, Any]]],
    languages: Sequence[str],
    evidence_builder: EvidenceBuilder,
    prompt_builder: PromptBuilder,
    existing: Mapping[str, Any],
    *,
    seed_mode: str = "index_pair",
) -> List[InferenceTask]:
    """Create all incomplete Task4 rows in the original deterministic order."""
    if not languages:
        return []
    reference_lang = languages[0]
    if reference_lang not in pool:
        raise ValueError(f"Reference language missing from pool: {reference_lang}")

    tasks: List[InferenceTask] = []
    for index in pool[reference_lang]:
        sequential_rng = random.Random(int(index)) if seed_mode == "index_sequence" else None
        for positive_lang, negative_lang in itertools.permutations(languages, 2):
            positive = pool.get(positive_lang, {}).get(index)
            negative = pool.get(negative_lang, {}).get(index)
            if positive is None or negative is None:
                continue
            pair = f"{positive_lang}_vs_{negative_lang}"
            rng = _order_rng(index, pair, seed_mode, sequential_rng)
            context, order = evidence_builder(
                str(positive["right"]), str(negative["fake"]), positive_lang, negative_lang, rng
            )
            if len(order) != 2 or set(order) != {"pos", "neg"}:
                raise ValueError(f"Invalid evidence order for index={index}, pair={pair}: {order}")
            for response_lang in (positive_lang, negative_lang):
                if response_exists(existing, index, pair, response_lang):
                    continue
                response_row = pool[response_lang][index]
                tasks.append(
                    InferenceTask(
                        task_id=f"{index}_{pair}_{response_lang}",
                        index=index,
                        pair=pair,
                        response_lang=response_lang,
                        order=(str(order[0]), str(order[1])),
                        messages=prompt_builder(response_lang, str(response_row["question"]), context),
                    )
                )
    return tasks


def merge_response(existing: MutableMapping[str, Any], task: InferenceTask, answer: str) -> None:
    """Merge one successful model response into the source-compatible result schema."""
    text = str(answer or "").strip()
    if not text:
        raise ValueError(f"Refusing to checkpoint an empty response for {task.task_id}")
    entry = existing.setdefault(task.index, {"index": int(task.index), "pairs": {}})
    pairs = entry.setdefault("pairs", {})
    pair_entry = pairs.setdefault(task.pair, {"order": list(task.order), "responses": {}})
    pair_entry.setdefault("responses", {})[task.response_lang] = text


def iter_chunks(values: Sequence[InferenceTask], size: int) -> Iterable[Sequence[InferenceTask]]:
    if size < 1:
        raise ValueError("chunk size must be positive")
    for offset in range(0, len(values), size):
        yield values[offset : offset + size]


class VLLMClient:
    """Minimal async client for a vLLM OpenAI-compatible chat endpoint."""

    def __init__(
        self,
        *,
        url: str,
        model: str,
        api_key_env: str,
        timeout_seconds: int,
        max_retries: int,
        disable_thinking: bool,
    ) -> None:
        self.url = url
        self.model = model
        self.api_key = os.environ.get(api_key_env, "").strip()
        if not self.api_key:
            raise RuntimeError(f"Missing inference API key environment variable: {api_key_env}")
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.disable_thinking = disable_thinking

    async def complete(
        self,
        client: httpx.AsyncClient,
        messages: Sequence[Mapping[str, str]],
        *,
        temperature: float,
        max_tokens: int,
        response_format: Mapping[str, str] | None = None,
    ) -> str:
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": list(messages),
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_format is not None:
            payload["response_format"] = dict(response_format)
        if self.disable_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                response = await client.post(self.url, headers=headers, json=payload)
                response.raise_for_status()
                body = response.json()
                return str(body["choices"][0]["message"]["content"] or "").strip()
            except Exception as exc:  # Preserve unfinished rows for a later resume.
                last_error = exc
                if attempt + 1 < self.max_retries:
                    await asyncio.sleep(min(8.0, 0.5 * (2**attempt)))
        raise RuntimeError(f"vLLM request failed after {self.max_retries} attempts: {last_error}")


async def infer_pending(
    tasks: Sequence[InferenceTask],
    existing: MutableMapping[str, Any],
    output_path: Path,
    client: VLLMClient,
    *,
    concurrency: int,
    checkpoint_size: int,
    temperature: float,
    max_tokens: int,
    response_format: Mapping[str, str] | None = None,
    answer_parser: AnswerParser | None = None,
) -> Tuple[int, List[Tuple[str, str]]]:
    """Infer pending rows with bounded concurrency and atomic chunk checkpoints."""
    if concurrency < 1:
        raise ValueError("inference concurrency must be positive")
    completed = 0
    failures: List[Tuple[str, str]] = []
    semaphore = asyncio.Semaphore(concurrency)
    timeout = httpx.Timeout(client.timeout_seconds)

    async def run_one(http_client: httpx.AsyncClient, task: InferenceTask) -> Tuple[InferenceTask, str | None, str | None]:
        async with semaphore:
            try:
                answer = await client.complete(
                    http_client,
                    task.messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    response_format=response_format,
                )
                return task, answer, None
            except Exception as exc:
                return task, None, str(exc)

    async with httpx.AsyncClient(timeout=timeout) as http_client:
        for chunk in iter_chunks(tasks, checkpoint_size):
            results = await asyncio.gather(*(run_one(http_client, task) for task in chunk))
            for task, answer, error in results:
                if error is not None:
                    failures.append((task.task_id, error))
                    continue
                try:
                    value = answer_parser(str(answer)) if answer_parser is not None else str(answer)
                    merge_response(existing, task, value)
                    completed += 1
                except Exception as exc:
                    failures.append((task.task_id, f"response parse error: {exc}"))
            atomic_save_json(output_path, existing)
    return completed, failures

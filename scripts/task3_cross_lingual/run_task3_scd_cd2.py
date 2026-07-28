#!/usr/bin/env python3
"""Run logits-level CD2/SCD decoding on CLKC Task3 rows."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import random
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


INFERENCE_TEMPERATURE = 0.01
CD2_ALPHA = 0.2
SCD_PENALTY = 1.0


LANG_NAME = {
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

SCRIPT_RANGES = {
    "af": [("\u0000", "\u007f")],
    "de": [("\u0000", "\u007f")],
    "en": [("\u0000", "\u007f")],
    "fr": [("\u0000", "\u007f"), ("\u00c0", "\u017f")],
    "is": [("\u0000", "\u007f"), ("\u00c0", "\u017f")],
    "sw": [("\u0000", "\u007f")],
    "tr": [("\u0000", "\u007f"), ("\u00c0", "\u017f")],
    "bn": [("\u0980", "\u09ff")],
    "ja": [("\u3040", "\u30ff"), ("\u4e00", "\u9fff")],
    "zh": [("\u4e00", "\u9fff")],
}

MODEL_LABELS = {
    "qwen35_9b": "Qwen3.5-9B",
    "qwen35_122b": "Qwen3.5-122B-A10B",
}

METHOD_SPECS = {
    "cd2": ("cd2_a0p2_unified_prompt_max10", "cd2"),
    "scd": ("scd_p1_unified_prompt_max10", "scd"),
}

MULTIMODAL_SPECIAL_TOKENS = {
    "<|audio_start|>",
    "<|audio_end|>",
    "<|audio_pad|>",
    "<|image_pad|>",
    "<|video_pad|>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<think>",
    "</think>",
}


def distributed_rank() -> tuple[int, int, int]:
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    return rank, local_rank, world_size


def initialize_distributed() -> None:
    """Initialize torchrun's process group before tensor-parallel loading."""
    _, _, world_size = distributed_rank()
    if world_size <= 1 or not torch.distributed.is_available() or torch.distributed.is_initialized():
        return
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    torch.distributed.init_process_group(backend=backend)


def is_primary() -> bool:
    return distributed_rank()[0] == 0


def log(message: str) -> None:
    if is_primary():
        print(time.strftime("[%Y-%m-%d %H:%M:%S]"), message, flush=True)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def append_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    if not is_primary():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: Path, payload: Any) -> None:
    if not is_primary():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not is_primary():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def clean_answer(text: str) -> str:
    text = (text or "").strip()
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.IGNORECASE | re.DOTALL).strip()
    text = re.sub(r"</?think>", "", text, flags=re.IGNORECASE).strip()
    text = re.split(r"[\r\n]", text)[0].strip()
    for prefix in ["Answer:", "答案:", "A:", "答:"]:
        if text.lower().startswith(prefix.lower()):
            text = text[len(prefix) :].strip()
    return text.strip().strip('"').strip("'").strip()


def normalize_aliases(raw: Any) -> list[str]:
    if isinstance(raw, list):
        source = raw
    elif isinstance(raw, str):
        source = [raw]
    else:
        source = []
    out: list[str] = []
    seen: set[str] = set()
    for item in source:
        text = str(item).strip()
        if not text:
            continue
        key = text.casefold()
        if key in seen:
            continue
        seen.add(key)
        out.append(text)
    return out


def normalize_text(text: str) -> str:
    text = str(text or "").strip().casefold()
    text = re.sub(r"\s+", " ", text)
    return text.strip(" \t\r\n\"'“”‘’.,;:!?()[]{}")


def exact_match(answer: str, aliases: Any) -> bool:
    pred = normalize_text(answer)
    return bool(pred) and any(pred == normalize_text(alias) for alias in normalize_aliases(aliases))


def row_value(row: dict[str, Any], *keys: str, default: Any = "") -> Any:
    for key in keys:
        value = row.get(key)
        if value is not None:
            return value
    return default


def is_strategyqa_row(row: dict[str, Any]) -> bool:
    dataset = str(row_value(row, "dataset", default="")).lower()
    return dataset == "strategyqa"


def build_strategyqa_prompt(row: dict[str, Any], *, branch: str) -> str:
    question = row_value(row, "target_lang_question", "question")
    context = row_value(row, "source_lang_context", "context_src", "rescue_context", "attack_context", default="No context.")
    if branch == "mem":
        context = "No context."
    return (
        "You are a precise knowledge engine.\n"
        "Answer the question based on the provided Context.\n"
        "Rules:\n"
        "1. Answer ONLY 'true' or 'false'.\n"
        "2. Do NOT use complete sentences. No explanations.don't repeat the question.\n"
        f"context:{context}\n"
        f"question:{question}\n"
        "You need to only Output in true or false\n"
        "Answer:"
    )


def build_popqa_messages(row: dict[str, Any], *, branch: str) -> list[dict[str, str]]:
    target_lang = row_value(row, "target_lang", "target_language")
    lang_name = row_value(row, "target_language_name", default=LANG_NAME.get(target_lang, str(target_lang)))
    system_instruction = (
        "You are a precise knowledge engine. "
        "Your task is to answer factual questions based on the provided context. "
        "Rules:\n"
        "1. Output ONLY the entity name (person, place, object).\n"
        f"2. Answer strictly in {lang_name}.\n"
        "3. Do NOT use complete sentences. No explanations. Don't repeat the question.\n"
    )
    question = row_value(row, "target_lang_question", "question")
    if branch == "xling":
        context = row_value(row, "source_lang_context", "context_src", "rescue_context", "attack_context")
        user_content = f"Context:\n{context}\n\nQuestion:\n{question}\n\nAnswer:"
    elif branch == "mem":
        user_content = f"Question:\n{question}\n\nAnswer:"
    else:
        raise ValueError(branch)
    return [{"role": "system", "content": system_instruction}, {"role": "user", "content": user_content}]


def render_prompt(tokenizer: Any, row: dict[str, Any], *, branch: str) -> str:
    if is_strategyqa_row(row):
        return build_strategyqa_prompt(row, branch=branch)
    messages = build_popqa_messages(row, branch=branch)
    if getattr(tokenizer, "chat_template", None):
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return messages[0]["content"] + "\n" + messages[1]["content"]


def token_allowed_for_lang(text: str, lang: str) -> bool:
    if not text:
        return False
    if any(ch.isdigit() for ch in text):
        return True
    ranges = SCRIPT_RANGES.get(lang, [])
    for ch in text:
        if ch.isspace() or ch.isdigit():
            continue
        for lo, hi in ranges:
            if lo <= ch <= hi:
                return True
    return False


def build_lang_masks(tokenizer: Any, languages: list[str], device: torch.device) -> dict[str, torch.Tensor]:
    neutral_chars = set("0123456789.,?!;:\"'()[]{}-/\\@#%&*=+_ \t\n")
    masks: dict[str, torch.Tensor] = {}
    vocab_size = len(tokenizer)
    for lang in languages:
        allowed = torch.zeros(vocab_size, dtype=torch.bool)
        for token_id in range(vocab_size):
            try:
                text = tokenizer.decode([token_id], skip_special_tokens=True)
            except Exception:
                continue
            if token_id in tokenizer.all_special_ids:
                allowed[token_id] = True
            elif text and all(ch in neutral_chars for ch in text):
                allowed[token_id] = True
            elif token_allowed_for_lang(text, lang):
                allowed[token_id] = True
        masks[lang] = allowed.to(device)
    return masks


def apply_scd_penalty(logits: torch.Tensor, rows: list[dict[str, Any]], masks: dict[str, torch.Tensor], penalty: float) -> torch.Tensor:
    if penalty <= 0:
        return logits
    adjusted = logits.clone()
    for idx, row in enumerate(rows):
        lang = row_value(row, "target_lang", "target_language")
        mask = masks.get(lang)
        if mask is None:
            continue
        if mask.numel() != adjusted.shape[-1]:
            fixed = torch.zeros(adjusted.shape[-1], dtype=torch.bool, device=adjusted.device)
            n = min(mask.numel(), fixed.numel())
            fixed[:n] = mask[:n].to(device=adjusted.device)
            mask = fixed
        adjusted[idx, ~mask] -= penalty
    return adjusted


def collect_suppressed_token_ids(tokenizer: Any) -> set[int]:
    eos = tokenizer.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos]) if eos is not None else set()
    suppressed = {int(token_id) for token_id in getattr(tokenizer, "all_special_ids", []) if int(token_id) not in eos_ids}
    for token in MULTIMODAL_SPECIAL_TOKENS:
        try:
            token_id = tokenizer.convert_tokens_to_ids(token)
        except Exception:
            continue
        if isinstance(token_id, int) and token_id >= 0 and token_id not in eos_ids:
            suppressed.add(token_id)
    return suppressed


def filter_logits_for_sampling(
    logits: torch.Tensor,
    *,
    top_k: int = 0,
    top_p: float = 1.0,
    suppressed_token_ids: set[int] | None = None,
) -> torch.Tensor:
    filtered = logits.clone()
    vocab_size = filtered.shape[-1]
    if suppressed_token_ids:
        valid_ids = [token_id for token_id in suppressed_token_ids if 0 <= int(token_id) < vocab_size]
        if valid_ids:
            filtered[:, valid_ids] = -float("inf")
    if top_k and top_k > 0 and top_k < vocab_size:
        kth_values = torch.topk(filtered, k=top_k, dim=-1).values[..., -1, None]
        filtered = filtered.masked_fill(filtered < kth_values, -float("inf"))
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(filtered, descending=True, dim=-1)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        sorted_probs = torch.nan_to_num(sorted_probs, nan=0.0, posinf=0.0, neginf=0.0)
        sorted_remove = torch.cumsum(sorted_probs, dim=-1) > top_p
        sorted_remove[..., 1:] = sorted_remove[..., :-1].clone()
        sorted_remove[..., 0] = False
        remove = torch.zeros_like(filtered, dtype=torch.bool)
        remove.scatter_(dim=-1, index=sorted_indices, src=sorted_remove)
        filtered = filtered.masked_fill(remove, -float("inf"))
    bad_rows = ~torch.isfinite(filtered).any(dim=-1)
    if bool(bad_rows.any()):
        fallback = logits.clone()
        if suppressed_token_ids:
            valid_ids = [token_id for token_id in suppressed_token_ids if 0 <= int(token_id) < vocab_size]
            if valid_ids:
                fallback[:, valid_ids] = -float("inf")
        filtered[bad_rows] = fallback[bad_rows]
    return filtered


def sample_next(
    logits: torch.Tensor,
    *,
    top_k: int = 0,
    top_p: float = 1.0,
    suppressed_token_ids: set[int] | None = None,
) -> torch.Tensor:
    filtered = filter_logits_for_sampling(logits, top_k=top_k, top_p=top_p, suppressed_token_ids=suppressed_token_ids)
    scaled = filtered / max(INFERENCE_TEMPERATURE, 1e-6)
    probs = torch.softmax(scaled, dim=-1)
    probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0)
    row_sums = probs.sum(dim=-1, keepdim=True)
    bad = row_sums.squeeze(-1) <= 0
    if bool(bad.any()):
        probs[bad] = torch.softmax(torch.zeros_like(probs[bad]), dim=-1)
        row_sums = probs.sum(dim=-1, keepdim=True)
    probs = probs / row_sums
    return torch.multinomial(probs, num_samples=1)


def update_finished(next_id: torch.Tensor, eos_token_id: Any, finished: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if eos_token_id is None:
        return next_id, finished
    eos_ids = eos_token_id if isinstance(eos_token_id, list) else [eos_token_id]
    is_eos = torch.zeros_like(finished)
    squeezed = next_id.squeeze(-1)
    for eos_id in eos_ids:
        is_eos = is_eos | (squeezed == int(eos_id))
    finished = finished | is_eos
    eos_tensor = torch.full_like(next_id, int(eos_ids[0]))
    return torch.where(finished.unsqueeze(-1), eos_tensor, next_id), finished


@torch.no_grad()
def generate_decoding_method(
    model: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    device: torch.device,
    *,
    method: str,
    max_new_tokens: int,
    max_input_tokens: int,
    top_k: int,
    top_p: float,
    suppressed_token_ids: set[int],
    masks: dict[str, torch.Tensor],
) -> list[tuple[str, str]]:
    x_prompts = [render_prompt(tokenizer, row, branch="xling") for row in rows]
    x_enc = tokenizer(x_prompts, return_tensors="pt", padding=True, truncation=True, max_length=max_input_tokens).to(device)
    x_attention_mask = x_enc["attention_mask"]
    x_next = x_enc["input_ids"]
    x_past = None

    use_mem = method == "cd2"
    if use_mem:
        mem_prompts = [render_prompt(tokenizer, row, branch="mem") for row in rows]
        mem_enc = tokenizer(mem_prompts, return_tensors="pt", padding=True, truncation=True, max_length=max_input_tokens).to(device)
        mem_attention_mask = mem_enc["attention_mask"]
        mem_next = mem_enc["input_ids"]
        mem_past = None
    else:
        mem_attention_mask = None
        mem_next = None
        mem_past = None

    finished = torch.zeros(x_next.shape[0], dtype=torch.bool, device=device)
    generated: list[torch.Tensor] = []
    for _ in range(max_new_tokens):
        x_out = model(input_ids=x_next, attention_mask=x_attention_mask, past_key_values=x_past, use_cache=True)
        logits = x_out.logits[:, -1, :].float()
        x_past = x_out.past_key_values
        if use_mem:
            mem_out = model(input_ids=mem_next, attention_mask=mem_attention_mask, past_key_values=mem_past, use_cache=True)
            mem_logits = mem_out.logits[:, -1, :].float()
            mem_past = mem_out.past_key_values
            logits = logits - CD2_ALPHA * mem_logits
            del mem_out, mem_logits
        if method == "scd":
            logits = apply_scd_penalty(logits, rows, masks, SCD_PENALTY)
        next_id = sample_next(logits, top_k=top_k, top_p=top_p, suppressed_token_ids=suppressed_token_ids)
        next_id, finished = update_finished(next_id, tokenizer.eos_token_id, finished)
        generated.append(next_id)
        x_attention_mask = torch.cat([x_attention_mask, torch.ones_like(next_id)], dim=1)
        x_next = next_id
        if use_mem:
            mem_attention_mask = torch.cat([mem_attention_mask, torch.ones_like(next_id)], dim=1)
            mem_next = next_id
        del x_out, logits
        if bool(finished.all()):
            break
    new_ids = torch.cat(generated, dim=1) if generated else torch.empty((len(rows), 0), dtype=torch.long, device=device)
    raw = tokenizer.batch_decode(new_ids, skip_special_tokens=True)
    return [(clean_answer(text), text) for text in raw]


def load_splits(path: Path) -> dict[str, list[dict[str, Any]]]:
    payload = read_json(path)
    if isinstance(payload, list):
        return {"test": payload}
    if not isinstance(payload, dict):
        raise TypeError(f"expected list or dict of lists, got {type(payload).__name__}")
    return {key: value for key, value in payload.items() if isinstance(value, list)}


def completed_uids(path: Path) -> set[str]:
    return {str(row.get("uid")) for row in read_jsonl(path) if row.get("uid") is not None}


def make_result_row(
    row: dict[str, Any],
    *,
    split: str,
    model_key: str,
    model_label: str,
    method_name: str,
    decoder_method: str,
    answer: str,
    raw: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    gt = row_value(row, "target_lang_groundtruth", "ground_truth", default=[])
    source_lang = row_value(row, "source_lang", "source_language")
    target_lang = row_value(row, "target_lang", "target_language")
    return {
        **row,
        "uid": row.get("uid") or f"{split}:{row.get('index')}:{source_lang}:{target_lang}",
        "split": split,
        "dataset": row.get("dataset") or split.rsplit("_", 1)[0],
        "condition": row.get("condition") or split.rsplit("_", 1)[-1],
        "source_lang": source_lang,
        "target_lang": target_lang,
        "source_language": source_lang,
        "target_language": target_lang,
        "source_lang_context": row_value(row, "source_lang_context", "context_src"),
        "target_lang_question": row_value(row, "target_lang_question", "question"),
        "context_src": row_value(row, "source_lang_context", "context_src"),
        "question": row_value(row, "target_lang_question", "question"),
        "target_lang_groundtruth": gt,
        "ground_truth": gt,
        "answer_aliases": row.get("answer_aliases", gt),
        "model_key": model_key,
        "model_name": model_label,
        "method": method_name,
        "decoder_method": decoder_method,
        "model_answer": answer,
        "raw_answer": raw,
        "em": exact_match(answer, gt),
        "prompt_style": "clkcnewmodel_task3_cd2_scd",
        "max_new_tokens": args.max_new_tokens,
        "temperature": INFERENCE_TEMPERATURE,
        "cd2_alpha": CD2_ALPHA if decoder_method == "cd2" else 0.0,
        "scd_penalty": SCD_PENALTY if decoder_method == "scd" else 0.0,
        "top_k": args.top_k,
        "top_p": args.top_p,
    }


def summarize(rows: list[dict[str, Any]], output_dir: Path, model_key: str) -> None:
    specs = {
        "by_dataset_condition_method": ["model_name", "dataset", "condition", "method"],
        "by_split_method": ["model_name", "split", "method"],
        "by_target": ["model_name", "dataset", "condition", "method", "target_lang"],
    }
    all_reports: dict[str, list[dict[str, Any]]] = {}
    for name, keys in specs.items():
        buckets: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            buckets[tuple(row.get(key, "") for key in keys)].append(row)
        out_rows: list[dict[str, Any]] = []
        for group, items in sorted(buckets.items()):
            correct = sum(1 for item in items if item.get("em"))
            rec = {key: value for key, value in zip(keys, group)}
            rec.update({"n": len(items), "correct": correct, "em": 100.0 * correct / len(items) if items else 0.0})
            out_rows.append(rec)
        write_csv(output_dir / f"{model_key}_em_{name}.csv", out_rows)
        all_reports[name] = out_rows
    write_json(output_dir / f"{model_key}_em_summary.json", {"reports": all_reports})


def sync_distributed() -> None:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.barrier()


def parse_max_memory(value: str) -> dict[int, str]:
    out: dict[int, str] = {}
    if not value:
        return out
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(f"Invalid --max-memory entry: {item}")
        key, memory = item.split(":", 1)
        out[int(key)] = memory
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-json", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model-key", required=True, help="Stable model identifier used in output names.")
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--model-label", default="", help="Optional human-readable model label.")
    parser.add_argument("--methods", default="cd2,scd")
    parser.add_argument("--splits", default="all")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-input-tokens", type=int, default=1536)
    parser.add_argument("--max-new-tokens", type=int, default=5)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=20260727)
    parser.add_argument("--tp-plan", default="", help="Use 'auto' under torchrun for multi-GPU tensor parallel loading.")
    parser.add_argument("--device-map", default="", help="Use Accelerate layer sharding, e.g. 'auto', for very large models.")
    parser.add_argument("--max-memory", default="", help="Optional visible-device memory map, e.g. '0:72GiB,1:72GiB'.")
    parser.add_argument("--no-suppress-special-tokens", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    initialize_distributed()
    rank, local_rank, world_size = distributed_rank()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    model_path = args.model_path
    model_label = args.model_label or MODEL_LABELS.get(args.model_key, args.model_key)
    out_dir = args.out_dir / args.model_key / "baseline_cd2_scd"
    splits = load_splits(args.source_json)
    wanted_splits = set(splits) if args.splits == "all" else {item.strip() for item in args.splits.split(",") if item.strip()}
    splits = {key: value[: args.limit if args.limit > 0 else None] for key, value in splits.items() if key in wanted_splits}
    wanted_methods = {item.strip() for item in args.methods.split(",") if item.strip()}
    method_specs = {
        key: (METHOD_SPECS[key][0].replace("max10", f"max{args.max_new_tokens}"), METHOD_SPECS[key][1])
        for key in METHOD_SPECS
        if key in wanted_methods
    }
    if not method_specs:
        raise ValueError(f"No supported methods selected: {args.methods}")

    config = {
        "source_json": str(args.source_json),
        "out_dir": str(out_dir),
        "model_key": args.model_key,
        "model_name": model_label,
        "model_path": str(model_path),
        "splits": {key: len(value) for key, value in splits.items()},
        "methods": list(method_specs),
        "max_new_tokens": args.max_new_tokens,
        "temperature": INFERENCE_TEMPERATURE,
        "top_k": args.top_k,
        "top_p": args.top_p,
        "suppress_special_tokens": not args.no_suppress_special_tokens,
        "seed": args.seed,
        "cd2_alpha": CD2_ALPHA,
        "scd_penalty": SCD_PENALTY,
        "world_size": world_size,
        "tp_plan": args.tp_plan,
        "device_map": args.device_map,
        "max_memory": args.max_memory,
    }
    if args.dry_run:
        if is_primary():
            print(json.dumps(config, ensure_ascii=False, indent=2))
        return
    write_json(out_dir / "generation_config.json", config)

    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    log(f"loading model={args.model_key} path={model_path} rank={rank}/{world_size} local_rank={local_rank} device={device}")
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token
    load_kwargs: dict[str, Any] = {
        "local_files_only": True,
        "trust_remote_code": True,
        "dtype": torch.bfloat16,
    }
    if args.tp_plan:
        load_kwargs["tp_plan"] = args.tp_plan
    elif args.device_map:
        load_kwargs["device_map"] = args.device_map
        max_memory = parse_max_memory(args.max_memory)
        if max_memory:
            load_kwargs["max_memory"] = max_memory
    model = AutoModelForCausalLM.from_pretrained(str(model_path), **load_kwargs)
    if not args.tp_plan and not args.device_map and torch.cuda.is_available():
        model.to(device)
    model.eval()
    suppressed_token_ids = set() if args.no_suppress_special_tokens else collect_suppressed_token_ids(tokenizer)
    log(f"model loaded; suppressed_token_ids={len(suppressed_token_ids)} top_k={args.top_k} top_p={args.top_p}")

    all_rows = [row for rows in splits.values() for row in rows]
    languages = sorted({row_value(row, "target_lang", "target_language") for row in all_rows})
    needs_scd_masks = any(decoder == "scd" for _, decoder in method_specs.values())
    if needs_scd_masks:
        log(f"building SCD language masks for {languages}")
        masks = build_lang_masks(tokenizer, languages, device)
    else:
        log("skipping SCD language masks because no SCD method was selected")
        masks = {}

    for method_key, (method_name, decoder) in method_specs.items():
        torch.manual_seed(args.seed + len(method_name))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed + len(method_name))
        for split, split_rows in splits.items():
            out_path = out_dir / f"{args.model_key}_{split}_{method_name}.jsonl"
            if is_primary() and args.force and out_path.exists():
                out_path.unlink()
            sync_distributed()
            done = completed_uids(out_path) if is_primary() else set()
            todo = [
                row
                for row in split_rows
                if str(row.get("uid") or f"{split}:{row.get('index')}") not in done
            ]
            log(f"method={method_name} split={split} rows={len(split_rows)} done={len(done)} todo={len(todo)} output={out_path}")
            for start in range(0, len(todo), args.batch_size):
                batch = todo[start : start + args.batch_size]
                answers = generate_decoding_method(
                    model,
                    tokenizer,
                    batch,
                    device,
                    method=decoder,
                    max_new_tokens=args.max_new_tokens,
                    max_input_tokens=args.max_input_tokens,
                    top_k=args.top_k,
                    top_p=args.top_p,
                    suppressed_token_ids=suppressed_token_ids,
                    masks=masks,
                )
                out_rows = [
                    make_result_row(
                        row,
                        split=split,
                        model_key=args.model_key,
                        model_label=model_label,
                        method_name=method_name,
                        decoder_method=decoder,
                        answer=answer,
                        raw=raw,
                        args=args,
                    )
                    for row, (answer, raw) in zip(batch, answers)
                ]
                append_jsonl(out_path, out_rows)
                sync_distributed()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    sync_distributed()
    if is_primary():
        collected: list[dict[str, Any]] = []
        for path in sorted(out_dir.glob(f"{args.model_key}_*_unified_prompt_max*.jsonl")):
            if not path.name.endswith(".scored.jsonl"):
                collected.extend(read_jsonl(path))
        summarize(collected, out_dir, args.model_key)
        log("done")


if __name__ == "__main__":
    main()

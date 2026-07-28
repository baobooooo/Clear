from __future__ import annotations

import sys
from pathlib import Path
_here = Path(__file__).resolve()
for _parent in _here.parents:
    if (_parent / "configs").exists():
        sys.path.insert(0, str(_parent))
        break

import os
from dataclasses import dataclass
from typing import Any
import requests


INFERENCE_TEMPERATURE = 0.01

@dataclass
class ChatBackend:
    name: str
    base_url: str | None
    token_env: str | None
    model_name: str

    @property
    def token(self) -> str | None:
        return os.environ.get(self.token_env or "")

def build_messages(system_prompt: str, user_prompt: str) -> list[dict[str, str]]:
    return [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]

def call_openai_compatible(backend: ChatBackend, messages: list[dict[str, str]]) -> str:
    if not backend.base_url:
        raise ValueError("This backend does not expose an OpenAI-compatible base URL.")
    token = backend.token
    if not token:
        raise RuntimeError(f"Missing credential environment variable: {backend.token_env}")
    endpoint = backend.base_url.rstrip("/") + "/chat/completions"
    response = requests.post(
        endpoint,
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        json={"model": backend.model_name, "messages": messages, "temperature": INFERENCE_TEMPERATURE},
        timeout=120,
    )
    response.raise_for_status()
    payload: dict[str, Any] = response.json()
    return payload["choices"][0]["message"]["content"]

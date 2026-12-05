"""Minimal Ollama HTTP client (localhost only)."""
from __future__ import annotations

import os

import requests

HOST = os.environ.get("OLLAMA_HOST_URL", "http://localhost:11434")


def embed(texts: list[str], model: str = "nomic-embed-text") -> list[list[float]]:
    r = requests.post(f"{HOST}/api/embed", json={"model": model, "input": texts}, timeout=300)
    r.raise_for_status()
    return r.json()["embeddings"]


def chat(messages: list[dict], model: str = "qwen3:4b", think: bool = False) -> str:
    payload = {"model": model, "messages": messages, "stream": False, "think": think,
               "options": {"temperature": 0, "seed": 0}}
    r = requests.post(f"{HOST}/api/chat", json=payload, timeout=600)
    r.raise_for_status()
    return r.json()["message"]["content"]

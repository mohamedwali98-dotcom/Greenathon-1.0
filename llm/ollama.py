"""Minimal Ollama HTTP client (localhost only)."""
from __future__ import annotations

import os

import requests

HOST = os.environ.get("OLLAMA_HOST_URL", "http://localhost:11434")


def embed(texts: list[str], model: str = "nomic-embed-text") -> list[list[float]]:
    r = requests.post(f"{HOST}/api/embed", json={"model": model, "input": texts}, timeout=300)
    r.raise_for_status()
    return r.json()["embeddings"]


def chat(messages: list[dict], model: str = "qwen3:4b") -> str:
    """Return the answer only. qwen3:4b always reasons; with think=True Ollama puts the reasoning in
    message.thinking (dropped here). With think=False it leaks into content instead."""
    payload = {"model": model, "messages": messages, "stream": False, "think": True,
               "options": {"temperature": 0, "seed": 0}}
    r = requests.post(f"{HOST}/api/chat", json=payload, timeout=600)
    r.raise_for_status()
    return r.json()["message"]["content"]

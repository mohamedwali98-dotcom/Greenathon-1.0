"""Ollama stand-ins so unit tests never touch the network."""
import hashlib
import re


def fake_embed(texts, model=None):
    """Bag-of-words hashed into 1024 dims: texts sharing words are close."""
    out = []
    for t in texts:
        v = [0.0] * 1024
        for w in re.findall(r"[a-z]+", t.lower()):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 1024] += 1.0
        out.append(v)
    return out

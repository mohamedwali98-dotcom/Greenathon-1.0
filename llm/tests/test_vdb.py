from pathlib import Path

from llm import ollama
from llm.ingest import load_detections
from llm.priority import compute, load_config
from llm.tests.fakes import fake_embed
from llm.vdb import build, kb_chunks, zone_doc

LLM = Path(__file__).parents[1]


def _stats():
    det = load_detections(LLM / "tests" / "data" / "detections.csv").detections
    return compute(det, load_config(LLM / "config.yaml"))


def test_kb_chunks_have_headings_and_skip_sources():
    chunks = kb_chunks(LLM / "kb")
    titles = [c[0] for c in chunks]
    assert "classes.md#Glass" in titles and "sdg.md#SDG 14: Life below water" in titles
    assert not any(t.endswith("#Sources") for t in titles)
    glass = dict((c[0], c[1]) for c in chunks)["classes.md#Glass"]
    assert glass.startswith("Glass\n") and "shards" in glass


def test_zone_doc_mentions_zone_and_classes():
    s = _stats()
    doc = zone_doc(s.zones[0], s)
    assert "Z1" in doc and "Plastic" in doc


def test_build_and_query(tmp_path):
    store = build(_stats(), LLM / "kb", tmp_path / "vdb", embed=fake_embed)
    hits = store.query("broken glass shards cut feet", k=2)
    assert hits[0].startswith("Glass")
    zones = store.query("zone Z2 Glass Cardboard", k=1, collection="zones")
    assert "Z2" in zones[0]


def test_rebuild_does_not_duplicate(tmp_path):
    s = _stats()
    build(s, LLM / "kb", tmp_path / "vdb", embed=fake_embed)
    store = build(s, LLM / "kb", tmp_path / "vdb", embed=fake_embed)
    assert store.count("knowledge") == len(kb_chunks(LLM / "kb"))
    assert store.count("zones") == len(s.zones)


class _Resp:
    def __init__(self, data):
        self.data = data

    def raise_for_status(self):
        pass

    def json(self):
        return self.data


def test_ollama_client_payloads(monkeypatch):
    calls = []

    def post(url, json, timeout):
        calls.append((url, json))
        if url.endswith("/api/embed"):
            return _Resp({"embeddings": [[1.0, 2.0]]})
        return _Resp({"message": {"content": "hi", "thinking": "secret reasoning"}})

    monkeypatch.setattr(ollama.requests, "post", post)
    assert ollama.embed(["a"], model="nomic-embed-text") == [[1.0, 2.0]]
    assert ollama.chat([{"role": "user", "content": "x"}], model="qwen3:4b") == "hi"
    assert calls[0][0] == "http://localhost:11434/api/embed"
    # think=True makes Ollama put qwen3's reasoning in a separate field, which we drop
    assert calls[1][1]["think"] is True and calls[1][1]["stream"] is False

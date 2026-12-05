"""Local persistent vector store (Chroma) for the knowledge base and zone summaries."""
from __future__ import annotations

import re
from pathlib import Path

import chromadb

from llm import ollama


def kb_chunks(kb_dir) -> list[tuple[str, str, str]]:
    """Split each kb/*.md on '## ' headings -> (id, text, source file). 'Sources' sections are not embedded."""
    out = []
    for f in sorted(Path(kb_dir).glob("*.md")):
        for part in re.split(r"^## ", f.read_text(encoding="utf-8"), flags=re.M)[1:]:
            title, _, body = part.partition("\n")
            title = title.strip()
            if title != "Sources":
                out.append((f"{f.name}#{title}", f"{title}\n{body.strip()}", f.name))
    return out


def zone_doc(z, stats) -> str:
    classes = ", ".join(f"{c} {s.count} items, {s.area_m2:.3f} m2" for c, s in z.by_class.items()) or "no litter"
    dist = "unknown" if z.dist_to_water_m is None else f"{z.dist_to_water_m:g} m"
    change = "no previous flight" if z.change is None else f"{z.change:+d} items vs flight {stats.previous_flight}"
    return (f"Zone {z.zone}, flight {stats.current_flight}: {z.count} items ({classes}); "
            f"distance to water {dist}; {change}; priority rank {z.rank}.")


class Store:
    def __init__(self, client, embed, embed_model):
        self.client, self.embed, self.embed_model = client, embed, embed_model

    def count(self, collection: str) -> int:
        return self.client.get_collection(collection).count()

    def query(self, text: str, k: int = 4, collection: str = "knowledge") -> list[str]:
        col = self.client.get_collection(collection)
        res = col.query(query_embeddings=self.embed([text], model=self.embed_model),
                        n_results=min(k, col.count()))
        return res["documents"][0]


def build(stats, kb_dir, path, embed=ollama.embed, embed_model: str = "nomic-embed-text") -> Store:
    client = chromadb.PersistentClient(path=str(path))
    for name in ("knowledge", "zones"):  # rebuilt every run: no stale zones or chunks from older data
        if name in [c.name for c in client.list_collections()]:
            client.delete_collection(name)
    space = {"hnsw:space": "cosine"}
    chunks = kb_chunks(kb_dir)
    kb = client.create_collection("knowledge", metadata=space, embedding_function=None)
    kb.add(ids=[c[0] for c in chunks], documents=[c[1] for c in chunks],
           metadatas=[{"source": c[2]} for c in chunks],
           embeddings=embed([c[1] for c in chunks], model=embed_model))
    docs = [zone_doc(z, stats) for z in stats.zones]
    zones = client.create_collection("zones", metadata=space, embedding_function=None)
    zones.add(ids=[z.zone for z in stats.zones], documents=docs,
              metadatas=[{"flight": stats.current_flight, "rank": z.rank} for z in stats.zones],
              embeddings=embed(docs, model=embed_model))
    return Store(client, embed, embed_model)

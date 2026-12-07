"""Embeddings, the Chroma vector store and re-ranking."""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass

import chromadb
import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from .chunkers import Chunk

TOKEN = re.compile(r"[a-z0-9]+(?:[.,$%][0-9]+)*")
STOP = set("a an the of to and or in on for is are be by with at as it its this that from any your you we our "
           "if not no do does can how what when which who will my i me".split())


def tokenize(text: str, drop_stop: bool = False) -> list[str]:
    toks = TOKEN.findall(text.lower())
    return [t for t in toks if t not in STOP] if drop_stop else toks


class LSAEmbedder:
    """TF-IDF + truncated SVD. Offline, deterministic, no model download."""

    name = "lsa"

    def __init__(self, dims: int = 128, seed: int = 0):
        self.dims, self.seed = dims, seed
        self.vec = TfidfVectorizer(tokenizer=tokenize, token_pattern=None, ngram_range=(1, 2),
                                   sublinear_tf=True, stop_words=sorted(STOP))
        self.svd = None

    def fit(self, texts: list[str]) -> "LSAEmbedder":
        x = self.vec.fit_transform(texts)
        k = max(2, min(self.dims, x.shape[0] - 1, x.shape[1] - 1))
        self.svd = TruncatedSVD(n_components=k, random_state=self.seed).fit(x)
        return self

    def __call__(self, texts: list[str]) -> np.ndarray:
        z = self.svd.transform(self.vec.transform(texts)).astype("float32")
        return z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-9)


class SentenceTransformerEmbedder:
    """Optional: ``pip install sentence-transformers`` and pass ``--embedder st``."""

    name = "st"

    def __init__(self, model: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model)

    def fit(self, texts):
        return self

    def __call__(self, texts):
        return np.asarray(self.model.encode(texts, normalize_embeddings=True), dtype="float32")


class MiniLMEmbedder:
    """all-MiniLM-L6-v2 via Chroma's bundled ONNX runtime (downloads ~80 MB on first use)."""

    name = "minilm"

    def __init__(self):
        from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
        self.ef = DefaultEmbeddingFunction()

    def fit(self, texts):
        return self

    def __call__(self, texts):
        z = np.asarray(self.ef(texts), dtype="float32")
        return z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-9)


def make_embedder(name: str):
    return {"lsa": LSAEmbedder, "minilm": MiniLMEmbedder, "st": SentenceTransformerEmbedder}[name]()


@dataclass
class Retrieved:
    chunk: Chunk
    score: float


class ChromaIndex:
    """In-memory ChromaDB collection holding pre-computed embeddings."""

    def __init__(self, chunks: list[Chunk], embedder, contextual: bool = True):
        self.chunks = {c.id: c for c in chunks}
        self.embedder, self.contextual = embedder, contextual
        texts = [c.embed_text(contextual) for c in chunks]
        embedder.fit(texts)
        client = chromadb.EphemeralClient()
        self.col = client.create_collection(f"claimlens-{uuid.uuid4().hex[:8]}", embedding_function=None,
                                            metadata={"hnsw:space": "cosine"})
        self.col.add(ids=[c.id for c in chunks], embeddings=embedder(texts).tolist(),
                     documents=[c.text for c in chunks], metadatas=[{"doc": c.doc} for c in chunks])

    def search(self, query: str, k: int) -> list[Retrieved]:
        k = min(k, len(self.chunks))
        res = self.col.query(query_embeddings=self.embedder([query]).tolist(), n_results=k)
        return [Retrieved(self.chunks[i], 1 - d) for i, d in zip(res["ids"][0], res["distances"][0])]


class HybridIndex:
    """Dense (Chroma) + BM25 over all chunks, fused with Reciprocal Rank Fusion."""

    def __init__(self, dense: ChromaIndex, rrf_k: int = 60):
        self.dense, self.rrf_k = dense, rrf_k
        self.ids = list(dense.chunks)
        self.bm25 = BM25Okapi([tokenize(dense.chunks[i].embed_text(dense.contextual), drop_stop=True) for i in self.ids])

    def search(self, query: str, k: int) -> list[Retrieved]:
        n = len(self.ids)
        d = [r.chunk.id for r in self.dense.search(query, n)]
        b = [self.ids[i] for i in np.argsort(-self.bm25.get_scores(tokenize(query, drop_stop=True)), kind="stable")]
        score: dict[str, float] = {}
        for ranking in (d, b):
            for r, cid in enumerate(ranking):
                score[cid] = score.get(cid, 0.0) + 1 / (self.rrf_k + r + 1)
        top = sorted(score, key=lambda c: -score[c])[:k]
        return [Retrieved(self.dense.chunks[c], score[c]) for c in top]


class LexicalReranker:
    """Re-scores a candidate list by fusing its dense rank with a BM25 rank
    computed over the candidates only (Reciprocal Rank Fusion). Cheap, offline,
    and good at promoting the chunk that contains the exact numbers or terms."""

    name = "lexical"

    def __init__(self, rrf_k: int = 20):
        self.rrf_k = rrf_k

    def rerank(self, query: str, candidates: list[Retrieved], k: int) -> list[Retrieved]:
        if not candidates:
            return []
        bm = BM25Okapi([tokenize(c.chunk.embed_text(True), drop_stop=True) for c in candidates])
        lex = np.asarray(bm.get_scores(tokenize(query, drop_stop=True)))
        lex_rank = {int(i): r for r, i in enumerate(np.argsort(-lex, kind="stable"))}
        fused = [Retrieved(c.chunk, 1 / (self.rrf_k + r + 1) + 1 / (self.rrf_k + lex_rank[r] + 1))
                 for r, c in enumerate(candidates)]
        return sorted(fused, key=lambda x: -x.score)[:k]


class ClaudeReranker:
    """Optional listwise re-ranking with Claude (needs ANTHROPIC_API_KEY)."""

    name = "claude"

    def __init__(self, client=None, model: str | None = None):
        import os
        if client is None:
            import anthropic
            client = anthropic.Anthropic()
        self.client = client
        self.model = model or os.getenv("CLAIMLENS_MODEL", "claude-haiku-5-5")

    def rerank(self, query, candidates, k):
        listing = "\n\n".join(f"[{i}] {c.chunk.text[:700]}" for i, c in enumerate(candidates))
        resp = self.client.messages.create(
            model=self.model, max_tokens=300,
            tools=[{"name": "rank", "description": "Return passage indexes, most relevant first.",
                    "input_schema": {"type": "object", "properties": {"order": {"type": "array", "items": {"type": "integer"}}},
                                     "required": ["order"]}}],
            tool_choice={"type": "tool", "name": "rank"},
            messages=[{"role": "user", "content": f"Question: {query}\n\nPassages:\n{listing}\n\n"
                                                  "Rank the passages by how directly they answer the question."}],
        )
        order = next(b.input["order"] for b in resp.content if getattr(b, "type", "") == "tool_use")
        seen, out = set(), []
        for i in order + list(range(len(candidates))):
            if 0 <= i < len(candidates) and i not in seen:
                seen.add(i)
                out.append(candidates[i])
        return out[:k]

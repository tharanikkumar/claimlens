"""A configurable RAG pipeline: chunk -> embed -> Chroma -> (re-rank) -> answer."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

from .chunkers import Chunk, fixed_chunks, recursive_chunks, semantic_chunks, sentence_spans
from .retrieval import ChromaIndex, ClaudeReranker, HybridIndex, LexicalReranker, LSAEmbedder, Retrieved, make_embedder, tokenize

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "data" / "corpus"


@dataclass(frozen=True)
class PipelineConfig:
    chunker: Literal["fixed", "recursive", "semantic"] = "semantic"
    contextual: bool = True
    retrieval: Literal["dense", "hybrid"] = "dense"
    rerank: Literal["none", "lexical", "claude"] = "lexical"
    k: int = 4
    fetch_k: int = 20
    embedder: str = "lsa"
    chunk_size: int = 600

    @property
    def name(self) -> str:
        parts = [self.chunker, "ctx" if self.contextual else "plain", self.retrieval, f"rerank-{self.rerank}",
                 f"k{self.k}", self.embedder]
        return "/".join(parts)

    @classmethod
    def load(cls, path: str | Path) -> "PipelineConfig":
        return cls(**json.loads(Path(path).read_text()))

    def to_dict(self) -> dict:
        return asdict(self)


def load_corpus(directory: Path = CORPUS) -> dict[str, str]:
    return {p.name: p.read_text(encoding="utf-8") for p in sorted(directory.glob("*.md"))}


def chunk_corpus(corpus: dict[str, str], cfg: PipelineConfig) -> list[Chunk]:
    chunks: list[Chunk] = []
    if cfg.chunker == "semantic":
        sents = [text[s:e] for text in corpus.values() for s, e, h in sentence_spans(text) if not h]
        sentence_embedder = LSAEmbedder(dims=96).fit(sents)
    for doc, text in corpus.items():
        if cfg.chunker == "fixed":
            chunks += fixed_chunks(doc, text, size=cfg.chunk_size)
        elif cfg.chunker == "recursive":
            chunks += recursive_chunks(doc, text, size=cfg.chunk_size)
        else:
            chunks += semantic_chunks(doc, text, sentence_embedder, max_size=int(cfg.chunk_size * 1.5))
    return chunks


class ExtractiveGenerator:
    """Offline answerer: returns the retrieved sentence that best matches the question.

    Words are weighted by inverse document frequency over the corpus, so a rare
    term like "mould" outweighs a common one like "damage"; fragments left by
    chunk boundaries are skipped.
    """

    name = "extractive"

    def __init__(self, corpus: dict[str, str] | None = None):
        import math
        texts = list((corpus or load_corpus()).values())
        sents = [set(tokenize(t[s:e], drop_stop=True)) for t in texts for s, e, h in sentence_spans(t) if not h]
        df: dict[str, int] = {}
        for toks in sents:
            for w in toks:
                df[w] = df.get(w, 0) + 1
        n = len(sents)
        self.idf = {w: math.log((n + 1) / (c + 1)) + 1 for w, c in df.items()}
        self.default_idf = math.log(n + 1) + 1

    def answer(self, question: str, contexts: list[str]) -> str:
        q = set(tokenize(question, drop_stop=True))
        best, best_score = "", -1.0
        for rank, ctx in enumerate(contexts):
            for s, e, h in sentence_spans(ctx):
                sent = ctx[s:e].strip()
                toks = tokenize(sent, drop_stop=True)
                if h or len(toks) < 5 or not sent[0].isupper() and not sent.startswith(("-", "*", "$")):
                    continue
                hit = sum(self.idf.get(w, self.default_idf) for w in q & set(toks))
                score = hit / (len(toks) ** 0.3) - 0.1 * rank
                if score > best_score:
                    best, best_score = sent, score
        return best.lstrip("-* ").replace("**", "")


class ClaudeGenerator:
    name = "claude"

    def __init__(self, client=None, model: str | None = None):
        if client is None:
            import anthropic
            client = anthropic.Anthropic()
        self.client = client
        self.model = model or os.getenv("CLAIMLENS_MODEL", "claude-haiku-5-5")

    def answer(self, question: str, contexts: list[str]) -> str:
        ctx = "\n\n".join(f"<context>{c}</context>" for c in contexts)
        resp = self.client.messages.create(
            model=self.model, max_tokens=300,
            system="Answer insurance questions using only the provided context. Be brief and specific "
                   "(numbers, limits, time periods). If the context does not contain the answer, say so.",
            messages=[{"role": "user", "content": f"{ctx}\n\nQuestion: {question}"}],
        )
        return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text").strip()


class RAGPipeline:
    def __init__(self, cfg: PipelineConfig, corpus: dict[str, str] | None = None, generator=None,
                 reranker=None):
        self.cfg = cfg
        self.corpus = corpus or load_corpus()
        self.chunks = chunk_corpus(self.corpus, cfg)
        dense = ChromaIndex(self.chunks, make_embedder(cfg.embedder), contextual=cfg.contextual)
        self.index = HybridIndex(dense) if cfg.retrieval == "hybrid" else dense
        if reranker is not None:
            self.reranker = reranker
        elif cfg.rerank == "lexical":
            self.reranker = LexicalReranker()
        elif cfg.rerank == "claude":
            self.reranker = ClaudeReranker()
        else:
            self.reranker = None
        self.generator = generator or ExtractiveGenerator(self.corpus)

    def retrieve(self, question: str) -> list[Retrieved]:
        if self.reranker is None:
            return self.index.search(question, self.cfg.k)
        candidates = self.index.search(question, self.cfg.fetch_k)
        return self.reranker.rerank(question, candidates, self.cfg.k)

    def ask(self, question: str) -> dict:
        hits = self.retrieve(question)
        contexts = [h.chunk.text for h in hits]
        return {"question": question, "answer": self.generator.answer(question, contexts),
                "contexts": contexts, "sources": [f"{h.chunk.doc} › {h.chunk.section}" for h in hits]}

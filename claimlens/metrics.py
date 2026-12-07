"""Retrieval and answer metrics.

Retrieval metrics are computed against **evidence spans**: the exact sentences
a correct answer depends on. That makes them objective and free to compute.

* context_recall    – share of evidence tokens found (as contiguous text) in the retrieved chunks
* context_precision – rank-aware precision of relevant chunks (same definition as RAGAS:
                      mean of precision@i over the ranks i that hold a relevant chunk)
* hit_rate          – at least one relevant chunk retrieved
* mrr               – 1 / rank of the first relevant chunk

Answer metrics:

* answer_f1         – token F1 between the answer and the reference answer (SQuAD-style)
* faithfulness      – share of the answer's content words that are present in the retrieved
                      context (offline proxy). ``judge.ClaudeJudge`` gives the LLM version:
                      split the answer into claims, check each claim against the context.
"""

from __future__ import annotations

from collections import Counter
from difflib import SequenceMatcher

from .retrieval import tokenize


def coverage(evidence: str, text: str) -> float:
    """Share of evidence tokens matched, in order, inside *text*."""
    ev, tx = tokenize(evidence), tokenize(text)
    if not ev:
        return 0.0
    sm = SequenceMatcher(None, ev, tx, autojunk=False)
    matched = sum(b.size for b in sm.get_matching_blocks() if b.size >= 3 or b.size == len(ev))
    return matched / len(ev)


def context_recall(evidence: list[str], chunks: list[str]) -> float:
    if not evidence:
        return 0.0
    return sum(max((coverage(e, c) for c in chunks), default=0.0) for e in evidence) / len(evidence)


def is_relevant(chunk: str, evidence: list[str], threshold: float = 0.5) -> bool:
    return any(coverage(e, chunk) >= threshold for e in evidence)


def context_precision(evidence: list[str], chunks: list[str]) -> float:
    rel = [is_relevant(c, evidence) for c in chunks]
    if not any(rel):
        return 0.0
    hits, total = 0, 0.0
    for i, r in enumerate(rel, 1):
        if r:
            hits += 1
            total += hits / i
    return total / sum(rel)


def mrr(evidence: list[str], chunks: list[str]) -> float:
    for i, c in enumerate(chunks, 1):
        if is_relevant(c, evidence):
            return 1 / i
    return 0.0


def hit_rate(evidence: list[str], chunks: list[str]) -> float:
    return float(any(is_relevant(c, evidence) for c in chunks))


def answer_f1(answer: str, reference: str) -> float:
    a, r = tokenize(answer, drop_stop=True), tokenize(reference, drop_stop=True)
    if not a or not r:
        return 0.0
    common = sum((Counter(a) & Counter(r)).values())
    if common == 0:
        return 0.0
    p, rc = common / len(a), common / len(r)
    return 2 * p * rc / (p + rc)


def faithfulness_proxy(answer: str, contexts: list[str]) -> float:
    words = tokenize(answer, drop_stop=True)
    if not words:
        return 0.0
    ctx = set(tokenize(" ".join(contexts)))
    return sum(w in ctx for w in words) / len(words)

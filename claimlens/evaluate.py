"""Run the question set through one or many pipeline configurations."""

from __future__ import annotations

import itertools
import json
import time
from pathlib import Path
from statistics import mean

from . import metrics as M
from .pipeline import ROOT, PipelineConfig, RAGPipeline, load_corpus

QA_PATH = ROOT / "data" / "qa" / "insurance_qa.jsonl"
RETRIEVAL_KEYS = ["context_recall", "context_precision", "hit_rate", "mrr"]
ANSWER_KEYS = ["answer_f1", "faithfulness"]


PARAPHRASE_THRESHOLD = 0.5


def evidence_context(doc_text: str, evidence: str) -> str:
    """The paragraph holding the evidence plus the heading above it."""
    i = doc_text.find(evidence)
    if i < 0:
        return evidence
    start = doc_text.rfind("\n\n", 0, i)
    end = doc_text.find("\n\n", i + len(evidence))
    heading = doc_text.rfind("\n#", 0, i)
    head_line = doc_text[heading + 1: doc_text.find("\n", heading + 1)] if heading >= 0 else ""
    return head_line + "\n" + doc_text[max(start, 0): end if end > 0 else len(doc_text)]


def lexical_overlap(question: str, contexts: list[str]) -> float:
    """Share of the question's content words that also appear around its evidence."""
    q = set(M.tokenize(question, drop_stop=True))
    ev = set(M.tokenize(" ".join(contexts), drop_stop=True))
    return len(q & ev) / len(q) if q else 0.0


def load_qa(path: Path = QA_PATH) -> list[dict]:
    qa = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    corpus = load_corpus()
    for item in qa:
        ctx = [evidence_context(corpus.get(item["doc"], ""), e) for e in item["evidence"]]
        ov = lexical_overlap(item["question"], ctx)
        item["overlap"] = round(ov, 3)
        item["type"] = "paraphrased" if ov < PARAPHRASE_THRESHOLD else "direct"
    return qa


def evaluate(cfg: PipelineConfig, qa: list[dict] | None = None, corpus=None, judge=None,
             generator=None) -> dict:
    qa = qa or load_qa()
    t0 = time.perf_counter()
    pipe = RAGPipeline(cfg, corpus=corpus, generator=generator)
    build_s = time.perf_counter() - t0

    rows = []
    t1 = time.perf_counter()
    for item in qa:
        res = pipe.ask(item["question"])
        ctx, ev = res["contexts"], item["evidence"]
        row = {
            "id": item["id"],
            "type": item.get("type", "direct"),
            "context_recall": M.context_recall(ev, ctx),
            "context_precision": M.context_precision(ev, ctx),
            "hit_rate": M.hit_rate(ev, ctx),
            "mrr": M.mrr(ev, ctx),
            "answer_f1": M.answer_f1(res["answer"], item["reference_answer"]),
            "faithfulness": M.faithfulness_proxy(res["answer"], ctx),
            "answer": res["answer"],
        }
        if judge is not None:
            g = judge.grade(item["question"], res["answer"], item["reference_answer"], ctx)
            row["judge_faithfulness"], row["judge_correctness"] = g["faithfulness"], g["correctness"]
        rows.append(row)
    query_ms = (time.perf_counter() - t1) * 1000 / len(qa)

    keys = RETRIEVAL_KEYS + ANSWER_KEYS + (["judge_faithfulness", "judge_correctness"] if judge else [])
    summary = {k: round(mean(r[k] for r in rows), 4) for k in keys}
    for t in ("direct", "paraphrased"):
        sub = [r for r in rows if r["type"] == t]
        if sub:
            summary[f"context_recall_{t}"] = round(mean(r["context_recall"] for r in sub), 4)
            summary[f"n_{t}"] = len(sub)
    summary.update({"chunks": len(pipe.chunks), "avg_chunk_chars": round(mean(len(c.text) for c in pipe.chunks)),
                    "build_s": round(build_s, 2), "ms_per_query": round(query_ms, 1)})
    return {"config": cfg.to_dict(), "name": cfg.name, "summary": summary, "rows": rows}


def grid(k: int = 4, embedder: str = "lsa") -> list[PipelineConfig]:
    return [PipelineConfig(chunker=c, contextual=ctx, retrieval=r, rerank=rr, k=k, embedder=embedder)
            for c, ctx, r, rr in itertools.product(["fixed", "recursive", "semantic"], [False, True],
                                                   ["dense", "hybrid"], ["none", "lexical"])]


def compare(configs: list[PipelineConfig], judge=None) -> list[dict]:
    corpus, qa = load_corpus(), load_qa()
    return [evaluate(c, qa, corpus, judge) for c in configs]


def report(results: list[dict], top: int | None = None) -> str:
    ordered = sorted(results, key=lambda r: (-r["summary"]["context_recall"], -r["summary"]["mrr"]))[:top]
    lines = [
        "| Chunking | Headers | Retrieval | Re-rank | Recall | Recall (direct) | Recall (paraphrased) "
        "| Precision | MRR | Answer F1 | Chunks |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in ordered:
        c, s = r["config"], r["summary"]
        lines.append(
            f"| {c['chunker']} | {'yes' if c['contextual'] else 'no'} | {c['retrieval']} | {c['rerank']} "
            f"| {s['context_recall']:.3f} | {s.get('context_recall_direct', 0):.3f} "
            f"| {s.get('context_recall_paraphrased', 0):.3f} | {s['context_precision']:.3f} "
            f"| {s['mrr']:.3f} | {s['answer_f1']:.3f} | {s['chunks']} |")
    return "\n".join(lines) + "\n"

"""ClaimLens command line.

    python -m claimlens compare [--k 4] [--embedder lsa|minilm] [--judge claude]
    python -m claimlens gate                     # fail (exit 1) if quality dropped > tolerance
    python -m claimlens baseline                 # record current metrics as the new baseline
    python -m claimlens ask "Is mould covered?"
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace

from .evaluate import compare, evaluate, grid, report
from .pipeline import ROOT, PipelineConfig, RAGPipeline

PROD = ROOT / "pipeline.json"
BASELINE = ROOT / "eval" / "baseline.json"
RESULTS = ROOT / "eval" / "results"
GATED = ["context_recall", "context_precision", "mrr", "answer_f1", "faithfulness"]


def check_gate(current: dict, baseline: dict, tolerance: float) -> list[str]:
    """Metrics that dropped by more than *tolerance* (absolute) against the baseline."""
    failures = []
    for k in GATED:
        if k in baseline and current[k] < baseline[k] - tolerance:
            failures.append(f"{k}: {baseline[k]:.3f} -> {current[k]:.3f} (allowed drop {tolerance:.3f})")
    return failures


def _judge(name):
    if name == "claude":
        from .judge import ClaudeJudge
        return ClaudeJudge()
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(prog="claimlens")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compare", help="evaluate every chunking / retrieval / re-rank combination")
    c.add_argument("--k", type=int, default=4)
    c.add_argument("--embedder", default="lsa", choices=["lsa", "minilm", "st"])
    c.add_argument("--judge", choices=["claude"], default=None)
    g = sub.add_parser("gate", help="compare the production pipeline with the stored baseline")
    g.add_argument("--tolerance", type=float, default=0.03)
    sub.add_parser("baseline", help="store current production metrics as the baseline")
    a = sub.add_parser("ask", help="ask one question with the production pipeline")
    a.add_argument("question")
    args = ap.parse_args(argv)

    if args.cmd == "compare":
        results = compare(grid(args.k, args.embedder), judge=_judge(args.judge))
        RESULTS.mkdir(parents=True, exist_ok=True)
        stem = f"compare_k{args.k}_{args.embedder}"
        (RESULTS / f"{stem}.json").write_text(json.dumps([{k: r[k] for k in ("name", "config", "summary")}
                                                          for r in results], indent=2))
        table = report(results)
        (RESULTS / f"{stem}.md").write_text(table)
        print(table)
        return 0

    cfg = PipelineConfig.load(PROD)
    if args.cmd == "ask":
        res = RAGPipeline(cfg).ask(args.question)
        print(f"\n{res['answer']}\n")
        for s in res["sources"]:
            print(f"  source: {s}")
        return 0

    current = evaluate(cfg)["summary"]
    if args.cmd == "baseline":
        BASELINE.parent.mkdir(parents=True, exist_ok=True)
        BASELINE.write_text(json.dumps({"config": cfg.to_dict(), "metrics": current}, indent=2))
        print(json.dumps(current, indent=2))
        return 0

    stored = json.loads(BASELINE.read_text())
    if stored["config"] != cfg.to_dict():
        print("note: pipeline.json differs from the config the baseline was recorded with")
    failures = check_gate(current, stored["metrics"], args.tolerance)
    for k in GATED:
        print(f"  {k:<18} baseline {stored['metrics'].get(k, float('nan')):.3f}   now {current[k]:.3f}")
    if failures:
        print("\nQUALITY GATE FAILED\n  " + "\n  ".join(failures))
        return 1
    print("\nquality gate passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())

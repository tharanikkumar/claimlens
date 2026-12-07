"""The regression gate that CI runs on every push."""

import json
from dataclasses import replace

from claimlens.__main__ import BASELINE, PROD, check_gate
from claimlens.evaluate import evaluate, load_qa
from claimlens.pipeline import PipelineConfig


def test_production_pipeline_meets_baseline():
    stored = json.loads(BASELINE.read_text())
    current = evaluate(PipelineConfig.load(PROD))["summary"]
    assert check_gate(current, stored["metrics"], tolerance=0.03) == []


def test_gate_catches_a_regression():
    stored = json.loads(BASELINE.read_text())
    worse = replace(PipelineConfig.load(PROD), k=1, rerank="none", retrieval="dense")
    current = evaluate(worse)["summary"]
    failures = check_gate(current, stored["metrics"], tolerance=0.03)
    assert any(f.startswith("context_recall") for f in failures)


def test_question_set_is_well_formed():
    qa = load_qa()
    assert len(qa) >= 60 and len({q["id"] for q in qa}) == len(qa)
    assert {q["type"] for q in qa} == {"direct", "paraphrased"}

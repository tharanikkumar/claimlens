"""LLM-as-judge with Claude, following the RAGAS recipe for faithfulness:
break the answer into atomic claims, then check each claim against the
retrieved context. Also grades correctness against the reference answer.

Deterministic checks (metrics.py) run on every commit for free; the judge is
for deeper runs: ``python -m claimlens run --judge claude``.
"""

from __future__ import annotations

import os

JUDGE_TOOL = {
    "name": "grade",
    "description": "Return the grading of one answer.",
    "input_schema": {
        "type": "object",
        "properties": {
            "claims": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"claim": {"type": "string"}, "supported": {"type": "boolean"}},
                    "required": ["claim", "supported"],
                },
            },
            "correctness": {"type": "number", "description": "0 wrong, 0.5 partly right, 1 fully right"},
        },
        "required": ["claims", "correctness"],
    },
}

PROMPT = """You grade answers from an insurance question-answering system.

1. Split the ANSWER into short, self-contained factual claims.
2. For each claim, set supported=true only if the CONTEXT states it (paraphrase is fine, outside knowledge is not).
3. Compare the ANSWER with the REFERENCE and set correctness to 0, 0.5 or 1.

QUESTION: {question}
REFERENCE: {reference}
ANSWER: {answer}
CONTEXT:
{context}"""


class ClaudeJudge:
    def __init__(self, client=None, model: str | None = None):
        if client is None:
            import anthropic
            client = anthropic.Anthropic()
        self.client = client
        self.model = model or os.getenv("CLAIMLENS_JUDGE_MODEL", "claude-sonnet-5-5")

    def grade(self, question: str, answer: str, reference: str, contexts: list[str]) -> dict:
        resp = self.client.messages.create(
            model=self.model, max_tokens=800, tools=[JUDGE_TOOL],
            tool_choice={"type": "tool", "name": "grade"},
            messages=[{"role": "user", "content": PROMPT.format(
                question=question, reference=reference, answer=answer, context="\n---\n".join(contexts))}],
        )
        out = next(b.input for b in resp.content if getattr(b, "type", "") == "tool_use")
        claims = out.get("claims", [])
        faith = sum(c["supported"] for c in claims) / len(claims) if claims else 0.0
        return {"faithfulness": faith, "correctness": float(out.get("correctness", 0)), "claims": claims}

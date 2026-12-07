"""Claude-backed components, tested with a fake client (no key, no network)."""

from types import SimpleNamespace

from claimlens.judge import ClaudeJudge
from claimlens.pipeline import ClaudeGenerator
from claimlens.retrieval import ClaudeReranker, Retrieved
from claimlens.chunkers import Chunk


class Fake:
    def __init__(self, block):
        self.block, self.calls = block, []
        self.messages = self

    def create(self, **kw):
        self.calls.append(kw)
        return SimpleNamespace(content=[self.block])


def test_judge_scores_claims():
    block = SimpleNamespace(type="tool_use", input={"claims": [
        {"claim": "Mould is excluded", "supported": True},
        {"claim": "Earthquake is covered", "supported": False}], "correctness": 0.5})
    out = ClaudeJudge(client=Fake(block), model="m").grade("q", "a", "ref", ["ctx"])
    assert out["faithfulness"] == 0.5 and out["correctness"] == 0.5


def test_reranker_uses_claude_order_and_fills_gaps():
    cands = [Retrieved(Chunk(id=str(i), doc="d", text=f"t{i}", start=0, end=1), 0.0) for i in range(4)]
    block = SimpleNamespace(type="tool_use", input={"order": [2, 9, 0]})
    out = ClaudeReranker(client=Fake(block), model="m").rerank("q", cands, 3)
    assert [r.chunk.id for r in out] == ["2", "0", "1"]


def test_generator_sends_context():
    fake = Fake(SimpleNamespace(type="text", text="Up to $40 per day."))
    assert ClaudeGenerator(client=fake, model="m").answer("q?", ["ctx A"]) == "Up to $40 per day."
    assert "ctx A" in fake.calls[0]["messages"][0]["content"]

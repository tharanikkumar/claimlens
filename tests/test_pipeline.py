from claimlens.pipeline import PipelineConfig, RAGPipeline


def test_answers_with_sources():
    pipe = RAGPipeline(PipelineConfig(chunker="recursive", retrieval="hybrid", rerank="lexical"))
    res = pipe.ask("How much rental car cost is reimbursed while my car is repaired?")
    assert "$40 per day" in res["answer"]
    assert any("auto_claims_handbook.md" in s for s in res["sources"])
    assert len(res["contexts"]) == 4


def test_reranker_keeps_k():
    pipe = RAGPipeline(PipelineConfig(chunker="semantic", rerank="lexical", k=3, fetch_k=10))
    assert len(pipe.retrieve("coinsurance penalty agreed value")) == 3


def test_config_name_is_stable():
    assert PipelineConfig().name == "semantic/ctx/dense/rerank-lexical/k4/lsa"

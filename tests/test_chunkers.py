import pytest

from claimlens.chunkers import fixed_chunks, recursive_chunks, semantic_chunks, sentence_spans
from claimlens.pipeline import load_corpus
from claimlens.retrieval import LSAEmbedder

CORPUS = load_corpus()
DOC = "homeowners_policy_wording.md"
TEXT = CORPUS[DOC]


def _embed():
    sents = [TEXT[s:e] for s, e, h in sentence_spans(TEXT) if not h]
    return LSAEmbedder(dims=64).fit(sents)


@pytest.mark.parametrize("make", [
    lambda: fixed_chunks(DOC, TEXT, 500),
    lambda: recursive_chunks(DOC, TEXT, 500),
    lambda: semantic_chunks(DOC, TEXT, _embed()),
])
def test_offsets_point_at_the_chunk_text(make):
    for c in make():
        assert TEXT[c.start:c.end] == c.text


def test_recursive_never_crosses_a_heading():
    for c in recursive_chunks(DOC, TEXT, 600):
        assert "\n#" not in c.text


def test_semantic_never_crosses_a_heading():
    for c in semantic_chunks(DOC, TEXT, _embed()):
        assert not any(line.startswith("#") for line in c.text.splitlines())


def test_size_limits():
    assert max(len(c.text) for c in fixed_chunks(DOC, TEXT, 400)) <= 400
    assert max(len(c.text) for c in recursive_chunks(DOC, TEXT, 400)) <= 400


def test_fixed_chunks_overlap_and_cover_the_document():
    chunks = fixed_chunks(DOC, TEXT, 500, overlap=60)
    for a, b in zip(chunks, chunks[1:]):
        assert b.start < a.end  # overlapping windows
    assert chunks[0].start <= 2 and chunks[-1].end >= len(TEXT.rstrip()) - 1


def test_every_body_sentence_is_kept_by_recursive():
    joined = "\n".join(c.text for c in recursive_chunks(DOC, TEXT, 500))
    for s, e, h in sentence_spans(TEXT):
        if not h:
            assert TEXT[s:e] in joined


def test_section_paths():
    c = next(c for c in recursive_chunks(DOC, TEXT, 600) if "14 or more days" in c.text)
    assert c.section.endswith("Perils Insured Against > Water damage")

import pytest

from claimlens import metrics as M

EV = ["Continuous or repeated seepage or leakage of water over a period of 14 or more days is not covered."]


def test_recall_full_partial_none():
    assert M.context_recall(EV, ["intro. " + EV[0] + " more text"]) == 1.0
    half = "Continuous or repeated seepage or leakage of water over a period"
    assert 0.4 < M.context_recall(EV, [half]) < 0.8
    assert M.context_recall(EV, ["completely unrelated text about cars"]) == 0.0


def test_precision_is_rank_aware():
    rel, irr = EV[0], "nothing useful here at all"
    assert M.context_precision(EV, [rel, irr]) == 1.0
    assert M.context_precision(EV, [irr, rel]) == pytest.approx(0.5)
    assert M.context_precision(EV, [irr, irr]) == 0.0


def test_mrr_and_hit_rate():
    assert M.mrr(EV, ["x y z", "a b c", EV[0]]) == pytest.approx(1 / 3)
    assert M.hit_rate(EV, ["x y z"]) == 0.0


def test_answer_f1():
    assert M.answer_f1("Up to $40 per day for 30 days", "Up to $40 per day for a maximum of 30 days.") > 0.8
    assert M.answer_f1("", "anything") == 0.0


def test_faithfulness_proxy():
    assert M.faithfulness_proxy("mould is excluded", ["Mould is excluded under wear and tear"]) == 1.0
    assert M.faithfulness_proxy("earthquakes are covered", ["Mould is excluded"]) == 0.0

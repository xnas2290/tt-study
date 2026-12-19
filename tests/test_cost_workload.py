"""Unit tests for the cost model, token formulas, and passage/workload accounting."""
import numpy as np
import pytest

import route


def test_random_mix_tokens_uses_table_iv_macro_formula():
    tD = np.array([400.0, 420.0, 380.0])
    tT = np.array([200.0, 180.0, 220.0])
    rates = np.array([0.2, 0.4, 0.6])
    r = rates.mean()
    expected = (1 - r) * tD.mean() + r * tT.mean()
    assert route.random_mix_tokens(tD, tT, rates) == pytest.approx(expected)
    # explicit paper Table IV values (macro tokens, macro rate)
    assert route.random_mix_tokens(400.896566, 193.617374, 0.35878788) == pytest.approx(326.53, abs=0.05)
    assert route.random_mix_tokens(404.567677, 195.673333, 0.62414141) == pytest.approx(274.16, abs=0.05)
    # the per-language exact expectation is reported separately and can differ
    exact = np.mean((1 - rates) * tD + rates * tT)
    assert route.random_mix_tokens_per_language(tD, tT, rates) == pytest.approx(exact)


def test_router_llm_tokens_pays_direct_pass_always():
    tD = np.array([100.0, 200.0])
    tT = np.array([50.0, 80.0])
    rates = np.array([1.0, 0.0])
    # always-direct + TT on routed items: language 0 pays 150, language 1 pays 200 -> 175
    assert route.router_llm_tokens(tD, tT, rates) == pytest.approx(175.0)


def test_breakeven_cost_edge_cases():
    # rho=0, NLLB share 0: always-TT cheaper than D iff c < tD - tT
    assert route.breakeven_cost(401.0, 194.0, 0.0, 0.0) == pytest.approx(207.0)
    # rho=1, share=0: c > tD
    assert route.breakeven_cost(401.0, 194.0, 1.0, 0.0) == pytest.approx(401.0)
    # all items routed and cost counted on item blocks (share=1) -> infinite threshold
    assert route.breakeven_cost(401.0, 194.0, 1.0, 1.0) == np.inf
    assert route.breakeven_cost(0.0, 10.0, 0.0, 1.0) == -np.inf
    # paper 4B break-even range
    assert route.breakeven_cost(400.896566, 193.617374, 0.35878788, 0.35878788) == pytest.approx(431.60, abs=0.05)
    assert route.breakeven_cost(400.896566, 193.617374, 0.35878788, 0.49571535) == pytest.approx(548.79, abs=0.05)
    assert np.isnan(route.breakeven_cost(np.nan, 194.0, 0.5, 0.5))


def test_workload_edge_cases_no_all_one_and_two_question_passages():
    # passages: 0 has two questions, 1 has one question, 2 has one question
    pidx = np.array([0, 0, 1, 2])
    N, P = 4, 3
    none = route.workload_for_language(np.zeros(N, bool), pidx, N, P)
    assert none == dict(items=0, passages=0, item_rate=0.0, passage_rate=0.0)
    all_ = route.workload_for_language(np.ones(N, bool), pidx, N, P)
    assert all_ == dict(items=4, passages=3, item_rate=100.0, passage_rate=100.0)
    one = route.workload_for_language(np.array([True, False, False, False]), pidx, N, P)
    assert one["items"] == 1 and one["passages"] == 1
    assert one["item_rate"] == pytest.approx(25.0)
    assert one["passage_rate"] == pytest.approx(100.0 / 3.0)
    # two questions of the same passage count as 2 item blocks but only 1 unique passage
    two_same = route.workload_for_language(np.array([True, True, False, False]), pidx, N, P)
    assert two_same["items"] == 2 and two_same["passages"] == 1
    assert two_same["item_rate"] == pytest.approx(50.0)
    assert two_same["passage_rate"] == pytest.approx(100.0 / 3.0)
    # one item from each of two passages -> 3 items, 2 passages
    mixed = route.workload_for_language(np.array([True, True, False, True]), pidx, N, P)
    assert mixed["items"] == 3 and mixed["passages"] == 2
    assert mixed["item_rate"] == pytest.approx(75.0)
    assert mixed["passage_rate"] == pytest.approx(200.0 / 3.0)

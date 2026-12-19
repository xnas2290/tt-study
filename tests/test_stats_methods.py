"""Unit tests for the statistics core: Holm, sign-flip tests, tie rules, prior correction."""
import numpy as np
import pandas as pd
import pytest

import stats
from config import NON_EN, LANGS


def test_holm_stepdown_known_values():
    p = np.array([0.01, 0.04, 0.03, 0.005])
    adj = stats.holm(p)
    # sorted: .005*4=.02, .01*3=.03, .03*2=.06, .04*1=.04 -> monotone max .06
    assert np.allclose(adj, [0.03, 0.06, 0.06, 0.02])
    assert np.all(adj >= p)
    assert np.all((adj >= 0) & (adj <= 1))


def test_holm_matches_reference_stepdown():
    p = np.array([0.2, 0.04, 0.01, 0.5, 0.03, 0.001])
    adj = stats.holm(p)
    order = np.argsort(p)
    m = len(p)
    ref = np.empty(m)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * p[i]))
        ref[i] = run
    assert np.allclose(adj, ref)


def _toy_signflip_panel():
    """11 languages x 20 passages x 2 items; only yor_Latn has a TT-D difference."""
    P = 20
    pidx = np.repeat(np.arange(P), 2)
    cor = {}
    for l in NON_EN:
        cor[("toy", "D", l)] = np.zeros(len(pidx), bool)
        cor[("toy", "TT", l)] = np.zeros(len(pidx), bool)
    cor[("toy", "TT", "yor_Latn")] = np.ones(len(pidx), bool)
    return np.arange(len(pidx)), pidx, cor


def test_signflip_holm_behavior_and_determinism():
    ids, pidx, cor = _toy_signflip_panel()
    pv, adj = stats.signflip_tests(ids, pidx, cor, "toy", n_flips=2000, seed=99, chunk=500)
    # zero-difference languages have p=1 exactly and adjusted p=1
    for l in NON_EN:
        if l == "yor_Latn":
            continue
        assert pv[l] == 1.0
        assert adj[l] == 1.0
    # all 20 passages improve by 1 at item level: only the all-plus flip reaches obs
    assert pv["yor_Latn"] == pytest.approx(1.0 / 2001.0, abs=1e-12)
    assert adj["yor_Latn"] == pytest.approx(min(1.0, 11.0 / 2001.0))
    # repeated call is deterministic given the seed
    pv2, adj2 = stats.signflip_tests(ids, pidx, cor, "toy", n_flips=2000, seed=99, chunk=500)
    assert pv2 == pv and adj2 == adj


def test_signflip_paired_identical_is_null():
    ids, pidx, cor = _toy_signflip_panel()
    for l in NON_EN:
        cor[("toy", "TT", l)] = cor[("toy", "D", l)].copy()
    pv, adj = stats.signflip_tests(ids, pidx, cor, "toy", n_flips=256, seed=1, chunk=64)
    # obs = 0; every signed sum is 0 >= -1e-9 -> all flips count
    assert all(pv[l] == 1.0 for l in NON_EN)
    assert all(adj[l] == 1.0 for l in NON_EN)


def test_tie_diagnostics_counts_and_rule_sensitivity():
    P = 2
    pidx = np.array([0, 0, 1, 1])
    D = {}
    # qwen3-1.7b-like model: two exact top-2 ties (A/B), both gold A; first-letter rule 100%, later 0%
    lp = np.array([[0.0, 0.0, -5.0, -5.0], [0.0, 0.0, -5.0, -5.0]])
    for l in NON_EN:
        D[("m", "D", l)] = dict(lp=lp, gold=np.array([0, 0]), tok=np.nan, msitem=np.nan)
    df = stats.tie_diagnostics(D, ["m"])
    overall = df[df["scope"] == "overall"].iloc[0]
    row = df[df["scope"] == "m"].iloc[0]
    # only condition D is present in the toy panel: 11 languages * 2 rows, all tied
    assert int(overall["ties"]) == 2 * len(NON_EN)
    assert int(overall["rows"]) == 2 * len(NON_EN)
    assert row["ties"] == 2 * len(NON_EN)
    assert row["ties_D"] == 2 * len(NON_EN) and row["ties_TT"] == 0
    assert row["direct_macro_first"] == pytest.approx(100.0)
    assert row["direct_macro_second"] == pytest.approx(0.0)
    assert row["direct_macro_delta_pts"] == pytest.approx(-100.0)


def test_prior_correction_is_label_free_and_shifts_letter_prior():
    lp = np.array([[10.0, 9.0, 0.0, 0.0],
                   [1.0, 2.0, 0.0, 0.0],
                   [1.0, 2.0, 0.0, 0.0]])
    gold = np.array([0, 2, 2])
    # raw argmax for rows 1,2 is B (wrong); after subtracting mean per letter C wins
    assert list(lp.argmax(1)) == [0, 1, 1]
    cc = stats.prior_corrected_correct(lp, gold)
    assert cc.tolist() == [True, True, True]
    # helper equals manual centering
    adj = lp - lp.mean(0, keepdims=True)
    assert cc.tolist() == (adj.argmax(1) == gold).tolist()


def test_letter_diagnostics_balanced_accuracy_on_known_panel():
    # 11 passages x 4 items (one per gold letter), same pidx for every language
    P = 11
    pidx = np.repeat(np.arange(P), 4)
    N = len(pidx)
    gold = np.tile(np.arange(4), P)
    bs = stats.PassageBootstrap(pidx, B=200, seed=7)
    cor = {}
    D = {}
    for l in NON_EN:
        # D always predicts A -> correct only on gold A
        cor[("m", "D", l)] = (gold == 0)
        cor[("m", "TT", l)] = np.ones(N, bool)
        D[("m", "D", l)] = dict(lp=np.zeros((N, 4)), gold=gold)
        D[("m", "TT", l)] = dict(lp=np.zeros((N, 4)), gold=gold)
    df = stats.letter_diagnostics(bs, cor, D, ["m"])
    low = df[(df.model == "m") & (df.tier == "L")].set_index("letter")
    assert low.loc["A", "delta"] == pytest.approx(0.0)
    assert low.loc["B", "delta"] == pytest.approx(100.0)
    assert low.loc["C", "delta"] == pytest.approx(100.0)
    assert low.loc["D", "delta"] == pytest.approx(100.0)
    assert low.loc["BALANCED", "acc_D"] == pytest.approx(25.0)
    assert low.loc["BALANCED", "acc_TT"] == pytest.approx(100.0)
    assert low.loc["BALANCED", "delta"] == pytest.approx(75.0)

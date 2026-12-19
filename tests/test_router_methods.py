"""Unit tests for folds, passage-disjoint router, and the LOLO language router."""
import numpy as np
import pytest

import route
from config import NON_EN


def test_make_folds_is_balanced_deterministic_and_seeded():
    P, K = 488, 5
    f1 = route.make_folds(P, K, 2026)
    f2 = route.make_folds(P, K, 2026)
    f3 = route.make_folds(P, K, 2027)
    assert f1.shape == (P,)
    assert np.array_equal(f1, f2)
    assert not np.array_equal(f1, f3)
    assert set(np.unique(f1)) == set(range(K))
    counts = np.bincount(f1, minlength=K)
    assert counts.max() - counts.min() <= 1
    assert counts.sum() == P


def _toy_panel(seed=0):
    P, per_p = 8, 2
    pidx = np.repeat(np.arange(P), per_p)
    N = len(pidx)
    rng = np.random.default_rng(seed)
    D, cor = {}, {}
    for l in NON_EN:
        logits = rng.normal(size=(N, 4))
        logits -= logits.max(1, keepdims=True)
        lp = logits - np.log(np.exp(logits).sum(1, keepdims=True))
        gold = rng.integers(0, 4, size=N)
        D[("toy", "D", l)] = dict(lp=lp, gold=gold)
        D[("toy", "TT", l)] = dict(lp=lp, gold=gold)
        cor[("toy", "D", l)] = lp.argmax(1) == gold
        cor[("toy", "TT", l)] = rng.random(N) < 0.7
    return P, pidx, D, cor


def test_router_cv_matches_bruteforce_passage_disjoint_grid():
    P, pidx, D, cor = _toy_panel(seed=3)
    K, lam = 2, 0.05
    fold = route.make_folds(P, K, 2026)
    pas = route.Passages(pidx)
    qgrid = lambda x: np.quantile(x, np.linspace(0, 1, 11))
    W1 = np.ones((1, P))
    pt, grid, marg = route.router_cv("toy", D, cor, pas, W1, fold, K, [lam], qgrid)

    allm = np.concatenate([route.margin(D[("toy", "D", l)]["lp"]) for l in NON_EN])
    expected_grid = np.unique(np.concatenate([[-np.inf], qgrid(allm), [np.inf]]))
    assert np.array_equal(grid, expected_grid)

    N = len(pidx)
    for li, l in enumerate(NON_EN):
        for f in range(K):
            # calibration cells: other languages AND other folds
            m_cal, cd_cal, ct_cal = [], [], []
            for l2 in NON_EN:
                if l2 == l:
                    continue
                idx = np.where(fold[pidx] != f)[0]
                m_cal.append(marg[l2][idx])
                cd_cal.append(cor[("toy", "D", l2)][idx].astype(float))
                ct_cal.append(cor[("toy", "TT", l2)][idx].astype(float))
            m_cal = np.concatenate(m_cal)
            cd_cal = np.concatenate(cd_cal)
            ct_cal = np.concatenate(ct_cal)
            routed = m_cal[None, :] < grid[:, None]
            obj = (np.where(routed, ct_cal[None, :], cd_cal[None, :]).sum(1)
                   - lam * routed.sum(1)) / len(m_cal)
            gstar = int(np.argmax(obj))
            tau_exp = grid[gstar]
            assert pt[lam]["tau"][0][li, f] == pytest.approx(tau_exp)

        corr_l = np.zeros(N)
        rate_l = np.zeros(N)
        for f in range(K):
            idx = np.where(fold[pidx] == f)[0]
            tau = pt[lam]["tau"][0][li, f]
            rr = marg[l][idx] < tau
            corr_l[idx] = np.where(rr, cor[("toy", "TT", l)][idx], cor[("toy", "D", l)][idx])
            rate_l[idx] = rr.astype(float)
        assert pt[lam]["acc_l"][0, li] == pytest.approx(corr_l.mean())
        assert pt[lam]["rate_l"][0, li] == pytest.approx(rate_l.mean())


def test_passage_disjoint_threshold_ignores_heldout_language_and_fold_labels():
    P, pidx, D, cor = _toy_panel(seed=5)
    K, lam = 2, 0.05
    fold = route.make_folds(P, K, 2026)
    pas = route.Passages(pidx)
    qgrid = lambda x: np.quantile(x, np.linspace(0, 1, 11))
    W1 = np.ones((1, P))
    pt0, _, _ = route.router_cv("toy", D, cor, pas, W1, fold, K, [lam], qgrid)

    l0, f0 = NON_EN[3], 0
    idx = np.where(fold[pidx] == f0)[0]
    cor2 = {k: v.copy() for k, v in cor.items()}
    for c in ("D", "TT"):
        cor2[("toy", c, l0)][idx] = ~cor2[("toy", c, l0)][idx]
    pt1, _, _ = route.router_cv("toy", D, cor2, pas, W1, fold, K, [lam], qgrid)

    li0 = NON_EN.index(l0)
    # held-out language l0 is never in any calibration set -> all its thresholds unchanged
    assert np.allclose(pt1[lam]["tau"][0][li0, :], pt0[lam]["tau"][0][li0, :])
    # held-out fold f0 is never in calibration for any language -> all fold-f0 thresholds unchanged
    assert np.allclose(pt1[lam]["tau"][0][:, f0], pt0[lam]["tau"][0][:, f0])


def test_lolo_router_k1_ignores_heldout_language():
    P, pidx, D, cor = _toy_panel(seed=9)
    fold = np.zeros(P, int)
    pas = route.Passages(pidx)
    qgrid = lambda x: np.quantile(x, np.linspace(0, 1, 11))
    W1 = np.ones((1, P))
    pt0, _, _ = route.router_cv("toy", D, cor, pas, W1, fold, 1, [0.05], qgrid)
    l0 = NON_EN[2]
    cor2 = {k: v.copy() for k, v in cor.items()}
    for c in ("D", "TT"):
        cor2[("toy", c, l0)] = ~cor2[("toy", c, l0)]
    pt1, _, _ = route.router_cv("toy", D, cor2, pas, W1, fold, 1, [0.05], qgrid)
    li0 = NON_EN.index(l0)
    assert pt1[0.05]["tau"][0][li0, 0] == pytest.approx(pt0[0.05]["tau"][0][li0, 0])


def test_pd_routed_uses_passage_fold_for_every_item():
    pidx = np.array([0, 0, 1, 1, 2, 2])
    fold = np.array([0, 1, 0])              # passage 0 fold 0, passage 1 fold 1, passage 2 fold 0
    tau = np.full((len(NON_EN), 2), 0.5)
    tau[0, 1] = 0.95
    margins = np.array([0.1, 0.9, 0.6, 0.7, 0.8, 0.2])
    marg = {l: margins.copy() for l in NON_EN}
    routed = route.pd_routed(marg, tau, fold, pidx)
    l0 = NON_EN[0]
    # fold 0 uses 0.5; fold 1 uses 0.95 -> items of passage 1 (0.6, 0.7) both routed
    assert routed[l0].tolist() == [True, False, True, True, False, True]


def test_choose_theta_hand_cases_and_lolo_decisions():
    # no language benefits, lambda > 0 -> translate none
    assert route.choose_theta(np.array([1.0, 2.0, 3.0]), np.zeros(3), np.zeros(3), 0.05) == -np.inf
    # every language benefits strongly, lambda = 0 -> translate all
    assert route.choose_theta(np.array([1.0, 2.0, 3.0]), np.zeros(3), np.ones(3), 0.0) == np.inf
    # clear interior optimum: sorted margins [1,2,3], gains [0,1,0] -> k=2, theta = 2.5
    th = route.choose_theta(np.array([1.0, 2.0, 3.0]), np.zeros(3), np.array([0.0, 1.0, 0.0]), 0.0)
    assert th == pytest.approx(2.5)

    s = {l: float(i + 1) for i, l in enumerate(NON_EN)}
    aD = {l: 0.5 for l in NON_EN}
    aT = {l: 0.5 + 0.1 * (i >= 6) for i, l in enumerate(NON_EN)}
    dec, thetas = route.language_router_decisions(s, aD, aT, 0.0)
    for h in NON_EN:
        tr = [l for l in NON_EN if l != h]
        th_h = route.choose_theta(np.array([s[l] for l in tr]),
                                  np.array([aD[l] for l in tr]),
                                  np.array([aT[l] for l in tr]), 0.0)
        assert thetas[h] == pytest.approx(th_h)
        assert dec[h] == (s[h] < th_h)

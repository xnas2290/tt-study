"""Router ablation and cost model (paper: Sec. III-E, III-F, IV-E).

Protocol (matches the paper):
  * Margin router: translate item iff direct-pass margin m = l_(1) - l_(2) < tau.
    The threshold is chosen PASSAGE-DISJOINTLY: passages are split into K=5 folds
    (seed 2026; all translations of a passage share a fold). For held-out language l
    and fold f, tau maximises pooled accuracy - lam * translation rate over the other
    ten languages and the other four folds, and is applied to fold-f items of l.
    Candidate thresholds are a 2001-point quantile grid of pooled unlabelled margins;
    only calibration cells' answer keys enter the objective (label-disjoint, but
    transductive in the margin distribution).
  * Nested bootstrap: the cluster bootstrap resamples passages and re-selects tau in
    every replicate (fold assignment fixed), so intervals include calibration variance.
    A fixed-threshold interval (tau frozen at the full-sample estimate) is also
    reported for comparison; the paper quotes both.
  * Baselines: always-D, always-TT, random routing at the same per-language rates
    (closed-form expectation; it pays only the chosen pass), low-tier static
    policy, language router (LOLO, 10 calibration points; not passage-disjoint),
    best static language policy (label-informed) and oracle. Table IV's random
    token count uses the macro closed form
    (1 - mean(rate))*mean(t_D) + mean(rate)*mean(t_TT); router_cost.csv also
    reports the exact per-language mixture mean_l((1-rate_l)*tD_l + rate_l*tT_l).
  * Cost: hardware-neutral proxies only (no seconds). Padded LLM input tokens per item
    from the batch logs, NLLB workload in unique passages and question-option blocks
    (one per item), and the break-even NLLB cost per item. Learned routers pay the
    direct pass always and the TT pass when routed; fixed/random policies pay only
    the selected pass.

Usage:
  python route.py                 # lambda sweep, default lam0 = 0.05
  python route.py --lam 0.05 --folds 5
"""
import argparse
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from config import OUT, TIERS, NON_EN, LANGS, PAPER_TT_MODELS, MODELS
from common import load_panel

K_FOLDS = 5
FOLD_SEED = 2026
LAMBDAS = [0.0, 0.02, 0.05, 0.10, 0.20]
LAM0 = 0.05
B = 2000                       # passage-cluster bootstrap replicates (paper: 2,000)
GRID_Q = 2001                  # quantile grid for candidate thresholds
N_PARTITIONS = 20              # random fold partitions for sensitivity
SEED = 12345                   # bootstrap RNG seed
MIN_PASSAGE_RATE_NOTE = "passage rate = share of the 488 passages with >=1 routed item"


# ------------------------------------------------------------------ helpers
def margin(lp):
    """Direct-pass margin: top-1 minus top-2 log-probability."""
    s = np.sort(lp, axis=1)
    return s[:, -1] - s[:, -2]


def auroc(score, label):
    """P(score of a correct item > score of an incorrect item)."""
    label = label.astype(bool)
    if label.all() or (~label).all():
        return np.nan
    r = rankdata(score)
    n1, n0 = label.sum(), (~label).sum()
    return (r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def make_folds(P, K, seed):
    """Assign each passage to one of K folds; all items of a passage share it."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(P)
    fold = np.empty(P, int)
    fold[perm] = np.arange(P) % K
    return fold


class Passages:
    """Passage-level aggregation helpers."""
    def __init__(self, pidx):
        self.pidx = pidx
        self.P = int(pidx.max() + 1)
        self.n_p = np.bincount(pidx, minlength=self.P).astype(float)

    def psum(self, v):
        v = np.asarray(v, float)
        if v.ndim == 1:
            return np.bincount(self.pidx, weights=v, minlength=self.P)
        return np.stack([np.bincount(self.pidx, weights=v[:, j], minlength=self.P)
                         for j in range(v.shape[1])], 1)


class PassageBootstrap:
    """Cluster bootstrap on passages with one resample shared by all comparisons."""
    def __init__(self, pidx, B=B, seed=SEED):
        self.pidx = pidx
        self.P = int(pidx.max() + 1)
        rng = np.random.default_rng(seed)
        self.W = rng.multinomial(self.P, np.ones(self.P) / self.P, size=B).astype(np.float64)
        self.n_p = np.bincount(pidx, minlength=self.P).astype(float)
        self.nW = self.W @ self.n_p

    def boot_acc(self, v):
        """Bootstrap accuracy (%) of an item-level vector."""
        ps = np.bincount(self.pidx, weights=np.asarray(v, float), minlength=self.P)
        return (self.W @ ps) / self.nW * 100.0

    def macro_boot(self, vecs):
        """Bootstrap macro accuracy (%): mean over languages of per-language accuracy."""
        return np.mean([self.boot_acc(v) for v in vecs.values()], axis=0)

    @staticmethod
    def summarize(pt, bs):
        lo, hi = np.percentile(bs, [2.5, 97.5])
        return dict(pt=float(pt), lo=float(lo), hi=float(hi))

    def macro(self, vecs):
        pt = np.mean([np.mean(v) * 100 for v in vecs.values()])
        return self.summarize(pt, self.macro_boot(vecs))


def choose_tau(m, cD, cT, lam):
    """Exact item-level threshold (used only for the plain-LOLO reference baseline)."""
    n = len(m)
    o = np.argsort(m, kind="stable")
    ms = m[o]
    gain = cT[o].astype(float) - cD[o].astype(float)
    obj = np.concatenate([[0.0], np.cumsum(gain)]) / n - lam * np.arange(n + 1) / n
    valid = np.ones(n + 1, bool)
    valid[1:-1] = ms[1:] != ms[:-1]
    obj[~valid] = -np.inf
    k = int(np.argmax(obj))
    return np.inf if k == n else ms[k]


def choose_theta(s, aD, aT, lam):
    """Language-level threshold: translate whole language iff mean margin < theta (LOLO)."""
    o = np.argsort(s)
    gain = (aT - aD)[o]
    obj = np.concatenate([[0.0], np.cumsum(gain)]) / len(s) - lam * np.arange(len(s) + 1) / len(s)
    k = int(np.argmax(obj))
    so = s[o]
    if k == 0:
        return -np.inf
    if k == len(s):
        return np.inf
    return 0.5 * (so[k - 1] + so[k])


# ------------------------------------------------------------------ cost helpers
def random_mix_tokens(tD, tT, rates):
    """Closed-form random-router token expectation reported in Table IV.

    Table IV uses macro token counts and the macro translation rate:
        (1 - mean(rate)) * mean(tD) + mean(rate) * mean(tT),
    matching the paper's closed-form expectation (NLLB cost excluded). The exact
    per-language mixture is reported separately by random_mix_tokens_per_language.
    """
    tD = np.asarray(tD, float)
    tT = np.asarray(tT, float)
    rates = np.asarray(rates, float)
    r = float(np.mean(rates))
    return float((1.0 - r) * np.mean(tD) + r * np.mean(tT))


def random_mix_tokens_per_language(tD, tT, rates):
    """Exact per-language random-routing average: mean_l((1-r_l) tD_l + r_l tT_l)."""
    tD = np.asarray(tD, float)
    tT = np.asarray(tT, float)
    rates = np.asarray(rates, float)
    return float(np.mean((1.0 - rates) * tD + rates * tT))


def router_llm_tokens(tD, tT, rates):
    """Learned-router LLM tokens per item: direct pass always, plus TT pass if routed."""
    return float(np.mean(np.asarray(tD, float) + np.asarray(rates, float) * np.asarray(tT, float)))


def breakeven_cost(tokD, tokT, rho, nllb_share):
    """Break-even NLLB cost c per item under always-TT (scored-token units).

    Router LLM tokens are t_D + rho*t_TT; router NLLB share is nllb_share.
    Router is cheaper than always-TT (LLM t_TT + NLLB c) iff
        c > (t_D - (1-rho)*t_TT) / (1 - nllb_share).
    """
    tokD, tokT, rho, nllb_share = map(float, (tokD, tokT, rho, nllb_share))
    if not (np.isfinite(tokD) and np.isfinite(tokT)):
        return np.nan
    num = tokD - (1.0 - rho) * tokT
    if nllb_share >= 1.0:
        return np.inf if num >= 0 else -np.inf
    return num / (1.0 - nllb_share)


def workload_for_language(mask, pidx, N, P):
    """Question blocks (items) and unique passages routed for one language."""
    mask = np.asarray(mask, bool)
    n_items = int(mask.sum())
    n_pass = int(len(np.unique(pidx[mask]))) if n_items else 0
    return dict(items=n_items, passages=n_pass,
                item_rate=100.0 * n_items / N, passage_rate=100.0 * n_pass / P)


def language_router_decisions(s_lang, aD_lang, aT_lang, lam):
    """LOLO language router: for each held-out language h fit theta on the other 10
    calibration languages (mean margins vs. accuracies) and translate h iff
    mean_margin[h] < theta. Returns (translates, thetas). Not passage-disjoint.
    """
    langs = list(s_lang)
    translates, thetas = {}, {}
    for h in langs:
        tr = [l for l in langs if l != h]
        s = np.array([s_lang[l] for l in tr])
        aD = np.array([aD_lang[l] for l in tr])
        aT = np.array([aT_lang[l] for l in tr])
        th = choose_theta(s, aD, aT, lam)
        thetas[h] = float(th)
        translates[h] = bool(s_lang[h] < th)
    return translates, thetas


# ------------------------------------------------------------------ passage-disjoint router
def router_cv(m, D, cor, pas, W, fold, K, lams, quantile_grid, chunk=200):
    """Router evaluation for passage multiplicities W (R x P); R=1 gives the point estimate.

    K=1 is leave-one-language-out (drop held-out language only).
    K=5 drops held-out language AND held-out fold (passage-disjoint).
    Returns dict lam -> arrays over replicates, plus the grid.
    """
    L = len(NON_EN)
    marg = {l: margin(D[(m, "D", l)]["lp"]) for l in NON_EN}
    cD = {l: cor[(m, "D", l)].astype(float) for l in NON_EN}
    cT = {l: cor[(m, "TT", l)].astype(float) for l in NON_EN}
    allm = np.concatenate([marg[l] for l in NON_EN])
    grid = np.unique(np.concatenate([[-np.inf], quantile_grid(allm), [np.inf]]))
    G = len(grid)

    # Passage-level, language-level tables: PA_c[l][p, g], PA_r[l][p, g]
    PAc = np.zeros((L, pas.P, G), np.float64)
    PAr = np.zeros((L, pas.P, G), np.float64)
    for li, l in enumerate(NON_EN):
        trans = marg[l][:, None] < grid[None, :]                     # (N, G)
        PAc[li] = pas.psum(np.where(trans, cT[l][:, None], cD[l][:, None]))
        PAr[li] = pas.psum(trans.astype(float))
    PCD = np.stack([pas.psum(cD[l]) for l in NON_EN])                 # (L, P)
    PCT = np.stack([pas.psum(cT[l]) for l in NON_EN])
    Rtot = W.shape[0]
    store = {lam: {k: [] for k in ("acc_l", "rate_l", "rand_l", "tau")} for lam in lams}
    aDs, aTs = [], []

    for s in range(0, Rtot, chunk):
        Wc = W[s:s + chunk]
        Rc = Wc.shape[0]
        Sc = np.zeros((Rc, L, K, G)); Sr = np.zeros((Rc, L, K, G)); Nf = np.zeros((Rc, K))
        for f in range(K):
            pm = fold == f
            Wf = Wc[:, pm]
            Nf[:, f] = Wf @ pas.n_p[pm]
            Sc[:, :, f, :] = np.einsum("rp,lpg->rlg", Wf, PAc[:, pm, :])
            Sr[:, :, f, :] = np.einsum("rp,lpg->rlg", Wf, PAr[:, pm, :])
        Ntot = Nf.sum(1)
        Tc, Tr = Sc.sum((1, 2)), Sr.sum((1, 2))                      # (Rc, G)
        Rc_, Rr_ = Sc.sum(2), Sr.sum(2)                              # (Rc, L, G)
        Cc, Cr = Sc.sum(1), Sr.sum(1)                                # (Rc, K, G)
        nW = Wc @ pas.n_p                                            # (Rc,)
        aD = (Wc @ PCD.T) / nW[:, None]                              # (Rc, L)
        aT = (Wc @ PCT.T) / nW[:, None]
        aDs.append(aD); aTs.append(aT)
        for lam in lams:
            if K == 1:                                               # LOLO: drop language only
                calc = Tc[:, None, None, :] - Rc_[:, :, None, :]
                calr = Tr[:, None, None, :] - Rr_[:, :, None, :]
                ncal = np.broadcast_to((L - 1) * Ntot[:, None], (Rc, K))
            else:                                                    # drop language AND fold
                calc = Tc[:, None, None, :] - Rc_[:, :, None, :] - Cc[:, None, :, :] + Sc
                calr = Tr[:, None, None, :] - Rr_[:, :, None, :] - Cr[:, None, :, :] + Sr
                ncal = (L - 1) * (Ntot[:, None] - Nf)                # (Rc, K)
            obj = (calc - lam * calr) / ncal[:, None, :, None]
            gstar = obj.argmax(3)                                    # first max = smallest tau
            selc = np.take_along_axis(Sc, gstar[..., None], 3)[..., 0]   # (Rc, L, K)
            selr = np.take_along_axis(Sr, gstar[..., None], 3)[..., 0]
            acc_l = selc.sum(2) / nW[:, None]
            rate_l = selr.sum(2) / nW[:, None]
            rand_l = (1 - rate_l) * aD + rate_l * aT
            store[lam]["acc_l"].append(acc_l); store[lam]["rate_l"].append(rate_l)
            store[lam]["rand_l"].append(rand_l); store[lam]["tau"].append(grid[gstar])

    out = {}
    for lam in lams:
        out[lam] = {k: np.concatenate(v, 0) for k, v in store[lam].items()}
        out[lam]["aD"] = np.concatenate(aDs, 0)
        out[lam]["aT"] = np.concatenate(aTs, 0)
    return out, grid, marg


def pd_routed(marg, tau_lk, fold, pidx):
    """Per-language item-level decisions of the passage-disjoint router."""
    return {l: marg[l] < tau_lk[li][fold[pidx]] for li, l in enumerate(NON_EN)}


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lam", type=float, default=LAM0, help="cost weight for reported tables")
    ap.add_argument("--folds", type=int, default=K_FOLDS)
    a = ap.parse_args()
    lam0 = a.lam

    ids, pidx, D = load_panel(conds=("D", "TT"))
    pas = Passages(pidx)
    N, P = len(ids), pas.P
    cor = {k: (v["lp"].argmax(1) == v["gold"]) for k, v in D.items()}
    rng = np.random.default_rng(SEED)
    W = rng.multinomial(P, np.ones(P) / P, size=B).astype(np.float64)
    W1 = np.ones((1, P))
    bs = PassageBootstrap(pidx)
    qgrid = lambda x: np.quantile(x, np.linspace(0, 1, GRID_Q))

    summary_rows, lang_rows, diag_rows, fold_rows, work_rows, cost_rows = [], [], [], [], [], []
    compare_rows, sweep_rows, pareto_rows = [], [], []

    for m in PAPER_TT_MODELS:
        if (m, "D", NON_EN[0]) not in D or (m, "TT", NON_EN[0]) not in D:
            print("skip", m, "(needs D and TT for all languages)")
            continue
        marg = {l: margin(D[(m, "D", l)]["lp"]) for l in NON_EN}
        cD = {l: cor[(m, "D", l)] for l in NON_EN}
        cT = {l: cor[(m, "TT", l)] for l in NON_EN}
        # global-threshold Pareto curve (Fig. 3a/b; not cross-validated)
        allm = np.concatenate([marg[l] for l in NON_EN])
        for tau in np.unique(np.concatenate([[-np.inf], np.quantile(allm, np.linspace(0, 1, 201)), [np.inf]])):
            pareto_rows.append(dict(
                model=m, tau=float(tau),
                acc=float(np.mean([np.where(marg[l] < tau, cT[l], cD[l]).mean() for l in NON_EN]) * 100),
                rate=float(np.mean([(marg[l] < tau).mean() for l in NON_EN]) * 100)))
        s_lang = {l: float(marg[l].mean()) for l in NON_EN}
        aD_lang = {l: float(cD[l].mean()) for l in NON_EN}
        aT_lang = {l: float(cT[l].mean()) for l in NON_EN}
        tD = np.array([D[(m, "D", l)]["tok"] for l in NON_EN])
        tT = np.array([D[(m, "TT", l)]["tok"] for l in NON_EN])
        tokD, tokT = float(tD.mean()), float(tT.mean())
        if not np.isfinite(tokD) or not np.isfinite(tokT):
            tokD = tokT = np.nan

        # ---------------- passage-disjoint router: point estimates (all lambdas) + nested bootstrap (lam0)
        fold = make_folds(P, a.folds, FOLD_SEED)
        pt, _, _ = router_cv(m, D, cor, pas, W1, fold, a.folds, LAMBDAS, qgrid)
        bs_pd, _, _ = router_cv(m, D, cor, pas, W, fold, a.folds, [lam0], qgrid)
        b = bs_pd[lam0]
        p0 = pt[lam0]
        tau_pt = p0["tau"][0]                                       # (L, K)
        routed_pt = pd_routed(marg, tau_pt, fold, pidx)
        vec_pt = {l: np.where(routed_pt[l], cT[l], cD[l]).astype(float) for l in NON_EN}
        fixed_ci = bs.macro(vec_pt)                                 # tau frozen at point estimate

        # ---------------- plain LOLO baselines (for the comparison reported in the paper)
        taus_exact, routed_exact = {}, {}
        for h in NON_EN:
            tr = [l for l in NON_EN if l != h]
            tau = choose_tau(np.concatenate([marg[l] for l in tr]),
                             np.concatenate([cD[l] for l in tr]),
                             np.concatenate([cT[l] for l in tr]), lam0)
            taus_exact[h] = float(tau)
            routed_exact[h] = marg[h] < tau
        vec_exact = {l: np.where(routed_exact[l], cT[l], cD[l]).astype(float) for l in NON_EN}
        acc_ex = bs.macro(vec_exact)
        rate_ex = float(np.mean([routed_exact[l].mean() for l in NON_EN]) * 100)
        compare_rows.append(dict(model=m, protocol="lolo_exact", lam=lam0,
                                 acc=acc_ex["pt"], acc_lo=acc_ex["lo"], acc_hi=acc_ex["hi"],
                                 rate=rate_ex))
        fold1 = np.zeros(P, int)
        pt_lolo, _, _ = router_cv(m, D, cor, pas, W1, fold1, 1, [lam0], qgrid)
        bs_lolo, _, _ = router_cv(m, D, cor, pas, W, fold1, 1, [lam0], qgrid)
        p_lolo = pt_lolo[lam0]
        acc_lolo_b = bs_lolo[lam0]["acc_l"].mean(1) * 100
        compare_rows.append(dict(model=m, protocol="lolo_grid_nested", lam=lam0,
                                 acc=float(p_lolo["acc_l"][0].mean() * 100),
                                 acc_lo=float(np.percentile(acc_lolo_b, 2.5)),
                                 acc_hi=float(np.percentile(acc_lolo_b, 97.5)),
                                 rate=float(p_lolo["rate_l"][0].mean() * 100)))
        compare_rows.append(dict(model=m, protocol=f"passage_disjoint_K{a.folds}_fixed_tau", lam=lam0,
                                 acc=fixed_ci["pt"], acc_lo=fixed_ci["lo"], acc_hi=fixed_ci["hi"],
                                 rate=float(np.mean([routed_pt[l].mean() for l in NON_EN]) * 100)))
        compare_rows.append(dict(model=m, protocol=f"passage_disjoint_K{a.folds}_nested", lam=lam0,
                                 acc=float(p0["acc_l"][0].mean() * 100),
                                 acc_lo=float(np.percentile(b["acc_l"].mean(1) * 100, 2.5)),
                                 acc_hi=float(np.percentile(b["acc_l"].mean(1) * 100, 97.5)),
                                 rate=float(p0["rate_l"][0].mean() * 100)))

        # ---------------- point estimates per lambda -> summary + per-language tables
        for lam in LAMBDAS:
            p_ = pt[lam]
            per_lang_acc = p_["acc_l"][0] * 100
            per_lang_rate = p_["rate_l"][0] * 100
            per_lang_rand = p_["rand_l"][0] * 100
            sweep_rows.append(dict(model=m, lam=lam, method="margin_pd",
                                   acc=float(per_lang_acc.mean()), rate=float(per_lang_rate.mean()),
                                   n_lang_translated=np.nan))
            if lam == lam0:
                for i, l in enumerate(NON_EN):
                    lang_rows.append(dict(model=m, lang=l, tier=LANGS[l], lam=lam,
                                          acc_D=aD_lang[l] * 100, acc_TT=aT_lang[l] * 100,
                                          acc_random=per_lang_rand[i],
                                          acc_margin_pd=per_lang_acc[i], rate_margin_pd=per_lang_rate[i],
                                          acc_language_lolo=np.nan, rate_language_lolo=np.nan,
                                          acc_oracle=float(np.maximum(cD[l], cT[l]).mean() * 100),
                                          rate_oracle=float((cT[l] & ~cD[l]).mean() * 100)))
        # nested summary for lam0 (passage-disjoint)
        acc_b = b["acc_l"].mean(1) * 100
        vsTT_b = (b["acc_l"] - b["aT"]).mean(1) * 100
        vsD_b = (b["acc_l"] - b["aD"]).mean(1) * 100
        vsR_b = (b["acc_l"] - b["rand_l"]).mean(1) * 100
        pt_acc = float(p0["acc_l"][0].mean() * 100)
        pt_vsTT = float((p0["acc_l"][0] - p0["aT"][0]).mean() * 100)
        pt_vsD = float((p0["acc_l"][0] - p0["aD"][0]).mean() * 100)
        pt_vsR = float((p0["acc_l"][0] - p0["rand_l"][0]).mean() * 100)
        pd_tier = {}
        for t in ["H", "M", "L"]:
            idx = [NON_EN.index(l) for l in TIERS[t]]
            pd_tier[t] = dict(acc=float(p0["acc_l"][0][idx].mean() * 100),
                              rate=float(p0["rate_l"][0][idx].mean() * 100),
                              D=float(p0["aD"][0][idx].mean() * 100),
                              TT=float(p0["aT"][0][idx].mean() * 100))
        rates_l = p0["rate_l"][0]

        def add_summary(method, acc, lo, hi, rate, tok_item=np.nan):
            summary_rows.append(dict(model=m, lam=lam0, method=method, acc=acc, acc_lo=lo, acc_hi=hi,
                                     rate=rate, tokens_per_item=tok_item))

        add_summary("always_D", float(np.mean(list(aD_lang.values())) * 100), np.nan, np.nan, 0.0, tokD)
        add_summary("always_TT", float(np.mean(list(aT_lang.values())) * 100), np.nan, np.nan, 100.0, tokT)
        rnd_pt = float(p0["rand_l"][0].mean() * 100)
        add_summary("random_same_rate", rnd_pt, np.nan, np.nan, float(rates_l.mean() * 100),
                    random_mix_tokens(tD, tT, rates_l) if np.isfinite(tokD) else np.nan)
        add_summary("margin_pd_fixed_threshold", fixed_ci["pt"], fixed_ci["lo"], fixed_ci["hi"],
                    float(rates_l.mean() * 100), router_llm_tokens(tD, tT, rates_l) if np.isfinite(tokD) else np.nan)
        add_summary("margin_pd", pt_acc, float(np.percentile(acc_b, 2.5)), float(np.percentile(acc_b, 97.5)),
                    float(rates_l.mean() * 100), router_llm_tokens(tD, tT, rates_l) if np.isfinite(tokD) else np.nan)
        add_summary("margin_pd_vs_TT", pt_vsTT, float(np.percentile(vsTT_b, 2.5)), float(np.percentile(vsTT_b, 97.5)), np.nan)
        add_summary("margin_pd_vs_D", pt_vsD, float(np.percentile(vsD_b, 2.5)), float(np.percentile(vsD_b, 97.5)), np.nan)
        add_summary("margin_pd_vs_rand", pt_vsR, float(np.percentile(vsR_b, 2.5)), float(np.percentile(vsR_b, 97.5)), np.nan)
        for t in ["H", "M", "L"]:
            add_summary(f"margin_pd_tier_{t}", pd_tier[t]["acc"], np.nan, np.nan, pd_tier[t]["rate"])

        # ---------------- language router LOLO (10 calibration points; not passage-disjoint)
        lang_router = {}
        for lam in LAMBDAS:
            dec, thetas = language_router_decisions(s_lang, aD_lang, aT_lang, lam)
            tr_lang = {l: np.full(N, dec[l]) for l in NON_EN}
            lang_router[lam] = (tr_lang, thetas)
            n_tr = int(sum(dec[l] for l in NON_EN))
            sweep_rows.append(dict(model=m, lam=lam, method="language_lolo",
                                   acc=float(np.mean([np.where(dec[l], cT[l], cD[l]).mean() for l in NON_EN]) * 100),
                                   rate=float(n_tr / len(NON_EN) * 100),
                                   n_lang_translated=n_tr))
            if lam == lam0:
                vec = {l: np.where(tr_lang[l], cT[l], cD[l]).astype(np.float64) for l in NON_EN}
                sm = bs.macro(vec)
                rate = float(n_tr / len(NON_EN) * 100)
                tok_lang = float(np.mean([tD[i] + (tT[i] if dec[l] else 0.0) for i, l in enumerate(NON_EN)]))
                add_summary("language_lolo", sm["pt"], sm["lo"], sm["hi"], rate, tok_lang)
                for row in lang_rows:
                    if row["model"] == m and row["lang"] in tr_lang:
                        row["acc_language_lolo"] = float(np.where(tr_lang[row["lang"]], cT[row["lang"]], cD[row["lang"]]).mean() * 100)
                        row["rate_language_lolo"] = float(dec[row["lang"]] * 100)

        # ---------------- label-informed upper bounds and static low-tier baseline
        vec_low = {l: (cT[l] if LANGS[l] == "low" else cD[l]).astype(np.float64) for l in NON_EN}
        sm = bs.macro(vec_low)
        add_summary("low_tier_static", sm["pt"], sm["lo"], sm["hi"], 5 / 11 * 100,
                    float(np.mean([tT[i] if LANGS[l] == "low" else tD[i] for i, l in enumerate(NON_EN)])))
        best = [l for l in NON_EN if aT_lang[l] > aD_lang[l]]
        acc_h = float(np.mean([max(aD_lang[l], aT_lang[l]) for l in NON_EN]) * 100)
        add_summary("best_static_label_informed", acc_h, np.nan, np.nan, len(best) / 11 * 100,
                    float(np.mean([tT[i] if l in best else tD[i] for i, l in enumerate(NON_EN)])))
        vec_or = {l: np.maximum(cD[l], cT[l]).astype(np.float64) for l in NON_EN}
        sm = bs.macro(vec_or)
        rate_or = float(np.mean([(cT[l] & ~cD[l]).mean() for l in NON_EN]) * 100)
        add_summary("oracle", sm["pt"], sm["lo"], sm["hi"], rate_or,
                    float(np.mean([tD[i] + (cT[l] & ~cD[l]).mean() * tT[i] for i, l in enumerate(NON_EN)])))

        # ---------------- fold-partition sensitivity (20 random partitions, point estimates)
        accs, rates_ = [], []
        for s in range(N_PARTITIONS):
            f_s = make_folds(P, a.folds, 100 + s)
            p_s, _, _ = router_cv(m, D, cor, pas, W1, f_s, a.folds, [lam0], qgrid)
            accs.append(p_s[lam0]["acc_l"][0].mean() * 100)
            rates_.append(p_s[lam0]["rate_l"][0].mean() * 100)
        fold_rows.append(dict(model=m, n_partitions=N_PARTITIONS, acc_min=min(accs), acc_max=max(accs),
                              acc_mean=float(np.mean(accs)), rate_min=min(rates_), rate_max=max(rates_),
                              rate_mean=float(np.mean(rates_))))

        # ---------------- NLLB workload: unique passages + question blocks (items)
        routed = routed_pt
        wl = {l: workload_for_language(routed[l], pidx, N, P) for l in NON_EN}
        tot_items = sum(wl[l]["items"] for l in NON_EN)
        tot_pass = sum(wl[l]["passages"] for l in NON_EN)
        for l in NON_EN:
            work_rows.append(dict(model=m, scope=l, **wl[l]))
        item_rate_macro = float(np.mean([wl[l]["item_rate"] for l in NON_EN]))
        pass_rate_macro = float(np.mean([wl[l]["passage_rate"] for l in NON_EN]))
        work_rows.append(dict(model=m, scope="__macro__", items=tot_items, passages=tot_pass,
                              item_rate=item_rate_macro, passage_rate=pass_rate_macro))
        work_rows.append(dict(model=m, scope="__all_TT__", items=N, passages=P, item_rate=100.0, passage_rate=100.0))

        # ---------------- diagnostics: AUROC of margin vs D correct, mean margin, median tau
        for li, l in enumerate(NON_EN):
            fin = tau_pt[li][np.isfinite(tau_pt[li])]
            diag_rows.append(dict(model=m, lang=l, tier=LANGS[l], mean_margin=s_lang[l],
                                  auroc_margin_vs_Dcorrect=float(auroc(marg[l], cD[l])),
                                  tau_median=float(np.median(fin)) if len(fin) else np.nan,
                                  item_rate=float(rates_l[li] * 100),
                                  passage_rate=float(len(np.unique(pidx[routed[l]])) / P * 100),
                                  language_router_translates=bool(lang_router[lam0][0][l][0]),
                                  language_router_theta=float(lang_router[lam0][1][l])))

        # ---------------- hardware-neutral cost model
        rho = float(rates_l.mean())
        rho_N = pass_rate_macro / 100.0
        saved = tokD - tokT
        tok_router_item = router_llm_tokens(tD, tT, rates_l)
        tok_lang_router = float(np.mean(
            [tD[i] + (tT[i] if lang_router[lam0][0][l][0] else 0.0)
             for i, l in enumerate(NON_EN)]))
        c_item = breakeven_cost(tokD, tokT, rho, rho)
        c_pass = breakeven_cost(tokD, tokT, rho, rho_N)
        cost_rows.append(dict(model=m, lam=lam0, acc=pt_acc, rate_item=rho * 100,
                              rate_passage=rho_N * 100, tok_D=tokD, tok_TT=tokT,
                              tok_saved_TT_vs_D=saved,
                              tok_router_item=tok_router_item,
                              tok_router_rel_to_D_pct=100.0 * (tok_router_item / tokD - 1.0),
                              tok_language_router=tok_lang_router,
                              tok_random_macro_mix=random_mix_tokens(tokD, tokT, rates_l),
                              tok_random_per_language_mix=random_mix_tokens_per_language(tD, tT, rates_l),
                              alwaysTT_cheaper_than_D_if_c_lt=saved,
                              breakeven_c_if_router_nllb_is_item_blocks=c_item,
                              breakeven_c_if_router_nllb_is_passages=c_pass))

    # ------------------------------------------------------------------ write outputs
    summary = pd.DataFrame(summary_rows)
    per_lang = pd.DataFrame(lang_rows)
    diag = pd.DataFrame(diag_rows)
    folds_df = pd.DataFrame(fold_rows)
    work = pd.DataFrame(work_rows)
    cost = pd.DataFrame(cost_rows)
    comp = pd.DataFrame(compare_rows)
    sweep = pd.DataFrame(sweep_rows)
    pareto = pd.DataFrame(pareto_rows)

    summary.to_csv(OUT / f"router_summary_lam{lam0}.csv", index=False)
    sweep.to_csv(OUT / "router_lambda_sweep.csv", index=False)
    per_lang.to_csv(OUT / f"router_by_lang_lam{lam0}.csv", index=False)
    diag.to_csv(OUT / "router_diagnostics.csv", index=False)
    folds_df.to_csv(OUT / "router_fold_sensitivity.csv", index=False)
    work.to_csv(OUT / "router_workload.csv", index=False)
    cost.to_csv(OUT / "router_cost.csv", index=False)
    comp.to_csv(OUT / "router_protocol_comparison.csv", index=False)
    pareto.to_csv(OUT / "router_pareto_global.csv", index=False)

    pd.set_option("display.width", 200)
    print("=== protocol comparison (lambda = %.2f) ===" % lam0)
    print(comp.round(2).to_string(index=False))
    print("\n=== router summary (lambda = %.2f) ===" % lam0)
    show = summary[~summary["method"].str.startswith("margin_pd_vs") & ~summary["method"].str.startswith("margin_pd_tier")]
    print(show.round(2).to_string(index=False))
    print("\n=== margin router vs baselines (95% CI, nested bootstrap) ===")
    print(summary[summary["method"].str.startswith("margin_pd_vs")].round(2).to_string(index=False))
    print("\n=== lambda sweep (point estimates) ===")
    print(sweep.pivot_table(index=["model", "lam"], columns="method",
                            values=["acc", "rate"]).round(2).to_string())
    print("\n=== per-language diagnostics ===")
    print(diag.round(3).to_string(index=False))
    print("\n=== fold-partition sensitivity ===")
    print(folds_df.round(2).to_string(index=False))
    print("\n=== workload (NLLB unique passages vs question blocks) ===")
    wshow = work[work["scope"].isin(["__macro__", "__all_TT__", "yor_Latn"])]
    print(wshow.round(1).to_string(index=False))
    print("\n=== cost model (scored tokens; no seconds) ===")
    print(cost.round(1).to_string(index=False))


if __name__ == "__main__":
    main()

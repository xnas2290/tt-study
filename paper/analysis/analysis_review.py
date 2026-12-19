#!/usr/bin/env python3
"""Extra analyses added in response to the pre-submission review.

Usage:  python3 analysis_review.py --data /path/to/R --out results_review.json
(analysis.py must have been run first only for its own outputs; this script reads the raw logs itself.)

Adds, on top of analysis.py:
  1. Passage-disjoint router evaluation: K=5 folds of passages (all translations of a passage share a fold).
     For held-out language l and fold f the threshold tau is chosen on {other languages} x {other folds}
     and applied to language l, fold f.  The threshold is re-selected inside every bootstrap replicate
     (nested bootstrap).  K=1 reproduces the earlier leave-one-language-out (LOLO) protocol with the same
     machinery (and a nested bootstrap), so the two can be compared.
  2. Holm-corrected per-language tests of TT vs D (passage-level sign-flip test).
  3. NLLB workload of the router in unique passage translations and question blocks (not only item rate).
  4. Letter-position diagnostics: Delta by gold letter and letter-balanced accuracy.
  5. Tier sensitivity (Bengali moved to the mid tier).
  6. A stratified sampling sheet for a manual translation-error analysis (CSV).
"""
import argparse, json, csv, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis as A

NONEN, TIER, TIERS = A.NONEN, A.TIER, A.TIERS
TT_MODELS, LAMBDAS, LAM0, B = A.TT_MODELS, A.LAMBDAS, A.LAM0, A.B
K_FOLDS = 5
GRID_Q = 2001


def pct(x, q=(2.5, 97.5)):
    return [float(v) for v in np.percentile(x, q)]


def summ(pt, bs):
    lo, hi = pct(bs)
    return dict(pt=float(pt), lo=lo, hi=hi)


class Passages:
    """Passage-level aggregation helpers."""
    def __init__(self, ids, pidx):
        self.P = int(pidx.max() + 1)
        self.pidx = pidx
        self.n_p = np.bincount(pidx, minlength=self.P).astype(float)   # items per passage

    def psum(self, v):
        """sum of an item-level vector within each passage -> (P,) or (P, k)."""
        v = np.asarray(v, float)
        if v.ndim == 1:
            return np.bincount(self.pidx, weights=v, minlength=self.P)
        return np.stack([np.bincount(self.pidx, weights=v[:, j], minlength=self.P) for j in range(v.shape[1])], 1)


def make_folds(P, K, seed):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(P)
    fold = np.empty(P, int)
    fold[perm] = np.arange(P) % K
    return fold


def router_cv(m, D, cor, pas, W, fold, K, lams, quantile_grid, chunk=200):
    """Chunked wrapper around _router_cv (keeps memory bounded)."""
    parts = [_router_cv(m, D, cor, pas, W[i:i + chunk], fold, K, lams, quantile_grid) for i in range(0, len(W), chunk)]
    out = {lam: {k: np.concatenate([p[0][lam][k] for p in parts], 0) for k in parts[0][0][lam]} for lam in lams}
    return out, parts[0][1], parts[0][2]


def _router_cv(m, D, cor, pas, W, fold, K, lams, quantile_grid):
    """Nested router evaluation.  W: (R, P) passage multiplicities (R=1 with ones for the point estimate).
    Returns dict lam -> dict of arrays over replicates, plus point-estimate decisions."""
    L = len(NONEN)
    marg = {l: A.margin(D[(m, "D", l)]["lp"]) for l in NONEN}
    cD = {l: cor[(m, "D", l)].astype(float) for l in NONEN}
    cT = {l: cor[(m, "TT", l)].astype(float) for l in NONEN}
    allm = np.concatenate([marg[l] for l in NONEN])
    grid = np.unique(np.concatenate([[-np.inf], quantile_grid(allm), [np.inf]]))
    G = len(grid)
    # passage-level, language-level tables: PA_c[l][p, g], PA_r[l][p, g]
    PAc = np.zeros((L, pas.P, G), np.float64)
    PAr = np.zeros((L, pas.P, G), np.float64)
    for li, l in enumerate(NONEN):
        trans = marg[l][:, None] < grid[None, :]                       # (N, G)
        PAc[li] = pas.psum(np.where(trans, cT[l][:, None], cD[l][:, None]))
        PAr[li] = pas.psum(trans.astype(float))
    PCD = np.stack([pas.psum(cD[l]) for l in NONEN])                   # (L, P)
    PCT = np.stack([pas.psum(cT[l]) for l in NONEN])
    R = W.shape[0]
    # cell sums S[r, l, f, g]
    Sc = np.zeros((R, L, K, G)); Sr = np.zeros((R, L, K, G)); Nf = np.zeros((R, K))
    for f in range(K):
        pm = fold == f
        Wf = W[:, pm]
        Nf[:, f] = Wf @ pas.n_p[pm]
        Sc[:, :, f, :] = np.einsum("rp,lpg->rlg", Wf, PAc[:, pm, :])
        Sr[:, :, f, :] = np.einsum("rp,lpg->rlg", Wf, PAr[:, pm, :])
    Ntot = Nf.sum(1)
    out = {}
    Tc, Tr = Sc.sum((1, 2)), Sr.sum((1, 2))                            # (R, G)
    Rc, Rr = Sc.sum(2), Sr.sum(2)                                      # (R, L, G)
    Cc, Cr = Sc.sum(1), Sr.sum(1)                                      # (R, K, G)
    # always-D / always-TT weighted accuracies per language
    Wfull = W
    nW = Wfull @ pas.n_p                                               # (R,)
    aD = (Wfull @ PCD.T) / nW[:, None]                                 # (R, L)
    aT = (Wfull @ PCT.T) / nW[:, None]
    for lam in lams:
        if K == 1:                                                     # LOLO: drop the held-out language only
            calc = Tc[:, None, None, :] - Rc[:, :, None, :]
            calr = Tr[:, None, None, :] - Rr[:, :, None, :]
            ncal = np.broadcast_to((L - 1) * Ntot[:, None], (R, K))
        else:                                                          # drop held-out language AND held-out fold
            calc = Tc[:, None, None, :] - Rc[:, :, None, :] - Cc[:, None, :, :] + Sc
            calr = Tr[:, None, None, :] - Rr[:, :, None, :] - Cr[:, None, :, :] + Sr
            ncal = (L - 1) * (Ntot[:, None] - Nf)                      # (R, K)
        obj = (calc - lam * calr) / ncal[:, None, :, None]
        gstar = obj.argmax(3)                                          # first max = smallest tau
        selc = np.take_along_axis(Sc, gstar[..., None], 3)[..., 0]     # (R, L, K)
        selr = np.take_along_axis(Sr, gstar[..., None], 3)[..., 0]
        acc_l = selc.sum(2) / nW[:, None]                              # (R, L)
        rate_l = selr.sum(2) / nW[:, None]
        rand_l = (1 - rate_l) * aD + rate_l * aT
        out[lam] = dict(acc_l=acc_l, rate_l=rate_l, rand_l=rand_l, aD=aD, aT=aT, tau=grid[gstar], gstar=gstar)
    return out, grid, marg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--csv", default=None, help="where to write the error-analysis sampling sheet")
    a = ap.parse_args()
    ids, pidx, D = A.load(a.data)
    N = len(ids)
    pas = Passages(ids, pidx)
    P = pas.P
    cor = {k: (v["lp"].argmax(1) == v["gold"]) for k, v in D.items()}
    rng = np.random.default_rng(12345)
    W = rng.multinomial(P, np.ones(P) / P, size=B).astype(np.float64)      # same draw as analysis.py
    W1 = np.ones((1, P))
    res = dict(K=K_FOLDS, B=B)
    qgrid = lambda x: np.quantile(x, np.linspace(0, 1, GRID_Q))

    # ------------------------------------------------------------------ 1. router protocols
    res["router"] = {}
    for m in TT_MODELS:
        e = {}
        # --- exact LOLO from analysis.py for reference (point estimate, fixed tau)
        marg = {l: A.margin(D[(m, "D", l)]["lp"]) for l in NONEN}
        cDm = {l: cor[(m, "D", l)] for l in NONEN}
        cTm = {l: cor[(m, "TT", l)] for l in NONEN}
        # --- K=1 (LOLO with grid) vs K=5 (passage-disjoint), point estimates and nested bootstrap
        for tag, K in [("lolo", 1), ("pd", K_FOLDS)]:
            fold = np.zeros(P, int) if K == 1 else make_folds(P, K, 2026)
            pt, grid, _ = router_cv(m, D, cor, pas, W1, fold, K, LAMBDAS, qgrid)
            bs, _, _ = router_cv(m, D, cor, pas, W, fold, K, [LAM0], qgrid)
            ent = {}
            for lam in LAMBDAS:
                p_ = pt[lam]
                ent[str(lam)] = dict(acc=float(p_["acc_l"][0].mean() * 100), rate=float(p_["rate_l"][0].mean() * 100),
                                     rand=float(p_["rand_l"][0].mean() * 100),
                                     tau_median=float(np.median(p_["tau"][0][np.isfinite(p_["tau"][0])])),
                                     per_lang_rate={l: float(p_["rate_l"][0][i] * 100) for i, l in enumerate(NONEN)},
                                     per_lang_acc={l: float(p_["acc_l"][0][i] * 100) for i, l in enumerate(NONEN)})
            b = bs[LAM0]
            acc_b = b["acc_l"].mean(1) * 100
            vsTT = (b["acc_l"] - b["aT"]).mean(1) * 100
            vsD = (b["acc_l"] - b["aD"]).mean(1) * 100
            vsR = (b["acc_l"] - b["rand_l"]).mean(1) * 100
            p0 = pt[LAM0]
            ent["nested"] = dict(
                acc=summ(p0["acc_l"][0].mean() * 100, acc_b),
                rate=summ(p0["rate_l"][0].mean() * 100, b["rate_l"].mean(1) * 100),
                vsTT=summ((p0["acc_l"][0] - p0["aT"][0]).mean() * 100, vsTT),
                vsD=summ((p0["acc_l"][0] - p0["aD"][0]).mean() * 100, vsD),
                vsRand=summ((p0["acc_l"][0] - p0["rand_l"][0]).mean() * 100, vsR))
            # tier-level point estimates at lambda0
            tiers = {}
            for t in ["H", "M", "L"]:
                idx = [NONEN.index(l) for l in TIERS[t]]
                tiers[t] = dict(acc=float(p0["acc_l"][0][idx].mean() * 100), rate=float(p0["rate_l"][0][idx].mean() * 100),
                                D=float(p0["aD"][0][idx].mean() * 100), TT=float(p0["aT"][0][idx].mean() * 100))
            ent["tier"] = tiers
            # compare with the best static label-informed language policy, same replicates
            ent["static_per_lang_choice_pt"] = float(np.maximum(p0["aD"][0], p0["aT"][0]).mean() * 100)
            e[tag] = ent
        # --- sensitivity to the fold partition (20 random partitions, point estimates, lambda0)
        accs, rates = [], []
        for s in range(20):
            fold = make_folds(P, K_FOLDS, 100 + s)
            pt, _, _ = router_cv(m, D, cor, pas, W1, fold, K_FOLDS, [LAM0], qgrid)
            accs.append(pt[LAM0]["acc_l"][0].mean() * 100); rates.append(pt[LAM0]["rate_l"][0].mean() * 100)
        e["fold_sens"] = dict(acc_min=float(min(accs)), acc_max=float(max(accs)), acc_mean=float(np.mean(accs)),
                              rate_min=float(min(rates)), rate_max=float(max(rates)))
        # --- exact (non-grid) LOLO for reference
        taus = {}
        accs_ex, rates_ex = [], []
        for h in NONEN:
            tr = [l for l in NONEN if l != h]
            tau = A.choose_tau(np.concatenate([marg[l] for l in tr]), np.concatenate([cDm[l] for l in tr]),
                               np.concatenate([cTm[l] for l in tr]), LAM0)
            tr_ = marg[h] < tau
            accs_ex.append(np.where(tr_, cTm[h], cDm[h]).mean() * 100); rates_ex.append(tr_.mean() * 100)
        e["lolo_exact"] = dict(acc=float(np.mean(accs_ex)), rate=float(np.mean(rates_ex)))
        res["router"][m] = e

        # --------------------------------------------------------------- 3. NLLB workload of the passage-disjoint router
        fold = make_folds(P, K_FOLDS, 2026)
        pt, grid, mg = router_cv(m, D, cor, pas, W1, fold, K_FOLDS, [LAM0], qgrid)
        tau = pt[LAM0]["tau"][0]                                        # (L, K)
        wl = {}
        tot_items = tot_pass = 0
        for li, l in enumerate(NONEN):
            routed = mg[l] < tau[li][fold[pidx]]
            n_items = int(routed.sum())
            n_pass = int(len(np.unique(pidx[routed])))
            wl[l] = dict(items=n_items, passages=n_pass)
            tot_items += n_items; tot_pass += n_pass
        wl["__macro__"] = dict(item_rate=float(np.mean([wl[l]["items"] / N for l in NONEN]) * 100),
                               passage_rate=float(np.mean([wl[l]["passages"] / P for l in NONEN]) * 100))
        wl["__all_TT__"] = dict(items=N, passages=int(P))
        # whole-language router/static policies for comparison of passage vs item share
        res["router"][m]["workload"] = wl

    # ------------------------------------------------------------------ 2. Holm-corrected per-language tests
    flips = np.random.default_rng(99)
    holm = {}
    NF = 100_000
    for m in TT_MODELS:
        pv = {}
        for l in NONEN:
            d = pas.psum(cor[(m, "TT", l)].astype(float) - cor[(m, "D", l)].astype(float))    # passage-level sums
            obs = abs(d.sum())
            cnt = 0
            for _ in range(NF // 20_000):
                s = flips.choice([-1.0, 1.0], size=(20_000, P))
                cnt += int((np.abs(s @ d) >= obs - 1e-9).sum())
            pv[l] = (cnt + 1) / (NF + 1)
        order = sorted(NONEN, key=lambda l: pv[l])
        adj, run = {}, 0.0
        for k, l in enumerate(order):
            run = max(run, min(1.0, (len(order) - k) * pv[l]))
            adj[l] = run
        holm[m] = dict(p=pv, p_holm=adj, sig_raw=[l for l in NONEN if pv[l] < 0.05],
                       sig_holm=[l for l in NONEN if adj[l] < 0.05],
                       sig_holm_pos=[l for l in NONEN if adj[l] < 0.05 and cor[(m, "TT", l)].mean() > cor[(m, "D", l)].mean()],
                       sig_holm_neg=[l for l in NONEN if adj[l] < 0.05 and cor[(m, "TT", l)].mean() < cor[(m, "D", l)].mean()])
    res["holm"] = holm

    # ------------------------------------------------------------------ 4. letter-position diagnostics
    pos = {}
    nW = W @ pas.n_p
    for m in TT_MODELS:
        for t in ["H", "M", "L", "ALL"]:
            ls = TIERS[t]
            acc = {c: {} for c in ["D", "TT"]}
            for c in ["D", "TT"]:
                for g in range(4):
                    num = np.zeros(len(W)); den = np.zeros(len(W))
                    for l in ls:
                        v = D[(m, c, l)]
                        sel = (v["gold"] == g)
                        cg = pas.psum((cor[(m, c, l)] & sel).astype(float)); ng = pas.psum(sel.astype(float))
                        num += W @ cg; den += W @ ng
                    acc[c][g] = num / den                              # replicate array
            bal = {c: np.mean([acc[c][g] for g in range(4)], 0) * 100 for c in ["D", "TT"]}
            # point estimates with unit weights
            pt_acc = {c: {} for c in ["D", "TT"]}
            for c in ["D", "TT"]:
                for g in range(4):
                    x = [];
                    for l in ls:
                        v = D[(m, c, l)]; sel = (v["gold"] == g)
                        x.append((cor[(m, c, l)] & sel).sum() / sel.sum())
                    pt_acc[c][g] = float(np.mean(x) * 100)
            dlet = {}
            for g in range(4):
                bsd = (acc["TT"][g] - acc["D"][g]) * 100
                dlet["ABCD"[g]] = summ(pt_acc["TT"][g] - pt_acc["D"][g], bsd)
            bal_pt = {c: float(np.mean([pt_acc[c][g] for g in range(4)])) for c in ["D", "TT"]}
            pos[f"{m}|{t}"] = dict(delta_by_letter=dlet, balD=bal_pt["D"], balTT=bal_pt["TT"],
                                   bal_delta=summ(bal_pt["TT"] - bal_pt["D"], bal["TT"] - bal["D"]),
                                   accD_by_letter={"ABCD"[g]: pt_acc["D"][g] for g in range(4)},
                                   accTT_by_letter={"ABCD"[g]: pt_acc["TT"][g] for g in range(4)})
    res["position"] = pos

    # ------------------------------------------------------------------ 5. tier sensitivity (Bengali -> mid)
    alt = {"H": TIERS["H"], "M": TIERS["M"] + ["ben_Beng"], "L": [l for l in TIERS["L"] if l != "ben_Beng"]}
    sens = {}
    for m in TT_MODELS:
        dl = np.stack([(W @ pas.psum(cor[(m, "TT", l)].astype(float) - cor[(m, "D", l)].astype(float))) / nW for l in NONEN], 1) * 100
        d1 = np.array([(cor[(m, "TT", l)].astype(float) - cor[(m, "D", l)]).mean() * 100 for l in NONEN])
        for t, ls in alt.items():
            idx = [NONEN.index(l) for l in ls]
            sens[f"{m}|{t}"] = summ(d1[idx].mean(), dl[:, idx].mean(1))
    res["tier_alt"] = sens

    # ------------------------------------------------------------------ 6. error-analysis sampling sheet
    if a.csv:
        rs = np.random.default_rng(2026)
        rows = []
        m = "qwen3-4b"
        langs = ["zho_Hans", "arb_Arab", "hin_Deva", "ary_Arab", "swh_Latn", "amh_Ethi"]
        for l in langs:
            cd, ct = cor[(m, "D", l)], cor[(m, "TT", l)]
            mg = A.margin(D[(m, "D", l)]["lp"])
            for name, mask in [("TT_fixes_D_error", ct & ~cd), ("TT_introduces_error", ~ct & cd)]:
                cand = np.where(mask)[0]
                take = rs.choice(cand, size=min(10, len(cand)), replace=False)
                for i in sorted(take):
                    rows.append(dict(model=m, lang=l, stratum=name, id=ids[i], gold="ABCD"[D[(m, "D", l)]["gold"][i]],
                                     D_pred="ABCD"[int(D[(m, "D", l)]["lp"][i].argmax())],
                                     TT_pred="ABCD"[int(D[(m, "TT", l)]["lp"][i].argmax())], D_margin=round(float(mg[i]), 3),
                                     n_stratum=int(mask.sum())))
        hdr = list(rows[0]) + ["omission", "wrong_entity_or_number", "negation_or_quantifier", "option_corrupted",
                               "passage_question_mismatch", "fluent_but_wrong_meaning", "benchmark_translation_issue", "other_or_none", "notes"]
        with open(a.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=hdr); w.writeheader()
            for r in rows:
                w.writerow(r)
        res["error_sheet_rows"] = len(rows)

    json.dump(res, open(a.out, "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()

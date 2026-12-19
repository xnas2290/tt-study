"""Statistics (paper: Sec. III-G and the per-language / tier / bias analyses).

Everything is clustered on passage: the 900 questions share 488 passages.
  * Accuracy and paired differences: passage-cluster bootstrap (B=2,000), one
    resample shared across languages, models and conditions, so paired differences
    are exact. 95% percentile CIs.
  * Per-language TT vs D tests: passage-level sign-flip test (10^5 sign flips, two-
    sided), Holm-adjusted over the 11 languages of each model.
  * Model-based check: logistic GEE with exchangeable within-passage correlation,
    fitted per model and tier: correct ~ condition + language; reports the odds
    ratio (OR) of TT vs D.
  * Benefit decomposition: accuracy Delta = reading deficit (EN - D) minus
    translation loss (EN - TT); Spearman correlation between direct accuracy and
    Delta across the 22 model-language pairs, plus a passage split-half check.
  * Letter-position diagnostics: delta by gold letter, letter-balanced accuracy,
    and label-free prior-corrected accuracy (options were not shuffled in the
    paper's runs; these bound letter bias rather than removing it).
  * Tier sensitivity: move Bengali (ben_Beng) from the low to the mid tier.
  * Direct profile of all five models (D accuracy by tier, EN, top predicted
    letter) and scored-token ratios relative to English.

Usage:
  python stats.py
"""
import argparse
import warnings
import numpy as np
import pandas as pd
from scipy import stats as sstats

from config import OUT, LANGS, TIERS, NON_EN, PAPER_MODELS, PAPER_TT_MODELS, MODELS
from common import load_panel

B = 2000                    # bootstrap resamples
N_FLIPS = 100_000           # sign-flip draws
FLIP_CHUNK = 20_000
SEED = 12345                # shared bootstrap RNG seed
FLIP_SEED = 99              # sign-flip RNG seed
LETTERS = ["A", "B", "C", "D"]


# ------------------------------------------------------------------ bootstrap
class PassageBootstrap:
    """Passage-cluster bootstrap; one resample is shared by every statistic."""
    def __init__(self, pidx, B=B, seed=SEED):
        self.pidx = pidx
        self.P = int(pidx.max() + 1)
        rng = np.random.default_rng(seed)
        self.W = rng.multinomial(self.P, np.ones(self.P) / self.P, size=B).astype(np.float64)
        self.n_p = np.bincount(pidx, minlength=self.P).astype(float)
        self.nW = self.W @ self.n_p

    def boot_acc(self, v):
        """Bootstrap accuracy (%) for an item-level vector."""
        ps = np.bincount(self.pidx, weights=np.asarray(v, float), minlength=self.P)
        return (self.W @ ps) / self.nW * 100.0

    def boot_macro(self, vecs):
        """Bootstrap macro average (%) over languages of item-level vectors."""
        return np.mean([self.boot_acc(vecs[l]) for l in vecs], axis=0)

    macro_boot = boot_macro

    @staticmethod
    def summ(pt, bs):
        lo, hi = np.percentile(bs, [2.5, 97.5])
        return dict(pt=float(pt), lo=float(lo), hi=float(hi))

    def single(self, v):
        return self.summ(np.mean(v) * 100, self.boot_acc(v))

    def macro(self, vecs):
        pt = np.mean([np.mean(vecs[l]) * 100 for l in vecs])
        return self.summ(pt, self.boot_macro(vecs))


# ------------------------------------------------------------------ tests
def holm(p):
    """Holm step-down adjusted p-values."""
    p = np.asarray(p, float)
    o = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (m - r) * p[i]))
        adj[i] = run
    return adj


def signflip_tests(ids, pidx, cor, model):
    """Passage-level sign-flip test of TT vs D per language, Holm over the 11 languages.

    Statistic: |sum_p sum_{i in p} (correct_TT - correct_D)|; signs are flipped at the
    passage level (10^5 draws). p = (count + 1) / (N_FLIPS + 1).
    """
    P = int(pidx.max() + 1)
    rng = np.random.default_rng(FLIP_SEED)
    pv = {}
    for l in NON_EN:
        d = np.bincount(pidx, weights=(cor[(model, "TT", l)].astype(float) - cor[(model, "D", l)].astype(float)),
                        minlength=P)
        obs = abs(d.sum())
        cnt = 0
        for _ in range(N_FLIPS // FLIP_CHUNK):
            s = rng.choice([-1.0, 1.0], size=(FLIP_CHUNK, P))
            cnt += int((np.abs(s @ d) >= obs - 1e-9).sum())
        pv[l] = (cnt + 1) / (N_FLIPS + 1)
    langs = list(NON_EN)
    adj = dict(zip(langs, holm([pv[l] for l in langs])))
    return pv, adj


# ------------------------------------------------------------------ GEE
def gee_models(pidx, cor, tt_models):
    """Logistic GEE (exchangeable within passage) per model and tier; OR of TT vs D."""
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    rows_out, text = [], []
    for m in tt_models:
        for t in ["H", "M", "L", "ALL"]:
            ls = TIERS[t]
            frames = []
            for l in ls:
                for c in ["D", "TT"]:
                    frames.append(pd.DataFrame(dict(correct=cor[(m, c, l)].astype(int),
                                                    cond=c, lang=l, pid=pidx)))
            df = pd.concat(frames, ignore_index=True)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = smf.gee("correct ~ C(cond, Treatment('D')) + C(lang)", groups="pid", data=df,
                              family=sm.families.Binomial(),
                              cov_struct=sm.cov_struct.Exchangeable()).fit()
            name = [n for n in fit.params.index if n.startswith("C(cond")][0]
            ci = fit.conf_int().loc[name]
            rows_out.append(dict(model=m, tier=t, OR=float(np.exp(fit.params[name])),
                                 lo=float(np.exp(ci[0])), hi=float(np.exp(ci[1])),
                                 p=float(fit.pvalues[name]), n_obs=len(df)))
            text.append(f"### {m} | tier {t}\n{fit.summary().as_text()}\n")
    return pd.DataFrame(rows_out), "\n".join(text)


# ------------------------------------------------------------------ letter diagnostics
def letter_diagnostics(bs, cor, D, tt_models):
    """Delta by gold letter and letter-balanced accuracy (mean over the four gold letters)."""
    rows = []
    W = bs.W
    for m in tt_models:
        for t in ["H", "M", "L", "ALL"]:
            ls = TIERS[t]
            pt_acc = {c: {} for c in ["D", "TT"]}
            boot_by_letter = {c: {} for c in ["D", "TT"]}
            for c in ["D", "TT"]:
                for g in range(4):
                    per_lang = []
                    num = np.zeros(len(W)); den = np.zeros(len(W))
                    for l in ls:
                        gold = D[(m, c, l)]["gold"]
                        cc = cor[(m, c, l)]
                        sel = gold == g
                        num += W @ np.bincount(bs.pidx, weights=(cc & sel).astype(float), minlength=bs.P)
                        den += W @ np.bincount(bs.pidx, weights=sel.astype(float), minlength=bs.P)
                        per_lang.append(((cc & sel).sum() / max(sel.sum(), 1)) * 100)
                    pt_acc[c][g] = float(np.mean(per_lang))
                    boot_by_letter[c][g] = num / den * 100
            bal_pt = {c: float(np.mean([pt_acc[c][g] for g in range(4)])) for c in ["D", "TT"]}
            bal_bs = {c: np.mean([boot_by_letter[c][g] for g in range(4)], axis=0) for c in ["D", "TT"]}
            for g in range(4):
                bs_d = boot_by_letter["TT"][g] - boot_by_letter["D"][g]
                s = bs.summ(pt_acc["TT"][g] - pt_acc["D"][g], bs_d)
                rows.append(dict(model=m, tier=t, letter=LETTERS[g], acc_D=pt_acc["D"][g],
                                 acc_TT=pt_acc["TT"][g], delta=s["pt"], delta_lo=s["lo"], delta_hi=s["hi"]))
            s = bs.summ(bal_pt["TT"] - bal_pt["D"], bal_bs["TT"] - bal_bs["D"])
            rows.append(dict(model=m, tier=t, letter="BALANCED", acc_D=bal_pt["D"], acc_TT=bal_pt["TT"],
                             delta=s["pt"], delta_lo=s["lo"], delta_hi=s["hi"]))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ main
def main():
    argparse.ArgumentParser().parse_args()
    ids, pidx, D = load_panel(conds=("D", "TT"))
    N, P = len(ids), int(pidx.max() + 1)

    cor = {k: (v["lp"].argmax(1) == v["gold"]) for k, v in D.items()}
    # label-free prior correction: subtract each letter's mean log-probability
    # (within language and condition), then take the arg-max again
    adj_cor = {}
    for k, v in D.items():
        adj = v["lp"] - v["lp"].mean(0, keepdims=True)
        adj_cor[k] = adj.argmax(1) == v["gold"]

    models = [m for m in PAPER_MODELS if (m, "D", "eng_Latn") in D]
    tt_models = [m for m in PAPER_TT_MODELS
                 if all((m, "D", l) in D and (m, "TT", l) in D for l in NON_EN)]
    missing = [m for m in PAPER_TT_MODELS if m not in tt_models]
    if missing:
        print("note: TT logs missing for", missing, "- paired analyses skipped for them")
    if not models:
        raise SystemExit("no D logs found for the paper's models")

    bs = PassageBootstrap(pidx)

    # ---------------- sign-flip tests + per-language paired table
    flips, holm_adj = {}, {}
    for m in tt_models:
        flips[m], holm_adj[m] = signflip_tests(ids, pidx, cor, m)

    per_lang = []
    for m in tt_models:
        en_acc = float(cor[(m, "D", "eng_Latn")].mean() * 100)
        for l in NON_EN:
            d_ = bs.single(cor[(m, "D", l)].astype(float))
            t_ = bs.single(cor[(m, "TT", l)].astype(float))
            diff = bs.single(cor[(m, "TT", l)].astype(float) - cor[(m, "D", l)].astype(float))
            adj_d = bs.single(adj_cor[(m, "D", l)].astype(float))
            adj_t = bs.single(adj_cor[(m, "TT", l)].astype(float))
            adj_diff = bs.single(adj_cor[(m, "TT", l)].astype(float) - adj_cor[(m, "D", l)].astype(float))
            per_lang.append(dict(model=m, lang=l, tier=LANGS[l],
                                 acc_D=d_["pt"], D_lo=d_["lo"], D_hi=d_["hi"],
                                 acc_TT=t_["pt"], TT_lo=t_["lo"], TT_hi=t_["hi"],
                                 diff=diff["pt"], diff_lo=diff["lo"], diff_hi=diff["hi"],
                                 adj_acc_D=adj_d["pt"], adj_acc_TT=adj_t["pt"],
                                 adj_diff=adj_diff["pt"], adj_diff_lo=adj_diff["lo"], adj_diff_hi=adj_diff["hi"],
                                 acc_EN=en_acc, translation_loss=en_acc - t_["pt"],
                                 direct_gap=en_acc - d_["pt"],
                                 signflip_p=flips[m][l], signflip_p_holm=holm_adj[m][l],
                                 sig_holm=holm_adj[m][l] < 0.05,
                                 sig_holm_TT_better=(holm_adj[m][l] < 0.05) and (t_["pt"] > d_["pt"]),
                                 sig_holm_D_better=(holm_adj[m][l] < 0.05) and (t_["pt"] < d_["pt"])))
    per_lang = pd.DataFrame(per_lang)

    # ---------------- tier table (H, M, L, ALL) with flips
    tier_rows = []
    for m in tt_models:
        en = cor[(m, "D", "eng_Latn")].astype(float)
        for t in ["H", "M", "L", "ALL"]:
            ls = TIERS[t]
            d_vecs = {l: cor[(m, "D", l)].astype(float) for l in ls}
            t_vecs = {l: cor[(m, "TT", l)].astype(float) for l in ls}
            diff_vecs = {l: cor[(m, "TT", l)].astype(float) - cor[(m, "D", l)].astype(float) for l in ls}
            adj_d_vecs = {l: adj_cor[(m, "D", l)].astype(float) for l in ls}
            adj_t_vecs = {l: adj_cor[(m, "TT", l)].astype(float) for l in ls}
            adj_diff_vecs = {l: adj_cor[(m, "TT", l)].astype(float) - adj_cor[(m, "D", l)].astype(float) for l in ls}
            d_ = bs.macro(d_vecs); t_ = bs.macro(t_vecs); delta = bs.macro(diff_vecs)
            adj_d = bs.macro(adj_d_vecs); adj_t = bs.macro(adj_t_vecs); adj_delta = bs.macro(adj_diff_vecs)
            loss = bs.summ(float(np.mean(en) * 100) - t_["pt"],
                           bs.boot_acc(en) - bs.macro_boot(t_vecs))
            deficit = bs.summ(float(np.mean(en) * 100) - d_["pt"],
                              bs.boot_acc(en) - bs.macro_boot(d_vecs))
            fx = rg = bc = bw = 0
            for l in ls:
                cd, ct = cor[(m, "D", l)], cor[(m, "TT", l)]
                fx += int((ct & ~cd).sum()); rg += int((~ct & cd).sum())
                bc += int((ct & cd).sum()); bw += int((~ct & ~cd).sum())
            tier_rows.append(dict(model=m, tier=t, acc_D=d_["pt"], D_lo=d_["lo"], D_hi=d_["hi"],
                                  acc_TT=t_["pt"], TT_lo=t_["lo"], TT_hi=t_["hi"],
                                  delta=delta["pt"], delta_lo=delta["lo"], delta_hi=delta["hi"],
                                  adj_acc_D=adj_d["pt"], adj_acc_TT=adj_t["pt"],
                                  adj_delta=adj_delta["pt"], adj_delta_lo=adj_delta["lo"], adj_delta_hi=adj_delta["hi"],
                                  acc_EN=float(np.mean(en) * 100),
                                  reading_deficit=deficit["pt"], deficit_lo=deficit["lo"], deficit_hi=deficit["hi"],
                                  translation_loss=loss["pt"], loss_lo=loss["lo"], loss_hi=loss["hi"],
                                  fix=fx, reg=rg, both_ok=bc, both_wrong=bw, n=fx + rg + bc + bw))
    tier_df = pd.DataFrame(tier_rows)

    # ---------------- GEE
    gee_df, gee_text = gee_models(pidx, cor, tt_models)
    (OUT / "gee_summary.txt").write_text(gee_text)

    # ---------------- letter-position diagnostics
    letter_df = letter_diagnostics(bs, cor, D, tt_models)

    # ---------------- tier sensitivity: Bengali -> mid
    sens_rows = []
    alt = {"H": TIERS["H"], "M": TIERS["M"] + ["ben_Beng"],
           "L": [l for l in TIERS["L"] if l != "ben_Beng"]}
    for m in tt_models:
        for t, ls in alt.items():
            vecs = {l: cor[(m, "TT", l)].astype(float) - cor[(m, "D", l)].astype(float) for l in ls}
            s = bs.macro(vecs)
            sens_rows.append(dict(model=m, tier=t, langs=",".join(ls), delta=s["pt"],
                                  delta_lo=s["lo"], delta_hi=s["hi"]))
    sens_df = pd.DataFrame(sens_rows)

    # ---------------- direct profile of all paper models
    prof = []
    for m in models:
        en = float(cor[(m, "D", "eng_Latn")].mean() * 100)
        row = dict(model=m, EN=en)
        for t in ["H", "M", "L", "ALL"]:
            d_vecs = {l: cor[(m, "D", l)].astype(float) for l in TIERS[t]}
            s = bs.macro(d_vecs)
            row[f"D_{t}"] = s["pt"]; row[f"D_{t}_lo"] = s["lo"]; row[f"D_{t}_hi"] = s["hi"]
            row[f"deficit_{t}"] = en - s["pt"]
        preds = np.concatenate([D[(m, "D", l)]["lp"].argmax(1) for l in TIERS["L"]])
        counts = np.bincount(preds, minlength=4) / len(preds) * 100
        top = int(np.argmax(counts))
        row["top_pred_letter_L"] = LETTERS[top]; row["top_pred_share_L"] = float(counts[top])
        prof.append(row)
    prof_df = pd.DataFrame(prof)

    # ---------------- benefit decomposition: Delta = reading deficit - translation loss
    dec_rows = []
    for m in tt_models:
        en = float(cor[(m, "D", "eng_Latn")].mean() * 100)
        for l in NON_EN:
            dpt = float(cor[(m, "D", l)].mean() * 100)
            tpt = float(cor[(m, "TT", l)].mean() * 100)
            dec_rows.append(dict(model=m, lang=l, tier=LANGS[l], acc_D=dpt, acc_TT=tpt,
                                 deficit=en - dpt, loss=en - tpt, delta=tpt - dpt))
    dec_df = pd.DataFrame(dec_rows)
    corr_rows = []
    r_all = sstats.spearmanr(dec_df["acc_D"], dec_df["delta"])
    corr_rows.append(dict(scope="all_22_pairs", rho=float(r_all.statistic), p=float(r_all.pvalue), n=len(dec_df)))
    for m in tt_models:
        sub = dec_df[dec_df.model == m]
        r = sstats.spearmanr(sub["acc_D"], sub["delta"])
        corr_rows.append(dict(scope=m, rho=float(r.statistic), p=float(r.pvalue), n=len(sub)))
    corr_df = pd.DataFrame(corr_rows)

    # split-half check: direct accuracy on a random half of passages vs Delta on the other half
    rng2 = np.random.default_rng(7)
    sh = []
    for _ in range(200):
        half = rng2.random(P) < 0.5
        mA, mB = half[pidx], ~half[pidx]
        dh, dl = [], []
        for m in tt_models:
            for l in NON_EN:
                cd, ct = cor[(m, "D", l)], cor[(m, "TT", l)]
                dh.append(cd[mA].mean())
                dl.append(ct[mB].mean() - cd[mB].mean())
        sh.append(sstats.spearmanr(dh, dl).statistic)
    split_df = pd.DataFrame([dict(n_splits=200, rho_mean=float(np.mean(sh)), rho_sd=float(np.std(sh)))])

    # ---------------- scored tokens per item (from batch logs) and ratio to English
    tok_rows = []
    for m in models:
        en_tok = D[(m, "D", "eng_Latn")]["tok"]
        for l in LANGS:
            for c in ["D", "TT"]:
                if (m, c, l) in D:
                    tk = D[(m, c, l)]["tok"]
                    tok_rows.append(dict(model=m, cond=c, lang=l, tokens_per_item=tk,
                                         ratio_vs_EN=(tk / en_tok) if en_tok else np.nan))
    tok_df = pd.DataFrame(tok_rows)

    # ---------------- predicted-letter distribution (letter-bias diagnostic)
    ld_rows = []
    for m in models:
        for c in ["D", "TT"]:
            for t in ["H", "M", "L", "ALL"]:
                if not all((m, c, l) in D for l in TIERS[t]):
                    continue
                preds = np.concatenate([D[(m, c, l)]["lp"].argmax(1) for l in TIERS[t]])
                share = np.bincount(preds, minlength=4) / len(preds) * 100
                ld_rows.append(dict(model=m, cond=c, tier=t,
                                    **{f"pred_{LETTERS[i]}": float(share[i]) for i in range(4)},
                                    top_letter=LETTERS[int(np.argmax(share))], top_share=float(share.max())))
    ld_df = pd.DataFrame(ld_rows)

    # ------------------------------------------------------------------ write outputs
    per_lang.to_csv(OUT / "per_language_D_vs_TT.csv", index=False)
    tier_df.to_csv(OUT / "tier_D_vs_TT.csv", index=False)
    sf = per_lang[["model", "lang", "signflip_p", "signflip_p_holm", "sig_holm_TT_better", "sig_holm_D_better"]]
    sf.to_csv(OUT / "signflip_holm.csv", index=False)
    gee_df.to_csv(OUT / "gee_odds_ratios.csv", index=False)
    letter_df.to_csv(OUT / "letter_diagnostics.csv", index=False)
    sens_df.to_csv(OUT / "tier_sensitivity_bengali_mid.csv", index=False)
    prof_df.to_csv(OUT / "direct_profile.csv", index=False)
    dec_df.to_csv(OUT / "decomposition.csv", index=False)
    corr_df.to_csv(OUT / "spearman_correlations.csv", index=False)
    split_df.to_csv(OUT / "split_half_spearman.csv", index=False)
    tok_df.to_csv(OUT / "tokens_per_item.csv", index=False)
    ld_df.to_csv(OUT / "letter_prediction_distribution.csv", index=False)

    pd.set_option("display.width", 220)
    print(f"data: {N} items, {P} passages, models with D: {models}, TT models: {tt_models}\n")
    print("=== per-language paired D vs TT (passage-cluster bootstrap, 95% CI) ===")
    print(per_lang[["model", "lang", "tier", "acc_D", "acc_TT", "diff", "diff_lo", "diff_hi",
                    "translation_loss", "signflip_p_holm", "sig_holm_TT_better",
                    "sig_holm_D_better"]].round(3).to_string(index=False))
    print("\n=== tier summary ===")
    print(tier_df[["model", "tier", "acc_D", "acc_TT", "delta", "delta_lo", "delta_hi",
                   "adj_delta", "reading_deficit", "translation_loss", "fix", "reg"]].round(3).to_string(index=False))
    print("\n=== GEE odds ratio, TT vs D (clustered by passage) ===")
    print(gee_df.round(3).to_string(index=False))
    print("\n=== letter-position diagnostics ===")
    print(letter_df.round(2).to_string(index=False))
    print("\n=== tier sensitivity: Bengali -> mid ===")
    print(sens_df.round(2).to_string(index=False))
    print("\n=== direct profile (all models) ===")
    print(prof_df[["model", "EN", "D_H", "D_M", "D_L", "D_ALL", "top_pred_letter_L",
                   "top_pred_share_L"]].round(2).to_string(index=False))
    print("\n=== benefit decomposition: Spearman(direct accuracy, Delta) ===")
    print(corr_df.round(3).to_string(index=False))
    print("passage split-half check:", split_df.round(3).to_dict("records"))
    print("\n=== predicted-letter distribution by tier ===")
    print(ld_df.round(1).to_string(index=False))
    print("\nwrote CSVs and gee_summary.txt to", OUT)


if __name__ == "__main__":
    main()

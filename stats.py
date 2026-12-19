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
import json
import warnings
import numpy as np
import pandas as pd
from scipy import stats as sstats

from config import OUT, CACHE, LANGS, TIERS, NON_EN, PAPER_MODELS, PAPER_TT_MODELS, MODELS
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


def signflip_tests(ids, pidx, cor, model, n_flips=N_FLIPS, seed=FLIP_SEED, chunk=FLIP_CHUNK):
    """Passage-level sign-flip test of TT vs D per language, Holm over the 11 languages.

    Statistic: |sum_p sum_{i in p} (correct_TT - correct_D)|; signs are flipped at the
    passage level (10^5 draws by default). Each draw is two-sided; p = (count + 1) /
    (n_flips + 1). The RNG stream is shared sequentially across languages, exactly as
    in the reference analysis. Holm adjustment is applied over the 11 non-English
    languages of each model.
    """
    P = int(pidx.max() + 1)
    rng = np.random.default_rng(seed)
    pv = {}
    for l in NON_EN:
        d = np.bincount(pidx, weights=(cor[(model, "TT", l)].astype(float) - cor[(model, "D", l)].astype(float)),
                        minlength=P)
        obs = abs(d.sum())
        cnt = 0
        done = 0
        while done < n_flips:
            m = min(chunk, n_flips - done)
            s = rng.choice([-1.0, 1.0], size=(m, P))
            cnt += int((np.abs(s @ d) >= obs - 1e-9).sum())
            done += m
        pv[l] = (cnt + 1) / (n_flips + 1)
    langs = list(NON_EN)
    adj = dict(zip(langs, holm([pv[l] for l in langs])))
    return pv, adj


def prior_corrected_correct(lp, gold):
    """Label-free prior correction: subtract each letter's mean log-probability
    within the given language/condition, then predict argmax and score vs gold."""
    lp = np.asarray(lp, float)
    gold = np.asarray(gold, int)
    adj = lp - lp.mean(0, keepdims=True)
    return adj.argmax(1) == gold


def tie_diagnostics(D, models, conds=("D", "TT")):
    """Exact top-2 ties and sensitivity of direct macro accuracy to the tie rule.

    score.py keeps the four log-probabilities; predictions use argmax, so exact top-2
    ties go to the earlier letter. The opposite rule takes the later tied letter:
    pred_second = 3 - argmax(reversed lp). Returns one row for the overall panel and
    one row per model (direct macro accuracy over the 11 non-English languages).
    """
    total_rows = total_ties = 0
    model_rows = []
    for m in models:
        rows_m = ties_m = ties_D = ties_TT = 0
        for c in conds:
            for l in LANGS:
                if (m, c, l) not in D:
                    continue
                lp = D[(m, c, l)]["lp"]
                s = np.sort(lp, axis=1)
                t = int(np.sum(s[:, -1] == s[:, -2]))
                rows_m += len(lp); ties_m += t
                if c == "D":
                    ties_D += t
                elif c == "TT":
                    ties_TT += t
        mf = ms = np.nan
        first_acc, second_acc = [], []
        for l in NON_EN:
            if (m, "D", l) not in D:
                continue
            lp = D[(m, "D", l)]["lp"]
            gold = D[(m, "D", l)]["gold"]
            pred_first = lp.argmax(1)                       # earlier letter on ties
            pred_second = 3 - lp[:, ::-1].argmax(1)          # later letter on ties
            first_acc.append(float((pred_first == gold).mean() * 100))
            second_acc.append(float((pred_second == gold).mean() * 100))
        if first_acc:
            mf, ms = float(np.mean(first_acc)), float(np.mean(second_acc))
        total_rows += rows_m; total_ties += ties_m
        model_rows.append(dict(scope=m, rows=rows_m, ties=ties_m,
                               ties_D=ties_D, ties_TT=ties_TT,
                               ties_share_pct=100.0 * ties_m / rows_m if rows_m else np.nan,
                               direct_macro_first=mf, direct_macro_second=ms,
                               direct_macro_delta_pts=ms - mf if np.isfinite(mf) else np.nan))
    overall = dict(scope="overall", rows=total_rows, ties=total_ties,
                   ties_D=int(sum(r["ties_D"] for r in model_rows)),
                   ties_TT=int(sum(r["ties_TT"] for r in model_rows)),
                   ties_share_pct=100.0 * total_ties / total_rows if total_rows else np.nan,
                   direct_macro_first=np.nan, direct_macro_second=np.nan,
                   direct_macro_delta_pts=np.nan)
    return pd.DataFrame([overall] + model_rows)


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
        adj_cor[k] = prior_corrected_correct(v["lp"], v["gold"])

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
                                 near_chance_D=bool(d_["lo"] <= 25.0 <= d_["hi"]),
                                 near_chance_TT=bool(t_["lo"] <= 25.0 <= t_["hi"]),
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
                                  sig_ci95_excl0=bool(delta["lo"] > 0 or delta["hi"] < 0),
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
    direct_lang_rows = []
    for m in models:
        en = float(cor[(m, "D", "eng_Latn")].mean() * 100)
        row = dict(model=m, EN=en)
        for t in ["H", "M", "L", "ALL"]:
            d_vecs = {l: cor[(m, "D", l)].astype(float) for l in TIERS[t]}
            s = bs.macro(d_vecs)
            row[f"D_{t}"] = s["pt"]; row[f"D_{t}_lo"] = s["lo"]; row[f"D_{t}_hi"] = s["hi"]
            row[f"deficit_{t}"] = en - s["pt"]
        for l in LANGS:
            if (m, "D", l) not in D:
                continue
            s = bs.single(cor[(m, "D", l)].astype(float))
            direct_lang_rows.append(dict(
                model=m, lang=l, tier=LANGS[l], acc_D=s["pt"], D_lo=s["lo"], D_hi=s["hi"],
                near_chance_D=bool(s["lo"] <= 25.0 <= s["hi"]),
                acc_EN=en, deficit=en - s["pt"]))
        preds = np.concatenate([D[(m, "D", l)]["lp"].argmax(1) for l in TIERS["L"]])
        counts = np.bincount(preds, minlength=4) / len(preds) * 100
        top = int(np.argmax(counts))
        row["top_pred_letter_L"] = LETTERS[top]; row["top_pred_share_L"] = float(counts[top])
        prof.append(row)
    prof_df = pd.DataFrame(prof)
    direct_lang_df = pd.DataFrame(direct_lang_rows)

    # ---------------- gold letter distribution (identical across parallel languages)
    ref_key = next(((m, c, l) for m in models for c in ["D", "TT"] for l in ["eng_Latn"]
                    if (m, c, l) in D), None)
    if ref_key is not None:
        gold = D[ref_key]["gold"]
        counts = np.bincount(gold, minlength=4)
        gold_df = pd.DataFrame([dict(letter=LETTERS[g], n=int(counts[g]),
                                     share_pct=float(counts[g] / len(gold) * 100),
                                     is_max=bool(counts[g] == counts.max()))
                                for g in range(4)])
    else:
        gold_df = pd.DataFrame(columns=["letter", "n", "share_pct", "is_max"])

    # ---------------- Moroccan Arabic dialect analysis
    dia_rows = []
    for m in models:
        if (m, "D", "arb_Arab") not in D or (m, "D", "ary_Arab") not in D:
            continue
        darb, dary = cor[(m, "D", "arb_Arab")].astype(float), cor[(m, "D", "ary_Arab")].astype(float)
        en_pt = float(cor[(m, "D", "eng_Latn")].mean() * 100) if (m, "D", "eng_Latn") in D else np.nan
        gap = bs.summ(float(darb.mean() * 100 - dary.mean() * 100),
                      bs.boot_acc(darb) - bs.boot_acc(dary))
        row = dict(model=m, D_arb=float(darb.mean() * 100), D_ary=float(dary.mean() * 100),
                   D_arb_minus_ary=gap["pt"], gap_lo=gap["lo"], gap_hi=gap["hi"],
                   acc_EN=en_pt)
        if (m, "TT", "arb_Arab") in D and (m, "TT", "ary_Arab") in D:
            tarb = cor[(m, "TT", "arb_Arab")].astype(float)
            tary = cor[(m, "TT", "ary_Arab")].astype(float)
            tgap = bs.summ(float(tarb.mean() * 100 - tary.mean() * 100),
                           bs.boot_acc(tarb) - bs.boot_acc(tary))
            row.update(TT_arb=float(tarb.mean() * 100), TT_ary=float(tary.mean() * 100),
                       TT_arb_minus_ary=tgap["pt"], TT_gap_lo=tgap["lo"], TT_gap_hi=tgap["hi"],
                       translation_loss_arb=en_pt - float(tarb.mean() * 100),
                       translation_loss_ary=en_pt - float(tary.mean() * 100))
        dia_rows.append(row)
    dia_df = pd.DataFrame(dia_rows)
    if len(dia_df):
        dia_df["is_best_ary_D"] = dia_df["D_ary"] == dia_df["D_ary"].max()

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
    cost_lang_rows = []
    for m in models:
        en_tok = D[(m, "D", "eng_Latn")]["tok"]
        for l in LANGS:
            for c in ["D", "TT"]:
                if (m, c, l) in D:
                    tk = D[(m, c, l)]["tok"]
                    tok_rows.append(dict(model=m, cond=c, lang=l, tokens_per_item=tk,
                                         ratio_vs_EN=(tk / en_tok) if en_tok else np.nan))
        for l in LANGS:
            if (m, "D", l) not in D:
                continue
            tD = D[(m, "D", l)]["tok"]
            row = dict(model=m, lang=l, tier=LANGS[l], tok_D=tD,
                       ratio_D_vs_EN=(tD / en_tok) if en_tok else np.nan)
            if (m, "TT", l) in D:
                tT = D[(m, "TT", l)]["tok"]
                row.update(tok_TT=tT, tokens_saved_TT_vs_D=tD - tT,
                           alwaysTT_cheaper_if_c_lt=tD - tT,
                           ratio_TT_vs_EN=(tT / en_tok) if en_tok else np.nan)
            cost_lang_rows.append(row)
        if all((m, "D", l) in D for l in NON_EN):
            row = dict(model=m, lang="__macro__", tier="ALL",
                       tok_D=float(np.mean([D[(m, "D", l)]["tok"] for l in NON_EN])),
                       ratio_D_vs_EN=float(np.mean([D[(m, "D", l)]["tok"] / en_tok for l in NON_EN]))
                       if en_tok else np.nan)
            if all((m, "TT", l) in D for l in NON_EN):
                tT = np.array([D[(m, "TT", l)]["tok"] for l in NON_EN])
                row.update(tok_TT=float(np.mean(tT)),
                           tokens_saved_TT_vs_D=row["tok_D"] - float(np.mean(tT)),
                           alwaysTT_cheaper_if_c_lt=row["tok_D"] - float(np.mean(tT)),
                           ratio_TT_vs_EN=float(np.mean(tT / en_tok)) if en_tok else np.nan)
            cost_lang_rows.append(row)
    tok_df = pd.DataFrame(tok_rows)
    cost_lang_df = pd.DataFrame(cost_lang_rows)

    # ---------------- runtime / throughput logs and tie diagnostics
    rt_rows = []
    for m in models:
        for c in ["D", "TT"]:
            for l in LANGS:
                if (m, c, l) not in D:
                    continue
                tok_i, ms_i = D[(m, c, l)]["tok"], D[(m, c, l)]["msitem"]
                rt_rows.append(dict(model=m, cond=c, lang=l, tokens_per_item=tok_i,
                                    ms_per_item=ms_i,
                                    tok_per_sec=(tok_i / (ms_i / 1000.0))
                                    if (np.isfinite(ms_i) and ms_i > 0) else np.nan))
    rt_df = pd.DataFrame(rt_rows)
    rt_sum_rows = []
    if len(rt_df):
        for (m, c), g in rt_df.dropna(subset=["tok_per_sec"]).groupby(["model", "cond"]):
            rt_sum_rows.append(dict(model=m, cond=c, n_runs=len(g),
                                    tps_min=float(g["tok_per_sec"].min()),
                                    tps_max=float(g["tok_per_sec"].max()),
                                    tps_max_over_min=float(g["tok_per_sec"].max() / g["tok_per_sec"].min())
                                    if g["tok_per_sec"].min() > 0 else np.nan))
    rt_sum_df = pd.DataFrame(rt_sum_rows)
    tie_df = tie_diagnostics(D, models)

    nllb_rows = []
    tt_dir = CACHE / "tt"
    if tt_dir.exists():
        for p in sorted(tt_dir.glob("*.time.json")):
            try:
                t = json.load(open(p, encoding="utf-8"))
            except Exception:
                continue
            lang = p.name[:-len(".time.json")]
            n = t.get("n", 0)
            sec = t.get("sec", np.nan)
            nllb_rows.append(dict(lang=lang, sec=sec, n=n,
                                  ms_per_item=(1000.0 * sec / n) if n else np.nan))
    nllb_df = pd.DataFrame(nllb_rows)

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
    direct_lang_df.to_csv(OUT / "direct_per_language.csv", index=False)
    gold_df.to_csv(OUT / "gold_letter_distribution.csv", index=False)
    dia_df.to_csv(OUT / "dialect_moroccan_arabic.csv", index=False)
    cost_lang_df.to_csv(OUT / "cost_by_language.csv", index=False)
    rt_df.to_csv(OUT / "runtime_logs.csv", index=False)
    rt_sum_df.to_csv(OUT / "runtime_throughput_summary.csv", index=False)
    tie_df.to_csv(OUT / "tie_diagnostics.csv", index=False)
    if len(nllb_df):
        nllb_df.to_csv(OUT / "nllb_timing_recorded.csv", index=False)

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
    print("\n=== top-2 ties (first-letter vs later-letter rule) ===")
    print(tie_df.round(3).to_string(index=False))
    if len(dia_df):
        print("\n=== Moroccan Arabic dialect gap ===")
        print(dia_df.round(2).to_string(index=False))
    if len(rt_sum_df):
        print("\n=== logged runtime throughput (per model/condition) ===")
        print(rt_sum_df.round(2).to_string(index=False))
    if len(nllb_df):
        print("\n=== recorded aggregate NLLB translation times (not used in cost results) ===")
        print(nllb_df.round(1).to_string(index=False))
    print("\nwrote CSVs and gee_summary.txt to", OUT)


if __name__ == "__main__":
    main()

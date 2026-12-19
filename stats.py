"""Statistics. Questions share passages (488 passages / 900 questions), so everything is clustered by passage.
  * accuracy and paired differences: cluster (passage) bootstrap CIs      <- primary
  * McNemar exact test on discordant pairs (+Holm)                        <- secondary, anti-conservative
  * GEE logistic regression, clustered on passage                          <- population-averaged stand-in for a GLMM
    (for a true mixed model with random intercepts for passage AND language use glmer: see README)
  python stats.py
"""
import argparse
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from config import OUT, LANGS, MODELS
from common import load_results

B = 2000


def cluster_boot(pid, series, B=B, seed=0):
    """series: dict name -> 0/1 array aligned with pid. Returns dict name -> (point, lo, hi) and 'diff' CIs
    computed on the SAME resamples (paired)."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(pid, return_inverse=True)
    P = len(uniq)
    n = np.bincount(inv, minlength=P).astype(float)
    sums = {k: np.bincount(inv, weights=v.astype(float), minlength=P) for k, v in series.items()}
    idx = rng.integers(0, P, size=(B, P))
    den = n[idx].sum(1)
    boot = {k: s[idx].sum(1) / den for k, s in sums.items()}
    out = {}
    for k, v in series.items():
        out[k] = (v.mean(), *np.percentile(boot[k], [2.5, 97.5]))
    return out, boot


def mcnemar_exact(a, b):
    b01 = int(((a == 0) & (b == 1)).sum()); b10 = int(((a == 1) & (b == 0)).sum())
    n = b01 + b10
    p = 1.0 if n == 0 else binomtest(b01, n, 0.5).pvalue
    return b01, b10, p


def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p)
    adj = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def paired_table(df):
    rows = []
    for model in sorted(df.model.unique()):
        en = df[(df.model == model) & (df.cond == "D") & (df.lang == "eng_Latn")]
        for lang in [l for l in LANGS if l != "eng_Latn"]:
            d = df[(df.model == model) & (df.cond == "D") & (df.lang == lang)].set_index("id")
            t = df[(df.model == model) & (df.cond == "TT") & (df.lang == lang)].set_index("id")
            ids = d.index.intersection(t.index)
            if len(ids) < 900:
                continue
            d, t = d.loc[ids], t.loc[ids]
            ci, boot = cluster_boot(d.pid.values, {"D": d.correct.values, "TT": t.correct.values})
            diff = boot["TT"] - boot["D"]
            lo, hi = np.percentile(diff, [2.5, 97.5])
            b01, b10, p = mcnemar_exact(d.correct.values, t.correct.values)
            en_acc = en.correct.mean() if len(en) else np.nan
            rows.append(dict(model=model, lang=lang, tier=LANGS[lang],
                             acc_D=ci["D"][0], D_lo=ci["D"][1], D_hi=ci["D"][2],
                             acc_TT=ci["TT"][0], TT_lo=ci["TT"][1], TT_hi=ci["TT"][2],
                             diff=ci["TT"][0] - ci["D"][0], diff_lo=lo, diff_hi=hi,
                             wrong_to_right=b01, right_to_wrong=b10, mcnemar_p=p,
                             acc_EN=en_acc, translation_loss=en_acc - ci["TT"][0],
                             direct_gap=en_acc - ci["D"][0]))
    out = pd.DataFrame(rows)
    if len(out):
        out["mcnemar_p_holm"] = holm(out.mcnemar_p.values)
        out["TT_significantly_better"] = out.diff_lo > 0
        out["D_significantly_better"] = out.diff_hi < 0
    return out


def option_bias(df):
    """Letter-bias check: accuracy and predicted-letter distribution, original vs shuffled options."""
    rows = []
    sh = df[df.cond.str.endswith("-shuf")]
    for (model, cond, lang), g in sh.groupby(["model", "cond", "lang"]):
        base = df[(df.model == model) & (df.cond == cond.replace("-shuf", "")) & (df.lang == lang)]
        if len(base):
            rows.append(dict(model=model, cond=cond, lang=lang, acc_orig=base.correct.mean(),
                             acc_shuf=g.correct.mean(), delta=g.correct.mean() - base.correct.mean()))
    return pd.DataFrame(rows)


def gee_model(df):
    try:
        import statsmodels.api as sm
        import statsmodels.formula.api as smf
    except ImportError:
        print("statsmodels not installed: pip install statsmodels"); return None
    d = df[(df.cond.isin(["D", "TT"])) & (df.lang != "eng_Latn")].copy()
    d["log_params"] = d.model.map(lambda m: np.log(MODELS[m]["params_b"]))
    d["tt"] = (d.cond == "TT").astype(int)
    d["tier"] = pd.Categorical(d.tier, categories=["high", "mid", "low"])
    f = "correct ~ tt * C(tier) + tt * log_params + C(model)"
    m = smf.gee(f, groups="pid", data=d, family=sm.families.Binomial(),
                cov_struct=sm.cov_struct.Exchangeable()).fit()
    return m


def main():
    argparse.ArgumentParser().parse_args()
    df = load_results()
    t = paired_table(df)
    t.to_csv(OUT / "paired_D_vs_TT.csv", index=False)
    print(t.round(3).to_string(index=False))
    ob = option_bias(df)
    if len(ob):
        ob.to_csv(OUT / "option_bias.csv", index=False); print(ob.round(3).to_string(index=False))
    m = gee_model(df)
    if m is not None:
        txt = m.summary().as_text(); (OUT / "gee_summary.txt").write_text(txt); print(txt)


if __name__ == "__main__":
    main()

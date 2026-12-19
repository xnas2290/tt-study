"""Router ablation: translate only when the direct-pass margin (top1 - top2 log-prob) is below tau.

tau is chosen leave-one-language-out (LOLO) by maximising  acc - LAM * translation_rate  on the
other languages. Baselines: always-D, always-TT, random at the same rate, oracle, language-level router.
NOTE: the direct pass is always paid, so the router only saves *translation* (and TT scoring) cost.
  python route.py --lam 0.05
"""
import argparse, json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from config import RESULTS, OUT, CACHE, NON_EN, LANGS
from common import load_results


def pairs(df, model):
    d = df[(df.model == model) & (df.cond == "D") & (df.lang != "eng_Latn")]
    t = df[(df.model == model) & (df.cond == "TT")][["lang", "id", "correct"]]
    m = d.merge(t, on=["lang", "id"], suffixes=("_D", "_TT"))
    assert len(m) > 0, f"no paired D/TT rows for {model}"
    return m


def pick_k(margin, cD, cT, lam):
    """Best number k of lowest-margin items to translate (ties handled). Returns tau."""
    o = np.argsort(margin, kind="stable")
    mg, gain = margin[o], (cT - cD)[o].astype(float)
    n = len(mg)
    ks = np.r_[0, np.nonzero(mg[1:] > mg[:-1])[0] + 1, n]  # valid cut points
    obj = (np.r_[0, np.cumsum(gain)][ks] - lam * ks) / n
    k = ks[int(np.argmax(obj))]
    if k == 0:
        return -np.inf
    if k == n:
        return np.inf
    return 0.5 * (mg[k - 1] + mg[k])


def pick_lang_threshold(feat, accD, accT, lam):
    """Language-level router: translate whole language iff feat (mean max-prob of direct pass) < c."""
    langs = list(feat)
    vals = sorted(set(feat.values()))
    cands = [-np.inf] + [(a + b) / 2 for a, b in zip(vals[:-1], vals[1:])] + [np.inf]
    best, best_c = -1e9, np.inf
    for c in cands:
        tr = np.array([feat[l] < c for l in langs])
        acc = np.mean([accT[l] if t else accD[l] for l, t in zip(langs, tr)])
        obj = acc - lam * tr.mean()
        if obj > best + 1e-12:
            best, best_c = obj, c
    return best_c


def route_eval(m, lam=0.05, n_rand=50, seed=0):
    rng = np.random.default_rng(seed)
    langs = sorted(m.lang.unique())
    accD = {l: m[m.lang == l].correct_D.mean() for l in langs}
    accT = {l: m[m.lang == l].correct_TT.mean() for l in langs}
    feat = {l: m[m.lang == l].maxp.mean() for l in langs}
    rows, diag = [], []
    for L in langs:
        tr, te = m[m.lang != L], m[m.lang == L]
        tau = pick_k(tr.margin.values, tr.correct_D.values, tr.correct_TT.values, lam)
        go = te.margin.values < tau
        cD, cT = te.correct_D.values, te.correct_TT.values
        acc_r, rate_r = np.where(go, cT, cD).mean(), go.mean()
        rnd = np.mean([np.where(rng.random(len(te)) < rate_r, cT, cD).mean() for _ in range(n_rand)])
        others = [l for l in langs if l != L]
        c = pick_lang_threshold({l: feat[l] for l in others}, {l: accD[l] for l in others},
                                {l: accT[l] for l in others}, lam)
        lang_tr = feat[L] < c
        rows += [
            dict(lang=L, method="always_D", acc=cD.mean(), rate=0.0),
            dict(lang=L, method="always_TT", acc=cT.mean(), rate=1.0),
            dict(lang=L, method="router_margin", acc=acc_r, rate=rate_r),
            dict(lang=L, method="random_same_rate", acc=rnd, rate=rate_r),
            dict(lang=L, method="router_language", acc=accT[L] if lang_tr else accD[L], rate=float(lang_tr)),
            dict(lang=L, method="oracle", acc=np.maximum(cD, cT).mean(), rate=((cD == 0) & (cT == 1)).mean()),
        ]
        try:  # does the margin say anything about D being right? (expected ~0.5 near chance)
            auc = roc_auc_score(cD, te.margin.values)
        except ValueError:
            auc = np.nan
        diag.append(dict(lang=L, tier=LANGS[L], acc_D=accD[L], acc_TT=accT[L], auroc_margin_vs_Dcorrect=auc,
                         tau=tau))
    return pd.DataFrame(rows), pd.DataFrame(diag)


def add_cost(res, model, lat):
    """Latency per item (ms): direct pass always paid; translated items pay translation + TT scoring."""
    def t(path):
        return json.load(open(path)) if path.exists() else None
    out = []
    for r in res.itertuples():
        tD = lat.get((model, "D", r.lang)); tT = lat.get((model, "TT", r.lang))
        trn = t(CACHE / "tt" / f"{r.lang}.time.json")
        if tD is None or tT is None or trn is None:
            out.append(np.nan); continue
        mt = trn["sec"] / trn["n"] * 1000
        if r.method == "always_TT":
            out.append(mt + tT)
        elif r.method == "always_D":
            out.append(tD)
        else:
            out.append(tD + r.rate * (mt + tT))
    res = res.copy(); res["ms_per_item"] = out
    return res


def latency_table():
    lat = {}
    for p in RESULTS.glob("*/*/*.time.jsonl"):
        rows = [json.loads(l) for l in open(p)]
        n, sec = sum(r["n"] for r in rows), sum(r["sec"] for r in rows)
        lat[(p.parent.parent.name, p.parent.name, p.name.replace(".time.jsonl", ""))] = sec / n * 1000
    return lat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lam", type=float, default=0.05)
    a = ap.parse_args()
    df = load_results()
    lat = latency_table()
    allres, alldiag = [], []
    for model in sorted(df.model.unique()):
        try:
            m = pairs(df, model)
        except AssertionError as e:
            print("skip", e); continue
        res, diag = route_eval(m, a.lam)
        res = add_cost(res, model, lat)
        res.insert(0, "model", model); diag.insert(0, "model", model)
        allres.append(res); alldiag.append(diag)
    res, diag = pd.concat(allres), pd.concat(alldiag)
    res["tier"] = res.lang.map(LANGS)
    res.to_csv(OUT / f"router_by_lang_lam{a.lam}.csv", index=False)
    diag.to_csv(OUT / "margin_diagnostics.csv", index=False)
    summ = res.groupby(["model", "method"])[["acc", "rate", "ms_per_item"]].mean().round(4)
    summ_t = res.groupby(["model", "tier", "method"])[["acc", "rate"]].mean().round(4)
    summ.to_csv(OUT / f"router_summary_lam{a.lam}.csv"); summ_t.to_csv(OUT / f"router_by_tier_lam{a.lam}.csv")
    print(summ.to_string()); print(); print(diag.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

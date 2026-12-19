#!/usr/bin/env python3
"""Turn results.json into figures (PDF), LaTeX tables and a numbers.tex macro file.
Usage: python3 make_assets.py --results results.json --out ..   (writes figs/, tables/, numbers.tex)"""
import argparse, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

LANGS = ["eng_Latn", "fra_Latn", "rus_Cyrl", "zho_Hans", "arb_Arab", "hin_Deva", "tur_Latn",
         "ben_Beng", "ary_Arab", "swh_Latn", "amh_Ethi", "yor_Latn"]
NONEN = LANGS[1:]
TIER = {l: t for l, t in zip(LANGS, "EHHHMMMLLLLL")}
S = lambda l: l[:3]
MODELS = ["qwen3-1.7b", "qwen3-4b", "qwen3-8b-4bit", "llama3.2-3b", "gemma3-4b"]
MC = {"qwen3-1.7b": "Qa", "qwen3-4b": "Qb", "qwen3-8b-4bit": "Qc", "llama3.2-3b": "Lm", "gemma3-4b": "Gm"}
MN = {"qwen3-1.7b": "Qwen3-1.7B", "qwen3-4b": "Qwen3-4B", "qwen3-8b-4bit": "Qwen3-8B (4-bit)",
      "llama3.2-3b": "Llama-3.2-3B", "gemma3-4b": "Gemma-3-4B"}
TT_MODELS = ["qwen3-1.7b", "qwen3-4b"]
LAMBDAS = [0.0, 0.02, 0.05, 0.10, 0.20]
LAM0 = 0.05

# palette: first slots of the validated categorical set (blue, orange, aqua) + neutrals; markers differ too
BLUE, ORANGE, AQUA, INK, GREY, LGREY = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#d9d9d9"
TIERCOL = {"H": "#9ec5f0", "M": "#4f95e6", "L": "#1b4f94"}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 7.5, "legend.fontsize": 6.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "pdf.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GREY, "text.color": INK,
    "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "savefig.dpi": 300})


def sgn(v, d=1):
    s = f"{abs(v):.{d}f}"
    return ("+" if v >= 0 else "$-$") + s if round(v, d) != 0 else s


def msgn(v, d=2):
    """Signed number for use INSIDE math mode (no nested $...$): {-}0.84 or 0.84."""
    s = f"{abs(v):.{d}f}"
    return ("{-}" if v < 0 and round(v, d) != 0 else "") + s


def fnum(v, d=1):
    return f"{v:.{d}f}"



def overlay_passage_disjoint(r, rev):
    """Replace the margin-router numbers of results.json (LOLO, fixed threshold) by the passage-disjoint
    protocol of analysis_review.py (threshold re-selected inside every bootstrap replicate)."""
    rt, tk = r["router"], r["tokens"]
    for m in TT_MODELS:
        pdm = rev["router"][m]["pd"]
        for lam in LAMBDAS:
            e = rt[f"{m}|{lam}"]; p = pdm[str(lam)]
            e["item_lolo_fixed"] = dict(e["item"]); e["rate_item_lolo"] = e["rate_item"]
            e["item"] = dict(pt=p["acc"], lo=p["acc"], hi=p["acc"]); e["rate_item"] = p["rate"]
            e["rand"] = dict(pt=p["rand"], lo=p["rand"], hi=p["rand"])
            rates = np.array([p["per_lang_rate"][l] for l in NONEN]) / 100
            tD = np.array([tk[f"{m}|D|{l}"] for l in NONEN]); tT = np.array([tk[f"{m}|TT|{l}"] for l in NONEN])
            e["tok_item"] = float((tD + rates * tT).mean())
        n = pdm["nested"]; e = rt[f"{m}|{LAM0}"]
        e["item"] = n["acc"]; e["item_vs_TT"] = n["vsTT"]; e["item_vs_D"] = n["vsD"]; e["item_vs_rand"] = n["vsRand"]
        rates = pdm[str(LAM0)]["per_lang_rate"]
        for t in ["H", "M", "L"]:
            pe = pdm["tier"][t]; et = rt[f"{m}|tier|{t}"]
            et["item"] = dict(pt=pe["acc"], lo=pe["acc"], hi=pe["acc"]); et["rate_item"] = pe["rate"]
        r["router_info"][f"{m}|{LAM0}"]["tau"] = {"median": pdm[str(LAM0)]["tau_median"]}
    r["_review"] = rev

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--review", default=None, help="results_review.json from analysis_review.py")
    a = ap.parse_args()
    r = json.load(open(a.results))
    rev = json.load(open(a.review)) if a.review else None
    if rev:
        overlay_passage_disjoint(r, rev)
    out = a.out
    os.makedirs(f"{out}/figs", exist_ok=True); os.makedirs(f"{out}/tables", exist_ok=True)
    pl, tr, rt = r["per_lang"], r["tier"], r["router"]
    LANGN = {"fra_Latn": "Fra", "rus_Cyrl": "Rus", "zho_Hans": "Zho", "arb_Arab": "Arb", "hin_Deva": "Hin",
             "tur_Latn": "Tur", "ben_Beng": "Ben", "ary_Arab": "Ary", "swh_Latn": "Swh", "amh_Ethi": "Amh",
             "yor_Latn": "Yor", "eng_Latn": "Eng"}

    # ---------------------------------------------------------------- numbers.tex
    M = {}
    def put(name, val):
        M[name] = val
    TN = {"H": "H", "M": "M", "L": "L", "ALL": "All"}
    for m in MODELS:
        c = MC[m]
        for t in ["H", "M", "L", "ALL"]:
            e = tr[f"{m}|{t}"]; T = TN[t]
            put(f"n{c}D{T}", fnum(e["D"]["pt"])); put(f"n{c}AdjD{T}", fnum(e["adjD"]["pt"]))
            put(f"n{c}EN", fnum(e["EN"]["pt"]))
            put(f"n{c}Deficit{T}", fnum(e["deficit"]["pt"]))
            if m in TT_MODELS:
                put(f"n{c}TT{T}", fnum(e["TT"]["pt"]))
                put(f"n{c}Delta{T}", sgn(e["delta"]["pt"])); put(f"n{c}DeltaAbs{T}", fnum(abs(e["delta"]["pt"])))
                put(f"n{c}DeltaLo{T}", sgn(e["delta"]["lo"])); put(f"n{c}DeltaHi{T}", sgn(e["delta"]["hi"]))
                put(f"n{c}AdjDelta{T}", sgn(e["adjdelta"]["pt"]))
                put(f"n{c}Loss{T}", fnum(e["loss"]["pt"]))
                fl = e["flips"]
                put(f"n{c}Fix{T}", f"{fl['fix']:,}".replace(",", "{,}")); put(f"n{c}Reg{T}", f"{fl['reg']:,}".replace(",", "{,}"))
                put(f"n{c}RegShare{T}", fnum(100 * fl["reg"] / (fl["fix"] + fl["reg"]), 0))
                put(f"n{c}NItems{T}", f"{fl['n']:,}".replace(",", "{,}"))
        for l in LANGS:
            e = pl[f"{m}|{l}"]; L = LANGN[l]
            put(f"n{c}D{L}", fnum(e["D"]["pt"]))
            if "TT" in e:
                put(f"n{c}TT{L}", fnum(e["TT"]["pt"])); put(f"n{c}Delta{L}", sgn(e["delta"]["pt"]))
                put(f"n{c}DeltaLo{L}", sgn(e["delta"]["lo"])); put(f"n{c}DeltaHi{L}", sgn(e["delta"]["hi"]))
                en = pl[f"{m}|eng_Latn"]["D"]["pt"]
                put(f"n{c}Loss{L}", fnum(en - e["TT"]["pt"])); put(f"n{c}Deficit{L}", fnum(en - e["D"]["pt"]))
    for k in ["qwen3-1.7b", "qwen3-4b"]:
        pass
    sph = r["spearman_splithalf"]; put("nSplitHalf", msgn(sph["mean"], 2)); put("nSplitHalfSd", fnum(sph["sd"], 2))
    sp = r["spearman_D_vs_delta"]; put("nSpearman", msgn(sp["rho"], 2)); put("nSpearmanN", str(sp["n"]))
    # GEE
    for m in TT_MODELS:
        for t in ["H", "M", "L", "ALL"]:
            g = r["gee"][f"{m}|{t}"]; c = MC[m]; T = TN[t]
            put(f"n{c}OR{T}", fnum(g["OR"], 2)); put(f"n{c}ORlo{T}", fnum(g["lo"], 2)); put(f"n{c}ORhi{T}", fnum(g["hi"], 2))
    # routers
    for m in TT_MODELS:
        c = MC[m]; ri = rt[f"{m}|0.05"]
        put(f"n{c}RtAcc", fnum(ri["item"]["pt"])); put(f"n{c}RtLo", fnum(ri["item"]["lo"])); put(f"n{c}RtHi", fnum(ri["item"]["hi"]))
        put(f"n{c}RtRate", fnum(ri["rate_item"], 0)); put(f"n{c}RtRateCalls", fnum(100 - ri["rate_item"], 0))
        put(f"n{c}RtVsTT", sgn(ri["item_vs_TT"]["pt"])); put(f"n{c}RtVsTTlo", sgn(ri["item_vs_TT"]["lo"])); put(f"n{c}RtVsTThi", sgn(ri["item_vs_TT"]["hi"]))
        put(f"n{c}RtVsD", sgn(ri["item_vs_D"]["pt"])); put(f"n{c}RtVsDlo", sgn(ri["item_vs_D"]["lo"])); put(f"n{c}RtVsDhi", sgn(ri["item_vs_D"]["hi"]))
        put(f"n{c}RtVsRand", sgn(ri["item_vs_rand"]["pt"])); put(f"n{c}RtVsRandlo", sgn(ri["item_vs_rand"]["lo"])); put(f"n{c}RtVsRandhi", sgn(ri["item_vs_rand"]["hi"]))
        put(f"n{c}RandAcc", fnum(ri["rand"]["pt"]))
        put(f"n{c}LgAcc", fnum(ri["lang"]["pt"])); put(f"n{c}LgRate", fnum(ri["rate_lang"], 0)); put(f"n{c}LgN", str(ri["n_lang_translated"]))
        put(f"n{c}LgVsTT", sgn(ri["lang_vs_TT"]["pt"])); put(f"n{c}LgVsD", sgn(ri["lang_vs_D"]["pt"]))
        put(f"n{c}OrAcc", fnum(rt[f"{m}|oracle_all"]["pt"])); put(f"n{c}OrRate", fnum(rt[f"{m}|oracle_rate"], 0))
        put(f"n{c}HsAcc", fnum(rt[f"{m}|lang_hindsight"]["acc"])); put(f"n{c}HsRate", fnum(rt[f"{m}|lang_hindsight"]["rate"], 0)); put(f"n{c}HsN", str(len(rt[f"{m}|lang_hindsight"]["translated"])))
        put(f"n{c}StAcc", fnum(rt[f"{m}|low_tier_static"]["acc"]["pt"]))
        put(f"n{c}TokD", fnum(ri["tok_D"], 0)); put(f"n{c}TokTT", fnum(ri["tok_TT"], 0)); put(f"n{c}TokRt", fnum(ri["tok_item"], 0)); put(f"n{c}TokLg", fnum(ri["tok_lang"], 0))
        put(f"n{c}TokRtRel", fnum(100 * (ri["tok_item"] / ri["tok_D"] - 1), 0))
        for lam in LAMBDAS:
            e = rt[f"{m}|{lam}"]; k = {0.0: "ZeroZero", 0.02: "ZeroTwo", 0.05: "ZeroFive", 0.1: "OneZero", 0.2: "TwoZero"}[lam]
            put(f"n{c}Lam{k}Acc", fnum(e["item"]["pt"])); put(f"n{c}Lam{k}Rate", fnum(e["rate_item"], 0))
            put(f"n{c}Lam{k}LgAcc", fnum(e["lang"]["pt"])); put(f"n{c}Lam{k}LgN", str(e["n_lang_translated"]))
        for t in ["H", "M", "L"]:
            e = rt[f"{m}|tier|{t}"]
            put(f"n{c}RtTier{TN[t]}", fnum(e["item"]["pt"])); put(f"n{c}OrTier{TN[t]}", fnum(e["oracle"]["pt"]))
            put(f"n{c}RtRateTier{TN[t]}", fnum(e["rate_item"], 0))
        au = r[f"router_{m}"]["auroc_margin_D"]
        put(f"n{c}AucMin", fnum(min(au.values()), 2)); put(f"n{c}AucMax", fnum(max(au.values()), 2))
        for l in NONEN: put(f"n{c}Auc{LANGN[l]}", fnum(au[l], 2))
        ri_ = r["router_info"][f"{m}|0.05"]
        put(f"n{c}Tau", fnum(np.median(list(ri_["tau"].values())), 1))
        put(f"n{c}LgNames", ", ".join(LANGN[l].lower() for l in NONEN if ri_["rate_lang"][l]))
        put(f"n{c}HsNames", ", ".join(LANGN[l].lower() for l in rt[f"{m}|lang_hindsight"]["translated"]))
    # ---- review additions (passage-disjoint router, Holm, workload, letter diagnostics, tier sensitivity)
    rv = r.get("_review")
    if rv:
        for m in TT_MODELS:
            c = MC[m]; e = rv["router"][m]; ri = rt[f"{m}|0.05"]
            fx = ri["item_lolo_fixed"]
            put(f"n{c}RtLoFix", fnum(fx["lo"])); put(f"n{c}RtHiFix", fnum(fx["hi"])); put(f"n{c}RtAccLolo", fnum(fx["pt"]))
            put(f"n{c}RtRateLolo", fnum(ri["rate_item_lolo"], 0))
            lo_ = e["lolo"]["nested"]
            put(f"n{c}LoloGridAcc", fnum(lo_["acc"]["pt"])); put(f"n{c}LoloGridLo", fnum(lo_["acc"]["lo"])); put(f"n{c}LoloGridHi", fnum(lo_["acc"]["hi"]))
            put(f"n{c}FoldAccMin", fnum(e["fold_sens"]["acc_min"])); put(f"n{c}FoldAccMax", fnum(e["fold_sens"]["acc_max"]))
            put(f"n{c}FoldRateMin", fnum(e["fold_sens"]["rate_min"], 0)); put(f"n{c}FoldRateMax", fnum(e["fold_sens"]["rate_max"], 0))
            w = e["workload"]["__macro__"]
            put(f"n{c}PassRate", fnum(w["passage_rate"], 0)); put(f"n{c}PassSaved", fnum(100 - w["passage_rate"], 0))
            put(f"n{c}PassRateYor", fnum(100 * e["workload"]["yor_Latn"]["passages"] / r["P"], 0))
            put(f"n{c}ItemRateYor", fnum(100 * e["workload"]["yor_Latn"]["items"] / r["N"], 0))
            h = rv["holm"][m]
            put(f"n{c}HolmPos", str(len(h["sig_holm_pos"]))); put(f"n{c}HolmNeg", str(len(h["sig_holm_neg"])))
            put(f"n{c}HolmMaxP", fnum(max(h["p_holm"][l] for l in h["sig_holm"]), 4))
            for t in ["H", "M", "L", "ALL"]:
                pp = rv["position"][f"{m}|{t}"]; T = TN[t]
                put(f"n{c}BalDelta{T}", sgn(pp["bal_delta"]["pt"])); put(f"n{c}BalDeltaLo{T}", sgn(pp["bal_delta"]["lo"])); put(f"n{c}BalDeltaHi{T}", sgn(pp["bal_delta"]["hi"]))
            for L_ in "ABCD":
                dl = rv["position"][f"{m}|L"]["delta_by_letter"][L_]
                put(f"n{c}LetL{L_}", sgn(dl["pt"]))
            for t in ["M", "L"]:
                put(f"n{c}Alt{t}", sgn(rv["tier_alt"][f"{m}|{t}"]["pt"]))
        for m in TT_MODELS:
            c = MC[m]
            put(f"n{c}RtMidGain", fnum(rt[f"{m}|tier|M"]["item"]["pt"] - max(tr[f"{m}|M"]["D"]["pt"], tr[f"{m}|M"]["TT"]["pt"])))
            put(f"n{c}PredDL", fnum(r["letter_dist"][f"{m}|D|L"][3], 0)); put(f"n{c}PredDTTL", fnum(r["letter_dist"][f"{m}|TT|L"][3], 0))
            put(f"n{c}PredAL", fnum(r["letter_dist"][f"{m}|D|L"][0], 0)); put(f"n{c}PredATTL", fnum(r["letter_dist"][f"{m}|TT|L"][0], 0))
        # break-even when the router's NLLB work is counted in unique passages (upper bound on its NLLB share)
        rr_ = rt["qwen3-4b|0.05"]; rho = rr_["rate_item"] / 100; rhoN = rv["router"]["qwen3-4b"]["workload"]["__macro__"]["passage_rate"] / 100
        put("nBreakEvenRtPass", fnum((rr_["tok_D"] - (1 - rho) * rr_["tok_TT"]) / (1 - rhoN), 0))
        put("nBreakEvenRtItem", fnum((rr_["tok_D"] - (1 - rho) * rr_["tok_TT"]) / (1 - rho), 0))
    # dialect
    for m, e in r["dialect"].items():
        c = MC[m]
        put(f"n{c}PenD", fnum(e["penalty"]["pt"])); put(f"n{c}PenDlo", fnum(e["penalty"]["lo"])); put(f"n{c}PenDhi", fnum(e["penalty"]["hi"]))
        if "penalty_TT" in e:
            put(f"n{c}PenTT", fnum(e["penalty_TT"]["pt"]))
    # gold / letters
    put("nGoldA", fnum(r["gold_dist"][0])); put("nGoldB", fnum(r["gold_dist"][1])); put("nGoldC", fnum(r["gold_dist"][2])); put("nGoldD", fnum(r["gold_dist"][3]))
    put("nGoldMax", fnum(max(r["gold_dist"])))
    LET = "ABCD"
    for m in MODELS:
        d = r["letter_dist"][f"{m}|D|L"]; c = MC[m]
        put(f"n{c}TopLetterL", f"{LET[int(np.argmax(d))]}"); put(f"n{c}TopShareL", fnum(max(d), 0))
        for t in ["H", "M"]:
            d2 = r["letter_dist"][f"{m}|D|{t}"]; put(f"n{c}TopShare{t}", fnum(max(d2), 0))
    for m in TT_MODELS:
        d = r["letter_dist"][f"{m}|TT|L"]; put(f"n{MC[m]}TopShareTTL", fnum(max(d), 0))
    # tokens
    tk = r["tokens"]
    for m, tag in [("qwen3-4b", "Q"), ("llama3.2-3b", "L"), ("gemma3-4b", "G")]:
        for l in LANGS:
            put(f"nTok{tag}{LANGN[l]}", fnum(tk[f"{m}|D|{l}"], 0))
            put(f"nTokRatio{tag}{LANGN[l]}", fnum(tk[f"{m}|D|{l}"] / tk[f"{m}|D|eng_Latn"], 1))
    for l in NONEN:
        put(f"nTokTT{LANGN[l]}", fnum(tk[f"qwen3-4b|TT|{l}"], 0))
        put(f"nSave{LANGN[l]}", fnum(tk[f"qwen3-4b|D|{l}"] - tk[f"qwen3-4b|TT|{l}"], 0))
    tokD = np.mean([tk[f"qwen3-4b|D|{l}"] for l in NONEN]); tokT = np.mean([tk[f"qwen3-4b|TT|{l}"] for l in NONEN])
    put("nSaveMacro", fnum(tokD - tokT, 0))
    rr = rt["qwen3-4b|0.05"]; rate = rr["rate_item"] / 100
    put("nBreakEvenRt", fnum(rr["tok_D"] / (1 - rate) - rr["tok_TT"], 0))
    # cross-model comparison: Gemma direct vs Qwen3-4B + TT
    put("nGmVsQbTT", sgn(tr["gemma3-4b|ALL"]["D"]["pt"] - tr["qwen3-4b|ALL"]["TT"]["pt"]))
    put("nQcVsQbTT", sgn(tr["qwen3-8b-4bit|ALL"]["D"]["pt"] - tr["qwen3-4b|ALL"]["TT"]["pt"]))
    put("nGmDL", fnum(tr["gemma3-4b|L"]["D"]["pt"])); put("nQbTTLo", fnum(tr["qwen3-4b|L"]["TT"]["pt"]))
    put("nN", str(r["N"])); put("nP", str(r["P"])); put("nB", f"{r['B']:,}".replace(",", "{,}"))
    ties = r.get("ties", {})
    if ties:
        put("nTieRows", f"{ties['rows']:,}".replace(",", "{,}"))
        put("nTieCount", f"{ties['ties']:,}".replace(",", "{,}"))
        put("nTieMaxDelta", fnum(ties.get("max_abs_macro_direct_delta_pts", 0.0), 2))
    if "throughput_max_ratio" in r:
        put("nTputRatio", fnum(r["throughput_max_ratio"], 1))
    with open(f"{out}/numbers.tex", "w") as f:
        f.write("% auto-generated by make_assets.py -- do not edit by hand\n")
        for k in sorted(M):
            f.write(f"\\newcommand{{\\{k}}}{{{M[k]}}}\n")
    json.dump(M, open(f"{out}/analysis/numbers.json", "w"), indent=0)

    # ---------------------------------------------------------------- Fig 1: forest of delta
    fig, ax = plt.subplots(figsize=(3.45, 3.25))
    order = [l for l in NONEN]
    ypos, y = {}, 0
    last = None
    for l in order:
        if last is not None and TIER[l] != last:
            y += 0.7
        ypos[l] = y; y += 1; last = TIER[l]
    ymax = max(ypos.values())
    for k, (m, col, mk, off) in enumerate([("qwen3-1.7b", BLUE, "o", -0.16), ("qwen3-4b", ORANGE, "s", 0.16)]):
        for l in order:
            e = pl[f"{m}|{l}"]["delta"]
            ax.errorbar(e["pt"], ypos[l] + off, xerr=[[e["pt"] - e["lo"]], [e["hi"] - e["pt"]]], fmt=mk, ms=3.6,
                        color=col, mec="white", mew=0.5, elinewidth=0.9, capsize=1.6, capthick=0.7, zorder=3)
    ax.axvline(0, color=INK, lw=0.7, zorder=1)
    ax.set_yticks([ypos[l] for l in order]); ax.set_yticklabels([S(l) for l in order])
    ax.set_ylim(ymax + 0.8, -0.8)
    # tier separators + labels
    for t, name in [("H", "high"), ("M", "mid"), ("L", "low")]:
        ys = [ypos[l] for l in order if TIER[l] == t]
        ax.text(1.0, np.mean(ys), name, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=6.5, color=GREY, style="italic", rotation=270)
    for t in ["M", "L"]:
        first = [ypos[l] for l in order if TIER[l] == t][0]
        ax.axhline(first - 0.85, color=LGREY, lw=0.6, ls=(0, (3, 2)), zorder=0)
    ax.set_xlabel("TT $-$ D accuracy (points), 95% passage-cluster CI")
    ax.set_xlim(-20, 32); ax.grid(axis="x", color="#eeeeee", lw=0.5, zorder=0); ax.set_axisbelow(True)
    ax.legend(handles=[Line2D([], [], marker="o", color=BLUE, ls="", ms=4, label="Qwen3-1.7B"),
                       Line2D([], [], marker="s", color=ORANGE, ls="", ms=4, label="Qwen3-4B")],
              loc="lower right", frameon=False, handletextpad=0.2, borderaxespad=0.2)
    fig.tight_layout(pad=0.4); fig.savefig(f"{out}/figs/fig1_delta_forest.pdf"); plt.close(fig)

    # ---------------------------------------------------------------- Fig 2: decomposition
    fig, ax = plt.subplots(figsize=(3.45, 3.1))
    for d in r["decomp"]:
        mk = "o" if d["model"] == "qwen3-1.7b" else "s"
        ax.scatter(d["deficit"], d["loss"], marker=mk, s=22, c=TIERCOL[d["tier"]], edgecolors=INK, linewidths=0.4, zorder=3)
    lim = 62
    ax.plot([0, lim], [0, lim], ls="--", color=GREY, lw=0.8, zorder=1)
    ax.text(33, 54.5, "translation hurts", fontsize=6.5, color=GREY, ha="center", va="center", style="italic")
    ax.text(44, 6, "translation helps", fontsize=6.5, color=GREY, ha="center", va="center", style="italic")
    lab = {"yor_Latn": (-2.5, 2.2), "swh_Latn": (-1.5, -4.2), "amh_Ethi": (-5.5, 1.6), "ary_Arab": (-4.0, 2.6), "zho_Hans": (-0.5, 2.0)}
    for d in r["decomp"]:
        if d["model"] == "qwen3-4b" and d["lang"] in lab:
            dx, dy = lab[d["lang"]]
            ax.annotate(S(d["lang"]), (d["deficit"], d["loss"]), xytext=(d["deficit"] + dx, d["loss"] + dy), fontsize=6.3, color=INK)
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_xlabel("reading deficit  EN $-$ D (points)"); ax.set_ylabel("translation loss  EN $-$ TT (points)")
    h = [Line2D([], [], marker="o", color="none", mfc="white", mec=INK, ms=4.5, label="Qwen3-1.7B"),
         Line2D([], [], marker="s", color="none", mfc="white", mec=INK, ms=4.5, label="Qwen3-4B")]
    h += [Line2D([], [], marker="o", color="none", mfc=TIERCOL[t], mec=INK, mew=0.4, ms=4.5, label=n) for t, n in [("H", "high"), ("M", "mid"), ("L", "low")]]
    ax.legend(handles=h, loc="upper left", frameon=False, handletextpad=0.1, labelspacing=0.25, borderaxespad=0.1, ncol=1)
    ax.grid(color="#eeeeee", lw=0.5, zorder=0); ax.set_axisbelow(True)
    fig.tight_layout(pad=0.4); fig.savefig(f"{out}/figs/fig2_decomposition.pdf"); plt.close(fig)

    # ---------------------------------------------------------------- Fig 3: routing (3 panels, double column)
    fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.75), gridspec_kw=dict(width_ratios=[1, 1, 1.05]))
    for ax, m, nm in [(axs[0], "qwen3-4b", "Qwen3-4B"), (axs[1], "qwen3-1.7b", "Qwen3-1.7B")]:
        cur = np.array(r[f"router_{m}"]["pareto"]); ri = rt[f"{m}|0.05"]
        aD, aT = ri["item"]["pt"], None
        aD = tr[f"{m}|ALL"]["D"]["pt"]; aT = tr[f"{m}|ALL"]["TT"]["pt"]
        ax.plot([0, 100], [aD, aT], color=GREY, lw=0.8, ls=":", zorder=1)
        ax.plot(cur[:, 0] * 100, cur[:, 1] * 100, color=BLUE, lw=1.1, zorder=2)
        pts = [("always-D", 0, aD, "o", GREY, 0), ("always-TT", 100, aT, "o", INK, 0),
               ("margin router", ri["rate_item"], ri["item"]["pt"], "*", ORANGE, 0),
               ("language router", ri["rate_lang"], ri["lang"]["pt"], "D", AQUA, 0),
               ("oracle", rt[f"{m}|oracle_rate"], rt[f"{m}|oracle_all"]["pt"], "^", INK, 1),
               ("best static language policy", rt[f"{m}|lang_hindsight"]["rate"], rt[f"{m}|lang_hindsight"]["acc"], "v", INK, 1)]
        for name, x, yv, mk, col, hollow in pts:
            ax.scatter(x, yv, marker=mk, s=(46 if mk == "*" else 20), c=("white" if hollow else col), edgecolors=col, linewidths=0.8, zorder=4)
        ax.set_title(nm, fontsize=7.5, pad=2)
        ax.set_xlabel("items translated (%)"); ax.grid(color="#eeeeee", lw=0.5); ax.set_axisbelow(True)
        ax.set_xlim(-3, 103)
    axs[0].set_ylabel("macro accuracy (%)")
    axs[0].set_ylim(63, 81); axs[1].set_ylim(45, 69)
    leg = [Line2D([], [], color=BLUE, lw=1.1, label="single global threshold"),
           Line2D([], [], color=GREY, lw=0.8, ls=":", label="random mix of D and TT"),
           Line2D([], [], marker="*", color=ORANGE, ls="", ms=7, label="margin router (passage-disjoint)"),
           Line2D([], [], marker="D", color=AQUA, ls="", ms=4, label="language router (LOLO)"),
           Line2D([], [], marker="v", mfc="white", color=INK, ls="", ms=4.5, label="best static language policy$^\\dagger$"),
           Line2D([], [], marker="^", mfc="white", color=INK, ls="", ms=4.5, label="oracle$^\\dagger$"),
           Line2D([], [], marker="o", color=GREY, ls="", ms=4, label="always-D"),
           Line2D([], [], marker="o", color=INK, ls="", ms=4, label="always-TT")]
    fig.legend(handles=leg, loc="lower center", ncol=4, frameon=False, handletextpad=0.2, columnspacing=1.2, fontsize=6.3, bbox_to_anchor=(0.5, -0.005))
    ax = axs[2]
    xs = np.arange(len(NONEN))
    for m, col, mk, off in [("qwen3-1.7b", BLUE, "o", -0.12), ("qwen3-4b", ORANGE, "s", 0.12)]:
        au = r[f"router_{m}"]["auroc_margin_D"]
        ax.scatter(xs + off, [au[l] for l in NONEN], marker=mk, s=17, c=col, edgecolors="white", linewidths=0.4, zorder=3,
                   label=MN[m])
    ax.axhline(0.5, color=GREY, lw=0.8, ls="--")
    ax.set_xticks(xs); ax.set_xticklabels([S(l) for l in NONEN], rotation=60, ha="right", fontsize=6.5)
    ax.set_ylim(0.45, 0.92); ax.set_ylabel("AUROC of margin for D-correctness")
    ax.text(10.4, 0.465, "chance", fontsize=6, color=GREY, ha="right")
    for xv in [2.5, 5.5]:
        ax.axvline(xv, color=LGREY, lw=0.6, ls=(0, (3, 2)), zorder=0)
    ax.grid(axis="y", color="#eeeeee", lw=0.5); ax.set_axisbelow(True)
    ax.legend(loc="upper right", frameon=False, handletextpad=0.1, borderaxespad=0.1, fontsize=6)
    fig.tight_layout(pad=0.4, w_pad=0.8, rect=(0, 0.1, 1, 1)); fig.savefig(f"{out}/figs/fig3_routing.pdf"); plt.close(fig)

    # ---------------------------------------------------------------- Fig 4: cost (tokens)
    fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.1), gridspec_kw=dict(width_ratios=[1.1, 1]))
    ax = axs[0]
    xs = np.arange(len(NONEN))
    for m, col, mk, off, nm in [("qwen3-4b", BLUE, "o", -0.2, "Qwen3 tokenizer"), ("llama3.2-3b", ORANGE, "s", 0.0, "Llama-3 tokenizer"),
                                ("gemma3-4b", AQUA, "^", 0.2, "Gemma-3 tokenizer")]:
        ratio = [tk[f"{m}|D|{l}"] / tk[f"{m}|D|eng_Latn"] for l in NONEN]
        ax.scatter(xs + off, ratio, marker=mk, s=17, c=col, edgecolors="white", linewidths=0.4, label=nm, zorder=3)
    ax.axhline(1, color=GREY, lw=0.8, ls="--")
    ax.set_xticks(xs); ax.set_xticklabels([S(l) for l in NONEN], fontsize=6.8)
    ax.set_ylabel("input tokens / English tokens"); ax.set_ylim(0.8, 5.8)
    for xv in [2.5, 5.5]:
        ax.axvline(xv, color=LGREY, lw=0.6, ls=(0, (3, 2)), zorder=0)
    ax.grid(axis="y", color="#eeeeee", lw=0.5); ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=False, handletextpad=0.1, borderaxespad=0.1, labelspacing=0.2)
    ax.set_title("(a) reading native text costs more tokens", fontsize=7.5, pad=2)
    ax = axs[1]
    sav = [tk[f"qwen3-4b|D|{l}"] - tk[f"qwen3-4b|TT|{l}"] for l in NONEN]
    gain = [(l in rev["holm"]["qwen3-4b"]["sig_holm_pos"]) if rev else pl[f"qwen3-4b|{l}"]["delta"]["lo"] > 0 for l in NONEN]
    ax.bar(xs, sav, width=0.62, color=[ORANGE if g else LGREY for g in gain], edgecolor="none", zorder=3)
    for x, s_ in zip(xs, sav):
        ax.text(x, s_ + 12, f"{s_:.0f}", ha="center", va="bottom", fontsize=5.8, color=INK)
    ax.set_xticks(xs); ax.set_xticklabels([S(l) for l in NONEN], fontsize=6.8)
    ax.set_ylabel("scored tokens saved per item"); ax.set_ylim(0, 640)
    for xv in [2.5, 5.5]:
        ax.axvline(xv, color=LGREY, lw=0.6, ls=(0, (3, 2)), zorder=0)
    ax.grid(axis="y", color="#eeeeee", lw=0.5); ax.set_axisbelow(True)
    ax.legend(handles=[matplotlib.patches.Patch(color=ORANGE, label="TT improves accuracy (Holm $p<0.05$)"),
                       matplotlib.patches.Patch(color=LGREY, label="otherwise")], loc="upper left", frameon=False,
              handlelength=0.9, handletextpad=0.4, borderaxespad=0.1, labelspacing=0.2)
    ax.set_title("(b) break-even cost $c^*$ of one NLLB call (Qwen3-4B)", fontsize=7.5, pad=2)
    fig.tight_layout(pad=0.4, w_pad=1.0); fig.savefig(f"{out}/figs/fig4_cost.pdf"); plt.close(fig)

    # ---------------------------------------------------------------- tables
    def star(e): return "$^*$" if (e["lo"] > 0 or e["hi"] < 0) else ""
    holm_sig = {m: set(rev["holm"][m]["sig_holm"]) for m in TT_MODELS} if rev else None
    def star_l(m, l, e): return ("$^*$" if l in holm_sig[m] else "") if holm_sig else star(e)
    L = []
    L.append("\\begin{tabular}{@{}llrrrrrr@{}}\\toprule")
    L.append(" & & \\multicolumn{3}{c}{Qwen3-1.7B} & \\multicolumn{3}{c}{Qwen3-4B}\\\\\\cmidrule(lr){3-5}\\cmidrule(l){6-8}")
    L.append("Lang & T & D & TT & $\\Delta$ & D & TT & $\\Delta$\\\\\\midrule")
    for l in NONEN:
        row = f"{S(l)} & {TIER[l]}"
        for m in TT_MODELS:
            e = pl[f"{m}|{l}"]
            row += f" & {e['D']['pt']:.1f} & {e['TT']['pt']:.1f} & {sgn(e['delta']['pt'])}{star_l(m, l, e['delta'])}"
        L.append(row + "\\\\")
        if l in ("zho_Hans", "tur_Latn"):
            L.append("\\midrule" if False else "")
    L.append("\\midrule")
    row = "Macro (11) & "
    for m in TT_MODELS:
        e = tr[f"{m}|ALL"]
        row += f" & {e['D']['pt']:.1f} & {e['TT']['pt']:.1f} & {sgn(e['delta']['pt'])}{star(e['delta'])}"
    L.append(row + "\\\\")
    row = "eng (EN) & "
    for m in TT_MODELS:
        row += f" & {pl[f'{m}|eng_Latn']['D']['pt']:.1f} & \\multicolumn{{2}}{{c}}{{--}}"
    L.append(row + "\\\\\\bottomrule\\end{tabular}")
    open(f"{out}/tables/tab1_perlang.tex", "w").write("\n".join(x for x in L if x))

    L = ["\\begin{tabular}{@{}llrrrrr@{}}\\toprule",
         "Model & Tier & D & TT & $\\Delta$ [95\\% CI] & Fix/Reg & OR\\\\\\midrule"]
    for i, m in enumerate(TT_MODELS):
        for t, tn in [("H", "high"), ("M", "mid"), ("L", "low"), ("ALL", "all 11")]:
            e = tr[f"{m}|{t}"]; g = r["gee"][f"{m}|{t}"]; fl = e["flips"]
            nm = MN[m].replace("Qwen3-", "") if t == "H" else ""
            if t == "ALL":
                L.append("\\cmidrule(l){2-7}")
            L.append(f"{nm} & {tn} & {e['D']['pt']:.1f} & {e['TT']['pt']:.1f} & {sgn(e['delta']['pt'])} [{sgn(e['delta']['lo'])}, {sgn(e['delta']['hi'])}] & {fl['fix']}/{fl['reg']} & {g['OR']:.2f}\\\\")
        if i == 0:
            L.append("\\midrule")
    L.append("\\bottomrule\\end{tabular}")
    open(f"{out}/tables/tab2_tier.tex", "w").write("\n".join(L))

    # routing table
    def rrow(name, vals):
        return name + " & " + " & ".join(vals) + "\\\\"
    L = ["\\begin{tabular}{@{}lrrrrrr@{}}\\toprule",
         " & \\multicolumn{3}{c}{Qwen3-1.7B} & \\multicolumn{3}{c}{Qwen3-4B}\\\\\\cmidrule(lr){2-4}\\cmidrule(l){5-7}",
         "Policy & Acc. & NLLB & Tok. & Acc. & NLLB & Tok.\\\\\\midrule"]
    def vals(m, kind):
        e = rt[f"{m}|0.05"]
        D_, T_ = tr[f"{m}|ALL"]["D"]["pt"], tr[f"{m}|ALL"]["TT"]["pt"]
        tokD, tokT = e["tok_D"], e["tok_TT"]
        if kind == "D": return [f"{D_:.1f}", "0", f"{tokD:.0f}"]
        if kind == "TT": return [f"{T_:.1f}", "100", f"{tokT:.0f}"]
        if kind == "rand":
            rate = e["rate_item"]; return [f"{e['rand']['pt']:.1f}", f"{rate:.0f}", f"{tokD*(1-rate/100)+tokT*rate/100:.0f}"]
        if kind == "static":
            s = rt[f"{m}|low_tier_static"]; t_all = np.mean([r["tokens"][f"{m}|{'TT' if TIER[l]=='L' else 'D'}|{l}"] for l in NONEN])
            return [f"{s['acc']['pt']:.1f}", f"{s['rate']:.0f}", f"{t_all:.0f}"]
        if kind == "lang":
            # the language router needs the direct pass (mean margin) in every language, then pays TT on top
            # in the languages it translates
            trl = set(e["lang_translated"])
            t_lang = np.mean([r["tokens"][f"{m}|D|{l}"] + (r["tokens"][f"{m}|TT|{l}"] if l in trl else 0) for l in NONEN])
            return [f"{e['lang']['pt']:.1f}", f"{e['rate_lang']:.0f}", f"{t_lang:.0f}"]
        if kind == "item": return [f"\\textbf{{{e['item']['pt']:.1f}}}", f"{e['rate_item']:.0f}", f"{e['tok_item']:.0f}"]
        if kind == "hind":
            h = rt[f"{m}|lang_hindsight"]
            t_all = np.mean([r["tokens"][f"{m}|{'TT' if l in h['translated'] else 'D'}|{l}"] for l in NONEN])
            return [f"{h['acc']:.1f}", f"{h['rate']:.0f}", f"{t_all:.0f}"]
        if kind == "oracle":
            return [f"{rt[f'{m}|oracle_all']['pt']:.1f}", f"{rt[f'{m}|oracle_rate']:.0f}", f"{tokD + rt[f'{m}|oracle_rate']/100*tokT:.0f}"]
    rows = [("Always-D", "D"), ("Always-TT", "TT"), ("Random, same rates", "rand"), ("Translate low tier only", "static"),
            ("Language router (LOLO)", "lang"), ("Margin router$^\\ddagger$", "item"), ("\\midrule", None),
            ("Best static language policy$^\\dagger$", "hind"), ("Oracle$^\\dagger$", "oracle")]
    for name, kind in rows:
        if kind is None:
            L.append(name); continue
        L.append(rrow(name, vals("qwen3-1.7b", kind) + vals("qwen3-4b", kind)))
    L.append("\\bottomrule\\end{tabular}")
    open(f"{out}/tables/tab3_routing.tex", "w").write("\n".join(L))

    # direct profile of all models
    L = ["\\begin{tabular}{@{}lrrrrrrr@{}}\\toprule",
         "Model & EN & D-H & D-M & D-L & D-all & EN$-$D & Top-L\\\\\\midrule"]
    for m in MODELS:
        d = r["letter_dist"][f"{m}|D|L"]
        L.append(f"{MN[m]} & {tr[f'{m}|ALL']['EN']['pt']:.1f} & {tr[f'{m}|H']['D']['pt']:.1f} & {tr[f'{m}|M']['D']['pt']:.1f} & "
                 f"{tr[f'{m}|L']['D']['pt']:.1f} & {tr[f'{m}|ALL']['D']['pt']:.1f} & {tr[f'{m}|ALL']['deficit']['pt']:.1f} & {max(d):.0f}\\% ({'ABCD'[int(np.argmax(d))]})\\\\")
    L.append("\\bottomrule\\end{tabular}")
    open(f"{out}/tables/tab4_models.tex", "w").write("\n".join(L))

    # dialect table
    L = ["\\begin{tabular}{@{}lrrrrrrr@{}}\\toprule",
         "Model & D arb & D ary & Pen. & TT arb & TT ary & Loss arb & Loss ary\\\\\\midrule"]
    for m in MODELS:
        e = r["dialect"][m]
        if "TT_arb" in e:
            L.append(f"{MN[m]} & {e['D_arb']['pt']:.1f} & {e['D_ary']['pt']:.1f} & {e['penalty']['pt']:.1f} & {e['TT_arb']['pt']:.1f} & {e['TT_ary']['pt']:.1f} & {e['EN']-e['TT_arb']['pt']:.1f} & {e['EN']-e['TT_ary']['pt']:.1f}\\\\")
        else:
            L.append(f"{MN[m]} & {e['D_arb']['pt']:.1f} & {e['D_ary']['pt']:.1f} & {e['penalty']['pt']:.1f} & \\multicolumn{{4}}{{c}}{{not run}}\\\\")
    L.append("\\bottomrule\\end{tabular}")
    open(f"{out}/tables/tab5_dialect.tex", "w").write("\n".join(L))
    print("assets written:", len(M), "macros")


if __name__ == "__main__":
    main()

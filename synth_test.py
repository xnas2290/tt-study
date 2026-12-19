"""Generate synthetic per-item logs for a GPU-free smoke test of stats.py / route.py.
  rm -rf /tmp/synth
  PROJ_ROOT=/tmp/synth python synth_test.py
  PROJ_ROOT=/tmp/synth python stats.py
  PROJ_ROOT=/tmp/synth python route.py --lam 0.05
Planted truth: TT >> D in low tier, TT ~ D (slightly worse) in high tier; margin informative except near chance."""
import json, numpy as np
from config import RESULTS, CACHE, LANGS
from common import append_jsonl

rng = np.random.default_rng(1)
N, P = 900, 488
pid = np.sort(rng.integers(0, P, N)); pids = [f"https://x/{p}" for p in pid]
gold = rng.integers(0, 4, N)
accD = {"ref": .90, "high": .85, "mid": .70, "low": .38}
accT = {"ref": .90, "high": .83, "mid": .78, "low": .70}

def make(acc, informative=True):
    corr = rng.random(N) < acc
    lps = []
    for i in range(N):
        conf = rng.beta(5, 2) if (corr[i] and informative) else rng.beta(2.5, 3)
        conf = float(np.clip(conf, .26, .99))
        rest = rng.dirichlet([1, 1, 1]) * (1 - conf)
        wrong = [j for j in range(4) if j != gold[i]]
        p = np.zeros(4)
        if corr[i]:
            p[gold[i]] = conf; p[wrong] = rest
        else:
            w = rng.choice(wrong); p[w] = conf; others = [j for j in range(4) if j != w]; p[others] = rest
        lps.append(np.log(p).round(5).tolist())
    return lps

for model, shift in [("qwen3-1.7b", -.05), ("qwen3-4b", 0.0)]:
    for lang, tier in LANGS.items():
        for cond, tab in [("D", accD), ("TT", accT)]:
            if cond == "TT" and lang == "eng_Latn":
                continue
            lps = make(min(.97, max(.25, tab[tier] + shift)), informative=(tier != "low" or cond == "TT"))
            rows = [dict(id=f"{pids[i]}#{i}", pid=pids[i], gold=int(gold[i]), lp=lps[i], perm=[0, 1, 2, 3]) for i in range(N)]
            append_jsonl(RESULTS / model / cond / f"{lang}.jsonl", rows)
            append_jsonl(RESULTS / model / cond / f"{lang}.time.jsonl", [dict(id="t", n=N, sec=N * (.12 if cond == "D" else .05), tokens=1)])
        if lang != "eng_Latn":
            (CACHE / "tt").mkdir(parents=True, exist_ok=True)
            json.dump(dict(sec=N * .15, n=N), open(CACHE / "tt" / f"{lang}.time.json", "w"))
print("synthetic results written to", RESULTS)

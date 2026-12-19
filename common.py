"""Belebele loading, prompt building, result IO."""
import json
import zlib
from pathlib import Path
import numpy as np
import pandas as pd
from config import CACHE, RESULTS, LANGS, LETTERS, PAPER_MODELS, BELEBELE_ID, BELEBELE_REVISION


# ---------------------------------------------------------------- data
def load_belebele(lang: str):
    """900 items, sorted by (link, question_number). Cached locally as jsonl."""
    path = CACHE / "belebele" / f"{lang}.jsonl"
    if not path.exists():
        from datasets import load_dataset
        ds = load_dataset(BELEBELE_ID, lang, split="test", revision=BELEBELE_REVISION)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for r in ds:
                f.write(json.dumps(dict(
                    link=r["link"], qn=int(r["question_number"]), passage=r["flores_passage"],
                    question=r["question"], options=[r[f"mc_answer{i}"] for i in range(1, 5)],
                    gold=int(r["correct_answer_num"]) - 1), ensure_ascii=False) + "\n")
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    rows.sort(key=lambda r: (r["link"], r["qn"]))
    for r in rows:
        r["id"] = f'{r["link"]}#{r["qn"]}'
        r["pid"] = r["link"]
    return rows


def assert_parallel(langs=None):
    """Day-1 check: every language has the same ids and gold labels as English."""
    langs = langs or list(LANGS)
    ref = load_belebele("eng_Latn")
    ref_ids = [r["id"] for r in ref]
    assert len(ref) == 900, len(ref)
    for l in langs:
        rows = load_belebele(l)
        assert len(rows) == 900, (l, len(rows))
        assert [r["id"] for r in rows] == ref_ids, f"{l}: ids differ from eng_Latn (use row index instead)"
        assert [r["gold"] for r in rows] == [r["gold"] for r in ref], f"{l}: gold differs"
    print(f"parallel OK for {len(langs)} languages; {len(set(r['pid'] for r in ref))} distinct passages")


def perm_for(item_id: str, shuffle: bool, seed: int = 13):
    """perm[j] = original option index shown at display position j."""
    if not shuffle:
        return [0, 1, 2, 3]
    rng = np.random.default_rng(zlib.crc32(item_id.encode()) ^ seed)
    return [int(x) for x in rng.permutation(4)]


def build_user_text(instruction, passage, question, options, perm):
    opts = "\n".join(f"{LETTERS[j]}. {options[perm[j]]}" for j in range(4))
    return f"{instruction}\n\nPassage: {passage}\n\nQuestion: {question}\n{opts}"


# ---------------------------------------------------------------- jsonl cache
def read_ids(path: Path):
    if not path.exists():
        return set()
    return {json.loads(l)["id"] for l in open(path, encoding="utf-8") if l.strip()}


def append_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()


# ---------------------------------------------------------------- paper analysis IO
def load_panel(results_dir=RESULTS, models=None, conds=("D", "TT")):
    """Load per-item logs as aligned arrays for the paper's analyses (stats.py, route.py).

    Mirrors the paper pipeline: every (model, condition, language) must contain the
    same item ids, and only logs in original option order are accepted
    (perm == [0, 1, 2, 3]). Returns (ids, pidx, data), where
    data[(model, cond, lang)] = dict(lp, gold, tok, msitem).
    """
    models = models or PAPER_MODELS
    ids, data = None, {}
    for m in models:
        for c in conds:
            for l in LANGS:
                f = Path(results_dir) / m / c / f"{l}.jsonl"
                if not f.exists():
                    continue
                rows = {}
                for line in open(f, encoding="utf-8"):
                    if line.strip():
                        r = json.loads(line)
                        rows[r["id"]] = r
                if ids is None:
                    ids = sorted(rows)
                assert set(rows) == set(ids), (m, c, l)
                lp = np.array([rows[i]["lp"] for i in ids], float)
                gold = np.array([rows[i]["gold"] for i in ids], int)
                assert all(rows[i].get("perm", [0, 1, 2, 3]) == [0, 1, 2, 3] for i in ids), \
                    f"{m}/{c}/{l}: logs are not in original option order"
                tm = Path(results_dir) / m / c / f"{l}.time.jsonl"
                tok = sec = n = 0
                if tm.exists():
                    for line in open(tm, encoding="utf-8"):
                        t = json.loads(line)
                        tok += t["tokens"]
                        sec += t["sec"]
                        n += t["n"]
                data[(m, c, l)] = dict(lp=lp, gold=gold,
                                       tok=tok / n if n else np.nan,
                                       msitem=1000 * sec / n if n else np.nan)
    assert ids is not None, f"no result logs found under {results_dir}"
    pids = sorted({i.split("#")[0] for i in ids})
    pmap = {p: k for k, p in enumerate(pids)}
    pidx = np.array([pmap[i.split("#")[0]] for i in ids])
    return ids, pidx, data


# ---------------------------------------------------------------- results
def load_results(results_dir: Path = RESULTS) -> pd.DataFrame:
    """results/<model>/<cond>/<lang>.jsonl -> one long DataFrame.
    lp = log-probs over the 4 options in ORIGINAL option order (renormalised over A-D)."""
    recs = []
    for p in sorted(Path(results_dir).glob("*/*/*.jsonl")):
        if p.name.endswith(".time.jsonl"):
            continue
        model, cond, lang = p.parent.parent.name, p.parent.name, p.stem
        for l in open(p, encoding="utf-8"):
            if not l.strip():
                continue
            r = json.loads(l)
            lp = np.array(r["lp"], dtype=float)
            order = np.sort(lp)[::-1]
            pr = np.exp(lp)
            recs.append(dict(model=model, cond=cond, lang=lang, tier=LANGS.get(lang, "?"), id=r["id"],
                             pid=r["pid"], gold=r["gold"], pred=int(lp.argmax()),
                             correct=int(lp.argmax() == r["gold"]), maxp=float(pr.max()),
                             margin=float(order[0] - order[1]),
                             entropy=float(-(pr * lp).sum())))
    df = pd.DataFrame(recs)
    return df

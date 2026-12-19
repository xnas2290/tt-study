"""NLLB translate-to-English with sentence splitting and disk caching.

Design choices (deviation from the plan, on purpose):
  * passage -> split into sentences, translate each, re-join (unique passages once, keyed by link)
  * question and each option are translated as SEPARATE segments. Joint translation with
    delimiters is brittle with NLLB (it drops/merges newlines) and silently misaligns options.
  * per-language aggregate wall-clock time is recorded in cache/tt/<lang>.time.json
    (sec, n); it includes cache hits and warm-up and is NOT used in the paper's cost
    results, which are token/workload proxies. NLLB token counts and per-segment
    timings were not logged.
Usage:
  python translate.py --langs all                 # TT cache for the 11 non-English languages
  python translate.py --instr                     # localised instruction for FACTORIAL_LANGS
  python translate.py --roundtrip                 # eng -> RT_PIVOT -> eng (noise-floor control)
"""
import argparse, json, re, time
from pathlib import Path
import torch
from config import CACHE, NLLB_ID, NLLB_REVISION, NON_EN, FACTORIAL_LANGS, RT_PIVOT, INSTR_EN
from common import load_belebele

_SPLIT = re.compile(r"(?<=[.!?؟।॥።፧])\s+|(?<=[。！？])")


def split_sentences(text: str, max_chars: int = 300):
    text = re.sub(r"\s+", " ", text).strip()
    out = []
    for s in _SPLIT.split(text):
        s = s.strip()
        while len(s) > max_chars:  # hard wrap on whitespace
            cut = s.rfind(" ", 0, max_chars)
            cut = cut if cut > 50 else max_chars
            out.append(s[:cut].strip()); s = s[cut:].strip()
        if s:
            out.append(s)
    return out


class Translator:
    def __init__(self, bs: int = 32, beams: int = 2, dtype=torch.float16):
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        self.tok = AutoTokenizer.from_pretrained(NLLB_ID, revision=NLLB_REVISION)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            NLLB_ID, revision=NLLB_REVISION, torch_dtype=dtype).cuda().eval()
        self.bs, self.beams = bs, beams
        self.memo, self.memo_path = {}, None

    def _load(self, src, tgt):
        self.memo_path = CACHE / "nllb" / f"{src}__{tgt}.json"
        self.memo = json.load(open(self.memo_path, encoding="utf-8")) if self.memo_path.exists() else {}

    def _save(self):
        self.memo_path.parent.mkdir(parents=True, exist_ok=True)
        json.dump(self.memo, open(self.memo_path, "w", encoding="utf-8"), ensure_ascii=False)

    @torch.inference_mode()
    def translate(self, texts, src, tgt="eng_Latn"):
        self._load(src, tgt)
        self.tok.src_lang = src
        todo = sorted({t for t in texts if t not in self.memo}, key=len)
        for i in range(0, len(todo), self.bs):
            chunk = todo[i:i + self.bs]
            enc = self.tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=256).to("cuda")
            max_new = min(400, int(enc["input_ids"].shape[1] * 1.5) + 20)
            out = self.model.generate(**enc, forced_bos_token_id=self.tok.convert_tokens_to_ids(tgt),
                                      num_beams=self.beams, max_new_tokens=max_new)
            for s, o in zip(chunk, self.tok.batch_decode(out, skip_special_tokens=True)):
                self.memo[s] = o
            if (i // self.bs) % 50 == 0:
                self._save()
        self._save()
        return [self.memo[t] for t in texts]

    def translate_passages(self, passages, src, tgt="eng_Latn"):
        sents = [split_sentences(p) for p in passages]
        flat = [s for ss in sents for s in ss]
        tr = dict(zip(flat, self.translate(flat, src, tgt)))
        return [" ".join(tr[s] for s in ss) for ss in sents]


def translate_items(tr: Translator, rows, src, tgt="eng_Latn"):
    """Return {id: {passage, question, options}} for all rows."""
    pids = sorted({r["pid"] for r in rows})
    p_text = {r["pid"]: r["passage"] for r in rows}
    p_tr = dict(zip(pids, tr.translate_passages([p_text[p] for p in pids], src, tgt)))
    q_tr = dict(zip([r["id"] for r in rows], tr.translate([r["question"] for r in rows], src, tgt)))
    flat_opts = [o for r in rows for o in r["options"]]
    o_map = dict(zip(flat_opts, tr.translate(flat_opts, src, tgt)))
    return {r["id"]: dict(passage=p_tr[r["pid"]], question=q_tr[r["id"]],
                          options=[o_map[o] for o in r["options"]]) for r in rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", default="all")
    ap.add_argument("--instr", action="store_true")
    ap.add_argument("--roundtrip", action="store_true")
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--beams", type=int, default=2)
    a = ap.parse_args()
    tr = Translator(a.bs, a.beams)

    if a.instr:
        res = {l: tr.translate([INSTR_EN], "eng_Latn", l)[0] for l in FACTORIAL_LANGS}
        res["eng_Latn"] = INSTR_EN
        json.dump(res, open(CACHE / "instr.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(res); return

    if a.roundtrip:
        rows = load_belebele("eng_Latn")
        t0 = time.time()
        fwd = translate_items(tr, rows, "eng_Latn", RT_PIVOT)  # English -> pivot
        # build pseudo-rows in the pivot language, then back-translate
        pseudo = [dict(r, passage=fwd[r["id"]]["passage"], question=fwd[r["id"]]["question"],
                       options=fwd[r["id"]]["options"]) for r in rows]
        back = translate_items(tr, pseudo, RT_PIVOT, "eng_Latn")
        p = CACHE / "rt" / "eng_Latn.json"; p.parent.mkdir(parents=True, exist_ok=True)
        json.dump(back, open(p, "w", encoding="utf-8"), ensure_ascii=False)
        print("round trip done", round(time.time() - t0), "s"); return

    langs = NON_EN if a.langs == "all" else a.langs.split(",")
    for l in langs:
        out = CACHE / "tt" / f"{l}.json"
        if out.exists():
            print("skip", l); continue
        rows = load_belebele(l)
        t0 = time.time()
        res = translate_items(tr, rows, l)
        sec = time.time() - t0
        out.parent.mkdir(parents=True, exist_ok=True)
        json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False)
        json.dump(dict(sec=sec, n=len(rows)), open(CACHE / "tt" / f"{l}.time.json", "w"))
        print(f"{l}: {sec:.0f}s ({sec/len(rows)*1000:.0f} ms/item incl. cache hits)")


if __name__ == "__main__":
    main()

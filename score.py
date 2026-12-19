"""Letter-logit scorer: one forward pass per item, no generation.

Scoring (exact procedure used for all released logs):
  * take the logits at the first answer position;
  * for each letter A-D, take logsumexp over the token IDs whose decoded text is
    that bare letter with or without a leading space (letter_token_ids);
  * apply a log-softmax over the four letter scores and map back to original
    option order.
  Exact top-2 ties in the resulting log-probabilities are resolved by taking the
  earlier letter (numpy argmax returns the first maximum).

Conditions
  D     native text (language L), English instruction           (lang=eng_Latn gives the EN upper bound)
  TT    NLLB-translated-to-English text, English instruction    (needs cache/tt/<lang>.json)
  Dloc  native text, instruction in the content language        (needs cache/instr.json)
  RT    English round-tripped through NLLB (eng->pivot->eng)    (needs cache/rt/eng_Latn.json)
Add --shuffle to permute options (option-letter-bias check); results go to <cond>-shuf/.

  python score.py --model qwen3-4b --cond D  --langs all
  python score.py --model qwen3-4b --cond TT --langs all
"""
import argparse, json, math, time
from pathlib import Path
import numpy as np
import torch
from config import MODELS, RESULTS, CACHE, LANGS, INSTR_EN, LETTERS, SEED, FACTORIAL_LANGS
from common import load_belebele, build_user_text, perm_for, read_ids, append_jsonl
from scoring import letter_token_ids


def load_model(key, dtype):
    from transformers import AutoTokenizer, AutoModelForCausalLM
    cfg = MODELS[key]
    rev = cfg["revision"]
    tok = AutoTokenizer.from_pretrained(cfg["hf"], revision=rev)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw = dict(device_map={"": 0}, revision=rev)
    if cfg["bnb4"]:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=dtype,
                                                       bnb_4bit_quant_type="nf4")
    else:
        kw["torch_dtype"] = dtype
    model = AutoModelForCausalLM.from_pretrained(cfg["hf"], **kw).eval()
    return tok, model


def get_items(cond, lang):
    rows = load_belebele(lang)
    instr = INSTR_EN
    if cond == "TT":
        tt = json.load(open(CACHE / "tt" / f"{lang}.json", encoding="utf-8"))
        rows = [dict(r, **tt[r["id"]]) for r in rows]
    elif cond == "RT":
        assert lang == "eng_Latn"
        rt = json.load(open(CACHE / "rt" / "eng_Latn.json", encoding="utf-8"))
        rows = [dict(r, **rt[r["id"]]) for r in rows]
    elif cond == "Dloc":
        instr = json.load(open(CACHE / "instr.json", encoding="utf-8"))[lang]
    return rows, instr


@torch.inference_mode()
def forward_last(model, enc):
    pos = (enc["attention_mask"].cumsum(-1) - 1).clamp(min=0)  # correct positions under left padding
    try:
        out = model(**enc, position_ids=pos, use_cache=False, logits_to_keep=1)
    except TypeError:
        out = model(**enc, position_ids=pos, use_cache=False)
    return out.logits[:, -1, :].float()


def run(key, cond, lang, tok, model, letter_ids, shuffle, limit):
    sub = cond + ("-shuf" if shuffle else "")
    path = RESULTS / key / sub / f"{lang}.jsonl"
    rows, instr = get_items(cond, lang)
    if limit:
        rows = rows[:limit]
    done = read_ids(path)
    rows = [r for r in rows if r["id"] not in done]
    if not rows:
        print(f"[{key}/{sub}/{lang}] already complete"); return
    texts, perms = [], []
    for r in rows:
        perm = perm_for(r["id"], shuffle, SEED)
        perms.append(perm)
        user = build_user_text(instr, r["passage"], r["question"], r["options"], perm)
        texts.append(tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False))
    ids = [tok(t, add_special_tokens=False)["input_ids"] for t in texts]  # template already has BOS
    order = np.argsort([-len(x) for x in ids])
    budget = MODELS[key]["budget"]
    batches, cur = [], []
    for i in order:  # sorted longest-first, so the first item of a batch sets the padded length
        if cur and ((len(cur) + 1) * len(ids[cur[0]]) > budget or len(cur) >= 32):
            batches.append(cur); cur = []
        cur.append(i)
    if cur:
        batches.append(cur)
    t_all = time.time(); n_tok = 0
    for b in batches:
        t0 = time.time()
        enc = tok.pad({"input_ids": [ids[i] for i in b]}, return_tensors="pt").to("cuda")
        logits = forward_last(model, enc)
        if not torch.isfinite(logits).all():
            raise RuntimeError("non-finite logits: try --dtype bfloat16 (Gemma-3 is unstable in fp16) or float32")
        lg = torch.stack([torch.logsumexp(logits[:, c], dim=-1) for c in letter_ids], dim=-1)  # B x 4
        lp = torch.log_softmax(lg, dim=-1).cpu().numpy()
        out = []
        for k, i in enumerate(b):
            perm, lp_orig = perms[i], np.zeros(4)
            for j in range(4):
                lp_orig[perm[j]] = lp[k, j]  # back to original option order
            out.append(dict(id=rows[i]["id"], pid=rows[i]["pid"], gold=rows[i]["gold"],
                            lp=[round(float(x), 5) for x in lp_orig], perm=perm))
        append_jsonl(path, out)
        append_jsonl(path.with_suffix(".time.jsonl"),
                     [dict(id="t", n=len(b), sec=time.time() - t0, tokens=int(enc["input_ids"].numel()))])
        n_tok += int(enc["input_ids"].numel())
    sec = time.time() - t_all
    print(f"[{key}/{sub}/{lang}] {len(rows)} items, {sec:.0f}s, {n_tok/sec:.0f} tok/s, max_len={max(len(x) for x in ids)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--cond", required=True, choices=["D", "TT", "Dloc", "RT"])
    ap.add_argument("--langs", default="all")
    ap.add_argument("--shuffle", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="first N items only (smoke test)")
    ap.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    a = ap.parse_args()
    if a.langs == "all":
        langs = [l for l in LANGS if not (a.cond == "TT" and l == "eng_Latn")]
    elif a.langs == "factorial" or a.cond == "Dloc":
        langs = FACTORIAL_LANGS
    else:
        langs = a.langs.split(",")
    if a.cond == "RT":
        langs = ["eng_Latn"]
    tok, model = load_model(a.model, getattr(torch, a.dtype))
    lid = letter_token_ids(tok)
    print("letter token ids:", lid, [[tok.decode([i]) for i in c] for c in lid])
    for l in langs:
        run(a.model, a.cond, l, tok, model, lid, a.shuffle, a.limit)


if __name__ == "__main__":
    main()

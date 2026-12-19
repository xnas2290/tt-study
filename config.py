"""Central configuration. Edit here only."""
import os
from pathlib import Path

ROOT = Path(os.environ.get("PROJ_ROOT", Path(__file__).resolve().parent))
CACHE = ROOT / "cache"
RESULTS = Path(os.environ.get("RESULTS_DIR", ROOT / "results"))
OUT = ROOT / "out"
for p in (CACHE, RESULTS, OUT):
    p.mkdir(parents=True, exist_ok=True)

# Language -> resource tier. This is our own a-priori assignment, fixed before any run
# (not an external classification). Bengali is low by design but behaves like Hindi;
# stats.py reports the sensitivity analysis that moves it to the mid tier.
LANGS = {
    "eng_Latn": "ref",
    "fra_Latn": "high", "zho_Hans": "high", "rus_Cyrl": "high",
    "arb_Arab": "mid", "hin_Deva": "mid", "tur_Latn": "mid",
    "ary_Arab": "low", "swh_Latn": "low", "yor_Latn": "low", "amh_Ethi": "low", "ben_Beng": "low",
}
NON_EN = [l for l in LANGS if l != "eng_Latn"]
TIERS = {
    "H": [l for l in NON_EN if LANGS[l] == "high"],
    "M": [l for l in NON_EN if LANGS[l] == "mid"],
    "L": [l for l in NON_EN if LANGS[l] == "low"],
    "ALL": list(NON_EN),
}
# Models reported in the paper. TT (translate-test) was run for the two Qwen3 models
# below 8B; the other three are direct-only references. llama3.1-8b-4bit is an optional
# overlap model with prior work and is not part of the paper's tables.
PAPER_TT_MODELS = ["qwen3-1.7b", "qwen3-4b"]
PAPER_MODELS = ["qwen3-1.7b", "qwen3-4b", "qwen3-8b-4bit", "llama3.2-3b", "gemma3-4b"]
FACTORIAL_LANGS = ["fra_Latn", "arb_Arab", "ary_Arab", "swh_Latn"]  # instruction-language factorial
RT_PIVOT = "fra_Latn"  # round-trip control: eng -> pivot -> eng (pure NLLB noise floor)

NLLB_ID = "facebook/nllb-200-distilled-600M"
NLLB_REVISION = "f8d333a098d19b4fd9a8b18f94170487ad3f821d"
BELEBELE_ID = "facebook/belebele"
BELEBELE_REVISION = "c8e56b6fb6e58e7000e648ffb8828375ac7c059b"

# budget = max padded tokens per forward batch (tune on day 1; T4 16 GB assumed).
# revision = Hugging Face Hub commit SHA used for the released logs (pinned for reproducibility).
MODELS = {
    "qwen3-1.7b":    dict(hf="Qwen/Qwen3-1.7B", revision="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e", params_b=1.7, family="qwen", budget=8192, bnb4=False),
    "qwen3-4b":      dict(hf="Qwen/Qwen3-4B", revision="1cfa9a7208912126459214e8b04321603b3df60c", params_b=4.0, family="qwen", budget=4096, bnb4=False),
    "qwen3-8b-4bit": dict(hf="Qwen/Qwen3-8B", revision="b968826d9c46dd6066d109eabc6255188de91218", params_b=8.2, family="qwen", budget=3072, bnb4=True),
    "llama3.2-3b":   dict(hf="meta-llama/Llama-3.2-3B-Instruct", revision="0cb88a4f764b7a12671c53f0838cd831a0843b95", params_b=3.2, family="llama", budget=4096, bnb4=False),
    "gemma3-4b":     dict(hf="google/gemma-3-4b-it", revision="093f9f388b31de276ce2de164bdc2081324b9767", params_b=4.3, family="gemma", budget=4096, bnb4=False),
    # overlap model with RAAI (Mitra & Agrawal 2026) -> lets you sanity-check your numbers
    "llama3.1-8b-4bit": dict(hf="meta-llama/Llama-3.1-8B-Instruct", revision="0e9e39f249a16976918f6564b8830bc894c89659", params_b=8.0, family="llama", budget=3072, bnb4=True),
}

INSTR_EN = ("Read the passage and answer the multiple-choice question. "
            "Reply with only the letter (A, B, C or D) of the correct answer.")
LETTERS = ["A", "B", "C", "D"]
SEED = 13

# When Is External Translation Worth It for Small LLMs?

### A Cost–Accuracy Profile on Belebele

This repository contains the code and analysis pipeline for a study of
**translate-test** (TT) as an inference-time aid for small language models on
multilingual multiple-choice reading comprehension. Using **Belebele** and
**NLLB-200-distilled-600M**, we compare answering in the native language (direct
prompting, **D**) with translating the input into English first (**TT**), and we
study when a confidence-based gate can recover the benefit of translation while
translating fewer items.

## Research Questions

1. **RQ1.** When does NLLB translate-test beat direct prompting, as a function of
   language resource tier and model size?
2. **RQ2.** Why — in terms of the *reading deficit* (English minus direct) and the
   *translation loss* (English minus translate-test)?
3. **RQ3.** How much of the gain can a confidence gate recover with fewer
   translations, and what does the gate cost?
4. **RQ4.** Does translation close the gap for a dialect (Moroccan Arabic,
   `ary_Arab`) relative to Modern Standard Arabic?

## Experimental Design

### Data

[Belebele](https://huggingface.co/datasets/facebook/belebele): 900 four-way
multiple-choice questions over 488 shared passages. The 12 language versions are
verified to be parallel in item IDs and gold labels (`common.assert_parallel`).

### Languages and Resource Tiers

The tiers are **our own a-priori assignment**, fixed before any run — not an
external classification. Bengali is low by design but behaves like Hindi;
`stats.py` therefore reports a sensitivity analysis that moves it to the mid tier.

| Tier | Languages |
|------|-----------|
| Reference | `eng_Latn` |
| High | `fra_Latn`, `zho_Hans`, `rus_Cyrl` |
| Mid | `arb_Arab`, `hin_Deva`, `tur_Latn` |
| Low | `ary_Arab`, `swh_Latn`, `yor_Latn`, `amh_Ethi`, `ben_Beng` |

### Models

| Key | Hugging Face model | Params (B) | Role in the paper |
|-----|--------------------|-----------|-------------------|
| `qwen3-1.7b` | `Qwen/Qwen3-1.7B` | 1.7 | D and TT |
| `qwen3-4b` | `Qwen/Qwen3-4B` | 4.0 | D and TT |
| `qwen3-8b-4bit` | `Qwen/Qwen3-8B` (4-bit) | 8.2 | direct-only reference |
| `llama3.2-3b` | `meta-llama/Llama-3.2-3B-Instruct` | 3.2 | direct-only reference |
| `gemma3-4b` | `google/gemma-3-4b-it` | 4.3 | direct-only reference |

TT was run for the two Qwen3 models below 8B; the other three models are
direct-only references. `llama3.1-8b-4bit` is available in `config.py` as an
optional overlap model with prior work and is not part of the paper's tables.

### Conditions

The paper reports two conditions:

- **D (direct):** passage, question and options in the native language, with an
  English instruction. `eng_Latn` gives the original-English reference.
- **TT (translate-test):** NLLB-200 translates the item into English; the prompt is
  otherwise identical.

The scorer additionally supports `Dloc` (localised instruction), `RT` (English
round-tripped through a pivot language), and `--shuffle` (permuted option order).
These are optional extensions and are **not** part of the paper's reported results:
options were not shuffled, and no instruction-language or round-trip experiment is
claimed. `stats.py` and `route.py` read only `D` and `TT` logs and reject logs
whose options are not in original order (`perm == [0, 1, 2, 3]`).

### Scoring

Each item is rendered in the model's chat template. One forward pass per item
computes the four answer-letter log-probabilities at the first answer position
(no generation). `score.py` scores each letter by log-sum-exp over the token IDs
whose decoded text is the bare letter (with and without leading whitespace), then
log-softmaxes over A–D and maps the result back to the original option order.
Batches are formed by length under a padded-token budget (`budget` in `config.py`;
8,192 for 1.7B, 4,096 for 4B/Llama/Gemma, 3,072 for Qwen3-8B 4-bit). Inference
runs were performed on NVIDIA T4 GPUs via Google Colab.

Exact top-2 ties go to the earlier letter. Logs and per-batch token/time records
are written under `results/<model>/<condition>/<lang>[.time].jsonl`; all stages
resume from disk.

### Translation Procedure (`translate.py`)

- Translator: `facebook/nllb-200-distilled-600M`, fp16, 2-beam search, batches of
  32 segments sorted by length, source-language tag set per language and English
  forced as the first target token. Inputs are truncated at 256 tokens; output is
  capped at `min(400, 1.5L + 20)` new tokens (`L`: padded input length).
- Passages are split after sentence-final punctuation (Latin, Arabic, Devanagari,
  Ge'ez, CJK) with a hard wrap at 300 characters, translated sentence by sentence,
  cached once per passage, and re-joined with spaces.
- Each question and each answer option is translated as a **separate** segment
  (joint translation with delimiters is brittle with NLLB and can silently
  misalign options).
- Identical strings are translated once; translations are cached on disk and
  re-runs are idempotent.

## Analysis

All statistics are computed from the per-item letter log-probability logs by
`stats.py` and `route.py`, clustered on passage (488 clusters).

### Paired Accuracy and Uncertainty (`stats.py`)

- **Passage-cluster bootstrap:** 2,000 resamples of the 488 passages; one resample
  is shared across languages, models and conditions so paired differences are
  exact. Reported intervals are 95% percentile CIs.
- **Per-language TT vs D tests:** passage-level sign-flip test with 10^5 sign
  flips (two-sided), Holm-adjusted over the 11 languages of each model.
- **GEE check:** logistic GEE with exchangeable within-passage correlation, fitted
  per model and tier: `correct ~ condition + language`; reports the odds ratio
  (OR) of TT vs D.
- **Benefit decomposition:** `Delta = TT - D = reading deficit (EN - D) - translation loss (EN - TT)`.
  We report Spearman's rho between direct accuracy and `Delta` across the 22
  model-language pairs, plus a passage split-half check (direct accuracy on one
  random half of passages vs `Delta` on the other half, 200 splits).
- **Letter-position diagnostics (not a substitute for shuffled options):** delta by
  gold letter, letter-balanced accuracy (mean over the four gold letters), a
  label-free prior correction (subtracting each letter's mean log-probability per
  language and condition), and the predicted-letter distribution.
- **Tier sensitivity:** moving Bengali (`ben_Beng`) from low to mid tier.
- **Direct profile:** D accuracy by tier, English accuracy, and top predicted
  letter on the low tier for all five models; scored tokens per item and ratios
  relative to English.

### Margin Router and Cost Model (`route.py`)

The direct pass yields a margin `m = l_(1) - l_(2)` (top-1 minus top-2
log-probability). The **margin router** translates an item iff `m < tau`.

- **Passage-disjoint threshold selection:** Belebele is parallel, so a plain
  leave-one-language-out split would calibrate `tau` on translations of the same
  questions it is later tested on. Passages are split into `K = 5` folds (seed
  2026; all translations of a passage share a fold). For held-out language `l`
  and fold `f`, `tau` maximises pooled accuracy minus `lambda * translation rate`
  over the other ten languages and the other four folds, and is applied to the
  fold-`f` items of `l`. Candidate thresholds come from a 2001-point quantile grid
  of pooled unlabelled margins; only calibration cells' answer keys enter the
  objective (label-disjoint, but transductive in the margin distribution).
  Default `lambda = 0.05`, with a sweep over `{0, 0.02, 0.05, 0.10, 0.20}`.
- **Nested bootstrap:** in every passage-bootstrap replicate, `tau` is re-selected
  with the fold assignment fixed, so router intervals include calibration
  variance. Plain LOLO (grid and exact) is reported for comparison, as is the
  sensitivity to 20 random fold partitions.
- **Language router:** translates a whole language iff its mean margin is below a
  LOLO threshold (ten calibration points); it is **not** passage-disjoint and is
  reported as a baseline only.
- **Baselines:** always-D, always-TT, random routing at the router's per-language
  rates (closed-form expectation), translating the pre-defined low tier only, the
  best static language policy chosen with test labels, and an oracle that
  translates exactly where TT fixes a D error. The last two are label-informed
  upper bounds and are marked as such.
- **Cost model (hardware-neutral; no seconds):** padded LLM input tokens per item
  from the batch logs (`t_D`, `t_TT`); NLLB workload in unique passages
  translated (a passage is translated when either of its questions is routed) and
  question–option blocks translated (one per item); and the break-even NLLB cost
  per item `c`. Always-TT is cheaper than D iff `c < t_D - t_TT`. A router with
  item rate `rho` and passage share `rho_N` is cheaper than always-TT iff
  `c > (t_D - (1 - rho) t_TT) / (1 - rho_N)`; `route.py` reports the bounds using
  both the item rate and the passage rate. NLLB token counts and latency were not
  logged, so these are proxies, not deployment costs.

## Repository Structure

```
.
├── config.py        # Languages, tiers, models, prompts, paths, seed
├── common.py        # Belebele loading, parallel-data check, prompts, log IO
├── translate.py     # NLLB translation cache (TT), optional instruction / round-trip helpers
├── score.py         # Letter-logit scoring for D, TT and optional conditions
├── route.py         # Passage-disjoint margin router, baselines, workload and cost model
├── stats.py         # Cluster bootstrap, sign-flip tests, GEE, decomposition, bias checks
├── synth_test.py    # GPU-free sanity test of stats.py / route.py on synthetic logs
├── requirements.txt
└── LICENSE          # MIT
```

Artifacts are written under the project root (overridable via `PROJ_ROOT`):

- `cache/belebele/` — cached Belebele splits (JSONL)
- `cache/tt/` — NLLB translations (one JSON per language)
- `results/<model>/<condition>/<lang>.jsonl` — per-item log-probabilities and per-batch timings
- `out/` — CSV/TXT outputs from `stats.py` and `route.py`

## Reproducing the Paper

```bash
pip install -r requirements.txt
huggingface-cli login       # required for gated models (Llama, Gemma)
```

All stages are resumable: existing cache entries and completed result rows are
skipped. `RESULTS_DIR` can point the analysis scripts at an existing results tree;
`PROJ_ROOT` redirects cache/results/output.

```bash
# 0. Verify that all language splits are parallel in IDs and gold labels
python -c "from common import assert_parallel; assert_parallel()"

# 1. Build the TT translation cache (11 non-English languages)
python translate.py --langs all

# 2. Score the paper's conditions
for m in qwen3-1.7b qwen3-4b; do
  python score.py --model "$m" --cond D  --langs all
  python score.py --model "$m" --cond TT --langs all
done
for m in qwen3-8b-4bit llama3.2-3b gemma3-4b; do
  python score.py --model "$m" --cond D --langs all
done

# 3. Statistics and router/cost analysis (paper settings: lambda = 0.05, K = 5 folds)
python stats.py
python route.py --lam 0.05
```

Smoke test before a full run:

```bash
python score.py --model qwen3-1.7b --cond D --langs eng_Latn,fra_Latn --limit 100
```

Optional extensions not reported in the paper:

```bash
python translate.py --instr            # localised instructions for the factorial languages
python translate.py --roundtrip        # English -> French -> English control
python score.py --model qwen3-4b --cond Dloc
python score.py --model qwen3-4b --cond RT
python score.py --model qwen3-4b --cond D --shuffle --langs eng_Latn,fra_Latn,ary_Arab,swh_Latn
PROJ_ROOT=/tmp/synth python synth_test.py   # GPU-free sanity check of stats.py / route.py
```

`stats.py` writes to `out/`: `per_language_D_vs_TT.csv`, `signflip_holm.csv`,
`tier_D_vs_TT.csv`, `gee_odds_ratios.csv`, `gee_summary.txt`, `decomposition.csv`,
`spearman_correlations.csv`, `split_half_spearman.csv`, `letter_diagnostics.csv`,
`letter_prediction_distribution.csv`, `tier_sensitivity_bengali_mid.csv`,
`direct_profile.csv`, `tokens_per_item.csv`.

`route.py` writes to `out/`: `router_protocol_comparison.csv`,
`router_summary_lam<lam>.csv`, `router_lambda_sweep.csv`,
`router_by_lang_lam<lam>.csv`, `router_diagnostics.csv`, `router_workload.csv`,
`router_fold_sensitivity.csv`, `router_cost.csv`.

## Implementation Notes

- **Answer-letter tokenisation.** `score.py` prints the resolved token IDs for A–D
  at startup; these should be checked for any new tokenizer.
- **Numerical stability.** Gemma-3 can produce non-finite logits in fp16; the
  scorer raises and suggests `--dtype bfloat16` (or `float32`).
- **Memory budget.** Reduce `budget` in `config.py` if a model runs out of memory.
- **Option-order consistency.** Stored log-probabilities are always mapped back to
  original option order, so shuffled and unshuffled runs would be directly
  comparable; the analysis scripts currently accept only original-order logs.
- **Runtime.** The nested passage-disjoint bootstrap in `route.py` is the slowest
  CPU step (a few minutes for the two TT models).

## Limitations

- TT covers two sizes from one model family; Qwen3-8B, Llama-3.2-3B and Gemma-3-4B
  are direct-only references.
- One MT system (NLLB-200-distilled-600M) and one benchmark (Belebele).
- Options were not shuffled; letter-position diagnostics bound but do not remove
  letter bias.
- Cost is proxy-based: scored LLM tokens and NLLB workload counts. NLLB tokens and
  latency were not logged, so no end-to-end timing claim is made.
- The margin router uses answer keys from other languages and passages; the
  language router remains LOLO-calibrated.
- Intervals capture passage sampling and, for the margin router, threshold
  refitting — not model-seed variation. Holm adjustment covers the per-language
  tests only.
- Language tiers are our a-priori grouping; Bengali sensitivity is reported.
- No bilingual error analysis was performed, so round-trip loss cannot be
  attributed solely to NLLB.

## Citation

If you use this code, please cite the paper:

```bibtex
@inproceedings{haddaoui_external_translation,
  author    = {Haddaoui, Anas},
  title     = {When Is External Translation Worth It for Small LLMs?
               A Cost--Accuracy Profile on Belebele},
  institution = {Ibn Tofail University},
  note      = {Venue and DOI to be added upon publication}
}
```

## License

This project is open source and released under the [MIT License](LICENSE).

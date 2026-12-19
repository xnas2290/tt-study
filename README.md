# When Is External Translation Worth It for Small LLMs?

### A Cost–Accuracy Profile on Belebele

**Anas Haddaoui and Youssef Fakhri** — Ibn Tofail University, Kenitra, Morocco
(`anas.haddaoui@uit.ac.ma`, `fakhri@uit.ac.ma`)

This repository contains the code, released per-item logs, regenerated analysis
outputs, and paper assets for a study of **translate-test** (TT) as an
inference-time aid for small language models on multilingual multiple-choice
reading comprehension. Using **Belebele** and **NLLB-200-distilled-600M**, we
compare answering in the native language (direct prompting, **D**) with
translating the input into English first (**TT**), and we study when a
confidence-based gate can recover the benefit of translation while translating
fewer items.

**Release:** `v1.0-paper` (2026-12-19). See `CITATION.cff`, `ENVIRONMENT.md`, and
`paper/CORRECTIONS_vs_preview9.md`.

## Research Questions

1. **RQ1.** When does NLLB translate-test beat direct prompting, as a function of
   language resource tier and model size?
2. **RQ2.** Why — in terms of the *reading deficit* (English minus direct) and the
   *translation loss* (English minus translate-test)?
3. **RQ3.** How much of the gain can a confidence gate recover with fewer
   translations, and what does the gate cost?
4. **RQ4.** Does translation close the gap for a dialect (Moroccan Arabic,
   `ary_Arab`) relative to Modern Standard Arabic?

## Released Artifacts

- **Code and configuration:** `config.py`, `common.py`, `translate.py`, `score.py`,
  `scoring.py`, `stats.py`, `route.py`, `synth_test.py`, `tests/`.
- **Per-item logs:** `results/<model>/<condition>/<lang>.jsonl` (one row per item:
  `id`, `pid`, `gold`, `lp` over original option order, `perm`) and matching
  `*.time.jsonl` per-batch records (`id`, `n`, `sec`, `tokens`). There are 82 result
  logs and 82 timing logs: 5 models in condition D (12 languages each) and 2 models
  in condition TT (11 non-English languages each), 900 items per log (73,800 scored
  rows in total).
- **NLLB aggregate timing records:** `cache/tt/<lang>.time.json` (11 files, fields
  `sec`, `n`; see timing caveat below).
- **Regenerated analysis outputs:** `out/` from `stats.py` and `route.py`.
- **Paper assets and source:** `paper/paper.tex`, `paper/numbers.tex`,
  `paper/tables/*.tex`, `paper/figs/*.pdf`, and `paper/analysis/` (paper analysis
  scripts plus generated `results.json`, `results_review.json`, `numbers.json`,
  `error_analysis_sample.csv`). `paper/paper.tex` is the source corresponding to the
  canonical `preview-9` paper with the clarifications documented in
  `paper/CORRECTIONS_vs_preview9.md`.

## Experimental Design

### Data and Pinned Revisions

[Belebele](https://huggingface.co/datasets/facebook/belebele): 900 four-way
multiple-choice questions over 488 shared passages. The 12 language versions are
verified to be parallel in item IDs and gold labels (`common.assert_parallel`).
All Hugging Face loads pass explicit commit revisions (`config.py`):

| Asset | Identifier | Revision |
|---|---|---|
| Belebele | `facebook/belebele` | `c8e56b6fb6e58e7000e648ffb8828375ac7c059b` |
| NLLB-200 distilled 600M | `facebook/nllb-200-distilled-600M` | `f8d333a098d19b4fd9a8b18f94170487ad3f821d` |
| Qwen3-1.7B | `Qwen/Qwen3-1.7B` | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` |
| Qwen3-4B | `Qwen/Qwen3-4B` | `1cfa9a7208912126459214e8b04321603b3df60c` |
| Qwen3-8B (4-bit) | `Qwen/Qwen3-8B` | `b968826d9c46dd6066d109eabc6255188de91218` |
| Llama-3.2-3B-Instruct | `meta-llama/Llama-3.2-3B-Instruct` | `0cb88a4f764b7a12671c53f0838cd831a0843b95` |
| Gemma-3-4B-it | `google/gemma-3-4b-it` | `093f9f388b31de276ce2de164bdc2081324b9767` |
| Llama-3.1-8B-Instruct (optional overlap check) | `meta-llama/Llama-3.1-8B-Instruct` | `0e9e39f249a16976918f6564b8830bc894c89659` |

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
Inference runs were performed on NVIDIA T4 GPUs via Google Colab; the original
Colab package versions were not logged (see `ENVIRONMENT.md`).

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

### Scoring (`score.py`, `scoring.py`)

Each item is rendered in the model's chat template (thinking disabled). One forward
pass per item scores the four answer letters at the first answer position (no
generation), with `float16` as the default dtype:

1. For each letter `A`–`D`, find every token ID whose decoded text is that bare
   letter with or without a leading space (`scoring.letter_token_ids`);
2. take the **log-sum-exp** of the logits at the first answer position over those
   token IDs;
3. apply a four-way **log-softmax** to obtain log-probabilities `lp` in original
   option order (when options are permuted, probabilities are mapped back to
   original order before storing).

Exact top-2 ties go to the earlier letter (numpy/torch `argmax` first maximum).
Across the 73,800 scored rows there are 314 exact top-2 ties (293 D, 21 TT); using
the opposite tie rule changes no model's macro direct accuracy by more than 0.1
point (maximum 0.07 points; `out/tie_diagnostics.csv`). Batches are formed by
length under a padded-token budget (`budget` in `config.py`; 8,192 for 1.7B, 4,096
for 4B/Llama/Gemma, 3,072 for Qwen3-8B 4-bit). All stages resume from disk.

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

**Timing caveat.** `translate.py` writes an aggregate `cache/tt/<lang>.time.json`
(`sec`, `n`) per language; the 11 archived files sum to 1,157.98 s (96.9–115.9 s
per language over 900 items each; `out/nllb_timing_recorded.csv`). Each aggregate
includes cache hits and warm-up, and NLLB token counts and per-segment latency were
not logged. These timings are released for transparency but are **not** used in the
paper's cost model, which relies on hardware-neutral proxies and reports no
end-to-end seconds. Per-token LLM throughput varied by up to 1.64× within a
model/condition across logged runs (`out/runtime_throughput_summary.csv`), matching
the paper's "up to 1.6×".

## Analysis

All statistics are computed from the per-item letter log-probability logs by
`stats.py` and `route.py`, clustered on passage (488 clusters). The paper's tables,
figures and number macros are produced by `paper/analysis/` from the same logs.

### Paired Accuracy and Uncertainty (`stats.py`)

- **Passage-cluster bootstrap:** 2,000 resamples of the 488 passages (seed 12345);
  one resample is shared across languages, models and conditions so paired
  differences are exact. Reported intervals are 95% percentile CIs.
- **Per-language TT vs D tests:** passage-level sign-flip test with 10^5 sign flips
  (two-sided, seed 99, shared sequential RNG stream across languages),
  Holm-adjusted over the 11 languages of each model.
- **GEE check:** logistic GEE with exchangeable within-passage correlation, fitted
  per model and tier: `correct ~ condition + language`; reports the odds ratio (OR)
  of TT vs D.
- **Benefit decomposition:** `Delta = TT - D = reading deficit (EN - D) - translation loss (EN - TT)`.
  We report Spearman's rho between direct accuracy and `Delta` across the 22
  model-language pairs, plus a passage split-half check (direct accuracy on one
  random half of passages vs `Delta` on the other half, 200 splits, seed 7).
- **Letter-position diagnostics (not a substitute for shuffled options):** delta by
  gold letter, letter-balanced accuracy (mean over the four gold letters), a
  label-free prior correction (subtracting each letter's mean log-probability per
  language and condition), the predicted-letter distribution, and exact top-2 tie
  sensitivity to the tie rule (`tie_diagnostics.csv`).
- **Tier sensitivity:** moving Bengali (`ben_Beng`) from low to mid tier.
- **Direct profile:** D accuracy by tier, English accuracy, top predicted letter on
  the low tier for all five models, per-language direct accuracy; scored tokens per
  item and ratios relative to English; Moroccan Arabic vs Modern Standard Arabic
  gaps; gold-letter distribution; logged runtime/throughput summaries; recorded
  aggregate NLLB timings.

### Margin Router and Cost Model (`route.py`)

The direct pass yields a margin `m = l_(1) - l_(2)` (top-1 minus top-2
log-probability). The **margin router** translates an item iff `m < tau`.

- **Passage-disjoint threshold selection:** Belebele is parallel, so a plain
  leave-one-language-out split would calibrate `tau` on translations of the same
  questions it is later tested on. Passages are split into `K = 5` folds (seed
  2026; all translations of a passage share a fold). For held-out language `l` and
  fold `f`, `tau` maximises pooled accuracy minus `lambda * translation rate` over
  the other ten languages and the other four folds, and is applied to the fold-`f`
  items of `l`. Candidate thresholds come from a 2,001-point quantile grid of pooled
  unlabelled margins; only calibration cells' answer keys enter the objective
  (label-disjoint, but transductive in the margin distribution). Default
  `lambda = 0.05`, with a sweep over `{0, 0.02, 0.05, 0.10, 0.20}`. A global
  threshold curve (not cross-validated) is also written to
  `router_pareto_global.csv`.
- **Nested bootstrap:** in every passage-bootstrap replicate, `tau` is re-selected
  with the fold assignment fixed, so router intervals include calibration variance.
  A fixed-threshold interval (threshold frozen at the full-sample estimate) is
  reported alongside for comparison. Plain LOLO (grid and exact) is reported for
  comparison, as is the sensitivity to 20 random fold partitions (seeds 100–119;
  4B accuracy 69.79–69.91%, 1.7B 53.77–54.25%).
- **Language router:** translates a whole language iff its mean margin is below a
  LOLO threshold (ten calibration points); it is **not** passage-disjoint and is
  reported as a baseline only.
- **Baselines:** always-D, always-TT, random routing at the router's per-language
  rates (closed-form expectation), translating the pre-defined low tier only, the
  best static language policy chosen with test labels, and an oracle that
  translates exactly where TT fixes a D error. The last two are label-informed
  upper bounds and are marked as such.
- **Random token formula (Table IV):** random routing pays only the selected pass.
  The paper's Table IV token column uses the macro closed form
  `(1 - mean(rate)) * mean(t_D) + mean(rate) * mean(t_TT)` (274.19 → 274 for 1.7B;
  326.53 → 327 for 4B), matching the paper. `router_cost.csv` also reports the
  exact per-language mixture `mean_l((1 - rate_l) tD_l + rate_l tT_l)` as a
  diagnostic (`tok_random_per_language_mix`, 271.28 / 311.32). Random accuracy in
  Table IV is the mean of per-language exact random mixtures.
- **Cost model (hardware-neutral; no seconds):** padded LLM input tokens per item
  from the batch logs (`t_D`, `t_TT`); NLLB workload in unique passages translated
  (a passage is translated when either of its questions is routed) and
  question–option blocks translated (one per item); and the break-even NLLB cost
  per item `c`. Always-TT is cheaper than D iff `c < t_D - t_TT`. A router with
  item rate `rho` and passage share `rho_N` is cheaper than always-TT iff
  `c > (t_D - (1 - rho) t_TT) / (1 - rho_N)`; `route.py` reports the bounds using
  both the item rate and the passage rate. NLLB timings in `cache/tt/*.time.json`
  are aggregate, include cache hits/warm-up, and are excluded from this model;
  these are proxies, not deployment costs.

## Repository Structure

```
.
├── config.py                 # Languages, tiers, models, pinned revisions, prompts, paths, seeds
├── common.py                 # Belebele loading, parallel-data check, prompts, log IO
├── translate.py              # NLLB translation cache (TT), timing record, optional helpers
├── score.py                  # Letter-logit scoring for D, TT and optional conditions
├── scoring.py                # Pure-Python scoring helpers (logsumexp + log-softmax)
├── route.py                  # Passage-disjoint margin router, baselines, workload and cost model
├── stats.py                  # Cluster bootstrap, sign-flip tests, GEE, decomposition, bias checks
├── synth_test.py             # GPU-free generator of synthetic logs for smoke testing
├── tests/                    # pytest suite (methods, router/cost, scoring, paper consistency)
├── paper/
│   ├── paper.tex             # Paper source (two-author block, GitHub release link)
│   ├── numbers.tex           # Generated number macros (~759)
│   ├── tables/, figs/        # Generated LaTeX tables and vector figures
│   ├── CORRECTIONS_vs_preview9.md
│   └── analysis/             # Paper analysis scripts, results JSONs, error-analysis sheet
├── results/                  # Released per-item logs and per-batch timing logs
├── cache/tt/*.time.json      # Released aggregate NLLB timing records
├── out/                      # Regenerated CSV/TXT outputs from stats.py and route.py
├── requirements.txt          # Pinned full inference + analysis environment
├── requirements-analysis.txt # Pinned CPU-only analysis environment (verified)
├── ENVIRONMENT.md            # Versions, revisions, determinism, release metadata
├── CITATION.cff
├── Makefile
├── LICENSE                   # MIT
└── README.md
```

Artifacts are written under the project root (overridable via `PROJ_ROOT`):

- `cache/belebele/` — cached Belebele splits (JSONL; not tracked, downloaded from
  the pinned Hub revision)
- `cache/tt/` — NLLB translations (JSON, not tracked) and aggregate timing JSONs
  (`*.time.json`, tracked for the 11 non-English languages)
- `results/<model>/<condition>/<lang>.jsonl` — per-item log-probabilities
- `results/<model>/<condition>/<lang>.time.jsonl` — per-batch timings/tokens
- `out/` — CSV/TXT outputs from `stats.py` and `route.py`
- `paper/` — paper source, assets, and paper-analysis scripts/outputs

## Reproducing the Paper

### Option A — From the released logs (CPU only, no GPU/torch)

Install the verified analysis environment and regenerate everything from the
released `results/` and `cache/tt/*.time.json`:

```bash
pip install -r requirements-analysis.txt

# 1. Repository analysis CSVs (stats.py then route.py; ~minutes)
python stats.py
python route.py --lam 0.05

# 2. Paper JSON results and assets (figures, tables, numbers.tex)
python paper/analysis/analysis.py --data results --out paper/analysis/results.json
python paper/analysis/analysis_review.py --data results --out paper/analysis/results_review.json --csv paper/analysis/error_analysis_sample.csv
python paper/analysis/make_assets.py --results paper/analysis/results.json --review paper/analysis/results_review.json --out paper

# 3. Unit + paper-number regression tests
python -m pytest -q
```

The same sequence is available as `make analysis paper test` (or `make all`).
Note that regenerating `paper/figs/*.pdf` can change PDF metadata bytes depending
on the local matplotlib/font builds; the numeric tables and `numbers.tex` are
deterministic under the pinned analysis environment.

### Option B — Full inference pipeline from scratch (GPU)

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

# 4. Regenerate paper JSON results and assets
make paper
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
```

GPU-free synthetic smoke flow (writes synthetic logs under `/tmp/synth`):

```bash
rm -rf /tmp/synth
PROJ_ROOT=/tmp/synth python synth_test.py
PROJ_ROOT=/tmp/synth python stats.py
PROJ_ROOT=/tmp/synth python route.py --lam 0.05
```

### Output Files

`stats.py` writes to `out/`:

- `per_language_D_vs_TT.csv`, `signflip_holm.csv`, `tier_D_vs_TT.csv`,
  `gee_odds_ratios.csv`, `gee_summary.txt`, `decomposition.csv`,
  `spearman_correlations.csv`, `split_half_spearman.csv`
- `letter_diagnostics.csv`, `letter_prediction_distribution.csv`
- `direct_profile.csv`, `direct_per_language.csv`,
  `tier_sensitivity_bengali_mid.csv`, `gold_letter_distribution.csv`,
  `dialect_moroccan_arabic.csv`
- `tokens_per_item.csv`, `cost_by_language.csv`
- `runtime_logs.csv`, `runtime_throughput_summary.csv`, `tie_diagnostics.csv`
- `nllb_timing_recorded.csv` (emitted when `cache/tt/*.time.json` is present)

`route.py` writes to `out/`:

- `router_protocol_comparison.csv` (plain LOLO exact/grid vs passage-disjoint
  fixed-threshold and nested bootstrap)
- `router_summary_lam0.05.csv`, `router_summary_lam<lam>.csv`
- `router_lambda_sweep.csv`, `router_by_lang_lam0.05.csv`, `router_diagnostics.csv`
- `router_workload.csv`, `router_fold_sensitivity.csv`, `router_cost.csv`,
  `router_pareto_global.csv`

`paper/analysis/` writes `paper/analysis/results.json`,
`paper/analysis/results_review.json`, `paper/analysis/numbers.json`,
`paper/analysis/error_analysis_sample.csv`, and regenerates `paper/numbers.tex`,
`paper/tables/*.tex`, and `paper/figs/*.pdf`.

## Implementation Notes

- **Answer-letter tokenisation.** `score.py` prints the resolved token IDs for A–D
  at startup; these should be checked for any new tokenizer. `scoring.py` exposes
  the pure helpers used by the scorer and unit tests.
- **Numerical stability.** Gemma-3 can produce non-finite logits in fp16; the
  scorer raises and suggests `--dtype bfloat16` (or `float32`).
- **Memory budget.** Reduce `budget` in `config.py` if a model runs out of memory.
- **Option-order consistency.** Stored log-probabilities are always mapped back to
  original option order, so shuffled and unshuffled runs would be directly
  comparable; the analysis scripts currently accept only original-order logs.
- **Runtime.** The nested passage-disjoint bootstrap in `route.py` and
  `paper/analysis/analysis_review.py` are the slowest CPU steps (a few minutes for
  the two TT models).
- **Tie diagnostics.** `tie_diagnostics.csv` checks exact top-2 ties in the stored
  rounded log-probabilities; all released logs resolve ties toward the earlier
  letter, as documented in the paper and `scoring.py`.

## Limitations

- TT covers two sizes from one model family; Qwen3-8B, Llama-3.2-3B and Gemma-3-4B
  are direct-only references.
- One MT system (NLLB-200-distilled-600M) and one benchmark (Belebele).
- Options were not shuffled; letter-position diagnostics bound but do not remove
  letter bias.
- Cost is proxy-based: scored LLM tokens and NLLB workload counts. Aggregate NLLB
  wall-clock timings exist but include cache hits and warm-up; NLLB token counts
  and per-segment latency were not logged, so no end-to-end timing claim is made.
- The margin router uses answer keys from other languages and passages; the
  language router remains LOLO-calibrated.
- Intervals capture passage sampling and, for the margin router, threshold
  refitting — not model-seed variation. Holm adjustment covers the per-language
  tests only.
- Language tiers are our a-priori grouping; Bengali sensitivity is reported.
- No bilingual error analysis was performed, so round-trip loss cannot be
  attributed solely to NLLB.
- Original Colab package versions were not recorded; `requirements.txt` pins a
  reproduction environment checked on 2026-12-19 (see `ENVIRONMENT.md`).

## Citation

If you use this code, logs, or analysis, please cite the paper and this release:

```bibtex
@misc{haddaoui2026externaltranslation,
  author       = {Haddaoui, Anas and Fakhri, Youssef},
  title        = {When Is External Translation Worth It for Small LLMs?
                  A Cost--Accuracy Profile on Belebele},
  year         = {2026},
  institution  = {Ibn Tofail University},
  howpublished = {GitHub repository, release v1.0-paper},
  url          = {https://github.com/xnas2290/tt-study},
  note         = {Venue and DOI to be added upon publication}
}
```

## License

This project is open source and released under the [MIT License](LICENSE).

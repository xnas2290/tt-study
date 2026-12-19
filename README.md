# When Is External Translation Worth It for Small LLMs?

An empirical study of machine translation as an inference-time aid for multilingual
multiple-choice reading comprehension in small language models, evaluated on
**Belebele** with **NLLB-200** as the external translator.

## Overview

Small open-weight LLMs often struggle to read passages and questions in lower-resource
languages. A natural remedy is to translate the task into English *before* answering,
either with the model itself or with a dedicated translation model. Translation is not
free, however: it adds latency, can introduce translation artefacts, and may be
unnecessary when the model can already read the source language well.

This repository contains the full experimental pipeline used to quantify that trade-off:

- **Does translating to English help?** We compare answering in the native language
  against answering on an NLLB-translated English version of the same items.
- **Where does it help?** Effects are stratified by language resource tier (high, mid, low).
- **Is the gain real?** Controls for option-position bias, instruction language, and
  translation noise floor are included, and all comparisons are paired at the item level.
- **When is it worth paying for?** A confidence-based router decides per item whether
  translation is needed, trading accuracy against translation rate and latency.

## Experimental Design

### Data

[Belebele](https://huggingface.co/datasets/facebook/belebele) (900 four-way
multiple-choice questions across 488 shared passages per language). All language
versions are verified to have identical item IDs and gold labels (`common.assert_parallel`).

### Languages and Resource Tiers

Twelve languages are grouped into resource tiers that are defined independently of the
experimental outcomes, following model-independent resource classifications (e.g.,
NLLB / Joshi et al.). The concrete assignment is a design choice fixed in `config.py`:

| Tier | Languages |
|------|-----------|
| Reference | `eng_Latn` |
| High | `fra_Latn`, `zho_Hans`, `rus_Cyrl` |
| Mid | `arb_Arab`, `hin_Deva`, `tur_Latn` |
| Low | `ary_Arab`, `swh_Latn`, `yor_Latn`, `amh_Ethi`, `ben_Beng` |

### Models

Small instruction-tuned LLMs (1.7B–8B parameters) from three model families:

| Key | Hugging Face model | Params (B) |
|-----|--------------------|-----------|
| `qwen3-1.7b` | `Qwen/Qwen3-1.7B` | 1.7 |
| `qwen3-4b` | `Qwen/Qwen3-4B` | 4.0 |
| `qwen3-8b-4bit` | `Qwen/Qwen3-8B` (4-bit) | 8.2 |
| `llama3.2-3b` | `meta-llama/Llama-3.2-3B-Instruct` | 3.2 |
| `gemma3-4b` | `google/gemma-3-4b-it` | 4.3 |
| `llama3.1-8b-4bit` | `meta-llama/Llama-3.1-8B-Instruct` (4-bit) | 8.0 |

Llama 3.1 8B is included as an overlap model with prior work for sanity-checking
absolute accuracy levels.

### Conditions

| Condition | Input text | Instruction | Purpose |
|-----------|------------|-------------|---------|
| `D` | Native language *L* | English | Direct (native) reading; `eng_Latn` gives the English upper bound |
| `TT` | NLLB translation *L* → English | English | Translate-then-test |
| `Dloc` | Native language *L* | Localised into *L* | Instruction-language control (factorial languages) |
| `RT` | English round-tripped `eng → fra → eng` | English | Translation noise floor |

A `--shuffle` variant (`D-shuf`, `TT-shuf`, …) permutes option order per item with a
seeded deterministic permutation, controlling for option-letter bias. All stored
log-probabilities are mapped back to the original option order.

Scoring is performed in a single forward pass per item: the model assigns probability
to each answer letter via the log-sum-exp of the letter's token variants (with and
without leading whitespace), producing a four-way categorical distribution over A–D.
No text generation is required.

### Translation Procedure (`translate.py`)

- Translator: `facebook/nllb-200-distilled-600M` (beam size 2, fp16).
- Passages are sentence-split and translated sentence-by-sentence, then re-joined;
  each unique passage is translated once.
- Questions and each answer option are translated as **separate** segments, since joint
  translation with delimiters is brittle with NLLB and can silently misalign options.
- Every translation is cached on disk; repeated runs are resumable and idempotent.
- Per-language translation wall-clock time is recorded for the cost analysis.

## Analysis

### Paired Accuracy and Confidence Intervals (`stats.py`)

Because several questions share a passage, all uncertainty estimates are clustered on
passage (488 clusters):

- **Primary:** cluster-bootstrap 95% CIs (2,000 resamples) for accuracy in each
  condition and for paired `TT − D` differences on the same resamples.
- **Secondary:** exact McNemar test on discordant pairs, with Holm correction across
  languages.
- **Regression:** GEE logistic regression with exchangeable within-passage correlation,
  modelling `correct ~ tt * tier + tt * log(params) + model`. This is a
  population-averaged model. For subject-specific inference, the corresponding
  mixed-effects specification with random intercepts for passage and language is:

  ```r
  library(lme4)
  m <- glmer(correct ~ tt * tier + tt * log_params + model + (1 | pid) + (1 | lang),
             data = d, family = binomial)
  ```
- **Bias check:** original vs. shuffled-option accuracy per model, condition, and language.

### Translation Router (`route.py`)

A lightweight routing policy that translates an item only when the direct-pass
confidence margin (top-1 minus top-2 letter log-probability) falls below a threshold
τ. Because the direct pass is always computed, the router saves only translation and
second-pass scoring cost.

- τ is selected **leave-one-language-out (LOLO)** to avoid optimistic bias.
- Baselines: always-direct, always-translate, random routing at the same translation
  rate, a language-level router, and an oracle.
- The objective trades accuracy against cost: `accuracy − λ · translation_rate`.
- Outputs include per-language accuracy, translation rate, estimated milliseconds per
  item, margin diagnostics, and AUROC of the margin as a predictor of direct-pass
  correctness.

## Repository Structure

```
.
├── config.py        # Languages, tiers, models, prompts, paths, seed
├── common.py        # Belebele loading, parallel-data checks, prompt construction, result IO
├── translate.py     # NLLB translation: TT cache, localised instructions, round-trip control
├── score.py         # Letter-logit scoring across conditions, models, languages
├── route.py         # Confidence-based translation router and cost analysis
├── stats.py         # Cluster bootstrap, McNemar, GEE, option-bias checks
├── synth_test.py    # GPU-free sanity test of the analysis pipeline on synthetic data
└── requirements.txt
```

Artifacts are written under the project root (overridable via `PROJ_ROOT`):

- `cache/belebele/` — cached Belebele splits (JSONL)
- `cache/tt/` — NLLB translations and per-language timings
- `cache/instr.json`, `cache/rt/` — localised instructions; round-trip translations
- `results/<model>/<condition>/<lang>.jsonl` — per-item log-probabilities and timings
- `out/` — CSV/TXT tables and regression summaries

## Setup

```bash
pip install -r requirements.txt
huggingface-cli login   # required for gated models (Llama, Gemma)
```

Experiments were designed for a single 16 GB GPU (e.g. T4 on Kaggle/Colab).

## Running the Pipeline

All stages are resumable: existing cache entries and completed result rows are skipped.

```bash
# 1. Verify that all language splits are parallel in IDs and gold labels
python -c "from common import assert_parallel; assert_parallel()"

# 2. Build translation caches
python translate.py --langs all        # native -> English for the 11 non-English languages
python translate.py --instr            # localised instructions for the factorial languages
python translate.py --roundtrip        # English -> French -> English noise-floor control

# 3. Score models (start with a small smoke test)
python score.py --model qwen3-1.7b --cond D --langs eng_Latn,fra_Latn --limit 100
for m in qwen3-1.7b qwen3-4b llama3.2-3b gemma3-4b; do
  python score.py --model "$m" --cond D  --langs all
  python score.py --model "$m" --cond TT --langs all
done

# Optional extensions
python score.py --model qwen3-8b-4bit --cond D  --langs all
python score.py --model qwen3-8b-4bit --cond TT --langs all
python score.py --model qwen3-4b --cond Dloc
python score.py --model qwen3-4b --cond RT
python score.py --model qwen3-4b --cond D --shuffle \
  --langs eng_Latn,fra_Latn,ary_Arab,swh_Latn

# 4. Analysis
python route.py --lam 0.05
python stats.py
```

GPU-free sanity check of the analysis pipeline:

```bash
PROJ_ROOT=/tmp/synth python synth_test.py
```

## Implementation Notes

- **Answer-letter tokenisation.** The scorer uses log-sum-exp over all token variants
  whose decoded text is the bare letter (with or without a leading space). `score.py`
  prints the resolved token IDs on startup; these should be verified for each new
  tokenizer.
- **Numerical stability.** Gemma-3 can produce non-finite logits in fp16; the scorer
  detects this and aborts with a suggestion to switch to `--dtype bfloat16` (or
  `float32`).
- **Memory budget.** `budget` in `config.py` caps padded tokens per forward batch.
  Reduce it if a model runs out of memory.
- **Throughput.** Each run prints tokens per second and maximum sequence length, which
  can be used to estimate total GPU-hours.
- **Option-order consistency.** Deterministic permutations are derived from the item
  ID and seed; stored log-probabilities are always in original option order, so
  shuffled and unshuffled runs are directly comparable.

## Limitations

- The study covers four-way multiple-choice reading comprehension (Belebele) and one
  external translator (NLLB-200 distilled 600M); results may differ for open-ended
  generation or stronger translation systems.
- Router cost estimates use measured wall-clock time for translation and scoring;
  they are hardware-dependent and should be compared relatively rather than as
  absolute latency claims.
- The GEE in `stats.py` is population-averaged. For subject-specific inference with
  random intercepts for both passage and language, a mixed-effects logistic model
  (e.g. `lme4::glmer`) should be fitted separately.

## License

No license has been specified for this repository. Please contact the author before
reusing the code or results.

# Environment, data revisions, and determinism

## Released code/artifacts

- Release tag: `v1.0-paper` (matches the paper's Ethics and data statement).
- Released per-item logs: `results/<model>/<condition>/<lang>.jsonl` and
  `results/<model>/<condition>/<lang>.time.jsonl` (5 direct models, 2 translate-test
  models, 82 result logs and 82 timing logs, 900 items per log, 73,800 scored rows).
- Released NLLB aggregate per-language timing records: `cache/tt/<lang>.time.json`
  (11 files, one per non-English language).
- Released analysis outputs: `out/` (from `stats.py` and `route.py`) and `paper/`
  (paper source, `numbers.tex`, generated figures/tables, and the paper analysis
  scripts and JSON results).

## Hardware and runtime package versions

- Inference logs were produced on NVIDIA T4 GPUs via Google Colab.
- The original Colab Python and package versions were **not logged**. At the time
  the logs were created, `requirements.txt` was unpinned; the exact versions used
  for the original inference runs are therefore unknown and cannot be recovered
  from the logs.
- `requirements.txt` lists exact package versions pinned on 2026-12-19 for a fresh
  inference/analysis environment. These pins were not re-executed on a GPU as part
  of releasing the logs; they record the intended reproduction environment. Select
  a PyTorch/CUDA build compatible with your GPU and driver.

## Verified analysis environment

The released analysis outputs (`out/`, `paper/analysis/results*.json`, `paper/`
assets, and the test suite) were regenerated from the released logs on
2026-12-19 with Python 3.14.6 (Anaconda, Linux x86_64) and these exact top-level
versions (also pinned in `requirements-analysis.txt`):

| Package | Version |
|---|---|
| numpy | 2.4.6 |
| pandas | 3.0.3 |
| scipy | 1.18.0 |
| scikit-learn | 1.9.0 |
| statsmodels | 0.14.6 |
| matplotlib | 3.11.0 |
| pytest | 9.0.3 |

## Pinned source revisions (`config.py`)

All Hugging Face Hub loads pass an explicit `revision` commit SHA:

| Asset | Identifier | Revision |
|---|---|---|
| Belebele | `facebook/belebele` | `c8e56b6fb6e58e7000e648ffb8828375ac7c059b` |
| NLLB-200 distilled 600M | `facebook/nllb-200-distilled-600M` | `f8d333a098d19b4fd9a8b18f94170487ad3f821d` |
| Qwen3-1.7B | `Qwen/Qwen3-1.7B` | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` |
| Qwen3-4B | `Qwen/Qwen3-4B` | `1cfa9a7208912126459214e8b04321603b3df60c` |
| Qwen3-8B (4-bit) | `Qwen/Qwen3-8B` | `b968826d9c46dd6066d109eabc6255188de91218` |
| Llama-3.2-3B-Instruct | `meta-llama/Llama-3.2-3B-Instruct` | `0cb88a4f764b7a12671c53f0838cd831a0843b95` |
| Gemma-3-4B-it | `google/gemma-3-4b-it` | `093f9f388b31de276ce2de164bdc2081324b9767` |
| Llama-3.1-8B-Instruct (optional overlap check, not in paper) | `meta-llama/Llama-3.1-8B-Instruct` | `0e9e39f249a16976918f6564b8830bc894c89659` |

## Determinism

- Inference: scorer uses one forward pass per item with `float16` default dtype and
  deterministic greedy next-token readout (no sampling); option permutation is
  deterministic per item ID (`SEED = 13`; paper runs did not shuffle options).
- Bootstrap: 2,000 passage-cluster resamples, seed `12345` (`stats.py` and
  `route.py` share the same resample matrix).
- Sign-flip tests: 100,000 two-sided passage-level sign flips, seed `99`, sequential
  RNG stream across the 11 non-English languages, Holm adjustment per model.
- Margin router: 5 passage folds, seed `2026`; 2,001-point pooled quantile grid;
  default `lambda = 0.05`; 20 random fold partitions use seeds `100..119`.
- Split-half decomposition check: 200 splits, seed `7`.
- Exact top-2 ties in stored log-probabilities go to the earlier letter; tie-rule
  sensitivity max is 0.07 accuracy points across models.

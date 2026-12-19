# When is external translation worth it for small LLMs? (Belebele + NLLB)

## Run order (Kaggle/Colab T4; every step resumes from disk cache)
```bash
pip install -q -r requirements.txt            # then huggingface-cli login (Llama, Gemma are gated)
python -c "from common import assert_parallel; assert_parallel()"   # DAY 1: ids/gold parallel across 12 langs
python translate.py --langs all               # TT cache (NLLB). Time it: ms/item is a paper number
python translate.py --instr ; python translate.py --roundtrip
# smoke test, then full runs (print letter-token ids and eyeball them!)
python score.py --model qwen3-1.7b --cond D --langs eng_Latn,fra_Latn --limit 100
for m in qwen3-1.7b qwen3-4b llama3.2-3b gemma3-4b; do
  python score.py --model $m --cond D  --langs all
  python score.py --model $m --cond TT --langs all
done
python score.py --model qwen3-8b-4bit --cond D --langs all   # optional, then TT
python score.py --model qwen3-4b --cond Dloc ; python score.py --model qwen3-4b --cond RT
python score.py --model qwen3-4b --cond D --shuffle --langs eng_Latn,fra_Latn,ary_Arab,swh_Latn
python route.py --lam 0.05 ; python stats.py
PROJ_ROOT=/tmp/synth python synth_test.py     # no-GPU sanity test of route.py/stats.py
```
## Things to check on day 1 (I could not run models in my sandbox)
* `letter token ids` printout: each letter must map to sensible tokens for every tokenizer.
* Gemma-3 in fp16 can give non-finite logits (the scorer raises): rerun with `--dtype bfloat16` (slow on T4, unverified).
* Gemma-3-4b-it may load as a multimodal class under `AutoModelForCausalLM` depending on your transformers version (unverified).
* Qwen3 sanity: English accuracy should be high (RAAI reports about 80-88% tier-level EN accuracy for Qwen3-4B on other languages;
  your eng_Latn should be at or above that). Much lower means a prompt/tokenizer bug.
* Throughput: read the `tok/s` printout, then re-estimate total GPU-hours. Tune `budget` in config.py (OOM -> halve).

## True mixed model (R), if you want to claim "mixed-effects"
`stats.py` uses GEE clustered on passage (population-averaged). For random intercepts for passage AND language:
```r
library(lme4)
m <- glmer(correct ~ tt*tier + tt*log_params + model + (1|pid) + (1|lang), data=d, family=binomial)
```
(export the long table from `load_results()`; with 80k rows this can take minutes.)

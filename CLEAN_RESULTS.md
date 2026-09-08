# Kit results on the uncontaminated subset

`clean_subset.py` · 2026-09-08T22:05:21


387 of 821 items (47%) have no answer sentence in `a4_v2.jsonl`. Scores below use only those.


> These numbers are NOT comparable with full-set numbers: the clean items are not a neutral sample of the kit. Compare rows in this table only with each other.


| task | clean / total | ours/final.pt | ours/final.pt k3 | pythia-410m | SmolLM2-360M | Qwen2.5-0.5B | gpt2 | gpt2-medium | gpt2-medium k3 |
|---|---|---|---|---|---|---|---|---|---|
| chain_section:bns | 23/60 | 73.9% | 73.9% | 17.4% | 30.4% | 34.8% | 30.4% | 26.1% | 34.8% |
| cloze:bns | 0/38 ** | – | – | – | – | – | – | – | – |
| cloze:bnss | 0/60 ** | – | – | – | – | – | – | – | – |
| cloze:bsa | 0/28 ** | – | – | – | – | – | – | – | – |
| cloze:crpc | 41/60 | 36.6% | 34.1% | 26.8% | 36.6% | 34.1% | 24.4% | 31.7% | 34.1% |
| cloze:evid | 23/32 | 78.3% | 78.3% | 21.7% | 56.5% | 52.2% | 26.1% | 39.1% | 39.1% |
| cloze:ipc | 41/50 | 31.7% | 39.0% | 14.6% | 36.6% | 39.0% | 17.1% | 24.4% | 24.4% |
| code_id | 60/60 | 51.7% | 33.3% | 51.7% | 50.0% | 58.3% | 48.3% | 43.3% | 30.0% |
| illustration:bns | 42/48 | 21.4% | 28.6% | 52.4% | 26.2% | 40.5% | 21.4% | 33.3% | 35.7% |
| illustration:bsa | 55/60 | 29.1% | 49.1% | 47.3% | 41.8% | 41.8% | 30.9% | 36.4% | 45.5% |
| illustration:ipc | 51/55 | 62.7% | 54.9% | 35.3% | 47.1% | 56.9% | 33.3% | 45.1% | 52.9% |
| mapping:ipc_bns | 50/210 | 88.0% | 90.0% | 50.0% | 0.0% | 0.0% | 58.0% | 58.0% | 56.0% |
| punishment | 1/60 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| **MEAN (clean tasks)** |  | 50.4% | 50.9% | 38.2% | 35.7% | 39.8% | 33.9% | 38.8% | 39.8% |

**Tasks with no clean items left:** `cloze:bns`, `cloze:bnss`, `cloze:bsa`. These cannot be reported for any A4-trained model.

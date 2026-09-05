# Round 1 results

`legalslm/legal-slm-336m` — 332.4M parameters (298.9M non-embedding), 12.198B tokens, 36.7 per parameter.

RMSNorm + RoPE + SwiGLU + GQA(16q/4kv), tied embeddings


## Bits per byte (context 1024, lower is better)

| model | params | general | global_legal | indian_legal | statutes |
|---|---|---|---|---|---|
| Qwen/Qwen2.5-0.5B | 494M | 0.8346 | 1.2951 | 0.9319 | 0.6719 |
| EleutherAI/pythia-410m | 405M | 0.8917 | 1.2655 | 0.9903 | 0.7877 |
| HuggingFaceTB/SmolLM2-360M | 362M | 0.8002 | 1.3669 | 0.9851 | 0.7696 |
| openai-community/gpt2-medium | 355M | 0.9264 | 1.5731 | 1.0195 | 0.7574 |
| **ours/predecay.pt** | 332M | 1.0449 | 1.3613 | 0.7434 | 0.5885 |
| **ours/final.pt** | 332M | 1.0332 | 1.3249 | 0.6444 | 0.5029 |
| openai-community/gpt2 | 124M | 1.0123 | 1.8129 | 1.1133 | 0.8569 |

## Margin against the best external model

| slice | ours | best external | | verdict |
|---|---|---|---|---|
| general | 1.0332 | 0.8002 | HuggingFaceTB/SmolLM2-360M (362M) | we lose 29.1% |
| global_legal | 1.3249 | 1.2655 | EleutherAI/pythia-410m (405M) | we lose 4.7% |
| indian_legal | 0.6444 | 0.9319 | Qwen/Qwen2.5-0.5B (494M) | **we win 30.9%** |
| statutes | 0.5029 | 0.6719 | Qwen/Qwen2.5-0.5B (494M) | **we win 25.2%** |

## What the anneal did

| slice | predecay | final | delta |
|---|---|---|---|
| general | 1.0449 | 1.0332 | -0.0116 |
| global_legal | 1.3613 | 1.3249 | -0.0364 |
| indian_legal | 0.7434 | 0.6444 | -0.0990 |
| statutes | 0.5885 | 0.5029 | -0.0856 |

## Citation hallucination (free-form generation, 40 prompts)

| model | emitted | real | invented | rate | 95% CI |
|---|---|---|---|---|---|
| legal-slm-336m | 18 | 17 | 1 | 5.6% | 1.0–25.8% |
| gpt2-medium | 9 | 4 | 5 | 55.6% | 26.7–81.1% |
| Qwen2.5-0.5B | 4 | 4 | 0 | 0.0% | 0.0–49.0% |

`emitted` is a behaviour, not a denominator — all three saw the same 40 prompts. A model that never cites scores a perfect 0%, so read the pair, not the rate.


## Caveats

- Contamination is asymmetric and favours the external models. This corpus was decontaminated against these exact eval sets (415,481 documents removed, and the packer asserts none reached a shard). The comparison models have no such guarantee, and pile-of-law and Indian Kanoon scrapes are plausible in several of their pretraining sets. Our margins are a LOWER bound; theirs may include memorisation.
- Every model is scored at the same context, ours included. BPB falls as context grows, so scoring an 8192-context model at its native length against ours at 1024 would measure window size. Handicapping the longer-context models is the conservative direction.
- We are the weakest model here on general text. That is the cost of the corpus mixture and is reported at the same prominence as the wins.
- predecay.pt beats final.pt on outcome prediction. BPB improved on every slice while that task lost ground: compression and usefulness are different measurements.

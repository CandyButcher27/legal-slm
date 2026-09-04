---
license: other
language: [en]
tags: [legal, india, small-language-model, pretrained-from-scratch]
---

# legal-slm-336m

A 336M-parameter decoder-only language model pretrained from scratch on Indian
legal text. **Private — the training corpus contains text from gated sources
(NyayaAnumana, IL-TUR) whose terms do not permit redistribution.**

Not instruction-tuned. This is a base model.

## Headline result

Bits per byte on held-out text, all models scored at context 1024 with identical
documents and byte accounting. Lower is better.

| model | params | general | global_legal | **indian_legal** | **statutes** |
|---|---|---|---|---|---|
| Qwen2.5-0.5B | 494M | 0.8346 | 1.2951 | 0.9319 | 0.6719 |
| pythia-410m | 405M | 0.8917 | **1.2655** | 0.9903 | 0.7877 |
| SmolLM2-360M | 362M | **0.8002** | 1.3669 | 0.9851 | 0.7696 |
| gpt2-medium | 355M | 0.9264 | 1.5731 | 1.0195 | 0.7574 |
| **this model** | **332M** | 1.0332 | 1.3249 | **0.6444** | **0.5029** |
| gpt2 | 124M | 1.0123 | 1.8129 | 1.1133 | 0.8569 |

**30.9% better than the best competitor on Indian legal text**, and 25.2% better
on statutes — against a model 49% larger trained on 18T tokens.

Against `gpt2-medium` (355M vs our 332M, the size-matched comparison): **36.8%
better on Indian legal, 33.6% on statutes.** Same parameter count, different
corpus.

**And the cost: this is the worst model in the table on general text**, beaten
even by GPT-2 at 124M. Web text was 18.4% of the corpus. A domain model that beat
everything on everything would indicate a contaminated evaluation rather than a
better model, so the loss is reported as prominently as the wins.

## Downstream tasks

| task | metric | `predecay.pt` | `final.pt` |
|---|---|---|---|
| Statute identification (4-way, random 25%) | accuracy, unnormalised | 66.6% | **73.2%** |
| Outcome prediction (binary, majority 50%) | accuracy | **76.0%** | 68.1% |

**`predecay.pt` is the better classifier.** It predicts "accept" 49.7% of the
time on a 50/50 set — near-perfectly calibrated — while `final.pt` shifted to
36.4% and became reject-biased. The learning-rate decay improved bits-per-byte
on every slice while costing 8 points on this task. Compression and usefulness
are different measurements; both checkpoints are provided.

## Files

| file | size | contents |
|---|---|---|
| `model_bf16.pt` | 0.66 GB | weights only, bf16 — use this for inference |
| `final.pt` | 3.99 GB | weights + optimizer + RNG + corpus position |
| `predecay.pt` | 3.99 GB | as above, before the LR decay — better calibrated |
| `latest.pt` | 3.99 GB | last rolling checkpoint |
| `train.log`, `eval_report.json`, `benchmark.json` | | full records |

## Architecture

```
332.4M parameters (298.9M non-embedding)
d_model 1024 · 24 layers · 16 query heads / 4 KV heads · context 1024
RMSNorm · RoPE · SwiGLU (hidden 3200) · GQA · tied embeddings
vocab 32,768 — custom byte-level BPE trained on this corpus
```

Requires the tokenizer from `legalslm/legal-slm-shards` (`bpe_32768_v2.json`).
Token ids are not interchangeable with any other tokenizer.

## Structural tokens

Every training document was prefixed with five reserved control tokens:

```
<|jur:in|><|doc:judgment|><|court:high|><|era:both|><|decade:2010|>  …text…  <|endoftext|>
```

38 reserved ids: 8 jurisdictions, 7 document types, 7 court levels, 4 statutory
eras (`ipc`, `bns`, `both`, `na`), 10 decades, plus `<|endoftext|>` and `<|pad|>`.

**These must be emitted literally to condition generation.** Writing "Bombay High
Court" in a prompt does not activate `<|court:high|>` — those are ordinary text
tokens. Tags appear at document boundaries only, so a window starting
mid-document carries none.

## Training

```
12,198,000,000 tokens · 36.7 per parameter · 62,043 steps · final loss 1.9966
17h 43m on one NVIDIA H200 · 205,000 tok/s · MFU 44.5%
AdamW, decoupled weight decay 0.1 (excluding norms and embeddings)
WSD schedule: warmup 2000 steps, stable at 6e-4, linear decay over the final 10%
bf16 autocast over fp32 master weights · gradient clipping 1.0
```

Corpus: 12.0B tokens from 21 sources, deduplicated, quality-filtered and
decontaminated against the evaluation sets. Broad interleaved data for the first
90% of training, then an anneal phase concentrating statutes, Supreme Court
judgments and instruction-style data.

## Limitations

- **Not instruction-tuned.** It continues text; it does not follow instructions.
- **Weakest of its peers on general text.** Use a general model for general text.
- **It will invent citations.** At 36.7 tokens per parameter it has not
  memorised case law verbatim. Generated case numbers, judge names and citations
  will be well-formed and frequently false. For anything requiring correct
  statutory text, pair it with retrieval.
- **BNS coverage is thin.** Only 3,618 documents carry `<|era:bns|>`; the
  Bharatiya Nyaya Sanhita reached the model mainly through IPC→BNS
  correspondence notes appended to 801,714 judgments. No CrPC→BNSS or Evidence
  Act→BSA mappings exist in the corpus at all.
- **Post-2023 law is under-represented.** The corpus is predominantly IPC-era.
- **Contamination is asymmetric.** This corpus was decontaminated against the
  evaluation sets; the comparison models were not. Our margins are a lower bound
  and theirs may include memorisation.

## Evaluation integrity

Held-out documents were excluded at three stages: carved from the corpus *after*
deduplication so ids resolve to their own documents, removed by 13-gram Bloom
filtering (415,481 documents), and skipped by uid at pack time with an assertion
that none reached a shard.

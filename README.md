# legal-slm

A 332M-parameter language model for Indian law, pretrained from scratch on a
12-billion-token legal corpus. This repository holds the whole pipeline: source
selection, corpus construction, deduplication, decontamination, tokenizer,
packing, training, evaluation, a legal knowledge graph, post-training
experiments and a live demo.

Weights: [`legalslm/legal-slm-336m-release`](https://huggingface.co/legalslm/legal-slm-336m-release)
(loads as a standard `LlamaForCausalLM`, no `trust_remote_code`).

## Result

Bits per byte on held-out text (lower is better). Every model scored at context
1024 on identical documents. Bits per byte, not perplexity, because perplexity
is per token and a custom vocabulary would flatter this model.

| model | params | general | global legal | **Indian legal** | **statutes** |
|---|---|---|---|---|---|
| Qwen2.5-0.5B | 494M | 0.8346 | 1.2951 | 0.9319 | 0.6719 |
| pythia-410m | 405M | 0.8917 | **1.2655** | 0.9903 | 0.7877 |
| SmolLM2-360M | 362M | **0.8002** | 1.3669 | 0.9851 | 0.7696 |
| gpt2-medium | 355M | 0.9264 | 1.5731 | 1.0195 | 0.7574 |
| **legal-slm** | **332M** | 1.0332 | 1.3249 | **0.6444** | **0.5029** |
| gpt2 | 124M | 1.0123 | 1.8129 | 1.1133 | 0.8569 |

- **30.9% better** than the best comparison model on Indian legal text and
  **25.2% better** on statutes.
- **Worst in the table on general web text.** That is the cost of specialising.
- The training corpus was decontaminated against these exact evaluation sets
  (415,481 documents removed). The comparison models carry no such guarantee,
  so these margins are a lower bound.

## Run the demo

```bash
pip install torch transformers huggingface_hub
hf download legalslm/legal-slm-336m-release --local-dir data/release
python demo.py
# open http://127.0.0.1:7860
```

The demo is one file built on the standard library's HTTP server. It runs on
the CPU at about 6 tokens per second and streams output as it is generated.
It has three tabs:

- **Generate.** The model continues your text. Five dropdowns set the
  structural tags (jurisdiction, document type, court, legal era, decade)
  that began every training document. Changing only the tags changes the kind
  of text it writes: the same prompt `Section 1.` gives a US statute amendment,
  a Bharatiya Nyaya Sanhita section, or a project contract.
- **Score candidates.** Nothing is generated. The model ranks candidate
  continuations by mean log-probability per token. This is the measurement
  behind the benchmark. Example: after "Section 420 IPC now corresponds, under
  the BNS, to Section", it ranks `318` far above `103` and `64`.
- **Benchmark.** The table above, with the limits below.

`chat.py` is a terminal equivalent for the original training checkpoints.

**It is a base model, not a chat model.** It continues text and does not
answer questions. Write the opening of the answer
(`Theft is punishable under Section 303 of the BNS with`), not a question.

## How it works

```
 19 Hub datasets ──> convert ──> quality filter ──> exact dedup ──> enrich
  (73 GB raw)        11.05M docs    9.70M            9.09M           court, case key
                                                                       │
     eval sets carved AFTER dedup <────────────────────────────────────┘
                │
                └──> 13-gram Bloom decontamination ──> 8.68M docs
                                                         │
          BPE tokenizer (32,768, 38 reserved tags) <─────┘
                │
                └──> pack: 12.0B tokens, 121 shards, weighted by repetition
                                                         │
          train: Llama-style 332M, one H200, 17h43m <────┘
                │
                └──> evaluate: BPB vs 5 models, downstream legal tasks
```

1. **Sources** (`verify_datasets.py`, `download_corpus.py`). Each candidate
   corpus was sized by opening its records, not by trusting file sizes. Sources
   include Indian judgments (NyayaAnumana, IL-TUR, InJudgements, High Court
   sets), India Code statutes, IPC to BNS mapping tables, pile-of-law, and
   FineWeb-Edu as general text.
2. **Convert, filter, deduplicate** (`build_corpus_v2.py`,
   `filter_corpus_v2.py`, `dedup_corpus.py`). Exact deduplication hashes each
   whole document after collapsing whitespace. India Code turned out to repeat
   each full section once per sub-clause: 92.8% of its characters were
   duplicates.
3. **Hold out evaluation data, then decontaminate** (`carve_eval_v2.py`,
   `decontaminate.py`). Evaluation sets are carved after deduplication so a
   duplicate cannot leak held-out text back in. A Bloom filter of every 13-gram
   in the evaluation sets then removes any training document that overlaps them.
4. **Tokenizer and structural tags** (`train_tokenizer.py`). A byte-level BPE
   trained on this corpus. Every document gets five reserved tag tokens, for
   example `<|jur:in|><|doc:judgment|><|court:supreme|><|era:bns|><|decade:2020|>`,
   so the model learns which kind of legal text it is writing.
5. **Packing** (`pack_corpus.py`). Documents are tokenised into `uint16`
   shards. Source weights are applied as repetition at pack time: the BNS
   mapping table 30x, India Code 12x. The final 5% of tokens is an anneal set
   rich in statutes and Supreme Court judgments.
6. **Training** (`train.py`). RMSNorm, RoPE, SwiGLU, grouped-query attention
   (16 query heads, 4 key-value heads), tied embeddings, context 1024. AdamW
   with a warmup-stable-decay schedule. `torch.compile` raised throughput 69%,
   to 205,000 tokens per second at 44.5% MFU.
7. **Evaluation** (`benchmark_external.py`, `scenario_eval.py`,
   `instruction_eval.py`, `colab_eval.py`). Bits per byte against five open
   models, plus downstream legal tasks: identifying the BNS section for a fact
   pattern, extracting facts from statutes, and following format instructions.
   Comparisons are paired (McNemar) on per-item reports.
8. **Knowledge graph** (`build_legal_kg.py`, `derive_mappings.py`). 2,293
   sections from the BNS, BNSS, BSA and the codes they replaced. CrPC to BNSS
   and Evidence Act to BSA mappings were derived by TF-IDF on section bodies.
   The method was validated at 97.8% precision on the known IPC to BNS table,
   and an independent table agrees on 607 of 608 overlapping mappings.
9. **Release** (`select_checkpoint.py`). The released checkpoint was picked from
   a five-point decay series by a five-seed downstream study, choosing for the
   lowest fabrication rate and seed variance rather than taking the final step.

`PIPELINE.md` gives the exact invocation for every stage. `FINDINGS.md` records
what went wrong along the way and what each fix measured. Most non-obvious
choices in the code exist because of an entry there.

## Limits

- **Does not know which punishment goes with which section.** Shown the real
  section or a different one, it picks the same answer (paired test, p = 1.0).
  Do not use it to look up penalties.
- **Invents citations.** 4.7% of the section numbers it emits are fabricated.
  Case numbers and judge names are fluent and often false.
- **Copies examples in the prompt.** A worked example such as
  `for example "3 years"` is echoed as the answer on 90-100% of prompts.
- **Thin on post-2023 law.** The corpus is mostly from the IPC era. Only 0.07%
  of dated documents are from 2024 or later.

Pair it with retrieval for anything that must be correct. Its strength is
modelling the language of Indian law.

## Layout

```
*.py                 one pipeline, training or evaluation stage per file
run_stage.py         runs a stage and records commit, argv, versions, outputs
runs/                one JSON record per stage run, plus logs
analysis/            the measurements behind every number in the docs
data/*.json          reports and id lists (no document text)
data/base/tokenizer* the v1 and v2 tokenizers
data/r1, data/r2     Round 1 and Round 2 reports, item sets, knowledge graph
shared_eval*/        evaluation kits that contain no gated text
gpt2/gpt2/           a separate GPT-2-from-scratch exercise, 32 tests
demo.py, chat.py     run the model
PIPELINE.md          stage order and exact commands
TRAINING.md          what the corpus promises the trainer
STORAGE.md           disk layout and what is safe to delete
FINDINGS.md          the full findings log
```

## Running the evaluation kit on Colab

```python
!git clone https://github.com/CandyButcher27/legal-slm.git
%cd legal-slm
!pip -q install transformers accelerate bitsandbytes
!python colab_eval.py --model Equall/Saul-7B-Base --load-4bit
```

Do not install `requirements.txt` on Colab or Linux. It is a `pip freeze` of
the Windows build machine, encoded as UTF-16, and pins a Windows CUDA build of
torch.

## What is not here

- **The corpus.** Several sources (NyayaAnumana, IL-TUR) are gated datasets
  whose terms forbid redistribution. `data/source_revisions.json` pins all 19
  source repositories to exact commits, so the corpus rebuilds from
  `download_corpus.py` once you have accepted the same gates.
- **Any document text from gated sources.** Sample dumps and held-out sets are
  ignored by git. Only ids, counts and statistics are tracked.
- **Course materials** and third-party documents.

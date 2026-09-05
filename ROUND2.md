# Round 2 plan

**GPU window: 07 Sep 03:00 – 23:00 IST, Node B, one H200.**

Everything here is decided from Round 1 measurements rather than guessed. The
ordering matters more than the contents: the benchmark runs *first*, because
Round 1 lost its benchmark to a dropped connection at the end of the window and
only got it back by luck.

---

## Before the window (three days)

### Corpus Phase 1 — add the three new codes  *(~2 h, do this regardless)*

The largest correctness gap in the corpus, and it is not about annotation
coverage. Measured on `data/r1/augmented`:

```
REPEALED codes, present and upweighted 12x
  IPC 1860        534 sections   1.26M packed tokens
  CrPC 1973       527 sections   2.01M packed tokens
  Evidence 1872   172 sections   0.47M packed tokens

CURRENT codes
  BNS 2023        partial (343 of 358, via the mapping file)
  BNSS 2023       ZERO
  BSA 2023        ZERO
```

**The model was taught the repealed procedural and evidence law and nothing of
what replaced it.** CrPC appears in 10.9% of Indian judgments in the corpus; its
successor appears nowhere. Ask about arrest procedure and it knows CrPC 41 and
has never seen BNSS 35.

Source: `GSMS-B/indian-legal-sections-bns-bnss-bsa-2023` — 1,059 sections,
290K tokens, all three codes complete. Also fills the 15 BNS sections the
mapping file lacks, which include s.111 organised crime, s.112 petty organised
crime and s.113 terrorism — the ones a demo gets asked about.

At 30x that is ~8.7M packed tokens, 0.07% of a 12B run. No mapping needed, no
new special tokens, **so the tokenizer is unchanged and `predecay.pt` still
resumes cleanly.**

### Corpus Phase 2 — derive CrPC→BNSS and Evidence→BSA  *(~4-6 h, conditional)*

No mapping table exists on the Hub — checked, and the datasets that name BNSS
carry bare-act text with no correspondence field. But both sides of the
alignment are in hand: India Code has CrPC (527 sections) and the Evidence Act
(172), and the GSMS-B set has BNSS (531) and BSA (170). Near 1:1, because both
new codes largely re-enact the old with renumbering.

**Validate the method before trusting it.** Align IPC(534)↔BNS(358) by
section-text similarity and score against the 563 known pairs. Only if precision
is high, run the same method on the two unknown pairs. Precision matters far
more than recall: a missing mapping costs an annotation, a wrong one teaches
false law.

Expected gain is **1.37x annotation coverage, not the 3x claimed in
`augment_bns.py`** — measured at 16.3% of Indian judgments annotatable today,
22.3% with both tables.

### Corpus Phase 3-4 — extract, augment, repack  *(~6 h)*

`sections_qualified` currently holds only `IPC:` prefixes; the extractor never
looked for anything else. Add `CRPC:` and `EVID:` patterns **inside
`augment_bns_v3`**, operating on `text` — not by re-running `build_corpus_v2`,
which would regenerate five stages and ~90 GB to add two regexes.

Then `data/r1/decontaminated` → `data/r2/augmented` → `data/r2/shards`.

---

## Inside the window

### Hour 0 — benchmark the legal LLMs FIRST  *(~45 min)*

Round 1 deferred this to the end and lost it to a dropped connection. It needs
the H200 only because the models are too large for a 15.8 GB laptop.

| model | params | weights | why it is in the queue |
|---|---|---|---|
| `Equall/Saul-7B-Base` | 7B | 29 GB | **the reference legal LLM.** Mistral-7B continued-pretrained on legal text |
| `AdaptLLM/law-LLM` | 13B | 53 GB | a different approach — domain-adaptive pretraining |
| `Tizzzzy/LawLLM` | 7B | 13.5 GB | Llama-based legal |
| `Pravincoder/pythia-legal-llm-v4` | ~1.4B | 2.9 GB | small enough to be a fair-ish size comparison |

**Dropped from the queue: `Ain20/gpt2-legal-finetuned`.** It was added because
it was the only legal-finetuned model near our size, on the strength of its
name. Its model card is the untouched auto-generated template — base model,
datasets and description all "[More Information Needed]" — with 9 downloads
and no updates since June 2025. There is no way to know what legal text it
saw or in which jurisdiction, so neither outcome would be interpretable: a
win over it might mean a broken training run, and a loss could not be
attributed. An uninterpretable comparison is worse than no comparison.

**Why none of these ran on the laptop.** BPB scores 1024-token windows, and a
124M model on four CPU threads takes roughly 25 seconds per forward pass — about
three hours for one model across four slices. `Ain20/gpt2-legal-finetuned` was
started and killed after 90 minutes on that basis. The BNS probe finished
quickly on the same hardware only because its prompts are ~30 tokens rather than
1024: **window length, not model size, is what makes BPB expensive.** On the
H200 the whole queue is minutes.

```bash
python benchmark_external.py \
  --models Equall/Saul-7B-Base AdaptLLM/law-LLM Tizzzzy/LawLLM \
           Pravincoder/pythia-legal-llm-v4 \
  --eval-dir $EVAL --max-chars 4000000 --seq-len 1024 --out $TEAM/benchmark_legal.json
```

**The hypothesis is sharp, and worth stating before the numbers arrive so it
cannot be fitted afterwards.** Saul is legal but *not Indian* — it is trained on
English and EU law, essentially our `global_legal` slice. So it should beat us
clearly on `global_legal` and `general`. The question is `indian_legal` and
`statutes`. If a 332M model trained on Indian law beats a 7B legal model there,
that is 21x fewer parameters and it isolates *which* legal corpus rather than
legal-versus-general — a much stronger claim than beating Qwen.

Also run the BNS probe against them: `eval_bns_mapping.py --hf Equall/Saul-7B-Base …`.
Saul knowing IPC→BNS would be genuinely surprising.

**A limitation to state rather than work around:** `law-ai/InLegalBERT`, the
principal Indian legal model, is an *encoder*. Masked LMs have no left-to-right
factorisation and therefore no comparable bits-per-byte. Neither it nor
`nlpaueb/legal-bert` nor `casehold/legalbert` can be scored here. **There is no
Indian-legal causal LM in existence to compare against**, which is worth saying
plainly in the writeup.

### Hour 1 — pre-flight, then train  *(~18 h)*

```bash
python train.py --shards $SHARDS --tokenizer $SHARDS/bpe_32768_v2.json \
  --eval-dir $EVAL --out $CKPT --arch modern --overfit-batch 200   # 2 min

COMPILE=1 HOURS=18 bash bootstrap_gpu.sh
```

Three changes from Round 1, each earned:

- **`--compile` from minute one.** Measured 205,000 tok/s against 121,000
  without: +69%, and 30 GB less memory. A five-minute test understates it at
  +16% because compilation time sits inside the average.
- **`--anneal-ratio 0.3`** instead of 0.5. Round 1's anneal improved BPB on
  every slice but cost 8 points on outcome prediction and shifted the
  output-length prior (`sum` up, `mean` and `byte` down on the MCQ). Dilute it
  rather than shortening it.
- **`--resume $CKPT/predecay.pt`** — continue the stable phase on the improved
  corpus and decay at Round 2's end. Exactly what the two-slot WSD design is
  for, and the tokenizer is unchanged so it loads cleanly.

### Ablation worth the slot  *(optional, ~1 h)*

`augment_bns` writes `bns_annotated=True` on every touched document precisely so
the augmentation can be ablated. Round 1 measured that the augmentation *works*
(74% against 29% for the best control) but **cannot separate the appended notes
from the 30x-weighted mapping file** — both shipped together. Packing a variant
with annotated documents un-augmented would separate them, and would say whether
51.8M tokens of notes are worth spending again.

---

## Operational rules carried over

- **Everything in tmux**, including short jobs. Round 1 lost a benchmark to a
  dropped SSH session because a 5-minute command was run bare.
- **Persist the HF token to disk** before launching. A tmux server predating
  your login hands new sessions *its* environment, not yours.
- **The token needs write on `legalslm`, not just read**, and organisation
  access is granted separately from repository access.
- **Check GPU access from inside a tmux session**, not only the login shell,
  before concluding the window has not opened.
- **`--end-by` an hour before the hard kill**, so the decay completes and
  `final.pt` reaches the Hub.

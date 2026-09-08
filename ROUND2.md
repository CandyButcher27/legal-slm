# Round 2 plan

**GPU window: 07 Sep 03:00 – 23:00 IST, Node B, one H200.**

Everything here is decided from Round 1 measurements rather than guessed. The
ordering matters more than the contents: the benchmark runs *first*, because
Round 1 lost its benchmark to a dropped connection at the end of the window and
only got it back by luck.

---

## Before the window (three days)

| stage | what | status |
|---|---|---|
| A1 | BNS, BNSS, BSA as corpus records | **done** — 1,059 sections, verified exhaustive |
| A2 | derive CrPC→BNSS and Evidence→BSA mappings | conditional on validation |
| A3 | extend the extractor to `CRPC:` and `EVID:` | not started |
| A4 | generate varied examples over the sections | not started — highest leverage |
| A5 | abstention slice | not started |
| A6 | repack to `data/r2/shards` | not started |

### Corpus Phase A1 — add the three new codes  *(~2 h, do this regardless)*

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
crime and s.113 terrorism — offences BNS created fresh, which an IPC-keyed
mapping file structurally cannot contain.

**STATUS: DONE and verified exhaustive.** `build_code_corpus.py --out
data/r2/clean` has run. All three codes are complete -- BNS 1-358, BNSS 1-531,
BSA 1-170, zero gaps, zero duplicates, matching the official section totals --
and the ids are genuine section numbers rather than row indices, checked by
content on nine probes (`bns:103` Punishment for murder, `bns:303` Theft,
`bns:63` Rape, `bnss:35` arrest without warrant, `bnss:173` information in
cognizable cases, `bsa:61` electronic record, and others).

This closes the structural gap recorded in `CLAUDE.md`: the IPC/BNS mapping
file covered 343 of 358 BNS sections, and the 15 it lacked were s.111 organised
crime, s.112 petty organised crime and s.113 terrorism -- offences BNS created
fresh, which an IPC-keyed file cannot reach by construction. All three are
present here.

KNOWN OMISSION: these are SECTIONS only. The BNSS First Schedule, which
classifies each offence as cognizable or not, bailable or not, and names the
trying court, is not among the 531. It is the source for a very common
practical question and needs a separate acquisition.

Measured with the v2 tokenizer:

```
bns__sections.parquet     358 sections     91,557 tokens   255 tok/section
bnss__sections.parquet    531 sections    136,198 tokens   256
bsa__sections.parquet     170 sections     37,176 tokens   218
TOTAL                   1,059 sections    264,931 tokens
```

No new special tokens, **so the tokenizer is unchanged and `predecay.pt` still
resumes cleanly.**

**But 265K tokens at 30x is 7.9M packed, 0.07% of a 12B run, and that will not
fix what is broken.** Round 1 held 78.9M tokens of Indian statute (0.65%) and
still produces this, with `<|era:bns|>` set:

> Theft is punishable under Section 303 BNS with *imprisonment for life* … The
> punishment for an offence, in this case, theft, is provided in *Section 305
> IPC*.

Theft is BNS 303, up to three years; IPC 305 is abetment of suicide of a child.
Every section number it emitted is real and almost none is right — it scores
perfectly on "no invented citations" and zero on "correct section named".

Thirty identical copies of a section teach the STRING. They do not teach the
mapping from an offence to its number, because the model never sees that
mapping expressed more than one way. Repetition is not the lever here;
variation is. That is stage A4.

### Corpus Phase A2 — derive CrPC→BNSS and Evidence→BSA  *(~4-6 h, conditional)*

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

### Corpus Phase A3 — extend the section extractor  *(~2 h)*

`sections_qualified` currently holds only `IPC:` prefixes; the extractor never
looked for anything else. Add `CRPC:` and `EVID:` patterns **inside
`augment_bns_v3`**, operating on `text` — not by re-running `build_corpus_v2`,
which would regenerate five stages and ~90 GB to add two regexes.

This has to precede A4, because A4's mapping items draw on whatever
correspondences A2 produced and A3 exposed.

### Corpus Phase A4 — generate varied examples over the 1,059 sections  *(~6 h, the highest-leverage item)*

The 1,059 sections are the only Indian statute text we hold that is complete,
current and verifiable. A4 turns each of them into many DIFFERENT statements of
the same law, so the model meets each section in the shape a question will
arrive in rather than as one string repeated thirty times.

Per section, generated from its own text and nothing else:

- what conduct it punishes, in plain terms
- its maximum sentence, and whether fine is alternative or additional
- its predecessor, from the 563 verified IPC/BNS pairs plus whatever A2 yields
- a fact pattern that engages it
- a near-miss fact pattern that does NOT engage it, and why

**Size it against the target, not by picking a number.** The statute family
should be 3-5% of a 12B run, i.e. 360-600M packed tokens. We hold 9.76M unique
statute tokens (265K bare acts + 9.5M India Code after dedup); at 12x that is
117M, 0.98%. A first draft of 30 items per section reached 3.8M tokens and
0.25% at 8x -- it could not have hit the target even in principle.

Two tiers:

```
deep,    criminal codes    1,059 x 150 =  158,850 ex   19.1M tok
shallow, India Code       30,570 x  10 =  305,700 ex   36.7M tok
TOTAL A4                                  464,550 ex   55.7M tok
   at 8x                                              445.9M packed  3.72%
   with bare acts@30x and India Code@12x              567.9M         4.73%
```

150 items per criminal-code section is defensible ONLY if driven by structure
-- one per element of the offence, one per cross-reference, a positive and a
near-miss per element -- and not by rewording one sentence 150 times. Sample
and read before committing; if it has degenerated into paraphrase, the number
comes down and the shallow tier carries more of the load.

**Ground every item in the section text.** Anything a generator asserts that is
not in the source is false law entering the corpus at a 30x weight, which is
the one mistake this whole stage exists to prevent. Sample and read before
packing, the way the IPC/BNS mapping was checked against ten known-correct
pairs.

**This is also the SFT corpus.** There is no ready-made instruction data on
disk: `highcourt__hc` arrives as `instruction`/`output` upstream but
`build_corpus_v2` types it as a judgment and keeps only `text`, so the pairing
is gone by `data/base/clean` — 5,461,190 rows, one text column. `bns_scenarios`
(2,480 rows) is the only instruction-shaped source we hold. Building A4 as
question/answer pairs therefore serves both the knowledge gap and the
instruction-following gap from one effort, and the questions are grounded in
statute rather than in generated commentary about judgments.

**Format constraint: plain-text delimiters, never new special tokens.** Adding
`<|user|>`-style tokens means tokenizer v3, every learned token shifts by the
number added, and `predecay.pt` stops resuming — the same trap that made v1 and
v2 non-interchangeable when two tags were reserved.

### Corpus Phase A5 — an abstention slice  *(~2 h)*

Nothing in Round 1 ever showed the model declining to answer. Asked for a
punishment it does not know, it invents one, fluently and in the right
register. For a legal model that is the worst failure mode available, and it is
not fixed by more statute text — a model that has never seen a refusal has no
form to produce.

Build a slice where the correct response is abstention: a question about a
section outside the material, a fact pattern with no offence disclosed, a
request for a punishment the provided section does not state. Target the
observed behaviour, not a generic "I don't know" — the model should be able to
say that the material does not state the punishment while still naming the
section correctly.

Small: a few thousand examples. Weight it enough to be learned, not enough to
teach reflexive refusal.

### Corpus Phase A6 — repack  *(~4 h)*

`data/r1/decontaminated` + the A3/A4/A5 outputs → `data/r2/augmented` →
`data/r2/shards`.

Three things the repack must get right, all of them learned the hard way:

- **Raise the statute family from 0.65% to 3-5%.** Round 1 packed 1.22B tokens
  of US, Australian and EU statute against 78.9M of Indian, a corpus 15x richer
  in foreign statute than in the law the model is for.
- **Carve the eval sets from the new data BEFORE packing**, `carve_eval_v2`
  discipline, ids taken from the document and never synthesised. The 500-item
  statute eval that matched zero correct documents came from doing this the
  other way. Re-run decontamination afterwards.
- **Weights exist only as repetition at pack time.** There is no weight field
  in the shards and no sampler at train time: `repeats()` returns an integer
  and the ids are written that many times. A weighting mistake cannot be
  corrected later, only re-packed — which is how the BNS bare act came to be
  0.0017% of Round 1.

`pack_corpus.validate_tags()` will refuse to start if any tag the corpus would
emit is not a single reserved id. A4 and A5 introduce no new tags, so this
should pass; if it does not, the fault is in the generator's metadata, not in
the tokenizer.

### The one open decision

Whether slot 2 is continued pretraining from `predecay.pt` on the better
corpus, or that plus a short SFT tail on the A4/A5 pairs at the end.

The recommendation is the second. The data comes free out of A4, it costs about
an hour of the window at a low LR, and it is the difference between a model
that continues legal text and one that can be asked a question. It changes the
checkpoint story — `final.pt`, `predecay.pt` and an `sft.pt` — and Round 1
already showed BPB and downstream accuracy moving in opposite directions, so
all three are kept and reported separately rather than one replacing another.

SFT alone would make the model answer confidently and just as wrongly, so it
runs AFTER the grounding, never instead of it.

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

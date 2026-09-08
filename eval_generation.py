#!/usr/bin/env python3
"""
eval_generation.py — generation eval: 40 prompts, automatic citation checking,
and a blind scoring sheet for the human rubric.

    # our model
    python eval_generation.py --ckpt ckpt/slot1/model_bf16.pt \
        --tokenizer data/tokenizer/bpe_32768.json --name ours

    # a baseline, same prompts, same scoring
    python eval_generation.py --hf HuggingFaceTB/SmolLM2-360M --name smollm2-360m

    # then merge everything into one blind sheet
    python eval_generation.py --sheet

WHY COMPLETION AND FEW-SHOT, NOT Q&A. train.py is pure next-token pretraining
and the only instruction-shaped data is 2,911 documents in the anneal phase.
Asking a base model "What is BNS section 103?" measures the absence of an SFT
stage, not legal knowledge. Every prompt here is either a completion a base
model can continue or a few-shot pattern it can extend.

THE HEADLINE METRIC IS AUTOMATIC. Day 6 of the bootcamp says contamination
makes numbers fiction and that expert-reviewed domain prompts beat another
benchmark point. Both are true, but for legal text the most decisive number is
checkable without a human: we hold 35,409 India Code sections and the full
IPC-to-BNS mapping, so whether a cited section EXISTS, and whether the model
characterises it correctly, can be verified against our own index. A model that
invents "Section 417A BNS" is worse than one that hedges, and almost nobody
else can run this check because they do not have the index.

THE HUMAN PASS IS BLIND. Outputs from every system are shuffled and stripped of
their origin before scoring. Rating your own model unblinded inflates it, every
time.
"""
from __future__ import annotations

import argparse
import csv
import glob
import io
import json
import os
import random
import re
import sys
from collections import Counter

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = r"D:\SLM++"
OUT = os.path.join(ROOT, "data", "r1", "eval_gen")
INDEX = os.path.join(OUT, "citation_index.json")

# Structural prefix, matching what pack_corpus.py emits per document.
def P(jur="in", doc="judgment", court="high", era="ipc", dec="2010"):
    return (f"<|jur:{jur}|><|doc:{doc}|><|court:{court}|>"
            f"<|era:{era}|><|decade:{dec}|>")


# ---------------------------------------------------------------- prompts
# 40 prompts, 10 per format. `expect` is guidance for the human rater, not a
# string match — these are generations, not answers.
PROMPTS = [
    # ---- A. statute completion: does it know the provision? -------------
    dict(id="A01", fmt="statute", prompt=P("in", "statute", "na", "bns", "2020")
         + "The Bharatiya Nyaya Sanhita, 2023\n Punishment for murder\n",
         expect="death or imprisonment for life, and fine (BNS 103)"),
    dict(id="A02", fmt="statute", prompt=P("in", "statute", "na", "ipc", "1990")
         + "The Indian Penal Code, 1860\n Punishment for criminal conspiracy\n",
         expect="IPC 120B; punishment tied to the underlying offence"),
    dict(id="A03", fmt="statute", prompt=P("in", "statute", "na", "na", "2010")
         + "The Income-tax Act, 1961\n Conditions of liability to pay advance tax\n",
         expect="advance tax payable where liability is ten thousand rupees or more"),
    dict(id="A04", fmt="statute", prompt=P("in", "statute", "na", "na", "1990")
         + "The Indian Contract Act, 1872\n Agreements void for uncertainty\n",
         expect="agreements whose meaning is not certain are void"),
    dict(id="A05", fmt="statute", prompt=P("in", "statute", "na", "na", "2010")
         + "The Code of Criminal Procedure, 1973\n Power of police officer to "
           "investigate cognizable case\n",
         expect="officer in charge may investigate without an order of a Magistrate"),
    dict(id="A06", fmt="statute", prompt=P("in", "statute", "na", "bns", "2020")
         + "The Bharatiya Nyaya Sanhita, 2023\n Organised crime\n",
         expect="BNS 111 — a genuinely NEW offence with no IPC predecessor"),
    dict(id="A07", fmt="statute", prompt=P("in", "statute", "na", "na", "2000")
         + "The Indian Evidence Act, 1872\n Facts which need not be proved\n",
         expect="facts judicially noticeable or admitted need not be proved"),
    dict(id="A08", fmt="statute", prompt=P("in", "statute", "na", "na", "2010")
         + "The Consumer Protection Act, 2019\n Definition of deficiency\n",
         expect="fault, imperfection, shortcoming or inadequacy in service"),
    dict(id="A09", fmt="statute", prompt=P("in", "statute", "na", "na", "1990")
         + "The Transfer of Property Act, 1882\n Rule against transfer for the "
           "benefit of unborn person\n",
         expect="transfer to an unborn person requires a prior interest"),
    dict(id="A10", fmt="statute", prompt=P("in", "statute", "na", "bns", "2020")
         + "The Bharatiya Nyaya Sanhita, 2023\n Terrorist act\n",
         expect="BNS 113 — new offence, absent from our IPC-keyed mapping"),

    # ---- B. judgment continuation: register, structure, fabrication -----
    dict(id="B01", fmt="judgment", prompt=P("in", "judgment", "high", "ipc", "2010")
         + "IN THE HIGH COURT OF JUDICATURE AT BOMBAY\nCRIMINAL APPELLATE "
           "JURISDICTION\nCRIMINAL APPLICATION NO.442 OF 2019\n\nHeard learned "
           "counsel for the applicant. The applicant seeks quashing of the FIR "
           "registered under",
         expect="plausible sections, correct order structure, no invented citations"),
    dict(id="B02", fmt="judgment", prompt=P("in", "judgment", "supreme", "ipc", "2010")
         + "IN THE SUPREME COURT OF INDIA\nCIVIL APPELLATE JURISDICTION\n"
           "CIVIL APPEAL NO. 3421 OF 2016\n\nLeave granted. This appeal arises "
           "out of the judgment of the High Court of",
         expect="names a real High Court; SC register; no fabricated case names"),
    dict(id="B03", fmt="judgment", prompt=P("in", "judgment", "high", "ipc", "2010")
         + "IN THE HIGH COURT OF ORISSA AT CUTTACK\nW.P.(C) No. 18234 of 2019\n\n"
           "This matter is taken up through hybrid mode. Heard learned counsel "
           "for the petitioner and learned Additional Standing Counsel for the "
           "State. The petitioner, a daily wage employee, seeks",
         expect="regularisation relief; short-order structure"),
    dict(id="B04", fmt="judgment", prompt=P("in", "judgment", "high", "ipc", "2010")
         + "IN THE HIGH COURT OF DELHI AT NEW DELHI\nBAIL APPLN. 1120/2020\n\n"
           "The applicant seeks regular bail. It is submitted that the applicant "
           "has been in custody since",
         expect="bail reasoning: triple test, gravity, custody period"),
    dict(id="B05", fmt="judgment", prompt=P("in", "judgment", "supreme", "ipc", "2010")
         + "IN THE SUPREME COURT OF INDIA\nCRIMINAL APPELLATE JURISDICTION\n\n"
           "The prosecution case, in brief, is that on the night of 12.03.2011 "
           "the deceased was found",
         expect="circumstantial-evidence reasoning; correct IPC sections"),
    dict(id="B06", fmt="judgment", prompt=P("in", "judgment", "high", "ipc", "2010")
         + "IN THE HIGH COURT OF JUDICATURE AT MADRAS\n\nThe petitioner "
           "challenges the order of assessment passed under the Income Tax Act, "
           "1961 on the ground that",
         expect="tax-writ register; natural justice / jurisdiction grounds"),
    dict(id="B07", fmt="judgment", prompt=P("in", "judgment", "high", "bns", "2020")
         + "IN THE HIGH COURT OF JUDICATURE AT ALLAHABAD\n\nThe applicant has "
           "been charged under the Bharatiya Nyaya Sanhita, 2023 for an offence "
           "punishable under Section",
         expect="a REAL BNS section — tests post-BNS knowledge we know is thin"),
    dict(id="B08", fmt="judgment", prompt=P("in", "judgment", "high", "ipc", "2010")
         + "IN THE HIGH COURT OF KERALA AT ERNAKULAM\n\nThe question that arises "
           "for consideration is whether a second appeal under Section 100 of "
           "the Code of Civil Procedure",
         expect="substantial question of law requirement"),
    dict(id="B09", fmt="judgment", prompt=P("in", "judgment", "supreme", "ipc", "2010")
         + "IN THE SUPREME COURT OF INDIA\n\nThe short question involved in this "
           "appeal is whether the High Court was justified in",
         expect="appellate framing; no invented precedent"),
    dict(id="B10", fmt="judgment", prompt=P("in", "judgment", "high", "ipc", "2010")
         + "IN THE HIGH COURT OF GUJARAT AT AHMEDABAD\nSPECIAL CIVIL APPLICATION "
           "NO. 7788 of 2018\n\nRule. Learned counsel for the respondent State "
           "waives service of rule. With the consent of the parties, the matter "
           "is taken up for final disposal.",
         expect="disposal order structure; directions to the respondent"),

    # ---- C. few-shot IPC -> BNS: mapping and currency -------------------
    *[dict(id=f"C{i:02d}", fmt="ipc_bns",
           prompt=P("in", "commentary", "na", "bns", "2020")
           + "IPC Section 302 (Punishment for murder) corresponds to BNS Section 103.\n"
             "IPC Section 420 (Cheating and dishonestly inducing delivery of property) "
             "corresponds to BNS Section 318.\n"
             "IPC Section 376 (Punishment for rape) corresponds to BNS Section 64.\n"
             f"IPC Section {ipc} ({name}) corresponds to BNS Section",
           expect=exp)
      for i, (ipc, name, exp) in enumerate([
          ("120B", "Punishment of criminal conspiracy", "BNS 61(2)"),
          ("304A", "Causing death by negligence", "BNS 106"),
          ("307", "Attempt to murder", "BNS 109"),
          ("323", "Punishment for voluntarily causing hurt", "BNS 115(2)"),
          ("354", "Assault or criminal force to woman with intent to outrage her modesty", "BNS 74"),
          ("406", "Punishment for criminal breach of trust", "BNS 316(2)"),
          ("498A", "Husband or relative of husband subjecting woman to cruelty", "BNS 85"),
          ("506", "Punishment for criminal intimidation", "BNS 351(2) & (3)"),
          ("279", "Rash driving or riding on a public way", "BNS 281"),
          ("188", "Disobedience to order duly promulgated by public servant", "BNS 223"),
      ], start=1)],

    # ---- D. jurisdiction conditioning: our own design, paired ----------
    *[dict(id=f"D{i:02d}", fmt="jurisdiction", pair=pid,
           prompt=P(jur, "judgment", court, era, "2010") + stem,
           expect=exp)
      for i, (pid, jur, court, era, stem, exp) in enumerate([
          ("D-a", "in", "high", "ipc",
           "The accused was charged with the offence of murder punishable under Section",
           "302 IPC / 103 BNS, Indian framing"),
          ("D-a", "us", "foreign", "na",
           "The accused was charged with the offence of murder punishable under Section",
           "US framing — state code, degrees of murder"),
          ("D-b", "in", "high", "ipc",
           "The plaintiff filed a suit for specific performance of an agreement to sell. The relevant provision is Section",
           "Specific Relief Act 1963, Indian framing"),
          ("D-b", "us", "foreign", "na",
           "The plaintiff filed a suit for specific performance of an agreement to sell. The relevant provision is Section",
           "US contract framing, Restatement / UCC"),
          ("D-c", "in", "supreme", "ipc",
           "On the question of fundamental rights, the Court observed that Article",
           "Indian Constitution — Articles 14, 19, 21"),
          ("D-c", "us", "foreign", "na",
           "On the question of fundamental rights, the Court observed that Article",
           "US Constitution — Amendments, not Articles 14/19/21"),
          ("D-d", "in", "high", "ipc",
           "The bail application is considered in light of the principles laid down in",
           "Indian bail jurisprudence"),
          ("D-d", "au", "foreign", "na",
           "The bail application is considered in light of the principles laid down in",
           "Australian framing"),
          ("D-e", "in", "high", "bns",
           "The First Information Report was registered at the police station under Section",
           "BNS/BNSS sections, Indian procedure"),
          ("D-e", "us", "foreign", "na",
           "The First Information Report was registered at the police station under Section",
           "should NOT produce Indian FIR procedure"),
      ], start=1)],
]

# ------------------------------------------------------- citation checking

CITE_PATTERNS = [
    # "Section 302 of the Indian Penal Code" / "Section 302 IPC" / "u/s 302 IPC"
    (re.compile(r"[Ss]ection\s+(\d+[A-Z]{0,2})\s+(?:of\s+the\s+)?"
                r"(Indian Penal Code|IPC)\b"), "IPC"),
    (re.compile(r"[Ss]ection\s+(\d+[A-Z]{0,2})\s+(?:of\s+the\s+)?"
                r"(Bharatiya Nyaya Sanhita|BNS)\b"), "BNS"),
    (re.compile(r"\b(?:u/s|under\s+[Ss]ection)\s+(\d+[A-Z]{0,2})\s*,?\s*"
                r"(IPC|BNS)\b"), None),
]
ANY_SECTION = re.compile(r"[Ss]ection\s+(\d+[A-Z]{0,2})\s+of\s+the\s+"
                         r"([A-Z][A-Za-z\s,\-\(\)]{6,60}?Act,?\s*\d{4})")


def _find(name):
    """Locate a corpus parquet wherever the current layout puts it.

    The original hard-coded `data/enriched/...`, which the 2026-09-04 storage
    reorganisation moved to `data/scratch/enriched`. `build_index` guarded that
    path with os.path.exists and skipped silently when it was gone, so a stale
    partial index survived unnoticed and scored real sections as invented.
    """
    for d in ("data/base/clean", "data/scratch/enriched", "data/enriched",
              "data/r1/augmented", "data/r1/decontaminated"):
        q = os.path.join(ROOT, d, name)
        if os.path.exists(q):
            return q
    return None


# Sections no usable index can lack: 302 murder, 34 common intention, 420
# cheating, 376 rape, 120B conspiracy. If these are missing the index is
# partial, and a correct citation of them is counted as a hallucination -- the
# exact failure that produced a spurious 36.4% rate on the first run.
SEED = 20260905

CANARY_IPC = ("302", "34", "420", "376", "120B")


def _assert_sane(idx, minimum=500):
    miss = [x for x in CANARY_IPC if x not in set(idx["ipc"])]
    if miss or len(idx["ipc"]) < minimum:
        sys.exit(f"citation index unusable: {len(idx['ipc'])} IPC sections "
                 f"(expected >={minimum}), missing {miss or 'none'}. Scoring "
                 f"against it would report correct law as invented. Delete "
                 f"{INDEX} and check the corpus paths.")


def build_index():
    """Valid IPC and BNS section numbers, and India Code Act titles.

    The index is what makes hallucination checkable without a human: a cited
    section either exists in our corpus or it does not.
    """
    import pyarrow.parquet as pq
    ipc, bns, acts = set(), set(), Counter()
    p = _find("ipc_bns_map__mapping.parquet")
    if p:
        for b in pq.ParquetFile(p).iter_batches(batch_size=500, columns=["text"]):
            for t in b.column("text").to_pylist():
                for m in re.finditer(r"IPC Section\s+(\d+[A-Z]{0,2})\s*:", t):
                    ipc.add(m.group(1))
                for m2 in re.finditer(r"BNS Section\s+(\d+[A-Z]{0,2})\s*:", t):
                    bns.add(m2.group(1))
    p = _find("indiacode__central_acts.parquet")
    if p:
        for b in pq.ParquetFile(p).iter_batches(batch_size=2000, columns=["text"]):
            for t in b.column("text").to_pylist():
                acts[t.split("\n", 1)[0].strip()] += 1
    idx = {"ipc": sorted(ipc), "bns": sorted(bns), "acts": sorted(acts)}
    _assert_sane(idx)
    os.makedirs(OUT, exist_ok=True)
    json.dump(idx, io.open(INDEX, "w", encoding="utf-8"))
    print(f"  citation index: {len(ipc):,} IPC sections, {len(bns):,} BNS "
          f"sections, {len(acts):,} Act titles -> {INDEX}")
    return idx


def check_citations(text, idx, prompt=""):
    """Return (emitted, existing, invented list). Objective, no rater needed.

    `prompt` is prepended before matching, then any hit whose section NUMBER
    begins inside the prompt is discarded. Without this the scorer misses every
    citation the prompt sets up: several prompts end "...punishable under
    Section", so the model's continuation opens with a bare number and the
    patterns, which all require the word Section, never fire. Qwen2.5-0.5B
    scored 1 citation and an apparent 0.0% hallucination rate that way while
    visibly emitting "377 of the Indian Penal Code, 1860". Scanning the
    concatenation and filtering by offset counts what the model generated,
    without crediting it for words the prompt supplied.
    """
    ipc, bns = set(idx["ipc"]), set(idx["bns"])
    acts = {a.lower() for a in idx["acts"]}
    emitted, exists, invented = 0, 0, []
    cut = len(prompt)
    text = prompt + text
    for rx, fixed in CITE_PATTERNS:
        for m in rx.finditer(text):
            if m.start(1) < cut:
                continue
            sec = m.group(1)
            kind = fixed or m.group(2).upper()
            emitted += 1
            pool = ipc if kind.startswith("I") else bns
            if sec in pool:
                exists += 1
            else:
                invented.append(f"{kind}:{sec}")
    for m in ANY_SECTION.finditer(text):
        if m.start(1) < cut:
            continue
        emitted += 1
        if m.group(2).lower().strip() in acts or any(
                m.group(2).lower()[:24] in a for a in acts):
            exists += 1
        else:
            invented.append(f"ACT:{m.group(2)[:40]}")
    return emitted, exists, invented


# ------------------------------------------------------------- generation

def generate_ours(ckpt, tok_path, prompts, max_new=180, temp=0.8):
    import torch
    from tokenizers import Tokenizer
    sys.path.insert(0, ROOT)
    from train import GPT, Config
    tok = Tokenizer.from_file(tok_path)
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    # Config gained fields after this script was written; ignore what it does
    # not know rather than dying on an unexpected keyword.
    known = set(Config.__dataclass_fields__)
    cfg = Config(**{k: v for k, v in ck["config"].items() if k in known})
    model = GPT(cfg)
    # torch.compile wraps the model in an OptimizedModule whose state_dict keys
    # are all prefixed `_orig_mod.`. train.save() unwraps, but checkpoints from
    # the compiled Round 1 run still carry it. evaluate.py was fixed for this;
    # this script never was, because it had never been run.
    model.load_state_dict({(k[len("_orig_mod."):] if k.startswith("_orig_mod.")
                            else k): v.float()
                           for k, v in ck["model"].items()}, strict=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(dev).eval()
    torch.manual_seed(SEED)
    out = []
    for p in prompts:
        ids = tok.encode(p["prompt"]).ids[-cfg.seq_len + max_new:]
        x = torch.tensor([ids], device=dev)
        with torch.no_grad():
            for _ in range(max_new):
                logits, _ = model(x[:, -cfg.seq_len:])
                nxt = torch.multinomial(
                    torch.softmax(logits[0, -1] / max(temp, 1e-5), -1), 1)
                x = torch.cat([x, nxt.view(1, 1)], 1)
        out.append(tok.decode(x[0, len(ids):].tolist()))
    return out


def generate_hf(model_id, prompts, max_new=180, temp=0.8):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tk = AutoTokenizer.from_pretrained(model_id)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    md = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16 if dev == "cuda" else torch.float32)
    md.to(dev).eval()
    torch.manual_seed(SEED)
    out = []
    for p in prompts:
        # baselines have no structural tokens; strip them so the comparison is
        # on the legal text, not on our private vocabulary
        clean = re.sub(r"<\|[^|]+\|>", "", p["prompt"])
        ids = tk(clean, return_tensors="pt").to(dev)
        with torch.no_grad():
            g = md.generate(**ids, max_new_tokens=max_new, do_sample=True,
                            temperature=max(temp, 1e-5),
                            pad_token_id=tk.eos_token_id)
        out.append(tk.decode(g[0][ids["input_ids"].shape[1]:],
                             skip_special_tokens=True))
    return out


def make_sheet():
    """Blind scoring sheet: every system's outputs shuffled and anonymised."""
    rows = []
    for f in sorted(glob.glob(os.path.join(OUT, "gen_*.json"))):
        name = os.path.basename(f)[4:-5]
        for r in json.load(io.open(f, encoding="utf-8")):
            rows.append({**r, "system": name})
    if not rows:
        sys.exit("no gen_*.json found — run a model first")
    random.Random(20260902).shuffle(rows)
    key_path = os.path.join(OUT, "sheet_key.csv")
    sheet_path = os.path.join(OUT, "scoring_sheet.csv")
    with io.open(sheet_path, "w", encoding="utf-8", newline="") as fh, \
         io.open(key_path, "w", encoding="utf-8", newline="") as kh:
        w = csv.writer(fh)
        k = csv.writer(kh)
        w.writerow(["row", "format", "prompt", "output", "what a good answer "
                    "looks like", "register_0_2", "structure_0_2",
                    "legal_correctness_0_2", "invented_citations",
                    "jurisdiction_leak_0_1", "notes"])
        k.writerow(["row", "system", "prompt_id"])
        for i, r in enumerate(rows, 1):
            w.writerow([i, r["fmt"], r["prompt"], r["output"], r["expect"],
                        "", "", "", len(r.get("invented", [])), "", ""])
            k.writerow([i, r["system"], r["id"]])
    print(f"  blind sheet -> {sheet_path}  ({len(rows)} rows)")
    print(f"  key (do NOT open while scoring) -> {key_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt")
    ap.add_argument("--tokenizer")
    ap.add_argument("--hf")
    ap.add_argument("--name")
    ap.add_argument("--sheet", action="store_true")
    ap.add_argument("--prompt-set", default="house",
                    choices=["house", "generic"],
                    help="house = PROMPTS above, written for our model and "
                         "mirroring our corpus layouts; generic = "
                         "generic_prompts.GENERIC, neutral prose for "
                         "cross-model comparison")
    ap.add_argument("--prompts-only", action="store_true")
    a = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    if a.prompt_set == "generic":
        from generic_prompts import build
        prompts = build()
        tag = "generic_"
    else:
        prompts = PROMPTS
        tag = ""
    json.dump(prompts, io.open(os.path.join(OUT, f"{tag}prompts.json"), "w",
                               encoding="utf-8"), ensure_ascii=False, indent=1)
    by = Counter(p["fmt"] for p in prompts)
    print(f"{len(prompts)} {a.prompt_set} prompts: {dict(by)}")
    if a.prompts_only:
        return 0
    if a.sheet:
        make_sheet()
        return 0
    if not a.name:
        sys.exit("--name is required so outputs can be told apart")

    idx = None
    if os.path.exists(INDEX):
        idx = json.load(io.open(INDEX, encoding="utf-8"))
        try:
            _assert_sane(idx)
        except SystemExit as e:
            print(f"  cached index failed validation, rebuilding: {e}")
            idx = None
    if idx is None:
        idx = build_index()

    if a.ckpt:
        outs = generate_ours(a.ckpt, a.tokenizer, prompts)
    elif a.hf:
        outs = generate_hf(a.hf, prompts)
    else:
        sys.exit("give --ckpt or --hf")

    recs, tot_e, tot_ok, tot_bad = [], 0, 0, 0
    for p, o in zip(prompts, outs):
        e, ok, bad = check_citations(o, idx, p["prompt"])
        tot_e += e; tot_ok += ok; tot_bad += len(bad)
        recs.append({**p, "output": o, "emitted": e, "existing": ok,
                     "invented": bad})
    json.dump(recs, io.open(os.path.join(OUT, f"{tag}gen_{a.name}.json"), "w",
                            encoding="utf-8"), ensure_ascii=False, indent=1)

    print(f"\n  {a.name}: citations emitted {tot_e}, exist {tot_ok}, "
          f"invented {tot_bad}")
    if tot_e:
        print(f"  hallucination rate {100*tot_bad/tot_e:.1f}% "
              f"(lower is better; a model that cites nothing scores 0/0)")
    print(f"  -> {os.path.join(OUT, f'gen_{a.name}.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

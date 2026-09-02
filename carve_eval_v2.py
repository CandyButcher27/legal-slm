#!/usr/bin/env python3
"""
carve_eval_v2.py — hold out evaluation data, with ids that actually resolve.

Supersedes carve_eval.py, which was wrong in two ways that together made the
statute benchmark worthless.

  1. IT SYNTHESISED IDS. `carve_eval.py:193` built held-out ids as
     f"indiacode:central_acts:{num}" from the SOURCE repo's section number,
     while corpus ids are ROW INDICES assigned during conversion. The two
     numbering schemes overlap numerically, so the ids looked valid and were
     not. Measured: 500 eval items produced 193 distinct ids, 140 of which
     existed in the corpus, and ZERO of those 140 pointed at the right
     document. Every one excluded an unrelated document while the real eval
     text stayed in training.

         held id  indiacode:central_acts:1
           eval item  "This Act may be called the National Council for
                       Teacher Education Act, 1993"
           corpus doc "The Customs Tariff Act, 1975 - Duties specified in
                       the Schedules to be levied"

  2. IT RAN TOO EARLY. Carving before deduplication means a held-out document
     can have an exact duplicate under a different id; dedup then keeps the
     duplicate, and the packer's id-based exclusion never sees it. Carving
     from the DEDUPED corpus removes that failure mode by construction — there
     are no duplicates left to leak through.

So this version reads the deduped corpus, takes every id from the document it
actually came from, and refuses to write anything until it has verified that
each held-out id resolves to the document the eval item was built from. The
guard is the point: the previous version would have failed it immediately.

The Act title is recoverable from the text itself — line 0 is the Act, line 1
the section heading, the rest the body, on 100% of 22,000 sampled records — so
the statute task needs no join back to the source repo.

    python run_stage.py 5.3b carve_eval_v2.py -- --src data/dedup
"""
from __future__ import annotations

import argparse
import glob
import io
import json
import os
import random
import sys
from collections import Counter, defaultdict

import pyarrow.parquet as pq

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

EVAL = r"D:\SLM++\data\eval2"
HELDOUT = r"D:\SLM++\data\heldout_ids_v2.json"
LABEL_CACHE = r"D:\SLM++\data\nyaya_labels.json"

SEED = 20260902


def load(src, name, cols):
    p = os.path.join(src, name + ".parquet")
    if not os.path.exists(p):
        return
    for b in pq.ParquetFile(p).iter_batches(batch_size=2000, columns=cols):
        yield from b.to_pylist()


def carve_statute(src, n, held, provenance):
    """Section text -> which Act. Distractors are other Acts in the corpus.

    The id is the document's own id, never reconstructed from anything.
    """
    rows = []
    for r in load(src, "indiacode__central_acts", ["uid", "id", "text"]):
        parts = r["text"].split("\n")
        if len(parts) < 3:
            continue
        act = parts[0].strip()
        body = "\n".join(parts[2:]).strip()
        if act.lower().startswith("the ") and len(body) > 300:
            rows.append((r["uid"], act, body))
    if not rows:
        print("  no India Code documents found — skipping statute task")
        return []
    acts = sorted({a for _, a, _ in rows})
    print(f"  {len(rows):,} sections across {len(acts):,} Acts")

    rnd = random.Random(SEED)
    rnd.shuffle(rows)
    out = []
    for did, act, body in rows[:n]:
        wrong = rnd.sample([a for a in acts if a != act], 3)
        choices = [act] + wrong
        rnd.shuffle(choices)
        excerpt = body[:1500]
        out.append(dict(id=did, act=act,
                        question=f"Which Act does this section belong to?\n\n{excerpt}",
                        choices=choices, answer=choices.index(act)))
        held.add(did)
        provenance[did] = excerpt[:200]
    return out


def carve_outcome(src, n, held, provenance):
    """Accept/reject prediction, stratified on the NyayaAnumana label."""
    if not os.path.exists(LABEL_CACHE):
        print("  no label cache — skipping outcome task")
        return []
    labels = json.load(io.open(LABEL_CACHE, encoding="utf-8"))
    by = defaultdict(list)
    cols = ["uid", "id", "text", "year", "slice", "jurisdiction",
            "doc_type", "law_era", "court", "outcome"]
    for r in load(src, "nyayaanumana__all_courts", cols):
        lb = r.get("outcome") or labels.get(r["id"].split(":", 2)[-1])
        if lb is None or not (800 < len(r["text"]) < 40000):
            continue
        by[str(lb)].append({k: r[k] for k in cols} | {"label": str(lb)})
    if not by:
        print("  no labelled NyayaAnumana documents found — skipping outcome task")
        return []
    print(f"  label distribution: { {k: len(v) for k, v in by.items()} }")
    per = max(1, n // len(by))
    rnd = random.Random(SEED)
    out = []
    for lb, docs in by.items():
        rnd.shuffle(docs)
        out += docs[:per]
    rnd.shuffle(out)
    for d in out:
        held.add(d["uid"])
        provenance[d["uid"]] = d["text"][:200]
    return out


def slice_sizes(src):
    """Characters available per slice, so the holdout can be a fraction of it."""
    tot = Counter()
    for f in sorted(glob.glob(os.path.join(src, "*.parquet"))):
        name = os.path.basename(f)[:-len(".parquet")]
        for r in load(src, name, ["text", "slice"]):
            sl = r["slice"]
            if sl.endswith(("QUARANTINE", "MASKED")) or sl == "posttrain":
                continue
            tot[sl] += len(r["text"])
    return tot


def carve_ppl(src, tokens_per_slice, held, provenance, max_frac=0.05):
    """Held-out text per slice for bits-per-byte. ~4.4 chars per token.

    THE HOLDOUT IS CAPPED AS A FRACTION OF EACH SLICE. A flat 20M-token target
    is fine for a large slice and ruinous for a small one: the `statutes` slice
    holds only 9.6M tokens after dedup, so a flat target consumed 34,909 of
    35,409 India Code documents — 98.6% of the source. Decontamination then
    correctly removed the training copies, which would have left the corpus with
    essentially no statutory text and made the 3x statute upsampling multiply
    nothing.

    A few hundred thousand tokens is ample for a stable bits-per-byte estimate,
    so capping at max_frac of the slice costs the evaluation almost nothing and
    protects the training data.
    """
    sizes = slice_sizes(src)
    caps = {sl: min(tokens_per_slice * 4.4, c * max_frac)
            for sl, c in sizes.items()}
    print(f"    {'slice':16s}{'available':>14}{'holdout cap':>14}{'% of slice':>12}")
    for sl in sorted(sizes):
        print(f"    {sl:16s}{sizes[sl]/1e6:>13.1f}M{caps[sl]/1e6:>13.1f}M"
              f"{100*caps[sl]/max(1, sizes[sl]):>11.1f}%")
    got = Counter()
    out = defaultdict(list)
    cols = ["uid", "id", "text", "slice", "jurisdiction", "doc_type",
            "law_era", "court", "year", "source", "subset"]
    for f in sorted(glob.glob(os.path.join(src, "*.parquet"))):
        name = os.path.basename(f)[:-len(".parquet")]
        for r in load(src, name, cols):
            sl = r["slice"]
            if sl.endswith(("QUARANTINE", "MASKED")) or sl == "posttrain":
                continue
            if got[sl] >= caps.get(sl, 0) or r["uid"] in held:
                continue
            out[sl].append({k: r[k] for k in cols})
            got[sl] += len(r["text"])
            held.add(r["uid"])
            provenance[r["uid"]] = r["text"][:200]
    print("")
    print(f"    {'slice':16s}{'docs':>9}{'chars':>11}{'tokens':>11}"
          f"{'% of slice':>12}")
    for sl, c in sorted(got.items()):
        print(f"    {sl:16s}{len(out[sl]):>9,}{c/1e6:>10.1f}M{c/4.4/1e6:>10.1f}M"
              f"{100*c/max(1, sizes.get(sl, 1)):>11.1f}%")
    return out


def verify(src, held, provenance):
    """Every held-out id must resolve to the document it was taken from.

    This is the check the previous version would have failed: it is not enough
    for an id to exist, the text behind it has to be the text the eval item was
    built from.
    """
    found = 0
    wrong = []
    for f in sorted(glob.glob(os.path.join(src, "*.parquet"))):
        name = os.path.basename(f)[:-len(".parquet")]
        for r in load(src, name, ["uid", "text"]):
            if r["uid"] not in held:
                continue
            found += 1
            snippet = provenance.get(r["uid"], "")[:120]
            if snippet and snippet not in r["text"]:
                wrong.append(r["uid"])
    missing = len(held) - found
    print(f"  held-out ids            {len(held):>8,}")
    print(f"  resolved in the corpus  {found:>8,}")
    print(f"  MISSING                 {missing:>8,}")
    print(f"  resolved but WRONG doc  {len(wrong):>8,}")
    return missing == 0 and not wrong


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=r"D:\SLM++\data\dedup",
                    help="corpus to carve from; must be post-dedup")
    ap.add_argument("--outcome", type=int, default=2000)
    ap.add_argument("--statute", type=int, default=500)
    ap.add_argument("--ppl-tokens", type=int, default=20_000_000)
    ap.add_argument("--force", action="store_true",
                    help="write even if verification fails (do not use)")
    a = ap.parse_args()

    if not glob.glob(os.path.join(a.src, "*.parquet")):
        print(f"no parquet in {a.src} — has dedup finished?")
        return 1

    os.makedirs(EVAL, exist_ok=True)
    held = set()
    provenance = {}

    print("[1/4] statute identification")
    st = carve_statute(a.src, a.statute, held, provenance)
    print(f"  -> {len(st):,} items, 4-way multiple choice")

    print("\n[2/4] outcome prediction")
    oc = carve_outcome(a.src, a.outcome, held, provenance)
    print(f"  -> {len(oc):,} items  {dict(Counter(d['label'] for d in oc))}")

    print("\n[3/4] held-out perplexity per slice")
    pp = carve_ppl(a.src, a.ppl_tokens, held, provenance)

    print("\n[4/4] verifying every held-out id resolves to its own document")
    ok = verify(a.src, held, provenance)
    if not ok and not a.force:
        print("\n  VERIFICATION FAILED — nothing written.")
        print("  This is the guard that carve_eval.py lacked; fix the cause "
              "rather than passing --force.")
        return 2
    print("  verification passed" if ok else "  verification FAILED, forced")

    json.dump(st, io.open(os.path.join(EVAL, "statute_id.json"), "w",
                          encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump(oc, io.open(os.path.join(EVAL, "outcome_prediction.json"), "w",
                          encoding="utf-8"), ensure_ascii=False, indent=1)
    for sl, docs in pp.items():
        json.dump(docs, io.open(os.path.join(EVAL, f"ppl_{sl}.json"), "w",
                                encoding="utf-8"), ensure_ascii=False)
    json.dump(sorted(held), io.open(HELDOUT, "w", encoding="utf-8"))

    print(f"\n  eval sets -> {EVAL}")
    print(f"  held out {len(held):,} document ids -> {HELDOUT}")
    print("  The packer MUST skip these ids. Nothing here may enter training.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

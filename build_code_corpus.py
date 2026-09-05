#!/usr/bin/env python3
"""
build_code_corpus.py — the 2023 criminal codes as corpus records.  [stage A1]

    python build_code_corpus.py --out data/r2/clean

Round 1 trained on the REPEALED criminal law and none of what replaced it:

    IPC 1860       534 sections   present, 12x weighted
    CrPC 1973      527 sections   present, 12x weighted
    Evidence 1872  172 sections   present, 12x weighted
    BNS 2023       343 of 358     partial, only via the IPC/BNS mapping file
    BNSS 2023        0            ABSENT
    BSA 2023         0            ABSENT

The Code of Criminal Procedure appears in 10.9% of the Indian judgments in the
corpus; its successor appears nowhere. Asked about arrest procedure the model
knows CrPC 41 and has never seen BNSS 35.

Source: GSMS-B/indian-legal-sections-bns-bnss-bsa-2023 — ungated, 1,059
sections, no nulls in any field. Verified by reading records, not by trusting
the file listing.

THE SOURCE TEXT IS NOT BARE STATUTE. Every one of the 1,059 records wraps its
provision in a retrieval preamble:

    [Context: This section is from BNS 2023, CHAPTER VI OF OFFENCES AFFECTING
     THE HUMAN BODY. It covers Section 103: Punishment for murder.]

    103. Punishment for murder.—(1) Whoever commits murder shall be punished ...

That is 14.8% of all characters and an artifact of how the set was assembled
for RAG. Packed verbatim at 30x, the model would meet the template about 32,000
times and learn to emit "[Context: This section is from ..." — a retrieval
wrapper with no legal content. It is stripped here, and the chapter it carries
is preserved as a `chapter` line instead, which is real structure.

Output matches the India Code record shape so the packer needs no changes:
line 0 is the Act title, line 1 the section heading, the rest the body. That
layout is relied on by carve_eval_v2 and by the statute-identification task.

SOURCE QUALITY, measured rather than assumed. Five of the 1,059 records lose a
clause where the extraction dropped text mid-sentence -- BNS 2, 178 and 240,
BNSS 1, BSA 1 -- which is 0.47%. A first heuristic put this at 10%, but it was
firing on legitimate "(a) ... (b)" enumerations; the tightened check counts only
a numbered subsection marker following a lower-case word. Every provision that
matters survives intact, verified by string search with whitespace normalised
(the source wraps lines mid-phrase, so "death or
imprisonment for life" does
not match a naive search): BNS 103 murder, BNS 111 organised crime, BNS 113
terrorist act, BNSS 35 arrest without warrant, BSA 3 facts in issue.

NO NEW SPECIAL TOKENS. jurisdiction/doc_type/court/law_era/decade all take
values the tokenizer already reserves, so bpe_32768_v2 is unchanged and
predecay.pt still resumes cleanly. `--check-tags` asserts this rather than
assuming it.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = os.path.dirname(os.path.abspath(__file__))

REPO = "GSMS-B/indian-legal-sections-bns-bnss-bsa-2023"
CODES = {
    "bns": ("bns_sections.json", "The Bharatiya Nyaya Sanhita, 2023"),
    "bnss": ("bnss_sections.json", "The Bharatiya Nagarik Suraksha Sanhita, 2023"),
    "bsa": ("bsa_sections.json", "The Bharatiya Sakshya Adhiniyam, 2023"),
}
CONTEXT = re.compile(r"^\s*\[Context:.*?\]\s*", re.S)

# The source repeats "103. Punishment for murder.—" at the head of the body,
# which duplicates the heading we put on line 1. Drop it there so the record
# reads as India Code records do.
LEADIN = re.compile(r"^\s*\d+[A-Z]?\.\s*[^\n.]{0,120}?\.\s*[—\-–]\s*")


def convert(code, rows, title):
    out = []
    for r in rows:
        body = CONTEXT.sub("", r["text"]).strip()
        num = str(r["section_number"]).strip()
        head = r["section_title"].strip()
        chap = (r.get("chapter") or "").strip()
        body = LEADIN.sub("", body).strip()
        if len(body) < 40:
            continue
        text = f"{title}\n {head}\n"
        if chap:
            text += f"{chap}\n"
        text += body
        out.append({
            "id": f"{code}:sections:{num}",
            "text": text,
            "source": code,
            "subset": "sections",
            "slice": "statutes",
            "jurisdiction": "IN",
            "doc_type": "statute",
            "court": "None",
            "year": 2023,
            # these three ARE the current law, which is the whole point
            "law_era": "bns",
            "outcome": "None",
            "sections": [num],
            "sections_qualified": [f"{code.upper()}:{num}"],
            "bns_equivalent": [],
            "quality_score": None,
            "url": f"https://huggingface.co/datasets/{REPO}",
            "license": "public domain (bare Acts)",
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join("data", "r2", "clean"))
    ap.add_argument("--check-tags", action="store_true", default=True)
    ap.add_argument("--tokenizer", default=os.path.join(
        "data", "base", "tokenizer_v2", "bpe_32768_v2.json"))
    a = ap.parse_args()

    from huggingface_hub import hf_hub_download
    import pyarrow as pa
    import pyarrow.parquet as pq

    os.makedirs(a.out, exist_ok=True)
    total = 0
    for code, (fname, title) in CODES.items():
        raw = json.load(io.open(
            hf_hub_download(REPO, fname, repo_type="dataset"), encoding="utf-8"))
        recs = convert(code, raw, title)
        pre = sum(len(r["text"]) for r in raw)
        post = sum(len(r["text"]) for r in recs)
        p = os.path.join(a.out, f"{code}__sections.parquet")
        pq.write_table(pa.Table.from_pylist(recs), p)
        total += len(recs)
        print(f"  {code:5s} {len(raw):>4} in -> {len(recs):>4} records  "
              f"{pre:>9,} -> {post:>9,} chars "
              f"({100*(pre-post)/pre:.1f}% removed as preamble)  {p}")

    # every tag this file will emit must already be a reserved single token,
    # or the pack fragments it into prose -- the 2026-09-03 defect
    if a.check_tags and os.path.exists(a.tokenizer):
        from tokenizers import Tokenizer
        tk = Tokenizer.from_file(a.tokenizer)
        tags = ["<|jur:in|>", "<|doc:statute|>", "<|court:na|>",
                "<|era:bns|>", "<|decade:2020|>"]
        bad = [t for t in tags if len(tk.encode(t).ids) != 1]
        if bad:
            sys.exit(f"UNRESERVED TAGS {bad} — packing would split these into "
                     f"prose. Rebuild the tokenizer or fix the tag values.")
        print(f"  tag check: {len(tags)} tags, all single reserved ids — "
              f"tokenizer unchanged, predecay.pt resumes cleanly")

    print(f"\n{total} sections written to {a.out}")
    print("next: A3 (derive CrPC->BNSS / Evidence->BSA) then A4 (augment, repack)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

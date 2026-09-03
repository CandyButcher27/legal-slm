#!/usr/bin/env python3
"""
augment_bns_v2.py — stage 5.9b, annotate IPC citations with BNS equivalents.

Reads data/decontaminated, writes data/augmented2. Input untouched.

    python run_stage.py 5.9b augment_bns_v2.py -- \n        --src data/decontaminated --out data/augmented2

TWO CHANGES FROM v1, both found by measuring what v1 actually produced.

  THE ERA TAG CONTRADICTED THE CONTENT. v1 appended BNS text to 801,714
  documents and left every one of them at law_era="ipc". Measured afterwards:
  799,433 annotated documents tagged `ipc`, 2,280 tagged `bns`. So the corpus
  asserted "this is IPC-era law" on documents that discuss the BNS, and
  <|era:bns|> rested on 3,618 documents — 0.04% of the corpus — leaving the era
  conditioning path useless at inference. v2 sets law_era="both", which is the
  honest value for an IPC-era judgment carrying a note on its BNS successor.

  THREE LEAD PHRASINGS WERE TOO FEW. At 801,714 annotations each of v1's three
  leads appeared about 267,000 times, and 18.6% of the entire High Court set
  ended with one of them. That is a stylistic attractor strong enough that the
  model would emit a BNS note unprompted. v2 ships twelve, so twelve leads by
  ten body templates gives 120 surface forms instead of 30.

v1 is kept as augment_bns.py: it produced data/augmented, and the shards in
data/shards_v1_partial came from that, so the code that made them still exists.

WHY IN-DOCUMENT, NOT STANDALONE PASSAGES. An earlier design generated separate
sentences stating each mapping, capped to avoid repetition. Annotating the
document itself is stronger, and the difference is the same one the dedup stage
turns on:

  - Repeating a whole document teaches nothing. Same text, no new information.
    That is what stage 5.6a removed.
  - Repeating a short factual clause across 88,866 DIFFERENT judgments is how a
    model actually acquires a fact: the same mapping seen in varied context,
    spaced through training.

So the mapping for IPC 302 is not stated 100 times in isolation; it is attached
to 88,866 real cases in which that section was applied, which is the connection
the model needs.

COVERAGE IS 18% OF INDIAN LEGAL, AND THAT IS THE CEILING. Of 4,475,253 Indian
documents, 51.3% cite some provision but only 18.0% carry an IPC-to-BNS join.
The rest cite the CrPC, CPC, Evidence Act, Income Tax Act or service rules. The
BNS replaces only the Indian Penal Code — the CrPC became the BNSS and the
Evidence Act the BSA — and we hold neither of those tables. Acquiring them
would roughly triple what can be annotated.

THREE THINGS THIS DELIBERATELY DOES NOT DO:

  It appends rather than inlining. Editing mid-text with a regex risks
  corrupting judgment bodies for a marginal gain in coupling.

  It rotates ten phrasings, chosen deterministically from the document uid, so
  the clause is not literally identical 88,866 times and the model learns the
  mapping rather than one sentence pattern.

  It does not upweight. Annotated documents keep their existing weights;
  synthetic text should not be amplified on top of being added.

Every touched document gets `bns_annotated = True`, so slot 2 can ablate the
augmentation and the generation eval can report on annotated and untouched
documents separately.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import sys
from collections import Counter

import pyarrow as pa
import pyarrow.parquet as pq

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SRC = r"D:\SLM++\data\decontaminated"
OUT = r"D:\SLM++\data\augmented2"
MAPFILE = "ipc_bns_map__mapping.parquet"
REPORT = r"D:\SLM++\data\augment_report_v2.json"

# Ten phrasings. Variety matters: a single template repeated 800k times teaches
# the sentence, not the mapping.
TEMPLATES = [
    "Statutory correspondence: Section {ipc} of the Indian Penal Code, 1860"
    "{ipc_h} corresponds to Section {bns} of the Bharatiya Nyaya Sanhita, "
    "2023{bns_h}.",

    "Note on the current law: the offence under Section {ipc} IPC{ipc_h} is "
    "now dealt with by Section {bns} of the Bharatiya Nyaya Sanhita, 2023.",

    "Under the Bharatiya Nyaya Sanhita, 2023, the provision corresponding to "
    "Section {ipc} of the Indian Penal Code{ipc_h} is Section {bns}.",

    "For reference, Section {ipc} IPC{ipc_h} has been re-enacted as Section "
    "{bns} of the Bharatiya Nyaya Sanhita, 2023{bns_h}.",

    "The equivalent of Section {ipc} of the Indian Penal Code{ipc_h} in the "
    "Bharatiya Nyaya Sanhita, 2023 is Section {bns}.",

    "Following the commencement of the Bharatiya Nyaya Sanhita, 2023, an "
    "offence under Section {ipc} IPC{ipc_h} falls under Section {bns} BNS.",

    "Section {ipc} of the Indian Penal Code{ipc_h} now appears as Section "
    "{bns} of the Bharatiya Nyaya Sanhita, 2023{bns_h}.",

    "Corresponding provision: IPC Section {ipc}{ipc_h} — BNS Section "
    "{bns}{bns_h}.",

    "In terms of the Bharatiya Nyaya Sanhita, 2023, the offence formerly "
    "punishable under Section {ipc} IPC{ipc_h} is punishable under Section "
    "{bns}.",

    "Section {bns} of the Bharatiya Nyaya Sanhita, 2023{bns_h} replaces "
    "Section {ipc} of the Indian Penal Code, 1860{ipc_h}.",
]

# TWELVE LEADS, NOT THREE. v1 shipped three, and with 801,714 annotated
# documents each string appeared about 267,000 times — 18.6% of the whole High
# Court set ends with one of three fixed sentences. That is a strong stylistic
# attractor: the model learns "an Indian judgment ends with a BNS note" and
# emits one unprompted. Twelve leads crossed with ten body templates gives 120
# surface forms instead of 30, so the mapping is what recurs rather than the
# sentence carrying it.
LEAD = [
    "\n\nStatutory correspondence under the Bharatiya Nyaya Sanhita, 2023:\n",
    "\n\nNote on current law:\n",
    "\n\nCorresponding provisions of the Bharatiya Nyaya Sanhita, 2023:\n",
    "\n\nPosition under the Bharatiya Nyaya Sanhita, 2023:\n",
    "\n\nEditorial note on the present statutory position:\n",
    "\n\nThe provisions cited above now read as follows under the "
    "Bharatiya Nyaya Sanhita, 2023:\n",
    "\n\nFor the current statutory equivalents:\n",
    "\n\nStatutory note — Indian Penal Code and Bharatiya Nyaya Sanhita:\n",
    "\n\nHow the sections cited above map to the Bharatiya Nyaya Sanhita, "
    "2023:\n",
    "\n\nReaders should note the following correspondences:\n",
    "\n\nUnder the law as it now stands:\n",
    "\n\nRelevant statutory correspondences:\n",
]


def load_ipc2bns():
    """IPC section -> BNS section, from the source table, keyed not positional.

    THE `bns_equivalent` COLUMN CANNOT BE USED FOR THIS. build_corpus_v2 builds
    `sections_qualified` and `bns_equivalent` as two INDEPENDENTLY SORTED lists:

        qual = sorted("IPC:" + s for s in q)
        bns  = sorted({... for s in q if s in IPC2BNS})

    String sort puts IPC:193 before IPC:21, while BNS:2(28) sorts before
    BNS:229 because "(" precedes "2". The lists also differ in length whenever
    a cited section has no mapping. So element i of one has never corresponded
    to element i of the other, and pairing them positionally produced crossed
    annotations — "Section 193 IPC (false evidence) is Section 2(28)" when 193
    maps to 229 — which would have taught the model false law at scale.

    Looking the mapping up by key removes the failure entirely.
    """
    hub = os.path.join(r"D:\SLM++", "hf_cache", "hub")
    d = glob.glob(os.path.join(hub, "datasets--nandhakumarg--IPC_and_BNS_transformation",
                               "snapshots", "*"))
    if not d:
        print("  WARNING: IPC/BNS source table not found; cannot annotate")
        return {}
    import ast
    import csv
    import io as _io
    out = {}
    for row in csv.DictReader(_io.open(
            os.path.join(d[0], "IPC and BNS transformation .csv"),
            encoding="utf-8", errors="replace")):
        try:
            r = ast.literal_eval(row["response"])
        except Exception:
            continue
        i, b = str(r.get("IPC Section", "")).strip(), str(r.get("BNS Section", "")).strip()
        if i and b:
            out[i] = b
    print(f"  IPC->BNS table: {len(out):,} mappings, looked up by key")
    return out


def build_headings(src):
    """section number -> heading, for both codes, from the mapping file."""
    ipc, bns = {}, {}
    p = os.path.join(src, MAPFILE)
    if not os.path.exists(p):
        print(f"  WARNING: {MAPFILE} not found; annotations will carry no headings")
        return ipc, bns
    for b in pq.ParquetFile(p).iter_batches(batch_size=500, columns=["text"]):
        for t in b.column("text").to_pylist():
            m = re.search(r"IPC Section\s+(\d+[A-Z]{0,2})\s*:\s*([^\n]{3,90})", t)
            if m:
                ipc.setdefault(m.group(1), m.group(2).strip().rstrip("."))
            m2 = re.search(r"BNS Section\s+(\d+[A-Z]{0,2})\s*:\s*([^\n]{3,90})", t)
            if m2:
                bns.setdefault(m2.group(1), m2.group(2).strip().rstrip("."))
    print(f"  headings: {len(ipc):,} IPC, {len(bns):,} BNS")
    return ipc, bns


def pick(uid, n):
    """Deterministic choice from the uid, so a rerun is byte-identical."""
    h = int.from_bytes(hashlib.blake2b(uid.encode(), digest_size=8).digest(), "big")
    return h % n


def aligned_equivalents(quals, table):
    """BNS list ALIGNED to sections_qualified: same length, same order.

    build_corpus_v2 sorted the two columns independently, so element i of one
    never corresponded to element i of the other. This rebuilds the column so
    that the obvious reading — zip(sections_qualified, bns_equivalent) — is
    correct by construction. Unmapped and repealed sections hold None rather
    than being dropped, which is what made the lengths diverge before.
    """
    out = []
    for q in quals or []:
        ipc_no = (q or "").split(":", 1)[-1].strip()
        bns_no = table.get(ipc_no)
        if not bns_no:
            out.append(None)
        elif "repeal" in bns_no.lower():
            out.append("BNS:REPEALED")
        else:
            out.append("BNS:" + bns_no)
    return out


def render(uid, quals, table, ipc_h, bns_h, max_items=6):
    """Build the correspondence block for one document, by KEY lookup."""
    seen, lines = set(), []
    for q in quals or []:
        if not q:
            continue
        ipc_no = q.split(":", 1)[-1].strip()
        bns_no = table.get(ipc_no)
        if not bns_no or "repeal" in bns_no.lower():
            continue           # repealed sections have no BNS successor
        if (ipc_no, bns_no) in seen:
            continue
        seen.add((ipc_no, bns_no))
        t = TEMPLATES[pick(uid + ipc_no, len(TEMPLATES))]
        lines.append("  " + t.format(
            ipc=ipc_no, bns=bns_no,
            ipc_h=f" ({ipc_h[ipc_no]})" if ipc_no in ipc_h else "",
            bns_h=f" ({bns_h[bns_no]})" if bns_no in bns_h else ""))
        if len(lines) >= max_items:
            break
    if not lines:
        return None
    return LEAD[pick(uid, len(LEAD))] + "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=SRC)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--max-items", type=int, default=6,
                    help="most mappings annotated on one document")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(a.src, "*.parquet")))
    if not files:
        print(f"no parquet in {a.src}")
        return 1
    table = load_ipc2bns()
    if not table:
        return 1
    ipc_h, bns_h = build_headings(a.src)
    os.makedirs(a.out, exist_ok=True)

    print(f"\n{'source':34s}{'docs':>10}{'annotated':>11}{'%':>7}{'chars added':>14}")
    print("-" * 78)
    tot_n = tot_a = tot_c = tot_r = tot_t = 0
    per_source = {}
    tmpl_use = Counter()

    for f in files:
        base = os.path.basename(f)
        pf = pq.ParquetFile(f)
        schema = pf.schema_arrow
        if "bns_annotated" not in schema.names:
            schema = schema.append(pa.field("bns_annotated", pa.bool_()))
        w = None
        n = ann = added = realigned = retagged = 0
        for b in pf.iter_batches(batch_size=1000):
            rows = []
            for r in b.to_pylist():
                n += 1
                block = None
                # The mapping file is the source of these facts; annotating it
                # with its own content adds noise and teaches nothing.
                if base != MAPFILE and r.get("sections_qualified"):
                    block = render(r.get("uid") or r["id"],
                                   r["sections_qualified"], table,
                                   ipc_h, bns_h, a.max_items)
                # Rewrite bns_equivalent so it is positionally aligned with
                # sections_qualified. The column arrives misaligned from
                # build_corpus_v2; leaving it that way means the obvious way to
                # read it is the wrong way.
                if r.get("sections_qualified"):
                    r["bns_equivalent"] = aligned_equivalents(
                        r["sections_qualified"], table)
                    realigned += 1
                if block:
                    r["text"] = r["text"] + block
                    r["bns_annotated"] = True
                    # THE ERA TAG MUST STOP CONTRADICTING THE CONTENT. v1 left
                    # these at law_era="ipc" while appending BNS text, so
                    # 799,433 documents carried a tag asserting the opposite of
                    # what they contain — and <|era:bns|> was left resting on
                    # 3,618 documents, 0.04% of the corpus, making the era
                    # conditioning path useless at inference. "both" is the
                    # honest value: an IPC-era judgment carrying a note about
                    # its BNS successor spans both statutes. The tag is
                    # reserved in train_tokenizer.SPECIAL as of the v2
                    # tokenizer; pack_corpus.validate_tags refuses to pack
                    # against a tokenizer that lacks it.
                    if (r.get("law_era") or "na") in ("ipc", "na"):
                        r["law_era"] = "both"
                    retagged += 1
                    ann += 1
                    added += len(block)
                    tmpl_use[len(block.split("\n")) - 2] += 1
                else:
                    r["bns_annotated"] = False
                rows.append(r)
            if rows and not a.dry_run:
                w = w or pq.ParquetWriter(os.path.join(a.out, base), schema,
                                          compression="zstd")
                w.write_table(pa.Table.from_pylist(rows, schema=schema))
        if w:
            w.close()
        tot_n += n; tot_a += ann; tot_c += added; tot_r += realigned
        tot_t += retagged
        per_source[base] = {"docs": n, "annotated": ann, "chars_added": added,
                            "realigned": realigned, "retagged_era_both": retagged}
        print(f"  {base[:32].replace('.parquet',''):34s}{n:>10,}{ann:>11,}"
              f"{100*ann/max(1,n):>6.1f}%{added/1e6:>13.1f}M", flush=True)

    print("-" * 78)
    print(f"  {'TOTAL':34s}{tot_n:>10,}{tot_a:>11,}{100*tot_a/max(1,tot_n):>6.1f}%"
          f"{tot_c/1e6:>13.1f}M")
    print(f"\n  ~{tot_c/4.6/1e6:.1f}M tokens added "
          f"({100*tot_c/4.6/12.0e9:.2f}% of a 12B corpus)")
    print(f"  mappings per annotated document: "
          f"{ {k: v for k, v in sorted(tmpl_use.items())} }")
    json.dump({"annotated": tot_a, "documents": tot_n, "chars_added": tot_c,
               "retagged_era_both": tot_t,
               "templates": len(TEMPLATES), "max_items": a.max_items,
               "per_source": per_source},
              open(REPORT, "w", encoding="utf-8"), indent=1)
    print(f"  report -> {REPORT}")
    if a.dry_run:
        print("  dry run — nothing written")
    else:
        print(f"  augmented corpus -> {a.out}")
        print("  NOTE: the tokenizer must be retrained on this corpus before "
              "packing; new text shifts the BPE merges.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

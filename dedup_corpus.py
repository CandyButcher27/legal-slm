#!/usr/bin/env python3
"""
dedup_corpus.py — stage 5.6a, exact deduplication with metadata merging.

Reads data/filtered2/*.parquet, writes data/dedup/*.parquet. Input is never
modified.

Two documents are the same when their normalised text is byte-identical. The
normalisation collapses ALL whitespace — newlines included — so a document is
hashed as one long line, and reformatting, re-indentation and trailing blank
lines do not defeat the match. A single differing character does defeat it;
near-misses are stage 5.6b's job, not this one's.

    level 3 (default)  strip, collapse whitespace, lowercase
    level 4            also normalise curly quotes and en/em dashes

Both hashes are always computed and the report states how many additional
clusters level 4 would have merged, so the choice between them is settled by
the run rather than by assertion. Only the chosen level decides what is
removed.

WHY EXACT BEFORE MINHASH. A single MinHash pass at 0.80 would catch these too,
so this stage is an optimisation and a precision choice rather than a
necessity. It earns its place four ways: it is O(n) against MinHash's
permutations-plus-banding-plus-verification; a 64-permutation sketch estimates
Jaccard with roughly 12.5% standard error, so identical pairs can fall below
threshold and survive, which is an avoidable error on text that is genuinely
identical; large exact-duplicate clusters are what make LSH candidate
generation blow up, since a text with 8 copies contributes 28 pairs before any
real work; and "these are byte-identical" needs no threshold to defend.

NOTHING IS DISCARDED BY WINNING. Within a cluster the metadata is merged rather
than the loser being thrown away — the texts are identical, so taking `court`
from one copy and `outcome` from another is lossless. Ordering therefore
decides only which `id` and `source` label the survivor carries, plus tie-breaks
on genuinely conflicting fields, which are logged rather than silently resolved.

Ordering is by CANONICAL AUTHORITY, not by metadata richness. An earlier draft
ranked sources by which had `court` and `url` populated, which pushed statutes
below judgments — wrong twice over: it would let a judgment's reproduction of a
section outrank the section itself, and it contradicts the 3x sampling weight
the plan gives statutes. Since merging removed the metadata-loss concern, the
only criterion left is which copy is the source of record.

    python run_stage.py 5.6a dedup_corpus.py
    python run_stage.py 5.6a dedup_corpus.py -- --level 4
    python run_stage.py 5.6a dedup_corpus.py -- --dry-run
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SRC = r"D:\SLM++\data\filtered2"
OUT = r"D:\SLM++\data\dedup"
KEYS = r"D:\SLM++\data\dedup_keys.parquet"
CLUSTERS = r"D:\SLM++\data\dedup_clusters.parquet"
CONFLICTS = r"D:\SLM++\data\dedup_conflicts.parquet"
REPORT = r"D:\SLM++\data\dedup_report.json"

# Canonical authority, lowest number wins. Keyed on the parquet stem, because
# pile_of_law supplies both statutes and judgments and they rank differently.
RANK = {
    "indiacode__central_acts": 0,
    "ipc_bns_map__mapping": 0,
    "bns_scenarios__raw": 1,
    "injudgements__kanoon": 2,
    "nyayaanumana__all_courts": 3,
    "inlegalllama__cpt": 4,
    "iltur__cjpe_train": 5,
    "tathyanyaya__nyayafacts": 6,
    "vidhikdastaavej__docgen": 6,
    "highcourt__hc": 7,
    "pile_of_law__uscode": 8,
    "pile_of_law__cfr": 8,
    "pile_of_law__state_code": 8,
    "pile_of_law__us_bills": 8,
    "pile_of_law__constitutions": 8,
    "pile_of_law__eurlex": 8,
    "pile_of_law__courtlisteneropinions.0": 9,
    "pile_of_law__courtlisteneropinions.1": 9,
    "pile_of_law__echr": 9,
    "pile_of_law__canadian_decisions": 9,
    "open_australian__corpus": 9,
    "hfforlegal__us": 9,
    "fineweb_edu__sample-10BT": 10,
}
DEFAULT_RANK = 10

STATUTE_RANKS = {0, 1, 8}   # for flagging statute-vs-judgment clusters

# Licence is the one field that must NEVER merge permissively: if the same text
# arrives under both a permissive and a research-only licence, the survivor
# carries the restriction. Higher number is more restrictive.
LICENSE_RESTRICTION = {
    "public domain (India Code)": 0,
    "ODC-By": 1,
    "see card": 2,
    "research (see card)": 3,
}

# Merged by taking the first non-null in rank order. These are the fields whose
# loss motivated the ordering question in the first place.
MERGE_FIRST = ["court", "url", "outcome", "year", "slice", "jurisdiction",
               "doc_type", "law_era"]
# Fields that should agree within a cluster; disagreement is recorded.
CONFLICT_WATCH = ["slice", "jurisdiction", "doc_type", "law_era"]

QUOTES = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"',
                        "\u201d": '"', "\u2013": "-", "\u2014": "-"})
WS = re.compile(r"\s+")


def norm3(t: str) -> str:
    """Collapse the WHOLE document to one lowercase line.

    `\\s` matches newlines and tabs, so a 62-line statute becomes a single
    string with the same word count — verified on the Customs Tariff Act 1975
    record: 14,841 chars / 62 newlines / 2,613 words in, 14,840 / 0 / 2,613 out.
    """
    return WS.sub(" ", t.strip()).lower()


def norm4(t: str) -> str:
    return norm3(t).translate(QUOTES)


def digest2(s: str):
    """16-byte digest split into two uint64, so clustering is pure numpy.

    Storing the digest as bytes would force an object-dtype array and a Python
    comparison per row; two integer columns let the sort and the run-detection
    stay vectorised, which matters at 9M rows on a machine with little free RAM.
    """
    d = hashlib.blake2b(s.encode("utf-8", "replace"), digest_size=16).digest()
    return int.from_bytes(d[:8], "big"), int.from_bytes(d[8:], "big")


def stem(f):
    return os.path.basename(f)[:-len(".parquet")]


# ------------------------------------------------------------------ pass 1

def pass1_hashes(files):
    """Emit hashes only — no metadata.

    Metadata is fetched later, and only for rows that turn out to share a
    cluster. Carrying `url` for all 8.9M rows here would cost roughly a
    gigabyte for a column that is irrelevant to every singleton, and this
    machine has ~3 GB free while the filter runs.
    """
    # array.array, not Python lists. A list of 9.7M large ints costs a PyLong
    # object plus a pointer for every entry — about 216 bytes per document
    # across the seven columns, which measured 4.6 GB of private memory only
    # two files in, against 15.8 GB of RAM. These are compact C buffers at 38
    # bytes per document, roughly 370 MB for the whole corpus.
    from array import array
    h3hi, h3lo, h4hi, h4lo = (array("Q") for _ in range(4))
    fid, rnk = array("B"), array("B")
    rid = array("I")
    cols = ["text"]
    for i, f in enumerate(files):
        n = 0
        r_ = RANK.get(stem(f), DEFAULT_RANK)
        for b in pq.ParquetFile(f).iter_batches(batch_size=2000, columns=cols):
            for r in b.to_pylist():
                a, c = digest2(norm3(r["text"]))
                d, e = digest2(norm4(r["text"]))
                h3hi.append(a); h3lo.append(c); h4hi.append(d); h4lo.append(e)
                fid.append(i); rid.append(n); rnk.append(r_)
                n += 1
        print(f"  hashed {stem(f)[:38]:40s}{n:>10,}", flush=True)
    # np.frombuffer is a view over the array's own memory: no copy, so peak
    # usage does not double at the moment the table is built.
    t = pa.table({
        "h3hi": np.frombuffer(h3hi, dtype=np.uint64),
        "h3lo": np.frombuffer(h3lo, dtype=np.uint64),
        "h4hi": np.frombuffer(h4hi, dtype=np.uint64),
        "h4lo": np.frombuffer(h4lo, dtype=np.uint64),
        "file_id": np.frombuffer(fid, dtype=np.uint8),
        "row_id": np.frombuffer(rid, dtype=np.uint32),
        "rank": np.frombuffer(rnk, dtype=np.uint8),
    })
    pq.write_table(t, KEYS, compression="zstd")
    return t


def cluster(t, level):
    """Group rows by hash. Returns (members, n_clusters_level3, n_clusters_level4).

    `members` maps a cluster id to the row indices of a multi-member cluster.
    Singletons are not stored: they are the large majority and they need no
    decision.
    """
    def runs(hi, lo):
        order = np.lexsort((lo, hi))
        shi, slo = hi[order], lo[order]
        brk = np.empty(len(order), dtype=bool)
        brk[0] = True
        brk[1:] = (shi[1:] != shi[:-1]) | (slo[1:] != slo[:-1])
        return order, np.flatnonzero(brk)

    hi3 = t.column("h3hi").to_numpy(); lo3 = t.column("h3lo").to_numpy()
    hi4 = t.column("h4hi").to_numpy(); lo4 = t.column("h4lo").to_numpy()
    o3, s3 = runs(hi3, lo3)
    o4, s4 = runs(hi4, lo4)
    n3, n4 = len(s3), len(s4)

    order, starts = (o3, s3) if level == 3 else (o4, s4)
    ends = np.append(starts[1:], len(order))
    members = {}
    for cid, (a, b) in enumerate(zip(starts, ends)):
        if b - a > 1:
            members[cid] = order[a:b]
    return members, n3, n4


# ------------------------------------------------------------------ pass 2

def pass2_metadata(files, t, members):
    """Fetch metadata for clustered rows only."""
    want = defaultdict(set)
    fid = t.column("file_id").to_numpy(); rid = t.column("row_id").to_numpy()
    for idx in members.values():
        for i in idx:
            want[int(fid[i])].add(int(rid[i]))
    cols = ["id", "source", "subset", "court", "url", "outcome", "year",
            "license", "slice", "jurisdiction", "doc_type", "law_era"]
    meta = {}
    for i, f in enumerate(files):
        need = want.get(i)
        if not need:
            continue
        n = 0
        for b in pq.ParquetFile(f).iter_batches(batch_size=2000, columns=cols):
            for r in b.to_pylist():
                if n in need:
                    meta[(i, n)] = r
                n += 1
        print(f"  metadata {stem(f)[:36]:38s}{len(need):>10,} rows", flush=True)
    return meta


def merge(rows):
    """Merge one cluster. `rows` is ordered by rank, best first."""
    out = dict(rows[0])
    conflicts = []
    for fld in MERGE_FIRST:
        if out.get(fld) in (None, ""):
            for r in rows[1:]:
                if r.get(fld) not in (None, ""):
                    out[fld] = r[fld]
                    break
    for fld in CONFLICT_WATCH:
        vals = {r.get(fld) for r in rows if r.get(fld) not in (None, "")}
        if len(vals) > 1:
            conflicts.append((fld, sorted(map(str, vals))))
    # licence: most restrictive wins, opposite of every other field
    lic = max((r.get("license") for r in rows if r.get("license")),
              key=lambda x: LICENSE_RESTRICTION.get(x, 99), default=out.get("license"))
    if lic != out.get("license"):
        conflicts.append(("license", [str(out.get("license")), str(lic)]))
    out["license"] = lic
    return out, conflicts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", type=int, choices=(3, 4), default=3)
    ap.add_argument("--dry-run", action="store_true",
                    help="report only; do not write data/dedup/")
    ap.add_argument("--reuse-keys", action="store_true",
                    help="reuse an existing dedup_keys.parquet")
    ap.add_argument("--src", default=SRC,
                    help="input directory; defaults to data/filtered2")
    ap.add_argument("--out", default=OUT, help="output directory")
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(a.src, "*.parquet")))
    if not files:
        print(f"no input in {SRC} — has stage 5.5b finished?")
        return 1
    unranked = [stem(f) for f in files if stem(f) not in RANK]
    if unranked:
        print(f"WARNING: unranked sources default to {DEFAULT_RANK}: {unranked}")

    print(f"[1/4] hashing {len(files)} files")
    if a.reuse_keys and os.path.exists(KEYS):
        t = pq.read_table(KEYS)
        print(f"  reused {KEYS}  {t.num_rows:,} rows")
    else:
        t = pass1_hashes(files)
    total = t.num_rows

    print(f"\n[2/4] clustering at level {a.level}")
    members, n3, n4 = cluster(t, a.level)
    dup_rows = sum(len(v) - 1 for v in members.values())
    print(f"  documents            {total:>12,}")
    print(f"  distinct at level 3  {n3:>12,}   removable {total-n3:>11,} "
          f"({100*(total-n3)/total:5.2f}%)")
    print(f"  distinct at level 4  {n4:>12,}   removable {total-n4:>11,} "
          f"({100*(total-n4)/total:5.2f}%)")
    print(f"  level 4 merges {n3-n4:,} clusters beyond level 3 "
          f"({100*(n3-n4)/max(1,total):.3f}% of documents)")

    print(f"\n[3/4] merging metadata across {len(members):,} clusters")
    meta = pass2_metadata(files, t, members)
    fid = t.column("file_id").to_numpy(); rid = t.column("row_id").to_numpy()
    rnk = t.column("rank").to_numpy()

    drop = defaultdict(set)
    override = {}
    crecs, confrecs = [], []
    xsrc = Counter()
    stat_vs_judg = 0
    merged_fields = Counter()

    for cid, idx in members.items():
        idx = sorted(idx, key=lambda i: (int(rnk[i]), int(fid[i]), int(rid[i])))
        rows = [meta[(int(fid[i]), int(rid[i]))] for i in idx]
        keep, conflicts = merge(rows)
        for fld in MERGE_FIRST:
            if rows[0].get(fld) in (None, "") and keep.get(fld) not in (None, ""):
                merged_fields[fld] += 1
        k = idx[0]
        override[(int(fid[k]), int(rid[k]))] = keep
        for i in idx[1:]:
            drop[int(fid[i])].add(int(rid[i]))
        srcs = sorted({stem(files[int(fid[i])]) for i in idx})
        if len(srcs) > 1:
            xsrc[" + ".join(srcs)] += 1
            ranks = {int(rnk[i]) for i in idx}
            if ranks & STATUTE_RANKS and ranks - STATUTE_RANKS:
                stat_vs_judg += 1
        crecs.append({"cluster": cid, "n_copies": len(idx),
                      "kept_id": keep["id"], "sources": ",".join(srcs),
                      "dropped_ids": ",".join(rows[j]["id"] for j in range(1, len(rows)))})
        for fld, vals in conflicts:
            confrecs.append({"cluster": cid, "field": fld,
                             "values": " | ".join(vals), "sources": ",".join(srcs)})

    print(f"  clusters spanning >1 source : {sum(xsrc.values()):,}")
    print(f"  statute-vs-judgment clusters: {stat_vs_judg:,}")
    for k, v in xsrc.most_common(10):
        print(f"     {k[:70]:72s}{v:>8,}")
    print(f"  fields recovered by merging : "
          f"{ {k: v for k, v in merged_fields.most_common()} }")
    print(f"  field conflicts logged      : {len(confrecs):,}")

    if crecs:
        pq.write_table(pa.Table.from_pylist(crecs), CLUSTERS, compression="zstd")
    if confrecs:
        pq.write_table(pa.Table.from_pylist(confrecs), CONFLICTS, compression="zstd")

    report = {"level": a.level, "documents": total, "distinct_level3": n3,
              "distinct_level4": n4, "removable": dup_rows,
              "clusters": len(members), "cross_source_clusters": sum(xsrc.values()),
              "statute_vs_judgment_clusters": stat_vs_judg,
              "cross_source_pairs": dict(xsrc.most_common(50)),
              "merged_fields": dict(merged_fields), "conflicts": len(confrecs),
              "per_source": {}}

    if a.dry_run:
        json.dump(report, open(REPORT, "w", encoding="utf-8"), indent=1)
        print(f"\n  dry run — nothing written to {a.out}")
        print(f"  report -> {REPORT}")
        return 0

    print(f"\n[4/4] writing survivors -> {a.out}")
    os.makedirs(a.out, exist_ok=True)
    tot_in = tot_out = 0
    for i, f in enumerate(files):
        base = os.path.basename(f)
        pf = pq.ParquetFile(f)
        schema = pf.schema_arrow
        d = drop.get(i, set())
        w = None
        n = kept = 0
        for b in pf.iter_batches(batch_size=1000):
            rows = []
            for r in b.to_pylist():
                if n in d:
                    n += 1
                    continue
                ov = override.get((i, n))
                if ov:
                    for k2, v2 in ov.items():
                        if k2 in r:
                            r[k2] = v2
                rows.append(r)
                kept += 1
                n += 1
            if rows:
                w = w or pq.ParquetWriter(os.path.join(a.out, base), schema,
                                          compression="zstd")
                w.write_table(pa.Table.from_pylist(rows, schema=schema))
        if w:
            w.close()
        tot_in += n; tot_out += kept
        report["per_source"][base] = {"in": n, "kept": kept, "dropped": n - kept}
        print(f"  {base[:38]:40s}{n:>10,} ->{kept:>10,}  "
              f"({100*(n-kept)/max(1,n):5.2f}% removed)", flush=True)

    print(f"\n  TOTAL {tot_in:,} -> {tot_out:,}  "
          f"({100*(tot_in-tot_out)/max(1,tot_in):.2f}% removed)")
    report["total_in"] = tot_in
    report["total_kept"] = tot_out
    json.dump(report, open(REPORT, "w", encoding="utf-8"), indent=1)
    print(f"  report   -> {REPORT}")
    print(f"  clusters -> {CLUSTERS}")
    print(f"  conflicts-> {CONFLICTS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

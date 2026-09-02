#!/usr/bin/env python3
"""
filter_corpus_v2.py — stage 5.5b, quality filtering, corrected.

Reads data/clean/*.parquet, writes data/filtered2/*.parquet, and writes every
rejected document to data/rejected/*.parquet with the reason it was cut, so the
decision stays auditable and reversible. Originals are never modified.

Supersedes filter_corpus.py. Five corrections, all measured on the corpus
itself before being applied — see AUDIT below for the evidence.

  1. alpha is computed over NON-WHITESPACE characters
     The v1 filter divided isalpha() by len(text), which counts indentation.
     XML-derived sources are heavily indented, so they failed on formatting
     rather than on content. Among v1 alpha-drops: CourtListener documents are
     43.9% whitespace and 99% of them pass once whitespace is excluded; CFR
     42.2% and 87%; open_australian 97%. Those drops were the LONGEST documents
     in the corpus (pile-of-law alpha-drops averaged 34,240 words), so a 346-
     document cut cost CFR 26M tokens. Recovers ~176M tokens.

  2. new `garbage` check: out-of-vocabulary rate
     The High Court set contains scanner failures that alpha cannot see,
     because mangled text is still mostly letters:
         "IN THE HIGH COURT or X.RKATAKi AT 3hNGAWRE"   oov 0.18
         "Oatec tht tIe 3 t day of June, I98 ofi94"     oov 0.32
     against real short orders at oov 0.00-0.03. The distribution is bimodal:
     HC short documents run p50 0.013, p90 0.072, then jump to p99 1.000, and
     every document sampled in the 0.15-0.30 band was a scanner failure.
     Threshold 0.15. This also catches ~2.6% of LONG HC documents that v1 kept
     because they cleared both the word floor and alpha.

  3. min_words: statutes 60 -> 15, high court 150 -> 60
     v1 dropped 4,944 India Code sections (9.7%) that were complete provisions
     — the Income-tax Act advance-tax threshold, UAPA s.16A, the J&K
     Reorganisation Act amendment. Nothing under 16 words existed to justify
     the floor. The v1 docstring defended the 150-word floor for High Court by
     asserting its short documents are headers; reading them, five of six were
     complete judicial orders (dismissal for want of prosecution, directions to
     regularise a daily-wage employee under State of U.P. v. Putti Lal). Short
     procedural orders are most of what a High Court actually issues. The
     floor drops to 60 and `garbage` now does the work of separating them from
     the scanner failures, which is what the word count was standing in for.

  4. unique-line ratio counts only lines of >= 8 words
     v1 dropped whole statutory instruments because their table of contents
     repeats every heading verbatim: the WA Prostitution (Restraining Orders)
     Regulations 2000 (ratio 0.42) and a 60,555-word NSW planning instrument
     (0.23). Short lines no longer count toward the ratio.

  5. the reference vocabulary is built PER SOURCE
     Built from Indian sources alone it transfers well to Australian (0.1%
     flagged) and US (0.5%) law but over-flags EURLEX (5.0%) and FineWeb
     (3.1%), which carry multilingual names and technical vocabulary. Each
     source now supplies its own vocabulary from its own clean documents with
     a frequency floor of 5 — OCR errors are near-unique and never reach 5,
     while a source's legitimate specialist terms do.

Unchanged from v1: language must be English (fastText, p >= 0.50), mean word
length 3-10, max 120k words. Both v1 deviations from the written plan stand,
for the reasons recorded above.

    python filter_corpus_v2.py                 # full run
    python filter_corpus_v2.py --limit 20000   # quick pass over each file
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from collections import Counter

import pyarrow as pa
import pyarrow.parquet as pq

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

CLEAN = r"D:\SLM++\data\clean"
OUT = r"D:\SLM++\data\filtered2"
REJ = r"D:\SLM++\data\rejected"
REPORT = r"D:\SLM++\data\filter_report_v2.json"

# min_words, most specific match first: source name, then slice, then default.
#
# ipc_bns_map and bns_scenarios carry statutory text but sit in the `posttrain`
# slice, so the statutes exemption did not reach them and they took the 150-word
# default. That deleted 126 of 557 IPC-to-BNS mapping rows — including IPC 302
# (murder, 124 words), 323, 406 and 34. Criminal provisions are terse by design:
# "Whoever commits murder shall be punished with death, or imprisonment for
# life, and shall also be liable to fine" is the entire section. This file
# supplies 343 of 358 BNS sections and the whole IPC-to-BNS mapping, so losing
# its shortest entries loses precisely the most-cited law in the corpus.
MIN_WORDS_SRC = {"indiacode": 15, "highcourt": 60,
                 "ipc_bns_map": 15, "bns_scenarios": 15}
MIN_WORDS_SLICE = {"statutes": 15}
DEFAULT_MIN = 150

MAX_WORDS = 120_000
MIN_ALPHA = 0.60            # now over non-whitespace characters
MIN_UNIQ_LINES = 0.5        # now over lines of >= 8 words
LONG_LINE_WORDS = 8
WORDLEN = (3.0, 10.0)
MIN_LANG_P = 0.50
MAX_OOV = 0.15
VOCAB_MIN_COUNT = 5         # a word must recur this often to count as real
VOCAB_SAMPLE_DOCS = 20_000  # documents read per source to build its vocabulary
VOCAB_CLEAN_ALPHA = 0.65    # only clean documents contribute to the vocabulary
OOV_MIN_WORDS = 10          # below this there is too little signal to judge

TOK = re.compile(r"\S+")
WORDY = re.compile(r"^[A-Za-z]{3,}$")
STRIP = ".,;:()[]'\"\u2019\u2018\u201c\u201d-"

_lid = None


def lid():
    global _lid
    if _lid is None:
        import fasttext
        _lid = fasttext.load_model(r"D:\SLM++\lid.176.bin")
    return _lid


def alpha_ratio(text: str) -> float:
    """Alphabetic share of non-whitespace characters.

    The whitespace exclusion is correction 1 and is the single largest
    difference from v1.
    """
    n = a = 0
    for c in text:
        if c.isspace():
            continue
        n += 1
        if c.isalpha():
            a += 1
    return a / max(n, 1)


def words_of(text: str) -> list[str]:
    return [w.strip(STRIP) for w in TOK.findall(text)]


def oov_ratio(text: str, vocab: set[str]) -> float:
    """Share of ordinary words absent from the source's own vocabulary.

    Returns 0.0 when there is too little text to judge, so that the caller
    falls through to the other checks rather than condemning on no evidence.
    """
    a = [w for w in words_of(text) if WORDY.match(w)]
    if len(a) < OOV_MIN_WORDS:
        return 0.0
    return sum(w.lower() not in vocab for w in a) / len(a)


def build_vocab(path: str) -> set[str]:
    """Vocabulary for one source, from its own clean documents.

    Only documents already above VOCAB_CLEAN_ALPHA contribute, so scanner
    failures cannot teach their own errors to the filter. The frequency floor
    then removes what little noise survives: a garbled token is essentially
    always unique, while a real term recurs.
    """
    c = Counter()
    n = 0
    for b in pq.ParquetFile(path).iter_batches(batch_size=500, columns=["text"]):
        for r in b.to_pylist():
            n += 1
            t = r["text"]
            if alpha_ratio(t) >= VOCAB_CLEAN_ALPHA:
                c.update(re.findall(r"[a-z]{3,}", t.lower()))
        if n >= VOCAB_SAMPLE_DOCS:
            break
    return {w for w, k in c.items() if k >= VOCAB_MIN_COUNT}


def min_words_for(source: str, slice_: str) -> int:
    if source in MIN_WORDS_SRC:
        return MIN_WORDS_SRC[source]
    return MIN_WORDS_SLICE.get(slice_, DEFAULT_MIN)


def verdict(text: str, slice_: str, source: str, vocab: set[str]):
    """Return None if the document passes, else the reason it was dropped.

    Ordered cheapest first; the fastText call is last because it dominates the
    cost and only runs on documents that have survived everything else.
    """
    w = text.split()
    n = len(w)
    if n < min_words_for(source, slice_):
        return "short"
    if n > MAX_WORDS:
        return "long"
    if alpha_ratio(text) < MIN_ALPHA:
        return "alpha"
    if oov_ratio(text, vocab) >= MAX_OOV:
        return "garbage"
    lines = [l for l in text.splitlines()
             if len(l.split()) >= LONG_LINE_WORDS]
    if lines and len(set(lines)) / len(lines) < MIN_UNIQ_LINES:
        return "duplines"
    mwl = sum(map(len, w)) / n
    if not (WORDLEN[0] <= mwl <= WORDLEN[1]):
        return "wordlen"
    lab, pr = lid().predict(" ".join(text.split())[:2000])
    if lab[0] != "__label__en" or pr[0] < MIN_LANG_P:
        return "lang"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None,
                    help="documents per file, for a quick pass")
    ap.add_argument("--only", default=None,
                    help="substring: process only matching files")
    ap.add_argument("--skip-existing", action="store_true",
                    help="skip sources whose output parquet already opens "
                         "cleanly; a truncated footer means the writer was "
                         "killed mid-file, so that file is reprocessed")
    a = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    os.makedirs(REJ, exist_ok=True)
    report = {}
    tot_in = tot_out = tot_ci = tot_co = 0

    files = sorted(glob.glob(os.path.join(CLEAN, "*.parquet")))
    if a.only:
        files = [f for f in files if a.only in os.path.basename(f)]
    if a.skip_existing:
        # An intact parquet footer proves the writer closed the file, so the
        # source is complete. A truncated file fails to open and is redone.
        keep = []
        for f in files:
            out_f = os.path.join(OUT, os.path.basename(f))
            try:
                pq.ParquetFile(out_f)
                print(f"  skip (already complete)  {os.path.basename(f)}")
            except Exception:
                keep.append(f)
        files = keep
        if os.path.exists(REPORT):
            try:
                report.update(json.load(open(REPORT, encoding="utf-8")))
                print(f"  merged {len(report)} entries from the previous report")
            except Exception:
                pass

    print(f"{'source':34s}{'in':>10}{'kept':>10}{'keep%':>8}"
          f"{'chars in':>11}{'chars out':>11}  top reason")
    print("-" * 100)

    for f in files:
        base = os.path.basename(f)
        source = base.split("__")[0]
        vocab = build_vocab(f)

        pf = pq.ParquetFile(f)
        schema = pf.schema_arrow
        rej_schema = schema.append(pa.field("drop_reason", pa.string()))
        w = wr = None
        seen = kept = ci = co = 0
        why = Counter()

        for b in pf.iter_batches(batch_size=1000):
            rows, bad_rows = [], []
            for r in b.to_pylist():
                seen += 1
                ci += len(r["text"])
                bad = verdict(r["text"], r["slice"], source, vocab)
                if bad:
                    why[bad] += 1
                    r["drop_reason"] = bad
                    bad_rows.append(r)
                    continue
                rows.append(r)
                kept += 1
                co += len(r["text"])
            if rows:
                w = w or pq.ParquetWriter(os.path.join(OUT, base), schema,
                                          compression="zstd")
                w.write_table(pa.Table.from_pylist(rows, schema=schema))
            if bad_rows:
                wr = wr or pq.ParquetWriter(os.path.join(REJ, base), rej_schema,
                                            compression="zstd")
                wr.write_table(pa.Table.from_pylist(bad_rows, schema=rej_schema))
            if a.limit and seen >= a.limit:
                break

        if w:
            w.close()
        if wr:
            wr.close()

        tot_in += seen; tot_out += kept; tot_ci += ci; tot_co += co
        top = (f"{why.most_common(1)[0][0]} {why.most_common(1)[0][1]:,}"
               if why else "-")
        report[base] = dict(docs_in=seen, docs_kept=kept, chars_in=ci,
                            chars_out=co, vocab=len(vocab), reasons=dict(why))
        print(f"  {base[:32]:32s}{seen:>10,}{kept:>10,}"
              f"{100*kept/max(1,seen):>7.1f}%{ci/1e9:>10.2f}G{co/1e9:>10.2f}G"
              f"  {top}", flush=True)
        json.dump(report, open(REPORT, "w", encoding="utf-8"), indent=1)

    print("-" * 100)
    print(f"  {'TOTAL':32s}{tot_in:>10,}{tot_out:>10,}"
          f"{100*tot_out/max(1,tot_in):>7.1f}%{tot_ci/1e9:>10.2f}G{tot_co/1e9:>10.2f}G")
    print(f"\n  tokens: {tot_ci/4.4/1e9:.2f}B -> {tot_co/4.4/1e9:.2f}B "
          f"({100*(1-tot_co/max(1,tot_ci)):.1f}% removed)")

    agg = Counter()
    for v in report.values():
        agg.update(v["reasons"])
    print("\n  drops by reason:")
    for k, v in agg.most_common():
        print(f"    {k:12s}{v:>10,}  ({100*v/max(1,tot_in):5.2f}% of all docs)")

    print(f"\n  report   -> {REPORT}")
    print(f"  kept     -> {OUT}")
    print(f"  rejected -> {REJ}  (every drop, with drop_reason)")


if __name__ == "__main__":
    main()

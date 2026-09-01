#!/usr/bin/env python3
"""
filter_corpus.py — stage 5.5, quality filtering.

Reads data/clean/*.parquet, writes data/filtered/*.parquet, and prints a
per-source before/after manifest. Originals are left untouched.

Thresholds follow the Data & Execution Plan with two measured deviations,
both recorded here so they are not silently reverted:

  min_words for `statutes` lowered 150 -> 60
      Indian Acts are written as self-contained sections. At 150 words the
      filter removed 286/800 sampled sections; 274 of them (96%) had alpha
      0.76 and were complete statutory provisions, e.g. a 149-word section of
      the Insurance Act 1938. That is the highest-value text in the corpus.
      High Court keeps 150: its short documents ARE headers ("IN THE HIGH
      COURT ... ORIGINAL SIDE." repeated), which alpha does not catch because
      headers are still mostly letters (0.61-0.63).

  language threshold 0.7 -> 0.5
      No document in any slice was ever classified as a language other than
      English. At 0.7 the High Court slice lost 11% (~500M tokens) purely to
      low confidence on short text, not to foreign language.

Unchanged: alpha >= 0.60 (legal text medians 0.75-0.79, so this only clips the
true tail), unique-line ratio >= 0.5, mean word length 3-10, max 120k words.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import Counter

import pyarrow as pa
import pyarrow.parquet as pq

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

CLEAN = r"D:\SLM++\data\clean"
OUT = r"D:\SLM++\data\filtered"
REPORT = r"D:\SLM++\data\filter_report.json"

MIN_WORDS = {"statutes": 60}          # everything else 150
DEFAULT_MIN = 150
MAX_WORDS = 120_000
MIN_ALPHA = 0.60
MIN_UNIQ_LINES = 0.5
WORDLEN = (3.0, 10.0)
MIN_LANG_P = 0.50

_lid = None


def lid():
    global _lid
    if _lid is None:
        import fasttext
        _lid = fasttext.load_model(r"D:\SLM++\lid.176.bin")
    return _lid


def verdict(text, slice_):
    """Return None if the document passes, else the reason it was dropped."""
    w = text.split()
    n = len(w)
    if n < MIN_WORDS.get(slice_, DEFAULT_MIN):
        return "short"
    if n > MAX_WORDS:
        return "long"
    if sum(c.isalpha() for c in text) / max(len(text), 1) < MIN_ALPHA:
        return "alpha"
    lines = [l for l in text.splitlines() if l.strip()]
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
    a = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    report = {}
    tot_in = tot_out = tot_ci = tot_co = 0

    print(f"{'source':34s}{'in':>10}{'kept':>10}{'keep%':>8}"
          f"{'chars in':>11}{'chars out':>11}  top reason")
    print("-" * 98)

    for f in sorted(glob.glob(os.path.join(CLEAN, "*.parquet"))):
        base = os.path.basename(f)
        pf = pq.ParquetFile(f)
        schema = pf.schema_arrow
        w = None
        seen = kept = ci = co = 0
        why = Counter()
        for b in pf.iter_batches(batch_size=1000):
            rows = []
            for r in b.to_pylist():
                seen += 1
                ci += len(r["text"])
                bad = verdict(r["text"], r["slice"])
                if bad:
                    why[bad] += 1
                    continue
                rows.append(r)
                kept += 1
                co += len(r["text"])
            if rows:
                t = pa.Table.from_pylist(rows, schema=schema)
                w = w or pq.ParquetWriter(os.path.join(OUT, base), schema,
                                          compression="zstd")
                w.write_table(t)
            if a.limit and seen >= a.limit:
                break
        if w:
            w.close()
        tot_in += seen; tot_out += kept; tot_ci += ci; tot_co += co
        top = f"{why.most_common(1)[0][0]} {why.most_common(1)[0][1]:,}" if why else "-"
        report[base] = dict(docs_in=seen, docs_kept=kept, chars_in=ci,
                            chars_out=co, reasons=dict(why))
        print(f"  {base[:32]:32s}{seen:>10,}{kept:>10,}{100*kept/max(1,seen):>7.1f}%"
              f"{ci/1e9:>10.2f}G{co/1e9:>10.2f}G  {top}")

    print("-" * 98)
    print(f"  {'TOTAL':32s}{tot_in:>10,}{tot_out:>10,}{100*tot_out/max(1,tot_in):>7.1f}%"
          f"{tot_ci/1e9:>10.2f}G{tot_co/1e9:>10.2f}G")
    print(f"\n  tokens: {tot_ci/4.4/1e9:.2f}B -> {tot_co/4.4/1e9:.2f}B "
          f"({100*(1-tot_co/max(1,tot_ci)):.1f}% removed)")

    agg = Counter()
    for v in report.values():
        agg.update(v["reasons"])
    print("\n  drops by reason:")
    for k, v in agg.most_common():
        print(f"    {k:12s}{v:>10,}  ({100*v/max(1,tot_in):5.2f}% of all docs)")

    json.dump(report, open(REPORT, "w", encoding="utf-8"), indent=1)
    print(f"\n  report -> {REPORT}")


if __name__ == "__main__":
    main()

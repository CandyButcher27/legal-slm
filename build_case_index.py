#!/usr/bin/env python3
"""
build_case_index.py — an index of case names, so a cited precedent is checkable.

    python build_case_index.py --out data/r1/eval_gen/case_index.json

The section citation index answers "does IPC 420 exist". This answers "does
*Kesavananda Bharati v. State of Kerala* exist" -- the same device aimed at the
failure mode that has actually got lawyers sanctioned: briefs citing judgments
that were never decided.

TWO THINGS WOULD MAKE THIS INDEX LIE, and both are measured here rather than
assumed away.

OCR VARIANTS. The corpus carries "Krishna Janardhan Bhatt v. Pattatraya
G.Hegde" and "Krishna Jnardhan Bhat v. Dattatraya Hegde" -- one case, two
manglings. Exact matching scores a CORRECT citation as fabricated, which is the
same direction of error that produced a false 36.4% hallucination rate from a
stale section index. So the index stores a normalised key and the matcher is
fuzzy, with the threshold chosen from measured behaviour rather than picked.

IT IS CORPUS-DERIVED, so it favours our model. Ours cites what it trained on;
an external model citing a real judgment absent from our corpus is scored as
inventing. That cannot be fixed here -- only stated, and mitigated by verifying
a sample of "invented" citations against public sources before reporting.

The index is built from JUDGMENT sources only. India Code and the bare Acts
carry no case names, and including them would only add noise.
"""
from __future__ import annotations

import argparse
import collections
import glob
import io
import json
import os
import re
import sys
import unicodedata

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# "X v. Y", "X vs Y", "X versus Y". Party names are allowed letters, dots,
# ampersands, apostrophes and hyphens -- not digits, which are almost always a
# citation running into the name.
CASE = re.compile(
    r"\b([A-Z][A-Za-z.&'\- ]{3,45}?)\s+v(?:s?\.|s|ersus)\s+"
    r"([A-Z][A-Za-z.&'\- ]{3,45}?)(?=[,;.\n(]|\s+\(|\s*$)")
REPORTER = re.compile(
    r"\b(AIR\s+\d{4}\s+[A-Z]{2,4}\s+\d+"
    r"|\(\d{4}\)\s+\d+\s+SCC\s+\d+"
    r"|\d{4}\s+\(\d+\)\s+SCC\s+\d+"
    r"|\(\d{4}\)\s+\d+\s+SCR\s+\d+)")

# Words that carry no identifying force, so two names differing only in these
# are the same case. "Anr" and "Ors" especially: a case is cited with and
# without them constantly.
NOISE = {"the", "of", "and", "anr", "ors", "another", "others", "etc",
         "state", "union", "india", "ltd", "limited", "pvt", "private",
         "co", "company", "smt", "shri", "sri", "mr", "mrs", "m", "s"}
LEADIN = re.compile(
    r"^(in|the case of|the matter of|see|cf|per|held in|decision in|judgment in|"
    r"reported in|as in|following|relying on|citing|vide)\s+", re.I)


def norm_name(t):
    """Fold a party name to a comparable key.

    Drops accents, case, punctuation and the noise words above, then sorts the
    remaining tokens. Sorting matters: the corpus cites the same case with the
    parties in either order after an appeal."""
    t = unicodedata.normalize("NFKD", t)
    t = "".join(c for c in t if not unicodedata.combining(c))
    t = LEADIN.sub("", t.strip())
    t = re.sub(r"[^A-Za-z ]", " ", t).lower()
    toks = [w for w in t.split() if w not in NOISE and len(w) > 1]
    return " ".join(sorted(toks))


def key_of(a, b):
    ka, kb = norm_name(a), norm_name(b)
    if not ka or not kb:
        return None
    # party order is not stable across citations of the same case
    return " | ".join(sorted([ka, kb]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/r1/augmented")
    ap.add_argument("--per-file", type=int, default=6000,
                    help="rows sampled per parquet. The machine has 15.8 GB, "
                         "so this samples rather than scanning 8.7M documents.")
    ap.add_argument("--min-count", type=int, default=1)
    ap.add_argument("--out", default=os.path.join("data", "r1", "eval_gen",
                                                  "case_index.json"))
    a = ap.parse_args()

    import pyarrow.parquet as pq
    files = [p for p in sorted(glob.glob(os.path.join(a.src, "*.parquet")))
             if any(k in os.path.basename(p)
                    for k in ("highcourt", "nyaya", "iltur", "injudge",
                              "ildc", "tathya", "vidhik"))]
    if not files:
        sys.exit(f"no judgment parquets under {a.src}")

    names = collections.Counter()      # normalised key -> times seen
    surface = {}                       # key -> a readable surface form
    reporters = collections.Counter()
    docs = 0
    for p in files:
        f = pq.ParquetFile(p)
        got = 0
        for b in f.iter_batches(batch_size=1000, columns=["text"]):
            for t in b.column("text").to_pylist():
                docs += 1
                got += 1
                for m in CASE.finditer(t):
                    k = key_of(m.group(1), m.group(2))
                    if k and 6 < len(k) < 140:
                        names[k] += 1
                        s = f"{m.group(1).strip()} v. {m.group(2).strip()}"
                        if k not in surface or len(s) < len(surface[k]):
                            surface[k] = s
                for m in REPORTER.finditer(t):
                    reporters[" ".join(m.group(1).split())] += 1
            if got >= a.per_file:
                break
        print(f"  {os.path.basename(p):38s} {got:>6} rows  "
              f"{len(names):>7,} names so far", flush=True)

    keep = {k: v for k, v in names.items() if v >= a.min_count}
    idx = {
        "what": "case names and reporter citations found in the corpus",
        "built_from": [os.path.basename(p) for p in files],
        "documents_sampled": docs,
        "n_cases": len(keep),
        "n_reporters": len(reporters),
        "normalisation": ("accents and punctuation dropped, lowercased, noise "
                          "words removed (anr, ors, state, ltd ...), remaining "
                          "tokens sorted -- so party order and honorifics do "
                          "not split one case into two entries"),
        "CAVEAT": ("corpus-derived, so it favours our model: ours cites what it "
                   "trained on, and an external model citing a real judgment "
                   "absent here is scored as inventing. Verify a sample of "
                   "'invented' citations against public sources before "
                   "reporting any rate."),
        "cases": {k: {"n": v, "surface": surface[k]} for k, v in keep.items()},
        "reporters": dict(reporters.most_common(20000)),
    }
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(idx, io.open(a.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"\n  {docs:,} documents -> {len(keep):,} distinct cases, "
          f"{len(reporters):,} reporter citations")
    print(f"  wrote {a.out} ({os.path.getsize(a.out)/1e6:.1f} MB)")
    top = sorted(keep.items(), key=lambda x: -x[1])[:8]
    print("\n  most-cited:")
    for k, v in top:
        print(f"    {v:>5}x  {surface[k][:66]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

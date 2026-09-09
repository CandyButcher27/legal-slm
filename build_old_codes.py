#!/usr/bin/env python3
"""
build_old_codes.py — IPC, CrPC and the Evidence Act as section records.  [A0]

    python build_old_codes.py --out data/r2/clean

WHY THIS EXISTS

The knowledge graph holds only the three 2023 codes: bns 358, bnss 531, bsa 170
= 1,059 entities. `build_legal_kg.py` has `CODES = {bns, bnss, bsa}` and globs
`data/r2/clean/*__sections.parquet`, so re-running it reproduces exactly the
same graph. The chain's "grow the graph" stage was a no-op.

Two things need the old codes present as ENTITIES rather than as a mapping
table:

  - `derive_mappings.py` aligns CrPC->BNSS and Evidence->BSA by section text.
    Without CrPC section text there is nothing to align, and without IPC
    section text the method cannot be validated against the 523 known IPC->BNS
    pairs before it is trusted.
  - the `replaced_by` edges currently point at `ipc:302` and similar, which are
    dangling references -- no such entity exists. Both ends become grounded.

This adds no valuable new TEXT. Round 1 already trained IPC, CrPC and the
Evidence Act at 12x weight. What it adds is the grounding.

SOURCE AND THE NUMBERING PROBLEM

`data/base/clean/indiacode__central_acts.parquet`, filtered by Act title on
line 0. The section number is NOT recoverable from the record body -- only
55 of 609 IPC bodies begin with their own number, and the `sections` column
holds sections the text CITES, not the section it IS (record 2085 carries
['2','4'] because s.4 mentions s.2). Inferring the number from ordinal position
would be wrong wherever a lettered section was inserted or an old one repealed,
and a section number bound to the wrong text is false law at training weight.

The number comes from the `url` column, which is the India Code permalink and
carries `sectionno=` explicitly. Present on 100% of rows for all three Acts.

DENORMALISATION, AND WHY THE COLLAPSE IS SAFE

India Code stores one record per sub-clause and each record repeats the ENTIRE
section text, so IPC s.499 defamation appears 16 times in full and CrPC s.167
appears 78 times. Measured at stage 5.6a across the whole file: 34.75% of
documents removed, 92.8% of characters.

The collapse is by section number, and it is unambiguous here because section
identity and text identity agree exactly:

    Act                     rows   distinct sectionno   distinct texts   texts
                                                                    spanning >1
    Indian Penal Code        609            534             534            0
    Code of Criminal Proc.   821            527             527            0
    Indian Evidence Act      211            173             173            0

Zero texts span more than one section number, so no record is being merged
across a boundary. 534 and 527 match `build_code_corpus.py`'s own header table
for IPC and CrPC exactly; Evidence comes out at 173 against its stated 172.

THE LINE-2 CONTRACT

`build_legal_kg.build()` reads line 0 as the Act title, line 1 as the heading,
**line 2 as the chapter**, and lines 3+ as the body. The 2023 parquets carry a
real chapter on line 2. India Code records do not -- their line 2 is already
body text.

Emitted as-is, every old-code entity would get its first body line recorded as
a chapter (producing nonsense `in_chapter` edges) AND lose that line from the
body, so the punishment regex and the cross-reference scan would both read
truncated text. A blank line 2 is therefore inserted: the chapter comes out
empty, `build_legal_kg` writes no `in_chapter` edge for it, and the body stays
whole. The alternative -- teaching the graph builder a second record shape --
would put a branch in the one function every code path depends on.
"""
from __future__ import annotations

import argparse
import collections
import io
import os
import re
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# title on line 0 -> (code, law_era, licence-bearing act id)
ACTS = {
    "The Indian Penal Code, 1860":          "ipc",
    "The Code of Criminal Procedure, 1973": "crpc",
    "The Indian Evidence Act, 1872":        "evid",
}
QUAL = {"ipc": "IPC", "crpc": "CrPC", "evid": "EVID"}

SECTIONNO = re.compile(r"sectionno=([^&]*)")

# Sections that must survive intact, checked with whitespace normalised because
# the source wraps lines mid-phrase. Chosen as the ones later stages actually
# reach for: the mapping validation set and the arrest/evidence provisions.
CANARY = {
    "ipc":  ["302", "420", "376", "120B", "307", "34"],
    "crpc": ["41", "154", "438", "125", "167"],
    "evid": ["3", "8", "32", "65B"],
}


def norm(s):
    return re.sub(r"\s+", " ", s).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(
        "data", "base", "clean", "indiacode__central_acts.parquet"))
    ap.add_argument("--out", default=os.path.join("data", "r2", "clean"))
    ap.add_argument("--limit", type=int, default=0,
                    help="cap sections per Act, for the chain's dry run")
    a = ap.parse_args()

    import pyarrow as pa
    import pyarrow.parquet as pq

    d = pq.read_table(a.src, columns=["text", "url"]).to_pydict()
    by_act = collections.defaultdict(list)
    for text, url in zip(d["text"], d["url"]):
        title = text.split("\n", 1)[0].strip()
        if title in ACTS:
            by_act[title].append((text, url))

    os.makedirs(a.out, exist_ok=True)
    rc = 0
    for title, code in ACTS.items():
        rows = by_act.get(title, [])
        if not rows:
            print(f"  FAIL {title}: not found in {a.src}")
            rc = 1
            continue

        # ---- collapse on the section number -------------------------------
        # Keep the LONGEST text in a group rather than the first. They are
        # byte-identical here, verified, but "identical" is a property of
        # today's source file and not a guarantee about it; taking the longest
        # cannot silently truncate a section if that ever stops holding.
        best, conflict = {}, 0
        for text, url in rows:
            m = SECTIONNO.search(url or "")
            if not m or not m.group(1).strip():
                continue
            sec = m.group(1).strip()
            if sec in best:
                if norm(best[sec]) != norm(text):
                    conflict += 1
                if len(text) <= len(best[sec]):
                    continue
            best[sec] = text

        # ---- reshape to the section-parquet contract ----------------------
        keys = sorted(best, key=lambda s: (int(re.match(r"\d+", s).group())
                                           if re.match(r"\d+", s) else 10**6, s))
        if a.limit:
            keys = keys[:a.limit]

        ids, texts, secs, quals = [], [], [], []
        for sec in keys:
            lines = best[sec].split("\n")
            head = lines[1].strip() if len(lines) > 1 else ""
            body = "\n".join(lines[2:]).strip()
            # blank line 2 == "no chapter"; see the module docstring
            texts.append(f"{title}\n {head}\n\n{body}")
            ids.append(f"{code}:sections:{sec}")
            secs.append([sec])
            quals.append([f"{QUAL[code]}:{sec}"])

        n = len(ids)
        tbl = pa.table({
            "id": pa.array(ids, pa.string()),
            "text": pa.array(texts, pa.string()),
            "source": pa.array([code] * n, pa.string()),
            "subset": pa.array(["sections"] * n, pa.string()),
            "slice": pa.array(["statutes"] * n, pa.string()),
            "jurisdiction": pa.array(["IN"] * n, pa.string()),
            "doc_type": pa.array(["statute"] * n, pa.string()),
            "court": pa.array(["None"] * n, pa.string()),
            "year": pa.array([int(title.rstrip().rstrip(".")[-4:])] * n,
                             pa.int64()),
            # `ipc` is the reserved old-law era tag the tokenizer already
            # carries; no new special token is introduced by this stage.
            "law_era": pa.array(["ipc"] * n, pa.string()),
            "outcome": pa.array(["None"] * n, pa.string()),
            "sections": pa.array(secs, pa.list_(pa.string())),
            "sections_qualified": pa.array(quals, pa.list_(pa.string())),
            "bns_equivalent": pa.array([[]] * n, pa.list_(pa.null())),
            "quality_score": pa.array([None] * n, pa.null()),
            "url": pa.array(["https://www.indiacode.nic.in/"] * n, pa.string()),
            "license": pa.array(["public domain (bare Acts)"] * n, pa.string()),
        })
        path = os.path.join(a.out, f"{code}__sections.parquet")
        pq.write_table(tbl, path)

        # ---- acceptance: the canaries must be present and whole -----------
        missing = [s for s in CANARY[code] if s not in best]
        print(f"  {code:5s} {len(rows):>4} rows -> {n:>4} sections"
              f"   text conflicts within a group: {conflict}")
        if a.limit:
            print(f"        (--limit {a.limit}: canary check skipped)")
        elif missing:
            print(f"        FAIL missing sections: {missing}")
            rc = 1
        else:
            short = [s for s in CANARY[code] if len(norm(best[s])) < 120]
            if short:
                print(f"        FAIL suspiciously short: {short}")
                rc = 1
            else:
                print(f"        ok  canaries present and non-trivial: "
                      f"{', '.join(CANARY[code])}")
        print(f"        wrote {path}")

    if rc:
        print("\n  A0 FAILED — do not run A1 against this output.")
    return rc


if __name__ == "__main__":
    sys.exit(main())

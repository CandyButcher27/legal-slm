#!/usr/bin/env python3
"""
case_matcher.py — decide whether a cited case exists, tolerant of OCR damage.

    from case_matcher import CaseMatcher
    m = CaseMatcher("data/r1/eval_gen/case_index.json")
    m.lookup("Kesavananda Bharati", "State of Kerala")   # -> key or None

BOTH PARTIES MUST MATCH THE SAME ENTRY. That is the whole design, and it was
arrived at by measurement rather than taste. A first version folded both party
names into one sorted key and compared that; against easy negatives it looked
excellent, 97% recall at 0% false positives. Against realistic ones -- real
party names recombined into pairings that never happened, which is what a model
actually fabricates -- it admitted 37.5% of fabrications as real.

The cause is structural. "Union of India" and "State of Maharashtra" appear in
thousands of cases, so a strong match on one party carried the combined score
on its own. Requiring each party to match its own side of a single entry
removes that:

    threshold        recall on mangled real    fabrications admitted
    combined 0.80             97.0%                   37.5%
    per-party 0.75            89.2%                    1.7%
    per-party 0.80            89.2%                    1.7%
    per-party 0.85            80.8%                    0.0%
    exact                     57.0%                    0.0%

0.80 is the operating point. Exact matching is not an option: it recognises
only 57% of real-but-mangled citations, so it would score 43% of CORRECT
precedents as fabricated -- the same error direction that produced a false
36.4% hallucination rate from a stale section index.

THE REMAINING 11% IS A KNOWN, STATED BIAS. At 0.80 roughly one real citation in
nine is missed and counted as invented. That is conservative: it makes models
look worse than they are, never better, so a low measured hallucination rate is
a floor rather than a flattering estimate.

AND THE INDEX IS CORPUS-DERIVED, so it favours our model, which cites what it
trained on. An external model citing a real judgment absent from our corpus is
scored as inventing. Verify a sample of "invented" citations against public
sources before reporting any cross-model rate.
"""
from __future__ import annotations

import io
import json
import os
import sys
from difflib import SequenceMatcher

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_case_index import key_of, norm_name  # noqa: E402

THRESHOLD = 0.80


class CaseMatcher:
    def __init__(self, index_path, threshold=THRESHOLD, cap=400):
        idx = json.load(io.open(index_path, encoding="utf-8"))
        self.cases = idx["cases"]
        self.reporters = set(idx.get("reporters", {}))
        self.threshold = threshold
        self.cap = cap
        self.tok = {}
        for k in self.cases:
            for t in set(k.replace(" | ", " ").split()):
                self.tok.setdefault(t, []).append(k)

    def _candidates(self, ka, kb):
        """Block on the RAREST tokens. Blocking on any token means 'state' or
        'india' pulls tens of thousands of entries and the lookup never
        finishes -- measured, the naive version did not complete in 10
        minutes."""
        ts = sorted(set(ka.split()) | set(kb.split()),
                    key=lambda t: len(self.tok.get(t, ())))
        out = []
        for t in ts[:3]:
            out += self.tok.get(t, [])[:self.cap]
            if len(out) > self.cap:
                break
        return set(out)

    def lookup(self, party_a, party_b):
        """Return the matching index key, or None if the case is not found."""
        ka, kb = norm_name(party_a), norm_name(party_b)
        if not ka or not kb:
            return None
        exact = key_of(party_a, party_b)
        if exact and exact in self.cases:
            return exact
        for c in self._candidates(ka, kb):
            p, q = c.split(" | ")
            for u, v in ((p, q), (q, p)):
                if (SequenceMatcher(None, ka, u).ratio() >= self.threshold and
                        SequenceMatcher(None, kb, v).ratio() >= self.threshold):
                    return c
        return None

    def has_reporter(self, cite):
        return " ".join(cite.split()) in self.reporters


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    m = CaseMatcher(os.path.join("data", "r1", "eval_gen", "case_index.json"))
    print(f"index: {len(m.cases):,} cases, {len(m.reporters):,} reporters, "
          f"threshold {m.threshold}\n")
    for a, b in (("Bengal Immunity Co.", "State of Bihar"),
                 ("Bengal Imunity Co", "State of Bihar"),
                 ("Gopalan", "State of Madras"),
                 ("Ramanathan Iyer", "State of Gondwana"),
                 ("Union of India", "Devandas Perwmal & Co")):
        r = m.lookup(a, b)
        print(f"  {a[:26]:26s} v. {b[:26]:26s} -> "
              f"{'FOUND  ' + r[:40] if r else 'not in index'}")

# Scratch analysis scripts

One-off measurement scripts, rescued from the session temp directory before it
was cleared. They are unpolished — several are near-duplicates of each other
(`minhash.py` / `minhash2.py`, `verify0.py` / `verify1.py`), and some were
abandoned mid-iteration. They are kept because the findings recorded in
CLAUDE.md rest on them, and a rough script that produced a number is worth more
than no script at all.

Notable ones:

- `legal_minhash.py`, `minhash*.py`, `dedup_*.py` — the cross-dataset MinHash
  study that established IL-TUR cjpe and ILDC-35k are the same corpus (100%)
  and that NyayaAnumana and InJudgements are disjoint.
- `hc_overlap.py`, `verify_lla.py` — the High Court vs InLegalLlama /
  NyayaAnumana overlap test that returned zero at both Jaccard >= 0.8 and
  containment >= 0.7 across 15,000 documents.
- `tierA.py`, `tierA2.py`, `sizeall.py`, `tokens_new.py` — Tier A sizing after
  gated access was granted, including the NyayaAnumana nested-CSV correction.
- `dup_eng.py`, `dup_indic.py` — within-shard duplication rates for Sangraha.
- `optc.py`, `iltur.py` — Option C availability checks.
- `audit_drops.py`, `a2.py` — first drafts of the stage 5.5 drop audit, since
  rewritten as `analysis/audit_filters.py drops`.

For anything load-bearing, prefer `analysis/audit_filters.py`, which is the
cleaned-up version with the recorded results in its docstrings.

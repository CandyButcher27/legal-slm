#!/usr/bin/env python3
"""Determine WHICH documents reached the shards, by fingerprinting them.

WHY
---
The pack consumed 6,127,121 of the 8,676,610 documents in `data/r1/augmented`
and stopped at its 12B-token target. The manifest records that as a COUNT, not
a list, so which 2,549,489 were never read is unknown -- and those documents
are the only material the model provably never saw, across all 23 sources,
which is what a held-out set drawn from five sources is missing.

The shards carry no ids, only token streams. But `pack_corpus` writes every
document as

    [5 reserved tag tokens][text tokens][<|endoftext|>]

verified at exactly 6 tokens of prefix overhead per document, so boundaries are
recoverable in token space without decoding anything. Fingerprint the first N
text tokens of each packed document, fingerprint the same for each candidate
row, and membership follows.

THE FALSE-NEGATIVE RISK IS WHY THE SELF-TEST COMES FIRST
--------------------------------------------------------
Calling a document unseen when it was in fact trained on would put contaminated
material into a held-out set -- worse than the narrow held-out set we already
have, and the exact failure mode `carve_eval` had when it synthesised ids that
looked valid and were not.

So the self-test runs against documents KNOWN to have been packed. The repeat
histogram records 549 documents at 30x and 2,480 at 8x, which are the ENTIRE
`ipc_bns_map` and `bns_scenarios` files -- every row of each was packed. If any
meaningful fraction of them misses, the boundary detection is wrong and nothing
built on it can be trusted.

    python packed_membership.py --self-test
    python packed_membership.py --scan-only       # build and cache fingerprints
"""
import argparse, glob, io, os, sys, time, hashlib
import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PREFIX = 5          # tag tokens before each document's text
FP_LEN = 64         # text tokens hashed; short documents hash what they have


def fp_bytes(a: np.ndarray) -> int:
    """Stable 64-bit fingerprint of a token slice."""
    return int.from_bytes(hashlib.blake2b(a.tobytes(), digest_size=8).digest(), "big")


def scan_shards(shard_dir, eot_id, limit=None, verbose=True):
    """Fingerprint every document instance in the shards.

    A document runs from just past one <|endoftext|> (skipping PREFIX tags) to
    the next. Documents spanning a shard boundary are lost at the seam; that is
    reported rather than hidden, because the self-test's hit rate has to be
    read against it.
    """
    files = sorted(glob.glob(os.path.join(shard_dir, "*.bin")))
    if limit:
        files = files[:limit]
    if not files:
        raise SystemExit("no .bin shards in " + shard_dir)
    out, n_docs, n_seam = [], 0, 0
    t0 = time.time()
    for k, f in enumerate(files):
        a = np.memmap(f, dtype=np.uint16, mode="r")
        eots = np.flatnonzero(a == eot_id)
        # documents fully inside this shard: between consecutive eots
        for i in range(len(eots) - 1):
            s = eots[i] + 1 + PREFIX
            e = eots[i + 1]
            if e <= s:
                continue
            out.append(fp_bytes(np.asarray(a[s:min(e, s + FP_LEN)])))
            n_docs += 1
        n_seam += 2          # head and tail fragments of each shard
        if verbose and (k % 20 == 0 or k == len(files) - 1):
            print("    shard %3d/%d  %s docs  %.0fs"
                  % (k + 1, len(files), "{:,}".format(n_docs), time.time() - t0),
                  flush=True)
        del a
    return np.array(sorted(set(out)), dtype=np.uint64), n_docs, n_seam


def fingerprint_rows(path, tok, packed=None, col="text",
                     cap=5000, max_rows=200_000):
    """Stream row groups, fingerprint each document's head, test membership.

    STREAMED, NOT LOADED. `to_pylist()` on a 2.57M-row text column needs more
    memory than this machine has free, and the first attempt died on exactly
    that. Row groups keep the working set small.

    SAMPLED, NOT EXHAUSTIVE. The goal is to DRAW a held-out set, not to
    enumerate every unseen document, so each source stops at `cap` unseen ids
    or `max_rows` scanned -- whichever first. The reported rate is therefore
    over the rows scanned and is labelled as such, not extrapolated.
    """
    import pyarrow.parquet as pq
    f = pq.ParquetFile(path)
    ids_out, n_rows, n_unseen = [], 0, 0
    for g in range(f.metadata.num_row_groups):
        tb = f.read_row_group(g, columns=["id", col])
        ids = tb.column("id").to_pylist()
        txt = tb.column(col).to_pylist()
        heads = [(t or "")[:600] for t in txt]
        encs = tok.encode_batch(heads, add_special_tokens=False)
        fps = np.array([fp_bytes(np.array(e.ids[:FP_LEN], dtype=np.uint16))
                        if e.ids else 0 for e in encs], dtype=np.uint64)
        n_rows += len(ids)
        if packed is None:
            ids_out.extend(ids)
        else:
            seen = np.isin(fps, packed)
            miss = [i for i, sv in zip(ids, seen) if not sv]
            n_unseen += len(miss)
            ids_out.extend(miss[:max(0, cap - len(ids_out))])
        del tb, ids, txt, heads, encs, fps
        if n_rows >= max_rows or (packed is not None and len(ids_out) >= cap):
            break
    return ids_out, n_rows, n_unseen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", default=os.path.join("data", "r1", "shards"))
    ap.add_argument("--augmented", default=os.path.join("data", "r1", "augmented"))
    ap.add_argument("--tokenizer",
                    default=os.path.join("data", "base", "tokenizer_v2",
                                         "bpe_32768_v2.json"))
    ap.add_argument("--cache", default=os.path.join("data", "r2", "packed_fp.npy"))
    ap.add_argument("--shard-limit", type=int, default=None)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--scan-only", action="store_true")
    ap.add_argument("--survey", action="store_true",
                    help="per-source never-packed counts across all 23 files")
    ap.add_argument("--out", default=os.path.join("data","r2","never_packed.json"))
    a = ap.parse_args()

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(a.tokenizer)
    eot = tok.token_to_id("<|endoftext|>")
    print("  eot id %d · prefix %d tags · fingerprint %d tokens\n" % (eot, PREFIX, FP_LEN))

    if os.path.exists(a.cache) and not a.scan_only:
        packed = np.load(a.cache)
        print("  loaded %s fingerprints from %s" % ("{:,}".format(len(packed)), a.cache))
    else:
        print("  scanning shards ...")
        packed, n_docs, n_seam = scan_shards(a.shards, eot, a.shard_limit)
        print("\n  %s document instances, %s distinct fingerprints, %d seam fragments"
              % ("{:,}".format(n_docs), "{:,}".format(len(packed)), n_seam))
        os.makedirs(os.path.dirname(a.cache) or ".", exist_ok=True)
        np.save(a.cache, packed)
        print("  cached -> %s" % a.cache)

    if a.scan_only:
        return 0

    # ------------------------------------------------------------ self-test
    # Every row of these two files was packed -- the repeat histogram's 549 at
    # 30x and 2,480 at 8x are the whole of each. They must all hit.
    print("\n  SELF-TEST: files whose every row was packed\n")
    ok = True
    for name in ("ipc_bns_map__mapping.parquet", "bns_scenarios__raw.parquet"):
        p = os.path.join(a.augmented, name)
        if not os.path.exists(p):
            print("    %-34s MISSING" % name); ok = False; continue
        miss, n_rows, n_unseen = fingerprint_rows(p, tok, packed,
                                                  cap=10**9, max_rows=10**9)
        hit = n_rows - n_unseen
        rate = 100.0 * hit / max(1, n_rows)
        print("    %-34s %6s rows   hit %6s   %5.1f%%  %s"
              % (name, "{:,}".format(n_rows), "{:,}".format(hit), rate,
                 "OK" if rate >= 99.0 else "<-- BOUNDARY DETECTION IS WRONG"))
        if rate < 99.0:
            ok = False

    if a.survey and ok:
        import json
        print("\n  SURVEY: never-packed documents by source\n")
        print("    %-40s %9s %9s %7s" % ("source", "scanned", "unseen", "pct"))
        print("    (sampled: each source stops at 5,000 unseen or 200,000 rows)\n")
        res, tot_r, tot_u = {}, 0, 0
        for f in sorted(glob.glob(os.path.join(a.augmented, "*.parquet"))):
            name = os.path.basename(f)
            unseen_ids, n_rows, n_unseen = fingerprint_rows(f, tok, packed)
            res[name] = {"rows_scanned": n_rows, "unseen_in_scan": n_unseen,
                         "ids": unseen_ids}
            tot_r += n_rows; tot_u += n_unseen
            print("    %-40s %9s %9s %6.1f%%"
                  % (name, "{:,}".format(n_rows), "{:,}".format(n_unseen),
                     100 * n_unseen / max(1, n_rows)), flush=True)
        print("    %-40s %9s %9s %6.1f%%"
              % ("TOTAL", "{:,}".format(tot_r), "{:,}".format(tot_u),
                 100 * tot_u / max(1, tot_r)))
        # Only a capped sample of ids per source is stored: the point is to be
        # able to DRAW a held-out set, not to enumerate every unseen document.
        json.dump({"fp_len": FP_LEN, "note": "ids capped at 50k/source",
                   "sources": res}, io.open(a.out, "w", encoding="utf-8"))
        print("\n    wrote %s" % a.out)

    print("\n  %s" % ("self-test passed — misses can be read as 'not packed'"
                      if ok else
                      "SELF-TEST FAILED — do not build a held-out set on this"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

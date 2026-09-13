#!/usr/bin/env python3
"""Build a held-out evaluation set from documents the packer never read.

WHAT THIS FIXES
---------------
The corpus held-out set covers 5 of 23 sources and is a CONTIGUOUS PREFIX for
three of them, because `carve_eval_v2` reads sequentially. Held-out perplexity
therefore measures four slices drawn from five sources, not the corpus.

The pack consumed 6,127,121 of the 8,676,610 eligible documents and stopped at
its 12B-token target, leaving 2,549,489 unread. Those are the only material the
model provably never saw, and they span every packed source.

    verified how: every document in the shards is hashed on its first 64 text
    tokens (boundaries recoverable because pack_corpus writes
    [5 tag tokens][text][<|endoftext|>]). A candidate absent from that set was
    not packed. Self-tested on ipc_bns_map (549 rows) and bns_scenarios (2,480),
    both packed in their entirety per the repeat histogram: 100% hit on each.
    A miss therefore means "not in the shards", not "the method is wrong".

SAMPLED FROM THE TAIL, AND ACROSS IT
------------------------------------
`interleave` reads sequentially, so the unread documents are the tail of each
source. An earlier survey scanned the first 200,000 rows of each file and found
~0% unseen for the four largest sources -- which was an artefact of looking at
exactly the rows guaranteed to have been consumed. Probing late row groups gives
~50% unseen for highcourt, fineweb_edu, nyayaanumana and hfforlegal.

So sampling starts past --tail-start of each file and strides ACROSS the
remaining row groups rather than taking a block, because a contiguous draw from
one region of a judgment corpus can be one court or one year. The court/year
spread of what is drawn is reported, so representativeness is visible rather
than assumed.

EXCLUDED DELIBERATELY: slices marked *_QUARANTINE or *_MASKED. iltur__cjpe was
quarantined for being 100% duplicate with ILDC, vidhikdastaavej is masked.
Both are unseen, and neither is representative of what the model trained on.

    python build_unseen_eval.py --per-slice 10000
"""
import argparse, collections, io, json, os, re, sys, time
import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from packed_membership import fp_bytes, FP_LEN


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--augmented", default=os.path.join("data", "r1", "augmented"))
    ap.add_argument("--cache", default=os.path.join("data", "r2", "packed_fp.npy"))
    ap.add_argument("--tokenizer",
                    default=os.path.join("data", "base", "tokenizer_v2",
                                         "bpe_32768_v2.json"))
    ap.add_argument("--out-dir", default=os.path.join("data", "r2", "eval_unseen"))
    ap.add_argument("--per-slice", type=int, default=10000)
    ap.add_argument("--tail-start", type=float, default=0.72,
                    help="fraction of each file past which to look. The pack "
                         "consumed ~71% of eligible documents, so the boundary "
                         "sits near here; starting earlier wastes time on rows "
                         "that are certainly packed.")
    ap.add_argument("--max-chars", type=int, default=20000,
                    help="truncate very long documents; BPB is per byte, so a "
                         "single 200k-char judgment would dominate a slice")
    ap.add_argument("--min-chars", type=int, default=400)
    ap.add_argument("--per-file-cap", type=int, default=4000,
                    help="stop reading a file once it has contributed this "
                         "many documents, so one huge source cannot fill a "
                         "slice on its own")
    ap.add_argument("--groups-per-file", type=int, default=60,
                    help="row groups sampled from each file's tail, spread "
                         "evenly rather than taken as a block")
    a = ap.parse_args()

    import pyarrow.parquet as pq
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(a.tokenizer)
    packed = np.load(a.cache)
    print("  %s packed fingerprints loaded\n" % "{:,}".format(len(packed)))

    # Gather per (slice, SOURCE). Filling a slice from whichever file is read
    # first gives 10,000 documents from one source -- which is the coverage
    # problem this set exists to fix, reproduced inside the fix. A per-source
    # cap during gathering, then a round-robin to fill, keeps every source
    # represented.
    # The cap exists to stop one file filling a slice, and the round-robin
    # below already enforces that. Setting it to per_slice means a slice with
    # only ONE eligible source -- general is fineweb_edu alone, statutes is
    # indiacode alone, by corpus construction -- can still reach the target
    # instead of stopping at per_slice/5.
    per_src = a.per_slice
    pool = collections.defaultdict(lambda: collections.defaultdict(list))
    by_slice = collections.defaultdict(list)
    meta = collections.defaultdict(lambda: collections.Counter())
    files = sorted(f for f in os.listdir(a.augmented) if f.endswith(".parquet"))
    t0 = time.time()

    for name in files:
        pf = pq.ParquetFile(os.path.join(a.augmented, name))
        ng = pf.metadata.num_row_groups
        # stride across the tail rather than taking a block: a contiguous draw
        # from a judgment corpus can be one court or one year
        tail = list(range(int(ng * a.tail_start), ng))
        if not tail:
            tail = [ng - 1]
        # STRIDE ACROSS THE TAIL, do not walk it. Walking every tail group of
        # highcourt is ~765 groups of ~2,000 rows, all of which must be
        # tokenised to fingerprint -- minutes per file for material we then
        # discard once the quota is full. A strided sample is both faster and
        # a better draw: contiguous rows in a judgment corpus are one court or
        # one year, which is the representativeness problem, not the size one.
        if len(tail) > a.groups_per_file:
            step = len(tail) / a.groups_per_file
            tail = [tail[int(i * step)] for i in range(a.groups_per_file)]
        idx = tail
        kept = scanned = 0
        for g in idx:
            cols = ["id", "text", "slice", "source", "court", "year"]
            have = set(pf.schema_arrow.names)
            tb = pf.read_row_group(g, columns=[c for c in cols if c in have])
            d = tb.to_pydict()
            texts = d.get("text", [])
            encs = tok.encode_batch([(t or "")[:600] for t in texts],
                                    add_special_tokens=False)
            fps = np.array([fp_bytes(np.array(e.ids[:FP_LEN], dtype=np.uint16))
                            if e.ids else 0 for e in encs], dtype=np.uint64)
            seen = np.isin(fps, packed)
            for i in range(len(texts)):
                scanned += 1
                if seen[i]:
                    continue
                sl = (d.get("slice") or ["?"] * len(texts))[i] or "?"
                if "QUARANTINE" in sl or "MASKED" in sl:
                    continue
                t = texts[i] or ""
                if len(t) < a.min_chars:
                    continue
                src = (d.get("source") or [""] * len(texts))[i] or "?"
                if len(pool[sl][src]) >= per_src:
                    continue
                pool[sl][src].append({"id": d["id"][i], "text": t[:a.max_chars],
                                      "source": src})
                meta[sl][(d.get("court") or ["na"] * len(texts))[i] or "na"] += 1
                kept += 1
            del tb, d, texts, encs, fps, seen
            if kept >= a.per_file_cap:
                break
            if kept == 0 and scanned > 20000:
                break        # this file's tail is fully packed; move on
        print("    %-40s tail groups %3d  scanned %7s  kept %6s"
              % (name, len(idx), "{:,}".format(scanned), "{:,}".format(kept)),
              flush=True)

    # ROUND-ROBIN ACROSS SOURCES so no single file dominates a slice.
    for sl, srcs in pool.items():
        order = sorted(srcs, key=lambda k: -len(srcs[k]))
        i = 0
        while len(by_slice[sl]) < a.per_slice and any(len(srcs[k]) > i for k in order):
            for k in order:
                if i < len(srcs[k]) and len(by_slice[sl]) < a.per_slice:
                    by_slice[sl].append(srcs[k][i])
            i += 1

    os.makedirs(a.out_dir, exist_ok=True)
    print("\n  %-22s %8s %10s %8s" % ("slice", "docs", "chars", "sources"))
    manifest = {}
    for sl, docs in sorted(by_slice.items()):
        nch = sum(len(x["text"]) for x in docs)
        srcs = len({x["source"] for x in docs})
        safe = re.sub(r"[^a-z_]", "", sl.lower())
        p = os.path.join(a.out_dir, "ppl_unseen_%s.json" % safe)
        json.dump([{"text": x["text"]} for x in docs],
                  io.open(p, "w", encoding="utf-8"))
        json.dump(docs, io.open(p.replace(".json", "_ids.json"), "w",
                                encoding="utf-8"))
        manifest[sl] = {"docs": len(docs), "chars": nch, "sources": srcs,
                        "file": os.path.basename(p),
                        "top_courts": meta[sl].most_common(6)}
        print("  %-22s %8s %10s %8d   -> %s"
              % (sl, "{:,}".format(len(docs)), "{:,}".format(nch), srcs,
                 os.path.basename(p)))
    json.dump(manifest, io.open(os.path.join(a.out_dir, "manifest.json"), "w",
                                encoding="utf-8"), indent=1)
    print("\n  %.0fs   wrote %s" % (time.time() - t0, a.out_dir))
    print("\n  Representativeness is REPORTED, not assumed -- top courts per")
    print("  slice are in manifest.json. A slice whose draw is one court or")
    print("  one year is a bad holdout however many documents it has.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""
upload_shards.py — push the packed shards to a private Hub dataset, resumably.

    python upload_shards.py --repo legalslm/legal-slm-shards --src data/shards_v2

WHY NOT `hf upload-large-folder`. It hashed all 123 files in a minute, then
pre-uploaded 4 of 121 and sat at that count for fourteen minutes with three of
its four workers in `waiting` and no error logged. A single file uploaded by
hand in the same period took 51 seconds for 200 MB — 3.92 MB/s — so the link
was never the problem. One file at a time is slower in theory and far more
predictable in practice: progress is visible per file, a failure costs one
shard rather than the batch, and a rerun skips what is already there.

IT REFUSES TO UPLOAD TO A PUBLIC REPO. The corpus contains NyayaAnumana and
IL-TUR text from gated sources, which must not be published. The check is here
rather than left to the caller because the cost of getting it wrong is not
recoverable — once 24 GB of gated text is public, deleting it does not undo
the distribution.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="legalslm/legal-slm-shards")
    ap.add_argument("--src", default=os.path.join("data", "shards_v2"))
    ap.add_argument("--retries", type=int, default=3)
    a = ap.parse_args()

    from huggingface_hub import HfApi
    api = HfApi()

    info = api.dataset_info(a.repo)
    if not info.private:
        sys.exit(f"REFUSING: {a.repo} is PUBLIC. The shards contain text from "
                 f"gated sources and must not be published.")
    done = {s.rfilename for s in (info.siblings or [])}
    print(f"{a.repo} is private, {len(done)} file(s) already present")

    local = sorted(glob.glob(os.path.join(a.src, "*.bin")))
    local += [p for p in (os.path.join(a.src, "manifest.json"),
                          os.path.join(a.src, "bpe_32768_v2.json"))
              if os.path.exists(p)]
    todo = [p for p in local if os.path.basename(p) not in done]
    nbytes = sum(os.path.getsize(p) for p in todo)
    print(f"{len(local)} local files, {len(todo)} to upload, "
          f"{nbytes/1e9:.1f} GB\n", flush=True)

    t0, sent = time.time(), 0
    for i, p in enumerate(todo, 1):
        name = os.path.basename(p)
        size = os.path.getsize(p)
        for attempt in range(1, a.retries + 1):
            try:
                s = time.time()
                api.upload_file(path_or_fileobj=p, path_in_repo=name,
                                repo_id=a.repo, repo_type="dataset")
                d = time.time() - s
                sent += size
                rate = sent / max(1e-9, time.time() - t0)
                left = (nbytes - sent) / max(1e-9, rate)
                print(f"  [{i:3d}/{len(todo)}] {name:22s} {size/1e6:6.1f} MB "
                      f"in {d:5.1f}s  ({size/d/1e6:5.2f} MB/s)  "
                      f"eta {left/3600:4.2f} h", flush=True)
                break
            except Exception as e:
                print(f"  [{i:3d}/{len(todo)}] {name} attempt {attempt} failed: "
                      f"{type(e).__name__}: {str(e)[:120]}", flush=True)
                if attempt == a.retries:
                    print("  giving up on this file; rerun to retry it")
                else:
                    time.sleep(5 * attempt)

    print(f"\ndone in {(time.time()-t0)/60:.1f} min")
    info = api.dataset_info(a.repo)
    n = sum(1 for s in (info.siblings or []) if s.rfilename.endswith(".bin"))
    print(f"{a.repo}: {n} shards present, private={info.private}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

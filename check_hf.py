#!/usr/bin/env python3
"""
check_hf.py — has the run's output actually reached the Hub?

    python check_hf.py legalslm/legal-slm-336m
    python check_hf.py legalslm/legal-slm-336m --expect sft.pt --newer-than 2h
    python check_hf.py legalslm/legal-slm-336m --watch --expect sft.pt

WHY THIS EXISTS

A Colab runtime is deleted without warning and a leased GPU box's workspace is
deleted when the window closes. In both cases the file you care about only
counts once it is somewhere else, and the failure mode is silent: `push`
deliberately never raises, so a run finishes, prints its numbers, and leaves
nothing behind.

Round 1 lost a night to exactly this shape. A tmux server predating the login
handed the training process its own environment, so HF_TOKEN never reached it;
it authenticated as nobody, could not see the private repo, fell through to
creating one, and died on 403 -- while a write probe run by hand in the same
shell succeeded throughout. The lesson is not "check the token", it is CHECK
THE ARTIFACT, from a different machine, against the clock.

So this asks the Hub what it actually holds, prints size and age, and can wait
for a file to appear. --newer-than is the important flag: a file that exists
but is six hours old is the PREVIOUS run's, and "it's there" is the most
expensive wrong answer available.
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from datetime import datetime, timedelta, timezone

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def parse_age(s):
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([smhd])", s.strip().lower())
    if not m:
        raise SystemExit("--newer-than takes forms like 30m, 2h, 1d")
    n, u = float(m.group(1)), m.group(2)
    return timedelta(seconds=n * {"s": 1, "m": 60, "h": 3600, "d": 86400}[u])


def human_age(dt, now):
    sec = (now - dt).total_seconds()
    for div, unit in ((86400, "d"), (3600, "h"), (60, "m"), (1, "s")):
        if sec >= div:
            return f"{sec/div:.1f}{unit}"
    return "0s"


def listing(repo, kind):
    """Sizes AND timestamps.

    model_info(files_metadata=True).siblings gives blob_id, lfs, rfilename and
    size -- and NO date. A first version read `last_modified` off a sibling,
    got None for every file, and so --newer-than passed everything: a check
    that ran, printed, and could not fail. Exactly the shape of bug this script
    exists to catch, which is why it is worth the extra call.

    list_repo_tree(expand=True) carries last_commit.date per path.
    """
    from huggingface_hub import HfApi
    api = HfApi()
    fn = api.model_info if kind == "model" else api.dataset_info
    info = fn(repo)
    out = []
    for e in api.list_repo_tree(repo, repo_type=kind, expand=True,
                                recursive=True):
        if getattr(e, "size", None) is None and not hasattr(e, "last_commit"):
            continue                                  # a directory entry
        lc = getattr(e, "last_commit", None)
        out.append({"name": e.path,
                    "size": getattr(e, "size", None),
                    "modified": getattr(lc, "date", None) if lc else None})
    return info, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo")
    ap.add_argument("--type", default="model", choices=("model", "dataset"))
    ap.add_argument("--expect", nargs="*", default=[],
                    help="filenames that must be present (exit 1 if missing)")
    ap.add_argument("--newer-than", default=None,
                    help="each --expect file must also be fresher than this, "
                         "e.g. 2h. A stale file is the previous run's, and "
                         "reporting it as present is worse than reporting it "
                         "as absent.")
    ap.add_argument("--watch", action="store_true",
                    help="poll until every --expect file is present and fresh")
    ap.add_argument("--every", type=int, default=120, help="poll seconds")
    ap.add_argument("--timeout", type=int, default=7200)
    a = ap.parse_args()

    max_age = parse_age(a.newer_than) if a.newer_than else None
    t0 = time.time()
    while True:
        now = datetime.now(timezone.utc)
        try:
            info, files = listing(a.repo, a.type)
        except Exception as e:
            print(f"  cannot read {a.repo}: {type(e).__name__}: {str(e)[:140]}")
            print("  a 401/RepositoryNotFound on a private repo means the token "
                  "lacks read scope — the Hub returns the same error for "
                  "'missing' and 'not yours' on purpose.")
            return 2

        print(f"\n  {a.repo}  ({'private' if info.private else 'public'})  "
              f"{len(files)} files   checked {now.isoformat(timespec='seconds')}")
        for f in sorted(files, key=lambda x: -(x["size"] or 0))[:20]:
            sz = f"{f['size']/1e9:.2f} GB" if f["size"] else "-"
            age = (human_age(f["modified"], now) + " ago") if f["modified"] else "-"
            print(f"    {f['name']:32s} {sz:>9}  {age:>10}")

        by = {f["name"]: f for f in files}
        missing, stale = [], []
        for want in a.expect:
            f = by.get(want)
            if not f:
                missing.append(want)
            elif max_age and f["modified"] and (now - f["modified"]) > max_age:
                stale.append((want, human_age(f["modified"], now)))

        if a.expect:
            print()
            for w in a.expect:
                if w in missing:
                    print(f"    MISSING  {w}")
                elif any(w == s[0] for s in stale):
                    old = next(s[1] for s in stale if s[0] == w)
                    print(f"    STALE    {w}  ({old} old, wanted < "
                          f"{a.newer_than})  — this is a PREVIOUS run's file")
                else:
                    print(f"    OK       {w}")

        done = not missing and not stale
        if done or not a.watch:
            if a.expect:
                print(f"\n  {'all expected files present and fresh' if done else 'NOT SATISFIED'}")
            return 0 if done or not a.expect else 1
        if time.time() - t0 > a.timeout:
            print(f"\n  timed out after {a.timeout}s with files still "
                  f"missing or stale")
            return 1
        time.sleep(a.every)


if __name__ == "__main__":
    sys.exit(main())

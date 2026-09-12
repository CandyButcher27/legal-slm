#!/usr/bin/env python3
"""Push evaluation reports to the Hub so a recycled Colab runtime cannot eat them.

WHY THIS EXISTS
---------------
Colab recycled three times in one afternoon. Every per-item report produced
there was lost: the a4_v4 extraction and scenario runs, all three fmt_v1 runs,
and the MCQ normalisation sweep. The aggregate numbers survived only because
they had been pasted into a conversation by hand.

What that cost is specific and not recoverable by re-reading a summary:

  - PAIRED significance tests. With per-item outcomes a McNemar test on the
    same 90 items is far sharper than the unpaired two-proportion z we fell
    back on; without them every comparison is conservative by default.
  - The ability to ask WHICH items failed. "2 sections invented" is a number;
    which two, in what prompts, is the finding.

Checkpoints were safe throughout because sft.py pushes them. Reports had no
equivalent, so they got the same treatment.

    python push_reports.py /content/*.json
    python push_reports.py --repo legalslm/legal-slm-336m --prefix reports/ *.json

SAFE TO STORE, AND THAT WAS CHECKED RATHER THAN ASSUMED. The reports these
scripts write record task, subject, gold, pick and score per item -- not the
prompt text and not the answer choices. So no MMLU or RACE content is
redistributed, which matters because RACE is research-use licensed. A report
that DOES embed prompts (instruction_eval writes `prompt` and `output`) is
still fine for a private repo but is flagged below, so the choice is visible
rather than accidental.
"""
import argparse, glob, io, json, os, sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Report fields that carry evaluation-item text rather than only scores.
EMBEDS_ITEMS = ("prompt", "choices", "output")


def inspect(path):
    """(n_items, embedded_fields) -- what is actually inside this report."""
    try:
        d = json.load(io.open(path, encoding="utf-8"))
    except Exception:
        return None, ()
    rows = d.get("items") if isinstance(d, dict) else None
    if not isinstance(rows, list) or not rows:
        return 0, ()
    first = rows[0] if isinstance(rows[0], dict) else {}
    return len(rows), tuple(k for k in EMBEDS_ITEMS if k in first)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", help="report paths or globs")
    ap.add_argument("--repo", default="legalslm/legal-slm-336m")
    ap.add_argument("--repo-type", default="model")
    ap.add_argument("--prefix", default="reports/")
    ap.add_argument("--token", default=os.environ.get("HF_TOKEN"))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    paths = []
    for pat in a.files:
        paths.extend(sorted(glob.glob(pat)) or ([pat] if os.path.exists(pat) else []))
    if not paths:
        raise SystemExit("no files matched")

    from huggingface_hub import HfApi
    api = HfApi(token=a.token)

    for p in paths:
        n, embeds = inspect(p)
        note = ""
        if embeds:
            note = "  [embeds %s -- private repo only]" % ",".join(embeds)
        size = os.path.getsize(p)
        dest = a.prefix + os.path.basename(p)
        print("  %9s  %-34s %s items%s" %
              ("{:,}".format(size), dest, n if n is not None else "?", note))
        if a.dry_run:
            continue
        api.upload_file(path_or_fileobj=p, path_in_repo=dest,
                        repo_id=a.repo, repo_type=a.repo_type)

    if not a.dry_run:
        print("\n  pushed %d file(s) to %s/%s" % (len(paths), a.repo, a.prefix))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

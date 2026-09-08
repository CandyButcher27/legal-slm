#!/usr/bin/env python3
"""
clean_subset.py — rescore the kit on items no A4-trained model has seen.

    python clean_subset.py --a4 data/r2/a4_v2.jsonl
    python clean_subset.py --a4 data/r2/a4_v2.jsonl --md CLEAN_RESULTS.md

WHY

A4 and shared_eval/code_probe.json are generated from the same 1,059 sections
and the same verified IPC/BNS table, so 434 of the kit's 821 items (52.9%) have
their answer sentence restated verbatim in the SFT training set. For a model
that trained on A4 those items measure recall of the training data, not legal
knowledge -- and quoting them against Saul or Qwen, which never saw A4, would
claim a win we did not earn. CLAUDE.md already records the same asymmetry
running the other way for Round 1, where our corpus was decontaminated against
the comparison sets and theirs was not; the argument only holds if we apply it
when it costs us.

NO RE-RUNNING. eval_kit_v2 stores per_item with task, prompt and correct for
every item, so the clean-subset score is arithmetic over files already on disk
-- for the base model, for sft.pt, and for anything colleagues return.

JOIN BY POSITION WITHIN TASK. Two earlier attempts got this wrong.

Aligning per_item to the kit file by global index fails, because
eval_kit_v2.score groups by task and iterates sorted(by_task.items()), so
per_item is task-sorted; that produced 58.1% against a stated 70.0%.

Keying on (task, prompt) fails twice over. Eighteen kit items share a prompt
with another item in the same task -- same question, different distractors --
so a set of keys silently merges them. Worse, for k > 0 the stored prompt is
the ASSEMBLED few-shot prompt with three exemplars in front, so it matches no
kit prompt at all: every k=3 item then counts as uncontaminated and the run
scores on items it should have been barred from, which is exactly the error
this script exists to prevent.

eval_kit_v2 preserves kit order WITHIN each task, so zipping per-task lists is
exact. Verified on four runs including two at k=3: per-task counts match and
every stored gold index agrees with the kit's.

THE CLEAN SUBSET IS NOT A NEUTRAL SAMPLE, and the report says so. On mapping
the base model scores 88.0% on the 50 clean items against 64.4% on the 160
contaminated ones, so clean-subset numbers are NOT comparable with full-set
numbers. Every model must be rescored on the same subset, which is why this
reads every run rather than only the SFT one.
"""
from __future__ import annotations

import argparse
import collections
import glob
import io
import json
import os
import sys
from datetime import datetime

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_names import canon, short  # noqa: E402


def norm(s):
    return " ".join(str(s).lower().split())


def contaminated(kit, a4_paths, tail_words=14):
    """(task, prompt) keys whose answer sentence appears in the training set.

    The check is the item's prompt plus its GOLD answer, tail-matched: that is
    the sentence the model would have to have memorised. Matching the prompt
    alone would flag items whose question is common phrasing; matching the gold
    alone would flag every item sharing a section number.
    """
    blob = []
    for p in a4_paths:
        for line in io.open(p, encoding="utf-8"):
            blob.append(norm(json.loads(line)["text"]))
    blob = "\n".join(blob)
    # PER ITEM, keyed by identity: 18 kit items share a prompt with another in
    # the same task (same question, different distractors), so any key built
    # from the text merges them and undercounts.
    flag = {}
    for it in kit:
        gold = it["choices"][it["answer"]].strip()
        tail = " ".join(norm(it["prompt"] + " " + gold).split()[-tail_words:])
        flag[id(it)] = tail in blob
    return flag


def load_runs(paths):
    runs = {}
    for p in paths:
        try:
            d = json.load(io.open(p, encoding="utf-8"))
        except Exception:
            continue
        per = d.get("per_item")
        if not per:
            continue
        runs[(canon(d.get("model", "?")), int(d.get("k", 0) or 0))] = per
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kit", default=os.path.join("shared_eval",
                                                  "code_probe.json"))
    ap.add_argument("--a4", nargs="+",
                    default=[os.path.join("data", "r2", "a4_v2.jsonl")])
    ap.add_argument("--kit-dir", default=os.path.join("data", "r1", "reports",
                                                      "kit"))
    ap.add_argument("--returned", default="returned")
    ap.add_argument("--out", default=os.path.join("data", "r1", "reports",
                                                  "clean_subset.json"))
    ap.add_argument("--md", default="CLEAN_RESULTS.md")
    a = ap.parse_args()

    kit = json.load(io.open(a.kit, encoding="utf-8"))
    dirty_flag = contaminated(kit, a.a4)
    per_task_n = collections.Counter(i["task"] for i in kit)
    per_task_dirty = collections.Counter(
        i["task"] for i in kit if dirty_flag[id(i)])

    paths = sorted(glob.glob(os.path.join(a.kit_dir, "*.json")))
    paths += sorted(glob.glob(os.path.join(a.returned, "**", "*.json"),
                              recursive=True))
    runs = load_runs(paths)
    if not runs:
        sys.exit(f"no runs with per_item found in {a.kit_dir}")

    kit_by = collections.defaultdict(list)
    for i in kit:
        kit_by[i["task"]].append(i)

    scores, rejected = {}, []
    for (model, k), per in runs.items():
        per_by = collections.defaultdict(list)
        for r in per:
            per_by[r["task"]].append(r)
        # refuse a run whose shape does not match the kit rather than scoring
        # it against the wrong items
        bad = [t for t in kit_by if len(per_by.get(t, [])) != len(kit_by[t])]
        if bad:
            rejected.append((model, k, f"per-task counts differ on {bad[:3]}"))
            continue
        acc = collections.defaultdict(lambda: [0, 0])
        for t, items in kit_by.items():
            for r, it in zip(per_by[t], items):
                if dirty_flag[id(it)]:
                    continue
                s = acc[t]
                s[0] += bool(r.get("correct"))
                s[1] += 1
        scores[(model, k)] = {t: v for t, v in acc.items() if v[1]}
    for m, k, why in rejected:
        print(f"  EXCLUDED {m} k={k}: {why}")

    tasks = sorted(per_task_n)
    keys = sorted(scores, key=lambda x: (not x[0].startswith("ours"), x[0], x[1]))
    n_clean = sum(per_task_n[t] - per_task_dirty[t] for t in tasks)

    L = ["# Kit results on the uncontaminated subset\n",
         f"`clean_subset.py` · {datetime.now().isoformat(timespec='seconds')}\n",
         f"\n{n_clean} of {sum(per_task_n.values())} items "
         f"({100*n_clean/sum(per_task_n.values()):.0f}%) have no answer "
         f"sentence in `{', '.join(os.path.basename(p) for p in a.a4)}`. "
         f"Scores below use only those.\n",
         "\n> These numbers are NOT comparable with full-set numbers: the "
         "clean items are not a neutral sample of the kit. Compare rows in "
         "this table only with each other.\n",
         "\n| task | clean / total | "
         + " | ".join(f"{short(m)}{'' if not k else f' k{k}'}"
                      for m, k in keys) + " |",
         "|---" * (len(keys) + 2) + "|"]
    for t in tasks:
        c = per_task_n[t] - per_task_dirty[t]
        cells = []
        for key in keys:
            v = scores[key].get(t)
            cells.append(f"{100*v[0]/v[1]:.1f}%" if v else "–")
        flag = " **" if c == 0 else ""
        L.append(f"| {t} | {c}/{per_task_n[t]}{flag} | " + " | ".join(cells)
                 + " |")
    # mean over tasks that survive at all
    L.append("| **MEAN (clean tasks)** |  | " + " | ".join(
        f"{100*sum(v[0] for v in scores[key].values())/max(1, sum(v[1] for v in scores[key].values())):.1f}%"
        for key in keys) + " |")
    gone = [t for t in tasks if per_task_n[t] - per_task_dirty[t] == 0]
    if gone:
        L.append(f"\n**Tasks with no clean items left:** "
                 + ", ".join(f"`{t}`" for t in gone)
                 + ". These cannot be reported for any A4-trained model.")

    doc = {"generated": datetime.now().isoformat(timespec="seconds"),
           "kit": a.kit, "a4": a.a4,
           "clean_items": n_clean, "total_items": sum(per_task_n.values()),
           "per_task_clean": {t: per_task_n[t] - per_task_dirty[t]
                              for t in tasks},
           "scores": {f"{m}|k{k}": {t: [v[0], v[1]] for t, v in s.items()}
                      for (m, k), s in scores.items()},
           "caveat": ("the clean subset is not a neutral sample; on "
                      "mapping:ipc_bns the base model scores 88.0% clean "
                      "against 64.4% contaminated. Compare only within this "
                      "table.")}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(doc, io.open(a.out, "w", encoding="utf-8"), indent=1)
    io.open(a.md, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L[4:]))
    print(f"\nwrote {a.out}\nwrote {a.md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

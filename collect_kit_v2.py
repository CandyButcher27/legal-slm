#!/usr/bin/env python3
"""
collect_kit_v2.py — merge local kit runs and colleagues' Colab runs.

    python collect_kit_v2.py
    python collect_kit_v2.py --returned returned --md KIT_RESULTS.md

WHY THIS REPLACES collect_kit.py

v1 read one result shape: the `results` block that `eval_kit_v2.py` writes on
this machine. `colab_eval.py` — the script the team actually runs — writes its
scores under `code_probe` instead. v1's loader skipped any file without a
`results` key, by `continue`, before any accounting happened. A returned run
therefore did not appear in the table, did not appear in the excluded list, and
produced no message of any kind. Tested with a file shaped exactly as
colab_eval writes one: merged 0, rejected 0.

That is the worst available failure for a collator. An excluded run is visible
and someone chases it; a silently dropped one just looks like a colleague who
never got round to it, and the natural response is to ask them to run it again.

The second fault was the reference. v1 compared every run against
`shared_eval_v3/kit_v2_items.json` (1,177 items). The shipped kit is
`shared_eval/code_probe.json` — 821 items, a seeded 60-per-task subsample plus
210 mapping items, deliberately smaller so a 7B model finishes inside a Colab
session. Every team result is scored on the smaller set BY DESIGN. Judged
against the local file they would all have been rejected as incomparable, which
is true of the two sets and useless as a report.

SO: runs are GROUPED by the item set they were scored on, never merged across
one. Each group gets its own table with its own hash in the heading. Two models
appear side by side only when they answered the same questions. Nothing is
dropped: a file that cannot be read at all is named under "Files that carried
no scores", and a run carrying no item hash is grouped as "Unidentified" rather
than assumed to belong anywhere.
"""
from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import io
import json
import os
import sys
from datetime import datetime

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_names import EXPECTED, canon, short  # noqa: E402


def file_sha(path):
    """Hash the file TEXT. The runner stamps the same way, so the two agree
    without either having to re-serialise and hope the key order matches."""
    if not os.path.exists(path):
        return None
    return hashlib.sha256(
        io.open(path, encoding="utf-8").read().encode()).hexdigest()[:16]


def read_run(p):
    """Return (key, record) for either result shape, or (None, reason).

    Shape is detected from the payload, not from where the file sits, because
    a colleague may send a file back under any name.
    """
    try:
        d = json.load(io.open(p, encoding="utf-8"))
    except Exception as e:
        return None, f"unreadable: {type(e).__name__}"
    if not isinstance(d, dict):
        return None, "not an object"
    scores = d.get("results") or d.get("code_probe")
    if not isinstance(scores, dict) or not scores:
        return None, "no results/code_probe block"
    acc = {}
    for t, v in scores.items():
        if isinstance(v, dict) and "accuracy" in v:
            acc[t] = v["accuracy"]
        elif isinstance(v, (int, float)):
            acc[t] = v
    if not acc:
        return None, "results block holds no accuracies"
    return (canon(d.get("model", "?")), int(d.get("k", 0) or 0)), {
        "path": p,
        "sha": d.get("items_sha256_16"),
        "kit": d.get("kit", "local"),
        "n_items": d.get("n_items"),
        "quantised": d.get("quantised"),
        "acc": acc,
        "scenario": d.get("scenario") or {},
        "generation": d.get("generation") or {},
        "bpb": d.get("bpb_statutes") or {},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shared-items",
                    default=os.path.join("shared_eval", "code_probe.json"),
                    help="the kit the TEAM runs; its hash names that group")
    ap.add_argument("--local-items",
                    default=os.path.join("shared_eval_v3", "kit_v2_items.json"),
                    help="the fuller item set used for runs on this machine")
    ap.add_argument("--kit-dir", default=os.path.join("data", "r1", "reports", "kit"))
    ap.add_argument("--returned", default="returned")
    ap.add_argument("--scenario-glob", default=os.path.join(
        "data", "r1", "reports", "scenario_*.json"))
    ap.add_argument("--out", default=os.path.join("data", "r1", "reports",
                                                  "kit_results.json"))
    ap.add_argument("--md", default="KIT_RESULTS.md")
    a = ap.parse_args()

    known = {}
    for label, path in (("shared_eval", a.shared_items),
                        ("local_v3", a.local_items)):
        h = file_sha(path)
        if h:
            known[h] = (label, path)
            print(f"item set {h}  {label:12s} {path}")

    paths = sorted(glob.glob(os.path.join(a.kit_dir, "*.json")))
    paths += sorted(glob.glob(os.path.join(a.returned, "**", "*.json"),
                              recursive=True))

    groups = collections.defaultdict(dict)
    problems = []
    for p in paths:
        key, rec = read_run(p)
        if key is None:
            problems.append((p, rec))
            continue
        groups[rec["sha"]][key] = rec

    print(f"\nread {sum(len(g) for g in groups.values())} run(s) "
          f"in {len(groups)} item group(s)")
    for p, why in problems:
        print(f"  SKIPPED  {os.path.basename(p)} — {why}")

    scen = {}
    for p in sorted(glob.glob(a.scenario_glob)):
        try:
            d = json.load(io.open(p, encoding="utf-8"))
        except Exception:
            continue
        scen[canon(d.get("model", "?"))] = d.get("summary", {})

    doc = {"generated": datetime.now().isoformat(timespec="seconds"),
           "item_sets": {h: {"label": l, "path": pth}
                         for h, (l, pth) in known.items()},
           "random_baseline": 0.25,
           "groups": {}, "scenario": scen,
           "unreadable": [{"file": os.path.basename(p), "why": w}
                          for p, w in problems],
           "why_grouped_not_merged": (
               "the team's kit is 821 items and the local set 1,177. Averaging "
               "across them would compare models on different questions; v1 "
               "instead dropped every team run in silence.")}

    L = ["# Kit results\n",
         f"Generated {doc['generated']} · random baseline 25%\n",
         "Models appear in the same table only when they answered the same "
         "items. Each heading names that item set.\n"]

    for shaid, runs in sorted(groups.items(),
                              key=lambda kv: (kv[0] is None, kv[0] or "")):
        label = known.get(shaid, (None,))[0]
        if shaid is None:
            head = "Unidentified — no items_sha256_16 recorded"
            note = ("These predate the stamp, or came from a modified runner. "
                    "They are NOT placed in a group, because there is no "
                    "evidence of which questions they answer.")
        elif label:
            head = f"{label} · `{shaid}`"
            note = ""
        else:
            head = f"unrecognised item set `{shaid}`"
            note = ("No file on this machine hashes to this. The runner was "
                    "modified, or the clone is not the published kit.")
        models = sorted({m for m, _ in runs},
                        key=lambda x: (not x.startswith("ours"), x))
        shots = sorted({k for _, k in runs})
        tasks = sorted({t for r in runs.values() for t in r["acc"]})
        doc["groups"][shaid or "unidentified"] = {
            "label": label, "n_runs": len(runs), "models": models,
            "by_model": {m: {f"k{k}": runs[(m, k)]["acc"]
                             for k in shots if (m, k) in runs}
                         for m in models}}
        L.append(f"\n## {head}\n")
        if note:
            L.append(f"> {note}\n")
        for k in shots:
            cols = [m for m in models if (m, k) in runs]
            if not cols:
                continue
            L.append(f"\n**k = {k}** — " + ", ".join(
                f"{short(c)} ({runs[(c, k)]['n_items'] or '?'} items)"
                for c in cols) + "\n")
            L.append("| task | " + " | ".join(short(c) for c in cols)
                     + " | margin |")
            L.append("|---" * (len(cols) + 2) + "|")
            for t in tasks:
                vals = [f"{100 * runs[(c, k)]['acc'][t]:.1f}%"
                        if t in runs[(c, k)]["acc"] else "–" for c in cols]
                ours = next((c for c in cols if c.startswith("ours")), None)
                ext = [c for c in cols if not c.startswith("ours")
                       and t in runs[(c, k)]["acc"]]
                mg = "–"
                if ours and ext and t in runs[(ours, k)]["acc"]:
                    best = max(runs[(c, k)]["acc"][t] for c in ext)
                    mg = f"{100 * (runs[(ours, k)]['acc'][t] - best):+.1f}"
                L.append(f"| {t} | " + " | ".join(vals) + f" | {mg} |")

    seen_models = {m for g in groups.values() for m, _ in g}
    missing = [m for m in EXPECTED if m not in seen_models]
    doc["not_yet_run"] = missing
    if missing:
        L.append("\n## Not yet run\n")
        L += [f"- `{m}`" for m in missing]
    if problems:
        L.append("\n## Files that carried no scores\n")
        L += [f"- `{os.path.basename(p)}` — {w}" for p, w in problems]
        L.append("\nNamed rather than skipped: v1 dropped these silently, "
                 "which reads as a colleague who never ran the model.")

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(doc, io.open(a.out, "w", encoding="utf-8"), indent=1)
    io.open(a.md, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print(f"\nwrote {a.out}\nwrote {a.md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

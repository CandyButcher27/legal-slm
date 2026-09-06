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
    # colab_eval writes TWO files per model and both land in the Drive folder.
    # The __raw one holds per-item logprobs and generations and never has a
    # results block, so a naive reader lists one "failure" for every model that
    # ran correctly -- six noise lines in a six-model report.
    if os.path.basename(p).endswith("__raw.json"):
        return None, "__RAW__"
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
    # Keyed by WHO ran it as well as what. Two colleagues may score the same
    # model -- the assignment invites swapping -- and keying on model alone
    # would let the second file evict the first from the table, reproducing in
    # the collator the very overwrite the filenames were changed to prevent.
    return (canon(d.get("model", "?")), int(d.get("k", 0) or 0),
            d.get("tag") or ""), {
        "path": p,
        "tag": d.get("tag") or "",
        "smoke": bool(d.get("smoke")),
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

    known, sizes = {}, {}
    for label, path in (("shared_eval", a.shared_items),
                        ("local_v3", a.local_items)):
        h = file_sha(path)
        if h:
            known[h] = (label, path)
            obj = json.load(io.open(path, encoding="utf-8"))
            sizes[h] = len(obj["items"] if isinstance(obj, dict)
                           and "items" in obj else obj)
            print(f"item set {h}  {label:12s} {sizes[h]:>5} items  {path}")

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
        # A --limit smoke run carries the SAME file hash as a full run, because
        # the hash identifies the item file and not how much of it was scored.
        # Two such rows would sit side by side in one table with nothing to say
        # that one answered 39 questions and the other 821. Flag it here.
        exp = sizes.get(rec["sha"])
        rec["expected_items"] = exp
        rec["partial"] = bool(exp and rec["n_items"] and rec["n_items"] < exp)
        groups[rec["sha"]][key] = rec

    raws = [p for p, w in problems if w == "__RAW__"]
    problems = [(p, w) for p, w in problems if w != "__RAW__"]
    print(f"\nread {sum(len(g) for g in groups.values())} run(s) "
          f"in {len(groups)} item group(s); "
          f"{len(raws)} raw companion file(s)")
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
           "raw_companions": len(raws),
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
        models = sorted({m for m, _, _ in runs},
                        key=lambda x: (not x.startswith("ours"), x))
        shots = sorted({k for _, k, _ in runs})
        tasks = sorted({t for r in runs.values() for t in r["acc"]})
        # how many people scored each model, so a column is labelled by runner
        # ONLY when that is the thing telling two columns apart
        n_tags = collections.Counter(m for m, _, _ in runs)
        doc["groups"][shaid or "unidentified"] = {
            "label": label, "n_runs": len(runs), "models": models,
            "by_run": {f"{m}|k{k}|{tg or '-'}": r["acc"]
                       for (m, k, tg), r in runs.items()}}
        L.append(f"\n## {head}\n")
        if note:
            L.append(f"> {note}\n")
        for k in shots:
            cols = sorted((key for key in runs if key[1] == k),
                          key=lambda key: (not key[0].startswith("ours"),
                                           key[0], key[2]))
            if not cols:
                continue

            def name(key):
                m, _, tg = key
                dup = n_tags[m] > 1 or any(
                    kk[0] == m and kk[2] != tg for kk in runs)
                return short(m) + (f" [{tg}]" if dup and tg else "")

            def label_of(key):
                r = runs[key]
                n = r["n_items"] or "?"
                if r["partial"] or r["smoke"]:
                    return f"{name(key)} (PARTIAL {n}/{r['expected_items']})"
                return f"{name(key)} ({n} items)"

            L.append(f"\n**k = {k}** — "
                     + ", ".join(label_of(c) for c in cols) + "\n")
            if any(runs[c]["partial"] or runs[c]["smoke"] for c in cols):
                L.append("> A PARTIAL row was scored with `--limit`. That is a "
                         "smoke test, not a measurement, and it is excluded "
                         "from the margin.\n")
            L.append("| task | " + " | ".join(name(c) for c in cols)
                     + " | margin |")
            L.append("|---" * (len(cols) + 2) + "|")
            for t in tasks:
                vals = [f"{100 * runs[c]['acc'][t]:.1f}%"
                        if t in runs[c]["acc"] else "–" for c in cols]
                ours = next((c for c in cols if c[0].startswith("ours")), None)
                ext = [c for c in cols if not c[0].startswith("ours")
                       and t in runs[c]["acc"]
                       and not (runs[c]["partial"] or runs[c]["smoke"])]
                mg = "–"
                if (ours and ext and t in runs[ours]["acc"]
                        and not (runs[ours]["partial"] or runs[ours]["smoke"])):
                    best = max(runs[c]["acc"][t] for c in ext)
                    mg = f"{100 * (runs[ours]['acc'][t] - best):+.1f}"
                L.append(f"| {t} | " + " | ".join(vals) + f" | {mg} |")

    seen_models = {m for g in groups.values() for m, _, _ in g}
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

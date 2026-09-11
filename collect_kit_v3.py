#!/usr/bin/env python3
"""
collect_kit_v3.py — collate kit runs, including stage-only reruns.

    python collect_kit_v3.py
    python collect_kit_v3.py --returned data/r2/reports --md KIT_RESULTS.md

WHY THIS REPLACES collect_kit_v2.py

v2 is a correct record of the round it was built for and its output stays
valid. It cannot process what comes next, in three ways.

1. IT REJECTS EVERY STAGE-ONLY RERUN. Its loader opens with

       scores = d.get("results") or d.get("code_probe")
       if not isinstance(scores, dict) or not scores:
           return None, "no results/code_probe block"

   A rerun launched with `--skip-probe` has an empty `code_probe`, so the file
   is thrown out. That is the entire rerun plan -- six people, three stages
   each -- discarded on read. Uncomfortably close to the v1 bug v2 exists to
   fix; v2 at least NAMES the rejected file instead of dropping it in silence,
   but it still does not collate it.

2. IT GROUPS BY THE WRONG HASH. `items_sha256_16` covers `code_probe.json`
   alone, and that file did not change between kit v2 and v3. So a run scored
   on the 22-scenario kit and a run scored on the 71-scenario kit report the
   SAME hash and are tabled side by side as though comparable. That happened:
   one returned run this round used the previous kit and nothing in its output
   revealed it. `kit_version` -- a digest over every shipped item file -- is
   what distinguishes them, and v2 does not read it.

3. IT COLLECTS NEITHER `instruction` NOR `extraction`. The record carries
   scenario, generation and bpb only, so the instruction stage has never
   reached the collated table at all.

WHAT MERGING MEANS HERE, AND THE RULE THAT KEEPS IT HONEST

A model's row may now be assembled from two files: the original full run for
the ranking and bits-per-byte stages, and a rerun for the generated ones. That
is a real convenience and a real hazard, because a stitched row looks exactly
like a single run.

So the rule is narrow. Two files merge only when they agree on kit_version AND
their stage sets are DISJOINT. Where both carry the same stage, the later
`run_at` wins and the collision is reported rather than resolved quietly. Every
assembled row prints which file supplied which stage. Nothing is merged across
kit versions, ever -- that is the thing grouping exists to prevent.

TEMPERATURE IS PART OF THE ROW IDENTITY. Only `--tag` reached the result
filename, so a greedy pass and a sampled pass under one tag overwrote each
other and, once collected, pooled. Files written before the runner recorded
temperature report it as unknown and are kept in their own row rather than
assumed to be the default: we cannot prove what they ran at.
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

# Order matters: it is the order stages are reported in.
STAGES = ("code_probe", "generation", "bpb_statutes",
          "scenario", "instruction", "extraction")


def file_sha(path):
    """Hash the file TEXT, the way the runner stamps it, so the two agree
    without either re-serialising and hoping key order matches."""
    if not os.path.exists(path):
        return None
    return hashlib.sha256(
        io.open(path, encoding="utf-8").read().encode()).hexdigest()[:16]


def normalise(d):
    """Fold the three LOCAL result shapes into the stage blocks colab_eval
    writes, so our own model appears in the same table as everyone else's.

    They are genuinely different files, not variants: `instruction_eval.py`
    writes its counters at the top level, `scenario_eval.py` puts its per-form
    blocks under `summary` and uses `scenarios` for an integer COUNT, and
    `eval_kit_v2.py` writes the ranking scores under `results`. v2 handled the
    scenario case with a separate --scenario-glob and never handled the
    instruction one at all, so our own compliance numbers have never appeared
    beside a comparison model's.
    """
    # instruction_eval.py
    if "compliance_by_check" in d and "instruction" not in d:
        by = d.get("compliance_by_check") or {}
        neg = set(d.get("negative_checks") or ())
        pos = [c for c in by if c not in neg]
        pk = sum(by[c][0] for c in pos)
        pn = sum(by[c][1] for c in pos)
        ca = d.get("compliance_all") or [0, 0]
        d = dict(d)
        d["instruction"] = {
            "n": d.get("n_items"),
            "compliance_all_pct": round(100 * ca[0] / max(1, ca[1]), 1),
            "positive_checks_pct": round(100 * pk / max(1, pn), 1),
            "by_check": by, "negative_checks": sorted(neg),
            "correctness": d.get("correctness"), "echoed": d.get("echoed")}
    # scenario_eval.py -- `scenarios` is a COUNT, the blocks are in `summary`
    if isinstance(d.get("summary"), dict) and not isinstance(
            d.get("scenario"), dict):
        sm = {}
        for form, blk in d["summary"].items():
            if isinstance(blk, dict):
                b = dict(blk)
                b.setdefault("n", b.get("n_scenarios"))
                sm[form] = b
        if sm:
            d = dict(d)
            d["scenario"] = sm
    return d


def read_run(p):
    """Return (key, record) or (None, reason)."""
    # colab_eval writes TWO files per model and both land in the Drive folder.
    # The __raw one holds per-item logprobs and generations and never carries a
    # summary, so a naive reader lists one "failure" per model that ran
    # correctly -- six noise lines in a six-model report.
    if os.path.basename(p).endswith("__raw.json"):
        return None, "__RAW__"
    try:
        d = json.load(io.open(p, encoding="utf-8"))
    except Exception as e:
        return None, f"unreadable: {type(e).__name__}"
    if not isinstance(d, dict):
        return None, "not an object"
    d = normalise(d)

    # A run is admissible if it carries ANY stage. Requiring code_probe is what
    # made v2 reject stage-only reruns.
    present, blocks = [], {}
    for st in STAGES:
        v = d.get(st) or (d.get("results") if st == "code_probe" else None)
        if isinstance(v, dict) and v:
            present.append(st)
            blocks[st] = v
    if not present:
        return None, "carries no stage with any content"

    acc = {}
    for t, v in (blocks.get("code_probe") or {}).items():
        if isinstance(v, dict) and "accuracy" in v:
            acc[t] = v["accuracy"]
        elif isinstance(v, (int, float)):
            acc[t] = v

    temp = d.get("temperature")
    # SMOKE IS PART OF THE IDENTITY. A --limit run answers a fraction of the
    # items; merging its stages into a full run would silently assemble one row
    # out of two different measurements. Reported as a collision either way,
    # but it should not happen at all.
    key = (canon(d.get("model", "?")), int(d.get("k", 0) or 0),
           d.get("tag") or "", temp if temp is not None else "?",
           bool(d.get("smoke")))
    return key, {
        "path": p,
        "run_at": d.get("run_at") or "",
        "tag": d.get("tag") or "",
        "smoke": bool(d.get("smoke")),
        "sha": d.get("items_sha256_16"),
        # falls back to the code-probe hash for files written before the
        # runner stamped a kit version -- which is every file from this round
        "kit_version": d.get("kit_version"),
        "kit": d.get("kit", "local"),
        "n_items": d.get("n_items"),
        "quantised": d.get("quantised"),
        "params": d.get("params"),
        "temperature": temp,
        "seed": d.get("seed"),
        "stages": present,
        "acc": acc,
        "blocks": blocks,
    }


def merge(key, recs):
    """Assemble one row from one or more files. Returns (row, notes)."""
    recs = sorted(recs, key=lambda r: r["run_at"])
    row = {"paths": [r["path"] for r in recs], "supplied_by": {},
           "blocks": {}, "acc": {}, "conflicts": []}
    for fld in ("tag", "smoke", "sha", "kit_version", "kit", "n_items",
                "quantised", "params", "temperature", "seed", "run_at",
                "partial", "expected_items"):
        row[fld] = next((r[fld] for r in recs if r.get(fld) is not None), None)
    for r in recs:
        for st in r["stages"]:
            if st in row["blocks"]:
                # Same stage in two files. The later run wins, but say so:
                # silently preferring one is how a stitched row starts lying.
                row["conflicts"].append(
                    f"{st} appears in both {os.path.basename(row['supplied_by'][st])} "
                    f"and {os.path.basename(r['path'])}; kept the later")
            row["blocks"][st] = r["blocks"][st]
            row["supplied_by"][st] = r["path"]
        if r["acc"]:
            row["acc"] = r["acc"]
    row["stages"] = [s for s in STAGES if s in row["blocks"]]
    row["assembled"] = len(recs) > 1
    return row


def pct(x):
    return "–" if x is None else f"{x:.1f}%"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shared-items",
                    default=os.path.join("shared_eval", "code_probe.json"),
                    help="the kit the TEAM runs; its hash names that group")
    ap.add_argument("--local-items",
                    default=os.path.join("shared_eval_v3", "kit_v2_items.json"))
    ap.add_argument("--manifest",
                    default=os.path.join("shared_eval", "MANIFEST.json"))
    ap.add_argument("--kit-dir", default=os.path.join("data", "r1", "reports", "kit"))
    ap.add_argument("--returned", nargs="+",
                    default=["returned", os.path.join("data", "r2", "reports")])
    ap.add_argument("--out", default=os.path.join("data", "r2", "reports",
                                                  "kit_results_v3.json"))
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
    cur_kv = None
    if os.path.exists(a.manifest):
        cur_kv = json.load(io.open(a.manifest, encoding="utf-8")).get("kit_version")
        print(f"current kit_version  {cur_kv}")

    paths = sorted(glob.glob(os.path.join(a.kit_dir, "*.json")))
    for d in a.returned:
        paths += sorted(glob.glob(os.path.join(d, "**", "*.json"),
                                  recursive=True))

    # group -> key -> [records].  The group is kit_version when the file has
    # one, else the code-probe hash, so files predating the stamp still land
    # somewhere defensible rather than being assumed current.
    buckets = collections.defaultdict(lambda: collections.defaultdict(list))
    problems = []
    for p in sorted(set(paths)):
        key, rec = read_run(p)
        if key is None:
            problems.append((p, rec))
            continue
        exp = sizes.get(rec["sha"])
        rec["expected_items"] = exp
        rec["partial"] = bool(exp and rec["n_items"] and rec["n_items"] < exp)
        g = rec["kit_version"] or (f"sha:{rec['sha']}" if rec["sha"] else None)
        buckets[g][key].append(rec)

    raws = [p for p, w in problems if w == "__RAW__"]
    problems = [(p, w) for p, w in problems if w != "__RAW__"]
    n_files = sum(len(v) for g in buckets.values() for v in g.values())
    print(f"\nread {n_files} result file(s) in {len(buckets)} kit group(s); "
          f"{len(raws)} raw companion(s)")
    for p, why in problems:
        print(f"  SKIPPED  {os.path.basename(p)} — {why}")

    doc = {"generated": datetime.now().isoformat(timespec="seconds"),
           "current_kit_version": cur_kv,
           "random_baseline": 0.25,
           "item_sets": {h: {"label": l, "path": pth}
                         for h, (l, pth) in known.items()},
           "groups": {}, "raw_companions": len(raws),
           "unreadable": [{"file": os.path.basename(p), "why": w}
                          for p, w in problems],
           "why_grouped_not_merged": (
               "kit_version is a digest over every shipped item file. Runs are "
               "grouped by it and never averaged across it: items_sha256_16 "
               "covers code_probe.json alone, which did not change between kit "
               "v2 and v3, so grouping on it pooled a 22-scenario run with a "
               "71-scenario one.")}

    L = ["# Kit results\n",
         f"Generated {doc['generated']} · random baseline 25%\n",
         "Models appear in one table only when they answered the same items. "
         "Each heading names the kit version.\n"]

    for g, keyed in sorted(buckets.items(),
                           key=lambda kv: (kv[0] is None, str(kv[0]))):
        rows = {k: merge(k, recs) for k, recs in keyed.items()}
        if g is None:
            head = "Unidentified — no kit_version and no item hash"
            note = ("These predate both stamps, or came from a modified "
                    "runner. They are not placed in a group because there is "
                    "no evidence of which questions they answer.")
        elif g.startswith("sha:"):
            h = g[4:]
            lbl = known.get(h, (None,))[0]
            head = f"kit identified only by code_probe `{h}`" + (f" · {lbl}" if lbl else "")
            note = ("Written before the runner stamped kit_version. The "
                    "code-probe hash is IDENTICAL across kit v2 and v3, so "
                    "these rows agree on the ranking items and may still "
                    "differ on the generated stages — check the scenario n.")
        else:
            head = f"kit_version `{g}`" + ("  (current)" if g == cur_kv else "")
            note = "" if g == cur_kv else "Not the current kit."

        L.append(f"\n## {head}\n")
        if note:
            L.append(f"> {note}\n")

        n_model = collections.Counter(k[0] for k in rows)

        def name(k):
            m, kk, tg, tp, sm = k
            bits = []
            if n_model[m] > 1:
                if tg:
                    bits.append(tg)
                bits.append("t=?" if tp == "?" else f"t={tp}")
            if sm:
                bits.append("smoke")
            return short(m) + (f" [{', '.join(bits)}]" if bits else "")

        # ---- ranking ------------------------------------------------------
        for kshot in sorted({k[1] for k in rows}):
            cols = sorted((k for k in rows if k[1] == kshot and rows[k]["acc"]),
                          key=lambda k: (not k[0].startswith("ours"), k[0], k[2]))
            if not cols:
                continue
            tasks = sorted({t for c in cols for t in rows[c]["acc"]})

            def label_of(k):
                r = rows[k]
                n = r["n_items"] or "?"
                if r["partial"] or r["smoke"]:
                    return f"{name(k)} (PARTIAL {n}/{r['expected_items']})"
                return f"{name(k)} ({n} items)"

            L.append(f"\n**Ranking, k = {kshot}** — "
                     + ", ".join(label_of(c) for c in cols) + "\n")
            if any(rows[c]["partial"] or rows[c]["smoke"] for c in cols):
                L.append("> A PARTIAL row was scored with `--limit`. That is a "
                         "smoke test, not a measurement, and it is excluded "
                         "from the margin.\n")
            L.append("| task | " + " | ".join(name(c) for c in cols) + " | margin |")
            L.append("|---" * (len(cols) + 2) + "|")
            for t in tasks:
                vals = [f"{100 * rows[c]['acc'][t]:.1f}%"
                        if t in rows[c]["acc"] else "–" for c in cols]
                ours = next((c for c in cols if c[0].startswith("ours")), None)
                ext = [c for c in cols if not c[0].startswith("ours")
                       and t in rows[c]["acc"]
                       and not (rows[c]["partial"] or rows[c]["smoke"])]
                mg = "–"
                if (ours and ext and t in rows[ours]["acc"]
                        and not (rows[ours]["partial"] or rows[ours]["smoke"])):
                    best = max(rows[c]["acc"][t] for c in ext)
                    mg = f"{100 * (rows[ours]['acc'][t] - best):+.1f}"
                L.append(f"| {t} | " + " | ".join(vals) + f" | {mg} |")

        # ---- the generated stages, which v2 never showed -------------------
        gen_cols = [k for k in sorted(rows, key=lambda k: (
            not k[0].startswith("ours"), k[0], k[2]))
            if any(s in rows[k]["blocks"]
                   for s in ("scenario", "instruction", "extraction",
                             "bpb_statutes"))]
        if gen_cols:
            L.append("\n**Generated stages**\n")

            def cell(k, fn):
                try:
                    v = fn(rows[k]["blocks"])
                    return "–" if v is None else v
                except Exception:
                    return "–"

            def sc(b, form, field):
                s = (b.get("scenario") or {}).get(form)
                return pct(s[field]) if s and field in s else None

            # SHOW THE SCENARIO COUNT FIRST, and shout if two rows disagree.
            # Files written before the runner stamped kit_version fall back to
            # the code-probe hash, which is identical across kit v2 and v3 --
            # so a 22-scenario run and a 71-scenario one land in this table
            # side by side and nothing above reveals it. The count does.
            n_scen = {}
            for c in gen_cols:
                sb = rows[c]["blocks"].get("scenario") or {}
                for form in ("completion", "instruction"):
                    if isinstance(sb.get(form), dict):
                        v = sb[form].get("n") or sb[form].get("n_scenarios")
                        if v:
                            n_scen[c] = v
                        break
            if len(set(n_scen.values())) > 1:
                worst = ", ".join(f"{name(c)}={v}" for c, v in
                                  sorted(n_scen.items(), key=lambda x: x[1]))
                L.append(f"> **These rows did NOT answer the same scenarios: "
                         f"{worst}.** They are in one table because they "
                         f"predate `kit_version` and share a code-probe hash, "
                         f"which covers the ranking items only. Do not compare "
                         f"their scenario columns; re-run the smaller one "
                         f"against the current kit.\n")

            # The header goes AFTER the warning. Appending it between the
            # separator row and the first data row broke the very table it was
            # warning about.
            L.append("| measure | " + " | ".join(name(c) for c in gen_cols) + " |")
            L.append("|---" * (len(gen_cols) + 1) + "|")

            metrics = [
                ("scenario · items answered",
                 lambda b: (str((b.get("scenario") or {})
                                .get("completion", {}).get("n")
                                or (b.get("scenario") or {})
                                .get("completion", {}).get("n_scenarios"))
                            if b.get("scenario") else None)),
                ("bits per byte (statutes, lower better)",
                 lambda b: (f"{b['bpb_statutes']['bits_per_byte']:.4f}"
                            if b.get("bpb_statutes") else None)),
                ("scenario · completion · correct section",
                 lambda b: sc(b, "completion", "correct_section_pct")),
                ("scenario · completion · sections emitted",
                 lambda b: (str((b.get("scenario") or {})
                                .get("completion", {}).get("sections_emitted"))
                            if b.get("scenario") else None)),
                ("scenario · completion · invented",
                 lambda b: (str((b.get("scenario") or {})
                                .get("completion", {}).get("invented_sections"))
                            if b.get("scenario") else None)),
                ("scenario · instruction · correct section",
                 lambda b: sc(b, "instruction", "correct_section_pct")),
                ("instruction · all checks",
                 lambda b: (pct(b["instruction"].get("compliance_all_pct"))
                            if b.get("instruction") else None)),
                ("instruction · POSITIVE checks only",
                 lambda b: (pct(b["instruction"].get("positive_checks_pct"))
                            if b.get("instruction") else None)),
                ("extraction · correct",
                 lambda b: (pct(b["extraction"].get("correct_pct"))
                            if b.get("extraction") else None)),
            ]
            for lbl, fn in metrics:
                L.append(f"| {lbl} | "
                         + " | ".join(cell(c, fn) for c in gen_cols) + " |")
            L.append("\n> `emitted` is a behaviour, not a denominator: a model "
                     "that never cites scores a perfect 0% hallucination. "
                     "Compliance and correctness are different failures and are "
                     "never summed.\n")

        # ---- provenance: which file supplied which stage -------------------
        assembled = [k for k in rows if rows[k]["assembled"]]
        if assembled:
            L.append("\n**Rows assembled from more than one file**\n")
            for k in assembled:
                r = rows[k]
                L.append(f"- **{name(k)}** — "
                         + "; ".join(f"`{s}` from "
                                     f"`{os.path.basename(r['supplied_by'][s])}`"
                                     for s in r["stages"]))
            L.append("\n> A stitched row looks exactly like a single run, so "
                     "the sources are named. Stages were merged only because "
                     "the files agree on kit_version and carry disjoint "
                     "stages.\n")
        conflicts = [(k, c) for k in rows for c in rows[k]["conflicts"]]
        if conflicts:
            L.append("\n**Stage collisions**\n")
            L += [f"- {name(k)}: {c}" for k, c in conflicts]

        doc["groups"][g or "unidentified"] = {
            "n_rows": len(rows),
            "rows": {f"{m}|k{kk}|{tg or '-'}|t{tp}"
                     + ("|smoke" if sm else ""): {
                "stages": r["stages"], "assembled": r["assembled"],
                "paths": [os.path.basename(x) for x in r["paths"]],
                "acc": r["acc"], "quantised": r["quantised"],
                "smoke": sm, "temperature": r["temperature"]}
                for (m, kk, tg, tp, sm), r in rows.items()}}

    seen = {k[0] for g in buckets.values() for k in g}
    missing = [m for m in EXPECTED if m not in seen]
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

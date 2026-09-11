#!/usr/bin/env python3
"""
kit_stamp.py — say which items a local run scored, and whether they are the
               shipped ones.

`colab_eval.py` stamps every result with `items_sha256_16` and `kit_version`,
so a returned run can be placed in the right group and compared with the right
models. The local runners -- `scenario_eval.py` and `instruction_eval.py` --
stamped neither, with two consequences:

  - their results land in collect_kit_v3's "Unidentified" group, so OUR model
    never appears beside a comparison model's on the generated stages;
  - two versions of the same local run (instr_base.json from the previous
    instruction items, instr_base_v2.json from the current ones) look like one
    run and collide. The collision is reported rather than resolved silently,
    which is safe, but the report is the wrong place to learn it.

WHY KIT MEMBERSHIP IS PROVED BY CONTENT, NOT BY BYTES

The obvious test -- does the local file hash equal the kit file's hash -- fails
for a reason that is not a bug. `export_shared_eval.py` WRAPS the scenario rows
before shipping them: the kit's `scenarios.json` is a dict carrying the two
prompt templates, a `source` field and the items, while the local file is the
bare list of rows that `build_scenarios.py` wrote. Same scenarios, different
bytes, so a byte comparison would report a mismatch on files that agree
perfectly.

So `kit_version` is stamped only when the CONTENT matches, compared the way
each kind is actually shaped, and left null otherwise. A null is honest: it
says we could not prove these are the shipped items, which is different from
proving they are not.

    items_file         what was scored, as a path
    items_sha256_16    the file TEXT hashed, the same convention colab_eval
                       uses, so the two are comparable without either side
                       re-serialising and hoping key order agrees
    kit_version        the manifest digest, when membership is proved
    matches_kit        why, or why not, in one word
"""
from __future__ import annotations

import hashlib
import io
import json
import os

MANIFEST = os.path.join("shared_eval", "MANIFEST.json")


def sha_text(path):
    """Hash the file TEXT. colab_eval stamps items_sha256_16 the same way."""
    if not path or not os.path.exists(path):
        return None
    return hashlib.sha256(
        io.open(path, encoding="utf-8").read().encode()).hexdigest()[:16]


def sha_obj(obj):
    """Hash the PARSED object, the way export_shared_eval fills MANIFEST."""
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()[:16]


def _scenario_rows(obj):
    """Both shapes reduced to comparable tuples.

    The kit ships {templates, source, items:[{facts, expect_ipc, expect_bns,
    expect_punishment}]}; build_scenarios writes [[facts, ipc, bns, [words]]].
    """
    if isinstance(obj, dict) and isinstance(obj.get("items"), list):
        return [(str(i.get("facts", "")).strip(), str(i.get("expect_ipc", "")),
                 str(i.get("expect_bns", "")),
                 tuple(i.get("expect_punishment") or ()))
                for i in obj["items"]]
    if isinstance(obj, list):
        out = []
        for r in obj:
            r = list(r)
            if len(r) >= 4:
                out.append((str(r[0]).strip(), str(r[1]), str(r[2]),
                            tuple(r[3] or ())))
        return out
    return []


def stamp(items_path, kind, shared="shared_eval"):
    """kind is 'scenarios', 'instructions' or 'extraction'."""
    out = {"items_file": items_path,
           "items_sha256_16": sha_text(items_path),
           "kit_version": None, "matches_kit": "unchecked"}
    man_path = os.path.join(shared, "MANIFEST.json")
    kit_path = os.path.join(shared, f"{kind}.json")
    if not (items_path and os.path.exists(items_path)):
        out["matches_kit"] = "no local items file"
        return out
    if not (os.path.exists(man_path) and os.path.exists(kit_path)):
        out["matches_kit"] = "no kit on this machine"
        return out
    try:
        man = json.load(io.open(man_path, encoding="utf-8"))
        local = json.load(io.open(items_path, encoding="utf-8"))
        kit = json.load(io.open(kit_path, encoding="utf-8"))
    except Exception as e:
        out["matches_kit"] = f"unreadable: {type(e).__name__}"
        return out

    if kind == "scenarios":
        same = _scenario_rows(local) == _scenario_rows(kit)
    else:
        # instructions and extraction ship as the same list the builder wrote
        same = sha_obj(local) == sha_obj(kit)

    if same:
        out["kit_version"] = man.get("kit_version")
        out["matches_kit"] = "yes"
    else:
        n_l = len(local.get("items", local) if isinstance(local, dict) else local)
        n_k = len(kit.get("items", kit) if isinstance(kit, dict) else kit)
        out["matches_kit"] = (f"no ({n_l} local items vs {n_k} shipped)"
                              if n_l != n_k else "no (same count, different items)")
    return out


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    for kind, path in (("scenarios", os.path.join("data", "r2",
                                                  "scenarios_v2.json")),
                       ("instructions", os.path.join("data", "r2", "eval",
                                                     "instructions.json")),
                       ("extraction", os.path.join("data", "r2", "eval",
                                                   "extraction.json"))):
        s = stamp(path, kind)
        print(f"  {kind:13s} {s['matches_kit']:<34s} "
              f"kit_version={s['kit_version']}  sha={s['items_sha256_16']}")

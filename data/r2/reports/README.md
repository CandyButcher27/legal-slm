# data/r2/reports — layout

Reorganised 2026-09-11, when kit v3 shipped and the returned files had to stop
being one flat pile.

    returned/pre-kitversion/   colleagues' Colab runs from BEFORE the runner
                               stamped kit_version
    returned/<kit_version>/    everything returned from now on, one directory
                               per kit, e.g. returned/e6ed08ff3bb7/
    local/                     runs produced on this machine by eval_kit_v2,
                               scenario_eval and instruction_eval
    archive/                   the original Drive download, kept as received
    kit/                       eval_kit_v2 output on the shipped kit
    *.json at the top level    Stage C chain outputs (scen_base_t08_s*.json,
                               extraction_base.json, verify_*.json)

`collect_kit_v3.py` globs `**/*.json` recursively, so nesting changes nothing
about what it finds. The directories are for people.

## These files are NOT superseded, and must not be deleted

It is tempting to read "old run" as "throw away". Most of each file stays
valid and will be half of that model's row in the final table.

`code_probe.json` is byte-identical between kit v2 and v3 and the ranking task
does not sample, so the 821-item scores are unaffected by the v3 scoring fixes.
Bits-per-byte is teacher-forced on an unchanged slice and is likewise
unaffected. Only the GENERATED stages -- scenario, instruction, extraction --
need re-running, and `collect_kit_v3.py` assembles one row from the old file
and the rerun, naming which file supplied which stage.

Delete these and the ranking half has to be re-measured for no reason.

## What the two pre-kitversion runs actually scored

They are NOT the same kit as each other, which is the whole reason
`kit_version` now exists:

    AdaptLLM/law-LLM        71 scenarios, 78 instruction items (the earlier
                            set, sha 41c3dfae), no extraction stage
    pythia-legal-llm-v4     22 scenarios, NO instruction stage at all

Both report `items_sha256_16 = e69a00f1663ffd7a`, because that hash covers
`code_probe.json` alone and that file did not change. Nothing in either output
reveals the difference; `collect_kit_v3` catches it by comparing the scenario
counts within the group and shouting above the table.

pythia therefore needs a FULL re-run rather than the three-stage one, since its
instruction stage never ran.

## Naming for returned files

Keep `colab_eval`'s own stem -- `<model>__<tag>.json` plus the `__raw.json`
companion -- and put the file in the directory for the kit it was scored
against. The stem carries who ran it; the directory carries what they ran.

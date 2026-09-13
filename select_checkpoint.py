#!/usr/bin/env python3
"""Score every slot-2 checkpoint and name the one to release.

WHY THIS EXISTS, AND WHY IT IS WRITTEN BEFORE THE RUN ENDS
----------------------------------------------------------
Round 1 shipped `final.pt` while `predecay.pt` -- already on disk, already
saved -- was 8 points better on outcome prediction. The schedule chose the
release, not a measurement. This run produces a series instead:

    r2_predecay.pt          LR at peak, decay not begun
    r2_bf16_stepNNNNNN.pt   3-4 points across the decay (--snap-decay)
    r2_final.pt             fully decayed, LR at floor

and the release is whichever scores best. The window for that is ~45 minutes
between the run ending and the slot closing, so the script has to exist and
have been read before then; improvising a scoring loop at 15:45 is how the
window gets spent.

WHAT IT SCORES ON, AND WHY NOT LOSS
-----------------------------------
Round 1 improved bits-per-byte on all four slices while a downstream task lost
8 points. Compression and usefulness are different measurements, so selection
runs on downstream tasks only:

    extraction    90 items, correctness PAIRED against the base (McNemar)
    scenario      71 items at t=0: correct section, invented sections, collapse

Invention rate is not a tiebreak, it is a gate. The base emits 5 invented
sections in 173 (2.9%); a checkpoint materially above that is fabricating
provisions, which for a legal model is the failure that matters most -- and
A_lora scored +16.7 on instruction compliance while emitting court boilerplate
for 60 of 71 scenarios. An aggregate score hides exactly that.

    python select_checkpoint.py --ckpt-dir $WORK/ckpt --work $WORK
"""
import argparse, glob, io, json, os, re, subprocess, sys
from math import comb

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Pre-registered, measured on model_bf16.pt before any slot-2 checkpoint
# existed. A baseline chosen after seeing the candidates is not a baseline.
# RE-BASELINED after the echo defect. 52 of the 90 items contain their own
# expected phrase in the prompt, so a model that restates the question scored
# correct knowing nothing. correctness() now strips the echo first; the base
# falls 25 -> 20 and every slot-2 candidate falls further, because they echoed
# more. The old 25 would make every comparison against it look worse than it is.
BASE_EXTR_CORRECT = 20          # of 90  = 22.2%, echo-stripped
BASE_SCEN_SECTION = 18          # of 71  = 25.4%
BASE_INVENT_RATE = 2.9          # percent of emitted sections
COLLAPSE_MARK = "JUDICATURE AT MADRAS"


def mcnemar(base, cand, key):
    """Exact two-sided McNemar on the items both runs scored.

    Paired, because the 64 items both models fail and the 7 both get right
    carry no information about which is better. On this project the unpaired
    z said 'not significant' where the paired test gave p = 0.0004.
    """
    ks = sorted(set(base) & set(cand))
    lost = sum(1 for i in ks if base[i].get(key) and not cand[i].get(key))
    gain = sum(1 for i in ks if cand[i].get(key) and not base[i].get(key))
    n = lost + gain
    if not n:
        return lost, gain, 1.0
    p = sum(comb(n, i) for i in range(0, min(lost, gain) + 1)) / 2 ** n * 2
    return lost, gain, min(1.0, p)


def rows(path, key="items"):
    d = json.load(io.open(path, encoding="utf-8"))
    r = d.get(key) or d.get("scenarios") or []
    return d, r


def run(cmd):
    print("    $ " + " ".join(os.path.basename(c) if c.endswith(".py") else c
                              for c in cmd[:4]) + " ...", flush=True)
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode:
        print(p.stdout[-1500:]); print(p.stderr[-1500:])
    return p.returncode == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--work", required=True, help="holds shards/ for the tokenizer")
    ap.add_argument("--repo", default=".", help="where the eval scripts live")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--base-extr", default=None,
                    help="per-item base extraction report, for the paired test")
    ap.add_argument("--base-scen", default=None)
    ap.add_argument("--push-to", default="legalslm/legal-slm-336m",
                    help="Hub repo to push each report to AS IT IS WRITTEN. "
                         "Colab has recycled three times during this project "
                         "and taken every per-item report with it; aggregates "
                         "survive in a transcript, the pairing does not, and "
                         "the pairing is what decides between candidates. "
                         "Empty string disables.")
    ap.add_argument("--skip-eval", action="store_true",
                    help="score reports that already exist, run nothing")
    a = ap.parse_args()

    # FAIL FAST ON THE DEVICE. Without this the loop runs every candidate,
    # every eval fails identically on "Torch not compiled with CUDA enabled",
    # and ten tracebacks bury the one line that matters. Colab hands out CPU
    # runtimes without warning, so this is not a hypothetical.
    if a.device.startswith("cuda") and not a.skip_eval:
        try:
            import torch
            if not torch.cuda.is_available():
                raise SystemExit(
                    "\n  --device cuda requested but torch reports no CUDA."
                    "\n  On Colab: Runtime -> Change runtime type -> T4 GPU."
                    "\n  Or pass --device cpu, but five checkpoints over 90+71"
                    "\n  items takes hours there rather than ~20 minutes.\n")
            print("  device: %s\n" % torch.cuda.get_device_name(0))
        except ImportError:
            raise SystemExit("torch not installed")

    out = a.out_dir or os.path.join(a.work, "select")
    os.makedirs(out, exist_ok=True)
    tok = os.path.join(a.work, "shards", "bpe_32768_v2.json")

    # predecay first, snapshots in step order, final last -- the LR axis
    cands = []
    p = os.path.join(a.ckpt_dir, "r2_predecay.pt")
    if os.path.exists(p):
        cands.append(("predecay", p))
    for f in sorted(glob.glob(os.path.join(a.ckpt_dir, "r2_bf16_step*.pt"))):
        cands.append((re.search(r"step(\d+)", f).group(0), f))
    p = os.path.join(a.ckpt_dir, "r2_final.pt")
    if os.path.exists(p):
        cands.append(("final", p))
    if not cands:
        raise SystemExit("no r2_* checkpoints in " + a.ckpt_dir)
    print("\n  %d candidates\n" % len(cands))

    for name, path in cands:
        ex = os.path.join(out, "extr_%s.json" % name)
        sc = os.path.join(out, "scen_%s.json" % name)
        if a.skip_eval:
            continue
        print("  %s" % name, flush=True)
        if not os.path.exists(ex):
            run([sys.executable, os.path.join(a.repo, "instruction_eval.py"),
                 "--items", os.path.join(a.repo, "data/r2/eval/extraction.json"),
                 "--ckpt", path, "--tokenizer", tok,
                 "--device", a.device, "--out", ex])
        if not os.path.exists(sc):
            run([sys.executable, os.path.join(a.repo, "scenario_eval.py"),
                 "--scenarios", os.path.join(a.repo, "data/r2/scenarios_v2.json"),
                 "--ckpt", path, "--device", a.device, "--form", "completion",
                 "--temperature", "0", "--out", sc])
        # PUSH AFTER EACH CANDIDATE, not at the end. A runtime that dies on
        # candidate four should cost candidate four, not all of them.
        if a.push_to:
            for f in (ex, sc):
                if os.path.exists(f):
                    try:
                        from huggingface_hub import HfApi
                        HfApi().upload_file(
                            path_or_fileobj=f,
                            path_in_repo="reports/select/" + os.path.basename(f),
                            repo_id=a.push_to)
                    except Exception as e:
                        print("      [push failed] %s: %s"
                              % (type(e).__name__, str(e)[:110]), flush=True)

    base_ex = base_sc = None
    if a.base_extr and os.path.exists(a.base_extr):
        _, r = rows(a.base_extr)
        base_ex = {x.get("id", i): x for i, x in enumerate(r)}
    if a.base_scen and os.path.exists(a.base_scen):
        _, r = rows(a.base_scen)
        base_sc = {x["n"]: x for x in r}

    print("\n  %-14s %9s %10s | %9s %9s %9s" %
          ("checkpoint", "extr", "McNemar", "scen sec", "invent", "collapse"))
    print("  %-14s %4d/%-4d %10s | %4d/%-4d %8.1f%% %9s" %
          ("BASE", BASE_EXTR_CORRECT, 90, "-", BASE_SCEN_SECTION, 71,
           BASE_INVENT_RATE, "1/71"))

    table = []
    for name, _ in cands:
        ex = os.path.join(out, "extr_%s.json" % name)
        sc = os.path.join(out, "scen_%s.json" % name)
        if not (os.path.exists(ex) and os.path.exists(sc)):
            print("  %-14s (reports missing)" % name)
            continue
        _, exr = rows(ex)
        cand_ex = {x.get("id", i): x for i, x in enumerate(exr)}
        cor = sum(1 for x in exr if x.get("correct"))
        pstr = "-"
        if base_ex:
            lost, gain, p = mcnemar(base_ex, cand_ex, "correct")
            pstr = "%.3g" % p
        _, scr = rows(sc)
        em = sum(x.get("sections_emitted") or 0 for x in scr)
        rl = sum(x.get("sections_real") or 0 for x in scr)
        cs = sum(1 for x in scr if x.get("correct_section"))
        col = sum(1 for x in scr if COLLAPSE_MARK in (x.get("output") or ""))
        inv = 100.0 * (em - rl) / max(1, em)
        table.append({"name": name, "extr": cor, "scen": cs,
                      "invent": inv, "collapse": col, "p": pstr})
        print("  %-14s %4d/%-4d %10s | %4d/%-4d %8.1f%% %6d/%-3d"
              % (name, cor, len(exr), pstr, cs, len(scr), inv, col, len(scr)))

    # ------------------------------------------------------------ the rule
    # Fixed before the numbers existed. Invention is a GATE, not a tiebreak.
    print("\n  RULE: highest extraction correctness among checkpoints whose")
    print("        invention rate is <= 2x the base's 2.9% and whose collapse")
    print("        count is <= 2/71. Scenario section breaks ties.\n")
    ok = [t for t in table if t["invent"] <= 2 * BASE_INVENT_RATE
          and t["collapse"] <= 2]
    if not ok:
        print("  NO CANDIDATE PASSES THE GATE.")
        print("  Release the Round 1 checkpoint and report slot 2 as a null"
              " result;\n  a model that fabricates citations is not shippable"
              " whatever it scores.")
    else:
        best = sorted(ok, key=lambda t: (-t["extr"], -t["scen"]))[0]
        print("  RELEASE: %s   (extraction %d/90, scenario %d/71, invention %.1f%%)"
              % (best["name"], best["extr"], best["scen"], best["invent"]))
        print("\n  push it with:")
        print("    hf upload legalslm/legal-slm-336m <path> r2_release.pt")
    json.dump(table, io.open(os.path.join(out, "selection.json"), "w",
                             encoding="utf-8"), indent=1)
    print("\n  wrote %s\n" % os.path.join(out, "selection.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

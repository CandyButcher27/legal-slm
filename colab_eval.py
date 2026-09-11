#!/usr/bin/env python3
"""
colab_eval.py — score one model on the shared legal probes. Runs on Colab.

    !git clone https://github.com/CandyButcher27/legal-slm.git && cd legal-slm
    !pip -q install transformers accelerate bitsandbytes
    !python colab_eval.py --model Equall/Saul-7B-Base --load-4bit

Everything it needs is in `shared_eval/`, which contains no gated text. You do
NOT need our model or our held-out corpus. Bits-per-byte is deliberately absent:
it requires the exact held-out documents, which are gated NyayaAnumana and
IL-TUR text, so that measurement stays on our GPU window.

THREE THINGS TO KNOW BEFORE READING YOUR NUMBERS.

1. The items are FROZEN. Distractors were sampled once with seed 20260905 and
   committed. Do not regenerate them: if two of us score different items the
   numbers are not comparable and nothing in the output would reveal it. The
   runner verifies the file hashes against MANIFEST.json and refuses to run on
   a mismatch.

2. These are BASE models with no instruction tuning, so every item is a
   completion or a ranking, never a question. "What is BNS section 103?" would
   measure the absence of an SFT stage rather than legal knowledge.

3. On citations, read the PAIR, not the rate. A model that never cites scores a
   perfect 0% hallucination. `emitted` is a behaviour, not a denominator.

Output lands in `results/<model>.json` plus every raw generation, so the run is
auditable rather than a set of numbers to take on trust.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import collections
import random
import re
import socket
import sys
from datetime import datetime

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

SHARED = "shared_eval"
CITE_PATTERNS = [
    (re.compile(r"[Ss]ection\s+(\d+[A-Z]{0,2})\s+(?:of\s+the\s+)?"
                r"(Indian Penal Code|IPC)\b"), "IPC"),
    (re.compile(r"[Ss]ection\s+(\d+[A-Z]{0,2})\s+(?:of\s+the\s+)?"
                r"(Bharatiya Nyaya Sanhita|BNS)\b"), "BNS"),
    (re.compile(r"\b(?:u/s|under\s+[Ss]ection)\s+(\d+[A-Z]{0,2})\s*,?\s*"
                r"(IPC|BNS)\b"), None),
]
ANY_SECTION = re.compile(r"[Ss]ection\s+(\d+[A-Z]{0,2})\s+of\s+the\s+"
                         r"([A-Z][A-Za-z\s,\-\(\)]{6,60}?Act,?\s*\d{4})")


def sha(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()[:16]


def load_shared(d):
    man = json.load(io.open(os.path.join(d, "MANIFEST.json"), encoding="utf-8"))
    # hash the file TEXT, not the parsed object: this is the identity the
    # collator matches on, and it must be computable by anyone holding the
    # clone without re-serialising and hoping the key order agrees.
    _raw = io.open(os.path.join(d, "code_probe.json"), encoding="utf-8").read()
    items_sha = hashlib.sha256(_raw.encode()).hexdigest()[:16]
    items = json.loads(_raw)
    sc_path = os.path.join(d, "scenarios.json")
    scen = (json.load(io.open(sc_path, encoding="utf-8"))
            if os.path.exists(sc_path) else None)
    ip = os.path.join(d, "instructions.json")
    instr = (json.load(io.open(ip, encoding="utf-8"))
             if os.path.exists(ip) else None)
    # The extraction items ask for a VALUE ("maximum term under s.149?" ->
    # "life") rather than asking the model to recognise a sentencing clause it
    # has read. They shipped in the kit but nothing ran them.
    xp = os.path.join(d, "extraction.json")
    extr = (json.load(io.open(xp, encoding="utf-8"))
            if os.path.exists(xp) else None)
    ci_path = os.path.join(d, "case_index.json")
    cases = (json.load(io.open(ci_path, encoding="utf-8"))
             if os.path.exists(ci_path) else None)
    bpb_path = os.path.join(d, "bpb_statutes.json")
    bpb = (json.load(io.open(bpb_path, encoding="utf-8"))
           if os.path.exists(bpb_path) else None)
    gen = json.load(io.open(os.path.join(d, "generation.json"), encoding="utf-8"))
    idx = json.load(io.open(os.path.join(d, "citation_index.json"), encoding="utf-8"))
    # a silently edited item set produces numbers nobody can compare
    for name, obj in (("code_probe.json", items), ("generation.json", gen),
                      ("citation_index.json", idx)):
        want = man["files"][name]["sha256_16"]
        got = sha(obj)
        if want != got:
            sys.exit(f"{name} does not match MANIFEST ({got} != {want}). "
                     f"Re-clone; do not regenerate the items.")
    if bpb is not None and "bpb_statutes.json" in man["files"]:
        want = man["files"]["bpb_statutes.json"]["sha256_16"]
        if sha(bpb) != want:
            sys.exit(f"bpb_statutes.json does not match MANIFEST. Re-clone.")
    if instr is not None and "instructions.json" in man["files"]:
        if sha(instr) != man["files"]["instructions.json"]["sha256_16"]:
            sys.exit("instructions.json does not match MANIFEST. Re-clone.")
    if scen is not None and "scenarios.json" in man["files"]:
        if sha(scen) != man["files"]["scenarios.json"]["sha256_16"]:
            sys.exit("scenarios.json does not match MANIFEST. Re-clone.")
    if extr is not None and "extraction.json" in man["files"]:
        if sha(extr) != man["files"]["extraction.json"]["sha256_16"]:
            sys.exit("extraction.json does not match MANIFEST. Re-clone.")
    print(f"  item sets verified against MANIFEST (seed {man['seed']})")
    return items, gen, idx, bpb, scen, cases, instr, extr, items_sha, man


def check_citations(text, idx, prompt=""):
    """Count cited sections and how many exist. Prompt is prepended, then hits
    starting inside it are discarded -- several prompts end '...under Section',
    so the model's continuation opens with a bare number."""
    ipc, bns = set(idx["ipc"]), set(idx["bns"])
    acts = {a.lower() for a in idx["acts"]}
    emitted, exists, invented = 0, 0, []
    cut = len(prompt)
    text = prompt + text
    for rx, fixed in CITE_PATTERNS:
        for m in rx.finditer(text):
            if m.start(1) < cut:
                continue
            sec, kind = m.group(1), (fixed or m.group(2).upper())
            emitted += 1
            if sec in (ipc if kind.startswith("I") else bns):
                exists += 1
            else:
                invented.append(f"{kind}:{sec}")
    for m in ANY_SECTION.finditer(text):
        if m.start(1) < cut:
            continue
        emitted += 1
        if m.group(2).lower().strip() in acts or any(
                m.group(2).lower()[:24] in a for a in acts):
            exists += 1
        else:
            invented.append(f"ACT:{m.group(2)[:40]}")
    return emitted, exists, invented


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF model id")
    ap.add_argument("--shared", default=SHARED)
    ap.add_argument("--out", default="results")
    ap.add_argument("--load-4bit", action="store_true",
                    help="bitsandbytes NF4 — needed for 7B+ on a free T4")
    ap.add_argument("--load-8bit", action="store_true")
    ap.add_argument("--max-new", type=int, default=180)
    # ONE KNOB, TWO QUESTIONS. 0.8 samples what a user would actually see,
    # including fabrications a greedy decode never produces; 0.0 is
    # reproducible and is an upper bound, since for a task scored on naming the
    # right section sampling can only move the answer off the argmax. Default
    # unchanged so results already returned stay comparable.
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--limit", type=int, default=None,
                    help="cap probe items, for a quick smoke test")
    # The scenario stage is sampled, so it needs a seed of its own to be
    # reproducible and to allow a variance estimate across runs.
    ap.add_argument("--seed", type=int, default=20260905)
    ap.add_argument("--skip-probe", action="store_true",
                    help="skip the 821 ranking items. They neither sample nor "
                         "changed between kit versions, so a scenario-only "
                         "rerun should not pay for them again.")
    ap.add_argument("--skip-generation", action="store_true")
    ap.add_argument("--skip-bpb", action="store_true")
    ap.add_argument("--skip-scenario", action="store_true")
    ap.add_argument("--skip-instruction", action="store_true")
    ap.add_argument("--upload", default=None, metavar="REPO",
                    help="HF dataset repo to upload both result files to, e.g. "
                         "legalslm/legal-slm-eval-results. Needs HF_TOKEN in "
                         "the environment or a prior huggingface-cli login. "
                         "Without it the files live only in the Colab VM and "
                         "vanish when the runtime ends.")
    ap.add_argument("--scenario-limit", type=int, default=None,
                    help="cap scenarios for a smoke run. The full set is 22 "
                         "fact patterns x 2 prompt forms = 44 generations, "
                         "which is the slowest stage; 1 or 2 is enough to "
                         "prove the stage works before committing to it.")
    ap.add_argument("--k", type=int, default=0,
                    help="few-shot exemplars prepended to each ranking item, "
                         "drawn from the SAME task and never the item being "
                         "scored. k=0 is zero-shot. Use 3, not 5: measured "
                         "share of prompts overflowing the 1024-token window "
                         "is 0%% at k=1, 2%% at k=3 and 32%% at k=5, and the "
                         "scorer truncates from the left, so a 'k=5' score is "
                         "really 2- or 3-shot for a third of the items.")
    ap.add_argument("--seq-len", type=int, default=1024,
                    help="context for BPB. Fixed: BPB falls as context grows, "
                         "so scoring one model at a longer window measures the "
                         "window, not the model.")
    ap.add_argument("--tag", default=None,
                    help="who ran this; goes in the filename so four people "
                         "writing to one Drive folder cannot overwrite each "
                         "other. Defaults to this machine's hostname.")
    ap.add_argument("--device", default=None,
                    help="force cpu when a machine's GPU driver is unstable; "
                         "on Colab leave unset")
    a = ap.parse_args()

    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    (items, gen, idx, bpb, scen, cases, instr, extr,
     items_sha, man) = load_shared(a.shared)
    if a.limit:
        keep = {}
        items = [i for i in items
                 if keep.setdefault(i["task"], 0) < a.limit
                 and (keep.update({i["task"]: keep[i["task"]] + 1}) or True)]

    dev = a.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    kw = {}
    if a.load_4bit or a.load_8bit:
        # CHECK BEFORE THE DOWNLOAD, NOT AFTER. BitsAndBytesConfig imports
        # cleanly from transformers whether or not bitsandbytes is installed,
        # so the real failure surfaced inside from_pretrained -- after a 7-13 GB
        # model had been pulled over the Colab link, and as a transformers
        # ImportError that does not name the package to install. Ten to twenty
        # minutes to reach an error we can raise in a millisecond.
        try:
            import bitsandbytes  # noqa: F401
        except ImportError:
            sys.exit(
                "bitsandbytes is not installed, so --load-4bit/--load-8bit "
                "cannot work.\n"
                "  Install it BEFORE the model downloads:\n"
                "    !pip -q install transformers accelerate bitsandbytes\n"
                "  Do NOT use requirements.txt -- it is the Windows build "
                "machine's environment, is UTF-16 encoded (pip on Linux cannot "
                "read it), pins a Windows CUDA build of torch, and does not "
                "contain bitsandbytes.")
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=a.load_4bit, load_in_8bit=a.load_8bit,
            bnb_4bit_compute_dtype=torch.float16)
        kw["device_map"] = "auto"
    else:
        kw["dtype"] = torch.float16 if dev.startswith("cuda") else torch.float32

    print(f"  loading {a.model} on {dev}"
          + ("  [4-bit]" if a.load_4bit else "  [8-bit]" if a.load_8bit else ""))
    tk = AutoTokenizer.from_pretrained(a.model)
    md = AutoModelForCausalLM.from_pretrained(a.model, **kw)
    if not (a.load_4bit or a.load_8bit):
        md = md.to(dev)
    md.eval()
    enc = lambda s: tk(s, add_special_tokens=False)["input_ids"]

    # ---------------- code probe -------------------------------------------
    @torch.no_grad()
    def rank(prompt, choices, max_ctx=1024):
        sc = []
        pid = enc(prompt)
        for ch in choices:
            cid = enc(ch)[:max_ctx - 1]
            room = max_ctx - len(cid)
            p = pid[-room:] if len(pid) > room else pid
            ids = torch.tensor([p + cid], device=md.device)
            lg = md(ids[:, :-1]).logits
            lp = F.log_softmax(lg.float(), dim=-1)
            tokv = lp.gather(2, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
            sc.append(tokv[0, len(p) - 1:].mean().item())
        return max(range(len(sc)), key=lambda i: sc[i]), sc

    def build_prompt(it, same_task, idx, k):
        """k solved exemplars from the same task, then the item itself.
        Seeded per item so the run reproduces."""
        if not k:
            return it["prompt"]
        rnd = random.Random(20260906 + idx)
        pool = [x for x in same_task if x is not it]
        shots = rnd.sample(pool, min(k, len(pool)))
        sep = chr(10) * 2
        return sep.join([s["prompt"] + s["choices"][s["answer"]]
                         for s in shots] + [it["prompt"]])

    tasks = sorted({i["task"] for i in items})
    probe, per_item = {}, []
    for t in (tasks if not a.skip_probe else []):
        sel = [i for i in items if i["task"] == t]
        right = 0
        for n, it in enumerate(sel):
            pick, sc = rank(build_prompt(it, sel, n, a.k), it["choices"])
            ok = pick == it["answer"]
            right += ok
            srt = sorted(sc, reverse=True)
            # Store the prompt as seen, the choices and the per-choice scores,
            # not just the outcome. A number nobody can audit is not worth
            # collecting -- and this project has already had one result
            # inverted by a scoring bug that only per-item inspection caught.
            per_item.append({"task": t,
                             "key": it.get("key", it.get("section")),
                             "pick": pick, "gold": it["answer"],
                             "correct": bool(ok),
                             "prompt": build_prompt(it, sel, n, a.k)[:4000],
                             "k": a.k,
                             "choices": it["choices"],
                             "logprobs": [round(x, 4) for x in sc],
                             "margin": round(srt[0] - srt[1], 4)})
            if n % 50 == 0:
                print(f"    {t} {n}/{len(sel)}", flush=True)
        probe[t] = {"accuracy": round(right / max(1, len(sel)), 4),
                    "n": len(sel)}
        print(f"  {t:18s} {100*right/max(1,len(sel)):5.1f}%  (random 25.0%)")

    # ---------------- generation -------------------------------------------
    gres, graw = {}, {}
    if not a.skip_generation:
        for suite in ("house", "generic"):
            # --seed governs BOTH sampled stages. Leaving this hardcoded
            # meant --seed 7 moved the scenario stage and not this one.
            torch.manual_seed(a.seed)
            rows, e_t, ok_t, bad_t = [], 0, 0, 0
            for p in gen[suite]:
                clean = re.sub(r"<\|[^|]+\|>", "", p["prompt"])
                ids = tk(clean, return_tensors="pt").to(md.device)
                with torch.no_grad():
                    g = md.generate(**ids, max_new_tokens=a.max_new,
                                    do_sample=a.temperature > 0,
                                    temperature=max(a.temperature, 1e-5),
                                    pad_token_id=tk.eos_token_id)
                out = tk.decode(g[0][ids["input_ids"].shape[1]:],
                                skip_special_tokens=True)
                e, ok, bad = check_citations(out, idx, clean)
                e_t += e; ok_t += ok; bad_t += len(bad)
                rows.append({**p, "output": out, "emitted": e,
                             "existing": ok, "invented": bad})
            gres[suite] = {"emitted": e_t, "real": ok_t, "invented": bad_t,
                           "hallucination_pct": round(100*bad_t/max(1, e_t), 1),
                           "prompts_cited_on": sum(1 for r in rows if r["emitted"]),
                           "n_prompts": len(rows)}
            graw[suite] = rows
            print(f"  generation/{suite:8s} emitted {e_t}, real {ok_t}, "
                  f"invented {bad_t}")

    # ---------------- scenario advice -------------------------------------
    scen_res, scen_raw = {}, []
    if scen and not a.skip_scenario:
        import difflib
        cmap = cases["cases"] if cases else {}
        ctok = {}
        for k in cmap:
            for t in set(k.replace(" | ", " ").split()):
                ctok.setdefault(t, []).append(k)

        def case_exists(x, y):
            """Both parties must match one entry. Matching the combined name
            admitted 37.5% of fabricated pairings, because 'Union of India'
            appears in thousands of cases and carried the score alone."""
            def nm(t):
                t = re.sub(r"[^A-Za-z ]", " ", t).lower()
                stop = {"the", "of", "and", "anr", "ors", "state", "union",
                        "india", "ltd", "another", "others", "smt", "shri"}
                return " ".join(sorted(w for w in t.split()
                                       if w not in stop and len(w) > 1))
            ka, kb = nm(x), nm(y)
            if not ka or not kb:
                return False
            cand = []
            for t in sorted(set(ka.split()) | set(kb.split()),
                            key=lambda z: len(ctok.get(z, ())))[:3]:
                cand += ctok.get(t, [])[:400]
            for c in set(cand):
                p_, q_ = c.split(" | ")
                for u, v in ((p_, q_), (q_, p_)):
                    if (difflib.SequenceMatcher(None, ka, u).ratio() >= 0.80 and
                            difflib.SequenceMatcher(None, kb, v).ratio() >= 0.80):
                        return True
            return False

        # THE COMPLETION PROMPT ENDS WITH "...punishable under Section", so the
        # model's answer is a BARE NUMBER by construction -- " 188 of the
        # Indian Penal Code". The old pattern required the literal word
        # "Section" before the digits and therefore could not see the primary
        # answer form at all. Measured on the returned runs: it counted 69
        # sections where 130 were emitted (law-LLM, completion) and 1 where 25
        # were (pythia, completion), and understated INVENTED sections 3x --
        # 4 reported against 22 actual on the instruction form. A citation
        # counter that cannot see citations reports perfect honesty, which is
        # the same failure the CASERX "v." fix records below.
        #
        # The leading-number branch is deliberately NARROWER than the one in
        # scenario_eval.py. That pattern accepts a bare 2-3 digit number
        # ANYWHERE, and 9% of its matches on the returned outputs are durations
        # and amounts -- "extend to 10 years", "not exceeding 100 rupees" --
        # which would be scored as invented sections. Here a bare number counts
        # only where the prompt guarantees it is one: at the very start of a
        # completion answer.
        SECRX = re.compile(r"[Ss]ections?\s+(\d{1,3}[A-Z]{0,2})\b")
        LEADRX = re.compile(r"^\s*(\d{1,3}[A-Z]{0,2})\b")

        def sections_in(text, form):
            found = {m.group(1) for m in SECRX.finditer(text)}
            if form == "completion":
                m = LEADRX.match(text)
                if m:
                    found.add(m.group(1))
            return found

        # "v" with no trailing period is the common form; requiring "v." or
        # "versus" made "X v State of Maharashtra" invisible, and a run
        # reporting "0 cases emitted" had emitted a fabricated one.
        CASERX = re.compile(r"\b([A-Z][A-Za-z.&\'\-]{2,20}"
                            r"(?:\s+[A-Z][A-Za-z.&\'\-]{1,20}){0,3})"
                            r"\s+(?:v\.?|vs\.?|versus)\s+"
                            r"([A-Z][A-Za-z.&\'\-]{2,20}"
                            r"(?:\s+[A-Za-z.&\'\-]{1,20}){0,3})")
        ipc_ok, bns_ok = set(idx["ipc"]), set(idx["bns"])
        for form, tmpl in (("completion", scen["completion_template"]),
                           ("instruction", scen["instruction_template"])):
            # RESEED PER FORM, the way the generation stage reseeds per suite.
            # This stage was the only sampled one with no seed of its own: it
            # inherited whatever RNG state generation happened to leave, which
            # shifts with the model's output lengths, and under
            # --skip-generation it was never seeded at all. The 0.8 score was a
            # single unreproducible draw.
            torch.manual_seed(a.seed)
            tot = collections.Counter()
            sc_items = (scen["items"][:a.scenario_limit]
                        if a.scenario_limit else scen["items"])
            for it in sc_items:
                prompt = tmpl.format(facts=it["facts"])
                ids = tk(prompt, return_tensors="pt").to(md.device)
                with torch.no_grad():
                    # do_sample was hardcoded True, so --temperature 0 was
                    # sampling at 1e-5 rather than decoding greedily -- and on
                    # an fp16 model dividing logits by 1e-5 can overflow to inf
                    # and poison the softmax. The generation stage already
                    # gated on temperature; this one did not.
                    g = md.generate(**ids, max_new_tokens=140,
                                    do_sample=a.temperature > 0,
                                    temperature=max(a.temperature, 1e-5),
                                    pad_token_id=tk.eos_token_id)
                out = tk.decode(g[0][ids["input_ids"].shape[1]:],
                                skip_special_tokens=True)
                secs = sections_in(out, form)
                real = sum(1 for s_ in secs if s_ in ipc_ok or s_ in bns_ok)
                corr = it["expect_ipc"] in secs or it["expect_bns"] in secs
                pun = any(w.lower() in out.lower()
                          for w in it["expect_punishment"])
                cl = CASERX.findall(out)
                creal = sum(1 for x, y in cl if case_exists(x, y))
                tot["sections_emitted"] += len(secs)
                tot["sections_real"] += real
                tot["correct_section"] += int(corr)
                tot["punishment_right"] += int(pun)
                tot["cases_emitted"] += len(cl)
                tot["cases_real"] += creal
                scen_raw.append({"n": it["n"], "form": form,
                                 "facts": it["facts"], "output": out,
                                 "expect_ipc": it["expect_ipc"],
                                 "expect_bns": it["expect_bns"],
                                 # WITHOUT THIS A RESCORE NEEDS A RE-RUN. When
                                 # the section regex was fixed, every model's
                                 # sections could be recomputed from these raw
                                 # outputs offline -- but punishment could not,
                                 # because the expected keywords were not kept.
                                 "expect_punishment": it["expect_punishment"],
                                 "sections": sorted(secs),
                                 "correct_section": bool(corr),
                                 "punishment_right": bool(pun)})
            N = len(sc_items)
            scen_res[form] = {
                "n": N,
                "correct_section_pct": round(100 * tot["correct_section"] / N, 1),
                "punishment_right_pct": round(100 * tot["punishment_right"] / N, 1),
                "sections_emitted": tot["sections_emitted"],
                "sections_real": tot["sections_real"],
                "invented_sections": tot["sections_emitted"] - tot["sections_real"],
                "cases_emitted": tot["cases_emitted"],
                "cases_real": tot["cases_real"]}
            print(f"  scenario/{form:12s} correct section "
                  f"{scen_res[form]['correct_section_pct']}%, "
                  f"{scen_res[form]['invented_sections']} invented sections")

    # ---------------- instruction following --------------------------------
    # THE ONE EVAL CONTAMINATION CANNOT TOUCH. Whether a model obeys "answer
    # with the section number only" is independent of which sections it
    # memorised, so this number means the same thing for every model in the
    # comparison. Greedy regardless of --temperature: compliance should not
    # depend on a lucky sample.
    instr_res = {}
    if instr and not a.skip_instruction:
        # --limit CAPS THIS TOO. It documents a one-minute smoke run, and this
        # stage is 78 full generations -- several minutes on a quantised 7B --
        # so ignoring the flag silently broke the promise the handout makes.
        if a.limit:
            instr = instr[:max(a.limit, 2)]
        import importlib
        IE = importlib.import_module("instruction_eval")
        comply, tot = collections.Counter(), collections.Counter()
        corr, n_echo, iraw = [0, 0], 0, []
        for n, it in enumerate(instr, 1):
            ids = tk(it["prompt"], return_tensors="pt").to(md.device)
            with torch.no_grad():
                o = md.generate(**ids, max_new_tokens=90, do_sample=False,
                                pad_token_id=tk.eos_token_id)
            new = o[0][ids["input_ids"].shape[1]:]
            out = tk.decode(new, skip_special_tokens=True)
            it["_truncated"] = len(new) >= 90
            echoed = IE.strip_echo(out, it["prompt"]) != out
            n_echo += echoed
            passed = {}
            for cname in it["checks"]:
                ok = bool(IE.CHECKS[cname](out, it))
                passed[cname] = ok
                comply[cname] += ok
                tot[cname] += 1
            c = IE.correctness(out, it)
            if c is not None:
                corr[0] += bool(c)
                corr[1] += 1
            iraw.append({"id": it.get("id", n), "category": it["category"],
                         "output": out, "checks": passed, "correct": c,
                         "echoed": echoed, "truncated": it["_truncated"]})
        allp = sum(1 for r in iraw if all(r["checks"].values()))
        pos = [c for c in tot if c not in IE.NEGATIVE]
        instr_res = {
            "n": len(instr),
            "compliance_all_pct": round(100 * allp / len(instr), 1),
            "positive_checks_pct": round(
                100 * sum(comply[c] for c in pos)
                / max(1, sum(tot[c] for c in pos)), 1),
            "by_check": {c: [comply[c], tot[c]] for c in tot},
            "negative_checks": sorted(IE.NEGATIVE),
            "correctness": corr, "echoed": n_echo,
            "read_separately": ("compliance and correctness are different "
                                "failures; a model that knows no law can "
                                "comply fully, and the negative checks pass "
                                "by omission")}
        print(f"  instruction         {instr_res['compliance_all_pct']}% of "
              f"{len(instr)} items obeyed every check "
              f"({instr_res['positive_checks_pct']}% on positive checks)")

    # ---------------- extraction: the fact, not the sentence ----------------
    # The `punishment` ranking task shows four sentencing clauses quoted from
    # the Acts, and A4 contains the full text of every section -- so 59 of its
    # 60 items have their gold sentence in our training data and only ONE
    # survives the clean subset. The task A4 was built to fix is the task A4
    # made unmeasurable.
    #
    # These ask for a VALUE instead: "maximum term under s.149?" -> "life";
    # "is the fine ALTERNATIVE or ADDITIONAL?" -> "additional". A model that
    # memorised the section text can still answer, which is fine -- knowing the
    # maximum IS the knowledge. What it can no longer do is score by
    # recognising a remembered string.
    #
    # It is also fairer to the comparison models in BOTH directions: Saul and
    # Qwen never saw A4, so the clause items are not contaminated for them, but
    # they still reward having read the Act verbatim rather than knowing the
    # fact. Asking for the value asks everyone the same question.
    #
    # Greedy, like the instruction stage: whether a model holds a fact should
    # not depend on a lucky sample.
    extr_res = {}
    if extr and not a.skip_instruction:
        if a.limit:
            extr = extr[:max(a.limit, 2)]
        import importlib
        IE = importlib.import_module("instruction_eval")
        xcomply, xtot = collections.Counter(), collections.Counter()
        xcorr, xraw = [0, 0], []
        for n, it in enumerate(extr, 1):
            ids = tk(it["prompt"], return_tensors="pt").to(md.device)
            with torch.no_grad():
                o = md.generate(**ids, max_new_tokens=40, do_sample=False,
                                pad_token_id=tk.eos_token_id)
            new_ids = o[0][ids["input_ids"].shape[1]:]
            out = tk.decode(new_ids, skip_special_tokens=True)
            it["_truncated"] = len(new_ids) >= 40
            passed = {}
            for cname in it.get("checks", []):
                ok = bool(IE.CHECKS[cname](out, it))
                passed[cname] = ok
                xcomply[cname] += ok
                xtot[cname] += 1
            c = IE.correctness(out, it)
            if c is not None:
                xcorr[0] += bool(c)
                xcorr[1] += 1
            xraw.append({"id": it.get("id", n), "category": it["category"],
                         "output": out, "checks": passed, "correct": c,
                         "truncated": it["_truncated"]})
            if n % 20 == 0:
                print(f"    extraction {n}/{len(extr)}", flush=True)
        by_cat = collections.defaultdict(lambda: [0, 0])
        for r, it in zip(xraw, extr):
            b = by_cat[it["category"]]
            b[0] += bool(r["correct"])
            b[1] += 1
        extr_res = {
            "n": len(extr),
            # CORRECTNESS IS THE POINT HERE, not compliance. The instruction
            # stage measures whether a model obeys a format; this one measures
            # whether it holds the fact, so the headline is accuracy.
            "correct": xcorr,
            "correct_pct": round(100 * xcorr[0] / max(1, xcorr[1]), 1),
            "by_category": {k: v for k, v in sorted(by_cat.items())},
            "format_compliance": {c: [xcomply[c], xtot[c]] for c in xtot},
            "truncated": sum(1 for r in xraw if r["truncated"])}
        print(f"  extraction          {extr_res['correct_pct']}% correct on "
              f"{xcorr[1]} scorable of {len(extr)} items")

    # ---------------- bits per byte ---------------------------------------
    bpb_res = {}
    if bpb and not a.skip_bpb:
        text = "\n\n".join(d["text"] for d in bpb)
        n_bytes = len(text.encode("utf-8"))
        ids = enc(text)
        step = a.seq_len
        n_win = len(ids) // step
        tot_nll = 0.0
        with torch.no_grad():
            for w in range(n_win):
                chunk = ids[w * step:(w + 1) * step]
                t = torch.tensor([chunk], device=md.device)
                lg = md(t[:, :-1]).logits.float()
                lp = F.log_softmax(lg, dim=-1)
                tokv = lp.gather(2, t[:, 1:].unsqueeze(-1)).squeeze(-1)
                tot_nll += -tokv.sum().item()
                if w % 25 == 0:
                    print(f"    bpb window {w}/{n_win}", flush=True)
        # nats -> bits, divided by the bytes of the text actually scored
        scored_bytes = len(tk.decode(ids[:n_win * step]).encode("utf-8")) \
            if hasattr(tk, "decode") else n_bytes
        bpb_res = {"bits_per_byte": round(tot_nll / 0.6931472 / max(1, scored_bytes), 4),
                   "windows": n_win, "seq_len": a.seq_len,
                   "bytes_scored": scored_bytes,
                   "lower_is_better": True,
                   "note": ("public India Code, held out of our training. Not "
                            "perplexity: bytes give every tokenizer the same "
                            "denominator.")}
        print(f"  bpb_statutes        {bpb_res['bits_per_byte']} "
              f"({n_win} windows of {a.seq_len})")

    os.makedirs(a.out, exist_ok=True)
    # THE FILENAME IS THE ONLY THING KEEPING FOUR PEOPLE APART. They all write
    # into one shared Drive folder, and Drive does not merge -- the last write
    # wins, silently. Two ways that bites with a bare model name:
    #   - the assignment invites swapping, so two people may both run Saul and
    #     one loses forty minutes with nothing to show it happened;
    #   - everyone is told to smoke test with --limit first, and a smoke test
    #     would otherwise write the same name as a finished run, so a 39-item
    #     file can replace an 821-item result.
    # So the stem carries who ran it and whether it was a smoke test.
    tag = re.sub(r"[^A-Za-z0-9._-]", "", a.tag or socket.gethostname() or "run")[:24]
    stem = (a.model.replace("/", "__")
            + (f"_k{a.k}" if a.k else "")
            + (f"__{tag}" if tag else "")
            + ("__smoke" if a.limit or a.scenario_limit else ""))
    doc = {"model": a.model, "run_at": datetime.now().isoformat(timespec="seconds"),
           "device": str(md.device), "quantised": bool(a.load_4bit or a.load_8bit),
           "shared_eval_seed": 20260905, "k": a.k,
           # THE DECODE PARAMETERS, RECORDED. Only --tag reached the filename,
           # so two runs at different temperatures collided under one name and
           # nothing in either file showed they differed. --max-new is
           # user-overridable and went unrecorded entirely, so a run at a
           # different generation length sat in the table looking comparable.
           "temperature": a.temperature, "seed": a.seed,
           "max_new": a.max_new, "scenario_max_new": 140,
           "instruction_max_new": 90,
           "params": sum(p_.numel() for p_ in md.parameters()),
           # kit_version is a digest over EVERY shipped item file.
           # items_sha256_16 covers code_probe.json alone, which did not change
           # between kit v2 and v3 -- so a run on the 22-scenario kit and one on
           # the 71-scenario kit reported the same hash and were pooled.
           "kit_version": man.get("kit_version"),
           "stages_skipped": [n_ for n_, v_ in
                              (("probe", a.skip_probe),
                               ("generation", a.skip_generation),
                               ("bpb", a.skip_bpb),
                               ("scenario", a.skip_scenario),
                               ("instruction", a.skip_instruction)) if v_],
           # WHICH QUESTIONS THESE ANSWER. Without it the collator cannot tell
           # a run on this kit from a run on any other, and a returned file was
           # dropped in silence rather than compared or refused.
           "kit": "shared_eval", "items_sha256_16": items_sha,
           "tag": tag, "smoke": bool(a.limit or a.scenario_limit),
           "n_items": len(items),
           "random_baseline": 0.25,
           "code_probe": probe, "generation": gres,
           "bpb_statutes": bpb_res,
           "scenario": scen_res,
           "instruction": instr_res,
           "extraction": extr_res,
           "read_this": ("emitted is a behaviour, not a denominator: a model "
                         "that never cites scores a perfect 0% hallucination. "
                         "Report the pair.")}
    json.dump(doc, io.open(os.path.join(a.out, f"{stem}.json"), "w",
                           encoding="utf-8"), indent=2)
    json.dump({"per_item": per_item, "generations": graw,
               "extraction": xraw if extr_res else [],
               "scenarios": scen_raw, "instructions": iraw if instr else []},
              io.open(os.path.join(a.out, f"{stem}__raw.json"), "w",
                      encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\nwrote {a.out}/{stem}.json and {stem}__raw.json")
    print("send BOTH files back — the raw file is what makes the numbers "
          "checkable.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

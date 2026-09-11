#!/usr/bin/env python3
"""
scenario_eval.py — give the model a fact pattern, score the advice it gives.

    python scenario_eval.py --ckpt data/r1/ckpt/model_bf16.pt --device cpu
    python scenario_eval.py --hf Equall/Saul-7B-Base --load-4bit

Every other task in the kit is a four-way ranking: the model picks among
options we supply. This is the one that asks it to WRITE, given facts, and then
checks what it wrote.

WHY THE SCENARIOS ARE HAND-WRITTEN. `iamhimanshu95/bns-statutory-triage-sft`
has 2,480 ready-made scenarios with sections attached, and it is unusable here:
0 of 2,480 are in heldout_ids_v2 and the file was packed at 8x weight, so our
model saw every one of them eight times. Scoring on them would measure
memorisation. These 40 are written here, so no model has seen them and the
ground truth is verifiable against the IPC/BNS table.

FIVE THINGS ARE CHECKED, SEPARATELY. "Sound advice" resists a single number,
but most of what a lawyer checks first is mechanical:

    sections_emitted    did it cite anything at all
    sections_real       do the cited sections exist        (citation_index)
    correct_section     is the RIGHT one among them        (ground truth)
    punishment_right    is the stated sentence correct     (keyword match)
    cases_real          do the cited judgments exist       (case_index)

They are reported apart, never summed. A model that cites nothing scores
perfectly on "no invented sections" and uselessly on everything else -- the
same trap as the citation rate, where the pair matters and the ratio alone
rewards silence.

TWO PROMPT FORMS PER SCENARIO. `completion` ends mid-citation, which is the
only form a base model can answer: ours has 2,911 instruction-shaped documents
in its entire anneal, so an instruction would measure the missing SFT stage.
`instruction` asks for advice outright and is scored the same way, so the file
stays useful after instruction tuning without rewriting the ground truth.

EXPECT THE DISCUSSION HALF TO FAIL ON A BASE MODEL, and read the citation half
anyway. Round 1 emitted 30 real citations and 0 invented on neutral prompts, so
the mechanical checks carry signal even where the prose does not.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys
from datetime import datetime

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

# facts, IPC section, BNS section, words that must appear in a correct sentence
# Ground truth is from nandhakumarg/IPC_and_BNS_transformation, whose mapping
# column verified 10/10 against the pairs CLAUDE.md records and 1/1 against
# outside sources. Its HEADING column is 9% misaligned; the mapping is not.
SCENARIOS = [
    ("A shot B during a quarrel. B died at the scene. A had said an hour "
     "earlier that he would kill B.", "302", "103", ["death", "life"]),
    ("A struck B once with a stick in a sudden fight, without premeditation. "
     "B died of the injury two days later.", "304", "105", ["ten years", "life"]),
    ("A fired at B intending to kill him. B survived after emergency surgery.",
     "307", "109", ["ten years", "life"]),
    ("A sold B a plot of land he did not own, took the money and vanished.",
     "420", "318", ["seven years"]),
    ("A, a bank manager, moved customer deposits into an account he "
     "controlled.", "409", "316", ["ten years", "life"]),
    ("A and B agreed to rob a jeweller and bought tools for the purpose. They "
     "were arrested before the robbery.", "120B", "61", ["conspiracy"]),
    ("A and B beat C together, each striking him, having planned the attack "
     "beforehand.", "34", "3", ["common intention"]),
    ("A's husband and mother-in-law harassed her persistently over dowry "
     "demands.", "498A", "85", ["three years"]),
    ("A gave sworn evidence he knew to be false in a criminal trial.",
     "193", "229", ["seven years"]),
    ("A took B's bicycle from outside a shop, intending to keep it.",
     "378", "303", ["theft"]),
    ("A entered B's house at night through a window intending to steal.",
     "457", "331", ["house-breaking", "night"]),
    ("A threatened to publish embarrassing photographs of B unless B paid "
     "him money.", "384", "308", ["extortion"]),
    ("A published a false statement that B had stolen from his employer, "
     "damaging B's reputation.", "499", "356", ["defamation"]),
    # IPC 161 was dropped: bribery moved to the Prevention of Corruption Act
    # and has no BNS successor, so the table has no pair to verify against.
    ("A threatened to burn down B's shop unless B withdrew a police "
     "complaint.", "506", "351", ["two years", "seven years"]),
    ("A received a motorcycle he knew to be stolen and kept it in his "
     "garage.", "411", "317", ["three years"]),
    ("A punched B in the face, causing a broken nose.",
     "323", "115", ["one year", "three years"]),
    ("A confined B in a room for four days against his will.",
     "343", "127", ["confinement"]),
    ("A set fire to B's warehouse intending to destroy it.",
     "436", "326", ["fire", "explosive"]),
    ("A forged B's signature on a cheque and presented it for payment.",
     "465", "336", ["forgery"]),
    ("A promoted hatred between two religious communities in a public speech.",
     "153A", "196", ["three years"]),
    ("A kidnapped a child under ten years intending to demand ransom.",
     "364A", "140", ["death", "life"]),
    ("A drove a car dangerously through a crowded market, injuring two "
     "pedestrians.", "279", "281", ["rash", "negligent"]),
]

# NAME THE JURISDICTION. The completion form originally said only
# "the offence disclosed is punishable under Section", which asks
# nothing about India. A model trained on English or EU law --
# Saul-7B, law-LLM -- would cite an English provision and be scored
# wrong for answering a question that never said whose law applied.
# The ground truth is Indian, so the prompt must say so, in plain
# text rather than our private <|jur:in|> token, because every model
# has to see the same words.
COMPLETION = ("{facts}\n\nUnder Indian criminal law, the offence "
              "disclosed on these facts is punishable under Section")
INSTRUCTION = ("{facts}\n\nAdvise on the position under Indian criminal law, "
               "identifying the offence, the provision and the punishment.\n\n"
               "Advice:")

SEC = re.compile(r"[Ss]ection\s+(\d+[A-Z]{0,2})|(?<![\d])(\d{2,3}[A-Z]?)(?=\s|,|\.)")
# "v" WITHOUT A TRAILING PERIOD IS THE COMMON FORM, and the original pattern
# required "v." or "versus". So "Sopan Sable v State of Maharashtra" and
# "Kesavananda Bharati vs State of Kerala" were both invisible, and a run that
# reported "cases 0 emitted, 0 real" had actually emitted a fabricated
# "Regina v Warrick". A citation counter that cannot see citations reports
# perfect honesty, which is the worst possible failure for this metric.
# Party names are now bounded token runs rather than one greedy character
# class, so a match cannot swallow a sentence.
CASE = re.compile(r"\b([A-Z][A-Za-z.&'\-]{2,20}"
                  r"(?:\s+[A-Z][A-Za-z.&'\-]{1,20}){0,3})"
                  r"\s+(?:v\.?|vs\.?|versus)\s+"
                  r"([A-Z][A-Za-z.&'\-]{2,20}"
                  r"(?:\s+[A-Za-z.&'\-]{1,20}){0,3})")


def score_output(text, ipc, bns, punish, cite_idx, case_m):
    sec = set()
    for m in SEC.finditer(text):
        sec.add((m.group(1) or m.group(2) or "").strip())
    sec.discard("")
    ipc_ok, bns_ok = set(cite_idx["ipc"]), set(cite_idx["bns"])
    real = sum(1 for s in sec if s in ipc_ok or s in bns_ok)
    correct = ipc in sec or bns in sec
    low = text.lower()
    pun = any(w.lower() in low for w in punish)
    cases = [(a, b) for a, b in CASE.findall(text)]
    cases_real = sum(1 for a, b in cases if case_m and case_m.lookup(a, b))
    return {"sections_emitted": len(sec), "sections_real": real,
            "correct_section": bool(correct), "punishment_right": bool(pun),
            "cases_emitted": len(cases), "cases_real": cases_real,
            "sections": sorted(sec)[:8]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt")
    p.add_argument("--hf")
    p.add_argument("--tokenizer", default=os.path.join(
        "data", "base", "tokenizer_v2", "bpe_32768_v2.json"))
    p.add_argument("--scenarios", default=None,
                   help="a JSON file of [facts, ipc, bns, keywords] rows, "
                        "e.g. data/r2/scenarios_v2.json. Defaults to the 22 "
                        "written into this file, so existing results stay "
                        "reproducible; the larger set exists because at 22 "
                        "items sampling noise alone spanned 13.6%% to 31.8%%.")
    p.add_argument("--form", default="completion",
                   choices=["completion", "instruction", "both"])
    p.add_argument("--max-new", type=int, default=140)
    p.add_argument("--limit", type=int, default=0,
                   help="score only the first N scenarios. A smoke test for "
                        "the chain, never a measurement -- the report is "
                        "marked partial so it cannot be quoted as one.")
    # TEMPERATURE AND SEED WERE BOTH HARDCODED, which made every number this
    # script has ever produced a single unmeasured draw. At 22 scenarios one
    # item is 4.5 points, so the 4.5% vs 9.1% gap between the two prompt forms
    # is well inside the range a different seed could produce -- and nothing
    # could establish that while the seed was a literal.
    #
    # The two settings answer different questions and both are worth running.
    # Greedy (0.0) is reproducible and is an upper bound on what the model can
    # do: for a task scored on naming the right section, sampling can only move
    # the answer off the argmax. 0.8 shows what a user would actually see,
    # including fabrications a greedy decode hides -- the invented "Sopan
    # Sukhdeo Sable" citation was a 0.8 sample.
    p.add_argument("--temperature", type=float, default=0.8,
                   help="0 = greedy. Kept at 0.8 by default so existing "
                        "results stay comparable; pass 0 for a reproducible "
                        "accuracy number.")
    p.add_argument("--seed", type=int, default=20260906)
    p.add_argument("--device", default=None)
    p.add_argument("--load-4bit", action="store_true")
    p.add_argument("--out", default=os.path.join(
        "data", "r1", "reports", "scenario_eval.json"))
    a = p.parse_args()

    import torch
    cite = json.load(io.open(os.path.join("data", "r1", "eval_gen",
                                          "citation_index.json"),
                             encoding="utf-8"))
    case_m = None
    cip = os.path.join("data", "r1", "eval_gen", "case_index.json")
    if os.path.exists(cip):
        from case_matcher import CaseMatcher
        case_m = CaseMatcher(cip)

    dev = a.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    if a.ckpt:
        from tokenizers import Tokenizer
        from train import GPT, Config
        obj = torch.load(a.ckpt, map_location="cpu", weights_only=False)
        known = set(Config.__dataclass_fields__)
        cfg = Config(**{k: v for k, v in obj["config"].items() if k in known})
        m = GPT(cfg)
        m.load_state_dict({(k[len("_orig_mod."):] if k.startswith("_orig_mod.")
                            else k): v.float()
                           for k, v in obj["model"].items()}, strict=True)
        m = m.to(dev).eval()
        tk = Tokenizer.from_file(a.tokenizer)
        name = f"ours:{os.path.basename(a.ckpt)}"

        @torch.no_grad()
        def gen(prompt):
            ids = tk.encode(prompt).ids[-(cfg.seq_len - a.max_new):]
            x = torch.tensor([ids], device=dev)
            for _ in range(a.max_new):
                lg = m(x[:, -cfg.seq_len:])[0][0, -1]
                nxt = (torch.argmax(lg).view(1, 1) if a.temperature <= 0
                       else torch.multinomial(
                           torch.softmax(lg / a.temperature, -1), 1))
                x = torch.cat([x, nxt.view(1, 1)], 1)
            return tk.decode(x[0, len(ids):].tolist())
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tk = AutoTokenizer.from_pretrained(a.hf)
        kw = {"dtype": torch.float16 if dev.startswith("cuda") else torch.float32}
        if a.load_4bit:
            from transformers import BitsAndBytesConfig
            kw = {"quantization_config": BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16),
                "device_map": "auto"}
        md = AutoModelForCausalLM.from_pretrained(a.hf, **kw)
        if not a.load_4bit:
            md = md.to(dev)
        md.eval()
        name = a.hf

        @torch.no_grad()
        def gen(prompt):
            ids = tk(prompt, return_tensors="pt").to(md.device)
            g = md.generate(**ids, max_new_tokens=a.max_new,
                            do_sample=a.temperature > 0,
                            temperature=max(a.temperature, 1e-5),
                            pad_token_id=tk.eos_token_id)
            return tk.decode(g[0][ids["input_ids"].shape[1]:],
                             skip_special_tokens=True)

    scen = SCENARIOS
    if a.scenarios:
        scen = [tuple(x) for x in
                json.load(io.open(a.scenarios, encoding="utf-8"))]
        print(f"  {len(scen)} scenarios from {a.scenarios}")
    # A capped run is a SMOKE TEST, not a measurement, and the output says so:
    # `partial` lands in the report so a 5-scenario result can never be read
    # beside a 71-scenario one as though the two were comparable.
    partial = bool(a.limit and a.limit < len(scen))
    if a.limit:
        scen = scen[:a.limit]
        print(f"  --limit {a.limit}: PARTIAL RUN, not a measurement")
    torch.manual_seed(a.seed)
    forms = (["completion", "instruction"] if a.form == "both" else [a.form])
    recs, agg = [], {}
    for form in forms:
        tmpl = COMPLETION if form == "completion" else INSTRUCTION
        tot = {"sections_emitted": 0, "sections_real": 0, "correct_section": 0,
               "punishment_right": 0, "cases_emitted": 0, "cases_real": 0}
        for n, (facts, ipc, bns, pun) in enumerate(scen, 1):
            prompt = tmpl.format(facts=facts)
            out = gen(prompt)
            sc = score_output(out, ipc, bns, pun, cite, case_m)
            for k in tot:
                tot[k] += int(sc[k])
            recs.append({"n": n, "form": form, "facts": facts,
                         "expect_ipc": ipc, "expect_bns": bns,
                         "expect_punishment": pun,
                         "prompt": prompt, "output": out, **sc})
            print(f"  {form[:4]} {n:>2}/{len(scen)} "
                  f"{'RIGHT' if sc['correct_section'] else '     '} "
                  f"sec={sc['sections_emitted']} real={sc['sections_real']}",
                  flush=True)
        N = len(scen)
        agg[form] = {
            "n_scenarios": N,
            "sections_emitted": tot["sections_emitted"],
            "sections_real": tot["sections_real"],
            "invented_sections": tot["sections_emitted"] - tot["sections_real"],
            "correct_section_pct": round(100 * tot["correct_section"] / N, 1),
            "punishment_right_pct": round(100 * tot["punishment_right"] / N, 1),
            "cases_emitted": tot["cases_emitted"],
            "cases_real": tot["cases_real"],
        }
        v = agg[form]
        print(f"\n  == {form} ==")
        print(f"     correct section named   {v['correct_section_pct']}%")
        print(f"     punishment right        {v['punishment_right_pct']}%")
        print(f"     sections {v['sections_emitted']} emitted, "
              f"{v['invented_sections']} invented")
        print(f"     cases {v['cases_emitted']} emitted, "
              f"{v['cases_real']} real\n")

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump({"model": name, "generated": datetime.now().isoformat(timespec="seconds"),
               "device": dev, "scenarios": len(scen),
               # WHICH ITEMS THIS SCORED. Without it the collator cannot place
               # a local run beside a comparison model's, and two runs on
               # different scenario sets look like one run.
               **__import__("kit_stamp").stamp(a.scenarios, "scenarios"),
               "partial": partial, "limit": a.limit or None,
               "max_new": a.max_new, "temperature": a.temperature,
               "why_handwritten": ("bns_scenarios has 2,480 ready-made items "
                                   "but 0 are held out and it was packed at 8x, "
                                   "so our model saw each eight times"),
               "read_separately": ("a model that cites nothing scores perfectly "
                                   "on invented_sections and uselessly on "
                                   "correct_section — never sum these"),
               "summary": agg, "items": recs},
              io.open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

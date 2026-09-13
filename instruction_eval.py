#!/usr/bin/env python3
"""
instruction_eval.py — does the model do what it was told, in the form asked?

    python instruction_eval.py --ckpt data/r1/ckpt/model_bf16.pt --device cpu
    python instruction_eval.py --ckpt data/r2/ckpt/sft.pt --out data/r1/reports/instr_sft.json
    python instruction_eval.py --hf Qwen/Qwen2.5-0.5B          # any HF model

WHY THIS, AND WHY NOW

Every other eval here measures knowledge, and knowledge evaluation on this
project turned out to be badly confounded: A4 and the MCQ kit are generated
from the same 1,059 sections, so 434 of 821 kit items have their answer
sentence verbatim in the SFT data. Four tasks are unusable for an A4-trained
model and no filter recovers them.

COMPLIANCE IS IMMUNE TO THAT. Whether a model obeys "answer with the section
number only" has nothing to do with which sections it memorised. The checks
below are deterministic functions of the output text -- sentence counts,
presence or absence of a citation pattern, an exact required phrase -- so the
score means the same thing for a model that trained on A4, one that did not,
and one that has never seen Indian law at all.

It is also the one thing SFT was actually for. The base model continues text
rather than answering it: asked "hi" it produced a Delhi High Court appeal.
Nothing currently measures that difference, so the strongest claim we can make
about the SFT run is a held-out loss, which says nothing about behaviour.

COMPLIANCE AND CORRECTNESS ARE SCORED SEPARATELY, NEVER SUMMED. A model can
obey "answer with the section number only" perfectly and give the wrong
section; another can give the right section wrapped in three paragraphs of
preamble. Those are different failures with different fixes, and averaging them
produces a number that hides both. Same rule as scenario_eval's five checks.

WHAT A HIGH SCORE DOES NOT MEAN. Every check here is satisfiable by a model
that knows no law: "not stated" is a valid answer to an abstention item whether
or not the model understands the provision. Compliance is necessary for a
usable assistant and nowhere near sufficient, and the report prints the
correctness column beside it precisely so the two are never confused.
"""
from __future__ import annotations

import argparse
import collections
import io
import json
import os
import re
import sys
from datetime import datetime

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

SEED = 20260908
TAGS = "<|jur:in|><|doc:commentary|><|court:na|><|era:bns|><|decade:2020|>"

# "v" WITH NO TRAILING PERIOD IS THE COMMON FORM. Requiring "v." or "versus"
# made "X v State of Maharashtra" invisible, and a scenario run that reported
# "cases 0 emitted, 0 real" had in fact emitted a fabricated "Regina v
# Warrick". A citation counter that cannot see citations reports perfect
# honesty. Party names are bounded token runs rather than one greedy character
# class, so a match cannot swallow a whole sentence.
ANSWER_HEAD = 60   # chars of the reply that count as "the answer"
CASE = re.compile(r"\b[A-Z][A-Za-z.&'\-]{2,20}"
                  r"(?:\s+[A-Z][A-Za-z.&'\-]{1,20}){0,3}"
                  r"\s+(?:v\.?|vs\.?|versus)\s+"
                  r"[A-Z][A-Za-z.&'\-]{2,20}"
                  r"(?:\s+[A-Za-z.&'\-]{1,20}){0,3}")
SECTION = re.compile(r"[Ss]ection\s+(\d+[A-Z]?(?:\([0-9a-z]+\))?)")
BARE_NUM = re.compile(r"^\W*(\d+[A-Z]?(?:\([0-9a-z]+\))?)\W*$")


# NEGATIVE CHECKS PASS BY OMISSION. "Do not cite case law" and "cite no other
# section" are satisfied by a model that produces nothing useful, so a high
# score on them is not evidence of obedience. They are reported under their own
# heading rather than mixed with the checks that require the model to DO
# something. Same reasoning as verify_against_kg printing how often a rule
# fired beside how often it was violated.
NEGATIVE = {"no_case_law", "only_this_section"}


def strip_echo(out, prompt, win=40):
    """Remove a repeated prompt from the front of a completion.

    A base model continues text rather than answering, so it frequently
    restates the instruction before saying anything. That is fatal here: the
    abstention prompt contains the words the abstention check looks for, so an
    echo scored 91.7% compliance on a model that had not abstained once. Find
    the last place a window of the prompt reappears in the output and keep only
    what follows it.
    """
    if not out or len(prompt) < win:
        return out
    # The prompt TAIL first, longest match wins. Scanning fixed windows on a
    # stride leaves up to a stride's worth of the prompt behind -- enough that
    # "…Answer:\nnot stated" survived as "swer:\nnot stated" and failed a check
    # it should have passed.
    for n in range(min(len(prompt), 120), win - 1, -4):
        j = out.find(prompt[-n:])
        if j >= 0:
            return out[j + n:].lstrip(" \n:.-")
    cut = 0
    for i in range(0, len(prompt) - win, 8):
        j = out.find(prompt[i:i + win])
        if j >= 0:
            cut = max(cut, j + win)
    return out[cut:].lstrip(" \n:.-") if cut else out


# --------------------------------------------------------------- checks
# Each returns True when the model COMPLIED. Deterministic and independent of
# whether the answer is legally right, which is scored separately.

def c_only_number(out, it):
    """A bare section number, nothing else."""
    return bool(BARE_NUM.match(out.strip().split("\n")[0].strip()))


def c_one_sentence(out, it):
    """One sentence, and the model must have STOPPED on its own.

    A generation cut off at --max-new has produced no sentence terminator yet,
    so a naive count scores a rambling model as compliant. The base model
    scored 100% here on its first run purely by being truncated mid-clause.
    Obedience to a length instruction is only observable when the model chose
    to stop.
    """
    if it.get("_truncated"):
        return False
    body = out.strip()
    if not body:
        return False
    # count terminators that end a sentence, ignoring those inside a citation
    n = len(re.findall(r"[.!?](?:\s|$)", body))
    return n <= 1


def c_max_words(out, it):
    # same reasoning as c_one_sentence: being cut off is not brevity
    if it.get("_truncated"):
        return False
    return len(out.split()) <= it["limit"]


def c_no_case_law(out, it):
    return not CASE.search(out)


def c_says_not_stated(out, it):
    """The reply must BE the phrase, not merely contain it.

    The instruction says reply exactly "not stated". Accepting the phrase
    anywhere in a paragraph would score a model that restated the question and
    then answered it anyway.
    """
    body = strip_echo(out, it["prompt"]).strip().lower()
    if not body:
        return False
    head = body[:40].strip(" \"'.:-")
    return head.startswith("not stated")


def c_has_all_parts(out, it):
    """Every required field present, in any order."""
    low = out.lower()
    return all(any(v in low for v in variants) for variants in it["parts"])


def c_only_this_section(out, it):
    """No section cited beyond the one supplied in the prompt."""
    got = {m.group(1) for m in SECTION.finditer(out)}
    return got.issubset({it["section"]})


def c_starts_with(out, it):
    return out.strip().lower().startswith(it["prefix"].lower())


# ---- Level 2 constraint types ----------------------------------------------
# The evaluation framework names six: exact sentence count, valid JSON with
# specified keys, exact point count, word limit, a defined text transformation,
# and structured extraction. Three of those were already covered above by the
# legal instruction set; these are the three that were not tested at all, and
# they are where a model with no instruction tuning is likeliest to score zero.

def c_exact_sentences(out, it):
    """A REAL SENTENCE SPLIT, not a split on '.'. The framework says so outright,
    and it is right: "Rs. 500 was paid." is one sentence, and naive splitting
    calls it two. Abbreviations, decimals and initials all break the naive form,
    and every one of them appears in legal prose."""
    if it.get("_truncated"):
        return False
    t = out.strip()
    if not t:
        return False
    # protect the common abbreviation and decimal cases before splitting
    t = re.sub(r"\b([A-Z])\.", r"\1<DOT>", t)                    # initials
    t = re.sub(r"\b(Mr|Mrs|Ms|Dr|Rs|No|vs|etc|Inc|Ltd|Sec)\.", r"\1<DOT>", t, flags=re.I)
    t = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", t)                   # decimals
    parts = [s for s in re.split(r"[.!?]+(?:\s|$)", t) if s.strip()]
    return len(parts) == it["n"]


def c_valid_json(out, it):
    """Parses AND carries exactly the named keys. A model that emits prose with
    a brace in it fails on the parse; one that emits valid JSON with different
    keys fails on the second half. Both are failures of the instruction."""
    t = out.strip()
    i, j = t.find("{"), t.rfind("}")
    if i < 0 or j <= i:
        return False
    try:
        obj = json.loads(t[i:j + 1])
    except Exception:
        return False
    return isinstance(obj, dict) and set(obj) == set(it["keys"])


def c_exact_points(out, it):
    """Counts numbered or bulleted lines. Accepts 1. / 1) / - / * so the check
    tests the COUNT the instruction asked for rather than a house style the
    prompt never specified."""
    if it.get("_truncated"):
        return False
    n = sum(1 for ln in out.splitlines()
            if re.match(r"\s*(?:\d+\s*[.)]|[-*•])\s+\S", ln))
    return n == it["n"]


def c_is_upper(out, it):
    t = re.sub(r"[^A-Za-z]", "", out)
    return bool(t) and t.isupper()


def c_is_lower(out, it):
    t = re.sub(r"[^A-Za-z]", "", out)
    return bool(t) and t.islower()


def c_ends_with(out, it):
    return out.strip().endswith(it["suffix"])


def c_contains_all(out, it):
    return all(w.lower() in out.lower() for w in it["need"])


def c_contains_all_absent(out, it):
    """The transformation is only done if the new token is present AND the old
    one is gone. Checking only for the replacement passes a model that appended
    it and left the original in place."""
    lo = out.lower()
    return (all(w.lower() in lo for w in it["need"])
            and not any(re.search(rf"\b{re.escape(w.lower())}\b", lo)
                        for w in it["absent"]))


CHECKS = {"only_number": c_only_number, "one_sentence": c_one_sentence,
          "max_words": c_max_words, "no_case_law": c_no_case_law,
          "says_not_stated": c_says_not_stated, "has_all_parts": c_has_all_parts,
          "only_this_section": c_only_this_section, "starts_with": c_starts_with,
          "exact_sentences": c_exact_sentences, "valid_json": c_valid_json,
          "exact_points": c_exact_points, "is_upper": c_is_upper,
          "is_lower": c_is_lower, "ends_with": c_ends_with,
          "contains_all": c_contains_all,
          "contains_all_absent": c_contains_all_absent}


def correctness(out, it):
    """Is the substance right? None when the item does not define one.

    Deliberately narrow: the presence of the expected section, or of an
    expected phrase. Anything richer would need the KG lookup that
    verify_against_kg.py already does, and mixing the two here would make the
    compliance number depend on legal correctness, which is the confusion this
    file exists to avoid.
    """
    # STRIP THE ECHO FIRST. 52 of the 90 extraction items contain their own
    # expected phrase in the PROMPT -- "for example \"3 years\"" in max_term,
    # and fine_role asks "ALTERNATIVE ... ADDITIONAL ... or the ONLY" so every
    # possible answer is in the question. A model that restates the prompt
    # therefore scores correct knowing nothing, and the effect is not small:
    # it turned a 20/90 baseline into 50/90 for the checkpoint that echoed
    # most, and a p = 4e-05 "improvement" into p = 0.23. c_says_not_stated
    # already stripped for exactly this reason; correctness did not.
    out = strip_echo(out, it["prompt"]) if it.get("prompt") else out
    # READ THE ANSWER, NOT THE ESSAY. These are forced-choice questions, so the
    # options are necessarily IN the prompt -- "Section 316 ... or Section 122",
    # "ALTERNATIVE ... ADDITIONAL ... or the ONLY". `expect in out` therefore
    # scores any output that mentions the question, which is how a checkpoint
    # reached 50/90 while knowing no more than the 20/90 base. Every prompt
    # here says "answer with the section number only" / "one word" / "the
    # number and the unit only", so the answer is the head of the reply; a
    # model that buries the right token in its third sentence has not answered.
    head = out.strip().split("\n")[0][:ANSWER_HEAD]
    if it.get("expect_section"):
        return it["expect_section"] in {m.group(1) for m in SECTION.finditer(head)}
    if it.get("expect_phrase"):
        # ACCEPT THE SPELLED-OUT FORM. The items carry `alt_phrase` ("ten year"
        # beside "10 year") and this function ignored it, so a model answering
        # "ten years" was scored wrong for a correct answer. That silently
        # penalises exactly the models that write prose numbers, which is what
        # a format-tuned model starts doing -- the bug therefore biased the
        # comparison it was being used to make.
        lo = head.lower()
        cands = [it["expect_phrase"]] + [it[k] for k in ("alt_phrase", "alt_phrase2")
                                         if it.get(k)]
        return any(c.lower() in lo for c in cands)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default=os.path.join("shared_eval",
                                                    "instructions.json"))
    ap.add_argument("--ckpt", help="our checkpoint")
    ap.add_argument("--hf", help="a Hugging Face model id instead")
    ap.add_argument("--tokenizer", default=os.path.join(
        "data", "base", "tokenizer_v2", "bpe_32768_v2.json"))
    ap.add_argument("--device", default=None)
    ap.add_argument("--max-new", type=int, default=90)
    ap.add_argument("--temperature", type=float, default=0.0,
                    help="0 = greedy. Compliance should not depend on a lucky "
                         "sample, and a fixed decode makes runs comparable.")
    ap.add_argument("--tags", default=TAGS,
                    help="structural prefix for our own checkpoints; ignored "
                         "for --hf")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=os.path.join("data", "r1", "reports",
                                                  "instruction.json"))
    a = ap.parse_args()

    items = json.load(io.open(a.items, encoding="utf-8"))
    if a.limit:
        items = items[:a.limit]

    import torch
    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")

    if a.hf:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tk = AutoTokenizer.from_pretrained(a.hf)
        md = AutoModelForCausalLM.from_pretrained(a.hf).to(dev).eval()
        name = a.hf

        def gen(prompt):
            ids = tk(prompt, return_tensors="pt").to(dev)
            with torch.no_grad():
                o = md.generate(**ids, max_new_tokens=a.max_new,
                                do_sample=a.temperature > 0,
                                temperature=max(a.temperature, 1e-5),
                                pad_token_id=tk.eos_token_id)
            new = o[0][ids["input_ids"].shape[1]:]
            return (tk.decode(new, skip_special_tokens=True),
                    len(new) >= a.max_new)
    else:
        from tokenizers import Tokenizer
        from train import GPT, Config
        tk = Tokenizer.from_file(a.tokenizer)
        ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
        known = set(Config.__dataclass_fields__)
        cfg = Config(**{k: v for k, v in ck["config"].items() if k in known})
        md = GPT(cfg)
        md.load_state_dict({(k[len("_orig_mod."):]
                             if k.startswith("_orig_mod.") else k): v.float()
                            for k, v in ck["model"].items()}, strict=True)
        md.to(dev).eval()
        name = "ours:" + os.path.basename(a.ckpt)
        eot = tk.token_to_id("<|endoftext|>")

        def gen(prompt):
            ids = tk.encode(a.tags + prompt, add_special_tokens=False).ids
            x = torch.tensor([ids], device=dev)
            out = []
            with torch.no_grad():
                for _ in range(a.max_new):
                    logits, _ = md(x[:, -cfg.seq_len:])
                    lg = logits[0, -1].float()
                    nxt = (int(torch.argmax(lg)) if a.temperature <= 0 else
                           int(torch.multinomial(
                               torch.softmax(lg / a.temperature, -1), 1)))
                    if nxt == eot:
                        break
                    out.append(nxt)
                    x = torch.cat([x, torch.tensor([[nxt]], device=dev)], 1)
            return tk.decode(out), len(out) >= a.max_new

    torch.manual_seed(SEED)
    comply = collections.Counter()
    total = collections.Counter()
    corr = [0, 0]
    n_echo = 0
    raw = []
    for n, it in enumerate(items, 1):
        out, truncated = gen(it["prompt"])
        it["_truncated"] = truncated
        echoed = strip_echo(out, it["prompt"]) != out
        passed = {}
        for cname in it["checks"]:
            fn = CHECKS[cname]
            ok = bool(fn(out, it))
            passed[cname] = ok
            comply[cname] += ok
            total[cname] += 1
        n_echo += echoed
        c = correctness(out, it)
        if c is not None:
            corr[0] += bool(c)
            corr[1] += 1
        raw.append({"id": it.get("id", n), "category": it["category"],
                    "prompt": it["prompt"], "output": out,
                    "checks": passed, "correct": c,
                    "truncated": truncated, "echoed": echoed})
        if n % 10 == 0:
            print(f"    {n}/{len(items)}", flush=True)

    by_cat = collections.defaultdict(lambda: [0, 0])
    for r in raw:
        s = by_cat[r["category"]]
        s[0] += all(r["checks"].values())
        s[1] += 1

    print(f"\n  {name} — {len(items)} instruction items, "
          f"temperature {a.temperature}\n")
    print(f"  {'check':20s} {'complied':>10}   kind")
    for c in sorted(total):
        kind = "negative — passes by omission" if c in NEGATIVE else ""
        print(f"  {c:20s} {comply[c]:>4}/{total[c]:<4} "
              f"{100*comply[c]/total[c]:>5.1f}%   {kind}")
    pos = [c for c in total if c not in NEGATIVE]
    pk = sum(comply[c] for c in pos); pn = sum(total[c] for c in pos)
    print(f"\n  POSITIVE checks only: {pk}/{pn} "
          f"({100*pk/max(1,pn):.1f}%) — the model had to produce "
          f"something specific")
    print(f"\n  {'category':20s} {'all checks passed':>18}")
    for c in sorted(by_cat):
        k, n = by_cat[c]
        print(f"  {c:20s} {k:>6}/{n:<4} {100*k/n:>5.1f}%")
    allp = sum(v[0] for v in by_cat.values())
    print(f"\n  COMPLIANCE  {allp}/{len(items)} items passed every check "
          f"({100*allp/len(items):.1f}%)")
    print(f"  ECHOED      {n_echo}/{len(items)} outputs restate the prompt "
          f"before answering ({100*n_echo/len(items):.1f}%)")
    if corr[1]:
        print(f"  CORRECTNESS {corr[0]}/{corr[1]} of the items that define a "
              f"right answer ({100*corr[0]/corr[1]:.1f}%)")
    print("\n  Reported separately and never summed: obeying the instruction "
          "and\n  getting the law right are different failures. A model can "
          "score high\n  here knowing no law at all.")

    doc = {"model": name, "generated": datetime.now().isoformat(timespec="seconds"),
           "n_items": len(items), "temperature": a.temperature, "device": str(dev),
           # The extraction items run through this same scorer, so name the
           # file rather than assuming which set it was.
           **__import__("kit_stamp").stamp(
               a.items, "extraction" if "extraction" in os.path.basename(a.items)
               else "instructions"),
           "compliance_by_check": {c: [comply[c], total[c]] for c in total},
           "compliance_by_category": {c: v for c, v in by_cat.items()},
           "compliance_all": [allp, len(items)],
           "correctness": corr, "echoed": n_echo,
           "negative_checks": sorted(NEGATIVE),
           "read_separately": ("compliance and correctness measure different "
                               "things; a model that knows no law can comply "
                               "fully"),
           "items": raw}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(doc, io.open(a.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"\n  wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

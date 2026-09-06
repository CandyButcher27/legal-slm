#!/usr/bin/env python3
"""
build_kit_items.py — generate the kit v2 item sets.  [replaces recall:*]

    python build_kit_items.py --out shared_eval_v2

WHY recall:* IS GONE. Kit v1 asked "Section 76 of the BNS provides as follows"
and offered four section texts, each of which opened with its own number --
"76. Assault or use of criminal force...". The answer was literally copyable
from the prompt. Measured on our model, 40 items:

    number kept, mean over all tokens    35.0%    <- as shipped
    number kept, mean of FIRST 6 tokens  72.5%    <- the copy signal, undiluted
    number STRIPPED, mean all tokens     30.0%    <- chance is 25%

So the task leaked the answer AND then diluted the leak across ~60 tokens until
it looked like a hard knowledge task at 35%. Strip the number and the model is
at chance: it has no section-number-to-content binding at all. The task could
never have detected whether the Round 2 corpus addition worked, which was its
only purpose.

TWO LEAK GUARDS, because the first one was not enough.

`no_leak` catches an option copyable verbatim from its prompt. `lexical_leak`
catches the subtler and far more common case: the gold sharing more STEMMED
vocabulary with the prompt than any distractor. Inflection defeated the first
guard entirely -- a prompt saying "A made a false document" against a heading
"Making a false document" shares no 4-gram and contains no exact substring, yet
the answer needs no law at all.

This was found by the gate, not by inspection. Over 1,523 items our model and
gpt2-medium tied at 47.9% and 47.8%. Splitting the SAME items by whether
stemmed overlap gives the answer showed two opposite effects cancelling:

    leaky items   771   ours 53.2%   gpt2 58.6%   -5.4   gpt2 wins
    clean items   723   ours 42.5%   gpt2 36.0%   +6.5   we win

gpt2-medium is the better general language model and wins wherever the answer
is a surface match. Where an arbitrary fact is required, the Indian legal model
wins. Every task is now filtered on the stemmed guard, and heading:* is dropped
outright.

    cloze:<code>     first half of a section -> its true second half, against
                     three second halves from other sections of the same code.
                     No number anywhere. Tests whether the model has SEEN this
                     text, which is exactly what 30x exposure would change.
    code_id          a passage -> which of BNS / BNSS / BSA / IPC it is from.
                     Act names are scrubbed from the passage. Coarser than
                     section recall and plausibly learnable where binding is not.
    heading_match    a provision's body -> its own heading, against three other
                     headings from the same code. Comprehension, not recall.
    punishment       an offence -> the sentence it carries. One hop of the chain
                     task, and useful alone.
    chain            facts -> offence -> section -> punishment, scored per hop
                     GIVEN the correct previous hop, plus unassisted end-to-end.
                     End-to-end alone would be near zero at 332M and teach
                     nothing; the gap between the two localises the break.

All sources are public: GSMS-B bare Acts and the nandhakumarg IPC/BNS table.
Nothing here derives from held-out or gated text.
"""
from __future__ import annotations

import argparse
import ast
import csv
import glob
import io
import json
import os
import random
import re
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

SEED = 20260906
# Old law is kept alongside the 2023 codes, and not as an afterthought. The
# corpus is overwhelmingly IPC/CrPC/Evidence-era text -- CrPC alone appears in
# 10.9% of its Indian judgments -- so old law is where the model's real
# knowledge sits. It is also the CONTROL: adding BNSS at 30x could pull the
# model away from CrPC, and without a matched old-law probe an improvement on
# new law would be indistinguishable from a trade. The design is a 2x2:
#
#                  old law (IPC/CrPC/Evidence)   new law (BNS/BNSS/BSA)
#   Round 1        strong, it trained on this    at chance by construction
#   Round 2        must NOT degrade              should improve
#
# CAVEAT to state wherever old-law numbers are quoted: India Code is IN the
# training corpus at 12x weight, so these measure knowledge of training data,
# not held-out generalisation. That is the right question for "does it know the
# law it was taught", but it is not evidence of generalisation.
INDIA_CODE = os.path.join("data", "base", "clean",
                          "indiacode__central_acts.parquet")
OLD_ACTS = {"crpc": "The Code of Criminal Procedure, 1973",
            "evid": "The Indian Evidence Act, 1872",
            "ipc": "The Indian Penal Code, 1860"}

CODE_NAME = {
    "bns": "Bharatiya Nyaya Sanhita, 2023",
    "bnss": "Bharatiya Nagarik Suraksha Sanhita, 2023",
    "bsa": "Bharatiya Sakshya Adhiniyam, 2023",
    "ipc": "Indian Penal Code, 1860",
    "crpc": "Code of Criminal Procedure, 1973",
    "evid": "Indian Evidence Act, 1872",
}
NEW_CODES = ("bns", "bnss", "bsa")
OLD_CODES = ("ipc", "crpc", "evid")
# Act names would give code_id away for free.
SCRUB = re.compile(
    r"(Bharatiya Nyaya Sanhita|Bharatiya Nagarik Suraksha Sanhita|"
    r"Bharatiya Sakshya Adhiniyam|Indian Penal Code|Code of Criminal Procedure|"
    r"Indian Evidence Act|this Sanhita|this Adhiniyam|this Code|IPC|BNS|BNSS|BSA)"
    r"(,?\s*(18|19|20)\d\d)?", re.I)
LEAD = re.compile(r"^\s*\d+[A-Z]?\.\s*[^\n]{0,120}?\.\s*[—\-–]\s*")
# After SCRUB, IPC bodies opened "this enactment 223 Escape from confinement..."
# while the 2023 codes opened with the provision itself. Strip any residue of a
# section number or scrub artifact from the head of a passage so no source is
# identifiable by its opening.
OPENER = re.compile(
    r"^\s*(?:this (?:enactment|Act)\s*)?[\[\(]?\d+[A-Z]{0,2}[\]\)]?"
    r"\s*[:.\-–—]?\s*")
DOUBLED = re.compile(r"\bof the this (?:enactment|Act)\b", re.I)


def strip_leading_heading(body, title):
    """Drop a marginal heading that the source embedded at the top of the body.

    The IPC descriptions in the mapping table open with the section's own
    heading, so a "what is the marginal heading" item began by stating the
    answer. Worse, the heading present is sometimes NOT the one the table
    records: IPC 370 carries the pre-2013 slave-trading text under the amended
    heading "Trafficking of person", so the passage led with one heading while
    the gold was another. Strip whatever heading-like line opens the body,
    whether or not it matches.
    """
    b = body.strip()
    if title:
        t = title.strip().rstrip(".")
        if b.lower().startswith(t.lower()):
            b = b[len(t):].lstrip(" .—-–:")
    # a short opening run with no verb and no sentence end is a heading
    first = b.split("\n", 1)[0]
    head = " ".join(first.split()[:14])
    if (len(head) < 90 and "." not in head
            and not head.lower().startswith(
                ("whoever", "(1)", "(a)", "no ", "when ", "if ", "every",
                 "any ", "in ", "the "))):
        rest = b[len(first):].lstrip()
        if len(rest) > 150:
            b = rest
    return b.strip()


def usable_passage(t):
    """Reject passages the scrub damaged, and short-title sections.

    Section 1 of every code reads "This Act may be called the ...", which
    after substitution says nothing -- and says the SAME nothing in all
    four codes, so it is an item with no signal dressed as one. A passage
    naming the Act more than twice is scarred for the same reason.
    """
    low = t.lower()
    if "may be called" in low or "short title" in low:
        return False
    if "the this " in low:
        return False
    return low.count("this act") <= 2


def clean_passage(t):
    t = DOUBLED.sub("of this Act", t)
    t = OPENER.sub("", t.strip())
    return t.strip()
PUNISH = re.compile(
    r"(shall be punished with[^.]{10,200}\.|"
    r"punishable with[^.]{10,200}\.)", re.I)


PLACEHOLDER = re.compile(r"\[?\s*(omitted|repealed|rep\.\s*by|\*\*\*)\s*\]?",
                         re.I)


NEXT_SECTION = re.compile(r"(?:^|\n)\s*\d+[A-Z]?\.\s+[A-Z]")
FOOTNOTE = re.compile(r"(\d+\[|\*\*\*|\d+\*)")


def runs_into_next_section(t):
    """The extraction sometimes carries on past the section it belongs to.

    Review found a BSA cloze option ending with the NEXT section's heading,
    "Character when relevant", concatenated to the text. An option that
    contains two provisions has no clean answer."""
    return bool(NEXT_SECTION.search(t[80:]))


def footnote_soup(t, limit=3):
    """India Code keeps amendment history inline as 1[...], *** and 2[...].

    Review flagged a cloze item as unanswerable because several substitutions
    had been elided and it was unclear which the question meant. A passage
    carrying more than a couple of these is not a fair completion task."""
    return len(FOOTNOTE.findall(t)) > limit


def is_placeholder(t):
    """Omitted and repealed provisions carry no content to reason about.

    India Code and the bare Acts keep them as stubs -- "[Omitted]",
    "Rep. by Act 3 of 1951", "***" -- and an item built on one asks the model
    to distinguish nothing from nothing."""
    head = t[:200]
    return bool(PLACEHOLDER.search(head)) or len(t.strip()) < 60


def distinct_options(gold, wrong, tol=0.15):
    """True only if every distractor is genuinely distinguishable from the gold.

    Necessary for `punishment`: many provisions carry word for word the same
    sentence -- "...may extend to three years, or with fine, or with both" --
    so sampling a distractor from another section can reproduce the gold
    exactly. The audit found 23 such items. An item where two options say the
    same thing has no single right answer, and a model cannot be marked wrong
    for choosing the other one."""
    g = " ".join(gold.lower().split())
    for w in wrong:
        x = " ".join(w.lower().split())
        if x == g:
            return False
        if (g in x or x in g) and abs(len(x) - len(g)) / max(len(g), 1) < tol:
            return False
    if len({" ".join(w.lower().split()) for w in wrong}) != len(wrong):
        return False
    return True


SUCCESSOR = {"bnss": "crpc", "bns": "ipc", "bsa": "evid"}


def _shingles(t, k=8):
    w = re.sub(r"[^a-z ]", " ", t.lower()).split()
    return {" ".join(w[i:i + k]) for i in range(max(0, len(w) - k + 1))}


def mark_novelty(codes, thresh=0.5):
    """Flag each 2023 provision as novel, or as a re-enactment of its ancestor.

    MEASURED, NOT ASSUMED: 64% of BNSS is word-for-word CrPC, and 54% of BSA is
    the Evidence Act (BNS is only 13% IPC -- it was rewritten more heavily).
    That has two consequences the eval must respect.

    An item asking which code a passage is from is UNANSWERABLE when the text
    is identical in both; the label is arbitrary and no model could be right.

    And more importantly for Round 2: CrPC is already in the corpus at 12x
    weight, so a model can score above chance on re-enacted BNSS text without
    ever having seen BNSS. Measuring the corpus addition on such passages would
    credit it for knowledge the model already had. Items carry `novel` so the
    two populations can be reported apart.
    """
    for new, old in SUCCESSOR.items():
        if not codes.get(new) or not codes.get(old):
            continue
        anc = set()
        for r in codes[old]:
            anc |= _shingles(r["body"])
        for r in codes[new]:
            sh = _shingles(r["body"])
            overlap = len(sh & anc) / max(1, len(sh))
            r["novel"] = overlap < thresh
            r["ancestor_overlap"] = round(overlap, 3)
    # And the other direction: an old provision re-enacted verbatim in its
    # successor cannot be attributed to one code either.
    for old, new in (("crpc", "bnss"), ("ipc", "bns"), ("evid", "bsa")):
        if not codes.get(old) or not codes.get(new):
            continue
        succ = set()
        for r in codes[new]:
            succ |= _shingles(r["body"])
        for r in codes[old]:
            sh = _shingles(r["body"])
            overlap = len(sh & succ) / max(1, len(sh))
            r["novel"] = overlap < thresh
            r["ancestor_overlap"] = round(overlap, 3)
    return codes


def sentences(t):
    return [s.strip() for s in re.split(r"(?<=[.;])\s+", t) if s.strip()]


def load_codes():
    import eval_code_mapping as E
    out = {}
    for c in ("bns", "bnss", "bsa"):
        rows = E.load_code(c)
        for r in rows:
            r["body"] = LEAD.sub("", r["body"]).strip()
        out[c] = [r for r in rows if len(r["body"]) > 200]
    d = glob.glob(os.path.join(ROOT, "hf_cache", "hub",
                              "datasets--nandhakumarg--IPC_and_BNS_transformation",
                              "snapshots", "*"))
    ipc = []
    if d:
        for row in csv.DictReader(io.open(
                os.path.join(d[0], "IPC and BNS transformation .csv"),
                encoding="utf-8", errors="replace")):
            try:
                r = ast.literal_eval(row["response"])
            except Exception:
                continue
            body = str(r.get("IPC Descriptions", "")).strip()
            if len(body) > 300:
                ipc.append({"num": str(r.get("IPC Section", "")).strip(),
                            "title": str(r.get("IPC Heading", "")).strip(),
                            "body": body})
    # The mapping table's IPC Heading and IPC Descriptions columns are NOT row
    # aligned: 42 of 462 rows pair one section's heading with another's text.
    # IPC 347 carried the text of IPC 316; IPC 85 carried IPC 86's. Any task
    # whose answer is the heading would then be scored against the wrong
    # provision -- confidently stated false law, which for a legal eval is the
    # worst available failure. Same class as the bns_equivalent defect: two
    # columns of equal length are not thereby aligned.
    #
    # India Code is used instead wherever a title must match its body, because
    # there the two come from the same record (line 0 Act, line 1 heading, rest
    # body). The mapping table is still authoritative for IPC->BNS
    # correspondence, which is what it was built for.
    out["ipc_map"] = ipc

    # CrPC and the Evidence Act from India Code. That file is denormalised --
    # one row per sub-clause, each carrying the WHOLE section -- so dedup by
    # (act, heading) or a long section appears hundreds of times.
    if os.path.exists(INDIA_CODE):
        import pyarrow.parquet as pq
        seen = {}
        for b in pq.ParquetFile(INDIA_CODE).iter_batches(
                batch_size=4000, columns=["text"]):
            for t in b.column("text").to_pylist():
                L = t.split("\n")
                if len(L) < 3:
                    continue
                act, head = L[0].strip(), L[1].strip()
                for code, title in OLD_ACTS.items():
                    if act == title and (code, head) not in seen:
                        body = "\n".join(L[2:]).strip()
                        if len(body) > 200:
                            seen[(code, head)] = body
        for code in OLD_ACTS:
            out[code] = [{"num": h, "title": h, "body": b}
                         for (c, h), b in seen.items() if c == code]
    return out


QUOTES = str.maketrans({"“": '"', "”": '"', "‘": "'",
                        "’": "'", "–": "-", "—": "-"})


def leak_norm(t):
    """Fold the differences a reader ignores but string equality does not.

    A definition section opens with the term it defines -- the passage says
    "Counterfeit" with straight quotes while the heading carries curly ones,
    so a containment test saw two different strings where a model sees one.
    """
    return " ".join(t.translate(QUOTES).lower().replace('"', "").split())


_SUF = ("ations", "ation", "ements", "ement", "ings", "ing", "ed", "es",
        "s", "or", "er", "ment")
_STOP = set("the a an of or and to in for by with be is are shall any such "
            "person who whoever which that on at from not no this these those "
            "it he she his her their been have has had may must".split())


def _stem(w):
    w = w.lower()
    for suf in _SUF:
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[:-len(suf)]
    return w


def length_matched(gold, pool, k, rnd, tol=0.45, tries=40):
    """Draw k distractors of similar length to the gold.

    Sections carrying Illustrations are core offences with terse headings --
    "Abettor", "Mischief" -- while the distractor pool is every heading
    including long procedural ones. Gold averaged 35 characters against 51 for
    the options, so "always pick the shortest" scored 51% on illustration:bns
    against a 25% baseline: answerable without reading anything.
    """
    g = len(gold)
    near = [x for x in pool if abs(len(x) - g) <= max(12, tol * g)]
    src = near if len(near) >= k + 2 else pool
    for _ in range(tries):
        cand = rnd.sample(src, k)
        if all(abs(len(c) - g) <= max(18, 0.6 * g) for c in cand):
            return cand
    return rnd.sample(src, k) if len(src) >= k else None


def _content(t):
    return {_stem(w) for w in re.findall(r"[a-zA-Z]+", t.lower())
            if w not in _STOP and len(w) > 3}


def lexical_leak(prompt, choices, margin=0.10):
    """True when the gold shares more STEMMED vocabulary with the prompt than
    any distractor -- so the item is answerable by word matching.

    no_leak() tested exact containment and 4-grams and missed this entirely,
    because inflection defeats both: a prompt saying "A made a false document"
    against a heading "Making a false document" shares no 4-gram and contains
    no exact substring, yet the answer is obvious without knowing any law.
    Measured on kit v2 before this guard: heading tasks 83-95% leaky, cloze
    59-82%, illustration 51-68%. Only code_id (7%) and punishment (5%) were
    clean -- the two tasks needing an arbitrary fact rather than a match.

    That is why gpt2-medium, which knows no Indian law, tied our model at 47.8%
    against 47.9% over 1,523 items.
    """
    p = _content(prompt)
    if not p:
        return False
    sc = [len(p & _content(c)) / max(1, len(_content(c))) for c in choices]
    top = max(sc)
    if top <= 0:
        return False
    second = sorted(sc, reverse=True)[1] if len(sc) > 1 else 0.0
    return sc[0] == top and sc.count(top) == 1 and (top - second) >= margin


def no_leak(prompt, choices, n=5):
    """No option may be recoverable from its own prompt.

    Two checks, because the n-gram one alone has a hole. An option SHORTER than
    n words generates no n-grams at all, so it produced zero hits and passed
    however plainly it appeared in the prompt. That let 48 of 292 heading items
    ship with the gold heading sitting verbatim in the passage -- "Trafficking
    of person" is three words, and the check was looking for four.
    """
    pl = leak_norm(prompt)
    # Direct containment, folded -- but on WORD BOUNDARIES. Plain substring
    # matching fires on numeric options: "23" is inside "2023" and "42" inside
    # "423", so 23 of 300 mapping items were rejected for a cue no model could
    # use. The choices there are bare section numbers and the prompt names both
    # a section and two years.
    inside = [1 if re.search(r"(?<![0-9A-Za-z])" + re.escape(leak_norm(c))
                             + r"(?![0-9A-Za-z])", pl) else 0
              for c in choices]
    if sum(inside) == 1:
        return False
    pw = pl.split()
    grams = {" ".join(pw[i:i + n]) for i in range(max(0, len(pw) - n + 1))}
    hits = []
    for c in choices:
        cw = c.lower().split()
        cg = {" ".join(cw[i:i + n]) for i in range(max(0, len(cw) - n + 1))}
        hits.append(len(grams & cg))
    # a cue only helps if ONE option has it
    return not (max(hits) > 0 and hits.count(max(hits)) == 1)


def cloze_items(code, rows, n, rnd):
    items = []
    pool = [r for r in rows
            if len(sentences(r["body"])) >= 3 and not is_placeholder(r["body"])]
    rnd.shuffle(pool)
    for r in pool:
        s = sentences(clean_passage(r["body"]))
        cut = len(s) // 2
        head, tail = " ".join(s[:cut]), " ".join(s[cut:])
        if len(head) < 70 or len(tail) < 70:
            continue
        if runs_into_next_section(tail) or footnote_soup(head + " " + tail):
            continue
        others = [x for x in pool if x is not r]
        wrong = []
        for w in rnd.sample(others, min(12, len(others))):
            ws = sentences(w["body"])
            t = " ".join(ws[len(ws) // 2:])
            if len(t) > 70 and not runs_into_next_section(t):
                wrong.append(t[:400])
            if len(wrong) == 3:
                break
        if len(wrong) < 3:
            continue
        opts = [tail[:400]] + wrong
        if not distinct_options(opts[0], opts[1:]):
            continue
        order = list(range(4))
        rnd.shuffle(order)
        prompt = head[:900] + " "
        ch = [opts[k] for k in order]
        if not no_leak(prompt, ch):
            continue
        if lexical_leak(prompt, [tail[:400]] + wrong):
            continue
        items.append({"task": f"cloze:{code}", "key": r["num"],
                      "prompt": prompt, "choices": ch,
                      "answer": order.index(0),
                      "novel": bool(r.get("novel", True)),
                      "ancestor_overlap": r.get("ancestor_overlap", 0.0)})
        if len(items) >= n:
            break
    return items


def code_id_items(codes, n, rnd):
    """A passage -> which enactment it is from.

    Distractors are SAMPLED from the other five codes rather than fixed, which
    lets the item set include the pairs that actually matter: BNS against IPC,
    BNSS against CrPC, BSA against the Evidence Act. Each 2023 code re-enacts
    its predecessor with renumbering, so telling them apart is a real test of
    whether the model has the current law rather than only the old.
    """
    items, pool = [], []
    for c, rows in codes.items():
        if c not in CODE_NAME:
            continue
        for r in rows:
            pool.append((c, r))
    rnd.shuffle(pool)
    # the successor of each old code, so the hardest distractor is always offered
    PAIR = {"bns": "ipc", "ipc": "bns", "bnss": "crpc", "crpc": "bnss",
            "bsa": "evid", "evid": "bsa"}
    for c, r in pool:
        body = clean_passage(SCRUB.sub("this Act", r["body"]))[:700]
        if len(body) < 300 or not usable_passage(body) or is_placeholder(body):
            continue
        # identical text under two codes: the label would be arbitrary.
        # code_id needs a stricter bar than the 0.5 used elsewhere -- review
        # found passages at 0.4 overlap that were still verbatim in the parts
        # that matter.
        if not r.get("novel", True) or r.get("ancestor_overlap", 0.0) > 0.25:
            continue
        gold = CODE_NAME[c]
        # always include the counterpart code; fill the rest at random
        must = [CODE_NAME[PAIR[c]]] if PAIR.get(c) in CODE_NAME else []
        rest = [v for k, v in CODE_NAME.items()
                if v != gold and v not in must]
        opts = [gold] + must + rnd.sample(rest, 3 - len(must))
        order = list(range(4))
        rnd.shuffle(order)
        ch = [f" {opts[k]}" for k in order]
        prompt = body.strip() + "\n\nThe provision set out above is from the"
        if not no_leak(prompt, ch, n=4):
            continue
        if lexical_leak(prompt, [gold] + [o for o in opts if o != gold]):
            continue
        items.append({"task": "code_id", "key": f"{c}:{r['num']}",
                      "prompt": prompt, "choices": ch,
                      "answer": order.index(0)})
        if len(items) >= n:
            break
    return items


def heading_items(code, rows, n, rnd):
    items = []
    pool = [r for r in rows if r["title"] and len(r["title"]) > 12
            and not is_placeholder(r["body"])]
    rnd.shuffle(pool)
    for r in pool:
        # exact-string comparison let two headings differing only in
        # whitespace or case both reach one item, so more than one option was
        # correct. Fold before comparing.
        gnorm = leak_norm(r["title"])
        others = [x for x in pool if leak_norm(x["title"]) != gnorm]
        seen_h, wrong = {gnorm}, []
        for w in rnd.sample(others, min(20, len(others))):
            wn = leak_norm(w["title"])
            if wn in seen_h:
                continue
            seen_h.add(wn)
            wrong.append(w["title"])
            if len(wrong) == 3:
                break
        if len(wrong) < 3:
            continue
        opts = [r["title"]] + wrong
        order = list(range(4))
        rnd.shuffle(order)
        body = clean_passage(
            strip_leading_heading(SCRUB.sub("this Act", r["body"]), r["title"])
        )[:700]
        if not usable_passage(body) or is_placeholder(body) or len(body) < 150:
            continue
        # after stripping, the gold must not still be recoverable from the text
        if leak_norm(r["title"]) in leak_norm(body):
            continue
        # definition sections name the term they define, so the heading is
        # always recoverable from the passage
        if r["title"].strip().startswith(("“", '"')) or len(r["title"].split()) < 3:
            continue
        prompt = body.strip() + "\n\nThe marginal heading of this provision is"
        ch = [f" {opts[k]}" for k in order]
        if not no_leak(prompt, ch, n=4):
            continue
        items.append({"task": f"heading:{code}", "key": r["num"],
                      "prompt": prompt, "choices": ch,
                      "answer": order.index(0)})
        if len(items) >= n:
            break
    return items


def punishment_items(rows, n, rnd):
    """Offence heading -> the sentence it carries. Hop 3 of the chain."""
    withp = []
    for r in rows:
        if is_placeholder(r["body"]):
            continue
        found = PUNISH.findall(r["body"])
        # a section prescribing several different sentences cannot be asked
        # about generically -- more than one option would be correct
        if len({" ".join(f.lower().split()) for f in found}) > 1:
            continue
        m = PUNISH.search(r["body"])
        if m and len(m.group(1)) > 40:
            withp.append((r, m.group(1).strip()))
    rnd.shuffle(withp)
    items = []
    for r, p in withp:
        others = [q for q2, q in withp if q != p]
        if len(others) < 3:
            break
        # resample until every option is distinguishable, then give up on
        # this provision rather than emit an unanswerable item
        wrong = None
        for _ in range(12):
            cand = rnd.sample(others, 3)
            if distinct_options(p, cand):
                wrong = cand
                break
        if wrong is None:
            continue
        opts = [p] + wrong
        order = list(range(4))
        rnd.shuffle(order)
        prompt = (f"Under the Bharatiya Nyaya Sanhita, 2023, a person guilty "
                  f"of the offence of {r['title'].lower().rstrip('.')}")
        ch = [f" {opts[k]}" for k in order]
        if not no_leak(prompt, ch, n=4):
            continue
        if lexical_leak(prompt, [p] + wrong):
            continue
        items.append({"task": "punishment", "key": r["num"],
                      "prompt": prompt, "choices": ch,
                      "answer": order.index(0)})
        if len(items) >= n:
            break
    return items


def form_leak(items, head_words=4, thresh=0.60):
    """Return opening n-grams that predict the answer far above base rate.

    no_leak() asks 'can one option be copied from this prompt'. This asks the
    other question: 'does the SHAPE of the prompt give the answer away'. The
    code_id task failed exactly here -- 40 of 42 IPC passages opened
    'this enactment 223' after scrubbing while no other source did.
    """
    from collections import Counter, defaultdict
    by_task = defaultdict(list)
    for i in items:
        by_task[i["task"]].append(i)
    bad = []
    for task, sel in by_task.items():
        base = Counter(i["answer"] for i in sel)
        opener = defaultdict(Counter)
        for i in sel:
            head = " ".join(i["prompt"].split()[:head_words]).lower()
            opener[head][i["answer"]] += 1
        for head, c in opener.items():
            tot = sum(c.values())
            if tot < 8:
                continue
            top, cnt = c.most_common(1)[0]
            expect = base[top] / max(1, len(sel))
            if cnt / tot > thresh and cnt / tot > expect + 0.25:
                bad.append((task, head, tot, round(cnt / tot, 2)))
    return bad


ILL = re.compile(r"\bIllustrations?\b\s*[.\-–—:]*\s*(.+)", re.S | re.I)
ILL_ONE = re.compile(r"\(([a-z])\)\s*(.+?)(?=\([a-z]\)\s|$)", re.S)


def illustration_items(code, rows, n, rnd):
    """Facts -> the provision they illustrate.

    The codes carry worked examples: "A instigates B to cause grievous hurt to
    Z. B, in consequence of the instigation, causes grievous hurt to Z." Each
    is a fact pattern whose correct section is known by construction, so this
    is a genuine facts-to-law task with no hand-written items and no gated
    source. IPC and BNS both carry them, which gives the old/new contrast free.

    Only the illustration is shown -- never the section body, which would give
    the answer away.
    """
    pool = []
    for r in rows:
        m = ILL.search(r["body"])
        if not m:
            continue
        tail = m.group(1).strip()
        parts = [t.strip() for _, t in ILL_ONE.findall(tail)] or [tail]
        for t in parts:
            t = " ".join(t.split())
            if 90 < len(t) < 700:
                pool.append((r, t))
    rnd.shuffle(pool)
    items = []
    heads = sorted({r["title"] for r in rows if r["title"]})
    for r, text in pool:
        if not r["title"] or len(heads) < 5:
            continue
        wrong = length_matched(r["title"],
                               [h for h in heads if h != r["title"]], 3, rnd)
        if not wrong or not distinct_options(r["title"], wrong):
            continue
        opts = [r["title"]] + wrong
        order = list(range(4))
        rnd.shuffle(order)
        prompt = (f"{text}\n\nThese facts illustrate the provision headed")
        ch = [f" {opts[k]}" for k in order]
        if not no_leak(prompt, ch, n=4):
            continue
        if lexical_leak(prompt, [r["title"]] + wrong):
            continue
        items.append({"task": f"illustration:{code}", "key": str(r["num"]),
                      "prompt": prompt, "choices": ch,
                      "answer": order.index(0)})
        if len(items) >= n:
            break
    return items


def chain_section_items(code, rows, n, rnd):
    """Offence name -> its section number. The MIDDLE hop of the chain.

    Multi-step is scored as three hops, not end to end, because an end-to-end
    score on a 332M model would be near zero and localise nothing:

        hop 1  facts   -> offence name     = illustration:*   (exists)
        hop 2  offence -> section number   = THIS             (new)
        hop 3  offence -> punishment       = punishment       (exists)

    Each hop is given the correct previous answer, so a failure names the step
    that broke rather than the chain. The unassisted end-to-end version is the
    scenario task, and the gap between the two is the measurement: a model that
    passes every hop but fails end-to-end cannot carry state across steps.

    The answer is an arbitrary fact -- nothing in "Punishment for murder" tells
    you it is section 103 -- which is the property that made mapping the only
    task to separate the models decisively.
    """
    pool = [r for r in rows
            if r["title"] and len(r["title"]) > 12
            and re.fullmatch(r"\d+[A-Z]?", str(r["num"]) or "")
            and not is_placeholder(r["body"])]
    rnd.shuffle(pool)
    nums = sorted({str(r["num"]) for r in pool})
    items = []
    for r in pool:
        gold = str(r["num"])
        wrong = rnd.sample([x for x in nums if x != gold], 3)
        opts = [gold] + wrong
        order = list(range(4))
        rnd.shuffle(order)
        prompt = (f"Under the {CODE_NAME.get(code, code)}, the offence of "
                  f"{r['title'].lower().rstrip('.')} is dealt with by Section")
        ch = [f" {opts[k]}" for k in order]
        if not no_leak(prompt, ch, n=4):
            continue
        if lexical_leak(prompt, [f" {gold}"] + [f" {w}" for w in wrong]):
            continue
        items.append({"task": f"chain_section:{code}", "key": gold,
                      "prompt": prompt, "choices": ch,
                      "answer": order.index(0)})
        if len(items) >= n:
            break
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="shared_eval_v2")
    ap.add_argument("--n", type=int, default=150)
    a = ap.parse_args()
    rnd = random.Random(SEED)
    os.makedirs(a.out, exist_ok=True)

    codes = mark_novelty(load_codes())
    print("  loaded: " + ", ".join(f"{k} {len(v)}" for k, v in codes.items()))
    for c in SUCCESSOR:
        if codes.get(c):
            nv = sum(1 for r in codes[c] if r["novel"])
            print(f"    {c:5s} novel vs {SUCCESSOR[c]:5s}: {nv:>4}/{len(codes[c])} "
                  f"({100*nv/len(codes[c]):.0f}%) — the rest re-enacts its ancestor")

    items = []
    print("  -- new law (BNS/BNSS/BSA): does Round 2's corpus land? --")
    for c in NEW_CODES:
        got = cloze_items(c, codes[c], a.n, rnd)
        items += got
        print(f"  cloze:{c:5s}        {len(got):>4}")
    print("  -- old law (IPC/CrPC/Evidence): the regression control --")
    for c in OLD_CODES:
        if not codes.get(c):
            continue
        got = cloze_items(c, codes[c], a.n, rnd)
        items += got
        print(f"  cloze:{c:5s}        {len(got):>4}")
    print("  -- shared --")
    got = code_id_items(codes, a.n, rnd)
    items += got
    print(f"  code_id            {len(got):>4}")
    # heading:* is REMOVED, not merely filtered. Measured leakage was 83-95%:
    # the task asks which label fits a passage, and the label's words are in the
    # passage, so it is a word-matching exercise that needs no legal knowledge.
    # gpt2-medium, which knows no Indian law, BEAT us on it -- 70.7% to 53.3%
    # on heading:ipc -- because it is the better general language model and that
    # is the only skill the task rewards. Under the stemmed guard only 5 of 75
    # heading:ipc items survive; a task that cannot produce 20 clean items is
    # not a task.
    print("  heading:*          dropped — 83-95% solvable by word overlap")
    got = punishment_items(codes["bns"], a.n, rnd)
    items += got
    print(f"  punishment         {len(got):>4}   <- chain hop 3")
    for c in ("bns", "ipc"):
        if not codes.get(c):
            continue
        got = chain_section_items(c, codes[c], a.n // 2, rnd)
        items += got
        print(f"  chain_section:{c:4s} {len(got):>4}   <- chain hop 2")
    # mapping:ipc_bns was built in eval_code_mapping and reached the Colab kit
    # but never this one, so the gate was validating the kit WITHOUT its best
    # task. It is the only task that has ever separated the models decisively:
    # 67.3% against 20.7% for gpt2-medium, a +46.6 margin where everything else
    # managed +/-10. It works because the answer is an arbitrary fact -- 302
    # becomes 103 -- that cannot be inferred from the words in the prompt,
    # which is exactly the property the leaky tasks lacked.
    import eval_code_mapping as _E
    got = _E.mapping_items(a.n, SEED)
    items += got
    print(f"  mapping:ipc_bns    {len(got):>4}   <- arbitrary fact, no inference")
    for c in ("bns", "ipc", "bsa"):
        if not codes.get(c):
            continue
        got = illustration_items(c, codes[c], a.n, rnd)
        items += got
        print(f"  illustration:{c:4s} {len(got):>4}   <- facts to law")

    # every item, re-checked: nothing may be solvable by copying
    # The same passage can reach two builders -- a section appearing under two
    # key formats, or an illustration whose parent section is also a cloze
    # source. 37 prompts appeared twice in v3, and 18 of those pairs carried
    # DIFFERENT gold answers: the same question with two correct answers, which
    # is unanswerable and silently corrupts the score.
    byprompt = {}
    deduped, dropped_dup, dropped_conflict = [], 0, 0
    for i in items:
        k = (i["task"], " ".join(i["prompt"].lower().split())[:250])
        prev = byprompt.get(k)
        if prev is None:
            byprompt[k] = i
            deduped.append(i)
            continue
        pg = " ".join(prev["choices"][prev["answer"]].lower().split())
        ig = " ".join(i["choices"][i["answer"]].lower().split())
        if pg != ig:
            # contradictory: neither copy can be trusted, drop both
            deduped.remove(prev)
            byprompt[k] = None
            dropped_conflict += 2
        else:
            dropped_dup += 1
    items = [i for i in deduped if i is not None]
    if dropped_dup or dropped_conflict:
        print(f"  deduplicated: {dropped_dup} repeats removed, "
              f"{dropped_conflict} dropped for contradictory gold")

    # CROSS-TASK DUPLICATES BREAK THE OLD/NEW CONTROL. The 2023 codes re-enact
    # their predecessors, so the same illustration reaches illustration:bns and
    # illustration:ipc, and the same provision reaches cloze:bnss and
    # cloze:crpc -- 24 prompts shared, 18 of them illustration pairs. A model
    # right on one is mechanically right on the other, so comparing new law
    # against old partly compares a task with itself. Keep the OLD-law copy,
    # which is the control, and drop the new-law one: what remains in the new
    # task is then genuinely novel, which is what Round 2 has to move.
    NEWC = ("bns", "bnss", "bsa")
    seen_prompt = {}
    for i in items:
        k = " ".join(i["prompt"].lower().split())
        code = i["task"].split(":")[1] if ":" in i["task"] else ""
        # old law wins ties; among equals, first seen wins
        rank = 1 if code in NEWC else 0
        if k not in seen_prompt or rank < seen_prompt[k][0]:
            seen_prompt[k] = (rank, i)
    kept = {id(v[1]) for v in seen_prompt.values()}
    n_before = len(items)
    items = [i for i in items if id(i) in kept]
    if n_before != len(items):
        print(f"  cross-task duplicates removed: {n_before - len(items)} "
              f"(re-enacted text kept once, on the old-law side)")

    leaky = [i for i in items if not no_leak(i["prompt"], i["choices"])]
    if leaky:
        sys.exit(f"{len(leaky)} items are solvable by copying from the prompt — "
                 f"this is the kit v1 defect, refusing to write")
    forms = form_leak(items)
    if forms:
        for t, h, tot, frac in forms:
            print(f"  FORM LEAK {t}: {h!r} appears {tot}x, "
                  f"{100*frac:.0f}% share one answer")
        sys.exit("a prompt's shape predicts its answer — refusing to write")
    p = os.path.join(a.out, "kit_v2_items.json")
    json.dump(items, io.open(p, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    from collections import Counter
    print(f"\n  {len(items)} items, no copyable cue in any -> {p}")
    print(f"  {dict(Counter(i['task'] for i in items))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

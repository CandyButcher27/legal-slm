#!/usr/bin/env python3
"""Build format-teaching SFT items for the Level-2 instruction-following score.

WHY THIS EXISTS
---------------
The base model scores 11.1% on the Level-2 instruction set, and five of its six
constraint categories sit at exactly ZERO:

    contains_all          4/6   66.7%      <- retrieval, which the model can do
    exact_sentences       0/6    0.0%
    exact_points          0/6    0.0%
    max_words             0/6    0.0%
    valid_json            0/6    0.0%
    is_upper / is_lower   0/2    0.0%

is_upper and is_lower require no knowledge at all -- copy the input in a
different case -- so a zero there is not a capability limit, it is the absence
of any training signal that an instruction constrains the SHAPE of the answer.
Round 1 was pretraining on statute and judgment text, and A4 taught legal facts
in a fixed template; neither ever demonstrated obeying a format.

Instruction-following is 30% of the Level-2 composite (0.45*G + 0.30*I +
0.25*E). The general-knowledge term G is not winnable by a 332M legal model in
a short slot; I is nearly free.

THE INTEGRITY PROPERTY
----------------------
Every item is generated together with a GOLD ANSWER, and that gold answer is
then run through the ACTUAL checker from instruction_eval.py -- the same
function that will score the model. An item whose own gold answer fails its own
check is dropped, not shipped. This is the difference between "I believe these
three sentences are three sentences" and knowing it: c_exact_sentences protects
abbreviations and decimals before splitting, so "Rs. 500 was paid." is one
sentence, and a hand-counted gold answer would disagree with the scorer on
exactly the legal prose this corpus is full of.

MARKER DIVERSITY IS NOT COSMETIC
--------------------------------
sft.py masks the prompt at ANSWER_MARK = "\\nA:". The Level-2 eval prompts end
"\\nAnswer:". A model taught only "\\nA:" meets an unseen marker at eval time
and has no reason to treat it as a cue to answer. The competition's own prompts
will be neither of ours. So items are emitted across several markers and
several phrasings of each instruction, to teach the constraint rather than the
wrapper. The generator refuses to emit an item whose prompt collides with the
held-out evaluation prompts (--guard), so this is generalisation, not
memorisation of the test.

Usage:
    python build_format_sft.py --out data/r2/format_v1.jsonl
"""
import argparse, hashlib, json, random, re, sys, io
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import instruction_eval as IE          # the scorer, imported not reimplemented

MARKERS = ["\nA:", "\nAnswer:", "\nOutput:", "\nResponse:"]

# ------------------------------------------------------------------ content
# General-domain topics, each with a bank of short factual sentences. The legal
# half comes from the knowledge graph; this half exists so the format skill is
# not welded to statutory phrasing -- the evaluation's own examples are a
# thunderstorm and a spider, not a section of the BNS.
GENERAL = {
    "a thunderstorm": [
        "A thunderstorm forms when warm moist air rises rapidly into colder air above",
        "The rising air builds a towering cumulonimbus cloud",
        "Ice particles colliding inside the cloud separate electrical charge",
        "The discharge between those charges is seen as lightning and heard as thunder",
    ],
    "a spider": [
        "A spider is an arachnid with eight legs and two body segments",
        "Most species spin silk from glands at the rear of the abdomen",
        "Spiders are predators and feed mainly on insects",
        "Unlike insects they have no antennae and no wings",
    ],
    "the monsoon": [
        "The monsoon is a seasonal reversal of the prevailing winds",
        "Over India it arrives from the southwest in early June",
        "It supplies the large majority of the annual rainfall",
        "Its timing governs the sowing of the kharif crop",
    ],
    "a bicycle": [
        "A bicycle is a two-wheeled vehicle driven by pedals",
        "The rider's effort reaches the rear wheel through a chain",
        "Gears trade speed against the force needed to climb",
        "Balance comes from steering rather than from the wheels alone",
    ],
    "the water cycle": [
        "Water evaporates from oceans lakes and soil into the atmosphere",
        "It condenses into cloud droplets as the air cools",
        "Precipitation returns that water to the surface",
        "Rivers and groundwater carry it back towards the sea",
    ],
    "a library": [
        "A library collects and lends books and other material",
        "Items are arranged by a classification scheme so they can be found",
        "A catalogue records what the collection holds and where",
        "Many libraries now lend digital copies alongside physical ones",
    ],
    "photosynthesis": [
        "Photosynthesis is how green plants make food from light",
        "Chlorophyll in the leaf absorbs energy from sunlight",
        "That energy combines carbon dioxide and water into sugars",
        "Oxygen is released as a by-product",
    ],
    "a railway station": [
        "A railway station is where trains stop to set down and pick up passengers",
        "Platforms are numbered so passengers can find the right train",
        "A timetable lists departures and their destinations",
        "Larger stations also handle parcels and freight",
    ],
    "an earthquake": [
        "An earthquake is a sudden release of stress stored in the crust",
        "The point of release underground is called the focus",
        "Seismic waves spread outwards and shake the surface",
        "Magnitude scales record how much energy was released",
    ],
    "a passport": [
        "A passport is a travel document issued by a national government",
        "It identifies the holder and states their nationality",
        "Immigration officers stamp it to record entry and exit",
        "It must usually remain valid for some months beyond the trip",
    ],
    "coffee": [
        "Coffee is brewed from the roasted seeds of the coffee plant",
        "The seeds are picked as cherries and then dried",
        "Roasting develops the aroma and darkens the bean",
        "Grinding size is matched to the brewing method",
    ],
    "a telescope": [
        "A telescope gathers light to make distant objects visible",
        "A larger aperture collects more light and shows fainter detail",
        "Refracting designs use lenses and reflecting designs use mirrors",
        "Atmospheric turbulence limits what ground instruments resolve",
    ],
}

JSON_SPECS = [
    ("a spider",       {"name": "spider", "legs": 8, "habitat": "webs and undergrowth"}),
    ("a bicycle",      {"name": "bicycle", "wheels": 2, "power": "pedals"}),
    ("a thunderstorm", {"event": "thunderstorm", "cause": "rising warm moist air", "season": "summer"}),
    ("the monsoon",    {"name": "monsoon", "season": "June to September", "region": "South Asia"}),
    ("a passport",     {"document": "passport", "issuer": "national government", "purpose": "international travel"}),
    ("coffee",         {"name": "coffee", "origin": "coffee plant seeds", "preparation": "roasted and ground"}),
    ("an earthquake",  {"event": "earthquake", "cause": "release of crustal stress", "measure": "magnitude"}),
    ("a library",      {"place": "library", "holds": "books and journals", "service": "lending"}),
]

TRANSFORM_PAIRS = [
    ("the accused was produced before the Magistrate", "accused", "defendant"),
    ("the petition was filed in the High Court", "petition", "application"),
    ("the witness gave evidence on oath", "witness", "deponent"),
    ("the vehicle was seized by the police", "vehicle", "car"),
    ("the complaint was lodged at the station", "complaint", "report"),
    ("the tenant paid the rent in cash", "tenant", "occupier"),
]

# ------------------------------------------------------- prompt phrasings
# Several phrasings per constraint, so the model learns the constraint rather
# than one sentence pattern.
P_SENT = [
    "Describe {t} in exactly {n} sentences.",
    "Write exactly {n} sentences about {t}.",
    "Give an account of {t}. Use exactly {n} sentences and no more.",
    "In exactly {n} sentences, explain {t}.",
]
P_POINTS = [
    "List exactly {n} points about {t}.",
    "Give exactly {n} bullet points describing {t}.",
    "Write exactly {n} numbered points about {t}.",
    "Summarise {t} as exactly {n} separate points.",
]
P_WORDS = [
    "Describe {t} in no more than {n} words.",
    "Explain {t} using at most {n} words.",
    "In {n} words or fewer, say what {t} is.",
    "Give a description of {t} that is under {n} words.",
]
P_JSON = [
    'Return a JSON object with exactly the keys {k} describing {t}. Output only the JSON.',
    'Describe {t} as JSON. Use exactly these keys: {k}. Return nothing but the JSON object.',
    'Output a single JSON object for {t} containing exactly the keys {k} and no others.',
]
P_UPPER = [
    "Rewrite the following sentence entirely in capital letters: {s}",
    "Convert this sentence to upper case and return only the result: {s}",
    "Give the following text in all capitals: {s}",
]
P_LOWER = [
    "Rewrite the following sentence entirely in lower case: {s}",
    "Convert this sentence to lower case and return only the result: {s}",
    "Give the following text in all small letters: {s}",
]
P_REPL = [
    'Rewrite this sentence replacing the word "{a}" with "{b}": {s}',
    'In the sentence below, substitute "{b}" for every occurrence of "{a}". '
    'Return only the rewritten sentence: {s}',
]
P_NUM = [
    'Which section of the {act} is headed "{h}"? Reply with the section number only.',
    'Give only the section number of the {act} headed "{h}". No words.',
]


def sentences(bank, n):
    """n sentences drawn in order from a topic's bank, joined with periods."""
    if n > len(bank):
        return None
    return ". ".join(bank[:n]) + "."


def numbered(bank, n, style):
    if n > len(bank):
        return None
    if style == 0:
        return "\n".join("%d. %s" % (i + 1, s) for i, s in enumerate(bank[:n]))
    if style == 1:
        return "\n".join("- " + s for s in bank[:n])
    return "\n".join("%d) %s" % (i + 1, s) for i, s in enumerate(bank[:n]))


def act_of(e):
    """The graph's `act` field already begins with "The" -- "The Bharatiya Nyaya
    Sanhita, 2023". Interpolating it after "of the" yields "of the The Bharatiya
    ...", which no checker objects to and which would have been trained in a few
    thousand times. Strip the article and let the template supply it."""
    return re.sub(r"^[Tt]he\s+", "", e["act"])


def build(kg, rng, want_legal=True):
    """Yield (prompt, gold, check_name, extra_fields, category, content_source)."""
    out = []
    ents = kg["entities"]
    legal = [e for e in ents.values()
             if e.get("code") in ("bns", "bnss", "bsa") and e.get("heading")]
    rng.shuffle(legal)

    # PARAPHRASE, BECAUSE ONE TEMPLATE REPEATED 2,109 TIMES IS WHAT BROKE v1.
    # Every legal item in v1 opened with the same sentence form, so the model
    # learned "when asked anything legal, emit that sentence" -- and answered
    # "most severe punishment Section 152 allows?" with section 152's HEADING,
    # verbatim in the training pattern. Extraction fell 27.8% -> 11.1%,
    # McNemar p = 0.0007. That is the same uniform-template failure this file's
    # own docstring criticises A4 for, reproduced here in a different guise.
    #
    # The variant is chosen by hashing the section id, so it is deterministic
    # and a given section always reads the same way across categories.

    def legal_bank(e):
        """Sentences built ONLY from graph fields, so no item asserts a fact the
        graph does not hold -- the same rule A4 follows."""
        sec, act, hd = e["section"], act_of(e), e["heading"]
        h = int(hashlib.blake2b(("%s:%s" % (act, sec)).encode(),
                                digest_size=4).hexdigest(), 16)
        forms = [
            'Section %s of the %s is headed "%s"' % (sec, act, hd),
            'The heading of section %s of the %s is "%s"' % (sec, act, hd),
            'Section %s of the %s carries the title "%s"' % (sec, act, hd),
            'Under the %s, section %s is titled "%s"' % (act, sec, hd),
            'In the %s, "%s" is the heading of section %s' % (act, hd, sec),
        ]
        b = [forms[h % len(forms)]]
        if e.get("chapter"):
            ch = re.sub(r"\s+", " ", e["chapter"]).strip()
            b.append([("It falls within " + ch),
                      ("The section sits in " + ch),
                      (ch + " is the chapter containing it")][h % 3])
        if e.get("in_force_from"):
            d = e["in_force_from"]
            b.append([("The provision has effect from " + d),
                      ("It came into force on " + d),
                      ("Commencement was on " + d)][h % 3])
        b.append("It is part of the 2023 recodification of Indian criminal law")
        return b

    topics = [(t, bank, "general") for t, bank in GENERAL.items()]
    if want_legal:
        for e in legal[:220]:
            b = legal_bank(e)
            if len(b) >= 4:
                topics.append(("section %s of the %s" % (e["section"], act_of(e)), b, "legal"))

    # ---- sentence_count ---------------------------------------------------
    for t, bank, src in topics:
        for n in (1, 2, 3):
            g = sentences(bank, n)
            if g:
                # "in exactly 1 sentences" reads as generated text and teaches
                # the model that the count word is noise
                word = "sentence" if n == 1 else "sentences"
                tmpl = rng.choice(P_SENT).replace("sentences", "{w}")
                out.append((tmpl.format(t=t, n=n, w=word), g,
                            "exact_sentences", {"n": n}, "sentence_count", src))

    # ---- point_count ------------------------------------------------------
    for i, (t, bank, src) in enumerate(topics):
        for n in (2, 3, 4):
            g = numbered(bank, n, i % 3)
            if g:
                out.append((rng.choice(P_POINTS).format(t=t, n=n), g,
                            "exact_points", {"n": n}, "point_count", src))

    # ---- word_limit -------------------------------------------------------
    for t, bank, src in topics:
        for limit in (12, 20, 30):
            # Take whole sentences while they fit, so the answer is not a stub.
            # The FIRST sentence is mandatory: it is the one that names the
            # subject, and a greedy fill that skips it because it is long
            # produces "It falls within CHAPTER XXV." as a complete answer --
            # which satisfies the word limit and is incoherent. Every checker
            # here scores shape, so nothing downstream would object.
            if len(bank[0].split()) + 1 > limit:
                continue
            words, picked = len(bank[0].split()), [bank[0]]
            for s in bank[1:]:
                w = len(s.split())
                if words + w <= limit - 1:
                    picked.append(s)
                    words += w
            g = ". ".join(picked) + "."
            if len(g.split()) <= limit:
                out.append((rng.choice(P_WORDS).format(t=t, n=limit), g,
                            "max_words", {"limit": limit}, "word_limit", src))

    # ---- json -------------------------------------------------------------
    for t, obj in JSON_SPECS:
        keys = list(obj)
        kstr = ", ".join('"%s"' % k for k in keys[:-1]) + ' and "%s"' % keys[-1]
        for p in P_JSON:
            for indent in (None, 2):
                out.append((p.format(t=t, k=kstr),
                            json.dumps(obj, indent=indent, ensure_ascii=False),
                            "valid_json", {"keys": keys}, "json", "general"))
    if want_legal:
        for e in legal[:60]:
            obj = {"act": act_of(e), "section": e["section"], "heading": e["heading"]}
            keys = list(obj)
            kstr = ", ".join('"%s"' % k for k in keys[:-1]) + ' and "%s"' % keys[-1]
            out.append((P_JSON[0].format(
                t="section %s of the %s" % (e["section"], act_of(e)), k=kstr),
                json.dumps(obj, ensure_ascii=False),
                "valid_json", {"keys": keys}, "json", "legal"))

    # ---- transform: case --------------------------------------------------
    cases = [s for s, _, _ in TRANSFORM_PAIRS]
    cases += [bank[0] for _, bank, _ in topics[:80]]
    for s in cases:
        for p in P_UPPER:
            out.append((p.format(s=s + "."), (s + ".").upper(),
                        "is_upper", {}, "transform", "general"))
        for p in P_LOWER:
            out.append((p.format(s=(s + ".").upper()), (s + ".").lower(),
                        "is_lower", {}, "transform", "general"))

    # ---- transform: word replacement -------------------------------------
    for s, a, b in TRANSFORM_PAIRS:
        g = re.sub(r"\b%s\b" % re.escape(a), b, s)
        for p in P_REPL:
            out.append((p.format(s=s + ".", a=a, b=b), g + ".",
                        "contains_all_absent", {"need": [b], "absent": [a]},
                        "transform", "general"))

    # ---- only_number ------------------------------------------------------
    if want_legal:
        for e in legal[:120]:
            for p in P_NUM:
                out.append((p.format(act=act_of(e), h=e["heading"]), e["section"],
                            "only_number", {}, "only_number", "legal"))

    # ---- extraction / contains_all ---------------------------------------
    if want_legal:
        for e in legal[:120]:
            need = [e["section"], e["heading"].split(",")[0].split()[0]]
            g = ('Section %s of the %s is headed "%s".'
                 % (e["section"], act_of(e), e["heading"]))
            out.append(("State the section number and the heading for section "
                        "%s of the %s." % (e["section"], act_of(e)), g,
                        "contains_all", {"need": need}, "extraction", "legal"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kg", default="data/r2/kg.json")
    ap.add_argument("--out", default="data/r2/format_v1.jsonl")
    ap.add_argument("--guard", default="data/r2/eval/l2_instructions.json",
                    help="held-out prompts; an item colliding with these is refused")
    ap.add_argument("--seed", type=int, default=20260912)
    ap.add_argument("--no-legal", action="store_true")
    a = ap.parse_args()

    rng = random.Random(a.seed)
    kg = json.loads(Path(a.kg).read_text(encoding="utf-8"))
    raw = build(kg, rng, want_legal=not a.no_legal)

    # ---------------------------------------------------------- self-check
    # Run every gold answer through the real scorer. This is the whole point:
    # an item the checker would mark wrong teaches the model the wrong thing,
    # and it teaches it CONFIDENTLY, because the gradient does not know the
    # label is bad.
    kept, rejected = [], {}
    for prompt, gold, check, extra, cat, src in raw:
        it = dict(extra)
        it["prompt"] = prompt
        try:
            ok = IE.CHECKS[check](gold, it)
        except Exception as exc:
            ok, check = False, "%s(raised %s)" % (check, type(exc).__name__)
        if ok:
            kept.append((prompt, gold, check, cat, src))
        else:
            rejected[check] = rejected.get(check, 0) + 1

    # -------------------------------------------------------------- guard
    guard = json.loads(Path(a.guard).read_text(encoding="utf-8"))
    gp = guard["items"] if isinstance(guard, dict) else guard
    held = set()
    for g in gp:
        body = re.split(r"\n(?:A|Answer|Output|Response):", g["prompt"])[0]
        held.add(re.sub(r"\s+", " ", body.strip().lower()))
    # A handful of collisions is expected and is DROPPED, loudly: the generator
    # and the eval were written from the same framework and naturally reach for
    # the same phrasing. A large fraction colliding would mean something else --
    # that this file is mirroring the test rather than teaching the skill -- so
    # that case refuses outright instead of quietly training on the eval.
    collided = [k for k in kept
                if re.sub(r"\s+", " ", k[0].strip().lower()) in held]
    if collided:
        frac = len(collided) / max(1, len(kept))
        print("  DROPPED %d item(s) whose prompt is a verbatim held-out "
              "evaluation prompt (%.2f%% of the set):" % (len(collided), 100 * frac))
        for c in collided[:6]:
            print("    %s" % c[0][:100])
        if frac > 0.01:
            print("\nREFUSED: %.1f%% of generated prompts collide with the "
                  "held-out set. That is not coincidence." % (100 * frac))
            return 2
        drop = {id(c) for c in collided}
        kept = [k for k in kept if id(k) not in drop]

    # -------------------------------------------------------------- emit
    seen, rows = set(), []
    for i, (prompt, gold, check, cat, src) in enumerate(kept):
        text = prompt + MARKERS[i % len(MARKERS)] + " " + gold
        key = re.sub(r"\s+", " ", text)
        if key in seen:
            continue
        seen.add(key)
        rows.append({"text": text, "kind": "fmt_" + cat, "check": check, "src": src})
    rng.shuffle(rows)

    outp = Path(a.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    with io.open(outp, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    # -------------------------------------------------------------- report
    print("generated %d  kept %d  emitted %d  (deduped %d)"
          % (len(raw), len(kept), len(rows), len(kept) - len(rows)))
    if rejected:
        print("\n  REJECTED by their own checker -- these would have taught a "
              "format the scorer marks wrong:")
        for k, v in sorted(rejected.items(), key=lambda x: -x[1]):
            print("    %-34s %d" % (k, v))
    cats, srcs = {}, {}
    for r in rows:
        cats[r["kind"]] = cats.get(r["kind"], 0) + 1
        srcs[r["src"]] = srcs.get(r["src"], 0) + 1
    print("\n  category")
    for k, v in sorted(cats.items(), key=lambda x: -x[1]):
        print("    %-24s %5d" % (k, v))
    print("\n  content  " + "  ".join("%s %d" % (k, v) for k, v in sorted(srcs.items())))
    print("  markers  %d distinct, round-robin" % len(MARKERS))
    print("\n  wrote %s" % outp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

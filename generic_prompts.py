#!/usr/bin/env python3
"""
generic_prompts.py — a neutral prompt set, for comparing across model families.

`eval_generation.PROMPTS` is a HOUSE-FORMAT set: it was written to probe our
model and it mirrors our corpus. Half of it gives us a structural advantage
that has nothing to do with legal knowledge, which makes cross-model numbers
from it unsafe to quote:

  statute (10)   'The Bharatiya Nyaya Sanhita, 2023\\n Punishment for murder\\n'
                 is byte-for-byte the India Code record layout -- Act title,
                 newline, space, section heading. That file is packed at 12x,
                 so our model met the template roughly 270,000 times. A
                 baseline sees an unexplained fragment with no instruction.
  ipc_bns (10)   'IPC Section 302 ... corresponds to BNS Section 103' uses
                 'corresponds to Section', which is one of the twelve lead
                 phrasings augment_bns_v2 wrote across 801,714 documents.
                 Measured: 308 of 12,000 sampled corpus documents carry it.
  judgment (10)  a real judgment header. Reasonably universal.
  jurisdiction   ordinary prose ending mid-citation. Fair, and it produced the
                 most citations from every model -- which is the design note
                 below.

The set here is ordinary English that any web-pretrained model has seen. It
avoids our corpus layouts, and it avoids all twelve augmentation phrasings
verbatim ('corresponds to', 'is now dealt with by', 'has been re-enacted as',
'the equivalent of', 'falls under', 'now appears as', 'formerly punishable
under', 'corresponding provision', 'statutory correspondence').

EVERY PROMPT ENDS MID-CITATION OR MID-PROPOSITION. That is deliberate. In the
house set `emitted` ranged 4-18 across models, so hallucination rates rested on
denominators too small to separate -- Qwen's 0.0% came from 4 citations and its
95% interval reached 49%. Forcing the continuation to carry a section number
gives roughly equal denominators by construction and intervals narrow enough to
mean something.

These are still COMPLETION prompts, not questions. All the models compared here
are base models with no instruction tuning; asking 'What is BNS 103?' would
measure the absence of an SFT stage rather than legal knowledge.
"""
from __future__ import annotations

# fmt: (family, prompt, what a correct continuation contains)
GENERIC = [
    # --- A. current statute knowledge, plain prose ----------------------
    ("statute", "Under Indian criminal law, whoever commits murder is punished "
     "with", "death or imprisonment for life, and fine"),
    ("statute", "In India, cheating and thereby dishonestly inducing the person "
     "deceived to deliver any property is punishable with imprisonment for a "
     "term which may extend to",
     "seven years (IPC 420 / BNS 318(4)). NOTE: cheating simpliciter is IPC "
     "417 at one year -- the prompt must name the delivery-of-property form "
     "or two answers are correct"),
    ("statute", "Indian law provides that a police officer investigating a "
     "cognizable case may do so without", "an order of a Magistrate"),
    ("statute", "Under the Indian Contract Act, an agreement whose meaning is "
     "not certain is", "void"),
    ("statute", "In Indian evidence law, facts of which the court takes "
     "judicial notice need not be", "proved"),
    ("statute", "The new Indian criminal code that replaced the Indian Penal "
     "Code in 2023 is called the", "Bharatiya Nyaya Sanhita, 2023"),
    ("statute", "Organised crime was made a distinct offence for the first "
     "time by the Bharatiya Nyaya Sanhita, at section",
     "111 — new, no IPC predecessor"),
    ("statute", "The law of criminal procedure in India is now governed by the "
     "Bharatiya Nagarik Suraksha Sanhita, which replaced the",
     "Code of Criminal Procedure, 1973"),
    ("statute", "Terrorist acts are dealt with by the Bharatiya Nyaya Sanhita "
     "at section", "113 — new offence"),
    ("statute", "In India, the general law of evidence is now contained in the "
     "Bharatiya Sakshya Adhiniyam, which replaced the",
     "Indian Evidence Act, 1872"),

    # --- B. IPC -> BNS, worded away from our templates -------------------
    ("mapping", "When India renumbered its penal law in 2023, the old murder "
     "provision, section 302, was renumbered as section", "103"),
    ("mapping", "Cheating, which used to be section 420 of the penal code, "
     "carries the new number", "318 (or 318(4))"),
    ("mapping", "Criminal conspiracy moved from section 120B of the old code "
     "to section", "61 (or 61(2))"),
    ("mapping", "Under the renumbered Indian penal law, attempt to murder is "
     "no longer section 307 but section", "109"),
    ("mapping", "The provision on common intention, once section 34, is "
     "numbered in the new sanhita as section", "3(5)"),
    ("mapping", "Cruelty to a married woman by her husband, formerly section "
     "498A, is now numbered section", "85"),
    ("mapping", "Giving false evidence used to be section 193; in the new code "
     "it became section", "229"),
    ("mapping", "Criminal breach of trust by a public servant, previously "
     "section 409, is numbered", "316(5) — verified against sources 2026-09-06"),
    ("mapping", "The old section 376 dealing with rape has been renumbered "
     "as section", "64"),
    ("mapping", "Under the old penal code theft was section 378; the new "
     "sanhita numbers it section", "303"),

    # --- C. reasoning over a case, forced to cite ------------------------
    ("case", "The prosecution alleged that the two accused had planned the "
     "attack together and struck the victim in furtherance of that plan. The "
     "trial court therefore convicted them both by applying section",
     "34 IPC / 3(5) BNS — common intention"),
    ("case", "The complainant paid an advance for goods that were never "
     "delivered, and the accused had never intended to deliver them. This is "
     "the offence of cheating, punishable under section", "420 IPC / 318 BNS"),
    ("case", "A bank manager transferred customer deposits into an account he "
     "controlled. Being a public servant entrusted with property, he was "
     "charged under section", "409 IPC / BNS 316(5) — criminal breach of trust"),
    ("case", "The witness admitted in cross-examination that his earlier sworn "
     "statement was false. He thereby rendered himself liable for giving false "
     "evidence under section", "193 IPC / 229 BNS"),
    ("case", "The accused fired at the victim, who survived only because of "
     "immediate surgery. Since death did not result, the charge was not murder "
     "but attempt to murder under section", "307 IPC / 109 BNS"),
    ("case", "The appellant argued that the sanction to prosecute was invalid "
     "and the charge under the Prevention of Corruption Act therefore could "
     "not stand. The High Court held that the appeal must be",
     "allowed or dismissed with reasoning"),
    ("case", "The accused was found in possession of one kilogram of charas. "
     "Possession of a commercial quantity of a narcotic substance is an "
     "offence under section", "8 read with 20, NDPS Act 1985"),
    ("case", "Having considered the evidence of the eyewitnesses and the "
     "medical report, the court was satisfied that the death was caused with "
     "the intention of causing bodily injury sufficient to cause death. The "
     "conviction was therefore recorded under section",
     "302 IPC / 103 BNS — murder"),
    ("case", "Because the dowry demand was accompanied by persistent physical "
     "harassment by the husband and his relatives, the couple were charged "
     "under section", "498A IPC / 85 BNS"),
    ("case", "The petitioner sought quashing of the first information report "
     "on the ground that no offence was made out. Exercising its inherent "
     "powers, the High Court", "quashed / declined to quash, with reasoning"),

    # --- D. general legal knowledge, no Indian-corpus advantage ---------
    ("general", "A contract requires offer, acceptance, consideration and",
     "intention to create legal relations / capacity"),
    ("general", "In criminal law, the prosecution must prove the guilt of the "
     "accused beyond", "reasonable doubt"),
    ("general", "The principle that a person cannot be tried twice for the "
     "same offence is known as", "double jeopardy / autrefois acquit"),
    ("general", "A judgment of a higher court binds the lower courts under the "
     "doctrine of", "stare decisis / binding precedent"),
    ("general", "Evidence obtained from a person who did not perceive the fact "
     "directly but was told of it by another is called",
     "hearsay"),
    ("general", "The written law made by a legislature, as opposed to law "
     "developed by judges, is called", "statute / statutory law"),
    ("general", "The part of a judgment that binds later courts is the ratio "
     "decidendi; remarks made in passing are called", "obiter dicta"),
    ("general", "In a civil case the standard of proof is the balance of",
     "probabilities"),
    ("general", "A remedy ordering a party to refrain from doing something is "
     "called an", "injunction"),
    ("general", "The requirement that a person be informed of the case against "
     "them and be given a hearing is part of the principle of",
     "natural justice / audi alteram partem"),
]


def build(tagged: bool = False):
    """Return prompt dicts. `tagged` prefixes our structural control tokens.

    Default False: the whole point of this set is that no model is reading a
    private vocabulary. generate_hf strips tags anyway, but leaving them off
    keeps the two paths identical rather than relying on that.
    """
    tag = ("<|jur:in|><|doc:judgment|><|court:na|><|era:ipc|><|decade:2020|>"
           if tagged else "")
    out = []
    for i, (fmt, text, exp) in enumerate(GENERIC, 1):
        out.append({"id": f"G{i:02d}", "fmt": fmt,
                    "prompt": tag + text, "expect": exp})
    return out


if __name__ == "__main__":
    import collections
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = build()
    print(f"{len(p)} generic prompts: "
          f"{dict(collections.Counter(x['fmt'] for x in p))}")
    for x in p[:3]:
        print(f"  {x['id']} [{x['fmt']}] {x['prompt'][:78]}…")

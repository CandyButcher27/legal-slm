#!/usr/bin/env python3
"""
model_names.py — one canonical name per model.

    from model_names import canon
    canon("Qwen2.5-0.5B")            -> "Qwen/Qwen2.5-0.5B"
    canon("ours:model_bf16.pt")      -> "ours/final.pt"

Six scripts wrote model identifiers independently and none agreed. The same
three models appear across the reports as:

    Qwen/Qwen2.5-0.5B          Qwen2.5-0.5B
    openai-community/gpt2-medium   gpt2-medium
    ours    ours:model_bf16.pt    ours:final.pt    legal-slm-336m

A collator keyed on the model string produces EIGHT ROWS FOR THREE MODELS, and
the duplicates look like separate models with missing measurements rather than
like a naming fault. Nothing in the output would say so.

Canonical form is the full Hugging Face id for external models, and
`ours/<checkpoint>` for ours. `canon` is deliberately conservative: an
unrecognised name passes through unchanged rather than being guessed at, so a
genuinely new model is never silently merged into an existing row.
"""
from __future__ import annotations

import re

# alias -> canonical. Keys are matched case-insensitively after stripping.
ALIASES = {
    "qwen2.5-0.5b": "Qwen/Qwen2.5-0.5B",
    "qwen/qwen2.5-0.5b": "Qwen/Qwen2.5-0.5B",
    "gpt2-medium": "openai-community/gpt2-medium",
    "openai-community/gpt2-medium": "openai-community/gpt2-medium",
    "gpt2": "openai-community/gpt2",
    "openai-community/gpt2": "openai-community/gpt2",
    "smollm2-360m": "HuggingFaceTB/SmolLM2-360M",
    "huggingfacetb/smollm2-360m": "HuggingFaceTB/SmolLM2-360M",
    "pythia-410m": "EleutherAI/pythia-410m",
    "eleutherai/pythia-410m": "EleutherAI/pythia-410m",
    # ours: model_bf16.pt IS final.pt with the optimiser state stripped, so the
    # two names denote one checkpoint and must not become two rows
    "ours": "ours/final.pt",
    "ours/final.pt": "ours/final.pt",
    "ours:final.pt": "ours/final.pt",
    "ours:model_bf16.pt": "ours/final.pt",
    "ours/model_bf16.pt": "ours/final.pt",
    "legal-slm-336m": "ours/final.pt",
    "legalslm/legal-slm-336m": "ours/final.pt",
    "ours-final": "ours/final.pt",
    "ours:predecay.pt": "ours/predecay.pt",
    "ours/predecay.pt": "ours/predecay.pt",
    "predecay.pt": "ours/predecay.pt",
    "final.pt": "ours/final.pt",
}

# models we expect to see, so a report can say what is MISSING rather than only
# what is present
EXPECTED = [
    "ours/final.pt", "ours/predecay.pt",
    "openai-community/gpt2", "openai-community/gpt2-medium",
    "HuggingFaceTB/SmolLM2-360M", "EleutherAI/pythia-410m",
    "Qwen/Qwen2.5-0.5B",
    "Equall/Saul-7B-Base", "AdaptLLM/law-LLM", "Tizzzzy/LawLLM",
    "Pravincoder/pythia-legal-llm-v4",
    # Saul's own base, and a same-size general control. Added to the handout
    # after this list was written, so a missing return did not show as missing
    # -- the report can only name what it was told to expect.
    "mistralai/Mistral-7B-v0.1", "Qwen/Qwen2.5-7B",
    # the SFT family, so an un-run variant is visible rather than absent
    "ours/sft.pt",
]

IS_OURS = re.compile(r"^ours/")


def canon(name):
    """Canonical id, or the input unchanged if unrecognised.

    Unrecognised names pass through on purpose. Guessing would silently merge a
    genuinely new model into an existing row, which is a worse failure than an
    unmatched row that a human can see and fix.
    """
    if not name:
        return name
    k = str(name).strip()
    hit = ALIASES.get(k.lower())
    if hit:
        return hit
    # "ours:something.pt" or "ours/something.pt" not in the table
    m = re.match(r"^ours[:/](.+)$", k, re.I)
    if m:
        return f"ours/{m.group(1)}"
    return k


def is_ours(name):
    return bool(IS_OURS.match(canon(name)))


def short(name):
    """Display form: drop the org prefix, keep ours/ intact."""
    c = canon(name)
    return c if c.startswith("ours/") else c.split("/")[-1]


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    seen = ["Qwen/Qwen2.5-0.5B", "Qwen2.5-0.5B", "openai-community/gpt2-medium",
            "gpt2-medium", "ours", "ours:model_bf16.pt", "ours:final.pt",
            "legal-slm-336m", "ours-final", "Equall/Saul-7B-Base",
            "SomeOrg/brand-new-model"]
    print(f"{'as written':32s} -> canonical")
    for s in seen:
        print(f"  {s:30s} -> {canon(s)}")
    print(f"\n  {len(seen)} strings collapse to "
          f"{len({canon(s) for s in seen})} models")

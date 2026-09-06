#!/usr/bin/env python3
"""
chat.py — an interactive prompt for our own model.

    python chat.py                                  # defaults, CPU
    python chat.py --ckpt data/r1/ckpt/predecay.pt  # the other checkpoint
    python chat.py --tags "<|jur:in|><|doc:statute|><|court:na|><|era:bns|><|decade:2020|>"

Type a prompt, read the completion. `/help` lists the commands.

READ THIS BEFORE JUDGING THE OUTPUT
-----------------------------------

**It is not a chat model.** Round 1 was a single pretraining pass over 12B
tokens of legal text with no instruction tuning and no RLHF. It continues text;
it does not answer questions. "What is the punishment for theft?" invites it to
continue with more questions, because that is what a page of questions looks
like. Write the opening of the answer instead and let it finish:

    good   Theft is punishable under Section 303 of the Bharatiya Nyaya
           Sanhita, 2023, with
    good   IN THE SUPREME COURT OF INDIA CRIMINAL APPELLATE JURISDICTION
    poor   Can you explain what theft means?

**Every training document began with five structural tags**, so a prompt
without them is off-distribution. This script prepends them by default and
`/tags` changes them. They are the model's only handle on what KIND of text it
is producing -- ask for a statute and you get statutory register, ask for a
Supreme Court judgment and you get the cause-title form. `/raw` shows exactly
what is fed in.

**CPU by default, deliberately.** This machine's MX450 bugchecks under sustained
CUDA load -- twice on 2026-09-05, VIDEO_SCHEDULER_INTERNAL_ERROR and
SYSTEM_SERVICE_EXCEPTION, both during GPU evals. `--device cuda` is accepted but
warns. Generation is a full forward per token with no KV cache, so expect a few
tokens per second and keep `/max` modest.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

DEFAULT_TAGS = "<|jur:in|><|doc:judgment|><|court:supreme|><|era:bns|><|decade:2020|>"

JURS = ("in", "us", "au", "ca", "eu", "uk", "wo", "xx")
DOCS = ("judgment", "statute", "bill", "contract", "commentary",
        "instruction", "web")
COURTS = ("supreme", "high", "district", "tribunal", "foreign", "unknown", "na")
ERAS = ("ipc", "bns", "both", "na")
DECADES = ("pre1950", "1950", "1960", "1970", "1980", "1990", "2000", "2010",
           "2020", "unk")

HELP = """
  <text>            complete it
  /tags             show the tag prefix and every legal value
  /tags <string>    set it, e.g. /tags <|jur:in|><|doc:statute|><|court:na|><|era:bns|><|decade:2020|>
  /notags           drop the prefix (off-distribution; useful for comparison)
  /raw              show the exact string and token ids last fed to the model
  /set temp 0.8     sampling temperature (0 = greedy)
  /set top_p 0.9    nucleus cutoff, 1.0 disables
  /set top_k 0      top-k cutoff, 0 disables
  /set rep 1.1      repetition penalty, 1.0 disables
  /max 200          tokens to generate
  /seed 1234        fix the sampler; /seed off for fresh randomness
  /keep on|off      feed the previous exchange back in as context
  /clear            forget the kept context
  /help  /quit
"""


def load(ckpt, tok_path, device):
    import torch
    from tokenizers import Tokenizer
    from train import GPT, Config
    tok = Tokenizer.from_file(tok_path)
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    # Config gained fields after some checkpoints were written; ignore what it
    # does not know rather than dying on an unexpected keyword.
    known = set(Config.__dataclass_fields__)
    cfg = Config(**{k: v for k, v in ck["config"].items() if k in known})
    model = GPT(cfg)
    # torch.compile wraps the model in an OptimizedModule whose state_dict keys
    # are prefixed `_orig_mod.`; the compiled Round 1 checkpoints still carry it
    sd = {(k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k): v.float()
          for k, v in ck["model"].items()}
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()
    n = sum(p.numel() for p in model.parameters())
    return tok, model, cfg, n


def generate(model, cfg, ids, *, max_new, temp, top_p, top_k, rep, device,
             eot_id, on_token):
    """Sample a continuation, calling on_token(id) as each arrives.

    Streams rather than returning at the end: on CPU this is a full forward per
    token, so a 200-token completion takes long enough that silence reads as a
    hang.
    """
    import torch
    x = torch.tensor([ids], device=device)
    out = []
    with torch.no_grad():
        for _ in range(max_new):
            logits, _ = model(x[:, -cfg.seq_len:])
            lg = logits[0, -1].float()

            if rep and rep != 1.0:
                # penalise what has already been said, prompt included: a 332M
                # base model loops badly without this, especially on statutory
                # register where the boilerplate is genuinely repetitive
                for t in set(x[0].tolist()):
                    lg[t] = lg[t] / rep if lg[t] > 0 else lg[t] * rep

            if temp <= 0:
                nxt = int(torch.argmax(lg))
            else:
                lg = lg / temp
                if top_k:
                    kth = torch.topk(lg, min(top_k, lg.numel())).values[-1]
                    lg = lg.masked_fill(lg < kth, float("-inf"))
                probs = torch.softmax(lg, -1)
                if top_p and top_p < 1.0:
                    sp, si = torch.sort(probs, descending=True)
                    cum = torch.cumsum(sp, 0)
                    cut = int(torch.searchsorted(cum, top_p)) + 1
                    keep = si[:cut]
                    mask = torch.zeros_like(probs, dtype=torch.bool)
                    mask[keep] = True
                    probs = probs.masked_fill(~mask, 0.0)
                    probs = probs / probs.sum()
                nxt = int(torch.multinomial(probs, 1))

            if nxt == eot_id:
                break
            out.append(nxt)
            on_token(nxt)
            x = torch.cat([x, torch.tensor([[nxt]], device=device)], dim=1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join("data", "r1", "ckpt",
                                                   "model_bf16.pt"))
    ap.add_argument("--tokenizer", default=os.path.join(
        "data", "base", "tokenizer_v2", "bpe_32768_v2.json"))
    ap.add_argument("--device", default="cpu",
                    help="cpu (default). cuda is accepted but this machine's "
                         "driver bugchecks under sustained CUDA load")
    ap.add_argument("--tags", default=DEFAULT_TAGS)
    ap.add_argument("--no-tags", action="store_true")
    ap.add_argument("--max-new", type=int, default=200)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.92)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--rep", type=float, default=1.12)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--prompt", default=None,
                    help="answer one prompt and exit, for piping")
    a = ap.parse_args()

    import torch
    if a.device.startswith("cuda"):
        print("  WARNING: this machine hard-reset twice under sustained CUDA "
              "load (bugcheck 0x119 and 0x3B). CPU is the safe choice.\n")
    for p in (a.ckpt, a.tokenizer):
        if not os.path.exists(p):
            sys.exit(f"not found: {p}")

    t0 = time.time()
    tok, model, cfg, nparam = load(a.ckpt, a.tokenizer, a.device)
    eot = tok.token_to_id("<|endoftext|>")
    print(f"  {os.path.basename(a.ckpt)} — {nparam/1e6:.1f}M params, "
          f"ctx {cfg.seq_len}, vocab {cfg.vocab}, {a.device}, "
          f"loaded in {time.time()-t0:.1f}s")

    tags = "" if a.no_tags else a.tags
    st = {"temp": a.temp, "top_p": a.top_p, "top_k": a.top_k, "rep": a.rep,
          "max": a.max_new, "keep": False, "seed": a.seed}
    ctx, last_raw = "", ("", [])
    hint = {}

    def check_tags(s):
        """A tag the tokenizer never reserved fragments into seven text tokens
        and silently stops being a control signal, which is invisible in the
        output. Same defect class pack_corpus.validate_tags() guards."""
        bad = []
        i = 0
        while "<|" in s[i:]:
            j = s.index("<|", i)
            k = s.index("|>", j) + 2
            t = s[j:k]
            if tok.token_to_id(t) is None:
                bad.append(t)
            i = k
        return bad

    def run(user):
        nonlocal ctx, last_raw
        text = (ctx + user) if st["keep"] else user
        full = tags + text
        ids = tok.encode(full).ids
        room = cfg.seq_len - st["max"]
        if len(ids) > room:
            ids = ids[-room:]
            print(f"  [prompt truncated to the last {room} tokens]")
        last_raw = (full, ids)
        if st["seed"] is not None:
            torch.manual_seed(st["seed"])
        t = time.time()
        got = []

        def emit(tid):
            got.append(tid)
            # decode incrementally so byte-level pieces join up correctly
            s = tok.decode(got)
            sys.stdout.write(s[emit.n:])
            sys.stdout.flush()
            emit.n = len(s)
        emit.n = 0

        print()
        stopped = False
        try:
            generate(model, cfg, ids, max_new=st["max"], temp=st["temp"],
                     top_p=st["top_p"], top_k=st["top_k"], rep=st["rep"],
                     device=a.device, eot_id=eot, on_token=emit)
        except KeyboardInterrupt:
            # Ctrl-C means "stop THIS generation", not "kill the session". At
            # 1.4 tok/s a 200-token default runs over two minutes, so wanting
            # out of one completion is the normal case, and losing the loaded
            # model to it costs another 12 seconds and the whole session state.
            stopped = True
        dt = time.time() - t
        print(f"\n  [{len(got)} tokens, {dt:.1f}s, "
              f"{len(got)/max(dt,1e-9):.1f} tok/s"
              f"{', interrupted' if stopped else ''}]\n")
        if st["keep"]:
            ctx = (text + tok.decode(got))[-4000:]

    if a.prompt is not None:
        run(a.prompt)
        return 0

    bad = check_tags(tags)
    if bad:
        print(f"  WARNING: {bad} are not reserved tokens and will fragment "
              f"into ordinary text. /tags shows the legal values.")
    print(f"  tags: {tags or '(none)'}")
    print("  base model, not a chat model — write the START of the answer, "
          "not a question. /help for commands.\n")

    while True:
        try:
            line = input("> ").strip()
        except EOFError:
            print()
            return 0
        except KeyboardInterrupt:
            print("\n  (/quit to exit)")
            continue
        if not line:
            continue
        # The first question-shaped or conversational input is the moment the
        # base-model distinction actually bites, and a banner read 30 seconds
        # ago will not be remembered. Say it once, at the point of failure.
        if not line.startswith("/") and not hint.get("shown"):
            low = line.lower()
            if (line.endswith("?") or len(line.split()) <= 3
                    or low.split()[0] in ("what", "why", "how", "who", "when",
                                          "can", "could", "is", "are", "does",
                                          "explain", "tell", "hi", "hello",
                                          "hey", "write", "give")):
                hint["shown"] = True
                print("  [this is a completion model: it continues what you "
                      "type rather than replying to it. For a usable answer, "
                      "write the opening of one --")
                print("   e.g. 'Theft is punishable under Section 303 BNS "
                      "with' rather than 'what is the punishment for theft?']")
        if line in ("/quit", "/exit", "/q"):
            return 0
        if line == "/help":
            print(HELP)
            continue
        if line == "/raw":
            s, ids = last_raw
            print(f"  string ({len(s)} chars): {s!r}")
            print(f"  ids ({len(ids)}): {ids[:40]}"
                  f"{' …' if len(ids) > 40 else ''}")
            print(f"  first 6 decoded singly: "
                  f"{[tok.decode([i]) for i in ids[:6]]}")
            continue
        if line == "/notags":
            tags = ""
            print("  tags off (off-distribution)")
            continue
        if line.startswith("/tags"):
            rest = line[len("/tags"):].strip()
            if not rest:
                print(f"  current: {tags or '(none)'}")
                print(f"  jur    : {', '.join(JURS)}")
                print(f"  doc    : {', '.join(DOCS)}")
                print(f"  court  : {', '.join(COURTS)}")
                print(f"  era    : {', '.join(ERAS)}")
                print(f"  decade : {', '.join(DECADES)}")
            else:
                bad = check_tags(rest)
                if bad:
                    print(f"  refused: {bad} are not reserved tokens")
                else:
                    tags = rest
                    print(f"  tags: {tags}")
            continue
        if line.startswith("/set"):
            try:
                _, k, v = line.split()
                if k not in ("temp", "top_p", "top_k", "rep"):
                    raise ValueError
                st[k] = int(v) if k == "top_k" else float(v)
                print(f"  {k} = {st[k]}")
            except ValueError:
                print("  usage: /set temp|top_p|top_k|rep <number>")
            continue
        if line.startswith("/max"):
            try:
                st["max"] = int(line.split()[1])
                print(f"  max = {st['max']}")
            except (IndexError, ValueError):
                print("  usage: /max 200")
            continue
        if line.startswith("/seed"):
            v = line.split()[1] if len(line.split()) > 1 else ""
            st["seed"] = None if v in ("off", "") else int(v)
            print(f"  seed = {st['seed']}")
            continue
        if line.startswith("/keep"):
            st["keep"] = line.split()[-1] == "on"
            print(f"  keep context = {st['keep']}")
            continue
        if line == "/clear":
            ctx = ""
            print("  context cleared")
            continue
        if line.startswith("/"):
            print("  unknown command; /help")
            continue
        run(line)


if __name__ == "__main__":
    sys.exit(main())

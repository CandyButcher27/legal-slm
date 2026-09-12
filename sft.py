#!/usr/bin/env python3
"""
sft.py — supervised fine-tuning of the legal SLM on grounded A4 items.

    python sft.py --items data/r2/a4_v2.jsonl --ckpt data/r1/ckpt/model_bf16.pt \
                  --out data/r2/ckpt/sft.pt --epochs 3
    python sft.py ... --lora --lora-rank 16          # adapter-only variant
    python sft.py ... --device cpu --limit 200       # smoke test on a laptop

WHY FULL FINE-TUNING IS THE DEFAULT, WITH --lora AS THE ALTERNATIVE

The Day 7 lab uses LoRA and the Day 8 notebook adds QLoRA, both because their
base models are large enough to need them. Ours is 332M -- 0.66 GB in fp16 --
so the arithmetic is different:

    params fp32 1.3 GB + grads 1.3 + Adam 2.6 + activations ~2-4  =  7-9 GB

which fits a free T4's 15.6 GB with room to spare. QLoRA would quantise a
0.66 GB base down to 0.20 GB, saving 3% of the card in exchange for 4-bit
error and dequant overhead on every forward pass. That trade is made for 7B
models, not for one that fits twenty times over.

LoRA is a closer call and is kept behind a flag, because the choice is not
about memory but about what SFT has to teach. LoRA adapts STYLE well; its
update is confined to a low-rank subspace, which makes it weaker at injecting
KNOWLEDGE. Half this dataset is format -- answer in answer-shape -- and half is
binding an offence to its section, which is what `punishment` at 28.3% and
correct-section at 4.5% are actually measuring. Full FT serves the second half
better. Run both and compare; the flag exists so that is one command apart.

LOSS ON THE ANSWER ONLY, FOR Q&A ITEMS

An item shaped "Q: ...\\nA: ..." teaches nothing useful if the model is scored
on predicting the question. --mask-prompt (default on) zeroes the loss up to
and including the "A:" marker, so the gradient comes from the answer. Statement
items have no marker and are trained whole, which is correct: they are
statute-shaped text and the whole sentence is the lesson.

THE BASE CHECKPOINT IS NEVER TOUCHED. Round 1 showed BPB and downstream
accuracy moving in opposite directions, so the SFT model is an addition to the
family, not a replacement: model_bf16.pt stays, sft.pt is written beside it.
Same discipline as --ckpt-prefix on the training side.
"""
from __future__ import annotations

import argparse
import collections
import io
import json
import math
import os
import random
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

TAGS = "<|jur:in|><|doc:statute|><|court:na|><|era:bns|><|decade:2020|>"
TAGS_QA = "<|jur:in|><|doc:commentary|><|court:na|><|era:bns|><|decade:2020|>"
QA_KINDS = {"qa_offence_to_section", "qa_section_to_offence", "qa_punishment",
            "qa_offence_punishment", "qa_mapping", "qa_repealed",
            "qa_contrast", "qa_ancestor", "abstain_sentence", "abstain_served"}
# Format-teaching items (build_format_sft.py) are prompt/answer shaped like the
# qa_* kinds and must be masked the same way, but they are a family rather than
# a fixed list, so they are matched by prefix. Adding them changes nothing for
# any existing item: no pre-existing kind begins with "fmt_".
QA_PREFIXES = ("fmt_",)

# The answer marker is a STRING CONVENTION, not a token. The Level-2 evaluation
# prompts end "\nAnswer:" while training used "\nA:", so a model taught only one
# marker meets an unseen cue at eval time and has no reason to read it as "your
# turn". Items may declare any of these.
ANSWER_MARKS = ("\nA:", "\nAnswer:", "\nOutput:", "\nResponse:")
ANSWER_MARK = ANSWER_MARKS[0]


def is_qa(kind):
    return kind in QA_KINDS or str(kind).startswith(QA_PREFIXES)


def mark_in(text):
    """The EARLIEST answer marker present, or None.

    Earliest by position, not first in the list: a prompt whose instruction
    mentions "Output:" must not have its cut taken there, which would mask the
    answer and train on nothing.
    """
    hits = [(text.find(m), m) for m in ANSWER_MARKS if m in text]
    return min(hits)[1] if hits else None


class LoRALinear:
    """Wraps an nn.Linear with a rank-r update, freezing the original.

    Deliberately minimal and applied only to the attention and FFN projections,
    which is where the published recipes put it. Kept in this file rather than
    pulling in peft: the model is a local nn.Module, not a transformers model,
    so peft's automatic target discovery does not apply to it anyway.
    """

    @staticmethod
    def patch(model, rank, alpha, torch, nn):
        targets, n = [], 0
        for mod in model.modules():
            for name, child in list(mod.named_children()):
                if isinstance(child, nn.Linear) and name in (
                        "attn", "proj", "gate", "up", "down", "fc", "out"):
                    targets.append((mod, name, child))
        for parent, name, lin in targets:
            lin.weight.requires_grad_(False)
            a = nn.Linear(lin.in_features, rank, bias=False)
            b = nn.Linear(rank, lin.out_features, bias=False)
            nn.init.kaiming_uniform_(a.weight, a=math.sqrt(5))
            nn.init.zeros_(b.weight)          # starts as an identity update
            scale = alpha / rank
            orig = lin.forward

            def fwd(x, orig=orig, a=a, b=b, scale=scale):
                return orig(x) + b(a(x)) * scale
            lin.forward = fwd
            lin.add_module("lora_a", a)
            lin.add_module("lora_b", b)
            n += 1
        return n


def build(items, tok, seq_len, mask_prompt, strict=True, add_eot=True):
    """Tokenise each item, returning ids and a per-token loss mask.

    THE MARKER IS A STRING CONVENTION, NOT A TOKEN, so it can drift without
    anything failing. An item typed as Q&A but written with "Answer:" or a
    different newline style would simply train whole: no error, no warning,
    just a weaker signal on the half of the dataset that exists to teach
    answering. That is the same shape as the tag-fragmentation defect, where
    <|era:both|> silently became seven text tokens across 693 documents and
    was invisible in the shards.

    So the two directions are checked and disagreements are fatal by default:
      - a QA_KINDS item WITHOUT the marker cannot be masked
      - a non-QA item WITH the marker is mistyped, and would be masked
        against its own intent
    """
    out, no_mark, unexpected, too_long = [], [], [], 0
    # THE MODEL WAS NEVER TAUGHT TO STOP. Measured on the Level-2 set, 36 of 36
    # generations ran to --max-new without once emitting <|endoftext|>, and the
    # extraction set asked for 5-12 words and got 56-77. Pretraining appended
    # eot, but only between DOCUMENTS, so the model learned it as "a long
    # document ended", never as "the answer is complete". Nothing in this file
    # referenced the token at all, so no amount of format data fed through here
    # could have taught the behaviour that every length and count constraint
    # depends on.
    eot = tok.token_to_id("<|endoftext|>") if add_eot else None
    if add_eot and eot is None:
        raise SystemExit("sft: tokenizer has no <|endoftext|> id; pass --no-eot "
                         "only if you intend to train a model that never stops")
    for it in items:
        kind = it.get("kind")
        qa = is_qa(kind)
        mark = mark_in(it["text"])
        has = mark is not None
        if qa and not has:
            no_mark.append(kind)
        elif has and not qa:
            unexpected.append(kind)
        text = (TAGS_QA if qa else TAGS) + it["text"]
        ids = tok.encode(text, add_special_tokens=False).ids
        if eot is not None:
            ids = ids + [eot]          # trained on, never masked -- see below
        if len(ids) > seq_len:
            too_long += 1
            continue                       # skip rather than truncate an answer
        mask = [1] * len(ids)
        if mask_prompt and has:
            head = (TAGS_QA if qa else TAGS) + \
                it["text"].split(mark)[0] + mark
            cut = len(tok.encode(head, add_special_tokens=False).ids)
            # a cut at or past the end would mask the whole item, training on
            # nothing at all -- silently contributing zero gradient
            if cut >= len(ids):
                no_mark.append(f"{kind}(cut>=len)")
            else:
                mask = [0] * cut + [1] * (len(ids) - cut)
        out.append((ids, mask))

    def summarise(bad):
        c = collections.Counter(bad)
        return ", ".join(f"{k} x{n}" for k, n in c.most_common(6))

    if no_mark or unexpected:
        msg = ["ANSWER MASK MISMATCH — the loss mask would be wrong:"]
        if no_mark:
            msg.append(f"  {len(no_mark)} items typed Q&A but lacking "
                       f"{ANSWER_MARK!r}, so they would train WHOLE and the "
                       f"question would be a target: {summarise(no_mark)}")
        if unexpected:
            msg.append(f"  {len(unexpected)} items NOT typed Q&A but carrying "
                       f"the marker, so they would be masked against their "
                       f"intent: {summarise(unexpected)}")
        msg.append("  Fix the generator or QA_KINDS, or pass --no-strict-mask "
                   "to proceed deliberately.")
        text = "\n".join(msg)
        if strict:
            raise SystemExit(text)
        print("  WARNING: " + text)
    if too_long:
        print(f"  {too_long} items skipped as longer than --seq-len "
              f"{seq_len} (not truncated)")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default=os.path.join("data", "r2", "a4_v2.jsonl"))
    ap.add_argument("--ckpt", default=os.path.join("data", "r1", "ckpt",
                                                   "model_bf16.pt"))
    ap.add_argument("--tokenizer", default=os.path.join(
        "data", "base", "tokenizer_v2", "bpe_32768_v2.json"))
    ap.add_argument("--out", default=os.path.join("data", "r2", "ckpt", "sft.pt"))
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch", type=int, default=4,
                    help="MICRO batch. Padding is the real memory driver: "
                         "batches are padded to their longest member, so one "
                         "512-token bare_act row makes the whole batch 8x512 "
                         "and a 14.5 GB T4 runs out.")
    ap.add_argument("--grad-accum", type=int, default=2,
                    help="steps accumulated before an optimizer step, so a "
                         "small micro batch keeps the same effective batch")
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--lora", action="store_true")
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-train-embed", action="store_true",
                    help="also train the token embedding under --lora. With "
                         "tied weights that is the output head as well, so it "
                         "adds 33.5M trainable parameters and stops being LoRA "
                         "in any meaningful sense.")
    ap.add_argument("--no-eot", dest="add_eot", action="store_false",
                    default=True,
                    help="do NOT append <|endoftext|> to each item. The default "
                         "appends it and trains on it, which is what teaches the "
                         "model to stop; without it every length-constrained "
                         "check fails by construction.")
    ap.add_argument("--mask-prompt", action="store_true", default=True)
    ap.add_argument("--no-mask-prompt", dest="mask_prompt", action="store_false")
    ap.add_argument("--no-strict-mask", dest="strict_mask",
                    action="store_false", default=True,
                    help="downgrade the answer-mask mismatch check from fatal to a warning")
    ap.add_argument("--device", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=20260907)
    ap.add_argument("--hf-repo", default=None,
                    help="push the checkpoint here as it is produced. A COLAB "
                         "RUNTIME IS DELETED WITH NO WARNING, so a local-only "
                         "--out is a file that may not exist in an hour. The "
                         "target is write-probed before training starts, not "
                         "after: a misconfigured repo is knowable at second "
                         "zero, and discovering it at the end means the run "
                         "happened and nothing was kept.")
    ap.add_argument("--push-every", type=int, default=0,
                    help="also push every N steps, not only at the end")
    ap.add_argument("--holdout", type=int, default=256,
                    help="items never trained on, for a before/after number")
    a = ap.parse_args()

    import torch
    import torch.nn as nn
    from tokenizers import Tokenizer
    from train import GPT, Config

    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = Tokenizer.from_file(a.tokenizer)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    known = set(Config.__dataclass_fields__)
    cfg = Config(**{k: v for k, v in ck["config"].items() if k in known})
    model = GPT(cfg)
    sd = {(k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k): v.float()
          for k, v in ck["model"].items()}
    model.load_state_dict(sd, strict=True)
    model.to(dev)

    if a.lora:
        # FREEZE EVERYTHING FIRST. patch() only froze the Linears it wrapped,
        # which left the token embedding trainable -- 33.55M of the 40.24M that
        # a first run reported as "LoRA", and with tied weights that is the
        # output head too. That is not LoRA, it is LoRA plus a full embedding
        # finetune, and it would have made the memory story and the
        # full-FT-vs-LoRA comparison both meaningless.
        for p in model.parameters():
            p.requires_grad_(False)
        n = LoRALinear.patch(model, a.lora_rank, a.lora_alpha, torch, nn)
        for nm, p in model.named_parameters():
            if "lora_a" in nm or "lora_b" in nm:
                p.requires_grad_(True)
        if a.lora_train_embed:
            model.tok.weight.requires_grad_(True)
        model.to(dev)
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"  {os.path.basename(a.ckpt)} -> {n_all/1e6:.1f}M params, {dev}")
    if a.lora:
        print(f"  LoRA rank {a.lora_rank} on {n} projections: "
              f"{n_train/1e6:.2f}M trainable ({100*n_train/n_all:.2f}%)")
    else:
        print(f"  full fine-tuning: {n_train/1e6:.1f}M trainable (100%)")

    if a.hf_repo:
        from train import ensure_repo, push as hf_push
        ensure_repo(a.hf_repo)

    rows = [json.loads(l) for l in io.open(a.items, encoding="utf-8")]
    rnd = random.Random(a.seed)
    rnd.shuffle(rows)
    if a.limit:
        rows = rows[:a.limit]
    held, rows = rows[:a.holdout], rows[a.holdout:]
    data = build(rows, tok, a.seq_len, a.mask_prompt, a.strict_mask, a.add_eot)
    hold = build(held, tok, a.seq_len, a.mask_prompt, a.strict_mask, a.add_eot)
    print(f"  {len(data):,} training items, {len(hold):,} held out "
          f"({'answer-only loss' if a.mask_prompt else 'whole-sequence loss'})")

    def batches(ds, bs, shuffle=True, bucket=64):
        """Length-bucketed. Items vary from ~30 to 512 tokens, and a batch is
        padded to its longest member, so random batching spends most of its
        memory and compute on padding -- and one long row is enough to OOM.
        Shuffling in windows and sorting inside each window keeps the order
        random at the scale that matters while making batches homogeneous."""
        idx = list(range(len(ds)))
        if shuffle:
            rnd.shuffle(idx)
            win = bs * bucket
            idx = [j for k in range(0, len(idx), win)
                   for j in sorted(idx[k:k + win], key=lambda z: len(ds[z][0]))]
        else:
            idx = sorted(idx, key=lambda z: len(ds[z][0]))
        # FORM batches from the sorted order, then SHUFFLE THE BATCH ORDER.
        # Bucketing alone made batches homogeneous by length, and length
        # correlates with kind here -- bare_act and brief are long, the Q&A
        # forms are short. So every optimizer step pushed toward one item type,
        # and the short-to-long sweep repeated inside each window became a
        # curriculum nobody designed. Worse, under a cosine schedule it hands
        # systematically different learning rates to different kinds.
        # Shuffling the batches keeps the padding win and removes the ordering.
        groups = [idx[i:i + bs] for i in range(0, len(idx), bs)]
        if shuffle:
            rnd.shuffle(groups)
        for group in groups:
            chunk = [ds[j] for j in group]
            L = max(len(c[0]) for c in chunk)
            x = torch.zeros(len(chunk), L, dtype=torch.long)
            m = torch.zeros(len(chunk), L, dtype=torch.float)
            for k, (ids, msk) in enumerate(chunk):
                x[k, :len(ids)] = torch.tensor(ids)
                m[k, :len(msk)] = torch.tensor(msk, dtype=torch.float)
            yield x.to(dev), m.to(dev)

    @torch.no_grad()
    def heldout_loss():
        model.eval()
        tot = cnt = 0.0
        for x, m in batches(hold, a.batch, shuffle=False):
            logits, _ = model(x[:, :-1])
            tgt, mm = x[:, 1:], m[:, 1:]
            ls = nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)), tgt.reshape(-1),
                reduction="none").reshape(tgt.shape)
            tot += float((ls * mm).sum())
            cnt += float(mm.sum())
        model.train()
        return tot / max(1e-9, cnt)

    opt = torch.optim.AdamW(trainable, lr=a.lr, weight_decay=0.0,
                            betas=(0.9, 0.95))
    steps_total = max(1, int(a.epochs * math.ceil(
        len(data) / (a.batch * a.grad_accum))))
    print(f"  {steps_total:,} optimizer steps, lr {a.lr}, micro-batch "
          f"{a.batch} x accum {a.grad_accum} = {a.batch * a.grad_accum} "
          f"effective\n")

    def merged_state():
        """State dict with any LoRA update FOLDED INTO the base weights.

        Without this a --lora checkpoint carries lora_a/lora_b keys and every
        evaluator in this project loads with strict=True, so the checkpoint is
        unloadable -- a sweep would train three variants and be unable to score
        any of them.

        The update is W + (B @ A) * alpha/rank, matching LoRALinear.patch's
        forward exactly: a maps in->rank, b maps rank->out, so b.weight @
        a.weight has the shape of lin.weight.

        The adapter tensors are ALSO kept, separately, under "lora". Merging is
        lossy in one specific way that matters here: it fixes alpha at training
        time, and alpha is the dial between format compliance and retained
        knowledge. Keeping the factors lets a later pass re-merge at any alpha
        and sweep that trade-off without retraining.
        """
        sd = {k: v for k, v in model.state_dict().items()
              if ".lora_a." not in k and ".lora_b." not in k}
        adapters = {}
        if a.lora:
            scale = a.lora_alpha / a.lora_rank
            for name, mod in model.named_modules():
                A = getattr(mod, "lora_a", None)
                B = getattr(mod, "lora_b", None)
                if A is None or B is None:
                    continue
                key = name + ".weight"
                if key not in sd:
                    raise SystemExit("lora merge: no base weight for " + name)
                delta = (B.weight.detach().float() @ A.weight.detach().float()) * scale
                if delta.shape != sd[key].shape:
                    raise SystemExit("lora merge: shape %s vs %s for %s"
                                     % (tuple(delta.shape), tuple(sd[key].shape), name))
                sd[key] = (sd[key].float() + delta)
                adapters[name] = {"a": A.weight.detach().to(torch.bfloat16),
                                  "b": B.weight.detach().to(torch.bfloat16)}
        return sd, adapters

    def save(path, note=None):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        sd, adapters = merged_state()
        torch.save({"model": {k: v.to(torch.bfloat16) for k, v in sd.items()},
                    "lora": adapters or None,
                    "lora_scale": (a.lora_alpha / a.lora_rank) if a.lora else None,
                    "config": ck["config"], "sft": dict(
                        items=a.items, n_train=len(data), epochs=a.epochs,
                        lr=a.lr, lora=bool(a.lora),
                        lora_rank=a.lora_rank if a.lora else None,
                        mask_prompt=a.mask_prompt, base=a.ckpt,
                        note=note or "")}, path)
        return path

    before = heldout_loss()
    print(f"  held-out loss BEFORE: {before:.4f}")

    step, micro, t0 = 0, 0, time.time()
    acc_loss, ema, step_loss = 0.0, None, float("nan")
    model.train()
    done = False
    while not done:
        for x, m in batches(data, a.batch):
            lr = a.lr * min(1.0, (step + 1) / max(1, a.warmup))
            lr *= 0.5 * (1 + math.cos(math.pi * min(1.0, step / steps_total)))
            for g in opt.param_groups:
                g["lr"] = lr
            logits, _ = model(x[:, :-1])
            tgt, mm = x[:, 1:], m[:, 1:]
            ls = nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)), tgt.reshape(-1),
                reduction="none").reshape(tgt.shape)
            loss = (ls * mm).sum() / mm.sum().clamp(min=1)
            (loss / a.grad_accum).backward()
            acc_loss += loss.detach().item()
            micro += 1
            if micro % a.grad_accum:
                continue
            # REPORT THE OPTIMIZER STEP, NOT THE LAST MICRO-BATCH. Printing the
            # final micro-batch made the trace swing 0.15 to 1.53 between
            # adjacent logged steps, which reads as instability and is nothing
            # of the kind: length bucketing puts similar items together, so one
            # micro-batch is all short identity lines and the next all bare_act
            # statute. The gradient that actually moved the weights came from
            # grad_accum batches, and that average is far steadier. An EMA is
            # printed beside it because even the step average is noisy on a
            # dataset with this much per-kind difficulty spread.
            step_loss = acc_loss / a.grad_accum
            acc_loss = 0.0
            ema = step_loss if ema is None else 0.95 * ema + 0.05 * step_loss
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 50 == 0:
                print(f"    step {step:>5}/{steps_total}  loss {step_loss:.4f}"
                      f"  ema {ema:.4f}  lr {lr:.2e}  "
                      f"{(time.time()-t0)/step:.2f}s/step", flush=True)
            if a.push_every and step % a.push_every == 0 and a.hf_repo:
                save(a.out, note=f"in progress, step {step}")
                hf_push(a.hf_repo, a.out)
                print(f"    pushed at step {step}", flush=True)
            if step >= steps_total:
                done = True
                break

    after = heldout_loss()
    print(f"\n  held-out loss AFTER : {after:.4f}  "
          f"({after - before:+.4f})")

    save(a.out, note=f"complete: {before:.4f} -> {after:.4f}")
    print(f"  wrote {a.out} ({os.path.getsize(a.out)/1e9:.2f} GB)")
    if a.hf_repo:
        ok = hf_push(a.hf_repo, a.out)
        print(f"  pushed to {a.hf_repo}: {'OK' if ok else 'FAILED — the file '
              'is still on local disk, copy it off before the runtime ends'}")
    print(f"  base checkpoint untouched: {a.ckpt}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

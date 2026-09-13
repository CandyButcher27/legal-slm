#!/usr/bin/env python3
"""
train.py — pretrain the legal SLM from packed uint16 shards.

    # local proxy, proves the loop runs, checkpoints and resumes
    python train.py --tiny --out runs/proxy --max-minutes 3

    # slot 1 on the H100
    python train.py --shards data/shards --tokenizer data/tokenizer/bpe_32768.json \
        --out ckpt/slot1 --end-by 2026-09-04T03:30 --hf-repo <org>/legal-slm-300m

    # slot 2, continuing slot 1
    python train.py --resume ckpt/slot1/predecay.pt --end-by 2026-09-08T00:30 ...

THE SCHEDULE IS WALL-CLOCK, NOT STEP-COUNT. Compute is a fixed 20-hour block
that is killed on the clock, and the step count that fits is unknown until MFU
is measured on the box. A cosine schedule needs the total step count up front;
get it wrong and the run ends at a high learning rate, which is materially
worse than a completed schedule. WSD (warmup-stable-decay) needs only a
decision about when to start decaying, so `--end-by` drives it directly: decay
occupies the final `--decay-frac` of the remaining wall time and finishes
before the kill.

TWO SLOTS, ONE MODEL. Slot 1 saves `predecay.pt` immediately before decay
begins, then decays and saves `final.pt`. That yields a usable model at the end
of slot 1 *and* lets slot 2 resume from `predecay.pt`, continue the stable
phase on an improved corpus, and decay at its own end. Cosine cannot do this.

bf16 COMPUTE, fp32 TRUTH. Parameters and optimizer state stay fp32; forward and
backward run under bfloat16 autocast. bf16 rather than fp16 because it keeps
fp32's 8-bit exponent, so gradients spanning many orders of magnitude neither
overflow nor underflow and no loss scaler is needed. fp8 is deliberately not
used: its 2x is peak FLOPs, our GEMMs at d_model=1024 are small enough to be
bandwidth-bound, it needs Transformer Engine and per-tensor scaling, and a
divergence traced to fp8 at hour six is unrecoverable when there is no second
run.

TWO GATES. At the end of calibration the measured MFU must clear
`--min-mfu`, and at `--gate-step` the loss must have fallen below its own
early average. Failing either aborts in minutes rather than burning the block.
"""
from __future__ import annotations

import argparse
import glob
import io
import json
import math
import os
import sys
import time
from dataclasses import dataclass, asdict
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


# ----------------------------------------------------------------- model

@dataclass
class Config:
    vocab: int = 32768
    d_model: int = 1024
    n_layer: int = 24
    n_head: int = 16
    seq_len: int = 1024
    dropout: float = 0.0          # no dropout: single epoch over a large corpus
    # THE FOUR UPGRADES THE DAY 6 LECTURE SAYS EVERY MODERN SLM SHIPS (p14):
    # RMSNorm, RoPE, SwiGLU and GQA, alongside the tied embeddings we already
    # had. `arch="legacy"` restores the original LayerNorm / learned-position /
    # GELU-FFN / full-MHA stack so the two can be compared on the same shards
    # rather than argued about.
    arch: str = "modern"          # "modern" | "legacy"
    n_kv_head: int = 4            # GQA: 16 query heads share 4 K/V heads
    ffn_hidden: int = 3200        # SwiGLU uses three matrices, not two
    rope_base: float = 10000.0


class RMSNorm(nn.Module):
    """No mean subtraction, no bias — one scale per channel.

    Cheaper than LayerNorm for the same effect in a pre-norm transformer:
    the mean-centring LayerNorm performs is redundant when the residual stream
    is already centred by construction.
    """

    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        dt = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * self.weight.float()).to(dt)


def rope_tables(d_head, seq_len, base, device, dtype):
    """cos/sin lookup for rotary embeddings, shaped [1, 1, T, d_head]."""
    inv = 1.0 / (base ** (torch.arange(0, d_head, 2, device=device).float()
                          / d_head))
    t = torch.arange(seq_len, device=device).float()
    f = torch.outer(t, inv)                       # [T, d_head/2]
    emb = torch.cat((f, f), dim=-1)               # [T, d_head]
    return emb.cos().to(dtype)[None, None], emb.sin().to(dtype)[None, None]


def apply_rope(x, cos, sin):
    """Rotate q or k in place of adding a learned position vector.

    Position enters through a rotation of the query and key, so nothing about
    position is learned and the relative offset between two tokens is what the
    dot product sees. Split-half convention, as in Llama.
    """
    d = x.shape[-1]
    x1, x2 = x[..., : d // 2], x[..., d // 2:]
    rot = torch.cat((-x2, x1), dim=-1)
    return x * cos[..., :x.shape[-2], :] + rot * sin[..., :x.shape[-2], :]


class Block(nn.Module):
    """Pre-norm transformer block, modern or legacy depending on cfg.arch."""

    def __init__(self, c: Config):
        super().__init__()
        self.arch = c.arch
        self.n_head = c.n_head
        self.d_head = c.d_model // c.n_head
        Norm = RMSNorm if c.arch == "modern" else nn.LayerNorm
        self.ln1 = Norm(c.d_model)
        self.ln2 = Norm(c.d_model)

        if c.arch == "modern":
            # GQA: full-width queries, narrow shared K/V. Cuts the projection
            # from 3*d^2 to d*(d + 2*kv*d_head) and shrinks the inference KV
            # cache by n_head/n_kv_head — 4x here.
            self.n_kv = c.n_kv_head
            self.attn = nn.Linear(
                c.d_model, c.d_model + 2 * self.n_kv * self.d_head, bias=False)
            self.proj = nn.Linear(c.d_model, c.d_model, bias=False)
            # SwiGLU: gate and up projections, multiplied, then down.
            self.gate = nn.Linear(c.d_model, c.ffn_hidden, bias=False)
            self.up = nn.Linear(c.d_model, c.ffn_hidden, bias=False)
            self.down = nn.Linear(c.ffn_hidden, c.d_model, bias=False)
        else:
            self.attn = nn.Linear(c.d_model, 3 * c.d_model, bias=False)
            self.proj = nn.Linear(c.d_model, c.d_model, bias=False)
            self.fc = nn.Linear(c.d_model, 4 * c.d_model, bias=False)
            self.out = nn.Linear(4 * c.d_model, c.d_model, bias=False)

    def forward(self, x, cos=None, sin=None):
        B, T, C = x.shape
        h = self.ln1(x)
        if self.arch == "modern":
            qs = C
            ks = self.n_kv * self.d_head
            q, k, v = self.attn(h).split([qs, ks, ks], dim=2)
            q = q.view(B, T, self.n_head, self.d_head).transpose(1, 2)
            k = k.view(B, T, self.n_kv, self.d_head).transpose(1, 2)
            v = v.view(B, T, self.n_kv, self.d_head).transpose(1, 2)
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
            # enable_gqa lets SDPA broadcast the K/V heads without materialising
            # the expanded tensors; older builds need the explicit repeat.
            try:
                a = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                                   enable_gqa=True)
            except TypeError:
                rep = self.n_head // self.n_kv
                a = F.scaled_dot_product_attention(
                    q, k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1),
                    is_causal=True)
            x = x + self.proj(a.transpose(1, 2).contiguous().view(B, T, C))
            g = self.ln2(x)
            x = x + self.down(F.silu(self.gate(g)) * self.up(g))
        else:
            q, k, v = self.attn(h).split(C, dim=2)
            q = q.view(B, T, self.n_head, self.d_head).transpose(1, 2)
            k = k.view(B, T, self.n_head, self.d_head).transpose(1, 2)
            v = v.view(B, T, self.n_head, self.d_head).transpose(1, 2)
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + self.proj(a.transpose(1, 2).contiguous().view(B, T, C))
            x = x + self.out(F.gelu(self.fc(self.ln2(x)), approximate="tanh"))
        return x


class GPT(nn.Module):
    """Decoder-only transformer with tied embeddings.

    The token embedding is the only vocabulary-sized parameter; logits come
    from the transposed embedding, never a separate head. At 32K vocab and
    d_model 1024 that saves 33.6M parameters, 10% of the model.
    """

    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        self.tok = nn.Embedding(c.vocab, c.d_model)
        # RoPE carries position through a rotation, so there is no learned
        # position table at all — 1,048,576 parameters that no longer exist,
        # and no hard ceiling at seq_len baked into the weights.
        self.pos = None if c.arch == "modern" else nn.Embedding(c.seq_len,
                                                                c.d_model)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.n_layer))
        self.lnf = RMSNorm(c.d_model) if c.arch == "modern" else \
            nn.LayerNorm(c.d_model)
        self.apply(self._init)
        # scaled init on residual projections, per GPT-2. `down` is SwiGLU's
        # residual projection, the counterpart of the legacy `out`.
        for n, p in self.named_parameters():
            if n.endswith(("proj.weight", "out.weight", "down.weight")):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * c.n_layer))
        if c.arch == "modern":
            cos, sin = rope_tables(c.d_model // c.n_head, c.seq_len,
                                   c.rope_base, "cpu", torch.float32)
            # persistent=False: derived from config, never a checkpoint payload
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)

    def _init(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.tok(idx)
        cos = sin = None
        if self.c.arch == "modern":
            cos, sin = self.rope_cos, self.rope_sin
        else:
            x = x + self.pos(torch.arange(T, device=idx.device))
        for b in self.blocks:
            x = b(x, cos, sin)
        x = self.lnf(x)
        logits = x @ self.tok.weight.T          # tied
        if targets is None:
            return logits, None
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)),
                               targets.reshape(-1))
        return logits, loss

    def n_params(self, embedding=True):
        n = sum(p.numel() for p in self.parameters())
        if not embedding:
            n -= self.tok.weight.numel()
            if self.pos is not None:
                n -= self.pos.weight.numel()
        return n


# ------------------------------------------------------------------ data

class Shards:
    """Memory-mapped uint16 shards, read in CURRICULUM ORDER.

    THE ORDER IS THE POINT, AND AN EARLIER VERSION THREW IT AWAY. pack_corpus
    writes one contiguous stream in deliberate order: broad interleaved data for
    the first 90% of the budget, then an anneal phase drawn from statutes,
    Supreme Court judgments and instruction-style data. In this corpus that is
    shards 0-107 and 108-120 respectively. The previous `batch()` chose a shard
    uniformly at random, weighted by size, on every sample from the first step
    to the last — so anneal material appeared uniformly from step 1 and the
    two-phase curriculum was nullified in full. Its own docstring claimed the
    opposite. Nothing downstream would have reported it: loss still falls.

    READING POSITION FOLLOWS WALL-CLOCK PROGRESS, NOT TOKENS CONSUMED. The run
    is time-bounded (`--max-minutes`), so it may not reach 12B tokens. A strict
    sequential cursor would then simply never arrive at the anneal shards, and
    the WSD decay — which is scheduled on the clock — would spend its whole
    decay phase on broad data. Mapping position to elapsed fraction instead
    means the anneal is reached during the decay regardless of throughput. If
    throughput is below plan the cost is skipped tokens, which is much cheaper
    than losing the curriculum.

    Within that position a window of `--data-window` of the corpus is sampled
    at random, so the model does not see identical sequence boundaries and
    consecutive batches are not verbatim consecutive text. The stream is already
    locally shuffled — pack_corpus interleaves 23 sources through a
    20,000-document buffer — so ordering only needs preserving at the macro
    level, which is exactly what a sliding window does.

    VALIDATION IS TAKEN FROM THE TAIL OF EVERY SHARD, not from the last one.
    The final shard here holds 32,768 tokens, so `--val-tokens 2000000` used to
    yield 16,384 tokens — sixteen sequences — drawn entirely from phase-2 anneal
    data. That is too small to be stable and not representative of anything the
    model trains on for 90% of the run. Spreading the holdout across all shards
    costs the same tokens and measures the whole distribution.
    """

    def __init__(self, path, seq_len, val_tokens=0, seed=0, window_frac=0.02):
        self.files = sorted(glob.glob(os.path.join(path, "*.bin")))
        if not self.files:
            raise SystemExit(f"no .bin shards in {path}")
        self.arrays = [np.memmap(f, dtype=np.uint16, mode="r") for f in self.files]
        self.sizes = [len(a) for a in self.arrays]
        self.total = sum(self.sizes)
        self.seq_len = seq_len
        self.rng = np.random.default_rng(seed)

        # Hold out the tail of each shard. Shards smaller than one sequence plus
        # the holdout contribute nothing to validation rather than going
        # negative.
        need = seq_len + 1
        per = val_tokens // max(1, len(self.arrays))
        per = max(0, (per // seq_len) * seq_len)
        self.val_spans = []
        self.train_limit = []
        for s in self.sizes:
            take = per if s - per > need * 2 else 0
            self.train_limit.append(s - take)
            self.val_spans.append(take)
        self.val_tokens = sum(self.val_spans)

        self.cum = np.cumsum([0] + self.train_limit)
        self.usable = int(self.cum[-1])
        self.window = max(need * 8, int(self.usable * window_frac))

    def _locate(self, g):
        """Global token index -> (shard, offset), landing clear of the tail."""
        s = int(np.searchsorted(self.cum, g, side="right") - 1)
        s = min(max(s, 0), len(self.arrays) - 1)
        o = int(g - self.cum[s])
        hi = self.train_limit[s] - self.seq_len - 1
        if hi <= 0:                       # shard too small; fall back to a big one
            s = int(np.argmax(self.train_limit))
            hi = self.train_limit[s] - self.seq_len - 1
            o = 0
        return s, min(max(o, 0), max(0, hi))

    def batch(self, bs, device, progress=0.0):
        """`progress` in [0,1] is the fraction of the planned run elapsed."""
        L = self.seq_len
        x = np.empty((bs, L), dtype=np.int64)
        y = np.empty((bs, L), dtype=np.int64)
        span = max(1, self.usable - self.window - L - 1)
        base = int(min(max(progress, 0.0), 1.0) * span)
        for i in range(bs):
            g = base + int(self.rng.integers(0, self.window))
            s, o = self._locate(min(g, self.usable - 1))
            chunk = np.asarray(self.arrays[s][o:o + L + 1], dtype=np.int64)
            if len(chunk) < L + 1:        # ragged tail: retry from the front
                chunk = np.asarray(self.arrays[s][:L + 1], dtype=np.int64)
            x[i], y[i] = chunk[:-1], chunk[1:]
        return (torch.from_numpy(x).to(device, non_blocking=True),
                torch.from_numpy(y).to(device, non_blocking=True))

    def val_batch(self, bs, device, k):
        """Sequences drawn round-robin from every shard's held-out tail."""
        L = self.seq_len
        x = np.empty((bs, L), dtype=np.int64)
        y = np.empty((bs, L), dtype=np.int64)
        live = [i for i, v in enumerate(self.val_spans) if v >= L + 1]
        if not live:                      # nothing held out: fall back to shard 0
            live = [0]
        for i in range(bs):
            s = live[(k * bs + i) % len(live)]
            span = self.val_spans[s] if s in live and self.val_spans[s] else L + 1
            base = self.train_limit[s]
            o = base + (((k * bs + i) // len(live)) * L) % max(1, span - L - 1)
            chunk = np.asarray(self.arrays[s][o:o + L + 1], dtype=np.int64)
            if len(chunk) < L + 1:
                chunk = np.asarray(self.arrays[s][:L + 1], dtype=np.int64)
            x[i], y[i] = chunk[:-1], chunk[1:]
        return (torch.from_numpy(x).to(device), torch.from_numpy(y).to(device))


class SliceVal:
    """Per-slice held-out text, scored as BITS PER BYTE.

    WHY PER SLICE. A single blended validation loss averages away the one thing
    worth watching during the anneal: if `general` degrades while `statutes`
    improves, that is catastrophic forgetting, and a blended number hides it
    exactly when the curriculum makes it most likely. The last 10% of training
    concentrates on statutes, Supreme Court judgments and instruction-style
    data, so the broad slices need their own line.

    WHY BITS PER BYTE, NOT PERPLEXITY. Perplexity is per TOKEN, so a model with
    better compression looks better while predicting the same text, and the
    number cannot be compared against a model with a different tokenizer.
    Dividing by UTF-8 bytes gives every model the same denominator, which is
    what makes the figure quotable against SaulLM, Llama or anything else.

        BPB = (sum NLL in nats / ln 2) / bytes of the same text

    THE EVAL TEXT CARRIES NO STRUCTURAL PREFIX, DELIBERATELY. Every training
    document is <|endoftext|> then five tags then the text, but the held-out
    documents are concatenated as text plus <|endoftext|> alone. That is a real
    distribution difference and it costs a little at each document boundary,
    where the model expects a tag and finds prose. It is left that way on
    purpose: the whole reason for quoting bits-per-byte rather than perplexity
    is comparability against models that have no such tags, and conditioning
    our own evaluation on private control tokens would forfeit exactly that.
    The effect is bounded — roughly one surprised token per document, against
    documents averaging about 2,000 tokens.
    """

    def __init__(self, evald, tok, seq_len, device, max_chars=500_000):
        self.sets = {}
        self.device = device
        eot = tok.token_to_id("<|endoftext|>")
        for f in sorted(glob.glob(os.path.join(evald, "ppl_*.json"))):
            name = os.path.basename(f)[4:-5]
            try:
                docs = json.load(io.open(f, encoding="utf-8"))
            except Exception:
                continue
            ids, nbytes, chars = [], 0, 0
            for d in docs:
                t = d.get("text") if isinstance(d, dict) else d
                if not t:
                    continue
                ids.extend(tok.encode(t).ids + [eot])
                nbytes += len(t.encode("utf-8"))
                chars += len(t)
                if chars >= max_chars:
                    break
            step = seq_len + 1
            n = len(ids) // step
            if n == 0:
                continue
            arr = np.asarray(ids[:n * step], dtype=np.int64).reshape(n, step)
            # bytes are counted for the tokens actually scored, so dropping the
            # ragged tail does not inflate the score
            used = n * step / max(1, len(ids))
            self.sets[name] = (torch.from_numpy(arr), nbytes * used)

    def report(self, model, autocast, batch=4):
        """Returns {slice: bits-per-byte}. Lower is better."""
        out = {}
        model.eval()
        with torch.no_grad():
            for name, (arr, nbytes) in self.sets.items():
                total_nll = 0.0
                for i in range(0, len(arr), batch):
                    w = arr[i:i + batch].to(self.device)
                    x, y = w[:, :-1], w[:, 1:]
                    with autocast:
                        logits, _ = model(x)
                    total_nll += F.cross_entropy(
                        logits.reshape(-1, logits.size(-1)).float(),
                        y.reshape(-1), reduction="sum").item()
                out[name] = total_nll / math.log(2) / max(1.0, nbytes)
        model.train()
        return out


# -------------------------------------------------------------- schedule

def wsd_lr(now, t_start, t_decay, t_end, step, warmup_steps, peak, floor_frac):
    """Warmup by step, stable, then decay by wall clock.

    Warmup is in steps because it is short and step-shaped. Decay is in wall
    clock because the number of steps that fit in the block is not known in
    advance, and the decay must complete before the process is killed.
    """
    if step < warmup_steps:
        return peak * (step + 1) / warmup_steps
    if now < t_decay:
        return peak
    frac = (now - t_decay) / max(1e-9, t_end - t_decay)
    frac = min(1.0, max(0.0, frac))
    return peak * (1.0 - frac * (1.0 - floor_frac))


# ------------------------------------------------------------------ main

def human(t):
    return time.strftime("%H:%M:%S", time.gmtime(max(0, t)))


def save(path, model, opt, step, tokens, cfg, extra=None, bf16_only=False):
    """Write a checkpoint that a PLAIN GPT can load.

    torch.compile returns an OptimizedModule wrapping the real module, and its
    state_dict keys are all prefixed "_orig_mod.". Saving that verbatim produces
    a checkpoint no ordinary consumer can load -- evaluate.py builds a plain GPT
    and fails with 170 missing keys and 170 unexpected ones. Unwrap before
    saving so the artifact does not carry a detail of how it happened to be
    trained.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    sd = getattr(model, "_orig_mod", model).state_dict()
    if bf16_only:
        sd = {k: v.to(torch.bfloat16) for k, v in sd.items()}
        obj = {"model": sd, "config": asdict(cfg), "step": step, "tokens": tokens}
    else:
        obj = {"model": sd, "optimizer": opt.state_dict(), "step": step,
               "tokens": tokens, "config": asdict(cfg)}
    if extra:
        obj.update(extra)
    torch.save(obj, path)
    return os.path.getsize(path)


def runtime_state(data, progress):
    """Everything besides weights and optimizer that a resume needs.

    The lecture's checkpoint rule is "model + optimizer + scheduler + dataloader
    position + RNG states — all of it". Only the first two were being saved, so
    a resume drew a different data window and a different random stream than the
    run it claimed to continue. The scheduler needs nothing stored because WSD
    is a pure function of wall-clock and step, both of which are already here.
    """
    st = {"data_progress": float(progress),
          "numpy_rng": data.rng.bit_generator.state,
          "torch_rng": torch.get_rng_state()}
    if torch.cuda.is_available():
        st["cuda_rng"] = torch.cuda.get_rng_state(0)
    return {"runtime": st}


def overfit_one_batch(model, opt, data, dev, autocast, steps=200):
    """Pre-flight #1: memorise two sequences, or the model is broken.

    Straight from the Day 6 pre-flight checklist. A model that cannot drive the
    loss towards zero on a single fixed batch has a bug — wiring, masking,
    targets, an optimizer that is not stepping — and no amount of real training
    will fix it. It takes seconds and it is the cheapest bug detector available.
    Anything that trains fine here and badly later is a data or schedule
    problem, which is a much smaller search space.
    """
    x, y = data.batch(2, dev, 0.0)
    first = None
    model.train()
    for i in range(steps):
        opt.zero_grad(set_to_none=True)
        with autocast:
            _, loss = model(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if first is None:
            first = loss.item()
        if i % 50 == 0 or i == steps - 1:
            print(f"    overfit step {i:>4}  loss {loss.item():.4f}", flush=True)
    last = loss.item()
    ok = last < first * 0.2
    print(f"  overfit-one-batch: {first:.4f} -> {last:.4f} "
          f"({'PASS' if ok else 'FAIL'})")
    if not ok:
        raise SystemExit(
            "  The model cannot memorise two sequences. That is a bug in the\n"
            "  model, the targets or the optimizer, not a training-data problem.\n"
            "  Fix it before spending a GPU block on it.")


def ensure_repo(repo, private=True, prefix=""):
    """Prove the push target is writable BEFORE training starts.

    `push` below deliberately swallows failures, because a network blip at hour
    ten must not end a twenty-hour run. That rule is wrong for a misconfigured
    target, which is knowable at second zero: with a non-existent repo, every
    push prints RepositoryNotFoundError and continues, the run completes, and
    then /workspace is deleted at the end of the window with nothing saved
    anywhere. The failure is silent precisely because the retry policy is right.

    So: create the repo if missing, then actually write a byte to it. Creation
    alone does not prove write access on a repo that already exists under an
    organisation. Any failure here aborts before a single GPU-second is spent.
    """
    from huggingface_hub import HfApi
    api = HfApi()
    try:
        # DO NOT CREATE IF IT ALREADY EXISTS. create_repo(exist_ok=True) still
        # requires create rights on the namespace, so a token scoped to write
        # one existing repo — the correct, least-privilege scoping — gets
        # "403 Forbidden: You don't have the rights to create a model under
        # the <org> namespace" and the run aborts even though it could push
        # perfectly well. Ask first, create only if genuinely missing.
        try:
            info = api.model_info(repo)
        except Exception:
            api.create_repo(repo, repo_type="model", private=private,
                            exist_ok=True)
            info = api.model_info(repo)
        # THE PROBE MUST CARRY THE PREFIX TOO. Written as a bare
        # RUN_STARTED.txt, a second run silently overwrites the first run's
        # start time in the Hub repo -- the one artifact of Round 1 that this
        # run would have clobbered, since every checkpoint path already carries
        # --ckpt-prefix. An artifact a run writes is an artifact it must name.
        api.upload_file(
            path_or_fileobj=io.BytesIO(
                f"training started {datetime.now().isoformat(timespec='seconds')}\n"
                .encode()),
            path_in_repo=(prefix or "") + "RUN_STARTED.txt",
            repo_id=repo, repo_type="model")
    except Exception as e:
        raise SystemExit(
            f"CANNOT WRITE TO --hf-repo {repo}: {type(e).__name__}: {str(e)[:160]}\n"
            "  Checkpoints would be written only to local disk. On a leased GPU\n"
            "  box that directory is deleted when the window closes, so the run\n"
            "  would finish with nothing saved. Fix the repo or the token\n"
            "  (needs write scope) before starting, or drop --hf-repo to accept\n"
            "  local-only checkpoints deliberately.")
    print(f"hub    {repo} is writable (private={info.private})")


def push(repo, path, token_env="HF_TOKEN"):
    """Push a checkpoint to the Hub. Never fatal: a failed push must not end a run."""
    try:
        from huggingface_hub import HfApi
        HfApi().upload_file(path_or_fileobj=path,
                            path_in_repo=os.path.basename(path),
                            repo_id=repo, repo_type="model")
        return True
    except Exception as e:
        print(f"    [push failed, continuing] {type(e).__name__}: {str(e)[:120]}",
              flush=True)
        return False


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shards", default="data/shards")
    p.add_argument("--tokenizer", default=None,
                   help="read vocab size from this tokenizer json")
    p.add_argument("--out", default="ckpt")
    p.add_argument("--resume", default=None)
    p.add_argument("--reset-data-position", action="store_true",
                   help="resume the WEIGHTS but restart the data stream at 0. "
                        "Needed for a second epoch: data_progress is a "
                        "FRACTION, so resuming a checkpoint saved at 90%% of "
                        "the corpus walks 0.90->1.00 over the whole new run "
                        "and trains many epochs on the last tenth of the "
                        "data instead of one pass over all of it.")
    p.add_argument("--hf-repo", default=None, help="push checkpoints here")
    # schedule
    p.add_argument("--end-by", default=None,
                   help="ISO local time the process must be finished by")
    p.add_argument("--max-minutes", type=float, default=None)
    p.add_argument("--decay-frac", type=float, default=0.10)
    p.add_argument("--decay-now-file", default="DECAY_NOW",
                   help="a path the loop watches. Create it and the decay "
                        "begins at once, finishing --decay-minutes later. "
                        "HOURS is guessed before the run and cannot be "
                        "corrected inside it: too long and the process is "
                        "killed still at peak LR, holding an undecayed "
                        "checkpoint -- Round 1 measured that at 0.5885 vs "
                        "0.5029 statutes BPB. This turns an irreversible "
                        "up-front guess into a decision made with information.")
    p.add_argument("--decay-minutes", type=float, default=30.0,
                   help="how long the decay takes once --decay-now-file "
                        "appears")
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--lr-floor-frac", type=float, default=0.02)
    p.add_argument("--warmup-steps", type=int, default=2000)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--clip", type=float, default=1.0)
    # shape
    p.add_argument("--micro-batch", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--seq-len", type=int, default=1024)
    # gates
    p.add_argument("--calib-steps", type=int, default=40)
    p.add_argument("--min-mfu", type=float, default=0.08)
    p.add_argument("--gate-step", type=int, default=400)
    p.add_argument("--no-gates", action="store_true")
    p.add_argument("--overfit-batch", type=int, default=0,
                   help="pre-flight: train on ONE batch for N steps and "
                        "exit. Loss must collapse or the model is broken.")
    # cadence
    p.add_argument("--ckpt-prefix", default="",
                   help="prepended to every checkpoint filename, LOCALLY AND "
                        "IN THE HUB REPO. push() uses the basename as the "
                        "path in the repo, so a second run writing the stock "
                        "names would overwrite the first run's predecay.pt, "
                        "latest.pt, model_bf16.pt and final.pt -- the files "
                        "every published number refers to. Set it per run, "
                        "e.g. --ckpt-prefix r2_.")
    p.add_argument("--ckpt-minutes", type=float, default=30)
    p.add_argument("--snap-decay", action="store_true",
                   help="keep a numbered weights-only copy at every "
                        "--ckpt-minutes ONCE THE DECAY HAS BEGUN, so the end of "
                        "the run offers a series to select from rather than "
                        "predecay/final and one arbitrary sample. Local only, "
                        "never pushed.")
    p.add_argument("--ckpt-full-hours", type=float, default=4.0,
                   help="how often to push a RESUMABLE checkpoint (with "
                        "optimizer state) to --hf-repo. 0 disables. Hours, "
                        "not minutes: the Hub keeps every version and these "
                        "are ~4 GB each.")
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--val-every", type=int, default=500)
    p.add_argument("--val-tokens", type=int, default=2_000_000,
                   help="split evenly across shards, taken from each tail")
    p.add_argument("--data-window", type=float, default=0.02,
                   help="fraction of the corpus sampled at any moment. "
                        "Position follows elapsed time so the anneal "
                        "shards arrive during the LR decay; this is how "
                        "wide the local shuffle is around that position.")
    p.add_argument("--eval-dir", default="data/eval2",
                   help="per-slice ppl_*.json for bits-per-byte")
    p.add_argument("--bpb-chars", type=int, default=500_000,
                   help="characters per slice held for the BPB report")
    p.add_argument("--tiny", action="store_true",
                   help="tiny config for a local proxy run")
    p.add_argument("--arch", default="modern", choices=["modern", "legacy"],
                   help="modern = RMSNorm + RoPE + SwiGLU + GQA (the four "
                        "upgrades from the Day 6 lecture); legacy = the "
                        "original LayerNorm / learned-pos / GELU / MHA "
                        "stack, kept so the two can be compared.")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--peak-tflops", type=float, default=None,
                   help="dense bf16 peak of this GPU; auto-detected for known "
                        "parts, needed for MFU to mean anything")
    a = p.parse_args()

    # SINGLE GPU, EXPLICITLY cuda:0. The leased Node B environment allocates
    # exactly one card and locks the process to it, while nvidia-smi still shows
    # all eight on the host. Modifying CUDA_VISIBLE_DEVICES or spreading work
    # across devices is a violation of that allocation, so the device is named
    # rather than left to a default, and nothing here enumerates or selects
    # among devices: no DataParallel, no DistributedDataParallel, no
    # device_count() dispatch.
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    # NAMING THE DEVICE "cuda:0" BROKE EVERY EQUALITY TEST AGAINST "cuda".
    # Seven of them: autocast selection, the TFLOPS lookup, fused AdamW,
    # TF32, torch.compile, the post-step synchronize and gate 1. The worst
    # was autocast, which fell through to device_type="cpu" and so applied
    # no bf16 at all to CUDA tensors -- an fp32 run at roughly a third the
    # speed and several times the memory. Compare on the prefix instead,
    # so "cuda" and "cuda:0" both count.
    on_cuda = dev.startswith("cuda")
    if torch.cuda.is_available():
        n_vis = torch.cuda.device_count()
        free_b, total_b = torch.cuda.mem_get_info(0)
        print(f"gpu    cuda:0 = {torch.cuda.get_device_name(0)}, "
              f"{total_b/1e9:.0f} GB total, {free_b/1e9:.0f} GB free "
              f"({n_vis} device(s) visible; this run uses cuda:0 only)")
    torch.manual_seed(1234)
    if on_cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    vocab = 32768
    if a.tokenizer and os.path.exists(a.tokenizer):
        from tokenizers import Tokenizer
        vocab = Tokenizer.from_file(a.tokenizer).get_vocab_size()
    cfg = (Config(vocab=vocab, d_model=256, n_layer=4, n_head=4, seq_len=256,
                  arch=a.arch, n_kv_head=2, ffn_hidden=768)
           if a.tiny else Config(vocab=vocab, seq_len=a.seq_len, arch=a.arch))
    if a.tiny:
        a.micro_batch, a.grad_accum, a.warmup_steps = 8, 1, 20
        a.calib_steps, a.gate_step, a.val_tokens = 5, 30, 50_000

    model = GPT(cfg).to(dev)
    np_all, np_body = model.n_params(True), model.n_params(False)
    print(f"model  {np_all/1e6:.1f}M params ({np_body/1e6:.1f}M non-embedding), "
          f"vocab {cfg.vocab:,}, d={cfg.d_model}, L={cfg.n_layer}, T={cfg.seq_len}")
    print(f"arch   {cfg.arch}: " + ("RMSNorm + RoPE + SwiGLU(h="
          f"{cfg.ffn_hidden}) + GQA({cfg.n_head}q/{cfg.n_kv_head}kv), tied embeddings"
          if cfg.arch == "modern" else
          "LayerNorm + learned pos + GELU-FFN + full MHA, tied embeddings"))

    # DECOUPLED AND SELECTIVE, PER THE LECTURE'S SPLIT. Decay attention
    # projections and FFN matrices; do NOT decay norm scales, biases, or the
    # embeddings. A plain dim>=2 rule gets the first two right and the last one
    # wrong, because nn.Embedding weights are 2-D — and here the token
    # embedding is TIED to the LM head, so a dim-based split decays exactly the
    # two tensors the slide singles out as exceptions.
    no_decay_names = {"tok.weight", "pos.weight"}
    decay_p = [q for n, q in model.named_parameters()
               if q.dim() >= 2 and n not in no_decay_names]
    nodecay_p = [q for n, q in model.named_parameters()
                 if q.dim() < 2 or n in no_decay_names]
    print(f"wd     decay {len(decay_p)} tensors "
          f"({sum(q.numel() for q in decay_p)/1e6:.1f}M params), "
          f"no-decay {len(nodecay_p)} ({sum(q.numel() for q in nodecay_p)/1e6:.1f}M) "
          f"— embeddings and norms excluded")
    opt = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": a.weight_decay},
         {"params": nodecay_p, "weight_decay": 0.0}],
        lr=a.lr, betas=(0.9, 0.95), eps=1e-8,
        fused=(on_cuda))

    step, tokens_done, resumed_rt = 0, 0, None
    if a.resume:
        ck = torch.load(a.resume, map_location=dev, weights_only=False)
        # Tolerate both shapes: checkpoints written before this fix carry the
        # compile prefix, later ones do not.
        _sd = {(k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k): v
               for k, v in ck["model"].items()}
        model.load_state_dict(_sd)
        if "optimizer" in ck:
            opt.load_state_dict(ck["optimizer"])
        step, tokens_done = ck.get("step", 0), ck.get("tokens", 0)
        resumed_rt = ck.get("runtime")
        print(f"resumed {a.resume}: step {step:,}, {tokens_done/1e9:.2f}B tokens seen")

    if a.compile and on_cuda:
        print("compiling ...", flush=True)
        model = torch.compile(model)

    if a.hf_repo:
        ensure_repo(a.hf_repo, prefix=a.ckpt_prefix)

    data = Shards(a.shards, cfg.seq_len, a.val_tokens,
                  window_frac=a.data_window)
    print(f"data   {len(data.files)} shards, {data.total/1e9:.2f}B tokens, "
          f"{data.val_tokens:,} held for validation across "
          f"{sum(1 for v in data.val_spans if v)} shards")
    # Shards and tokenizer must belong together. A stale shard from an earlier
    # pack carries token ids from a different vocabulary; training on it teaches
    # the model a scrambled mapping and nothing downstream would report it.
    for arr, name in zip(data.arrays, data.files):
        hi = int(arr[:2_000_000].max()) if len(arr) else 0
        if hi >= cfg.vocab:
            raise SystemExit(
                f"{os.path.basename(name)} holds token id {hi}, beyond vocab "
                f"{cfg.vocab}. These shards were packed with a different "
                f"tokenizer — re-pack, or point --tokenizer at the right one.")

    # A MATCHING VOCAB SIZE DOES NOT MEAN A MATCHING TOKENIZER. bpe_32768_v1 and
    # bpe_32768_v2 are both 32,768 wide, so the max-id check above passes for
    # either. They differ in the reserved block: v1 has 36 specials at ids 0-35,
    # v2 has 38 at 0-37 because <|era:both|> and <|jur:wo|> were added, which
    # shifts every learned token by 2. Reading v2 shards with v1 yields fluent
    # nonsense and no error anywhere.
    #
    # pack_corpus writes each document as <|endoftext|> then exactly five tags,
    # jur/doc/court/era/decade in that order. Decoding the head of a shard and
    # checking that shape catches a mismatched tokenizer immediately, because
    # under the wrong one those ids land in the wrong tag families.
    if a.tokenizer:
        from tokenizers import Tokenizer as _Tk2
        _t = _Tk2.from_file(a.tokenizer)
        head = [_t.id_to_token(int(i)) for i in data.arrays[0][:6]]
        # The very first document in the stream has no preceding <|endoftext|>,
        # so accept the tag run with or without one in front of it.
        want = ("<|jur:", "<|doc:", "<|court:", "<|era:", "<|decade:")
        tags = head[1:] if (head and head[0] == "<|endoftext|>") else head
        ok = len(tags) >= 5 and all(
            (h or "").startswith(w) for h, w in zip(tags, want))
        if not ok:
            raise SystemExit(
                "TOKENIZER DOES NOT MATCH THESE SHARDS.\n"
                f"  shard head decodes to: {head}\n"
                f"  expected: <|endoftext|> then jur/doc/court/era/decade tags\n"
                f"  --tokenizer {a.tokenizer}\n"
                "Both v1 and v2 are 32,768 wide, so vocab size cannot tell them "
                "apart. Use the tokenizer shipped beside the shards.")
        print(f"tok    shard head verified: {' '.join(head[1:])}")

    # RESTORE WHAT THE CHECKPOINT CARRIED. Without this a resume silently
    # re-reads the corpus from the start with a fresh random stream, which is
    # not "continuing" the run in any meaningful sense.
    data_offset = 0.0
    if resumed_rt:
        data_offset = float(resumed_rt.get("data_progress", 0.0))
        # A SECOND EPOCH NEEDS THE STREAM BACK AT THE START. data_progress is a
        # fraction of the corpus and the loader walks it linearly, so resuming
        # a checkpoint saved late in a run confines the ENTIRE next run to
        # whatever fraction remains -- ten epochs over the last tenth rather
        # than one pass over everything, which is far past the point where
        # repeats stop paying. It is also a fraction of the CURRENT shard set,
        # so appending new shards moves what that fraction points at.
        if a.reset_data_position:
            print(f"  [resume] data_progress {data_offset:.1%} -> 0.0% "
                  f"(--reset-data-position): weights continue, the corpus "
                  f"restarts")
            data_offset = 0.0
        # RNG STATES MUST BE CPU uint8 TENSORS. torch.load(map_location=dev)
        # moves every tensor in the checkpoint to the GPU, including these, and
        # both set_rng_state calls then raise TypeError. The failure was
        # swallowed as "continuing with a fresh stream", so a resume silently
        # drew a different random stream while claiming to restore one.
        try:
            data.rng.bit_generator.state = resumed_rt["numpy_rng"]
            torch.set_rng_state(
                resumed_rt["torch_rng"].detach().to("cpu", torch.uint8))
            if "cuda_rng" in resumed_rt and torch.cuda.is_available():
                torch.cuda.set_rng_state(
                    resumed_rt["cuda_rng"].detach().to("cpu", torch.uint8), 0)
            print(f"resume state: data at {data_offset:.1%} of the corpus, "
                  f"RNG streams restored")
        except Exception as e:
            print(f"  [resume] could not restore RNG "
                  f"({type(e).__name__}: {str(e)[:100]}); "
                  f"continuing with a fresh stream at data offset "
                  f"{data_offset:.1%}")

    sv = None
    if a.tokenizer and os.path.isdir(a.eval_dir):
        from tokenizers import Tokenizer as _Tk
        sv = SliceVal(a.eval_dir, _Tk.from_file(a.tokenizer), cfg.seq_len,
                      dev, a.bpb_chars)
        if sv.sets:
            print("bpb    per-slice held-out: " +
                  ", ".join(f"{k} {len(v[0]):,}seq" for k, v in sv.sets.items()))
        else:
            sv = None
    if sv is None:
        print("bpb    no per-slice sets found — forgetting cannot be tracked")

    tok_per_step = a.micro_batch * a.grad_accum * cfg.seq_len
    print(f"batch  {a.micro_batch} x {a.grad_accum} x {cfg.seq_len} "
          f"= {tok_per_step:,} tokens/step")

    t0 = time.time()
    if a.end_by:
        t_end = datetime.fromisoformat(a.end_by).timestamp()
    elif a.max_minutes:
        t_end = t0 + a.max_minutes * 60
    elif a.overfit_batch:
        # The pre-flight exits before the training loop, so it has no use for a
        # schedule. Demanding one made the cheapest sanity check in the file
        # fail on a missing flag, which is the opposite of what a pre-flight is
        # for. Any value works; nothing reads it on this path.
        t_end = t0 + 3600
    else:
        raise SystemExit("give --end-by or --max-minutes")
    t_decay = t_end - (t_end - t0) * a.decay_frac
    decay_forced = False
    print(f"clock  now {human(0)} | decay starts at +{human(t_decay-t0)} | "
          f"end at +{human(t_end-t0)}")

    # FLOPs per token: 6N plus the attention term 6*L*T*d that 6ND omits
    fl_per_tok = 6 * np_all + 6 * cfg.n_layer * cfg.seq_len * cfg.d_model
    # MFU is only meaningful against the peak of the GPU actually in use.
    # Hardcoding an H100's 989 TFLOPS made the local proxy on an MX450 report
    # 0.0% and trip gate 1 on every run.
    PEAK_BF16 = {"H100": 989, "H200": 989, "A100": 312, "L40S": 362,
                 "4090": 165, "A6000": 155, "MX450": 5, "T4": 65, "V100": 125}
    if a.peak_tflops:
        peak_t = a.peak_tflops
    elif on_cuda:
        nm = torch.cuda.get_device_name(0)
        peak_t = next((v for k, v in PEAK_BF16.items() if k in nm), 989.0)
        print(f"device {nm}, assuming {peak_t:.0f} TFLOPS bf16 dense peak")
    else:
        peak_t = 1.0
    PEAK = peak_t * 1e12

    autocast = (torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                if on_cuda else torch.autocast(device_type="cpu",
                                                     dtype=torch.bfloat16))
    # PRE-FLIGHT #1 FROM THE LECTURE: if the model cannot memorise two
    # sequences, it is broken, and that is worth finding out in ten seconds
    # rather than at hour six. Runs here because it needs the optimizer, the
    # data and the autocast context all constructed.
    if a.overfit_batch:
        print(f"\n=== PRE-FLIGHT: overfit one batch, {a.overfit_batch} steps ===")
        overfit_one_batch(model, opt, data, dev, autocast, a.overfit_batch)
        print("pre-flight passed; exiting without training")
        return 0

    losses, last_ckpt, predecay_saved = [], time.time(), False
    last_full = time.time()
    gn_hist = []          # gradient-norm history, for the spike alert
    bpb_hist = []
    calib_t0, calib_tok = None, 0
    print(f"\n{'step':>7}{'loss':>9}{'lr':>10}{'gnorm':>9}{'tok/s':>11}"
          f"{'MFU':>6}{'mem':>8}{'tokens':>9}{'elapsed':>10}")

    while time.time() < t_end:
        # DECAY ON DEMAND. Checked once a step; os.path.exists on a local
        # path is microseconds against a step measured in hundreds of
        # milliseconds, and it is only checked until it fires.
        if (not decay_forced and a.decay_now_file
                and os.path.exists(a.decay_now_file)):
            decay_forced = True
            t_decay = time.time()
            t_end = t_decay + a.decay_minutes * 60
            ends = datetime.fromtimestamp(t_end).isoformat(timespec="minutes")
            print(f"\n  DECAY_NOW seen at step {step:,} — decaying over "
                  f"{a.decay_minutes:.0f} min, ending {ends}\n", flush=True)
        lr = wsd_lr(time.time(), t0, t_decay, t_end, step, a.warmup_steps,
                    a.lr, a.lr_floor_frac)
        for g in opt.param_groups:
            g["lr"] = lr

        opt.zero_grad(set_to_none=True)
        tstep = time.time()
        acc = 0.0
        for _ in range(a.grad_accum):
            # Position in the corpus follows elapsed fraction of the planned
            # run, so the anneal shards are reached during the WSD decay even
            # if throughput falls short of the 12B plan.
            # Resume continues from where the checkpoint left off in the
            # corpus, then advances over the remaining budget.
            prog = data_offset + (1.0 - data_offset) *                 (time.time() - t0) / max(1e-9, t_end - t0)
            x, y = data.batch(a.micro_batch, dev, prog)
            with autocast:
                _, loss = model(x, y)
            (loss / a.grad_accum).backward()
            acc += loss.item() / a.grad_accum
        # GRAD NORM LEADS, LOSS LAGS. clip_grad_norm_ returns the pre-clip
        # global norm and this loop used to throw it away. The Day 6 lecture
        # names it the single best early-warning signal — a spike here shows up
        # well before the loss curve bends, which is the difference between
        # catching a divergence at step 40k and discovering it at 3am. It costs
        # nothing: the value is already computed.
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip))
        opt.step()
        if on_cuda:
            torch.cuda.synchronize()
        dt = time.time() - tstep

        step += 1
        tokens_done += tok_per_step
        losses.append(acc)
        tps = tok_per_step / max(1e-9, dt)
        mfu = tps * fl_per_tok / PEAK
        gn_hist.append(gnorm)

        if step % a.log_every == 0 or step <= 3:
            mem = (torch.cuda.max_memory_allocated(0) / 1e9
                   if dev.startswith("cuda") else 0.0)
            print(f"{step:>7}{acc:>9.4f}{lr:>10.2e}{gnorm:>9.2f}"
                  f"{tps:>11,.0f}{mfu:>6.1%}{mem:>7.1f}G"
                  f"{tokens_done/1e9:>9.2f}B{human(time.time()-t0):>10}",
                  flush=True)

        # A NORM SPIKE IS THE ALERT THE LECTURE ASKS FOR. Compare against the
        # running median rather than a fixed threshold: healthy norms drift by
        # orders of magnitude between warmup and the stable phase, so any
        # constant is wrong somewhere in the run.
        if len(gn_hist) > 50 and step % a.log_every == 0:
            med = sorted(gn_hist[-200:])[len(gn_hist[-200:]) // 2]
            if med > 0 and gnorm > 8 * med:
                print(f"    [WARN] grad norm {gnorm:.2f} is {gnorm/med:.1f}x the "
                      f"recent median {med:.2f} — watch for divergence",
                      flush=True)

        # ---- gate 1: is the machine performing at all?
        # CUDA only. MFU is measured against an H100's peak FLOPs, so on CPU it
        # is meaningless and the gate would abort every local proxy run.
        if step == a.calib_steps and not a.no_gates and on_cuda:
            recent = tok_per_step * a.calib_steps / (time.time() - t0)
            m = recent * fl_per_tok / PEAK
            proj = recent * (t_end - time.time())
            print(f"\n  GATE 1 after {a.calib_steps} steps: "
                  f"{recent:,.0f} tok/s, MFU {m:.1%}, "
                  f"projecting {proj/1e9:.2f}B tokens in the block")
            if m < a.min_mfu:
                print(f"  ABORT: MFU {m:.1%} below --min-mfu {a.min_mfu:.1%}. "
                      f"Fix throughput before spending the block.")
                return 2
            print("  gate 1 passed\n")

        # ---- gate 2: is it learning?
        if step == a.gate_step and not a.no_gates:
            early = sum(losses[:max(1, len(losses)//4)]) / max(1, len(losses)//4)
            late = sum(losses[-50:]) / min(50, len(losses))
            print(f"\n  GATE 2 at step {step}: loss {early:.4f} -> {late:.4f}")
            if not math.isfinite(late) or late >= early:
                print("  ABORT: loss is not falling. Check LR, data and init.")
                return 3
            print("  gate 2 passed\n")

        if step % a.val_every == 0:
            line = ""
            if data.val_tokens:
                model.eval()
                with torch.no_grad(), autocast:
                    vl = sum(model(*data.val_batch(a.micro_batch, dev, k))[1].item()
                             for k in range(4)) / 4
                model.train()
                line = f"  val loss {vl:.4f}"
            if sv:
                bpb = sv.report(model, autocast)
                line += "   BPB " + "  ".join(f"{k[:6]} {v:.3f}"
                                              for k, v in sorted(bpb.items()))
                bpb_hist.append((step, bpb))
            print(line, flush=True)

        # ---- the pre-decay checkpoint: slot 2 resumes from this
        if not predecay_saved and time.time() >= t_decay:
            pth = os.path.join(a.out, a.ckpt_prefix + "predecay.pt")
            sz = save(pth, model, opt, step, tokens_done, cfg,
                      extra=runtime_state(data, prog))
            print(f"\n  PRE-DECAY checkpoint -> {pth} ({sz/1e9:.2f} GB). "
                  f"Slot 2 resumes from this file.\n", flush=True)
            if a.hf_repo:
                push(a.hf_repo, pth)
            predecay_saved = True

        if (time.time() - last_ckpt) / 60 >= a.ckpt_minutes:
            pth = os.path.join(a.out, a.ckpt_prefix + "latest.pt")
            save(pth, model, opt, step, tokens_done, cfg,
                 extra=runtime_state(data, prog))
            bf = os.path.join(a.out, a.ckpt_prefix + "model_bf16.pt")
            save(bf, model, opt, step, tokens_done, cfg, bf16_only=True)
            print(f"  checkpoint at step {step:,} ({tokens_done/1e9:.2f}B tokens)",
                  flush=True)
            if a.hf_repo:
                push(a.hf_repo, bf)
            # KEEP A NUMBERED COPY WHILE THE LR IS DECAYING. `latest.pt` and
            # `model_bf16.pt` are overwritten in place, so the end of a run
            # offers exactly three checkpoints: before the decay, one arbitrary
            # sample, and after. Round 1 shipped `final.pt` when `predecay.pt`
            # was 8 points better on outcome prediction and worse on BPB, and
            # nothing exists between them to look at. These copies are weights
            # only (0.66 GB), written only after the decay begins, and never
            # pushed -- they exist to be SCORED at the end of the slot, and the
            # winner is pushed by hand.
            if a.snap_decay and predecay_saved:
                snap = os.path.join(
                    a.out, f"{a.ckpt_prefix}bf16_step{step:06d}.pt")
                save(snap, model, opt, step, tokens_done, cfg, bf16_only=True)
                print(f"    decay snapshot -> {os.path.basename(snap)}",
                      flush=True)
            last_ckpt = time.time()

        # A RESUMABLE CHECKPOINT MUST ALSO LEAVE THE BOX, JUST LESS OFTEN.
        # `model_bf16.pt` above is weights only: recovering from it means
        # restarting with fresh Adam moments and eating a loss spike. Only
        # `latest.pt` carries optimizer state, and `predecay.pt` does not exist
        # until 90% of the run. So a node fault at hour ten would otherwise
        # leave nothing resumable, /workspace being deleted at window close.
        # The cadence is hours rather than minutes because the Hub keeps every
        # version: a 4 GB file pushed every 20 minutes would be ~230 GB of
        # history against a 100 GB private quota.
        if a.hf_repo and a.ckpt_full_hours > 0 and \
                (time.time() - last_full) / 3600 >= a.ckpt_full_hours:
            pth = os.path.join(a.out, a.ckpt_prefix + "latest.pt")
            if not os.path.exists(pth):
                save(pth, model, opt, step, tokens_done, cfg)
            print(f"  full resumable checkpoint -> {a.hf_repo}", flush=True)
            push(a.hf_repo, pth)
            last_full = time.time()

    # ---- final
    fin = os.path.join(a.out, a.ckpt_prefix + "final.pt")
    save(fin, model, opt, step, tokens_done, cfg,
         extra=runtime_state(data, 1.0))
    bf = os.path.join(a.out, a.ckpt_prefix + "model_bf16.pt")
    save(bf, model, opt, step, tokens_done, cfg, bf16_only=True)
    if a.hf_repo:
        push(a.hf_repo, bf)
        push(a.hf_repo, fin)
    el = time.time() - t0
    print(f"\ndone: {step:,} steps, {tokens_done/1e9:.3f}B tokens in {human(el)}")
    print(f"  {tokens_done/max(1,np_all):.1f} tokens per parameter")
    print(f"  final loss {sum(losses[-50:])/min(50,len(losses)):.4f}")
    print(f"  checkpoints in {a.out}")
    json.dump({"steps": step, "tokens": tokens_done, "seconds": el,
               "bpb_history": bpb_hist,
               "params": np_all, "params_non_embedding": np_body,
               "final_loss": sum(losses[-50:])/min(50, len(losses)),
               "config": asdict(cfg)},
              open(os.path.join(a.out, a.ckpt_prefix + "run.json"), "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())

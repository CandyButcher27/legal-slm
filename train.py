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


class Block(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.ln1 = nn.LayerNorm(c.d_model)
        self.attn = nn.Linear(c.d_model, 3 * c.d_model, bias=False)
        self.proj = nn.Linear(c.d_model, c.d_model, bias=False)
        self.ln2 = nn.LayerNorm(c.d_model)
        self.fc = nn.Linear(c.d_model, 4 * c.d_model, bias=False)
        self.out = nn.Linear(4 * c.d_model, c.d_model, bias=False)
        self.n_head = c.n_head
        self.d_head = c.d_model // c.n_head

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.attn(self.ln1(x)).split(C, dim=2)
        q = q.view(B, T, self.n_head, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.d_head).transpose(1, 2)
        # is_causal lets SDPA pick the flash kernel; no explicit mask allocated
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
        self.pos = nn.Embedding(c.seq_len, c.d_model)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.n_layer))
        self.lnf = nn.LayerNorm(c.d_model)
        self.apply(self._init)
        # scaled init on residual projections, per GPT-2
        for n, p in self.named_parameters():
            if n.endswith(("proj.weight", "out.weight")):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * c.n_layer))

    def _init(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        for b in self.blocks:
            x = b(x)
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
            n -= self.tok.weight.numel() + self.pos.weight.numel()
        return n


# ------------------------------------------------------------------ data

class Shards:
    """Memory-mapped uint16 shards, sampled at random offsets.

    The shards are one contiguous token stream written in curriculum order by
    pack_corpus.py. Random offsets within a shard preserve that ordering at the
    macro level — the anneal material is in the last shards — while avoiding
    the model seeing the exact same sequence boundaries every epoch.
    """

    def __init__(self, path, seq_len, val_tokens=0, seed=0):
        self.files = sorted(glob.glob(os.path.join(path, "*.bin")))
        if not self.files:
            raise SystemExit(f"no .bin shards in {path}")
        self.arrays = [np.memmap(f, dtype=np.uint16, mode="r") for f in self.files]
        self.sizes = [len(a) for a in self.arrays]
        self.total = sum(self.sizes)
        self.seq_len = seq_len
        self.rng = np.random.default_rng(seed)
        # validation comes from the tail of the last shard and is never trained on
        self.val_tokens = min(val_tokens, self.sizes[-1] // 2)
        self.train_limit = [s for s in self.sizes]
        if self.val_tokens:
            self.train_limit[-1] -= self.val_tokens

    def batch(self, bs, device):
        L = self.seq_len
        x = np.empty((bs, L), dtype=np.int64)
        y = np.empty((bs, L), dtype=np.int64)
        w = np.array(self.train_limit, dtype=np.float64)
        w /= w.sum()
        for i in range(bs):
            s = self.rng.choice(len(self.arrays), p=w)
            hi = self.train_limit[s] - L - 1
            o = int(self.rng.integers(0, max(1, hi)))
            chunk = np.asarray(self.arrays[s][o:o + L + 1], dtype=np.int64)
            x[i], y[i] = chunk[:-1], chunk[1:]
        return (torch.from_numpy(x).to(device, non_blocking=True),
                torch.from_numpy(y).to(device, non_blocking=True))

    def val_batch(self, bs, device, k):
        L = self.seq_len
        a = self.arrays[-1]
        base = self.train_limit[-1]
        x = np.empty((bs, L), dtype=np.int64)
        y = np.empty((bs, L), dtype=np.int64)
        for i in range(bs):
            o = base + ((k * bs + i) * L) % max(1, self.val_tokens - L - 1)
            chunk = np.asarray(a[o:o + L + 1], dtype=np.int64)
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
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    sd = model.state_dict()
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
    p.add_argument("--hf-repo", default=None, help="push checkpoints here")
    # schedule
    p.add_argument("--end-by", default=None,
                   help="ISO local time the process must be finished by")
    p.add_argument("--max-minutes", type=float, default=None)
    p.add_argument("--decay-frac", type=float, default=0.10)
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
    # cadence
    p.add_argument("--ckpt-minutes", type=float, default=30)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--val-every", type=int, default=500)
    p.add_argument("--val-tokens", type=int, default=2_000_000)
    p.add_argument("--eval-dir", default="data/eval2",
                   help="per-slice ppl_*.json for bits-per-byte")
    p.add_argument("--bpb-chars", type=int, default=500_000,
                   help="characters per slice held for the BPB report")
    p.add_argument("--tiny", action="store_true",
                   help="tiny config for a local proxy run")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--peak-tflops", type=float, default=None,
                   help="dense bf16 peak of this GPU; auto-detected for known "
                        "parts, needed for MFU to mean anything")
    a = p.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(1234)
    if dev == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    vocab = 32768
    if a.tokenizer and os.path.exists(a.tokenizer):
        from tokenizers import Tokenizer
        vocab = Tokenizer.from_file(a.tokenizer).get_vocab_size()
    cfg = (Config(vocab=vocab, d_model=256, n_layer=4, n_head=4, seq_len=256)
           if a.tiny else Config(vocab=vocab, seq_len=a.seq_len))
    if a.tiny:
        a.micro_batch, a.grad_accum, a.warmup_steps = 8, 1, 20
        a.calib_steps, a.gate_step, a.val_tokens = 5, 30, 50_000

    model = GPT(cfg).to(dev)
    np_all, np_body = model.n_params(True), model.n_params(False)
    print(f"model  {np_all/1e6:.1f}M params ({np_body/1e6:.1f}M non-embedding), "
          f"vocab {cfg.vocab:,}, d={cfg.d_model}, L={cfg.n_layer}, T={cfg.seq_len}")

    decay_p = [q for q in model.parameters() if q.dim() >= 2]
    nodecay_p = [q for q in model.parameters() if q.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": a.weight_decay},
         {"params": nodecay_p, "weight_decay": 0.0}],
        lr=a.lr, betas=(0.9, 0.95), eps=1e-8,
        fused=(dev == "cuda"))

    step, tokens_done = 0, 0
    if a.resume:
        ck = torch.load(a.resume, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        if "optimizer" in ck:
            opt.load_state_dict(ck["optimizer"])
        step, tokens_done = ck.get("step", 0), ck.get("tokens", 0)
        print(f"resumed {a.resume}: step {step:,}, {tokens_done/1e9:.2f}B tokens seen")

    if a.compile and dev == "cuda":
        print("compiling ...", flush=True)
        model = torch.compile(model)

    data = Shards(a.shards, cfg.seq_len, a.val_tokens)
    print(f"data   {len(data.files)} shards, {data.total/1e9:.2f}B tokens, "
          f"{data.val_tokens/1e6:.1f}M held for validation")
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
    else:
        raise SystemExit("give --end-by or --max-minutes")
    t_decay = t_end - (t_end - t0) * a.decay_frac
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
    elif dev == "cuda":
        nm = torch.cuda.get_device_name(0)
        peak_t = next((v for k, v in PEAK_BF16.items() if k in nm), 989.0)
        print(f"device {nm}, assuming {peak_t:.0f} TFLOPS bf16 dense peak")
    else:
        peak_t = 1.0
    PEAK = peak_t * 1e12

    autocast = (torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                if dev == "cuda" else torch.autocast(device_type="cpu",
                                                     dtype=torch.bfloat16))
    losses, last_ckpt, predecay_saved = [], time.time(), False
    bpb_hist = []
    calib_t0, calib_tok = None, 0
    print(f"\n{'step':>7}{'loss':>9}{'lr':>10}{'tok/s':>11}{'MFU':>7}"
          f"{'tokens':>10}{'elapsed':>10}")

    while time.time() < t_end:
        lr = wsd_lr(time.time(), t0, t_decay, t_end, step, a.warmup_steps,
                    a.lr, a.lr_floor_frac)
        for g in opt.param_groups:
            g["lr"] = lr

        opt.zero_grad(set_to_none=True)
        tstep = time.time()
        acc = 0.0
        for _ in range(a.grad_accum):
            x, y = data.batch(a.micro_batch, dev)
            with autocast:
                _, loss = model(x, y)
            (loss / a.grad_accum).backward()
            acc += loss.item() / a.grad_accum
        torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
        opt.step()
        if dev == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - tstep

        step += 1
        tokens_done += tok_per_step
        losses.append(acc)
        tps = tok_per_step / max(1e-9, dt)
        mfu = tps * fl_per_tok / PEAK

        if step % a.log_every == 0 or step <= 3:
            print(f"{step:>7}{acc:>9.4f}{lr:>10.2e}{tps:>11,.0f}{mfu:>6.1%}"
                  f"{tokens_done/1e9:>9.2f}B{human(time.time()-t0):>10}",
                  flush=True)

        # ---- gate 1: is the machine performing at all?
        # CUDA only. MFU is measured against an H100's peak FLOPs, so on CPU it
        # is meaningless and the gate would abort every local proxy run.
        if step == a.calib_steps and not a.no_gates and dev == "cuda":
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
            pth = os.path.join(a.out, "predecay.pt")
            sz = save(pth, model, opt, step, tokens_done, cfg)
            print(f"\n  PRE-DECAY checkpoint -> {pth} ({sz/1e9:.2f} GB). "
                  f"Slot 2 resumes from this file.\n", flush=True)
            if a.hf_repo:
                push(a.hf_repo, pth)
            predecay_saved = True

        if (time.time() - last_ckpt) / 60 >= a.ckpt_minutes:
            pth = os.path.join(a.out, "latest.pt")
            save(pth, model, opt, step, tokens_done, cfg)
            bf = os.path.join(a.out, "model_bf16.pt")
            save(bf, model, opt, step, tokens_done, cfg, bf16_only=True)
            print(f"  checkpoint at step {step:,} ({tokens_done/1e9:.2f}B tokens)",
                  flush=True)
            if a.hf_repo:
                push(a.hf_repo, bf)
            last_ckpt = time.time()

    # ---- final
    fin = os.path.join(a.out, "final.pt")
    save(fin, model, opt, step, tokens_done, cfg)
    bf = os.path.join(a.out, "model_bf16.pt")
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
              open(os.path.join(a.out, "run.json"), "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())

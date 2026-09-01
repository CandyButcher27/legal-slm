# GPT-2 from Scratch

This is a self-guided build, not a submission. There are no marks, hidden tests,
leaderboards, or required checkpoints. The work is useful only to the extent
that you understand the code you write.

The assignment has two phases:

1. **Phase 1 (about two days):** assemble a small GPT-2 using PyTorch's standard
   layers and attention/loss functions.
2. **Phase 2 (about three days):** replace those pieces with your own
   `nn.Module` implementations built from simple tensor operations.

These are rough estimates for focused working days, not deadlines. Taking
longer is normal, especially when you stop to investigate a failed test.

The order below is recommended because each step gives you a smaller debugging
surface. You are free to work in another order if that helps you learn.

## What you will build

The default model is a small but architecturally faithful GPT-2:

- learned token and position embeddings;
- causal multi-head self-attention;
- pre-LayerNorm residual blocks;
- a GELU feed-forward network;
- tied token-embedding and output-projection weights;
- next-token cross-entropy loss.

The default teaching configuration has 2 blocks, 4 attention heads, model width
128, MLP width 512, and context length 128. The tests use much smaller versions
so they remain quick on CPU.

## What is provided

- A byte-level BPE tokenizer and its vocabulary specification.
- A small public-domain Shakespeare corpus.
- Data loading, batching, and greedy generation helpers.
- Fully visible tests. They are learning aids, not a grading mechanism.
- Two short handouts in `handouts/`.

You only need to edit:

```text
src/mini_gpt2/phase1.py
src/mini_gpt2/phase2.py
```

## Setup

You need Python 3.10 or newer, PyTorch 2.1 or newer, and pytest. The assignment
does not download code, data, models, or tokenizers at runtime.

If your system provides `python3` instead of `python`, use `python3` in every
command below. If you are not using a prepared course environment, install this
package and its requirements once with:

```bash
python -m pip install -e .
```

From this directory, check your environment:

```bash
python -c "import torch; print(torch.__version__)"
python -m pytest --collect-only -q
```

The tests intentionally fail with `NotImplementedError` at the beginning.

## Recommended Phase 1 path

1. Token and position embeddings.
2. Causal attention with `torch.nn.functional.scaled_dot_product_attention`.
3. The GPT-2 MLP.
4. A pre-norm transformer block.
5. The full model and tied output projection.
6. PyTorch cross-entropy, training, and generation.

Run one small group at a time:

```bash
python -m pytest tests/test_01_phase1_components.py -k embeddings -q
python -m pytest tests/test_01_phase1_components.py -k attention -q
python -m pytest tests/test_01_phase1_components.py -k mlp -q
python -m pytest tests/test_02_phase1_model.py -q
```

## Recommended Phase 2 path

1. Linear and embedding layers.
2. LayerNorm, GELU, and dropout.
3. Stable softmax and cross-entropy.
4. Causal multi-head attention.
5. The MLP and transformer block.
6. The full model, parity checks, training, and generation.

```bash
python -m pytest tests/test_03_scratch_primitives.py -k 'linear or embedding' -q
python -m pytest tests/test_03_scratch_primitives.py -k 'layer_norm or gelu or dropout' -q
python -m pytest tests/test_03_scratch_primitives.py -k 'softmax or cross_entropy' -q
python -m pytest tests/test_04_scratch_attention.py -k token_position_embedding -q
python -m pytest tests/test_04_scratch_attention.py -k attention -q
python -m pytest tests/test_04_scratch_attention.py -k 'mlp or block' -q
python -m pytest tests/test_05_full_parity.py -q
```

The later Phase 2 tests assume your Phase 1 model works. This lets you compare
your low-level implementation with a model you already trust. If you run a
whole test file early, failures for later unfinished TODOs are expected.

If the idea of multi-head attention still feels unclear after the lecture and
the shape trace in the Phase 2 handout, an optional refresher is Andrej
Karpathy's [Let's build GPT: from scratch, in code, spelled
out](https://www.youtube.com/watch?v=kCc8FmEb1nY&t=3720s), approximately
1:02:00-1:24:25. Use it for intuition; its per-head code structure differs from
the combined, vectorized QKV implementation required here.

## Demos

After completing a phase, run a short CPU-friendly training demonstration:

```bash
python scripts/train_demo.py --phase 1 --steps 100
python scripts/train_demo.py --phase 2 --steps 100
```

To save and generate from a checkpoint:

```bash
python scripts/train_demo.py --phase 1 --steps 200 --save phase1_demo.pt
python scripts/generate_demo.py --phase 1 --checkpoint phase1_demo.pt --prompt "To be"
```

Sample text is not expected to be good after a tiny training run. The useful
signals are that the loss falls, tensor shapes are correct, and tokens can flow
through the complete system.

## A good stopping rule

Passing every test is not proof that you understand GPT-2, and it is not a
submission requirement. Before moving on, try to explain:

- the shape of every tensor inside attention;
- why future-token attention weights are zero;
- where both residual additions occur;
- why the output projection can reuse the embedding matrix;
- why stable softmax subtracts the largest logit.

If you cannot explain one of these yet, use the tests and handouts to inspect a
smaller component before continuing.

## Deliberately out of scope

Tokenizer training, data engineering, AdamW internals, RoPE, RMSNorm, SwiGLU,
grouped-query attention, mixed precision, gradient checkpointing,
`torch.compile`, and distributed training are not part of this assignment.

## Acknowledgement

The progressive self-check structure is inspired by Stanford CS336's
"Language Modeling from Scratch" assignments:

- https://github.com/stanford-cs336/assignment1-basics
- https://cs336.stanford.edu/

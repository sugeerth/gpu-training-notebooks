# pocketinfer

**Make a real LLM fast, from scratch, and measure every step.**

A Llama-architecture decoder in ~250 lines of PyTorch that loads real Hugging Face checkpoints (SmolLM2 135M /
360M / 1.7B, or any Llama-style model) and matches `transformers` exactly. Around it sit the tricks that make LLM
inference fast, each one a switch on the same model so it can be measured alone:

| Module | What | Notebook |
|---|---|---|
| `model` | the model, three KV caches (none / `torch.cat` / static), manual vs fused attention, fused matmuls | Inference Lift |
| `perf` | roofline probes (bandwidth, FLOPs), the optimization ladder, a categorized profiler, long-context and batching benchmarks | Inference Lift |
| `quant` | weight-only int8 and int4 with fused dequantize-matmul kernels | Inference Lift |
| `spec` | exact speculative decoding (greedy and sampled) and five drafters: draft model, prompt lookup, layer skip, Medusa heads, an EAGLE-style feature drafter, plus the speedup math | Speculative Decoding From Scratch |
| `attention` | sliding window + sinks, oracle top-k, block-sparse (MoBA / NSA), KIVI KV quantization, latent KV (MLA retrofit), pooled KV heads, scored by perplexity | Attention Variants, Measured |
| `viz` | one visual language for every chart | all |

```bash
pip install "git+https://github.com/sugeerth/gpu-training-notebooks.git#subdirectory=pocketinfer"
```

It needs torch ≥ 2.5, numpy, matplotlib, safetensors, tokenizers, huggingface_hub and pyarrow, and no GPU.
Everything runs on a laptop CPU (the int8 / int4 kernels are PyTorch's CPU kernels; on a GPU they're skipped).

## Quick tour

```python
import torch
from pocketinfer import perf, spec, attention
from pocketinfer.model import load, Tokenizer

tok = Tokenizer("HuggingFaceTB/SmolLM2-360M-Instruct")
prompt = tok.chat("Write a haiku about autumn.")

# 1. The ladder: one optimization at a time, measured (tok/s, ms/token, GB/token, % of the memory roofline)
bw = perf.bandwidth()                                    # GB/s, measured on this machine
for r in perf.ladder("HuggingFaceTB/SmolLM2-360M-Instruct", prompt, bw=bw):
    pass                                                 # naive 3.7 tok/s → int4 + compile 62.5 tok/s on 4 cores

# 2. Where the milliseconds go
m = perf.build("HuggingFaceTB/SmolLM2-360M-Instruct", fuse=True, half=True)
perf.profile_step(m, prompt)                             # {"matmul (weights)": ms, ..., "python + launch overhead": ms}

# 3. Speculative decoding: same output, fewer big-model passes
draft = load("HuggingFaceTB/SmolLM2-135M-Instruct", torch.bfloat16)
spec.bench(m, spec.DraftModel(draft), prompt)            # {"speedup": ..., "alpha": ..., "identical": True}
spec.bench(m, spec.PromptLookup(), prompt)               # no model at all: copies n-grams from the context

# 4. Attention variants, scored by perplexity
ids = attention.wikitext_ids(tok, 4096)
attention.perplexity(m, ids, 2048, 1024)                                       # dense
attention.perplexity(m, ids, 2048, 1024, attn_fn=attention.window(256, sinks=4))
attention.perplexity(m, ids, 2048, 1024, kv_hook=attention.quantize_kv(4))
```

## Measured on a 4-core cloud CPU (SmolLM2-360M unless noted)

| | |
|---|---|
| optimization ladder | 4.1 → 63.4 tok/s (**15×**): KV cache ×4, 16-bit ×1.6, int4 ×1.45, `torch.compile` ×1.56 |
| int4 quality (WikiText-2) | round-to-nearest +30% perplexity → +14% with groups of 64, an 8-bit head and activation-aware scaling |
| verify cost | one pass over 5 tokens ≈ 1.3-1.4× one token |
| speculative, 1.7B target + 135M draft | **1.9×** on a code edit (α 0.72), 1.5× on a summary, 1.2× on a story |
| speculative, prompt lookup, 1.7B target | **2.0×** on a summary, ≈ 1× on open-ended text |
| KV int4 (KIVI: keys per channel) | +0.3% perplexity for 4× less KV memory (per-token keys: +2.3%) |
| window 256 without / with 4 sink tokens | perplexity 548 → 16.5 (dense 11.9) |
| latent KV at 60% rank (PCA, no fine-tune) | +4% perplexity |

CPU timings vary ±20% run to run; the notebooks re-measure on whatever you run them on (including a free Colab T4).

## Tests

```bash
python -m pytest pocketinfer/tests -q      # ~10 s, no downloads: tiny random models
```

They check that the model matches `transformers` (when installed), that every cache and attention path computes the
same logits, that speculative decoding is token-for-token exact with every drafter and preserves the target
distribution when sampling, that the quantized kernels match their dequantized weights, and that each attention
variant reduces to dense attention when it keeps everything.

"""Cells of Inference_Lift_From_Scratch.ipynb (built by tools/make_infer_notebooks.py)."""

TITLE = "Inference_Lift_From_Scratch"
GPU = False

INSTALL = r"""#@title Install `pocketinfer` (a from-scratch LLM engine, ~1,000 lines) and pick the hardware
import importlib.util, os, subprocess, sys
if os.path.isfile("pocketinfer/pocketinfer/__init__.py"):     # inside a clone of the repo: use its copy
    sys.path.insert(0, os.path.abspath("pocketinfer"))
if importlib.util.find_spec("pocketinfer") is None or importlib.util.find_spec("pocketinfer").origin is None:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
                           "git+https://github.com/sugeerth/gpu-training-notebooks.git#subdirectory=pocketinfer"])
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("KINETO_LOG_LEVEL", "5")                # quiet the profiler
import json, platform, time, gc
import numpy as np, matplotlib.pyplot as plt, torch
import pocketinfer
from pocketinfer import attention, perf, quant, spec, viz
from pocketinfer.model import load, Tokenizer
viz.style()
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
HW = torch.cuda.get_device_name(0) if DEVICE == "cuda" else (platform.processor() or platform.machine())
QUICK = os.environ.get("POCKETINFER_QUICK") == "1"           # CI sets this: smaller runs, same code paths
print(f"pocketinfer {pocketinfer.__version__} · torch {torch.__version__} · {DEVICE} ({HW}) · "
      f"{torch.get_num_threads()} CPU threads" + (" · QUICK mode" if QUICK else ""))"""

CELLS = [
    ("markdown", r"""# Inference Lift: make a real LLM fast, from scratch, and measure every step

This notebook takes a real, pretrained language model (SmolLM2, Llama architecture) and makes it generate text
**about 16× faster** on the same hardware, one optimization at a time. Every step is measured, profiled, and
checked against the one equation that governs LLM speed.

There are no black boxes. The model is **~200 lines of PyTorch written from scratch** (`pocketinfer/model.py`), and
it loads the real Hugging Face weights. Section 1 proves it computes exactly what `transformers` computes.

```
 one decode step = read EVERY weight once  →  compute ~2 FLOPs per weight  →  1 new token
                   └─ 0.7 GB for a 360M model in bf16           └─ tiny: the hardware is waiting on memory
```

| § | What | The lesson |
|---|---|---|
| 1 | Load and prove it's the same model | bit-exact logits vs `transformers` |
| 2 | **The math of one token** | the roofline: decode is memory-bound, so **bytes per token** set the speed limit |
| 3 | **The ladder** | KV cache → static cache → fused attention → fused matmuls → bf16 → int8 → int4 → compile |
| 4 | **The profiler** | where the milliseconds go, and why small models are overhead-bound |
| 5 | KV cache, the first 5× | without it, every token re-reads the whole history |
| 6 | Long context | the KV cache becomes the bytes that matter |
| 7 | Batching | more tokens per weight read: throughput nearly free until compute-bound |
| 8 | Quality | what int8 and int4 cost in perplexity |
| 9 | Model size | why a big model is bandwidth-bound and a small one isn't |

It runs on a CPU (the numbers below were measured on a 4-core cloud CPU) and on a free Colab T4: *Runtime → Change
runtime type → T4 GPU*. The same code measures whatever you run it on. Next in the series:
[Speculative Decoding From Scratch](Speculative_Decoding_From_Scratch.ipynb) and
[Attention Variants, Measured](Attention_Variants_Measured.ipynb)."""),
    ("code", INSTALL),
    ("code", r"""#@title Settings
TARGET = "HuggingFaceTB/SmolLM2-360M-Instruct"   #@param ["HuggingFaceTB/SmolLM2-135M-Instruct", "HuggingFaceTB/SmolLM2-360M-Instruct", "HuggingFaceTB/SmolLM2-1.7B-Instruct"]
N_TOKENS = 48       #@param {type:"integer"}  tokens generated per measurement
COMPILE = True      #@param {type:"boolean"}  the torch.compile rung takes 1-2 minutes to compile on a CPU
BIG = False         #@param {type:"boolean"}  also measure SmolLM2-1.7B in §9 (3.4 GB download, ~7 GB RAM)
if QUICK:
    TARGET, N_TOKENS, COMPILE = "HuggingFaceTB/SmolLM2-135M-Instruct", 16, False
tok = Tokenizer(TARGET)
PROMPT = tok.chat("Write a short story about a robot who learns to paint.")
RESULTS = {"hardware": HW, "device": DEVICE, "target": TARGET, "torch": torch.__version__}"""),

    ("markdown", r"""## 1 · Load the model, and prove it's the same model

`load()` reads `config.json` and the `.safetensors` files straight from the Hugging Face Hub into our own modules.
If `transformers` is installed, we compare logits on the same prompt. *Max |difference| = 0.0* means our ~200 lines
do exactly the same arithmetic as the reference implementation, so every speed number below is for the real model."""),
    ("code", r"""model = load(TARGET, torch.float32, DEVICE)
c = model.cfg
print(f"{TARGET.split('/')[-1]}: {c.n_layers} layers · dim {c.dim} · {c.n_heads} query heads · {c.n_kv_heads} KV heads "
      f"(GQA) · head dim {c.head_dim} · vocab {c.vocab:,} · {c.n_params() / 1e6:.0f}M parameters")
try:
    from transformers import AutoModelForCausalLM
    ref = AutoModelForCausalLM.from_pretrained(TARGET, dtype=torch.float32).to(DEVICE).eval()
    with torch.no_grad():
        a, b = model([PROMPT]), ref(torch.tensor([PROMPT], device=DEVICE)).logits
    print(f"vs transformers: max |logit difference| = {(a - b).abs().max().item():.2e} · "
          f"same next-token choice at {(a.argmax(-1) == b.argmax(-1)).float().mean().item():.0%} of positions")
    del ref; gc.collect()
except ImportError:
    print("transformers not installed: skipping the comparison (pip install transformers to run it)")
out = perf.generate(model, PROMPT, 40, eos=tok.eos)
print("\n" + tok.decode(out))"""),

    ("markdown", r"""## 2 · The math of one token

A decoder with $N$ parameters, generating one token for one user, does about $2N$ FLOPs (a multiply and an add per
weight) and must **read all $N$ weights** from memory, $N \cdot b$ bytes for $b$ bytes per weight. The ratio is the
**arithmetic intensity**:

$$I = \frac{\text{FLOPs}}{\text{bytes}} \approx \frac{2N}{N b} = \frac{2}{b} \quad (= 1 \text{ FLOP/byte in bf16})$$

Hardware can do $P$ FLOP/s and move $B$ bytes/s. Its **ridge point** $P/B$ is typically 10 to 300 FLOP/byte. Decode
at batch 1 sits far below it, so the time per token is set by memory, not by math:

$$t_\text{token} \;\ge\; \frac{N \cdot b}{B} \qquad\Longrightarrow\qquad \text{tokens/s} \;\le\; \frac{B}{N\,b}$$

That's **the roofline**. Every optimization in this notebook either **reads fewer bytes** (smaller $b$), **wastes
less time around the reads** (overhead), or **gets more tokens per read** (batching, speculative decoding). Below we
measure $B$ and $P$ on this machine and draw where decode and prefill land."""),
    ("code", r"""BW = perf.bandwidth(device=DEVICE)
PEAK = perf.matmul_flops(dtype=torch.float16 if DEVICE == "cuda" else torch.bfloat16, device=DEVICE)
N = model.cfg.n_params()
print(f"measured memory bandwidth B = {BW:.0f} GB/s · 16-bit matmul peak P = {PEAK / 1000:.2f} TFLOP/s · "
      f"ridge point P/B = {PEAK / BW:.0f} FLOP/byte")
print(f"\n{'weights':8s} {'bytes/token':>12s} {'roofline tok/s':>15s}")
for name, b in [("fp32", 4), ("bf16", 2), ("int8", 1), ("int4", 0.5)]:
    print(f"{name:8s} {N * b / 1e9:10.2f} GB {BW / (N * b / 1e9):13.0f}")

fig, ax = plt.subplots(figsize=(8.5, 4.6))
I = np.logspace(-1, 3.3, 200)
ax.loglog(I, np.minimum(PEAK, BW * I), color=viz.INK, lw=2)
ax.axvline(PEAK / BW, color=viz.INK2, lw=0.8, ls=":")
ax.text(PEAK / BW * 1.1, PEAK * 0.35, "ridge point", color=viz.INK2, fontsize=9)
pts = [("decode, batch 1", 1), ("decode, batch 8", 8), ("decode, batch 64", 64), ("prefill, 512 tokens", 512)]
for i, (lbl, x) in enumerate(pts):
    ax.plot(x, min(PEAK, BW * x), "o", ms=9, color=viz.color(i), mec="white", mew=1.5, zorder=3)
    ax.annotate(lbl, (x, min(PEAK, BW * x)), xytext=(8, -14), textcoords="offset points", fontsize=9)
ax.text(0.12, BW * 0.12 * 6, "memory-bound:\nspeed = bandwidth × intensity", fontsize=9, color=viz.INK2, rotation=0)
ax.set(xlabel="arithmetic intensity (FLOP per byte of weights, bf16)", ylabel="attainable GFLOP/s",
       title=f"The roofline of this machine ({HW})")
plt.tight_layout(); plt.show()
RESULTS.update(bandwidth_gb_s=BW, peak_gflops=PEAK, n_params=N)"""),
    ("markdown", r"""**Read it:** at batch 1, decode does about one FLOP per byte it reads, far left of the ridge, so the compute
units mostly wait for memory. Prefill (the prompt, processed all at once) and large batches reuse each weight for
many tokens and climb toward the compute roof. That's the whole story of LLM serving in one picture."""),

    ("markdown", r"""## 3 · The ladder: one optimization at a time

Each rung keeps everything before it and adds one switch. All of them are switches on the same model (see
`perf.RUNGS`); every number is the median over several runs of generating `N_TOKENS` tokens. The **% of roofline**
column compares the measured time with the ideal $\text{bytes}/B$ from §2.

| Rung | The switch | Why it should help |
|---|---|---|
| no KV cache | recompute the whole sequence for every token | (the baseline) |
| KV cache | keep each token's keys and values, process only the new token | stops redoing work: $O(n)$ per token instead of $O(n^2)$ |
| static cache | allocate once, write in place | no `torch.cat` copying the whole cache every step |
| SDPA | PyTorch's fused attention kernel | one kernel instead of matmul → mask → softmax → matmul, and no copied KV heads |
| fused matmuls | q, k, v as one matmul; gate and up as one | fewer, bigger kernels |
| 16-bit | bf16 (CPU) or fp16 (GPU) weights | half the bytes |
| int8 / int4 | weight-only quantization, fused dequantize-matmul | a quarter / an eighth of the fp32 bytes |
| torch.compile | traced and fused graph | removes Python and small-kernel overhead |"""),
    ("code", r"""rungs = [r for r in perf.RUNGS if COMPILE or not r[1].get("compile")]
LADDER = list(perf.ladder(TARGET, PROMPT, N_TOKENS, bw=BW, rungs=rungs, device=DEVICE))

fig, axes = plt.subplots(1, 2, figsize=(15, 4.8), gridspec_kw={"width_ratios": [1.5, 1]})
viz.waterfall(axes[0], [r.name for r in LADDER], [r.tok_s for r in LADDER])
axes[0].set_title(f"Decode speed, batch 1: ×{LADDER[-1].tok_s / LADDER[0].tok_s:.1f} from the first rung to the last")
ax = axes[1]
groups = {}
for r in LADDER[1:]:                                    # rungs that read the same bytes share one label
    groups.setdefault(round(r.gb_per_tok, 2), []).append(r)
for i, rs in enumerate(groups.values()):
    for r in rs:
        ax.scatter(r.gb_per_tok, r.ms_per_tok, s=60, color=viz.color(i), zorder=3, edgecolor="white")
    best = min(rs, key=lambda r: r.ms_per_tok)
    far_right = best.gb_per_tok > 0.6 * LADDER[0].gb_per_tok       # label on the side with room
    ax.annotate("\n".join(r.name.replace("+ ", "") + f" ({r.ms_per_tok:.0f} ms)" for r in rs),
                (best.gb_per_tok, best.ms_per_tok), textcoords="offset points", fontsize=7.5,
                xytext=(-8, -4) if far_right else (9, -10 if i % 2 else 10),
                ha="right" if far_right else "left", va="top" if far_right or i % 2 else "bottom")
g = np.linspace(0, max(r.gb_per_tok for r in LADDER) * 1.05, 50)
ax.plot(g, 1000 * g / BW, color=viz.INK2, ls="--", lw=1)
ax.text(g[-1], 1000 * g[-1] / BW, "  roofline:\n  bytes ÷ bandwidth", fontsize=8.5, color=viz.INK2, va="center")
ax.set(xlabel="GB of weights read per token", ylabel="ms per token", title="Time vs bytes: the gap is overhead")
ax.set_ylim(0, max(r.ms_per_tok for r in LADDER[1:]) * 1.25)
ax.set_xlim(0, g[-1] * 1.25)
ax.text(0.02, 0.97, f"(the no-cache rung, {LADDER[0].ms_per_tok:.0f} ms, is off the top)", transform=ax.transAxes,
        fontsize=8, color=viz.INK2, va="top")
plt.tight_layout(); plt.show()
RESULTS["ladder"] = [{"name": r.name, "tok_s": r.tok_s, "ms": r.ms_per_tok, "gb": r.gb_per_tok,
                      "roofline": r.roofline_frac} for r in LADDER]"""),
    ("markdown", r"""**What the ladder shows** (your exact numbers will differ, and CPU timings move ±20% run to run; the big steps don't):

- **The KV cache is the biggest single win** (3-4× here, and growing with length: §5).
- **Static vs `torch.cat` cache, SDPA vs manual attention, fused vs separate matmuls: each is within the noise on a
  CPU at this length.** They matter on GPUs (fewer kernel launches, no copied KV heads) and at long context, and a
  static cache makes rollback free (speculative decoding needs that). Measuring them alone is how you find out.
- **16-bit halves the bytes**, and the time drops, but not by half: the dots sit well above the dashed roofline, and
  the gap is overhead, not bytes (§4).
- **int8 halves the bytes again, yet may not be faster than 16-bit**: on this CPU the int8 kernel's dequantize work
  eats the saving. **int4 is the big one**: an eighth of the fp32 bytes, with a fused kernel, about 1.8× over 16-bit.
- **`torch.compile` removes Python and per-op overhead**, worth ~1.5× on top of int4 here. On a GPU, CUDA graphs do
  this even better. That's why vLLM and SGLang capture them.

On a GPU the order of the wins changes (fp16 is a huge win there, and overhead is mostly kernel launches), but the
method holds: measure, find the bytes and the overhead, remove one, measure again."""),

    ("markdown", r"""## 4 · Where the milliseconds go

The profiler records every operation of a few decode steps. We group them: weight **matmuls** (the bytes we must
read), **attention**, **norms + activations**, **cache copies**, **reshapes / RoPE**, and the time no operation
accounts for, **Python + launch overhead**."""),
    ("code", r"""configs = {"fp32, manual attention": dict(attn="manual"),
           "bf16, SDPA, fused": dict(attn="sdpa", fuse=True, half=True),
           "int4, SDPA, fused": dict(attn="sdpa", fuse=True, bits=4)}
if DEVICE == "cuda":
    configs.pop("int4, SDPA, fused")
PROF = {}
for name, cfg in configs.items():
    m = perf.build(TARGET, device=DEVICE, **cfg)
    PROF[name] = perf.profile_step(m, PROMPT)
    del m; gc.collect()
cats = [k for k in next(iter(PROF.values())) if not k.startswith("_")]
fig, ax = plt.subplots(figsize=(12, 3.2))
names = list(PROF)
left = np.zeros(len(names))
for i, cat in enumerate(cats):
    vals = np.array([PROF[n][cat] for n in names])
    ax.barh(names, vals, left=left, color=viz.color(i) if cat != "python + launch overhead" else "#bbbbbb",
            edgecolor="white", lw=2, height=0.6, label=cat)
    for j, v in enumerate(vals):
        if v > 2.5:
            ax.text(left[j] + v / 2, j, f"{v:.0f}", ha="center", va="center", fontsize=8, color="white")
    left += vals
ax.invert_yaxis(); ax.set_xlabel("ms per decoded token"); ax.grid(axis="y", visible=False)
ax.legend(ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.3))
ax.set_title("One decode step, profiled")
plt.tight_layout(); plt.show()
for n, p in PROF.items():
    print(f"{n:24s} overhead = {p['python + launch overhead'] / p['_wall_ms']:.0%} of {p['_wall_ms']:.0f} ms")
RESULTS["profile"] = PROF"""),
    ("markdown", r"""**The lesson of the profiler:** for a model this small, a large share of each step is **not math and not
memory**. It's Python dispatching ~10 operations × layers, each with a fixed cost. Shrinking the weights (bf16, int4)
shrinks the matmul slice but leaves the overhead, so the speedup is less than the byte reduction. This is why
production engines compile the decode step into one graph (`torch.compile`, CUDA graphs) and why small models gain
more from it than big ones."""),

    ("markdown", r"""## 5 · Why the KV cache is the first 5×

Without a cache, token $t$ re-processes all $t$ previous tokens: the cost of each step grows with the length, and
the total is $O(n^2)$. With a cache, each step processes one token and reads the stored keys and values."""),
    ("code", r"""m = perf.build(TARGET, device=DEVICE, attn="sdpa", half=True)
n_steps = 60 if QUICK else 160
curves = {}
for cache in ["none", "static"]:
    t = []
    perf.generate(m, PROMPT, n_steps, cache, timings=t)
    curves["no KV cache" if cache == "none" else "static KV cache"] = (np.arange(1, len(t)), 1000 * np.array(t[1:]))
fig, ax = plt.subplots(figsize=(9, 3.6))
viz.curves(ax, {k: (x, viz.smooth(y, 5)) for k, (x, y) in curves.items()}, fmt=lambda v: f"{v:.0f} ms")
ax.set(xlabel="token number", ylabel="ms for this token", title="Without a cache, every token costs more than the last")
ax.set_ylim(0); plt.tight_layout(); plt.show()
del m; _ = gc.collect()"""),

    ("markdown", r"""## 6 · Long context: when the KV cache becomes the bytes that matter

With a cache, each step reads the weights **plus the whole cache**: $2 \cdot L \cdot H_{kv} \cdot d \cdot n \cdot b$
bytes after $n$ tokens. For this model that's small per token (GQA: only a few KV heads), but it grows with $n$.
The prediction is $(\text{weights} + \text{KV}(n)) / B$. The measurement comes from a filled cache."""),
    ("code", r"""m = perf.build(TARGET, device=DEVICE, attn="sdpa", fuse=True, half=True)
ctxs = (256, 1024, 2048) if QUICK else (256, 1024, 2048, 4096, 8192)
meas = perf.decode_vs_context(m, ctxs)
pred = {n: 1000 * (m.weight_bytes() + perf.kv_bytes(m, n)) / 1e9 / BW for n in ctxs}
n0 = ctxs[0]
fig, axes = plt.subplots(1, 2, figsize=(14, 3.8))
viz.curves(axes[0], {"measured": (list(meas), list(meas.values())), "roofline: (weights + KV) / bandwidth":
                     (list(pred), list(pred.values()))}, fmt=lambda v: f"{v:.0f} ms")
axes[0].set(xlabel="tokens already in the context", ylabel="ms per new token", title="Decode gets slower as context grows")
axes[0].set_ylim(0)
viz.curves(axes[1], {"measured": (list(meas), [meas[n] - meas[n0] for n in ctxs]),
                     "if only the KV bytes mattered": (list(pred), [pred[n] - pred[n0] for n in ctxs])},
           fmt=lambda v: f"+{v:.1f} ms")
axes[1].set(xlabel="tokens already in the context", ylabel=f"extra ms per token vs a {n0}-token context",
            title="The extra cost of a long context")
plt.tight_layout(); plt.show()
for n in ctxs:
    print(f"context {n:5d}: KV cache {perf.kv_bytes(m, n) / 1e6:6.0f} MB vs weights {m.weight_bytes() / 1e6:.0f} MB")
RESULTS["context"] = {"measured_ms": meas, "predicted_ms": pred}
del m; _ = gc.collect()"""),
    ("markdown", r"""**Read it:** both lines rise linearly with context, as the math says. But the measured rise (right) is
several times what the KV *bytes* alone predict: attention over a long cache is a kernel of its own, with its own
compute and overhead, and the CPU's SDPA isn't a bandwidth-optimal decode kernel. That gap is exactly what
FlashDecoding and paged-attention kernels close on GPUs: they split the cache across many cores so the KV read runs
at full bandwidth.

The KV cache's share grows linearly. For an 8B model with 128k tokens of context it's **bigger than the
weights**. That's why the next frontier is attention: fewer KV heads (GQA, MQA), latent KV (MLA), quantized KV, and
sparse attention. All of these are measured in [Attention Variants, Measured](Attention_Variants_Measured.ipynb)."""),

    ("markdown", r"""## 7 · Batching: more tokens per weight read

Serve $B$ users at once and each weight read produces $B$ tokens. Throughput rises almost linearly, while the time
per step barely moves, until the arithmetic intensity approaches the ridge point (§2) and compute takes over."""),
    ("code", r"""m = perf.build(TARGET, device=DEVICE, attn="sdpa", fuse=True, half=True)
batches = (1, 2, 4, 8) if QUICK else (1, 2, 4, 8, 16, 32)
BATCH = {b: perf.bench(m, PROMPT, min(N_TOKENS, 24), "static", batch=b, repeats=2) for b in batches}
fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
bs = list(BATCH)
viz.curves(axes[0], {"measured": (bs, [BATCH[b].tok_s for b in bs]),
                     "perfect scaling": (bs, [BATCH[1].tok_s * b for b in bs])}, fmt=lambda v: f"{v:.0f}")
axes[0].set(xscale="log", xlabel="batch size (users served at once)", ylabel="total tokens/s", title="Throughput")
viz.curves(axes[1], {"ms per step": (bs, [BATCH[b].ms_per_tok for b in bs])}, fmt=lambda v: f"{v:.0f} ms")
axes[1].set(xscale="log", xlabel="batch size", ylabel="ms per step (every user gets one token)",
            title="Latency per step")
axes[1].set_ylim(0)
for ax in axes:
    ax.set_xscale("log", base=2); ax.set_xticks(bs, [str(b) for b in bs]); ax.minorticks_off()
plt.tight_layout(); plt.show()
RESULTS["batching"] = {b: BATCH[b].tok_s for b in bs}
del m; _ = gc.collect()"""),

    ("markdown", r"""## 8 · What quantization costs in quality, and three cheap ways to pay less

Speed is half the story. **Perplexity** on held-out text (WikiText-2) measures how surprised the model is by real
text: lower is better, and the 16-bit model is the reference.

Plain round-to-nearest int4 hurts a model this small badly (on SmolLM2-360M: about +30% perplexity). Three simple
fixes, each measured:

1. **smaller groups** (64 weights share a scale instead of 128): more scales, finer levels, a few % more bytes;
2. **keep the output head at 8 bits**: it's the single most sensitive matrix (it picks the token);
3. **activation-aware scaling** (the idea behind AWQ): input channels with large activations matter most, so scale
   their weight columns up before quantizing and fold the inverse into the RMSNorm in front. The model computes
   *exactly* the same function before quantization (`quant.awq_scale`, ~25 lines, tested), but the important
   weights get finer levels:

$$W x = \big(W\,\mathrm{diag}(s)\big)\big(\mathrm{diag}(s)^{-1} x\big), \qquad s_j = \overline{|x_j|}^{\,\alpha}$$

Production int4 (GPTQ, AWQ with a search over $\alpha$, QAT) goes further; bigger models also lose less."""),
    ("code", r"""ids = attention.wikitext_ids(tok, 2048 if QUICK else 4096)
calib = attention.wikitext_ids(tok, 1024 if QUICK else 2048, split="train")     # calibration text: not the test set
def int4_model(group=128, head_bits=4, awq=False):
    m = perf.build(TARGET, device=DEVICE, attn="sdpa", fuse=True, half=True)
    if awq:
        quant.awq_scale(m, calib)
    return quant.quantize(m, 4, group=group, head_bits=head_bits)
variants = {"16-bit": lambda: perf.build(TARGET, device=DEVICE, attn="sdpa", fuse=True, half=True),
            "int8": lambda: perf.build(TARGET, device=DEVICE, attn="sdpa", fuse=True, bits=8),
            "int4, round-to-nearest": lambda: int4_model(),
            "int4 + groups of 64 + 8-bit head": lambda: int4_model(64, 8),
            "+ activation-aware scaling": lambda: int4_model(64, 8, awq=True)}
if DEVICE == "cuda":
    variants = {"16-bit": variants["16-bit"]}                  # the int8/int4 kernels here are CPU kernels
QUAL = {}
for name, make in variants.items():
    m = make()
    r = perf.bench(m, PROMPT, min(N_TOKENS, 32), "static", repeats=2)
    QUAL[name] = {"ppl": attention.perplexity(m, ids, 1024), "gb": m.weight_bytes() / 1e9, "tok_s": r.tok_s}
    print(f"{name:34s} perplexity {QUAL[name]['ppl']:6.2f} ({100 * (QUAL[name]['ppl'] / QUAL['16-bit']['ppl'] - 1):+5.1f}%)"
          f" · {QUAL[name]['gb']:.2f} GB · {r.tok_s:5.1f} tok/s")
    del m; _ = gc.collect()
fig, ax = plt.subplots(figsize=(9, 4.2))
names = list(QUAL)
for i, n in enumerate(names):
    q = QUAL[n]
    ax.scatter(q["gb"], q["ppl"], s=90, color=viz.color(i), zorder=3, edgecolor="white")
    ax.annotate(n, (q["gb"], q["ppl"]), fontsize=8.5, xytext=(8, 0), textcoords="offset points", va="center")
ax.axhline(QUAL["16-bit"]["ppl"], color=viz.INK2, ls=":", lw=1)
ax.set(xlabel="GB of weights read per token", ylabel="perplexity on WikiText-2 (lower is better)",
       title="Fewer bytes vs quality: each fix moves int4 down")
ax.margins(x=0.45, y=0.2); plt.tight_layout(); plt.show()
RESULTS["quality"] = QUAL"""),

    ("markdown", r"""## 9 · Model size: overhead-bound vs bandwidth-bound

The same engine on three sizes of the same family. The fraction of the roofline we reach tells us what limits each
one. Small models spend much of each step on fixed per-operation overhead, so they sit far below the roofline; a
bigger model spends its time actually reading weights (measured here: SmolLM2-1.7B in 16-bit reaches ~70% of the
roofline, the 135M model ~35%). int4 cuts the bytes ~4×, but dequantizing and the same fixed overhead cap the gain
at roughly 1.7-1.9×, so its % of roofline drops."""),
    ("code", r"""sizes = ["HuggingFaceTB/SmolLM2-135M-Instruct", "HuggingFaceTB/SmolLM2-360M-Instruct"]
if BIG:
    sizes.append("HuggingFaceTB/SmolLM2-1.7B-Instruct")
if QUICK:
    sizes = sizes[:1]
SIZE = {}
for repo in sizes:
    for name, cfg in [("16-bit", dict(half=True)), ("int4", dict(bits=4))]:
        if DEVICE == "cuda" and "bits" in cfg:
            continue
        m = perf.build(repo, device=DEVICE, attn="sdpa", fuse=True, **cfg)
        r = perf.bench(m, PROMPT, min(N_TOKENS, 32), "static", bw=BW, repeats=2)
        SIZE[(repo.split("/")[-1].replace("-Instruct", ""), name)] = r
        print(f"{repo.split('/')[-1]:24s} {name:7s} {r.tok_s:6.1f} tok/s · {r.gb_per_tok:.2f} GB/token · "
              f"{r.roofline_frac:.0%} of roofline")
        del m; gc.collect()
fig, ax = plt.subplots(figsize=(9, 3.4))
labels = [f"{a} · {b}" for a, b in SIZE]
viz.hbars(ax, labels, [100 * r.roofline_frac for r in SIZE.values()], fmt="{:.0f}%")
ax.set(xlabel="% of the memory roofline reached", title="How close each model gets to its memory roofline")
plt.tight_layout(); plt.show()
RESULTS["sizes"] = {f"{a} {b}": {"tok_s": r.tok_s, "roofline": r.roofline_frac} for (a, b), r in SIZE.items()}"""),

    ("markdown", r"""## Summary, and what production engines do with each idea

| Lever | Here (from scratch) | In vLLM / SGLang / TensorRT-LLM |
|---|---|---|
| don't recompute | static KV cache | **PagedAttention**: the cache in fixed-size blocks, shared between requests |
| fewer bytes | bf16, int8, int4 weight-only kernels | FP8 / INT4 (AWQ, GPTQ, Marlin kernels), FP8 KV cache |
| less overhead | SDPA, fused matmuls, `torch.compile` | CUDA graphs, fused kernels (FlashAttention, FlashInfer) |
| more tokens per read | batching | **continuous batching**: requests join and leave every step |
| more tokens per pass | → [Speculative Decoding From Scratch](Speculative_Decoding_From_Scratch.ipynb) | EAGLE-3, MTP heads, n-gram lookup |
| fewer KV bytes | → [Attention Variants, Measured](Attention_Variants_Measured.ipynb) | GQA, MLA, KV quantization, sparse attention |

**Run it on a GPU.** On a free Colab T4, run all: the ladder, roofline and profiler re-measure on the GPU (the int8 /
int4 rungs are CPU kernels and are skipped there). The next cell saves every number to `inference_results.json`."""),
    ("code", r"""with open("inference_results.json", "w") as f:
    json.dump(RESULTS, f, indent=1, default=lambda o: o if isinstance(o, (int, float, str)) else str(o))
print("saved inference_results.json:", ", ".join(RESULTS))"""),
]

"""Measure, don't guess: generation, timing, the memory roofline, a profiler breakdown and the optimization ladder.

The one equation behind decode speed. Generating one token for one sequence must read every weight once:

    time per token  ≥  bytes of weights / memory bandwidth          (memory-bound: almost always, at batch 1)
    tokens per sec  ≤  bandwidth / bytes per token                  (the roofline)

So the levers are: read fewer bytes (smaller dtype, quantization, smaller KV cache), read them faster (fused kernels,
no wasted copies), or get more tokens per read (batching, speculative decoding).
"""
from __future__ import annotations

import gc
import time
from dataclasses import dataclass, field

import torch

from .model import KV, Model


# ---------------------------------------------------------------------------------------------- generation
@torch.no_grad()
def generate(model: Model, prompt: list[int], n: int = 64, cache: str = "static", temp: float = 0.0,
             eos: int | None = None, seed: int = 0, batch: int = 1, timings: list | None = None) -> list[int]:
    """Plain autoregressive decoding. temp=0 is greedy. `timings` (if a list) gets the seconds of every step."""
    g = torch.Generator().manual_seed(seed)
    ids = torch.tensor([prompt] * batch, device=model.device)
    kv = None if cache == "none" else model.new_cache(len(prompt) + n + 1, cache, batch)
    t = clock(model)
    logits = model(ids, kv, 0)[:, -1]
    if timings is not None:
        timings.append(clock(model) - t)
    out = []
    for step in range(n):
        tok = pick(logits, temp, g)
        out.append(tok[0].item())
        if eos is not None and out[-1] == eos:
            break
        t = clock(model)
        if kv is None:                                      # no cache: run the WHOLE sequence again
            ids = torch.cat([ids, tok[:, None]], 1)
            logits = model(ids)[:, -1]
        else:
            logits = model(tok[:, None], kv, len(prompt) + step)[:, -1]
        if timings is not None:
            timings.append(clock(model) - t)
    return out


def clock(model=None) -> float:
    """time.perf_counter(), after waiting for the GPU (CUDA runs asynchronously)."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def pick(logits, temp: float, g=None):
    if temp == 0:
        return logits.argmax(-1)
    return torch.multinomial((logits.float() / temp).softmax(-1).cpu(), 1, generator=g)[:, 0].to(logits.device)


@dataclass
class Result:
    name: str
    tok_s: float
    ms_per_tok: float
    prefill_ms: float
    gb_per_tok: float
    roofline_frac: float = 0.0
    note: str = ""
    extra: dict = field(default_factory=dict)


def bench(model: Model, prompt: list[int], n: int = 48, cache: str = "static", batch: int = 1, repeats: int = 3,
          name: str = "", bw: float | None = None) -> Result:
    """Decode speed: median per-step time over `repeats` runs, after one warm-up run."""
    generate(model, prompt, min(n, 8), cache, batch=batch)
    steps, pre = [], []
    for _ in range(repeats):
        t = []
        generate(model, prompt, n, cache, batch=batch, timings=t)
        pre.append(t[0]); steps += t[1:]
    ms = 1000 * float(torch.tensor(steps).median())
    gb = model.weight_bytes() / 1e9
    r = Result(name or cache, batch * 1000 / ms, ms, 1000 * float(torch.tensor(pre).median()), gb)
    if bw:
        r.roofline_frac = (gb / bw) * 1000 / ms              # achieved / ideal: ideal ms = GB / (GB/s)
    return r


# ---------------------------------------------------------------------------------------------- the roofline
def bandwidth(gb: float = 1.0, repeats: int = 7, device="cpu") -> float:
    """Measured memory bandwidth in GB/s, with the kernel decode actually runs: a big matrix times a vector
    (bf16, `gb` gigabytes of weights, far bigger than any cache). This is the realistic ceiling for decode."""
    dt = torch.float16 if str(device).startswith("cuda") else torch.bfloat16
    w = torch.randn(8192, int(gb * 1e9 / 2 / 8192), dtype=dt, device=device)
    v = torch.randn(w.shape[1], dtype=dt, device=device)
    w @ v
    best = min(_time(lambda: w @ v) for _ in range(repeats))
    del w; gc.collect()
    return gb / best


def matmul_flops(n: int = 2048, dtype=torch.float32, repeats: int = 5, device="cpu") -> float:
    """Measured peak compute in GFLOP/s for an n×n matmul (2n³ flops)."""
    a, b = torch.randn(n, n, dtype=dtype, device=device), torch.randn(n, n, dtype=dtype, device=device)
    a @ b
    return 2 * n ** 3 / min(_time(lambda: a @ b) for _ in range(repeats)) / 1e9


def _time(fn) -> float:
    t = clock(); fn(); return clock() - t


def arithmetic_intensity(model: Model, batch: int = 1) -> float:
    """FLOPs per byte of one decode step: ~2·params·batch flops over ~params·bytes_per_param bytes."""
    p = sum(m.weight.numel() for m in model.modules() if isinstance(m, torch.nn.Linear))
    return 2 * p * batch / model.weight_bytes()


# ---------------------------------------------------------------------------------------------- profiler
CATEGORIES = [("matmul (weights)", ("addmm", "mm", "linear", "matmul", "bmm", "quantized")),
              ("attention", ("scaled_dot_product", "flash", "softmax", "_efficient_attention", "masked_fill",
                             "repeat_interleave")),
              ("norm + activation", ("rsqrt", "pow", "mean", "silu", "mul", "add", "neg")),
              ("cache copies", ("cat", "copy_", "slice", "index_put", "fill", "zeros")),
              ("reshape / rope", ("view", "transpose", "reshape", "chunk", "split", "contiguous", "to", "_to_copy",
                                   "embedding", "select", "unsqueeze"))]


@torch.no_grad()
def profile_step(model: Model, prompt: list[int], cache: str = "static", steps: int = 8) -> dict:
    """Where the time of one decode step goes, grouped into a few categories (self CPU time, ms per token)."""
    from torch.profiler import ProfilerActivity, profile
    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if model.device.type == "cuda" else [])
    kv = None if cache == "none" else model.new_cache(len(prompt) + steps + 1, cache)
    ids = torch.tensor([prompt], device=model.device)
    model(ids, kv, 0)
    tok = ids[:, -1:]
    wall = clock(model)
    with profile(activities=acts) as prof:
        for s in range(steps):
            if kv is None:
                ids = torch.cat([ids, tok], 1); model(ids)
            else:
                model(tok, kv, len(prompt) + s)
    wall = (clock(model) - wall) * 1000 / steps
    out = {c: 0.0 for c, _ in CATEGORIES}
    out["other"] = 0.0
    for e in prof.key_averages():
        name = e.key.lower().replace("aten::", "")
        t = e.self_cpu_time_total / 1000 / steps
        for cat, keys in CATEGORIES:
            if any(name == k or name.startswith(k) or k in name for k in keys):
                out[cat] += t
                break
        else:
            out["other"] += t
    ops = sum(out.values())
    out["python + launch overhead"] = max(wall - ops, 0.0)
    out["_wall_ms"] = wall
    return out


# ---------------------------------------------------------------------------------------------- the ladder
RUNGS = [
    ("naive: no KV cache",          dict(cache="none",   attn="manual")),
    ("+ KV cache (torch.cat)",      dict(cache="concat", attn="manual")),
    ("+ static KV cache",           dict(cache="static", attn="manual")),
    ("+ fused SDPA attention",      dict(cache="static", attn="sdpa")),
    ("+ fused QKV and gate·up",     dict(cache="static", attn="sdpa", fuse=True)),
    ("+ 16-bit weights",            dict(cache="static", attn="sdpa", fuse=True, half=True)),
    ("+ int8 weights",              dict(cache="static", attn="sdpa", fuse=True, bits=8)),
    ("+ int4 weights",              dict(cache="static", attn="sdpa", fuse=True, bits=4)),
    ("+ torch.compile",             dict(cache="static", attn="sdpa", fuse=True, bits=4, compile=True)),
]


def build(repo: str, attn="sdpa", fuse=False, half=False, bits=None, compile=False, device="cpu", **_):
    """One rung of the ladder: the same model with a set of switches turned on."""
    from .model import load
    from .quant import quantize
    cuda = str(device).startswith("cuda")
    m = load(repo, torch.float16 if (half or bits) and cuda else torch.bfloat16 if half or bits else torch.float32,
             device)
    m.opts["attn"] = attn
    if fuse:
        m.fuse()
    if bits:
        m = quantize(m, bits)                                # CPU kernels; on a GPU use torchao or bitsandbytes
    if compile:
        m.forward = torch.compile(m.forward)
    return m


def ladder(repo: str, prompt: list[int], n: int = 48, bw: float | None = None, rungs=None, device: str = "cpu",
           log=print):
    """Measure one optimization at a time, each on top of the previous ones. Yields Results as it goes."""
    cuda = str(device).startswith("cuda")
    for name, cfg in rungs or RUNGS:
        if cuda and cfg.get("bits"):
            continue                                         # the int8/int4 kernels here are CPU kernels
        t = time.perf_counter()
        m = build(repo, device=device, **cfg)
        r = bench(m, prompt, n, cfg["cache"], name=name, bw=bw)
        r.extra["build_s"] = time.perf_counter() - t
        if log:
            log(f"{name:28s} {r.tok_s:7.1f} tok/s  {r.ms_per_tok:6.1f} ms/token  {r.gb_per_tok:.2f} GB/token"
                + (f"  {100 * r.roofline_frac:3.0f}% of roofline" if bw else ""))
        del m; gc.collect()
        yield r


# ---------------------------------------------------------------------------------------------- long context
@torch.no_grad()
def decode_vs_context(model: Model, contexts=(256, 1024, 2048, 4096, 8192), steps: int = 8, chunk: int = 1024):
    """ms per decoded token after a context of each length (the cache is filled with a chunked prefill).
    Each step reads all weights AND the whole KV cache, so time grows linearly with context."""
    out = {}
    g = torch.Generator().manual_seed(0)
    for n in contexts:
        kv = model.new_cache(n + steps + 1)
        ids = torch.randint(0, model.cfg.vocab, (1, n), generator=g).to(model.device)
        for s in range(0, n, chunk):
            model(ids[:, s:s + chunk], kv, s)
        tok = ids[:, -1:]
        model(tok, kv, n)
        ts = []
        for i in range(steps):
            t = clock(model); model(tok, kv, n + 1 + i); ts.append(clock(model) - t)
        out[n] = 1000 * sorted(ts)[len(ts) // 2]
    return out


def kv_bytes(model: Model, n_tokens: int) -> int:
    c = model.cfg
    return 2 * c.n_layers * c.n_kv_heads * c.head_dim * n_tokens * model.dtype.itemsize


@torch.no_grad()
def prefill_vs_decode(model: Model, n: int = 512) -> dict:
    """Prefill processes n tokens in one pass (compute-bound); decode one at a time (memory-bound)."""
    ids = list(range(100, 100 + n))
    kv = model.new_cache(n + 2)
    t = clock(model); model([ids], kv, 0); pre = clock(model) - t
    t = clock(model); model([[5]], kv, n); dec = clock(model) - t
    return {"prefill_tok_s": n / pre, "decode_tok_s": 1 / dec}

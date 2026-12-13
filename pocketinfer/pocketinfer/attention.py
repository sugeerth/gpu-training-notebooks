"""Attention variants, each a few lines, each measured on a real model: how much KV memory or attention work it
saves, and what it costs in perplexity. Two hooks on the model make them pluggable:

    kv_pre(layer, k, v)       before RoPE: low-rank latent KV (MLA-style), MQA pooling
    kv_hook(layer, k, v)      the cached K, V: quantization (KIVI-style int8 / int4 / int2)
    attn_fn(layer, q, k, v)   which keys each query may read: sliding window, attention sinks, top-k, block-sparse

Perplexity = exp(mean negative log-likelihood) on held-out text. Lower is better; dense attention is the reference.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .model import Model


# ---------------------------------------------------------------------------------------------- measuring
def wikitext_ids(tok, n_tokens: int = 8192, split: str = "test") -> list[int]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    path = hf_hub_download("Salesforce/wikitext", f"wikitext-2-raw-v1/{split}-00000-of-00001.parquet",
                           repo_type="dataset")
    text = "".join(pq.read_table(path).column("text").to_pylist())
    return tok.encode(text[: n_tokens * 6])[:n_tokens]


@torch.no_grad()
def perplexity(model: Model, ids: list[int], ctx: int = 2048, skip: int = 0, **opts) -> float:
    """Perplexity over `ids` in windows of `ctx` tokens. Only tokens after `skip` in each window are scored
    (so every scored token has at least `skip` tokens of context: that's where long-range methods differ)."""
    old = dict(model.opts)
    model.opts.update(opts)
    try:
        nll, n = 0.0, 0
        for s in range(0, len(ids) - ctx + 1, ctx):
            x = torch.tensor([ids[s:s + ctx]], device=model.device)
            logits = model(x)[0, :-1].float()
            loss = F.cross_entropy(logits[skip:], x[0, 1 + skip:], reduction="sum")   # mean NLL → exp → ppl
            nll += loss.item(); n += ctx - 1 - skip
        return math.exp(nll / n)
    finally:
        model.opts = old


def kv_bytes_per_token(model: Model, bits: float = 16, latent: int | None = None, kv_heads: int | None = None):
    """KV cache bytes for one token across all layers."""
    c = model.cfg
    per_layer = latent if latent is not None else 2 * (kv_heads or c.n_kv_heads) * c.head_dim
    return c.n_layers * per_layer * bits / 8


# ---------------------------------------------------------------------------------------------- which keys
def _attend(q, k, v, allowed):
    """Plain attention with an explicit (…, T, S) boolean mask; GQA by repeating K, V."""
    rep = q.shape[1] // k.shape[1]
    k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
    s = (q @ k.transpose(-1, -2)) / math.sqrt(q.shape[-1])
    return s.masked_fill(~allowed, float("-inf")).softmax(-1) @ v


def causal(T, S, device=None):
    return torch.ones(T, S, dtype=torch.bool, device=device).tril(S - T)


def window(w: int, sinks: int = 0):
    """Sliding-window attention (Mistral, Gemma) and attention sinks (StreamingLLM, Xiao et al. 2023):
    each query sees the last `w` tokens, plus the first `sinks` tokens of the sequence."""
    def fn(layer, q, k, v):
        T, S = q.shape[2], k.shape[2]
        i = torch.arange(S - T, S, device=q.device)[:, None]
        j = torch.arange(S, device=q.device)[None, :]
        return _attend(q, k, v, (j <= i) & ((i - j < w) | (j < sinks)))
    return fn


def topk(kk: int, local: int = 64):
    """Oracle top-k: every query reads only its kk highest-scoring keys (plus a local window). This is the ceiling
    for learned sparse-attention selectors such as DeepSeek Sparse Attention's lightning indexer."""
    def fn(layer, q, k, v):
        T, S = q.shape[2], k.shape[2]
        rep = q.shape[1] // k.shape[1]
        kr = k.repeat_interleave(rep, 1)
        s = (q @ kr.transpose(-1, -2)) / math.sqrt(q.shape[-1])
        base = causal(T, S, q.device)
        s = s.masked_fill(~base, float("-inf"))
        n = min(kk, S)
        thresh = s.topk(n, -1).values[..., -1:]
        i = torch.arange(S - T, S, device=q.device)[:, None]; j = torch.arange(S, device=q.device)[None, :]
        allowed = base & ((s >= thresh) | (i - j < local))
        return _attend(q, k, v, allowed)
    return fn


def block_sparse(block: int = 64, top_blocks: int = 4, first: bool = True):
    """Mixture of Block Attention (MoBA, Moonshot 2025) / the selection branch of NSA (DeepSeek 2025):
    split keys into blocks, score each block by q · mean(keys in block), and read only the best `top_blocks`
    blocks plus the query's own block (and, like NSA, the first block, where the attention sink lives).
    Selection is cheap (one score per block), so this saves real work."""
    def fn(layer, q, k, v):
        B, H, T, d = q.shape
        S = k.shape[2]
        rep = H // k.shape[1]
        nb = (S + block - 1) // block
        pad = nb * block - S
        kp = F.pad(k, (0, 0, 0, pad))
        cent = kp.view(B, k.shape[1], nb, block, d).mean(3).repeat_interleave(rep, 1)   # (B, H, nb, d)
        bs = q @ cent.transpose(-1, -2)                                                  # (B, H, T, nb)
        ar = torch.arange(nb, device=q.device)[None, :]
        own = torch.arange(S - T, S, device=q.device) // block
        future = ar > own[:, None]                                # can't pick the future
        always = ar == own[:, None]                              # always own block
        if first:
            always = always | (ar == 0)                           # ... and the sink block
        bs = bs.masked_fill(future, float("-inf")).masked_fill(always, float("inf"))
        pick = bs.topk(min(top_blocks + 1 + first, nb), -1).indices                              # (B, H, T, n)
        chosen = torch.zeros(B, H, T, nb, dtype=torch.bool, device=q.device).scatter_(-1, pick, True)
        chosen &= ~future
        allowed = chosen.repeat_interleave(block, -1)[..., :S] & causal(T, S, q.device)
        return _attend(q, k, v, allowed)
    return fn


# ---------------------------------------------------------------------------------------------- smaller KV
def quantize_kv(bits: int = 8, group: int = 32, keys: str = "channel"):
    """KIVI (Liu et al. 2024): quantize keys per CHANNEL (keys have outlier channels) and values per TOKEN,
    asymmetric min/max in groups. keys="token" quantizes keys per token too (the naive way), to show the difference.
    Simulated: quantize then dequantize, so we measure the accuracy cost."""
    levels = 2 ** bits - 1

    def q(x, dim):
        mn, mx = x.amin(dim, keepdim=True), x.amax(dim, keepdim=True)
        s = (mx - mn).clamp(min=1e-6) / levels
        return ((x - mn) / s).round().clamp(0, levels) * s + mn

    def per_token(x):                                             # groups of `group` channels within each token
        B, H, T, d = x.shape
        return q(x.float().view(B, H, T, -1, min(group, d)), -1).view(B, H, T, d)

    def fn(layer, k, v):
        B, H, T, d = k.shape
        if keys == "channel":                                     # each channel, over groups of `group` tokens
            g = min(group, T)
            Tp = (T + g - 1) // g * g
            kp = F.pad(k.float(), (0, 0, 0, Tp - T), mode="replicate").view(B, H, Tp // g, g, d)
            kq = q(kp, 3).view(B, H, Tp, d)[:, :, :T]
        else:
            kq = per_token(k)
        return kq.to(k.dtype), per_token(v).to(v.dtype)
    return fn


@torch.no_grad()
def kv_stats(model: Model, ids: list[int], ctx: int = 1024):
    """Collect pre-RoPE K and V outputs for every layer on calibration text (for PCA)."""
    store = {}

    def grab(layer, k, v):
        store.setdefault(layer, []).append(torch.cat([k, v], -1)[0].float().cpu())
        return k, v
    model.opts["kv_pre"] = grab
    try:
        model([ids[:ctx]])
    finally:
        model.opts.pop("kv_pre")
    return {i: torch.cat(v) for i, v in store.items()}


def low_rank_kv(stats: dict, rank: int):
    """MLA-style latent KV, retrofitted (in the spirit of MHA2MLA / TransMLA, 2025): cache a rank-r latent
    c = Pᵀ[k; v] per token instead of k and v, and rebuild k, v = P c when attending. P = the top-r principal
    directions of real [k; v] outputs (PCA on calibration text). RoPE is applied after rebuilding k, which is
    why DeepSeek's MLA keeps a separate small RoPE key; this retrofit keeps it simple and pays recompute."""
    P = {}
    for i, X in stats.items():
        mu = X.mean(0)
        U, S, Vh = torch.linalg.svd(X - mu, full_matrices=False)
        P[i] = (Vh[:rank].T, mu)                                  # (2·kv_dim, r)

    def fn(layer, k, v):
        Pm, mu = (t.to(k.device) for t in P[layer])
        kv = torch.cat([k, v], -1).float()
        c = (kv - mu) @ Pm                                        # the latent that would be cached: r numbers
        rec = (c @ Pm.T + mu).to(k.dtype)
        return rec.split([k.shape[-1], v.shape[-1]], -1)
    return fn


def pool_kv_heads(n_kv: int, keep: int = 1):
    """GQA → fewer KV heads without retraining (Ainslie et al. 2023 initialise this way, then uptrain): average
    neighbouring KV heads down to `keep` heads. Measured here WITHOUT the uptraining, to show why it's needed."""
    def fn(layer, k, v):
        B, T, D = k.shape
        d = D // n_kv
        def pool(x):
            x = x.view(B, T, keep, n_kv // keep, d).mean(3, keepdim=True)
            return x.expand(B, T, keep, n_kv // keep, d).reshape(B, T, D)
        return pool(k), pool(v)
    return fn

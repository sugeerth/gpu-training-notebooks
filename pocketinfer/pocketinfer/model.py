"""A Llama-style decoder written from scratch, about 150 lines, that loads real Hugging Face weights.

Every speed trick in pocketinfer is a switch on this one model, so each one can be measured on its own:

    cache   "none"   recompute the whole sequence for every new token (what you get without a KV cache)
            "concat" a KV cache that grows with torch.cat (simple, but copies the whole cache every step)
            "static" a KV cache allocated once; new keys are written in place (and rollback is free)
    attn    "manual" softmax(QKᵀ/√d)V spelled out, with K and V copied to every query head
            "sdpa"   PyTorch's fused scaled_dot_product_attention, GQA-aware (no copies)
    fused   merge q/k/v into one matmul and gate/up into another: fewer, bigger kernels

The math (one layer):  x ← x + Attn(RMSNorm(x));  x ← x + W_down( SiLU(W_gate x) ⊙ W_up x )
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class Config:
    dim: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    hidden: int
    vocab: int
    rope_theta: float = 10000.0
    eps: float = 1e-5
    tie: bool = True

    @property
    def head_dim(self) -> int:
        return self.dim // self.n_heads

    @classmethod
    def from_hf(cls, c: dict) -> "Config":
        return cls(c["hidden_size"], c["num_hidden_layers"], c["num_attention_heads"],
                   c.get("num_key_value_heads", c["num_attention_heads"]), c["intermediate_size"], c["vocab_size"],
                   c.get("rope_theta", 10000.0), c.get("rms_norm_eps", 1e-5), c.get("tie_word_embeddings", False))

    def n_params(self) -> int:
        d, h, kv = self.dim, self.hidden, self.n_kv_heads * self.head_dim
        per_layer = d * d * 2 + d * kv * 2 + 3 * d * h + 2 * d
        return self.n_layers * per_layer + self.vocab * d * (1 if self.tie else 2) + d


class RMSNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.weight, self.eps = nn.Parameter(torch.ones(dim)), eps

    def forward(self, x):                                   # x / rms(x) · g, computed in fp32 for stability
        x32 = x.float()
        return (x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


def rope_tables(cfg: Config, n: int, device=None):
    """Rotary embeddings: rotate each pair of dims by an angle that grows with position, pos · θ^(-2i/d)."""
    inv = 1.0 / (cfg.rope_theta ** (torch.arange(0, cfg.head_dim, 2, device=device).float() / cfg.head_dim))
    ang = torch.outer(torch.arange(n, device=device).float(), inv)
    ang = torch.cat([ang, ang], -1)
    return ang.cos(), ang.sin()


def rope(x, cos, sin):                                      # x: (B, H, T, d); cos/sin: (T, d)
    x1, x2 = x.chunk(2, -1)
    return x * cos + torch.cat([-x2, x1], -1) * sin


class KV:
    """The KV cache. 'static' preallocates (layers, B, H_kv, max_len, d); 'concat' grows with torch.cat."""

    def __init__(self, cfg: Config, kind: str = "static", batch: int = 1, max_len: int = 2048, dtype=torch.float32,
                 device=None):
        self.kind, self.len, self.max_len = kind, 0, max_len
        shape = (cfg.n_layers, batch, cfg.n_kv_heads, max_len, cfg.head_dim)
        if kind == "static":
            self.k = torch.zeros(shape, dtype=dtype, device=device)
            self.v = torch.zeros(shape, dtype=dtype, device=device)
        else:
            self.k, self.v = [None] * cfg.n_layers, [None] * cfg.n_layers

    def update(self, layer: int, k, v, pos: int):
        T = k.shape[2]
        if self.kind == "static":
            self.k[layer, :, :, pos:pos + T] = k
            self.v[layer, :, :, pos:pos + T] = v
            return self.k[layer, :, :, :pos + T], self.v[layer, :, :, :pos + T]
        if self.k[layer] is None or pos == 0:
            self.k[layer], self.v[layer] = k, v
        else:                                                # keep only the first `pos` (rollback), then append
            self.k[layer] = torch.cat([self.k[layer][:, :, :pos], k], 2)
            self.v[layer] = torch.cat([self.v[layer][:, :, :pos], v], 2)
        return self.k[layer], self.v[layer]

    def nbytes(self) -> int:
        if self.kind == "static":
            return 2 * self.k[:, :, :, :self.len].numel() * self.k.element_size()
        return sum(2 * t.numel() * t.element_size() for t in self.k if t is not None)


class Layer(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        d, kv = cfg.dim, cfg.n_kv_heads * cfg.head_dim
        self.cfg = cfg
        self.q, self.k, self.v, self.o = nn.Linear(d, d, False), nn.Linear(d, kv, False), nn.Linear(d, kv, False), \
            nn.Linear(d, d, False)
        self.gate, self.up, self.down = nn.Linear(d, cfg.hidden, False), nn.Linear(d, cfg.hidden, False), \
            nn.Linear(cfg.hidden, d, False)
        self.n1, self.n2 = RMSNorm(d, cfg.eps), RMSNorm(d, cfg.eps)
        self.qkv = self.gate_up = None                       # filled by Model.fuse()

    def attention(self, x, cos, sin, cache, i, pos, mask, opts):
        B, T, _ = x.shape
        c, hd = self.cfg, self.cfg.head_dim
        if self.qkv is not None:
            q, k, v = self.qkv(x).split([c.dim, c.n_kv_heads * hd, c.n_kv_heads * hd], -1)
        else:
            q, k, v = self.q(x), self.k(x), self.v(x)
        if opts.get("kv_pre"):                               # experiments on K, V before RoPE (low-rank latents)
            k, v = opts["kv_pre"](i, k, v)
        q = rope(q.view(B, T, c.n_heads, hd).transpose(1, 2), cos, sin)
        k = rope(k.view(B, T, c.n_kv_heads, hd).transpose(1, 2), cos, sin)
        v = v.view(B, T, c.n_kv_heads, hd).transpose(1, 2)
        if opts.get("kv_hook"):                              # experiments on the cached K, V (quantization, ...)
            k, v = opts["kv_hook"](i, k, v)
        if cache is not None:
            k, v = cache.update(i, k, v, pos)
        if mask is None and T > 1:                           # causal, with an offset when a cache precedes us
            S = k.shape[2]
            mask = torch.ones(T, S, dtype=torch.bool, device=x.device).tril(S - T)
        if opts.get("attn_fn"):                              # experiments on WHICH keys each query reads
            y = opts["attn_fn"](i, q, k, v)
        elif opts.get("attn", "sdpa") == "sdpa":
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)
        else:
            rep = c.n_heads // c.n_kv_heads                  # GQA, the naive way: copy each KV head `rep` times
            k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
            s = (q @ k.transpose(-1, -2)) / math.sqrt(hd)
            if mask is not None:
                s = s.masked_fill(~mask, float("-inf"))
            y = s.softmax(-1) @ v
        return self.o(y.transpose(1, 2).reshape(B, T, c.dim))

    def mlp(self, x):
        if self.gate_up is not None:
            g, u = self.gate_up(x).chunk(2, -1)
        else:
            g, u = self.gate(x), self.up(x)
        return self.down(F.silu(g) * u)

    def forward(self, x, cos, sin, cache, i, pos, mask, opts):
        x = x + self.attention(self.n1(x), cos, sin, cache, i, pos, mask, opts)
        return x + self.mlp(self.n2(x))


class Model(nn.Module):
    def __init__(self, cfg: Config, max_pos: int = 8192):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab, cfg.dim)
        self.layers = nn.ModuleList(Layer(cfg) for _ in range(cfg.n_layers))
        self.norm = RMSNorm(cfg.dim, cfg.eps)
        self.head = nn.Linear(cfg.dim, cfg.vocab, False)
        cos, sin = rope_tables(cfg, max_pos)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.opts = {"attn": "sdpa"}

    def forward(self, ids, cache: KV | None = None, pos: int = 0, mask=None, n_layers: int | None = None,
                hidden: bool = False):
        """ids (B, T) -> logits (B, T, vocab). With a cache, `pos` is where these tokens start.
        n_layers < all: exit early (the 'self-speculative' draft). hidden=True also returns the last hidden state."""
        if not torch.is_tensor(ids):                        # plain lists are fine: [[1, 2, 3]]
            ids = torch.tensor(ids, device=self.device)
        T = ids.shape[1]
        x = self.embed(ids)
        if pos + T > self.cos.shape[0]:                     # longer than the rotary tables: grow them
            self.cos, self.sin = rope_tables(self.cfg, 2 * (pos + T), self.device)
        cos, sin = self.cos[pos:pos + T].to(x.dtype), self.sin[pos:pos + T].to(x.dtype)
        if mask is None and T > 1 and not self.opts.get("attn_fn"):   # causal, offset by what's cached: built once
            S = pos + T if cache is not None else T
            mask = torch.ones(T, S, dtype=torch.bool, device=x.device).tril(S - T)
        for i, layer in enumerate(self.layers[:n_layers]):
            x = layer(x, cos, sin, cache, i, pos, mask, self.opts)
        if cache is not None and n_layers is None:
            cache.len = pos + T
        h = self.norm(x)
        return (self.head(h), x if hidden == "pre" else h) if hidden else self.head(h)

    @property
    def device(self):
        return self.embed.weight.device

    @property
    def dtype(self):
        return self.embed.weight.dtype

    def new_cache(self, max_len: int, kind: str = "static", batch: int = 1) -> "KV":
        return KV(self.cfg, kind, batch, max_len, self.dtype, self.device)

    @torch.no_grad()
    def fuse(self):
        """Merge q,k,v -> one matmul and gate,up -> one matmul. Same math, fewer and bigger kernels."""
        for L in self.layers:
            if L.qkv is not None:
                continue
            L.qkv = nn.Linear(L.q.in_features, L.q.out_features + 2 * L.k.out_features, False).to(L.q.weight)
            L.qkv.weight.copy_(torch.cat([L.q.weight, L.k.weight, L.v.weight]))
            L.gate_up = nn.Linear(L.gate.in_features, 2 * L.gate.out_features, False).to(L.gate.weight)
            L.gate_up.weight.copy_(torch.cat([L.gate.weight, L.up.weight]))
            del L.q, L.k, L.v, L.gate, L.up                  # free the originals: the fused copies replace them
            L.q = L.k = L.v = L.gate = L.up = None
        return self

    def weight_bytes(self) -> int:
        """Bytes one decode step must read: every matmul weight once, plus the norms. The embedding table is
        only looked up (one row), so it doesn't count, unless it doubles as the output head."""
        from .quant import nbytes
        n = sum(nbytes(m) for m in self.modules())
        n += sum(p.numel() * p.element_size() for name, p in self.named_parameters() if name.endswith("n1.weight")
                 or name.endswith("n2.weight"))
        return n


# ---------------------------------------------------------------------------------------------- loading
def local_path(repo: str) -> Path:
    """A Hugging Face repo id (downloaded once, then cached) or a local folder with config.json + *.safetensors."""
    if Path(repo).is_dir():
        return Path(repo)
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo, allow_patterns=["*.json", "*.safetensors", "*.txt"]))


def load(repo: str = "HuggingFaceTB/SmolLM2-360M-Instruct", dtype=torch.float32, device="cpu"):
    """Download (once) and load a Llama-architecture checkpoint into the from-scratch Model."""
    from safetensors.torch import load_file
    path = local_path(repo)
    cfg = Config.from_hf(json.loads((path / "config.json").read_text()))
    sd = {}
    for f in sorted(path.glob("*.safetensors")):
        sd.update(load_file(f))
    with torch.device("meta"):
        model = Model(cfg)
    model = model.to_empty(device=device)
    names = {"embed.weight": "model.embed_tokens.weight", "norm.weight": "model.norm.weight",
             "head.weight": "model.embed_tokens.weight" if cfg.tie else "lm_head.weight"}
    hf = {"q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj", "o": "self_attn.o_proj",
          "gate": "mlp.gate_proj", "up": "mlp.up_proj", "down": "mlp.down_proj",
          "n1": "input_layernorm", "n2": "post_attention_layernorm"}
    for i in range(cfg.n_layers):
        for ours, theirs in hf.items():
            names[f"layers.{i}.{ours}.weight"] = f"model.layers.{i}.{theirs}.weight"
    with torch.no_grad():
        for ours, theirs in names.items():
            model.get_parameter(ours).copy_(sd[theirs])
        if cfg.tie:
            model.head.weight = model.embed.weight
        cos, sin = rope_tables(cfg, 8192, device)
        model.cos, model.sin = cos, sin
    model = model.to(dtype).eval()
    model.name = repo.split("/")[-1]
    return model


class Tokenizer:
    """The model's own tokenizer.json via the `tokenizers` library, plus the ChatML template SmolLM2 uses."""

    def __init__(self, repo: str = "HuggingFaceTB/SmolLM2-360M-Instruct"):
        from tokenizers import Tokenizer as T
        self.tok = T.from_file(str(local_path(repo) / "tokenizer.json"))
        self.eos = self.tok.token_to_id("<|im_end|>")

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text).ids

    def decode(self, ids) -> str:
        return self.tok.decode(list(ids))

    def chat(self, user: str, system: str = "You are a helpful AI assistant named SmolLM, trained by Hugging Face"):
        return self.encode(f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n"
                           f"<|im_start|>assistant\n")

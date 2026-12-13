"""Weight-only quantization: store weights in 8 or 4 bits, multiply with bf16 activations in one fused kernel.

Decode reads every weight once per token, so halving the bytes nearly halves the time. The math:

    int8, per output row:      W ≈ s_row · q,            q ∈ {-128..127},  s_row = max|W_row| / 127
    int4, per group of g cols: W ≈ (q - 8) · s + z,      q ∈ {0..15},      s = (max - min) / 15,  z = min + 8s

Both kernels (torch._weight_int8pack_mm, aten._weight_int4pack_mm_for_cpu) dequantize inside the matmul, so the
full-precision weight never exists in memory. These are the same kernels gpt-fast uses on CPU.
On a GPU, use torchao / bitsandbytes / Marlin kernels instead: the idea and the error are the same.
"""
from __future__ import annotations

import torch
from torch import nn


class Int8Linear(nn.Module):
    def __init__(self, lin: nn.Linear):
        super().__init__()
        w = lin.weight.detach().float()
        s = w.abs().amax(1).clamp(min=1e-8) / 127
        self.register_buffer("q", (w / s[:, None]).round().clamp(-128, 127).to(torch.int8))
        self.register_buffer("s", s.to(torch.bfloat16))
        self.in_features, self.out_features = lin.in_features, lin.out_features

    def forward(self, x):
        shape = x.shape
        y = torch._weight_int8pack_mm(x.reshape(-1, shape[-1]).to(torch.bfloat16), self.q, self.s)
        return y.view(*shape[:-1], -1)


def _group(k: int, largest: int = 128) -> int:
    return next(g for g in (128, 64, 32) if g <= largest and k % g == 0)


class Int4Linear(nn.Module):
    def __init__(self, lin: nn.Linear, group: int | None = None):
        super().__init__()
        w = lin.weight.detach().float()
        N, K = w.shape
        g = _group(K, group or 128)
        wg = w.view(N, K // g, g)
        mn, mx = wg.amin(-1), wg.amax(-1)
        s = (mx - mn).clamp(min=1e-8) / 15
        z = mn + 8 * s
        q = ((wg - mn[..., None]) / s[..., None]).round().clamp(0, 15).to(torch.int32).view(N, K)
        self.register_buffer("packed", torch.ops.aten._convert_weight_to_int4pack_for_cpu(q, 1))
        self.register_buffer("sz", torch.stack([s, z], -1).transpose(0, 1).contiguous().to(torch.bfloat16))
        self.group, self.in_features, self.out_features = g, K, N
        self.nbytes = N * K // 2 + self.sz.numel() * 2

    def forward(self, x):
        shape = x.shape
        y = torch.ops.aten._weight_int4pack_mm_for_cpu(x.reshape(-1, shape[-1]).to(torch.bfloat16), self.packed,
                                                       self.group, self.sz)
        return y.view(*shape[:-1], -1)


def quantize(model, bits: int = 8, head: bool = True, group: int = 128, head_bits: int | None = None):
    """Replace every nn.Linear (and the output head, untied from the embedding) by its int8 or int4 version.
    group: int4 group size (smaller = more scales, better accuracy). head_bits: quantize the head differently
    (the output layer is the most sensitive matrix; 8 bits there costs little and saves a lot of accuracy)."""
    make = {8: Int8Linear, 4: lambda lin: Int4Linear(lin, group)}
    model = model.to(torch.bfloat16)
    for layer in model.layers:
        for name, mod in list(layer.named_children()):
            if isinstance(mod, nn.Linear):
                setattr(layer, name, make[bits](mod))
    if head:
        model.head = make[head_bits or bits](model.head)
    model.bits = bits
    return model


@torch.no_grad()
def awq_scale(model, calib_ids: list[int], alpha: float = 0.5, chunk: int = 1024):
    """Activation-aware scaling (the idea of AWQ, Lin et al. 2024), in its simplest exact form.
    Input channels that carry large activations matter most, so scale their weight columns UP by s_j before
    quantizing (they get finer levels relative to their size), and fold 1/s_j into the RMSNorm that feeds them:
        W · x  =  (W · diag(s)) · (diag(1/s) · x)        with  s_j = mean|x_j|^alpha   (normalized)
    The model computes exactly the same function before quantization. Applies to the fused q/k/v and gate/up
    matmuls (the ones an RMSNorm feeds). Call on a fused 16-bit model, then quantize()."""
    stats, hooks = {}, []
    for i, L in enumerate(model.layers):
        for nm in ("n1", "n2"):
            def grab(mod, inp, out, key=(i, nm)):
                stats[key] = stats.get(key, 0) + out.float().abs().reshape(-1, out.shape[-1]).mean(0)
            hooks.append(getattr(L, nm).register_forward_hook(grab))
    try:
        for s0 in range(0, len(calib_ids), chunk):
            model([calib_ids[s0:s0 + chunk]])
    finally:
        for h in hooks:
            h.remove()
    for i, L in enumerate(model.layers):
        for nm, lin in (("n1", L.qkv), ("n2", L.gate_up)):
            sc = stats[(i, nm)].clamp(min=1e-5).pow(alpha)
            sc = (sc / sc.mean()).to(lin.weight.dtype)
            lin.weight.mul_(sc[None, :])
            getattr(L, nm).weight.div_(sc)
    return model


def nbytes(module) -> int:
    """Bytes a decode step reads from this module's weights."""
    if isinstance(module, Int4Linear):
        return module.nbytes
    if isinstance(module, Int8Linear):
        return module.q.numel() + module.s.numel() * 2
    if isinstance(module, nn.Linear):
        return module.weight.numel() * module.weight.element_size()
    return 0

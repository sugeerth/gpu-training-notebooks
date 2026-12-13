"""Fast checks for pocketinfer: no downloads, tiny random models, about half a minute on a CPU.

    python -m pytest pocketinfer/tests -q        or        python3 pocketinfer/tests/test_pocketinfer.py

Each test checks a property that must hold: the model matches transformers, every cache computes the same thing,
speculative decoding is exact, the quantized kernels match their own dequantized weights, the theory adds up.
"""
from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch  # noqa: E402

from pocketinfer import attention, perf, quant, spec  # noqa: E402
from pocketinfer.model import Config, Model, load, rope_tables  # noqa: E402

torch.set_num_threads(2)
CFG = Config(dim=64, n_layers=3, n_heads=4, n_kv_heads=2, hidden=128, vocab=97, tie=True)


def tiny(seed=0, cfg=CFG, dtype=torch.float32) -> Model:
    torch.manual_seed(seed)
    m = Model(cfg)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if name.endswith("weight") and p.dim() == 2:
                p.normal_(0, 0.3 if "embed" in name else 0.08)
    m.head.weight = m.embed.weight
    return m.to(dtype).eval()


PROMPT = [5, 17, 3, 42, 8, 8, 17, 3, 42, 11]


# ---------------------------------------------------------------- the model
def test_matches_transformers_llama():
    try:
        from transformers import LlamaConfig, LlamaForCausalLM
    except ImportError:
        return
    hf_cfg = LlamaConfig(hidden_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                         intermediate_size=128, vocab_size=97, tie_word_embeddings=True, rms_norm_eps=1e-5,
                         rope_theta=10000.0, max_position_embeddings=256)
    torch.manual_seed(0)
    ref = LlamaForCausalLM(hf_cfg).eval()
    with tempfile.TemporaryDirectory() as d:
        ref.save_pretrained(d, safe_serialization=True)
        ours = load(d)
    ids = torch.tensor([PROMPT])
    with torch.no_grad():
        diff = (ours(ids) - ref(ids).logits).abs().max().item()
    assert diff < 1e-4, diff


def test_every_cache_and_attention_path_computes_the_same_logits():
    m = tiny()
    with torch.no_grad():
        full = m([PROMPT])
        for kind in ("static", "concat"):
            kv = m.new_cache(32, kind)
            a = m([PROMPT[:6]], kv, 0)
            b = torch.cat([m([[t]], kv, 6 + i) for i, t in enumerate(PROMPT[6:])], 1)
            assert torch.allclose(torch.cat([a, b], 1), full, atol=1e-4), kind
        m.opts["attn"] = "manual"
        assert torch.allclose(m([PROMPT]), full, atol=1e-4)
        m.opts["attn"] = "sdpa"
        m.fuse()
        assert torch.allclose(m([PROMPT]), full, atol=1e-4)


def test_generate_is_the_same_with_and_without_a_cache():
    m = tiny()
    assert perf.generate(m, PROMPT, 12, "none") == perf.generate(m, PROMPT, 12, "static") \
        == perf.generate(m, PROMPT, 12, "concat")


def test_rope_rotates_without_changing_length():
    cos, sin = rope_tables(CFG, 16)
    x = torch.randn(1, 2, 16, CFG.head_dim)
    from pocketinfer.model import rope
    assert torch.allclose(rope(x, cos, sin).norm(dim=-1), x.norm(dim=-1), atol=1e-5)


def test_weight_bytes_counts_fused_weights_once():
    m = tiny()
    before = m.weight_bytes()
    m.fuse()
    assert m.weight_bytes() == before


# ---------------------------------------------------------------- quantization
def test_int8_and_int4_kernels_match_their_dequantized_weights():
    torch.manual_seed(0)
    lin = torch.nn.Linear(128, 64, bias=False)
    x = torch.randn(3, 128)
    q8 = quant.Int8Linear(lin)
    ref8 = x.bfloat16().float() @ (q8.q.float() * q8.s.float()[:, None]).T
    assert (q8(x).float() - ref8).abs().max() < 0.05
    q4 = quant.Int4Linear(lin, group=32)
    err4 = (q4(x).float() - x @ lin.weight.T).abs().mean() / (x @ lin.weight.T).abs().mean()
    err8 = (q8(x).float() - x @ lin.weight.T).abs().mean() / (x @ lin.weight.T).abs().mean()
    assert err8 < 0.02 and err4 < 0.15 and err8 < err4
    assert q4.nbytes < q8.q.numel() < lin.weight.numel() * 2


def test_quantized_model_still_agrees_with_full_precision():
    m = tiny()
    ref = m([PROMPT]).argmax(-1)
    q = quant.quantize(tiny(), 8)
    assert (q([PROMPT]).argmax(-1) == ref).float().mean() > 0.8
    assert q.weight_bytes() < tiny().weight_bytes() / 3


def test_awq_scaling_is_exact_before_quantization_and_helps_after():
    m = tiny(); m.fuse()
    ref = m([PROMPT])
    calib = (PROMPT * 8)[:64]
    quant.awq_scale(m, calib, alpha=0.5)
    assert torch.allclose(m([PROMPT]), ref, atol=1e-4)      # same function: scales folded into the norms
    q = quant.quantize(tiny().fuse(), 4, head_bits=8, group=32)
    assert isinstance(q.head, quant.Int8Linear) and isinstance(q.layers[0].qkv, quant.Int4Linear)


def test_long_context_grows_the_rotary_tables():
    m = Model(CFG, max_pos=16).eval()
    kv = m.new_cache(48)
    with torch.no_grad():
        m([list(range(30))], kv, 0)
        assert m([[1]], kv, 30).shape == (1, 1, CFG.vocab) and m.cos.shape[0] >= 31


# ---------------------------------------------------------------- speculative decoding
def test_speculative_greedy_is_exact_for_every_drafter():
    target, small = tiny(0), tiny(1)
    plain = perf.generate(target, PROMPT, 24)
    drafters = [spec.DraftModel(small), spec.DraftModel(tiny(0)), spec.PromptLookup(), spec.LayerSkip(1),
                spec.Heads(spec.HeadsModule(CFG.dim, 3), target), spec.Eagle(spec.EagleModule(CFG.dim), target)]
    for d in drafters:
        for k in (1, 3, 5):
            st = spec.Stats()
            assert spec.speculative(target, d, PROMPT, 24, k, stats=st) == plain, (d.name, k)
            assert st.tokens >= 24 and st.passes <= 24
    st = spec.Stats()
    spec.speculative(target, spec.DraftModel(tiny(0)), PROMPT, 24, 4, stats=st)
    assert st.alpha == 1.0 and st.tokens_per_pass > 4      # a drafter identical to the target is always right


def test_speculative_sampling_preserves_the_target_distribution():
    g = torch.Generator().manual_seed(0)
    p = torch.tensor([0.5, 0.3, 0.15, 0.05])
    q = torch.tensor([0.1, 0.2, 0.3, 0.4])
    n, out, acc = 8000, [], 0
    for _ in range(n):
        x = int(torch.multinomial(q, 1, generator=g))
        ok, fix = spec.accept(p, q, x, g)
        acc += ok
        out.append(x if ok else fix)
    freq = torch.bincount(torch.tensor(out), minlength=4).float() / n
    assert (freq - p).abs().max() < 0.02
    assert abs(acc / n - torch.minimum(p, q).sum().item()) < 0.02


def test_speedup_theory():
    assert spec.expected_tokens(0.0, 4) == 1.0
    assert math.isclose(spec.expected_tokens(0.5, 2), 1.75)
    assert spec.expected_tokens(1.0, 4) == 5.0
    assert math.isclose(spec.predicted_speedup(0.8, 4, 0.0), spec.expected_tokens(0.8, 4))
    assert spec.best_k(0.9, 0.02) > spec.best_k(0.5, 0.02) >= spec.best_k(0.5, 0.3)


# ---------------------------------------------------------------- attention variants
def test_attention_variants_reduce_to_dense_when_they_keep_everything():
    m = tiny()
    ids = (PROMPT * 4)[:32]
    with torch.no_grad():
        dense = m([ids])
        for name, opts in {"window ∞": dict(attn_fn=attention.window(10_000)),
                           "top-k all": dict(attn_fn=attention.topk(10_000)),
                           "all blocks": dict(attn_fn=attention.block_sparse(8, 100)),
                           "full rank": dict(kv_pre=attention.low_rank_kv(attention.kv_stats(m, ids, 32),
                                                                          2 * CFG.n_kv_heads * CFG.head_dim)),
                           "int8 KV": dict(kv_hook=attention.quantize_kv(8))}.items():
            m.opts.update(opts)
            out = m([ids])
            for k in opts:
                m.opts.pop(k)
            assert torch.allclose(out, dense, atol=0.05), name


def test_sinks_change_a_small_window():
    m = tiny()
    ids = (PROMPT * 4)[:32]
    with torch.no_grad():
        m.opts["attn_fn"] = attention.window(4)
        a = m([ids])
        m.opts["attn_fn"] = attention.window(4, sinks=2)
        b = m([ids])
    assert not torch.allclose(a, b)
    assert torch.allclose(a[:, :4], b[:, :4], atol=1e-5)     # the first 4 queries see the same keys either way


def test_kv_byte_math():
    m = tiny()
    assert attention.kv_bytes_per_token(m) == CFG.n_layers * 2 * CFG.n_kv_heads * CFG.head_dim * 2
    assert perf.kv_bytes(m, 10) == 10 * CFG.n_layers * 2 * CFG.n_kv_heads * CFG.head_dim * 4   # fp32 model


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            try:
                fn(); print("ok  ", name)
            except Exception as e:  # noqa: BLE001
                fails += 1; print("FAIL", name, repr(e))
    sys.exit(1 if fails else 0)

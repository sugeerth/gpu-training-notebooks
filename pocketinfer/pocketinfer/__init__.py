"""pocketinfer: make a real LLM fast, from scratch, and measure every step.

    model       a Llama-style decoder in ~200 lines that loads real Hugging Face weights (bit-exact)
    perf        generation, timing, the memory roofline, a profiler breakdown, the optimization ladder
    quant       int8 / int4 weight-only quantization with fused kernels
    spec        speculative decoding: draft model, prompt lookup, layer skip, Medusa heads, EAGLE-style drafter
    attention   sliding windows + sinks, top-k and block-sparse attention, KV quantization, latent (MLA-style) KV
    viz         one visual language for the charts
"""
__version__ = "0.1.0"

from . import attention, model, perf, quant, spec, viz  # noqa: F401

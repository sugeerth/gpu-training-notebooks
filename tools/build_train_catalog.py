#!/usr/bin/env python3
"""Build the model catalog for demo/will-it-train.html from the checkpoints themselves.

A training-memory calculator is only as good as its parameter counts, and current open models
are no longer one formula: hybrid linear/full attention (Qwen3.5+), hundreds of experts, sliding vs
global head sizes, per-layer embeddings and KV sharing (Gemma 4), latent attention (GLM), MTP heads,
vision and audio towers. So nothing here is derived from a formula. For every model this script:

  1. reads config.json (layers, hidden size, vocab, experts, attention layout);
  2. reads the header of every safetensors shard with an HTTP range request. That's a few KB per
     shard, never the weights, and it gives the exact shape of every tensor;
  3. classifies every tensor (embedding, LM head, dense linear, expert linear, router/norm/bias,
     vision/audio) and sums them. Tensors a checkpoint stores but transformers never builds are
     kept apart as `dropped`: MTP heads (Qwen3.5+, GLM) and the K/V projections of Gemma 4's
     KV-shared layers. They're on disk, never in GPU memory. tools/check_loaded_params.py checks
     total - dropped against the model transformers actually instantiates, for every entry;
  4. records Hugging Face's own reported parameter count, so CI can check the census adds up.

Output: demo/train-models.json (read by the notebook) and demo/train-models.js (read by the page).

    python tools/build_train_catalog.py            # rebuild everything (needs huggingface.co)
    python tools/build_train_catalog.py --only Qwen/Qwen3.5-9B
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime
import json
import os
import re
import ssl
import struct
import sys
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OUT_JSON = REPO / "demo" / "train-models.json"
OUT_JS = REPO / "demo" / "train-models.js"
HF = "https://huggingface.co"

# (display name, repo to read, family, note). Repos are BF16 checkpoints, since quantized ones
# (MXFP4/FP8) store packed bytes, not parameters. Mirrors are used where the original is gated.
MODELS = [
    # -- small and classic: what a free T4 actually trains, and what the notebook measures
    ("Qwen2.5-0.5B",      "Qwen/Qwen2.5-0.5B",                      "Qwen2.5",  "dense · measured on T4"),
    ("Qwen2.5-1.5B",      "Qwen/Qwen2.5-1.5B",                      "Qwen2.5",  "dense · measured on T4"),
    ("Qwen2.5-3B",        "Qwen/Qwen2.5-3B",                        "Qwen2.5",  "dense"),
    ("Qwen2.5-7B",        "Qwen/Qwen2.5-7B",                        "Qwen2.5",  "dense"),
    ("Llama-3.2-1B",      "unsloth/Llama-3.2-1B",                   "Llama",    "dense"),
    ("Llama-3.2-3B",      "unsloth/Llama-3.2-3B",                   "Llama",    "dense"),
    ("Llama-3.1-8B",      "unsloth/Llama-3.1-8B",                   "Llama",    "dense"),
    ("Llama-3.3-70B",     "unsloth/Llama-3.3-70B-Instruct",         "Llama",    "dense"),
    # -- Qwen 3.5 / 3.6 / 3.8 / 4: hybrid Gated-DeltaNet + full attention, 248k vocab
    ("Qwen3.5-0.8B",      "Qwen/Qwen3.5-0.8B",                      "Qwen3.5",  "hybrid linear attention"),
    ("Qwen3.5-2B",        "Qwen/Qwen3.5-2B",                        "Qwen3.5",  "hybrid linear attention"),
    ("Qwen3.5-4B",        "Qwen/Qwen3.5-4B",                        "Qwen3.5",  "hybrid linear attention"),
    ("Qwen3.5-9B",        "Qwen/Qwen3.5-9B",                        "Qwen3.5",  "hybrid linear attention"),
    ("Qwen3.5-27B",       "Qwen/Qwen3.5-27B",                       "Qwen3.5",  "hybrid linear attention"),
    ("Qwen3.8-27B",       "Qwen/Qwen3.8-27B",                       "Qwen3.8",  "hybrid linear attention"),
    ("Qwen3-30B-A3B",     "Qwen/Qwen3-30B-A3B-Instruct-2507",       "Qwen3",    "MoE 128 experts"),
    ("Qwen3.6-35B-A3B",   "Qwen/Qwen3.6-35B-A3B",                   "Qwen3.6",  "hybrid · MoE 256 experts"),
    ("Qwen4-35B-A3B",     "Qwen/Qwen4-35B-A3B",                     "Qwen4",    "hybrid · MoE 256 experts"),
    ("Qwen3.5-122B-A10B", "Qwen/Qwen3.5-122B-A10B",                 "Qwen3.5",  "hybrid · MoE"),
    # -- Gemma 4: sliding + global attention, 262k vocab
    ("Gemma-4-E2B",       "google/gemma-4-E2B-it",                  "Gemma 4",  "per-layer embeddings"),
    ("Gemma-4-E4B",       "google/gemma-4-E4B-it",                  "Gemma 4",  "per-layer embeddings"),
    ("Gemma-4-12B",       "google/gemma-4-12B-it",                  "Gemma 4",  "sliding + global"),
    ("Gemma-4-26B-A4B",   "google/gemma-4-26B-A4B-it",              "Gemma 4",  "MoE 128 experts"),
    ("Gemma-4-31B",       "google/gemma-4-31B-it",                  "Gemma 4",  "sliding + global"),
    # -- others
    ("gpt-oss-20b",       "unsloth/gpt-oss-20b-BF16",               "gpt-oss",  "MoE 32 experts"),
    ("gpt-oss-120b",      "unsloth/gpt-oss-120b-BF16",              "gpt-oss",  "MoE 128 experts"),
    ("Ministral-3-3B",    "mistralai/Ministral-3-3B-Instruct-2512-BF16",  "Ministral 3", "dense + vision"),
    ("Ministral-3-8B",    "mistralai/Ministral-3-8B-Instruct-2512-BF16",  "Ministral 3", "dense + vision"),
    ("Ministral-3-14B",   "mistralai/Ministral-3-14B-Instruct-2512-BF16", "Ministral 3", "dense + vision"),
    ("GLM-4.7-Flash",     "zai-org/GLM-4.7-Flash",                  "GLM",      "latent attention · MoE 64"),
]

FLOAT_DTYPES = {"BF16", "F16", "F32", "F64"}
EXTRA_PARTS = ("vision", "visual", "audio", "image", "multi_modal", "mm_projector", "embed_vision",
               "embed_audio", "patch_embed", "speech")
# stored in the checkpoint, never instantiated by transformers (so never on the GPU)
DROPPED_PARTS = ("mtp",)
KV_SHARED_DROPPED = ("self_attn.k_proj.", "self_attn.v_proj.", "self_attn.k_norm.")


def _ctx():
    ca = os.environ.get("SSL_CERT_FILE") or os.environ.get("REQUESTS_CA_BUNDLE")
    return ssl.create_default_context(cafile=ca) if ca else ssl.create_default_context()


CTX = _ctx()


def get(url: str, rng: tuple[int, int] | None = None) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "will-it-train-catalog"})
    if rng:
        req.add_header("Range", f"bytes={rng[0]}-{rng[1]}")
    with urllib.request.urlopen(req, context=CTX, timeout=60) as r:
        return r.read()


def get_json(url: str):
    return json.loads(get(url))


def shard_header(repo: str, fname: str) -> dict:
    url = f"{HF}/{repo}/resolve/main/{fname}"
    n = struct.unpack("<Q", get(url, (0, 7)))[0]
    return json.loads(get(url, (8, 8 + n - 1)))


def census(repo: str, cfg: dict) -> dict:
    files = [s["rfilename"] for s in get_json(f"{HF}/api/models/{repo}")["siblings"]]
    shards = sorted(f for f in files if f.endswith(".safetensors") and "/" not in f
                    and not f.startswith("consolidated"))
    if not shards:
        raise RuntimeError("no safetensors shards")
    with cf.ThreadPoolExecutor(8) as ex:
        headers = list(ex.map(lambda f: shard_header(repo, f), shards))

    t = cfg.get("text_config", cfg)
    n_layers = t["num_hidden_layers"]
    n_exp = t.get("num_experts") or t.get("num_local_experts") or t.get("n_routed_experts") or 0
    topk = t.get("num_experts_per_tok") or t.get("top_k_experts") or t.get("experts_per_token") or 0

    acc = dict(total=0, embed=0, ple=0, head=0, extra=0, dropped=0, dense_linear=0, expert_linear=0,
               small=0, lora_io_dense=0, lora_io_expert=0)
    kv_shared_from = n_layers - (t.get("num_kv_shared_layers") or 0)
    dtypes = set()
    head_shape = None
    for h in headers:
        for name, meta in h.items():
            if name == "__metadata__":
                continue
            shape, dt = meta["shape"], meta["dtype"]
            numel = 1
            for s in shape:
                numel *= s
            acc["total"] += numel
            low = name.lower()
            m = re.search(r"\blayers\.(\d+)\.", name)
            layer = int(m.group(1)) if m else None
            if any(p in low for p in EXTRA_PARTS):
                acc["extra"] += numel            # other modalities: carried, frozen
                continue
            if any(p in low for p in DROPPED_PARTS) or (layer is not None and "layers." in name and (
                    layer >= n_layers or (layer >= kv_shared_from and any(p in low for p in KV_SHARED_DROPPED)))):
                acc["dropped"] += numel          # MTP heads, KV-shared K/V: on disk, never loaded
                continue
            if dt not in FLOAT_DTYPES and numel <= 4096:
                acc["small"] += numel            # integer index buffers (e.g. n-gram embedding tables)
                continue
            dtypes.add(dt)
            if low.endswith("embed_tokens.weight") or low.endswith("wte.weight"):
                acc["embed"] += numel
            elif "embed" in low and len(shape) == 2 and shape[0] > 10000:
                acc["ple"] += numel              # per-layer / n-gram embedding tables: lookups, not matmuls
            elif low.endswith("lm_head.weight"):
                acc["head"] += numel
                head_shape = shape
            elif ".experts." in low or low.split(".")[-2:-1] == ["experts"] or ".experts" in low:
                if len(shape) == 3 and "bias" not in low:          # fused [E, a, b]
                    acc["expert_linear"] += numel
                    acc["lora_io_expert"] += shape[0] * (shape[1] + shape[2])
                elif len(shape) == 2 and "bias" not in low and min(shape) > 64:   # one expert
                    acc["expert_linear"] += numel
                    acc["lora_io_expert"] += shape[0] + shape[1]
                else:
                    acc["small"] += numel
            elif layer is not None and len(shape) == 2 and min(shape) > 64 and not (
                    n_exp and shape[0] == n_exp and ("gate" in low or "router" in low)):
                acc["dense_linear"] += numel     # every LoRA-targetable projection in a block
                acc["lora_io_dense"] += shape[0] + shape[1]
            else:
                acc["small"] += numel            # norms, biases, routers, convs, gates, scalars
    if not dtypes <= FLOAT_DTYPES:
        raise RuntimeError(f"quantized tensors present ({sorted(dtypes - FLOAT_DTYPES)}); use a BF16 repo")

    hidden, vocab = t["hidden_size"], t["vocab_size"]
    tied = acc["head"] == 0
    # attention layout: which layers attend over the whole sequence, which over a window,
    # and which are linear (constant cost per token)
    types = t.get("layer_types") or (["full_attention"] * n_layers)
    hd = t.get("head_dim") or hidden // t["num_attention_heads"]
    ghd = t.get("global_head_dim") or hd
    q_full = sum(t["num_attention_heads"] * ghd for x in types if x == "full_attention")
    q_slide = sum(t["num_attention_heads"] * hd for x in types if x == "sliding_attention")
    n_linear = sum(1 for x in types if "linear" in x)
    heads, kvh = t["num_attention_heads"], t.get("num_key_value_heads") or t["num_attention_heads"]
    heads_full = sum(heads for x in types if x == "full_attention")
    heads_slide = sum(heads for x in types if x == "sliding_attention")
    kv_full = sum(kvh * ghd for x in types if x == "full_attention")     # K (and V) width, summed over layers
    kv_slide = sum(kvh * hd for x in types if x == "sliding_attention")

    active_expert_io = acc["lora_io_expert"] * topk / n_exp if n_exp else 0
    return dict(
        layers=n_layers, hidden=hidden, vocab=vocab, tied=tied,
        experts=n_exp, topk=topk, **acc,
        # mean (in + out) width of the projections one token passes through per block
        act_io=(acc["lora_io_dense"] + active_expert_io) / n_layers,
        attn_full_q=q_full, attn_slide_q=q_slide, window=t.get("sliding_window") or 0,
        linear_layers=n_linear, heads_full=heads_full, heads_slide=heads_slide,
        kv_full=kv_full, kv_slide=kv_slide, dtypes=sorted(dtypes),
        head_rows=head_shape[0] if head_shape else vocab,
    )


def published(repo: str) -> int | None:
    try:
        st = get_json(f"{HF}/api/models/{repo}?expand[]=safetensors").get("safetensors") or {}
        return st.get("total")
    except Exception:
        return None


def build_one(entry):
    name, repo, family, note = entry
    cfg = get_json(f"{HF}/{repo}/resolve/main/config.json")
    c = census(repo, cfg)
    info = get_json(f"{HF}/api/models/{repo}")
    c.update(name=name, hf_id=repo, family=family, note=note,
             released=(info.get("createdAt") or "")[:10], hf_total=published(repo),
             params_b=round(c["total"] / 1e9, 2),
             # parameters one token actually multiplies through: blocks, its share of experts, LM head
             active_b=round((c["dense_linear"] + (c["expert_linear"] * c["topk"] / c["experts"] if c["experts"] else 0)
                             + c["vocab"] * c["hidden"]) / 1e9, 2))
    return name, c


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", help="hf repo ids to (re)build")
    args = ap.parse_args()
    old = json.loads(OUT_JSON.read_text())["models"] if OUT_JSON.exists() else {}
    todo = [m for m in MODELS if not args.only or m[1] in args.only]
    built, failed = {}, []
    with cf.ThreadPoolExecutor(4) as ex:
        futs = {ex.submit(build_one, m): m for m in todo}
        for f in cf.as_completed(futs):
            m = futs[f]
            try:
                name, c = f.result()
                built[name] = c
                chk = "" if not c["hf_total"] else f"  (HF reports {c['hf_total']/1e9:.2f}B)"
                print(f"  ok  {name:<18} {c['params_b']:>7.2f}B total  {c['active_b']:>6.2f}B active"
                      f"  L={c['layers']:<3} E={c['experts']:<3} vocab={c['vocab']}{chk}")
            except Exception as e:
                failed.append(m[0])
                print(f"  ERR {m[0]:<18} {e}")
    models = {}
    for name, *_ in MODELS:                     # keep catalog order; keep old entries on failure
        if name in built:
            models[name] = built[name]
        elif name in old:
            models[name] = old[name]
    out = {"generated": datetime.date.today().isoformat(), "source": "config.json + safetensors headers",
           "models": models}
    OUT_JSON.write_text(json.dumps(out, indent=1) + "\n")
    OUT_JS.write_text("/* Generated by tools/build_train_catalog.py from each model's config.json and\n"
                      "   safetensors headers. Do not edit by hand. */\n"
                      f"const TRAIN_MODELS = {json.dumps(models, indent=1)};\n"
                      "if (typeof module !== \"undefined\") module.exports = {TRAIN_MODELS};\n")
    print(f"\n{len(models)} models -> {OUT_JSON.relative_to(REPO)}, {OUT_JS.relative_to(REPO)}"
          + (f"  ({len(failed)} failed: {', '.join(failed)})" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Generate Will_It_Train_Measured.ipynb and scripts/will_it_train_measure.py from one source.

The notebook (free Colab, Kaggle, Studio Lab) and the script (`uv run` on your own GPU) run the
same code cells, so they can't drift. Edit this file, then:

    python tools/make_will_it_train.py           # rewrite both
    python tools/make_will_it_train.py --check   # CI: fail if either is stale

The notebook's nav cell is kept as it is (tools/validate_notebooks.py owns the chain).
"""
import argparse, difflib, json, os, sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--check", action="store_true")
ap.add_argument("--notebook", default=str(REPO / "Will_It_Train_Measured.ipynb"))
ap.add_argument("--script", default=str(REPO / "scripts" / "will_it_train_measure.py"))
ARGS = ap.parse_args()
OUT = ARGS.notebook
nav = "<!--nav--> PLACEHOLDER"
if os.path.exists(OUT):
    old = json.load(open(OUT))
    src = old["cells"][0]["source"]
    nav = src if isinstance(src, str) else "".join(src)

cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})
def figure(s):
    # A chart that fails prints a note; it never stops Run all before the results link.
    body = "\n".join(("    " + l) if l.strip() else l for l in s.strip("\n").split("\n"))
    code("try:\n" + body + "\nexcept Exception as _e:\n    print(f\"(chart skipped: {type(_e).__name__}: {_e})\")")

md(nav)

md(r"""
# Will It Train? (measured)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sugeerth/gpu-training-notebooks/blob/main/Will_It_Train_Measured.ipynb)
[![Open In Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/sugeerth/gpu-training-notebooks/blob/main/Will_It_Train_Measured.ipynb)
[![Open In SageMaker Studio Lab](https://studiolab.sagemaker.aws/studiolab.svg)](https://studiolab.sagemaker.aws/import/github/sugeerth/gpu-training-notebooks/blob/main/Will_It_Train_Measured.ipynb)
[![Run on Gradient](https://assets.paperspace.io/img/gradient-badge.svg)](https://console.paperspace.com/github/sugeerth/gpu-training-notebooks/blob/main/Will_It_Train_Measured.ipynb)

The [**Will it train?**](https://sugeerth.github.io/gpu-training-notebooks/demo/will-it-train.html) page predicts
what a fine-tune puts on a GPU for 29 current open models: Qwen3.5 and Qwen4, Gemma 4, gpt-oss, Ministral 3,
GLM-4.7, Llama 3. It also predicts how much each optimization saves, from a naive PyTorch loop up to a fully
tuned one. This notebook checks those predictions on whatever GPU you get, then sends the results back to the page.

It runs three things:

1. **The perf ladder.** It starts with one configuration in its naive form (eager attention, full logits, no
   checkpointing, fp32 Adam, padded batches) and adds one optimization at a time. At each step it measures
   memory and speed. The page draws your measured steps over its predicted ladder.
2. **The suite.** About 30 configurations: Full, LoRA, DoRA and QLoRA; SFT and DPO; sequence and batch sweeps;
   8-bit Adam; a "model zoo" of current small models; and **online RL (GRPO)**, which samples real rollouts with
   `generate()` and then trains on them, timing the two halves separately. Each run records the peak memory, a memory trace
   through one step (after every transformer block), tokens per second, and whether it ran out of memory.
3. **The projection back.** A link (also embedded below) opens the page with your measurements drawn on top: on
   the memory bar, the step timeline, the ladder, the heatmaps and a predicted-vs-measured scatter. The page
   also replaces its assumed GPU utilization with the one you measured.

**Everything here is free.** No account keys, no tokens, no paid GPUs: every model it downloads is public.

| Where | GPU (free) | Steps |
|---|---|---|
| **Colab** | T4, 16 GB | 1. *Runtime → Change runtime type → T4 GPU*  2. *Runtime → Run all* |
| **Kaggle** | 2× T4 (uses one) | 1. *Settings → Accelerator → GPU T4 ×2*  2. *Settings → Internet → on*  3. *Run all* |
| **SageMaker Studio Lab** | T4 | open with the badge, start a GPU runtime, *Run all* |
| **Your own GPU** | anything with CUDA | `uv run https://raw.githubusercontent.com/sugeerth/gpu-training-notebooks/main/scripts/will_it_train_measure.py` |

**Quick** mode (the default) takes about 10 minutes on a T4. **Full** takes about 30. Either way:

* **Nothing to restart.** The install doesn't touch the runtime's PyTorch, so *Run all* goes straight through.
* **Nothing is lost.** Every finished run is saved to `will_it_train_progress.json`. If the runtime crashes or
  you stop it, *Run all* again picks up where it stopped.
* **No dead ends.** A model that won't load is skipped, an out-of-memory error is recorded as a result, and a
  chart that fails prints a note instead of stopping the notebook. The link to your results always arrives.
* **No GPU?** It still runs: you get the predictions and charts, and nothing is measured.
""")

md("## 0 · One choice\n\n**Quick** (about 10 minutes on a free T4) or **full** (about 30). Then *Runtime → Run all*.")
code(r"""
MODE = "quick"  # @param ["quick", "full"]
""")

md("## 1 · Setup")
code(r"""
# Upgrades only the libraries this needs. The runtime's own PyTorch is kept, so no restart is needed.
%pip -q install -U "transformers>=4.57" "peft>=0.17" "bitsandbytes>=0.46" "accelerate>=1.0"
%pip -q install --no-deps liger-kernel   # optional fast fused loss; a plain-PyTorch fallback is built in
""")
code(r"""
import gc, json, math, os, sys, time, zlib, base64, datetime, urllib.request
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

def detect_platform():
    env = os.environ
    if env.get("WIT_PLATFORM"):
        return env["WIT_PLATFORM"]
    if "google.colab" in sys.modules or env.get("COLAB_RELEASE_TAG"):
        return "Colab"
    if env.get("KAGGLE_KERNEL_RUN_TYPE"):
        return "Kaggle"
    if any(k.startswith("PAPERSPACE") for k in env):
        return "Paperspace"
    if any(k.startswith("LIGHTNING_") for k in env):
        return "Lightning"
    if "studio-lab-user" in str(Path.home()):
        return "SageMaker Studio Lab"
    if env.get("SPACE_ID"):
        return "HF Space"
    return "local"


PLATFORM = detect_platform()
try:
    from IPython import get_ipython
    IN_NOTEBOOK = get_ipython() is not None
except ImportError:
    IN_NOTEBOOK = False
# What to run. The script version sets these from --quick / --no-ladder / --no-suite / --no-rl.
MODE = globals().get("MODE", "quick")          # set in section 0 (or --full for the script)
QUICK = MODE != "full"
RUN_LADDER = globals().get("RUN_LADDER", True)
RUN_SUITE = globals().get("RUN_SUITE", True)
RUN_RL = globals().get("RUN_RL", True)

HAS_GPU = torch.cuda.is_available()
if HAS_GPU:
    props = torch.cuda.get_device_properties(0)
    GPU_NAME, N_GPUS = props.name, torch.cuda.device_count()
    VRAM_GB = torch.cuda.mem_get_info(0)[1] / 1e9
    SM = props.major * 10 + props.minor
    # bf16 needs Ampere (sm_80) or newer; T4 (sm_75) and P100 (sm_60) train in fp16 with loss scaling
    AMP_DTYPE = torch.bfloat16 if props.major >= 8 else torch.float16
    print(f"platform : {PLATFORM}")
    print(f"GPU      : {GPU_NAME} x{N_GPUS}  ({VRAM_GB:.1f} GB each, sm_{SM}). Measuring on GPU 0.")
    print(f"autocast : {AMP_DTYPE}")
else:
    GPU_NAME, N_GPUS, VRAM_GB, SM, AMP_DTYPE = "none", 0, 0.0, 0, torch.float16
    print(f"platform : {PLATFORM}. No GPU: the predictions and charts still run, but nothing is measured.")
    print("  Colab : Runtime -> Change runtime type -> T4 GPU, then Run all")
    print("  Kaggle: Settings -> Accelerator -> GPU T4 x2 (and Internet on), then Run all")
print(f"torch    : {torch.__version__}")
""")

md(r"""
## 2 · The catalog: 29 models, read from their checkpoints

The page doesn't use a parameter count from a model card. `tools/build_train_catalog.py` reads each
checkpoint's `config.json` and the headers of its safetensors shards, and sorts every tensor into a class:
attention/MLP matrices, expert matrices, embeddings, per-layer or n-gram lookup tables, the LM head, vision or
audio towers, and small tensors. The classes matter because they cost different amounts. QLoRA quantizes
matrices but keeps embeddings in 16-bit, an MoE runs only its active experts, and a frozen vision tower
still takes up memory. This cell loads that catalog: the repository copy if the notebook was cloned,
otherwise the copy on GitHub.
""")
code(r"""
CATALOG_URL = "https://raw.githubusercontent.com/sugeerth/gpu-training-notebooks/main/demo/train-models.json"
local = next((p for p in (Path("demo/train-models.json"), Path("../demo/train-models.json")) if p.exists()), None)
if local:
    CATALOG = json.loads(local.read_text())
else:
    try:
        with urllib.request.urlopen(CATALOG_URL, timeout=30) as f:
            CATALOG = json.load(f)
    except OSError as e:
        raise SystemExit(f"Can't reach GitHub ({e}). On Kaggle: Settings -> Internet -> on, then Run all.")
TRAIN_MODELS = CATALOG["models"]
print(f"{len(TRAIN_MODELS)} models, catalog of {CATALOG['generated']} ({'local' if local else 'GitHub'})\n")
print(f"{'model':<20}{'total':>9}{'active':>9}  {'lookup':>7}  {'towers':>7}  family")
for name, m in TRAIN_MODELS.items():
    print(f"{name:<20}{m['params_b']:>8.2f}B{m['active_b']:>8.2f}B  {(m['embed']+m['ple'])/1e9:>6.2f}B"
          f"  {m['extra']/1e9:>6.2f}B  {m['family']}")
""")

md(r"""
## 3 · The prediction: the same arithmetic as the page

This cell is a line-for-line port of `demo/train-model.js`. The function and key names match the page's on
purpose. CI (`tools/verify_will_it_train.py`) runs both on thousands of random configurations and fails if
any number differs by more than one part in a billion, so comparing a measurement with this cell is the
same as comparing it with the page.

How it works:

* **Several candidate peaks, not one sum.** Memory can peak at the end of the forward pass (activations and
  logits alive), at the end of backward (every gradient alive), at the optimizer step (Adam's temporaries)
  or, for GRPO, while the rollouts are generated (KV cache).
* **Bytes per trained parameter** depend on precision and optimizer. Mixed precision with AdamW costs 16 bytes;
  8-bit Adam cuts that to 10; pure bf16 stores 2-byte weights, gradients and moments.
* **Logits:** 10 bytes per token per vocabulary entry. With Qwen3.5's 248k vocabulary, that's 2.5 MB per
  token, and only fused cross-entropy removes it.
* **Activations** are counted from the inputs of each projection a token passes through, so linear-attention
  layers, sliding windows and top-k experts each come out right.
""")
code(r"""
# ---- must match demo/train-model.js exactly (CI checks) ----
TRAIN_GPUS = {
    "T4":        {"vram": 16,  "tflops": 65,   "fp8": 0,    "bw": 0.32, "bf16": False, "mfu": 0.30},
    "P100":      {"vram": 16,  "tflops": 18.7, "fp8": 0,    "bw": 0.73, "bf16": False, "mfu": 0.35},
    "L4":        {"vram": 24,  "tflops": 121,  "fp8": 242,  "bw": 0.30, "bf16": True,  "mfu": 0.35},
    "A10G":      {"vram": 24,  "tflops": 125,  "fp8": 0,    "bw": 0.60, "bf16": True,  "mfu": 0.35},
    "RTX 4090":  {"vram": 24,  "tflops": 165,  "fp8": 330,  "bw": 1.01, "bf16": True,  "mfu": 0.40},
    "RTX 5090":  {"vram": 32,  "tflops": 209,  "fp8": 419,  "bw": 1.79, "bf16": True,  "mfu": 0.40},
    "A100 40GB": {"vram": 40,  "tflops": 312,  "fp8": 0,    "bw": 1.56, "bf16": True,  "mfu": 0.40},
    "A100 80GB": {"vram": 80,  "tflops": 312,  "fp8": 0,    "bw": 2.04, "bf16": True,  "mfu": 0.40},
    "H100 80GB": {"vram": 80,  "tflops": 989,  "fp8": 1979, "bw": 3.35, "bf16": True,  "mfu": 0.35},
    "H200":      {"vram": 141, "tflops": 989,  "fp8": 1979, "bw": 4.80, "bf16": True,  "mfu": 0.35},
    "B200":      {"vram": 180, "tflops": 2250, "fp8": 4500, "bw": 8.00, "bf16": True,  "mfu": 0.35},
    "MI300X":    {"vram": 192, "tflops": 1307, "fp8": 2615, "bw": 5.30, "bf16": True,  "mfu": 0.30},
}
CUDA_CONTEXT_GB = 1.0
FRAG_HEADROOM = 0.95
NF4_BYTES = 0.5 + 0.127 / 8
LOGIT_BYTES = 2 + 4 + 4
LIGER_BYTES_PER_HIDDEN = 8
PAD_FRACTION = 0.35
PCIE_GBPS = 12
SHARD_SCALING = {"ddp": 0.92, "zero2": 0.88, "zero3": 0.75}
TRAIN_METHODS = {
    "full":   {"label": "Full",   "trainsAll": True,  "mfu": 1.0,  "passes": 3},
    "lora":   {"label": "LoRA",   "trainsAll": False, "mfu": 1.0,  "passes": 2},
    "dora":   {"label": "DoRA",   "trainsAll": False, "mfu": 0.7,  "passes": 2},
    "qlora":  {"label": "QLoRA",  "trainsAll": False, "mfu": 0.6,  "passes": 2},
    "galore": {"label": "GaLore", "trainsAll": True,  "mfu": 0.85, "passes": 3},
}
TRAIN_OBJECTIVES = {
    "sft":   {"label": "SFT",   "seqMult": 1, "ref": False, "gen": False, "critic": False, "rm": False, "genMult": 1},
    "dpo":   {"label": "DPO",   "seqMult": 2, "ref": True,  "gen": False, "critic": False, "rm": False, "genMult": 1},
    "simpo": {"label": "SimPO", "seqMult": 2, "ref": False, "gen": False, "critic": False, "rm": False, "genMult": 1},
    "kto":   {"label": "KTO",   "seqMult": 1, "ref": True,  "gen": False, "critic": False, "rm": False, "genMult": 1},
    "grpo":  {"label": "GRPO",  "seqMult": 1, "ref": True,  "gen": True,  "critic": False, "rm": False, "genMult": 1},
    "dapo":  {"label": "DAPO",  "seqMult": 1, "ref": False, "gen": True,  "critic": False, "rm": False, "genMult": 1.5},
    "rloo":  {"label": "RLOO",  "seqMult": 1, "ref": True,  "gen": True,  "critic": False, "rm": False, "genMult": 1},
    "ppo":   {"label": "PPO",   "seqMult": 1, "ref": True,  "gen": True,  "critic": True,  "rm": True,  "genMult": 1},
}
TRAIN_ROLLOUT = {
    "hf":   {"label": "HF generate",      "bwEff": 0.5, "layerMs": 0.4,  "copy": False},
    "vllm": {"label": "vLLM (colocated)", "bwEff": 0.8, "layerMs": 0.02, "copy": True},
}
TRAIN_OPTIMIZERS = {
    "adamw":     {"label": "AdamW",       "state": 8,   "temp": 4},
    "adamw8bit": {"label": "8-bit AdamW", "state": 2,   "temp": 0},
    "lion":      {"label": "Lion",        "state": 4,   "temp": 2},
    "muon":      {"label": "Muon",        "state": 4,   "temp": 0},
    "adafactor": {"label": "Adafactor",   "state": 0.5, "temp": 0},
}
SPEEDUPS = {"compile": 1.10, "fp8": 1.35, "eager": 0.80, "actOffload": 0.90, "optOffload": 0.60, "moe": 0.60}


def loaded_params(m):   # MTP heads and KV-shared K/V are on disk, never instantiated
    return m["total"] - m.get("dropped", 0)


def text_params(m):
    return loaded_params(m) - m["extra"]


def matmul_params(m):
    return m["dense_linear"] + (m["expert_linear"] * m["topk"] / m["experts"] if m["experts"] else 0) + m["vocab"] * m["hidden"]


def lora_params(m, rank, on_experts):
    return rank * (m["lora_io_dense"] + (m["lora_io_expert"] if on_experts else 0))


def act_bytes_per_token_layer(m):
    return 2 * (m["act_io"] + 2 * m["hidden"])


def kv_bytes_per_token(m, seq):
    slide_share = min(1, m["window"] / seq) if m["window"] else 1
    return 2 * 2 * (m["kv_full"] + m["kv_slide"] * slide_share)


def train_fit(c):
    g, m = TRAIN_GPUS[c["gpu"]], TRAIN_MODELS[c["model"]]
    meth, obj, opt = TRAIN_METHODS[c["method"]], TRAIN_OBJECTIVES[c["objective"]], TRAIN_OPTIMIZERS[c["optim"]]
    n = c["n"]
    shard = c["shard"] if n > 1 else "ddp"
    fp8 = c["precision"] == "fp8" and g["fp8"] > 0
    pure = c["precision"] == "bf16"
    text = text_params(m)

    # ---- what is trained, and what each trained parameter costs at rest
    if meth["trainsAll"]:
        trainable = text
    else:
        trainable = lora_params(m, c["rank"], c["loraExperts"]) + (
            (m["lora_io_dense"] + (m["lora_io_expert"] if c["loraExperts"] else 0)) / 2 if c["method"] == "dora" else 0)
    w_bytes = 2 if pure else 4
    g_bytes = 2 if pure else 4
    s_bytes = opt["state"] * (0.5 if pure and c["optim"] != "adamw8bit" and c["optim"] != "adafactor" else 1)

    ref = casts = grad_head = 0
    frozen_extra = 2 * m["extra"]
    if c["method"] == "full":
        weights = w_bytes * text + frozen_extra
        grads = g_bytes * text
        optim = s_bytes * text
        casts = 0 if pure else (1 if fp8 else 2) * matmul_params(m)
        grad_head = g_bytes * m["vocab"] * m["hidden"]
    elif c["method"] == "galore":
        matrices = m["dense_linear"] + m["expert_linear"]
        io = m["lora_io_dense"] + m["lora_io_expert"]
        weights = 2 * text + frozen_extra
        grads = 2 * (matrices / m["layers"] + (text - matrices))
        optim = 4 * c["rank"] * 1.5 * io + opt["state"] * (text - matrices)
        grad_head = 2 * m["vocab"] * m["hidden"]
    else:
        base = (NF4_BYTES * (m["dense_linear"] + m["expert_linear"]) + 2 * (text - m["dense_linear"] - m["expert_linear"])
                if c["method"] == "qlora" else 2 * text)
        weights = base + frozen_extra + w_bytes * trainable
        grads = g_bytes * trainable
        optim = s_bytes * trainable
    if obj["ref"] and c["method"] not in ("lora", "qlora", "dora"):
        ref = 2 * text
    rm = 2 * text if obj["rm"] else 0
    step_temp = opt["temp"] * ((text - m["dense_linear"] - m["expert_linear"]) if c["method"] == "galore" else trainable)
    if c["optOffload"] and meth["trainsAll"]:
        optim = 0
        step_temp = 0
        if c["method"] == "full":
            weights = weights - (w_bytes - 2) * text

    if shard in ("zero2", "zero3"):
        grads /= n; optim /= n; grad_head /= n; step_temp /= n
    z3 = n if shard == "zero3" else 1
    if shard == "zero3":
        weights /= n; ref /= n; casts /= n
    critic = 0
    if obj["critic"]:
        critic = (weights - frozen_extra / z3 if meth["trainsAll"] else w_bytes * trainable / z3) + grads + optim
    rollout = TRAIN_ROLLOUT[c.get("rollout") or "hf"]
    rollout_copy = 2 * text / n if obj["gen"] and rollout["copy"] else 0
    frozen = ref + rm / z3

    # ---- tokens in flight and what they keep alive
    tokens = c["mb"] * c["seq"] * obj["seqMult"]
    per_tok_layer = act_bytes_per_token_layer(m) * (0.7 if fp8 else 1)
    if c["ckpt"]:
        acts = tokens * ((0 if c["actOffload"] else m["layers"] * 2 * m["hidden"]) + per_tok_layer)
    else:
        acts = tokens * m["layers"] * per_tok_layer
    if not c["flash"]:
        seqs = tokens / c["seq"]
        window = min(c["seq"], m["window"]) if m["window"] else c["seq"]
        per_layer_scores = 2 * 2 * seqs * c["seq"]
        full = m["heads_full"] * per_layer_scores * c["seq"] + m["heads_slide"] * per_layer_scores * window
        n_attn = m["layers"] - m["linear_layers"]
        acts += full / max(1, n_attn) if c["ckpt"] else full
    if c["method"] == "dora":
        acts += 4 * m["dense_linear"] / m["layers"]
    logits = tokens * m["hidden"] * LIGER_BYTES_PER_HIDDEN if c["liger"] else tokens * m["vocab"] * LOGIT_BYTES

    # ---- GRPO generation
    chunks = (c.get("genChunks") or 1) if obj["gen"] else 1
    kv_cache = c["group"] * c["mb"] * c["seq"] * kv_bytes_per_token(m, c["seq"]) / chunks if obj["gen"] else 0

    fixed = weights + optim + frozen + critic + rollout_copy
    fwd_peak = fixed + casts + acts + logits + grad_head
    bwd_peak = fixed + grads
    step_peak = fixed + grads + step_temp
    sleep = optim if obj["gen"] and c.get("rlSleep") else 0
    gen_peak = fixed - sleep + kv_cache + c["group"] * c["mb"] * m["vocab"] * 4 / chunks if obj["gen"] else 0
    allocated = max(fwd_peak, bwd_peak, step_peak, gen_peak)
    peak_phase = ("forward" if allocated == fwd_peak else "optimizer" if allocated == step_peak
                  else "generation" if allocated == gen_peak else "backward")
    overhead = CUDA_CONTEXT_GB * 1e9
    total = allocated + overhead
    vram = g["vram"] * 1e9
    verdict = "yes" if total <= vram * FRAG_HEADROOM else "tight" if total <= vram else "no"

    # ---- throughput, in useful (non-padding) training tokens per second
    attn_fwd = (2 * m["attn_full_q"] * c["seq"]
                + 2 * m["attn_slide_q"] * (min(c["seq"], m["window"]) if m["window"] else c["seq"]))
    fwd = 2 * matmul_params(m) + attn_fwd
    passes = (meth["passes"] + (1 if c["ckpt"] else 0) + (1 if obj["ref"] else 0)
              + (meth["passes"] + 1 if obj["critic"] else 0))
    flops_per_token = fwd * passes
    peak = g["fp8"] if fp8 else g["tflops"]
    eff = (c.get("mfu") or g["mfu"]) * meth["mfu"]
    if m["experts"]: eff *= SPEEDUPS["moe"]
    if not c["flash"]: eff *= SPEEDUPS["eager"]
    if c["compile"]: eff *= SPEEDUPS["compile"]
    if fp8: eff *= SPEEDUPS["fp8"] * g["tflops"] / g["fp8"]
    if c["actOffload"] and c["ckpt"]: eff *= SPEEDUPS["actOffload"]
    if c["optOffload"] and meth["trainsAll"]: eff *= SPEEDUPS["optOffload"]
    if n > 1: eff *= SHARD_SCALING[shard]
    useful = 1 if c["packing"] else 1 - PAD_FRACTION
    sec_train = flops_per_token / (n * peak * 1e12 * eff)
    sec_gen = 0
    if obj["gen"]:
        # decoding is bandwidth-bound: every step reads the active weights once for the whole group
        active_bytes = (NF4_BYTES if c["method"] == "qlora" and not rollout["copy"] else 2) * matmul_params(m)
        decode_step = active_bytes / (g["bw"] * 1e12 * rollout["bwEff"]) + m["layers"] * rollout["layerMs"] / 1000
        sec_gen = obj["genMult"] * chunks * decode_step / (c["group"] * c["mb"]) / n
        if sleep:
            sec_gen += 2 * sleep / (PCIE_GBPS * 1e9) / (c["group"] * c["mb"] * c["seq"]) / n
    sec_per_token = sec_train + sec_gen
    tok_per_sec = useful / sec_per_token
    hours = c["tokens"] / tok_per_sec / 3600

    return {"sleepBytes": sleep, "weights": weights, "grads": grads, "optim": optim, "ref": frozen, "critic": critic,
            "rolloutCopy": rollout_copy, "casts": casts,
            "gradHead": grad_head, "stepTemp": step_temp, "acts": acts, "logits": logits, "kvCache": kv_cache,
            "overhead": overhead, "fwdPeak": fwd_peak, "bwdPeak": bwd_peak, "stepPeak": step_peak,
            "genPeak": gen_peak, "allocated": allocated, "peakPhase": peak_phase, "total": total, "vram": vram,
            "verdict": verdict, "trainable": trainable, "textParams": text, "totalParams": loaded_params(m),
            "perTokLayer": per_tok_layer, "flopsPerToken": flops_per_token, "tokPerSec": tok_per_sec,
            "hours": hours, "genShare": sec_gen / sec_per_token, "globalBatch": c["mb"] * n, "fp8Used": fp8, "noBf16": not g["bf16"]}


def timeline_points(c, r):
    # The page's step timeline as (key, {layer: bytes}). Keys match what the recorder logs.
    m = TRAIN_MODELS[c["model"]]
    L = m["layers"]
    casts_body = r["casts"] * (1 - m["vocab"] * m["hidden"] / matmul_params(m))
    tokens = c["mb"] * c["seq"] * TRAIN_OBJECTIVES[c["objective"]]["seqMult"]
    inputs = (0 if c["actOffload"] else tokens * L * 2 * m["hidden"]) if c["ckpt"] else r["acts"]
    one_block = r["acts"] - inputs if c["ckpt"] else 0
    base = {"weights": r["weights"], "optim": r["optim"], "ref": r["ref"], "critic": r["critic"], "vllm": r["rolloutCopy"]}
    pts = []
    def push(key, **o):
        d = dict(base, kv=0, casts=0, acts=0, logits=0, grads=0, temp=0); d.update(o); pts.append((key, d))
    if r["kvCache"]:
        for i in range(1, 9):
            push(f"g{i}", kv=r["kvCache"] * i / 8)
    push("start")
    for i in range(1, L + 1):
        push(f"f{i}", casts=casts_body * i / L, acts=inputs * i / L)
    push("loss", casts=r["casts"], acts=inputs, logits=r["logits"])
    push("head", casts=r["casts"], acts=inputs + one_block, logits=r["logits"], grads=r["gradHead"])
    for i in range(L, 0, -1):
        left = (i - 1) / L
        push(f"b{i}", casts=casts_body * left, acts=inputs * left + (one_block if i > 1 else 0),
             grads=r["gradHead"] + (r["grads"] - r["gradHead"]) * (L - i + 1) / L)
    push("bend", grads=r["grads"])
    push("step", grads=r["grads"], temp=r["stepTemp"])
    push("zero")
    return pts


def gpu_key(name, vram_gb):
    # Map torch's device name onto the catalog, so the page can use the measured utilization.
    n = name.upper()
    for k, key in (("T4", "T4"), ("P100", "P100"), ("L4", "L4"), ("A10G", "A10G"), ("4090", "RTX 4090"),
                   ("5090", "RTX 5090"), ("H200", "H200"), ("H100", "H100 80GB"), ("B200", "B200"), ("MI300", "MI300X")):
        if k in n:
            return key
    if "A100" in n:
        return "A100 80GB" if vram_gb > 50 else "A100 40GB"
    return "T4" if vram_gb < 20 else "A10G" if vram_gb < 30 else "A100 40GB" if vram_gb < 50 else "A100 80GB"


GPU_KEY = gpu_key(GPU_NAME, VRAM_GB) if HAS_GPU else "T4"
BASE = dict(gpu=GPU_KEY, rollout="hf", genChunks=1, rlSleep=0, n=1, shard="ddp", method="lora", rank=16, loraExperts=0, objective="sft", group=8,
            seq=1024, mb=4, precision="mixed", optim="adamw", flash=1, liger=0, ckpt=1, packing=1, compile=0,
            actOffload=0, optOffload=0, tokens=1e7)


def cfg(**kw):
    c = dict(BASE); c.update(kw); return c


demo = cfg(model="Qwen3.5-4B", method="qlora", seq=2048, mb=2, liger=1)
r = train_fit(demo)
print(f"Prediction: {demo['model']} QLoRA, 2x2048, checkpointing + fused CE, one {GPU_KEY}")
for k in ("weights", "optim", "acts", "logits", "grads"):
    print(f"  {k:<8} {r[k]/1e9:6.2f} GB")
print(f"  peak     {r['allocated']/1e9:6.2f} GB allocated, during the {r['peakPhase']} pass -> {r['verdict']}")
print(f"  speed    {r['tokPerSec']:,.0f} useful tok/s at an assumed {TRAIN_GPUS[GPU_KEY]['mfu']:.0%} utilization")
""")

md(r"""
## 4 · The measurement harness

For each configuration, `measure()` does five things:

1. **Loads** the model the way a real run would.
   * **Full:** fp32 master weights under autocast.
   * **LoRA / DoRA:** a 16-bit base plus fp32 adapters on every attention/MLP projection of the text decoder.
   * **QLoRA:** an NF4 double-quantized base plus fp32 adapters.

   Attention is `sdpa` or `eager`, as the configuration asks.
2. **Warms up** with two steps, so the optimizer state exists and the allocator has settled.
3. **Instruments one step.** Hooks on every decoder block log `memory_allocated()` after each block's forward
   (`f1…fL`) and after each block's backward (`bL…b1`, from a gradient hook on the block's input). It also
   logs at the loss, the LM head's backward, the end of backward and the optimizer step. These are the keys the
   page's timeline uses, so the measured trace lands in the right places.
4. **Times** three more steps for tokens per second.
5. **Records an OOM** if one happens, instead of crashing. A predicted OOM that really runs out of memory
   counts as a correct call.

**Fused cross-entropy** uses Liger's `LigerFusedLinearCrossEntropyLoss` when it works on this GPU (it needs
Triton on sm_75 or newer). Otherwise it uses a chunked equivalent written in plain PyTorch below: the LM head
and loss run over a few hundred tokens at a time and are recomputed in backward, so the full logits tensor
never exists. The data is random token IDs, because memory and speed don't depend on which tokens they are.
""")
code(r"""
MB = 1e6


class StepRecorder:
    # Logs memory_allocated() at named points of one training step.
    def __init__(self, blocks, head):
        self.events, self.on, self.phase, self.handles = [], False, "fwd", []
        for i, block in enumerate(blocks, start=1):
            self.handles.append(block.register_forward_hook(self._after_forward(i)))
            self.handles.append(block.register_forward_pre_hook(self._watch_input(i), with_kwargs=True))
        self.handles.append(head.register_forward_hook(self._watch_head))
        self.head_input = None

    def mark(self, key, value=None):
        if self.on:
            self.events.append((key, round((value if value is not None else torch.cuda.memory_allocated()) / MB)))

    def _after_forward(self, i):
        def hook(module, args, out):
            if self.phase == "fwd":              # ignore checkpointing's recompute during backward
                self.mark(f"f{i}")
        return hook

    def _watch_input(self, i):
        def hook(module, args, kwargs):
            hs = args[0] if args else kwargs.get("hidden_states")
            if self.on and self.phase == "fwd" and torch.is_tensor(hs) and hs.requires_grad:
                hs.register_hook(lambda grad: self.mark(f"b{i}"))
        return hook

    def _watch_head(self, module, args, out):
        x = args[0]
        if self.on and self.phase == "fwd" and torch.is_tensor(x) and x.requires_grad:
            x.register_hook(lambda grad: self.mark("head"))

    def remove(self):
        for h in self.handles:
            h.remove()


def _unwrap(model):
    model = getattr(model, "_orig_mod", model)                      # torch.compile
    return model.get_base_model() if hasattr(model, "get_base_model") else model   # PEFT


def _blocks(model):
    # The text decoder's ModuleList of transformer blocks, whatever the architecture calls it.
    base = _unwrap(model)
    n = base.config.get_text_config().num_hidden_layers
    found = [(name, mod) for name, mod in base.named_modules()
             if isinstance(mod, nn.ModuleList) and len(mod) == n and name.endswith("layers")
             and not any(t in name for t in ("vision", "visual", "audio", "mtp"))]
    if not found:
        raise RuntimeError("could not find the decoder blocks")
    return min(found, key=lambda x: len(x[0]))


def _lora_targets(model):
    # Every 2D projection inside the decoder blocks, like the page: no routers, no tiny gates.
    prefix, _ = _blocks(model)
    out = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and name.startswith(prefix + ".") and min(mod.in_features, mod.out_features) > 64:
            leaf = name.rsplit(".", 1)[-1]
            if leaf in ("gate", "router") or "router" in name or ".experts." in name:
                continue
            out.append(name)
    return out


def _from_pretrained(hf_id, **kw):
    # Multimodal checkpoints (Qwen3.5, Gemma 4, Ministral 3) load whole, towers included, as the page counts
    # them; a text-only class would silently drop the vision weights.
    from transformers import AutoConfig, AutoModelForCausalLM
    conf = AutoConfig.from_pretrained(hf_id)
    if getattr(conf, "vision_config", None) is not None or getattr(conf, "audio_config", None) is not None:
        try:
            from transformers import AutoModelForImageTextToText
            return AutoModelForImageTextToText.from_pretrained(hf_id, **kw)
        except (ValueError, KeyError):
            pass
    return AutoModelForCausalLM.from_pretrained(hf_id, **kw)


def _load(c):
    from transformers import BitsAndBytesConfig
    hf = TRAIN_MODELS[c["model"]]["hf_id"]
    kw = dict(attn_implementation="sdpa" if c["flash"] else "eager")
    ref = None
    if c["method"] == "full":
        model = _from_pretrained(hf, dtype=torch.float32, **kw).cuda()
        if TRAIN_OBJECTIVES[c["objective"]]["ref"]:
            ref = _from_pretrained(hf, dtype=AMP_DTYPE, **kw).cuda().eval()
            ref.requires_grad_(False)
    else:
        from peft import LoraConfig, get_peft_model
        if c["method"] == "qlora":
            q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=AMP_DTYPE)
            model = _from_pretrained(hf, quantization_config=q, dtype=AMP_DTYPE, device_map={"": 0}, **kw)
        else:
            model = _from_pretrained(hf, dtype=AMP_DTYPE, **kw).cuda()
        model.requires_grad_(False)
        lc = LoraConfig(r=c["rank"], lora_alpha=2 * c["rank"], lora_dropout=0.0, use_dora=c["method"] == "dora",
                        target_modules=_lora_targets(model), task_type="CAUSAL_LM")
        model = get_peft_model(model, lc)                       # adapters are fp32 by default
    model.config.use_cache = False
    if c["ckpt"]:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if c["method"] != "full":
            model.enable_input_require_grads()
    model.train()
    return model, ref


def _optimizer(model, c):
    params = [p for p in model.parameters() if p.requires_grad]
    if c["optim"] == "adamw8bit":
        import bitsandbytes as bnb
        return bnb.optim.AdamW8bit(params, lr=1e-5)
    return torch.optim.AdamW(params, lr=1e-5)


# ---- fused / chunked linear cross-entropy: never materializes [tokens, vocab] logits ----
def _chunk_ce(h, w, y):
    return F.cross_entropy(F.linear(h, w).float(), y, reduction="sum")


def chunked_linear_ce(h, w, y, per_token=False):
    rows = max(32, int(256e6 / (w.shape[0] * LOGIT_BYTES)))     # ~256 MB of logits per chunk
    h, y = h.reshape(-1, h.shape[-1]), y.reshape(-1)
    parts = [torch.utils.checkpoint.checkpoint(_chunk_ce, h[i:i + rows], w, y[i:i + rows], use_reentrant=False)
             for i in range(0, h.shape[0], rows)]
    return torch.stack(parts).sum() / y.numel()


def _liger_works():
    if not HAS_GPU or SM < 75:
        return False
    try:
        from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
        h = torch.randn(64, 128, device="cuda", dtype=AMP_DTYPE, requires_grad=True)
        w = torch.randn(1000, 128, device="cuda", dtype=AMP_DTYPE, requires_grad=True)
        LigerFusedLinearCrossEntropyLoss()(w, h, torch.randint(0, 1000, (64,), device="cuda")).backward()
        return True
    except Exception as e:
        print("Liger unavailable here:", type(e).__name__, str(e)[:120])
        return False


USE_LIGER = _liger_works()


def fused_ce(h, w, y):
    if USE_LIGER:
        from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
        return LigerFusedLinearCrossEntropyLoss()(w.to(AMP_DTYPE), h.reshape(-1, h.shape[-1]).to(AMP_DTYPE), y.reshape(-1))
    return chunked_linear_ce(h, w, y)


def _forward_loss(model, ids, c):
    # Per-sequence summed log-likelihood terms are only needed for DPO; SFT returns the mean CE.
    if c["liger"]:
        out = model(input_ids=ids, output_hidden_states=True, logits_to_keep=1)
        h = out.hidden_states[-1]
        w = _unwrap(model).get_output_embeddings().weight
        return None, h, w
    return model(input_ids=ids).logits, None, None


def _seq_logps(logits, labels):
    logp = torch.log_softmax(logits.float(), dim=-1)
    return logp.gather(-1, labels.unsqueeze(-1)).squeeze(-1).sum(-1)


def _seq_logps_fused(h, w, ids):
    # -CE per sequence, chunked, for DPO with fused CE on
    return torch.stack([-chunked_linear_ce(h[i], w, ids[i]) * ids.shape[1] for i in range(ids.shape[0])])


def _step(model, ref, opt, scaler, ids, c, rec):
    rec.phase = "fwd"
    rec.mark("start")
    torch.cuda.reset_peak_memory_stats()
    with torch.autocast("cuda", dtype=AMP_DTYPE):
        if c["objective"] == "dpo":
            on, rec.on = rec.on, False
            with torch.no_grad():
                if ref is not None:
                    ref_lp = _seq_logps(ref(input_ids=ids).logits, ids)
                else:
                    with model.disable_adapter():
                        ref_lp = _seq_logps(model(input_ids=ids).logits, ids)
            rec.on = on
            logits, h, w = _forward_loss(model, ids, c)
            lp = _seq_logps_fused(h, w, ids) if c["liger"] else _seq_logps(logits, ids)
            half = ids.shape[0] // 2
            margin = (lp[:half] - ref_lp[:half]) - (lp[half:] - ref_lp[half:])
            loss = -F.logsigmoid(0.1 * margin).mean()
        else:
            logits, h, w = _forward_loss(model, ids, c)
            loss = fused_ce(h, w, ids) if c["liger"] else F.cross_entropy(logits.float().view(-1, logits.shape[-1]), ids.view(-1))
    rec.mark("loss")
    rec.phase = "bwd"
    (scaler.scale(loss) if scaler else loss).backward()
    del logits, h, w, loss
    rec.mark("bend")
    fb_peak = torch.cuda.max_memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    if scaler:
        scaler.step(opt); scaler.update()
    else:
        opt.step()
    step_peak = torch.cuda.max_memory_allocated()
    rec.mark("step", step_peak)
    opt.zero_grad(set_to_none=True)
    rec.mark("zero")
    return fb_peak, step_peak


def _measure(c, timed_steps):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base_alloc = torch.cuda.memory_allocated()
    model, ref = _load(c)
    weights = torch.cuda.memory_allocated() - base_alloc
    opt = _optimizer(model, c)
    if c["compile"]:
        model = torch.compile(model)
    scaler = torch.amp.GradScaler("cuda") if AMP_DTYPE == torch.float16 else None
    vocab = _unwrap(model).get_output_embeddings().weight.shape[0]
    rows = c["mb"] * TRAIN_OBJECTIVES[c["objective"]]["seqMult"]
    ids = torch.randint(0, vocab - 1, (rows, c["seq"]), device="cuda")
    _, blocks = _blocks(model)
    rec = StepRecorder(blocks, _unwrap(model).get_output_embeddings())
    try:
        for _ in range(2):
            _step(model, ref, opt, scaler, ids, c, rec)
        rec.on = not c["compile"]                       # hooks would break compiled graphs' timing
        fb_peak, step_peak = _step(model, ref, opt, scaler, ids, c, rec)
        rec.on = False
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(timed_steps):
            _step(model, ref, opt, scaler, ids, c, rec)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / timed_steps
    finally:
        rec.remove()
        del model, ref, opt
    useful = 1 if c["packing"] else 1 - PAD_FRACTION      # padded batches: only 65% of tokens are real
    return {"peak": round(max(fb_peak, step_peak) / MB), "fb_peak": round(fb_peak / MB),
            "step_peak": round(step_peak / MB), "weights": round(weights / MB),
            "tok_s": round(rows * c["seq"] * useful / dt, 1)}, rec.events


CFG_KEYS = ("model", "method", "objective", "seq", "mb", "ckpt", "optim", "rank", "flash", "liger",
            "packing", "compile", "precision", "group", "rollout", "genChunks", "rlSleep")


# ---- online RL (GRPO): sample rollouts with generate(), then train on them ----
def _move_optimizer_state(opt, device):
    for state in opt.state.values():
        for k, v in state.items():
            if torch.is_tensor(v) and v.dim() > 0:
                state[k] = v.to(device, non_blocking=True)

GEN_PROMPT = 64                                   # prompt tokens; the rest of seq is sampled


def _chunk_tok_lp(h, w, y):
    return -F.cross_entropy(F.linear(h, w).float(), y, reduction="none")


def chunked_token_logps(h, w, y):
    shape, h, y = y.shape, h.reshape(-1, h.shape[-1]), y.reshape(-1)
    rows = max(32, int(256e6 / (w.shape[0] * LOGIT_BYTES)))
    return torch.cat([torch.utils.checkpoint.checkpoint(_chunk_tok_lp, h[i:i + rows], w, y[i:i + rows], use_reentrant=False)
                      for i in range(0, h.shape[0], rows)]).view(shape)


def completion_logps(model, seqs, P, fused):
    # Per-token log-probs of the sampled completion (positions P..end), fused or not.
    if fused:
        h = model(input_ids=seqs, output_hidden_states=True, logits_to_keep=1).hidden_states[-1][:, P - 1:-1]
        return chunked_token_logps(h, _unwrap(model).get_output_embeddings().weight, seqs[:, P:])
    logits = model(input_ids=seqs).logits[:, P - 1:-1]
    return torch.log_softmax(logits.float(), -1).gather(-1, seqs[:, P:].unsqueeze(-1)).squeeze(-1)


def _rl_step(model, ref, opt, scaler, c, rec, vocab):
    P = min(GEN_PROMPT, c["seq"] // 4)
    new = c["seq"] - P
    prompts = torch.randint(0, vocab - 1, (c["mb"], P), device="cuda")
    # 1. rollouts: group completions per prompt, sampled to full length
    model.eval(); model.config.use_cache = True     # eval: checkpointing would switch the KV cache off
    torch.cuda.synchronize(); t0 = time.perf_counter()
    if c.get("rlSleep"):
        _move_optimizer_state(opt, "cpu")            # optimizer state sleeps in host RAM while sampling
    torch.cuda.reset_peak_memory_stats()
    chunks = c.get("genChunks") or 1
    with torch.no_grad(), torch.autocast("cuda", dtype=AMP_DTYPE):
        # genChunks: sample the group in passes, so only 1/chunks of its KV cache exists at once
        parts = [model.generate(input_ids=prompts, attention_mask=torch.ones_like(prompts), do_sample=True, top_k=0,
                                num_return_sequences=c["group"] // chunks, max_new_tokens=new, min_new_tokens=new,
                                pad_token_id=0) for _ in range(chunks)]
    seqs = torch.cat([p.view(c["mb"], c["group"] // chunks, -1) for p in parts], 1).view(c["mb"] * c["group"], -1)
    torch.cuda.synchronize()
    gen_peak = torch.cuda.max_memory_allocated()
    if c.get("rlSleep"):
        _move_optimizer_state(opt, "cuda")
    torch.cuda.synchronize()
    gen_s = time.perf_counter() - t0
    rec.mark("g8", gen_peak)
    model.train(); model.config.use_cache = False
    # 2. rewards -> group-normalized advantages (random: memory and time don't depend on the values)
    r = torch.rand(c["mb"], c["group"], device="cuda")
    adv = ((r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + 1e-4)).reshape(-1)
    # 3. policy update over group x mb completions, mb at a time, one optimizer step
    use_ref = TRAIN_OBJECTIVES[c["objective"]]["ref"]
    torch.cuda.reset_peak_memory_stats(); t0 = time.perf_counter()
    on = rec.on
    for j in range(c["group"]):
        s, a = seqs[j * c["mb"]:(j + 1) * c["mb"]], adv[j * c["mb"]:(j + 1) * c["mb"]]
        rec.on = False                           # the reference pass is not part of the traced step
        rec.phase = "fwd"
        if use_ref:
            with torch.no_grad(), torch.autocast("cuda", dtype=AMP_DTYPE):
                if ref is not None:
                    ref_lp = completion_logps(ref, s, P, c["liger"])
                else:
                    with model.disable_adapter():
                        ref_lp = completion_logps(model, s, P, c["liger"])
        rec.on = on and j == 0                   # trace the first micro-batch only
        rec.mark("start")
        with torch.autocast("cuda", dtype=AMP_DTYPE):
            lp = completion_logps(model, s, P, c["liger"])
            loss = -(torch.exp(lp - lp.detach()) * a[:, None]).mean()       # on-policy GRPO surrogate
            if use_ref:
                d = ref_lp - lp
                loss = loss + 0.04 * (torch.exp(d) - d - 1).mean()           # k3 KL to the reference
        rec.mark("loss")
        rec.phase = "bwd"
        ((scaler.scale(loss) if scaler else loss) / c["group"]).backward()
        del lp, loss
        rec.mark("bend")
    rec.on = on
    fb_peak = torch.cuda.max_memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    if scaler:
        scaler.step(opt); scaler.update()
    else:
        opt.step()
    step_peak = torch.cuda.max_memory_allocated()
    rec.mark("step", step_peak)
    opt.zero_grad(set_to_none=True)
    rec.mark("zero")
    torch.cuda.synchronize()
    return gen_peak, max(fb_peak, step_peak), gen_s, time.perf_counter() - t0


def _measure_rl(c):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base_alloc = torch.cuda.memory_allocated()
    model, ref = _load(c)
    weights = torch.cuda.memory_allocated() - base_alloc
    opt = _optimizer(model, c)
    scaler = torch.amp.GradScaler("cuda") if AMP_DTYPE == torch.float16 else None
    vocab = _unwrap(model).get_output_embeddings().weight.shape[0]
    _, blocks = _blocks(model)
    rec = StepRecorder(blocks, _unwrap(model).get_output_embeddings())
    try:
        _rl_step(model, ref, opt, scaler, c, rec, vocab)               # warm-up: optimizer state exists
        rec.on = True
        gen_peak, train_peak, gen_s, train_s = _rl_step(model, ref, opt, scaler, c, rec, vocab)
        rec.on = False
    finally:
        rec.remove()
        del model, ref, opt
    tokens = c["group"] * c["mb"] * c["seq"]
    return {"peak": round(max(gen_peak, train_peak) / MB), "gen_peak": round(gen_peak / MB),
            "train_peak": round(train_peak / MB), "weights": round(weights / MB), "gen_s": round(gen_s, 2),
            "train_s": round(train_s, 2), "tok_s": round(tokens / (gen_s + train_s), 1)}, rec.events


def measure(c, timed_steps=3):
    # Run one configuration. Never raises on OOM; other failures come back as "error".
    out = {"cfg": {k: c[k] for k in CFG_KEYS}}
    try:
        meas, events = _measure_rl(c) if TRAIN_OBJECTIVES[c["objective"]]["gen"] else _measure(c, timed_steps)
        out.update(oom=False, meas=meas, timeline=events)
    except torch.cuda.OutOfMemoryError:
        out.update(oom=True)
    except Exception as e:                       # bitsandbytes / cuBLAS sometimes report OOM this way
        if "out of memory" in str(e).lower():
            out.update(oom=True)
        else:
            out.update(error=f"{type(e).__name__}: {str(e)[:200]}")
    gc.collect()
    torch.cuda.empty_cache()
    return out


# ---- progress survives a crash or a restart: Run all continues where it stopped ----
PROGRESS = Path("will_it_train_progress.json")


def load_progress():
    try:
        d = json.loads(PROGRESS.read_text())
        return d if d.get("gpu") == GPU_NAME else {}
    except (OSError, ValueError):
        return {}


def save_progress(**kw):
    d = load_progress()
    d.update(kw, gpu=GPU_NAME)
    PROGRESS.write_text(json.dumps(d))


def cuda_poisoned(err):
    # After these, every later CUDA call fails too: only a restart helps
    return any(t in err for t in ("illegal memory access", "device-side assert", "CUDA error: unspecified launch",
                                  "CUBLAS_STATUS_EXECUTION_FAILED"))


if HAS_GPU:
    free, total = torch.cuda.mem_get_info(0)
    CONTEXT_MB = round((total - free - torch.cuda.memory_reserved()) / MB)
    print(f"CUDA context + library workspaces outside PyTorch's allocator: {CONTEXT_MB} MB "
          f"(the page assumes {CUDA_CONTEXT_GB * 1000:.0f})")
    print(f"fused cross-entropy: {'Liger' if USE_LIGER else 'chunked PyTorch'}")
""")

md(r"""
## 5 · The perf ladder

This is the measured version of the page's **"Perf gains: from naive to tuned"** chart. It takes one
configuration, starts from a plain PyTorch loop and adds one optimization per rung:

| rung | what changes | what it should buy |
|---|---|---|
| naive | eager attention, full logits, fp32 AdamW, padded batches | the baseline |
| + flash attn | `attn_implementation="sdpa"`: FlashAttention / memory-efficient kernels | no `seq²` score matrices; faster |
| + fused CE | the LM head and loss in chunks (Liger or chunked) | the `[tokens × vocab]` logits disappear |
| + checkpoint | gradient checkpointing | keeps block inputs only, recomputes the rest |
| + 8-bit Adam | bitsandbytes `AdamW8bit` | 8 → 2 bytes of optimizer state per trained parameter |
| + packing | no padding tokens | the same step time, but every token is real |
| + compile | `torch.compile` | fused kernels; the first steps are slow while it compiles |

The ladder uses the page's default model when it's on the menu for this GPU. **Rungs that run out of memory are
the point**: on a T4 the naive loop for a 4B model needs about twice the card, and the chart shows which rung
finally makes it fit. The packing rung changes nothing on the GPU. It uses the measured step time and the
page's assumed 35% padding share, and it is labelled that way.
""")
code(r"""
def pick_ladder():
    # The largest default-style config the card can plausibly fit once tuned.
    if VRAM_GB > 70:
        return cfg(model="Qwen3.5-9B", method="lora", seq=4096, mb=2)
    if VRAM_GB > 30:
        return cfg(model="Qwen3.5-4B", method="lora", seq=2048, mb=4)
    return cfg(model="Qwen3.5-4B", method="qlora", seq=2048, mb=2)


LADDER_CANDIDATES = [pick_ladder(), cfg(model="Qwen3.5-2B", method="qlora", seq=2048, mb=2),
                     cfg(model="Qwen2.5-1.5B", method="lora", seq=1024, mb=4)]
RUNGS = [("naive", {}), ("flash attn", {"flash": 1}), ("fused CE", {"liger": 1}), ("checkpoint", {"ckpt": 1}),
         ("8-bit Adam", {"optim": "adamw8bit"}), ("packing", {"packing": 1}), ("compile", {"compile": 1})]
NAIVE = dict(flash=0, liger=0, ckpt=0, optim="adamw", packing=0, compile=0, precision="mixed")


def ladder_configs(base):
    out, c = [], dict(base, **NAIVE)
    for name, patch in RUNGS:
        c = dict(c, **patch)
        out.append((name, c))
    return out


for name, c in ladder_configs(LADDER_CANDIDATES[0]):
    p = train_fit(c)
    print(f"  {name:<12}{p['total']/1e9:>7.1f} GB  {p['verdict']:<6}{p['tokPerSec']:>9,.0f} tok/s (predicted)")
""")
code(r"""
LADDER = load_progress().get("ladder") if HAS_GPU else None
if LADDER:
    print(f"ladder: resumed from {PROGRESS} ({LADDER['model']} {LADDER['method']})")
elif HAS_GPU and RUN_LADDER:
    for base in LADDER_CANDIDATES:
        steps, runs, broke = [], [], None
        print(f"\nladder on {base['model']} {base['method']}, {base['mb']}x{base['seq']}")
        for name, c in ladder_configs(base):
            if name == "compile" and QUICK:
                continue                                         # compiling takes minutes: full mode only
            if name == "packing" and runs and not runs[-1].get("oom") and "error" not in runs[-1]:
                prev = runs[-1]                                    # same GPU work, no padding
                res = json.loads(json.dumps(prev)); res["cfg"]["packing"] = 1
                res["meas"]["tok_s"] = round(prev["meas"]["tok_s"] / (1 - PAD_FRACTION), 1)
            else:
                t0 = time.time(); res = measure(c)
            if "error" in res:
                if name == "naive":
                    broke = res["error"]; break                  # model not loadable here: next candidate
                steps.append(None); print(f"  {name:<12} error: {res['error'][:90]}"); continue
            runs.append(res)
            steps.append({"peak_mb": None if res["oom"] else res["meas"]["peak"],
                          "tok_s": None if res["oom"] else res["meas"]["tok_s"], "oom": res["oom"]})
            p = train_fit(c)
            got = "OOM" if res["oom"] else f"{res['meas']['peak']/1000:5.2f} GB, {res['meas']['tok_s']:>8,.0f} tok/s"
            print(f"  {name:<12} predicted {p['allocated']/1e9:5.2f} GB -> measured {got}")
        if broke:
            print(f"  {base['model']} does not load here ({broke[:100]}); trying the next model")
            continue
        LADDER = {"model": base["model"], "method": base["method"], "rank": base["rank"],
                  "cfg": runs[-1]["cfg"] if runs else None, "steps": steps, "runs": runs}
        save_progress(ladder=LADDER)
        break
else:
    print("No GPU (or --no-ladder): the ladder is predicted only (above).")
""")

md(r"""
## 6 · The suite

Each group asks one question. The suite grows with the card: a T4 gets about 25 runs, and a 40 GB or larger
card adds the 7B to 9B models. Some runs are **predicted to run out of memory on a T4 on purpose**. A memory model
is only useful if it also knows where the edge is.
""")
code(r"""
SUITE = []
def add(why, quick=False, **kw):
    SUITE.append(dict(cfg(**kw), why=why, quick=quick))

S = "Qwen2.5-0.5B"
# A. Full vs LoRA vs QLoRA, with and without checkpointing
for method in ("full", "lora", "qlora"):
    for ckpt in (0, 1):
        add("methods", model=S, method=method, seq=512, mb=4, ckpt=ckpt, quick=ckpt == 1)
add("methods", model=S, method="dora", seq=512, mb=4, ckpt=1)
# B. Activations and logits grow linearly with tokens in flight; fused CE removes the logits
for seq in (256, 1024, 2048):
    add("seq sweep", model=S, seq=seq, mb=4, ckpt=0)
add("fused CE", model=S, seq=2048, mb=4, ckpt=0, liger=1, quick=True)
add("eager attention", model=S, seq=2048, mb=4, ckpt=0, flash=0)
# C. 8-bit Adam: 16 -> 10 bytes per trained parameter
add("optimizer", model=S, method="full", seq=512, mb=4, optim="adamw8bit")
# D. DPO: the reference is free with adapters, a second model without
add("dpo", model=S, objective="dpo", seq=512, mb=2, ckpt=0)
add("dpo", model=S, method="full", objective="dpo", seq=512, mb=2)
# E. LoRA rank barely matters for memory
add("rank", model=S, seq=512, mb=4, rank=256)
# F. The model zoo: current small models, tuned settings
add("zoo", model="Qwen3.5-0.8B", seq=2048, mb=2, liger=1, quick=True)
add("zoo", model="Qwen3.5-2B", method="qlora", seq=2048, mb=2, liger=1)
add("zoo", model="Llama-3.2-1B", seq=2048, mb=2, liger=1)
add("zoo", model="Gemma-4-E2B", method="qlora", seq=2048, mb=2, liger=1)
add("zoo", model="Qwen3.5-4B", method="qlora", seq=2048, mb=2, liger=1)
add("zoo", model="Ministral-3-3B", method="qlora", seq=2048, mb=2, liger=1)
# G. The edge: things that barely fit, or don't
add("edge", model="Qwen2.5-1.5B", method="full", seq=512, mb=2)
add("edge", model="Qwen2.5-1.5B", method="full", seq=512, mb=2, optim="adamw8bit")
add("edge", model="Qwen2.5-3B", seq=1024, mb=4, ckpt=0)
# H. Online RL (GRPO): real rollouts, then the policy update. Rollouts per prompt is the big lever
for group in (4, 8, 16):
    add("rl", model=S, objective="grpo", seq=512, mb=2, group=group, quick=group == 8)
add("rl", model=S, method="full", objective="grpo", seq=512, mb=1, group=4)
add("rl", model=S, objective="dapo", seq=512, mb=2, group=8)
# I. Rollout memory techniques: sample the group in chunks; let the optimizer state sleep on the CPU
add("rl technique", model=S, objective="grpo", seq=512, mb=2, group=16, genChunks=4)
add("rl technique", model=S, method="full", objective="grpo", seq=512, mb=1, group=4, rlSleep=1)
add("rl", model="Qwen3.5-0.8B", objective="grpo", seq=1024, mb=2, group=8, liger=1)
add("rl", model="Qwen2.5-1.5B", method="qlora", objective="grpo", seq=1024, mb=2, group=8, liger=1)
if VRAM_GB > 30:
    add("rl", model="Qwen3.5-4B", objective="grpo", seq=2048, mb=2, group=8, liger=1)
    add("bigger", model="Qwen3.5-9B", method="qlora", seq=4096, mb=2, liger=1)
    add("bigger", model="Llama-3.1-8B", seq=2048, mb=2, liger=1)
    add("bigger", model="Qwen2.5-3B", method="full", seq=1024, mb=2, liger=1)
if VRAM_GB > 70:
    add("bigger", model="gpt-oss-20b", method="lora", seq=2048, mb=2, liger=1)
    add("bigger", model="Gemma-4-12B", method="lora", seq=4096, mb=2, liger=1)


if QUICK:
    SUITE = [c for c in SUITE if c["quick"]]
if not RUN_RL:
    SUITE = [c for c in SUITE if not TRAIN_OBJECTIVES[c["objective"]]["gen"]]
if not RUN_SUITE:
    SUITE = [c for c in SUITE if TRAIN_OBJECTIVES[c["objective"]]["gen"]]


def tag(c):
    extra = [x for x, on in (("ck", c["ckpt"]), ("fCE", c["liger"]), ("eager", not c["flash"]),
                              ("8bit", c["optim"] == "adamw8bit"), ("pad", not c["packing"]),
                              ("compile", c.get("compile"))) if on]
    obj = c["objective"]
    return (f"{c['model']} {c['method']}{'' if obj == 'sft' else '·' + obj}{' g' + str(c['group']) if TRAIN_OBJECTIVES[obj]['gen'] else ''} {c['mb']}×{c['seq']}"
            + (" " + " ".join(extra) if extra else "") + (f" r{c['rank']}" if c["rank"] != 16 else ""))


print(f"{len(SUITE)} runs. Predicted for one {GPU_KEY}:\n")
for c in SUITE:
    p = train_fit(c)
    print(f"  {c['why']:<16}{tag(c):<52}{p['total']/1e9:>7.1f} GB  {p['verdict']}")
""")

md("## 7 · Run it\n\nQuick mode takes about 10 minutes on a T4, mostly downloading weights. Every run is saved as it finishes, so re-running picks up where it stopped.")
code(r"""
try:
    RESULTS
except NameError:
    _p = load_progress()
    RESULTS, SKIPPED = _p.get("results", []), _p.get("skipped", [])
    if RESULTS or SKIPPED:
        print(f"resumed {len(RESULTS)} finished runs from {PROGRESS}")
done = {json.dumps(r["cfg"], sort_keys=True) for r in RESULTS} | {json.dumps(s["cfg"], sort_keys=True) for s in SKIPPED}
broken_models = {s["cfg"]["model"] for s in SKIPPED}

if HAS_GPU:
    for i, c in enumerate(SUITE, 1):
        key = {k: c[k] for k in CFG_KEYS}
        if json.dumps(key, sort_keys=True) in done:
            continue
        if c["model"] in broken_models:
            SKIPPED.append({"cfg": key, "error": "model did not load earlier"}); continue
        p = train_fit(c)
        t0 = time.time()
        res = measure(c)
        if "error" in res and cuda_poisoned(res["error"]):
            print(f"\nThe GPU hit an unrecoverable CUDA error on {tag(c)}. Everything so far is saved.\n"
                  "Restart the runtime (Runtime -> Restart session), then Run all: it continues from here.")
            SKIPPED.append(res); save_progress(results=RESULTS, skipped=SKIPPED)
            break
        if "error" in res:
            SKIPPED.append(res); broken_models.add(c["model"])
            got = "skipped: " + res["error"][:70]
        else:
            RESULTS.append(res)
            got = "OOM" if res["oom"] else f"{res['meas']['peak']/1000:5.2f} GB, {res['meas']['tok_s']:>8,.0f} tok/s"
        save_progress(results=RESULTS, skipped=SKIPPED)
        print(f"[{i:2}/{len(SUITE)}] {tag(c):<50} pred {p['allocated']/1e9:5.2f} GB -> {got}  ({time.time()-t0:.0f}s)")
else:
    print("No GPU: skipping measurement. The charts below show predictions only.")

ALL_RUNS = (LADDER["runs"] if LADDER else []) + RESULTS
if LADDER:                                   # the page opens on the tuned ladder config: its overlays line up
    ALL_RUNS = [LADDER["runs"][-1]] + [r for r in ALL_RUNS if r is not LADDER["runs"][-1]]
PAYLOAD = {
    "v": 2, "gpu": GPU_NAME, "gpu_key": GPU_KEY, "platform": PLATFORM, "n_gpus": N_GPUS,
    "vram_gb": round(VRAM_GB, 1), "torch": torch.__version__, "amp": str(AMP_DTYPE).replace("torch.", ""),
    "fused_ce": "liger" if USE_LIGER else "chunked", "when": datetime.date.today().isoformat(),
    "context_mb": CONTEXT_MB if HAS_GPU else None,
    "runs": ALL_RUNS,
    "ladder": {k: v for k, v in LADDER.items() if k != "runs"} if LADDER else None,
    "skipped": [{"model": s["cfg"]["model"], "method": s["cfg"]["method"], "error": s["error"]} for s in SKIPPED],
}
with open("will_it_train_results.json", "w") as f:
    json.dump(PAYLOAD, f)
print(f"\nsaved will_it_train_results.json: {len(ALL_RUNS)} runs, {len(SKIPPED)} skipped")
""")

md(r"""
## 8 · What the measurements say

Six figures, each checking the prediction in a different way. The first is the headline.
""")
code(r"""
import matplotlib
if not IN_NOTEBOOK:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

C = {"weights": "#3f56b8", "optim": "#83408c", "ref": "#b07cc0", "casts": "#8aa0e0", "acts": "#0a8f86",
     "logits": "#c98a2c", "grads": "#d0546b", "temp": "#e9b3bd", "kv": "#5d8a3a", "overhead": "#9aa8ac",
     "critic": "#a0522d", "vllm": "#2f86a6"}
LABEL = {"weights": "weights", "optim": "optimizer", "ref": "reference model", "casts": "fp16 weight copies",
         "acts": "activations", "logits": "logits", "grads": "gradients", "temp": "optimizer temporaries",
         "kv": "rollout KV cache", "overhead": "CUDA context", "critic": "PPO critic", "vllm": "vLLM weight copy"}
METHOD_C = {"full": "#d0546b", "lora": "#0a8f86", "dora": "#5d8a3a", "qlora": "#3f56b8", "galore": "#c98a2c"}
MEAS = "#12181b"
if not IN_NOTEBOOK:                      # script mode: every figure becomes a PNG next to the results
    _shown = [0]
    def _save_figure(*args, **kwargs):
        _shown[0] += 1
        path = f"will_it_train_fig{_shown[0]}.png"
        plt.gcf().savefig(path, dpi=120, bbox_inches="tight")
        plt.close("all")
        print("saved", path)
    plt.show = _save_figure
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": "monospace", "font.size": 9, "axes.titleweight": "bold",
                     "axes.titlesize": 11, "axes.titlelocation": "left"})


def full_cfg(run):
    c = cfg(**run["cfg"]); return c


def peak_parts(p):
    fixed = [("weights", p["weights"]), ("optim", p["optim"]), ("ref", p["ref"]), ("critic", p["critic"]),
             ("vllm", p["rolloutCopy"])]
    if p["peakPhase"] == "forward":
        return fixed + [("casts", p["casts"]), ("acts", p["acts"]), ("logits", p["logits"]), ("grads", p["gradHead"])]
    if p["peakPhase"] == "generation":
        return fixed + [("kv", p["kvCache"])]
    return fixed + [("grads", p["grads"]), ("temp", p["stepTemp"] if p["peakPhase"] == "optimizer" else 0)]


USABLE = (VRAM_GB if HAS_GPU else TRAIN_GPUS[GPU_KEY]["vram"]) - (CONTEXT_MB / 1000 if HAS_GPU else CUDA_CONTEXT_GB)

"""
)
figure(r"""
# ---- Figure 1: the perf ladder ------------------------------------------------------------------------
base = cfg(**LADDER["cfg"]) if LADDER and LADDER["cfg"] else LADDER_CANDIDATES[0]
rungs = ladder_configs(dict(base, **{k: base[k] for k in ("model", "method", "seq", "mb")}))
preds = [train_fit(c) for _, c in rungs]
fig, ax = plt.subplots(figsize=(12, 5.2))
ax2 = ax.twinx(); ax2.spines["top"].set_visible(False)
for i, p in enumerate(preds):
    acc = 0
    for k, v in peak_parts(p) + [("overhead", p["overhead"])]:
        if v > 0:
            ax.bar(i, v / 1e9, bottom=acc, width=0.56, color=C[k], edgecolor="white", linewidth=0.4)
            acc += v / 1e9
    ax.text(i, acc + 0.4, f"{acc:.1f}", ha="center", fontsize=8.5, fontweight="bold")
ax.axhline(TRAIN_GPUS[GPU_KEY]["vram"], color="#a33131", ls="--", lw=1.2)
ax.text(len(preds) - 0.5, TRAIN_GPUS[GPU_KEY]["vram"], f"{TRAIN_GPUS[GPU_KEY]['vram']} GB card ", color="#a33131",
        ha="right", va="bottom")
ax2.plot(range(len(preds)), [p["tokPerSec"] for p in preds], color="#0a6f78", marker="o", lw=1.6, label="predicted tok/s")
if LADDER:
    for i, s in enumerate(LADDER["steps"]):
        if s is None:
            continue
        if s["oom"]:
            ax.text(i, TRAIN_GPUS[GPU_KEY]["vram"] * 1.03, "✕ OOM", ha="center", color="#a33131", fontweight="bold")
        else:
            ax.plot([i - 0.33, i + 0.33], [(s["peak_mb"] / 1000 + CONTEXT_MB / 1000)] * 2, color=MEAS, lw=2.6)
            ax2.plot(i, s["tok_s"], marker="D", color=MEAS, ms=7, mec="white")
ax.set_xticks(range(len(preds)), [("" if i == 0 else "+ ") + n for i, (n, _) in enumerate(RUNGS)])
ax.set_ylabel("GB at the peak (one GPU)"); ax2.set_ylabel("useful tokens / s", color="#0a6f78")
ax2.set_ylim(0, max([p["tokPerSec"] for p in preds] + [s["tok_s"] for s in (LADDER["steps"] if LADDER else []) if s and s["tok_s"]]) * 1.2)
ax.set_title(f"Perf ladder · {base['model']} {base['method']} {base['mb']}×{base['seq']} on {GPU_NAME}: "
             "bars predicted, black measured")
handles = [mpatches.Patch(color=C[k], label=LABEL[k]) for k in ("weights", "optim", "casts", "acts", "logits", "grads", "overhead")]
handles += [Line2D([], [], color=MEAS, lw=2.6, label="measured peak"),
            Line2D([], [], color="#0a6f78", marker="o", label="predicted tok/s"),
            Line2D([], [], color=MEAS, marker="D", ls="", label="measured tok/s")]
ax.legend(handles=handles, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.1), frameon=False)
plt.tight_layout(); plt.show()
if LADDER and LADDER["steps"][0] and LADDER["steps"][-1] and not LADDER["steps"][-1]["oom"]:
    a, z = LADDER["steps"][0], LADDER["steps"][-1]
    if not a["oom"]:
        print(f"measured: {a['peak_mb']/1000:.1f} -> {z['peak_mb']/1000:.1f} GB, x{z['tok_s']/a['tok_s']:.2f} useful throughput")
    else:
        first = next(i for i, s in enumerate(LADDER["steps"]) if s and not s["oom"])
        print(f"measured: the naive loop runs out of memory; it first fits after '{RUNGS[first][0]}'")
""")
figure(r"""
# ---- Figure 2: every run, predicted composition at the peak, measured peak on top --------------------
rows = ALL_RUNS if ALL_RUNS else [{"cfg": {k: c[k] for k in CFG_KEYS}, "oom": None} for c in SUITE]
fig, ax = plt.subplots(figsize=(12, 0.36 * len(rows) + 1.8))
for i, run in enumerate(rows):
    p = train_fit(full_cfg(run)); left = 0
    for k, v in peak_parts(p):
        if v > 0:
            ax.barh(i, v / 1e9, left=left, color=C[k], height=0.62, edgecolor="white", linewidth=0.4)
            left += v / 1e9
    if run.get("oom"):
        ax.plot(USABLE, i, marker="X", color="#a33131", ms=10, mec="white")
    elif run.get("oom") is False:
        ax.plot(run["meas"]["peak"] / 1000, i, marker="D", color=MEAS, ms=6.5, mec="white")
ax.axvline(USABLE, color="#a33131", ls="--", lw=1.3)
ax.text(USABLE, -0.9, " usable on the card", color="#a33131", va="bottom")
ax.set_yticks(range(len(rows)), [tag(full_cfg(r)) for r in rows], fontsize=7.5); ax.invert_yaxis()
ax.set_xlabel("GB allocated at the peak (one GPU)")
ax.set_title(f"Predicted peak composition vs measured peak ◆ · OOM ✕ · {GPU_NAME}")
handles = [mpatches.Patch(color=C[k], label=LABEL[k]) for k in ("weights", "optim", "ref", "casts", "acts", "logits", "grads", "temp")]
handles += [Line2D([], [], marker="D", color=MEAS, ls="", label="measured peak"),
            Line2D([], [], marker="X", color="#a33131", ls="", label="measured OOM")]
ax.legend(handles=handles, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.04 - 1.2 / len(rows)), frameon=False)
plt.tight_layout(); plt.show()
""")
figure(r"""
# ---- Figure 3: parity. Is the model calibrated? -----------------------------------------------------
ok = [r for r in ALL_RUNS if r.get("oom") is False]
if ok:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.4), gridspec_kw={"width_ratios": [1.1, 1]})
    pred = [train_fit(full_cfg(r))["allocated"] / 1e9 for r in ok]
    meas = [r["meas"]["peak"] / 1000 for r in ok]
    hi = max(pred + meas) * 1.1
    a1.fill_between([0, hi], [0, hi * 0.9], [0, hi * 1.1], color="#0a6f78", alpha=0.10, label="±10%")
    a1.plot([0, hi], [0, hi], ls="--", color="#0a6f78", lw=1)
    for r, x, y in zip(ok, meas, pred):
        a1.scatter(x, y, s=70, color=METHOD_C[r["cfg"]["method"]], edgecolor="white", zorder=3)
    a1.set_xlim(0, hi); a1.set_ylim(0, hi)
    a1.set_xlabel("measured peak allocated (GB)"); a1.set_ylabel("predicted (GB)")
    a1.set_title("Predicted vs measured peak")
    a1.legend(handles=[mpatches.Patch(color=v, label=k) for k, v in METHOD_C.items()], frameon=False, loc="upper left")
    errs = [(p - m) / m * 100 for p, m in zip(pred, meas)]
    order = sorted(range(len(ok)), key=lambda i: errs[i])
    a2.barh(range(len(ok)), [errs[i] for i in order],
            color=["#17694a" if abs(errs[i]) < 10 else "#945c05" if abs(errs[i]) < 25 else "#a33131" for i in order])
    a2.set_yticks(range(len(ok)), [tag(full_cfg(ok[i])) for i in order], fontsize=7)
    a2.axvline(0, color="black", lw=0.8); a2.axvspan(-10, 10, color="#0a6f78", alpha=0.08)
    a2.set_xlabel("prediction error (%). Positive: the page over-estimates")
    med = sorted(abs(e) for e in errs)[len(errs) // 2]
    a2.set_title(f"Error per run · median |error| {med:.1f}%")
    plt.tight_layout(); plt.show()
else:
    print("No measurements yet. Run sections 5-7 on a GPU.")
""")
figure(r"""
# ---- Figure 4: inside one step. The measured trace over the predicted stacked area -------------------
traced = [r for r in ALL_RUNS if r.get("oom") is False and r.get("timeline")]
pick, seen = [], set()
for r in traced:
    k = (r["cfg"]["method"], r["cfg"]["objective"], r["cfg"]["ckpt"], r["cfg"]["liger"])
    if k not in seen:
        pick.append(r); seen.add(k)
pick = pick[:6]
if pick:
    cols = 3; nrows = math.ceil(len(pick) / cols)
    fig, axes = plt.subplots(nrows, cols, figsize=(15, 3.7 * nrows), squeeze=False)
    layers = ["weights", "optim", "ref", "critic", "vllm", "kv", "casts", "acts", "logits", "grads", "temp"]
    for ax, r in zip(axes.flat, pick):
        c = full_cfg(r); p = train_fit(c); pts = timeline_points(c, p)
        xs = list(range(len(pts))); idx = {k: i for i, (k, _) in enumerate(pts)}
        ax.stackplot(xs, *[[d[l] / 1e9 for _, d in pts] for l in layers], colors=[C[l] for l in layers], alpha=0.9)
        mx = [(idx[k], v / 1000) for k, v in r["timeline"] if k in idx]
        if mx:
            ax.plot(*zip(*mx), color=MEAS, lw=1.8, marker="o", ms=2.2)
        ax.axhline(USABLE, color="#a33131", ls="--", lw=1)
        ax.axvspan(idx["loss"] - 0.5, idx["head"] + 0.5, color="#c98a2c", alpha=0.08)
        ax.set_xticks([idx["start"], idx["loss"], idx["step"]], ["start", "loss", "step"])
        ax.set_title(tag(c), fontsize=9); ax.set_ylabel("GB")
    for ax in list(axes.flat)[len(pick):]:
        ax.axis("off")
    fig.suptitle("One training step: predicted layers (colour) vs measured memory_allocated() (black)",
                 x=0.01, ha="left", fontweight="bold")
    fig.legend(handles=[mpatches.Patch(color=C[k], label=LABEL[k]) for k in ("weights", "optim", "casts", "acts", "logits", "grads", "temp")]
               + [Line2D([], [], color=MEAS, marker="o", ms=3, label="measured")],
               ncol=8, loc="lower center", frameon=False, bbox_to_anchor=(0.5, -0.02))
    plt.tight_layout(rect=(0, 0.04, 1, 0.97)); plt.show()
""")
figure(r"""
# ---- Figure 5: throughput. What utilization does this GPU actually reach? ----------------------------
ok = [r for r in ALL_RUNS if r.get("oom") is False and r["meas"]["tok_s"] > 0]
if ok:
    mfus = [r["meas"]["tok_s"] / train_fit(dict(full_cfg(r), mfu=1))["tokPerSec"] for r in ok]
    med_mfu = sorted(mfus)[len(mfus) // 2]
    fig, ax = plt.subplots(figsize=(12, 0.34 * len(ok) + 1.6))
    order = sorted(range(len(ok)), key=lambda i: ok[i]["meas"]["tok_s"])
    for j, i in enumerate(order):
        c = full_cfg(ok[i]); pred = train_fit(c)["tokPerSec"]; meas = ok[i]["meas"]["tok_s"]
        ax.barh(j, meas, color=METHOD_C[c["method"]], height=0.6)
        ax.plot(pred, j, marker="|", ms=15, mew=2.5, color=MEAS)
        ax.text(meas, j, f"  {meas:,.0f}  ({mfus[i] * 100:.0f}%)", va="center", fontsize=7.5)
    ax.set_yticks(range(len(ok)), [tag(full_cfg(ok[i])) for i in order], fontsize=7.5)
    ax.set_xlabel("useful tokens / second (bars measured; | = the page's prediction at its assumed utilization)")
    ax.set_title(f"Throughput · median measured utilization {med_mfu * 100:.0f}% vs assumed "
                 f"{TRAIN_GPUS[GPU_KEY]['mfu'] * 100:.0f}% on {GPU_KEY}")
    plt.tight_layout(); plt.show()
    print("Load these results into the page and it switches to the measured utilization for this GPU.")
""")
figure(r"""
# ---- Figure 6: does it know where the edge is? ------------------------------------------------------
judged = [r for r in ALL_RUNS if r.get("oom") is not None]
if judged:
    m = [[0, 0], [0, 0]]
    for r in judged:
        p = train_fit(full_cfg(r))
        m[int(p["total"] > p["vram"])][int(r["oom"])] += 1
    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    ax.imshow([[1, 0], [0, 1]], cmap="Greens", alpha=0.35, vmin=0, vmax=1.4)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, m[i][j], ha="center", va="center", fontsize=22, fontweight="bold",
                    color="#17694a" if i == j else "#a33131")
    ax.set_xticks([0, 1], ["ran", "OOM"]); ax.set_yticks([0, 1], ["fits", "OOM"])
    ax.set_xlabel("measured"); ax.set_ylabel("predicted")
    ax.set_title(f"OOM calls: {m[0][0] + m[1][1]}/{len(judged)} right")
    ax.spines[:].set_visible(False)
    plt.tight_layout(); plt.show()
if SKIPPED:
    print("Models that didn't load in this environment (not counted):")
    for s in {s["cfg"]["model"]: s for s in SKIPPED}.values():
        print(f"  {s['cfg']['model']:<18}{s['error'][:100]}")
""")

figure(r"""
# ---- Figure 7: online RL. Where does a GRPO step's time go? ------------------------------------------
rl = [r for r in ALL_RUNS if r.get("oom") is False and "gen_s" in r["meas"]]
if rl:
    fig, ax = plt.subplots(figsize=(12, 0.55 * len(rl) + 1.6))
    for i, r in enumerate(rl):
        c = full_cfg(r); p = train_fit(dict(c, mfu=None))
        pt = c["group"] * c["mb"] * c["seq"] / p["tokPerSec"]
        ax.barh(i + 0.19, r["meas"]["gen_s"], height=0.36, color=C["kv"])
        ax.barh(i + 0.19, r["meas"]["train_s"], left=r["meas"]["gen_s"], height=0.36, color=C["acts"])
        ax.barh(i - 0.19, pt * p["genShare"], height=0.36, color=C["kv"], alpha=0.45)
        ax.barh(i - 0.19, pt * (1 - p["genShare"]), left=pt * p["genShare"], height=0.36, color=C["acts"], alpha=0.45)
        tot = r["meas"]["gen_s"] + r["meas"]["train_s"]
        ax.text(tot, i + 0.19, f"  {r['meas']['gen_s'] / tot * 100:.0f}% generating", va="center", fontsize=7.5)
    ax.set_yticks(range(len(rl)), [tag(full_cfg(r)) for r in rl], fontsize=7.5); ax.invert_yaxis()
    ax.set_xlabel("seconds per optimizer step (top: measured, faded: predicted at the assumed utilization)")
    ax.set_title(f"Online RL on {GPU_NAME}: rollouts (green) vs policy update (teal)")
    plt.tight_layout(); plt.show()
    g = [r for r in rl if r["cfg"]["objective"] == "grpo" and r["cfg"]["model"] == S and r["cfg"]["method"] == "lora"
         and r["cfg"]["genChunks"] == 1]
    if len(g) > 1:
        print("rollouts per prompt -> measured generation share: "
              + ", ".join(f"{r['cfg']['group']}: {r['meas']['gen_s'] / (r['meas']['gen_s'] + r['meas']['train_s']) * 100:.0f}%" for r in g))
""")

md(r"""
## 9 · Project the results back onto the page

All the results are compressed into the link's `#fragment`, so nothing is uploaded anywhere. The page
decodes them in your browser and remembers them on that device. It opens on the ladder's configuration, so every
overlay is visible straight away. If the link is too long for your browser, download
`will_it_train_results.json` (Colab offers it automatically; on Kaggle it's in the *Output* panel) and drop
it onto the page.
""")
code(r"""
PAGE = "https://sugeerth.github.io/gpu-training-notebooks/demo/will-it-train.html"
blob = base64.urlsafe_b64encode(zlib.compress(json.dumps(PAYLOAD, separators=(",", ":")).encode(), 9)).decode().rstrip("=")
LINK = f"{PAGE}#run={blob}"
print(f"{len(ALL_RUNS)} runs -> a {len(LINK):,}-character link")
# Share: a prefilled GitHub issue; a bot replies with the prediction errors, and accepted runs join the
# page's community chart. Nothing leaves this machine unless you open it and press Submit.
from urllib.parse import quote
ISSUE = "https://github.com/sugeerth/gpu-training-notebooks/issues/new?template=measured-run.yml"
SHARE = f"{ISSUE}&title={quote(f'Measured runs: {GPU_NAME} on {PLATFORM}')}&run={quote(LINK)}"
if len(SHARE) > 8000:                 # too long for a URL: open the bare form and paste LINK into it
    SHARE = ISSUE

if not IN_NOTEBOOK:
    print("\nOpen this link to see your measurements on the page:\n")
    print(LINK)
    print("\n(or drop will_it_train_results.json onto https://sugeerth.github.io/gpu-training-notebooks/demo/will-it-train.html)")
    if HAS_GPU:
        print("\nPut them on the community chart (a GitHub issue, prefilled" + ("" if SHARE != ISSUE else "; paste the link above") + "):\n" + SHARE)
else:
    from IPython.display import HTML, IFrame, display
    paste = "" if SHARE != ISSUE else " (paste the link from the page into it)"
    SHARE_HTML = ("" if not HAS_GPU else
        f'<a href="{SHARE}" target="_blank" style="margin-left:8px;border:1px solid #0a6f78;color:#0a6f78;'
        f'padding:9px 15px;border-radius:6px;text-decoration:none;font-weight:700">Share on the community chart</a>'
        f'<div style="color:#4a585d;margin-top:10px;font-size:12px">Opens a prefilled GitHub issue{paste}. '
        f'A bot replies with how far the predictions were from your GPU.</div>')
    display(HTML(f'''
<div style="font-family:ui-monospace,monospace;padding:18px 20px;border:1px solid #cdd6d8;border-radius:8px;
            background:#f9fbfb;color:#12181b;max-width:780px">
  <div style="font-size:20px;font-weight:700;margin-bottom:6px">Your measurements are ready.</div>
  <div style="color:#4a585d;margin-bottom:14px">{len(ALL_RUNS)} runs on {GPU_NAME} ({PLATFORM}). The page draws them over
  its predictions: the perf ladder, the memory bar, the step timeline, the heatmaps and the parity chart.</div>
  <a href="{LINK}" target="_blank" style="background:#0a6f78;color:#fff;padding:10px 16px;border-radius:6px;
     text-decoration:none;font-weight:700">Open in Will it train? →</a>
  {SHARE_HTML}
</div>'''))
    display(IFrame(LINK, width="100%", height=1100))

if PLATFORM == "Colab":
    try:
        from google.colab import files
        files.download("will_it_train_results.json")
    except Exception:
        pass
""")

md(r"""
## What to take away

| Finding | Why it matters |
|---|---|
| **Logits are often the biggest slice.** Qwen3.5 and Gemma 4 have 248k-262k vocabularies, about 2.5 MB per token | LoRA and checkpointing don't touch them. Fused cross-entropy removes them, and it's usually the biggest rung on the ladder. |
| **The naive loop and the tuned loop are different machines.** On a T4, a 4B model goes from "needs 2× the card" to "fits with room to spare" | Turn on SDPA, fused CE and checkpointing before you reach for a bigger GPU |
| **Full fine-tuning peaks in backward or the optimizer step; adapters peak in the forward pass** | They need different fixes: sharding and 8-bit Adam for the first, checkpointing and fused CE for the second |
| **The DPO reference model is free with adapters** | Switch the adapter off and the base model *is* the reference |
| **Lookup tables and vision towers are dead weight in QLoRA.** Gemma 4's per-layer embeddings and Qwen4's n-gram tables stay 16-bit | Parameter counts on model cards hide this. The page counts them tensor by tensor. |
| **Measured utilization on a T4 is low** | That's why "how long" needs a measurement, and why the page uses yours once it's loaded |

**Next:** pick a configuration, then train it for real in
[LoRA vs QLoRA vs Full](LoRA_QLoRA_FineTuning.ipynb), or go straight to a pipeline in
[Free Distributed SFT + DPO](Free_Distributed_SFT_DPO.ipynb).
""")

nb = {"cells": cells, "metadata": {"colab": {"provenance": [], "gpuType": "T4"},
      "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True},
      "kernelspec": {"name": "python3", "display_name": "Python 3"},
      "language_info": {"name": "python"}, "accelerator": "GPU"},
      "nbformat": 4, "nbformat_minor": 0}
SCRIPT_HEAD = '''# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "torch>=2.4", "transformers>=4.57", "peft>=0.17", "bitsandbytes>=0.46", "accelerate",
#   "matplotlib", "ipython", "liger-kernel; platform_system == 'Linux'",
# ]
# ///
"""Will it train? (measured). The script form of Will_It_Train_Measured.ipynb.

GENERATED by tools/make_will_it_train.py from the notebook's own cells. Don't edit by hand.

Measures training memory and speed on whatever GPU this runs on (the perf ladder, the suite
and online RL), then prints a link that opens
https://sugeerth.github.io/gpu-training-notebooks/demo/will-it-train.html with the
measurements drawn over the predictions. On any machine with a CUDA GPU:

    uv run https://raw.githubusercontent.com/sugeerth/gpu-training-notebooks/main/scripts/will_it_train_measure.py
    uv run will_it_train_measure.py --full        # the ~30-minute suite instead of the ~10-minute one
"""
import argparse as _argparse

_ap = _argparse.ArgumentParser(description="Measure training memory and speed, then project it onto the page.")
_ap.add_argument("--full", action="store_true", help="the ~30-minute suite (default: the ~10-minute quick one)")
_ap.add_argument("--no-ladder", action="store_true")
_ap.add_argument("--no-suite", action="store_true")
_ap.add_argument("--no-rl", action="store_true")
_ap.add_argument("--platform", help="label for the results (auto-detected otherwise)")
_a = _ap.parse_args()
MODE = "full" if _a.full else "quick"
RUN_LADDER, RUN_SUITE, RUN_RL = not _a.no_ladder, not _a.no_suite, not _a.no_rl
if _a.platform:
    import os as _os
    _os.environ["WIT_PLATFORM"] = _a.platform
'''


def script_body():
    out = []
    for cell in cells:
        if cell["cell_type"] != "code":
            continue
        lines = [l for l in cell["source"].split("\n")
                 if not l.lstrip().startswith(("%", "!")) and "# @param" not in l]   # the script takes --full
        if any(l.strip() for l in lines):
            out.append("\n".join(lines))
    return "\n\n\n".join(out) + "\n"


nb_text = json.dumps(nb, indent=1, ensure_ascii=False)
script_text = SCRIPT_HEAD + "\n\n" + script_body()
if ARGS.check:
    stale = []
    for path, text in ((OUT, nb_text), (ARGS.script, script_text)):
        cur = Path(path).read_text(encoding="utf-8") if Path(path).exists() else ""
        if cur != text:
            stale.append(path)
            sys.stdout.writelines(list(difflib.unified_diff(cur.splitlines(True), text.splitlines(True), path, "generated", n=1))[:40])
    if stale:
        sys.exit("stale: " + ", ".join(stale) + ". Run: python tools/make_will_it_train.py")
    print("notebook and script are up to date with tools/make_will_it_train.py")
    sys.exit(0)
Path(OUT).write_text(nb_text, encoding="utf-8")
Path(ARGS.script).parent.mkdir(exist_ok=True)
Path(ARGS.script).write_text(script_text, encoding="utf-8")
print("wrote", OUT, len(cells), "cells, and", ARGS.script)

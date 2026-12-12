# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "torch", "transformers>=5.0", "trl>=1.0", "peft>=0.17", "datasets", "accelerate>=1.0",
#   "bitsandbytes; sys_platform == 'linux'",
# ]
# ///
"""Train the setup you picked on Will it train?, for real, with TRL.

The page (https://sugeerth.github.io/gpu-training-notebooks/demo/will-it-train.html) predicts memory and speed for a
setup and gives you its configuration as one line of JSON. This script turns that line into a real training run:
every knob maps to the TRL / PEFT / transformers argument that does the same thing, and the few that have no TRL
equivalent are printed, not silently dropped. Free sessions end, so it checkpoints on a schedule worked out from the
page's predicted speed and resumes from the latest checkpoint by itself, on Colab (Drive), Kaggle (a previous
version's output attached as input) or your own machine.

    uv run will_it_train_run.py --cfg '{"model":"Qwen2.5-0.5B","method":"lora","objective":"sft","seq":1024,"mb":4}'
    uv run will_it_train_run.py --cfg-file my_setup.json --dataset my/dataset --max-steps 200
    uv run will_it_train_run.py --cfg '...' --dry-run        # print what it would run, load nothing

Multi-GPU setups (n > 1) relaunch themselves with `accelerate launch`.
"""
from __future__ import annotations

import argparse
import base64
import glob
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import zlib
from pathlib import Path

PAGE = "https://sugeerth.github.io/gpu-training-notebooks/demo/will-it-train.html"
CATALOG_URL = "https://raw.githubusercontent.com/sugeerth/gpu-training-notebooks/main/demo/train-models.json"
ISSUE = "https://github.com/sugeerth/gpu-training-notebooks/issues/new?template=measured-run.yml"

DEFAULTS = dict(model="Qwen2.5-0.5B", method="lora", objective="sft", rank=16, seq=1024, mb=4, n=1, shard="ddp",
                precision="mixed", optim="adamw", flash=1, liger=0, ckpt=1, packing=1, compile=0, actOffload=0,
                optOffload=0, loraExperts=0, group=8, rollout="hf", genChunks=1, rlSleep=0, tokens=1e7)
# Small public datasets in the format each trainer expects. Swap in your own with --dataset.
DATASETS = {"sft": "trl-lib/Capybara", "dpo": "trl-lib/ultrafeedback_binarized", "simpo": "trl-lib/ultrafeedback_binarized",
            "kto": "trl-lib/kto-mix-14k", "grpo": "trl-lib/tldr", "dapo": "trl-lib/tldr", "rloo": "trl-lib/tldr",
            "ppo": "trl-lib/tldr"}
NO_BF16 = {"T4", "P100"}       # the page's GPUs without bf16 (CI checks this against demo/train-model.js)
TOKENS_PER_UPDATE = 32_768     # gradient accumulation fills up to this many tokens per optimizer step (SFT/preference)
CHECKPOINT_EVERY_S = 20 * 60   # a free session can end at any time: lose at most ~20 minutes
CHATML = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
          "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")


# ---------------------------------------------------------------------------------------------- the plan
def load_catalog(path: str | None = None) -> dict:
    local = Path(__file__).resolve().parent.parent / "demo" / "train-models.json"
    for p in ([Path(path)] if path else []) + [local]:
        if p.exists():
            return json.loads(p.read_text())["models"]
    with urllib.request.urlopen(CATALOG_URL, timeout=30) as r:
        return json.loads(r.read())["models"]


def plan(cfg: dict, hw: dict, catalog: dict, args) -> dict:
    """Everything the run will do, as plain data: what each page knob became, and what it couldn't."""
    c = dict(DEFAULTS, **cfg)
    notes, mapping = [], []
    obj, method = c["objective"], c["method"]
    if obj == "ppo":
        notes.append("PPO isn't in TRL 1.x any more (no PPOTrainer). Running RLOO instead: also online RL, no critic.")
        obj = "rloo"
    online = obj in ("grpo", "dapo", "rloo")
    m = catalog.get(c["model"])
    if not m and not args.model_id:
        raise SystemExit(f"unknown model {c['model']!r}: pick one from the page, or pass --model-id")
    hf_id = args.model_id or m["hf_id"]

    cuda, bf16ok = hw["cuda"], hw["bf16"]
    trains_all = method in ("full", "galore")
    # ---- precision: the page's "mixed" = 16-bit compute; trained weights fp32 (full) or 16-bit frozen base (adapters)
    precision = c["precision"]
    if precision == "fp8":
        notes.append("FP8 training needs TransformerEngine/torchao recipes TRL doesn't set up: using mixed precision.")
        precision = "mixed"
    if precision == "bf16" and not bf16ok:
        notes.append(f"{hw['name']} has no bf16: using mixed fp16 instead of pure bf16.")
        precision = "mixed"
    amp = "bf16" if bf16ok else "fp16"
    # set both explicitly: TRL's configs default to bf16=True, which fails on CPUs and T4s
    if not cuda:
        dtype, amp_flags = "float32", {"bf16": False, "fp16": False}
        notes.append("No GPU: training in fp32 on CPU, so this only checks that the setup runs.")
    elif precision == "bf16":
        dtype, amp_flags = "bfloat16", {"bf16": True, "fp16": False}
    else:
        dtype = "float32" if trains_all else ("bfloat16" if bf16ok else "float16")
        amp_flags = {"bf16": amp == "bf16", "fp16": amp == "fp16"}
    on = [k for k, v in amp_flags.items() if v]
    mapping.append(("precision", c["precision"], f"model dtype {dtype}" + (f", {on[0]}=True" if on else ", no autocast")))

    # ---- method
    quant = None
    if method == "qlora":
        if cuda:
            quant = dict(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                         bnb_4bit_compute_dtype="bfloat16" if bf16ok else "float16")
            mapping.append(("method", "qlora", "BitsAndBytesConfig(nf4, double quant) + LoRA"))
        else:
            notes.append("QLoRA needs bitsandbytes on a GPU: plain LoRA on CPU.")
    lora = None
    if method in ("lora", "dora", "qlora"):
        lora = dict(r=int(c["rank"]), lora_alpha=2 * int(c["rank"]), lora_dropout=0.0, use_dora=method == "dora")
        mapping.append(("method", method, f"LoraConfig(r={c['rank']}, alpha={2 * int(c['rank'])}"
                                          f"{', use_dora=True' if method == 'dora' else ''}) on every block projection"))
        if c["loraExperts"]:
            notes.append("LoRA on MoE experts: fused expert weights aren't nn.Linear, so PEFT skips them; "
                         "adapters go on attention and shared projections only.")
    if method == "full":
        mapping.append(("method", "full", "every text parameter trained"))

    # ---- optimizer
    opt = c["optim"]
    if method == "galore":
        name = {"adamw8bit": "galore_adamw_8bit", "adafactor": "galore_adafactor"}.get(opt, "galore_adamw")
        mapping.append(("method", "galore", f"optim={name} on the block projections (needs galore-torch)"))
    elif opt == "adamw":
        name = "adamw_torch_fused" if cuda else "adamw_torch"
    elif opt == "adamw8bit":
        name = "adamw_bnb_8bit" if cuda else "adamw_torch"
    elif opt == "lion":
        name = "lion_32bit" if cuda else "adamw_torch"
    elif opt == "adafactor":
        name = "adafactor"
    else:
        notes.append("Muon isn't a Trainer optimizer yet (it needs separate groups for matrices and the rest): AdamW.")
        name = "adamw_torch_fused" if cuda else "adamw_torch"
    if not cuda and opt in ("adamw8bit", "lion"):
        notes.append(f"{opt} needs bitsandbytes on a GPU: AdamW on CPU.")
    mapping.append(("optim", opt, f"optim={name!r}"))

    # ---- kernels and memory tricks
    attn = "sdpa" if c["flash"] else "eager"
    mapping.append(("flash", c["flash"], f"attn_implementation={attn!r}"))
    liger = bool(c["liger"]) and cuda
    if c["liger"] and not cuda:
        notes.append("Liger's fused cross-entropy needs a GPU (Triton): off on CPU.")
    mapping.append(("liger", c["liger"], f"use_liger_kernel={liger}"))
    mapping.append(("ckpt", c["ckpt"], f"gradient_checkpointing={bool(c['ckpt'])}"))
    mapping.append(("compile", c["compile"], f"torch_compile={bool(c['compile']) and cuda}"))
    if c["optOffload"]:
        notes.append("Optimizer offload needs DeepSpeed ZeRO-Offload or FSDP CPU offload: not enabled here.")
    if c["genChunks"] > 1:
        notes.append(f"{c['genChunks']}-pass group sampling is a page technique; TRL samples the whole group at once.")
    if c["rlSleep"]:
        notes.append("Optimizer sleep (moving optimizer state off the GPU while sampling) isn't in TRL; "
                     "with vLLM, vllm_enable_sleep_mode frees vLLM's memory during training instead.")

    # ---- batch, length, steps
    n = int(c["n"])
    seq, mb = int(c["seq"]), int(c["mb"])
    if online:
        per_device, accum = int(c["group"]) * mb, 1          # one step = group x micro-batch completions per GPU
        tokens_per_step = per_device * n * seq
    else:
        per_device = mb
        if obj == "kto" and mb < 2:
            per_device = 2
            notes.append("KTO needs at least 2 examples per device batch for its KL estimate: micro-batch 2, "
                         "so memory will be above the page's micro-batch-1 prediction.")
        accum = max(1, round(TOKENS_PER_UPDATE / (seq * per_device * n)))
        tokens_per_step = seq * per_device * n * accum * (2 if obj in ("dpo", "simpo") else 1)
    steps = args.max_steps or max(1, math.ceil(float(c["tokens"]) / tokens_per_step))
    pred_tok_s = float(cfg.get("pred_tok_s") or 0)
    save_steps = max(1, min(steps, round(CHECKPOINT_EVERY_S / (tokens_per_step / pred_tok_s)))) if pred_tok_s else min(steps, 200)

    common = dict(per_device_train_batch_size=per_device, gradient_accumulation_steps=accum, max_steps=steps,
                  learning_rate=1e-4 if lora else 1e-5, lr_scheduler_type="cosine", warmup_steps=max(1, steps // 20),
                  logging_steps=max(1, min(10, steps // 10)), save_steps=save_steps, save_total_limit=2,
                  optim=name, gradient_checkpointing=bool(c["ckpt"]),
                  gradient_checkpointing_kwargs={"use_reentrant": False} if c["ckpt"] else None,
                  use_liger_kernel=liger, torch_compile=bool(c["compile"]) and cuda, report_to="none",
                  dataloader_num_workers=0, seed=0, **amp_flags)
    if method == "galore" and not args.dry_run:
        try:
            import galore_torch  # noqa: F401
        except ImportError:
            raise SystemExit("GaLore needs the galore-torch package: pip install galore-torch") from None
    if method == "galore":
        common["optim_target_modules"] = [r".*\.(q|k|v|o|gate|up|down)_proj$", r".*\.(qkv|out|fc1|fc2|w1|w2|w3)$"]
    special = {}
    if obj == "sft":
        packing = bool(c["packing"])
        if packing and hw.get("linear_attn") and not hw.get("causal_conv1d"):
            packing = False
            notes.append("Packing is off: this model's linear-attention layers can only keep packed sequences apart "
                         "with the causal-conv1d kernel (pip install causal-conv1d flash-linear-attention, on a GPU). "
                         "Without it, sequences are padded, so expect less throughput than the page's packed estimate.")
        special = dict(max_length=seq, packing=packing, activation_offloading=bool(c["actOffload"]) and cuda)
        mapping.append(("packing", c["packing"], f"packing={packing}" + (" (best-fit decreasing, no padding)" if packing else "")))
    elif obj == "dpo":
        special = dict(max_length=seq, beta=0.1, activation_offloading=bool(c["actOffload"]) and cuda)
    elif obj == "simpo":
        special = dict(max_length=seq, loss_type="simpo", cpo_alpha=0.0, simpo_gamma=0.5, beta=2.0)
    elif obj == "kto":
        special = dict(max_length=seq, beta=0.1, activation_offloading=bool(c["actOffload"]) and cuda)
    else:
        special = dict(num_generations=int(c["group"]), max_completion_length=max(16, seq // 2),
                       beta=0.0 if obj == "dapo" else 0.04)
        if obj == "grpo":
            special["loss_type"] = "grpo"
        if obj == "dapo":
            special.update(loss_type="dapo", epsilon_high=0.28, mask_truncated_completions=True)
            notes.append("DAPO's dynamic sampling (dropping all-correct / all-wrong groups) isn't in TRL: "
                         "clip-higher, token-level loss and overlong masking are.")
        if c["rollout"] == "vllm" and cuda:
            special.update(use_vllm=True, vllm_mode="colocate", vllm_gpu_memory_utilization=0.3,
                           vllm_enable_sleep_mode=bool(c["rlSleep"]))
            mapping.append(("rollout", "vllm", "use_vllm=True, vllm_mode='colocate' (pip install vllm)"))
        else:
            mapping.append(("rollout", c["rollout"], "HF generate"))
        mapping.append(("group", c["group"], f"num_generations={c['group']}"))
    if c["actOffload"] and obj not in ("sft", "dpo", "kto"):
        notes.append("Activation offloading is only wired up in TRL's SFT, DPO and KTO trainers.")
    mapping.append(("seq × mb", f"{seq} × {mb}", f"max_length={seq}, per_device_train_batch_size={per_device}"
                                              + (f", gradient_accumulation_steps={accum}" if accum > 1 else "")))

    launch = None
    if n > 1:
        flags = {"ddp": [], "zero2": ["--use_fsdp", "--fsdp_sharding_strategy", "SHARD_GRAD_OP"],
                 "zero3": ["--use_fsdp", "--fsdp_sharding_strategy", "FULL_SHARD"]}[c.get("shard", "ddp")]
        launch = ["accelerate", "launch", "--num_processes", str(n)] + flags
        mapping.append(("GPUs", f"{n} × {c.get('shard', 'ddp')}", " ".join(launch)))

    key = {k: c[k] for k in sorted(DEFAULTS) if k not in ("tokens",)}
    run_id = f"{c['model']}-{method}-{obj}-" + hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()[:8]
    return dict(cfg=c, objective=obj, online=online, hf_id=hf_id, dtype=dtype, attn=attn, quant=quant, lora=lora,
                trainer_args=dict(common, **special), steps=steps, tokens_per_step=tokens_per_step, n=n, launch=launch,
                dataset=args.dataset or DATASETS[obj], rows=args.rows, run_id=run_id, notes=notes, mapping=mapping,
                pred_gb=cfg.get("pred_gb"), pred_tok_s=pred_tok_s or None)


def describe(p: dict) -> str:
    c = p["cfg"]
    lines = [f"\n  Will it train? -> TRL: {c['model']} ({p['hf_id']}) · {c['method']} · {p['objective']}",
             f"  {p['steps']:,} steps × {p['tokens_per_step']:,} tokens ≈ {p['steps'] * p['tokens_per_step'] / 1e6:,.1f}M tokens"
             f" · checkpoint every {p['trainer_args']['save_steps']} steps · data: {p['dataset']}"]
    if p["pred_gb"]:
        lines.append(f"  the page predicts {p['pred_gb']:.1f} GB per GPU" + (f" and {p['pred_tok_s']:,.0f} tok/s" if p["pred_tok_s"] else ""))
    lines.append("")
    w = max(len(k) for k, *_ in p["mapping"])
    lines += [f"  {k:<{w}}  {str(v):<14} -> {t}" for k, v, t in p["mapping"]]
    if p["notes"]:
        lines += ["", "  Not exactly as on the page:"] + [f"   · {x}" for x in p["notes"]]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------------------------- where to save
def output_dirs(run_id: str, override: str | None) -> tuple[Path, list[Path]]:
    if override:
        out = Path(override)
    elif Path("/content/drive/MyDrive").exists():                  # Colab with Drive mounted: survives the VM
        out = Path("/content/drive/MyDrive/will-it-train") / run_id
    elif Path("/kaggle/working").exists():                         # Kaggle: kept when you "Save Version"
        out = Path("/kaggle/working/will-it-train") / run_id
    else:
        out = Path("will-it-train") / run_id
    # Kaggle: attach the previous version's output as an input and the run picks up from it
    earlier = [Path(x) for x in glob.glob(f"/kaggle/input/*/will-it-train/{run_id}")] + [out]
    return out, earlier


def latest_checkpoint(dirs: list[Path]) -> Path | None:
    found = [(int(p.name.split("-")[-1]), p) for d in dirs if d.exists() for p in d.glob("checkpoint-*")
             if p.name.split("-")[-1].isdigit() and (p / "trainer_state.json").exists()]
    return max(found)[1] if found else None


# ---------------------------------------------------------------------------------------------- the run
def linear_attention(cfg: dict, catalog: dict, args) -> bool:
    """Does the model have linear-attention (Gated DeltaNet) layers? From the catalog, or the config when overridden."""
    if not args.model_id:
        return bool(catalog.get(dict(DEFAULTS, **cfg)["model"], {}).get("linear_layers"))
    if args.dry_run:
        return False
    from transformers import AutoConfig
    t = AutoConfig.from_pretrained(args.model_id).get_text_config()
    return any("linear" in str(x) for x in (getattr(t, "layer_types", None) or []))


def hardware() -> dict:
    import torch
    cuda = torch.cuda.is_available()
    return {"cuda": cuda, "bf16": cuda and torch.cuda.is_bf16_supported(), "count": torch.cuda.device_count() if cuda else 0,
            "name": torch.cuda.get_device_name(0) if cuda else "CPU",
            "vram_gb": torch.cuda.get_device_properties(0).total_memory / 1e9 if cuda else 0.0}


def block_targets(model) -> list[str] | str:
    """Every 2D projection inside the text decoder's blocks: the same modules the page counts for LoRA."""
    import torch.nn as nn
    n = model.config.get_text_config().num_hidden_layers
    lists = [(name, mod) for name, mod in model.named_modules() if isinstance(mod, nn.ModuleList) and len(mod) == n
             and name.endswith("layers") and not any(t in name for t in ("vision", "visual", "audio", "mtp"))]
    prefix = min(lists, key=lambda x: len(x[0]))[0]
    return [name for name, mod in model.named_modules()
            if isinstance(mod, nn.Linear) and name.startswith(prefix + ".") and min(mod.in_features, mod.out_features) > 64
            and name.rsplit(".", 1)[-1] not in ("gate", "router") and "router" not in name and ".experts." not in name] \
        or "all-linear"       # toy-sized models: every projection is narrower than the page's cut-off


def load_model(p: dict):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    kw = dict(dtype=getattr(torch, p["dtype"]), attn_implementation=p["attn"])
    if p["quant"]:
        q = dict(p["quant"], bnb_4bit_compute_dtype=getattr(torch, p["quant"]["bnb_4bit_compute_dtype"]))
        kw["quantization_config"] = BitsAndBytesConfig(**q)
    if p["n"] > 1 and "LOCAL_RANK" in os.environ:
        kw["device_map"] = {"": int(os.environ["LOCAL_RANK"])}
    conf = AutoConfig.from_pretrained(p["hf_id"])
    model = None
    if getattr(conf, "vision_config", None) is not None or getattr(conf, "audio_config", None) is not None:
        try:   # multimodal checkpoints load whole, towers frozen, as the page counts them
            from transformers import AutoModelForImageTextToText
            model = AutoModelForImageTextToText.from_pretrained(p["hf_id"], **kw)
        except (ValueError, KeyError):
            model = None
    model = model or AutoModelForCausalLM.from_pretrained(p["hf_id"], **kw)
    tok = AutoTokenizer.from_pretrained(p["hf_id"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if not getattr(tok, "chat_template", None):
        tok.chat_template = CHATML                 # base checkpoints often ship without one
    model.config.use_cache = False
    return model, tok


def reward_length(completions, **_):
    """Toy reward for the default RL data (TL;DR prompts): summaries close to 40 words. Replace with yours."""
    texts = [c if isinstance(c, str) else c[-1]["content"] for c in completions]
    return [-abs(40 - len(t.split())) / 40 for t in texts]


class Meter:
    """Peak memory and speed of the real run, to compare with what the page predicted."""

    def __init__(self, p):
        import torch
        from transformers import TrainerCallback
        self.p, self.t0, self.steps, self.peak = p, None, 0, 0
        meter = self

        class CB(TrainerCallback):
            def on_step_begin(self, args, state, control, **kw):
                if meter.steps == 2 and meter.t0 is None:   # after warm-up (compile, allocator)
                    meter.t0, meter.s0 = time.time(), state.global_step

            def on_step_end(self, args, state, control, **kw):
                meter.steps += 1
                if torch.cuda.is_available():
                    meter.peak = max(meter.peak, torch.cuda.max_memory_allocated())
                meter.last = state.global_step
        self.callback = CB()

    def tok_s(self):
        if self.t0 is None or self.last <= self.s0:
            return None
        return (self.last - self.s0) * self.p["tokens_per_step"] / self.p["n"] / (time.time() - self.t0)


def build_trainer(p: dict, model, tok, ds, callbacks):
    import trl
    from peft import LoraConfig
    peft_config = None
    if p["lora"]:
        peft_config = LoraConfig(task_type="CAUSAL_LM", target_modules=block_targets(model), **p["lora"])
    if p["quant"]:
        from peft import prepare_model_for_kbit_training
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=p["trainer_args"]["gradient_checkpointing"])
    a, obj = dict(p["trainer_args"], output_dir=str(p["out"])), p["objective"]
    kw = dict(model=model, processing_class=tok, train_dataset=ds, peft_config=peft_config, callbacks=callbacks)
    if obj == "sft":
        return trl.SFTTrainer(args=trl.SFTConfig(**a), **kw)
    if obj == "dpo":
        return trl.DPOTrainer(args=trl.DPOConfig(**a), **kw)
    if obj == "simpo":
        from trl.experimental.cpo import CPOConfig, CPOTrainer
        return CPOTrainer(args=CPOConfig(**a), **kw)
    if obj == "kto":
        return trl.KTOTrainer(args=trl.KTOConfig(**a), **kw)
    if obj in ("grpo", "dapo"):
        return trl.GRPOTrainer(args=trl.GRPOConfig(**a), reward_funcs=[reward_length], **kw)
    return trl.RLOOTrainer(args=trl.RLOOConfig(**a), reward_funcs=[reward_length], **kw)


def share_link(p: dict, hw: dict, meter: Meter) -> str | None:
    """A results link for the page and its community chart. Only for runs the page models token for token:
    packed SFT (every micro-batch is exactly seq tokens) on one GPU, after enough steps to time."""
    tok_s = meter.tok_s()
    c = p["cfg"]
    if not (hw["cuda"] and p["objective"] == "sft" and c["packing"] and p["n"] == 1 and meter.peak and tok_s):
        return None
    key = gpu_key(hw["name"], hw["vram_gb"])
    if not key:
        return None
    keys = ("model", "method", "objective", "seq", "mb", "ckpt", "optim", "rank", "flash", "liger", "packing",
            "compile", "precision")
    payload = {"v": 2, "gpu": hw["name"], "gpu_key": key, "platform": platform(), "n_gpus": hw["count"],
               "vram_gb": round(hw["vram_gb"], 1), "torch": __import__("torch").__version__, "source": "trl",
               "when": time.strftime("%Y-%m-%d"),
               "runs": [{"cfg": {k: c[k] for k in keys}, "oom": False,
                         "meas": {"peak": round(meter.peak / 1e6), "tok_s": round(tok_s, 1)}}]}
    blob = base64.urlsafe_b64encode(zlib.compress(json.dumps(payload, separators=(",", ":")).encode(), 9)).decode().rstrip("=")
    return f"{PAGE}#run={blob}"


def gpu_key(name: str, vram_gb: float) -> str | None:
    """The page's name for the GPU this actually ran on (None if the page doesn't model it)."""
    n = name.upper()
    for sub, key in (("T4", "T4"), ("P100", "P100"), ("L4", "L4"), ("A10G", "A10G"), ("4090", "RTX 4090"),
                     ("5090", "RTX 5090"), ("H100", "H100 80GB"), ("H200", "H200"), ("B200", "B200"), ("MI300X", "MI300X")):
        if sub in n:
            return key
    if "A100" in n:
        return "A100 80GB" if vram_gb > 50 else "A100 40GB"
    return None


def platform() -> str:
    if "COLAB_RELEASE_TAG" in os.environ or Path("/content").exists() and "google.colab" in sys.modules:
        return "Colab"
    if Path("/kaggle").exists():
        return "Kaggle"
    if Path("/home/studio-lab-user").exists():
        return "Studio Lab"
    return "own GPU"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cfg", help="the configuration line from the page (JSON)")
    ap.add_argument("--cfg-file", help="... or a file holding it")
    ap.add_argument("--dataset", help="a Hugging Face dataset in the format the trainer expects")
    ap.add_argument("--rows", type=int, help="use only the first N rows (quick tests)")
    ap.add_argument("--max-steps", type=int, help="override the step count worked out from the token goal")
    ap.add_argument("--model-id", help="override the checkpoint (e.g. a local path or a tiny test model)")
    ap.add_argument("--output", help="where checkpoints go (default: Drive on Colab, /kaggle/working on Kaggle)")
    ap.add_argument("--catalog", help=argparse.SUPPRESS)
    ap.add_argument("--dry-run", action="store_true", help="print what would run and exit")
    args = ap.parse_args(argv)
    raw = args.cfg or (Path(args.cfg_file).read_text() if args.cfg_file else os.environ.get("WIT_CFG"))
    if not raw:
        ap.error("pass --cfg (copy it from the page's 'Train this setup' section)")
    cfg = json.loads(raw)

    if args.dry_run:      # describe the run on the GPU picked on the page
        g = cfg.get("gpu", "T4")
        hw = {"cuda": True, "bf16": g not in NO_BF16, "count": int(cfg.get("n", 1)), "name": g, "vram_gb": 0.0}
    else:
        hw = hardware()
    catalog = load_catalog(args.catalog)
    hw["linear_attn"] = linear_attention(cfg, catalog, args)
    try:
        import causal_conv1d  # noqa: F401
        hw["causal_conv1d"] = hw["cuda"]
    except ImportError:
        hw["causal_conv1d"] = False
    p = plan(cfg, hw, catalog, args)
    p["out"], earlier = output_dirs(p["run_id"], args.output)
    if int(os.environ.get("LOCAL_RANK", "0")) == 0:
        print(describe(p))
    if args.dry_run:
        return 0

    if p["launch"] and "LOCAL_RANK" not in os.environ:
        if hw["count"] < p["n"]:
            print(f"  This setup wants {p['n']} GPUs and {hw['count']} are visible: running on {max(1, hw['count'])}.\n")
        else:
            cmd = p["launch"] + [str(Path(__file__).resolve())] + sys.argv[1:]
            print("  relaunching:", " ".join(cmd), "\n")
            return subprocess.call(cmd)

    from datasets import load_dataset
    split = f"train[:{args.rows}]" if args.rows else "train"
    ds = load_dataset(p["dataset"], split=split)
    model, tok = load_model(p)
    meter = Meter(p)
    trainer = build_trainer(p, model, tok, ds, [meter.callback])

    resume = latest_checkpoint(earlier)
    if resume and resume.parent != p["out"]:                     # Kaggle input is read-only: copy it in first
        p["out"].mkdir(parents=True, exist_ok=True)
        shutil.copytree(resume, p["out"] / resume.name, dirs_exist_ok=True)
        resume = p["out"] / resume.name
    if resume:
        print(f"  resuming from {resume}\n")
    trainer.train(resume_from_checkpoint=str(resume) if resume else None)
    trainer.save_model(str(p["out"] / "final"))

    if int(os.environ.get("LOCAL_RANK", "0")) == 0:
        tok_s = meter.tok_s()
        print(f"\n  done: {p['out'] / 'final'}")
        if hw["cuda"] and cfg.get("gpu") and gpu_key(hw["name"], hw["vram_gb"]) != cfg["gpu"]:
            print(f"  note: the page planned for a {cfg['gpu']}, this ran on a {hw['name']}: "
                  "pick that GPU on the page to compare like with like")
        if hw["cuda"]:
            print(f"  measured: peak {meter.peak / 1e9:.2f} GB allocated" + (f", {tok_s:,.0f} tok/s per GPU" if tok_s else "")
                  + (f"   (page: {p['pred_gb']:.2f} GB" + (f", {p['pred_tok_s'] / p['n']:,.0f} tok/s" if p["pred_tok_s"] else "") + ")"
                     if p["pred_gb"] else ""))
        link = share_link(p, hw, meter)
        if link:
            print(f"\n  See it on the page, and share it on the community chart from there:\n  {link}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

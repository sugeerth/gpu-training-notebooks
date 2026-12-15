"""Train the Stays agent with Agent Lightning (v1) + verl GRPO. GPU only.

    ┌ dataset row ─────────────┐  enqueue   ┌ agl-server (gateway + store) ┐  OpenAI API   ┌ vLLM (policy) ┐
    │ {"seed": 1234,           │──────────► │ rollout r1: queued → running │ ◄───────────► │ on the GPU    │
    │  "task_type": "rebook"}  │            └──────────────┬───────────────┘   token ids   └───────▲───────┘
    └──────────────────────────┘     agl-controller starts │ StaysAgent (agl_stays_agent.py)       │ new weights
                                     one process per task  ▼ tools ⇄ model ⇄ tools … reward event   │
                                            verl: trajectories + rewards → GRPO advantages → FSDP update

The agent code is the plain tool loop; Agent Lightning records every model call at the gateway (with the exact
token ids vLLM produced) and verl trains on those. Run it through scripts/run_stays_agl.sh, which starts Ray,
agl-server and agl-controller first:

    bash scripts/run_stays_agl.sh                    # picks the preset from the GPU it finds
    bash scripts/run_stays_agl.sh --steps 10         # shorter
    python scripts/train_stays_agl.py --check-config # CPU: build the config and check every key against verl's

Presets:
    t4      free Colab / Kaggle T4 (Turing, 16 GB): fp16 vLLM, fp32 training, SDPA attention (no flash-attn),
            Qwen3-0.6B, weights and optimizer offloaded to CPU RAM.
    ampere  A100 / L4 / A10 / H100: bf16, flash-attn, Qwen3-1.7B, bigger groups.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stays_env as S  # noqa: E402

PRESETS = {
    "t4": dict(model="Qwen/Qwen3-0.6B", tasks_per_step=8, group=4, lr=2e-6, steps=30, gpu_mem=0.35,
               turn_tokens=384, max_prompt=1536, max_response=2560),
    "ampere": dict(model="Qwen/Qwen3-1.7B", tasks_per_step=16, group=8, lr=1e-6, steps=60, gpu_mem=0.5,
                   turn_tokens=512, max_prompt=2048, max_response=4096),
}
AGENT_CLASS = "agl_stays_agent:StaysAgent"
ENV_MAP = {"STAYS_SEED": "input.seed", "STAYS_TASK_TYPE": "input.task_type", "STAYS_MAX_TOKENS": "input.max_tokens"}


def tasks(first_seed: int, n: int, max_tokens: int = 384) -> list[dict]:
    """Dataset rows: the task is just a seed; the agent rebuilds the city from it. Task types are balanced.
    Every field reaches the agent as an environment variable through ENV_MAP."""
    return [{"seed": s, "task_type": S.TASK_TYPES[i % len(S.TASK_TYPES)], "max_tokens": max_tokens}
            for i, s in enumerate(range(first_seed, first_seed + n))]


def require_gpu() -> tuple[str, int]:
    """Training here is GPU-only. Returns (preset, number of GPUs)."""
    try:
        import torch
    except ImportError:
        sys.exit("PyTorch is not installed. Run the install cell of the notebook (or scripts/run_stays_agl.sh).")
    if not torch.cuda.is_available():
        sys.exit("No GPU found. This trainer only runs on a GPU: in Colab, Runtime → Change runtime type → T4 GPU.")
    major, _ = torch.cuda.get_device_capability(0)
    return ("ampere" if major >= 8 else "t4"), torch.cuda.device_count()


def overrides(p: dict, preset: str, n_gpus: int, *, agl_url: str, agl_key: str, hooks: str | None) -> dict:
    t4 = preset == "t4"
    fp32 = {"param_dtype": "fp32", "reduce_dtype": "fp32", "buffer_dtype": "fp32"}
    fsdp = {"param_offload": True, "optimizer_offload": True, "use_torch_compile": not t4, **({"mixed_precision": fp32} if t4 else {})}
    return {
        "algorithm": {"adv_estimator": "grpo", "use_kl_in_reward": False},
        "data": {"train_batch_size": p["tasks_per_step"], "max_prompt_length": p["max_prompt"],
                 "max_response_length": p["max_response"]},
        "actor_rollout_ref": {
            "model": {"path": p["model"], "use_remove_padding": not t4, "enable_gradient_checkpointing": True,
                      **({"override_config": {"attn_implementation": "sdpa"}} if t4 else {})},
            "rollout": {"name": "vllm", "n": p["group"], "tensor_model_parallel_size": 1,
                        "gpu_memory_utilization": p["gpu_mem"], "log_prob_micro_batch_size_per_gpu": 1,
                        "multi_turn": {"format": "hermes"},
                        **({"dtype": "float16", "enforce_eager": True} if t4 else {})},
            "actor": {"ppo_mini_batch_size": p["tasks_per_step"], "ppo_micro_batch_size_per_gpu": 1,
                      "optim": {"lr": p["lr"]}, "use_kl_loss": False, "kl_loss_coef": 0.0, "entropy_coeff": 0,
                      "clip_ratio_low": 0.2, "clip_ratio_high": 0.28, "fsdp_config": fsdp},
            "ref": {"log_prob_micro_batch_size_per_gpu": 1,
                    "fsdp_config": {"param_offload": True, **({"mixed_precision": fp32} if t4 else {})}},
        },
        "trainer": {"n_gpus_per_node": n_gpus, "nnodes": 1, "val_before_train": True, "critic_warmup": 0,
                    "logger": ["console"], "project_name": "agentlightning", "experiment_name": f"stays_{preset}",
                    "save_freq": -1, "test_freq": 10, "total_epochs": 1, "total_training_steps": p["steps"]},
        "agentlightning": {
            "agl_base_url": agl_url, "agl_key": agl_key, "rollout_timeout_seconds": 600, "hooks": hooks,
            "trace_aggregator": {"level": "trajectory", "trajectory_max_prompt_length": p["max_prompt"],
                                 "trajectory_max_response_length": p["max_response"]},
            "local": {"agent_class": AGENT_CLASS, "env_map": ENV_MAP},
        },
    }


# keys whose children are free-form in verl's config (None or {} in the base), so they cannot be checked
FREE_FORM = {"actor_rollout_ref.model.override_config", "actor_rollout_ref.actor.fsdp_config.mixed_precision",
             "actor_rollout_ref.ref.fsdp_config.mixed_precision", "agentlightning.local.env_map"}


def missing_keys(base, over: dict, prefix: str = "") -> list[str]:
    """Override paths that do not exist in verl's config: a typo there is silently ignored by OmegaConf.merge."""
    from omegaconf import OmegaConf
    out = []
    for k, v in over.items():
        path = f"{prefix}{k}"
        if path in FREE_FORM:
            continue
        parent = OmegaConf.select(base, prefix[:-1]) if prefix else base
        if not OmegaConf.is_dict(parent) or k not in parent.keys():   # .keys() also lists required (???) keys
            out.append(path)
        elif isinstance(v, dict):
            out += missing_keys(base, v, path + ".")
    return out


def base_config(config_dir: str | None = None):
    """Agent Lightning's verl config (which pulls in verl's ppo_trainer defaults)."""
    import importlib.resources
    from hydra import compose, initialize_config_dir
    with initialize_config_dir(config_dir=config_dir or str(importlib.resources.files("agentlightning.verl")), version_base=None):
        return compose(config_name="config")


def build_config(base, over: dict, cli: list[str]):
    from omegaconf import OmegaConf
    OmegaConf.set_struct(base, False)
    return OmegaConf.merge(base, OmegaConf.create(over), OmegaConf.from_dotlist(cli))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", choices=sorted(PRESETS), help="default: from the GPU's compute capability")
    ap.add_argument("--model")
    ap.add_argument("--steps", type=int)
    ap.add_argument("--val-tasks", type=int, default=32)
    ap.add_argument("--agl-base-url", default="http://localhost:8181")
    ap.add_argument("--agl-key", default="stays-dev-key")
    ap.add_argument("--hooks", default=str(HERE / "agl_stays_hooks.py"))
    ap.add_argument("--which-model", action="store_true", help="print the model the run will use (the gateway needs it)")
    ap.add_argument("--check-config", action="store_true", help="CPU only: build the config, check keys, print it")
    ap.add_argument("--config-dir", help=argparse.SUPPRESS)
    args, cli = ap.parse_known_args(argv)

    if args.check_config:
        preset, n_gpus = args.preset or "t4", 1
    else:
        found, n_gpus = require_gpu()
        preset = args.preset or found
    p = dict(PRESETS[preset])
    p.update({k: v for k, v in {"model": args.model, "steps": args.steps}.items() if v})
    if args.which_model:
        print(p["model"])
        return 0
    over = overrides(p, preset, n_gpus, agl_url=args.agl_base_url, agl_key=args.agl_key, hooks=args.hooks)
    base = base_config(args.config_dir)
    bad = missing_keys(base, over)
    if bad:
        print("Config keys verl does not have (would be ignored):", *bad, sep="\n  ")
        return 1
    config = build_config(base, over, cli)
    train = tasks(10_000, p["tasks_per_step"] * p["steps"], p["turn_tokens"])
    val = tasks(0, args.val_tasks, p["turn_tokens"])                       # seeds 0.. never appear in training
    from omegaconf import OmegaConf
    summary = {"preset": preset, "gpus": n_gpus, "model": config.actor_rollout_ref.model.path,
               "steps": p["steps"], "tasks/step": p["tasks_per_step"], "rollouts/task": p["group"],
               "train tasks": len(train), "val tasks": len(val)}
    print(json.dumps(summary, indent=1))
    if args.check_config:
        print(OmegaConf.to_yaml(OmegaConf.masked_copy(config, ["algorithm", "data", "actor_rollout_ref", "trainer", "agentlightning"])))
        print("config OK: every override is a real verl / Agent Lightning key")
        return 0

    os.environ.setdefault("AGL_STAYS_LOG", str(Path.cwd() / "agl_stays_rollouts.jsonl"))
    from agentlightning.verl.entrypoint import run_ppo
    run_ppo(config, train_dataset=train, val_dataset=val)
    return 0


if __name__ == "__main__":
    sys.exit(main())

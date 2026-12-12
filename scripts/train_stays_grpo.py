"""Train a tool-using LLM agent on the Stays environment with GRPO (TRL `environment_factory`).

    ┌─ dataset: one row per task seed ─┐   ┌──────── GRPOTrainer, every step ────────────────────────────────┐
    │ {"prompt": [system, user],       │──►│ for each prompt, G rollouts: model ⇄ StaysEnv tools (multi-turn) │
    │  "seed": 1234}                   │   │ reward = env.get_reward()  (the verifier: cheapest? right dates?) │
    └──────────────────────────────────┘   │ advantages within the group ──► clipped policy-gradient update    │
                                           └──────────────────────────────────────────────────────────────────┘

The same file runs on one GPU or many:

    python scripts/train_stays_grpo.py --preset t4                         # free Colab / Kaggle
    accelerate launch --num_processes 8 scripts/train_stays_grpo.py --preset 8xh100
    python scripts/train_stays_grpo.py --cpu --model trl-internal-testing/tiny-Qwen3ForCausalLM --steps 2   # smoke test

Writes <out>/metrics.json (the trainer's log history) and the LoRA adapter to <out>/final.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TRL_EXPERIMENTAL_SILENCE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import stays_env as S  # noqa: E402

# Recipes per GPU. Bigger GPUs: a bigger model, bigger groups, longer multi-turn completions, vLLM for rollouts.
PRESETS = {
    "t4":     dict(model="Qwen/Qwen3-0.6B", group=4,  batch=4,  max_completion=1024, steps=60,  lora=16, vllm=False, lr=2e-5),
    "a100":   dict(model="Qwen/Qwen3-1.7B", group=8,  batch=16, max_completion=2048, steps=200, lora=32, vllm=True,  lr=1e-5),
    "h100":   dict(model="Qwen/Qwen3-4B",   group=8,  batch=32, max_completion=3072, steps=300, lora=64, vllm=True,  lr=1e-5),
    "8xh100": dict(model="Qwen/Qwen3-8B",   group=16, batch=16, max_completion=4096, steps=400, lora=64, vllm=True,  lr=5e-6),
}
USER_PROMPT = "Plan this trip with the booking tools."


def build_dataset(first_seed: int, n: int, task_type: str | None = None):
    from datasets import Dataset
    rows = [{"prompt": [{"role": "system", "content": S.SYSTEM}, {"role": "user", "content": USER_PROMPT}],
             "seed": s, **({"task_type": task_type} if task_type else {})} for s in range(first_seed, first_seed + n)]
    return Dataset.from_list(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", default="t4", choices=sorted(PRESETS))
    ap.add_argument("--model")
    ap.add_argument("--steps", type=int)
    ap.add_argument("--group", type=int, help="rollouts per task (GRPO's G)")
    ap.add_argument("--batch", type=int, help="rollouts per device per step (a multiple of --group)")
    ap.add_argument("--max-completion", type=int)
    ap.add_argument("--max-turns", type=int, default=8, help="tool-calling rounds per episode")
    ap.add_argument("--lora", type=int, help="LoRA rank; 0 = full fine-tuning")
    ap.add_argument("--lr", type=float)
    ap.add_argument("--loss-type", default="dapo", help="grpo, dapo, dr_grpo, bnpo, cispo, sapo, ...")
    ap.add_argument("--epsilon-high", type=float, default=0.28, help="clip-higher (DAPO); = 0.2 for plain PPO clip")
    ap.add_argument("--beta", type=float, default=0.0, help="KL to the reference model (0 = none, as in DAPO / Nemotron)")
    ap.add_argument("--sequence-ratio", action="store_true", help="GSPO: one importance ratio per answer")
    ap.add_argument("--task-type", choices=S.TASK_TYPES, help="train on one task type only")
    ap.add_argument("--train-seeds", type=int, default=2000, help="tasks in the training set")
    ap.add_argument("--first-seed", type=int, default=10_000, help="training seeds start here; evaluation uses 0..999")
    ap.add_argument("--vllm", dest="vllm", action="store_true", default=None)
    ap.add_argument("--no-vllm", dest="vllm", action="store_false")
    ap.add_argument("--out", default="stays-grpo")
    ap.add_argument("--cpu", action="store_true", help="smoke test on CPU")
    a = ap.parse_args(argv)
    p = dict(PRESETS[a.preset])
    for k in ("model", "steps", "group", "batch", "max_completion", "lora", "lr", "vllm"):
        if getattr(a, k) is not None:
            p[k] = getattr(a, k)
    if p["batch"] % p["group"]:
        p["batch"] = p["group"] * max(1, p["batch"] // p["group"])

    import torch
    from trl import GRPOConfig, GRPOTrainer
    bf16 = (not a.cpu) and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    fp16 = (not a.cpu) and torch.cuda.is_available() and not bf16
    cfg = GRPOConfig(
        output_dir=a.out, max_steps=p["steps"], learning_rate=p["lr"],
        per_device_train_batch_size=p["batch"], num_generations=p["group"],
        max_completion_length=p["max_completion"], max_tool_calling_iterations=a.max_turns,
        loss_type=a.loss_type, epsilon=0.2, epsilon_high=a.epsilon_high, beta=a.beta,
        importance_sampling_level="sequence" if a.sequence_ratio else "token",
        mask_truncated_completions=True,                 # overlong filtering (DAPO, Nemotron)
        temperature=1.0, use_vllm=bool(p["vllm"]) and not a.cpu, vllm_mode="colocate",
        vllm_gpu_memory_utilization=0.35, gradient_checkpointing=not a.cpu,
        bf16=bf16, fp16=fp16, use_cpu=a.cpu, logging_steps=1, log_completions=False,
        save_strategy="steps", save_steps=max(10, p["steps"] // 4), save_total_limit=1, report_to="none",
        chat_template_kwargs={"enable_thinking": False},
    )
    peft_config = None
    if p["lora"]:
        from peft import LoraConfig
        peft_config = LoraConfig(r=p["lora"], lora_alpha=2 * p["lora"], target_modules="all-linear", task_type="CAUSAL_LM")
    trainer = GRPOTrainer(model=p["model"], args=cfg, train_dataset=build_dataset(a.first_seed, a.train_seeds, a.task_type),
                          environment_factory=S.StaysEnv, peft_config=peft_config)
    print(f"training {p['model']} · preset {a.preset} · G={p['group']} · {p['steps']} steps · loss {a.loss_type}")
    last = None
    if Path(a.out).is_dir():
        ckpts = sorted(Path(a.out).glob("checkpoint-*"), key=lambda x: int(x.name.split("-")[1]))
        last = str(ckpts[-1]) if ckpts else None
    trainer.train(resume_from_checkpoint=last)       # resumes after a free session ends
    if trainer.accelerator.is_main_process:
        trainer.save_model(str(Path(a.out) / "final"))
        Path(a.out, "metrics.json").write_text(json.dumps({"preset": a.preset, **p, "loss_type": a.loss_type,
                                                           "log": trainer.state.log_history}, indent=1))
        rewards = [r["reward"] for r in trainer.state.log_history if "reward" in r]
        if rewards:
            k = max(1, len(rewards) // 5)
            print(f"mean reward: first {k} steps {sum(rewards[:k]) / k:.3f} → last {k} steps {sum(rewards[-k:]) / k:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

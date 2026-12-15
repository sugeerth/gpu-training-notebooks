"""Cells of Agent_Lightning_Stays_GPU.ipynb (built by tools/make_rl_notebooks.py)."""

TITLE = "Agent_Lightning_Stays_GPU"
GPU = True
REPO = "https://github.com/sugeerth/gpu-training-notebooks"

CELLS = [
    ("markdown", r"""# Train an agent with Agent Lightning: the hotel-and-Airbnb booker, on a free GPU

[Agent Lightning](https://github.com/microsoft/agent-lightning) (Microsoft, MIT) trains **agents** with RL without
rewriting them. The agent stays ordinary code that calls an OpenAI-style API. Agent Lightning sits in the middle as a
gateway, records every model call together with the exact token ids the model produced, and hands those
trajectories plus the reward to [verl](https://github.com/volcengine/verl) for a GRPO update.

```
 ┌ dataset row ───────────┐ enqueue  ┌ agl-server: gateway + store ───┐  OpenAI API   ┌ vLLM: the policy ┐
 │ {"seed": 1234,         │────────► │ rollout r17  queued → running  │ ◄───────────► │ on the GPU       │
 │  "task_type": "rebook"}│          │ records every call + token ids │   token ids   └────────▲─────────┘
 └────────────────────────┘          └──────────────┬─────────────────┘                        │ new weights
                     agl-controller starts one      │ StaysAgent: search → quote → book …      │
                     process per task (env vars)    ▼ reward event (the verifier's score)       │
                                       verl: stitch turns into one sequence → GRPO advantages → FSDP update
```

The agent is the **same tool loop** as in the TRL notebook
([RL_Agent_Stays_Environment](RL_Agent_Stays_Environment.ipynb)): search hotels and Airbnbs, quote, book, and get
scored by a verifier that checks the booking really was the cheapest total. Here, nothing in the agent knows it is
being trained.

**GPU only.** Agent Lightning's own examples use an A100 80 GB. This notebook adapts the stack to a **free Colab
or Kaggle T4**: fp16 vLLM, fp32 training with SDPA attention (no flash-attn: it does not support the T4), Qwen3-0.6B,
and weights and optimizer state parked in CPU RAM between updates. On an A100/L4/H100 it switches to bf16,
flash-attn and Qwen3-1.7B. The first cell stops if no GPU is attached.

| § | What happens | Time on a T4 (estimate) |
|---|---|---|
| 1 | Check the GPU, pick the preset | seconds |
| 2 | Install the pinned stack (vLLM, verl, Agent Lightning) | ~6-10 min |
| 3 | The agent, and a wiring test of the whole loop with a scripted model | ~1 min |
| 4 | Train: baseline eval, GRPO steps, eval every 10 steps | ~1.5-2.5 h for 30 steps |
| 5 | Plots: reward per step, before vs after on held-out tasks | seconds |
| 6 | Troubleshooting, and what to change on a bigger GPU | |"""),
    ("code", r"""#@title 1 · GPU check and settings { display-mode: "form" }
STEPS = 30          # @param {type:"integer"}
PRESET = "auto"     # @param ["auto", "t4", "ampere"]
MODEL = ""          # @param ["", "Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B"] {allow-input: true}

import subprocess, sys
try:
    gpus = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader"],
                          capture_output=True, text=True, check=True).stdout.strip().splitlines()
except (FileNotFoundError, subprocess.CalledProcessError):
    gpus = []
if not gpus:
    raise SystemExit("No GPU. This notebook trains on a GPU only: Runtime → Change runtime type → T4 GPU, then rerun.")
for g in gpus:
    print("GPU:", g)
cap = float(gpus[0].split(",")[-1])
if PRESET == "auto":
    PRESET = "ampere" if cap >= 8.0 else "t4"
ARGS = f"--preset {PRESET} --steps {STEPS}" + (f" --model {MODEL}" if MODEL else "")
print(f"preset: {PRESET} (compute capability {cap})  →  {ARGS}")"""),
    ("markdown", r"""## 2 · Install

The versions are pinned together: Agent Lightning's `setup_verl.sh` pairs `verl==0.7.1` with `vllm==0.12.0` on
CUDA 12.9 wheels. We skip its flash-attn source build (an hour of compiling, and unusable on a T4); the Ampere
preset installs a prebuilt flash-attn wheel if one matches, and falls back to SDPA if not. Torch is only imported
inside the training processes, so no runtime restart is needed."""),
    ("code", r"""%%bash -s "$PRESET"
set -e
[ -d gpu-training-notebooks ] || git clone -q --depth 1 """ + REPO + r""" gpu-training-notebooks
pip install -q uv
uv pip install --system -q "vllm==0.12.0" "verl==0.7.1" "agentlightning==1.0.4" \
    --torch-backend=cu129 --extra-index-url https://wheels.vllm.ai/0.12.0/cu129 \
    --extra-index-url https://download.pytorch.org/whl/cu129 --index-strategy unsafe-best-match
if [ "$1" = "ampere" ]; then uv pip install --system -q flash-attn --no-build-isolation 2>/dev/null || echo "no flash-attn wheel: using SDPA"; fi
python -c "import vllm, verl, agentlightning, torch; print('vllm', vllm.__version__, '· verl', verl.__version__, '· torch', torch.__version__, '· cuda', torch.cuda.is_available())" """),
    ("markdown", r"""## 3 · The agent, and a test of the whole loop before spending GPU time

The whole Agent Lightning contract is three environment variables the controller sets for each task process:
`AGL_OPENAI_BASE_URL` (the gateway in front of vLLM), `AGL_EVENT_URL` (where the reward goes) and the task fields
from the dataset row (`STAYS_SEED`, `STAYS_TASK_TYPE`, `STAYS_MAX_TOKENS`, mapped by `env_map`).

One detail matters for training: the agent sends back the assistant turn **as the model wrote it**, tool calls
included as `<tool_call>` text. Then each turn's prompt starts with exactly the tokens of the previous turn, and
Agent Lightning can stitch a 6-turn episode into one training sequence. Tool outputs inside that sequence are
masked out of the loss: the model is only graded on what it wrote."""),
    ("code", r"""%cd gpu-training-notebooks
!sed -n '/^def raw_text/,$p' scripts/agl_stays_agent.py"""),
    ("markdown", r"""The wiring test starts the real `agl-server` and `agl-controller` with a scripted stand-in for vLLM that replays
a perfect agent on even seeds and gives up on odd ones. It checks that every turn reaches the gateway in train mode,
that the reward Agent Lightning stores equals the environment's, and that the hooks file logs each rollout."""),
    ("code", r"""!python tools/test_agl_stays.py"""),
    ("markdown", r"""## 4 · Train

`scripts/run_stays_agl.sh` starts Ray, `agl-server` and `agl-controller`, then the verl trainer, which:

1. scores the untrained model on 32 held-out tasks (seeds 0-31, never trained on);
2. each step enqueues 8 tasks × 4 rollouts; vLLM serves the agents through the gateway;
3. turns the recorded trajectories into GRPO groups (advantage = reward − the group's mean), updates the weights
   with a clipped policy gradient (clip 0.2 / 0.28, no KL), and pushes them to vLLM;
4. re-scores the held-out tasks every 10 steps.

**T4 memory plan (16 GB):** vLLM gets 35% for weights and KV cache and is put to sleep during the update; the
trainable copy is fp32 (2.4 GB) plus gradients, with the Adam state in CPU RAM. If you hit out-of-memory, see §6.
Output is filtered to the per-step lines; the full log is in `train.log`."""),
    ("code", r"""!rm -f agl_stays_rollouts.jsonl
!bash scripts/run_stays_agl.sh {ARGS} 2>&1 | tee train.log | grep --line-buffered -E "^\{|step:[0-9]+ |val-core|Error|error:|Traceback|OutOfMemory" | cut -c1-400"""),
    ("markdown", r"""## 5 · What changed

Every finished rollout is a line in `agl_stays_rollouts.jsonl` (written by `scripts/agl_stays_hooks.py`). Training
rollouts arrive in step-sized batches; validation rollouts arrive in blocks of 32: the first block is the untrained
model, the last block the trained one, on the same held-out tasks."""),
    ("code", r"""import json, collections
import matplotlib.pyplot as plt

PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600"]
rows = [json.loads(l) for l in open("agl_stays_rollouts.jsonl")]
train = [r for r in rows if r.get("train") and not r.get("failed")]
val = [r for r in rows if not r.get("train") and not r.get("failed")]
per_step = 8 * 4 if PRESET == "t4" else 16 * 8
steps = [train[i:i + per_step] for i in range(0, len(train), per_step)]
blocks = [val[i:i + 32] for i in range(0, len(val), 32)]
mean = lambda xs: sum(xs) / max(1, len(xs))
print(f"{len(train)} training rollouts in {len(steps)} steps · {len(val)} validation rollouts · "
      f"{sum(r.get('failed', False) for r in rows)} failed")

fig, ax = plt.subplots(1, 2, figsize=(13, 4))
ax[0].plot(range(1, len(steps) + 1), [mean([r["reward"] for r in s]) for s in steps], color=PALETTE[0], lw=2, marker="o", ms=4)
ax[0].set(xlabel="training step", ylabel="mean reward (training rollouts)", ylim=(0, 1.02),
          title="Reward during training")
if len(blocks) >= 2:
    types = sorted({r["type"] for r in val})
    before = [mean([r["reward"] for r in blocks[0] if r["type"] == t]) for t in types]
    after = [mean([r["reward"] for r in blocks[-1] if r["type"] == t]) for t in types]
    x = range(len(types))
    ax[1].bar([i - 0.2 for i in x], before, 0.38, color=PALETTE[1], label="before training")
    ax[1].bar([i + 0.2 for i in x], after, 0.38, color=PALETTE[0], label="after training")
    for i in x:
        ax[1].text(i - 0.2, before[i] + 0.02, f"{before[i]:.2f}", ha="center", fontsize=9)
        ax[1].text(i + 0.2, after[i] + 0.02, f"{after[i]:.2f}", ha="center", fontsize=9)
    ax[1].set_xticks(list(x), types)
    ax[1].set(ylim=(0, 1.1), ylabel="mean reward, 32 held-out tasks", title="Before vs after, by task type")
    ax[1].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
for a in ax:
    a.spines[["top", "right"]].set_visible(False); a.grid(axis="y", alpha=0.3)
plt.tight_layout(); plt.show()

summary = {"preset": PRESET, "steps": len(steps),
           "val_reward": [round(mean([r["reward"] for r in b]), 3) for b in blocks],
           "val_solved": [round(mean([r["solved"] for r in b]), 3) for b in blocks],
           "train_reward_per_step": [round(mean([r["reward"] for r in s]), 3) for s in steps],
           "turns_per_episode": round(mean([r["turns"] for r in train]), 2)}
json.dump(summary, open("agl_stays_results.json", "w"), indent=1)
print(json.dumps(summary, indent=1))"""),
    ("markdown", r"""**Reading it.** For scale: the environment's shortcut agent, which books the first search result that fits (the
"looks cheapest" trap), scores about 0.48; a careful agent that quotes before booking scores 1.0. What RL has to
discover is *quote before booking*. 30 steps on a T4 is a short run, so treat the curve as a direction, not a final score: the training curve
is noisy because each step is only 8 tasks, which is why the held-out before/after on the same 32 tasks is the
number to trust.

## 6 · Troubleshooting and bigger GPUs

| Symptom | Fix (append to `ARGS`, e.g. `ARGS += " actor_rollout_ref.rollout.gpu_memory_utilization=0.3"`) |
|---|---|
| CUDA out of memory in vLLM | `actor_rollout_ref.rollout.gpu_memory_utilization=0.3` |
| out of memory in the update | `data.max_response_length=2048 agentlightning.trace_aggregator.trajectory_max_response_length=2048` |
| vLLM: no attention backend for this GPU | rerun with `VLLM_ATTENTION_BACKEND=TRITON_ATTN` in front of `bash` |
| Colab RAM (12 GB) exhausted | `--steps 20` and `actor_rollout_ref.actor.fsdp_config.optimizer_offload=False` (Adam then lives on the GPU) |
| rollouts time out | check `agl_logs/agl-controller.log`; `agentlightning.rollout_timeout_seconds=900` |

On an **A100 / L4 / H100** the `ampere` preset uses bf16, flash-attn, Qwen3-1.7B, 16 tasks × 8 rollouts per step
and 60 steps. Agent Lightning also scales the other way the TRL notebook can't: the controller can launch each agent
as a Kubernetes Job (`runner_type=k8s`), so the agent can be any program in any container, as long as it talks to
`AGL_OPENAI_BASE_URL`."""),
]

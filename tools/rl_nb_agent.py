"""Cells of RL_Agent_Stays_Environment.ipynb (built by tools/make_rl_notebooks.py)."""

TITLE = "RL_Agent_Stays_Environment"
ARENA = "https://sugeerth.github.io/gpu-training-notebooks/demo/stays-arena.html"

CELLS = [
    ("markdown", r"""# Train an agent that books the cheapest hotel or Airbnb, with RL

A small LLM gets booking tools, a city full of hotels and Airbnbs, and a brief like *"the cheapest stay in Lisbon
with a kitchen, 3 nights from Jun 11, 2 guests."* It learns by trial and error (GRPO) against a **verifier** that
checks the booking it made.

```
 ┌──────────────────────────── THE MACHINERY ─────────────────────────────────────────────────────────────┐
 │                                                                                                        │
 │  ENVIRONMENT  stays_env.py          ROLLOUTS                       TRAINER  (TRL GRPOTrainer)          │
 │  ┌──────────────────────────┐       ┌───────────────────────┐     ┌─────────────────────────────────┐  │
 │  │ seed ─► city, ~14 stays, │       │ policy LLM            │     │ G rollouts per task             │  │
 │  │ fees, calendar, a brief  │◄─────►│  ⇄ search_stays       │────►│ rewards ─► advantages (group)   │  │
 │  │                          │ tools │  ⇄ get_details        │     │ clipped policy gradient (DAPO)  │  │
 │  │ VERIFIER (code):         │       │  ⇄ get_quote          │     │ LoRA update ─► better policy    │──┐
 │  │  cheapest total? dates?  │       │  ⇄ book_stay / cancel │     └─────────────────────────────────┘  ││
 │  │  no double booking?      │──────►│ reward = verify(state)│                                          ││
 │  └──────────────────────────┘       └───────────────────────┘                                          ││
 │                                                                                                        ││
 │  DEPLOY: Gradio app (public link) · trajectories ─► the Stays Arena web page ◄─────────────────────────┘│
 └────────────────────────────────────────────────────────────────────────────────────────────────────────┘
```

**Why this task is good for RL.** Search shows only the nightly rate. The real total adds an Airbnb's cleaning and
service fees, a hotel's resort fee and weekend surcharge, and the city tax, and you only see them in a quote. So the
listing that *looks* cheapest is often not the cheapest. The shortcut "book the first search result" scores
about 0.49; a careful agent that quotes before booking scores 1.0. The gap is what RL has to learn.

Runs on a **free Colab or Kaggle T4** (about 40 minutes for 60 steps). The same notebook scales to A100, H100 and
8×H100: pick `HARDWARE` below.

| § | What happens |
|---|---|
| 1 | Settings, install, the environment code |
| 2 | Look at a world: why the cheapest-looking stay isn't the cheapest |
| 3 | Reference agents and reward design (reward hacking tests) |
| 4 | Baseline: the untrained model, scored by the verifier |
| 5 | GRPO training |
| 6 | After training: the same tasks, side by side, plus one GRPO group |
| 7 | Deploy: a live agent app + replay in the [Stays Arena](""" + ARENA + r""") |
| 8 | Scaling up: A100 → H100 → 8×H100 |"""),
    ("code", r"""#@title 1 · Settings { display-mode: "form" }
HARDWARE = "t4"  # @param ["t4", "a100", "h100", "8xh100"]
MODEL = ""  # @param ["", "Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B", "Qwen/Qwen3-4B", "Qwen/Qwen3-8B", "Qwen/Qwen3.5-0.8B"] {allow-input: true}
LOSS_TYPE = "dapo"  # @param ["dapo", "grpo", "dr_grpo", "cispo", "sapo", "bnpo"]
STEPS = 0  # @param {type:"integer"}
EVAL_TASKS = 24  # @param {type:"integer"}
MAX_TURNS = 8  # @param {type:"integer"}
TASK_TYPE = ""  # @param ["", "cheapest", "quote", "rebook", "budget"]
OUT = "stays-grpo"  # @param {type:"string"}
# Empty MODEL / 0 STEPS = the preset's choice (see train_stays_grpo.PRESETS, printed below).
# TASK_TYPE "" = all four task types. Evaluation uses seeds 0..EVAL_TASKS-1; training uses seeds from 10,000 up,
# so the model is never scored on a task it trained on."""),
    ("code", r"""%pip install -q -U "trl>=1.20" "peft>=0.17" datasets accelerate gradio pandas matplotlib
# A100 / H100 presets use vLLM for rollouts (much faster):  %pip install -q vllm"""),
    ("markdown", "The environment (`scripts/stays_env.py` in the repo) and the training script "
                 "(`scripts/train_stays_grpo.py`), written out so this notebook is self-contained:"),
    ("code", "%%writefile stays_env.py\n{STAYS_ENV}"),
    ("code", "%%writefile train_stays_grpo.py\n{TRAIN_SCRIPT}"),
    ("code", r"""import json, random, importlib, collections
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import stays_env as S, train_stays_grpo as T
importlib.reload(S); importlib.reload(T)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25})
P = dict(T.PRESETS[HARDWARE]); P["model"] = MODEL or P["model"]; P["steps"] = STEPS or P["steps"]
print("preset:", HARDWARE, P)
env = S.StaysEnv()
print(env.reset(seed=2))"""),
    ("markdown", r"""## 2 · One world, and the trap in it

Each dot is a listing that fits the brief and is free on those dates. On the x-axis is what search shows (the
nightly rate). On the y-axis is what you actually pay. If the two agreed, the dots would sit on a line in order. They
don't, and that is the whole game."""),
    ("code", r"""def world_frame(w):
    b = next(c for c in w["checks"] if c["kind"] == "booked")
    brief = next((c["c"] for c in w["checks"] if c["kind"] == "fits"), {})
    rows = []
    for L in w["listings"]:
        why = S.unavailable(L, b["day"], b["nights"], b["guests"])
        q = S.quote_cents(L, b["day"], b["nights"], w["tax"]) if not why else None
        rows.append({"id": L["id"], "type": L["type"], "name": L["name"], "nightly $": L["nightly"],
                     "total $": q["total"] / 100 if q else None, "fees $": (q["total"] - q["rooms"]) / 100 if q else None,
                     "rating": L["rating"] / 10, "fits brief": S.fits(L, {k: v for k, v in brief.items() if k != "max_total"}),
                     "available": why is None, "why not": why or ""})
    return pd.DataFrame(rows), b

w = S.make_world(2)          # a task where the lowest nightly rate is the wrong pick
df, b = world_frame(w)
print(w["goal"])
ok = df[df.available & df["fits brief"]]
greedy_pick = ok.sort_values(["nightly $", "id"]).iloc[0]
fig, ax = plt.subplots(figsize=(9, 4.6))
for typ, mk in [("hotel", "s"), ("airbnb", "o")]:
    d = ok[ok.type == typ]
    ax.scatter(d["nightly $"], d["total $"], marker=mk, s=70, label=typ, alpha=.85)
    for _, r in d.iterrows():
        ax.annotate(r["id"], (r["nightly $"], r["total $"]), xytext=(4, 4), textcoords="offset points", fontsize=8)
best = ok[ok.id == b["listing"]].iloc[0]
ax.scatter([greedy_pick["nightly $"]], [greedy_pick["total $"]], s=330, facecolors="none", edgecolors="#e76f51", lw=2, label="lowest nightly rate")
ax.scatter([best["nightly $"]], [best["total $"]], s=330, facecolors="none", edgecolors="#2a9d8f", lw=2.5, label="cheapest total (correct)")
ax.set_xlabel("nightly rate shown in search ($)"); ax.set_ylabel("total with fees and tax ($)"); ax.legend(fontsize=8)
ax.set_title("What you see vs what you pay"); plt.show()
df.sort_values("total $")"""),
    ("markdown", r"""## 3 · Reference agents, and making the reward hard to hack

Before training anything, check the reward with agents whose behaviour you know:

* **oracle**: quotes before booking and solves everything. This proves every task is solvable.
* **greedy**: books the first search result that fits the brief. This is the shortcut.
* **do nothing**: must score 0, or RL will learn to do nothing.
* **book everything**: books every listing and so always hits the right one. A *guard* check (at most one active
  booking, no non-refundable money lost) cuts its reward to 0.2×.

The first version of an email environment written for this project paid 0.42 for doing nothing. RL finds free reward
faster than you do, so **test the reward first**."""),
    ("code", r"""def book_everything(env):
    w = env.initial; c = next((c for c in w["checks"] if c["kind"] in ("booked", "fits")), None)
    if c is None: return env.submit_answer("$500")
    for L in w["listings"]: env.book_stay(L["id"], S.day_name(c["day"]), c["nights"], c["guests"])

agents = {"oracle": S.oracle, "greedy (lowest nightly)": S.greedy, "book everything": book_everything, "do nothing": lambda e: None}
res = collections.defaultdict(dict)
for name, agent in agents.items():
    by = collections.defaultdict(list)
    for s in range(400):
        e = S.StaysEnv(); e.reset(seed=s); agent(e); by[e.initial["type"]].append(e.get_reward())
    for t, v in by.items(): res[name][t] = np.mean(v)
ref = pd.DataFrame(res).T[S.TASK_TYPES]
ax = ref.plot.bar(figsize=(10, 3.6), rot=0, width=.8); ax.set_ylabel("mean reward"); ax.set_title("Reward by task type, 400 tasks"); plt.show()
ref.round(2)"""),
    ("markdown", r"""## 4 · Baseline: the untrained model

The model sees the system prompt, the tools (as JSON schemas generated from the Python signatures and docstrings) and
the task. Each turn it may call tools; results go back into the conversation. The verifier scores the final state.

This uses plain `transformers` generation, which is slow but simple. During training, TRL runs the same loop for you,
in batches, with vLLM on the bigger presets."""),
    ("code", r"""import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16 if torch.cuda.is_available() else torch.float32
tok = AutoTokenizer.from_pretrained(P["model"])
model = AutoModelForCausalLM.from_pretrained(P["model"], dtype=dtype, device_map="auto" if torch.cuda.is_available() else None).eval()

def make_generate(model, temperature=0.7, max_new_tokens=384):
    def generate(messages, tools):
        ids = tok.apply_chat_template(messages, tools=tools, add_generation_prompt=True, return_tensors="pt",
                                      return_dict=True, enable_thinking=False).to(model.device)
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=True, temperature=temperature, top_p=0.95)
        return tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)
    return generate

def evaluate(generate, n=EVAL_TASKS, label=""):
    eps = []
    for s in range(n):
        if TASK_TYPE and S.make_world(s)["type"] != TASK_TYPE:
            continue
        eps.append(S.run_episode(generate, seed=s, max_turns=MAX_TURNS))
        r = eps[-1]
        print(f"{label} seed {s:3d} {r['type']:8s} reward {r['reward']:.2f}  tools: {' → '.join(t['tool'] for t in r['trace'])[:110]}")
    return eps

def show(ep):
    print("TASK:", ep["goal"])
    for t in ep["trace"]:
        print(f"\n▶ {t['tool']}({', '.join(f'{k}={v!r}' for k, v in t['args'].items())})\n{t['result'][:600]}")
    print("\nFINAL:", ep["final"][:300])
    for c in ep["checks"]:
        print(("✅" if c["ok"] else "❌"), c["why"])
    print("reward", ep["reward"])

torch.manual_seed(0)
before = evaluate(make_generate(model), label="base")
print(f"\nbase model: mean reward {np.mean([e['reward'] for e in before]):.2f}, solved {sum(e['solved'] for e in before)}/{len(before)}")
show(max(before, key=lambda e: (e["reward"], len(e["trace"]))))"""),
    ("markdown", r"""## 5 · GRPO training

`train_stays_grpo.py` hands the environment class to TRL:

```python
GRPOTrainer(model=..., args=GRPOConfig(loss_type="dapo", epsilon_high=0.28, num_generations=G,
            max_tool_calling_iterations=8, mask_truncated_completions=True, ...),
            train_dataset=rows_of_seeds, environment_factory=StaysEnv, peft_config=LoraConfig(...))
```

For every prompt TRL creates `G` fresh environments: `reset(seed=...)` builds the world and its text is appended to
the prompt. The model's tool calls run against the environment's public methods, and `get_reward()` scores each
rollout. Tool outputs are masked from the loss, so the model is trained only on the tokens it wrote.

Watch `reward` rise and `frac_reward_zero_std` fall. A step where all `G` rollouts got the same reward teaches
nothing. The run checkpoints and resumes, so a free session that ends can continue later with the same `OUT`."""),
    ("code", r"""del model; torch.cuda.empty_cache() if torch.cuda.is_available() else None     # free the GPU for training
n_gpu = max(1, torch.cuda.device_count())
args = (f"--preset {HARDWARE} --model {P['model']} --steps {P['steps']} --loss-type {LOSS_TYPE} --max-turns {MAX_TURNS} "
        f"--out {OUT}" + (f" --task-type {TASK_TYPE}" if TASK_TYPE else ""))
print(f"launching on {n_gpu} GPU(s): {args}")
!accelerate launch --num_processes {n_gpu} train_stays_grpo.py {args}"""),
    ("code", r"""m = json.load(open(f"{OUT}/metrics.json"))
log = [r for r in m["log"] if "reward" in r]
st = [r["step"] if "step" in r else i + 1 for i, r in enumerate(log)]
k = max(1, len(log) // 15)
sm = lambda x: np.convolve(x, np.ones(k) / k, mode="valid")
fig, axes = plt.subplots(1, 4, figsize=(18, 3.6))
for ax, key, t in zip(axes, ["reward", "frac_reward_zero_std", "tools/call_frequency", "completions/mean_length"],
                      ["reward (verifier)", "groups that taught nothing", "tool calls per rollout", "completion length"]):
    v = [r.get(key, np.nan) for r in log]
    ax.plot(v, alpha=.3, color="#264653"); ax.plot(range(k - 1, len(v)), sm(v), color="#e76f51", lw=2)
    ax.set_title(t); ax.set_xlabel("step")
plt.tight_layout(); plt.show()"""),
    ("markdown", "## 6 · After training: same tasks, same verifier"),
    ("code", r"""from peft import PeftModel
base_model = AutoModelForCausalLM.from_pretrained(P["model"], dtype=dtype, device_map="auto" if torch.cuda.is_available() else None)
trained = PeftModel.from_pretrained(base_model, f"{OUT}/final").eval() if P["lora"] else AutoModelForCausalLM.from_pretrained(f"{OUT}/final", dtype=dtype, device_map="auto")
torch.manual_seed(0)
after = evaluate(make_generate(trained), label="trained")

def by_type(eps):
    d = collections.defaultdict(list)
    for e in eps: d[e["type"]].append(e["reward"])
    return {t: np.mean(v) for t, v in d.items()}
cmp_ = pd.DataFrame({"base model": by_type(before), "after GRPO": by_type(after),
                     "greedy shortcut": ref.loc["greedy (lowest nightly)"].to_dict(), "oracle": ref.loc["oracle"].to_dict()}).T
ax = cmp_.plot.bar(figsize=(10, 3.8), rot=0, width=.8); ax.set_ylabel("mean reward"); ax.set_title(f"{P['model']}: before vs after GRPO"); plt.show()
print(f"mean reward {np.mean([e['reward'] for e in before]):.2f} → {np.mean([e['reward'] for e in after]):.2f}; "
      f"solved {sum(e['solved'] for e in before)} → {sum(e['solved'] for e in after)} of {len(after)}")
cmp_.round(2)"""),
    ("markdown", r"""### What GRPO sees: one group

GRPO samples `G` rollouts of one task and gives each a z-scored advantage. Rollouts that beat their siblings get
pushed up, and the rest get pushed down. Here is one group from the trained model, with the tool sequence each
rollout chose."""),
    ("code", r"""G, seed = P["group"], 2
gen = make_generate(trained, temperature=1.0)
group = [S.run_episode(gen, seed=seed, max_turns=MAX_TURNS) for _ in range(G)]
R = np.array([g["reward"] for g in group]); A = (R - R.mean()) / (R.std() + 1e-4)
print(group[0]["goal"])
pd.DataFrame({"reward": R, "advantage": A.round(2), "tools": [" → ".join(t["tool"] for t in g["trace"]) for g in group]})"""),
    ("markdown", r"""## 7 · Deploy

**A live agent.** The app below runs the trained model against any task seed and streams every tool call, then the
verifier's checks. `share=True` gives a public `*.gradio.live` link that lasts 72 hours, enough to send to someone.
To keep the app up permanently, copy this cell into a free Hugging Face Space (CPU basic with a 0.6B model works) and
push your adapter with `trained.push_to_hub("you/stays-agent")` from your own account.

**Replay in the browser.** The [Stays Arena](""" + ARENA + r""") replays rollouts on the same worlds with the same
tools and verifier, in JavaScript. Save your trajectories below and drop the file on the page."""),
    ("code", r"""import gradio as gr

def run_agent(seed, temperature):
    env = S.StaysEnv(); task = env.reset(seed=int(seed))
    messages = [{"role": "system", "content": S.SYSTEM}, {"role": "user", "content": task}]
    tools = [getattr(env, t) for t in S.TOOLS]
    gen = make_generate(trained, temperature=float(temperature))
    log = f"### {task}\n"
    yield log
    for _ in range(MAX_TURNS):
        text = gen(messages, tools)
        calls = S.parse_tool_calls(text)
        messages.append({"role": "assistant", "content": S.TOOL_CALL.sub("", text).strip(),
                         **({"tool_calls": [{"type": "function", "function": {"name": c["name"] or "?", "arguments": c["arguments"]}} for c in calls]} if calls else {})})
        if not calls:
            log += f"\n**Agent:** {messages[-1]['content']}\n"; yield log; break
        for c in calls:
            out = S.call_tool(env, c)
            messages.append({"role": "tool", "name": c["name"] or "?", "content": out})
            log += f"\n**▶ {c['name']}** `{json.dumps(c['arguments'])}`\n```\n{out[:800]}\n```\n"; yield log
    checks = S.verify(env.initial, env.state)
    log += "\n### Verifier\n" + "\n".join(("✅ " if c["ok"] else "❌ ") + c["why"] for c in checks)
    log += f"\n\n**reward {S.score(checks):.2f}**"
    yield log

demo = gr.Interface(run_agent, [gr.Number(value=7, label="task seed (0-999 are evaluation tasks)", precision=0),
                                gr.Slider(0.1, 1.2, value=0.7, label="temperature")],
                    gr.Markdown(), title="Stays agent: cheapest hotel or Airbnb, trained with GRPO",
                    description="Every listing is fictional. The agent uses tools; a code verifier scores the booking.")
demo.queue().launch(share=True, debug=False)"""),
    ("code", r"""out = {"model": P["model"] + " + GRPO (" + LOSS_TYPE + ", " + str(P["steps"]) + " steps)", "base_model": P["model"],
       "before": before, "after": after}
json.dump(out, open("stays-rollouts.json", "w"))
print("saved stays-rollouts.json: open the Stays Arena and drop this file on it")
try:
    from google.colab import files; files.download("stays-rollouts.json")
except ImportError:
    pass"""),
    ("markdown", r"""## 8 · Scaling up

| `HARDWARE` | Model | G | Rollouts / step | Max completion | Rollout engine | Steps | Rough wall-clock |
|---|---|---|---|---|---|---|---|
| `t4` (free) | Qwen3-0.6B, LoRA 16 | 4 | 4 | 1 024 | transformers | 60 | ~40 min |
| `a100` | Qwen3-1.7B, LoRA 32 | 8 | 16 | 2 048 | vLLM (colocate) | 200 | ~2 h |
| `h100` | Qwen3-4B, LoRA 64 | 8 | 32 | 3 072 | vLLM (colocate) | 300 | ~3 h |
| `8xh100` | Qwen3-8B, LoRA 64 | 16 | 16 / GPU = 128 | 4 096 | vLLM (colocate) | 400 | ~3 h |

The wall-clock times are estimates for planning, not measurements. The page
[Will it train?](https://sugeerth.github.io/gpu-training-notebooks/demo/will-it-train.html) predicts memory and the
rollout/train time split for any of these.

What changes as you scale:
1. **Rollouts dominate.** Agent RL is generation-bound: multi-turn, long contexts, waiting on tools. vLLM (or SGLang)
   with continuous batching is the first 5-10× speedup. At 8+ GPUs, split generation and training onto different
   GPUs (`vllm_mode="server"` with `trl vllm-serve`), and go asynchronous (`prime-rl`, `slime`, `verl`, `SkyRL`,
   NeMo RL), so rollouts for step *n+1* run while step *n* trains.
2. **Mismatch corrections matter.** Once rollouts come from vLLM, keep `vllm_importance_sampling_correction=True` (the
   TRL default) and watch the mismatch KL it logs.
3. **Harder tasks keep groups informative.** Once training reward passes ~0.8, most groups are all-correct and teach
   nothing. Add constraints, longer stays or multi-city trips, or filter out solved seeds (curriculum).
4. **More environments, one policy.** Nemotron 3 trains on several NeMo Gym environments at once, so skills transfer
   and the model doesn't over-fit one tool set. See **Nemotron_RL_Recipe**.

### References
- **Training:**
  - TRL `environment_factory`: https://huggingface.co/docs/trl/main/en/grpo_trainer
  - GRPO: 2402.03300
  - DAPO: 2503.14476
- **Agent benchmarks:**
  - τ²-bench: 2506.07982
  - WorkBench: 2405.00823
  - BFCL: gorilla.cs.berkeley.edu
- **Agent RL systems:**
  - ART·E (RL for an email agent): openpipe.ai
  - verifiers / prime-rl: github.com/PrimeIntellect-ai
  - NeMo Gym: github.com/NVIDIA-NeMo/Gym
  - OpenEnv: github.com/meta-pytorch/OpenEnv"""),
]

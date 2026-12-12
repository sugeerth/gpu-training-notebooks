"""Cells of Nemotron_RL_Recipe.ipynb (built by tools/make_rl_notebooks.py)."""

TITLE = "Nemotron_RL_Recipe"

CELLS = [
    ("markdown", r"""# The Nemotron RL recipe, rebuilt piece by piece, plus how to benchmark RL models

NVIDIA publishes unusually complete recipes for post-training its Nemotron models: the data, the environments
(NeMo Gym), the trainer (NeMo RL) and the hyper-parameters. This notebook:

1. lays out the **Nemotron 3 post-training pipeline** and what each stage is for;
2. **implements each RL trick** on the CPU toy from *RL_PostTraining_Explained* and measures what it does
   (leave-one-out baseline, clip-higher, token-level loss, masked importance sampling, overlong filtering, ProRL's
   reference resets);
3. runs a **real NVIDIA RL-trained model** (Nemotron-Research-Reasoning-Qwen-1.5B, trained with ProRL) against its
   base model on math benchmarks, on a free T4, with the pass@k metrics RL papers report;
4. opens NVIDIA's **workplace-assistant RL environment data** to show what an agentic RL task looks like at scale;
5. maps the recipe onto TRL, so it can train the Stays agent from *RL_Agent_Stays_Environment*.

```
 NEMOTRON 3 NANO POST-TRAINING  (tech report arXiv 2512.20848; details summarised, check the report for exact values)

  base ──► SFT ───────────► RLVR, many environments at once ────────► RLHF ─────────► DPO ──► release
          chat, reasoning    GRPO · 128 prompts × 16 rollouts          a generative     tool-call
          traces, tool use   leave-one-out baseline, no KL             reward model     hallucination
                             clip ε 0.2 / 0.28, token-level loss       (GenRM) judges   8.3% → 0.7%
                             masked importance sampling                 open-ended
                             overlong answers filtered                  answers
                             environments (NeMo Gym): math · code · science · instruction following ·
                                                      tool use (workplace assistant) · long context
                                    ▲
          ProRL (2505.24864): run RL MUCH longer; keep a KL anchor but RESET it to the current policy every
          few hundred steps, so the model keeps exploring without drifting into collapse. BroRL (2510.01180):
          scale rollouts per prompt (N) instead of steps.
```

The latest family is **Nemotron 3.5** (arXiv 2610.38095): Lightning-30B-A3B, Super-VL-120B-A12B, and the Bolt
models down to E2B. The RL recipe in this notebook follows the Nemotron 3 report, which documents it in the most
detail."""),
    ("code", r"""#@title Settings { display-mode: "form" }
TOY_STEPS = 120  # @param {type:"integer"}
TOY_SEEDS = 2  # @param {type:"integer"}
PRORL_STEPS = 300  # @param {type:"integer"}
RUN_REAL_MODELS = True  # @param {type:"boolean"}
NVIDIA_MODEL = "nvidia/Nemotron-Research-Reasoning-Qwen-1.5B"  # @param {type:"string"}
BASE_MODEL = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"  # @param {type:"string"}
BENCHMARK = "gsm8k"  # @param ["gsm8k", "math500", "aime24"]
N_PROBLEMS = 30  # @param {type:"integer"}
K_SAMPLES = 4  # @param {type:"integer"}
MAX_TOKENS = 3072  # @param {type:"integer"}
USE_VLLM = True  # @param {type:"boolean"}
# The real-model section needs a GPU (free T4 is enough: two 1.5B models in fp16). Everything else runs on CPU.
# Nemotron-Research-Reasoning-Qwen-1.5B is CC-BY-NC 4.0: fine for research and learning, not for commercial use."""),
    ("code", "%%writefile rl_zoo.py\n{RL_ZOO}"),
    ("markdown", r"""## 1 · The recipe as data

Every value below is a setting you can change and re-run. They are also exactly what you'd put in a TRL `GRPOConfig`
(section 5)."""),
    ("code", r"""NEMOTRON_RLVR = {
    "algorithm": "GRPO with a leave-one-out (RLOO) baseline",
    "prompts_per_step": 128, "rollouts_per_prompt": 16,        # 2,048 rollouts per step
    "clip_low": 0.2, "clip_high": 0.28,                          # DAPO's clip-higher
    "loss_aggregation": "token-level mean",                     # every token counts once, long answers aren't diluted
    "kl_beta": 0.0,                                              # no KL penalty in RLVR (ProRL adds one back)
    "importance_sampling": "masked (drop tokens whose vLLM/trainer ratio is extreme)",
    "overlong": "truncated answers are masked out of the loss",
    "learning_rate": 3e-6,
    "zero_variance_groups": "filtered",
}
PRORL = {"kl_beta": "small (e.g. 1e-4 at LLM scale)", "reference_reset": "every few hundred steps",
         "rollouts_per_prompt": 16, "v2": "REINFORCE++-baseline advantages, clip 0.2 / 0.27"}
import pandas as pd
pd.Series(NEMOTRON_RLVR).to_frame("Nemotron 3 RLVR")"""),
    ("markdown", r"""## 2 · Each trick on the toy

Same task as before: digits summing to a target, ~35k-parameter policy, about 30% success after SFT.
`"nemotron"` in `rl_zoo.py` combines leave-one-out advantages, clip 0.2/0.28, a token-level mean, masked importance
sampling, filtering of zero-variance groups and masking of truncated answers. Compare it with vanilla GRPO
(per-group std, symmetric clip, KL 0.04) and with DAPO."""),
    ("code", r"""import torch, numpy as np, matplotlib.pyplot as plt, time
import rl_zoo as Z
torch.set_num_threads(2)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25})
base = Z.sft_policy(); start = Z.evaluate(base)[0]
print(f"SFT start: {start:.0%}")

def curves(hs, key="eval"):
    s = [r["step"] for r in hs[0] if key in r]
    v = np.array([[r[key] for r in h if key in r] for h in hs])
    return np.r_[0, np.array(s) + 1], np.r_[start, v.mean(0)] if key == "eval" else v.mean(0)

runs = {}
for label, algo, kw in [("GRPO (vanilla)", "grpo", {}), ("DAPO", "dapo", {}), ("Nemotron RLVR", "nemotron", {}),
                        ("Nemotron, mismatched sampler", "nemotron", {"infer_temp": 1.3}),
                        ("GRPO, mismatched sampler", "grpo", {"infer_temp": 1.3})]:
    t = time.time()
    runs[label] = [Z.train_online(algo, base, steps=TOY_STEPS, seed=s, **kw)[1] for s in range(TOY_SEEDS)]
    print(f"{label:30s} {time.time() - t:.0f}s")
fig, axes = plt.subplots(1, 3, figsize=(17, 3.8))
for label, hs in runs.items():
    ls = "--" if "mismatch" in label else "-"
    axes[0].plot(*curves(hs), label=label, lw=2, ls=ls)
    s = [r["step"] for r in hs[0]]
    axes[1].plot(s, np.convolve(np.mean([[r.get("zero_std", np.nan) for r in h] for h in hs], 0), np.ones(9) / 9, "same"), ls=ls)
    axes[2].plot(s, np.convolve(np.mean([[r.get("entropy", np.nan) for r in h] for h in hs], 0), np.ones(9) / 9, "same"), ls=ls)
for ax, t in zip(axes, ["held-out success", "groups with no signal", "entropy"]):
    ax.set_title(t); ax.set_xlabel("step")
axes[0].legend(fontsize=8); plt.tight_layout(); plt.show()"""),
    ("markdown", r"""What to look for:
- **Groups with no signal** fall as the policy improves on easy targets and rise on hard ones. Nemotron filters them
  out, so its batches are smaller but every rollout in them teaches something.
- **The mismatched sampler.** Nemotron's masked importance sampling keeps training on the tokens where the two
  engines roughly agree. Plain GRPO trusts every sample. In a run this short the difference is small. At scale, it
  is what prevents collapse.

### ProRL: train longer without collapsing

The ProRL paper argues that RL can teach *new* reasoning (not just sharpen what's there) if you train long enough.
Long runs drift, though. A KL penalty keeps the policy near a reference, but a fixed reference eventually holds it
back. ProRL **resets the reference to the current policy** periodically and restarts the optimizer. Below are three
runs, all with the same KL strength: no reset, a reset every 50 steps, and no KL at all."""),
    ("code", r"""pr = {}
for label, kw in [("KL to the SFT model (never reset)", {"beta": 0.1}),
                  ("KL + reference reset every 50 steps (ProRL)", {"beta": 0.1, "ref_reset_every": 50}),
                  ("no KL", {})]:
    pr[label] = [Z.train_online("nemotron", base, steps=PRORL_STEPS, seed=s, eval_every=25, **kw)[1] for s in range(TOY_SEEDS)]
fig, ax = plt.subplots(figsize=(9, 4))
for label, hs in pr.items():
    ax.plot(*curves(hs), label=label, lw=2)
for x in range(50, PRORL_STEPS, 50):
    ax.axvline(x, color="gray", lw=.5, ls=":")
ax.set_xlabel("step (dotted: reference resets)"); ax.set_ylabel("held-out success"); ax.legend(fontsize=8)
ax.set_title("A fixed KL anchor holds the policy back; resetting it lets it keep improving"); plt.show()"""),
    ("markdown", r"""Typically (2 seeds, so check with more) **no KL** learns fastest at first, then plateaus as entropy collapses and
groups stop disagreeing. A **fixed KL anchor** is stable but stuck near the SFT model. **ProRL's resets** combine
both: the KL keeps each phase from drifting, and moving the anchor stops it holding the policy back. This is the
mechanism behind ProRL's claim that much longer RL keeps paying off."""),
    ("markdown", r"""## 3 · A real NVIDIA RL model vs its base, on a free GPU

`nvidia/Nemotron-Research-Reasoning-Qwen-1.5B` is DeepSeek-R1-Distill-Qwen-1.5B after ProRL training (on math, code,
STEM, logic puzzles and instruction following). We sample `K_SAMPLES` answers per problem from both models and score
them with a checker. This is a small version of how RL papers report results:

* **pass@1 (avg@k):** the mean accuracy over the k samples. This is the "typical answer" quality.
* **pass@k:** the chance that at least one of k samples is right, computed with the unbiased estimator of
  Chen et al. 2021, $1 - \binom{n-c}{k} / \binom{n}{k}$. It measures what the model *can* reach.

A known 2025 debate: RL raises pass@1 a lot but can *lower* pass@k at large k, because it narrows exploration. ProRL
claims its long training raises both. With `N_PROBLEMS = 30` the error bars are wide (about ±9 points), so treat this
as a demo of the method and raise `N_PROBLEMS` for a real comparison."""),
    ("code", r"""import re, math, json
from datasets import load_dataset

def load_bench(name, n):
    if name == "gsm8k":
        ds = load_dataset("openai/gsm8k", "main", split="test")
        return [(r["question"], r["answer"].split("####")[-1].strip().replace(",", "")) for r in ds.select(range(n))]
    if name == "math500":
        ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
        return [(r["problem"], r["answer"]) for r in ds.select(range(n))]
    ds = load_dataset("HuggingFaceH4/aime_2024", split="train")
    return [(r["problem"], str(r["answer"])) for r in ds.select(range(min(n, len(ds))))]

def extract(text):
    # the last \boxed{...} (handles nested braces), else the last number in the text
    i = text.rfind("\\boxed{")
    if i >= 0:
        depth, j = 0, i + 7
        for k in range(j, len(text)):
            if text[k] == "{":
                depth += 1
            elif text[k] == "}":
                if depth == 0:
                    return text[j:k].strip()
                depth -= 1
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text)
    return nums[-1].replace(",", "").rstrip(".") if nums else ""

def norm(a):
    a = a.replace("\\!", "").replace("$", "").replace(" ", "").replace("\\left", "").replace("\\right", "").replace("dfrac", "frac")
    try: return str(float(a)).rstrip("0").rstrip(".")
    except ValueError: return a

def correct(text, gold):
    return norm(extract(text)) == norm(gold)

def pass_at_k(n, c, k):
    return 1.0 if n - c < k else 1 - math.comb(n - c, k) / math.comb(n, k)

PROMPT = "{q}\n\nPlease reason step by step, and put your final answer within \\boxed{{}}."
problems = load_bench(BENCHMARK, N_PROBLEMS)
print(len(problems), "problems; e.g.", problems[0][0][:200], "→", problems[0][1])"""),
    ("code", r"""def sample_answers(model_id, prompts, k, max_tokens):
    if USE_VLLM:
        try:
            from vllm import LLM, SamplingParams
            llm = LLM(model_id, dtype="half", max_model_len=max_tokens + 1024, gpu_memory_utilization=0.85, enforce_eager=True)
            tok = llm.get_tokenizer()
            texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True) for p in prompts]
            outs = llm.generate(texts, SamplingParams(n=k, temperature=0.6, top_p=0.95, max_tokens=max_tokens))
            res = [[o.text for o in out.outputs] for out in outs]
            del llm; import gc; gc.collect(); torch.cuda.empty_cache()
            return res
        except Exception as e:
            print("vLLM unavailable, using transformers:", str(e)[:200])
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(model_id)
    m = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16, device_map="auto").eval()
    res = []
    for p in prompts:
        ids = tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, return_tensors="pt", return_dict=True).to(m.device)
        with torch.no_grad():
            o = m.generate(**ids, do_sample=True, temperature=0.6, top_p=0.95, max_new_tokens=max_tokens, num_return_sequences=k)
        res.append([tok.decode(x[ids["input_ids"].shape[1]:], skip_special_tokens=True) for x in o])
    del m; torch.cuda.empty_cache()
    return res

results = {}
if RUN_REAL_MODELS and torch.cuda.is_available():
    prompts = [PROMPT.format(q=q) for q, _ in problems]
    for mid in [BASE_MODEL, NVIDIA_MODEL]:
        t = time.time()
        outs = sample_answers(mid, prompts, K_SAMPLES, MAX_TOKENS)
        c = [sum(correct(o, gold) for o in os_) for os_, (_, gold) in zip(outs, problems)]
        lens = [np.mean([len(o) for o in os_]) for os_ in outs]
        results[mid] = {"correct": c, "chars": lens, "secs": time.time() - t, "example": outs[0][0][-600:]}
        print(f"{mid}: avg@{K_SAMPLES} {np.mean(c) / K_SAMPLES:.1%}  ({time.time() - t:.0f}s)")
else:
    print("Skipped: needs a GPU runtime (Runtime → Change runtime type → T4) and RUN_REAL_MODELS.")"""),
    ("code", r"""if results:
    fig, axes = plt.subplots(1, 2, figsize=(14, 3.8))
    ks = [k for k in range(1, K_SAMPLES + 1)]
    for mid, r in results.items():
        axes[0].plot(ks, [np.mean([pass_at_k(K_SAMPLES, c, k) for c in r["correct"]]) for k in ks], "o-", lw=2, label=mid.split("/")[-1])
        axes[1].hist(np.array(r["chars"]) / 4, bins=15, alpha=.6, label=mid.split("/")[-1])
    axes[0].set_xlabel("k"); axes[0].set_ylabel(f"pass@k on {BENCHMARK}"); axes[0].legend(fontsize=8); axes[0].set_title("pass@k (unbiased estimator)")
    axes[1].set_xlabel("answer length (≈ tokens)"); axes[1].set_title("how long each model thinks"); axes[1].legend(fontsize=8)
    plt.show()
    for mid, r in results.items():
        print(f"--- {mid}, end of one answer ---\n{r['example']}\n")"""),
    ("markdown", r"""## 4 · What an agentic RL environment looks like at NVIDIA scale

`nvidia/Nemotron-RL-agent-workplace_assistant` (CC-BY-4.0) is one of the NeMo Gym environments behind Nemotron 3's
tool-use RL. It is built on WorkBench (2405.00823): a simulated company with email, calendar, analytics, CRM and
project-management databases, 26 tools, and requests like *"move all of Fatima's overdue backlog tasks to in
progress."*

Each row holds the request, the tool schemas and the **ground-truth calls**. NeMo Gym runs the agent's calls against
the sandbox databases and rewards the episode if the final database state matches the state the ground-truth calls
produce. That is the same principle as this repo's Stays verifier: **check the outcome, not the words.**"""),
    ("code", r"""from huggingface_hub import hf_hub_download
import collections
path = hf_hub_download("nvidia/Nemotron-RL-agent-workplace_assistant", "validation.jsonl", repo_type="dataset")
rows = [json.loads(l) for l in open(path)]
print(len(rows), "validation tasks")
cats = collections.Counter(r["category"].replace("workplace_assistant_", "") for r in rows)
ncalls = collections.Counter(min(len(r["ground_truth"]), 4) for r in rows)
tools = collections.Counter(c["name"] for r in rows for c in r["ground_truth"])
fig, axes = plt.subplots(1, 3, figsize=(18, 3.6))
axes[0].barh(list(cats), list(cats.values())); axes[0].set_title("tasks per area")
axes[1].bar([str(k) if k < 4 else "4+" for k in sorted(ncalls)], [ncalls[k] for k in sorted(ncalls)]); axes[1].set_title("ground-truth tool calls per task (0 = correctly do nothing)")
top = tools.most_common(10); axes[2].barh([t for t, _ in top][::-1], [n for _, n in top][::-1]); axes[2].set_title("most used tools")
plt.tight_layout(); plt.show()
r = rows[2]
print("SYSTEM:", r["responses_create_params"]["input"][0]["content"])
print("USER:  ", r["responses_create_params"]["input"][1]["content"])
print("TOOLS: ", len(r["responses_create_params"]["tools"]), "e.g.", [t["name"] for t in r["responses_create_params"]["tools"][:6]])
print("GROUND TRUTH:", r["ground_truth"])"""),
    ("markdown", r"""Note the ids in the ground truth (`task_id: "00000066"`). The agent can only find them by *calling lookup tools
first*, which is why this is multi-turn RL and not single-shot prediction. About 13% of tasks have **zero**
ground-truth calls: the condition in the request is false, and the right move is to do nothing. A reward that paid
for "any plausible action" would teach the model to act when it shouldn't. Nemotron 3's final DPO stage targets the
same failure: inventing tool calls.

## 5 · The recipe in TRL, on the Stays agent

The Nemotron RLVR settings map onto `train_stays_grpo.py` from the agent notebook:

| Nemotron 3 RLVR | TRL / `train_stays_grpo.py` |
|---|---|
| leave-one-out baseline | `scale_rewards="none"` (= RLOO up to a factor G/(G-1)), or `RLOOTrainer` |
| clip 0.2 / 0.28 | `epsilon=0.2, epsilon_high=0.28` (`--epsilon-high 0.28`) |
| token-level loss | `loss_type="dapo"` (`--loss-type dapo`) |
| no KL | `beta=0.0` (`--beta 0`) |
| masked importance sampling | `use_vllm=True` (`vllm_importance_sampling_mode="token_mask"` or the default `"sequence_mask"`) |
| overlong filtering | `mask_truncated_completions=True` |
| 16 rollouts per prompt | `num_generations=16` (`--group 16`) |
| lr 3e-6 | `learning_rate=3e-6` (full fine-tuning; with LoRA use ~10× higher) |
| ProRL reference reset | a callback that copies the policy into `ref_model` every N steps (with `beta > 0`) |

```bash
accelerate launch --num_processes 8 train_stays_grpo.py --preset 8xh100 --group 16 --loss-type dapo --epsilon-high 0.28 --beta 0
```

At NVIDIA scale (thousands of GPUs, MoE models, a dozen environments) the same algorithm runs in **NeMo RL** with
**NeMo Gym** environments. The algorithm stays the same; the systems around it do not.

## 6 · RL benchmarks: what to measure

| Benchmark | HF id | Measures | Usual metric |
|---|---|---|---|
| GSM8K | `openai/gsm8k` | grade-school math (now easy) | pass@1 |
| MATH-500 | `HuggingFaceH4/MATH-500` | competition math | pass@1 / avg@k |
| AIME 2024 / 2025 | `HuggingFaceH4/aime_2024`, `MathArena/aime_2025` | olympiad-level math, 30 problems | avg@16 or avg@32 (high variance) |
| LiveCodeBench | `livecodebench/code_generation_lite` | code, contamination-resistant (dated problems) | pass@1 |
| SWE-bench Verified | `SWE-bench/SWE-bench_Verified` | real GitHub issues, agentic coding | % resolved |
| GPQA Diamond | `Idavidrein/gpqa` (gated) | graduate-level science | accuracy |
| IFEval | `google/IFEval` | verifiable instruction following | strict accuracy |
| τ²-bench | `HuggingFaceH4/tau2-bench-data` | tool-using agents with a simulated user (airline, retail, telecom) | pass^k (consistency) |
| BFCL v3/v4 | gorilla.cs.berkeley.edu | function calling | accuracy |
| WorkBench | 2405.00823 / NeMo Gym | workplace tool use, outcome-checked | task success |
| Arena-Hard | `lmarena-ai/arena-hard-auto` | open-ended chat, LLM-judged | win rate |

Good practice from the RL papers:
- Sample several answers and report **avg@k with a confidence interval**. Greedy decoding hides variance.
- Report **pass@k at large k** next to pass@1, to see whether RL narrowed exploration.
- Use **dated or held-out sets** (AIME 2025, LiveCodeBench) to avoid contamination.
- Use **pass^k** (all k tries succeed) for agents, because users need consistency.

### References
- **Nemotron 3:**
  - Nemotron 3 Nano tech report: 2512.20848
  - Nemotron 3.5: 2610.38095
  - ProRL: 2505.24864
  - BroRL: 2510.01180
  - Cascade RL: 2512.13607
- **Algorithms:** DAPO 2503.14476, RLOO 2402.14740, REINFORCE++ 2501.03262.
- **Train/inference mismatch:** IcePop (masked importance sampling) 2510.18855.
- **Environments and evaluation:**
  - WorkBench: 2405.00823
  - pass@k estimator (Codex): 2107.03374
- **NVIDIA tooling:**
  - NeMo Gym: github.com/NVIDIA-NeMo/Gym
  - NeMo RL: github.com/NVIDIA-NeMo/RL
  - Nemotron RL datasets: huggingface.co/collections/nvidia/nemo-gym"""),
]

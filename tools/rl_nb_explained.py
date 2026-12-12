"""Cells of RL_PostTraining_Explained.ipynb (built by tools/make_rl_notebooks.py)."""

TITLE = "RL_PostTraining_Explained"

CELLS = [
    ("markdown", r"""# RL post-training, explained by running every algorithm

**One question per algorithm: *who gets credit, and how far may the model move?*** Every method from REINFORCE (1992)
to the 2026 papers answers it slightly differently. Here each one is written from its formula and trained on the
same task, from the same starting point, so you can see the differences instead of reading about them.

```
                 ┌──────────────── POST-TRAINING, THE MAP ────────────────────────────────────────────┐
  pretrained ──► │ SFT ──► preferences (offline) ──► RL with a verifier (online) ──► distillation     │ ──► deployed
  base model     │ copy     DPO · KTO · SimPO · ORPO   REINFORCE → PPO → RLOO / GRPO   student learns   │     model
                 │ demos    "A is better than B"       → Dr.GRPO · DAPO · GSPO · CISPO  from teacher's  │
                 │                                      · SAPO · REINFORCE++ · ...      every token     │
                 └────────────────────────────────────────────────────────────────────────────────────┘
  online RL step:   prompts ──► sample G answers each ──► verifier scores them ──► ADVANTAGES ──► LOSS ──► update
                                  (vLLM in real runs)     (code, not a judge)      who gets       how far
                                                                                   credit         to move
```

**The task** is small enough that all of it runs on a CPU in about five minutes, with no GPU and no download:
- **Prompt:** a target number.
- **Answer:** digits followed by an end token.
- **Reward:** 1 if the digits add up to the target, checked by code (like RLVR on math).
- **Policy:** a ~35k-parameter language model, warm-started with a short SFT so it begins at about 30% success,
  the way a base model begins on a hard benchmark.

| Section | You will see |
|---|---|
| 1 · One GRPO step by hand | 8 answers → 8 rewards → 5 different advantage estimators |
| 2 · The clipping zoo | PPO, DAPO, CISPO, SAPO and GSPO drawn as functions of the probability ratio |
| 3 · Ten online algorithms | learning curves, entropy, length, wasted groups, 3 seeds each |
| 4 · Offline vs online | DPO / KTO / SimPO / ORPO on fixed pairs against the same pairs refreshed each round |
| 5 · On-policy distillation | a teacher grading every token against RL's one bit per answer |
| 6 · Train/inference mismatch | what TIS and IcePop do, measured, and what a toy can't show |
| 7 · Using it for real | each algorithm as a TRL `GRPOConfig` |"""),
    ("code", r"""#@title Settings { display-mode: "form" }
STEPS = 120  # @param {type:"integer"}
SEEDS = 3  # @param {type:"integer"}
GROUP_SIZE = 8  # @param {type:"integer"}
PROMPTS_PER_STEP = 16  # @param {type:"integer"}
LR = 2e-3  # @param {type:"number"}
ALGORITHMS = "reinforce,rloo,reinforcepp,grpo,drgrpo,dapo,gspo,cispo,sapo,ppo"  # @param {type:"string"}
# STEPS=120 and SEEDS=3 take about 2 minutes for the 10 online algorithms on a free CPU runtime."""),
    ("markdown", "The whole zoo is one file, `rl_zoo.py` (also at `scripts/rl_zoo.py` in the repo). Read it top to "
                 "bottom once: every loss is a few lines and has a comment saying what it fixes."),
    ("code", "%%writefile rl_zoo.py\n{RL_ZOO}"),
    ("code", r"""import time, torch, numpy as np, matplotlib.pyplot as plt
import rl_zoo as Z
torch.set_num_threads(2)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": 0.25, "font.size": 10})
COLORS = dict(zip(["reinforce", "rloo", "reinforcepp", "grpo", "drgrpo", "dapo", "gspo", "cispo", "sapo", "ppo"],
                  plt.cm.tab10.colors))

t = time.time()
base = Z.sft_policy()                 # stage 1: SFT on correct short answers
print(f"SFT policy: {Z.evaluate(base)[0]:.0%} of held-out targets solved ({time.time() - t:.1f}s)")
tg = torch.tensor([7, 7, 7, 7, 23, 23, 23, 23])
gen, m, R, _, _ = Z.sample(base, tg)
for t_, g_, r_ in zip(tg.tolist(), gen.tolist(), R.tolist()):
    ans = g_[:g_.index(Z.EOS)] if Z.EOS in g_ else g_
    print(f"target {t_:2d}  answer {'+'.join(map(str, ans)):18s} = {sum(ans):3d}   reward {r_:.0f}")"""),
    ("markdown", r"""## 1 · One GRPO step, by hand

GRPO's trick (DeepSeekMath, 2024) is to **drop PPO's value network**. Instead it samples a *group* of $G$ answers to the
same prompt and asks how each one did *compared with its siblings*. An answer that beats the group average gets
positive credit and one below it gets negative credit. A group where every answer got the same reward teaches
nothing, because every advantage is 0.

| Estimator | Advantage $A_i$ of answer $i$ | Why |
|---|---|---|
| REINFORCE | $r_i$ | the original; no baseline, so high variance |
| RLOO | $r_i - \frac{1}{G-1}\sum_{j\ne i} r_j$ | baseline from the *others*: unbiased |
| GRPO | $(r_i - \bar r)\,/\,\mathrm{std}(r)$ | z-score in the group |
| Dr. GRPO | $r_i - \bar r$ | dividing by std over-weights too-easy and too-hard prompts |
| REINFORCE++ (baseline) | $(r_i - \bar r)$, then z-scored over the **whole batch** | stabler than per-group std; used in ProRL v2 |"""),
    ("code", r"""G = GROUP_SIZE
torch.manual_seed(1)
tg = torch.full((G,), 17)
gen, m, R, _, _ = Z.sample(base, tg)
print("rewards:", R.tolist())
names = ["reinforce", "rloo", "grpo", "drgrpo", "reinforcepp"]
fig, axes = plt.subplots(1, len(names), figsize=(15, 2.8), sharey=True)
for ax, n in zip(axes, names):
    A = Z.advantages(n, R, G).numpy()
    ax.bar(range(G), A, color=["#2a9d8f" if r else "#e76f51" for r in R.tolist()])
    ax.axhline(0, color="k", lw=0.8)
    ax.set_title(n); ax.set_xlabel("answer")
axes[0].set_ylabel("advantage")
fig.suptitle("Same 8 answers (green = correct), five ways to assign credit", y=1.04)
plt.show()
print("Note REINFORCE: wrong answers get 0, not negative, so it never pushes them down.")"""),
    ("markdown", r"""## 2 · The clipping zoo: how far may one update move?

All of these weight a token's gradient by the **ratio** $\rho = \pi_\theta(\text{token}) / \pi_{\text{old}}(\text{token})$:
how much more (or less) likely the token became since it was sampled. If one update moves it too far, training goes
unstable. Each method limits that differently:

| Method | Objective per token (maximised) | What it fixes |
|---|---|---|
| **PPO / GRPO** (2017 / 2024) | $\min(\rho A,\ \mathrm{clip}(\rho, 1\!-\!\varepsilon, 1\!+\!\varepsilon) A)$, $\varepsilon = 0.2$ | big, destructive updates |
| **DAPO** (2025) | the same with $\varepsilon_{\text{high}} = 0.28 > \varepsilon_{\text{low}} = 0.2$ ("clip-higher"); token-level mean; resample groups that all agree; drop truncated answers | entropy collapse; wasted batches; long answers under-weighted |
| **CISPO** (MiniMax-M1, 2025) | $\mathrm{sg}(\min(\rho, 1\!+\!\varepsilon))\, A \log\pi_\theta$ | PPO zeroes the gradient of clipped tokens, often the rare "aha" ones; CISPO keeps every gradient and only caps its weight |
| **GSPO** (Qwen3, 2025) | one ratio **per answer**: $s = (\prod_t \rho_t)^{1/\lvert y\rvert}$, clipped | token ratios are noisy and blow up on MoE models; reward is per answer, so is the ratio |
| **SAPO** (Qwen, 2025) | $\frac{4}{\tau}\,\sigma(\tau(\rho - 1))\, A$, $\tau_+ = 1$, $\tau_- = 1.05$ | a hard clip is a cliff; a soft gate fades the gradient smoothly |"""),
    ("code", r"""# How much gradient does one token get? Every method's update is  weight(ρ) · A · ∇log π(token).
# (For the ratio-based ones, ∇ρ = ρ · ∇log π, so a flat objective means weight 0.)
rho = torch.linspace(0.3, 2.2, 400)
def weight(name, A):
    lo, hi = 0.2, 0.28 if name == "DAPO" else 0.2
    if name in ("PPO / GRPO", "DAPO"):
        inside = (rho >= 1 - lo) & (rho <= 1 + hi)
        # PPO's min() keeps the gradient outside the clip range only on the side that makes the update smaller
        keep = inside | ((rho > 1 + hi) & (A < 0)) | ((rho < 1 - lo) & (A > 0))
        return rho * keep
    if name == "SAPO":
        tau = 1.0 if A > 0 else 1.05
        sg = torch.sigmoid(tau * (rho - 1))
        return 4 * sg * (1 - sg) * rho          # d/dρ of (4/τ)σ(τ(ρ-1)), times ρ
    if name == "CISPO":
        return rho.clamp(max=1.28)              # capped, never zero
fig, axes = plt.subplots(1, 2, figsize=(13, 4), sharey=True)
styles = {"PPO / GRPO": ("#264653", "-", 3.5), "DAPO": ("#e9c46a", "-", 2), "SAPO": ("#2a9d8f", "-", 2), "CISPO": ("#e76f51", "--", 2)}
for ax, A in zip(axes, [1.0, -1.0]):
    for name, (c, ls, lw) in styles.items():
        ax.plot(rho, weight(name, A), label=name, color=c, ls=ls, lw=lw)
    ax.axvline(1, color="gray", lw=0.6)
    ax.set_title(f"advantage {'> 0: token was good, push it UP' if A > 0 else '< 0: token was bad, push it DOWN'}")
    ax.set_xlabel("ratio ρ = π_new / π_old  (how far this token already moved)")
axes[0].set_ylabel("gradient weight on ∇log π"); axes[0].legend(fontsize=8)
plt.tight_layout(); plt.show()
print("A weight of 0 means the token stops teaching. For a good token that already rose 20%, PPO stops; DAPO allows 28%;"
      "\nSAPO has no cliff, its weight bends down gradually (further right than shown); CISPO keeps teaching at a capped weight, which is how it keeps rare 'aha' tokens.")"""),
    ("markdown", r"""## 3 · Ten online algorithms, same start, same prompts

Each step samples `PROMPTS_PER_STEP × GROUP_SIZE` answers, scores them, and takes two gradient steps. Every 20 steps
the policy is tested on 512 held-out targets. The five panels:
- **Success:** what we care about.
- **Entropy:** how random the policy still is. Collapse means it stops exploring.
- **Answer length:** RL on reasoning models famously grows it.
- **Zero-variance groups:** the share of compute that taught nothing (DAPO resamples these).
- **Clipped tokens:** how often the trust region was hit."""),
    ("code", r"""algos = [a.strip() for a in ALGORITHMS.split(",") if a.strip()]
runs, t0 = {}, time.time()
for a in algos:
    runs[a] = [Z.train_online(a, base, steps=STEPS, B=PROMPTS_PER_STEP, G=GROUP_SIZE, lr=LR, seed=s)[1]
               for s in range(SEEDS)]
    print(f"{a:12s} done ({time.time() - t0:.0f}s)")

def curve(hists, key):
    # a step can lack a metric (e.g. every group filtered out), so align seeds on the steps they all have
    per = [{r["step"]: r[key] for r in h if key in r} for h in hists]
    steps = sorted(set.intersection(*(set(p) for p in per)))
    vals = np.array([[p[t] for t in steps] for p in per])
    return np.array(steps), vals.mean(0), vals.std(0)

def smooth(x, k=9):
    return np.convolve(x, np.ones(k) / k, mode="valid")

fig, axes = plt.subplots(1, 5, figsize=(20, 3.8))
start = Z.evaluate(base)[0]
for a, hs in runs.items():
    s, mu, sd = curve(hs, "eval")
    s, mu, sd = np.r_[0, s + 1], np.r_[start, mu], np.r_[0, sd]
    axes[0].plot(s, mu, label=a, color=COLORS.get(a), lw=2)
    axes[0].fill_between(s, mu - sd, mu + sd, color=COLORS.get(a), alpha=0.08)
    for ax, key in zip(axes[1:], ["entropy", "length", "zero_std", "clipped"]):
        s, mu, _ = curve(hs, key)
        if len(mu) > 9:
            ax.plot(s[4:-4], smooth(mu), color=COLORS.get(a), lw=1.5)
for ax, t in zip(axes, ["held-out success", "entropy (nats/token)", "answer length (tokens)",
                        "groups with zero variance", "tokens clipped"]):
    ax.set_title(t); ax.set_xlabel("RL step")
axes[0].legend(fontsize=7, ncol=2)
plt.tight_layout(); plt.show()"""),
    ("code", r"""import pandas as pd
rows = []
for a, hs in runs.items():
    fin = [h[-1]["eval"] for h in hs]
    first_hit = [next((r["step"] for r in h if r.get("eval", 0) >= 0.6), np.nan) for h in hs]
    rows.append({"algorithm": a, "final success": f"{np.mean(fin):.2f} ± {np.std(fin):.2f}",
                 "steps to 60%": np.nanmean(first_hit) if not np.all(np.isnan(first_hit)) else None,
                 "final entropy": round(np.mean([h[-1].get("entropy", np.nan) for h in hs]), 2)})
pd.DataFrame(rows).sort_values("final success", ascending=False).reset_index(drop=True)"""),
    ("markdown", r"""**How to read this**, and what carries over to LLMs:

* **Dynamic sampling (DAPO) is the clearest win here.** On this task many groups come out all-wrong or all-right, as
  the zero-variance panel shows, so every other method wastes that share of each batch. Large-scale runs report the
  same thing. On easy data it is the single biggest efficiency lever, which is why Nemotron and most 2025-26 recipes
  filter these groups.
* **Zero-variance groups climb as the policy improves**: once a target is solved 8/8 it teaches nothing. That's why
  resampling (DAPO) or filtering (Nemotron) matters *more* late in training, and why curricula add harder prompts.
* **GRPO keeps the most entropy**: its KL term (`beta=0.04`) holds it near the SFT policy. The 2025 recipes (DAPO,
  Nemotron) drop the KL and use clip-higher to manage entropy instead.
* **Without a baseline, REINFORCE still learns** because the reward is 0/1, but it never pushes wrong answers down.
  With rewards that can be negative, or with long answers, its variance becomes the problem.
* **PPO needs a critic,** a second network that has to learn the value of half-finished answers first. That is
  exactly the overhead GRPO and RLOO remove. At LLM scale the critic is a second copy of the model.
* **Differences of a few points between the GRPO variants are within seed noise here.** Their real differences
  appear at scale:
  - GSPO's stability on MoE models;
  - CISPO keeping rare reflective tokens ("wait…");
  - Dr. GRPO stopping length blow-up.
  Treat this section as a picture of the mechanics, not a leaderboard.

Run more `SEEDS`, change `GROUP_SIZE` (try 2 and 32), or raise `LR` to see which methods stay stable."""),
    ("markdown", r"""## 4 · Offline preferences vs online RL

DPO (2023) showed you can skip RL entirely. Given pairs (chosen $y_w$, rejected $y_l$), a closed-form loss makes the
policy prefer $y_w$:

| Method | Loss | Needs |
|---|---|---|
| **DPO** | $-\log\sigma\big(\beta[\log\tfrac{\pi(y_w)}{\pi_{\text{ref}}(y_w)} - \log\tfrac{\pi(y_l)}{\pi_{\text{ref}}(y_l)}]\big)$ | pairs + a frozen reference |
| **KTO** | each answer alone, "good" or "bad", against a KL baseline (prospect theory) | thumbs up/down, no pairs |
| **SimPO** | $-\log\sigma\big(\tfrac{\beta}{\lvert y_w\rvert}\log\pi(y_w) - \tfrac{\beta}{\lvert y_l\rvert}\log\pi(y_l) - \gamma\big)$ | pairs, **no** reference model |
| **ORPO** | SFT loss + $\lambda\cdot$ odds-ratio penalty | pairs, no reference, no separate SFT stage |

Below, pairs are sampled once from the SFT policy, with a correct answer as chosen and a wrong one as rejected.
**Online DPO** is the same loss with fresh pairs from the current policy every 20 steps."""),
    ("code", r"""data = Z.preference_data(base)
print(f"{data['t'].shape[0]} preference pairs from the SFT policy")
off = {n: [Z.train_offline(n, base, data, steps=STEPS, seed=s)[1] for s in range(SEEDS)] for n in Z.OFFLINE}
off["online dpo"] = [Z.train_iterative_dpo(base, rounds=max(1, STEPS // 20), seed=s)[1] for s in range(SEEDS)]
fig, ax = plt.subplots(figsize=(8, 4))
for n, hs in list(off.items()) + [("grpo (online RL)", runs.get("grpo", [])), ("dapo (online RL)", runs.get("dapo", []))]:
    if not hs: continue
    s, mu, _ = curve(hs, "eval")
    ax.plot(np.r_[0, s + 1], np.r_[start, mu], label=n, lw=2, ls="-" if "RL" in n else "--")
ax.set_xlabel("gradient step"); ax.set_ylabel("held-out success"); ax.legend(fontsize=8)
ax.set_title("Offline pairs barely move it; fresh samples + a verifier do")
plt.show()"""),
    ("markdown", r"""Why offline methods stall here, and why every frontier recipe in 2025-26 ends in online RL with verifiers:

- **The pairs were sampled from the *starting* policy.** Once the model improves, they describe mistakes it no longer
  makes.
- **DPO can satisfy its loss by pushing *both* answers down,** as long as the rejected one falls faster. The margin
  grows while the success rate doesn't.

ORPO does best offline here because half its loss is plain SFT on the chosen answers. Online DPO helps because its
data stays current. Preference methods stay the right tool when there is **no
verifier**, such as tone, helpfulness or style, and as a cheap last polish. Nemotron 3 Nano ends its pipeline with a
DPO stage that cut tool hallucination from 8.3% to 0.7%."""),
    ("markdown", r"""## 5 · On-policy distillation: a grade for every token

RL gives one bit per answer. If a stronger **teacher** exists, the student can sample its own answers (on-policy, as
in RL) and have the teacher score **every token**: $A_t = \log\pi_{\text{teacher}}(y_t) - \log\pi_{\text{student}}(y_t)$,
the per-token reverse KL. That is the idea behind GKD (2023) and the cheap way small Qwen3 and Nemotron models get
their reasoning. Below, the teacher is a DAPO-trained policy."""),
    ("code", r"""teacher, _ = Z.train_online("dapo", base, steps=200, seed=7)
print(f"teacher: {Z.evaluate(teacher)[0]:.0%}")
dist = [Z.train_distill(base, teacher, steps=STEPS, seed=s)[1] for s in range(SEEDS)]
fig, ax = plt.subplots(figsize=(8, 4))
for n, hs, st in [("on-policy distillation", dist, "-"), ("dapo (RL)", runs.get("dapo"), "--"), ("grpo (RL)", runs.get("grpo"), ":")]:
    if not hs: continue
    s, mu, _ = curve(hs, "eval")
    ax.plot(np.r_[0, s + 1], np.r_[start, mu], label=n, lw=2, ls=st)
ax.axhline(Z.evaluate(teacher)[0], color="gray", lw=1, ls="-.", label="teacher")
ax.set_xlabel("step"); ax.set_ylabel("held-out success"); ax.legend(); ax.set_title("Dense teacher signal vs one bit per answer")
plt.show()"""),
    ("markdown", r"""## 6 · The train/inference mismatch

Real RL samples with a fast engine (vLLM, SGLang) and trains with another (FSDP, Megatron). The two compute
**slightly different probabilities** for the same token, because of other kernels, precision and batch order. PPO's
ratio then mixes two different policies. In long runs this has collapsed training, and it is the main topic of
the 2025-26 stability papers. The fixes reweight or mask by $w = \pi_{\text{train}}/\pi_{\text{infer}}$:

* **TIS** (truncated importance sampling): multiply by $\min(w, C)$.
* **IcePop / masked IS** (used by Nemotron 3): drop tokens with $w \notin [0.5, 5]$. Sequence-level masks are
  `vllm_importance_sampling_mode="sequence_mask"` in TRL.
* **FP16 instead of BF16 (2025):** the cheapest fix is to make the two engines agree in the first place.

Here the "inference engine" samples at temperature 1.3, a crude stand-in for a mismatched engine."""),
    ("code", r"""torch.manual_seed(0)
tg = torch.randint(Z.TMIN, Z.TMAX + 1, (512,))
gen, m, R, lp_inf, _ = Z.sample(base, tg, temp=1.3)
with torch.no_grad():
    lp_train, _, _ = Z.token_logps(base, tg, gen)
w = torch.exp(lp_train - lp_inf)[m.bool()].numpy()
fig, axes = plt.subplots(1, 2, figsize=(14, 3.8))
axes[0].hist(np.log10(w), bins=60, color="#264653")
for x in (0.5, 5):
    axes[0].axvline(np.log10(x), color="#e76f51", ls="--")
axes[0].set_xlabel("log10  π_train / π_infer  per token"); axes[0].set_title(f"IcePop would drop {np.mean((w < 0.5) | (w > 5)):.1%} of tokens")
mis = {n: [Z.train_online(n, base, steps=STEPS, seed=s, infer_temp=1.3)[1] for s in range(SEEDS)] for n in ["nocorr", "tis", "icepop"]}
for n, hs in mis.items():
    s, mu, _ = curve(hs, "eval")
    axes[1].plot(np.r_[0, s + 1], np.r_[start, mu], label=n, lw=2)
axes[1].set_title("learning under mismatch"); axes[1].set_xlabel("step"); axes[1].legend()
plt.show()"""),
    ("markdown", r"""**The honest result:** in 120 steps on a tiny model, the uncorrected run learns about as fast, or faster. The
corrections shrink or discard some gradient, which costs a little speed. Their payoff is in the failure this toy
cannot reach. Over thousands of steps, a few tokens with huge ratios (a 30% probability in training but 0.01% in
vLLM) produce gradient spikes, and the run collapses. That collapse is why every large 2025-26 recipe (DeepSeek-V3.2,
Nemotron 3, MiniMax, Qwen3) ships one of these fixes and logs the mismatch KL as a health metric. **Log it in your
runs:** TRL reports it when `vllm_importance_sampling_correction=True`."""),
    ("markdown", r"""## 7 · Using it for real: each algorithm in TRL

Everything above is one `GRPOConfig` away in [TRL](https://huggingface.co/docs/trl) (1.x):

| Algorithm | TRL settings |
|---|---|
| GRPO | `loss_type="grpo"`, `beta=0.04` (or 0), `scale_rewards="group"` |
| Dr. GRPO | `loss_type="dr_grpo"`, `scale_rewards="none"` |
| DAPO | `loss_type="dapo"` (default), `epsilon=0.2, epsilon_high=0.28`, `mask_truncated_completions=True`, `beta=0` |
| GSPO | `importance_sampling_level="sequence"`, `epsilon=3e-4, epsilon_high=4e-4` |
| CISPO | `loss_type="cispo"` |
| SAPO | `loss_type="sapo"` |
| RLOO | `RLOOTrainer` (or GRPO with `scale_rewards="none"`, which equals RLOO up to a factor $G/(G-1)$) |
| Mismatch fixes | with `use_vllm=True`, on by default: `vllm_importance_sampling_correction=True`, `vllm_importance_sampling_mode="sequence_mask"`; `"token_mask"` ≈ IcePop, `"token_truncate"` = TIS |
| Multi-reward (GDPO, 2026) | `multi_objective_aggregation="normalize_then_sum"` |
| High-entropy tokens only | `top_entropy_quantile=0.2` (train on the top 20% "forking" tokens) |
| DPO / KTO | `DPOTrainer`, `KTOTrainer` |
| ORPO, SimPO | `trl.experimental.orpo.ORPOTrainer`; SimPO = `trl.experimental.cpo.CPOTrainer` with `loss_type="simpo", cpo_alpha=0` |
| On-policy distillation | `trl.experimental.gkd.GKDTrainer` (`lmbda=1.0` = fully on-policy) |

Next notebooks:
- **RL_Agent_Stays_Environment** applies this to a real agent: an LLM booking the cheapest hotel or Airbnb with
  tools, trained with GRPO.
- **Nemotron_RL_Recipe** shows how NVIDIA combines these pieces at scale.

### References (arXiv)
- **PPO / InstructGPT:** PPO 1707.06347, InstructGPT 2203.02155.
- **GRPO and its fixes:**
  - GRPO / DeepSeekMath 2402.03300 and DeepSeek-R1 2501.12948
  - RLOO 2402.14740
  - REINFORCE++ 2501.03262
  - Dr. GRPO 2503.20783
  - DAPO 2503.14476
  - VAPO 2504.05118
  - CISPO / MiniMax-M1 2506.13585
  - GSPO 2507.18071
  - SAPO 2511.20347
- **Preference methods:** DPO 2305.18290, KTO 2402.01306, SimPO 2405.14734, ORPO 2403.07691.
- **Distillation:** on-policy distillation / GKD 2306.13649.
- **Train/inference mismatch:**
  - IcePop 2510.18855
  - FP16 vs BF16 2510.26788
  - DeepSeek-V3.2 2512.02556
  - ScaleRL (what scales in RL compute) 2510.13786
- **Entropy:**
  - Clip-Cov / KL-Cov 2505.22617
  - 20% high-entropy tokens 2506.01939
- **Rewards:**
  - Tülu 3 / RLVR 2411.15124
  - Rubrics as Rewards 2507.17746
  - GDPO (multi-reward) 2601.05242"""),
]

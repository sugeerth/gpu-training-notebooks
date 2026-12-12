"""Cells of RL_Frontier_2026_Implemented.ipynb (built by tools/make_rl_notebooks.py)."""

from rl_nb_101 import INSTALL

TITLE = "RL_Frontier_2026_Implemented"
GPU = False

CELLS = [
    ("markdown", r"""# RL frontier 2026, implemented

GRPO (2024) made RL for reasoning simple. Since then, hundreds of papers have each changed **one brick** of it.
This notebook implements the important ones inside one framework, `pocketrl.llm`, runs each on the same tiny
language-model task in minutes on a CPU, and says plainly **what reproduced at toy scale and what didn't.**

```
 the GRPO loop                         what the frontier changed                                     section
 ─────────────────────────────────     ─────────────────────────────────────────────────────────    ───────
 1. pick prompts ...................   which prompts, how many answers each   (IsoCompute, curricula)       5
 2. sample G answers ...............   from a STALE copy of the model?        (async RL, OAPL)              4
 3. score them .....................   without labels?                        (TTRL majority vote)          6
 4. rewards → advantages ...........   quantile baseline, team-of-k reward    (QAE, Pass@k training)      1 2
 5. advantages → loss ..............   which tokens learn, how to stay curious (forking tokens, Clip/KL-Cov) 2 3
 6. many steps per episode .........   who gets credit in an agent's episode  (GiGPO)                       7
```

**How to read the results.** The task is the *digit-sum* task from *RL post-training explained*: the prompt is a
target T, the answer is digits that add up to T, and the reward is 1 if they do. The policy is a ~30k-parameter
GRU language model, warm-started by SFT to ~25% success. Small models and few steps mean **directions** transfer
and **magnitudes** don't. Each section ends with a verdict: ✅ reproduced, ➖ mixed or inconclusive, ❌ did not
reproduce at this scale (with the likely reason). Papers marked *abstract* in the map were implemented from their
abstracts, and those sections say so."""),
    ("code", INSTALL),
    ("code", r"""#@title Settings { display-mode: "form" }
STEPS = 120  # @param {type:"integer"}
SEEDS = 2  # @param {type:"integer"}
BIG = False  # @param {type:"boolean"}
# STEPS=120, SEEDS=2: about 5 minutes on a free CPU runtime. BIG=True adds a second compute budget and more seeds."""),
    ("markdown", r"""## 0 · The map: four years of RL for language models

Every dot is a paper; the line goes to the method it changed. **Filled dots are implemented in `pocketrl`** and
run in this series; hollow ones are on the map for context."""),
    ("code", r"""import pandas as pd, time
from pocketrl import llm, cards, agentic
pd.set_option("display.max_colwidth", 90)
implemented = {"reinforce", "ppo", "gae", "dqn", "bandits", "td", "dpo", "kto", "rloo", "grpo", "reinforcepp",
               "drgrpo", "dapo", "ttrl", "clip_cov", "gigpo", "prorl", "forking", "cispo", "gspo", "passk", "qae",
               "icepop", "sapo", "nemotron", "distill", "oapl", "isocompute", "pcl"}
fig, ax = plt.subplots(figsize=(16, 8))
viz.family_tree(ax, cards.CARDS, since="2022-01", implemented=implemented)
ax.set_title("RL for LLMs, 2022 → 2026  (filled = implemented in pocketrl)")
plt.tight_layout(); plt.show()
pd.DataFrame(cards.table([c["key"] for c in cards.CARDS if c["date"] >= "2025-03"]))"""),
    ("markdown", r"""## The framework in one table: every method is a *diff* from GRPO

`pocketrl.llm.Recipe` has one field per brick. A paper is a handful of changed fields. Your own idea is
`RECIPES["dapo"].but(adv="passk", cov="kl_cov")`."""),
    ("code", r"""base_recipe = llm.Recipe()
rows = []
for name, r in llm.RECIPES.items():
    diff = {k: v for k, v in r.__dict__.items() if k not in ("name", "card") and getattr(base_recipe, k) != v}
    rows.append({"recipe": name, "changes vs. plain GRPO": ", ".join(f"{k}={v}" for k, v in diff.items()) or "—"})
display(pd.DataFrame(rows))

task = llm.DigitSum()
t = time.time()
base = llm.sft(task)                                      # the "base model" every experiment starts from
b0 = llm.evaluate(base, task, k=16)
print(f"base model: pass@1 {b0['success']:.2f} · pass@16 {b0['pass@16']:.2f} · "
      f"{b0['distinct']:.1f} different right answers per 32 tries · {time.time() - t:.0f}s")
ALL = {}                                                  # every run, for the scoreboard at the end
def runs(recipe, **kw):
    out = [llm.train(task, base, recipe, steps=STEPS, seed=s, **kw) for s in range(SEEDS)]
    ALL[(out[0].recipe.name, tuple(sorted(kw.items())))] = out
    return out
def xy(rs, key="eval"):
    return [r.curve(key)[0] for r in rs], [r.curve(key)[1] for r in rs]"""),
    ("markdown", r"""## 1 · Who gets credit: five advantage estimators on the same two groups

Take one **hard** prompt (2 of 8 answers right) and one **easy** prompt (7 of 8 right) and compute each answer's
advantage under five rules. Same rewards, very different lessons:

| Estimator | Paper | Rule |
|---|---|---|
| GRPO | DeepSeekMath 2024 | (r − mean) / std |
| Dr. GRPO | Liu et al. 2025 | r − mean (no std: easy and hard prompts aren't up-weighted) |
| RLOO | Ahmadian et al. 2024 | r − mean of the *other* answers |
| **QAE** | 2509.22611 · *abstract* | r − **K-quantile** (K = 0.6): hard prompt → only the rare wins move; easy → only the rare fails |
| **Pass@k** | Chen et al. 2025 | expected reward of a *team of k = 4*: a wrong answer next to a right one is barely punished |"""),
    ("code", r"""hard = torch.tensor([1., 0, 0, 0, 1, 0, 0, 0]); easy = torch.tensor([1., 1, 1, 0, 1, 1, 1, 1])
ests = ["grpo", "drgrpo", "rloo", "qae", "passk"]
fig, axes = plt.subplots(2, 5, figsize=(17, 5), sharey="row")
for row, (R, lab) in enumerate([(hard, "hard prompt: 2/8 right"), (easy, "easy prompt: 7/8 right")]):
    for col, e in enumerate(ests):
        A = llm.advantages(llm.RECIPES[e], R, 8).numpy()
        ax = axes[row, col]
        ax.bar(range(8), A, color=[viz.PALETTE[0] if r else viz.PALETTE[7] for r in R], width=0.65)
        ax.axhline(0, color=viz.INK2, lw=0.8)
        ax.set_xticks(range(8), ["✓" if r else "✗" for r in R])
        ax.grid(axis="x", visible=False)
        if row == 0: ax.set_title(e)
        if col == 0: ax.set_ylabel(lab, fontsize=9)
plt.suptitle("Advantage of each of 8 answers (blue = right, red = wrong)", x=0.01, ha="left", fontweight="bold")
plt.tight_layout(); plt.show()"""),
    ("markdown", r"""Read the columns:
- **GRPO** shouts on the easy prompt: its lone failure gets −2.5, because dividing by a small std amplifies it.
  That's the "difficulty bias" Dr. GRPO removes.
- **QAE** is *sparse*: on the hard prompt the failures get exactly 0 (don't punish what you can't yet do); on the
  easy prompt the successes get 0 (nothing left to learn there).
- **Pass@k** barely punishes wrong answers on the easy prompt: in a team of 4, the team is almost surely right
  anyway. That's what keeps the model **diverse**, and it's the subject of the next section.

## 2 · Staying curious: entropy collapse and pass@k

The best-known finding of 2025 (Yue et al., *Does RL really incentivize reasoning beyond the base model?*):
RL raises **pass@1** (first try right) but often **lowers pass@k** for large k. The model learns to give its one
favourite answer and forgets alternatives. Its **entropy** (how spread out its choices are) collapses.
Four 2025 fixes, all implemented here:

| Recipe | Mechanism |
|---|---|
| `grpo` (β = 0.04) | a KL leash to the base model keeps it close, and diverse |
| `dapo` | no KL, clip-higher. The strongest pass@1, and it collapses entropy (the baseline to beat) |
| `clip_cov` / `kl_cov` (Cui et al.) | entropy drops when tokens with high **covariance(log-prob, advantage)** get pushed up; freeze or leash a few of those tokens |
| `passk` (Chen et al.) | train for the pass@k reward directly (team of 4) |
| `qae` | the quantile baseline from §1 |"""),
    ("code", r"""t = time.time()
explore = {name: runs(name) for name in ["grpo", "dapo", "clip_cov", "kl_cov", "passk", "qae"]}
final = {n: [llm.evaluate(r.policy, task, k=16) for r in rs] for n, rs in explore.items()}
print(f"{time.time() - t:.0f}s")
fig, axes = plt.subplots(1, 3, figsize=(18, 4.3), gridspec_kw={"width_ratios": [1, 1, 1.1]})
viz.curves(axes[0], {n: xy(rs) for n, rs in explore.items()}, fmt=lambda v: f"{v:.2f}")
axes[0].set(title="pass@1 during training", xlabel="RL step", ylabel="success")
viz.curves(axes[1], {n: ([r.curve("entropy")[0] for r in rs], [viz.smooth(r.curve("entropy")[1], 10) for r in rs])
                     for n, rs in explore.items()}, fmt=lambda v: f"{v:.2f}")
axes[1].set(title="entropy of the policy (nats per token)", xlabel="RL step")
ax = axes[2]
ax.scatter([b0["success"]], [b0["distinct"]], s=90, color=viz.INK, zorder=3)
ax.annotate("base", (b0["success"], b0["distinct"]), xytext=(6, -12), textcoords="offset points", fontsize=9)
for i, (n, f) in enumerate(final.items()):
    p1, dv = np.mean([x["success"] for x in f]), np.mean([x["distinct"] for x in f])
    ax.annotate("", (p1, dv), (b0["success"], b0["distinct"]),
                arrowprops=dict(arrowstyle="-|>", color=viz.color(i), lw=1.6, alpha=0.8))
    ax.scatter([p1], [dv], s=60, color=viz.color(i), zorder=3)
    ax.annotate(n, (p1, dv), xytext=(6, 4), textcoords="offset points", fontsize=9)
ax.set(title="Where each recipe moved the model", xlabel="pass@1 (first try right)",
       ylabel="different right answers in 32 tries")
plt.tight_layout(); plt.show()
display(pd.DataFrame({n: {"pass@1": np.mean([x["success"] for x in f]), "pass@16": np.mean([x["pass@16"] for x in f]),
                          "distinct right answers / 32 tries": np.mean([x["distinct"] for x in f]),
                          "final entropy": np.mean([r.history[-1]["entropy"] for r in explore[n]])}
                      for n, f in final.items()}).T.round(3))"""),
    ("markdown", r"""**What to look for.** Two measures of diversity are in the table: pass@16 (is *any* of 16 tries right?) and the
number of **different** right answers in 32 tries. The task has many right answers per target (9 + 3 = 4 + 8 = 12),
so a healthy model keeps several of them; a collapsed one repeats one favourite.

- **DAPO** climbs fast on pass@1 while entropy, pass@16 and the number of different answers all fall *below the base
  model*. That's the narrowing effect, reproduced ✅.
- **GRPO with its KL leash** keeps the most diversity and learns slowest. That's the classic trade.
- **Pass@k training** is the recipe that gains pass@1 *and* keeps (often raises) the number of different right
  answers ✅. That's the paper's claim.
- **Clip-Cov / KL-Cov** keep entropy above DAPO's for most of the run. Whether that keeps *different answers* varies
  from run to run: Clip-Cov sometimes keeps as many as GRPO, KL-Cov usually collapses like DAPO ➖. The paper's effect
  is measured over thousands of steps on 7B+ models.
- **QAE** ➖ is the most seed-sensitive recipe here: sometimes the best pass@1, usually the most collapsed. That's
  what its sparse, two-regime advantages (§1) would predict. Run `SEEDS=4` before believing any single result.

**The takeaway for real runs:** watch **entropy and pass@k**, not just reward. A rising pass@1 with a falling
pass@k means you're sharpening, not discovering.

## 3 · Forking tokens: which words actually matter?

Wang et al. (2025) found that in reasoning traces **~80% of tokens are near-deterministic** and a few
**high-entropy "forking" tokens** ("wait", "however", the choice of method) decide where the reasoning goes. Training
*only* on the top 20% entropy tokens matched or beat full training on large models. Here's our model's version:"""),
    ("code", r"""import random as _r
bb = llm.sample(base, task, task.sample_values(2048, _r.Random(0)))
with torch.no_grad():
    _, lp_all, _ = llm.token_logps(base, bb)
ent = -(lp_all.exp() * lp_all).sum(-1)
fork = runs("forking")
fig, axes = plt.subplots(1, 2, figsize=(15, 3.8))
vals = ent[bb.mask.bool()].numpy()
axes[0].hist(vals, bins=50, color=viz.PALETTE[0])
thr = np.quantile(vals, 0.8)
axes[0].axvline(thr, color=viz.PALETTE[1], lw=2)
axes[0].text(thr, axes[0].get_ylim()[1] * 0.9, "  top 20%: the forking tokens", color=viz.PALETTE[1], fontsize=9)
axes[0].set(title="Entropy of every token the base model wrote", xlabel="entropy (nats)", ylabel="tokens")
viz.curves(axes[1], {"dapo (all tokens)": xy(explore["dapo"]), "forking (top-20% entropy only)": xy(fork)},
           fmt=lambda v: f"{v:.2f}")
axes[1].set(title="Train on every token vs only the forking tokens", xlabel="RL step", ylabel="pass@1")
plt.tight_layout(); plt.show()
pos = [(ent[:, t][bb.mask[:, t].bool()]).mean().item() for t in range(task.L)]
print("mean entropy by answer position:", " ".join(f"{p:.2f}" for p in pos))"""),
    ("markdown", r"""**Verdict ❌ at this scale, and the paper predicts it.** Our model's token entropies are *not* 80/20: almost
every digit is a real choice (the histogram has no big low-entropy spike), so throwing away 80% of the gradient
just slows learning. The paper's own data shows the benefit **grows with model size** (strong at 32B, weaker at
8B). The mechanism needs a model whose text is mostly predictable filler. A good example of an idea that is correct
and still not universal.

## 4 · Off-policy and asynchronous RL: learning from a stale sampler

In production, generation (vLLM) and training (FSDP/Megatron) run **at the same time on different GPUs**. The
sampler only gets fresh weights every few steps, so the data is **stale**: it comes from an older policy.
`llm.train(..., lag=K)` simulates a sampler that syncs every K+1 steps.

- **GRPO/PPO-style ratios** treat staleness with importance ratios and clipping. As data gets staler more tokens
  are clipped, and those tokens contribute nothing.
- **OAPL** (Ritter et al., Feb 2026 · *implemented from the abstract*) drops ratios entirely. From the closed-form
  optimum of KL-regularised RL, π* ∝ π_lag · exp(r/β), it regresses `β·log(π/π_lag)` onto `r − V*`, with
  `V* = β·log mean exp(r/β)` over the group. Every token always contributes."""),
    ("code", r"""lags = [0, 2, 6] + ([12] if BIG else [])
async_res = {(m, L): runs(m, lag=L) for m in ["grpo", "oapl"] for L in lags}
fig, axes = plt.subplots(1, 3, figsize=(18, 3.9))
for i, m in enumerate(["grpo", "oapl"]):
    axes[0].plot(lags, [np.mean([r.final for r in async_res[(m, L)]]) for L in lags], "o-", color=viz.color(i), label=m)
    axes[1].plot(lags, [np.mean([np.mean([h.get("clipped", 0) for h in r.history]) for r in async_res[(m, L)]])
                        for L in lags], "o-", color=viz.color(i), label=m)
axes[0].set(title="Final pass@1 vs staleness (equal number of steps)", xlabel="sampler lag (steps)", ylabel="pass@1")
axes[1].set(title="Tokens outside the clip range", xlabel="sampler lag (steps)", ylabel="fraction")
for a in axes[:2]: a.legend()
# a TIME model, not a measurement: generating and training take one unit each. Synchronous RL waits for both;
# asynchronous RL overlaps them, so each step costs one unit, at the price of stale data.
ax = axes[2]
for i, (m, L, lab) in enumerate([("grpo", 0, "GRPO, synchronous"), ("grpo", lags[1], f"GRPO, async (lag {lags[1]})"),
                                 ("oapl", lags[1], f"OAPL, async (lag {lags[1]})")]):
    cost = 2.0 if L == 0 else 1.0
    xs, ys = xy(async_res[(m, L)])
    ax.plot(np.array(xs[0]) * cost, np.mean(ys, 0), color=viz.color(i), label=lab)
ax.set(title="Same runs against modelled wall-clock time", xlabel="time (units)", ylabel="pass@1"); ax.legend()
plt.tight_layout(); plt.show()"""),
    ("markdown", r"""**Verdict ➖.**
- *Reproduced:* staleness costs **sample efficiency** for every method, and the clipped fraction grows with lag.
  GRPO silently throws away more and more of its data.
- *Reproduced (modelled):* even so, **asynchronous training wins on wall-clock** when generation and training
  overlap, which is why every large lab runs it.
- *Not reproduced:* OAPL beating GRPO under lag. In our toy, OAPL ≈ GRPO at lag 0 and is no more lag-tolerant. The
  paper reports lags of up to 400 updates on code generation, at a scale where per-token ratios get extremely noisy.
  That regime is far from 30k parameters. Our implementation follows the abstract; the exact loss may differ.

## 5 · Spending the rollout budget: how many answers per prompt?

Generation is most of the cost of RL. With a fixed budget of B × G = 128 answers per step, should you ask
**16 prompts × 8 answers** or **4 prompts × 32**? The *IsoCompute Playbook* (Mar 2026 · *abstract*) reports that
the best G **grows with the budget and then plateaus**. And a group that is all-right or all-wrong has zero
advantage everywhere: wasted compute. *Goldilocks* curricula (2026) pick prompts the model solves about half the
time, which is where p(1−p) is largest."""),
    ("code", r"""budgets = [128] + ([512] if BIG else [])
Gs = [2, 4, 8, 16, 32]
iso = {(bud, G): runs("drgrpo", G=G, B=bud // G) for bud in budgets for G in Gs}
cur = {c: runs("grpo", curriculum=c) for c in ["uniform", "goldilocks"]}
fig, axes = plt.subplots(1, 3, figsize=(18, 3.9))
for i, bud in enumerate(budgets):
    axes[0].plot(Gs, [np.mean([r.final for r in iso[(bud, G)]]) for G in Gs], "o-", color=viz.color(i),
                 label=f"{bud} answers / step")
    axes[1].plot(Gs, [np.mean([np.mean([h["zero_std"] for h in r.history]) for r in iso[(bud, G)]]) for G in Gs],
                 "o-", color=viz.color(i), label=f"{bud} answers / step")
for a, t in zip(axes[:2], ["Final pass@1 at a fixed budget", "Groups with no signal (all same reward)"]):
    a.set_xscale("log", base=2); a.set_xticks(Gs, [str(g) for g in Gs]); a.set(title=t, xlabel="G = answers per prompt")
    a.legend()
viz.curves(axes[2], {c: xy(rs) for c, rs in cur.items()}, fmt=lambda v: f"{v:.2f}")
axes[2].set(title="Uniform prompts vs Goldilocks curriculum", xlabel="RL step", ylabel="pass@1")
plt.tight_layout(); plt.show()
for c, rs in cur.items():
    print(f"{c:>10}: {np.mean([np.mean([h['zero_std'] for h in r.history]) for r in rs]):.0%} of groups wasted")"""),
    ("markdown", r"""**Verdict ➖, and instructive.** The trade-off is plain to see: small G wastes most groups (all answers agree,
so the advantage is 0), while large G spends the whole budget on very few prompts. The sweet spot is in between
(typically G = 4–8 at this budget). Run with `BIG=True` to see whether it moves right with a 4× budget, as the paper
reports. The **curriculum** cuts the share of wasted groups, but this task's difficulty barely varies across
prompts, so there's little to select and success is unchanged. Curricula pay off when the prompt pool mixes trivial
and impossible problems, as real math datasets do.

## 6 · RL without labels: TTRL's majority vote

**TTRL** (Zuo et al. 2025): no answer key at all. Sample G answers, declare the **most common answer** right, and
train on that. It works when the majority is usually right and errors are scattered. We use a task with exactly one
right answer, **addition** (`a + b`), and a model that's right about 84% of the time and 94% by majority vote, so
there's headroom to gain."""),
    ("code", r"""add = llm.Addition()
add_base = llm.sft(add, steps=3000)
print("addition model:", llm.evaluate(add_base, add))
ttrl = {rw: [llm.train(add, add_base, "drgrpo", steps=STEPS, seed=s, reward=rw, lr=3e-4) for s in range(SEEDS)]
        for rw in ["verifier", "majority"]}
fig, axes = plt.subplots(1, 2, figsize=(15, 3.8))
viz.curves(axes[0], {"true labels (verifier)": xy(ttrl["verifier"]), "majority vote (TTRL)": xy(ttrl["majority"])},
           fmt=lambda v: f"{v:.2f}")
axes[0].set(title="Addition accuracy while training", xlabel="RL step", ylabel="accuracy")
viz.curves(axes[1], {"label accuracy of the vote": ([r.curve("label_acc")[0] for r in ttrl["majority"]],
                                                     [viz.smooth(r.curve("label_acc")[1], 10) for r in ttrl["majority"]])},
           fmt=lambda v: f"{v:.2f}")
axes[1].set(title="How often the majority's label is actually right", xlabel="RL step", ylim=(0.5, 1.02))
plt.tight_layout(); plt.show()
# where does the vote go wrong?
b = llm.sample(add_base, add, [v for v in add.sample_values(300, _r.Random(5)) for _ in range(8)])
maj = llm.majority_rewards(add, b, 8)
wrong = [(b.values[i * 8], add.key(b.gen[i * 8 + int(maj[i * 8:(i + 1) * 8].argmax())].tolist()))
         for i in range(300) if maj[i * 8:(i + 1) * 8].sum() > 0
         and (maj[i * 8:(i + 1) * 8] * b.reward[i * 8:(i + 1) * 8]).sum() == 0][:8]
print("prompts where the majority agrees on a WRONG answer:")
for (a_, b_), k in wrong:
    print(f"  {a_} + {b_} = {a_ + b_}   majority says {''.join(map(str, k))}")"""),
    ("markdown", r"""**Verdict ❌ here, for an instructive reason.** Label-free training *drifts down* while the verifier version
climbs, even though the vote is right for most samples. The printout shows why: our model's mistakes are
**systematic**. It lands one off in the ones digit the same way every time (55 + 9 → 65, 48 + 9 → 56), so on exactly
the prompts where learning
could happen, the majority confidently agrees on the wrong answer, and TTRL **reinforces the bug.** TTRL's gains on
math benchmarks rely on errors being scattered, so that wrong answers split their votes. **Before trusting
label-free RL, measure the vote's accuracy on a small labelled slice**, as the right panel does, and stop if it
falls.

## 7 · Agents: who gets credit in a 20-step episode?

An LLM agent searches, reads, calls tools, and only at the end learns whether the task succeeded. GRPO gives
**every step** of a successful episode the same credit, detours included. **GiGPO** (Feng et al. 2025) uses the fact
that agents **revisit the same states** (the same page, the same tool output): steps from an identical "anchor"
state, across the G episodes, are compared with each other. That's per-step credit with no critic. The agent here
is a small policy network in a grid world. States repeat, just as web pages and tool results do."""),
    ("code", r"""agent_res = {}
for layout in ["lava", "four_rooms"]:
    for m in ["grpo", "gigpo"]:
        agent_res[(layout, m)] = [agentic.train(layout, m, iters=150, seed=s) for s in range(SEEDS)]
fig, axes = plt.subplots(1, 3, figsize=(18, 3.9))
for ax, layout in zip(axes[:2], ["lava", "four_rooms"]):
    series = {}
    for m in ["grpo", "gigpo"]:
        rs = agent_res[(layout, m)]
        series[m.upper() if m == "grpo" else "GiGPO"] = ([[h["iter"] for h in r["history"] if "eval" in h] for r in rs],
                                                          [[h["eval"] for h in r["history"] if "eval" in h] for r in rs])
    viz.curves(ax, series, fmt=lambda v: f"{v:.2f}")
    ax.set(title=f"{layout}: success from random starts", xlabel="iteration (4 starts × 8 episodes)", ylim=(0, 1.05))
# how often do states repeat inside one group of 8 episodes? (that's what GiGPO feeds on)
env = agent_res[("four_rooms", "gigpo")][0]["env"]
eps = agentic.rollouts(env, agentic.AgentPolicy(env.n_states), [env.index(*env.start)], 8, 40, _r.Random(0))
counts = np.zeros(env.n_states)
for tr in eps:
    for s_, _, _ in tr:
        counts[s_] += 1
viz.grid(axes[2], env, values=counts, vmin=-counts.max(), vmax=counts.max(), show_values=True, value_fmt="{:.0f}",
         title="Visits per state in ONE group of 8 episodes: anchors")
plt.tight_layout(); plt.show()"""),
    ("markdown", r"""**Verdict ✅.** GiGPO reaches high success in fewer iterations than GRPO, clearly on `four_rooms` (where long
detours are common) and slightly on `lava`, with the same rollouts and no critic. The right panel shows why it works: with 8 random episodes from the same start, states get revisited
dozens of times, and every revisit is a free comparison. The 2026 follow-ups (GAGPO, A²TGPO) handle the case
where states *never* repeat exactly, as in free-form text, by matching similar turns instead.

## 8 · Build your own recipe

Every brick composes. Some combinations below were never published. Change them, add your own, and re-run."""),
    ("code", r"""mine = {
    "dapo + kl_cov": llm.RECIPES["dapo"].but(name="dapo + kl_cov", cov="kl_cov"),
    "passk + clip-higher + dynamic sampling": llm.RECIPES["passk"].but(name="passk + DAPO bits", dynamic_sampling=True),
    "drgrpo + ProRL resets": llm.RECIPES["drgrpo"].but(name="drgrpo + ProRL", beta=0.04, ref_reset_every=40),
}
custom = {n: runs(r) for n, r in mine.items()}
fig, ax = plt.subplots(figsize=(10, 3.8))
viz.curves(ax, {**{n: xy(rs) for n, rs in custom.items()}, "dapo (reference)": xy(explore["dapo"])},
           fmt=lambda v: f"{v:.2f}")
ax.set(title="Your recipes vs DAPO", xlabel="RL step", ylabel="pass@1"); plt.tight_layout(); plt.show()"""),
    ("markdown", "## 9 · Scoreboard: every run in this notebook"),
    ("code", r"""rows = []
for (name, kw), rs in ALL.items():
    rows.append({"recipe": name, "settings": ", ".join(f"{k}={v}" for k, v in kw) or "default",
                 "final pass@1": np.mean([r.final for r in rs]),
                 "final entropy": np.mean([r.history[-1].get("entropy", np.nan) for r in rs])})
board = pd.DataFrame(rows).sort_values("final pass@1", ascending=False).reset_index(drop=True)
fig, ax = plt.subplots(figsize=(10, 0.32 * len(board) + 1))
labels = [f"{r.recipe}  [{r.settings}]" if r.settings != "default" else r.recipe for r in board.itertuples()]
viz.hbars(ax, labels, list(board["final pass@1"]))
ax.axvline(b0["success"], color=viz.INK2, ls="--", lw=1)
ax.set(title=f"Final pass@1 (base model {b0['success']:.2f}, dashed)", xlabel="pass@1")
plt.tight_layout(); plt.show()
board.round(3)"""),
    ("markdown", r"""## What you learned

| Paper (year) | Claim | Here, at toy scale |
|---|---|---|
| Yue et al. (2025) | RL narrows pass@k | ✅ DAPO: pass@1 ↑, pass@16 ↓, entropy → 0 |
| Pass@k training (2025) | training on pass@k keeps diversity | ✅ pass@1 up *and* different right answers kept |
| Clip-Cov / KL-Cov (2025) | controlling high-covariance tokens prevents collapse | ➖ entropy kept above DAPO, diversity not reliably |
| QAE (2025) | quantile baseline stabilises training | ➖ sparse as claimed; strongly seed-dependent here |
| Forking tokens (2025) | top-20% entropy tokens are enough | ❌ our model has no "filler" tokens; the paper says gains grow with size |
| OAPL (2026) | ratio-free off-policy RL tolerates large lags | ❌ not at this scale (from the abstract); ✅ staleness costs samples, async wins on wall-clock |
| IsoCompute (2026) | optimal G grows with budget, then plateaus | ➖ the trade-off and a sweet spot are visible; try `BIG=True` |
| Goldilocks curricula (2026) | prompts near 50% success carry the signal | ➖ fewer wasted groups, no gain on this uniform-difficulty task |
| TTRL (2025) | majority vote can replace labels | ❌ systematic errors get reinforced. Check the vote's accuracy first |
| GiGPO (2025) | anchor-state grouping gives per-step credit | ✅ faster than GRPO (clearly on four_rooms) |

**Three habits worth keeping from all of this:**
1. **Log entropy and pass@k**, not just mean reward.
2. **Count wasted groups** (zero-variance groups) and **clipped tokens**: they are compute you paid for and threw away.
3. **Validate your reward signal** (vote accuracy, verifier bugs) before scaling. RL optimises exactly what you
   reward, including your bugs.

**Next:** *RL agent: cheapest stay* applies GRPO to a real LLM agent with tools, and *Nemotron RL recipe* shows a
production recipe end to end.

### References
Every method above, with its arXiv id, is in `pocketrl.cards.CARDS`:"""),
    ("code", r"""pd.DataFrame([{"method": c["name"], "when": c["date"], "arXiv / ref": c["arxiv"] or c["ref"],
               "implemented from": c["source"], "in pocketrl": c["where"]} for c in cards.CARDS])"""),
]

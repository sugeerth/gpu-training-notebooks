"""Cells of RL_101_Treats_And_Slot_Machines.ipynb (built by tools/make_rl_notebooks.py)."""

TITLE = "RL_101_Treats_And_Slot_Machines"
GPU = False

INSTALL = r"""#@title Install `pocketrl`, the small RL framework every notebook in this series runs on
import importlib.util, os, subprocess, sys
if os.path.isfile("pocketrl/pocketrl/__init__.py"):     # inside a clone of the repo: use its copy
    sys.path.insert(0, os.path.abspath("pocketrl"))
if importlib.util.find_spec("pocketrl") is None or importlib.util.find_spec("pocketrl").origin is None:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
                           "git+https://github.com/sugeerth/gpu-training-notebooks.git#subdirectory=pocketrl"])
import numpy as np, matplotlib.pyplot as plt, torch
import pocketrl
from pocketrl import viz
viz.style()
torch.set_num_threads(2)
print("pocketrl", pocketrl.__version__, "· CPU is plenty for this notebook")"""

SERIES = r"""| # | Notebook | The big idea |
|---|---|---|
| 101 | **Treats and slot machines** | trial and error, explore vs exploit, the policy gradient |
| 102 | Grid worlds and values | planning ahead: values, Bellman, Q-learning |
| 103 | Deep RL on CartPole | when tables are too big: DQN, REINFORCE, actor-critic, PPO |
| ⋯ | RL post-training explained | the same ideas on language models: GRPO, DAPO, GSPO, DPO ... |
| ⋯ | RL frontier 2026, implemented | the newest papers, each one a brick you can switch on |
| ⋯ | RL agent: cheapest stay | a real LLM agent using tools, trained with GRPO |"""

CELLS = [
    ("markdown", r"""# RL 101 · Treats and slot machines

> **Reinforcement learning is learning by trying things and noticing what gets rewarded.**
> A puppy learns "sit" from treats. A child learns which playground slide is the fastest. A language model learns
> to solve math problems by being told *right* or *wrong*. They all run the same loop:

```
          ┌──────────────── 1. the agent picks an ACTION ───────────────┐
          │                                                             ▼
     ╔═════════╗                                                  ╔═════════╗
     ║  AGENT  ║                                                  ║  WORLD  ║
     ║ (puppy) ║                                                  ║ (you)   ║
     ╚═════════╝                                                  ╚═════════╝
          ▲                                                             │
          └──── 2. the world answers: what happened + a REWARD ─────────┘
                3. the agent changes its habits a little. Repeat forever.
```

| Word | For a child | For a grown-up |
|---|---|---|
| **agent** | the one who is learning | the policy being trained |
| **action** | what it does | a choice from the action space |
| **reward** | a treat (or no treat) | a number the agent wants to maximise |
| **policy** | its habits | π(action ∣ situation), a probability for each choice |
| **value** | how good something *probably* is | the expected future reward |
| **explore / exploit** | try something new / do your favourite | gather information / use it |

This notebook has one situation and a few choices. That is the simplest RL problem there is,
and yet every idea that trains today's reasoning models already appears in it.

**Where this goes:**

""" + SERIES),
    ("code", INSTALL),
    ("markdown", r"""## 1 · Five candy machines

Five machines. Each one gives a candy with some chance, but **you can't see the chances**, only what happens
when you pull. Which one should you pull?

The true chances are listed below so *we* can grade the agents. The agents never see them."""),
    ("code", r"""from pocketrl import bandits as B

TRUE = [0.20, 0.45, 0.50, 0.70, 0.30]           # machine 3 is the best: 70% candy
machines = B.Bandit(TRUE, seed="you")

# Your turn: pull a machine by changing the number and re-running this cell.
pulls = [machines.pull(3) for _ in range(10)]
print("10 pulls of machine 3 gave:", pulls, "→", sum(pulls), "candies")

fig, ax = plt.subplots(figsize=(7, 2.6))
ax.bar(range(5), TRUE, color=viz.PALETTE[0], width=0.6)
for i, p in enumerate(TRUE):
    ax.text(i, p + 0.02, f"{p:.0%}", ha="center", fontsize=9)
ax.set_xticks(range(5), [f"machine {i}" for i in range(5)]); ax.set_ylim(0, 0.85)
ax.set_title("The secret: chance of candy per machine (agents never see this)")
ax.grid(axis="x", visible=False); plt.show()"""),
    ("markdown", r"""## 2 · The greedy kid gets stuck

The simplest plan: *keep a running average of what each machine paid, always pull the best-looking one.*

```
estimate[machine] ← estimate + (candy − estimate) / number_of_pulls      ← a running average
```

Watch one greedy kid play 60 rounds. The dashed lines are the truth, and the bars are what the kid *believes*."""),
    ("code", r"""log = B.run(TRUE, B.Greedy(), steps=60, runs=1, record=True, seed=3)
fig, ax = plt.subplots(figsize=(7, 3))

def draw(i):
    s = log["trace"][i]
    ax.clear()
    ax.bar(range(5), s["q"], color=[viz.PALETTE[1] if j == s["arm"] else viz.PALETTE[0] for j in range(5)], width=0.6)
    ax.hlines(TRUE, np.arange(5) - 0.3, np.arange(5) + 0.3, colors=viz.INK2, linestyles="dashed", lw=1)
    for j in range(5):
        ax.text(j, 1.02, f"{int(s['n'][j])} pulls", ha="center", fontsize=8, color=viz.INK2)
    ax.set_ylim(0, 1.12); ax.set_xticks(range(5), [f"m{j}" for j in range(5)])
    ax.set_title(f"Greedy kid, round {i + 1}: pulled m{s['arm']} → {'candy!' if s['r'] else 'nothing'}")
    ax.grid(axis="x", visible=False)

viz.animate(fig, draw, range(60), interval=150)"""),
    ("markdown", r"""The kid found *a* machine that paid once and never looked back. Nothing guarantees it's the best one,
because the kid **never explores**. Averaged over many kids, greedy picks the best machine well under half the time.

## 3 · Three ways to be curious

| Strategy | The idea | In one line |
|---|---|---|
| **ε-greedy** | usually your favourite, sometimes (ε = 10%) a random machine | `random() < ε ? random machine : best` |
| **UCB** | be *optimistic* about machines you haven't tried much | `estimate + c·√(2 ln t / pulls)` |
| **Thompson sampling** | keep a *belief* about each machine and roll the dice with it | sample a guess per machine, pull the best guess |

We grade them by **regret**, *the candy you missed* compared with always pulling the best machine. Lower is better.
Each curve averages 200 independent kids."""),
    ("code", r"""agents = [B.Greedy(), B.Greedy(optimistic=1.0), B.EpsilonGreedy(0.1), B.UCB(1.0), B.Thompson()]
results = {a.name: B.run(TRUE, a, steps=1000, runs=200) for a in agents}

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
viz.curves(axes[0], {n: (np.arange(1000), r["regret"]) for n, r in results.items()}, fmt=lambda v: f"{v:.0f}")
axes[0].set(title="Regret: candy missed so far (lower is better)", xlabel="pulls", ylabel="candies missed")
viz.curves(axes[1], {n: (np.arange(1000), viz.smooth(r["optimal"]))
                     for n, r in results.items()}, fmt=lambda v: f"{v:.0%}")
axes[1].set(title="How often the best machine is pulled", xlabel="pulls", ylim=(0, 1.05))
plt.tight_layout(); plt.show()"""),
    ("markdown", r"""**Read it like this:**
- **Greedy** stays flat: its regret grows in a straight line forever, because it locked onto the wrong machine.
- **ε-greedy** finds the best machine but keeps wasting 10% of its pulls on random ones, so its regret keeps a slope.
- **UCB** and **Thompson** explore *where it's useful*. Their regret curves bend over: they stop paying for curiosity
  once they're sure.
- **Optimistic greedy** is a neat trick: start believing every machine is amazing, and disappointment does the exploring.

### Watch Thompson sampling think

Each curve is the agent's **belief** about one machine (a Beta distribution: *"the chance is probably about here"*).
Wide curves mean *"not sure yet"*. Every round, it draws one guess from each belief and pulls the best guess,
so uncertain machines still get tried now and then, and good machines more and more."""),
    ("code", r"""log = B.run(TRUE, B.Thompson(), steps=300, runs=1, record=True, seed=2)
xs = np.linspace(0, 1, 300)
from math import lgamma
def beta_pdf(x, a, b):
    return np.exp((a - 1) * np.log(x + 1e-12) + (b - 1) * np.log(1 - x + 1e-12) + lgamma(a + b) - lgamma(a) - lgamma(b))

fig, ax = plt.subplots(figsize=(8, 3.6))
frames = [0, 1, 2, 3, 5, 8, 12, 18, 25, 35, 50, 70, 100, 140, 200, 299]
def draw(k):
    i = frames[k]
    a, b = log["trace"][i]["ab"]
    ax.clear()
    top = max(beta_pdf(xs, a[j], b[j]).max() for j in range(5))
    for j in range(5):
        y = beta_pdf(xs, a[j], b[j])
        ax.plot(xs, y, color=viz.PALETTE[j], lw=2)
        ax.fill_between(xs, y, alpha=0.08, color=viz.PALETTE[j])
        ax.axvline(TRUE[j], color=viz.PALETTE[j], ls=":", lw=1)
        ax.text(xs[np.argmax(y)], y.max() + top * 0.03, f"m{j} ({int(a[j] + b[j] - 2)})", ha="center", fontsize=8)
    ax.set(xlim=(0, 1), ylim=(0, top * 1.15), xlabel="chance of candy", yticks=[],
           title=f"Thompson's beliefs after {i + 1} pulls  (dotted = truth, (n) = pulls)")
viz.animate(fig, draw, range(len(frames)), interval=450)"""),
    ("markdown", r"""## 4 · Learning *habits* directly: the policy gradient

So far every agent learned **values** ("machine 3 pays 70%") and then picked from them. There's another way,
and it's the one that trains language models: **learn the habits directly**.

The agent keeps a *preference* `h` for each machine and turns preferences into probabilities with a softmax.
After each pull:

```
h  ←  h  +  lr · (candy − baseline) · (one_hot(pulled) − probabilities)
```

In words: **if the result beat what you expected (the baseline), make that choice more likely, and the others less.**
That's the **policy gradient** (REINFORCE, 1992). GRPO, which trained DeepSeek-R1, is this line with a
language model choosing *tokens* instead of machines, and the **average reward of a group of answers** as the baseline.

Below, the stacked area is the agent's habits over time: how likely each machine is to be pulled."""),
    ("code", r"""log = B.run(TRUE, B.GradientBandit(lr=0.1), steps=1500, runs=1, record=True, seed=2)
P = np.array([s["probs"] for s in log["trace"]])
fig, ax = plt.subplots(figsize=(10, 3.4))
ax.stackplot(np.arange(len(P)), P.T, colors=viz.PALETTE[:5], alpha=0.9, edgecolor="white", linewidth=0.3)
for j in range(5):
    if P[-1, j] > 0.05:                       # label the bands that are still visible at the end
        ax.text(len(P) + 10, P[-1, :j].sum() + P[-1, j] / 2, f"m{j} ({TRUE[j]:.0%})", va="center", fontsize=9)
for j in range(5):                            # and every band where it starts
    ax.text(5, P[0, :j].sum() + P[0, j] / 2, f"m{j}", va="center", fontsize=8, color="white")
ax.set(xlim=(0, len(P)), ylim=(0, 1), xlabel="pulls", ylabel="probability of pulling",
       title="A policy learning its habits: the best machine (m3) takes over")
ax.grid(False); plt.show()"""),
    ("markdown", r"""### Why the baseline matters (the most important trick in all of RL)

Now make every machine pay **4 extra candies** on every pull. Nothing about which machine is *best* changes.
- *With* a baseline, the agent asks *"better than expected?"* and is unaffected.
- *Without* one, every pull looks good (+4!), so whatever it happens to pull gets reinforced.

This is why GRPO subtracts the group mean, PPO subtracts a learned critic, and RLOO subtracts the other samples' mean."""),
    ("code", r"""res = {}
for bl in (True, False):
    for off in (0, 4):
        a = B.GradientBandit(lr=0.1, baseline=bl)
        res[f"{'with' if bl else 'no'} baseline, +{off} candy"] = B.run(TRUE, a, steps=1000, runs=150, offset=off)
fig, ax = plt.subplots(figsize=(9, 3.8))
cols = {k: viz.PALETTE[i] for i, k in enumerate(res)}
viz.curves(ax, {k: (np.arange(1000), viz.smooth(r["optimal"])) for k, r in res.items()},
           colors=cols, fmt=lambda v: f"{v:.0%}")
ax.set(title="Shift every reward by +4: only the agent WITHOUT a baseline breaks",
       xlabel="pulls", ylabel="best machine pulled", ylim=(0, 1.05))
plt.tight_layout(); plt.show()"""),
    ("markdown", r"""## 5 · The same loop, all the way up to language models

| Here | In a language model (GRPO, DAPO ...) |
|---|---|
| 5 machines | ~150,000 possible next tokens, at every step of the answer |
| one pull | one sampled answer (hundreds of tokens) |
| candy (0 or 1) | the verifier says the final answer is right (1) or wrong (0) |
| baseline = running average | baseline = **average reward of 8–16 answers to the same question** |
| preferences `h` | the model's weights (billions of them) |
| exploration (ε, UCB, Thompson) | sampling temperature, entropy, clip-higher, Pass@k training ... (see *RL frontier 2026*) |

### What you learned
1. RL = act, get a reward, adjust. **Rewards say how good, not what to do**, so the agent has to try things.
2. **Explore vs exploit** is the first hard problem. Smart curiosity (UCB, Thompson) beats random curiosity (ε-greedy).
3. You can learn **values** (how good is each choice) or **policies** (which choice to make) directly.
4. A **baseline** turns "was this good?" into "was this *better than expected*?", and every modern method uses one.

### Check yourself
- Why does optimistic greedy explore even though it's greedy?
- What happens to ε-greedy's regret if ε = 0.5? Try it: change `B.EpsilonGreedy(0.1)` above.
- In the baseline experiment, what if the offset were **−4**? Predict, then run it.

**Next: RL 102 · Grid worlds and values.** Now the agent's choices change *where it is*, and rewards come late.

*Further reading:* Sutton & Barto, *Reinforcement Learning: An Introduction* (2nd ed.), chapter 2 · Auer, Cesa-Bianchi
& Fischer 2002 (UCB1) · Russo et al. 2018, *A Tutorial on Thompson Sampling* (arXiv 1707.02038) · Williams 1992 (REINFORCE)."""),
]

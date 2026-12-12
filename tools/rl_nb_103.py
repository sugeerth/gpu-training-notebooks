"""Cells of RL_103_Deep_RL_CartPole.ipynb (built by tools/make_rl_notebooks.py)."""

from rl_nb_101 import INSTALL

TITLE = "RL_103_Deep_RL_CartPole"
GPU = False

CELLS = [
    ("markdown", r"""# RL 103 · Deep RL: when the table is too big

A grid world has a few dozen squares, so a table of values fits. **CartPole** doesn't: its state is four real
numbers (cart position, cart speed, pole angle, pole speed), so there are infinitely many states. The fix is the
idea behind every modern RL system, LLMs included:

> **Replace the table with a neural network.** It reads the state and outputs values, or action probabilities,
> and similar states automatically get similar answers.

```
          state (4 numbers)                       ┌─ value-based (DQN):   Q(s, left), Q(s, right)  → pick the max
  ┌───┐   ───────────────►  [ small network ] ──►─┤
  │ ▌ │   push left/right                         └─ policy-based (PPO):  P(left), P(right)        → sample
 ═╧═══╧═  +1 every step the pole stays up (max 500)
```

| Section | Method | Big idea |
|---|---|---|
| 1 | random | how hard is it? |
| 2 | **DQN** (2013) | Q-learning with a network + replay memory + a slow target copy |
| 3 | **REINFORCE → baseline → actor-critic** | policy gradient, and why the variance of advantages is everything |
| 4 | **PPO** (2017) | GAE advantages + a clipped update you can reuse many times: the RLHF workhorse |
| 5 | CartPole → ChatGPT | the same pieces in LLM post-training |

Everything trains on a CPU in about a minute. The physics is the classic CartPole, rewritten in numpy inside
`pocketrl.deep`, so nothing else needs installing."""),
    ("code", INSTALL),
    ("code", r"""#@title Settings { display-mode: "form" }
SEEDS = 2  # @param {type:"integer"}
DQN_STEPS = 30000  # @param {type:"integer"}
PG_STEPS = 60000  # @param {type:"integer"}"""),
    ("markdown", "## 1 · A random agent: the pole falls in about 20 steps"),
    ("code", r"""from pocketrl import deep as D

random_policy = lambda obs: np.random.randint(0, 2, len(obs))
print("random agent, mean steps balanced:", D.evaluate(random_policy, episodes=50))
frames = D.play(random_policy, seed=3)
fig, ax = plt.subplots(figsize=(6, 2.6))
viz.animate(fig, lambda i: viz.cartpole(ax, frames[i], title=f"random pushes · step {i + 1}"), range(len(frames)),
            interval=80)"""),
    ("markdown", r"""## 2 · DQN: Q-learning with a neural network

Exactly the Q-learning update from RL 102, `Q(s,a) ← r + γ·max Q(s′, ·)`, except Q is a network and "←" is a
gradient step. Done naively it diverges: the network chases a target that moves every time it learns. Two fixes
made it work on Atari (Mnih et al. 2013/2015):

- **Replay memory**: store past steps and learn from random old batches, not just the last few correlated steps.
- **Target network**: compute the target with a *frozen copy*, refreshed every few hundred steps.
- *(Double DQN, van Hasselt 2016: let the online network pick the action and the target network score it, which
  cures max's optimism. On by default.)*

Exploration is ε-greedy, starting at ε = 1 (all random) and decaying."""),
    ("code", r"""import time
t = time.time()
dqn_runs = [D.dqn(steps=DQN_STEPS, seed=s) for s in range(SEEDS)]
print(f"DQN: {time.time() - t:.0f}s for {SEEDS} seeds")
fig, ax = plt.subplots(figsize=(9, 3.6))
viz.curves(ax, {"DQN": ([[h["steps"] for h in r["history"]] for r in dqn_runs],
                        [[h["return"] for h in r["history"]] for r in dqn_runs])}, fmt=lambda v: f"{v:.0f}")
ax.set(title="DQN on CartPole: steps balanced (max 500), greedy evaluation", xlabel="environment steps",
       ylabel="steps balanced", ylim=(0, 520))
plt.tight_layout(); plt.show()"""),
    ("markdown", r"""DQN learns quickly, then often **gets worse again**. That's not a bug in this notebook; it's DQN's best-known
failure. Once the agent balances well, the replay memory fills with "everything is fine" experience, the network
forgets what falling looks like, and small changes to Q flip the greedy action in many states at once. Practical
fixes (bigger buffers, slower targets, learning-rate decay, early stopping on evaluation) exist. The deeper lesson:
**value-based methods chase a moving target**. Value-based methods rule games with discrete actions (Atari, Go via MCTS) but
are rarely used to train language models. Policy gradients are.

## 3 · Policy gradients: REINFORCE, baselines, and actor-critic

The network outputs **probabilities** of left/right directly. The update is the one from RL 101's candy machines:

```
∇ = average over steps of   advantage(t) · ∇ log π(action_t | state_t)
         advantage = REINFORCE:   return from t on                     (unbiased, very noisy)
                     + baseline:  return − average return             (same signal, less noise)
                     actor-critic: return − V(s_t), V a learned critic (less noise still: A2C)
```

The direction is the same in all three. What changes is **how noisy each step's estimate is**, and the printout
measures it: split each batch into 8 pieces, compute 8 gradients, and compare their spread to their average
(**noise-to-signal**; above 1 means the noise is bigger than the signal)."""),
    ("code", r"""pg = {}
for bl in ["none", "mean", "critic"]:
    pg[bl] = [D.reinforce(steps=PG_STEPS, baseline=bl, seed=s, record_grad_var=True) for s in range(SEEDS)]
names = {"none": "REINFORCE", "mean": "+ mean baseline", "critic": "actor-critic (A2C)"}
for k, v in pg.items():
    print(f"{names[k]:22s} gradient noise-to-signal (median over updates): {np.median(v[0]['adv_var']):.1f}")
fig, axes = plt.subplots(1, 1, figsize=(10, 3.8)); axes = [axes]
viz.curves(axes[0], {names[k]: ([[h["steps"] for h in r["history"]] for r in v],
                                [[h["return"] for h in r["history"]] for r in v]) for k, v in pg.items()},
           fmt=lambda v: f"{v:.0f}")
axes[0].set(title="Policy gradients on CartPole: steps balanced", xlabel="environment steps", ylim=(0, 520))
plt.tight_layout(); plt.show()"""),
    ("markdown", r"""**What the measurements say, honestly:**
- Every update is **noisier than it is informative** (noise-to-signal well above 1). That's normal for policy
  gradients, and the reason they need big batches.
- On CartPole the **mean baseline trims the noise only a little**: the policy's own gradient already averages out
  a constant offset over 2,048 samples. RL 101's "+4 candy" experiment showed the case where it's decisive (small
  batches, big offsets).
- **Actor-critic (A2C)** updates every 32 steps instead of every 256, bootstrapping from its critic: it often learns
  fastest early on, then **collapses** when one big update overshoots. Each piece of noise is larger (fewer samples
  per update) and nothing stops a step from going too far. That's exactly the problem PPO solves.

## 4 · PPO: reuse each batch, but never move too far

Policy gradients have a second problem: each batch of experience is used for **one** step and thrown away. PPO
(Schulman et al. 2017) reuses it for several epochs safely:

```
ratio ρ = π_new(a|s) / π_old(a|s)           how much more likely is this action now?
loss    = − min( ρ·A ,  clip(ρ, 1−ε, 1+ε)·A )   once ρ leaves [1−ε, 1+ε] in the helpful direction, the gradient stops
A       = GAE(λ): a blend of 1-step, 2-step, … advantages from the critic (λ=0.95)
```

The left plot below *is* the clipping rule. PPO trained ChatGPT's RLHF, and GRPO is PPO with the critic swapped for
a group average."""),
    ("code", r"""ppo_runs = [D.ppo(steps=PG_STEPS, seed=s) for s in range(SEEDS)]
fig, axes = plt.subplots(1, 3, figsize=(17, 3.7), gridspec_kw={"width_ratios": [1, 1.4, 1]})
rho = np.linspace(0.4, 1.8, 300)
for A, c, lab in [(1, viz.PALETTE[0], "A > 0 (good action)"), (-1, viz.PALETTE[7], "A < 0 (bad action)")]:
    axes[0].plot(rho, np.minimum(rho * A, np.clip(rho, 0.8, 1.2) * A), color=c, label=lab)
axes[0].axvspan(0.8, 1.2, color=viz.GRIDC, alpha=0.6, lw=0)
axes[0].legend(loc="lower left", fontsize=8)
axes[0].set(title="PPO objective vs ratio ρ (ε = 0.2)", xlabel="ρ = π_new / π_old", ylabel="objective")
viz.curves(axes[1], {"PPO": ([[h["steps"] for h in r["history"]] for r in ppo_runs],
                             [[h["return"] for h in r["history"]] for r in ppo_runs]),
                     "A2C": ([[h["steps"] for h in r["history"]] for r in pg["critic"]],
                             [[h["return"] for h in r["history"]] for r in pg["critic"]]),
                     "DQN": ([[h["steps"] for h in r["history"]] for r in dqn_runs],
                             [[h["return"] for h in r["history"]] for r in dqn_runs])},
           colors={"PPO": viz.PALETTE[1], "A2C": viz.PALETTE[2], "DQN": viz.PALETTE[0]}, fmt=lambda v: f"{v:.0f}")
axes[1].set(title="PPO vs A2C vs DQN", xlabel="environment steps", ylim=(0, 520))
cf = ppo_runs[0]["stats"]["clipfrac"]
axes[2].plot(viz.smooth(cf, 20), color=viz.PALETTE[1])
axes[2].set(title="Fraction of samples clipped", xlabel="minibatch update", ylim=(0, None))
plt.tight_layout(); plt.show()"""),
    ("markdown", "### The trained PPO agent, balancing (every 4th frame)"),
    ("code", r"""best = max(ppo_runs, key=lambda r: D.evaluate(r["policy"]))
frames = D.play(best["policy"], seed=11)
print(f"balanced for {len(frames)} steps (500 is the maximum)")
fig, ax = plt.subplots(figsize=(6, 2.6))
idx = list(range(0, len(frames), 4))
viz.animate(fig, lambda k: viz.cartpole(ax, frames[idx[k]], title=f"PPO · step {idx[k] + 1}"), range(len(idx)),
            interval=50)"""),
    ("markdown", r"""## 5 · From CartPole to ChatGPT

Every piece above survives, renamed, in LLM post-training:

| CartPole | LLM post-training |
|---|---|
| state: 4 numbers | the prompt plus every token written so far |
| action: left/right | the next token (~150k choices) |
| episode: until the pole falls | one complete answer |
| reward: +1 per step | the verifier at the end (1 = correct), or a reward model's score |
| policy network | the language model itself |
| critic V(s) (A2C, PPO) | PPO in RLHF keeps one; **GRPO drops it** and uses the group's average reward |
| clip ε = 0.2 | the same clip, often asymmetric (DAPO: 0.2 / 0.28) |
| replay memory (DQN) | async rollouts and off-policy corrections (see *RL Frontier 2026*) |
| ε-greedy, entropy | temperature, entropy collapse, Clip-Cov, Pass@k training |

### What you learned
1. **Function approximation**: a network generalises across states a table can't hold.
2. **DQN** = Q-learning + replay + target network. Strong, but jumpy.
3. **Policy gradients** follow `advantage · ∇log π`, and baselines/critics are variance reduction, nothing more.
4. **PPO** reuses data safely by clipping the probability ratio. It's the bridge to RLHF and GRPO.

### Check yourself
- Set `D.ppo(clip=10)` (effectively no clip) with `epochs=10`. What happens to stability?
- Why does REINFORCE work at all here, given rewards are all positive? *(It does, slowly: the variance plot says why.)*
- Try `D.dqn(double=False)`. Is plain DQN more optimistic?

**Next: RL post-training explained**, where all of this meets language models, then **RL Frontier 2026**.

*Further reading:* Mnih et al. 2015 (DQN, Nature; arXiv 1312.5602) · van Hasselt et al. 2016 (Double DQN) ·
Williams 1992 · Mnih et al. 2016 (A3C/A2C) · Schulman et al. 2015 (GAE, 1506.02438) · Schulman et al. 2017 (PPO,
1707.06347) · Huang et al. 2022, *The 37 implementation details of PPO*."""),
]

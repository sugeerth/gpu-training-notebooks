"""Cells of RL_102_Grid_Worlds_And_Values.ipynb (built by tools/make_rl_notebooks.py)."""

from rl_nb_101 import INSTALL

TITLE = "RL_102_Grid_Worlds_And_Values"
GPU = False

CELLS = [
    ("markdown", r"""# RL 102 · Grid worlds and values: thinking ahead

In RL 101 there was one situation and every reward came immediately. Real problems are different:
**what you do now changes where you'll be next**, and the reward often comes much later. A treasure hunter takes
twenty steps before finding anything, and some of those steps (*don't walk into lava*) matter a lot.

```
  S . . . . . .        The agent starts at S and moves ↑ → ↓ ←.
  . # # . # # .        ★ goal: +1, the game ends     ≈ lava: −1, the game ends
  . # ≈ . ≈ # .        # wall: you bump and stay     every step costs a little (−0.01)
  . # . . . # .
  . . . # . . ★        The question for every square: "how good is it to stand HERE?"
```

The answer to that question is the **value** of the square: the reward you can expect from here on if you play well.
If you know every square's value, playing well is easy: **step to the best neighbour.** This whole notebook is
about computing or learning those values.

| Section | Idea | Needs the rules? |
|---|---|---|
| 1 · Worlds and discount | states, actions, rewards later, γ | |
| 2 · Value iteration | values ripple out from the goal (Bellman) | yes, *planning* |
| 3 · Policy iteration, slippery ice | evaluate → improve; risk changes the best route | yes |
| 4 · Learning by trying | Monte Carlo, TD, SARSA, Q-learning | **no**, *learning* |
| 5 · The cliff | why SARSA walks safe and Q-learning walks the edge | no |
| 6 · The key and the door | a state is *everything that matters*, including what you carry | no |"""),
    ("code", INSTALL),
    ("markdown", r"""## 1 · The worlds, and why later rewards are worth a bit less

Four small worlds from `pocketrl.grid`. You can draw your own: any list of strings using `S . # G L C K D`."""),
    ("code", r"""from pocketrl import grid as Gd

worlds = {name: Gd.GridWorld(name) for name in ["first_steps", "lava", "cliff", "key_door"]}
fig, axes = plt.subplots(1, 4, figsize=(15, 3.2), gridspec_kw={"width_ratios": [4, 7, 12, 8]})
for ax, (name, env) in zip(axes, worlds.items()):
    viz.grid(ax, env, title=name)
plt.tight_layout(); plt.show()

gammas = [0.5, 0.9, 0.99]
fig, ax = plt.subplots(figsize=(7, 3))
viz.curves(ax, {f"γ = {g}": (np.arange(60), g ** np.arange(60)) for g in gammas}, fmt=lambda v: "")
ax.set(title="Discount γ: what a reward t steps away is worth today", xlabel="steps away", ylabel="worth")
plt.tight_layout(); plt.show()"""),
    ("markdown", r"""**Discount γ** is *patience*. A treat now is worth 1; the same treat t steps later is worth γᵗ.
- γ = 0.5 is an impatient puppy: 10 steps ahead is worth almost nothing.
- γ = 0.99 plans ~100 steps ahead.

Discounting also makes the math finite, and it makes *shorter* paths to the goal better.

## 2 · Value iteration: values ripple out from the goal

We know the rules here (this is **planning**), so we can compute values directly with the **Bellman equation**:

```
V(square) = best over the 4 moves of  [ reward for the move  +  γ · V(where you land) ]
```

Start with all zeros and apply it to every square, again and again. After the first sweep only the squares next to
the goal know anything; after the second, their neighbours; and so on. **Watch the value ripple out:**"""),
    ("code", r"""env = Gd.GridWorld("lava")
V, sweeps = Gd.value_iteration(env, gamma=0.95)
pi = Gd.q_from_v(env, V).argmax(1)
print(f"converged in {len(sweeps) - 1} sweeps")

fig, ax = plt.subplots(figsize=(7, 5))
def draw(i):
    ax.clear()
    viz.grid(ax, env, values=sweeps[i], vmin=-1, vmax=1,
             policy=Gd.q_from_v(env, sweeps[i]).argmax(1) if i else None,
             title=f"Value iteration, sweep {i}: blue = good to be here, red = bad")
viz.animate(fig, draw, range(len(sweeps)), interval=500)"""),
    ("markdown", r"""Each arrow points to the best neighbour. Follow them from S and you get the best path, **without ever having
played the game.** That's the power, and the catch: you had to know exactly what every move does.

## 3 · Policy iteration, and what slippery ice changes

**Policy iteration** is the other classic planner. It alternates two steps until nothing changes:
1. **Evaluate**: for the current habits, how good is every square?
2. **Improve**: in every square, switch to the move that looks best given those values.

It usually needs only a handful of rounds:"""),
    ("code", r"""V_pi, policy, rounds = Gd.policy_iteration(env, gamma=0.95)
fig, axes = plt.subplots(1, len(rounds), figsize=(4.2 * len(rounds), 3.4))
for k, (ax, (Vk, pk)) in enumerate(zip(np.atleast_1d(axes), rounds)):
    viz.grid(ax, env, values=Vk, policy=pk, vmin=-1, vmax=1, show_values=False, title=f"round {k}")
plt.tight_layout(); plt.show()"""),
    ("markdown", r"""Now a new world, **the bridge**: a short path along a river of lava, or a long detour behind a wall. Make the
floor **icy**: with probability `slip` you slide sideways instead of moving where you meant to. On the bridge a
sideways slide is fatal, so as soon as there's ice the planner takes **the long, safe way**. Same world, different
risk, different best behaviour. Risk is part of the problem, not noise on top of it."""),
    ("code", r"""fig, axes = plt.subplots(1, 3, figsize=(17, 2.9))
for ax, slip in zip(axes, [0.0, 0.1, 0.3]):
    e = Gd.GridWorld("bridge", slip=slip)
    Vs, _ = Gd.value_iteration(e, gamma=0.95)
    viz.grid(ax, e, values=Vs, policy=Gd.q_from_v(e, Vs).argmax(1), vmin=-1, vmax=1,
             path=Gd.greedy_path(e, Gd.q_from_v(e, Vs)), title=f"slip = {slip}:  V(start) = {Vs[e.reset()]:.2f}")
plt.tight_layout(); plt.show()"""),
    ("markdown", r"""## 4 · Learning by trying: no rules given

Usually nobody hands you the rules. You can only **try moves and see what happens**: that's *learning*, and it's
what "reinforcement learning" usually means. Instead of V(square) we learn **Q(square, move)**: how good it is to
make *this move* here. Then nobody needs the rules to pick a move, because you just take the best Q.

| Method | When it updates | Target for Q(s, a) |
|---|---|---|
| **Monte Carlo** | after the whole episode | the actual total reward that followed |
| **SARSA** | after every step | r + γ·Q(s′, a′), where a′ is the move it *will* make (on-policy) |
| **Q-learning** | after every step | r + γ·max Q(s′, ·), the *best* move whatever it does (off-policy) |
| **Expected SARSA** | after every step | r + γ·average Q(s′, ·) under its own ε-greedy habits |

Monte Carlo has a weakness you'll see below: it learns nothing until an episode *ends*, and a clueless agent can
wander for 200 steps before it stumbles on the goal. The step-by-step methods learn from a **guess about the future** ("bootstrapping"). That's the *TD* (temporal
difference) idea, and the reason they learn faster than waiting for the end."""),
    ("code", r"""env = Gd.GridWorld("lava")
best = Gd.greedy_return(env, Gd.q_from_v(env, Gd.value_iteration(env)[0]))   # the planner's score, for reference
curves = {}
for name, fn in [("Monte Carlo", lambda s: Gd.monte_carlo(env, episodes=400, seed=s, eps=0.1)),
                 ("SARSA", lambda s: Gd.td_control(env, "sarsa", episodes=400, seed=s, alpha=0.3)),
                 ("Q-learning", lambda s: Gd.td_control(env, "q_learning", episodes=400, seed=s, alpha=0.3)),
                 ("Expected SARSA", lambda s: Gd.td_control(env, "expected_sarsa", episodes=400, seed=s, alpha=0.3))]:
    logs = [fn(s)[1] for s in range(8)]
    curves[name] = ([np.arange(400)] * 8, [Gd.smooth(l["returns"], 20) for l in logs])
fig, ax = plt.subplots(figsize=(9, 3.8))
viz.curves(ax, curves, fmt=lambda v: f"{v:.2f}")
ax.axhline(best, color=viz.INK2, ls="--", lw=1)
ax.text(5, best + 0.05, f"best possible = {best:.2f} (the planner's path)", fontsize=8, color=viz.INK2)
ax.set(ylim=(-2.1, 1.1), title="Learning the lava world by trial and error (8 runs each, band = min/max)",
       xlabel="episodes played", ylabel="return per episode")
plt.tight_layout(); plt.show()"""),
    ("markdown", r"""### Watch Q-learning fill in its table

Each square is split into four triangles, one per move: **blue = that move looks good, red = bad**. The dot marks the
current favourite. Early on everything is grey (no idea). The goal's neighbours turn blue first, and the knowledge
spreads backwards toward the start, just like value iteration, but learned from experience."""),
    ("code", r"""Q, log = Gd.td_control(env, "q_learning", episodes=300, alpha=0.3, eps=0.2, seed=0, snapshot_every=6)
fig, ax = plt.subplots(figsize=(7, 5))
def draw(i):
    ax.clear()
    viz.q_triangles(ax, env, log["snapshots"][i], lim=1.0, title=f"Q-learning after {i * 6} episodes")
viz.animate(fig, draw, range(len(log["snapshots"])), interval=180)"""),
    ("markdown", r"""## 5 · The cliff: careful vs optimal

The classic cliff walk (Sutton & Barto, Example 6.6): every step costs −1, the bottom row is a cliff (−100, back to
the start). Both agents explore with ε = 10%.
- **Q-learning** learns about the *best* move, ignoring its own random slips, so it learns the shortest path
  **right along the edge**. With exploration it keeps falling off.
- **SARSA** learns about *what it actually does*, slips included, so it learns a **safer path** away from the edge,
  and gets more reward *while learning*.

Neither is wrong: they answer different questions. The same split, on-policy vs off-policy, matters all the way up to
LLM training (GRPO is on-policy; replay buffers and async rollouts make things off-policy)."""),
    ("code", r"""cliff = Gd.GridWorld("cliff", step_reward=-1, cliff_reward=-100, goal_reward=0, max_steps=500)
res = {}
for m in ["sarsa", "q_learning"]:
    runs = [Gd.td_control(cliff, m, episodes=500, alpha=0.5, eps=0.1, gamma=1.0, seed=s) for s in range(10)]
    res[m] = runs
fig, axes = plt.subplots(1, 3, figsize=(17, 3.6), gridspec_kw={"width_ratios": [1.2, 1, 1]})
viz.curves(axes[0], {"SARSA": ([np.arange(500)] * 10, [Gd.smooth(l["returns"], 25) for _, l in res["sarsa"]]),
                     "Q-learning": ([np.arange(500)] * 10, [Gd.smooth(l["returns"], 25) for _, l in res["q_learning"]])},
           fmt=lambda v: f"{v:.0f}")
axes[0].set(ylim=(-120, 0), title="Reward while learning (ε = 0.1)", xlabel="episodes", ylabel="return")
for ax, m, label in [(axes[1], "sarsa", "SARSA: the safe road"), (axes[2], "q_learning", "Q-learning: the edge")]:
    paths = [Gd.greedy_path(cliff, Q) for Q, _ in res[m]]
    path = next(p for p in paths if cliff.cell(*p[-1]) == "G")   # (a run or two may not have settled yet)
    viz.grid(ax, cliff, path=path, title=f"{label}: {len(path) - 1} steps", fontsize=7)
plt.tight_layout(); plt.show()"""),
    ("markdown", r"""## 6 · The key and the door: a state is everything that matters

The goal ★ sits behind a door D that only opens if you hold the key K. *Where you are* isn't enough to decide what
to do. The same square needs a different move depending on **whether you have the key**. So the state is
(row, column, has_key), and the agent learns two value maps:"""),
    ("code", r"""kd = Gd.GridWorld("key_door")
Vk, _ = Gd.value_iteration(kd, gamma=0.97)
pik = Gd.q_from_v(kd, Vk, gamma=0.97).argmax(1)
fig, axes = plt.subplots(1, 3, figsize=(17, 3.6))
viz.grid(axes[0], kd, values=Vk, policy=pik, key_layer=0, vmin=-0.6, vmax=0.6, show_values=False,
         title="without the key: everything points to K")
viz.grid(axes[1], kd, values=Vk, policy=pik, key_layer=1, vmin=-0.6, vmax=0.6, show_values=False,
         title="with the key: everything points to the door")
viz.grid(axes[2], kd, path=Gd.greedy_path(kd, pik), title=f"the plan: {len(Gd.greedy_path(kd, pik)) - 1} steps")
plt.tight_layout(); plt.show()"""),
    ("markdown", r"""**This is why language-model RL feeds the model the entire conversation so far:** the *state* of an LLM agent
is everything it has read and done, its "keys". Leave something important out of the state and no amount of
learning can fix it.

## What you learned

1. **Value** = expected future reward from here. Know the values and acting well is easy.
2. **Bellman**: a square's value = best move's (reward + γ · value of where you land). **Planning** iterates it.
3. **Risk changes the right answer** (slippery ice), and the right answer comes out of the math.
4. **Learning** without rules: Q-values from experience. **TD** methods update every step from a guess about the
   future. **On-policy** (SARSA) learns what you do; **off-policy** (Q-learning) learns what's best.
5. **The state must contain everything that matters** (the key).

### Check yourself
- In the cliff world, what happens to SARSA's path if ε → 0? *(Hint: then SARSA and Q-learning agree.)*
- Set `gamma=0.5` in value iteration on `lava`. Why might the agent stop caring about the goal from far away?
- Draw your own world: `Gd.GridWorld(["S..#...", "..L#.L.", "......G"])`.

**The catch:** a table needs one row per state. A Go board has 10¹⁷⁰ states; a sentence has more. **Next: RL 103,
where a neural network replaces the table.**

*Further reading:* Sutton & Barto (2nd ed.) chapters 3–6 · Bellman 1957 · Watkins & Dayan 1992 (Q-learning) ·
Rummery & Niranjan 1994 (SARSA) · van Hasselt 2010 (Double Q-learning, `td_control(..., "double_q")`)."""),
]

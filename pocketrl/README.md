# pocketrl

**Reinforcement learning from zero to the 2026 frontier, small enough to read in an afternoon and fast enough
to run on a laptop CPU.**

The library behind the RL notebooks in
[gpu-training-notebooks](https://github.com/sugeerth/gpu-training-notebooks). It covers everything from a
child's first slot machine to the GRPO variants used to train reasoning models. Each method is a few dozen lines
of plain numpy or PyTorch, and every chart comes from one visual language (`pocketrl.viz`).

```bash
pip install "git+https://github.com/sugeerth/gpu-training-notebooks.git#subdirectory=pocketrl"
```

It needs only numpy, torch and matplotlib, and no GPU.

## The path

| Step | Module | What you learn | Notebook |
|---|---|---|---|
| 1 | `bandits` | explore vs exploit: greedy, ε-greedy, UCB, Thompson sampling, the gradient bandit (the smallest policy gradient) | RL 101 |
| 2 | `grid` | states, values, the Bellman equation: value iteration, policy iteration, Monte Carlo, SARSA, Q-learning, Double Q | RL 102 |
| 3 | `deep` | function approximation on CartPole: DQN, REINFORCE, baselines, A2C, PPO with GAE | RL 103 |
| 4 | `llm` | RL for language models: every post-training recipe as composable bricks | RL Post-Training Explained, RL Frontier 2026 |
| 5 | `agentic` | multi-step agents and credit assignment: GRPO vs GiGPO | RL Frontier 2026 |
| – | `cards` | 35 methods with their papers, parents and the one thing each changed | – |

## Quick tour

```python
from pocketrl import bandits, grid, deep, llm, agentic

# 1. Five slot machines, 1,000 pulls, averaged over 200 runs
out = bandits.run([0.2, 0.35, 0.5, 0.65, 0.8], bandits.Thompson())
out["regret"][-1]           # ~23 candies missed vs. always pulling the best machine

# 2. Plan in a known world, then learn one by trial and error
env = grid.GridWorld("cliff", step_reward=-1, cliff_reward=-100, goal_reward=0)
V, sweeps = grid.value_iteration(env)
Q, log = grid.td_control(env, "sarsa", episodes=500)
grid.greedy_path(env, Q)    # SARSA walks the safe way round; Q-learning hugs the cliff edge

# 3. Deep RL on a vectorised CartPole
ppo = deep.ppo(steps=60_000)    # reaches the 500-step cap in about 30 s on a CPU

# 4. RL post-training of a tiny language model
task = llm.DigitSum()                       # "write 8 digits that add up to 17": many right answers
base = llm.sft(task, steps=150)             # a weak start: pass@1 0.25, pass@16 0.98
run = llm.train(task, base, "dapo", steps=120, eval_k=16)
run.curve("eval"), run.curve("pass@16"), run.curve("entropy")   # (steps, values)

# 5. Your own recipe is one line
mine = llm.RECIPES["passk"].but(dynamic_sampling=True, mask_truncated=True, name="passk + DAPO bits")
llm.compare(task, base, ["grpo", "dapo", mine], seeds=(0, 1), steps=120)
```

## Recipes are bricks

A `Recipe` is a frozen dataclass. Each published method is a particular choice of a few fields:

| Field | Options |
|---|---|
| `adv` | how each answer is credited: `reinforce`, `rloo`, `grpo`, `drgrpo`, `reinforcepp`, `qae`, `passk`, `gae` (PPO critic) |
| `loss` | the surrogate: `clip`, `plain`, `gspo` (sequence ratio), `cispo` (clipped IS weight), `sapo` (soft gate), `oapl` (off-policy regression) |
| `agg` | how tokens are averaged: `seq` (GRPO), `token` (DAPO), `const` (Dr. GRPO) |
| `eps`, `eps_high` | the clip range (DAPO's clip-higher raises `eps_high`) |
| `beta`, `ref_reset_every` | KL to a reference, and ProRL's reference resets |
| `dynamic_sampling`, `filter_zero_std`, `mask_truncated` | DAPO's and Nemotron's data filters |
| `token_select="forking"` | train only the top-20%-entropy tokens |
| `cov="clip_cov" / "kl_cov"` | calm the high-covariance tokens that drive entropy collapse |
| `is_fix="tis" / "icepop"` | correct the mismatch between the trainer and the inference engine |

`llm.RECIPES` ships these recipes: `reinforce`, `rloo`, `ppo`, `reinforcepp`, `grpo`, `drgrpo`, `dapo`, `gspo`,
`cispo`, `sapo`, `nemotron`, `forking`, `clip_cov`, `kl_cov`, `qae`, `passk` and `oapl`.

`llm.train` also exposes the knobs that recent papers turn:

- `lag`: stale, asynchronous rollouts.
- `reward="majority"`: TTRL, which trains without labels.
- `curriculum="goldilocks"`: prompts the model solves about half the time.
- `B` and `G`: the IsoCompute trade-off.

There are also preference methods (`train_preference`: DPO, SimPO, ORPO, KTO) and on-policy distillation (`distill`).

## What it is and isn't

- **It is** a teaching and research sandbox. Effects that show up here, such as entropy collapse, the value of a
  baseline, stale-rollout damage and GiGPO's faster credit, are real mechanisms you can poke at in seconds.
- **It isn't** evidence about 7B models. The models are GRUs with 64 hidden units, and the tasks are toys.
- Several 2026 methods (OAPL, IsoCompute, Goldilocks curricula, QAE) were implemented **from the papers' abstracts**.
  `cards.CARDS` marks each one with `source="abstract"`.
- Results vary with the seed and with the number of CPU threads. The notebooks run 2 seeds and say so. Run more
  before believing a small gap.
- The RL Frontier notebook gives every claim a verdict: ✅ reproduced, ➖ mixed, or ❌ not at this scale.

## Tests

```bash
python -m pytest pocketrl/tests -q             # ~10 s
python3 tools/test_playground.py               # the browser playground computes exactly what pocketrl does
```

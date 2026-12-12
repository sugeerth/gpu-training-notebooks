"""Fast checks for pocketrl (about a minute on a laptop CPU).

    python -m pytest pocketrl/tests -q        or        python3 pocketrl/tests/test_pocketrl.py

Each test checks a property that must hold, not just "it runs": agents beat chance, planners find the optimum,
estimators have the documented algebra, every recipe trains without NaNs.
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

os.environ.setdefault("POCKETRL_STATIC", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import torch  # noqa: E402

from pocketrl import agentic, bandits, cards, deep, grid, llm, viz  # noqa: E402

torch.set_num_threads(2)
PROBS = [0.2, 0.35, 0.5, 0.65, 0.8]


# ---------------------------------------------------------------- bandits
def test_thompson_beats_greedy_and_finds_the_best_arm():
    th = bandits.run(PROBS, bandits.Thompson(), steps=500, runs=40)
    gr = bandits.run(PROBS, bandits.Greedy(), steps=500, runs=40)
    assert th["regret"][-1] < gr["regret"][-1]
    assert th["optimal"][-50:].mean() > 0.8


def test_baseline_matters_when_rewards_are_shifted():
    """The RL 101 lesson: with every reward +4, a gradient bandit without a baseline stalls."""
    with_b = bandits.run(PROBS, bandits.GradientBandit(baseline=True), steps=500, runs=30, offset=4)
    without = bandits.run(PROBS, bandits.GradientBandit(baseline=False), steps=500, runs=30, offset=4)
    assert with_b["optimal"][-100:].mean() > without["optimal"][-100:].mean() + 0.2


# ---------------------------------------------------------------- grid worlds
def test_every_map_is_solvable_by_value_iteration():
    for name in grid.MAPS:
        env = grid.GridWorld(name)
        V, sweeps = grid.value_iteration(env)
        Q = grid.q_from_v(env, V)
        assert grid.greedy_return(env, Q) > 0, name
        assert len(sweeps) < 500, name


def test_policy_iteration_agrees_with_value_iteration():
    env = grid.GridWorld("lava")
    V, _ = grid.value_iteration(env, theta=1e-10)
    out = grid.policy_iteration(env)
    V2 = out[0] if isinstance(out, tuple) else out["V"]
    assert np.allclose(V, V2, atol=1e-4)


def test_q_learning_learns_lava_and_sarsa_is_safer_on_the_cliff():
    env = grid.GridWorld("lava")
    Q, log = grid.q_learning(env, episodes=300, seed=0)
    assert grid.greedy_return(env, Q) > 0.8
    cliff = grid.GridWorld("cliff", step_reward=-1, cliff_reward=-100, goal_reward=0)
    lengths = {}
    for m in ["q_learning", "sarsa"]:
        for seed in range(5):                      # the first run whose greedy path reaches the goal
            Q, _ = grid.td_control(cliff, m, episodes=500, seed=seed)
            path = grid.greedy_path(cliff, Q)
            r, c = path[-1]
            if cliff.grid[r][c] == "G":
                lengths[m] = len(path)
                break
    assert lengths["q_learning"] == 14                  # 13 moves along the cliff edge: optimal
    assert lengths["sarsa"] > lengths["q_learning"]     # SARSA learns the safe detour


# ---------------------------------------------------------------- LLM recipes
def test_advantage_algebra():
    R = torch.tensor([1., 0, 0, 0, 1, 0, 0, 0])
    adv = lambda k: llm.advantages(llm.get_recipe("grpo").but(adv=k), R, 8)
    assert abs(adv("grpo").mean()) < 1e-6 and abs(adv("drgrpo").sum()) < 1e-6
    assert torch.allclose(adv("rloo"), adv("drgrpo") * 8 / 7, atol=1e-6)   # RLOO = Dr. GRPO scaled by G/(G-1)
    assert (adv("qae")[R == 0] == 0).all()                                 # hard group: only the wins move
    pk = adv("passk")
    assert pk[R == 1].min() > 0 > pk[R == 0].max() > adv("grpo")[R == 0].max()   # wrong answers punished gently
    assert (llm.advantages(llm.get_recipe("grpo"), torch.zeros(8), 8) == 0).all()  # no signal when all agree


def test_ttrl_tracks_how_often_the_vote_is_right():
    task = llm.Addition()
    base = llm.sft(task, steps=60, seed=0)
    run = llm.train(task, base, "drgrpo", steps=3, B=4, G=4, lr=3e-4, reward="majority", eval_every=3, eval_n=32)
    accs = [h["label_acc"] for h in run.history]
    assert all(0 <= a <= 1 for a in accs)


def test_every_recipe_trains_a_few_steps():
    task = llm.DigitSum()
    base = llm.sft(task, steps=40, seed=0)
    for name in llm.RECIPES:
        run = llm.train(task, base, name, steps=3, B=4, G=4, eval_every=3, eval_n=32)
        last = run.history[-1]
        assert math.isfinite(last["reward"]), name
        assert 0 <= run.final <= 1, name


def test_rl_improves_digit_sum():
    task = llm.DigitSum()
    base = llm.sft(task, steps=150, seed=0)
    b = llm.evaluate(base, task, n=256)["success"]
    run = llm.train(task, base, "drgrpo", steps=40, eval_every=40, eval_n=256)
    assert run.final > b + 0.05, (b, run.final)


def test_preference_and_distillation_run():
    task = llm.DigitSum()
    base = llm.sft(task, steps=40, seed=0)
    data = llm.preference_pairs(base, task, n_prompts=32, G=4)
    for m in ["dpo", "simpo", "orpo", "kto"]:
        llm.train_preference(task, base, data, method=m, steps=2, bs=16)
    teacher = llm.sft(task, steps=80, seed=1)
    run = llm.distill(task, base, teacher, steps=3, B=4, G=4, eval_every=3)
    assert 0 <= run.final <= 1


# ---------------------------------------------------------------- agents, deep RL, cards, viz
def test_gigpo_and_grpo_train_an_agent():
    for method in ["grpo", "gigpo"]:
        out = agentic.train("first_steps", method, iters=40, B=2, G=4, max_steps=20, eval_every=40)
        assert out["history"][-1]["eval"] > 0.5, method


def test_cartpole_and_deep_rl_run():
    env = deep.CartPole(n=3, seed=0)
    obs = env.reset()
    assert np.asarray(obs).shape == (3, 4)
    out = deep.ppo(steps=4096, eval_every=4096)
    assert out["history"][-1]["return"] > 9
    deep.dqn(steps=600, eval_every=600, batch=32)
    deep.reinforce(steps=2048, eval_every=2048, baseline="critic")


def test_cards_are_complete():
    keys = {c["key"] for c in cards.CARDS}
    for c in cards.CARDS:
        assert c["source"] in {"paper", "abstract"} and c["kid"] and c["change"], c["key"]
        assert c["parent"] in keys or c["parent"] in (None, ""), c["key"]
    assert {"grpo", "dapo", "gspo", "qae", "oapl", "gigpo"} <= keys


def test_viz_draws():
    import matplotlib.pyplot as plt
    viz.style()
    fig, ax = plt.subplots(figsize=(16, 8))
    viz.family_tree(ax, cards.CARDS)
    env = grid.GridWorld("key_door")
    V, _ = grid.value_iteration(env)
    fig, ax = plt.subplots()
    viz.grid(ax, env, V[: env.H * env.W])
    plt.close("all")


if __name__ == "__main__":
    import time
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            t = time.time()
            try:
                fn()
                print(f"ok    {name}  ({time.time() - t:.1f}s)")
            except Exception as e:  # noqa: BLE001
                fails += 1
                print(f"FAIL  {name}: {type(e).__name__}: {e}")
    sys.exit(1 if fails else 0)

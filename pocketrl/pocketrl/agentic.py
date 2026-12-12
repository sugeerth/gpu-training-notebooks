"""Agentic RL: many steps per episode, one reward at the end. Who deserves the credit?

An LLM agent (browse, call a tool, read, call another tool, answer) gets one verdict for a whole episode. GRPO gives
every step of a successful episode the same advantage, including the detours. GiGPO (Feng et al. 2025) notices that
agents keep revisiting the SAME states (the same page, the same tool result): group the steps that start from an
identical "anchor" state across the G episodes, and compare what each one did next. Free per-step credit, no critic.

Here the agent is a small neural policy walking a grid world (the states repeat, just as in web or tool episodes):

    from pocketrl import agentic
    run = agentic.train("key_door", method="gigpo", iters=150)
"""
from __future__ import annotations

import copy
import random
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn

from .grid import GridWorld


class AgentPolicy(nn.Module):
    """The 'LLM': reads the state (one-hot), outputs a distribution over the 4 moves."""

    def __init__(self, n_states: int, h: int = 64):
        super().__init__()
        self.n = n_states
        self.net = nn.Sequential(nn.Linear(n_states, h), nn.Tanh(), nn.Linear(h, 4))

    def forward(self, s):
        return self.net(nn.functional.one_hot(s, self.n).float())


def rollouts(env: GridWorld, pol: AgentPolicy, starts: list, G: int, max_steps: int, rng: random.Random):
    """G episodes from each start state. Returns a list of episodes, each a list of (state, action, reward)."""
    eps = []
    for st in starts:
        for _ in range(G):
            env.reset()
            env.s = st
            s, traj = st, []
            for _ in range(max_steps):
                with torch.no_grad():
                    p = torch.softmax(pol(torch.tensor([s])), -1)[0].numpy()
                a = int(rng.choices(range(4), weights=p)[0])
                s2, r, done = env.step(a)
                traj.append((s, a, r))
                s = s2
                if env.terminal(s):
                    break
            eps.append(traj)
    return eps


def episode_return(traj, goal_reward):
    return float(any(r >= goal_reward for _, _, r in traj))


def advantages(eps: list, G: int, method: str, gamma: float = 0.95, omega: float = 1.0, goal_reward: float = 1.0):
    """Per-step advantages. 'grpo': the episode's group z-score on every step. 'gigpo': plus a step-level z-score
    within each anchor-state group (same start, same state, compared across all G episodes)."""
    out = []
    for g in range(len(eps) // G):
        group = eps[g * G:(g + 1) * G]
        R = np.array([episode_return(t, goal_reward) for t in group])
        AE = (R - R.mean()) / (R.std() + 1e-6) if R.std() > 0 else np.zeros(G)
        step_adv = [np.full(len(t), AE[i]) for i, t in enumerate(group)]
        if method == "gigpo":
            anchors = defaultdict(list)                      # state -> [(episode, step, discounted return)]
            for i, t in enumerate(group):
                T = len(t)
                for k, (s, a, _) in enumerate(t):
                    anchors[s].append((i, k, R[i] * gamma ** (T - 1 - k)))
            for items in anchors.values():
                rets = np.array([x[2] for x in items])
                if len(items) < 2 or rets.std() == 0:
                    continue
                z = (rets - rets.mean()) / rets.std()
                for (i, k, _), zi in zip(items, z):
                    step_adv[i][k] += omega * zi
        out.extend(step_adv)
    return out


def train(layout="key_door", method: str = "gigpo", iters: int = 150, B: int = 4, G: int = 8, max_steps: int = 40,
          lr: float = 3e-3, seed: int = 0, random_starts: bool = True, eval_every: int = 10, **env_kw):
    """Train an agent with GRPO-style (episode-level) or GiGPO (episode + anchor-step) advantages."""
    env = GridWorld(layout, step_reward=0.0, seed=seed + 7919, **env_kw)
    rng = random.Random(seed)
    torch.manual_seed(seed)
    pol = AgentPolicy(env.n_states)
    opt = torch.optim.Adam(pol.parameters(), lr)
    floor = [s for s in env.states() if not env.terminal(s) and env.unindex(s)[2] == 0
             and env.cell(*env.unindex(s)[:2]) in ".S"]
    hist = []
    for it in range(iters):
        starts = [rng.choice(floor) if random_starts else env.index(*env.start) for _ in range(B)]
        eps = rollouts(env, pol, starts, G, max_steps, rng)
        adv = advantages(eps, G, method, goal_reward=env.goal_reward)
        s = torch.tensor([x[0] for t in eps for x in t])
        a = torch.tensor([x[1] for t in eps for x in t])
        A = torch.tensor(np.concatenate(adv), dtype=torch.float32)
        logp = torch.log_softmax(pol(s), -1).gather(1, a[:, None]).squeeze(1)
        loss = -(logp * A).mean()
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(pol.parameters(), 1.0); opt.step()
        row = {"iter": it, "success": float(np.mean([episode_return(t, env.goal_reward) for t in eps])),
               "length": float(np.mean([len(t) for t in eps]))}
        if it % eval_every == eval_every - 1 or it == iters - 1:
            row["eval"] = evaluate(env, pol, max_steps, floor)
        hist.append(row)
    return {"policy": pol, "history": hist, "env": env, "method": method}


@torch.no_grad()
def evaluate(env, pol, max_steps, starts, episodes: int = 64, seed: int = 999):
    rng = random.Random(seed)
    st = [env.index(*env.start)] + [rng.choice(starts) for _ in range(episodes - 1)]
    eps = rollouts(env, pol, st, 1, max_steps, rng)
    return float(np.mean([episode_return(t, env.goal_reward) for t in eps]))


def greedy_path(env, pol, max_steps: int = 40):
    s = env.reset()
    path = [env.unindex(s)[:2]]
    for _ in range(max_steps):
        with torch.no_grad():
            a = int(pol(torch.tensor([s])).argmax())
        s, _, _ = env.step(a)
        path.append(env.unindex(s)[:2])
        if env.terminal(s):
            break
    return path

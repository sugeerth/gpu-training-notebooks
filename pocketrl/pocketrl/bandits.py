"""Multi-armed bandits: RL with one state. Which candy machine gives the most candy?

Every RL idea that matters later shows up here first: trying things (exploration), cashing in (exploitation),
estimating values from noisy rewards, and nudging a softmax policy toward what worked (the policy gradient that
GRPO uses on language models).

    machines = Bandit([0.2, 0.5, 0.7])
    log = run(machines, UCB(), steps=500)
"""
from __future__ import annotations

import math
import random

import numpy as np


class Bandit:
    """k machines. Machine i pays 1 with probability p[i] (else 0). The agent never sees p."""

    def __init__(self, probs, seed=0, offset: float = 0.0):
        self.p = list(probs)
        self.offset = offset           # added to every payout: harmless for value methods, poison without a baseline
        self.k = len(self.p)
        self.rng = random.Random(seed)

    def pull(self, arm: int) -> float:
        return (1.0 if self.rng.random() < self.p[arm] else 0.0) + self.offset

    @property
    def best(self) -> float:
        return max(self.p)


class Agent:
    name = "agent"

    def reset(self, k: int, rng: random.Random):
        self.k, self.rng = k, rng
        self.n = np.zeros(k)          # pulls per arm
        self.q = np.zeros(k)          # estimated payout per arm

    def act(self) -> int: raise NotImplementedError

    def update(self, arm: int, r: float):
        self.n[arm] += 1
        self.q[arm] += (r - self.q[arm]) / self.n[arm]       # running average: new = old + (r - old) / n

    def probs(self) -> np.ndarray:
        """What the agent would do now, as probabilities (for pictures)."""
        p = np.zeros(self.k)
        p[int(self.q.argmax())] = 1
        return p

    def _argmax(self, x):
        best = np.flatnonzero(x == x.max())
        return int(self.rng.choice(list(best)))


class Greedy(Agent):
    """Always pull the machine that looks best so far. Gets stuck on the first lucky machine."""

    def __init__(self, optimistic: float = 0.0):
        self.optimistic = optimistic
        self.name = "greedy" if not optimistic else f"optimistic greedy (start at {optimistic:g})"

    def reset(self, k, rng):
        super().reset(k, rng)
        self.q[:] = self.optimistic

    def act(self):
        return self._argmax(self.q)


class EpsilonGreedy(Agent):
    """Usually pull the best-looking machine; with probability eps, pull a random one to keep learning."""

    def __init__(self, eps: float = 0.1):
        self.eps = eps
        self.name = f"ε-greedy (ε={eps:g})"

    def act(self):
        return self.rng.randrange(self.k) if self.rng.random() < self.eps else self._argmax(self.q)

    def probs(self):
        p = np.full(self.k, self.eps / self.k)
        p[int(self.q.argmax())] += 1 - self.eps
        return p


class UCB(Agent):
    """Optimism in the face of uncertainty: score = estimate + bonus, and the bonus shrinks the more you pull."""

    def __init__(self, c: float = 1.0):
        self.c = c
        self.name = f"UCB (c={c:g})"

    def bonus(self):
        t = self.n.sum() + 1
        return self.c * np.sqrt(2 * math.log(t) / np.maximum(self.n, 1e-9))

    def act(self):
        if (self.n == 0).any():
            return int(np.flatnonzero(self.n == 0)[0])
        return self._argmax(self.q + self.bonus())


class Thompson(Agent):
    """Keep a belief (a Beta distribution) about each machine; sample a guess from each belief; pull the best guess.
    Uncertain machines sometimes produce high guesses, so they get tried exactly as often as they deserve."""

    name = "Thompson sampling"

    def reset(self, k, rng):
        super().reset(k, rng)
        self.a = np.ones(k)           # 1 + wins
        self.b = np.ones(k)           # 1 + losses
        self.np_rng = np.random.default_rng(rng.randrange(1 << 30))

    def act(self):
        return int(self.np_rng.beta(self.a, self.b).argmax())

    def update(self, arm, r):
        super().update(arm, r)
        self.a[arm] += r
        self.b[arm] += 1 - r                        # (Thompson's Beta belief assumes 0/1 payouts)

    def probs(self, samples: int = 2000):
        draws = self.np_rng.beta(self.a, self.b, size=(samples, self.k)).argmax(1)
        return np.bincount(draws, minlength=self.k) / samples


class GradientBandit(Agent):
    """A softmax POLICY with preferences h. After each pull: h += lr * (r - baseline) * (onehot - pi).
    This is REINFORCE, the policy gradient, in its smallest form; GRPO is this with a group-average baseline."""

    def __init__(self, lr: float = 0.1, baseline: bool = True):
        self.lr, self.baseline = lr, baseline
        self.name = f"policy gradient ({'with' if baseline else 'no'} baseline)"

    def reset(self, k, rng):
        super().reset(k, rng)
        self.h = np.zeros(k)
        self.avg, self.t = 0.0, 0

    def probs(self):
        e = np.exp(self.h - self.h.max())
        return e / e.sum()

    def act(self):
        return int(self.rng.choices(range(self.k), weights=self.probs())[0])

    def update(self, arm, r):
        super().update(arm, r)
        pi = self.probs()
        self.t += 1
        self.avg += (r - self.avg) / self.t
        b = self.avg if self.baseline else 0.0
        onehot = np.eye(self.k)[arm]
        self.h += self.lr * (r - b) * (onehot - pi)


def run(bandit_probs, agent: Agent, steps: int = 1000, runs: int = 200, seed: int = 0, record: bool = False,
        offset: float = 0.0):
    """Average over many independent runs. Returns regret, % best-arm pulls, reward, and (record=True) the first
    run's step-by-step beliefs for animations."""
    k = len(bandit_probs)
    best = int(np.argmax(bandit_probs))
    regret = np.zeros(steps)
    optimal = np.zeros(steps)
    reward = np.zeros(steps)
    trace = []
    for i in range(runs):
        rng = random.Random(f"agent-{seed}-{i}")       # separate random streams for the agent and the machines:
        env = Bandit(bandit_probs, seed=f"env-{seed}-{i}", offset=offset)   # shared seeds would correlate choices with payouts
        agent.reset(k, rng)
        total_regret = 0.0
        for t in range(steps):
            a = agent.act()
            r = env.pull(a)
            agent.update(a, r)
            total_regret += env.best - env.p[a]
            regret[t] += total_regret
            optimal[t] += a == best
            reward[t] += r
            if record and i == 0:
                snap = {"t": t, "arm": a, "r": r, "q": agent.q.copy(), "n": agent.n.copy(),
                        "probs": agent.probs()}
                if isinstance(agent, Thompson):
                    snap["ab"] = (agent.a.copy(), agent.b.copy())
                if isinstance(agent, UCB):
                    snap["bonus"] = agent.bonus()
                trace.append(snap)
    return {"name": agent.name, "regret": regret / runs, "optimal": optimal / runs, "reward": reward / runs,
            "trace": trace}

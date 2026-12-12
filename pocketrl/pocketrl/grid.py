"""Grid worlds and the tabular methods: where RL's core ideas (states, values, Bellman, TD, Q-learning) are visible.

    Map legend      S start   G goal (+1, ends)   L lava (-1, ends)   C cliff (-1 x10, back to start)
                    # wall    K key               D door (opens only if you hold the key)    . floor

    env = GridWorld("cliff")
    V, sweeps = value_iteration(env)          # planning: we know the rules
    Q, log = q_learning(env, episodes=300)    # learning: we only get to try things
"""
from __future__ import annotations

import random

import numpy as np

UP, RIGHT, DOWN, LEFT = range(4)
MOVES = [(-1, 0), (0, 1), (1, 0), (0, -1)]
ARROWS = "↑→↓←"

MAPS = {
    "first_steps": ["S...",
                    ".#.L",
                    "...G"],
    "lava": ["S......",
             ".##.##.",
             ".#L.L#.",
             ".#...#.",
             "...#..G"],
    "cliff": ["............",
              "............",
              "............",
              "SCCCCCCCCCCG"],
    "bridge": ["..........",
               ".########.",
               "S........G",
               "LLLLLLLLLL"],
    "key_door": ["K..#....",
                 "##.#.##.",
                 "S..#.#G#",
                 ".#...#D#",
                 "........"],
    "four_rooms": ["....#....",
                   "....#....",
                   "S.......G",
                   "....#....",
                   "##.###.##",
                   "....#....",
                   "....#....",
                   "....#....",
                   ],
}


class GridWorld:
    """A small, fully known world. States are (row, col, has_key); actions are 0 up, 1 right, 2 down, 3 left.

    slip        probability that the floor is icy and you slide sideways instead
    step_reward reward for every move (a small cost makes short paths better)
    """

    def __init__(self, layout="first_steps", slip: float = 0.0, step_reward: float = -0.01,
                 goal_reward: float = 1.0, lava_reward: float = -1.0, cliff_reward: float = -1.0,
                 max_steps: int = 200, seed: int = 0):
        self.name = layout if isinstance(layout, str) else "custom"
        self.grid = [list(r) for r in (MAPS[layout] if isinstance(layout, str) else layout)]
        self.H, self.W = len(self.grid), len(self.grid[0])
        self.slip, self.step_reward, self.max_steps = slip, step_reward, max_steps
        self.goal_reward, self.lava_reward, self.cliff_reward = goal_reward, lava_reward, cliff_reward
        self.start = next((r, c) for r in range(self.H) for c in range(self.W) if self.grid[r][c] == "S")
        self.has_keys = any("K" in r for r in self.grid)
        self.n_states = self.H * self.W * (2 if self.has_keys else 1)
        self.n_actions = 4
        self.rng = random.Random(seed)
        self.reset()

    # ------------------------------------------------------------------ indexing
    def index(self, r, c, k=0) -> int:
        return (k * self.H + r) * self.W + c

    def unindex(self, s: int):
        k, rc = divmod(s, self.H * self.W)
        return rc // self.W, rc % self.W, k

    def cell(self, r, c) -> str:
        return self.grid[r][c]

    def terminal(self, s) -> bool:
        r, c, _ = self.unindex(s)
        return self.cell(r, c) in "GL"

    def valid(self, s) -> bool:
        r, c, k = self.unindex(s)
        return self.cell(r, c) != "#" and (k == 0 or self.has_keys)

    # ------------------------------------------------------------------ dynamics
    def _move(self, s, a):
        """Deterministic result of trying action a in state s: (next state, reward, done)."""
        r, c, k = self.unindex(s)
        dr, dc = MOVES[a]
        nr, nc = r + dr, c + dc
        if not (0 <= nr < self.H and 0 <= nc < self.W) or self.cell(nr, nc) == "#" or \
                (self.cell(nr, nc) == "D" and not k):
            nr, nc = r, c                       # bumped into a wall (or a locked door): stay put
        ch = self.cell(nr, nc)
        if ch == "K":
            k = 1
        if ch == "G":
            return self.index(nr, nc, k), self.goal_reward, True
        if ch == "L":
            return self.index(nr, nc, k), self.lava_reward, True
        if ch == "C":
            return self.index(*self.start, 0), self.cliff_reward, False
        return self.index(nr, nc, k), self.step_reward, False

    def transitions(self, s, a):
        """The rules, as probabilities: [(prob, next_state, reward, done), ...]. Planning methods read these."""
        if self.slip == 0:
            return [(1.0, *self._move(s, a))]
        out = [(1 - self.slip, *self._move(s, a))]
        for side in ((a + 1) % 4, (a + 3) % 4):
            out.append((self.slip / 2, *self._move(s, side)))
        return out

    def reset(self) -> int:
        self.s, self.t = self.index(*self.start, 0), 0
        return self.s

    def step(self, a):
        """Learning methods only get this: try an action, see what happens."""
        if self.slip and self.rng.random() < self.slip:
            a = (a + self.rng.choice((1, 3))) % 4
        self.s, r, done = self._move(self.s, a)
        self.t += 1
        return self.s, r, done or self.t >= self.max_steps

    def states(self):
        return [s for s in range(self.n_states) if self.valid(s)]


# ====================================================================== planning (the rules are known)
def value_iteration(env: GridWorld, gamma: float = 0.95, theta: float = 1e-6, max_sweeps: int = 500):
    """Bellman optimality, applied until nothing changes: V(s) = max_a sum_s' p(s'|s,a) [r + gamma V(s')].
    Returns the values and the values after every sweep (for animations)."""
    V = np.zeros(env.n_states)
    sweeps = [V.copy()]
    for _ in range(max_sweeps):
        delta = 0.0
        for s in env.states():
            if env.terminal(s):
                continue
            best = max(sum(p * (r + gamma * V[s2] * (not d)) for p, s2, r, d in env.transitions(s, a))
                       for a in range(4))
            delta = max(delta, abs(best - V[s]))
            V[s] = best
        sweeps.append(V.copy())
        if delta < theta:
            break
    return V, sweeps


def q_from_v(env: GridWorld, V, gamma: float = 0.95):
    Q = np.zeros((env.n_states, 4))
    for s in env.states():
        if not env.terminal(s):
            for a in range(4):
                Q[s, a] = sum(p * (r + gamma * V[s2] * (not d)) for p, s2, r, d in env.transitions(s, a))
    return Q


def policy_evaluation(env: GridWorld, policy, gamma: float = 0.95, theta: float = 1e-6):
    """How good is THIS policy? V(s) = sum_s' p(s'|s,pi(s)) [r + gamma V(s')], iterated."""
    V = np.zeros(env.n_states)
    while True:
        delta = 0.0
        for s in env.states():
            if env.terminal(s):
                continue
            v = sum(p * (r + gamma * V[s2] * (not d)) for p, s2, r, d in env.transitions(s, policy[s]))
            delta, V[s] = max(delta, abs(v - V[s])), v
        if delta < theta:
            return V


def policy_iteration(env: GridWorld, gamma: float = 0.95):
    """Evaluate the policy, improve it greedily, repeat. Usually converges in a handful of rounds."""
    policy = np.zeros(env.n_states, dtype=int)
    rounds = []
    while True:
        V = policy_evaluation(env, policy, gamma)
        new = q_from_v(env, V, gamma).argmax(1)
        rounds.append((V.copy(), policy.copy()))
        if all(new[s] == policy[s] for s in env.states() if not env.terminal(s)):
            return V, policy, rounds
        policy = new


# ====================================================================== learning (only by trying)
def eps_greedy(Q, s, eps, rng):
    if rng.random() < eps:
        return rng.randrange(Q.shape[1])
    q = Q[s]
    best = np.flatnonzero(q == q.max())
    return int(rng.choice(list(best)))


def td_control(env: GridWorld, method: str = "q_learning", episodes: int = 300, alpha: float = 0.5,
               gamma: float = 0.95, eps: float = 0.1, seed: int = 0, snapshot_every: int = 0):
    """Temporal-difference control. After every single step, nudge Q(s,a) toward a one-step target:

        SARSA           r + gamma Q(s', a')            a' = the action we will actually take (on-policy)
        Q-learning      r + gamma max_a Q(s', a)       the best action, whatever we do (off-policy)
        expected_sarsa  r + gamma E_pi[Q(s', .)]       the average under our epsilon-greedy policy
        double_q        two tables; one picks the action, the other scores it (fixes max's optimism)

    Returns Q and a log: per-episode return/length and optional Q snapshots."""
    rng = random.Random(seed)
    env.rng = random.Random(seed + 1)
    Q = np.zeros((env.n_states, 4))
    Q2 = np.zeros_like(Q)
    log = {"returns": [], "lengths": [], "snapshots": []}
    for ep in range(episodes):
        s, done, total, n = env.reset(), False, 0.0, 0
        Qa = Q + Q2 if method == "double_q" else Q
        a = eps_greedy(Qa, s, eps, rng)
        while not done:
            s2, r, done = env.step(a)
            total += r
            n += 1
            Qa = Q + Q2 if method == "double_q" else Q
            a2 = eps_greedy(Qa, s2, eps, rng)
            terminal = done and env.terminal(s2)
            if method == "sarsa":
                target = r + gamma * Q[s2, a2] * (not terminal)
            elif method == "expected_sarsa":
                probs = np.full(4, eps / 4)
                probs[int(Q[s2].argmax())] += 1 - eps
                target = r + gamma * (probs @ Q[s2]) * (not terminal)
            elif method == "double_q":
                A, B = (Q, Q2) if rng.random() < 0.5 else (Q2, Q)
                target = r + gamma * B[s2, int(A[s2].argmax())] * (not terminal)
                A[s, a] += alpha * (target - A[s, a])
                s, a = s2, a2
                continue
            else:
                target = r + gamma * Q[s2].max() * (not terminal)
            Q[s, a] += alpha * (target - Q[s, a])
            s, a = s2, a2
        log["returns"].append(total)
        log["lengths"].append(n)
        if snapshot_every and ep % snapshot_every == 0:
            log["snapshots"].append((Q + Q2 if method == "double_q" else Q).copy())
    return (Q + Q2) / 2 if method == "double_q" else Q, log


def q_learning(env, **kw):
    return td_control(env, "q_learning", **kw)


def sarsa(env, **kw):
    return td_control(env, "sarsa", **kw)


def monte_carlo(env: GridWorld, episodes: int = 300, gamma: float = 0.95, eps: float = 0.1, seed: int = 0):
    """Every-visit Monte Carlo control: play a whole episode, THEN credit every step with the return that followed."""
    rng = random.Random(seed)
    env.rng = random.Random(seed + 1)
    Q = np.zeros((env.n_states, 4))
    N = np.zeros_like(Q)
    log = {"returns": [], "lengths": []}
    for _ in range(episodes):
        s, done, traj = env.reset(), False, []
        while not done:
            a = eps_greedy(Q, s, eps, rng)
            s2, r, done = env.step(a)
            traj.append((s, a, r))
            s = s2
        G = 0.0
        for s, a, r in reversed(traj):
            G = r + gamma * G
            N[s, a] += 1
            Q[s, a] += (G - Q[s, a]) / N[s, a]
        log["returns"].append(sum(r for _, _, r in traj))
        log["lengths"].append(len(traj))
    return Q, log


def greedy_path(env: GridWorld, Q_or_policy, max_steps: int = 100):
    """Follow the greedy policy from the start (no slipping). Returns the visited cells."""
    pol = Q_or_policy.argmax(1) if np.ndim(Q_or_policy) == 2 else Q_or_policy
    slip, env.slip = env.slip, 0.0
    s = env.reset()
    path = [env.unindex(s)[:2]]
    for _ in range(max_steps):
        s, _, done = env.step(int(pol[s]))
        path.append(env.unindex(s)[:2])
        if done:
            break
    env.slip = slip
    return path


def greedy_return(env: GridWorld, Q_or_policy, max_steps: int = 200) -> float:
    """Total (undiscounted) reward of one greedy episode without slipping: the 'best possible' line for plots."""
    pol = Q_or_policy.argmax(1) if np.ndim(Q_or_policy) == 2 else Q_or_policy
    slip, env.slip = env.slip, 0.0
    s, total = env.reset(), 0.0
    for _ in range(max_steps):
        s, r, done = env.step(int(pol[s]))
        total += r
        if done:
            break
    env.slip = slip
    return total


def smooth(x, w: int = 20):
    x = np.asarray(x, dtype=float)
    if len(x) < w:
        return x
    c = np.cumsum(np.insert(x, 0, 0))
    return np.concatenate([np.cumsum(x[:w - 1]) / np.arange(1, w), (c[w:] - c[:-w]) / w])

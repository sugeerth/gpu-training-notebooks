"""Deep RL: when there are too many states for a table, a neural network learns the values or the policy.

    CartPole       balance a pole on a cart by pushing left or right; +1 for every step it stays up (max 500).
                   Same physics as the classic Gym task, written in numpy so there is nothing to install.

    dqn(...)       learn Q(s, a) with a network: replay buffer + target network (Mnih et al. 2015)
    reinforce(...) push up log-prob of actions in proportion to the return that followed (Williams 1992)
    a2c(...)       the same, with a learned critic V(s) as the baseline (advantage = return - V)
    ppo(...)       critic + GAE + a clipped ratio so each update stays close to the data (Schulman et al. 2017)

Each returns {"policy": net, "history": [{"steps", "return"}...]}; `play(policy)` returns frames for animations.
"""
from __future__ import annotations

import copy
import math
import random

import numpy as np
import torch
import torch.nn as nn


class CartPole:
    """N independent carts at once (vectorised). Observation: [x, x_dot, theta, theta_dot]. Actions: 0 left, 1 right."""

    gravity, masscart, masspole, length, force_mag, tau = 9.8, 1.0, 0.1, 0.5, 10.0, 0.02
    theta_limit, x_limit, max_steps = 12 * 2 * math.pi / 360, 2.4, 500

    def __init__(self, n: int = 1, seed: int = 0):
        self.n = n
        self.rng = np.random.default_rng(seed)
        self.state = np.zeros((n, 4))
        self.t = np.zeros(n, dtype=int)
        self.reset()

    def reset(self, idx=None):
        idx = np.arange(self.n) if idx is None else idx
        self.state[idx] = self.rng.uniform(-0.05, 0.05, (len(idx), 4))
        self.t[idx] = 0
        return self.state.copy()

    def step(self, action):
        x, x_dot, th, th_dot = self.state.T
        force = np.where(np.asarray(action) == 1, self.force_mag, -self.force_mag)
        total, pml = self.masscart + self.masspole, self.masspole * self.length
        cos, sin = np.cos(th), np.sin(th)
        temp = (force + pml * th_dot ** 2 * sin) / total
        th_acc = (self.gravity * sin - cos * temp) / (self.length * (4 / 3 - self.masspole * cos ** 2 / total))
        x_acc = temp - pml * th_acc * cos / total
        x, x_dot = x + self.tau * x_dot, x_dot + self.tau * x_acc
        th, th_dot = th + self.tau * th_dot, th_dot + self.tau * th_acc
        self.state = np.stack([x, x_dot, th, th_dot], 1)
        self.t += 1
        fell = (np.abs(x) > self.x_limit) | (np.abs(th) > self.theta_limit)
        timeout = self.t >= self.max_steps
        obs = self.state.copy()                    # the observation that ended the episode, before auto-reset
        done = fell | timeout
        if done.any():
            self.reset(np.flatnonzero(done))
        return obs, np.ones(self.n), fell, timeout


def mlp(inp, out, h=64):
    return nn.Sequential(nn.Linear(inp, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, out))


class ActorCritic(nn.Module):
    def __init__(self, h=64, critic=True):
        super().__init__()
        self.pi = mlp(4, 2, h)
        self.v = mlp(4, 1, h) if critic else None

    def dist(self, obs):
        return torch.distributions.Categorical(logits=self.pi(obs))

    def act(self, obs, greedy=False):
        with torch.no_grad():
            o = torch.as_tensor(obs, dtype=torch.float32)
            return (self.pi(o).argmax(-1) if greedy else self.dist(o).sample()).numpy()


@torch.no_grad()
def evaluate(policy, episodes: int = 10, seed: int = 123, greedy: bool = True) -> float:
    env = CartPole(episodes, seed=seed)
    obs, alive, total = env.reset(), np.ones(episodes, bool), np.zeros(episodes)
    for _ in range(CartPole.max_steps):
        a = policy.act(obs, greedy=greedy) if hasattr(policy, "act") else policy(obs)
        obs, r, fell, timeout = env.step(a)
        total += r * alive
        alive &= ~(fell | timeout)
        if not alive.any():
            break
    return float(total.mean())


def play(policy, seed: int = 7, max_steps: int = 500, greedy: bool = True):
    """One episode's states, for drawing the cart and pole."""
    env = CartPole(1, seed=seed)
    obs, frames = env.reset(), []
    for _ in range(max_steps):
        frames.append(env.state[0].copy())
        a = policy.act(obs, greedy=greedy) if hasattr(policy, "act") else policy(obs)
        obs, _, fell, timeout = env.step(a)
        if fell[0] or timeout[0]:
            break
    return np.array(frames)


# =================================================================================== value-based: DQN
class QNet(nn.Module):
    def __init__(self, h=64):
        super().__init__()
        self.q = mlp(4, 2, h)

    def act(self, obs, greedy=True, eps=0.0):
        if not greedy and random.random() < eps:
            return np.random.randint(0, 2, len(obs))
        with torch.no_grad():
            return self.q(torch.as_tensor(obs, dtype=torch.float32)).argmax(-1).numpy()


def dqn(steps: int = 30000, n_envs: int = 4, lr: float = 5e-4, gamma: float = 0.99, batch: int = 128,
        buffer: int = 50000, target_every: int = 1000, eps_start: float = 1.0, eps_end: float = 0.05,
        eps_decay: float = 0.5, eval_every: int = 2000, seed: int = 0, double: bool = True):
    """Deep Q-Network. Q(s,a) <- r + gamma * max_a' Q_target(s',a'). The replay buffer breaks the correlation between
    consecutive steps; the target network is a slow copy so the target doesn't chase itself. `double` = Double DQN."""
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    env = CartPole(n_envs, seed=seed)
    q = QNet()
    tgt = copy.deepcopy(q)
    opt = torch.optim.Adam(q.parameters(), lr)
    S = np.zeros((buffer, 4), np.float32); A = np.zeros(buffer, np.int64); Rw = np.zeros(buffer, np.float32)
    S2 = np.zeros((buffer, 4), np.float32); D = np.zeros(buffer, np.float32)
    ptr = size = 0
    obs = env.reset()
    hist = []
    for t in range(0, steps, n_envs):
        eps = max(eps_end, eps_start - (eps_start - eps_end) * t / (eps_decay * steps))
        a = q.act(obs, greedy=False, eps=eps)
        nxt, r, fell, timeout = env.step(a)
        for i in range(n_envs):
            S[ptr], A[ptr], Rw[ptr], S2[ptr], D[ptr] = obs[i], a[i], r[i], nxt[i], float(fell[i])
            ptr = (ptr + 1) % buffer; size = min(size + 1, buffer)
        obs = env.state.copy()
        if size >= 1000:
            idx = np.random.randint(0, size, batch)
            s, s2 = torch.from_numpy(S[idx]), torch.from_numpy(S2[idx])
            with torch.no_grad():
                if double:
                    a2 = q.q(s2).argmax(1, keepdim=True)
                    nq = tgt.q(s2).gather(1, a2).squeeze(1)
                else:
                    nq = tgt.q(s2).max(1).values
                y = torch.from_numpy(Rw[idx]) + gamma * nq * (1 - torch.from_numpy(D[idx]))
            pred = q.q(s).gather(1, torch.from_numpy(A[idx])[:, None]).squeeze(1)
            loss = nn.functional.smooth_l1_loss(pred, y)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(q.parameters(), 10); opt.step()
        if t // n_envs % (target_every // n_envs) == 0:
            tgt.load_state_dict(q.state_dict())
        if t % eval_every < n_envs:
            hist.append({"steps": t, "return": evaluate(q), "eps": eps})
    hist.append({"steps": steps, "return": evaluate(q)})
    return {"policy": q, "history": hist, "name": "DQN"}


# =================================================================================== policy gradients
def _collect(env, net, horizon):
    """Run all envs for `horizon` steps. Returns tensors [horizon, n] of obs, actions, rewards, dones, log-probs."""
    obs_l, act_l, rew_l, fell_l, done_l, lp_l = [], [], [], [], [], []
    obs = env.state.copy()
    for _ in range(horizon):
        o = torch.as_tensor(obs, dtype=torch.float32)
        with torch.no_grad():
            d = net.dist(o)
            a = d.sample()
        nxt, r, fell, timeout = env.step(a.numpy())
        obs_l.append(o); act_l.append(a); lp_l.append(d.log_prob(a))
        rew_l.append(torch.as_tensor(r, dtype=torch.float32))
        fell_l.append(torch.as_tensor(fell, dtype=torch.float32))
        done_l.append(torch.as_tensor(fell | timeout, dtype=torch.float32))
        obs = env.state.copy()
    return (torch.stack(obs_l), torch.stack(act_l), torch.stack(rew_l), torch.stack(fell_l), torch.stack(done_l),
            torch.stack(lp_l), torch.as_tensor(obs, dtype=torch.float32))


def grad_noise(net, lp, adv, chunks: int = 8) -> float:
    """How noisy is this policy-gradient estimate? Split the batch into chunks, compute each chunk's gradient, and
    return mean ||g_k - g||^2 / ||g||^2: above 1 means the noise is bigger than the signal."""
    n = lp.numel() // chunks * chunks
    lp, adv = lp.reshape(-1)[:n].reshape(chunks, -1), adv.reshape(-1)[:n].reshape(chunks, -1)
    params = [p for p in net.pi.parameters()]
    gs = []
    for k in range(chunks):
        g = torch.autograd.grad(-(lp[k] * adv[k]).mean(), params, retain_graph=True)
        gs.append(torch.cat([x.reshape(-1) for x in g]))
    G = torch.stack(gs)
    mean = G.mean(0)
    return float(((G - mean) ** 2).sum(1).mean() / (mean ** 2).sum().clamp(min=1e-12))


def reinforce(steps: int = 60000, n_envs: int = 8, lr: float = 3e-3, gamma: float = 0.99, baseline: str = "none",
              eval_every: int = 4000, seed: int = 0, record_grad_var: bool = False, horizon: int = None):
    """Monte-Carlo policy gradient: grad = E[ G_t * grad log pi(a_t|s_t) ].
    baseline: 'none' (Williams 1992), 'mean' (subtract the batch-average return), 'critic' (A2C: subtract V(s))."""
    torch.manual_seed(seed); np.random.seed(seed)
    env = CartPole(n_envs, seed=seed)
    net = ActorCritic(critic=baseline == "critic")
    opt = torch.optim.Adam(net.parameters(), lr)
    hist, gvars = [], []
    horizon, t = horizon or (32 if baseline == "critic" else 256), 0
    while t < steps:
        obs, act, rew, fell, done, _, last = _collect(env, net, horizon)
        t += horizon * n_envs
        G = torch.zeros_like(rew)
        run = net.v(last).squeeze(-1).detach() if baseline == "critic" else torch.zeros(n_envs)
        for k in reversed(range(horizon)):                 # discounted return-to-go, cut at episode ends
            run = rew[k] + gamma * run * (1 - done[k])
            G[k] = run
        lp = net.dist(obs).log_prob(act)
        if baseline == "critic":
            V = net.v(obs).squeeze(-1)
            adv = (G - V).detach()
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            loss = -(lp * adv).mean() + 0.5 * ((G - V) ** 2).mean()
        else:
            adv = G - (G.mean() if baseline == "mean" else 0.0)
            loss = -(lp * adv).mean()
        if record_grad_var:
            gvars.append(grad_noise(net, lp, adv))
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        if t // eval_every != (t - horizon * n_envs) // eval_every:
            hist.append({"steps": t, "return": evaluate(net)})
    name = {"none": "REINFORCE", "mean": "REINFORCE + baseline", "critic": "A2C (critic baseline)"}[baseline]
    return {"policy": net, "history": hist, "name": name, "adv_var": gvars}


def a2c(**kw):
    return reinforce(baseline="critic", **kw)


def ppo(steps: int = 60000, n_envs: int = 8, horizon: int = 128, lr: float = 3e-3, gamma: float = 0.99,
        lam: float = 0.95, clip: float = 0.2, epochs: int = 4, minibatch: int = 256, ent_coef: float = 0.0,
        eval_every: int = 4000, seed: int = 0):
    """PPO: collect, compute GAE advantages with the critic, then several epochs of clipped updates."""
    torch.manual_seed(seed); np.random.seed(seed)
    env = CartPole(n_envs, seed=seed)
    net = ActorCritic()
    opt = torch.optim.Adam(net.parameters(), lr)
    hist, t = [], 0
    stats = {"clipfrac": []}
    while t < steps:
        obs, act, rew, fell, done, lp_old, last = _collect(env, net, horizon)
        t += horizon * n_envs
        with torch.no_grad():
            V = net.v(obs).squeeze(-1)
            nxtV = torch.cat([V[1:], net.v(last).squeeze(-1)[None]])
            adv = torch.zeros_like(rew)
            gae = torch.zeros(n_envs)
            for k in reversed(range(horizon)):
                # bootstrap through time-outs (the pole was still up), not through falls
                delta = rew[k] + gamma * nxtV[k] * (1 - fell[k]) - V[k]
                gae = delta + gamma * lam * gae * (1 - done[k])
                adv[k] = gae
            ret = adv + V
        O, A_, LP, ADV, RET = (x.reshape(-1, *x.shape[2:]) for x in (obs, act, lp_old, adv, ret))
        ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
        for _ in range(epochs):
            perm = torch.randperm(len(O))
            for i in range(0, len(O), minibatch):
                j = perm[i:i + minibatch]
                d = net.dist(O[j])
                ratio = torch.exp(d.log_prob(A_[j]) - LP[j])
                pg = torch.min(ratio * ADV[j], ratio.clamp(1 - clip, 1 + clip) * ADV[j])
                vloss = ((net.v(O[j]).squeeze(-1) - RET[j]) ** 2).mean()
                loss = -pg.mean() + 0.5 * vloss - ent_coef * d.entropy().mean()
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 0.5); opt.step()
                stats["clipfrac"].append(float(((ratio - 1).abs() > clip).float().mean()))
        if t // eval_every != (t - horizon * n_envs) // eval_every:
            hist.append({"steps": t, "return": evaluate(net)})
    return {"policy": net, "history": hist, "name": "PPO", "stats": stats}

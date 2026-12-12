"""LLM-style reinforcement learning on tiny language models: every post-training recipe as a set of Lego bricks.

    THE LOOP (what GRPO, DAPO, GSPO, PPO... all share)          THE BRICKS (what each paper changes)
    ┌─► 1. sample G answers for each of B prompts               advantage   who gets credit     (Recipe.adv)
    │   2. score them              (verifier / majority vote)   surrogate   how far to move     (Recipe.loss)
    │   3. rewards -> advantages                                aggregation how tokens average  (Recipe.agg)
    │   4. a few gradient steps on the surrogate loss           filters     which data to keep  (dynamic_sampling...)
    └── 5. repeat                                               token picks which tokens learn  (token_select, cov)

A "language model" here is a GRU with ~30k parameters and a 16-token vocabulary, so a whole RL run takes seconds on a
CPU. The tasks keep what matters for LLM RL: variable-length answers, a sparse 0/1 verifier reward, a weak SFT start,
groups of samples per prompt, and (Addition) a single right answer that majority voting can find without labels.

    from pocketrl import llm
    task = llm.DigitSum()
    base = llm.sft(task)                                    # a weak "base model"
    run = llm.train(task, base, "dapo", steps=60)           # any recipe name, or a Recipe(...)
    run.history[-1]["eval"]

Absolute numbers do not transfer to real LLMs. Which knob moves what, and why, mostly does: the notebooks say where not.
"""
from __future__ import annotations

import copy
import math
import random
from dataclasses import dataclass, field, replace

import torch
import torch.nn as nn

# ------------------------------------------------------------------------------------------------------- vocabulary
EOS, BOS, PLUS = 10, 11, 12            # tokens 0-9 are digits
NVOCAB, NOUT = 16, 11                  # the model reads 16 token types and writes digits or EOS


# ---------------------------------------------------------------------------------------------------------- tasks
class Task:
    """A prompt distribution plus a verifier. Subclasses define prompts, rewards and SFT data."""

    name = "task"
    L = 8                              # longest answer, in tokens (EOS included)
    buckets: list[int] = []            # difficulty buckets, for curricula

    def prompts_for(self, values: list) -> torch.Tensor: raise NotImplementedError
    def sample_values(self, n: int, rng: random.Random) -> list: raise NotImplementedError
    def reward(self, value, answer: list[int]) -> float: raise NotImplementedError
    def sft_example(self, rng: random.Random) -> tuple: raise NotImplementedError
    def bucket(self, value) -> int: return 0

    @staticmethod
    def key(answer: list[int]):
        """What the answer *says*, for majority voting: digits up to EOS (None if it never ended)."""
        return tuple(answer[:answer.index(EOS)]) if EOS in answer else None


class DigitSum(Task):
    """Prompt: a target T (3..30). Answer: digits that add up to T. Many right answers, so exploration matters."""

    name, L = "digit sum", 8
    buckets = list(range(3, 31))

    def prompts_for(self, values):
        return torch.tensor([[t // 10, t % 10, BOS] for t in values])

    def sample_values(self, n, rng):
        return [rng.randint(3, 30) for _ in range(n)]

    def reward(self, t, answer):
        k = self.key(answer)
        return 1.0 if k and sum(k) == t else 0.0

    def sft_example(self, rng):
        while True:
            d = [rng.randint(0, 9) for _ in range(rng.randint(1, 5))]
            if 3 <= sum(d) <= 30:
                return sum(d), d

    def bucket(self, t):
        return t


class Addition(Task):
    """Prompt: a + b. Answer: the digits of the sum. Exactly one right answer, so majority voting can find it
    without labels (TTRL). `small=True` (the default) keeps b to one digit, which a tiny GRU can learn."""

    name, L = "addition", 4

    def __init__(self, small: bool = True):
        self.small = small
        self.buckets = list(range(0, 19))

    def prompts_for(self, values):
        return torch.tensor([[a // 10, a % 10, PLUS, b // 10, b % 10, BOS] for a, b in values])

    def sample_values(self, n, rng):
        return [(rng.randint(10, 99), rng.randint(0, 9) if self.small else rng.randint(10, 99)) for _ in range(n)]

    def reward(self, ab, answer):
        return 1.0 if self.key(answer) == tuple(int(c) for c in str(sum(ab))) else 0.0

    def sft_example(self, rng):
        (a, b), = self.sample_values(1, rng)
        return (a, b), [int(c) for c in str(a + b)]

    def bucket(self, ab):
        return ab[0] % 10 + ab[1] % 10          # the ones digits decide the carry: the hard part


# ---------------------------------------------------------------------------------------------------------- model
class TinyLM(nn.Module):
    """A tiny autoregressive language model: embed tokens, run a GRU, predict the next token."""

    def __init__(self, h: int = 64):
        super().__init__()
        self.h = h
        self.emb = nn.Embedding(NVOCAB, h)
        self.gru = nn.GRU(h, h, batch_first=True)
        self.out = nn.Linear(h, NOUT)
        self.value = None                       # PPO bolts a critic head on here

    def forward(self, prompts, gen):
        """Teacher forcing: logits (and values) for every answer position. prompts end with BOS."""
        x = torch.cat([prompts, gen[:, :-1]], 1)
        hs, _ = self.gru(self.emb(x))
        hs = hs[:, prompts.shape[1] - 1:]
        return self.out(hs), (self.value(hs).squeeze(-1) if self.value is not None else None)


@dataclass
class Batch:
    values: list                 # what each prompt asks (T, or (a, b))
    prompts: torch.Tensor        # [n, P]
    gen: torch.Tensor            # [n, L] answer tokens (EOS-padded)
    mask: torch.Tensor           # [n, L] 1 for answer tokens up to and including EOS
    logp: torch.Tensor           # [n, L] the sampler's log-probs
    trunc: torch.Tensor          # [n] never produced EOS
    reward: torch.Tensor = None  # [n] verifier reward (the truth)

    def select(self, idx):
        return Batch([self.values[i] for i in idx.tolist()], self.prompts[idx], self.gen[idx], self.mask[idx],
                     self.logp[idx], self.trunc[idx], None if self.reward is None else self.reward[idx])

    @staticmethod
    def cat(a, b):
        return Batch(a.values + b.values, *(torch.cat([x, y]) for x, y in
                     zip((a.prompts, a.gen, a.mask, a.logp, a.trunc, a.reward),
                         (b.prompts, b.gen, b.mask, b.logp, b.trunc, b.reward))))


@torch.no_grad()
def sample(pol: TinyLM, task: Task, values: list, temp: float = 1.0, noise: float = 0.0) -> Batch:
    """Generate one answer per prompt. noise > 0 imitates a separate inference engine (vLLM, SGLang) whose numbers
    differ slightly from the trainer's: the train/inference mismatch."""
    prompts = task.prompts_for(values)
    n = len(values)
    _, h = pol.gru(pol.emb(prompts))
    tok = torch.full((n,), BOS)
    done = torch.zeros(n, dtype=torch.bool)
    gen, logp = [], []
    for t in range(task.L):
        if t:
            o, h = pol.gru(pol.emb(tok)[:, None], h)
            last = o[:, 0]
        else:
            last = h[0]
        lg = pol.out(last) / temp
        if noise:
            lg = lg + noise * torch.randn_like(lg)
        dist = torch.distributions.Categorical(logits=lg)
        a = torch.where(done, torch.full((n,), EOS), dist.sample())
        gen.append(a); logp.append(dist.log_prob(a))
        tok = a
        done |= a == EOS
    gen = torch.stack(gen, 1)
    ended = (gen == EOS).any(1)
    first = torch.where(ended, (gen == EOS).float().argmax(1), torch.full((n,), task.L - 1))
    mask = (torch.arange(task.L)[None] <= first[:, None]).float()
    R = torch.tensor([task.reward(v, g.tolist()) for v, g in zip(values, gen)])
    return Batch(values, prompts, gen, mask, torch.stack(logp, 1), ~ended, R)


def token_logps(pol, batch: Batch):
    """Log-prob of every generated token under `pol`, the full log-softmax (for entropy), and critic values."""
    logits, values = pol(batch.prompts, batch.gen)
    lp_all = torch.log_softmax(logits, -1)
    return lp_all.gather(-1, batch.gen[..., None]).squeeze(-1), lp_all, values


@torch.no_grad()
def evaluate(pol, task: Task, n: int = 512, seed: int = 123, k: int = 1, temp: float = 1.0) -> dict:
    """Success on fixed held-out prompts. With k > 1 also pass@k (unbiased estimator from 2k samples per prompt)."""
    rng = random.Random(seed)
    torch.manual_seed(seed)
    if k == 1:
        b = sample(pol, task, task.sample_values(n, rng), temp=temp)
        return {"success": b.reward.mean().item(), "length": b.mask.sum(1).mean().item()}
    m, s = max(n // 4, 32), 2 * k
    vals = task.sample_values(m, rng)
    b = sample(pol, task, [v for v in vals for _ in range(s)], temp=temp)
    c = b.reward.view(m, s).sum(1)
    pk = [1 - math.comb(s - int(ci), k) / math.comb(s, k) for ci in c]
    distinct = [len({task.key(b.gen[i * s + j].tolist()) for j in range(s) if b.reward[i * s + j] > 0})
                for i in range(m)]
    return {"success": b.reward.mean().item(), f"pass@{k}": sum(pk) / m, "length": b.mask.sum(1).mean().item(),
            "distinct": sum(distinct) / m}     # different right answers per prompt among the 2k tries: diversity


def sft(task: Task, steps: int = 150, seed: int = 0, lr: float = 3e-3, h: int = 64, batch: int = 64) -> TinyLM:
    """Stage 1, supervised fine-tuning on correct examples. Few steps = a weak but non-zero start, like a base model."""
    torch.manual_seed(seed)
    rng = random.Random(seed)
    pol = TinyLM(h)
    opt = torch.optim.Adam(pol.parameters(), lr)
    for _ in range(steps):
        ex = [task.sft_example(rng) for _ in range(batch)]
        vals = [v for v, _ in ex]
        gen = torch.tensor([a + [EOS] * (task.L - len(a)) for _, a in ex])
        b = Batch(vals, task.prompts_for(vals), gen, None, None, None)
        lp, _, _ = token_logps(pol, b)
        mask = (torch.arange(task.L)[None] <= (gen == EOS).float().argmax(1)[:, None]).float()
        loss = -(lp * mask).sum() / mask.sum()
        opt.zero_grad(); loss.backward(); opt.step()
    return pol


# ------------------------------------------------------------------------------------------------------- recipes
@dataclass(frozen=True)
class Recipe:
    """Every RL post-training method is a choice of bricks. Defaults = vanilla GRPO without KL."""

    name: str = "custom"
    adv: str = "grpo"            # reinforce | rloo | grpo | drgrpo | reinforcepp | qae | passk | gae (needs critic)
    loss: str = "clip"           # clip | plain | gspo | cispo | sapo | oapl
    agg: str = "seq"             # seq: average per answer, then over answers (GRPO) | token (DAPO) | const (Dr. GRPO)
    eps: float = 0.2             # clip range below 1 ...
    eps_high: float = 0.2        # ... and above 1 (DAPO's clip-higher raises this)
    beta: float = 0.0            # KL to the frozen start (k3 estimator)
    mu: int = 2                  # gradient steps per batch of rollouts
    dynamic_sampling: bool = False   # DAPO: resample until groups disagree
    filter_zero_std: bool = False    # drop groups where every answer got the same reward
    mask_truncated: bool = False     # answers that never ended teach nothing
    token_select: str = ""       # "forking": train only the top-entropy tokens (Wang et al. 2025, the 80/20 rule)
    top_entropy: float = 0.2
    cov: str = ""                # "clip_cov" | "kl_cov" (Cui et al. 2025): calm the tokens that drive entropy collapse
    cov_frac: float = 0.02
    kl_cov_coef: float = 1.0
    is_fix: str = ""             # "tis" | "icepop": correct the trainer/sampler mismatch
    qae_k: float = 0.6           # QAE: the quantile used as the baseline
    passk: int = 4               # Pass@k training: the k in the reward
    oapl_beta: float = 0.5       # OAPL: the KL strength in the closed-form target
    gspo_eps: float = 0.04
    critic: bool = False         # PPO: learn a value function, advantages by GAE
    lam: float = 0.95
    ref_reset_every: int = 0     # ProRL: move the KL anchor to the current policy every K steps
    card: str = ""

    def but(self, **kw) -> "Recipe":
        """A variant: RECIPES['grpo'].but(eps_high=0.28, name='grpo + clip-higher')."""
        return replace(self, **kw)


R0 = Recipe()
RECIPES: dict[str, Recipe] = {r.name: r for r in [
    # --- the classics
    R0.but(name="reinforce", adv="reinforce", loss="plain", mu=1, card="reinforce"),
    R0.but(name="rloo", adv="rloo", loss="plain", mu=1, card="rloo"),
    R0.but(name="ppo", adv="gae", critic=True, agg="token", card="ppo"),
    R0.but(name="reinforcepp", adv="reinforcepp", agg="token", card="reinforcepp"),
    R0.but(name="grpo", beta=0.04, card="grpo"),
    # --- 2025: fixing GRPO
    R0.but(name="drgrpo", adv="drgrpo", agg="const", card="drgrpo"),
    R0.but(name="dapo", agg="token", eps_high=0.28, dynamic_sampling=True, mask_truncated=True, card="dapo"),
    R0.but(name="gspo", loss="gspo", card="gspo"),
    R0.but(name="cispo", loss="cispo", agg="token", eps_high=0.28, card="cispo"),
    R0.but(name="sapo", loss="sapo", card="sapo"),
    R0.but(name="nemotron", adv="rloo", agg="token", eps_high=0.28, filter_zero_std=True, mask_truncated=True,
           is_fix="icepop", card="nemotron"),
    # --- the frontier: exploration, credit, off-policy
    R0.but(name="forking", agg="token", eps_high=0.28, token_select="forking", card="forking"),
    R0.but(name="clip_cov", agg="token", cov="clip_cov", card="clip_cov"),
    R0.but(name="kl_cov", agg="token", cov="kl_cov", card="kl_cov"),
    R0.but(name="qae", adv="qae", agg="token", eps_high=0.28, card="qae"),
    R0.but(name="passk", adv="passk", agg="token", eps_high=0.28, card="passk"),
    R0.but(name="oapl", loss="oapl", adv="none", mu=2, card="oapl"),
]}


def get_recipe(r) -> Recipe:
    return r if isinstance(r, Recipe) else RECIPES[r]


# ---------------------------------------------------------------------------------------------- advantage bricks
def advantages(recipe: Recipe, R: torch.Tensor, G: int) -> torch.Tensor:
    """One number per answer: how much better it was than expected. The heart of every critic-free method."""
    Rg = R.view(-1, G)
    mean, std = Rg.mean(1, keepdim=True), Rg.std(1, keepdim=True)
    a = recipe.adv
    if a == "reinforce":                    # Williams 1992: the raw reward. Unbiased, very noisy
        return R.clone()
    if a == "rloo":                         # baseline = the mean of the OTHER G-1 answers
        return (Rg - (Rg.sum(1, keepdim=True) - Rg) / (G - 1)).view(-1)
    if a == "drgrpo":                       # centre, but no division by std: no bias toward too-easy/hard prompts
        return (Rg - mean).view(-1)
    if a == "reinforcepp":                  # centre per prompt, normalise over the whole batch
        x = (Rg - mean).view(-1)
        return (x - x.mean()) / (x.std() + 1e-4)
    if a == "qae":                          # QAE: baseline = the K-quantile, not the mean. Hard prompts: only the rare
        q = torch.quantile(Rg, recipe.qae_k, dim=1, keepdim=True, interpolation="lower")   # successes move;
        return (Rg - q).view(-1)                                                          # easy: only failures
    if a == "passk":                        # Pass@k training: reward a SET of k answers if any one is right
        return passk_advantages(Rg, recipe.passk).view(-1)
    if a == "none":
        return R.clone()
    return ((Rg - mean) / (std + 1e-4)).view(-1)    # GRPO: z-score within the group


def passk_advantages(Rg: torch.Tensor, k: int) -> torch.Tensor:
    """The closed-form group advantage of Pass@k training (Chen et al. 2025): the expected pass@k reward of the
    k-subsets each answer could belong to. Wrong answers in a group that already has a right one are punished less,
    so the model keeps exploring instead of collapsing onto one answer."""
    n = Rg.shape[1]
    out = torch.zeros_like(Rg)
    for i, row in enumerate(Rg):
        c = int(row.sum().item())
        Rbar = 1 - math.comb(n - c, k) / math.comb(n, k)
        sd = math.sqrt(max(Rbar * (1 - Rbar), 0))
        if sd < 1e-8:
            continue
        a_pos = (1 - Rbar) / sd
        a_neg = (1 - Rbar - math.comb(n - c - 1, k - 1) / math.comb(n - 1, k - 1)) / sd
        out[i] = torch.where(row > 0, torch.tensor(a_pos), torch.tensor(a_neg))
    return out


# ---------------------------------------------------------------------------------------------- the loss brick
def _agg(recipe, x, m, L):
    if recipe.agg == "token":
        return (x * m).sum() / m.sum().clamp(min=1)
    if recipe.agg == "const":
        return (x * m).sum() / (m.shape[0] * L)
    return ((x * m).sum(1) / m.sum(1).clamp(min=1)).mean()


def surrogate_loss(recipe: Recipe, lp, lp_old, lp_inf, lp_ref, A, m, L, stats, ent=None, oapl_target=None):
    """The number we minimise. lp: current token log-probs; lp_old: the policy that generated the data, as the trainer
    computes it; lp_inf: as the sampler computed it; lp_ref: the frozen start; A: one advantage per answer."""
    ratio = torch.exp(lp - lp_old)
    At = A[:, None].expand_as(lp)
    m = m.clone()
    stats["clipped"] = (((ratio < 1 - recipe.eps) | (ratio > 1 + recipe.eps_high)).float() * m).sum().item() \
        / m.sum().clamp(min=1).item()

    if recipe.loss == "oapl":     # OAPL-style: regress beta*log(pi/pi_behaviour) onto r - V*; no ratios, no clipping
        seq = ((lp - lp_old) * m).sum(1)
        return ((recipe.oapl_beta * seq - oapl_target) ** 2).mean()

    if recipe.token_select == "forking":            # only the top-entropy ("forking") tokens get a gradient
        thr = torch.quantile(ent[m.bool()], 1 - recipe.top_entropy)
        m = m * (ent >= thr).float()
    if recipe.is_fix:                               # trainer vs sampler disagreement, per token
        w = torch.exp(lp_old - lp_inf)
        if recipe.is_fix == "icepop":
            keep = ((w > 0.5) & (w < 2.0)).float()
            stats["masked"] = 1 - (keep * m).sum().item() / m.sum().clamp(min=1).item()
            m = m * keep
    extra = 0.0
    if recipe.cov:                                  # covariance between a token's log-prob and its advantage
        v = m.bool()
        cov = torch.zeros_like(lp)
        cov[v] = ((lp.detach()[v] - lp.detach()[v].mean()) * (At[v] - At[v].mean()))
        n_pick = max(1, int(recipe.cov_frac * v.sum().item()))
        if recipe.cov == "clip_cov":                # Clip-Cov: detach a random few of the high-covariance tokens
            hi = (cov > 0) & v
            cand = hi.nonzero()
            if len(cand):
                pick = cand[torch.randperm(len(cand))[:n_pick]]
                m[pick[:, 0], pick[:, 1]] = 0
        else:                                       # KL-Cov: a KL leash on the top-covariance tokens
            top = torch.topk(cov[v], min(n_pick, int(v.sum()))).indices
            sel = torch.zeros(int(v.sum()))
            sel[top] = 1
            pen = torch.zeros_like(lp)
            pen[v] = sel * 0.5 * (lp[v] - lp_old[v]) ** 2
            extra = recipe.kl_cov_coef * pen.sum() / m.sum().clamp(min=1)

    if recipe.loss == "plain":
        obj = ratio * At
    elif recipe.loss == "gspo":                     # GSPO: ONE ratio per answer (geometric mean over its tokens)
        s = torch.exp(((lp - lp_old) * m).sum(1) / m.sum(1).clamp(min=1))
        e = recipe.gspo_eps
        return -torch.min(s * A, s.clamp(1 - e, 1 + e) * A).mean() + extra
    elif recipe.loss == "cispo":                    # CISPO: clip the weight, never drop the token's gradient
        obj = ratio.clamp(max=1 + recipe.eps_high).detach() * At * lp
    elif recipe.loss == "sapo":                     # SAPO: a smooth sigmoid gate instead of a hard clip
        tau = torch.where(At > 0, torch.tensor(1.0), torch.tensor(1.05))
        obj = torch.sigmoid(tau * (ratio - 1)) * 4 / tau * At
    else:                                           # PPO / GRPO clipped surrogate
        obj = torch.min(ratio * At, ratio.clamp(1 - recipe.eps, 1 + recipe.eps_high) * At)
    if recipe.is_fix == "tis":
        obj = obj * torch.exp(lp_old - lp_inf).clamp(max=2.0)
    if recipe.beta:
        obj = obj - recipe.beta * (torch.exp(lp_ref - lp) - (lp_ref - lp) - 1)   # k3 KL estimate, always >= 0
    return -_agg(recipe, obj, m, L) + extra


# ---------------------------------------------------------------------------------------------- rewards
def majority_rewards(task: Task, batch: Batch, G: int) -> torch.Tensor:
    """TTRL: no labels. Within each group, the most common answer is declared right; agreeing with it earns 1."""
    out = torch.zeros(len(batch.values))
    for g in range(len(batch.values) // G):
        keys = [task.key(batch.gen[i].tolist()) for i in range(g * G, (g + 1) * G)]
        votes = {}
        for k in keys:
            if k is not None:
                votes[k] = votes.get(k, 0) + 1
        if not votes:
            continue
        top = max(votes, key=votes.get)
        if list(votes.values()).count(votes[top]) > 1:
            continue                                     # a tie: no winner, no reward for anyone
        for j, k in enumerate(keys):
            out[g * G + j] = float(k == top)
    return out


# ---------------------------------------------------------------------------------------------- curricula
class Curriculum:
    """Choose prompts. 'uniform', or 'goldilocks': favour buckets where success is near 50%, i.e. where a group of
    answers is most likely to disagree and so carry a learning signal (the variance p(1-p) of a 0/1 reward)."""

    def __init__(self, task: Task, kind: str = "uniform", floor: float = 0.05):
        self.task, self.kind, self.floor = task, kind, floor
        self.p = {b: 0.5 for b in task.buckets}

    def values(self, n, rng):
        if self.kind == "uniform":
            return self.task.sample_values(n, rng)
        pool = self.task.sample_values(n * 8, rng)
        w = [self.p[self.task.bucket(v)] * (1 - self.p[self.task.bucket(v)]) + self.floor for v in pool]
        return rng.choices(pool, weights=w, k=n)

    def update(self, values, R):
        for v, r in zip(values, R.tolist()):
            b = self.task.bucket(v)
            self.p[b] = 0.9 * self.p[b] + 0.1 * r


# ---------------------------------------------------------------------------------------------- the trainer
@dataclass
class Run:
    recipe: Recipe
    policy: TinyLM
    history: list = field(default_factory=list)

    def curve(self, key="eval"):
        rows = [r for r in self.history if key in r]
        return [r["step"] for r in rows], [r[key] for r in rows]

    @property
    def final(self):
        return self.curve()[1][-1]


def train(task: Task, base: TinyLM, recipe="grpo", steps: int = 80, B: int = 16, G: int = 8, lr: float = 2e-3,
          seed: int = 0, lag: int = 0, reward: str = "verifier", curriculum: str = "uniform", noise: float = 0.0,
          eval_every: int = 10, eval_n: int = 512, eval_k: int = 1, ref: TinyLM = None, callback=None) -> Run:
    """Online RL. Each step: B prompts x G answers -> rewards -> advantages -> `recipe.mu` gradient steps.

    lag      the sampler gets fresh weights only every lag+1 steps, so its rollouts are up to `lag` updates stale
             (asynchronous / off-policy RL, where inference runs ahead of training)
    reward   'verifier' (the checker) or 'majority' (TTRL: no labels, the group's most common answer wins)
    noise    sampler/trainer numeric mismatch (vLLM vs FSDP); pair with recipe.is_fix
    """
    recipe = get_recipe(recipe)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    pol = copy.deepcopy(base)
    ref = copy.deepcopy(ref or base).eval()
    if recipe.critic:
        pol.value = nn.Linear(pol.h, 1)
    opt = torch.optim.Adam(pol.parameters(), lr)
    past = [copy.deepcopy(pol)]                               # the sampler's (possibly stale) copy of the weights
    cur = Curriculum(task, curriculum)
    run = Run(recipe, pol)

    def rollout():
        vals = [v for v in cur.values(B, rng) for _ in range(G)]
        return sample(past[0], task, vals, noise=noise)

    for step in range(steps):
        b = rollout()
        true_R = b.reward.clone()
        R = majority_rewards(task, b, G) if reward == "majority" else b.reward
        b.reward = R
        row = {"step": step, "reward": true_R.mean().item(), "train_reward": R.mean().item(),
               "length": b.mask.sum(1).mean().item(),
               "zero_std": (R.view(-1, G).std(1) == 0).float().mean().item()}
        if reward == "majority":                         # how often the vote's label is actually right
            row["label_acc"] = (R == true_R).float().mean().item()
        cur.update(b.values, true_R)
        if recipe.dynamic_sampling:                     # DAPO: top the batch up with groups that disagree
            for _ in range(4):
                if (b.reward.view(-1, G).std(1) > 0).sum() >= B:
                    break
                more = rollout()
                more.reward = majority_rewards(task, more, G) if reward == "majority" else more.reward
                b = Batch.cat(b, more)
        if recipe.dynamic_sampling or recipe.filter_zero_std:
            keep = (b.reward.view(-1, G).std(1) > 0).nonzero().squeeze(1)[:B]
            b = b.select((keep[:, None] * G + torch.arange(G)).view(-1))
        if recipe.ref_reset_every and step and step % recipe.ref_reset_every == 0:
            ref = copy.deepcopy(pol).eval()             # ProRL: re-anchor the KL and restart the optimiser
            opt = torch.optim.Adam(pol.parameters(), lr)
            row["ref_reset"] = True
        if len(b.values):
            m = b.mask * (~b.trunc).float()[:, None] if recipe.mask_truncated else b.mask
            with torch.no_grad():
                lp_old, lp_all, _ = token_logps(past[0], b)    # the behaviour policy, as the trainer computes it
                lp_ref, _, _ = token_logps(ref, b)
                ent = -(lp_all.exp() * lp_all).sum(-1)
                row["entropy"] = (ent * b.mask).sum().item() / b.mask.sum().item()
            Gn = G
            target = None
            if recipe.critic:
                A = None
            else:
                A = advantages(recipe, b.reward, Gn)
            if recipe.loss == "oapl":                   # V* = beta * log mean exp(r / beta), per group
                Rg = b.reward.view(-1, Gn) / recipe.oapl_beta
                V = recipe.oapl_beta * (torch.logsumexp(Rg, 1, keepdim=True) - math.log(Gn))
                target = (b.reward.view(-1, Gn) - V).view(-1)
            stats = {}
            if recipe.critic:
                with torch.no_grad():
                    _, _, vals = token_logps(pol, b)
                    vals = vals * b.mask
                    rew = torch.zeros_like(b.mask)
                    rew[torch.arange(len(b.reward)), (b.mask.sum(1) - 1).long()] = b.reward
                    adv = torch.zeros_like(b.mask)
                    gae = torch.zeros(len(b.reward))
                    for t in reversed(range(task.L)):
                        nxt = vals[:, t + 1] if t + 1 < task.L else torch.zeros(len(b.reward))
                        gae = (rew[:, t] + nxt - vals[:, t] + recipe.lam * gae) * b.mask[:, t]
                        adv[:, t] = gae
                    ret = adv + vals
                    adv = (adv - adv[b.mask.bool()].mean()) / (adv[b.mask.bool()].std() + 1e-4)
            for _ in range(recipe.mu):
                lp, _, values = token_logps(pol, b)
                if recipe.critic:
                    ratio = torch.exp(lp - lp_old)
                    pg = torch.min(ratio * adv, ratio.clamp(1 - recipe.eps, 1 + recipe.eps_high) * adv)
                    loss = -(pg * m).sum() / m.sum() + 0.5 * (((values - ret) ** 2) * m).sum() / m.sum()
                else:
                    loss = surrogate_loss(recipe, lp, lp_old, b.logp, lp_ref, A, m, task.L, stats, ent, target)
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(pol.parameters(), 1.0); opt.step()
            row.update(stats)
        if (step + 1) % (lag + 1) == 0:
            past[0] = copy.deepcopy(pol)                # weight sync: the sampler catches up
        row["staleness"] = step % (lag + 1)
        if step % eval_every == eval_every - 1 or step == steps - 1:
            ev = evaluate(pol, task, n=eval_n, k=eval_k)
            row["eval"] = ev["success"]
            row.update({k: v for k, v in ev.items() if k.startswith("pass@")})
        run.history.append(row)
        if callback:
            callback(row)
    return run


# ---------------------------------------------------------------------------------------------- offline + distill
def preference_pairs(pol, task: Task, n_prompts: int = 512, G: int = 8, seed: int = 0) -> dict:
    """Sample G answers per prompt; pair a right one (chosen) with a wrong one (rejected)."""
    rng = random.Random(seed)
    torch.manual_seed(seed)
    vals = [v for v in task.sample_values(n_prompts, rng) for _ in range(G)]
    b = sample(pol, task, vals)
    c, r = [], []
    for p in range(n_prompts):
        idx = range(p * G, (p + 1) * G)
        good = [i for i in idx if b.reward[i] == 1]
        bad = [i for i in idx if b.reward[i] == 0]
        for x, y in zip(good, bad):
            c.append(x); r.append(y)
    c, r = torch.tensor(c, dtype=torch.long), torch.tensor(r, dtype=torch.long)
    return {"chosen": b.select(c), "rejected": b.select(r)}


def train_preference(task: Task, base: TinyLM, data: dict, method: str = "dpo", steps: int = 80, bs: int = 64,
                     lr: float = 2e-3, seed: int = 0, beta: float = None, eval_every: int = 10) -> Run:
    """Offline preference optimisation (DPO, SimPO, ORPO, KTO): learn from fixed pairs, no sampling during training."""
    torch.manual_seed(seed)
    pol, ref = copy.deepcopy(base), copy.deepcopy(base).eval()
    opt = torch.optim.Adam(pol.parameters(), lr)
    n = len(data["chosen"].values)
    run = Run(Recipe(name=method), pol)

    def seq(model, b):
        return (token_logps(model, b)[0] * b.mask).sum(1)

    for step in range(steps):
        i = torch.randint(0, n, (bs,))
        c, r = data["chosen"].select(i), data["rejected"].select(i)
        lc, lr_ = seq(pol, c), seq(pol, r)
        with torch.no_grad():
            rc, rr = seq(ref, c), seq(ref, r)
        F = nn.functional
        if method == "dpo":
            loss = -F.logsigmoid((beta or 1.0) * ((lc - rc) - (lr_ - rr))).mean()
        elif method == "simpo":
            loss = -F.logsigmoid((beta or 2.0) * (lc / c.mask.sum(1) - lr_ / r.mask.sum(1)) - 1.0).mean()
        elif method == "orpo":
            pc = (lc / c.mask.sum(1)).exp().clamp(max=1 - 1e-6)
            pr = (lr_ / r.mask.sum(1)).exp().clamp(max=1 - 1e-6)
            odds = (pc.log() - (-pc).log1p()) - (pr.log() - (-pr).log1p())
            loss = (-(lc / c.mask.sum(1))).mean() - 0.1 * F.logsigmoid(odds).mean()
        elif method == "kto":
            bt = beta or 0.5
            z0 = ((lc - rc).mean() + (lr_ - rr).mean()).clamp(min=0).detach() / 2 * bt
            loss = ((1 - torch.sigmoid(bt * (lc - rc) - z0)) + (1 - torch.sigmoid(z0 - bt * (lr_ - rr)))).mean()
        else:
            raise KeyError(method)
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(pol.parameters(), 1.0); opt.step()
        row = {"step": step, "loss": loss.item()}
        if step % eval_every == eval_every - 1 or step == steps - 1:
            row["eval"] = evaluate(pol, task)["success"]
        run.history.append(row)
    return run


def distill(task: Task, student: TinyLM, teacher: TinyLM, steps: int = 80, B: int = 16, G: int = 8,
            lr: float = 2e-3, seed: int = 0, eval_every: int = 10) -> Run:
    """On-policy distillation: the student samples, the teacher grades EVERY token (advantage = log p_teacher -
    log p_student, i.e. per-token reverse KL). A dense signal where RL gets one bit per answer."""
    torch.manual_seed(seed)
    rng = random.Random(seed)
    pol = copy.deepcopy(student)
    opt = torch.optim.Adam(pol.parameters(), lr)
    run = Run(Recipe(name="distill"), pol)
    for step in range(steps):
        b = sample(pol, task, task.sample_values(B * G, rng))
        lp, _, _ = token_logps(pol, b)
        with torch.no_grad():
            lt, _, _ = token_logps(teacher, b)
        adv = (lt - lp).detach()
        loss = -(adv * lp * b.mask).sum() / b.mask.sum()
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(pol.parameters(), 1.0); opt.step()
        row = {"step": step, "reward": b.reward.mean().item(),
               "reverse_kl": (-adv * b.mask).sum().item() / b.mask.sum().item()}
        if step % eval_every == eval_every - 1 or step == steps - 1:
            row["eval"] = evaluate(pol, task)["success"]
        run.history.append(row)
    return run


def compare(task: Task, base: TinyLM, recipes: list, seeds=(0, 1), **kw) -> dict:
    """Run several recipes over several seeds from the same start. Returns {name: [Run, ...]}."""
    out = {}
    for r in recipes:
        r = get_recipe(r)
        out[r.name] = [train(task, base, r, seed=s, **kw) for s in seeds]
    return out

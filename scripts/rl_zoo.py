"""RL zoo: every post-training algorithm, written from its formula, on one task small enough for a CPU.

    THE TASK ("digit sum")                       THE LOOP (online RL)
    prompt : a target T between 3 and 30         ┌─► sample G answers per prompt from the policy
    answer : digits, then <end>                  │   score each with the verifier (1 = correct)
    reward : 1 if the digits add up to T         │   turn rewards into advantages   (the algorithm!)
             (a verifier, like RLVR on math)     │   push up log-probs of good tokens, down for bad
    policy : a tiny GRU language model           └── repeat
             (~35k parameters, trains in seconds)

Why a toy: on a real LLM one GRPO run takes hours, so you can compare two algorithms at most. Here all of them run
in minutes, from the same starting point, on the same prompts, and every line of every loss is visible. The task
has what matters for LLM RL: variable-length answers, a sparse 0/1 reward, a policy that starts weak (a short SFT),
and groups of samples per prompt.

What does not transfer: absolute numbers. Real-scale effects (GSPO's stability on MoE, the train/inference mismatch
that collapses long runs, entropy collapse over thousands of steps) need real scale. The notebook says where.

    python scripts/rl_zoo.py            # every algorithm, 3 seeds, prints a table
"""
from __future__ import annotations

import copy
import random
import time

import torch
import torch.nn as nn

EOS, BOS, V, LMAX = 10, 11, 11, 8          # tokens 0-9 are digits, 10 ends the answer, 11 starts it
TMIN, TMAX = 3, 30
H = 64


def reward_fn(target: int, seq: list[int]) -> float:
    """The verifier: 1 if the answer ends (EOS) and its digits add up to the target, else 0."""
    if EOS not in seq:
        return 0.0
    digits = seq[:seq.index(EOS)]
    return 1.0 if digits and sum(digits) == target else 0.0


class Policy(nn.Module):
    """A tiny autoregressive LM: p(next token | target, tokens so far)."""

    def __init__(self, h: int = H):
        super().__init__()
        self.tgt = nn.Embedding(TMAX + 1, h)
        self.tok = nn.Embedding(12, h)
        self.inp = nn.Linear(2 * h, h)
        self.gru = nn.GRU(h, h, batch_first=True)
        self.out = nn.Linear(h, V)
        self.v = None                          # PPO adds a value head (the critic)

    def forward(self, targets, prev):
        t = self.tgt(targets)[:, None, :].expand(-1, prev.shape[1], -1)
        x = torch.tanh(self.inp(torch.cat([t, self.tok(prev)], -1)))
        hs, _ = self.gru(x)
        return self.out(hs), (self.v(hs).squeeze(-1) if self.v is not None else None)


@torch.no_grad()
def sample(pol, targets, temp: float = 1.0, noise: float = 0.0):
    """Generate answers. temp / noise != default imitates a separate inference engine (vLLM) whose numbers differ
    from the trainer's: the train/inference mismatch. Returns tokens, mask, rewards, sampler log-probs, truncated."""
    n = targets.shape[0]
    seqs = torch.full((n, 1), BOS)
    done = torch.zeros(n, dtype=torch.bool)
    logp_inf = []
    for _ in range(LMAX):
        logits, _ = pol(targets, seqs)
        lg = logits[:, -1] / temp
        if noise:
            lg = lg + noise * torch.randn_like(lg)
        dist = torch.distributions.Categorical(logits=lg)
        a = torch.where(done, torch.full((n,), EOS), dist.sample())
        logp_inf.append(dist.log_prob(a))
        seqs = torch.cat([seqs, a[:, None]], 1)
        done |= a == EOS
    gen = seqs[:, 1:]
    ended = (gen == EOS).any(1)
    first = torch.where(ended, (gen == EOS).float().argmax(1), torch.full((n,), LMAX - 1))
    mask = (torch.arange(LMAX)[None] <= first[:, None]).float()      # answer tokens up to and including EOS
    R = torch.tensor([reward_fn(int(t), g.tolist()) for t, g in zip(targets, gen)])
    return gen, mask, R, torch.stack(logp_inf, 1), ~ended


def token_logps(pol, targets, gen):
    """Teacher-forced log-probs of the generated tokens, the full log-softmax, and values (if a critic exists)."""
    prev = torch.cat([torch.full((gen.shape[0], 1), BOS), gen[:, :-1]], 1)
    logits, values = pol(targets, prev)
    lp = torch.log_softmax(logits, -1)
    return lp.gather(-1, gen[..., None]).squeeze(-1), lp, values


@torch.no_grad()
def evaluate(pol, n: int = 512, seed: int = 123) -> tuple[float, float]:
    """Success rate and mean answer length on fixed held-out prompts."""
    g = torch.Generator().manual_seed(seed)
    tg = torch.randint(TMIN, TMAX + 1, (n,), generator=g)
    torch.manual_seed(seed)
    _, mask, R, _, _ = sample(pol, tg)
    return R.mean().item(), mask.sum(1).mean().item()


def sft_policy(steps: int = 150, seed: int = 0) -> Policy:
    """Stage 1, supervised fine-tuning on correct short answers: a weak but non-zero start (~35%), like a base model."""
    torch.manual_seed(seed)
    rnd = random.Random(seed)
    pol = Policy()
    opt = torch.optim.Adam(pol.parameters(), 3e-3)
    for _ in range(steps):
        seqs, tg = [], []
        while len(seqs) < 64:
            d = [rnd.randint(0, 9) for _ in range(rnd.randint(1, 5))]
            if TMIN <= sum(d) <= TMAX:
                seqs.append(d + [EOS] * (LMAX - len(d))); tg.append(sum(d))
        gen, tg = torch.tensor(seqs), torch.tensor(tg)
        lp, _, _ = token_logps(pol, tg, gen)
        mask = (torch.arange(LMAX)[None] <= (gen == EOS).float().argmax(1)[:, None]).float()
        loss = -(lp * mask).sum() / mask.sum()
        opt.zero_grad(); loss.backward(); opt.step()
    return pol


# ===================================================================================== advantages: who gets credit
def masked_mean(x, m):        # average per answer, then over answers (GRPO): short answers weigh more per token
    return ((x * m).sum(1) / m.sum(1).clamp(min=1)).mean()


def token_mean(x, m):         # every token in the batch counts once (DAPO, CISPO, Nemotron)
    return (x * m).sum() / m.sum().clamp(min=1)


def advantages(name: str, R, G: int):
    Rg = R.view(-1, G)
    mean, std = Rg.mean(1, keepdim=True), Rg.std(1, keepdim=True)
    if name == "reinforce":                         # Williams 1992: the raw reward, no baseline
        return R
    if name in ("rloo", "nemotron"):                # baseline = mean reward of the OTHER G-1 samples (leave-one-out)
        return (Rg - (Rg.sum(1, keepdim=True) - Rg) / (G - 1)).view(-1)
    if name == "drgrpo":                            # Dr. GRPO: centre, but don't divide by std (no difficulty bias)
        return (Rg - mean).view(-1)
    if name == "reinforcepp":                       # REINFORCE++-baseline: centre per prompt, normalise per batch
        a = (Rg - mean).view(-1)
        return (a - a.mean()) / (a.std() + 1e-4)
    return ((Rg - mean) / (std + 1e-4)).view(-1)    # GRPO family: z-score within the group


# ===================================================================================== losses: how far to move
def pg_loss(name, lp, lp_old, lp_inf, lp_ref, A, m, cfg, stats):
    """One policy-gradient loss. lp: current token log-probs; lp_old: the trainer's log-probs when sampled;
    lp_inf: the sampler's log-probs; lp_ref: the frozen start; A: one advantage per answer; m: token mask."""
    ratio = torch.exp(lp - lp_old)                                   # how much this token's prob changed
    At = A[:, None].expand_as(lp)
    eps, eps_hi = cfg.get("eps", 0.2), cfg.get("eps_high", 0.28)
    clip = lambda lo, hi: torch.min(ratio * At, ratio.clamp(1 - lo, 1 + hi) * At)
    stats["clipped"] = (((ratio < 1 - eps) | (ratio > 1 + eps)).float() * m).sum().item() / m.sum().item()
    if name in ("reinforce", "rloo"):
        return -masked_mean(ratio * At, m)
    if name == "reinforcepp":
        return -token_mean(clip(eps, eps), m)
    if name == "grpo":
        kl = torch.exp(lp_ref - lp) - (lp_ref - lp) - 1              # k3: an unbiased, always-positive KL estimate
        return -masked_mean(clip(eps, eps) - cfg.get("beta", 0.04) * kl, m)
    if name == "drgrpo":
        return -(clip(eps, eps) * m).sum() / (A.shape[0] * LMAX)      # a constant normaliser: no length bias
    if name == "dapo":
        return -token_mean(clip(eps, eps_hi), m)                      # clip-higher: room for rare tokens to grow
    if name == "gspo":
        s = torch.exp(((lp - lp_old) * m).sum(1) / m.sum(1))          # ONE ratio per answer (geometric mean)
        e = cfg.get("gspo_eps", 0.04)
        return -torch.min(s * A, s.clamp(1 - e, 1 + e) * A).mean()
    if name == "cispo":
        w = ratio.clamp(max=1 + eps_hi).detach()                      # clip the weight, never drop the gradient
        return -token_mean(w * At * lp, m)
    if name == "sapo":
        tau = torch.where(At > 0, torch.tensor(1.0), torch.tensor(1.05))
        return -masked_mean(torch.sigmoid(tau * (ratio - 1)) * 4 / tau * At, m)   # a soft gate instead of a cliff
    if name == "nemotron":                         # Nemotron 3 RLVR: LOO advantages, clip 0.2 / 0.28, token-level mean,
        w = torch.exp(lp_old - lp_inf)                 # masked importance sampling, KL only if ProRL asks for it
        keep = ((w > 0.5) & (w < 5.0)).float()
        stats["masked"] = 1 - (keep * m).sum().item() / m.sum().item()
        obj = clip(eps, eps_hi) * keep
        if cfg.get("beta", 0.0):
            obj = obj - cfg["beta"] * (torch.exp(lp_ref - lp) - (lp_ref - lp) - 1)
        return -token_mean(obj, m)
    if name in ("nocorr", "tis", "icepop"):
        w = torch.exp(lp_old - lp_inf)                                # pi_trainer / pi_sampler, per token
        surr = clip(eps, eps_hi)
        if name == "tis":
            surr = surr * w.clamp(max=cfg.get("tis_c", 2.0))          # truncated importance sampling
        if name == "icepop":
            keep = ((w > 0.5) & (w < 5.0)).float()                    # IcePop: drop tokens the engines disagree on
            stats["masked"] = 1 - (keep * m).sum().item() / m.sum().item()
            surr = surr * keep
        return -token_mean(surr, m)
    raise KeyError(name)


ONLINE = ["reinforce", "rloo", "reinforcepp", "grpo", "drgrpo", "dapo", "gspo", "cispo", "sapo", "ppo"]
# also: "nemotron" (the Nemotron 3 recipe), "nocorr" / "tis" / "icepop" (mismatch fixes); cfg ref_reset_every=K (ProRL)


def train_online(name, base, steps=120, B=16, G=8, mu=2, lr=2e-3, seed=0, noise=0.0, infer_temp=1.0,
                 eval_every=20, **cfg):
    """Online RL: B prompts x G samples per step, mu gradient steps per batch. Returns (policy, history)."""
    torch.manual_seed(seed)
    random.seed(seed)
    pol = copy.deepcopy(base)
    ref = copy.deepcopy(base).eval()
    if name == "ppo":
        pol.v = nn.Linear(H, 1)
    opt = torch.optim.Adam(pol.parameters(), lr)
    hist = []
    for step in range(steps):
        tg = torch.randint(TMIN, TMAX + 1, (B,)).repeat_interleave(G)
        gen, m, R, lp_inf, trunc = sample(pol, tg, temp=infer_temp, noise=noise)
        zero_std = (R.view(-1, G).std(1) == 0).float().mean().item()   # groups that teach nothing
        row = {"step": step, "reward": R.mean().item(), "length": m.sum(1).mean().item(), "zero_std": zero_std}
        if name == "dapo":                    # dynamic sampling: refill the batch with groups that disagree
            keep = R.view(-1, G).std(1) > 0
            for _ in range(4):
                if keep.sum() >= B:
                    break
                tg2 = torch.randint(TMIN, TMAX + 1, (B,)).repeat_interleave(G)
                more = sample(pol, tg2, temp=infer_temp, noise=noise)
                tg = torch.cat([tg, tg2])
                gen, m, R, lp_inf, trunc = (torch.cat([a, b]) for a, b in zip((gen, m, R, lp_inf, trunc), more))
                keep = R.view(-1, G).std(1) > 0
            idx = keep.nonzero().squeeze(1)[:B]
            sel = (idx[:, None] * G + torch.arange(G)).view(-1)
            tg, gen, m, R, lp_inf, trunc = tg[sel], gen[sel], m[sel], R[sel], lp_inf[sel], trunc[sel]
            m = m * (~trunc).float()[:, None]  # overlong filtering: truncated answers teach nothing
        if name == "nemotron":                # filter (don't resample) groups with no signal; drop truncated answers
            keep = (R.view(-1, G).std(1) > 0).repeat_interleave(G)
            tg, gen, m, R, lp_inf, trunc = tg[keep], gen[keep], m[keep], R[keep], lp_inf[keep], trunc[keep]
            m = m * (~trunc).float()[:, None]
        if cfg.get("ref_reset_every") and step and step % cfg["ref_reset_every"] == 0:
            ref = copy.deepcopy(pol).eval()   # ProRL: the KL anchor moves to the current policy...
            opt = torch.optim.Adam(pol.parameters(), lr)   # ...and the optimizer state restarts
            row["ref_reset"] = True
        due = step % eval_every == eval_every - 1 or step == steps - 1
        if R.numel() == 0:                      # every group was filtered out: nothing to learn from this batch
            if due:
                row["eval"] = evaluate(pol)[0]
            hist.append(row); continue
        with torch.no_grad():
            lp_old, lp_all, _ = token_logps(pol, tg, gen)
            lp_ref, _, _ = token_logps(ref, tg, gen)
            row["entropy"] = (-(lp_all.exp() * lp_all).sum(-1) * m).sum().item() / m.sum().item()
        stats = {}
        if name == "ppo":                                      # a critic predicts the reward; GAE spreads credit
            with torch.no_grad():
                _, _, vals = token_logps(pol, tg, gen)
                vals = vals * m
                rew = torch.zeros_like(m)
                rew[torch.arange(len(R)), (m.sum(1) - 1).long()] = R   # reward on the last token
                adv = torch.zeros_like(m)
                gae = torch.zeros(len(R))
                for t in reversed(range(LMAX)):
                    nxt = vals[:, t + 1] if t + 1 < LMAX else torch.zeros(len(R))
                    delta = rew[:, t] + nxt - vals[:, t]
                    gae = (delta + cfg.get("lam", 0.95) * gae) * m[:, t]
                    adv[:, t] = gae
                ret = adv + vals
                adv = (adv - adv[m.bool()].mean()) / (adv[m.bool()].std() + 1e-4)
        else:
            A = advantages(name, R, G)
        for _ in range(mu):
            lp, _, values = token_logps(pol, tg, gen)
            if name == "ppo":
                ratio = torch.exp(lp - lp_old)
                loss = (-token_mean(torch.min(ratio * adv, ratio.clamp(0.8, 1.2) * adv), m)
                        + 0.5 * token_mean((values - ret) ** 2, m))
            else:
                loss = pg_loss(name, lp, lp_old, lp_inf, lp_ref, A, m, cfg, stats)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(pol.parameters(), 1.0); opt.step()
        row.update(stats)
        if due:
            row["eval"] = evaluate(pol)[0]
        hist.append(row)
    return pol, hist


# ===================================================================================== offline: learn from pairs
def preference_data(pol, n_prompts=512, G=8, seed=0):
    """Sample G answers per prompt from the SFT policy; pair a correct one (chosen) with a wrong one (rejected)."""
    torch.manual_seed(seed)
    tg = torch.randint(TMIN, TMAX + 1, (n_prompts,)).repeat_interleave(G)
    gen, m, R, _, _ = sample(pol, tg)
    pairs = []
    for p in range(n_prompts):
        idx = range(p * G, (p + 1) * G)
        good = [i for i in idx if R[i] == 1]
        bad = [i for i in idx if R[i] == 0]
        for c, r in zip(good, bad):
            pairs.append((c, r))
    c, r = torch.tensor([x for x, _ in pairs]), torch.tensor([y for _, y in pairs])
    return {"t": tg[c], "chosen": gen[c], "mc": m[c], "rejected": gen[r], "mr": m[r]}


OFFLINE = ["dpo", "kto", "simpo", "orpo"]


def train_offline(name, base, data, steps=120, bs=64, lr=2e-3, seed=0, beta=None, eval_every=20):
    """Offline preference optimisation: no sampling during training, just the fixed pairs."""
    torch.manual_seed(seed)
    pol, ref = copy.deepcopy(base), copy.deepcopy(base).eval()
    opt = torch.optim.Adam(pol.parameters(), lr)
    n = data["t"].shape[0]
    seq = lambda model, gen, m: (token_logps(model, data_t, gen)[0] * m).sum(1)
    hist = []
    for step in range(steps):
        i = torch.randint(0, n, (bs,))
        data_t = data["t"][i]
        c, mc, r, mr = data["chosen"][i], data["mc"][i], data["rejected"][i], data["mr"][i]
        lc, lr_ = seq(pol, c, mc), seq(pol, r, mr)
        with torch.no_grad():
            rc, rr = seq(ref, c, mc), seq(ref, r, mr)
        if name == "dpo":       # implicit reward = beta * log(pi/pi_ref); make chosen's beat rejected's
            b = beta or 1.0
            loss = -nn.functional.logsigmoid(b * ((lc - rc) - (lr_ - rr))).mean()
        elif name == "simpo":   # no reference model: length-normalised log-prob and a target margin gamma
            b, gamma = beta or 2.0, 1.0
            loss = -nn.functional.logsigmoid(b * (lc / mc.sum(1) - lr_ / mr.sum(1)) - gamma).mean()
        elif name == "orpo":    # SFT loss on chosen + a log-odds-ratio penalty; no reference model
            pc, pr = (lc / mc.sum(1)).exp().clamp(max=1 - 1e-6), (lr_ / mr.sum(1)).exp().clamp(max=1 - 1e-6)
            log_odds = (torch.log(pc) - torch.log1p(-pc)) - (torch.log(pr) - torch.log1p(-pr))
            loss = (-(lc / mc.sum(1))).mean() - 0.1 * nn.functional.logsigmoid(log_odds).mean()
        elif name == "kto":     # unpaired: each answer alone is "good" or "bad", judged against a KL baseline z0
            b = beta or 0.5
            rew_c, rew_r = b * (lc - rc), b * (lr_ - rr)
            z0 = ((lc - rc).mean() + (lr_ - rr).mean()).clamp(min=0).detach() / 2 * b
            loss = ((1 - torch.sigmoid(rew_c - z0)) + (1 - torch.sigmoid(z0 - rew_r))).mean()
        else:
            raise KeyError(name)
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(pol.parameters(), 1.0); opt.step()
        row = {"step": step, "loss": loss.item()}
        if step % eval_every == eval_every - 1 or step == steps - 1:
            row["eval"] = evaluate(pol)[0]
        hist.append(row)
    return pol, hist


def train_iterative_dpo(base, rounds=6, steps_per_round=20, n_prompts=256, seed=0, **kw):
    """Online / iterative DPO: every round, sample fresh pairs from the CURRENT policy, then a few DPO steps.
    Same loss as DPO; the only change is where the data comes from."""
    pol, hist = copy.deepcopy(base), []
    for r in range(rounds):
        data = preference_data(pol, n_prompts=n_prompts, seed=seed * 100 + r)
        pol, h = train_offline("dpo", pol, data, steps=steps_per_round, seed=seed * 100 + r,
                               eval_every=steps_per_round, **kw)
        for row in h:
            row["step"] += r * steps_per_round
        hist += h
    return pol, hist


# ===================================================================================== on-policy distillation
def train_distill(base, teacher, steps=120, B=16, G=8, lr=2e-3, seed=0, eval_every=20):
    """The student samples; a stronger teacher grades EVERY token: advantage_t = log p_teacher - log p_student.
    That is per-token reverse KL, a dense signal where RL gets one bit per answer."""
    torch.manual_seed(seed)
    pol = copy.deepcopy(base)
    opt = torch.optim.Adam(pol.parameters(), lr)
    hist = []
    for step in range(steps):
        tg = torch.randint(TMIN, TMAX + 1, (B * G,))
        gen, m, R, _, _ = sample(pol, tg)
        lp, _, _ = token_logps(pol, tg, gen)
        with torch.no_grad():
            lt, _, _ = token_logps(teacher, tg, gen)
        adv = (lt - lp).detach()
        loss = -token_mean(adv * lp, m)
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(pol.parameters(), 1.0); opt.step()
        row = {"step": step, "reward": R.mean().item(), "rkl": (-(adv) * m).sum().item() / m.sum().item()}
        if step % eval_every == eval_every - 1 or step == steps - 1:
            row["eval"] = evaluate(pol)[0]
        hist.append(row)
    return pol, hist


if __name__ == "__main__":
    torch.set_num_threads(2)
    t0 = time.time()
    base = sft_policy()
    print(f"SFT start: success {evaluate(base)[0]:.2f}  ({time.time() - t0:.1f}s)")
    for name in ONLINE:
        t = time.time()
        finals = [train_online(name, base, seed=s)[1][-1]["eval"] for s in range(3)]
        print(f"{name:12s} final success {sum(finals) / 3:.2f}  ({time.time() - t:.1f}s for 3 seeds)")
    data = preference_data(base)
    print(f"preference pairs: {data['t'].shape[0]}")
    for name in OFFLINE:
        finals = [train_offline(name, base, data, seed=s)[1][-1]["eval"] for s in range(3)]
        print(f"{name:12s} final success {sum(finals) / 3:.2f}")
    finals = [train_iterative_dpo(base, seed=s)[1][-1]["eval"] for s in range(3)]
    print(f"{'online dpo':12s} final success {sum(finals) / 3:.2f}")
    teacher, _ = train_online("dapo", base, steps=200)
    print(f"teacher (DAPO, 200 steps): {evaluate(teacher)[0]:.2f}")
    finals = [train_distill(base, teacher, seed=s)[1][-1]["eval"] for s in range(3)]
    print(f"{'distill':12s} final success {sum(finals) / 3:.2f}")
    print(f"total {time.time() - t0:.0f}s")

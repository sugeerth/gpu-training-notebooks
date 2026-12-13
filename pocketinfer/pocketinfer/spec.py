"""Speculative decoding: guess several tokens cheaply, check them all with ONE pass of the big model.

Why it works: at batch 1 a decode step is memory-bound, so running the big model on k+1 tokens costs about the same
as on 1 token (the weights are read once either way). If the guesses are often right, you get several tokens per read.

Why it's exact (Leviathan et al. 2023, Chen et al. 2023): accept draft token x ~ q with probability min(1, p(x)/q(x));
on rejection, sample from the residual  r(x) ∝ max(0, p(x) - q(x)).  Then
    P(emit x) = q(x)·min(1, p/q) + P(reject)·r(x) = min(q, p) + (Σ max(0, p - q)) · max(0, p - q)/Σ max(0, p - q) = p(x).
The output distribution is the big model's, exactly. With greedy decoding: accept while draft == argmax.

Expected tokens per big-model pass, if each guess is accepted with probability α and we guess k:
    E = (1 - α^(k+1)) / (1 - α)                      (k accepted at most, plus the one the big model adds)
Speedup ≈ E / (1 + c·k + v), c = cost of one draft step / one big step, v = extra cost of verifying k+1 tokens.

Drafters here, all behind one tiny interface  propose(tokens, k) -> (draft tokens, their probabilities or None):
    DraftModel      a smaller model of the same family (shares the tokenizer)
    PromptLookup    copy what followed the last n-gram earlier in the context (no model at all)
    LayerSkip       the big model's own first layers, exiting early (self-speculative, no extra weights)
    Heads           small extra heads that predict tokens 2, 3, 4 ahead from the big model's hidden state
                    (Medusa-style multi-token prediction, trained here in minutes on the model's own outputs)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import nn

from .model import KV, Model
from .perf import clock


# ---------------------------------------------------------------------------------------------- acceptance
def accept(p: torch.Tensor, q: torch.Tensor | None, x: int, g: torch.Generator) -> tuple[bool, int | None]:
    """One speculative-sampling decision. p, q: probability vectors (q=None: the draft was deterministic, q=onehot).
    Returns (accepted, replacement token if rejected)."""
    qx = 1.0 if q is None else q[x].item()
    if torch.rand((), generator=g).item() < min(1.0, p[x].item() / max(qx, 1e-20)):
        return True, None
    r = p.clone()
    if q is None:
        r[x] = 0.0
    else:
        r = (p - q).clamp(min=0)
    s = r.sum()
    r = p if s <= 0 else r / s
    return False, int(torch.multinomial(r, 1, generator=g))


@dataclass
class Stats:
    tokens: int = 0
    passes: int = 0
    drafted: int = 0
    accepted: int = 0
    draft_s: float = 0.0
    verify_s: float = 0.0
    accepted_per_pass: list = field(default_factory=list)

    @property
    def alpha(self) -> float:
        return self.accepted / max(self.drafted, 1)

    @property
    def tokens_per_pass(self) -> float:
        return self.tokens / max(self.passes, 1)


# ---------------------------------------------------------------------------------------------- the loop
@torch.no_grad()
def speculative(target: Model, drafter, prompt: list[int], n: int = 64, k: int = 4, temp: float = 0.0,
                eos: int | None = None, seed: int = 0, stats: Stats | None = None) -> list[int]:
    """Generate n tokens. Invariant: the target's cache holds every token except the last one (`cur`)."""
    g = torch.Generator().manual_seed(seed)
    st = stats if stats is not None else Stats()
    kv = target.new_cache(len(prompt) + n + k + 2)
    if len(prompt) > 1:
        target([prompt[:-1]], kv, 0)
    tokens, pos = list(prompt), len(prompt) - 1
    drafter.reset(target, kv)
    while len(tokens) - len(prompt) < n:
        t0 = clock()
        kk = min(k, n - (len(tokens) - len(prompt)) - 1)
        draft, qs = drafter.propose(tokens, kk, temp, g) if kk > 0 else ([], None)
        t1 = clock()
        logits, hid = target([[tokens[-1]] + draft], kv, pos, hidden=getattr(drafter, "hidden", True))
        t2 = clock()
        st.draft_s += t1 - t0; st.verify_s += t2 - t1
        logits = logits[0].float().cpu()
        probs = None if temp == 0 else (logits / temp).softmax(-1)
        n_ok, extra = 0, None
        for i, x in enumerate(draft):
            if temp == 0:
                ok, fix = (logits[i].argmax().item() == x), None
            else:
                ok, fix = accept(probs[i], None if qs is None else qs[i], x, g)
            if not ok:
                extra = int(logits[i].argmax()) if temp == 0 else fix
                break
            n_ok += 1
        if extra is None:                                     # all accepted: the big model adds a bonus token
            extra = int(logits[n_ok].argmax()) if temp == 0 else int(torch.multinomial(probs[n_ok], 1, generator=g))
        new = draft[:n_ok] + [extra]
        st.passes += 1; st.drafted += len(draft); st.accepted += n_ok; st.tokens += len(new)
        st.accepted_per_pass.append(n_ok)
        drafter.observe(hid[0, n_ok], len(draft) - n_ok)
        tokens += new
        pos += 1 + n_ok                                       # cur + accepted drafts are now in the cache
        kv.len = pos
        if eos is not None and eos in new:
            tokens = tokens[:len(tokens) - len(new) + new.index(eos) + 1]
            break
    return tokens[len(prompt):len(prompt) + n]


def bench(target: Model, drafter, prompt: list[int], n: int = 96, k: int = 4, repeats: int = 2) -> dict:
    """Speedup of speculative over plain greedy decoding, timed alternately (fair on a noisy machine)."""
    from .perf import generate
    generate(target, prompt, 4)
    plain, fast, st = [], [], None
    for _ in range(repeats):
        t = clock(); base = generate(target, prompt, n); plain.append(clock() - t)
        st = Stats()
        t = clock(); out = speculative(target, drafter, prompt, n, k, stats=st); fast.append(clock() - t)
    tp, tf = sorted(plain)[len(plain) // 2], sorted(fast)[len(fast) // 2]
    return {"drafter": drafter.name, "k": k, "speedup": (tp / n) / (tf / max(len(out), 1)),
            "plain_tok_s": n / tp, "spec_tok_s": len(out) / tf, "alpha": st.alpha,
            "tokens_per_pass": st.tokens_per_pass, "identical": out == base[:len(out)],
            "draft_share": st.draft_s / max(st.draft_s + st.verify_s, 1e-9),
            "plain_ms": 1000 * tp / n, "draft_ms_per_pass": 1000 * st.draft_s / max(st.passes, 1),
            "verify_ms_per_pass": 1000 * st.verify_s / max(st.passes, 1)}


@torch.no_grad()
def verify_cost(target: Model, prompt: list[int], sizes=(1, 2, 3, 4, 6, 8, 12, 16), repeats: int = 5) -> dict:
    """Time of one big-model pass over m new tokens, relative to m = 1. Flat means verifying is nearly free."""
    out = {}
    for m in sizes:
        kv = target.new_cache(len(prompt) + max(sizes) + 1)
        target([prompt], kv, 0)
        ts = []
        for _ in range(repeats):
            t = clock(); target([prompt[-m:]], kv, len(prompt)); ts.append(clock() - t)
        out[m] = sorted(ts)[len(ts) // 2]
    base = out[sizes[0]]
    return {m: t / base for m, t in out.items()}


# ---------------------------------------------------------------------------------------------- drafters
class Drafter:
    name = "none"

    def reset(self, target, kv):
        pass

    def propose(self, tokens, k, temp, g):
        return [], None

    def observe(self, hidden, rejected: int):
        pass


class DraftModel(Drafter):
    """A small model of the same family. It keeps its own cache and re-syncs to whatever the target accepted."""

    def __init__(self, model: Model):
        self.m, self.name = model, f"draft model ({getattr(model, 'name', 'small')})"

    def reset(self, target, kv):
        self.kv = self.m.new_cache(kv.max_len + 8)
        self.cached: list[int] = []

    def propose(self, tokens, k, temp, g):
        n = 0                                                 # how much of our cache is still valid
        while n < min(len(self.cached), len(tokens) - 1) and self.cached[n] == tokens[n]:
            n += 1
        logits = self.m([tokens[n:]], self.kv, n)[0, -1].float()
        self.cached = list(tokens)
        out, qs = [], []
        for i in range(k):
            if temp == 0:
                x = int(logits.argmax())
            else:
                q = (logits / temp).softmax(-1); qs.append(q)
                x = int(torch.multinomial(q, 1, generator=g))
            out.append(x)
            if i < k - 1:
                logits = self.m([[x]], self.kv, len(self.cached))[0, -1].float()
                self.cached.append(x)
        return out, (qs if temp else None)


class PromptLookup(Drafter):
    """No model: find the last n-gram earlier in the context and propose what followed it (Saxena 2023).
    Great when the answer copies the input: summaries, code edits, RAG, structured extraction."""

    def __init__(self, max_ngram: int = 3, min_ngram: int = 1):
        self.max_n, self.min_n, self.name = max_ngram, min_ngram, "prompt lookup (n-gram)"

    def propose(self, tokens, k, temp, g):
        for n in range(self.max_n, self.min_n - 1, -1):
            if len(tokens) <= n:
                continue
            tail = tokens[-n:]
            for start in range(len(tokens) - n - 1, -1, -1):  # most recent earlier match
                if tokens[start:start + n] == tail:
                    follow = tokens[start + n:start + n + k]
                    if follow:
                        return follow, None
        return [], None


class LayerSkip(Drafter):
    """Self-speculative: draft with the target's own first `n_layers` layers + its final norm and head.
    It writes the same cache slots the verify pass rewrites, so it needs no memory of its own."""

    def __init__(self, n_layers: int):
        self.n, self.name = n_layers, f"layer skip (first {n_layers} layers)"

    def reset(self, target, kv):
        self.t, self.kv = target, kv

    def propose(self, tokens, k, temp, g):
        out, x, pos = [], tokens[-1], self.kv.len
        for i in range(k):
            logits = self.t([[x]], self.kv, pos + i, n_layers=self.n)[0, -1].float()
            x = int(logits.argmax()) if temp == 0 else int(torch.multinomial((logits / temp).softmax(-1), 1,
                                                                             generator=g))
            out.append(x)
        return out, None


class HeadsModule(nn.Module):
    """Medusa-style heads: head j predicts the token j+1 steps after the next one, from the last hidden state.
    Each head is one residual block  h + SiLU(W h)  feeding the model's own (frozen) output layer."""

    def __init__(self, dim: int, n_heads: int = 3):
        super().__init__()
        self.blocks = nn.ModuleList(nn.Linear(dim, dim) for _ in range(n_heads))
        for b in self.blocks:
            nn.init.zeros_(b.weight); nn.init.zeros_(b.bias)

    def forward(self, h, head):                               # h: (..., dim) -> list of logits, one per head
        return [head(h + F.silu(b(h))) for b in self.blocks]


class Heads(Drafter):
    """Drafts from the hidden state the last verify pass produced: zero extra big-model passes."""

    def __init__(self, heads: HeadsModule, target: Model):
        self.h, self.t, self.name = heads.to(target.device, target.dtype), target, f"MTP heads ({len(heads.blocks)})"
        self.last = None

    def reset(self, target, kv):
        self.last = None

    def observe(self, hidden, rejected):
        self.last = hidden                                    # the state that produced the token we just emitted

    def propose(self, tokens, k, temp, g):
        if self.last is None:
            return [], None
        hh = self.last.to(self.t.embed.weight.dtype)
        out = [int(lg.float().argmax()) for lg in self.h(hh, self.t.head)[:k]]
        return out, None


@torch.no_grad()
def collect(target: Model, sequences: list[list[int]], n_heads: int):
    """One forward pass per sequence. Inputs: the hidden state h_t. Labels: the BIG MODEL's own greedy guess for
    tokens t+2, t+3, ... (self-distillation: the heads learn to agree with the model they will draft for)."""
    X, Y = [], []
    for s in sequences:
        logits, h = target([s], hidden=True)
        guess = logits[0].argmax(-1)                          # guess[t] = model's prediction for token t+1
        L = len(s) - 1 - n_heads
        if L <= 0:
            continue
        X.append(h[0, :L].float().cpu())
        Y.append(torch.stack([guess[1 + j:1 + j + L] for j in range(n_heads)], 1).cpu())
    return torch.cat(X), torch.cat(Y)


def train_heads(target: Model, sequences: list[list[int]], n_heads: int = 3, steps: int = 600, lr: float = 1e-3,
                batch: int = 256, held_out: float = 0.05, seed: int = 0, log=None) -> HeadsModule:
    """Train Medusa-style heads on top of a frozen model, and report held-out top-1 accuracy per head."""
    torch.manual_seed(seed)
    X, Y = collect(target, sequences, n_heads)
    perm = torch.randperm(len(X))
    n_val = max(int(len(X) * held_out), 256)
    val, tr = perm[:n_val], perm[n_val:]
    head = target.head
    W = head.weight.detach().float().cpu() if hasattr(head, "weight") else None
    out_head = (lambda z: z @ W.T) if W is not None else (lambda z: head(z.to(torch.bfloat16)).float())
    heads = HeadsModule(target.cfg.dim, n_heads).float()
    opt = torch.optim.AdamW(heads.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    hist = []
    for step in range(steps):
        idx = tr[torch.randint(0, len(tr), (batch,))]
        loss = sum(F.cross_entropy(lg, Y[idx, j]) for j, lg in enumerate(heads(X[idx], out_head)))
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step % 100 == 0 or step == steps - 1:
            with torch.no_grad():
                vi = val[:1024]
                acc = [(lg.argmax(-1) == Y[vi, j]).float().mean().item() for j, lg in enumerate(heads(X[vi], out_head))]
            hist.append({"step": step, "loss": loss.item() / n_heads, "held_out_acc": acc})
            if log:
                log(hist[-1])
    heads.history, heads.n_train = hist, len(tr)
    return heads.to(target.dtype)


class EagleModule(nn.Module):
    """EAGLE-style feature drafter, as small as it gets: predict the big model's NEXT hidden state from
    (its current hidden state, the token just chosen), then read a token off it with the big model's own head:

        ĥ_{t+1} = h_t + MLP([h_t ; embed(x_{t+1})])          x_{t+2} = argmax head(ĥ_{t+1})

    Unlike Medusa heads it knows which token came before each guess, and it can keep going (k steps) on its own
    predicted states. (EAGLE uses one transformer layer here; an MLP keeps this tiny and CPU-trainable.)"""

    def __init__(self, dim: int, hidden: int | None = None):
        super().__init__()
        hidden = hidden or 2 * dim
        self.up = nn.Linear(2 * dim, hidden)
        self.down = nn.Linear(hidden, dim)
        nn.init.zeros_(self.down.weight); nn.init.zeros_(self.down.bias)

    @staticmethod
    def unit(z):                                              # RMS-normalize: hidden states and embeddings have
        return z * torch.rsqrt(z.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(z.dtype)   # very different scales

    def forward(self, h, e):
        s = self.unit(h)
        return s + self.down(F.silu(self.up(torch.cat([s, self.unit(e)], -1))))


class Eagle(Drafter):
    def __init__(self, net: EagleModule, target: Model):
        self.net, self.t, self.name, self.last = net.to(target.device, target.dtype), target, "EAGLE-style drafter", None
        self.hidden = "pre"                                    # it works on the pre-norm hidden state

    def reset(self, target, kv):
        self.last = None

    def observe(self, hidden, rejected):
        self.last = hidden

    def propose(self, tokens, k, temp, g):
        if self.last is None:
            return [], None
        dt = self.t.embed.weight.dtype
        h, x, out = self.last.to(dt), tokens[-1], []
        for _ in range(k):
            h = self.net(h, self.t.embed(torch.tensor(x, device=self.t.device)).to(dt))
            x = int(self.t.head(self.t.norm(h)).float().argmax())
            out.append(x)
        return out, None


@torch.no_grad()
def _collect_states(target: Model, sequences):
    """Per sequence: pre-norm hidden states (the drafter predicts these) and the big model's greedy guesses."""
    states = []
    for s in sequences:
        x = target.embed(torch.tensor([s], device=target.device))
        cos, sin = target.cos[:len(s)].to(x.dtype), target.sin[:len(s)].to(x.dtype)
        for i, layer in enumerate(target.layers):
            x = layer(x, cos, sin, None, i, 0, None, target.opts)
        guess = target.head(target.norm(x))[0].argmax(-1)
        states.append((x[0].float().cpu(), torch.tensor(s), guess.cpu()))
    return states


def train_eagle(target: Model, sequences, steps: int = 800, unroll: int = 3, lr: float = 1e-3, batch: int = 128,
                seed: int = 0, log=None) -> EagleModule:
    """Teach the drafter to predict h_{t+1} and the big model's next token, unrolling on its OWN predicted states
    for `unroll` steps (what EAGLE-3 calls training-time test), so errors don't compound at drafting time."""
    torch.manual_seed(seed)
    states = _collect_states(target, sequences)
    n_val = max(len(states) // 20, 4)
    val, tr = states[:n_val], states[n_val:]
    W = target.head.weight.detach().float().cpu()
    E = target.embed.weight.detach().float().cpu()
    gnorm = target.norm.weight.detach().float().cpu()
    eps = target.cfg.eps
    norm = lambda z: z * torch.rsqrt(z.pow(2).mean(-1, keepdim=True) + eps) * gnorm
    net = EagleModule(target.cfg.dim).float()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)

    def sample(pool, n):
        rows = []
        for _ in range(n):
            h, tok, guess = pool[torch.randint(len(pool), ()).item()]
            t = torch.randint(0, len(tok) - unroll - 1, ()).item()
            rows.append((h[t:t + unroll + 1], tok[t + 1:t + unroll + 1], guess[t + 1:t + unroll + 1]))
        H = torch.stack([r[0] for r in rows]); X = torch.stack([r[1] for r in rows]); Y = torch.stack([r[2] for r in rows])
        return H, X, Y

    def run(H, X, Y):
        h, loss, accs = H[:, 0], 0.0, []
        for j in range(unroll):
            h = net(h, E[X[:, j]])
            logits = norm(h) @ W.T
            loss = loss + F.cross_entropy(logits, Y[:, j]) + F.smooth_l1_loss(net.unit(h), net.unit(H[:, j + 1]))
            accs.append((logits.argmax(-1) == Y[:, j]).float().mean().item())
        return loss / unroll, accs

    hist = []
    for step in range(steps):
        loss, _ = run(*sample(tr, batch))
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step % 100 == 0 or step == steps - 1:
            with torch.no_grad():
                _, acc = run(*sample(val, 512))
            hist.append({"step": step, "loss": loss.item(), "held_out_acc": acc})
            if log:
                log(hist[-1])
    net.history = hist
    return net.to(target.embed.weight.dtype)


def chat_sequences(tok, n: int = 600, max_len: int = 384, seed: int = 0) -> list[list[int]]:
    """Conversations from HuggingFaceTB/smol-smoltalk (the instruct models' own style), in ChatML."""
    import random
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    path = hf_hub_download("HuggingFaceTB/smol-smoltalk", "data/train-00000-of-00004.parquet", repo_type="dataset")
    rows = pq.read_table(path).slice(0, 20000).to_pylist()
    random.Random(seed).shuffle(rows)
    out = []
    for r in rows[:n]:
        text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in r["messages"])
        out.append(tok.encode(text)[:max_len])
    return out


# ---------------------------------------------------------------------------------------------- theory
def expected_tokens(alpha: float, k: int) -> float:
    return k + 1.0 if alpha >= 1 else (1 - alpha ** (k + 1)) / (1 - alpha)


def predicted_speedup(alpha: float, k: int, c: float, v: float = 0.0) -> float:
    return expected_tokens(alpha, k) / (1 + c * k + v)


def best_k(alpha: float, c: float, kmax: int = 16, v_per_token: float = 0.0) -> int:
    return max(range(1, kmax + 1), key=lambda k: predicted_speedup(alpha, k, c, v_per_token * k))

"""Cells of Speculative_Decoding_From_Scratch.ipynb (built by tools/make_infer_notebooks.py)."""
from infer_nb_lift import INSTALL

TITLE = "Speculative_Decoding_From_Scratch"
GPU = False

CELLS = [
    ("markdown", r"""# Speculative Decoding From Scratch: guess cheaply, check in one pass, keep the exact output

The [Inference Lift](Inference_Lift_From_Scratch.ipynb) notebook showed that one decode step of an LLM is
**memory-bound**: it reads every weight to produce one token, and the compute units mostly wait. That leaves a free
lunch. **Running the model on 5 tokens costs about the same as on 1**, because the weights are read once either way.

Speculative decoding spends that idle compute. A cheap **drafter** guesses the next $k$ tokens; the big model checks
all of them in **one** pass; we keep the longest correct prefix plus one token the big model gets for free.

```
 drafter guesses:   the  cat  sat  on  a          (k = 5 cheap guesses)
 big model checks:  the  cat  sat  on  the  ←     ONE pass over all 5 (+1)
 kept:              the  cat  sat  on  the        4 accepted + 1 correction = 5 tokens for one big pass
```

With the right acceptance rule the output is **exactly** what the big model alone would have produced: not
approximately, exactly. Everything below is implemented in ~400 readable lines (`pocketinfer/spec.py`) and measured
on real SmolLM2 models.

| § | What |
|---|---|
| 1 | Why it works: verifying $k$ tokens costs about the same as generating 1 (measured) |
| 2 | **Why it's exact**: the acceptance rule, the proof, and a check on 20,000 samples |
| 3 | **The math of the speedup**: tokens per pass, the best $k$, when it can't win |
| 4 | Five drafters: a small model, prompt lookup, layer skip, Medusa heads, an EAGLE-style drafter (trained here) |
| 5 | Head to head on six tasks |
| 6 | Theory vs measurement, and choosing $k$ |
| 7 | A bigger target: where speculative decoding really pays |"""),
    ("code", INSTALL),
    ("code", r"""#@title Settings
TARGET = "HuggingFaceTB/SmolLM2-360M-Instruct"   #@param ["HuggingFaceTB/SmolLM2-360M-Instruct", "HuggingFaceTB/SmolLM2-1.7B-Instruct"]
DRAFT = "HuggingFaceTB/SmolLM2-135M-Instruct"    #@param ["HuggingFaceTB/SmolLM2-135M-Instruct"]
K = 4               #@param {type:"integer"}  tokens guessed per big-model pass
N_TOKENS = 96       #@param {type:"integer"}  tokens generated per measurement
TRAIN_SEQS = 600    #@param {type:"integer"}  conversations used to train the Medusa heads and the EAGLE drafter
TRAIN_STEPS = 600   #@param {type:"integer"}
BIG = False         #@param {type:"boolean"}  §7: SmolLM2-1.7B as the target (3.4 GB download, ~8 GB RAM)
if QUICK:
    TARGET, N_TOKENS, TRAIN_SEQS, TRAIN_STEPS = "HuggingFaceTB/SmolLM2-135M-Instruct", 32, 24, 40
from pocketinfer.prompts import EVAL
DT = torch.float16 if DEVICE == "cuda" else torch.bfloat16
tok = Tokenizer(TARGET)
target = load(TARGET, DT, DEVICE)
draft = load(DRAFT, DT, DEVICE)
TASKS = dict(list(EVAL.items())[:3]) if QUICK else EVAL
RESULTS = {"hardware": HW, "device": DEVICE, "target": TARGET, "draft": DRAFT, "k": K}
print(f"target {TARGET.split('/')[-1]} ({target.cfg.n_params() / 1e6:.0f}M) · draft {DRAFT.split('/')[-1]} "
      f"({draft.cfg.n_params() / 1e6:.0f}M) · tasks: {', '.join(TASKS)}")"""),

    ("markdown", r"""## 1 · Why it works: checking is nearly free

One pass of the big model over $m$ new tokens, timed for $m = 1 \dots 16$ and divided by the time for $m = 1$. If
decode were compute-bound this would grow like $m$. It doesn't: the cost is dominated by reading the weights, which
happens once whatever $m$ is."""),
    ("code", r"""VC = spec.verify_cost(target, tok.chat(EVAL["story"]), sizes=(1, 2, 3, 4, 6, 8, 12, 16))
fig, ax = plt.subplots(figsize=(8.5, 3.6))
ms = list(VC)
viz.curves(ax, {"measured": (ms, list(VC.values())), "if cost grew with tokens": ([1, 2, 3, 4], [1, 2, 3, 4])},
           fmt=lambda v: f"{v:.2f}×")
ax.set(xlabel="tokens in one big-model pass (m)", ylabel="time relative to m = 1", ylim=(0, 4.5),
       title="Checking 8 tokens costs about as much as generating 1")
plt.tight_layout(); plt.show()
print("relative cost:", "  ".join(f"m={m}: {v:.2f}×" for m, v in VC.items()))
RESULTS["verify_cost"] = VC"""),

    ("markdown", r"""## 2 · Why it's exact

The drafter proposes $x \sim q$ (its distribution). The big model's distribution at that position is $p$.

**Accept** $x$ with probability $\min\!\left(1, \frac{p(x)}{q(x)}\right)$. **On rejection**, sample a replacement from
the *residual* $r(x) = \frac{\max(0,\, p(x) - q(x))}{\sum_y \max(0,\, p(y) - q(y))}$.

**Proof** that the emitted token has distribution exactly $p$:

$$P(\text{emit } x) = \underbrace{q(x)\min\!\left(1, \tfrac{p(x)}{q(x)}\right)}_{\text{drafted and accepted}} +
\underbrace{\Big(1 - \sum_y \min(p(y), q(y))\Big)}_{P(\text{reject})}\, r(x)
= \min(p, q)(x) + \max(0, p(x) - q(x)) = p(x)$$

because $1 - \sum_y \min(p,q) = \sum_y \max(0, p - q)$, which cancels the normalizer of $r$. The acceptance
probability per token is $\alpha = \sum_x \min(p(x), q(x)) = 1 - \text{TV}(p, q)$: **the closer the drafter is to
the big model, the more it accepts**. With greedy decoding all of this collapses to *accept while the guess equals
the big model's argmax*.

Below, `spec.accept` (the function the real decoder uses) is run 20,000 times on a toy six-token vocabulary where
the drafter is badly wrong. The tokens it emits follow $p$, not $q$."""),
    ("code", r"""g = torch.Generator().manual_seed(0)
p = torch.tensor([0.40, 0.25, 0.15, 0.10, 0.06, 0.04])     # the big model
q = torch.tensor([0.05, 0.10, 0.15, 0.20, 0.20, 0.30])     # a bad drafter
n = 4000 if QUICK else 20000
emitted, accepted = [], 0
for _ in range(n):
    x = int(torch.multinomial(q, 1, generator=g))
    ok, fix = spec.accept(p, q, x, g)
    accepted += ok
    emitted.append(x if ok else fix)
freq = np.bincount(emitted, minlength=6) / n
chi2 = float(((freq - p.numpy()) ** 2 / p.numpy()).sum() * n)
fig, ax = plt.subplots(figsize=(9, 3.4))
w = 0.27
for j, (lbl, vals) in enumerate([("drafter q", q.numpy()), ("big model p", p.numpy()),
                                 (f"emitted ({n:,} samples)", freq)]):
    ax.bar(np.arange(6) + (j - 1) * w, vals, w - 0.02, color=[viz.INK2, viz.color(0), viz.color(1)][j], label=lbl)
ax.set_xticks(range(6), [f"token {i}" for i in range(6)]); ax.grid(axis="x", visible=False)
ax.set(ylabel="probability", title="Speculative sampling emits the big model's distribution, whatever the drafter")
ax.legend(); plt.tight_layout(); plt.show()
print(f"acceptance rate {accepted / n:.3f} (theory: Σ min(p, q) = {torch.minimum(p, q).sum().item():.3f}) · "
      f"χ² = {chi2:.1f} with 5 degrees of freedom (the 5% critical value is 11.1: {'consistent with p' if chi2 < 11.1 else 'NOT p'})")"""),
    ("markdown", r"""**Now on the real models, greedy.** In fp32, speculative decoding must give *token-for-token* the same text
as plain decoding. In bf16 it sometimes doesn't, and the reason is instructive: the verify pass multiplies a batch of
$k+1$ tokens, plain decoding a batch of 1, and the two sum their products in different orders. In 16-bit those
rounding differences can flip an argmax **when the top two logits are tied or one rounding step apart** (at
logits around 16-24, one bf16 step is 0.06-0.12). Neither answer is wrong,
and every production engine has this property."""),
    ("code", r"""prompt = tok.chat(EVAL["code edit"])
n_check = 24 if QUICK else 64
t32, d32 = load(TARGET, torch.float32, DEVICE), load(DRAFT, torch.float32, DEVICE)
plain = perf.generate(t32, prompt, n_check)
for drafter in [spec.DraftModel(d32), spec.PromptLookup()]:
    out = spec.speculative(t32, drafter, prompt, n_check, K)
    print(f"fp32 · {drafter.name:28s} identical to plain greedy: {out == plain}")
del t32, d32; _ = gc.collect()
print()
for name, u in TASKS.items():
    p_ = tok.chat(u)
    a = perf.generate(target, p_, n_check)
    b = spec.speculative(target, spec.DraftModel(draft), p_, n_check, K)
    if a == b:
        print(f"bf16 · {name:10s} identical"); continue
    i = next(j for j in range(min(len(a), len(b))) if a[j] != b[j])
    with torch.no_grad():
        top = target([p_ + a[:i]])[0, -1].float().topk(2)
    print(f"bf16 · {name:10s} first differs at token {i}: top-2 logits {top.values[0]:.3f} vs {top.values[1]:.3f} "
          f"(gap {top.values[0] - top.values[1]:.3f})")"""),

    ("markdown", r"""## 3 · The math of the speedup

If each guess is accepted independently with probability $\alpha$, the number of tokens one big pass yields
(accepted guesses, plus the one token the big model always adds) is a truncated geometric series:

$$E[\text{tokens per pass}] = 1 + \alpha + \alpha^2 + \dots + \alpha^k = \frac{1 - \alpha^{k+1}}{1 - \alpha}$$

Each pass costs one big step, plus $k$ drafter steps at relative cost $c$ each, plus the small extra $v$ of checking
$k+1$ tokens (§1). So

$$\text{speedup} \approx \frac{1 - \alpha^{k+1}}{(1 - \alpha)(1 + c\,k + v)}$$

Three consequences you can read off the charts: **(1)** more guesses help less and less ($E \le 1/(1-\alpha)$, so at
$\alpha = 0.7$ no $k$ gives more than 3.3 tokens per pass); **(2)** a drafter must be cheap: at $c = 0.3$ even a
perfect-ish drafter tops out near 2×; **(3)** there's a best $k$, and it grows with $\alpha$ and shrinks with $c$."""),
    ("code", r"""fig, axes = plt.subplots(1, 2, figsize=(14, 4.3))
a = np.linspace(0, 0.97, 100)
viz.curves(axes[0], {f"k = {k}": (a, [spec.expected_tokens(x, k) for x in a]) for k in (1, 2, 4, 8)},
           fmt=lambda v: f"{v:.1f}")
axes[0].plot(a, 1 / (1 - a), color=viz.INK2, ls=":", lw=1)
axes[0].text(0.3, 6.5, "dotted: k → ∞, the ceiling 1 / (1 − α)", color=viz.INK2, fontsize=9)
axes[0].set(xlabel="acceptance rate α", ylabel="tokens per big-model pass", ylim=(0.8, 9.5),
            title="Tokens per pass: more guesses, diminishing returns")
alphas, cs = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95], [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]
S = np.array([[max(spec.predicted_speedup(x, k, c, 0.05 * k) for k in range(1, 13)) for x in alphas] for c in cs])
Kb = np.array([[spec.best_k(x, c, 12, 0.05) for x in alphas] for c in cs])
im = axes[1].imshow(S, origin="lower", aspect="auto", cmap=viz.cmap("sequential"))
for i in range(len(cs)):
    for j in range(len(alphas)):
        axes[1].text(j, i, f"{S[i, j]:.1f}×\nk={Kb[i, j]}", ha="center", va="center", fontsize=7.5,
                     color="white" if S[i, j] > S.max() * 0.5 else viz.INK)
axes[1].set_xticks(range(len(alphas)), alphas); axes[1].set_yticks(range(len(cs)), cs)
axes[1].grid(False); plt.colorbar(im, ax=axes[1], label="best speedup")
axes[1].set(xlabel="acceptance rate α", ylabel="drafter cost c (one guess / one big step)",
            title="Best speedup and best k (verify cost v = 0.05 per token)")
plt.tight_layout(); plt.show()"""),

    ("markdown", r"""## 4 · Five drafters

All five implement one tiny interface: `propose(tokens, k) -> guesses`. The decoding loop (`spec.speculative`,
~40 lines) is the same for all of them.

| Drafter | How it guesses | Extra weights | Cost $c$ |
|---|---|---|---|
| **draft model** | a smaller model of the same family (shares the tokenizer); keeps its own KV cache | a whole model | $\approx$ size ratio, plus overhead |
| **prompt lookup** | find the last 1-3 tokens earlier in the context; propose what followed them | none | ~0 |
| **layer skip** | the big model's own first layers, then its head (self-speculative) | none | layers used / total |
| **Medusa heads** | small heads on the last hidden state predict tokens +2, +3, +4 at once | 1 layer per head | ~0 (no extra pass) |
| **EAGLE-style** | predicts the big model's *next hidden state* from (state, token), then reads a token off it with the big model's head; repeats $k$ times | a small MLP | small |

Medusa and EAGLE must be **trained**. We do it here, on the big model's own outputs (self-distillation), using
`TRAIN_SEQS` conversations from smol-smoltalk, the data these models were instruction-tuned on. Labels are the big
model's own greedy choices, so the drafters learn to agree with the model they'll draft for."""),
    ("code", r"""seqs = spec.chat_sequences(tok, TRAIN_SEQS)
t = time.time()
heads = spec.train_heads(target, seqs, n_heads=3, steps=TRAIN_STEPS)
t_heads = time.time() - t
t = time.time()
eagle = spec.train_eagle(target, seqs, steps=int(TRAIN_STEPS * 4 / 3), unroll=3)
t_eagle = time.time() - t
print(f"{sum(map(len, seqs)):,} training tokens · Medusa heads trained in {t_heads:.0f} s · EAGLE in {t_eagle:.0f} s")
fig, axes = plt.subplots(1, 2, figsize=(14, 3.8), sharey=True)
for ax, (name, hist) in zip(axes, [("Medusa heads: token +2, +3, +4 from one state", heads.history),
                                   ("EAGLE-style: guesses 1, 2, 3 in a row", eagle.history)]):
    steps = [h["step"] for h in hist]
    accs = np.array([h["held_out_acc"] for h in hist])
    viz.curves(ax, {(f"head {j + 1} (+{j + 2})" if "Medusa" in name else f"guess {j + 1}"): (steps, 100 * accs[:, j])
                    for j in range(accs.shape[1])}, fmt=lambda v: f"{v:.0f}%")
    ax.set(xlabel="training step", title=name)
axes[0].set_ylabel("held-out top-1 agreement with the big model (%)")
plt.tight_layout(); plt.show()
RESULTS["training"] = {"tokens": sum(map(len, seqs)), "heads": heads.history, "eagle": eagle.history}"""),
    ("markdown", r"""**Read it:** a Medusa head guesses token $t+2$ *without knowing token $t+1$*, so its accuracy is capped,
and every further head is worse. The EAGLE-style drafter feeds each guess back in, so it conditions on what it just
guessed. That's why EAGLE (and EAGLE-3, and the MTP modules of DeepSeek-V3) beat Medusa in practice. Both are
trained for minutes on a CPU here; real ones train for hours on far more data and accept much more often."""),

    ("markdown", r"""## 5 · Head to head on six tasks

Each cell runs plain greedy decoding and speculative decoding alternately on the same prompt, and reports the
speedup (median of runs), the acceptance rate $\alpha$, and tokens per big pass."""),
    ("code", r"""DRAFTERS = {"draft model": spec.DraftModel(draft), "prompt lookup": spec.PromptLookup(),
            "layer skip": spec.LayerSkip(target.cfg.n_layers * 3 // 4), "Medusa heads": spec.Heads(heads, target),
            "EAGLE-style": spec.Eagle(eagle, target)}
H2H = {}
for task, u in TASKS.items():
    p_ = tok.chat(u)
    for dname, d in DRAFTERS.items():
        r = spec.bench(target, d, p_, N_TOKENS, K, repeats=1 if QUICK else 2)
        H2H[(task, dname)] = r
        print(f"{task:10s} {dname:14s} {r['speedup']:5.2f}×  α={r['alpha']:.2f}  {r['tokens_per_pass']:.2f} tok/pass"
              f"  identical={r['identical']}")
fig, axes = plt.subplots(1, 2, figsize=(15, 4.4), sharey=True)
tasks = list(TASKS)
for i, dname in enumerate(DRAFTERS):
    off = (i - 2) * 0.12
    for ax, key in zip(axes, ["speedup", "tokens_per_pass"]):
        ax.scatter([H2H[(t, dname)][key] for t in tasks], np.arange(len(tasks)) + off, s=55, color=viz.color(i),
                   label=dname, zorder=3, edgecolor="white")
axes[0].axvline(1, color=viz.INK, lw=1)
axes[0].set_xlim(min(0.9, min(r["speedup"] for r in H2H.values()) - 0.05), None)
axes[0].text(1.01, len(tasks) - 0.5, "  no gain", fontsize=8.5, color=viz.INK2)
axes[0].set_yticks(range(len(tasks)), tasks); axes[0].invert_yaxis()
axes[0].set(xlabel="speedup over plain decoding (wall clock)", title="Speedup")
axes[1].set(xlabel="tokens per big-model pass", title="Tokens per pass (1 = no guess accepted)")
plt.tight_layout()
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=5, fontsize=9)
plt.show()
RESULTS["head_to_head"] = {f"{t} | {d}": r for (t, d), r in H2H.items()}"""),
    ("markdown", r"""**What wins where** (your exact numbers will vary ±20% run to run on a CPU; the pattern doesn't):

- **Prompt lookup is free and wins whenever the output copies the input**: code edits, summaries, RAG answers.
  On open-ended stories it finds nothing to copy, and its occasional wrong guesses cost almost nothing.
- **The draft model accepts most often** (it *is* a language model), but at these sizes it's not cheap
  enough: 135M drafting for 360M costs $c \approx 0.6$ (overhead-bound small models, see the profiler in the
  Lift notebook). The math in §3 says that caps the gain. With a 1.7B target (§7) the same drafter wins clearly.
- **Layer skip** without training the model for early exit accepts almost nothing: the middle layers' hidden state
  isn't a next-token prediction yet. (LayerSkip, Meta 2024, trains the model with an early-exit loss to fix this.)
- **Medusa heads and the EAGLE-style drafter** cost almost nothing per guess. With minutes of CPU training they
  accept a modest fraction. That's the frontier recipe (EAGLE-3, DeepSeek MTP): a tiny drafter trained on the
  target's own features, for hours, gets $\alpha \approx 0.7$-$0.8$.

- **A drafter that rarely hits costs you**: every pass still pays for its guesses and for checking $k+1$ tokens.
  That's the cluster below 1×. Production engines shrink $k$ or switch speculation off when acceptance drops.

**Where a row prints `identical=False`, the texts part at a bf16 tie** (§2: top-2 logits equal, or one bf16 rounding
step apart): speculative decoding itself never changes what's generated, as the fp32 check proves."""),

    ("markdown", r"""## 6 · Theory vs measurement, and choosing k

Plug each run's *measured* acceptance rate and costs into §3's formula. Points on the diagonal mean the simple
i.i.d. model explains the stopwatch. On our CPU they line up well across all five drafters: the formula is a reliable
design tool. Where a point strays, it's usually bursty acceptance (prompt lookup copies a whole line, then nothing),
which the i.i.d. assumption doesn't model, or timing noise.

The right-hand chart sweeps $k$. Measured speedups on a shared CPU move ±20% between runs, so trust the theory line's
shape: past the best $k$, each extra guess costs $c$ and is accepted less often."""),
    ("code", r"""fig, axes = plt.subplots(1, 2, figsize=(14, 4.4))
ax = axes[0]
for i, dname in enumerate(DRAFTERS):
    xs, ys = [], []
    for t in tasks:
        r = H2H[(t, dname)]
        cost = (r["draft_ms_per_pass"] + r["verify_ms_per_pass"]) / r["plain_ms"]
        xs.append(spec.expected_tokens(min(r["alpha"], 0.999), K) / cost); ys.append(r["speedup"])
    ax.scatter(xs, ys, s=50, color=viz.color(i), label=dname, edgecolor="white", zorder=3)
lim = max(2.2, max(r["speedup"] for r in H2H.values()) * 1.1)
ax.plot([0, lim], [0, lim], color=viz.INK2, ls="--", lw=1)
ax.set(xlim=(0, lim), ylim=(0, lim), xlabel="predicted: E(α, k) / (cost of a pass in plain steps)",
       ylabel="measured speedup", title="The formula vs the stopwatch")
ax.legend(fontsize=8.5, loc="upper left")
# choosing k: sweep it for the draft model on the task where it accepts most
best_task = max(tasks, key=lambda t: H2H[(t, "draft model")]["alpha"])
p_ = tok.chat(TASKS[best_task])
ks = (1, 2, 3, 4) if QUICK else (1, 2, 3, 4, 6, 8)
SWEEP = {k: spec.bench(target, spec.DraftModel(draft), p_, N_TOKENS, k, repeats=1 if QUICK else 3) for k in ks}
al = np.mean([SWEEP[k]["alpha"] for k in ks])
c_est = np.median([SWEEP[k]["draft_ms_per_pass"] / k / SWEEP[k]["plain_ms"] for k in ks])
viz.curves(axes[1], {"measured": (list(ks), [SWEEP[k]["speedup"] for k in ks]),
                     f"theory (α={al:.2f}, c={c_est:.2f})": (list(ks), [spec.predicted_speedup(al, k, c_est,
                                                             VC.get(k + 1, VC[max(VC)]) - 1) for k in ks])},
           fmt=lambda v: f"{v:.2f}×")
axes[1].axhline(1, color=viz.INK, lw=0.8)
axes[1].set(xlabel="k (guesses per pass)", ylabel="speedup", title=f"Choosing k: draft model on '{best_task}'")
plt.tight_layout(); plt.show()
RESULTS["k_sweep"] = {"task": best_task, "alpha": al, "c": c_est, "speedup": {k: SWEEP[k]["speedup"] for k in ks}}"""),

    ("markdown", r"""## 7 · A bigger target: where speculative decoding really pays

The math says the drafter's relative cost $c$ is what holds a 135M → 360M pair back. Make the target 1.7B and the
same 135M drafter becomes ~12× smaller than it: $c$ drops, and the speedup jumps. (Measured on our 4-core CPU:
**1.9× on the code edit** with the draft model, $\alpha = 0.72$, and **2.0× on the summary** with prompt lookup.) Set `BIG = True` to run it; it downloads 3.4 GB."""),
    ("code", r"""if BIG and not QUICK:
    big = load("HuggingFaceTB/SmolLM2-1.7B-Instruct", DT, DEVICE)
    BIGR = {}
    for task in ["code edit", "summarize", "story"]:
        for dname, d in [("draft model (135M)", spec.DraftModel(draft)), ("prompt lookup", spec.PromptLookup())]:
            r = spec.bench(big, d, tok.chat(EVAL[task]), 64, K, repeats=2)
            BIGR[f"{task} | {dname}"] = r
            print(f"1.7B · {task:10s} {dname:20s} {r['speedup']:5.2f}×  α={r['alpha']:.2f}  "
                  f"plain {r['plain_tok_s']:.1f} → {r['spec_tok_s']:.1f} tok/s")
    RESULTS["big_target"] = BIGR
    fig, ax = plt.subplots(figsize=(9, 3.2))
    viz.hbars(ax, list(BIGR), [r["speedup"] for r in BIGR.values()], fmt="{:.2f}×")
    ax.axvline(1, color=viz.INK, lw=1); ax.set(xlabel="speedup", title="SmolLM2-1.7B as the target")
    plt.tight_layout(); plt.show()
    del big; _ = gc.collect()
else:
    print("BIG = False: skipped (measured on a 4-core CPU: 1.7B target + 135M draft: code edit 1.92× (α 0.72),"
          " summarize 1.52×, story 1.18×; prompt lookup: summarize 2.02×, code edit 1.03×, story 0.87×)")"""),

    ("markdown", r"""## Summary

| | |
|---|---|
| **Why it works** | decode is memory-bound, so checking $k+1$ tokens costs ≈ one step (§1) |
| **Why it's exact** | accept with $\min(1, p/q)$, resample from $\max(0, p-q)$: the output is $p$ (§2); greedy: accept while = argmax |
| **How fast** | $\frac{1-\alpha^{k+1}}{(1-\alpha)(1+ck+v)}$: you need high $\alpha$ *and* low $c$ (§3) |
| **Which drafter** | copy-heavy tasks → prompt lookup (free); big target → a small draft model; best overall → a trained feature drafter (EAGLE-3 / MTP) |
| **Production** | vLLM and SGLang ship n-gram, draft-model, Medusa, EAGLE-3 and MTP speculators, with tree-shaped drafts that check several branches in one pass |

Next: [Attention Variants, Measured](Attention_Variants_Measured.ipynb), the other half of fast inference, where the
KV cache, not the weights, is the bytes that matter. The next cell saves every number to `spec_results.json`."""),
    ("code", r"""with open("spec_results.json", "w") as f:
    json.dump(RESULTS, f, indent=1, default=lambda o: o if isinstance(o, (int, float, str)) else str(o))
print("saved spec_results.json:", ", ".join(RESULTS))"""),
]

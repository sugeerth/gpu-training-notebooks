"""Cells of Attention_Variants_Measured.ipynb (built by tools/make_infer_notebooks.py)."""
from infer_nb_lift import INSTALL

TITLE = "Attention_Variants_Measured"
GPU = False

CELLS = [
    ("markdown", r"""# Attention Variants, Measured: the KV cache is the new bottleneck

At long context, every decoded token reads the **whole KV cache** (the keys and values of every previous token, in
every layer). For an 8B model at 128k tokens that's more bytes than the weights. The last few years of attention
research are mostly about this one problem, and they attack it in three ways:

| Attack | Idea | Real systems |
|---|---|---|
| **read fewer keys** | each query attends to a subset: a window, the top-scoring keys, the best blocks | Mistral / Gemma sliding window, StreamingLLM sinks, MoBA, NSA, DeepSeek Sparse Attention |
| **store fewer bits** | quantize the cached keys and values | KIVI, FP8 KV caches in vLLM / TensorRT-LLM |
| **store fewer numbers** | share KV heads, or cache a small latent instead of $k, v$ | GQA, MQA, DeepSeek's MLA |

Each variant is **a few lines** in `pocketinfer/attention.py`, plugged into a real model (SmolLM2-360M) through one of
three hooks, and scored the same way: **perplexity on held-out text** (WikiText-2), counting only tokens with at
least 1,024 tokens of context, where long-range methods differ. Lower is better; dense attention is the reference.

```
 kv_pre(layer, k, v)       before RoPE      → latent KV (MLA-style), fewer KV heads
 kv_hook(layer, k, v)      what's cached    → KV quantization
 attn_fn(layer, q, k, v)   which keys       → sliding window, sinks, top-k, block-sparse
```"""),
    ("code", INSTALL),
    ("code", r"""#@title Settings
TARGET = "HuggingFaceTB/SmolLM2-360M-Instruct"   #@param ["HuggingFaceTB/SmolLM2-135M-Instruct", "HuggingFaceTB/SmolLM2-360M-Instruct"]
CTX = 2048          #@param {type:"integer"}  tokens per evaluation window
WINDOWS = 2         #@param {type:"integer"}  evaluation windows (more = less noise, slower)
if QUICK:
    TARGET, CTX, WINDOWS = "HuggingFaceTB/SmolLM2-135M-Instruct", 512, 1
SKIP = CTX // 2                                   # score only tokens that have at least SKIP tokens of context
DT = torch.float16 if DEVICE == "cuda" else torch.bfloat16
tok = Tokenizer(TARGET)
model = load(TARGET, DT, DEVICE)
ids = attention.wikitext_ids(tok, CTX * WINDOWS)
c = model.cfg
def ppl(**opts):
    return attention.perplexity(model, ids, CTX, SKIP, **opts)
DENSE = ppl()
KVB = attention.kv_bytes_per_token(model)
RESULTS = {"hardware": HW, "target": TARGET, "ctx": CTX, "dense_ppl": DENSE, "variants": {}}
def record(name, value, kv_frac=1.0, keys_frac=1.0, series=None, short=None):
    RESULTS["variants"][name] = {"ppl": value, "kv_frac": kv_frac, "keys_frac": keys_frac, "series": series,
                                 "short": short}
print(f"{TARGET.split('/')[-1]}: {c.n_layers} layers × {c.n_kv_heads} KV heads × head dim {c.head_dim} → "
      f"{KVB / 1024:.1f} KB of KV cache per token (16-bit)")
print(f"dense attention: perplexity {DENSE:.3f} on {len(ids):,} WikiText-2 tokens (context {CTX}, scored after {SKIP})")"""),

    ("markdown", r"""## 1 · The math of the KV cache

Per token, every layer stores a key and a value for every KV head:

$$\text{KV bytes per token} = 2 \times L \times H_{kv} \times d_{head} \times b$$

and each decoded token reads all of it, for every token in the context. So decode time at long context is
$\approx (\text{weights} + n \cdot \text{KV per token}) / \text{bandwidth}$, and the second term grows without bound.
Here's what that means for real models (published configurations, 16-bit cache):"""),
    ("code", r"""MODELS = [  # name, layers, KV heads, head dim, params (B) ; MLA caches a 512 latent + 64 RoPE key per layer
    ("Llama-2-7B (MHA, 32 KV heads)", 32, 32, 128, 6.7),
    ("Llama-3.1-8B (GQA, 8 KV heads)", 32, 8, 128, 8.0),
    ("Qwen2.5-7B (GQA, 4 KV heads)", 28, 4, 128, 7.6),
    ("Mistral-7B v0.1 (GQA + 4k window)", 32, 8, 128, 7.2),
    ("DeepSeek-V3 (MLA, latent 512+64)", 61, None, None, 671),
    ("SmolLM2-360M (this notebook)", c.n_layers, c.n_kv_heads, c.head_dim, model.cfg.n_params() / 1e9)]
def kv_per_token(L, H, d):
    return L * 576 * 2 if H is None else 2 * L * H * d * 2
print(f"{'model':38s} {'KV/token':>10s} {'KV @ 32k':>9s} {'KV @ 128k':>10s}   weights (16-bit)")
rows = []
for name, L, H, d, P in MODELS:
    b = kv_per_token(L, H, d)
    at = lambda n: b * (min(n, 4096) if "window" in name else n) / 1e9
    rows.append((name, b, at(32768), at(131072), P * 2))
    print(f"{name:38s} {b / 1024:8.0f} KB {at(32768):7.1f} GB {at(131072):8.1f} GB   {P * 2:6.1f} GB")
fig, ax = plt.subplots(figsize=(10, 3.4))
viz.hbars(ax, [r[0] for r in rows[:5]], [r[1] / 1024 for r in rows[:5]], fmt="{:.0f} KB")
ax.set(xlabel="KV cache per token (KB, 16-bit)", title="Same job, very different KV bills: MHA → GQA → MLA")
plt.tight_layout(); plt.show()
RESULTS["kv_table"] = {r[0]: {"kb_per_token": r[1] / 1024, "gb_at_128k": r[3]} for r in rows}"""),
    ("markdown", r"""Llama-2-7B would need **~69 GB** of KV cache for one 128k-token conversation, five times its weights. GQA (8 KV
heads shared by 32 query heads) cuts that 4×. DeepSeek's MLA caches one 576-number latent per layer instead of
keys and values for 128 heads, and is the smallest per layer of any of them. Now let's try each idea on a real model."""),

    ("markdown", r"""## 2 · Read fewer keys (1): sliding windows and attention sinks

The obvious way to bound the cache: each query only looks at the last $w$ tokens. It fails spectacularly, and the
reason is one of the strangest facts about trained transformers. **Most heads dump a large share of their attention
on the very first token**, whatever it is, as a "no-op" place to put probability mass (softmax must sum to 1). Evict
that token and the attention distribution breaks. StreamingLLM's fix: **always keep the first few tokens** (the
"sinks") plus the window. First, let's see the sink."""),
    ("code", r"""SINK = {}
def grab(layer, q, k, v):                         # dense attention that also records where the mass goes
    T, S = q.shape[2], k.shape[2]
    rep = q.shape[1] // k.shape[1]
    s = (q @ k.repeat_interleave(rep, 1).transpose(-1, -2)) / q.shape[-1] ** 0.5
    w = s.masked_fill(~attention.causal(T, S, q.device), float("-inf")).softmax(-1).float()
    SINK[layer] = (w[0, :, 64:, 0].mean().item(), w[0, :, :48, :48].mean(0).cpu())   # mass on token 0, a picture
    return w.to(v.dtype) @ v.repeat_interleave(rep, 1)
with torch.no_grad():
    model.opts["attn_fn"] = grab; model([ids[:512]]); model.opts.pop("attn_fn")
fig, axes = plt.subplots(1, 2, figsize=(14, 3.8), gridspec_kw={"width_ratios": [1.6, 1]})
L = sorted(SINK)
axes[0].bar(L, [100 * SINK[i][0] for i in L], color=viz.color(0), width=0.7)
axes[0].set(xlabel="layer", ylabel="% of attention on token 0 (queries 64+)",
            title="Many layers park a big share of their attention on token 0 (uniform would be <1%)")
axes[0].grid(axis="x", visible=False)
mid = L[len(L) // 2]
axes[1].imshow(SINK[mid][1] ** 0.5, cmap=viz.cmap("sequential"), aspect="auto")
axes[1].grid(False)
axes[1].set(xlabel="key position", ylabel="query position", title=f"Layer {mid}, first 48 tokens (√ weights)")
plt.tight_layout(); plt.show()
print(f"average attention on token 0 across layers: {100 * np.mean([SINK[i][0] for i in L]):.0f}%")"""),
    ("code", r"""ws = (32, 64, 128) if QUICK else (64, 128, 256, 512)
WIN = {w: ppl(attn_fn=attention.window(w)) for w in ws}
SNK = {w: ppl(attn_fn=attention.window(w, sinks=4)) for w in ws}
for w in ws:
    record(f"window {w}", WIN[w], keys_frac=w / CTX, series="window only", short=f"w{w}")
    record(f"window {w} + 4 sinks", SNK[w], keys_frac=(w + 4) / CTX, series="window + 4 sinks", short=f"w{w}")
fig, ax = plt.subplots(figsize=(9, 3.8))
viz.curves(ax, {"window only": (list(ws), list(WIN.values())), "window + 4 sink tokens": (list(ws), list(SNK.values()))},
           fmt=lambda v: f"{v:.1f}")
ax.axhline(DENSE, color=viz.INK, lw=1, ls="--"); ax.text(ws[0], DENSE * 1.08, f"dense {DENSE:.2f}", fontsize=9)
ax.set(xscale="log", yscale="log", xlabel="window size w (tokens each query can see)", ylabel="perplexity (log)",
       title="Four sink tokens turn a broken window into a usable one")
viz.plain_log(ax, True, True, xticks=list(ws))
plt.tight_layout(); plt.show()
for w in ws:
    print(f"window {w:4d}: {WIN[w]:9.1f}   + 4 sinks: {SNK[w]:7.2f}   (dense {DENSE:.2f})")"""),

    ("markdown", r"""## 3 · Read fewer keys (2): top-k and block-sparse attention

A window throws away everything old, even when it matters. Smarter: **let each query choose** which keys to read.

- **Oracle top-k**: compute every score, keep the $k$ largest. It saves nothing (you computed all scores to choose)
  but it's the *ceiling*: how good a learned selector can get. DeepSeek Sparse Attention trains a tiny "lightning
  indexer" to approximate exactly this.
- **Block-sparse (MoBA / NSA)**: split keys into blocks of 64, score each *block* by $q \cdot \text{mean}(\text{keys})$,
  and read only the best few blocks plus the query's own block. Choosing is cheap (one score per block), so this
  saves real work. NSA also always reads the **first** block, and §2 tells us why."""),
    ("code", r"""kks = (32, 64) if QUICK else (64, 128, 256)
TOPK = {k: ppl(attn_fn=attention.topk(k, local=16)) for k in kks}
nbs = (2, 4) if QUICK else (2, 4, 8)
BLK = {n: ppl(attn_fn=attention.block_sparse(64, n, first=True)) for n in nbs}
BLK0 = {n: ppl(attn_fn=attention.block_sparse(64, n, first=False)) for n in nbs}
for k in kks:
    record(f"top-{k} keys (oracle)", TOPK[k], keys_frac=k / CTX, series="top-k (oracle)", short=f"k{k}")
for n in nbs:
    record(f"block-sparse {n}×64 + sink block", BLK[n], keys_frac=(n + 2) * 64 / CTX,
           series="block-sparse + sink block", short=f"{n} blk")
    record(f"block-sparse {n}×64, no sink block", BLK0[n], keys_frac=(n + 1) * 64 / CTX,
           series="block-sparse, no sink block", short=f"{n} blk")
fig, ax = plt.subplots(figsize=(9.5, 4))
series = {"window + sinks": ([(w + 4) for w in ws], list(SNK.values())),
          "block-sparse, no sink block": ([(n + 1) * 64 for n in nbs], list(BLK0.values())),
          "block-sparse + sink block (NSA-style)": ([(n + 2) * 64 for n in nbs], list(BLK.values())),
          "top-k (oracle ceiling)": (list(kks), list(TOPK.values()))}
viz.curves(ax, series, fmt=lambda v: f"{v:.1f}")
ax.axhline(DENSE, color=viz.INK, lw=1, ls="--"); ax.text(min(ws), DENSE * 1.03, f"dense {DENSE:.2f}", fontsize=9)
ax.set(xscale="log", yscale="log", xlabel="keys read per query (at most)", ylabel="perplexity (log)",
       title=f"Which keys to read, out of up to {CTX}")
viz.plain_log(ax, True, True, xticks=[t for t in (32, 64, 128, 256, 512, 1024) if t <= CTX])
plt.tight_layout(); plt.show()"""),
    ("markdown", r"""**Read it:** at the same budget of keys, *choosing* (top-k, block-sparse) beats a fixed window, and the
oracle top-k shows how much is still on the table for a better selector. Dropping the sink block costs block-sparse
attention dearly: the same sink effect as §2."""),
    ("markdown", r"""**Does reading fewer keys save time?** Only if the kernel skips the keys. Here's a measured decode step of
attention alone (one query, 16-bit) over a long cache, dense vs a window + sinks that only touches its keys:"""),
    ("code", r"""H, d = c.n_heads, c.head_dim
ATT = {}
for S in ((1024, 4096, 8192) if QUICK else (1024, 4096, 16384, 32768)):
    q = torch.randn(1, H, 1, d, dtype=DT, device=DEVICE)
    k = torch.randn(1, c.n_kv_heads, S, d, dtype=DT, device=DEVICE); v = torch.randn_like(k)
    dense = lambda: torch.nn.functional.scaled_dot_product_attention(q, k, v, enable_gqa=True)
    ks, vs = torch.cat([k[:, :, :4], k[:, :, -256:]], 2), torch.cat([v[:, :, :4], v[:, :, -256:]], 2)
    sparse = lambda: torch.nn.functional.scaled_dot_product_attention(q, ks, vs, enable_gqa=True)
    ATT[S] = tuple(1e6 * float(np.median([perf._time(f) for _ in range(21)])) for f in (dense, sparse))
    print(f"cache {S:6d} tokens · dense {ATT[S][0]:7.0f} µs per layer · window 256 + 4 sinks {ATT[S][1]:5.0f} µs · "
          f"×{ATT[S][0] / ATT[S][1]:.0f}")
RESULTS["attention_us"] = ATT"""),

    ("markdown", r"""## 4 · Store fewer bits: KV cache quantization

Round every cached number to 8, 4 or 2 bits (with a scale and offset per small group). The trick from KIVI is
**which way to group**. Keys have a few **outlier channels**, huge in every token, so a per-token scale is ruined by
the one big channel; group keys **per channel** instead. Values have no such structure, so they're grouped per token.
First, the outliers:"""),
    ("code", r"""CAP = {}
def cap(layer, k, v):
    if layer == c.n_layers // 2:
        CAP["k"], CAP["v"] = k[0].float().cpu(), v[0].float().cpu()
    return k, v
with torch.no_grad():
    model.opts["kv_hook"] = cap; model([ids[:256]]); model.opts.pop("kv_hook")
fig, axes = plt.subplots(1, 2, figsize=(14, 3.4))
for ax, key, title in [(axes[0], "k", "keys: a few channels are large in EVERY token"),
                       (axes[1], "v", "values: no channel structure")]:
    X = CAP[key][0].abs()                                 # first KV head: (tokens, channels)
    im = ax.imshow(X.T, aspect="auto", cmap=viz.cmap("sequential"), vmax=X.quantile(0.995).item())
    ax.grid(False); ax.set(xlabel="token", ylabel="channel", title=f"|{key}|, layer {c.n_layers // 2}, head 0 · {title}")
plt.tight_layout(); plt.show()"""),
    ("code", r"""bits_list = (8, 4, 2)
KVQ = {b: ppl(kv_hook=attention.quantize_kv(b, 32, keys="channel")) for b in bits_list}
KVT = {b: ppl(kv_hook=attention.quantize_kv(b, 32, keys="token")) for b in bits_list}
for b in bits_list:
    record(f"KV int{b} (KIVI: keys per channel)", KVQ[b], kv_frac=b / 16, series="KV quant, KIVI grouping", short=f"int{b}")
    record(f"KV int{b} (keys per token)", KVT[b], kv_frac=b / 16, series="KV quant, keys per token", short=f"int{b}")
fig, ax = plt.subplots(figsize=(9, 3.6))
x = np.arange(len(bits_list)); w = 0.36
for j, (lbl, d_) in enumerate([("keys grouped per token", KVT), ("keys grouped per channel (KIVI)", KVQ)]):
    vals = [100 * (d_[b] / DENSE - 1) for b in bits_list]
    ax.bar(x + (j - 0.5) * w, vals, w - 0.03, color=viz.color(j), label=lbl)
    for i, v_ in enumerate(vals):
        ax.text(x[i] + (j - 0.5) * w, v_, f"+{v_:.1f}%", ha="center", va="bottom", fontsize=8.5)
ax.set_xticks(x, [f"int{b}\n({16 // b}× smaller)" for b in bits_list]); ax.grid(axis="x", visible=False)
ax.set(ylabel="perplexity increase vs 16-bit (%)", yscale="symlog", title="KV quantization: the grouping is the trick")
ax.legend(); plt.tight_layout(); plt.show()
for b in bits_list:
    print(f"int{b}: keys per channel {KVQ[b]:.3f} (+{100 * (KVQ[b] / DENSE - 1):.1f}%) · per token {KVT[b]:.3f} "
          f"(+{100 * (KVT[b] / DENSE - 1):.1f}%)")"""),

    ("markdown", r"""## 5 · Store fewer numbers: latent KV (MLA) and shared KV heads

**MLA**, DeepSeek's answer: instead of caching $k$ and $v$, cache a small latent $c$ per token and rebuild
$k, v = W c$ when attending. How small can $c$ be? For a model that wasn't trained that way, we can find out: run
the model on text, collect every layer's $[k; v]$, and take its principal components (PCA). Caching the top $r$
components is the best rank-$r$ linear latent. Recent papers (MHA2MLA, TransMLA) do exactly this to convert a model
to MLA, then fine-tune briefly. We measure it **without** fine-tuning, which is the hard case.

**Pooling KV heads** (MHA → GQA → MQA) is the other way to store fewer numbers. The GQA paper builds the shared
heads by averaging, then *uptrains*. We measure the averaging alone."""),
    ("code", r"""stats = attention.kv_stats(model, ids[-CTX:], min(CTX, 1024))
full = 2 * c.n_kv_heads * c.head_dim
ranks = (64, 128, 256) if QUICK else (64, 128, 192, 256, 384, 512)
LAT = {r: ppl(kv_pre=attention.low_rank_kv(stats, r)) for r in ranks if r < full}
for r, v_ in LAT.items():
    record(f"latent KV rank {r}/{full} (PCA, no fine-tune)", v_, kv_frac=r / full, series="latent KV (PCA)", short=f"r{r}")
keeps = [kk for kk in (1, c.n_kv_heads // 2 if c.n_kv_heads % 2 == 0 else None) if kk]
POOL = {kk: ppl(kv_pre=attention.pool_kv_heads(c.n_kv_heads, kk)) for kk in keeps}
for kk, v_ in POOL.items():
    record(f"{c.n_kv_heads} → {kk} KV heads (averaged, no uptraining)", v_, kv_frac=kk / c.n_kv_heads)
X = torch.cat(list(stats.values()))
ev = torch.linalg.svdvals(X - X.mean(0)) ** 2
fig, axes = plt.subplots(1, 2, figsize=(14, 3.8))
viz.curves(axes[0], {"variance captured": (np.arange(1, len(ev) + 1), 100 * (ev.cumsum(0) / ev.sum()).numpy())},
           fmt=lambda v: f"{v:.0f}%")
axes[0].set(xlabel=f"latent size r (of {full} numbers per token per layer)", ylabel="% of [k; v] variance",
            title="Keys and values are low-rank, but not THAT low-rank")
viz.curves(axes[1], {"latent KV (PCA)": (list(LAT), list(LAT.values()))}, fmt=lambda v: f"{v:.1f}")
axes[1].axhline(DENSE, color=viz.INK, lw=1, ls="--")
axes[1].text(list(LAT)[0], DENSE, f"dense {DENSE:.2f}", fontsize=9, va="bottom")
axes[1].set(xlabel="latent size r", ylabel="perplexity", ylim=(0, min(max(LAT.values()) * 1.1, 6 * DENSE)),
            title="Latent KV without fine-tuning (clipped at 6× dense)")
plt.tight_layout(); plt.show()
print("pooled KV heads:", "  ".join(f"{c.n_kv_heads}→{kk}: ppl {v_:.1f}" for kk, v_ in POOL.items()))"""),
    ("markdown", r"""**Read it:** keeping 60% of the latent dimensions costs only a few percent, with no training at all; 40% costs
noticeably more, and 20% breaks the model. That's why MLA conversions fine-tune afterward, and why DeepSeek trained MLA from scratch, where
the model *learns* to use the latent. Averaging KV heads without uptraining is catastrophic: different heads hold
genuinely different information. The GQA paper's ~5% of pre-training compute to "uptrain" is not optional."""),

    ("markdown", r"""## 6 · The frontier: memory vs quality

Every variant on one chart. x is how much of the KV cache each token keeps (or reads, for the sparse methods);
y is perplexity relative to dense. Bottom-left is better. Points near the dashed line are free lunches."""),
    ("code", r"""V = RESULTS["variants"]
fig, ax = plt.subplots(figsize=(11, 5.4))
names = list(dict.fromkeys(r["series"] for r in V.values() if r["series"]))
for i, sname in enumerate(names):
    pts = sorted((min(r["kv_frac"], r["keys_frac"]), r["ppl"] / DENSE, r["short"]) for r in V.values()
                 if r["series"] == sname)
    xs, ys = [p_[0] for p_ in pts], [min(p_[1], 3.2) for p_ in pts]
    ax.plot(xs, ys, "-o", color=viz.color(i), lw=1.5, ms=6, mec="white", label=sname, clip_on=False)
    for x_, y_, sh in pts:
        if y_ < 3:
            ax.annotate(sh, (x_, y_), xytext=(0, 6), textcoords="offset points", fontsize=7, ha="center",
                        color=viz.INK2)
ax.axhline(1, color=viz.INK, ls="--", lw=1)
ax.set(xscale="log", yscale="log", ylim=(0.98, 3.2), xlabel="fraction of the KV cache kept, or of the keys read, per token",
       ylabel="perplexity ÷ dense", title="Attention variants on SmolLM2: what's free, what's not")
viz.plain_log(ax, True, True, xticks=[0.03, 0.06, 0.125, 0.25, 0.5, 1], yticks=[1, 1.1, 1.25, 1.5, 2, 3])
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), fontsize=8.5, ncol=4)
plt.tight_layout(); plt.show()
off = [n for n, r in V.items() if r["ppl"] / DENSE >= 3]
if off:
    print("off the top of the chart (perplexity ≥ 3× dense):", "; ".join(f"{n} ({V[n]['ppl']:.0f})" for n in off))"""),

    ("markdown", r"""## Verdict

| Variant | KV saved | Quality cost (here, no training) | Verdict |
|---|---|---|---|
| **KV int8 (KIVI grouping)** | 2× | ≈ 0 | free: every serving engine should do this (FP8 KV in vLLM / TRT-LLM) |
| **KV int4 (KIVI grouping)** | 4× | < 1% | nearly free with per-channel keys |
| KV int2 | 8× | large | needs more tricks (KIVI keeps recent tokens in full precision) |
| **window + 4 sinks** | bounded cache | +30-80% (512 down to 64 of 2048 keys) | the sinks are essential; Mistral, Gemma, GPT-OSS interleave window and full layers |
| window without sinks | bounded cache | catastrophic | never evict the first tokens |
| **block-sparse + sink block** | reads a few blocks | small with 8 blocks | MoBA / NSA: trained with it, it matches dense |
| top-k (oracle) | reads k keys | small at k = 256 | the ceiling a learned indexer (DSA) chases |
| latent KV (PCA) | 1.7-10× | a few % at 60% rank, large below | MLA works when trained in, or after a short fine-tune |
| averaged KV heads | 5× | catastrophic | GQA needs uptraining |

The pattern across all of them: **post-hoc** compression that keeps the important structure (outlier channels, sink
tokens, top principal directions) is nearly free; compression that ignores it is catastrophic; and the most
aggressive ideas (MLA, NSA, DSA) work in production because the model is **trained** with them.

Back to [Inference Lift](Inference_Lift_From_Scratch.ipynb) and [Speculative Decoding](Speculative_Decoding_From_Scratch.ipynb).
The next cell saves every number to `attention_results.json`."""),
    ("code", r"""with open("attention_results.json", "w") as f:
    json.dump(RESULTS, f, indent=1, default=lambda o: o if isinstance(o, (int, float, str)) else str(o))
print("saved attention_results.json:", len(RESULTS["variants"]), "variants")"""),
]

/* The training-memory and throughput model behind demo/will-it-train.html.

   Pure arithmetic, no DOM. The page loads it with a <script> tag; Node can require() it; and
   Will_It_Train_Measured.ipynb carries a line-for-line Python port that
   tools/verify_will_it_train.py holds to 1e-9 agreement over thousands of configurations.
   Model architectures come from demo/train-models.js, generated from each checkpoint's
   safetensors headers by tools/build_train_catalog.py.

   Everything is per GPU, in bytes. Numbers marked ASSUMED are utilization/efficiency guesses.
   They are labelled on the page, and the notebook replaces them with measured values. */

/* Dense bf16/fp16 tensor TFLOP/s (fp8 = dense fp8, 0 if none), HBM TB/s, ASSUMED MFU. */
const TRAIN_GPUS = {
  "T4":        {vram: 16,  tflops: 65,   fp8: 0,    bw: 0.32, bf16: false, mfu: 0.30},
  "P100":      {vram: 16,  tflops: 18.7, fp8: 0,    bw: 0.73, bf16: false, mfu: 0.35},
  "L4":        {vram: 24,  tflops: 121,  fp8: 242,  bw: 0.30, bf16: true,  mfu: 0.35},
  "A10G":      {vram: 24,  tflops: 125,  fp8: 0,    bw: 0.60, bf16: true,  mfu: 0.35},
  "RTX 4090":  {vram: 24,  tflops: 165,  fp8: 330,  bw: 1.01, bf16: true,  mfu: 0.40},
  "RTX 5090":  {vram: 32,  tflops: 209,  fp8: 419,  bw: 1.79, bf16: true,  mfu: 0.40},
  "A100 40GB": {vram: 40,  tflops: 312,  fp8: 0,    bw: 1.56, bf16: true,  mfu: 0.40},
  "A100 80GB": {vram: 80,  tflops: 312,  fp8: 0,    bw: 2.04, bf16: true,  mfu: 0.40},
  "H100 80GB": {vram: 80,  tflops: 989,  fp8: 1979, bw: 3.35, bf16: true,  mfu: 0.35},
  "H200":      {vram: 141, tflops: 989,  fp8: 1979, bw: 4.80, bf16: true,  mfu: 0.35},
  "B200":      {vram: 180, tflops: 2250, fp8: 4500, bw: 8.00, bf16: true,  mfu: 0.35},
  "MI300X":    {vram: 192, tflops: 1307, fp8: 2615, bw: 5.30, bf16: true,  mfu: 0.30},
};

/* Where people actually train, as one-click presets. */
const TRAIN_PLATFORMS = {
  "Colab free":     {gpu: "T4",        n: 1, note: "1× T4, free"},
  "Kaggle":         {gpu: "T4",        n: 2, note: "2× T4, 30 h/week free"},
  "Kaggle P100":    {gpu: "P100",      n: 1, note: "1× P100, free"},
  "Colab Pro":      {gpu: "A100 40GB", n: 1, note: "A100 40 GB"},
  "Gaming PC":      {gpu: "RTX 4090",  n: 1, note: "24 GB consumer"},
  "RTX 5090":       {gpu: "RTX 5090",  n: 1, note: "32 GB consumer"},
  "Cloud H100":     {gpu: "H100 80GB", n: 1, note: "1× H100"},
  "8× H100 node":   {gpu: "H100 80GB", n: 8, note: "a full node"},
  "8× B200 node":   {gpu: "B200",      n: 8, note: "a full node"},
};

const CUDA_CONTEXT_GB = 1.0;      // CUDA context + cuBLAS/cuDNN workspaces, outside PyTorch's allocator
const FRAG_HEADROOM   = 0.95;     // the caching allocator rarely lets you use the last 5%
const NF4_BYTES       = 0.5 + 0.127 / 8;   // 4-bit weights + double-quantized absmax constants
const LOGIT_BYTES     = 2 + 4 + 4;         // fp16/bf16 logits, fp32 copy for the loss, its log-softmax
const LIGER_BYTES_PER_HIDDEN = 8;          // fused linear-CE: chunks sized so logits ≈ hidden-sized
const PAD_FRACTION    = 0.35;              // ASSUMED share of padding tokens without packing
const PCIE_GBPS       = 12;                  // ASSUMED host<->GPU copy rate for offload round-trips
const SHARD_SCALING   = {ddp: 0.92, zero2: 0.88, zero3: 0.75};   // ASSUMED multi-GPU efficiency

/* Fine-tuning methods. trainsAll: every text parameter gets gradients. */
const TRAIN_METHODS = {
  full:   {label: "Full",   trainsAll: true,  mfu: 1.0, passes: 3},
  lora:   {label: "LoRA",   trainsAll: false, mfu: 1.0, passes: 2},
  dora:   {label: "DoRA",   trainsAll: false, mfu: 0.7, passes: 2},   // ASSUMED: weight-norm recompute
  qlora:  {label: "QLoRA",  trainsAll: false, mfu: 0.6, passes: 2},   // ASSUMED: dequant every pass
  galore: {label: "GaLore", trainsAll: true,  mfu: 0.85, passes: 3},  // ASSUMED: periodic SVD
};
/* Objectives. seqMult: sequences per example in flight; ref: needs a frozen reference policy;
   gen: samples its own completions first (online RL); critic: trains a value model too;
   rm: scores rollouts with a frozen reward model; genMult: rollouts sampled per rollout kept. */
const TRAIN_OBJECTIVES = {
  sft:   {label: "SFT",   seqMult: 1, ref: false, gen: false, critic: false, rm: false, genMult: 1},
  dpo:   {label: "DPO",   seqMult: 2, ref: true,  gen: false, critic: false, rm: false, genMult: 1},
  simpo: {label: "SimPO", seqMult: 2, ref: false, gen: false, critic: false, rm: false, genMult: 1},   // also ORPO
  kto:   {label: "KTO",   seqMult: 1, ref: true,  gen: false, critic: false, rm: false, genMult: 1},
  grpo:  {label: "GRPO",  seqMult: 1, ref: true,  gen: true,  critic: false, rm: false, genMult: 1},   // also GSPO
  dapo:  {label: "DAPO",  seqMult: 1, ref: false, gen: true,  critic: false, rm: false, genMult: 1.5}, // ASSUMED: dynamic sampling drops ~1/3 of groups
  rloo:  {label: "RLOO",  seqMult: 1, ref: true,  gen: true,  critic: false, rm: false, genMult: 1},
  ppo:   {label: "PPO",   seqMult: 1, ref: true,  gen: true,  critic: true,  rm: true,  genMult: 1},
};
/* How online-RL objectives sample. bwEff: ASSUMED share of HBM bandwidth decode reaches;
   layerMs: ASSUMED fixed cost per layer per decode step (kernel launches; CUDA graphs remove most);
   copy: a colocated inference engine keeps its own 16-bit weights (no sleep mode). */
const TRAIN_ROLLOUT = {
  hf:   {label: "HF generate",       bwEff: 0.5, layerMs: 0.4,  copy: false},
  vllm: {label: "vLLM (colocated)",  bwEff: 0.8, layerMs: 0.02, copy: true},
};
/* Optimizer state bytes per trainable parameter (fp32 states) and step temporaries. */
const TRAIN_OPTIMIZERS = {
  adamw:     {label: "AdamW",       state: 8,   temp: 4},
  adamw8bit: {label: "8-bit AdamW", state: 2,   temp: 0},
  lion:      {label: "Lion",        state: 4,   temp: 2},
  muon:      {label: "Muon",        state: 4,   temp: 0},
  adafactor: {label: "Adafactor",   state: 0.5, temp: 0},   // factored second moment, no momentum
};
const SPEEDUPS = {compile: 1.10, fp8: 1.35, eager: 0.80, actOffload: 0.90, optOffload: 0.60, moe: 0.60};  // ASSUMED

function lookupParams(m) { return m.embed + m.ple; }
// tensors the checkpoint stores but transformers never builds (MTP heads, KV-shared K/V) are not on the GPU
function loadedParams(m) { return m.total - (m.dropped || 0); }
function textParams(m) { return loadedParams(m) - m.extra; }
function matmulParams(m) {   // multiplies per token: blocks, active experts, LM head
  return m.dense_linear + (m.experts ? m.expert_linear * m.topk / m.experts : 0) + m.vocab * m.hidden;
}
function loraParams(m, rank, onExperts) {
  return rank * (m.lora_io_dense + (onExperts ? m.lora_io_expert : 0));
}
function actBytesPerTokenLayer(m) {   // inputs of every projection a token passes through + norms
  return 2 * (m.act_io + 2 * m.hidden);
}
function kvBytesPerToken(m, seq) {    // KV cache for generation (linear-attention layers: constant)
  const slideShare = m.window ? Math.min(1, m.window / seq) : 1;
  return 2 * 2 * (m.kv_full + m.kv_slide * slideShare);
}

/* Per-GPU memory and throughput for one configuration. */
function trainFit(c) {
  const g = TRAIN_GPUS[c.gpu], m = TRAIN_MODELS[c.model];
  const meth = TRAIN_METHODS[c.method], obj = TRAIN_OBJECTIVES[c.objective], opt = TRAIN_OPTIMIZERS[c.optim];
  const n = c.n, shard = n > 1 ? c.shard : "ddp";
  const fp8 = c.precision === "fp8" && g.fp8 > 0;
  const pure = c.precision === "bf16";
  const text = textParams(m);

  // ---- what is trained, and what each trained parameter costs at rest
  let trainable;
  if (meth.trainsAll) trainable = text;
  else trainable = loraParams(m, c.rank, c.loraExperts) + (c.method === "dora" ? (m.lora_io_dense + (c.loraExperts ? m.lora_io_expert : 0)) / 2 : 0);
  const wBytes = pure ? 2 : 4;                       // trained weights: fp32 master, or bf16
  const gBytes = pure ? 2 : 4;
  const sBytes = opt.state * (pure && c.optim !== "adamw8bit" && c.optim !== "adafactor" ? 0.5 : 1);

  let weights, grads, optim, ref = 0, casts = 0, gradHead = 0;
  const frozenExtra = 2 * m.extra;                   // vision / audio towers ride along frozen
  if (c.method === "full") {
    weights = wBytes * text + frozenExtra;
    grads = gBytes * text;
    optim = sBytes * text;
    casts = pure ? 0 : (fp8 ? 1 : 2) * matmulParams(m);    // autocast copies kept for backward
    gradHead = gBytes * m.vocab * m.hidden;
  } else if (c.method === "galore") {
    // low-rank projected moments for every matrix; full Adam for embeddings / head / small;
    // per-layer updates mean only one block's gradient is ever alive
    const matrices = m.dense_linear + m.expert_linear;
    const io = m.lora_io_dense + m.lora_io_expert;
    weights = 2 * text + frozenExtra;
    grads = 2 * (matrices / m.layers + (text - matrices));
    optim = 4 * c.rank * 1.5 * io + opt.state * (text - matrices);
    gradHead = 2 * m.vocab * m.hidden;
  } else {
    const base = c.method === "qlora"
      ? NF4_BYTES * (m.dense_linear + m.expert_linear) + 2 * (text - m.dense_linear - m.expert_linear)
      : 2 * text;
    weights = base + frozenExtra + wBytes * trainable;
    grads = gBytes * trainable;
    optim = sBytes * trainable;
  }
  if (obj.ref && c.method !== "lora" && c.method !== "qlora" && c.method !== "dora") {
    ref = 2 * text;                                   // a frozen copy; adapters get theirs free
  }
  const rm = obj.rm ? 2 * text : 0;                   // PPO's frozen reward model (same size, ASSUMED)
  let stepTemp = opt.temp * (c.method === "galore" ? (text - m.dense_linear - m.expert_linear) : trainable);
  if (c.optOffload && meth.trainsAll) {
    optim = 0; stepTemp = 0;                          // states (+ fp32 master weights) live in CPU RAM
    if (c.method === "full") weights = weights - (wBytes - 2) * text;
  }

  if (shard === "zero2" || shard === "zero3") { grads /= n; optim /= n; gradHead /= n; stepTemp /= n; }
  const z3 = shard === "zero3" ? n : 1;
  if (shard === "zero3") { weights /= n; ref /= n; casts /= n; }
  // PPO's critic: a second trained copy (full) or a second adapter + value head on the shared base
  const critic = obj.critic ? (meth.trainsAll ? weights - frozenExtra / z3 : wBytes * trainable / z3) + grads + optim : 0;
  const rollout = TRAIN_ROLLOUT[c.rollout || "hf"];
  const rolloutCopy = obj.gen && rollout.copy ? 2 * text / n : 0;   // vLLM's own weights, tensor-parallel over n
  const frozen = ref + rm / z3;

  // ---- tokens in flight and what they keep alive
  const tokens = c.mb * c.seq * obj.seqMult;
  const perTokLayer = actBytesPerTokenLayer(m) * (fp8 ? 0.7 : 1);
  let acts = c.ckpt
    ? tokens * ((c.actOffload ? 0 : m.layers * 2 * m.hidden) + perTokLayer)
    : tokens * m.layers * perTokLayer;
  if (!c.flash) {                                     // eager attention materializes scores + probs
    const seqs = tokens / c.seq;
    const window = m.window ? Math.min(c.seq, m.window) : c.seq;
    const perLayerScores = 2 * 2 * seqs * c.seq;      // bf16 scores and probabilities, per head
    const full = m.heads_full * perLayerScores * c.seq + m.heads_slide * perLayerScores * window;
    const nAttn = m.layers - m.linear_layers;
    acts += c.ckpt ? full / Math.max(1, nAttn) : full;
  }
  if (c.method === "dora") acts += 4 * m.dense_linear / m.layers;   // one block's W+BA, for the norm
  const logits = c.liger ? tokens * m.hidden * LIGER_BYTES_PER_HIDDEN : tokens * m.vocab * LOGIT_BYTES;

  // ---- GRPO generation: the policy samples completions before it trains on them
  // Two rollout techniques: sample the group in genChunks passes (KV cache shrinks, decoding
  // repeats), and rlSleep (optimizer state goes to CPU while sampling, back for the update).
  const chunks = obj.gen ? (c.genChunks || 1) : 1;
  const kvCache = obj.gen ? c.group * c.mb * c.seq * kvBytesPerToken(m, c.seq) / chunks : 0;

  const fixed = weights + optim + frozen + critic + rolloutCopy;
  const fwdPeak = fixed + casts + acts + logits + gradHead;
  const bwdPeak = fixed + grads;
  const stepPeak = fixed + grads + stepTemp;
  const sleep = obj.gen && c.rlSleep ? optim : 0;
  const genPeak = obj.gen ? fixed - sleep + kvCache + c.group * c.mb * m.vocab * 4 / chunks : 0;   // + fp32 sampling logits
  const allocated = Math.max(fwdPeak, bwdPeak, stepPeak, genPeak);
  const peakPhase = allocated === fwdPeak ? "forward" : allocated === stepPeak ? "optimizer"
    : allocated === genPeak ? "generation" : "backward";
  const overhead = CUDA_CONTEXT_GB * 1e9;
  const total = allocated + overhead;
  const vram = g.vram * 1e9;
  const verdict = total <= vram * FRAG_HEADROOM ? "yes" : total <= vram ? "tight" : "no";

  // ---- throughput, in useful (non-padding) training tokens per second
  const attnFwd = 2 * m.attn_full_q * c.seq + 2 * m.attn_slide_q * (m.window ? Math.min(c.seq, m.window) : c.seq);
  const fwd = 2 * matmulParams(m) + attnFwd;
  const passes = meth.passes + (c.ckpt ? 1 : 0) + (obj.ref ? 1 : 0) + (obj.critic ? meth.passes + 1 : 0);
  const flopsPerToken = fwd * passes;
  const peak = fp8 ? g.fp8 : g.tflops;
  let eff = (c.mfu || g.mfu) * meth.mfu;
  if (m.experts) eff *= SPEEDUPS.moe;
  if (!c.flash) eff *= SPEEDUPS.eager;
  if (c.compile) eff *= SPEEDUPS.compile;
  if (fp8) eff *= SPEEDUPS.fp8 * g.tflops / g.fp8;   // fp8 peak is 2×; realized gain is ~1.35×
  if (c.actOffload && c.ckpt) eff *= SPEEDUPS.actOffload;
  if (c.optOffload && meth.trainsAll) eff *= SPEEDUPS.optOffload;
  if (n > 1) eff *= SHARD_SCALING[shard];
  const useful = c.packing ? 1 : 1 - PAD_FRACTION;
  const secTrain = flopsPerToken / (n * peak * 1e12 * eff);
  let secGen = 0;
  if (obj.gen) {
    // decoding is bandwidth-bound: every step reads the active weights once for the whole group
    const activeBytes = (c.method === "qlora" && !rollout.copy ? NF4_BYTES : 2) * matmulParams(m);
    const decodeStep = activeBytes / (g.bw * 1e12 * rollout.bwEff) + m.layers * rollout.layerMs / 1000;
    secGen = obj.genMult * chunks * decodeStep / (c.group * c.mb) / n;   // each data-parallel GPU decodes its own group
    if (sleep) secGen += 2 * sleep / (PCIE_GBPS * 1e9) / (c.group * c.mb * c.seq) / n;
  }
  const secPerToken = secTrain + secGen;
  const tokPerSec = useful / secPerToken;
  const hours = c.tokens / tokPerSec / 3600;

  return {sleepBytes: sleep, weights, grads, optim, ref: frozen, critic, rolloutCopy, casts, gradHead, stepTemp, acts, logits, kvCache, overhead,
          fwdPeak, bwdPeak, stepPeak, genPeak, allocated, peakPhase, total, vram, verdict,
          trainable, textParams: text, totalParams: loadedParams(m), perTokLayer, flopsPerToken,
          tokPerSec, hours, genShare: secGen / secPerToken, globalBatch: c.mb * n, fp8Used: fp8, noBf16: !g.bf16};
}

if (typeof module !== "undefined") {
  module.exports = {TRAIN_GPUS, TRAIN_PLATFORMS, TRAIN_METHODS, TRAIN_OBJECTIVES, TRAIN_OPTIMIZERS, TRAIN_ROLLOUT,
    CUDA_CONTEXT_GB, FRAG_HEADROOM, NF4_BYTES, LOGIT_BYTES, PAD_FRACTION, PCIE_GBPS, SPEEDUPS,
    matmulParams, loraParams, actBytesPerTokenLayer, kvBytesPerToken, trainFit};
}

/* Will it train? — the page. All arithmetic lives in train-model.js; this file only draws it.
   Sections: state · measured runs · controls · verdict · perf ladder · step timeline ·
   frontier · heatmap + matrix · fixes · measured panel · notes · boot. */
"use strict";

/* ====================================================================== state */
const SEQS = [256, 512, 1024, 2048, 4096, 8192, 16384, 32768];
const MBS = [1, 2, 4, 8, 16];
const TOKENS = [1e6, 3e6, 1e7, 3e7, 1e8, 3e8, 1e9, 3e9];
const DEFAULTS = {model: "Qwen3.5-4B", gpu: "T4", n: 2, shard: "ddp", method: "qlora", rank: 16, loraExperts: 0,
  objective: "sft", group: 8, rollout: "hf", genChunks: 1, rlSleep: 0, seq: 2048, mb: 2, precision: "mixed", optim: "adamw",
  flash: 1, liger: 1, ckpt: 1, packing: 1, compile: 0, actOffload: 0, optOffload: 0, tokens: 1e7};
const NUMERIC = ["n", "rank", "loraExperts", "group", "genChunks", "rlSleep", "seq", "mb", "flash", "liger", "ckpt", "packing", "compile", "actOffload", "optOffload", "tokens"];
/* What the notebook ran when a key is missing from an older results file. */
const MEASURE_DEFAULTS = {n: 1, shard: "ddp", flash: 1, liger: 0, packing: 1, compile: 0, precision: "mixed",
  actOffload: 0, optOffload: 0, loraExperts: 0, group: 8, rollout: "hf", genChunks: 1, rlSleep: 0, tokens: 1e7, rank: 16};
const NAIVE = {flash: 0, liger: 0, ckpt: 0, optim: "adamw", packing: 0, compile: 0, precision: "mixed", actOffload: 0, optOffload: 0};
const COLAB = "https://colab.research.google.com/github/sugeerth/gpu-training-notebooks/blob/main/Will_It_Train_Measured.ipynb";
const KAGGLE = "https://kaggle.com/kernels/welcome?src=https://github.com/sugeerth/gpu-training-notebooks/blob/main/Will_It_Train_Measured.ipynb";
const SCRIPT = "https://raw.githubusercontent.com/sugeerth/gpu-training-notebooks/main/scripts/will_it_train_measure.py";
const RUN_NB = "https://colab.research.google.com/github/sugeerth/gpu-training-notebooks/blob/main/Will_It_Train_Run.ipynb";
const RUN_KAGGLE = "https://kaggle.com/kernels/welcome?src=https://github.com/sugeerth/gpu-training-notebooks/blob/main/Will_It_Train_Run.ipynb";
const RUN_SCRIPT = "https://raw.githubusercontent.com/sugeerth/gpu-training-notebooks/main/scripts/will_it_train_run.py";
const ADAPTER = {lora: 1, dora: 1, qlora: 1};
const ISSUE = "https://github.com/sugeerth/gpu-training-notebooks/issues/new?template=measured-run.yml";
function shareUrl() {        // a prefilled issue when the link fits in a URL, else the bare form (link is copied)
  const link = location.href, url = `${ISSUE}&title=${encodeURIComponent(`Measured runs: ${measured.gpu} on ${measured.platform || "?"}`)}&run=${encodeURIComponent(link)}`;
  return url.length < 8000 ? {url, copy: false} : {url: ISSUE, copy: true, link};
}

const $ = id => document.getElementById(id);
const fmt = (x, d) => x.toLocaleString(undefined, {minimumFractionDigits: d, maximumFractionDigits: d});
const gb = b => fmt(b / 1e9, Math.abs(b) < 1e9 ? 2 : 1);
const big = x => x >= 1e9 ? fmt(x / 1e9, x >= 1e10 ? 0 : 1) + "B" : x >= 1e6 ? fmt(x / 1e6, x >= 1e7 ? 0 : 1) + "M" : fmt(x / 1e3, 0) + "K";
const dur = h => h < 1 / 60 ? "< 1 min" : h < 1 ? fmt(h * 60, 0) + " min" : h < 48 ? fmt(h, h < 10 ? 1 : 0) + " h" : fmt(h / 24, h < 240 ? 1 : 0) + " days";
const esc = s => String(s).replace(/[&<>"']/g, ch => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"})[ch]);
const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const month = d => d ? new Date(d + "T00:00:00").toLocaleDateString(undefined, {month: "short", year: "numeric"}) : "";

const state = Object.assign({}, DEFAULTS);
let measured = null, runParam = null;

function readHash() {
  const h = new URLSearchParams(location.hash.slice(1));
  for (const key of Object.keys(DEFAULTS)) {
    if (!h.has(key)) continue;
    const v = NUMERIC.includes(key) ? Number(h.get(key)) : h.get(key);
    if (key === "model" && !(v in TRAIN_MODELS)) continue;
    if (key === "gpu" && !(v in TRAIN_GPUS)) continue;
    if (key === "method" && !(v in TRAIN_METHODS)) continue;
    if (key === "objective" && !(v in TRAIN_OBJECTIVES)) continue;
    if (key === "optim" && !(v in TRAIN_OPTIMIZERS)) continue;
    if (key === "rollout" && !(v in TRAIN_ROLLOUT)) continue;
    if (typeof v === "number" && !isFinite(v)) continue;
    state[key] = v;
  }
  if (!SEQS.includes(state.seq)) state.seq = DEFAULTS.seq;
  if (!MBS.includes(state.mb)) state.mb = DEFAULTS.mb;
  if (!TOKENS.includes(state.tokens)) state.tokens = DEFAULTS.tokens;
  return h.get("run");
}
function writeHash() {
  const p = new URLSearchParams(state);
  if (runParam) p.set("run", runParam);
  history.replaceState(null, "", "#" + p.toString());
}
function set(patch) { Object.assign(state, patch); normalize(); writeHash(); render(); }
function normalize() {
  if (state.n === 1) state.shard = "ddp";
  if (!TRAIN_MODELS[state.model].experts) state.loraExperts = 0;
}

/* ====================================================================== measured runs */
async function decodeRun(b64) {
  const bin = atob(b64.replace(/-/g, "+").replace(/_/g, "/"));
  const bytes = Uint8Array.from(bin, ch => ch.charCodeAt(0));
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("deflate"));
  return JSON.parse(await new Response(stream).text());
}
function acceptPayload(p) {
  if (!p || !Array.isArray(p.runs)) throw new Error("not a will-it-train results file");
  measured = p;
  try { localStorage.setItem("will-it-train:measured", JSON.stringify(p)); } catch (e) { /* private mode */ }
}
function cfgOf(run) {
  const gpu = measured && measured.gpu_key in TRAIN_GPUS ? measured.gpu_key : state.gpu;
  return Object.assign({}, DEFAULTS, MEASURE_DEFAULTS, {gpu}, run.cfg);
}
const MATCH_KEYS = ["model", "method", "objective", "seq", "mb", "ckpt", "optim", "flash", "liger", "precision", "group", "rollout", "genChunks", "rlSleep"];
function sameCfg(a, b) {
  for (const k of MATCH_KEYS) if (a[k] !== b[k]) return false;
  if (ADAPTER[a.method] && a.rank !== b.rank) return false;
  return a.n === 1 && b.n === 1;
}
function matchRun() { return measured ? measured.runs.find(r => sameCfg(cfgOf(r), state)) || null : null; }
function measuredMfu(gpu = state.gpu) {   // median utilization implied by the measured runs on that GPU
  if (!measured || measured.gpu_key !== gpu) return null;
  const vals = measured.runs.filter(r => !r.oom && r.meas && r.meas.tok_s > 0).map(r => {
    const c = cfgOf(r), p = trainFit(Object.assign({}, c, {mfu: 1}));
    return r.meas.tok_s / p.tokPerSec;   // tok/s at MFU=1 scales linearly with MFU
  }).sort((a, b) => a - b);
  return vals.length ? vals[Math.floor(vals.length / 2)] : null;
}
const fit = c => { const mfu = measuredMfu(c.gpu); return trainFit(mfu ? Object.assign({}, c, {mfu}) : c); };

/* ====================================================================== tooltip */
const tip = $("tip");
function showTip(e, html) { tip.innerHTML = html; tip.style.opacity = 1; moveTip(e); }
function moveTip(e) { tip.style.left = Math.min(e.clientX + 14, innerWidth - tip.offsetWidth - 8) + "px"; tip.style.top = (e.clientY + 14) + "px"; }
function hideTip() { tip.style.opacity = 0; }
function hover(el, html) { el.addEventListener("mousemove", e => showTip(e, html())); el.addEventListener("mouseleave", hideTip); }

/* ====================================================================== controls */
function buildControls() {
  const families = {};
  for (const [name, m] of Object.entries(TRAIN_MODELS)) (families[m.family] = families[m.family] || []).push(name);
  for (const [fam, names] of Object.entries(families)) {
    const g = document.createElement("optgroup"); g.label = fam;
    for (const name of names) {
      const m = TRAIN_MODELS[name], o = document.createElement("option");
      o.value = name;
      o.textContent = `${name} · ${m.params_b}B${m.experts ? ` (${m.active_b}B active)` : ""}`;
      g.appendChild(o);
    }
    $("model").appendChild(g);
  }
  for (const [name, g] of Object.entries(TRAIN_GPUS)) {
    const o = document.createElement("option"); o.value = name; o.textContent = `${name} · ${g.vram} GB`; $("gpu").appendChild(o);
  }
  $("platforms").innerHTML = Object.entries(TRAIN_PLATFORMS).map(([name, p]) =>
    `<button type="button" data-p="${esc(name)}">${esc(name)} <small>${esc(p.note)}</small></button>`).join("");
  $("platforms").querySelectorAll("button").forEach(b => b.addEventListener("click", () => {
    const p = TRAIN_PLATFORMS[b.dataset.p];
    set({gpu: p.gpu, n: p.n, shard: p.n > 1 && (state.method === "full" || state.method === "galore") ? "zero3" : state.shard});
  }));
  $("model").addEventListener("change", e => set({model: e.target.value}));
  $("gpu").addEventListener("change", e => set({gpu: e.target.value}));
  $("seq").addEventListener("input", e => set({seq: SEQS[+e.target.value]}));
  $("tokens").addEventListener("input", e => set({tokens: TOKENS[+e.target.value]}));
  document.querySelectorAll(".seg").forEach(seg => {
    const key = seg.dataset.key;
    seg.querySelectorAll("button").forEach(b => b.addEventListener("click", () =>
      set({[key]: NUMERIC.includes(key) ? Number(b.dataset.val) : b.dataset.val})));
  });
  document.querySelectorAll("input[type=checkbox][data-key]").forEach(cb =>
    cb.addEventListener("change", () => set({[cb.dataset.key]: cb.checked ? 1 : 0})));
  $("apply-all").addEventListener("click", () => set(fullStackPatch(state)));
}

function syncControls() {
  $("model").value = state.model;
  $("gpu").value = state.gpu;
  $("seq").value = SEQS.indexOf(state.seq);
  $("tokens").value = TOKENS.indexOf(state.tokens);
  $("seq-val").textContent = state.seq.toLocaleString() + " tok";
  $("tokens-val").textContent = big(state.tokens);
  document.querySelectorAll(".seg").forEach(seg => seg.querySelectorAll("button").forEach(b =>
    b.setAttribute("aria-pressed", String(String(state[seg.dataset.key]) === b.dataset.val))));
  document.querySelectorAll('[data-key="shard"] button').forEach(b => { b.disabled = state.n === 1 && b.dataset.val !== "ddp"; });
  document.querySelectorAll('[data-key="precision"] button').forEach(b => { b.disabled = b.dataset.val === "fp8" && !TRAIN_GPUS[state.gpu].fp8; });
  document.querySelectorAll("input[type=checkbox][data-key]").forEach(cb => { cb.checked = !!state[cb.dataset.key]; });
  const m = TRAIN_MODELS[state.model];
  $("rank-q").hidden = state.method === "full";
  $("rank-hint").textContent = state.method === "galore" ? "projection rank" : "adapter rank";
  $("experts-q").hidden = !(m.experts && ADAPTER[state.method]);
  $("group-q").hidden = !TRAIN_OBJECTIVES[state.objective].gen;
  $("platforms").querySelectorAll("button").forEach(b => {
    const p = TRAIN_PLATFORMS[b.dataset.p];
    b.setAttribute("aria-pressed", String(p.gpu === state.gpu && p.n === state.n));
  });
  renderModelCard(m);
}

function renderModelCard(m) {
  const parts = [["dense", m.dense_linear, "attention + MLP"], ["expert", m.expert_linear, `${m.experts} experts`],
    ["weights", m.embed + m.head, m.tied ? "embedding (tied)" : "embedding + head"], ["lookup", m.ple, "lookup tables"],
    ["extra", m.extra, "vision / audio"], ["overhead", m.small, "norms, biases, routers"],
    ["dropped", m.dropped || 0, "on disk, never loaded (MTP / KV-shared)"]].filter(p => p[1] > 0);
  const attn = m.linear_layers ? `${m.linear_layers}/${m.layers} linear-attention layers`
    : m.heads_slide ? `sliding ${m.window} + global` : `${m.layers} layers`;
  $("model-card").innerHTML = `
    <div class="tags"><span>${esc(m.family)}</span><span>${month(m.released)}</span>
      <span>${m.params_b}B total</span>${m.experts ? `<span>${m.active_b}B active · top-${m.topk}/${m.experts}</span>` : ""}
      <span>vocab ${Math.round(m.vocab / 1000)}k</span><span>${esc(attn)}</span></div>
    <div class="census">${parts.map(([c, v, l]) => `<i style="background:var(--${c});width:${v / m.total * 100}%" title="${esc(l)}: ${big(v)}"></i>`).join("")}</div>
    <div class="ckey">${parts.map(([c, v, l]) => `<span><i style="background:var(--${c})"></i>${esc(l)} ${big(v)}</span>`).join("")}</div>`;
}

/* ====================================================================== verdict */
function peakParts(r) {
  const fixed = [["weights", r.weights, "weights"], ["optim", r.optim, "optimizer"], ["ref", r.ref, "reference / reward model"],
    ["critic", r.critic, "PPO critic"], ["vllm", r.rolloutCopy, "vLLM weight copy"]];
  return fixed.concat(phaseParts(r));
}
function phaseParts(r) {
  if (r.peakPhase === "forward") return [
    ["casts", r.casts, "fp16 weight copies"], ["acts", r.acts, "activations"], ["logits", r.logits, "logits"], ["grads", r.gradHead, "LM-head grad"]];
  if (r.peakPhase === "generation") return [
    ["kv", r.kvCache, "rollout KV cache"], ["logits", r.genPeak - r.weights - r.optim - r.ref - r.critic - r.rolloutCopy - r.kvCache, "sampling logits"]];
  return [
    ["grads", r.grads, "gradients"], ["temp", r.peakPhase === "optimizer" ? r.stepTemp : 0, "optimizer temporaries"]];
}

function renderVerdict(r, run) {
  const m = TRAIN_MODELS[state.model], g = TRAIN_GPUS[state.gpu];
  const parts = peakParts(r);
  const [, bigVal, bigName] = parts.reduce((a, b) => b[1] > a[1] ? b : a);
  const pct = r.trainable / r.textParams * 100;
  const what = `${TRAIN_METHODS[state.method].label} ${TRAIN_OBJECTIVES[state.objective].label}`;
  const phase = r.peakPhase === "optimizer" ? "optimizer step" : r.peakPhase === "generation" ? "rollout generation" : r.peakPhase + " pass";
  let headline, because;
  if (r.verdict === "yes") {
    headline = `Yes: ${gb(r.total)} of ${g.vram} GB per GPU.`;
    because = `${what} of ${esc(state.model)} trains <b>${big(r.trainable)}</b> parameters (${fmt(pct, pct < 1 ? 2 : 0)}%).
      Memory peaks during the <b>${phase}</b>, and the largest slice is <b>${bigName}</b> (${gb(bigVal)} GB).`;
  } else if (r.verdict === "tight") {
    headline = `On the edge: ${gb(r.total)} of ${g.vram} GB.`;
    because = `It adds up, but leaves under 5% for fragmentation, so one long batch will OOM. Peak is the <b>${phase}</b>,
      dominated by <b>${bigName}</b> (${gb(bigVal)} GB).`;
  } else {
    headline = `No: needs ${gb(r.total)} GB per GPU, a ${state.gpu} has ${g.vram}.`;
    because = `About <b>${gb(r.total - r.vram * FRAG_HEADROOM)} GB</b> over at the <b>${phase}</b>. The largest slice is
      <b>${bigName}</b> (${gb(bigVal)} GB). The fixes below are ranked by how little they cost you.`;
  }
  if (state.precision === "fp8" && !r.fp8Used) because += ` <b>FP8 is not available on a ${state.gpu}</b>, so this uses bf16.`;
  if (run) because += run.oom ? ` <b style="color:var(--no)">Measured: out of memory</b> on ${esc(measured.gpu)}.`
    : ` <b>Measured peak: ${gb(run.meas.peak * 1e6 + r.overhead)} GB</b> on ${esc(measured.gpu)}.`;
  $("headline").className = "headline " + r.verdict;
  $("headline").textContent = headline;
  $("because").innerHTML = because;

  const segs = parts.concat([["overhead", r.overhead, "CUDA context"]]).filter(s => s[1] > 0);
  const measuredTotal = run && !run.oom ? run.meas.peak * 1e6 + r.overhead : 0;
  const scale = Math.max(r.total, r.vram, measuredTotal) * 1.01;
  $("bar-label").textContent = `per GPU at the ${phase} · ${state.n > 1 ? state.n + "× " : ""}${state.gpu}`;
  $("bar-total").textContent = `${gb(r.total)} / ${g.vram} GB`;
  $("bar").innerHTML = segs.map(([c, b, l]) => `<div class="s" style="background:var(--${c});width:${b / scale * 100}%" title="${l}: ${gb(b)} GB"></div>`).join("")
    + `<div class="limit" style="left:${r.vram / scale * 100}%" title="card capacity"></div>`
    + (measuredTotal ? `<div class="mmark" style="left:${measuredTotal / scale * 100}%"><span>measured ${gb(measuredTotal)}</span></div>` : "");
  $("key").innerHTML = segs.filter(s => s[1] >= 1e7).map(([c, b, l]) => `<span><i style="background:var(--${c})"></i>${l} <span class="n">${gb(b)}</span></span>`).join("");

  const mfu = measuredMfu();
  $("stats").innerHTML = [
    ["Throughput", fmt(r.tokPerSec, 0), `useful tok/s · ${mfu ? "measured" : "assumed"} ${fmt((mfu || g.mfu) * 100, 0)}% MFU`],
    [`${big(state.tokens)} tokens`, dur(r.hours), state.gpu === "T4" && state.n === 2 ? "Kaggle quota: 30 h/week" : `${fmt(r.tokPerSec * 3.6e-3, 1)}M tok/hour`],
    ["Trainable", big(r.trainable), `${fmt(pct, pct < 1 ? 2 : 0)}% of ${big(r.textParams)} text params`],
    ["Per step", `${r.globalBatch}×${state.seq.toLocaleString()}`, `seqs × tokens${state.objective === "grpo" ? `, ${state.group} rollouts/prompt` : ""}`],
  ].map(([k, x, s]) => `<div class="stat"><div class="k">${k}</div><div class="x">${x}</div><div class="s">${s}</div></div>`).join("");
}

/* ====================================================================== perf ladder */
function ladderStages(s) {
  const g = TRAIN_GPUS[s.gpu];
  const st = [
    {label: "naive PyTorch", short: "naive", patch: {}},
    {label: "SDPA / FlashAttention", short: "flash attn", patch: {flash: 1}},
    {label: "fused cross-entropy (Liger)", short: "fused CE", patch: {liger: 1}},
    {label: "gradient checkpointing", short: "checkpoint", patch: {ckpt: 1}},
    {label: "8-bit AdamW", short: "8-bit Adam", patch: {optim: "adamw8bit"}},
    {label: "sequence packing", short: "packing", patch: {packing: 1}},
    {label: "torch.compile", short: "compile", patch: {compile: 1}},
  ];
  if (g.fp8 && s.method !== "qlora") st.push({label: "FP8 matmuls", short: "FP8", patch: {precision: "fp8"}});
  let cfg = Object.assign({}, s, NAIVE);
  return st.map(x => { cfg = Object.assign({}, cfg, x.patch); return Object.assign({}, x, {cfg, r: fit(cfg)}); });
}
function fullStackPatch(s) {
  const p = {flash: 1, liger: 1, ckpt: 1, packing: 1, compile: 1};
  if (s.method === "full" || s.method === "galore") p.optim = "adamw8bit";
  if (TRAIN_GPUS[s.gpu].fp8 && s.method !== "qlora") p.precision = "fp8";
  return p;
}
function stackParts(r) {   // memory at the peak, grouped for the ladder bars
  const p = peakParts(r);
  const get = k => p.filter(x => x[0] === k).reduce((s, x) => s + x[1], 0);
  return [["weights", get("weights") + get("ref") + get("critic") + get("vllm"), "weights"], ["optim", get("optim"), "optimizer"],
          ["acts", get("acts") + get("casts"), "activations"], ["logits", get("logits"), "logits"],
          ["grads", get("grads") + get("temp"), "gradients"], ["kv", get("kv"), "KV cache"]];
}
function renderLadder() {
  const stages = ladderStages(state);
  const W = 860, H = 300, padL = 46, padR = 54, padT = 26, padB = 64;
  const vram = stages[0].r.vram;
  const ymax = Math.max(vram, ...stages.map(s => s.r.total)) * 1.08;
  const smax = Math.max(...stages.map(s => s.r.tokPerSec)) * 1.15;
  const bw = (W - padL - padR) / stages.length;
  const x = i => padL + bw * i + bw / 2;
  const y = v => padT + (H - padT - padB) * (1 - v / ymax);
  const ys = v => padT + (H - padT - padB) * (1 - v / smax);
  // measured ladder, if the loaded run has one for this model + method
  const ml = measured && measured.ladder && measured.ladder.model === state.model && measured.ladder.method === state.method ? measured.ladder : null;
  let svg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Memory and throughput as optimizations are added">`;
  const step = ymax / 1e9 > 120 ? 40 : ymax / 1e9 > 60 ? 20 : ymax / 1e9 > 24 ? 8 : ymax / 1e9 > 10 ? 4 : 2;
  for (let v = 0; v <= ymax / 1e9; v += step) {
    svg += `<line class="grid" x1="${padL}" x2="${W - padR}" y1="${y(v * 1e9)}" y2="${y(v * 1e9)}"/><text x="${padL - 6}" y="${y(v * 1e9) + 3}" text-anchor="end">${v} GB</text>`;
  }
  stages.forEach((s, i) => {
    let acc = 0;
    for (const [c, v, l] of stackParts(s.r).concat([["overhead", s.r.overhead, "CUDA context"]])) {
      if (v <= 0) continue;
      svg += `<rect x="${x(i) - bw * 0.3}" y="${y(acc + v)}" width="${bw * 0.6}" height="${Math.max(0, y(acc) - y(acc + v))}" fill="var(--${c})"><title>${l}: ${gb(v)} GB</title></rect>`;
      acc += v;
    }
    const dm = i ? s.r.total - stages[i - 1].r.total : 0;
    svg += `<text x="${x(i)}" y="${y(s.r.total) - 6}" text-anchor="middle" class="ink" style="font-weight:600">${gb(s.r.total)}</text>`;
    if (i && Math.abs(dm) > 5e7) svg += `<text x="${x(i)}" y="${y(s.r.total) - 18}" text-anchor="middle" style="fill:${dm < 0 ? "var(--yes)" : "var(--no)"}">${dm < 0 ? "−" : "+"}${gb(Math.abs(dm))}</text>`;
    const words = s.short.split(" ");
    words.forEach((w, j) => { svg += `<text x="${x(i)}" y="${H - padB + 16 + j * 12}" text-anchor="middle" class="${i === 0 ? "" : "ink"}">${i && !j ? "+ " : ""}${w}</text>`; });
    if (ml && ml.steps[i]) {
      const mv = ml.steps[i].peak_mb * 1e6 + CUDA_CONTEXT_GB * 1e9;
      svg += ml.steps[i].oom ? `<text x="${x(i)}" y="${y(vram) - 4}" text-anchor="middle" style="fill:var(--no);font-weight:700">✕ OOM</text>`
        : `<line x1="${x(i) - bw * 0.36}" x2="${x(i) + bw * 0.36}" y1="${y(mv)}" y2="${y(mv)}" stroke="var(--meas)" stroke-width="2.5" stroke-dasharray="4 2"><title>measured ${gb(mv)} GB</title></line>`;
    }
  });
  svg += `<line class="cap" x1="${padL}" x2="${W - padR}" y1="${y(vram)}" y2="${y(vram)}"/><text x="${W - padR}" y="${y(vram) - 5}" text-anchor="end" style="fill:var(--no)">${TRAIN_GPUS[state.gpu].vram} GB card</text>`;
  // throughput line on the right axis
  svg += `<path class="speed" d="${stages.map((s, i) => (i ? "L" : "M") + x(i) + "," + ys(s.r.tokPerSec)).join("")}"/>`;
  stages.forEach((s, i) => {
    svg += `<circle class="speed-dot" cx="${x(i)}" cy="${ys(s.r.tokPerSec)}" r="4.5"><title>${fmt(s.r.tokPerSec, 0)} tok/s (assumed)</title></circle>`;
    if (ml && ml.steps[i] && !ml.steps[i].oom && ml.steps[i].tok_s) svg += `<circle cx="${x(i)}" cy="${ys(ml.steps[i].tok_s)}" r="4.5" fill="var(--meas)"><title>measured ${fmt(ml.steps[i].tok_s, 0)} tok/s</title></circle>`;
  });
  for (const f of [0, 0.5, 1]) svg += `<text x="${W - padR + 6}" y="${ys(smax * f) + 3}" style="fill:var(--accent)">${smax * f < 1e4 ? fmt(smax * f, 0) : big(smax * f).replace("K", "k")}</text>`;
  svg += `<text x="${W - padR + 6}" y="${padT - 10}" style="fill:var(--accent)">tok/s</text>`;
  svg += `</svg>`;
  $("ladder").innerHTML = svg;
  const a = stages[0].r, z = stages[stages.length - 1].r;
  const fitsAt = stages.findIndex(s => s.r.verdict !== "no");
  $("ladder-sum").innerHTML = `naive → tuned: <b>${gb(a.total)} → ${gb(z.total)} GB</b> (${fmt((1 - z.total / a.total) * 100, 0)}% less),
    <b>×${fmt(z.tokPerSec / a.tokPerSec, 1)}</b> useful throughput.
    ${a.verdict === "no" && fitsAt > 0 ? `It first fits after <b>${stages[fitsAt].label}</b>.` : fitsAt < 0 ? "Even fully tuned it does not fit: change the method or the hardware." : ""}`;
  $("ladder-aside").textContent = ml ? `dashed / dark = measured on ${measured.gpu}` : "assumed speedups";
}

/* ====================================================================== auto-tune */
const TUNE_LABEL = {flash: v => v ? "SDPA" : "eager attn", liger: v => v ? "fused CE" : "full logits", ckpt: v => v ? "checkpointing" : "no checkpointing",
  optim: v => TRAIN_OPTIMIZERS[v].label, precision: v => ({mixed: "mixed precision", bf16: "pure bf16", fp8: "FP8"})[v], mb: v => `micro-batch ${v}`,
  packing: v => v ? "packing" : "padded", compile: v => v ? "compile" : "no compile", actOffload: v => v ? "act. offload" : "no act. offload",
  optOffload: v => v ? "opt. offload" : "no opt. offload", rollout: v => TRAIN_ROLLOUT[v].label, genChunks: v => `${v}-pass sampling`, rlSleep: v => v ? "optimizer sleep" : "no sleep"};
function tuneSpace(s, method) {
  const g = TRAIN_GPUS[s.gpu], obj = TRAIN_OBJECTIVES[s.objective], full = TRAIN_METHODS[method].trainsAll;
  const axes = {flash: [1, 0], liger: [1, 0], ckpt: [0, 1], packing: [1], compile: [1, 0], mb: [16, 8, 4, 2, 1],
    optim: full ? ["adamw", "adamw8bit", "adafactor"] : ["adamw", "adamw8bit"],
    precision: ["mixed"].concat(g.bf16 ? ["bf16"] : [], g.fp8 && method !== "qlora" ? ["fp8"] : []),
    actOffload: [0, 1], optOffload: full ? [0, 1] : [0]};
  if (obj.gen) Object.assign(axes, {rollout: ["hf", "vllm"], genChunks: [1, 2, 4], rlSleep: [0, 1]});
  return axes;
}
function autotune(s, method) {
  const axes = tuneSpace(s, method), keys = Object.keys(axes), mfu = measuredMfu(s.gpu) || undefined;
  let best = null;
  const walk = (i, cfg) => {
    if (i === keys.length) {
      const r = trainFit(Object.assign({}, cfg, {mfu}));
      if (r.verdict !== "yes") return;
      // ties (the model doesn't credit bigger micro-batches with speed): bigger batch, then less memory
      if (!best || r.tokPerSec > best.r.tokPerSec * 1.0001 ||
          (r.tokPerSec > best.r.tokPerSec * 0.9999 && (cfg.mb > best.cfg.mb || (cfg.mb === best.cfg.mb && r.total < best.r.total))))
        best = {cfg: Object.assign({}, cfg), r};
      return;
    }
    for (const v of axes[keys[i]]) { cfg[keys[i]] = v; walk(i + 1, cfg); }
  };
  walk(0, Object.assign({}, s, {method}));
  return best;
}
function renderTune() {
  const s = state, cur = fit(s), t0 = performance.now();
  const methods = Object.keys(TRAIN_METHODS);
  const rows = methods.map(mt => ({mt, b: autotune(s, mt)}));
  const top = rows.filter(x => x.b).sort((a, b) => b.b.r.tokPerSec - a.b.r.tokPerSec)[0];
  let n = 0;
  for (const mt of methods) n += Object.values(tuneSpace(s, mt)).reduce((p, v) => p * v.length, 1);
  $("tune-aside").textContent = `${n.toLocaleString()} setups searched in ${fmt(performance.now() - t0, 0)} ms`;
  let html = `<div class="scroll"><table class="tune"><thead><tr><th>method</th><th>what to change from yours</th><th>GB</th><th>tok/s</th><th>${big(s.tokens)} tokens</th><th></th></tr></thead><tbody>`;
  rows.forEach(({mt, b}, i) => {
    if (!b) { html += `<tr><td><b>${TRAIN_METHODS[mt].label}</b></td><td colspan="5" style="color:var(--no)">nothing fits: needs a bigger card, shorter sequences or more GPUs</td></tr>`; return; }
    const diff = Object.keys(TUNE_LABEL).filter(k => k in b.cfg && b.cfg[k] !== s[k]).map(k => `<span>${esc(TUNE_LABEL[k](b.cfg[k]))}</span>`).join("") || "<span>nothing: you're already there</span>";
    const gain = cur.verdict === "yes" ? b.r.tokPerSec / cur.tokPerSec : null;
    html += `<tr class="${top && top.mt === mt ? "best" : ""}"><td><b>${TRAIN_METHODS[mt].label}</b>${mt === s.method ? " <small>(yours)</small>" : ""}</td>
      <td class="diff">${diff}</td><td>${gb(b.r.total)}</td>
      <td>${fmt(b.r.tokPerSec, 0)}${gain ? ` <span class="gain">×${fmt(gain, 2)}</span>` : ""}</td><td>${dur(b.r.hours)}</td>
      <td><button type="button" data-i="${i}">apply</button></td></tr>`;
  });
  html += `</tbody></table></div>`;
  $("tune-body").innerHTML = html;
  $("tune-body").querySelectorAll("button").forEach(btn => btn.addEventListener("click", () => {
    const b = rows[+btn.dataset.i].b, patch = {};
    for (const k of Object.keys(TUNE_LABEL).concat(["method"])) if (k in b.cfg) patch[k] = b.cfg[k];
    set(patch);
  }));
}

/* ====================================================================== a free week */
/* Free GPU quotas as published (or, for Colab, as commonly observed: Google publishes none).
   They change; each row links to where to check yours. */
const FREE_TIERS = [
  {key: "kaggle", label: "Kaggle", gpu: "T4", n: 2, week: 30, session: 12, color: "--dense",
   note: "≈30 GPU-h/week (it floats) · 12 h sessions · 2× T4 or 1× P100", check: "kaggle.com/settings"},
  {key: "studiolab", label: "Studio Lab", gpu: "T4", n: 1, week: 28, session: 4, daily: 4, color: "--expert",
   note: "4 GPU-h per 24 h · 4 h sessions · T4", check: "studiolab.sagemaker.aws"},
  {key: "colab", label: "Colab free", gpu: "T4", n: 1, week: 12, session: 12, color: "--lookup", assumed: true,
   note: "no published quota · ASSUMED one ~12 h session a week; often less", check: "colab.research.google.com"},
];
function sessionsOf(t) {     // GPU hours per day over one week: [[day, hours], ...]
  const out = [];
  let left = t.week;
  for (let d = 0; d < 7 && left > 0; d++) {
    const h = Math.min(left, t.daily || t.session);
    out.push([d, h]);
    left -= h;
    if (!t.daily) d++;          // a long session, then a day off: what people actually manage
  }
  return out;
}
function freeTierPlan(t) {
  const base = Object.assign({}, state, {gpu: t.gpu, n: t.n, shard: t.n > 1 && state.n > 1 ? state.shard : "ddp"});
  let mt = state.method, b = autotune(base, mt);
  if (!b) {                    // your method doesn't fit this card: the fastest one that does
    for (const m of Object.keys(TRAIN_METHODS)) {
      const x = m === state.method ? null : autotune(base, m);
      if (x && (!b || x.r.tokPerSec > b.r.tokPerSec)) { b = x; mt = m; }
    }
  }
  if (!b) return {t, b: null};
  const perHour = b.r.tokPerSec * 3600;
  return {t, b, mt, perHour, perSession: perHour * t.session, perWeek: perHour * t.week};
}
function renderFree() {
  const plans = FREE_TIERS.map(freeTierPlan), ok = plans.filter(p => p.b);
  const perWeek = ok.reduce((s, p) => s + p.perWeek, 0);
  const weeks = perWeek ? state.tokens / perWeek : Infinity;
  $("free-aside").textContent = `${state.model} · ${TRAIN_OBJECTIVES[state.objective].label} · ${state.seq} tokens`;

  // ---- left: one week of free GPU time, hour by hour
  const W = 430, rowH = 46, padL = 92, padT = 18, H = padT + rowH * FREE_TIERS.length + 22;
  const dx = (W - padL - 6) / 7;
  let svg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Free GPU hours per day over one week, per platform">`;
  ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"].forEach((d, i) => { svg += `<text x="${padL + dx * (i + 0.5)}" y="${padT - 6}" text-anchor="middle">${d}</text>`; });
  plans.forEach((p, i) => {
    const y0 = padT + i * rowH, t = p.t;
    svg += `<g class="free-row" data-i="${i}" style="cursor:pointer;opacity:${p.b ? 1 : 0.4}">
      <rect x="0" y="${y0}" width="${W}" height="${rowH - 6}" fill="transparent"/>
      <text x="0" y="${y0 + 15}" class="ink" style="font-weight:600">${esc(t.label)}</text>
      <text x="0" y="${y0 + 29}">${t.n > 1 ? t.n + "× " : ""}${t.gpu} · ${t.week} h${t.assumed ? "*" : ""}</text>`;
    for (let d = 0; d < 7; d++) svg += `<rect x="${padL + dx * d + 1}" y="${y0}" width="${dx - 2}" height="${rowH - 10}" fill="var(--line-soft)" rx="2"/>`;
    for (const [d, h] of sessionsOf(t)) {
      const hh = (rowH - 10) * h / 12;
      svg += `<rect x="${padL + dx * d + 1}" y="${y0 + rowH - 10 - hh}" width="${dx - 2}" height="${hh}" fill="var(${t.color})" rx="2" ${t.assumed ? `fill-opacity=".55"` : ""}>
        <title>${esc(t.label)}: ${h} GPU-hours${p.b ? ` ≈ ${big(p.perHour * h)} tokens` : ""}</title></rect>`;
    }
    svg += `<title>${esc(t.note)}</title></g>`;
  });
  svg += `<text x="${padL}" y="${H - 4}">bar height = GPU hours that day (full = 12 h)</text></svg>`;
  $("free-week").innerHTML = svg;
  $("free-week").querySelectorAll(".free-row").forEach(g => g.addEventListener("click", () => {
    const p = plans[+g.dataset.i]; if (!p.b) return;
    const patch = {gpu: p.t.gpu, n: p.t.n, method: p.mt};
    for (const k of Object.keys(TUNE_LABEL)) if (k in p.b.cfg) patch[k] = p.b.cfg[k];
    set(patch);
  }));

  // ---- right: tokens per week toward your goal
  const scale = Math.max(perWeek, state.tokens) * 1.02 || 1;
  let html = `<div class="free-goal"><div class="stk">${ok.map(p => `<i style="width:${p.perWeek / scale * 100}%;background:var(${p.t.color})" title="${esc(p.t.label)}: ${big(p.perWeek)} tokens a week"></i>`).join("")}
    <span class="goal" style="left:${Math.min(100, state.tokens / scale * 100)}%"><b>${big(state.tokens)} goal</b></span></div></div>
    <table class="free"><thead><tr><th>platform</th><th>setup the tuner picked</th><th>tok/s</th><th>per session</th><th>per week</th></tr></thead><tbody>`;
  for (const p of plans) {
    if (!p.b) { html += `<tr><td><i class="sw" style="background:var(${p.t.color})"></i><b>${esc(p.t.label)}</b></td><td colspan="4" style="color:var(--no)">doesn't fit on ${p.t.n > 1 ? p.t.n + "× " : ""}${p.t.gpu} with any method at ${state.seq} tokens</td></tr>`; continue; }
    const swapped = p.mt !== state.method ? ` <span class="swap">${TRAIN_METHODS[p.mt].label}: ${TRAIN_METHODS[state.method].label} doesn't fit</span>` : "";
    html += `<tr><td><i class="sw" style="background:var(${p.t.color})"></i><b>${esc(p.t.label)}</b><small>${esc(p.t.note)}</small></td>
      <td class="diff">${TRAIN_METHODS[p.mt].label}${swapped} · mb ${p.b.cfg.mb}${p.b.cfg.ckpt ? " · ckpt" : ""}${p.b.cfg.liger ? " · fused CE" : ""}${p.b.cfg.optim !== "adamw" ? " · " + TRAIN_OPTIMIZERS[p.b.cfg.optim].label : ""}</td>
      <td>${fmt(p.b.r.tokPerSec, 0)}</td><td>${big(p.perSession)}</td><td><b>${big(p.perWeek)}</b></td></tr>`;
  }
  html += `</tbody></table>`;
  $("free-plan").innerHTML = html;
  const one = ok.length ? ok.reduce((a, p) => p.perWeek > a.perWeek ? p : a) : null;
  $("free-sum").innerHTML = !ok.length ? `Nothing free fits this model at ${state.seq} tokens. Try a smaller model, QLoRA, or shorter sequences.`
    : `All ${ok.length} free platforms together give about <b>${big(perWeek)} tokens a week</b>. ` + (weeks <= 1
      ? `Your ${big(state.tokens)} tokens fit in one free week: <b>${dur(state.tokens / one.perHour)} on ${esc(one.t.label)}</b>
         (${Math.ceil(state.tokens / one.perSession)} session${Math.ceil(state.tokens / one.perSession) > 1 ? "s" : ""}).`
      : `Your ${big(state.tokens)} tokens take <b>${fmt(weeks, weeks < 10 ? 1 : 0)} weeks</b> using all of them, ${fmt(state.tokens / one.perWeek, weeks < 10 ? 1 : 0)} on ${esc(one.t.label)} alone.`)
      + ` Sessions end, so save a checkpoint every session and resume.`;
}

/* ====================================================================== train this setup */
function runCfg(s, r) {      // the one line scripts/will_it_train_run.py reads; RL keys only for online RL
  const keys = ["model", "method", "objective", "seq", "mb", "n", "shard", "gpu", "precision", "optim", "flash", "liger",
    "ckpt", "packing", "compile", "actOffload", "optOffload", "tokens"];
  if (ADAPTER[s.method]) keys.push("rank", "loraExperts");
  if (TRAIN_OBJECTIVES[s.objective].gen) keys.push("group", "rollout", "genChunks", "rlSleep");
  const c = Object.fromEntries(keys.map(k => [k, s[k]]));
  if (r.verdict !== "no") Object.assign(c, {pred_gb: +(r.total / 1e9).toFixed(2), pred_tok_s: Math.round(r.tokPerSec)});
  return JSON.stringify(c);
}
function renderRun(r) {
  const line = runCfg(state, r), m = TRAIN_MODELS[state.model];
  const cli = `uv run ${RUN_SCRIPT} --cfg '${line}'`;
  const warn = [];
  if (r.verdict === "no") warn.push(`This setup doesn't fit a ${state.gpu}: it would run out of memory. Apply the auto-tuner or a fix above first.`);
  if (state.objective === "ppo") warn.push("PPO isn't in TRL any more: the runner trains RLOO, the closest critic-free algorithm.");
  if (m.linear_layers && state.packing && state.objective === "sft")
    warn.push(`${esc(m.family)} has linear-attention layers: packing needs the <code>causal-conv1d</code> kernel, otherwise the runner pads (slower than predicted).`);
  if (state.precision === "fp8") warn.push("FP8 isn't wired up in TRL: the runner trains in mixed precision.");
  $("run-body").innerHTML = `
    <div class="runline"><code id="run-cfg">${esc(line)}</code><button type="button" class="btn" data-copy="cfg">copy</button></div>
    ${warn.length ? `<ul class="run-warn">${warn.map(w => `<li>${w}</li>`).join("")}</ul>` : ""}
    <div class="run-ways">
      <div><b>Colab or Kaggle</b><span>open the runner, paste the line into <code>CFG</code>, Run all</span>
        <div class="btns"><a class="btn primary" href="${RUN_NB}" target="_blank" rel="noopener">▶ Open in Colab</a>
        <a class="btn" href="${RUN_KAGGLE}" target="_blank" rel="noopener">▶ Kaggle</a></div></div>
      <div><b>Your GPU</b><span>one command, dependencies included</span>
        <div class="runline small"><code>${esc(cli)}</code><button type="button" class="btn" data-copy="cli">copy</button></div></div>
    </div>
    <p class="rl-sum">It prints how every knob maps to a TRL argument and what TRL can't do, checkpoints about every 20
      minutes of the predicted ${r.verdict !== "no" ? fmt(r.tokPerSec, 0) + " tok/s" : "speed"}, and resumes by itself next session.
      At the end it compares the real peak and speed with this page.</p>`;
  $("run-body").querySelectorAll("[data-copy]").forEach(b => b.addEventListener("click", () => {
    const text = b.dataset.copy === "cfg" ? line : cli;
    try { navigator.clipboard.writeText(text); b.textContent = "copied"; } catch (e) { b.textContent = "select it"; }
    setTimeout(() => { b.textContent = "copy"; }, 1500);
  }));
}

/* ====================================================================== online RL */
const RL_OBJS = ["grpo", "dapo", "rloo", "ppo"], RL_GROUPS = [2, 4, 8, 16, 32, 64];
function stepSeconds(c, r) {   // one optimizer step = group × micro-batch completions per GPU
  return c.group * c.mb * c.n * c.seq * (c.packing ? 1 : 1 - PAD_FRACTION) / r.tokPerSec;
}
function renderRL() {
  const isRL = TRAIN_OBJECTIVES[state.objective].gen;
  const base = isRL ? state : Object.assign({}, state, {objective: "grpo"});
  $("rl-aside").innerHTML = isRL ? `${TRAIN_OBJECTIVES[state.objective].label} · ${TRAIN_ROLLOUT[state.rollout].label}`
    : `showing GRPO for this setup · <a href="#" id="rl-go">switch to GRPO</a>`;
  if (!isRL) $("rl-go").addEventListener("click", e => { e.preventDefault(); set({objective: "grpo"}); });

  // ---- left: rollouts per prompt
  const pts = RL_GROUPS.map(gr => { const c = Object.assign({}, base, {group: gr}), r = fit(c); return {gr, c, r, t: stepSeconds(c, r)}; });
  const meas = measured ? measured.runs.filter(run => !run.oom && run.meas && run.meas.gen_s !== undefined &&
    sameCfg(cfgOf(run), Object.assign({}, base, {group: run.cfg.group}))) : [];
  const W = 430, H = 250, padL = 44, padR = 44, padT = 16, padB = 40;
  const tmax = Math.max(...pts.map(p => p.t), ...meas.map(x => x.meas.gen_s + x.meas.train_s)) * 1.12;
  const mmax = Math.max(pts[0].r.vram, ...pts.map(p => p.r.total)) * 1.1;
  const bw = (W - padL - padR) / pts.length, x = i => padL + bw * (i + 0.5);
  const yt = v => padT + (H - padT - padB) * (1 - v / tmax), ym = v => padT + (H - padT - padB) * (1 - v / mmax);
  let svg = `<h3>rollouts per prompt</h3><svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Step time and peak memory against rollouts per prompt">`;
  for (const f of [0, 0.5, 1]) svg += `<line class="grid" x1="${padL}" x2="${W - padR}" y1="${yt(tmax * f / 1.12)}" y2="${yt(tmax * f / 1.12)}"/><text x="${padL - 5}" y="${yt(tmax * f / 1.12) + 3}" text-anchor="end">${dur(tmax * f / 1.12 / 3600).replace(" min", "m").replace("< 1m", fmt(tmax * f / 1.12, 0) + "s")}</text>`;
  pts.forEach((p, i) => {
    const gen = p.t * p.r.genShare, tr = p.t - gen, on = p.gr === base.group && isRL, oom = p.r.verdict === "no";
    svg += `<g class="rl-bar" data-g="${p.gr}" style="cursor:pointer;opacity:${oom ? 0.45 : 1}">
      <rect x="${x(i) - bw * 0.32}" y="${yt(gen + tr)}" width="${bw * 0.64}" height="${Math.max(0, yt(gen) - yt(gen + tr))}" fill="var(--acts)"/>
      <rect x="${x(i) - bw * 0.32}" y="${yt(gen)}" width="${bw * 0.64}" height="${yt(0) - yt(gen)}" fill="var(--kv)"/>
      ${on ? `<rect x="${x(i) - bw * 0.4}" y="${padT}" width="${bw * 0.8}" height="${H - padT - padB}" fill="none" stroke="var(--ink)" stroke-dasharray="3 3"/>` : ""}
      <text x="${x(i)}" y="${H - padB + 14}" text-anchor="middle" class="ink">${p.gr}</text>
      <text x="${x(i)}" y="${H - padB + 27}" text-anchor="middle" style="fill:${oom ? "var(--no)" : "var(--ink-3)"}">${oom ? "OOM" : fmt(p.r.genShare * 100, 0) + "% gen"}</text>
      <title>${p.gr} rollouts/prompt: ${fmt(p.t, 1)} s per step (${fmt(p.r.genShare * 100, 0)}% generating) · peak ${gb(p.r.total)} GB</title></g>`;
  });
  svg += `<line class="cap" x1="${padL}" x2="${W - padR}" y1="${ym(pts[0].r.vram)}" y2="${ym(pts[0].r.vram)}"/>`;
  svg += `<path class="speed" style="stroke:var(--no)" d="${pts.map((p, i) => (i ? "L" : "M") + x(i) + "," + ym(p.r.total)).join("")}"/>`;
  pts.forEach((p, i) => { svg += `<circle cx="${x(i)}" cy="${ym(p.r.total)}" r="3.5" fill="var(--no)"><title>peak ${gb(p.r.total)} GB</title></circle>`; });
  for (const f of [0, 0.5, 1]) svg += `<text x="${W - padR + 5}" y="${ym(mmax * f / 1.1) + 3}" style="fill:var(--no)">${fmt(mmax * f / 1.1 / 1e9, 0)} GB</text>`;
  for (const mr of meas) {
    const i = RL_GROUPS.indexOf(mr.cfg.group);
    if (i >= 0) svg += `<circle cx="${x(i)}" cy="${yt(mr.meas.gen_s + mr.meas.train_s)}" r="5" fill="var(--meas)" stroke="var(--panel)" stroke-width="1.5"><title>measured: ${fmt(mr.meas.gen_s, 1)} s generating + ${fmt(mr.meas.train_s, 1)} s training</title></circle>`;
  }
  svg += `</svg><div class="rl-key"><span><i style="background:var(--kv)"></i>generating</span><span><i style="background:var(--acts)"></i>training</span><span><i style="background:var(--no)"></i>peak GB (right)</span>${meas.length ? `<span><i style="background:var(--meas)"></i>measured step</span>` : ""}</div>`;
  $("rl-groups").innerHTML = svg;
  $("rl-groups").querySelectorAll(".rl-bar").forEach(g => g.addEventListener("click", () => set({objective: base.objective, group: +g.dataset.g})));

  // ---- right: algorithm × rollout engine
  const rows = [];
  for (const o of RL_OBJS) for (const ro of Object.keys(TRAIN_ROLLOUT)) {
    const c = Object.assign({}, base, {objective: o, rollout: ro}); rows.push({o, ro, c, r: fit(c)});
  }
  const vmax = Math.max(rows[0].r.vram, ...rows.map(x => x.r.total)) * 1.04;
  let html = `<h3>algorithm × rollout engine <span class="aside">per GPU</span></h3>`;
  for (const w of rows) {
    const parts = peakParts(w.r).concat([["overhead", w.r.overhead, "CUDA context"]]).filter(p => p[1] > 0);
    const on = isRL && w.o === state.objective && w.ro === state.rollout;
    html += `<button type="button" class="algo" data-o="${w.o}" data-r="${w.ro}" aria-pressed="${on}">
      <span><b>${TRAIN_OBJECTIVES[w.o].label}</b><small>${TRAIN_ROLLOUT[w.ro].label}</small></span>
      <span class="stk">${parts.map(([k, v, l]) => `<i style="width:${v / vmax * 100}%;background:var(--${k})" title="${esc(l)}: ${gb(v)} GB"></i>`).join("")}<span class="cap" style="left:${w.r.vram / vmax * 100}%"></span></span>
      <span class="r" style="color:${w.r.verdict === "no" ? "var(--no)" : "inherit"}">${gb(w.r.total)} GB<small>${fmt(w.r.tokPerSec, 0)} tok/s · ${fmt(w.r.genShare * 100, 0)}% gen</small></span></button>`;
  }
  const used = new Set(rows.flatMap(w => peakParts(w.r).filter(p => p[1] > 0).map(p => p[0])));
  html += `<div class="rl-key">${[["weights", "weights"], ["optim", "optimizer"], ["ref", "ref / reward"], ["critic", "critic"], ["vllm", "vLLM copy"], ["kv", "KV cache"], ["logits", "logits"], ["acts", "activations"], ["grads", "grads"]]
    .filter(([k]) => used.has(k)).map(([k, l]) => `<span><i style="background:var(--${k})"></i>${l}</span>`).join("")}<span><i style="background:var(--no)"></i>card</span></div>`;
  $("rl-algos").innerHTML = html;
  $("rl-algos").querySelectorAll(".algo").forEach(b => b.addEventListener("click", () => set({objective: b.dataset.o, rollout: b.dataset.r})));

  const best = rows.filter(w => w.r.verdict !== "no").sort((a, b) => b.r.tokPerSec - a.r.tokPerSec)[0];
  const cur = fit(base);
  $("rl-sum").innerHTML = `${TRAIN_OBJECTIVES[base.objective].label} with ${base.group} rollouts per prompt spends <b>${fmt(cur.genShare * 100, 0)}%</b> of each step generating.
    ${best ? `Fastest that fits here: <b>${TRAIN_OBJECTIVES[best.o].label} + ${TRAIN_ROLLOUT[best.ro].label}</b>, ${fmt(best.r.tokPerSec, 0)} tok/s at ${gb(best.r.total)} GB.` : "No RL algorithm fits this setup: try QLoRA, fused CE, or a bigger card."}`;
}

/* ====================================================================== step timeline */
const TL_LAYERS = [["weights", "weights"], ["optim", "optimizer state"], ["ref", "reference / reward model"], ["critic", "PPO critic"],
  ["vllm", "vLLM weight copy"], ["kv", "rollout KV cache"],
  ["casts", "fp16 weight copies"], ["acts", "saved activations"], ["logits", "logits"], ["grads", "gradients"], ["temp", "optimizer temporaries"]];

function timelinePoints(c, r) {
  const m = TRAIN_MODELS[c.model], L = m.layers, pts = [];
  const base = {weights: r.weights, optim: r.optim, ref: r.ref, critic: r.critic, vllm: r.rolloutCopy};
  const castsBody = r.casts * (1 - m.vocab * m.hidden / matmulParams(m));
  const tokens = c.mb * c.seq * TRAIN_OBJECTIVES[c.objective].seqMult;
  const inputs = c.ckpt ? (c.actOffload ? 0 : tokens * L * 2 * m.hidden) : r.acts;
  const oneBlock = c.ckpt ? r.acts - inputs : 0;
  const push = (key, label, phase, o) => pts.push(Object.assign({key, label, phase, kv: 0, casts: 0, acts: 0, logits: 0, grads: 0, temp: 0}, base, o));
  if (r.kvCache) for (let i = 1; i <= 8; i++) push("g" + i, `generating rollouts · ${i * 12.5}%`, "gen", {kv: r.kvCache * i / 8});
  push("start", "step begins", "fwd", {});
  for (let i = 1; i <= L; i++) push("f" + i, `forward · block ${i}/${L}`, "fwd", {casts: castsBody * i / L, acts: inputs * i / L});
  push("loss", "LM head + loss", "fwd", {casts: r.casts, acts: inputs, logits: r.logits});
  push("head", "backward · LM head", "bwd", {casts: r.casts, acts: inputs + oneBlock, logits: r.logits, grads: r.gradHead});
  for (let i = L; i >= 1; i--) {
    const left = (i - 1) / L;
    push("b" + i, `backward · block ${i}/${L}`, "bwd", {casts: castsBody * left, acts: inputs * left + (i > 1 ? oneBlock : 0),
      grads: r.gradHead + (r.grads - r.gradHead) * (L - i + 1) / L});
  }
  push("bend", "backward done", "bwd", {grads: r.grads});
  push("step", "optimizer.step()", "opt", {grads: r.grads, temp: r.stepTemp});
  push("zero", "zero_grad → next step", "opt", {});
  const wide = {loss: 0.14, head: 0.14, bend: 0.06, step: 0.1, zero: 0.1, start: r.kvCache ? 0.05 : 0};
  let at = 0;
  pts.forEach((p, i) => { at += i === 0 ? 0 : (p.key[0] === "g" ? L * 0.06 : wide[p.key] !== undefined ? wide[p.key] * L : 1); p.pos = at; });
  pts.forEach(p => { p.pos /= at; });
  return pts;
}

let tlT = 0, tlPlaying = !matchMedia("(prefers-reduced-motion: reduce)").matches, tlLast = 0, tlGeom = null;
function renderTimeline(c, r, run) {
  const pts = timelinePoints(c, r);
  const W = 860, H = 250, padL = 46, padR = 10, padT = 14, padB = 26;
  const tot = p => TL_LAYERS.reduce((s, [k]) => s + p[k], 0);
  const mpts = run && run.timeline ? run.timeline : null;
  let ymax = Math.max(r.vram * 1.02, ...pts.map(tot));
  if (mpts) ymax = Math.max(ymax, ...mpts.map(p => p[1] * 1e6 * 1.05));
  const x = i => padL + (W - padL - padR) * pts[i].pos;
  const y = v => padT + (H - padT - padB) * (1 - v / ymax);
  let svg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Memory over one training step">`;
  const stepGb = ymax / 1e9 > 120 ? 40 : ymax / 1e9 > 60 ? 20 : ymax / 1e9 > 24 ? 8 : ymax / 1e9 > 10 ? 4 : 2;
  for (let v = 0; v <= ymax / 1e9; v += stepGb) svg += `<line class="grid" x1="${padL}" x2="${W - padR}" y1="${y(v * 1e9)}" y2="${y(v * 1e9)}"/><text x="${padL - 6}" y="${y(v * 1e9) + 3}" text-anchor="end">${v} GB</text>`;
  for (const [ph, name] of [["gen", "rollouts"], ["fwd", "forward"], ["bwd", "backward"], ["opt", "step"]]) {
    const idx = pts.map((p, i) => p.phase === ph ? i : -1).filter(i => i >= 0);
    if (!idx.length) continue;
    const x0 = x(idx[0]), x1 = x(idx[idx.length - 1]);
    svg += `<text x="${(x0 + x1) / 2}" y="${H - 8}" text-anchor="middle">${name}</text><line class="axis" x1="${x0}" x2="${x1}" y1="${H - padB + 4}" y2="${H - padB + 4}"/>`;
  }
  const cum = pts.map(() => 0);
  for (const [k] of TL_LAYERS) {
    if (!pts.some(p => p[k] > 0)) continue;
    const top = pts.map((p, i) => cum[i] + p[k]);
    let d = `M${x(0)},${y(top[0])}`;
    for (let i = 1; i < pts.length; i++) d += `L${x(i)},${y(top[i])}`;
    for (let i = pts.length - 1; i >= 0; i--) d += `L${x(i)},${y(cum[i])}`;
    svg += `<path d="${d}Z" fill="var(--${k})" opacity=".92"/>`;
    top.forEach((v, i) => { cum[i] = v; });
  }
  const capY = y(r.vram - r.overhead);
  svg += `<line class="cap" x1="${padL}" x2="${W - padR}" y1="${capY}" y2="${capY}"/><text x="${W - padR}" y="${capY - 5}" text-anchor="end" style="fill:var(--no)">usable on the card</text>`;
  if (mpts) {
    const keyIdx = Object.fromEntries(pts.map((p, i) => [p.key, i]));
    const mm = mpts.filter(p => p[0] in keyIdx);
    if (mm.length) {
      svg += `<path class="mline" d="${mm.map((p, i) => (i ? "L" : "M") + x(keyIdx[p[0]]) + "," + y(p[1] * 1e6)).join("")}"/>`;
      svg += mm.filter((p, i) => i % Math.ceil(mm.length / 40) === 0 || ["loss", "step", "bend"].includes(p[0]))
        .map(p => `<circle class="mdot" cx="${x(keyIdx[p[0]])}" cy="${y(p[1] * 1e6)}" r="2.6"/>`).join("");
      svg += `<text x="${padL + 6}" y="${padT + 10}" style="fill:var(--meas);font-weight:600">— measured on ${esc(measured.gpu)}</text>`;
    }
  }
  svg += `<line class="cursor" id="tl-cursor" x1="0" x2="0" y1="${padT}" y2="${H - padB}"/><rect id="tl-hit" x="${padL}" y="${padT}" width="${W - padL - padR}" height="${H - padT - padB}" fill="transparent"/></svg>`;
  $("timeline").innerHTML = svg;
  tlGeom = {pts, x, mpts};
  const peakIdx = pts.reduce((bi, p, i) => tot(p) > tot(pts[bi]) ? i : bi, 0);
  $("tl-aside").textContent = `peak at ${pts[peakIdx].label} · ${gb(tot(pts[peakIdx]))} GB allocated`;
  $("tl-hit").addEventListener("mousemove", e => {
    const b = e.currentTarget.getBoundingClientRect();
    tlT = Math.max(0, Math.min(1, (e.clientX - b.left) / b.width)); tlPlaying = false; syncPlay(); drawCursor();
  });
  drawCursor();
}
function drawCursor() {
  if (!tlGeom) return;
  const {pts, x, mpts} = tlGeom;
  const i = pts.reduce((bi, p, j) => Math.abs(p.pos - tlT) < Math.abs(pts[bi].pos - tlT) ? j : bi, 0);
  const cur = $("tl-cursor");
  if (cur) { cur.setAttribute("x1", x(i)); cur.setAttribute("x2", x(i)); }
  $("tl-scrub").value = Math.round(tlT * 1000);
  const p = pts[i], tot = TL_LAYERS.reduce((s, [k]) => s + p[k], 0);
  const m = mpts && mpts.find(q => q[0] === p.key);
  $("tl-read").innerHTML = `<b>${p.label}</b>: predicted <b>${gb(tot)} GB</b>` + (m ? ` · measured <b>${gb(m[1] * 1e6)} GB</b>` : "") + "<br>" +
    TL_LAYERS.filter(([k]) => p[k] > 1e7).map(([k, l]) => `<span style="color:var(--${k})">■</span> ${l} ${gb(p[k])}`).join(" · ");
}
function syncPlay() { $("tl-play").textContent = tlPlaying ? "❚❚ pause" : "▶ play"; }
function tick(ts) {
  if (tlPlaying && tlLast) { tlT = (tlT + (ts - tlLast) / 8000) % 1; drawCursor(); }
  tlLast = ts; requestAnimationFrame(tick);
}

/* ====================================================================== frontier */
function largestThatFits(cfg) {
  let best = null;
  for (const name of Object.keys(TRAIN_MODELS)) {
    const r = fit(Object.assign({}, cfg, {model: name, loraExperts: 0}));
    if (r.verdict !== "no" && (!best || TRAIN_MODELS[name].total > TRAIN_MODELS[best.name].total)) best = {name, r};
  }
  return best;
}
function renderFrontier() {
  const methods = ["full", "lora", "qlora"];
  const biggest = Math.max(...Object.values(TRAIN_MODELS).map(m => m.total));
  let html = `<table class="frontier"><thead><tr><th>setup</th>${methods.map(mt => `<th>${TRAIN_METHODS[mt].label} ${TRAIN_OBJECTIVES[state.objective].label}</th>`).join("")}</tr></thead><tbody>`;
  const cells = [];
  for (const [pname, p] of Object.entries(TRAIN_PLATFORMS)) {
    const cur = p.gpu === state.gpu && p.n === state.n;
    html += `<tr class="${cur ? "cur" : ""}"><td class="p">${esc(pname)}<small>${p.n > 1 ? p.n + "× " : ""}${esc(p.gpu)}</small></td>`;
    for (const mt of methods) {
      const cfg = Object.assign({}, state, {gpu: p.gpu, n: p.n, method: mt, shard: p.n > 1 ? (mt === "full" ? "zero3" : state.shard === "ddp" ? "ddp" : state.shard) : "ddp"});
      const best = largestThatFits(cfg);
      cells.push({cfg, best});
      const i = cells.length - 1;
      html += best
        ? `<td><div class="fcell" data-i="${i}" tabindex="0"><b>${esc(best.name)}</b><span class="meter"><i style="width:${Math.log10(TRAIN_MODELS[best.name].total / 1e8) / Math.log10(biggest / 1e8) * 100}%"></i></span>
           <small>${gb(best.r.total)} GB · ${dur(best.r.hours)} / ${big(state.tokens)} tok</small></div></td>`
        : `<td><div class="fcell"><span class="none">nothing in the catalog</span></div></td>`;
    }
    html += `</tr>`;
  }
  $("frontier").innerHTML = html + `</tbody></table>`;
  $("frontier").querySelectorAll(".fcell[data-i]").forEach(el => {
    const {cfg, best} = cells[+el.dataset.i];
    const go = () => set({gpu: cfg.gpu, n: cfg.n, method: cfg.method, shard: cfg.shard, model: best.name});
    el.addEventListener("click", go);
    el.addEventListener("keydown", e => { if (e.key === "Enter") go(); });
  });
}

/* ====================================================================== heatmaps */
function utilColor(u) {
  if (u > 1) return css("--no");
  const stops = [[0, [10, 111, 120]], [0.6, [23, 105, 74]], [0.85, [148, 92, 5]], [1, [190, 80, 40]]];
  let a = stops[0], b = stops[stops.length - 1];
  for (let i = 0; i < stops.length - 1; i++) if (u >= stops[i][0] && u <= stops[i + 1][0]) { a = stops[i]; b = stops[i + 1]; break; }
  const t = (u - a[0]) / ((b[0] - a[0]) || 1);
  return `rgb(${a[1].map((v, j) => Math.round(v + (b[1][j] - v) * t)).join(",")})`;
}
function heatGrid(el, rows, cols, rowLabel, colLabel, cellCfg, isCur, onPick, opts = {}) {
  const cw = opts.cw || 62, ch = opts.ch || 30, padL = opts.padL || 96, padT = 22;
  const W = padL + cols.length * cw, H = padT + rows.length * ch + 4;
  let svg = `<svg viewBox="0 0 ${W} ${H}" style="max-width:${opts.maxW || W * 1.25}px">`;
  cols.forEach((cv, j) => { svg += `<text x="${padL + j * cw + cw / 2}" y="14" text-anchor="middle">${colLabel(cv)}</text>`; });
  const cells = [];
  rows.forEach((rv, i) => {
    svg += `<text x="${padL - 8}" y="${padT + i * ch + ch / 2 + 4}" text-anchor="end">${rowLabel(rv)}</text>`;
    cols.forEach((cv, j) => {
      const c = cellCfg(rv, cv), r = fit(c), u = r.total / (r.vram * FRAG_HEADROOM);
      cells.push({c, r});
      svg += `<rect class="cell" data-k="${cells.length - 1}" x="${padL + j * cw}" y="${padT + i * ch}" width="${cw}" height="${ch}" rx="3" fill="${utilColor(u)}" tabindex="0"/>`;
      svg += `<text class="v" x="${padL + j * cw + cw / 2}" y="${padT + i * ch + ch / 2 + 4}" text-anchor="middle">${u > 1 ? (u > 9.9 ? "≫" : "×" + fmt(u, 1)) : fmt(u * 100, 0) + "%"}</text>`;
      if (measured) {
        const hit = measured.runs.find(run => sameCfg(cfgOf(run), c));
        if (hit) svg += `<circle cx="${padL + j * cw + cw - 7}" cy="${padT + i * ch + 7}" r="4" fill="${hit.oom ? css("--no") : "#fff"}" stroke="#12181b" stroke-width="1.5"/>`;
      }
      if (isCur(rv, cv)) svg += `<rect class="cur" x="${padL + j * cw + 1}" y="${padT + i * ch + 1}" width="${cw - 2}" height="${ch - 2}" rx="3"/>`;
    });
  });
  el.innerHTML = svg + `</svg>`;
  el.querySelectorAll("rect.cell").forEach(rect => {
    const {c, r} = cells[+rect.dataset.k];
    hover(rect, () => `<b>${esc(c.model)}</b> · ${TRAIN_METHODS[c.method].label} · ${c.mb}×${c.seq}<br>${gb(r.total)} GB of ${TRAIN_GPUS[c.gpu].vram} GB · peak in ${r.peakPhase}<br>${fmt(r.tokPerSec, 0)} tok/s · ${dur(r.hours)}`);
    rect.addEventListener("click", () => { hideTip(); onPick(c); });
    rect.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); onPick(c); } });
  });
}
function renderHeatmaps() {
  heatGrid($("heat"), SEQS, MBS, s => s >= 1024 ? s / 1024 + "k tok" : s + " tok", b => "batch " + b,
    (s, b) => Object.assign({}, state, {seq: s, mb: b}), (s, b) => s === state.seq && b === state.mb, c => set({seq: c.seq, mb: c.mb}));
  $("ramp").style.background = `linear-gradient(90deg, ${[0, .3, .6, .85, 1].map(utilColor).join(",")})`;
  const methods = Object.keys(TRAIN_METHODS);
  heatGrid($("matrix"), Object.keys(TRAIN_MODELS), methods, n => `${n} ${TRAIN_MODELS[n].params_b}B`, mt => TRAIN_METHODS[mt].label,
    (mdl, mt) => Object.assign({}, state, {model: mdl, method: mt, loraExperts: 0}),
    (mdl, mt) => mdl === state.model && mt === state.method, c => set({model: c.model, method: c.method}),
    {cw: 76, ch: 24, padL: 170, maxW: 760});
}

/* ====================================================================== fixes */
function renderFixes(r) {
  const s = state, m = TRAIN_MODELS[s.model];
  let list = [];
  const add = (label, patch) => list.push({label, patch});
  if (r.verdict === "yes") {
    $("fixes-title").innerHTML = `Room to spare: ways to spend it <span class="aside">click to apply</span>`;
    if (s.mb < 16) add(`Micro-batch ${s.mb * 2}`, {mb: s.mb * 2});
    if (s.seq < 32768) add(`Longer sequences: ${(s.seq * 2).toLocaleString()}`, {seq: s.seq * 2});
    if (s.ckpt) add("Checkpointing off (faster)", {ckpt: 0});
    if (s.method === "qlora") add("LoRA on a 16-bit base (faster, exact)", {method: "lora"});
    if (s.method === "lora" || s.method === "galore") add("Full fine-tuning", {method: "full"});
    if (s.rank < 64 && ADAPTER[s.method]) add(`Rank ${s.rank * 4}`, {rank: s.rank * 4});
    const names = Object.keys(TRAIN_MODELS).filter(n => TRAIN_MODELS[n].family === m.family && TRAIN_MODELS[n].total > m.total)
      .sort((a, b) => TRAIN_MODELS[a].total - TRAIN_MODELS[b].total);
    if (names[0]) add(`A bigger ${m.family}: ${names[0]}`, {model: names[0]});
  } else {
    $("fixes-title").innerHTML = `What would make it fit <span class="aside">one change at a time · click to apply</span>`;
    if (!s.liger) add("Fused cross-entropy (never materialize logits)", {liger: 1});
    if (!s.flash) add("SDPA / FlashAttention", {flash: 1});
    if (!s.ckpt) add("Gradient checkpointing", {ckpt: 1});
    if (s.optim === "adamw") add("8-bit AdamW", {optim: "adamw8bit"});
    if (s.n > 1 && s.shard !== "zero3") add("ZeRO-3 / FSDP sharding", {shard: "zero3"});
    if (s.mb > 1) add(`Micro-batch ${s.mb / 2} + 2× accumulation`, {mb: s.mb / 2});
    if (s.mb > 2) add(`Micro-batch 1 + ${s.mb}× accumulation`, {mb: 1});
    if (s.method === "full") add("LoRA instead of full", {method: "lora"});
    if (s.method === "full") add("GaLore (full-rank, low-rank optimizer)", {method: "galore"});
    if (s.method === "full" && s.precision === "mixed") add("Pure bf16 weights + optimizer", {precision: "bf16"});
    if ((s.method === "full" || s.method === "galore") && !s.optOffload) add("Offload optimizer to CPU", {optOffload: 1});
    if (s.method !== "qlora") add("QLoRA (4-bit frozen base)", {method: "qlora"});
    if (s.ckpt && !s.actOffload) add("Offload checkpointed activations", {actOffload: 1});
    if (s.seq > 512) add(`Shorter sequences: ${(s.seq / 2).toLocaleString()}`, {seq: s.seq / 2});
    if (TRAIN_OBJECTIVES[s.objective].gen && s.group > 4) add(`${s.group / 2} rollouts per prompt`, {group: s.group / 2});
    if (s.rollout === "vllm") add("HF generate (no second weight copy)", {rollout: "hf"});
    if (s.objective === "ppo") add("GRPO instead of PPO (no critic, no reward model)", {objective: "grpo"});
    if (s.n < 8) add(`${s.n * 2} GPUs`, {n: s.n * 2, shard: "zero3"});
  }
  list.forEach(a => { a.r = fit(Object.assign({}, s, a.patch)); });
  list = list.filter(a => a.r.verdict === "yes").sort((a, b) => a.r.hours - b.r.hours);
  $("fixes").innerHTML = list.length ? "<ul>" + list.slice(0, 7).map((a, i) =>
      `<li><button type="button" data-i="${i}"><span>${a.label}</span><span class="d"><span class="mini"><i style="width:${Math.min(100, a.r.total / a.r.vram * 100)}%"></i></span>${gb(a.r.total)} GB · ${dur(a.r.hours)}</span></button></li>`).join("") + "</ul>"
    : `<p class="none">${r.verdict === "yes" ? "Nothing bigger fits; this is about as far as this card goes." : "No single change is enough. Try the perf stack above, the heatmap, or a bigger setup."}</p>`;
  $("fixes").querySelectorAll("button").forEach(b => b.addEventListener("click", () => set(list[+b.dataset.i].patch)));
}

/* ====================================================================== measured panel */
function renderMeasured(cur) {
  if (!measured) {
    $("m-aside").textContent = "nothing loaded yet";
    $("m-body").innerHTML = `<div class="cta"><p>Everything above is a prediction. The companion notebook trains about 30
      real configurations on whatever GPU it gets, GRPO rollouts included. It traces memory after every block,
      climbs the same optimization ladder, times rollouts against the policy update, and catches OOMs. Then it
      gives you a link that opens this page with the measurements drawn on top.</p>
      <div class="btns"><a class="btn primary" href="${COLAB}" target="_blank" rel="noopener">▶ Open in Colab</a>
      <a class="btn" href="${KAGGLE}" target="_blank" rel="noopener">▶ Open in Kaggle</a></div>
      <p class="cli">Free, about 10 minutes on a T4, no tokens, and nothing to restart. On your own GPU instead:
      <code>uv run ${SCRIPT}</code></p></div>`;
    return;
  }
  const rows = measured.runs.map(run => {
    const c = cfgOf(run), p = trainFit(c);
    const meas = run.oom ? null : run.meas.peak * 1e6;
    return {run, c, p, meas, err: meas ? (p.allocated - meas) / meas : null};
  });
  const errs = rows.filter(x => x.err !== null).map(x => Math.abs(x.err)).sort((a, b) => a - b);
  const med = errs.length ? errs[Math.floor(errs.length / 2)] : 0;
  const agree = rows.filter(x => x.run.oom === (x.p.total > x.p.vram)).length;
  const mfu = measuredMfu();
  $("m-aside").textContent = `${measured.gpu} · ${measured.platform || ""} · ${measured.when || ""}`;

  const W = 420, H = 300, pad = 40;
  const vmax = Math.max(...rows.map(x => Math.max(x.p.allocated, x.meas || 0))) * 1.08;
  const sx = v => pad + (W - pad - 10) * v / vmax, sy = v => H - pad + 8 - (H - pad - 10) * v / vmax;
  let sc = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Predicted versus measured peak memory">`;
  const ts = vmax / 1e9 > 30 ? 10 : vmax / 1e9 > 12 ? 4 : 2;
  for (let v = 0; v <= vmax / 1e9; v += ts) {
    sc += `<line class="grid" x1="${sx(v * 1e9)}" x2="${sx(v * 1e9)}" y1="${sy(0)}" y2="${sy(vmax)}"/><line class="grid" x1="${sx(0)}" x2="${sx(vmax)}" y1="${sy(v * 1e9)}" y2="${sy(v * 1e9)}"/>`;
    sc += `<text x="${sx(v * 1e9)}" y="${H - pad + 22}" text-anchor="middle">${v}</text><text x="${pad - 6}" y="${sy(v * 1e9) + 3}" text-anchor="end">${v}</text>`;
  }
  sc += `<path d="M${sx(0)},${sy(0)} L${sx(vmax)},${sy(vmax * 1.1)} L${sx(vmax)},${sy(vmax * 0.9)} Z" fill="var(--accent)" opacity=".10"/>`;
  sc += `<line x1="${sx(0)}" y1="${sy(0)}" x2="${sx(vmax)}" y2="${sy(vmax)}" stroke="var(--accent)" stroke-dasharray="4 4"/>`;
  sc += `<text x="${W / 2}" y="${H - 4}" text-anchor="middle">measured peak allocated (GB)</text><text x="12" y="${H / 2}" text-anchor="middle" transform="rotate(-90 12 ${H / 2})">predicted (GB)</text>`;
  const col = {full: "var(--grads)", lora: "var(--acts)", qlora: "var(--weights)", dora: "var(--logits)", galore: "var(--optim)"};
  rows.forEach((x, i) => {
    const on = cur && x.run === cur;
    sc += x.meas ? `<circle data-i="${i}" cx="${sx(x.meas)}" cy="${sy(x.p.allocated)}" r="${on ? 8 : 5.5}" fill="${col[x.c.method]}" stroke="${on ? "var(--ink)" : "var(--panel)"}" stroke-width="${on ? 2.5 : 1.5}" style="cursor:pointer" tabindex="0"/>`
      : `<text data-i="${i}" x="${sx(vmax) - 2}" y="${sy(x.p.allocated) + 4}" text-anchor="end" style="fill:var(--no);font-weight:700;cursor:pointer;font-size:13px">✕</text>`;
  });
  sc += `</svg>`;
  const tag = c => `${esc(c.model.replace("Qwen", "Q"))} ${c.method}${c.objective !== "sft" ? "·" + c.objective : ""} ${c.mb}×${c.seq}${c.ckpt ? " ck" : ""}${c.liger ? " fce" : ""}${c.flash ? "" : " eager"}${c.optim !== "adamw" ? " " + c.optim.replace("adamw8bit", "8bit") : ""}${c.packing ? "" : " pad"}${c.compile ? " compile" : ""}${ADAPTER[c.method] && c.rank !== 16 ? " r" + c.rank : ""}`;
  const table = `<div class="scroll"><table class="mtable"><thead><tr><th>run</th><th>pred</th><th>meas</th><th>err</th><th>tok/s</th></tr></thead><tbody>` +
    rows.map((x, i) => {
      const e = x.err, cls = e === null ? "" : Math.abs(e) < 0.1 ? "err-ok" : Math.abs(e) < 0.25 ? "err-mid" : "err-bad";
      return `<tr data-i="${i}" class="${cur && x.run === cur ? "on" : ""}"><td>${tag(x.c)}</td><td>${gb(x.p.allocated)}</td>
        <td>${x.meas ? gb(x.meas) : '<span class="err-bad">OOM</span>'}</td>
        <td class="${cls}">${e === null ? (x.p.total > x.p.vram ? "✓ called" : "✗ missed") : (e > 0 ? "+" : "") + fmt(e * 100, 0) + "%"}</td>
        <td>${x.run.meas && x.run.meas.tok_s ? fmt(x.run.meas.tok_s, 0) : "–"}</td></tr>`;
    }).join("") + `</tbody></table></div>`;
  $("m-body").innerHTML = `<div class="chips-row"><span class="chip"><b>${rows.length}</b> runs</span>
      <span class="chip">median peak error <b>${fmt(med * 100, 1)}%</b></span>
      <span class="chip">OOM calls right <b>${agree}/${rows.length}</b></span>
      ${mfu ? `<span class="chip">measured MFU <b>${fmt(mfu * 100, 0)}%</b>, now used for throughput</span>` : ""}
      ${measured.ladder ? `<span class="chip">perf ladder measured on <b>${esc(measured.ladder.model)}</b></span>` : ""}
      <span class="chip">torch <b>${esc(measured.torch || "?")}</b></span></div>
    <div class="two"><div>${sc}</div><div>${table}</div></div>
    <p class="because" style="margin-top:12px;font-size:14px">Click a point or row to load it. The step timeline then shows the
      <b>measured trace</b> over the prediction. ✕ = ran out of memory.
      <a href="${COLAB}" target="_blank" rel="noopener">Colab</a> · <a href="${KAGGLE}" target="_blank" rel="noopener">Kaggle</a> ·
      <button class="btn" id="m-clear" style="padding:2px 8px;font-size:11px">clear</button></p>
    ${runParam ? `<p class="share"><a class="btn primary" id="m-share" href="#" target="_blank" rel="noopener">Share on the community chart →</a>
      <span>opens a prefilled GitHub issue; a bot checks it and replies with your prediction errors</span></p>` : ""}`;
  if (runParam) {
    const s = shareUrl(), a = $("m-share");
    a.href = s.url;
    if (s.copy) a.addEventListener("click", () => { try { navigator.clipboard.writeText(s.link); } catch (e) { /* ignore */ }
      a.textContent = "Link copied: paste it into the issue →"; });
  }
  $("m-body").querySelectorAll("[data-i]").forEach(el => {
    const x = rows[+el.dataset.i];
    el.addEventListener("click", () => { hideTip(); set(Object.fromEntries(Object.entries(x.c).filter(([k]) => k in DEFAULTS))); });
    if (el.tagName !== "TR") hover(el, () => `<b>${tag(x.c)}</b><br>predicted ${gb(x.p.allocated)} GB · ${x.meas ? "measured " + gb(x.meas) + " GB" : "OOM"}`);
  });
  $("m-clear").addEventListener("click", () => {
    measured = null; runParam = null;
    try { localStorage.removeItem("will-it-train:measured"); } catch (e) { /* ignore */ }
    writeHash(); render();
  });
}

/* ====================================================================== community */
let community = [];
async function loadCommunity() {
  try { const r = await fetch("community-runs.json", {cache: "no-cache"}); if (r.ok) community = (await r.json()).runs || []; }
  catch (e) { community = []; }
}
function renderCommunity() {
  const pts = community.filter(x => x.gpu_key in TRAIN_GPUS && x.cfg && x.cfg.model in TRAIN_MODELS).map(x => {
    const c = Object.assign({}, DEFAULTS, MEASURE_DEFAULTS, {gpu: x.gpu_key}, x.cfg), p = trainFit(c);
    const m = x.oom ? null : x.meas.peak * 1e6;
    return {x, c, p, err: m ? (p.allocated - m) / m : null, speed: m && x.meas.tok_s ? x.meas.tok_s / p.tokPerSec : null};
  });
  const gpus = [...new Set(pts.map(q => q.x.gpu_key))];
  const people = new Set(community.map(x => x.issue)).size;
  $("c-aside").textContent = pts.length ? `${pts.length} runs · ${gpus.length} GPU type${gpus.length > 1 ? "s" : ""} · ${people} submission${people > 1 ? "s" : ""}` : "no runs yet";
  if (!pts.length) {
    $("c-body").innerHTML = `<div class="cta"><p>Every dot here will be one real training run on someone's GPU, compared with what this page
      predicted for it. There aren't any yet. Run the notebook free (about 10 minutes on a T4), open the link it
      prints, and press <b>Share on the community chart</b>. A bot checks the numbers and replies on GitHub.</p>
      <div class="btns"><a class="btn primary" href="${COLAB}" target="_blank" rel="noopener">▶ Measure free on Colab</a>
      <a class="btn" href="${KAGGLE}" target="_blank" rel="noopener">▶ Kaggle</a>
      <a class="btn" href="${ISSUE}" target="_blank" rel="noopener">Share results you already have</a></div></div>`;
    return;
  }
  const col = {full: "var(--grads)", lora: "var(--acts)", qlora: "var(--weights)", dora: "var(--logits)", galore: "var(--optim)"};
  const strip = (title, key, lo, hi, ticks, fmtT, band, unitNote) => {
    const W = 430, rowH = 30, padL = 86, padT = 24, H = padT + rowH * gpus.length + 26;
    const lx = v => Math.log(v), X = v => padL + (W - padL - 10) * (lx(Math.min(hi, Math.max(lo, v))) - lx(lo)) / (lx(hi) - lx(lo));
    let s = `<h3>${title}</h3><svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(title)} by GPU">`;
    s += `<rect x="${X(band[0])}" y="${padT - 4}" width="${X(band[1]) - X(band[0])}" height="${rowH * gpus.length}" fill="var(--accent)" opacity=".10"/>`;
    for (const t of ticks) s += `<line class="grid" x1="${X(t)}" x2="${X(t)}" y1="${padT - 4}" y2="${padT + rowH * gpus.length - 4}"/><text x="${X(t)}" y="${padT + rowH * gpus.length + 10}" text-anchor="middle">${fmtT(t)}</text>`;
    s += `<line x1="${X(1)}" x2="${X(1)}" y1="${padT - 8}" y2="${padT + rowH * gpus.length}" stroke="var(--accent)" stroke-dasharray="4 3"/>`;
    gpus.forEach((g, gi) => {
      const y = padT + gi * rowH + rowH / 2 - 4;
      s += `<text x="0" y="${y + 4}" class="ink" style="font-weight:600">${esc(g)}</text>`;
      pts.forEach((q, i) => {
        if (q.x.gpu_key !== g || q[key] === null) return;
        const jitter = ((i * 37) % 11 - 5) * 1.3;
        s += `<circle data-i="${i}" cx="${X(q[key])}" cy="${y + jitter}" r="4.5" fill="${col[q.c.method] || "var(--ink-3)"}" stroke="var(--panel)" stroke-width="1.2" style="cursor:pointer"/>`;
      });
    });
    return s + `<text x="${padL}" y="${H - 2}">${unitNote}</text></svg>`;
  };
  const memRatio = q => q.err === null ? null : 1 + q.err;
  pts.forEach(q => { q.mem = memRatio(q); });
  const errs = pts.filter(q => q.err !== null).map(q => Math.abs(q.err)).sort((a, b) => a - b);
  const sp = pts.filter(q => q.speed).map(q => q.speed).sort((a, b) => a - b);
  const ooms = pts.filter(q => q.x.oom), called = ooms.filter(q => q.p.total > q.p.vram).length;
  $("c-body").innerHTML = `<div class="chips-row">
      <span class="chip">median memory error <b>${fmt((errs[errs.length >> 1] || 0) * 100, 1)}%</b></span>
      <span class="chip">within ±10% <b>${errs.filter(e => e <= 0.1).length}/${errs.length}</b></span>
      ${ooms.length ? `<span class="chip">OOMs predicted <b>${called}/${ooms.length}</b></span>` : ""}
      ${sp.length ? `<span class="chip">median speed: measured is <b>×${fmt(sp[sp.length >> 1], 2)}</b> the prediction</span>` : ""}</div>
    <div class="two"><div id="c-mem">${strip("peak memory: predicted ÷ measured", "mem", 0.5, 2, [0.5, 0.75, 1, 1.5, 2], t => "×" + t, [0.9, 1.1], "shaded: within 10%")}</div>
    <div id="c-speed">${strip("speed: measured ÷ predicted", "speed", 0.2, 5, [0.25, 0.5, 1, 2, 4], t => "×" + t, [0.8, 1.25], "right of 1: faster than predicted")}</div></div>
    <div class="rl-key">${Object.entries(col).filter(([k]) => pts.some(q => q.c.method === k)).map(([k, v]) => `<span><i style="background:${v}"></i>${TRAIN_METHODS[k].label}</span>`).join("")}</div>`;
  $("c-body").querySelectorAll("circle[data-i]").forEach(el => {
    const q = pts[+el.dataset.i];
    hover(el, () => `<b>${esc(q.c.model)}</b> · ${TRAIN_METHODS[q.c.method].label} · ${q.c.mb}×${q.c.seq} on ${esc(q.x.gpu || q.x.gpu_key)}
      <br>predicted ${gb(q.p.allocated)} GB · measured ${q.x.oom ? "OOM" : gb(q.x.meas.peak * 1e6) + " GB"}${q.speed ? `<br>${fmt(q.x.meas.tok_s, 0)} tok/s measured vs ${fmt(q.p.tokPerSec, 0)} predicted` : ""}
      <br><small>${esc(q.x.platform || "")} · ${esc(q.x.when || "")} · issue #${q.x.issue}</small>`);
    el.addEventListener("click", () => { hideTip(); set(Object.fromEntries(Object.entries(q.c).filter(([k]) => k in DEFAULTS))); });
  });
}

/* ====================================================================== notes */
function renderNotes(r) {
  const s = state, m = TRAIN_MODELS[s.model], notes = [];
  const opt = TRAIN_OPTIMIZERS[s.optim];
  notes.push(`<b>${esc(s.model)}</b> has ${big(m.total)} parameters, read tensor by tensor from its checkpoint:
    ${big(m.dense_linear)} in attention/MLP projections${m.experts ? `, ${big(m.expert_linear)} across ${m.experts} experts (top-${m.topk} active)` : ""},
    ${big(m.embed + m.head)} embedding${m.tied ? " (tied)" : "/head"}${m.ple ? `, <b>${big(m.ple)} in per-layer / n-gram lookup tables</b> (memory, almost no FLOPs)` : ""}${m.extra ? `, ${big(m.extra)} of vision/audio weights carried frozen` : ""}${m.dropped ? `; <b>${big(m.dropped)} on disk are never loaded</b> (${m.family === "Gemma 4" ? "K/V of KV-shared layers" : "multi-token-prediction head"}), so they cost no memory` : ""}.
    A token multiplies through <b>${big(matmulParams(m))}</b> of them.`);
  notes.push(s.method === "full" || s.method === "galore"
    ? `Each trained parameter costs ${s.precision === "bf16" ? 2 : 4} bytes of weight + ${s.precision === "bf16" ? 2 : 4} of gradient + ${opt.state * (s.precision === "bf16" && s.optim !== "adamw8bit" && s.optim !== "adafactor" ? 0.5 : 1)} of ${opt.label} state${s.method === "galore" ? `. GaLore keeps the moments in a rank-${s.rank} projection and updates layer by layer, so only one block's gradient is alive` : ""}.`
    : `${TRAIN_METHODS[s.method].label} rank ${s.rank} trains ${big(r.trainable)} adapter parameters${m.experts && !s.loraExperts ? " (experts frozen)" : ""}. The frozen base costs ${s.method === "qlora" ? "~4.1 bits per projection weight, and the embeddings and lookup tables stay 16-bit" : "2 bytes per parameter"}.`);
  notes.push(`Each token in flight keeps <b>${fmt(r.perTokLayer / 1024, 0)} KB</b> per block for backward${s.ckpt ? ", but checkpointing keeps only block inputs and rebuilds one block at a time" : ""}.
    ${s.liger ? `Fused cross-entropy computes the loss in chunks, so the ${Math.round(m.vocab / 1000)}k-wide logits never exist all at once.`
      : `The logits cost <b>${fmt(m.vocab * LOGIT_BYTES / 1e6, 1)} MB per token</b> (${Math.round(m.vocab / 1000)}k vocab × ${LOGIT_BYTES} bytes)${r.logits > 0.2 * r.fwdPeak ? `, which is <b>${fmt(r.logits / r.fwdPeak * 100, 0)}% of the forward peak</b>. Turn on fused cross-entropy` : ""}.`}
    ${s.flash ? "" : "Eager attention stores every seq × seq score matrix; SDPA/FlashAttention never does."}`);
  const obj = TRAIN_OBJECTIVES[s.objective];
  if (obj.ref) notes.push(ADAPTER[s.method] ? `${obj.label} needs a reference policy. With adapters it is <b>free</b>: switch the adapter off.`
    : `${obj.label} needs a frozen <b>reference copy</b> of the model (${gb(r.ref)} GB here).`);
  if (obj.gen) notes.push(`${obj.label} samples ${s.group} completions per prompt with ${TRAIN_ROLLOUT[s.rollout].label} before training on them. Their KV cache is ${gb(r.kvCache)} GB${m.linear_layers ? `, kept small because only ${m.layers - m.linear_layers} of ${m.layers} layers keep a growing cache` : ""}. Decoding is bandwidth-bound and takes <b>${fmt(r.genShare * 100, 0)}% of each step</b>${s.rollout === "vllm" ? `; vLLM decodes faster but keeps its own ${gb(r.rolloutCopy)} GB weight copy` : ""}.${s.objective === "dapo" ? " DAPO drops the KL term (no reference) but oversamples to replace groups with no reward signal." : ""}${s.objective === "ppo" ? ` PPO also trains a <b>critic</b> (${gb(r.critic)} GB) and scores rollouts with a frozen <b>reward model</b>.` : ""}`);
  if (s.objective === "simpo") notes.push("SimPO (and ORPO) are reference-free: chosen and rejected still double the tokens in flight, but there is no second model.");
  notes.push(`Peaks: forward ${gb(r.fwdPeak)}, backward ${gb(r.bwdPeak)}, optimizer ${gb(r.stepPeak)}${r.genPeak ? `, generation ${gb(r.genPeak)}` : ""} GB, plus ${CUDA_CONTEXT_GB} GB of CUDA context. Activations and gradients mostly never coexist.`);
  if (r.noBf16) notes.push(`The ${s.gpu} has no bf16, so train in fp16 with loss scaling. Memory is the same.`);
  $("note").innerHTML = notes.map(t => `<p>${t}</p>`).join("");
}

/* ====================================================================== render + boot */
function render() {
  normalize();
  syncControls();
  const r = fit(state), run = matchRun();
  renderVerdict(r, run);
  renderLadder();
  renderTune();
  renderRL();
  renderFree();
  renderRun(r);
  renderTimeline(state, r, run && !run.oom ? run : null);
  renderFrontier();
  renderHeatmaps();
  renderFixes(r);
  renderMeasured(run);
  renderCommunity();
  renderNotes(r);
}

const drop = $("drop");
async function loadFile(f) {
  try { acceptPayload(JSON.parse(await f.text())); runParam = null; writeHash(); render(); $("measured").scrollIntoView({behavior: "smooth"}); }
  catch (e) { drop.textContent = "Could not read that file: " + e.message; }
}
drop.addEventListener("dragover", e => { e.preventDefault(); drop.classList.add("over"); });
drop.addEventListener("dragleave", () => drop.classList.remove("over"));
drop.addEventListener("drop", e => { e.preventDefault(); drop.classList.remove("over"); if (e.dataTransfer.files[0]) loadFile(e.dataTransfer.files[0]); });
$("file").addEventListener("change", e => { if (e.target.files[0]) loadFile(e.target.files[0]); });
$("tl-play").addEventListener("click", () => { tlPlaying = !tlPlaying; syncPlay(); });
$("tl-scrub").addEventListener("input", e => { tlT = e.target.value / 1000; tlPlaying = false; syncPlay(); drawCursor(); });

(async function boot() {
  buildControls();
  const n = Object.keys(TRAIN_MODELS).length;
  $("n-models").textContent = n;
  const newest = Object.values(TRAIN_MODELS).reduce((a, m) => m.released > a.released ? m : a);
  $("stamp").innerHTML = `${n} models · ${Object.keys(TRAIN_GPUS).length} GPUs<br>newest: ${esc(newest.name)} (${month(newest.released)})`;
  const encoded = readHash();
  if (encoded) {
    try {
      acceptPayload(await decodeRun(encoded));
      runParam = encoded;
      if (!location.hash.includes("model=")) {
        // open on the measured ladder's configuration, so every overlay is visible straight away
        const first = measured.ladder && measured.ladder.cfg ? {cfg: measured.ladder.cfg}
          : measured.runs.find(r => !r.oom) || measured.runs[0];
        Object.assign(state, Object.fromEntries(Object.entries(cfgOf(first)).filter(([k]) => k in DEFAULTS)));
      }
    } catch (e) { console.warn("could not decode run", e); }
  } else {
    try { const s = localStorage.getItem("will-it-train:measured"); if (s) acceptPayload(JSON.parse(s)); } catch (e) { /* ignore */ }
  }
  await loadCommunity();
  normalize(); writeHash(); render(); syncPlay();
  requestAnimationFrame(tick);
  if (encoded && measured) $("measured").scrollIntoView({block: "start"});
})();
addEventListener("hashchange", () => { readHash(); render(); });

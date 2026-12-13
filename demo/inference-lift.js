/* Inference Lift page: charts of the measured results (demo/inference-lift.json or your own Colab JSON files),
   a roofline calculator, a speculative decoding simulator and a KV cache calculator. Math lives in infer-core.js. */
(function () {
  "use strict";
  const C = window.InferCore;
  const $ = id => document.getElementById(id);
  const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
  const COL = i => css(`--c${i % 8}`);
  const NS = "http://www.w3.org/2000/svg";
  const fmt = (v, d = 1) => (v == null || !isFinite(v)) ? "–" : Number(v).toLocaleString("en-US", { maximumFractionDigits: d, minimumFractionDigits: d });
  let REF = null, DATA = { lift: null, spec: null, attn: null }, SOURCE = "";

  // ------------------------------------------------------------------ tiny SVG kit
  function svg(parent, w, h) {
    parent.innerHTML = "";
    const s = document.createElementNS(NS, "svg");
    s.setAttribute("viewBox", `0 0 ${w} ${h}`);
    parent.appendChild(s);
    return s;
  }
  function el(s, tag, attrs, text) {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (text != null) e.textContent = text;
    s.appendChild(e);
    return e;
  }
  const tip = $("tip");
  function hover(node, html) {
    node.addEventListener("mousemove", ev => {
      tip.innerHTML = html; tip.style.display = "block";
      tip.style.left = Math.min(ev.clientX + 14, innerWidth - 290) + "px"; tip.style.top = (ev.clientY + 12) + "px";
    });
    node.addEventListener("mouseleave", () => { tip.style.display = "none"; });
    node.style.cursor = "default";
  }
  function empty(parent, msg) { parent.innerHTML = `<p class="muted">${msg}</p>`; }
  const nice = (lo, hi, n = 5) => {
    const span = hi - lo, step0 = Math.pow(10, Math.floor(Math.log10(span / n)));
    const step = [1, 2, 2.5, 5, 10].map(m => m * step0).find(s => span / s <= n) || step0 * 10;
    const out = [];
    for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(10));
    return out;
  };

  /** Line chart. series: [{name, xs, ys, color, dash, dots}]; opts: {logx, logy, xlab, ylab, ymin, ymax, yfmt, xticks, hline}. */
  function lines(parent, series, o = {}) {
    const W = 560, H = o.h || 250, L = 52, R = o.right || 130, T = 12, B = 38;
    const s = svg(parent, W, H);
    const all = series.flatMap(d => d.xs.map((x, i) => [x, d.ys[i]])).filter(p => isFinite(p[1]));
    if (!all.length) { empty(parent, "no data"); return; }
    const tx = v => o.logx ? Math.log(v) : v, ty = v => o.logy ? Math.log(v) : v;
    let x0 = Math.min(...all.map(p => p[0])), x1 = Math.max(...all.map(p => p[0]));
    let y0 = o.ymin != null ? o.ymin : Math.min(...all.map(p => p[1])), y1 = o.ymax != null ? o.ymax : Math.max(...all.map(p => p[1]));
    if (o.hline != null) { y0 = Math.min(y0, o.hline); y1 = Math.max(y1, o.hline); }
    if (!o.logy && o.ymin == null) y0 = Math.min(0, y0);
    if (y1 === y0) y1 = y0 + 1;
    const X = v => L + (tx(v) - tx(x0)) / ((tx(x1) - tx(x0)) || 1) * (W - L - R);
    const Y = v => H - B - (ty(Math.min(Math.max(v, y0), y1)) - ty(y0)) / ((ty(y1) - ty(y0)) || 1) * (H - T - B);
    const yt = o.yticks || (o.logy ? [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000].filter(v => v >= y0 && v <= y1) : nice(y0, y1));
    for (const v of yt) {
      el(s, "line", { x1: L, x2: W - R, y1: Y(v), y2: Y(v), class: "grid" });
      el(s, "text", { x: L - 6, y: Y(v) + 4, "text-anchor": "end" }, o.yfmt ? o.yfmt(v) : (+v.toPrecision(3)).toLocaleString());
    }
    const xt = o.xticks || (o.logx ? all.map(p => p[0]).filter((v, i, a) => a.indexOf(v) === i) : nice(x0, x1));
    for (const v of xt) el(s, "text", { x: X(v), y: H - B + 15, "text-anchor": "middle" }, o.xfmt ? o.xfmt(v) : v.toLocaleString());
    el(s, "line", { x1: L, x2: W - R, y1: H - B, y2: H - B, class: "axis" });
    if (o.xlab) el(s, "text", { x: (L + W - R) / 2, y: H - 4, "text-anchor": "middle" }, o.xlab);
    if (o.ylab) el(s, "text", { x: 12, y: (T + H - B) / 2, transform: `rotate(-90 12 ${(T + H - B) / 2})`, "text-anchor": "middle" }, o.ylab);
    if (o.hline != null) {
      el(s, "line", { x1: L, x2: W - R, y1: Y(o.hline), y2: Y(o.hline), stroke: css("--ink"), "stroke-dasharray": "4 3", "stroke-width": 1 });
      if (o.hlab) el(s, "text", { x: L + 4, y: Y(o.hline) - 5 }, o.hlab);
    }
    const ends = [], placed = [];
    series.forEach((d, i) => {
      const c = d.color || COL(i);
      const pts = d.xs.map((x, j) => [X(x), Y(d.ys[j]), x, d.ys[j]]).filter(p => isFinite(p[3]));
      el(s, "path", { d: pts.map((p, j) => (j ? "L" : "M") + p[0].toFixed(1) + " " + p[1].toFixed(1)).join(""), fill: "none",
                       stroke: c, "stroke-width": 2, "stroke-dasharray": d.dash || "", "stroke-linejoin": "round" });
      for (const p of pts) {
        const dot = el(s, "circle", { cx: p[0], cy: p[1], r: d.dots === false ? 0 : 3.5, fill: c, stroke: css("--panel"), "stroke-width": 1.5 });
        const hit = el(s, "circle", { cx: p[0], cy: p[1], r: 9, fill: "transparent" });
        hover(hit, `<b>${d.name}</b><br>${o.xname || "x"} ${(+p[2].toPrecision(4)).toLocaleString()} → ${o.yfmt ? o.yfmt(p[3]) : (+p[3].toPrecision(4)).toLocaleString()}${d.tips ? "<br>" + d.tips[d.xs.indexOf(p[2])] : ""}`);
        const lab = d.labels && d.labels[d.xs.indexOf(p[2])];
        if (lab && !placed.some(q => Math.abs(q[0] - p[0]) < 46 && Math.abs(q[1] - p[1]) < 12)) {   // skip a label that would collide
          placed.push([p[0], p[1]]);
          el(s, "text", { x: p[0], y: p[1] - 8, "text-anchor": "middle", "font-size": 9.5 }, lab);
        }
        void dot;
      }
      const last = pts[pts.length - 1];
      if (last && !o.nolabels) ends.push({ y: last[1], x: last[0], text: d.name + (o.endfmt ? "  " + o.endfmt(last[3]) : ""), c });
    });
    ends.sort((a, b) => a.y - b.y);
    for (let i = 1; i < ends.length; i++) ends[i].y = Math.max(ends[i].y, ends[i - 1].y + 13);
    for (const e of ends) el(s, "text", { x: e.x + 8, y: e.y + 4, class: "val" }, e.text);
    return s;
  }

  /** Horizontal bars: rows [{name, value, note, color, tip}]. */
  function hbars(parent, rows, o = {}) {
    const W = 560, rowH = o.rowH || 24, L = o.left || 190, R = 90, H = rows.length * rowH + 8;
    const s = svg(parent, W, H);
    const max = Math.max(...rows.map(r => r.value), o.min || 0);
    rows.forEach((r, i) => {
      const y = 4 + i * rowH, w = Math.max(1, (r.value / max) * (W - L - R));
      el(s, "text", { x: L - 8, y: y + rowH / 2 + 4, "text-anchor": "end" }, r.name);
      const b = el(s, "rect", { x: L, y: y + 3, width: w, height: rowH - 8, rx: 4, fill: r.color || COL(0) });
      el(s, "text", { x: L + w + 6, y: y + rowH / 2 + 4, class: "val" }, r.label);
      if (r.tip) hover(b, r.tip);
    });
    if (o.ref != null) {
      const x = L + (o.ref / max) * (W - L - R);
      el(s, "line", { x1: x, x2: x, y1: 0, y2: H, stroke: css("--ink"), "stroke-width": 1, "stroke-dasharray": "3 3" });
    }
  }

  // ------------------------------------------------------------------ tabs
  function show(pane) {
    document.querySelectorAll("#modes button").forEach(b => b.setAttribute("aria-pressed", b.dataset.pane === pane));
    document.querySelectorAll(".pane").forEach(p => p.classList.toggle("on", p.id === "pane-" + pane));
    if (location.hash !== "#" + pane) history.replaceState(null, "", "#" + pane);
  }
  document.querySelectorAll("#modes button").forEach(b => b.addEventListener("click", () => show(b.dataset.pane)));
  document.querySelectorAll("[data-goto]").forEach(a => a.addEventListener("click", e => { e.preventDefault(); show(a.dataset.goto); }));

  // ================================================================== LADDER
  function stat(label, value, sub) { return `<div class="stat"><b>${value}</b><span>${label}${sub ? "<br>" + sub : ""}</span></div>`; }

  function renderLadder() {
    const d = DATA.lift;
    if (!d || !d.ladder) { ["l-ladder", "l-profile", "l-context", "l-batch"].forEach(id => empty($(id), "no Inference Lift results loaded")); $("l-stats").innerHTML = ""; return; }
    const lad = d.ladder, first = lad[0], last = lad[lad.length - 1];
    const model = (d.target || "").split("/").pop();
    $("lift-x").textContent = `${fmt(last.tok_s / first.tok_s, 0)}× faster`;
    $("l-stats").innerHTML = stat("first rung", fmt(first.tok_s) + " tok/s", first.name) + stat("last rung", fmt(last.tok_s) + " tok/s", last.name)
      + stat("total lift", "×" + fmt(last.tok_s / first.tok_s), model) + stat("memory bandwidth", fmt(d.bandwidth_gb_s, 0) + " GB/s", (d.hardware || "") + " · measured");
    hbars($("l-ladder"), lad.map((r, i) => ({
      name: r.name.replace(/^\+ /, "+ "), value: r.tok_s, color: i === 0 ? css("--ink-3") : COL(0),
      label: fmt(r.tok_s) + (i ? `  ×${fmt(r.tok_s / lad[i - 1].tok_s, 2)}` : ""),
      tip: `<b>${r.name}</b><br>${fmt(r.tok_s)} tok/s · ${fmt(r.ms)} ms/token<br>${fmt(r.gb, 2)} GB read per token<br>${r.roofline ? fmt(100 * r.roofline, 0) + "% of the memory roofline" : ""}`
    })), { left: 200 });
    // profile
    const P = d.profile || {};
    const names = Object.keys(P);
    if (names.length) {
      const cats = Object.keys(P[names[0]]).filter(k => !k.startsWith("_"));
      const W = 560, rowH = 30, L = 160, R = 50, H = names.length * rowH + 58;
      const s = svg($("l-profile"), W, H);
      const max = Math.max(...names.map(n => cats.reduce((a, c) => a + P[n][c], 0)));
      names.forEach((n, i) => {
        let x = L; const y = 4 + i * rowH;
        el(s, "text", { x: L - 8, y: y + rowH / 2 + 3, "text-anchor": "end" }, n);
        cats.forEach((c, j) => {
          const w = P[n][c] / max * (W - L - R);
          const col = c.startsWith("python") ? css("--ink-3") : COL(j);
          const r = el(s, "rect", { x, y: y + 4, width: Math.max(0, w - 1.5), height: rowH - 10, fill: col, rx: 2, opacity: c.startsWith("python") ? 0.45 : 1 });
          hover(r, `<b>${n}</b><br>${c}: ${fmt(P[n][c])} ms (${fmt(100 * P[n][c] / P[n]._wall_ms, 0)}%)`);
          x += w;
        });
        el(s, "text", { x: x + 5, y: y + rowH / 2 + 3, class: "val" }, fmt(P[n]._wall_ms, 0) + " ms");
      });
      let lx = 0, ly = names.length * rowH + 22;
      cats.forEach((c, j) => {
        const wNeed = 22 + c.length * 6.4;
        if (lx + wNeed > W) { lx = 0; ly += 16; }
        const y = ly, x = 6 + lx;
        el(s, "rect", { x, y: y - 9, width: 10, height: 10, rx: 2, fill: c.startsWith("python") ? css("--ink-3") : COL(j), opacity: c.startsWith("python") ? 0.45 : 1 });
        el(s, "text", { x: x + 14, y }, c);
        lx += 22 + c.length * 6.4;
      });
    } else empty($("l-profile"), "no profile in these results");
    // context
    if (d.context) {
      const m = d.context.measured_ms, p = d.context.predicted_ms, xs = Object.keys(m).map(Number);
      lines($("l-context"), [{ name: "measured", xs, ys: xs.map(x => m[x]) }, { name: "roofline", xs, ys: xs.map(x => p[x]), dash: "5 4" }],
        { logx: true, xlab: "tokens already in the context", ylab: "ms per token", endfmt: v => fmt(v, 0) + " ms", xname: "context", yfmt: v => fmt(v, 0) });
    } else empty($("l-context"), "no long-context measurement in these results");
    if (d.batching) {
      const bs = Object.keys(d.batching).map(Number), t1 = d.batching[bs[0]];
      lines($("l-batch"), [{ name: "measured", xs: bs, ys: bs.map(b => d.batching[b]) }, { name: "perfect scaling", xs: bs, ys: bs.map(b => t1 * b / bs[0]), dash: "5 4", color: css("--ink-3") }],
        { logx: true, xlab: "users served at once", ylab: "total tokens/s", endfmt: v => fmt(v, 0), xname: "batch", yfmt: v => fmt(v, 0) });
    } else empty($("l-batch"), "no batching measurement in these results");
    renderRoofline();
  }

  // ------------------------------------------------------------------ roofline calculator
  const MODELS = [["SmolLM2-360M", 0.36], ["SmolLM2-1.7B", 1.7], ["Llama-3.2-3B", 3.2], ["Llama-3.1-8B", 8.0], ["Qwen2.5-14B", 14.8],
                  ["Qwen2.5-32B", 32.8], ["Llama-3.3-70B", 70.6]];
  const HW = [["Colab T4 (free)", 320, 65], ["Apple M3 Max", 400, 28], ["RTX 4090", 1008, 165], ["A100 80GB", 2039, 312], ["H100 SXM", 3350, 990],
              ["B200", 8000, 2250], ["a laptop CPU (DDR5)", 60, 1.5]];
  function fillSelects() {
    $("r-model").innerHTML = MODELS.map((m, i) => `<option value="${i}" ${i === 3 ? "selected" : ""}>${m[0]} (${m[1]}B)</option>`).join("");
    const hw = DATA.lift && DATA.lift.bandwidth_gb_s ? [[`this run: ${DATA.lift.hardware || "measured"}`, DATA.lift.bandwidth_gb_s, (DATA.lift.peak_gflops || 1000) / 1000]].concat(HW) : HW;
    $("r-hw").innerHTML = hw.map((h, i) => `<option value="${h[1]}|${h[2]}" ${i === (hw.length > HW.length ? 5 : 4) ? "selected" : ""}>${h[0]} · ${h[1]} GB/s</option>`).join("");
  }
  function renderRoofline() {
    const P = MODELS[+$("r-model").value][1] * 1e9, b = +$("r-bits").value;
    const [bw, tf] = $("r-hw").value.split("|").map(Number);
    const batch = Math.pow(2, +$("r-batch").value);
    $("r-batch-o").textContent = batch;
    const tMem = P * b / (bw * 1e9), tCmp = 2 * P * batch / (tf * 1e12), step = Math.max(tMem, tCmp);
    const fits = P * b / 1e9;
    $("r-stats").innerHTML = stat("tokens/s per user", fmt(1 / step, 0), "ceiling") + stat("total tokens/s", fmt(batch / step, 0), `batch ${batch}`)
      + stat("bound by", tMem >= tCmp ? "memory" : "compute", `ridge ≈ batch ${fmt(tf * 1e12 * b / (2 * bw * 1e9), 0)}`);
    $("r-note").textContent = `${fmt(fits, 1)} GB of weights read per step. Real engines reach 60-85% of this ceiling; the KV cache adds bytes at long context.`;
  }
  ["r-model", "r-bits", "r-hw", "r-batch"].forEach(id => $(id).addEventListener("input", renderRoofline));

  // ================================================================== SPECULATIVE
  const PRESETS = [["EAGLE-3 class drafter", 0.8, 0.05, 6], ["small draft model, big target", 0.72, 0.15, 4],
                   ["prompt lookup on a code edit", 0.55, 0.0, 6], ["small model, similar-size target", 0.85, 0.45, 4], ["a bad drafter", 0.2, 0.05, 4]];
  function sparams() { return { a: +$("s-a").value, k: +$("s-k").value, c: +$("s-c").value, v: +$("s-v").value }; }
  function renderSpec() {
    const { a, k, c, v } = sparams();
    $("s-a-o").textContent = fmt(a, 2); $("s-k-o").textContent = k; $("s-c-o").textContent = fmt(c, 2); $("s-v-o").textContent = fmt(v, 2);
    const E = C.expectedTokens(a, k), S = C.predictedSpeedup(a, k, c, v * k), kb = C.bestK(a, c, 12, v);
    $("s-stats").innerHTML = stat("tokens per pass", fmt(E, 2), `ceiling ${a < 1 ? fmt(1 / (1 - a), 1) : "∞"}`) + stat("speedup", "×" + fmt(S, 2), S < 1 ? "slower than plain!" : "predicted")
      + stat("best k", kb, "×" + fmt(C.predictedSpeedup(a, kb, c, v * kb), 2)) + stat("cost of a pass", fmt(1 + c * k + v * k, 2), "in plain steps");
    const ks = Array.from({ length: 12 }, (_, i) => i + 1);
    lines($("s-curve"), [{ name: `α=${fmt(a, 2)}, c=${fmt(c, 2)}`, xs: ks, ys: ks.map(kk => C.predictedSpeedup(a, kk, c, v * kk)),
      labels: ks.map(kk => kk === k ? "you" : kk === kb && kb !== k ? "best" : "") }],
      { xlab: "k (guesses per pass)", ylab: "speedup", hline: 1, hlab: "plain decoding", xticks: ks, yfmt: v2 => "×" + fmt(v2, 1), xname: "k", ymin: 0, h: 220 });
    race(false);
  }
  let raf = 0;
  function race(animate) {
    cancelAnimationFrame(raf);
    const { a, k, c, v } = sparams(), STEPS = 36;
    const passes = C.simulatePasses(a, k, 400, 11), cost = 1 + c * k + v * k;
    const lanes = $("s-lanes");
    lanes.innerHTML = `<div class="lane"><span class="name">plain</span><span class="track" id="lane-p"></span><span class="count" id="cnt-p"></span></div>
      <div class="lane"><span class="name">speculative</span><span class="track" id="lane-s"></span><span class="count" id="cnt-s"></span></div>`;
    const t0 = performance.now(), dur = animate ? 4000 : 0;
    function frame(now) {
      const t = dur ? Math.min(1, Math.max(0, now - t0) / dur) * STEPS : STEPS;
      const np = Math.floor(t);
      $("lane-p").innerHTML = '<i class="tok plain"></i>'.repeat(np);
      let used = 0, made = 0, html = "";
      for (const p of passes) {
        if (used + cost > t + 1e-9) break;
        used += cost; made += p.accepted + 1;
        html += '<i class="tok ok"></i>'.repeat(p.accepted) + '<i class="tok bad"></i>'.repeat(p.drafted - p.accepted) + '<i class="tok fix"></i>';
      }
      $("lane-s").innerHTML = html;
      $("cnt-p").textContent = `${np} tokens`;
      $("cnt-s").textContent = `${made} tokens · ×${fmt(made / Math.max(np, 1), 2)}`;
      if (dur && t < STEPS) raf = requestAnimationFrame(frame);
    }
    raf = requestAnimationFrame(frame);
  }
  $("s-run").addEventListener("click", () => race(true));
  ["s-a", "s-k", "s-c", "s-v"].forEach(id => $(id).addEventListener("input", () => { $("s-preset").value = ""; renderSpec(); }));
  $("s-preset").addEventListener("input", () => {
    const p = JSON.parse($("s-preset").value || "null");
    if (!p) return;
    $("s-a").value = p[0]; $("s-c").value = p[1]; $("s-k").value = p[2]; renderSpec();
  });
  function fillPresets() {
    const opts = [['', "choose…"]].concat(PRESETS.map(p => [JSON.stringify([p[1], p[2], p[3]]), p[0]]));
    for (const d of drafterSummary()) {
      if (d.alpha > 0.05) opts.push([JSON.stringify([+d.alpha.toFixed(2), +Math.min(0.6, d.c).toFixed(2), d.k]), `measured: ${d.name}`]);
    }
    $("s-preset").innerHTML = opts.map(o => `<option value='${o[0]}'>${o[1]}</option>`).join("");
  }

  // exactness
  const PX = [0.40, 0.25, 0.15, 0.10, 0.06, 0.04];
  function renderExact(seed) {
    const m = +$("x-mis").value;
    $("x-mis-o").textContent = fmt(m, 2);
    const rev = PX.slice().reverse(), q = PX.map((p, i) => (1 - m) * p + m * rev[i]);
    const N = 20000, r = C.exactness(PX, q, N, seed || 3);
    const W = 560, H = 190, L = 34, B = 34, T = 8, s = svg($("x-chart"), W, H);
    const max = Math.max(...PX, ...q, ...r.freq) * 1.1, gw = (W - L - 10) / 6, bw = gw / 3.6;
    for (const v of nice(0, max, 4)) {
      const y = H - B - v / max * (H - T - B);
      el(s, "line", { x1: L, x2: W - 10, y1: y, y2: y, class: "grid" });
      el(s, "text", { x: L - 5, y: y + 4, "text-anchor": "end" }, fmt(v, 1));
    }
    const sets = [["drafter q", q, css("--ink-3")], ["big model p", PX, COL(0)], ["emitted", r.freq, COL(1)]];
    for (let i = 0; i < 6; i++) {
      sets.forEach(([name, vals, col], j) => {
        const h = vals[i] / max * (H - T - B), x = L + i * gw + gw * 0.12 + j * bw;
        hover(el(s, "rect", { x, y: H - B - h, width: bw - 2, height: Math.max(h, 0.5), rx: 2, fill: col }), `token ${i}<br>${name}: ${fmt(vals[i], 3)}`);
      });
      el(s, "text", { x: L + i * gw + gw / 2, y: H - B + 15, "text-anchor": "middle" }, `token ${i}`);
    }
    sets.forEach(([name, , col], j) => {
      el(s, "rect", { x: L + j * 120, y: H - 11, width: 10, height: 10, rx: 2, fill: col });
      el(s, "text", { x: L + j * 120 + 14, y: H - 2 }, name);
    });
    const tv = 0.5 * r.freq.reduce((acc, f, i) => acc + Math.abs(f - PX[i]), 0);
    $("x-note").textContent = `acceptance ${fmt(r.acceptance, 3)} (theory Σ min(p, q) = ${fmt(r.theory, 3)}) · distance between emitted and p: ${fmt(tv, 3)} (sampling noise ≈ 0.01)`;
  }
  $("x-mis").addEventListener("input", () => renderExact());
  $("x-run").addEventListener("click", () => renderExact(1 + Math.floor(Math.random() * 1e6)));

  function drafterSummary() {
    const h = DATA.spec && DATA.spec.head_to_head;
    if (!h) return [];
    const by = {};
    for (const key in h) {
      const name = key.split(" | ")[1], r = h[key];
      (by[name] = by[name] || []).push(r);
    }
    const avg = (rs, f) => rs.reduce((a, r) => a + f(r), 0) / rs.length;
    return Object.entries(by).map(([name, rs]) => ({
      name, n: rs.length, k: rs[0].k || DATA.spec.k || 4, speedup: avg(rs, r => r.speedup), alpha: avg(rs, r => r.alpha),
      tpp: avg(rs, r => r.tokens_per_pass), identical: rs.filter(r => r.identical === true || r.identical === "True").length,
      c: avg(rs, r => (r.draft_ms_per_pass || 0) / (r.k || DATA.spec.k || 4) / (r.plain_ms || 1))
    }));
  }
  function renderMeasuredSpec() {
    const S = drafterSummary();
    if (!S.length) { empty($("m-table"), "no speculative decoding results loaded"); empty($("m-dots"), "–"); return; }
    $("m-target").textContent = `target ${(DATA.spec.target || "").split("/").pop()}, k = ${DATA.spec.k}`;
    $("m-table").innerHTML = `<table class="t"><tr><th>drafter</th><th class="n">speedup</th><th class="n">α</th><th class="n">tok/pass</th><th class="n">c</th></tr>`
      + S.sort((x, y) => y.speedup - x.speedup).map(d => `<tr><td>${d.name}</td><td class="n">×${fmt(d.speedup, 2)}</td><td class="n">${fmt(d.alpha, 2)}</td><td class="n">${fmt(d.tpp, 2)}</td><td class="n">${fmt(d.c, 2)}</td></tr>`).join("") + "</table>"
      + (DATA.spec.big_target ? `<p class="muted"><b>With a 1.7B target</b> (the 135M drafter is cheap next to it, so guessing pays more): ` + bigTarget(DATA.spec.big_target) + "</p>" : "");
    // dots
    const h = DATA.spec.head_to_head, tasks = [...new Set(Object.keys(h).map(k2 => k2.split(" | ")[0]))];
    const drafters = [...new Set(Object.keys(h).map(k2 => k2.split(" | ")[1]))];
    const W = 1100, rowH = 34, L = 100, R = 30, T = 8, B = 46, H = tasks.length * rowH + T + B, s = svg($("m-dots"), W, H);
    const vals = Object.values(h).map(r => r.speedup), x0 = Math.min(0.2, ...vals) , x1 = Math.max(2.2, ...vals);
    const X = v => L + (v - x0) / (x1 - x0) * (W - L - R);
    for (const v of nice(x0, x1, 8)) {
      el(s, "line", { x1: X(v), x2: X(v), y1: T, y2: H - B, class: "grid" });
      el(s, "text", { x: X(v), y: H - B + 15, "text-anchor": "middle" }, "×" + (+v.toFixed(2)));
    }
    el(s, "line", { x1: X(1), x2: X(1), y1: T, y2: H - B, stroke: css("--ink"), "stroke-width": 1.2 });
    tasks.forEach((t, i) => {
      const y = T + i * rowH + rowH / 2;
      el(s, "text", { x: L - 10, y: y + 4, "text-anchor": "end" }, t);
      drafters.forEach((d, j) => {
        const r = h[`${t} | ${d}`]; if (!r) return;
        const dot = el(s, "circle", { cx: X(r.speedup), cy: y + (j - (drafters.length - 1) / 2) * 4, r: 6, fill: COL(j), stroke: css("--panel"), "stroke-width": 1.5 });
        hover(dot, `<b>${d}</b> · ${t}<br>×${fmt(r.speedup, 2)} · α ${fmt(r.alpha, 2)} · ${fmt(r.tokens_per_pass, 2)} tok/pass<br>plain ${fmt(r.plain_tok_s)} → ${fmt(r.spec_tok_s)} tok/s<br>identical output: ${r.identical}`);
      });
    });
    let lx = L;
    drafters.forEach((d, j) => {
      el(s, "circle", { cx: lx + 5, cy: H - 12, r: 5, fill: COL(j) });
      el(s, "text", { x: lx + 14, y: H - 8 }, d);
      lx += 30 + d.length * 6.6;
    });
  }

  // ================================================================== ATTENTION
  // name, layers, KV heads, head dim, params (B), MLA latent per layer
  const KVM = [["Llama-2-7B (MHA)", 32, 32, 128, 6.7], ["Llama-3.1-8B (GQA 8)", 32, 8, 128, 8.0], ["Qwen2.5-7B (GQA 4)", 28, 4, 128, 7.6],
               ["Llama-3.3-70B (GQA 8)", 80, 8, 128, 70.6], ["DeepSeek-V3 (MLA)", 61, 0, 0, 671, 576], ["SmolLM2-360M (GQA 5)", 32, 5, 64, 0.36]];
  function renderKV() {
    const m = KVM[+$("k-model").value], ctx = Math.pow(2, 10 + +$("k-ctx").value), bits = +$("k-bits").value, win = +$("k-win").value;
    const users = Math.pow(2, +$("k-users").value);
    $("k-ctx-o").textContent = ctx >= 1048576 ? "1M" : (ctx / 1024) + "k"; $("k-users-o").textContent = users;
    const per = C.kvBytesPerToken(m[1], m[2], m[3], bits, m[5]);
    const kept = win ? Math.min(ctx, win + 4) : ctx;
    const kv = per * kept * users, wts = m[4] * 1e9 * 2;
    const ms = C.decodeMs(wts, per * kept, 3350);
    $("k-stats").innerHTML = stat("KV per token", fmt(per / 1024, 0) + " KB", `${bits}-bit`) + stat("KV cache", fmt(kv / 1e9, 1) + " GB", `${users} × ${$("k-ctx-o").textContent} tokens`)
      + stat("weights", fmt(wts / 1e9, 1) + " GB", "16-bit") + stat("decode, H100", fmt(ms, 1) + " ms", "per token, 1 user");
    hbars($("k-bars"), [{ name: "weights", value: wts / 1e9, label: fmt(wts / 1e9, 1) + " GB", color: css("--ink-3") },
                        { name: "KV cache", value: kv / 1e9, label: fmt(kv / 1e9, 1) + " GB" + (kv > wts ? `  (${fmt(kv / wts, 1)}× the weights)` : ""), color: COL(1) }], { left: 90, rowH: 30 });
    $("k-note").textContent = m[5] ? "MLA caches one 576-number latent per layer (512 + a 64-dim RoPE key) instead of keys and values for 128 heads."
      : win ? `Only the last ${win.toLocaleString()} tokens plus 4 sink tokens are kept: the cache stops growing.` : "Every token's keys and values are kept for every layer.";
  }
  ["k-model", "k-ctx", "k-bits", "k-win", "k-users"].forEach(id => $(id).addEventListener("input", renderKV));

  function bigTarget(bt) {
    const tasks = {};
    for (const [k2, r] of Object.entries(bt)) { const [task, who] = k2.split(" | "); (tasks[task] = tasks[task] || []).push(`${who.replace(/ \(.*\)/, "")} ×${fmt(r.speedup, 2)}`); }
    return Object.entries(tasks).map(([t, xs]) => `${t}: ${xs.join(", ")}`).join(" · ");
  }

  function renderAttention() {
    const A = DATA.attn;
    if (!A || !A.variants) { empty($("a-frontier"), "no attention results loaded"); $("a-findings").innerHTML = ""; return; }
    $("a-dense").textContent = `dense perplexity ${fmt(A.dense_ppl, 2)} · ${(A.target || "").split("/").pop()}, context ${A.ctx}`;
    const V = A.variants, groups = {};
    for (const n in V) if (V[n].series) (groups[V[n].series] = groups[V[n].series] || []).push(Object.assign({ name: n }, V[n]));
    const series = Object.entries(groups).map(([name, rs]) => {
      rs.sort((a, b) => Math.min(a.kv_frac, a.keys_frac) - Math.min(b.kv_frac, b.keys_frac));
      return { name, xs: rs.map(r => Math.min(r.kv_frac, r.keys_frac)), ys: rs.map(r => Math.min(r.ppl / A.dense_ppl, 3)),
               labels: rs.map(r => r.ppl / A.dense_ppl > 3 ? "" : r.short), tips: rs.map(r => `${r.name}: perplexity ${fmt(r.ppl, 2)}${r.ppl / A.dense_ppl > 3 ? " (off the chart)" : ""}`) };
    });
    lines($("a-frontier"), series, { logx: true, logy: true, ymin: 0.98, ymax: 3, yticks: [1, 1.25, 1.5, 2, 3], xticks: [0.03, 0.06, 0.125, 0.25, 0.5, 1],
      xfmt: v => v < 1 ? v.toString().replace(/^0/, "") : "1", yfmt: v => v >= 3 ? "≥3" : fmt(v, v < 1.3 ? 2 : 1), hline: 1, xlab: "fraction of KV kept or keys read", ylab: "perplexity ÷ dense (clipped at 3)",
      xname: "fraction", right: 30, h: 330, nolabels: true });
    $("a-legend").innerHTML = series.map((d, i) => `<span><i class="sw" style="background:${COL(i)}"></i>${d.name}</span>`).join("");
    const pick = (re) => Object.entries(V).find(([n]) => re.test(n));
    const rows = [[/^KV int8 \(KIVI/, "2× less KV"], [/^KV int4 \(KIVI/, "4× less KV"], [/^KV int4 \(keys per token/, "4× less KV, naive grouping"],
                  [/^KV int2 \(KIVI/, "8× less KV"], [/^window \d+ \+ 4 sinks/, "bounded cache"], [/^window \d+$/, "bounded cache, no sinks"],
                  [/\+ sink block$/, "reads a few blocks"], [/no sink block$/, "same, without the first block"], [/^top-/, "oracle selector"],
                  [/^latent KV rank (3|2)/, "latent KV"], [/KV heads/, "averaged heads"]];
    $("a-findings").innerHTML = "<tr><th>variant</th><th>saves</th><th class='n'>perplexity</th></tr>" + rows.map(([re, what]) => {
      const hit = Object.entries(V).filter(([n]) => re.test(n)).pop();
      if (!hit) return "";
      const r = hit[1], rel = r.ppl / A.dense_ppl - 1;
      return `<tr><td>${hit[0]}</td><td>${what}</td><td class="n">${fmt(r.ppl, r.ppl > 100 ? 0 : 2)} (${rel >= 0 ? "+" : ""}${fmt(100 * rel, rel > 1 ? 0 : 1)}%)</td></tr>`;
    }).join("");
    void pick;
  }

  // ================================================================== DATA
  function kind(j) { return j.ladder ? "lift" : j.head_to_head || j.verify_cost ? "spec" : j.variants ? "attn" : null; }
  function setData(d, label) {
    DATA = { lift: d.lift || null, spec: d.spec || null, attn: d.attn || null };
    SOURCE = label;
    $("src-label").textContent = label;
    fillSelects(); fillPresets(); renderAll();
  }
  function renderAll() { renderLadder(); renderSpec(); renderExact(); renderMeasuredSpec(); renderKV(); renderAttention(); }
  function loadFiles(files) {
    const next = Object.assign({}, DATA), names = [];
    Promise.all([...files].map(f => f.text().then(t => {
      try { const j = JSON.parse(t), k = j.lift || j.spec || j.attn ? "all" : kind(j);
        if (k === "all") Object.assign(next, j); else if (k) next[k] = j; else throw new Error("not a pocketinfer results file");
        names.push(`${f.name} ✓`);
      } catch (e) { names.push(`${f.name} ✗ (${e.message})`); }
    }))).then(() => {
      setData(next, "your results: " + names.filter(n => n.endsWith("✓")).map(n => n.slice(0, -2)).join(", "));
      $("loaded").innerHTML = names.join("<br>");
    });
  }
  $("file").addEventListener("change", e => loadFiles(e.target.files));
  const drop = $("drop");
  drop.addEventListener("dragover", e => { e.preventDefault(); drop.classList.add("over"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("over"));
  drop.addEventListener("drop", e => { e.preventDefault(); drop.classList.remove("over"); loadFiles(e.dataTransfer.files); });
  $("reset").addEventListener("click", () => { if (REF) setData(REF, refLabel()); $("loaded").innerHTML = ""; });
  const refLabel = () => `reference: ${REF && REF.lift ? REF.lift.hardware : "CPU"}, measured ${REF && REF.measured ? REF.measured : ""}`;

  $("k-model").innerHTML = KVM.map((m, i) => `<option value="${i}" ${i === 1 ? "selected" : ""}>${m[0]}</option>`).join("");
  fillSelects(); fillPresets();
  $("s-preset").value = "";
  fetch("inference-lift.json").then(r => r.json()).then(j => { REF = j; setData(j, refLabel()); })
    .catch(() => { setData({}, "reference measurements unavailable: load your own"); });
  const h = location.hash.slice(1);
  if (["ladder", "spec", "attn", "yours"].includes(h)) show(h);
  window.addEventListener("resize", () => { tip.style.display = "none"; });
  void SOURCE;
})();

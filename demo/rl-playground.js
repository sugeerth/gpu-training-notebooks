// RL Playground: the interactive layer. All the RL itself lives in rl-core.js (tested against pocketrl).
(function () {
  "use strict";
  const C = window.RLCore;
  const $ = id => document.getElementById(id);
  const PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"];
  const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const dark = () => matchMedia("(prefers-color-scheme: dark)").matches;
  const SVGNS = "http://www.w3.org/2000/svg";
  const el = (tag, attrs = {}, text) => {
    const e = document.createElementNS(SVGNS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (text != null) e.textContent = text;
    return e;
  };
  const fmt = (v, d = 2) => (v >= 0 ? "" : "−") + Math.abs(v).toFixed(d);

  // ---------------------------------------------------------------- tabs
  document.querySelectorAll("#modes button").forEach(b => b.addEventListener("click", () => {
    document.querySelectorAll("#modes button").forEach(x => x.setAttribute("aria-pressed", x === b));
    document.querySelectorAll(".pane").forEach(p => p.classList.toggle("on", p.id === "pane-" + b.dataset.pane));
    location.hash = b.dataset.pane;
    if (b.dataset.pane === "grid" && G.rows) { sizeCanvas(); drawGrid(); }
  }));

  // diverging scale: red (bad) — neutral — blue (good)
  function mix(a, b, t) {
    const p = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16));
    const x = p(a), y = p(b);
    return "rgb(" + x.map((v, i) => Math.round(v + (y[i] - v) * t)).join(",") + ")";
  }
  function div(v, span) {
    const t = Math.max(-1, Math.min(1, v / span)), mid = dark() ? "#2a3236" : "#efefef";
    return t >= 0 ? mix(mid, PAL[0], t) : mix(mid, PAL[7], -t);
  }

  // ================================================================== GRID WORLD
  const G = {
    rows: null, env: null, learner: null, V: null, sweeps: 0, delta: 0, best: null, playing: false, hover: -1,
  };
  const SPEEDS = [[8, 1], [3, 1], [1, 2], [1, 8], [1, 40], [1, 200], [1, 2000]];   // [frames per tick, steps per tick]
  const SPEED_NAMES = ["slow", "walk", "jog", "run", "fast", "faster", "max"];
  const mapSel = $("g-map");
  Object.keys(C.MAPS).forEach(k => mapSel.append(new Option(k.replace("_", " "), k)));
  mapSel.value = "lava";

  const opt = () => ({ alpha: +$("g-alpha").value, gamma: +$("g-gamma").value, eps: +$("g-eps").value, slip: +$("g-slip").value });
  function buildEnv() {
    G.env = new C.Grid(G.rows.map(r => r.join("")), { slip: opt().slip, maxSteps: 200 });
  }
  function resetLearner() {
    buildEnv();
    const o = opt(), m = $("g-method").value;
    G.learner = m === "vi" ? null : new C.TDLearner(G.env, m, { ...o, seed: 1 });
    G.V = new Array(G.env.n).fill(0); G.sweeps = 0; G.delta = 0; G.viHist = [];
    G.best = bestReturn();
    updateStats(); drawGrid(); drawChart(); explain();
  }
  function loadMap() {
    G.rows = C.MAPS[mapSel.value].map(r => r.split(""));
    sizeCanvas(); resetLearner();
  }
  // What a perfect agent would score: plan with value iteration, walk the greedy path without slipping.
  function bestReturn() {
    const env = new C.Grid(G.rows.map(r => r.join("")), { maxSteps: 200 });
    if (env.start == null) return null;
    const { V } = C.valueIteration(env, opt().gamma, 300);
    const Q = C.qFromV(env, V, opt().gamma);
    let s = env.start, total = 0;
    for (let t = 0; t < env.maxSteps; t++) {
      const a = Q[s].indexOf(Math.max(...Q[s]));
      const [s2, rw, done] = env.move(s, a);
      total += rw; s = s2;
      if (done) return total;
    }
    return null;                                     // the goal can't be reached
  }

  const cv = $("g-canvas"), ctx = cv.getContext("2d");
  let cell = 60, ox = 0, oy = 0;
  function sizeCanvas() {
    const H = G.rows.length, W = G.rows[0].length, dpr = window.devicePixelRatio || 1;
    const cssW = cv.clientWidth || 700;
    cell = Math.min(84, Math.floor(cssW / W));
    const cssH = cell * H;
    cv.style.height = cssH + "px";
    cv.width = Math.round(cssW * dpr); cv.height = Math.round(cssH * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ox = Math.floor((cssW - cell * W) / 2); oy = 0;
  }
  function currentQ() {
    if (G.learner) return G.learner.Q;
    return C.qFromV(G.env, G.V, opt().gamma);
  }
  function drawGrid() {
    if (!G.env || !cv.clientWidth) return;
    const env = G.env, Q = currentQ(), view = $("g-view").value;
    const ink = css("--ink"), ground = css("--panel"), wall = dark() ? "#4a565c" : "#3a3a3a";
    ctx.clearRect(0, 0, cv.width, cv.height);
    ctx.fillStyle = ground; ctx.fillRect(0, 0, cv.width, cv.height);
    let span = 0.05;
    for (let s = 0; s < env.n; s++) if (!env.blocked(s) && !env.terminal(s)) for (const q of Q[s]) span = Math.max(span, Math.abs(q));
    const trailSet = new Set(G.learner ? G.learner.trail : []);
    for (let s = 0; s < env.n; s++) {
      const [r, c] = env.rc(s), x = ox + c * cell, y = oy + r * cell, ch = env.cell(s);
      if (ch === "#") { ctx.fillStyle = wall; ctx.fillRect(x, y, cell, cell); continue; }
      if (ch === "G" || ch === "L" || ch === "C") {
        ctx.fillStyle = ch === "G" ? PAL[2] : PAL[7]; ctx.globalAlpha = ch === "C" ? 0.55 : 0.9;
        ctx.fillRect(x, y, cell, cell); ctx.globalAlpha = 1;
        ctx.fillStyle = "#fff"; ctx.font = `${Math.round(cell * 0.42)}px system-ui`; ctx.textAlign = "center"; ctx.textBaseline = "middle";
        ctx.fillText(ch === "G" ? "★" : "≈", x + cell / 2, y + cell / 2 + 1);
        continue;
      }
      const q = Q[s], cx = x + cell / 2, cy = y + cell / 2;
      if (view === "q") {
        const corners = [[[x, y], [x + cell, y]], [[x + cell, y], [x + cell, y + cell]], [[x + cell, y + cell], [x, y + cell]], [[x, y + cell], [x, y]]];
        for (let a = 0; a < 4; a++) {
          ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(...corners[a][0]); ctx.lineTo(...corners[a][1]); ctx.closePath();
          ctx.fillStyle = div(q[a], span); ctx.fill();
          ctx.strokeStyle = ground; ctx.lineWidth = 1; ctx.stroke();
        }
      } else {
        const v = Math.max(...q);
        ctx.fillStyle = div(v, span); ctx.fillRect(x, y, cell, cell);
        if (Math.max(...q) - Math.min(...q) > 1e-6) {                  // no arrow until one move is actually better
          const a = q.indexOf(v), d = [[0, -1], [1, 0], [0, 1], [-1, 0]][a], L = cell * 0.2;
          ctx.strokeStyle = ink; ctx.fillStyle = ink; ctx.lineWidth = 2; ctx.beginPath();
          ctx.moveTo(cx - d[0] * L, cy - d[1] * L); ctx.lineTo(cx + d[0] * L, cy + d[1] * L); ctx.stroke();
          ctx.beginPath(); const hx = cx + d[0] * L, hy = cy + d[1] * L, w = cell * 0.1;
          ctx.moveTo(hx + d[0] * w, hy + d[1] * w); ctx.lineTo(hx - d[1] * w, hy + d[0] * w); ctx.lineTo(hx + d[1] * w, hy - d[0] * w); ctx.fill();
        }
        if (cell >= 54) {
          ctx.fillStyle = ink; ctx.font = `10px ${css("--mono")}`; ctx.textAlign = "right"; ctx.textBaseline = "bottom";
          ctx.fillText(fmt(v), x + cell - 4, y + cell - 3);
        }
      }
      if (trailSet.has(s)) { ctx.fillStyle = PAL[1]; ctx.globalAlpha = 0.35; ctx.beginPath(); ctx.arc(cx, cy, cell * 0.08, 0, 7); ctx.fill(); ctx.globalAlpha = 1; }
      if (s === env.start) {
        ctx.fillStyle = ink; ctx.font = `600 ${Math.round(cell * 0.26)}px system-ui`; ctx.textAlign = "left"; ctx.textBaseline = "top";
        ctx.fillText("S", x + 4, y + 3);
      }
    }
    ctx.strokeStyle = ground; ctx.lineWidth = 2;                       // 2px surface gap between cells
    for (let r = 0; r <= env.H; r++) { ctx.beginPath(); ctx.moveTo(ox, oy + r * cell); ctx.lineTo(ox + env.W * cell, oy + r * cell); ctx.stroke(); }
    for (let c = 0; c <= env.W; c++) { ctx.beginPath(); ctx.moveTo(ox + c * cell, oy); ctx.lineTo(ox + c * cell, oy + env.H * cell); ctx.stroke(); }
    if (G.learner) {
      const [r, c] = env.rc(G.learner.s);
      ctx.fillStyle = PAL[1]; ctx.strokeStyle = ground; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.arc(ox + c * cell + cell / 2, oy + r * cell + cell / 2, cell * 0.2, 0, 7); ctx.fill(); ctx.stroke();
    }
    if (G.hover >= 0 && !env.blocked(G.hover)) {
      const [r, c] = env.rc(G.hover);
      ctx.strokeStyle = ink; ctx.lineWidth = 1.5; ctx.strokeRect(ox + c * cell + 1, oy + r * cell + 1, cell - 2, cell - 2);
    }
  }
  function cellAt(ev) {
    const b = cv.getBoundingClientRect(), x = ev.clientX - b.left - ox, y = ev.clientY - b.top - oy;
    const c = Math.floor(x / cell), r = Math.floor(y / cell);
    if (r < 0 || c < 0 || r >= G.rows.length || c >= G.rows[0].length) return null;
    return [r, c];
  }
  let painting = false;
  function paint(ev) {
    const rc = cellAt(ev); if (!rc) return;
    const [r, c] = rc, p = $("g-paint").value;
    if (G.rows[r][c] === p || G.rows[r][c] === "S") return;            // never paint over the start
    if (p === "S") G.rows.forEach(row => row.forEach((ch, i) => { if (ch === "S") row[i] = "."; }));
    G.rows[r][c] = p; resetLearner();
  }
  cv.addEventListener("pointerdown", ev => { painting = true; cv.setPointerCapture(ev.pointerId); paint(ev); });
  cv.addEventListener("pointerup", () => { painting = false; });
  cv.addEventListener("pointerleave", () => { G.hover = -1; $("g-hint").textContent = "click a square to paint it"; drawGrid(); });
  cv.addEventListener("pointermove", ev => {
    if (painting) { paint(ev); return; }
    const rc = cellAt(ev), env = G.env;
    G.hover = rc ? rc[0] * env.W + rc[1] : -1;
    if (rc && !env.blocked(G.hover) && !env.terminal(G.hover)) {
      const q = currentQ()[G.hover];
      $("g-hint").textContent = `Q here: ↑ ${fmt(q[0])}  → ${fmt(q[1])}  ↓ ${fmt(q[2])}  ← ${fmt(q[3])}`;
    } else $("g-hint").textContent = "click a square to paint it";
    if (!G.playing) drawGrid();
  });

  function tick(n) {
    if (!G.learner) {
      const out = C.valueIteration(G.env, opt().gamma, 1, G.V);
      G.V = out.V; G.delta = out.delta; G.sweeps++;
      if (G.env.start != null) G.viHist.push(Math.max(...currentQ()[G.env.start]));
      if (G.delta < 1e-6 && G.playing) toggle(false);
      return;
    }
    for (let i = 0; i < n; i++) G.learner.step();
  }
  let frame = 0;
  function loop() {
    if (!G.playing) return;
    const [every, n] = SPEEDS[+$("g-speed").value];
    if (frame++ % every === 0) { tick(G.learner ? n : 1); updateStats(); drawGrid(); drawChart(); }
    requestAnimationFrame(loop);
  }
  function toggle(on) {
    G.playing = on ?? !G.playing;
    $("g-play").textContent = G.playing ? "❚❚ Pause" : "▶ Play";
    if (G.playing) requestAnimationFrame(loop);
  }
  function runEpisodes(k) {
    if (!G.learner) { tick(k); }
    else { const target = G.learner.episode + k; let guard = 0; while (G.learner.episode < target && guard++ < 400000) G.learner.step(); }
    updateStats(); drawGrid(); drawChart();
  }
  $("g-play").onclick = () => toggle();
  $("g-step").onclick = () => { tick(1); updateStats(); drawGrid(); drawChart(); };
  $("g-ep").onclick = () => runEpisodes(1);
  $("g-100").onclick = () => runEpisodes(100);
  $("g-reset").onclick = () => { toggle(false); resetLearner(); };
  mapSel.onchange = () => { toggle(false); loadMap(); };
  $("g-method").onchange = () => { toggle(false); resetLearner(); };
  $("g-view").onchange = drawGrid;
  for (const k of ["alpha", "gamma", "eps", "slip", "speed"]) {
    const input = $("g-" + k), out = $("o-" + k);
    const show = () => { out.textContent = k === "speed" ? SPEED_NAMES[+input.value] : input.value; };
    show();
    input.addEventListener("input", () => {
      show();
      if (k === "slip") G.env.slip = +input.value;
      if (G.learner && k in { alpha: 1, gamma: 1, eps: 1 }) G.learner[k] = +input.value;
      if (k === "gamma") { G.best = bestReturn(); drawChart(); }
      if (k !== "speed") explain();
    });
  }
  window.addEventListener("resize", () => { if (G.rows) { sizeCanvas(); drawGrid(); } });

  function updateStats() {
    if (!G.learner) {
      $("s-ep").textContent = G.sweeps; $("s-ep-l").textContent = "sweeps";
      const v = G.env.start != null ? Math.max(...currentQ()[G.env.start]) : 0;
      $("s-last").textContent = fmt(v); $("s-last").nextElementSibling.textContent = "value of the start";
      $("s-avg").textContent = G.delta.toExponential(1); $("s-avg").nextElementSibling.textContent = "biggest change (Δ)";
      return;
    }
    const R = G.learner.returns;
    $("s-ep").textContent = G.learner.episode; $("s-ep-l").textContent = "episodes";
    $("s-last").textContent = R.length ? fmt(R[R.length - 1]) : "–"; $("s-last").nextElementSibling.textContent = "last return";
    const last = R.slice(-20);
    $("s-avg").textContent = last.length ? fmt(last.reduce((a, b) => a + b, 0) / last.length) : "–";
    $("s-avg").nextElementSibling.textContent = "avg of last 20";
  }

  function drawChart() {
    const svg = $("g-chart"); svg.replaceChildren();
    const W = 420, H = 130, L = 34, R = 40, T = 10, B = 22, ink3 = css("--ink-3"), line = css("--line-soft");
    const vi = !G.learner, R0 = vi ? G.viHist : G.learner.returns;
    if (!R0.length) {
      svg.append(el("text", { x: W / 2, y: H / 2, "text-anchor": "middle", fill: ink3, "font-size": 11 },
        vi ? "Value of the start square, sweep by sweep. Press Step." : "Return per episode appears here. Press ▶ Play."));
      return;
    }
    const n = R0.length, lo = Math.min(-1, ...R0), hi = Math.max(1, ...R0);
    const X = i => L + (W - L - R) * (n === 1 ? 1 : i / (n - 1)), Y = v => T + (H - T - B) * (hi - v) / (hi - lo);
    for (const v of [lo, 0, hi]) {
      svg.append(el("line", { x1: L, x2: W - R, y1: Y(v), y2: Y(v), stroke: line, "stroke-width": 1 }));
      svg.append(el("text", { x: L - 5, y: Y(v) + 3.5, "text-anchor": "end", fill: ink3, "font-size": 10 }, fmt(v, v % 1 ? 1 : 0)));
    }
    svg.append(el("text", { x: W - R, y: H - 5, "text-anchor": "end", fill: ink3, "font-size": 10 }, vi ? `sweep ${n} · value of S` : `episode ${n}`));
    const step = Math.max(1, Math.floor(n / 400));
    let dots = "";
    for (let i = 0; i < n; i += step) dots += `M${X(i).toFixed(1)},${Y(R0[i]).toFixed(1)}h0.1`;
    svg.append(el("path", { d: dots, stroke: PAL[0], "stroke-opacity": 0.3, "stroke-width": 3, "stroke-linecap": "round" }));
    const w = vi ? 1 : Math.max(5, Math.round(n / 25)); let acc = 0, d = "";
    const sm = R0.map((v, i) => { acc += v; if (i >= w) acc -= R0[i - w]; return acc / Math.min(i + 1, w); });
    for (let i = 0; i < n; i += step) d += (i ? "L" : "M") + X(i).toFixed(1) + "," + Y(sm[i]).toFixed(1);
    d += "L" + X(n - 1).toFixed(1) + "," + Y(sm[n - 1]).toFixed(1);
    svg.append(el("path", { d, fill: "none", stroke: PAL[0], "stroke-width": 2 }));
    svg.append(el("text", { x: W - R + 4, y: Y(sm[n - 1]) + 3.5, fill: css("--ink"), "font-size": 10 }, fmt(sm[n - 1])));
    if (G.best != null && !vi) {
      svg.append(el("line", { x1: L, x2: W - R, y1: Y(G.best), y2: Y(G.best), stroke: ink3, "stroke-dasharray": "4 3", "stroke-width": 1 }));
      svg.append(el("text", { x: L + 4, y: Y(G.best) - 4, fill: ink3, "font-size": 10 }, `best possible ${fmt(G.best)}`));
    }
  }

  const EXPLAIN = {
    q_learning: `<b>Q-learning</b> keeps a score <code>Q(square, move)</code> for every move from every square: the four
      triangles in each square. After each step it nudges the score toward what it just saw plus the <b>best</b> score
      waiting in the next square:
      <div class="eq">Q(s,a) ← Q(s,a) + α · [ r + γ · max Q(s′,·) − Q(s,a) ]</div>
      Watch the blue spread backwards from the ★: good news travels one square per visit. It learns the best path even
      while it explores, so it walks right next to the lava (and sometimes falls in while exploring).`,
    sarsa: `<b>SARSA</b> is Q-learning's careful sibling. It updates toward the move it <b>will actually take</b> next,
      exploration included:
      <div class="eq">Q(s,a) ← Q(s,a) + α · [ r + γ · Q(s′,a′) − Q(s,a) ]</div>
      Because it knows it sometimes stumbles (ε), it learns that squares next to lava are risky and prefers a safer
      route. Try the <b>cliff</b> world with ε = 0.1 and compare the paths.`,
    expected_sarsa: `<b>Expected SARSA</b> averages over what it might do next instead of sampling one move:
      <div class="eq">Q(s,a) ← Q(s,a) + α · [ r + γ · Σ π(a′|s′) Q(s′,a′) − Q(s,a) ]</div>
      Same caution as SARSA, less noise, so it usually learns more smoothly.`,
    vi: `<b>Value iteration</b> doesn't explore at all: it already knows the rules of the world and <b>plans</b>.
      Each sweep updates every square from its neighbours:
      <div class="eq">V(s) ← max over a of Σ p(s′|s,a) · [ r + γ · V(s′) ]</div>
      Press <b>Step</b> a few times and watch value flow out from the ★ one ring per sweep. This is what the learners
      above are trying to discover by trial and error.`,
  };
  function explain() {
    const o = opt(); let extra = "";
    if (o.slip > 0) extra += `<p class="muted">Ice is on: ${Math.round(o.slip * 100)}% of moves slide sideways. Paths move away from the lava.</p>`;
    if (o.gamma < 0.8) extra += `<p class="muted">γ = ${o.gamma}: the agent is impatient, far-away rewards barely count, so value fades quickly away from the ★.</p>`;
    if (G.best == null) extra += `<p class="muted">⚠️ The goal can't be reached from S in this world.</p>`;
    $("g-explain").innerHTML = EXPLAIN[$("g-method").value] + extra;
  }

  // ================================================================== BANDITS
  const AGENTS = [
    ["greedy", "greedy", {}], ["ε-greedy", "eps", { eps: 0.1 }], ["UCB", "ucb", { c: 1 }],
    ["Thompson", "thompson", {}], ["gradient", "gradient", { lr: 0.1 }],
  ];
  const B = { p: [], you: { n: [0, 0, 0, 0, 0], wins: [0, 0, 0, 0, 0], left: 50, regret: 0 }, seed: 1, race: null, anim: 0 };
  const mr = C.rng(Date.now() % 100000);
  function newMachines() {
    const base = [0.15, 0.3, 0.45, 0.55, 0.7].map(p => Math.min(0.92, Math.max(0.05, p + (mr() - 0.5) * 0.12)));
    for (let i = base.length - 1; i > 0; i--) { const j = Math.floor(mr() * (i + 1)); [base[i], base[j]] = [base[j], base[i]]; }
    B.p = base.map(p => Math.round(p * 100) / 100);
    B.you = { n: [0, 0, 0, 0, 0], wins: [0, 0, 0, 0, 0], left: 50, regret: 0 };
    B.race = null; cancelAnimationFrame(B.anim);
    renderMachines(); drawRace(0); drawBeliefs(null); explainBandit();
  }
  function renderMachines() {
    const box = $("b-machines"); box.replaceChildren();
    const reveal = $("b-reveal").checked || B.you.left === 0;
    B.p.forEach((p, i) => {
      const d = document.createElement("div"); d.className = "machine";
      const n = B.you.n[i], w = B.you.wins[i];
      d.innerHTML = `<div>machine ${"ABCDE"[i]}</div><div style="font-size:22px">🍬 ${w}</div><div>${n ? `${w}/${n} = ${(w / n).toFixed(2)}` : "not tried"}</div>
        <div class="secret">${reveal ? "secret " + p.toFixed(2) : ""}</div>`;
      const b = document.createElement("button"); b.textContent = "pull"; b.disabled = B.you.left === 0;
      b.onclick = () => {
        const win = Math.random() < p ? 1 : 0;
        B.you.n[i]++; B.you.wins[i] += win; B.you.left--; B.you.regret += Math.max(...B.p) - p;
        b.animate?.([{ transform: "scale(.94)" }, { transform: "scale(1)" }], 160);
        renderMachines(); explainBandit();
      };
      d.append(b); box.append(d);
    });
    const tot = B.you.wins.reduce((a, b) => a + b, 0);
    $("b-you").textContent = tot; $("b-left").textContent = B.you.left; $("b-regret").textContent = B.you.regret.toFixed(1);
  }
  $("b-reveal").onchange = renderMachines;
  $("b-new").onclick = newMachines;

  function race() {
    const T = 1000, RUNS = 60, out = {};
    let thompsonSnaps = null;
    for (const [name, kind, o] of AGENTS) {
      const reg = new Float64Array(T);
      for (let run = 0; run < RUNS; run++) {
        const ag = new C.BanditAgent(kind, B.p.length, { ...o, seed: 1000 * run + 17 }), env = C.rng(run * 7919 + 3);
        let cum = 0; const best = Math.max(...B.p), snaps = [];
        for (let t = 0; t < T; t++) {
          const a = ag.act(), rw = env() < B.p[a] ? 1 : 0;
          ag.update(a, rw); cum += best - B.p[a]; reg[t] += cum / RUNS;
          if (kind === "thompson" && run === 0 && (t < 50 || t % 10 === 9)) snaps.push([t + 1, ag.a.slice(), ag.b.slice()]);
        }
        if (kind === "thompson" && run === 0) thompsonSnaps = snaps;
      }
      out[name] = reg;
    }
    B.race = { T, curves: out, snaps: thompsonSnaps };
    const t0 = performance.now(), dur = 2600;
    const step = now => {
      const f = Math.min(1, (now - t0) / dur), t = Math.max(2, Math.round(T * f * f));
      drawRace(t); drawBeliefs(t);
      if (f < 1) B.anim = requestAnimationFrame(step); else explainBandit();
    };
    cancelAnimationFrame(B.anim); B.anim = requestAnimationFrame(step);
  }
  $("b-race").onclick = race;

  function drawRace(tShow) {
    const svg = $("b-chart"); svg.replaceChildren();
    const W = 440, H = 250, L = 38, R = 78, T = 12, Bm = 26, ink = css("--ink"), ink3 = css("--ink-3"), line = css("--line-soft");
    if (!B.race) {
      svg.append(el("text", { x: W / 2, y: H / 2, "text-anchor": "middle", fill: ink3, "font-size": 11 },
        "Press “Race the algorithms” to watch five strategies play 1,000 pulls."));
      return;
    }
    const { T: N, curves } = B.race;
    const ymax = Math.max(5, ...Object.values(curves).map(c => c[N - 1])) * 1.05;
    const X = t => L + (W - L - R) * t / N, Y = v => T + (H - T - Bm) * (1 - v / ymax);
    const ticks = ymax > 100 ? [0, 50, 100, 150, 200].filter(v => v < ymax) : [0, 10, 20, 30, 40, 50, 60, 80].filter(v => v < ymax);
    for (const v of ticks) {
      svg.append(el("line", { x1: L, x2: W - R, y1: Y(v), y2: Y(v), stroke: line }));
      svg.append(el("text", { x: L - 5, y: Y(v) + 3.5, "text-anchor": "end", fill: ink3, "font-size": 10 }, v));
    }
    for (const t of [0, 250, 500, 750, 1000]) svg.append(el("text", { x: X(t), y: H - 8, "text-anchor": "middle", fill: ink3, "font-size": 10 }, t));
    svg.append(el("text", { x: L, y: T - 2, fill: ink3, "font-size": 10 }, "candy missed vs. always picking the best machine"));
    const ends = [];
    AGENTS.forEach(([name], i) => {
      const c = curves[name]; let d = "";
      for (let t = 0; t < tShow; t += 4) d += (t ? "L" : "M") + X(t + 1).toFixed(1) + "," + Y(c[t]).toFixed(1);
      d += "L" + X(tShow).toFixed(1) + "," + Y(c[tShow - 1]).toFixed(1);
      svg.append(el("path", { d, fill: "none", stroke: PAL[i], "stroke-width": 2 }));
      ends.push({ y: Y(c[tShow - 1]), x: X(tShow), name, v: c[tShow - 1], i });
    });
    ends.sort((a, b) => a.y - b.y);
    for (let k = 1; k < ends.length; k++) ends[k].ly = Math.max(ends[k].y, (ends[k - 1].ly ?? ends[k - 1].y) + 12);
    ends[0].ly = ends[0].y;
    for (const e of ends) {
      svg.append(el("circle", { cx: e.x, cy: e.y, r: 3, fill: PAL[e.i] }));
      svg.append(el("text", { x: e.x + 6, y: e.ly + 3.5, fill: ink, "font-size": 10 }, `${e.name} ${e.v.toFixed(0)}`));
    }
    if (B.you.left < 50) {
      const used = 50 - B.you.left;
      svg.append(el("circle", { cx: X(used), cy: Y(B.you.regret), r: 5, fill: "none", stroke: ink, "stroke-width": 2 }));
      svg.append(el("text", { x: X(used) + 8, y: Y(B.you.regret) - 8, fill: ink, "font-size": 10, "font-weight": 600,
        stroke: css("--panel"), "stroke-width": 3, "paint-order": "stroke" }, `you (50 pulls) ${B.you.regret.toFixed(1)}`));
    }
  }

  function betaPdf(x, a, b) {
    const lg = z => {                                // Lanczos log-gamma
      const g = [676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059,
        12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7];
      let s = 0.99999999999980993; z -= 1;
      for (let i = 0; i < 8; i++) s += g[i] / (z + i + 1);
      const t = z + 7.5; return 0.5 * Math.log(2 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(s);
    };
    return Math.exp((a - 1) * Math.log(x) + (b - 1) * Math.log(1 - x) - (lg(a) + lg(b) - lg(a + b)));
  }
  function drawBeliefs(tShow) {
    const svg = $("b-beliefs"); svg.replaceChildren();
    if (!B.race || tShow == null) return;
    const snap = [...B.race.snaps].reverse().find(s => s[0] <= tShow) || B.race.snaps[0];
    const [t, A, Bb] = snap, W = 440, H = 150, L = 38, R = 78, T = 18, Bm = 20, ink3 = css("--ink-3");
    const X = x => L + (W - L - R) * x;
    const curves = A.map((a, i) => { const pts = []; for (let k = 1; k < 100; k++) pts.push([k / 100, betaPdf(k / 100, a, Bb[i])]); return pts; });
    const ymax = Math.min(14, Math.max(4, ...curves.flat().map(p => p[1])));
    const Y = v => T + (H - T - Bm) * (1 - Math.min(v, ymax) / ymax);
    svg.append(el("text", { x: L, y: 11, fill: ink3, "font-size": 10 }, `Thompson's beliefs after ${t} pulls · ticks = true chance · green = best`));
    svg.append(el("line", { x1: L, x2: W - R, y1: Y(0), y2: Y(0), stroke: css("--line") }));
    for (const x of [0, 0.25, 0.5, 0.75, 1]) svg.append(el("text", { x: X(x), y: H - 5, "text-anchor": "middle", fill: ink3, "font-size": 10 }, x));
    curves.forEach((pts, i) => {
      const color = i === B.p.indexOf(Math.max(...B.p)) ? PAL[2] : css("--ink-3");
      svg.append(el("path", { d: "M" + pts.map(([x, y]) => X(x).toFixed(1) + "," + Y(y).toFixed(1)).join("L"), fill: "none", stroke: color, "stroke-width": 2 }));
      svg.append(el("line", { x1: X(B.p[i]), x2: X(B.p[i]), y1: Y(0), y2: Y(0) + 5, stroke: color, "stroke-width": 2 }));
      const peak = pts.reduce((m, p) => p[1] > m[1] ? p : m);
      svg.append(el("text", { x: X(peak[0]), y: Math.max(T + 8, Y(peak[1]) - 4), "text-anchor": "middle", fill: css("--ink"), "font-size": 10,
        stroke: css("--panel"), "stroke-width": 3, "paint-order": "stroke" }, "ABCDE"[i]));
    });
  }
  function explainBandit() {
    let h = `<p>This is the <b>explore or exploit</b> dilemma, the first idea in RL. Pull the machine that looks best
      (exploit) and you may never discover a better one; keep trying others (explore) and you waste pulls.</p>
      <ul><li><b>greedy</b> always exploits: it can lock onto a bad machine forever.</li>
      <li><b>ε-greedy</b> explores at random 10% of the time, forever.</li>
      <li><b>UCB</b> adds a bonus for machines it's unsure about: "optimism in the face of uncertainty".</li>
      <li><b>Thompson sampling</b> keeps a belief curve per machine (below) and pulls in proportion to the chance each is the best.</li>
      <li><b>gradient</b> learns preferences with a policy gradient and a baseline: the same idea as GRPO, at the smallest possible scale.</li></ul>`;
    if (B.you.left === 0) {
      const tot = B.you.wins.reduce((a, b) => a + b, 0);
      h += `<p><b>You got ${tot} candies in 50 pulls</b> and missed about ${B.you.regret.toFixed(1)} compared with always pulling the best machine
        (${"ABCDE"[B.p.indexOf(Math.max(...B.p))]}, chance ${Math.max(...B.p).toFixed(2)}). Your ring is on the chart.</p>`;
    }
    $("b-explain").innerHTML = h;
  }

  // ================================================================== GROUP ADVANTAGES
  const EST = [
    ["grpo", "GRPO", "Subtract the group mean, divide by the group's spread. Rare successes get huge credit; a group that's all right or all wrong gets zero."],
    ["drgrpo", "Dr. GRPO", "Subtract the mean, don't divide. Easy and hard questions now push with honest, unscaled strength."],
    ["rloo", "RLOO", "Compare each answer with the average of the <i>other</i> seven, so an answer never grades itself."],
    ["qae", "QAE (2025)", "Compare with the 60th-percentile answer, not the mean. On hard questions only the wins move; on easy ones only the losses do: sparse, two-regime updates."],
    ["passk", "Pass@k training (2025)", "Reward the group for <i>any</i> of k = 4 tries being right. Wrong answers are punished gently, which keeps the model exploring different answers."],
  ];
  let answers = [1, 0, 0, 0, 1, 0, 0, 0];
  function renderGroup() {
    const box = $("q-answers"); box.replaceChildren();
    answers.forEach((a, i) => {
      const b = document.createElement("button");
      b.className = a ? "right" : "wrong"; b.textContent = a ? "✓" : "✗";
      b.title = `answer ${i + 1}: ${a ? "right" : "wrong"} (click to flip)`;
      b.onclick = () => { answers[i] = 1 - answers[i]; renderGroup(); };
      box.append(b);
    });
    const all = EST.map(([k]) => C.advantages(k, answers));
    const span = Math.max(1, ...all.flat().map(Math.abs));
    const grid = $("q-grid"); grid.replaceChildren();
    EST.forEach(([k, name, text], j) => {
      const A = all[j], card = document.createElement("div"); card.className = "advcard";
      const W = 200, H = 96, mid = H / 2, bw = W / 8;
      const svg = el("svg", { viewBox: `0 0 ${W} ${H + 12}`, width: "100%", role: "img", "aria-label": `${name} advantages` });
      svg.append(el("line", { x1: 0, x2: W, y1: mid, y2: mid, stroke: css("--line") }));
      A.forEach((v, i) => {
        const h = Math.abs(v) / span * (mid - 6), x = i * bw + 3;
        if (h > 0.4) {
          const r = el("rect", { x, y: v > 0 ? mid - h : mid, width: bw - 6, height: h, rx: 3, fill: v > 0 ? PAL[0] : PAL[7] });
          r.append(el("title", {}, `answer ${i + 1} (${answers[i] ? "right" : "wrong"}): advantage ${fmt(v)}`));
          svg.append(r);
        }
      });
      const vr = A[answers.indexOf(1)], vw = A[answers.indexOf(0)];
      svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
      const sub = [answers.includes(1) ? `each ✓ ${fmt(vr)}` : "", answers.includes(0) ? `each ✗ ${fmt(vw)}` : ""].filter(Boolean).join(" · ");
      const zero = A.every(v => Math.abs(v) < 1e-9);
      const pos = A.filter(v => v > 1e-9).reduce((s, v) => s + v, 0), neg = -A.filter(v => v < -1e-9).reduce((s, v) => s + v, 0);
      card.innerHTML = `<h3>${name}</h3>`;
      card.append(svg);
      const vals = document.createElement("div"); vals.className = "legend"; vals.style.marginTop = "0"; vals.textContent = sub;
      card.append(vals);
      const p = document.createElement("p");
      p.innerHTML = text + (zero ? " <b>Here: no signal at all, this group is wasted compute.</b>"
        : ` <span class="muted">push up ${pos.toFixed(2)} · push down ${neg.toFixed(2)}</span>`);
      card.append(p); grid.append(card);
    });
  }
  document.querySelectorAll("[data-preset]").forEach(b => b.onclick = () => { answers = b.dataset.preset.split("").map(Number); renderGroup(); });

  // ---------------------------------------------------------------- start
  matchMedia("(prefers-color-scheme: dark)").addEventListener?.("change", () => { drawGrid(); drawChart(); renderGroup(); if (B.race) { drawRace(B.race.T); drawBeliefs(B.race.T); } });
  loadMap(); newMachines(); renderGroup();
  const fromHash = document.querySelector(`#modes button[data-pane="${location.hash.slice(1)}"]`);
  if (fromHash) fromHash.click();
})();

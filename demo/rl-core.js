// RL Playground core: the same algorithms as pocketrl (Python), written for the browser.
// Grid worlds (value iteration, Q-learning, SARSA, expected SARSA), bandits (ε-greedy, UCB, Thompson, policy
// gradient) and the group-advantage estimators of GRPO and its successors. No DOM here: tools/test_playground.py
// runs this file under node and checks it against pocketrl.
(function (root) {
  "use strict";

  // ---------------------------------------------------------------- random numbers (seedable)
  function rng(seed) {                       // mulberry32
    let a = seed >>> 0;
    return function () {
      a = (a + 0x6D2B79F5) >>> 0;
      let t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function gamma01(r, k) {                   // Gamma(k, 1) for Thompson's Beta draws (Marsaglia-Tsang)
    if (k < 1) return gamma01(r, k + 1) * Math.pow(r(), 1 / k);
    const d = k - 1 / 3, c = 1 / Math.sqrt(9 * d);
    for (;;) {
      let x, v;
      do {
        const u1 = r(), u2 = r();
        x = Math.sqrt(-2 * Math.log(u1 + 1e-12)) * Math.cos(2 * Math.PI * u2);
        v = 1 + c * x;
      } while (v <= 0);
      v = v * v * v;
      const u = r();
      if (u < 1 - 0.0331 * x ** 4 || Math.log(u) < 0.5 * x * x + d * (1 - v + Math.log(v))) return d * v;
    }
  }
  function beta(r, a, b) { const x = gamma01(r, a); return x / (x + gamma01(r, b)); }

  // ---------------------------------------------------------------- grid world
  const MOVES = [[-1, 0], [0, 1], [1, 0], [0, -1]];
  const MAPS = {
    first_steps: ["S...", ".#.L", "...G"],
    lava: ["S......", ".##.##.", ".#L.L#.", ".#...#.", "...#..G"],
    bridge: ["..........", ".########.", "S........G", "LLLLLLLLLL"],
    cliff: ["............", "............", "............", "SCCCCCCCCCCG"],
    four_rooms: ["....#....", "....#....", "S.......G", "....#....", "##.###.##", "....#....", "....#....", "....#...."],
  };

  class Grid {
    constructor(rows, opts = {}) {
      this.cells = rows.map(r => r.split(""));
      this.H = this.cells.length; this.W = this.cells[0].length;
      this.slip = opts.slip || 0;
      this.stepR = opts.stepReward ?? -0.01; this.goalR = opts.goalReward ?? 1;
      this.lavaR = opts.lavaReward ?? -1; this.cliffR = opts.cliffReward ?? -1;
      this.maxSteps = opts.maxSteps || 200;
      this.findStart();
    }
    findStart() {
      for (let r = 0; r < this.H; r++) for (let c = 0; c < this.W; c++) if (this.cells[r][c] === "S") this.start = r * this.W + c;
    }
    get n() { return this.H * this.W; }
    rc(s) { return [Math.floor(s / this.W), s % this.W]; }
    cell(s) { const [r, c] = this.rc(s); return this.cells[r][c]; }
    terminal(s) { const ch = this.cell(s); return ch === "G" || ch === "L"; }
    blocked(s) { return this.cell(s) === "#"; }
    move(s, a) {                                // deterministic: [next, reward, done]
      const [r, c] = this.rc(s);
      let nr = r + MOVES[a][0], nc = c + MOVES[a][1];
      if (nr < 0 || nr >= this.H || nc < 0 || nc >= this.W || this.cells[nr][nc] === "#") { nr = r; nc = c; }
      const ns = nr * this.W + nc, ch = this.cells[nr][nc];
      if (ch === "G") return [ns, this.goalR, true];
      if (ch === "L") return [ns, this.lavaR, true];
      if (ch === "C") return [this.start, this.cliffR, false];
      return [ns, this.stepR, false];
    }
    transitions(s, a) {
      if (!this.slip) return [[1, ...this.move(s, a)]];
      return [[1 - this.slip, ...this.move(s, a)], [this.slip / 2, ...this.move(s, (a + 1) % 4)],
              [this.slip / 2, ...this.move(s, (a + 3) % 4)]];
    }
    step(s, a, r) {
      if (this.slip && r() < this.slip) a = (a + (r() < 0.5 ? 1 : 3)) % 4;
      return this.move(s, a);
    }
  }

  function valueIteration(env, gamma = 0.95, sweeps = 1, V = null) {
    V = V ? V.slice() : new Array(env.n).fill(0);
    let delta = 0;
    for (let k = 0; k < sweeps; k++) {
      delta = 0;
      for (let s = 0; s < env.n; s++) {          // in place, like pocketrl.grid.value_iteration
        if (env.blocked(s) || env.terminal(s)) continue;
        let best = -Infinity;
        for (let a = 0; a < 4; a++) {
          let q = 0;
          for (const [p, s2, rw, d] of env.transitions(s, a)) q += p * (rw + gamma * V[s2] * (d ? 0 : 1));
          best = Math.max(best, q);
        }
        delta = Math.max(delta, Math.abs(best - V[s]));
        V[s] = best;
      }
    }
    return { V, delta };
  }
  function qFromV(env, V, gamma = 0.95) {
    const Q = [];
    for (let s = 0; s < env.n; s++) {
      Q.push([0, 0, 0, 0].map((_, a) => (env.blocked(s) || env.terminal(s)) ? 0 :
        env.transitions(s, a).reduce((t, [p, s2, rw, d]) => t + p * (rw + gamma * V[s2] * (d ? 0 : 1)), 0)));
    }
    return Q;
  }

  // A learner that advances one environment step at a time, so the page can animate it.
  class TDLearner {
    constructor(env, method = "q_learning", opts = {}) {
      this.env = env; this.method = method;
      this.alpha = opts.alpha ?? 0.5; this.gamma = opts.gamma ?? 0.95; this.eps = opts.eps ?? 0.1;
      this.r = rng(opts.seed ?? 1);
      this.Q = Array.from({ length: env.n }, () => [0, 0, 0, 0]);
      this.returns = []; this.episode = 0;
      this.newEpisode();
    }
    pick(s) {
      if (this.r() < this.eps) return Math.floor(this.r() * 4);
      const q = this.Q[s], m = Math.max(...q), best = [0, 1, 2, 3].filter(a => q[a] === m);
      return best[Math.floor(this.r() * best.length)];
    }
    newEpisode() { this.s = this.env.start; this.t = 0; this.total = 0; this.a = this.pick(this.s); this.trail = [this.s]; }
    step() {                                       // returns true when an episode just ended
      const { env } = this, s = this.s, a = this.a;
      const [s2, rw, done0] = env.step(s, a, this.r);
      this.t++; this.total += rw;
      const done = done0 || this.t >= env.maxSteps, terminal = done0 && env.terminal(s2);
      const a2 = this.pick(s2);
      let target;
      if (this.method === "sarsa") target = rw + this.gamma * this.Q[s2][a2] * (terminal ? 0 : 1);
      else if (this.method === "expected_sarsa") {
        const q = this.Q[s2], m = q.indexOf(Math.max(...q));
        const exp = q.reduce((t, v, i) => t + v * (this.eps / 4 + (i === m ? 1 - this.eps : 0)), 0);
        target = rw + this.gamma * exp * (terminal ? 0 : 1);
      } else target = rw + this.gamma * Math.max(...this.Q[s2]) * (terminal ? 0 : 1);
      this.Q[s][a] += this.alpha * (target - this.Q[s][a]);
      this.s = s2; this.a = a2; this.trail.push(s2);
      if (done) { this.returns.push(this.total); this.episode++; this.newEpisode(); return true; }
      return false;
    }
  }

  // ---------------------------------------------------------------- bandits
  class BanditAgent {
    constructor(kind, k, opts = {}) {
      this.kind = kind; this.k = k; this.r = rng(opts.seed ?? 7);
      this.eps = opts.eps ?? 0.1; this.c = opts.c ?? 1; this.lr = opts.lr ?? 0.1;
      this.n = new Array(k).fill(0); this.q = new Array(k).fill(0);
      this.a = new Array(k).fill(1); this.b = new Array(k).fill(1);
      this.h = new Array(k).fill(0); this.avg = 0; this.t = 0;
    }
    probs() {
      if (this.kind === "gradient") {
        const m = Math.max(...this.h), e = this.h.map(x => Math.exp(x - m)), z = e.reduce((s, x) => s + x, 0);
        return e.map(x => x / z);
      }
      return null;
    }
    argmax(x) { const m = Math.max(...x), best = x.map((v, i) => v === m ? i : -1).filter(i => i >= 0); return best[Math.floor(this.r() * best.length)]; }
    act() {
      const k = this.k;
      if (this.kind === "greedy") return this.argmax(this.q);
      if (this.kind === "eps") return this.r() < this.eps ? Math.floor(this.r() * k) : this.argmax(this.q);
      if (this.kind === "ucb") {
        const z = this.n.indexOf(0); if (z >= 0) return z;
        const T = this.t + 1;
        return this.argmax(this.q.map((q, i) => q + this.c * Math.sqrt(2 * Math.log(T) / this.n[i])));
      }
      if (this.kind === "thompson") return this.argmax(this.a.map((a, i) => beta(this.r, a, this.b[i])));
      const p = this.probs(); let u = this.r(), i = 0;
      for (; i < k - 1; i++) { u -= p[i]; if (u <= 0) break; }
      return i;
    }
    bonus() { const T = this.t + 1; return this.n.map(n => n ? this.c * Math.sqrt(2 * Math.log(T) / n) : 1); }
    update(arm, rw) {
      this.t++; this.n[arm]++; this.q[arm] += (rw - this.q[arm]) / this.n[arm];
      this.a[arm] += rw; this.b[arm] += 1 - rw;
      if (this.kind === "gradient") {
        const p = this.probs(); this.avg += (rw - this.avg) / this.t;
        for (let i = 0; i < this.k; i++) this.h[i] += this.lr * (rw - this.avg) * ((i === arm ? 1 : 0) - p[i]);
      }
    }
  }

  // ---------------------------------------------------------------- group advantages (GRPO and successors)
  function comb(n, k) { if (k < 0 || k > n) return 0; let r = 1; for (let i = 1; i <= k; i++) r = r * (n - k + i) / i; return r; }
  function advantages(kind, R, opts = {}) {
    const G = R.length, mean = R.reduce((s, x) => s + x, 0) / G;
    const sd = Math.sqrt(R.reduce((s, x) => s + (x - mean) ** 2, 0) / (G - 1));   // unbiased, like torch.std
    if (kind === "grpo") return R.map(r => (r - mean) / (sd + 1e-4));
    if (kind === "drgrpo") return R.map(r => r - mean);
    if (kind === "rloo") return R.map(r => r - (mean * G - r) / (G - 1));
    if (kind === "qae") {
      const K = opts.k ?? 0.6, s = R.slice().sort((a, b) => a - b), q = s[Math.floor(K * (G - 1))];
      return R.map(r => r - q);
    }
    if (kind === "passk") {
      const k = opts.passk ?? 4, c = R.filter(r => r > 0).length;
      const Rbar = 1 - comb(G - c, k) / comb(G, k), s = Math.sqrt(Math.max(Rbar * (1 - Rbar), 0));
      if (s < 1e-8) return R.map(() => 0);
      const pos = (1 - Rbar) / s, neg = (1 - Rbar - comb(G - c - 1, k - 1) / comb(G - 1, k - 1)) / s;
      return R.map(r => r > 0 ? pos : neg);
    }
    throw new Error("unknown estimator " + kind);
  }

  const API = { rng, beta, MAPS, Grid, valueIteration, qFromV, TDLearner, BanditAgent, advantages, comb };
  if (typeof module !== "undefined" && module.exports) module.exports = API;
  else root.RLCore = API;
})(typeof self !== "undefined" ? self : this);

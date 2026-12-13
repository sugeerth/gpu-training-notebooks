/* The math behind the Inference Lift page, kept identical to pocketinfer (tools/test_inference_lift.py checks it).
   Runs in the browser (window.InferCore) and in node (module.exports). */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.InferCore = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  // ------------------------------------------------------------------ speculative decoding (pocketinfer/spec.py)
  /** E[tokens per big-model pass] = (1 - a^(k+1)) / (1 - a): accepted guesses plus the one the big model adds. */
  function expectedTokens(alpha, k) {
    return alpha >= 1 ? k + 1 : (1 - Math.pow(alpha, k + 1)) / (1 - alpha);
  }
  /** speedup ≈ E / (1 + c·k + v): c = one draft step / one big step, v = extra cost of checking k+1 tokens. */
  function predictedSpeedup(alpha, k, c, v) {
    return expectedTokens(alpha, k) / (1 + c * k + (v || 0));
  }
  function bestK(alpha, c, kmax, vPerToken) {
    let best = 1, bs = -Infinity;
    for (let k = 1; k <= (kmax || 16); k++) {
      const s = predictedSpeedup(alpha, k, c, (vPerToken || 0) * k);
      if (s > bs) { bs = s; best = k; }
    }
    return best;
  }

  // ------------------------------------------------------------------ a seeded random generator (mulberry32)
  function rng(seed) {
    let a = (seed >>> 0) || 1;
    return function () {
      a = (a + 0x6D2B79F5) >>> 0;
      let t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function sample(probs, u) {
    let acc = 0;
    for (let i = 0; i < probs.length; i++) { acc += probs[i]; if (u < acc) return i; }
    return probs.length - 1;
  }
  /** One speculative-sampling decision (spec.accept): accept x ~ q with prob min(1, p/q), else draw from
      max(0, p - q) renormalized. Returns the emitted token and whether the draft was accepted. */
  function acceptStep(p, q, x, rand) {
    if (rand() < Math.min(1, p[x] / Math.max(q[x], 1e-20))) return { token: x, accepted: true };
    const r = p.map((pi, i) => Math.max(0, pi - q[i]));
    const s = r.reduce((a, b) => a + b, 0);
    const dist = s <= 0 ? p : r.map(v => v / s);
    return { token: sample(dist, rand()), accepted: false };
  }
  /** Run n speculative-sampling draws: the emitted histogram must be p, whatever q is. */
  function exactness(p, q, n, seed) {
    const rand = rng(seed || 1), counts = new Array(p.length).fill(0);
    let accepted = 0;
    for (let i = 0; i < n; i++) {
      const x = sample(q, rand());
      const r = acceptStep(p, q, x, rand);
      counts[r.token]++; accepted += r.accepted;
    }
    return { freq: counts.map(c => c / n), acceptance: accepted / n,
             theory: p.reduce((a, pi, i) => a + Math.min(pi, q[i]), 0) };
  }
  /** Simulate passes with i.i.d. acceptance alpha: [{accepted, drafted}] until n tokens are produced. */
  function simulatePasses(alpha, k, n, seed) {
    const rand = rng(seed || 7), out = [];
    let made = 0;
    while (made < n) {
      let ok = 0;
      while (ok < k && rand() < alpha) ok++;
      out.push({ accepted: ok, drafted: k });
      made += ok + 1;
    }
    return out;
  }

  // ------------------------------------------------------------------ memory math (pocketinfer/perf.py, attention.py)
  /** KV cache bytes per token: 2 (k and v) · layers · KV heads · head dim · bytes per number.
      MLA (DeepSeek) instead caches one latent of `latent` numbers per layer. */
  function kvBytesPerToken(layers, kvHeads, headDim, bits, latent) {
    const per = latent ? latent : 2 * kvHeads * headDim;
    return layers * per * bits / 8;
  }
  /** The decode roofline: time per token ≥ bytes read / bandwidth. */
  function decodeMs(weightBytes, kvBytes, bandwidthGBs) {
    return 1000 * (weightBytes + kvBytes) / (bandwidthGBs * 1e9);
  }

  return { expectedTokens, predictedSpeedup, bestK, rng, sample, acceptStep, exactness, simulatePasses,
           kvBytesPerToken, decodeMs };
});

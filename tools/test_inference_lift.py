"""The Inference Lift page (demo/infer-core.js) must compute exactly what pocketinfer computes.

    python3 tools/test_inference_lift.py

Checks, Python (pocketinfer) against JavaScript (demo/infer-core.js, run with node):
  1. speculative decoding theory: expected tokens per pass, predicted speedup and best k on a grid of α, k, c, v
  2. KV cache bytes per token for GQA models, against pocketinfer.attention.kv_bytes_per_token
  3. the JS speculative-sampling rule emits the target distribution (20,000 draws)
  4. the page links its scripts, and demo/inference-lift.json holds all three notebooks' results
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pocketinfer"))
from pocketinfer import attention, spec  # noqa: E402
from pocketinfer.model import Config, Model  # noqa: E402

CORE = ROOT / "demo" / "infer-core.js"
PAGE = ROOT / "demo" / "inference-lift.html"
DATA = ROOT / "demo" / "inference-lift.json"
JS = r"""
const C = require(process.argv[2]);
const job = JSON.parse(require("fs").readFileSync(process.argv[3], "utf8"));
const out = {
  E: job.grid.map(([a, k]) => C.expectedTokens(a, k)),
  S: job.grid.map(([a, k, c, v]) => C.predictedSpeedup(a, k, c, v * k)),
  K: job.grid.map(([a, k, c, v]) => C.bestK(a, c, 12, v)),
  kv: job.models.map(m => C.kvBytesPerToken(m[0], m[1], m[2], m[3])),
  exact: C.exactness(job.p, job.q, 20000, 5),
};
require("fs").writeFileSync(process.argv[4], JSON.stringify(out));
"""


def main() -> int:
    node = shutil.which("node")
    if not node:
        print("node not found: skipping the JS parity checks")
        return 0
    grid = [[a, k, c, v] for a in (0.0, 0.3, 0.55, 0.8, 0.95, 1.0) for k in (1, 2, 4, 7, 12)
            for c in (0.0, 0.05, 0.3) for v in (0.0, 0.04)]
    models = [[32, 5, 64, 16], [32, 8, 128, 16], [28, 4, 128, 8], [30, 3, 64, 4]]
    p, q = [0.4, 0.25, 0.15, 0.1, 0.06, 0.04], [0.05, 0.1, 0.15, 0.2, 0.2, 0.3]
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "run.js").write_text(JS)
        (d / "job.json").write_text(json.dumps({"grid": grid, "models": models, "p": p, "q": q}))
        subprocess.run([node, str(d / "run.js"), str(CORE), str(d / "job.json"), str(d / "out.json")], check=True)
        js = json.loads((d / "out.json").read_text())
    fails = []
    for (a, k, c, v), e, s, kb in zip(grid, js["E"], js["S"], js["K"]):
        if abs(e - spec.expected_tokens(a, k)) > 1e-9:
            fails.append(f"expected_tokens({a}, {k})")
        if abs(s - spec.predicted_speedup(a, k, c, v * k)) > 1e-9:
            fails.append(f"predicted_speedup({a}, {k}, {c}, {v})")
        if kb != spec.best_k(a, c, 12, v):
            fails.append(f"best_k({a}, {c}, v={v}): js {kb} vs py {spec.best_k(a, c, 12, v)}")
    for (L, H, dh, bits), b in zip(models, js["kv"]):
        m = Model(Config(dim=H * dh * 2, n_layers=L, n_heads=H * 2, n_kv_heads=H, hidden=8, vocab=8), max_pos=4)
        if b != attention.kv_bytes_per_token(m, bits):
            fails.append(f"kv bytes {L, H, dh, bits}: js {b} vs py {attention.kv_bytes_per_token(m, bits)}")
    ex = js["exact"]
    if max(abs(f - pi) for f, pi in zip(ex["freq"], p)) > 0.015 or abs(ex["acceptance"] - ex["theory"]) > 0.015:
        fails.append(f"speculative sampling in JS does not emit p: {ex}")
    print(f"theory: {len(grid)} (α, k, c, v) points · KV bytes: {len(models)} models · sampling: 20,000 draws")
    html = PAGE.read_text()
    for src in ("infer-core.js", "inference-lift.js"):
        if f'src="{src}"' not in html:
            fails.append(f"page does not load {src}")
    data = json.loads(DATA.read_text())
    for key, need in {"lift": "ladder", "spec": "head_to_head", "attn": "variants"}.items():
        if need not in (data.get(key) or {}):
            fails.append(f"inference-lift.json: {key}.{need} missing")
    for f in fails:
        print("FAIL", f)
    print("all checks passed" if not fails else f"{len(fails)} failures")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())

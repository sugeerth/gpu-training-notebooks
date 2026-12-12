"""The RL Playground (demo/rl-core.js) must compute exactly what pocketrl computes.

    python3 tools/test_playground.py

Checks, Python (pocketrl) against JavaScript (demo/rl-core.js, run with node):
  1. group advantages: grpo, drgrpo, rloo, qae and passk on 200 random groups of right/wrong answers
  2. value iteration: the value of every square of lava, bridge (with and without ice) and four_rooms
  3. the page's scripts parse and the page links them
"""
from __future__ import annotations

import json
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pocketrl"))
from pocketrl import grid, llm  # noqa: E402

CORE = ROOT / "demo" / "rl-core.js"
PAGE = ROOT / "demo" / "rl-playground.html"
JS = r"""
const C = require(process.argv[2]);
const job = JSON.parse(require("fs").readFileSync(process.argv[3], "utf8"));
const out = { adv: job.groups.map(g => Object.fromEntries(job.kinds.map(k => [k, C.advantages(k, g)]))), vi: {} };
for (const w of job.worlds) {
  const env = new C.Grid(C.MAPS[w.map], { slip: w.slip });
  out.vi[w.map + "@" + w.slip] = C.valueIteration(env, 0.95, 500).V;
}
require("fs").writeFileSync(process.argv[4], JSON.stringify(out));
"""
KINDS = ["grpo", "drgrpo", "rloo", "qae", "passk"]
WORLDS = [{"map": "lava", "slip": 0}, {"map": "bridge", "slip": 0}, {"map": "bridge", "slip": 0.2},
          {"map": "four_rooms", "slip": 0}, {"map": "first_steps", "slip": 0.1}]


def main() -> int:
    page = PAGE.read_text()
    assert 'src="rl-core.js"' in page and 'src="rl-playground.js"' in page, "the page must load both scripts"
    node = shutil.which("node")
    if not node:
        print("node not found: skipping the JS parity test")
        return 0
    for f in ["rl-core.js", "rl-playground.js"]:
        subprocess.run([node, "--check", str(ROOT / "demo" / f)], check=True)

    rnd = random.Random(0)
    groups = [[float(rnd.random() < p) for _ in range(G)]
              for p, G in [(rnd.random(), rnd.choice([4, 8, 16])) for _ in range(200)]]
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "run.js").write_text(JS)
        (d / "in.json").write_text(json.dumps({"groups": groups, "kinds": KINDS, "worlds": WORLDS}))
        subprocess.run([node, str(d / "run.js"), str(CORE), str(d / "in.json"), str(d / "out.json")], check=True)
        out = json.loads((d / "out.json").read_text())

    worst = 0.0
    for g, js in zip(groups, out["adv"]):
        R = torch.tensor(g)
        for k in KINDS:
            py = llm.advantages(llm.get_recipe("grpo").but(adv=k, passk=4, qae_k=0.6), R, len(g)).tolist()
            err = max(abs(a - b) for a, b in zip(py, js[k]))
            worst = max(worst, err)
            assert err < 1e-4, f"{k} differs on {g}: python {py} vs js {js[k]}"
    print(f"advantages: {len(groups)} groups x {len(KINDS)} estimators match (max diff {worst:.1e})")

    for w in WORLDS:
        env = grid.GridWorld(w["map"], slip=w["slip"])
        V, _ = grid.value_iteration(env, gamma=0.95, theta=1e-12, max_sweeps=500)
        js = np.array(out["vi"][f"{w['map']}@{w['slip']}"])
        err = float(np.abs(V[: len(js)] - js).max())
        assert err < 1e-6, f"value iteration differs on {w}: {err}"
        r, c = env.start
        print(f"value iteration {w['map']:<11} slip {w['slip']:<4} V(start) = {V[env.index(r, c)]:+.4f}  "
              f"(python and JS agree to {err:.0e})")
    print("playground parity: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""`demo/will-it-train.html` must agree with the notebook that measures it.

The page claims to predict what Will_It_Train_Measured.ipynb then measures on a real GPU. That
comparison is only meaningful if both run the same arithmetic. This checks it by running both:

  1. the GPU and model catalogs must be identical in the page and the notebook
  2. the page's `trainFit()` must match the notebook's `train_fit()` over a grid of
     configurations: every byte count, peak phase, verdict and throughput number
  3. anchors from outside the model: each architecture must add up to its published
     parameter count, and Qwen2.5-7B at LoRA rank 64 must train the ~160M parameters that
     Colab_Pro_A100_Max_Training reports

    python tools/verify_will_it_train.py           # the standard grid
    python tools/verify_will_it_train.py --quick   # a smaller grid

Needs Node.js (preinstalled on GitHub runners) and nothing else.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import itertools
import json
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
NOTEBOOK = REPO / "Will_It_Train_Measured.ipynb"
PAGE = REPO / "demo" / "will-it-train.html"

EXACT = ("peakPhase", "verdict", "globalBatch", "noBf16")
NUMERIC = ("weights", "grads", "optim", "ref", "casts", "gradHead", "stepTemp", "acts", "logits",
           "overhead", "fwdPeak", "bwdPeak", "stepPeak", "allocated", "total", "vram", "trainable",
           "totalParams", "perTokLayer", "flopsPerToken", "tokPerSec", "hours")

JS_HARNESS = """
const cases = JSON.parse(require("fs").readFileSync(0, "utf8"));
process.stdout.write(JSON.stringify({
  gpus: TRAIN_GPUS, models: TRAIN_MODELS,
  results: cases.map(c => trainFit(c)),
}));
"""


def load_python_model() -> dict:
    nb = json.loads(NOTEBOOK.read_text())
    for cell in nb["cells"]:
        src = cell["source"] if isinstance(cell["source"], str) else "".join(cell["source"])
        if cell["cell_type"] == "code" and "def train_fit(" in src:
            # The cell ends by printing a demo prediction; it needs these names from setup.
            ns: dict = {"GPU_NAME": "none", "VRAM_GB": 0.0, "HAS_GPU": False}
            with contextlib.redirect_stdout(io.StringIO()):
                exec(compile(src, str(NOTEBOOK), "exec"), ns)   # noqa: S102 - our own notebook
            return ns
    raise SystemExit(f"no cell defining train_fit() in {NOTEBOOK.name}")


def run_js(cases: list[dict]) -> dict:
    html = PAGE.read_text(encoding="utf-8")
    m = re.search(r"/\* MODEL-START.*?\*/(.*?)/\* MODEL-END \*/", html, re.S)
    if not m:
        raise SystemExit(f"MODEL-START / MODEL-END markers not found in {PAGE.name}")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "model.js"
        path.write_text(m.group(1) + JS_HARNESS, encoding="utf-8")
        try:
            proc = subprocess.run(["node", str(path)], input=json.dumps(cases),
                                  capture_output=True, text=True, check=True)
        except FileNotFoundError:
            raise SystemExit("node is required (it is preinstalled on GitHub runners)")
        except subprocess.CalledProcessError as exc:
            raise SystemExit(f"the page's model failed to run:\n{exc.stderr[-2000:]}")
    return json.loads(proc.stdout)


def build_cases(ns: dict, quick: bool) -> list[dict]:
    axes = dict(
        gpu=list(ns["TRAIN_GPUS"]), model=list(ns["TRAIN_MODELS"]), method=["full", "lora", "qlora"],
        objective=["sft", "dpo"], seq=[256, 512, 1024, 2048, 4096, 8192], mb=[1, 2, 4, 8, 16],
        ckpt=[0, 1], optim=["adamw", "adamw8bit"], n=[1, 2, 4, 8], shard=["ddp", "zero2", "zero3"],
        rank=[8, 16, 64, 256],
    )
    rng = random.Random(0)
    cases = []
    # every model × method × objective × ckpt × optim exhaustively at one shape...
    for model, method, obj, ckpt, optim in itertools.product(
            axes["model"], axes["method"], axes["objective"], axes["ckpt"], axes["optim"]):
        cases.append(dict(gpu="T4", model=model, method=method, objective=obj, seq=1024, mb=4,
                          ckpt=ckpt, optim=optim, n=1, shard="ddp", rank=16, tokens=1e7))
    # ...plus a random sample of the full space
    for _ in range(300 if quick else 4000):
        c = {k: rng.choice(v) for k, v in axes.items()}
        c["tokens"] = rng.choice([1e6, 1e7, 1e8, 1e9])
        cases.append(c)
    return cases


def check_anchors(ns: dict) -> list[str]:
    problems = []
    for name, m in ns["TRAIN_MODELS"].items():
        total = ns["param_counts"](m)["total"] / 1e9
        if abs(total - m["params_b"]) / m["params_b"] > 0.03:
            problems.append(f"{name}: architecture adds up to {total:.2f}B, published {m['params_b']}B")
    lora7b = ns["lora_params"](ns["TRAIN_MODELS"]["Qwen2.5-7B"], 64) / 1e6
    if not 155 <= lora7b <= 165:
        problems.append(f"Qwen2.5-7B LoRA r64 trains {lora7b:.1f}M; Colab_Pro_A100_Max_Training reports ~160M")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    ns = load_python_model()
    cases = build_cases(ns, args.quick)
    js = run_js(cases)

    problems = []
    if js["gpus"] != ns["TRAIN_GPUS"]:
        problems.append("TRAIN_GPUS differs between the page and the notebook")
    if js["models"] != ns["TRAIN_MODELS"]:
        problems.append("TRAIN_MODELS differs between the page and the notebook")
    problems += check_anchors(ns)

    mismatches = 0
    for case, jr in zip(cases, js["results"]):
        pr = ns["train_fit"](case)
        for k in EXACT:
            if pr[k] != jr[k]:
                mismatches += 1
                problems.append(f"{case}: {k} notebook={pr[k]!r} page={jr[k]!r}")
        for k in NUMERIC:
            a, b = pr[k], jr[k]
            if abs(a - b) > max(1e-9, abs(a) * 1e-9):
                mismatches += 1
                problems.append(f"{case}: {k} notebook={a} page={b}")

    verdicts = {v: sum(1 for r in js["results"] if r["verdict"] == v) for v in ("yes", "tight", "no")}
    print(f"catalogs : {'identical' if js['gpus'] == ns['TRAIN_GPUS'] and js['models'] == ns['TRAIN_MODELS'] else 'DRIFTED'}")
    print(f"anchors  : {len(ns['TRAIN_MODELS'])} architectures vs published sizes, 7B LoRA r64 vs notebook")
    print(f"compared : {len(cases):,} configurations x {len(EXACT) + len(NUMERIC)} outputs "
          f"(verdicts: {verdicts['yes']:,} fit / {verdicts['tight']:,} tight / {verdicts['no']:,} OOM)")
    if problems:
        print(f"\n{len(problems)} problem(s) — first 12:")
        for p in problems[:12]:
            print("  " + p)
        return 1
    print("\nthe page reproduces the notebook exactly, to 1e-9 relative")
    return 0


if __name__ == "__main__":
    sys.exit(main())

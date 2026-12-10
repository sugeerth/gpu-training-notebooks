#!/usr/bin/env python3
"""`demo/train-model.js` must agree with the notebook that measures it.

The Will it train? page predicts what Will_It_Train_Measured.ipynb then measures on a real GPU.
The comparison only means something if both run the same arithmetic, so this script runs both:

  1. every catalog (GPUs, methods, objectives, optimizers, constants) must be identical in
     demo/train-model.js and in the notebook, and demo/train-models.js must carry exactly the
     model catalog in demo/train-models.json, which the notebook loads
  2. the page's `trainFit()` must match the notebook's `train_fit()` on every output
     (bytes, peaks, phase, verdict, throughput) over thousands of configurations covering every
     model, method, objective, optimizer, precision, sharding mode and kernel toggle
  3. anchors from outside the model: every architecture's tensor classes must add up to its
     total, the total must match Hugging Face's own parameter count, and Qwen2.5-7B at LoRA
     rank 64 must train the ~160M parameters that Colab_Pro_A100_Max_Training reports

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
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
NOTEBOOK = REPO / "Will_It_Train_Measured.ipynb"
MODEL_JS = REPO / "demo" / "train-model.js"
CATALOG_JS = REPO / "demo" / "train-models.js"
CATALOG_JSON = REPO / "demo" / "train-models.json"

EXACT = ("peakPhase", "verdict", "globalBatch", "noBf16", "fp8Used")
NUMERIC = ("sleepBytes", "weights", "grads", "optim", "ref", "critic", "rolloutCopy", "casts", "gradHead", "stepTemp", "acts", "logits", "kvCache",
           "overhead", "fwdPeak", "bwdPeak", "stepPeak", "genPeak", "allocated", "total", "vram", "trainable",
           "textParams", "totalParams", "perTokLayer", "flopsPerToken", "tokPerSec", "hours", "genShare")
SHARED = ("TRAIN_GPUS", "TRAIN_METHODS", "TRAIN_OBJECTIVES", "TRAIN_OPTIMIZERS", "TRAIN_ROLLOUT", "SPEEDUPS", "SHARD_SCALING",
          "CUDA_CONTEXT_GB", "FRAG_HEADROOM", "NF4_BYTES", "LOGIT_BYTES", "LIGER_BYTES_PER_HIDDEN", "PAD_FRACTION", "PCIE_GBPS")

JS_HARNESS = """
const cases = JSON.parse(require("fs").readFileSync(0, "utf8"));
process.stdout.write(JSON.stringify({
  shared: {TRAIN_GPUS, TRAIN_METHODS, TRAIN_OBJECTIVES, TRAIN_OPTIMIZERS, TRAIN_ROLLOUT, SPEEDUPS, SHARD_SCALING,
           CUDA_CONTEXT_GB, FRAG_HEADROOM, NF4_BYTES, LOGIT_BYTES, LIGER_BYTES_PER_HIDDEN, PAD_FRACTION, PCIE_GBPS},
  models: TRAIN_MODELS,
  results: cases.map(c => trainFit(c)),
}));
"""


def load_python_model(models: dict) -> dict:
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    for cell in nb["cells"]:
        src = cell["source"] if isinstance(cell["source"], str) else "".join(cell["source"])
        if cell["cell_type"] == "code" and "def train_fit(" in src:
            # The cell ends with a demo prediction; it needs these names from the setup cells.
            ns: dict = {"GPU_NAME": "none", "VRAM_GB": 0.0, "HAS_GPU": False, "TRAIN_MODELS": models}
            with contextlib.redirect_stdout(io.StringIO()):
                exec(compile(src, str(NOTEBOOK), "exec"), ns)   # noqa: S102 - our own notebook
            return ns
    raise SystemExit(f"no cell defining train_fit() in {NOTEBOOK.name}")


def run_js(cases: list[dict]) -> dict:
    src = CATALOG_JS.read_text(encoding="utf-8") + "\n" + MODEL_JS.read_text(encoding="utf-8") + JS_HARNESS
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "model.js"
        path.write_text(src, encoding="utf-8")
        try:
            proc = subprocess.run(["node", str(path)], input=json.dumps(cases),
                                  capture_output=True, text=True, check=True)
        except FileNotFoundError:
            raise SystemExit("node is required (it is preinstalled on GitHub runners)")
        except subprocess.CalledProcessError as exc:
            raise SystemExit(f"the page's model failed to run:\n{exc.stderr[-2000:]}")
    return json.loads(proc.stdout)


AXES = dict(
    method=["full", "lora", "dora", "qlora", "galore"], objective=["sft", "dpo", "simpo", "kto", "grpo", "dapo", "rloo", "ppo"], rollout=["hf", "vllm"], genChunks=[1, 2, 4], rlSleep=[0, 1],
    seq=[256, 512, 1024, 2048, 4096, 8192, 16384, 32768], mb=[1, 2, 4, 8, 16], n=[1, 2, 4, 8],
    shard=["ddp", "zero2", "zero3"], rank=[8, 16, 64, 256], loraExperts=[0, 1], group=[4, 8, 16],
    precision=["mixed", "bf16", "fp8"], optim=["adamw", "adamw8bit", "lion", "muon", "adafactor"],
    flash=[0, 1], liger=[0, 1], ckpt=[0, 1], packing=[0, 1], compile=[0, 1], actOffload=[0, 1],
    optOffload=[0, 1], tokens=[1e6, 1e7, 1e8, 3e9],
)
DEFAULT = dict(rollout="hf", genChunks=1, rlSleep=0, n=1, shard="ddp", rank=16, loraExperts=0, group=8, seq=1024, mb=4, precision="mixed",
               optim="adamw", flash=1, liger=0, ckpt=1, packing=1, compile=0, actOffload=0, optOffload=0, tokens=1e7)


def build_cases(gpus: list[str], models: list[str], quick: bool) -> list[dict]:
    rng = random.Random(0)
    cases = []
    # every model × method × objective exhaustively at one shape...
    for model, method, obj in itertools.product(models, AXES["method"], AXES["objective"]):
        cases.append(dict(DEFAULT, gpu="T4", model=model, method=method, objective=obj))
    # ...every model on every GPU with every precision...
    for model, gpu, prec in itertools.product(models, gpus, AXES["precision"]):
        cases.append(dict(DEFAULT, gpu=gpu, model=model, method="full", objective="sft", precision=prec))
    # ...plus a random sample of the whole space
    for _ in range(400 if quick else 6000):
        c = {k: rng.choice(v) for k, v in AXES.items()}
        c.update(gpu=rng.choice(gpus), model=rng.choice(models))
        if rng.random() < 0.1:
            c["mfu"] = rng.choice([0.12, 0.25, 0.5])          # a measured utilization, as the page passes it
        cases.append(c)
    return cases


def check_anchors(ns: dict, models: dict) -> list[str]:
    problems = []
    for name, m in models.items():
        parts = sum(m[k] for k in ("embed", "ple", "head", "extra", "dropped", "dense_linear", "expert_linear", "small"))
        if parts != m["total"]:
            problems.append(f"{name}: tensor classes add up to {parts:,}, total says {m['total']:,}")
        if abs(m["total"] - m["hf_total"]) > 1e-6 * m["hf_total"]:
            problems.append(f"{name}: census {m['total']:,} vs Hugging Face {m['hf_total']:,}")
    lora7b = ns["lora_params"](models["Qwen2.5-7B"], 64, 0) / 1e6
    if not 155 <= lora7b <= 165:
        problems.append(f"Qwen2.5-7B LoRA r64 trains {lora7b:.1f}M; Colab_Pro_A100_Max_Training reports ~160M")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    models = json.loads(CATALOG_JSON.read_text(encoding="utf-8"))["models"]
    ns = load_python_model(models)
    cases = build_cases(list(ns["TRAIN_GPUS"]), list(models), args.quick)
    js = run_js(cases)

    problems = []
    for k in SHARED:
        if js["shared"][k] != ns[k]:
            problems.append(f"{k} differs between demo/train-model.js and the notebook")
    if js["models"] != models:
        problems.append("demo/train-models.js and demo/train-models.json disagree: rerun tools/build_train_catalog.py")
    problems += check_anchors(ns, models)

    for case, jr in zip(cases, js["results"]):
        pr = ns["train_fit"](case)
        for k in EXACT:
            if pr[k] != jr[k]:
                problems.append(f"{case}: {k} notebook={pr[k]!r} page={jr[k]!r}")
        for k in NUMERIC:
            a, b = pr[k], jr[k]
            if abs(a - b) > max(1e-9, abs(a) * 1e-9):
                problems.append(f"{case}: {k} notebook={a} page={b}")

    verdicts = {v: sum(1 for r in js["results"] if r["verdict"] == v) for v in ("yes", "tight", "no")}
    phases = {}
    for r in js["results"]:
        phases[r["peakPhase"]] = phases.get(r["peakPhase"], 0) + 1
    print(f"catalogs : {len(SHARED)} shared tables + {len(models)} models, page vs notebook vs JSON")
    print(f"anchors  : {len(models)} tensor censuses vs Hugging Face totals, 7B LoRA r64 vs notebook")
    print(f"compared : {len(cases):,} configurations x {len(EXACT) + len(NUMERIC)} outputs "
          f"(verdicts: {verdicts['yes']:,} fit / {verdicts['tight']:,} tight / {verdicts['no']:,} OOM; "
          f"peaks: {', '.join(f'{k} {v:,}' for k, v in sorted(phases.items()))})")
    if problems:
        print(f"\n{len(problems)} problem(s), first 12:")
        for p in problems[:12]:
            print("  " + p)
        return 1
    print("\nthe page reproduces the notebook exactly, to 1e-9 relative")
    return 0


if __name__ == "__main__":
    sys.exit(main())

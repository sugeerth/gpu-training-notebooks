#!/usr/bin/env python3
"""Tests for scripts/will_it_train_run.py, the runner that trains a page setup with TRL.

    python tools/test_runner.py            # plans only: every page config maps cleanly (no ML libraries needed)
    python tools/test_runner.py --train    # also train 2 steps on CPU with tiny models, every objective (needs TRL)

The plan checks run the runner's own plan() over every objective × method × optimizer × precision × GPU × GPU
count the page can produce, and check the runner agrees with demo/train-model.js about which GPUs lack bf16.
The training checks are real TRL runs: SFT, DPO, SimPO, KTO, GRPO, DAPO, RLOO, full fine-tuning, DoRA, resuming
from a checkpoint, and a linear-attention model (packing must fall back to padding without causal-conv1d).
"""
from __future__ import annotations

import argparse
import importlib.util
import itertools
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RUNNER = REPO / "scripts" / "will_it_train_run.py"
TINY = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
TINY_LINEAR = "trl-internal-testing/tiny-Qwen3_5ForConditionalGeneration-NoThink"


def runner():
    spec = importlib.util.spec_from_file_location("will_it_train_run", RUNNER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def page_gpus() -> dict:
    js = (REPO / "demo" / "train-model.js").read_text()
    block = js[js.index("const TRAIN_GPUS"):js.index("};", js.index("const TRAIN_GPUS"))]
    return {name: flag == "true" for name, flag in re.findall(r'"([^"]+)":\s*\{[^}]*bf16:\s*(true|false)', block)}


def check_plans(R) -> int:
    gpus = page_gpus()
    no_bf16 = {g for g, ok in gpus.items() if not ok}
    assert no_bf16 == R.NO_BF16, f"runner NO_BF16 {R.NO_BF16} != page {no_bf16}"
    catalog = R.load_catalog()
    args = argparse.Namespace(model_id=None, dataset=None, rows=None, max_steps=None, dry_run=True)
    n = 0
    grid = itertools.product(["sft", "dpo", "simpo", "kto", "grpo", "dapo", "rloo", "ppo"],
                             ["full", "lora", "dora", "qlora", "galore"],
                             ["adamw", "adamw8bit", "lion", "muon", "adafactor"],
                             ["mixed", "bf16", "fp8"], ["T4", "H100 80GB"], [1, 2], ["hf", "vllm"])
    for obj, method, optim, prec, gpu, gpus_n, rollout in grid:
        if rollout == "vllm" and obj in ("sft", "dpo", "simpo", "kto"):
            continue
        cfg = dict(model="Qwen3.5-0.8B" if n % 2 else "Qwen2.5-0.5B", method=method, objective=obj, optim=optim,
                   precision=prec, gpu=gpu, n=gpus_n, rollout=rollout, seq=1024, mb=1 + n % 4, rlSleep=n % 2,
                   pred_gb=5.0, pred_tok_s=2000, tokens=1e7)
        hw = {"cuda": True, "bf16": gpu not in R.NO_BF16, "count": gpus_n, "name": gpu, "linear_attn": n % 2 == 1,
              "causal_conv1d": False}
        p = R.plan(cfg, hw, catalog, args)
        a = p["trainer_args"]
        assert a["max_steps"] >= 1 and 1 <= a["save_steps"] <= a["max_steps"], (cfg, a)
        assert not (a["bf16"] and a["fp16"]), cfg
        assert a["bf16"] is False or hw["bf16"], f"bf16 on {gpu}: {cfg}"
        if p["online"]:
            assert a["per_device_train_batch_size"] % a["num_generations"] == 0, cfg
        if obj == "kto":
            assert a["per_device_train_batch_size"] >= 2, cfg
        if obj == "sft" and hw["linear_attn"]:
            assert a["packing"] is False, cfg
        assert (p["launch"] is not None) == (gpus_n > 1), cfg
        R.describe(p)
        n += 1
    print(f"plans     : {n:,} page configurations map to TRL cleanly; bf16 GPUs agree with the page")
    return 0


def train(cfg: dict, out: Path, *extra) -> tuple[int, str]:
    cmd = [sys.executable, str(RUNNER), "--cfg", json.dumps(cfg), "--rows", "16", "--output", str(out), *extra]
    env = dict(os.environ, HF_HUB_DISABLE_XET="1", TOKENIZERS_PARALLELISM="false")
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=900)
    return r.returncode, r.stdout + r.stderr


def check_training() -> int:
    base = dict(model="Qwen2.5-0.5B", method="lora", seq=128, mb=1, group=2, ckpt=1)
    cases = [(o, dict(base, objective=o)) for o in ("sft", "dpo", "simpo", "kto", "grpo", "dapo", "rloo")]
    cases += [("full", dict(base, objective="sft", method="full", optim="adafactor", mb=2)),
              ("dora", dict(base, objective="sft", method="dora"))]
    failed = 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for name, cfg in cases:
            rc, log = train(cfg, tmp / name, "--model-id", TINY, "--max-steps", "2")
            ok = rc == 0 and "done:" in log
            failed += not ok
            print(f"  {'ok ' if ok else 'BAD'} {name:<6} 2 steps on CPU")
            if not ok:
                print(log[-3000:])
        # resume: a second session with a bigger budget continues from the first one's checkpoint
        cfg = dict(base, objective="sft")
        train(cfg, tmp / "resume", "--model-id", TINY, "--max-steps", "2")
        rc, log = train(cfg, tmp / "resume", "--model-id", TINY, "--max-steps", "4")
        state = tmp / "resume" / "checkpoint-4" / "trainer_state.json"
        ok = rc == 0 and "resuming from" in log and state.exists() and json.loads(state.read_text())["global_step"] == 4
        failed += not ok
        print(f"  {'ok ' if ok else 'BAD'} resume  checkpoint-2 -> 4 in a second session")
        if not ok:
            print(log[-3000:])
        # linear attention (Qwen3.5): packing needs causal-conv1d; without it the runner pads instead of crashing
        rc, log = train(dict(base, objective="sft", packing=1), tmp / "linear", "--model-id", TINY_LINEAR, "--max-steps", "2")
        ok = rc == 0 and "packing=False" in log
        failed += not ok
        print(f"  {'ok ' if ok else 'BAD'} linear  Qwen3.5 packed SFT falls back to padding")
        if not ok:
            print(log[-3000:])
    print(f"training  : {'all real TRL runs passed' if not failed else f'{failed} failed'}")
    return 1 if failed else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", action="store_true")
    args = ap.parse_args()
    R = runner()
    rc = check_plans(R)
    if args.train:
        rc |= check_training()
    return rc


if __name__ == "__main__":
    sys.exit(main())

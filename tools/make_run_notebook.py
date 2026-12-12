#!/usr/bin/env python3
"""Generate Will_It_Train_Run.ipynb from scripts/will_it_train_run.py, so the notebook and the script are one program.

    python tools/make_run_notebook.py           # write the notebook
    python tools/make_run_notebook.py --check   # CI: fail if the notebook is stale
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "scripts" / "will_it_train_run.py"
OUT = REPO / "Will_It_Train_Run.ipynb"
PAGE = "https://sugeerth.github.io/gpu-training-notebooks/demo/will-it-train.html"
EXAMPLE = ('{"model":"Qwen2.5-0.5B","method":"lora","objective":"sft","seq":1024,"mb":4,"n":1,"gpu":"T4",'
           '"precision":"mixed","optim":"adamw","flash":1,"liger":1,"ckpt":1,"packing":1,"tokens":10000000}')

CELLS = [
    ("markdown", f"""# Will it train? · Train this setup

[Will it train?]({PAGE}) predicts the memory and speed of a fine-tuning setup. This notebook **runs it for real**
with TRL. Every knob on the page maps to the TRL / PEFT argument that does the same thing, and the few with no TRL
equivalent are printed, not silently dropped.

1. On the page, pick a model, a method and an objective (or press **apply** on the auto-tuner), then copy the line
   under **Train this setup**.
2. Paste it into `CFG` below and choose **Runtime → Run all**.

Free sessions end, so the run checkpoints every ~20 minutes of its predicted speed and **resumes by itself**:

| Where | Checkpoints go to | To continue next session |
|---|---|---|
| Colab | your Google Drive (`USE_DRIVE`) | open the notebook again, same `CFG`, Run all |
| Kaggle | `/kaggle/working` | *Save Version → Save & Run All* (runs up to 12 h in the background); next time, add that version's output as an input |
| Studio Lab / your GPU | `./will-it-train/` | run again with the same `CFG` |

Kaggle needs *Internet on* (Settings) to download the model and data. For 2× T4, set *Accelerator* to *GPU T4 x2*:
a setup with `"n":2` launches itself on both GPUs."""),
    ("code", """%pip install -q -U "trl>=1.0" "peft>=0.17" datasets "accelerate>=1.0" bitsandbytes
%pip install -q -U liger-kernel --no-deps
# GRPO / RLOO with "rollout":"vllm": also  %pip install -q vllm"""),
    ("code", f"""CFG = '{EXAMPLE}'  # @param {{type:"string"}}
DATASET = ""  # @param {{type:"string"}}
USE_DRIVE = True  # @param {{type:"boolean"}}
MAX_STEPS = 0  # @param {{type:"integer"}}

import json, sys
json.loads(CFG)          # a typo here fails now, not after the model downloads
with open("will_it_train_cfg.json", "w") as f:
    f.write(CFG)
if USE_DRIVE and "google.colab" in sys.modules:
    from google.colab import drive
    drive.mount("/content/drive")      # checkpoints survive the VM; the run resumes from them"""),
    ("markdown", "The runner: the same file as `scripts/will_it_train_run.py`, written out so the launch below can "
                 "start it on one GPU or several."),
    ("code", "%%writefile will_it_train_run.py\n" + "{SCRIPT}"),
    ("code", """args = "--cfg-file will_it_train_cfg.json"
if DATASET:
    args += f" --dataset {DATASET}"
if MAX_STEPS:
    args += f" --max-steps {MAX_STEPS}"
!python will_it_train_run.py {args}"""),
    ("markdown", f"""The last lines compare the real peak memory and speed with the page's prediction. For packed SFT on one
GPU they end with a link that opens the page with your measurement drawn on it, where **Share on the community
chart** adds it to everyone's runs. The trained adapter (or model) is in `will-it-train/<run>/final`.

To train on your own data, set `DATASET` to a Hugging Face dataset in the format the trainer expects: `messages`
for SFT, `prompt` / `chosen` / `rejected` for DPO and SimPO, `prompt` / `completion` / `label` for KTO, and
`prompt` for GRPO, DAPO and RLOO (then replace `reward_length` in the runner with your own reward)."""),
]


def build() -> str:
    script = SCRIPT.read_text()
    nav = "<!--nav--> PLACEHOLDER"                 # the learning-path nav is renumbered in place, so keep it
    if OUT.exists():
        src = json.loads(OUT.read_text())["cells"][0]["source"]
        nav = src if isinstance(src, str) else "".join(src)
    cells = [{"cell_type": "markdown", "metadata": {}, "source": nav.splitlines(keepends=True)}]
    for kind, src in CELLS:
        src = src.replace("{SCRIPT}", script.rstrip("\n")) if kind == "code" else src
        cell = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                                       "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 4}
    return json.dumps(nb, indent=1, ensure_ascii=False) + "\n"


def main() -> int:
    text = build()
    if "--check" in sys.argv:
        if not OUT.exists() or OUT.read_text() != text:
            print(f"{OUT.name} is stale: run python tools/make_run_notebook.py")
            return 1
        print(f"{OUT.name} is up to date with {SCRIPT.relative_to(REPO)}")
        return 0
    OUT.write_text(text)
    print(f"wrote {OUT.relative_to(REPO)} ({len(CELLS) + 1} cells)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

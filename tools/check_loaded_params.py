#!/usr/bin/env python3
"""Check the catalog against the model transformers actually builds, for every entry, without weights.

The catalog (tools/build_train_catalog.py) counts tensors in the safetensors headers. That is what is on
disk, not what lands on the GPU: some checkpoints store tensors transformers never instantiates (MTP
heads, the K/V projections of Gemma 4's KV-shared layers), and the catalog keeps those apart as
`dropped`. This script instantiates every model on the meta device from its config.json alone (a few
KB, no weights) and checks two things the page's numbers rest on:

  1. loaded parameters  == total - dropped          (what weight memory is computed from)
  2. LoRA target widths == lora_io_dense            (what LoRA trainable counts are computed from),
     using the notebook's own _lora_targets(), so the harness and the page target the same modules.

    python tools/check_loaded_params.py                 # every model (needs huggingface.co)
    python tools/check_loaded_params.py Qwen3.5-0.8B    # just these
"""
from __future__ import annotations

import ast
import json
import os
import sys
import warnings
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
warnings.filterwarnings("ignore")

import torch                                                     # noqa: E402
import torch.nn as nn                                            # noqa: E402
from transformers import AutoConfig, AutoModelForCausalLM       # noqa: E402
from transformers.utils import logging as hf_logging             # noqa: E402

hf_logging.set_verbosity_error()
# Buffers some checkpoints store as tensors (quantization ranges, layer scalars) are not parameters.
TOLERANCE = 1e-5


def notebook_functions(*names):
    """The harness's own helpers, taken from the generated script so the two can't drift."""
    src = (REPO / "scripts" / "will_it_train_measure.py").read_text()
    tree = ast.parse(src)
    ns = {"nn": nn, "torch": torch}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            exec(compile(ast.Module([node], []), "will_it_train_measure.py", "exec"), ns)
    return [ns[n] for n in names]


_blocks, _lora_targets = notebook_functions("_unwrap", "_blocks", "_lora_targets")[1:]


def build(m):
    cfg = AutoConfig.from_pretrained(m["hf_id"])
    if not m["tied"]:      # from_config ties by the top-level flag; from_pretrained unties when the head is stored
        cfg.tie_word_embeddings = False
        if hasattr(cfg, "get_text_config"):
            cfg.get_text_config().tie_word_embeddings = False
    multimodal = any(getattr(cfg, a, None) is not None for a in ("vision_config", "audio_config"))
    with torch.device("meta"):
        if multimodal:
            from transformers import AutoModelForImageTextToText
            try:
                return AutoModelForImageTextToText.from_config(cfg)
            except (ValueError, KeyError):
                pass
        return AutoModelForCausalLM.from_config(cfg)


def check(name, m):
    model = build(m)
    loaded = sum(p.numel() for p in model.parameters())
    want = m["total"] - m.get("dropped", 0)
    mods = dict(model.named_modules())
    io = sum(mods[t].in_features + mods[t].out_features for t in _lora_targets(model))
    problems = []
    if abs(loaded - want) > TOLERANCE * want:
        problems.append(f"loads {loaded:,} parameters, catalog says {want:,} ({(loaded - want) / want:+.3%})")
    if io != m["lora_io_dense"]:
        problems.append(f"LoRA targets {io:,} in+out wide, catalog says {m['lora_io_dense']:,}")
    note = f"  ({m['dropped'] / 1e6:,.0f}M on disk, never loaded)" if m.get("dropped") else ""
    print(f"  {'ok ' if not problems else 'BAD'} {name:<18} {type(model).__name__:<38} loaded {loaded / 1e9:7.3f}B{note}",
          flush=True)
    for p in problems:
        print(f"      {p}")
    del model
    return problems


def main() -> int:
    models = json.loads((REPO / "demo" / "train-models.json").read_text())["models"]
    names = sys.argv[1:] or list(models)
    bad = 0
    for n in names:
        try:
            bad += bool(check(n, models[n]))
        except Exception as e:            # an architecture this transformers can't build yet
            bad += 1
            print(f"  ERR {n:<18} {type(e).__name__}: {str(e)[:160]}")
    print(f"\n{len(names) - bad} of {len(names)} models: the catalog matches what transformers builds"
          if not bad else f"\n{bad} of {len(names)} models disagree with the catalog")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

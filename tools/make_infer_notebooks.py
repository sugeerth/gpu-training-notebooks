#!/usr/bin/env python3
"""Generate the three inference notebooks from their cell lists, so the code lives in one place.

    python tools/make_infer_notebooks.py           # write the notebooks
    python tools/make_infer_notebooks.py --check   # CI: fail if a notebook is stale

  Inference_Lift_From_Scratch.ipynb        ← tools/infer_nb_lift.py
  Speculative_Decoding_From_Scratch.ipynb  ← tools/infer_nb_spec.py
  Attention_Variants_Measured.ipynb        ← tools/infer_nb_attn.py
All three pip-install pocketinfer/. The learning-path nav cell (cell 0) is kept as it is on disk (tools/renumber_nav.py).
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
from make_rl_notebooks import build  # noqa: E402

NOTEBOOKS = [__import__(n) for n in ("infer_nb_lift", "infer_nb_spec", "infer_nb_attn")
             if (REPO / "tools" / f"{n}.py").exists()]


def main() -> int:
    stale = 0
    for mod in NOTEBOOKS:
        out, text = build(mod)
        if "--check" in sys.argv:
            ok = out.exists() and out.read_text() == text
            print(f"{out.name} is {'up to date' if ok else 'stale: run python tools/make_infer_notebooks.py'}")
            stale += not ok
        else:
            out.write_text(text)
            print(f"wrote {out.name} ({len(mod.CELLS) + 1} cells)")
    return 1 if stale else 0


if __name__ == "__main__":
    sys.exit(main())

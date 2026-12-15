#!/usr/bin/env python3
"""Generate the three RL notebooks from their cell lists and the scripts they embed, so code lives in one place.

    python tools/make_rl_notebooks.py           # write the notebooks
    python tools/make_rl_notebooks.py --check   # CI: fail if a notebook is stale

  RL_PostTraining_Explained.ipynb    ← tools/rl_nb_explained.py  + scripts/rl_zoo.py
  RL_Agent_Stays_Environment.ipynb   ← tools/rl_nb_agent.py      + scripts/stays_env.py, scripts/train_stays_grpo.py
  Nemotron_RL_Recipe.ipynb           ← tools/rl_nb_nemotron.py   + scripts/rl_zoo.py
  RL_101 / RL_102 / RL_103 / RL_Frontier_2026_Implemented  ← tools/rl_nb_101.py ... (they pip-install pocketrl/)
  Agent_Lightning_Stays_GPU.ipynb    ← tools/rl_nb_agl.py (clones the repo; runs scripts/run_stays_agl.sh)

The learning-path nav cell (cell 0) is kept as it is on disk; tools/renumber_nav.py owns it.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
import rl_nb_agent  # noqa: E402
import rl_nb_explained  # noqa: E402
import rl_nb_nemotron  # noqa: E402
import rl_nb_101  # noqa: E402

EMBED = {"{RL_ZOO}": "scripts/rl_zoo.py", "{STAYS_ENV}": "scripts/stays_env.py",
         "{TRAIN_SCRIPT}": "scripts/train_stays_grpo.py"}
NOTEBOOKS = [rl_nb_explained, rl_nb_agent, rl_nb_nemotron, rl_nb_101]
for _name in ("rl_nb_102", "rl_nb_103", "rl_nb_frontier", "rl_nb_agl"):
    if (REPO / "tools" / f"{_name}.py").exists():
        NOTEBOOKS.append(__import__(_name))


def build(mod) -> tuple[Path, str]:
    out = REPO / f"{mod.TITLE}.ipynb"
    nav = "<!--nav--> PLACEHOLDER"
    if out.exists():
        src = json.loads(out.read_text())["cells"][0]["source"]
        nav = src if isinstance(src, str) else "".join(src)
    cells = [{"cell_type": "markdown", "metadata": {}, "source": nav.splitlines(keepends=True)}]
    for kind, src in mod.CELLS:
        if kind == "code":
            for key, path in EMBED.items():
                if key in src:
                    src = src.replace(key, (REPO / path).read_text().rstrip("\n"))
        cell = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    gpu = getattr(mod, "GPU", mod is not rl_nb_explained)
    meta = {"kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"},
            "colab": {"provenance": [], **({"gpuType": "T4"} if gpu else {})}}
    if gpu:
        meta["accelerator"] = "GPU"
    nb = {"cells": cells, "metadata": meta, "nbformat": 4, "nbformat_minor": 4}
    return out, json.dumps(nb, indent=1, ensure_ascii=False) + "\n"


def main() -> int:
    stale = 0
    for mod in NOTEBOOKS:
        out, text = build(mod)
        if "--check" in sys.argv:
            if not out.exists() or out.read_text() != text:
                print(f"{out.name} is stale: run python tools/make_rl_notebooks.py")
                stale += 1
            else:
                print(f"{out.name} is up to date")
        else:
            out.write_text(text)
            print(f"wrote {out.name} ({len(mod.CELLS) + 1} cells)")
    return 1 if stale else 0


if __name__ == "__main__":
    sys.exit(main())

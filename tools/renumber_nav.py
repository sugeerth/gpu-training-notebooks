#!/usr/bin/env python3
"""Rewrite every notebook's learning-path nav cell (cell 0) from one ordered list.

    python tools/renumber_nav.py            # insert new notebooks (INSERT) and renumber all
    python tools/renumber_nav.py --check    # CI: fail if any nav cell differs

The order is the current chain (read from the nav cells), with notebooks listed in INSERT placed after their anchor.
Only the nav string changes in each file; the rest of the JSON is left byte-for-byte as it was.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
# new notebook -> the notebook it follows
INSERT = {
    "RL_101_Treats_And_Slot_Machines.ipynb": "GRPO_Reasoning_Training.ipynb",
    "RL_102_Grid_Worlds_And_Values.ipynb": "RL_101_Treats_And_Slot_Machines.ipynb",
    "RL_103_Deep_RL_CartPole.ipynb": "RL_102_Grid_Worlds_And_Values.ipynb",
    "RL_PostTraining_Explained.ipynb": "RL_103_Deep_RL_CartPole.ipynb",
    "RL_Frontier_2026_Implemented.ipynb": "RL_PostTraining_Explained.ipynb",
    "RL_Agent_Stays_Environment.ipynb": "RL_Frontier_2026_Implemented.ipynb",
    "Nemotron_RL_Recipe.ipynb": "RL_Agent_Stays_Environment.ipynb",
    "Inference_Lift_From_Scratch.ipynb": "Attention_Kernels_From_Scratch.ipynb",
    "Speculative_Decoding_From_Scratch.ipynb": "Inference_Lift_From_Scratch.ipynb",
    "Attention_Variants_Measured.ipynb": "Speculative_Decoding_From_Scratch.ipynb",
    "Agent_Lightning_Stays_GPU.ipynb": "RL_Agent_Stays_Environment.ipynb",
}


def nav_of(path: Path) -> str:
    src = json.loads(path.read_text())["cells"][0]["source"]
    return src if isinstance(src, str) else "".join(src)


def title(name: str) -> str:
    return name.removesuffix(".ipynb").replace("_", " ")


def order() -> list[str]:
    chain = {}
    for p in REPO.glob("*.ipynb"):
        m = re.search(r"\*\*(\d+)/\d+\*\*", nav_of(p))
        if m and p.name not in INSERT:
            chain[int(m.group(1))] = p.name
    names = [chain[i] for i in sorted(chain)]
    for new, after in INSERT.items():
        if (REPO / new).exists() and new not in names:
            names.insert(names.index(after) + 1, new)
    return names


def nav_text(names: list[str], i: int) -> str:
    parts = ["<!--nav--> [🗺 Learning path](README.md)", f"**{i + 1}/{len(names)}**"]
    if i > 0:
        parts.append(f"◀ [{title(names[i - 1])}](./{names[i - 1]})")
    nxt = f"[{title(names[i + 1])}](./{names[i + 1]}) ▶" if i + 1 < len(names) else None
    return " · ".join(parts + ([nxt] if nxt else []))


def main() -> int:
    names = order()
    changed = 0
    for i, name in enumerate(names):
        path = REPO / name
        old, new = nav_of(path), nav_text(names, i)
        if old == new:
            continue
        changed += 1
        if "--check" in sys.argv:
            print(f"{name}: nav is stale")
            continue
        raw = path.read_text()
        enc_old, enc_new = json.dumps(old, ensure_ascii=False), json.dumps(new, ensure_ascii=False)
        if raw.count(enc_old) != 1:
            print(f"{name}: can't find the nav string exactly once; not touched")
            return 1
        path.write_text(raw.replace(enc_old, enc_new))
    print(f"{len(names)} notebooks in the chain; {changed} nav cell(s) {'stale' if '--check' in sys.argv else 'rewritten'}")
    return 1 if changed and "--check" in sys.argv else 0


if __name__ == "__main__":
    sys.exit(main())

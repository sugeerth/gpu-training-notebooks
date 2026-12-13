#!/usr/bin/env python3
"""Merge the three pocketinfer notebooks' result files into demo/inference-lift.json (the page's reference data).

    python tools/collect_infer_results.py inference_results.json spec_results.json attention_results.json
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "demo" / "inference-lift.json"


def rounded(o):
    if isinstance(o, float):
        return float(f"{o:.4g}")
    if isinstance(o, dict):
        return {k: rounded(v) for k, v in o.items() if k not in ("training",)}
    if isinstance(o, list):
        return [rounded(v) for v in o]
    return o


def main(paths) -> int:
    out = {"measured": dt.date.today().isoformat()}
    for p in paths:
        j = json.loads(Path(p).read_text())
        key = "lift" if "ladder" in j else "spec" if "head_to_head" in j else "attn" if "variants" in j else None
        if key is None:
            print(f"{p}: not a pocketinfer results file"); return 1
        out[key] = rounded(j)
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {OUT.relative_to(OUT.parent.parent)} ({OUT.stat().st_size // 1024} KB): {', '.join(out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

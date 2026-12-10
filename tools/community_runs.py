#!/usr/bin/env python3
"""Community measurements: GitHub issues in, demo/community-runs.json out. Free, no server, no keys.

Someone runs the measuring notebook (Colab, Kaggle, Studio Lab, their own GPU) and presses "Share". That
opens a prefilled issue holding their results link. .github/workflows/community-runs.yml then:

  check   on every new or edited issue: decode, validate, compare with the notebook's predictions, and
          write a summary comment (it never trusts the issue text: strict allow-list, size limits);
  accept  when a maintainer labels the issue `accepted`: append the slim records to
          demo/community-runs.json, which the page plots as predicted-vs-measured for everyone's GPUs.

    python tools/community_runs.py check  $GITHUB_EVENT_PATH  > comment.md
    python tools/community_runs.py accept $GITHUB_EVENT_PATH
    python tools/community_runs.py self-test                  # CI: a synthetic round trip, writes nothing
"""
from __future__ import annotations

import base64
import json
import math
import re
import sys
import zlib
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_will_it_train as V                                   # noqa: E402  the notebook's model

OUT = REPO / "demo" / "community-runs.json"
MAX_BLOB = 60_000            # characters of base64 in the link
MAX_JSON = 2_000_000         # bytes after decompression: no zip bombs
MAX_RUNS = 80
# What the notebook ran when a key is missing (mirrors MEASURE_DEFAULTS in demo/will-it-train.js).
MEASURE_DEFAULTS = {"n": 1, "shard": "ddp", "flash": 1, "liger": 0, "packing": 1, "compile": 0, "precision": "mixed",
                    "actOffload": 0, "optOffload": 0, "loraExperts": 0, "group": 8, "rollout": "hf", "genChunks": 1,
                    "rlSleep": 0, "tokens": 1e7, "rank": 16}
CFG_KEYS = {"model", "method", "objective", "seq", "mb", "ckpt", "optim", "rank", "flash", "liger", "packing", "compile",
            "precision", "group", "rollout", "genChunks", "rlSleep", "loraExperts", "actOffload", "optOffload"}
MEAS_KEYS = {"peak": (1, 400_000), "tok_s": (0, 5e7), "gen_s": (0, 1e5), "train_s": (0, 1e5)}
SAFE = re.compile(r"[^A-Za-z0-9 ()._+\-/]")


class Invalid(ValueError):
    pass


def _model():
    models = json.loads((REPO / "demo" / "train-models.json").read_text())["models"]
    return models, V.load_python_model(models)


def extract(text: str) -> dict:
    """The results payload from an issue body: a #run= link, or pasted JSON."""
    text = text or ""
    m = re.search(r"#run=([A-Za-z0-9_\-]+)", text)
    if m:
        blob = m.group(1)
        if len(blob) > MAX_BLOB:
            raise Invalid(f"the link is {len(blob):,} characters; the limit is {MAX_BLOB:,}")
        try:
            raw = base64.urlsafe_b64decode(blob + "=" * (-len(blob) % 4))
            d = zlib.decompressobj()
            data = d.decompress(raw, MAX_JSON)
            if d.unconsumed_tail:
                raise Invalid("the decompressed results are too large")
            return json.loads(data)
        except Invalid:
            raise
        except Exception as e:
            raise Invalid(f"could not decode the link: {type(e).__name__}") from None
    m = re.search(r"\{.*\}", text, re.S)
    if m and len(m.group(0)) <= MAX_JSON:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass
    raise Invalid("no results found: paste the link the notebook printed (it contains #run=)")


def _num(x, lo, hi, what):
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or not lo <= x <= hi:
        raise Invalid(f"{what} is out of range")
    return x


def clean(payload: dict, models: dict, ns: dict, issue: int | None = None) -> list[dict]:
    """Validated, slim records: only allow-listed keys, every value checked against the catalog."""
    if not isinstance(payload, dict) or not isinstance(payload.get("runs"), list):
        raise Invalid("not a will-it-train results payload")
    gpu_key = payload.get("gpu_key")
    if gpu_key not in ns["TRAIN_GPUS"]:
        raise Invalid(f"unknown GPU {str(gpu_key)[:40]!r}: the page can't predict it")
    if not payload["runs"] or len(payload["runs"]) > MAX_RUNS:
        raise Invalid(f"expected 1 to {MAX_RUNS} runs")
    head = {"gpu_key": gpu_key, "gpu": SAFE.sub("", str(payload.get("gpu", "")))[:60],
            "platform": SAFE.sub("", str(payload.get("platform", "")))[:30],
            "torch": SAFE.sub("", str(payload.get("torch", "")))[:30],
            "when": str(payload.get("when", ""))[:10] if re.fullmatch(r"\d{4}-\d\d-\d\d", str(payload.get("when", ""))[:10]) else "",
            "issue": issue}
    if "SYNTHETIC" in str(payload.get("gpu", "")).upper():
        raise Invalid("this is a synthetic test payload, not a measurement")
    out = []
    for i, run in enumerate(payload["runs"]):
        if not isinstance(run, dict) or not isinstance(run.get("cfg"), dict):
            raise Invalid(f"run {i + 1} has no configuration")
        cfg = {k: v for k, v in run["cfg"].items() if k in CFG_KEYS}
        if cfg.get("model") not in models:
            raise Invalid(f"run {i + 1}: unknown model {str(cfg.get('model'))[:40]!r}")
        for k, table in (("method", "TRAIN_METHODS"), ("objective", "TRAIN_OBJECTIVES"), ("optim", "TRAIN_OPTIMIZERS"),
                         ("rollout", "TRAIN_ROLLOUT")):
            if k in cfg and cfg[k] not in ns[table]:
                raise Invalid(f"run {i + 1}: unknown {k} {str(cfg[k])[:30]!r}")
        if cfg.get("precision", "mixed") not in ("mixed", "bf16", "fp8"):
            raise Invalid(f"run {i + 1}: unknown precision")
        for k in CFG_KEYS - {"model", "method", "objective", "optim", "rollout", "precision"}:
            if k in cfg:
                cfg[k] = _num(cfg[k], 0, 1 << 20, f"run {i + 1}: {k}")
        oom = run.get("oom") is True
        rec = dict(head, cfg=cfg, oom=oom)
        if not oom:
            meas = run.get("meas")
            if not isinstance(meas, dict) or "peak" not in meas or "tok_s" not in meas:
                raise Invalid(f"run {i + 1} has no measurement")
            rec["meas"] = {k: round(_num(meas[k], lo, hi, f"run {i + 1}: {k}"), 2)
                           for k, (lo, hi) in MEAS_KEYS.items() if k in meas}
        out.append(rec)
    return out


def predict(rec: dict, ns: dict) -> dict:
    c = dict(V.DEFAULT, **MEASURE_DEFAULTS)
    c.update(gpu=rec["gpu_key"], **rec["cfg"])
    return ns["train_fit"](c)


def summary(recs: list[dict], ns: dict) -> str:
    rows, errs = [], []
    for r in recs:
        p = predict(r, ns)
        c = r["cfg"]
        knobs = [k for k, on in (("ckpt", c.get("ckpt")), ("fused CE", c.get("liger")), ("eager", c.get("flash") == 0),
                                 ("compile", c.get("compile")), (c.get("optim", ""), c.get("optim", "adamw") != "adamw"),
                                 (c.get("precision", ""), c.get("precision", "mixed") != "mixed")) if on]
        name = (f"{c['model']} · {c['method']} · {c.get('objective', 'sft')} · {c.get('seq')}×{c.get('mb')}"
                + (f" · {', '.join(knobs)}" if knobs else ""))
        if r["oom"]:
            rows.append(f"| {name} | {p['allocated'] / 1e9:.2f} | OOM | {'✓ predicted' if p['verdict'] == 'no' else 'predicted it fits'} | |")
            continue
        m = r["meas"]["peak"] * 1e6
        e = (p["allocated"] - m) / m
        errs.append(abs(e))
        flag = " ⚠" if abs(e) > 0.5 else ""
        rows.append(f"| {name} | {p['allocated'] / 1e9:.2f} | {m / 1e9:.2f} | {e:+.0%}{flag} | {r['meas']['tok_s']:,.0f} |")
    errs.sort()
    med = errs[len(errs) // 2] if errs else None
    head = recs[0]
    return "\n".join([
        f"**{len(recs)} runs on {head['gpu'] or head['gpu_key']}** ({head['platform'] or 'unknown platform'}, torch {head['torch'] or '?'}).",
        f"Median prediction error on peak memory: **{med:.0%}**." if med is not None else "",
        "", "| run | predicted GB | measured GB | error | tok/s |", "|---|---:|---:|---:|---:|", *rows, "",
        "⚠ = the model is off by more than 50%: worth a look before accepting." if any("⚠" in x for x in rows) else "",
        "A maintainer adds the `accepted` label to put these on the page's community chart.",
    ])


def _issue(event_path: str) -> dict:
    ev = json.loads(Path(event_path).read_text())
    return ev["issue"]


def main(argv: list[str]) -> int:
    if not argv or argv[0] not in ("check", "accept", "self-test"):
        print(__doc__)
        return 2
    models, ns = _model()
    if argv[0] == "self-test":
        return self_test(models, ns)
    issue = _issue(argv[1])
    try:
        recs = clean(extract(issue.get("body") or ""), models, ns, issue["number"])
    except Invalid as e:
        print(f"**Couldn't read these results:** {e}.\n\nPaste the link the notebook printed at the end "
              "(it contains `#run=`), or the contents of `will_it_train_results.json`, and edit the issue.")
        return 1
    if argv[0] == "check":
        print(summary(recs, ns))
        return 0
    data = json.loads(OUT.read_text()) if OUT.exists() else {"runs": []}
    data["runs"] = [r for r in data["runs"] if r.get("issue") != issue["number"]] + recs   # re-accepting replaces
    OUT.write_text(json.dumps(data, indent=1) + "\n")
    print(f"accepted {len(recs)} runs from #{issue['number']}; {len(data['runs'])} community runs in total")
    return 0


def self_test(models: dict, ns: dict) -> int:
    run = {"cfg": {"model": "Qwen2.5-0.5B", "method": "lora", "objective": "sft", "seq": 512, "mb": 2, "ckpt": 1,
                   "optim": "adamw", "flash": 1, "liger": 1, "precision": "mixed", "evil": "<script>"},
           "oom": False, "meas": {"peak": 2100.0, "tok_s": 9000.0, "extra": 1}}
    good = {"gpu": "Tesla T4 <b>", "gpu_key": "T4", "platform": "Colab", "torch": "2.9", "when": "2026-12-10", "runs": [run]}
    blob = base64.urlsafe_b64encode(zlib.compress(json.dumps(good).encode(), 9)).decode().rstrip("=")
    recs = clean(extract(f"Here you go: https://x/demo/will-it-train.html#run={blob} thanks"), models, ns, 7)
    assert recs[0]["gpu"] == "Tesla T4 b" and "evil" not in recs[0]["cfg"] and "extra" not in recs[0]["meas"], recs
    assert "| Qwen2.5-0.5B" in summary(recs, ns)
    bad = [dict(good, gpu_key="H9000"), dict(good, runs=[dict(run, meas={"peak": float("nan"), "tok_s": 1})]),
           dict(good, runs=[dict(run, cfg=dict(run["cfg"], model="../../etc"))]), dict(good, gpu="T4 SYNTHETIC")]
    for b in bad:
        try:
            clean(b, models, ns)
            raise AssertionError(f"accepted a bad payload: {b}")
        except Invalid:
            pass
    bomb = base64.urlsafe_b64encode(zlib.compress(b"{" + b" " * 50_000_000, 9)).decode().rstrip("=")
    try:
        extract("#run=" + bomb)
        raise AssertionError("accepted a zip bomb")
    except Invalid:
        pass
    print("community runs: decode, allow-list, range checks and size limits all hold")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

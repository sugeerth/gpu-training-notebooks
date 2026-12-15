"""Agent Lightning rollout hooks: append one line per finished rollout to a JSONL log the notebook plots.

Passed to the trainer as `agentlightning.hooks=<path to this file>`. Agent Lightning loads the single RolloutHooks
subclass it finds here.
"""
from __future__ import annotations

import json
import os
import time

from agentlightning.hooks import RolloutHooks

LOG = os.environ.get("AGL_STAYS_LOG", "agl_stays_rollouts.jsonl")


class StaysLog(RolloutHooks):
    def on_startup(self, store=None) -> None:
        self.t0 = time.time()

    def on_succeeded(self, rollout, events, store) -> None:
        flat = [e for evs in events.values() for e in evs]
        summary = next((e.data for e in reversed(flat) if e.event_type == "stays_summary"), {})
        model_calls = [e for e in flat if e.event_type == "model_request"]
        versions = [e.data.get("model_version") for e in model_calls if e.data.get("model_version") is not None]
        row = {"t": round(time.time() - self.t0, 1), "train": rollout.is_train,
               "model_version": max(versions) if versions else None, "model_calls": len(model_calls), **summary}
        with open(LOG, "a") as f:
            f.write(json.dumps(row) + "\n")

    def on_failed(self, rollout, store) -> None:
        with open(LOG, "a") as f:
            f.write(json.dumps({"t": round(time.time() - self.t0, 1), "train": rollout.is_train, "failed": True,
                                "error": rollout.status.error_message}) + "\n")

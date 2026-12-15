"""End-to-end check of the Agent Lightning wiring for the Stays agent, on CPU, with a scripted stand-in for vLLM.

Runs the real `agl-server` and `agl-controller` (local runner), registers a fake OpenAI-compatible model server,
enqueues rollouts the way the verl trainer does, and checks that:

  * the controller starts `agl_stays_agent:StaysAgent` with the task from `env_map`;
  * every model call goes through the gateway in train mode (tools passed, token ids requested) and is recorded;
  * the reward the gateway stores equals the reward the environment gives for the same actions;
  * the hooks file turns a finished rollout into one JSONL row.

Only the GPU half (vLLM + verl updating the weights) is not exercised here: that runs in the notebook.

    pip install agentlightning transformers && python tools/test_agl_stays.py
"""
from __future__ import annotations

import asyncio
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

try:
    import httpx
    import uvicorn
    from fastapi import FastAPI, Request
    import agentlightning  # noqa: F401
except ImportError as e:            # CI installs these; elsewhere say what is missing
    print(f"SKIP: {e.name} not installed (pip install agentlightning transformers)")
    sys.exit(0)

import agl_stays_agent as A  # noqa: E402
import train_stays_agl as T  # noqa: E402
import stays_env as S  # noqa: E402

KEY = "test-key"
TASKS = [(r["seed"], r["task_type"]) for r in T.tasks(0, 8)]       # the trainer's own dataset rows


# ------------------------------------------------------------------------------- a scripted "model"
def oracle_calls(seed: int, task_type: str) -> list[dict]:
    env = S.StaysEnv()
    env.reset(seed=seed, task_type=task_type)
    S.oracle(env)
    return [{"name": t["tool"], "arguments": t["args"]} for t in env.trace]


GOALS = {}
for s, t in TASKS:
    env = S.StaysEnv()
    GOALS[env.reset(seed=s, task_type=t)] = (s, t)


def policy(messages: list[dict]) -> str:
    """Even seeds: replay the oracle one tool call per turn. Odd seeds: give up at once (the env decides the reward)."""
    seed, task_type = GOALS[messages[1]["content"]]
    done = sum(m["role"] == "assistant" for m in messages)
    calls = oracle_calls(seed, task_type) if seed % 2 == 0 else []
    if done < len(calls):
        return "<tool_call>\n" + json.dumps(calls[done]) + "\n</tool_call>"
    return "All done."


def fake_vllm() -> FastAPI:
    app = FastAPI()
    app.state.requests = []

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        body = await request.json()
        app.state.requests.append(body)
        text = policy(body["messages"])
        ids = [ord(c) % 1000 for c in text]
        return {"id": "x", "object": "chat.completion", "model": body["model"],
                "prompt_token_ids": list(range(10)),
                "choices": [{"index": 0, "finish_reason": "stop", "token_ids": ids,
                             "message": {"role": "assistant", "content": text},
                             "logprobs": {"content": [{"token": c, "logprob": -0.1} for c in text]}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": len(ids), "total_tokens": 10 + len(ids)}}
    return app


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_http(url: str, secs: float = 60) -> None:
    t0 = time.time()
    while time.time() - t0 < secs:
        try:
            if httpx.get(url, timeout=2).status_code < 500:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.3)
    raise TimeoutError(url)


def expected(seed: int, task_type: str) -> dict:
    """The same agent loop, in-process, with the same scripted model: what the gateway should end up storing."""
    async def chat(messages, tools):
        return {"role": "assistant", "content": policy(messages)}
    return asyncio.run(A.run_task(chat, seed, task_type))


def check_configs() -> bool:
    """If verl is installed (even with --no-deps), check both presets' overrides against its real config files."""
    import importlib.util
    spec = importlib.util.find_spec("verl")
    if spec is None or not spec.submodule_search_locations:
        print("  (verl not installed: config check skipped)")
        return True
    verl_cfg = Path(list(spec.submodule_search_locations)[0]) / "trainer" / "config"
    agl_cfg = Path(importlib.util.find_spec("agentlightning").submodule_search_locations[0]) / "verl" / "config.yaml"
    tmp = Path(tempfile.mkdtemp())          # same config, but found by path: importing verl would need torch
    (tmp / "config.yaml").write_text(agl_cfg.read_text().replace("pkg://verl/trainer/config", f"file://{verl_cfg}"))
    ok = True
    for preset in T.PRESETS:
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = T.main(["--check-config", "--preset", preset, "--config-dir", str(tmp)])
        print(f"  verl config, preset {preset}: " + ("ok" if rc == 0 else "FAIL\n" + buf.getvalue()[-1500:]))
        ok &= rc == 0
    return ok


def main() -> int:
    ok_cfg = check_configs()
    bin_dir = Path(sys.executable).parent
    vport, aport = free_port(), free_port()
    fake = fake_vllm()
    server = uvicorn.Server(uvicorn.Config(fake, host="127.0.0.1", port=vport, log_level="error"))
    threading.Thread(target=server.run, daemon=True).start()
    wait_http(f"http://127.0.0.1:{vport}/docs")

    tmp = Path(tempfile.mkdtemp())
    env = {**os.environ, "PYTHONPATH": f"{ROOT / 'scripts'}{os.pathsep}{os.environ.get('PYTHONPATH', '')}",
           "HF_HUB_OFFLINE": "1"}
    procs = [subprocess.Popen([str(bin_dir / "agl-server"), f"port={aport}", f"key={KEY}", "host=127.0.0.1",
                               "default_proxy.model_name=fake-policy", f"hydra.run.dir={tmp}/server"],
                              env=env, stdout=open(tmp / "server.log", "w"), stderr=subprocess.STDOUT)]
    api = f"http://127.0.0.1:{aport}"
    H = {"Authorization": f"Bearer {KEY}"}
    ok = ok_cfg
    try:
        wait_http(f"{api}/healthz")
        httpx.post(f"{api}/api/models", headers=H, json=[{"model": "fake-policy",
                   "endpoint": f"http://127.0.0.1:{vport}/v1", "version": 0}]).raise_for_status()
        procs.append(subprocess.Popen([str(bin_dir / "agl-controller"), "runner_type=local", f"agl_server.url={api}",
                                       f"agl_server.key={KEY}", "local_runner.poll_interval=1",
                                       f"hydra.run.dir={tmp}/controller"],
                                      env=env, stdout=open(tmp / "controller.log", "w"), stderr=subprocess.STDOUT))
        local = {"agent_class": "agl_stays_agent:StaysAgent",
                 "env_map": T.ENV_MAP}
        created = httpx.post(f"{api}/api/rollouts", headers=H, json=[
            {"input": row, "is_train": True, "rollout_id": f"r{row['seed']}",
             "config": {"timeout_seconds": 120, "local": local}} for row in T.tasks(0, len(TASKS), 200)]).raise_for_status().json()
        ids = [r["rollout_id"] for r in created]

        t0, states = time.time(), {}
        while time.time() - t0 < 240:
            states = {i: httpx.get(f"{api}/api/rollouts/{i}", headers=H).json()["rollout"] for i in ids}
            if all(r["status"]["state"] in ("succeeded", "failed") for r in states.values()):
                break
            time.sleep(1)

        from agentlightning.schemas import Event, Rollout
        os.environ["AGL_STAYS_LOG"] = str(tmp / "rollouts.jsonl")
        import importlib
        import agl_stays_hooks
        importlib.reload(agl_stays_hooks)
        hooks = agl_stays_hooks.StaysLog()
        hooks.on_startup()

        for (seed, task_type), rid in zip(TASKS, ids):
            st = states[rid]["status"]["state"]
            events = [Event(**e) for e in httpx.get(f"{api}/api/rollouts/{rid}/events", headers=H).json()]
            reward = [e.data["value"] for e in events if e.event_type == "reward"]
            calls = [e for e in events if e.event_type == "model_request"]
            want = expected(seed, task_type)
            req = calls[-1].data["request"] if calls else {}
            checks = {
                "succeeded": st == "succeeded",
                "reward matches env": reward == [want["reward"]],
                "one gateway record per turn": len(calls) == want["turns"],
                "train-mode request": req.get("return_token_ids") is True and req.get("logprobs") is True
                                      and req.get("model") == "fake-policy",
                "tools passed": len(req.get("tools", [])) == len(S.TOOLS),
                "max_tokens from the dataset row": req.get("max_tokens") == 200,
                "tool results fed back": sum(m["role"] == "tool" for m in req.get("messages", [])) == want["tools_called"],
            }
            hooks.on_succeeded(Rollout(**states[rid]),
                               {"0": events}, None)
            bad = [k for k, v in checks.items() if not v]
            ok &= not bad
            print(f"  seed {seed} {task_type:8s} reward {reward[0] if reward else None!s:5} "
                  f"(env {want['reward']:.2f}) turns {len(calls)}  " + ("ok" if not bad else "FAIL: " + ", ".join(bad)))

        rows = [json.loads(line) for line in open(tmp / "rollouts.jsonl")]
        hook_ok = len(rows) == len(TASKS) and all({"reward", "solved", "turns", "train"} <= set(r) for r in rows)
        solved_even = all(r["solved"] for r in rows if r["seed"] % 2 == 0)
        print(f"  hooks log: {len(rows)} rows, oracle replays solved: {solved_even}")
        ok &= hook_ok and solved_even
    finally:
        for p in procs:
            p.terminate()
        for p in procs:
            try:
                p.wait(10)
            except subprocess.TimeoutExpired:
                p.kill()
        server.should_exit = True
        if not ok:
            for name in ("server.log", "controller.log"):
                print(f"--- {name}\n" + (tmp / name).read_text()[-3000:])
    print("all checks passed" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

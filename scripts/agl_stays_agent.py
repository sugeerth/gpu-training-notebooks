"""The Stays agent, as Agent Lightning runs it: one rollout = one process = one booking task.

Agent Lightning (v1) never imports your model code. Its controller starts this class once per task with three
environment variables, and everything else is plain HTTP:

    AGL_OPENAI_BASE_URL   an OpenAI-compatible endpoint. Behind it: vLLM serving the policy being trained.
                          The gateway records every request and the token ids that came back.
    AGL_EVENT_URL         where the agent reports its reward (and any extra events).
    STAYS_SEED, ...       the task itself, copied from the dataset row (see `env_map` in train_stays_agl.py).

So the agent below is just the ordinary tool-calling loop over `stays_env`, the same loop the TRL notebook uses.
Nothing in it knows it is being trained. Agent Lightning's claim is exactly that: train an agent with RL without
changing the agent.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stays_env as S  # noqa: E402


def tool_schemas() -> list[dict]:
    """OpenAI function schemas for the environment's tools, read from their docstrings."""
    from transformers.utils import get_json_schema
    env = S.StaysEnv()
    return [get_json_schema(getattr(env, name)) for name in S.TOOLS]


def raw_text(message: dict) -> str:
    """The assistant turn exactly as the model wrote it, with any tool calls folded back in as <tool_call> text.

    Keeping the raw text (rather than structured tool_calls) makes the next prompt start with the same tokens the
    model produced, so Agent Lightning can stitch the whole conversation into one training sequence."""
    text = message.get("content") or ""
    for tc in message.get("tool_calls") or []:
        fn = tc.get("function", {})
        args = fn.get("arguments") or "{}"
        try:
            args = json.loads(args) if isinstance(args, str) else args
        except json.JSONDecodeError:
            pass
        text += "\n<tool_call>\n" + json.dumps({"name": fn.get("name"), "arguments": args}) + "\n</tool_call>"
    return text.strip()


async def run_task(chat, seed: int, task_type: str, max_turns: int = 8) -> dict:
    """The agent loop. `chat(messages, tools) -> assistant message dict`. Returns the verified outcome."""
    env = S.StaysEnv()
    task = env.reset(seed=seed, task_type=task_type)
    tools = tool_schemas()
    messages = [{"role": "system", "content": S.SYSTEM}, {"role": "user", "content": task}]
    for _ in range(max_turns):
        text = raw_text(await chat(messages, tools))
        messages.append({"role": "assistant", "content": text})
        calls = S.parse_tool_calls(text)
        if not calls:
            break
        for call in calls:
            messages.append({"role": "tool", "content": S.call_tool(env, call)})
    checks = S.verify(env.initial, env.state)
    return {"seed": seed, "type": env.initial["type"], "reward": S.score(checks),
            "solved": all(c["ok"] for c in checks), "turns": sum(m["role"] == "assistant" for m in messages),
            "tools_called": len(env.trace)}


class StaysAgent:
    """Entry point for Agent Lightning's local controller: `agent_class = "agl_stays_agent:StaysAgent"`."""

    async def run(self) -> None:
        key = os.environ.get("AGL_KEY", "")
        headers = {"Authorization": f"Bearer {key}"}
        base = os.environ["AGL_OPENAI_BASE_URL"].rstrip("/")
        params = {"temperature": float(os.environ.get("STAYS_TEMPERATURE", "1.0")),
                  "max_tokens": int(os.environ.get("STAYS_MAX_TOKENS", "384")),
                  # Qwen3: answer directly; the reasoning lives in the tool calls.
                  "chat_template_kwargs": {"enable_thinking": False}}

        async with httpx.AsyncClient(timeout=300.0, headers=headers) as http:
            async def chat(messages, tools):
                for attempt in range(6):
                    r = await http.post(f"{base}/chat/completions",
                                        json={"model": "auto", "messages": messages, "tools": tools, **params})
                    if r.status_code in (429, 503) and attempt < 5:      # gateway paused for a weight update
                        await asyncio.sleep(float(r.headers.get("retry-after", 5)))
                        continue
                    r.raise_for_status()
                    return r.json()["choices"][0]["message"]

            out = await run_task(chat, int(os.environ["STAYS_SEED"]), os.environ["STAYS_TASK_TYPE"],
                                 int(os.environ.get("STAYS_MAX_TURNS", "8")))
            events = os.environ["AGL_EVENT_URL"]
            # Any event type is stored as-is; the hooks file turns "stays_summary" into the training log.
            (await http.post(events, json={"event_type": "stays_summary", "data": out})).raise_for_status()
            (await http.post(events, json={"event_type": "reward",
                                           "data": {"value": out["reward"], "source": "agent",
                                                    "message": f"{out['type']}: solved={out['solved']}"}})).raise_for_status()

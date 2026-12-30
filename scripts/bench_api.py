#!/usr/bin/env python3
"""Quick OpenAI-compatible API check/bench for the Tierfall fork."""

import json, os, sys, time, urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else f"http://127.0.0.1:{os.environ.get('PORT', '8789')}/v1"
MODE = sys.argv[2] if len(sys.argv) > 2 else "chat"
MODEL = sys.argv[3] if len(sys.argv) > 3 else "qwen4-35b-a3b"


def post(path, payload):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    return urllib.request.urlopen(req, timeout=1800)


if MODE == "chat":
    prompt = "Write a short Rust function that reverses a string. Only code."
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "max_tokens": 512,
        "temperature": 0.0,
    }
    t0 = time.time()
    ttft = None
    text = ""
    usage = None
    with post("/chat/completions", body) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            j = json.loads(data)
            ch = j.get("choices", [{}])[0]
            delta = ch.get("delta", {})
            c = delta.get("content") or ""
            if c and ttft is None:
                ttft = time.time() - t0
            text += c
            if j.get("usage"):
                usage = j["usage"]
    dt = time.time() - t0
    n = (usage or {}).get("completion_tokens")
    print(
        f"mode=chat elapsed={dt:.2f}s ttft={ttft if ttft is None else round(ttft, 2)}s tokens={n} usage={usage}"
    )
    if n and dt:
        print(f"tok/s total={n / dt:.1f}")
    print("--- text ---")
    print(text[:600])
elif MODE == "tool":
    body = {
        "model": MODEL,
        "stream": False,
        "max_tokens": 256,
        "temperature": 0.0,
        "messages": [
            {
                "role": "user",
                "content": "What is the weather in Paris right now? Use the tool.",
            }
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Current weather for a city",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }
        ],
    }
    t0 = time.time()
    with post("/chat/completions", body) as r:
        j = json.loads(r.read())
    print(f"mode=tool elapsed={time.time() - t0:.2f}s usage={j.get('usage')}")
    msg = j["choices"][0]["message"]
    print(
        json.dumps(
            {"content": msg.get("content"), "tool_calls": msg.get("tool_calls")},
            ensure_ascii=False,
        )[:800]
    )
elif MODE == "raw":
    body = {
        "model": MODEL,
        "stream": False,
        "max_tokens": 64,
        "temperature": 0.0,
        "messages": [
            {"role": "user", "content": sys.argv[4] if len(sys.argv) > 4 else "hi"}
        ],
    }
    t0 = time.time()
    with post("/chat/completions", body) as r:
        j = json.loads(r.read())
    print(f"elapsed={time.time() - t0:.2f}s usage={j.get('usage')}")
    print(j["choices"][0]["message"].get("content", "")[:800])

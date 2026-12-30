#!/usr/bin/env python3
"""Uniform API benchmarks for the LocalMaxxer headless server (stdlib only).

Usage:
  python3 scripts-headless/bench.py bench --mode short [--count 3] [--out r.json]
  python3 scripts-headless/bench.py bench --mode long [--count 3] [--out r.json]
  python3 scripts-headless/bench.py bench --mode prefill [--base STR] [--reps 100] [--max-tokens 8]
  python3 scripts-headless/bench.py bench --mode file --file /tmp/opencode/p100k.txt --count 2
  python3 scripts-headless/bench.py stats [--out stats.json]

Env: PORT=8789 (default), MODEL=qwen4-35b-a3b (default).
Common flags: --load (POST /v1/model/load), --wait-loaded, --timeout 7200,
--temperature 0.0, --tools 0|1, --max-tokens N, --count N, --out PATH.
Each request prints one compact JSON line (no response text); --out gets the list.
"""

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

BASE = "http://127.0.0.1:%s" % os.environ.get("PORT", "8789")
MODEL = os.environ.get("MODEL", "qwen4-35b-a3b")

SHORT_PROMPT = (
    "Write a short Python function that reverses a string and explain it briefly."
)
LONG_BASE = (
    "Remote sensing satellites measure ocean color to estimate phytoplankton biomass and "
    "detect harmful algal blooms across coastal regions while oceanographers compare "
    "multi-spectral reflectance bands. "
)
PREFILL_BASE = (
    "Remote sensing satellites measure ocean color to estimate phytoplankton biomass and "
    "detect harmful algal blooms across coastal regions. "
)

TOOLS = [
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
]


def get_json(path, timeout):
    with urllib.request.urlopen(BASE + path, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def post_json(path, payload, timeout):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    return urllib.request.urlopen(req, timeout=timeout)


def err(msg):
    print(msg, file=sys.stderr, flush=True)


def wait_loaded(max_wait=120):
    deadline = time.monotonic() + max_wait
    while True:
        try:
            st = get_json("/stats", 60)
            if st.get("loaded"):
                return True
            err("waiting for loaded=true (state=%s)" % st.get("state"))
        except Exception as e:
            err("wait-loaded /stats error: %s" % e)
        if time.monotonic() >= deadline:
            err("wait-loaded: timed out after %ss" % max_wait)
            return False
        time.sleep(1)


def build_prompt(args):
    if args.mode == "short":
        return SHORT_PROMPT
    if args.mode == "long":
        base = args.base or LONG_BASE
        return (
            "\n".join([base] * args.reps)
            + "\nExplain in two sentences why ocean color matters."
        )
    if args.mode == "prefill":
        base = args.base or PREFILL_BASE
        return "\n".join([base] * args.reps) + "\nReply with one short sentence."
    if args.mode == "file":
        if not args.file:
            raise ValueError("--file is required for --mode file")
        with open(args.file, "r", encoding="utf-8", errors="replace") as f:
            return f.read()
    raise ValueError("unknown mode: %s" % args.mode)


def parse_payload(j, state):
    """Pull text and usage out of one SSE chunk or a full non-stream JSON."""
    text = ""
    choices = j.get("choices") or []
    if choices:
        ch = choices[0]
        msg = ch.get("delta") if state["stream"] else ch.get("message")
        msg = msg or {}
        c = msg.get("content")
        if c is None:
            c = msg.get("reasoning_content") or msg.get("reasoning") or ""
        if isinstance(c, str) and c:
            text = c
    if j.get("usage"):
        state["usage"] = j["usage"]
    return text


def do_chat(prompt, args, max_tokens):
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "max_tokens": max_tokens,
        "temperature": args.temperature,
    }
    if args.tools:
        body["tools"] = TOOLS

    t0 = time.monotonic()
    text = ""
    ttft = None
    usage = None
    state = {"stream": True, "usage": None}

    with post_json("/v1/chat/completions", body, args.timeout) as resp:
        is_sse = None
        rest = []
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line:
                continue
            if is_sse is None:
                is_sse = line.startswith("data:")
            if not is_sse:
                rest.append(line)
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                j = json.loads(data)
            except ValueError:
                continue
            chunk = parse_payload(j, state)
            if chunk and ttft is None:
                ttft = time.monotonic() - t0
            text += chunk
        if not is_sse:
            state["stream"] = False
            j = json.loads("\n".join(rest))
            text = parse_payload(j, state)
            if text and ttft is None:
                ttft = time.monotonic() - t0
        usage = state["usage"]

    secs = time.monotonic() - t0
    return {
        "secs": round(secs, 3),
        "ttft_ms": round(ttft * 1000.0, 1) if ttft is not None else None,
        "tokens": (usage or {}).get("completion_tokens"),
        "text": text,
    }


def collect_last():
    try:
        st = get_json("/stats", 5)
    except Exception as e:
        err("/stats error: %s" % e)
        return {}
    last = st.get("last")
    return last if isinstance(last, dict) else {}


def make_record(args, rep, prompt, max_tokens, timing, error=None):
    last = collect_last()
    secs = timing.get("secs") if timing else None
    tokens = (timing or {}).get("tokens")
    if tokens is None:
        tokens = last.get("tokens")
    tok_s = None
    if tokens and secs and secs > 0:
        tok_s = round(tokens / secs, 2)
    elif last.get("tok_s") is not None:
        tok_s = last.get("tok_s")
    text = (timing or {}).get("text", "")
    return {
        "mode": args.mode,
        "rep": rep,
        "ok": error is None,
        "prompt_chars": len(prompt),
        "max_tokens": max_tokens,
        "secs": secs if secs is not None else last.get("secs"),
        "ttft_ms": (timing or {}).get("ttft_ms") if timing else last.get("ttft_ms"),
        "tokens": tokens,
        "tok_s": tok_s,
        "reused_tokens": last.get("reused_tokens"),
        "prompt_tokens": last.get("prompt_tokens"),
        "hit_rate": last.get("hit_rate"),
        "slots_used": last.get("slots_used"),
        "text_len": len(text),
        "text_preview": text[:80],
        "error": error,
    }


def cmd_bench(args):
    defaults = {"short": 64, "long": 64, "prefill": 8, "file": 32}
    reps_default = {"long": 90, "prefill": 100}
    max_tokens = args.max_tokens if args.max_tokens is not None else defaults[args.mode]
    if args.reps is None:
        args.reps = reps_default.get(args.mode, 1)

    try:
        prompt = build_prompt(args)
    except Exception as e:
        err("prompt error: %s" % e)
        return 1

    try:
        if args.load:
            with post_json("/v1/model/load", {}, 60) as r:
                err("load: %s" % r.read().decode("utf-8", "replace").strip())
        if args.wait_loaded and not wait_loaded():
            return 1
    except Exception as e:
        err("prepare error: %s" % e)
        return 1

    records = []
    failed = 0
    for i in range(1, args.count + 1):
        timing = None
        error = None
        try:
            timing = do_chat(prompt, args, max_tokens)
        except (
            urllib.error.URLError,
            urllib.error.HTTPError,
            OSError,
            ValueError,
        ) as e:
            error = "%s: %s" % (type(e).__name__, e)
            err("rep %d failed: %s" % (i, error))
            failed += 1
        rec = make_record(args, i, prompt, max_tokens, timing, error)
        records.append(rec)
        print(json.dumps(rec, ensure_ascii=False, separators=(",", ":")), flush=True)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, indent=2)
            f.write("\n")
    return 1 if failed else 0


def cmd_stats(args):
    try:
        st = get_json("/stats", 60)
    except Exception as e:
        err("stats error: %s" % e)
        return 1
    print(json.dumps(st, ensure_ascii=False, indent=2))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(st, f, ensure_ascii=False, indent=2)
            f.write("\n")
    return 0


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser(
        "bench", help="run streaming chat completions and report /stats last"
    )
    b.add_argument(
        "--mode", required=True, choices=["short", "long", "prefill", "file"]
    )
    b.add_argument("--file", help="prompt text file for --mode file")
    b.add_argument("--base", help="override base string for --mode long/prefill")
    b.add_argument(
        "--reps", type=int, help="base repetitions for --mode long (90) / prefill (100)"
    )
    b.add_argument(
        "--count", type=int, default=3, help="number of requests (default 3)"
    )
    b.add_argument(
        "--max-tokens", type=int, help="max_tokens (default: 64/64/8/32 by mode)"
    )
    b.add_argument("--temperature", type=float, default=0.0)
    b.add_argument(
        "--tools",
        type=int,
        choices=[0, 1],
        default=0,
        help="attach a sample tool schema",
    )
    b.add_argument(
        "--wait-loaded",
        action="store_true",
        help="poll /stats every 1s until loaded=true (max 120s)",
    )
    b.add_argument(
        "--load", action="store_true", help="POST /v1/model/load {} before the tests"
    )
    b.add_argument(
        "--timeout",
        type=int,
        default=7200,
        help="chat urlopen timeout in seconds (default 7200)",
    )
    b.add_argument("--out", help="write the list of records as JSON")
    b.set_defaults(func=cmd_bench)

    s = sub.add_parser("stats", help="GET /stats and pretty-print JSON")
    s.add_argument("--out", help="write stats JSON")
    s.set_defaults(func=cmd_stats)

    args = p.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

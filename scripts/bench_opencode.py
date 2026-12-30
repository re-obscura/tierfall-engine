#!/usr/bin/env python3
"""Benchmark the Tierfall engine on an OpenCode-shaped request (stdlib only).

Usage:
  python3 scripts/bench_opencode.py real --pad-file /tmp/opencode/p500k.txt --count 1 --out r.json
  python3 scripts/bench_opencode.py real --pad-file /tmp/opencode/p100k.txt --pad-repeat 4 --max-tokens 128
  python3 scripts/bench_opencode.py scenarios --max-tokens 1.0
  python3 scripts/bench_opencode.py tokens --file /tmp/opencode/p100k.txt

Env: PORT=8789 (default), MODEL=qwen4-35b-a3b (scenarios default).
Each request prints one compact JSON line; --out gets the list of records.
"""

import argparse
import copy
import json
import os
import sys
import time
import urllib.error
import urllib.request

BASE = "http://127.0.0.1:%s" % os.environ.get("PORT", "8789")
MODEL = os.environ.get("MODEL", "qwen4-35b-a3b")
_REPO_PADS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "bench", "pads"))
DEFAULT_REQUEST = os.path.join(_REPO_PADS, "dummy_req.jsonl") if os.path.isfile(os.path.join(_REPO_PADS, "dummy_req.jsonl")) else "/tmp/opencode/dummy_req.jsonl"
DEFAULT_PAD = os.path.join(_REPO_PADS, "p32.txt") if os.path.isfile(os.path.join(_REPO_PADS, "p32.txt")) else "/tmp/opencode/p100k.txt"

# Scenarios copied verbatim from /tmp/opencode/prof_api.py (name, prompt, max_tokens).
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
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write text to a file",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
]
SCEN = [
    ("code", "Write a Python function that merges two sorted lists. Only code.", 250),
    (
        "explain",
        "Explain in detail, with examples, how a hash table works and why resizing matters.",
        350,
    ),
    (
        "agent",
        "You are working in /home/dev/project. The file src/parser.py has this function:\n\n```python\ndef parse_kv(line):\n    parts = line.split('=')\n    return {parts[0]: parts[1]}\n```\n\nThe user reports that lines with values containing '=' are truncated and lines without '=' crash. Rewrite the function so it handles both cases and explain the change.",
        400,
    ),
    (
        "copy",
        "Use write_file to save notes.txt with exactly this content:\n\nRemember to check the deployment checklist before every release. The staging server must be restarted after configuration changes. Always verify that the database migrations completed successfully and that the backup job finished before switching traffic. If latency spikes, inspect the queue depth and the worker pool before rolling back.",
        300,
    ),
    ("tool", "What is the weather in Paris right now? Use the tool.", 128),
]


def get_json(path, timeout):
    with urllib.request.urlopen(BASE + path, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def post_json(path, payload, timeout):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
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


def prepare(args):
    try:
        if args.load:
            with post_json("/v1/model/load", {}, 60) as r:
                err("load: %s" % r.read().decode("utf-8", "replace").strip())
        if args.wait_loaded and not wait_loaded():
            return False
    except Exception as e:
        err("prepare error: %s" % e)
        return False
    return True


def load_request(path, index):
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        lines = [l for l in f if l.strip()]
    if not lines:
        raise ValueError("empty request file: %s" % path)
    if index < 0 or index >= len(lines):
        raise ValueError("index %d out of range (0..%d)" % (index, len(lines) - 1))
    return json.loads(lines[index])


def build_real_body(args):
    req = copy.deepcopy(load_request(args.request_file, args.index))
    pad = ""
    if args.pad_file:
        with open(args.pad_file, "r", encoding="utf-8", errors="replace") as f:
            pad = f.read()
        if args.pad_repeat:
            pad = pad * args.pad_repeat

    msgs = req.get("messages") or []
    if pad:
        idx = next(
            (i for i in range(len(msgs) - 1, -1, -1) if msgs[i].get("role") == "user"),
            None,
        )
        if idx is None:
            msgs.append(
                {"role": "user", "content": "Here is the repository context:\n" + pad}
            )
        else:
            m = msgs[idx]
            orig = m.get("content")
            if not isinstance(orig, str):
                orig = json.dumps(orig, ensure_ascii=False)
            m["content"] = "Here is the repository context:\n" + pad + "\n\n" + orig
    req["messages"] = msgs
    req["temperature"] = 0.0
    req["stream"] = bool(args.stream)
    req["max_tokens"] = args.max_tokens
    req["max_completion_tokens"] = args.max_tokens
    if not req["stream"]:
        req.pop("stream_options", None)
    return req, pad


def parse_chunk(j, state):
    """Pull non-empty text deltas (content / reasoning_content) and usage out of one chunk."""
    if j.get("error"):
        raise RuntimeError(str(j["error"]))
    if j.get("usage"):
        state["usage"] = j["usage"]
    pieces = []
    choices = j.get("choices") or []
    if choices:
        ch = choices[0]
        delta = ch.get("delta") if state["stream"] else ch.get("message")
        delta = delta or {}
        for key in ("content", "reasoning_content", "reasoning"):
            v = delta.get(key)
            if isinstance(v, str) and v:
                pieces.append(v)
    return "".join(pieces)


def do_chat(body, timeout):
    t0 = time.monotonic()
    state = {"stream": bool(body.get("stream")), "usage": None}
    chunks = 0
    ttft = None
    text = ""

    with post_json("/v1/chat/completions", body, timeout) as resp:
        if not state["stream"]:
            j = json.loads(resp.read().decode("utf-8", "replace"))
            text = parse_chunk(j, state)
            chunks = len(text)
            secs = time.monotonic() - t0
            return {
                "secs": round(secs, 3),
                "ttft_ms": round(secs * 1000.0, 1),
                "chunks": chunks,
                "tokens": (state["usage"] or {}).get("completion_tokens") or chunks,
                "usage": state["usage"],
            }

        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                j = json.loads(data)
            except ValueError:
                continue
            piece = parse_chunk(j, state)
            if piece:
                chunks += 1
                if ttft is None:
                    ttft = time.monotonic() - t0
                text += piece

    secs = time.monotonic() - t0
    return {
        "secs": round(secs, 3),
        "ttft_ms": round(ttft * 1000.0, 1) if ttft is not None else None,
        "chunks": chunks,
        "tokens": (state["usage"] or {}).get("completion_tokens") or chunks,
        "usage": state["usage"],
    }


def collect_last():
    try:
        st = get_json("/stats", 5)
    except Exception as e:
        err("/stats error: %s" % e)
        return {}
    last = st.get("last")
    return last if isinstance(last, dict) else {}


def stats_fields(last):
    return {
        "prompt_tokens": last.get("prompt_tokens"),
        "reused_tokens": last.get("reused_tokens"),
        "hit_rate": last.get("hit_rate"),
        "slots_used": last.get("slots_used"),
    }


def make_record(body, rep, pad, timing, error=None):
    last = collect_last()
    timing = timing or {}
    secs = timing.get("secs")
    ttft_ms = timing.get("ttft_ms")
    chunks = timing.get("chunks")
    usage_tokens = (timing.get("usage") or {}).get("completion_tokens")

    if last:
        # Prefer /stats last when present.
        tokens = last.get("tokens", chunks)
        tok_s = last.get("tok_s")
        if ttft_ms is None:
            ttft_ms = last.get("ttft_ms")
        if secs is None:
            secs = last.get("secs")
    else:
        tokens = usage_tokens if usage_tokens is not None else chunks
        ttft = ttft_ms / 1000.0 if ttft_ms is not None else 0.0
        gen = max((secs or 0.0) - ttft, 1e-6)
        tok_s = round(tokens / gen, 2) if tokens and secs else None

    rec = {
        "mode": "real",
        "rep": rep,
        "ok": error is None,
        "model": body.get("model"),
        "effort": body.get("reasoning_effort"),
        "stream": body.get("stream"),
        "prompt_chars": sum(
            len(m.get("content") or "") for m in body.get("messages") or []
        ),
        "pad_chars": len(pad),
        "max_tokens": body.get("max_tokens"),
        "secs": secs,
        "ttft_ms": ttft_ms,
        "chunks": chunks,
        "tokens": tokens,
        "tok_s": tok_s,
    }
    rec.update(stats_fields(last))
    rec["error"] = error
    return rec


def cmd_real(args):
    try:
        body, pad = build_real_body(args)
    except Exception as e:
        err("request error: %s" % e)
        return 1
    if not prepare(args):
        return 1

    records = []
    failed = 0
    for i in range(1, args.count + 1):
        timing = None
        error = None
        try:
            timing = do_chat(body, args.timeout)
        except (
            urllib.error.URLError,
            urllib.error.HTTPError,
            OSError,
            ValueError,
            RuntimeError,
        ) as e:
            error = "%s: %s" % (type(e).__name__, e)
            err("rep %d failed: %s" % (i, error))
            failed += 1
        rec = make_record(body, i, pad, timing, error)
        records.append(rec)
        print(json.dumps(rec, ensure_ascii=False, separators=(",", ":")), flush=True)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, indent=2)
            f.write("\n")
    return 1 if failed else 0


def last_spec_stats(log_path):
    if not log_path:
        return None
    try:
        with open(log_path, "r", encoding="utf-8", errors="replace") as f:
            lines = [l.strip() for l in f if "spec stats:" in l]
        return lines[-1] if lines else None
    except OSError as e:
        err("log error: %s" % e)
        return None


def cmd_scenarios(args):
    if not prepare(args):
        return 1

    records = []
    failed = 0
    for name, prompt, base_mt in SCEN:
        mt = max(1, int(round(base_mt * args.max_tokens)))
        body = {
            "model": args.model or MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "stream": True,
            "max_tokens": mt,
            "max_completion_tokens": mt,
            "temperature": 0.0,
            "tools": TOOLS,
        }
        timing = None
        error = None
        try:
            timing = do_chat(body, args.timeout)
        except (
            urllib.error.URLError,
            urllib.error.HTTPError,
            OSError,
            ValueError,
            RuntimeError,
        ) as e:
            error = "%s: %s" % (type(e).__name__, e)
            err("scenario %s failed: %s" % (name, error))
            failed += 1

        last = collect_last()
        timing = timing or {}
        secs = timing.get("secs")
        chunks = timing.get("chunks")
        usage_tokens = (timing.get("usage") or {}).get("completion_tokens")
        if last:
            tokens = last.get("tokens", chunks)
            tok_s = last.get("tok_s")
            ttft_ms = timing.get("ttft_ms")
            if ttft_ms is None:
                ttft_ms = last.get("ttft_ms")
        else:
            tokens = usage_tokens if usage_tokens is not None else chunks
            ttft = (timing.get("ttft_ms") or 0.0) / 1000.0
            gen = max((secs or 0.0) - ttft, 1e-6)
            tok_s = round(tokens / gen, 2) if tokens and secs else None

        rec = {
            "mode": "scenarios",
            "scenario": name,
            "ok": error is None,
            "prompt_chars": len(prompt),
            "max_tokens": mt,
            "secs": secs,
            "ttft_ms": timing.get("ttft_ms"),
            "chunks": chunks,
            "tokens": tokens,
            "tok_s": tok_s,
        }
        rec.update(stats_fields(last))
        spec = last_spec_stats(args.log)
        if spec:
            rec["spec_stats"] = spec
        rec["error"] = error
        records.append(rec)
        print(json.dumps(rec, ensure_ascii=False, separators=(",", ":")), flush=True)
        time.sleep(0.15)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, indent=2)
            f.write("\n")
    return 1 if failed else 0


def cmd_tokens(args):
    with open(args.file, "rb") as f:
        data = f.read()
    text = data.decode("utf-8", "replace")
    print(
        json.dumps(
            {"path": args.file, "bytes": len(data), "words": len(text.split())},
            ensure_ascii=False,
            separators=(",", ":"),
        )
    )
    return 0


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser(
        "real", help="run the captured OpenCode request with padded context"
    )
    r.add_argument(
        "--request-file",
        default=DEFAULT_REQUEST,
        help="JSONL with real requests (default %s)" % DEFAULT_REQUEST,
    )
    r.add_argument(
        "--index", type=int, default=0, help="line index in --request-file (default 0)"
    )
    r.add_argument(
        "--pad-file",
        default=DEFAULT_PAD,
        help="context file to inject (default %s; empty to disable)" % DEFAULT_PAD,
    )
    r.add_argument("--pad-repeat", type=int, help="repeat the pad text N times")
    r.add_argument(
        "--max-tokens",
        type=int,
        default=128,
        help="max_tokens / max_completion_tokens (default 128)",
    )
    r.add_argument(
        "--stream", type=int, choices=[0, 1], default=1, help="stream SSE (default 1)"
    )
    r.add_argument(
        "--count", type=int, default=1, help="number of requests (default 1)"
    )
    r.add_argument(
        "--timeout",
        type=int,
        default=7200,
        help="chat urlopen timeout in seconds (default 7200)",
    )
    r.add_argument(
        "--load", action="store_true", help="POST /v1/model/load {} before the tests"
    )
    r.add_argument(
        "--wait-loaded", action="store_true", help="poll /stats until loaded=true"
    )
    r.add_argument("--out", help="write the list of records as JSON")
    r.set_defaults(func=cmd_real)

    s = sub.add_parser("scenarios", help="run the 5 prof_api scenarios sequentially")
    s.add_argument(
        "--max-tokens",
        type=float,
        default=1.0,
        help="scale factor for scenario max_tokens (default 1.0)",
    )
    s.add_argument("--model", help="override model name (default MODEL/env)")
    s.add_argument(
        "--timeout",
        type=int,
        default=7200,
        help="chat urlopen timeout in seconds (default 7200)",
    )
    s.add_argument(
        "--load", action="store_true", help="POST /v1/model/load {} before the tests"
    )
    s.add_argument(
        "--wait-loaded", action="store_true", help="poll /stats until loaded=true"
    )
    s.add_argument(
        "--log", help="optional engine log to grab the last 'spec stats:' line"
    )
    s.add_argument("--out", help="write the list of records as JSON")
    s.set_defaults(func=cmd_scenarios)

    t = sub.add_parser("tokens", help="print file size and word count (no tokenizer)")
    t.add_argument("--file", required=True, help="file to measure")
    t.set_defaults(func=cmd_tokens)

    args = p.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""API & parity smoke tests for nanbeige-vk OpenAI HTTP/SSE server."""

import argparse
import json
import urllib.request


def req_json(url: str, payload: dict | None = None) -> dict:
    data = None if payload is None else json.dumps(payload).encode()
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.loads(r.read())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8201")
    ap.add_argument("--model", default="nanbeige4.3-3b-arete-qad-q4")
    args = ap.parse_args()
    base = args.base_url.rstrip("/")

    # 1. /health and /v1/models
    h = req_json(f"{base}/health")
    assert h.get("status") == "ok", f"/health bad: {h}"
    m = req_json(f"{base}/v1/models")
    ids = [x["id"] for x in m.get("data", [])]
    assert args.model in ids, f"/v1/models missing {args.model}: {ids}"
    print("[OK] /health and /v1/models")

    # 2. Non-streaming chat + uncapped reasoning_content + answer parity
    r1 = req_json(
        f"{base}/v1/chat/completions",
        {
            "model": args.model,
            "messages": [
                {
                    "role": "user",
                    "content": "Compute Enterprise Value for a company with Market Cap 4.2 billion USD, "
                    "Total Debt 900 million USD, and Cash 350 million USD. Explain in 3 concise sentences.",
                }
            ],
            "temperature": 0.0,
            "stream": False,
        },
    )
    msg = r1["choices"][0]["message"]
    assert "4.75" in msg.get("content", ""), f"Expected 4.75 in content: {msg}"
    assert len(msg.get("reasoning_content", "")) > 20, f"Expected reasoning_content: {msg}"
    print(f"[OK] Non-streaming <think> -> reasoning_content ({len(msg['reasoning_content'])} chars), tokens={r1['usage']['completion_tokens']}")

    # 3. Streaming SSE
    req = urllib.request.Request(
        f"{base}/v1/chat/completions",
        data=json.dumps({
            "model": args.model,
            "messages": [{"role": "user", "content": "Reply with just the integer sum of 17 and 25."}],
            "temperature": 0.0,
            "stream": True,
        }).encode(),
        headers={"Content-Type": "application/json"},
    )
    rc, txt, saw_done = [], [], False
    with urllib.request.urlopen(req, timeout=180) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                saw_done = True
                break
            obj = json.loads(body)
            c = obj.get("choices") or []
            if c:
                d = c[0].get("delta") or {}
                if d.get("reasoning_content"):
                    rc.append(d["reasoning_content"])
                if d.get("content"):
                    txt.append(d["content"])
    full_c = "".join(txt)
    assert saw_done and "42" in full_c, f"SSE failed: done={saw_done}, content={full_c!r}"
    print(f"[OK] SSE streaming (reasoning={len(''.join(rc))} chars, content={full_c!r})")

    # 4. Nanbeige XML tool call -> tool_calls
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_stock_price",
                "description": "Fetch current stock price by ticker.",
                "parameters": {
                    "type": "object",
                    "properties": {"ticker": {"type": "string"}},
                    "required": ["ticker"],
                },
            },
        }
    ]
    r_tc = req_json(
        f"{base}/v1/chat/completions",
        {
            "model": args.model,
            "messages": [{"role": "user", "content": "What is the current stock price of NVDA? Call get_stock_price."}],
            "tools": tools,
            "temperature": 0.0,
            "stream": False,
        },
    )
    c0 = r_tc["choices"][0]
    tcs = c0["message"].get("tool_calls") or []
    assert tcs and tcs[0]["function"]["name"] == "get_stock_price", f"Expected tool_call, got: {c0}"
    print(f"[OK] XML <tool_call> -> tool_calls ({tcs[0]['function']})")


if __name__ == "__main__":
    main()

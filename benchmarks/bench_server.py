#!/usr/bin/env python3
"""Reproducible throughput, TTFT, concurrency, and greedy coherence benchmark for OpenAI-compatible Nanbeige4.3-3B servers."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import statistics
import time
import urllib.request


PROMPT_SHORT = (
    "Compute Enterprise Value for a company with Market Cap 4.2 billion USD, "
    "Total Debt 900 million USD, and Cash 350 million USD. Explain in 3 concise sentences."
)


def run_one(base_url: str, model: str, prompt: str, max_tokens: int, stream: bool = True) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": stream,
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ttft = None
    chunks = 0
    text_parts = []
    usage = {}
    with urllib.request.urlopen(req, timeout=300) as resp:
        if not stream:
            data = json.loads(resp.read())
            dt = time.perf_counter() - t0
            msg = data["choices"][0]["message"]
            usage = data.get("usage", {})
            n_tok = int(usage.get("completion_tokens") or 0)
            return {"elapsed_s": dt, "ttft_s": dt, "tokens": n_tok, "tok_s": n_tok / max(dt, 1e-6), "text": msg.get("content", "")}
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            obj = json.loads(body)
            if "usage" in obj and obj["usage"]:
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                piece = delta.get("content") or delta.get("reasoning_content") or ""
                if piece:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    chunks += 1
                    if delta.get("content"):
                        text_parts.append(delta["content"])
    dt = time.perf_counter() - t0
    n_tok = int(usage.get("completion_tokens") or chunks)
    decode_s = max(dt - (ttft or 0.0), 1e-6)
    return {
        "elapsed_s": dt,
        "ttft_s": ttft if ttft is not None else dt,
        "tokens": n_tok,
        "tok_s": n_tok / decode_s,
        "wall_tok_s": n_tok / max(dt, 1e-6),
        "text": "".join(text_parts),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", default="nanbeige4.3-3b-arete-qad-q4")
    ap.add_argument("--concurrencies", default="1,2,4,8")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--prompt-repeat", type=int, default=1, help="Repeat context block to test longer prefills")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    pad = ("Financial statement analysis checks cash conversion, leverage, and ROIC. " * 20 + "\n") * max(0, args.prompt_repeat - 1)
    prompt = pad + PROMPT_SHORT

    # Warmup
    _ = run_one(args.base_url, args.model, PROMPT_SHORT, max_tokens=32, stream=True)

    summary = {"base_url": args.base_url, "model": args.model, "max_tokens": args.max_tokens, "runs": []}
    for c in [int(x) for x in args.concurrencies.split(",") if x.strip()]:
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
            futs = [ex.submit(run_one, args.base_url, args.model, prompt, args.max_tokens, True) for _ in range(c)]
            res = [f.result() for f in futs]
        wall = time.perf_counter() - t0
        tot_tok = sum(r["tokens"] for r in res)
        rec = {
            "concurrency": c,
            "wall_s": round(wall, 3),
            "total_tokens": tot_tok,
            "agg_wall_tok_s": round(tot_tok / max(wall, 1e-6), 2),
            "mean_stream_tok_s": round(statistics.mean(r["tok_s"] for r in res), 2),
            "mean_ttft_ms": round(1000.0 * statistics.mean(r["ttft_s"] for r in res), 1),
            "sample_ok": "4.75" in (res[0]["text"] or ""),
        }
        summary["runs"].append(rec)
        print(
            f"[C={c:2d}] agg_wall={rec['agg_wall_tok_s']:7.2f} tok/s | "
            f"per_stream={rec['mean_stream_tok_s']:6.2f} tok/s | "
            f"ttft={rec['mean_ttft_ms']:7.1f} ms | tokens={tot_tok} | ok={rec['sample_ok']}",
            flush=True,
        )

    if args.out:
        with open(args.out, "w") as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()

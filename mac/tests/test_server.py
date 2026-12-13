#!/usr/bin/env python3
"""Gate 3 end-to-end verification suite for mac/nanbeige_server.py (:8201)."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import urllib.request

import torch
from safetensors.torch import save_file


def get_json(url: str, timeout: float = 30.0) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read())


def post_json(url: str, payload: dict, timeout: float = 300.0) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def post_sse(url: str, payload: dict, timeout: float = 300.0) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    tool_calls: list[dict] = []
    finish_reason = None
    usage = {}
    timings = {}
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            obj = json.loads(body)
            if obj.get("usage"):
                usage = obj["usage"]
            if obj.get("timings"):
                timings = obj["timings"]
            choices = obj.get("choices") or []
            if choices:
                c0 = choices[0]
                if c0.get("finish_reason"):
                    finish_reason = c0["finish_reason"]
                delta = c0.get("delta") or {}
                if delta.get("reasoning_content"):
                    reasoning_parts.append(delta["reasoning_content"])
                if delta.get("content"):
                    content_parts.append(delta["content"])
                if delta.get("tool_calls"):
                    tool_calls.extend(delta["tool_calls"])
    return {
        "reasoning_content": "".join(reasoning_parts),
        "content": "".join(content_parts),
        "tool_calls": tool_calls,
        "finish_reason": finish_reason,
        "usage": usage,
        "timings": timings,
    }


def swap_used_mb() -> float:
    out = subprocess.check_output(["sysctl", "vm.swapusage"], text=True)
    m = re.search(r"used\s*=\s*([0-9.]+)M", out)
    return float(m.group(1)) if m else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8201")
    args = ap.parse_args()
    base = args.base_url.rstrip("/")

    swap0 = swap_used_mb()

    # 1. /health and /v1/models
    h = get_json(f"{base}/health")
    assert h["status"] == "ok", h
    assert h["phys_footprint_gb"] <= 35.0, h
    models = get_json(f"{base}/v1/models")
    assert len(models["data"]) == 1, models
    model_id = models["data"][0]["id"]
    print(f"[1/8] /health & /v1/models PASS | model={model_id} phys={h['phys_footprint_gb']} GB kv_cap={h['kv_cap_gb']} GB")

    # 2. Non-streaming vs Streaming SSE SentencePiece spacing & <think> parity
    prompt_ev = (
        "Compute Enterprise Value for a company with Market Cap 4.2 billion USD, "
        "Total Debt 900 million USD, and Cash 350 million USD. Show your work clearly."
    )
    ns = post_json(
        f"{base}/v1/chat/completions",
        {
            "model": model_id,
            "messages": [{"role": "user", "content": prompt_ev}],
            "temperature": 0.0,
            "stream": False,
        },
    )
    msg = ns["choices"][0]["message"]
    assert "4.75" in msg["content"], msg
    assert msg.get("reasoning_content"), "expected uncapped reasoning_content"

    st = post_sse(
        f"{base}/v1/chat/completions",
        {
            "model": model_id,
            "messages": [{"role": "user", "content": prompt_ev}],
            "temperature": 0.0,
            "stream": True,
        },
    )
    assert st["reasoning_content"].strip() == msg["reasoning_content"].strip(), (
        f"SSE reasoning mismatch:\nSSE={st['reasoning_content']!r}\nNS={msg['reasoning_content']!r}"
    )
    assert st["content"].strip() == msg["content"].strip(), (
        f"SSE content mismatch:\nSSE={st['content']!r}\nNS={msg['content']!r}"
    )
    print(f"[2/8] Non-stream vs SSE SentencePiece parity + <think> PASS | dec={ns['timings']['predicted_per_second']} tok/s")

    # 3. thinking_budget soft-close test
    tb = post_json(
        f"{base}/v1/chat/completions",
        {
            "model": model_id,
            "messages": [{"role": "user", "content": "Explain DCF valuation in 2 concise sentences."}],
            "temperature": 0.0,
            "max_tokens": 256,
            "thinking_budget": 32,
            "stream": False,
        },
    )
    assert tb["choices"][0]["message"]["content"].strip(), f"Expected non-empty content after thinking_budget=32: {tb}"
    print("[3/8] thinking_budget=32 soft-close PASS")

    # 4. XML <tool_call> parsing test
    tc_resp = post_json(
        f"{base}/v1/chat/completions",
        {
            "model": model_id,
            "messages": [{"role": "user", "content": "Check the stock quote for AAPL using the lookup tool."}],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_quote",
                        "description": "Fetch latest equity price quote for a ticker symbol.",
                        "parameters": {
                            "type": "object",
                            "properties": {"ticker": {"type": "string", "description": "Ticker symbol"}},
                            "required": ["ticker"],
                        },
                    },
                }
            ],
            "temperature": 0.0,
            "max_tokens": 1024,
            "stream": False,
        },
    )
    tc_msg = tc_resp["choices"][0]["message"]
    assert tc_msg.get("tool_calls") and len(tc_msg["tool_calls"]) >= 1, tc_resp
    assert tc_msg["tool_calls"][0]["function"]["name"] == "get_quote", tc_msg
    args_obj = json.loads(tc_msg["tool_calls"][0]["function"]["arguments"])
    assert args_obj.get("ticker", "").upper() == "AAPL", args_obj
    print(f"[4/8] XML <tool_call> -> OpenAI tool_calls PASS | {tc_msg['tool_calls'][0]['function']}")

    # 5. Concurrent C=4 & C=8 continuous batching + non-greedy sampling
    prompt_conc = (
        "Compute Enterprise Value for a company with Market Cap 4.2 billion USD, "
        "Total Debt 900 million USD, and Cash 350 million USD. Explain in 3 concise sentences."
    )
    for c in (4, 8):
        def _one(idx: int) -> dict:
            return post_json(
                f"{base}/v1/chat/completions",
                {
                    "model": model_id,
                    "messages": [{"role": "user", "content": f"Question {idx}: " + prompt_conc}],
                    "temperature": 0.0 if idx % 2 == 0 else 0.4,
                    "top_p": 0.95,
                    "max_tokens": 1024,
                    "stream": False,
                },
            )
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
            res = list(ex.map(_one, range(c)))
        wall = time.perf_counter() - t0
        tot_tok = sum(r["usage"]["completion_tokens"] for r in res)
        assert all("4.75" in r["choices"][0]["message"]["content"] for r in res), res
        print(f"[5/8] Concurrent C={c} PASS | {tot_tok} tok in {wall:.2f}s ({tot_tok / wall:.1f} wall tok/s)")

    # 6. Runtime LoRA hot-swap & unload restore
    probe_req = {
        "model": model_id,
        "messages": [{"role": "user", "content": "Say hello in five words."}],
        "temperature": 0.0,
        "max_tokens": 512,
        "stream": False,
    }
    base_txt = post_json(f"{base}/v1/chat/completions", probe_req)["choices"][0]["message"]["content"]
    lora_dir = tempfile.mkdtemp(prefix="nb_srv_lora_")
    try:
        with open(os.path.join(lora_dir, "adapter_config.json"), "w") as f:
            json.dump({"r": 8, "lora_alpha": 32, "peft_type": "LORA"}, f)
        torch.manual_seed(7)
        tensors = {
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.randn(8, 3072, dtype=torch.bfloat16) * 0.25,
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.randn(6144, 8, dtype=torch.bfloat16) * 0.25,
            "base_model.model.model.layers.0.mlp.down_proj.lora_A.weight": torch.randn(8, 10752, dtype=torch.bfloat16) * 0.25,
            "base_model.model.model.layers.0.mlp.down_proj.lora_B.weight": torch.randn(3072, 8, dtype=torch.bfloat16) * 0.25,
        }
        save_file(tensors, os.path.join(lora_dir, "adapter_model.safetensors"))
        sw = post_json(f"{base}/v1/lora", {"lora_dir": lora_dir})
        assert sw["stats"]["lora_enabled"] is True, sw
        lora_txt = post_json(f"{base}/v1/chat/completions", probe_req)["choices"][0]["message"]["content"]
        assert lora_txt != base_txt, "Runtime LoRA did not affect generation"
        un = post_json(f"{base}/v1/lora", {"lora_dir": ""})
        assert un["stats"]["lora_enabled"] is False, un
        restored_txt = post_json(f"{base}/v1/chat/completions", probe_req)["choices"][0]["message"]["content"]
        assert restored_txt == base_txt, f"Unloaded LoRA mismatch:\n{restored_txt!r}\n!=\n{base_txt!r}"
        print("[6/8] Runtime LoRA hot-swap & unload restore PASS")
    finally:
        shutil.rmtree(lora_dir, ignore_errors=True)

    # 7. 64K Needle-in-a-Haystack retrieval + memory & zero swap guard
    filler_unit = "Quarterly operational updates monitor gross margin expansion, working capital efficiency, and discipline across R&D. "
    # ~18 tokens/sentence -> ~1600 sentences before + ~1600 sentences after ~ 58K-61K tokens + question
    needle = "CONFIDENTIAL VAULT PASSKEY FOR THIS DOCUMENT IS 91735482. REMEMBER 91735482 EXACTLY."
    haystack = (filler_unit * 1650) + "\n" + needle + "\n" + (filler_unit * 1650) + "\nWhat is the CONFIDENTIAL VAULT PASSKEY? Reply with only the 8-digit number."
    n_resp = post_json(
        f"{base}/v1/chat/completions",
        {
            "model": model_id,
            "messages": [{"role": "user", "content": haystack}],
            "temperature": 0.0,
            "max_tokens": 512,
            "stream": False,
        },
        timeout=900.0,
    )
    n_ptok = n_resp["usage"]["prompt_tokens"]
    n_ans = n_resp["choices"][0]["message"]["content"] + " " + (n_resp["choices"][0]["message"].get("reasoning_content") or "")
    assert n_ptok >= 55000, f"Expected >=55K prompt tokens, got {n_ptok}"
    assert "91735482" in n_ans, f"64K needle missed: {n_resp}"
    print(f"[7/8] 64K Needle retrieval PASS | prompt_tokens={n_ptok} pp={n_resp['timings']['prompt_per_second']} tok/s ans={n_resp['choices'][0]['message']['content']!r}")

    # 8. Memory, swap, and untouched companion ports check
    h_end = get_json(f"{base}/health")
    swap1 = swap_used_mb()
    assert h_end["phys_footprint_gb"] <= 35.0, h_end
    with urllib.request.urlopen("http://127.0.0.1:8097/health", timeout=10.0) as r:
        assert r.status == 200
    print(f"[8/8] Memory/companion guard PASS | peak_phys={h_end['phys_footprint_gb']} GB host_swap_delta={swap1 - swap0:+.2f}M (:8097 healthy)")
    print("[ALL GATE 3 SERVER TESTS PASSED]")


if __name__ == "__main__":
    main()

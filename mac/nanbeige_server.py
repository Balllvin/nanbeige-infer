#!/usr/bin/env python3
"""OpenAI-compatible HTTP/SSE server backed by native libnanbeige_metal.dylib (Metal 4 NAX + DFlash2 + continuous batching + runtime LoRA)."""

from __future__ import annotations

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
import ctypes
from ctypes import (
    CFUNCTYPE,
    POINTER,
    Structure,
    c_char,
    c_char_p,
    c_double,
    c_int,
    c_int32,
    c_size_t,
    c_uint32,
    c_void_p,
    create_string_buffer,
)
import json
import os
from pathlib import Path
import re
import time
from typing import Any
import uuid

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from transformers import AutoTokenizer
import uvicorn


TOOL_CALL_JSON_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
TOOL_CALL_XML_RE = re.compile(r"<tool_call>\s*<function=([^>\s]+)>\s*(.*?)\s*</function>\s*</tool_call>", re.DOTALL)
PARAM_XML_RE = re.compile(r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>", re.DOTALL)


class NbEngineConfig(Structure):
    _fields_ = [
        ("model_gguf", c_char_p),
        ("draft_gguf", c_char_p),
        ("lora_dir", c_char_p),
        ("kernels_dir", c_char_p),
        ("cache_dir", c_char_p),
        ("kv_format", c_char_p),
        ("kv_budget_gb", c_double),
        ("max_slots", c_int32),
        ("enable_dflash2", c_int32),
        ("dflash2_max_batch", c_int32),
    ]


class NbEngineStats(Structure):
    _fields_ = [
        ("phys_footprint_gb", c_double),
        ("resident_gb", c_double),
        ("weights_gb", c_double),
        ("kv_cap_gb", c_double),
        ("kv_used_gb", c_double),
        ("kv_pages_total", c_uint32),
        ("kv_pages_used", c_uint32),
        ("kv_pages_cached", c_uint32),
        ("max_tokens_capacity", c_uint32),
        ("dflash2_enabled", c_int32),
        ("lora_enabled", c_int32),
        ("device_name", c_char * 128),
    ]


NB_TOKEN_CALLBACK = CFUNCTYPE(None, c_int32, c_int32, c_double, c_double, c_int32, c_int32, c_void_p)


def _parse_xml_param_value(raw: str) -> Any:
    s = raw.strip()
    if not s:
        return ""
    if s[0] in "[{\"" or s in ("true", "false", "null"):
        try:
            return json.loads(s)
        except Exception:
            pass
    try:
        return int(s)
    except Exception:
        pass
    try:
        return float(s)
    except Exception:
        pass
    return s


def parse_reasoning_and_tools(raw_text: str) -> tuple[str | None, str, list[dict[str, Any]] | None]:
    reasoning = None
    content = raw_text
    if "</think>" in raw_text:
        pre, post = raw_text.split("</think>", 1)
        pre = pre.replace("<think>", "").strip()
        if pre:
            reasoning = pre
        content = post.strip()
    elif raw_text.startswith("<think>"):
        reasoning = raw_text[len("<think>") :].strip()
        content = ""

    tool_calls: list[dict[str, Any]] = []
    for m in TOOL_CALL_XML_RE.finditer(content):
        fn_name = m.group(1).strip()
        body = m.group(2)
        args_dict = {}
        for pm in PARAM_XML_RE.finditer(body):
            args_dict[pm.group(1).strip()] = _parse_xml_param_value(pm.group(2))
        tool_calls.append(
            {
                "id": f"call_{uuid.uuid4().hex[:12]}",
                "type": "function",
                "function": {"name": fn_name, "arguments": json.dumps(args_dict, ensure_ascii=False)},
            }
        )
    if tool_calls:
        content = TOOL_CALL_XML_RE.sub("", content).strip()

    for m in TOOL_CALL_JSON_RE.finditer(content):
        try:
            obj = json.loads(m.group(1))
            name = obj.get("name", "")
            args = obj.get("arguments", {})
            if not isinstance(args, str):
                args = json.dumps(args, ensure_ascii=False)
            tool_calls.append(
                {
                    "id": f"call_{uuid.uuid4().hex[:12]}",
                    "type": "function",
                    "function": {"name": name, "arguments": args},
                }
            )
        except Exception:
            continue
    if TOOL_CALL_JSON_RE.search(content):
        content = TOOL_CALL_JSON_RE.sub("", content).strip()
    return reasoning, content, (tool_calls or None)


class IncrementalSPDecoder:
    """O(1)-per-token bounded-window SentencePiece / BPE streaming decoder.

    Matches full-sequence ``tok.decode(all_ids, skip_special_tokens=False)`` exactly
    by keeping at most ``anchor_len`` prior tokens plus a safe dummy ASCII word
    token whenever trimmed past the start, avoiding O(N^2) re-decoding at 64K+.
    """

    def __init__(self, tok: Any, anchor_len: int = 8):
        self.tok = tok
        self.anchor_len = anchor_len
        dummy = tok.encode("x", add_special_tokens=False)
        self.dummy_id = dummy[0] if dummy else None
        self.trimmed = False
        self.anchor: list[int] = []
        self.pending: list[int] = []

    def push(self, tid: int) -> str:
        self.pending.append(tid)
        prefix = [self.dummy_id] if (self.trimmed and self.dummy_id is not None) else []
        prev_str = self.tok.decode(prefix + self.anchor, skip_special_tokens=False) if (prefix or self.anchor) else ""
        new_str = self.tok.decode(prefix + self.anchor + self.pending, skip_special_tokens=False)
        if new_str.endswith("\ufffd"):
            return ""
        piece = new_str[len(prev_str) :] if new_str.startswith(prev_str) else new_str
        self.anchor.extend(self.pending)
        self.pending.clear()
        if len(self.anchor) > self.anchor_len:
            self.anchor = self.anchor[-self.anchor_len :]
            self.trimmed = True
        return piece.replace("<|im_end|>", "").replace("<|endoftext|>", "")


class NativeEngineWrapper:
    def __init__(
        self,
        dylib_path: Path,
        model_gguf: Path,
        draft_gguf: Path | None,
        kernels_dir: Path,
        kv_format: str,
        kv_budget_gb: float,
        max_slots: int,
        enable_dflash2: bool,
        dflash2_max_batch: int,
        lora_dir: str,
    ):
        self.lib = ctypes.CDLL(str(dylib_path))
        self.lib.nb_engine_create.argtypes = [POINTER(NbEngineConfig), c_char_p, c_size_t]
        self.lib.nb_engine_create.restype = c_void_p
        self.lib.nb_engine_destroy.argtypes = [c_void_p]
        self.lib.nb_engine_destroy.restype = None
        self.lib.nb_engine_get_stats.argtypes = [c_void_p, POINTER(NbEngineStats)]
        self.lib.nb_engine_get_stats.restype = None
        self.lib.nb_engine_generate.argtypes = [
            c_void_p,
            POINTER(c_int32),
            c_int32,
            c_int32,
            ctypes.c_float,
            ctypes.c_float,
            c_int32,
            POINTER(c_int32),
            c_int32,
            NB_TOKEN_CALLBACK,
            c_void_p,
        ]
        self.lib.nb_engine_generate.restype = c_int
        self.lib.nb_engine_set_lora.argtypes = [c_void_p, c_char_p, c_char_p, c_size_t]
        self.lib.nb_engine_set_lora.restype = c_int

        cfg = NbEngineConfig()
        cfg.model_gguf = str(model_gguf).encode()
        cfg.draft_gguf = str(draft_gguf).encode() if (enable_dflash2 and draft_gguf) else None
        cfg.lora_dir = lora_dir.encode() if lora_dir else None
        cfg.kernels_dir = str(kernels_dir).encode()
        cfg.cache_dir = None
        cfg.kv_format = kv_format.encode()
        cfg.kv_budget_gb = float(kv_budget_gb)
        cfg.max_slots = int(max_slots)
        cfg.enable_dflash2 = 1 if enable_dflash2 else 0
        cfg.dflash2_max_batch = int(dflash2_max_batch)

        err_buf = create_string_buffer(1024)
        self.handle = self.lib.nb_engine_create(ctypes.byref(cfg), err_buf, len(err_buf))
        if not self.handle:
            raise RuntimeError(f"nb_engine_create failed: {err_buf.value.decode(errors='replace')}")
        self.lora_dir = lora_dir
        self.executor = ThreadPoolExecutor(max_workers=max(4, max_slots))

    def get_stats(self) -> dict[str, Any]:
        st = NbEngineStats()
        self.lib.nb_engine_get_stats(self.handle, ctypes.byref(st))
        return {
            "phys_footprint_gb": round(st.phys_footprint_gb, 3),
            "resident_gb": round(st.resident_gb, 3),
            "weights_gb": round(st.weights_gb, 3),
            "kv_cap_gb": round(st.kv_cap_gb, 3),
            "kv_used_gb": round(st.kv_used_gb, 3),
            "kv_pages_total": int(st.kv_pages_total),
            "kv_pages_used": int(st.kv_pages_used),
            "kv_pages_cached": int(st.kv_pages_cached),
            "max_tokens_capacity": int(st.max_tokens_capacity),
            "dflash2_enabled": bool(st.dflash2_enabled),
            "lora_enabled": bool(st.lora_enabled),
            "lora_dir": self.lora_dir,
            "device": st.device_name.decode(errors="replace"),
        }

    def set_lora(self, lora_dir: str) -> None:
        err_buf = create_string_buffer(1024)
        rc = self.lib.nb_engine_set_lora(self.handle, lora_dir.encode(), err_buf, len(err_buf))
        if rc != 0:
            raise RuntimeError(err_buf.value.decode(errors="replace"))
        self.lora_dir = lora_dir

    def generate_into_queue(
        self,
        prompt_ids: list[int],
        max_tokens: int,
        temperature: float,
        top_p: float,
        thinking_budget: int,
        stop_token_ids: list[int],
        loop: asyncio.AbstractEventLoop,
        out_q: asyncio.Queue,
    ) -> None:
        arr_p = (c_int32 * len(prompt_ids))(*prompt_ids)
        arr_s = (c_int32 * len(stop_token_ids))(*stop_token_ids) if stop_token_ids else None

        @NB_TOKEN_CALLBACK
        def _cb(tid, is_fin, pp_s, dec_s, n_p, n_g, _ud):
            loop.call_soon_threadsafe(out_q.put_nowait, (int(tid), int(is_fin), float(pp_s), float(dec_s), int(n_p), int(n_g)))

        rc = self.lib.nb_engine_generate(
            self.handle,
            arr_p,
            len(prompt_ids),
            int(max_tokens),
            ctypes.c_float(temperature),
            ctypes.c_float(top_p),
            int(thinking_budget),
            arr_s,
            len(stop_token_ids),
            _cb,
            None,
        )
        if rc != 0:
            loop.call_soon_threadsafe(out_q.put_nowait, ("__error__", f"nb_engine_generate failed rc={rc}"))


def _trailing_tag_hold(buf: str, tag: str) -> int:
    """Return index where partial match of ``tag`` begins at the end of ``buf``, or len(buf)."""
    max_k = min(len(buf), len(tag) - 1)
    for k in range(max_k, 0, -1):
        if buf.endswith(tag[:k]):
            return len(buf) - k
    return len(buf)


def build_app(eng: NativeEngineWrapper, tok: Any, alias: str, max_slots: int) -> FastAPI:
    app = FastAPI()
    stop_tok_ids = [tok.eos_token_id] if tok.eos_token_id is not None else []
    for special in ("<|im_end|>", "<|endoftext|>"):
        tid = tok.convert_tokens_to_ids(special)
        if isinstance(tid, int) and tid >= 0 and tid not in stop_tok_ids:
            stop_tok_ids.append(tid)

    @app.get("/health")
    def health():
        st = eng.get_stats()
        st["status"] = "ok"
        st["model"] = alias
        st["active_gb"] = st["phys_footprint_gb"]
        return st

    @app.get("/v1/models")
    def list_models():
        return {
            "object": "list",
            "data": [{"id": alias, "object": "model", "created": int(time.time()), "owned_by": "balllvin"}],
        }

    @app.post("/v1/lora")
    async def set_lora(req: Request):
        body = await req.json()
        lora_dir = str(body.get("lora_dir") or "")
        loop = asyncio.get_running_loop()
        try:
            await loop.run_in_executor(eng.executor, eng.set_lora, lora_dir)
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=400)
        return {"status": "ok", "lora_dir": eng.lora_dir, "stats": eng.get_stats()}

    @app.post("/v1/chat/completions")
    async def chat_completions(req: Request):
        body = await req.json()
        messages = body.get("messages", [])
        tools = body.get("tools")
        max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 8192)
        temperature = float(body.get("temperature", 0.0))
        top_p = float(body.get("top_p", 0.95))
        stream = bool(body.get("stream", False))
        ct_kwargs = body.get("chat_template_kwargs") or {}
        enable_thinking = bool(ct_kwargs.get("enable_thinking", True))
        tb_raw = body.get("thinking_budget", ct_kwargs.get("thinking_budget"))
        thinking_budget = int(tb_raw) if (enable_thinking and tb_raw is not None) else 0

        kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True, "enable_thinking": enable_thinking}
        if tools:
            kwargs["tools"] = tools
        prompt_str = tok.apply_chat_template(messages, **kwargs)
        prompt_ids = tok.encode(prompt_str, add_special_tokens=False)

        req_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()

        fut = loop.run_in_executor(
            eng.executor,
            eng.generate_into_queue,
            prompt_ids,
            max_tokens,
            temperature,
            top_p,
            thinking_budget,
            stop_tok_ids,
            loop,
            q,
        )

        if not stream:
            gen_ids: list[int] = []
            pp_s = dec_s = 0.0
            n_p = len(prompt_ids)
            n_g = 0
            while True:
                item = await q.get()
                if item[0] == "__error__":
                    await fut
                    return JSONResponse({"error": item[1]}, status_code=500)
                tid, is_fin, pp_s, dec_s, n_p, n_g = item
                if is_fin:
                    break
                gen_ids.append(tid)
            await fut

            raw_text = tok.decode(gen_ids, skip_special_tokens=False)
            raw_text = raw_text.replace("<|im_end|>", "").replace("<|endoftext|>", "")
            if enable_thinking and not raw_text.startswith("<think>"):
                raw_text = "<think>\n" + raw_text
            reasoning, content, tool_calls = parse_reasoning_and_tools(raw_text)
            finish = "tool_calls" if tool_calls else ("length" if len(gen_ids) >= max_tokens else "stop")
            msg: dict[str, Any] = {"role": "assistant", "content": content}
            if reasoning:
                msg["reasoning_content"] = reasoning
            if tool_calls:
                msg["tool_calls"] = tool_calls
            return JSONResponse(
                {
                    "id": req_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": alias,
                    "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                    "usage": {
                        "prompt_tokens": n_p,
                        "completion_tokens": n_g,
                        "total_tokens": n_p + n_g,
                    },
                    "timings": {
                        "prompt_per_second": round(n_p / max(1e-6, pp_s), 2),
                        "predicted_per_second": round(n_g / max(1e-6, dec_s), 2),
                        "prefill_ms": round(pp_s * 1000.0, 1),
                        "decode_ms": round(dec_s * 1000.0, 1),
                    },
                }
            )

        async def sse():
            dec = IncrementalSPDecoder(tok)
            in_think = enable_thinking
            in_tool = False
            buf = ""
            pp_s = dec_s = 0.0
            n_p = len(prompt_ids)
            n_g = 0
            emitted_tool_calls = False

            def make_chunk(delta: dict[str, Any], finish_reason: str | None = None) -> str:
                obj = {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": alias,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
                }
                return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"

            while True:
                item = await q.get()
                if item[0] == "__error__":
                    break
                tid, is_fin, pp_s, dec_s, n_p, n_g = item
                if is_fin:
                    break
                piece = dec.push(tid)
                if not piece:
                    continue
                buf += piece

                if in_think:
                    if "</think>" in buf:
                        pre, post = buf.split("</think>", 1)
                        pre = pre.replace("<think>", "")
                        if pre:
                            yield make_chunk({"reasoning_content": pre})
                        in_think = False
                        buf = post.lstrip("\n")
                    else:
                        clean = buf.replace("<think>", "")
                        cut = _trailing_tag_hold(clean, "</think>")
                        if cut > 0:
                            yield make_chunk({"reasoning_content": clean[:cut]})
                        buf = clean[cut:]
                        continue

                if not in_think:
                    if in_tool:
                        if "</tool_call>" in buf:
                            _, _, tc_list = parse_reasoning_and_tools(buf)
                            if tc_list:
                                emitted_tool_calls = True
                                for idx_tc, tc in enumerate(tc_list):
                                    tc_delta = dict(tc)
                                    tc_delta["index"] = idx_tc
                                    yield make_chunk({"tool_calls": [tc_delta]})
                            buf = TOOL_CALL_JSON_RE.sub("", TOOL_CALL_XML_RE.sub("", buf)).strip()
                            in_tool = False
                    if not in_tool:
                        if "<tool_call>" in buf:
                            before, rest = buf.split("<tool_call>", 1)
                            if before:
                                yield make_chunk({"content": before})
                            buf = "<tool_call>" + rest
                            in_tool = True
                            if "</tool_call>" in buf:
                                _, rem_c, tc_list = parse_reasoning_and_tools(buf)
                                if tc_list:
                                    emitted_tool_calls = True
                                    for idx_tc, tc in enumerate(tc_list):
                                        tc_delta = dict(tc)
                                        tc_delta["index"] = idx_tc
                                        yield make_chunk({"tool_calls": [tc_delta]})
                                buf = rem_c
                                in_tool = False
                        else:
                            cut = _trailing_tag_hold(buf, "<tool_call>")
                            if cut > 0:
                                yield make_chunk({"content": buf[:cut]})
                            buf = buf[cut:]

            await fut
            if buf:
                if in_tool or "<tool_call>" in buf:
                    _, rem_c, tc_list = parse_reasoning_and_tools(buf)
                    if tc_list:
                        emitted_tool_calls = True
                        for idx_tc, tc in enumerate(tc_list):
                            tc_delta = dict(tc)
                            tc_delta["index"] = idx_tc
                            yield make_chunk({"tool_calls": [tc_delta]})
                    if rem_c:
                        yield make_chunk({"content": rem_c})
                else:
                    key = "reasoning_content" if in_think else "content"
                    clean = buf.replace("<think>", "") if in_think else buf
                    if clean:
                        yield make_chunk({key: clean})

            fin_reason = "tool_calls" if emitted_tool_calls else ("length" if n_g >= max_tokens else "stop")
            done = {
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": alias,
                "choices": [{"index": 0, "delta": {}, "finish_reason": fin_reason}],
                "usage": {"prompt_tokens": n_p, "completion_tokens": n_g, "total_tokens": n_p + n_g},
                "timings": {
                    "prompt_per_second": round(n_p / max(1e-6, pp_s), 2),
                    "predicted_per_second": round(n_g / max(1e-6, dec_s), 2),
                    "prefill_ms": round(pp_s * 1000.0, 1),
                    "decode_ms": round(dec_s * 1000.0, 1),
                },
            }
            yield f"data: {json.dumps(done, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(sse(), media_type="text/event-stream")

    return app


def main() -> None:
    mac_dir = Path(__file__).resolve().parent
    default_model = Path.home() / "models/nanbeige4.3-3b/Nanbeige4.3-3B-Abliterated-Arete-Q4_K_M.gguf"
    default_draft = Path.home() / "models/nanbeige4.3-3b/Nanbeige4.3-3B-Dflash2-Q8_0.gguf"

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(default_model))
    ap.add_argument("--draft", default=str(default_draft))
    ap.add_argument("--tokenizer", default="balllvin/Nanbeige4.3-3B-Abliterated-Arete-QAD")
    ap.add_argument("--alias", default="nanbeige4.3-3b-arete-qad-q4")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8201)
    ap.add_argument("--kv-format", default="nvfp4", choices=["nvfp4", "q4_0"])
    ap.add_argument("--kv-budget-gb", type=float, default=14.5)
    ap.add_argument("--max-slots", type=int, default=32)
    ap.add_argument("--dflash2", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--dflash2-max-batch", type=int, default=4)
    ap.add_argument("--lora-adapter", default="")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True, trust_remote_code=True)
    eng = NativeEngineWrapper(
        dylib_path=mac_dir / "build/libnanbeige_metal.dylib",
        model_gguf=Path(args.model),
        draft_gguf=Path(args.draft) if args.dflash2 else None,
        kernels_dir=mac_dir / "engine/kernels",
        kv_format=args.kv_format,
        kv_budget_gb=args.kv_budget_gb,
        max_slots=args.max_slots,
        enable_dflash2=args.dflash2,
        dflash2_max_batch=args.dflash2_max_batch,
        lora_dir=args.lora_adapter,
    )
    print(f"[nanbeige-server] Ready on :{args.port} | stats={eng.get_stats()}", flush=True)
    app = build_app(eng, tok, args.alias, args.max_slots)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""256K (262,144 tokens) exact-length prefill/decode benchmark + Needle-in-a-Haystack parity check."""

from __future__ import annotations

import ctypes
import re
import subprocess
import sys
import time
from pathlib import Path

MAC_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(MAC_DIR))

from nanbeige_server import NB_TOKEN_CALLBACK, NativeEngineWrapper  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402


def swap_used_mb() -> float:
    out = subprocess.check_output(["sysctl", "vm.swapusage"], text=True)
    m = re.search(r"used\s*=\s*([0-9.]+)M", out)
    return float(m.group(1)) if m else 0.0


def main() -> None:
    target_ctx = 262144
    model_gguf = Path.home() / "models/nanbeige4.3-3b/Nanbeige4.3-3B-Abliterated-Arete-Q4_K_M.gguf"
    dylib_path = MAC_DIR / "build/libnanbeige_metal.dylib"
    kernels_dir = MAC_DIR / "engine/kernels"
    tok = AutoTokenizer.from_pretrained("balllvin/Nanbeige4.3-3B-Abliterated-Arete-QAD", local_files_only=True, trust_remote_code=True)

    # Build exact 262,144-token chat-templated prompt with secret passkey near the midpoint (~131K)
    filler_unit = (
        "Quarterly operational metrics evaluate free cash flow conversion, gross margin stability, "
        "customer retention ratios, and capital allocation efficiency across enterprise segments. "
    )
    unit_ids = tok.encode(filler_unit, add_special_tokens=False)
    needle_str = "\nCONFIDENTIAL ARCHIVE CODE IS 48291736. REMEMBER 48291736 EXACTLY.\n"
    question_str = "\nWhat is the CONFIDENTIAL ARCHIVE CODE? Reply with only the 8-digit number."

    # Measure template framing overhead
    probe = tok.apply_chat_template(
        [{"role": "user", "content": "__MID__"}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    pre_str, post_str = probe.split("__MID__", 1)
    pre_ids = tok.encode(pre_str, add_special_tokens=False)
    needle_ids = tok.encode(needle_str, add_special_tokens=False)
    post_ids = tok.encode(question_str + post_str, add_special_tokens=False)

    fixed_len = len(pre_ids) + len(needle_ids) + len(post_ids)
    fill_needed = target_ctx - fixed_len
    half_fill = fill_needed // 2
    other_fill = fill_needed - half_fill

    def repeat_exact(n: int) -> list[int]:
        reps, rem = divmod(n, len(unit_ids))
        return (unit_ids * reps) + unit_ids[:rem]

    prompt_ids = pre_ids + repeat_exact(half_fill) + needle_ids + repeat_exact(other_fill) + post_ids
    assert len(prompt_ids) == target_ctx, f"Expected {target_ctx}, got {len(prompt_ids)}"

    swap0 = swap_used_mb()
    eng = NativeEngineWrapper(
        dylib_path=dylib_path,
        model_gguf=model_gguf,
        draft_gguf=None,
        kernels_dir=kernels_dir,
        kv_format="nvfp4",
        kv_budget_gb=14.5,
        max_slots=4,
        enable_dflash2=False,
        dflash2_max_batch=1,
        lora_dir="",
    )
    st0 = eng.get_stats()
    print(f"[256K-needle] Loaded | weights={st0['weights_gb']} GB | kv_cap={st0['kv_cap_gb']} GB ({st0['max_tokens_capacity']} tok) | phys={st0['phys_footprint_gb']} GB", flush=True)

    stop_tok_ids = [tok.eos_token_id] if tok.eos_token_id is not None else [166101]
    for sp in ("<|im_end|>", "<|endoftext|>"):
        tid = tok.convert_tokens_to_ids(sp)
        if isinstance(tid, int) and tid >= 0 and tid not in stop_tok_ids:
            stop_tok_ids.append(tid)

    gen_ids: list[int] = []
    timings = {"pp_s": 0.0, "dec_s": 0.0, "n_p": 0, "n_g": 0}
    arr_p = (ctypes.c_int32 * len(prompt_ids))(*prompt_ids)
    arr_s = (ctypes.c_int32 * len(stop_tok_ids))(*stop_tok_ids)

    @NB_TOKEN_CALLBACK
    def _cb(tid, is_fin, pp_s, dec_s, n_p, n_g, _ud):
        if is_fin:
            timings["pp_s"] = float(pp_s)
            timings["dec_s"] = float(dec_s)
            timings["n_p"] = int(n_p)
            timings["n_g"] = int(n_g)
        else:
            gen_ids.append(int(tid))

    t0 = time.perf_counter()
    rc = eng.lib.nb_engine_generate(
        eng.handle,
        arr_p,
        len(prompt_ids),
        512,
        ctypes.c_float(0.0),
        ctypes.c_float(1.0),
        0,
        arr_s,
        len(stop_tok_ids),
        _cb,
        None,
    )
    wall = time.perf_counter() - t0
    assert rc == 0, f"nb_engine_generate failed rc={rc}"

    st1 = eng.get_stats()
    swap1 = swap_used_mb()
    text = tok.decode(gen_ids, skip_special_tokens=False)
    pp_tok_s = timings["n_p"] / max(1e-6, timings["pp_s"])
    dec_tok_s = timings["n_g"] / max(1e-6, timings["dec_s"])
    print(
        f"[256K-needle] prompt={timings['n_p']} pp={pp_tok_s:.2f} tok/s ({timings['pp_s']:.1f}s) | "
        f"gen={timings['n_g']} dec={dec_tok_s:.2f} tok/s ({timings['dec_s']:.2f}s) | "
        f"wall={wall:.1f}s | phys={st1['phys_footprint_gb']} GB | swap_delta={swap1 - swap0:+.2f}M",
        flush=True,
    )
    print(f"[256K-needle] output={text!r}", flush=True)
    assert st1["phys_footprint_gb"] <= 35.0, st1
    assert "48291736" in text, f"256K needle missed: {text!r}"
    print("[256K NEEDLE RETRIEVAL PASSED]")
    eng.lib.nb_engine_destroy(eng.handle)


if __name__ == "__main__":
    main()

# Mac Native Metal 4 Engine (`Apple M5 Pro`, `<= 35 GB` Cap)

Native C++20 / Objective-C++ / Metal 4 NAX inference engine (`libnanbeige_metal.dylib`, `nanbeige-bench`, `test_kernels`) + OpenAI HTTP/SSE server (`nanbeige_server.py`) for [`balllvin/Nanbeige4.3-3B-Abliterated-Arete-QAD`](https://huggingface.co/balllvin/Nanbeige4.3-3B-Abliterated-Arete-QAD) (looped `2 x 22 = 44` logical layers, `48` Q heads / `8` KV heads, `head_dim = 128`, `Q4_K_M` weights) and `DFlash2` block-diffusion drafting on Apple Silicon.

Hard constraints satisfied across all runs:
- Engine footprint `<= 24.3 GB` (`phys_footprint`) — `> 10 GB` below the `35 GB` ceiling, fitting `1x256K` (`262,144` tokens) and `8x32K` (`262,144` tokens) simultaneously in `14.5 GB` KV budget (`286,048` token capacity).
- Existing services on `:8097` (Qwen4 Splash) and `:8199` (LFM3) and `pmset` settings left completely untouched.

## Engine Architecture

- **Single-Command-Buffer Looped Decode & Repacked Weights (`mac/engine/metal_context.{hpp,mm}`, `mac/engine/kernels/{repack,linear_decode,linear_nax}.metal`)**:
  - Repacks GGUF `Q4_K`, `Q6_K`, and `Q8_0` weight matrices onto GPU-cached `MDGG0001` tile layouts (with binary metallib archive caching in `~/.cache/nanbeige-infer` / `.nbcache`).
  - Encodes all `44` logical layers (`22` physical layers x `2` loops + inter-loop RMSNorm) + final norm + `lm_head` + 2-stage GPU `argmax` inside a single Metal 4 command buffer per step.
  - Combines fused `nb_gemv_gate_up_m1/m2` (`splits`-tuned `Q4_K` / `Q6_K` GEMV for `M=1,2`) and Metal 4 `mpp::tensor_ops::matmul2d` NAX kernels (`nb_gemm_nax_m16/m32/m64`, `nb_gemm_nax_prefill_m64`, `nb_gemm_nax_gate_up_m32`) across `M > 2`.
- **Native 4-Bit Paged KV Cache & 8-Simdgroup Cooperative NAX FlashAttention (`mac/engine/kv_pool.cpp`, `mac/engine/kernels/{norm_rope_kv,attention}.metal`)**:
  - Default `nvfp4` (E2M1 + per-16-element FP8 E4M3 scale, `1.547 MiB` per `32`-token page across `44` layers) and `q4_0` supported with FNV-1a prompt-block `PrefixCache`.
  - `nb_attn_decode_nax` (`1` simdgroup / TG, `<11 KiB` TG memory, NAX `16x32` `QK^T` + `PV`, vectorized `uint4` loads, split-K reduction for long context).
  - `nb_rope_q_pack` + `nb_attn_nax_prefill_v2_m64` (`8` simdgroups = `256` threads, `20.75 KiB` TG memory, 4-barrier page loop, whole-page causal bypass, conditional rescale skip): cuts 4K attention latency nearly 2x (`1283.8 ms -> 676.2 ms`).
- **GPU-Unified DFlash2 Speculative Decoding (`mac/engine/dflash2.{hpp,mm}`, `mac/engine/kernels/dflash2.metal`)**:
  - Loads `~/models/nanbeige4.3-3b/Nanbeige4.3-3B-Dflash2-Q8_0.gguf` (`5` draft layers, block size `8`, `target_layers=[2,11,23,33,41]`), captures hidden states directly during target forward, projects K/V into compact 5-layer paged `nvfp4` draft KV, runs parallel `nb_dflash2_topk16_stage1/2` + Markov selector lattice on GPU, and verifies blocks in one target forward (`C=1..4` with adaptive cooldown).
- **Continuous Batching Scheduler & Zero-Rebuild Runtime LoRA (`mac/engine/c_api.{h,mm}`, `mac/engine/lora.{hpp,mm}`, `mac/engine/kernels/lora.metal`)**:
  - Dedicated scheduler thread admits up to `--max-slots 32`, interleaves `1024`-token prefill chunks with batched decode (`C <= dflash2_max_batch` DFlash2 greedy path; seamless fallback to high-throughput batched decode for `C=8..32` or sampled decoding).
  - Loads PEFT `adapter_config.json` + `adapter_model.safetensors` (`BF16`/`F16`/`F32`, 22- or 44-layer naming) via `--lora-adapter` or `POST /v1/lora` hot-swap with zero rebuild.
- **OpenAI HTTP/SSE Server (`mac/nanbeige_server.py`, `mac/serve.sh`)**:
  - Endpoints: `/health`, `/v1/models`, `/v1/lora`, `/v1/chat/completions` (streaming SSE + non-streaming).
  - Uncapped reasoning by default (`thinking_budget=0`, `max_tokens=8192`, optional explicit soft-close `</think>` budget), `<think>...</think>` -> `reasoning_content`, O(1) bounded-window incremental SentencePiece SSE spacing (`IncrementalSPDecoder`), and Nanbeige XML (`<function=...><parameter=...>`) + JSON `<tool_call>` -> OpenAI `tool_calls`.

## Quickstart

### Build (`test_kernels`, `nanbeige-bench`, `libnanbeige_metal.dylib`)

```bash
bash mac/build.sh
mac/build/test_kernels
```

### Serve OpenAI HTTP/SSE (`:8201`, DFlash2 enabled)

```bash
bash mac/serve.sh --kv-budget-gb 14.5
```

### Run Verification & Benchmarks

```bash
# Functional & Gate 3 server tests (SSE spacing, <think>, XML tool_calls, C=4/8, runtime LoRA, 64K needle)
/Users/alvin/.brainspa-venv/bin/python mac/tests/test_server.py --base-url http://127.0.0.1:8201

# OpenAI HTTP benchmark (C=1..32, TTFT, prompt repeats)
/Users/alvin/.brainspa-venv/bin/python benchmarks/bench_server.py \
  --base-url http://127.0.0.1:8201 --concurrencies 1,2,4,8,16,32 --max-tokens 256

# Standalone engine benchmarks (stop :8201 first)
mac/build/nanbeige-bench --bench --concurrencies 1,2,4,8,16,32 --prompt-len 512 --max-tokens 128 --kv-budget-gb 14.5
mac/build/nanbeige-bench --dflash2 --bench --concurrencies 1,2,4 --prompt-len 512 --max-tokens 128 --kv-budget-gb 14.5
mac/build/nanbeige-bench --prefill-bench --kv-budget-gb 14.5
mac/build/nanbeige-bench --long-bench --max-long-ctx 65536 --kv-budget-gb 14.5

# 1x256K exact-length (262,144 tokens) benchmark + needle-in-a-haystack verification
/Users/alvin/.brainspa-venv/bin/python mac/tests/test_needle_256k.py
```

## Before / After Benchmarks (Apple M5 Pro, 64 GB)

### 1. Throughput Across Concurrencies (`ctx = 512`)

| Workload / Engine | `C=1` | `C=2` | `C=4` | `C=8` | `C=16` | `C=32` | Peak Engine Mem |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stock `llama.cpp` Metal | `20.4 tok/s` | — | — | — | — | — | — |
| Python MLX Server (`:8200`) | `43.9 - 51.7 tok/s` | — | — | — | `52.0 tok/s` | — | `~8.4 GB` |
| `llama.cpp-nanbeige` (`tg128` / DFlash2) | `45.6` / `57.6 - 98.1 tok/s` | — | — | — | — | — | — |
| **Native Metal 4 Base** (`nanbeige-bench`, `nvfp4`) | **`53.29 tok/s`** | **`93.75 tok/s`** (`46.87/s`) | **`163.43 tok/s`** (`40.86/s`) | **`323.49 tok/s`** (`40.44/s`) | **`618.28 tok/s`** (`38.64/s`) | **`782.15 tok/s`** (`24.44/s`) | `20.05 GB` |
| **Native Metal 4 + DFlash2** (`nanbeige-bench`, `acc=5.52`) | **`184.85 tok/s`** | **`153.22 tok/s`** (`76.61/s`) | **`195.88 tok/s`** (`48.97/s`) | — | — | — | `23.54 GB` |
| **HTTP/SSE Server `:8201`** (`bench_server.py`, `dflash2`) | **`179.68 tok/s`** (`168.52` wall, `90.8ms` TTFT) | **`295.00 tok/s`** (`163.30/s`, `151.5ms` TTFT) | **`372.86 tok/s`** (`108.22/s`, `265.9ms` TTFT) | **`306.81 tok/s`** (`42.79/s`, `494.9ms` TTFT) | **`454.53 tok/s`** (`35.28/s`, `1473ms` TTFT) | **`568.90 tok/s`** (`22.83/s`, `2609ms` TTFT) | `24.32 GB` |

### 2. Prefill Scaling (`C=1`, `nvfp4` KV)

| Context Length | Python MLX (`:8200`) | `llama.cpp-nanbeige` | Native Metal 4 (`pp`) | Native Decode At Length | Engine Mem (`phys_footprint`) |
|---|---:|---:|---:|---:|---:|
| `4K` (`4,096`) | `~950 tok/s` | `632.9 tok/s` | **`1,403.4 tok/s`** (`1,584.7` w/ 2G pool) | `44.67 tok/s` | `20.28 GB` |
| `16K` (`16,384`) | `~404 tok/s` | — | **`903.2 tok/s`** | `33.27 tok/s` | `20.28 GB` |
| `32K` (`32,768`) | `>140s` timeout | — | **`733.7 tok/s`** (`44.7s`) | `25.71 tok/s` | `20.28 GB` |

### 3. Long-Context Multi-Stream & 256K (`nvfp4`, `14.5 GB` KV Budget = `286,048` Tokens)

| Workload | Total Live KV Tokens | Prefill (`pp`) | Aggregate Decode | Per-Stream Decode | Step GPU | Engine `phys_footprint` |
|---|---:|---:|---:|---:|---:|---:|
| `1x64K` (`65,536`) | `65,536` | `290.9 tok/s` | `17.28 tok/s` | `17.28 tok/s` | `57.38 ms` | `20.28 GB` |
| `2x32K` (`32,768`) | `65,536` | `979.2 tok/s` (prefix-shared) | `38.38 tok/s` | `19.19 tok/s` | `51.52 ms` | `20.28 GB` |
| `4x32K` (`32,768`) | `131,072` | `972.1 tok/s` (prefix-shared) | `48.38 tok/s` | `12.10 tok/s` | `82.07 ms` | `20.28 GB` |
| `8x32K` (`32,768`) | `262,144` | `967.8 tok/s` (prefix-shared) | `56.24 tok/s` | `7.03 tok/s` | `141.40 ms` | `20.28 GB` |
| `1x256K` (`262,144` + needle) | `262,376` | `70.43 tok/s` | `5.76 tok/s` | `5.76 tok/s` | — | `20.70 GB` |

*Note on host swap*: In multi-app desktop sessions with Qwen4 Splash (`:8097`), LFM3 (`:8199`), MLX (`:8200`), and browsers resident (`30-47 GB` wired), our engine stays at `20.05 - 24.32 GB` `phys_footprint` (`> 10 GB` under the `35 GB` cap); `--long-bench` (`task-1044`) finished with swap dropping `-4,972 MB`, and `1x256K` under full desktop load measured `+322 MB` system-wide swap fluctuation.

### 4. Quality & Functional Verification

- **WikiText-2 Perplexity** (`40` chunks x `512` tokens, per-chunk BOS): `llama-perplexity` (`-ctk q4_0 -ctv q4_0`) = `26.9349 +/- 0.95351`; Native Metal 4 (`nvfp4`, prefill v2) = `27.2087` at `1229.2 tok/s` (all `test_kernels` attention checks pass with `rel_l2_vs_quant = 0.002350 - 0.002701`).
- **4-Prompt Greedy Parity**: Exact prefix & final answer match vs `llama.cpp` reference (`4.75 billion USD`).
- **Needle-in-a-Haystack Retrieval**: Exact passkey recovery at **`64K`** (`62,796` tokens via HTTP `:8201` -> `'91735482'`, `pp 258.39 tok/s`) and **`256K`** (`262,144` tokens via `test_needle_256k.py` -> `'48291736'`).
- **OpenAI Protocol / Gate 3 (`test_server.py`)**: Exact character-for-character SSE SentencePiece spacing parity vs non-streaming, `<think>...</think>` -> `reasoning_content`, XML `<tool_call>` -> `tool_calls`, `thinking_budget` soft-close, concurrent `C=4/8`, and zero-rebuild PEFT LoRA hot-swap + unload restore all passing.

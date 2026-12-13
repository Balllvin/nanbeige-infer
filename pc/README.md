# PC Inference Engine (`nanbeige-vk`) — AMD Radeon RX 580 8 GB (`Polaris10` / `gfx803`)

Custom C++20 + Vulkan 1.3 GLSL/SPIR-V compute inference runtime and OpenAI-compatible HTTP/SSE server tailored for `balllvin/Nanbeige4.3-3B-Abliterated-Arete-QAD-Q4_K_M.gguf` on `pc1` (AMD Radeon RX 580 8 GB, 36 CUs, wavefront-64, 256 GB/s GDDR5, Arch Linux / RADV).

Target weights:
- Hugging Face: `https://huggingface.co/balllvin/Nanbeige4.3-3B-Abliterated-Arete-QAD` (`gguf/Nanbeige4.3-3B-Abliterated-Arete-QAD-Q4_K_M.gguf`)
- Local GGUF (`pc1` / `serv1`): `/home/balllvin/models/nanbeige4.3-3b/gguf/qad/Nanbeige4.3-3B-Abliterated-Arete-QAD-Q4_K_M.gguf`

---

## TL;DR: Speedup vs Stock `llama.cpp` (`0528f5a`)

| Workload | Stock `llama.cpp` | `nanbeige-vk` | Change |
|---|---:|---:|---:|
| **Single-stream decode (`C=1`, `1x64K`–`1x96K`)** | `32.0–32.1` agg (`32.1–32.3` stream) | **`35.6–35.8` agg (`36.2–36.5` stream)** | **`+11% to +13%` faster** |
| **Long-context decode (~10.2K prompt, cold)** | `19.78 tok/s` | **`25.24 tok/s`** | **`+27.6%` faster** |
| **Long-context repeat (~10.2K prompt, warm prefix cache)** | `85.4 s` TTFT (`0.71 tok/s` e2e) | **`82.3 ms` TTFT (`25.02 tok/s` e2e)** | **`-99.9%` TTFT (`~1000×`)** |
| **Max concurrency (`C=8`, `8x8K`)** | `57.80` agg (`7.55`/stream) | **`58.38` agg (`8.05`/stream)** | **`+1.0%` agg (`+6.6%`/stream)** |
| **Short prefill (`pp512`)** | `241.93 tok/s` | **`246.26 tok/s`** | **`+1.8%` faster** |
| **DFlash2 (`1x64K`)** | `21.78 tok/s`, `7979.9 MiB` | **`22.29` stream (`22.05` agg), `7238.3 MiB`** | **`+2.3%` faster, `-9.3%` VRAM (`-742 MiB`)** |
| **Mid-batch concurrency (`C=2` / `C=4`)** | `47.2–47.4` / `57.6 tok/s` | `43.6–44.1` / `44.3–44.4 tok/s` | **`-7.6%` / `-23.0%` (stock `llama.cpp` wins here)** |

---

## Architecture & Optimizations

1. **Looped-Transformer Resident Execution**:
   - Executes all `2 × 22` logical layers from one resident `2451.7 MiB` weight footprint (`Q4_K` + `Q6_K` split buffers), maintaining two independent 22-layer `q4_0` paged KV caches (`3168.0 MiB` at 64K context).
   - Uses `HOST_CACHED` Vulkan staging buffers (`vk_ctx.cpp`) and adaptive per-layer GPU command submission flushes (`model.cpp`) to stay cleanly below the Linux `amdgpu` ~2s CS watchdog on deep prefills.
   - Leaves an extensible runtime LoRA hook (`--lora-adapter <path>`) in CLI/model initialization.

2. **Polaris10 (`gfx803`, Wavefront-64) Custom Shaders (`pc/engine/shaders/`)**:
   - **Zero-LDS Single-Pass Decode Kernels**: `q4k_matvec.comp`, `q6k_matvec.comp`, `q4k_gateup_swiglu.comp` (B=1), and `q4k_matvec_b2.comp` / `q6k_matvec_b2.comp` / `q4k_gateup_b2.comp` (B=2..4) unpack nibbles directly in registers without shared-memory spills or LDS occupancy stalls.
   - **Tiled Register/LDS GEMMs**: `q4k_gemm_bn8.comp` / `q6k_gemm_bn8.comp` (`BM=64, BN=8, BK=32`) for B=5..8 and `q4k_gemm_prefill_128.comp` (`BM=128, BN=64, BK=16`, 12 KiB LDS) + `q6k_gemm_prefill.comp` for prefill (`246.26 tok/s` at `pp512`).
   - **Zero-`s_kv` Coalesced 4-bit Paged FlashAttention**: `rope_kv_write.comp` + `flash_attn.comp` + `flash_attn_reduce.comp` apply causal Walsh-Hadamard (`H64`) rotation, 16-token paging (`PAGE_TOKENS=16`), quarter-wave coalesced K loads (`tok_t = lane >> 2, blk = lane & 3`), direct-register `Q·K` and `P·V` with zero KV-tile LDS allocation (`3584 B` total LDS), and dynamic Split-K (up to 32 splits).

3. **Server, Speculative Decoding & OpenAI Parity (`pc/engine/server.cpp`, `dflash2.cpp`)**:
   - Continuous batching across `prefill` (up to `512`-token chunks) and `decode` slots, plus a **16-token block-hashed prefix KV cache** (disable with `--no-prefix-cache`).
   - Optional speculative decoding: native GPU 5-layer `DFlash2` drafter (`--draft <DFlash2-GGUF>`) with tapped target hidden layers `[2, 11, 23, 33, 41]` and CPU `selector_top_k` walk, plus opt-in zero-VRAM n-gram drafting (`--draft ngram`).
   - OpenAI endpoints: `GET /health`, `GET /v1/models`, `POST /v1/chat/completions` (HTTP JSON + SSE streaming), uncapped reasoning by default (`8192` default max tokens, `<think>...</think>` -> `reasoning_content`), and Nanbeige XML `<tool_call>` -> `tool_calls`.

---

## Build, Launch & Verification

```bash
# 1. Build C++20 binary + SPIR-V shaders
./pc/build.sh

# 2. Hardware roofline & CPU/GPU parity self-tests
./pc/build/nanbeige-vk --bench-hw
./pc/build/nanbeige-vk --test-dequant
./pc/build/nanbeige-vk --model /home/balllvin/models/nanbeige4.3-3b/gguf/qad/Nanbeige4.3-3B-Abliterated-Arete-QAD-Q4_K_M.gguf \
  --ctx 1024 --perplexity /home/balllvin/models/nanbeige4.3-3b/calib/wikitext2_test.txt --ppl-chunks 32

# 3. Microbenchmarks (B=1..8, pp512/pp2048, long-context KV decode)
./pc/build/nanbeige-vk --model /home/balllvin/models/nanbeige4.3-3b/gguf/qad/Nanbeige4.3-3B-Abliterated-Arete-QAD-Q4_K_M.gguf --ctx 1024 --np 1 --bench --pp 0 --tg 64 -B 1 --profile
./pc/build/nanbeige-vk --model /home/balllvin/models/nanbeige4.3-3b/gguf/qad/Nanbeige4.3-3B-Abliterated-Arete-QAD-Q4_K_M.gguf --ctx 65536 --bench-ctx 16384 --tg 16 --profile

# 4. Serve OpenAI API (defaults: CTX=65536, NP=2, PORT=8201)
./pc/serve_rx580.sh                                    # 2x32K default
CTX=65536 NP=1 ./pc/serve_rx580.sh                     # 1x64K
CTX=65536 NP=4 ./pc/serve_rx580.sh                     # 4x16K
CTX=65536 NP=8 ./pc/serve_rx580.sh                     # 8x8K
CTX=81920 NP=1 ./pc/serve_rx580.sh                     # 1x80K
CTX=98304 NP=1 ./pc/serve_rx580.sh                     # 1x96K
DRAFT=/home/balllvin/models/Nanbeige4.3-3B-Dflash2-GGUF/Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf CTX=65536 NP=1 ./pc/serve_rx580.sh

# 5. API tests & server throughput benchmark
python3 ./pc/test_api.py --base-url http://127.0.0.1:8201
python3 ./benchmarks/bench_server.py --base-url http://127.0.0.1:8201 --concurrencies 1,2

# Reference llama.cpp launcher (for baseline comparison)
./pc/serve_rx580_llamacpp.sh
```

---

## Measured Benchmarks (`pc1`, RX 580 8 GB, Idle VRAM ~`561.9–568.4 MiB`)

### Hardware Roofline & Kernel Microbenchmarks

| Benchmark | Stock `llama.cpp` (`0528f5a`) | `nanbeige-vk` (Final) | Notes |
|---|---:|---:|---|
| Hardware STREAM Read / FMA | — | `195.95 GB/s` (peak `215.20 GB/s`) / `2.649 TFLOPS` | `76.5%`–`84.1%` of `256 GB/s` theoretical GDDR5 |
| `pp512` Prefill | `241.93 ± 0.45 tok/s` | **`246.26 tok/s`** | `BM=128xBN=64xBK=16` (`2079.10 ms`) |
| `pp2048` Prefill | `208.41 ± 0.65 tok/s` | `203.73 tok/s` | `10052.69 ms` |
| Decode `B=1` (`tg64`) | `33.81 ± 0.05 tok/s` | **`36.49 tok/s`** (peak `38.76 tok/s` pre-FA split) | `27.41 ms/step` (`TOTAL GPU = 26.27 ms`) |
| Decode `B=2` (`tg32`) | — | **`48.09 tok/s` agg** (`24.04/stream`) | `41.59 ms/step` |
| Decode `B=4` (`tg32`) | — | **`48.80 tok/s` agg** (`12.20/stream`) | `81.96 ms/step` |
| Decode `B=8` (`tg32`) | — | **`63.54 tok/s` agg** (`7.94/stream`) | `125.90 ms/step` |

### Long-Context Decode Progression (`--ctx 65536 --bench-ctx <N> --tg 16`)

| Filled Context | Before (LDS KV FlashAttn) | After (Zero-`s_kv` Coalesced FlashAttn) | `flash_attn` GPU Time |
|---|---:|---:|---:|
| `16,384` tokens | `17.31 tok/s` (`57.77 ms/step`) | **`22.05 tok/s` (`45.35 ms/step`)** | `31.20 ms` -> **`18.33 ms`** |
| `32,768` tokens | `11.28 tok/s` (`88.62 ms/step`) | **`15.45 tok/s` (`64.73 ms/step`)** | `61.91 ms` -> **`37.88 ms`** |
| `60,000` tokens | `7.07 tok/s` (`141.52 ms/step`) | **`10.19 tok/s` (`98.09 ms/step`)** | `113.40 ms` -> **`71.07 ms`** |

### End-to-End Server Matrix (`benchmarks/bench_server.py`, `--max-tokens 256`, Live Sysfs VRAM)

All concurrency/context splits fit comfortably inside `8192 MiB` VRAM with zero OOM:

| Config (`CTX` × `NP`) | `C` | `llama-server` Agg / Stream | `nanbeige-vk` Agg / Stream | `nanbeige-vk` VRAM | `llama-server` VRAM |
|---|---:|---:|---:|---:|---:|
| `1x64K` (`65536 × 1`, short) | `1` | `32.05` / `32.22 tok/s` | **`35.58` / `36.24 tok/s`** | `6363.2 MiB` | `6110.7 MiB` |
| `1x64K` (`--prompt-repeat 40`, cold 10.2K) | `1` | `0.71` / `19.78 tok/s` | **`2.50` / `25.24 tok/s`** (cold `128t`: `25.53`) | `6363.2 MiB` | `6110.7 MiB` |
| `1x64K` (`--prompt-repeat 40`, warm prefix hit) | `1` | — | **`25.02` / `25.23 tok/s`** (`TTFT = 82.3 ms`) | `6363.2 MiB` | — |
| `2x32K` (`65536 × 2`) | `1` | `32.11` / `32.29 tok/s` | **`35.77` / `36.44 tok/s`** | `6363.2 MiB` | `6078.6 MiB` |
| `2x32K` (`65536 × 2`) | `2` | **`47.21`** / `24.99 tok/s` | `43.61` / `22.54 tok/s` | `6363.2 MiB` | `6078.6 MiB` |
| `4x16K` (`65536 × 4`) | `1` | `32.02` / `32.18 tok/s` | **`35.57` / `36.23 tok/s`** | `6363.3 MiB` | `6067.2 MiB` |
| `4x16K` (`65536 × 4`) | `2` | **`47.39`** / `25.09 tok/s` | `43.63` / `22.55 tok/s` | `6363.3 MiB` | `6067.2 MiB` |
| `4x16K` (`65536 × 4`) | `4` | **`57.64`** / `15.22 tok/s` | `44.38` / `11.38 tok/s` | `6363.3 MiB` | `6067.2 MiB` |
| `8x8K` (`65536 × 8`) | `1` | `32.12` / `32.27 tok/s` | **`35.81` / `36.49 tok/s`** | `6363.3 MiB` | `6060.2 MiB` |
| `8x8K` (`65536 × 8`) | `2` | **`47.30`** / `25.07 tok/s` | `44.13` / `22.44 tok/s` | `6363.3 MiB` | `6060.2 MiB` |
| `8x8K` (`65536 × 8`) | `4` | **`57.63`** / `15.21 tok/s` | `44.32` / `11.35 tok/s` | `6363.3 MiB` | `6060.2 MiB` |
| `8x8K` (`65536 × 8`) | `8` | `57.80` / `7.55 tok/s` | **`58.38` / `8.05 tok/s`** | `6363.3 MiB` | `6060.2 MiB` |
| `1x80K` (`81920 × 1`) | `1` | `32.09` / `32.22 tok/s` | **`35.74` / `36.41 tok/s`** | `7156.8 MiB` | `6922.4 MiB` |
| `1x96K` (`98304 × 1`) | `1` | `32.00` / `32.14 tok/s` | **`35.74` / `36.40 tok/s`** | `7950.3 MiB` | `7732.0 MiB` |
| `1x64K + DFlash2-Q4_K_M` | `1` | `21.78 tok/s` | **`22.05` / `22.29 tok/s`** (`mean_step=3.56–3.88`) | **`7238.3 MiB`** | `7979.9 MiB` |
| `1x64K + ngram` | `1` | — | `23.43` / `23.86 tok/s` (non-repetitive prose) | `6363.2 MiB` | — |

> **Why DFlash2 is slower than target-only at `C=1` on RX 580**: With `2.65 TFLOPS` FP32 compute, `B=8` verification takes `125.9 ms` (`4.6×` slower than `B=1` at `27.4 ms`) plus `~35 ms` for the 5-layer DFlash2 forward + CPU selector walk (`~160 ms/round`). At an observed `3.37–3.88` accepted tokens/round, speculative decode (`22.29 tok/s` server / `24.25 tok/s` CLI code) cannot overtake `36.24 tok/s` target-only decode. Keeping `DRAFT=none` as default maximizes single-stream throughput while retaining `DRAFT=DFlash2` (`7238 MiB` vs `7980 MiB` in `llama.cpp`) and opt-in `DRAFT=ngram`.

### Parity & Perplexity Gate (`QAD-Q4_K_M`, 4-bit `q4_0` KV + `H64`)

- **WT24 32-chunk PPL (`--ppl-chunks 32`)**: `20.5495` (final zero-`s_kv` FlashAttention, improving on pre-edit `20.5846` and matching `llama-perplexity` baseline `20.5805 +/- 0.76144`).
- **WT24 Full 590-chunk PPL (`--perplexity ... --ctx 1024`)**: **`24.4763 <= 24.5`** (`PASS`, measured on full wikitext2 test corpus).
- **OpenAI API & Reasoning/Tool Suite (`pc/test_api.py`)**: `4/4 PASS` (`/health`, `/v1/models`, uncapped `<think>` -> `reasoning_content` + `4.75` Enterprise Value parity, SSE streaming, XML `<tool_call>` -> `tool_calls`).

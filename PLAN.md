# Nanbeige4.3-3B Knowledge Work & Inference Master Plan

This plan covers two tracks:
1. **Low-Level Local Inference Engines** (`Balllvin/nanbeige-infer` — `pc/` for AMD RX 580 8 GB and `mac/` for Apple M5 Pro 64 GB, `<= 35 GB` memory cap).
2. **Phase 4 Model + Harness Co-Design** (on top of `balllvin/Nanbeige4.3-3B-Abliterated-Arete-QAD`, Reasoning ON with uncapped thinking, separating permanent base SFT/RLVR from a thin swappable Crystal Notebook harness adapter).

---

## 1. Model Architecture & Memory Math

Target checkpoint: [`balllvin/Nanbeige4.3-3B-Abliterated-Arete-QAD`](https://huggingface.co/balllvin/Nanbeige4.3-3B-Abliterated-Arete-QAD) (Apache-2.0).

- **Architecture**: `NanbeigeForCausalLM`, 4.17B unique params, **22 physical layers looped 2x = 44 logical layers**, intermediate RMSNorm between Loop 0 and Loop 1, `hidden_size=3072`, `intermediate_size=10496` (SwiGLU), `num_attention_heads=48` (`q_dim=6144`, 2x hidden size), `num_key_value_heads=8` (GQA 6:1), `head_dim=128`, `vocab_size=166144`, `rope_theta=120000000.0`.
- **DFlash2 speculative drafter**: `Nanbeige4.3-3B-Dflash2` (cached on `mac` at `~/models/nanbeige4.3-3b/Nanbeige4.3-3B-Dflash2-Q8_0.gguf`, 888 MB; Q4_K_M ~500 MB).
- **QAD precision rule**: Trained specifically for exact `Q4_K_M` weights (2.39 GiB; 6-bit on 10 sensitive `v_proj` and 10 sensitive `down_proj` layers + `lm_head`, 4-bit group-32 asymmetric elsewhere) + `q4_0` block-32 KV cache across all 44 logical layers. In real `llama.cpp` (`-fa on -ctk q4_0 -ctv q4_0`), `QAD-Q4_K_M + q4_0 KV` hits **24.2704** WT24 PPL (beating `QAD-Q4_K_M + f16 KV` at 24.3284, down 21.0% from pre-QAD 30.7125). Do not deploy un-matched symmetric `Q4_0` weights (30.63 PPL).
- **Exact KV cache size (`44` logical layers x `2` K/V x `8` heads x `128` dim = `90,112` elements/token)**:
  - `q4_0` (`0.5625 B/elem`, 18 B per 32 elems): **`49.5 KiB/token`** -> `32K = 1.55 GiB`, **`64K = 3.09 GiB`**, `80K = 3.87 GiB`, `96K = 4.64 GiB`, `256K = 12.38 GiB`.
  - `NVFP4` (`E2M1` + per-16 `FP8 E4M3`, `0.5625 B/elem`): same `49.5 KiB/token` with better dynamic range than `q4_0`.

### Live-Verified Context & Concurrency Fit

**`pc1` — AMD Radeon RX 580 (8 GiB GDDR5, `256 GB/s`, Polaris10 `gfx803`, ~576 MiB desktop idle)**:

| Total KV Pool | Slot Split Options | Measured VRAM (`QAD-Q4_K_M` + `q4_0` KV) | Headroom |
|---|---|---:|---:|
| `32K` | `1x32K`, `2x16K`, `4x8K` | `4,608 MiB / 8,192 MiB` (`56.2%`) | `3.50 GiB` |
| **`64K`** | **`1x64K`, `2x32K`, `4x16K`, `8x8K`** | **`6,015 - 6,063 MiB / 8,192 MiB` (`73.4 - 74.0%`)** | **`2.08 GiB`** |
| **`80K`** | **`1x80K`, `2x40K`, `4x20K`, `5x16K`** | **`6,873 MiB / 8,192 MiB` (`83.9%`)** | **`1.29 GiB`** |
| `~92-96K` (ceiling) | `1x96K`, `3x32K`, `6x16K` | `~7.5 GiB` (tight; test per engine overhead) | `~0.6 GiB` |

Note: `64K` (`1x64K` or `2x32K` or `4x16K`) leaves `~2.08 GiB` free on `pc1`, enough to also fit a quantized DFlash2 drafter (`~0.5 GiB`) alongside a `64K` KV pool.

**`mac` — Apple M5 Pro (`64 GB` unified RAM, 20-core Metal 4 GPU w/ NAX, strict `<= 35 GB` memory ceiling, leave `:8097` Qwen4 Splash and `:8199` LFM3 untouched)**:
- Weights (`Q4_K_M` fused): `2.56 GiB` (+ optional DFlash2 `0.5 - 0.9 GiB`).
- Inside `35 GB` cap (`~28 - 30 GiB` usable for KV + activations): supports **`1x256K`** (full context, `~15.5 GiB`), **`4x128K`**, **`8x64K`**, or **`16x32K`** concurrently with zero swap.

---

## 2. Inference Optimization Track (`Balllvin/nanbeige-infer`)

### Current Baselines to Beat
- **`pc1` (RX 580 8 GB, `llama.cpp` Vulkan `0528f5a`, `QAD-Q4_K_M + q4_0 KV`)**:
  - `C=1` decode (`tg64`): `35.59 tok/s` (`pp512`: `246.3 tok/s`)
  - `C=4` batched: `69.2 tok/s` agg (`C=8` on `Q4_0-pure`: `74.1 tok/s`)
  - Theoretical bandwidth ceiling (`~3.96 GB` effective reads/tok over 2 loops on `256 GB/s` GDDR5): `~64 tok/s` raw `C=1`; with **speculative decoding (DFlash2 / self-speculative loop-1 exit / n-gram)** and **batched GEMM** (`C=2, 4, 8`), real served throughput can break far past `64 tok/s` (`C=1` target `70 - 110+ tok/s`, `C=4..8` target `140 - 250+ tok/s`).
- **`mac` (Apple M5 Pro, `mac/nanbeige_mlx_server.py` Python MLX, `q4_k_m + q4_g32 KV`)**:
  - `C=1` decode: `43.9 tok/s` (`llama.cpp` Metal baseline: `20.4 tok/s`), `pp`: `376 tok/s`, `B=32` microbench: `245.3 tok/s`.
  - Reference proof from [`Balllvin/inkling-mac`](https://github.com/Balllvin/inkling-mac) (also looped!) and [`Balllvin/qwen4-mac`](https://github.com/Balllvin/qwen4-mac) (Metal 4 C/C++/Obj-C++/MSL):
    - Single Metal command buffer per token (`decode_runner.mm`) eliminates Python/per-layer dispatch overhead across all 44 looped layers.
    - Apple M5 Metal 4 NAX FlashAttention (`flash_attn_nax.mm`) + fused QKV/GateUp + register-lean 4-bit matvec/GEMM + native `NVFP4`/`q4_0` KV cache.
    - Single-command-buffer GPU `DFlash2` draft + verify + rejection sampling (`mtp_draft_runner.mm` / Splash `DFlashDraft`) hit `120 - 190 tok/s` at `C=1` and `335 - 437 tok/s` batched on Apple M5 Pro.
    - Target for `mac/`: **`100 - 200+ tok/s` at `C=1`**, **`250 - 600+ tok/s` at `C=4..16`**, **`1,500 - 3,000+ tok/s` prefill**, supporting `1x64K` / `2x32K` / `4x32K` / `8x32K` / `1x256K` strictly under `35 GB` RAM, with **zero accuracy loss** (verified against BF16 / `QAD-Q4_K_M` greedy logits & PPL).

### Architecture Rules for Both Engines
1. **No default reasoning budget / soft-close**: Always let `<think>...</think>` finish naturally (default `thinking_budget=0`, high default `max_tokens=8192`).
2. **Native OpenAI API + XML tool-call parsing**: `/v1/chat/completions` (streaming SSE + non-streaming), `/v1/models`, `/health`, parsing `<think>...</think>` -> `reasoning_content` and Nanbeige XML `<tool_call><function=NAME><parameter=K>V</parameter></function></tool_call>` -> OpenAI `tool_calls`.
3. **Flexible KV pool & concurrency**: Support dynamic or configurable slot splits (`1x64K`, `2x32K`, `4x16K`, `8x8K`, plus `1x128K` / `1x256K` on Mac) + prefix KV caching across turns.
4. **Runtime LoRA adapter hook**: Plan for zero-rebuild runtime LoRA loading (`--lora-adapter` on quantized weights, matching `qwen4-mac` / `inkling-mac`) so the Phase 4 Crystal Notebook harness adapter plugs straight in.

---

## 3. Phase 4 Model + Harness Co-Design Plan (Adapter vs SFT vs RLVR)

Learned directly from `BrainSpa/docs/research/bs-1.0-tiny-roadmap.md`, `BrainSpa/lab/qwen4/prompts/03-harness-adapters.md`, `TTTS`, and Charlie O'Neill's on-policy vs off-policy principle (SFT bakes in knowledge/formats but causes catastrophic forgetting if narrow; on-policy RLVR elicits capabilities with minimal weight drift):

### Strict Separation: What Goes in Base Weights vs Swappable Harness Adapter

| Layer | Owns | Training Method (Reasoning ON, uncapped `<think>`) | Why This Layer |
|---|---|---|---|
| **Layer 1: Permanent Base Weights** (`Nanbeige4.3-3B-Knowledge-v1`, starting from `Arete-QAD`) | **50% Finance** (equity research, memos, accounting, LP investor letters per Alvin's playbook, DCF/EV/ROIC/working capital), **25% Knowledge Work** (law: CUAD/CaseHOLD/M&A indemnity/MAC, science, citations), **25% Coding + CUDA + General Data Viz Craft** (choosing the best chart/table/diagram for the data, Solsten visual hierarchy, clean composition), **Model-level `missing_combine` abstention**, **ASCII-clean unslop prose** (zero curly quotes `’`/`“`, zero em/en dashes `—`/`–`, zero AI clichés) | **Stage 4A: Broad Balanced SFT** (`phase4_sft_50_25_25.jsonl`, `13,496+` rows, low LR `5e-6`, `1-2` epochs + WikiText/Arete replay to prevent forgetting) -> **Stage 4B: On-Policy Verifiable RLVR (GRPO)** (`phase4_rlvr_verifiable.jsonl`, `18,600+` rows, Reasoning ON, **no thinking-budget cap**) -> **Stage 4C: Light QAD Polish** (1-2M tokens `Q4_K_M + q4_0 KV` KL recovery so 4-bit KV stays lossless) | Knowledge, accounting rigor, `missing_combine` abstention, clean prose without curly quotes/em dashes, and visual design judgment are durable capabilities that belong permanently in the weights. |
| **Layer 2: Swappable Harness Adapter** (`Solsten-Notebook-LoRA`, `r=16-32`, `alpha=32-64` on `q/k/v/o` + optional `gate/up/down`) | **Crystal Notebook / Smaug exact wire protocols**: strict Rust `genui-validate` schemas (`chart`, `table`, `pdf`, `svg`, `ui`, `a2ui`), exact `fmp_mcp.*` tool schemas & ambitious multi-call data-gathering habits (pulling income statement + balance sheet + cash flow + key metrics + SEC filings systematically before concluding), Crystal Notebook system prompt & Solsten UI/UX aesthetic rules | **On-Policy Harness RLVR (`AsyncGRPO`)** directly against Crystal's deterministic Rust `genui-validate` binary + `fmp_mcp` tool/honesty verifier + Solsten visual/chart-selection rubric (`BS-D-1.0-Flash` blind judge for visual clarity & right chart/table choice) | Harness wire schemas (`genui-validate` keys, `fmp_mcp.*` endpoints, Notebook UI blocks) evolve frequently. Keeping them in a thin LoRA (2-4 hr refresh, hot-loaded via `--lora-adapter` or merged per release) avoids retraining Layer 1 whenever Crystal changes. |

### Concrete Additions Before Launching Phase 4 Training
1. **Fix `missing_combine` abstention in Layer 1**: Add 1,500+ targeted Reasoning-ON SFT + RLVR examples where 1 of 2 required numbers is in the notebook and the second is missing (reward `+1.0` for naming the exact missing piece and abstaining in `Final:`, `-1.0` for inventing or guessing).
2. **Eliminate curly quotes & em/en dashes in Layer 1**: Clean all SFT targets to straight ASCII quotes (`'`, `"`) and zero `—`/`–`, and add a deterministic `-0.5` RLVR penalty in `grounded_writing` / finance writing for any `curly_quote`, `em_dash`, `en_dash`, or slop phrase.
3. **Elevate GenUI from "valid JSON" to "genuinely great visual design"**:
   - Expand verified GenUI SFT/RLVR corpus from 5 exemplars to 300+ diverse Solsten financial/research tasks teaching **visual form selection** (when to use `chart` bar vs line vs combo vs waterfall `svg` vs sortable `table` vs interactive `ui` DCF slider vs downloadable `pdf` brief) and **Solsten UI/UX polish** (scannable titles, units on every axis/series, informative captions stating the takeaway, tight hierarchy, zero clutter).
   - Two-part GenUI RLVR reward: (a) hard gate `genui-validate` (`ok == true`, `+0.6`), plus (b) blind visual/chart-choice & aesthetic rubric (`+0.4` only when schema passes).
4. **Ambitious FMP research thoroughness in Layer 2**: Reward multi-step parallel FMP tool calls that fetch the full financial picture (price/quote + 3 statements + key metrics + filings) before writing, while penalizing any fabricated number (`-1.0`) when an endpoint omits a metric.
5. **Custom Solsten Eval Suite (`eval_solsten_weakness.py` v2)**: Expand from 24 to 60+ heldout tasks (all Reasoning ON, uncapped `max_tokens=8192`) covering Finance Writing, Accounting, `missing_combine` Grounding, FMP Research Thoroughness & Honesty, GenUI Schema + Visual Choice (`genui-validate` + rubric), Legal, and Python/CUDA — gated alongside JBB, Propaganda Eval (803), MMLU, and GSM8K before every release.

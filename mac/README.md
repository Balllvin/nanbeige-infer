# Mac Inference (`Apple M5 Pro`, `<= 35 GB` Cap)

Baseline: `nanbeige_mlx_server.py` (Python MLX, fused QKV + fused GateUp, `q4_k_m` weights + 4-bit `g32` KV across 44 looped layers, `43.9 tok/s` `C=1`, `245.3 tok/s` `B=32`, `2.56 GB` weights, `2.68 GB` RSS).

Reference native C/C++/Objective-C++/Metal 4 repos by Balllvin:
- `https://github.com/Balllvin/inkling-mac` (3-pass looped transformer, single-command-buffer `decode_runner.mm`, Metal 4 NAX `flash_attn_nax.mm`, GPU `mtp_draft_runner.mm`)
- `https://github.com/Balllvin/qwen4-mac` (Splash Metal 4 C/C++/Obj-C++/MSL engine, native `NVFP4` KV cache, `DFlash2` speculative decoding, `16`-lane batching, runtime `--lora-adapter`)

Cached models on `mac`:
- Target weights: `balllvin/Nanbeige4.3-3B-Abliterated-Arete-QAD` (HF cache)
- DFlash2 drafter: `~/models/nanbeige4.3-3b/Nanbeige4.3-3B-Dflash2-Q8_0.gguf` (888 MB)

Hard constraints:
- Stay strictly `<= 35 GB` total engine memory (zero swap).
- Never touch or restart `:8097` (Qwen4 Splash) or `:8199` (LFM3).

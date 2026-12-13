# PC Inference (`AMD Radeon RX 580 8 GB`, Polaris10 `gfx803`, Arch Linux)

Baseline: `serve_rx580.sh` (`llama.cpp` commit `0528f5a` Vulkan, `QAD-Q4_K_M` + `q4_0` KV):
- `C=1`: `35.59 tok/s` (`tg64`), `246.28 tok/s` (`pp512`)
- `C=4`: `69.2 tok/s` agg
- `1x64K` / `2x32K` / `4x16K`: `~6.0 GiB / 8.0 GiB` VRAM (`~2.0 GiB` headroom)
- `1x80K`: `6.71 GiB / 8.0 GiB` VRAM

Target weights on `serv1` / HF:
- `https://huggingface.co/balllvin/Nanbeige4.3-3B-Abliterated-Arete-QAD` (`gguf/Nanbeige4.3-3B-Abliterated-Arete-QAD-Q4_K_M.gguf`, 2.39 GiB)
- Local `serv1` path: `/home/balllvin/models/nanbeige4.3-3b/gguf/qad/Nanbeige4.3-3B-Abliterated-Arete-QAD-Q4_K_M.gguf`

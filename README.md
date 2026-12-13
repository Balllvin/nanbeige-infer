# nanbeige-infer

High-speed local inference engines and benchmarks for [`balllvin/Nanbeige4.3-3B-Abliterated-Arete-QAD`](https://huggingface.co/balllvin/Nanbeige4.3-3B-Abliterated-Arete-QAD) (looped 2x22 = 44 logical layers, 4.17B params, 4-bit `Q4_K_M` weights + 4-bit KV cache).

See [`PLAN.md`](PLAN.md) for the full optimization targets, exact 64K/80K/256K KV memory math, and Phase 4 model + harness co-design roadmap.

## Targets

| Directory | Hardware | Memory Cap | Current Baseline | Goal |
|---|---|---|---|---|
| [`pc/`](pc/) | AMD Radeon RX 580 (8 GB GDDR5, Polaris10 `gfx803`, Arch Linux) | 8 GB VRAM (fit `1x64K`, `2x32K`, `4x16K`, `8x8K`) | `35.6 tok/s` (`C=1`), `69.2 tok/s` (`C=4`), `246.3 tok/s` (`pp512`) via `llama.cpp` Vulkan | Maximize C/C++/Vulkan/ROCm/OpenCL/assembly throughput across `C=1..8` and `32K/64K` contexts with zero accuracy loss |
| [`mac/`](mac/) | Apple M5 Pro (64 GB unified RAM, 20-core Metal 4 GPU w/ NAX) | `<= 35 GB` RAM (leave `:8097` and `:8199` untouched) | `43.9 tok/s` (`C=1`), `245.3 tok/s` (`B=32`), `376 tok/s` (`pp`) via Python MLX (`20.4 tok/s` in `llama.cpp` Metal) | Native C/C++/Objective-C++/Metal 4 NAX + DFlash2 engine targeting `100-200+ tok/s` (`C=1`) and `250-600+ tok/s` batched |

## Measured Context Fit (`pc1` RX 580 8 GB, `QAD-Q4_K_M` + `q4_0` KV)

| KV Pool | Slot Splits | Measured VRAM |
|---|---|---:|
| `32K` | `1x32K`, `2x16K`, `4x8K` | `4.50 GiB / 8.00 GiB` |
| `64K` | `1x64K`, `2x32K`, `4x16K`, `8x8K` | `5.92 GiB / 8.00 GiB` |
| `80K` | `1x80K`, `2x40K`, `4x20K` | `6.71 GiB / 8.00 GiB` |

## Quickstart

### PC (AMD RX 580 8 GB Vulkan)

```bash
# Default: 64K total KV pool split across 2x32K streams (change CTX/NP for 1x64K or 4x16K)
CTX=65536 NP=2 bash pc/serve_rx580.sh
```

### Mac (Apple M5 Pro)

```bash
python3 mac/nanbeige_mlx_server.py \
  --model balllvin/Nanbeige4.3-3B-Abliterated-Arete-QAD \
  --alias nanbeige4.3-3b-arete-qad-q4 \
  --quant-mode q4_k_m --kv-bits 4 --kv-group-size 32 \
  --host 0.0.0.0 --port 8200 --max-cache-gb 6 --wired-limit-gb 8
```

### Benchmark Any OpenAI-Compatible Endpoint

```bash
python3 benchmarks/bench_server.py --base-url http://127.0.0.1:8200 --model nanbeige4.3-3b-arete-qad-q4 --concurrencies 1,2,4,8
```

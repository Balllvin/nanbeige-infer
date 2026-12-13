#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
BUILD_DIR="$DIR/build"
mkdir -p "$BUILD_DIR"

CXX_FLAGS=(
  -std=c++20
  -O3
  -mcpu=native
  -Wall -Wextra -Wno-unused-parameter
  -fobjc-arc
  -I"$DIR/engine"
)

FRAMEWORKS=(
  -framework Foundation
  -framework Metal
)

echo "[build] Building test_kernels..."
clang++ "${CXX_FLAGS[@]}" \
  "$DIR/engine/gguf_loader.cpp" \
  "$DIR/engine/metal_context.mm" \
  "$DIR/engine/test_kernels.mm" \
  "${FRAMEWORKS[@]}" \
  -o "$BUILD_DIR/test_kernels"

echo "[build] Building nanbeige-bench..."
clang++ "${CXX_FLAGS[@]}" \
  "$DIR/engine/gguf_loader.cpp" \
  "$DIR/engine/metal_context.mm" \
  "$DIR/engine/kv_pool.cpp" \
  "$DIR/engine/dflash2.mm" \
  "$DIR/engine/lora.mm" \
  "$DIR/engine/engine.mm" \
  "$DIR/engine/cli_bench.mm" \
  "${FRAMEWORKS[@]}" \
  -o "$BUILD_DIR/nanbeige-bench"

echo "[build] Building libnanbeige_metal.dylib..."
clang++ "${CXX_FLAGS[@]}" -dynamiclib \
  -install_name "@rpath/libnanbeige_metal.dylib" \
  "$DIR/engine/gguf_loader.cpp" \
  "$DIR/engine/metal_context.mm" \
  "$DIR/engine/kv_pool.cpp" \
  "$DIR/engine/dflash2.mm" \
  "$DIR/engine/lora.mm" \
  "$DIR/engine/engine.mm" \
  "$DIR/engine/c_api.mm" \
  "${FRAMEWORKS[@]}" \
  -o "$BUILD_DIR/libnanbeige_metal.dylib"

echo "[build] Done: $BUILD_DIR/test_kernels, $BUILD_DIR/nanbeige-bench, $BUILD_DIR/libnanbeige_metal.dylib"

#!/usr/bin/env python3
"""Compile all .comp GLSL compute shaders -> SPIR-V -> embedded C++ header."""

import argparse
import os
import subprocess
import sys


def compile_one(comp_path: str, out_spv: str, glslc: str, spirv_opt: str) -> bytes:
    tmp_spv = out_spv + ".raw.spv"
    cmd = [glslc, "-O", "--target-env=vulkan1.2", "-fshader-stage=compute", comp_path, "-o", tmp_spv]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"glslc failed on {comp_path}:\n{res.stderr}\n{res.stdout}")
    if spirv_opt:
        opt_cmd = [spirv_opt, "-O", tmp_spv, "-o", out_spv]
        opt_res = subprocess.run(opt_cmd, capture_output=True, text=True)
        if opt_res.returncode == 0:
            os.remove(tmp_spv)
        else:
            os.replace(tmp_spv, out_spv)
    else:
        os.replace(tmp_spv, out_spv)
    with open(out_spv, "rb") as f:
        return f.read()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shader-dir", required=True)
    ap.add_argument("--build-dir", required=True)
    ap.add_argument("--out-header", required=True)
    ap.add_argument("--glslc", default="glslc")
    ap.add_argument("--spirv-opt", default="spirv-opt")
    args = ap.parse_args()

    os.makedirs(args.build_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.out_header), exist_ok=True)

    comps = sorted(f for f in os.listdir(args.shader_dir) if f.endswith(".comp"))
    if not comps:
        raise RuntimeError(f"No .comp files in {args.shader_dir}")

    entries = []
    lines = [
        "#pragma once",
        "#include <cstddef>",
        "#include <cstdint>",
        "#include <string_view>",
        "",
        "namespace nbvk::shaders {",
        "",
    ]

    for fname in comps:
        name = fname[:-5]
        cname = "spv_" + name.replace("-", "_")
        spv_path = os.path.join(args.build_dir, f"{name}.spv")
        data = compile_one(os.path.join(args.shader_dir, fname), spv_path, args.glslc, args.spirv_opt)
        if len(data) % 4 != 0:
            raise RuntimeError(f"Invalid SPIR-V size for {fname}: {len(data)}")
        words = [int.from_bytes(data[i:i+4], "little") for i in range(0, len(data), 4)]
        lines.append(f"inline constexpr uint32_t {cname}[] = {{")
        for i in range(0, len(words), 8):
            chunk = ", ".join(f"0x{w:08x}u" for w in words[i:i+8])
            lines.append(f"    {chunk},")
        lines.append("};")
        lines.append("")
        entries.append((name, cname, len(words)))

    lines.append("struct ShaderBlob { const char* name; const uint32_t* words; size_t word_count; };")
    lines.append("inline constexpr ShaderBlob kAllShaders[] = {")
    for name, cname, nwords in entries:
        lines.append(f'    {{"{name}", {cname}, {nwords}}},')
    lines.append("};")
    lines.append("inline const ShaderBlob* find_shader(std::string_view name) {")
    lines.append("    for (const auto& s : kAllShaders) { if (name == s.name) return &s; }")
    lines.append("    return nullptr;")
    lines.append("}")
    lines.append("} // namespace nbvk::shaders")

    new_text = "\n".join(lines) + "\n"
    if os.path.exists(args.out_header):
        with open(args.out_header, "r") as f:
            if f.read() == new_text:
                return
    with open(args.out_header, "w") as f:
        f.write(new_text)


if __name__ == "__main__":
    main()

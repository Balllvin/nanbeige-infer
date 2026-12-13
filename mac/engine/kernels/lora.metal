#pragma once
#include "abi.hpp"
#include <metal_stdlib>
using namespace metal;

// tmp[m, r] = sum_k x[m, k] * A[r, k]
// Grid: (rank, m_rows, 1), 256 threads/TG
kernel void nb_lora_a(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* A [[buffer(1)]],
    device float* tmp [[buffer(2)]],
    constant NbLoraParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    const uint r = tgid.x;
    const uint m = tgid.y;
    if (r >= p.rank || m >= p.m_rows) return;

    device const bfloat* xp = x + ulong(m) * p.in_dim;
    device const bfloat* ap = A + ulong(r) * p.in_dim;

    float sum = 0.0f;
    for (uint k = tid; k < p.in_dim; k += 256u) {
        sum += float(xp[k]) * float(ap[k]);
    }
    sum = simd_sum(sum);
    threadgroup float sg_sum[8];
    if (lane == 0u) sg_sum[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float tot = simd_sum((lane < 8u) ? sg_sum[lane] : 0.0f);
        if (lane == 0u) tmp[ulong(m) * p.rank + r] = tot;
    }
}

// out[m, out_offset + n] += scale * sum_r tmp[m, r] * B[n, r]
// Grid: (ceil(out_dim / 64), m_rows, 1), 64 threads/TG
kernel void nb_lora_b_add(
    device const float* tmp [[buffer(0)]],
    device const bfloat* B [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant NbLoraParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint n = tgid.x * 64u + tid;
    const uint m = tgid.y;
    if (n >= p.out_dim || m >= p.m_rows) return;

    device const float* tp = tmp + ulong(m) * p.rank;
    device const bfloat* bp = B + ulong(n) * p.rank;
    float acc = 0.0f;
    for (uint r = 0; r < p.rank; ++r) {
        acc += tp[r] * float(bp[r]);
    }
    const ulong idx = ulong(m) * p.out_stride + p.out_offset + n;
    out[idx] = bfloat(float(out[idx]) + p.scale * acc);
}

// out[i] = bfloat(nb_silu(float(gate[i])) * float(out[i]))
// Grid: (ceil(count / 256), 1, 1), 256 threads/TG
kernel void nb_swiglu_mul(
    device const bfloat* gate [[buffer(0)]],
    device bfloat* up_out [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint idx = tgid * 256u + tid;
    if (idx >= count) return;
    const float g = float(gate[idx]);
    const float u = float(up_out[idx]);
    const float sg = g / (1.0f + metal::precise::exp(-g));
    up_out[idx] = bfloat(sg * u);
}

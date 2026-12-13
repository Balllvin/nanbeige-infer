#pragma clang fp reassociate(off)
#include "quant_common.h"
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

constant constexpr uint kNaxColumns = 32u;
constant constexpr uint kNaxSimdgroups = 4u;
constant constexpr uint kNaxThreads = kNaxSimdgroups * 32u;
constant constexpr ushort kNaxFragRows = 16;
constant constexpr ushort kNaxStep = 16;
constant constexpr uint kNaxOutputs = kNaxFragRows * kNaxColumns / kNaxThreads; // 4 outputs per thread per fragment
constant constexpr uint kNaxWalk = 16u;

inline ushort2 nax_matrix_coord(ushort lane) {
    return ushort2(((lane >> 3) & 1) * 8 + (lane & 1) * 4, ((lane >> 4) & 1) * 4 + ((lane >> 1) & 3));
}

template <class F, ushort Fragments, class Fold>
inline void nax_matrix_sums(
    device const bfloat* x,
    uint input_size,
    device const uchar* w0,
    device const uchar* w1,
    device const uchar* meta,
    uint column0,
    uint g_begin,
    uint g_end,
    uint stride,
    ushort lane,
    Fold fold)
{
    constexpr auto desc = matmul2d_descriptor(
        kNaxFragRows, kNaxColumns, kNaxStep, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;

    device bfloat* rows = const_cast<device bfloat*>(x);
    const array<int, 2> strides{1, int(input_size)};
    const auto step = [&](uint input, ushort fi) __attribute__((always_inline)) {
        return tensor(rows + input + ulong(fi) * kNaxFragRows * input_size,
                      extents<int, kNaxStep, kNaxFragRows>(), strides);
    };

    auto first = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
    auto second = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
    auto slice0 = step(0, 0);
    auto s0 = op.template get_destination_cooperative_tensor<decltype(slice0), decltype(first), float>();
    auto s1 = op.template get_destination_cooperative_tensor<decltype(slice0), decltype(first), float>();
    auto s2 = op.template get_destination_cooperative_tensor<decltype(slice0), decltype(first), float>();
    auto s3 = op.template get_destination_cooperative_tensor<decltype(slice0), decltype(first), float>();

    const auto each = [&](auto fn) __attribute__((always_inline)) {
        fn(ushort(0), s0);
        if constexpr (Fragments > 1) fn(ushort(1), s1);
        if constexpr (Fragments > 2) fn(ushort(2), s2);
        if constexpr (Fragments > 3) fn(ushort(3), s3);
    };
    each([&](ushort, thread auto& sums) __attribute__((always_inline)) {
#pragma unroll
        for (ushort e = 0; e < sums.get_capacity(); ++e) sums[e] = 0.0f;
    });

    const ushort2 coord = nax_matrix_coord(lane);
    const ushort chunk = coord.x / 4;
    const uint groups = input_size / 32u;
    const uint units = groups / F::MetaGroups;
    const uint plane_tile = column0 / NB_QUANT_TILE_ROWS;
    const uint plane_row = (column0 % NB_QUANT_TILE_ROWS) + coord.y;
    device const uchar* c0 = w0 + (ulong(plane_tile) * groups * NB_QUANT_TILE_ROWS + plane_row) * F::P0;
    device const uchar* c1 = w1 + (ulong(plane_tile) * groups * NB_QUANT_TILE_ROWS + plane_row) * F::P1;
    device const uchar* cm = meta + (ulong(plane_tile) * units * NB_QUANT_TILE_ROWS + plane_row) * F::MetaBytes;

    typename F::Meta cached_m[4];
    for (uint g = g_begin; g < g_end; g += stride) {
        device const uchar* g0 = c0 + ulong(g) * NB_QUANT_TILE_ROWS * F::P0;
        device const uchar* g1 = c1 + ulong(g) * NB_QUANT_TILE_ROWS * F::P1;
        device const uchar* gm = cm + ulong(g / F::MetaGroups) * NB_QUANT_TILE_ROWS * F::MetaBytes;
        const bool reload_meta = (F::MetaGroups == 1) || (g == g_begin) || ((g / F::MetaGroups) != ((g - stride) / F::MetaGroups));
#pragma unroll
        for (ushort j = 0; j < 4; ++j) {
            const ulong row_off = 8ul * j;
            const typename F::Chunk q = F::loadChunk(g0 + row_off * F::P0, g1 + row_off * F::P1, chunk);
            if (reload_meta) cached_m[j] = F::loadMeta(gm + row_off * F::MetaBytes);
            const NbQuantCoef k = F::coef(cached_m[j], ushort(g % F::MetaGroups));
            half4 lo, hi;
            nb_dequant_chunk<F>(q, k, lo, hi);
#pragma unroll
            for (ushort i = 0; i < 4; ++i) {
                first[4 * j + i] = lo[i];
                second[4 * j + i] = hi[i];
            }
        }
        each([&](ushort fi, thread auto& sums) __attribute__((always_inline)) {
            auto a = step(g * 32u, fi);
            op.run(a, first, sums);
            auto b = step(g * 32u + kNaxStep, fi);
            op.run(b, second, sums);
        });
    }

    each([&](ushort fi, thread auto& sums) __attribute__((always_inline)) {
        fold(fi, [&](auto write) __attribute__((always_inline)) {
#pragma unroll
            for (ushort e = 0; e < 16; ++e) {
                write(uint(coord.y + 8 * ((e >> 2) & 1)), uint(coord.x + 16 * (e >> 3) + (e & 3)), float(sums[e]));
            }
        });
    });
}

template <ushort Fragments>
inline void nax_project_impl(
    device const bfloat* input,
    device const uchar* w0,
    device const uchar* w1,
    device const uchar* meta,
    device bfloat* output,
    device const bfloat* aux,
    device coherent(device) float* partials,
    device atomic_uint* counters,
    constant NbGemmNaxParams& p,
    uint tile,
    uint split,
    uint rows_group,
    ushort sg,
    ushort lane,
    threadgroup float (&parts)[kNaxSimdgroups][kNaxFragRows][kNaxColumns],
    threadgroup uint& arrival_tg)
{
    const uint tid = sg * 32u + lane;
    const uint K = p.cols;
    const uint groups = K / 32u;
    constexpr uint kGroupRows = Fragments * kNaxFragRows;
    const uint row0 = rows_group * kGroupRows;
    if (row0 >= p.m_rows) return;
    const uint live = min(p.m_rows - row0, kGroupRows);

    const uint begin = split * groups / p.splits;
    const uint end = (split + 1u) * groups / p.splits;
    const uint column0 = tile * kNaxColumns;
    const uint dst0 = p.out_offset + column0;

    const auto at = [&](uint row, uint col) -> ulong {
        return ulong(row) * p.out_stride + dst0 + col;
    };
    const auto part_at = [&](uint s, uint row, uint col) -> ulong {
        return (ulong(s) * p.m_rows + row) * p.out_stride + dst0 + col;
    };

    float own[Fragments][kNaxOutputs];
    nb_dispatch_format(p.fmt, [&](auto f) {
        typedef decltype(f) F;
        nax_matrix_sums<F, Fragments>(
            input + ulong(row0) * K, K, w0, w1, meta, column0, begin + sg, end, kNaxSimdgroups, lane,
            [&](ushort fi, auto elements) __attribute__((always_inline)) {
                const uint first = uint(fi) * kNaxFragRows;
                const uint rows = live > first ? min(live - first, uint(kNaxFragRows)) : 0u;
                if (fi > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
                elements([&](uint row, uint col, float v) __attribute__((always_inline)) {
                    if (row < rows) parts[sg][row][col] = v;
                });
                threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
                for (uint o = 0; o < kNaxOutputs; ++o) {
                    const uint index = tid + o * kNaxThreads;
                    const uint row = index / kNaxColumns;
                    const uint col = index % kNaxColumns;
                    const uint r = row0 + first + row;
                    if (row >= rows) continue;
                    float total = 0.0f;
                    for (uint s = 0; s < kNaxSimdgroups; ++s) total += parts[s][row][col];
                    own[fi][o] = total;
                    if (p.splits > 1) {
                        partials[part_at(split, r, col)] = total;
                    } else {
                        output[at(r, col)] = nb_apply_epilogue(p.epilogue, total, aux, at(r, col));
                    }
                }
            });
    });

    if (p.splits == 1) return;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device atomic_uint* counter = counters + rows_group * (p.out_stride / kNaxColumns) + dst0 / kNaxColumns;
    if (!nb_split_arrive_last(counter, p.splits, tid, &arrival_tg)) return;

#pragma unroll
    for (ushort fi = 0; fi < Fragments; ++fi) {
#pragma unroll
        for (uint o = 0; o < kNaxOutputs; ++o) {
            const uint index = tid + o * kNaxThreads;
            const uint row = index / kNaxColumns;
            const uint col = index % kNaxColumns;
            const uint r = row0 + uint(fi) * kNaxFragRows + row;
            if (r >= row0 + live) continue;
            float total = 0.0f;
            for (uint s = 0; s < p.splits; ++s) {
                total += (s == split) ? own[fi][o] : partials[part_at(s, r, col)];
            }
            output[at(r, col)] = nb_apply_epilogue(p.epilogue, total, aux, at(r, col));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) atomic_store_explicit(counter, 0u, memory_order_relaxed);
}

#define NB_NAX_KERNEL(Name, Frags)                                                               \
    kernel void Name(                                                                            \
        device const bfloat* input [[buffer(0)]],                                                \
        device const uchar* w0 [[buffer(1)]],                                                    \
        device const uchar* w1 [[buffer(2)]],                                                    \
        device const uchar* meta [[buffer(3)]],                                                  \
        device bfloat* output [[buffer(4)]],                                                     \
        device const bfloat* aux [[buffer(5)]],                                                  \
        device coherent(device) float* partials [[buffer(6)]],                                   \
        device atomic_uint* counters [[buffer(7)]],                                              \
        constant NbGemmNaxParams& p [[buffer(8)]],                                               \
        uint3 tgid [[threadgroup_position_in_grid]],                                             \
        ushort sg [[simdgroup_index_in_threadgroup]],                                            \
        ushort lane [[thread_index_in_simdgroup]])                                               \
    {                                                                                            \
        threadgroup float parts[kNaxSimdgroups][kNaxFragRows][kNaxColumns];                      \
        threadgroup uint arrival_tg;                                                             \
        nax_project_impl<Frags>(input, w0, w1, meta, output, aux, partials, counters, p,         \
                                tgid.x, tgid.y, tgid.z, sg, lane, parts, arrival_tg);            \
    }

NB_NAX_KERNEL(nb_gemm_nax_m16, 1)
NB_NAX_KERNEL(nb_gemm_nax_m32, 2)
NB_NAX_KERNEL(nb_gemm_nax_m64, 4)
#undef NB_NAX_KERNEL

// L2 column-walk prefill variant (splits == 1): grid = (kNaxWalk, ceil(col_tiles * row_tiles / kNaxWalk), 1)
// Walks kNaxWalk row-tiles along the same column tile to keep quantized weights hot in L2 cache!
kernel void nb_gemm_nax_prefill_m64(
    device const bfloat* input [[buffer(0)]],
    device const uchar* w0 [[buffer(1)]],
    device const uchar* w1 [[buffer(2)]],
    device const uchar* meta [[buffer(3)]],
    device bfloat* output [[buffer(4)]],
    device const bfloat* aux [[buffer(5)]],
    device coherent(device) float* partials [[buffer(6)]],
    device atomic_uint* counters [[buffer(7)]],
    constant NbGemmNaxParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    const uint at = tgid.y * kNaxWalk + tgid.x;
    const uint total = p.col_tiles * p.row_tiles;
    if (at >= total) return;
    // Block of kNaxWalk row-tiles across all col_tiles
    const uint block = at / (kNaxWalk * p.col_tiles);
    const uint height = min(kNaxWalk, p.row_tiles - block * kNaxWalk);
    const uint idx = at - block * kNaxWalk * p.col_tiles;
    const uint col_tile = idx / height;
    const uint row_group = block * kNaxWalk + (idx % height);

    threadgroup float parts[kNaxSimdgroups][kNaxFragRows][kNaxColumns];
    threadgroup uint arrival_tg;
    nax_project_impl<4>(input, w0, w1, meta, output, aux, partials, counters, p,
                        col_tile, 0, row_group, sg, lane, parts, arrival_tg);
}

// ============================================================================
// Fused NAX Gate + Up + SwiGLU (splits == 1, gate and up share fmt/N/K)
// Reads input tile ONCE into NAX A-fragments and accumulates both Gate & Up in lockstep,
// eliminating buf_ffn_gate_ global write/read and halving buf_norm_ reads.
// ============================================================================
template <class F, ushort Fragments>
inline void nax_gate_up_impl(
    device const bfloat* input,
    device const uchar* g_w0, device const uchar* g_w1, device const uchar* g_meta,
    device const uchar* u_w0, device const uchar* u_w1, device const uchar* u_meta,
    device bfloat* output,
    constant NbGemmNaxParams& p,
    uint col_tile,
    uint rows_group,
    ushort sg,
    ushort lane,
    threadgroup float (&parts)[kNaxSimdgroups][kNaxFragRows][kNaxColumns])
{
    const uint tid = sg * 32u + lane;
    const uint K = p.cols;
    const uint groups = K / 32u;
    constexpr uint kGroupRows = Fragments * kNaxFragRows;
    const uint row0 = rows_group * kGroupRows;
    if (row0 >= p.m_rows) return;
    const uint live = min(p.m_rows - row0, kGroupRows);

    constexpr auto desc = matmul2d_descriptor(
        kNaxFragRows, kNaxColumns, kNaxStep, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;

    device bfloat* rows = const_cast<device bfloat*>(input + ulong(row0) * K);
    const array<int, 2> strides{1, int(K)};
    const auto step = [&](uint inp_off, ushort fi) __attribute__((always_inline)) {
        return tensor(rows + inp_off + ulong(fi) * kNaxFragRows * K,
                      extents<int, kNaxStep, kNaxFragRows>(), strides);
    };

    auto first = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
    auto second = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
    auto slice0 = step(0, 0);
    auto gs0 = op.template get_destination_cooperative_tensor<decltype(slice0), decltype(first), float>();
    auto gs1 = op.template get_destination_cooperative_tensor<decltype(slice0), decltype(first), float>();
    auto gs2 = op.template get_destination_cooperative_tensor<decltype(slice0), decltype(first), float>();
    auto gs3 = op.template get_destination_cooperative_tensor<decltype(slice0), decltype(first), float>();
    auto us0 = op.template get_destination_cooperative_tensor<decltype(slice0), decltype(first), float>();
    auto us1 = op.template get_destination_cooperative_tensor<decltype(slice0), decltype(first), float>();
    auto us2 = op.template get_destination_cooperative_tensor<decltype(slice0), decltype(first), float>();
    auto us3 = op.template get_destination_cooperative_tensor<decltype(slice0), decltype(first), float>();

    const auto zero_s = [&](thread auto& s) __attribute__((always_inline)) {
#pragma unroll
        for (ushort e = 0; e < s.get_capacity(); ++e) s[e] = 0.0f;
    };
    zero_s(gs0); zero_s(us0);
    if constexpr (Fragments > 1) { zero_s(gs1); zero_s(us1); }
    if constexpr (Fragments > 2) { zero_s(gs2); zero_s(us2); }
    if constexpr (Fragments > 3) { zero_s(gs3); zero_s(us3); }

    const ushort2 coord = nax_matrix_coord(lane);
    const ushort chunk = coord.x / 4;
    const uint units = groups / F::MetaGroups;
    const uint column0 = col_tile * kNaxColumns;
    const uint plane_tile = column0 / NB_QUANT_TILE_ROWS;
    const uint plane_row = (column0 % NB_QUANT_TILE_ROWS) + coord.y;

    device const uchar* gc0 = g_w0 + (ulong(plane_tile) * groups * NB_QUANT_TILE_ROWS + plane_row) * F::P0;
    device const uchar* gc1 = g_w1 + (ulong(plane_tile) * groups * NB_QUANT_TILE_ROWS + plane_row) * F::P1;
    device const uchar* gcm = g_meta + (ulong(plane_tile) * units * NB_QUANT_TILE_ROWS + plane_row) * F::MetaBytes;
    device const uchar* uc0 = u_w0 + (ulong(plane_tile) * groups * NB_QUANT_TILE_ROWS + plane_row) * F::P0;
    device const uchar* uc1 = u_w1 + (ulong(plane_tile) * groups * NB_QUANT_TILE_ROWS + plane_row) * F::P1;
    device const uchar* ucm = u_meta + (ulong(plane_tile) * units * NB_QUANT_TILE_ROWS + plane_row) * F::MetaBytes;

    typename F::Meta g_cached[4], u_cached[4];
    for (uint g = sg; g < groups; g += kNaxSimdgroups) {
        const bool reload_meta = (F::MetaGroups == 1) || (g == uint(sg)) || ((g / F::MetaGroups) != ((g - kNaxSimdgroups) / F::MetaGroups));
        device const uchar* gg0 = gc0 + ulong(g) * NB_QUANT_TILE_ROWS * F::P0;
        device const uchar* gg1 = gc1 + ulong(g) * NB_QUANT_TILE_ROWS * F::P1;
        device const uchar* ggm = gcm + ulong(g / F::MetaGroups) * NB_QUANT_TILE_ROWS * F::MetaBytes;
        device const uchar* ug0 = uc0 + ulong(g) * NB_QUANT_TILE_ROWS * F::P0;
        device const uchar* ug1 = uc1 + ulong(g) * NB_QUANT_TILE_ROWS * F::P1;
        device const uchar* ugm = ucm + ulong(g / F::MetaGroups) * NB_QUANT_TILE_ROWS * F::MetaBytes;

        // 1. Accumulate Gate into gs*
#pragma unroll
        for (ushort j = 0; j < 4; ++j) {
            const ulong row_off = 8ul * j;
            const typename F::Chunk q = F::loadChunk(gg0 + row_off * F::P0, gg1 + row_off * F::P1, chunk);
            if (reload_meta) g_cached[j] = F::loadMeta(ggm + row_off * F::MetaBytes);
            const NbQuantCoef k = F::coef(g_cached[j], ushort(g % F::MetaGroups));
            half4 lo, hi;
            nb_dequant_chunk<F>(q, k, lo, hi);
#pragma unroll
            for (ushort i = 0; i < 4; ++i) {
                first[4 * j + i] = lo[i];
                second[4 * j + i] = hi[i];
            }
        }
        {
            auto a0 = step(g * 32u, 0); op.run(a0, first, gs0);
            auto b0 = step(g * 32u + kNaxStep, 0); op.run(b0, second, gs0);
            if constexpr (Fragments > 1) {
                auto a1 = step(g * 32u, 1); op.run(a1, first, gs1);
                auto b1 = step(g * 32u + kNaxStep, 1); op.run(b1, second, gs1);
            }
            if constexpr (Fragments > 2) {
                auto a2 = step(g * 32u, 2); op.run(a2, first, gs2);
                auto b2 = step(g * 32u + kNaxStep, 2); op.run(b2, second, gs2);
            }
            if constexpr (Fragments > 3) {
                auto a3 = step(g * 32u, 3); op.run(a3, first, gs3);
                auto b3 = step(g * 32u + kNaxStep, 3); op.run(b3, second, gs3);
            }
        }

        // 2. Accumulate Up into us* (input tile A stays hot in L1/cache!)
#pragma unroll
        for (ushort j = 0; j < 4; ++j) {
            const ulong row_off = 8ul * j;
            const typename F::Chunk q = F::loadChunk(ug0 + row_off * F::P0, ug1 + row_off * F::P1, chunk);
            if (reload_meta) u_cached[j] = F::loadMeta(ugm + row_off * F::MetaBytes);
            const NbQuantCoef k = F::coef(u_cached[j], ushort(g % F::MetaGroups));
            half4 lo, hi;
            nb_dequant_chunk<F>(q, k, lo, hi);
#pragma unroll
            for (ushort i = 0; i < 4; ++i) {
                first[4 * j + i] = lo[i];
                second[4 * j + i] = hi[i];
            }
        }
        {
            auto a0 = step(g * 32u, 0); op.run(a0, first, us0);
            auto b0 = step(g * 32u + kNaxStep, 0); op.run(b0, second, us0);
            if constexpr (Fragments > 1) {
                auto a1 = step(g * 32u, 1); op.run(a1, first, us1);
                auto b1 = step(g * 32u + kNaxStep, 1); op.run(b1, second, us1);
            }
            if constexpr (Fragments > 2) {
                auto a2 = step(g * 32u, 2); op.run(a2, first, us2);
                auto b2 = step(g * 32u + kNaxStep, 2); op.run(b2, second, us2);
            }
            if constexpr (Fragments > 3) {
                auto a3 = step(g * 32u, 3); op.run(a3, first, us3);
                auto b3 = step(g * 32u + kNaxStep, 3); op.run(b3, second, us3);
            }
        }
    }

    const uint dst0 = p.out_offset + column0;
    const auto reduce_frag = [&](ushort fi, thread auto& gs, thread auto& us) __attribute__((always_inline)) {
        const uint first_r = uint(fi) * kNaxFragRows;
        const uint rows_f = live > first_r ? min(live - first_r, uint(kNaxFragRows)) : 0u;
        if (rows_f == 0u) return;
        if (fi > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for (ushort e = 0; e < 16; ++e) {
            const uint row = uint(coord.y + 8 * ((e >> 2) & 1));
            const uint col = uint(coord.x + 16 * (e >> 3) + (e & 3));
            if (row < rows_f) parts[sg][row][col] = float(gs[e]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float g_vals[kNaxOutputs];
#pragma unroll
        for (uint o = 0; o < kNaxOutputs; ++o) {
            const uint index = tid + o * kNaxThreads;
            const uint row = index / kNaxColumns;
            const uint col = index % kNaxColumns;
            float total = 0.0f;
            if (row < rows_f) {
                for (uint s = 0; s < kNaxSimdgroups; ++s) total += parts[s][row][col];
            }
            g_vals[o] = total;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for (ushort e = 0; e < 16; ++e) {
            const uint row = uint(coord.y + 8 * ((e >> 2) & 1));
            const uint col = uint(coord.x + 16 * (e >> 3) + (e & 3));
            if (row < rows_f) parts[sg][row][col] = float(us[e]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for (uint o = 0; o < kNaxOutputs; ++o) {
            const uint index = tid + o * kNaxThreads;
            const uint row = index / kNaxColumns;
            const uint col = index % kNaxColumns;
            if (row >= rows_f) continue;
            float u_total = 0.0f;
            for (uint s = 0; s < kNaxSimdgroups; ++s) u_total += parts[s][row][col];
            const ulong out_idx = ulong(row0 + first_r + row) * p.out_stride + dst0 + col;
            output[out_idx] = bfloat(nb_silu(float(bfloat(g_vals[o]))) * float(bfloat(u_total)));
        }
    };

    reduce_frag(0, gs0, us0);
    if constexpr (Fragments > 1) reduce_frag(1, gs1, us1);
    if constexpr (Fragments > 2) reduce_frag(2, gs2, us2);
    if constexpr (Fragments > 3) reduce_frag(3, gs3, us3);
}

#define NB_NAX_GATE_UP_KERNEL(Name, Frags)                                                       \
    kernel void Name(                                                                            \
        device const bfloat* input [[buffer(0)]],                                                \
        device const uchar* g_w0 [[buffer(1)]],                                                  \
        device const uchar* g_w1 [[buffer(2)]],                                                  \
        device const uchar* g_meta [[buffer(3)]],                                                \
        device const uchar* u_w0 [[buffer(4)]],                                                  \
        device const uchar* u_w1 [[buffer(5)]],                                                  \
        device const uchar* u_meta [[buffer(6)]],                                                \
        device bfloat* output [[buffer(7)]],                                                     \
        constant NbGemmNaxParams& p [[buffer(8)]],                                               \
        uint3 tgid [[threadgroup_position_in_grid]],                                             \
        ushort sg [[simdgroup_index_in_threadgroup]],                                            \
        ushort lane [[thread_index_in_simdgroup]])                                               \
    {                                                                                            \
        threadgroup float parts[kNaxSimdgroups][kNaxFragRows][kNaxColumns];                      \
        nb_dispatch_format(p.fmt, [&](auto f) {                                                  \
            typedef decltype(f) F;                                                               \
            nax_gate_up_impl<F, Frags>(input, g_w0, g_w1, g_meta, u_w0, u_w1, u_meta,            \
                                       output, p, tgid.x, tgid.z, sg, lane, parts);              \
        });                                                                                      \
    }

NB_NAX_GATE_UP_KERNEL(nb_gemm_nax_gate_up_m16, 1)
NB_NAX_GATE_UP_KERNEL(nb_gemm_nax_gate_up_m32, 2)
NB_NAX_GATE_UP_KERNEL(nb_gemm_nax_gate_up_m64, 4)
#undef NB_NAX_GATE_UP_KERNEL

kernel void nb_gemm_nax_prefill_gate_up_m64(
    device const bfloat* input [[buffer(0)]],
    device const uchar* g_w0 [[buffer(1)]],
    device const uchar* g_w1 [[buffer(2)]],
    device const uchar* g_meta [[buffer(3)]],
    device const uchar* u_w0 [[buffer(4)]],
    device const uchar* u_w1 [[buffer(5)]],
    device const uchar* u_meta [[buffer(6)]],
    device bfloat* output [[buffer(7)]],
    constant NbGemmNaxParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    const uint at = tgid.y * kNaxWalk + tgid.x;
    const uint total = p.col_tiles * p.row_tiles;
    if (at >= total) return;
    const uint block = at / (kNaxWalk * p.col_tiles);
    const uint height = min(kNaxWalk, p.row_tiles - block * kNaxWalk);
    const uint idx = at - block * kNaxWalk * p.col_tiles;
    const uint col_tile = idx / height;
    const uint row_group = block * kNaxWalk + (idx % height);

    threadgroup float parts[kNaxSimdgroups][kNaxFragRows][kNaxColumns];
    nb_dispatch_format(p.fmt, [&](auto f) {
        typedef decltype(f) F;
        nax_gate_up_impl<F, 4>(input, g_w0, g_w1, g_meta, u_w0, u_w1, u_meta,
                               output, p, col_tile, row_group, sg, lane, parts);
    });
}

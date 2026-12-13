#pragma once
#include "abi.hpp"
#include <metal_stdlib>
using namespace metal;

// MDGG0001 interleaved 64-row plane layout (adapted from qwen4-mac, Apache-2.0):
//   plane0: [N / 64][G][64][P0]   (G = K / 32)
//   plane1: [N / 64][G][64][P1]   (unused for Q4_K, Q8_0)
//   meta:   [N / 64][G / MetaGroups][64][MetaBytes]
//
// Within a 32-element group, chunk c (0..3) holds elements 4c..4c+3 and 16+4c..16+4c+3:
//   pair 0: e = 4c, 4c+1
//   pair 1: e = 4c+2, 4c+3
//   pair 2: e = 16+4c, 16+4c+1
//   pair 3: e = 16+4c+2, 16+4c+3
// Element e maps to slot nb_quant_slot(e) = 8 * ((e >> 2) & 3) + 4 * (e >> 4) + (e & 3).

inline uint nb_quant_slot(uint e) {
    return 8u * ((e >> 2) & 3u) + 4u * (e >> 4) + (e & 3u);
}

inline ulong nb_quant_tile_index(uint row, uint block, uint blocks) {
    return (ulong(row / NB_QUANT_TILE_ROWS) * blocks + block) * NB_QUANT_TILE_ROWS + (row % NB_QUANT_TILE_ROWS);
}

inline uint4 nb_nibble_pairs(uint word) {
    return (uint4(word) >> uint4(0, 4, 8, 12)) & 0x000F000Fu;
}

inline uint nb_spread2(uint bits) {
    return (bits & 0x3333u) | ((bits & 0xCCCCu) << 14);
}

struct NbQuantCoef {
    float2 s;
    float2 m;
};

inline NbQuantCoef nb_k4_coef(uint4 hdr, ushort j) {
    uint sc, m;
    if (j < 4) {
        const uint sh = 8u * j;
        sc = (hdr.y >> sh) & 63u;
        m = (hdr.z >> sh) & 63u;
    } else {
        const uint sh = 8u * (j - 4), w = hdr.w >> sh;
        sc = (w & 0xFu) | (((hdr.y >> sh) >> 6) & 3u) << 4;
        m = ((w >> 4) & 0xFu) | (((hdr.z >> sh) >> 6) & 3u) << 4;
    }
    const half d = as_type<half>(ushort(hdr.x & 0xFFFFu));
    const half dmin = as_type<half>(ushort(hdr.x >> 16));
    return {float2(float(d) * float(sc)), float2(-float(dmin) * float(m))};
}

inline uint nb_scale_pair(packed_uint4 bytes, ushort j) {
    const uint word = j < 2 ? bytes.x : j < 4 ? bytes.y : j < 6 ? bytes.z : bytes.w;
    return word >> (16u * (j & 1u));
}

enum NbQuantKind : ushort { NbLinear, NbInt8 };

struct FmtQ4K {
    enum : uint { Id = NB_FMT_Q4K, P0 = 16, P1 = 0, MetaBytes = 16 };
    enum : ushort { MetaGroups = 8, Zero = 0, Group = 32 };
    static constexpr constant NbQuantKind Kind = NbLinear;
    struct Payload { uint4 a; };
    typedef uint Chunk;
    typedef uint4 Meta;
    static Payload load(device const uchar* p0, device const uchar*) { return {*((device const uint4*)p0)}; }
    static Meta loadMeta(device const uchar* m) { return *((device const uint4*)m); }
    static Chunk chunk(Payload w, ushort c) { return w.a[c]; }
    static Chunk loadChunk(device const uchar* p0, device const uchar*, ushort c) { return *((device const uint*)(p0 + 4 * c)); }
    static uint4 codes(Chunk q) { return nb_nibble_pairs(q); }
    static NbQuantCoef coef(Meta hdr, ushort j) { return nb_k4_coef(hdr, j); }
};

struct FmtQ6K {
    enum : uint { Id = NB_FMT_Q6K, P0 = 16, P1 = 8, MetaBytes = 20 };
    enum : ushort { MetaGroups = 8, Zero = 32, Group = 16 };
    static constexpr constant NbQuantKind Kind = NbLinear;
    struct Payload { uint4 a; uint2 b; };
    typedef uint2 Chunk;
    struct Meta { packed_uint4 sc; uint d; };
    static Payload load(device const uchar* p0, device const uchar* p1) {
        return {*((device const uint4*)p0), *((device const uint2*)p1)};
    }
    static Meta loadMeta(device const uchar* m) {
        Meta r;
        r.sc = *((device const packed_uint4*)m);
        r.d = *((device const uint*)(m + 16));
        return r;
    }
    static Chunk chunk(Payload w, ushort c) {
        return uint2(w.a[c], nb_spread2(w.b[c >> 1] >> (16 * (c & 1))));
    }
    static Chunk loadChunk(device const uchar* p0, device const uchar* p1, ushort c) {
        return uint2(*((device const uint*)(p0 + 4 * c)), nb_spread2(*((device const ushort*)(p1 + 2 * c))));
    }
    static uint4 codes(Chunk q) {
        return nb_nibble_pairs(q.x) | (((uint4(q.y) >> uint4(0, 4, 8, 12)) & 0x00030003u) << 4);
    }
    static NbQuantCoef coef(Meta mt, ushort j) {
        const float d = float(as_type<half>(ushort(mt.d & 0xFFFFu)));
        const uint pair = nb_scale_pair(mt.sc, j);
        return {float2(d * float(as_type<char>(uchar(pair & 0xFFu))), d * float(as_type<char>(uchar(pair >> 8)))), float2(0.0f)};
    }
};

struct FmtQ80 {
    enum : uint { Id = NB_FMT_Q80, P0 = 32, P1 = 0, MetaBytes = 2 };
    enum : ushort { MetaGroups = 1, Zero = 0, Group = 32 };
    static constexpr constant NbQuantKind Kind = NbInt8;
    struct Payload { uint4 a; uint4 b; };
    typedef uint2 Chunk;
    typedef ushort Meta;
    static Payload load(device const uchar* p0, device const uchar*) {
        return {*((device const uint4*)p0), *((device const uint4*)(p0 + 16))};
    }
    static Meta loadMeta(device const uchar* m) { return *((device const ushort*)m); }
    static Chunk chunk(Payload w, ushort c) {
        const uint4 h = c < 2 ? w.a : w.b;
        return (c & 1) ? h.zw : h.xy;
    }
    static Chunk loadChunk(device const uchar* p0, device const uchar*, ushort c) {
        return *((device const uint2*)(p0 + 8 * c));
    }
    static uint2 values(Chunk q) { return q; }
    static NbQuantCoef coef(Meta mt, ushort) { return {float2(float(as_type<half>(mt))), float2(0.0f)}; }
};

template <class F>
inline half2 nb_staged_linear(uint pair, float s, float m) {
    const float2 code = float2(as_type<half2>(pair | 0x64006400u) - half2(half(1024 + F::Zero)));
    if constexpr (F::Zero != 0) return half2(code * s);
    else return half2(fma(code, float2(s), float2(m)));
}

template <class F>
inline void nb_dequant_chunk(typename F::Chunk q, NbQuantCoef k, thread half4& lo, thread half4& hi) {
    if constexpr (F::Kind == NbLinear) {
        const uint4 p = F::codes(q);
        lo = half4(nb_staged_linear<F>(p.x, k.s.x, k.m.x), nb_staged_linear<F>(p.y, k.s.x, k.m.x));
        hi = half4(nb_staged_linear<F>(p.z, k.s.y, k.m.y), nb_staged_linear<F>(p.w, k.s.y, k.m.y));
    } else {
        const uint2 v = F::values(q);
        lo = half4(half4(as_type<char4>(v.x)) * half(k.s.x));
        hi = half4(half4(as_type<char4>(v.y)) * half(k.s.y));
    }
}

template <class F, class Sink>
inline void nb_dequant32_chunks(typename F::Payload w, typename F::Meta meta, ushort j, Sink sink) {
    const NbQuantCoef k = F::coef(meta, j);
#pragma unroll
    for (ushort c = 0; c < 4; ++c) {
        half4 lo, hi;
        nb_dequant_chunk<F>(F::chunk(w, c), k, lo, hi);
        sink(c, lo, hi);
    }
}

template <class Fn>
inline void nb_dispatch_format(uint fmt, Fn fn) {
    switch (fmt) {
        case NB_FMT_Q4K: fn(FmtQ4K{}); break;
        case NB_FMT_Q6K: fn(FmtQ6K{}); break;
        default:         fn(FmtQ80{}); break;
    }
}

inline float nb_silu(float x) {
    return x / (1.0f + metal::precise::exp(-x));
}

inline bfloat nb_apply_epilogue(uint epilogue, float v, device const bfloat* aux, ulong at) {
    if (epilogue == NB_EP_RESIDUAL) v += float(aux[at]);
    else if (epilogue == NB_EP_SILU_MUL) v = float(bfloat(v)) * nb_silu(float(aux[at]));
    return bfloat(v);
}

// ---------- KV cache codecs: q4_0 (block-32) and NVFP4 (block-16 E2M1 + E4M3) ----------

constant half2 kNbNvfp4PairX256[256] = {
    half2(0.0h, 0.0h), half2(128.0h, 0.0h), half2(256.0h, 0.0h), half2(384.0h, 0.0h),
    half2(512.0h, 0.0h), half2(768.0h, 0.0h), half2(1024.0h, 0.0h), half2(1536.0h, 0.0h),
    half2(-0.0h, 0.0h), half2(-128.0h, 0.0h), half2(-256.0h, 0.0h), half2(-384.0h, 0.0h),
    half2(-512.0h, 0.0h), half2(-768.0h, 0.0h), half2(-1024.0h, 0.0h), half2(-1536.0h, 0.0h),
    half2(0.0h, 128.0h), half2(128.0h, 128.0h), half2(256.0h, 128.0h), half2(384.0h, 128.0h),
    half2(512.0h, 128.0h), half2(768.0h, 128.0h), half2(1024.0h, 128.0h), half2(1536.0h, 128.0h),
    half2(-0.0h, 128.0h), half2(-128.0h, 128.0h), half2(-256.0h, 128.0h), half2(-384.0h, 128.0h),
    half2(-512.0h, 128.0h), half2(-768.0h, 128.0h), half2(-1024.0h, 128.0h), half2(-1536.0h, 128.0h),
    half2(0.0h, 256.0h), half2(128.0h, 256.0h), half2(256.0h, 256.0h), half2(384.0h, 256.0h),
    half2(512.0h, 256.0h), half2(768.0h, 256.0h), half2(1024.0h, 256.0h), half2(1536.0h, 256.0h),
    half2(-0.0h, 256.0h), half2(-128.0h, 256.0h), half2(-256.0h, 256.0h), half2(-384.0h, 256.0h),
    half2(-512.0h, 256.0h), half2(-768.0h, 256.0h), half2(-1024.0h, 256.0h), half2(-1536.0h, 256.0h),
    half2(0.0h, 384.0h), half2(128.0h, 384.0h), half2(256.0h, 384.0h), half2(384.0h, 384.0h),
    half2(512.0h, 384.0h), half2(768.0h, 384.0h), half2(1024.0h, 384.0h), half2(1536.0h, 384.0h),
    half2(-0.0h, 384.0h), half2(-128.0h, 384.0h), half2(-256.0h, 384.0h), half2(-384.0h, 384.0h),
    half2(-512.0h, 384.0h), half2(-768.0h, 384.0h), half2(-1024.0h, 384.0h), half2(-1536.0h, 384.0h),
    half2(0.0h, 512.0h), half2(128.0h, 512.0h), half2(256.0h, 512.0h), half2(384.0h, 512.0h),
    half2(512.0h, 512.0h), half2(768.0h, 512.0h), half2(1024.0h, 512.0h), half2(1536.0h, 512.0h),
    half2(-0.0h, 512.0h), half2(-128.0h, 512.0h), half2(-256.0h, 512.0h), half2(-384.0h, 512.0h),
    half2(-512.0h, 512.0h), half2(-768.0h, 512.0h), half2(-1024.0h, 512.0h), half2(-1536.0h, 512.0h),
    half2(0.0h, 768.0h), half2(128.0h, 768.0h), half2(256.0h, 768.0h), half2(384.0h, 768.0h),
    half2(512.0h, 768.0h), half2(768.0h, 768.0h), half2(1024.0h, 768.0h), half2(1536.0h, 768.0h),
    half2(-0.0h, 768.0h), half2(-128.0h, 768.0h), half2(-256.0h, 768.0h), half2(-384.0h, 768.0h),
    half2(-512.0h, 768.0h), half2(-768.0h, 768.0h), half2(-1024.0h, 768.0h), half2(-1536.0h, 768.0h),
    half2(0.0h, 1024.0h), half2(128.0h, 1024.0h), half2(256.0h, 1024.0h), half2(384.0h, 1024.0h),
    half2(512.0h, 1024.0h), half2(768.0h, 1024.0h), half2(1024.0h, 1024.0h), half2(1536.0h, 1024.0h),
    half2(-0.0h, 1024.0h), half2(-128.0h, 1024.0h), half2(-256.0h, 1024.0h), half2(-384.0h, 1024.0h),
    half2(-512.0h, 1024.0h), half2(-768.0h, 1024.0h), half2(-1024.0h, 1024.0h), half2(-1536.0h, 1024.0h),
    half2(0.0h, 1536.0h), half2(128.0h, 1536.0h), half2(256.0h, 1536.0h), half2(384.0h, 1536.0h),
    half2(512.0h, 1536.0h), half2(768.0h, 1536.0h), half2(1024.0h, 1536.0h), half2(1536.0h, 1536.0h),
    half2(-0.0h, 1536.0h), half2(-128.0h, 1536.0h), half2(-256.0h, 1536.0h), half2(-384.0h, 1536.0h),
    half2(-512.0h, 1536.0h), half2(-768.0h, 1536.0h), half2(-1024.0h, 1536.0h), half2(-1536.0h, 1536.0h),
    half2(0.0h, -0.0h), half2(128.0h, -0.0h), half2(256.0h, -0.0h), half2(384.0h, -0.0h),
    half2(512.0h, -0.0h), half2(768.0h, -0.0h), half2(1024.0h, -0.0h), half2(1536.0h, -0.0h),
    half2(-0.0h, -0.0h), half2(-128.0h, -0.0h), half2(-256.0h, -0.0h), half2(-384.0h, -0.0h),
    half2(-512.0h, -0.0h), half2(-768.0h, -0.0h), half2(-1024.0h, -0.0h), half2(-1536.0h, -0.0h),
    half2(0.0h, -128.0h), half2(128.0h, -128.0h), half2(256.0h, -128.0h), half2(384.0h, -128.0h),
    half2(512.0h, -128.0h), half2(768.0h, -128.0h), half2(1024.0h, -128.0h), half2(1536.0h, -128.0h),
    half2(-0.0h, -128.0h), half2(-128.0h, -128.0h), half2(-256.0h, -128.0h), half2(-384.0h, -128.0h),
    half2(-512.0h, -128.0h), half2(-768.0h, -128.0h), half2(-1024.0h, -128.0h), half2(-1536.0h, -128.0h),
    half2(0.0h, -256.0h), half2(128.0h, -256.0h), half2(256.0h, -256.0h), half2(384.0h, -256.0h),
    half2(512.0h, -256.0h), half2(768.0h, -256.0h), half2(1024.0h, -256.0h), half2(1536.0h, -256.0h),
    half2(-0.0h, -256.0h), half2(-128.0h, -256.0h), half2(-256.0h, -256.0h), half2(-384.0h, -256.0h),
    half2(-512.0h, -256.0h), half2(-768.0h, -256.0h), half2(-1024.0h, -256.0h), half2(-1536.0h, -256.0h),
    half2(0.0h, -384.0h), half2(128.0h, -384.0h), half2(256.0h, -384.0h), half2(384.0h, -384.0h),
    half2(512.0h, -384.0h), half2(768.0h, -384.0h), half2(1024.0h, -384.0h), half2(1536.0h, -384.0h),
    half2(-0.0h, -384.0h), half2(-128.0h, -384.0h), half2(-256.0h, -384.0h), half2(-384.0h, -384.0h),
    half2(-512.0h, -384.0h), half2(-768.0h, -384.0h), half2(-1024.0h, -384.0h), half2(-1536.0h, -384.0h),
    half2(0.0h, -512.0h), half2(128.0h, -512.0h), half2(256.0h, -512.0h), half2(384.0h, -512.0h),
    half2(512.0h, -512.0h), half2(768.0h, -512.0h), half2(1024.0h, -512.0h), half2(1536.0h, -512.0h),
    half2(-0.0h, -512.0h), half2(-128.0h, -512.0h), half2(-256.0h, -512.0h), half2(-384.0h, -512.0h),
    half2(-512.0h, -512.0h), half2(-768.0h, -512.0h), half2(-1024.0h, -512.0h), half2(-1536.0h, -512.0h),
    half2(0.0h, -768.0h), half2(128.0h, -768.0h), half2(256.0h, -768.0h), half2(384.0h, -768.0h),
    half2(512.0h, -768.0h), half2(768.0h, -768.0h), half2(1024.0h, -768.0h), half2(1536.0h, -768.0h),
    half2(-0.0h, -768.0h), half2(-128.0h, -768.0h), half2(-256.0h, -768.0h), half2(-384.0h, -768.0h),
    half2(-512.0h, -768.0h), half2(-768.0h, -768.0h), half2(-1024.0h, -768.0h), half2(-1536.0h, -768.0h),
    half2(0.0h, -1024.0h), half2(128.0h, -1024.0h), half2(256.0h, -1024.0h), half2(384.0h, -1024.0h),
    half2(512.0h, -1024.0h), half2(768.0h, -1024.0h), half2(1024.0h, -1024.0h), half2(1536.0h, -1024.0h),
    half2(-0.0h, -1024.0h), half2(-128.0h, -1024.0h), half2(-256.0h, -1024.0h), half2(-384.0h, -1024.0h),
    half2(-512.0h, -1024.0h), half2(-768.0h, -1024.0h), half2(-1024.0h, -1024.0h), half2(-1536.0h, -1024.0h),
    half2(0.0h, -1536.0h), half2(128.0h, -1536.0h), half2(256.0h, -1536.0h), half2(384.0h, -1536.0h),
    half2(512.0h, -1536.0h), half2(768.0h, -1536.0h), half2(1024.0h, -1536.0h), half2(1536.0h, -1536.0h),
    half2(-0.0h, -1536.0h), half2(-128.0h, -1536.0h), half2(-256.0h, -1536.0h), half2(-384.0h, -1536.0h),
    half2(-512.0h, -1536.0h), half2(-768.0h, -1536.0h), half2(-1024.0h, -1536.0h), half2(-1536.0h, -1536.0h)
};

inline half nb_e4m3_to_half_scaled(uchar b) {
    const half h = as_type<half>(ushort(((uint(b) & 0x7Fu) << 7) | ((uint(b) & 0x80u) << 8)));
    return (b & 0x7Fu) == 0x7Fu ? as_type<half>(ushort(0x7E00u)) : h;
}

inline float nb_e4m3_to_float(uchar b) {
    if ((b & 0x7Fu) == 0x7Fu) return as_type<float>(0x7FC00000u);
    const half h = as_type<half>(ushort(((uint(b) & 0x7Fu) << 7) | ((uint(b) & 0x80u) << 8)));
    return float(h) * 256.0f;
}

inline uchar nb_nvfp4_encode_scale(float amax) {
    if ((as_type<uint>(amax) & 0x7FFFFFFFu) >= 0x7F800000u) return uchar(0x7Fu);
    const float val = clamp(amax * (1.0f / 6.0f), 1.0f / 512.0f, 448.0f);
    if (val < (1.0f / 64.0f)) {
        return uchar(clamp(uint(rint(val * 512.0f)), 1u, 8u));
    }
    const uint u = as_type<uint>(val);
    uint exp = ((u >> 23) & 0xFFu) - 120u;
    const uint mant = u & 0x7FFFFFu;
    const uint lsb = (mant >> 20) & 1u;
    const uint rounded = mant + 0x7FFFFu + lsb;
    exp += (rounded >> 23);
    const uint m3 = (rounded >> 20) & 0x7u;
    return uchar(min((exp << 3) | m3, 0x7Eu));
}

inline uint nb_nvfp4_encode_nibble(float x, float s) {
    const float ax = abs(x);
    const uint code = uint(ax > 0.25f * s) + uint(ax >= 0.75f * s) +
                      uint(ax > 1.25f * s) + uint(ax >= 1.75f * s) +
                      uint(ax > 2.50f * s) + uint(ax >= 3.50f * s) +
                      uint(ax > 5.00f * s);
    const uint sign = (as_type<uint>(x) >> 31) & 1u;
    return code | (sign << 3);
}

// Decode 2 consecutive q4_0 elements (byte b: lo nibble = q0, hi nibble = q1) with half scale d
inline half2 nb_q40_decode_pair(uchar b, half d) {
    const float q0 = float(int(b & 0xFu) - 8);
    const float q1 = float(int(b >> 4) - 8);
    return half2(half(q0) * d, half(q1) * d);
}

inline bool nb_split_arrive_last(device atomic_uint* counter, uint splits, uint tid, threadgroup uint* arrival) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_none);
    if (tid == 0) {
        *arrival = atomic_fetch_add_explicit(counter, 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (*arrival != splits - 1u) return false;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    return true;
}

inline bool nb_split_arrive_last_simdgroup(device atomic_uint* counter, uint splits, uint lane) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    simdgroup_barrier(mem_flags::mem_none);
    uint arrival = 0;
    if (lane == 0) {
        arrival = atomic_fetch_add_explicit(counter, 1u, memory_order_relaxed);
    }
    if (simd_broadcast(arrival, 0) != splits - 1u) return false;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    return true;
}

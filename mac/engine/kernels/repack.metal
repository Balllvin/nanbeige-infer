#pragma clang fp reassociate(off)
#include "quant_common.h"

// Repack native GGUF tensor rows into MDGG0001 64-row interleaved planes.
// Grid: (groups_per_row, rows, 1) with 1 thread per (row, 32-elem group),
// or 1 threadgroup of 64 threads over 64 rows x 1 group for coalesced writes.
// Let's launch (groups_per_row, rows / 64, 1) with 64 threads (1 per row in tile)!
inline uint nb_bit_word(thread const uchar* slots, uint bits, uint w) {
    const uint per = 32u / bits;
    uint word = 0;
    for (uint i = 0; i < per; ++i) word |= uint(slots[w * per + i]) << (bits * i);
    return word;
}

inline void nb_store_bits(thread const uchar* slots, uint bits, device uchar* dst) {
    for (uint w = 0; w < bits; ++w) ((device uint*)dst)[w] = nb_bit_word(slots, bits, w);
}

inline void nb_store_pairs(thread const uchar* slots, device uchar* dst) {
    for (uint c = 0; c < 4; ++c) {
        uint word = 0;
        for (uint i = 0; i < 8; ++i) word |= uint(slots[8 * c + i]) << ((i & 1) * 16 + 4 * (i >> 1));
        ((device uint*)dst)[c] = word;
    }
}

inline uint nb_repack_nibble_pairs(uint x) {
    return (x & 0xFu) | ((x >> 12) & 0xF0u) | ((x << 8) & 0xF0000u) | ((x >> 4) & 0xF00000u);
}

kernel void nb_repack_gguf(
    device const uchar* src [[buffer(0)]],
    device uchar* plane0 [[buffer(1)]],
    device uchar* plane1 [[buffer(2)]],
    device uchar* meta_plane [[buffer(3)]],
    constant NbRepackParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint g = tgid.x;
    const uint n = tgid.y * NB_QUANT_TILE_ROWS + tid;
    const uint G = p.cols / 32u;
    if (g >= G || n >= p.rows) return;

    device const uchar* row = src + ulong(n) * p.row_bytes;

    if (p.fmt == NB_FMT_Q4K) {
        const uint b = g / 8u, j = g % 8u;
        device const uchar* blk = row + ulong(b) * 144u;
        device const uint* qs = (device const uint*)(blk + 16u + (j / 2u) * 32u);
        uint4 pairs;
        for (uint c = 0; c < 4; ++c) {
            pairs[c] = nb_repack_nibble_pairs((qs[c] >> (4u * (j % 2u))) & 0x0F0F0F0Fu) |
                       (nb_repack_nibble_pairs((qs[4 + c] >> (4u * (j % 2u))) & 0x0F0F0F0Fu) << 8);
        }
        device uchar* out0 = plane0 + nb_quant_tile_index(n, g, G) * 16u;
        *(device uint4*)out0 = pairs;
        if (j == 0) {
            device uchar* meta = meta_plane + nb_quant_tile_index(n, b, G / 8u) * 16u;
            device const uint* head = (device const uint*)blk;
            *(device uint4*)meta = uint4(head[0], head[1], head[2], head[3]);
        }
    } else if (p.fmt == NB_FMT_Q6K) {
        const uint b = g / 8u, j = g % 8u;
        const uint hb = j / 4u, quarter = j % 4u;
        device const uchar* blk = row + ulong(b) * 210u;
        uchar lo[32], hi[32];
        for (uint e = 0; e < 32u; ++e) {
            const uint sl = nb_quant_slot(e);
            lo[sl] = (blk[64u * hb + 32u * (quarter & 1u) + e] >> (4u * (quarter >> 1u))) & 15u;
            hi[sl] = (blk[128u + 32u * hb + e] >> (2u * quarter)) & 3u;
        }
        device uchar* out0 = plane0 + nb_quant_tile_index(n, g, G) * 16u;
        device uchar* out1 = plane1 + nb_quant_tile_index(n, g, G) * 8u;
        nb_store_pairs(lo, out0);
        nb_store_bits(hi, 2u, out1);
        if (j == 0) {
            device uchar* meta = meta_plane + nb_quant_tile_index(n, b, G / 8u) * 20u;
            for (uint i = 0; i < 16u; ++i) meta[i] = blk[192u + i];
            meta[16] = blk[208];
            meta[17] = blk[209];
            meta[18] = 0;
            meta[19] = 0;
        }
    } else if (p.fmt == NB_FMT_Q80) {
        device const uchar* blk = row + ulong(g) * 34u;
        uchar lo[32];
        for (uint e = 0; e < 32u; ++e) {
            lo[nb_quant_slot(e)] = blk[2u + e];
        }
        device uchar* out0 = plane0 + nb_quant_tile_index(n, g, G) * 32u;
        device uchar* meta = meta_plane + nb_quant_tile_index(n, g, G) * 2u;
        nb_store_bits(lo, 8u, out0);
        meta[0] = blk[0];
        meta[1] = blk[1];
    }
}

// Gather token embeddings directly from native Q4_K [vocab_size, dim] -> BF16 [n_tokens, dim]
// Grid: (dim / 256, n_tokens, 1), 64 threads per threadgroup (1 thread per 4 elements across 256-elem block)
kernel void nb_embed_gather_q4k(
    device const uchar* tok_embd [[buffer(0)]],
    device const int* token_ids [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant NbEmbedParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint tok_idx = tgid.y;
    const uint blk_idx = tgid.x;
    if (tok_idx >= p.n_tokens || blk_idx >= p.dim / 256u) return;

    const int token_id = token_ids[tok_idx];
    device const uchar* blk = tok_embd + ulong(token_id) * p.row_bytes + ulong(blk_idx) * 144u;
    const uint4 hdr = uint4(
        *(device const ushort*)(blk) | (uint(*(device const ushort*)(blk + 2)) << 16),
        *(device const uint*)(blk + 4),
        *(device const uint*)(blk + 8),
        *(device const uint*)(blk + 12)
    );
    // 64 threads cover 256 elements = 4 elements per thread; group j = tid / 8 (0..7)
    const uint j = tid >> 3;
    const uint sub = tid & 7u; // 0..7 -> 4 elements: e = sub*4 .. sub*4+3 (Wait: Q4_K layout!)
    // In Q4_K native block: pair of groups (2*(j/2), 2*(j/2)+1) shares 32 bytes at qs + (j/2)*32.
    // Even group j%2==0 takes low nibbles, odd group j%2==1 takes high nibbles of those 32 bytes.
    const NbQuantCoef coef = nb_k4_coef(hdr, ushort(j));
    device const uchar* qs = blk + 16u + (j >> 1) * 32u + sub * 4u;
    const uint shift = (j & 1u) * 4u;
    device bfloat* dst = out + ulong(tok_idx) * p.dim + blk_idx * 256u + j * 32u + sub * 4u;
    for (uint i = 0; i < 4u; ++i) {
        const float q = float((qs[i] >> shift) & 0xFu);
        dst[i] = bfloat(fma(q, coef.s.x, coef.m.x));
    }
}

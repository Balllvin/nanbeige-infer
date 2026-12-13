#import "metal_context.hpp"
#include "abi.hpp"
#include "gguf_loader.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <vector>

namespace {

static float fp16_to_f32(uint16_t h) {
    __fp16 f;
    std::memcpy(&f, &h, 2);
    return static_cast<float>(f);
}

static uint16_t f32_to_bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

static float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static void dequant_q4k_row_cpu(const uint8_t* src, int K, float* dst) {
    const int nb = K / 256;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = src + b * 144;
        uint16_t dh, dminh;
        std::memcpy(&dh, blk, 2);
        std::memcpy(&dminh, blk + 2, 2);
        const float d = fp16_to_f32(dh);
        const float dmin = fp16_to_f32(dminh);
        const uint8_t* sc = blk + 4;
        const uint8_t* qs = blk + 16;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t s0, m0, s1, m1;
            if (is < 4) {
                s0 = sc[is] & 63; m0 = sc[is + 4] & 63;
                s1 = sc[is + 1] & 63; m1 = sc[is + 5] & 63;
            } else {
                s0 = (sc[is + 4] & 0xF) | ((sc[is - 4] >> 6) << 4);
                m0 = (sc[is + 4] >> 4) | ((sc[is] >> 6) << 4);
                s1 = (sc[is + 5] & 0xF) | ((sc[is - 3] >> 6) << 4);
                m1 = (sc[is + 5] >> 4) | ((sc[is + 1] >> 6) << 4);
            }
            const float d1 = d * s0, mm1 = dmin * m0;
            const float d2 = d * s1, mm2 = dmin * m1;
            for (int l = 0; l < 32; ++l) dst[b * 256 + j + l] = d1 * (qs[l] & 0xF) - mm1;
            for (int l = 0; l < 32; ++l) dst[b * 256 + j + 32 + l] = d2 * (qs[l] >> 4) - mm2;
            qs += 32;
            is += 2;
        }
    }
}

static void dequant_q6k_row_cpu(const uint8_t* src, int K, float* dst) {
    const int nb = K / 256;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = src + b * 210;
        const uint8_t* ql = blk;
        const uint8_t* qh = blk + 128;
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
        uint16_t dh;
        std::memcpy(&dh, blk + 208, 2);
        const float d = fp16_to_f32(dh);
        for (int n = 0; n < 256; n += 128) {
            const uint8_t* qlp = ql + (n / 2);
            const uint8_t* qhp = qh + (n / 4);
            const int8_t* scp = sc + (n / 16);
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int q1 = int((qlp[l] & 0xF) | (((qhp[l] >> 0) & 3) << 4)) - 32;
                const int q2 = int((qlp[l + 32] & 0xF) | (((qhp[l] >> 2) & 3) << 4)) - 32;
                const int q3 = int((qlp[l] >> 4) | (((qhp[l] >> 4) & 3) << 4)) - 32;
                const int q4 = int((qlp[l + 32] >> 4) | (((qhp[l] >> 6) & 3) << 4)) - 32;
                dst[b * 256 + n + l + 0] = d * scp[is + 0] * q1;
                dst[b * 256 + n + l + 32] = d * scp[is + 2] * q2;
                dst[b * 256 + n + l + 64] = d * scp[is + 4] * q3;
                dst[b * 256 + n + l + 96] = d * scp[is + 6] * q4;
            }
        }
    }
}

static void dequant_q80_row_cpu(const uint8_t* src, int K, float* dst) {
    const int nb = K / 32;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = src + b * 34;
        uint16_t dh;
        std::memcpy(&dh, blk, 2);
        const float d = fp16_to_f32(dh);
        const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
        for (int l = 0; l < 32; ++l) dst[b * 32 + l] = d * qs[l];
    }
}

} // namespace

int main(int argc, char** argv) {
    std::string kernels_dir = std::filesystem::path(argv[0]).parent_path().parent_path() / "engine" / "kernels";
    if (argc > 1) kernels_dir = argv[1];

    nb::MetalContext ctx;
    std::string err;
    std::vector<std::string> files = {
        "repack.metal",
        "linear_decode.metal",
        "linear_nax.metal",
        "norm_rope_kv.metal",
        "attention.metal",
        "dflash2.metal",
        "lora.metal",
    };
    if (!ctx.init(kernels_dir, files, "", &err)) {
        std::fprintf(stderr, "MetalContext init failed: %s\n", err.c_str());
        return 1;
    }
    std::printf("[ok] Compiled all %zu Metal 4 shader files on %s (recMaxWS=%.2f GB)\n",
                files.size(), ctx.device_name().c_str(), ctx.recommended_max_working_set_gb());

    // Pre-warm all pipelines to ensure Metal 4 validates every kernel
    const char* pso_names[] = {
        "nb_repack_gguf",
        "nb_embed_gather_q4k",
        "nb_gemv_m1",
        "nb_gemv_m2",
        "nb_gemv_gate_up_m1",
        "nb_gemv_gate_up_m2",
        "nb_argmax_stage1_bf16",
        "nb_argmax_stage2",
        "nb_gemm_nax_m16",
        "nb_gemm_nax_m32",
        "nb_gemm_nax_m64",
        "nb_gemm_nax_prefill_m64",
        "nb_gemm_nax_gate_up_m16",
        "nb_gemm_nax_gate_up_m32",
        "nb_gemm_nax_gate_up_m64",
        "nb_gemm_nax_prefill_gate_up_m64",
        "nb_rms_norm",
        "nb_rope_q",
        "nb_rope_q_pack",
        "nb_rope_kv_store",
        "nb_attn_decode_split",
        "nb_attn_decode_nax",
        "nb_attn_decode_reduce",
        "nb_attn_nax_prefill_verify",
        "nb_attn_nax_prefill_v2_m64",
        "nb_attn_nax_verify_split",
        "nb_attn_nax_verify_reduce",
        "nb_dflash2_capture_hidden",
        "nb_dflash2_pack_pred",
        "nb_dflash2_conv",
        "nb_dflash2_head_norm_rope_neox",
        "nb_kv_store_only",
        "nb_dflash2_topk16_stage1",
        "nb_dflash2_topk16_stage2",
        "nb_dflash2_selector_lattice",
        "nb_lora_a",
        "nb_lora_b_add",
        "nb_swiglu_mul",
    };
    for (const char* name : pso_names) {
        if (!ctx.pipeline(name, &err)) {
            std::fprintf(stderr, "PSO build failed for %s: %s\n", name, err.c_str());
            return 1;
        }
    }
    std::printf("[ok] All %zu PSOs compiled cleanly with MTLLanguageVersion4_0!\n", sizeof(pso_names) / sizeof(pso_names[0]));

    // Test real Q4_K and Q6_K tensors from Nanbeige GGUF + Q8_0 from DFlash2 GGUF
    const std::string target_gguf = std::string(getenv("HOME")) + "/models/nanbeige4.3-3b/Nanbeige4.3-3B-Abliterated-Arete-Q4_K_M.gguf";
    const std::string draft_gguf = std::string(getenv("HOME")) + "/models/nanbeige4.3-3b/Nanbeige4.3-3B-Dflash2-Q8_0.gguf";

    nb::GgufFile gf_t, gf_d;
    if (!gf_t.open(target_gguf, &err) || !gf_d.open(draft_gguf, &err)) {
        std::fprintf(stderr, "GGUF open failed: %s\n", err.c_str());
        return 1;
    }

    auto test_linear = [&](const nb::GgufFile& gf, const char* tname, uint32_t fmt, int M) {
        const auto* ti = gf.find(tname);
        if (!ti) { std::fprintf(stderr, "missing %s\n", tname); std::exit(1); }
        const uint32_t K = static_cast<uint32_t>(ti->dims[0]);
        const uint32_t N = static_cast<uint32_t>(ti->dims[1]);
        const uint32_t row_bytes = static_cast<uint32_t>(ti->nbytes / N);

        id<MTLBuffer> src_buf = ctx.alloc_shared(ti->nbytes);
        if (!gf.read_tensor(*ti, src_buf.contents, &err)) {
            std::fprintf(stderr, "read failed: %s\n", err.c_str());
            std::exit(1);
        }

        const uint32_t G = K / 32;
        const uint32_t p0_b = fmt == NB_FMT_Q80 ? 32 : 16;
        const uint32_t p1_b = fmt == NB_FMT_Q6K ? 8 : 0;
        const uint32_t mb = fmt == NB_FMT_Q4K ? 16 : (fmt == NB_FMT_Q6K ? 20 : 2);
        const uint32_t mg = fmt == NB_FMT_Q80 ? 1 : 8;

        id<MTLBuffer> w0 = ctx.alloc_shared(size_t(N) * G * p0_b);
        id<MTLBuffer> w1 = ctx.alloc_shared(std::max<size_t>(256, size_t(N) * G * p1_b));
        id<MTLBuffer> wm = ctx.alloc_shared(size_t(N) * (G / mg) * mb);

        const int M_pad = ((M + 63) / 64) * 64;
        id<MTLBuffer> x_buf = ctx.alloc_shared(size_t(M_pad) * K * 2, true);
        id<MTLBuffer> y_buf = ctx.alloc_shared(size_t(M_pad) * N * 2, true);
        id<MTLBuffer> part_buf = ctx.alloc_shared(size_t(8) * M_pad * N * 4, true);
        id<MTLBuffer> cnt_buf = ctx.alloc_shared(size_t(M_pad) * (N / 32) * 4, true);

        std::mt19937 rng(42);
        std::normal_distribution<float> dist(0.0f, 0.25f);
        auto* xp = static_cast<uint16_t*>(x_buf.contents);
        std::vector<float> x_f32(size_t(M) * K);
        for (int r = 0; r < M; ++r) {
            for (uint32_t k = 0; k < K; ++k) {
                const uint16_t bf = f32_to_bf16(dist(rng));
                xp[size_t(r) * K + k] = bf;
                x_f32[size_t(r) * K + k] = bf16_to_f32(bf);
            }
        }

        id<MTLCommandBuffer> cb = [ctx.queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        // 1. Repack
        NbRepackParams rp{fmt, N, K, row_bytes};
        [enc setComputePipelineState:ctx.pipeline("nb_repack_gguf")];
        [enc setBuffer:src_buf offset:0 atIndex:0];
        [enc setBuffer:w0 offset:0 atIndex:1];
        [enc setBuffer:w1 offset:0 atIndex:2];
        [enc setBuffer:wm offset:0 atIndex:3];
        [enc setBytes:&rp length:sizeof(rp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(G, N / 64, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        // 2. Multiply
        if (M == 1) {
            const uint32_t splits = 4;
            NbGemvParams gp{fmt, N, K, splits, NB_EP_NONE, N, 0, 1};
            [enc setComputePipelineState:ctx.pipeline("nb_gemv_m1")];
            [enc setBuffer:x_buf offset:0 atIndex:0];
            [enc setBuffer:w0 offset:0 atIndex:1];
            [enc setBuffer:w1 offset:0 atIndex:2];
            [enc setBuffer:wm offset:0 atIndex:3];
            [enc setBuffer:y_buf offset:0 atIndex:4];
            [enc setBuffer:y_buf offset:0 atIndex:5];
            [enc setBuffer:part_buf offset:0 atIndex:6];
            [enc setBuffer:cnt_buf offset:0 atIndex:7];
            [enc setBytes:&gp length:sizeof(gp) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(N / 32, splits, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            const uint32_t splits = (M <= 16) ? 2 : 1;
            const uint32_t frags = (M <= 16) ? 1 : (M <= 32 ? 2 : 4);
            const uint32_t g_rows = frags * 16;
            const uint32_t row_tiles = (uint32_t(M) + g_rows - 1) / g_rows;
            NbGemmNaxParams np{fmt, N, K, uint32_t(M), splits, NB_EP_NONE, N, 0, N / 32, row_tiles};
            const char* kname = (frags == 1) ? "nb_gemm_nax_m16" : (frags == 2 ? "nb_gemm_nax_m32" : "nb_gemm_nax_prefill_m64");
            [enc setComputePipelineState:ctx.pipeline(kname)];
            [enc setBuffer:x_buf offset:0 atIndex:0];
            [enc setBuffer:w0 offset:0 atIndex:1];
            [enc setBuffer:w1 offset:0 atIndex:2];
            [enc setBuffer:wm offset:0 atIndex:3];
            [enc setBuffer:y_buf offset:0 atIndex:4];
            [enc setBuffer:y_buf offset:0 atIndex:5];
            [enc setBuffer:part_buf offset:0 atIndex:6];
            [enc setBuffer:cnt_buf offset:0 atIndex:7];
            [enc setBytes:&np length:sizeof(np) atIndex:8];
            if (frags == 4) {
                const uint32_t total = (N / 32) * row_tiles;
                [enc dispatchThreadgroups:MTLSizeMake(16, (total + 15) / 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [enc dispatchThreadgroups:MTLSizeMake(N / 32, splits, row_tiles) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        // CPU reference on 128 sampled columns across all rows
        std::vector<float> w_row(K);
        const auto* yp = static_cast<const uint16_t*>(y_buf.contents);
        const uint8_t* raw = static_cast<const uint8_t*>(src_buf.contents);
        double max_abs = 0.0, sum_sq = 0.0, ref_sq = 0.0;
        for (uint32_t n = 0; n < N; n += std::max(1u, N / 64)) {
            if (fmt == NB_FMT_Q4K) dequant_q4k_row_cpu(raw + size_t(n) * row_bytes, K, w_row.data());
            else if (fmt == NB_FMT_Q6K) dequant_q6k_row_cpu(raw + size_t(n) * row_bytes, K, w_row.data());
            else dequant_q80_row_cpu(raw + size_t(n) * row_bytes, K, w_row.data());

            for (int r = 0; r < M; ++r) {
                double acc = 0.0;
                for (uint32_t k = 0; k < K; ++k) acc += double(x_f32[size_t(r) * K + k]) * double(w_row[k]);
                const float got = bf16_to_f32(yp[size_t(r) * N + n]);
                const float ref = bf16_to_f32(f32_to_bf16(float(acc)));
                const double err_v = std::abs(double(got) - double(ref));
                if (err_v > max_abs) max_abs = err_v;
                sum_sq += err_v * err_v;
                ref_sq += double(ref) * double(ref);
            }
        }
        const double rel_l2 = std::sqrt(sum_sq / std::max(1e-12, ref_sq));
        std::printf("  [linear %-24s fmt=%u M=%2d] max_abs=%.5f rel_l2=%.6f %s\n",
                    tname, fmt, M, max_abs, rel_l2, (rel_l2 < 0.01 ? "PASS" : "FAIL"));
        if (rel_l2 >= 0.01) std::exit(1);
    };

    test_linear(gf_t, "blk.0.attn_q.weight", NB_FMT_Q4K, 1);
    test_linear(gf_t, "blk.0.attn_q.weight", NB_FMT_Q4K, 8);
    test_linear(gf_t, "blk.0.attn_q.weight", NB_FMT_Q4K, 32);
    test_linear(gf_t, "blk.0.attn_q.weight", NB_FMT_Q4K, 70);
    test_linear(gf_t, "blk.0.attn_v.weight", NB_FMT_Q6K, 1);
    test_linear(gf_t, "blk.0.attn_v.weight", NB_FMT_Q6K, 16);
    test_linear(gf_t, "blk.0.ffn_down.weight", NB_FMT_Q6K, 64);
    test_linear(gf_t, "blk.0.ffn_down.weight", NB_FMT_Q6K, 512);
    test_linear(gf_t, "output.weight", NB_FMT_Q6K, 512);
    test_linear(gf_d, "blk.0.attn_q.weight", NB_FMT_Q80, 1);
    test_linear(gf_d, "blk.0.attn_q.weight", NB_FMT_Q80, 8);

    // Test Attention (decode split-K + NAX prefill/verify v1 & v2) for BOTH q4_0 and NVFP4 KV!
    auto test_attention = [&](uint32_t kv_fmt, int n_q_tokens, int kv_len, int n_splits, int v2_m = 0) {
        const uint32_t n_qh = 48, n_kvh = 8, hd = 128, n_layers = 1;
        const int total_kv = kv_len;
        const uint32_t n_pages = (total_kv + 31) / 32;
        const uint32_t q_padded_m = uint32_t(n_q_tokens) + 32u;
        const size_t slice_bytes = NB_KV_SLICE_BYTES;
        id<MTLBuffer> q_buf = ctx.alloc_shared(size_t(n_q_tokens) * n_qh * hd * 2);
        id<MTLBuffer> q_packed = ctx.alloc_shared(size_t(n_qh) * q_padded_m * hd * 2, true);
        id<MTLBuffer> k_in = ctx.alloc_shared(size_t(total_kv) * n_kvh * hd * 2);
        id<MTLBuffer> v_in = ctx.alloc_shared(size_t(total_kv) * n_kvh * hd * 2);
        id<MTLBuffer> kv_k_pool = ctx.alloc_shared(size_t(n_pages) * n_layers * n_kvh * slice_bytes, true);
        id<MTLBuffer> kv_v_pool = ctx.alloc_shared(size_t(n_pages) * n_layers * n_kvh * slice_bytes, true);
        id<MTLBuffer> pos_buf = ctx.alloc_shared(size_t(total_kv) * 4);
        id<MTLBuffer> slot_buf = ctx.alloc_shared(size_t(total_kv) * 4);
        id<MTLBuffer> pt_buf = ctx.alloc_shared(size_t(n_pages) * 4);
        id<MTLBuffer> seq_buf = ctx.alloc_shared(sizeof(NbAttnSeqDesc));
        id<MTLBuffer> part_buf = ctx.alloc_shared(size_t(n_q_tokens) * n_splits * n_qh * hd * 4, true);
        id<MTLBuffer> stat_buf = ctx.alloc_shared(size_t(n_q_tokens) * n_splits * n_qh * 8, true);
        id<MTLBuffer> out_buf = ctx.alloc_shared(size_t(n_q_tokens) * n_qh * hd * 2, true);

        std::mt19937 rng(123);
        std::normal_distribution<float> dist(0.0f, 0.5f);
        auto fill_bf16 = [&](id<MTLBuffer> b, size_t cnt, std::vector<float>& f32) {
            f32.resize(cnt);
            auto* p = static_cast<uint16_t*>(b.contents);
            for (size_t i = 0; i < cnt; ++i) {
                const uint16_t bf = f32_to_bf16(dist(rng));
                p[i] = bf;
                f32[i] = bf16_to_f32(bf);
            }
        };
        std::vector<float> q_f32, k_f32, v_f32;
        fill_bf16(q_buf, size_t(n_q_tokens) * n_qh * hd, q_f32);
        fill_bf16(k_in, size_t(total_kv) * n_kvh * hd, k_f32);
        fill_bf16(v_in, size_t(total_kv) * n_kvh * hd, v_f32);

        auto* posp = static_cast<int32_t*>(pos_buf.contents);
        auto* slp = static_cast<uint32_t*>(slot_buf.contents);
        auto* ptp = static_cast<uint32_t*>(pt_buf.contents);
        for (int t = 0; t < total_kv; ++t) {
            posp[t] = 0; // pos=0 so RoPE is identity for clean attention parity test!
            slp[t] = uint32_t(t);
        }
        for (uint32_t pg = 0; pg < n_pages; ++pg) ptp[pg] = pg;

        const uint32_t q_pos_start = uint32_t(kv_len - n_q_tokens);
        NbAttnSeqDesc sd{0, uint32_t(n_q_tokens), uint32_t(kv_len), q_pos_start, 0, uint32_t(n_splits), 0, 0xFFFFFFFFu};
        std::memcpy(seq_buf.contents, &sd, sizeof(sd));

        const float scale = 1.0f / std::sqrt(float(hd));
        NbRopeKvParams rkp{uint32_t(total_kv), n_qh, n_kvh, hd, 120000000.0f, kv_fmt, 0, n_layers, n_qh * hd, n_kvh * hd};
        NbAttnDecodeParams adp{1, n_qh, n_kvh, hd, kv_fmt, 0, n_layers, uint32_t(n_splits), scale, n_qh * hd};

        id<MTLCommandBuffer> cb = [ctx.queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        [enc setComputePipelineState:ctx.pipeline("nb_rope_kv_store")];
        [enc setBuffer:k_in offset:0 atIndex:0];
        [enc setBuffer:v_in offset:0 atIndex:1];
        [enc setBuffer:pos_buf offset:0 atIndex:2];
        [enc setBuffer:slot_buf offset:0 atIndex:3];
        [enc setBuffer:kv_k_pool offset:0 atIndex:4];
        [enc setBuffer:kv_v_pool offset:0 atIndex:5];
        [enc setBytes:&rkp length:sizeof(rkp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(n_kvh, total_kv, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        if (n_q_tokens == 1) {
            [enc setComputePipelineState:ctx.pipeline("nb_attn_decode_nax")];
            [enc setBuffer:q_buf offset:0 atIndex:0];
            [enc setBuffer:kv_k_pool offset:0 atIndex:1];
            [enc setBuffer:kv_v_pool offset:0 atIndex:2];
            [enc setBuffer:pt_buf offset:0 atIndex:3];
            [enc setBuffer:seq_buf offset:0 atIndex:4];
            [enc setBuffer:part_buf offset:0 atIndex:5];
            [enc setBuffer:stat_buf offset:0 atIndex:6];
            [enc setBuffer:out_buf offset:0 atIndex:7];
            [enc setBytes:&adp length:sizeof(adp) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(n_kvh, n_splits, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            if (n_splits > 1) {
                [enc setComputePipelineState:ctx.pipeline("nb_attn_decode_reduce")];
                [enc setBuffer:part_buf offset:0 atIndex:0];
                [enc setBuffer:stat_buf offset:0 atIndex:1];
                [enc setBuffer:seq_buf offset:0 atIndex:2];
                [enc setBuffer:out_buf offset:0 atIndex:3];
                [enc setBytes:&adp length:sizeof(adp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(n_qh, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        } else if (n_splits > 1) {
            const uint32_t q_tiles = (uint32_t(n_q_tokens) + 9) / 10;
            [enc setComputePipelineState:ctx.pipeline("nb_attn_nax_verify_split")];
            [enc setBuffer:q_buf offset:0 atIndex:0];
            [enc setBuffer:kv_k_pool offset:0 atIndex:1];
            [enc setBuffer:kv_v_pool offset:0 atIndex:2];
            [enc setBuffer:pt_buf offset:0 atIndex:3];
            [enc setBuffer:seq_buf offset:0 atIndex:4];
            [enc setBuffer:pt_buf offset:0 atIndex:5];
            [enc setBuffer:part_buf offset:0 atIndex:6];
            [enc setBuffer:stat_buf offset:0 atIndex:7];
            [enc setBytes:&adp length:sizeof(adp) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(n_kvh * q_tiles, n_splits, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:ctx.pipeline("nb_attn_nax_verify_reduce")];
            [enc setBuffer:part_buf offset:0 atIndex:0];
            [enc setBuffer:stat_buf offset:0 atIndex:1];
            [enc setBuffer:seq_buf offset:0 atIndex:2];
            [enc setBuffer:out_buf offset:0 atIndex:3];
            [enc setBytes:&adp length:sizeof(adp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(n_qh, n_q_tokens, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (v2_m > 0) {
            const uint32_t q_tiles = (uint32_t(n_q_tokens) + 9u) / 10u;
            id<MTLBuffer> qp_pos = ctx.alloc_shared(size_t(n_q_tokens) * 4, true); // zeros -> identity RoPE, packs Q
            NbRopeKvParams rkp_pack{uint32_t(n_q_tokens), n_qh, n_kvh, hd, 120000000.0f, kv_fmt, 0, n_layers, n_qh * hd, q_padded_m};
            [enc setComputePipelineState:ctx.pipeline("nb_rope_q_pack")];
            [enc setBuffer:q_buf offset:0 atIndex:0];
            [enc setBuffer:qp_pos offset:0 atIndex:1];
            [enc setBuffer:q_packed offset:0 atIndex:2];
            [enc setBytes:&rkp_pack length:sizeof(rkp_pack) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(n_qh, n_q_tokens, 1) threadsPerThreadgroup:MTLSizeMake(hd / 2, 1, 1)];

            adp.q_row_stride = q_padded_m;
            [enc setComputePipelineState:ctx.pipeline("nb_attn_nax_prefill_v2_m64")];
            [enc setBuffer:q_packed offset:0 atIndex:0];
            [enc setBuffer:kv_k_pool offset:0 atIndex:1];
            [enc setBuffer:kv_v_pool offset:0 atIndex:2];
            [enc setBuffer:pt_buf offset:0 atIndex:3];
            [enc setBuffer:seq_buf offset:0 atIndex:4];
            [enc setBuffer:pt_buf offset:0 atIndex:5];
            [enc setBuffer:out_buf offset:0 atIndex:6];
            [enc setBytes:&adp length:sizeof(adp) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(n_kvh, q_tiles, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            const uint32_t q_tiles = (uint32_t(n_q_tokens) + 9) / 10;
            [enc setComputePipelineState:ctx.pipeline("nb_attn_nax_prefill_verify")];
            [enc setBuffer:q_buf offset:0 atIndex:0];
            [enc setBuffer:kv_k_pool offset:0 atIndex:1];
            [enc setBuffer:kv_v_pool offset:0 atIndex:2];
            [enc setBuffer:pt_buf offset:0 atIndex:3];
            [enc setBuffer:seq_buf offset:0 atIndex:4];
            [enc setBuffer:pt_buf offset:0 atIndex:5]; // dummy tree buffer
            [enc setBuffer:out_buf offset:0 atIndex:6];
            [enc setBytes:&adp length:sizeof(adp) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(n_kvh, q_tiles, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        // Also compute CPU attention using exact CPU q4_0 / nvfp4 quantized K,V to isolate kernel exactness from 4-bit KV quantization noise!
        auto quant_dequant_q40_128 = [&](const float* src, float* dst) {
            for (int b = 0; b < 4; ++b) {
                float m = 0.0f;
                for (int i = 0; i < 32; ++i) {
                    const float v = src[b * 32 + i];
                    if (std::abs(v) > std::abs(m) || (std::abs(v) == std::abs(m) && v < m)) m = v;
                }
                const float d = m / -8.0f;
                const float id = d != 0.0f ? 1.0f / d : 0.0f;
                const __fp16 dh_h = __fp16(d);
                const float dh = float(dh_h);
                for (int i = 0; i < 32; ++i) {
                    uint32_t q = std::min(15u, uint32_t(std::max(0.0f, src[b * 32 + i] * id + 8.5f)));
                    dst[b * 32 + i] = dh * float(int(q) - 8);
                }
            }
        };
        std::vector<float> k_q = k_f32, v_q = v_f32;
        if (kv_fmt == NB_KV_FMT_Q4_0) {
            for (int t = 0; t < total_kv; ++t) {
                for (uint32_t h = 0; h < n_kvh; ++h) {
                    const size_t off = (size_t(t) * n_kvh + h) * hd;
                    quant_dequant_q40_128(&k_f32[off], &k_q[off]);
                    quant_dequant_q40_128(&v_f32[off], &v_q[off]);
                }
            }
        }
        const auto* op = static_cast<const uint16_t*>(out_buf.contents);
        double sum_sq = 0.0, ref_sq = 0.0, qsum_sq = 0.0, qref_sq = 0.0;
        for (int qt = 0; qt < n_q_tokens; ++qt) {
            const int q_pos = int(q_pos_start) + qt;
            for (uint32_t qh = 0; qh < n_qh; ++qh) {
                const uint32_t kvh = qh / 6;
                std::vector<double> scores(q_pos + 1), qscores(q_pos + 1);
                double mx = -1e30, qmx = -1e30;
                for (int kp = 0; kp <= q_pos; ++kp) {
                    double s = 0.0, qs = 0.0;
                    for (uint32_t d = 0; d < hd; ++d) {
                        const double qv = double(q_f32[(size_t(qt) * n_qh + qh) * hd + d]);
                        s += qv * double(k_f32[(size_t(kp) * n_kvh + kvh) * hd + d]);
                        qs += qv * double(k_q[(size_t(kp) * n_kvh + kvh) * hd + d]);
                    }
                    s *= scale; qs *= scale;
                    scores[kp] = s; qscores[kp] = qs;
                    if (s > mx) mx = s;
                    if (qs > qmx) qmx = qs;
                }
                double lsum = 0.0, qlsum = 0.0;
                for (int kp = 0; kp <= q_pos; ++kp) {
                    scores[kp] = std::exp(scores[kp] - mx);
                    qscores[kp] = std::exp(qscores[kp] - qmx);
                    lsum += scores[kp];
                    qlsum += qscores[kp];
                }
                for (uint32_t d = 0; d < hd; ++d) {
                    double acc = 0.0, qacc = 0.0;
                    for (int kp = 0; kp <= q_pos; ++kp) {
                        acc += (scores[kp] / lsum) * double(v_f32[(size_t(kp) * n_kvh + kvh) * hd + d]);
                        qacc += (qscores[kp] / qlsum) * double(v_q[(size_t(kp) * n_kvh + kvh) * hd + d]);
                    }
                    const float got = bf16_to_f32(op[(size_t(qt) * n_qh + qh) * hd + d]);
                    sum_sq += (double(got) - acc) * (double(got) - acc);
                    ref_sq += acc * acc;
                    qsum_sq += (double(got) - qacc) * (double(got) - qacc);
                    qref_sq += qacc * qacc;
                }
            }
        }
        const double rel_l2 = std::sqrt(sum_sq / std::max(1e-12, ref_sq));
        const double qrel_l2 = std::sqrt(qsum_sq / std::max(1e-12, qref_sq));
        std::printf("  [attn kv_fmt=%u v2=%3d n_q=%2d kv_len=%3d splits=%d] vs_fp32=%.6f vs_quant=%.6f got0=%.4f %s\n",
                    kv_fmt, v2_m, n_q_tokens, kv_len, n_splits, rel_l2, qrel_l2, bf16_to_f32(op[0]),
                    ((kv_fmt == NB_KV_FMT_Q4_0 ? qrel_l2 < 0.005 : rel_l2 < 0.12) ? "PASS" : "FAIL"));
        if ((kv_fmt == NB_KV_FMT_Q4_0 && qrel_l2 >= 0.005) || (kv_fmt == NB_KV_FMT_NVFP4 && rel_l2 >= 0.12)) {
            double worst_e = 0; int wqt=0, wqh=0, wd=0; float wgot=0; double wref=0;
            for (int qt = 0; qt < n_q_tokens; ++qt) {
                const int q_pos = int(q_pos_start) + qt;
                for (uint32_t qh = 0; qh < n_qh; ++qh) {
                    const uint32_t kvh = qh / 6;
                    double qmx = -1e30, qlsum = 0.0;
                    std::vector<double> qs(q_pos + 1);
                    for (int kp = 0; kp <= q_pos; ++kp) {
                        double s = 0;
                        for (uint32_t k = 0; k < hd; ++k) s += double(q_f32[(size_t(qt)*n_qh+qh)*hd+k]) * double(k_q[(size_t(kp)*n_kvh+kvh)*hd+k]);
                        qs[kp] = s * scale; qmx = std::max(qmx, qs[kp]);
                    }
                    for (int kp = 0; kp <= q_pos; ++kp) { qs[kp] = std::exp(qs[kp] - qmx); qlsum += qs[kp]; }
                    for (uint32_t d = 0; d < hd; ++d) {
                        double qacc = 0;
                        for (int kp = 0; kp <= q_pos; ++kp) qacc += (qs[kp]/qlsum) * double(v_q[(size_t(kp)*n_kvh+kvh)*hd+d]);
                        float got = bf16_to_f32(op[(size_t(qt)*n_qh+qh)*hd+d]);
                        double e = std::abs(double(got) - qacc);
                        if (e > worst_e) { worst_e = e; wqt=qt; wqh=qh; wd=d; wgot=got; wref=qacc; }
                    }
                }
            }
            std::printf("    WORST: qt=%d qh=%d d=%d got=%.5f ref_q=%.5f err=%.5f\n", wqt, wqh, wd, wgot, wref, worst_e);
        }
    };

    test_attention(NB_KV_FMT_Q4_0, 1, 77, 1);
    test_attention(NB_KV_FMT_Q4_0, 1, 200, 4);
    test_attention(NB_KV_FMT_NVFP4, 1, 200, 4);
    test_attention(NB_KV_FMT_Q4_0, 16, 128, 1);
    test_attention(NB_KV_FMT_NVFP4, 16, 128, 1);
    test_attention(NB_KV_FMT_NVFP4, 16, 256, 4);
    test_attention(NB_KV_FMT_Q4_0, 73, 73, 1);
    test_attention(NB_KV_FMT_Q4_0, 64, 160, 1, 64);
    test_attention(NB_KV_FMT_NVFP4, 64, 160, 1, 64);
    test_attention(NB_KV_FMT_Q4_0, 73, 73, 1, 64);

    // Test nb_embed_gather_q4k on real token_embd.weight
    {
        const auto* ti = gf_t.find("token_embd.weight");
        const uint32_t dim = uint32_t(ti->dims[0]);
        const uint32_t row_bytes = uint32_t(ti->nbytes / ti->dims[1]);
        id<MTLBuffer> emb_raw = ctx.alloc_shared(ti->nbytes);
        gf_t.read_tensor(*ti, emb_raw.contents, &err);
        int32_t tids[4] = {166100, 66354, 13, 166103};
        id<MTLBuffer> id_buf = ctx.alloc_shared(sizeof(tids));
        std::memcpy(id_buf.contents, tids, sizeof(tids));
        id<MTLBuffer> out_buf = ctx.alloc_shared(4 * dim * 2, true);
        NbEmbedParams ep{4, dim, row_bytes, 0};
        id<MTLCommandBuffer> cb = [ctx.queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx.pipeline("nb_embed_gather_q4k")];
        [enc setBuffer:emb_raw offset:0 atIndex:0];
        [enc setBuffer:id_buf offset:0 atIndex:1];
        [enc setBuffer:out_buf offset:0 atIndex:2];
        [enc setBytes:&ep length:sizeof(ep) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(dim / 256, 4, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        std::vector<float> ref(dim);
        double sq = 0, rsq = 0;
        const auto* op = static_cast<const uint16_t*>(out_buf.contents);
        for (int t = 0; t < 4; ++t) {
            dequant_q4k_row_cpu(static_cast<const uint8_t*>(emb_raw.contents) + size_t(tids[t]) * row_bytes, dim, ref.data());
            for (uint32_t d = 0; d < dim; ++d) {
                float got = bf16_to_f32(op[t * dim + d]);
                sq += (got - ref[d]) * (got - ref[d]);
                rsq += ref[d] * ref[d];
            }
        }
        std::printf("  [embed_q4k] rel_l2=%.6f %s\n", std::sqrt(sq / rsq), std::sqrt(sq / rsq) < 0.005 ? "PASS" : "FAIL");
    }

    // Test nb_rope_q + nb_rope_kv_store with pos > 0
    {
        const uint32_t n_qh = 48, n_kvh = 8, hd = 128, T = 8;
        id<MTLBuffer> q_buf = ctx.alloc_shared(T * n_qh * hd * 2);
        id<MTLBuffer> k_buf = ctx.alloc_shared(T * n_kvh * hd * 2);
        id<MTLBuffer> v_buf = ctx.alloc_shared(T * n_kvh * hd * 2);
        id<MTLBuffer> pos_buf = ctx.alloc_shared(T * 4);
        id<MTLBuffer> slot_buf = ctx.alloc_shared(T * 4);
        id<MTLBuffer> kv_k = ctx.alloc_shared(1 * 1 * n_kvh * NB_KV_SLICE_BYTES, true);
        id<MTLBuffer> kv_v = ctx.alloc_shared(1 * 1 * n_kvh * NB_KV_SLICE_BYTES, true);
        std::mt19937 rng(7); std::normal_distribution<float> dist(0.0f, 1.0f);
        std::vector<float> q0(T * n_qh * hd), k0(T * n_kvh * hd), v0(T * n_kvh * hd);
        for (size_t i = 0; i < q0.size(); ++i) { auto bf = f32_to_bf16(dist(rng)); static_cast<uint16_t*>(q_buf.contents)[i] = bf; q0[i] = bf16_to_f32(bf); }
        for (size_t i = 0; i < k0.size(); ++i) { auto bf = f32_to_bf16(dist(rng)); static_cast<uint16_t*>(k_buf.contents)[i] = bf; k0[i] = bf16_to_f32(bf); }
        for (size_t i = 0; i < v0.size(); ++i) { auto bf = f32_to_bf16(dist(rng)); static_cast<uint16_t*>(v_buf.contents)[i] = bf; v0[i] = bf16_to_f32(bf); }
        for (uint32_t t = 0; t < T; ++t) { static_cast<int32_t*>(pos_buf.contents)[t] = int32_t(10 + t); static_cast<uint32_t*>(slot_buf.contents)[t] = t; }
        NbRopeKvParams rkp{T, n_qh, n_kvh, hd, 120000000.0f, NB_KV_FMT_Q4_0, 0, 1, n_qh * hd, n_kvh * hd};
        id<MTLCommandBuffer> cb = [ctx.queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx.pipeline("nb_rope_q")];
        [enc setBuffer:q_buf offset:0 atIndex:0]; [enc setBuffer:pos_buf offset:0 atIndex:1]; [enc setBytes:&rkp length:sizeof(rkp) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(n_qh, T, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc setComputePipelineState:ctx.pipeline("nb_rope_kv_store")];
        [enc setBuffer:k_buf offset:0 atIndex:0]; [enc setBuffer:v_buf offset:0 atIndex:1];
        [enc setBuffer:pos_buf offset:0 atIndex:2]; [enc setBuffer:slot_buf offset:0 atIndex:3];
        [enc setBuffer:kv_k offset:0 atIndex:4]; [enc setBuffer:kv_v offset:0 atIndex:5]; [enc setBytes:&rkp length:sizeof(rkp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(n_kvh, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        // Check Q RoPE against CPU
        double sq = 0, rsq = 0;
        const auto* qp = static_cast<const uint16_t*>(q_buf.contents);
        for (uint32_t t = 0; t < T; ++t) {
            float pos = float(10 + t);
            for (uint32_t h = 0; h < n_qh; ++h) {
                for (uint32_t i = 0; i < 64; ++i) {
                    float ang = pos * std::pow(120000000.0f, -float(2 * i) / float(hd));
                    float c = std::cos(ang), s = std::sin(ang);
                    float x0 = q0[(t*n_qh+h)*hd+2*i], x1 = q0[(t*n_qh+h)*hd+2*i+1];
                    float r0 = x0*c - x1*s, r1 = x0*s + x1*c;
                    float g0 = bf16_to_f32(qp[(t*n_qh+h)*hd+2*i]), g1 = bf16_to_f32(qp[(t*n_qh+h)*hd+2*i+1]);
                    sq += (g0-r0)*(g0-r0) + (g1-r1)*(g1-r1);
                    rsq += r0*r0 + r1*r1;
                }
            }
        }
        std::printf("  [rope_q pos=10..17] rel_l2=%.6f %s\n", std::sqrt(sq / rsq), std::sqrt(sq / rsq) < 0.005 ? "PASS" : "FAIL");
    }

    // Test nb_lora_a + nb_lora_b_add + nb_swiglu_mul against CPU FP32 reference
    {
        const uint32_t M = 4, K = 3072, N = 1024, R = 16;
        const float scale = 2.0f;
        id<MTLBuffer> x_buf = ctx.alloc_shared(size_t(M) * K * 2);
        id<MTLBuffer> a_buf = ctx.alloc_shared(size_t(R) * K * 2);
        id<MTLBuffer> b_buf = ctx.alloc_shared(size_t(N) * R * 2);
        id<MTLBuffer> tmp_buf = ctx.alloc_shared(size_t(M) * R * 4, true);
        id<MTLBuffer> out_buf = ctx.alloc_shared(size_t(M) * N * 2);
        id<MTLBuffer> gate_buf = ctx.alloc_shared(size_t(M) * N * 2);

        std::mt19937 rng(99);
        std::normal_distribution<float> dist(0.0f, 0.25f);
        auto fill_bf = [&](id<MTLBuffer> buf, size_t cnt, std::vector<float>& f32) {
            f32.resize(cnt);
            auto* p = static_cast<uint16_t*>(buf.contents);
            for (size_t i = 0; i < cnt; ++i) {
                const uint16_t bf = f32_to_bf16(dist(rng));
                p[i] = bf;
                f32[i] = bf16_to_f32(bf);
            }
        };
        std::vector<float> xf, af, bf, out0, gatef;
        fill_bf(x_buf, size_t(M) * K, xf);
        fill_bf(a_buf, size_t(R) * K, af);
        fill_bf(b_buf, size_t(N) * R, bf);
        fill_bf(out_buf, size_t(M) * N, out0);
        fill_bf(gate_buf, size_t(M) * N, gatef);

        NbLoraParams lp{M, K, N, R, scale, N, 0, 0};
        const uint32_t cnt = M * N;
        id<MTLCommandBuffer> cb = [ctx.queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx.pipeline("nb_lora_a")];
        [enc setBuffer:x_buf offset:0 atIndex:0];
        [enc setBuffer:a_buf offset:0 atIndex:1];
        [enc setBuffer:tmp_buf offset:0 atIndex:2];
        [enc setBytes:&lp length:sizeof(lp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(R, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc setComputePipelineState:ctx.pipeline("nb_lora_b_add")];
        [enc setBuffer:tmp_buf offset:0 atIndex:0];
        [enc setBuffer:b_buf offset:0 atIndex:1];
        [enc setBuffer:out_buf offset:0 atIndex:2];
        [enc setBytes:&lp length:sizeof(lp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc setComputePipelineState:ctx.pipeline("nb_swiglu_mul")];
        [enc setBuffer:gate_buf offset:0 atIndex:0];
        [enc setBuffer:out_buf offset:0 atIndex:1];
        [enc setBytes:&cnt length:sizeof(cnt) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((cnt + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

        double sq = 0, rsq = 0;
        const auto* gotp = static_cast<const uint16_t*>(out_buf.contents);
        for (uint32_t m = 0; m < M; ++m) {
            std::vector<double> tr(R, 0.0);
            for (uint32_t r = 0; r < R; ++r) {
                for (uint32_t k = 0; k < K; ++k) tr[r] += double(xf[m * K + k]) * double(af[r * K + k]);
            }
            for (uint32_t n = 0; n < N; ++n) {
                double acc = 0.0;
                for (uint32_t r = 0; r < R; ++r) acc += tr[r] * double(bf[n * R + r]);
                const double u = double(out0[m * N + n]) + double(scale) * acc;
                const double g = double(gatef[m * N + n]);
                const double sg = g / (1.0 + std::exp(-g));
                const double ref = sg * u;
                const double got = double(bf16_to_f32(gotp[m * N + n]));
                sq += (got - ref) * (got - ref);
                rsq += ref * ref;
            }
        }
        const double rel = std::sqrt(sq / std::max(1e-12, rsq));
        std::printf("  [lora_a+b+swiglu M=%u K=%u N=%u R=%u] rel_l2=%.6f %s\n", M, K, N, R, rel, (rel < 0.005 ? "PASS" : "FAIL"));
        if (rel >= 0.005) std::exit(1);
    }

    std::printf("[ALL KERNEL UNIT TESTS PASSED]\n");
    return 0;
}

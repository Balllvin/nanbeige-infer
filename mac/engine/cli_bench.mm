#import "engine.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

static std::vector<int32_t> parse_csv_i32(const std::string& s) {
    std::vector<int32_t> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(std::stoi(item));
    }
    return out;
}

static bool read_bin_i32(const std::string& path, std::vector<int32_t>& out) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return false;
    const size_t sz = static_cast<size_t>(ifs.tellg());
    ifs.seekg(0);
    out.resize(sz / sizeof(int32_t));
    return static_cast<bool>(ifs.read(reinterpret_cast<char*>(out.data()), sz));
}

} // namespace

int main(int argc, char** argv) {
    std::string model_path = std::string(getenv("HOME")) + "/models/nanbeige4.3-3b/Nanbeige4.3-3B-Abliterated-Arete-Q4_K_M.gguf";
    std::string draft_path = std::string(getenv("HOME")) + "/models/nanbeige4.3-3b/Nanbeige4.3-3B-Dflash2-Q8_0.gguf";
    std::string kernels_dir = (std::filesystem::path(argv[0]).parent_path().parent_path() / "engine" / "kernels").string();
    std::string kv_format = "nvfp4";
    std::string lora_dir;
    double kv_budget_gb = 16.0;
    bool enable_dflash2 = false;
    std::string gen_tokens_str;
    std::string ppl_bin;
    uint32_t max_tokens = 128;
    uint32_t ctx_len = 512;
    uint32_t chunks = 40;
    bool run_bench = false;
    bool profile = false;
    bool run_prefill_bench = false;
    bool run_long_bench = false;
    bool logit_check = false;
    std::string concurrencies_str = "1,2,4,8,16,32";
    uint32_t bench_prompt_len = 512;
    uint32_t max_long_ctx = 262144;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--draft" && i + 1 < argc) draft_path = argv[++i];
        else if (a == "--dflash2") enable_dflash2 = true;
        else if (a == "--kernels" && i + 1 < argc) kernels_dir = argv[++i];
        else if (a == "--kv-format" && i + 1 < argc) kv_format = argv[++i];
        else if (a == "--lora" && i + 1 < argc) lora_dir = argv[++i];
        else if (a == "--kv-budget-gb" && i + 1 < argc) kv_budget_gb = std::stod(argv[++i]);
        else if (a == "--generate" && i + 1 < argc) gen_tokens_str = argv[++i];
        else if (a == "--ppl" && i + 1 < argc) ppl_bin = argv[++i];
        else if (a == "--max-tokens" && i + 1 < argc) max_tokens = std::stoul(argv[++i]);
        else if (a == "--ctx" && i + 1 < argc) ctx_len = std::stoul(argv[++i]);
        else if (a == "--chunks" && i + 1 < argc) chunks = std::stoul(argv[++i]);
        else if (a == "--bench") run_bench = true;
        else if (a == "--profile") profile = true;
        else if (a == "--prefill-bench") run_prefill_bench = true;
        else if (a == "--long-bench") run_long_bench = true;
        else if (a == "--max-long-ctx" && i + 1 < argc) max_long_ctx = std::stoul(argv[++i]);
        else if (a == "--logit-check") logit_check = true;
        else if (a == "--concurrencies" && i + 1 < argc) concurrencies_str = argv[++i];
        else if (a == "--prompt-len" && i + 1 < argc) bench_prompt_len = std::stoul(argv[++i]);
    }

    NbEngineConfig cfg{};
    cfg.model_gguf = model_path.c_str();
    cfg.draft_gguf = enable_dflash2 ? draft_path.c_str() : nullptr;
    cfg.lora_dir = lora_dir.empty() ? nullptr : lora_dir.c_str();
    cfg.enable_dflash2 = enable_dflash2 ? 1 : 0;
    cfg.dflash2_max_batch = 4;
    cfg.kernels_dir = kernels_dir.c_str();
    cfg.kv_format = kv_format.c_str();
    cfg.kv_budget_gb = kv_budget_gb;
    cfg.max_slots = 64;

    nb::Engine eng;
    std::string err;
    const auto t_load0 = std::chrono::steady_clock::now();
    if (!eng.init(cfg, &err)) {
        std::fprintf(stderr, "Engine init failed: %s\n", err.c_str());
        return 1;
    }
    const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
    const NbEngineStats st = eng.get_stats();
    std::printf("[engine] loaded in %.2fs | dev=%s | weights=%.2f GB | kv_cap=%.2f GB (%u tok) | phys=%.2f GB | kv_fmt=%s\n",
                load_s, st.device_name, st.weights_gb, st.kv_cap_gb, st.max_tokens_capacity, st.phys_footprint_gb, kv_format.c_str());

    if (!gen_tokens_str.empty()) {
        const auto pids = parse_csv_i32(gen_tokens_str);
        if (logit_check && !pids.empty()) {
            const uint32_t V = eng.meta().vocab_size;
            std::vector<float> logits_pp(V), logits_seq(V);
            const int s1 = eng.alloc_slot();
            eng.prepare_prompt(s1, pids.data(), static_cast<uint32_t>(pids.size()));
            eng.ensure_kv_capacity(s1, static_cast<uint32_t>(pids.size()) + 1);
            std::vector<uint32_t> ds(pids.size());
            const auto& sl1 = eng.slot(s1);
            for (size_t i = 0; i < pids.size(); ++i) ds[i] = (sl1.pages[i / 32] << 5) | (i % 32);
            nb::StepItem item_pp{uint32_t(s1), pids.data(), uint32_t(pids.size()), 0, sl1.pages.data(), uint32_t((pids.size() + 31) / 32), uint32_t(pids.size()), ds.data()};
            eng.forward_batch({item_pp}, false, nullptr, logits_pp.data(), nullptr, &err);
            eng.free_slot(s1);

            const int s2 = eng.alloc_slot();
            eng.ensure_kv_capacity(s2, static_cast<uint32_t>(pids.size()) + 1);
            const auto& sl2 = eng.slot(s2);
            for (size_t pos = 0; pos < pids.size(); ++pos) {
                uint32_t d = (sl2.pages[pos / 32] << 5) | (pos % 32);
                nb::StepItem item_1{uint32_t(s2), &pids[pos], 1, uint32_t(pos), sl2.pages.data(), uint32_t((pos + 32) / 32), uint32_t(pos + 1), &d};
                eng.forward_batch({item_1}, false, nullptr, (pos + 1 == pids.size()) ? logits_seq.data() : nullptr, nullptr, &err);
            }
            eng.free_slot(s2);

            double sum_sq = 0, sum_diff = 0, max_abs = 0;
            for (uint32_t v = 0; v < V; ++v) {
                double d = std::abs(double(logits_pp[v]) - double(logits_seq[v]));
                if (d > max_abs) max_abs = d;
                sum_diff += d * d;
                sum_sq += double(logits_pp[v]) * double(logits_pp[v]);
            }
            auto top3 = [&](const std::vector<float>& l) {
                std::vector<std::pair<float, int>> ps;
                for (uint32_t v = 0; v < V; ++v) ps.push_back({l[v], int(v)});
                std::partial_sort(ps.begin(), ps.begin() + 3, ps.end(), [](auto& a, auto& b){ return a.first > b.first; });
                return ps;
            };
            auto tpp = top3(logits_pp), tsq = top3(logits_seq);
            std::printf("[logit_check M=%zu vs seq1] max_abs=%.4f rel_l2=%.6f | pp_top2=(%d:%.3f, %d:%.3f margin=%.4f) | seq1_top2=(%d:%.3f, %d:%.3f margin=%.4f)\n",
                        pids.size(), max_abs, std::sqrt(sum_diff / std::max(1e-9, sum_sq)),
                        tpp[0].second, tpp[0].first, tpp[1].second, tpp[1].first, tpp[0].first - tpp[1].first,
                        tsq[0].second, tsq[0].first, tsq[1].second, tsq[1].first, tsq[0].first - tsq[1].first);
        }
        std::vector<int32_t> out;
        double pp_s = 0, dec_s = 0, mean_acc = 1.0;
        nb::StageProfile prof{};
        if (!eng.generate_greedy(pids.data(), static_cast<uint32_t>(pids.size()), max_tokens, out, &pp_s, &dec_s, &prof, &err, &mean_acc)) {
            std::fprintf(stderr, "generate_greedy failed: %s\n", err.c_str());
            return 1;
        }
        std::printf("[gen] prompt=%zu (%.1f tok/s, %.1f ms) | gen=%zu (%.2f tok/s, %.1f ms, mean_acc=%.2f) | last_step gpu=%.2f ms wall=%.2f ms\n",
                    pids.size(), double(pids.size()) / std::max(1e-6, pp_s), pp_s * 1000.0,
                    out.size(), double(out.size()) / std::max(1e-6, dec_s), dec_s * 1000.0,
                    mean_acc, prof.total_gpu_ms, prof.total_wall_ms);
        std::printf("OUT_IDS:");
        for (size_t i = 0; i < out.size(); ++i) {
            std::printf("%s%d", (i ? "," : ""), out[i]);
        }
        std::printf("\n");
    }

    if (!ppl_bin.empty()) {
        std::vector<int32_t> toks;
        if (!read_bin_i32(ppl_bin, toks)) {
            std::fprintf(stderr, "failed to read %s\n", ppl_bin.c_str());
            return 1;
        }
        const size_t use_toks = std::min(toks.size(), size_t(chunks) * ctx_len);
        double ppl = 0, tok_s = 0;
        if (!eng.eval_ppl(toks.data(), use_toks, ctx_len, ppl, tok_s, &err)) {
            std::fprintf(stderr, "eval_ppl failed: %s\n", err.c_str());
            return 1;
        }
        std::printf("[ppl] kv_fmt=%s ctx=%u chunks=%zu ppl=%.4f speed=%.1f tok/s\n",
                    kv_format.c_str(), ctx_len, use_toks / ctx_len, ppl, tok_s);
    }

    if (run_bench) {
        const auto concs = parse_csv_i32(concurrencies_str);
        // Warmup
        {
            double pp, agg, ps, gms, pgb;
            eng.bench_batched(1, std::min(128u, bench_prompt_len), 16, pp, agg, ps, gms, pgb, &err);
        }

        for (int c : concs) {
            double pp = 0, agg = 0, ps = 0, gms = 0, pgb = 0, macc = 1.0;
            if (!eng.bench_batched(c, bench_prompt_len, max_tokens, pp, agg, ps, gms, pgb, &err, &macc)) {
                std::fprintf(stderr, "[C=%2d ctx=%u] FAILED: %s\n", c, bench_prompt_len, err.c_str());
                return 1;
            }
            std::printf("[C=%2d ctx=%6u] pp=%7.1f tok/s | agg_dec=%7.2f tok/s | per_stream=%6.2f tok/s | step_gpu=%.2f ms | acc=%.2f | phys=%.2f GB\n",
                        c, bench_prompt_len, pp, agg, ps, gms, macc, pgb);
            if (profile) {
                std::vector<int> pslots(c);
                std::vector<int32_t> ptoks(c, 100);
                for (int s = 0; s < c; ++s) {
                    pslots[s] = eng.alloc_slot();
                    eng.ensure_kv_capacity(pslots[s], bench_prompt_len + 2);
                    std::vector<int32_t> pr(bench_prompt_len, 100);
                    pr[0] = 60000 + s;
                    eng.prepare_prompt(pslots[s], pr.data(), bench_prompt_len);
                    int32_t nt = 0;
                    while (eng.slot(pslots[s]).kv_len < bench_prompt_len) {
                        eng.prefill_slot_chunk(pslots[s], 512, true, &nt, &err);
                    }
                    ptoks[s] = nt;
                }
                nb::StageProfile sp{};
                std::vector<int32_t> out_t;
                eng.set_profile_stages(true);
                eng.decode_slots_step(pslots, ptoks, out_t, &sp, &err);
                eng.set_profile_stages(false);
                for (int sid : pslots) eng.free_slot(sid);
                std::printf("  [prof C=%2d ctx=%u] sum_gpu=%.2fms | emb=%.2f norm=%.2f qkv=%.2f rope_kv=%.2f attn=%.2f o=%.2f ffn=%.2f lm=%.2f am=%0.2f\n",
                            c, bench_prompt_len, sp.total_gpu_ms, sp.embed_ms, sp.norm_ms, sp.qkv_ms,
                            sp.rope_kv_ms, sp.attn_ms, sp.o_proj_ms, sp.ffn_ms, sp.lm_head_ms, sp.argmax_ms);
            }
            std::fflush(stdout);
        }
    }

    if (run_prefill_bench) {
        {
            double pp, agg, ps, gms, pgb;
            eng.bench_batched(1, 512, 8, pp, agg, ps, gms, pgb, &err);
        }
        const uint32_t pplens[] = {4096, 16384, 32768};
        for (uint32_t pl : pplens) {
            if (bench_prompt_len > 512 && pl != bench_prompt_len) continue;
            double pp = 0, agg = 0, ps = 0, gms = 0, pgb = 0;
            if (!eng.bench_batched(1, pl, 16, pp, agg, ps, gms, pgb, &err)) {
                std::fprintf(stderr, "[pp=%u] FAILED: %s\n", pl, err.c_str());
                return 1;
            }
            std::printf("[PREFILL C=1 len=%5u] pp=%7.1f tok/s | dec=%6.2f tok/s | step_gpu=%.2f ms | phys=%.2f GB\n",
                        pl, pp, ps, gms, pgb);
            if (profile && pl == 4096) {
                const int pslot = eng.alloc_slot();
                eng.ensure_kv_capacity(pslot, pl);
                std::vector<int32_t> pr(pl, 100);
                eng.prepare_prompt(pslot, pr.data(), 0); // don't match prefix
                eng.set_profile_stages(true);
                nb::StageProfile sp{};
                const auto& sl = eng.slot(pslot);
                for (uint32_t pos = 0; pos < pl; pos += 512) {
                    const uint32_t cnt = std::min(512u, pl - pos);
                    std::vector<uint32_t> ds(cnt);
                    for (uint32_t i = 0; i < cnt; ++i) ds[i] = (sl.pages[(pos + i) / 32] << 5) | ((pos + i) % 32);
                    eng.ensure_kv_capacity(pslot, pos + cnt);
                    const auto& sl2 = eng.slot(pslot);
                    for (uint32_t i = 0; i < cnt; ++i) ds[i] = (sl2.pages[(pos + i) / 32] << 5) | ((pos + i) % 32);
                    const uint32_t npg = (pos + cnt + 31) / 32;
                    nb::StepItem item{uint32_t(pslot), pr.data() + pos, cnt, pos, sl2.pages.data(), npg, pos + cnt, ds.data()};
                    nb::StageProfile chunk_sp{};
                    eng.forward_batch({item}, false, nullptr, nullptr, &chunk_sp, &err);
                    sp.total_gpu_ms += chunk_sp.total_gpu_ms;
                    sp.embed_ms += chunk_sp.embed_ms;
                    sp.norm_ms += chunk_sp.norm_ms;
                    sp.qkv_ms += chunk_sp.qkv_ms;
                    sp.rope_kv_ms += chunk_sp.rope_kv_ms;
                    sp.attn_ms += chunk_sp.attn_ms;
                    sp.o_proj_ms += chunk_sp.o_proj_ms;
                    sp.ffn_ms += chunk_sp.ffn_ms;
                    sp.lm_head_ms += chunk_sp.lm_head_ms;
                }
                eng.set_profile_stages(false);
                eng.free_slot(pslot);
                std::printf("  [prof PP 4096] sum_gpu=%.1fms | emb=%.1f norm=%.1f qkv=%.1f rope=%.1f attn=%.1f o=%.1f ffn=%.1f lm=%.1f\n",
                            sp.total_gpu_ms, sp.embed_ms, sp.norm_ms, sp.qkv_ms, sp.rope_kv_ms,
                            sp.attn_ms, sp.o_proj_ms, sp.ffn_ms, sp.lm_head_ms);
            }
            std::fflush(stdout);
        }
    }

    if (run_long_bench) {
        struct LongCfg { int c; uint32_t ctx; };
        const LongCfg cfgs[] = {{1, 65536}, {2, 32768}, {4, 32768}, {8, 32768}, {1, 262144}};
        for (auto lc : cfgs) {
            if (lc.ctx > max_long_ctx) continue;
            double pp = 0, agg = 0, ps = 0, gms = 0, pgb = 0;
            if (!eng.bench_batched(lc.c, lc.ctx, 32, pp, agg, ps, gms, pgb, &err)) {
                std::fprintf(stderr, "[LONG %dx%u] FAILED: %s\n", lc.c, lc.ctx, err.c_str());
                return 1;
            }
            std::printf("[LONG %dx%6u] pp=%7.1f tok/s | agg_dec=%7.2f tok/s | per_stream=%6.2f tok/s | step_gpu=%.2f ms | phys=%.2f GB\n",
                        lc.c, lc.ctx, pp, agg, ps, gms, pgb);
            std::fflush(stdout);
        }
    }

    return 0;
}

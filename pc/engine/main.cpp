#include "chat_template.h"
#include "dflash2.h"
#include "gguf.h"
#include "model.h"
#include "server.h"
#include "tokenizer.h"
#include "vk_ctx.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>

static nbvk::OpenAIServer* g_server = nullptr;
static void handle_sig(int) {
    if (g_server) g_server->stop();
}

static void print_usage() {
    std::printf(
        "Usage: nanbeige-vk [options]\n"
        "  --bench-hw                Run Polaris10 Vulkan GDDR5 bandwidth & FP32 FMA roofline\n"
        "  --test-dequant            Run bit-exact CPU dequantizer self-tests\n"
        "  --model <path>            Path to Nanbeige QAD-Q4_K_M GGUF\n"
        "  --draft <path|ngram|none> Optional DFlash2 GGUF path or 'ngram' drafter\n"
        "  --ctx <tokens>            Total KV cache tokens (default: 65536)\n"
        "  --np <slots>              Max concurrent sequences (default: 2)\n"
        "  --no-hadamard             Disable KV Hadamard rotation\n"
        "  --lora-adapter <path>     Optional runtime LoRA adapter path\n"
        "  --profile                 Enable Vulkan GPU timestamp profiler\n"
        "  --tokenize <text>         Tokenize plain text\n"
        "  --tokenize-chat <text>    Tokenize user chat message\n"
        "  --perplexity <file>       Evaluate WT24 perplexity on text file\n"
        "  --ppl-chunks <n>          Limit perplexity chunks (0 = all)\n"
        "  --generate <prompt>       Greedy generation test (chat template)\n"
        "  --max-tokens <n>          Max generated tokens (default: 256)\n"
        "  --bench                   Run pp/tg microbenchmark\n"
        "  --pp <n> --tg <n> -B <n>  Microbenchmark parameters\n"
        "  --bench-ctx <n>           Benchmark decode at <n> filled KV context tokens\n"
        "  --serve                   Start OpenAI-compatible HTTP/SSE server\n"
        "  --host <ip>               Bind address (default: 0.0.0.0)\n"
        "  --port <n>                Listen port (default: 8080)\n"
        "  --model-alias <name>      Model id returned by /v1/models\n"
        "  --no-prefix-cache         Disable radix/hash prefix KV cache\n"
    );
}

static bool run_generate_spec(
    nbvk::NanbeigeModel& model,
    nbvk::DFlash2Drafter* drafter,
    bool use_ngram,
    const std::string& prompt,
    uint32_t max_tokens) {
    nbvk::JsonObject msg;
    msg["role"] = nbvk::Json("user");
    msg["content"] = nbvk::Json(prompt);
    nbvk::JsonArray msgs = {nbvk::Json(msg)};
    std::string formatted = nbvk::format_nanbeige_chat(msgs);
    auto prompt_ids = model.tokenizer().encode(formatted, false, true);
    std::printf("Prompt tokens: %zu\n", prompt_ids.size());

    const uint32_t extra = drafter ? drafter->block_size() : 8u;
    const uint32_t max_pages = (static_cast<uint32_t>(prompt_ids.size()) + max_tokens + extra + 16u) / 16u + 2u;
    std::vector<int32_t> pt(max_pages);
    std::iota(pt.begin(), pt.end(), 0);

    if (drafter && drafter->is_loaded()) model.enable_dflash_taps(true);

    auto t0 = std::chrono::steady_clock::now();
    int32_t next_tok = 0;
    const uint32_t chunk = model.runtime_config().max_batch;
    for (size_t off = 0; off < prompt_ids.size(); off += chunk) {
        size_t n = std::min<size_t>(chunk, prompt_ids.size() - off);
        std::vector<nbvk::BatchToken> batch(n);
        std::vector<int32_t> inj_pos(n), inj_slots(n);
        for (size_t i = 0; i < n; ++i) {
            int32_t pos = static_cast<int32_t>(off + i);
            batch[i] = {prompt_ids[off + i], pos, 0, pos + 1, pos, (off + i + 1 == prompt_ids.size())};
            inj_pos[i] = pos;
            inj_slots[i] = pos;
        }
        bool last_chunk = (off + n == prompt_ids.size());
        if (!model.forward_batch(batch, pt.data(), 1, max_pages, nullptr, last_chunk ? &next_tok : nullptr, false)) return false;
        if (drafter && drafter->is_loaded()) {
            if (!drafter->inject_context(0, static_cast<uint32_t>(n), inj_pos.data(), inj_slots.data())) return false;
        }
    }
    double ttft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    std::vector<int32_t> history = prompt_ids;
    std::vector<int32_t> gen;
    uint32_t cur_pos = static_cast<uint32_t>(prompt_ids.size());
    uint32_t verify_rounds = 0;
    uint64_t total_drafted = 0;
    uint64_t total_accepted = 0;
    auto td0 = std::chrono::steady_clock::now();

    while (gen.size() < max_tokens) {
        if (next_tok == model.tokenizer().eos_id() || next_tok == model.tokenizer().im_end_id()) break;
        gen.push_back(next_tok);
        history.push_back(next_tok);
        std::printf("%s", model.tokenizer().token_to_piece(next_tok, false).c_str());
        std::fflush(stdout);
        if (gen.size() >= max_tokens) break;

        if (drafter && drafter->is_loaded()) {
            const uint32_t bsz = drafter->block_size();
            std::vector<int32_t> draft_slots(bsz);
            for (uint32_t i = 0; i < bsz; ++i) draft_slots[i] = static_cast<int32_t>(cur_pos + i);
            std::vector<int32_t> draft_toks;
            if (!drafter->draft_block(next_tok, static_cast<int32_t>(cur_pos), 0, pt.data(), 1, max_pages,
                                      draft_slots.data(), draft_toks, 0.0f)) {
                return false;
            }
            verify_rounds++;
            total_drafted += draft_toks.size();

            std::vector<nbvk::BatchToken> vb(1u + draft_toks.size());
            for (size_t i = 0; i < vb.size(); ++i) {
                int32_t pos = static_cast<int32_t>(cur_pos + i);
                int32_t tid = (i == 0) ? next_tok : draft_toks[i - 1];
                vb[i] = {tid, pos, 0, pos + 1, pos, true};
            }
            std::vector<int32_t> verified(vb.size(), 0);
            if (!model.forward_batch(vb, pt.data(), 1, max_pages, nullptr, verified.data(), false)) return false;

            uint32_t n_acc = 1u;
            int32_t bonus_tok = -1;
            for (size_t i = 0; i < draft_toks.size(); ++i) {
                int32_t tgt = verified[i];
                if (tgt == model.tokenizer().eos_id() || tgt == model.tokenizer().im_end_id() || tgt != draft_toks[i]) {
                    next_tok = tgt;
                    break;
                }
                total_accepted++;
                n_acc++;
                gen.push_back(tgt);
                history.push_back(tgt);
                std::printf("%s", model.tokenizer().token_to_piece(tgt, false).c_str());
                std::fflush(stdout);
                if (gen.size() >= max_tokens) { next_tok = tgt; break; }
                if (i + 1 == draft_toks.size()) bonus_tok = verified.back();
            }
            if (bonus_tok >= 0) next_tok = bonus_tok;

            std::vector<int32_t> inj_pos(n_acc), inj_slots(n_acc);
            for (uint32_t i = 0; i < n_acc; ++i) {
                inj_pos[i] = static_cast<int32_t>(cur_pos + i);
                inj_slots[i] = static_cast<int32_t>(cur_pos + i);
            }
            if (!drafter->inject_context(0, n_acc, inj_pos.data(), inj_slots.data())) return false;
            cur_pos += n_acc;
        } else if (use_ngram) {
            auto ntoks = nbvk::NgramDrafter::propose(history, 4);
            if (ntoks.size() < 2u) {
                nbvk::BatchToken bt{next_tok, static_cast<int32_t>(cur_pos), 0, static_cast<int32_t>(cur_pos + 1u),
                                    static_cast<int32_t>(cur_pos), true};
                cur_pos++;
                if (!model.forward_batch({bt}, pt.data(), 1, max_pages, nullptr, &next_tok, false)) return false;
                continue;
            }
            std::vector<nbvk::BatchToken> vb(1u + ntoks.size());
            for (size_t i = 0; i < vb.size(); ++i) {
                int32_t pos = static_cast<int32_t>(cur_pos + i);
                int32_t tid = (i == 0) ? next_tok : ntoks[i - 1];
                vb[i] = {tid, pos, 0, pos + 1, pos, true};
            }
            std::vector<int32_t> verified(vb.size(), 0);
            if (!model.forward_batch(vb, pt.data(), 1, max_pages, nullptr, verified.data(), false)) return false;
            uint32_t n_acc = 1u;
            bool all_ok = !ntoks.empty();
            for (size_t i = 0; i < ntoks.size(); ++i) {
                int32_t tgt = verified[i];
                if (tgt == model.tokenizer().eos_id() || tgt == model.tokenizer().im_end_id() || tgt != ntoks[i]) {
                    next_tok = tgt;
                    all_ok = false;
                    break;
                }
                n_acc++;
                total_accepted++;
                gen.push_back(tgt);
                history.push_back(tgt);
                std::printf("%s", model.tokenizer().token_to_piece(tgt, false).c_str());
                std::fflush(stdout);
                if (gen.size() >= max_tokens) { next_tok = tgt; all_ok = false; break; }
            }
            if (all_ok) next_tok = verified.back();
            total_drafted += ntoks.size();
            verify_rounds++;
            cur_pos += n_acc;
        } else {
            nbvk::BatchToken bt{next_tok, static_cast<int32_t>(cur_pos), 0, static_cast<int32_t>(cur_pos + 1u),
                                static_cast<int32_t>(cur_pos), true};
            cur_pos++;
            if (!model.forward_batch({bt}, pt.data(), 1, max_pages, nullptr, &next_tok, false)) return false;
        }
    }
    double dec_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
    std::printf("\n--- TTFT=%.1f ms | generated=%zu tokens in %.3fs (%.2f tok/s)",
                ttft_ms, gen.size(), dec_s, gen.size() / std::max(dec_s, 1e-6));
    if (verify_rounds > 0) {
        std::printf(" | spec rounds=%u drafted=%llu accepted=%llu (mean_step=%.2f)",
                    verify_rounds, (unsigned long long)total_drafted, (unsigned long long)total_accepted,
                    static_cast<double>(gen.size()) / verify_rounds);
    }
    std::printf(" ---\n");
    return true;
}

int main(int argc, char** argv) {
    bool do_bench_hw = false;
    bool do_test_dequant = false;
    bool do_profile = false;
    bool do_bench = false;
    bool do_serve = false;
    std::string model_path;
    std::string draft_arg = "none";
    std::string tok_text;
    bool tok_chat = false;
    std::string ppl_path;
    uint32_t ppl_chunks = 0;
    std::string gen_prompt;
    std::string debug_ids_str;
    uint32_t max_tokens = 256;
    uint32_t pp = 512, tg = 64, batch_b = 1;
    uint32_t bench_ctx = 0;

    nbvk::RuntimeConfig rcfg{};
    nbvk::ServerConfig scfg{};

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--bench-hw") do_bench_hw = true;
        else if (a == "--test-dequant") do_test_dequant = true;
        else if (a == "--profile") do_profile = true;
        else if (a == "--bench") do_bench = true;
        else if (a == "--serve") do_serve = true;
        else if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--draft" && i + 1 < argc) draft_arg = argv[++i];
        else if (a == "--ctx" && i + 1 < argc) rcfg.max_ctx_total = static_cast<uint32_t>(std::atoi(argv[++i]));
        else if (a == "--np" && i + 1 < argc) rcfg.max_seqs = static_cast<uint32_t>(std::atoi(argv[++i]));
        else if (a == "--no-hadamard") rcfg.use_hadamard = false;
        else if (a == "--lora-adapter" && i + 1 < argc) rcfg.lora_path = argv[++i];
        else if (a == "--tokenize" && i + 1 < argc) { tok_text = argv[++i]; tok_chat = false; }
        else if (a == "--tokenize-chat" && i + 1 < argc) { tok_text = argv[++i]; tok_chat = true; }
        else if (a == "--perplexity" && i + 1 < argc) ppl_path = argv[++i];
        else if (a == "--ppl-chunks" && i + 1 < argc) ppl_chunks = static_cast<uint32_t>(std::atoi(argv[++i]));
        else if (a == "--generate" && i + 1 < argc) gen_prompt = argv[++i];
        else if (a == "--debug-ids" && i + 1 < argc) debug_ids_str = argv[++i];
        else if (a == "--max-tokens" && i + 1 < argc) max_tokens = static_cast<uint32_t>(std::atoi(argv[++i]));
        else if (a == "--pp" && i + 1 < argc) pp = static_cast<uint32_t>(std::atoi(argv[++i]));
        else if (a == "--tg" && i + 1 < argc) tg = static_cast<uint32_t>(std::atoi(argv[++i]));
        else if (a == "-B" && i + 1 < argc) batch_b = static_cast<uint32_t>(std::atoi(argv[++i]));
        else if (a == "--bench-ctx" && i + 1 < argc) bench_ctx = static_cast<uint32_t>(std::atoi(argv[++i]));
        else if (a == "--host" && i + 1 < argc) scfg.host = argv[++i];
        else if (a == "--port" && i + 1 < argc) scfg.port = static_cast<uint16_t>(std::atoi(argv[++i]));
        else if (a == "--model-alias" && i + 1 < argc) scfg.model_alias = argv[++i];
        else if (a == "--no-prefix-cache") scfg.enable_prefix_cache = false;
        else if (a == "--help" || a == "-h") { print_usage(); return 0; }
    }

    if (do_test_dequant) {
        if (!nbvk::run_dequant_self_test()) {
            std::fprintf(stderr, "Dequant self-test FAILED\n");
            return 1;
        }
        std::printf("Dequant self-test PASSED\n");
    }

    if (!tok_text.empty()) {
        if (model_path.empty()) {
            std::fprintf(stderr, "--model required with --tokenize\n");
            return 1;
        }
        nbvk::GgufFile gguf;
        if (!gguf.open(model_path)) return 1;
        nbvk::Tokenizer tok;
        if (!tok.load(gguf)) return 1;
        std::string input = tok_text;
        bool add_sp = true;
        if (tok_chat) {
            nbvk::JsonObject msg;
            msg["role"] = nbvk::Json("user");
            msg["content"] = nbvk::Json(tok_text);
            nbvk::JsonArray msgs = {nbvk::Json(msg)};
            input = nbvk::format_nanbeige_chat(msgs);
            add_sp = false;
        }
        auto ids = tok.encode(input, add_sp, true);
        std::printf("n_tokens=%zu\nids:", ids.size());
        for (int32_t id : ids) std::printf(" %d", id);
        std::printf("\n");
    }

    bool need_model = !ppl_path.empty() || !gen_prompt.empty() || !debug_ids_str.empty() || do_bench || bench_ctx > 0 || do_serve;
    if (do_bench_hw || need_model) {
        nbvk::VkContext vk;
        if (!vk.init(do_profile)) return 1;
        if (do_bench_hw) vk.run_hw_roofline_bench();

        if (need_model) {
            if (model_path.empty()) {
                std::fprintf(stderr, "--model required\n");
                return 1;
            }
            nbvk::NanbeigeModel model;
            if (!model.load(vk, model_path, rcfg)) return 1;

            nbvk::DFlash2Drafter drafter;
            bool use_ngram = (draft_arg == "ngram");
            if (draft_arg != "none" && draft_arg != "ngram" && !draft_arg.empty()) {
                if (!drafter.load(model, draft_arg, rcfg.max_ctx_total, rcfg.max_seqs)) return 1;
            }
            scfg.enable_ngram = use_ngram;

            if (!debug_ids_str.empty()) {
                std::vector<int32_t> ids;
                size_t pos = 0;
                while (pos < debug_ids_str.size()) {
                    size_t comma = debug_ids_str.find(',', pos);
                    if (comma == std::string::npos) comma = debug_ids_str.size();
                    ids.push_back(std::atoi(debug_ids_str.substr(pos, comma - pos).c_str()));
                    pos = comma + 1;
                }
                std::vector<nbvk::BatchToken> bt(ids.size());
                for (size_t i = 0; i < ids.size(); ++i) {
                    bt[i] = {ids[i], (int32_t)i, 0, (int32_t)i + 1, (int32_t)i, i + 1 == ids.size()};
                }
                std::vector<int32_t> pt(16, 0);
                for (int i = 0; i < 16; ++i) pt[i] = i;
                std::vector<float> logits;
                model.forward_batch(bt, pt.data(), 1, 16, &logits, nullptr, false);
                const float* row = logits.data() + (logits.size() / model.config().n_vocab - 1u) * model.config().n_vocab;
                float mx = row[0];
                for (uint32_t v = 1; v < model.config().n_vocab; ++v) if (row[v] > mx) mx = row[v];
                double sum_e = 0.0;
                for (uint32_t v = 0; v < model.config().n_vocab; ++v) sum_e += std::exp((double)(row[v] - mx));
                double lse = mx + std::log(sum_e);
                std::vector<std::pair<float, uint32_t>> top;
                for (uint32_t v = 0; v < model.config().n_vocab; ++v) top.push_back({row[v], v});
                std::partial_sort(top.begin(), top.begin() + 5, top.end(), [](auto& a, auto& b){ return a.first > b.first; });
                std::printf("top5 for [%s]:", debug_ids_str.c_str());
                for (int k = 0; k < 5; ++k) std::printf(" (%u, %.4f)", top[k].second, top[k].first - lse);
                std::printf("\n");
            }
            if (!ppl_path.empty()) {
                if (!model.eval_perplexity(ppl_path, 512, ppl_chunks)) return 1;
            }
            if (!gen_prompt.empty()) {
                if (!run_generate_spec(model, drafter.is_loaded() ? &drafter : nullptr, use_ngram, gen_prompt, max_tokens)) return 1;
            }
            if (do_bench) {
                if (!model.run_microbench(pp, tg, batch_b)) return 1;
            }
            if (bench_ctx > 0) {
                if (!model.run_ctx_bench(bench_ctx, tg > 0 ? tg : 16u)) return 1;
            }
            if (do_serve) {
                nbvk::OpenAIServer server(model, drafter.is_loaded() ? &drafter : nullptr, scfg);
                g_server = &server;
                std::signal(SIGINT, handle_sig);
                std::signal(SIGTERM, handle_sig);
                std::signal(SIGPIPE, SIG_IGN);
                server.run();
                g_server = nullptr;
            }
            drafter.unload();
            model.unload();
        }
        vk.shutdown();
    }

    return 0;
}

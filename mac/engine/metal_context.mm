#import "metal_context.hpp"

#include <CommonCrypto/CommonDigest.h>
#include <dispatch/dispatch.h>
#include <mach/mach.h>
#include <mach/task_info.h>

#include <atomic>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <unordered_set>

namespace nb {

namespace {

static bool read_text_file(const std::filesystem::path& p, std::string& out) {
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs) return false;
    std::ostringstream oss;
    oss << ifs.rdbuf();
    out = oss.str();
    return true;
}

// Inline local #include "..." directives recursively so runtime Metal compilation
// works with zero external header search dependencies.
static bool preprocess_includes(const std::filesystem::path& file_path,
                                const std::filesystem::path& root_dir,
                                std::unordered_set<std::string>& seen_pragma_once,
                                std::string& out,
                                std::string* err) {
    std::string content;
    if (!read_text_file(file_path, content)) {
        if (err) *err = "failed to read Metal file: " + file_path.string();
        return false;
    }
    std::istringstream iss(content);
    std::string line;
    bool has_pragma_once = false;
    std::ostringstream processed;
    while (std::getline(iss, line)) {
        std::string trimmed = line;
        const size_t first = trimmed.find_first_not_of(" \t\r");
        if (first != std::string::npos) trimmed = trimmed.substr(first);
        if (trimmed.rfind("#pragma once", 0) == 0) {
            has_pragma_once = true;
            const std::string canon = std::filesystem::weakly_canonical(file_path).string();
            if (seen_pragma_once.count(canon)) {
                return true;
            }
            seen_pragma_once.insert(canon);
            continue;
        }
        if (trimmed.rfind("#include \"", 0) == 0) {
            const size_t q1 = trimmed.find('"');
            const size_t q2 = trimmed.find('"', q1 + 1);
            if (q2 != std::string::npos) {
                const std::string inc_rel = trimmed.substr(q1 + 1, q2 - q1 - 1);
                std::filesystem::path inc_path = file_path.parent_path() / inc_rel;
                if (!std::filesystem::exists(inc_path)) {
                    inc_path = root_dir / inc_rel;
                }
                if (!std::filesystem::exists(inc_path)) {
                    inc_path = root_dir.parent_path() / inc_rel;
                }
                if (!std::filesystem::exists(inc_path)) {
                    if (err) *err = "missing Metal include '" + inc_rel + "' from " + file_path.string();
                    return false;
                }
                std::string sub;
                if (!preprocess_includes(inc_path, root_dir, seen_pragma_once, sub, err)) return false;
                processed << sub << "\n";
                continue;
            }
        }
        processed << line << "\n";
    }
    (void)has_pragma_once;
    out = processed.str();
    return true;
}

static std::string sha256_hex(const std::string& data) {
    unsigned char hash[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(data.data(), static_cast<CC_LONG>(data.size()), hash);
    static const char kHex[] = "0123456789abcdef";
    std::string res;
    res.reserve(CC_SHA256_DIGEST_LENGTH * 2);
    for (unsigned char b : hash) {
        res.push_back(kHex[b >> 4]);
        res.push_back(kHex[b & 0xf]);
    }
    return res;
}

} // namespace

MetalContext::~MetalContext() {
    if (archive_ && !archive_path_.empty()) {
        @autoreleasepool {
            NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:archive_path_.c_str()]];
            NSError* err = nil;
            [archive_ serializeToURL:url error:&err];
        }
    }
    pso_map_.clear();
    fn_map_.clear();
    libs_.clear();
    archive_ = nil;
    queue_ = nil;
    device_ = nil;
}

MemStats MetalContext::process_mem_stats() {
    MemStats s;
    task_vm_info_data_t vm{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&vm), &count) == KERN_SUCCESS) {
        s.phys_footprint_gb = static_cast<double>(vm.phys_footprint) / 1e9;
        s.resident_gb = static_cast<double>(vm.resident_size) / 1e9;
    }
    return s;
}

bool MetalContext::init(const std::string& kernels_dir,
                        const std::vector<std::string>& metal_files,
                        const std::string& cache_dir,
                        std::string* err) {
    @autoreleasepool {
        device_ = MTLCreateSystemDefaultDevice();
        if (!device_) {
            if (err) *err = "MTLCreateSystemDefaultDevice() returned nil";
            return false;
        }
        device_name_ = device_.name.UTF8String ? device_.name.UTF8String : "Apple GPU";
        rec_max_ws_gb_ = static_cast<double>(device_.recommendedMaxWorkingSetSize) / 1e9;
        queue_ = [device_ newCommandQueue];
        if (!queue_) {
            if (err) *err = "newCommandQueue() returned nil";
            return false;
        }

        const std::filesystem::path root_dir(kernels_dir);
        std::vector<std::string> sources(metal_files.size());
        std::ostringstream all_src;
        for (size_t i = 0; i < metal_files.size(); ++i) {
            std::unordered_set<std::string> seen;
            if (!preprocess_includes(root_dir / metal_files[i], root_dir, seen, sources[i], err)) {
                return false;
            }
            all_src << "// FILE: " << metal_files[i] << "\n" << sources[i] << "\n";
        }

        if (!cache_dir.empty()) {
            std::error_code ec;
            std::filesystem::create_directories(cache_dir, ec);
            const std::string digest = sha256_hex(all_src.str()).substr(0, 16);
            archive_path_ = (std::filesystem::path(cache_dir) / ("nb_pso_" + digest + ".metallib_cache")).string();
            MTLBinaryArchiveDescriptor* desc = [MTLBinaryArchiveDescriptor new];
            if (std::filesystem::exists(archive_path_)) {
                desc.url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:archive_path_.c_str()]];
            }
            NSError* arch_err = nil;
            archive_ = [device_ newBinaryArchiveWithDescriptor:desc error:&arch_err];
            if (!archive_ && desc.url) {
                desc.url = nil;
                archive_ = [device_ newBinaryArchiveWithDescriptor:desc error:&arch_err];
            }
        }

        struct CompileResult {
            __strong id<MTLLibrary> lib = nil;
            std::string error;
        };
        std::vector<CompileResult> results(metal_files.size());
        std::atomic<size_t> next_idx{0};
        std::atomic<size_t>* next_ptr = &next_idx;
        CompileResult* res_ptr = results.data();
        const std::string* files_ptr = metal_files.data();
        const std::string* src_ptr = sources.data();
        id<MTLDevice> dev = device_;
        const size_t n_files = metal_files.size();
        const size_t n_workers = std::min<size_t>(n_files, 8);

        dispatch_apply(n_workers, DISPATCH_APPLY_AUTO, ^(size_t) {
            for (;;) {
                const size_t idx = next_ptr->fetch_add(1);
                if (idx >= n_files) break;
                @autoreleasepool {
                    NSString* src_ns = [NSString stringWithUTF8String:src_ptr[idx].c_str()];
                    MTLCompileOptions* opts = [MTLCompileOptions new];
                    opts.languageVersion = MTLLanguageVersion4_0;
                    if (@available(macOS 15.0, *)) {
                        opts.mathMode = MTLMathModeSafe;
                    }
                    NSError* cerr = nil;
                    id<MTLLibrary> lib = [dev newLibraryWithSource:src_ns options:opts error:&cerr];
                    if (!lib) {
                        res_ptr[idx].error = "Metal compile error in " + files_ptr[idx] + ": " +
                                             (cerr ? cerr.localizedDescription.UTF8String : "unknown");
                    } else {
                        res_ptr[idx].lib = lib;
                    }
                }
            }
        });

        for (size_t i = 0; i < n_files; ++i) {
            if (!results[i].error.empty()) {
                if (err) *err = results[i].error;
                return false;
            }
            libs_.push_back(results[i].lib);
            for (NSString* fn_name in results[i].lib.functionNames) {
                id<MTLFunction> fn = [results[i].lib newFunctionWithName:fn_name];
                if (fn && fn_name.UTF8String) {
                    fn_map_[fn_name.UTF8String] = fn;
                }
            }
        }
        return true;
    }
}

id<MTLComputePipelineState> MetalContext::pipeline(const std::string& name, std::string* err) {
    auto it = pso_map_.find(name);
    if (it != pso_map_.end()) return it->second;

    auto fit = fn_map_.find(name);
    if (fit == fn_map_.end()) {
        if (err) *err = "Metal kernel not found: " + name;
        return nil;
    }
    @autoreleasepool {
        MTLComputePipelineDescriptor* desc = [MTLComputePipelineDescriptor new];
        desc.computeFunction = fit->second;
        if (archive_) {
            desc.binaryArchives = @[ archive_ ];
        }
        NSError* perr = nil;
        id<MTLComputePipelineState> pso = [device_ newComputePipelineStateWithDescriptor:desc
                                                                                options:MTLPipelineOptionNone
                                                                             reflection:nil
                                                                                  error:&perr];
        if (!pso) {
            if (err) *err = "PSO build failed for " + name + ": " + (perr ? perr.localizedDescription.UTF8String : "");
            return nil;
        }
        if (archive_) {
            NSError* aerr = nil;
            [archive_ addComputePipelineFunctionsWithDescriptor:desc error:&aerr];
        }
        pso_map_[name] = pso;
        return pso;
    }
}

id<MTLBuffer> MetalContext::alloc_shared(size_t nbytes, bool zero) {
    if (nbytes == 0) nbytes = 256;
    id<MTLBuffer> buf = [device_ newBufferWithLength:nbytes options:MTLResourceStorageModeShared];
    if (buf && zero) {
        std::memset(buf.contents, 0, nbytes);
    }
    return buf;
}

uint32_t ggml_to_nb_fmt(GgmlType t) {
    switch (t) {
        case GgmlType::Q4_K: return NB_FMT_Q4K;
        case GgmlType::Q6_K: return NB_FMT_Q6K;
        case GgmlType::Q8_0: return NB_FMT_Q80;
        default: return NB_FMT_COUNT;
    }
}

bool MetalContext::repack_quant_buffer(id<MTLBuffer> raw_src, uint32_t fmt, uint32_t N, uint32_t K,
                                       uint32_t row_bytes, QuantMatrix& out, size_t* add_bytes) {
    out.fmt = fmt;
    out.N = N;
    out.K = K;
    const uint32_t G = K / 32;
    const uint32_t p0_b = (fmt == NB_FMT_Q80) ? 32 : 16;
    const uint32_t p1_b = (fmt == NB_FMT_Q6K) ? 8 : 0;
    const uint32_t mb = (fmt == NB_FMT_Q4K) ? 16 : ((fmt == NB_FMT_Q6K) ? 20 : 2);
    const uint32_t mg = (fmt == NB_FMT_Q80) ? 1 : 8;

    const size_t sz0 = size_t(N) * G * p0_b;
    const size_t sz1 = p1_b ? size_t(N) * G * p1_b : 256;
    const size_t szm = size_t(N) * (G / mg) * mb;

    out.w0 = alloc_shared(sz0);
    out.w1 = alloc_shared(sz1);
    out.meta = alloc_shared(szm);
    if (!out.w0 || !out.w1 || !out.meta) return false;
    out.nbytes = sz0 + (p1_b ? sz1 : 0) + szm;
    if (add_bytes) *add_bytes += out.nbytes;

    @autoreleasepool {
        id<MTLCommandBuffer> cb = [queue_ commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        NbRepackParams rp{fmt, N, K, row_bytes};
        [enc setComputePipelineState:pipeline("nb_repack_gguf")];
        [enc setBuffer:raw_src offset:0 atIndex:0];
        [enc setBuffer:out.w0 offset:0 atIndex:1];
        [enc setBuffer:out.w1 offset:0 atIndex:2];
        [enc setBuffer:out.meta offset:0 atIndex:3];
        [enc setBytes:&rp length:sizeof(rp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(G, N / NB_QUANT_TILE_ROWS, 1)
             threadsPerThreadgroup:MTLSizeMake(NB_QUANT_TILE_ROWS, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    return true;
}

bool MetalContext::load_repack_gguf(const GgufFile& gf, const std::string& name, QuantMatrix& out,
                                     size_t* add_bytes, std::string* err) {
    const auto* ti = gf.find(name);
    if (!ti) {
        if (err) *err = "missing tensor: " + name;
        return false;
    }
    const uint32_t fmt = ggml_to_nb_fmt(ti->type);
    if (fmt == NB_FMT_COUNT) {
        if (err) *err = "unsupported quant format for " + name;
        return false;
    }
    const uint32_t K = static_cast<uint32_t>(ti->dims[0]);
    const uint32_t N = static_cast<uint32_t>(ti->dims[1]);
    id<MTLBuffer> tmp = alloc_shared(ti->nbytes);
    if (!tmp || !gf.read_tensor(*ti, tmp.contents, err)) return false;
    return repack_quant_buffer(tmp, fmt, N, K, static_cast<uint32_t>(ti->nbytes / N), out, add_bytes);
}

void MetalContext::encode_linear(id<MTLComputeCommandEncoder> enc, const QuantMatrix& w,
                                 id<MTLBuffer> in_buf, size_t in_off,
                                 id<MTLBuffer> out_buf, size_t out_off,
                                 id<MTLBuffer> aux_buf, size_t aux_off,
                                 id<MTLBuffer> gemm_part, id<MTLBuffer> gemm_cnt, id<MTLBuffer> dummy,
                                 uint32_t m_rows, uint32_t epilogue, uint32_t out_stride, uint32_t out_col_off) {
    if (m_rows <= 2) {
        const uint32_t splits = (w.N >= 6144u) ? 1u : ((w.N >= 3072u) ? 2u : 4u);
        NbGemvParams gp{w.fmt, w.N, w.K, splits, epilogue, out_stride, out_col_off, m_rows};
        [enc setComputePipelineState:pipeline(m_rows == 1 ? "nb_gemv_m1" : "nb_gemv_m2")];
        [enc setBuffer:in_buf offset:in_off atIndex:0];
        [enc setBuffer:w.w0 offset:0 atIndex:1];
        [enc setBuffer:w.w1 offset:0 atIndex:2];
        [enc setBuffer:w.meta offset:0 atIndex:3];
        [enc setBuffer:out_buf offset:out_off atIndex:4];
        [enc setBuffer:(aux_buf ? aux_buf : dummy) offset:(aux_buf ? aux_off : 0) atIndex:5];
        [enc setBuffer:gemm_part offset:0 atIndex:6];
        [enc setBuffer:gemm_cnt offset:0 atIndex:7];
        [enc setBytes:&gp length:sizeof(gp) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(w.N / 32, splits, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        const uint32_t frags = (m_rows <= 16) ? 1u : ((m_rows <= 32) ? 2u : 4u);
        const uint32_t g_rows = frags * 16u;
        const uint32_t row_tiles = (m_rows + g_rows - 1u) / g_rows;
        const uint32_t col_tiles = w.N / 32u;
        const bool use_walk = (frags == 4u && row_tiles >= 2u);
        const uint32_t splits = (use_walk || col_tiles >= 64u) ? 1u : ((m_rows <= 16 && w.N < 16384) ? 2u : 1u);
        NbGemmNaxParams np{w.fmt, w.N, w.K, m_rows, splits, epilogue, out_stride, out_col_off, col_tiles, row_tiles};
        const char* kname = use_walk ? "nb_gemm_nax_prefill_m64"
                                     : (frags == 1 ? "nb_gemm_nax_m16" : (frags == 2 ? "nb_gemm_nax_m32" : "nb_gemm_nax_m64"));
        [enc setComputePipelineState:pipeline(kname)];
        [enc setBuffer:in_buf offset:in_off atIndex:0];
        [enc setBuffer:w.w0 offset:0 atIndex:1];
        [enc setBuffer:w.w1 offset:0 atIndex:2];
        [enc setBuffer:w.meta offset:0 atIndex:3];
        [enc setBuffer:out_buf offset:out_off atIndex:4];
        [enc setBuffer:(aux_buf ? aux_buf : dummy) offset:(aux_buf ? aux_off : 0) atIndex:5];
        [enc setBuffer:gemm_part offset:0 atIndex:6];
        [enc setBuffer:gemm_cnt offset:0 atIndex:7];
        [enc setBytes:&np length:sizeof(np) atIndex:8];
        if (use_walk) {
            const uint32_t total = col_tiles * row_tiles;
            [enc dispatchThreadgroups:MTLSizeMake(16, (total + 15) / 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc dispatchThreadgroups:MTLSizeMake(col_tiles, splits, row_tiles) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }
}

} // namespace nb

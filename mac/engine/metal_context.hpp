#pragma once

#include "abi.hpp"
#include "gguf_loader.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef __OBJC__
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#endif

namespace nb {

struct MemStats {
    double phys_footprint_gb = 0.0;
    double resident_gb = 0.0;
};

struct QuantMatrix {
    uint32_t fmt = NB_FMT_Q4K;
    uint32_t N = 0;
    uint32_t K = 0;
#ifdef __OBJC__
    id<MTLBuffer> w0 = nil;
    id<MTLBuffer> w1 = nil;
    id<MTLBuffer> meta = nil;
#else
    void* w0 = nullptr;
    void* w1 = nullptr;
    void* meta = nullptr;
#endif
    size_t nbytes = 0;
};

uint32_t ggml_to_nb_fmt(GgmlType t);

class MetalContext {
public:
    MetalContext() = default;
    ~MetalContext();

    MetalContext(const MetalContext&) = delete;
    MetalContext& operator=(const MetalContext&) = delete;

    bool init(const std::string& kernels_dir,
              const std::vector<std::string>& metal_files,
              const std::string& cache_dir = "",
              std::string* err = nullptr);

    static MemStats process_mem_stats();

#ifdef __OBJC__
    id<MTLDevice> device() const { return device_; }
    id<MTLCommandQueue> queue() const { return queue_; }
    id<MTLComputePipelineState> pipeline(const std::string& name, std::string* err = nullptr);
    id<MTLBuffer> alloc_shared(size_t nbytes, bool zero = false);

    bool repack_quant_buffer(id<MTLBuffer> raw_src, uint32_t fmt, uint32_t N, uint32_t K,
                             uint32_t row_bytes, QuantMatrix& out, size_t* add_bytes = nullptr);
    bool load_repack_gguf(const GgufFile& gf, const std::string& name, QuantMatrix& out,
                          size_t* add_bytes = nullptr, std::string* err = nullptr);
    void encode_linear(id<MTLComputeCommandEncoder> enc, const QuantMatrix& w,
                       id<MTLBuffer> in_buf, size_t in_off,
                       id<MTLBuffer> out_buf, size_t out_off,
                       id<MTLBuffer> aux_buf, size_t aux_off,
                       id<MTLBuffer> gemm_part, id<MTLBuffer> gemm_cnt, id<MTLBuffer> dummy,
                       uint32_t m_rows, uint32_t epilogue, uint32_t out_stride, uint32_t out_col_off);
#endif

    const std::string& device_name() const { return device_name_; }
    double recommended_max_working_set_gb() const { return rec_max_ws_gb_; }

private:
    std::string device_name_;
    double rec_max_ws_gb_ = 0.0;
    std::string archive_path_;
#ifdef __OBJC__
    id<MTLDevice> device_ = nil;
    id<MTLCommandQueue> queue_ = nil;
    id<MTLBinaryArchive> archive_ = nil;
    std::vector<id<MTLLibrary>> libs_;
    std::unordered_map<std::string, id<MTLFunction>> fn_map_;
    std::unordered_map<std::string, id<MTLComputePipelineState>> pso_map_;
#endif
};

} // namespace nb

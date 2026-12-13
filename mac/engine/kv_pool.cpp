#include "kv_pool.hpp"

#include <cstring>

namespace nb {

static inline uint64_t mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

uint64_t PagedKvPool::hash_block(uint64_t prev_hash, const int32_t* tokens_32) {
    uint64_t h = mix64(prev_hash ^ 0x9e3779b97f4a7c15ULL);
    for (uint32_t i = 0; i < kPageTokens; ++i) {
        h = mix64(h ^ static_cast<uint64_t>(static_cast<uint32_t>(tokens_32[i])));
    }
    return h;
}

void PagedKvPool::init(uint32_t max_pages) {
    max_pages_ = max_pages;
    pages_.assign(max_pages, PageMeta{});
    free_list_.clear();
    free_list_.reserve(max_pages);
    for (uint32_t i = max_pages; i > 0; --i) {
        free_list_.push_back(i - 1);
    }
    lru_list_.clear();
    prefix_map_.clear();
}

uint32_t PagedKvPool::used_pages() const {
    return max_pages_ - static_cast<uint32_t>(free_list_.size());
}

uint32_t PagedKvPool::alloc_page() {
    if (!free_list_.empty()) {
        const uint32_t pid = free_list_.back();
        free_list_.pop_back();
        pages_[pid].ref_count = 1;
        pages_[pid].in_cache = false;
        pages_[pid].hash = 0;
        return pid;
    }
    if (!lru_list_.empty()) {
        const uint32_t pid = lru_list_.back();
        lru_list_.pop_back();
        auto& pm = pages_[pid];
        auto range = prefix_map_.equal_range(pm.hash);
        for (auto it = range.first; it != range.second; ++it) {
            if (it->second == pid) {
                prefix_map_.erase(it);
                break;
            }
        }
        pm.in_cache = false;
        pm.hash = 0;
        pm.ref_count = 1;
        return pid;
    }
    return UINT32_MAX;
}

void PagedKvPool::retain_page(uint32_t page_id) {
    auto& pm = pages_[page_id];
    if (pm.ref_count == 0 && pm.in_cache) {
        lru_list_.erase(pm.lru_it);
    }
    ++pm.ref_count;
}

void PagedKvPool::release_page(uint32_t page_id) {
    auto& pm = pages_[page_id];
    if (pm.ref_count == 0) return;
    --pm.ref_count;
    if (pm.ref_count == 0) {
        if (pm.in_cache) {
            lru_list_.push_front(page_id);
            pm.lru_it = lru_list_.begin();
        } else {
            free_list_.push_back(page_id);
        }
    }
}

uint32_t PagedKvPool::match_prefix(const int32_t* tokens, uint32_t n_tokens, std::vector<uint32_t>& out_pages) {
    if (n_tokens <= kPageTokens) return 0;
    // Always leave at least 1 trailing token uncached so forward produces logits
    const uint32_t max_blocks = (n_tokens - 1) / kPageTokens;
    uint64_t h = 0;
    uint32_t matched = 0;
    for (uint32_t b = 0; b < max_blocks; ++b) {
        const int32_t* blk = tokens + b * kPageTokens;
        h = hash_block(h, blk);
        uint32_t hit = UINT32_MAX;
        auto range = prefix_map_.equal_range(h);
        for (auto it = range.first; it != range.second; ++it) {
            const uint32_t pid = it->second;
            if (std::memcmp(pages_[pid].tokens, blk, kPageTokens * sizeof(int32_t)) == 0) {
                hit = pid;
                break;
            }
        }
        if (hit == UINT32_MAX) break;
        retain_page(hit);
        out_pages.push_back(hit);
        matched += kPageTokens;
    }
    return matched;
}

void PagedKvPool::seal_page(uint32_t page_id, uint64_t prev_hash, const int32_t* tokens_32, uint64_t& out_hash) {
    const uint64_t h = hash_block(prev_hash, tokens_32);
    out_hash = h;
    auto& pm = pages_[page_id];
    if (pm.in_cache) return;
    // Only cache if no duplicate entry already exists
    auto range = prefix_map_.equal_range(h);
    for (auto it = range.first; it != range.second; ++it) {
        if (std::memcmp(pages_[it->second].tokens, tokens_32, kPageTokens * sizeof(int32_t)) == 0) {
            return;
        }
    }
    pm.in_cache = true;
    pm.hash = h;
    std::memcpy(pm.tokens, tokens_32, kPageTokens * sizeof(int32_t));
    prefix_map_.emplace(h, page_id);
}

} // namespace nb

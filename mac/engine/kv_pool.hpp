#pragma once

#include <cstdint>
#include <list>
#include <unordered_map>
#include <vector>

namespace nb {

// Manages fixed-size 32-token KV pages across all logical layers with
// content-addressed prefix caching and LRU eviction of unreferenced pages.
class PagedKvPool {
public:
    static constexpr uint32_t kPageTokens = 32;

    void init(uint32_t max_pages);

    uint32_t max_pages() const { return max_pages_; }
    uint32_t used_pages() const;
    uint32_t cached_pages() const { return static_cast<uint32_t>(lru_list_.size()); }
    uint32_t free_pages() const { return static_cast<uint32_t>(free_list_.size()); }

    // Allocates an uncached writable page with ref_count = 1 (evicts LRU cached pages if needed).
    // Returns UINT32_MAX if pool is completely full of active (ref_count > 0) pages.
    uint32_t alloc_page();

    // Increments ref_count on an active page (e.g. shared prefix).
    void retain_page(uint32_t page_id);

    // Decrements ref_count; when 0, returns to free_list_ (or stays in prefix cache if sealed).
    void release_page(uint32_t page_id);

    // Match full 32-token prefix blocks from tokens[0 .. ((n-1)/32)*32).
    // Retains matched pages and appends their page IDs to out_pages.
    // Returns number of matched prefix tokens (multiple of 32).
    uint32_t match_prefix(const int32_t* tokens, uint32_t n_tokens, std::vector<uint32_t>& out_pages);

    // Seal a full 32-token page into the content-addressed prefix cache (chained hash).
    // If another identical sealed page already exists, keeps existing and returns it (or keeps this).
    void seal_page(uint32_t page_id, uint64_t prev_hash, const int32_t* tokens_32, uint64_t& out_hash);

    static uint64_t hash_block(uint64_t prev_hash, const int32_t* tokens_32);

private:
    struct PageMeta {
        uint32_t ref_count = 0;
        bool in_cache = false;
        uint64_t hash = 0;
        int32_t tokens[kPageTokens]{};
        std::list<uint32_t>::iterator lru_it;
    };

    uint32_t max_pages_ = 0;
    std::vector<PageMeta> pages_;
    std::vector<uint32_t> free_list_;
    std::list<uint32_t> lru_list_; // unreferenced cached pages, front = MRU, back = LRU
    std::unordered_multimap<uint64_t, uint32_t> prefix_map_;
};

} // namespace nb

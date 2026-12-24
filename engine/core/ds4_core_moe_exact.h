#ifndef DS4_CORE_MOE_EXACT_H
#define DS4_CORE_MOE_EXACT_H

#include <stdbool.h>
#include <stdint.h>

enum { DS4_MOE_EXACT_COMPACT_MAX_SLOTS = 16 };

static inline uint64_t ds4_prefill_half_activation_bytes(uint32_t dense_rows, uint32_t dense_width,
                                                         uint32_t head_rows, uint32_t head_row_stride,
                                                         uint32_t head_tail_width) {
    const uint64_t dense = (uint64_t)dense_rows * dense_width;
    const uint64_t heads = head_rows ? (uint64_t)(head_rows - 1u) * head_row_stride + head_tail_width : 0;
    return (dense > heads ? dense : heads) * sizeof(uint16_t);
}

static inline uint64_t ds4_prefill_padded_tail_bytes(uint32_t max_input, uint32_t max_output) {
    return 32ull * ((sizeof(float) + sizeof(uint16_t)) * max_input + sizeof(float) * max_output);
}

static inline uint64_t ds4_moe_exact_compact_row_bytes(uint32_t dim) {
    return ((uint64_t)dim * (sizeof(uint64_t) + sizeof(int8_t)) + 7u) & ~(uint64_t)7u;
}

static inline uint64_t ds4_moe_exact_grouped_scratch_bytes(uint32_t rows, uint32_t mid_dim, uint32_t out_dim,
                                                         uint32_t experts, uint32_t slots) {
    const uint64_t pairs = (uint64_t)rows * slots;
    const uint64_t map = (uint64_t)experts * (1ull + rows) * sizeof(int32_t);
    const uint64_t work = (pairs + 31ull * experts + 31u) / 32u;
    return pairs * (2ull * mid_dim + out_dim) * sizeof(float) +
           ((map + 7u) & ~UINT64_C(7)) + 8u + work * 2u * sizeof(uint32_t);
}

static inline uint64_t ds4_moe_exact_nax_scratch_bytes(uint32_t rows, uint32_t in_dim, uint32_t mid_dim, uint32_t out_dim,
                                                      uint32_t experts, uint32_t slots, bool tp, bool parallel_lists) {
    const uint64_t pairs = (uint64_t)rows * slots;
    const uint64_t sorted = pairs + 63u * (pairs < experts ? pairs : experts);
    const uint32_t wide = mid_dim > out_dim ? mid_dim : out_dim;
    const uint64_t lists = ((uint64_t)rows + 2u) * experts * sizeof(int32_t);
    const uint64_t blocks = parallel_lists ? ((pairs + 255u) / 256u) * experts * sizeof(int32_t) : 0;
    return pairs * wide * sizeof(float) + (sorted * (in_dim + (uint64_t)mid_dim) + (uint64_t)rows * in_dim) *
           sizeof(uint16_t) + lists + blocks + (tp ? pairs * sizeof(int32_t) : 0);
}

enum { DS4_MOE_EXACT_PREAD_TASK_BYTES = 48 };

static inline uint64_t ds4_moe_exact_stream_slot_bytes(uint64_t triplet, uint64_t page, bool slab) {
    return slab ? ((triplet + page - 1u) / page) * page : triplet;
}

static inline uint64_t ds4_moe_exact_stream_cold_bytes(uint64_t triplet, uint32_t dim, uint64_t page) {
    if (!triplet) return 0;
    const uint64_t mapped = ((triplet + 6u * (page - 1u)) / page) * page;
    const uint64_t term = ds4_moe_exact_stream_slot_bytes(ds4_moe_exact_compact_row_bytes(dim), page, true);
    return mapped + term;
}

static inline uint64_t ds4_moe_exact_stream_cache_bytes(uint64_t weights, uint32_t rows, uint32_t slots,
                                                         uint32_t experts, uint32_t layers, uint32_t cached) {
    if (!weights || !cached) return 0;
    const uint64_t pairs = (uint64_t)rows * slots;
    uint64_t unique = pairs < experts ? pairs : experts;
    if (unique > cached) unique = cached;
    const uint64_t ids = pairs * sizeof(int32_t);
    const uint64_t tasks = unique * 3u * DS4_MOE_EXACT_PREAD_TASK_BYTES;
    return weights + 3ull * experts * layers * sizeof(uint64_t) + (tasks > ids ? tasks : ids);
}

static inline uint64_t ds4_moe_compare_stream_pack_bytes(uint64_t triplet, uint32_t slots) {
    return triplet ? slots * (triplet + sizeof(int32_t)) : 0;
}

static inline uint64_t ds4_moe_compare_stream_peak_bytes(uint64_t triplet, uint32_t slots, uint64_t page) {
    const uint64_t pack = ds4_moe_compare_stream_pack_bytes(triplet, slots);
    return pack ? ds4_moe_exact_stream_slot_bytes(pack, page, true) + 3ull * slots * DS4_MOE_EXACT_PREAD_TASK_BYTES : 0;
}

#endif

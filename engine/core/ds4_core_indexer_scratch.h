#ifndef DS4_CORE_INDEXER_SCRATCH_H
#define DS4_CORE_INDEXER_SCRATCH_H

#include <stdint.h>

enum { DS4_INDEXER_SCRATCH_MIN = 16384 };

static inline uint64_t ds4_indexer_scratch_capacity(uint64_t bytes) {
    if (!bytes) return 0;
    uint64_t cap = DS4_INDEXER_SCRATCH_MIN;
    while (cap < bytes) cap *= 2u;
    return cap;
}

static inline uint64_t ds4_indexer_scratch_growth_peak(uint64_t bytes) {
    const uint64_t cap = ds4_indexer_scratch_capacity(bytes);
    return cap ? 2u * cap - DS4_INDEXER_SCRATCH_MIN : 0;
}

#endif

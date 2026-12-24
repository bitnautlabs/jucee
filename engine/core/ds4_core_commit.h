#ifndef DS4_CORE_COMMIT_H
#define DS4_CORE_COMMIT_H

#include <stdbool.h>
#include <stdint.h>

static inline bool ds4_core_commit_after(uint32_t il, uint32_t first, uint32_t every) {
    return every != 0u && il + 1u > first && (il + 1u - first) % every == 0u;
}

#endif

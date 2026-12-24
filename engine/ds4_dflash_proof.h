#ifndef DS4_DFLASH_PROOF_H
#define DS4_DFLASH_PROOF_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

bool ds4_restore_diag_init(void);
bool ds4_restore_diag_owned_launch(void);
bool ds4_restore_diag_route_request(const char *request_id);
FILE *ds4_restore_diag_stage_open(void);
extern bool ds4_restore_diag_ready;
static inline bool ds4_restore_diag_enabled(void) {
    return __atomic_load_n(&ds4_restore_diag_ready, __ATOMIC_ACQUIRE);
}

bool ds4_restore_diag_bind(const char *id, int slot);
void ds4_restore_diag_unbind(void);
extern __thread bool ds4_restore_diag_bound;
static inline bool ds4_restore_diag_request_active(void) {
    return ds4_restore_diag_enabled() && ds4_restore_diag_bound;
}
extern __thread uint64_t ds4_restore_diag_restore_id;
extern __thread uint64_t ds4_restore_diag_epoch;
static inline uint64_t ds4_restore_diag_request_epoch(void) {
    return ds4_restore_diag_request_active() ? ds4_restore_diag_epoch : 0;
}

bool ds4_restore_diag_admit(void);
void ds4_restore_diag_emit(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
void ds4_restore_diag_note(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
void ds4_restore_diag_fail(void);
bool ds4_restore_diag_seal(void);

#define DS4_RESTORE_DIAG_HASH_INIT UINT64_C(14695981039346656037)
static inline uint64_t ds4_restore_diag_hash_update(uint64_t hash, const void *bytes, size_t n) {
    const unsigned char *p = bytes;
    for (size_t i = 0; i < n; i++) hash = (hash ^ p[i]) * UINT64_C(1099511628211);
    return hash;
}

static inline uint64_t ds4_restore_diag_hash(const void *bytes, size_t n) {
    return ds4_restore_diag_hash_update(DS4_RESTORE_DIAG_HASH_INIT, bytes, n);
}

static inline uint64_t ds4_restore_diag_token_hash(const int *tokens, size_t n) {
    uint64_t hash = UINT64_C(1469598103934665603);
    for (size_t i = 0; i < n; i++) {
        uint32_t token = (uint32_t)tokens[i];
        for (unsigned shift = 0; shift != 32; shift += 8)
            hash = (hash ^ ((token >> shift) & 255u)) * UINT64_C(1099511628211);
    }
    return hash;
}

#endif

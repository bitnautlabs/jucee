#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ds4.h"
#include "ds4_gpu.h"

bool ds4_log_is_tty(FILE *fp) {
    (void)fp;
    return false;
}

static uint32_t g_rng = 0x2545f491u;

static float frand(void) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    return ((float)(g_rng & 0xffffffu) / 8388608.0f) - 1.0f;
}

static void require_ok(int ok, const char *what) {
    if (!ok) {
        fprintf(stderr, "%s failed\n", what);
        exit(1);
    }
}

static void require_eq(uint32_t got, uint32_t want, const char *what) {
    if (got != want) {
        fprintf(stderr, "%s: got %u, want %u\n", what, got, want);
        exit(1);
    }
}

static uint32_t ref_kept(const int32_t *tokens, const int32_t *argmax, uint32_t rows, const int32_t *stops,
                         uint32_t n_stops) {
    for (uint32_t r = 0; r < rows; r++) {
        bool stop = false;
        if (r + 1u < rows)
            for (uint32_t s = 0; s < n_stops; s++) stop = stop || tokens[r + 1u] == stops[s];
        if (r + 1u == rows || argmax[r] != tokens[r + 1u] || stop) return r + 1u;
    }
    return rows;
}

static void test_accept(void) {
    const uint32_t slots = 3u;
    const int32_t stops[2] = { 7, 9 };
    ds4_gpu_tensor *arena = ds4_gpu_tensor_alloc(DS4_GPU_ROUND_ARENA_WORDS * sizeof(uint32_t));
    ds4_gpu_tensor *ring = ds4_gpu_tensor_alloc((uint64_t)slots * DS4_GPU_ROUND_RING_WORDS * sizeof(uint32_t));
    ds4_gpu_tensor *gstops = ds4_gpu_tensor_alloc(sizeof(stops));
    require_ok(arena && ring && gstops && ds4_gpu_tensor_write(gstops, 0, stops, sizeof(stops)), "round buffers");
    uint32_t words[DS4_GPU_ROUND_ARENA_WORDS] = { 0 };
    words[0] = 1000u;
    require_ok(ds4_gpu_tensor_write(arena, 0, words, sizeof(words)), "arena init");
    const struct { uint32_t rows, miss; bool stop; } cases[] = {
        { 8, 0, false }, { 8, 8, false }, { 8, 3, false }, { 1, 1, false }, { 16, 16, false },
        { 16, 11, false }, { 6, 2, true }, { 2, 0, false },
    };
    uint32_t pos0 = 1000u, seq = 0u;
    uint32_t ring_want[3][DS4_GPU_ROUND_RING_WORDS];
    memset(ring_want, 0, sizeof(ring_want));
    for (uint32_t c = 0; c < sizeof(cases) / sizeof(cases[0]); c++) {
        const uint32_t rows = cases[c].rows;
        int32_t tokens[DS4_GPU_ROUND_MAX_ROWS] = { 0 }, argmax[DS4_GPU_ROUND_MAX_ROWS] = { 0 };
        for (uint32_t r = 0; r < rows; r++) tokens[r] = 100 + (int32_t)(c * 20u + r);
        for (uint32_t r = 0; r < rows; r++) argmax[r] = r + 1u < rows ? tokens[r + 1u] : 5000 + (int32_t)c;
        if (cases[c].miss < rows) argmax[cases[c].miss] = -3;
        if (cases[c].stop) tokens[cases[c].miss + 1u] = stops[1], argmax[cases[c].miss] = stops[1];
        require_ok(ds4_gpu_tensor_read(arena, 0, words, sizeof(words)), "arena read");
        words[1] = rows;
        memcpy(words + 8, tokens, sizeof(tokens));
        memcpy(words + 24, argmax, sizeof(argmax));
        require_ok(ds4_gpu_tensor_write(arena, 0, words, sizeof(words)), "arena write");
        require_ok(ds4_gpu_core_round_accept_tensor(arena, gstops, 2u, ring, slots), "round accept");
        const uint32_t kept = ref_kept(tokens, argmax, rows, stops, 2u);
        require_ok(ds4_gpu_tensor_read(arena, 0, words, sizeof(words)), "arena read back");
        char what[96];
        snprintf(what, sizeof(what), "case %u kept", c);
        require_eq(words[2], kept, what);
        snprintf(what, sizeof(what), "case %u next token", c);
        require_eq(words[3], (uint32_t)argmax[kept - 1u], what);
        snprintf(what, sizeof(what), "case %u drafter row", c);
        require_eq(words[4], kept - 1u, what);
        pos0 += kept;
        snprintf(what, sizeof(what), "case %u next position", c);
        require_eq(words[0], pos0, what);
        snprintf(what, sizeof(what), "case %u round count", c);
        require_eq(words[5], seq + 1u, what);
        uint32_t *slot = ring_want[seq % slots];
        memset(slot, 0, DS4_GPU_ROUND_RING_WORDS * sizeof(uint32_t));
        slot[0] = kept;
        slot[1] = (uint32_t)argmax[kept - 1u];
        for (uint32_t r = 0; r < kept; r++) slot[2u + r] = (uint32_t)tokens[r];
        seq++;
        uint32_t got[3][DS4_GPU_ROUND_RING_WORDS];
        require_ok(ds4_gpu_tensor_read(ring, 0, got, sizeof(got)), "ring read");
        const uint32_t s = (seq - 1u) % slots;
        for (uint32_t i = 0; i < 2u + kept; i++) {
            snprintf(what, sizeof(what), "case %u ring slot %u word %u", c, s, i);
            require_eq(got[s][i], ring_want[s][i], what);
        }
    }
    ds4_gpu_tensor_free(gstops);
    ds4_gpu_tensor_free(ring);
    ds4_gpu_tensor_free(arena);
    printf("round accept: kept counts, stops, the arena's move and the ring's wrap as the host's rule has them\n");
}

static void test_kv_store_base(uint32_t n, uint32_t hk, uint32_t d, uint32_t cap, uint32_t base, uint32_t off,
                               bool ring) {
    const uint64_t in = (uint64_t)n * hk * d, cache = (uint64_t)hk * cap * d;
    float *kf = malloc(in * sizeof(float)), *vf = malloc(in * sizeof(float));
    uint16_t *poison = malloc(cache * 2u), *a = malloc(cache * 2u), *b = malloc(cache * 2u);
    require_ok(kf && vf && poison && a && b, "kv store allocation");
    for (uint64_t i = 0; i < in; i++) { kf[i] = frand(); vf[i] = frand(); }
    memset(poison, 0xa5, cache * 2u);
    ds4_gpu_tensor *k = ds4_gpu_tensor_alloc(in * 4u), *v = ds4_gpu_tensor_alloc(in * 4u);
    ds4_gpu_tensor *base_t = ds4_gpu_tensor_alloc(sizeof(uint32_t));
    ds4_gpu_tensor *kc[2], *vc[2];
    require_ok(k && v && base_t && ds4_gpu_tensor_write(k, 0, kf, in * 4u) && ds4_gpu_tensor_write(v, 0, vf, in * 4u) &&
               ds4_gpu_tensor_write(base_t, 0, &base, sizeof(base)), "kv store inputs");
    const bool fits = ring || base + off + n <= cap;
    for (int w = 0; w < 2; w++) {
        kc[w] = ds4_gpu_tensor_alloc(cache * 2u);
        vc[w] = ds4_gpu_tensor_alloc(cache * 2u);
        require_ok(kc[w] && vc[w] && ds4_gpu_tensor_write(kc[w], 0, poison, cache * 2u) &&
                   ds4_gpu_tensor_write(vc[w], 0, poison, cache * 2u), "kv caches");
    }
    require_ok(ds4_gpu_core_kv_store_at_tensor(kc[1], vc[1], k, v, n, hk, d, cap, off, ring, base_t), "kv store at base");
    if (fits) {
        require_ok(ds4_gpu_core_kv_store_tensor(kc[0], vc[0], k, v, n, hk, d, cap, base + off, ring), "kv store");
    } else {
        const uint32_t keep = base + off < cap ? cap - (base + off) : 0u;
        if (keep) {
            ds4_gpu_tensor *kv = ds4_gpu_tensor_view(k, 0, (uint64_t)keep * hk * d * 4u);
            ds4_gpu_tensor *vv = ds4_gpu_tensor_view(v, 0, (uint64_t)keep * hk * d * 4u);
            require_ok(kv && vv && ds4_gpu_core_kv_store_tensor(kc[0], vc[0], kv, vv, keep, hk, d, cap, base + off, false),
                       "kv store of the rows that fit");
            ds4_gpu_tensor_free(vv); ds4_gpu_tensor_free(kv);
        }
    }
    for (int c = 0; c < 2; c++) {
        require_ok(ds4_gpu_tensor_read(c ? vc[0] : kc[0], 0, a, cache * 2u) &&
                   ds4_gpu_tensor_read(c ? vc[1] : kc[1], 0, b, cache * 2u), "kv caches read");
        if (memcmp(a, b, cache * 2u) != 0) {
            fprintf(stderr, "kv store at a base: %s cache differs (n %u cap %u base %u off %u ring %d)\n",
                    c ? "value" : "key", n, cap, base, off, ring);
            exit(1);
        }
    }
    for (int w = 0; w < 2; w++) { ds4_gpu_tensor_free(kc[w]); ds4_gpu_tensor_free(vc[w]); }
    ds4_gpu_tensor_free(base_t); ds4_gpu_tensor_free(v); ds4_gpu_tensor_free(k);
    free(b); free(a); free(poison); free(vf); free(kf);
}

int main(void) {
    require_ok(ds4_gpu_init(), "GPU initialization");
    printf("GPU-side round tests\n");
    test_accept();
    test_kv_store_base(8, 4, 128, 64, 20, 3, false);
    test_kv_store_base(16, 8, 64, 256, 200, 0, false);
    test_kv_store_base(8, 4, 128, 32, 27, 2, true);
    test_kv_store_base(8, 4, 128, 64, 60, 0, false);
    printf("kv store at a GPU base: the caches equal the host position's, rows past the end dropped\n");
    printf("all GPU-side round tests passed\n");
    return 0;
}

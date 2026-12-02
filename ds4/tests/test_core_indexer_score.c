#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "ds4.h"
#include "ds4_gpu.h"

bool ds4_log_is_tty(FILE *fp) {
    (void)fp;
    return false;
}

enum { POOL = 4, HEADS = 32, DIM = 128, MAX_TOKENS = 7, SENTINEL_FLOATS = 64 };
enum { ARM_NEW, ARM_OLD, ARMS };
#define MAX_CONTEXT 131084u
#define POISON_BITS 0x7fc0deadu
#define SENTINEL_BITS 0x4640e400u

static const char *const arm_names[ARMS] = {"rows heads", "rows direct"};
static const uint32_t g_contexts[] = {1024, 8192, 8204, 32768, 32780, 65536, 65548, 131072, MAX_CONTEXT};
static const uint32_t g_key_formats[] = {DS4_GPU_INDEX_KEYS_F16, DS4_GPU_INDEX_KEYS_F32};
static uint64_t g_rng = 0x9e3779b97f4a7c15ull;

static uint32_t next_u32(void) {
    g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17;
    return (uint32_t)(g_rng >> 32);
}

static float rnd(void) {
    return (float)((double)next_u32() / 4294967296.0 * 2.0 - 1.0);
}

static double now_seconds(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec / 1e9;
}

static void require(bool ok, const char *what) {
    if (!ok) {
        printf("FAIL: %s\n", what);
        exit(1);
    }
}

static void set_arm(int arm) {
    if (arm == ARM_OLD) setenv("DS4_METAL_DISABLE_INDEXER_ROWS_HEADS", "1", 1);
    else unsetenv("DS4_METAL_DISABLE_INDEXER_ROWS_HEADS");
}

static uint32_t float_bits(float v) {
    uint32_t b;
    memcpy(&b, &v, sizeof(b));
    return b;
}

static float bits_float(uint32_t b) {
    float v;
    memcpy(&v, &b, sizeof(v));
    return v;
}

static const char *key_format_name(uint32_t key_format) {
    return key_format == DS4_GPU_INDEX_KEYS_F16 ? "F16" : "F32";
}

static float key_value(uint32_t pattern, uint64_t i) {
    const float v = rnd();
    switch (pattern) {
    case 0: return v;
    case 1: return (i % 128u) < 64u ? fabsf(v) : -fabsf(v);
    case 2: return i % 5u == 0u ? 0.0f : v * 64.0f;
    default: return roundf(v * 4.0f) / 4.0f;
    }
}

typedef struct {
    ds4_gpu_tensor *keys, *q, *w, *scores;
    float *host_keys;
    __fp16 *host_keys_f16;
    uint32_t *out[ARMS];
} inputs;

static void fill(inputs *in, uint32_t pooled_rows, uint32_t pattern) {
    float q[MAX_TOKENS * HEADS * DIM], w[MAX_TOKENS * HEADS];
    const uint64_t n = (uint64_t)pooled_rows * DIM;
    for (uint64_t i = 0; i < n; i++) {
        in->host_keys[i] = key_value(pattern, i);
        in->host_keys_f16[i] = (__fp16)in->host_keys[i];
    }
    for (size_t i = 0; i < sizeof(q) / sizeof(*q); i++) q[i] = pattern == 3u ? roundf(rnd() * 4.0f) / 4.0f : rnd();
    for (size_t i = 0; i < sizeof(w) / sizeof(*w); i++) w[i] = pattern == 2u && i % 3u == 0u ? -0.0f : rnd();
    require(ds4_gpu_tensor_write(in->q, 0, q, sizeof(q)) != 0 && ds4_gpu_tensor_write(in->w, 0, w, sizeof(w)) != 0,
            "write queries and weights");
}

static void upload_keys(inputs *in, uint32_t pooled_rows, uint32_t key_format) {
    const uint64_t n = (uint64_t)pooled_rows * DIM;
    if (key_format == DS4_GPU_INDEX_KEYS_F16)
        require(ds4_gpu_tensor_write(in->keys, 0, in->host_keys_f16, n * sizeof(__fp16)) != 0, "write F16 keys");
    else
        require(ds4_gpu_tensor_write(in->keys, 0, in->host_keys, n * sizeof(float)) != 0, "write F32 keys");
}

static float scale(void) {
    return 1.0f / sqrtf((float)(DIM * HEADS));
}

static void score(inputs *in, uint32_t context, uint32_t tokens, uint32_t key_format) {
    require(ds4_gpu_core_indexer_scores_batch_tensor(in->scores, in->q, in->w, in->keys, context / POOL, tokens,
                                                     context - tokens, POOL, HEADS, DIM, scale(),
                                                     key_format) != 0,
            "indexer scores");
}

static void run_arms(inputs *in, uint32_t context, uint32_t tokens, uint32_t key_format, uint32_t pattern) {
    const uint32_t rows = context / POOL;
    const uint64_t n = (uint64_t)tokens * rows;
    for (int arm = 0; arm < ARMS; arm++) {
        uint32_t *out = in->out[arm];
        for (uint64_t i = 0; i < n; i++) out[i] = POISON_BITS;
        for (uint32_t i = 0; i < SENTINEL_FLOATS; i++) out[n + i] = SENTINEL_BITS;
        require(ds4_gpu_tensor_write(in->scores, 0, out, (n + SENTINEL_FLOATS) * sizeof(float)) != 0,
                "poison scores");
        set_arm(arm);
        score(in, context, tokens, key_format);
        require(ds4_gpu_tensor_read(in->scores, 0, out, (n + SENTINEL_FLOATS) * sizeof(float)) != 0, "read scores");
        for (uint32_t i = 0; i < SENTINEL_FLOATS; i++) {
            if (out[n + i] != SENTINEL_BITS) {
                printf("FAIL: context=%u tokens=%u keys=%s pattern=%u: %s wrote past its scores\n", context, tokens,
                       key_format_name(key_format), pattern, arm_names[arm]);
                exit(1);
            }
        }
    }
    set_arm(ARM_NEW);
    const uint32_t *got = in->out[ARM_NEW], *want = in->out[ARM_OLD];
    for (uint64_t i = 0; i < n; i++) {
        const uint32_t t = (uint32_t)(i / rows), row = (uint32_t)(i % rows);
        if (got[i] != want[i] || got[i] == POISON_BITS) {
            printf("FAIL: context=%u tokens=%u keys=%s pattern=%u token=%u row=%u: got 0x%08x (%.9g), "
                   "want 0x%08x (%.9g)%s\n",
                   context, tokens, key_format_name(key_format), pattern, t, row, got[i], bits_float(got[i]),
                   want[i], bits_float(want[i]), got[i] == POISON_BITS ? ", left unwritten" : "");
            exit(1);
        }
        const uint32_t visible = (context - tokens + t + 1u) / POOL;
        if ((row >= visible) != (got[i] == float_bits(-INFINITY))) {
            printf("FAIL: context=%u tokens=%u keys=%s pattern=%u token=%u row=%u: 0x%08x where %u rows are "
                   "visible\n",
                   context, tokens, key_format_name(key_format), pattern, t, row, got[i], visible);
            exit(1);
        }
    }
}

static void check(inputs *in) {
    uint64_t cases = 0;
    for (size_t ci = 0; ci < sizeof(g_contexts) / sizeof(*g_contexts); ci++) {
        const uint32_t context = g_contexts[ci];
        for (uint32_t pattern = 0; pattern < 4u; pattern++) {
            fill(in, context / POOL, pattern);
            for (size_t fi = 0; fi < sizeof(g_key_formats) / sizeof(*g_key_formats); fi++) {
                const uint32_t key_format = g_key_formats[fi];
                upload_keys(in, context / POOL, key_format);
                for (uint32_t tokens = 1; tokens <= MAX_TOKENS; tokens++) {
                    run_arms(in, context, tokens, key_format, pattern);
                    cases++;
                }
            }
        }
        printf("GLM-5.3 Flash context=%u: %u pooled rows, 1-%u verify rows, F16 and F32 keys, four inputs: PASS\n",
               context, context / POOL, MAX_TOKENS);
    }
    printf("indexer scores: %llu cases, rows heads equals rows direct bit for bit: PASS\n",
           (unsigned long long)cases);
}

static double time_arm(int arm, inputs *in, uint32_t context, uint32_t tokens) {
    enum { CALLS = 40, REPS = 7 };
    double best = 1e30;
    set_arm(arm);
    for (int rep = 0; rep < REPS; rep++) {
        const double begin = now_seconds();
        require(ds4_gpu_begin_commands() != 0, "begin commands");
        for (int call = 0; call < CALLS; call++) score(in, context, tokens, DS4_GPU_INDEX_KEYS_F16);
        require(ds4_gpu_end_commands() != 0 && ds4_gpu_synchronize() != 0, "end commands");
        const double us = (now_seconds() - begin) * 1e6 / CALLS;
        if (us < best) best = us;
    }
    set_arm(ARM_NEW);
    return best;
}

static void time_shapes(inputs *in) {
    static const uint32_t contexts[] = {8192, 32768, 65536};
    for (size_t ci = 0; ci < sizeof(contexts) / sizeof(*contexts); ci++) {
        const uint32_t context = contexts[ci];
        fill(in, context / POOL, 0);
        upload_keys(in, context / POOL, DS4_GPU_INDEX_KEYS_F16);
        for (uint32_t tokens = 1; tokens <= 4u; tokens++) {
            const double old_us = time_arm(ARM_OLD, in, context, tokens);
            const double new_us = time_arm(ARM_NEW, in, context, tokens);
            printf("GLM-5.3 Flash context=%u, %u pooled rows, %u verify row%s: rows direct %.1f us, rows heads "
                   "%.1f us a call\n",
                   context, context / POOL, tokens, tokens == 1 ? "" : "s", old_us, new_us);
        }
    }
}

int main(void) {
    require(ds4_gpu_init() != 0, "GPU init");
    const uint64_t max_rows = MAX_CONTEXT / POOL;
    const uint64_t score_words = (uint64_t)MAX_TOKENS * max_rows + SENTINEL_FLOATS;
    inputs in = {
        .keys = ds4_gpu_tensor_alloc(max_rows * DIM * sizeof(float)),
        .q = ds4_gpu_tensor_alloc((uint64_t)MAX_TOKENS * HEADS * DIM * sizeof(float)),
        .w = ds4_gpu_tensor_alloc((uint64_t)MAX_TOKENS * HEADS * sizeof(float)),
        .scores = ds4_gpu_tensor_alloc(score_words * sizeof(float)),
        .host_keys = malloc(max_rows * DIM * sizeof(float)),
        .host_keys_f16 = malloc(max_rows * DIM * sizeof(__fp16)),
        .out = {malloc(score_words * sizeof(uint32_t)), malloc(score_words * sizeof(uint32_t))},
    };
    require(in.keys && in.q && in.w && in.scores && in.host_keys && in.host_keys_f16 && in.out[0] && in.out[1],
            "allocate");
    check(&in);
    time_shapes(&in);
    printf("ok: the indexer's verify-row scores split by heads are the row kernel's, bit for bit\n");
    ds4_gpu_tensor_free(in.keys); ds4_gpu_tensor_free(in.q); ds4_gpu_tensor_free(in.w);
    ds4_gpu_tensor_free(in.scores);
    free(in.host_keys); free(in.host_keys_f16); free(in.out[0]); free(in.out[1]);
    return 0;
}

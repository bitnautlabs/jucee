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

enum { POOL = 4, HEADS = 32, DIM = 128, TOP_K = 512, MAX_ROWS = 17, MAX_WIDTH = 32768, VERIFY_ROWS = 3 };
enum { ARM_NEW, ARM_OLD, ARM_MERGES, ARMS };
#define POISON (-7)
#define DENSE_LIMIT 2051u
#define SELECT_MIN 16384u
#define PATTERN_SUBNORMAL 7u

static const char *const arm_names[ARMS] = {"shared rank", "rank", "merges"};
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
    if (arm == ARM_OLD) setenv("DS4_METAL_DISABLE_TOPK_RANK_SHARED", "1", 1);
    else unsetenv("DS4_METAL_DISABLE_TOPK_RANK_SHARED");
    if (arm == ARM_MERGES) setenv("DS4_METAL_DISABLE_TOPK_RANK", "1", 1);
    else unsetenv("DS4_METAL_DISABLE_TOPK_RANK");
}

static int32_t g_out[ARMS][MAX_ROWS * TOP_K + 1];

static void run_arms(ds4_gpu_tensor *selected, ds4_gpu_tensor *scores, uint32_t width, uint32_t rows,
                     uint32_t k, const char *what, bool against_merges) {
    const uint64_t n = (uint64_t)rows * k;
    for (int arm = 0; arm < ARMS; arm++) {
        for (uint64_t i = 0; i <= n; i++) g_out[arm][i] = POISON;
        require(ds4_gpu_tensor_write(selected, 0, g_out[arm], (n + 1) * sizeof(int32_t)) != 0, "poison selected");
        set_arm(arm);
        require(ds4_gpu_indexer_topk_tensor(selected, scores, width, rows, k) != 0, "indexer top-k");
        require(ds4_gpu_tensor_read(selected, 0, g_out[arm], (n + 1) * sizeof(int32_t)) != 0, "read selected");
        if (g_out[arm][n] != POISON) {
            printf("FAIL: %s width=%u rows=%u k=%u: the %s path wrote past its rows\n", what, width, rows, k,
                   arm_names[arm]);
            exit(1);
        }
    }
    set_arm(ARM_NEW);
    for (uint64_t i = 0; i < n; i++) {
        if (g_out[ARM_NEW][i] != g_out[ARM_OLD][i] ||
            (against_merges && g_out[ARM_NEW][i] != g_out[ARM_MERGES][i])) {
            printf("FAIL: %s width=%u rows=%u k=%u row=%llu place=%llu: shared rank %d, rank %d, merges %d\n",
                   what, width, rows, k, (unsigned long long)(i / k), (unsigned long long)(i % k),
                   g_out[ARM_NEW][i], g_out[ARM_OLD][i], g_out[ARM_MERGES][i]);
            exit(1);
        }
    }
}

static float pattern_value(uint32_t pattern, uint32_t width, uint32_t rows, uint32_t t, uint32_t i) {
    const float v = rnd();
    switch (pattern) {
    case 0: return v;
    case 1: return (float)(i % 7);
    case 2: return 1.0f;
    case 3: return i % 97 == 0 ? fabsf(v) + 1.0f : ((i & 1) ? -0.0f : 0.0f);
    case 4: return (float)i * 0.001f;
    case 5: return -(float)i * 0.001f;
    case 6: return i % 1031 == 0 ? v : -INFINITY;
    case 7: return ldexpf(v, -130);
    case 8: return v > 0.4f ? v * rnd() : 0.0f;
    case 9: return i + (rows - 1u - t) >= width ? -INFINITY : v;
    case 10: return roundf(v * 8.0f) / 8.0f;
    default: return (i % 4099 == 0) ? INFINITY : (i % 4091 == 0) ? -INFINITY : v;
    }
}

static void check_patterns(ds4_gpu_tensor *scores, ds4_gpu_tensor *selected, float *host) {
    static const uint32_t widths[] = {1025, 1875, 2048, 2049, 3072, 4097, 6145, 8192, 10000, 16383, 16384, 32768};
    static const uint32_t row_counts[] = {1, 2, 3, 8, 16, 17};
    static const uint32_t ks[] = {1, 31, TOP_K};
    enum { PATTERNS = 12 };
    uint64_t cases = 0;
    for (size_t wi = 0; wi < sizeof(widths) / sizeof(*widths); wi++) {
        const uint32_t width = widths[wi];
        for (size_t ri = 0; ri < sizeof(row_counts) / sizeof(*row_counts); ri++) {
            const uint32_t rows = row_counts[ri];
            for (uint32_t pattern = 0; pattern < PATTERNS; pattern++) {
                for (uint32_t t = 0; t < rows; t++)
                    for (uint32_t i = 0; i < width; i++)
                        host[(uint64_t)t * width + i] = pattern_value(pattern, width, rows, t, i);
                require(ds4_gpu_tensor_write(scores, 0, host, (uint64_t)rows * width * sizeof(float)) != 0,
                        "write scores");
                for (size_t ki = 0; ki < sizeof(ks) / sizeof(*ks); ki++) {
                    char what[64];
                    snprintf(what, sizeof(what), "pattern %u", pattern);
                    run_arms(selected, scores, width, rows, ks[ki], what,
                             width < SELECT_MIN || pattern != PATTERN_SUBNORMAL);
                    cases++;
                }
            }
        }
    }
    printf("top-k patterns: %llu cases, the shared rank's indices in the rank kernel's and the merges' places: PASS\n",
           (unsigned long long)cases);
}

static int32_t g_net[2][MAX_ROWS * TOP_K + 1];

static void set_shuffle(bool on) {
    if (on) unsetenv("DS4_METAL_DISABLE_TOPK_SHUFFLE");
    else setenv("DS4_METAL_DISABLE_TOPK_SHUFFLE", "1", 1);
}

static void run_networks(ds4_gpu_tensor *selected, ds4_gpu_tensor *scores, uint32_t width, uint32_t rows,
                         uint32_t k, const char *what) {
    const uint64_t n = (uint64_t)rows * k;
    for (int net = 0; net < 2; net++) {
        for (uint64_t i = 0; i <= n; i++) g_net[net][i] = POISON;
        require(ds4_gpu_tensor_write(selected, 0, g_net[net], (n + 1) * sizeof(int32_t)) != 0, "poison selected");
        set_shuffle(net == 0);
        require(ds4_gpu_indexer_topk_tensor(selected, scores, width, rows, k) != 0, "indexer top-k");
        require(ds4_gpu_tensor_read(selected, 0, g_net[net], (n + 1) * sizeof(int32_t)) != 0, "read selected");
        if (g_net[net][n] != POISON) {
            printf("FAIL: %s width=%u rows=%u k=%u: the %s network wrote past its rows\n", what, width, rows, k,
                   net == 0 ? "shuffle" : "threadgroup");
            exit(1);
        }
    }
    set_shuffle(true);
    for (uint64_t i = 0; i < n; i++) {
        if (g_net[0][i] != g_net[1][i] || g_net[0][i] < 0 || (uint32_t)g_net[0][i] >= width) {
            printf("FAIL: %s width=%u rows=%u k=%u row=%llu place=%llu: shuffle %d, threadgroup %d\n",
                   what, width, rows, k, (unsigned long long)(i / k), (unsigned long long)(i % k),
                   g_net[0][i], g_net[1][i]);
            exit(1);
        }
    }
}

static void check_networks(ds4_gpu_tensor *scores, ds4_gpu_tensor *selected, float *host) {
    static const uint32_t widths[] = {1, 2, 3, 6, 8, 31, 32, 33, 64, 128, 160, 255, 256, 257, 384, 512, 1000,
                                      1024, 1025, 2048, 4097, 8192, 16383, 16384, 32768};
    static const uint32_t row_counts[] = {1, 2, 3, 16, 17};
    static const uint32_t ks[] = {1, 6, 8, 10, 31, TOP_K};
    enum { PATTERNS = 12, VOCAB = 129280 };
    uint64_t cases = 0;
    for (size_t wi = 0; wi < sizeof(widths) / sizeof(*widths); wi++) {
        const uint32_t width = widths[wi];
        for (size_t ri = 0; ri < sizeof(row_counts) / sizeof(*row_counts); ri++) {
            const uint32_t rows = row_counts[ri];
            for (uint32_t pattern = 0; pattern < PATTERNS; pattern++) {
                for (uint32_t t = 0; t < rows; t++)
                    for (uint32_t i = 0; i < width; i++)
                        host[(uint64_t)t * width + i] = pattern_value(pattern, width, rows, t, i);
                require(ds4_gpu_tensor_write(scores, 0, host, (uint64_t)rows * width * sizeof(float)) != 0,
                        "write scores");
                for (size_t ki = 0; ki < sizeof(ks) / sizeof(*ks); ki++) {
                    if (ks[ki] > width) continue;
                    char what[64];
                    snprintf(what, sizeof(what), "pattern %u", pattern);
                    run_networks(selected, scores, width, rows, ks[ki], what);
                    cases++;
                }
            }
        }
    }
    for (uint32_t pattern = 0; pattern < PATTERNS; pattern++) {
        for (uint32_t i = 0; i < VOCAB; i++) host[i] = pattern_value(pattern, VOCAB, 1, 0, i);
        require(ds4_gpu_tensor_write(scores, 0, host, (uint64_t)VOCAB * sizeof(float)) != 0, "write logits");
        run_networks(selected, scores, VOCAB, 1, 1, "vocabulary argmax");
        cases++;
    }
    printf("top-k sort networks: %llu cases, router widths 1-1024, indexer widths to 32768 and the %u-entry "
           "vocabulary argmax, the shuffle network's indices the threadgroup network's: PASS\n",
           (unsigned long long)cases, (unsigned)VOCAB);
}

static double time_network(bool shuffle, ds4_gpu_tensor *selected, ds4_gpu_tensor *scores, uint32_t width,
                           uint32_t rows, uint32_t k) {
    enum { CALLS = 40, REPS = 7 };
    double best = 1e30;
    set_shuffle(shuffle);
    for (int rep = 0; rep < REPS; rep++) {
        const double begin = now_seconds();
        require(ds4_gpu_begin_commands() != 0, "begin commands");
        for (int call = 0; call < CALLS; call++)
            require(ds4_gpu_indexer_topk_tensor(selected, scores, width, rows, k) != 0, "timed top-k");
        require(ds4_gpu_end_commands() != 0 && ds4_gpu_synchronize() != 0, "end commands");
        const double us = (now_seconds() - begin) * 1e6 / CALLS;
        if (us < best) best = us;
    }
    set_shuffle(true);
    return best;
}

static void time_networks(ds4_gpu_tensor *scores, ds4_gpu_tensor *selected, float *host) {
    static const struct { uint32_t width, rows, k; } shapes[] = {
        {256, 17, 6}, {384, 17, 8}, {512, 17, 10}, {1024, 17, TOP_K}, {8192, 17, TOP_K}, {16383, 17, TOP_K},
    };
    for (size_t s = 0; s < sizeof(shapes) / sizeof(*shapes); s++) {
        const uint64_t n = (uint64_t)shapes[s].width * shapes[s].rows;
        for (uint64_t i = 0; i < n; i++) host[i] = rnd();
        require(ds4_gpu_tensor_write(scores, 0, host, n * sizeof(float)) != 0, "write scores");
        const double tg_us = time_network(false, selected, scores, shapes[s].width, shapes[s].rows, shapes[s].k);
        const double sh_us = time_network(true, selected, scores, shapes[s].width, shapes[s].rows, shapes[s].k);
        printf("top %u of %u, %u rows: threadgroup network %.1f us, shuffle network %.1f us a call\n",
               shapes[s].k, shapes[s].width, shapes[s].rows, tg_us, sh_us);
    }
}

typedef struct {
    ds4_gpu_tensor *keys, *q, *w, *scores, *selected;
} glm_inputs;

static void glm_fill(glm_inputs *in, uint32_t pooled_rows) {
    __fp16 *k = malloc((size_t)pooled_rows * DIM * sizeof(__fp16));
    float q[VERIFY_ROWS * HEADS * DIM], w[VERIFY_ROWS * HEADS];
    require(k != NULL, "allocate keys");
    for (uint64_t i = 0; i < (uint64_t)pooled_rows * DIM; i++) k[i] = (__fp16)rnd();
    for (size_t i = 0; i < sizeof(q) / sizeof(*q); i++) q[i] = rnd();
    for (size_t i = 0; i < sizeof(w) / sizeof(*w); i++) w[i] = rnd();
    require(ds4_gpu_tensor_write(in->keys, 0, k, (uint64_t)pooled_rows * DIM * sizeof(__fp16)) != 0 &&
            ds4_gpu_tensor_write(in->q, 0, q, sizeof(q)) != 0 && ds4_gpu_tensor_write(in->w, 0, w, sizeof(w)) != 0,
            "write GLM indexer inputs");
    free(k);
}

static float glm_scale(void) {
    return 1.0f / sqrtf((float)(DIM * HEADS));
}

static void glm_score_decode(glm_inputs *in, uint32_t n) {
    require(ds4_gpu_core_indexer_score_one_tensor(in->scores, in->q, in->w, in->keys, n / POOL, HEADS, DIM,
                                                  glm_scale(), DS4_GPU_INDEX_KEYS_F16) != 0, "GLM decode scores");
}

static void glm_score_verify(glm_inputs *in, uint32_t n) {
    require(ds4_gpu_core_indexer_scores_batch_tensor(in->scores, in->q, in->w, in->keys, n / POOL, VERIFY_ROWS,
                                                     n - VERIFY_ROWS, POOL, HEADS, DIM, glm_scale(),
                                                     DS4_GPU_INDEX_KEYS_F16) != 0, "GLM verify scores");
}

static const uint32_t g_glm_contexts[] = {1024, 8192, 32768, 65536, 131072};

static void check_glm_shapes(glm_inputs *in) {
    for (size_t ni = 0; ni < sizeof(g_glm_contexts) / sizeof(*g_glm_contexts); ni++) {
        const uint32_t n = g_glm_contexts[ni];
        if (n <= DENSE_LIMIT) {
            printf("GLM-5.3 Flash N=%u: %u visible rows <= %u, decode attends every row and selects none\n",
                   n, n, DENSE_LIMIT);
            continue;
        }
        for (int round = 0; round < 4; round++) {
            glm_fill(in, n / POOL);
            glm_score_decode(in, n);
            run_arms(in->selected, in->scores, n / POOL, 1, TOP_K, "GLM decode", true);
            glm_score_verify(in, n);
            run_arms(in->selected, in->scores, n / POOL, VERIFY_ROWS, TOP_K, "GLM verify", true);
        }
        printf("GLM-5.3 Flash N=%u: top %u of %u pooled scores, decode and %u verify rows, four inputs: PASS\n",
               n, TOP_K, n / POOL, VERIFY_ROWS);
    }
}

static double time_arm(int arm, ds4_gpu_tensor *selected, ds4_gpu_tensor *scores, uint32_t width, uint32_t rows) {
    enum { CALLS = 40, REPS = 7 };
    double best = 1e30;
    set_arm(arm);
    for (int rep = 0; rep < REPS; rep++) {
        const double begin = now_seconds();
        require(ds4_gpu_begin_commands() != 0, "begin commands");
        for (int call = 0; call < CALLS; call++)
            require(ds4_gpu_indexer_topk_tensor(selected, scores, width, rows, TOP_K) != 0, "timed top-k");
        require(ds4_gpu_end_commands() != 0 && ds4_gpu_synchronize() != 0, "end commands");
        const double us = (now_seconds() - begin) * 1e6 / CALLS;
        if (us < best) best = us;
    }
    set_arm(ARM_NEW);
    return best;
}

static void time_glm_shapes(glm_inputs *in) {
    for (size_t ni = 0; ni < sizeof(g_glm_contexts) / sizeof(*g_glm_contexts); ni++) {
        const uint32_t n = g_glm_contexts[ni];
        if (n <= DENSE_LIMIT) continue;
        glm_fill(in, n / POOL);
        for (uint32_t rows = 1; rows <= VERIFY_ROWS; rows += VERIFY_ROWS - 1) {
            if (rows == 1) glm_score_decode(in, n);
            else glm_score_verify(in, n);
            const double old_us = time_arm(ARM_OLD, in->selected, in->scores, n / POOL, rows);
            const double new_us = time_arm(ARM_NEW, in->selected, in->scores, n / POOL, rows);
            printf("GLM-5.3 Flash N=%u, top %u of %u, %u row%s: rank %.1f us, shared rank %.1f us a call\n",
                   n, TOP_K, n / POOL, rows, rows == 1 ? "" : "s", old_us, new_us);
        }
    }
}

int main(void) {
    require(ds4_gpu_init() != 0, "GPU init");
    float *host = malloc((size_t)MAX_ROWS * MAX_WIDTH * sizeof(float));
    ds4_gpu_tensor *scores = ds4_gpu_tensor_alloc((uint64_t)MAX_ROWS * MAX_WIDTH * sizeof(float));
    ds4_gpu_tensor *selected = ds4_gpu_tensor_alloc(((uint64_t)MAX_ROWS * TOP_K + 1) * sizeof(int32_t));
    const uint32_t max_pooled = g_glm_contexts[sizeof(g_glm_contexts) / sizeof(*g_glm_contexts) - 1] / POOL;
    glm_inputs in = {
        .keys = ds4_gpu_tensor_alloc((uint64_t)max_pooled * DIM * sizeof(__fp16)),
        .q = ds4_gpu_tensor_alloc((uint64_t)VERIFY_ROWS * HEADS * DIM * sizeof(float)),
        .w = ds4_gpu_tensor_alloc((uint64_t)VERIFY_ROWS * HEADS * sizeof(float)),
        .scores = ds4_gpu_tensor_alloc((uint64_t)VERIFY_ROWS * max_pooled * sizeof(float)),
        .selected = selected,
    };
    require(host && scores && selected && in.keys && in.q && in.w && in.scores, "allocate");
    check_patterns(scores, selected, host);
    check_networks(scores, selected, host);
    check_glm_shapes(&in);
    time_glm_shapes(&in);
    time_networks(scores, selected, host);
    printf("ok: the indexer top-k's shared rank gives the rank kernel's indices, and the shuffle network the "
           "threadgroup network's, bit for bit\n");
    ds4_gpu_tensor_free(in.keys); ds4_gpu_tensor_free(in.q); ds4_gpu_tensor_free(in.w);
    ds4_gpu_tensor_free(in.scores); ds4_gpu_tensor_free(selected); ds4_gpu_tensor_free(scores);
    free(host);
    return 0;
}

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

enum { RATIO = 4, HEADS = 64, DIM = 128, TOP_K = 512, TILE = 16, MAX_TOKENS = 4096, MAX_COMP = 20480 };
#define POISON_BITS 0x7fc0deadu
#define POISON_INDEX (-7)

typedef struct {
    uint32_t n_tokens;
    uint32_t pos0;
    uint32_t own0;
    uint32_t own_rows;
} shape;

static const shape g_shapes[] = {
    {4096, 0, 0, 512},
    {4096, 0, 512, 3584},
    {4096, 0, 1365, 1366},
    {2048, 2048, 0, 288},
    {2048, 2048, 288, 1760},
    {2048, 6144, 261, 1787},
    {613, 8192, 0, 86},
    {613, 8192, 86, 527},
    {1858, 32768, 0, 261},
    {1858, 32768, 261, 1597},
    {2046, 30720, 0, 682},
    {2046, 30720, 682, 682},
    {2046, 30720, 1364, 682},
    {2048, 79872, 1024, 1024},
    {2048, 79872, 0, 1024},
};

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

static void own_range(const shape *s, uint32_t *first, uint32_t *rows) {
    const uint32_t start = s->own0 / TILE * TILE;
    const uint32_t end = (s->own0 + s->own_rows + TILE - 1u) / TILE * TILE;
    const uint32_t last = end < s->n_tokens ? end : s->n_tokens;
    *first = start;
    *rows = last - start;
}

typedef struct {
    ds4_gpu_tensor *keys, *q, *w, *full_scores, *full_selected, *scores, *selected;
    float *host;
    uint32_t *bits_full, *bits_rows;
    int32_t *sel_full, *sel_rows;
} buffers;

static void fill(buffers *b, const shape *s, uint32_t n_comp) {
    for (uint64_t i = 0; i < (uint64_t)n_comp * DIM; i++) b->host[i] = rnd();
    require(ds4_gpu_tensor_write(b->keys, 0, b->host, (uint64_t)n_comp * DIM * sizeof(float)) != 0, "write keys");
    for (uint64_t i = 0; i < (uint64_t)s->n_tokens * HEADS * DIM; i++) b->host[i] = rnd();
    require(ds4_gpu_tensor_write(b->q, 0, b->host, (uint64_t)s->n_tokens * HEADS * DIM * sizeof(float)) != 0,
            "write q");
    for (uint64_t i = 0; i < (uint64_t)s->n_tokens * HEADS; i++) b->host[i] = rnd();
    require(ds4_gpu_tensor_write(b->w, 0, b->host, (uint64_t)s->n_tokens * HEADS * sizeof(float)) != 0, "write w");
}

static void poison(ds4_gpu_tensor *t, uint64_t words, uint32_t value, uint32_t *scratch) {
    for (uint64_t i = 0; i < words; i++) scratch[i] = value;
    require(ds4_gpu_tensor_write(t, 0, scratch, words * sizeof(uint32_t)) != 0, "poison");
}

static int score(ds4_gpu_tensor *scores, ds4_gpu_tensor *q, ds4_gpu_tensor *w, ds4_gpu_tensor *keys,
                 uint32_t n_comp, uint32_t rows, uint32_t pos0) {
    const float scale = 1.0f / sqrtf((float)(DIM * HEADS));
    return ds4_gpu_indexer_scores_decode_batch_tensor(scores, q, w, keys, n_comp, rows, pos0, HEADS, DIM, RATIO,
                                                      scale);
}

static void check_shape(buffers *b, const shape *s, uint64_t *visible_checked) {
    const uint32_t n_comp = (s->pos0 + s->n_tokens) / RATIO;
    uint32_t first = 0, rows = 0;
    own_range(s, &first, &rows);
    require(rows > TILE && rows < s->n_tokens, "the shape's own rows make a strict range past one tile");
    fill(b, s, n_comp);

    const uint64_t score_words = (uint64_t)s->n_tokens * n_comp;
    const uint64_t sel_words = (uint64_t)s->n_tokens * TOP_K;
    poison(b->full_scores, score_words, POISON_BITS, b->bits_full);
    require(score(b->full_scores, b->q, b->w, b->keys, n_comp, s->n_tokens, s->pos0) != 0, "full scores");
    if (s->pos0 == 0) {
        const float scale = 1.0f / sqrtf((float)(DIM * HEADS));
        poison(b->scores, score_words, POISON_BITS, b->bits_rows);
        require(ds4_gpu_indexer_scores_prefill_tensor(b->scores, b->q, b->w, b->keys, n_comp, s->n_tokens, HEADS,
                                                      DIM, RATIO, scale) != 0, "prefill scores");
        require(ds4_gpu_tensor_read(b->full_scores, 0, b->bits_full, score_words * 4u) != 0, "read full");
        require(ds4_gpu_tensor_read(b->scores, 0, b->bits_rows, score_words * 4u) != 0, "read prefill");
        require(memcmp(b->bits_full, b->bits_rows, score_words * 4u) == 0,
                "the prefill wrapper's scores equal the batch wrapper's at position 0");
    }
    require(ds4_gpu_indexer_topk_tensor(b->full_selected, b->full_scores, n_comp, s->n_tokens, TOP_K) != 0,
            "full top-k");

    poison(b->scores, score_words, POISON_BITS, b->bits_rows);
    poison(b->selected, sel_words, (uint32_t)POISON_INDEX, (uint32_t *)b->sel_rows);
    ds4_gpu_tensor *qv = ds4_gpu_tensor_view(b->q, (uint64_t)first * HEADS * DIM * sizeof(float),
                                             (uint64_t)rows * HEADS * DIM * sizeof(float));
    ds4_gpu_tensor *wv = ds4_gpu_tensor_view(b->w, (uint64_t)first * HEADS * sizeof(float),
                                             (uint64_t)rows * HEADS * sizeof(float));
    ds4_gpu_tensor *sv = ds4_gpu_tensor_view(b->scores, (uint64_t)first * n_comp * sizeof(float),
                                             (uint64_t)rows * n_comp * sizeof(float));
    ds4_gpu_tensor *kv = ds4_gpu_tensor_view(b->selected, (uint64_t)first * TOP_K * sizeof(int32_t),
                                             (uint64_t)rows * TOP_K * sizeof(int32_t));
    require(qv && wv && sv && kv, "views");
    require(score(sv, qv, wv, b->keys, n_comp, rows, s->pos0 + first) != 0, "own-row scores");
    require(ds4_gpu_indexer_topk_tensor(kv, sv, n_comp, rows, TOP_K) != 0, "own-row top-k");

    require(ds4_gpu_tensor_read(b->full_scores, 0, b->bits_full, score_words * 4u) != 0, "read full scores");
    require(ds4_gpu_tensor_read(b->scores, 0, b->bits_rows, score_words * 4u) != 0, "read own-row scores");
    require(ds4_gpu_tensor_read(b->full_selected, 0, b->sel_full, sel_words * 4u) != 0, "read full top-k");
    require(ds4_gpu_tensor_read(b->selected, 0, b->sel_rows, sel_words * 4u) != 0, "read own-row top-k");
    for (uint32_t t = 0; t < s->n_tokens; t++) {
        const bool own = t >= first && t < first + rows;
        const uint32_t visible = (s->pos0 + t + 1u) / RATIO < n_comp ? (s->pos0 + t + 1u) / RATIO : n_comp;
        for (uint32_t c = 0; c < n_comp; c++) {
            const uint64_t i = (uint64_t)t * n_comp + c;
            if (own && b->bits_rows[i] != b->bits_full[i]) {
                printf("FAIL: n_tokens=%u pos0=%u rows %u..%u: row %u comp %u scored %08x by its rows, %08x whole\n",
                       s->n_tokens, s->pos0, first, first + rows, t, c, b->bits_rows[i], b->bits_full[i]);
                exit(1);
            }
            if (!own && b->bits_rows[i] != POISON_BITS) {
                printf("FAIL: n_tokens=%u pos0=%u rows %u..%u: row %u comp %u written outside the rows\n",
                       s->n_tokens, s->pos0, first, first + rows, t, c);
                exit(1);
            }
            if (own && c >= visible) {
                float v;
                memcpy(&v, &b->bits_rows[i], sizeof(v));
                require(isinf(v) && v < 0.0f, "a compressed row past the row's position scores -inf");
                (*visible_checked)++;
            }
        }
        for (uint32_t k = 0; k < TOP_K; k++) {
            const uint64_t i = (uint64_t)t * TOP_K + k;
            if (own && b->sel_rows[i] != b->sel_full[i]) {
                printf("FAIL: n_tokens=%u pos0=%u rows %u..%u: row %u place %u selected %d by its rows, %d whole\n",
                       s->n_tokens, s->pos0, first, first + rows, t, k, b->sel_rows[i], b->sel_full[i]);
                exit(1);
            }
            if (!own && b->sel_rows[i] != POISON_INDEX) {
                printf("FAIL: n_tokens=%u pos0=%u rows %u..%u: row %u place %u selected outside the rows\n",
                       s->n_tokens, s->pos0, first, first + rows, t, k);
                exit(1);
            }
        }
    }

    enum { REPS = 5 };
    double whole = 1e30, own = 1e30;
    for (int rep = 0; rep < REPS; rep++) {
        double t0 = now_seconds();
        require(score(b->full_scores, b->q, b->w, b->keys, n_comp, s->n_tokens, s->pos0) != 0 &&
                ds4_gpu_indexer_topk_tensor(b->full_selected, b->full_scores, n_comp, s->n_tokens, TOP_K) != 0,
                "timed whole");
        double t1 = now_seconds();
        require(score(sv, qv, wv, b->keys, n_comp, rows, s->pos0 + first) != 0 &&
                ds4_gpu_indexer_topk_tensor(kv, sv, n_comp, rows, TOP_K) != 0, "timed rows");
        double t2 = now_seconds();
        if (t1 - t0 < whole) whole = t1 - t0;
        if (t2 - t1 < own) own = t2 - t1;
    }
    printf("n_tokens=%u pos0=%u n_comp=%u own rows %u..%u of %u: scores and top-k bit for bit, %.2f ms whole, "
           "%.2f ms its rows\n",
           s->n_tokens, s->pos0, n_comp, first, first + rows, s->n_tokens, whole * 1e3, own * 1e3);
    ds4_gpu_tensor_free(qv); ds4_gpu_tensor_free(wv); ds4_gpu_tensor_free(sv); ds4_gpu_tensor_free(kv);
}

int main(void) {
    require(ds4_gpu_init() != 0, "GPU init");
    const uint64_t max_q = (uint64_t)MAX_TOKENS * HEADS * DIM;
    const uint64_t max_scores = (uint64_t)MAX_TOKENS * MAX_COMP;
    const uint64_t max_sel = (uint64_t)MAX_TOKENS * TOP_K;
    buffers b = {
        .keys = ds4_gpu_tensor_alloc((uint64_t)MAX_COMP * DIM * sizeof(float)),
        .q = ds4_gpu_tensor_alloc(max_q * sizeof(float)),
        .w = ds4_gpu_tensor_alloc((uint64_t)MAX_TOKENS * HEADS * sizeof(float)),
        .full_scores = ds4_gpu_tensor_alloc(max_scores * sizeof(float)),
        .full_selected = ds4_gpu_tensor_alloc(max_sel * sizeof(int32_t)),
        .scores = ds4_gpu_tensor_alloc(max_scores * sizeof(float)),
        .selected = ds4_gpu_tensor_alloc(max_sel * sizeof(int32_t)),
        .host = malloc(max_q * sizeof(float)),
        .bits_full = malloc(max_scores * sizeof(uint32_t)),
        .bits_rows = malloc(max_scores * sizeof(uint32_t)),
        .sel_full = malloc(max_sel * sizeof(int32_t)),
        .sel_rows = malloc(max_sel * sizeof(int32_t)),
    };
    require(b.keys && b.q && b.w && b.full_scores && b.full_selected && b.scores && b.selected && b.host &&
            b.bits_full && b.bits_rows && b.sel_full && b.sel_rows, "allocate");
    uint64_t visible_checked = 0;
    for (size_t i = 0; i < sizeof(g_shapes) / sizeof(*g_shapes); i++) {
        require((g_shapes[i].pos0 + g_shapes[i].n_tokens) / RATIO <= MAX_COMP &&
                g_shapes[i].n_tokens <= MAX_TOKENS, "shape within the buffers");
        check_shape(&b, &g_shapes[i], &visible_checked);
    }
    require(visible_checked != 0, "the causal tail was reached");
    printf("ok: V4's indexer scores and top-k for a rank's own rows (on the 16-row tile) equal the whole chunk's, "
           "bit for bit, %llu masked entries checked\n", (unsigned long long)visible_checked);
    ds4_gpu_tensor_free(b.keys); ds4_gpu_tensor_free(b.q); ds4_gpu_tensor_free(b.w);
    ds4_gpu_tensor_free(b.full_scores); ds4_gpu_tensor_free(b.full_selected);
    ds4_gpu_tensor_free(b.scores); ds4_gpu_tensor_free(b.selected);
    free(b.host); free(b.bits_full); free(b.bits_rows); free(b.sel_full); free(b.sel_rows);
    return 0;
}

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

enum { RATIO = 4, TOP_K = 511, ROWS = 7, MAX_WIDTH = 16385, PATTERNS = 3 };
#define POISON (-7)
#define MASKED (-3.402823466e+38f)

static uint64_t g_rng = 0x2545f4914f6cdd1dull;

static uint32_t next_u32(void) {
    g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17;
    return (uint32_t)(g_rng >> 32);
}

static void require(bool ok, const char *what) {
    if (!ok) {
        printf("FAIL: %s\n", what);
        exit(1);
    }
}

static float tied_value(uint32_t pattern) {
    if (pattern == 0) return (float)(next_u32() % 3u) * 0.25f;
    if (pattern == 1) return 0.0f;
    return (float)((double)next_u32() / 4294967296.0);
}

static void fill_row(float *row, uint32_t valid, uint32_t width, uint32_t pattern) {
    for (uint32_t i = 0; i < width; i++) row[i] = i < valid ? tied_value(pattern) : MASKED;
}

static void pick(ds4_gpu_tensor *selected, ds4_gpu_tensor *scores, const float *host, uint32_t width,
                 uint32_t rows, uint32_t k, int32_t *out, bool causal_rows, uint32_t causal_start) {
    const uint64_t n = (uint64_t)rows * k;
    for (uint64_t i = 0; i <= n; i++) out[i] = POISON;
    require(ds4_gpu_tensor_write(selected, 0, out, (n + 1u) * sizeof(int32_t)) != 0, "poison selected");
    require(ds4_gpu_tensor_write(scores, 0, host, (uint64_t)rows * width * sizeof(float)) != 0, "write scores");
    require(causal_rows ? ds4_gpu_indexer_topk_rows_tensor(selected, scores, width, rows, k, causal_start, RATIO) != 0
                        : ds4_gpu_indexer_topk_tensor(selected, scores, width, rows, k) != 0,
            "indexer top-k");
    require(ds4_gpu_tensor_read(selected, 0, out, (n + 1u) * sizeof(int32_t)) != 0, "read selected");
    require(out[n] == POISON, "a top-k wrote past its rows");
}

static int32_t g_a[ROWS * TOP_K + 1], g_b[ROWS * TOP_K + 1];

static int width_pair(ds4_gpu_tensor *selected, ds4_gpu_tensor *scores, float *host, uint32_t narrow,
                      uint32_t pattern) {
    const uint32_t valid = narrow - 1u;
    float *wide = host + MAX_WIDTH;
    fill_row(host, valid, narrow, pattern);
    memcpy(wide, host, (size_t)narrow * sizeof(float));
    wide[narrow] = MASKED;
    pick(selected, scores, host, narrow, 1, TOP_K, g_a, false, 0);
    pick(selected, scores, wide, narrow + 1u, 1, TOP_K, g_b, false, 0);
    uint32_t order = 0, set = 0;
    for (uint32_t i = 0; i < TOP_K; i++) {
        require(g_a[i] >= 0 && (uint32_t)g_a[i] < valid && g_b[i] >= 0 && (uint32_t)g_b[i] < valid,
                "a width pair's pick is not one of its valid columns");
        if (g_a[i] != g_b[i]) order++;
        bool found = false;
        for (uint32_t j = 0; j < TOP_K && !found; j++) found = g_a[i] == g_b[j];
        if (!found) set++;
    }
    printf("{\"check\":\"width\",\"n_comp\":[%u,%u],\"valid\":%u,\"pattern\":%u,\"places_moved\":%u,"
           "\"picks_changed\":%u}\n", narrow, narrow + 1u, valid, pattern, order, set);
    return order != 0;
}

static int rows_form(ds4_gpu_tensor *selected, ds4_gpu_tensor *scores, float *host, uint32_t pos0,
                     uint32_t pattern) {
    const uint32_t width = (pos0 + ROWS) / RATIO;
    for (uint32_t r = 0; r < ROWS; r++)
        fill_row(host + (uint64_t)r * width, (pos0 + r) / RATIO, width, pattern);
    pick(selected, scores, host, width, ROWS, TOP_K, g_a, true, pos0 - 1u);
    uint32_t moved = 0;
    for (uint32_t r = 0; r < ROWS; r++) {
        pick(selected, scores, host + (uint64_t)r * width, width, 1, TOP_K, g_b, true, pos0 - 1u + r);
        const uint32_t visible = (pos0 + r) / RATIO;
        const uint32_t k = visible < TOP_K ? visible : TOP_K;
        for (uint32_t i = 0; i < k; i++) {
            const int32_t a = g_a[(uint64_t)r * TOP_K + i];
            require(a >= 0 && (uint32_t)a < visible && g_b[i] >= 0 && (uint32_t)g_b[i] < visible,
                    "a causal row's pick is not one of its visible pools");
            moved += a != g_b[i];
        }
    }
    printf("{\"check\":\"rows\",\"pos0\":%u,\"widest\":%u,\"pattern\":%u,\"places_moved\":%u}\n",
           pos0, width, pattern, moved);
    return moved != 0;
}

int main(void) {
    require(ds4_gpu_init() != 0, "GPU init");
    float *host = malloc((size_t)ROWS * MAX_WIDTH * 2u * sizeof(float));
    ds4_gpu_tensor *scores = ds4_gpu_tensor_alloc((uint64_t)ROWS * MAX_WIDTH * sizeof(float));
    ds4_gpu_tensor *selected = ds4_gpu_tensor_alloc(((uint64_t)ROWS * TOP_K + 1u) * sizeof(int32_t));
    require(host && scores && selected, "allocate");
    static const uint32_t narrow[] = {600, 512, 1024, 2000, 16383};
    static const uint32_t pos0[] = {2040, 4090, 1500};
    int width_moves = 0, rows_moves = 0;
    for (uint32_t p = 0; p < PATTERNS; p++) {
        for (size_t i = 0; i < sizeof(narrow) / sizeof(*narrow); i++)
            width_moves += width_pair(selected, scores, host, narrow[i], p);
        for (size_t i = 0; i < sizeof(pos0) / sizeof(*pos0); i++)
            rows_moves += rows_form(selected, scores, host, pos0[i], p);
    }
    ds4_gpu_tensor_free(selected);
    ds4_gpu_tensor_free(scores);
    free(host);
    if (rows_moves) printf("FAIL: the causal rows form puts %d rows' picks elsewhere than one row alone\n", rows_moves);
    if (width_moves)
        printf("FAIL: %d pairs of top-k widths that differ only by masked columns order the same scores differently\n",
               width_moves);
    if (rows_moves || width_moves) return 1;
    printf("ok: masked columns and other rows never move a row's picks\n");
    return 0;
}

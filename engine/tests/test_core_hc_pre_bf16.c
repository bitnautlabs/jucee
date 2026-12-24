#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "ds4.h"
#include "ds4_gpu.h"

bool ds4_log_is_tty(FILE *fp) {
    (void)fp;
    return false;
}

static uint32_t g_rng = 0x6a09e667u;
static float urandf(void) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    return (float)(g_rng >> 8) / 8388608.0f - 1.0f;
}

static void require(int ok, const char *what) {
    if (!ok) {
        fprintf(stderr, "test_core_hc_pre_bf16: %s failed\n", what);
        exit(1);
    }
}

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int cmp_double(const void *a, const void *b) {
    const double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

enum { E = 4096, HC = 4, N = E * HC, MIX = 24, ROWS = 16 };

typedef struct { ds4_gpu_tensor *x, *col, *nrm, *split, *mix; } outs_t;

static outs_t outs_alloc(void) {
    outs_t o = {ds4_gpu_tensor_alloc((uint64_t)ROWS * N * 4), ds4_gpu_tensor_alloc((uint64_t)ROWS * E * 4),
                ds4_gpu_tensor_alloc((uint64_t)ROWS * E * 4), ds4_gpu_tensor_alloc((uint64_t)ROWS * MIX * 4),
                ds4_gpu_tensor_alloc((uint64_t)ROWS * MIX * 4)};
    require(o.x && o.col && o.nrm && o.split && o.mix, "outputs");
    return o;
}

static void poison(outs_t *o) {
    require(ds4_gpu_tensor_fill_f32(o->x, NAN, (uint64_t)ROWS * N) &&
            ds4_gpu_tensor_fill_f32(o->col, NAN, (uint64_t)ROWS * E) &&
            ds4_gpu_tensor_fill_f32(o->nrm, NAN, (uint64_t)ROWS * E) &&
            ds4_gpu_tensor_fill_f32(o->split, NAN, (uint64_t)ROWS * MIX) &&
            ds4_gpu_tensor_fill_f32(o->mix, NAN, (uint64_t)ROWS * MIX), "poison");
}

static int same(ds4_gpu_tensor *a, uint64_t aoff, ds4_gpu_tensor *b, uint64_t boff, uint64_t n, const char *what) {
    float *x = malloc(n * 4), *y = malloc(n * 4);
    require(x && y, "compare buffers");
    require(ds4_gpu_tensor_read(a, aoff * 4, x, n * 4) && ds4_gpu_tensor_read(b, boff * 4, y, n * 4), "read");
    for (uint64_t i = 0; i < n; i++) {
        if (memcmp(x + i, y + i, 4) != 0 || isnan(x[i])) {
            fprintf(stderr, "%s: index %llu: %.9g against %.9g\n", what, (unsigned long long)i, x[i], y[i]);
            free(x); free(y);
            return 0;
        }
    }
    free(x); free(y);
    return 1;
}

int main(void) {
    require(ds4_gpu_init() != 0, "Metal init");
    const uint64_t off_fn = 0, fn_b = (uint64_t)MIX * N * 2;
    const uint64_t off_scale = (fn_b + 4095) / 4096 * 4096, off_base = off_scale + 64, off_norm = off_scale + 256;
    uint64_t bytes = off_norm + E * 4;
    bytes = (bytes + getpagesize() - 1) / getpagesize() * getpagesize();
    void *model = NULL;
    require(posix_memalign(&model, getpagesize(), bytes) == 0, "model memory");
    uint16_t *fn = (uint16_t *)((char *)model + off_fn);
    for (uint64_t i = 0; i < (uint64_t)MIX * N; i++) {
        float f = urandf() * 0.02f;
        uint32_t u;
        memcpy(&u, &f, 4);
        fn[i] = (uint16_t)(u >> 16);
    }
    float *scale = (float *)((char *)model + off_scale), *base = (float *)((char *)model + off_base);
    float *normw = (float *)((char *)model + off_norm);
    scale[0] = 0.75f; scale[1] = 0.5f; scale[2] = 0.33f;
    for (int i = 0; i < MIX; i++) base[i] = urandf() * 0.25f;
    for (int i = 0; i < E; i++) normw[i] = 0.8f + urandf() * 0.05f;
    require(ds4_gpu_set_model_map(model, bytes), "model map");

    ds4_gpu_tensor *block = ds4_gpu_tensor_alloc((uint64_t)ROWS * E * 4);
    ds4_gpu_tensor *prev = ds4_gpu_tensor_alloc((uint64_t)ROWS * N * 4);
    ds4_gpu_tensor *split_in = ds4_gpu_tensor_alloc((uint64_t)ROWS * MIX * 4);
    float *h = malloc((uint64_t)ROWS * N * 4);
    require(block && prev && split_in && h, "inputs");
    outs_t a = outs_alloc(), b = outs_alloc();
    const uint32_t iters = 20;
    const float eps = 1e-6f, hc_eps = 1e-6f;
    unsigned cases = 0;
    static const uint32_t round_rows[12] = {2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16, 16};
    for (int round = 0; round < 12; round++) {
        const float amp = round % 3 == 0 ? 0.5f : round % 3 == 1 ? 4.0f : 0.02f;
        for (uint64_t i = 0; i < (uint64_t)ROWS * E; i++) h[i] = urandf() * amp;
        require(ds4_gpu_tensor_write(block, 0, h, (uint64_t)ROWS * E * 4), "block");
        for (uint64_t i = 0; i < (uint64_t)ROWS * N; i++) h[i] = urandf() * amp * 0.9f;
        require(ds4_gpu_tensor_write(prev, 0, h, (uint64_t)ROWS * N * 4), "prev");
        for (int r = 0; r < ROWS; r++) {
            for (int i = 0; i < MIX; i++) h[r * MIX + i] = i < 8 ? 0.2f + 0.8f * (urandf() * 0.5f + 0.5f) : 0.25f + urandf() * 0.05f;
        }
        require(ds4_gpu_tensor_write(split_in, 0, h, (uint64_t)ROWS * MIX * 4), "split in");
        const uint32_t rows = round_rows[round];
        const bool expand = round % 4 != 3;
        const bool in_place = expand && round % 2 == 1;
        poison(&a);
        poison(&b);
        if (in_place) {
            require(ds4_gpu_begin_commands() != 0 &&
                    ds4_gpu_tensor_copy(a.split, 0, split_in, 0, (uint64_t)rows * MIX * 4) != 0 &&
                    ds4_gpu_tensor_copy(b.split, 0, split_in, 0, (uint64_t)rows * MIX * 4) != 0 &&
                    ds4_gpu_end_commands() != 0 && ds4_gpu_synchronize() != 0, "split in place");
        }
        if (!expand) {
            require(ds4_gpu_begin_commands() != 0 &&
                    ds4_gpu_tensor_copy(a.x, 0, prev, 0, (uint64_t)rows * N * 4) != 0 &&
                    ds4_gpu_tensor_copy(b.x, 0, prev, 0, (uint64_t)rows * N * 4) != 0 &&
                    ds4_gpu_end_commands() != 0 && ds4_gpu_synchronize() != 0, "streams in x");
        }
        require(ds4_gpu_begin_commands() != 0, "begin");
        require(ds4_gpu_hc_expand_pre_bf16_tensor(a.x, a.col, a.nrm, a.split, a.mix, expand ? block : NULL,
                expand ? prev : NULL, in_place ? NULL : split_in, rows, model, bytes, off_fn, off_scale, off_base,
                off_norm, E, HC, iters, eps, hc_eps, eps) != 0, "rows at once");
        for (uint32_t r = 0; r < rows; r++) {
            ds4_gpu_tensor *v[8] = {
                ds4_gpu_tensor_view(b.x, (uint64_t)r * N * 4, N * 4), ds4_gpu_tensor_view(b.col, (uint64_t)r * E * 4, E * 4),
                ds4_gpu_tensor_view(b.nrm, (uint64_t)r * E * 4, E * 4), ds4_gpu_tensor_view(b.split, (uint64_t)r * MIX * 4, MIX * 4),
                ds4_gpu_tensor_view(b.mix, (uint64_t)r * MIX * 4, MIX * 4), ds4_gpu_tensor_view(block, (uint64_t)r * E * 4, E * 4),
                ds4_gpu_tensor_view(prev, (uint64_t)r * N * 4, N * 4), ds4_gpu_tensor_view(split_in, (uint64_t)r * MIX * 4, MIX * 4)};
            for (int k = 0; k < 8; k++) require(v[k] != NULL, "row views");
            require(ds4_gpu_hc_expand_pre_bf16_tensor(v[0], v[1], v[2], v[3], v[4], expand ? v[5] : NULL,
                    expand ? v[6] : NULL, in_place ? NULL : v[7], 1, model, bytes, off_fn, off_scale, off_base, off_norm, E, HC, iters,
                    eps, hc_eps, eps) != 0, "one row");
            for (int k = 0; k < 8; k++) ds4_gpu_tensor_free(v[k]);
        }
        require(ds4_gpu_end_commands() != 0 && ds4_gpu_synchronize() != 0, "end");
        char what[96];
        snprintf(what, sizeof(what), "round %d, %u rows%s%s", round, rows, expand ? ", the expand" : "",
                 in_place ? ", the split read and written in place" : "");
        if (!same(a.x, 0, b.x, 0, (uint64_t)rows * N, what) || !same(a.col, 0, b.col, 0, (uint64_t)rows * E, what) ||
            !same(a.nrm, 0, b.nrm, 0, (uint64_t)rows * E, what) || !same(a.split, 0, b.split, 0, (uint64_t)rows * MIX, what) ||
            !same(a.mix, 0, b.mix, 0, (uint64_t)rows * MIX, what)) return 1;
        if (rows < ROWS) {
            float last;
            require(ds4_gpu_tensor_read(a.col, (uint64_t)rows * E * 4, &last, 4), "past the rows");
            require(isnan(last), "the row past the call's still poison");
        }
        if (expand) {
            ds4_gpu_tensor *v0 = ds4_gpu_tensor_view(b.x, 0, N * 4), *s0 = ds4_gpu_tensor_view(split_in, 0, MIX * 4);
            ds4_gpu_tensor *bo = ds4_gpu_tensor_view(block, 0, E * 4), *rp = ds4_gpu_tensor_view(prev, 0, N * 4);
            ds4_gpu_tensor *post = ds4_gpu_tensor_view(split_in, 4 * 4, 4 * 4), *comb = ds4_gpu_tensor_view(split_in, 8 * 4, 16 * 4);
            require(v0 && s0 && bo && rp && post && comb, "expand views");
            require(ds4_gpu_begin_commands() != 0 && ds4_gpu_hc_expand_tensor(v0, bo, rp, post, comb, E, HC) != 0 &&
                    ds4_gpu_end_commands() != 0 && ds4_gpu_synchronize() != 0, "the plain expand");
            if (!same(a.x, 0, b.x, 0, N, "the expand against ds4_gpu_hc_expand_tensor")) return 1;
            ds4_gpu_tensor_free(v0); ds4_gpu_tensor_free(s0); ds4_gpu_tensor_free(bo); ds4_gpu_tensor_free(rp);
            ds4_gpu_tensor_free(post); ds4_gpu_tensor_free(comb);
        }
        cases++;
    }
    fprintf(stderr, "test_core_hc_pre_bf16: %u calls (2-16 rows against one at a time, with and without the expand, "
            "the split given apart and read and written in place as the batch passes it), every output bit for bit, the expand the plain expand's, nothing past the rows: PASS\n", cases);
    double t[2][9];
    ds4_gpu_tensor *v0 = ds4_gpu_tensor_view(a.x, 0, N * 4), *bo = ds4_gpu_tensor_view(block, 0, E * 4);
    ds4_gpu_tensor *rp = ds4_gpu_tensor_view(prev, 0, N * 4), *post = ds4_gpu_tensor_view(split_in, 4 * 4, 4 * 4);
    ds4_gpu_tensor *comb = ds4_gpu_tensor_view(split_in, 8 * 4, 16 * 4);
    for (int rep = -2; rep < 9; rep++) {
        for (int arm = 0; arm < 2; arm++) {
            const double t0 = now();
            require(ds4_gpu_begin_commands() != 0, "begin");
            for (int call = 0; call < 64; call++) {
                if (arm == 0) require(ds4_gpu_hc_expand_pre_bf16_tensor(a.x, a.col, a.nrm, a.split, a.mix, block, prev,
                        split_in, 1, model, bytes, off_fn, off_scale, off_base, off_norm, E, HC, iters, eps, hc_eps, eps) != 0,
                        "timed seam");
                else require(ds4_gpu_hc_expand_tensor(v0, bo, rp, post, comb, E, HC) != 0, "timed expand");
            }
            require(ds4_gpu_end_commands() != 0 && ds4_gpu_synchronize() != 0, "end");
            if (rep >= 0) t[arm][rep] = (now() - t0) * 1e6 / 64;
        }
    }
    qsort(t[0], 9, sizeof(double), cmp_double);
    qsort(t[1], 9, sizeof(double), cmp_double);
    fprintf(stderr, "test_core_hc_pre_bf16: one row at GLM-5.3 Flash's shape: the seam %.1f us a call (quartiles %.1f-%.1f), "
            "the expand alone %.1f (%.1f-%.1f)\n", t[0][4], t[0][2], t[0][6], t[1][4], t[1][2], t[1][6]);
    static const uint32_t seam_rows[] = {1, 2, 3, 4, 8, 16};
    for (size_t ri = 0; ri < sizeof(seam_rows) / sizeof(seam_rows[0]); ri++) {
        const uint32_t rows = seam_rows[ri];
        ds4_gpu_tensor *bx = ds4_gpu_tensor_view(b.x, 0, (uint64_t)rows * N * 4);
        require(bx != NULL, "the old seam's row view");
        double ts[2][9];
        uint64_t differ = 0, total = 0;
        for (int rep = -3; rep < 9; rep++) {
            for (int arm = 0; arm < 2; arm++) {
                if (rep == -3 && arm == 0) {
                    poison(&a);
                    poison(&b);
                }
                const double t0 = now();
                require(ds4_gpu_begin_commands() != 0, "begin");
                for (int call = 0; call < (rep == -3 ? 1 : 64); call++) {
                    if (arm == 0) {
                        require(ds4_gpu_hc_expand_pre_bf16_tensor(a.x, a.col, a.nrm, a.split, a.mix, block, prev,
                                split_in, rows, model, bytes, off_fn, off_scale, off_base, off_norm, E, HC, iters,
                                eps, hc_eps, eps) != 0, "the seam in one dispatch");
                    } else {
                        require(ds4_gpu_hc_expand_split_tensor(bx, block, prev, split_in, E, HC) != 0 &&
                                ds4_gpu_hc_expand_pre_bf16_tensor(bx, b.col, b.nrm, b.split, b.mix, NULL, NULL, NULL,
                                        rows, model, bytes, off_fn, off_scale, off_base, off_norm, E, HC, iters,
                                        eps, hc_eps, eps) != 0, "the expand then the pre");
                    }
                }
                require(ds4_gpu_end_commands() != 0 && ds4_gpu_synchronize() != 0, "end");
                if (rep >= 0) ts[arm][rep] = (now() - t0) * 1e6 / 64;
            }
            if (rep == -3) {
                ds4_gpu_tensor *pa[5] = {a.x, a.col, a.nrm, a.split, a.mix}, *pb[5] = {b.x, b.col, b.nrm, b.split, b.mix};
                const uint64_t width[5] = {N, E, E, MIX, MIX};
                for (int k = 0; k < 5; k++) {
                    const uint64_t n = (uint64_t)rows * width[k];
                    uint32_t *x = malloc(n * 4), *y = malloc(n * 4);
                    require(x && y && ds4_gpu_tensor_read(pa[k], 0, x, n * 4) && ds4_gpu_tensor_read(pb[k], 0, y, n * 4),
                            "read the two seams");
                    for (uint64_t i = 0; i < n; i++) differ += x[i] != y[i];
                    total += n;
                    free(x);
                    free(y);
                }
            }
        }
        qsort(ts[0], 9, sizeof(double), cmp_double);
        qsort(ts[1], 9, sizeof(double), cmp_double);
        fprintf(stderr, "test_core_hc_pre_bf16: %u rows: the seam in one dispatch %.1f us a call (quartiles %.1f-%.1f), "
                "the expand then the pre %.1f (%.1f-%.1f); the two differ in %llu of %llu words\n", rows, ts[0][4],
                ts[0][2], ts[0][6], ts[1][4], ts[1][2], ts[1][6], (unsigned long long)differ,
                (unsigned long long)total);
        if (differ != 0) {
            fprintf(stderr, "test_core_hc_pre_bf16: FAIL %u rows: the expand then the pre (the seam's fallback) "
                    "is not the seam in one dispatch\n", rows);
            return 1;
        }
        ds4_gpu_tensor_free(bx);
    }
    return 0;
}

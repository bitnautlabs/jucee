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

static uint32_t g_rng = 0x2545f491u;
static float urandf(void) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    return (float)(g_rng >> 8) / 8388608.0f - 1.0f;
}

static void require(int ok, const char *what) {
    if (!ok) {
        fprintf(stderr, "test_core_router_sigmoid_fused: %s failed\n", what);
        exit(1);
    }
}

static float bf16_round(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    u &= 0xffff0000u;
    memcpy(&f, &u, 4);
    return f;
}

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

typedef struct { uint16_t d; int8_t qs[32]; } q8_block;

enum { EMBD = 4096, FF = 2048, NE_MAX = 512, COPIES = 16 };

typedef struct {
    void *model;
    uint64_t bytes, copy_bytes;
    uint64_t off_gate, off_up, off_bias;
    ds4_gpu_tensor *w16[COPIES];
} weights_t;

static void make_weights(weights_t *w, uint32_t ne, uint32_t dup_rows) {
    const uint64_t router_f32 = (uint64_t)NE_MAX * EMBD * 4;
    const uint64_t q8_b = (uint64_t)EMBD / 32 * FF * sizeof(q8_block);
    w->off_gate = router_f32;
    w->off_up = w->off_gate + q8_b;
    w->off_bias = w->off_up + q8_b;
    w->copy_bytes = (w->off_bias + NE_MAX * 4 + 4095) / 4096 * 4096;
    w->bytes = w->copy_bytes * COPIES;
    w->bytes = (w->bytes + getpagesize() - 1) / getpagesize() * getpagesize();
    if (!w->model) require(posix_memalign(&w->model, getpagesize(), w->bytes) == 0, "model memory");
    uint16_t *h16 = malloc((size_t)NE_MAX * EMBD * 2);
    require(h16 != NULL, "16-bit copy");
    static const uint16_t scales[] = {0x2000, 0x2155, 0x1e66, 0x2312};
    for (int c = 0; c < COPIES; c++) {
        char *base = (char *)w->model + (uint64_t)c * w->copy_bytes;
        float *rw = (float *)base;
        for (uint64_t i = 0; i < (uint64_t)ne * EMBD; i++) rw[i] = bf16_round(urandf() * 0.02f);
        for (uint32_t r = 1; r <= dup_rows && r < ne; r++) memcpy(rw + (uint64_t)r * 7 * EMBD % ((uint64_t)ne * EMBD),
                                                                  rw, EMBD * 4);
        q8_block *q = (q8_block *)(base + w->off_gate);
        for (uint64_t i = 0; i < 2 * q8_b / sizeof(q8_block); i++) {
            q[i].d = scales[i % 4];
            for (int j = 0; j < 32; j++) q[i].qs[j] = (int8_t)((int)(urandf() * 127.0f));
        }
        float *bias = (float *)(base + w->off_bias);
        for (uint32_t e = 0; e < ne; e++) bias[e] = (float)(e % 5) * 0.0625f - 0.125f;
        require(ds4_gpu_bf16w_pack_f32(h16, rw, (uint64_t)ne * EMBD), "16-bit pack");
        if (w->w16[c]) ds4_gpu_tensor_free(w->w16[c]);
        w->w16[c] = ds4_gpu_tensor_alloc((uint64_t)ne * EMBD * 2);
        require(w->w16[c] && ds4_gpu_tensor_write(w->w16[c], 0, h16, (uint64_t)ne * EMBD * 2), "16-bit upload");
    }
    free(h16);
    require(ds4_gpu_set_model_map(w->model, w->bytes), "model map");
}

typedef struct { ds4_gpu_tensor *lg, *pr, *id, *wt, *md; } outs_t;

static void poison(outs_t *o) {
    require(ds4_gpu_tensor_fill_f32(o->lg, NAN, NE_MAX) && ds4_gpu_tensor_fill_f32(o->pr, NAN, NE_MAX) &&
            ds4_gpu_tensor_fill_f32(o->id, NAN, 16) && ds4_gpu_tensor_fill_f32(o->wt, NAN, 16) &&
            ds4_gpu_tensor_fill_f32(o->md, NAN, FF), "poison");
}

static int three(const weights_t *w, int c, outs_t *o, const ds4_gpu_tensor *x, uint32_t ne, uint32_t used) {
    const uint64_t base = (uint64_t)c * w->copy_bytes;
    return ds4_gpu_matmul_bf16w_tensor(o->lg, w->w16[c], EMBD, ne, x) &&
           ds4_gpu_router_sigmoid_select_tensor(o->id, o->wt, o->pr, w->model, w->bytes, base + w->off_bias, o->lg,
                                                ne, used, 2.5f) &&
           ds4_gpu_shared_mid_swiglu_q8_0_tensor(o->md, w->model, w->bytes, base + w->off_gate, base + w->off_up,
                                                 EMBD, FF, x, 10.0f);
}

static int fused(const weights_t *w, int c, outs_t *o, const ds4_gpu_tensor *x, uint32_t ne, uint32_t used) {
    const uint64_t base = (uint64_t)c * w->copy_bytes;
    return ds4_gpu_router_bf16w_shared_mid_sigmoid_select_tensor(w->w16[c], o->id, o->wt, o->pr, o->lg, o->md,
               w->model, w->bytes, base + w->off_bias, base + w->off_gate, base + w->off_up, EMBD, ne, used, FF, x,
               10.0f, 2.5f) == 1;
}

static int compare(outs_t *a, outs_t *b, uint32_t ne, uint32_t used, const char *what) {
    struct { const char *name; ds4_gpu_tensor *t[2]; uint32_t n, live; } cmp[] = {
        {"logits", {a->lg, b->lg}, NE_MAX, ne}, {"probs", {a->pr, b->pr}, NE_MAX, ne},
        {"ids", {a->id, b->id}, 16, used}, {"weights", {a->wt, b->wt}, 16, used}, {"mid", {a->md, b->md}, FF, FF}};
    static float x[FF], y[FF];
    for (unsigned c = 0; c < sizeof(cmp) / sizeof(*cmp); c++) {
        require(ds4_gpu_tensor_read(cmp[c].t[0], 0, x, cmp[c].n * 4) && ds4_gpu_tensor_read(cmp[c].t[1], 0, y, cmp[c].n * 4),
                "read back");
        for (uint32_t i = 0; i < cmp[c].n; i++) {
            const bool past = i >= cmp[c].live;
            if (memcmp(x + i, y + i, 4) != 0 || (past && !isnan(y[i])) || (!past && isnan(y[i]))) {
                fprintf(stderr, "%s, %u experts, %u used: %s index %u: fused %.9g (0x%08x), three dispatches %.9g\n",
                        what, ne, used, cmp[c].name, i, y[i], *(uint32_t *)&y[i], x[i]);
                return 0;
            }
        }
    }
    return 1;
}

static int cmp_double(const void *a, const void *b) {
    const double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

int main(void) {
    require(ds4_gpu_init() != 0, "Metal init");
    weights_t w = {0};
    outs_t o[2];
    for (int k = 0; k < 2; k++) {
        o[k].lg = ds4_gpu_tensor_alloc(NE_MAX * 4);
        o[k].pr = ds4_gpu_tensor_alloc(NE_MAX * 4);
        o[k].id = ds4_gpu_tensor_alloc(16 * 4);
        o[k].wt = ds4_gpu_tensor_alloc(16 * 4);
        o[k].md = ds4_gpu_tensor_alloc(FF * 4);
        require(o[k].lg && o[k].pr && o[k].id && o[k].wt && o[k].md, "outputs");
    }
    ds4_gpu_tensor *x = ds4_gpu_tensor_alloc(EMBD * 4);
    float *hx = malloc(EMBD * 4);
    require(x && hx, "input");
    static const uint32_t nes[] = {288, 256, 512, 288};
    static const uint32_t useds[] = {8, 8, 8, 6};
    unsigned cases = 0;
    for (unsigned s = 0; s < sizeof(nes) / sizeof(*nes); s++) {
        const uint32_t ne = nes[s], used = useds[s];
        make_weights(&w, ne, s == 3 ? 24 : 0);
        for (int round = 0; round < 12; round++) {
            const float amp = round % 3 == 0 ? 0.5f : round % 3 == 1 ? 4.0f : 0.02f;
            for (int i = 0; i < EMBD; i++) hx[i] = urandf() * amp;
            require(ds4_gpu_tensor_write(x, 0, hx, EMBD * 4), "input write");
            const int c = round % COPIES;
            poison(&o[0]);
            poison(&o[1]);
            require(ds4_gpu_begin_commands() != 0, "begin");
            require(three(&w, c, &o[0], x, ne, used), "the three dispatches");
            require(fused(&w, c, &o[1], x, ne, used), "the fused dispatch");
            require(ds4_gpu_end_commands() != 0 && ds4_gpu_synchronize() != 0, "end");
            if (!compare(&o[0], &o[1], ne, used, "router + shared mid")) return 1;
            cases++;
        }
    }
    fprintf(stderr, "test_core_router_sigmoid_fused: %u calls (288, 256 and 512 experts, eight and six used, tied rows), "
            "logits, probabilities, ids, weights and the mid bit for bit, nothing past a count: PASS\n", cases);
    {
        ds4_gpu_tensor *xr = ds4_gpu_tensor_alloc(8u * EMBD * 4);
        ds4_gpu_tensor *ra = ds4_gpu_tensor_alloc(8u * NE_MAX * 4), *rb = ds4_gpu_tensor_alloc(8u * NE_MAX * 4);
        ds4_gpu_tensor *rc = ds4_gpu_tensor_alloc(8u * NE_MAX * 4);
        float *hxr = malloc(8u * EMBD * 4), *va = malloc(8u * NE_MAX * 4), *vb = malloc(8u * NE_MAX * 4),
              *vc = malloc(8u * NE_MAX * 4);
        require(xr && ra && rb && rc && hxr && va && vb && vc, "rows buffers");
        unsigned row_cases = 0;
        static const uint32_t rnes[] = {288, 256, 512};
        for (unsigned s2 = 0; s2 < 3; s2++) {
            const uint32_t ne = rnes[s2];
            make_weights(&w, ne, 0);
            for (uint32_t rows = 2; rows <= 8; rows++) {
                for (uint32_t i = 0; i < rows * EMBD; i++) hxr[i] = urandf() * (rows & 1 ? 0.5f : 3.0f);
                require(ds4_gpu_tensor_write(xr, 0, hxr, (uint64_t)rows * EMBD * 4), "rows input");
                require(ds4_gpu_tensor_fill_f32(ra, NAN, 8u * NE_MAX) && ds4_gpu_tensor_fill_f32(rb, NAN, 8u * NE_MAX) &&
                        ds4_gpu_tensor_fill_f32(rc, NAN, 8u * NE_MAX), "rows poison");
                require(ds4_gpu_matmul_bf16w_rows_tensor(ra, w.w16[0], EMBD, ne, xr, rows) != 0, "16-bit rows");
                require(ds4_gpu_matmul_f32_rows_exact_tensor(rb, w.model, w.bytes, 0, EMBD, ne, xr, rows) != 0,
                        "F32 rows");
                for (uint32_t r = 0; r < rows; r++) {
                    ds4_gpu_tensor *xv = ds4_gpu_tensor_view(xr, (uint64_t)r * EMBD * 4, EMBD * 4);
                    ds4_gpu_tensor *ov = ds4_gpu_tensor_view(rc, (uint64_t)r * ne * 4, (uint64_t)ne * 4);
                    require(xv && ov && ds4_gpu_matmul_bf16w_tensor(ov, w.w16[0], EMBD, ne, xv) != 0, "one row");
                    ds4_gpu_tensor_free(xv);
                    ds4_gpu_tensor_free(ov);
                }
                require(ds4_gpu_synchronize() != 0, "rows sync");
                require(ds4_gpu_tensor_read(ra, 0, va, (uint64_t)rows * ne * 4) &&
                        ds4_gpu_tensor_read(rb, 0, vb, (uint64_t)rows * ne * 4) &&
                        ds4_gpu_tensor_read(rc, 0, vc, (uint64_t)rows * ne * 4), "rows read");
                for (uint32_t i = 0; i < rows * ne; i++) {
                    if (memcmp(va + i, vb + i, 4) || memcmp(va + i, vc + i, 4) || isnan(va[i])) {
                        fprintf(stderr, "router rows, %u experts, %u rows: row %u expert %u: 16-bit rows %.9g, F32 rows "
                                "%.9g, one row %.9g\n", ne, rows, i / ne, i % ne, va[i], vb[i], vc[i]);
                        return 1;
                    }
                }
                row_cases++;
            }
        }
        fprintf(stderr, "test_core_router_sigmoid_fused: the router's 16-bit rows (2-8 rows, 288, 256 and 512 experts, "
                "%u calls) equal the F32 rows and one row at a time, bit for bit: PASS\n", row_cases);
        ds4_gpu_tensor_free(xr); ds4_gpu_tensor_free(ra); ds4_gpu_tensor_free(rb); ds4_gpu_tensor_free(rc);
        free(hxr); free(va); free(vb); free(vc);
    }
    make_weights(&w, 288, 0);
    double t[2][9];
    for (int rep = -2; rep < 9; rep++) {
        for (int k = 0; k < 2; k++) {
            const int arm = (rep & 1) ? 1 - k : k;
            const double t0 = now();
            require(ds4_gpu_begin_commands() != 0, "begin");
            for (int call = 0; call < 48; call++) {
                const int c = call % COPIES;
                require(arm == 0 ? three(&w, c, &o[0], x, 288, 8) : fused(&w, c, &o[1], x, 288, 8), "timed call");
            }
            require(ds4_gpu_end_commands() != 0 && ds4_gpu_synchronize() != 0, "end");
            if (rep >= 0) t[arm][rep] = (now() - t0) * 1e6 / 48;
        }
    }
    qsort(t[0], 9, sizeof(double), cmp_double);
    qsort(t[1], 9, sizeof(double), cmp_double);
    fprintf(stderr, "test_core_router_sigmoid_fused: 288 experts, eight used, weights fresh: the three dispatches %.1f us "
            "a call (quartiles %.1f-%.1f), the one %.1f (%.1f-%.1f)\n", t[0][4], t[0][2], t[0][6], t[1][4], t[1][2], t[1][6]);
    return 0;
}

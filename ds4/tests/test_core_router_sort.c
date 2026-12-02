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

static uint32_t g_rng = 0x6c8e9cf5u;
static float urandf(void) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    return (float)(g_rng >> 8) / 8388608.0f - 1.0f;
}

static void require(int ok, const char *what) {
    if (!ok) {
        fprintf(stderr, "test_core_router_sort: %s failed\n", what);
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

static void sort_arm(int regs) {
    if (regs) require(setenv("DS4_METAL_ROUTER_SORT_REGS", "1", 1) == 0, "setenv");
    else require(unsetenv("DS4_METAL_ROUTER_SORT_REGS") == 0, "unsetenv");
}

typedef struct { uint16_t d; int8_t qs[32]; } q8_block;

enum { EMBD = 5120, NE = 384, FF = 2304, USED = 6, HC = 4, MIX = 24, RMAX = 8, NE_MAX = 512 };

static int same_words(const char *what, ds4_gpu_tensor *a, ds4_gpu_tensor *b, uint32_t n, uint32_t live_every,
                      uint32_t live) {
    static float x[RMAX * NE_MAX > FF ? RMAX * NE_MAX : FF], y[RMAX * NE_MAX > FF ? RMAX * NE_MAX : FF];
    require(ds4_gpu_tensor_read(a, 0, x, (uint64_t)n * 4) && ds4_gpu_tensor_read(b, 0, y, (uint64_t)n * 4), "read back");
    for (uint32_t i = 0; i < n; i++) {
        const bool used = i % live_every < live;
        if (memcmp(x + i, y + i, 4) != 0 || (used && isnan(y[i]))) {
            fprintf(stderr, "test_core_router_sort: %s word %u: registers %.9g (0x%08x), threadgroup memory %.9g "
                    "(0x%08x)\n", what, i, y[i], *(uint32_t *)&y[i], x[i], *(uint32_t *)&x[i]);
            return 0;
        }
    }
    return 1;
}

static void logits_row(float *h, uint32_t ne, int mode) {
    for (uint32_t i = 0; i < ne; i++) {
        const float r = urandf();
        h[i] = mode == 0 ? r * 6.0f :
               mode == 1 ? (float)((int)(r * 4.0f)) * 0.5f :
               mode == 2 ? r * 40.0f :
               mode == 3 ? (i % 7 == 3 ? 3.0f : r * 0.01f) :
               mode == 4 ? 1.0f :
               r * 2.0f - 30.0f;
    }
}

static int check_select(const void *map, uint64_t map_bytes) {
    static const uint32_t widths[] = {NE, 260, 512};
    ds4_gpu_tensor *lg = ds4_gpu_tensor_alloc(RMAX * NE_MAX * 4);
    ds4_gpu_tensor *pr[2], *id[2], *wt[2];
    for (int a = 0; a < 2; a++) {
        pr[a] = ds4_gpu_tensor_alloc(RMAX * NE_MAX * 4);
        id[a] = ds4_gpu_tensor_alloc(RMAX * USED * 4);
        wt[a] = ds4_gpu_tensor_alloc(RMAX * USED * 4);
        require(pr[a] && id[a] && wt[a], "select outputs");
    }
    float *h = malloc(RMAX * NE_MAX * 4);
    require(lg && h, "select inputs");
    unsigned cases = 0;
    for (unsigned wi = 0; wi < sizeof(widths) / sizeof(*widths); wi++)
    for (uint32_t rows = 1; rows <= RMAX; rows++)
    for (int round = 0; round < 12; round++) {
        const uint32_t ne = widths[wi];
        const bool with_bias = round & 1;
        for (uint32_t r = 0; r < rows; r++) logits_row(h + (uint64_t)r * ne, ne, (int)((round / 2 + r) % 6));
        require(ds4_gpu_tensor_write(lg, 0, h, (uint64_t)rows * ne * 4), "logits write");
        for (int arm = 0; arm < 2; arm++) {
            sort_arm(arm);
            require(ds4_gpu_tensor_fill_f32(pr[arm], NAN, RMAX * NE_MAX) &&
                    ds4_gpu_tensor_fill_f32(id[arm], NAN, RMAX * USED) &&
                    ds4_gpu_tensor_fill_f32(wt[arm], NAN, RMAX * USED), "poison");
            require(ds4_gpu_begin_commands() != 0, "begin");
            if (rows == 1) {
                ds4_gpu_test_set_flags(DS4_GPU_TEST_REQUIRE_ROUTER_WIDE);
                require(ds4_gpu_router_select_tensor(id[arm], wt[arm], pr[arm], map, map_bytes, 0, 0, 0, 0, ne, USED,
                                                     1.5f, 0, 0, with_bias, false, lg) != 0, "one-token wide select");
                ds4_gpu_test_set_flags(0u);
            } else {
                require(ds4_gpu_router_select_rows_tensor(id[arm], wt[arm], pr[arm], map, map_bytes, 0, with_bias, ne,
                                                          USED, 1.5f, lg, rows) != 0, "wide select rows");
            }
            require(ds4_gpu_end_commands() != 0 && ds4_gpu_synchronize() != 0, "end");
        }
        char what[96];
        snprintf(what, sizeof(what), "select, %u experts, %u rows, round %d: probs", ne, rows, round);
        if (!same_words(what, pr[0], pr[1], rows * ne, ne, ne)) return -1;
        snprintf(what, sizeof(what), "select, %u experts, %u rows, round %d: ids", ne, rows, round);
        if (!same_words(what, id[0], id[1], RMAX * USED, RMAX * USED, rows * USED)) return -1;
        snprintf(what, sizeof(what), "select, %u experts, %u rows, round %d: weights", ne, rows, round);
        if (!same_words(what, wt[0], wt[1], RMAX * USED, RMAX * USED, rows * USED)) return -1;
        cases++;
    }
    ds4_gpu_tensor_free(lg);
    for (int a = 0; a < 2; a++) {
        ds4_gpu_tensor_free(pr[a]);
        ds4_gpu_tensor_free(id[a]);
        ds4_gpu_tensor_free(wt[a]);
    }
    free(h);
    return (int)cases;
}

typedef struct {
    void *model;
    uint64_t bytes, off_gate, off_up, off_bias, off_fn, off_scale, off_base;
    ds4_gpu_tensor *w16;
} weights_t;

static void make_weights(weights_t *w, bool tied) {
    const uint64_t router_b = (uint64_t)NE * EMBD * 4, q8_b = (uint64_t)EMBD / 32 * FF * sizeof(q8_block);
    w->off_gate = router_b;
    w->off_up = router_b + q8_b;
    w->off_bias = router_b + 2 * q8_b;
    w->off_fn = (w->off_bias + NE * 4 + 4095) / 4096 * 4096;
    w->off_scale = w->off_fn + (uint64_t)EMBD * HC * MIX * 2;
    w->off_base = w->off_scale + 64;
    w->bytes = (w->off_base + MIX * 4 + getpagesize() - 1) / getpagesize() * getpagesize();
    if (!w->model) require(posix_memalign(&w->model, getpagesize(), w->bytes) == 0, "model memory");
    float *rw = w->model;
    for (uint64_t i = 0; i < (uint64_t)NE * EMBD; i++) {
        float v = urandf() * 0.01f;
        uint32_t u;
        memcpy(&u, &v, 4);
        u &= 0xffff0000u;
        memcpy(&v, &u, 4);
        rw[i] = v;
    }
    if (tied)
        for (uint32_t e = 10; e < NE; e++) memcpy(rw + (uint64_t)e * EMBD, rw + (uint64_t)(e % 10) * EMBD, EMBD * 4);
    static const uint16_t scales[] = {0x2000, 0x2155, 0x1e66, 0x2312};
    q8_block *q = (q8_block *)((char *)w->model + w->off_gate);
    for (uint64_t i = 0; i < 2 * q8_b / sizeof(q8_block); i++) {
        q[i].d = scales[i % 4];
        for (int j = 0; j < 32; j++) q[i].qs[j] = (int8_t)((int)(urandf() * 127.0f));
    }
    float *bias = (float *)((char *)w->model + w->off_bias);
    for (uint32_t e = 0; e < NE; e++) bias[e] = (float)(e % 5) * 0.0625f - 0.125f;
    uint16_t *fn = (uint16_t *)((char *)w->model + w->off_fn);
    for (uint64_t i = 0; i < (uint64_t)EMBD * HC * MIX; i++) {
        _Float16 hh = (_Float16)(urandf() * 0.02f);
        memcpy(fn + i, &hh, 2);
    }
    float *scale = (float *)((char *)w->model + w->off_scale), *base = (float *)((char *)w->model + w->off_base);
    scale[0] = 0.75f; scale[1] = 0.5f; scale[2] = 0.33f;
    for (int i = 0; i < MIX; i++) base[i] = urandf() * 0.25f;
    uint16_t *h16 = malloc((size_t)NE * EMBD * 2);
    require(h16 && ds4_gpu_bf16w_pack_f32(h16, rw, (uint64_t)NE * EMBD), "16-bit pack");
    if (w->w16) ds4_gpu_tensor_free(w->w16);
    w->w16 = ds4_gpu_tensor_alloc((uint64_t)NE * EMBD * 2);
    require(w->w16 && ds4_gpu_tensor_write(w->w16, 0, h16, (uint64_t)NE * EMBD * 2), "16-bit upload");
    free(h16);
    require(ds4_gpu_set_model_map(w->model, w->bytes), "model map");
}

typedef struct { ds4_gpu_tensor *lg, *pr, *id, *wt, *md, *mx, *sp; } outs_t;

static int fused(const weights_t *w, outs_t *o, const ds4_gpu_tensor *x, const ds4_gpu_tensor *stream,
                 int form, bool with_bias) {
    const ds4_gpu_seam_mix seam = {
        .mix = o->mx, .split = o->sp, .residual_hc = stream, .mix_weight_offset = w->off_fn,
        .scale_offset = w->off_scale, .base_offset = w->off_base, .n_embd = EMBD, .n_hc = HC,
        .sinkhorn_iters = 20, .eps = 1.0e-6f, .hc_eps = 1.0e-6f,
    };
    switch (form) {
    case 0:
        return ds4_gpu_router_f32_shared_mid_select_rbf16_tensor(o->id, o->wt, o->pr, o->lg, o->md, w->model,
                   w->bytes, 0, w->off_bias, with_bias, w->off_gate, w->off_up, EMBD, NE, FF, x, 10.0f, 1.5f) == 1;
    case 1:
        return ds4_gpu_router_f32_shared_mid_select_rbf16_seam_mix_tensor(o->id, o->wt, o->pr, o->lg, o->md,
                   w->model, w->bytes, 0, w->off_bias, with_bias, w->off_gate, w->off_up, EMBD, NE, FF, x, 10.0f,
                   1.5f, &seam) == 1;
    case 2:
        return ds4_gpu_router_bf16w_shared_mid_select_rbf16_tensor(w->w16, o->id, o->wt, o->pr, o->lg, o->md,
                   w->model, w->bytes, w->off_bias, with_bias, w->off_gate, w->off_up, EMBD, NE, FF, x, 10.0f,
                   1.5f) == 1;
    default:
        return ds4_gpu_router_bf16w_shared_mid_select_rbf16_seam_mix_tensor(w->w16, o->id, o->wt, o->pr, o->lg,
                   o->md, w->model, w->bytes, w->off_bias, with_bias, w->off_gate, w->off_up, EMBD, NE, FF, x,
                   10.0f, 1.5f, &seam) == 1;
    }
}

static const char *const g_forms[] = {"F32 router", "F32 router + seam", "BF16 router", "BF16 router + seam"};

static int check_fused(weights_t *w, outs_t o[2], ds4_gpu_tensor *x, ds4_gpu_tensor *stream) {
    float *hx = malloc(EMBD * 4), *hs = malloc((size_t)EMBD * HC * 4);
    require(hx && hs, "fused inputs");
    unsigned cases = 0;
    for (int tied = 0; tied < 2; tied++) {
        make_weights(w, tied != 0);
        for (int round = 0; round < 16; round++) {
            const int form = round & 3;
            const bool with_bias = (round >> 2) & 1;
            const float amp = round < 8 ? 0.5f : 3.0f;
            for (int i = 0; i < EMBD; i++) hx[i] = urandf() * amp;
            for (int i = 0; i < EMBD * HC; i++) hs[i] = urandf() * amp * 0.9f;
            require(ds4_gpu_tensor_write(x, 0, hx, EMBD * 4) &&
                    ds4_gpu_tensor_write(stream, 0, hs, (uint64_t)EMBD * HC * 4), "fused input write");
            for (int arm = 0; arm < 2; arm++) {
                sort_arm(arm);
                require(ds4_gpu_tensor_fill_f32(o[arm].lg, NAN, NE_MAX) && ds4_gpu_tensor_fill_f32(o[arm].pr, NAN, NE_MAX) &&
                        ds4_gpu_tensor_fill_f32(o[arm].id, NAN, 8) && ds4_gpu_tensor_fill_f32(o[arm].wt, NAN, 8) &&
                        ds4_gpu_tensor_fill_f32(o[arm].md, NAN, FF) && ds4_gpu_tensor_fill_f32(o[arm].mx, NAN, 32) &&
                        ds4_gpu_tensor_fill_f32(o[arm].sp, NAN, 32), "fused poison");
                require(ds4_gpu_begin_commands() != 0, "begin");
                require(fused(w, &o[arm], x, stream, form, with_bias), g_forms[form]);
                require(ds4_gpu_end_commands() != 0 && ds4_gpu_synchronize() != 0, "end");
            }
            const bool seam = form & 1;
            char what[128];
            struct { const char *name; ds4_gpu_tensor *t[2]; uint32_t n, live; } cmp[] = {
                {"logits", {o[0].lg, o[1].lg}, NE_MAX, NE}, {"probs", {o[0].pr, o[1].pr}, NE_MAX, NE},
                {"ids", {o[0].id, o[1].id}, 8, USED}, {"weights", {o[0].wt, o[1].wt}, 8, USED},
                {"mid", {o[0].md, o[1].md}, FF, FF}, {"mix", {o[0].mx, o[1].mx}, 32, seam ? MIX : 0},
                {"split", {o[0].sp, o[1].sp}, 32, seam ? MIX : 0}};
            for (unsigned c = 0; c < sizeof(cmp) / sizeof(*cmp); c++) {
                snprintf(what, sizeof(what), "%s, %s rows, %s, round %d: %s", g_forms[form], tied ? "tied" : "distinct",
                         with_bias ? "bias" : "no bias", round, cmp[c].name);
                if (!same_words(what, cmp[c].t[0], cmp[c].t[1], cmp[c].n, cmp[c].n, cmp[c].live)) return -1;
            }
            cases++;
        }
    }
    free(hx);
    free(hs);
    return (int)cases;
}

static void timed(const char *what, int (*call)(void *), void *ctx) {
    enum { CALLS = 40, REPS = 9 };
    double t[2][REPS];
    for (int rep = -2; rep < REPS; rep++) {
        for (int k = 0; k < 2; k++) {
            const int arm = (rep & 1) ? 1 - k : k;
            sort_arm(arm);
            const double t0 = now();
            require(ds4_gpu_begin_commands() != 0, "begin");
            for (int c = 0; c < CALLS; c++) require(call(ctx), what);
            require(ds4_gpu_end_commands() != 0 && ds4_gpu_synchronize() != 0, "end");
            if (rep >= 0) t[arm][rep] = (now() - t0) * 1e6 / CALLS;
        }
    }
    qsort(t[0], REPS, sizeof(double), cmp_double);
    qsort(t[1], REPS, sizeof(double), cmp_double);
    fprintf(stderr, "test_core_router_sort: %s: threadgroup memory %.1f us a call (quartiles %.1f-%.1f), registers "
            "%.1f (%.1f-%.1f)\n", what, t[0][REPS / 2], t[0][2], t[0][6], t[1][REPS / 2], t[1][2], t[1][6]);
}

typedef struct {
    weights_t *w;
    outs_t *o;
    ds4_gpu_tensor *x, *stream, *lg;
    uint32_t rows;
} timed_ctx;

static int timed_fused(void *p) {
    timed_ctx *c = p;
    return fused(c->w, c->o, c->x, c->stream, 3, true);
}

static int timed_rows(void *p) {
    timed_ctx *c = p;
    return ds4_gpu_router_select_rows_tensor(c->o->id, c->o->wt, c->o->pr, c->w->model, c->w->bytes, c->w->off_bias,
                                             true, NE, USED, 1.5f, c->lg, c->rows) != 0;
}

int main(void) {
    require(ds4_gpu_init() != 0, "Metal init");
    const size_t page = (size_t)getpagesize();
    float *bias = NULL;
    require(posix_memalign((void **)&bias, page, page) == 0, "bias memory");
    for (unsigned e = 0; e < NE_MAX; e++) bias[e] = (float)(e % 5) * 0.0625f - 0.125f;
    require(ds4_gpu_set_model_map(bias, page), "bias map");
    const int selects = check_select(bias, page);
    if (selects < 0) return 1;
    fprintf(stderr, "test_core_router_sort: the 512-thread select (one token, and 1-%d rows a dispatch), 384, 260 and "
            "512 experts, ties and none, bias and none, %d cases: probabilities, ids and weights bit for bit: PASS\n",
            RMAX, selects);
    weights_t w = {0};
    outs_t o[2];
    for (int k = 0; k < 2; k++) {
        o[k].lg = ds4_gpu_tensor_alloc(NE_MAX * 4);
        o[k].pr = ds4_gpu_tensor_alloc(RMAX * NE_MAX * 4);
        o[k].id = ds4_gpu_tensor_alloc(RMAX * USED * 4);
        o[k].wt = ds4_gpu_tensor_alloc(RMAX * USED * 4);
        o[k].md = ds4_gpu_tensor_alloc(FF * 4);
        o[k].mx = ds4_gpu_tensor_alloc(32 * 4);
        o[k].sp = ds4_gpu_tensor_alloc(32 * 4);
        require(o[k].lg && o[k].pr && o[k].id && o[k].wt && o[k].md && o[k].mx && o[k].sp, "fused outputs");
    }
    ds4_gpu_tensor *x = ds4_gpu_tensor_alloc(EMBD * 4), *stream = ds4_gpu_tensor_alloc((uint64_t)EMBD * HC * 4);
    require(x && stream, "fused inputs");
    const int fuseds = check_fused(&w, o, x, stream);
    if (fuseds < 0) return 1;
    fprintf(stderr, "test_core_router_sort: the 256-thread select in the router + shared mid dispatch (F32 and BF16 "
            "routers, with the seam and without, tied router rows and distinct, %d cases, 5120 -> 384, six used): "
            "logits, probabilities, ids, weights, mid and the seam bit for bit: PASS\n", fuseds);
    ds4_gpu_tensor *lg = ds4_gpu_tensor_alloc(RMAX * NE_MAX * 4);
    float *h = malloc(RMAX * NE_MAX * 4);
    require(lg && h, "timed logits");
    for (uint32_t r = 0; r < RMAX; r++) logits_row(h + (uint64_t)r * NE, NE, 0);
    require(ds4_gpu_tensor_write(lg, 0, h, (uint64_t)RMAX * NE * 4), "timed logits write");
    timed_ctx ctx = {.w = &w, .o = &o[0], .x = x, .stream = stream, .lg = lg, .rows = 1};
    timed("router + shared mid + seam, one token (BF16 router)", timed_fused, &ctx);
    static const uint32_t timed_rows_n[] = {1, 4, 8};
    for (unsigned i = 0; i < sizeof(timed_rows_n) / sizeof(*timed_rows_n); i++) {
        char what[64];
        ctx.rows = timed_rows_n[i];
        snprintf(what, sizeof(what), "the select alone, %u row%s a dispatch", ctx.rows, ctx.rows == 1 ? "" : "s");
        timed(what, timed_rows, &ctx);
    }
    require(unsetenv("DS4_METAL_ROUTER_SORT_REGS") == 0, "unsetenv");
    ds4_gpu_tensor_free(lg);
    free(h);
    for (int k = 0; k < 2; k++) {
        ds4_gpu_tensor *t[] = {o[k].lg, o[k].pr, o[k].id, o[k].wt, o[k].md, o[k].mx, o[k].sp};
        for (unsigned i = 0; i < sizeof(t) / sizeof(*t); i++) ds4_gpu_tensor_free(t[i]);
    }
    ds4_gpu_tensor_free(x);
    ds4_gpu_tensor_free(stream);
    ds4_gpu_tensor_free(w.w16);
    free(w.model);
    free(bias);
    ds4_gpu_cleanup();
    return 0;
}

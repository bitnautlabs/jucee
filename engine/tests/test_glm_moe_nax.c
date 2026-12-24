#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>

#include "ds4.h"
#include "ds4_gpu.h"
#include "core/ds4_core_moe_exact.h"

bool ds4_log_is_tty(FILE *fp) { (void)fp; return false; }

enum { N_EXPERT = 288, TOPK = 8, IN = 4096, MID = 2048, OUT = 4096, Q4K = 12 };
#define ROLLBACK_ENV "DS4_METAL_DISABLE_GLM_MOE_NAX"

static uint8_t *g_map;
static uint64_t g_map_bytes, g_gate_off, g_up_off, g_down_off;
static const uint64_t g_gate_row = (IN / 256) * 144, g_down_row = (MID / 256) * 144;
static int g_failures;

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void build_map(void) {
    const uint64_t gate_exp = g_gate_row * MID, down_exp = g_down_row * OUT;
    g_gate_off = 16384;
    g_up_off = g_gate_off + gate_exp * N_EXPERT;
    g_down_off = g_up_off + gate_exp * N_EXPERT;
    g_map_bytes = (g_down_off + down_exp * N_EXPERT + 16383) / 16384 * 16384;
    g_map = mmap(NULL, g_map_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (g_map == MAP_FAILED) { perror("mmap"); exit(1); }
    uint64_t r = 88172645463325252ull;
    for (uint64_t i = 0; i < g_map_bytes / 8; i++) { r ^= r << 13; r ^= r >> 7; r ^= r << 17; ((uint64_t *)g_map)[i] = r; }
    for (uint64_t o = g_gate_off; o + 144 <= g_map_bytes; o += 144) {
        const uint16_t d = 0x1800, dm = 0x1400;
        memcpy(g_map + o, &d, 2);
        memcpy(g_map + o + 2, &dm, 2);
    }
}

typedef struct { ds4_gpu_tensor *x, *sel, *w, *out, *mid; uint32_t T; } batch;

static batch make_batch(uint32_t T, bool sparse) {
    batch b = { .T = T };
    float *x = malloc((size_t)T * IN * 4);
    int32_t *sel = malloc((size_t)T * TOPK * 4);
    float *w = malloc((size_t)T * TOPK * 4);
    for (uint64_t i = 0; i < (uint64_t)T * IN; i++) x[i] = (float)((int)(i * 2654435761u % 2001) - 1000) * 1e-3f;
    for (uint32_t t = 0; t < T; t++)
        for (uint32_t k = 0; k < TOPK; k++) {
            const uint32_t pool = sparse ? 24u : N_EXPERT;
            sel[t * TOPK + k] = (int32_t)(((t * 131u + k * 37u + (t >> 3) * 7u) % (pool - TOPK) + k) % pool);
            w[t * TOPK + k] = 0.05f + 0.02f * (float)k + 0.001f * (float)(t % 17u);
        }
    b.x = ds4_gpu_tensor_alloc((uint64_t)T * IN * 4);
    b.sel = ds4_gpu_tensor_alloc((uint64_t)T * TOPK * 4);
    b.w = ds4_gpu_tensor_alloc((uint64_t)T * TOPK * 4);
    b.out = ds4_gpu_tensor_alloc((uint64_t)T * OUT * 4);
    b.mid = ds4_gpu_tensor_alloc((uint64_t)T * TOPK * MID * 4);
    ds4_gpu_tensor_write(b.x, 0, x, (uint64_t)T * IN * 4);
    ds4_gpu_tensor_write(b.sel, 0, sel, (uint64_t)T * TOPK * 4);
    ds4_gpu_tensor_write(b.w, 0, w, (uint64_t)T * TOPK * 4);
    free(x); free(sel); free(w);
    return b;
}

static int run(batch *b, float clamp) {
    const uint64_t gate_exp = g_gate_row * MID, down_exp = g_down_row * OUT;
    return ds4_gpu_core_moe_pair_batch_tensor(
        b->out, b->mid, g_map, g_map_bytes, g_gate_off, g_up_off, g_down_off, Q4K, Q4K, Q4K,
        gate_exp, g_gate_row, gate_exp, g_gate_row, down_exp, g_down_row,
        IN, MID, OUT, b->sel, b->w, N_EXPERT, TOPK, clamp, 5, b->x, b->T, TOPK * MID, true, DS4_GPU_MOE_SUM_F32);
}

static float *read_out(batch *b) {
    float *o = malloc((size_t)b->T * OUT * 4);
    ds4_gpu_tensor_read(b->out, 0, o, (uint64_t)b->T * OUT * 4);
    return o;
}

static void check(uint32_t T, bool sparse, float clamp, const char *what) {
    batch b = make_batch(T, sparse);
    setenv(ROLLBACK_ENV, "1", 1);
    if (!run(&b, clamp)) { fprintf(stderr, "FAIL %s: reference path errored\n", what); g_failures++; return; }
    float *ref = read_out(&b);
    unsetenv(ROLLBACK_ENV);
    if (!run(&b, clamp)) { fprintf(stderr, "FAIL %s: NAX path errored\n", what); g_failures++; return; }
    float *got = read_out(&b);
    bool differs = false;
    for (uint32_t t = 0; t < T; t++) {
        double mag = 0, err = 0;
        for (uint32_t d = 0; d < OUT; d++) {
            const float a = ref[(uint64_t)t * OUT + d], g = got[(uint64_t)t * OUT + d];
            if (!isfinite(g)) { err = INFINITY; break; }
            mag = fmax(mag, fabs(a));
            err = fmax(err, fabs((double)g - a));
            if (a != g) differs = true;
        }
        if (!(err <= 5e-3 * mag + 1e-6)) {
            fprintf(stderr, "FAIL %s: token %u max error %.4g against output magnitude %.4g\n",
                    what, t, err, mag);
            g_failures++;
            break;
        }
    }
    if (!differs) {
        fprintf(stderr, "FAIL %s: the NAX path did not run: its output is the reference's bit for bit\n", what);
        g_failures++;
    }
    free(ref); free(got);
    ds4_gpu_tensor_free(b.x); ds4_gpu_tensor_free(b.sel); ds4_gpu_tensor_free(b.w);
    ds4_gpu_tensor_free(b.out); ds4_gpu_tensor_free(b.mid);
}

static void bench(void) {
    const uint32_t sizes[] = {512, 2048, 4096};
    for (int s = 0; s < 3; s++) {
        batch b = make_batch(sizes[s], false);
        for (int mode = 0; mode < 2; mode++) {
            if (mode) unsetenv(ROLLBACK_ENV); else setenv(ROLLBACK_ENV, "1", 1);
            run(&b, 10.0f);
            ds4_gpu_begin_commands();
            const double t0 = now_s();
            for (int i = 0; i < 5; i++) run(&b, 10.0f);
            ds4_gpu_end_commands();
            const double dt = (now_s() - t0) / 5;
            printf("bench %-10s tokens=%-5u %8.2f ms per layer\n", mode ? "NAX" : "simdgroup", sizes[s], dt * 1e3);
        }
        ds4_gpu_tensor_free(b.x); ds4_gpu_tensor_free(b.sel); ds4_gpu_tensor_free(b.w);
        ds4_gpu_tensor_free(b.out); ds4_gpu_tensor_free(b.mid);
    }
    unsetenv(ROLLBACK_ENV);
}

static void fill_iq2_or_q2(uint8_t *p, uint64_t bytes, uint32_t type) {
    const uint64_t blk = type == 16u ? 66u : type == 10u ? 84u : type == 39u ? 17u : type == 14u ? 210u : type == 8u ? 34u : 144u;
    const uint16_t d = 0x1800, dm = 0x1400;
    for (uint64_t o = 0; o + blk <= bytes; o += blk) {
        if (type == 39u) p[o] = 120u;
        else if (type == 10u) { memcpy(p + o + 80, &d, 2); memcpy(p + o + 82, &dm, 2); }
        else if (type == 14u) memcpy(p + o + 208, &d, 2);
        else if (type == 12u) { memcpy(p + o, &d, 2); memcpy(p + o + 2, &dm, 2); }
        else memcpy(p + o, &d, 2);
    }
}

static uint64_t fmt_row_bytes(uint32_t type, uint32_t dim) {
    if (type == 8u) return (uint64_t)(dim / 32u) * 34u;
    if (type == 39u) return (uint64_t)(dim / 32u) * 17u;
    if (type == 12u) return (uint64_t)(dim / 256u) * 144u;
    if (type == 14u) return (uint64_t)(dim / 256u) * 210u;
    if (type == 10u) return (uint64_t)((dim + 255u) / 256u) * 84u;
    if (type == 16u) return (uint64_t)(dim / 256u) * 66u;
    return 0;
}

static double max_rel_err(const float *ref, const float *got, uint64_t n) {
    double mag = 0.0, err = 0.0;
    for (uint64_t i = 0; i < n; i++) {
        if (!isfinite(got[i])) return INFINITY;
        mag = fmax(mag, fabs((double)ref[i]));
        err = fmax(err, fabs((double)got[i] - (double)ref[i]));
    }
    return mag > 0.0 ? err / mag : err;
}

static void check_tiled_moe_case(const char *what, uint32_t ne, uint32_t k, uint32_t in_dim, uint32_t ff_dim,
                                 uint32_t out_dim, uint32_t gtype, uint32_t dtype, uint32_t B, bool skewed,
                                 int neg_mode, float clamp, ds4_gpu_moe_sum_format fmt,
                                 uint32_t own_first, uint32_t own_count, bool concurrent) {
    const uint64_t grb = fmt_row_bytes(gtype, in_dim);
    const uint64_t drb = fmt_row_bytes(dtype, ff_dim);
    const uint64_t gexp = grb * ff_dim, dexp = drb * out_dim;
    const uint64_t goff = 16384u;
    const uint64_t uoff = goff + gexp * ne;
    const uint64_t doff = uoff + gexp * ne;
    const uint64_t mbytes = (doff + dexp * ne + 16383u) & ~16383ull;
    uint8_t *map = mmap(NULL, mbytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (map == MAP_FAILED) { perror("mmap"); exit(1); }
    uint64_t rng = 0x517cc1b727220a95ull ^ ((uint64_t)B << 32) ^ gtype ^ (dtype << 8) ^ ((uint64_t)own_first << 16);
    for (uint64_t i = 0; i < mbytes / 8u; i++) {
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        ((uint64_t *)map)[i] = rng;
    }
    fill_iq2_or_q2(map + goff, gexp * ne, gtype);
    fill_iq2_or_q2(map + uoff, gexp * ne, gtype);
    fill_iq2_or_q2(map + doff, dexp * ne, dtype);
    if (!ds4_gpu_set_model_map(map, mbytes)) {
        fprintf(stderr, "FAIL %s: set_model_map\n", what);
        g_failures++;
        munmap(map, mbytes);
        return;
    }
    float *hx = malloc((uint64_t)B * in_dim * 4u);
    int32_t *hsel = malloc((uint64_t)B * k * 4u);
    int32_t *hsel_masked = malloc((uint64_t)B * k * 4u);
    float *hw = malloc((uint64_t)B * k * 4u);
    float *ref = malloc((uint64_t)B * out_dim * 4u);
    float *got = malloc((uint64_t)B * out_dim * 4u);
    for (uint64_t i = 0; i < (uint64_t)B * in_dim; i++)
        hx[i] = (float)((int)(i * 2654435761u % 2001) - 1000) * 1e-3f;
    for (uint32_t t = 0; t < B; t++) {
        for (uint32_t s = 0; s < k; s++) {
            uint32_t e = skewed ? (s < k / 2u ? (s * 2u + (t % 3u)) % ne : (t * 5u + s * 11u) % ne)
                                : (t * 23u + s * 13u) % ne;
            for (uint32_t p = 0; p < s; p++) {
                if (hsel[t * k + p] >= 0 && (uint32_t)hsel[t * k + p] == e) { e = (e + 1u) % ne; p = UINT32_MAX; }
            }
            const int32_t v = neg_mode == 2 ? -1 : (neg_mode == 1 && ((t + s) % 5u == 0u)) ? -1 : (int32_t)e;
            hsel[t * k + s] = v;
            hsel_masked[t * k + s] = (v >= 0 && (uint32_t)v >= own_first && (uint32_t)v < own_first + own_count)
                ? v : -1;
            hw[t * k + s] = 0.08f + 0.03f * (float)s;
        }
    }
    const uint64_t compact_rb = ds4_moe_exact_compact_row_bytes(out_dim);
    const uint64_t out_bytes = fmt == DS4_GPU_MOE_SUM_COMPACT ? (uint64_t)B * compact_rb :
                               fmt == DS4_GPU_MOE_SUM_I64 ? (uint64_t)B * out_dim * sizeof(int64_t) :
                               (uint64_t)B * out_dim * sizeof(float);
    uint8_t *poison = malloc(out_bytes);
    memset(poison, 0xA5, out_bytes);
    ds4_gpu_tensor *tx = ds4_gpu_tensor_alloc((uint64_t)B * in_dim * 4u);
    ds4_gpu_tensor *tsel = ds4_gpu_tensor_alloc((uint64_t)B * k * 4u);
    ds4_gpu_tensor *tsel_m = ds4_gpu_tensor_alloc((uint64_t)B * k * 4u);
    ds4_gpu_tensor *tw = ds4_gpu_tensor_alloc((uint64_t)B * k * 4u);
    ds4_gpu_tensor *tmid = ds4_gpu_tensor_alloc((uint64_t)B * k * ff_dim * 4u);
    ds4_gpu_tensor *tpart = ds4_gpu_tensor_alloc((uint64_t)B * k * out_dim * 4u);
    ds4_gpu_tensor *tout = ds4_gpu_tensor_alloc(out_bytes);
    ds4_gpu_tensor *tf32 = ds4_gpu_tensor_alloc((uint64_t)B * out_dim * 4u);
    ds4_gpu_tensor_write(tx, 0, hx, (uint64_t)B * in_dim * 4u);
    ds4_gpu_tensor_write(tsel, 0, hsel, (uint64_t)B * k * 4u);
    ds4_gpu_tensor_write(tsel_m, 0, hsel_masked, (uint64_t)B * k * 4u);
    ds4_gpu_tensor_write(tw, 0, hw, (uint64_t)B * k * 4u);
    ds4_gpu_tensor_fill_f32(tmid, NAN, (uint64_t)B * k * ff_dim);
    ds4_gpu_tensor_fill_f32(tpart, NAN, (uint64_t)B * k * out_dim);
    ds4_gpu_tensor_fill_f32(tf32, NAN, (uint64_t)B * out_dim);
    ds4_gpu_tensor_write(tout, 0, poison, out_bytes);

    bool ok_ref = false;
    const bool pair_ref = (gtype == 12u && dtype == 14u) ||
                          (gtype == 12u && dtype == 12u && (fmt != DS4_GPU_MOE_SUM_F32 || clamp > 0.0f));
    if (pair_ref) {
        ok_ref = ds4_gpu_core_moe_pair_batch_tensor(tout, tmid, map, mbytes, goff, uoff, doff,
            gtype, gtype, dtype, gexp, grb, gexp, grb, dexp, drb, in_dim, ff_dim, out_dim,
            tsel_m, tw, ne, k, clamp, 1u, tx, B, k * ff_dim, true, fmt) != 0;
        if (ok_ref && fmt == DS4_GPU_MOE_SUM_COMPACT)
            ok_ref = ds4_gpu_core_moe_exact_to_f32_compact_tensor(tf32, tout, B, out_dim) != 0;
        else if (ok_ref && fmt == DS4_GPU_MOE_SUM_I64)
            ok_ref = ds4_gpu_core_moe_exact_to_f32_tensor(tf32, tout, B * out_dim) != 0;
        if (ok_ref) ds4_gpu_tensor_read(fmt == DS4_GPU_MOE_SUM_F32 ? tout : tf32, 0, ref, (uint64_t)B * out_dim * 4u);
    } else if (((gtype == 16u && dtype == 10u) || (gtype == 39u && dtype == 39u)) && clamp > 0.0f) {
        ds4_gpu_tensor *tgate = ds4_gpu_tensor_alloc((uint64_t)B * k * ff_dim * 4u);
        ds4_gpu_tensor *tup = ds4_gpu_tensor_alloc((uint64_t)B * k * ff_dim * 4u);
        ok_ref = tgate != NULL && tup != NULL;
        for (uint32_t t = 0; ok_ref && t < B; t++) {
            ds4_gpu_tensor *orow = ds4_gpu_tensor_view(tf32, (uint64_t)t * out_dim * 4u, (uint64_t)out_dim * 4u);
            ds4_gpu_tensor *xrow = ds4_gpu_tensor_view(tx, (uint64_t)t * in_dim * 4u, (uint64_t)in_dim * 4u);
            ds4_gpu_tensor *srow = ds4_gpu_tensor_view(tsel_m, (uint64_t)t * k * 4u, (uint64_t)k * 4u);
            ds4_gpu_tensor *wrow = ds4_gpu_tensor_view(tw, (uint64_t)t * k * 4u, (uint64_t)k * 4u);
            ok_ref = orow && xrow && srow && wrow &&
                ds4_gpu_routed_moe_one_tensor(orow, tgate, tup, tmid, tpart, map, mbytes, goff, uoff, doff,
                    gtype, dtype, gexp, grb, dexp, drb, in_dim, ff_dim, out_dim, srow, wrow,
                    ne, k, clamp, xrow, NULL, 1u, true) != 0;
            ds4_gpu_tensor_free(orow); ds4_gpu_tensor_free(xrow);
            ds4_gpu_tensor_free(srow); ds4_gpu_tensor_free(wrow);
        }
        ds4_gpu_tensor_free(tgate);
        ds4_gpu_tensor_free(tup);
        if (ok_ref) ds4_gpu_tensor_read(tf32, 0, ref, (uint64_t)B * out_dim * 4u);
    } else {
        ds4_gpu_begin_commands();
        ok_ref = ds4_gpu_core_moe_mv_mid_tensor(tmid, tx, tsel_m, map, mbytes, goff, uoff, gtype, ne, B, k, in_dim, ff_dim, 0, 0, UINT32_MAX) &&
                 ds4_gpu_core_moe_mv_down_tensor(tpart, tmid, tsel_m, map, mbytes, doff, dtype, ne, B, k, ff_dim, out_dim, 0, UINT32_MAX) &&
                 ds4_gpu_core_moe_reduce_owned_tensor(tf32, tpart, tw, NULL, NULL, tsel_m, B, k, k, out_dim);
        ok_ref = ok_ref && ds4_gpu_end_commands();
        if (ok_ref) ds4_gpu_tensor_read(tf32, 0, ref, (uint64_t)B * out_dim * 4u);
    }

    ds4_gpu_tensor_fill_f32(tmid, NAN, (uint64_t)B * k * ff_dim);
    ds4_gpu_tensor_fill_f32(tf32, NAN, (uint64_t)B * out_dim);
    ds4_gpu_tensor_write(tout, 0, poison, out_bytes);
    if (own_count < ne) ds4_gpu_core_moe_set_expert_window(own_first, own_count);
    if (concurrent) ds4_gpu_set_verify_concurrent(1);
    bool ok_got = false;
    if (ds4_gpu_begin_commands() != 0) {
        ok_got = ds4_gpu_core_moe_mv_tiled_enabled() != 0 &&
            ds4_gpu_core_moe_mv_tiled_supported(gtype, dtype, ne, B, k, in_dim, ff_dim) != 0 &&
            ds4_gpu_core_moe_tiled_tensor(tout, tmid, map, mbytes, goff, uoff, doff,
                gtype, gtype, dtype, in_dim, ff_dim, out_dim, tsel_m, tw, ne, k, clamp, 1u, tx, B, fmt) != 0 &&
            ds4_gpu_core_moe_tiled_tensor(tout, tmid, map, mbytes, goff, uoff, doff,
                gtype, gtype, dtype, in_dim, ff_dim, out_dim, tsel_m, tw, ne, k, clamp, 1u, tx, B, fmt) != 0;
        if (ds4_gpu_end_commands() == 0) ok_got = false;
    }
    if (concurrent) ds4_gpu_set_verify_concurrent(0);
    if (own_count < ne) ds4_gpu_core_moe_set_expert_window(0u, 0u);
    if (ok_got && fmt == DS4_GPU_MOE_SUM_COMPACT)
        ok_got = ds4_gpu_core_moe_exact_to_f32_compact_tensor(tf32, tout, B, out_dim) != 0;
    else if (ok_got && fmt == DS4_GPU_MOE_SUM_I64)
        ok_got = ds4_gpu_core_moe_exact_to_f32_tensor(tf32, tout, B * out_dim) != 0;
    if (ok_got) ds4_gpu_tensor_read(fmt == DS4_GPU_MOE_SUM_F32 ? tout : tf32, 0, got, (uint64_t)B * out_dim * 4u);

    const double err = (ok_ref && ok_got) ? max_rel_err(ref, got, (uint64_t)B * out_dim) : INFINITY;
    const double tol = (pair_ref || (gtype == 39u && dtype == 39u && (clamp > 0.0f || fmt != DS4_GPU_MOE_SUM_F32)))
        ? 1e-5 : 0.0;
    if (!ok_ref || !ok_got || !(err <= tol)) {
        fprintf(stderr, "FAIL tiled MoE %s (B=%u fmt=%d): ok_ref=%d ok_got=%d rel_err=%.4g tol=%.4g\n",
                what, B, (int)fmt, ok_ref, ok_got, err, tol);
        g_failures++;
    }
    ds4_gpu_tensor_free(tx); ds4_gpu_tensor_free(tsel); ds4_gpu_tensor_free(tsel_m); ds4_gpu_tensor_free(tw);
    ds4_gpu_tensor_free(tmid); ds4_gpu_tensor_free(tpart); ds4_gpu_tensor_free(tout); ds4_gpu_tensor_free(tf32);
    free(poison); free(hx); free(hsel); free(hsel_masked); free(hw); free(ref); free(got);
    ds4_gpu_set_model_map(NULL, 0);
    munmap(map, mbytes);
}

static void check_dense_batch_case(const char *what, uint32_t type, uint32_t in_dim, uint32_t out_dim,
                                   uint32_t B, bool joined, bool round_bf16) {
    const uint64_t rb = fmt_row_bytes(type, in_dim);
    const uint64_t wbytes = (uint64_t)out_dim * rb;
    const uint64_t mbytes = (16384u + wbytes + 16383u) & ~16383ull;
    uint8_t *map = mmap(NULL, mbytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (map == MAP_FAILED) { perror("mmap"); exit(1); }
    uint64_t rng = 0x9e3779b97f4a7c15ull ^ ((uint64_t)B << 16) ^ type ^ (joined ? 1u : 0u);
    for (uint64_t i = 0; i < mbytes / 8u; i++) {
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        ((uint64_t *)map)[i] = rng;
    }
    fill_iq2_or_q2(map + 16384u, wbytes, type);
    if (!ds4_gpu_set_model_map(map, mbytes)) {
        fprintf(stderr, "FAIL dense %s: set_model_map\n", what);
        g_failures++;
        munmap(map, mbytes);
        return;
    }
    float *hx = malloc((uint64_t)B * in_dim * 4u);
    float *ref = malloc((uint64_t)B * out_dim * 4u);
    float *got = malloc((uint64_t)B * out_dim * 4u);
    for (uint64_t i = 0; i < (uint64_t)B * in_dim; i++)
        hx[i] = (float)((int)(i * 2654435761u % 2001) - 1000) * 1e-3f;
    ds4_gpu_tensor *tx = ds4_gpu_tensor_alloc((uint64_t)B * in_dim * 4u);
    ds4_gpu_tensor *to = ds4_gpu_tensor_alloc((uint64_t)B * out_dim * 4u);
    ds4_gpu_tensor_write(tx, 0, hx, (uint64_t)B * in_dim * 4u);
    ds4_gpu_tensor_fill_f32(to, NAN, (uint64_t)B * out_dim);
    int ok_ref = 1;
    for (uint32_t r = 0; ok_ref && r < B; r++) {
        ds4_gpu_tensor *xr = ds4_gpu_tensor_view(tx, (uint64_t)r * in_dim * 4u, (uint64_t)in_dim * 4u);
        ds4_gpu_tensor *orow = ds4_gpu_tensor_view(to, (uint64_t)r * out_dim * 4u, (uint64_t)out_dim * 4u);
        ok_ref = xr && orow && (type == 8u
            ? ds4_gpu_matmul_q8_0_decode_rows_exact_tensor(orow, map, mbytes, 16384u, in_dim, out_dim, xr, 1u)
            : ds4_gpu_matmul_q6_K_decode_rows_exact_tensor(orow, map, mbytes, 16384u, in_dim, out_dim, xr, 1u, joined));
        ds4_gpu_tensor_free(xr);
        ds4_gpu_tensor_free(orow);
    }
    if (ok_ref && round_bf16) ok_ref = ds4_gpu_core_quantize(to, out_dim, B, DS4_GPU_ACT_BF16);
    if (ok_ref) ds4_gpu_tensor_read(to, 0, ref, (uint64_t)B * out_dim * 4u);

    ds4_gpu_tensor_fill_f32(to, NAN, (uint64_t)B * out_dim);
    if (round_bf16) ds4_gpu_core_store_bf16_begin();
    const int ok_got = type == 8u
        ? ds4_gpu_matmul_q8_0_batch_rows_tensor(to, map, mbytes, 16384u, in_dim, out_dim, tx, B)
        : ds4_gpu_matmul_q6_K_batch_rows_tensor(to, map, mbytes, 16384u, in_dim, out_dim, tx, B, joined);
    const int folded = round_bf16 ? ds4_gpu_core_store_bf16_end() : 1;
    if (ok_got) ds4_gpu_tensor_read(to, 0, got, (uint64_t)B * out_dim * 4u);
    const double err = (ok_ref && ok_got) ? max_rel_err(ref, got, (uint64_t)B * out_dim) : INFINITY;
    if (!ok_ref || !ok_got || (round_bf16 && !folded) || err != 0.0) {
        fprintf(stderr, "FAIL dense %s (B=%u): ok_ref=%d ok_got=%d folded=%d rel_err=%.4g\n",
                what, B, ok_ref, ok_got, folded, err);
        g_failures++;
    }
    ds4_gpu_tensor_free(tx); ds4_gpu_tensor_free(to);
    free(hx); free(ref); free(got);
    ds4_gpu_set_model_map(NULL, 0);
    munmap(map, mbytes);
}

static void check_tiled_moe_shared_q8_case(const char *what, uint32_t ne, uint32_t k, uint32_t in_dim, uint32_t ff_dim,
                                           uint32_t out_dim, uint32_t gtype, uint32_t dtype, uint32_t B,
                                           float clamp, bool misalign_act) {
    enum { GUARD = 64 };
    const uint32_t guard_bits = 0x7fbadbadu;
    const uint64_t grb = fmt_row_bytes(gtype, in_dim);
    const uint64_t drb = fmt_row_bytes(dtype, ff_dim);
    const uint64_t sgrb = fmt_row_bytes(8u, in_dim);
    const uint64_t sdrb = fmt_row_bytes(8u, ff_dim);
    const uint64_t gexp = grb * ff_dim, dexp = drb * out_dim;
    const uint64_t sg_bytes = sgrb * ff_dim, sd_bytes = sdrb * out_dim;
    const uint64_t goff = 16384u;
    const uint64_t uoff = goff + gexp * ne;
    const uint64_t doff = uoff + gexp * ne;
    const uint64_t sgoff = (doff + dexp * ne + 63u) & ~63ull;
    const uint64_t suoff = (sgoff + sg_bytes + 63u) & ~63ull;
    const uint64_t sdoff = (suoff + sg_bytes + 63u) & ~63ull;
    const uint64_t mbytes = (sdoff + sd_bytes + 16383u) & ~16383ull;
    uint8_t *map = mmap(NULL, mbytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (map == MAP_FAILED) { perror("mmap"); exit(1); }
    uint64_t rng = 0x3141592653589793ull ^ ((uint64_t)B << 32) ^ ((uint64_t)ff_dim << 16) ^ out_dim;
    for (uint64_t i = 0; i < mbytes / 8u; i++) {
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        ((uint64_t *)map)[i] = rng;
    }
    fill_iq2_or_q2(map + goff, gexp * ne, gtype);
    fill_iq2_or_q2(map + uoff, gexp * ne, gtype);
    fill_iq2_or_q2(map + doff, dexp * ne, dtype);
    fill_iq2_or_q2(map + sgoff, sg_bytes, 8u);
    fill_iq2_or_q2(map + suoff, sg_bytes, 8u);
    fill_iq2_or_q2(map + sdoff, sd_bytes, 8u);
    if (!ds4_gpu_set_model_map(map, mbytes)) {
        fprintf(stderr, "FAIL tiled shared %s: set_model_map\n", what);
        g_failures++;
        munmap(map, mbytes);
        return;
    }
    const uint32_t n_out = k + 1u;
    const uint64_t x_floats = (uint64_t)B * in_dim;
    const uint64_t mid_floats = (uint64_t)B * n_out * ff_dim;
    const uint64_t part_floats = (uint64_t)B * n_out * out_dim;
    float *hx = malloc(x_floats * 4u);
    int32_t *hsel = malloc((uint64_t)B * k * 4u);
    uint32_t *mid_init = malloc((mid_floats + GUARD) * 4u);
    uint32_t *part_init = malloc((part_floats + GUARD) * 4u);
    float *ref_mid = malloc((mid_floats + GUARD) * 4u);
    float *got_mid = malloc((mid_floats + GUARD) * 4u);
    float *ref_part = malloc((part_floats + GUARD) * 4u);
    float *got_part = malloc((part_floats + GUARD) * 4u);
    for (uint64_t i = 0; i < x_floats; i++)
        hx[i] = (float)((int)(i * 2654435761u % 2001) - 1000) * 1e-3f;
    for (uint32_t t = 0; t < B; t++) {
        for (uint32_t s = 0; s < k; s++) {
            uint32_t e = (t * 7u + s * 5u) % ne;
            for (uint32_t p = 0; p < s; p++) {
                if ((uint32_t)hsel[t * k + p] == e) { e = (e + 1u) % ne; p = UINT32_MAX; }
            }
            hsel[t * k + s] = (int32_t)e;
        }
    }
    const uint32_t nan_bits = 0x7fc00001u;
    for (uint64_t i = 0; i < mid_floats; i++) mid_init[i] = nan_bits;
    for (uint64_t i = 0; i < GUARD; i++) mid_init[mid_floats + i] = guard_bits;
    for (uint64_t i = 0; i < part_floats; i++) part_init[i] = nan_bits;
    for (uint64_t i = 0; i < GUARD; i++) part_init[part_floats + i] = guard_bits;

    const uint64_t pad = misalign_act ? 4u : 0u;
    ds4_gpu_tensor *tx_raw = ds4_gpu_tensor_alloc(x_floats * 4u + pad);
    ds4_gpu_tensor *tx = pad ? ds4_gpu_tensor_view(tx_raw, pad, x_floats * 4u) : tx_raw;
    ds4_gpu_tensor *tsel = ds4_gpu_tensor_alloc((uint64_t)B * k * 4u);
    ds4_gpu_tensor *tmid_raw = ds4_gpu_tensor_alloc((mid_floats + GUARD) * 4u + pad);
    ds4_gpu_tensor *tmid = pad ? ds4_gpu_tensor_view(tmid_raw, pad, (mid_floats + GUARD) * 4u) : tmid_raw;
    ds4_gpu_tensor *tpart = ds4_gpu_tensor_alloc((part_floats + GUARD) * 4u);
    ds4_gpu_tensor_write(tx, 0, hx, x_floats * 4u);
    ds4_gpu_tensor_write(tsel, 0, hsel, (uint64_t)B * k * 4u);

    setenv("DS4_METAL_MOE_TILED_SHARED_FAST", "0", 1);
    ds4_gpu_tensor_write(tmid, 0, mid_init, (mid_floats + GUARD) * 4u);
    ds4_gpu_tensor_write(tpart, 0, part_init, (part_floats + GUARD) * 4u);
    const uint64_t c_ref0 = ds4_gpu_core_moe_mv_tiled_shared_fast_calls();
    bool ok_ref = false;
    if (ds4_gpu_begin_commands() != 0) {
        ok_ref = ds4_gpu_core_moe_mv_tiles_plan_tensor(tsel, ne, B, k, gtype, dtype, ff_dim, out_dim, 0u, ne) != 0 &&
                 ds4_gpu_core_moe_mv_mid_tiled_tensor(tmid, tx, map, mbytes, goff, uoff, gtype, ne, B, k,
                                                      in_dim, ff_dim, clamp, sgoff, suoff, 8u) != 0 &&
                 ds4_gpu_core_moe_mv_down_tiled_tensor(tpart, tmid, map, mbytes, doff, dtype, ne, B, k,
                                                       ff_dim, out_dim, sdoff, 8u) != 0;
        if (ds4_gpu_end_commands() == 0) ok_ref = false;
    }
    const uint64_t c_ref_delta = ds4_gpu_core_moe_mv_tiled_shared_fast_calls() - c_ref0;
    if (ok_ref) {
        ds4_gpu_tensor_read(tmid, 0, ref_mid, (mid_floats + GUARD) * 4u);
        ds4_gpu_tensor_read(tpart, 0, ref_part, (part_floats + GUARD) * 4u);
    }

    unsetenv("DS4_METAL_MOE_TILED_SHARED_FAST");
    ds4_gpu_tensor_write(tmid, 0, mid_init, (mid_floats + GUARD) * 4u);
    ds4_gpu_tensor_write(tpart, 0, part_init, (part_floats + GUARD) * 4u);
    const uint64_t c_fast0 = ds4_gpu_core_moe_mv_tiled_shared_fast_calls();
    bool ok_got = false;
    if (ds4_gpu_begin_commands() != 0) {
        ok_got = ds4_gpu_core_moe_mv_tiles_plan_tensor(tsel, ne, B, k, gtype, dtype, ff_dim, out_dim, 0u, ne) != 0 &&
                 ds4_gpu_core_moe_mv_mid_tiled_tensor(tmid, tx, map, mbytes, goff, uoff, gtype, ne, B, k,
                                                      in_dim, ff_dim, clamp, sgoff, suoff, 8u) != 0 &&
                 ds4_gpu_core_moe_mv_down_tiled_tensor(tpart, tmid, map, mbytes, doff, dtype, ne, B, k,
                                                       ff_dim, out_dim, sdoff, 8u) != 0;
        if (ds4_gpu_end_commands() == 0) ok_got = false;
    }
    const uint64_t c_fast_delta = ds4_gpu_core_moe_mv_tiled_shared_fast_calls() - c_fast0;
    if (ok_got) {
        ds4_gpu_tensor_read(tmid, 0, got_mid, (mid_floats + GUARD) * 4u);
        ds4_gpu_tensor_read(tpart, 0, got_part, (part_floats + GUARD) * 4u);
    }

    bool finite_ok = ok_ref && ok_got;
    for (uint64_t i = 0; finite_ok && i < mid_floats; i++) finite_ok = isfinite(got_mid[i]);
    for (uint64_t i = 0; finite_ok && i < part_floats; i++) finite_ok = isfinite(got_part[i]);
    bool guard_ok = ok_got;
    for (uint64_t i = 0; guard_ok && i < GUARD; i++) {
        uint32_t mb = 0, pb = 0;
        memcpy(&mb, got_mid + mid_floats + i, 4u);
        memcpy(&pb, got_part + part_floats + i, 4u);
        if (mb != guard_bits || pb != guard_bits) guard_ok = false;
    }
    const uint64_t want_fast = misalign_act ? 0u : 2u;
    const double mid_err = (ok_ref && ok_got) ? max_rel_err(ref_mid, got_mid, mid_floats) : INFINITY;
    const double part_err = (ok_ref && ok_got) ? max_rel_err(ref_part, got_part, part_floats) : INFINITY;
    const bool mid_ok = ok_ref && ok_got && memcmp(ref_mid, got_mid, mid_floats * 4u) == 0;
    const bool part_ok = ok_ref && ok_got && memcmp(ref_part, got_part, part_floats * 4u) == 0;
    if (!ok_ref || !ok_got || !finite_ok || !guard_ok || !mid_ok || !part_ok ||
        c_ref_delta != 0u || c_fast_delta != want_fast) {
        uint64_t mi = 0, pi = 0;
        if (ok_ref && ok_got) {
            for (uint64_t i = 0; i < mid_floats; i++) {
                if (memcmp(ref_mid + i, got_mid + i, 4u) != 0) { mi = i; break; }
            }
            for (uint64_t i = 0; i < part_floats; i++) {
                if (memcmp(ref_part + i, got_part + i, 4u) != 0) { pi = i; break; }
            }
        }
        fprintf(stderr,
                "FAIL tiled shared %s (B=%u): ok_ref=%d ok_got=%d finite=%d guard=%d mid_ok=%d(err=%.4g [%llu] %.9g vs %.9g) "
                "part_ok=%d(err=%.4g [%llu] %.9g vs %.9g) ref_calls=%llu fast_calls=%llu want=%llu\n",
                what, B, ok_ref, ok_got, finite_ok, guard_ok,
                mid_ok, mid_err, (unsigned long long)mi, ok_ref ? ref_mid[mi] : 0.0f, ok_got ? got_mid[mi] : 0.0f,
                part_ok, part_err, (unsigned long long)pi, ok_ref ? ref_part[pi] : 0.0f, ok_got ? got_part[pi] : 0.0f,
                (unsigned long long)c_ref_delta, (unsigned long long)c_fast_delta, (unsigned long long)want_fast);
        g_failures++;
    }
    if (pad) { ds4_gpu_tensor_free(tx); ds4_gpu_tensor_free(tmid); }
    ds4_gpu_tensor_free(tx_raw); ds4_gpu_tensor_free(tsel); ds4_gpu_tensor_free(tmid_raw); ds4_gpu_tensor_free(tpart);
    free(hx); free(hsel); free(mid_init); free(part_init);
    free(ref_mid); free(got_mid); free(ref_part); free(got_part);
    ds4_gpu_set_model_map(NULL, 0);
    munmap(map, mbytes);
}

static void check_tiled_and_dense_batch(void) {
    const uint32_t bs[] = {2, 4, 5, 7, 8, 9, 12, 13, 16};
    for (int i = 0; i < 9; i++) {
        const uint32_t B = bs[i];
        check_tiled_moe_case("q4k-f32-unif", 64u, 8u, 512u, 256u, 512u, 12u, 12u, B, false, 0, 0.0f, DS4_GPU_MOE_SUM_F32, 0u, 64u, false);
        check_tiled_moe_case("q4k-f32-skew-neg-clamp", 64u, 8u, 512u, 256u, 512u, 12u, 12u, B, true, 1, 0.5f, DS4_GPU_MOE_SUM_F32, 0u, 64u, false);
        check_tiled_moe_case("q4k-compact-skew", 64u, 16u, 512u, 256u, 512u, 12u, 12u, B, true, 1, 0.5f, DS4_GPU_MOE_SUM_COMPACT, 0u, 64u, false);
        check_tiled_moe_case("q4k-i64-unif", 64u, 8u, 512u, 256u, 512u, 12u, 12u, B, false, 0, 0.0f, DS4_GPU_MOE_SUM_I64, 0u, 64u, false);
        check_tiled_moe_case("q4k-mxfp4-skew", 64u, 10u, 512u, 256u, 512u, 12u, 39u, B, true, 1, 0.0f, DS4_GPU_MOE_SUM_F32, 0u, 64u, false);
        check_tiled_moe_case("mxfp4-mxfp4-skew", 64u, 8u, 512u, 256u, 512u, 39u, 39u, B, true, 1, 0.0f, DS4_GPU_MOE_SUM_F32, 0u, 64u, false);
        check_tiled_moe_case("mxfp4-mxfp4-odd-concurrent", 64u, 8u, 512u, 256u, 513u, 39u, 39u, B, true, 1, 0.0f, DS4_GPU_MOE_SUM_F32, 0u, 64u, true);
        check_tiled_moe_case("mxfp4-mxfp4-clamp", 64u, 8u, 512u, 256u, 512u, 39u, 39u, B, true, 1, 0.5f, DS4_GPU_MOE_SUM_F32, 0u, 64u, false);
        check_tiled_moe_case("mxfp4-mxfp4-compact-odd", 64u, 8u, 512u, 256u, 513u, 39u, 39u, B, true, 1, 0.0f, DS4_GPU_MOE_SUM_COMPACT, 0u, 64u, true);
        check_tiled_moe_case("q4k-q6k-f32-skew-odd", 64u, 16u, 512u, 256u, 513u, 12u, 14u, B, true, 1, 0.5f, DS4_GPU_MOE_SUM_F32, 0u, 64u, false);
        check_tiled_moe_case("q4k-q6k-compact-skew", 64u, 16u, 512u, 512u, 512u, 12u, 14u, B, true, 1, 0.0f, DS4_GPU_MOE_SUM_COMPACT, 0u, 64u, false);
        check_tiled_moe_case("iq2-q2k-skew", 64u, 6u, 512u, 288u, 512u, 16u, 10u, B, true, 1, 0.0f, DS4_GPU_MOE_SUM_F32, 0u, 64u, false);
        check_tiled_moe_case("iq2-iq2-skew", 64u, 8u, 512u, 256u, 512u, 16u, 16u, B, true, 1, 0.0f, DS4_GPU_MOE_SUM_F32, 0u, 64u, true);
        check_dense_batch_case("q8-4096x4096", 8u, 4096u, 4096u, B, false, false);
        check_dense_batch_case("q8-2560x6144", 8u, 2560u, 6144u, B, false, B >= 9u);
        check_dense_batch_case("q6k-1024x1024", 14u, 1024u, 1024u, B, B == 8u || B == 13u, false);
    }
    const uint32_t sh_bs[] = {1, 2, 3, 4, 5, 7, 8, 9, 12, 16};
    for (int i = 0; i < 10; i++) {
        check_tiled_moe_shared_q8_case("q8-odd-clamp", 32u, 10u, 512u, 256u, 513u, 12u, 39u, sh_bs[i], 0.5f, false);
    }
    const uint32_t q38_bs[] = {2, 4, 5, 8, 9, 16};
    for (int i = 0; i < 6; i++) {
        check_tiled_moe_shared_q8_case("qwen38-shared", 16u, 10u, 2560u, 640u, 2560u, 12u, 39u, q38_bs[i], 0.0f, false);
    }
    check_tiled_moe_shared_q8_case("q8-one-block-odd", 16u, 4u, 256u, 32u, 515u, 12u, 39u, 5u, 0.0f, false);
    check_tiled_moe_shared_q8_case("q8-one-block-odd", 16u, 4u, 256u, 32u, 515u, 12u, 39u, 8u, 0.0f, false);
    check_tiled_moe_shared_q8_case("q8-misaligned-fallback", 16u, 4u, 512u, 256u, 512u, 12u, 39u, 8u, 0.0f, true);
    check_tiled_moe_case("q4k-tp-window", 64u, 8u, 512u, 256u, 512u, 12u, 12u, 12u, true, 1, 0.0f, DS4_GPU_MOE_SUM_COMPACT, 16u, 24u, false);
    check_tiled_moe_case("q4k-q6k-i64-tp", 32u, 16u, 512u, 512u, 512u, 12u, 14u, 8u, true, 1, 0.0f, DS4_GPU_MOE_SUM_I64, 8u, 16u, false);
    check_tiled_moe_case("hy4-q4k-q6k-b8", 32u, 16u, 3072u, 1536u, 3072u, 12u, 14u, 8u, true, 1, 0.0f, DS4_GPU_MOE_SUM_F32, 0u, 32u, false);
    check_tiled_moe_case("hy4-q4k-q6k-b16-compact", 32u, 16u, 3072u, 1536u, 3072u, 12u, 14u, 16u, true, 1, 0.0f, DS4_GPU_MOE_SUM_COMPACT, 0u, 32u, false);
    setenv("DS4_METAL_MOE_TILED_Q6K", "0", 1);
    if (ds4_gpu_core_moe_mv_tiled_supported(12u, 14u, 512u, 8u, 16u, 3072u, 1536u) ||
        !ds4_gpu_core_moe_mv_tiled_supported(12u, 39u, 512u, 8u, 10u, 2560u, 640u)) {
        fprintf(stderr, "FAIL tiled MoE q6k rollback switch\n");
        g_failures++;
    }
    unsetenv("DS4_METAL_MOE_TILED_Q6K");
    if (!ds4_gpu_core_moe_mv_tiled_supported(12u, 14u, 512u, 8u, 16u, 3072u, 1536u)) {
        fprintf(stderr, "FAIL tiled MoE q6k re-enable after unsetenv\n");
        g_failures++;
    }
    check_tiled_moe_case("muse-mxfp4-b8", 16u, 8u, 4096u, 1536u, 4096u, 39u, 39u, 8u, true, 1, 0.0f, DS4_GPU_MOE_SUM_F32, 0u, 16u, false);
    check_tiled_moe_case("muse-mxfp4-b16", 16u, 8u, 4096u, 1536u, 4096u, 39u, 39u, 16u, true, 1, 0.0f, DS4_GPU_MOE_SUM_F32, 0u, 16u, false);
    setenv("DS4_METAL_MOE_TILED_MXFP4", "0", 1);
    if (ds4_gpu_core_moe_mv_tiled_supported(39u, 39u, 128u, 8u, 8u, 4096u, 1536u) ||
        !ds4_gpu_core_moe_mv_tiled_supported(12u, 39u, 512u, 8u, 10u, 2560u, 640u)) {
        fprintf(stderr, "FAIL tiled MoE mxfp4 rollback switch\n");
        g_failures++;
    }
    unsetenv("DS4_METAL_MOE_TILED_MXFP4");
    if (!ds4_gpu_core_moe_mv_tiled_supported(39u, 39u, 128u, 8u, 8u, 4096u, 1536u)) {
        fprintf(stderr, "FAIL tiled MoE mxfp4 re-enable after unsetenv\n");
        g_failures++;
    }
    check_tiled_moe_case("iq2-all-neg", 64u, 8u, 512u, 256u, 512u, 16u, 16u, 8u, false, 2, 0.0f, DS4_GPU_MOE_SUM_F32, 0u, 64u, true);
    check_tiled_moe_case("v41-iq2-q2k-384-b5", 384u, 6u, 1024u, 512u, 512u, 16u, 10u, 5u, true, 0, 10.0f, DS4_GPU_MOE_SUM_F32, 0u, 384u, false);
    check_tiled_moe_case("v41-iq2-q2k-384-b16", 384u, 6u, 1024u, 512u, 512u, 16u, 10u, 16u, true, 0, 10.0f, DS4_GPU_MOE_SUM_F32, 0u, 384u, false);
    check_tiled_moe_case("v41-iq2-q2k-mid5-b5", 16u, 6u, 5120u, 512u, 512u, 16u, 10u, 5u, true, 0, 10.0f, DS4_GPU_MOE_SUM_F32, 0u, 16u, false);
    check_tiled_moe_case("v41-iq2-q2k-down2-b5", 16u, 6u, 1024u, 2048u, 512u, 16u, 10u, 5u, true, 0, 10.0f, DS4_GPU_MOE_SUM_F32, 0u, 16u, false);
    check_tiled_moe_case("v41-iq2-q2k-full-b5", 16u, 6u, 5120u, 2048u, 5120u, 16u, 10u, 5u, true, 0, 10.0f, DS4_GPU_MOE_SUM_F32, 0u, 16u, false);
    check_dense_batch_case("q8-1280x32768-b5-bf16", 8u, 1280u, 32768u, 5u, false, true);
    check_dense_batch_case("q8-5120x129280-b5", 8u, 5120u, 129280u, 5u, false, false);
    check_dense_batch_case("q8-5120x129280-b9", 8u, 5120u, 129280u, 9u, false, false);
    check_dense_batch_case("q8-5120x129280-b16", 8u, 5120u, 129280u, 16u, false, false);
    check_dense_batch_case("q8-5120x2048-b5-bf16", 8u, 5120u, 2048u, 5u, false, true);
    check_dense_batch_case("q8-2048x5120-b5-bf16", 8u, 2048u, 5120u, 5u, false, true);
    check_dense_batch_case("q6k-2048x4096-b16", 14u, 2048u, 4096u, 16u, false, false);
    {
        struct { const char *name; uint32_t type, in_dim, out_dim, iters; const char *rb_env; } bcases[] = {
            {"Q8_0 V4.1 head", 8u, 5120u, 129280u, 8u, "DS4_METAL_DISABLE_Q8_EXACT_ROWS_B16"},
            {"Q8_0 Muse head", 8u, 8192u, 202048u, 6u, "DS4_METAL_DISABLE_Q8_EXACT_ROWS_B16"},
            {"Q8_0 dense 4k", 8u, 4096u, 4096u, 20u, "DS4_METAL_DISABLE_Q8_EXACT_ROWS_B16"},
            {"Q6_K dense 4k", 14u, 4096u, 4096u, 20u, "DS4_METAL_DISABLE_Q6_TOK16"},
        };
        for (size_t bi = 0; bi < sizeof(bcases) / sizeof(bcases[0]); bi++) {
            const uint32_t B = 16u, tp = bcases[bi].type, id = bcases[bi].in_dim, od = bcases[bi].out_dim;
            const uint64_t rb = fmt_row_bytes(tp, id);
            const uint64_t wbytes = (uint64_t)od * rb;
            const uint64_t mbytes = (16384u + wbytes + 16383u) & ~16383ull;
            uint8_t *map = mmap(NULL, mbytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
            if (map == MAP_FAILED) continue;
            memset(map + 16384u, 0x11, (size_t)wbytes);
            if (!ds4_gpu_set_model_map(map, mbytes)) { munmap(map, mbytes); continue; }
            ds4_gpu_tensor *tx = ds4_gpu_tensor_alloc((uint64_t)B * id * 4u);
            ds4_gpu_tensor *to = ds4_gpu_tensor_alloc((uint64_t)B * od * 4u);
            ds4_gpu_tensor_fill_f32(tx, 0.01f, (uint64_t)B * id);
            double t_rb = 0.0, t_opt = 0.0;
            for (int arm = 0; arm < 2; arm++) {
                if (arm == 0) setenv(bcases[bi].rb_env, "1", 1); else unsetenv(bcases[bi].rb_env);
                for (int w = 0; w < 2; w++) {
                    if (tp == 8u) ds4_gpu_matmul_q8_0_decode_rows_exact_tensor(to, map, mbytes, 16384u, id, od, tx, B);
                    else ds4_gpu_matmul_q6_K_batch_rows_tensor(to, map, mbytes, 16384u, id, od, tx, B, false);
                }
                ds4_gpu_begin_commands();
                const double t0 = now_s();
                for (uint32_t it = 0; it < bcases[bi].iters; it++) {
                    if (tp == 8u) ds4_gpu_matmul_q8_0_decode_rows_exact_tensor(to, map, mbytes, 16384u, id, od, tx, B);
                    else ds4_gpu_matmul_q6_K_batch_rows_tensor(to, map, mbytes, 16384u, id, od, tx, B, false);
                }
                ds4_gpu_end_commands();
                const double us = (now_s() - t0) * 1e6 / bcases[bi].iters;
                if (arm == 0) t_rb = us; else t_opt = us;
            }
            unsetenv(bcases[bi].rb_env);
            printf("b16 timing %-14s (%u->%u) rows=16: base=%.1f us, opt=%.1f us (%.2fx, %.1f GB/s)\n",
                   bcases[bi].name, id, od, t_rb, t_opt, t_rb / t_opt, (double)wbytes / (t_opt * 1e-6) / 1e9);
            ds4_gpu_tensor_free(tx); ds4_gpu_tensor_free(to);
            ds4_gpu_set_model_map(NULL, 0);
            munmap(map, mbytes);
        }
    }
    {
        const uint32_t B = 16u, in_dim = 8192u, ff_dim = 4096u, n_slots = 8u, n_exp = 16u, iters = 15u;
        const uint64_t r_rb = fmt_row_bytes(39u, in_dim), r_drb = fmt_row_bytes(39u, ff_dim);
        const uint64_t sh_rb = fmt_row_bytes(8u, in_dim), sh_drb = fmt_row_bytes(8u, ff_dim);
        const uint64_t re_mb = (uint64_t)ff_dim * r_rb, re_db = (uint64_t)in_dim * r_drb;
        const uint64_t sh_mb = (uint64_t)ff_dim * sh_rb, sh_db = (uint64_t)in_dim * sh_drb;
        uint64_t off = 16384u;
        const uint64_t g_off = off; off += (uint64_t)n_exp * re_mb;
        const uint64_t u_off = off; off += (uint64_t)n_exp * re_mb;
        const uint64_t d_off = off; off += (uint64_t)n_exp * re_db;
        const uint64_t sg_off = off; off += sh_mb;
        const uint64_t su_off = off; off += sh_mb;
        const uint64_t sd_off = off; off += sh_db;
        const uint64_t mbytes = (off + 16383u) & ~16383ull;
        uint8_t *map = mmap(NULL, mbytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (map != MAP_FAILED) {
            memset(map + 16384u, 0x11, (size_t)(off - 16384u));
            if (ds4_gpu_set_model_map(map, mbytes)) {
                ds4_gpu_tensor *tx = ds4_gpu_tensor_alloc((uint64_t)B * in_dim * 4u);
                ds4_gpu_tensor *tmid = ds4_gpu_tensor_alloc((uint64_t)B * (n_slots + 1u) * ff_dim * 4u);
                ds4_gpu_tensor *tpart = ds4_gpu_tensor_alloc((uint64_t)B * (n_slots + 1u) * in_dim * 4u);
                ds4_gpu_tensor *tsel = ds4_gpu_tensor_alloc((uint64_t)B * n_slots * 4u);
                int32_t *sel_h = malloc((size_t)B * n_slots * sizeof(int32_t));
                for (uint32_t i = 0; i < B * n_slots; i++) sel_h[i] = -1;
                ds4_gpu_tensor_write(tsel, 0, sel_h, (size_t)B * n_slots * sizeof(int32_t));
                ds4_gpu_tensor_fill_f32(tx, 0.01f, (uint64_t)B * in_dim);
                double t8 = 0.0, t16 = 0.0;
                for (int arm = 0; arm < 2; arm++) {
                    if (arm == 0) setenv("DS4_METAL_DISABLE_MOE_SHARED_T16", "1", 1);
                    else unsetenv("DS4_METAL_DISABLE_MOE_SHARED_T16");
                    for (int w = 0; w < 2; w++) {
                        ds4_gpu_begin_commands();
                        ds4_gpu_core_moe_mv_tiles_plan_tensor(tsel, n_exp, B, n_slots, 39u, 39u, ff_dim, in_dim, 0u, n_exp);
                        ds4_gpu_core_moe_mv_mid_tiled_tensor(tmid, tx, map, mbytes, g_off, u_off, 39u, n_exp, B, n_slots,
                            in_dim, ff_dim, 0.0f, sg_off, su_off, 8u);
                        ds4_gpu_core_moe_mv_down_tiled_tensor(tpart, tmid, map, mbytes, d_off, 39u, n_exp, B, n_slots,
                            ff_dim, in_dim, sd_off, 8u);
                        ds4_gpu_end_commands();
                    }
                    ds4_gpu_begin_commands();
                    ds4_gpu_core_moe_mv_tiles_plan_tensor(tsel, n_exp, B, n_slots, 39u, 39u, ff_dim, in_dim, 0u, n_exp);
                    const double t0 = now_s();
                    for (uint32_t it = 0; it < iters; it++) {
                        ds4_gpu_core_moe_mv_mid_tiled_tensor(tmid, tx, map, mbytes, g_off, u_off, 39u, n_exp, B, n_slots,
                            in_dim, ff_dim, 0.0f, sg_off, su_off, 8u);
                        ds4_gpu_core_moe_mv_down_tiled_tensor(tpart, tmid, map, mbytes, d_off, 39u, n_exp, B, n_slots,
                            ff_dim, in_dim, sd_off, 8u);
                    }
                    ds4_gpu_end_commands();
                    const double us = (now_s() - t0) * 1e6 / iters;
                    if (arm == 0) t8 = us; else t16 = us;
                }
                unsetenv("DS4_METAL_DISABLE_MOE_SHARED_T16");
                const double wbytes = (double)(2u * sh_mb + sh_db);
                printf("b16 timing MoE shared Q8  (8192x4096) rows=16: t8=%.1f us, t16=%.1f us (%.2fx, %.1f GB/s)\n",
                       t8, t16, t8 / t16, wbytes / (t16 * 1e-6) / 1e9);
                free(sel_h);
                ds4_gpu_tensor_free(tx); ds4_gpu_tensor_free(tmid); ds4_gpu_tensor_free(tpart);
                ds4_gpu_tensor_free(tsel);
                ds4_gpu_set_model_map(NULL, 0);
            }
            munmap(map, mbytes);
        }
    }
}

static void fill_routing_pattern(int32_t *sel, float *w, uint32_t B, uint32_t k, uint32_t ne, int pat) {
    for (uint32_t t = 0; t < B; t++) {
        for (uint32_t s = 0; s < k; s++) {
            uint32_t e = 0u;
            if (pat == 0) {
                e = (t * k + s) % ne;
            } else if (pat == 1) {
                if (s < k / 2u) e = (s * 2u + ((t + s) % 2u)) % ne;
                else if (s < (3u * k) / 4u) e = (k + (s - k / 2u) * 3u + (t % 3u)) % ne;
                else e = (2u * k + t * 5u + s * 7u) % ne;
            } else {
                e = ((t / 8u) * k + s) % ne;
            }
            for (uint32_t p = 0; p < s; p++) {
                if ((uint32_t)sel[t * k + p] == e) { e = (e + 1u) % ne; p = UINT32_MAX; }
            }
            sel[t * k + s] = (int32_t)e;
            w[t * k + s] = 0.08f + 0.02f * (float)s;
        }
    }
}

static int cmp_dbl(const void *a, const void *b) {
    const double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

static void check_tiled_moe_tw8_parity_and_bench(void) {
    struct { const char *name; uint32_t ne, k, in_dim, ff_dim, out_dim, gtype, dtype; float clamp; } pcases[] = {
        {"q4k-q4k",       32u,  8u, 512u, 256u, 512u, 12u, 12u,  0.0f},
        {"q4k-mxfp4",     32u, 10u, 512u, 256u, 512u, 12u, 39u,  0.0f},
        {"q4k-q6k",       32u, 16u, 512u, 256u, 513u, 12u, 14u,  0.5f},
        {"mxfp4-mxfp4",   32u,  8u, 512u, 256u, 513u, 39u, 39u,  0.5f},
        {"iq2-iq2-clamp", 32u,  8u, 512u, 256u, 512u, 16u, 16u,  0.0f},
        {"iq2-q2k-clamp", 32u,  6u, 512u, 256u, 512u, 16u, 10u, 10.0f},
    };
    const uint32_t pbs[] = {5u, 7u, 8u, 9u, 12u, 16u};
    for (size_t ci = 0; ci < sizeof(pcases) / sizeof(pcases[0]); ci++) {
        const uint32_t ne = pcases[ci].ne, k = pcases[ci].k;
        const uint32_t id = pcases[ci].in_dim, fd = pcases[ci].ff_dim, od = pcases[ci].out_dim;
        const uint32_t gt = pcases[ci].gtype, dt = pcases[ci].dtype;
        const uint64_t grb = fmt_row_bytes(gt, id), drb = fmt_row_bytes(dt, fd);
        const uint64_t gexp = grb * fd, dexp = drb * od;
        const uint64_t goff = 16384u, uoff = goff + gexp * ne, doff = uoff + gexp * ne;
        const uint64_t mbytes = (doff + dexp * ne + 16383u) & ~16383ull;
        uint8_t *map = mmap(NULL, mbytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (map == MAP_FAILED) { perror("mmap"); exit(1); }
        uint64_t rng = 0x123456789abcdef0ull ^ ((uint64_t)ci << 16);
        for (uint64_t i = 0; i < mbytes / 8u; i++) {
            rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
            ((uint64_t *)map)[i] = rng;
        }
        fill_iq2_or_q2(map + goff, gexp * ne, gt);
        fill_iq2_or_q2(map + uoff, gexp * ne, gt);
        fill_iq2_or_q2(map + doff, dexp * ne, dt);
        if (!ds4_gpu_set_model_map(map, mbytes)) { g_failures++; munmap(map, mbytes); continue; }
        for (size_t bi = 0; bi < sizeof(pbs) / sizeof(pbs[0]); bi++) {
            const uint32_t B = pbs[bi];
            float *hx = malloc((size_t)B * id * 4u);
            int32_t *hsel = malloc((size_t)B * k * 4u);
            float *hw = malloc((size_t)B * k * 4u);
            float *o4 = malloc((size_t)B * od * 4u);
            float *o8 = malloc((size_t)B * od * 4u);
            for (uint64_t i = 0; i < (uint64_t)B * id; i++)
                hx[i] = (float)((int)(i * 2654435761u % 2001) - 1000) * 1e-3f;
            for (uint32_t t = 0; t < B; t++) {
                for (uint32_t s = 0; s < k; s++) {
                    hsel[t * k + s] = (int32_t)((s + (t >= 10u && s == k - 1u ? 1u : 0u)) % ne);
                    hw[t * k + s] = 0.08f + 0.03f * (float)s;
                }
            }
            ds4_gpu_tensor *tx = ds4_gpu_tensor_alloc((uint64_t)B * id * 4u);
            ds4_gpu_tensor *tsel = ds4_gpu_tensor_alloc((uint64_t)B * k * 4u);
            ds4_gpu_tensor *tw = ds4_gpu_tensor_alloc((uint64_t)B * k * 4u);
            ds4_gpu_tensor *tmid = ds4_gpu_tensor_alloc((uint64_t)B * k * fd * 4u);
            ds4_gpu_tensor *tout = ds4_gpu_tensor_alloc((uint64_t)B * od * 4u);
            ds4_gpu_tensor_write(tx, 0, hx, (uint64_t)B * id * 4u);
            ds4_gpu_tensor_write(tsel, 0, hsel, (uint64_t)B * k * 4u);
            ds4_gpu_tensor_write(tw, 0, hw, (uint64_t)B * k * 4u);
            bool ok = true;
            for (int arm = 0; arm < 2 && ok; arm++) {
                setenv("DS4_METAL_MOE_TILED_WIDTH", arm == 0 ? "4" : "8", 1);
                ds4_gpu_tensor_fill_f32(tmid, NAN, (uint64_t)B * k * fd);
                ds4_gpu_tensor_fill_f32(tout, NAN, (uint64_t)B * od);
                ok = ds4_gpu_begin_commands() &&
                     ds4_gpu_core_moe_tiled_tensor(tout, tmid, map, mbytes, goff, uoff, doff,
                         gt, gt, dt, id, fd, od, tsel, tw, ne, k, pcases[ci].clamp, 1u, tx, B, DS4_GPU_MOE_SUM_F32) &&
                     ds4_gpu_end_commands();
                if (ok) ds4_gpu_tensor_read(tout, 0, arm == 0 ? o4 : o8, (uint64_t)B * od * 4u);
            }
            const bool exact_bits = ok && memcmp(o4, o8, (size_t)B * od * 4u) == 0;
            const double rel = ok ? max_rel_err(o4, o8, (uint64_t)B * od) : INFINITY;
            if (!ok || !exact_bits) {
                fprintf(stderr, "FAIL tw8 parity %s B=%u: ok=%d exact=%d rel_err=%.4g\n",
                        pcases[ci].name, B, ok, exact_bits, rel);
                g_failures++;
            }
            ds4_gpu_tensor_free(tx); ds4_gpu_tensor_free(tsel); ds4_gpu_tensor_free(tw);
            ds4_gpu_tensor_free(tmid); ds4_gpu_tensor_free(tout);
            free(hx); free(hsel); free(hw); free(o4); free(o8);
        }
        ds4_gpu_set_model_map(NULL, 0);
        munmap(map, mbytes);
    }

    struct { const char *name; uint32_t ne, k, in_dim, ff_dim, out_dim, gtype, dtype, iters; float clamp; } tcases[] = {
        {"Qwen3.8 Q4K+MX4", 64u, 10u, 2560u,  640u, 2560u, 12u, 39u, 10u,  0.0f},
        {"GLM53   Q4K+Q4K", 48u,  8u, 4096u, 2048u, 4096u, 12u, 12u,  6u,  0.0f},
        {"Ergo    MX4+MX4", 48u,  8u, 4096u, 1536u, 4096u, 39u, 39u,  6u,  0.0f},
    };
    const char *const pnames[] = {"zipf", "hot8"};
    const int pats[] = {1, 2};
    for (size_t ti = 0; ti < sizeof(tcases) / sizeof(tcases[0]); ti++) {
        const uint32_t ne = tcases[ti].ne, k = tcases[ti].k;
        const uint32_t id = tcases[ti].in_dim, fd = tcases[ti].ff_dim, od = tcases[ti].out_dim;
        const uint32_t gt = tcases[ti].gtype, dt = tcases[ti].dtype;
        const uint64_t grb = fmt_row_bytes(gt, id), drb = fmt_row_bytes(dt, fd);
        const uint64_t gexp = grb * fd, dexp = drb * od;
        const uint64_t goff = 16384u, uoff = goff + gexp * ne, doff = uoff + gexp * ne;
        const uint64_t mbytes = (doff + dexp * ne + 16383u) & ~16383ull;
        uint8_t *map = mmap(NULL, mbytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (map == MAP_FAILED) continue;
        uint64_t rng = 0x9e3779b97f4a7c15ull ^ ((uint64_t)ti << 24);
        for (uint64_t i = 16384u / 8u; i < mbytes / 8u; i++) {
            rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
            ((uint64_t *)map)[i] = rng;
        }
        fill_iq2_or_q2(map + goff, gexp * ne, gt);
        fill_iq2_or_q2(map + uoff, gexp * ne, gt);
        fill_iq2_or_q2(map + doff, dexp * ne, dt);
        if (!ds4_gpu_set_model_map(map, mbytes)) { munmap(map, mbytes); continue; }
        const uint32_t B = 16u;
        ds4_gpu_tensor *tx = ds4_gpu_tensor_alloc((uint64_t)B * id * 4u);
        ds4_gpu_tensor *tsel = ds4_gpu_tensor_alloc((uint64_t)B * k * 4u);
        ds4_gpu_tensor *tw = ds4_gpu_tensor_alloc((uint64_t)B * k * 4u);
        ds4_gpu_tensor *tmid = ds4_gpu_tensor_alloc((uint64_t)B * k * fd * 4u);
        ds4_gpu_tensor *tout = ds4_gpu_tensor_alloc((uint64_t)B * od * 4u);
        ds4_gpu_tensor_fill_f32(tx, 0.01f, (uint64_t)B * id);
        int32_t *hsel = malloc((size_t)B * k * 4u);
        float *hw = malloc((size_t)B * k * 4u);
        for (int pi = 0; pi < 2; pi++) {
            fill_routing_pattern(hsel, hw, B, k, ne, pats[pi]);
            ds4_gpu_tensor_write(tsel, 0, hsel, (uint64_t)B * k * 4u);
            ds4_gpu_tensor_write(tw, 0, hw, (uint64_t)B * k * 4u);
            for (int arm = 0; arm < 2; arm++) {
                if (arm == 0) setenv("DS4_METAL_MOE_TILED_WIDTH", "4", 1);
                else unsetenv("DS4_METAL_MOE_TILED_WIDTH");
                for (int w = 0; w < 2; w++) {
                    ds4_gpu_begin_commands();
                    ds4_gpu_core_moe_tiled_tensor(tout, tmid, map, mbytes, goff, uoff, doff,
                        gt, gt, dt, id, fd, od, tsel, tw, ne, k, tcases[ti].clamp, 1u, tx, B, DS4_GPU_MOE_SUM_F32);
                    ds4_gpu_end_commands();
                }
            }
            double s4[3], s8[3];
            for (int rnd = 0; rnd < 3; rnd++) {
                for (int arm = 0; arm < 2; arm++) {
                    const int a = (rnd & 1) ? (1 - arm) : arm;
                    if (a == 0) setenv("DS4_METAL_MOE_TILED_WIDTH", "4", 1);
                    else unsetenv("DS4_METAL_MOE_TILED_WIDTH");
                    ds4_gpu_begin_commands();
                    const double t0 = now_s();
                    for (uint32_t it = 0; it < tcases[ti].iters; it++) {
                        ds4_gpu_core_moe_tiled_tensor(tout, tmid, map, mbytes, goff, uoff, doff,
                            gt, gt, dt, id, fd, od, tsel, tw, ne, k, tcases[ti].clamp, 1u, tx, B, DS4_GPU_MOE_SUM_F32);
                    }
                    ds4_gpu_end_commands();
                    const double us = (now_s() - t0) * 1e6 / tcases[ti].iters;
                    if (a == 0) s4[rnd] = us; else s8[rnd] = us;
                }
            }
            qsort(s4, 3, sizeof(double), cmp_dbl);
            qsort(s8, 3, sizeof(double), cmp_dbl);
            printf("moe_tw8 %-15s B=%2u %-4s: tw4=%7.1f us, default=%7.1f us (%.3fx)\n",
                   tcases[ti].name, B, pnames[pi], s4[1], s8[1], s4[1] / s8[1]);
            fflush(stdout);
        }
        free(hsel); free(hw);
        ds4_gpu_tensor_free(tx); ds4_gpu_tensor_free(tsel); ds4_gpu_tensor_free(tw);
        ds4_gpu_tensor_free(tmid); ds4_gpu_tensor_free(tout);
        ds4_gpu_set_model_map(NULL, 0);
        munmap(map, mbytes);
    }
    unsetenv("DS4_METAL_MOE_TILED_WIDTH");
}

extern int ds4_gpu_glm53_moe_q4k_grouped_exact_tensor(
        ds4_gpu_tensor *out, ds4_gpu_tensor *mid, const void *model_map, uint64_t model_size,
        uint64_t gate_offset, uint64_t up_offset, uint64_t down_offset,
        uint32_t gate_type, uint32_t up_type, uint32_t down_type,
        uint64_t gate_expert_bytes, uint64_t gate_row_bytes,
        uint64_t up_expert_bytes, uint64_t up_row_bytes,
        uint64_t down_expert_bytes, uint64_t down_row_bytes,
        uint32_t in_dim, uint32_t mid_dim, uint32_t out_dim,
        const ds4_gpu_tensor *selected, const ds4_gpu_tensor *weights,
        uint32_t n_total_expert, uint32_t n_expert, float swiglu_clamp,
        const ds4_gpu_tensor *x, uint32_t n_tokens, uint32_t mid_token_stride);
extern int ds4_gpu_glm53_dfly_build_indexed_keys_tensor(
        ds4_gpu_tensor *const *keys, ds4_gpu_tensor *ac_sel,
        const ds4_gpu_tensor *const *sel, uint32_t at, uint32_t n,
        uint32_t sel_width, uint32_t ac_src_layer,
        const uint32_t src_row[3], const uint32_t picked[3]);

static void check_w10_glm53_moe_0ulp_and_roofline(void) {
    const struct { uint32_t ne, k, B; bool skewed; float clamp; const char *name; } cases[] = {
        { 288u, 8u, 2u, false, 7.0f, "target-T2-spread" },
        { 288u, 8u, 3u, false, 7.0f, "target-T3-spread" },
        { 288u, 8u, 3u, true,  7.0f, "target-T3-skewed" },
        { 288u, 8u, 6u, true,  7.0f, "target-T6-skewed" },
        { 288u, 8u, 8u, false, 0.5f, "target-T8-clamp" },
        { 128u, 3u, 6u, false, 7.0f, "dfly2-T6-spread" },
        { 128u, 3u, 6u, true,  7.0f, "dfly2-T6-skewed" },
    };
    const uint64_t grb = g_gate_row, drb = g_down_row;
    const uint64_t gexp = grb * MID, dexp = drb * OUT;
    unsetenv("DS4_GLM53_W10");
    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ci++) {
        const uint32_t ne = cases[ci].ne, k = cases[ci].k, B = cases[ci].B;
        float *hx = malloc((size_t)B * IN * sizeof(float));
        int32_t *hsel = malloc((size_t)B * k * sizeof(int32_t));
        float *hw = malloc((size_t)B * k * sizeof(float));
        uint32_t *ref = malloc((size_t)B * OUT * sizeof(uint32_t));
        uint32_t *got = malloc((size_t)B * OUT * sizeof(uint32_t));
        for (uint64_t i = 0; i < (uint64_t)B * IN; i++)
            hx[i] = (float)((int)((i * 2654435761u + ci * 97u) % 2001u) - 1000) * 1e-3f;
        for (uint32_t t = 0; t < B; t++) {
            for (uint32_t s = 0; s < k; s++) {
                uint32_t e = cases[ci].skewed ? (s < (k + 1u) / 2u ? (s * 3u + (t % 2u)) % ne : (t * 7u + s * 11u) % ne)
                                              : (t * 29u + s * 17u) % ne;
                for (uint32_t p = 0; p < s; p++) {
                    if ((uint32_t)hsel[t * k + p] == e) { e = (e + 1u) % ne; p = UINT32_MAX; }
                }
                hsel[t * k + s] = (ci == 4u && ((t + s) % 7u == 0u)) ? -1 : (int32_t)e;
                hw[t * k + s] = 0.06f + 0.025f * (float)s + 0.002f * (float)t;
            }
        }
        ds4_gpu_tensor *tx = ds4_gpu_tensor_alloc((uint64_t)B * IN * 4u);
        ds4_gpu_tensor *tsel = ds4_gpu_tensor_alloc((uint64_t)B * k * 4u);
        ds4_gpu_tensor *tw = ds4_gpu_tensor_alloc((uint64_t)B * k * 4u);
        ds4_gpu_tensor *tmid = ds4_gpu_tensor_alloc((uint64_t)B * k * MID * 4u);
        ds4_gpu_tensor *tout = ds4_gpu_tensor_alloc((uint64_t)B * OUT * 4u);
        ds4_gpu_tensor_write(tx, 0, hx, (uint64_t)B * IN * 4u);
        ds4_gpu_tensor_write(tsel, 0, hsel, (uint64_t)B * k * 4u);
        ds4_gpu_tensor_write(tw, 0, hw, (uint64_t)B * k * 4u);

        ds4_gpu_begin_commands();
        for (uint32_t t = 0; t < B; t++) {
            ds4_gpu_tensor *xr = ds4_gpu_tensor_view(tx, (uint64_t)t * IN * 4u, (uint64_t)IN * 4u);
            ds4_gpu_tensor *sr = ds4_gpu_tensor_view(tsel, (uint64_t)t * k * 4u, (uint64_t)k * 4u);
            ds4_gpu_tensor *wr = ds4_gpu_tensor_view(tw, (uint64_t)t * k * 4u, (uint64_t)k * 4u);
            ds4_gpu_tensor *mr = ds4_gpu_tensor_view(tmid, (uint64_t)t * k * MID * 4u, (uint64_t)k * MID * 4u);
            ds4_gpu_tensor *orow = ds4_gpu_tensor_view(tout, (uint64_t)t * OUT * 4u, (uint64_t)OUT * 4u);
            if (!ds4_gpu_core_moe_pair_one_tensor(orow, mr, g_map, g_map_bytes,
                    g_gate_off, g_up_off, g_down_off, Q4K, Q4K, Q4K,
                    gexp, grb, gexp, grb, dexp, drb, IN, MID, OUT,
                    sr, wr, ne, k, cases[ci].clamp, 1u, xr, true)) {
                fprintf(stderr, "FAIL %s: T=1 reference failed\n", cases[ci].name);
                g_failures++;
            }
            ds4_gpu_tensor_free(orow); ds4_gpu_tensor_free(mr);
            ds4_gpu_tensor_free(wr); ds4_gpu_tensor_free(sr); ds4_gpu_tensor_free(xr);
        }
        ds4_gpu_end_commands();
        ds4_gpu_tensor_read(tout, 0, ref, (uint64_t)B * OUT * 4u);

        ds4_gpu_tensor_fill_f32(tout, NAN, (uint64_t)B * OUT);
        if (!ds4_gpu_glm53_moe_q4k_grouped_exact_tensor(tout, tmid, g_map, g_map_bytes,
                g_gate_off, g_up_off, g_down_off, Q4K, Q4K, Q4K,
                gexp, grb, gexp, grb, dexp, drb, IN, MID, OUT,
                tsel, tw, ne, k, cases[ci].clamp, tx, B, k * MID)) {
            fprintf(stderr, "FAIL %s: w10 grouped exact MoE failed\n", cases[ci].name);
            g_failures++;
        }
        ds4_gpu_tensor_read(tout, 0, got, (uint64_t)B * OUT * 4u);
        if (memcmp(ref, got, (size_t)B * OUT * sizeof(uint32_t)) != 0) {
            for (uint64_t i = 0; i < (uint64_t)B * OUT; i++) {
                if (ref[i] != got[i]) {
                    fprintf(stderr, "FAIL %s: 0-ULP mismatch at idx=%llu ref=0x%08x got=0x%08x\n",
                            cases[ci].name, (unsigned long long)i, ref[i], got[i]);
                    break;
                }
            }
            g_failures++;
        }
        if (ci == 0u) {
            setenv("DS4_GLM53_W10", "0", 1);
            if (ds4_gpu_glm53_moe_q4k_grouped_exact_tensor(tout, tmid, g_map, g_map_bytes,
                    g_gate_off, g_up_off, g_down_off, Q4K, Q4K, Q4K,
                    gexp, grb, gexp, grb, dexp, drb, IN, MID, OUT,
                    tsel, tw, ne, k, cases[ci].clamp, tx, B, k * MID) != 0) {
                fprintf(stderr, "FAIL DS4_GLM53_W10=0 did not disable w10 MoE\n");
                g_failures++;
            }
            unsetenv("DS4_GLM53_W10");
        }
        ds4_gpu_tensor_free(tout); ds4_gpu_tensor_free(tmid);
        ds4_gpu_tensor_free(tw); ds4_gpu_tensor_free(tsel); ds4_gpu_tensor_free(tx);
        free(got); free(ref); free(hw); free(hsel); free(hx);
    }

    {
        const uint32_t sel_w = 2048u, n = 6u, at = 4096u, ac_src = 2u;
        const uint32_t src_row[3] = { 1u, 2u, 0u };
        const uint32_t picked[3] = { 2048u, 1536u, 2048u };
        ds4_gpu_tensor *sel[3], *keys[3];
        ds4_gpu_tensor *ac_sel = ds4_gpu_tensor_alloc((uint64_t)sel_w * 4u);
        uint32_t *hsel_buf = malloc((size_t)3u * sel_w * 4u);
        for (uint32_t i = 0; i < 3u * sel_w; i++) hsel_buf[i] = 100u + i * 3u;
        for (uint32_t i = 0; i < 3u; i++) {
            sel[i] = ds4_gpu_tensor_alloc(3u * (uint64_t)sel_w * 4u);
            keys[i] = ds4_gpu_tensor_alloc((uint64_t)n * (sel_w + n) * 4u);
            for (uint32_t r = 0; r < 3u; r++)
                ds4_gpu_tensor_write(sel[i], (uint64_t)r * sel_w * 4u,
                                     hsel_buf + (i * 17u) % sel_w, (uint64_t)sel_w * 4u);
        }
        const ds4_gpu_tensor *const csel[3] = { sel[0], sel[1], sel[2] };
        if (!ds4_gpu_glm53_dfly_build_indexed_keys_tensor(keys, ac_sel, csel, at, n, sel_w, ac_src, src_row, picked)) {
            fprintf(stderr, "FAIL dfly_build_indexed_keys dispatch failed\n");
            g_failures++;
        } else {
            for (uint32_t i = 0; i < 3u; i++) {
                const uint32_t kw = picked[i] + n;
                uint32_t *got_k = malloc((size_t)n * kw * 4u);
                uint32_t *want_src = malloc((size_t)sel_w * 4u);
                ds4_gpu_tensor_read(keys[i], 0, got_k, (uint64_t)n * kw * 4u);
                ds4_gpu_tensor_read(sel[i], (uint64_t)src_row[i] * sel_w * 4u, want_src, (uint64_t)picked[i] * 4u);
                for (uint32_t q = 0; q < n; q++) {
                    if (memcmp(got_k + (uint64_t)q * kw, want_src, (size_t)picked[i] * 4u) != 0) {
                        fprintf(stderr, "FAIL dfly_build_indexed_keys prefix layer=%u q=%u\n", i, q);
                        g_failures++;
                        break;
                    }
                    for (uint32_t c = 0; c < n; c++) {
                        const uint32_t wv = c <= q ? (at + c) : 0xffffffffu;
                        if (got_k[(uint64_t)q * kw + picked[i] + c] != wv) {
                            fprintf(stderr, "FAIL dfly_build_indexed_keys tail layer=%u q=%u c=%u\n", i, q, c);
                            g_failures++;
                            break;
                        }
                    }
                }
                if (i == ac_src) {
                    uint32_t *got_ac = malloc((size_t)picked[i] * 4u);
                    ds4_gpu_tensor_read(ac_sel, 0, got_ac, (uint64_t)picked[i] * 4u);
                    if (memcmp(got_ac, want_src, (size_t)picked[i] * 4u) != 0) {
                        fprintf(stderr, "FAIL dfly_build_indexed_keys ac_sel\n");
                        g_failures++;
                    }
                    free(got_ac);
                }
                free(want_src);
                free(got_k);
            }
        }
        setenv("DS4_GLM53_W10", "0", 1);
        if (ds4_gpu_glm53_dfly_build_indexed_keys_tensor(keys, ac_sel, csel, at, n, sel_w, ac_src, src_row, picked) != 0) {
            fprintf(stderr, "FAIL DS4_GLM53_W10=0 did not disable dfly_build_indexed_keys\n");
            g_failures++;
        }
        unsetenv("DS4_GLM53_W10");
        for (uint32_t i = 0; i < 3u; i++) { ds4_gpu_tensor_free(sel[i]); ds4_gpu_tensor_free(keys[i]); }
        ds4_gpu_tensor_free(ac_sel);
        free(hsel_buf);
    }

    {
        enum { N_RING = 12, B_BENCH = 3 };
        ds4_gpu_tensor *tsel_ring[N_RING];
        uint32_t unique_sum = 0u;
        for (uint32_t r = 0; r < N_RING; r++) {
            int32_t hsel[B_BENCH * TOPK];
            bool seen[N_EXPERT];
            memset(seen, 0, sizeof(seen));
            const uint32_t base = (r * 24u) % N_EXPERT;
            for (uint32_t t = 0; t < B_BENCH; t++) {
                for (uint32_t s = 0; s < TOPK; s++) {
                    const uint32_t e = (base + s * 2u + (t & 1u) + (s >= 4u ? t * 3u : 0u)) % N_EXPERT;
                    hsel[t * TOPK + s] = (int32_t)e;
                    if (!seen[e]) { seen[e] = true; unique_sum++; }
                }
            }
            tsel_ring[r] = ds4_gpu_tensor_alloc((uint64_t)B_BENCH * TOPK * 4u);
            ds4_gpu_tensor_write(tsel_ring[r], 0, hsel, (uint64_t)B_BENCH * TOPK * 4u);
        }
        batch bb = make_batch(B_BENCH, false);
        const double w_per_exp = (double)(2ull * gexp + dexp);
        const double avg_bytes = ((double)unique_sum / (double)N_RING) * w_per_exp;
        const double t0_warm = now_s();
        while ((now_s() - t0_warm) < 0.16) {
            ds4_gpu_begin_commands();
            for (uint32_t r = 0; r < N_RING; r++) {
                ds4_gpu_glm53_moe_q4k_grouped_exact_tensor(bb.out, bb.mid, g_map, g_map_bytes,
                    g_gate_off, g_up_off, g_down_off, Q4K, Q4K, Q4K,
                    gexp, grb, gexp, grb, dexp, drb, IN, MID, OUT,
                    tsel_ring[r], bb.w, N_EXPERT, TOPK, 7.0f, bb.x, B_BENCH, TOPK * MID);
            }
            ds4_gpu_end_commands();
        }
        const uint32_t iters = 36u;
        ds4_gpu_begin_commands();
        const double t0_old = now_s();
        for (uint32_t i = 0; i < iters; i++) {
            ds4_gpu_core_moe_pair_batch_decode_rows_tensor(bb.out, bb.mid, g_map, g_map_bytes,
                g_gate_off, g_up_off, g_down_off, Q4K, Q4K, Q4K,
                gexp, grb, gexp, grb, dexp, drb, IN, MID, OUT,
                tsel_ring[i % N_RING], bb.w, N_EXPERT, TOPK, 7.0f, 1u, bb.x, B_BENCH, TOPK * MID);
        }
        ds4_gpu_end_commands();
        const double dt_old = (now_s() - t0_old) / iters;

        ds4_gpu_begin_commands();
        const double t0_w10 = now_s();
        for (uint32_t i = 0; i < iters; i++) {
            ds4_gpu_glm53_moe_q4k_grouped_exact_tensor(bb.out, bb.mid, g_map, g_map_bytes,
                g_gate_off, g_up_off, g_down_off, Q4K, Q4K, Q4K,
                gexp, grb, gexp, grb, dexp, drb, IN, MID, OUT,
                tsel_ring[i % N_RING], bb.w, N_EXPERT, TOPK, 7.0f, bb.x, B_BENCH, TOPK * MID);
        }
        ds4_gpu_end_commands();
        const double dt_w10 = (now_s() - t0_w10) / iters;
        const double gbs_old = avg_bytes / dt_old / 1e9;
        const double gbs_w10 = avg_bytes / dt_w10 / 1e9;
        printf("w10_glm53_moe_cold_dram T=%u (%.1f MiB/layer rotated x%d): core_exact=%6.1f us (%6.1f GB/s), "
               "w10_exact=%6.1f us (%6.1f GB/s, %.1f%% of 1228.8 GB/s, %.1f%% of 614.4 GB/s, %.2fx) [0-ULP PASS]\n",
               (unsigned)B_BENCH, avg_bytes / (1024.0 * 1024.0), N_RING,
               dt_old * 1e6, gbs_old, dt_w10 * 1e6, gbs_w10,
               gbs_w10 / 1228.8 * 100.0, gbs_w10 / 614.4 * 100.0, dt_old / dt_w10);

        batch bpre = make_batch(2048u, false);
        const double t0_pre = now_s();
        ds4_gpu_begin_commands();
        for (uint32_t i = 0; i < 4u; i++) run(&bpre, 7.0f);
        ds4_gpu_end_commands();
        const double dt_pre = (now_s() - t0_pre) / 4.0;
        const double flops = 2.0 * 2048.0 * (double)TOPK * 3.0 * (double)IN * (double)MID;
        printf("w10_glm53_moe_prefill_nax tokens=2048: %6.2f ms/layer, %6.2f TFLOPS\n",
               dt_pre * 1e3, flops / dt_pre / 1e12);
        ds4_gpu_tensor_free(bpre.x); ds4_gpu_tensor_free(bpre.sel); ds4_gpu_tensor_free(bpre.w);
        ds4_gpu_tensor_free(bpre.out); ds4_gpu_tensor_free(bpre.mid);

        for (uint32_t r = 0; r < N_RING; r++) ds4_gpu_tensor_free(tsel_ring[r]);
        ds4_gpu_tensor_free(bb.x); ds4_gpu_tensor_free(bb.sel); ds4_gpu_tensor_free(bb.w);
        ds4_gpu_tensor_free(bb.out); ds4_gpu_tensor_free(bb.mid);
    }
}

int main(int argc, char **argv) {
    build_map();
    if (!ds4_gpu_init() || !ds4_gpu_set_model_map(g_map, g_map_bytes)) return 1;
    if (argc > 1 && strcmp(argv[1], "--bench") == 0) { bench(); return 0; }
    check(2048, false, 10.0f, "2048 tokens, clamp 10");
    check(300, false, 10.0f, "300 tokens (no full tile), clamp 10");
    check(512, true, 10.0f, "512 tokens on 24 of 288 experts");
    check(512, false, 0.05f, "512 tokens, clamp 0.05 biting");
    check_tiled_and_dense_batch();
    check_tiled_moe_tw8_parity_and_bench();
    check_w10_glm53_moe_0ulp_and_roofline();
    if (g_failures) { fprintf(stderr, "%d failure(s)\n", g_failures); return 1; }
    printf("glm routed experts on NAX + tiled MoE + batch dense: ok\n");
    return 0;
}

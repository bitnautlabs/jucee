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
    const bool pair_ref = gtype == 12u && dtype == 12u && (fmt != DS4_GPU_MOE_SUM_F32 || clamp > 0.0f);
    if (pair_ref) {
        ok_ref = ds4_gpu_core_moe_pair_batch_tensor(tout, tmid, map, mbytes, goff, uoff, doff,
            gtype, gtype, dtype, gexp, grb, gexp, grb, dexp, drb, in_dim, ff_dim, out_dim,
            tsel_m, tw, ne, k, clamp, 1u, tx, B, k * ff_dim, true, fmt) != 0;
        if (ok_ref && fmt == DS4_GPU_MOE_SUM_COMPACT)
            ok_ref = ds4_gpu_core_moe_exact_to_f32_compact_tensor(tf32, tout, B, out_dim) != 0;
        else if (ok_ref && fmt == DS4_GPU_MOE_SUM_I64)
            ok_ref = ds4_gpu_core_moe_exact_to_f32_tensor(tf32, tout, B * out_dim) != 0;
        if (ok_ref) ds4_gpu_tensor_read(fmt == DS4_GPU_MOE_SUM_F32 ? tout : tf32, 0, ref, (uint64_t)B * out_dim * 4u);
    } else if (gtype == 16u && dtype == 10u && clamp > 0.0f) {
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
    const double tol = pair_ref ? 1e-5 : 0.0;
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

static void check_tiled_and_dense_batch(void) {
    const uint32_t bs[] = {2, 4, 5, 7, 8, 9, 12, 13, 16};
    for (int i = 0; i < 9; i++) {
        const uint32_t B = bs[i];
        check_tiled_moe_case("q4k-f32-unif", 64u, 8u, 512u, 256u, 512u, 12u, 12u, B, false, 0, 0.0f, DS4_GPU_MOE_SUM_F32, 0u, 64u, false);
        check_tiled_moe_case("q4k-f32-skew-neg-clamp", 64u, 8u, 512u, 256u, 512u, 12u, 12u, B, true, 1, 0.5f, DS4_GPU_MOE_SUM_F32, 0u, 64u, false);
        check_tiled_moe_case("q4k-compact-skew", 64u, 16u, 512u, 256u, 512u, 12u, 12u, B, true, 1, 0.5f, DS4_GPU_MOE_SUM_COMPACT, 0u, 64u, false);
        check_tiled_moe_case("q4k-i64-unif", 64u, 8u, 512u, 256u, 512u, 12u, 12u, B, false, 0, 0.0f, DS4_GPU_MOE_SUM_I64, 0u, 64u, false);
        check_tiled_moe_case("q4k-mxfp4-skew", 64u, 10u, 512u, 256u, 512u, 12u, 39u, B, true, 1, 0.0f, DS4_GPU_MOE_SUM_F32, 0u, 64u, false);
        check_tiled_moe_case("iq2-q2k-skew", 64u, 6u, 512u, 288u, 512u, 16u, 10u, B, true, 1, 0.0f, DS4_GPU_MOE_SUM_F32, 0u, 64u, false);
        check_tiled_moe_case("iq2-iq2-skew", 64u, 8u, 512u, 256u, 512u, 16u, 16u, B, true, 1, 0.0f, DS4_GPU_MOE_SUM_F32, 0u, 64u, true);
        check_dense_batch_case("q8-4096x4096", 8u, 4096u, 4096u, B, false, false);
        check_dense_batch_case("q8-2560x6144", 8u, 2560u, 6144u, B, false, B >= 9u);
        check_dense_batch_case("q6k-1024x1024", 14u, 1024u, 1024u, B, B == 8u || B == 13u, false);
    }
    check_tiled_moe_case("q4k-tp-window", 64u, 8u, 512u, 256u, 512u, 12u, 12u, 12u, true, 1, 0.0f, DS4_GPU_MOE_SUM_COMPACT, 16u, 24u, false);
    check_tiled_moe_case("iq2-all-neg", 64u, 8u, 512u, 256u, 512u, 16u, 16u, 8u, false, 2, 0.0f, DS4_GPU_MOE_SUM_F32, 0u, 64u, true);
    check_tiled_moe_case("v41-iq2-q2k-384-b5", 384u, 6u, 1024u, 512u, 512u, 16u, 10u, 5u, true, 0, 10.0f, DS4_GPU_MOE_SUM_F32, 0u, 384u, false);
    check_tiled_moe_case("v41-iq2-q2k-384-b16", 384u, 6u, 1024u, 512u, 512u, 16u, 10u, 16u, true, 0, 10.0f, DS4_GPU_MOE_SUM_F32, 0u, 384u, false);
    check_tiled_moe_case("v41-iq2-q2k-mid5-b5", 16u, 6u, 5120u, 512u, 512u, 16u, 10u, 5u, true, 0, 10.0f, DS4_GPU_MOE_SUM_F32, 0u, 16u, false);
    check_tiled_moe_case("v41-iq2-q2k-down2-b5", 16u, 6u, 1024u, 2048u, 512u, 16u, 10u, 5u, true, 0, 10.0f, DS4_GPU_MOE_SUM_F32, 0u, 16u, false);
    check_tiled_moe_case("v41-iq2-q2k-full-b5", 16u, 6u, 5120u, 2048u, 5120u, 16u, 10u, 5u, true, 0, 10.0f, DS4_GPU_MOE_SUM_F32, 0u, 16u, false);
    check_dense_batch_case("q8-1280x32768-b5-bf16", 8u, 1280u, 32768u, 5u, false, true);
    check_dense_batch_case("q8-5120x129280-b5", 8u, 5120u, 129280u, 5u, false, false);
    check_dense_batch_case("q8-5120x2048-b5-bf16", 8u, 5120u, 2048u, 5u, false, true);
    check_dense_batch_case("q8-2048x5120-b5-bf16", 8u, 2048u, 5120u, 5u, false, true);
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
    if (g_failures) { fprintf(stderr, "%d failure(s)\n", g_failures); return 1; }
    printf("glm routed experts on NAX + tiled MoE + batch dense: ok\n");
    return 0;
}

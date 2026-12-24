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
#include "ds4_gpu_tp.h"
#include "core/ds4_core_moe_exact.h"

bool ds4_log_is_tty(FILE *fp) {
    (void)fp;
    return false;
}

static uint32_t g_rng = 0x9e3779b9u;

static uint32_t urand(void) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    return g_rng;
}

static void require(int ok, const char *what) {
    if (!ok) {
        fprintf(stderr, "test_core_moe_lists: %s failed\n", what);
        exit(1);
    }
}

#define POISON ((int32_t)0x7eadbeef)

static void make_selection(int32_t *sel, uint32_t T, uint32_t S, uint32_t E, bool hot, bool owned) {
    for (uint32_t t = 0; t < T; t++) {
        for (uint32_t s = 0; s < S; s++) {
            int32_t e;
            bool again;
            do {
                e = hot && s == 0 && urand() % 8u ? 3 : (int32_t)(urand() % E);
                again = false;
                for (uint32_t k = 0; k < s; k++) again = again || sel[t * S + k] == e;
            } while (again && S <= E);
            if (owned && urand() % 3u == 0) e = -1;
            else if (owned && urand() % 50u == 0) e = (int32_t)(E + urand() % 7u);
            sel[t * S + s] = e;
        }
    }
}

static int check_call(ds4_gpu_tensor *gsel, ds4_gpu_tensor *glists, ds4_gpu_tensor *gcounts, const int32_t *sel,
                      uint32_t T, uint32_t S, uint32_t E, uint32_t cap, int32_t *lists, int32_t *counts,
                      const char *what) {
    require(ds4_gpu_tensor_write(gsel, 0, sel, (uint64_t)T * S * sizeof(int32_t)), "selection upload");
    for (uint64_t i = 0; i < (uint64_t)E * cap; i++) lists[i] = POISON;
    require(ds4_gpu_tensor_write(glists, 0, lists, (uint64_t)E * cap * sizeof(int32_t)), "lists poison");
    for (uint32_t e = 0; e < E; e++) counts[e] = POISON;
    require(ds4_gpu_tensor_write(gcounts, 0, counts, (uint64_t)E * sizeof(int32_t)), "counts poison");
    require(ds4_gpu_core_moe_build_lists_tensor(glists, gcounts, gsel, T, S, E, cap) != 0, what);
    require(ds4_gpu_synchronize() != 0, "synchronize");
    require(ds4_gpu_tensor_read(glists, 0, lists, (uint64_t)E * cap * sizeof(int32_t)), "lists read");
    require(ds4_gpu_tensor_read(gcounts, 0, counts, (uint64_t)E * sizeof(int32_t)), "counts read");
    uint32_t *want = calloc(E, sizeof(uint32_t));
    require(want != NULL, "host counts");
    for (uint32_t p = 0; p < T * S; p++) {
        const uint32_t e = (uint32_t)sel[p];
        if (e >= E) continue;
        if (want[e] < cap && lists[(uint64_t)e * cap + want[e]] != (int32_t)p) {
            fprintf(stderr, "%s T=%u S=%u E=%u: expert %u entry %u holds %d, the pair order gives %u\n",
                    what, T, S, E, e, want[e], lists[(uint64_t)e * cap + want[e]], p);
            free(want);
            return 0;
        }
        want[e]++;
    }
    for (uint32_t e = 0; e < E; e++) {
        const uint32_t c = want[e] < cap ? want[e] : cap;
        if ((uint32_t)counts[e] != c) {
            fprintf(stderr, "%s T=%u S=%u E=%u: expert %u count %d, want %u\n", what, T, S, E, e, counts[e], c);
            free(want);
            return 0;
        }
        for (uint32_t i = c; i < cap; i++)
            if (lists[(uint64_t)e * cap + i] != POISON) {
                fprintf(stderr, "%s T=%u S=%u E=%u: expert %u entry %u past its count written (%d)\n",
                        what, T, S, E, e, i, lists[(uint64_t)e * cap + i]);
                free(want);
                return 0;
            }
    }
    free(want);
    return 1;
}

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static double time_calls(ds4_gpu_tensor *gsel, ds4_gpu_tensor *glists, ds4_gpu_tensor *gcounts,
                         uint32_t T, uint32_t S, uint32_t E, int n) {
    require(ds4_gpu_core_moe_build_lists_tensor(glists, gcounts, gsel, T, S, E, T) != 0, "warm call");
    require(ds4_gpu_synchronize() != 0, "synchronize");
    const double t0 = now();
    require(ds4_gpu_begin_commands() != 0, "begin");
    for (int i = 0; i < n; i++)
        require(ds4_gpu_core_moe_build_lists_tensor(glists, gcounts, gsel, T, S, E, T) != 0, "timed call");
    require(ds4_gpu_end_commands() != 0, "end");
    require(ds4_gpu_synchronize() != 0, "synchronize");
    return (now() - t0) * 1e6 / n;
}

static int cmp_dbl_moe(const void *a, const void *b) {
    const double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

static uint16_t f32_to_f16_moe(float v) {
    __fp16 h = (__fp16)v;
    uint16_t u;
    memcpy(&u, &h, sizeof(u));
    return u;
}

static uint64_t moe_fmt_rb(uint32_t wt, uint32_t dim) {
    if (wt == 8u) return (uint64_t)(dim / 32u) * 34ull;
    if (wt == 39u) return (uint64_t)(dim / 32u) * 17ull;
    if (wt == 12u) return (uint64_t)(dim / 256u) * 144ull;
    if (wt == 10u) return (uint64_t)((dim + 255u) / 256u) * 84ull;
    if (wt == 16u) return (uint64_t)(dim / 256u) * 66ull;
    return 0;
}

static void moe_stamp_weights(uint8_t *p, uint64_t bytes, uint32_t wt, bool fast_fill) {
    const uint64_t blk = wt == 16u ? 66u : wt == 10u ? 84u : wt == 39u ? 17u : wt == 8u ? 34u : 144u;
    if (fast_fill) {
        memset(p, 0x25, (size_t)bytes);
    } else {
        for (uint64_t i = 0; i + 4u <= bytes; i += 4u) {
            const uint32_t r = urand();
            memcpy(p + i, &r, 4u);
        }
    }
    const uint16_t d = 0x1800u, dm = 0x1400u;
    for (uint64_t o = 0; o + blk <= bytes; o += blk) {
        if (wt == 39u) p[o] = 119u;
        else if (wt == 10u) { memcpy(p + o + 80u, &d, 2u); memcpy(p + o + 82u, &dm, 2u); }
        else if (wt == 12u) { memcpy(p + o, &d, 2u); memcpy(p + o + 2u, &dm, 2u); }
        else memcpy(p + o, &d, 2u);
    }
}

static double moe_rel_err(const float *ref, const float *got, uint64_t n) {
    double mag = 0.0, err = 0.0;
    for (uint64_t i = 0; i < n; i++) {
        if (!isfinite(got[i]) || !isfinite(ref[i])) return INFINITY;
        mag = fmax(mag, fabs((double)ref[i]));
        err = fmax(err, fabs((double)got[i] - (double)ref[i]));
    }
    return mag > 0.0 ? err / mag : err;
}

static uint8_t *g_moe_arena;
static const uint64_t g_moe_arena_bytes = 1409286144ull;

static void check_moe_mm_case(const char *label, uint32_t ne, uint32_t topk,
                              uint32_t in_dim, uint32_t mid_dim, uint32_t out_dim,
                              uint32_t gtype, uint32_t dtype, float clamp) {
    const uint64_t grb = moe_fmt_rb(gtype, in_dim);
    const uint64_t drb = moe_fmt_rb(dtype, mid_dim);
    const uint64_t gexp = grb * mid_dim, dexp = drb * out_dim;
    const uint64_t goff = 16384ull;
    const uint64_t uoff = goff + gexp * ne;
    const uint64_t doff = uoff + gexp * ne;
    const uint64_t need = (doff + dexp * ne + 16383ull) & ~16383ull;
    const uint64_t mbytes = g_moe_arena_bytes;
    uint8_t *map = g_moe_arena;
    require(map != NULL && need <= mbytes, "moe_mm arena fit");
    ds4_gpu_synchronize();
    moe_stamp_weights(map + goff, gexp * ne, gtype, false);
    moe_stamp_weights(map + uoff, gexp * ne, gtype, false);
    moe_stamp_weights(map + doff, dexp * ne, dtype, false);

    const uint32_t max_t = 48u, guard = 32u;
    const float sentinel = -4321.5f;
    float *hx = malloc((size_t)max_t * in_dim * sizeof(float));
    uint16_t *hxh = malloc((size_t)max_t * in_dim * sizeof(uint16_t));
    int32_t *hsel = malloc((size_t)max_t * topk * sizeof(int32_t));
    float *hw = malloc((size_t)max_t * topk * sizeof(float));
    float *ref = malloc(((size_t)max_t * out_dim + guard) * sizeof(float));
    float *got = malloc(((size_t)max_t * out_dim + guard) * sizeof(float));
    require(hx && hxh && hsel && hw && ref && got, "moe_mm host alloc");
    for (uint64_t i = 0; i < (uint64_t)max_t * in_dim; i++) {
        hx[i] = ((int)(urand() % 2001u) - 1000) * 1e-3f;
        hxh[i] = f32_to_f16_moe(hx[i]);
    }
    for (uint32_t t = 0; t < max_t; t++) {
        for (uint32_t s = 0; s < topk; s++) {
            uint32_t e = (s < topk / 2u) ? (s * 3u + (t % 3u)) % ne : (t * 7u + s * 13u) % ne;
            for (uint32_t p = 0; p < s; p++) {
                if ((uint32_t)hsel[t * topk + p] == e) { e = (e + 1u) % ne; p = UINT32_MAX; }
            }
            hsel[t * topk + s] = (int32_t)e;
            hw[t * topk + s] = 0.05f + 0.02f * (float)s;
        }
    }

    ds4_gpu_tensor *tx = ds4_gpu_tensor_alloc((uint64_t)max_t * in_dim * sizeof(float));
    ds4_gpu_tensor *txh = ds4_gpu_tensor_alloc((uint64_t)max_t * in_dim * sizeof(uint16_t));
    ds4_gpu_tensor *tsel = ds4_gpu_tensor_alloc((uint64_t)max_t * topk * sizeof(int32_t));
    ds4_gpu_tensor *tw = ds4_gpu_tensor_alloc((uint64_t)max_t * topk * sizeof(float));
    ds4_gpu_tensor *tmid = ds4_gpu_tensor_alloc(((uint64_t)max_t * (topk + 1u) * mid_dim + guard) * sizeof(float));
    ds4_gpu_tensor *tpart = ds4_gpu_tensor_alloc(((uint64_t)max_t * (topk + 1u) * out_dim + guard) * sizeof(float));
    ds4_gpu_tensor *tout = ds4_gpu_tensor_alloc(((uint64_t)max_t * out_dim + guard) * sizeof(float));
    require(tx && txh && tsel && tw && tmid && tpart && tout, "moe_mm tensor alloc");
    require(ds4_gpu_tensor_write(tx, 0, hx, (uint64_t)max_t * in_dim * sizeof(float)) != 0, "tx write");
    require(ds4_gpu_tensor_write(txh, 0, hxh, (uint64_t)max_t * in_dim * sizeof(uint16_t)) != 0, "txh write");
    require(ds4_gpu_tensor_write(tsel, 0, hsel, (uint64_t)max_t * topk * sizeof(int32_t)) != 0, "tsel write");
    require(ds4_gpu_tensor_write(tw, 0, hw, (uint64_t)max_t * topk * sizeof(float)) != 0, "tw write");

    if (ds4_gpu_device_is_m5_apple_silicon()) {
        require(ds4_gpu_core_moe_mm_tensor(tout, map, mbytes, goff, uoff, doff,
            gtype, gtype, dtype, gexp, grb, gexp, dexp, drb, in_dim, mid_dim, out_dim,
            tsel, tw, ne, topk, clamp, tx, 7u) == 0, "min_tokens=8 rejects T=7");
        setenv("DS4_CORE_MOE_NAX_MIN_TOKENS", "32", 1);
        require(ds4_gpu_core_moe_mm_tensor(tout, map, mbytes, goff, uoff, doff,
            gtype, gtype, dtype, gexp, grb, gexp, dexp, drb, in_dim, mid_dim, out_dim,
            tsel, tw, ne, topk, clamp, tx, 16u) == 0, "DS4_CORE_MOE_NAX_MIN_TOKENS=32 rejects T=16");
        unsetenv("DS4_CORE_MOE_NAX_MIN_TOKENS");
        ds4_gpu_set_quality(true);
        require(ds4_gpu_core_moe_mm_tensor(tout, map, mbytes, goff, uoff, doff,
            gtype, gtype, dtype, gexp, grb, gexp, dexp, drb, in_dim, mid_dim, out_dim,
            tsel, tw, ne, topk, clamp, tx, 16u) == 0, "quality mode rejects NAX MoE");
        ds4_gpu_set_quality(false);
    }

    const uint32_t ts[] = {8, 9, 12, 16, 20, 24, 32, 33, 48};
    for (size_t ti = 0; ti < sizeof(ts) / sizeof(ts[0]); ti++) {
        const uint32_t T = ts[ti];
        const uint64_t on = (uint64_t)T * out_dim;
        if (clamp > 0.0f) {
            if (!ds4_gpu_device_is_m5_apple_silicon()) continue;
            setenv("DS4_CORE_MOE_NAX16", "0", 1);
            require(ds4_gpu_core_moe_mm_tensor(tout, map, mbytes, goff, uoff, doff,
                gtype, gtype, dtype, gexp, grb, gexp, dexp, drb, in_dim, mid_dim, out_dim,
                tsel, tw, ne, topk, clamp, tx, T) != 0, "moe_mm nax64 clamp ref");
            unsetenv("DS4_CORE_MOE_NAX16");
        } else {
            require(ds4_gpu_core_moe_mv_mid_tensor(tmid, tx, tsel, map, mbytes, goff, uoff,
                gtype, ne, T, topk, in_dim, mid_dim, 0, 0, UINT32_MAX) != 0, "moe_mv mid ref");
            require(ds4_gpu_core_moe_mv_down_tensor(tpart, tmid, tsel, map, mbytes, doff,
                dtype, ne, T, topk, mid_dim, out_dim, 0, UINT32_MAX) != 0, "moe_mv down ref");
            require(ds4_gpu_core_moe_reduce_tensor(tout, tpart, tw, NULL, NULL, NULL, NULL,
                T, topk, topk, out_dim, 0u) != 0, "moe_mv reduce ref");
        }
        require(ds4_gpu_tensor_read(tout, 0, ref, on * sizeof(float)) != 0, "moe ref read");

        if (!ds4_gpu_device_is_m5_apple_silicon()) continue;
        setenv("DS4_CORE_MOE_NAX16", "1", 1);
        require(ds4_gpu_tensor_fill_f32(tout, sentinel, on + guard) != 0, "moe sentinel");
        require(ds4_gpu_core_moe_mm_tensor(tout, map, mbytes, goff, uoff, doff,
            gtype, gtype, dtype, gexp, grb, gexp, dexp, drb, in_dim, mid_dim, out_dim,
            tsel, tw, ne, topk, clamp, tx, T) != 0, "moe_mm nax16 call");
        require(ds4_gpu_tensor_read(tout, 0, got, (on + guard) * sizeof(float)) != 0, "moe got read");
        for (uint32_t g = 0; g < guard; g++) require(got[on + g] == sentinel, "moe_mm guard intact");
        const double rel = moe_rel_err(ref, got, on);
        if (!(rel <= 5e-3)) {
            fprintf(stderr, "FAIL moe_mm %s T=%u: rel_err=%.4g\n", label, T, rel);
            exit(1);
        }

        if (T == 16u) {
            float *got_h = malloc(on * sizeof(float));
            require(got_h != NULL, "got_h alloc");
            require(ds4_gpu_begin_commands() != 0, "half reg begin");
            require(ds4_gpu_core_mm_rows_have_half(tx, txh, (uint64_t)T * in_dim) != 0, "rows_have_half");
            require(ds4_gpu_core_moe_mm_tensor(tout, map, mbytes, goff, uoff, doff,
                gtype, gtype, dtype, gexp, grb, gexp, dexp, drb, in_dim, mid_dim, out_dim,
                tsel, tw, ne, topk, clamp, tx, T) != 0, "moe_mm half-reg call");
            ds4_gpu_core_mm_same_input(0);
            require(ds4_gpu_end_commands() != 0, "half reg end");
            require(ds4_gpu_tensor_read(tout, 0, got_h, on * sizeof(float)) != 0, "got_h read");
            require(memcmp(got, got_h, on * sizeof(float)) == 0, "gather_h16 bit-exact with gather_f16");
            unsetenv("DS4_CORE_MOE_NAX16");
            require(ds4_gpu_core_moe_mm_tensor(tout, map, mbytes, goff, uoff, doff,
                gtype, gtype, dtype, gexp, grb, gexp, dexp, drb, in_dim, mid_dim, out_dim,
                tsel, tw, ne, topk, clamp, tx, T) != 0, "moe_mm auto call");
            require(ds4_gpu_tensor_read(tout, 0, got_h, on * sizeof(float)) != 0, "got_h auto read");
            require(moe_rel_err(ref, got_h, on) <= 5e-3, "moe_mm auto parity");
            setenv("DS4_CORE_MOE_NAX16", "1", 1);
            free(got_h);
        }

        if (T == 8u || T == 24u || T == 48u) {
            float *tp_sum = calloc(on, sizeof(float));
            float *tp_part = malloc(on * sizeof(float));
            require(tp_sum && tp_part, "tp_sum alloc");
            setenv("DS4_TP_NO_KEEPALIVE", "1", 1);
            for (uint32_t rank = 0; rank < 2u; rank++) {
                require(ds4_gpu_tp_init(rank, 2u, NULL, 0, 0, 0, NULL, NULL) != 0, "tp_init expert");
                if (T == 24u) require(ds4_gpu_begin_commands() != 0, "tp expert begin");
                require(ds4_gpu_core_moe_mm_tensor(tout, map, mbytes, goff, uoff, doff,
                    gtype, gtype, dtype, gexp, grb, gexp, dexp, drb, in_dim, mid_dim, out_dim,
                    tsel, tw, ne, topk, clamp, tx, T) != 0, "tp expert moe_mm");
                if (T == 24u) require(ds4_gpu_end_commands() != 0, "tp expert end");
                ds4_gpu_tp_shutdown();
                require(ds4_gpu_tensor_read(tout, 0, tp_part, on * sizeof(float)) != 0, "tp_part read");
                for (uint64_t i = 0; i < on; i++) tp_sum[i] += tp_part[i];
            }
            require(moe_rel_err(got, tp_sum, on) <= 1e-6, "tp 2-rank expert sum matches 1-rank");

            memset(tp_sum, 0, on * sizeof(float));
            const uint32_t slot_split[2] = { topk / 2u, topk - topk / 2u };
            for (uint32_t rank = 0; rank < 2u; rank++) {
                require(ds4_gpu_tp_init(rank, 2u, NULL, 0, 0, 0, NULL, NULL) != 0, "tp_init slots");
                ds4_gpu_tp_set_expert_slots(slot_split, 2u);
                if (T == 24u) require(ds4_gpu_begin_commands() != 0, "tp slot begin");
                require(ds4_gpu_core_moe_mm_tensor(tout, map, mbytes, goff, uoff, doff,
                    gtype, gtype, dtype, gexp, grb, gexp, dexp, drb, in_dim, mid_dim, out_dim,
                    tsel, tw, ne, topk, clamp, tx, T) != 0, "tp slot moe_mm");
                if (T == 24u) require(ds4_gpu_end_commands() != 0, "tp slot end");
                ds4_gpu_tp_set_expert_slots(NULL, 0u);
                ds4_gpu_tp_shutdown();
                require(ds4_gpu_tensor_read(tout, 0, tp_part, on * sizeof(float)) != 0, "tp_slot read");
                for (uint64_t i = 0; i < on; i++) tp_sum[i] += tp_part[i];
            }
            unsetenv("DS4_TP_NO_KEEPALIVE");
            require(moe_rel_err(got, tp_sum, on) <= 1e-6, "tp 2-rank slot sum matches 1-rank");
            free(tp_sum);
            free(tp_part);
        }
        unsetenv("DS4_CORE_MOE_NAX16");
    }

    if (ds4_gpu_device_is_m5_apple_silicon() && clamp == 0.0f) {
        setenv("DS4_CORE_MOE_NAX16", "1", 1);
        const uint32_t T = 13u, n_out = topk + 1u;
        const uint64_t mn = (uint64_t)T * n_out * mid_dim, pn = (uint64_t)T * n_out * out_dim;
        ds4_gpu_tensor *tl = ds4_gpu_tensor_alloc((uint64_t)ne * T * sizeof(int32_t));
        ds4_gpu_tensor *tc = ds4_gpu_tensor_alloc((uint64_t)ne * sizeof(int32_t));
        float *hm = malloc((mn + guard) * sizeof(float));
        float *hp = malloc((pn + guard) * sizeof(float));
        require(tl && tc && hm && hp, "mid/down write_all alloc");
        require(ds4_gpu_tensor_fill_f32(tmid, sentinel, mn + guard) != 0, "mid sentinel");
        require(ds4_gpu_tensor_fill_f32(tpart, sentinel, pn + guard) != 0, "part sentinel");
        require(ds4_gpu_core_moe_build_lists_tensor(tl, tc, tsel, T, topk, ne, T) != 0, "write_all lists");
        require(ds4_gpu_core_moe_mm_mid_tensor(tmid, tx, tl, tc, map, mbytes, goff, uoff,
            gtype, ne, T, topk, n_out, in_dim, mid_dim, T) != 0, "write_all mid");
        require(ds4_gpu_core_moe_mm_down_tensor(tpart, tmid, tl, tc, map, mbytes, doff,
            dtype, ne, T, topk, n_out, mid_dim, out_dim, T) != 0, "write_all down");
        require(ds4_gpu_tensor_read(tmid, 0, hm, (mn + guard) * sizeof(float)) != 0, "write_all mid read");
        require(ds4_gpu_tensor_read(tpart, 0, hp, (pn + guard) * sizeof(float)) != 0, "write_all part read");
        for (uint32_t g = 0; g < guard; g++) {
            require(hm[mn + g] == sentinel, "write_all mid tail guard");
            require(hp[pn + g] == sentinel, "write_all down tail guard");
        }
        for (uint32_t t = 0; t < T; t++) {
            for (uint32_t f = 0; f < mid_dim; f++)
                require(hm[((uint64_t)t * n_out + topk) * mid_dim + f] == sentinel, "write_all reserved mid slot");
            for (uint32_t o = 0; o < out_dim; o++)
                require(hp[((uint64_t)t * n_out + topk) * out_dim + o] == sentinel, "write_all reserved down slot");
        }
        free(hm);
        free(hp);
        ds4_gpu_tensor_free(tl);
        ds4_gpu_tensor_free(tc);
        unsetenv("DS4_CORE_MOE_NAX16");
    }

    if (ds4_gpu_device_is_m5_apple_silicon() && ds4_gpu_core_moe_mm_exact_available(gtype, gtype, dtype, in_dim, mid_dim, out_dim, ne)) {
        const uint32_t ets[] = {8, 13, 24, 48};
        int64_t *all48 = malloc((size_t)48u * out_dim * sizeof(int64_t));
        int64_t *sub = malloc((size_t)48u * out_dim * sizeof(int64_t));
        float *ef32 = malloc((size_t)48u * out_dim * sizeof(float));
        float *eref = malloc((size_t)48u * out_dim * sizeof(float));
        ds4_gpu_tensor *te = ds4_gpu_tensor_alloc((uint64_t)48u * out_dim * sizeof(int64_t));
        ds4_gpu_tensor *tf = ds4_gpu_tensor_alloc((uint64_t)48u * out_dim * sizeof(float));
        require(all48 && sub && ef32 && eref && te && tf, "exact nax16 alloc");
        require(ds4_gpu_core_moe_mm_exact_tensor(te, map, mbytes, goff, uoff, doff,
            gtype, dtype, in_dim, mid_dim, out_dim, tsel, tw, ne, topk, clamp, tx, 48u,
            DS4_GPU_MOE_SUM_I64) != 0, "exact nax16 48");
        require(ds4_gpu_tensor_read(te, 0, all48, (uint64_t)48u * out_dim * sizeof(int64_t)) != 0, "exact 48 read");
        require(ds4_gpu_core_moe_exact_to_f32_tensor(tf, te, 48u * out_dim) != 0, "exact to f32");
        require(ds4_gpu_tensor_read(tf, 0, ef32, (uint64_t)48u * out_dim * sizeof(float)) != 0, "ef32 read");
        setenv("DS4_CORE_MOE_NAX16", "0", 1);
        require(ds4_gpu_core_moe_mm_exact_tensor(te, map, mbytes, goff, uoff, doff,
            gtype, dtype, in_dim, mid_dim, out_dim, tsel, tw, ne, topk, clamp, tx, 48u,
            DS4_GPU_MOE_SUM_I64) != 0, "exact nax64 48");
        unsetenv("DS4_CORE_MOE_NAX16");
        require(ds4_gpu_core_moe_exact_to_f32_tensor(tf, te, 48u * out_dim) != 0, "exact64 to f32");
        require(ds4_gpu_tensor_read(tf, 0, eref, (uint64_t)48u * out_dim * sizeof(float)) != 0, "eref read");
        require(moe_rel_err(eref, ef32, (uint64_t)48u * out_dim) <= 2e-3, "exact nax16 vs nax64 within 2e-3");
        for (size_t ei = 0; ei < 3; ei++) {
            const uint32_t T = ets[ei];
            require(ds4_gpu_core_moe_mm_exact_tensor(te, map, mbytes, goff, uoff, doff,
                gtype, dtype, in_dim, mid_dim, out_dim, tsel, tw, ne, topk, clamp, tx, T,
                DS4_GPU_MOE_SUM_I64) != 0, "exact nax16 sub");
            require(ds4_gpu_tensor_read(te, 0, sub, (uint64_t)T * out_dim * sizeof(int64_t)) != 0, "exact sub read");
            require(memcmp(sub, all48, (size_t)T * out_dim * sizeof(int64_t)) == 0,
                    "exact nax16 0-ULP row invariance across T=8,13,24,48");
        }
        int64_t *tsum = calloc((size_t)24u * out_dim, sizeof(int64_t));
        require(tsum != NULL, "exact tsum alloc");
        setenv("DS4_TP_NO_KEEPALIVE", "1", 1);
        for (uint32_t rank = 0; rank < 2u; rank++) {
            require(ds4_gpu_tp_init(rank, 2u, NULL, 0, 0, 0, NULL, NULL) != 0, "exact tp_init");
            require(ds4_gpu_core_moe_mm_exact_tensor(te, map, mbytes, goff, uoff, doff,
                gtype, dtype, in_dim, mid_dim, out_dim, tsel, tw, ne, topk, clamp, tx, 24u,
                DS4_GPU_MOE_SUM_I64) != 0, "exact tp 24");
            ds4_gpu_tp_shutdown();
            require(ds4_gpu_tensor_read(te, 0, sub, (uint64_t)24u * out_dim * sizeof(int64_t)) != 0, "exact tp read");
            for (uint64_t i = 0; i < (uint64_t)24u * out_dim; i++) tsum[i] += sub[i];
        }
        unsetenv("DS4_TP_NO_KEEPALIVE");
        require(memcmp(tsum, all48, (size_t)24u * out_dim * sizeof(int64_t)) == 0,
                "exact nax16 2-rank TP int64 partials sum 0-ULP bit-exact");
        free(tsum);
        free(all48);
        free(sub);
        free(ef32);
        free(eref);
        ds4_gpu_tensor_free(te);
        ds4_gpu_tensor_free(tf);
    }

    ds4_gpu_tensor_free(tx);
    ds4_gpu_tensor_free(txh);
    ds4_gpu_tensor_free(tsel);
    ds4_gpu_tensor_free(tw);
    ds4_gpu_tensor_free(tmid);
    ds4_gpu_tensor_free(tpart);
    ds4_gpu_tensor_free(tout);
    free(hx);
    free(hxh);
    free(hsel);
    free(hw);
    free(ref);
    free(got);
}

static void check_moe_relu2_nax16_case(uint32_t up_qt, uint32_t dn_qt, uint32_t own_first, uint32_t own_count) {
    if (!ds4_gpu_device_is_m5_apple_silicon() || !ds4_gpu_core_moe_mm_relu2_bf16_available()) return;
    const uint32_t ne = 32u, topk = 8u, in_dim = 512u, ff_dim = 256u, out_dim = 512u, max_t = 48u;
    const uint64_t urb = moe_fmt_rb(up_qt, in_dim), drb = moe_fmt_rb(dn_qt, ff_dim);
    const uint64_t uexp = urb * ff_dim, dexp = drb * out_dim;
    const uint64_t uoff = 16384ull, doff = uoff + uexp * ne;
    const uint64_t need = (doff + dexp * ne + 16383ull) & ~16383ull;
    const uint64_t mbytes = g_moe_arena_bytes;
    uint8_t *map = g_moe_arena;
    require(map != NULL && need <= mbytes, "relu2 arena fit");
    ds4_gpu_synchronize();
    moe_stamp_weights(map + uoff, uexp * ne, up_qt, false);
    moe_stamp_weights(map + doff, dexp * ne, dn_qt, false);

    float *hx = malloc((size_t)max_t * in_dim * sizeof(float));
    int32_t *hsel = malloc((size_t)max_t * topk * sizeof(int32_t));
    int32_t *hown0 = malloc((size_t)max_t * topk * sizeof(int32_t));
    int32_t *hown1 = malloc((size_t)max_t * topk * sizeof(int32_t));
    float *ref = malloc((size_t)max_t * topk * out_dim * sizeof(float));
    float *got = malloc((size_t)max_t * topk * out_dim * sizeof(float));
    require(hx && hsel && hown0 && hown1 && ref && got, "relu2 host alloc");
    for (uint64_t i = 0; i < (uint64_t)max_t * in_dim; i++) hx[i] = ((int)(urand() % 1001u) - 500) * 1e-3f;
    for (uint32_t t = 0; t < max_t; t++)
        for (uint32_t s = 0; s < topk; s++)
            hsel[t * topk + s] = (int32_t)((t * 5u + s * 3u) % ne);

    ds4_gpu_tensor *tx = ds4_gpu_tensor_alloc((uint64_t)max_t * in_dim * sizeof(float));
    ds4_gpu_tensor *tsel = ds4_gpu_tensor_alloc((uint64_t)max_t * topk * sizeof(int32_t));
    ds4_gpu_tensor *town = ds4_gpu_tensor_alloc((uint64_t)max_t * topk * sizeof(int32_t));
    ds4_gpu_tensor *tmids = ds4_gpu_tensor_alloc((uint64_t)max_t * topk * ff_dim * sizeof(uint16_t));
    ds4_gpu_tensor *tpart = ds4_gpu_tensor_alloc((uint64_t)max_t * topk * out_dim * sizeof(float));
    require(tx && tsel && town && tmids && tpart, "relu2 tensor alloc");
    require(ds4_gpu_tensor_write(tx, 0, hx, (uint64_t)max_t * in_dim * sizeof(float)) != 0, "relu2 tx");
    require(ds4_gpu_tensor_write(tsel, 0, hsel, (uint64_t)max_t * topk * sizeof(int32_t)) != 0, "relu2 tsel");

    const uint32_t ts[] = {8, 12, 16, 24, 32, 48};
    for (size_t ti = 0; ti < sizeof(ts) / sizeof(ts[0]); ti++) {
        const uint32_t T = ts[ti];
        const uint64_t slots = (uint64_t)T * topk;
        setenv("DS4_CORE_MOE_RELU2_NAX_MODE", "old", 1);
        require(ds4_gpu_tensor_fill_f32(tpart, 0.0f, slots * out_dim) != 0, "relu2 zero old");
        require(ds4_gpu_core_moe_mm_relu2_bf16_tensor(tpart, tx, tsel, town, NULL, tmids,
            map, mbytes, uoff, doff, up_qt, dn_qt, ne, own_first, own_count, T, topk,
            in_dim, ff_dim, out_dim, 0.0f) != 0, "relu2 old call");
        require(ds4_gpu_tensor_read(tpart, 0, ref, slots * out_dim * sizeof(float)) != 0, "relu2 old read");
        require(ds4_gpu_tensor_read(town, 0, hown0, slots * sizeof(int32_t)) != 0, "relu2 own0 read");
        unsetenv("DS4_CORE_MOE_RELU2_NAX_MODE");

        setenv("DS4_CORE_MOE_NAX16", "1", 1);
        require(ds4_gpu_tensor_fill_f32(tpart, 0.0f, slots * out_dim) != 0, "relu2 zero nax16");
        require(ds4_gpu_core_moe_mm_relu2_bf16_tensor(tpart, tx, tsel, town, NULL, tmids,
            map, mbytes, uoff, doff, up_qt, dn_qt, ne, own_first, own_count, T, topk,
            in_dim, ff_dim, out_dim, 0.0f) != 0, "relu2 nax16 call");
        unsetenv("DS4_CORE_MOE_NAX16");
        require(ds4_gpu_tensor_read(tpart, 0, got, slots * out_dim * sizeof(float)) != 0, "relu2 nax16 read");
        require(ds4_gpu_tensor_read(town, 0, hown1, slots * sizeof(int32_t)) != 0, "relu2 own1 read");
        require(memcmp(hown0, hown1, slots * sizeof(int32_t)) == 0, "relu2 owned match");
        require(moe_rel_err(ref, got, slots * out_dim) <= 1e-4, "relu2 nax16 vs old within 1e-4");
    }

    ds4_gpu_tensor_free(tx);
    ds4_gpu_tensor_free(tsel);
    ds4_gpu_tensor_free(town);
    ds4_gpu_tensor_free(tmids);
    ds4_gpu_tensor_free(tpart);
    free(hx);
    free(hsel);
    free(hown0);
    free(hown1);
    free(ref);
    free(got);
}

static void bench_moe_nax16_vs_mv(void) {
    struct {
        const char *name;
        uint32_t ne, topk, in_dim, mid_dim, out_dim, gtype, dtype;
        bool relu2_bf16;
    } cases[] = {
        {"Qwen3.8 Q4K+MX4", 256u, 10u, 2560u,  512u, 2560u, 12u, 39u, false},
        {"GLM5.3  Q4K+Q4K", 128u,  8u, 4096u, 1536u, 4096u, 12u, 12u, false},
        {"DSV4.1  IQ2+Q2K", 128u,  8u, 5120u, 1536u, 5120u, 16u, 10u, false},
        {"Muse    MX4+MX4", 128u,  8u, 4096u, 1536u, 4096u, 39u, 39u, false},
        {"ErgoR2  IQ2+Q2K", 128u,  8u, 4096u, 1536u, 4096u, 16u, 10u, true},
    };
    const uint32_t bts[] = {8, 16, 24, 32, 48};
    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ci++) {
        const uint32_t ne = cases[ci].ne, k = cases[ci].topk;
        const uint32_t id = cases[ci].in_dim, fd = cases[ci].mid_dim, od = cases[ci].out_dim;
        const uint32_t gt = cases[ci].gtype, dt = cases[ci].dtype;
        const uint64_t grb = moe_fmt_rb(gt, id), drb = moe_fmt_rb(dt, fd);
        const uint64_t gexp = grb * fd, dexp = drb * od;
        const uint64_t goff = 16384ull;
        const uint64_t uoff = cases[ci].relu2_bf16 ? goff : goff + gexp * ne;
        const uint64_t doff = uoff + gexp * ne;
        const uint64_t need = (doff + dexp * ne + 16383ull) & ~16383ull;
        const uint64_t mbytes = g_moe_arena_bytes;
        uint8_t *map = g_moe_arena;
        require(map != NULL && need <= mbytes, "bench_moe arena fit");
        ds4_gpu_synchronize();
        if (!cases[ci].relu2_bf16) moe_stamp_weights(map + goff, gexp * ne, gt, true);
        moe_stamp_weights(map + uoff, gexp * ne, gt, true);
        moe_stamp_weights(map + doff, dexp * ne, dt, true);

        ds4_gpu_tensor *tx = ds4_gpu_tensor_alloc((uint64_t)48u * id * sizeof(float));
        ds4_gpu_tensor *tsel = ds4_gpu_tensor_alloc((uint64_t)48u * k * sizeof(int32_t));
        ds4_gpu_tensor *tw = ds4_gpu_tensor_alloc((uint64_t)48u * k * sizeof(float));
        ds4_gpu_tensor *tmid = ds4_gpu_tensor_alloc((uint64_t)48u * k * fd * sizeof(float));
        ds4_gpu_tensor *tmids16 = ds4_gpu_tensor_alloc((uint64_t)48u * k * fd * sizeof(uint16_t));
        ds4_gpu_tensor *tpart = ds4_gpu_tensor_alloc((uint64_t)48u * k * od * sizeof(float));
        ds4_gpu_tensor *tout = ds4_gpu_tensor_alloc((uint64_t)48u * od * sizeof(float));
        require(tx && tsel && tw && tmid && tmids16 && tpart && tout, "bench_moe tensor alloc");
        require(ds4_gpu_tensor_fill_f32(tx, 0.02f, (uint64_t)48u * id) != 0, "bench_moe tx fill");

        int32_t *hsel = malloc(48u * k * sizeof(int32_t));
        float *hw = malloc(48u * k * sizeof(float));
        require(hsel && hw, "bench_moe host alloc");
        for (uint32_t t = 0; t < 48u; t++) {
            for (uint32_t s = 0; s < k; s++) {
                uint32_t e = (s < k / 2u) ? (s * 3u + (t % 3u)) % ne : (2u * k + t * 5u + s * 11u) % ne;
                for (uint32_t p = 0; p < s; p++) {
                    if ((uint32_t)hsel[t * k + p] == e) { e = (e + 1u) % ne; p = UINT32_MAX; }
                }
                hsel[t * k + s] = (int32_t)e;
                hw[t * k + s] = 1.0f / (float)k;
            }
        }
        require(ds4_gpu_tensor_write(tsel, 0, hsel, 48u * k * sizeof(int32_t)) != 0, "bench_moe tsel");
        require(ds4_gpu_tensor_write(tw, 0, hw, 48u * k * sizeof(float)) != 0, "bench_moe tw");

        for (size_t bi = 0; bi < sizeof(bts) / sizeof(bts[0]); bi++) {
            const uint32_t T = bts[bi];
            double t_mv[3] = {0}, t_nax64[3] = {0}, t_nax16[3] = {0};
            const int n_arms = cases[ci].relu2_bf16 ? 2 : 3;
            for (int arm = 0; arm < n_arms; arm++) {
                if (cases[ci].relu2_bf16) {
                    if (arm == 0) setenv("DS4_CORE_MOE_RELU2_NAX_MODE", "old", 1);
                    else unsetenv("DS4_CORE_MOE_RELU2_NAX_MODE");
                } else {
                    if (arm == 1) setenv("DS4_CORE_MOE_NAX16", "0", 1);
                    else unsetenv("DS4_CORE_MOE_NAX16");
                }
                for (int w = 0; w < 2; w++) {
                    ds4_gpu_begin_commands();
                    if (cases[ci].relu2_bf16) {
                        require(ds4_gpu_core_moe_mm_relu2_bf16_tensor(tpart, tx, tsel, NULL, NULL, tmids16,
                            map, mbytes, uoff, doff, gt, dt, ne, 0u, ne, T, k, id, fd, od, 0.0f) != 0, "warm relu2");
                    } else if (arm == 0) {
                        if (T <= 16u && ds4_gpu_core_moe_mv_tiled_supported(gt, dt, ne, T, k, id, fd)) {
                            require(ds4_gpu_core_moe_tiled_tensor(tout, tmid, map, mbytes, goff, uoff, doff,
                                gt, gt, dt, id, fd, od, tsel, tw, ne, k, 0.0f, 0u, tx, T, DS4_GPU_MOE_SUM_F32) != 0,
                                "warm tiled mv");
                        } else {
                            require(ds4_gpu_core_moe_mv_mid_tensor(tmid, tx, tsel, map, mbytes, goff, uoff,
                                gt, ne, T, k, id, fd, 0, 0, UINT32_MAX) &&
                                ds4_gpu_core_moe_mv_down_tensor(tpart, tmid, tsel, map, mbytes, doff,
                                dt, ne, T, k, fd, od, 0, UINT32_MAX) &&
                                ds4_gpu_core_moe_reduce_tensor(tout, tpart, tw, NULL, NULL, NULL, NULL,
                                T, k, k, od, 0u), "warm mv");
                        }
                    } else {
                        require(ds4_gpu_core_moe_mm_tensor(tout, map, mbytes, goff, uoff, doff,
                            gt, gt, dt, gexp, grb, gexp, dexp, drb, id, fd, od,
                            tsel, tw, ne, k, 0.0f, tx, T) != 0, "warm moe_mm");
                    }
                    ds4_gpu_end_commands();
                }
                ds4_gpu_synchronize();
                for (int b = 0; b < 3; b++) {
                    ds4_gpu_begin_commands();
                    const double t0 = now();
                    for (int it = 0; it < 5; it++) {
                        if (cases[ci].relu2_bf16) {
                            ds4_gpu_core_moe_mm_relu2_bf16_tensor(tpart, tx, tsel, NULL, NULL, tmids16,
                                map, mbytes, uoff, doff, gt, dt, ne, 0u, ne, T, k, id, fd, od, 0.0f);
                        } else if (arm == 0) {
                            if (T <= 16u && ds4_gpu_core_moe_mv_tiled_supported(gt, dt, ne, T, k, id, fd)) {
                                ds4_gpu_core_moe_tiled_tensor(tout, tmid, map, mbytes, goff, uoff, doff,
                                    gt, gt, dt, id, fd, od, tsel, tw, ne, k, 0.0f, 0u, tx, T, DS4_GPU_MOE_SUM_F32);
                            } else {
                                ds4_gpu_core_moe_mv_mid_tensor(tmid, tx, tsel, map, mbytes, goff, uoff,
                                    gt, ne, T, k, id, fd, 0, 0, UINT32_MAX);
                                ds4_gpu_core_moe_mv_down_tensor(tpart, tmid, tsel, map, mbytes, doff,
                                    dt, ne, T, k, fd, od, 0, UINT32_MAX);
                                ds4_gpu_core_moe_reduce_tensor(tout, tpart, tw, NULL, NULL, NULL, NULL,
                                    T, k, k, od, 0u);
                            }
                        } else {
                            ds4_gpu_core_moe_mm_tensor(tout, map, mbytes, goff, uoff, doff,
                                gt, gt, dt, gexp, grb, gexp, dexp, drb, id, fd, od,
                                tsel, tw, ne, k, 0.0f, tx, T);
                        }
                    }
                    ds4_gpu_end_commands();
                    ds4_gpu_synchronize();
                    const double us = (now() - t0) * 1e6 / 5.0;
                    if (cases[ci].relu2_bf16) {
                        if (arm == 0) t_nax64[b] = us;
                        else t_nax16[b] = us;
                    } else {
                        if (arm == 0) t_mv[b] = us;
                        else if (arm == 1) t_nax64[b] = us;
                        else t_nax16[b] = us;
                    }
                }
            }
            unsetenv("DS4_CORE_MOE_NAX16");
            unsetenv("DS4_CORE_MOE_RELU2_NAX_MODE");
            qsort(t_mv, 3, sizeof(double), cmp_dbl_moe);
            qsort(t_nax64, 3, sizeof(double), cmp_dbl_moe);
            qsort(t_nax16, 3, sizeof(double), cmp_dbl_moe);
            if (cases[ci].relu2_bf16) {
                fprintf(stderr, "moe_nax16_bench %-15s E=%3u k=%2u T=%2u: nax64=%7.1f us, nax16=%7.1f us (%.2fx vs nax64)\n",
                        cases[ci].name, ne, k, T, t_nax64[1], t_nax16[1], t_nax64[1] / t_nax16[1]);
            } else {
                fprintf(stderr, "moe_nax16_bench %-15s E=%3u k=%2u T=%2u: moe_mv=%7.1f us, nax64=%7.1f us, nax16=%7.1f us (%.2fx vs mv, %.2fx vs nax64)\n",
                        cases[ci].name, ne, k, T, t_mv[1], t_nax64[1], t_nax16[1],
                        t_mv[1] / t_nax16[1], t_nax64[1] / t_nax16[1]);
            }
        }
        free(hsel);
        free(hw);
        ds4_gpu_tensor_free(tx);
        ds4_gpu_tensor_free(tsel);
        ds4_gpu_tensor_free(tw);
        ds4_gpu_tensor_free(tmid);
        ds4_gpu_tensor_free(tmids16);
        ds4_gpu_tensor_free(tpart);
        ds4_gpu_tensor_free(tout);
    }
}

static void test_core_moe_nax16_parity_and_bench(void) {
    g_moe_arena = mmap(NULL, g_moe_arena_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    require(g_moe_arena != MAP_FAILED, "g_moe_arena mmap");
    require(ds4_gpu_set_model_map(g_moe_arena, g_moe_arena_bytes) != 0, "g_moe_arena set_model_map");
    check_moe_mm_case("q4k_q4k_top8",       64u,  8u, 512u, 256u, 512u, 12u, 12u, 0.0f);
    check_moe_mm_case("q4k_q4k_clamp",      64u,  8u, 512u, 256u, 512u, 12u, 12u, 0.5f);
    check_moe_mm_case("q4k_mxfp4_top10",    64u, 10u, 512u, 256u, 512u, 12u, 39u, 0.0f);
    check_moe_mm_case("mxfp4_mxfp4_top8",   64u,  8u, 512u, 256u, 512u, 39u, 39u, 0.0f);
    check_moe_mm_case("iq2_q2k_top8",       64u,  8u, 512u, 256u, 512u, 16u, 10u, 0.0f);
    check_moe_mm_case("iq2_q2k_mid192",     64u,  6u, 512u, 192u, 512u, 16u, 10u, 0.0f);
    check_moe_mm_case("q8_q8_top16",        64u, 16u, 256u, 256u, 256u,  8u,  8u, 0.0f);
    check_moe_relu2_nax16_case(16u, 10u, 0u, 32u);
    check_moe_relu2_nax16_case(10u, 10u, 8u, 16u);
    check_moe_relu2_nax16_case(39u, 39u, 4u, 20u);
    fprintf(stderr, "test_core_moe_lists: MoE NAX16 parity (Q4_K, MXFP4, Q2_K, IQ2_XXS, Q8_0, SwiGLU, ReLU2, TP, exact, top-6..16, T=8..48): PASS\n");
    if (ds4_gpu_device_is_m5_apple_silicon()) bench_moe_nax16_vs_mv();
}

int main(void) {
    require(ds4_gpu_init() != 0, "Metal init");
    const uint32_t Tmax = 9000, Smax = 10, Emax = 512;
    int32_t *sel = malloc((size_t)Tmax * Smax * sizeof(int32_t));
    int32_t *lists = malloc((size_t)Emax * Tmax * sizeof(int32_t));
    int32_t *counts = malloc(Emax * sizeof(int32_t));
    ds4_gpu_tensor *gsel = ds4_gpu_tensor_alloc((uint64_t)Tmax * Smax * sizeof(int32_t));
    ds4_gpu_tensor *glists = ds4_gpu_tensor_alloc((uint64_t)Emax * Tmax * sizeof(int32_t));
    ds4_gpu_tensor *gcounts = ds4_gpu_tensor_alloc(Emax * sizeof(int32_t));
    require(sel && lists && counts && gsel && glists && gcounts, "buffers");
    static const uint32_t Ts[] = {1, 7, 255, 256, 257, 2048, 2056, 4096, 8192, 9000};
    static const uint32_t Ss[] = {6, 8, 10};
    static const uint32_t Es[] = {16, 128, 256, 384, 512};
    unsigned calls = 0;
    for (int ti = (int)(sizeof(Ts) / sizeof(*Ts)) - 1; ti >= 0; ti--)
        for (size_t si = 0; si < sizeof(Ss) / sizeof(*Ss); si++)
            for (size_t ei = 0; ei < sizeof(Es) / sizeof(*Es); ei++)
                for (int mode = 0; mode < 3; mode++) {
                    const uint32_t T = Ts[ti], S = Ss[si], E = Es[ei];
                    if (S > E) continue;
                    make_selection(sel, T, S, E, mode == 1, mode == 2);
                    const uint32_t cap = T;
                    if (!check_call(gsel, glists, gcounts, sel, T, S, E, cap, lists, counts,
                                    mode == 0 ? "lists" : mode == 1 ? "lists, a hot expert" : "lists, another rank's slots"))
                        return 1;
                    calls++;
                }
    fprintf(stderr, "test_core_moe_lists: %u calls, every list in pair order, every count, nothing past a count: PASS\n",
            calls);
    for (int mode = 0; mode < 2; mode++) {
        const uint32_t T = 8192, S = 10, E = 512;
        make_selection(sel, T, S, E, mode == 1, false);
        setenv("DS4_METAL_MOE_LISTS_SERIAL", "1", 1);
        require(check_call(gsel, glists, gcounts, sel, T, S, E, T, lists, counts, "the serial lists"), "serial");
        const double serial_us = time_calls(gsel, glists, gcounts, T, S, E, 20);
        unsetenv("DS4_METAL_MOE_LISTS_SERIAL");
        require(check_call(gsel, glists, gcounts, sel, T, S, E, T, lists, counts, "the counting sort"), "counting");
        const double sorted_us = time_calls(gsel, glists, gcounts, T, S, E, 20);
        fprintf(stderr, "test_core_moe_lists: T=%u S=%u E=%u%s: the single threadgroup's sort %.1f us a call, "
                "the counting sort %.1f us\n", T, S, E, mode ? ", a hot expert" : "", serial_us, sorted_us);
    }
    ds4_gpu_tensor_free(gsel);
    ds4_gpu_tensor_free(glists);
    ds4_gpu_tensor_free(gcounts);
    free(sel);
    free(lists);
    free(counts);
    test_core_moe_nax16_parity_and_bench();
    ds4_gpu_cleanup();
    if (g_moe_arena && g_moe_arena != MAP_FAILED) munmap(g_moe_arena, g_moe_arena_bytes);
    return 0;
}

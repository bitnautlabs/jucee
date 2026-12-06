#define _DARWIN_C_SOURCE
#include "ds4_gpu.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec * 1e-6;
}

enum { D = 256, O = 260, E = 8, S = 3, STRIDE = 4 };
typedef struct { uint32_t type, block, values, ff; uint64_t gate, up, down; } format;
static uint32_t rng = 123;
static uint32_t random_u32(void) {
    rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
    return rng;
}
static uint64_t align_up(uint64_t n, uint64_t a) { return (n + a - 1) / a * a; }
static void half_at(uint8_t *p, uint16_t v) { memcpy(p, &v, sizeof(v)); }
static void fill(uint8_t *p, uint64_t bytes, const format *f) {
    for (uint64_t off = 0; off < bytes; off += f->block) {
        uint8_t *b = p + off;
        for (uint32_t j = 0; j < f->block; j++) b[j] = random_u32();
        const uint16_t scale = 0x1800u + (random_u32() % 5u) * 0x100u;
        if (f->type == 39) b[0] = 118u + random_u32() % 5u;
        else if (f->type == 10) { half_at(b + 80, scale); half_at(b + 82, 0x1400); }
        else { half_at(b, scale); if (f->type == 12) half_at(b + 2, 0x1400); }
    }
}

static int check(const void *map, uint64_t bytes, const format *f, uint32_t T) {
    const uint32_t F = f->ff;
    const uint64_t mid_n = (uint64_t)T * STRIDE * F, out_n = (uint64_t)T * STRIDE * O;
    ds4_gpu_tensor *x = ds4_gpu_tensor_alloc((uint64_t)T * D * sizeof(float));
    ds4_gpu_tensor *ids = ds4_gpu_tensor_alloc((uint64_t)T * S * sizeof(int32_t));
    ds4_gpu_tensor *lists = ds4_gpu_tensor_alloc((uint64_t)E * T * sizeof(int32_t));
    ds4_gpu_tensor *counts = ds4_gpu_tensor_alloc(E * sizeof(int32_t));
    ds4_gpu_tensor *mid = ds4_gpu_tensor_alloc(mid_n * sizeof(float));
    ds4_gpu_tensor *out = ds4_gpu_tensor_alloc(out_n * sizeof(float));
    float *host_x = malloc((uint64_t)T * D * sizeof(float));
    int32_t *host_ids = malloc((uint64_t)T * S * sizeof(int32_t));
    float *ref_mid = malloc(mid_n * sizeof(float)), *ref_out = malloc(out_n * sizeof(float));
    float *actual = malloc((mid_n > out_n ? mid_n : out_n) * sizeof(float));
    int ok = x && ids && lists && counts && mid && out && host_x && host_ids && ref_mid && ref_out && actual;
    if (!ok) goto done;
    for (uint64_t i = 0; i < (uint64_t)T * D; i++) host_x[i] = ((int)(random_u32() % 257) - 128) / 1024.0f;
    for (uint32_t t = 0; t < T; t++) {
        host_ids[t * S] = 0;
        host_ids[t * S + 1] = 1 + t % 3;
        host_ids[t * S + 2] = 4 + t % 3;
    }
    setenv("DS4_QWEN4_MOE_MM_NAX", "0", 1);
    ok = ds4_gpu_tensor_write(x, 0, host_x, (uint64_t)T * D * sizeof(float)) &&
         ds4_gpu_tensor_write(ids, 0, host_ids, (uint64_t)T * S * sizeof(int32_t)) &&
         ds4_gpu_core_moe_build_lists_tensor(lists, counts, ids, T, S, E, T);
    for (int run = 0; run < 14 && ok; run++) {
        ok = setenv("DS4_QWEN4_MOE_MM_SPECIALIZE", (run > 0 && run < 6) || run == 7 || run == 8 ? "1" : "0", 1) == 0;
        const char *tiles[] = {"4", "1", "2", "4", "4", "2", "4", "4", "4", "4", "4", "4", "4", "4"};
        ok = ok && setenv("DS4_QWEN4_MOE_MID_NT", tiles[run], 1) == 0 &&
             setenv("DS4_QWEN4_MOE_DOWN_NT", run >= 7 ? "8" : tiles[run], 1) == 0;
        ok = ok && setenv("DS4_QWEN4_MOE_TAILS", run == 4 || run == 5 || run == 8 || run == 10 ? "1" : "0", 1) == 0;
        if (run >= 11) {
            unsetenv("DS4_QWEN4_MOE_DOWN_NT");
            if (run == 13) unsetenv("DS4_QWEN4_PREFILL_REUSE");
            else setenv("DS4_QWEN4_PREFILL_REUSE", run == 12 ? "1" : "0", 1);
        }
        ok = ok && ds4_gpu_tensor_fill_f32(mid, NAN, mid_n) &&
             ds4_gpu_tensor_fill_f32(out, NAN, out_n) &&
             ds4_gpu_begin_commands() &&
             ds4_gpu_core_moe_mm_mid_tensor(mid, x, lists, counts, map, bytes, f->gate, f->up,
                                              f->type, E, T, S, STRIDE, D, F, T) &&
             ds4_gpu_core_moe_mm_down_tensor(out, mid, lists, counts, map, bytes, f->down,
                                               f->type, E, T, S, STRIDE, F, O, T);
        if (!ds4_gpu_end_commands()) ok = 0;
        for (int stage = 0; stage < 2 && ok; stage++) {
            const uint64_t n = stage ? out_n : mid_n;
            const uint32_t width = stage ? O : F;
            float *ref = stage ? ref_out : ref_mid;
            ok = ds4_gpu_tensor_read(stage ? out : mid, 0, actual, n * sizeof(float));
            for (uint64_t i = 0; i < n && ok; i++) {
                const bool live = (i / width) % STRIDE < S;
                if ((live && !isfinite(actual[i])) || (!live && !isnan(actual[i]))) ok = 0;
            }
            if (ok && run == 0) memcpy(ref, actual, n * sizeof(float));
            else if (ok && memcmp(ref, actual, n * sizeof(float)) != 0) ok = 0;
            if (!ok) fprintf(stderr, "Qwen MoE specialization mismatch type=%u T=%u run=%d stage=%d\n", f->type, T, run, stage);
        }
    }
    if (ok) printf("PASS Qwen MoE specialization type=%u T=%u mid/down exact, padding intact\n", f->type, T);
done:
    unsetenv("DS4_QWEN4_PREFILL_REUSE");
    unsetenv("DS4_QWEN4_MOE_MM_SPECIALIZE");
    unsetenv("DS4_QWEN4_MOE_TAILS");
    unsetenv("DS4_QWEN4_MOE_MID_NT");
    unsetenv("DS4_QWEN4_MOE_DOWN_NT");
    ds4_gpu_tensor_free(x); ds4_gpu_tensor_free(ids); ds4_gpu_tensor_free(lists);
    ds4_gpu_tensor_free(counts); ds4_gpu_tensor_free(mid); ds4_gpu_tensor_free(out);
    free(host_x); free(host_ids); free(ref_mid); free(ref_out); free(actual);
    return ok;
}

static int check_nax(const void *map, uint64_t bytes, const format *f, uint32_t T) {
    const uint32_t F = f->ff;
    const uint64_t mid_n = (uint64_t)T * STRIDE * F, out_n = (uint64_t)T * STRIDE * O;
    ds4_gpu_tensor *x = ds4_gpu_tensor_alloc((uint64_t)T * D * sizeof(float));
    ds4_gpu_tensor *ids = ds4_gpu_tensor_alloc((uint64_t)T * S * sizeof(int32_t));
    ds4_gpu_tensor *lists = ds4_gpu_tensor_alloc((uint64_t)E * T * sizeof(int32_t));
    ds4_gpu_tensor *counts = ds4_gpu_tensor_alloc(E * sizeof(int32_t));
    ds4_gpu_tensor *mid = ds4_gpu_tensor_alloc(mid_n * sizeof(float));
    ds4_gpu_tensor *out = ds4_gpu_tensor_alloc(out_n * sizeof(float));
    float *host_x = malloc((uint64_t)T * D * sizeof(float));
    int32_t *host_ids = malloc((uint64_t)T * S * sizeof(int32_t));
    float *ref_mid = malloc(mid_n * sizeof(float)), *ref_out = malloc(out_n * sizeof(float));
    float *actual = malloc((out_n > mid_n ? out_n : mid_n) * sizeof(float));
    int ok = x && ids && lists && counts && mid && out && host_x && host_ids && ref_mid && ref_out && actual;
    if (!ok) goto done;
    for (uint64_t i = 0; i < (uint64_t)T * D; i++) host_x[i] = ((int)(random_u32() % 257) - 128) / 1024.0f;
    for (uint32_t t = 0; t < T; t++) {
        host_ids[t * S] = 0;
        host_ids[t * S + 1] = 1 + t % 3;
        host_ids[t * S + 2] = 4 + t % 3;
    }
    unsetenv("DS4_QWEN4_MOE_MM_NAX");
    unsetenv("DS4_CORE_MOE_NAXSG_DB_IQ2");
    setenv("DS4_QWEN4_MOE_DOWN_ROUTED", "0", 1);
    setenv("DS4_QWEN4_MOE_MID_ROUTED", "0", 1);
    ok = ds4_gpu_tensor_write(x, 0, host_x, (uint64_t)T * D * sizeof(float)) &&
         ds4_gpu_tensor_write(ids, 0, host_ids, (uint64_t)T * S * sizeof(int32_t)) &&
         ds4_gpu_core_moe_build_lists_tensor(lists, counts, ids, T, S, E, T);
    for (int run = 0; run < 4 && ok; run++) {
        ok = setenv("DS4_QWEN4_MOE_DOWN_DB", run & 1 ? "1" : "0", 1) == 0 &&
             setenv("DS4_QWEN4_MOE_MID_PAIR", run & 2 ? "1" : "0", 1) == 0;
        ok = ok && ds4_gpu_tensor_fill_f32(mid, NAN, mid_n) &&
             ds4_gpu_tensor_fill_f32(out, NAN, out_n) &&
             ds4_gpu_begin_commands() &&
             ds4_gpu_core_moe_mm_mid_tensor(mid, x, lists, counts, map, bytes, f->gate, f->up,
                                              f->type, E, T, S, STRIDE, D, F, T) &&
             ds4_gpu_core_moe_mm_down_tensor(out, mid, lists, counts, map, bytes, f->down,
                                               f->type, E, T, S, STRIDE, F, O, T);
        if (!ds4_gpu_end_commands()) ok = 0;
        for (int stage = 0; stage < 2 && ok; stage++) {
            const uint64_t n = stage ? out_n : mid_n;
            const uint32_t width = stage ? O : F;
            float *ref = stage ? ref_out : ref_mid;
            ok = ds4_gpu_tensor_read(stage ? out : mid, 0, actual, n * sizeof(float));
            for (uint64_t i = 0; i < n && ok; i++) {
                const bool live = (i / width) % STRIDE < S;
                if ((live && !isfinite(actual[i])) || (!live && !isnan(actual[i]))) ok = 0;
            }
            if (ok && run == 0) memcpy(ref, actual, n * sizeof(float));
            else if (ok && memcmp(ref, actual, n * sizeof(float)) != 0) ok = 0;
            if (!ok) fprintf(stderr, "Qwen MoE tensor tiles mismatch type=%u T=%u down_db=%d mid_pair=%d stage=%d\n",
                             f->type, T, run & 1, (run >> 1) & 1, stage);
        }
    }
    if (ok) printf("PASS Qwen MoE tensor tiles type=%u T=%u: double-buffered down and paired gate/up exact, padding intact\n", f->type, T);
done:
    unsetenv("DS4_QWEN4_MOE_DOWN_DB");
    unsetenv("DS4_QWEN4_MOE_MID_PAIR");
    unsetenv("DS4_QWEN4_MOE_DOWN_ROUTED");
    unsetenv("DS4_QWEN4_MOE_MID_ROUTED");
    ds4_gpu_tensor_free(x); ds4_gpu_tensor_free(ids); ds4_gpu_tensor_free(lists);
    ds4_gpu_tensor_free(counts); ds4_gpu_tensor_free(mid); ds4_gpu_tensor_free(out);
    free(host_x); free(host_ids); free(ref_mid); free(ref_out); free(actual);
    return ok;
}

static int check_routed(const void *map, uint64_t bytes, const format *f, uint32_t T) {
    const uint32_t F = f->ff;
    const uint32_t OR = 256;
    const uint64_t mid_n = (uint64_t)T * STRIDE * F, out_n = (uint64_t)T * STRIDE * OR;
    ds4_gpu_tensor *x = ds4_gpu_tensor_alloc((uint64_t)T * D * sizeof(float));
    ds4_gpu_tensor *ids = ds4_gpu_tensor_alloc((uint64_t)T * S * sizeof(int32_t));
    ds4_gpu_tensor *lists = ds4_gpu_tensor_alloc((uint64_t)E * T * sizeof(int32_t));
    ds4_gpu_tensor *counts = ds4_gpu_tensor_alloc(E * sizeof(int32_t));
    ds4_gpu_tensor *mid = ds4_gpu_tensor_alloc(mid_n * sizeof(float));
    ds4_gpu_tensor *out = ds4_gpu_tensor_alloc(out_n * sizeof(float));
    float *host_x = malloc((uint64_t)T * D * sizeof(float));
    int32_t *host_ids = malloc((uint64_t)T * S * sizeof(int32_t));
    float *ref_mid = malloc(mid_n * sizeof(float)), *ref_out = malloc(out_n * sizeof(float));
    float *actual = malloc((out_n > mid_n ? out_n : mid_n) * sizeof(float));
    int ok = x && ids && lists && counts && mid && out && host_x && host_ids && ref_mid && ref_out && actual;
    if (!ok) goto done;
    for (uint64_t i = 0; i < (uint64_t)T * D; i++) host_x[i] = ((int)(random_u32() % 257) - 128) / 1024.0f;
    for (uint32_t t = 0; t < T; t++) {
        host_ids[t * S] = 0;
        host_ids[t * S + 1] = 1 + t % 3;
        host_ids[t * S + 2] = 4 + t % 3;
    }
    unsetenv("DS4_QWEN4_MOE_MM_NAX");
    ok = ds4_gpu_tensor_write(x, 0, host_x, (uint64_t)T * D * sizeof(float)) &&
         ds4_gpu_tensor_write(ids, 0, host_ids, (uint64_t)T * S * sizeof(int32_t)) &&
         ds4_gpu_core_moe_build_lists_tensor(lists, counts, ids, T, S, E, T);
    for (int run = 0; run < 4 && ok; run++) {
        const bool iq2 = f->type == 16u || f->type == 10u;
        ok = setenv("DS4_CORE_MOE_ROUTED_IQ2", (iq2 && run != 0) ? "1" : "0", 1) == 0 &&
             setenv("DS4_QWEN4_MOE_DOWN_ROUTED", run & 1 ? "1" : "0", 1) == 0 &&
             setenv("DS4_QWEN4_MOE_MID_ROUTED", run & 2 ? "1" : "0", 1) == 0 &&
             setenv("DS4_QWEN4_MOE_MID_PAIR", "0", 1) == 0;
        ok = ok && ds4_gpu_tensor_fill_f32(mid, NAN, mid_n) &&
             ds4_gpu_tensor_fill_f32(out, NAN, out_n) &&
             ds4_gpu_begin_commands() &&
             ds4_gpu_core_moe_mm_mid_tensor(mid, x, lists, counts, map, bytes, f->gate, f->up,
                                              f->type, E, T, S, STRIDE, D, F, T) &&
             ds4_gpu_core_moe_mm_down_tensor(out, mid, lists, counts, map, bytes, f->down,
                                               f->type, E, T, S, STRIDE, F, OR, T);
        if (!ds4_gpu_end_commands()) ok = 0;
        for (int stage = 0; stage < 2 && ok; stage++) {
            const uint64_t n = stage ? out_n : mid_n;
            const uint32_t width = stage ? OR : F;
            float *ref = stage ? ref_out : ref_mid;
            ok = ds4_gpu_tensor_read(stage ? out : mid, 0, actual, n * sizeof(float));
            for (uint64_t i = 0; i < n && ok; i++) {
                const bool live = (i / width) % STRIDE < S;
                if ((live && !isfinite(actual[i])) || (!live && !isnan(actual[i]))) ok = 0;
            }
            if (ok && run == 0) memcpy(ref, actual, n * sizeof(float));
            else if (ok && memcmp(ref, actual, n * sizeof(float)) != 0) ok = 0;
            if (!ok) fprintf(stderr, "Qwen MoE routed tiles mismatch type=%u T=%u down=%d gate/up=%d stage=%d\n",
                             f->type, T, run & 1, (run >> 1) & 1, stage);
        }
    }
    if (ok) printf("PASS Qwen MoE routed tiles type=%u T=%u: dev2's down and gate/up tiles exact against the engine's, padding intact\n", f->type, T);
done:
    unsetenv("DS4_CORE_MOE_ROUTED_IQ2");
    unsetenv("DS4_QWEN4_MOE_DOWN_ROUTED");
    unsetenv("DS4_QWEN4_MOE_MID_ROUTED");
    unsetenv("DS4_QWEN4_MOE_MID_PAIR");
    ds4_gpu_tensor_free(x); ds4_gpu_tensor_free(ids); ds4_gpu_tensor_free(lists);
    ds4_gpu_tensor_free(counts); ds4_gpu_tensor_free(mid); ds4_gpu_tensor_free(out);
    free(host_x); free(host_ids); free(ref_mid); free(ref_out); free(actual);
    return ok;
}

static int bench_nax_case(const char *label, uint32_t gtype, uint32_t gblk, uint32_t gval,
                          uint32_t dtype, uint32_t dblk, uint32_t dval,
                          uint32_t D_in, uint32_t F_mid, uint32_t O_out, uint32_t E_cnt, uint32_t S_top, uint32_t T_tok,
                          bool exact_hy4) {
    const uint64_t page = (uint64_t)sysconf(_SC_PAGESIZE);
    const uint64_t gu = (uint64_t)E_cnt * F_mid * ((D_in + gval - 1u) / gval) * gblk;
    const uint64_t dw = (uint64_t)E_cnt * O_out * ((F_mid + dval - 1u) / dval) * dblk;
    const uint64_t gate_off = 0, up_off = align_up(gu, page), down_off = align_up(up_off + gu, page);
    const uint64_t bytes = align_up(down_off + dw, page);
    void *map = NULL;
    if (posix_memalign(&map, page, bytes) != 0) return 0;
    memset(map, 0, bytes);
    format fg = {gtype, gblk, gval, F_mid, gate_off, up_off, down_off};
    format fd = {dtype, dblk, dval, F_mid, gate_off, up_off, down_off};
    fill((uint8_t *)map + gate_off, gu, &fg);
    fill((uint8_t *)map + up_off, gu, &fg);
    fill((uint8_t *)map + down_off, dw, &fd);
    int ok = ds4_gpu_set_model_map(map, bytes);
    const uint64_t pairs = (uint64_t)T_tok * S_top;
    ds4_gpu_tensor *x = ds4_gpu_tensor_alloc((uint64_t)T_tok * D_in * sizeof(float));
    ds4_gpu_tensor *ids = ds4_gpu_tensor_alloc(pairs * sizeof(int32_t));
    ds4_gpu_tensor *w = ds4_gpu_tensor_alloc(pairs * sizeof(float));
    ds4_gpu_tensor *lists = ds4_gpu_tensor_alloc((uint64_t)E_cnt * T_tok * sizeof(int32_t));
    ds4_gpu_tensor *counts = ds4_gpu_tensor_alloc(E_cnt * sizeof(int32_t));
    ds4_gpu_tensor *mid = ds4_gpu_tensor_alloc(pairs * F_mid * sizeof(float));
    ds4_gpu_tensor *out = ds4_gpu_tensor_alloc(exact_hy4 ? (uint64_t)T_tok * O_out * sizeof(int64_t)
                                                         : pairs * O_out * sizeof(float));
    float *hx = malloc((uint64_t)T_tok * D_in * sizeof(float));
    int32_t *hi = malloc(pairs * sizeof(int32_t));
    float *hw = malloc(pairs * sizeof(float));
    const uint64_t out_bytes = exact_hy4 ? (uint64_t)T_tok * O_out * sizeof(int64_t)
                                         : pairs * O_out * sizeof(float);
    uint8_t *ref = malloc(out_bytes), *got = malloc(out_bytes);
    const char *env = exact_hy4 ? "DS4_CORE_MOE_EXACT_NAXSG_DB" : "DS4_CORE_MOE_NAXSG_DB_IQ2";
    ok = ok && x && ids && w && lists && counts && mid && out && hx && hi && hw && ref && got;
    if (!ok) goto done;
    for (uint64_t i = 0; i < (uint64_t)T_tok * D_in; i++) hx[i] = ((int)(random_u32() % 257) - 128) / 1024.0f;
    for (uint32_t t = 0; t < T_tok; t++) {
        for (uint32_t s = 0; s < S_top; s++) {
            hi[t * S_top + s] = (int32_t)((t * 7u + s * 19u) % E_cnt);
            hw[t * S_top + s] = 1.0f / (float)S_top;
        }
    }
    ok = ds4_gpu_tensor_write(x, 0, hx, (uint64_t)T_tok * D_in * sizeof(float)) &&
         ds4_gpu_tensor_write(ids, 0, hi, pairs * sizeof(int32_t)) &&
         ds4_gpu_tensor_write(w, 0, hw, pairs * sizeof(float)) &&
         ds4_gpu_core_moe_build_lists_tensor(lists, counts, ids, T_tok, S_top, E_cnt, T_tok);
    setenv("DS4_QWEN4_MOE_DOWN_ROUTED", "0", 1);
    setenv("DS4_QWEN4_MOE_MID_ROUTED", "0", 1);
    double sum_ms[2] = {0.0, 0.0};
    for (int mode = 0; mode < 2 && ok; mode++) {
        setenv(env, mode ? "1" : "0", 1);
        if (exact_hy4) {
            memset(mode ? got : ref, mode ? 0xA5 : 0x5A, out_bytes);
            ok = ds4_gpu_tensor_write(out, 0, mode ? got : ref, out_bytes);
        } else {
            ok = ds4_gpu_tensor_fill_f32(mid, NAN, pairs * F_mid) &&
                 ds4_gpu_tensor_fill_f32(out, NAN, pairs * O_out);
        }
        ok = ok && ds4_gpu_begin_commands();
        if (exact_hy4) {
            ok = ok && ds4_gpu_core_moe_mm_exact_tensor(out, map, bytes, gate_off, up_off, down_off,
                                                        gtype, dtype, D_in, F_mid, O_out, ids, w, E_cnt, S_top,
                                                        10.0f, x, T_tok, DS4_GPU_MOE_SUM_I64);
        } else {
            ok = ok && ds4_gpu_core_moe_mm_mid_tensor(mid, x, lists, counts, map, bytes, gate_off, up_off,
                                                      gtype, E_cnt, T_tok, S_top, S_top, D_in, F_mid, T_tok) &&
                       ds4_gpu_core_moe_mm_down_tensor(out, mid, lists, counts, map, bytes, down_off,
                                                       dtype, E_cnt, T_tok, S_top, S_top, F_mid, O_out, T_tok);
        }
        ok = ds4_gpu_end_commands() && ok && ds4_gpu_tensor_read(out, 0, mode ? got : ref, out_bytes);
    }
    if (ok && !exact_hy4) {
        const float *rf = (const float *)ref, *gf = (const float *)got;
        for (uint64_t i = 0; i < pairs * O_out; i++) {
            if (!isfinite(rf[i]) || !isfinite(gf[i])) {
                fprintf(stderr, "FAIL bench_nax %s nonfinite at %llu\n", label, (unsigned long long)i);
                ok = 0;
                break;
            }
        }
    }
    if (ok && memcmp(ref, got, out_bytes) != 0) {
        fprintf(stderr, "FAIL bench_nax %s exact mismatch\n", label);
        ok = 0;
    }
    const int order[4] = {0, 1, 1, 0};
    for (int r = 0; r < 4 && ok; r++) {
        const int mode = order[r];
        setenv(env, mode ? "1" : "0", 1);
        for (int wup = 0; wup < 2 && ok; wup++) {
            ok = ds4_gpu_begin_commands();
            if (exact_hy4) {
                ok = ok && ds4_gpu_core_moe_mm_exact_tensor(out, map, bytes, gate_off, up_off, down_off,
                                                            gtype, dtype, D_in, F_mid, O_out, ids, w, E_cnt, S_top,
                                                            10.0f, x, T_tok, DS4_GPU_MOE_SUM_I64);
            } else {
                ok = ok && ds4_gpu_core_moe_mm_mid_tensor(mid, x, lists, counts, map, bytes, gate_off, up_off,
                                                          gtype, E_cnt, T_tok, S_top, S_top, D_in, F_mid, T_tok) &&
                           ds4_gpu_core_moe_mm_down_tensor(out, mid, lists, counts, map, bytes, down_off,
                                                           dtype, E_cnt, T_tok, S_top, S_top, F_mid, O_out, T_tok);
            }
            ok = ds4_gpu_end_commands() && ok;
        }
        const double t0 = now_ms();
        for (int it = 0; it < 5 && ok; it++) {
            ok = ds4_gpu_begin_commands();
            if (exact_hy4) {
                ok = ok && ds4_gpu_core_moe_mm_exact_tensor(out, map, bytes, gate_off, up_off, down_off,
                                                            gtype, dtype, D_in, F_mid, O_out, ids, w, E_cnt, S_top,
                                                            10.0f, x, T_tok, DS4_GPU_MOE_SUM_I64);
            } else {
                ok = ok && ds4_gpu_core_moe_mm_mid_tensor(mid, x, lists, counts, map, bytes, gate_off, up_off,
                                                          gtype, E_cnt, T_tok, S_top, S_top, D_in, F_mid, T_tok) &&
                           ds4_gpu_core_moe_mm_down_tensor(out, mid, lists, counts, map, bytes, down_off,
                                                           dtype, E_cnt, T_tok, S_top, S_top, F_mid, O_out, T_tok);
            }
            ok = ds4_gpu_end_commands() && ok;
        }
        sum_ms[mode] += (now_ms() - t0) / 5.0;
    }
    if (ok) {
        const double base_ms = sum_ms[0] * 0.5, opt_ms = sum_ms[1] * 0.5;
        printf("BENCH_NAX %-16s T=%u E=%u D=%u F=%u O=%u base=%.3f ms opt=%.3f ms speedup=%.3fx exact=PASS\n",
               label, T_tok, E_cnt, D_in, F_mid, O_out, base_ms, opt_ms, base_ms / opt_ms);
    }
done:
    unsetenv(env);
    unsetenv("DS4_QWEN4_MOE_DOWN_ROUTED");
    unsetenv("DS4_QWEN4_MOE_MID_ROUTED");
    ds4_gpu_tensor_free(x); ds4_gpu_tensor_free(ids); ds4_gpu_tensor_free(w);
    ds4_gpu_tensor_free(lists); ds4_gpu_tensor_free(counts);
    ds4_gpu_tensor_free(mid); ds4_gpu_tensor_free(out);
    free(hx); free(hi); free(hw); free(ref); free(got); free(map);
    return ok;
}

int main(int argc, char **argv) {
    bool bench_nax = false;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--bench-nax") == 0) bench_nax = true;
    }
    if (bench_nax) {
        int ok = ds4_gpu_init();
        if (ok && ds4_gpu_device_is_m5_apple_silicon()) {
            ok = ok && bench_nax_case("v41_iq2_q2k", 16, 66, 256, 10, 84, 256, 5120, 2304, 5120, 64, 6, 512, false);
            ok = ok && bench_nax_case("muse_iq2_iq2", 16, 66, 256, 16, 66, 256, 4096, 1536, 4096, 64, 8, 512, false);
        }
        ds4_gpu_cleanup();
        return ok ? 0 : 1;
    }
    format formats[] = {{12,144,256,256,0,0,0}, {16,66,256,256,0,0,0}, {10,84,256,640,0,0,0},
                        {8,34,32,256,0,0,0}, {39,17,32,256,0,0,0}, {2,18,32,256,0,0,0},
                        {10,84,256,256,0,0,0}};
    const uint32_t sizes[] = {8, 9, 16, 17, 24, 31, 32, 33, 48, 63, 64, 65, 95, 96, 97, 127, 128, 129, 257, 8191, 8192, 8193};
    const uint64_t page = (uint64_t)sysconf(_SC_PAGESIZE);
    uint64_t bytes = 0;
    for (unsigned i = 0; i < sizeof(formats) / sizeof(*formats); i++) {
        format *f = &formats[i];
        const uint64_t gu = (uint64_t)E * f->ff * (D / f->values) * f->block;
        const uint64_t dw = (uint64_t)E * O * ((f->ff + f->values - 1u) / f->values) * f->block;
        f->gate = bytes; f->up = align_up(bytes + gu, page);
        f->down = align_up(f->up + gu, page); bytes = align_up(f->down + dw, page);
    }
    void *map = NULL;
    if (posix_memalign(&map, page, bytes) != 0) return 1;
    memset(map, 0, bytes);
    for (unsigned i = 0; i < sizeof(formats) / sizeof(*formats); i++) {
        const format *f = &formats[i];
        const uint64_t gu = (uint64_t)E * f->ff * (D / f->values) * f->block;
        fill((uint8_t *)map + f->gate, gu, f); fill((uint8_t *)map + f->up, gu, f);
        fill((uint8_t *)map + f->down, (uint64_t)E * O * ((f->ff + f->values - 1u) / f->values) * f->block, f);
    }
    int ok = ds4_gpu_init() && ds4_gpu_set_model_map(map, bytes);
    for (unsigned n = 0; n < sizeof(sizes) / sizeof(*sizes) && ok; n++)
        for (unsigned f = 0; f < sizeof(formats) / sizeof(*formats) && ok; f++)
            ok = check(map, bytes, &formats[f], sizes[n]);
    if (ok && ds4_gpu_device_is_m5_apple_silicon()) {
        const uint32_t nax_sizes[] = {1, 2, 3, 5, 8, 31, 63, 64, 65, 127, 128, 129, 257, 1000, 4096, 8193};
        const unsigned nax_fmts[] = {0, 1, 2, 4};
        for (unsigned n = 0; n < sizeof(nax_sizes) / sizeof(*nax_sizes) && ok; n++)
            for (unsigned fi = 0; fi < sizeof(nax_fmts) / sizeof(*nax_fmts) && ok; fi++)
                ok = check_nax(map, bytes, &formats[nax_fmts[fi]], nax_sizes[n]);
        for (unsigned n = 0; n < sizeof(nax_sizes) / sizeof(*nax_sizes) && ok; n++)
            ok = check_routed(map, bytes, &formats[0], nax_sizes[n]);
        for (unsigned n = 0; n < sizeof(nax_sizes) / sizeof(*nax_sizes) && ok; n++)
            ok = check_routed(map, bytes, &formats[1], nax_sizes[n]);
        for (unsigned n = 0; n < sizeof(nax_sizes) / sizeof(*nax_sizes) && ok; n++)
            ok = check_routed(map, bytes, &formats[4], nax_sizes[n]);
        for (unsigned n = 0; n < sizeof(nax_sizes) / sizeof(*nax_sizes) && ok; n++)
            ok = check_routed(map, bytes, &formats[6], nax_sizes[n]);
    }
    ds4_gpu_cleanup(); free(map);
    return ok ? 0 : 1;
}

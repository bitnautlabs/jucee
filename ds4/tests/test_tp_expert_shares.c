#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#include "ds4.h"
#include "ds4_gpu.h"
#include "ds4_gpu_tp.h"

bool ds4_log_is_tty(FILE *fp) { (void)fp; return false; }

enum { N_EXPERT = 288, TOPK = 8, IN = 4096, MID = 2048, OUT = 4096, Q4K = 12 };
enum { DS_EXPERT = 256, DS_TOPK = 6, DS_D = 4096, DS_H = 2048, MXFP4 = 39 };
typedef struct { uint8_t e, qs[16]; } mxfp4_block;

static uint8_t *g_map;
static uint64_t g_map_bytes, g_gate_off, g_up_off, g_down_off;
static const uint64_t g_gate_row = (IN / 256) * 144, g_down_row = (MID / 256) * 144;
static int g_failures;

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

static batch make_batch(uint32_t T) {
    batch b = { .T = T };
    float *x = malloc((size_t)T * IN * 4);
    int32_t *sel = malloc((size_t)T * TOPK * 4);
    float *w = malloc((size_t)T * TOPK * 4);
    for (uint64_t i = 0; i < (uint64_t)T * IN; i++) x[i] = (float)((int)(i * 2654435761u % 2001) - 1000) * 1e-3f;
    for (uint32_t t = 0; t < T; t++) {
        const int32_t fixed[4] = { 95, 96, 143, 144 };
        for (uint32_t k = 0; k < TOPK; k++) {
            sel[t * TOPK + k] = k < 4 ? fixed[k]
                : (int32_t)((t * 131u + k * 37u + 7u) % N_EXPERT);
            w[t * TOPK + k] = 0.05f + 0.02f * (float)k + 0.001f * (float)(t % 17u);
        }
        for (uint32_t k = 4; k < TOPK; k++)
            for (uint32_t j = 0; j < k; j++)
                if (sel[t * TOPK + k] == sel[t * TOPK + j]) {
                    sel[t * TOPK + k] = (sel[t * TOPK + k] + 11) % N_EXPERT;
                    j = (uint32_t)-1;
                }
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

static void free_batch(batch *b) {
    ds4_gpu_tensor_free(b->x); ds4_gpu_tensor_free(b->sel); ds4_gpu_tensor_free(b->w);
    ds4_gpu_tensor_free(b->out); ds4_gpu_tensor_free(b->mid);
}

static float *run(batch *b, uint32_t rank, uint32_t world) {
    const uint64_t gate_exp = g_gate_row * MID, down_exp = g_down_row * OUT;
    if (world > 1u && !ds4_gpu_tp_init(rank, world, NULL, 0, 0, 0, NULL, NULL)) return NULL;
    const float clamp = 10.0f;
    int ok = b->T == 1u
        ? ds4_gpu_core_moe_pair_one_tensor(
              b->out, b->mid, g_map, g_map_bytes, g_gate_off, g_up_off, g_down_off, Q4K, Q4K, Q4K,
              gate_exp, g_gate_row, gate_exp, g_gate_row, down_exp, g_down_row,
              IN, MID, OUT, b->sel, b->w, N_EXPERT, TOPK, clamp, 5, b->x, true)
        : ds4_gpu_core_moe_pair_batch_tensor(
              b->out, b->mid, g_map, g_map_bytes, g_gate_off, g_up_off, g_down_off, Q4K, Q4K, Q4K,
              gate_exp, g_gate_row, gate_exp, g_gate_row, down_exp, g_down_row,
              IN, MID, OUT, b->sel, b->w, N_EXPERT, TOPK, clamp, 5, b->x, b->T, TOPK * MID,
              true, DS4_GPU_MOE_SUM_F32);
    if (world > 1u) ds4_gpu_tp_shutdown();
    if (!ok) return NULL;
    float *o = malloc((size_t)b->T * OUT * 4);
    ds4_gpu_tensor_read(b->out, 0, o, (uint64_t)b->T * OUT * 4);
    return o;
}

static void check(uint32_t T, const uint32_t *shares, const char *what) {
    batch b = make_batch(T);
    ds4_gpu_tp_set_expert_shares(NULL, 0);
    float *whole = run(&b, 0, 1);
    float *even0 = run(&b, 0, 2);
    ds4_gpu_tp_set_expert_shares(shares, shares ? 2u : 0u);
    float *p0 = run(&b, 0, 2), *p1 = run(&b, 1, 2);
    ds4_gpu_tp_set_expert_shares(NULL, 0);
    if (!whole || !even0 || !p0 || !p1) {
        fprintf(stderr, "FAIL %s: a call errored\n", what);
        g_failures++;
        goto done;
    }
    for (uint32_t t = 0; t < T; t++) {
        double mag = 0, err = 0;
        for (uint32_t d = 0; d < OUT; d++) {
            const uint64_t i = (uint64_t)t * OUT + d;
            const double sum = (double)p0[i] + (double)p1[i];
            if (!isfinite(sum)) { err = INFINITY; break; }
            mag = fmax(mag, fabs(whole[i]));
            err = fmax(err, fabs(sum - whole[i]));
        }
        if (!(err <= 1e-3 * mag + 1e-6)) {
            fprintf(stderr, "FAIL %s: token %u, rank 0 + rank 1 is off the whole by %.4g "
                            "against magnitude %.4g\n", what, t, err, mag);
            g_failures++;
            break;
        }
    }
    if (shares) {
        bool moved = false;
        for (uint64_t i = 0; i < (uint64_t)T * OUT && !moved; i++) moved = p0[i] != even0[i];
        if (!moved) {
            fprintf(stderr, "FAIL %s: rank 0's partial is its even-split partial: the table "
                            "was not consulted\n", what);
            g_failures++;
        }
    }
done:
    free(whole); free(even0); free(p0); free(p1);
    free_batch(&b);
}

static uint8_t *g_ds_map;
static uint64_t g_ds_bytes, g_ds_tensor, g_ds_expert, g_ds_row, g_ds_down_row;

static void build_ds_map(void) {
    g_ds_row = DS_D / 32 * sizeof(mxfp4_block);
    g_ds_down_row = DS_H / 32 * sizeof(mxfp4_block);
    g_ds_expert = (uint64_t)DS_H * g_ds_row;
    g_ds_tensor = (uint64_t)DS_EXPERT * g_ds_expert;
    g_ds_bytes = 3 * g_ds_tensor;
    g_ds_map = mmap(NULL, g_ds_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (g_ds_map == MAP_FAILED) { perror("mmap"); exit(1); }
    uint32_t r = 1;
    for (mxfp4_block *b = (mxfp4_block *)g_ds_map;
         (uint8_t *)(b + 1) <= g_ds_map + g_ds_bytes; b++) {
        r ^= r << 13; r ^= r >> 17; r ^= r << 5;
        b->e = (uint8_t)(118 + r % 5);
        for (int k = 0; k < 16; k++) { r ^= r << 13; r ^= r >> 17; r ^= r << 5; b->qs[k] = (uint8_t)r; }
    }
}

static bool g_ds_via_batch;
static const uint32_t *g_ds_prefill_launch, *g_ds_prefill_plan, *g_ds_decode_plan;
static int g_ds_plan_taken;

static float *ds_run(uint32_t T, uint32_t rank, uint32_t world) {
    float *x = malloc((size_t)T * DS_D * 4), *o = NULL;
    int32_t *sel = malloc((size_t)T * DS_TOPK * 4);
    float *w = malloc((size_t)T * DS_TOPK * 4);
    for (uint64_t i = 0; i < (uint64_t)T * DS_D; i++) x[i] = (float)((int)(i * 2654435761u % 101) - 50) / 256.0f;
    for (uint32_t t = 0; t < T; t++) {
        const int32_t fixed[4] = { 84, 85, 127, 128 };
        for (uint32_t k = 0; k < DS_TOPK; k++) {
            sel[t * DS_TOPK + k] = k < 4 ? fixed[k] : (int32_t)(129 + (t * 7 + k * 19) % 120);
            w[t * DS_TOPK + k] = 1.0f / DS_TOPK + 0.01f * (float)k;
        }
    }
    ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc((uint64_t)T * DS_D * 4);
    ds4_gpu_tensor *it = ds4_gpu_tensor_alloc((uint64_t)T * DS_TOPK * 4);
    ds4_gpu_tensor *wt = ds4_gpu_tensor_alloc((uint64_t)T * DS_TOPK * 4);
    ds4_gpu_tensor *gate = ds4_gpu_tensor_alloc((uint64_t)T * DS_TOPK * DS_H * 4);
    ds4_gpu_tensor *up = ds4_gpu_tensor_alloc((uint64_t)T * DS_TOPK * DS_H * 4);
    ds4_gpu_tensor *mid = ds4_gpu_tensor_alloc((uint64_t)T * DS_TOPK * DS_H * 4);
    ds4_gpu_tensor *down = ds4_gpu_tensor_alloc((uint64_t)T * DS_TOPK * DS_D * 4);
    ds4_gpu_tensor *out = ds4_gpu_tensor_alloc((uint64_t)T * DS_D * 4);
    int ok = xt && it && wt && gate && up && mid && down && out &&
             ds4_gpu_tensor_write(xt, 0, x, (uint64_t)T * DS_D * 4) &&
             ds4_gpu_tensor_write(it, 0, sel, (uint64_t)T * DS_TOPK * 4) &&
             ds4_gpu_tensor_write(wt, 0, w, (uint64_t)T * DS_TOPK * 4);
    if (ok && world > 1u) ok = ds4_gpu_tp_init(rank, world, NULL, 0, 0, 0, NULL, NULL);
    if (ok && world > 1u && g_ds_prefill_launch) {
        ds4_gpu_tp_set_prefill_expert_shares(g_ds_prefill_launch, world);
        if (g_ds_decode_plan) {
            g_ds_plan_taken = ds4_gpu_tp_set_decode_expert_plan(g_ds_decode_plan, world);
        } else {
            g_ds_plan_taken = ds4_gpu_tp_set_prefill_expert_plan(g_ds_prefill_plan, world);
            ds4_gpu_tp_set_expert_phase(1);
        }
    }
    if (ok) {
        bool half_mid = false;
        ok = T == 1u && !g_ds_via_batch
            ? ds4_gpu_routed_moe_one_tensor(out, gate, up, mid, down, g_ds_map, g_ds_bytes,
                  0, g_ds_tensor, 2 * g_ds_tensor, MXFP4, MXFP4, g_ds_expert, g_ds_row,
                  g_ds_expert, g_ds_down_row, DS_D, DS_H, DS_D, it, wt, DS_EXPERT, DS_TOPK,
                  7.0f, xt, NULL, 0, true)
            : ds4_gpu_routed_moe_batch_tensor(out, gate, up, mid, down, g_ds_map, g_ds_bytes,
                  0, g_ds_tensor, 2 * g_ds_tensor, MXFP4, MXFP4, g_ds_expert, g_ds_row,
                  g_ds_expert, g_ds_down_row, DS_D, DS_H, DS_D, it, wt, DS_EXPERT, DS_TOPK,
                  7.0f, xt, 0, T, &half_mid, true);
        if (world > 1u) ds4_gpu_tp_shutdown();
        ds4_gpu_tp_set_expert_phase(0);
        ds4_gpu_tp_set_prefill_expert_shares(NULL, 0);
        ds4_gpu_tp_set_decode_expert_plan(NULL, 0);
    }
    if (ok) {
        o = malloc((size_t)T * DS_D * 4);
        ds4_gpu_tensor_read(out, 0, o, (uint64_t)T * DS_D * 4);
    }
    ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(it); ds4_gpu_tensor_free(wt);
    ds4_gpu_tensor_free(gate); ds4_gpu_tensor_free(up); ds4_gpu_tensor_free(mid);
    ds4_gpu_tensor_free(down); ds4_gpu_tensor_free(out);
    free(x); free(sel); free(w);
    return o;
}

static void ds_check(uint32_t T, const uint32_t *shares, const char *what) {
    ds4_gpu_tp_set_expert_shares(NULL, 0);
    float *whole = ds_run(T, 0, 1), *even0 = ds_run(T, 0, 2);
    ds4_gpu_tp_set_expert_shares(shares, shares ? 2u : 0u);
    float *p0 = ds_run(T, 0, 2), *p1 = ds_run(T, 1, 2);
    ds4_gpu_tp_set_expert_shares(NULL, 0);
    if (!whole || !even0 || !p0 || !p1) {
        fprintf(stderr, "FAIL %s: a call errored\n", what);
        g_failures++;
    } else {
        for (uint32_t t = 0; t < T; t++) {
            double mag = 0, err = 0;
            for (uint32_t d = 0; d < DS_D; d++) {
                const uint64_t i = (uint64_t)t * DS_D + d;
                const double sum = (double)p0[i] + (double)p1[i];
                if (!isfinite(sum)) { err = INFINITY; break; }
                mag = fmax(mag, fabs(whole[i]));
                err = fmax(err, fabs(sum - whole[i]));
            }
            if (!(err <= 1e-3 * mag + 1e-6)) {
                fprintf(stderr, "FAIL %s: token %u, rank 0 + rank 1 is off the whole by %.4g "
                                "against magnitude %.4g\n", what, t, err, mag);
                g_failures++;
                break;
            }
        }
        if (shares) {
            bool moved = false;
            for (uint64_t i = 0; i < (uint64_t)T * DS_D && !moved; i++) moved = p0[i] != even0[i];
            if (!moved) {
                fprintf(stderr, "FAIL %s: rank 0's partial is its even-split partial: the "
                                "table was not consulted\n", what);
                g_failures++;
            }
        }
    }
    free(whole); free(even0); free(p0); free(p1);
}

static bool ds_adds_up(uint32_t T, const float *p0, const float *p1, const float *whole, const char *what) {
    if (!p0 || !p1 || !whole) {
        fprintf(stderr, "FAIL %s: a call errored\n", what);
        g_failures++;
        return false;
    }
    for (uint32_t t = 0; t < T; t++) {
        double mag = 0, err = 0;
        for (uint32_t d = 0; d < DS_D; d++) {
            const uint64_t i = (uint64_t)t * DS_D + d;
            const double sum = (double)p0[i] + (double)p1[i];
            if (!isfinite(sum)) { err = INFINITY; break; }
            mag = fmax(mag, fabs(whole[i]));
            err = fmax(err, fabs(sum - whole[i]));
        }
        if (!(err <= 1e-3 * mag + 1e-6)) {
            fprintf(stderr, "FAIL %s: token %u, rank 0 + rank 1 is off the whole by %.4g "
                            "against magnitude %.4g\n", what, t, err, mag);
            g_failures++;
            return false;
        }
    }
    return true;
}

static void ds_plan_check(uint32_t T) {
    const uint32_t decode[2] = { 85, 171 }, launch[2] = { 101, 155 };
    const uint32_t inside[2][2] = { { 85, 171 }, { 93, 163 } };
    const uint32_t under[2] = { 84, 172 }, over[2] = { 102, 154 };
    ds4_gpu_tp_set_expert_shares(NULL, 0);
    float *whole = ds_run(T, 0, 1);
    ds4_gpu_tp_set_expert_shares(decode, 2);
    g_ds_prefill_launch = launch;
    g_ds_prefill_plan = NULL;
    float *launch0 = ds_run(T, 0, 2), *launch1 = ds_run(T, 1, 2);
    (void)ds_adds_up(T, launch0, launch1, whole, "DeepSeek prefill experts 101 + 155 inside windows 0+101 and 85+171");
    for (int i = 0; i < 2; i++) {
        char what[112];
        snprintf(what, sizeof(what), "DeepSeek prefill experts planned %u + %u inside the launch's windows",
                 inside[i][0], inside[i][1]);
        g_ds_prefill_plan = inside[i];
        float *p0 = ds_run(T, 0, 2);
        const int taken0 = g_ds_plan_taken;
        float *p1 = ds_run(T, 1, 2);
        if (!taken0 || !g_ds_plan_taken) {
            fprintf(stderr, "FAIL %s: a rank refused a plan inside its window\n", what);
            g_failures++;
        } else if (ds_adds_up(T, p0, p1, whole, what) && i == 0 && launch0) {
            bool moved = false;
            for (uint64_t k = 0; k < (uint64_t)T * DS_D && !moved; k++) moved = p0[k] != launch0[k];
            if (!moved) {
                fprintf(stderr, "FAIL %s: rank 0's partial is the launch table's: the plan was not consulted\n", what);
                g_failures++;
            }
        }
        free(p0); free(p1);
    }
    g_ds_prefill_plan = under;
    float *u0 = ds_run(T, 0, 2);
    const int under0 = g_ds_plan_taken;
    float *u1 = ds_run(T, 1, 2);
    const int under1 = g_ds_plan_taken;
    g_ds_prefill_plan = over;
    float *o0 = ds_run(T, 0, 2);
    const int over0 = g_ds_plan_taken;
    float *o1 = ds_run(T, 1, 2);
    const int over1 = g_ds_plan_taken;
    if (!under0 || under1 || over0 || !over1) {
        fprintf(stderr, "FAIL DeepSeek prefill experts planned outside a window: 84 + 172 was %s on rank 1 and "
                        "102 + 154 was %s on rank 0, and the rank each leaves inside its window %s\n",
                under1 ? "taken" : "refused", over0 ? "taken" : "refused",
                under0 && over1 ? "took it" : "refused it");
        g_failures++;
    }
    g_ds_prefill_launch = g_ds_prefill_plan = NULL;
    ds4_gpu_tp_set_expert_shares(NULL, 0);
    free(whole); free(launch0); free(launch1); free(u0); free(u1); free(o0); free(o1);
}

static void ds_decode_plan_check(uint32_t T) {
    const uint32_t decode[2] = { 85, 171 }, prefill[2] = { 101, 155 };
    const uint32_t inside[2] = { 93, 163 }, under[2] = { 84, 172 }, over[2] = { 102, 154 };
    char what[112];
    snprintf(what, sizeof(what), "DeepSeek decode experts moved to 93 + 163 inside the launch's windows, %u row(s)", T);
    ds4_gpu_tp_set_expert_shares(NULL, 0);
    float *whole = ds_run(T, 0, 1);
    ds4_gpu_tp_set_expert_shares(decode, 2);
    float *launch0 = ds_run(T, 0, 2);
    g_ds_prefill_launch = prefill;
    g_ds_decode_plan = inside;
    float *p0 = ds_run(T, 0, 2);
    const int taken0 = g_ds_plan_taken;
    float *p1 = ds_run(T, 1, 2);
    if (!taken0 || !g_ds_plan_taken) {
        fprintf(stderr, "FAIL %s: a rank refused a table inside its window\n", what);
        g_failures++;
    } else if (ds_adds_up(T, p0, p1, whole, what) && launch0) {
        bool moved = false;
        for (uint64_t k = 0; k < (uint64_t)T * DS_D && !moved; k++) moved = p0[k] != launch0[k];
        if (!moved) {
            fprintf(stderr, "FAIL %s: rank 0's partial is the launch table's: the table was not consulted\n", what);
            g_failures++;
        }
    }
    g_ds_decode_plan = under;
    float *u0 = ds_run(T, 0, 2);
    const int under0 = g_ds_plan_taken;
    float *u1 = ds_run(T, 1, 2);
    const int under1 = g_ds_plan_taken;
    g_ds_decode_plan = over;
    float *o0 = ds_run(T, 0, 2);
    const int over0 = g_ds_plan_taken;
    float *o1 = ds_run(T, 1, 2);
    const int over1 = g_ds_plan_taken;
    if (!under0 || under1 || over0 || !over1) {
        fprintf(stderr, "FAIL DeepSeek decode experts moved outside a window: 84 + 172 was %s on rank 1 and "
                        "102 + 154 was %s on rank 0, and the rank each leaves inside its window %s\n",
                under1 ? "taken" : "refused", over0 ? "taken" : "refused",
                under0 && over1 ? "took it" : "refused it");
        g_failures++;
    }
    g_ds_prefill_launch = g_ds_decode_plan = NULL;
    ds4_gpu_tp_set_expert_shares(NULL, 0);
    free(whole); free(launch0); free(p0); free(p1); free(u0); free(u1); free(o0); free(o1);
}

int main(void) {
    build_map();
    setenv("DS4_TP_NO_KEEPALIVE", "1", 1);
    if (!ds4_gpu_init() || !ds4_gpu_set_model_map(g_map, g_map_bytes)) return 1;
    const uint32_t uneven[2] = { 96, 192 };
    const uint32_t rows[3] = { 1, 2, 300 };
    const char *names[3] = { "decode, 1 row", "MTP verify, 2 rows", "prefill, 300 rows" };
    for (int i = 0; i < 3; i++) {
        char what[96];
        snprintf(what, sizeof(what), "GLM %s, even split", names[i]);
        check(rows[i], NULL, what);
        snprintf(what, sizeof(what), "GLM %s, 96 + 192", names[i]);
        check(rows[i], uneven, what);
    }
    munmap(g_map, g_map_bytes);
    build_ds_map();
    if (!ds4_gpu_set_model_map(g_ds_map, g_ds_bytes)) return 1;
    setenv("DS4_TP_NO_KEEPALIVE", "1", 1);
    const uint32_t ds_uneven[2] = { 85, 171 };
    for (int i = 0; i < 3; i++) {
        char what[96];
        snprintf(what, sizeof(what), "DeepSeek %s, even split", names[i]);
        ds_check(rows[i], NULL, what);
        snprintf(what, sizeof(what), "DeepSeek %s, 85 + 171", names[i]);
        ds_check(rows[i], ds_uneven, what);
    }
    g_ds_via_batch = true;
    ds_check(1, NULL, "DeepSeek 1 row through the batched call, even split");
    ds_check(1, ds_uneven, "DeepSeek 1 row through the batched call, 85 + 171");
    g_ds_via_batch = false;
    ds_plan_check(300);
    ds_decode_plan_check(1);
    ds_decode_plan_check(2);
    if (g_failures) { fprintf(stderr, "%d failure(s)\n", g_failures); return 1; }
    printf("tensor-parallel expert shares: the ranks' partials add up to the whole, ok\n");
    return 0;
}

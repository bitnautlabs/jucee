#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "ds4.h"
#include "ds4_gpu.h"

bool ds4_log_is_tty(FILE *fp) { (void)fp; return false; }

#define ROLLBACK_ENV "DS4_METAL_DISABLE_GLM_ATTN_NAX"
enum { D = 512, CAP = 4096 };
static int g_failures;
static uint64_t g_rng = 0x853c49e6748fea9bull;
static float rnd(void) {
    g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17;
    return (float)((g_rng >> 40) & 0xffffffu) / 16777216.0f * 2.0f - 1.0f;
}

typedef struct {
    ds4_gpu_tensor *out, *q, *low, *kv, *rope, *sel;
    uint32_t T, H, n_sel;
    bool padded;
    int causal_pos0;
} setup;

static setup make(uint32_t T, uint32_t H, uint32_t n_sel, bool padded) {
    setup s = { .T = T, .H = H, .n_sel = n_sel, .padded = padded, .causal_pos0 = -1 };
    __fp16 *kv = malloc((size_t)CAP * D * sizeof(__fp16));
    for (uint64_t i = 0; i < (uint64_t)CAP * D; i++) kv[i] = (__fp16)(rnd() * 0.5f);
    float *low = malloc((size_t)T * H * D * sizeof(float));
    for (uint64_t i = 0; i < (uint64_t)T * H * D; i++) low[i] = rnd() * 2.0f;
    uint32_t *sel = malloc((size_t)T * n_sel * sizeof(uint32_t));
    for (uint64_t i = 0; i < (uint64_t)T * n_sel; i++) sel[i] = (uint32_t)((rnd() * 0.5f + 0.5f) * (CAP - 1));
    if (padded) {
        for (uint32_t t = 0; t < T; t++) {
            const uint32_t keep = 1u + (t * 97u) % n_sel;
            for (uint32_t i = keep; i < n_sel; i++) sel[(uint64_t)t * n_sel + i] = 0xffffffffu;
            if (keep > 2u) sel[(uint64_t)t * n_sel + keep / 2u] = CAP + 5u;
        }
    }
    s.kv = ds4_gpu_tensor_alloc((uint64_t)CAP * D * 2);
    s.rope = ds4_gpu_tensor_alloc(64);
    s.low = ds4_gpu_tensor_alloc((uint64_t)T * H * D * 4);
    s.q = ds4_gpu_tensor_alloc((uint64_t)T * H * D * 4);
    s.sel = ds4_gpu_tensor_alloc((uint64_t)T * n_sel * 4);
    s.out = ds4_gpu_tensor_alloc((uint64_t)T * H * D * 4);
    ds4_gpu_tensor_write(s.kv, 0, kv, (uint64_t)CAP * D * 2);
    ds4_gpu_tensor_write(s.low, 0, low, (uint64_t)T * H * D * 4);
    ds4_gpu_tensor_write(s.q, 0, low, (uint64_t)T * H * D * 4);
    ds4_gpu_tensor_write(s.sel, 0, sel, (uint64_t)T * n_sel * 4);
    free(kv); free(low); free(sel);
    return s;
}

static int run(setup *s) {
    if (s->causal_pos0 >= 0)
        return ds4_gpu_glm_attention_indexed_batch_lora_causal_tensor(
            s->out, s->q, s->low, s->kv, s->rope, s->T, (uint32_t)s->causal_pos0, s->n_sel, CAP, true,
            s->H, D, D, 0, 4096, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    if (s->padded)
        return ds4_gpu_glm_attention_indexed_batch_lora_tensor(
            s->out, s->q, s->low, s->kv, s->rope, s->sel, s->T, s->n_sel, CAP, true,
            s->H, D, D, 0, 4096, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    return ds4_gpu_glm_attention_indexed_batch_lora_valid_tensor(
        s->out, s->q, s->low, s->kv, s->rope, s->sel, s->T, s->n_sel, CAP, true,
        s->H, D, D, 0, 4096, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
}

static float *result(setup *s) {
    float *o = malloc((size_t)s->T * s->H * D * 4);
    ds4_gpu_tensor_read(s->out, 0, o, (uint64_t)s->T * s->H * D * 4);
    return o;
}

static void check_mode(uint32_t T, uint32_t H, uint32_t n_sel, bool padded, int causal_pos0,
                       bool expect_tensor, const char *what) {
    setup s = make(T, H, n_sel, padded);
    s.causal_pos0 = causal_pos0;
    setenv(ROLLBACK_ENV, "1", 1);
    if (!run(&s)) { fprintf(stderr, "FAIL %s: reference errored\n", what); g_failures++; return; }
    float *ref = result(&s);
    unsetenv(ROLLBACK_ENV);
    if (!run(&s)) { fprintf(stderr, "FAIL %s: tensor path errored\n", what); g_failures++; return; }
    float *got = result(&s);
    bool differs = false;
    for (uint64_t r = 0; r < (uint64_t)T * H; r++) {
        double mag = 0, err = 0;
        for (uint32_t d = 0; d < D; d++) {
            const float a = ref[r * D + d], g = got[r * D + d];
            if (!isfinite(g)) { err = INFINITY; break; }
            mag = fmax(mag, fabs(a));
            err = fmax(err, fabs((double)g - a));
            if (a != g) differs = true;
        }
        if (!(err <= 2e-3 * mag + 1e-6)) {
            fprintf(stderr, "FAIL %s: token %llu head %llu error %.3g against magnitude %.3g\n",
                    what, (unsigned long long)(r / H), (unsigned long long)(r % H), err, mag);
            g_failures++;
            break;
        }
    }
    if (expect_tensor && !differs) {
        fprintf(stderr, "FAIL %s: the tensor kernel did not run: bit for bit the simdgroup kernel\n", what);
        g_failures++;
    }
    free(ref); free(got);
}

static void check(uint32_t T, uint32_t H, uint32_t n_sel, bool padded, bool expect_tensor,
                  const char *what) {
    check_mode(T, H, n_sel, padded, -1, expect_tensor, what);
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    if (!ds4_gpu_init()) return 1;
    if (argc > 1 && strcmp(argv[1], "--bench") == 0) {
        setup c = make(512, 64, 2048, false);
        c.causal_pos0 = 1536;
        for (int m = 0; m < 2; m++) {
            if (m) unsetenv(ROLLBACK_ENV); else setenv(ROLLBACK_ENV, "1", 1);
            run(&c);
            ds4_gpu_begin_commands();
            const double t0 = now_s();
            for (int i = 0; i < 5; i++) run(&c);
            ds4_gpu_end_commands();
            printf("bench %-10s causal 512 tokens at 1536 x 64 heads: %8.2f ms\n",
                   m ? "tensor" : "simdgroup", (now_s() - t0) / 5 * 1e3);
        }
        setup s = make(512, 64, 2048, false);
        for (int m = 0; m < 2; m++) {
            if (m) unsetenv(ROLLBACK_ENV); else setenv(ROLLBACK_ENV, "1", 1);
            run(&s);
            ds4_gpu_begin_commands();
            const double t0 = now_s();
            for (int i = 0; i < 5; i++) run(&s);
            ds4_gpu_end_commands();
            printf("bench %-10s 512 tokens x 64 heads x 2048 keys: %8.2f ms\n",
                   m ? "tensor" : "simdgroup", (now_s() - t0) / 5 * 1e3);
        }
        return 0;
    }
    check(64, 64, 2048, false, true, "64 tokens, 64 heads, 2048 keys");
    check(8, 64, 300, false, true, "8 tokens, 300 keys (not a step multiple)");
    check(5, 32, 17, false, true, "5 tokens, 32 heads, 17 keys");
    check(6, 24, 256, false, false, "24 heads (simdgroup fallback)");
    check(32, 64, 2048, true, true, "32 tokens, padded selections, a row past the cache");
    check_mode(64, 64, 2048, false, 1000, true, "causal: 64 tokens at pos0 1000");
    check_mode(2, 64, 2048, false, 37, true, "causal: an MTP pair at pos0 37");
    check_mode(32, 64, 2048, false, 2016, true, "causal: a batch ending exactly at n_selected");
    if (g_failures) { fprintf(stderr, "%d failure(s)\n", g_failures); return 1; }
    printf("glm indexed attention on the tensor units: matches the simdgroup kernel, ok\n");
    return 0;
}

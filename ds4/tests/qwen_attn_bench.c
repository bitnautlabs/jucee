#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "ds4_gpu.h"

enum {
    Q_HEADS = 8,
    KV_HEADS = 2,
    DIM = 256,
};

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static uint16_t f32_to_f16(float x) {
    uint32_t b;
    memcpy(&b, &x, sizeof(b));
    uint32_t sign = (b >> 16) & 0x8000u;
    int32_t exp = (int32_t)((b >> 23) & 0xffu) - 127 + 15;
    uint32_t man = b & 0x7fffffu;
    if (exp >= 31) return (uint16_t)(sign | 0x7c00u);
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        man |= 0x800000u;
        int shift = 14 - exp;
        uint32_t half = man >> shift;
        if ((man >> (shift - 1)) & 1u) half++;
        return (uint16_t)(sign | half);
    }
    uint32_t half = (uint32_t)exp << 10 | (man >> 13);
    if ((man >> 12) & 1u) half++;
    return (uint16_t)(sign | half);
}

static float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t man = h & 0x3ffu;
    uint32_t bits;
    if (exp == 0u) {
        if (man == 0u) {
            bits = sign;
        } else {
            int shift = 0;
            while ((man & 0x400u) == 0u) { man <<= 1; shift++; }
            man &= 0x3ffu;
            bits = sign | (uint32_t)(127 - 15 - shift) << 23 | man << 13;
        }
    } else if (exp == 31u) {
        bits = sign | 0x7f800000u | man << 13;
    } else {
        bits = sign | (exp + 112u) << 23 | man << 13;
    }
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

int main(int argc, char **argv) {
    const uint32_t L = argc > 1 ? (uint32_t)atoi(argv[1]) : 31192u;
    const int iters = argc > 2 ? atoi(argv[2]) : 20;
    if (L == 0 || L > 65536u) { fprintf(stderr, "L out of range\n"); return 1; }
    const uint32_t cap = (L + 511u) & ~511u;

    const uint64_t q_n = (uint64_t)L * Q_HEADS * DIM;
    const uint64_t kv_n = (uint64_t)cap * KV_HEADS * DIM;
    fprintf(stderr, "budget: q+out %.0f MB, kv %.0f MB, total %.0f MB\n",
            q_n * 4.0 / 1048576.0 * 2.0, kv_n * 2.0 / 1048576.0 * 2.0,
            (q_n * 8.0 + kv_n * 4.0) / 1048576.0);
    if ((double)q_n * 8.0 + kv_n * 4.0 > 600.0 * 1048576.0) {
        fprintf(stderr, "budget exceeded, refusing\n");
        return 1;
    }

    float *q = malloc(q_n * sizeof(float));
    float *k_f32 = malloc((uint64_t)L * KV_HEADS * DIM * sizeof(float));
    float *v_f32 = malloc((uint64_t)L * KV_HEADS * DIM * sizeof(float));
    uint16_t *k16 = malloc(kv_n * sizeof(uint16_t));
    uint16_t *v16 = malloc(kv_n * sizeof(uint16_t));
    if (!q || !k_f32 || !v_f32 || !k16 || !v16) {
        fprintf(stderr, "host alloc failed\n"); return 1;
    }

    uint32_t s = 0x12345678u;
    for (uint64_t i = 0; i < q_n; i++) {
        s = s * 1664525u + 1013904223u;
        q[i] = ((int32_t)s >> 8) / 8388608.0f * 0.35f;
    }
    for (uint64_t i = 0; i < (uint64_t)L * KV_HEADS * DIM; i++) {
        s = s * 1664525u + 1013904223u;
        k_f32[i] = ((int32_t)s >> 8) / 8388608.0f * 0.35f;
        s = s * 1664525u + 1013904223u;
        v_f32[i] = ((int32_t)s >> 8) / 8388608.0f * 0.35f;
    }
    memset(k16, 0, kv_n * sizeof(uint16_t));
    memset(v16, 0, kv_n * sizeof(uint16_t));
    for (uint32_t t = 0; t < L; t++) {
        for (uint32_t h = 0; h < KV_HEADS; h++) {
            for (uint32_t d = 0; d < DIM; d++) {
                const float kv = k_f32[((uint64_t)t * KV_HEADS + h) * DIM + d];
                const float vv = v_f32[((uint64_t)t * KV_HEADS + h) * DIM + d];
                k16[((uint64_t)h * cap + t) * DIM + d] = f32_to_f16(kv);
                v16[((uint64_t)h * cap + t) * DIM + d] = f32_to_f16(vv);
            }
        }
    }

    ds4_gpu_tensor *tq = ds4_gpu_tensor_alloc(q_n * sizeof(float));
    ds4_gpu_tensor *tk = ds4_gpu_tensor_alloc(kv_n * sizeof(uint16_t));
    ds4_gpu_tensor *tv = ds4_gpu_tensor_alloc(kv_n * sizeof(uint16_t));
    ds4_gpu_tensor *to = ds4_gpu_tensor_alloc(q_n * sizeof(float));
    if (!tq || !tk || !tv || !to) { fprintf(stderr, "gpu alloc failed\n"); return 1; }
    if (!ds4_gpu_tensor_write(tq, 0, q, q_n * sizeof(float)) ||
        !ds4_gpu_tensor_write(tk, 0, k16, kv_n * sizeof(uint16_t)) ||
        !ds4_gpu_tensor_write(tv, 0, v16, kv_n * sizeof(uint16_t))) {
        fprintf(stderr, "gpu write failed\n"); return 1;
    }

    const double macs = (double)Q_HEADS * (double)L * (double)L / 2.0 *
                        (double)DIM * 2.0 * 2.0;

    uint32_t Lchk = L < 2048u ? L : 2048u;
    { const char *ce = getenv("DS4_BENCH_CHKLEN"); if (ce) Lchk = (uint32_t)atoi(ce); }
    if (!ds4_gpu_qwen35_attention(to, tq, tk, tv, 0, Lchk, Lchk, cap,
                                   Q_HEADS, KV_HEADS, DIM)) {
        fprintf(stderr, "attention launch failed\n"); return 1;
    }
    if (getenv("DS4_BENCH_SKIPCHK")) goto timing;
    float *out = malloc((uint64_t)Lchk * Q_HEADS * DIM * sizeof(float));
    if (!out || !ds4_gpu_tensor_read(to, 0, out,
                                      (uint64_t)Lchk * Q_HEADS * DIM * sizeof(float))) {
        fprintf(stderr, "out read failed\n"); return 1;
    }
    float worst = 0.0f;
    uint64_t worst_at = 0;
    const float scale = 1.0f / sqrtf((float)DIM);
    const uint32_t ref_rows[] = { 0, 3, 127, 999, 2047, Lchk - 1 };
    for (int rr = 0; rr < 6; rr++) {
        const uint32_t t = ref_rows[rr];
        if (t >= Lchk) continue;
        for (uint32_t h = 0; h < Q_HEADS; h++) {
            const float *qq = q + ((uint64_t)t * Q_HEADS + h) * DIM;
            const uint32_t kvh = h / (Q_HEADS / KV_HEADS);
            float max_l = -INFINITY;
            float *logits = malloc((t + 1) * sizeof(float));
            for (uint32_t kt = 0; kt <= t; kt++) {
                const uint16_t *krow = k16 + ((uint64_t)kvh * cap + kt) * DIM;
                float dot = 0.0f;
                for (uint32_t d = 0; d < DIM; d++)
                    dot += qq[d] * f16_to_f32(krow[d]);
                logits[kt] = dot * scale;
                if (logits[kt] > max_l) max_l = logits[kt];
            }
            float denom = 0.0f;
            for (uint32_t kt = 0; kt <= t; kt++)
                denom += expf(logits[kt] - max_l);
            float *p = malloc((t + 1) * sizeof(float));
            for (uint32_t kt = 0; kt <= t; kt++)
                p[kt] = expf(logits[kt] - max_l) / denom;
            for (uint32_t d = 0; d < DIM; d++) {
                float sum = 0.0f;
                for (uint32_t kt = 0; kt <= t; kt++) {
                    const uint16_t *vrow = v16 + ((uint64_t)kvh * cap + kt) * DIM;
                    sum += p[kt] * f16_to_f32(vrow[d]);
                }
                const float got = out[((uint64_t)t * Q_HEADS + h) * DIM + d];
                const float err = fabsf(got - sum);
                if (!isfinite(got) || err > 1.5e-3f) {
                    fprintf(stderr,
                            "MISMATCH t=%u h=%u d=%u got %.7g ref %.7g err %.3g\n",
                            t, h, d, got, sum, err);
                    return 1;
                }
                if (err > worst) { worst = err; worst_at = (uint64_t)t * Q_HEADS * DIM + h * DIM + d; }
            }
            free(p);
            free(logits);
        }
    }
    fprintf(stderr, "correctness (Lchk=%u, 4 rows): max_abs=%.3g at %llu\n",
            Lchk, worst, (unsigned long long)worst_at);

timing:
    const uint32_t NQ = 512u;
    double cbest = 1e30, csum = 0.0;
    int cshots = 0;
    for (int i = 0; i < iters; i++) {
        const uint64_t t0 = now_ns();
        int ok = 1;
        for (uint32_t c = 0; c < L && ok; c += NQ) {
            const uint32_t nq = c + NQ <= L ? NQ : L - c;
            ok = ds4_gpu_qwen35_attention(to, tq, tk, tv, c, nq, c + nq, cap,
                               Q_HEADS, KV_HEADS, DIM);
        }
        if (!ok) { fprintf(stderr, "chunk launch failed iter %d\n", i); return 1; }
        const double dt = (now_ns() - t0) * 1e-9;
        if (dt < cbest) cbest = dt;
        csum += dt;
        cshots++;
    }
    fprintf(stderr, "L=%u chunked iters=%d best=%.4fs avg=%.4fs  %.1f TF/s\n",
            L, cshots, cbest, csum / cshots, macs / cbest / 1e12);

    if (getenv("DS4_BENCH_DET")) {
        const uint64_t obytes = (uint64_t)L * Q_HEADS * DIM * sizeof(float);
        float *o1 = malloc(obytes), *o2 = malloc(obytes);
        if (!o1 || !o2) { fprintf(stderr, "det alloc failed\n"); return 1; }
        if (!ds4_gpu_qwen35_attention(to, tq, tk, tv, 0, L, L, cap,
                                   Q_HEADS, KV_HEADS, DIM) ||
            !ds4_gpu_tensor_read(to, 0, o1, obytes)) { fprintf(stderr, "det run1 failed\n"); return 1; }
        if (!ds4_gpu_qwen35_attention(to, tq, tk, tv, 0, L, L, cap,
                                   Q_HEADS, KV_HEADS, DIM) ||
            !ds4_gpu_tensor_read(to, 0, o2, obytes)) { fprintf(stderr, "det run2 failed\n"); return 1; }
        uint64_t ndiff = 0, first = UINT64_MAX;
        for (uint64_t i = 0; i < obytes / 4; i++) {
            if (memcmp(&o1[i], &o2[i], 4) != 0) { ndiff++; if (first == UINT64_MAX) first = i; }
        }
        fprintf(stderr, "DET L=%u fused=%s ndiff=%llu/%llu first=%llu (tok=%llu head=%llu d=%llu) o1=%g o2=%g\n",
                L, getenv("DS4_QWEN35_ATTN_FUSED") ?: "0",
                (unsigned long long)ndiff, (unsigned long long)(obytes/4),
                (unsigned long long)first,
                (unsigned long long)(first / (Q_HEADS*DIM)),
                (unsigned long long)((first / DIM) % Q_HEADS),
                (unsigned long long)(first % DIM),
                first == UINT64_MAX ? 0.0 : (double)o1[first],
                first == UINT64_MAX ? 0.0 : (double)o2[first]);
        free(o1); free(o2);
    }

    if (!ds4_gpu_qwen35_attention(to, tq, tk, tv, 0, L, L, cap,
                                   Q_HEADS, KV_HEADS, DIM)) {
        fprintf(stderr, "full attention launch failed\n"); return 1;
    }
    double best = 1e30, sum = 0.0;
    for (int i = 0; i < iters; i++) {
        const uint64_t t0 = now_ns();
        if (!ds4_gpu_qwen35_attention(to, tq, tk, tv, 0, L, L, cap,
                                   Q_HEADS, KV_HEADS, DIM)) {
            fprintf(stderr, "attention launch failed iter %d\n", i); return 1;
        }
        const double dt = (now_ns() - t0) * 1e-9;
        if (dt < best) best = dt;
        sum += dt;
    }
    fprintf(stderr, "L=%u cap=%u full iters=%d best=%.4fs avg=%.4fs  %.1f TF/s\n",
            L, cap, iters, best, sum / iters, macs / best / 1e12);
    return 0;
}

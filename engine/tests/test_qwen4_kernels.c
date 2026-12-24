#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/mman.h>

#include "ds4.h"
#include "ds4_gpu.h"
#ifdef __APPLE__
#include "models/qwen4/ds4_qwen4_gpu.h"
#endif

#define DS4_SPEC_WINDOW_TEST_MAX 16u

bool ds4_log_is_tty(FILE *fp) {
    (void)fp;
    return false;
}

static uint32_t g_rng = 0x9e3779b9u;

static float frand(void) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    return ((float)(g_rng & 0xffffffu) / 8388608.0f) - 1.0f;
}


static uint64_t hc_mix_partings;
static void require_ok(int ok, const char *what) {
    if (!ok) {
        fprintf(stderr, "%s failed\n", what);
        exit(1);
    }
}

typedef struct {
    int32_t id;
    float value;
} topk_ref_entry;

static bool topk_ref_isfinite(float v) {
    union { float f; uint32_t u; } bits = {v};
    return (bits.u & 0x7f800000u) != 0x7f800000u;
}

static float topk_ref_from_bits(uint32_t u) {
    union { float f; uint32_t u; } bits = {.u = u};
    return bits.f;
}

static int topk_ref_cmp(const void *ap, const void *bp) {
    const topk_ref_entry *a = ap;
    const topk_ref_entry *b = bp;
    if (a->value != b->value) return a->value > b->value ? -1 : 1;
    return (a->id > b->id) - (a->id < b->id);
}

static void check_close(const char *what, const float *got, const double *ref, uint64_t n, double tol) {
    double worst = 0.0, scale = 1e-6;
    uint64_t worst_i = 0;
    for (uint64_t i = 0; i < n; i++) {
        if (!isfinite(got[i])) {
            fprintf(stderr, "%s: non-finite value at %llu\n", what, (unsigned long long)i);
            exit(1);
        }
        const double d = fabs((double)got[i] - ref[i]);
        if (d > worst) { worst = d; worst_i = i; }
        if (fabs(ref[i]) > scale) scale = fabs(ref[i]);
    }
    if (worst > tol * scale) {
        fprintf(stderr, "%s: max|d| %.3e (rel %.3e) at %llu: got %.6f ref %.6f\n",
                what, worst, worst / scale, (unsigned long long)worst_i, got[worst_i], ref[worst_i]);
        exit(1);
    }
    printf("  %-44s ok  max|d|=%.2e (scale %.2e)\n", what, worst, scale);
}

static uint16_t f32_to_f16(float f) {
    union { float f; uint32_t u; } v = { f };
    const uint32_t sign = (v.u >> 16) & 0x8000u;
    int32_t exp = (int32_t)((v.u >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = v.u & 0x7fffffu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x800000u;
        const uint32_t shift = (uint32_t)(14 - exp);
        uint32_t half = mant >> shift;
        if ((mant >> (shift - 1)) & 1u) half++;
        return (uint16_t)(sign | half);
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7c00u);
    uint32_t half = sign | ((uint32_t)exp << 10) | (mant >> 13);
    if (mant & 0x1000u) half++;
    return (uint16_t)half;
}

static float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    union { uint32_t u; float f; } v;
    if (exp == 0) {
        if (mant == 0) { v.u = sign; return v.f; }
        exp = 127 - 15 + 1;
        while (!(mant & 0x400u)) { mant <<= 1; exp--; }
        mant &= 0x3ffu;
        v.u = sign | (exp << 23) | (mant << 13);
        return v.f;
    }
    if (exp == 31) { v.u = sign | 0x7f800000u | (mant << 13); return v.f; }
    v.u = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    return v.f;
}

static double sigmoid_d(double x) { return x >= 0 ? 1.0 / (1.0 + exp(-x)) : exp(x) / (1.0 + exp(x)); }
static double silu_d(double x) { return x * sigmoid_d(x); }
static double softplus_d(double x) { return x > 20.0 ? x : log1p(exp(x)); }

typedef struct {
    uint8_t *base;
    uint64_t size;
    uint64_t used;
} arena_t;

static uint64_t arena_alloc(arena_t *a, uint64_t bytes) {
    const uint64_t off = (a->used + 63u) & ~63ull;
    if (off + bytes > a->size) {
        fprintf(stderr, "arena exhausted\n");
        exit(1);
    }
    a->used = off + bytes;
    return off;
}

static uint64_t arena_f32(arena_t *a, uint64_t n, double **shadow, float lo, float hi) {
    const uint64_t off = arena_alloc(a, n * sizeof(float));
    float *w = (float *)(a->base + off);
    *shadow = malloc(n * sizeof(double));
    for (uint64_t i = 0; i < n; i++) {
        w[i] = lo + (hi - lo) * (0.5f * frand() + 0.5f);
        (*shadow)[i] = w[i];
    }
    return off;
}

static uint64_t arena_f16(arena_t *a, uint64_t n, double **shadow, float scale) {
    const uint64_t off = arena_alloc(a, n * sizeof(uint16_t));
    uint16_t *w = (uint16_t *)(a->base + off);
    *shadow = malloc(n * sizeof(double));
    for (uint64_t i = 0; i < n; i++) {
        w[i] = f32_to_f16(scale * frand());
        (*shadow)[i] = f16_to_f32(w[i]);
    }
    return off;
}

static uint64_t arena_bf16(arena_t *a, uint64_t n, double **shadow, float scale) {
    const uint64_t off = arena_alloc(a, n * sizeof(uint16_t));
    uint16_t *w = (uint16_t *)(a->base + off);
    *shadow = malloc(n * sizeof(double));
    for (uint64_t i = 0; i < n; i++) {
        const float v = scale * frand();
        uint32_t u;
        memcpy(&u, &v, 4);
        w[i] = (uint16_t)(u >> 16);
        const uint32_t back = (uint32_t)w[i] << 16;
        float r;
        memcpy(&r, &back, 4);
        (*shadow)[i] = r;
    }
    return off;
}

static uint64_t arena_q4_0(arena_t *a, uint64_t rows, uint64_t cols, double **shadow, float scale) {
    const uint64_t blocks = cols / 32;
    const uint64_t off = arena_alloc(a, rows * blocks * 18u);
    uint8_t *w = a->base + off;
    *shadow = malloc(rows * cols * sizeof(double));
    for (uint64_t r = 0; r < rows; r++) {
        for (uint64_t b = 0; b < blocks; b++) {
            float vals[32];
            float amax = 0.0f, maxv = 0.0f;
            for (int j = 0; j < 32; j++) {
                vals[j] = scale * frand();
                if (fabsf(vals[j]) > amax) { amax = fabsf(vals[j]); maxv = vals[j]; }
            }
            const float d = maxv / -8.0f;
            const uint16_t dh = f32_to_f16(d);
            const float dq = f16_to_f32(dh);
            const float id = dq ? 1.0f / dq : 0.0f;
            uint8_t *blk = w + (r * blocks + b) * 18u;
            memcpy(blk, &dh, 2);
            for (int j = 0; j < 16; j++) {
                int q0 = (int)(vals[j] * id + 8.5f), q1 = (int)(vals[j + 16] * id + 8.5f);
                if (q0 < 0) q0 = 0;
                if (q0 > 15) q0 = 15;
                if (q1 < 0) q1 = 0;
                if (q1 > 15) q1 = 15;
                blk[2 + j] = (uint8_t)(q0 | (q1 << 4));
                (*shadow)[r * cols + b * 32 + j] = dq * (q0 - 8);
                (*shadow)[r * cols + b * 32 + 16 + j] = dq * (q1 - 8);
            }
        }
    }
    return off;
}

static uint64_t arena_q4_K(arena_t *a, uint64_t rows, uint64_t cols, double **shadow, float scale) {
    const uint64_t blocks = cols / 256;
    const uint64_t off = arena_alloc(a, rows * blocks * 144u);
    uint8_t *w = a->base + off;
    *shadow = malloc(rows * cols * sizeof(double));
    for (uint64_t r = 0; r < rows; r++) {
        for (uint64_t b = 0; b < blocks; b++) {
            uint8_t *blk = w + (r * blocks + b) * 144u;
            const float d = scale / 63.0f / 15.0f, dmin = d;
            const uint16_t dh = f32_to_f16(d), mh = f32_to_f16(dmin);
            const float dq = f16_to_f32(dh), mq = f16_to_f32(mh);
            memcpy(blk, &dh, 2);
            memcpy(blk + 2, &mh, 2);
            uint8_t sc[8], mn[8];
            for (int g = 0; g < 8; g++) {
                sc[g] = (uint8_t)(1 + (int)(62.0f * (0.5f * frand() + 0.5f)));
                mn[g] = (uint8_t)((int)(63.0f * (0.5f * frand() + 0.5f)));
            }
            uint8_t *s = blk + 4;
            for (int g = 0; g < 4; g++) { s[g] = sc[g] & 63; s[g + 4] = mn[g] & 63; }
            for (int g = 4; g < 8; g++) {
                s[g + 4] = (uint8_t)((sc[g] & 0xF) | ((mn[g] & 0xF) << 4));
                s[g - 4] |= (uint8_t)((sc[g] >> 4) << 6);
                s[g] |= (uint8_t)((mn[g] >> 4) << 6);
            }
            memset(blk + 16, 0, 128);
            for (int g = 0; g < 8; g++) {
                for (int j = 0; j < 32; j++) {
                    const int q = (int)(15.0f * (0.5f * frand() + 0.5f));
                    blk[16 + (g >> 1) * 32 + j] |= (uint8_t)(q << ((g & 1) * 4));
                    (*shadow)[r * cols + b * 256 + g * 32 + j] = dq * sc[g] * q - mq * mn[g];
                }
            }
        }
    }
    return off;
}

static uint64_t arena_q4_K_dyadic(arena_t *a, uint64_t rows, uint64_t cols, double **shadow) {
    const uint64_t blocks = cols / 256;
    const uint64_t off = arena_alloc(a, rows * blocks * 144u);
    uint8_t *w = a->base + off;
    *shadow = malloc(rows * cols * sizeof(double));
    for (uint64_t r = 0; r < rows; r++) {
        for (uint64_t b = 0; b < blocks; b++) {
            uint8_t *blk = w + (r * blocks + b) * 144u;
            const uint16_t dh = f32_to_f16(ldexpf(1.0f, -9));
            const float dq = f16_to_f32(dh);
            memcpy(blk, &dh, 2);
            memcpy(blk + 2, &dh, 2);
            uint8_t sc[8] = {0};
            for (int g = 0; g < 8; g++) sc[g] = (uint8_t)(1 + (int)(31.0f * (0.5f * frand() + 0.5f)));
            uint8_t *s = blk + 4;
            memset(blk + 4, 0, 12);
            for (int g = 0; g < 4; g++) s[g] = sc[g] & 63;
            for (int g = 4; g < 8; g++) {
                s[g + 4] = (uint8_t)(sc[g] & 0xF);
                s[g - 4] |= (uint8_t)((sc[g] >> 4) << 6);
            }
            memset(blk + 16, 0, 128);
            for (int g = 0; g < 8; g++) {
                for (int j = 0; j < 32; j++) {
                    const int q = (int)(15.0f * (0.5f * frand() + 0.5f));
                    blk[16 + (g >> 1) * 32 + j] |= (uint8_t)(q << ((g & 1) * 4));
                    (*shadow)[r * cols + b * 256 + g * 32 + j] = (double)dq * sc[g] * q;
                }
            }
        }
    }
    return off;
}
static uint64_t arena_mxfp4(arena_t *a, uint64_t rows, uint64_t cols, double **shadow) {

    static const double values[16] = {0, .5, 1, 1.5, 2, 3, 4, 6, -0.0, -.5, -1, -1.5, -2, -3, -4, -6};
    const uint64_t blocks = cols / 32;
    const uint64_t off = arena_alloc(a, rows * blocks * 17u);
    *shadow = malloc(rows * cols * sizeof(double));
    for (uint64_t r = 0; r < rows; r++) {
        for (uint64_t b = 0; b < blocks; b++) {
            uint8_t *blk = a->base + off + (r * blocks + b) * 17u;
            blk[0] = (uint8_t)(118u + (r + b) % 4u);
            const double scale = ldexp(1.0, (int)blk[0] - 127);
            for (uint32_t i = 0; i < 16; i++) {
                const uint32_t lo = (uint32_t)(r + b * 3u + i) & 15u;
                const uint32_t hi = (uint32_t)(r * 7u + b + i * 3u) & 15u;
                blk[1 + i] = (uint8_t)(lo | (hi << 4));
                (*shadow)[r * cols + b * 32 + i] = scale * values[lo];
                (*shadow)[r * cols + b * 32 + i + 16] = scale * values[hi];
            }
        }
    }
    return off;
}

static const uint8_t ksigns_iq2xs[128] = {
      0, 129, 130,   3, 132,   5,   6, 135, 136,   9,  10, 139,  12, 141, 142,  15,
    144,  17,  18, 147,  20, 149, 150,  23,  24, 153, 154,  27, 156,  29,  30, 159,
    160,  33,  34, 163,  36, 165, 166,  39,  40, 169, 170,  43, 172,  45,  46, 175,
     48, 177, 178,  51, 180,  53,  54, 183, 184,  57,  58, 187,  60, 189, 190,  63,
    192,  65,  66, 195,  68, 197, 198,  71,  72, 201, 202,  75, 204,  77,  78, 207,
     80, 209, 210,  83, 212,  85,  86, 215, 216,  89,  90, 219,  92, 221, 222,  95,
     96, 225, 226,  99, 228, 101, 102, 231, 232, 105, 106, 235, 108, 237, 238, 111,
    240, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123, 252, 125, 126, 255,
};
static const uint64_t iq2xxs_grid[256] = {
    0x0808080808080808, 0x080808080808082b, 0x0808080808081919, 0x0808080808082b08,
    0x0808080808082b2b, 0x0808080808190819, 0x0808080808191908, 0x08080808082b0808,
    0x08080808082b082b, 0x08080808082b2b08, 0x08080808082b2b2b, 0x0808080819080819,
    0x0808080819081908, 0x0808080819190808, 0x0808080819192b08, 0x08080808192b0819,
    0x08080808192b1908, 0x080808082b080808, 0x080808082b08082b, 0x080808082b082b2b,
    0x080808082b2b082b, 0x0808081908080819, 0x0808081908081908, 0x0808081908190808,
    0x0808081908191919, 0x0808081919080808, 0x080808192b081908, 0x080808192b192b08,
    0x0808082b08080808, 0x0808082b0808082b, 0x0808082b082b082b, 0x0808082b2b08082b,
    0x0808190808080819, 0x0808190808081908, 0x0808190808190808, 0x08081908082b0819,
    0x08081908082b1908, 0x0808190819080808, 0x080819081908082b, 0x0808190819082b08,
    0x08081908192b0808, 0x080819082b080819, 0x080819082b081908, 0x080819082b190808,
    0x080819082b2b1908, 0x0808191908080808, 0x080819190808082b, 0x0808191908082b08,
    0x08081919082b0808, 0x080819191908192b, 0x08081919192b2b19, 0x080819192b080808,
    0x080819192b190819, 0x0808192b08082b19, 0x0808192b08190808, 0x0808192b19080808,
    0x0808192b2b081908, 0x0808192b2b2b1908, 0x08082b0808080808, 0x08082b0808081919,
    0x08082b0808082b08, 0x08082b0808191908, 0x08082b08082b2b08, 0x08082b0819080819,
    0x08082b0819081908, 0x08082b0819190808, 0x08082b081919082b, 0x08082b082b082b08,
    0x08082b1908081908, 0x08082b1919080808, 0x08082b2b0808082b, 0x08082b2b08191908,
    0x0819080808080819, 0x0819080808081908, 0x0819080808190808, 0x08190808082b0819,
    0x0819080819080808, 0x08190808192b0808, 0x081908082b081908, 0x081908082b190808,
    0x081908082b191919, 0x0819081908080808, 0x0819081908082b08, 0x08190819082b0808,
    0x0819081919190808, 0x0819081919192b2b, 0x081908192b080808, 0x0819082b082b1908,
    0x0819082b19081919, 0x0819190808080808, 0x0819190808082b08, 0x08191908082b0808,
    0x08191908082b1919, 0x0819190819082b19, 0x081919082b080808, 0x0819191908192b08,
    0x08191919192b082b, 0x0819192b08080808, 0x0819192b0819192b, 0x08192b0808080819,
    0x08192b0808081908, 0x08192b0808190808, 0x08192b0819080808, 0x08192b082b080819,
    0x08192b1908080808, 0x08192b1908081919, 0x08192b192b2b0808, 0x08192b2b19190819,
    0x082b080808080808, 0x082b08080808082b, 0x082b080808082b2b, 0x082b080819081908,
    0x082b0808192b0819, 0x082b08082b080808, 0x082b08082b08082b, 0x082b0819082b2b19,
    0x082b081919082b08, 0x082b082b08080808, 0x082b082b0808082b, 0x082b190808080819,
    0x082b190808081908, 0x082b190808190808, 0x082b190819080808, 0x082b19081919192b,
    0x082b191908080808, 0x082b191919080819, 0x082b1919192b1908, 0x082b192b2b190808,
    0x082b2b0808082b08, 0x082b2b08082b0808, 0x082b2b082b191908, 0x082b2b2b19081908,
    0x1908080808080819, 0x1908080808081908, 0x1908080808190808, 0x1908080808192b08,
    0x19080808082b0819, 0x19080808082b1908, 0x1908080819080808, 0x1908080819082b08,
    0x190808081919192b, 0x19080808192b0808, 0x190808082b080819, 0x190808082b081908,
    0x190808082b190808, 0x1908081908080808, 0x19080819082b0808, 0x19080819192b0819,
    0x190808192b080808, 0x190808192b081919, 0x1908082b08080819, 0x1908082b08190808,
    0x1908082b19082b08, 0x1908082b1919192b, 0x1908082b192b2b08, 0x1908190808080808,
    0x1908190808082b08, 0x19081908082b0808, 0x190819082b080808, 0x190819082b192b19,
    0x190819190819082b, 0x19081919082b1908, 0x1908192b08080808, 0x19082b0808080819,
    0x19082b0808081908, 0x19082b0808190808, 0x19082b0819080808, 0x19082b0819081919,
    0x19082b1908080808, 0x19082b1919192b08, 0x19082b19192b0819, 0x19082b192b08082b,
    0x19082b2b19081919, 0x19082b2b2b190808, 0x1919080808080808, 0x1919080808082b08,
    0x1919080808190819, 0x1919080808192b19, 0x19190808082b0808, 0x191908082b080808,
    0x191908082b082b08, 0x1919081908081908, 0x191908191908082b, 0x191908192b2b1908,
    0x1919082b2b190819, 0x191919082b190808, 0x191919082b19082b, 0x1919191908082b2b,
    0x1919192b08080819, 0x1919192b19191908, 0x19192b0808080808, 0x19192b0808190819,
    0x19192b0808192b19, 0x19192b08192b1908, 0x19192b1919080808, 0x19192b2b08082b08,
    0x192b080808081908, 0x192b080808190808, 0x192b080819080808, 0x192b0808192b2b08,
    0x192b081908080808, 0x192b081919191919, 0x192b082b08192b08, 0x192b082b192b0808,
    0x192b190808080808, 0x192b190808081919, 0x192b191908190808, 0x192b19190819082b,
    0x192b19192b081908, 0x192b2b081908082b, 0x2b08080808080808, 0x2b0808080808082b,
    0x2b08080808082b2b, 0x2b08080819080819, 0x2b0808082b08082b, 0x2b08081908081908,
    0x2b08081908192b08, 0x2b08081919080808, 0x2b08082b08190819, 0x2b08190808080819,
    0x2b08190808081908, 0x2b08190808190808, 0x2b08190808191919, 0x2b08190819080808,
    0x2b081908192b0808, 0x2b08191908080808, 0x2b0819191908192b, 0x2b0819192b191908,
    0x2b08192b08082b19, 0x2b08192b19080808, 0x2b08192b192b0808, 0x2b082b080808082b,
    0x2b082b1908081908, 0x2b082b2b08190819, 0x2b19080808081908, 0x2b19080808190808,
    0x2b190808082b1908, 0x2b19080819080808, 0x2b1908082b2b0819, 0x2b1908190819192b,
    0x2b1908192b080808, 0x2b19082b19081919, 0x2b19190808080808, 0x2b191908082b082b,
    0x2b19190819081908, 0x2b19191919190819, 0x2b192b082b080819, 0x2b192b19082b0808,
    0x2b2b08080808082b, 0x2b2b080819190808, 0x2b2b08082b081919, 0x2b2b081908082b19,
    0x2b2b082b08080808, 0x2b2b190808192b08, 0x2b2b2b0819190808, 0x2b2b2b1908081908,
};

static void dump_quant(const char *type, const uint8_t *raw, uint64_t raw_bytes, const double *shadow, uint64_t n) {
    const char *dir = getenv("QWEN4_DUMP_QUANT");
    if (!dir) return;
    char path[512];
    snprintf(path, sizeof(path), "%s/%s.bin", dir, type);
    FILE *f = fopen(path, "wb");
    if (f) { fwrite(raw, 1, raw_bytes, f); fclose(f); }
    snprintf(path, sizeof(path), "%s/%s.shadow", dir, type);
    f = fopen(path, "wb");
    if (f) { fwrite(shadow, sizeof(double), n, f); fclose(f); }
}

static uint64_t arena_q2_K(arena_t *a, uint64_t rows, uint64_t cols, double **shadow, float scale) {
    const uint64_t blocks = cols / 256;
    const uint64_t off = arena_alloc(a, rows * blocks * 84u);
    uint8_t *w = a->base + off;
    *shadow = malloc(rows * cols * sizeof(double));
    for (uint64_t r = 0; r < rows; r++) {
        for (uint64_t b = 0; b < blocks; b++) {
            uint8_t *blk = w + (r * blocks + b) * 84u;
            const uint16_t dh = f32_to_f16(scale / 15.0f / 3.0f), mh = dh;
            const float dq = f16_to_f32(dh), mq = f16_to_f32(mh);
            memcpy(blk + 80, &dh, 2);
            memcpy(blk + 82, &mh, 2);
            for (int g = 0; g < 16; g++) {
                const int sc = (int)(15.0f * (0.5f * frand() + 0.5f)), mn = (int)(15.0f * (0.5f * frand() + 0.5f));
                blk[g] = (uint8_t)(sc | (mn << 4));
            }
            memset(blk + 16, 0, 64);
            for (int g = 0; g < 16; g++) {
                const int q_base = 32 * (g / 8) + 16 * (g & 1), shift = ((g / 2) & 3) * 2;
                for (int l = 0; l < 16; l++) {
                    const int q = (int)(3.0f * (0.5f * frand() + 0.5f)) & 3;
                    blk[16 + q_base + l] |= (uint8_t)(q << shift);
                    (*shadow)[r * cols + b * 256 + g * 16 + l] = dq * (blk[g] & 0xF) * q - mq * (blk[g] >> 4);
                }
            }
        }
    }
    dump_quant("q2_K", w, rows * blocks * 84u, *shadow, rows * cols);
    return off;
}

static uint64_t arena_iq2_xxs(arena_t *a, uint64_t rows, uint64_t cols, double **shadow, float scale) {
    const uint64_t blocks = cols / 256;
    const uint64_t off = arena_alloc(a, rows * blocks * 66u);
    uint8_t *w = a->base + off;
    *shadow = malloc(rows * cols * sizeof(double));
    for (uint64_t r = 0; r < rows; r++) {
        for (uint64_t b = 0; b < blocks; b++) {
            uint8_t *blk = w + (r * blocks + b) * 66u;
            const uint16_t dh = f32_to_f16(scale / 16.0f);
            const float dq = f16_to_f32(dh);
            memcpy(blk, &dh, 2);
            for (int ib32 = 0; ib32 < 8; ib32++) {
                uint32_t aux_g = 0, aux_s = 0;
                for (int j = 0; j < 4; j++) {
                    aux_g |= (uint32_t)(rand() & 0xFF) << (8 * j);
                    aux_s |= (uint32_t)(rand() & 0x7F) << (7 * j);
                }
                aux_s |= (uint32_t)(rand() & 0xF) << 28;
                uint16_t q2[4] = { (uint16_t)aux_g, (uint16_t)(aux_g >> 16), (uint16_t)aux_s, (uint16_t)(aux_s >> 16) };
                memcpy(blk + 2 + ib32 * 8, q2, 8);
                const float dl = dq * (0.5f + (float)(aux_s >> 28)) * 0.25f;
                for (int j = 0; j < 4; j++) {
                    const uint8_t *grid = (const uint8_t *)(iq2xxs_grid + ((aux_g >> (8 * j)) & 0xFF));
                    const uint32_t signs = ksigns_iq2xs[(aux_s >> (7 * j)) & 127];
                    for (int i = 0; i < 8; i++) {
                        (*shadow)[r * cols + b * 256 + ib32 * 32 + j * 8 + i] = dl * grid[i] * (((signs >> i) & 1) ? -1.0 : 1.0);
                    }
                }
            }
        }
    }
    dump_quant("iq2_xxs", w, rows * blocks * 66u, *shadow, rows * cols);
    return off;
}

static uint64_t arena_q8_0(arena_t *a, uint64_t rows, uint64_t cols, double **shadow, float scale) {
    const uint64_t blocks = cols / 32;
    const uint64_t off = arena_alloc(a, rows * blocks * 34u);
    uint8_t *w = a->base + off;
    *shadow = malloc(rows * cols * sizeof(double));
    for (uint64_t r = 0; r < rows; r++) {
        for (uint64_t b = 0; b < blocks; b++) {
            float vals[32];
            float amax = 0.0f;
            for (int j = 0; j < 32; j++) {
                vals[j] = scale * frand();
                if (fabsf(vals[j]) > amax) amax = fabsf(vals[j]);
            }
            const float d = amax / 127.0f;
            const uint16_t dh = f32_to_f16(d);
            const float dq = f16_to_f32(dh);
            uint8_t *blk = w + (r * blocks + b) * 34u;
            memcpy(blk, &dh, 2);
            for (int j = 0; j < 32; j++) {
                int q = (int)lrintf(d > 0 ? vals[j] / d : 0.0f);
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                ((int8_t *)blk)[2 + j] = (int8_t)q;
                (*shadow)[r * cols + b * 32 + j] = (double)dq * q;
            }
        }
    }
    return off;
}

static ds4_gpu_tensor *upload(const float *data, uint64_t n) {
    ds4_gpu_tensor *t = ds4_gpu_tensor_alloc(n * sizeof(float));
    require_ok(t != NULL, "tensor alloc");
    if (data) require_ok(ds4_gpu_tensor_write(t, 0, data, n * sizeof(float)), "tensor write");
    else require_ok(ds4_gpu_tensor_fill_f32(t, 0.0f, n), "tensor fill");
    return t;
}

static float *download(const ds4_gpu_tensor *t, uint64_t n) {
    float *out = malloc(n * sizeof(float));
    require_ok(ds4_gpu_tensor_read(t, 0, out, n * sizeof(float)), "tensor read");
    return out;
}

static void check_tensor(const char *what, const ds4_gpu_tensor *t, const double *ref, uint64_t n, double tol) {
    float *got = download(t, n);
    check_close(what, got, ref, n, tol);
    free(got);
}

static float *rand_vec(uint64_t n, float scale) {
    float *v = malloc(n * sizeof(float));
    for (uint64_t i = 0; i < n; i++) v[i] = scale * frand();
    return v;
}

static void test_hc_half_outputs(arena_t *a, uint32_t T, bool reuse) {
    const uint32_t E = 2560, hc = 4, dim = E * hc, CH = DS4_QWEN4_HC_CHUNKS;
    double *g_gamma, *g_inj;
    const uint64_t gamma_off = arena_f32(a, dim, &g_gamma, 0.5f, 1.5f);
    const uint64_t inj_off = arena_f16(a, (uint64_t)hc * dim, &g_inj, 0.05f);
    free(g_gamma); free(g_inj);
    setenv("DS4_QWEN4_HC_NORM_REUSE", reuse ? "1" : "0", 1);
    float *R = rand_vec((uint64_t)T * dim, 1.0f), *u = rand_vec((uint64_t)T * dim, 2.0f);
    const uint64_t n = (uint64_t)T * dim, np = (uint64_t)T * hc * CH * hc, nm = (uint64_t)T * E;
    ds4_gpu_tensor *gR = upload(R, n), *gu = upload(u, n);
    ds4_gpu_tensor *xa = upload(NULL, n), *xb = upload(NULL, n), *ia = upload(NULL, np), *ib = upload(NULL, np);
    ds4_gpu_tensor *ma = upload(NULL, nm), *mb = upload(NULL, nm);
    ds4_gpu_tensor *xh = ds4_gpu_tensor_alloc(n * 2u), *mh = ds4_gpu_tensor_alloc(nm * 2u);
    uint16_t *poison = malloc(n * 2u);
    memset(poison, 0xff, n * 2u);
    require_ok(xh && mh && ds4_gpu_tensor_write(xh, 0, poison, n * 2u) && ds4_gpu_tensor_write(mh, 0, poison, nm * 2u),
               "hc half buffers");
    require_ok(ds4_gpu_qwen4_hc_norm_tensor(xa, ia, gR, a->base, a->size, gamma_off, inj_off, 1u, T, E, hc, hc, 1e-6f, NULL) &&
               ds4_gpu_qwen4_hc_norm_tensor(xb, ib, gR, a->base, a->size, gamma_off, inj_off, 1u, T, E, hc, hc, 1e-6f, xh) &&
               ds4_gpu_qwen4_hc_mix_rows_tensor(ma, gu, xb, T, E, hc, NULL) &&
               ds4_gpu_qwen4_hc_mix_rows_tensor(mb, gu, xb, T, E, hc, mh), "hc norm and mix, with and without halves");
    float *fa = download(xa, n), *fb = download(xb, n), *pa = download(ia, np), *pb = download(ib, np);
    float *ka = download(ma, nm), *kb = download(mb, nm);
    uint16_t *h = malloc(n * 2u), *hm = malloc(nm * 2u);
    require_ok(ds4_gpu_tensor_read(xh, 0, h, n * 2u) && ds4_gpu_tensor_read(mh, 0, hm, nm * 2u), "hc halves read");
    uint64_t bad = 0;
    char what[128];
    if (memcmp(fa, fb, n * 4u) || memcmp(pa, pb, np * 4u) || memcmp(ka, kb, nm * 4u)) bad++;
    for (uint64_t i = 0; i < n; i++) { __fp16 v = (__fp16)fb[i]; if (memcmp(&v, &h[i], 2)) bad++; }
    for (uint64_t i = 0; i < nm; i++) { __fp16 v = (__fp16)kb[i]; if (memcmp(&v, &hm[i], 2)) bad++; }
    snprintf(what, sizeof(what), "hc half outputs T=%u %s kernel: floats unmoved, halves are (half) of them", T,
             reuse ? "reuse" : "chunked");
    if (bad) { printf("FAIL %s (%llu wrong)\n", what, (unsigned long long)bad); exit(1); }
    printf("ok: %s\n", what);
    unsetenv("DS4_QWEN4_HC_NORM_REUSE");
    ds4_gpu_tensor *ts[] = { gR, gu, xa, xb, ia, ib, ma, mb, xh, mh };
    for (size_t i = 0; i < sizeof(ts) / sizeof(ts[0]); i++) ds4_gpu_tensor_free(ts[i]);
    free(R); free(u); free(poison); free(fa); free(fb); free(pa); free(pb); free(ka); free(kb); free(h); free(hm);
}

static void test_hc_xn_half(arena_t *a, uint32_t T, bool reuse) {
    const uint32_t E = 2560, hc = 4, dim = E * hc, CH = DS4_QWEN4_HC_CHUNKS;
    double *g_gamma, *g_inj;
    const uint64_t gamma_off = arena_f32(a, dim, &g_gamma, 0.5f, 1.5f);
    const uint64_t inj_off = arena_f16(a, (uint64_t)hc * dim, &g_inj, 0.05f);
    free(g_gamma); free(g_inj);
    setenv("DS4_QWEN4_HC_NORM_REUSE", reuse ? "1" : "0", 1);
    float *R = rand_vec((uint64_t)T * dim, 1.0f), *u = rand_vec((uint64_t)T * dim, 2.0f);
    const uint64_t n = (uint64_t)T * dim, np = (uint64_t)T * hc * CH * hc, nm = (uint64_t)T * E;
    const uint32_t split = (uint32_t)ds4_gpu_matmul_core_rows(T);
    float *poison = malloc(n * 4u);
    memset(poison, 0xff, n * 4u);
    ds4_gpu_tensor *gR = upload(R, n), *gu = upload(u, n);
    ds4_gpu_tensor *xa = upload(NULL, n), *xb = upload(poison, n), *ia = upload(NULL, np), *ib = upload(poison, np);
    ds4_gpu_tensor *ha = ds4_gpu_tensor_alloc(n * 2u), *hb = ds4_gpu_tensor_alloc(n * 2u);
    ds4_gpu_tensor *ma = upload(poison, nm), *mb = upload(poison, nm);
    ds4_gpu_tensor *mha = ds4_gpu_tensor_alloc(nm * 2u), *mhb = ds4_gpu_tensor_alloc(nm * 2u);
    require_ok(ha && hb && mha && mhb && ds4_gpu_tensor_write(ha, 0, poison, n * 2u) &&
               ds4_gpu_tensor_write(hb, 0, poison, n * 2u) && ds4_gpu_tensor_write(mha, 0, poison, nm * 2u) &&
               ds4_gpu_tensor_write(mhb, 0, poison, nm * 2u), "hc xn half buffers");
    require_ok(ds4_gpu_qwen4_hc_norm_tensor(xa, ia, gR, a->base, a->size, gamma_off, inj_off, 1u, T, E, hc, hc, 1e-6f, ha),
               "hc norm, F32 and half");
    ds4_gpu_qwen4_hc_norm_half_rows(split);
    require_ok(ds4_gpu_qwen4_hc_norm_tensor(xb, ib, gR, a->base, a->size, gamma_off, inj_off, 1u, T, E, hc, hc, 1e-6f, hb),
               "hc norm, half alone below the split");
    ds4_gpu_qwen4_hc_norm_half_rows(0u);
    float *fa = download(xa, n), *fb = download(xb, n), *pa = download(ia, np), *pb = download(ib, np);
    uint16_t *h1 = malloc(n * 2u), *h2 = malloc(n * 2u);
    require_ok(ds4_gpu_tensor_read(ha, 0, h1, n * 2u) && ds4_gpu_tensor_read(hb, 0, h2, n * 2u), "hc xn halves read");
    uint64_t bad = 0;
    if (memcmp(h1, h2, n * 2u) || memcmp(pa, pb, np * 4u)) bad++;
    for (uint32_t t = 0; t < T; t++) {
        const float *want = t >= split ? fa + (uint64_t)t * dim : poison;
        if (memcmp(fb + (uint64_t)t * dim, want, (uint64_t)dim * 4u)) bad++;
    }
    float *wide = malloc(n * 4u);
    for (uint64_t i = 0; i < n; i++) { __fp16 v; memcpy(&v, &h1[i], 2); wide[i] = (float)v; }
    ds4_gpu_tensor *gw = upload(wide, n);
    require_ok(gw && ds4_gpu_qwen4_hc_mix_rows_tensor(ma, gu, gw, T, E, hc, mha) &&
               ds4_gpu_qwen4_hc_mix_rows_half_tensor(mb, gu, ha, T, E, hc, mhb), "hc mix, F32 and half input");
    float *ka = download(ma, nm), *kb = download(mb, nm);
    uint16_t *k1 = malloc(nm * 2u), *k2 = malloc(nm * 2u);
    require_ok(ds4_gpu_tensor_read(mha, 0, k1, nm * 2u) && ds4_gpu_tensor_read(mhb, 0, k2, nm * 2u), "hc mixed halves read");
    if (memcmp(ka, kb, nm * 4u) || memcmp(k1, k2, nm * 2u)) bad++;
    char what[160];
    snprintf(what, sizeof(what), "hc xn half T=%u %s kernel (split %u): halves and F32 rows from the split exact, "
             "rows below untouched, half-input mix exact", T, reuse ? "reuse" : "chunked", split);
    if (bad) { printf("FAIL %s (%llu wrong)\n", what, (unsigned long long)bad); exit(1); }
    printf("ok: %s\n", what);
    unsetenv("DS4_QWEN4_HC_NORM_REUSE");
    ds4_gpu_tensor *ts[] = { gR, gu, xa, xb, ia, ib, ha, hb, ma, mb, mha, mhb, gw };
    for (size_t i = 0; i < sizeof(ts) / sizeof(ts[0]); i++) ds4_gpu_tensor_free(ts[i]);
    free(R); free(u); free(poison); free(fa); free(fb); free(pa); free(pb); free(h1); free(h2);
    free(wide); free(ka); free(kb); free(k1); free(k2);
}

static void test_gdn_out_half(arena_t *a) {
    const uint32_t Hv = 48, D = 128, vd = Hv * D, E = 2560;
    double *norm_w, *w_out;
    const uint64_t norm_off = arena_f32(a, D, &norm_w, 0.8f, 1.2f);
    const uint64_t out_off = arena_q8_0(a, E, vd, &w_out, 0.05f);
    free(norm_w); free(w_out);
    const uint32_t rows[] = { 33, 64, 200, 2048, 2049 };
    for (size_t c = 0; c < sizeof(rows) / sizeof(rows[0]); c++) {
        const uint32_t T = rows[c];
        const uint64_t n = (uint64_t)T * vd, on = (uint64_t)T * E;
        const uint32_t split = (uint32_t)ds4_gpu_matmul_half_rows(T);
        float *o = rand_vec(n, 1.0f), *z = rand_vec(n, 2.0f);
        float *poison = malloc(n * 4u);
        memset(poison, 0xff, n * 4u);
        ds4_gpu_tensor *gz = upload(z, n), *oa = upload(o, n), *ob = upload(o, n);
        ds4_gpu_tensor *pa = upload(poison, on), *pb = upload(poison, on);
        ds4_gpu_tensor *hb = ds4_gpu_tensor_alloc(n * 2u);
        require_ok(hb && ds4_gpu_tensor_write(hb, 0, poison, n * 2u), "gdn out half buffer");
        require_ok(ds4_gpu_qwen4_gdn_out_tensor(oa, gz, a->base, a->size, norm_off, T, Hv, D, 1e-6f, NULL, 0u),
                   "gdn out, F32");
        require_ok(ds4_gpu_qwen4_gdn_out_tensor(ob, gz, a->base, a->size, norm_off, T, Hv, D, 1e-6f, hb, split),
                   "gdn out, half alone below the split");
        float *fa = download(oa, n), *fb = download(ob, n);
        uint16_t *h = malloc(n * 2u);
        require_ok(ds4_gpu_tensor_read(hb, 0, h, n * 2u), "gdn out halves read");
        uint64_t bad = 0;
        for (uint64_t i = 0; i < n; i++) { __fp16 v = (__fp16)fa[i]; if (memcmp(&v, &h[i], 2)) bad++; }
        for (uint32_t t = 0; t < T; t++) {
            const float *want = (t >= split ? fa : o) + (uint64_t)t * vd;
            if (memcmp(fb + (uint64_t)t * vd, want, (uint64_t)vd * 4u)) bad++;
        }
        require_ok(ds4_gpu_begin_commands(), "out projection batch");
        int ok = ds4_gpu_qwen4_matmul_q8_0_tensor(pa, a->base, a->size, out_off, vd, E, oa, T) &&
                 ds4_gpu_core_mm_rows_have_half(ob, hb, n) &&
                 ds4_gpu_qwen4_matmul_q8_0_tensor(pb, a->base, a->size, out_off, vd, E, ob, T);
        ds4_gpu_core_mm_same_input(0);
        ok = ds4_gpu_end_commands() && ok;
        require_ok(ok, "out projection on the F32 rows and on the gated norm's halves");
        float *ka = download(pa, on), *kb = download(pb, on);
        if (memcmp(ka, kb, on * 4u)) bad++;
        char what[160];
        snprintf(what, sizeof(what), "gdn out half T=%u (split %u): halves are (half) of the F32 rows, F32 rows from "
                 "the split exact, rows below untouched, out projection exact", T, split);
        if (bad) { printf("FAIL %s (%llu wrong)\n", what, (unsigned long long)bad); exit(1); }
        printf("ok: %s\n", what);
        ds4_gpu_tensor *ts[] = { gz, oa, ob, pa, pb, hb };
        for (size_t i = 0; i < sizeof(ts) / sizeof(ts[0]); i++) ds4_gpu_tensor_free(ts[i]);
        free(o); free(z); free(poison); free(fa); free(fb); free(h); free(ka); free(kb);
    }
}

#ifdef __APPLE__
static bool hc_down_t_rows(ds4_gpu_tensor *out, const arena_t *a, uint64_t off, uint32_t wtype,
                           uint32_t dim, uint32_t rank, const ds4_gpu_tensor *x, uint32_t T) {
    if (wtype == 8u) return ds4_gpu_matmul_q8_0_tensor(out, a->base, a->size, off, dim, rank, x, T) != 0;
    if (wtype == 1u &&
        ds4_gpu_matmul_f16_rows_exact_tensor(out, rank, a->base, a->size, off, dim, rank, x, T))
        return true;
    if (wtype != 1u && ds4_gpu_matmul_f32_rows_exact_tensor(out, a->base, a->size, off, dim, rank, x, T))
        return true;
    for (uint32_t t = 0; t < T; t++) {
        ds4_gpu_tensor *xv = ds4_gpu_tensor_view(x, (uint64_t)t * dim * 4, (uint64_t)dim * 4);
        ds4_gpu_tensor *ov = ds4_gpu_tensor_view(out, (uint64_t)t * rank * 4, (uint64_t)rank * 4);
        int ok = xv && ov && (wtype == 1u
                                  ? ds4_gpu_matmul_f16_tensor(ov, a->base, a->size, off, dim, rank, xv, 1)
                                  : ds4_gpu_matmul_f32_tensor(ov, a->base, a->size, off, dim, rank, xv, 1));
        ds4_gpu_tensor_free(ov);
        ds4_gpu_tensor_free(xv);
        if (!ok) return false;
    }
    return true;
}
#endif

#ifdef __APPLE__
static void test_f16_rows_layout(arena_t *a, uint32_t in, uint32_t out, const char *nr0_env, bool legacy) {
    enum { ROWS = 4 };
    if (nr0_env) setenv("DS4_METAL_PLAIN_MV_NR0", nr0_env, 1);
    if (legacy) setenv("DS4_METAL_DISABLE_F16_ROWS_EXACT_LAYOUT", "1", 1);
    double *shadow;
    const uint64_t off = arena_f16(a, (uint64_t)out * in, &shadow, 0.05f);
    free(shadow);
    const uint32_t stride = out + 3u;
    const uint64_t n_out = (uint64_t)ROWS * stride + 1u;
    float *x = rand_vec((uint64_t)ROWS * in, 1.0f);
    for (uint64_t i = 0; i < (uint64_t)ROWS * in; i += 97u) x[i] *= 4096.0f;
    for (uint64_t i = 5; i < (uint64_t)ROWS * in; i += 131u) x[i] = ldexpf(x[i], -30);
    float *poison = malloc(n_out * sizeof(float));
    const uint32_t poison_bits = 0x7fc0deadu;
    for (uint64_t i = 0; i < n_out; i++) memcpy(&poison[i], &poison_bits, 4);
    ds4_gpu_tensor *gx = upload(x, (uint64_t)ROWS * in), *ga = upload(poison, n_out), *gb = upload(poison, n_out);
    uint64_t compared = 0;
    for (uint32_t T = 1; T <= ROWS; T++) {
        require_ok(ds4_gpu_tensor_write(ga, 0, poison, n_out * 4u) && ds4_gpu_tensor_write(gb, 0, poison, n_out * 4u),
                   "f16 rows poison");
        for (uint32_t t = 0; t < T; t++) {
            ds4_gpu_tensor *xv = ds4_gpu_tensor_view(gx, (uint64_t)t * in * 4u, (uint64_t)in * 4u);
            ds4_gpu_tensor *ov = ds4_gpu_tensor_view(ga, (uint64_t)t * stride * 4u, (uint64_t)out * 4u);
            require_ok(xv && ov && ds4_gpu_matmul_f16_tensor(ov, a->base, a->size, off, in, out, xv, 1),
                       "f16 one-row matvec");
            ds4_gpu_tensor_free(ov);
            ds4_gpu_tensor_free(xv);
        }
        const int took = ds4_gpu_matmul_f16_rows_exact_tensor(gb, stride, a->base, a->size, off, in, out, gx, T);
        require_ok(ds4_gpu_synchronize(), "f16 rows synchronize");
        float *ra = download(ga, n_out), *rb = download(gb, n_out);
        const bool expected = !legacy || strcmp(nr0_env ? nr0_env : "", "1") != 0;
        if (T == 1 || !expected) {
            require_ok(!took && !memcmp(rb, poison, n_out * 4u), "f16 rows refused with the output untouched");
        } else {
            require_ok(took, "f16 rows taken");
            for (uint64_t i = 0; i < n_out; i++) {
                if (memcmp(&ra[i], &rb[i], 4)) {
                    printf("FAIL f16 rows %u->%u T=%u nr0 env %s: row %llu out %llu: %.9g, a row at a time %.9g\n",
                           in, out, T, nr0_env ? nr0_env : "default", (unsigned long long)(i / stride),
                           (unsigned long long)(i % stride), rb[i], ra[i]);
                    exit(1);
                }
            }
            compared += (uint64_t)T * out;
        }
        free(ra);
        free(rb);
    }
    printf("ok: f16 rows %u->%u, rows 1-4, one-row layout (DS4_METAL_PLAIN_MV_NR0=%s%s): %llu outputs equal to a row "
           "at a time bit for bit, poisoned outputs and stride gaps untouched\n", in, out, nr0_env ? nr0_env : "default",
           legacy ? ", layout opt-out" : "", (unsigned long long)compared);
    unsetenv("DS4_METAL_PLAIN_MV_NR0");
    unsetenv("DS4_METAL_DISABLE_F16_ROWS_EXACT_LAYOUT");
    ds4_gpu_tensor_free(gx); ds4_gpu_tensor_free(ga); ds4_gpu_tensor_free(gb);
    free(x); free(poison);
}

static void test_f16_rows_layouts(arena_t *a) {
    test_f16_rows_layout(a, 10240, 320, NULL, false);
    test_f16_rows_layout(a, 10240, 320, "1", false);
    test_f16_rows_layout(a, 10240, 320, "2", false);
    test_f16_rows_layout(a, 10240, 333, "1", false);
    test_f16_rows_layout(a, 2560, 1024, "1", false);
    test_f16_rows_layout(a, 4096, 512, "2", false);
    test_f16_rows_layout(a, 4096, 1024, "2", false);
    test_f16_rows_layout(a, 10240, 320, "1", true);
    test_f16_rows_layout(a, 10240, 320, "2", true);
}
#endif

static void test_hc(arena_t *a, uint32_t E, uint32_t rank, uint32_t T, uint32_t wtype) {
    const bool f16 = wtype == 1u, q8 = wtype == 8u;
#ifdef __APPLE__
    const uint32_t window_before = ds4_gpu_verify_rows_exact();
    ds4_gpu_set_verify_rows_exact(8u);
#endif
    const uint32_t hc = 4, dim = E * hc, CH = DS4_QWEN4_HC_CHUNKS;
    const float eps = 1e-6f;
    double *g_gamma, *g_down, *g_up, *g_inj;
    const uint64_t gamma_off = arena_f32(a, dim, &g_gamma, 0.5f, 1.5f);
    const uint64_t down_off = q8 ? arena_q8_0(a, rank, dim, &g_down, 0.05f)
                            : f16 ? arena_f16(a, (uint64_t)rank * dim, &g_down, 0.05f)
                                  : arena_f32(a, (uint64_t)rank * dim, &g_down, -0.05f, 0.05f);
    const uint32_t up_type = q8 && (rank % 32) == 0 ? 8u : q8 ? 1u : wtype;
    const uint64_t up_off = up_type == 8u ? arena_q8_0(a, dim, rank, &g_up, 0.2f)
                          : up_type == 1u ? arena_f16(a, (uint64_t)dim * rank, &g_up, 0.2f)
                                          : arena_f32(a, (uint64_t)dim * rank, &g_up, -0.2f, 0.2f);
    const uint64_t inj_off = q8 ? arena_q8_0(a, hc, dim, &g_inj, 0.05f)
                           : f16 ? arena_f16(a, (uint64_t)hc * dim, &g_inj, 0.05f)
                                 : arena_f32(a, (uint64_t)hc * dim, &g_inj, -0.05f, 0.05f);
    float *R = rand_vec((uint64_t)T * dim, 1.0f);
    float *blk = rand_vec((uint64_t)T * E, 1.0f);

    double *xn = malloc((uint64_t)T * dim * sizeof(double));
    double *lo = malloc((uint64_t)T * rank * sizeof(double));
    double *part = malloc((uint64_t)T * hc * CH * hc * sizeof(double));
    double *mixed = malloc((uint64_t)T * E * sizeof(double));
    double *R2 = malloc((uint64_t)T * dim * sizeof(double));
    for (uint32_t t = 0; t < T; t++) {
        for (uint32_t s = 0; s < hc; s++) {
            double ss = 0.0;
            for (uint32_t i = 0; i < E; i++) ss += (double)R[t * dim + s * E + i] * R[t * dim + s * E + i];
            const double inv = 1.0 / sqrt(ss / E + eps);
            for (uint32_t i = 0; i < E; i++) xn[t * dim + s * E + i] = R[t * dim + s * E + i] * inv * g_gamma[s * E + i];
        }
        for (uint32_t r = 0; r < rank; r++) {
            double acc = 0.0;
            for (uint32_t i = 0; i < dim; i++) acc += g_down[(uint64_t)r * dim + i] * xn[t * dim + i];
            lo[t * rank + r] = acc;
        }
        double inj[4];
        const uint32_t per = (E + CH - 1) / CH;
        for (uint32_t j = 0; j < hc; j++) {
            double tot = 0.0;
            for (uint32_t s = 0; s < hc; s++) {
                for (uint32_t c = 0; c < CH; c++) {
                    double acc = 0.0;
                    for (uint32_t i = c * per; i < E && i < (c + 1) * per; i++)
                        acc += g_inj[(uint64_t)j * dim + s * E + i] * xn[t * dim + s * E + i];
                    part[((uint64_t)t * hc * CH + s * CH + c) * hc + j] = acc;
                    tot += acc;
                }
            }
            inj[j] = 2.0 * sigmoid_d(tot / hc);
        }
        for (uint32_t d = 0; d < E; d++) {
            double m = 0.0;
            for (uint32_t s = 0; s < hc; s++) {
                double acc = 0.0;
                for (uint32_t r = 0; r < rank; r++) acc += g_up[(uint64_t)(s * E + d) * rank + r] * silu_d(lo[t * rank + r] / hc);
                m += sigmoid_d(acc) * xn[t * dim + s * E + d];
            }
            mixed[t * E + d] = m / hc;
        }
        for (uint32_t s = 0; s < hc; s++)
            for (uint32_t d = 0; d < E; d++)
                R2[t * dim + s * E + d] = R[t * dim + s * E + d] + inj[s] * blk[t * E + d];
    }

    ds4_gpu_tensor *gR = upload(R, (uint64_t)T * dim);
    ds4_gpu_tensor *gxn = upload(NULL, (uint64_t)T * dim);
    ds4_gpu_tensor *glo = upload(NULL, (uint64_t)T * rank);
    ds4_gpu_tensor *ginj = upload(NULL, (uint64_t)T * hc * CH * hc);
    ds4_gpu_tensor *gmixed = upload(NULL, (uint64_t)T * E);
    ds4_gpu_tensor *gblk = upload(blk, (uint64_t)T * E);
    require_ok(ds4_gpu_qwen4_hc_norm_tensor(gxn, ginj, gR, a->base, a->size, gamma_off, inj_off, wtype, T, E, hc, hc, eps, NULL),
               "hc norm");
#ifdef __APPLE__
    require_ok(hc_down_t_rows(glo, a, down_off, wtype, dim, rank, gxn, T), "hc down gemv");
#else
    require_ok(ds4_gpu_qwen4_dense_mm_tensor(glo, gxn, a->base, a->size,
                    down_off, wtype, T, dim, rank), "hc down projection");
#endif
    const char *tname = q8 ? "q8_0" : f16 ? "f16" : "f32";
    require_ok(ds4_gpu_qwen4_hc_gate_mix_tensor(gmixed, gxn, glo, a->base, a->size, up_off, up_type, T, E, hc, rank),
               "hc gate mix");
    if (T >= 2) {
        ds4_gpu_tensor *oxn = upload(NULL, (uint64_t)T * dim);
        ds4_gpu_tensor *olo = upload(NULL, (uint64_t)T * rank);
        ds4_gpu_tensor *omix = upload(NULL, (uint64_t)T * E);
        ds4_gpu_tensor *oinj = upload(NULL, (uint64_t)T * hc * CH * hc);
        ds4_gpu_tensor *odown = upload(NULL, (uint64_t)T * rank);
        ds4_gpu_tensor *oup = upload(NULL, (uint64_t)T * E);
        require_ok(oxn && olo && omix && oinj && odown && oup, "hc one-row buffers");
        for (uint32_t t = 0; t < T; t++) {
            ds4_gpu_tensor *R1 = ds4_gpu_tensor_view(gR, (uint64_t)t * dim * 4, (uint64_t)dim * 4);
            ds4_gpu_tensor *x1 = ds4_gpu_tensor_view(oxn, (uint64_t)t * dim * 4, (uint64_t)dim * 4);
            ds4_gpu_tensor *l1 = ds4_gpu_tensor_view(olo, (uint64_t)t * rank * 4, (uint64_t)rank * 4);
            ds4_gpu_tensor *m1 = ds4_gpu_tensor_view(omix, (uint64_t)t * E * 4, (uint64_t)E * 4);
            ds4_gpu_tensor *i1 = ds4_gpu_tensor_view(oinj, (uint64_t)t * hc * CH * hc * 4,
                                                     (uint64_t)hc * CH * hc * 4);
            require_ok(R1 && x1 && l1 && m1 && i1 &&
                       ds4_gpu_tensor_fill_f32(x1, 127.25f, dim) &&
                       ds4_gpu_tensor_fill_f32(l1, 127.25f, rank) &&
                       ds4_gpu_tensor_fill_f32(m1, 127.25f, E) &&
                       ds4_gpu_tensor_fill_f32(i1, 127.25f, (uint64_t)hc * CH * hc) &&
                       ds4_gpu_qwen4_hc_norm_tensor(x1, i1, R1, a->base, a->size, gamma_off, inj_off,
                                                    wtype, 1u, E, hc, hc, eps, NULL), "hc norm, one row");
#ifdef __APPLE__
            require_ok(q8 ? ds4_gpu_matmul_q8_0_tensor(l1, a->base, a->size, down_off, dim, rank, x1, 1)
                       : f16 ? ds4_gpu_matmul_f16_tensor(l1, a->base, a->size, down_off, dim, rank, x1, 1)
                             : ds4_gpu_matmul_f32_tensor(l1, a->base, a->size, down_off, dim, rank, x1, 1),
                       "hc down gemv, one row");
#else
            require_ok(ds4_gpu_qwen4_dense_mm_tensor(l1, x1, a->base, a->size, down_off, wtype, 1u, dim, rank),
                       "hc down projection, one row");
#endif
            require_ok(ds4_gpu_qwen4_hc_gate_mix_tensor(m1, x1, l1, a->base, a->size, up_off, up_type,
                                                        1u, E, hc, rank), "hc gate mix, one row");
            ds4_gpu_tensor_free(R1); ds4_gpu_tensor_free(x1); ds4_gpu_tensor_free(l1);
            ds4_gpu_tensor_free(m1); ds4_gpu_tensor_free(i1);
        }
        require_ok(ds4_gpu_tensor_fill_f32(odown, 127.25f, (uint64_t)T * rank) &&
                   ds4_gpu_tensor_fill_f32(oup, 127.25f, (uint64_t)T * E), "hc isolated output poison");
#ifdef __APPLE__
        require_ok(hc_down_t_rows(odown, a, down_off, wtype, dim, rank, oxn, T),
                   "hc down gemv over the one-row inputs");
#else
        require_ok(ds4_gpu_qwen4_dense_mm_tensor(odown, oxn, a->base, a->size, down_off, wtype, T, dim, rank),
                   "hc down projection over the one-row inputs");
#endif
        require_ok(ds4_gpu_qwen4_hc_gate_mix_tensor(oup, oxn, olo, a->base, a->size, up_off, up_type,
                                                    T, E, hc, rank), "hc gate mix over the one-row inputs");
        static const char *pieces[] = {"norm", "inject partials", "down projection", "gate mix"};
        const ds4_gpu_tensor *rows_t[4] = {gxn, ginj, odown, oup};
        const ds4_gpu_tensor *one_t[4] = {oxn, oinj, olo, omix};
        const uint64_t counts[4] = {(uint64_t)T * dim, (uint64_t)T * hc * CH * hc,
                                    (uint64_t)T * rank, (uint64_t)T * E};
        uint64_t parted_total = 0;
        for (int k = 0; k < 4; k++) {
            float *rows = download(rows_t[k], counts[k]), *one = download(one_t[k], counts[k]);
            const uint64_t width = k == 0 ? dim : k == 1 ? (uint64_t)hc * CH * hc : k == 2 ? rank : E;
            uint64_t parted = counts[k], first = 0;
            if (rows && one) {
                parted = 0;
                for (uint64_t i = 0; i < counts[k]; i++) {
                    if (memcmp(&rows[i], &one[i], sizeof(float)) != 0) {
                        if (!parted) first = i;
                        parted++;
                    }
                }
            }
            char pin[160];
            snprintf(pin, sizeof(pin), "hc E=%u rank=%u T=%u %s: %s, T rows == one row",
                     E, rank, T, tname, pieces[k]);
            printf("%s, bit for bit: %s (%llu of %llu differ, first at row %llu; %.9g vs %.9g)\n",
                   parted ? "PARTED" : "ok", pin, (unsigned long long)parted, (unsigned long long)counts[k],
                   (unsigned long long)(first / width),
                   parted && rows ? rows[first] : 0.0f, parted && one ? one[first] : 0.0f);
            parted_total += parted;
            free(one); free(rows);
        }
        hc_mix_partings += parted_total != 0;
        ds4_gpu_tensor_free(oxn); ds4_gpu_tensor_free(olo);
        ds4_gpu_tensor_free(omix); ds4_gpu_tensor_free(oinj);
        ds4_gpu_tensor_free(odown); ds4_gpu_tensor_free(oup);
    }
    require_ok(ds4_gpu_qwen4_hc_combine_tensor(gR, gblk, ginj, T, E, hc), "hc combine");
    char name[96];
    snprintf(name, sizeof(name), "hc E=%u rank=%u T=%u %s: xn", E, rank, T, tname);
    check_tensor(name, gxn, xn, (uint64_t)T * dim, 1e-5);
    snprintf(name, sizeof(name), "hc E=%u rank=%u T=%u %s: lowrank", E, rank, T, tname);
    check_tensor(name, glo, lo, (uint64_t)T * rank, 2e-4);
    snprintf(name, sizeof(name), "hc E=%u rank=%u T=%u %s: inject partials", E, rank, T, tname);
    check_tensor(name, ginj, part, (uint64_t)T * hc * CH * hc, 2e-5);
    snprintf(name, sizeof(name), "hc E=%u rank=%u T=%u %s: mixed", E, rank, T, tname);
    check_tensor(name, gmixed, mixed, (uint64_t)T * E, 2e-5);
    snprintf(name, sizeof(name), "hc E=%u rank=%u T=%u %s: combine", E, rank, T, tname);
    check_tensor(name, gR, R2, (uint64_t)T * dim, 2e-5);
    ds4_gpu_tensor_free(gblk); ds4_gpu_tensor_free(gmixed); ds4_gpu_tensor_free(ginj);
    ds4_gpu_tensor_free(glo); ds4_gpu_tensor_free(gxn); ds4_gpu_tensor_free(gR);
    free(R2); free(mixed); free(part); free(lo); free(xn); free(blk); free(R);
    free(g_gamma); free(g_down); free(g_up); free(g_inj);
#ifdef __APPLE__
    ds4_gpu_set_verify_rows_exact(window_before);
#endif
}

static void test_mv_combine(arena_t *a, uint32_t E, uint32_t K) {
    const uint32_t hc = 4, CH = DS4_QWEN4_HC_CHUNKS;
    double *shadow;
    const uint64_t w_off = arena_q8_0(a, E, K, &shadow, 0.05f);
    free(shadow);
    float *x = rand_vec(K, 1.0f);
    float *R = rand_vec((uint64_t)hc * E, 1.0f);
    float *inj = rand_vec((uint64_t)hc * CH * hc, 1.0f);
    ds4_gpu_tensor *gx = upload(x, K);
    ds4_gpu_tensor *ginj = upload(inj, (uint64_t)hc * CH * hc);
    ds4_gpu_tensor *blk1 = upload(NULL, E), *blk2 = upload(NULL, E);
    ds4_gpu_tensor *R1 = upload(R, (uint64_t)hc * E), *R2 = upload(R, (uint64_t)hc * E);
    require_ok(ds4_gpu_qwen4_matmul_q8_0_tensor(blk1, a->base, a->size, w_off, K, E, gx, 1), "plain projection");
    require_ok(ds4_gpu_qwen4_hc_combine_tensor(R1, blk1, ginj, 1, E, hc), "plain combine");
    require_ok(ds4_gpu_qwen4_matmul_q8_0_hc_combine_tensor(blk2, R2, ginj, a->base, a->size, w_off, K, E, gx, 1, hc),
               "fused projection + combine");
    float *b1 = download(blk1, E), *b2 = download(blk2, E);
    float *r1 = download(R1, (uint64_t)hc * E), *r2 = download(R2, (uint64_t)hc * E);
    char name[96];
    snprintf(name, sizeof(name), "mv+combine E=%u K=%u: blk bit-exact", E, K);
    require_ok(memcmp(b1, b2, (size_t)E * sizeof(float)) == 0, name);
    snprintf(name, sizeof(name), "mv+combine E=%u K=%u: R bit-exact", E, K);
    require_ok(memcmp(r1, r2, (size_t)hc * E * sizeof(float)) == 0, name);
    printf("ok: %s\n", name);
    {
        const uint32_t T = 4;
        float *xT = rand_vec((uint64_t)T * K, 1.0f);
        float *RT = rand_vec((uint64_t)T * hc * E, 1.0f);
        float *injT = rand_vec((uint64_t)T * hc * CH * hc, 1.0f);
        memcpy(injT, inj, (uint64_t)hc * CH * hc * sizeof(float));
        ds4_gpu_tensor *ginjT = upload(injT, (uint64_t)T * hc * CH * hc);
        ds4_gpu_tensor *gxT = upload(xT, (uint64_t)T * K);
        ds4_gpu_tensor *gRT = upload(RT, (uint64_t)T * hc * E);
        ds4_gpu_tensor *blkT = upload(NULL, (uint64_t)T * E), *RTo = upload(NULL, (uint64_t)T * hc * E);
        ds4_gpu_tensor *gx1 = upload(xT, K);
        ds4_gpu_tensor *gR1 = upload(RT, (uint64_t)hc * E);
        ds4_gpu_tensor *blk1r = upload(NULL, E), *R1r = upload(NULL, (uint64_t)hc * E);
        require_ok(ds4_gpu_qwen4_matmul_q8_0_hc_combine_tensor(blkT, RTo, ginjT, a->base, a->size, w_off, K, E,
                                                               gxT, T, hc), "batch fused combine");
        require_ok(ds4_gpu_qwen4_matmul_q8_0_hc_combine_tensor(blk1r, R1r, ginj, a->base, a->size, w_off, K, E,
                                                               gx1, 1, hc), "one-row fused combine");
        float *bT = download(blkT, (uint64_t)T * E), *rT = download(RTo, (uint64_t)T * hc * E);
        float *b1r = download(blk1r, E), *r1r = download(R1r, (uint64_t)hc * E);
        snprintf(name, sizeof(name), "mv+combine E=%u K=%u: a batch row's blk == the one-row call's", E, K);
        require_ok(memcmp(bT, b1r, (size_t)E * sizeof(float)) == 0, name);
        printf("ok: %s\n", name);
        snprintf(name, sizeof(name), "mv+combine E=%u K=%u: a batch row's R == the one-row call's", E, K);
        require_ok(memcmp(rT, r1r, (size_t)hc * E * sizeof(float)) == 0, name);
        printf("ok: %s\n", name);
        free(r1r); free(b1r); free(rT); free(bT);
        ds4_gpu_tensor_free(R1r); ds4_gpu_tensor_free(blk1r); ds4_gpu_tensor_free(gR1); ds4_gpu_tensor_free(gx1);
        ds4_gpu_tensor_free(RTo); ds4_gpu_tensor_free(blkT); ds4_gpu_tensor_free(gRT); ds4_gpu_tensor_free(gxT);
        ds4_gpu_tensor_free(ginjT);
        free(injT); free(RT); free(xT);
    }
    free(r2); free(r1); free(b2); free(b1);
    ds4_gpu_tensor_free(R2); ds4_gpu_tensor_free(R1); ds4_gpu_tensor_free(blk2); ds4_gpu_tensor_free(blk1);
    ds4_gpu_tensor_free(ginj); ds4_gpu_tensor_free(gx);
    free(inj); free(R); free(x);
}

static float *poison_vec(uint64_t n) {
    const uint32_t bits = 0x7fc0deadu;
    float *v = malloc(n * sizeof(float));
    for (uint64_t i = 0; i < n; i++) memcpy(&v[i], &bits, sizeof(bits));
    return v;
}

static const float input_guard = 127.25f, inout_guard = 17.25f;

static void guard_tail(float *v, uint64_t from, uint64_t to, float value) {
    for (uint64_t i = from; i < to; i++) v[i] = value;
}

static bool rows_forms_off_env(void) {
    const char *e = getenv("DS4_METAL_DISABLE_QWEN4_ROWS_FORMS");
    return e && e[0] && strcmp(e, "0") != 0;
}

static void check_rows_forms_switch(const char *what) {
    char name[128];
    snprintf(name, sizeof(name), "%s: the rows forms switch read as the environment sets it", what);
    require_ok((ds4_gpu_qwen4_rows_forms_disabled() != 0) == rows_forms_off_env(), name);
}

static void check_bits(const char *what, const ds4_gpu_tensor *t, const float *want, uint64_t n);

static void test_mv_combine_rows(arena_t *a) {
    const uint32_t E = 2560, K = 6144, hc = 4, CH = DS4_QWEN4_HC_CHUNKS;
    const uint64_t inj_n = (uint64_t)hc * CH * hc, r_n = (uint64_t)hc * E;
    double *shadow;
    const uint64_t w_off = arena_q8_0(a, E, K, &shadow, 0.05f);
    free(shadow);
    float *poison_row = poison_vec(E);
    check_rows_forms_switch("combine rows");
    for (uint32_t T = 1; T <= 8; T++) {
        const uint64_t xn = (uint64_t)(T + 1u) * K, rn = (uint64_t)(T + 1u) * r_n, in = (uint64_t)(T + 1u) * inj_n;
        const uint64_t bn = (uint64_t)(T + 1u) * E;
        float *x = rand_vec(xn, 1.0f), *R = rand_vec(rn, 1.0f), *inj = rand_vec(in, 1.0f);
        guard_tail(x, (uint64_t)T * K, xn, input_guard);
        guard_tail(R, (uint64_t)T * r_n, rn, inout_guard);
        guard_tail(inj, (uint64_t)T * inj_n, in, input_guard);
        float *want_blk = poison_vec(bn), *want_R = malloc(rn * sizeof(float));
        memcpy(want_R, R, rn * sizeof(float));
        for (uint32_t t = 0; t < T; t++) {
            ds4_gpu_tensor *ox = upload(x + (uint64_t)t * K, K), *oR = upload(R + (uint64_t)t * r_n, r_n);
            ds4_gpu_tensor *oinj = upload(inj + (uint64_t)t * inj_n, inj_n), *oblk = upload(poison_row, E);
            require_ok(ds4_gpu_qwen4_matmul_q8_0_hc_combine_tensor(oblk, oR, oinj, a->base, a->size, w_off, K, E,
                                                                   ox, 1, hc), "combine rows: one row alone");
            require_ok(ds4_gpu_tensor_read(oblk, 0, want_blk + (uint64_t)t * E, (uint64_t)E * 4u) &&
                       ds4_gpu_tensor_read(oR, 0, want_R + (uint64_t)t * r_n, r_n * 4u),
                       "combine rows: one row's outputs");
            ds4_gpu_tensor_free(oblk); ds4_gpu_tensor_free(oinj); ds4_gpu_tensor_free(oR); ds4_gpu_tensor_free(ox);
        }
        ds4_gpu_tensor *gx = upload(x, xn), *gR = upload(R, rn), *ginj = upload(inj, in);
        float *pb = poison_vec(bn);
        ds4_gpu_tensor *gblk = upload(pb, bn);
        free(pb);
        require_ok(ds4_gpu_qwen4_matmul_q8_0_hc_combine_tensor(gblk, gR, ginj, a->base, a->size, w_off, K, E,
                                                               gx, T, hc), "combine rows: the rows call");
        char name[128];
        snprintf(name, sizeof(name), "combine rows %u/%u, %u rows: projection == one row at a time", K, E, T);
        check_bits(name, gblk, want_blk, bn);
        snprintf(name, sizeof(name), "combine rows %u/%u, %u rows: residual == one row at a time", K, E, T);
        check_bits(name, gR, want_R, rn);
        ds4_gpu_tensor_free(gblk); ds4_gpu_tensor_free(ginj); ds4_gpu_tensor_free(gR); ds4_gpu_tensor_free(gx);
        free(want_R); free(want_blk); free(inj); free(R); free(x);
    }
    free(poison_row);
    printf("  combine rows: 1 to 8 rows of the 6144 -> 2560 Q8_0 projection and its residual add == one row at a time\n");
}

static void test_projection_rows_exact(arena_t *a) {
    const uint32_t T = 4;
    const struct { const char *name; uint32_t E, K; int f16; } cases[] = {
        { "q8_0 projection", 2560, 2560, 0 },
        { "F16 rank projection", 320, 2560, 1 },
        { "q8_0 wide", 2560, 512, 0 },
    };
    char name[96];
    const uint32_t cap_before = ds4_gpu_verify_rows_exact();
    ds4_gpu_set_verify_rows_exact(16u);
    for (size_t c = 0; c < sizeof(cases) / sizeof(cases[0]); c++) {
        const uint32_t E = cases[c].E, K = cases[c].K;
        double *shadow;
        const uint64_t w_off = cases[c].f16 ? arena_f16(a, (uint64_t)E * K, &shadow, 0.05f)
                                            : arena_q8_0(a, E, K, &shadow, 0.05f);
        free(shadow);
        float *xT = rand_vec((uint64_t)T * K, 1.0f);
        ds4_gpu_tensor *gxT = upload(xT, (uint64_t)T * K);
        ds4_gpu_tensor *gx1 = upload(xT, K);
        ds4_gpu_tensor *outT = upload(NULL, (uint64_t)T * E), *out1 = upload(NULL, E);
        int rc;
        if (cases[c].f16) {
            rc = ds4_gpu_matmul_f16_tensor(outT, a->base, a->size, w_off, K, E, gxT, T) &&
                 ds4_gpu_matmul_f16_tensor(out1, a->base, a->size, w_off, K, E, gx1, 1);
        } else {
            rc = ds4_gpu_qwen4_matmul_q8_0_tensor(outT, a->base, a->size, w_off, K, E, gxT, T) &&
                 ds4_gpu_qwen4_matmul_q8_0_tensor(out1, a->base, a->size, w_off, K, E, gx1, 1);
        }
        snprintf(name, sizeof(name), "%s E=%u K=%u: batch row == one row", cases[c].name, E, K);
        require_ok(rc, name);
        float *bT = download(outT, (uint64_t)T * E), *b1 = download(out1, E);
        require_ok(memcmp(bT, b1, (size_t)E * sizeof(float)) == 0, name);
        printf("ok: %s\n", name);
        free(b1); free(bT);
        ds4_gpu_tensor_free(out1); ds4_gpu_tensor_free(outT);
        ds4_gpu_tensor_free(gx1); ds4_gpu_tensor_free(gxT);
        free(xT);
    }
    ds4_gpu_set_verify_rows_exact(cap_before);
}

static void test_q4_draft_head(arena_t *a, uint32_t rows, uint32_t K) {
    double *shadow;
    const uint64_t w_off = arena_q8_0(a, rows, K, &shadow, 0.05f);
    const uint64_t blocks = (uint64_t)rows * (K / 32u);
    const uint8_t *q8 = (const uint8_t *)a->base + w_off;
    uint8_t *ref = malloc(blocks * 18u);
    double *wq4 = malloc((uint64_t)rows * K * sizeof(double));
    for (uint64_t b = 0; b < blocks; b++) {
        const uint8_t *src = q8 + b * 34u;
        uint16_t h; memcpy(&h, src, 2);
        const float d8 = f16_to_f32(h);
        float x[32], amax = 0.0f, vmax = 0.0f;
        for (int j = 0; j < 32; j++) {
            x[j] = d8 * (float)(int8_t)src[2 + j];
            if (fabsf(x[j]) > amax) { amax = fabsf(x[j]); vmax = x[j]; }
        }
        const float d = vmax / -8.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
        const uint16_t dh = f32_to_f16(d);
        uint8_t *dst = ref + b * 18u;
        memcpy(dst, &dh, 2);
        const double dd = f16_to_f32(dh);
        for (int j = 0; j < 16; j++) {
            const float x0 = x[j] * id, x1 = x[j + 16] * id;
            int q0 = (int)(x0 + 8.5f), q1 = (int)(x1 + 8.5f);
            if (q0 > 15) q0 = 15;
            if (q1 > 15) q1 = 15;
            dst[2 + j] = (uint8_t)(q0 | (q1 << 4));
            wq4[b * 32 + j] = dd * (q0 - 8);
            wq4[b * 32 + 16 + j] = dd * (q1 - 8);
        }
    }
    ds4_gpu_tensor *head = ds4_gpu_tensor_alloc(blocks * 18u);
    require_ok(head != NULL && ds4_gpu_tensor_write(head, 0, ref, blocks * 18u), "q4 head upload");
    char name[96];
    float *x = rand_vec(K, 1.0f);
    double *out_ref = malloc(rows * sizeof(double));
    for (uint32_t r = 0; r < rows; r++) {
        double acc = 0.0;
        for (uint32_t k = 0; k < K; k++) acc += wq4[(uint64_t)r * K + k] * x[k];
        out_ref[r] = acc;
    }
    ds4_gpu_tensor *gx = upload(x, K), *gout = upload(NULL, rows);
    require_ok(ds4_gpu_core_matvec_q4_0_weights_tensor(gout, head, K, rows, gx), "q4_0 head matvec");
    snprintf(name, sizeof(name), "q4 draft head rows=%u K=%u: matvec", rows, K);
    check_tensor(name, gout, out_ref, rows, 2e-4);
    ds4_gpu_tensor_free(gout); ds4_gpu_tensor_free(gx); ds4_gpu_tensor_free(head);
    free(out_ref); free(x); free(wq4); free(ref); free(shadow);
}

static void gdn_reference(uint32_t Hk, uint32_t Hv, uint32_t D, uint32_t K, uint32_t T,
                          const float *qkv_in, const float *z, const float *ab_in,
                          const double *conv_w, const double *ssm_a, const double *dt, const double *norm_w,
                          double *state, double *hist, double *out) {
    const uint32_t kd = Hk * D, vd = Hv * D, C = 2 * kd + vd;
    double *conv = malloc(C * sizeof(double));
    for (uint32_t t = 0; t < T; t++) {
        for (uint32_t c = 0; c < C; c++) {
            double acc = conv_w[c * K + (K - 1)] * qkv_in[t * C + c];
            for (uint32_t k = 0; k + 1 < K; k++) acc += conv_w[c * K + k] * hist[k * C + c];
            conv[c] = silu_d(acc);
        }
        for (uint32_t k = 0; k + 2 < K; k++) memcpy(hist + k * C, hist + (k + 1) * C, C * sizeof(double));
        for (uint32_t c = 0; c < C; c++) hist[(K - 2) * C + c] = qkv_in[t * C + c];
        for (uint32_t h = 0; h < Hk; h++) {
            double sq = 0.0, sk = 0.0;
            for (uint32_t i = 0; i < D; i++) { sq += conv[h * D + i] * conv[h * D + i]; sk += conv[kd + h * D + i] * conv[kd + h * D + i]; }
            const double qs = 1.0 / sqrt(sq + 1e-6) / sqrt((double)D), ks = 1.0 / sqrt(sk + 1e-6);
            for (uint32_t i = 0; i < D; i++) { conv[h * D + i] *= qs; conv[kd + h * D + i] *= ks; }
        }
        for (uint32_t j = 0; j < Hv; j++) {
            const uint32_t kh = j % Hk;
            const double g = exp(ssm_a[j] * softplus_d((double)ab_in[t * 2 * Hv + j] + dt[j]));
            const double beta = sigmoid_d(ab_in[t * 2 * Hv + Hv + j]);
            double *S = state + (uint64_t)j * D * D;
            const double *q = conv + kh * D, *k = conv + kd + kh * D, *v = conv + 2 * kd + j * D;
            double o[128];
            for (uint32_t dv = 0; dv < D; dv++) {
                double u = 0.0;
                for (uint32_t dk = 0; dk < D; dk++) { S[dv * D + dk] *= g; u += S[dv * D + dk] * k[dk]; }
                const double delta = (v[dv] - u) * beta;
                double acc = 0.0;
                for (uint32_t dk = 0; dk < D; dk++) { S[dv * D + dk] += k[dk] * delta; acc += S[dv * D + dk] * q[dk]; }
                o[dv] = acc;
            }
            double ss = 0.0;
            for (uint32_t dv = 0; dv < D; dv++) ss += o[dv] * o[dv];
            const double r = 1.0 / sqrt(ss / D + 1e-6);
            for (uint32_t dv = 0; dv < D; dv++)
                out[((uint64_t)t * Hv + j) * D + dv] = o[dv] * r * norm_w[dv] * sigmoid_d(z[((uint64_t)t * Hv + j) * D + dv]);
        }
    }
    free(conv);
}

static void test_gdn(arena_t *a, uint32_t Hk, uint32_t Hv, uint32_t D, uint32_t T) {
    const uint32_t K = 4, kd = Hk * D, vd = Hv * D, C = 2 * kd + vd;
    double *conv_w, *ssm_a, *dt, *norm_w;
    const uint64_t conv_off = arena_f32(a, (uint64_t)C * K, &conv_w, -0.5f, 0.5f);
    const uint64_t a_off = arena_f32(a, Hv, &ssm_a, -8.0f, -0.1f);
    const uint64_t dt_off = arena_f32(a, Hv, &dt, 0.2f, 1.5f);
    const uint64_t norm_off = arena_f32(a, D, &norm_w, 0.8f, 1.2f);
    float *qkv = rand_vec((uint64_t)T * C, 1.0f);
    float *z = rand_vec((uint64_t)T * vd, 1.0f);
    const uint32_t E = 2560;
    double *alpha_w, *beta_w;
    const uint64_t alpha_off = arena_q8_0(a, Hv, E, &alpha_w, 0.05f);
    const uint64_t beta_off = arena_q8_0(a, Hv, E, &beta_w, 0.05f);
    float *mixed = rand_vec((uint64_t)T * E, 1.0f);
    float *ab = malloc((uint64_t)T * 2 * Hv * sizeof(float));
    for (uint32_t t = 0; t < T; t++) {
        for (uint32_t j = 0; j < Hv; j++) {
            double sa = 0.0, sb = 0.0;
            for (uint32_t i = 0; i < E; i++) {
                sa += alpha_w[(uint64_t)j * E + i] * mixed[(uint64_t)t * E + i];
                sb += beta_w[(uint64_t)j * E + i] * mixed[(uint64_t)t * E + i];
            }
            ab[(uint64_t)t * 2 * Hv + j] = (float)sa;
            ab[(uint64_t)t * 2 * Hv + Hv + j] = (float)sb;
        }
    }
    float *av = malloc((uint64_t)T * Hv * sizeof(float)), *bv = malloc((uint64_t)T * Hv * sizeof(float));
    for (uint32_t t = 0; t < T; t++) {
        memcpy(av + (uint64_t)t * Hv, ab + (uint64_t)t * 2 * Hv, Hv * sizeof(float));
        memcpy(bv + (uint64_t)t * Hv, ab + (uint64_t)t * 2 * Hv + Hv, Hv * sizeof(float));
    }
    float *state0 = rand_vec((uint64_t)Hv * D * D, 0.1f);
    float *hist0 = rand_vec((uint64_t)(K - 1) * C, 1.0f);

    double *ref_state = malloc((uint64_t)Hv * D * D * sizeof(double));
    double *ref_hist = malloc((uint64_t)(K - 1) * C * sizeof(double));
    double *ref_out = malloc((uint64_t)T * vd * sizeof(double));
    for (uint64_t i = 0; i < (uint64_t)Hv * D * D; i++) ref_state[i] = state0[i];
    for (uint64_t i = 0; i < (uint64_t)(K - 1) * C; i++) ref_hist[i] = hist0[i];
    double *snap_state = malloc((uint64_t)Hv * D * D * sizeof(double));
    double *snap_hist = malloc((uint64_t)(K - 1) * C * sizeof(double));
    double *snap2_state = malloc((uint64_t)Hv * D * D * sizeof(double));
    double *snap2_hist = malloc((uint64_t)(K - 1) * C * sizeof(double));
    double *snap3_state = malloc((uint64_t)Hv * D * D * sizeof(double));
    double *snap3_hist = malloc((uint64_t)(K - 1) * C * sizeof(double));
    memcpy(snap_state, ref_state, (uint64_t)Hv * D * D * sizeof(double));
    memcpy(snap_hist, ref_hist, (uint64_t)(K - 1) * C * sizeof(double));
    gdn_reference(Hk, Hv, D, K, 1, qkv, z, ab, conv_w, ssm_a, dt, norm_w, snap_state, snap_hist, ref_out);
    for (uint64_t i = 0; i < (uint64_t)Hv * D * D; i++) snap2_state[i] = state0[i];
    for (uint64_t i = 0; i < (uint64_t)(K - 1) * C; i++) snap2_hist[i] = hist0[i];
    gdn_reference(Hk, Hv, D, K, 2, qkv, z, ab, conv_w, ssm_a, dt, norm_w, snap2_state, snap2_hist, ref_out);
    for (uint64_t i = 0; i < (uint64_t)Hv * D * D; i++) snap3_state[i] = state0[i];
    for (uint64_t i = 0; i < (uint64_t)(K - 1) * C; i++) snap3_hist[i] = hist0[i];
    gdn_reference(Hk, Hv, D, K, 3, qkv, z, ab, conv_w, ssm_a, dt, norm_w, snap3_state, snap3_hist, ref_out);
    gdn_reference(Hk, Hv, D, K, T, qkv, z, ab, conv_w, ssm_a, dt, norm_w, ref_state, ref_hist, ref_out);

    char name[96];
    for (int mode = 0; mode < 3; mode++) {
        ds4_gpu_tensor *gqkv = upload(qkv, (uint64_t)T * C);
        ds4_gpu_tensor *gz = upload(z, (uint64_t)T * vd);
        ds4_gpu_tensor *ga = upload(av, (uint64_t)T * Hv);
        ds4_gpu_tensor *gb = upload(bv, (uint64_t)T * Hv);
        ds4_gpu_tensor *gstate = upload(state0, (uint64_t)Hv * D * D);
        ds4_gpu_tensor *ghist = upload(hist0, (uint64_t)(K - 1) * C);
        ds4_gpu_tensor *gout = upload(NULL, (uint64_t)T * vd);
        ds4_gpu_tensor *gmixed = upload(mixed, (uint64_t)T * E);
        ds4_gpu_tensor *gsnap_state = mode == 2 ? upload(NULL, (uint64_t)Hv * D * D) : NULL;
        ds4_gpu_tensor *gsnap_hist = mode == 2 ? upload(NULL, (uint64_t)(K - 1) * C) : NULL;
        ds4_gpu_tensor *gsnap2_state = mode == 2 ? upload(NULL, (uint64_t)Hv * D * D) : NULL;
        ds4_gpu_tensor *gsnap2_hist = mode == 2 ? upload(NULL, (uint64_t)(K - 1) * C) : NULL;
        ds4_gpu_tensor *gsnap3_state = mode == 2 ? upload(NULL, (uint64_t)Hv * D * D) : NULL;
        ds4_gpu_tensor *gsnap3_hist = mode == 2 ? upload(NULL, (uint64_t)(K - 1) * C) : NULL;
        const uint32_t base_step = mode == 0 ? T : mode == 1 ? 1 : 2;
        for (uint32_t t0 = 0; t0 < T; t0 += base_step) {
            const uint32_t step = t0 + base_step <= T ? base_step : T - t0;
            ds4_gpu_tensor *vqkv = ds4_gpu_tensor_view(gqkv, (uint64_t)t0 * C * 4, (uint64_t)step * C * 4);
            ds4_gpu_tensor *va = ds4_gpu_tensor_view(ga, (uint64_t)t0 * Hv * 4, (uint64_t)step * Hv * 4);
            ds4_gpu_tensor *vb = ds4_gpu_tensor_view(gb, (uint64_t)t0 * Hv * 4, (uint64_t)step * Hv * 4);
            ds4_gpu_tensor *vz = ds4_gpu_tensor_view(gz, (uint64_t)t0 * vd * 4, (uint64_t)step * vd * 4);
            ds4_gpu_tensor *vout = ds4_gpu_tensor_view(gout, (uint64_t)t0 * vd * 4, (uint64_t)step * vd * 4);
            if (mode == 2) {
                ds4_gpu_tensor *vm = ds4_gpu_tensor_view(gmixed, (uint64_t)t0 * E * 4, (uint64_t)step * E * 4);
                require_ok(ds4_gpu_qwen4_gdn_front_tensor(vqkv, ghist, vm, va, vb, a->base, a->size, conv_off, alpha_off, beta_off,
                                                          a_off, dt_off, 8u, step, Hk, Hv, D, K, E,
                                                          t0 == 0 ? gsnap_hist : NULL, 0u,
                                                          t0 == 0 ? gsnap2_hist : NULL, 1u,
                                                          t0 == 2 ? gsnap3_hist : NULL, 0u), "gdn front");
                ds4_gpu_tensor_free(vm);
            } else {
                require_ok(ds4_gpu_qwen4_conv_stream_tensor(vqkv, ghist, a->base, a->size, conv_off, step, C, K, true), "gdn conv");
                require_ok(ds4_gpu_qwen4_gdn_prep_tensor(vqkv, va, vb, a->base, a->size, a_off, dt_off, step, Hk, Hv, D), "gdn prep");
            }
            require_ok(ds4_gpu_qwen4_gdn_scan_tensor(vout, gstate, vqkv, va, vb, step, Hk, Hv, D,
                                                     t0 == 0 ? gsnap_state : NULL, 0u,
                                                     t0 == 0 ? gsnap2_state : NULL, 1u,
                                                     t0 == 2 ? gsnap3_state : NULL, 0u), "gdn scan");
            require_ok(ds4_gpu_qwen4_gdn_out_tensor(vout, vz, a->base, a->size, norm_off, step, Hv, D, 1e-6f, NULL, 0u),
                       "gdn out");
            ds4_gpu_tensor_free(vout); ds4_gpu_tensor_free(vz); ds4_gpu_tensor_free(vb); ds4_gpu_tensor_free(va); ds4_gpu_tensor_free(vqkv);
        }
        const char *mname = mode == 0 ? "chunk" : mode == 1 ? "decode" : "fused";
        snprintf(name, sizeof(name), "gdn %u/%u/%u T=%u %s: output", Hk, Hv, D, T, mname);
        check_tensor(name, gout, ref_out, (uint64_t)T * vd, 5e-5);
        snprintf(name, sizeof(name), "gdn %u/%u/%u T=%u %s: state", Hk, Hv, D, T, mname);
        check_tensor(name, gstate, ref_state, (uint64_t)Hv * D * D, 5e-5);
        snprintf(name, sizeof(name), "gdn %u/%u/%u T=%u %s: conv history", Hk, Hv, D, T, mname);
        check_tensor(name, ghist, ref_hist, (uint64_t)(K - 1) * C, 1e-6);
        if (mode == 2) {
            snprintf(name, sizeof(name), "gdn %u/%u/%u T=%u: first-row state snapshot", Hk, Hv, D, T);
            check_tensor(name, gsnap_state, snap_state, (uint64_t)Hv * D * D, 5e-5);
            snprintf(name, sizeof(name), "gdn %u/%u/%u T=%u: first-row history snapshot", Hk, Hv, D, T);
            check_tensor(name, gsnap_hist, snap_hist, (uint64_t)(K - 1) * C, 1e-6);
            snprintf(name, sizeof(name), "gdn %u/%u/%u T=%u: second-row state snapshot", Hk, Hv, D, T);
            check_tensor(name, gsnap2_state, snap2_state, (uint64_t)Hv * D * D, 5e-5);
            snprintf(name, sizeof(name), "gdn %u/%u/%u T=%u: second-row history snapshot", Hk, Hv, D, T);
            check_tensor(name, gsnap2_hist, snap2_hist, (uint64_t)(K - 1) * C, 1e-6);
            snprintf(name, sizeof(name), "gdn %u/%u/%u T=%u: third-row state snapshot", Hk, Hv, D, T);
            check_tensor(name, gsnap3_state, snap3_state, (uint64_t)Hv * D * D, 5e-5);
            snprintf(name, sizeof(name), "gdn %u/%u/%u T=%u: third-row history snapshot", Hk, Hv, D, T);
            check_tensor(name, gsnap3_hist, snap3_hist, (uint64_t)(K - 1) * C, 1e-6);
        }
        ds4_gpu_tensor_free(gsnap3_hist); ds4_gpu_tensor_free(gsnap3_state);
        ds4_gpu_tensor_free(gsnap2_hist); ds4_gpu_tensor_free(gsnap2_state);
        ds4_gpu_tensor_free(gsnap_hist); ds4_gpu_tensor_free(gsnap_state);
        ds4_gpu_tensor_free(gmixed);
        ds4_gpu_tensor_free(gout); ds4_gpu_tensor_free(ghist); ds4_gpu_tensor_free(gstate);
        ds4_gpu_tensor_free(gb); ds4_gpu_tensor_free(ga); ds4_gpu_tensor_free(gz); ds4_gpu_tensor_free(gqkv);
    }
    for (uint32_t split = 0; split < 2u && Hv > Hk; split++) {
        const uint32_t vh0 = split == 0 ? 0u : Hk, nv = split == 0 ? Hk : Hv - Hk;
        const uint32_t qk = 2 * kd, vl = nv * D, Cl = qk + vl;
        float *hqk = malloc((uint64_t)(K - 1) * qk * sizeof(float));
        float *hv = malloc((uint64_t)(K - 1) * vl * sizeof(float));
        for (uint32_t r = 0; r + 1 < K; r++) {
            memcpy(hqk + (uint64_t)r * qk, hist0 + (uint64_t)r * C, qk * sizeof(float));
            memcpy(hv + (uint64_t)r * vl, hist0 + (uint64_t)r * C + qk + (uint64_t)vh0 * D, vl * sizeof(float));
        }
        float *xqk = malloc((uint64_t)T * qk * sizeof(float)), *xv = malloc((uint64_t)T * vl * sizeof(float));
        float *zl = malloc((uint64_t)T * vl * sizeof(float));
        float *al = malloc((uint64_t)T * nv * sizeof(float)), *bl = malloc((uint64_t)T * nv * sizeof(float));
        for (uint32_t t = 0; t < T; t++) {
            memcpy(xqk + (uint64_t)t * qk, qkv + (uint64_t)t * C, qk * sizeof(float));
            memcpy(xv + (uint64_t)t * vl, qkv + (uint64_t)t * C + qk + (uint64_t)vh0 * D, vl * sizeof(float));
            memcpy(zl + (uint64_t)t * vl, z + (uint64_t)t * vd + (uint64_t)vh0 * D, vl * sizeof(float));
            memcpy(al + (uint64_t)t * nv, av + (uint64_t)t * Hv + vh0, nv * sizeof(float));
            memcpy(bl + (uint64_t)t * nv, bv + (uint64_t)t * Hv + vh0, nv * sizeof(float));
        }
        ds4_gpu_tensor *gxqk = upload(xqk, (uint64_t)T * qk), *gxv = upload(xv, (uint64_t)T * vl);
        ds4_gpu_tensor *ghist = upload(NULL, (uint64_t)(K - 1) * Cl);
        require_ok(ds4_gpu_tensor_write(ghist, 0, hqk, (uint64_t)(K - 1) * qk * sizeof(float)) &&
                   ds4_gpu_tensor_write(ghist, (uint64_t)(K - 1) * qk * sizeof(float), hv,
                                        (uint64_t)(K - 1) * vl * sizeof(float)), "split history write");
        ds4_gpu_tensor *gstate = upload(state0 + (uint64_t)vh0 * D * D, (uint64_t)nv * D * D);
        ds4_gpu_tensor *gqkv = upload(NULL, (uint64_t)T * Cl);
        ds4_gpu_tensor *gz = upload(zl, (uint64_t)T * vl), *gout = upload(NULL, (uint64_t)T * vl);
        ds4_gpu_tensor *ga = upload(al, (uint64_t)T * nv), *gb = upload(bl, (uint64_t)T * nv);
        ds4_gpu_tensor *snaps[3] = {
            upload(NULL, (uint64_t)(K - 1) * Cl), upload(NULL, (uint64_t)(K - 1) * Cl),
            upload(NULL, (uint64_t)(K - 1) * Cl),
        };
        ds4_gpu_tensor *ssnaps[3] = {
            upload(NULL, (uint64_t)nv * D * D), upload(NULL, (uint64_t)nv * D * D),
            upload(NULL, (uint64_t)nv * D * D),
        };
        const uint64_t v_tap0 = (uint64_t)(qk + vh0 * D) * K * sizeof(float);
        require_ok(ds4_gpu_begin_commands(), "split batch");
        uint32_t done = 0;
        for (uint32_t r = 0; r <= 3u; r++) {
            const uint32_t end = r < 3u ? r + 1u : T;
            if (end > T || end <= done) continue;
            ds4_gpu_tensor *hq = ds4_gpu_tensor_view(ghist, 0, (uint64_t)(K - 1) * qk * 4);
            ds4_gpu_tensor *hvv = ds4_gpu_tensor_view(ghist, (uint64_t)(K - 1) * qk * 4, (uint64_t)(K - 1) * vl * 4);
            ds4_gpu_tensor *vq = ds4_gpu_tensor_view(gxqk, (uint64_t)done * qk * 4, (uint64_t)(end - done) * qk * 4);
            ds4_gpu_tensor *vv = ds4_gpu_tensor_view(gxv, (uint64_t)done * vl * 4, (uint64_t)(end - done) * vl * 4);
            require_ok(ds4_gpu_qwen4_conv_stream_tensor(vq, hq, a->base, a->size, conv_off, end - done, qk, K, true) &&
                       ds4_gpu_qwen4_conv_stream_tensor(vv, hvv, a->base, a->size, conv_off + v_tap0,
                                                        end - done, vl, K, true), "split conv");
            ds4_gpu_tensor_free(vv); ds4_gpu_tensor_free(vq); ds4_gpu_tensor_free(hvv); ds4_gpu_tensor_free(hq);
            if (r < 3u) require_ok(ds4_gpu_tensor_copy(snaps[r], 0, ghist, 0, (uint64_t)(K - 1) * Cl * 4), "split snapshot");
            done = end;
        }
        require_ok(ds4_gpu_core_concat_rows_tensor(gqkv, gxqk, gxv, T, qk, vl), "split concat");
        require_ok(ds4_gpu_qwen4_gdn_prep_tensor(gqkv, ga, gb, a->base, a->size, a_off + (uint64_t)vh0 * 4,
                                                 dt_off + (uint64_t)vh0 * 4, T, Hk, nv, D), "split prep");
        require_ok(ds4_gpu_qwen4_gdn_scan_tensor(gout, gstate, gqkv, ga, gb, T, Hk, nv, D,
                                                 ssnaps[0], 0u, ssnaps[1], 1u, ssnaps[2], 2u), "split scan");
        require_ok(ds4_gpu_qwen4_gdn_out_tensor(gout, gz, a->base, a->size, norm_off, T, nv, D, 1e-6f, NULL, 0u),
                   "split out");
        require_ok(ds4_gpu_end_commands(), "split batch end");
        double *want = malloc((uint64_t)T * vl * sizeof(double));
        for (uint32_t t = 0; t < T; t++)
            for (uint32_t i = 0; i < vl; i++)
                want[(uint64_t)t * vl + i] = ref_out[(uint64_t)t * vd + (uint64_t)vh0 * D + i];
        snprintf(name, sizeof(name), "gdn %u/%u/%u T=%u split v %u+%u: output", Hk, Hv, D, T, vh0, nv);
        check_tensor(name, gout, want, (uint64_t)T * vl, 5e-5);
        free(want);
        const double *refs[4] = { ref_state, snap_state, snap2_state, snap3_state };
        ds4_gpu_tensor *got_states[4] = { gstate, ssnaps[0], ssnaps[1], ssnaps[2] };
        const double *ref_hists[4] = { ref_hist, snap_hist, snap2_hist, snap3_hist };
        ds4_gpu_tensor *got_hists[4] = { ghist, snaps[0], snaps[1], snaps[2] };
        for (uint32_t k = 0; k < 4u; k++) {
            if (k > 0 && k > T) continue;
            snprintf(name, sizeof(name), "gdn %u/%u/%u T=%u split v %u+%u: state %u", Hk, Hv, D, T, vh0, nv, k);
            check_tensor(name, got_states[k], refs[k] + (uint64_t)vh0 * D * D, (uint64_t)nv * D * D, 5e-5);
            double *hwant = malloc((uint64_t)(K - 1) * Cl * sizeof(double));
            for (uint32_t r = 0; r + 1 < K; r++) {
                for (uint32_t c = 0; c < qk; c++)
                    hwant[(uint64_t)r * qk + c] = ref_hists[k][(uint64_t)r * C + c];
                for (uint32_t c = 0; c < vl; c++)
                    hwant[(uint64_t)(K - 1) * qk + (uint64_t)r * vl + c] =
                        ref_hists[k][(uint64_t)r * C + qk + (uint64_t)vh0 * D + c];
            }
            snprintf(name, sizeof(name), "gdn %u/%u/%u T=%u split v %u+%u: history %u", Hk, Hv, D, T, vh0, nv, k);
            check_tensor(name, got_hists[k], hwant, (uint64_t)(K - 1) * Cl, 1e-6);
            free(hwant);
        }
        for (uint32_t k = 0; k < 3u; k++) { ds4_gpu_tensor_free(snaps[k]); ds4_gpu_tensor_free(ssnaps[k]); }
        ds4_gpu_tensor_free(gb); ds4_gpu_tensor_free(ga); ds4_gpu_tensor_free(gout); ds4_gpu_tensor_free(gz);
        ds4_gpu_tensor_free(gqkv); ds4_gpu_tensor_free(gstate); ds4_gpu_tensor_free(ghist);
        ds4_gpu_tensor_free(gxv); ds4_gpu_tensor_free(gxqk);
        free(bl); free(al); free(zl); free(xv); free(xqk); free(hv); free(hqk);
    }
    free(bv); free(av);
    free(snap3_hist); free(snap3_state); free(snap2_hist); free(snap2_state);
    free(snap_hist); free(snap_state);
    free(ref_out); free(ref_hist); free(ref_state); free(hist0); free(state0); free(ab); free(z); free(qkv);
    free(conv_w); free(ssm_a); free(dt); free(norm_w);
    free(mixed); free(alpha_w); free(beta_w);
}
static void check_bits(const char *what, const ds4_gpu_tensor *t, const float *want, uint64_t n) {
    float *got = download(t, n);
    for (uint64_t i = 0; i < n; i++) {
        if (memcmp(&got[i], &want[i], sizeof(float)) != 0) {
            fprintf(stderr, "%s parts at %llu: want %a got %a\n", what,
                    (unsigned long long)i, want[i], got[i]);
            require_ok(0, what);
        }
    }
    free(got);
}

static void linear_one_row(arena_t *a, uint32_t row, uint32_t Hk, uint32_t Hv, uint32_t D,
                           const ds4_gpu_tensor *gqkv, const ds4_gpu_tensor *gga, const ds4_gpu_tensor *ggb,
                           ds4_gpu_tensor *gstate, ds4_gpu_tensor *ghist, ds4_gpu_tensor *gout,
                           const ds4_gpu_tensor *gz, float *scan_out, const uint64_t conv_off,
                           const uint64_t a_off, const uint64_t dt_off, const uint64_t norm_off) {
    const uint32_t K = 4, kd = Hk * D, vd = Hv * D, C = 2 * kd + vd;
    ds4_gpu_tensor *vqkv = ds4_gpu_tensor_view(gqkv, (uint64_t)row * C * 4, (uint64_t)C * 4);
    ds4_gpu_tensor *va = ds4_gpu_tensor_view(gga, (uint64_t)row * Hv * 4, (uint64_t)Hv * 4);
    ds4_gpu_tensor *vb = ds4_gpu_tensor_view(ggb, (uint64_t)row * Hv * 4, (uint64_t)Hv * 4);
    ds4_gpu_tensor *vout = ds4_gpu_tensor_view(gout, 0, (uint64_t)vd * 4);
    ds4_gpu_tensor *vz = ds4_gpu_tensor_view((ds4_gpu_tensor *)gz, (uint64_t)row * vd * 4, (uint64_t)vd * 4);
    require_ok(ds4_gpu_qwen4_conv_stream_tensor(vqkv, ghist, a->base, a->size, conv_off, 1u, C, K, true),
               "one-row conv");
    require_ok(ds4_gpu_qwen4_gdn_prep_tensor(vqkv, va, vb, a->base, a->size, a_off, dt_off, 1u, Hk, Hv, D),
               "one-row prep");
    require_ok(ds4_gpu_qwen4_gdn_scan_tensor(vout, gstate, vqkv, va, vb, 1u, Hk, Hv, D,
                                             NULL, 0u, NULL, 1u, NULL, 2u), "one-row scan");
    if (scan_out) require_ok(ds4_gpu_tensor_read(vout, 0, scan_out, vd * 4), "one-row scan capture");
    require_ok(ds4_gpu_qwen4_gdn_out_tensor(vout, vz, a->base, a->size, norm_off, 1u, Hv, D, 1e-6f, NULL, 0u),
               "one-row out");
    ds4_gpu_tensor_free(vz); ds4_gpu_tensor_free(vout);
    ds4_gpu_tensor_free(vb); ds4_gpu_tensor_free(va); ds4_gpu_tensor_free(vqkv);
}

static void check_linear_rows_exact(arena_t *a, uint32_t Hk, uint32_t Hv, uint32_t D) {
    const uint32_t K = 4, kd = Hk * D, vd = Hv * D, C = 2 * kd + vd, T = 2;
    const uint64_t hist_n = (uint64_t)(K - 1) * C, state_n = (uint64_t)Hv * D * D;
    double *conv_w, *ssm_a, *dt, *norm_w;
    const uint64_t conv_off = arena_f32(a, (uint64_t)C * K, &conv_w, -0.5f, 0.5f);
    const uint64_t a_off = arena_f32(a, Hv, &ssm_a, -8.0f, -0.1f);
    const uint64_t dt_off = arena_f32(a, Hv, &dt, 0.2f, 1.5f);
    const uint64_t norm_off = arena_f32(a, D, &norm_w, 0.8f, 1.2f);
    float *qkv = rand_vec((uint64_t)T * C, 1.0f);
    float *ga = rand_vec((uint64_t)T * Hv, 1.0f), *gb = rand_vec((uint64_t)T * Hv, 1.0f);
    float *state0 = rand_vec(state_n, 0.1f);
    float *hist0 = rand_vec(hist_n, 1.0f);
    float *want_out[2] = {malloc((uint64_t)vd * sizeof(float)), malloc((uint64_t)vd * sizeof(float))};
    float *want_state[2] = {malloc(state_n * sizeof(float)), malloc(state_n * sizeof(float))};
    float *want_hist[2] = {malloc(hist_n * sizeof(float)), malloc(hist_n * sizeof(float))};
    float *want_out2 = malloc((uint64_t)vd * sizeof(float));
    float *want_qkv = malloc((uint64_t)T * C * sizeof(float));
    float *want_scan2 = malloc((uint64_t)vd * sizeof(float));
    float *want_state2 = malloc(state_n * sizeof(float));
    float *want_hist2 = malloc(hist_n * sizeof(float));
    char name[96];

    {
        ds4_gpu_tensor *gout = upload(NULL, (uint64_t)vd);
        ds4_gpu_tensor *gz = upload(qkv, (uint64_t)T * vd);
        ds4_gpu_tensor *gstate = upload(state0, state_n), *ghist = upload(hist0, hist_n);
        for (uint32_t row = 0; row < T; row++) {
            ds4_gpu_tensor *gqkv = upload(qkv, (uint64_t)T * C);
            ds4_gpu_tensor *gga = upload(ga, (uint64_t)T * Hv), *ggb = upload(gb, (uint64_t)T * Hv);
            require_ok(ds4_gpu_tensor_write(gstate, 0, state0, state_n * 4) &&
                       ds4_gpu_tensor_write(ghist, 0, hist0, hist_n * 4), "one-row reset");
            linear_one_row(a, row, Hk, Hv, D, gqkv, gga, ggb, gstate, ghist, gout, gz, NULL,
                           conv_off, a_off, dt_off, norm_off);
            require_ok(ds4_gpu_tensor_read(gout, 0, want_out[row], vd * 4) &&
                       ds4_gpu_tensor_read(gstate, 0, want_state[row], state_n * 4) &&
                       ds4_gpu_tensor_read(ghist, 0, want_hist[row], hist_n * 4), "one-row read");
            ds4_gpu_tensor_free(ggb); ds4_gpu_tensor_free(gga); ds4_gpu_tensor_free(gqkv);
        }
        ds4_gpu_tensor *gqkv = upload(qkv, (uint64_t)T * C);
        ds4_gpu_tensor *gga = upload(ga, (uint64_t)T * Hv), *ggb = upload(gb, (uint64_t)T * Hv);
        require_ok(ds4_gpu_tensor_write(gstate, 0, state0, state_n * 4) &&
                   ds4_gpu_tensor_write(ghist, 0, hist0, hist_n * 4), "one-row reset");
        linear_one_row(a, 0, Hk, Hv, D, gqkv, gga, ggb, gstate, ghist, gout, gz, NULL,
                       conv_off, a_off, dt_off, norm_off);
        linear_one_row(a, 1, Hk, Hv, D, gqkv, gga, ggb, gstate, ghist, gout, gz, want_scan2,
                       conv_off, a_off, dt_off, norm_off);
        require_ok(ds4_gpu_tensor_read(gqkv, 0, want_qkv, (uint64_t)T * C * 4) &&
                   ds4_gpu_tensor_read(gout, 0, want_out2, vd * 4) &&
                   ds4_gpu_tensor_read(gstate, 0, want_state2, state_n * 4) &&
                   ds4_gpu_tensor_read(ghist, 0, want_hist2, hist_n * 4), "one-row second read");
        ds4_gpu_tensor_free(ghist); ds4_gpu_tensor_free(gstate); ds4_gpu_tensor_free(gz);
        ds4_gpu_tensor_free(gout); ds4_gpu_tensor_free(ggb); ds4_gpu_tensor_free(gga); ds4_gpu_tensor_free(gqkv);
    }

    {
        ds4_gpu_tensor *gqkv = upload(qkv, (uint64_t)T * C);
        ds4_gpu_tensor *gga = upload(ga, (uint64_t)T * Hv), *ggb = upload(gb, (uint64_t)T * Hv);
        ds4_gpu_tensor *gz = upload(qkv, (uint64_t)T * vd);
        ds4_gpu_tensor *gout = upload(NULL, (uint64_t)T * vd);
        ds4_gpu_tensor *gstate = upload(NULL, 2u * state_n), *ghist = upload(NULL, 2u * hist_n);
        const uint32_t slots[2] = {0u, 1u};
        for (uint32_t slot = 0; slot < 2u; slot++) {
            require_ok(ds4_gpu_tensor_write(gstate, (uint64_t)slot * state_n * 4, state0, state_n * 4) &&
                       ds4_gpu_tensor_write(ghist, (uint64_t)slot * hist_n * 4, hist0, hist_n * 4), "pool write");
        }
        require_ok(ds4_gpu_qwen4_conv_stream_rows_tensor(gqkv, ghist, a->base, a->size, conv_off, slots, T, C, K,
                                                         (uint32_t)hist_n, C, 1), "pooled conv");
        require_ok(ds4_gpu_qwen4_gdn_prep_tensor(gqkv, gga, ggb, a->base, a->size, a_off, dt_off, T, Hk, Hv, D),
                   "pooled prep");
        require_ok(ds4_gpu_qwen4_gdn_scan_rows_tensor(gout, gstate, gqkv, gga, ggb, slots, T, Hk, Hv, D,
                                                      (uint32_t)state_n, C, vd), "pooled scan");
        for (uint32_t t = 0; t < T; t++) {
            ds4_gpu_tensor *vout = ds4_gpu_tensor_view(gout, (uint64_t)t * vd * 4, (uint64_t)vd * 4);
            ds4_gpu_tensor *vz = ds4_gpu_tensor_view(gz, (uint64_t)t * vd * 4, (uint64_t)vd * 4);
            require_ok(ds4_gpu_qwen4_gdn_out_tensor(vout, vz, a->base, a->size, norm_off, 1u, Hv, D, 1e-6f, NULL, 0u),
                       "pooled out");
            snprintf(name, sizeof(name), "linear rows %u/%u/%u: pooled row %u output == one row", Hk, Hv, D, t);
            check_bits(name, vout, want_out[t], vd);
            ds4_gpu_tensor_free(vz); ds4_gpu_tensor_free(vout);
        }
        for (uint32_t slot = 0; slot < 2u; slot++) {
            ds4_gpu_tensor *vs = ds4_gpu_tensor_view(gstate, (uint64_t)slot * state_n * 4, state_n * 4);
            ds4_gpu_tensor *vh = ds4_gpu_tensor_view(ghist, (uint64_t)slot * hist_n * 4, hist_n * 4);
            snprintf(name, sizeof(name), "linear rows %u/%u/%u: pooled slot %u state == one row", Hk, Hv, D, slot);
            check_bits(name, vs, want_state[slot], state_n);
            snprintf(name, sizeof(name), "linear rows %u/%u/%u: pooled slot %u history == one row", Hk, Hv, D, slot);
            check_bits(name, vh, want_hist[slot], hist_n);
            ds4_gpu_tensor_free(vh); ds4_gpu_tensor_free(vs);
        }
        ds4_gpu_tensor_free(ghist); ds4_gpu_tensor_free(gstate); ds4_gpu_tensor_free(gout);
        ds4_gpu_tensor_free(gz); ds4_gpu_tensor_free(ggb); ds4_gpu_tensor_free(gga); ds4_gpu_tensor_free(gqkv);
    }

    for (int arm = 0; arm < 2; arm++) {
        const int spec = arm == 1;
        ds4_gpu_tensor *gqkv = upload(qkv, (uint64_t)T * C);
        ds4_gpu_tensor *gga = upload(ga, (uint64_t)T * Hv), *ggb = upload(gb, (uint64_t)T * Hv);
        ds4_gpu_tensor *gz = upload(qkv, (uint64_t)T * vd);
        ds4_gpu_tensor *gout = upload(NULL, (uint64_t)T * vd);
        ds4_gpu_tensor *gstate = upload(NULL, 2u * state_n), *ghist = upload(NULL, 2u * hist_n);
        for (uint32_t slot = 0; slot < 2u; slot++) {
            require_ok(ds4_gpu_tensor_write(gstate, (uint64_t)slot * state_n * 4, state0, state_n * 4) &&
                       ds4_gpu_tensor_write(ghist, (uint64_t)slot * hist_n * 4, hist0, hist_n * 4), "rows2 pool");
        }
        ds4_gpu_tensor *state_v[2] = {
            ds4_gpu_tensor_view(gstate, 0, state_n * 4),
            ds4_gpu_tensor_view(gstate, state_n * 4, state_n * 4) };
        ds4_gpu_tensor *hist_v[2] = {
            ds4_gpu_tensor_view(ghist, 0, hist_n * 4),
            ds4_gpu_tensor_view(ghist, hist_n * 4, hist_n * 4) };
        ds4_gpu_tensor *gsnap_state = spec ? upload(NULL, state_n) : NULL;
        ds4_gpu_tensor *gsnap_hist = spec ? upload(NULL, hist_n) : NULL;
        ds4_gpu_tensor *table = upload(NULL, 2u * DS4_GPU_QWEN4_GDN_ROW_SNAP2_BYTES / sizeof(float));
        ds4_gpu_qwen4_gdn_row rows[2] = {0};
        if (spec) {
            rows[0].state = state_v[0]; rows[0].hist = hist_v[0];
            rows[0].snap_state = gsnap_state; rows[0].snap_hist = gsnap_hist;
            rows[0].row0 = 0u; rows[0].n_tok = 2u;
        } else {
            rows[0].state = state_v[0]; rows[0].hist = hist_v[0]; rows[0].row0 = 0u; rows[0].n_tok = 1u;
            rows[1].state = state_v[1]; rows[1].hist = hist_v[1]; rows[1].row0 = 1u; rows[1].n_tok = 1u;
        }
        const uint32_t n_rows = spec ? 1u : 2u;
        require_ok(ds4_gpu_qwen4_gdn_rows_stage(table, 0u, rows, n_rows), "rows2 stage");
        require_ok(ds4_gpu_qwen4_conv_stream_rows2_tensor(gqkv, a->base, a->size, conv_off, table, 0u, rows,
                                                          n_rows, T, C, K, C, 1), "rows2 conv");
        require_ok(ds4_gpu_qwen4_gdn_prep_tensor(gqkv, gga, ggb, a->base, a->size, a_off, dt_off, T, Hk, Hv, D),
                   "rows2 prep");
        if (spec) {
            snprintf(name, sizeof(name), "linear rows %u/%u/%u: two-token conv+prep == one row", Hk, Hv, D);
            check_bits(name, gqkv, want_qkv, (uint64_t)T * C);
        }
        require_ok(ds4_gpu_qwen4_gdn_scan_rows2_tensor(gout, gqkv, gga, ggb, table, 0u, rows, n_rows, T,
                                                       Hk, Hv, D, C, vd), "rows2 scan");
        if (spec) {
            snprintf(name, sizeof(name), "linear rows %u/%u/%u: first-token state snapshot", Hk, Hv, D);
            check_bits(name, gsnap_state, want_state[0], state_n);
            snprintf(name, sizeof(name), "linear rows %u/%u/%u: first-token history snapshot", Hk, Hv, D);
            check_bits(name, gsnap_hist, want_hist[0], hist_n);
            ds4_gpu_tensor *v1 = ds4_gpu_tensor_view(gout, (uint64_t)vd * 4, (uint64_t)vd * 4);
            snprintf(name, sizeof(name), "linear rows %u/%u/%u: two-token scan row 1 == one row", Hk, Hv, D);
            check_bits(name, v1, want_scan2, vd);
            ds4_gpu_tensor_free(v1);
        }
        for (uint32_t t = 0; t < T; t++) {
            ds4_gpu_tensor *vout = ds4_gpu_tensor_view(gout, (uint64_t)t * vd * 4, (uint64_t)vd * 4);
            ds4_gpu_tensor *vz = ds4_gpu_tensor_view(gz, (uint64_t)t * vd * 4, (uint64_t)vd * 4);
            require_ok(ds4_gpu_qwen4_gdn_out_tensor(vout, vz, a->base, a->size, norm_off, 1u, Hv, D, 1e-6f, NULL, 0u),
                       "rows2 out");
            snprintf(name, sizeof(name), "linear rows %u/%u/%u: %s row %u output == one row", Hk, Hv, D,
                     spec ? "two-token entry" : "two one-token entries", t);
            check_bits(name, vout, spec ? (t == 0 ? want_out[0] : want_out2) : want_out[t], vd);
            ds4_gpu_tensor_free(vz); ds4_gpu_tensor_free(vout);
        }
        for (uint32_t slot = 0; slot < (spec ? 1u : 2u); slot++) {
            snprintf(name, sizeof(name), "linear rows %u/%u/%u: %s slot %u state == one row", Hk, Hv, D,
                     spec ? "two-token entry" : "two one-token entries", slot);
            check_bits(name, state_v[slot], spec ? want_state2 : want_state[slot], state_n);
            snprintf(name, sizeof(name), "linear rows %u/%u/%u: %s slot %u history == one row", Hk, Hv, D,
                     spec ? "two-token entry" : "two one-token entries", slot);
            check_bits(name, hist_v[slot], spec ? want_hist2 : want_hist[slot], hist_n);
        }
        if (spec) {
            snprintf(name, sizeof(name), "linear rows %u/%u/%u: first-token state snapshot", Hk, Hv, D);
            check_bits(name, gsnap_state, want_state[0], state_n);
            snprintf(name, sizeof(name), "linear rows %u/%u/%u: first-token history snapshot", Hk, Hv, D);
            check_bits(name, gsnap_hist, want_hist[0], hist_n);
        }
        ds4_gpu_tensor_free(table);
        ds4_gpu_tensor_free(hist_v[1]); ds4_gpu_tensor_free(hist_v[0]);
        ds4_gpu_tensor_free(state_v[1]); ds4_gpu_tensor_free(state_v[0]);
        ds4_gpu_tensor_free(gsnap_hist); ds4_gpu_tensor_free(gsnap_state);
        ds4_gpu_tensor_free(ghist); ds4_gpu_tensor_free(gstate); ds4_gpu_tensor_free(gout);
        ds4_gpu_tensor_free(gz); ds4_gpu_tensor_free(ggb); ds4_gpu_tensor_free(gga); ds4_gpu_tensor_free(gqkv);
    }
    free(want_scan2); free(want_qkv);
    free(want_hist2); free(want_state2); free(want_out2);
    for (int i = 0; i < 2; i++) { free(want_hist[i]); free(want_state[i]); free(want_out[i]); }
    free(hist0); free(state0); free(gb); free(ga); free(qkv);
    free(conv_w); free(ssm_a); free(dt); free(norm_w);
}

static void check_linear_front_rows_exact(arena_t *a, uint32_t wtype) {
    const uint32_t Hk = 16u, Hv = 48u, D = 128u, K = 4u, E = 2560u;
    const uint64_t C = 2u * (uint64_t)Hk * D + (uint64_t)Hv * D, hist_n = (uint64_t)(K - 1u) * C;
    const uint32_t poison_bits = 0x7fc0deadu;
    float poison;
    memcpy(&poison, &poison_bits, sizeof(poison));
    double *sh = NULL;
    const uint64_t conv_off = arena_f32(a, C * K, &sh, -0.5f, 0.5f); free(sh);
    const uint64_t a_off = arena_f32(a, Hv, &sh, -8.0f, -0.1f); free(sh);
    const uint64_t dt_off = arena_f32(a, Hv, &sh, 0.2f, 1.5f); free(sh);
    uint64_t alpha_off, beta_off;
    if (wtype == 8u) {
        alpha_off = arena_q8_0(a, Hv, E, &sh, 0.05f); free(sh);
        beta_off = arena_q8_0(a, Hv, E, &sh, 0.05f); free(sh);
    } else if (wtype == 0u) {
        alpha_off = arena_f32(a, (uint64_t)Hv * E, &sh, -0.05f, 0.05f); free(sh);
        beta_off = arena_f32(a, (uint64_t)Hv * E, &sh, -0.05f, 0.05f); free(sh);
    } else {
        alpha_off = arena_f16(a, (uint64_t)Hv * E, &sh, 0.05f); free(sh);
        beta_off = arena_f16(a, (uint64_t)Hv * E, &sh, 0.05f); free(sh);
    }
    static const char *const widths[] = { "256", "1024" };
    static const char *const patterns[] = { "one-token sessions", "every session a token and its draft",
                                            "every other session a token and its draft" };
    static const uint32_t counts[] = { 1u, 2u, 3u, 4u, 8u };
    enum { MAX_SESS = 8 };
    ds4_gpu_tensor *gstate = upload(NULL, 32u);
    float *poison_hist = malloc(hist_n * sizeof(float));
    for (uint64_t i = 0; i < hist_n; i++) poison_hist[i] = poison;
    for (uint32_t wi = 0; wi < 2u; wi++) {
        setenv("DS4_QWEN4_GDN_FRONT_THREADS", widths[wi], 1);
        for (uint32_t ci = 0; ci < sizeof(counts) / sizeof(counts[0]); ci++) {
            for (uint32_t pat = 0; pat < 3u; pat++) {
                const uint32_t n_sess = counts[ci];
                uint32_t row0[MAX_SESS], ntok[MAX_SESS], T = 0;
                for (uint32_t i = 0; i < n_sess; i++) {
                    ntok[i] = pat == 1u || (pat == 2u && i % 2u == 0u) ? 2u : 1u;
                    row0[i] = T;
                    T += ntok[i];
                }
                const uint64_t qn = (uint64_t)(T + 1u) * C, mn = (uint64_t)(T + 1u) * E, an = (uint64_t)(T + 1u) * Hv;
                const uint64_t pool_n = (uint64_t)n_sess * hist_n;
                float *qkv = rand_vec(qn, 1.0f), *mixed = rand_vec(mn, 1.0f), *hist0 = rand_vec(pool_n, 1.0f);
                guard_tail(qkv, (uint64_t)T * C, qn, inout_guard);
                guard_tail(mixed, (uint64_t)T * E, mn, input_guard);
                float *want_q = malloc(qn * sizeof(float)), *want_a = malloc(an * sizeof(float));
                float *want_b = malloc(an * sizeof(float)), *want_h = malloc(pool_n * sizeof(float));
                float *want_snap = malloc(pool_n * sizeof(float)), *poison_rows = malloc(an * sizeof(float));
                float *pool0 = malloc(pool_n * sizeof(float)), *want_pool = malloc(pool_n * sizeof(float));
                memcpy(want_q, qkv, qn * sizeof(float));
                for (uint64_t i = 0; i < an; i++) want_a[i] = want_b[i] = poison_rows[i] = poison;
                for (uint32_t i = 0; i < n_sess; i++) {
                    const uint32_t r = row0[i], n = ntok[i];
                    ds4_gpu_tensor *oq = upload(qkv + (uint64_t)r * C, (uint64_t)n * C);
                    ds4_gpu_tensor *om = upload(mixed + (uint64_t)r * E, (uint64_t)n * E);
                    ds4_gpu_tensor *oa = upload(poison_rows, (uint64_t)n * Hv), *ob = upload(poison_rows, (uint64_t)n * Hv);
                    ds4_gpu_tensor *oh = upload(hist0 + (uint64_t)i * hist_n, hist_n);
                    ds4_gpu_tensor *osnap = n == 2u ? upload(poison_hist, hist_n) : NULL;
                    require_ok(ds4_gpu_qwen4_gdn_front_tensor(oq, oh, om, oa, ob, a->base, a->size, conv_off, alpha_off,
                                                              beta_off, a_off, dt_off, wtype, n, Hk, Hv, D, K, E,
                                                              osnap, 0u, NULL, 1u, NULL, 2u),
                               "front rows: the one-row front alone");
                    require_ok(ds4_gpu_tensor_read(oq, 0, want_q + (uint64_t)r * C, (uint64_t)n * C * 4u) &&
                               ds4_gpu_tensor_read(oa, 0, want_a + (uint64_t)r * Hv, (uint64_t)n * Hv * 4u) &&
                               ds4_gpu_tensor_read(ob, 0, want_b + (uint64_t)r * Hv, (uint64_t)n * Hv * 4u) &&
                               ds4_gpu_tensor_read(oh, 0, want_h + (uint64_t)i * hist_n, hist_n * 4u) &&
                               (!osnap || ds4_gpu_tensor_read(osnap, 0, want_snap + (uint64_t)i * hist_n, hist_n * 4u)),
                               "front rows: the one-row front's outputs");
                    const bool pooled = i % 2u == 0u;
                    memcpy(pool0 + (uint64_t)i * hist_n, pooled ? hist0 + (uint64_t)i * hist_n : poison_hist,
                           hist_n * sizeof(float));
                    memcpy(want_pool + (uint64_t)i * hist_n, pooled ? want_h + (uint64_t)i * hist_n : poison_hist,
                           hist_n * sizeof(float));
                    if (osnap) ds4_gpu_tensor_free(osnap);
                    ds4_gpu_tensor_free(oh); ds4_gpu_tensor_free(ob); ds4_gpu_tensor_free(oa);
                    ds4_gpu_tensor_free(om); ds4_gpu_tensor_free(oq);
                }
                ds4_gpu_tensor *gq = upload(qkv, qn), *gm = upload(mixed, mn);
                ds4_gpu_tensor *ga = upload(poison_rows, an), *gb = upload(poison_rows, an);
                ds4_gpu_tensor *pool = upload(pool0, pool_n);
                ds4_gpu_tensor *table = upload(NULL, (uint64_t)n_sess * DS4_GPU_QWEN4_GDN_ROW_SNAP2_BYTES / sizeof(float));
                ds4_gpu_tensor *hv[MAX_SESS], *gsnap[MAX_SESS];
                ds4_gpu_qwen4_gdn_row rows[MAX_SESS];
                memset(rows, 0, sizeof(rows));
                for (uint32_t i = 0; i < n_sess; i++) {
                    hv[i] = i % 2u == 0u ? ds4_gpu_tensor_view(pool, (uint64_t)i * hist_n * 4u, hist_n * 4u)
                                         : upload(hist0 + (uint64_t)i * hist_n, hist_n);
                    gsnap[i] = ntok[i] == 2u ? upload(poison_hist, hist_n) : NULL;
                    rows[i].state = gstate;
                    rows[i].hist = hv[i];
                    rows[i].snap_hist = gsnap[i];
                    rows[i].row0 = row0[i];
                    rows[i].n_tok = ntok[i];
                }
                require_ok(ds4_gpu_qwen4_gdn_rows_stage(table, 0u, rows, n_sess) &&
                           ds4_gpu_qwen4_gdn_front_rows_tensor(gq, gm, ga, gb, a->base, a->size, conv_off, alpha_off,
                                                               beta_off, a_off, dt_off, wtype, table, 0u, rows,
                                                               n_sess, T, Hk, Hv, D, K, E),
                           "front rows: the rows form");
                char name[224];
                const int at = snprintf(name, sizeof(name), "linear front rows, weight type %u, %s threads, %u sessions, %s",
                                        wtype, widths[wi], n_sess, patterns[pat]);
                snprintf(name + at, sizeof(name) - (size_t)at, ": convolved rows == the one-row front's");
                check_bits(name, gq, want_q, qn);
                snprintf(name + at, sizeof(name) - (size_t)at, ": decay == the one-row front's");
                check_bits(name, ga, want_a, an);
                snprintf(name + at, sizeof(name) - (size_t)at, ": beta == the one-row front's");
                check_bits(name, gb, want_b, an);
                snprintf(name + at, sizeof(name) - (size_t)at, ": pooled histories == the one-row front's, own slots poison");
                check_bits(name, pool, want_pool, pool_n);
                for (uint32_t i = 0; i < n_sess; i++) {
                    if (i % 2u == 1u) {
                        snprintf(name + at, sizeof(name) - (size_t)at, ": session %u's own history == the one-row front's", i);
                        check_bits(name, hv[i], want_h + (uint64_t)i * hist_n, hist_n);
                    }
                    if (gsnap[i]) {
                        snprintf(name + at, sizeof(name) - (size_t)at, ": session %u's first-token snapshot == a verify's", i);
                        check_bits(name, gsnap[i], want_snap + (uint64_t)i * hist_n, hist_n);
                    }
                }
                for (uint32_t i = 0; i < n_sess; i++) {
                    if (gsnap[i]) ds4_gpu_tensor_free(gsnap[i]);
                    ds4_gpu_tensor_free(hv[i]);
                }
                ds4_gpu_tensor_free(table);
                ds4_gpu_tensor_free(pool); ds4_gpu_tensor_free(gb); ds4_gpu_tensor_free(ga);
                ds4_gpu_tensor_free(gm); ds4_gpu_tensor_free(gq);
                free(want_pool); free(pool0);
                free(poison_rows); free(want_snap); free(want_h); free(want_b); free(want_a); free(want_q);
                free(hist0); free(mixed); free(qkv);
            }
        }
        static const char *const window_outs[] = {
            "convolved rows", "decay", "beta", "history", "first-row history snapshot",
            "second-row history snapshot", "third-row history snapshot",
        };
        for (uint32_t T = 2u; T <= 8u; T++) {
            const uint64_t qn = (uint64_t)(T + 1u) * C, mn = (uint64_t)(T + 1u) * E, an = (uint64_t)(T + 1u) * Hv;
            const uint64_t sizes[7] = { qn, an, an, hist_n, hist_n, hist_n, hist_n };
            float *qkv = rand_vec(qn, 1.0f), *mixed = rand_vec(mn, 1.0f), *hist0 = rand_vec(hist_n, 1.0f);
            float *poison_rows = poison_vec(an), *want[7];
            guard_tail(qkv, (uint64_t)T * C, qn, inout_guard);
            guard_tail(mixed, (uint64_t)T * E, mn, input_guard);
            for (uint32_t window = 0; window < 2u; window++) {
                ds4_gpu_tensor *out[7] = { upload(qkv, qn), upload(poison_rows, an), upload(poison_rows, an),
                                           upload(hist0, hist_n), upload(poison_hist, hist_n),
                                           upload(poison_hist, hist_n), upload(poison_hist, hist_n) };
                ds4_gpu_tensor *gm = upload(mixed, mn);
                require_ok((window ? ds4_gpu_qwen4_gdn_front_window_tensor : ds4_gpu_qwen4_gdn_front_tensor)(
                               out[0], out[3], gm, out[1], out[2], a->base, a->size, conv_off, alpha_off, beta_off,
                               a_off, dt_off, wtype, T, Hk, Hv, D, K, E, out[4], 0u, out[5], 1u, out[6], 2u),
                           window ? "front window: the window form" : "front window: the one-row front's rows in turn");
                for (uint32_t k = 0; k < 7u; k++) {
                    if (!window) {
                        want[k] = download(out[k], sizes[k]);
                    } else {
                        char name[224];
                        snprintf(name, sizeof(name),
                                 "linear front window, weight type %u, %s threads, %u rows: %s == the rows in turn",
                                 wtype, widths[wi], T, window_outs[k]);
                        check_bits(name, out[k], want[k], sizes[k]);
                        free(want[k]);
                    }
                    ds4_gpu_tensor_free(out[k]);
                }
                ds4_gpu_tensor_free(gm);
            }
            free(poison_rows); free(hist0); free(mixed); free(qkv);
        }
    }
    unsetenv("DS4_QWEN4_GDN_FRONT_THREADS");
    free(poison_hist);
    ds4_gpu_tensor_free(gstate);
}

static void test_idx_score_mm(uint32_t T, uint32_t n, uint32_t pos0) {
    const uint32_t Hi = 4, Di = 128, ratio = 4;
    float *q = rand_vec((uint64_t)T * Hi * Di, 1.0f);
    float *keyf = rand_vec((uint64_t)n * Di, 1.0f);
    uint16_t *keyh = malloc((uint64_t)n * Di * 2);
    for (uint64_t i = 0; i < (uint64_t)n * Di; i++) { keyh[i] = f32_to_f16(keyf[i]); keyf[i] = f16_to_f32(keyh[i]); }
    double *ref = malloc((uint64_t)T * n * sizeof(double));
    for (uint32_t t = 0; t < T; t++) {
        const uint32_t visible = (pos0 + t + 1) / ratio;
        for (uint32_t b = 0; b < n; b++) {
            double sum = -3.0e38;
            if (b < visible) {
                sum = 0.0;
                for (uint32_t h = 0; h < Hi; h++) {
                    double d = 0.0;
                    for (uint32_t x = 0; x < Di; x++) d += (double)q[((uint64_t)t * Hi + h) * Di + x] * keyf[(uint64_t)b * Di + x];
                    sum += d > 0.0 ? d : 0.0;
                }
            }
            ref[(uint64_t)t * n + b] = sum;
        }
    }
    ds4_gpu_tensor *gq = upload(q, (uint64_t)T * Hi * Di);
    ds4_gpu_tensor *gk = ds4_gpu_tensor_alloc((uint64_t)n * Di * 2);
    ds4_gpu_tensor *gs = upload(NULL, (uint64_t)T * n);
    require_ok(gq && gk && gs && ds4_gpu_tensor_write(gk, 0, keyh, (uint64_t)n * Di * 2) &&
               ds4_gpu_core_indexer_block_scores_tensor(gs, NULL, gq, gk, T, n, Hi, Di, pos0, ratio), "idx score mm");
    float *got = download(gs, (uint64_t)T * n);
    for (uint64_t i = 0; i < (uint64_t)T * n; i++) {
        if (ref[i] < -1e37) {
            ref[i] = 0.0;
            got[i] = got[i] < -1e37f ? 0.0f : 1.0f;
        }
    }
    char name[96];
    snprintf(name, sizeof(name), "idx score mm T=%u n=%u pos0=%u", T, n, pos0);
    check_close(name, got, ref, (uint64_t)T * n, 4e-3);
    free(got); ds4_gpu_tensor_free(gs); ds4_gpu_tensor_free(gk); ds4_gpu_tensor_free(gq); free(ref); free(keyh); free(keyf); free(q);
}

#ifdef __APPLE__
static int cmp_desc_idx(void *ctx, const void *a, const void *b) {
#else
static int cmp_desc_idx(const void *a, const void *b, void *ctx) {
#endif
    const float *sc = ctx;
    const int32_t ia = *(const int32_t *)a, ib = *(const int32_t *)b;
    if (sc[ia] != sc[ib]) return sc[ia] > sc[ib] ? -1 : 1;
    return ia < ib ? -1 : 1;
}

static void test_idx_select(uint32_t T, uint32_t n, uint32_t k, uint32_t visible) {
    float *sc = rand_vec((uint64_t)T * n, 4.0f);
    for (uint32_t t = 0; t < T; t++) {
        for (uint32_t b = 0; b < n; b++) {
            float *v = &sc[(uint64_t)t * n + b];
            if (b >= visible) *v = -3.0e38f;
            else if (*v < 0.0f) *v = 0.0f;
            else if ((b % 7) == 3) *v = sc[(uint64_t)t * n + (b / 7) * 7];
        }
    }
    ds4_gpu_tensor *gs = upload(sc, (uint64_t)T * n);
    ds4_gpu_tensor *gsel = ds4_gpu_tensor_alloc((uint64_t)T * k * 4);
    require_ok(gs && gsel && ds4_gpu_core_indexer_topk_radix_tensor(gsel, gs, NULL, n, T, k), "idx select");
    int32_t *got = malloc((uint64_t)T * k * 4);
    require_ok(ds4_gpu_tensor_read(gsel, 0, got, (uint64_t)T * k * 4), "idx select read");
    int32_t *order = malloc((uint64_t)n * 4);
    uint64_t bad = 0;
    for (uint32_t t = 0; t < T; t++) {
        for (uint32_t b = 0; b < n; b++) order[b] = (int32_t)b;
#ifdef __APPLE__
        qsort_r(order, n, 4, sc + (uint64_t)t * n, cmp_desc_idx);
#else
        qsort_r(order, n, 4, cmp_desc_idx, sc + (uint64_t)t * n);
#endif
        int32_t *g = got + (uint64_t)t * k;
        for (uint32_t i = 0; i < k; i++) {
            bool found = false;
            for (uint32_t j = 0; j < k && !found; j++) found = g[j] == order[i];
            bad += !found;
        }
    }
    char name[96];
    snprintf(name, sizeof(name), "idx select T=%u n=%u k=%u visible=%u", T, n, k, visible);
    require_ok(bad == 0, name);
    printf("  %-44s ok\n", name);
    free(order); free(got); ds4_gpu_tensor_free(gsel); ds4_gpu_tensor_free(gs); free(sc);
}

static void test_attn_mm_keys(uint32_t T, uint32_t pos0, bool sparse, uint32_t k_blocks, uint32_t H, bool split) {
    const uint32_t Hkv = 2, D = 256, ratio = 4, sel_stride = k_blocks * ratio + ratio;
    const uint32_t cap = pos0 + T;
    const uint64_t qn = (uint64_t)T * H * D, kvn = (uint64_t)cap * Hkv * D;
    float *q = rand_vec(qn, 1.0f), *gate = rand_vec(qn, 2.0f);
    _Float16 *kc = malloc(kvn * 2), *vc = malloc(kvn * 2);
    for (uint64_t i = 0; i < kvn; i++) { kc[i] = (_Float16)(frand() - 0.5f); vc[i] = (_Float16)(frand() - 0.5f); }
    int32_t *sel = malloc((uint64_t)T * sel_stride * 4);
    uint32_t *cnt = malloc(T * 4);
    uint32_t *blocks = malloc(k_blocks * sizeof(*blocks));
    require_ok(blocks != NULL, "attention block selection allocation");
    for (uint32_t t = 0; t < T; t++) {
        const uint32_t pos = pos0 + t, n_blocks = (pos + 1) / ratio, nb = n_blocks < k_blocks ? n_blocks : k_blocks;
        uint32_t n = 0;
        for (uint32_t i = 0; i < nb; i++) {
            uint32_t b;
            bool dup;
            do {
                b = (uint32_t)((frand() + 1.0f) * 0.5f * n_blocks) % n_blocks;
                dup = false;
                for (uint32_t j = 0; j < i && !dup; j++) dup = blocks[j] == b;
            } while (dup);
            blocks[i] = b;
        }
        for (uint32_t i = 0; i < nb; i++) for (uint32_t r = 0; r < ratio; r++) sel[(uint64_t)t * sel_stride + n++] = (int32_t)(blocks[i] * ratio + r);
        for (uint32_t k = n_blocks * ratio; k <= pos; k++) sel[(uint64_t)t * sel_stride + n++] = (int32_t)k;
        cnt[t] = n;
    }
    free(blocks);
#ifndef __APPLE__
    for (uint32_t t = 0; t < T; t++) {
        const float amplitude = t % 3 == 0 ? 64 : t % 3 == 1 ? 0.00001f : 1;
        for (uint32_t i = 0; i < H * D; i++) q[(uint64_t)t * H * D + i] *= amplitude;
        if (sparse && T > 2 && t % 7 == 0) cnt[t] = 0;
        else if (sparse && T > 2 && t % 11 == 1) {
            cnt[t] = 1;
            sel[(uint64_t)t * sel_stride] = -1;
        } else if (sparse && cnt[t] && t + 1 < T)
            sel[(uint64_t)t * sel_stride] = (int32_t)(pos0 + t + 1);
    }
#endif
    ds4_gpu_tensor *gq = upload(q, qn), *ggate = upload(gate, qn);
    ds4_gpu_tensor *gk = ds4_gpu_tensor_alloc(kvn * 2), *gv = ds4_gpu_tensor_alloc(kvn * 2);
    ds4_gpu_tensor *gsel = ds4_gpu_tensor_alloc((uint64_t)T * sel_stride * 4), *gcnt = ds4_gpu_tensor_alloc(T * 4);
    ds4_gpu_tensor *go_ref = upload(NULL, qn), *go_new = upload(NULL, qn);
    ds4_gpu_tensor *partial = split ? ds4_gpu_tensor_alloc((uint64_t)T*H*64*(D+2)*4) : NULL;
    require_ok(!split || partial, "attention partial allocation");
    require_ok(gk && gv && gsel && gcnt && ds4_gpu_tensor_write(gk, 0, kc, kvn * 2) && ds4_gpu_tensor_write(gv, 0, vc, kvn * 2) &&
               ds4_gpu_tensor_write(gsel, 0, sel, (uint64_t)T * sel_stride * 4) && ds4_gpu_tensor_write(gcnt, 0, cnt, T * 4), "attn mm setup");
    setenv("DS4_QWEN4_NO_ATTN_MM", "1", 1);
    require_ok(ds4_gpu_qwen4_attn_decode_tensor(go_ref, gq, ggate, gk, gv, gsel, gcnt, NULL, T, H, Hkv, D, pos0, sparse, sel_stride, 0.0625f), "attn reference");
    unsetenv("DS4_QWEN4_NO_ATTN_MM");
    require_ok(ds4_gpu_qwen4_attn_decode_tensor(go_new, gq, ggate, gk, gv, gsel, gcnt, partial, T, H, Hkv, D, pos0, sparse, sel_stride, 0.0625f), "attn mm");
    float *ref = download(go_ref, qn), *got = download(go_new, qn);
    double worst = 0.0, scale = 0.0;
    for (uint64_t i = 0; i < qn; i++) {
        require_ok(isfinite(got[i]) && isfinite(ref[i]), "finite attention output");
        const double d = fabs((double)got[i] - ref[i]);
        if (d > worst) worst = d;
        if (fabs(ref[i]) > scale) scale = fabs(ref[i]);
    }
    char name[96];
    snprintf(name, sizeof(name), "attn mm T=%u H=%u pos0=%u %s%s", T, H, pos0, sparse ? "sparse" : "dense", split ? " split" : "");
#ifdef __APPLE__
    require_ok(worst <= 4e-3 * scale, name);
#else
    require_ok(worst <= 3e-5 * scale, name);
    double *scores = malloc((size_t)cap * sizeof(*scores));
    require_ok(scores != NULL, "attention CPU reference allocation");
    double cpu_error = 0, scalar_error = 0, cpu_scale = 0;
    for (uint32_t ti = 0; ti < 3; ti++) for (uint32_t hi = 0; hi < 3; hi++) {
        const uint32_t t = ti == 0 ? 0 : ti == 1 ? T/2 : T-1;
        const uint32_t h = hi == 0 ? 0 : hi == 1 ? H/2 : H-1;
        const uint32_t kh = h/(H/Hkv), n = sparse ? cnt[t] : pos0+t+1;
        double peak = -INFINITY, denom = 0, acc[256] = {0};
        for (uint32_t j = 0; j < n; j++) {
            const uint32_t pos = sparse ? (uint32_t)sel[(uint64_t)t*sel_stride+j] : j;
            double dot = 0;
            if (pos > pos0+t) { scores[j] = -INFINITY; continue; }
            for (uint32_t d = 0; d < D; d++)
                dot += (double)q[((uint64_t)t*H+h)*D+d] * (double)kc[((uint64_t)pos*Hkv+kh)*D+d];
            scores[j] = dot * 0.0625;
            peak = fmax(peak,scores[j]);
        }
        for (uint32_t j = 0; j < n; j++) {
            const uint32_t pos = sparse ? (uint32_t)sel[(uint64_t)t*sel_stride+j] : j;
            if (pos > pos0+t) continue;
            const double weight = exp(scores[j]-peak);
            denom += weight;
            for (uint32_t d = 0; d < D; d++) acc[d] += weight * (double)vc[((uint64_t)pos*Hkv+kh)*D+d];
        }
        for (uint32_t d = 0; d < D; d++) {
            const uint64_t i = ((uint64_t)t*H+h)*D+d;
            const double expected = denom > 0 ? acc[d]/denom/(1+exp(-(double)gate[i])) : 0;
            cpu_error = fmax(cpu_error,fabs((double)got[i]-expected));
            scalar_error = fmax(scalar_error,fabs((double)ref[i]-expected));
            cpu_scale = fmax(cpu_scale,fabs(expected));
        }
    }
    free(scores);
    require_ok(cpu_error <= 3e-5 * fmax(cpu_scale,1e-8), "attention double reference");
    printf("  %-44s CPU max|d|=%.2e scalar=%.2e (scale %.2e)\n", name, cpu_error, scalar_error, cpu_scale);
#endif
    if (T <= 8u && !split) require_ok(worst == 0.0, "short attention tails keep decode arithmetic");
    printf("  %-44s ok  max|d|=%.2e (scale %.2e)\n", name, worst, scale);
    free(ref); free(got); free(q); free(gate); free(kc); free(vc); free(sel); free(cnt);
    ds4_gpu_tensor_free(gq); ds4_gpu_tensor_free(ggate); ds4_gpu_tensor_free(gk); ds4_gpu_tensor_free(gv);
    ds4_gpu_tensor_free(gsel); ds4_gpu_tensor_free(gcnt); ds4_gpu_tensor_free(go_ref); ds4_gpu_tensor_free(go_new);
    ds4_gpu_tensor_free(partial);
}

static void test_attn_mm(uint32_t T, uint32_t pos0, bool sparse) {
    test_attn_mm_keys(T, pos0, sparse, 6, 24, false);
}

#ifndef __APPLE__
static void test_attn_groups(void) {
    test_attn_mm_keys(32, 4093, false, 6, 24, false);
    test_attn_mm_keys(33, 8193, true, 511, 24, false);
    test_attn_mm_keys(32, 97, false, 6, 2, false);
    test_attn_mm_keys(33, 100, true, 6, 32, false);
    test_attn_mm_keys(33, 100, true, 6, 34, false);
    test_attn_mm_keys(1, 510, false, 6, 24, true);
    test_attn_mm_keys(1, 511, false, 6, 24, true);
    test_attn_mm_keys(1, 2052, false, 6, 24, true);
    test_attn_mm_keys(2, 8193, true, 511, 24, true);
    test_attn_mm_keys(8, 8193, true, 511, 32, true);
    test_attn_mm_keys(2, 32769, false, 6, 24, true);
}
#endif

static void test_ple(arena_t *a, uint32_t E, uint32_t T) {
    const uint32_t hc = 4, dim = E * hc, K = 4, dil = 3, H = (K - 1) * dil;
    const float eps = 1e-6f;
    double *gk, *gq, *gc, *cw;
    const uint64_t gk_off = arena_f32(a, dim, &gk, 0.5f, 1.5f);
    const uint64_t gq_off = arena_f32(a, dim, &gq, 0.5f, 1.5f);
    const uint64_t gc_off = arena_f32(a, dim, &gc, 0.5f, 1.5f);
    const uint64_t cw_off = arena_f32(a, (uint64_t)dim * K, &cw, -0.4f, 0.4f);
    float *R = rand_vec((uint64_t)T * dim, 1.0f);
    float *key = rand_vec((uint64_t)T * dim, 1.0f);
    float *value = rand_vec((uint64_t)T * E, 1.0f);
    float *hist0 = rand_vec((uint64_t)H * dim, 1.0f);

    double *ref_R = malloc((uint64_t)T * dim * sizeof(double));
    double *ref_hist = malloc((uint64_t)H * dim * sizeof(double));
    double *snap_hist[3] = {
        malloc((uint64_t)H * dim * sizeof(double)),
        malloc((uint64_t)H * dim * sizeof(double)),
        malloc((uint64_t)H * dim * sizeof(double)),
    };
    double *gated = malloc(dim * sizeof(double)), *normed = malloc(dim * sizeof(double));
    for (uint64_t i = 0; i < (uint64_t)H * dim; i++) ref_hist[i] = hist0[i];
    for (uint32_t t = 0; t < T; t++) {
        for (uint32_t s = 0; s < hc; s++) {
            double sk = 0.0, sr = 0.0;
            for (uint32_t i = 0; i < E; i++) {
                sk += (double)key[t * dim + s * E + i] * key[t * dim + s * E + i];
                sr += (double)R[t * dim + s * E + i] * R[t * dim + s * E + i];
            }
            const double ik = 1.0 / sqrt(sk / E + eps), ir = 1.0 / sqrt(sr / E + eps);
            double dot = 0.0;
            for (uint32_t i = 0; i < E; i++)
                dot += (key[t * dim + s * E + i] * ik * gk[s * E + i]) * (R[t * dim + s * E + i] * ir * gq[s * E + i]);
            double g = dot / sqrt((double)E);
            const double mag = sqrt(fmax(fabs(g), 1e-6));
            g = sigmoid_d(g > 0 ? mag : (g < 0 ? -mag : 0.0));
            double sg = 0.0;
            for (uint32_t i = 0; i < E; i++) { gated[s * E + i] = g * value[t * E + i]; sg += gated[s * E + i] * gated[s * E + i]; }
            const double ig = 1.0 / sqrt(sg / E + eps);
            for (uint32_t i = 0; i < E; i++) normed[s * E + i] = gated[s * E + i] * ig * gc[s * E + i];
        }
        for (uint32_t c = 0; c < dim; c++) {
            double acc = 0.0;
            for (uint32_t k = 0; k < K; k++) {
                const uint32_t back = (K - 1 - k) * dil;
                acc += cw[(uint64_t)c * K + k] * (back == 0 ? normed[c] : ref_hist[(uint64_t)(H - back) * dim + c]);
            }
            ref_R[t * dim + c] = R[t * dim + c] + gated[c] + silu_d(acc);
        }
        memmove(ref_hist, ref_hist + dim, (uint64_t)(H - 1) * dim * sizeof(double));
        memcpy(ref_hist + (uint64_t)(H - 1) * dim, normed, dim * sizeof(double));
        if (t < 3u) memcpy(snap_hist[t], ref_hist, (uint64_t)H * dim * sizeof(double));
    }

    char name[96];
    for (int mode = 0; mode < 2; mode++) {
        ds4_gpu_tensor *gR = upload(R, (uint64_t)T * dim);
        ds4_gpu_tensor *gkey = upload(key, (uint64_t)T * dim);
        ds4_gpu_tensor *gval = upload(value, (uint64_t)T * E);
        ds4_gpu_tensor *ggated = upload(NULL, (uint64_t)T * dim);
        ds4_gpu_tensor *gnormed = upload(NULL, (uint64_t)T * dim);
        ds4_gpu_tensor *ghist = upload(hist0, (uint64_t)H * dim);
        ds4_gpu_tensor *gsnap[3] = {
            mode == 0 ? upload(NULL, (uint64_t)H * dim) : NULL,
            mode == 0 ? upload(NULL, (uint64_t)H * dim) : NULL,
            mode == 0 ? upload(NULL, (uint64_t)H * dim) : NULL,
        };
        const uint32_t step = mode == 0 ? T : 1;
        for (uint32_t t0 = 0; t0 < T; t0 += step) {
            ds4_gpu_tensor *vR = ds4_gpu_tensor_view(gR, (uint64_t)t0 * dim * 4, (uint64_t)step * dim * 4);
            ds4_gpu_tensor *vkey = ds4_gpu_tensor_view(gkey, (uint64_t)t0 * dim * 4, (uint64_t)step * dim * 4);
            ds4_gpu_tensor *vval = ds4_gpu_tensor_view(gval, (uint64_t)t0 * E * 4, (uint64_t)step * E * 4);
            ds4_gpu_tensor *vg = ds4_gpu_tensor_view(ggated, (uint64_t)t0 * dim * 4, (uint64_t)step * dim * 4);
            ds4_gpu_tensor *vn = ds4_gpu_tensor_view(gnormed, (uint64_t)t0 * dim * 4, (uint64_t)step * dim * 4);
            require_ok(ds4_gpu_qwen4_ple_gate_tensor(vg, vn, vR, vkey, vval, a->base, a->size, gk_off, gq_off, gc_off,
                                                     step, E, hc, eps), "ple gate");
            require_ok(ds4_gpu_qwen4_ple_conv_tensor(vR, vg, vn, ghist, a->base, a->size, cw_off, 0u,
                                                     step, dim, K, dil,
                                                     t0 == 0 ? gsnap[0] : NULL, 0u,
                                                     t0 == 0 ? gsnap[1] : NULL, 1u,
                                                     t0 == 0 ? gsnap[2] : NULL, 2u), "ple conv");
            ds4_gpu_tensor_free(vn); ds4_gpu_tensor_free(vg); ds4_gpu_tensor_free(vval);
            ds4_gpu_tensor_free(vkey); ds4_gpu_tensor_free(vR);
        }
        const char *mname = mode ? "decode" : "chunk";
        snprintf(name, sizeof(name), "ple E=%u T=%u %s: residual", E, T, mname);
        check_tensor(name, gR, ref_R, (uint64_t)T * dim, 2e-5);
        snprintf(name, sizeof(name), "ple E=%u T=%u %s: history", E, T, mname);
        check_tensor(name, ghist, ref_hist, (uint64_t)H * dim, 2e-5);
        if (mode == 0) {
            for (uint32_t i = 0; i < 3u; i++) {
                snprintf(name, sizeof(name), "ple E=%u T=%u: row-%u history snapshot", E, T, i);
                check_tensor(name, gsnap[i], snap_hist[i], (uint64_t)H * dim, 2e-5);
            }
        }
        for (uint32_t i = 0; i < 3u; i++) ds4_gpu_tensor_free(gsnap[i]);
        ds4_gpu_tensor_free(ghist); ds4_gpu_tensor_free(gnormed); ds4_gpu_tensor_free(ggated);
        ds4_gpu_tensor_free(gval); ds4_gpu_tensor_free(gkey); ds4_gpu_tensor_free(gR);
    }
    for (uint32_t i = 0; i < 3u; i++) free(snap_hist[i]);
    free(normed); free(gated); free(ref_hist); free(ref_R); free(hist0); free(value); free(key); free(R);
    free(gk); free(gq); free(gc); free(cw);
}

static void test_ple_rows(arena_t *a, uint32_t wtype) {
    const uint32_t C = 4u * 2560u, K = 4u, dil = 3u, H = (K - 1u) * dil;
    const uint64_t hist_n = (uint64_t)H * C;
    double *shadow = NULL;
    const uint64_t w_off = wtype == 1u ? arena_f16(a, (uint64_t)C * K, &shadow, 0.5f)
                                       : arena_f32(a, (uint64_t)C * K, &shadow, -0.5f, 0.5f);
    free(shadow);
    float *poison_hist = poison_vec(hist_n);
    enum { MAX_SESS = 8 };
    for (uint32_t n_sess = 1; n_sess <= MAX_SESS; n_sess++) {
        for (uint32_t pat = 0; pat < 2u; pat++) {
            uint32_t row0[MAX_SESS], ntok[MAX_SESS], T = 0;
            for (uint32_t i = 0; i < n_sess; i++) {
                ntok[i] = pat == 1u && i % 2u == 0u ? 2u : 1u;
                row0[i] = T;
                T += ntok[i];
            }
            const uint64_t rn = (uint64_t)(T + 1u) * C;
            float *R = rand_vec(rn, 1.0f), *gated = rand_vec(rn, 1.0f), *normed = rand_vec(rn, 1.0f);
            float *hist0 = rand_vec((uint64_t)n_sess * hist_n, 1.0f);
            guard_tail(R, (uint64_t)T * C, rn, inout_guard);
            guard_tail(gated, (uint64_t)T * C, rn, input_guard);
            guard_tail(normed, (uint64_t)T * C, rn, input_guard);
            float *want_R = malloc(rn * sizeof(float)), *want_h = malloc((uint64_t)n_sess * hist_n * sizeof(float));
            float *want_snap = poison_vec((uint64_t)n_sess * hist_n);
            memcpy(want_R, R, rn * sizeof(float));
            for (uint32_t i = 0; i < n_sess; i++) {
                const uint64_t o = (uint64_t)row0[i] * C, n = (uint64_t)ntok[i] * C;
                ds4_gpu_tensor *oR = upload(R + o, n), *og = upload(gated + o, n), *on = upload(normed + o, n);
                ds4_gpu_tensor *oh = upload(hist0 + (uint64_t)i * hist_n, hist_n);
                ds4_gpu_tensor *os = ntok[i] == 2u ? upload(poison_hist, hist_n) : NULL;
                require_ok(ds4_gpu_qwen4_ple_conv_tensor(oR, og, on, oh, a->base, a->size, w_off, wtype, ntok[i], C, K,
                                                         dil, os, 0u, NULL, 1u, NULL, 2u) &&
                           ds4_gpu_tensor_read(oR, 0, want_R + o, n * 4u) &&
                           ds4_gpu_tensor_read(oh, 0, want_h + (uint64_t)i * hist_n, hist_n * 4u) &&
                           (!os || ds4_gpu_tensor_read(os, 0, want_snap + (uint64_t)i * hist_n, hist_n * 4u)),
                           "PLE rows: one session alone");
                if (os) ds4_gpu_tensor_free(os);
                ds4_gpu_tensor_free(oh); ds4_gpu_tensor_free(on); ds4_gpu_tensor_free(og); ds4_gpu_tensor_free(oR);
            }
            ds4_gpu_tensor *gR = upload(R, rn), *gg = upload(gated, rn), *gn = upload(normed, rn);
            ds4_gpu_tensor *table = upload(NULL, (uint64_t)n_sess * DS4_GPU_QWEN4_GDN_ROW_SNAP2_BYTES / sizeof(float));
            ds4_gpu_tensor *gh[MAX_SESS], *gs[MAX_SESS];
            ds4_gpu_qwen4_gdn_row rows[MAX_SESS];
            memset(rows, 0, sizeof(rows));
            for (uint32_t i = 0; i < n_sess; i++) {
                gh[i] = upload(hist0 + (uint64_t)i * hist_n, hist_n);
                gs[i] = ntok[i] == 2u ? upload(poison_hist, hist_n) : NULL;
                rows[i].hist = gh[i];
                rows[i].snap_hist = gs[i];
                rows[i].row0 = row0[i];
                rows[i].n_tok = ntok[i];
            }
            require_ok(ds4_gpu_qwen4_ple_rows_stage(table, 0u, rows, n_sess) &&
                       ds4_gpu_qwen4_ple_conv_rows_tensor(gR, gg, gn, a->base, a->size, w_off, wtype, table, 0u, rows,
                                                          n_sess, T, C, K, dil),
                       "PLE rows: the rows call");
            char name[160];
            const int at = snprintf(name, sizeof(name), "PLE rows, taps type %u, %u sessions%s", wtype, n_sess,
                                    pat ? ", every other a token and its draft" : "");
            snprintf(name + at, sizeof(name) - (size_t)at, ": residual == one session at a time");
            check_bits(name, gR, want_R, rn);
            for (uint32_t i = 0; i < n_sess; i++) {
                snprintf(name + at, sizeof(name) - (size_t)at, ": session %u's history == one session at a time", i);
                check_bits(name, gh[i], want_h + (uint64_t)i * hist_n, hist_n);
                if (gs[i]) {
                    snprintf(name + at, sizeof(name) - (size_t)at, ": session %u's snapshot == one session at a time", i);
                    check_bits(name, gs[i], want_snap + (uint64_t)i * hist_n, hist_n);
                }
            }
            for (uint32_t i = 0; i < n_sess; i++) {
                if (gs[i]) ds4_gpu_tensor_free(gs[i]);
                ds4_gpu_tensor_free(gh[i]);
            }
            ds4_gpu_tensor_free(table); ds4_gpu_tensor_free(gn); ds4_gpu_tensor_free(gg); ds4_gpu_tensor_free(gR);
            free(want_snap); free(want_h); free(want_R); free(hist0); free(normed); free(gated); free(R);
        }
    }
    free(poison_hist);
    printf("  PLE rows, taps type %u: 1 to 8 sessions at 10240 channels == one session at a time\n", wtype);
}

static void test_router(arena_t *a, uint32_t NE, uint32_t k, uint32_t T) {
    const uint32_t E = 2560;
    double *gate_w;
    const uint64_t gate_off = arena_f32(a, E, &gate_w, -0.05f, 0.05f);
    float *x = rand_vec((uint64_t)T * E, 1.0f);
    float *logits = rand_vec((uint64_t)T * NE, 3.0f);
    ds4_gpu_tensor *gl = upload(logits, (uint64_t)T * NE);
    ds4_gpu_tensor *gx = upload(x, (uint64_t)T * E);
    ds4_gpu_tensor *gsel = ds4_gpu_tensor_alloc((uint64_t)T * k * 4);
    ds4_gpu_tensor *gw = upload(NULL, (uint64_t)T * k);
    ds4_gpu_tensor *gsg = upload(NULL, T);
    require_ok(ds4_gpu_qwen4_router_topk_tensor(gsel, gw, gl, gx, a->base, a->size, gate_off, 0u, E, gsg, T, NE, k), "router");
    char name[96];
    {
        double *ref = malloc(T * sizeof(double));
        for (uint32_t t = 0; t < T; t++) {
            double acc = 0.0;
            for (uint32_t i = 0; i < E; i++) acc += gate_w[i] * x[(uint64_t)t * E + i];
            ref[t] = acc;
        }
        snprintf(name, sizeof(name), "router NE=%u k=%u T=%u: shared gate logit", NE, k, T);
        check_tensor(name, gsg, ref, T, 1e-5);
        free(ref);
    }
    ds4_gpu_tensor_free(gsg); ds4_gpu_tensor_free(gx); free(x); free(gate_w);
    int32_t *sel = malloc((uint64_t)T * k * 4);
    require_ok(ds4_gpu_tensor_read(gsel, 0, sel, (uint64_t)T * k * 4), "router read");
    float *w = download(gw, (uint64_t)T * k);
    double worst = 0.0;
    for (uint32_t t = 0; t < T; t++) {
        double *p = malloc(NE * sizeof(double));
        double mx = -1e300, sum = 0.0;
        for (uint32_t e = 0; e < NE; e++) if (logits[t * NE + e] > mx) mx = logits[t * NE + e];
        for (uint32_t e = 0; e < NE; e++) { p[e] = exp(logits[t * NE + e] - mx); sum += p[e]; }
        for (uint32_t e = 0; e < NE; e++) p[e] /= sum;
        double wsum = 0.0;
        int *ref = malloc(k * sizeof(int));
        for (uint32_t i = 0; i < k; i++) {
            int best = -1;
            for (uint32_t e = 0; e < NE; e++) {
                bool used = false;
                for (uint32_t j = 0; j < i; j++) used |= ref[j] == (int)e;
                if (!used && (best < 0 || p[e] > p[best])) best = (int)e;
            }
            ref[i] = best;
            wsum += p[best];
        }
        for (uint32_t i = 0; i < k; i++) {
            if (sel[t * k + i] != ref[i]) {
                fprintf(stderr, "router: token %u slot %u expert %d != %d\n", t, i, sel[t * k + i], ref[i]);
                exit(1);
            }
            const double d = fabs(w[t * k + i] - p[ref[i]] / wsum);
            if (d > worst) worst = d;
        }
        free(ref); free(p);
    }
    if (worst > 1e-6) { fprintf(stderr, "router weights max|d| %.3e\n", worst); exit(1); }
    snprintf(name, sizeof(name), "router NE=%u k=%u T=%u: softmax top-k", NE, k, T);
    printf("  %-44s ok  max|d|=%.2e\n", name, worst);
    free(w); free(sel); ds4_gpu_tensor_free(gw); ds4_gpu_tensor_free(gsel); ds4_gpu_tensor_free(gl); free(logits);
}

static void rope_ref(double *x, uint32_t n_rot, uint32_t pos, double base) {
    const uint32_t nh = n_rot / 2;
    for (uint32_t i = 0; i < nh; i++) {
        const double th = (double)pos * pow(base, -2.0 * i / n_rot);
        const double c = cos(th), s = sin(th), x0 = x[i], x1 = x[i + nh];
        x[i] = x0 * c - x1 * s;
        x[i + nh] = x0 * s + x1 * c;
    }
}

static void test_attention(arena_t *a, uint32_t H, uint32_t Hkv, uint32_t D, uint32_t n_rot,
                           uint32_t Hi, uint32_t Di, uint32_t k_blocks, uint32_t n_pos) {
    const uint32_t ratio = 4, cap = n_pos + 4, group = H / Hkv;
    const double base = 1.0e7, eps = 1e-6;
    const float scale = 1.0f / sqrtf((float)D);
    double *gq_w, *gk_w, *giq_w, *gik_w;
    const uint64_t gq_off = arena_f32(a, D, &gq_w, 0.5f, 1.5f);
    const uint64_t gk_off = arena_f32(a, D, &gk_w, 0.5f, 1.5f);
    const uint64_t giq_off = arena_f32(a, Di, &giq_w, 0.5f, 1.5f);
    const uint64_t gik_off = arena_f32(a, Di, &gik_w, 0.5f, 1.5f);

    float *qg = rand_vec((uint64_t)n_pos * H * 2 * D, 1.0f);
    float *kp = rand_vec((uint64_t)n_pos * Hkv * D, 1.0f);
    float *vp = rand_vec((uint64_t)n_pos * Hkv * D, 1.0f);
    float *iq = rand_vec((uint64_t)n_pos * Hi * Di, 1.0f);
    float *ik = rand_vec((uint64_t)n_pos * Di, 1.0f);

    double *kc = malloc((uint64_t)cap * Hkv * D * sizeof(double));
    double *vc = malloc((uint64_t)cap * Hkv * D * sizeof(double));
    double *ref_out = malloc((uint64_t)n_pos * H * D * sizeof(double));
    double *qn = malloc((uint64_t)H * D * sizeof(double));
    double *iqn = malloc((uint64_t)Hi * Di * sizeof(double));
    double *score = malloc((uint64_t)(cap / ratio + 1) * sizeof(double));
    int *sel = malloc((uint64_t)cap * sizeof(int));
    double *p = malloc((uint64_t)cap * sizeof(double));
    for (uint32_t pos = 0; pos < n_pos; pos++) {
        for (uint32_t h = 0; h < H; h++) {
            const float *src = qg + ((uint64_t)pos * H + h) * 2 * D;
            double ss = 0.0;
            for (uint32_t i = 0; i < D; i++) ss += (double)src[i] * src[i];
            const double r = 1.0 / sqrt(ss / D + eps);
            for (uint32_t i = 0; i < D; i++) qn[h * D + i] = src[i] * r * gq_w[i];
            rope_ref(qn + h * D, n_rot, pos, base);
        }
        for (uint32_t h = 0; h < Hkv; h++) {
            const float *src = kp + ((uint64_t)pos * Hkv + h) * D;
            double ss = 0.0;
            for (uint32_t i = 0; i < D; i++) ss += (double)src[i] * src[i];
            const double r = 1.0 / sqrt(ss / D + eps);
            double *dst = kc + ((uint64_t)pos * Hkv + h) * D, *vdst = vc + ((uint64_t)pos * Hkv + h) * D;
            const float *vsrc = vp + ((uint64_t)pos * Hkv + h) * D;
            double tmp[256];
            for (uint32_t i = 0; i < D; i++) tmp[i] = src[i] * r * gk_w[i];
            rope_ref(tmp, n_rot, pos, base);
            for (uint32_t i = 0; i < D; i++) dst[i] = f16_to_f32(f32_to_f16((float)tmp[i]));
            for (uint32_t i = 0; i < D; i++) vdst[i] = f16_to_f32(f32_to_f16(vsrc[i]));
        }
        for (uint32_t h = 0; h < Hi; h++) {
            const float *src = iq + ((uint64_t)pos * Hi + h) * Di;
            double ss = 0.0;
            for (uint32_t i = 0; i < Di; i++) ss += (double)src[i] * src[i];
            const double r = 1.0 / sqrt(ss / Di + eps);
            for (uint32_t i = 0; i < Di; i++) iqn[h * Di + i] = src[i] * r * giq_w[i];
            rope_ref(iqn + h * Di, n_rot, pos, base);
        }
        const uint32_t n_vis = pos + 1, n_blocks = n_vis / ratio;
        uint32_t n_sel = 0;
        if (n_blocks <= k_blocks) {
            for (uint32_t t = 0; t < n_vis; t++) sel[n_sel++] = (int)t;
        } else {
            for (uint32_t b = 0; b < n_blocks; b++) {
                double key[128], ss = 0.0;
                for (uint32_t d = 0; d < Di; d++) {
                    double acc = 0.0;
                    for (uint32_t t = 0; t < ratio; t++) acc += ik[((uint64_t)(b * ratio + t)) * Di + d];
                    key[d] = acc / ratio;
                    ss += key[d] * key[d];
                }
                const double r = 1.0 / sqrt(ss / Di + eps);
                for (uint32_t d = 0; d < Di; d++) key[d] *= r * gik_w[d];
                rope_ref(key, n_rot, b * ratio, base);
                for (uint32_t d = 0; d < Di; d++) key[d] = f16_to_f32(f32_to_f16((float)key[d]));
                double sum = 0.0;
                for (uint32_t h = 0; h < Hi; h++) {
                    double dot = 0.0;
                    for (uint32_t d = 0; d < Di; d++) dot += iqn[h * Di + d] * key[d];
                    if (dot > 0) sum += dot;
                }
                score[b] = sum;
            }
            bool *taken = calloc(n_blocks, sizeof(bool));
            for (uint32_t i = 0; i < k_blocks; i++) {
                int best = -1;
                for (uint32_t b = 0; b < n_blocks; b++) if (!taken[b] && (best < 0 || score[b] > score[best])) best = (int)b;
                taken[best] = true;
            }
            for (uint32_t b = 0; b < n_blocks; b++) if (taken[b]) for (uint32_t t = 0; t < ratio; t++) sel[n_sel++] = (int)(b * ratio + t);
            for (uint32_t t = n_blocks * ratio; t < n_vis; t++) sel[n_sel++] = (int)t;
            free(taken);
        }
        for (uint32_t h = 0; h < H; h++) {
            const uint32_t kvh = h / group;
            double mx = -1e300;
            for (uint32_t i = 0; i < n_sel; i++) {
                double dot = 0.0;
                for (uint32_t d = 0; d < D; d++) dot += qn[h * D + d] * kc[((uint64_t)sel[i] * Hkv + kvh) * D + d];
                p[i] = dot * scale;
                if (p[i] > mx) mx = p[i];
            }
            double sum = 0.0;
            for (uint32_t i = 0; i < n_sel; i++) { p[i] = exp(p[i] - mx); sum += p[i]; }
            const float *gate = qg + ((uint64_t)pos * H + h) * 2 * D + D;
            for (uint32_t d = 0; d < D; d++) {
                double acc = 0.0;
                for (uint32_t i = 0; i < n_sel; i++) acc += p[i] * vc[((uint64_t)sel[i] * Hkv + kvh) * D + d];
                ref_out[((uint64_t)pos * H + h) * D + d] = acc / sum * sigmoid_d(gate[d]);
            }
        }
    }

    const uint32_t sel_stride = k_blocks * ratio + ratio;
    ds4_gpu_tensor *gqg = upload(qg, (uint64_t)n_pos * H * 2 * D);
    ds4_gpu_tensor *gkp = upload(kp, (uint64_t)n_pos * Hkv * D);
    ds4_gpu_tensor *gvp = upload(vp, (uint64_t)n_pos * Hkv * D);
    ds4_gpu_tensor *giq = upload(iq, (uint64_t)n_pos * Hi * Di);
    ds4_gpu_tensor *gik = upload(ik, (uint64_t)n_pos * Di);
    ds4_gpu_tensor *gq = upload(NULL, (uint64_t)H * D);
    ds4_gpu_tensor *ggate = upload(NULL, (uint64_t)H * D);
    ds4_gpu_tensor *gkc = ds4_gpu_tensor_alloc((uint64_t)cap * Hkv * D * 2);
    ds4_gpu_tensor *gvc = ds4_gpu_tensor_alloc((uint64_t)cap * Hkv * D * 2);
    ds4_gpu_tensor *giqo = upload(NULL, (uint64_t)Hi * Di);
    ds4_gpu_tensor *gikc = upload(NULL, (uint64_t)cap * Di);
    ds4_gpu_tensor *gbk = ds4_gpu_tensor_alloc((uint64_t)(cap / ratio + 1) * Di * 2);
    ds4_gpu_tensor *gscore = upload(NULL, (uint64_t)(cap / ratio + 1));
    ds4_gpu_tensor *gselb = ds4_gpu_tensor_alloc((uint64_t)k_blocks * 4);
    ds4_gpu_tensor *gselt = ds4_gpu_tensor_alloc((uint64_t)sel_stride * 4);
    ds4_gpu_tensor *gnsel = ds4_gpu_tensor_alloc(4);
    ds4_gpu_tensor *gout = upload(NULL, (uint64_t)n_pos * H * D);
    ds4_gpu_tensor *gpart = upload(NULL, ds4_gpu_core_gqa_attn_part_floats(1, H, D));
    ds4_gpu_tensor *gpos3 = ds4_gpu_tensor_alloc((uint64_t)cap * 16);
    require_ok(gkc && gvc && gbk && gselb && gselt && gnsel && gpart && gpos3, "attention allocs");
    {
        uint32_t *p3 = calloc((size_t)cap * 4, sizeof(uint32_t));
        for (uint32_t p = 0; p < cap; p++) p3[p * 4] = p3[p * 4 + 1] = p3[p * 4 + 2] = p;
        require_ok(ds4_gpu_tensor_write(gpos3, 0, p3, (uint64_t)cap * 16), "pos3 write");
        free(p3);
    }
    for (uint32_t pos = 0; pos < n_pos; pos++) {
        ds4_gpu_tensor *vqg = ds4_gpu_tensor_view(gqg, (uint64_t)pos * H * 2 * D * 4, (uint64_t)H * 2 * D * 4);
        ds4_gpu_tensor *vk = ds4_gpu_tensor_view(gkp, (uint64_t)pos * Hkv * D * 4, (uint64_t)Hkv * D * 4);
        ds4_gpu_tensor *vv = ds4_gpu_tensor_view(gvp, (uint64_t)pos * Hkv * D * 4, (uint64_t)Hkv * D * 4);
        ds4_gpu_tensor *viq = ds4_gpu_tensor_view(giq, (uint64_t)pos * Hi * Di * 4, (uint64_t)Hi * Di * 4);
        ds4_gpu_tensor *vik = ds4_gpu_tensor_view(gik, (uint64_t)pos * Di * 4, (uint64_t)Di * 4);
        ds4_gpu_tensor *vout = ds4_gpu_tensor_view(gout, (uint64_t)pos * H * D * 4, (uint64_t)H * D * 4);
        require_ok(ds4_gpu_qwen4_attn_prep_tensor(gq, ggate, gkc, gvc, giqo, gikc, vqg, vk, vv, viq, vik, gpos3,
                                                  a->base, a->size, gq_off, gk_off, giq_off,
                                                  1, H, Hkv, D, n_rot, Hi, Di, pos, cap, (float)base, (float)eps), "attn prep");
        const uint32_t n_blocks = (pos + 1) / ratio;
        if ((pos + 1) % ratio == 0) {
            require_ok(ds4_gpu_qwen4_idx_block_key_tensor(gbk, gikc, gpos3, a->base, a->size, gik_off, n_blocks - 1, 1,
                                                          ratio, Di, n_rot, (float)base, (float)eps), "block key");
        }
        const bool sparse = n_blocks > k_blocks;
        if (sparse) {
            require_ok(ds4_gpu_core_indexer_block_scores_tensor(gscore, NULL, giqo, gbk, 1, n_blocks, Hi, Di, pos, ratio), "idx score");
            require_ok(ds4_gpu_core_indexer_topk_radix_tensor(gselb, gscore, NULL, n_blocks, 1, k_blocks), "idx select");
            {
                ds4_gpu_tensor *gref = ds4_gpu_tensor_alloc((uint64_t)k_blocks * 4);
                require_ok(gref && ds4_gpu_indexer_topk_tensor(gref, gscore, n_blocks, 1, k_blocks), "topk ref");
                int32_t got_sel[64], ref_sel[64];
                require_ok(k_blocks <= 64 && ds4_gpu_tensor_read(gselb, 0, got_sel, k_blocks * 4) &&
                           ds4_gpu_tensor_read(gref, 0, ref_sel, k_blocks * 4), "sel read");
                for (uint32_t i = 0; i < k_blocks; i++) {
                    bool found = false;
                    for (uint32_t j = 0; j < k_blocks; j++) found |= got_sel[j] == ref_sel[i];
                    require_ok(found, "radix select matches argsort set");
                }
                ds4_gpu_tensor_free(gref);
            }
            require_ok(ds4_gpu_core_expand_block_selection_tensor(gselt, gnsel, gselb, 1, k_blocks, ratio, pos, sel_stride), "idx expand");
        }
        require_ok(ds4_gpu_qwen4_attn_decode_tensor(vout, gq, ggate, gkc, gvc, gselt, gnsel, (pos % 2) ? NULL : gpart,
                                                    1, H, Hkv, D, pos, sparse, sel_stride, scale), "attn decode");
        ds4_gpu_tensor_free(vout); ds4_gpu_tensor_free(vik); ds4_gpu_tensor_free(viq);
        ds4_gpu_tensor_free(vv); ds4_gpu_tensor_free(vk); ds4_gpu_tensor_free(vqg);
    }
    char name[96];
    snprintf(name, sizeof(name), "attention H=%u/%u D=%u k=%u n=%u", H, Hkv, D, k_blocks, n_pos);
    check_tensor(name, gout, ref_out, (uint64_t)n_pos * H * D, 5e-4);

    ds4_gpu_tensor_free(gout); ds4_gpu_tensor_free(gnsel); ds4_gpu_tensor_free(gselt); ds4_gpu_tensor_free(gselb);
    ds4_gpu_tensor_free(gscore); ds4_gpu_tensor_free(gbk); ds4_gpu_tensor_free(gikc); ds4_gpu_tensor_free(giqo);
    ds4_gpu_tensor_free(gvc); ds4_gpu_tensor_free(gkc); ds4_gpu_tensor_free(ggate); ds4_gpu_tensor_free(gq);
    ds4_gpu_tensor_free(gik); ds4_gpu_tensor_free(giq); ds4_gpu_tensor_free(gvp); ds4_gpu_tensor_free(gkp); ds4_gpu_tensor_free(gqg);
    free(p); free(sel); free(score); free(iqn); free(qn); free(ref_out); free(vc); free(kc);
    free(ik); free(iq); free(vp); free(kp); free(qg);
    free(gq_w); free(gk_w); free(giq_w); free(gik_w);
}

#ifdef __APPLE__
static void same_bytes(const char *what, uint32_t row, const ds4_gpu_tensor *ta, uint64_t offa,
                       const ds4_gpu_tensor *tb, uint64_t offb, uint64_t bytes) {
    uint8_t *a = malloc(bytes), *b = malloc(bytes);
    require_ok(ds4_gpu_tensor_read(ta, offa, a, bytes) && ds4_gpu_tensor_read(tb, offb, b, bytes), "rows read");
    for (uint64_t i = 0; i < bytes; i++) {
        if (a[i] != b[i]) {
            fprintf(stderr, "attention rows: %s differs for row %u at byte %llu (%02x vs %02x)\n",
                    what, row, (unsigned long long)i, a[i], b[i]);
            exit(1);
        }
    }
    free(a); free(b);
}

static void test_attention_rows(arena_t *a) {
    const uint32_t H = 8, Hkv = 2, D = 256, n_rot = 64, Hi = 4, Di = 128, k_blocks = 4, ratio = 4, R = 4;
    const uint32_t sparse_pos = (k_blocks + 1) * ratio - 1;
    const uint32_t pos_of[4] = { 5, 11, sparse_pos, 140 };
    const double base = 1.0e7, eps = 1e-6;
    const float scale = 1.0f / sqrtf((float)D);
    const uint32_t sel_stride = k_blocks * ratio + ratio;
    const uint64_t q_dim = (uint64_t)H * D, kv_dim = (uint64_t)Hkv * D, iq_dim = (uint64_t)Hi * Di;
    double *gq_w, *gk_w, *giq_w, *gik_w;
    const uint64_t gq_off = arena_f32(a, D, &gq_w, 0.5f, 1.5f);
    const uint64_t gk_off = arena_f32(a, D, &gk_w, 0.5f, 1.5f);
    const uint64_t giq_off = arena_f32(a, Di, &giq_w, 0.5f, 1.5f);
    const uint64_t gik_off = arena_f32(a, Di, &gik_w, 0.5f, 1.5f);
    uint32_t n_block_stride = 0, cap_max = 0;
    for (uint32_t r = 0; r < R; r++) {
        if ((pos_of[r] + 1) / ratio > n_block_stride) n_block_stride = (pos_of[r] + 1) / ratio;
        if (pos_of[r] + 4 > cap_max) cap_max = pos_of[r] + 4;
    }
    const uint32_t n_tiles = (n_block_stride + 7) / 8;

    float *qg = rand_vec(R * 2 * q_dim, 1.0f), *kp = rand_vec(R * kv_dim, 1.0f), *vp = rand_vec(R * kv_dim, 1.0f);
    float *iq = rand_vec(R * iq_dim, 1.0f), *ik = rand_vec(R * Di, 1.0f);
    ds4_gpu_tensor *gqg = upload(qg, R * 2 * q_dim), *gkp = upload(kp, R * kv_dim), *gvp = upload(vp, R * kv_dim);
    ds4_gpu_tensor *giq = upload(iq, R * iq_dim), *gik = upload(ik, R * Di);
    ds4_gpu_tensor *q[2], *gate[2], *iqn[2], *out[2], *score[2], *tile_max[2], *selb[2], *selt[2], *nsel[2];
    ds4_gpu_tensor *kc[2][4], *vc[2][4], *ikc[2][4], *bk[2][4], *pos3[4];
    for (int p = 0; p < 2; p++) {
        q[p] = upload(NULL, R * q_dim); gate[p] = upload(NULL, R * q_dim); iqn[p] = upload(NULL, R * iq_dim);
        out[p] = upload(NULL, R * q_dim); score[p] = upload(NULL, (uint64_t)R * n_block_stride);
        tile_max[p] = ds4_gpu_tensor_alloc((uint64_t)R * n_tiles * 4);
        selb[p] = ds4_gpu_tensor_alloc((uint64_t)R * k_blocks * 4);
        selt[p] = ds4_gpu_tensor_alloc((uint64_t)R * sel_stride * 4);
        nsel[p] = ds4_gpu_tensor_alloc((uint64_t)R * 4);
        require_ok(tile_max[p] && selb[p] && selt[p] && nsel[p], "attention rows allocs");
    }
    for (uint32_t r = 0; r < R; r++) {
        const uint32_t cap = pos_of[r] + 4, n_bk = cap / ratio + 1;
        uint16_t *kh = malloc(cap * kv_dim * 2), *vh = malloc(cap * kv_dim * 2), *bh = malloc((uint64_t)n_bk * Di * 2);
        float *ikh = rand_vec((uint64_t)cap * Di, 1.0f);
        uint32_t *p3 = calloc((size_t)cap * 4, sizeof(uint32_t));
        for (uint64_t i = 0; i < cap * kv_dim; i++) { kh[i] = f32_to_f16(frand()); vh[i] = f32_to_f16(frand()); }
        for (uint64_t i = 0; i < (uint64_t)n_bk * Di; i++) bh[i] = f32_to_f16(frand());
        for (uint32_t p = 0; p < cap; p++) p3[p * 4] = p3[p * 4 + 1] = p3[p * 4 + 2] = p;
        pos3[r] = ds4_gpu_tensor_alloc((uint64_t)cap * 16);
        require_ok(pos3[r] && ds4_gpu_tensor_write(pos3[r], 0, p3, (uint64_t)cap * 16), "rows pos3");
        for (int p = 0; p < 2; p++) {
            kc[p][r] = ds4_gpu_tensor_alloc(cap * kv_dim * 2); vc[p][r] = ds4_gpu_tensor_alloc(cap * kv_dim * 2);
            ikc[p][r] = ds4_gpu_tensor_alloc((uint64_t)cap * Di * 4); bk[p][r] = ds4_gpu_tensor_alloc((uint64_t)n_bk * Di * 2);
            require_ok(kc[p][r] && vc[p][r] && ikc[p][r] && bk[p][r] &&
                       ds4_gpu_tensor_write(kc[p][r], 0, kh, cap * kv_dim * 2) &&
                       ds4_gpu_tensor_write(vc[p][r], 0, vh, cap * kv_dim * 2) &&
                       ds4_gpu_tensor_write(ikc[p][r], 0, ikh, (uint64_t)cap * Di * 4) &&
                       ds4_gpu_tensor_write(bk[p][r], 0, bh, (uint64_t)n_bk * Di * 2), "rows caches");
        }
        free(kh); free(vh); free(bh); free(ikh); free(p3);
    }

    ds4_gpu_tensor *part1 = upload(NULL, ds4_gpu_core_gqa_attn_part_floats(1, H, D));
    for (uint32_t r = 0; r < R; r++) {
        const uint32_t pos = pos_of[r], n_blocks = (pos + 1) / ratio;
        const bool sparse = pos >= sparse_pos;
        ds4_gpu_tensor *v[16] = {
            ds4_gpu_tensor_view(gqg, r * 2 * q_dim * 4, 2 * q_dim * 4), ds4_gpu_tensor_view(gkp, r * kv_dim * 4, kv_dim * 4),
            ds4_gpu_tensor_view(gvp, r * kv_dim * 4, kv_dim * 4), ds4_gpu_tensor_view(giq, r * iq_dim * 4, iq_dim * 4),
            ds4_gpu_tensor_view(gik, (uint64_t)r * Di * 4, Di * 4), ds4_gpu_tensor_view(q[0], r * q_dim * 4, q_dim * 4),
            ds4_gpu_tensor_view(gate[0], r * q_dim * 4, q_dim * 4), ds4_gpu_tensor_view(iqn[0], r * iq_dim * 4, iq_dim * 4),
            ds4_gpu_tensor_view(out[0], r * q_dim * 4, q_dim * 4),
            ds4_gpu_tensor_view(score[0], (uint64_t)r * n_block_stride * 4, (uint64_t)n_block_stride * 4),
            ds4_gpu_tensor_view(tile_max[0], (uint64_t)r * n_tiles * 4, (uint64_t)n_tiles * 4),
            ds4_gpu_tensor_view(selb[0], (uint64_t)r * k_blocks * 4, (uint64_t)k_blocks * 4),
            ds4_gpu_tensor_view(selt[0], (uint64_t)r * sel_stride * 4, (uint64_t)sel_stride * 4),
            ds4_gpu_tensor_view(nsel[0], (uint64_t)r * 4, 4), NULL, NULL };
        for (int i = 0; i < 14; i++) require_ok(v[i] != NULL, "rows views");
        require_ok(ds4_gpu_qwen4_attn_prep_tensor(v[5], v[6], kc[0][r], vc[0][r], v[7], ikc[0][r], v[0], v[1], v[2], v[3], v[4],
                                                  pos3[r], a->base, a->size, gq_off, gk_off, giq_off, 1, H, Hkv, D, n_rot, Hi, Di,
                                                  pos, pos + 4, (float)base, (float)eps), "rows: prep");
        if ((pos + 1) % ratio == 0) {
            require_ok(ds4_gpu_qwen4_idx_block_key_tensor(bk[0][r], ikc[0][r], pos3[r], a->base, a->size, gik_off, n_blocks - 1, 1,
                                                          ratio, Di, n_rot, (float)base, (float)eps), "rows: block key");
        }
        if (sparse) {
            require_ok(ds4_gpu_core_indexer_block_scores_tensor(v[9], v[10], v[7], bk[0][r], 1, n_blocks, Hi, Di, pos, ratio), "rows: score");
            require_ok(ds4_gpu_core_indexer_topk_radix_tensor(v[11], v[9], v[10], n_blocks, 1, k_blocks), "rows: select");
            require_ok(ds4_gpu_core_expand_block_selection_tensor(v[12], v[13], v[11], 1, k_blocks, ratio, pos, sel_stride), "rows: expand");
        }
        require_ok(ds4_gpu_qwen4_attn_decode_tensor(v[8], v[5], v[6], kc[0][r], vc[0][r], v[12], v[13], part1,
                                                    1, H, Hkv, D, pos, sparse, sel_stride, scale), "rows: decode");
        for (int i = 0; i < 14; i++) ds4_gpu_tensor_free(v[i]);
    }

    ds4_gpu_tensor *table = ds4_gpu_tensor_alloc((uint64_t)R * DS4_GPU_QWEN4_ATTN_ROW_BYTES);
    ds4_gpu_tensor *partR = upload(NULL, ds4_gpu_core_gqa_attn_part_floats(R, H, D));
    ds4_gpu_qwen4_attn_row rows[4];
    for (uint32_t r = 0; r < R; r++) {
        rows[r].k_cache = kc[1][r]; rows[r].v_cache = vc[1][r]; rows[r].ik_cache = ikc[1][r]; rows[r].block_key = bk[1][r];
        rows[r].pos3 = pos3[r]; rows[r].pos = pos_of[r]; rows[r].use_sel = pos_of[r] >= sparse_pos;
    }
    require_ok(table && ds4_gpu_qwen4_attn_rows_stage(table, 0, rows, R, ratio), "rows: stage");
    require_ok(ds4_gpu_qwen4_attn_prep_rows_tensor(q[1], gate[1], iqn[1], gqg, gkp, gvp, giq, gik, table, 0, rows, R,
                                                   a->base, a->size, gq_off, gk_off, giq_off, H, Hkv, D, n_rot, Hi, Di,
                                                   (float)base, (float)eps), "rows: prep rows");
    require_ok(ds4_gpu_qwen4_idx_block_key_rows_tensor(table, 0, rows, R, a->base, a->size, gik_off, ratio, Di, n_rot,
                                                       (float)base, (float)eps), "rows: block key rows");
    require_ok(ds4_gpu_qwen4_idx_score_rows_tensor(score[1], tile_max[1], iqn[1], table, 0, rows, R, n_block_stride, Hi, Di, ratio),
               "rows: score rows");
    require_ok(ds4_gpu_qwen4_idx_select_rows_tensor(selb[1], score[1], tile_max[1], table, 0, rows, R, n_block_stride, k_blocks),
               "rows: select rows");
    require_ok(ds4_gpu_qwen4_idx_expand_rows_tensor(selt[1], nsel[1], selb[1], table, 0, R, k_blocks, ratio, sel_stride),
               "rows: expand rows");
    require_ok(ds4_gpu_qwen4_attn_decode_rows_tensor(out[1], q[1], gate[1], selt[1], nsel[1], partR, table, 0, rows, R,
                                                     H, Hkv, D, sel_stride, scale), "rows: decode rows");

    same_bytes("q", R, q[0], 0, q[1], 0, R * q_dim * 4);
    same_bytes("gate", R, gate[0], 0, gate[1], 0, R * q_dim * 4);
    same_bytes("indexer q", R, iqn[0], 0, iqn[1], 0, R * iq_dim * 4);
    same_bytes("output", R, out[0], 0, out[1], 0, R * q_dim * 4);
    for (uint32_t r = 0; r < R; r++) {
        const uint32_t pos = pos_of[r], cap = pos + 4, n_blocks = (pos + 1) / ratio;
        same_bytes("k cache", r, kc[0][r], 0, kc[1][r], 0, cap * kv_dim * 2);
        same_bytes("v cache", r, vc[0][r], 0, vc[1][r], 0, cap * kv_dim * 2);
        same_bytes("indexer k cache", r, ikc[0][r], 0, ikc[1][r], 0, (uint64_t)cap * Di * 4);
        same_bytes("block keys", r, bk[0][r], 0, bk[1][r], 0, (uint64_t)(cap / ratio + 1) * Di * 2);
        if (pos < sparse_pos) continue;
        uint32_t n_sel_a = 0;
        require_ok(ds4_gpu_tensor_read(nsel[0], (uint64_t)r * 4, &n_sel_a, 4), "rows: n_sel read");
        same_bytes("scores", r, score[0], (uint64_t)r * n_block_stride * 4, score[1], (uint64_t)r * n_block_stride * 4,
                   (uint64_t)n_blocks * 4);
        same_bytes("selected blocks", r, selb[0], (uint64_t)r * k_blocks * 4, selb[1], (uint64_t)r * k_blocks * 4,
                   (uint64_t)k_blocks * 4);
        same_bytes("selected count", r, nsel[0], (uint64_t)r * 4, nsel[1], (uint64_t)r * 4, 4);
        same_bytes("selected tokens", r, selt[0], (uint64_t)r * sel_stride * 4, selt[1], (uint64_t)r * sel_stride * 4,
                   (uint64_t)n_sel_a * 4);
    }
    printf("  attention rows: dense, block-completing and sparse rows byte-exact against the per-row kernels\n");

    ds4_gpu_tensor_free(partR); ds4_gpu_tensor_free(table); ds4_gpu_tensor_free(part1);
    for (uint32_t r = 0; r < R; r++) {
        ds4_gpu_tensor_free(pos3[r]);
        for (int p = 0; p < 2; p++) {
            ds4_gpu_tensor_free(kc[p][r]); ds4_gpu_tensor_free(vc[p][r]);
            ds4_gpu_tensor_free(ikc[p][r]); ds4_gpu_tensor_free(bk[p][r]);
        }
    }
    for (int p = 0; p < 2; p++) {
        ds4_gpu_tensor_free(q[p]); ds4_gpu_tensor_free(gate[p]); ds4_gpu_tensor_free(iqn[p]); ds4_gpu_tensor_free(out[p]);
        ds4_gpu_tensor_free(score[p]); ds4_gpu_tensor_free(tile_max[p]); ds4_gpu_tensor_free(selb[p]);
        ds4_gpu_tensor_free(selt[p]); ds4_gpu_tensor_free(nsel[p]);
    }
    ds4_gpu_tensor_free(gik); ds4_gpu_tensor_free(giq); ds4_gpu_tensor_free(gvp); ds4_gpu_tensor_free(gkp); ds4_gpu_tensor_free(gqg);
    free(ik); free(iq); free(vp); free(kp); free(qg);
    free(gq_w); free(gk_w); free(giq_w); free(gik_w);
}

static void test_attention_rows_tp_split(arena_t *a, uint32_t H, uint32_t Hkv, uint32_t world) {
    const uint32_t D = 256, n_rot = 64, Hi = 4, Di = 128, k_blocks = 4, ratio = 4, R = 4;
    const uint32_t tp_heads = H / world, group = H / Hkv;
    const uint32_t sparse_pos = (k_blocks + 1) * ratio - 1;
    const uint32_t pos_of[4] = { 5, 11, sparse_pos, 140 };
    const double base = 1.0e7, eps = 1e-6;
    const float scale = 1.0f / sqrtf((float)D);
    const uint32_t sel_stride = k_blocks * ratio + ratio;
    const uint64_t q_dim = (uint64_t)H * D, q_loc = (uint64_t)tp_heads * D;
    const uint64_t kv_dim = (uint64_t)Hkv * D, iq_dim = (uint64_t)Hi * Di;
    double *gq_w, *gk_w, *giq_w, *gik_w;
    const uint64_t gq_off = arena_f32(a, D, &gq_w, 0.5f, 1.5f);
    const uint64_t gk_off = arena_f32(a, D, &gk_w, 0.5f, 1.5f);
    const uint64_t giq_off = arena_f32(a, Di, &giq_w, 0.5f, 1.5f);
    const uint64_t gik_off = arena_f32(a, Di, &gik_w, 0.5f, 1.5f);
    uint32_t n_block_stride = 0;
    for (uint32_t r = 0; r < R; r++) {
        if ((pos_of[r] + 1) / ratio > n_block_stride) n_block_stride = (pos_of[r] + 1) / ratio;
    }
    const uint32_t n_tiles = (n_block_stride + 7) / 8;

    float *qg = rand_vec(R * 2 * q_dim, 1.0f), *kp = rand_vec(R * kv_dim, 1.0f), *vp = rand_vec(R * kv_dim, 1.0f);
    float *iq = rand_vec(R * iq_dim, 1.0f), *ik = rand_vec(R * Di, 1.0f);
    ds4_gpu_tensor *gqg = upload(qg, R * 2 * q_dim), *gkp = upload(kp, R * kv_dim), *gvp = upload(vp, R * kv_dim);
    ds4_gpu_tensor *giq = upload(iq, R * iq_dim), *gik = upload(ik, R * Di);

    uint16_t *kh0[4], *vh0[4], *bh0[4];
    float *ikh0[4];
    ds4_gpu_tensor *pos3[4], *kc_ref[4], *vc_ref[4], *ikc_ref[4], *bk_ref[4];
    ds4_gpu_tensor *kc_rk[4], *vc_rk[4], *ikc_rk[4], *bk_rk[4];
    for (uint32_t r = 0; r < R; r++) {
        const uint32_t cap = pos_of[r] + 4, n_bk = cap / ratio + 1;
        kh0[r] = malloc(cap * kv_dim * 2); vh0[r] = malloc(cap * kv_dim * 2);
        bh0[r] = malloc((uint64_t)n_bk * Di * 2); ikh0[r] = rand_vec((uint64_t)cap * Di, 1.0f);
        uint32_t *p3 = calloc((size_t)cap * 4, sizeof(uint32_t));
        for (uint64_t i = 0; i < cap * kv_dim; i++) { kh0[r][i] = f32_to_f16(frand()); vh0[r][i] = f32_to_f16(frand()); }
        for (uint64_t i = 0; i < (uint64_t)n_bk * Di; i++) bh0[r][i] = f32_to_f16(frand());
        for (uint32_t p = 0; p < cap; p++) p3[p * 4] = p3[p * 4 + 1] = p3[p * 4 + 2] = p;
        pos3[r] = ds4_gpu_tensor_alloc((uint64_t)cap * 16);
        kc_ref[r] = ds4_gpu_tensor_alloc(cap * kv_dim * 2); vc_ref[r] = ds4_gpu_tensor_alloc(cap * kv_dim * 2);
        ikc_ref[r] = ds4_gpu_tensor_alloc((uint64_t)cap * Di * 4); bk_ref[r] = ds4_gpu_tensor_alloc((uint64_t)n_bk * Di * 2);
        kc_rk[r] = ds4_gpu_tensor_alloc(cap * kv_dim * 2); vc_rk[r] = ds4_gpu_tensor_alloc(cap * kv_dim * 2);
        ikc_rk[r] = ds4_gpu_tensor_alloc((uint64_t)cap * Di * 4); bk_rk[r] = ds4_gpu_tensor_alloc((uint64_t)n_bk * Di * 2);
        require_ok(pos3[r] && kc_ref[r] && vc_ref[r] && ikc_ref[r] && bk_ref[r] &&
                   kc_rk[r] && vc_rk[r] && ikc_rk[r] && bk_rk[r] &&
                   ds4_gpu_tensor_write(pos3[r], 0, p3, (uint64_t)cap * 16) &&
                   ds4_gpu_tensor_write(kc_ref[r], 0, kh0[r], cap * kv_dim * 2) &&
                   ds4_gpu_tensor_write(vc_ref[r], 0, vh0[r], cap * kv_dim * 2) &&
                   ds4_gpu_tensor_write(ikc_ref[r], 0, ikh0[r], (uint64_t)cap * Di * 4) &&
                   ds4_gpu_tensor_write(bk_ref[r], 0, bh0[r], (uint64_t)n_bk * Di * 2), "tp rows caches");
        free(p3);
    }

    ds4_gpu_tensor *q_ref = upload(NULL, R * q_dim), *gate_ref = upload(NULL, R * q_dim);
    ds4_gpu_tensor *iqn_ref = upload(NULL, R * iq_dim), *out_ref = upload(NULL, R * q_dim);
    ds4_gpu_tensor *score = upload(NULL, (uint64_t)R * n_block_stride);
    ds4_gpu_tensor *tile_max = ds4_gpu_tensor_alloc((uint64_t)R * n_tiles * 4);
    ds4_gpu_tensor *selb = ds4_gpu_tensor_alloc((uint64_t)R * k_blocks * 4);
    ds4_gpu_tensor *selt = ds4_gpu_tensor_alloc((uint64_t)R * sel_stride * 4);
    ds4_gpu_tensor *nsel = ds4_gpu_tensor_alloc((uint64_t)R * 4);
    ds4_gpu_tensor *table = ds4_gpu_tensor_alloc((uint64_t)R * DS4_GPU_QWEN4_ATTN_ROW_BYTES);
    ds4_gpu_tensor *partR = upload(NULL, ds4_gpu_core_gqa_attn_part_floats(R, H, D));
    require_ok(tile_max && selb && selt && nsel && table, "tp rows scratch");

    ds4_gpu_qwen4_attn_row rows[4];
    for (uint32_t r = 0; r < R; r++) {
        rows[r] = (ds4_gpu_qwen4_attn_row){ kc_ref[r], vc_ref[r], ikc_ref[r], bk_ref[r], pos3[r],
                                            pos_of[r], pos_of[r] >= sparse_pos };
    }
    ds4_gpu_qwen4_set_attn_kv_window(0, 0);
    require_ok(ds4_gpu_qwen4_attn_rows_stage(table, 0, rows, R, ratio) &&
               ds4_gpu_qwen4_attn_prep_rows_tensor(q_ref, gate_ref, iqn_ref, gqg, gkp, gvp, giq, gik, table, 0,
                                                   rows, R, a->base, a->size, gq_off, gk_off, giq_off,
                                                   H, Hkv, D, n_rot, Hi, Di, (float)base, (float)eps) &&
               ds4_gpu_qwen4_idx_block_key_rows_tensor(table, 0, rows, R, a->base, a->size, gik_off,
                                                       ratio, Di, n_rot, (float)base, (float)eps) &&
               ds4_gpu_qwen4_idx_score_rows_tensor(score, tile_max, iqn_ref, table, 0, rows, R,
                                                   n_block_stride, Hi, Di, ratio) &&
               ds4_gpu_qwen4_idx_select_rows_tensor(selb, score, tile_max, table, 0, rows, R,
                                                    n_block_stride, k_blocks) &&
               ds4_gpu_qwen4_idx_expand_rows_tensor(selt, nsel, selb, table, 0, R, k_blocks, ratio, sel_stride) &&
               ds4_gpu_qwen4_attn_decode_rows_tensor(out_ref, q_ref, gate_ref, selt, nsel, partR, table, 0,
                                                     rows, R, H, Hkv, D, sel_stride, scale),
               "tp rows: unsplit ref");

    float *qg_loc = malloc(R * 2 * q_loc * sizeof(float));
    ds4_gpu_tensor *gqg_rk = upload(NULL, R * 2 * q_loc), *q_rk = upload(NULL, R * q_loc);
    ds4_gpu_tensor *gate_rk = upload(NULL, R * q_loc), *iqn_rk = upload(NULL, R * iq_dim);
    ds4_gpu_tensor *out_rk = upload(NULL, R * q_loc);
    require_ok(qg_loc != NULL, "tp rows qg_loc");

    for (uint32_t rk = 0; rk < world; rk++) {
        const uint32_t head0 = rk * tp_heads;
        const uint32_t kv0 = head0 / group;
        for (uint32_t r = 0; r < R; r++) {
            const uint32_t cap = pos_of[r] + 4, n_bk = cap / ratio + 1;
            memcpy(qg_loc + r * 2 * q_loc, qg + (r * q_dim + (uint64_t)head0 * D) * 2, 2 * q_loc * sizeof(float));
            require_ok(ds4_gpu_tensor_write(kc_rk[r], 0, kh0[r], cap * kv_dim * 2) &&
                       ds4_gpu_tensor_write(vc_rk[r], 0, vh0[r], cap * kv_dim * 2) &&
                       ds4_gpu_tensor_write(ikc_rk[r], 0, ikh0[r], (uint64_t)cap * Di * 4) &&
                       ds4_gpu_tensor_write(bk_rk[r], 0, bh0[r], (uint64_t)n_bk * Di * 2), "tp rows reset");
            rows[r] = (ds4_gpu_qwen4_attn_row){ kc_rk[r], vc_rk[r], ikc_rk[r], bk_rk[r], pos3[r],
                                                pos_of[r], pos_of[r] >= sparse_pos };
        }
        require_ok(ds4_gpu_tensor_write(gqg_rk, 0, qg_loc, R * 2 * q_loc * sizeof(float)), "tp rows write qg");
        ds4_gpu_qwen4_set_attn_kv_window(kv0, Hkv);
        require_ok(ds4_gpu_qwen4_attn_rows_stage(table, 0, rows, R, ratio) &&
                   ds4_gpu_qwen4_attn_prep_rows_tensor(q_rk, gate_rk, iqn_rk, gqg_rk, gkp, gvp, giq, gik, table, 0,
                                                       rows, R, a->base, a->size, gq_off, gk_off, giq_off,
                                                       tp_heads, Hkv, D, n_rot, Hi, Di, (float)base, (float)eps) &&
                   ds4_gpu_qwen4_idx_block_key_rows_tensor(table, 0, rows, R, a->base, a->size, gik_off,
                                                           ratio, Di, n_rot, (float)base, (float)eps) &&
                   ds4_gpu_qwen4_idx_score_rows_tensor(score, tile_max, iqn_rk, table, 0, rows, R,
                                                       n_block_stride, Hi, Di, ratio) &&
                   ds4_gpu_qwen4_idx_select_rows_tensor(selb, score, tile_max, table, 0, rows, R,
                                                        n_block_stride, k_blocks) &&
                   ds4_gpu_qwen4_idx_expand_rows_tensor(selt, nsel, selb, table, 0, R, k_blocks, ratio, sel_stride) &&
                   ds4_gpu_qwen4_attn_decode_rows_tensor(out_rk, q_rk, gate_rk, selt, nsel, partR, table, 0,
                                                         rows, R, tp_heads, 1u, D, sel_stride, scale),
                   "tp rows: split rank");
        for (uint32_t r = 0; r < R; r++) {
            const uint32_t cap = pos_of[r] + 4;
            const uint64_t ref_off = (r * q_dim + (uint64_t)head0 * D) * sizeof(float);
            const uint64_t rk_off = r * q_loc * sizeof(float);
            same_bytes("tp q", r, q_ref, ref_off, q_rk, rk_off, q_loc * sizeof(float));
            same_bytes("tp gate", r, gate_ref, ref_off, gate_rk, rk_off, q_loc * sizeof(float));
            same_bytes("tp output", r, out_ref, ref_off, out_rk, rk_off, q_loc * sizeof(float));
            same_bytes("tp k cache", r, kc_ref[r], 0, kc_rk[r], 0, cap * kv_dim * 2);
            same_bytes("tp v cache", r, vc_ref[r], 0, vc_rk[r], 0, cap * kv_dim * 2);
            same_bytes("tp indexer k cache", r, ikc_ref[r], 0, ikc_rk[r], 0, (uint64_t)cap * Di * 4);
            same_bytes("tp block keys", r, bk_ref[r], 0, bk_rk[r], 0, (uint64_t)(cap / ratio + 1) * Di * 2);
        }
    }
    ds4_gpu_qwen4_set_attn_kv_window(Hkv, Hkv);
    require_ok(!ds4_gpu_qwen4_attn_decode_rows_tensor(out_rk, q_rk, gate_rk, selt, nsel, partR, table, 0,
                                                      rows, R, tp_heads, 1u, D, sel_stride, scale),
               "tp rows: oob kv0 refused");
    ds4_gpu_qwen4_set_attn_kv_window(0, 0);
    printf("  attention rows TP split (H=%u Hkv=%u world=%u): all ranks byte-exact against unsplit + oob kv0 refused\n",
           H, Hkv, world);

    free(qg_loc);
    ds4_gpu_tensor_free(out_rk); ds4_gpu_tensor_free(iqn_rk); ds4_gpu_tensor_free(gate_rk);
    ds4_gpu_tensor_free(q_rk); ds4_gpu_tensor_free(gqg_rk);
    ds4_gpu_tensor_free(partR); ds4_gpu_tensor_free(table);
    ds4_gpu_tensor_free(nsel); ds4_gpu_tensor_free(selt); ds4_gpu_tensor_free(selb);
    ds4_gpu_tensor_free(tile_max); ds4_gpu_tensor_free(score);
    ds4_gpu_tensor_free(out_ref); ds4_gpu_tensor_free(iqn_ref); ds4_gpu_tensor_free(gate_ref); ds4_gpu_tensor_free(q_ref);
    for (uint32_t r = 0; r < R; r++) {
        ds4_gpu_tensor_free(pos3[r]);
        ds4_gpu_tensor_free(kc_ref[r]); ds4_gpu_tensor_free(vc_ref[r]);
        ds4_gpu_tensor_free(ikc_ref[r]); ds4_gpu_tensor_free(bk_ref[r]);
        ds4_gpu_tensor_free(kc_rk[r]); ds4_gpu_tensor_free(vc_rk[r]);
        ds4_gpu_tensor_free(ikc_rk[r]); ds4_gpu_tensor_free(bk_rk[r]);
        free(kh0[r]); free(vh0[r]); free(bh0[r]); free(ikh0[r]);
    }
    ds4_gpu_tensor_free(gik); ds4_gpu_tensor_free(giq); ds4_gpu_tensor_free(gvp); ds4_gpu_tensor_free(gkp); ds4_gpu_tensor_free(gqg);
    free(ik); free(iq); free(vp); free(kp); free(qg);
    free(gq_w); free(gk_w); free(giq_w); free(gik_w);
}

static void test_attention_verify_rows(uint32_t H, uint32_t Hkv, uint32_t D) {
    const uint32_t cap = 64, Tmax = 4;
    const uint64_t q_dim = (uint64_t)H * D, kv_dim = (uint64_t)Hkv * D;
    const float scale = 1.0f / sqrtf((float)D);
    uint16_t *kh = malloc(cap * kv_dim * 2), *vh = malloc(cap * kv_dim * 2);
    for (uint64_t i = 0; i < cap * kv_dim; i++) { kh[i] = f32_to_f16(frand()); vh[i] = f32_to_f16(frand()); }
    ds4_gpu_tensor *kc = ds4_gpu_tensor_alloc(cap * kv_dim * 2), *vc = ds4_gpu_tensor_alloc(cap * kv_dim * 2);
    require_ok(kc && vc && ds4_gpu_tensor_write(kc, 0, kh, cap * kv_dim * 2) &&
               ds4_gpu_tensor_write(vc, 0, vh, cap * kv_dim * 2), "verify rows: caches");
    float *qh = rand_vec(Tmax * q_dim, 1.0f), *gh = rand_vec(Tmax * q_dim, 1.0f);
    ds4_gpu_tensor *q = upload(qh, Tmax * q_dim), *gate = upload(gh, Tmax * q_dim);
    ds4_gpu_tensor *out_rows = upload(NULL, Tmax * q_dim), *out_one = upload(NULL, q_dim);
    ds4_gpu_tensor *part = upload(NULL, ds4_gpu_core_gqa_attn_part_floats(Tmax, H, D));
    float *poison = poison_vec(Tmax * q_dim);
    uint32_t calls = 0;
    for (uint32_t T = 2; T <= Tmax; T++) {
        for (uint32_t pos0 = 1; pos0 + T <= 48; pos0++) {
            require_ok(ds4_gpu_tensor_write(out_rows, 0, poison, T * q_dim * sizeof(float)) &&
                       ds4_gpu_tensor_write(part, 0, poison, T * q_dim * sizeof(float)), "verify rows: poison");
            require_ok(ds4_gpu_qwen4_attn_decode_tensor(out_rows, q, gate, kc, vc, NULL, NULL, part,
                                                        T, H, Hkv, D, pos0, false, 0, scale), "verify rows: rows");
            for (uint32_t r = 0; r < T; r++) {
                ds4_gpu_tensor *qr = ds4_gpu_tensor_view(q, (uint64_t)r * q_dim * 4, q_dim * 4);
                ds4_gpu_tensor *gr = ds4_gpu_tensor_view(gate, (uint64_t)r * q_dim * 4, q_dim * 4);
                require_ok(qr && gr && ds4_gpu_tensor_write(out_one, 0, poison, q_dim * sizeof(float)) &&
                           ds4_gpu_qwen4_attn_decode_tensor(out_one, qr, gr, kc, vc, NULL, NULL, part,
                                                            1, H, Hkv, D, pos0 + r, false, 0, scale),
                           "verify rows: one row");
                char what[96];
                snprintf(what, sizeof(what), "verify rows H=%u/%u D=%u T=%u pos0=%u", H, Hkv, D, T, pos0);
                same_bytes(what, r, out_rows, (uint64_t)r * q_dim * 4, out_one, 0, q_dim * 4);
                ds4_gpu_tensor_free(qr);
                ds4_gpu_tensor_free(gr);
                calls++;
            }
        }
    }
    printf("attention verify rows H=%u/%u D=%u: %u rows, each the one-row call's bytes: PASS\n", H, Hkv, D, calls);
    ds4_gpu_tensor_free(part); ds4_gpu_tensor_free(out_one); ds4_gpu_tensor_free(out_rows);
    ds4_gpu_tensor_free(gate); ds4_gpu_tensor_free(q); ds4_gpu_tensor_free(vc); ds4_gpu_tensor_free(kc);
    free(poison); free(gh); free(qh); free(vh); free(kh);
}

static void test_gqa_6x2_and_max16(void) {
    static const struct { uint32_t H, Hkv, D, pos0, T; } cases[] = {
        { 24u, 2u, 256u, 700u, 1u },
        { 24u, 2u, 256u, 1500u, 3u },
        { 8u, 2u, 128u, 700u, 2u },
    };
    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ci++) {
        const uint32_t H = cases[ci].H, Hkv = cases[ci].Hkv, D = cases[ci].D;
        const uint32_t pos0 = cases[ci].pos0, T = cases[ci].T, cap = pos0 + T + 4u;
        const uint64_t q_dim = (uint64_t)H * D, kv_dim = (uint64_t)Hkv * D;
        const float scale = 1.0f / sqrtf((float)D);
        uint16_t *kh = malloc((size_t)cap * kv_dim * 2), *vh = malloc((size_t)cap * kv_dim * 2);
        require_ok(kh && vh, "gqa 6x2/max16: kv alloc");
        for (uint64_t i = 0; i < (uint64_t)cap * kv_dim; i++) {
            kh[i] = f32_to_f16(frand() * 0.5f);
            vh[i] = f32_to_f16(frand() * 0.5f);
        }
        ds4_gpu_tensor *kc = ds4_gpu_tensor_alloc((uint64_t)cap * kv_dim * 2);
        ds4_gpu_tensor *vc = ds4_gpu_tensor_alloc((uint64_t)cap * kv_dim * 2);
        float *qh = rand_vec((uint64_t)T * q_dim, 0.5f), *gh = rand_vec((uint64_t)T * q_dim, 0.5f);
        ds4_gpu_tensor *q = upload(qh, (uint64_t)T * q_dim), *gate = upload(gh, (uint64_t)T * q_dim);
        ds4_gpu_tensor *out_base = upload(NULL, (uint64_t)T * q_dim);
        ds4_gpu_tensor *out_max16 = upload(NULL, (uint64_t)T * q_dim);
        ds4_gpu_tensor *out_6x2 = upload(NULL, (uint64_t)T * q_dim);
        ds4_gpu_tensor *part = upload(NULL, ds4_gpu_core_gqa_attn_part_floats(T, H, D));
        require_ok(kc && vc && q && gate && out_base && out_max16 && out_6x2 && part &&
                   ds4_gpu_tensor_write(kc, 0, kh, (uint64_t)cap * kv_dim * 2) &&
                   ds4_gpu_tensor_write(vc, 0, vh, (uint64_t)cap * kv_dim * 2), "gqa 6x2/max16: setup");
        setenv("DS4_QWEN4_ATTN_QUERY_GROUP", "12", 1);
        setenv("DS4_QWEN4_ATTN_MERGE_WIDE", "1", 1);
        setenv("DS4_METAL_DISABLE_GQA_TILE_6X2", "1", 1);
        setenv("DS4_METAL_DISABLE_GQA_MERGE_MAX16", "1", 1);
        require_ok(ds4_gpu_qwen4_attn_decode_tensor(out_base, q, gate, kc, vc, NULL, NULL, part,
                                                    T, H, Hkv, D, pos0, false, 0, scale), "gqa base");
        setenv("DS4_METAL_DISABLE_GQA_MERGE_MAX16", "0", 1);
        require_ok(ds4_gpu_qwen4_attn_decode_tensor(out_max16, q, gate, kc, vc, NULL, NULL, part,
                                                    T, H, Hkv, D, pos0, false, 0, scale), "gqa max16");
        setenv("DS4_METAL_DISABLE_GQA_TILE_6X2", "0", 1);
        require_ok(ds4_gpu_qwen4_attn_decode_tensor(out_6x2, q, gate, kc, vc, NULL, NULL, part,
                                                    T, H, Hkv, D, pos0, false, 0, scale), "gqa 6x2");
        unsetenv("DS4_QWEN4_ATTN_QUERY_GROUP");
        unsetenv("DS4_QWEN4_ATTN_MERGE_WIDE");
        unsetenv("DS4_METAL_DISABLE_GQA_TILE_6X2");
        unsetenv("DS4_METAL_DISABLE_GQA_MERGE_MAX16");
        same_bytes("gqa merge max16", (uint32_t)ci, out_max16, 0, out_base, 0, (uint64_t)T * q_dim * 4);
        same_bytes("gqa tile 6x2", (uint32_t)ci, out_6x2, 0, out_max16, 0, (uint64_t)T * q_dim * 4);
        ds4_gpu_tensor_free(part); ds4_gpu_tensor_free(out_6x2); ds4_gpu_tensor_free(out_max16);
        ds4_gpu_tensor_free(out_base); ds4_gpu_tensor_free(gate); ds4_gpu_tensor_free(q);
        ds4_gpu_tensor_free(vc); ds4_gpu_tensor_free(kc);
        free(gh); free(qh); free(vh); free(kh);
    }
    printf("gqa tile 6x2 and merge max16: bit for bit: PASS\n");
}

#endif

static uint64_t arena_tier(arena_t *a, uint32_t wtype, uint64_t rows, uint64_t cols, double **shadow) {
    if (wtype == 39u) return arena_mxfp4(a, rows, cols, shadow);
    return wtype == 12u ? arena_q4_K(a, rows, cols, shadow, 0.05f) :
           wtype == 10u ? arena_q2_K(a, rows, cols, shadow, 0.05f) :
           wtype == 16u ? arena_iq2_xxs(a, rows, cols, shadow, 0.05f) : arena_q8_0(a, rows, cols, shadow, 0.05f);
}

static void check_exact_f32(const char *what, const float *got, const float *ref, uint64_t n);

static void test_idx_prefilter(void) {
    const uint32_t Hi = 4, Di = 128, k = 512;
    const uint32_t sizes[3] = { 4104u, 16384u, 65536u };
    for (uint32_t si = 0; si < 3; si++) {
        for (uint32_t T = 1; T <= 2; T++) {
            const uint32_t n = sizes[si], n_tiles = (n + 7u) / 8u;
            const uint32_t ratio = 4, pos0 = ratio * (n - 3u) + 1u;
            float *q = rand_vec((uint64_t)T * Hi * Di, 1.0f);
            float *keyf = rand_vec((uint64_t)n * Di, 1.0f);
            uint16_t *keyh = malloc((uint64_t)n * Di * 2);
            for (uint64_t i = 0; i < (uint64_t)n * Di; i++) keyh[i] = f32_to_f16(keyf[i]);
            ds4_gpu_tensor *gq = upload(q, (uint64_t)T * Hi * Di);
            ds4_gpu_tensor *gk = ds4_gpu_tensor_alloc((uint64_t)n * Di * 2);
            ds4_gpu_tensor *gs0 = upload(NULL, (uint64_t)T * n), *gs1 = upload(NULL, (uint64_t)T * n);
            ds4_gpu_tensor *gtm = ds4_gpu_tensor_alloc((uint64_t)T * n_tiles * 4);
            require_ok(gq && gk && gs0 && gs1 && gtm && ds4_gpu_tensor_write(gk, 0, keyh, (uint64_t)n * Di * 2), "prefilter setup");
            setenv("DS4_QWEN4_IDX_SCORE_VEC", "0", 1);
            require_ok(ds4_gpu_core_indexer_block_scores_tensor(gs0, NULL, gq, gk, T, n, Hi, Di, pos0, ratio), "scalar score");
            setenv("DS4_QWEN4_IDX_SCORE_VEC", "1", 1);
            require_ok(ds4_gpu_core_indexer_block_scores_tensor(gs1, gtm, gq, gk, T, n, Hi, Di, pos0, ratio), "vector score");
            float *s0 = download(gs0, (uint64_t)T * n), *s1 = download(gs1, (uint64_t)T * n);
            require_ok(memcmp(s0, s1, (uint64_t)T * n * 4) == 0, "vector scorer matches the scalar scorer");
            uint32_t *tm = malloc((uint64_t)T * n_tiles * 4);
            require_ok(ds4_gpu_tensor_read(gtm, 0, tm, (uint64_t)T * n_tiles * 4), "tile max read");
            for (uint32_t t = 0; t < T; t++) {
                for (uint32_t tile = 0; tile < n_tiles; tile++) {
                    uint32_t m = 0;
                    for (uint32_t j = 0; j < 8 && tile * 8 + j < n; j++) {
                        const float v = fmaxf(s1[(uint64_t)t * n + tile * 8 + j], 0.0f);
                        uint32_t key; memcpy(&key, &v, 4);
                        if (key > m) m = key;
                    }
                    require_ok(tm[(uint64_t)t * n_tiles + tile] == m, "tile maximum matches the score keys");
                }
            }
            for (uint32_t variant = 0; variant < 2; variant++) {
                if (variant) {
                    for (uint32_t t = 0; t < T; t++) {
                        for (uint32_t b = 0; b < n; b++) {
                            float *v = &s1[(uint64_t)t * n + b];
                            if (*v < -1e37f) continue;
                            if ((b % 5) == 2) *v = s1[(uint64_t)t * n + (b / 5) * 5];
                            if ((b % 1000) == 999) *v = 64.0f;
                            if ((b % 3) == 1) *v = 0.0f;
                        }
                    }
                    require_ok(ds4_gpu_tensor_write(gs1, 0, s1, (uint64_t)T * n * 4), "tie rows upload");
                    for (uint32_t t = 0; t < T; t++) {
                        for (uint32_t tile = 0; tile < n_tiles; tile++) {
                            uint32_t m = 0;
                            for (uint32_t j = 0; j < 8 && tile * 8 + j < n; j++) {
                                const float v = fmaxf(s1[(uint64_t)t * n + tile * 8 + j], 0.0f);
                                uint32_t key; memcpy(&key, &v, 4);
                                if (key > m) m = key;
                            }
                            tm[(uint64_t)t * n_tiles + tile] = m;
                        }
                    }
                    require_ok(ds4_gpu_tensor_write(gtm, 0, tm, (uint64_t)T * n_tiles * 4), "tie tiles upload");
                }
                ds4_gpu_tensor *gfull = ds4_gpu_tensor_alloc((uint64_t)T * k * 4), *gpre = ds4_gpu_tensor_alloc((uint64_t)T * k * 4);
                setenv("DS4_QWEN4_IDX_PREFILTER", "0", 1);
                require_ok(gfull && gpre && ds4_gpu_core_indexer_topk_radix_tensor(gfull, gs1, gtm, n, T, k), "full select");
                setenv("DS4_QWEN4_IDX_PREFILTER", "1", 1);
                require_ok(ds4_gpu_core_indexer_topk_radix_tensor(gpre, gs1, gtm, n, T, k), "prefiltered select");
                unsetenv("DS4_QWEN4_IDX_PREFILTER");
                int32_t *full = malloc((uint64_t)T * k * 4), *pre = malloc((uint64_t)T * k * 4);
                require_ok(ds4_gpu_tensor_read(gfull, 0, full, (uint64_t)T * k * 4) &&
                           ds4_gpu_tensor_read(gpre, 0, pre, (uint64_t)T * k * 4), "select read");
                require_ok(memcmp(full, pre, (uint64_t)T * k * 4) == 0, "prefiltered select matches the full select");
                setenv("DS4_QWEN4_IDX_SCORE_VEC", "0", 1);
                setenv("DS4_QWEN4_IDX_PREFILTER", "1", 1);
                memset(tm, 0, (uint64_t)T * n_tiles * 4);
                for (uint32_t t = 0; t < T; t++)
                    for (uint32_t tile = 0; tile < k; tile++) tm[(uint64_t)t * n_tiles + tile] = 0x7f7fffffu;
                require_ok(ds4_gpu_tensor_write(gtm, 0, tm, (uint64_t)T * n_tiles * 4), "stale tiles upload");
                require_ok(ds4_gpu_core_indexer_topk_radix_tensor(gpre, gs1, gtm, n, T, k) &&
                           ds4_gpu_tensor_read(gpre, 0, pre, (uint64_t)T * k * 4), "scalar scorer fallback");
                require_ok(memcmp(full, pre, (uint64_t)T * k * 4) == 0, "scalar override ignores stale tile maxima");
                setenv("DS4_QWEN4_IDX_SCORE_VEC", "1", 1);
                unsetenv("DS4_QWEN4_IDX_PREFILTER");
                free(full); free(pre);
                ds4_gpu_tensor_free(gfull); ds4_gpu_tensor_free(gpre);
            }
            unsetenv("DS4_QWEN4_IDX_SCORE_VEC");
            printf("  idx prefilter n=%u T=%u: vector scores, tile keys and selections byte-exact\n", n, T);
            free(q); free(keyf); free(keyh); free(s0); free(s1); free(tm);
            ds4_gpu_tensor_free(gq); ds4_gpu_tensor_free(gk); ds4_gpu_tensor_free(gs0); ds4_gpu_tensor_free(gs1); ds4_gpu_tensor_free(gtm);
        }
    }
}

static void test_moe_types(arena_t *a, uint32_t NE, uint32_t slots, uint32_t E, uint32_t F,
                           uint32_t T, uint32_t wtype, uint32_t dtype) {
    const uint32_t DF = dtype == 10u ? (F + 255u) / 256u * 256u : F;
    double *gate_w, *up_w, *down_w, *sg_w, *su_w, *sd_w;
    uint64_t gate_off, up_off, down_off, sg_off, su_off, sd_off;
    const bool q8 = wtype != 0u;
    const char *tier_name = wtype == 12u ? "q4_K" : wtype == 10u ? "q2_K" : wtype == 16u ? "iq2_xxs" : wtype == 39u ? "mxfp4" : q8 ? "q8_0" : "f32";
    if (q8) {
        gate_off = arena_tier(a, wtype, (uint64_t)NE * F, E, &gate_w);
        up_off = arena_tier(a, wtype, (uint64_t)NE * F, E, &up_w);
        down_off = arena_tier(a, dtype, (uint64_t)NE * E, DF, &down_w);
        sg_off = arena_q8_0(a, F, E, &sg_w, 0.05f);
        su_off = arena_q8_0(a, F, E, &su_w, 0.05f);
        sd_off = arena_q8_0(a, E, F, &sd_w, 0.05f);
    } else {
        gate_off = arena_f32(a, (uint64_t)NE * F * E, &gate_w, -0.05f, 0.05f);
        up_off = arena_f32(a, (uint64_t)NE * F * E, &up_w, -0.05f, 0.05f);
        down_off = arena_f32(a, (uint64_t)NE * E * F, &down_w, -0.05f, 0.05f);
        sg_off = arena_f32(a, (uint64_t)F * E, &sg_w, -0.05f, 0.05f);
        su_off = arena_f32(a, (uint64_t)F * E, &su_w, -0.05f, 0.05f);
        sd_off = arena_f32(a, (uint64_t)E * F, &sd_w, -0.05f, 0.05f);
    }
    const uint32_t n_out = slots + 1;
    float *x = rand_vec((uint64_t)T * E, 1.0f);
    float *sgate = rand_vec(T, 2.0f);
    int32_t *sel = malloc((uint64_t)T * slots * 4);
    float *w = malloc((uint64_t)T * slots * 4);
    for (uint32_t t = 0; t < T; t++) {
        for (uint32_t s = 0; s < slots; s++) {
            sel[t * slots + s] = (int32_t)((t * 7u + s * 3u) % NE);
            w[t * slots + s] = 0.5f * frand() + 0.6f;
        }
    }
    double *mid = malloc((uint64_t)T * n_out * F * sizeof(double));
    double *part = malloc((uint64_t)T * n_out * E * sizeof(double));
    double *out = malloc((uint64_t)T * E * sizeof(double));
    for (uint32_t t = 0; t < T; t++) {
        for (uint32_t d = 0; d < E; d++) out[t * E + d] = 0.0;
        for (uint32_t s = 0; s < n_out; s++) {
            const bool shared = s == slots;
            const uint32_t e = shared ? 0 : (uint32_t)sel[t * slots + s];
            const double *gw = shared ? sg_w : gate_w + (uint64_t)e * F * E;
            const double *uw = shared ? su_w : up_w + (uint64_t)e * F * E;
            const uint32_t stride = shared ? F : DF;
            const double *dw = shared ? sd_w : down_w + (uint64_t)e * E * DF;
            for (uint32_t f = 0; f < F; f++) {
                double g = 0.0, u = 0.0;
                for (uint32_t i = 0; i < E; i++) {
                    g += gw[(uint64_t)f * E + i] * x[t * E + i];
                    u += uw[(uint64_t)f * E + i] * x[t * E + i];
                }
                mid[((uint64_t)t * n_out + s) * F + f] = silu_d(g) * u;
            }
            const double wgt = shared ? sigmoid_d(sgate[t]) : w[t * slots + s];
            for (uint32_t d = 0; d < E; d++) {
                double acc = 0.0;
                for (uint32_t f = 0; f < F; f++) acc += dw[(uint64_t)d * stride + f] * mid[((uint64_t)t * n_out + s) * F + f];
                part[((uint64_t)t * n_out + s) * E + d] = acc;
                out[t * E + d] += wgt * acc;
            }
        }
    }
    ds4_gpu_tensor *gx = upload(x, (uint64_t)T * E);
    ds4_gpu_tensor *gsel = ds4_gpu_tensor_alloc((uint64_t)T * slots * 4);
    require_ok(ds4_gpu_tensor_write(gsel, 0, sel, (uint64_t)T * slots * 4), "sel write");
    ds4_gpu_tensor *gw = upload(w, (uint64_t)T * slots);
    ds4_gpu_tensor *gmid = upload(NULL, (uint64_t)T * n_out * F);
    ds4_gpu_tensor *gpart = upload(NULL, (uint64_t)T * n_out * E);
    ds4_gpu_tensor *gsg = upload(sgate, T);
    ds4_gpu_tensor *gout = upload(NULL, (uint64_t)T * E);
    const uint32_t shared_type = q8 ? 8u : 0u;
    require_ok(ds4_gpu_core_moe_mv_mid_tensor(gmid, gx, gsel, a->base, a->size, gate_off, up_off, wtype, NE, T, slots, E, F,
                                            sg_off, su_off, shared_type), "moe mid");
    require_ok(ds4_gpu_core_moe_mv_down_tensor(gpart, gmid, gsel, a->base, a->size, down_off, dtype, NE, T, slots, F, E,
                                             sd_off, shared_type), "moe down");
    if (T > 1u) {
        ds4_gpu_tensor *gx1 = ds4_gpu_tensor_view(gx, 0, (uint64_t)E * 4);
        ds4_gpu_tensor *gsel1 = ds4_gpu_tensor_view(gsel, 0, (uint64_t)slots * 4);
        ds4_gpu_tensor *gmid1 = upload(NULL, (uint64_t)n_out * F);
        ds4_gpu_tensor *gpart1 = upload(NULL, (uint64_t)n_out * E);
        require_ok(gx1 && gsel1 && gmid1 && gpart1, "moe one-row views");
        require_ok(ds4_gpu_core_moe_mv_mid_tensor(gmid1, gx1, gsel1, a->base, a->size, gate_off, up_off, wtype,
                                                  NE, 1, slots, E, F, sg_off, su_off, shared_type), "moe mid one row");
        require_ok(ds4_gpu_core_moe_mv_down_tensor(gpart1, gmid1, gsel1, a->base, a->size, down_off, dtype,
                                                   NE, 1, slots, F, E, sd_off, shared_type), "moe down one row");
        float *mT = download(gmid, (uint64_t)T * n_out * F), *m1 = download(gmid1, (uint64_t)n_out * F);
        float *pT = download(gpart, (uint64_t)T * n_out * E), *p1 = download(gpart1, (uint64_t)n_out * E);
        char n2[112];
        snprintf(n2, sizeof(n2), "moe %s T=%u: row 0 mid == the one-row call's", tier_name, T);
        require_ok(memcmp(mT, m1, (size_t)n_out * F * sizeof(float)) == 0, n2);
        printf("ok: %s\n", n2);
        snprintf(n2, sizeof(n2), "moe %s T=%u: row 0 down == the one-row call's", tier_name, T);
        require_ok(memcmp(pT, p1, (size_t)n_out * E * sizeof(float)) == 0, n2);
        printf("ok: %s\n", n2);
        free(p1); free(pT); free(m1); free(mT);
        ds4_gpu_tensor_free(gpart1); ds4_gpu_tensor_free(gmid1);
        ds4_gpu_tensor_free(gsel1); ds4_gpu_tensor_free(gx1);
    }
    if ((dtype == 10u || dtype == 16u || dtype == 39u) && getenv("DS4_TEST_QWEN4_MV_EXACT")) {
        const uint64_t nm = (uint64_t)T * n_out * F, np = (uint64_t)T * n_out * E;
        float *bm = malloc(nm * sizeof(float)), *bp = malloc(np * sizeof(float));
        float *am = malloc(nm * sizeof(float)), *ap = malloc(np * sizeof(float));
        require_ok(bm && bp && am && ap, "MoE exact allocation");
        for (uint32_t mode = 0; mode < 9; mode++) {
            const char *nr[] = {"2", "1", "1", "2", "2", "4", "4", "1", "2"};
            const char *nsg[] = {"4", "4", "8", "4", "8", "4", "8", "16", "16"};
            setenv("DS4_QWEN4_MOE_MV_SPECIALIZE", mode ? "1" : "0", 1);
            setenv("DS4_QWEN4_MOE_MV_NR", nr[mode], 1);
            setenv("DS4_QWEN4_MOE_MV_NSG", nsg[mode], 1);
            require_ok(ds4_gpu_core_moe_mv_mid_tensor(gmid, gx, gsel, a->base, a->size,
                gate_off, up_off, wtype, NE, T, slots, E, F, sg_off, su_off, shared_type), "exact mid");
            require_ok(ds4_gpu_core_moe_mv_down_tensor(gpart, gmid, gsel, a->base, a->size,
                down_off, dtype, NE, T, slots, F, E, sd_off, shared_type), "exact down");
            require_ok(ds4_gpu_tensor_read(gmid, 0, am, nm * sizeof(float)) &&
                       ds4_gpu_tensor_read(gpart, 0, ap, np * sizeof(float)), "exact read");
            if (!mode) { memcpy(bm, am, nm * sizeof(float)); memcpy(bp, ap, np * sizeof(float)); }
            else { check_exact_f32(dtype == 10u || dtype == 16u ? "specialized IQ2 mid" : "Q4K mid beside specialized down", am, bm, nm);
                   check_exact_f32(dtype == 10u ? "specialized Q2 down" : dtype == 16u ? "specialized IQ2 down" : "specialized MXFP4 down", ap, bp, np); }
        }
        unsetenv("DS4_QWEN4_MOE_MV_SPECIALIZE");
        unsetenv("DS4_QWEN4_MOE_MV_NR");
        unsetenv("DS4_QWEN4_MOE_MV_NSG");
        free(bm); free(bp); free(am); free(ap);
    }
    if (wtype == 16u && getenv("DS4_TEST_QWEN4_MV_EXACT")) {
        const uint64_t nm = (uint64_t)T * n_out * F, np = (uint64_t)T * n_out * E;
        float *bm = malloc(nm * sizeof(float)), *bp = malloc(np * sizeof(float));
        float *am = malloc(nm * sizeof(float)), *ap = malloc(np * sizeof(float));
        require_ok(bm && bp && am && ap, "IQ2 threadgroup table allocation");
        setenv("DS4_QWEN4_MOE_MV_SPECIALIZE", "0", 1);
        for (uint32_t tg = 0; tg < 3u; tg++) {
            setenv("DS4_CORE_MOE_IQ2_TG", tg ? "1" : "0", 1);
            setenv("DS4_CORE_MOE_IQ2_MID_NR", tg == 2u ? "2" : "1", 1);
            setenv("DS4_CORE_MOE_IQ2_DOWN_NR", tg == 2u ? "2" : "1", 1);
            require_ok(ds4_gpu_core_moe_mv_mid_tensor(gmid, gx, gsel, a->base, a->size,
                gate_off, up_off, wtype, NE, T, slots, E, F, sg_off, su_off, shared_type), "IQ2 table mid");
            require_ok(ds4_gpu_core_moe_mv_down_tensor(gpart, gmid, gsel, a->base, a->size,
                down_off, dtype, NE, T, slots, F, E, sd_off, shared_type), "IQ2 table down");
            require_ok(ds4_gpu_tensor_read(gmid, 0, tg ? am : bm, nm * sizeof(float)) &&
                       ds4_gpu_tensor_read(gpart, 0, tg ? ap : bp, np * sizeof(float)), "IQ2 table read");
            if (tg) {
                check_exact_f32(tg == 2u ? "IQ2_XXS mid, codebook in threadgroup memory, two rows a SIMD group"
                                         : "IQ2_XXS mid, codebook in threadgroup memory", am, bm, nm);
                if (dtype == 16u)
                    check_exact_f32(tg == 2u ? "IQ2_XXS down, codebook in threadgroup memory, two rows a SIMD group"
                                             : "IQ2_XXS down, codebook in threadgroup memory", ap, bp, np);
            }
        }
        unsetenv("DS4_CORE_MOE_IQ2_MID_NR");
        unsetenv("DS4_CORE_MOE_IQ2_DOWN_NR");
        unsetenv("DS4_CORE_MOE_IQ2_TG");
        unsetenv("DS4_QWEN4_MOE_MV_SPECIALIZE");
        free(bm); free(bp); free(am); free(ap);
    }
    if (dtype == 39u && getenv("DS4_TEST_QWEN4_MV_EXACT")) {
        const uint64_t np = (uint64_t)T * n_out * E;
        float *bp = malloc(np * sizeof(float)), *ap = malloc(np * sizeof(float));
        require_ok(bp && ap, "down prefetch allocation");
        for (uint32_t spec = 0; spec < 2u; spec++) {
            setenv("DS4_QWEN4_MOE_MV_SPECIALIZE", spec ? "1" : "0", 1);
            for (uint32_t mode = 0; mode < 2u; mode++) {
                setenv("DS4_QWEN4_MOE_DOWN_PREFETCH", mode ? "1" : "0", 1);
                require_ok(ds4_gpu_core_moe_mv_down_tensor(gpart, gmid, gsel, a->base, a->size,
                    down_off, dtype, NE, T, slots, F, E, sd_off, shared_type), "down prefetch dispatch");
                require_ok(ds4_gpu_tensor_read(gpart, 0, mode ? ap : bp, np * sizeof(float)), "down prefetch read");
            }
            check_exact_f32(spec ? "prefetched MXFP4 down, specialized" : "prefetched MXFP4 down, generic", ap, bp, np);
        }
        unsetenv("DS4_QWEN4_MOE_MV_SPECIALIZE");
        unsetenv("DS4_QWEN4_MOE_DOWN_PREFETCH");
        free(bp); free(ap);
    }
    if (dtype == 10u) {
        require_ok(!ds4_gpu_core_moe_mv_down_tensor(gpart, gmid, gsel, a->base, a->size, down_off,
                    dtype, NE, T, slots, F + 1u, E, 0, UINT32_MAX),
                   "Q2_K down rejects a partial activation group");
    }
    char name[96];
    const uint32_t CH = DS4_QWEN4_HC_CHUNKS;
    float *R0 = rand_vec((uint64_t)T * 4 * E, 1.0f);
    float *injv = rand_vec((uint64_t)T * 4 * CH * 4, 1.0f);
    double *R_ref = malloc((uint64_t)T * 4 * E * sizeof(double));
    for (uint32_t t = 0; t < T; t++)
        for (uint32_t s = 0; s < 4; s++) {
            double tot = 0.0;
            for (uint32_t src = 0; src < 4 * CH; src++) tot += injv[((uint64_t)t * 4 * CH + src) * 4 + s];
            const double wgt = 2.0 * sigmoid_d(tot / 4.0);
            for (uint32_t d = 0; d < E; d++)
                R_ref[((uint64_t)t * 4 + s) * E + d] = (double)R0[((uint64_t)t * 4 + s) * E + d] + wgt * out[t * E + d];
        }
    ds4_gpu_tensor *gR = upload(R0, (uint64_t)T * 4 * E);
    ds4_gpu_tensor *ginj = upload(injv, (uint64_t)T * 4 * CH * 4);
    require_ok(ds4_gpu_core_moe_reduce_tensor(gout, gpart, gw, gsg, NULL, gR, ginj, T, slots, n_out, E, 4), "moe reduce");
    const char *dname = dtype == 10u ? "q2_K" : dtype == 39u ? "mxfp4" : q8 ? "q8_0" : "f32";
    snprintf(name, sizeof(name), "moe %s E=%u F=%u slots=%u T=%u: reduce+combine", dname, E, F, slots, T);
    check_tensor(name, gR, R_ref, (uint64_t)T * 4 * E, 2e-5);
    ds4_gpu_tensor_free(ginj); ds4_gpu_tensor_free(gR); free(R_ref); free(injv); free(R0);
    snprintf(name, sizeof(name), "moe %s E=%u F=%u slots=%u T=%u: mid (+shared)", tier_name, E, F, slots, T);
    check_tensor(name, gmid, mid, (uint64_t)T * n_out * F, 2e-5);
    snprintf(name, sizeof(name), "moe %s E=%u F=%u slots=%u T=%u: down (+shared)", dname, E, F, slots, T);
    check_tensor(name, gpart, part, (uint64_t)T * n_out * E, 2e-5);
    snprintf(name, sizeof(name), "moe %s E=%u F=%u slots=%u T=%u: out", dname, E, F, slots, T);
    check_tensor(name, gout, out, (uint64_t)T * E, 2e-5);
    if (q8 && (E % 64) == 0 && (F % 64) == 0) {
        ds4_gpu_tensor *glists = ds4_gpu_tensor_alloc((uint64_t)NE * T * 4);
        ds4_gpu_tensor *gcounts = ds4_gpu_tensor_alloc((uint64_t)NE * 4);
        ds4_gpu_tensor *gmid2 = upload(NULL, (uint64_t)T * slots * F);
        ds4_gpu_tensor *gpart2 = upload(NULL, (uint64_t)T * slots * E);
        require_ok(ds4_gpu_core_moe_build_lists_tensor(glists, gcounts, gsel, T, slots, NE, T), "moe lists");
        require_ok(ds4_gpu_core_moe_mm_mid_tensor(gmid2, gx, glists, gcounts, a->base, a->size, gate_off, up_off, wtype,
                                                   NE, T, slots, slots, E, F, T), "moe mm mid");
        require_ok(ds4_gpu_core_moe_mm_down_tensor(gpart2, gmid2, glists, gcounts, a->base, a->size, down_off, dtype,
                                                    NE, T, slots, slots, F, E, T), "moe mm down");
        double *mid_r = malloc((uint64_t)T * slots * F * sizeof(double));
        double *part_r = malloc((uint64_t)T * slots * E * sizeof(double));
        for (uint32_t t = 0; t < T; t++)
            for (uint32_t s = 0; s < slots; s++) {
                memcpy(mid_r + ((uint64_t)t * slots + s) * F, mid + ((uint64_t)t * n_out + s) * F, F * sizeof(double));
                memcpy(part_r + ((uint64_t)t * slots + s) * E, part + ((uint64_t)t * n_out + s) * E, E * sizeof(double));
            }
        int32_t *cnt = malloc((uint64_t)NE * 4);
        require_ok(ds4_gpu_tensor_read(gcounts, 0, cnt, (uint64_t)NE * 4), "counts read");
        int total = 0;
        for (uint32_t e = 0; e < NE; e++) total += cnt[e];
        if (total != (int)(T * slots)) { fprintf(stderr, "moe lists: %d pairs != %u\n", total, T * slots); exit(1); }
        free(cnt);
        snprintf(name, sizeof(name), "moe mm %s E=%u F=%u slots=%u T=%u: mid", tier_name, E, F, slots, T);
        check_tensor(name, gmid2, mid_r, (uint64_t)T * slots * F, 3e-3);
        snprintf(name, sizeof(name), "moe mm %s E=%u F=%u slots=%u T=%u: down", tier_name, E, F, slots, T);
        check_tensor(name, gpart2, part_r, (uint64_t)T * slots * E, 3e-3);
        free(part_r); free(mid_r);
        ds4_gpu_tensor_free(gpart2); ds4_gpu_tensor_free(gmid2); ds4_gpu_tensor_free(gcounts); ds4_gpu_tensor_free(glists);
    }
    ds4_gpu_tensor_free(gout); ds4_gpu_tensor_free(gsg); ds4_gpu_tensor_free(gpart);
    ds4_gpu_tensor_free(gmid); ds4_gpu_tensor_free(gw); ds4_gpu_tensor_free(gsel); ds4_gpu_tensor_free(gx);
    free(out); free(part); free(mid); free(w); free(sel); free(sgate); free(x);
    free(gate_w); free(up_w); free(down_w); free(sg_w); free(su_w); free(sd_w);
}

static void test_moe(arena_t *a, uint32_t NE, uint32_t slots, uint32_t E, uint32_t F, uint32_t T, uint32_t wtype) {
    test_moe_types(a, NE, slots, E, F, T, wtype, wtype ? 8u : 0u);
}

static void check_exact_f32(const char *what, const float *got, const float *ref, uint64_t n) {
    for (uint64_t i = 0; i < n; i++) {
        uint32_t gb, rb;
        memcpy(&gb, got + i, sizeof(gb));
        memcpy(&rb, ref + i, sizeof(rb));
        if ((gb & 0x7f800000u) == 0x7f800000u ||
            (rb & 0x7f800000u) == 0x7f800000u || gb != rb) {
            fprintf(stderr, "%s: non-exact value at %llu: got %.9g (0x%08x), ref %.9g (0x%08x)\n",
                    what, (unsigned long long)i, got[i], gb, ref[i], rb);
            exit(1);
        }
    }
}

static void check_pair_row_and_rest(const char *what, ds4_gpu_tensor *pair, ds4_gpu_tensor *ref, float *before,
                                    float *got, float *want, uint32_t n, uint64_t len) {
    require_ok(ds4_gpu_tensor_read(pair, 0, got, len * 4u) && ds4_gpu_tensor_read(ref, 0, want, len * 4u),
               "one-row pair read");
    check_exact_f32(what, got, want, n);
    if (memcmp(got + n, before + n, (len - n) * 4u) != 0) {
        fprintf(stderr, "%s: the one-row pair wrote past its row\n", what);
        exit(1);
    }
    memcpy(before, got, len * 4u);
}

static void test_q8_pair_one_row_after_verify_rows(arena_t *a, uint64_t wa, uint64_t wb,
                                                    uint32_t k, uint32_t na, uint32_t nb) {
    enum { CAP = 4u, GUARD = 17u };
    const uint32_t steps[] = {4u, 1u, 2u, 1u, 3u, 1u, 1u};
    const uint64_t xn = (uint64_t)CAP * k, an = (uint64_t)CAP * na + GUARD, bn = (uint64_t)CAP * nb + GUARD;
    const float poison = topk_ref_from_bits(0x7fc00000u);
    ds4_gpu_tensor *x = upload(NULL, xn);
    ds4_gpu_tensor *ra = upload(NULL, an), *rb = upload(NULL, bn), *ca = upload(NULL, an), *cb = upload(NULL, bn);
    float *before_a = malloc(an * 4u), *before_b = malloc(bn * 4u);
    float *got = malloc((an > bn ? an : bn) * 4u), *want = malloc((an > bn ? an : bn) * 4u);
    require_ok(ds4_gpu_tensor_fill_f32(ca, poison, an) && ds4_gpu_tensor_fill_f32(cb, poison, bn),
               "pair outputs poisoned");
    for (uint32_t s = 0; s < sizeof(steps) / sizeof(steps[0]); s++) {
        const uint32_t T = steps[s];
        float *rows = rand_vec((uint64_t)T * k, 1.f);
        require_ok(ds4_gpu_tensor_fill_f32(x, poison, xn) && ds4_gpu_tensor_write(x, 0, rows, (uint64_t)T * k * 4u),
                   "rows past the step poisoned");
        free(rows);
        if (T > 1u) {
            require_ok(ds4_gpu_begin_commands() &&
                (ds4_gpu_qwen4_q8_pair_tensor(ca, cb, a->base, a->size, wa, wb, k, na, nb, x, T) ||
                 (ds4_gpu_qwen4_matmul_q8_0_tensor(ca, a->base, a->size, wa, k, na, x, T) &&
                  ds4_gpu_qwen4_matmul_q8_0_tensor(cb, a->base, a->size, wb, k, nb, x, T))) &&
                ds4_gpu_end_commands() &&
                ds4_gpu_tensor_read(ca, 0, before_a, an * 4u) && ds4_gpu_tensor_read(cb, 0, before_b, bn * 4u),
                "verify rows before a one-row step");
            continue;
        }
        require_ok(ds4_gpu_tensor_fill_f32(ra, poison, an) && ds4_gpu_tensor_fill_f32(rb, poison, bn) &&
            ds4_gpu_begin_commands() &&
            ds4_gpu_qwen4_matmul_q8_0_tensor(ra, a->base, a->size, wa, k, na, x, 1) &&
            ds4_gpu_qwen4_matmul_q8_0_tensor(rb, a->base, a->size, wb, k, nb, x, 1) &&
            ds4_gpu_qwen4_q8_pair_tensor(ca, cb, a->base, a->size, wa, wb, k, na, nb, x, 1) &&
            ds4_gpu_end_commands(), "one-row pair after verify rows");
        check_pair_row_and_rest("one-row pair after verify rows, first output", ca, ra, before_a, got, want, na, an);
        check_pair_row_and_rest("one-row pair after verify rows, second output", cb, rb, before_b, got, want, nb, bn);
    }
    ds4_gpu_tensor *all[] = {x, ra, rb, ca, cb};
    for (uint32_t i = 0; i < 5u; ++i) ds4_gpu_tensor_free(all[i]);
    free(before_a); free(before_b); free(got); free(want);
}

static void test_decode_fusions(arena_t *a) {
    const uint32_t hc = 4u, guard = 17u;
    const uint32_t widths[] = {64u, 2560u};
    for (uint32_t wi = 0; wi < 2u; ++wi) {
        const uint32_t e = widths[wi], dim = hc * e, ni = hc * DS4_QWEN4_HC_CHUNKS * hc;
        double *shadow = NULL;
        const uint64_t gamma = arena_f32(a, dim, &shadow, .8f, 1.2f); free(shadow);
        const uint64_t inject = arena_f16(a, (uint64_t)hc * dim, &shadow, .1f); free(shadow);
        float *r = rand_vec(dim, 1.f), *blk = rand_vec(e, 1.f), *inj = rand_vec(ni, .1f);
        ds4_gpu_tensor *old = upload(r, dim), *block = upload(blk, e), *oldinj = upload(inj, ni);
        ds4_gpu_tensor *seq = upload(NULL, dim + guard), *next = upload(NULL, dim + guard);
        ds4_gpu_tensor *xs = upload(NULL, dim + guard), *xf = upload(NULL, dim + guard);
        ds4_gpu_tensor *is = upload(NULL, ni + guard), *ifused = upload(NULL, ni + guard);
        require_ok(ds4_gpu_tensor_fill_f32(seq, 17.25f, dim + guard) && ds4_gpu_tensor_write(seq, 0, r, dim * 4u), "combine input");
        ds4_gpu_tensor *buffers[] = {next, xs, xf, is, ifused};
        for (uint32_t i = 0; i < 5; ++i) require_ok(ds4_gpu_tensor_fill_f32(buffers[i], 17.25f, (i < 3 ? dim : ni) + guard), "fusion guard fill");
        require_ok(ds4_gpu_begin_commands() && ds4_gpu_qwen4_hc_combine_tensor(seq, block, oldinj, 1, e, hc) &&
            ds4_gpu_qwen4_hc_norm_tensor(xs, is, seq, a->base, a->size, gamma, inject, 1, 1, e, hc, hc, 1.e-6f, NULL) &&
            ds4_gpu_qwen4_hc_combine_norm_tensor(next, block, oldinj, xf, ifused, old, a->base, a->size,
                gamma, inject, 1, 1, e, hc, hc, 1.e-6f) && ds4_gpu_end_commands(), "combined normalization");
        float *expected = malloc((dim + guard) * sizeof(float)), *actual = malloc((dim + guard) * sizeof(float));
        ds4_gpu_tensor *left[] = {seq, xs, is}, *right[] = {next, xf, ifused};
        for (uint32_t i = 0; i < 3; ++i) {
            uint32_t n = (i == 2 ? ni : dim) + guard;
            require_ok(ds4_gpu_tensor_read(left[i], 0, expected, n * 4u) && ds4_gpu_tensor_read(right[i], 0, actual, n * 4u), "fusion read");
            check_exact_f32("combine norm output and guard", actual, expected, n);
        }
        require_ok(!ds4_gpu_qwen4_hc_combine_norm_tensor(old, block, oldinj, xf, ifused, old,
            a->base, a->size, gamma, inject, 1, 1, e, hc, hc, 1.e-6f), "reject residual alias");
        require_ok(!ds4_gpu_qwen4_hc_combine_norm_tensor(next, block, oldinj, xf, oldinj, old,
            a->base, a->size, gamma, inject, 1, 1, e, hc, hc, 1.e-6f), "reject injection alias");
        ds4_gpu_tensor *all[] = {old, block, oldinj, seq, next, xs, xf, is, ifused};
        for (uint32_t i = 0; i < 9; ++i) ds4_gpu_tensor_free(all[i]);
        free(expected); free(actual); free(r); free(blk); free(inj);
    }

    const uint32_t widths_q8[] = {32u, 2560u}, rows_a[] = {2u, 10240u}, rows_b[] = {48u, 6144u};
    for (uint32_t i = 0; i < 2u; ++i) {
        uint32_t k = widths_q8[i], na = rows_a[i], nb = rows_b[i];
        double *shadow = NULL;
        uint64_t wa = arena_q8_0(a, na, k, &shadow, .1f); free(shadow);
        uint64_t wb = arena_q8_0(a, nb, k, &shadow, .1f); free(shadow);
        float *input = rand_vec(k, 1.f); ds4_gpu_tensor *x = upload(input, k);
        ds4_gpu_tensor *ra = upload(NULL, na + guard), *rb = upload(NULL, nb + guard);
        ds4_gpu_tensor *ca = upload(NULL, na + guard), *cb = upload(NULL, nb + guard);
        require_ok(ds4_gpu_tensor_fill_f32(ra, 17.25f, na + guard) && ds4_gpu_tensor_fill_f32(ca, 17.25f, na + guard) &&
            ds4_gpu_tensor_fill_f32(rb, 17.25f, nb + guard) && ds4_gpu_tensor_fill_f32(cb, 17.25f, nb + guard), "Q8 guards");
        require_ok(ds4_gpu_begin_commands() && ds4_gpu_qwen4_matmul_q8_0_tensor(ra, a->base, a->size, wa, k, na, x, 1) &&
            ds4_gpu_qwen4_matmul_q8_0_tensor(rb, a->base, a->size, wb, k, nb, x, 1) &&
            ds4_gpu_qwen4_q8_pair_tensor(ca, cb, a->base, a->size, wa, wb, k, na, nb, x, 1) && ds4_gpu_end_commands(), "Q8 concatenated dispatch");
        uint32_t cap = (na > nb ? na : nb) + guard;
        float *expected = malloc(cap * 4u), *actual = malloc(cap * 4u);
        require_ok(ds4_gpu_tensor_read(ra, 0, expected, (na + guard) * 4u) && ds4_gpu_tensor_read(ca, 0, actual, (na + guard) * 4u), "Q8 first read");
        check_exact_f32("Q8 concatenated first output", actual, expected, na + guard);
        require_ok(ds4_gpu_tensor_read(rb, 0, expected, (nb + guard) * 4u) && ds4_gpu_tensor_read(cb, 0, actual, (nb + guard) * 4u), "Q8 second read");
        check_exact_f32("Q8 concatenated second output", actual, expected, nb + guard);
        require_ok(!ds4_gpu_qwen4_q8_pair_tensor(ca, cb, a->base, a->size, wa, wb, k, na - 1u, nb, x, 1), "Q8 odd shape fallback");
        test_q8_pair_one_row_after_verify_rows(a, wa, wb, k, na, nb);
        ds4_gpu_tensor_free(x); ds4_gpu_tensor_free(ra); ds4_gpu_tensor_free(rb); ds4_gpu_tensor_free(ca); ds4_gpu_tensor_free(cb);
        free(input); free(expected); free(actual);
    }
    printf("Qwen decode fusions: exact residual/injection, Q8 and one-row Q8 pair after verify rows checks passed\n");
}

static void test_qwen4_argmax(void) {
    const uint32_t sizes[] = {1u, 31u, 32u, 33u, 255u, 256u, 257u, 4095u, 4096u, 4097u, 248320u};
    for (uint32_t shape = 0; shape < sizeof(sizes) / sizeof(sizes[0]); shape++) {
        const uint32_t n = sizes[shape], chunks = (n + 4095u) / 4096u, guard = 7u;
        float *v = rand_vec(n, 10.0f);
        ds4_gpu_tensor *x = upload(NULL, n), *tmp = upload(NULL, chunks * 2u + guard);
        ds4_gpu_tensor *out = upload(NULL, 1u + guard);
        for (uint32_t mode = 0; mode < 8u; mode++) {
            if (mode == 1u) { for (uint32_t j = 0; j < n; j++) v[j] = -3.0f; v[n / 2u] = v[n - 1u] = 11.0f; }
            if (mode == 2u) {
                const uint32_t neg_inf = 0xff800000u, nan = 0x7fc00000u;
                for (uint32_t j = 0; j < n; j++) memcpy(v + j, &neg_inf, sizeof(neg_inf));
                memcpy(v + n / 2u, &nan, sizeof(nan));
            }
            if (mode == 3u) { for (uint32_t j = 0; j < n; j++) v[j] = -2.0e30f; }
            if (mode == 4u) { for (uint32_t j = 0; j < n; j++) v[j] = j & 1u ? -0.0f : 0.0f; }
            if (mode == 5u) {
                const uint32_t inf = 0x7f800000u;
                memcpy(v + n / 2u, &inf, sizeof(inf)); memcpy(v + n - 1u, &inf, sizeof(inf));
            }
            if (mode == 6u) { for (uint32_t j = 0; j < n; j++) v[j] = -1.0e30f; }
            if (mode == 7u) {
                const uint32_t nan = 0x7fc00000u;
                for (uint32_t j = 0; j < n; j++) memcpy(v + j, &nan, sizeof(nan));
            }
            uint32_t expected = 0;
            float best = -1.0e30f;
            for (uint32_t j = 0; j < n; j++) {
                uint32_t bits; memcpy(&bits, v + j, sizeof(bits));
                if ((bits & 0x7fffffffu) > 0x7f800000u) continue;
                if (v[j] > best) { best = v[j]; expected = j; }
            }
            require_ok(ds4_gpu_tensor_write(x, 0, v, n * sizeof(float)) &&
                ds4_gpu_tensor_fill_f32(tmp, 17.25f, chunks * 2u + guard) &&
                ds4_gpu_tensor_fill_f32(out, 17.25f, 1u + guard) &&
                ds4_gpu_begin_commands() && ds4_gpu_core_argmax_tensor(out, tmp, x, n) &&
                ds4_gpu_end_commands(), "Qwen argmax dispatch");
            uint32_t got;
            require_ok(ds4_gpu_tensor_read(out, 0, &got, sizeof(got)) && got == expected, "Qwen argmax index");
            float tail[7];
            require_ok(ds4_gpu_tensor_read(out, sizeof(uint32_t), tail, sizeof(tail)), "argmax output guard read");
            for (uint32_t j = 0; j < guard; j++) require_ok(tail[j] == 17.25f, "argmax output guard");
            require_ok(ds4_gpu_tensor_read(tmp, chunks * 8u, tail, sizeof(tail)), "argmax scratch guard read");
            for (uint32_t j = 0; j < guard; j++) require_ok(tail[j] == 17.25f, "argmax scratch guard");
        }
        require_ok(!ds4_gpu_core_argmax_tensor(out, tmp, x, 0u) &&
                   !ds4_gpu_core_argmax_tensor(out, tmp, x, n + 1u), "argmax rejects invalid sizes");
        ds4_gpu_tensor_free(out); ds4_gpu_tensor_free(tmp); ds4_gpu_tensor_free(x); free(v);
    }
    {
        const uint32_t n = 4097u, rows = 3u, chunks = (n + 4095u) / 4096u;
        float *v = malloc((size_t)rows * n * sizeof(v[0]));
        int32_t expected[3];
        for (uint32_t row = 0; row < rows; row++) {
            for (uint32_t i = 0; i < n; i++) v[(uint64_t)row * n + i] = -3.0f;
            expected[row] = (int32_t)(n - 1u - row * 37u);
            v[(uint64_t)row * n + (uint32_t)expected[row]] = 11.0f;
        }
        ds4_gpu_tensor *x = upload(v, (uint64_t)rows * n);
        ds4_gpu_tensor *tmp = upload(NULL, chunks * 2u);
        ds4_gpu_tensor *out = upload(NULL, rows);
        require_ok(ds4_gpu_begin_commands(), "Qwen row argmax begin");
        for (uint32_t row = 0; row < rows; row++) {
            ds4_gpu_tensor *xr = ds4_gpu_tensor_view(
                x, (uint64_t)row * n * sizeof(float), (uint64_t)n * sizeof(float));
            ds4_gpu_tensor *yr = ds4_gpu_tensor_view(
                out, (uint64_t)row * sizeof(int32_t), sizeof(int32_t));
            require_ok(xr && yr && ds4_gpu_core_argmax_tensor(yr, tmp, xr, n),
                       "Qwen row argmax dispatch");
            ds4_gpu_tensor_free(yr);
            ds4_gpu_tensor_free(xr);
        }
        require_ok(ds4_gpu_end_commands(), "Qwen row argmax end");
        int32_t actual[3];
        require_ok(ds4_gpu_tensor_read(out, 0, actual, sizeof(actual)),
                   "Qwen row argmax read");
        for (uint32_t row = 0; row < rows; row++)
            require_ok(actual[row] == expected[row], "Qwen row argmax index");
        ds4_gpu_tensor_free(out); ds4_gpu_tensor_free(tmp); ds4_gpu_tensor_free(x); free(v);
    }
    printf("Qwen predictor argmax: CPU indices, ties, special values and guards passed\n");
}

static void test_compact_topk_values(void) {
    const struct { uint32_t n, k; } shapes[] = {
        {1u, 1u}, {31u, 7u}, {257u, 40u}, {4097u, 64u}, {248320u, 128u},
    };
    const uint32_t guard = 7u;
    for (uint32_t s = 0; s < sizeof(shapes) / sizeof(shapes[0]); s++) {
        const uint32_t n = shapes[s].n, k = shapes[s].k;
        float *v = rand_vec(n, 20.0f);
        topk_ref_entry *ref = malloc((size_t)n * sizeof(ref[0]));
        bool *wanted = calloc(n, sizeof(wanted[0]));
        require_ok(v && ref && wanted, "compact top-k host allocation");
        for (uint32_t i = 0; i < n; i++) {
            if (i % 97u == 0u) v[i] = 3.25f;
        }
        if (n > 20u) {
            v[3] = -0.0f;
            v[4] = 0.0f;
        }
        uint32_t finite_n = 0u;
        for (uint32_t i = 0; i < n; i++) {
            if (topk_ref_isfinite(v[i]))
                ref[finite_n++] = (topk_ref_entry){.id = (int32_t)i, .value = v[i]};
        }
        require_ok(finite_n >= k, "compact top-k finite reference count");
        qsort(ref, finite_n, sizeof(ref[0]), topk_ref_cmp);
        for (uint32_t i = 0; i < k; i++) wanted[(uint32_t)ref[i].id] = true;

        ds4_gpu_tensor *x = upload(v, n);
        ds4_gpu_tensor *ids = upload(NULL, k + guard);
        ds4_gpu_tensor *values = upload(NULL, k + guard);
        require_ok(ds4_gpu_tensor_fill_f32(ids, 17.25f, k + guard) &&
                   ds4_gpu_tensor_fill_f32(values, 17.25f, k + guard) &&
                   ds4_gpu_topk_values_tensor(ids, values, x, n, k),
                   "compact top-k dispatch");
        int32_t *got_ids = malloc((size_t)k * sizeof(got_ids[0]));
        float *got_values = malloc((size_t)k * sizeof(got_values[0]));
        bool *seen = calloc(n, sizeof(seen[0]));
        require_ok(got_ids && got_values && seen &&
                   ds4_gpu_tensor_read(ids, 0, got_ids, (uint64_t)k * sizeof(got_ids[0])) &&
                   ds4_gpu_tensor_read(values, 0, got_values, (uint64_t)k * sizeof(got_values[0])),
                   "compact top-k read");
        for (uint32_t i = 0; i < k; i++) {
            const int32_t id = got_ids[i];
            if (!(id >= 0 && (uint32_t)id < n && !seen[id] && wanted[id])) {
                fprintf(stderr,
                        "compact top-k mismatch shape=%u n=%u k=%u slot=%u id=%d value=%g wanted=%d seen=%d cutoff=(%d,%g)\n",
                        s, n, k, i, id,
                        id >= 0 && (uint32_t)id < n ? got_values[i] : 0.0f,
                        id >= 0 && (uint32_t)id < n ? wanted[id] : 0,
                        id >= 0 && (uint32_t)id < n ? seen[id] : 0,
                        ref[k - 1u].id, ref[k - 1u].value);
            }
            require_ok(id >= 0 && (uint32_t)id < n && !seen[id] && wanted[id],
                       "compact top-k exact IDs");
            require_ok(memcmp(&got_values[i], &v[id], sizeof(float)) == 0,
                       "compact top-k paired value");
            seen[id] = true;
        }
        float tail[7];
        require_ok(ds4_gpu_tensor_read(ids, (uint64_t)k * sizeof(uint32_t), tail, sizeof(tail)),
                   "compact top-k ID guard read");
        for (uint32_t i = 0; i < guard; i++) require_ok(tail[i] == 17.25f, "compact top-k ID guard");
        require_ok(ds4_gpu_tensor_read(values, (uint64_t)k * sizeof(float), tail, sizeof(tail)),
                   "compact top-k value guard read");
        for (uint32_t i = 0; i < guard; i++) require_ok(tail[i] == 17.25f, "compact top-k guard");
        require_ok(!ds4_gpu_topk_values_tensor(ids, values, x, n, 0u) &&
                   !ds4_gpu_topk_values_tensor(ids, values, x, n, n + 1u),
                   "compact top-k rejects invalid sizes");
        free(seen); free(got_values); free(got_ids);
        ds4_gpu_tensor_free(values); ds4_gpu_tensor_free(ids); ds4_gpu_tensor_free(x);
        free(wanted); free(ref); free(v);
    }
    {
        float v[] = {
            1.0f, topk_ref_from_bits(0x7fc00001u), 5.0f,
            topk_ref_from_bits(0x7f800000u), 4.0f,
            topk_ref_from_bits(0xff800000u), 3.0f, 2.0f,
        };
        const bool expected[] = {false, false, true, false, true, false, true, false};
        ds4_gpu_tensor *x = upload(v, 8u);
        ds4_gpu_tensor *ids = upload(NULL, 3u);
        ds4_gpu_tensor *values = upload(NULL, 3u);
        int32_t got[3];
        require_ok(ds4_gpu_topk_values_tensor(ids, values, x, 8u, 3u) &&
                   ds4_gpu_tensor_read(ids, 0, got, sizeof(got)),
                   "compact top-k nonfinite dispatch");
        for (uint32_t i = 0; i < 3u; i++)
            require_ok(got[i] >= 0 && got[i] < 8 && expected[got[i]],
                       "compact top-k excludes nonfinite values");
        ds4_gpu_tensor_free(values); ds4_gpu_tensor_free(ids); ds4_gpu_tensor_free(x);
    }
    printf("Metal compact top-k: exact IDs, paired values, ties and guards passed\n");
}

static void test_hc_mix_prefetch_q8(arena_t *a) {
    const uint32_t ranks[] = {32u, 96u, 160u, 320u}, tokens[] = {1u, 3u, 5u};
    for (uint32_t ir = 0; ir < 4u; ir++) {
        for (uint32_t it = 0; it < 3u; it++) {
            const uint32_t rank = ranks[ir], T = tokens[it], E = rank == 320u ? 2560u : 96u;
            const uint64_t n = (uint64_t)T * E, guard = 13u;
            double *shadow = NULL;
            const uint64_t off = arena_q8_0(a, 4u * E, rank, &shadow, 0.3f);
            free(shadow);
            float *xn = rand_vec((uint64_t)T * 4u * E, 1.0f), *lo = rand_vec((uint64_t)T * rank, 6.0f);
            float *ref = malloc((n + guard) * sizeof(float)), *got = malloc((n + guard) * sizeof(float));
            require_ok(ref && got, "HC Q8 prefetch readback allocation");
            ds4_gpu_tensor *gx = upload(xn, (uint64_t)T * 4u * E), *gl = upload(lo, (uint64_t)T * rank);
            ds4_gpu_tensor *go = upload(NULL, n + guard);
            require_ok(setenv("DS4_QWEN4_HC_QUAD", "0", 1) == 0, "HC Q8 quad override");
            for (uint32_t mode = 0; mode < 2u; mode++) {
                require_ok(setenv("DS4_QWEN4_HC_MIX_PREFETCH", mode ? "1" : "0", 1) == 0,
                           "HC Q8 prefetch override");
                require_ok(ds4_gpu_tensor_fill_f32(go, 127.25f, n + guard) &&
                    ds4_gpu_qwen4_hc_gate_mix_tensor(go, gx, gl, a->base, a->size, off, 8u, T, E, 4u, rank) &&
                    ds4_gpu_tensor_read(go, 0, mode ? got : ref, (n + guard) * sizeof(float)),
                    "HC Q8 prefetch dispatch/read");
            }
            check_exact_f32("HC Q8 prefetch rows and guard", got, ref, n + guard);
            check_exact_f32("HC Q8 prefetch reference finite", ref, ref, n + guard);
            for (uint64_t j = n; j < n + guard; j++) require_ok(got[j] == 127.25f, "HC Q8 prefetch output guard");
            ds4_gpu_tensor_free(go); ds4_gpu_tensor_free(gl); ds4_gpu_tensor_free(gx);
            free(got); free(ref); free(lo); free(xn);
        }
    }
    unsetenv("DS4_QWEN4_HC_QUAD");
    unsetenv("DS4_QWEN4_HC_MIX_PREFETCH");
    printf("Metal Q8_0 HC prefetch: byte-exact rows and guards passed\n");
}

static void test_hc_mix_prefetch(arena_t *a) {
    const uint32_t ranks[] = {8u, 72u, 136u, 200u, 320u}, tokens[] = {1u, 3u, 2u, 4u};
    for (uint32_t ir = 0; ir < 5u; ir++) {
        for (uint32_t it = 0; it < 4u; it++) {
            const uint32_t rank = ranks[ir], T = tokens[it], E = rank == 320u ? 2560u : 96u;
            const uint64_t n = (uint64_t)T * E, guard = 13u;
            double *shadow = NULL;
            const uint64_t off = arena_f16(a, (uint64_t)4u * E * rank, &shadow, 0.3f);
            free(shadow);
            float *xn = rand_vec((uint64_t)T * 4u * E, 1.0f), *lo = rand_vec((uint64_t)T * rank, 6.0f);
            float *ref = malloc((n + guard) * sizeof(float)), *got = malloc((n + guard) * sizeof(float));
            require_ok(ref && got, "HC prefetch readback allocation");
            ds4_gpu_tensor *gx = upload(xn, (uint64_t)T * 4u * E), *gl = upload(lo, (uint64_t)T * rank);
            ds4_gpu_tensor *go = upload(NULL, n + guard);
            if (T == 4u) {
                require_ok(setenv("DS4_QWEN4_HC_MIX_PREFETCH", "1", 1) == 0, "HC prefetch override");
                require_ok(setenv("DS4_QWEN4_HC_QUAD", "0", 1) == 0,
                           "HC quad reference override");
                require_ok(ds4_gpu_tensor_fill_f32(go, 127.25f, n + guard), "HC quad reference fill");
                for (uint32_t sub = 0; sub < 2u; sub++) {
                    ds4_gpu_tensor *xv = ds4_gpu_tensor_view(gx, (uint64_t)sub * 2u * 4u * E * sizeof(float),
                                                             (uint64_t)2u * 4u * E * sizeof(float));
                    ds4_gpu_tensor *lv = ds4_gpu_tensor_view(gl, (uint64_t)sub * 2u * rank * sizeof(float),
                                                             (uint64_t)2u * rank * sizeof(float));
                    ds4_gpu_tensor *ov = ds4_gpu_tensor_view(go, (uint64_t)sub * 2u * E * sizeof(float),
                                                             (uint64_t)2u * E * sizeof(float));
                    require_ok(xv && lv && ov &&
                        ds4_gpu_qwen4_hc_gate_mix_tensor(ov, xv, lv, a->base, a->size, off,
                                                         1u, 2u, E, 4u, rank),
                        "HC quad 2+2 reference dispatch");
                    ds4_gpu_tensor_free(ov); ds4_gpu_tensor_free(lv); ds4_gpu_tensor_free(xv);
                }
                require_ok(ds4_gpu_tensor_read(go, 0, ref, (n + guard) * sizeof(float)), "HC quad reference read");
                require_ok(setenv("DS4_QWEN4_HC_QUAD", "1", 1) == 0 &&
                    ds4_gpu_tensor_fill_f32(go, 127.25f, n + guard) &&
                    ds4_gpu_qwen4_hc_gate_mix_tensor(go, gx, gl, a->base, a->size, off,
                                                     1u, T, E, 4u, rank) &&
                    ds4_gpu_tensor_read(go, 0, got, (n + guard) * sizeof(float)),
                    "HC quad dispatch/read");
                check_exact_f32("HC quad vs paired 2+2 rows and guard", got, ref, n + guard);
            } else {
                for (uint32_t mode = 0; mode < 2u; mode++) {
                    require_ok(setenv("DS4_QWEN4_HC_MIX_PREFETCH", mode ? "1" : "0", 1) == 0,
                               "HC prefetch override");
                    require_ok(ds4_gpu_tensor_fill_f32(go, 127.25f, n + guard) &&
                        ds4_gpu_qwen4_hc_gate_mix_tensor(go, gx, gl, a->base, a->size, off, 1u, T, E, 4u, rank) &&
                        ds4_gpu_tensor_read(go, 0, mode ? got : ref, (n + guard) * sizeof(float)),
                        "HC prefetch dispatch/read");
                }
                check_exact_f32("HC prefetch rows and guard", got, ref, n + guard);
            }
            check_exact_f32("HC prefetch reference finite", ref, ref, n + guard);
            for (uint64_t j = n; j < n + guard; j++) require_ok(got[j] == 127.25f, "HC prefetch output guard");
            ds4_gpu_tensor_free(go); ds4_gpu_tensor_free(gl); ds4_gpu_tensor_free(gx);
            free(got); free(ref); free(lo); free(xn);
        }
    }
    unsetenv("DS4_QWEN4_HC_QUAD");
    unsetenv("DS4_QWEN4_HC_MIX_PREFETCH");
    printf("HC prefetched mixers (single, paired and quad): exact against the plain kernels on all lane paths\n");
}

static void test_hc_mix_rows(arena_t *a) {
    const uint32_t E = 2560u, hc = 4u, rank = 320u;
    double *shadow = NULL;
    const uint64_t off = arena_f16(a, (uint64_t)hc * E * rank, &shadow, 0.3f);
    free(shadow);
    require_ok(setenv("DS4_QWEN4_HC_QUAD", "1", 1) == 0, "HC mix rows: rows kernels on");
    check_rows_forms_switch("HC mix rows");
    const char *mix_rows_env = getenv("DS4_QWEN4_HC_MIX_ROWS");
    const bool mix_rows_on = !(mix_rows_env && strcmp(mix_rows_env, "0") == 0) && !rows_forms_off_env();
    for (uint32_t T = 1; T <= 8; T++) {
        char takes_name[128];
        snprintf(takes_name, sizeof(takes_name), "HC mix rows, %u rows: the %s form taken", T,
                 mix_rows_on && T >= 5u ? "rows" : "pair, three-, four- or one-row");
        require_ok((ds4_gpu_qwen4_hc_mix_rows_takes(T, 1u, rank) != 0) == (mix_rows_on && T >= 5u), takes_name);
        const uint64_t xn_n = (uint64_t)(T + 1u) * hc * E, lo_n = (uint64_t)(T + 1u) * rank, on = (uint64_t)(T + 1u) * E;
        float *xn = rand_vec(xn_n, 1.0f), *lo = rand_vec(lo_n, 6.0f);
        guard_tail(xn, (uint64_t)T * hc * E, xn_n, input_guard);
        guard_tail(lo, (uint64_t)T * rank, lo_n, input_guard);
        float *pout = poison_vec(on);
        for (uint32_t pf = 0; pf < 2u; pf++) {
            require_ok(setenv("DS4_QWEN4_HC_MIX_PREFETCH", pf ? "1" : "0", 1) == 0, "HC mix rows: one-row kernel");
            float *want = poison_vec(on);
            for (uint32_t t = 0; t < T; t++) {
                ds4_gpu_tensor *ox = upload(xn + (uint64_t)t * hc * E, (uint64_t)hc * E);
                ds4_gpu_tensor *ol = upload(lo + (uint64_t)t * rank, rank), *oo = upload(pout, E);
                require_ok(ds4_gpu_qwen4_hc_gate_mix_tensor(oo, ox, ol, a->base, a->size, off, 1u, 1u, E, hc, rank) &&
                           ds4_gpu_tensor_read(oo, 0, want + (uint64_t)t * E, (uint64_t)E * 4u),
                           "HC mix rows: one row alone");
                ds4_gpu_tensor_free(oo); ds4_gpu_tensor_free(ol); ds4_gpu_tensor_free(ox);
            }
            require_ok(setenv("DS4_QWEN4_HC_MIX_PREFETCH", "1", 1) == 0, "HC mix rows: rows kernel");
            ds4_gpu_tensor *gx = upload(xn, xn_n), *gl = upload(lo, lo_n), *go = upload(pout, on);
            require_ok(ds4_gpu_qwen4_hc_gate_mix_tensor(go, gx, gl, a->base, a->size, off, 1u, T, E, hc, rank),
                       "HC mix rows: the rows call");
            char name[128];
            snprintf(name, sizeof(name), "HC mix rows, %u rows == the %s one-row kernel a row at a time", T,
                     pf ? "prefetched" : "plain");
            check_bits(name, go, want, on);
            ds4_gpu_tensor_free(go); ds4_gpu_tensor_free(gl); ds4_gpu_tensor_free(gx);
            free(want);
        }
        free(pout); free(lo); free(xn);
    }
    unsetenv("DS4_QWEN4_HC_QUAD");
    unsetenv("DS4_QWEN4_HC_MIX_PREFETCH");
    printf("  HC mix rows: 1 to 8 rows at 2560 x 4 streams, rank 320 == the one-row kernels a row at a time\n");
}


static void test_mv_ext_groups(arena_t *a) {
    const uint32_t T_list[] = {2u, 3u}, rows_list[] = {640u, 641u, 2560u};
    const char *groups[] = {"2", "1", "4", "8"};
    for (uint32_t wt = 0; wt < 2u; wt++) {
        for (uint32_t it = 0; it < 2u; it++) {
            for (uint32_t ir = 0; ir < 3u; ir++) {
                const uint32_t T = T_list[it], rows = rows_list[ir], in_dim = 2560u;
                const uint64_t n = (uint64_t)T * rows, guard = 9u;
                double *sh = NULL;
                const uint64_t off = wt ? arena_f16(a, (uint64_t)rows * in_dim, &sh, 0.05f)
                                        : arena_q8_0(a, rows, in_dim, &sh, 0.05f);
                free(sh);
                float *x = rand_vec(n ? (uint64_t)T * in_dim : 1u, 1.0f);
                float *ref = malloc((n + guard) * sizeof(float)), *got = malloc((n + guard) * sizeof(float));
                require_ok(ref && got, "mv_ext groups allocation");
                ds4_gpu_tensor *gx = upload(x, (uint64_t)T * in_dim), *go = upload(NULL, n + guard);
                for (uint32_t mode = 0; mode < 4u; mode++) {
                    require_ok(setenv("DS4_METAL_MV_EXT_NSG", groups[mode], 1) == 0, "mv_ext groups override");
                    require_ok(ds4_gpu_tensor_fill_f32(go, 127.25f, n + guard) &&
                        (wt ? ds4_gpu_matmul_f16_tensor(go, a->base, a->size, off, in_dim, rows, gx, T)
                            : ds4_gpu_qwen4_matmul_q8_0_tensor(go, a->base, a->size, off, in_dim, rows, gx, T)) &&
                        ds4_gpu_tensor_read(go, 0, mode ? got : ref, (n + guard) * sizeof(float)), "mv_ext groups dispatch/read");
                    if (mode) check_exact_f32(wt ? "F16 mv_ext groups and guard" : "Q8 mv_ext groups and guard", got, ref, n + guard);
                    else check_exact_f32("mv_ext groups reference finite", ref, ref, n + guard);
                }
                ds4_gpu_tensor_free(go); ds4_gpu_tensor_free(gx);
                free(got); free(ref); free(x);
            }
        }
    }
    unsetenv("DS4_METAL_MV_EXT_NSG");
    printf("few-row matvec simdgroup counts: Q8 and F16 verify-row shapes exact at 1/2/4/8 groups\n");
}

static void test_verify_window(arena_t *a) {
    for (uint32_t wt = 0; wt < 2u; wt++) {
        const uint32_t in_dim = 2560u, rows = 641u, guard = 9u;
        double *sh = NULL;
        const uint64_t off = wt ? arena_f16(a, (uint64_t)rows * in_dim, &sh, 0.05f)
                                : arena_q8_0(a, rows, in_dim, &sh, 0.05f);
        free(sh);
        for (uint32_t T = 2u; T <= 8u; T++) {
            float *x = rand_vec((uint64_t)T * in_dim, 1.0f);
            float *got = malloc(((uint64_t)T * rows + guard) * sizeof(float));
            float *one = malloc(((uint64_t)rows + guard) * sizeof(float));
            float *poison = malloc(guard * sizeof(float));
            for (uint32_t i = 0; i < guard; i++) poison[i] = 127.25f;
            require_ok(got && one, "verify window matvec allocation");
            ds4_gpu_tensor *gx = upload(x, (uint64_t)T * in_dim), *go = upload(NULL, (uint64_t)T * rows + guard);
            ds4_gpu_set_verify_rows_exact(8u);
            require_ok(ds4_gpu_tensor_fill_f32(go, 127.25f, (uint64_t)T * rows + guard) &&
                       (wt ? ds4_gpu_matmul_f16_tensor(go, a->base, a->size, off, in_dim, rows, gx, T)
                           : ds4_gpu_qwen4_matmul_q8_0_tensor(go, a->base, a->size, off, in_dim, rows, gx, T)) &&
                       ds4_gpu_tensor_read(go, 0, got, ((uint64_t)T * rows + guard) * sizeof(float)),
                       "verify window rows");
            ds4_gpu_set_verify_rows_exact(0u);
            check_exact_f32("verify window guard", got + (uint64_t)T * rows, poison, guard);
            for (uint32_t r = 0; r < T; r++) {
                ds4_gpu_tensor *xr = upload(x + (uint64_t)r * in_dim, in_dim), *o1 = upload(NULL, rows + guard);
                require_ok(ds4_gpu_tensor_fill_f32(o1, 127.25f, rows + guard) &&
                           (wt ? ds4_gpu_matmul_f16_tensor(o1, a->base, a->size, off, in_dim, rows, xr, 1)
                               : ds4_gpu_qwen4_matmul_q8_0_tensor(o1, a->base, a->size, off, in_dim, rows, xr, 1)) &&
                           ds4_gpu_tensor_read(o1, 0, one, ((uint64_t)rows + guard) * sizeof(float)),
                           "verify window one row");
                check_exact_f32(wt ? "F16 window row = one-row decode" : "Q8 window row = one-row decode",
                                got + (uint64_t)r * rows, one, rows);
                ds4_gpu_tensor_free(o1); ds4_gpu_tensor_free(xr);
            }
            ds4_gpu_tensor_free(go); ds4_gpu_tensor_free(gx);
            free(poison); free(one); free(got); free(x);
        }
    }
    const uint32_t shapes[2][3] = { {16u, 48u, 128u}, {2u, 6u, 128u} };
    for (uint32_t sh_i = 0; sh_i < 2u; sh_i++) {
        const uint32_t Hk = shapes[sh_i][0], Hv = shapes[sh_i][1], D = shapes[sh_i][2], W = 15u;
        const uint64_t C = 2u * (uint64_t)Hk * D + (uint64_t)Hv * D, S = (uint64_t)Hv * D * D;
        float *qkv = rand_vec((uint64_t)W * C, 0.1f), *state0 = rand_vec(S, 0.05f);
        float *av = rand_vec((uint64_t)W * Hv, 1.0f), *bv = rand_vec((uint64_t)W * Hv, 1.0f);
        for (uint64_t i = 0; i < (uint64_t)W * Hv; i++) { av[i] = -0.5f * fabsf(av[i]) - 0.01f; bv[i] = 0.5f * fabsf(bv[i]) + 0.1f; }
        float *want = malloc(S * sizeof(float)), *got = malloc(S * sizeof(float));
        require_ok(want && got, "verify window scan allocation");
        for (uint32_t n = 1; n <= W; n++) {
            ds4_gpu_tensor *gs = upload(state0, S), *gq = upload(qkv, (uint64_t)n * C);
            ds4_gpu_tensor *ga = upload(av, (uint64_t)n * Hv), *gb = upload(bv, (uint64_t)n * Hv);
            ds4_gpu_tensor *go = upload(NULL, (uint64_t)n * Hv * D);
            for (uint32_t t = 0; t < n; t++) {
                ds4_gpu_tensor *vq = ds4_gpu_tensor_view(gq, (uint64_t)t * C * 4u, C * 4u);
                ds4_gpu_tensor *va = ds4_gpu_tensor_view(ga, (uint64_t)t * Hv * 4u, Hv * 4u);
                ds4_gpu_tensor *vb = ds4_gpu_tensor_view(gb, (uint64_t)t * Hv * 4u, Hv * 4u);
                ds4_gpu_tensor *vo = ds4_gpu_tensor_view(go, (uint64_t)t * Hv * D * 4u, (uint64_t)Hv * D * 4u);
                require_ok(ds4_gpu_qwen4_gdn_scan_tensor(vo, gs, vq, va, vb, 1u, Hk, Hv, D, NULL, 0u, NULL, 1u, NULL, 2u),
                           "verify window decode scan");
                ds4_gpu_tensor_free(vo); ds4_gpu_tensor_free(vb); ds4_gpu_tensor_free(va); ds4_gpu_tensor_free(vq);
            }
            require_ok(ds4_gpu_tensor_read(gs, 0, want, S * sizeof(float)), "verify window decode state");
            ds4_gpu_tensor *gr = upload(state0, S);
            ds4_gpu_set_verify_rows_exact(DS4_SPEC_WINDOW_TEST_MAX);
            require_ok(ds4_gpu_qwen4_gdn_scan_tensor(go, gr, gq, ga, gb, n, Hk, Hv, D, NULL, 0u, NULL, 1u, NULL, 2u) &&
                       ds4_gpu_tensor_read(gr, 0, got, S * sizeof(float)), "verify window replay scan");
            ds4_gpu_set_verify_rows_exact(0u);
            check_exact_f32("window replay state = n decode steps", got, want, S);
            ds4_gpu_tensor_free(gr); ds4_gpu_tensor_free(go); ds4_gpu_tensor_free(gb); ds4_gpu_tensor_free(ga);
            ds4_gpu_tensor_free(gq); ds4_gpu_tensor_free(gs);
        }
        free(got); free(want); free(bv); free(av); free(state0); free(qkv);
    }
    {
        const uint32_t K = 4u, W = 15u;
        const uint64_t C = 10240u;
        double *wsh = NULL;
        const uint64_t conv_off = arena_f32(a, C * K, &wsh, -0.5f, 0.5f);
        free(wsh);
        float *hist0 = rand_vec((uint64_t)(K - 1u) * C, 1.0f), *raw = rand_vec((uint64_t)W * C, 1.0f);
        float *want = malloc((uint64_t)(K - 1u) * C * sizeof(float)), *got = malloc((uint64_t)(K - 1u) * C * sizeof(float));
        require_ok(want && got, "verify window history allocation");
        for (uint32_t n = 1; n <= W; n++) {
            ds4_gpu_tensor *gh = upload(hist0, (uint64_t)(K - 1u) * C), *gx = upload(raw, (uint64_t)n * C);
            require_ok(ds4_gpu_qwen4_conv_stream_tensor(gx, gh, a->base, a->size, conv_off, n, (uint32_t)C, K, true) &&
                       ds4_gpu_tensor_read(gh, 0, want, (uint64_t)(K - 1u) * C * sizeof(float)), "verify window conv");
            ds4_gpu_tensor *src = upload(hist0, (uint64_t)(K - 1u) * C), *rows = upload(raw, (uint64_t)n * C);
            ds4_gpu_tensor *dst = upload(NULL, (uint64_t)(K - 1u) * C);
            require_ok(ds4_gpu_tensor_fill_f32(dst, 127.25f, (uint64_t)(K - 1u) * C) && ds4_gpu_begin_commands() &&
                       ds4_gpu_history_after_rows_tensor(dst, src, rows, K - 1u, C, n) && ds4_gpu_end_commands() &&
                       ds4_gpu_tensor_read(dst, 0, got, (uint64_t)(K - 1u) * C * sizeof(float)), "verify window history");
            check_exact_f32("window history = the convolution's update", got, want, (uint64_t)(K - 1u) * C);
            ds4_gpu_tensor_free(dst); ds4_gpu_tensor_free(rows); ds4_gpu_tensor_free(src);
            ds4_gpu_tensor_free(gx); ds4_gpu_tensor_free(gh);
        }
        free(got); free(want);
        const uint64_t H = 9u, Cp = 96u;
        float *ph0 = rand_vec(H * Cp, 1.0f), *prow = rand_vec((uint64_t)W * Cp, 1.0f);
        float *pw = malloc(H * Cp * sizeof(float)), *pg = malloc(H * Cp * sizeof(float));
        require_ok(pw && pg, "verify window long history allocation");
        for (uint32_t n = 1; n <= W; n++) {
            for (uint64_t t = 0; t < H; t++) {
                const int64_t src_row = (int64_t)t + (int64_t)n - (int64_t)H;
                const float *from = src_row < 0 ? ph0 + (uint64_t)((int64_t)H + src_row) * Cp
                                                : prow + (uint64_t)src_row * Cp;
                memcpy(pw + t * Cp, from, Cp * sizeof(float));
            }
            ds4_gpu_tensor *src = upload(ph0, H * Cp), *rows = upload(prow, (uint64_t)n * Cp), *dst = upload(NULL, H * Cp);
            require_ok(ds4_gpu_tensor_fill_f32(dst, 127.25f, H * Cp) && ds4_gpu_begin_commands() &&
                       ds4_gpu_history_after_rows_tensor(dst, src, rows, H, Cp, n) && ds4_gpu_end_commands() &&
                       ds4_gpu_tensor_read(dst, 0, pg, H * Cp * sizeof(float)), "verify window long history");
            check_exact_f32("window history H=9 = oldest-first shift", pg, pw, H * Cp);
            ds4_gpu_tensor_free(dst); ds4_gpu_tensor_free(rows); ds4_gpu_tensor_free(src);
        }
        free(pg); free(pw); free(prow); free(ph0); free(raw); free(hist0);
    }
    {
        const uint32_t Hk = 16u, Hv = 48u, D = 128u, K = 4u, E = 2560u;
        const uint64_t C = 2u * (uint64_t)Hk * D + (uint64_t)Hv * D, S = (uint64_t)Hv * D * D, vd = (uint64_t)Hv * D;
        double *sh = NULL;
        const uint64_t conv_off = arena_f32(a, C * K, &sh, -0.5f, 0.5f); free(sh);
        const uint64_t a_off = arena_f32(a, Hv, &sh, -8.0f, -0.1f); free(sh);
        const uint64_t dt_off = arena_f32(a, Hv, &sh, 0.2f, 1.5f); free(sh);
        const uint64_t alpha_off = arena_q8_0(a, Hv, E, &sh, 0.05f); free(sh);
        const uint64_t beta_off = arena_q8_0(a, Hv, E, &sh, 0.05f); free(sh);
        for (uint32_t T = 5u; T <= 8u; T++) {
            float *qkv = rand_vec((uint64_t)T * C, 1.0f), *mixed = rand_vec((uint64_t)T * E, 1.0f);
            float *hist0 = rand_vec((uint64_t)(K - 1u) * C, 1.0f), *state0 = rand_vec(S, 0.1f);
            const uint64_t sizes[6] = { (uint64_t)T * C, (uint64_t)T * Hv, (uint64_t)T * Hv, (uint64_t)(K - 1u) * C, S,
                                        (uint64_t)T * vd };
            const char *names[6] = { "window front rows = decode", "window decay = decode", "window beta = decode",
                                     "window conv history = decode", "window state = decode", "window scan out = decode" };
            float *res[2][6];
            for (uint32_t way = 0; way < 2u; way++) {
                ds4_gpu_tensor *gq = upload(qkv, sizes[0]), *gm = upload(mixed, (uint64_t)T * E);
                ds4_gpu_tensor *ga = upload(NULL, sizes[1]), *gb = upload(NULL, sizes[2]);
                ds4_gpu_tensor *gh = upload(hist0, sizes[3]), *gs = upload(state0, S), *go = upload(NULL, sizes[5]);
                require_ok(ds4_gpu_tensor_fill_f32(ga, 127.25f, sizes[1]) && ds4_gpu_tensor_fill_f32(gb, 127.25f, sizes[2]) &&
                           ds4_gpu_tensor_fill_f32(go, 127.25f, sizes[5]), "window front poison");
                const uint32_t step = way ? T : 1u;
                ds4_gpu_set_verify_rows_exact(way ? 8u : 0u);
                for (uint32_t t0 = 0; t0 < T; t0 += step) {
                    ds4_gpu_tensor *vq = ds4_gpu_tensor_view(gq, (uint64_t)t0 * C * 4u, (uint64_t)step * C * 4u);
                    ds4_gpu_tensor *vm = ds4_gpu_tensor_view(gm, (uint64_t)t0 * E * 4u, (uint64_t)step * E * 4u);
                    ds4_gpu_tensor *va = ds4_gpu_tensor_view(ga, (uint64_t)t0 * Hv * 4u, (uint64_t)step * Hv * 4u);
                    ds4_gpu_tensor *vb = ds4_gpu_tensor_view(gb, (uint64_t)t0 * Hv * 4u, (uint64_t)step * Hv * 4u);
                    ds4_gpu_tensor *vo = ds4_gpu_tensor_view(go, (uint64_t)t0 * vd * 4u, (uint64_t)step * vd * 4u);
                    require_ok(ds4_gpu_qwen4_gdn_front_tensor(vq, gh, vm, va, vb, a->base, a->size, conv_off, alpha_off,
                                                              beta_off, a_off, dt_off, 8u, step, Hk, Hv, D, K, E,
                                                              NULL, 0u, NULL, 1u, NULL, 2u) &&
                               ds4_gpu_qwen4_gdn_scan_tensor(vo, gs, vq, va, vb, step, Hk, Hv, D,
                                                             NULL, 0u, NULL, 1u, NULL, 2u), "window front and scan");
                    ds4_gpu_tensor_free(vo); ds4_gpu_tensor_free(vb); ds4_gpu_tensor_free(va);
                    ds4_gpu_tensor_free(vm); ds4_gpu_tensor_free(vq);
                }
                ds4_gpu_set_verify_rows_exact(0u);
                ds4_gpu_tensor *outs[6] = { gq, ga, gb, gh, gs, go };
                for (uint32_t k = 0; k < 6u; k++) res[way][k] = download(outs[k], sizes[k]);
                ds4_gpu_tensor_free(go); ds4_gpu_tensor_free(gs); ds4_gpu_tensor_free(gh);
                ds4_gpu_tensor_free(gb); ds4_gpu_tensor_free(ga); ds4_gpu_tensor_free(gm); ds4_gpu_tensor_free(gq);
            }
            for (uint32_t k = 0; k < 6u; k++) {
                check_exact_f32(names[k], res[1][k], res[0][k], sizes[k]);
                free(res[0][k]); free(res[1][k]);
            }
            free(state0); free(hist0); free(mixed); free(qkv);
        }
    }
    {
        const uint32_t V = 300u, E = 2560u;
        const uint64_t bf_off = arena_alloc(a, (uint64_t)V * E * 2u);
        uint16_t *bf = (uint16_t *)(a->base + bf_off);
        for (uint64_t i = 0; i < (uint64_t)V * E; i++) {
            const float f = frand();
            uint32_t u;
            memcpy(&u, &f, sizeof(u));
            bf[i] = (uint16_t)(u >> 16);
        }
        double *q8sh = NULL;
        const uint64_t q8_off = arena_q8_0(a, V, E, &q8sh, 0.05f);
        const int32_t toks[4] = { 0, 1, 137, (int32_t)V - 1 };
        float *want = malloc((size_t)E * sizeof(float)), *got = NULL;
        require_ok(want != NULL, "chain embedding allocation");
        for (uint32_t ti = 0; ti < 4u; ti++) {
            ds4_gpu_tensor *tt = ds4_gpu_tensor_alloc(sizeof(int32_t));
            require_ok(tt && ds4_gpu_tensor_write(tt, 0, &toks[ti], sizeof(int32_t)), "chain embedding token");
            for (uint32_t way = 0; way < 2u; way++) {
                ds4_gpu_tensor *out = upload(NULL, E);
                require_ok(ds4_gpu_tensor_fill_f32(out, 127.25f, E), "chain embedding poison");
                if (way == 0u) {
                    require_ok(ds4_gpu_embed_tokens_hc_bf16_tensor(out, tt, a->base, a->size, bf_off, V, 1u, E, 1u),
                               "chain embedding BF16 gather");
                    for (uint32_t i = 0; i < E; i++) {
                        const uint32_t u = (uint32_t)bf[(uint64_t)toks[ti] * E + i] << 16;
                        memcpy(&want[i], &u, sizeof(float));
                    }
                } else {
                    require_ok(ds4_gpu_embed_tokens_quant_tensor(out, tt, a->base, a->size, q8_off, 8u, V, 1u, E),
                               "chain embedding Q8_0 gather");
                    for (uint32_t i = 0; i < E; i++) want[i] = (float)q8sh[(uint64_t)toks[ti] * E + i];
                }
                got = download(out, E);
                check_exact_f32(way == 0u ? "chain embedding BF16 = host lookup" : "chain embedding Q8_0 = host lookup",
                                got, want, E);
                free(got);
                ds4_gpu_tensor_free(out);
            }
            ds4_gpu_tensor_free(tt);
        }
        free(want);
        free(q8sh);
    }
    printf("verify window: rows 2..8 equal one-row decode under the cap; replay of 1..15 rows equals decode; "
           "histories rebuilt exactly; the fused front and scan at 5..8 rows equal decode row for row; "
           "the chain's GPU embedding equals the host's\n");
}

#ifdef __APPLE__
static void test_moe_grouped(arena_t *a) {
    const uint32_t NE = 8, slots = 6, E = 2560, F = 640, T = 16, cap = 64;
    double *gate_w, *up_w, *down_w;
    const uint64_t gate_off = arena_q4_K(a, (uint64_t)NE * F, E, &gate_w, 0.05f);
    const uint64_t up_off = arena_q4_K(a, (uint64_t)NE * F, E, &up_w, 0.05f);
    const uint64_t down_off = arena_mxfp4(a, (uint64_t)NE * E, F, &down_w);
    free(gate_w); free(up_w); free(down_w);
    float *x = rand_vec((uint64_t)T * E, 1.0f);
    int32_t *sel = malloc((uint64_t)T * slots * 4);
    for (uint32_t t = 0; t < T; t++) {
        for (uint32_t s = 0; s < slots; s++) sel[t * slots + s] = (int32_t)((t * 7u + s * 3u) % NE);
    }
    ds4_gpu_tensor *gx = upload(x, (uint64_t)T * E);
    ds4_gpu_tensor *gsel = ds4_gpu_tensor_alloc((uint64_t)T * slots * 4);
    ds4_gpu_tensor *glists = ds4_gpu_tensor_alloc((uint64_t)NE * cap * 4), *gcounts = ds4_gpu_tensor_alloc((uint64_t)NE * 4);
    ds4_gpu_tensor *gmid[2] = { upload(NULL, (uint64_t)T * slots * F), upload(NULL, (uint64_t)T * slots * F) };
    ds4_gpu_tensor *gpart[2] = { upload(NULL, (uint64_t)T * slots * E), upload(NULL, (uint64_t)T * slots * E) };
    require_ok(gsel && glists && gcounts && ds4_gpu_tensor_write(gsel, 0, sel, (uint64_t)T * slots * 4), "grouped sel");
    require_ok(ds4_gpu_core_moe_mv_mid_tensor(gmid[0], gx, gsel, a->base, a->size, gate_off, up_off, 12u, NE, T, slots, E, F,
                                            0, 0, UINT32_MAX), "grouped: per-token mid");
    require_ok(ds4_gpu_core_moe_mv_down_tensor(gpart[0], gmid[0], gsel, a->base, a->size, down_off, 39u, NE, T, slots, F, E,
                                             0, UINT32_MAX), "grouped: per-token down");
    require_ok(ds4_gpu_core_moe_build_lists_tensor(glists, gcounts, gsel, T, slots, NE, cap), "grouped: lists");
    require_ok(ds4_gpu_core_moe_mv_mid_grouped_tensor(gmid[1], gx, gsel, glists, gcounts, cap, a->base, a->size, gate_off,
                                                    up_off, 12u, NE, T, slots, E, F), "grouped: mid");
    require_ok(ds4_gpu_core_moe_mv_down_grouped_tensor(gpart[1], gmid[0], gsel, glists, gcounts, cap, a->base, a->size,
                                                     down_off, 39u, NE, T, slots, F, E), "grouped: down");
    const uint64_t nm = (uint64_t)T * slots * F, np = (uint64_t)T * slots * E;
    float *am = download(gmid[0], nm), *bm = download(gmid[1], nm);
    float *ap = download(gpart[0], np), *bp = download(gpart[1], np);
    check_exact_f32("grouped Q4_K mid", bm, am, nm);
    check_exact_f32("grouped MXFP4 down", bp, ap, np);
    printf("  MoE grouped kernels: mid and down byte-exact against the per-token kernels under expert reuse\n");
    free(bp); free(ap); free(bm); free(am);
    for (int i = 0; i < 2; i++) { ds4_gpu_tensor_free(gpart[i]); ds4_gpu_tensor_free(gmid[i]); }
    ds4_gpu_tensor_free(gcounts); ds4_gpu_tensor_free(glists); ds4_gpu_tensor_free(gsel); ds4_gpu_tensor_free(gx);
    free(sel); free(x);
}

static void test_moe_direct(arena_t *a) {
    const uint32_t NE = 8, slots = 6, E = 2560, F = 640, guard = 17;
    double *shadow;
    const uint64_t gate_off = arena_q4_K(a, (uint64_t)NE * F, E, &shadow, 0.05f); free(shadow);
    const uint64_t up_off = arena_q4_K(a, (uint64_t)NE * F, E, &shadow, 0.05f); free(shadow);
    const uint64_t down_off = arena_mxfp4(a, (uint64_t)NE * E, F, &shadow); free(shadow);
    const uint64_t sh_gate_off = arena_q8_0(a, F, E, &shadow, 0.05f); free(shadow);
    const uint64_t sh_up_off = arena_q8_0(a, F, E, &shadow, 0.05f); free(shadow);
    const uint64_t sh_down_off = arena_q8_0(a, E, F, &shadow, 0.05f); free(shadow);
    for (uint32_t T = 2; T <= 4; T++) {
        const uint32_t n_out = slots + 1u;
        const uint64_t nm = (uint64_t)T * n_out * F, np = (uint64_t)T * n_out * E;
        float *x = rand_vec((uint64_t)T * E, 1.0f);
        int32_t *sel = malloc((uint64_t)T * slots * sizeof(sel[0]));
        require_ok(sel != NULL, "direct MoE selected allocation");
        for (uint32_t t = 0; t < T; t++)
            for (uint32_t s = 0; s < slots; s++) sel[t * slots + s] = (int32_t)((s + 2u * t) % NE);
        ds4_gpu_tensor *gx = upload(x, (uint64_t)T * E);
        ds4_gpu_tensor *gsel = ds4_gpu_tensor_alloc((uint64_t)T * slots * sizeof(int32_t));
        ds4_gpu_tensor *gmid[2] = { upload(NULL, nm + guard), upload(NULL, nm + guard) };
        ds4_gpu_tensor *gpart[2] = { upload(NULL, np + guard), upload(NULL, np + guard) };
        require_ok(gsel && ds4_gpu_tensor_write(gsel, 0, sel, (uint64_t)T * slots * sizeof(int32_t)),
                   "direct MoE selected upload");
        for (uint32_t i = 0; i < 2; i++) {
            require_ok(ds4_gpu_tensor_fill_f32(gmid[i], 127.25f, nm + guard) &&
                       ds4_gpu_tensor_fill_f32(gpart[i], 127.25f, np + guard),
                       "direct MoE guard fill");
        }
        require_ok(ds4_gpu_core_moe_mv_mid_tensor(gmid[0], gx, gsel, a->base, a->size, gate_off, up_off,
                                                 12u, NE, T, slots, E, F, sh_gate_off, sh_up_off, 8u),
                   "direct MoE ordinary mid");
        require_ok(ds4_gpu_core_moe_mv_down_tensor(gpart[0], gmid[0], gsel, a->base, a->size, down_off,
                                                  39u, NE, T, slots, F, E, sh_down_off, 8u),
                   "direct MoE ordinary down");
        require_ok(ds4_gpu_core_moe_mv_mid_direct_tensor(gmid[1], gx, gsel, a->base, a->size, gate_off, up_off,
                                                        12u, NE, T, slots, E, F, sh_gate_off, sh_up_off, 8u),
                   "direct MoE fixed-row mid");
        require_ok(ds4_gpu_core_moe_mv_down_direct_tensor(gpart[1], gmid[0], gsel, a->base, a->size, down_off,
                                                         39u, NE, T, slots, F, E, sh_down_off, 8u),
                   "direct MoE fixed-row down");
        float *am = download(gmid[0], nm + guard), *bm = download(gmid[1], nm + guard);
        float *ap = download(gpart[0], np + guard), *bp = download(gpart[1], np + guard);
        check_exact_f32("direct Q4_K mid plus shared slot", bm, am, nm + guard);
        check_exact_f32("direct MXFP4 down plus shared slot", bp, ap, np + guard);
        for (uint64_t i = nm; i < nm + guard; i++) require_ok(bm[i] == 127.25f, "direct mid guard");
        for (uint64_t i = np; i < np + guard; i++) require_ok(bp[i] == 127.25f, "direct down guard");
        free(bp); free(ap); free(bm); free(am);
        for (uint32_t i = 0; i < 2; i++) { ds4_gpu_tensor_free(gpart[i]); ds4_gpu_tensor_free(gmid[i]); }
        ds4_gpu_tensor_free(gsel); ds4_gpu_tensor_free(gx);
        free(sel); free(x);
    }
    printf("  MoE direct T=2/T=3/T=4 kernels: routed rows, shared slots, and guards byte-exact\n");
}

#endif

static void test_hc_pair_groups(arena_t *a) {
    const uint32_t types[] = {1u, 0u, 8u}, widths[] = {9u, 64u, 2560u};
    const char *groups[] = {"4", "1", "2", "8", "16"};
    for (uint32_t it = 0; it < 3u; it++) {
        for (uint32_t iw = 0; iw < 3u; iw++) {
            const uint32_t type = types[it], E = widths[iw], rank = iw == 1u ? 32u : 320u;
            const uint64_t n = 2u * E, guard = 17u;
            double *shadow = NULL;
            const uint64_t off = type == 8u ? arena_q8_0(a, 4u * E, rank, &shadow, 0.2f) :
                type == 1u ? arena_f16(a, (uint64_t)4u * E * rank, &shadow, 0.2f) :
                arena_f32(a, (uint64_t)4u * E * rank, &shadow, -0.2f, 0.2f);
            free(shadow);
            float *xn = rand_vec(8u * E, 1.0f), *lo = rand_vec(2u * rank, 1.0f);
            float *ref = malloc((n + guard) * sizeof(float)), *got = malloc((n + guard) * sizeof(float));
            require_ok(ref && got, "HC pair readback allocation");
            ds4_gpu_tensor *gx = upload(xn, 8u * E), *gl = upload(lo, 2u * rank);
            ds4_gpu_tensor *go = upload(NULL, n + guard);
            for (uint32_t mode = 0; mode < 5u; mode++) {
                require_ok(setenv("DS4_QWEN4_HC_PAIR_NSG", groups[mode], 1) == 0, "HC pair override");
                require_ok(ds4_gpu_tensor_fill_f32(go, 127.25f, n + guard) &&
                    ds4_gpu_qwen4_hc_gate_mix_tensor(go, gx, gl, a->base, a->size, off, type, 2u, E, 4u, rank) &&
                    ds4_gpu_tensor_read(go, 0, got, (n + guard) * sizeof(float)), "HC pair dispatch/read");
                if (!mode) {
                    memcpy(ref, got, (n + guard) * sizeof(float));
                    check_exact_f32("HC pair reference finite", ref, ref, n + guard);
                } else check_exact_f32("HC pair geometry and guard", got, ref, n + guard);
                for (uint64_t j = n; j < n + guard; j++) require_ok(got[j] == 127.25f, "HC pair output guard");
            }
            ds4_gpu_tensor_free(go); ds4_gpu_tensor_free(gl); ds4_gpu_tensor_free(gx);
            free(got); free(ref); free(lo); free(xn);
        }
    }
    unsetenv("DS4_QWEN4_HC_PAIR_NSG");
    printf("HC paired mixer geometry: all formats and guarded tails exact\n");
}

static void test_hc_norm_reuse_case(arena_t *a, uint32_t type, uint32_t E,
                                   uint32_t hc, uint32_t T, uint32_t n_inject) {
    const uint32_t guard = 5, CH = DS4_QWEN4_HC_CHUNKS;
    const uint64_t dim = (uint64_t)E * hc, n = (uint64_t)T * dim;
    const uint64_t inj_n = (uint64_t)T * hc * CH * n_inject;
    const uint64_t inj_storage_n = inj_n ? inj_n : (uint64_t)T * hc * CH;
    const float sentinel = -1234.5f, eps = 1e-6f;
    uint32_t sentinel_bits;
    memcpy(&sentinel_bits, &sentinel, sizeof(sentinel_bits));
    require_ok(dim % 32u == 0u && n_inject <= 4u, "HC norm reuse fixture shape");
    (void)arena_alloc(a, 16u);
    double *shadow;
    const uint64_t gamma_off = arena_f32(a, dim, &shadow, 0.5f, 1.5f);
    free(shadow);
    uint64_t inject_off = 0;
    if (n_inject) {
        inject_off = type == 8u ? arena_q8_0(a, n_inject, dim, &shadow, 0.05f)
                   : type == 1u ? arena_f16(a, (uint64_t)n_inject * dim, &shadow, 0.05f)
                                : arena_f32(a, (uint64_t)n_inject * dim, &shadow, -0.05f, 0.05f);
        free(shadow);
    }
    float *R = malloc((n + 2u * guard) * sizeof(float));
    require_ok(R != NULL, "HC norm reuse host input allocation");
    for (uint64_t i = 0; i < n + 2u * guard; i++) R[i] = sentinel;
    for (uint32_t t = 0; t < T; t++) for (uint32_t s = 0; s < hc; s++) {
        const float scale = s % 3u == 0u ? 0.125f : s % 3u == 1u ? 4.0f : 32.0f;
        for (uint32_t i = 0; i < E; i++) {
            const uint64_t index = guard + ((uint64_t)t * hc + s) * E + i;
            R[index] = frand() * scale;
            if (t == 0 && s == 0) {
                const uint32_t zero_bits = i & 1u ? 0x80000000u : 0u;
                memcpy(R + index, &zero_bits, sizeof(zero_bits));
            } else if (t == 0 && s == 1) {
                R[index] *= 1e-12f;
            }
        }
    }
    ds4_gpu_tensor *gR_base = upload(R, n + 2u * guard);
    ds4_gpu_tensor *gR = ds4_gpu_tensor_view(gR_base, guard * sizeof(float), n * sizeof(float));
    ds4_gpu_tensor *gxn_base[3], *gxn[3], *ginj_base[3], *ginj[3];
    require_ok(gR != NULL, "HC norm reuse input view");
    for (uint32_t mode = 0; mode < 3; mode++) {
        gxn_base[mode] = upload(NULL, n + 2u * guard);
        ginj_base[mode] = upload(NULL, inj_storage_n + 2u * guard);
        gxn[mode] = ds4_gpu_tensor_view(gxn_base[mode], guard * sizeof(float), n * sizeof(float));
        ginj[mode] = ds4_gpu_tensor_view(ginj_base[mode], guard * sizeof(float), inj_storage_n * sizeof(float));
        require_ok(gxn[mode] && ginj[mode], "HC norm reuse output views");
        require_ok(ds4_gpu_tensor_fill_f32(gxn_base[mode], sentinel, n + 2u * guard) &&
                   ds4_gpu_tensor_fill_f32(ginj_base[mode], sentinel, inj_storage_n + 2u * guard),
                   "HC norm reuse output sentinels");
    }
    require_ok(ds4_gpu_begin_commands(), "HC norm reuse batch begin");
    for (uint32_t mode = 0; mode < 3; mode++) {
        require_ok(mode == 2u ? unsetenv("DS4_QWEN4_HC_NORM_REUSE") == 0
                             : setenv("DS4_QWEN4_HC_NORM_REUSE", mode ? "1" : "0", 1) == 0,
                   "select forced or automatic HC norm");
#ifndef __APPLE__
        if (mode == 0u && T > 8u) {
            for (uint32_t t = 0; t < T; t++) {
                ds4_gpu_tensor *r = ds4_gpu_tensor_view(gR,t*dim*4,dim*4);
                ds4_gpu_tensor *x = ds4_gpu_tensor_view(gxn[mode],t*dim*4,dim*4);
                const uint64_t partials = (uint64_t)hc*CH*n_inject;
                ds4_gpu_tensor *in = n_inject ? ds4_gpu_tensor_view(ginj[mode],t*partials*4,partials*4) : NULL;
                require_ok(r && x && (!n_inject || in),"HC norm decode control views");
                require_ok(ds4_gpu_qwen4_hc_norm_tensor(x,in,r,a->base,a->size,
                    gamma_off,inject_off,type,1,E,hc,n_inject,eps,NULL),"HC norm decode control");
                ds4_gpu_tensor_free(in); ds4_gpu_tensor_free(x); ds4_gpu_tensor_free(r);
            }
            continue;
        }
#endif
        require_ok(ds4_gpu_qwen4_hc_norm_tensor(gxn[mode], ginj[mode], gR, a->base, a->size,
                   gamma_off, inject_off, type, T, E, hc, n_inject, eps, NULL), "HC norm dispatch");
    }
    require_ok(ds4_gpu_end_commands(), "HC norm reuse batch end");

    char name[160];
    for (uint32_t output = 0; output < 2; output++) {
        const uint64_t values = output ? inj_storage_n : n;
        float *ref = download(output ? ginj_base[0] : gxn_base[0], values + 2u * guard);
        for (uint32_t mode = 1; mode < 3; mode++) {
            float *got = download(output ? ginj_base[mode] : gxn_base[mode], values + 2u * guard);
            snprintf(name, sizeof(name), "HC norm %s type=%u E=%u hc=%u T=%u inject=%u %s",
                     mode == 1u ? "reuse" : "automatic", type, E, hc, T, n_inject,
                     output ? "inject partials" : "xn");
            check_exact_f32(name, got, ref, values + 2u * guard);
            for (uint64_t i = 0; i < values + 2u * guard; i++) {
                const bool outside = i < guard || i >= guard + values;
                const bool unused = output && n_inject == 0;
                if (outside || unused) {
                    uint32_t bits;
                    memcpy(&bits, got + i, sizeof(bits));
                    require_ok(bits == sentinel_bits, "HC norm reuse guards and unused injection output");
                }
            }
            free(got);
        }
        free(ref);
    }
    float *got_R = download(gR_base, n + 2u * guard);
    check_exact_f32("HC norm reuse input remains frozen", got_R, R, n + 2u * guard);
    free(got_R);
    printf("  HC norm reuse/default type=%u E=%u hc=%u T=%u inject=%u: byte-exact xn/inj, guards%s\n",
           type, E, hc, T, n_inject, T <= 2u ? " (decode fallback)" : "");
    for (uint32_t mode = 0; mode < 3; mode++) {
        ds4_gpu_tensor_free(ginj[mode]); ds4_gpu_tensor_free(ginj_base[mode]);
        ds4_gpu_tensor_free(gxn[mode]); ds4_gpu_tensor_free(gxn_base[mode]);
    }
    ds4_gpu_tensor_free(gR); ds4_gpu_tensor_free(gR_base);
    free(R);
}

static void test_hc_norm_reuse(arena_t *a) {
    const char *value = getenv("DS4_QWEN4_HC_NORM_REUSE");
    char *saved = value ? strdup(value) : NULL;
    require_ok(!value || saved != NULL, "save HC norm reuse environment");
    const uint32_t types[] = {0u, 1u, 8u};
    const uint32_t shapes[][4] = {
        {2560u, 4u, 3u, 4u},
        {2560u, 4u, 9u, 0u},
        {2560u, 4u, 17u, 4u},
        {2560u, 4u, 8u, 4u},
        {2560u, 4u, 9u, 4u},
        {260u, 8u, 9u, 3u},
        {4u, 8u, 9u, 4u},
        {260u, 8u, 3u, 3u},
        {40u, 4u, 5u, 1u},
        {260u, 8u, 3u, 2u},
        {4u, 8u, 3u, 4u},
        {2560u, 4u, 1u, 4u},
        {2560u, 4u, 2u, 4u},
    };
    for (uint32_t type = 0; type < sizeof(types) / sizeof(types[0]); type++) {
        for (uint32_t shape = 0; shape < sizeof(shapes) / sizeof(shapes[0]); shape++) {
            test_hc_norm_reuse_case(a, types[type], shapes[shape][0], shapes[shape][1],
                                   shapes[shape][2], shapes[shape][3]);
        }
    }
    for (uint32_t T = 8191u; T <= 8192u; T++) {
        test_hc_norm_reuse_case(a, 1u, 2560u, 4u, T, 4u);
    }
    require_ok(saved ? setenv("DS4_QWEN4_HC_NORM_REUSE", saved, 1) == 0
                     : unsetenv("DS4_QWEN4_HC_NORM_REUSE") == 0, "restore HC norm reuse environment");
    free(saved);
}

static void test_q4k_ordered_exact(arena_t *a, uint32_t T, uint32_t F, bool shared) {
    const uint32_t E = 2560, NE = 5, slots = 3, D = 64, guard = 16;
    const uint32_t n_out = slots + (shared ? 1u : 0u);
    const uint32_t shared_type = shared ? 8u : UINT32_MAX;
    const bool downstream = F % 32u == 0u;
    const uint64_t mid_n = (uint64_t)T * n_out * F, part_n = (uint64_t)T * n_out * D;
    const char *env_names[] = {"DS4_QWEN4_NO_Q4K_MID", "DS4_QWEN4_Q4K_MID_NSG", "DS4_QWEN4_Q4K_MID_NR"};
    char *saved_env[3];
    for (uint32_t i = 0; i < 3; i++) {
        const char *v = getenv(env_names[i]);
        saved_env[i] = v ? strdup(v) : NULL;
        require_ok(!v || saved_env[i] != NULL, "save ordered mid environment");
    }
    double *gate_w, *shadow;
    const uint64_t gate_off = arena_q4_K(a, (uint64_t)NE * F, E, &gate_w, 0.05f);
    const uint64_t up_off = arena_q4_K(a, (uint64_t)NE * F, E, &shadow, 0.05f); free(shadow);
    uint64_t sg_off = 0, su_off = 0, down_off = 0, sd_off = 0;
    if (shared) {
        sg_off = arena_q8_0(a, F, E, &shadow, 0.05f); free(shadow);
        su_off = arena_q8_0(a, F, E, &shadow, 0.05f); free(shadow);
    }
    if (downstream) {
        down_off = arena_q8_0(a, (uint64_t)NE * D, F, &shadow, 0.05f); free(shadow);
        if (shared) { sd_off = arena_q8_0(a, D, F, &shadow, 0.05f); free(shadow); }
    }
    float *x = rand_vec((uint64_t)T * E, 1.0f);
    for (uint64_t i = 0; i < (uint64_t)T * E; i++) x[i] *= i % 7u == 0u ? 8.0f : i % 7u == 1u ? 0.125f : 1.0f;
    double first_gate = 0.0;
    for (uint32_t i = 0; i < E; i++) first_gate += gate_w[i] * x[i];
    require_ok(first_gate != 0.0, "ordered mid negative gate fixture");
    if (first_gate > 0.0) for (uint32_t i = 0; i < E; i++) x[i] = -x[i];
    free(gate_w);
    int32_t sel[6];
    float weights[6], shared_gate[2] = {-1.75f, 2.25f};
    for (uint32_t t = 0; t < T; t++) for (uint32_t s = 0; s < slots; s++) {
        sel[t * slots + s] = (int32_t)((t * 3u + s * 2u) % NE);
        weights[t * slots + s] = 0.125f * (float)(1u + t + s);
    }
    ds4_gpu_tensor *gx = upload(x, (uint64_t)T * E);
    ds4_gpu_tensor *gsel = ds4_gpu_tensor_alloc((uint64_t)T * slots * sizeof(int32_t));
    require_ok(gsel && ds4_gpu_tensor_write(gsel, 0, sel, (uint64_t)T * slots * sizeof(int32_t)), "ordered mid selected");
    ds4_gpu_tensor *gmid = upload(NULL, mid_n + guard);
    ds4_gpu_tensor *gpart = downstream ? upload(NULL, part_n) : NULL;
    ds4_gpu_tensor *gout = downstream ? upload(NULL, (uint64_t)T * D) : NULL;
    ds4_gpu_tensor *gw = downstream ? upload(weights, (uint64_t)T * slots) : NULL;
    ds4_gpu_tensor *gsg = downstream && shared ? upload(shared_gate, T) : NULL;
    float *ref_mid = NULL, *ref_part = NULL, *ref_out = NULL;
    const float sentinel = -1234.5f;
    const uint32_t rows_per_simd[] = {1u, 2u};
    for (uint32_t mode = 0; mode < 2u + (sizeof(rows_per_simd) / sizeof(rows_per_simd[0])) * 8u; mode++) {
        const bool reference = mode == 0u, defaults = mode == 1u;
        const uint32_t nr = reference || defaults ? 0u : rows_per_simd[(mode - 2u) / 8u];
        const uint32_t nsg = reference || defaults ? 0u : 1u + (mode - 2u) % 8u;
        if (reference) {
            require_ok(setenv(env_names[0], "1", 1) == 0 && unsetenv(env_names[1]) == 0 &&
                       unsetenv(env_names[2]) == 0, "select original Q4K mid reference");
        } else {
            require_ok(unsetenv(env_names[0]) == 0, "enable ordered Q4K mid");
            if (defaults) {
                require_ok(unsetenv(env_names[1]) == 0 && unsetenv(env_names[2]) == 0,
                           "select default Q4K mid geometry");
            } else {
                char nsg_value[16], nr_value[16];
                snprintf(nsg_value, sizeof(nsg_value), "%u", nsg);
                snprintf(nr_value, sizeof(nr_value), "%u", nr);
                require_ok(setenv(env_names[1], nsg_value, 1) == 0 && setenv(env_names[2], nr_value, 1) == 0,
                           "select Q4K mid NR/NSG geometry");
            }
        }
        require_ok(ds4_gpu_tensor_fill_f32(gmid, sentinel, mid_n + guard), "ordered mid sentinel");
        require_ok(ds4_gpu_core_moe_mv_mid_tensor(gmid, gx, gsel, a->base, a->size, gate_off, up_off, 12u,
                                              NE, T, slots, E, F, sg_off, su_off, shared_type), "ordered mid dispatch");
        float *got_mid = download(gmid, mid_n + guard);
        for (uint64_t i = mid_n; i < mid_n + guard; i++) require_ok(got_mid[i] == sentinel, "ordered mid output guard");
        char name[144], geometry[32];
        if (reference || defaults) snprintf(geometry, sizeof(geometry), "%s", reference ? "original" : "default");
        else snprintf(geometry, sizeof(geometry), "NR=%u NSG=%u", nr, nsg);
        snprintf(name, sizeof(name), "q4_K ordered T=%u F=%u shared=%u %s mid", T, F, shared, geometry);
        if (reference) {
            ref_mid = got_mid;
            check_exact_f32(name, ref_mid, ref_mid, mid_n);
        } else {
            check_exact_f32(name, got_mid, ref_mid, mid_n + guard);
            free(got_mid);
        }
        if (downstream) {
            require_ok(ds4_gpu_core_moe_mv_down_tensor(gpart, gmid, gsel, a->base, a->size, down_off, 8u,
                                                   NE, T, slots, F, D, sd_off, shared_type), "ordered mid downstream");
            require_ok(ds4_gpu_core_moe_reduce_tensor(gout, gpart, gw, gsg, NULL, NULL, NULL,
                                                     T, slots, n_out, D, 0), "ordered mid reduce");
            float *got_part = download(gpart, part_n), *got_out = download(gout, (uint64_t)T * D);
            if (reference) { ref_part = got_part; ref_out = got_out; }
            else {
                snprintf(name, sizeof(name), "q4_K ordered T=%u shared=%u %s down", T, shared, geometry);
                check_exact_f32(name, got_part, ref_part, part_n);
                snprintf(name, sizeof(name), "q4_K ordered T=%u shared=%u %s reduce", T, shared, geometry);
                check_exact_f32(name, got_out, ref_out, (uint64_t)T * D);
                free(got_part); free(got_out);
            }
        }
    }
    printf("  q4_K ordered T=%u F=%u shared=%u: default and NR 1/2 x NSG 1..8 byte-exact mid%s\n",
           T, F, shared, downstream ? ", down, reduce" : " (odd tail)");
    for (uint32_t i = 0; i < 3; i++) {
        if (saved_env[i]) setenv(env_names[i], saved_env[i], 1); else unsetenv(env_names[i]);
        free(saved_env[i]);
    }
    free(ref_out); free(ref_part); free(ref_mid); free(x);
    ds4_gpu_tensor_free(gsg); ds4_gpu_tensor_free(gw); ds4_gpu_tensor_free(gout); ds4_gpu_tensor_free(gpart);
    ds4_gpu_tensor_free(gmid); ds4_gpu_tensor_free(gsel); ds4_gpu_tensor_free(gx);
}

static void test_moe_shared_rows(arena_t *a, uint32_t gate_type, uint32_t down_type) {
    const uint32_t E = 2560u, F = 640u, NE = 12u, slots = 10u, n_out = slots + 1u, shared_type = 8u;
    double *shadow = NULL;
    uint64_t gate_off, up_off, down_off;
    if (gate_type == 12u) {
        gate_off = arena_q4_K(a, (uint64_t)NE * F, E, &shadow, 0.05f); free(shadow);
        up_off = arena_q4_K(a, (uint64_t)NE * F, E, &shadow, 0.05f); free(shadow);
    } else {
        gate_off = arena_q8_0(a, (uint64_t)NE * F, E, &shadow, 0.05f); free(shadow);
        up_off = arena_q8_0(a, (uint64_t)NE * F, E, &shadow, 0.05f); free(shadow);
    }
    if (down_type == 39u) { down_off = arena_mxfp4(a, (uint64_t)NE * E, F, &shadow); free(shadow); }
    else { down_off = arena_q8_0(a, (uint64_t)NE * E, F, &shadow, 0.05f); free(shadow); }
    const uint64_t sg_off = arena_q8_0(a, F, E, &shadow, 0.05f); free(shadow);
    const uint64_t su_off = arena_q8_0(a, F, E, &shadow, 0.05f); free(shadow);
    const uint64_t sd_off = arena_q8_0(a, E, F, &shadow, 0.05f); free(shadow);
    const uint64_t mid_row = (uint64_t)n_out * F, part_row = (uint64_t)n_out * E;
    float *poison_mid = poison_vec(mid_row), *poison_part = poison_vec(part_row);
    for (uint32_t T = 1; T <= 8; T++) {
        const uint64_t xn = (uint64_t)(T + 1u) * E, mn = (uint64_t)(T + 1u) * mid_row, pn = (uint64_t)(T + 1u) * part_row;
        float *x = rand_vec(xn, 1.0f);
        guard_tail(x, (uint64_t)T * E, xn, input_guard);
        int32_t *sel = malloc((uint64_t)(T + 1u) * slots * sizeof(int32_t));
        for (uint32_t t = 0; t <= T; t++)
            for (uint32_t s = 0; s < slots; s++) sel[t * slots + s] = (int32_t)((t * 7u + s * 5u) % NE);
        float *want_mid = poison_vec(mn), *want_part = poison_vec(pn);
        for (uint32_t t = 0; t < T; t++) {
            ds4_gpu_tensor *ox = upload(x + (uint64_t)t * E, E);
            ds4_gpu_tensor *osel = ds4_gpu_tensor_alloc((uint64_t)slots * sizeof(int32_t));
            ds4_gpu_tensor *omid = upload(poison_mid, mid_row), *opart = upload(poison_part, part_row);
            require_ok(osel && ds4_gpu_tensor_write(osel, 0, sel + (uint64_t)t * slots, (uint64_t)slots * sizeof(int32_t)) &&
                       ds4_gpu_core_moe_mv_mid_tensor(omid, ox, osel, a->base, a->size, gate_off, up_off, gate_type,
                                                      NE, 1, slots, E, F, sg_off, su_off, shared_type) &&
                       ds4_gpu_core_moe_mv_down_tensor(opart, omid, osel, a->base, a->size, down_off, down_type,
                                                       NE, 1, slots, F, E, sd_off, shared_type) &&
                       ds4_gpu_tensor_read(omid, 0, want_mid + (uint64_t)t * mid_row, mid_row * 4u) &&
                       ds4_gpu_tensor_read(opart, 0, want_part + (uint64_t)t * part_row, part_row * 4u),
                       "shared rows: one row alone");
            ds4_gpu_tensor_free(opart); ds4_gpu_tensor_free(omid); ds4_gpu_tensor_free(osel); ds4_gpu_tensor_free(ox);
        }
        float *pm = poison_vec(mn), *pp = poison_vec(pn);
        ds4_gpu_tensor *gx = upload(x, xn), *gmid = upload(pm, mn), *gpart = upload(pp, pn);
        ds4_gpu_tensor *gsel = ds4_gpu_tensor_alloc((uint64_t)(T + 1u) * slots * sizeof(int32_t));
        require_ok(gsel && ds4_gpu_tensor_write(gsel, 0, sel, (uint64_t)(T + 1u) * slots * sizeof(int32_t)) &&
                   ds4_gpu_core_moe_mv_mid_tensor(gmid, gx, gsel, a->base, a->size, gate_off, up_off, gate_type,
                                                  NE, T, slots, E, F, sg_off, su_off, shared_type) &&
                   ds4_gpu_core_moe_mv_down_tensor(gpart, gmid, gsel, a->base, a->size, down_off, down_type,
                                                   NE, T, slots, F, E, sd_off, shared_type),
                   "shared rows: the rows call");
        char name[160];
        snprintf(name, sizeof(name), "shared expert rows, gate/up type %u, down type %u, %u rows: mid == one row at a time",
                 gate_type, down_type, T);
        check_bits(name, gmid, want_mid, mn);
        snprintf(name, sizeof(name), "shared expert rows, gate/up type %u, down type %u, %u rows: down == one row at a time",
                 gate_type, down_type, T);
        check_bits(name, gpart, want_part, pn);
        ds4_gpu_tensor_free(gsel); ds4_gpu_tensor_free(gpart); ds4_gpu_tensor_free(gmid); ds4_gpu_tensor_free(gx);
        free(pp); free(pm); free(want_part); free(want_mid); free(sel); free(x);
    }
    free(poison_part); free(poison_mid);
    printf("  shared expert rows, gate/up type %u, down type %u: 1 to 8 rows at 2560/640 == one row at a time\n",
           gate_type, down_type);
}

static double bench_now(void);

enum { ROUTED_TIME_NE = 88u, ROUTED_TIME_SLOTS = 10u, ROUTED_TIME_MAX_ROWS = 8u };

typedef struct {
    arena_t *a;
    uint64_t gate_off, up_off, down_off, sg_off, su_off, sd_off;
    ds4_gpu_tensor *x, *sel, *mid, *part, *sh_gate, *sh_up, *sh_mid, *sh_out;
} routed_time_ctx;

static bool routed_time_direct(uint32_t T) {
    return T >= 2u && T <= 3u && getenv("DS4_QWEN4_MOE_NO_DIRECT_VERIFY") == NULL &&
           (ds4_gpu_device_is_m5_apple_silicon() || getenv("DS4_QWEN4_MOE_DIRECT_VERIFY") != NULL);
}

static int routed_time_call(const routed_time_ctx *c, uint32_t T, uint32_t form) {
    const uint32_t E = 2560u, F = 640u, NE = ROUTED_TIME_NE, S = ROUTED_TIME_SLOTS;
    const void *base = c->a->base;
    const uint64_t size = c->a->size;
    if (form == 0u || form == 4u) {
        const bool direct = form == 0u && routed_time_direct(T);
        const bool direct_down = direct && getenv("DS4_QWEN4_MOE_DIRECT_DOWN_VERIFY") != NULL;
        return (direct ? ds4_gpu_core_moe_mv_mid_direct_tensor(c->mid, c->x, c->sel, base, size, c->gate_off, c->up_off,
                                                               12u, NE, T, S, E, F, c->sg_off, c->su_off, 8u)
                       : ds4_gpu_core_moe_mv_mid_tensor(c->mid, c->x, c->sel, base, size, c->gate_off, c->up_off,
                                                        12u, NE, T, S, E, F, c->sg_off, c->su_off, 8u)) &&
               (direct_down ? ds4_gpu_core_moe_mv_down_direct_tensor(c->part, c->mid, c->sel, base, size, c->down_off,
                                                                     39u, NE, T, S, F, E, c->sd_off, 8u)
                            : ds4_gpu_core_moe_mv_down_tensor(c->part, c->mid, c->sel, base, size, c->down_off,
                                                              39u, NE, T, S, F, E, c->sd_off, 8u));
    }
    const bool routed = form != 2u, shared = form != 1u;
    return (!routed ||
            (ds4_gpu_core_moe_mv_mid_tensor(c->mid, c->x, c->sel, base, size, c->gate_off, c->up_off,
                                            12u, NE, T, S, E, F, 0u, 0u, UINT32_MAX) &&
             ds4_gpu_core_moe_mv_down_tensor(c->part, c->mid, c->sel, base, size, c->down_off,
                                             39u, NE, T, S, F, E, 0u, UINT32_MAX))) &&
           (!shared ||
            (ds4_gpu_shared_gate_up_swiglu_q8_0_rows_scalar_tensor(c->sh_gate, c->sh_up, c->sh_mid, base, size,
                                                                   c->sg_off, c->su_off, E, F, c->x, T, 0.0f) &&
             ds4_gpu_qwen4_matmul_q8_0_tensor(c->sh_out, base, size, c->sd_off, F, E, c->sh_mid, T)));
}

static double routed_time_best(const routed_time_ctx *c, uint32_t T, uint32_t form) {
    require_ok(ds4_gpu_begin_commands() && routed_time_call(c, T, form) && ds4_gpu_end_commands() &&
               ds4_gpu_synchronize(), "routed timing warm-up");
    double best = 1e30;
    for (int rep = 0; rep < 5; rep++) {
        const double t0 = bench_now();
        require_ok(ds4_gpu_begin_commands(), "routed timing begin");
        for (int call = 0; call < 10; call++) require_ok(routed_time_call(c, T, form), "routed timing call");
        require_ok(ds4_gpu_end_commands() && ds4_gpu_synchronize(), "routed timing end");
        const double us = (bench_now() - t0) * 1e6 / 10.0;
        if (us < best) best = us;
    }
    return best;
}

static double routed_time_before(const routed_time_ctx *c, uint32_t T, uint32_t form) {
    ds4_gpu_test_set_flags(DS4_GPU_TEST_ROUTED_ROWS_OFF);
    const double us = routed_time_best(c, T, form);
    ds4_gpu_test_set_flags(0u);
    return us;
}

static void routed_time_select(int32_t *sel, uint32_t rows, uint32_t pattern, uint64_t *seed) {
    const uint32_t NE = ROUTED_TIME_NE, S = ROUTED_TIME_SLOTS;
    for (uint32_t t = 0; t < rows; t++) {
        if (pattern == 0u) {
            for (uint32_t s = 0; s < S; s++) sel[t * S + s] = (int32_t)(s * 8u);
        } else if (pattern == 1u) {
            for (uint32_t s = 0; s < S; s++) sel[t * S + s] = (int32_t)((t * S + s) % NE);
        } else {
            int32_t ids[ROUTED_TIME_NE];
            for (uint32_t i = 0; i < NE; i++) ids[i] = (int32_t)i;
            for (uint32_t s = 0; s < S; s++) {
                *seed = *seed * 6364136223846793005ull + 1442695040888963407ull;
                const uint32_t j = s + (uint32_t)((*seed >> 33) % (NE - s));
                const int32_t tmp = ids[s]; ids[s] = ids[j]; ids[j] = tmp;
                sel[t * S + s] = ids[s];
            }
        }
    }
}

static uint32_t routed_time_distinct(const int32_t *sel, uint32_t rows) {
    bool seen[ROUTED_TIME_NE] = {false};
    uint32_t n = 0;
    for (uint32_t i = 0; i < rows * ROUTED_TIME_SLOTS; i++) {
        if (!seen[sel[i]]) { seen[sel[i]] = true; n++; }
    }
    return n;
}

static const char *const routed_time_patterns[] = {"same", "disjoint", "random"};

static bool routed_rows_off_env(void) {
    const char *e = getenv("DS4_METAL_DISABLE_QWEN4_ROUTED_ROWS");
    return e && e[0] && strcmp(e, "0") != 0;
}

static void check_routed_rows(const routed_time_ctx *c) {
    const uint32_t E = 2560u, F = 640u, S = ROUTED_TIME_SLOTS, R = ROUTED_TIME_MAX_ROWS, n_out = S + 1u;
    const uint64_t mid_row = (uint64_t)n_out * F, part_row = (uint64_t)n_out * E;
    const uint64_t xn = (uint64_t)(R + 1u) * E, mn = (uint64_t)(R + 1u) * mid_row, pn = (uint64_t)(R + 1u) * part_row;
    static const char *const arms[] = {"rows placement", "placement before", "rows placement with the ordinary gate/up"};
    require_ok((ds4_gpu_core_moe_routed_rows_disabled() != 0) == routed_rows_off_env(),
               "routed rows: the switch read as DS4_METAL_DISABLE_QWEN4_ROUTED_ROWS sets it");
    float *x = rand_vec(xn, 1.0f), *xt = malloc(xn * sizeof(float));
    float *one_mid = malloc(mn * sizeof(float)), *one_part = malloc(pn * sizeof(float));
    float *want_mid = malloc(mn * sizeof(float)), *want_part = malloc(pn * sizeof(float));
    float *poison_mid = poison_vec(mn), *poison_part = poison_vec(pn);
    int32_t sel[(ROUTED_TIME_MAX_ROWS + 1u) * ROUTED_TIME_SLOTS];
    routed_time_ctx one = *c, rows = *c;
    one.x = upload(NULL, E);
    one.sel = ds4_gpu_tensor_alloc((uint64_t)S * sizeof(int32_t));
    one.mid = upload(NULL, mid_row);
    one.part = upload(NULL, part_row);
    rows.x = upload(NULL, xn);
    rows.sel = ds4_gpu_tensor_alloc(sizeof(sel));
    rows.mid = upload(NULL, mn);
    rows.part = upload(NULL, pn);
    require_ok(xt && one_mid && one_part && want_mid && want_part && one.x && one.sel && one.mid && one.part &&
               rows.x && rows.sel && rows.mid && rows.part, "routed rows: buffers");
    char name[192];
    for (uint32_t p = 0; p < 3u; p++) {
        uint64_t seed = 0x9e3779b97f4a7c15ull;
        routed_time_select(sel, R + 1u, p, &seed);
        require_ok(ds4_gpu_tensor_write(rows.sel, 0, sel, sizeof(sel)), "routed rows: selection");
        for (uint32_t t = 0; t < R; t++) {
            require_ok(ds4_gpu_tensor_write(one.x, 0, x + (uint64_t)t * E, (uint64_t)E * sizeof(float)) &&
                       ds4_gpu_tensor_write(one.sel, 0, sel + t * S, (uint64_t)S * sizeof(int32_t)) &&
                       ds4_gpu_tensor_write(one.mid, 0, poison_mid, mid_row * sizeof(float)) &&
                       ds4_gpu_tensor_write(one.part, 0, poison_part, part_row * sizeof(float)) &&
                       routed_time_call(&one, 1u, 0u) &&
                       ds4_gpu_tensor_read(one.mid, 0, one_mid + (uint64_t)t * mid_row, mid_row * sizeof(float)) &&
                       ds4_gpu_tensor_read(one.part, 0, one_part + (uint64_t)t * part_row, part_row * sizeof(float)),
                       "routed rows: one row alone");
        }
        for (uint32_t T = 2; T <= R; T++) {
            memcpy(xt, x, xn * sizeof(float));
            guard_tail(xt, (uint64_t)T * E, xn, input_guard);
            memcpy(want_mid, poison_mid, mn * sizeof(float));
            memcpy(want_mid, one_mid, (uint64_t)T * mid_row * sizeof(float));
            memcpy(want_part, poison_part, pn * sizeof(float));
            memcpy(want_part, one_part, (uint64_t)T * part_row * sizeof(float));
            require_ok(ds4_gpu_tensor_write(rows.x, 0, xt, xn * sizeof(float)), "routed rows: input");
            for (uint32_t arm = 0; arm < 3u; arm++) {
                if (arm == 2u && !routed_time_direct(T)) continue;
                require_ok(ds4_gpu_tensor_write(rows.mid, 0, poison_mid, mn * sizeof(float)) &&
                           ds4_gpu_tensor_write(rows.part, 0, poison_part, pn * sizeof(float)), "routed rows: poison");
                ds4_gpu_test_set_flags(arm == 1u ? DS4_GPU_TEST_ROUTED_ROWS_OFF : 0u);
                const int ok = routed_time_call(&rows, T, arm == 2u ? 4u : 0u);
                ds4_gpu_test_set_flags(0u);
                require_ok(ok, "routed rows: the rows call");
                snprintf(name, sizeof(name), "routed experts, %u rows, %s experts, %s: gate/up == one row at a time",
                         T, routed_time_patterns[p], arms[arm]);
                check_bits(name, rows.mid, want_mid, mn);
                snprintf(name, sizeof(name), "routed experts, %u rows, %s experts, %s: down == one row at a time",
                         T, routed_time_patterns[p], arms[arm]);
                check_bits(name, rows.part, want_part, pn);
            }
        }
    }
    printf("  routed experts (Q4_K gate/up, MXFP4 down, shared slot), 2 to 8 rows, same/disjoint/random experts, "
           "the rows placement%s and the one before: gate/up and down == one row at a time, rows past the call "
           "untouched\n", ds4_gpu_core_moe_routed_rows_disabled() ? " (switched off: the one before)" : "");
    ds4_gpu_tensor_free(rows.part); ds4_gpu_tensor_free(rows.mid); ds4_gpu_tensor_free(rows.sel);
    ds4_gpu_tensor_free(rows.x); ds4_gpu_tensor_free(one.part); ds4_gpu_tensor_free(one.mid);
    ds4_gpu_tensor_free(one.sel); ds4_gpu_tensor_free(one.x);
    free(poison_part); free(poison_mid); free(want_part); free(want_mid); free(one_part); free(one_mid);
    free(xt); free(x);
}

static void time_routed_experts(const routed_time_ctx *c) {
    const uint32_t E = 2560u, F = 640u, NE = ROUTED_TIME_NE, S = ROUTED_TIME_SLOTS, R = ROUTED_TIME_MAX_ROWS;
    const uint64_t expert_bytes = 2ull * F * (E / 256u * 144u) + (uint64_t)E * (F / 32u * 17u);
    const uint64_t shared_bytes = 2ull * F * (E / 32u * 34u) + (uint64_t)E * (F / 32u * 34u);
    printf("Qwen3.8 routed experts: one row's %u selected experts occupy %.2f MB (Q4_K gate/up and MXFP4 down at "
           "2560 x 640), the shared expert %.2f MB (Q8_0); synthetic weights, %u experts in the arena where the "
           "model has 512; each figure at 2 to 8 rows beside the placement before the rows placement%s\n",
           S, (double)S * (double)expert_bytes / 1e6, (double)shared_bytes / 1e6, NE,
           ds4_gpu_core_moe_routed_rows_disabled() ? " (DS4_METAL_DISABLE_QWEN4_ROUTED_ROWS=1: both are the one before)"
                                                   : "");
    static const uint32_t counts[] = {1u, 2u, 4u, 8u};
    int32_t sel[ROUTED_TIME_MAX_ROWS * ROUTED_TIME_SLOTS];
    for (uint32_t p = 0; p < 3u; p++) {
        uint64_t seed = 0x9e3779b97f4a7c15ull;
        routed_time_select(sel, R, p, &seed);
        require_ok(ds4_gpu_tensor_write(c->sel, 0, sel, sizeof(sel)), "routed timing selection write");
        const double one = routed_time_best(c, 1u, 0u);
        for (uint32_t ci = 0; ci < sizeof(counts) / sizeof(counts[0]); ci++) {
            const uint32_t T = counts[ci];
            const double us = T == 1u ? one : routed_time_best(c, T, 0u);
            char extra[160] = "";
            if (T > 1u) snprintf(extra, sizeof(extra), ", placement before %.1f", routed_time_before(c, T, 0u));
            if (p == 2u) {
                const size_t at = strlen(extra);
                snprintf(extra + at, sizeof(extra) - at, ", %u distinct experts", routed_time_distinct(sel, T));
            }
            if (routed_time_direct(T)) {
                const size_t at = strlen(extra);
                snprintf(extra + at, sizeof(extra) - at, ", gate/up through mv_mid_direct");
            }
            printf("Qwen3.8 routed experts (Q4_K gate/up, MXFP4 down, shared slot), %u row%s, %s experts: %.1f us a "
                   "layer (one row %.1f)%s\n", T, T == 1u ? "" : "s", routed_time_patterns[p], us, one, extra);
        }
        if (p != 2u) continue;
        for (uint32_t ci = 0; ci < sizeof(counts) / sizeof(counts[0]); ci++) {
            const uint32_t T = counts[ci];
            const double slot = routed_time_best(c, T, 0u), routed = routed_time_best(c, T, 1u);
            const double shared = routed_time_best(c, T, 2u), both = routed_time_best(c, T, 3u);
            printf("Qwen3.8 shared expert as slot 11 of the routed kernels, %u row%s, random experts: %.1f us a layer\n",
                   T, T == 1u ? "" : "s", slot);
            printf("Qwen3.8 shared expert through its rows form, %u row%s, random experts: %.1f us a layer (routed "
                   "without the slot %.1f us, shared gate/up/SwiGLU and Q8_0 down rows %.1f us)\n",
                   T, T == 1u ? "" : "s", both, routed, shared);
        }
    }
}

static void direct_rows_select(int32_t *sel, uint32_t rows, uint32_t pattern, uint64_t *seed) {
    const uint32_t NE = ROUTED_TIME_NE, S = ROUTED_TIME_SLOTS;
    if (pattern < 3u) {
        routed_time_select(sel, rows, pattern, seed);
        return;
    }
    if (pattern == 3u) {
        for (uint32_t t = 0; t < rows; t++)
            for (uint32_t s = 0; s < S; s++) sel[t * S + s] = (int32_t)((t * 5u + s) % NE);
        return;
    }
    routed_time_select(sel, rows, 2u, seed);
    for (uint32_t i = 0; i < rows * S; i++) {
        if (i % 3u == 1u) sel[i] = -1;
        else if (i % 7u == 5u) sel[i] = (int32_t)NE;
    }
}

static void check_direct_rows(const routed_time_ctx *c) {
    const uint32_t E = 2560u, F = 640u, NE = ROUTED_TIME_NE, S = ROUTED_TIME_SLOTS, R = ROUTED_TIME_MAX_ROWS;
    const uint64_t mn = (uint64_t)(R + 1u) * (S + 1u) * F;
    static const char *const patterns[] = {"same", "disjoint", "random", "half shared row to row",
                                           "masked (a third -1, some past the experts)"};
    float *poison = poison_vec(mn);
    ds4_gpu_tensor *want = upload(NULL, mn), *got = upload(NULL, mn);
    ds4_gpu_tensor *gsel = ds4_gpu_tensor_alloc((uint64_t)(R + 1u) * S * sizeof(int32_t));
    int32_t sel[(ROUTED_TIME_MAX_ROWS + 1u) * ROUTED_TIME_SLOTS];
    require_ok(gsel != NULL, "direct rows: selection buffer");
    const void *base = c->a->base;
    const uint64_t size = c->a->size;
    char name[224];
    uint64_t compared = 0;
    for (uint32_t p = 0; p < 5u; p++) {
        uint64_t seed = 0x9e3779b97f4a7c15ull;
        direct_rows_select(sel, R + 1u, p, &seed);
        require_ok(ds4_gpu_tensor_write(gsel, 0, sel, sizeof(sel)), "direct rows: selection");
        for (uint32_t T = 2; T <= R; T++) {
            for (uint32_t shared = 0; shared < 2u; shared++) {
                const uint64_t n = (uint64_t)(R + 1u) * (S + shared) * F;
                const uint64_t sg = shared ? c->sg_off : 0u, su = shared ? c->su_off : 0u;
                const uint32_t st = shared ? 8u : UINT32_MAX;
                require_ok(ds4_gpu_tensor_write(want, 0, poison, mn * 4u) &&
                           ds4_gpu_core_moe_mv_mid_tensor(want, c->x, gsel, base, size, c->gate_off, c->up_off, 12u,
                                                          NE, T, S, E, F, sg, su, st),
                           "direct rows: the shipped rows call");
                float *ref = download(want, n);
                for (uint32_t nr = 1; nr <= 2u; nr++) {
                    require_ok(ds4_gpu_tensor_write(got, 0, poison, mn * 4u) &&
                               ds4_gpu_core_moe_mv_mid_direct_rows_tensor(got, c->x, gsel, base, size, c->gate_off,
                                                                          c->up_off, 12u, NE, T, S, E, F, sg, su, st,
                                                                          nr),
                               "direct rows: the candidate call");
                    snprintf(name, sizeof(name), "routed gate/up one walk an expert, %u rows, %s experts, %s, %u "
                             "row%s a simdgroup: mid == the shipped rows call's", T, patterns[p],
                             shared ? "shared slot" : "no shared slot", nr, nr == 1u ? "" : "s");
                    check_bits(name, got, ref, n);
                    compared += n;
                }
                free(ref);
            }
        }
    }
    require_ok(ds4_gpu_tensor_write(got, 0, poison, mn * 4u), "direct rows: decline poison");
    require_ok(!ds4_gpu_core_moe_mv_mid_direct_rows_tensor(got, c->x, gsel, base, size, c->gate_off, c->up_off, 12u,
                                                           NE, 1u, S, E, F, c->sg_off, c->su_off, 8u, 1u) &&
               !ds4_gpu_core_moe_mv_mid_direct_rows_tensor(got, c->x, gsel, base, size, c->gate_off, c->up_off, 12u,
                                                           NE, 9u, S, E, F, c->sg_off, c->su_off, 8u, 1u) &&
               !ds4_gpu_core_moe_mv_mid_direct_rows_tensor(got, c->x, gsel, base, size, c->gate_off, c->up_off, 8u,
                                                           NE, 2u, S, E, F, c->sg_off, c->su_off, 8u, 1u) &&
               !ds4_gpu_core_moe_mv_mid_direct_rows_tensor(got, c->x, gsel, base, size, c->gate_off, c->up_off, 12u,
                                                           NE, 2u, S, E, F, c->sg_off, c->su_off, 8u, 3u),
               "direct rows declines at one row, nine rows, a non-Q4_K gate/up and three rows a simdgroup");
    check_bits("direct rows declined: mid untouched", got, poison, mn);
    printf("  routed gate/up one walk an expert (Q4_K 2560 -> 640, ten slots), 2 to 8 rows, five patterns, with and "
           "without the Q8_0 shared slot, one and two rows a simdgroup: %llu words == the shipped rows call's, rows "
           "past the call untouched; declines at one or nine rows, a non-Q4_K gate/up or three rows a simdgroup\n",
           (unsigned long long)compared);
    ds4_gpu_tensor_free(gsel); ds4_gpu_tensor_free(got); ds4_gpu_tensor_free(want);
    free(poison);
}

static void routed_experts_rows(arena_t *a) {
    const uint32_t E = 2560u, F = 640u, NE = ROUTED_TIME_NE, S = ROUTED_TIME_SLOTS, R = ROUTED_TIME_MAX_ROWS;
    const uint64_t mark = a->used;
    double *sh = NULL;
    routed_time_ctx c = { .a = a };
    c.gate_off = arena_q4_K(a, (uint64_t)NE * F, E, &sh, 0.05f); free(sh);
    c.up_off = arena_q4_K(a, (uint64_t)NE * F, E, &sh, 0.05f); free(sh);
    c.down_off = arena_mxfp4(a, (uint64_t)NE * E, F, &sh); free(sh);
    c.sg_off = arena_q8_0(a, F, E, &sh, 0.05f); free(sh);
    c.su_off = arena_q8_0(a, F, E, &sh, 0.05f); free(sh);
    c.sd_off = arena_q8_0(a, E, F, &sh, 0.05f); free(sh);
    float *x = rand_vec((uint64_t)R * E, 1.0f);
    c.x = upload(x, (uint64_t)R * E);
    free(x);
    c.sel = ds4_gpu_tensor_alloc((uint64_t)R * S * sizeof(int32_t));
    require_ok(c.sel != NULL, "routed timing selection");
    c.mid = upload(NULL, (uint64_t)R * (S + 1u) * F);
    c.part = upload(NULL, (uint64_t)R * (S + 1u) * E);
    c.sh_gate = upload(NULL, (uint64_t)R * F);
    c.sh_up = upload(NULL, (uint64_t)R * F);
    c.sh_mid = upload(NULL, (uint64_t)R * F);
    c.sh_out = upload(NULL, (uint64_t)R * E);
    check_routed_rows(&c);
    check_direct_rows(&c);
    time_routed_experts(&c);
    ds4_gpu_tensor_free(c.sh_out); ds4_gpu_tensor_free(c.sh_mid); ds4_gpu_tensor_free(c.sh_up);
    ds4_gpu_tensor_free(c.sh_gate); ds4_gpu_tensor_free(c.part); ds4_gpu_tensor_free(c.mid);
    ds4_gpu_tensor_free(c.sel); ds4_gpu_tensor_free(c.x);
    require_ok(ds4_gpu_synchronize(), "routed timing done");
    a->used = mark;
}

static void test_moe_mm_tiles_iq2(arena_t *a) {
    const uint32_t T = 641, E = 256, F = 256, NE = 4, slots = 2, n_out = 3, list_cap = T + 7, guard = 16;
    const uint64_t mid_n = (uint64_t)T * n_out * F, part_n = (uint64_t)T * n_out * E;
    const char *env_names[] = {"DS4_QWEN4_MOE_MID_TILES", "DS4_QWEN4_MOE_DOWN_TILES"};
    char *saved_env[3];
    for (uint32_t i = 0; i < 3; i++) {
        const char *names[] = {env_names[0], env_names[1], "DS4_QWEN4_MOE_MM_NAX"};
        const char *v = getenv(names[i]);
        saved_env[i] = v ? strdup(v) : NULL;
        require_ok(!v || saved_env[i] != NULL, "save Q2 tile environment");
    }
    setenv("DS4_QWEN4_MOE_MM_NAX", "0", 1);
    double *gate_shadow, *up_shadow, *down_shadow;
    const uint64_t gate_off = arena_tier(a, 16u, (uint64_t)NE * F, E, &gate_shadow);
    const uint64_t up_off = arena_tier(a, 16u, (uint64_t)NE * F, E, &up_shadow);
    const uint64_t down_off = arena_tier(a, 10u, (uint64_t)NE * E, F, &down_shadow);
    float *x = rand_vec((uint64_t)T * E, 2.0f);
    int32_t *sel = malloc((uint64_t)T * slots * sizeof(int32_t));
    require_ok(sel != NULL, "Q2 tile selection allocation");
    for (uint32_t t = 0; t < T; t++) { sel[t * slots] = 0; sel[t * slots + 1] = (int32_t)(1u + t % 2u); }
    ds4_gpu_tensor *gx = upload(x, (uint64_t)T * E);
    ds4_gpu_tensor *gsel = ds4_gpu_tensor_alloc((uint64_t)T * slots * sizeof(int32_t));
    ds4_gpu_tensor *glists = ds4_gpu_tensor_alloc((uint64_t)NE * list_cap * sizeof(int32_t));
    ds4_gpu_tensor *gcounts = ds4_gpu_tensor_alloc(NE * sizeof(int32_t));
    require_ok(gsel && glists && gcounts && ds4_gpu_tensor_write(gsel, 0, sel, (uint64_t)T * slots * sizeof(int32_t)),
               "Q2 tile routing setup");
    require_ok(ds4_gpu_core_moe_build_lists_tensor(glists, gcounts, gsel, T, slots, NE, list_cap), "Q2 tile frozen lists");
    double *mid_exact = malloc(mid_n * sizeof(double)), *part_exact = malloc(part_n * sizeof(double));
    require_ok(mid_exact && part_exact, "Q2 tile exact reference allocation");
    for (uint32_t t = 0; t < T; t++) {
        for (uint32_t s = 0; s < slots; s++) {
            const uint32_t e = (uint32_t)sel[t * slots + s];
            const float *xr = x + (uint64_t)t * E;
            for (uint32_t f = 0; f < F; f++) {
                const double *gr = gate_shadow + ((uint64_t)e * F + f) * E;
                const double *ur = up_shadow + ((uint64_t)e * F + f) * E;
                double g = 0.0, u = 0.0;
                for (uint32_t k = 0; k < E; k++) { g += gr[k] * (double)xr[k]; u += ur[k] * (double)xr[k]; }
                mid_exact[((uint64_t)t * n_out + s) * F + f] = (g / (1.0 + exp(-g))) * u;
            }
            for (uint32_t d = 0; d < E; d++) {
                const double *dr = down_shadow + ((uint64_t)e * E + d) * F;
                double p = 0.0;
                for (uint32_t k = 0; k < F; k++) p += dr[k] * mid_exact[((uint64_t)t * n_out + s) * F + k];
                part_exact[((uint64_t)t * n_out + s) * E + d] = p;
            }
        }
    }
    ds4_gpu_tensor *gmid = upload(NULL, mid_n + guard);
    ds4_gpu_tensor *gpart = upload(NULL, part_n + guard);
    const float sentinel = -1234.5f;
    float *ref_mid = NULL, *ref_part = NULL;
    const uint32_t nax_levels[] = {0, 1, 2, 5};
    for (uint32_t li = 0; li < sizeof(nax_levels) / sizeof(nax_levels[0]); li++) {
        const uint32_t nax = nax_levels[li];
        char nax_str[4]; snprintf(nax_str, sizeof(nax_str), "%u", nax);
        setenv("DS4_QWEN4_MOE_MM_NAX", nax_str, 1);
        for (uint32_t i = 0; i < 2; i++) setenv(env_names[i], "8", 1);
        require_ok(ds4_gpu_tensor_fill_f32(gmid, sentinel, mid_n + guard) &&
                   ds4_gpu_tensor_fill_f32(gpart, sentinel, part_n + guard), "Q2 tile sentinels");
        char name[96];
        const bool have_nax = ds4_gpu_core_moe_mm_mid_tensor(gmid, gx, glists, gcounts, a->base, a->size, gate_off, up_off,
                                                             16u, NE, T, slots, n_out, E, F, list_cap);
        if (!have_nax && nax != 0) { printf("  Q2 tiles nax=%u: unavailable, skipped\n", nax); continue; }
        require_ok(have_nax, "Q2 tile mid dispatch");
        float *got_mid = download(gmid, mid_n + guard);
        for (uint64_t i = mid_n; i < mid_n + guard; i++) require_ok(got_mid[i] == sentinel, "Q2 tile mid tail guard");
        for (uint32_t t = 0; t < T; t++) for (uint32_t f = 0; f < F; f++)
            require_ok(got_mid[((uint64_t)t * n_out + slots) * F + f] == sentinel, "Q2 tile reserved mid slot");
        double worst = 0.0, scale = 0.0;
        for (uint64_t i = 0; i < mid_n; i++) {
            if (got_mid[i] == sentinel) continue;
            if (ref_mid) { const double d = fabs((double)got_mid[i] - ref_mid[i]); if (d > worst) worst = d; }
            if (fabs(got_mid[i]) > scale) scale = fabs(got_mid[i]);
        }
        double eworst = 0.0, esum = 0.0;
        for (uint64_t i = 0; i < mid_n; i++) {
            if (got_mid[i] == sentinel) continue;
            const double d = fabs((double)got_mid[i] - mid_exact[i]);
            if (d > eworst) eworst = d;
            esum += d;
        }
        printf("  Q2 tiles nax=%u mid vs exact: max=%.3e mean=%.3e\n", nax, eworst, esum / (double)mid_n);
        if (ref_mid) {
            snprintf(name, sizeof(name), "Q2 tile mid nax=%u within 2e-3 of simdgroup", nax);
            require_ok(worst <= 2e-3 * scale, name);
            printf("  Q2 tiles nax=%u mid vs simdgroup: max|d|=%.3e (scale %.3e)\n", nax, worst, scale);
        } else { ref_mid = got_mid; got_mid = NULL; }
        free(got_mid);
        require_ok(ds4_gpu_core_moe_mm_down_tensor(gpart, gmid, glists, gcounts, a->base, a->size, down_off,
                                                    10u, NE, T, slots, n_out, F, E, list_cap), "Q2 tile down dispatch");
        float *got_part = download(gpart, part_n + guard);
        for (uint64_t i = part_n; i < part_n + guard; i++) require_ok(got_part[i] == sentinel, "Q2 tile down tail guard");
        worst = 0.0; scale = 0.0;
        for (uint64_t i = 0; i < part_n; i++) {
            if (got_part[i] == sentinel) continue;
            if (ref_part) { const double d = fabs((double)got_part[i] - ref_part[i]); if (d > worst) worst = d; }
            if (fabs(got_part[i]) > scale) scale = fabs(got_part[i]);
        }
        eworst = 0.0; esum = 0.0;
        for (uint64_t i = 0; i < part_n; i++) {
            if (got_part[i] == sentinel) continue;
            const double d = fabs((double)got_part[i] - part_exact[i]);
            if (d > eworst) eworst = d;
            esum += d;
        }
        printf("  Q2 tiles nax=%u down vs exact: max=%.3e mean=%.3e\n", nax, eworst, esum / (double)part_n);
        if (ref_part) {
            snprintf(name, sizeof(name), "Q2 tile down nax=%u within 2e-3 of simdgroup", nax);
            require_ok(worst <= 2e-3 * scale, name);
            printf("  Q2 tiles nax=%u down vs simdgroup: max|d|=%.3e (scale %.3e)\n", nax, worst, scale);
        } else { ref_part = got_part; got_part = NULL; }
        free(got_part);
    }
    for (uint32_t i = 0; i < 3; i++) {
        const char *names[] = {env_names[0], env_names[1], "DS4_QWEN4_MOE_MM_NAX"};
        if (saved_env[i]) { setenv(names[i], saved_env[i], 1); free(saved_env[i]); } else unsetenv(names[i]);
    }
    free(x); free(sel); free(mid_exact); free(part_exact); free(ref_mid); free(ref_part); free(gate_shadow); free(up_shadow); free(down_shadow);
    ds4_gpu_tensor_free(gx); ds4_gpu_tensor_free(gsel); ds4_gpu_tensor_free(glists); ds4_gpu_tensor_free(gcounts);
    ds4_gpu_tensor_free(gmid); ds4_gpu_tensor_free(gpart);
}

static void test_moe_mm_tiles_exact(arena_t *a, uint32_t down_type) {
    const uint32_t T = 641, E = 256, F = 256, NE = 4, slots = 2, n_out = 3, list_cap = T + 7, guard = 16;
    const uint64_t mid_n = (uint64_t)T * n_out * F, part_n = (uint64_t)T * n_out * E;
    const char *env_names[] = {"DS4_QWEN4_MOE_MID_TILES", "DS4_QWEN4_MOE_DOWN_TILES", "DS4_QWEN4_MOE_MM_NAX"};
    char *saved_env[3];
    for (uint32_t i = 0; i < 3; i++) {
        const char *v = getenv(env_names[i]);
        saved_env[i] = v ? strdup(v) : NULL;
        require_ok(!v || saved_env[i] != NULL, "save MoE tile caps environment");
    }
    setenv("DS4_QWEN4_MOE_MM_NAX", "0", 1);
    double *gate_shadow, *up_shadow, *down_shadow;
    const uint64_t gate_off = arena_q4_K(a, (uint64_t)NE * F, E, &gate_shadow, 0.05f);
    const uint64_t up_off = arena_q4_K(a, (uint64_t)NE * F, E, &up_shadow, 0.05f);
    const uint64_t down_off = arena_tier(a, down_type, (uint64_t)NE * E, F, &down_shadow);
    float *x = rand_vec((uint64_t)T * E, 2.0f);
    int32_t *sel = malloc((uint64_t)T * slots * sizeof(int32_t));
    require_ok(sel != NULL, "MoE tile caps selection allocation");
    for (uint32_t t = 0; t < T; t++) { sel[t * slots] = 0; sel[t * slots + 1] = (int32_t)(1u + t % 2u); }
    ds4_gpu_tensor *gx = upload(x, (uint64_t)T * E);
    ds4_gpu_tensor *gsel = ds4_gpu_tensor_alloc((uint64_t)T * slots * sizeof(int32_t));
    ds4_gpu_tensor *glists = ds4_gpu_tensor_alloc((uint64_t)NE * list_cap * sizeof(int32_t));
    ds4_gpu_tensor *gcounts = ds4_gpu_tensor_alloc(NE * sizeof(int32_t));
    require_ok(gsel && glists && gcounts && ds4_gpu_tensor_write(gsel, 0, sel, (uint64_t)T * slots * sizeof(int32_t)),
               "MoE tile caps routing setup");
    require_ok(ds4_gpu_core_moe_build_lists_tensor(glists, gcounts, gsel, T, slots, NE, list_cap), "MoE tile caps frozen lists");
    int32_t counts[4];
    require_ok(ds4_gpu_tensor_read(gcounts, 0, counts, sizeof(counts)), "MoE tile caps counts read");
    require_ok(counts[0] == (int32_t)T && counts[1] == (int32_t)((T + 1u) / 2u) && counts[2] == (int32_t)(T / 2u) && counts[3] == 0,
               "MoE tile caps hot, partial, and empty experts");
    double *mid_exact = NULL, *part_exact = NULL;
    if (down_type == 39u) {
        mid_exact = malloc((uint64_t)T * n_out * F * sizeof(double));
        part_exact = malloc(part_n * sizeof(double));
        require_ok(mid_exact && part_exact, "MoE nax exact reference allocation");
        for (uint32_t t = 0; t < T; t++) {
            for (uint32_t s = 0; s < slots; s++) {
                const uint32_t e = (uint32_t)sel[t * slots + s];
                const float *xr = x + (uint64_t)t * E;
                for (uint32_t f = 0; f < F; f++) {
                    const double *gr = gate_shadow + ((uint64_t)e * F + f) * E;
                    const double *ur = up_shadow + ((uint64_t)e * F + f) * E;
                    double g = 0.0, u = 0.0;
                    for (uint32_t k = 0; k < E; k++) { g += gr[k] * (double)xr[k]; u += ur[k] * (double)xr[k]; }
                    mid_exact[((uint64_t)t * n_out + s) * F + f] = (g / (1.0 + exp(-g))) * u;
                }
                for (uint32_t d = 0; d < E; d++) {
                    const double *dr = down_shadow + ((uint64_t)e * E + d) * F;
                    double p = 0.0;
                    for (uint32_t k = 0; k < F; k++) p += dr[k] * mid_exact[((uint64_t)t * n_out + s) * F + k];
                    part_exact[((uint64_t)t * n_out + s) * E + d] = p;
                }
            }
        }
    }
    ds4_gpu_tensor *gmid = upload(NULL, mid_n + guard);
    ds4_gpu_tensor *gpart = upload(NULL, part_n + guard);
    float *ref_mid = NULL, *ref_part = NULL;
    const float sentinel = -1234.5f;
    const uint32_t caps[] = {8, 1, 16, 32};
    for (uint32_t mode = 0; mode < sizeof(caps) / sizeof(caps[0]); mode++) {
        char value[16];
        snprintf(value, sizeof(value), "%u", caps[mode]);
        for (uint32_t i = 0; i < 2; i++) setenv(env_names[i], value, 1);
        require_ok(ds4_gpu_tensor_fill_f32(gmid, sentinel, mid_n + guard) &&
                   ds4_gpu_tensor_fill_f32(gpart, sentinel, part_n + guard), "MoE tile caps sentinels");
        require_ok(ds4_gpu_core_moe_mm_mid_tensor(gmid, gx, glists, gcounts, a->base, a->size, gate_off, up_off,
                                                12u, NE, T, slots, n_out, E, F, list_cap), "MoE tile caps mid dispatch");
        float *got_mid = download(gmid, mid_n + guard);
        for (uint64_t i = mid_n; i < mid_n + guard; i++) require_ok(got_mid[i] == sentinel, "MoE tile caps mid tail guard");
        for (uint32_t t = 0; t < T; t++) for (uint32_t f = 0; f < F; f++)
            require_ok(got_mid[((uint64_t)t * n_out + slots) * F + f] == sentinel, "MoE tile caps reserved mid slot");
        char name[128];
        snprintf(name, sizeof(name), "MoE tile caps mid T=%u down=%u cap=%u", T, down_type, caps[mode]);
        if (mode == 0) {
            ref_mid = got_mid; check_exact_f32(name, ref_mid, ref_mid, mid_n);
            uint64_t h = 1469598103934665603ull;
            for (uint64_t i = 0; i < mid_n; i++) { uint32_t u; memcpy(&u, &got_mid[i], 4); h = (h ^ u) * 1099511628211ull; }
            if (mid_exact) {
                double eworst = 0.0, esum = 0.0;
                for (uint64_t i = 0; i < mid_n; i++) {
                    if (ref_mid[i] == sentinel) continue;
                    const double d = fabs((double)ref_mid[i] - mid_exact[i]);
                    if (d > eworst) eworst = d;
                    esum += d;
                }
                printf("  MoE simdgroup mid vs exact: max=%.3e mean=%.3e\n", eworst, esum / (double)mid_n);
            }
        }
        else { check_exact_f32(name, got_mid, ref_mid, mid_n + guard); free(got_mid); }
        require_ok(ds4_gpu_core_moe_mm_down_tensor(gpart, gmid, glists, gcounts, a->base, a->size, down_off,
                                                 down_type, NE, T, slots, n_out, F, E, list_cap), "MoE tile caps down dispatch");
        float *got_part = download(gpart, part_n + guard);
        for (uint64_t i = part_n; i < part_n + guard; i++) require_ok(got_part[i] == sentinel, "MoE tile caps down tail guard");
        for (uint32_t t = 0; t < T; t++) for (uint32_t e = 0; e < E; e++)
            require_ok(got_part[((uint64_t)t * n_out + slots) * E + e] == sentinel, "MoE tile caps reserved down slot");
        snprintf(name, sizeof(name), "MoE tile caps down T=%u type=%u cap=%u", T, down_type, caps[mode]);
        if (mode == 0) {
            ref_part = got_part; check_exact_f32(name, ref_part, ref_part, part_n);
            uint64_t h = 1469598103934665603ull;
            for (uint64_t i = 0; i < part_n; i++) { uint32_t u; memcpy(&u, &got_part[i], 4); h = (h ^ u) * 1099511628211ull; }
            if (part_exact) {
                double eworst = 0.0, esum = 0.0;
                for (uint64_t i = 0; i < part_n; i++) {
                    if (ref_part[i] == sentinel) continue;
                    const double d = fabs((double)ref_part[i] - part_exact[i]);
                    if (d > eworst) eworst = d;
                    esum += d;
                }
                printf("  MoE simdgroup down vs exact: max=%.3e mean=%.3e\n", eworst, esum / (double)part_n);
            }
        }
        else { check_exact_f32(name, got_part, ref_part, part_n + guard); free(got_part); }
    }
    {
        for (uint32_t i = 0; i < 2; i++) setenv(env_names[i], "8", 1);
        setenv("DS4_QWEN4_MOE_MID_NT", "8", 1);
        setenv("DS4_QWEN4_MOE_TAILS", "1", 1);
        require_ok(ds4_gpu_tensor_fill_f32(gmid, sentinel, mid_n + guard), "MoE mid nt8 sentinels");
        require_ok(ds4_gpu_core_moe_mm_mid_tensor(gmid, gx, glists, gcounts, a->base, a->size, gate_off, up_off,
                                                12u, NE, T, slots, n_out, E, F, list_cap), "MoE mid nt8 dispatch");
        float *got_mid = download(gmid, mid_n + guard);
        check_exact_f32("MoE mid nt8", got_mid, ref_mid, mid_n + guard);
        free(got_mid);
        unsetenv("DS4_QWEN4_MOE_MID_NT");
        unsetenv("DS4_QWEN4_MOE_TAILS");
    }
    if (down_type == 39u) for (uint32_t nax = 1; nax <= 5; nax++) {
        char nax_str[4]; snprintf(nax_str, sizeof(nax_str), "%u", nax);
        for (uint32_t i = 0; i < 2; i++) setenv(env_names[i], "8", 1);
        setenv("DS4_QWEN4_MOE_MM_NAX", nax_str, 1);
        require_ok(ds4_gpu_tensor_fill_f32(gmid, sentinel, mid_n + guard) &&
                   ds4_gpu_tensor_fill_f32(gpart, sentinel, part_n + guard), "MoE nax sentinels");
        if (ds4_gpu_core_moe_mm_mid_tensor(gmid, gx, glists, gcounts, a->base, a->size, gate_off, up_off,
                                            12u, NE, T, slots, n_out, E, F, list_cap)) {
            float *got_mid = download(gmid, mid_n + guard);
            double worst = 0.0, scale = 0.0;
            for (uint64_t i = 0; i < mid_n; i++) {
                if (ref_mid[i] == sentinel) continue;
                const double d = fabs((double)got_mid[i] - ref_mid[i]);
                if (d > worst) worst = d;
                if (fabs(ref_mid[i]) > scale) scale = fabs(ref_mid[i]);
            }
            for (uint64_t i = mid_n; i < mid_n + guard; i++) require_ok(got_mid[i] == sentinel, "MoE nax mid tail guard");
            require_ok(worst <= 2e-3 * scale, "MoE nax mid within 2e-3 of the simdgroup tiles");
            {
                uint64_t h = 1469598103934665603ull;
                for (uint64_t i = 0; i < mid_n; i++) { uint32_t u; memcpy(&u, &got_mid[i], 4); h = (h ^ u) * 1099511628211ull; }
                printf("  MoE nax=%u mid: max|d|=%.3e (scale %.3e) hash=%016llx\n", nax, worst, scale, (unsigned long long)h);
            }
            {
                double eworst = 0.0, esum = 0.0;
                for (uint64_t i = 0; i < mid_n; i++) {
                    if (ref_mid[i] == sentinel) continue;
                    const double d = fabs((double)got_mid[i] - mid_exact[i]);
                    if (d > eworst) eworst = d;
                    esum += d;
                }
                printf("  MoE nax=%u mid vs exact: max=%.3e mean=%.3e\n", nax, eworst, esum / (double)mid_n);
            }
            require_ok(ds4_gpu_core_moe_mm_down_tensor(gpart, gmid, glists, gcounts, a->base, a->size, down_off,
                                                     down_type, NE, T, slots, n_out, F, E, list_cap), "MoE nax down dispatch");
            float *got_part = download(gpart, part_n + guard);
            worst = 0.0; scale = 0.0;
            for (uint64_t i = 0; i < part_n; i++) {
                if (ref_part[i] == sentinel) continue;
                const double d = fabs((double)got_part[i] - ref_part[i]);
                if (d > worst) worst = d;
                if (fabs(ref_part[i]) > scale) scale = fabs(ref_part[i]);
            }
            for (uint64_t i = part_n; i < part_n + guard; i++) require_ok(got_part[i] == sentinel, "MoE nax down tail guard");
            require_ok(worst <= 2e-3 * scale, "MoE nax down within 2e-3 of the simdgroup tiles");
            {
                uint64_t h = 1469598103934665603ull;
                for (uint64_t i = 0; i < part_n; i++) { uint32_t u; memcpy(&u, &got_part[i], 4); h = (h ^ u) * 1099511628211ull; }
                printf("  MoE nax=%u down: max|d|=%.3e (scale %.3e) hash=%016llx\n", nax, worst, scale, (unsigned long long)h);
            }
            {
                double eworst = 0.0, esum = 0.0;
                for (uint64_t i = 0; i < part_n; i++) {
                    if (ref_part[i] == sentinel) continue;
                    const double d = fabs((double)got_part[i] - part_exact[i]);
                    if (d > eworst) eworst = d;
                    esum += d;
                }
                printf("  MoE nax=%u down vs exact: max=%.3e mean=%.3e\n", nax, eworst, esum / (double)part_n);
            }
            free(got_mid); free(got_part);
        } else {
            printf("  MoE nax: tensor API unavailable, skipped\n");
        }
        unsetenv("DS4_QWEN4_MOE_MM_NAX");
    }
    if (down_type == 39u) {
        double *dgs, *dus;
        const uint64_t dgate_off = arena_q4_K_dyadic(a, (uint64_t)NE * F, E, &dgs);
        const uint64_t dup_off = arena_q4_K_dyadic(a, (uint64_t)NE * F, E, &dus);
        double *dmid = malloc((uint64_t)T * n_out * F * sizeof(double));
        require_ok(dmid != NULL, "MoE dyadic reference allocation");
        for (uint32_t t = 0; t < T; t++) {
            for (uint32_t s = 0; s < slots; s++) {
                const uint32_t e2 = (uint32_t)sel[t * slots + s];
                const float *xr = x + (uint64_t)t * E;
                for (uint32_t f = 0; f < F; f++) {
                    const double *gr = dgs + ((uint64_t)e2 * F + f) * E;
                    const double *ur = dus + ((uint64_t)e2 * F + f) * E;
                    double g = 0.0, u = 0.0;
                    for (uint32_t k = 0; k < E; k++) { g += gr[k] * (double)xr[k]; u += ur[k] * (double)xr[k]; }
                    dmid[((uint64_t)t * n_out + s) * F + f] = (g / (1.0 + exp(-g))) * u;
                }
            }
        }
        for (uint32_t level = 0; level < 3; level++) {
            double eworst = 0.0, esum = 0.0;
            setenv("DS4_QWEN4_MOE_MM_NAX", level == 0 ? "0" : level == 1 ? "2" : "5", 1);
            require_ok(ds4_gpu_tensor_fill_f32(gmid, sentinel, mid_n + guard), "MoE dyadic sentinels");
            require_ok(ds4_gpu_core_moe_mm_mid_tensor(gmid, gx, glists, gcounts, a->base, a->size, dgate_off, dup_off,
                                                    12u, NE, T, slots, n_out, E, F, list_cap), "MoE dyadic mid dispatch");
            float *got = download(gmid, mid_n + guard);
            for (uint64_t i = 0; i < mid_n; i++) {
                if (ref_mid[i] == sentinel) continue;
                const double d = fabs((double)got[i] - dmid[i]);
                if (d > eworst) eworst = d;
                esum += d;
            }
            printf("  MoE dyadic mid %s: max=%.3e mean=%.3e\n",
                   level == 0 ? "simdgroup" : level == 1 ? "nax=2" : "nax=5", eworst, esum / (double)mid_n);
            free(got);
        }
        unsetenv("DS4_QWEN4_MOE_MM_NAX");
        free(dmid); free(dgs); free(dus);
    }
    printf("  MoE tile caps T=%u Q4_K/%s: caps 1,16,32 and 64-token gate/up tiles byte-exact mid/down vs cap8\n",
           T, down_type == 39u ? "mxfp4" : "q8_0");
    for (uint32_t i = 0; i < 3; i++) {
        if (saved_env[i]) setenv(env_names[i], saved_env[i], 1); else unsetenv(env_names[i]);
        free(saved_env[i]);
    }
    free(ref_part); free(ref_mid); free(sel); free(x);
    free(gate_shadow); free(up_shadow); free(down_shadow); free(mid_exact); free(part_exact);
    ds4_gpu_tensor_free(gpart); ds4_gpu_tensor_free(gmid); ds4_gpu_tensor_free(gcounts);
    ds4_gpu_tensor_free(glists); ds4_gpu_tensor_free(gsel); ds4_gpu_tensor_free(gx);
}

static void test_mtp(arena_t *a, uint32_t E, uint32_t hc) {
    double *g_e, *g_h;
    const uint64_t g_e_off = arena_f32(a, E, &g_e, 0.5f, 1.5f);
    const uint64_t g_h_off = arena_f32(a, (uint64_t)hc * E, &g_h, 0.5f, 1.5f);
    float *e = rand_vec(E, 1.0f);
    float *R = rand_vec((uint64_t)hc * E, 1.0f);
    float *proj = rand_vec((uint64_t)(hc + 1u) * E, 1.0f);
    double *cat = calloc((uint64_t)(hc + 1u) * 2u * E, sizeof(double));
    double *R_ref = malloc((uint64_t)hc * E * sizeof(double));
    const double eps = 1e-6;
    double ss = 0.0;
    for (uint32_t i = 0; i < E; i++) ss += (double)e[i] * e[i];
    double inv = 1.0 / sqrt(ss / E + eps);
    for (uint32_t i = 0; i < E; i++) cat[i] = e[i] * inv * g_e[i];
    double full = 0.0;
    for (uint32_t i = 0; i < hc * E; i++) full += (double)R[i] * R[i];
    inv = 1.0 / sqrt(full / ((double)hc * E) + eps);
    for (uint32_t s = 0; s < hc; s++) {
        for (uint32_t i = 0; i < E; i++) {
            cat[(uint64_t)(s + 1u) * 2u * E + E + i] = R[s * E + i] * inv * g_h[s * E + i];
            R_ref[s * E + i] = (double)proj[i] + proj[(s + 1u) * E + i];
        }
    }
    ds4_gpu_tensor *ge = upload(e, E);
    ds4_gpu_tensor *gR = upload(R, (uint64_t)hc * E);
    ds4_gpu_tensor *gcat = upload(NULL, (uint64_t)(hc + 1u) * 2u * E);
    ds4_gpu_tensor *gproj = upload(proj, (uint64_t)(hc + 1u) * E);
    ds4_gpu_tensor *gout = upload(NULL, (uint64_t)hc * E);
    require_ok(ds4_gpu_qwen4_mtp_stage_tensor(gcat, ge, gR, a->base, a->size, g_e_off, g_h_off, E, hc, (float)eps), "mtp stage");
    require_ok(ds4_gpu_qwen4_mtp_combine_tensor(gout, gproj, E, hc), "mtp combine");
    char name[96];
    snprintf(name, sizeof(name), "mtp stage E=%u hc=%u", E, hc);
    check_tensor(name, gcat, cat, (uint64_t)(hc + 1u) * 2u * E, 1e-5);
    snprintf(name, sizeof(name), "mtp combine E=%u hc=%u", E, hc);
    check_tensor(name, gout, R_ref, (uint64_t)hc * E, 1e-6);
    ds4_gpu_tensor_free(gout); ds4_gpu_tensor_free(gproj); ds4_gpu_tensor_free(gcat); ds4_gpu_tensor_free(gR); ds4_gpu_tensor_free(ge);
    free(R_ref); free(cat); free(proj); free(R); free(e); free(g_e); free(g_h);
}

static void test_gdn_prefill_dispatch(void) {
    const uint32_t Hk = 16u, Hv = 48u, D = 128u;
    const uint64_t C = (2u * Hk + Hv) * D, V = Hv * D, S = V * D;
    for (uint32_t T = 8191u; T <= 8193u; T++) {
        float *qkv = rand_vec(T * C, 0.05f);
        float *initial = rand_vec(S, 0.01f);
        ds4_gpu_tensor *gqkv = upload(qkv, T * C);
        ds4_gpu_tensor *ga = upload(NULL, (uint64_t)T * Hv);
        ds4_gpu_tensor *gb = upload(NULL, (uint64_t)T * Hv);
        ds4_gpu_tensor *gs = upload(initial, S);
        ds4_gpu_tensor *go = upload(NULL, T * V);
        ds4_gpu_tensor *gsnap = upload(NULL, S);
        require_ok(ds4_gpu_tensor_fill_f32(ga, 0.95f, (uint64_t)T * Hv) &&
                   ds4_gpu_tensor_fill_f32(gb, 0.25f, (uint64_t)T * Hv), "GDN prefill gates");
        free(qkv);
        float *ref_out = NULL, *ref_state = NULL, *ref_snap = NULL;
        for (uint32_t mode = 0; mode < 2u; mode++) {
            require_ok(ds4_gpu_tensor_write(gs, 0, initial, S * sizeof(float)), "GDN prefill reset");
            const uint32_t chunk = mode == 0u ? T - 2u : T;
            for (uint32_t pos = 0; pos < T; pos += chunk) {
                const uint32_t n = T - pos < chunk ? T - pos : chunk;
                ds4_gpu_tensor *q = ds4_gpu_tensor_view(gqkv, pos * C * sizeof(float), n * C * sizeof(float));
                ds4_gpu_tensor *a = ds4_gpu_tensor_view(ga, (uint64_t)pos * Hv * sizeof(float), (uint64_t)n * Hv * sizeof(float));
                ds4_gpu_tensor *b = ds4_gpu_tensor_view(gb, (uint64_t)pos * Hv * sizeof(float), (uint64_t)n * Hv * sizeof(float));
                ds4_gpu_tensor *o = ds4_gpu_tensor_view(go, pos * V * sizeof(float), n * V * sizeof(float));
                require_ok(q && a && b && o, "GDN prefill views");
                require_ok(ds4_gpu_qwen4_gdn_scan_tensor(o, gs, q, a, b, n, Hk, Hv, D,
                                                       pos == 0u ? gsnap : NULL, 0u, NULL, 0u, NULL, 0u), "GDN prefill scan");
                ds4_gpu_tensor_free(q); ds4_gpu_tensor_free(a);
                ds4_gpu_tensor_free(b); ds4_gpu_tensor_free(o);
            }
            float *out = download(go, T * V), *state = download(gs, S), *snap = download(gsnap, S);
            if (mode == 0u) {
                ref_out = out; ref_state = state; ref_snap = snap;
            } else {
                require_ok(memcmp(out, ref_out, T * V * sizeof(float)) == 0 &&
                           memcmp(state, ref_state, S * sizeof(float)) == 0 &&
                           memcmp(snap, ref_snap, S * sizeof(float)) == 0,
                           "GDN prefill byte-exact output/state/snapshot");
                free(out); free(state); free(snap);
            }
        }
        printf("  GDN prefill T=%u: byte-exact split/batch output, state and snapshot\n", T);
        free(ref_out); free(ref_state); free(ref_snap); free(initial);
        ds4_gpu_tensor_free(gqkv); ds4_gpu_tensor_free(ga); ds4_gpu_tensor_free(gb);
        ds4_gpu_tensor_free(gs); ds4_gpu_tensor_free(go); ds4_gpu_tensor_free(gsnap);
    }
}

static double bench_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static double bench_hc_norm_reuse_batch(arena_t *a, uint32_t type, uint32_t T,
                                       uint64_t gamma_off, uint64_t inject_off,
                                       ds4_gpu_tensor *gR, ds4_gpu_tensor *gxn,
                                       ds4_gpu_tensor *ginj, uint32_t mode, uint32_t calls) {
    require_ok(setenv("DS4_QWEN4_HC_NORM_REUSE", mode ? "1" : "0", 1) == 0, "select timed HC norm kernel");
    const double t0 = bench_now();
    require_ok(ds4_gpu_begin_commands(), "HC norm timing batch begin");
    for (uint32_t i = 0; i < calls; i++) {
        require_ok(ds4_gpu_qwen4_hc_norm_tensor(gxn, ginj, gR, a->base, a->size,
                   gamma_off, inject_off, type, T, 2560u, 4u, 4u, 1e-6f, NULL), "timed HC norm dispatch");
    }
    require_ok(ds4_gpu_end_commands(), "HC norm timing batch end and wait");
    return 1e6 * (bench_now() - t0) / calls;
}

static double hc_norm_median7(const double *samples) {
    double sorted[7];
    memcpy(sorted, samples, sizeof(sorted));
    for (uint32_t i = 1; i < 7; i++) {
        const double value = sorted[i];
        uint32_t j = i;
        while (j && sorted[j - 1u] > value) { sorted[j] = sorted[j - 1u]; j--; }
        sorted[j] = value;
    }
    return sorted[3];
}

static double bench_hc_quad_batch(arena_t *a, uint64_t up_off,
                                  ds4_gpu_tensor *out, ds4_gpu_tensor *xn,
                                  ds4_gpu_tensor *lo,
                                  ds4_gpu_tensor *out_pair[2],
                                  ds4_gpu_tensor *xn_pair[2],
                                  ds4_gpu_tensor *lo_pair[2],
                                  uint32_t quad, uint32_t calls) {
    require_ok(setenv("DS4_QWEN4_HC_QUAD", quad ? "1" : "0", 1) == 0,
               "select timed HC quad kernel");
    const double t0 = bench_now();
    require_ok(ds4_gpu_begin_commands(), "HC quad timing batch begin");
    for (uint32_t i = 0; i < calls; i++) {
        if (quad) {
            require_ok(ds4_gpu_qwen4_hc_gate_mix_tensor(
                out, xn, lo, a->base, a->size, up_off,
                1u, 4u, 2560u, 4u, 320u), "timed HC quad dispatch");
        } else {
            for (uint32_t sub = 0; sub < 2u; sub++) {
                require_ok(ds4_gpu_qwen4_hc_gate_mix_tensor(
                    out_pair[sub], xn_pair[sub], lo_pair[sub],
                    a->base, a->size, up_off,
                    1u, 2u, 2560u, 4u, 320u), "timed HC pair dispatch");
            }
        }
    }
    require_ok(ds4_gpu_end_commands(), "HC quad timing batch end and wait");
    return 1e6 * (bench_now() - t0) / calls;
}

static void bench_hc_quad(arena_t *a) {
    const char *value = getenv("DS4_QWEN4_HC_QUAD");
    char *saved = value ? strdup(value) : NULL;
    require_ok(!value || saved != NULL, "save HC quad timing environment");
    double *shadow = NULL;
    const uint64_t up_off = arena_f16(a, 10240ull * 320ull, &shadow, 0.05f);
    free(shadow);
    float *x = rand_vec(4ull * 10240ull, 1.0f);
    float *l = rand_vec(4ull * 320ull, 6.0f);
    ds4_gpu_tensor *xn = upload(x, 4ull * 10240ull);
    ds4_gpu_tensor *lo = upload(l, 4ull * 320ull);
    ds4_gpu_tensor *out = upload(NULL, 4ull * 2560ull);
    free(l); free(x);
    ds4_gpu_tensor *xn_pair[2], *lo_pair[2], *out_pair[2];
    for (uint32_t sub = 0; sub < 2u; sub++) {
        xn_pair[sub] = ds4_gpu_tensor_view(xn, (uint64_t)sub * 2u * 10240u * sizeof(float),
                                           2ull * 10240ull * sizeof(float));
        lo_pair[sub] = ds4_gpu_tensor_view(lo, (uint64_t)sub * 2u * 320u * sizeof(float),
                                           2ull * 320ull * sizeof(float));
        out_pair[sub] = ds4_gpu_tensor_view(out, (uint64_t)sub * 2u * 2560u * sizeof(float),
                                            2ull * 2560ull * sizeof(float));
        require_ok(xn_pair[sub] && lo_pair[sub] && out_pair[sub], "HC quad timing views");
    }
    const uint32_t calls = 200u;
    for (uint32_t mode = 0; mode < 2u; mode++)
        (void)bench_hc_quad_batch(a, up_off, out, xn, lo, out_pair, xn_pair, lo_pair, mode, calls);
    double samples[2][7];
    for (uint32_t rep = 0; rep < 7u; rep++) for (uint32_t order = 0; order < 2u; order++) {
        const uint32_t mode = (rep + order) & 1u;
        samples[mode][rep] = bench_hc_quad_batch(
            a, up_off, out, xn, lo, out_pair, xn_pair, lo_pair, mode, calls);
    }
    const double pair = hc_norm_median7(samples[0]);
    const double quad = hc_norm_median7(samples[1]);
    printf("HC gate/mix T=4 production shape: paired2+2=%.3f us quad=%.3f us speedup=%+.2f%%\n",
           pair, quad, 100.0 * (pair / quad - 1.0));
    for (uint32_t mode = 0; mode < 2u; mode++) {
        printf("  %s samples_us:", mode ? "quad" : "paired2+2");
        for (uint32_t rep = 0; rep < 7u; rep++) printf(" %.3f", samples[mode][rep]);
        printf("\n");
    }
    for (uint32_t sub = 0; sub < 2u; sub++) {
        ds4_gpu_tensor_free(out_pair[sub]);
        ds4_gpu_tensor_free(lo_pair[sub]);
        ds4_gpu_tensor_free(xn_pair[sub]);
    }
    ds4_gpu_tensor_free(out); ds4_gpu_tensor_free(lo); ds4_gpu_tensor_free(xn);
    require_ok(saved ? setenv("DS4_QWEN4_HC_QUAD", saved, 1) == 0
                     : unsetenv("DS4_QWEN4_HC_QUAD") == 0,
               "restore HC quad timing environment");
    free(saved);
}

static void bench_hc_norm_reuse(arena_t *a) {
    const char *value = getenv("DS4_QWEN4_HC_NORM_REUSE");
    char *saved = value ? strdup(value) : NULL;
    require_ok(!value || saved != NULL, "save HC norm timing environment");
    const uint32_t types[] = {0u, 1u, 8u}, tokens[] = {33u, 128u, 512u, 1024u, 2048u, 4096u, 8192u};
    const uint64_t dim = 2560u * 4u;
    printf("HC norm timing: E=2560 hc=4 inject=4; microseconds/call including batch encoding and final GPU wait\n");
    for (uint32_t type_index = 0; type_index < 3; type_index++) {
        const uint32_t type = types[type_index];
        double *shadow;
        const uint64_t gamma_off = arena_f32(a, dim, &shadow, 0.5f, 1.5f);
        free(shadow);
        const uint64_t inject_off = type == 8u ? arena_q8_0(a, 4u, dim, &shadow, 0.05f)
                                  : type == 1u ? arena_f16(a, 4u * dim, &shadow, 0.05f)
                                               : arena_f32(a, 4u * dim, &shadow, -0.05f, 0.05f);
        free(shadow);
        for (uint32_t size = 0; size < sizeof(tokens) / sizeof(tokens[0]); size++) {
            const uint32_t T = tokens[size], calls = T < 512u ? 32u : T < 8192u ? 8u : 2u;
            float *R = rand_vec((uint64_t)T * dim, 1.0f);
            ds4_gpu_tensor *gR = upload(R, (uint64_t)T * dim);
            ds4_gpu_tensor *gxn = upload(NULL, (uint64_t)T * dim);
            ds4_gpu_tensor *ginj = upload(NULL, (uint64_t)T * 4u * DS4_QWEN4_HC_CHUNKS * 4u);
            free(R);
            for (uint32_t mode = 0; mode < 2; mode++) {
                (void)bench_hc_norm_reuse_batch(a, type, T, gamma_off, inject_off, gR, gxn, ginj, mode, calls);
            }
            double samples[2][7];
            for (uint32_t rep = 0; rep < 7; rep++) for (uint32_t order = 0; order < 2; order++) {
                const uint32_t mode = (rep + order) & 1u;
                samples[mode][rep] = bench_hc_norm_reuse_batch(a, type, T, gamma_off, inject_off,
                                                              gR, gxn, ginj, mode, calls);
            }
            const double baseline = hc_norm_median7(samples[0]), reuse = hc_norm_median7(samples[1]);
            printf("  HC norm timing type=%u T=%u calls=%u median baseline=%.3f us reuse=%.3f us speedup=%+.2f%%\n",
                   type, T, calls, baseline, reuse, 100.0 * (baseline / reuse - 1.0));
            for (uint32_t mode = 0; mode < 2; mode++) {
                printf("    %s samples_us:", mode ? "reuse" : "baseline");
                for (uint32_t rep = 0; rep < 7; rep++) printf(" %.3f", samples[mode][rep]);
                printf("\n");
            }
            ds4_gpu_tensor_free(ginj); ds4_gpu_tensor_free(gxn); ds4_gpu_tensor_free(gR);
        }
    }
    require_ok(saved ? setenv("DS4_QWEN4_HC_NORM_REUSE", saved, 1) == 0
                     : unsetenv("DS4_QWEN4_HC_NORM_REUSE") == 0, "restore HC norm timing environment");
    free(saved);
}

typedef int (*bench_fn)(void *ud);

static double bench_run(const char *name, bench_fn fn, void *ud, uint32_t reps) {
    const char *only = getenv("QWEN4_BENCH_ONLY");
    if (only && only[0] && !strstr(name, only)) return 0.0;
    if (only && only[0]) { for (uint32_t i = 0; i < 20; i++) fn(ud); }
    require_ok(ds4_gpu_begin_commands(), "begin");
    require_ok(fn(ud), name);
    require_ok(ds4_gpu_end_commands(), "end");
    require_ok(ds4_gpu_synchronize(), "sync");
    const double t0 = bench_now();
    require_ok(ds4_gpu_begin_commands(), "begin");
    for (uint32_t r = 0; r < reps; r++) require_ok(fn(ud), name);
    require_ok(ds4_gpu_end_commands(), "end");
    require_ok(ds4_gpu_synchronize(), "sync");
    const double us = 1e6 * (bench_now() - t0) / reps;
    printf("  %-44s %8.1f us\n", name, us);
    return us;
}

typedef struct {
    arena_t *a;
    uint64_t off[14];
    ds4_gpu_tensor *t[45];
    uint32_t n[3];
} bench_ctx;

static int bench_q8_small(void *ud) { bench_ctx *c = ud; return ds4_gpu_matmul_q8_0_tensor(c->t[1], c->a->base, c->a->size, c->off[0], 2560, 48, c->t[0], 1); }
static int bench_q8_big(void *ud) { bench_ctx *c = ud; return ds4_gpu_matmul_q8_0_tensor(c->t[1], c->a->base, c->a->size, c->off[1], 2560, 6144, c->t[0], 1); }
static int bench_q8_big2(void *ud) { bench_ctx *c = ud; return ds4_gpu_matmul_q8_0_tensor(c->t[1], c->a->base, c->a->size, c->off[1], 2560, 6144, c->t[0], 2); }
static int bench_combine(void *ud) { bench_ctx *c = ud; return ds4_gpu_qwen4_hc_combine_tensor(c->t[2], c->t[0], c->t[3], 1, 2560, 4); }
static int bench_hc_norm(void *ud) { bench_ctx *c = ud; return ds4_gpu_qwen4_hc_norm_tensor(c->t[4], c->t[3], c->t[2], c->a->base, c->a->size, c->off[2], c->off[4], 1u, 1, 2560, 4, 4, 1e-6f, NULL); }
static int bench_hc_down(void *ud) { bench_ctx *c = ud; return ds4_gpu_matmul_f16_tensor(c->t[5], c->a->base, c->a->size, c->off[3], 10240, 320, c->t[4], 1); }
static int bench_hc_mix(void *ud) { bench_ctx *c = ud; return ds4_gpu_qwen4_hc_gate_mix_tensor(c->t[0], c->t[4], c->t[5], c->a->base, c->a->size, c->off[5], 1u, 1, 2560, 4, 320); }
static int bench_hc_mix2(void *ud) { bench_ctx *c = ud; return ds4_gpu_qwen4_hc_gate_mix_tensor(c->t[0], c->t[4], c->t[5], c->a->base, c->a->size, c->off[5], 1u, 2, 2560, 4, 320); }
static int bench_attn(void *ud) {
    bench_ctx *c = ud;
    return ds4_gpu_qwen4_attn_decode_tensor(c->t[6], c->t[7], c->t[7], c->t[8], c->t[9], NULL, NULL, c->n[1] ? c->t[10] : NULL,
                                            1, 24, 2, 256, c->n[0], false, 0, 0.0625f);
}
static int bench_gdn_front(void *ud) {
    bench_ctx *c = ud;
    return ds4_gpu_qwen4_gdn_front_tensor(c->t[11], c->t[12], c->t[0], c->t[13], c->t[14], c->a->base, c->a->size,
                                          c->off[6], c->off[0], c->off[0], c->off[7], c->off[7], 8u, 1, 16, 48, 128, 4, 2560, NULL, 0u, NULL, 0u, NULL, 0u);
}
static int bench_gdn_unfused(void *ud) {
    bench_ctx *c = ud;
    return ds4_gpu_matmul_q8_0_tensor(c->t[13], c->a->base, c->a->size, c->off[0], 2560, 48, c->t[0], 1) &&
           ds4_gpu_matmul_q8_0_tensor(c->t[14], c->a->base, c->a->size, c->off[0], 2560, 48, c->t[0], 1) &&
           ds4_gpu_qwen4_conv_stream_tensor(c->t[11], c->t[12], c->a->base, c->a->size, c->off[6], 1, 10240, 4, true) &&
           ds4_gpu_qwen4_gdn_prep_tensor(c->t[11], c->t[13], c->t[14], c->a->base, c->a->size, c->off[7], c->off[7], 1, 16, 48, 128);
}
static int bench_moe_mid(void *ud) {
    bench_ctx *c = ud;
    return ds4_gpu_core_moe_mv_mid_tensor(c->t[1], c->t[0], c->t[16], c->a->base, c->a->size, c->off[8], c->off[9], 8u, 16, 1, 10, 2560, 640, c->off[8], c->off[9], 8u);
}
static int bench_moe_mid_q4k(void *ud) {
    bench_ctx *c = ud;
    return ds4_gpu_core_moe_mv_mid_tensor(c->t[1], c->t[0], c->t[16], c->a->base, c->a->size,
                                       c->off[12], c->off[13], 12u, 16, c->n[0], 10, 2560, 640,
                                       c->off[8], c->off[9], 8u);
}
static int bench_moe_down(void *ud) {
    bench_ctx *c = ud;
    return ds4_gpu_core_moe_mv_down_tensor(c->t[17], c->t[1], c->t[16], c->a->base, c->a->size, c->off[10], 8u, 16, 1, 10, 640, 2560, c->off[10], 8u);
}
static int bench_router_gemv(void *ud) { bench_ctx *c = ud; return ds4_gpu_matmul_f32_tensor(c->t[17], c->a->base, c->a->size, c->off[11], 2560, 512, c->t[0], 1); }
static int bench_router_topk(void *ud) {
    bench_ctx *c = ud;
    return ds4_gpu_qwen4_router_topk_tensor(c->t[16], c->t[18], c->t[17], c->t[0], c->a->base, c->a->size, c->off[2], 0u, 2560, c->t[18], 1, 512, 10);
}
static int bench_router_topk_nogate(void *ud) {
    bench_ctx *c = ud;
    return ds4_gpu_qwen4_router_topk_tensor(c->t[16], c->t[18], c->t[17], NULL, NULL, 0, 0, 0u, 0, NULL, 1, 512, 10);
}
static int bench_router_topk_k1(void *ud) {
    bench_ctx *c = ud;
    return ds4_gpu_qwen4_router_topk_tensor(c->t[16], c->t[18], c->t[17], NULL, NULL, 0, 0, 0u, 0, NULL, 1, 512, 1);
}
static int bench_p_router_f32(void *ud) { bench_ctx *c = ud; return ds4_gpu_matmul_f32_tensor(c->t[19], c->a->base, c->a->size, c->off[11], 2560, 512, c->t[18], 256); }
static int bench_p_router_mm(void *ud) { bench_ctx *c = ud; return ds4_gpu_qwen4_dense_mm_tensor(c->t[19], c->t[18], c->a->base, c->a->size, c->off[11], 0u, 256, 2560, 512); }
static int bench_p_topk(void *ud) { bench_ctx *c = ud; return ds4_gpu_qwen4_router_topk_tensor(c->t[16], c->t[1], c->t[19], c->t[18], c->a->base, c->a->size, c->off[2], 0u, 2560, c->t[17], 256, 512, 10); }
static int bench_p_hc_norm(void *ud) { bench_ctx *c = ud; return ds4_gpu_qwen4_hc_norm_tensor(c->t[1], c->t[3], c->t[19], c->a->base, c->a->size, c->off[2], c->off[4], 1u, 256, 2560, 4, 4, 1e-6f, NULL); }
static int bench_p_hc_down_f16(void *ud) { bench_ctx *c = ud; return ds4_gpu_matmul_f16_tensor(c->t[17], c->a->base, c->a->size, c->off[3], 10240, 320, c->t[1], 256); }
static int bench_p_hc_down_mm(void *ud) { bench_ctx *c = ud; return ds4_gpu_qwen4_dense_mm_tensor(c->t[17], c->t[1], c->a->base, c->a->size, c->off[3], 1u, 256, 10240, 320); }
static int bench_p_hc_up_f16(void *ud) { bench_ctx *c = ud; return ds4_gpu_matmul_f16_tensor(c->t[1], c->a->base, c->a->size, c->off[5], 320, 10240, c->t[17], 256); }
static int bench_p_hc_up_mm(void *ud) { bench_ctx *c = ud; return ds4_gpu_qwen4_dense_mm_tensor(c->t[1], c->t[17], c->a->base, c->a->size, c->off[5], 1u, 256, 320, 10240); }
static int bench_p_hc_mix_rows(void *ud) { bench_ctx *c = ud; return ds4_gpu_qwen4_hc_mix_rows_tensor(c->t[19], c->t[1], c->t[1], 256, 2560, 4, NULL); }
static int bench_p_q8_gemm(void *ud) { bench_ctx *c = ud; return ds4_gpu_matmul_q8_0_tensor(c->t[1], c->a->base, c->a->size, c->off[1], 2560, 6144, c->t[18], 256); }
static int bench_p_q8_mm(void *ud) { bench_ctx *c = ud; return ds4_gpu_qwen4_dense_mm_tensor(c->t[1], c->t[18], c->a->base, c->a->size, c->off[1], 8u, 256, 2560, 6144); }
static int bench_p_idx_score(void *ud) { bench_ctx *c = ud; return ds4_gpu_core_indexer_block_scores_tensor(c->t[26], NULL, c->t[24], c->t[25], 32, 65536, 4, 128, 262144, 4); }
static int bench_p_idx_argsort(void *ud) { bench_ctx *c = ud; return ds4_gpu_indexer_topk_tensor(c->t[27], c->t[26], 65536, 32, 512); }
static int bench_p_idx_select(void *ud) { bench_ctx *c = ud; return ds4_gpu_core_indexer_topk_radix_tensor(c->t[27], c->t[26], NULL, 65536, 32, 512); }
static int bench_p_q8_gemm_2k(void *ud) { bench_ctx *c = ud; return ds4_gpu_matmul_q8_0_tensor(c->t[40], c->a->base, c->a->size, c->off[1], 2560, 6144, c->t[39], 2048); }
static int bench_p_f16_gemm_2k(void *ud) { bench_ctx *c = ud; return ds4_gpu_matmul_f16_tensor(c->t[41], c->a->base, c->a->size, c->off[3], 10240, 320, c->t[42], 2048); }
static int bench_p_idx_score_1k(void *ud) { bench_ctx *c = ud; return ds4_gpu_core_indexer_block_scores_tensor(c->t[29], NULL, c->t[28], c->t[25], 1024, 65536, 4, 128, 262144 - 1024, 4); }
static int bench_p_idx_score_core(void *ud) { bench_ctx *c = ud; return ds4_gpu_core_indexer_scores_batch_tensor(c->t[26], c->t[24], c->t[43], c->t[25], 65536, 32, 262144 - 32, 4, 4, 128, 1.0f, true); }
static int bench_p_idx_score_core_1k(void *ud) { bench_ctx *c = ud; return ds4_gpu_core_indexer_scores_batch_tensor(c->t[29], c->t[28], c->t[43], c->t[25], 65536, 1024, 262144 - 1024, 4, 4, 128, 1.0f, true); }
static int bench_p_idx_score_t1(void *ud) { bench_ctx *c = ud; return ds4_gpu_core_indexer_block_scores_tensor(c->t[26], c->t[44], c->t[24], c->t[25], 1, 65536, 4, 128, 262144 - 1, 4); }
static int bench_p_idx_score_core_t1(void *ud) { bench_ctx *c = ud; return ds4_gpu_core_indexer_scores_batch_tensor(c->t[26], c->t[24], c->t[43], c->t[25], 65536, 1, 262144 - 1, 4, 4, 128, 1.0f, true); }
static int bench_p_idx_select_1k(void *ud) { bench_ctx *c = ud; return ds4_gpu_core_indexer_topk_radix_tensor(c->t[30], c->t[29], NULL, 65536, 1024, 512); }
static int bench_p_attn_sparse(void *ud) {
    bench_ctx *c = ud;
    return ds4_gpu_qwen4_attn_decode_tensor(c->t[37], c->t[33], c->t[34], c->t[31], c->t[32], c->n[2] ? c->t[36] : c->t[35], c->t[38], NULL,
                                            1024, 24, 2, 256, 262144 - 1024, true, 2052, 0.0625f);
}
static int bench_p_gdn_r4(void *ud) { bench_ctx *c = ud; return ds4_gpu_qwen4_gdn_scan_tensor(c->t[15], c->t[1], c->t[11], c->t[13], c->t[14], 1024, 16, 48, 128, NULL, 0u, NULL, 0u, NULL, 0u); }
static int bench_p_moe_mm(void *ud) {
    bench_ctx *c = ud;
    return ds4_gpu_core_moe_build_lists_tensor(c->t[20], c->t[21], c->t[16], 256, 10, 16, 256) &&
           ds4_gpu_core_moe_mm_mid_tensor(c->t[22], c->t[18], c->t[20], c->t[21], c->a->base, c->a->size, c->off[8], c->off[9], 8u, 16, 256, 10, 10, 2560, 640, 256) &&
           ds4_gpu_core_moe_mm_down_tensor(c->t[23], c->t[22], c->t[20], c->t[21], c->a->base, c->a->size, c->off[10], 8u, 16, 256, 10, 10, 640, 2560, 256);
}
static int bench_p_moe_mm_q4k_case(bench_ctx *c, uint32_t NE, uint32_t seed0, ds4_gpu_tensor **st, uint64_t *offs) {
    const uint32_t T = 2048, slots = 10, E = 2560, F = 640, cap = NE >= 256 ? 512 : T;
    if (!st[0]) {
        double *sh;
        offs[0] = arena_q4_K(c->a, (uint64_t)NE * F, E, &sh, 0.05f); free(sh);
        offs[1] = arena_q4_K(c->a, (uint64_t)NE * F, E, &sh, 0.05f); free(sh);
        offs[2] = arena_tier(c->a, 39u, (uint64_t)NE * E, F, &sh); free(sh);
        int32_t *s = malloc((uint64_t)T * slots * sizeof(int32_t));
        uint32_t seed = seed0;
        for (uint64_t i = 0; i < (uint64_t)T * slots; i++) { seed = seed * 1664525u + 1013904223u; s[i] = (int32_t)((seed >> 8) % NE); }
        st[0] = ds4_gpu_tensor_alloc((uint64_t)T * slots * sizeof(int32_t));
        require_ok(st[0] && ds4_gpu_tensor_write(st[0], 0, s, (uint64_t)T * slots * sizeof(int32_t)), "moe q4k bench selection");
        free(s);
        st[1] = ds4_gpu_tensor_alloc((uint64_t)NE * cap * sizeof(int32_t));
        st[2] = ds4_gpu_tensor_alloc(NE * sizeof(int32_t));
        float *xv = rand_vec((uint64_t)T * E, 1.0f);
        st[3] = upload(xv, (uint64_t)T * E); free(xv);
        st[4] = upload(NULL, (uint64_t)T * slots * F);
        st[5] = upload(NULL, (uint64_t)T * slots * E);
        require_ok(st[1] && st[2] && st[3] && st[4] && st[5], "moe q4k bench buffers");
    }
    return ds4_gpu_core_moe_build_lists_tensor(st[1], st[2], st[0], T, slots, NE, cap) &&
           ds4_gpu_core_moe_mm_mid_tensor(st[4], st[3], st[1], st[2], c->a->base, c->a->size, offs[0], offs[1], 12u, NE, T, slots, slots, E, F, cap) &&
           ds4_gpu_core_moe_mm_down_tensor(st[5], st[4], st[1], st[2], c->a->base, c->a->size, offs[2], 39u, NE, T, slots, slots, F, E, cap);
}
static int bench_p_moe_mm_iq2_case(bench_ctx *c, uint32_t NE, uint32_t seed0, ds4_gpu_tensor **st, uint64_t *offs) {
    const uint32_t T = 2048, slots = 10, E = 2560, F = 768, cap = NE >= 256 ? 512 : T;
    if (!st[0]) {
        double *sh;
        offs[0] = arena_tier(c->a, 16u, (uint64_t)NE * F, E, &sh); free(sh);
        offs[1] = arena_tier(c->a, 16u, (uint64_t)NE * F, E, &sh); free(sh);
        offs[2] = arena_tier(c->a, 10u, (uint64_t)NE * E, F, &sh); free(sh);
        int32_t *s = malloc((uint64_t)T * slots * sizeof(int32_t));
        uint32_t seed = seed0;
        for (uint64_t i = 0; i < (uint64_t)T * slots; i++) { seed = seed * 1664525u + 1013904223u; s[i] = (int32_t)((seed >> 8) % NE); }
        st[0] = ds4_gpu_tensor_alloc((uint64_t)T * slots * sizeof(int32_t));
        require_ok(st[0] && ds4_gpu_tensor_write(st[0], 0, s, (uint64_t)T * slots * sizeof(int32_t)), "moe iq2 bench selection");
        free(s);
        st[1] = ds4_gpu_tensor_alloc((uint64_t)NE * cap * sizeof(int32_t));
        st[2] = ds4_gpu_tensor_alloc(NE * sizeof(int32_t));
        float *xv = rand_vec((uint64_t)T * E, 1.0f);
        st[3] = upload(xv, (uint64_t)T * E); free(xv);
        st[4] = upload(NULL, (uint64_t)T * slots * F);
        st[5] = upload(NULL, (uint64_t)T * slots * E);
        require_ok(st[1] && st[2] && st[3] && st[4] && st[5], "moe iq2 bench buffers");
    }
    return ds4_gpu_core_moe_build_lists_tensor(st[1], st[2], st[0], T, slots, NE, cap) &&
           ds4_gpu_core_moe_mm_mid_tensor(st[4], st[3], st[1], st[2], c->a->base, c->a->size, offs[0], offs[1], 16u, NE, T, slots, slots, E, F, cap) &&
           ds4_gpu_core_moe_mm_down_tensor(st[5], st[4], st[1], st[2], c->a->base, c->a->size, offs[2], 10u, NE, T, slots, slots, F, E, cap);
}
static int bench_p_moe_mm_iq2(void *ud) { static ds4_gpu_tensor *st[6]; static uint64_t offs[3]; return bench_p_moe_mm_iq2_case(ud, 32, 4242u, st, offs); }

static int bench_p_moe_mm_q4k(void *ud) { static ds4_gpu_tensor *st[6]; static uint64_t offs[3]; return bench_p_moe_mm_q4k_case(ud, 32, 12345u, st, offs); }
static int bench_p_moe_mm_q4k_lo(void *ud) { static ds4_gpu_tensor *st[6]; static uint64_t offs[3]; return bench_p_moe_mm_q4k_case(ud, 256, 777u, st, offs); }
static int bench_gdn_scan(void *ud) { bench_ctx *c = ud; return ds4_gpu_qwen4_gdn_scan_tensor(c->t[15], c->t[1], c->t[11], c->t[13], c->t[14], 1, 16, 48, 128, NULL, 0u, NULL, 0u, NULL, 0u); }
static int bench_gdn_scan2(void *ud) { bench_ctx *c = ud; return ds4_gpu_qwen4_gdn_scan_tensor(c->t[15], c->t[1], c->t[11], c->t[13], c->t[14], 2, 16, 48, 128, NULL, 0u, NULL, 0u, NULL, 0u); }

static void bench_dispatch(arena_t *a) {
    bench_ctx c = { .a = a };
    double *sh;
    c.off[0] = arena_q8_0(a, 48, 2560, &sh, 0.05f); free(sh);
    c.off[1] = arena_q8_0(a, 6144, 2560, &sh, 0.05f); free(sh);
    c.off[2] = arena_f32(a, 10240, &sh, 0.5f, 1.5f); free(sh);
    c.off[3] = arena_f16(a, 320ull * 10240, &sh, 0.05f); free(sh);
    c.off[4] = arena_f16(a, 4ull * 10240, &sh, 0.05f); free(sh);
    c.off[5] = arena_f16(a, 10240ull * 320, &sh, 0.05f); free(sh);
    c.off[6] = arena_f32(a, 10240ull * 4, &sh, -0.5f, 0.5f); free(sh);
    c.off[7] = arena_f32(a, 48, &sh, -2.0f, -0.1f); free(sh);
    c.t[0] = upload(NULL, 2 * 2560);
    c.t[2] = upload(NULL, 10240);
    c.t[4] = upload(NULL, 2 * 10240);
    c.t[5] = upload(NULL, 2 * 320);
    c.t[6] = upload(NULL, 24 * 256);
    c.t[7] = upload(NULL, 24 * 256);
    c.t[8] = ds4_gpu_tensor_alloc(4096ull * 512 * 2);
    c.t[9] = ds4_gpu_tensor_alloc(4096ull * 512 * 2);
    c.t[10] = upload(NULL, ds4_gpu_core_gqa_attn_part_floats(2, 24, 256));
    c.t[12] = upload(NULL, 3 * 10240);
    c.off[8] = arena_q8_0(a, 16ull * 640, 2560, &sh, 0.05f); free(sh);
    c.off[9] = arena_q8_0(a, 16ull * 640, 2560, &sh, 0.05f); free(sh);
    c.off[10] = arena_q8_0(a, 16ull * 2560, 640, &sh, 0.05f); free(sh);
    c.off[11] = arena_f32(a, 512ull * 2560, &sh, -0.05f, 0.05f); free(sh);
    c.off[12] = arena_q4_K(a, 16ull * 640, 2560, &sh, 0.05f); free(sh);
    c.off[13] = arena_q4_K(a, 16ull * 640, 2560, &sh, 0.05f); free(sh);
    c.t[18] = upload(NULL, 256ull * 2560);
    c.t[19] = upload(NULL, 256ull * 10240);
    c.t[1] = upload(NULL, 256ull * 10240);
    c.t[3] = upload(NULL, 256ull * 4 * DS4_QWEN4_HC_CHUNKS * 4);
    c.t[20] = ds4_gpu_tensor_alloc(16ull * 256 * 4);
    c.t[21] = ds4_gpu_tensor_alloc(16 * 4);
    c.t[22] = upload(NULL, 256ull * 10 * 640);
    c.t[23] = upload(NULL, 256ull * 10 * 2560);
    c.t[17] = upload(NULL, 256ull * 2560);
    c.t[11] = upload(NULL, 1024ull * 10240);
    c.t[13] = upload(NULL, 1024ull * 48);
    c.t[14] = upload(NULL, 1024ull * 48);
    c.t[15] = upload(NULL, 1024ull * 48 * 128);
    c.t[24] = upload(NULL, 32ull * 512);
    c.t[25] = ds4_gpu_tensor_alloc(65536ull * 128 * 2);
    c.t[26] = upload(NULL, 32ull * 65536);
    c.t[27] = ds4_gpu_tensor_alloc(32ull * 512 * 4);
    c.t[28] = upload(NULL, 1024ull * 512);
    c.t[29] = upload(NULL, 1024ull * 65536);
    c.t[30] = ds4_gpu_tensor_alloc(1024ull * 512 * 4);
    {
        const uint64_t kv_n = 262144ull * 512;
        _Float16 *kv = malloc(kv_n * 2);
        for (uint64_t i = 0; i < kv_n; i++) kv[i] = (_Float16)(frand() - 0.5f);
        c.t[31] = ds4_gpu_tensor_alloc(kv_n * 2);
        require_ok(c.t[31] && ds4_gpu_tensor_write(c.t[31], 0, kv, kv_n * 2), "k cache write");
        for (uint64_t i = 0; i < kv_n; i += 7) kv[i] = (_Float16)(frand() - 0.5f);
        c.t[32] = ds4_gpu_tensor_alloc(kv_n * 2);
        require_ok(c.t[32] && ds4_gpu_tensor_write(c.t[32], 0, kv, kv_n * 2), "v cache write");
        free(kv);
        float *qf = malloc(1024ull * 6144 * 4);
        for (int i = 0; i < 1024 * 6144; i++) qf[i] = frand() - 0.5f;
        c.t[33] = upload(qf, 1024ull * 6144);
        c.t[34] = upload(qf, 1024ull * 6144);
        free(qf);
        int32_t *sel = malloc(1024ull * 2052 * 4);
        uint32_t *cnt = malloc(1024 * 4);
        for (int variant = 0; variant < 2; variant++) {
            for (int t = 0; t < 1024; t++) {
                const uint32_t pos = 262144 - 1024 + t, n_blocks = pos / 4;
                const uint32_t lo = variant ? n_blocks - 2048 : 0, span = n_blocks - lo;
                uint32_t blocks[512];
                for (int i = 0; i < 512; i++) {
                    uint32_t b;
                    bool dup;
                    do {
                        b = lo + (uint32_t)((frand() + 1.0f) * 0.5f * span) % span;
                        dup = false;
                        for (int j = 0; j < i && !dup; j++) dup = blocks[j] == b;
                    } while (dup);
                    blocks[i] = b;
                }
                for (int i = 1; i < 512; i++) {
                    const uint32_t b = blocks[i];
                    int j = i - 1;
                    while (j >= 0 && blocks[j] > b) { blocks[j + 1] = blocks[j]; j--; }
                    blocks[j + 1] = b;
                }
                for (int i = 0; i < 512; i++)
                    for (int r = 0; r < 4; r++) sel[(uint64_t)t * 2052 + i * 4 + r] = (int32_t)(blocks[i] * 4 + r);
                cnt[t] = 2048;
            }
            c.t[35 + variant] = ds4_gpu_tensor_alloc(1024ull * 2052 * 4);
            require_ok(c.t[35 + variant] && ds4_gpu_tensor_write(c.t[35 + variant], 0, sel, 1024ull * 2052 * 4), "sel write");
        }
        c.t[38] = ds4_gpu_tensor_alloc(1024 * 4);
        require_ok(c.t[38] && ds4_gpu_tensor_write(c.t[38], 0, cnt, 1024 * 4), "cnt write");
        c.t[37] = upload(NULL, 1024ull * 6144);
        free(sel); free(cnt);
    }
    c.t[39] = upload(NULL, 2048ull * 2560);
    c.t[40] = upload(NULL, 2048ull * 6144);
    c.t[41] = upload(NULL, 2048ull * 320);
    c.t[42] = upload(NULL, 2048ull * 10240);
    {
        float *q = malloc(1024ull * 512 * 4);
        for (int i = 0; i < 1024 * 512; i++) q[i] = frand() - 0.5f;
        require_ok(ds4_gpu_tensor_write(c.t[28], 0, q, 1024ull * 512 * 4), "indexer q write");
        free(q);
        _Float16 *k = malloc(65536ull * 128 * 2);
        for (int i = 0; i < 65536 * 128; i++) k[i] = (_Float16)(frand() - 0.5f);
        require_ok(c.t[25] && ds4_gpu_tensor_write(c.t[25], 0, k, 65536ull * 128 * 2), "block key write");
        free(k);
    }
    {
        float *ones = malloc(1024ull * 4 * 4);
        for (int i = 0; i < 1024 * 4; i++) ones[i] = 1.0f;
        c.t[43] = upload(ones, 1024ull * 4);
        c.t[44] = ds4_gpu_tensor_alloc(((65536ull + 7) / 8) * 4);
        free(ones);
        float *q = malloc(32ull * 512 * 4);
        for (int i = 0; i < 32 * 512; i++) q[i] = frand() - 0.5f;
        ds4_gpu_tensor *qx = upload(q, 32ull * 512);
        require_ok(c.t[43] && c.t[44] && qx, "core scorer inputs");
        free(q);
        ds4_gpu_tensor *a = upload(NULL, 32ull * 65536), *b = upload(NULL, 32ull * 65536);
        require_ok(ds4_gpu_core_indexer_block_scores_tensor(a, NULL, qx, c.t[25], 32, 65536, 4, 128, 262144 - 32, 4) &&
                   ds4_gpu_core_indexer_scores_batch_tensor(b, qx, c.t[43], c.t[25], 65536, 32, 262144 - 32, 4, 4, 128,
                                                            1.0f, true), "the two scorers");
        float *sa = download(a, 32ull * 65536), *sb = download(b, 32ull * 65536);
        double worst = 0.0;
        uint64_t live = 0;
        for (uint64_t i = 0; i < 32ull * 65536; i++) {
            if (sa[i] < -1.0e30f || isinf(sb[i])) continue;
            const double d = fabs((double)sa[i] - (double)sb[i]) / fmax(1.0, fabs((double)sa[i]));
            if (d > worst) worst = d;
            live++;
        }
        printf("  block scores, Qwen3.8's against the core's weighted scorer: %llu live scores, worst relative "
               "difference %.3g\n", (unsigned long long)live, worst);
        require_ok(worst < 1e-3, "the core's weighted scorer at weights 1 matches Qwen3.8's block scores");
        free(sa); free(sb);
        ds4_gpu_tensor_free(a); ds4_gpu_tensor_free(b); ds4_gpu_tensor_free(qx);
    }
    {
        int32_t *sel = malloc(256 * 10 * 4);
        for (int i = 0; i < 256 * 10; i++) sel[i] = (i * 7) % 16;
        c.t[16] = ds4_gpu_tensor_alloc(256 * 10 * 4);
        require_ok(ds4_gpu_tensor_write(c.t[16], 0, sel, 256 * 10 * 4), "sel write");
        free(sel);
    }
    require_ok(ds4_gpu_begin_commands(), "begin");
    require_ok(ds4_gpu_end_commands(), "end");
    bench_run("hc_combine (tiny)", bench_combine, &c, 200);
    bench_run("q8 gemv 48x2560", bench_q8_small, &c, 200);
    bench_run("q8 gemv 6144x2560 T=1", bench_q8_big, &c, 200);
    bench_run("q8 gemv 6144x2560 T=2", bench_q8_big2, &c, 200);
    bench_run("hc_norm (+inject partials)", bench_hc_norm, &c, 200);
    bench_run("hc down gemv f16 320x10240", bench_hc_down, &c, 200);
    bench_run("hc_gate_mix f16", bench_hc_mix, &c, 200);
    bench_run("hc_gate_mix f16 T=2", bench_hc_mix2, &c, 200);
    c.n[0] = 110; c.n[1] = 0; bench_run("attn_decode pos=110 no split", bench_attn, &c, 100);
    c.n[0] = 110; c.n[1] = 1; bench_run("attn_decode pos=110 split", bench_attn, &c, 100);
    c.n[0] = 2000; c.n[1] = 0; bench_run("attn_decode pos=2000 no split", bench_attn, &c, 50);
    c.n[0] = 2000; c.n[1] = 1; bench_run("attn_decode pos=2000 split", bench_attn, &c, 50);
    bench_run("gdn_front (fused)", bench_gdn_front, &c, 100);
    bench_run("gdn gemv a/b + conv + prep (prefill path)", bench_gdn_unfused, &c, 100);
    bench_run("gdn_scan", bench_gdn_scan, &c, 100);
    bench_run("gdn_scan T=2", bench_gdn_scan2, &c, 100);
    printf("  --- prefill T=256 ---\n");
    bench_run("router f32 512x2560 T=256 (DS4)", bench_p_router_f32, &c, 20);
    bench_run("router f32 512x2560 T=256 (dense mm)", bench_p_router_mm, &c, 20);
    bench_run("router_topk T=256", bench_p_topk, &c, 20);
    bench_run("hc_norm T=256", bench_p_hc_norm, &c, 20);
    bench_run("hc down f16 320x10240 T=256 (DS4)", bench_p_hc_down_f16, &c, 20);
    bench_run("hc down f16 320x10240 T=256 (dense mm)", bench_p_hc_down_mm, &c, 20);
    bench_run("hc up f16 10240x320 T=256 (DS4)", bench_p_hc_up_f16, &c, 20);
    bench_run("hc up f16 10240x320 T=256 (dense mm)", bench_p_hc_up_mm, &c, 20);
    bench_run("hc_mix_rows T=256", bench_p_hc_mix_rows, &c, 20);
    bench_run("q8 gemm 6144x2560 T=256 (DS4)", bench_p_q8_gemm, &c, 20);
    bench_run("q8 gemm 6144x2560 T=256 (dense mm)", bench_p_q8_mm, &c, 20);
    bench_run("moe mm lists+mid+down 16 experts T=256 (all 2560 pairs)", bench_p_moe_mm, &c, 10);
    bench_run("moe mm q4k/mxfp4 32 experts T=2048 x10 slots", bench_p_moe_mm_q4k, &c, 10);
    bench_run("moe mm iq2xxs/q2k 32 experts T=2048 x10 slots", bench_p_moe_mm_iq2, &c, 10);
    bench_run("moe mm q4k/mxfp4 lo 256 experts T=2048 x10 slots", bench_p_moe_mm_q4k_lo, &c, 10);
    {
        float *g = malloc(1024 * 48 * 4), *b = malloc(1024 * 48 * 4);
        for (int i = 0; i < 1024 * 48; i++) { g[i] = 0.9f + 0.1f * frand(); b[i] = 0.5f * frand() + 0.25f; }
        require_ok(ds4_gpu_tensor_write(c.t[13], 0, g, 1024 * 48 * 4) && ds4_gpu_tensor_write(c.t[14], 0, b, 1024 * 48 * 4),
                   "scan input write");
        free(g); free(b);
    }
    bench_run("gdn scan r4 T=1024", bench_p_gdn_r4, &c, 5);
    bench_run("idx score n=65536 T=32", bench_p_idx_score, &c, 10);
    bench_run("idx score core weighted n=65536 T=32", bench_p_idx_score_core, &c, 5);
    bench_run("idx score n=65536 T=1", bench_p_idx_score_t1, &c, 20);
    bench_run("idx score core weighted n=65536 T=1", bench_p_idx_score_core_t1, &c, 10);
    bench_run("idx argsort top-512 n=65536 T=32", bench_p_idx_argsort, &c, 5);
    bench_run("idx select top-512 n=65536 T=32", bench_p_idx_select, &c, 10);
    bench_run("q8 gemm 6144x2560 T=2048 (DS4)", bench_p_q8_gemm_2k, &c, 5);
    bench_run("hc down f16 320x10240 T=2048 (DS4)", bench_p_f16_gemm_2k, &c, 5);
    bench_run("idx score n=65536 T=1024", bench_p_idx_score_1k, &c, 5);
    bench_run("idx score core weighted n=65536 T=1024", bench_p_idx_score_core_1k, &c, 3);
    bench_run("idx select top-512 n=65536 T=1024", bench_p_idx_select_1k, &c, 5);
    setenv("DS4_QWEN4_NO_ATTN_MM", "1", 1);
    c.n[2] = 0; bench_run("attn sparse T=1024 ctx=256k random (per-token kernel)", bench_p_attn_sparse, &c, 5);
    unsetenv("DS4_QWEN4_NO_ATTN_MM");
    c.n[2] = 0; bench_run("attn sparse T=1024 ctx=256k random blocks", bench_p_attn_sparse, &c, 5);
    c.n[2] = 1; bench_run("attn sparse T=1024 ctx=256k blocks in last 8k", bench_p_attn_sparse, &c, 5);
    bench_run("router gemv f32 512x2560", bench_router_gemv, &c, 100);
    bench_run("router_topk (+gate logit)", bench_router_topk, &c, 100);
    bench_run("router_topk no gate", bench_router_topk_nogate, &c, 100);
    bench_run("router_topk no gate k=1", bench_router_topk_k1, &c, 100);
    bench_run("moe_mid q8 10+1 slots (37 MB)", bench_moe_mid, &c, 100);
    bench_run("moe_down q8 10+1 slots (19 MB)", bench_moe_down, &c, 100);
    c.n[0] = 1;
    bench_run("moe_mid q4_K 10+1 slots T=1", bench_moe_mid_q4k, &c, 100);
    c.n[0] = 2;
    bench_run("moe_mid q4_K 10+1 slots T=2", bench_moe_mid_q4k, &c, 100);
}

#ifdef __APPLE__
typedef void (*rows_fusion_call)(void *ctx, bool fused);

static void rows_fusion_run(rows_fusion_call call, void *ctx, bool fused) {
    require_ok(ds4_gpu_begin_commands(), "rows fusion begin");
    call(ctx, fused);
    require_ok(ds4_gpu_end_commands(), "rows fusion end");
}

static double rows_fusion_us(rows_fusion_call call, void *ctx, bool fused) {
    enum { CALLS = 16 };
    double us[7];
    for (uint32_t b = 0; b < 7u; b++) {
        const double t0 = bench_now();
        require_ok(ds4_gpu_begin_commands(), "rows fusion timing begin");
        for (uint32_t i = 0; i < CALLS; i++) call(ctx, fused);
        require_ok(ds4_gpu_end_commands(), "rows fusion timing end");
        us[b] = 1e6 * (bench_now() - t0) / CALLS;
    }
    return hc_norm_median7(us);
}

static uint64_t rows_fusion_differing(const ds4_gpu_tensor *fused, const ds4_gpu_tensor *unfused, uint64_t words) {
    uint32_t *a = malloc(words * 4u), *b = malloc(words * 4u);
    require_ok(a && b && ds4_gpu_tensor_read(fused, 0, a, words * 4u) &&
               ds4_gpu_tensor_read(unfused, 0, b, words * 4u), "rows fusion read");
    uint64_t n = 0;
    for (uint64_t i = 0; i < words; i++) n += a[i] != b[i];
    free(a); free(b);
    return n;
}

static void rows_fusion_line(const char *what, uint64_t differing, uint64_t compared,
                             rows_fusion_call call, void *ctx) {
    const double unfused = rows_fusion_us(call, ctx, false), fused = rows_fusion_us(call, ctx, true);
    printf("  %s: %llu of %llu values differ; fused %.1f us a call, unfused %.1f us a call\n", what,
           (unsigned long long)differing, (unsigned long long)compared, fused, unfused);
    if (differing) {
        printf("FAIL: %s parts from the dispatches it replaces\n", what);
        exit(1);
    }
}

static ds4_gpu_tensor *rows_fusion_poisoned(uint64_t words) {
    ds4_gpu_tensor *t = upload(NULL, words);
    require_ok(ds4_gpu_tensor_fill_f32(t, topk_ref_from_bits(0x7fc00000u), words), "rows fusion poison");
    return t;
}

typedef struct {
    arena_t *a;
    uint64_t wq, offs[4];
    uint32_t types[4], rows[4], E, q_rows, T;
    ds4_gpu_tensor *x, *q[2], *outs[2][4];
} q_join_ctx;

static void q_join_call(void *p, bool fused) {
    q_join_ctx *c = p;
    const uint32_t s = fused ? 0u : 1u;
    if (fused) {
        require_ok(ds4_gpu_qwen4_q_multi_gemv_tensor(c->q[s], c->wq, c->q_rows, c->x, c->T, c->E, 4, c->outs[s],
                                                     c->a->base, c->a->size, c->offs, c->types, c->rows),
                   "q joined gemv");
        return;
    }
    require_ok(ds4_gpu_qwen4_matmul_q8_0_tensor(c->q[s], c->a->base, c->a->size, c->wq, c->E, c->q_rows, c->x, c->T) &&
               ds4_gpu_qwen4_multi_gemv_tensor(c->x, c->T, c->E, 4, c->outs[s], c->a->base, c->a->size, c->offs,
                                               c->types, c->rows), "q and multi gemv apart");
}

static void test_rows_fusion_q_join(arena_t *a) {
    const uint32_t E = 2560u, guard = 17u, rest_rows[4] = {512u, 512u, 512u, 128u};
    const uint32_t type_sets[2][4] = {{8u, 8u, 8u, 8u}, {8u, 8u, 1u, 30u}};
    const uint32_t q_sizes[2] = {12288u, 6144u};
    double *shadow = NULL;
    q_join_ctx c = { .a = a, .E = E };
    c.wq = arena_q8_0(a, q_sizes[0], E, &shadow, 0.05f); free(shadow);
    for (uint32_t ts = 0; ts < 2u; ts++) {
        for (uint32_t i = 0; i < 4u; i++) {
            c.types[i] = type_sets[ts][i];
            c.rows[i] = rest_rows[i];
            c.offs[i] = c.types[i] == 8u ? arena_q8_0(a, c.rows[i], E, &shadow, 0.05f)
                      : c.types[i] == 1u ? arena_f16(a, (uint64_t)c.rows[i] * E, &shadow, 0.05f)
                                         : arena_bf16(a, (uint64_t)c.rows[i] * E, &shadow, 0.05f);
            free(shadow);
        }
        for (uint32_t qi = 0; qi < 2u; qi++) {
            for (uint32_t T = 1u; T <= 8u; T++) {
                c.q_rows = q_sizes[qi];
                c.T = T;
                float *xv = rand_vec((uint64_t)T * E, 1.0f);
                c.x = upload(xv, (uint64_t)T * E);
                free(xv);
                for (uint32_t s = 0; s < 2u; s++) {
                    c.q[s] = rows_fusion_poisoned((uint64_t)T * c.q_rows + guard);
                    for (uint32_t i = 0; i < 4u; i++) c.outs[s][i] = rows_fusion_poisoned((uint64_t)T * c.rows[i] + guard);
                }
                ds4_gpu_set_verify_rows_exact(T > 4u ? 16u : T >= 3u ? 4u : 0u);
                rows_fusion_run(q_join_call, &c, true);
                rows_fusion_run(q_join_call, &c, false);
                uint64_t compared = (uint64_t)T * c.q_rows + guard;
                uint64_t differing = rows_fusion_differing(c.q[0], c.q[1], compared);
                for (uint32_t i = 0; i < 4u; i++) {
                    const uint64_t words = (uint64_t)T * c.rows[i] + guard;
                    differing += rows_fusion_differing(c.outs[0][i], c.outs[1][i], words);
                    compared += words;
                }
                char what[160];
                snprintf(what, sizeof(what), "q joined gemv %u->%u Q8_0 with k/v/iq/ik types %u/%u/%u/%u, %u row%s",
                         E, c.q_rows, c.types[0], c.types[1], c.types[2], c.types[3], T, T == 1u ? "" : "s");
                rows_fusion_line(what, differing, compared, q_join_call, &c);
                ds4_gpu_set_verify_rows_exact(0u);
                for (uint32_t s = 0; s < 2u; s++) {
                    ds4_gpu_tensor_free(c.q[s]);
                    for (uint32_t i = 0; i < 4u; i++) ds4_gpu_tensor_free(c.outs[s][i]);
                }
                ds4_gpu_tensor_free(c.x);
            }
        }
    }
}

typedef struct {
    ds4_gpu_tensor *logits, *out[2], *tmp;
    uint32_t V, R;
} argmax_rows_ctx;

static void argmax_rows_call(void *p, bool fused) {
    argmax_rows_ctx *c = p;
    if (fused) {
        require_ok(ds4_gpu_core_argmax_rows_tensor(c->out[0], c->logits, c->V, c->R), "argmax rows dispatch");
        return;
    }
    const uint64_t row_bytes = (uint64_t)c->V * sizeof(float);
    for (uint32_t row = 0; row < c->R; row++) {
        ds4_gpu_tensor *src = ds4_gpu_tensor_view(c->logits, (uint64_t)row * row_bytes, row_bytes);
        ds4_gpu_tensor *dst = ds4_gpu_tensor_view(c->out[1], (uint64_t)row * sizeof(int32_t), sizeof(int32_t));
        require_ok(src && dst && ds4_gpu_core_argmax_tensor(dst, c->tmp, src, c->V), "argmax a row");
        ds4_gpu_tensor_free(dst);
        ds4_gpu_tensor_free(src);
    }
}

enum { ARGMAX_ROWS_FILLS = 12 };

static void argmax_rows_fill(float *v, uint32_t V, uint32_t fill) {
    const float nan = topk_ref_from_bits(0x7fc00000u), inf = topk_ref_from_bits(0x7f800000u);
    const float neg_inf = topk_ref_from_bits(0xff800000u);
    for (uint32_t i = 0; i < V; i++) {
        v[i] = fill == 1u || fill == 2u ? -3.0f : fill == 4u ? neg_inf : fill == 5u ? -2.0e30f :
               fill == 6u ? (i & 1u ? -0.0f : 0.0f) : fill == 8u ? -1.0e30f : fill == 9u ? nan :
               fill == 11u ? 1.5f : 10.0f * frand();
    }
    if (fill == 1u) v[V / 2u] = v[V / 2u + 1024u] = v[V - 1u] = 11.0f;
    if (fill == 2u) v[5u] = v[4096u * 7u + 5u] = v[V - 3u] = 11.0f;
    if (fill == 3u) {
        for (uint32_t i = 0; i < V; i += 97u) v[i] = nan;
        v[1u] = v[V - 2u] = 50.0f;
        v[2u] = nan;
    }
    if (fill == 4u) v[V / 2u] = nan;
    if (fill == 7u) v[V / 3u] = v[V - 1u] = inf;
    if (fill == 10u) v[7u + 256u * 3u] = v[7u] = v[V - 9u] = 20.0f;
}

static void test_core_argmax_rows(void) {
    const uint32_t V = 248320u, guard = 7u, row_counts[] = {1u, 2u, 3u, 4u, 8u};
    argmax_rows_ctx c = { .V = V };
    c.tmp = upload(NULL, ((V + 4095u) / 4096u) * 2u);
    for (uint32_t rc = 0; rc < sizeof(row_counts) / sizeof(row_counts[0]); rc++) {
        const uint32_t R = row_counts[rc];
        c.R = R;
        float *v = malloc((uint64_t)R * V * sizeof(float));
        require_ok(v != NULL, "argmax rows host rows");
        c.logits = upload(NULL, (uint64_t)R * V);
        uint64_t differing = 0, compared = 0;
        for (uint32_t base = 0; base <= ARGMAX_ROWS_FILLS; base++) {
            for (uint32_t row = 0; row < R; row++) {
                argmax_rows_fill(v + (uint64_t)row * V, V, base == ARGMAX_ROWS_FILLS ? 0u : (base + row) % ARGMAX_ROWS_FILLS);
            }
            require_ok(ds4_gpu_tensor_write(c.logits, 0, v, (uint64_t)R * V * sizeof(float)), "argmax rows upload");
            for (uint32_t s = 0; s < 2u; s++) {
                c.out[s] = upload(NULL, R + guard);
                require_ok(ds4_gpu_tensor_fill_f32(c.out[s], 17.25f, R + guard), "argmax rows poison");
            }
            rows_fusion_run(argmax_rows_call, &c, true);
            rows_fusion_run(argmax_rows_call, &c, false);
            differing += rows_fusion_differing(c.out[0], c.out[1], R + guard);
            compared += R + guard;
            if (base < ARGMAX_ROWS_FILLS) {
                ds4_gpu_tensor_free(c.out[0]);
                ds4_gpu_tensor_free(c.out[1]);
            }
        }
        char what[224];
        snprintf(what, sizeof(what), "core argmax rows kernel at Qwen3.8's vocabulary (%u logits), %u row%s, one "
                 "dispatch (fused) against the one-row core argmax a row (unfused); ties, NaN, infinities, the floor",
                 V, R, R == 1u ? "" : "s");
        rows_fusion_line(what, differing, compared, argmax_rows_call, &c);
        ds4_gpu_tensor_free(c.out[0]);
        ds4_gpu_tensor_free(c.out[1]);
        ds4_gpu_tensor_free(c.logits);
        free(v);
    }
    ds4_gpu_tensor_free(c.tmp);
}

typedef struct {
    arena_t *a;
    uint64_t g_e, g_h;
    uint32_t E, hc, T;
    ds4_gpu_tensor *e, *R, *proj, *cat[2], *out[2];
} mtp_rows_ctx;

static void mtp_rows_call(void *p, bool fused) {
    mtp_rows_ctx *c = p;
    const uint32_t E = c->E, hc = c->hc;
    if (fused) {
        require_ok(ds4_gpu_qwen4_mtp_stage_rows_tensor(c->cat[0], c->e, c->R, c->a->base, c->a->size, c->g_e, c->g_h,
                                                       E, hc, 1e-6f, c->T) &&
                   ds4_gpu_qwen4_mtp_combine_rows_tensor(c->out[0], c->proj, E, hc, c->T), "mtp rows stage and combine");
        return;
    }
    const uint64_t emb = (uint64_t)E * sizeof(float);
    for (uint32_t t = 0; t < c->T; t++) {
        ds4_gpu_tensor *e_row = ds4_gpu_tensor_view(c->e, t * emb, emb);
        ds4_gpu_tensor *R_row = ds4_gpu_tensor_view(c->R, t * hc * emb, hc * emb);
        ds4_gpu_tensor *cat_row = ds4_gpu_tensor_view(c->cat[1], t * (hc + 1u) * 2u * emb, (hc + 1u) * 2u * emb);
        ds4_gpu_tensor *proj_row = ds4_gpu_tensor_view(c->proj, t * (hc + 1u) * emb, (hc + 1u) * emb);
        ds4_gpu_tensor *out_row = ds4_gpu_tensor_view(c->out[1], t * hc * emb, hc * emb);
        require_ok(e_row && R_row && cat_row && proj_row && out_row &&
                   ds4_gpu_qwen4_mtp_stage_tensor(cat_row, e_row, R_row, c->a->base, c->a->size, c->g_e, c->g_h,
                                                  E, hc, 1e-6f) &&
                   ds4_gpu_qwen4_mtp_combine_tensor(out_row, proj_row, E, hc), "mtp stage and combine a row");
        ds4_gpu_tensor_free(out_row); ds4_gpu_tensor_free(proj_row); ds4_gpu_tensor_free(cat_row);
        ds4_gpu_tensor_free(R_row); ds4_gpu_tensor_free(e_row);
    }
}

static void test_rows_fusion_mtp(arena_t *a) {
    const uint32_t E = 2560u, hc = 4u, guard = 17u;
    double *shadow = NULL;
    mtp_rows_ctx c = { .a = a, .E = E, .hc = hc };
    c.g_e = arena_f32(a, E, &shadow, 0.5f, 1.5f); free(shadow);
    c.g_h = arena_f32(a, (uint64_t)hc * E, &shadow, 0.5f, 1.5f); free(shadow);
    for (uint32_t T = 1u; T <= 4u; T++) {
        c.T = T;
        const uint64_t cat_n = (uint64_t)T * (hc + 1u) * 2u * E, out_n = (uint64_t)T * hc * E;
        float *e = rand_vec((uint64_t)T * E, 1.0f), *R = rand_vec(out_n, 1.0f);
        float *proj = rand_vec((uint64_t)T * (hc + 1u) * E, 1.0f);
        c.e = upload(e, (uint64_t)T * E);
        c.R = upload(R, out_n);
        c.proj = upload(proj, (uint64_t)T * (hc + 1u) * E);
        for (uint32_t s = 0; s < 2u; s++) {
            c.cat[s] = rows_fusion_poisoned(cat_n + guard);
            c.out[s] = rows_fusion_poisoned(out_n + guard);
        }
        rows_fusion_run(mtp_rows_call, &c, true);
        rows_fusion_run(mtp_rows_call, &c, false);
        const uint64_t differing = rows_fusion_differing(c.cat[0], c.cat[1], cat_n + guard) +
                                   rows_fusion_differing(c.out[0], c.out[1], out_n + guard);
        char what[160];
        snprintf(what, sizeof(what), "MTP stage and combine rows E=%u hc=%u, %u row%s", E, hc, T, T == 1u ? "" : "s");
        rows_fusion_line(what, differing, cat_n + out_n + 2u * guard, mtp_rows_call, &c);
        for (uint32_t s = 0; s < 2u; s++) { ds4_gpu_tensor_free(c.cat[s]); ds4_gpu_tensor_free(c.out[s]); }
        ds4_gpu_tensor_free(c.proj); ds4_gpu_tensor_free(c.R); ds4_gpu_tensor_free(c.e);
        free(proj); free(R); free(e);
    }
}

typedef struct {
    uint32_t H, Hkv, D, Hi, Di, k_blocks, ratio, sel_stride, pos0, T;
    ds4_gpu_tensor *kc, *vc, *bk, *q, *gate, *iqn, *o[2];
    ds4_gpu_tensor *score, *tile_max, *sel_blocks, *sel_tokens, *n_sel, *part;
} attn_rows_ctx;

static void attn_rows_block(attn_rows_ctx *c, ds4_gpu_tensor *q_rows, ds4_gpu_tensor *gate_rows,
                            ds4_gpu_tensor *iqn_rows, ds4_gpu_tensor *o_rows, uint32_t n_blocks_after,
                            uint32_t cpos0, uint32_t cT) {
    const uint64_t q_bytes = (uint64_t)c->H * c->D * sizeof(float), iq_bytes = (uint64_t)c->Hi * c->Di * sizeof(float);
    const float scale = 1.0f / sqrtf((float)c->D);
    const uint32_t sparse_pos = (c->k_blocks + 1u) * c->ratio - 1u, clast = cpos0 + cT - 1u;
    const uint32_t n_dense = clast < sparse_pos ? cT : (sparse_pos > cpos0 ? sparse_pos - cpos0 : 0u);
    if (n_dense) {
        require_ok(ds4_gpu_qwen4_attn_decode_tensor(o_rows, q_rows, gate_rows, c->kc, c->vc, c->sel_tokens, c->n_sel,
                                                    c->part, n_dense, c->H, c->Hkv, c->D, cpos0, false,
                                                    c->sel_stride, scale), "attention rows: dense rows");
    }
    if (n_dense >= cT) return;
    const uint32_t n_sparse = cT - n_dense, sp0 = cpos0 + n_dense;
    ds4_gpu_tensor *q = ds4_gpu_tensor_view(q_rows, n_dense * q_bytes, n_sparse * q_bytes);
    ds4_gpu_tensor *gate = ds4_gpu_tensor_view(gate_rows, n_dense * q_bytes, n_sparse * q_bytes);
    ds4_gpu_tensor *o = ds4_gpu_tensor_view(o_rows, n_dense * q_bytes, n_sparse * q_bytes);
    ds4_gpu_tensor *iqn = ds4_gpu_tensor_view(iqn_rows, n_dense * iq_bytes, n_sparse * iq_bytes);
    require_ok(q && gate && o && iqn &&
               ds4_gpu_core_indexer_block_scores_tensor(c->score, c->tile_max, iqn, c->bk, n_sparse, n_blocks_after,
                                                        c->Hi, c->Di, sp0, c->ratio) &&
               ds4_gpu_core_indexer_topk_radix_tensor(c->sel_blocks, c->score, c->tile_max, n_blocks_after, n_sparse,
                                                      c->k_blocks) &&
               ds4_gpu_core_expand_block_selection_tensor(c->sel_tokens, c->n_sel, c->sel_blocks, n_sparse,
                                                          c->k_blocks, c->ratio, sp0, c->sel_stride) &&
               ds4_gpu_qwen4_attn_decode_tensor(o, q, gate, c->kc, c->vc, c->sel_tokens, c->n_sel, c->part, n_sparse,
                                                c->H, c->Hkv, c->D, sp0, true, c->sel_stride, scale),
               "attention rows: selected rows");
    ds4_gpu_tensor_free(iqn); ds4_gpu_tensor_free(o); ds4_gpu_tensor_free(gate); ds4_gpu_tensor_free(q);
}

static void attn_rows_pairs(attn_rows_ctx *c) {
    const uint64_t q_bytes = (uint64_t)c->H * c->D * sizeof(float), iq_bytes = (uint64_t)c->Hi * c->Di * sizeof(float);
    for (uint32_t sub0 = 0; sub0 < c->T; sub0 += 2u) {
        const uint32_t subT = c->T - sub0 > 2u ? 2u : c->T - sub0;
        ds4_gpu_tensor *q = ds4_gpu_tensor_view(c->q, sub0 * q_bytes, subT * q_bytes);
        ds4_gpu_tensor *gate = ds4_gpu_tensor_view(c->gate, sub0 * q_bytes, subT * q_bytes);
        ds4_gpu_tensor *o = ds4_gpu_tensor_view(c->o[1], sub0 * q_bytes, subT * q_bytes);
        ds4_gpu_tensor *iqn = ds4_gpu_tensor_view(c->iqn, sub0 * iq_bytes, subT * iq_bytes);
        require_ok(q && gate && o && iqn, "attention rows: pair views");
        attn_rows_block(c, q, gate, iqn, o, (c->pos0 + sub0 + subT) / c->ratio, c->pos0 + sub0, subT);
        ds4_gpu_tensor_free(iqn); ds4_gpu_tensor_free(o); ds4_gpu_tensor_free(gate); ds4_gpu_tensor_free(q);
    }
}

static void attn_rows_call(void *p, bool fused) {
    attn_rows_ctx *c = p;
    const char *value = getenv("DS4_QWEN4_ATTN_QUERY_GROUP");
    char *saved = value ? strdup(value) : NULL;
    require_ok(!value || saved != NULL, "attention rows: save query group environment");
    setenv("DS4_QWEN4_ATTN_QUERY_GROUP", fused ? "12" : "4", 1);
    if (fused) attn_rows_block(c, c->q, c->gate, c->iqn, c->o[0], (c->pos0 + c->T) / c->ratio, c->pos0, c->T);
    else attn_rows_pairs(c);
    if (saved) setenv("DS4_QWEN4_ATTN_QUERY_GROUP", saved, 1);
    else unsetenv("DS4_QWEN4_ATTN_QUERY_GROUP");
    free(saved);
}

static void test_rows_fusion_attention(void) {
    const uint32_t positions[] = {28u, 37u, 100u, 2046u, 2047u, 2048u, 2049u, 2050u, 2051u, 2052u, 2053u, 2054u, 2055u,
                                  5000u, 5001u, 5002u, 5003u, 16380u, 16381u, 16384u, 16385u, 16400u, 16401u, 16402u,
                                  16403u};
    const uint32_t cap = 16420u, guard = 17u, max_rows = 8u;
    attn_rows_ctx c = { .H = 24u, .Hkv = 2u, .D = 256u, .Hi = 4u, .Di = 128u, .k_blocks = 512u, .ratio = 4u };
    c.sel_stride = c.k_blocks * c.ratio + c.ratio;
    const uint64_t q_dim = (uint64_t)c.H * c.D, kv_dim = (uint64_t)c.Hkv * c.D, iq_dim = (uint64_t)c.Hi * c.Di;
    const uint64_t n_block_cap = cap / c.ratio + 1u;
    uint16_t *kh = malloc(cap * kv_dim * 2u), *vh = malloc(cap * kv_dim * 2u), *bh = malloc(n_block_cap * c.Di * 2u);
    require_ok(kh && vh && bh, "attention rows: host caches");
    for (uint64_t i = 0; i < cap * kv_dim; i++) { kh[i] = f32_to_f16(frand()); vh[i] = f32_to_f16(frand()); }
    for (uint64_t i = 0; i < n_block_cap * c.Di; i++) bh[i] = f32_to_f16(frand());
    c.kc = ds4_gpu_tensor_alloc(cap * kv_dim * 2u);
    c.vc = ds4_gpu_tensor_alloc(cap * kv_dim * 2u);
    c.bk = ds4_gpu_tensor_alloc(n_block_cap * c.Di * 2u);
    c.tile_max = ds4_gpu_tensor_alloc(max_rows * (n_block_cap / 8u + 1u) * sizeof(uint32_t));
    c.sel_blocks = ds4_gpu_tensor_alloc(max_rows * c.k_blocks * sizeof(int32_t));
    c.sel_tokens = ds4_gpu_tensor_alloc(max_rows * (uint64_t)c.sel_stride * sizeof(int32_t));
    c.n_sel = ds4_gpu_tensor_alloc(max_rows * sizeof(uint32_t));
    require_ok(c.kc && c.vc && c.bk && c.tile_max && c.sel_blocks && c.sel_tokens && c.n_sel &&
               ds4_gpu_tensor_write(c.kc, 0, kh, cap * kv_dim * 2u) &&
               ds4_gpu_tensor_write(c.vc, 0, vh, cap * kv_dim * 2u) &&
               ds4_gpu_tensor_write(c.bk, 0, bh, n_block_cap * c.Di * 2u), "attention rows: caches");
    c.score = upload(NULL, max_rows * n_block_cap);
    c.part = upload(NULL, ds4_gpu_core_gqa_attn_part_floats(max_rows, c.H, c.D));
    const uint32_t cap_before = ds4_gpu_verify_rows_exact();
    for (uint32_t pi = 0; pi < sizeof(positions) / sizeof(positions[0]); pi++) {
        for (uint32_t T = 3u; T <= max_rows; T++) {
            ds4_gpu_set_verify_rows_exact(T <= 4u ? 4u : max_rows);
            c.pos0 = positions[pi];
            c.T = T;
            float *qh = rand_vec(T * q_dim, 1.0f), *gh = rand_vec(T * q_dim, 1.0f), *ih = rand_vec(T * iq_dim, 1.0f);
            c.q = upload(qh, T * q_dim);
            c.gate = upload(gh, T * q_dim);
            c.iqn = upload(ih, T * iq_dim);
            c.o[0] = rows_fusion_poisoned(T * q_dim + guard);
            c.o[1] = rows_fusion_poisoned(T * q_dim + guard);
            rows_fusion_run(attn_rows_call, &c, true);
            rows_fusion_run(attn_rows_call, &c, false);
            const uint64_t differing = rows_fusion_differing(c.o[0], c.o[1], T * q_dim + guard);
            char what[160];
            snprintf(what, sizeof(what), "attention %u rows as one block at position %u (%u/%u heads of %u, top %u blocks)",
                     T, c.pos0, c.H, c.Hkv, c.D, c.k_blocks);
            rows_fusion_line(what, differing, T * q_dim + guard, attn_rows_call, &c);
            ds4_gpu_tensor_free(c.o[1]); ds4_gpu_tensor_free(c.o[0]);
            ds4_gpu_tensor_free(c.iqn); ds4_gpu_tensor_free(c.gate); ds4_gpu_tensor_free(c.q);
            free(ih); free(gh); free(qh);
        }
    }
    ds4_gpu_set_verify_rows_exact(cap_before);
    ds4_gpu_tensor *all[] = {c.part, c.score, c.n_sel, c.sel_tokens, c.sel_blocks, c.tile_max, c.bk, c.vc, c.kc};
    for (uint32_t i = 0; i < sizeof(all) / sizeof(all[0]); i++) ds4_gpu_tensor_free(all[i]);
    free(bh); free(vh); free(kh);
}

static void test_rows_fusions(arena_t *a) {
    printf("rows fusions (fused against the dispatches each replaces) and the core argmax rows kernel\n");
    test_rows_fusion_q_join(a);
    test_core_argmax_rows();
    test_rows_fusion_mtp(a);
    test_rows_fusion_attention();
    printf("Qwen rows fusions and the core argmax rows kernel: every fused dispatch is the bytes of the dispatches "
           "it stands for: PASS\n");
}
#endif

static void test_multi_gemv(arena_t *a, uint32_t E, uint32_t T) {
    const uint32_t rows[4] = { 64, 48, 32, 16 };
    const uint32_t types[4] = { E % 256 == 0 ? 12u : 8u, 30u, 2u, 1u };
    double *sh[4];
    uint64_t offs[4];
    offs[0] = E % 256 == 0 ? arena_q4_K(a, rows[0], E, &sh[0], 0.05f) : arena_q8_0(a, rows[0], E, &sh[0], 0.05f);
    offs[1] = arena_bf16(a, (uint64_t)rows[1] * E, &sh[1], 0.05f);
    offs[2] = arena_q4_0(a, rows[2], E, &sh[2], 0.05f);
    offs[3] = arena_f16(a, (uint64_t)rows[3] * E, &sh[3], 0.05f);
    float *x = rand_vec((uint64_t)T * E, 1.0f);
    ds4_gpu_tensor *gx = upload(x, (uint64_t)T * E);
    ds4_gpu_tensor *outs[4];
    for (int i = 0; i < 4; i++) outs[i] = upload(NULL, (uint64_t)T * rows[i]);
    require_ok(ds4_gpu_qwen4_multi_gemv_tensor(gx, T, E, 4, outs, a->base, a->size, offs, types, rows), "multi gemv");
    for (int i = 0; i < 4; i++) {
        double *ref = malloc((uint64_t)T * rows[i] * sizeof(double));
        for (uint32_t t = 0; t < T; t++)
            for (uint32_t r = 0; r < rows[i]; r++) {
                double acc = 0.0;
                for (uint32_t k = 0; k < E; k++) acc += sh[i][(uint64_t)r * E + k] * x[(uint64_t)t * E + k];
                ref[(uint64_t)t * rows[i] + r] = acc;
            }
        char name[96];
        snprintf(name, sizeof(name), "multi gemv out%d type %u rows %u T=%u", i, types[i], rows[i], T);
        check_tensor(name, outs[i], ref, (uint64_t)T * rows[i], 3e-5);
        free(ref); free(sh[i]); ds4_gpu_tensor_free(outs[i]);
    }
    ds4_gpu_tensor_free(gx); free(x);
}

#ifndef __APPLE__
static void test_half_expert_tiles(arena_t *a, uint32_t T, uint32_t type, uint32_t dtype, uint32_t F) {
    const uint32_t E = 256, NE = 4, NS = 2, NO = 3, cap = T+7, guard = 16;
    const uint32_t DF = dtype == 10 ? (F+255u)/256u*256u : F;
    double *gw, *uw, *dw;
    uint64_t go = arena_tier(a,type,(uint64_t)NE*F,E,&gw);
    uint64_t uo = arena_tier(a,type,(uint64_t)NE*F,E,&uw);
    uint64_t d = arena_tier(a,dtype,(uint64_t)NE*E,DF,&dw);
    float *x = rand_vec((uint64_t)T*E,1.0f);
    int32_t *sel = malloc((uint64_t)T*NS*4);
    require_ok(sel != NULL,"half tile selections allocation");
    for (uint32_t t = 0; t < T; t++) { sel[t*NS] = 0; sel[t*NS+1] = 1+t%2; }
    ds4_gpu_tensor *gx = upload(x,(uint64_t)T*E);
    ds4_gpu_tensor *gs = ds4_gpu_tensor_alloc((uint64_t)T*NS*4);
    ds4_gpu_tensor *gl = ds4_gpu_tensor_alloc((uint64_t)NE*cap*4);
    ds4_gpu_tensor *gc = ds4_gpu_tensor_alloc(NE*4);
    uint64_t nm = (uint64_t)T*NO*F, np = (uint64_t)T*NO*E;
    ds4_gpu_tensor *gm = upload(NULL,nm+guard), *gp = upload(NULL,np+guard);
    require_ok(gs && gl && gc && ds4_gpu_tensor_write(gs,0,sel,(uint64_t)T*NS*4),"half tile selection upload");
    const float sentinel = -1234.5f;
    require_ok(ds4_gpu_tensor_fill_f32(gm,sentinel,nm+guard) &&
               ds4_gpu_tensor_fill_f32(gp,sentinel,np+guard),"half tile sentinels");
    require_ok(ds4_gpu_core_moe_build_lists_tensor(gl,gc,gs,T,NS,NE,cap),"half tile list build");
    int32_t counts[NE];
    require_ok(ds4_gpu_tensor_read(gc,0,counts,sizeof(counts)),"half tile counts read");
    require_ok(counts[0] == (int32_t)T && counts[1]+counts[2] == (int32_t)T && counts[3] == 0,
               "half tile hot and empty experts");
    require_ok(ds4_gpu_core_moe_mm_mid_tensor(gm,gx,gl,gc,a->base,a->size,go,uo,type,NE,T,NS,NO,E,F,cap),"half tile mid");
    require_ok(ds4_gpu_core_moe_mm_down_tensor(gp,gm,gl,gc,a->base,a->size,d,dtype,NE,T,NS,NO,F,E,cap),"half tile down");
    float *mid = download(gm,nm+guard), *part = download(gp,np+guard);
    for (uint64_t i = nm; i < nm+guard; i++) require_ok(mid[i] == sentinel,"half tile mid tail");
    for (uint64_t i = np; i < np+guard; i++) require_ok(part[i] == sentinel,"half tile down tail");
    for (uint32_t t = 0; t < T; t++) {
        for (uint32_t f = 0; f < F; f++) require_ok(mid[((uint64_t)t*NO+NS)*F+f] == sentinel,"half tile reserved mid slot");
        for (uint32_t e = 0; e < E; e++) require_ok(part[((uint64_t)t*NO+NS)*E+e] == sentinel,"half tile reserved down slot");
    }
    const uint32_t samples[] = {0,1,31,32,63,64,127,128,1023,T-1};
    float got[sizeof(samples)/sizeof(samples[0])*NS*(E+F)];
    double ref[sizeof(got)/sizeof(got[0])];
    uint32_t n = 0;
    for (uint32_t j = 0; j < sizeof(samples)/sizeof(samples[0]); j++) {
        uint32_t t = samples[j];
        if (t >= T) continue;
        for (uint32_t s = 0; s < NS; s++) {
            uint32_t e = sel[t*NS+s];
            for (uint32_t f = 0; f < F; f++) {
                double g = 0, u = 0;
                for (uint32_t k = 0; k < E; k++) {
                    double v = (_Float16)x[(uint64_t)t*E+k];
                    g += (double)(_Float16)(float)gw[((uint64_t)e*F+f)*E+k]*v;
                    u += (double)(_Float16)(float)uw[((uint64_t)e*F+f)*E+k]*v;
                }
                got[n] = mid[((uint64_t)t*NO+s)*F+f]; ref[n++] = silu_d(g)*u;
            }
            for (uint32_t r = 0; r < E; r++) {
                double v = 0;
                for (uint32_t k = 0; k < F; k++)
                    v += (double)(_Float16)(float)dw[((uint64_t)e*E+r)*DF+k]*
                         (double)(_Float16)mid[((uint64_t)t*NO+s)*F+k];
                got[n] = part[((uint64_t)t*NO+s)*E+r]; ref[n++] = v;
            }
        }
    }
    char name[96];
    snprintf(name,sizeof(name),"half expert reference type=%u/%u T=%u F=%u",type,dtype,T,F);
    check_close(name,got,ref,n,3e-5);
    free(mid); free(part); free(sel); free(x); free(gw); free(uw); free(dw);
    ds4_gpu_tensor_free(gx); ds4_gpu_tensor_free(gs); ds4_gpu_tensor_free(gl);
    ds4_gpu_tensor_free(gc); ds4_gpu_tensor_free(gm); ds4_gpu_tensor_free(gp);
}
#endif

#ifdef __APPLE__
static void test_batch_mm_q8(arena_t *a, uint32_t in_dim, uint32_t rows, uint32_t T) {
    double *sh;
    const uint64_t off = arena_q8_0(a, rows, in_dim, &sh, 0.05f);
    float *x = rand_vec((uint64_t)T * in_dim, 1.0f);
    double *ref = malloc((uint64_t)T * rows * sizeof(double));
    for (uint32_t t = 0; t < T; t++)
        for (uint32_t r = 0; r < rows; r++) {
            double acc = 0.0;
            for (uint32_t k = 0; k < in_dim; k++) acc += sh[(uint64_t)r * in_dim + k] * x[(uint64_t)t * in_dim + k];
            ref[(uint64_t)t * rows + r] = acc;
        }
    ds4_gpu_tensor *gx = upload(x, (uint64_t)T * in_dim);
    ds4_gpu_tensor *gout = upload(NULL, (uint64_t)T * rows), *gmv = upload(NULL, (uint64_t)T * rows);
    require_ok(ds4_gpu_qwen4_batch_mm_q8_tensor(gout, gx, a->base, a->size, off, T, in_dim, rows), "batch mm q8");
    require_ok(ds4_gpu_qwen4_matmul_q8_0_tensor(gmv, a->base, a->size, off, in_dim, rows, gx, T), "batch mm q8 matvec");
    char name[96];
    snprintf(name, sizeof(name), "batch mm q8 %ux%u T=%u", rows, in_dim, T);
    check_tensor(name, gout, ref, (uint64_t)T * rows, 3e-5);
    float *am = download(gout, (uint64_t)T * rows), *bm = download(gmv, (uint64_t)T * rows);
    double worst = 0.0, scale = 0.0;
    for (uint64_t i = 0; i < (uint64_t)T * rows; i++) {
        const double d = fabs((double)am[i] - (double)bm[i]);
        if (d > worst) worst = d;
        if (fabs((double)bm[i]) > scale) scale = fabs((double)bm[i]);
    }
    require_ok(worst <= 2e-6 * scale + 1e-6, "batch mm q8 within rounding of the matvec");
    free(bm); free(am); free(ref); free(x); free(sh);
    ds4_gpu_tensor_free(gmv); ds4_gpu_tensor_free(gout); ds4_gpu_tensor_free(gx);
}

#endif

static void test_dense_mm(arena_t *a, uint32_t in_dim, uint32_t rows, uint32_t T, uint32_t wtype) {
    double *sh;
    uint64_t off = wtype == 8u ? arena_q8_0(a, rows, in_dim, &sh, 0.05f)
                 : wtype == 1u ? arena_f16(a, (uint64_t)rows * in_dim, &sh, 0.05f)
                               : arena_f32(a, (uint64_t)rows * in_dim, &sh, -0.05f, 0.05f);
    float *x = rand_vec((uint64_t)T * in_dim, 1.0f);
    double *ref = malloc((uint64_t)T * rows * sizeof(double));
    for (uint32_t t = 0; t < T; t++)
        for (uint32_t r = 0; r < rows; r++) {
            double acc = 0.0;
            for (uint32_t k = 0; k < in_dim; k++) acc += sh[(uint64_t)r * in_dim + k] * x[(uint64_t)t * in_dim + k];
            ref[(uint64_t)t * rows + r] = acc;
        }
    ds4_gpu_tensor *gx = upload(x, (uint64_t)T * in_dim);
    ds4_gpu_tensor *gout = upload(NULL, (uint64_t)T * rows);
    require_ok(ds4_gpu_qwen4_dense_mm_tensor(gout, gx, a->base, a->size, off, wtype, T, in_dim, rows), "dense mm");
    char name[96];
    snprintf(name, sizeof(name), "dense mm type %u %ux%u T=%u", wtype, rows, in_dim, T);
    check_tensor(name, gout, ref, (uint64_t)T * rows, 3e-5);
    free(ref); free(x); free(sh);
    ds4_gpu_tensor_free(gout); ds4_gpu_tensor_free(gx);
}

#ifndef __APPLE__
static void test_dense_mm_large(arena_t *a, uint32_t wtype) {
    const uint32_t K = 64, M = 2051, T = 8201, patterns = 17, guard = 64;
    const uint64_t count = (uint64_t)T*M;
    double *weights;
    const uint64_t off = wtype == 8
        ? arena_q8_0(a, M, K, &weights, 0.05f)
        : arena_f16(a, (uint64_t)M*K, &weights, 0.05f);
    float *rows = rand_vec((uint64_t)patterns*K, 1.0f);
    float *x = malloc((uint64_t)T*K*sizeof(*x));
    double *dots = calloc((uint64_t)patterns*M, sizeof(*dots));
    double *ref = malloc((count+guard)*sizeof(*ref));
    require_ok(x && dots && ref && rows, "large dense allocations");
    for (uint32_t p = 0; p < patterns; p++)
        for (uint32_t m = 0; m < M; m++)
            for (uint32_t k = 0; k < K; k++)
                dots[(uint64_t)p*M+m] += weights[(uint64_t)m*K+k]*rows[p*K+k];
    for (uint32_t t = 0; t < T; t++) {
        memcpy(x+(uint64_t)t*K, rows+(t%patterns)*K, K*sizeof(*x));
        memcpy(ref+(uint64_t)t*M, dots+(t%patterns)*M, M*sizeof(*ref));
    }
    for (uint32_t i = 0; i < guard; i++) ref[count+i] = 17.25;
    ds4_gpu_tensor *gx = upload(x, (uint64_t)T*K);
    ds4_gpu_tensor *out = upload(NULL, count+guard);
    for (unsigned repeat = 0; repeat < 2; repeat++) {
        require_ok(ds4_gpu_tensor_fill_f32(out, 17.25f, count+guard), "large dense guard fill");
        require_ok(ds4_gpu_qwen4_dense_mm_tensor(out, gx, a->base, a->size,
            off, wtype, T, K, M), "large dense projection");
        check_tensor(wtype == 8 ? "large Q8 dense output" : "large F16 dense output",
                     out, ref, count, 3e-5);
        float got_guard[64];
        require_ok(ds4_gpu_tensor_read(out, count*4u, got_guard, sizeof(got_guard)), "large dense guard read");
        for (unsigned i = 0; i < guard; i++) require_ok(got_guard[i] == 17.25f, "large dense output guard");
    }
    ds4_gpu_tensor_free(out); ds4_gpu_tensor_free(gx);
    free(ref); free(dots); free(x); free(rows); free(weights);
}
#endif

#ifdef __APPLE__
typedef int (*dense_rows_call)(void *ctx, uint32_t form);

static double dense_rows_best_us(dense_rows_call call, void *ctx, uint32_t form) {
    require_ok(call(ctx, form) && ds4_gpu_synchronize(), "dense rows timing: warm-up call");
    double best = 0.0;
    for (uint32_t rep = 0; rep < 5u; rep++) {
        const double t0 = bench_now();
        require_ok(ds4_gpu_begin_commands(), "dense rows timing: begin");
        for (uint32_t i = 0; i < 10u; i++) require_ok(call(ctx, form), "dense rows timing: timed call");
        require_ok(ds4_gpu_end_commands() && ds4_gpu_synchronize(), "dense rows timing: end and wait");
        const double us = 1e6 * (bench_now() - t0) / 10.0;
        if (rep == 0u || us < best) best = us;
    }
    return best;
}

static bool dense_rows_env_set(const char *name) {
    const char *e = getenv(name);
    return e && e[0] && strcmp(e, "0") != 0;
}

static uint32_t dense_rows_env_u32(const char *name) {
    const char *e = getenv(name);
    return e && e[0] ? (uint32_t)strtoul(e, NULL, 10) : 0u;
}

typedef struct {
    const arena_t *a;
    uint64_t off;
    uint32_t in, out, stride, T;
    const ds4_gpu_tensor *x;
    ds4_gpu_tensor *y;
} hc_down_rows_ctx;

static int hc_down_rows_call(void *p, uint32_t nr0) {
    const hc_down_rows_ctx *c = p;
    return ds4_gpu_matmul_f16_rows_exact_nr0_tensor(c->y, c->stride, c->a->base, c->a->size, c->off, c->in, c->out,
                                                    c->x, c->T, nr0);
}

static void check_hc_down_rows_nr0(arena_t *a, bool timing) {
    const uint32_t in = 10240, out = 320, stride = out + 3u, R = 8;
    const uint32_t env = dense_rows_env_u32("DS4_METAL_QWEN4_HC_DOWN_NR0");
    const uint32_t only = env == 2u || env == 4u ? env : 0u;
    const uint64_t used = a->used;
    double *shadow;
    const uint64_t off = arena_f16(a, (uint64_t)out * in, &shadow, 0.05f);
    free(shadow);
    float *x = rand_vec((uint64_t)R * in, 1.0f);
    for (uint64_t i = 0; i < (uint64_t)R * in; i += 97u) x[i] *= 4096.0f;
    for (uint64_t i = 5; i < (uint64_t)R * in; i += 131u) x[i] = ldexpf(x[i], -30);
    const uint64_t n_out = (uint64_t)R * stride + 1u;
    float *poison = poison_vec(n_out);
    ds4_gpu_tensor *gx = upload(x, (uint64_t)R * in), *gref = upload(poison, n_out), *gy = upload(poison, n_out);
    hc_down_rows_ctx c = { a, off, in, out, stride, 0u, gx, gy };
    uint64_t compared = 0;
    char name[160];
    for (uint32_t T = 2; T <= R; T++) {
        require_ok(ds4_gpu_tensor_write(gref, 0, poison, n_out * 4u), "hc down rows: poison the one-row outputs");
        for (uint32_t t = 0; t < T; t++) {
            ds4_gpu_tensor *xv = ds4_gpu_tensor_view(gx, (uint64_t)t * in * 4u, (uint64_t)in * 4u);
            ds4_gpu_tensor *ov = ds4_gpu_tensor_view(gref, (uint64_t)t * stride * 4u, (uint64_t)out * 4u);
            require_ok(xv && ov && ds4_gpu_matmul_f16_tensor(ov, a->base, a->size, off, in, out, xv, 1),
                       "hc down rows: one row alone");
            ds4_gpu_tensor_free(ov);
            ds4_gpu_tensor_free(xv);
        }
        require_ok(ds4_gpu_synchronize(), "hc down rows: one-row synchronize");
        float *want = download(gref, n_out);
        c.T = T;
        for (uint32_t nr0 = 1; nr0 <= 4u; nr0 *= 2u) {
            if (only && nr0 != 1u && nr0 != only) continue;
            snprintf(name, sizeof(name), "hc down rows %u->%u, %u rows, nr0 %u == the one-row kernel a row at a time",
                     in, out, T, nr0);
            require_ok(ds4_gpu_tensor_write(gy, 0, poison, n_out * 4u), "hc down rows: poison the rows outputs");
            require_ok(hc_down_rows_call(&c, nr0) && ds4_gpu_synchronize(), name);
            check_bits(name, gy, want, n_out);
            compared += (uint64_t)T * out;
        }
        free(want);
    }
    printf("ok: hc down rows %u->%u at 2-8 rows, nr0 1 and %s: %llu outputs equal to one row at a time bit for bit, "
           "poisoned outputs and stride gaps untouched\n", in, out, only == 2u ? "2" : only == 4u ? "4" : "2 and 4",
           (unsigned long long)compared);
    if (timing) {
        c.stride = out;
        for (uint32_t T = 2; T <= R; T++) {
            c.T = T;
            const double us1 = dense_rows_best_us(hc_down_rows_call, &c, 1u);
            const double us2 = only == 4u ? 0.0 : dense_rows_best_us(hc_down_rows_call, &c, 2u);
            const double us4 = only == 2u ? 0.0 : dense_rows_best_us(hc_down_rows_call, &c, 4u);
            printf("timing: qwen4 hc down rows %u->%u T=%u: nr1 %.2f us", in, out, T, us1);
            if (only != 4u) printf(", nr2 %.2f us", us2);
            if (only != 2u) printf(", nr4 %.2f us", us4);
            printf(" a call (best of 5 x 10)\n");
        }
    }
    ds4_gpu_tensor_free(gy); ds4_gpu_tensor_free(gref); ds4_gpu_tensor_free(gx);
    free(poison); free(x);
    a->used = used;
}

static float *q8_one_row_want(const arena_t *a, uint64_t off, uint32_t in, uint32_t out, const ds4_gpu_tensor *gx,
                              ds4_gpu_tensor *gref, const float *poison, uint64_t n_out, uint32_t T) {
    require_ok(ds4_gpu_tensor_write(gref, 0, poison, n_out * 4u), "q8 rows: poison the one-row outputs");
    for (uint32_t t = 0; t < T; t++) {
        ds4_gpu_tensor *xv = ds4_gpu_tensor_view(gx, (uint64_t)t * in * 4u, (uint64_t)in * 4u);
        ds4_gpu_tensor *ov = ds4_gpu_tensor_view(gref, (uint64_t)t * out * 4u, (uint64_t)out * 4u);
        require_ok(xv && ov && ds4_gpu_qwen4_matmul_q8_0_tensor(ov, a->base, a->size, off, in, out, xv, 1),
                   "q8 rows: one row alone");
        ds4_gpu_tensor_free(ov);
        ds4_gpu_tensor_free(xv);
    }
    require_ok(ds4_gpu_synchronize(), "q8 rows: one-row synchronize");
    return download(gref, n_out);
}

typedef struct {
    const arena_t *a;
    uint64_t off0, off1;
    uint32_t in, out0, out1, T;
    const ds4_gpu_tensor *x;
    ds4_gpu_tensor *y0, *y1;
} qkv_gate_ctx;

static int qkv_gate_call(void *p, uint32_t form) {
    const qkv_gate_ctx *c = p;
    if (form)
        return ds4_gpu_qwen4_q8_pair_tensor(c->y0, c->y1, c->a->base, c->a->size, c->off0, c->off1, c->in, c->out0,
                                            c->out1, c->x, c->T);
    return ds4_gpu_qwen4_matmul_q8_0_tensor(c->y0, c->a->base, c->a->size, c->off0, c->in, c->out0, c->x, c->T) &&
           ds4_gpu_qwen4_matmul_q8_0_tensor(c->y1, c->a->base, c->a->size, c->off1, c->in, c->out1, c->x, c->T);
}

static void check_qkv_gate_join(arena_t *a, bool timing) {
    const uint32_t in = 2560, out0 = 10240, out1 = 6144, R = 8;
    const uint64_t used = a->used;
    double *shadow;
    const uint64_t off0 = arena_q8_0(a, out0, in, &shadow, 0.05f);
    free(shadow);
    const uint64_t off1 = arena_q8_0(a, out1, in, &shadow, 0.05f);
    free(shadow);
    float *x = rand_vec((uint64_t)R * in, 1.0f);
    for (uint64_t i = 0; i < (uint64_t)R * in; i += 89u) x[i] *= 2048.0f;
    const uint64_t n0 = (uint64_t)(R + 1u) * out0, n1 = (uint64_t)(R + 1u) * out1;
    float *poison0 = poison_vec(n0), *poison1 = poison_vec(n1);
    ds4_gpu_tensor *gx = upload(x, (uint64_t)R * in);
    ds4_gpu_tensor *gref0 = upload(poison0, n0), *gref1 = upload(poison1, n1);
    ds4_gpu_tensor *gy0 = upload(poison0, n0), *gy1 = upload(poison1, n1);
    qkv_gate_ctx c = { a, off0, off1, in, out0, out1, 0u, gx, gy0, gy1 };
    bool joined = true;
    char name[160];
    for (uint32_t T = 2; T <= R; T++) {
        float *one0 = q8_one_row_want(a, off0, in, out0, gx, gref0, poison0, n0, T);
        float *one1 = q8_one_row_want(a, off1, in, out1, gx, gref1, poison1, n1, T);
        c.T = T;
        require_ok(ds4_gpu_tensor_write(gy0, 0, poison0, n0 * 4u) && ds4_gpu_tensor_write(gy1, 0, poison1, n1 * 4u),
                   "qkv+gate join: poison the separate outputs");
        snprintf(name, sizeof(name), "qkv+gate join %u rows: the two separate calls == one row at a time", T);
        require_ok(qkv_gate_call(&c, 0u) && ds4_gpu_synchronize(), name);
        check_bits(name, gy0, one0, n0);
        check_bits(name, gy1, one1, n1);
        float *sep0 = download(gy0, n0), *sep1 = download(gy1, n1);
        require_ok(ds4_gpu_tensor_write(gy0, 0, poison0, n0 * 4u) && ds4_gpu_tensor_write(gy1, 0, poison1, n1 * 4u),
                   "qkv+gate join: poison the joined outputs");
        const int took = qkv_gate_call(&c, 1u);
        require_ok(ds4_gpu_synchronize(), "qkv+gate join: synchronize");
        if (took) {
            snprintf(name, sizeof(name), "qkv+gate join %u rows: qkv == its separate call", T);
            check_bits(name, gy0, sep0, n0);
            snprintf(name, sizeof(name), "qkv+gate join %u rows: gate == its separate call", T);
            check_bits(name, gy1, sep1, n1);
        } else {
            joined = false;
            snprintf(name, sizeof(name), "qkv+gate join %u rows: refused with the outputs untouched", T);
            check_bits(name, gy0, poison0, n0);
            check_bits(name, gy1, poison1, n1);
        }
        free(sep1); free(sep0); free(one1); free(one0);
    }
    printf("ok: qkv+gate join %u->%u+%u at 2-8 rows: %s, poisoned outputs untouched\n", in, out0, out1,
           joined ? "both outputs of the one dispatch equal their separate calls and one row at a time bit for bit"
                  : "the join refused on this GPU (the two calls run), which equal one row at a time bit for bit");
    if (timing && joined) {
        for (uint32_t T = 2; T <= R; T++) {
            c.T = T;
            const double two = dense_rows_best_us(qkv_gate_call, &c, 0u);
            const double one = dense_rows_best_us(qkv_gate_call, &c, 1u);
            printf("timing: qwen4 qkv+gate join %u->%u+%u T=%u: two calls %.2f us, joined %.2f us a call "
                   "(best of 5 x 10)\n", in, out0, out1, T, two, one);
        }
    }
    ds4_gpu_tensor *ts[] = { gy1, gy0, gref1, gref0, gx };
    for (size_t i = 0; i < sizeof(ts) / sizeof(ts[0]); i++) ds4_gpu_tensor_free(ts[i]);
    free(poison1); free(poison0); free(x);
    a->used = used;
}

typedef struct {
    const arena_t *a;
    uint64_t up_off;
    uint32_t E, hc, rank, T;
    const ds4_gpu_tensor *xn, *lo;
    ds4_gpu_tensor *y;
} gate_mix_nsg_ctx;

static int gate_mix_nsg_call(void *p, uint32_t nsg) {
    const gate_mix_nsg_ctx *c = p;
    return ds4_gpu_qwen4_hc_gate_mix_nsg_tensor(c->y, c->xn, c->lo, c->a->base, c->a->size, c->up_off, 1u, c->T,
                                                c->E, c->hc, c->rank, nsg);
}

static void check_gate_mix_nsg(arena_t *a, bool timing) {
    static const char *const names[] = { "DS4_QWEN4_HC_QUAD" };
    char *saved[1];
    for (size_t i = 0; i < 1; i++) {
        const char *v = getenv(names[i]);
        saved[i] = v ? strdup(v) : NULL;
        require_ok(!v || saved[i], "gate mix nsg: save the environment");
    }
    const uint32_t env = dense_rows_env_u32("DS4_METAL_QWEN4_GATE_MIX_NSG");
    const uint32_t only = env == 8u || env == 16u ? env : 0u;
    require_ok(setenv("DS4_QWEN4_HC_QUAD", "1", 1) == 0, "gate mix nsg: take the three- to eight-row forms");
    const uint32_t E = 2560, hc = 4, rank = 320, dim = E * hc, R = 8;
    const uint64_t used = a->used;
    double *shadow;
    const uint64_t up_off = arena_f16(a, (uint64_t)dim * rank, &shadow, 0.05f);
    free(shadow);
    float *x = rand_vec((uint64_t)R * dim, 1.0f), *l = rand_vec((uint64_t)R * rank, 6.0f);
    const uint64_t n_out = (uint64_t)(R + 1u) * E;
    float *poison = poison_vec(n_out);
    ds4_gpu_tensor *gxn = upload(x, (uint64_t)R * dim), *glo = upload(l, (uint64_t)R * rank);
    ds4_gpu_tensor *gref = upload(poison, n_out), *gy = upload(poison, n_out);
    gate_mix_nsg_ctx ref = { a, up_off, E, hc, rank, 0u, gxn, glo, gref };
    gate_mix_nsg_ctx c = { a, up_off, E, hc, rank, 0u, gxn, glo, gy };
    uint64_t compared = 0;
    char name[160];
    const uint32_t top = ds4_gpu_qwen4_hc_mix_rows_takes(R, 1u, rank) ? R : 4u;
    for (uint32_t T = 2; T <= top; T++) {
        ref.T = c.T = T;
        require_ok(ds4_gpu_tensor_write(gref, 0, poison, n_out * 4u), "gate mix nsg: poison the nsg 4 outputs");
        require_ok(gate_mix_nsg_call(&ref, 4u) && ds4_gpu_synchronize(), "gate mix nsg: the nsg 4 call");
        float *want = download(gref, n_out);
        for (uint32_t nsg = 8; nsg <= 16u; nsg *= 2u) {
            if (only && nsg != only) continue;
            snprintf(name, sizeof(name), "hc gate mix %ux%u, %u rows, %u simdgroups == 4 simdgroups", dim, rank, T, nsg);
            require_ok(ds4_gpu_tensor_write(gy, 0, poison, n_out * 4u), "gate mix nsg: poison the outputs");
            require_ok(gate_mix_nsg_call(&c, nsg) && ds4_gpu_synchronize(), name);
            check_bits(name, gy, want, n_out);
            compared += (uint64_t)T * E;
        }
        free(want);
    }
    printf("ok: hc gate mix %ux%u at 2-%u rows (the simdgroup count asked of the call, DS4_QWEN4_HC_QUAD=1%s), %s "
           "simdgroups: %llu outputs equal to 4 simdgroups' bit for bit, poisoned outputs untouched\n", dim, rank, top,
           top < R ? "; the five- to eight-row forms are off" : "",
           only == 8u ? "8" : only == 16u ? "16" : "8 and 16", (unsigned long long)compared);
    if (timing) {
        for (uint32_t T = 2; T <= top; T++) {
            c.T = T;
            const double us4 = dense_rows_best_us(gate_mix_nsg_call, &c, 4u);
            const double us8 = only == 16u ? 0.0 : dense_rows_best_us(gate_mix_nsg_call, &c, 8u);
            const double us16 = only == 8u ? 0.0 : dense_rows_best_us(gate_mix_nsg_call, &c, 16u);
            printf("timing: qwen4 hc gate mix %ux%u T=%u: nsg4 %.2f us", dim, rank, T, us4);
            if (only != 16u) printf(", nsg8 %.2f us", us8);
            if (only != 8u) printf(", nsg16 %.2f us", us16);
            printf(" a call (best of 5 x 10)\n");
        }
    }
    for (size_t i = 0; i < 1; i++) {
        require_ok(saved[i] ? setenv(names[i], saved[i], 1) == 0 : unsetenv(names[i]) == 0,
                   "gate mix nsg: restore the environment");
        free(saved[i]);
    }
    ds4_gpu_tensor_free(gy); ds4_gpu_tensor_free(gref); ds4_gpu_tensor_free(glo); ds4_gpu_tensor_free(gxn);
    free(poison); free(l); free(x);
    a->used = used;
}

static void dense_rows_forms(arena_t *a, bool timing) {
    const bool any = dense_rows_env_set("DS4_METAL_QWEN4_HC_DOWN_NR0") ||
                     dense_rows_env_set("DS4_METAL_QWEN4_QKV_GATE_JOIN") ||
                     dense_rows_env_set("DS4_METAL_QWEN4_GATE_MIX_NSG");
    if (!any || dense_rows_env_set("DS4_METAL_QWEN4_HC_DOWN_NR0")) check_hc_down_rows_nr0(a, timing);
    if (!any || dense_rows_env_set("DS4_METAL_QWEN4_QKV_GATE_JOIN")) check_qkv_gate_join(a, timing);
    if (!any || dense_rows_env_set("DS4_METAL_QWEN4_GATE_MIX_NSG")) check_gate_mix_nsg(a, timing);
}
#endif

#ifdef __APPLE__
enum { FUSE_TIME_CALLS = 40, DOWN_REDUCE_POOL = 90, DOWN_REDUCE_TURN = 9, GDN_ONE_LAYERS = 9 };

typedef int (*fuse_time_call)(void *ctx, uint32_t arm, uint32_t call);

static bool fuse_time_on(void) {
    const char *e = getenv("QWEN4_FUSE_TIME");
    return e && strcmp(e, "1") == 0;
}

static double fuse_time_us(fuse_time_call call, void *ctx, uint32_t arm) {
    double t[7];
    for (int rep = -3; rep < 7; rep++) {
        const double t0 = bench_now();
        require_ok(ds4_gpu_begin_commands(), "fusion timing batch");
        for (uint32_t c = 0; c < FUSE_TIME_CALLS; c++) require_ok(call(ctx, arm, c), "fusion timing call");
        require_ok(ds4_gpu_end_commands() && ds4_gpu_synchronize(), "fusion timing batch end");
        if (rep >= 0) t[rep] = (bench_now() - t0) * 1e6 / FUSE_TIME_CALLS;
    }
    return hc_norm_median7(t);
}

static bool has_poison(const float *v, uint64_t n) {
    const uint32_t bits = 0x7fc0deadu;
    for (uint64_t i = 0; i < n; i++) {
        if (memcmp(&v[i], &bits, sizeof(bits)) == 0) return true;
    }
    return false;
}

static uint64_t arena_mxfp4_random(arena_t *a, uint64_t rows, uint64_t cols) {
    const uint64_t bytes = rows * (cols / 32u) * 17u, off = arena_alloc(a, bytes);
    uint8_t *w = a->base + off;
    for (uint64_t i = 0; i < bytes; i++)
        w[i] = i % 17u ? (uint8_t)(128.0f * frand() + 128.0f) : (uint8_t)(119.0f + 1.5f * frand());
    return off;
}

typedef struct {
    arena_t *a;
    uint32_t T;
    uint64_t down_off, sd_off[DOWN_REDUCE_TURN];
    ds4_gpu_tensor *mid, *sel[DOWN_REDUCE_TURN], *w, *sg, *inj, *part, *blk, *R;
} down_reduce_ctx;

static int down_reduce_call(void *p, uint32_t fused, uint32_t call) {
    const down_reduce_ctx *c = p;
    const uint32_t E = 2560u, F = 640u, S = 10u, k = call % DOWN_REDUCE_TURN, T = c->T;
    if (fused)
        return ds4_gpu_core_moe_mv_down_reduce_tensor(c->part, c->blk, c->R, c->mid, c->sel[k], c->w, c->sg, c->inj,
                                                      c->a->base, c->a->size, c->down_off, 39u, DOWN_REDUCE_POOL,
                                                      T, S, F, E, c->sd_off[k], 8u, 4u);
    return ds4_gpu_core_moe_mv_down_tensor(c->part, c->mid, c->sel[k], c->a->base, c->a->size, c->down_off, 39u,
                                           DOWN_REDUCE_POOL, T, S, F, E, c->sd_off[k], 8u) &&
           ds4_gpu_core_moe_reduce_tensor(c->blk, c->part, c->w, c->sg, NULL, c->R, c->inj, T, S, S + 1u, E, 4u);
}

static void check_down_reduce(arena_t *a) {
    const uint32_t E = 2560u, F = 640u, S = 10u, n_out = S + 1u, hc = 4u, guard = 17u, steps = 3u, R8 = 8u;
    const uint64_t inj_row = (uint64_t)hc * DS4_QWEN4_HC_CHUNKS * hc;
    const uint64_t mid_n = (uint64_t)R8 * n_out * F, part_n = (uint64_t)R8 * n_out * E + guard;
    const uint64_t blk_n = (uint64_t)R8 * E + guard, r_n = (uint64_t)R8 * hc * E + guard, inj_n = R8 * inj_row;
    const uint64_t mark = a->used;
    down_reduce_ctx one = { .a = a, .T = 1u };
    one.down_off = arena_mxfp4_random(a, (uint64_t)DOWN_REDUCE_POOL * E, F);
    for (uint32_t k = 0; k < DOWN_REDUCE_TURN; k++) {
        double *sh = NULL;
        one.sd_off[k] = arena_q8_0(a, E, F, &sh, 0.05f);
        free(sh);
        int32_t ids[8u * 10u];
        for (uint32_t t = 0; t < R8; t++)
            for (uint32_t s = 0; s < S; s++)
                ids[t * S + s] = (int32_t)(((k + t) * S + (s * 3u) % S) % DOWN_REDUCE_POOL);
        one.sel[k] = ds4_gpu_tensor_alloc(sizeof(ids));
        require_ok(one.sel[k] && ds4_gpu_tensor_write(one.sel[k], 0, ids, sizeof(ids)), "down+reduce: selection");
    }
    one.mid = upload(NULL, mid_n);
    one.w = upload(NULL, (uint64_t)R8 * S);
    one.sg = upload(NULL, R8);
    one.inj = upload(NULL, inj_n);
    down_reduce_ctx fused = one;
    one.part = upload(NULL, part_n); one.blk = upload(NULL, blk_n); one.R = upload(NULL, r_n);
    fused.part = upload(NULL, part_n); fused.blk = upload(NULL, blk_n); fused.R = upload(NULL, r_n);
    down_reduce_ctx *both[2] = { &one, &fused };
    float *poison = poison_vec(part_n), *R0 = rand_vec(r_n, 1.0f);
    guard_tail(R0, r_n - guard, r_n, inout_guard);
    static const char *const spec[6] = { "0", "1", "1", "1", "1", "1" };
    static const char *const nr[6] = { "2", "1", "2", "3", "4", NULL };
    static const char *const arms[6] = { "generic, two rows a threadgroup", "specialized, one row a threadgroup",
                                         "specialized, two rows a threadgroup",
                                         "specialized, three rows a threadgroup, the last holding one",
                                         "specialized, four rows a threadgroup",
                                         "specialized, the default rows a threadgroup for the row count" };
    char name[256];
    setenv("DS4_QWEN4_MOE_DOWN_PREFETCH", "1", 1);
    for (uint32_t T = 1; T <= R8; T++) {
        one.T = fused.T = T;
        for (uint32_t arm = 0; arm < 6u; arm++) {
            setenv("DS4_QWEN4_MOE_MV_SPECIALIZE", spec[arm], 1);
            if (nr[arm]) {
                setenv("DS4_QWEN4_MOE_MV_NR", nr[arm], 1);
                setenv("DS4_QWEN4_DOWN_REDUCE_NR", nr[arm], 1);
            } else {
                unsetenv("DS4_QWEN4_MOE_MV_NR");
                unsetenv("DS4_QWEN4_DOWN_REDUCE_NR");
            }
            require_ok(ds4_gpu_tensor_write(one.R, 0, R0, r_n * 4u) && ds4_gpu_tensor_write(fused.R, 0, R0, r_n * 4u),
                       "down+reduce: residual");
            for (uint32_t p = 0; p < steps; p++) {
                float *mid = rand_vec(mid_n, 1.0f), *w = rand_vec((uint64_t)R8 * S, 0.05f), *sg = rand_vec(R8, 2.0f);
                float *inj = rand_vec(inj_n, 0.5f);
                for (uint32_t s = 0; s < R8 * S; s++) w[s] += 0.1f;
                require_ok(ds4_gpu_tensor_write(one.mid, 0, mid, mid_n * 4u) &&
                           ds4_gpu_tensor_write(one.w, 0, w, (uint64_t)R8 * S * 4u) &&
                           ds4_gpu_tensor_write(one.sg, 0, sg, R8 * 4u) &&
                           ds4_gpu_tensor_write(one.inj, 0, inj, inj_n * 4u), "down+reduce: inputs");
                for (uint32_t f = 0; f < 2u; f++)
                    require_ok(ds4_gpu_tensor_write(both[f]->part, 0, poison, part_n * 4u) &&
                               ds4_gpu_tensor_write(both[f]->blk, 0, poison, blk_n * 4u) &&
                               down_reduce_call(both[f], f, p * 2u + T),
                               f ? "down+reduce: the fused dispatch" : "down+reduce: the down and reduce dispatches");
                float *want_part = download(one.part, part_n), *want_blk = download(one.blk, blk_n);
                float *want_R = download(one.R, r_n);
                require_ok(!has_poison(want_part, (uint64_t)T * n_out * E) && !has_poison(want_blk, (uint64_t)T * E),
                           "down+reduce: the down and reduce dispatches wrote every output");
                const int at = snprintf(name, sizeof(name), "down+reduce, %u row%s, %s, position %u", T,
                                        T == 1u ? "" : "s", arms[arm], p);
                snprintf(name + at, sizeof(name) - (size_t)at, ": part == the down dispatch's");
                check_bits(name, fused.part, want_part, part_n);
                snprintf(name + at, sizeof(name) - (size_t)at, ": blk == the reduce dispatch's");
                check_bits(name, fused.blk, want_blk, blk_n);
                snprintf(name + at, sizeof(name) - (size_t)at, ": residual == the reduce dispatch's");
                check_bits(name, fused.R, want_R, r_n);
                free(want_R); free(want_blk); free(want_part);
                free(inj); free(sg); free(w); free(mid);
            }
        }
    }
    fused.T = 1u;
    require_ok(ds4_gpu_tensor_write(fused.part, 0, poison, part_n * 4u) &&
               ds4_gpu_tensor_write(fused.blk, 0, poison, blk_n * 4u), "down+reduce: decline poison");
    require_ok(!ds4_gpu_core_moe_mv_down_reduce_tensor(fused.part, fused.blk, fused.R, fused.mid, fused.sel[0], fused.w,
                                                       fused.sg, fused.inj, a->base, a->size, fused.down_off, 39u,
                                                       DOWN_REDUCE_POOL, 1u, S, F, E, 0u, UINT32_MAX, 4u),
               "down+reduce declines without a shared slot");
    require_ok(!ds4_gpu_core_moe_mv_down_reduce_tensor(fused.part, fused.blk, fused.R, fused.mid, fused.sel[0], fused.w,
                                                       fused.sg, fused.inj, a->base, a->size, fused.down_off, 39u,
                                                       DOWN_REDUCE_POOL, 9u, S, F, E, fused.sd_off[0], 8u, 4u),
               "down+reduce declines at nine rows");
    setenv("DS4_QWEN4_MOE_DOWN_PREFETCH", "0", 1);
    require_ok(!down_reduce_call(&fused, 1u, 0u), "down+reduce declines where the down is not the prefetch kernel");
    check_bits("down+reduce declined: part untouched", fused.part, poison, part_n);
    check_bits("down+reduce declined: blk untouched", fused.blk, poison, blk_n);
    unsetenv("DS4_QWEN4_MOE_DOWN_PREFETCH");
    unsetenv("DS4_QWEN4_MOE_MV_SPECIALIZE");
    unsetenv("DS4_QWEN4_MOE_MV_NR");
    unsetenv("DS4_QWEN4_DOWN_REDUCE_NR");
    printf("  routed down + slot sum + hyper-connection add, 1 to 8 rows (MXFP4 down 640 -> 2560, ten slots and the "
           "Q8_0 shared slot, four streams): part, blk and the residual == the down and reduce dispatches word for "
           "word at %u positions a row count, generic and specialized at one, two, three (a last threadgroup of one "
           "row) and four rows a threadgroup and the default for the row count, rows past the call untouched; "
           "declines without a shared slot, at nine rows or without the prefetch kernel, outputs untouched\n", steps);
    if (fuse_time_on()) {
        one.T = fused.T = 1u;
        if (!down_reduce_call(&fused, 1u, 0u)) {
            printf("timing: qwen4 one-row down+reduce: the fused dispatch declines on this device (its down is not "
                   "the MXFP4 prefetch kernel)\n");
        } else {
            const double unfused_us = fuse_time_us(down_reduce_call, &one, 0u);
            const double fused_us = fuse_time_us(down_reduce_call, &fused, 1u);
            printf("timing: qwen4 one-row down+reduce 640->2560, 10 slots + shared: down and reduce %.1f us, fused "
                   "%.1f us a call (median of 7 x %d; fresh experts: a pool of %d, ten a call, each expert and "
                   "shared expert reused after %d calls)\n", unfused_us, fused_us, FUSE_TIME_CALLS, DOWN_REDUCE_POOL,
                   DOWN_REDUCE_TURN);
        }
    }
    require_ok(ds4_gpu_synchronize(), "down+reduce: done");
    for (uint32_t f = 0; f < 2u; f++) {
        ds4_gpu_tensor_free(both[f]->R); ds4_gpu_tensor_free(both[f]->blk); ds4_gpu_tensor_free(both[f]->part);
    }
    ds4_gpu_tensor_free(one.inj); ds4_gpu_tensor_free(one.sg); ds4_gpu_tensor_free(one.w); ds4_gpu_tensor_free(one.mid);
    for (uint32_t k = 0; k < DOWN_REDUCE_TURN; k++) ds4_gpu_tensor_free(one.sel[k]);
    free(R0); free(poison);
    a->used = mark;
}

typedef struct {
    uint64_t conv, alpha, beta, a, dt, norm;
} gdn_one_layer;

typedef struct {
    ds4_gpu_tensor *qkv, *hist, *ga, *gb, *state, *out;
} gdn_one_bufs;

static gdn_one_layer gdn_one_weights(arena_t *a, uint32_t wtype) {
    const uint64_t Hv = 48u, D = 128u, C = 2u * 16u * D + Hv * D, K = 4u, E = 2560u;
    double *sh = NULL;
    gdn_one_layer l;
    l.conv = arena_f32(a, C * K, &sh, -0.5f, 0.5f); free(sh);
    l.a = arena_f32(a, Hv, &sh, -8.0f, -0.1f); free(sh);
    l.dt = arena_f32(a, Hv, &sh, 0.2f, 1.5f); free(sh);
    l.norm = arena_f32(a, D, &sh, 0.8f, 1.2f); free(sh);
    if (wtype == 8u) {
        l.alpha = arena_q8_0(a, Hv, E, &sh, 0.05f); free(sh);
        l.beta = arena_q8_0(a, Hv, E, &sh, 0.05f); free(sh);
    } else if (wtype == 0u) {
        l.alpha = arena_f32(a, Hv * E, &sh, -0.05f, 0.05f); free(sh);
        l.beta = arena_f32(a, Hv * E, &sh, -0.05f, 0.05f); free(sh);
    } else {
        l.alpha = arena_f16(a, Hv * E, &sh, 0.05f); free(sh);
        l.beta = arena_f16(a, Hv * E, &sh, 0.05f); free(sh);
    }
    return l;
}

static ds4_gpu_tensor *gdn_one_out(const gdn_one_bufs *b, uint32_t i) {
    ds4_gpu_tensor *const t[6] = { b->qkv, b->ga, b->gb, b->hist, b->state, b->out };
    return t[i];
}

static int gdn_one_step(arena_t *a, const gdn_one_layer *l, uint32_t wtype, const gdn_one_bufs *b,
                        const ds4_gpu_tensor *mixed, const ds4_gpu_tensor *z, uint32_t arm) {
    const uint32_t Hk = 16u, Hv = 48u, D = 128u, K = 4u, E = 2560u;
    if (arm == 0u)
        return ds4_gpu_qwen4_gdn_front_tensor(b->qkv, b->hist, mixed, b->ga, b->gb, a->base, a->size, l->conv,
                                              l->alpha, l->beta, l->a, l->dt, wtype, 1u, Hk, Hv, D, K, E,
                                              NULL, 0u, NULL, 1u, NULL, 2u) &&
               ds4_gpu_qwen4_gdn_scan_tensor(b->out, b->state, b->qkv, b->ga, b->gb, 1u, Hk, Hv, D,
                                             NULL, 0u, NULL, 1u, NULL, 2u);
    return ds4_gpu_qwen4_gdn_one_tensor(b->qkv, b->hist, mixed, b->ga, b->gb, b->state, b->out, z, a->base, a->size,
                                        l->conv, l->alpha, l->beta, l->a, l->dt, l->norm, wtype, Hk, Hv, D, K, E,
                                        1e-6f, arm == 2u);
}

static int gdn_one_norm(arena_t *a, const gdn_one_layer *l, const gdn_one_bufs *b, const ds4_gpu_tensor *z) {
    return ds4_gpu_qwen4_gdn_out_tensor(b->out, z, a->base, a->size, l->norm, 1u, 48u, 128u, 1e-6f, NULL, 0u);
}

typedef struct {
    arena_t *a;
    gdn_one_layer layer[GDN_ONE_LAYERS];
    gdn_one_bufs bufs[GDN_ONE_LAYERS];
    ds4_gpu_tensor *mixed, *z;
} gdn_one_time_ctx;

static int gdn_one_time_call(void *p, uint32_t arm, uint32_t call) {
    const gdn_one_time_ctx *c = p;
    const uint32_t l = call % GDN_ONE_LAYERS;
    return gdn_one_step(c->a, &c->layer[l], 0u, &c->bufs[l], c->mixed, c->z, arm) &&
           (arm == 2u || gdn_one_norm(c->a, &c->layer[l], &c->bufs[l], c->z));
}

static void time_gdn_one(arena_t *a) {
    const uint64_t Hv = 48u, D = 128u, C = 2u * 16u * D + Hv * D, K = 4u, E = 2560u, vd = Hv * D;
    const uint64_t hist_n = (K - 1u) * C, state_n = vd * D;
    gdn_one_time_ctx c = { .a = a };
    float *qkv = rand_vec(C, 1.0f), *mixed = rand_vec(E, 1.0f), *z = rand_vec(vd, 1.0f);
    ds4_gpu_tensor *gq = upload(qkv, C), *ga = upload(NULL, Hv), *gb = upload(NULL, Hv), *go = upload(NULL, vd);
    c.mixed = upload(mixed, E);
    c.z = upload(z, vd);
    for (uint32_t l = 0; l < GDN_ONE_LAYERS; l++) {
        float *h = rand_vec(hist_n, 1.0f), *s = rand_vec(state_n, 0.1f);
        c.layer[l] = gdn_one_weights(a, 0u);
        c.bufs[l] = (gdn_one_bufs){ .qkv = gq, .hist = upload(h, hist_n), .ga = ga, .gb = gb,
                                    .state = upload(s, state_n), .out = go };
        free(s); free(h);
    }
    if (!gdn_one_time_call(&c, 2u, 0u)) {
        printf("timing: qwen4 one-row delta-net: the fused dispatch declines on this device\n");
    } else {
        const double unfused_us = fuse_time_us(gdn_one_time_call, &c, 0u);
        const double pair_us = fuse_time_us(gdn_one_time_call, &c, 1u);
        const double one_us = fuse_time_us(gdn_one_time_call, &c, 2u);
        printf("timing: qwen4 one-row delta-net 16/48/128, F32 alpha/beta: front, scan and gated norm %.1f us, "
               "front+scan and the gated norm %.1f us, all three in one %.1f us a call (median of 7 x %d; %d "
               "layers' weights, histories and states in turn)\n", unfused_us, pair_us, one_us, FUSE_TIME_CALLS,
               GDN_ONE_LAYERS);
    }
    require_ok(ds4_gpu_synchronize(), "gdn one timing: done");
    for (uint32_t l = 0; l < GDN_ONE_LAYERS; l++) {
        ds4_gpu_tensor_free(c.bufs[l].state); ds4_gpu_tensor_free(c.bufs[l].hist);
    }
    ds4_gpu_tensor_free(c.z); ds4_gpu_tensor_free(c.mixed);
    ds4_gpu_tensor_free(go); ds4_gpu_tensor_free(gb); ds4_gpu_tensor_free(ga); ds4_gpu_tensor_free(gq);
    free(z); free(mixed); free(qkv);
}

static void check_gdn_one(arena_t *a) {
    const uint32_t Hk = 16u, Hv = 48u, D = 128u, K = 4u, E = 2560u, guard = 17u, steps = 6u;
    const uint64_t C = 2u * (uint64_t)Hk * D + (uint64_t)Hv * D, vd = (uint64_t)Hv * D;
    const uint64_t qkv_n = C + guard, row_n = (uint64_t)Hv + guard, out_n = vd + guard, mixed_n = (uint64_t)E + guard;
    const uint64_t hist_n = (uint64_t)(K - 1u) * C + guard, state_n = vd * D + guard;
    const uint64_t sizes[6] = { qkv_n, row_n, row_n, hist_n, state_n, out_n };
    static const char *const outs[6] = { "convolved qkv", "decay", "beta", "conv history", "state", "scan output" };
    static const uint32_t types[3] = { 0u, 8u, 1u };
    static const char *const widths[3] = { "96", "256", "1024" };
    const uint64_t mark = a->used;
    unsetenv("DS4_QWEN4_GDN_NSG");
    unsetenv("DS4_QWEN4_NO_GDN_R4");
    float *poison = poison_vec(state_n);
    char name[256];
    for (uint32_t ti = 0; ti < 3u; ti++) {
        const gdn_one_layer l = gdn_one_weights(a, types[ti]);
        for (uint32_t wi = 0; wi < 3u; wi++) {
            setenv("DS4_QWEN4_GDN_FRONT_THREADS", widths[wi], 1);
            float *hist0 = rand_vec(hist_n, 1.0f), *state0 = rand_vec(state_n, 0.1f);
            guard_tail(hist0, hist_n - guard, hist_n, inout_guard);
            guard_tail(state0, state_n - guard, state_n, inout_guard);
            gdn_one_bufs arm[3];
            for (uint32_t k = 0; k < 3u; k++) {
                arm[k] = (gdn_one_bufs){ .qkv = upload(NULL, qkv_n), .hist = upload(hist0, hist_n),
                                         .ga = upload(NULL, row_n), .gb = upload(NULL, row_n),
                                         .state = upload(state0, state_n), .out = upload(NULL, out_n) };
            }
            ds4_gpu_tensor *gm = upload(NULL, mixed_n), *gz = upload(NULL, out_n);
            for (uint32_t p = 0; p < steps; p++) {
                float *qkv = rand_vec(qkv_n, 1.0f), *mixed = rand_vec(mixed_n, 1.0f), *z = rand_vec(out_n, 1.0f);
                guard_tail(qkv, C, qkv_n, inout_guard);
                guard_tail(mixed, E, mixed_n, input_guard);
                guard_tail(z, vd, out_n, input_guard);
                require_ok(ds4_gpu_tensor_write(gm, 0, mixed, mixed_n * 4u) && ds4_gpu_tensor_write(gz, 0, z, out_n * 4u),
                           "gdn one: inputs");
                for (uint32_t k = 0; k < 3u; k++)
                    require_ok(ds4_gpu_tensor_write(arm[k].qkv, 0, qkv, qkv_n * 4u) &&
                               ds4_gpu_tensor_write(arm[k].ga, 0, poison, row_n * 4u) &&
                               ds4_gpu_tensor_write(arm[k].gb, 0, poison, row_n * 4u) &&
                               ds4_gpu_tensor_write(arm[k].out, 0, poison, out_n * 4u) &&
                               gdn_one_step(a, &l, types[ti], &arm[k], gm, gz, k),
                               k == 0u ? "gdn one: the front and scan dispatches" :
                               k == 1u ? "gdn one: the front+scan dispatch" : "gdn one: the front+scan+gated norm dispatch");
                float *want[6];
                for (uint32_t i = 0; i < 6u; i++) want[i] = download(gdn_one_out(&arm[0], i), sizes[i]);
                require_ok(!has_poison(want[1], Hv) && !has_poison(want[2], Hv) && !has_poison(want[5], vd),
                           "gdn one: the front and scan dispatches wrote every output");
                const int at = snprintf(name, sizeof(name), "gdn one row, weight type %u, %s threads, position %u",
                                        types[ti], widths[wi], p);
                for (uint32_t i = 0; i < 6u; i++) {
                    snprintf(name + at, sizeof(name) - (size_t)at, ": front+scan %s == the front and scan dispatches'",
                             outs[i]);
                    check_bits(name, gdn_one_out(&arm[1], i), want[i], sizes[i]);
                }
                for (uint32_t i = 0; i < 5u; i++) {
                    snprintf(name + at, sizeof(name) - (size_t)at, ": front+scan+gated norm %s == the three dispatches'",
                             outs[i]);
                    check_bits(name, gdn_one_out(&arm[2], i), want[i], sizes[i]);
                }
                require_ok(gdn_one_norm(a, &l, &arm[0], gz) && gdn_one_norm(a, &l, &arm[1], gz),
                           "gdn one: the gated norm dispatches");
                float *gated = download(arm[0].out, out_n);
                snprintf(name + at, sizeof(name) - (size_t)at,
                         ": front+scan then the gated norm dispatch, gated output == the three dispatches'");
                check_bits(name, arm[1].out, gated, out_n);
                snprintf(name + at, sizeof(name) - (size_t)at, ": front+scan+gated norm, gated output == the three dispatches'");
                check_bits(name, arm[2].out, gated, out_n);
                free(gated);
                for (uint32_t i = 0; i < 6u; i++) free(want[i]);
                free(z); free(mixed); free(qkv);
            }
            setenv("DS4_QWEN4_GDN_NSG", "2", 1);
            require_ok(ds4_gpu_tensor_write(arm[1].ga, 0, poison, row_n * 4u), "gdn one: decline poison");
            require_ok(!gdn_one_step(a, &l, types[ti], &arm[1], gm, gz, 2u), "gdn one declines at a non-default scan width");
            check_bits("gdn one declined: decay untouched", arm[1].ga, poison, row_n);
            unsetenv("DS4_QWEN4_GDN_NSG");
            ds4_gpu_tensor_free(gz); ds4_gpu_tensor_free(gm);
            for (uint32_t k = 0; k < 3u; k++)
                for (uint32_t i = 0; i < 6u; i++) ds4_gpu_tensor_free(gdn_one_out(&arm[k], i));
            free(state0); free(hist0);
        }
    }
    unsetenv("DS4_QWEN4_GDN_FRONT_THREADS");
    printf("  delta-net one row a key head: front+scan (DS4_QWEN4_GDN_ONE=1) and front+scan+gated norm (=2) == the "
           "front, scan and gated norm dispatches word for word (convolved qkv, decay, beta, conv history, state, scan "
           "output, gated output), F32, Q8_0 and F16 alpha and beta, 96, 256 and 1024 threads, %u positions (the history "
           "turns over twice); declines at a non-default scan width, outputs untouched\n", steps);
    if (fuse_time_on()) time_gdn_one(a);
    free(poison);
    a->used = mark;
}

enum { EXPERT_ROWS_POOL = 240u, EXPERT_ROWS_TURN = 24u, EXPERT_ROWS_SHARED = 8u, EXPERT_ROWS_MAX = 8u };

enum {
    ER_MID_SHIPPED, ER_MID_DIRECT_ROWS, ER_MID_DIRECT_ROWS_NR2, ER_DOWN, ER_REDUCE, ER_DOWN_AND_REDUCE, ER_DOWN_REDUCE,
};

typedef struct {
    arena_t *a;
    uint32_t T;
    bool same;
    uint64_t gate_off, up_off, down_off;
    uint64_t sg_off[EXPERT_ROWS_SHARED], su_off[EXPERT_ROWS_SHARED], sd_off[EXPERT_ROWS_SHARED];
    ds4_gpu_tensor *x, *sel[EXPERT_ROWS_TURN], *same_sel[EXPERT_ROWS_TURN], *mid, *part, *w, *sg, *inj, *blk, *R;
} expert_rows_ctx;

static bool expert_rows_time_on(void) {
    const char *e = getenv("QWEN4_EXPERT_ROWS_TIME");
    return e && strcmp(e, "1") == 0;
}

static uint64_t expert_rows_next(uint64_t *s) {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    return *s;
}

static uint64_t arena_random_blocks(arena_t *a, uint64_t blocks, uint32_t block_bytes, uint32_t header,
                                    uint64_t header_bits, uint64_t *seed) {
    const uint64_t bytes = blocks * block_bytes, off = arena_alloc(a, bytes);
    uint8_t *w = a->base + off;
    for (uint64_t i = 0; i + 8u <= bytes; i += 8u) {
        const uint64_t r = expert_rows_next(seed);
        memcpy(w + i, &r, 8u);
    }
    for (uint64_t b = 0; b < blocks; b++) memcpy(w + b * block_bytes, &header_bits, header);
    return off;
}

static int expert_rows_call(void *p, uint32_t arm, uint32_t call) {
    const expert_rows_ctx *c = p;
    const uint32_t E = 2560u, F = 640u, S = 10u, NE = EXPERT_ROWS_POOL, T = c->T;
    const uint32_t k = call % EXPERT_ROWS_TURN, h = call % EXPERT_ROWS_SHARED;
    ds4_gpu_tensor *sel = c->same ? c->same_sel[k] : c->sel[k];
    const void *base = c->a->base;
    const uint64_t size = c->a->size;
    switch (arm) {
    case ER_MID_SHIPPED:
        return routed_time_direct(T)
            ? ds4_gpu_core_moe_mv_mid_direct_tensor(c->mid, c->x, sel, base, size, c->gate_off, c->up_off, 12u, NE, T, S,
                                                    E, F, c->sg_off[h], c->su_off[h], 8u)
            : ds4_gpu_core_moe_mv_mid_tensor(c->mid, c->x, sel, base, size, c->gate_off, c->up_off, 12u, NE, T, S, E, F,
                                             c->sg_off[h], c->su_off[h], 8u);
    case ER_MID_DIRECT_ROWS:
    case ER_MID_DIRECT_ROWS_NR2:
        return ds4_gpu_core_moe_mv_mid_direct_rows_tensor(c->mid, c->x, sel, base, size, c->gate_off, c->up_off, 12u,
                                                          NE, T, S, E, F, c->sg_off[h], c->su_off[h], 8u,
                                                          arm == ER_MID_DIRECT_ROWS_NR2 ? 2u : 1u);
    case ER_DOWN:
        return ds4_gpu_core_moe_mv_down_tensor(c->part, c->mid, sel, base, size, c->down_off, 39u, NE, T, S, F, E,
                                               c->sd_off[h], 8u);
    case ER_REDUCE:
        return ds4_gpu_core_moe_reduce_tensor(c->blk, c->part, c->w, c->sg, NULL, c->R, c->inj, T, S, S + 1u, E, 4u);
    case ER_DOWN_AND_REDUCE:
        return expert_rows_call(p, ER_DOWN, call) && expert_rows_call(p, ER_REDUCE, call);
    default:
        return ds4_gpu_core_moe_mv_down_reduce_tensor(c->part, c->blk, c->R, c->mid, sel, c->w, c->sg, c->inj, base,
                                                      size, c->down_off, 39u, NE, T, S, F, E, c->sd_off[h], 8u, 4u);
    }
}

static double expert_rows_us(expert_rows_ctx *c, uint32_t arm, bool walk) {
    if (!expert_rows_call(c, arm, 0u)) return -1.0;
    ds4_gpu_test_set_flags(walk ? DS4_GPU_TEST_MOE_WALK : 0u);
    const double us = fuse_time_us(expert_rows_call, c, arm);
    ds4_gpu_test_set_flags(0u);
    return us;
}

static void expert_rows_figure(char *out, size_t cap, const char *what, double us, double bytes) {
    if (us < 0.0) snprintf(out, cap, "%s declines", what);
    else if (bytes > 0.0) snprintf(out, cap, "%s %.1f us %.0f GB/s", what, us, bytes / (us * 1e3));
    else snprintf(out, cap, "%s %.1f us", what, us);
}

static void expert_rows_select(expert_rows_ctx *c, uint32_t T) {
    const uint32_t S = 10u;
    int32_t ids[EXPERT_ROWS_MAX * 10u], same[EXPERT_ROWS_MAX * 10u];
    for (uint32_t k = 0; k < EXPERT_ROWS_TURN; k++) {
        for (uint32_t t = 0; t < T; t++) {
            for (uint32_t s = 0; s < S; s++) {
                ids[t * S + s] = (int32_t)(((k * T + t) * S + s) % EXPERT_ROWS_POOL);
                same[t * S + s] = (int32_t)((k * S + s) % EXPERT_ROWS_POOL);
            }
        }
        require_ok(ds4_gpu_tensor_write(c->sel[k], 0, ids, (uint64_t)T * S * sizeof(int32_t)) &&
                   ds4_gpu_tensor_write(c->same_sel[k], 0, same, (uint64_t)T * S * sizeof(int32_t)),
                   "expert rows timing: selections");
    }
}

static void time_expert_rows(arena_t *a) {
    const uint32_t E = 2560u, F = 640u, S = 10u, n_out = S + 1u, hc = 4u, R8 = EXPERT_ROWS_MAX;
    const double mid_expert = 2.0 * F * (E / 256u * 144u), mid_shared = 2.0 * F * (E / 32u * 34u);
    const double down_expert = (double)E * (F / 32u * 17u), down_shared = (double)E * (F / 32u * 34u);
    const uint64_t mark = a->used;
    uint64_t seed = 0x2545f4914f6cdd1dull;
    expert_rows_ctx c = { .a = a };
    const uint64_t q4k_header = (uint64_t)f32_to_f16(0.0004f) | ((uint64_t)f32_to_f16(0.0002f) << 16);
    c.gate_off = arena_random_blocks(a, (uint64_t)EXPERT_ROWS_POOL * F * (E / 256u), 144u, 4u, q4k_header, &seed);
    c.up_off = arena_random_blocks(a, (uint64_t)EXPERT_ROWS_POOL * F * (E / 256u), 144u, 4u, q4k_header, &seed);
    c.down_off = arena_random_blocks(a, (uint64_t)EXPERT_ROWS_POOL * E * (F / 32u), 17u, 1u, 120u, &seed);
    for (uint32_t h = 0; h < EXPERT_ROWS_SHARED; h++) {
        double *sh = NULL;
        c.sg_off[h] = arena_q8_0(a, F, E, &sh, 0.05f); free(sh);
        c.su_off[h] = arena_q8_0(a, F, E, &sh, 0.05f); free(sh);
        c.sd_off[h] = arena_q8_0(a, E, F, &sh, 0.05f); free(sh);
    }
    for (uint32_t k = 0; k < EXPERT_ROWS_TURN; k++) {
        c.sel[k] = ds4_gpu_tensor_alloc((uint64_t)R8 * S * sizeof(int32_t));
        c.same_sel[k] = ds4_gpu_tensor_alloc((uint64_t)R8 * S * sizeof(int32_t));
        require_ok(c.sel[k] && c.same_sel[k], "expert rows timing: selection buffers");
    }
    float *x = rand_vec((uint64_t)R8 * E, 1.0f), *mid = rand_vec((uint64_t)R8 * n_out * F, 1.0f);
    float *w = rand_vec((uint64_t)R8 * S, 0.1f), *sg = rand_vec(R8, 1.0f);
    float *inj = rand_vec((uint64_t)R8 * hc * DS4_QWEN4_HC_CHUNKS * hc, 0.5f), *R = rand_vec((uint64_t)R8 * hc * E, 1.0f);
    c.x = upload(x, (uint64_t)R8 * E);
    c.mid = upload(mid, (uint64_t)R8 * n_out * F);
    c.part = upload(NULL, (uint64_t)R8 * n_out * E);
    c.w = upload(w, (uint64_t)R8 * S);
    c.sg = upload(sg, R8);
    c.inj = upload(inj, (uint64_t)R8 * hc * DS4_QWEN4_HC_CHUNKS * hc);
    c.blk = upload(NULL, (uint64_t)R8 * E);
    c.R = upload(R, (uint64_t)R8 * hc * E);
    printf("timing: qwen4 expert rows: us a call, median of 7 x %d, each figure's GB/s the weight bytes it reads (Q4_K "
           "gate/up %.3f MB and MXFP4 down %.3f MB an expert, the Q8_0 shared expert %.3f + %.3f MB); fresh experts: "
           "a pool of %u (%.0f MB), row t of call k takes experts 10(kT+t) to 10(kT+t)+9, so a call's experts are "
           "read again only after the whole pool, the shared expert one of %u in turn; walk = the same grid and "
           "loads with nothing computed (DS4_GPU_TEST_MOE_WALK); reduce floor = its grid reading one partial a "
           "output\n", FUSE_TIME_CALLS, mid_expert / 1e6, down_expert / 1e6, mid_shared / 1e6, down_shared / 1e6,
           EXPERT_ROWS_POOL, EXPERT_ROWS_POOL * (mid_expert + down_expert) / 1e6, EXPERT_ROWS_SHARED);
    static const uint32_t counts[] = { 1u, 2u, 3u, 4u, 6u, 8u };
    for (uint32_t ci = 0; ci < sizeof(counts) / sizeof(counts[0]); ci++) {
        const uint32_t T = counts[ci];
        c.T = T;
        expert_rows_select(&c, T);
        const double mid_bytes = T * S * mid_expert + mid_shared, mid_same = S * mid_expert + mid_shared;
        const double down_bytes = T * S * down_expert + down_shared;
        char f[8][96];
        c.same = false;
        expert_rows_figure(f[0], sizeof(f[0]), routed_time_direct(T) ? "shipped (direct)" : "shipped",
                           expert_rows_us(&c, ER_MID_SHIPPED, false), mid_bytes);
        expert_rows_figure(f[1], sizeof(f[1]), "walk", expert_rows_us(&c, ER_MID_SHIPPED, true), mid_bytes);
        expert_rows_figure(f[2], sizeof(f[2]), "direct rows nr1", expert_rows_us(&c, ER_MID_DIRECT_ROWS, false), mid_bytes);
        expert_rows_figure(f[3], sizeof(f[3]), "walk", expert_rows_us(&c, ER_MID_DIRECT_ROWS, true), mid_bytes);
        expert_rows_figure(f[4], sizeof(f[4]), "direct rows nr2", expert_rows_us(&c, ER_MID_DIRECT_ROWS_NR2, false), mid_bytes);
        expert_rows_figure(f[5], sizeof(f[5]), "walk", expert_rows_us(&c, ER_MID_DIRECT_ROWS_NR2, true), mid_bytes);
        c.same = true;
        expert_rows_figure(f[6], sizeof(f[6]), "shipped", expert_rows_us(&c, ER_MID_SHIPPED, false), mid_same);
        expert_rows_figure(f[7], sizeof(f[7]), "direct rows nr1", expert_rows_us(&c, ER_MID_DIRECT_ROWS, false), mid_same);
        c.same = false;
        printf("timing: qwen4 expert rows T=%u mid: %s, %s | %s, %s | %s, %s | every row the same ten: %s, %s\n",
               T, f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7]);
        char d[8][96];
        expert_rows_figure(d[0], sizeof(d[0]), "shipped", expert_rows_us(&c, ER_DOWN, false), down_bytes);
        expert_rows_figure(d[1], sizeof(d[1]), "walk", expert_rows_us(&c, ER_DOWN, true), down_bytes);
        expert_rows_figure(d[2], sizeof(d[2]), "reduce", expert_rows_us(&c, ER_REDUCE, false), 0.0);
        expert_rows_figure(d[3], sizeof(d[3]), "reduce floor", expert_rows_us(&c, ER_REDUCE, true), 0.0);
        expert_rows_figure(d[4], sizeof(d[4]), "down and reduce", expert_rows_us(&c, ER_DOWN_AND_REDUCE, false), down_bytes);
        static const char *const nr[3] = { "1", "2", "4" };
        for (uint32_t i = 0; i < 3u; i++) {
            char what[48];
            snprintf(what, sizeof(what), "one dispatch nr%s", nr[i]);
            setenv("DS4_QWEN4_DOWN_REDUCE_NR", nr[i], 1);
            expert_rows_figure(d[5 + i], sizeof(d[5 + i]), what, expert_rows_us(&c, ER_DOWN_REDUCE, false), down_bytes);
        }
        unsetenv("DS4_QWEN4_DOWN_REDUCE_NR");
        printf("timing: qwen4 expert rows T=%u down: %s, %s; %s, %s; %s | %s, %s, %s\n",
               T, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]);
    }
    require_ok(ds4_gpu_synchronize(), "expert rows timing: done");
    ds4_gpu_tensor_free(c.R); ds4_gpu_tensor_free(c.blk); ds4_gpu_tensor_free(c.inj); ds4_gpu_tensor_free(c.sg);
    ds4_gpu_tensor_free(c.w); ds4_gpu_tensor_free(c.part); ds4_gpu_tensor_free(c.mid); ds4_gpu_tensor_free(c.x);
    for (uint32_t k = 0; k < EXPERT_ROWS_TURN; k++) {
        ds4_gpu_tensor_free(c.same_sel[k]);
        ds4_gpu_tensor_free(c.sel[k]);
    }
    free(R); free(inj); free(sg); free(w); free(mid); free(x);
    a->used = mark;
}
#endif

#ifdef __APPLE__
static double b8_bench_us(int (*fn)(void *), void *ud, uint32_t warmup, uint32_t iters) {
    for (uint32_t i = 0; i < warmup; i++) require_ok(fn(ud), "b8 bench warmup");
    require_ok(ds4_gpu_synchronize(), "b8 bench warmup sync");
    const double t0 = bench_now();
    require_ok(ds4_gpu_begin_commands(), "b8 bench begin");
    for (uint32_t i = 0; i < iters; i++) require_ok(fn(ud), "b8 bench iter");
    require_ok(ds4_gpu_end_commands(), "b8 bench end");
    return 1e6 * (bench_now() - t0) / (double)iters;
}

typedef struct {
    const arena_t *a;
    uint64_t off[6];
    uint32_t types[4], out_rows[4];
    ds4_gpu_tensor *t[12];
    ds4_gpu_tensor *outs[4];
    ds4_gpu_qwen4_attn_row arows[20];
    ds4_gpu_qwen4_gdn_row grows[20];
    uint32_t T;
    bool fused;
} b8_opt_ctx;

static int b8_call_hc_mix_split8(void *ud) {
    b8_opt_ctx *c = ud;
    return ds4_gpu_qwen4_hc_gate_mix_tensor(c->t[3], c->t[4], c->t[5], c->a->base, c->a->size, c->off[0],
                                            1u, 8u, 2560u, 4u, 320u) &&
           ds4_gpu_qwen4_hc_gate_mix_tensor(c->t[6], c->t[7], c->t[8], c->a->base, c->a->size, c->off[0],
                                            1u, 8u, 2560u, 4u, 320u);
}

static int b8_call_hc_down_mm(void *ud) {
    b8_opt_ctx *c = ud;
    return ds4_gpu_qwen4_dense_mm_tensor(c->t[0], c->t[1], c->a->base, c->a->size, c->off[0], 1u,
                                         c->T, 10240u, 320u);
}

static int b8_call_hc_down_split8(void *ud) {
    b8_opt_ctx *c = ud;
    return ds4_gpu_matmul_f16_rows_exact_nr0_tensor(c->t[2], 320u, c->a->base, c->a->size, c->off[0],
                                                    10240u, 320u, c->t[3], 8u, 2u) &&
           ds4_gpu_matmul_f16_rows_exact_nr0_tensor(c->t[4], 320u, c->a->base, c->a->size, c->off[0],
                                                    10240u, 320u, c->t[5], 8u, 2u);
}

static int b8_call_hc_mix(void *ud) {
    b8_opt_ctx *c = ud;
    return ds4_gpu_qwen4_hc_gate_mix_tensor(c->t[0], c->t[1], c->t[2], c->a->base, c->a->size, c->off[0],
                                            1u, c->T, 2560u, 4u, 320u);
}

static int b8_call_hc_norm(void *ud) {
    b8_opt_ctx *c = ud;
    return ds4_gpu_qwen4_hc_norm_tensor(c->t[0], c->t[1], c->t[2], c->a->base, c->a->size,
                                        c->off[0], c->off[1], 1u, c->T, 2560u, 4u, 4u, 1e-6f, NULL);
}

static int b8_call_multi_gemv(void *ud) {
    b8_opt_ctx *c = ud;
    return ds4_gpu_qwen4_multi_gemv_tensor(c->t[0], c->T, 2560u, 4u, c->outs,
                                           c->a->base, c->a->size, c->off, c->types, c->out_rows);
}

static int b8_call_attn_prep(void *ud) {
    b8_opt_ctx *c = ud;
    if (c->fused) {
        return ds4_gpu_qwen4_attn_prep_block_rows_tensor(
                c->t[0], c->t[1], c->t[2], c->t[3], c->t[4], c->t[5], c->t[6], c->t[7],
                c->t[8], 0u, c->arows, c->T, c->a->base, c->a->size,
                c->off[0], c->off[1], c->off[2], c->off[3],
                4u, 24u, 2u, 256u, 64u, 4u, 128u, 1000000.0f, 1e-6f);
    }
    return ds4_gpu_qwen4_attn_prep_rows_tensor(
                c->t[0], c->t[1], c->t[2], c->t[3], c->t[4], c->t[5], c->t[6], c->t[7],
                c->t[8], 0u, c->arows, c->T, c->a->base, c->a->size,
                c->off[0], c->off[1], c->off[2],
                24u, 2u, 256u, 64u, 4u, 128u, 1000000.0f, 1e-6f) &&
           ds4_gpu_qwen4_idx_block_key_rows_tensor(
                c->t[8], 0u, c->arows, c->T, c->a->base, c->a->size, c->off[3],
                4u, 128u, 64u, 1000000.0f, 1e-6f);
}

static int b8_call_attn_decode(void *ud) {
    b8_opt_ctx *c = ud;
    return ds4_gpu_qwen4_attn_decode_rows_tensor(
            c->t[0], c->t[1], c->t[2], c->t[3], c->t[4], c->t[5],
            c->t[6], 0u, c->arows, c->T, 24u, 2u, 256u, 256u, 1.0f / 16.0f);
}

static int b8_call_gdn_front(void *ud) {
    b8_opt_ctx *c = ud;
    return ds4_gpu_qwen4_gdn_front_rows_tensor(
            c->t[0], c->t[1], c->t[2], c->t[3], c->a->base, c->a->size,
            c->off[0], c->off[1], c->off[2], c->off[3], c->off[4], c->types[0],
            c->t[4], 0u, c->grows, c->T, c->T, 16u, 48u, 128u, 4u, 2560u);
}

static int b8_call_gdn_scan(void *ud) {
    b8_opt_ctx *c = ud;
    if (c->fused) {
        return ds4_gpu_qwen4_gdn_scan_out_rows_tensor(
                c->t[0], c->t[1], c->t[2], c->t[3], c->t[4], c->a->base, c->a->size, c->off[0],
                c->t[5], 0u, c->grows, c->T, c->T, 16u, 48u, 128u, 10240u, 6144u, 1e-6f);
    }
    return ds4_gpu_qwen4_gdn_scan_rows2_tensor(
                c->t[0], c->t[1], c->t[2], c->t[3], c->t[5], 0u, c->grows, c->T, c->T,
                16u, 48u, 128u, 10240u, 6144u) &&
           ds4_gpu_qwen4_gdn_out_tensor(
                c->t[0], c->t[4], c->a->base, c->a->size, c->off[0], c->T, 48u, 128u, 1e-6f, NULL, 0u);
}

static int b8_call_router(void *ud) {
    b8_opt_ctx *c = ud;
    return ds4_gpu_qwen4_router_topk_tensor(c->t[0], c->t[1], c->t[2], c->t[3], c->a->base, c->a->size,
                                            c->off[0], 0u, 2560u, c->t[4], c->T, 512u, 10u);
}

static int b8_call_ple_gate(void *ud) {
    b8_opt_ctx *c = ud;
    return ds4_gpu_qwen4_ple_gate_tensor(c->t[0], c->t[1], c->t[2], c->t[3], c->t[4], c->a->base, c->a->size,
                                         c->off[0], c->off[1], c->off[2], c->T, 2560u, 4u, 1e-6f);
}

static void test_b8_kernel_opts(arena_t *a) {
    const bool bench = !rows_forms_off_env();
    printf("qwen4 B=2..8 kernel opt parity%s\n", bench ? " + A/B microbench" : "");

    {
        const uint64_t mark = a->used;
        const uint32_t E = 2560u, hc = 4u, rank = 320u, T = 8u;
        double *sh = NULL;
        const uint64_t up_off = arena_f16(a, (uint64_t)hc * E * rank, &sh, 0.2f);
        free(sh);
        float *xn = rand_vec((uint64_t)T * hc * E, 1.0f), *lo = rand_vec((uint64_t)T * rank, 4.0f);
        ds4_gpu_tensor *gx = upload(xn, (uint64_t)T * hc * E), *gl = upload(lo, (uint64_t)T * rank);
        ds4_gpu_tensor *go = upload(NULL, (uint64_t)T * E);
        b8_opt_ctx c = { .a = a, .off = { up_off }, .t = { go, gx, gl }, .T = T };
        require_ok(setenv("DS4_QWEN4_HC_MIX_VEC4", "0", 1) == 0 && b8_call_hc_mix(&c), "hc_mix legacy");
        float *ref = download(go, (uint64_t)T * E);
        require_ok(setenv("DS4_QWEN4_HC_MIX_VEC4", "1", 1) == 0 && b8_call_hc_mix(&c), "hc_mix vec4");
        float *got = download(go, (uint64_t)T * E);
        double worst = 0.0;
        for (uint64_t i = 0; i < (uint64_t)T * E; i++) {
            const double d = fabs((double)got[i] - (double)ref[i]);
            if (d > worst) worst = d;
        }
        require_ok(worst <= 2e-5, "hc_mix vec4 vs legacy tolerance");
        if (bench) {
            require_ok(setenv("DS4_QWEN4_HC_MIX_VEC4", "0", 1) == 0, "hc_mix bench legacy env");
            const double us_old = b8_bench_us(b8_call_hc_mix, &c, 4u, 40u);
            require_ok(setenv("DS4_QWEN4_HC_MIX_VEC4", "1", 1) == 0, "hc_mix bench vec4 env");
            const double us_new = b8_bench_us(b8_call_hc_mix, &c, 4u, 40u);
            printf("  [b8-ab] hc_gate_mix T=8: legacy %.2f us -> vec4 %.2f us (%.2fx, max_diff=%.2e)\n",
                   us_old, us_new, us_old / us_new, worst);
        }
        unsetenv("DS4_QWEN4_HC_MIX_VEC4");
        free(got); free(ref); free(lo); free(xn);
        ds4_gpu_tensor_free(go); ds4_gpu_tensor_free(gl); ds4_gpu_tensor_free(gx);
        a->used = mark;
    }

    {
        const uint64_t mark = a->used;
        const uint32_t E = 2560u, hc = 4u, CH = DS4_QWEN4_HC_CHUNKS;
        double *sh = NULL;
        const uint64_t g_off = arena_f32(a, (uint64_t)hc * E, &sh, 0.5f, 1.5f); free(sh);
        const uint64_t i_off = arena_f16(a, (uint64_t)hc * hc * E, &sh, 0.1f); free(sh);
        const uint32_t ts[2] = { 4u, 8u };
        for (int ti = 0; ti < 2; ti++) {
            const uint32_t T = ts[ti];
            const uint64_t dim = (uint64_t)hc * E, inj_n = (uint64_t)T * hc * CH * hc;
            float *R = rand_vec((uint64_t)T * dim, 1.0f);
            ds4_gpu_tensor *gR = upload(R, (uint64_t)T * dim);
            ds4_gpu_tensor *gxn = upload(NULL, (uint64_t)T * dim), *ginj = upload(NULL, inj_n);
            b8_opt_ctx c = { .a = a, .off = { g_off, i_off }, .t = { gxn, ginj, gR }, .T = T };
            require_ok(setenv("DS4_QWEN4_HC_NORM_REUSE", "0", 1) == 0 && b8_call_hc_norm(&c), "hc_norm off");
            float *rx = download(gxn, (uint64_t)T * dim), *ri = download(ginj, inj_n);
            require_ok(setenv("DS4_QWEN4_HC_NORM_REUSE", "1", 1) == 0 && b8_call_hc_norm(&c), "hc_norm reuse");
            float *gx = download(gxn, (uint64_t)T * dim), *gi = download(ginj, inj_n);
            check_exact_f32("hc_norm_reuse r_sh xn", gx, rx, (uint64_t)T * dim);
            check_exact_f32("hc_norm_reuse r_sh inj", gi, ri, inj_n);
            if (bench) {
                require_ok(setenv("DS4_QWEN4_HC_NORM_REUSE", "0", 1) == 0, "hc_norm bench off");
                const double us_old = b8_bench_us(b8_call_hc_norm, &c, 4u, 40u);
                require_ok(setenv("DS4_QWEN4_HC_NORM_REUSE", "1", 1) == 0, "hc_norm bench reuse");
                const double us_new = b8_bench_us(b8_call_hc_norm, &c, 4u, 40u);
                printf("  [b8-ab] hc_norm T=%u: non-reuse %.2f us -> reuse %.2f us (%.2fx, 0-ULP)\n",
                       T, us_old, us_new, us_old / us_new);
            }
            unsetenv("DS4_QWEN4_HC_NORM_REUSE");
            free(gi); free(gx); free(ri); free(rx); free(R);
            ds4_gpu_tensor_free(ginj); ds4_gpu_tensor_free(gxn); ds4_gpu_tensor_free(gR);
        }
        a->used = mark;
    }

    {
        const uint64_t mark = a->used;
        const uint32_t in_dim = 2560u, T = 8u;
        double *sh = NULL;
        b8_opt_ctx c = { .a = a, .T = T };
        c.out_rows[0] = 512u; c.types[0] = 8u;  c.off[0] = arena_q8_0(a, 512u, in_dim, &sh, 0.1f); free(sh);
        c.out_rows[1] = 512u; c.types[1] = 8u;  c.off[1] = arena_q8_0(a, 512u, in_dim, &sh, 0.1f); free(sh);
        c.out_rows[2] = 512u; c.types[2] = 1u;  c.off[2] = arena_f16(a, 512ull * in_dim, &sh, 0.1f); free(sh);
        c.out_rows[3] = 128u; c.types[3] = 1u;  c.off[3] = arena_f16(a, 128ull * in_dim, &sh, 0.1f); free(sh);
        float *x = rand_vec((uint64_t)T * in_dim, 1.0f);
        c.t[0] = upload(x, (uint64_t)T * in_dim);
        for (int i = 0; i < 4; i++) c.outs[i] = upload(NULL, (uint64_t)T * c.out_rows[i]);
        for (uint32_t t = 2u; t <= 8u; t++) {
            c.T = t;
            require_ok(setenv("DS4_QWEN4_MULTI_GEMV_ROWS", "0", 1) == 0 && b8_call_multi_gemv(&c), "multi_gemv old");
            float *ref[4];
            for (int i = 0; i < 4; i++) ref[i] = download(c.outs[i], (uint64_t)t * c.out_rows[i]);
            require_ok(setenv("DS4_QWEN4_MULTI_GEMV_ROWS", "1", 1) == 0 && b8_call_multi_gemv(&c), "multi_gemv tok");
            for (int i = 0; i < 4; i++) {
                float *got = download(c.outs[i], (uint64_t)t * c.out_rows[i]);
                check_exact_f32("multi_gemv_tok exact", got, ref[i], (uint64_t)t * c.out_rows[i]);
                free(got); free(ref[i]);
            }
        }
        c.T = 8u;
        if (bench) {
            require_ok(setenv("DS4_QWEN4_MULTI_GEMV_ROWS", "0", 1) == 0, "mg bench old");
            const double us_old = b8_bench_us(b8_call_multi_gemv, &c, 4u, 30u);
            require_ok(setenv("DS4_QWEN4_MULTI_GEMV_ROWS", "1", 1) == 0, "mg bench tok");
            const double us_new = b8_bench_us(b8_call_multi_gemv, &c, 4u, 30u);
            printf("  [b8-ab] multi_gemv T=8 (512Q8+512Q8+512F16+128F16): legacy %.2f us -> tok8 %.2f us (%.2fx, 0-ULP)\n",
                   us_old, us_new, us_old / us_new);
        }
        for (int i = 0; i < 4; i++) ds4_gpu_tensor_free(c.outs[i]);
        ds4_gpu_tensor_free(c.t[0]);
        b8_opt_ctx m = { .a = a, .T = 4u };
        const uint32_t md = 256u;
        m.out_rows[0] = 64u; m.types[0] = 12u; m.off[0] = arena_q4_K(a, 64u, md, &sh, 0.1f); free(sh);
        m.out_rows[1] = 64u; m.types[1] = 30u; m.off[1] = arena_bf16(a, 64ull * md, &sh, 0.1f); free(sh);
        m.out_rows[2] = 64u; m.types[2] = 2u;  m.off[2] = arena_q4_0(a, 64u, md, &sh, 0.1f); free(sh);
        m.out_rows[3] = 64u; m.types[3] = 0u;  m.off[3] = arena_f32(a, 64ull * md, &sh, -0.1f, 0.1f); free(sh);
        m.t[0] = upload(x, (uint64_t)4u * md);
        for (int i = 0; i < 4; i++) m.outs[i] = upload(NULL, (uint64_t)4u * 64u);
        require_ok(setenv("DS4_QWEN4_MULTI_GEMV_ROWS", "0", 1) == 0 &&
                   ds4_gpu_qwen4_multi_gemv_tensor(m.t[0], 4u, md, 4u, m.outs, a->base, a->size, m.off, m.types, m.out_rows),
                   "multi_gemv mixed old");
        float *mref[4];
        for (int i = 0; i < 4; i++) mref[i] = download(m.outs[i], 256u);
        require_ok(setenv("DS4_QWEN4_MULTI_GEMV_ROWS", "1", 1) == 0 &&
                   ds4_gpu_qwen4_multi_gemv_tensor(m.t[0], 4u, md, 4u, m.outs, a->base, a->size, m.off, m.types, m.out_rows),
                   "multi_gemv mixed tok");
        for (int i = 0; i < 4; i++) {
            float *got = download(m.outs[i], 256u);
            if (m.types[i] == 30u) {
                check_exact_f32("multi_gemv_tok BF16 exact", got, mref[i], 256u);
            } else {
                double worst = 0.0;
                for (uint32_t j = 0; j < 256u; j++) {
                    const double d = fabs((double)got[j] - (double)mref[i][j]);
                    if (d > worst) worst = d;
                }
                char msg[96];
                snprintf(msg, sizeof(msg), "multi_gemv_tok type %u tolerance (worst=%.2e)", m.types[i], worst);
                require_ok(worst <= 1e-6, msg);
            }
            free(got); free(mref[i]);
            ds4_gpu_tensor_free(m.outs[i]);
        }
        unsetenv("DS4_QWEN4_MULTI_GEMV_ROWS");
        ds4_gpu_tensor_free(m.t[0]);
        free(x);
        a->used = mark;
    }

    {
        const uint64_t mark = a->used;
        const uint32_t T = 8u, H = 24u, Hkv = 2u, D = 256u, Hi = 4u, Di = 128u, cap = 32u, ratio = 4u;
        const uint32_t pos_list[8] = { 3u, 4u, 7u, 8u, 11u, 12u, 15u, 16u };
        double *sh = NULL;
        b8_opt_ctx c = { .a = a, .T = T };
        c.off[0] = arena_f32(a, D, &sh, 0.5f, 1.5f); free(sh);
        c.off[1] = arena_f32(a, D, &sh, 0.5f, 1.5f); free(sh);
        c.off[2] = arena_f32(a, Di, &sh, 0.5f, 1.5f); free(sh);
        c.off[3] = arena_f32(a, Di, &sh, 0.5f, 1.5f); free(sh);
        float *qg = rand_vec((uint64_t)T * H * 2u * D, 1.0f);
        float *kp = rand_vec((uint64_t)T * Hkv * D, 1.0f), *vp = rand_vec((uint64_t)T * Hkv * D, 1.0f);
        float *iq = rand_vec((uint64_t)T * Hi * Di, 1.0f), *ik = rand_vec((uint64_t)T * Di, 1.0f);
        float *ik0 = rand_vec((uint64_t)cap * Di, 1.0f);
        uint32_t *pos3_h = malloc((size_t)cap * 4u * sizeof(uint32_t));
        require_ok(pos3_h != NULL, "attn prep pos3 alloc");
        for (uint32_t p = 0; p < cap; p++) {
            pos3_h[4u * p + 0] = p; pos3_h[4u * p + 1] = p + 1u;
            pos3_h[4u * p + 2] = p + 2u; pos3_h[4u * p + 3] = 0u;
        }
        c.t[0] = upload(NULL, (uint64_t)T * H * D);
        c.t[1] = upload(NULL, (uint64_t)T * H * D);
        c.t[2] = upload(NULL, (uint64_t)T * Hi * Di);
        c.t[3] = upload(qg, (uint64_t)T * H * 2u * D);
        c.t[4] = upload(kp, (uint64_t)T * Hkv * D);
        c.t[5] = upload(vp, (uint64_t)T * Hkv * D);
        c.t[6] = upload(iq, (uint64_t)T * Hi * Di);
        c.t[7] = upload(ik, (uint64_t)T * Di);
        c.t[8] = ds4_gpu_tensor_alloc(64u * 64u);
        ds4_gpu_tensor *kc[8], *vc[8], *ikc[8], *bk[8], *p3 = ds4_gpu_tensor_alloc((uint64_t)cap * 16u);
        require_ok(ds4_gpu_tensor_write(p3, 0, pos3_h, (uint64_t)cap * 16u), "write pos3");
        const uint64_t kv_bytes = (uint64_t)cap * Hkv * D * 2u;
        const uint64_t bk_bytes = (uint64_t)(cap / ratio) * Di * 2u;
        for (uint32_t r = 0; r < T; r++) {
            kc[r] = ds4_gpu_tensor_alloc(kv_bytes);
            vc[r] = ds4_gpu_tensor_alloc(kv_bytes);
            ikc[r] = upload(ik0, (uint64_t)cap * Di);
            bk[r] = ds4_gpu_tensor_alloc(bk_bytes);
            require_ok(ds4_gpu_tensor_fill_f32(kc[r], 0.0f, kv_bytes / 4u) &&
                       ds4_gpu_tensor_fill_f32(vc[r], 0.0f, kv_bytes / 4u) &&
                       ds4_gpu_tensor_fill_f32(bk[r], 0.0f, bk_bytes / 4u), "zero kv/bk");
            c.arows[r] = (ds4_gpu_qwen4_attn_row){
                .k_cache = kc[r], .v_cache = vc[r], .ik_cache = ikc[r], .block_key = bk[r],
                .pos3 = p3, .pos = pos_list[r], .use_sel = 0
            };
        }
        require_ok(ds4_gpu_qwen4_attn_rows_stage(c.t[8], 0u, c.arows, T, ratio), "stage attn rows");
        require_ok(setenv("DS4_QWEN4_ATTN_PREP_FAST", "0", 1) == 0, "attn prep legacy env");
        c.fused = false;
        require_ok(b8_call_attn_prep(&c), "attn prep legacy 2-dispatch");
        float *rq = download(c.t[0], (uint64_t)T * H * D);
        float *rg = download(c.t[1], (uint64_t)T * H * D);
        float *riq = download(c.t[2], (uint64_t)T * Hi * Di);
        uint16_t *rk[8], *rv[8], *rbk[8];
        float *rik[8];
        for (uint32_t r = 0; r < T; r++) {
            rk[r] = malloc(kv_bytes); rv[r] = malloc(kv_bytes); rbk[r] = malloc(bk_bytes);
            require_ok(ds4_gpu_tensor_read(kc[r], 0, rk[r], kv_bytes) &&
                       ds4_gpu_tensor_read(vc[r], 0, rv[r], kv_bytes) &&
                       ds4_gpu_tensor_read(bk[r], 0, rbk[r], bk_bytes), "read legacy kv/bk");
            rik[r] = download(ikc[r], (uint64_t)cap * Di);
            require_ok(ds4_gpu_tensor_fill_f32(kc[r], 0.0f, kv_bytes / 4u) &&
                       ds4_gpu_tensor_fill_f32(vc[r], 0.0f, kv_bytes / 4u) &&
                       ds4_gpu_tensor_fill_f32(bk[r], 0.0f, bk_bytes / 4u) &&
                       ds4_gpu_tensor_write(ikc[r], 0, ik0, (uint64_t)cap * Di * 4u), "reset kv/bk");
        }
        require_ok(setenv("DS4_QWEN4_ATTN_PREP_FAST", "1", 1) == 0, "attn prep fast env");
        c.fused = true;
        require_ok(b8_call_attn_prep(&c), "attn prep block fused");
        float *gq = download(c.t[0], (uint64_t)T * H * D);
        float *gg = download(c.t[1], (uint64_t)T * H * D);
        float *giq = download(c.t[2], (uint64_t)T * Hi * Di);
        check_exact_f32("attn_prep_block_rows q", gq, rq, (uint64_t)T * H * D);
        check_exact_f32("attn_prep_block_rows gate", gg, rg, (uint64_t)T * H * D);
        check_exact_f32("attn_prep_block_rows iqn", giq, riq, (uint64_t)T * Hi * Di);
        uint16_t *gk = malloc(kv_bytes), *gv = malloc(kv_bytes), *gbk = malloc(bk_bytes);
        for (uint32_t r = 0; r < T; r++) {
            float *gik = download(ikc[r], (uint64_t)cap * Di);
            require_ok(ds4_gpu_tensor_read(kc[r], 0, gk, kv_bytes) &&
                       ds4_gpu_tensor_read(vc[r], 0, gv, kv_bytes) &&
                       ds4_gpu_tensor_read(bk[r], 0, gbk, bk_bytes), "read fused kv/bk");
            require_ok(memcmp(gk, rk[r], kv_bytes) == 0, "attn_prep_block_rows k_cache exact");
            require_ok(memcmp(gv, rv[r], kv_bytes) == 0, "attn_prep_block_rows v_cache exact");
            require_ok(memcmp(gbk, rbk[r], bk_bytes) == 0, "attn_prep_block_rows block_key exact");
            check_exact_f32("attn_prep_block_rows ik_cache", gik, rik[r], (uint64_t)cap * Di);
            free(gik); free(rik[r]); free(rk[r]); free(rv[r]); free(rbk[r]);
        }
        free(gbk); free(gv); free(gk);
        if (bench) {
            require_ok(setenv("DS4_QWEN4_ATTN_PREP_FAST", "0", 1) == 0, "prep bench old");
            c.fused = false;
            const double us_old = b8_bench_us(b8_call_attn_prep, &c, 4u, 50u);
            require_ok(setenv("DS4_QWEN4_ATTN_PREP_FAST", "1", 1) == 0, "prep bench fused");
            c.fused = true;
            const double us_new = b8_bench_us(b8_call_attn_prep, &c, 4u, 50u);
            printf("  [b8-ab] attn_prep+block_key T=8: legacy 2-disp %.2f us -> fused 32-lane RoPE %.2f us (%.2fx, 0-ULP)\n",
                   us_old, us_new, us_old / us_new);
        }
        unsetenv("DS4_QWEN4_ATTN_PREP_FAST");
        free(giq); free(gg); free(gq); free(riq); free(rg); free(rq);
        for (uint32_t r = 0; r < T; r++) {
            ds4_gpu_tensor_free(bk[r]); ds4_gpu_tensor_free(ikc[r]);
            ds4_gpu_tensor_free(vc[r]); ds4_gpu_tensor_free(kc[r]);
        }
        ds4_gpu_tensor_free(p3);
        for (int i = 0; i < 9; i++) ds4_gpu_tensor_free(c.t[i]);
        free(pos3_h); free(ik0); free(ik); free(iq); free(vp); free(kp); free(qg);
        a->used = mark;
    }

    {
        const uint32_t T = 8u, H = 24u, Hkv = 2u, D = 256u, n_keys = 2048u;
        float *q = rand_vec((uint64_t)T * H * D, 0.5f), *gate = rand_vec((uint64_t)T * H * D, 1.0f);
        const uint64_t kv_n = (uint64_t)n_keys * Hkv * D;
        uint16_t *kh = malloc(kv_n * 2u), *vh = malloc(kv_n * 2u);
        require_ok(kh && vh, "merge kv alloc");
        for (uint64_t i = 0; i < kv_n; i++) {
            kh[i] = f32_to_f16(0.25f * frand());
            vh[i] = f32_to_f16(0.25f * frand());
        }
        ds4_gpu_tensor *kc = ds4_gpu_tensor_alloc(kv_n * 2u), *vc = ds4_gpu_tensor_alloc(kv_n * 2u);
        ds4_gpu_tensor *dummy = ds4_gpu_tensor_alloc(64u);
        require_ok(ds4_gpu_tensor_write(kc, 0, kh, kv_n * 2u) && ds4_gpu_tensor_write(vc, 0, vh, kv_n * 2u),
                   "merge kv write");
        b8_opt_ctx c = { .a = a, .T = T };
        c.t[0] = upload(NULL, (uint64_t)T * H * D);
        c.t[1] = upload(q, (uint64_t)T * H * D);
        c.t[2] = upload(gate, (uint64_t)T * H * D);
        c.t[3] = ds4_gpu_tensor_alloc((uint64_t)T * 256u * 4u);
        c.t[4] = ds4_gpu_tensor_alloc((uint64_t)T * 4u);
        c.t[5] = upload(NULL, ds4_gpu_core_gqa_attn_part_floats(T, H, D));
        c.t[6] = ds4_gpu_tensor_alloc(64u * 64u);
        for (uint32_t r = 0; r < T; r++) {
            c.arows[r] = (ds4_gpu_qwen4_attn_row){
                .k_cache = kc, .v_cache = vc, .ik_cache = dummy, .block_key = dummy,
                .pos3 = dummy, .pos = n_keys - 1u, .use_sel = 0
            };
        }
        require_ok(ds4_gpu_qwen4_attn_rows_stage(c.t[6], 0u, c.arows, T, 4u), "stage merge rows");
        require_ok(setenv("DS4_QWEN4_ATTN_MERGE_FAST", "0", 1) == 0 && b8_call_attn_decode(&c), "merge legacy");
        float *ref = download(c.t[0], (uint64_t)T * H * D);
        require_ok(setenv("DS4_QWEN4_ATTN_MERGE_FAST", "1", 1) == 0 && b8_call_attn_decode(&c), "merge fast");
        float *got = download(c.t[0], (uint64_t)T * H * D);
        check_exact_f32("attn_merge_rows_fast exact", got, ref, (uint64_t)T * H * D);
        if (bench) {
            require_ok(setenv("DS4_QWEN4_ATTN_MERGE_FAST", "0", 1) == 0, "merge bench old");
            const double us_old = b8_bench_us(b8_call_attn_decode, &c, 4u, 30u);
            require_ok(setenv("DS4_QWEN4_ATTN_MERGE_FAST", "1", 1) == 0, "merge bench fast");
            const double us_new = b8_bench_us(b8_call_attn_decode, &c, 4u, 30u);
            printf("  [b8-ab] attn_decode+merge T=8 (pos=2047): legacy %.2f us -> merge_fast %.2f us (delta %+.2f us, 0-ULP)\n",
                   us_old, us_new, us_new - us_old);
        }
        unsetenv("DS4_QWEN4_ATTN_MERGE_FAST");
        free(got); free(ref); free(vh); free(kh); free(gate); free(q);
        for (int i = 0; i < 7; i++) ds4_gpu_tensor_free(c.t[i]);
        ds4_gpu_tensor_free(dummy); ds4_gpu_tensor_free(vc); ds4_gpu_tensor_free(kc);
    }

    {
        const uint64_t mark = a->used;
        const uint32_t T = 8u, Hk = 16u, Hv = 48u, D = 128u, K = 4u, in_dim = 2560u, C = (2u * Hk + Hv) * D;
        const uint32_t wtypes[2] = { 8u, 1u };
        const uint32_t perm[8] = { 3u, 0u, 7u, 1u, 5u, 2u, 6u, 4u };
        for (int wi = 0; wi < 2; wi++) {
            const uint64_t m0 = a->used;
            const uint32_t wt = wtypes[wi];
            double *sh = NULL;
            b8_opt_ctx c = { .a = a, .T = T };
            c.types[0] = wt;
            c.off[0] = arena_f32(a, (uint64_t)C * K, &sh, -0.2f, 0.2f); free(sh);
            c.off[1] = wt == 8u ? arena_q8_0(a, Hv, in_dim, &sh, 0.1f) : arena_f16(a, (uint64_t)Hv * in_dim, &sh, 0.1f); free(sh);
            c.off[2] = wt == 8u ? arena_q8_0(a, Hv, in_dim, &sh, 0.1f) : arena_f16(a, (uint64_t)Hv * in_dim, &sh, 0.1f); free(sh);
            c.off[3] = arena_f32(a, Hv, &sh, -1.0f, -0.1f); free(sh);
            c.off[4] = arena_f32(a, Hv, &sh, -0.5f, 0.5f); free(sh);
            float *qkv0 = rand_vec((uint64_t)T * C, 1.0f);
            float *mixed = rand_vec((uint64_t)T * in_dim, 1.0f);
            const uint64_t hist_n = (uint64_t)(K - 1u) * C;
            float *h0 = rand_vec(hist_n, 1.0f);
            c.t[0] = upload(qkv0, (uint64_t)T * C);
            c.t[1] = upload(mixed, (uint64_t)T * in_dim);
            c.t[2] = upload(NULL, (uint64_t)T * Hv);
            c.t[3] = upload(NULL, (uint64_t)T * Hv);
            c.t[4] = ds4_gpu_tensor_alloc(64u * 64u);
            ds4_gpu_tensor *hist[8], *snap[8], *st_dummy = ds4_gpu_tensor_alloc(64u);
            for (uint32_t r = 0; r < T; r++) {
                hist[r] = upload(h0, hist_n);
                snap[r] = (r & 1u) ? upload(NULL, hist_n) : NULL;
                c.grows[r] = (ds4_gpu_qwen4_gdn_row){
                    .state = st_dummy, .hist = hist[r], .snap_state = NULL, .snap_hist = snap[r],
                    .row0 = perm[r], .n_tok = 1u
                };
            }
            require_ok(ds4_gpu_qwen4_gdn_rows_stage(c.t[4], 0u, c.grows, T), "stage gdn front rows");
            require_ok(setenv("DS4_QWEN4_GDN_FRONT_SHARED", "0", 1) == 0 && b8_call_gdn_front(&c), "gdn front old");
            float *rqkv = download(c.t[0], (uint64_t)T * C);
            float *rga = download(c.t[2], (uint64_t)T * Hv), *rgb = download(c.t[3], (uint64_t)T * Hv);
            float *rh[8], *rs[8];
            for (uint32_t r = 0; r < T; r++) {
                rh[r] = download(hist[r], hist_n);
                rs[r] = snap[r] ? download(snap[r], hist_n) : NULL;
                require_ok(ds4_gpu_tensor_write(hist[r], 0, h0, hist_n * 4u), "reset hist");
            }
            require_ok(ds4_gpu_tensor_write(c.t[0], 0, qkv0, (uint64_t)T * C * 4u), "reset qkv");
            require_ok(setenv("DS4_QWEN4_GDN_FRONT_SHARED", "1", 1) == 0 && b8_call_gdn_front(&c), "gdn front shared");
            float *gqkv = download(c.t[0], (uint64_t)T * C);
            float *gga = download(c.t[2], (uint64_t)T * Hv), *ggb = download(c.t[3], (uint64_t)T * Hv);
            check_exact_f32("gdn_front_shared qkv", gqkv, rqkv, (uint64_t)T * C);
            check_exact_f32("gdn_front_shared ga", gga, rga, (uint64_t)T * Hv);
            check_exact_f32("gdn_front_shared gb", ggb, rgb, (uint64_t)T * Hv);
            for (uint32_t r = 0; r < T; r++) {
                float *gh = download(hist[r], hist_n);
                check_exact_f32("gdn_front_shared hist", gh, rh[r], hist_n);
                free(gh); free(rh[r]);
                if (snap[r]) {
                    float *gs = download(snap[r], hist_n);
                    check_exact_f32("gdn_front_shared snap", gs, rs[r], hist_n);
                    free(gs); free(rs[r]);
                }
            }
            if (bench && wt == 8u) {
                require_ok(setenv("DS4_QWEN4_GDN_FRONT_SHARED", "0", 1) == 0, "gdn front bench old");
                const double us_old = b8_bench_us(b8_call_gdn_front, &c, 4u, 50u);
                require_ok(setenv("DS4_QWEN4_GDN_FRONT_SHARED", "1", 1) == 0, "gdn front bench shared");
                const double us_new = b8_bench_us(b8_call_gdn_front, &c, 4u, 50u);
                printf("  [b8-ab] gdn_front_rows T=8 (Q8_0): legacy %.2f us -> shared8 %.2f us (%.2fx, 0-ULP)\n",
                       us_old, us_new, us_old / us_new);
            }
            unsetenv("DS4_QWEN4_GDN_FRONT_SHARED");
            free(ggb); free(gga); free(gqkv); free(rgb); free(rga); free(rqkv);
            for (uint32_t r = 0; r < T; r++) {
                if (snap[r]) ds4_gpu_tensor_free(snap[r]);
                ds4_gpu_tensor_free(hist[r]);
            }
            ds4_gpu_tensor_free(st_dummy);
            for (int i = 0; i < 5; i++) ds4_gpu_tensor_free(c.t[i]);
            free(h0); free(mixed); free(qkv0);
            a->used = m0;
        }
        a->used = mark;
    }

    {
        const uint64_t mark = a->used;
        const uint32_t Hk = 16u, Hv = 48u, D = 128u, C = (2u * Hk + Hv) * D, V = Hv * D;
        const uint64_t st_n = (uint64_t)Hv * D * D;
        double *sh = NULL;
        const uint64_t norm_off = arena_f32(a, D, &sh, 0.5f, 1.5f); free(sh);
        float *qkv = rand_vec(8ull * C, 0.25f), *ga = rand_vec(8ull * Hv, 0.5f), *gb = rand_vec(8ull * Hv, 0.5f);
        for (uint64_t i = 0; i < 8ull * Hv; i++) { ga[i] = 0.5f + 0.4f * fabsf(ga[i]); gb[i] = 0.1f + 0.8f * fabsf(gb[i]); }
        float *z = rand_vec(8ull * V, 1.0f), *st0 = rand_vec(st_n, 0.2f);
        b8_opt_ctx c = { .a = a, .off = { norm_off }, .T = 8u };
        c.t[0] = upload(NULL, 8ull * V);
        c.t[1] = upload(qkv, 8ull * C);
        c.t[2] = upload(ga, 8ull * Hv);
        c.t[3] = upload(gb, 8ull * Hv);
        c.t[4] = upload(z, 8ull * V);
        c.t[5] = ds4_gpu_tensor_alloc(64u * 64u);
        ds4_gpu_tensor *st[8], *h_dummy = ds4_gpu_tensor_alloc(64u);
        for (uint32_t r = 0; r < 8u; r++) {
            st[r] = upload(st0, st_n);
            c.grows[r] = (ds4_gpu_qwen4_gdn_row){ .state = st[r], .hist = h_dummy, .row0 = r, .n_tok = 1u };
        }
        require_ok(ds4_gpu_qwen4_gdn_rows_stage(c.t[5], 0u, c.grows, 8u), "stage gdn scan plain");
        c.fused = false;
        require_ok(b8_call_gdn_scan(&c), "gdn scan+out unfused plain");
        float *ro = download(c.t[0], 8ull * V), *rst = download(st[0], st_n);
        const char *nsgs[3] = { "2", "4", "8" };
        double us_fused[3] = { 0, 0, 0 };
        for (int ni = 0; ni < 3; ni++) {
            for (uint32_t r = 0; r < 8u; r++) require_ok(ds4_gpu_tensor_write(st[r], 0, st0, st_n * 4u), "reset st");
            require_ok(setenv("DS4_QWEN4_GDN_SCAN_OUT_NSG", nsgs[ni], 1) == 0, "set scan out nsg");
            c.fused = true;
            require_ok(b8_call_gdn_scan(&c), "gdn scan+out fused plain");
            float *go = download(c.t[0], 8ull * V), *gst = download(st[0], st_n);
            check_exact_f32("gdn_scan_out_rows plain out", go, ro, 8ull * V);
            check_exact_f32("gdn_scan_out_rows plain state", gst, rst, st_n);
            free(gst); free(go);
            if (bench) us_fused[ni] = b8_bench_us(b8_call_gdn_scan, &c, 3u, 25u);
        }
        if (bench) {
            c.fused = false;
            const double us_old = b8_bench_us(b8_call_gdn_scan, &c, 3u, 25u);
            printf("  [b8-ab] gdn_scan+out T=8: unfused %.2f us -> fused nsg2=%.2f us nsg4=%.2f us nsg8=%.2f us (0-ULP)\n",
                   us_old, us_fused[0], us_fused[1], us_fused[2]);
        }
        unsetenv("DS4_QWEN4_GDN_SCAN_OUT_NSG");
        free(rst); free(ro);

        ds4_gpu_tensor *sn[4];
        for (uint32_t r = 0; r < 4u; r++) {
            require_ok(ds4_gpu_tensor_write(st[r], 0, st0, st_n * 4u), "reset ragged st");
            sn[r] = upload(NULL, st_n);
            c.grows[r] = (ds4_gpu_qwen4_gdn_row){ .state = st[r], .hist = h_dummy, .snap_state = sn[r],
                                                  .row0 = r * 2u, .n_tok = 2u };
        }
        require_ok(ds4_gpu_qwen4_gdn_rows_stage(c.t[5], 0u, c.grows, 4u), "stage gdn scan ragged");
        require_ok(ds4_gpu_qwen4_gdn_scan_rows2_tensor(c.t[0], c.t[1], c.t[2], c.t[3], c.t[5], 0u, c.grows, 4u, 8u,
                                                       Hk, Hv, D, C, V) &&
                   ds4_gpu_qwen4_gdn_out_tensor(c.t[0], c.t[4], a->base, a->size, norm_off, 8u, Hv, D, 1e-6f, NULL, 0u),
                   "gdn scan+out unfused ragged");
        float *rro = download(c.t[0], 8ull * V), *rrst = download(st[0], st_n), *rrsn = download(sn[0], st_n);
        for (uint32_t r = 0; r < 4u; r++) require_ok(ds4_gpu_tensor_write(st[r], 0, st0, st_n * 4u), "reset ragged st 2");
        require_ok(ds4_gpu_qwen4_gdn_scan_out_rows_tensor(c.t[0], c.t[1], c.t[2], c.t[3], c.t[4], a->base, a->size,
                                                          norm_off, c.t[5], 0u, c.grows, 4u, 8u, Hk, Hv, D, C, V, 1e-6f),
                   "gdn scan+out fused ragged");
        float *gro = download(c.t[0], 8ull * V), *grst = download(st[0], st_n), *grsn = download(sn[0], st_n);
        check_exact_f32("gdn_scan_out_rows ragged out", gro, rro, 8ull * V);
        check_exact_f32("gdn_scan_out_rows ragged state", grst, rrst, st_n);
        check_exact_f32("gdn_scan_out_rows ragged snap", grsn, rrsn, st_n);
        free(grsn); free(grst); free(gro); free(rrsn); free(rrst); free(rro);
        for (uint32_t r = 0; r < 4u; r++) ds4_gpu_tensor_free(sn[r]);
        for (uint32_t r = 0; r < 8u; r++) ds4_gpu_tensor_free(st[r]);
        ds4_gpu_tensor_free(h_dummy);
        for (int i = 0; i < 6; i++) ds4_gpu_tensor_free(c.t[i]);
        free(st0); free(z); free(gb); free(ga); free(qkv);
        a->used = mark;
    }

    {
        const uint64_t mark = a->used;
        const uint32_t T = 8u, E = 2560u;
        double *sh = NULL;
        const uint64_t gate_off = arena_f32(a, E, &sh, -0.05f, 0.05f); free(sh);
        const uint32_t nes[2] = { 512u, 130u }, ks[2] = { 10u, 4u };
        for (int ci = 0; ci < 2; ci++) {
            const uint32_t NE = nes[ci], k = ks[ci];
            float *lg = rand_vec((uint64_t)T * NE, 3.0f), *x = rand_vec((uint64_t)T * E, 1.0f);
            b8_opt_ctx c = { .a = a, .off = { gate_off }, .T = T };
            c.t[0] = ds4_gpu_tensor_alloc((uint64_t)T * k * 4u);
            c.t[1] = upload(NULL, (uint64_t)T * k);
            c.t[2] = upload(lg, (uint64_t)T * NE);
            c.t[3] = upload(x, (uint64_t)T * E);
            c.t[4] = upload(NULL, T);
            require_ok(setenv("DS4_QWEN4_ROUTER_TOPK_FAST", "0", 1) == 0 &&
                       ds4_gpu_qwen4_router_topk_tensor(c.t[0], c.t[1], c.t[2], c.t[3], a->base, a->size,
                                                        gate_off, 0u, E, c.t[4], T, NE, k), "router old");
            int32_t *rsel = malloc((size_t)T * k * 4u), *gsel = malloc((size_t)T * k * 4u);
            require_ok(ds4_gpu_tensor_read(c.t[0], 0, rsel, (uint64_t)T * k * 4u), "router old sel");
            float *rw = download(c.t[1], (uint64_t)T * k), *rsg = download(c.t[4], T);
            require_ok(setenv("DS4_QWEN4_ROUTER_TOPK_FAST", "1", 1) == 0 &&
                       ds4_gpu_qwen4_router_topk_tensor(c.t[0], c.t[1], c.t[2], c.t[3], a->base, a->size,
                                                        gate_off, 0u, E, c.t[4], T, NE, k), "router fast");
            require_ok(ds4_gpu_tensor_read(c.t[0], 0, gsel, (uint64_t)T * k * 4u), "router fast sel");
            float *gw = download(c.t[1], (uint64_t)T * k), *gsg = download(c.t[4], T);
            require_ok(memcmp(rsel, gsel, (size_t)T * k * 4u) == 0, "router_topk_fast selected exact");
            double dw = 0.0, dsg = 0.0;
            for (uint32_t i = 0; i < T * k; i++) { const double d = fabs((double)gw[i] - (double)rw[i]); if (d > dw) dw = d; }
            for (uint32_t i = 0; i < T; i++) { const double d = fabs((double)gsg[i] - (double)rsg[i]); if (d > dsg) dsg = d; }
            require_ok(dw <= 2e-6 && dsg <= 1e-5, "router_topk_fast weights/shared_gate tolerance");
            if (bench && NE == 512u) {
                require_ok(setenv("DS4_QWEN4_ROUTER_TOPK_FAST", "0", 1) == 0, "router bench old");
                const double us_old = b8_bench_us(b8_call_router, &c, 4u, 80u);
                require_ok(setenv("DS4_QWEN4_ROUTER_TOPK_FAST", "1", 1) == 0, "router bench fast");
                const double us_new = b8_bench_us(b8_call_router, &c, 4u, 80u);
                printf("  [b8-ab] router_topk T=8 (512->10): legacy %.2f us -> fast %.2f us (%.2fx, dw=%.2e)\n",
                       us_old, us_new, us_old / us_new, dw);
            }
            unsetenv("DS4_QWEN4_ROUTER_TOPK_FAST");
            free(gsg); free(gw); free(rsg); free(rw); free(gsel); free(rsel); free(x); free(lg);
            for (int i = 0; i < 5; i++) ds4_gpu_tensor_free(c.t[i]);
        }
        a->used = mark;
    }

    if (bench) {
        const uint64_t mark = a->used;
        const uint32_t T = 8u, E = 2560u, hc = 4u;
        const uint64_t dim = (uint64_t)E * hc;
        double *sh = NULL;
        b8_opt_ctx c = { .a = a, .T = T };
        c.off[0] = arena_f32(a, dim, &sh, 0.5f, 1.5f); free(sh);
        c.off[1] = arena_f32(a, dim, &sh, 0.5f, 1.5f); free(sh);
        c.off[2] = arena_f32(a, dim, &sh, 0.5f, 1.5f); free(sh);
        float *R = rand_vec((uint64_t)T * dim, 1.0f), *K = rand_vec((uint64_t)T * dim, 1.0f), *V = rand_vec((uint64_t)T * E, 1.0f);
        c.t[0] = upload(NULL, (uint64_t)T * dim);
        c.t[1] = upload(NULL, (uint64_t)T * dim);
        c.t[2] = upload(R, (uint64_t)T * dim);
        c.t[3] = upload(K, (uint64_t)T * dim);
        c.t[4] = upload(V, (uint64_t)T * E);
        const double us = b8_bench_us(b8_call_ple_gate, &c, 4u, 50u);
        printf("  [b8-ab] ple_gate T=8 (32-TG reg-cached): %.2f us\n", us);
        for (int i = 0; i < 5; i++) ds4_gpu_tensor_free(c.t[i]);
        free(V); free(K); free(R);
        a->used = mark;
    }
}

static void test_b16_kernel_opts(arena_t *a) {
    printf("b16 kernel optimizations\n");
    const bool bench = getenv("DS4_TEST_QWEN4_NO_BENCH") == NULL;

    {
        const uint64_t mark = a->used;
        const uint32_t E = 2560u, hc = 4u, rank = 320u;
        const uint64_t dim = (uint64_t)E * hc;
        double *sh = NULL;
        const uint64_t up_off = arena_f16(a, dim * rank, &sh, 0.1f); free(sh);
        const uint32_t widths[2] = { 13u, 16u };
        for (int wi = 0; wi < 2; wi++) {
            const uint32_t T = widths[wi];
            float *xn = rand_vec((uint64_t)T * dim, 1.0f), *lo = rand_vec((uint64_t)T * rank, 1.0f);
            b8_opt_ctx c = { .a = a, .off = { up_off }, .T = T };
            c.t[0] = upload(NULL, (uint64_t)T * E);
            c.t[1] = upload(xn, (uint64_t)T * dim);
            c.t[2] = upload(lo, (uint64_t)T * rank);
            require_ok(setenv("DS4_QWEN4_HC_MIX_VEC4", "0", 1) == 0 && b8_call_hc_mix(&c), "hc_mix b16 legacy");
            float *ref = download(c.t[0], (uint64_t)T * E);
            require_ok(setenv("DS4_QWEN4_HC_MIX_VEC4", "1", 1) == 0 && b8_call_hc_mix(&c), "hc_mix b16 vec4");
            float *got = download(c.t[0], (uint64_t)T * E);
            double worst = 0.0;
            for (uint64_t i = 0; i < (uint64_t)T * E; i++) {
                const double d = fabs((double)got[i] - (double)ref[i]);
                if (d > worst) worst = d;
            }
            require_ok(worst <= 2e-6, "hc_gate_mix_vec4_rows16 tolerance");
            if (bench && T == 16u) {
                c.t[3] = ds4_gpu_tensor_view(c.t[0], 0, 8ull * E * 4u);
                c.t[4] = ds4_gpu_tensor_view(c.t[1], 0, 8ull * dim * 4u);
                c.t[5] = ds4_gpu_tensor_view(c.t[2], 0, 8ull * rank * 4u);
                c.t[6] = ds4_gpu_tensor_view(c.t[0], 8ull * E * 4u, 8ull * E * 4u);
                c.t[7] = ds4_gpu_tensor_view(c.t[1], 8ull * dim * 4u, 8ull * dim * 4u);
                c.t[8] = ds4_gpu_tensor_view(c.t[2], 8ull * rank * 4u, 8ull * rank * 4u);
                require_ok(setenv("DS4_QWEN4_HC_MIX_VEC4", "0", 1) == 0, "hc_mix b16 bench legacy");
                const double us_old = b8_bench_us(b8_call_hc_mix, &c, 4u, 30u);
                require_ok(setenv("DS4_QWEN4_HC_MIX_VEC4", "1", 1) == 0, "hc_mix b16 bench vec4");
                const double us_split = b8_bench_us(b8_call_hc_mix_split8, &c, 4u, 30u);
                const double us_new = b8_bench_us(b8_call_hc_mix, &c, 4u, 30u);
                printf("  [b16-ab] hc_gate_mix T=16: legacy %.2f us | 2xvec4_8 %.2f us -> vec4_chunk8 %.2f us (%.2fx vs leg, max_diff=%.2e)\n",
                       us_old, us_split, us_new, us_old / us_new, worst);
                for (int i = 3; i < 9; i++) ds4_gpu_tensor_free(c.t[i]);
            }
            unsetenv("DS4_QWEN4_HC_MIX_VEC4");
            free(got); free(ref); free(lo); free(xn);
            for (int i = 0; i < 3; i++) ds4_gpu_tensor_free(c.t[i]);
        }
        const uint64_t down_off = arena_f16(a, dim * rank, &sh, 0.1f); free(sh);
        float *xn16 = rand_vec(16ull * dim, 1.0f);
        b8_opt_ctx dc = { .a = a, .off = { down_off }, .T = 16u };
        dc.t[0] = upload(NULL, 16ull * rank);
        dc.t[1] = upload(xn16, 16ull * dim);
        dc.t[2] = ds4_gpu_tensor_view(dc.t[0], 0, 8ull * rank * 4u);
        dc.t[3] = ds4_gpu_tensor_view(dc.t[1], 0, 8ull * dim * 4u);
        dc.t[4] = ds4_gpu_tensor_view(dc.t[0], 8ull * rank * 4u, 8ull * rank * 4u);
        dc.t[5] = ds4_gpu_tensor_view(dc.t[1], 8ull * dim * 4u, 8ull * dim * 4u);
        require_ok(b8_call_hc_down_split8(&dc), "hc_down split8 ref");
        float *dref = download(dc.t[0], 16ull * rank);
        require_ok(b8_call_hc_down_mm(&dc), "hc_down dense_mm");
        float *dgot = download(dc.t[0], 16ull * rank);
        double dw = 0.0;
        for (uint64_t i = 0; i < 16ull * rank; i++) {
            const double d = fabs((double)dgot[i] - (double)dref[i]);
            if (d > dw) dw = d;
        }
        require_ok(dw <= 1e-3, "hc_down dense_mm T=16 tolerance");
        if (bench) {
            const double us_split = b8_bench_us(b8_call_hc_down_split8, &dc, 4u, 30u);
            const double us_mm = b8_bench_us(b8_call_hc_down_mm, &dc, 4u, 30u);
            printf("  [b16-ab] hc_down T=16 (10240->320 F16): 2xnr2_8 %.2f us -> dense_mm %.2f us (%.2fx, max_diff=%.2e)\n",
                   us_split, us_mm, us_split / us_mm, dw);
        }
        free(dgot); free(dref); free(xn16);
        for (int i = 0; i < 6; i++) ds4_gpu_tensor_free(dc.t[i]);
        a->used = mark;
    }

    {
        const uint64_t mark = a->used;
        const uint32_t in_dim = 2560u;
        const uint32_t rows[4] = { 512u, 512u, 512u, 128u };
        const uint32_t types[4] = { 8u, 8u, 1u, 1u };
        double *sh = NULL;
        b8_opt_ctx c = { .a = a };
        for (int i = 0; i < 4; i++) {
            c.out_rows[i] = rows[i]; c.types[i] = types[i];
            c.off[i] = types[i] == 8u ? arena_q8_0(a, rows[i], in_dim, &sh, 0.2f)
                                      : arena_f16(a, (uint64_t)rows[i] * in_dim, &sh, 0.2f);
            free(sh);
        }
        const uint32_t widths[3] = { 13u, 16u, 20u };
        for (int wi = 0; wi < 3; wi++) {
            const uint32_t T = widths[wi];
            c.T = T;
            float *x = rand_vec((uint64_t)T * in_dim, 1.0f);
            c.t[0] = upload(x, (uint64_t)T * in_dim);
            float *ref[4];
            for (int i = 0; i < 4; i++) c.outs[i] = upload(NULL, (uint64_t)T * rows[i]);
            require_ok(setenv("DS4_QWEN4_MULTI_GEMV_ROWS", "0", 1) == 0 && b8_call_multi_gemv(&c), "multi_gemv b16 old");
            for (int i = 0; i < 4; i++) ref[i] = download(c.outs[i], (uint64_t)T * rows[i]);
            require_ok(setenv("DS4_QWEN4_MULTI_GEMV_ROWS", "1", 1) == 0 && b8_call_multi_gemv(&c), "multi_gemv b16 tok16");
            for (int i = 0; i < 4; i++) {
                float *got = download(c.outs[i], (uint64_t)T * rows[i]);
                check_exact_f32("multi_gemv_tok16 exact", got, ref[i], (uint64_t)T * rows[i]);
                free(got); free(ref[i]);
            }
            if (bench && T == 16u) {
                require_ok(setenv("DS4_QWEN4_MULTI_GEMV_ROWS", "0", 1) == 0, "multi_gemv b16 bench old");
                const double us_old = b8_bench_us(b8_call_multi_gemv, &c, 4u, 30u);
                require_ok(setenv("DS4_QWEN4_MULTI_GEMV_ROWS", "1", 1) == 0, "multi_gemv b16 bench new");
                const double us_new = b8_bench_us(b8_call_multi_gemv, &c, 4u, 30u);
                printf("  [b16-ab] multi_gemv T=16 (512Q8+512Q8+512F16+128F16): legacy %.2f us -> tok16 %.2f us (%.2fx, 0-ULP)\n",
                       us_old, us_new, us_old / us_new);
            }
            unsetenv("DS4_QWEN4_MULTI_GEMV_ROWS");
            for (int i = 0; i < 4; i++) ds4_gpu_tensor_free(c.outs[i]);
            ds4_gpu_tensor_free(c.t[0]); free(x);
        }
        a->used = mark;
    }

    {
        const uint64_t mark = a->used;
        const uint32_t Hk = 16u, Hv = 48u, D = 128u, K = 4u, E = 2560u, C = (2u * Hk + Hv) * D;
        double *sh = NULL;
        b8_opt_ctx c = { .a = a, .types = { 8u } };
        c.off[0] = arena_f32(a, (uint64_t)C * K, &sh, -0.5f, 0.5f); free(sh);
        c.off[1] = arena_q8_0(a, Hv, E, &sh, 0.2f); free(sh);
        c.off[2] = arena_q8_0(a, Hv, E, &sh, 0.2f); free(sh);
        c.off[3] = arena_f32(a, Hv, &sh, -1.5f, -0.1f); free(sh);
        c.off[4] = arena_f32(a, Hv, &sh, -0.5f, 0.5f); free(sh);
        const uint32_t widths[3] = { 13u, 16u, 20u };
        for (int wi = 0; wi < 3; wi++) {
            const uint32_t T = widths[wi];
            c.T = T;
            float *qkv0 = rand_vec((uint64_t)T * C, 1.0f), *mixed = rand_vec((uint64_t)T * E, 1.0f);
            float *h0 = rand_vec((uint64_t)(K - 1u) * C, 1.0f);
            c.t[0] = upload(qkv0, (uint64_t)T * C);
            c.t[1] = upload(mixed, (uint64_t)T * E);
            c.t[2] = upload(NULL, (uint64_t)T * Hv);
            c.t[3] = upload(NULL, (uint64_t)T * Hv);
            c.t[4] = ds4_gpu_tensor_alloc(64u * 64u);
            ds4_gpu_tensor *hist[20], *st_dummy = ds4_gpu_tensor_alloc(64u);
            for (uint32_t r = 0; r < T; r++) {
                hist[r] = upload(h0, (uint64_t)(K - 1u) * C);
                c.grows[r] = (ds4_gpu_qwen4_gdn_row){ .state = st_dummy, .hist = hist[r], .row0 = r, .n_tok = 1u };
            }
            require_ok(ds4_gpu_qwen4_gdn_rows_stage(c.t[4], 0u, c.grows, T), "stage gdn front b16");
            require_ok(setenv("DS4_QWEN4_GDN_FRONT_SHARED", "0", 1) == 0 && b8_call_gdn_front(&c), "gdn front b16 old");
            float *rq = download(c.t[0], (uint64_t)T * C), *ra = download(c.t[2], (uint64_t)T * Hv),
                  *rb = download(c.t[3], (uint64_t)T * Hv), *rh = download(hist[T - 1u], (uint64_t)(K - 1u) * C);
            require_ok(ds4_gpu_tensor_write(c.t[0], 0, qkv0, (uint64_t)T * C * 4u), "reset qkv b16");
            for (uint32_t r = 0; r < T; r++) require_ok(ds4_gpu_tensor_write(hist[r], 0, h0, (uint64_t)(K - 1u) * C * 4u), "reset hist b16");
            require_ok(setenv("DS4_QWEN4_GDN_FRONT_SHARED", "1", 1) == 0 && b8_call_gdn_front(&c), "gdn front b16 shared");
            float *gq = download(c.t[0], (uint64_t)T * C), *ga = download(c.t[2], (uint64_t)T * Hv),
                  *gb = download(c.t[3], (uint64_t)T * Hv), *gh = download(hist[T - 1u], (uint64_t)(K - 1u) * C);
            check_exact_f32("gdn_front_rows_shared16 qkv", gq, rq, (uint64_t)T * C);
            check_exact_f32("gdn_front_rows_shared16 ga", ga, ra, (uint64_t)T * Hv);
            check_exact_f32("gdn_front_rows_shared16 gb", gb, rb, (uint64_t)T * Hv);
            check_exact_f32("gdn_front_rows_shared16 hist", gh, rh, (uint64_t)(K - 1u) * C);
            if (bench && T == 16u) {
                require_ok(setenv("DS4_QWEN4_GDN_FRONT_SHARED", "1", 1) == 0, "gdn front b16 bench");
                const double us = b8_bench_us(b8_call_gdn_front, &c, 4u, 30u);
                printf("  [b16-ab] gdn_front_rows T=16 (Q8_0, 256-TG): %.2f us (0-ULP)\n", us);
            }
            unsetenv("DS4_QWEN4_GDN_FRONT_SHARED");
            free(gh); free(gb); free(ga); free(gq); free(rh); free(rb); free(ra); free(rq);
            for (uint32_t r = 0; r < T; r++) ds4_gpu_tensor_free(hist[r]);
            ds4_gpu_tensor_free(st_dummy);
            for (int i = 0; i < 5; i++) ds4_gpu_tensor_free(c.t[i]);
            free(h0); free(mixed); free(qkv0);
        }
        a->used = mark;
    }

    {
        const uint64_t mark = a->used;
        const uint32_t T = 16u, H = 24u, Hkv = 2u, D = 256u, Hi = 4u, Di = 128u, ctx = 64u, nblk = ctx / 4u + 1u;
        double *sh = NULL;
        b8_opt_ctx c = { .a = a, .T = T };
        c.off[0] = arena_f32(a, D, &sh, 0.5f, 1.5f); free(sh);
        c.off[1] = arena_f32(a, D, &sh, 0.5f, 1.5f); free(sh);
        c.off[2] = arena_f32(a, Di, &sh, 0.5f, 1.5f); free(sh);
        c.off[3] = arena_f32(a, Di, &sh, 0.5f, 1.5f); free(sh);
        float *qg = rand_vec((uint64_t)T * 2u * H * D, 1.0f), *kp = rand_vec((uint64_t)T * Hkv * D, 1.0f);
        float *vp = rand_vec((uint64_t)T * Hkv * D, 1.0f), *iq = rand_vec((uint64_t)T * Hi * Di, 1.0f);
        float *ik = rand_vec((uint64_t)T * Di, 1.0f), *ik0 = rand_vec((uint64_t)ctx * Di, 0.5f);
        uint32_t *p3 = calloc((size_t)ctx * 4u, sizeof(uint32_t));
        for (uint32_t p = 0; p < ctx; p++) { p3[4u * p] = p; p3[4u * p + 1u] = p; p3[4u * p + 2u] = p; }
        c.t[0] = upload(NULL, (uint64_t)T * H * D);
        c.t[1] = upload(NULL, (uint64_t)T * H * D);
        c.t[2] = upload(NULL, (uint64_t)T * Hi * Di);
        c.t[3] = upload(qg, (uint64_t)T * 2u * H * D);
        c.t[4] = upload(kp, (uint64_t)T * Hkv * D);
        c.t[5] = upload(vp, (uint64_t)T * Hkv * D);
        c.t[6] = upload(iq, (uint64_t)T * Hi * Di);
        c.t[7] = upload(ik, (uint64_t)T * Di);
        c.t[8] = ds4_gpu_tensor_alloc(64u * 64u);
        ds4_gpu_tensor *kc[16], *vc[16], *ikc[16], *bk[16], *pos3 = ds4_gpu_tensor_alloc((uint64_t)ctx * 16u);
        require_ok(ds4_gpu_tensor_write(pos3, 0, p3, (uint64_t)ctx * 16u), "pos3 b16 write");
        for (uint32_t r = 0; r < T; r++) {
            kc[r] = ds4_gpu_tensor_alloc((uint64_t)ctx * Hkv * D * 2u);
            vc[r] = ds4_gpu_tensor_alloc((uint64_t)ctx * Hkv * D * 2u);
            ikc[r] = upload(ik0, (uint64_t)ctx * Di);
            bk[r] = ds4_gpu_tensor_alloc((uint64_t)nblk * Di * 2u);
            require_ok(ds4_gpu_tensor_fill_f32(bk[r], 0.0f, (uint64_t)nblk * Di / 2u), "zero bk b16");
            c.arows[r] = (ds4_gpu_qwen4_attn_row){
                .k_cache = kc[r], .v_cache = vc[r], .ik_cache = ikc[r], .block_key = bk[r], .pos3 = pos3,
                .pos = 3u + r * 3u, .use_sel = 0u,
            };
        }
        require_ok(ds4_gpu_qwen4_attn_rows_stage(c.t[8], 0u, c.arows, T, 4u), "stage attn prep b16");
        require_ok(setenv("DS4_QWEN4_ATTN_PREP_FAST", "0", 1) == 0, "prep b16 legacy");
        c.fused = false;
        require_ok(b8_call_attn_prep(&c), "attn prep b16 old");
        float *rq = download(c.t[0], (uint64_t)T * H * D);
        uint16_t *rbk = malloc((size_t)nblk * Di * 2u);
        require_ok(ds4_gpu_tensor_read(bk[0], 0, rbk, (uint64_t)nblk * Di * 2u), "read old bk b16");
        require_ok(setenv("DS4_QWEN4_ATTN_PREP_FAST", "1", 1) == 0, "prep b16 fast");
        c.fused = true;
        require_ok(b8_call_attn_prep(&c), "attn prep b16 fused");
        float *gq = download(c.t[0], (uint64_t)T * H * D);
        uint16_t *gbk = malloc((size_t)nblk * Di * 2u);
        require_ok(ds4_gpu_tensor_read(bk[0], 0, gbk, (uint64_t)nblk * Di * 2u), "read fast bk b16");
        check_exact_f32("attn_prep_block_rows T=16 q", gq, rq, (uint64_t)T * H * D);
        require_ok(memcmp(rbk, gbk, (size_t)nblk * Di * 2u) == 0, "attn_prep_block_rows T=16 bk exact");
        if (bench) {
            require_ok(setenv("DS4_QWEN4_ATTN_PREP_FAST", "0", 1) == 0, "prep b16 bench old");
            c.fused = false;
            const double us_old = b8_bench_us(b8_call_attn_prep, &c, 4u, 30u);
            require_ok(setenv("DS4_QWEN4_ATTN_PREP_FAST", "1", 1) == 0, "prep b16 bench new");
            c.fused = true;
            const double us_new = b8_bench_us(b8_call_attn_prep, &c, 4u, 30u);
            printf("  [b16-ab] attn_prep+block_key T=16: legacy 2-disp %.2f us -> fused %.2f us (%.2fx, 0-ULP)\n",
                   us_old, us_new, us_old / us_new);
        }
        unsetenv("DS4_QWEN4_ATTN_PREP_FAST");
        free(gbk); free(rbk); free(gq); free(rq);
        for (uint32_t r = 0; r < T; r++) {
            ds4_gpu_tensor_free(kc[r]); ds4_gpu_tensor_free(vc[r]);
            ds4_gpu_tensor_free(ikc[r]); ds4_gpu_tensor_free(bk[r]);
        }
        ds4_gpu_tensor_free(pos3);
        for (int i = 0; i < 9; i++) ds4_gpu_tensor_free(c.t[i]);
        free(p3); free(ik0); free(ik); free(iq); free(vp); free(kp); free(qg);
        a->used = mark;
    }

    {
        const uint64_t mark = a->used;
        const uint32_t T = 16u, H = 24u, Hkv = 2u, D = 256u, ctx = 1024u, pos = 1023u;
        float *qf = rand_vec((uint64_t)T * H * D, 0.5f), *gf = rand_vec((uint64_t)T * H * D, 1.0f);
        uint16_t *kv = malloc((size_t)ctx * Hkv * D * 2u);
        for (uint64_t i = 0; i < (uint64_t)ctx * Hkv * D; i++) kv[i] = f32_to_f16(0.25f * frand());
        b8_opt_ctx c = { .a = a, .T = T };
        c.t[0] = upload(NULL, (uint64_t)T * H * D);
        c.t[1] = upload(qf, (uint64_t)T * H * D);
        c.t[2] = upload(gf, (uint64_t)T * H * D);
        c.t[3] = ds4_gpu_tensor_alloc((uint64_t)T * 256u * 4u);
        c.t[4] = ds4_gpu_tensor_alloc((uint64_t)T * 4u);
        c.t[5] = ds4_gpu_tensor_alloc(ds4_gpu_core_gqa_attn_part_floats(T, H, D) * 4u);
        c.t[6] = ds4_gpu_tensor_alloc(64u * 64u);
        ds4_gpu_tensor *kbuf = ds4_gpu_tensor_alloc((uint64_t)ctx * Hkv * D * 2u);
        ds4_gpu_tensor *vbuf = ds4_gpu_tensor_alloc((uint64_t)ctx * Hkv * D * 2u);
        ds4_gpu_tensor *dummy = ds4_gpu_tensor_alloc(64u);
        require_ok(ds4_gpu_tensor_write(kbuf, 0, kv, (uint64_t)ctx * Hkv * D * 2u) &&
                   ds4_gpu_tensor_write(vbuf, 0, kv, (uint64_t)ctx * Hkv * D * 2u), "kv b16 write");
        for (uint32_t r = 0; r < T; r++) {
            c.arows[r] = (ds4_gpu_qwen4_attn_row){
                .k_cache = kbuf, .v_cache = vbuf, .ik_cache = dummy, .block_key = dummy, .pos3 = dummy,
                .pos = pos, .use_sel = 0u,
            };
        }
        require_ok(ds4_gpu_qwen4_attn_rows_stage(c.t[6], 0u, c.arows, T, 4u), "stage attn decode b16");
        require_ok(setenv("DS4_QWEN4_ATTN_MERGE_FAST", "0", 1) == 0 && b8_call_attn_decode(&c), "attn decode b16 old");
        float *ref = download(c.t[0], (uint64_t)T * H * D);
        require_ok(setenv("DS4_QWEN4_ATTN_MERGE_FAST", "1", 1) == 0 && b8_call_attn_decode(&c), "attn decode b16 fast");
        float *got = download(c.t[0], (uint64_t)T * H * D);
        check_exact_f32("attn_merge_rows_fast T=16 exact", got, ref, (uint64_t)T * H * D);
        if (bench) {
            require_ok(setenv("DS4_QWEN4_ATTN_MERGE_FAST", "0", 1) == 0, "attn merge b16 bench old");
            const double us_old = b8_bench_us(b8_call_attn_decode, &c, 3u, 20u);
            require_ok(setenv("DS4_QWEN4_ATTN_MERGE_FAST", "1", 1) == 0, "attn merge b16 bench new");
            const double us_new = b8_bench_us(b8_call_attn_decode, &c, 3u, 20u);
            printf("  [b16-ab] attn_decode+merge T=16 (pos=1023): legacy %.2f us -> merge_fast %.2f us (%.2fx, 0-ULP)\n",
                   us_old, us_new, us_old / us_new);
        }
        unsetenv("DS4_QWEN4_ATTN_MERGE_FAST");
        free(got); free(ref); free(kv); free(gf); free(qf);
        ds4_gpu_tensor_free(dummy); ds4_gpu_tensor_free(vbuf); ds4_gpu_tensor_free(kbuf);
        for (int i = 0; i < 7; i++) ds4_gpu_tensor_free(c.t[i]);
        a->used = mark;
    }

    {
        const uint64_t mark = a->used;
        const uint32_t T = 16u, Hk = 16u, Hv = 48u, D = 128u, C = (2u * Hk + Hv) * D, V = Hv * D;
        const uint64_t st_n = (uint64_t)Hv * D * D;
        double *sh = NULL;
        const uint64_t norm_off = arena_f32(a, D, &sh, 0.5f, 1.5f); free(sh);
        float *qkv = rand_vec((uint64_t)T * C, 0.25f), *ga = rand_vec((uint64_t)T * Hv, 0.5f), *gb = rand_vec((uint64_t)T * Hv, 0.5f);
        for (uint64_t i = 0; i < (uint64_t)T * Hv; i++) { ga[i] = 0.5f + 0.4f * fabsf(ga[i]); gb[i] = 0.1f + 0.8f * fabsf(gb[i]); }
        float *z = rand_vec((uint64_t)T * V, 1.0f), *st0 = rand_vec(st_n, 0.2f);
        b8_opt_ctx c = { .a = a, .off = { norm_off }, .T = T };
        c.t[0] = upload(NULL, (uint64_t)T * V);
        c.t[1] = upload(qkv, (uint64_t)T * C);
        c.t[2] = upload(ga, (uint64_t)T * Hv);
        c.t[3] = upload(gb, (uint64_t)T * Hv);
        c.t[4] = upload(z, (uint64_t)T * V);
        c.t[5] = ds4_gpu_tensor_alloc(64u * 64u);
        ds4_gpu_tensor *st[16], *h_dummy = ds4_gpu_tensor_alloc(64u);
        for (uint32_t r = 0; r < T; r++) {
            st[r] = upload(st0, st_n);
            c.grows[r] = (ds4_gpu_qwen4_gdn_row){ .state = st[r], .hist = h_dummy, .row0 = r, .n_tok = 1u };
        }
        require_ok(ds4_gpu_qwen4_gdn_rows_stage(c.t[5], 0u, c.grows, T), "stage gdn scan b16");
        c.fused = false;
        require_ok(b8_call_gdn_scan(&c), "gdn scan+out b16 unfused");
        float *ro = download(c.t[0], (uint64_t)T * V), *rst = download(st[T - 1u], st_n);
        for (uint32_t r = 0; r < T; r++) require_ok(ds4_gpu_tensor_write(st[r], 0, st0, st_n * 4u), "reset st b16");
        c.fused = true;
        require_ok(b8_call_gdn_scan(&c), "gdn scan+out b16 fused");
        float *go = download(c.t[0], (uint64_t)T * V), *gst = download(st[T - 1u], st_n);
        check_exact_f32("gdn_scan_out_rows T=16 out", go, ro, (uint64_t)T * V);
        check_exact_f32("gdn_scan_out_rows T=16 state", gst, rst, st_n);
        if (bench) {
            c.fused = false;
            const double us_old = b8_bench_us(b8_call_gdn_scan, &c, 2u, 15u);
            c.fused = true;
            const double us_new = b8_bench_us(b8_call_gdn_scan, &c, 2u, 15u);
            printf("  [b16-ab] gdn_scan+out T=16: unfused %.2f us -> fused %.2f us (%.2fx, 0-ULP)\n",
                   us_old, us_new, us_old / us_new);
        }
        free(gst); free(go); free(rst); free(ro);
        for (uint32_t r = 0; r < T; r++) ds4_gpu_tensor_free(st[r]);
        ds4_gpu_tensor_free(h_dummy);
        for (int i = 0; i < 6; i++) ds4_gpu_tensor_free(c.t[i]);
        free(st0); free(z); free(gb); free(ga); free(qkv);
        a->used = mark;
    }

    {
        const uint64_t mark = a->used;
        const uint32_t T = 16u, E = 2560u, NE = 512u, k = 10u, hc = 4u;
        const uint64_t dim = (uint64_t)E * hc;
        double *sh = NULL;
        const uint64_t gate_off = arena_f32(a, E, &sh, -0.05f, 0.05f); free(sh);
        float *lg = rand_vec((uint64_t)T * NE, 3.0f), *x = rand_vec((uint64_t)T * E, 1.0f);
        b8_opt_ctx c = { .a = a, .off = { gate_off }, .T = T };
        c.t[0] = ds4_gpu_tensor_alloc((uint64_t)T * k * 4u);
        c.t[1] = upload(NULL, (uint64_t)T * k);
        c.t[2] = upload(lg, (uint64_t)T * NE);
        c.t[3] = upload(x, (uint64_t)T * E);
        c.t[4] = upload(NULL, T);
        require_ok(setenv("DS4_QWEN4_ROUTER_TOPK_FAST", "0", 1) == 0 && b8_call_router(&c), "router b16 old");
        int32_t *rsel = malloc((size_t)T * k * 4u), *gsel = malloc((size_t)T * k * 4u);
        require_ok(ds4_gpu_tensor_read(c.t[0], 0, rsel, (uint64_t)T * k * 4u), "router b16 old sel");
        float *rw = download(c.t[1], (uint64_t)T * k);
        require_ok(setenv("DS4_QWEN4_ROUTER_TOPK_FAST", "1", 1) == 0 && b8_call_router(&c), "router b16 fast");
        require_ok(ds4_gpu_tensor_read(c.t[0], 0, gsel, (uint64_t)T * k * 4u), "router b16 fast sel");
        float *gw = download(c.t[1], (uint64_t)T * k);
        require_ok(memcmp(rsel, gsel, (size_t)T * k * 4u) == 0, "router_topk_fast T=16 selected exact");
        double dw = 0.0;
        for (uint32_t i = 0; i < T * k; i++) { const double d = fabs((double)gw[i] - (double)rw[i]); if (d > dw) dw = d; }
        require_ok(dw <= 2e-6, "router_topk_fast T=16 weights tolerance");
        if (bench) {
            require_ok(setenv("DS4_QWEN4_ROUTER_TOPK_FAST", "0", 1) == 0, "router b16 bench old");
            const double us_old = b8_bench_us(b8_call_router, &c, 4u, 60u);
            require_ok(setenv("DS4_QWEN4_ROUTER_TOPK_FAST", "1", 1) == 0, "router b16 bench new");
            const double us_new = b8_bench_us(b8_call_router, &c, 4u, 60u);
            printf("  [b16-ab] router_topk T=16 (512->10): legacy %.2f us -> fast %.2f us (%.2fx, dw=%.2e)\n",
                   us_old, us_new, us_old / us_new, dw);
        }
        unsetenv("DS4_QWEN4_ROUTER_TOPK_FAST");
        free(gw); free(rw); free(gsel); free(rsel); free(x); free(lg);
        for (int i = 0; i < 5; i++) ds4_gpu_tensor_free(c.t[i]);
        if (bench) {
            b8_opt_ctx pc = { .a = a, .T = T };
            pc.off[0] = arena_f32(a, dim, &sh, 0.5f, 1.5f); free(sh);
            pc.off[1] = arena_f32(a, dim, &sh, 0.5f, 1.5f); free(sh);
            pc.off[2] = arena_f32(a, dim, &sh, 0.5f, 1.5f); free(sh);
            float *R = rand_vec((uint64_t)T * dim, 1.0f), *K = rand_vec((uint64_t)T * dim, 1.0f), *V = rand_vec((uint64_t)T * E, 1.0f);
            pc.t[0] = upload(NULL, (uint64_t)T * dim);
            pc.t[1] = upload(NULL, (uint64_t)T * dim);
            pc.t[2] = upload(R, (uint64_t)T * dim);
            pc.t[3] = upload(K, (uint64_t)T * dim);
            pc.t[4] = upload(V, (uint64_t)T * E);
            const double us = b8_bench_us(b8_call_ple_gate, &pc, 4u, 40u);
            printf("  [b16-ab] ple_gate T=16 (64-TG reg-cached): %.2f us\n", us);
            for (int i = 0; i < 5; i++) ds4_gpu_tensor_free(pc.t[i]);
            free(V); free(K); free(R);
        }
        a->used = mark;
    }
}
#endif

#ifdef __APPLE__
static void test_wave3_qwen4_kernels(arena_t *a) {
    const uint64_t used = a->used;
    static const uint32_t shapes[2][2] = { { 10240u, 320u }, { 68u, 9u } };
    for (size_t s = 0; s < 2; s++) {
        const uint32_t K = shapes[s][0], W = shapes[s][1];
        double *shadow = NULL;
        const uint64_t w_off = arena_f16(a, (uint64_t)W * K, &shadow, 0.25f);
        free(shadow);
        for (uint32_t T = 1u; T <= 9u; T++) {
            const uint64_t xn_n = (uint64_t)(T + 1u) * K, out_n = (uint64_t)(T + 1u) * W;
            float *x = rand_vec(xn_n, 1.0f);
            guard_tail(x, (uint64_t)T * K, xn_n, input_guard);
            float *pout = poison_vec(out_n), *want = poison_vec(out_n);
            for (uint32_t t = 0; t < T; t++) {
                ds4_gpu_tensor *ox = upload(x + (uint64_t)t * K, K);
                ds4_gpu_tensor *oo = upload(pout, W);
                require_ok(ds4_gpu_matmul_f16_tensor(oo, a->base, a->size, w_off, K, W, ox, 1) &&
                           ds4_gpu_tensor_read(oo, 0, want + (uint64_t)t * W, (uint64_t)W * sizeof(float)),
                           "wave3 hc_down ref 1-row");
                ds4_gpu_tensor_free(oo);
                ds4_gpu_tensor_free(ox);
            }
            ds4_gpu_tensor *gx = upload(x, xn_n), *go = upload(pout, out_n);
            require_ok(ds4_gpu_qwen4_hc_down_f16_tensor(go, W, a->base, a->size, w_off, K, W, gx, T),
                       "wave3 hc_down_f16_nr4");
            char label[128];
            snprintf(label, sizeof(label), "hc_down_f16_nr4 %ux%u T=%u == 1-row bit for bit", K, W, T);
            check_bits(label, go, want, out_n);
            ds4_gpu_tensor_free(go);
            ds4_gpu_tensor_free(gx);
            free(want);
            free(pout);
            free(x);
        }
        a->used = used;
    }
    {
        double *shadow = NULL;
        const uint64_t w_off = arena_f16(a, 72u * 7u, &shadow, 0.25f);
        free(shadow);
        float *x = rand_vec(4u * 68u, 1.0f), *pout = poison_vec(4u * 7u);
        ds4_gpu_tensor *gx = upload(x, 4u * 68u), *go = upload(pout, 4u * 7u);
        require_ok(!ds4_gpu_qwen4_hc_down_f16_tensor(go, 7u, a->base, a->size, w_off, 67u, 7u, gx, 3u) &&
                   !ds4_gpu_qwen4_hc_down_f16_tensor(go, 7u, a->base, a->size, w_off, 28u, 7u, gx, 3u) &&
                   !ds4_gpu_qwen4_hc_down_f16_tensor(go, 7u, a->base, a->size, w_off + 2u, 68u, 7u, gx, 3u),
                   "wave3 hc_down_f16_nr4 rejects unaligned or <32 in_dim or unaligned weight offset cleanly");
        check_bits("hc_down_f16_nr4 fallback leaves output untouched", go, pout, 4u * 7u);
        ds4_gpu_tensor_free(go);
        ds4_gpu_tensor_free(gx);
        free(pout);
        free(x);
        a->used = used;
    }

    {
        const uint32_t E = 2560u, hc = 4u, rank = 320u;
        double *shadow = NULL;
        const uint64_t up_off = arena_f16(a, (uint64_t)hc * E * rank, &shadow, 0.25f);
        free(shadow);
        require_ok(setenv("DS4_QWEN4_HC_QUAD", "1", 1) == 0, "wave3 hc_gate_mix quad on");
        static const uint32_t t_cases[] = { 1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 15u, 16u };
        for (size_t ci = 0; ci < sizeof(t_cases) / sizeof(t_cases[0]); ci++) {
            const uint32_t T = t_cases[ci];
            const uint64_t xn_n = (uint64_t)(T + 1u) * hc * E, lo_n = (uint64_t)(T + 1u) * rank;
            const uint64_t out_n = (uint64_t)(T + 1u) * E;
            float *xn = rand_vec(xn_n, 1.0f), *lo = rand_vec(lo_n, 4.0f);
            guard_tail(xn, (uint64_t)T * hc * E, xn_n, input_guard);
            guard_tail(lo, (uint64_t)T * rank, lo_n, input_guard);
            float *pout = poison_vec(out_n);
            ds4_gpu_tensor *gx = upload(xn, xn_n), *gl = upload(lo, lo_n);
            ds4_gpu_tensor *gref = upload(pout, out_n), *ggot = upload(pout, out_n);
            require_ok(setenv("DS4_METAL_DISABLE_QWEN4_HC_MIX_NR4", "1", 1) == 0, "disable nr4");
            require_ok(ds4_gpu_qwen4_hc_gate_mix_tensor(gref, gx, gl, a->base, a->size, up_off, 1u, T, E, hc, rank),
                       "wave3 hc_gate_mix legacy vec4");
            float *want = download(gref, out_n);
            unsetenv("DS4_METAL_DISABLE_QWEN4_HC_MIX_NR4");
            require_ok(setenv("DS4_QWEN4_HC_MIX_NR4", "1", 1) == 0, "force nr4");
            require_ok(ds4_gpu_qwen4_hc_gate_mix_tensor(ggot, gx, gl, a->base, a->size, up_off, 1u, T, E, hc, rank),
                       "wave3 hc_gate_mix nr4");
            unsetenv("DS4_QWEN4_HC_MIX_NR4");
            char label[128];
            snprintf(label, sizeof(label), "hc_gate_mix_vec4_nr T=%u == legacy vec4 bit for bit", T);
            check_bits(label, ggot, want, out_n);
            free(want);
            ds4_gpu_tensor_free(ggot);
            ds4_gpu_tensor_free(gref);
            ds4_gpu_tensor_free(gl);
            ds4_gpu_tensor_free(gx);
            free(pout);
            free(lo);
            free(xn);
        }
        unsetenv("DS4_QWEN4_HC_QUAD");
        a->used = used;
    }

    if (ds4_gpu_core_head_mm_rows_available(8u, 64u, 64u, 64u)) {
        const uint32_t K = 2560u, F = 640u;
        double *sh_g = NULL, *sh_u = NULL;
        const uint64_t g_off = arena_q8_0(a, F, K, &sh_g, 0.08f);
        const uint64_t u_off = arena_q8_0(a, F, K, &sh_u, 0.08f);
        free(sh_g);
        free(sh_u);
        static const uint32_t nax_t[] = { 17u, 32u, 33u, 64u, 128u, 256u, 257u };
        for (size_t ci = 0; ci < sizeof(nax_t) / sizeof(nax_t[0]); ci++) {
            const uint32_t T = nax_t[ci];
            const uint64_t xn_n = (uint64_t)(T + 1u) * K, out_n = (uint64_t)(T + 1u) * F;
            float *x = rand_vec(xn_n, 1.0f);
            guard_tail(x, (uint64_t)T * K, xn_n, input_guard);
            uint16_t *xh = malloc(xn_n * sizeof(uint16_t));
            for (uint64_t i = 0; i < xn_n; i++) {
                const _Float16 hv = (_Float16)x[i];
                memcpy(&xh[i], &hv, sizeof(uint16_t));
            }
            float *pout = poison_vec(out_n);
            ds4_gpu_tensor *gx = upload(x, xn_n);
            ds4_gpu_tensor *gxh = ds4_gpu_tensor_alloc(xn_n * sizeof(uint16_t));
            require_ok(gxh && ds4_gpu_tensor_write(gxh, 0, xh, xn_n * sizeof(uint16_t)), "upload gxh");
            ds4_gpu_tensor *ggate = upload(pout, out_n), *gup = upload(pout, out_n), *gref = upload(pout, out_n);
            require_ok(ds4_gpu_qwen4_matmul_q8_0_tensor(ggate, a->base, a->size, g_off, K, F, gx, T) &&
                       ds4_gpu_qwen4_matmul_q8_0_tensor(gup, a->base, a->size, u_off, K, F, gx, T) &&
                       ds4_gpu_swiglu_tensor(gref, ggate, gup, T * F, 0.0f, 1.0f),
                       "wave3 shared_mid ref");
            float *ref_f = download(gref, out_n);
            double *ref_d = malloc((uint64_t)T * F * sizeof(double));
            for (uint64_t i = 0; i < (uint64_t)T * F; i++) ref_d[i] = ref_f[i];
            for (int ext = 0; ext < 2; ext++) {
                ds4_gpu_tensor *gmid = upload(pout, out_n);
                ds4_gpu_tensor *gmid_h = upload(pout, out_n);
                if (ext) require_ok(ds4_gpu_core_mm_rows_have_half(gx, gxh, (uint64_t)T * K), "rows_have_half");
                else ds4_gpu_core_mm_same_input(0);
                require_ok(ds4_gpu_qwen4_shared_mid_q8_0_tensor(gmid, gmid_h, gx, a->base, a->size, g_off, u_off,
                                                                T, K, F),
                           "wave3 shared_mid_q8_0_nax");
                ds4_gpu_core_mm_same_input(0);
                float *got_f = download(gmid, out_n);
                char label[128];
                snprintf(label, sizeof(label), "shared_mid_q8_0_nax T=%u ext=%d", T, ext);
                check_close(label, got_f, ref_d, (uint64_t)T * F, 3e-3);
                require_ok(memcmp(got_f + (uint64_t)T * F, pout + (uint64_t)T * F, F * sizeof(float)) == 0,
                           "shared_mid_q8_0_nax F32 tail untouched");
                uint16_t *got_h = malloc((uint64_t)T * F * sizeof(uint16_t));
                require_ok(ds4_gpu_tensor_read(gmid_h, 0, got_h, (uint64_t)T * F * sizeof(uint16_t)),
                           "read gmid_h");
                for (uint64_t i = 0; i < (uint64_t)T * F; i++) {
                    const _Float16 want_hv = (_Float16)got_f[i];
                    uint16_t want_hu = 0;
                    memcpy(&want_hu, &want_hv, sizeof(uint16_t));
                    require_ok(got_h[i] == want_hu, "shared_mid_q8_0_nax F16 matches half(F32)");
                }
                uint8_t *tail_h = malloc(F * sizeof(uint16_t));
                require_ok(ds4_gpu_tensor_read(gmid_h, (uint64_t)T * F * sizeof(uint16_t), tail_h, F * sizeof(uint16_t)),
                           "read gmid_h tail");
                require_ok(memcmp(tail_h, (const uint8_t *)pout + (uint64_t)T * F * sizeof(uint16_t),
                                  F * sizeof(uint16_t)) == 0,
                           "shared_mid_q8_0_nax F16 tail untouched");
                free(tail_h);
                free(got_h);
                free(got_f);
                ds4_gpu_tensor_free(gmid_h);
                ds4_gpu_tensor_free(gmid);
            }
            free(ref_d);
            free(ref_f);
            ds4_gpu_tensor_free(gref);
            ds4_gpu_tensor_free(gup);
            ds4_gpu_tensor_free(ggate);
            ds4_gpu_tensor_free(gxh);
            ds4_gpu_tensor_free(gx);
            free(pout);
            free(xh);
            free(x);
        }
        a->used = used;
    }
}

static void test_wave10_qwen4_roofline(arena_t *a) {
    const uint64_t saved_used = a->used;
    a->used = 0;

    require_ok(setenv("DS4_QWEN4_W10", "0", 1) == 0, "w10 disable switch");
    const int legacy_nr4 = ds4_gpu_qwen4_prefer_nr4_hc();
    const bool is_ultra = (legacy_nr4 == 0);
    require_ok(ds4_gpu_qwen4_hc_down_prefer_nr4(1u) == (is_ultra ? 0 : 1) &&
               ds4_gpu_qwen4_moe_prefer_tiled(2u) == 0 &&
               ds4_gpu_qwen4_moe_prefer_tiled(3u) == 0 &&
               ds4_gpu_qwen4_moe_prefer_tiled(4u) == 1,
               "DS4_QWEN4_W10=0 restores legacy HC and MoE policy");
    require_ok(unsetenv("DS4_QWEN4_W10") == 0, "w10 restore default");
    require_ok(ds4_gpu_qwen4_prefer_nr4_hc() == 0 &&
               ds4_gpu_qwen4_hc_down_prefer_nr4(1u) == 1 &&
               ds4_gpu_qwen4_hc_down_prefer_nr4(2u) == 1 &&
               ds4_gpu_qwen4_hc_down_prefer_nr4(3u) == 0 &&
               ds4_gpu_qwen4_moe_prefer_tiled(2u) == 1 &&
               ds4_gpu_qwen4_moe_prefer_tiled(3u) == (is_ultra ? 0 : 1) &&
               ds4_gpu_qwen4_moe_prefer_tiled(4u) == 1,
               "DS4_QWEN4_W10=1 selects cold-DRAM winning HC and MoE tiers");
    const double peak_bw = is_ultra ? 1228.8 : 614.4;
    const double peak_tf = is_ultra ? 121.2 : 63.9;
    printf("wave 10 qwen4 roofline (%s, peak BW %.1f GB/s, NAX peak %.1f TF)\n",
           is_ultra ? "80-core Ultra" : "40-core Max", peak_bw, peak_tf);

    {
        const uint32_t E = 2560u, hc = 4u, K = E * hc, rank = 320u, N_PAIRS = 32u;
        const uint64_t pair_elems = (uint64_t)K * rank;
        double *sh_tile = NULL;
        const uint64_t tile_elems = 65536u;
        const uint64_t tile_off = arena_f16(a, tile_elems, &sh_tile, 0.08f);
        free(sh_tile);
        uint16_t tile_copy[65536];
        memcpy(tile_copy, a->base + tile_off, sizeof(tile_copy));
        a->used = 0;

        uint64_t down_off[32], up_off[32];
        for (uint32_t p = 0; p < N_PAIRS; p++) {
            down_off[p] = arena_alloc(a, pair_elems * sizeof(uint16_t));
            up_off[p] = arena_alloc(a, pair_elems * sizeof(uint16_t));
            uint16_t *dw = (uint16_t *)(a->base + down_off[p]);
            uint16_t *uw = (uint16_t *)(a->base + up_off[p]);
            for (uint64_t off = 0; off < pair_elems; off += 32768u) {
                const uint32_t d_rot = (uint32_t)((p * 997u + (off >> 15) * 131u) & 32767u);
                const uint32_t u_rot = (uint32_t)((p * 1777u + (off >> 15) * 257u) & 32767u);
                memcpy(dw + off, tile_copy + d_rot, 32768u * sizeof(uint16_t));
                memcpy(uw + off, tile_copy + u_rot, 32768u * sizeof(uint16_t));
            }
        }

        {
            float *wx = rand_vec(4u * K, 1.0f), *wlo = rand_vec(4u * rank, 1.0f), *wo = poison_vec(4u * E);
            ds4_gpu_tensor *gx = upload(wx, 4u * K), *glo = upload(wlo, 4u * rank), *go = upload(wo, 4u * E);
            const double wt0 = bench_now();
            while ((bench_now() - wt0) < 0.160) {
                require_ok(ds4_gpu_begin_commands(), "w10 warmup begin");
                for (uint32_t p = 0; p < N_PAIRS; p++) {
                    require_ok(ds4_gpu_qwen4_hc_down_f16_tensor(glo, rank, a->base, a->size, down_off[p], K, rank, gx, 4u) &&
                               ds4_gpu_qwen4_hc_gate_mix_tensor(go, gx, glo, a->base, a->size, up_off[p], 1u, 4u, E, hc, rank),
                               "w10 warmup hc");
                }
                require_ok(ds4_gpu_end_commands(), "w10 warmup end");
            }
            ds4_gpu_tensor_free(go);
            ds4_gpu_tensor_free(glo);
            ds4_gpu_tensor_free(gx);
            free(wo);
            free(wlo);
            free(wx);
        }

        for (uint32_t T = 1u; T <= 4u; T++) {
            float *xn = rand_vec((uint64_t)(T + 1u) * K, 1.0f);
            float *p_lo = poison_vec((uint64_t)(T + 1u) * rank);
            float *p_out = poison_vec((uint64_t)(T + 1u) * E);
            ds4_gpu_tensor *gx = upload(xn, (uint64_t)(T + 1u) * K);
            ds4_gpu_tensor *glo_ref = upload(p_lo, (uint64_t)(T + 1u) * rank);
            ds4_gpu_tensor *glo_w10 = upload(p_lo, (uint64_t)(T + 1u) * rank);
            ds4_gpu_tensor *gout_ref = upload(p_out, (uint64_t)(T + 1u) * E);
            ds4_gpu_tensor *gout_w10 = upload(p_out, (uint64_t)(T + 1u) * E);

            require_ok(setenv("DS4_QWEN4_W10", "0", 1) == 0 &&
                       setenv("DS4_METAL_DISABLE_QWEN4_HC_MIX_NR4", "1", 1) == 0, "w10 hc legacy env");
            if (T >= 3u) {
                require_ok(ds4_gpu_matmul_f16_rows_exact_nr0_tensor(glo_ref, rank, a->base, a->size, down_off[0],
                                                                    K, rank, gx, T, 2u),
                           "w10 hc_down legacy rows_exact nr2");
            } else {
                require_ok(ds4_gpu_matmul_f16_tensor(glo_ref, a->base, a->size, down_off[0], K, rank, gx, T),
                           "w10 hc_down legacy matmul_f16");
            }
            require_ok(ds4_gpu_qwen4_hc_gate_mix_tensor(gout_ref, gx, glo_ref, a->base, a->size, up_off[0],
                                                        1u, T, E, hc, rank),
                       "w10 hc_gate_mix legacy");
            float *want_lo = download(glo_ref, (uint64_t)(T + 1u) * rank);
            float *want_out = download(gout_ref, (uint64_t)(T + 1u) * E);

            unsetenv("DS4_METAL_DISABLE_QWEN4_HC_MIX_NR4");
            unsetenv("DS4_QWEN4_W10");
            require_ok(setenv("DS4_QWEN4_HC_MIX_NR4", "1", 1) == 0, "w10 force hc_mix nr4 for parity");
            require_ok(ds4_gpu_qwen4_hc_down_f16_tensor(glo_w10, rank, a->base, a->size, down_off[0], K, rank, gx, T),
                       "w10 hc_down nr4");
            require_ok(ds4_gpu_qwen4_hc_gate_mix_tensor(gout_w10, gx, glo_w10, a->base, a->size, up_off[0],
                                                        1u, T, E, hc, rank),
                       "w10 hc_gate_mix nr4");
            unsetenv("DS4_QWEN4_HC_MIX_NR4");
            char lbl[128];
            snprintf(lbl, sizeof(lbl), "W10 hc_down NR4 T=%u 0-ULP == legacy", T);
            check_bits(lbl, glo_w10, want_lo, (uint64_t)(T + 1u) * rank);
            snprintf(lbl, sizeof(lbl), "W10 hc_gate_mix NR4 T=%u 0-ULP == legacy", T);
            check_bits(lbl, gout_w10, want_out, (uint64_t)(T + 1u) * E);

            const uint32_t calls = 64u;
            double down_s[2][7], mix_s[2][7], pair_s[2][7];
            for (uint32_t rep = 0; rep < 7u; rep++) {
                for (uint32_t ord = 0; ord < 2u; ord++) {
                    const uint32_t m = (rep + ord) & 1u;
                    if (m == 0u) {
                        setenv("DS4_QWEN4_W10", "0", 1);
                        setenv("DS4_METAL_DISABLE_QWEN4_HC_MIX_NR4", "1", 1);
                        unsetenv("DS4_QWEN4_HC_MIX_NR4");
                    } else {
                        unsetenv("DS4_METAL_DISABLE_QWEN4_HC_MIX_NR4");
                        unsetenv("DS4_QWEN4_W10");
                        setenv("DS4_QWEN4_HC_MIX_NR4", "1", 1);
                    }
                    double t0 = bench_now();
                    require_ok(ds4_gpu_begin_commands(), "hc down bench begin");
                    for (uint32_t i = 0; i < calls; i++) {
                        const uint32_t p = i & (N_PAIRS - 1u);
                        if (m == 0u) {
                            if (T >= 3u) {
                                require_ok(ds4_gpu_matmul_f16_rows_exact_nr0_tensor(glo_ref, rank, a->base, a->size,
                                           down_off[p], K, rank, gx, T, 2u), "hc down leg");
                            } else {
                                require_ok(ds4_gpu_matmul_f16_tensor(glo_ref, a->base, a->size, down_off[p],
                                           K, rank, gx, T), "hc down leg12");
                            }
                        } else {
                            require_ok(ds4_gpu_qwen4_hc_down_f16_tensor(glo_w10, rank, a->base, a->size,
                                       down_off[p], K, rank, gx, T), "hc down w10");
                        }
                    }
                    require_ok(ds4_gpu_end_commands(), "hc down bench end");
                    down_s[m][rep] = 1e6 * (bench_now() - t0) / calls;

                    t0 = bench_now();
                    require_ok(ds4_gpu_begin_commands(), "hc mix bench begin");
                    for (uint32_t i = 0; i < calls; i++) {
                        const uint32_t p = i & (N_PAIRS - 1u);
                        require_ok(ds4_gpu_qwen4_hc_gate_mix_tensor(m ? gout_w10 : gout_ref, gx, glo_w10,
                                   a->base, a->size, up_off[p], 1u, T, E, hc, rank), "hc mix bench");
                    }
                    require_ok(ds4_gpu_end_commands(), "hc mix bench end");
                    mix_s[m][rep] = 1e6 * (bench_now() - t0) / calls;

                    t0 = bench_now();
                    require_ok(ds4_gpu_begin_commands(), "hc pair bench begin");
                    for (uint32_t i = 0; i < calls; i++) {
                        const uint32_t p = i & (N_PAIRS - 1u);
                        if (m == 0u) {
                            if (T >= 3u) {
                                require_ok(ds4_gpu_matmul_f16_rows_exact_nr0_tensor(glo_ref, rank, a->base, a->size,
                                           down_off[p], K, rank, gx, T, 2u), "hc down pair leg");
                            } else {
                                require_ok(ds4_gpu_matmul_f16_tensor(glo_ref, a->base, a->size, down_off[p],
                                           K, rank, gx, T), "hc down pair leg12");
                            }
                            require_ok(ds4_gpu_qwen4_hc_gate_mix_tensor(gout_ref, gx, glo_ref, a->base, a->size,
                                       up_off[p], 1u, T, E, hc, rank), "hc mix pair leg");
                        } else {
                            require_ok(ds4_gpu_qwen4_hc_down_f16_tensor(glo_w10, rank, a->base, a->size,
                                       down_off[p], K, rank, gx, T) &&
                                       ds4_gpu_qwen4_hc_gate_mix_tensor(gout_w10, gx, glo_w10, a->base, a->size,
                                       up_off[p], 1u, T, E, hc, rank), "hc pair w10");
                        }
                    }
                    require_ok(ds4_gpu_end_commands(), "hc pair bench end");
                    pair_s[m][rep] = 1e6 * (bench_now() - t0) / calls;
                }
            }
            unsetenv("DS4_QWEN4_HC_MIX_NR4");
            unsetenv("DS4_METAL_DISABLE_QWEN4_HC_MIX_NR4");
            unsetenv("DS4_QWEN4_W10");
            const double w_down_bytes = (double)pair_elems * 2.0 + (double)T * (K + rank) * 4.0;
            const double w_mix_bytes = (double)pair_elems * 2.0 + (double)T * (K + rank + E) * 4.0;
            const double w_pair_bytes = (double)pair_elems * 4.0 + (double)T * (2.0 * K + E) * 4.0;
            const double d_leg = hc_norm_median7(down_s[0]), d_w10 = hc_norm_median7(down_s[1]);
            const double m_leg = hc_norm_median7(mix_s[0]), m_w10 = hc_norm_median7(mix_s[1]);
            const double p_leg = hc_norm_median7(pair_s[0]), p_w10 = hc_norm_median7(pair_s[1]);
            printf("  W10 HC cold-DRAM T=%u: down leg=%.2f us (%.1f GB/s, %.1f%%) nr4=%.2f us (%.1f GB/s, %.1f%%) | "
                   "mix leg=%.2f us (%.1f GB/s, %.1f%%) nr4=%.2f us (%.1f GB/s, %.1f%%) | "
                   "pair leg=%.2f us (%.1f GB/s, %.1f%%) nr4=%.2f us (%.1f GB/s, %.1f%%)\n",
                   T,
                   d_leg, (w_down_bytes / (d_leg * 1e3)), 100.0 * (w_down_bytes / (d_leg * 1e3)) / peak_bw,
                   d_w10, (w_down_bytes / (d_w10 * 1e3)), 100.0 * (w_down_bytes / (d_w10 * 1e3)) / peak_bw,
                   m_leg, (w_mix_bytes / (m_leg * 1e3)), 100.0 * (w_mix_bytes / (m_leg * 1e3)) / peak_bw,
                   m_w10, (w_mix_bytes / (m_w10 * 1e3)), 100.0 * (w_mix_bytes / (m_w10 * 1e3)) / peak_bw,
                   p_leg, (w_pair_bytes / (p_leg * 1e3)), 100.0 * (w_pair_bytes / (p_leg * 1e3)) / peak_bw,
                   p_w10, (w_pair_bytes / (p_w10 * 1e3)), 100.0 * (w_pair_bytes / (p_w10 * 1e3)) / peak_bw);

            free(want_out);
            free(want_lo);
            ds4_gpu_tensor_free(gout_w10);
            ds4_gpu_tensor_free(gout_ref);
            ds4_gpu_tensor_free(glo_w10);
            ds4_gpu_tensor_free(glo_ref);
            ds4_gpu_tensor_free(gx);
            free(p_out);
            free(p_lo);
            free(xn);
        }
        a->used = 0;
    }

    {
        const uint32_t NE = 256u, S = 10u, E = 2560u, F = 640u, hc = 4u, N_CALLS = 16u;
        const uint64_t q4k_exp_bytes = (uint64_t)F * (E / 256u) * 144u;
        const uint64_t mxfp4_exp_bytes = (uint64_t)E * (F / 32u) * 17u;
        const uint64_t q8_sh_gu_bytes = (uint64_t)F * (E / 32u) * 34u;
        const uint64_t q8_sh_dn_bytes = (uint64_t)E * (F / 32u) * 34u;

        double *sh = NULL;
        const uint64_t tmpl_q4k = arena_q4_K(a, F * 2u, E, &sh, 0.08f);
        free(sh);
        const uint64_t tmpl_mx = arena_mxfp4(a, E * 2u, F, &sh);
        free(sh);
        uint8_t *q4k_seed = malloc(q4k_exp_bytes * 2u);
        uint8_t *mx_seed = malloc(mxfp4_exp_bytes * 2u);
        require_ok(q4k_seed && mx_seed, "w10 moe seed alloc");
        memcpy(q4k_seed, a->base + tmpl_q4k, q4k_exp_bytes * 2u);
        memcpy(mx_seed, a->base + tmpl_mx, mxfp4_exp_bytes * 2u);
        a->used = 0;

        const uint64_t gate_off = arena_alloc(a, (uint64_t)NE * q4k_exp_bytes);
        const uint64_t up_off = arena_alloc(a, (uint64_t)NE * q4k_exp_bytes);
        const uint64_t down_off = arena_alloc(a, (uint64_t)NE * mxfp4_exp_bytes);
        uint64_t sg_off[16], su_off[16], sd_off[16];
        for (uint32_t c = 0; c < N_CALLS; c++) {
            sg_off[c] = arena_q8_0(a, F, E, &sh, 0.06f); free(sh);
            su_off[c] = arena_q8_0(a, F, E, &sh, 0.06f); free(sh);
            sd_off[c] = arena_q8_0(a, E, F, &sh, 0.06f); free(sh);
        }
        for (uint32_t ex = 0; ex < NE; ex++) {
            const uint64_t g_rot = ((uint64_t)((ex * 197u) % F)) * (E / 256u) * 144u;
            const uint64_t u_rot = ((uint64_t)((ex * 313u + 71u) % F)) * (E / 256u) * 144u;
            const uint64_t d_rot = ((uint64_t)((ex * 521u) % E)) * (F / 32u) * 17u;
            memcpy(a->base + gate_off + (uint64_t)ex * q4k_exp_bytes, q4k_seed + g_rot, q4k_exp_bytes);
            memcpy(a->base + up_off + (uint64_t)ex * q4k_exp_bytes, q4k_seed + u_rot, q4k_exp_bytes);
            memcpy(a->base + down_off + (uint64_t)ex * mxfp4_exp_bytes, mx_seed + d_rot, mxfp4_exp_bytes);
        }
        free(mx_seed);
        free(q4k_seed);

        for (uint32_t T = 2u; T <= 4u; T++) {
            ds4_gpu_tensor *gsel[16];
            uint64_t total_unique = 0;
            for (uint32_t c = 0; c < N_CALLS; c++) {
                int32_t sel[4 * 10];
                const uint32_t base_e = (c * 28u) % NE;
                uint32_t cursor = 0;
                uint8_t seen[256];
                memset(seen, 0, sizeof(seen));
                for (uint32_t t = 0; t < T; t++) {
                    if (t == 0u) {
                        for (uint32_t s = 0; s < S; s++) sel[s] = (int32_t)((base_e + cursor++) % NE);
                    } else {
                        const uint32_t keep = (t & 1u) ? 5u : 4u;
                        for (uint32_t s = 0; s < keep; s++) sel[t * S + s] = sel[(t - 1u) * S + s];
                        for (uint32_t s = keep; s < S; s++) sel[t * S + s] = (int32_t)((base_e + cursor++) % NE);
                    }
                    for (uint32_t s = 0; s < S; s++) seen[(uint32_t)sel[t * S + s]] = 1u;
                }
                for (uint32_t ex = 0; ex < NE; ex++) total_unique += seen[ex];
                gsel[c] = ds4_gpu_tensor_alloc((uint64_t)T * S * sizeof(int32_t));
                require_ok(gsel[c] && ds4_gpu_tensor_write(gsel[c], 0, sel, (uint64_t)T * S * sizeof(int32_t)),
                           "w10 upload sel");
            }
            const double avg_unique = (double)total_unique / (double)N_CALLS;
            const double active_weight_bytes =
                avg_unique * (double)(2u * q4k_exp_bytes + mxfp4_exp_bytes) +
                (double)(2u * q8_sh_gu_bytes + q8_sh_dn_bytes);

            const uint64_t mid_n = (uint64_t)(T + 1u) * (S + 1u) * F;
            const uint64_t part_n = (uint64_t)(T + 1u) * (S + 1u) * E;
            const uint64_t blk_n = (uint64_t)(T + 1u) * E;
            const uint64_t R_n = (uint64_t)(T + 1u) * hc * E;
            const uint64_t inj_n = (uint64_t)T * hc * DS4_QWEN4_HC_CHUNKS * hc;
            float *x_h = rand_vec((uint64_t)T * E, 1.0f);
            float *w_h = rand_vec((uint64_t)T * S, 0.2f);
            float *sg_h = rand_vec(T, 1.0f);
            float *inj_h = rand_vec(inj_n, 0.5f);
            float *R_init = rand_vec(R_n, 1.0f);
            float *p_mid = poison_vec(mid_n), *p_blk = poison_vec(blk_n);
            for (uint64_t i = 0; i < (uint64_t)T * S; i++) w_h[i] = 0.05f + 0.1f * fabsf(w_h[i]);

            ds4_gpu_tensor *gx = upload(x_h, (uint64_t)T * E);
            ds4_gpu_tensor *gw = upload(w_h, (uint64_t)T * S);
            ds4_gpu_tensor *gsg = upload(sg_h, T);
            ds4_gpu_tensor *ginj = upload(inj_h, inj_n);
            ds4_gpu_tensor *gmid_ref = upload(p_mid, mid_n), *gmid_til = upload(p_mid, mid_n);
            ds4_gpu_tensor *gpart_ref = upload(NULL, part_n), *gpart_til = upload(NULL, part_n);
            ds4_gpu_tensor *gblk_ref = upload(p_blk, blk_n), *gblk_til = upload(p_blk, blk_n);
            ds4_gpu_tensor *gR_ref = upload(R_init, R_n), *gR_til = upload(R_init, R_n);

            const uint32_t dr_nr = is_ultra ? 2u : 1u;
            require_ok(ds4_gpu_core_moe_mv_mid_direct_rows_tensor(
                           gmid_ref, gx, gsel[0], a->base, a->size, gate_off, up_off, 12u, NE, T, S, E, F,
                           sg_off[0], su_off[0], 8u, dr_nr) &&
                       ds4_gpu_core_moe_mv_down_reduce_tensor(
                           gpart_ref, gblk_ref, gR_ref, gmid_ref, gsel[0], gw, gsg, ginj, a->base, a->size,
                           down_off, 39u, NE, T, S, F, E, sd_off[0], 8u, hc),
                       "w10 moe direct_rows+down_reduce parity ref");
            require_ok(ds4_gpu_core_moe_mv_tiles_plan_tensor(gsel[0], NE, T, S, 12u, 39u, F, E, 0u, NE) &&
                       ds4_gpu_core_moe_mv_mid_tiled_tensor(
                           gmid_til, gx, a->base, a->size, gate_off, up_off, 12u, NE, T, S, E, F, 0.0f,
                           sg_off[0], su_off[0], 8u) &&
                       ds4_gpu_core_moe_mv_down_tiled_tensor(
                           gpart_til, gmid_til, a->base, a->size, down_off, 39u, NE, T, S, F, E, sd_off[0], 8u) &&
                       ds4_gpu_core_moe_reduce_tensor(
                           gblk_til, gpart_til, gw, gsg, NULL, gR_til, ginj, T, S, S + 1u, E, hc),
                       "w10 moe tiled+moe_reduce parity got");

            float *want_mid = download(gmid_ref, mid_n);
            float *want_blk = download(gblk_ref, blk_n);
            float *want_R = download(gR_ref, R_n);
            char lbl[128];
            snprintf(lbl, sizeof(lbl), "W10 MoE tiled mid T=%u 0-ULP == direct_rows", T);
            check_bits(lbl, gmid_til, want_mid, mid_n);
            snprintf(lbl, sizeof(lbl), "W10 MoE tiled blk T=%u 0-ULP == down_reduce", T);
            check_bits(lbl, gblk_til, want_blk, blk_n);
            snprintf(lbl, sizeof(lbl), "W10 MoE tiled R   T=%u 0-ULP == down_reduce", T);
            check_bits(lbl, gR_til, want_R, R_n);

            double moe_s[2][7];
            for (uint32_t rep = 0; rep < 7u; rep++) {
                for (uint32_t ord = 0; ord < 2u; ord++) {
                    const uint32_t m = (rep + ord) & 1u;
                    const double t0 = bench_now();
                    require_ok(ds4_gpu_begin_commands(), "w10 moe bench begin");
                    for (uint32_t c = 0; c < N_CALLS; c++) {
                        if (m == 0u) {
                            require_ok(ds4_gpu_core_moe_mv_mid_direct_rows_tensor(
                                           gmid_ref, gx, gsel[c], a->base, a->size, gate_off, up_off, 12u,
                                           NE, T, S, E, F, sg_off[c], su_off[c], 8u, dr_nr) &&
                                       ds4_gpu_core_moe_mv_down_reduce_tensor(
                                           gpart_ref, gblk_ref, gR_ref, gmid_ref, gsel[c], gw, gsg, ginj,
                                           a->base, a->size, down_off, 39u, NE, T, S, F, E, sd_off[c], 8u, hc),
                                       "w10 moe bench direct");
                        } else {
                            require_ok(ds4_gpu_core_moe_mv_tiles_plan_tensor(
                                           gsel[c], NE, T, S, 12u, 39u, F, E, 0u, NE) &&
                                       ds4_gpu_core_moe_mv_mid_tiled_tensor(
                                           gmid_til, gx, a->base, a->size, gate_off, up_off, 12u, NE, T, S, E, F,
                                           0.0f, sg_off[c], su_off[c], 8u) &&
                                       ds4_gpu_core_moe_mv_down_tiled_tensor(
                                           gpart_til, gmid_til, a->base, a->size, down_off, 39u, NE, T, S, F, E,
                                           sd_off[c], 8u) &&
                                       ds4_gpu_core_moe_reduce_tensor(
                                           gblk_til, gpart_til, gw, gsg, NULL, gR_til, ginj, T, S, S + 1u, E, hc),
                                       "w10 moe bench tiled");
                        }
                    }
                    require_ok(ds4_gpu_end_commands(), "w10 moe bench end");
                    moe_s[m][rep] = 1e6 * (bench_now() - t0) / N_CALLS;
                }
            }
            const double dir_us = hc_norm_median7(moe_s[0]), til_us = hc_norm_median7(moe_s[1]);
            const double dir_gbs = active_weight_bytes / (dir_us * 1e3);
            const double til_gbs = active_weight_bytes / (til_us * 1e3);
            printf("  W10 MoE cold-DRAM T=%u (uniq=%.1f exp, %.2f MB): direct_rows=%.1f us (%.1f GB/s, %.1f%%) "
                   "tiled=%.1f us (%.1f GB/s, %.1f%%) speedup=%+.1f%%\n",
                   T, avg_unique, active_weight_bytes / 1e6,
                   dir_us, dir_gbs, 100.0 * dir_gbs / peak_bw,
                   til_us, til_gbs, 100.0 * til_gbs / peak_bw,
                   100.0 * (dir_us / til_us - 1.0));

            free(want_R);
            free(want_blk);
            free(want_mid);
            for (uint32_t c = 0; c < N_CALLS; c++) ds4_gpu_tensor_free(gsel[c]);
            ds4_gpu_tensor_free(gR_til); ds4_gpu_tensor_free(gR_ref);
            ds4_gpu_tensor_free(gblk_til); ds4_gpu_tensor_free(gblk_ref);
            ds4_gpu_tensor_free(gpart_til); ds4_gpu_tensor_free(gpart_ref);
            ds4_gpu_tensor_free(gmid_til); ds4_gpu_tensor_free(gmid_ref);
            ds4_gpu_tensor_free(ginj); ds4_gpu_tensor_free(gsg);
            ds4_gpu_tensor_free(gw); ds4_gpu_tensor_free(gx);
            free(p_blk); free(p_mid); free(R_init); free(inj_h); free(sg_h); free(w_h); free(x_h);
        }
        a->used = 0;
    }

    {
        const uint32_t T = 2048u, E = 2560u, hc = 4u, dim = E * hc, out_rows = 48u;
        double *sh = NULL;
        const uint64_t gamma_off = arena_f32(a, dim, &sh, 0.5f, 1.5f); free(sh);
        const uint64_t inj_off = arena_f16(a, 4u * dim, &sh, 0.05f); free(sh);
        const uint64_t dm_w_f32 = arena_f32(a, (uint64_t)E * out_rows, &sh, -0.05f, 0.05f); free(sh);
        const uint64_t dm_w_f16 = arena_f16(a, (uint64_t)E * out_rows, &sh, 0.05f); free(sh);
        const uint64_t dm_w_q8 = arena_q8_0(a, out_rows, E, &sh, 0.05f); free(sh);

        float *R_f32 = rand_vec((uint64_t)T * dim, 1.0f);
        ds4_gpu_tensor *gR = upload(R_f32, (uint64_t)T * dim);
        ds4_gpu_tensor *gxn_ref = upload(NULL, (uint64_t)T * dim);
        ds4_gpu_tensor *gxn_w10 = upload(NULL, (uint64_t)T * dim);
        ds4_gpu_tensor *ginj_ref = upload(NULL, (uint64_t)T * hc * DS4_QWEN4_HC_CHUNKS * 4u);
        ds4_gpu_tensor *ginj_w10 = upload(NULL, (uint64_t)T * hc * DS4_QWEN4_HC_CHUNKS * 4u);

        require_ok(setenv("DS4_QWEN4_HC_NORM_REUSE", "0", 1) == 0, "hc_norm force base");
        require_ok(ds4_gpu_qwen4_hc_norm_tensor(gxn_ref, ginj_ref, gR, a->base, a->size, gamma_off, inj_off,
                                                1u, T, E, hc, 4u, 1e-6f, NULL), "hc_norm ref");
        unsetenv("DS4_QWEN4_HC_NORM_REUSE");
        unsetenv("DS4_QWEN4_W10");
        require_ok(ds4_gpu_qwen4_hc_norm_tensor(gxn_w10, ginj_w10, gR, a->base, a->size, gamma_off, inj_off,
                                                1u, T, E, hc, 4u, 1e-6f, NULL), "hc_norm w10");
        float *want_xn = download(gxn_ref, (uint64_t)T * dim);
        check_bits("W10 prefill hc_norm T=2048 0-ULP == baseline", gxn_w10, want_xn, (uint64_t)T * dim);
        free(want_xn);

        double hcn_s[2][7];
        for (uint32_t rep = 0; rep < 7u; rep++) {
            for (uint32_t ord = 0; ord < 2u; ord++) {
                const uint32_t m = (rep + ord) & 1u;
                if (m == 0u) setenv("DS4_QWEN4_W10", "0", 1);
                else unsetenv("DS4_QWEN4_W10");
                const double t0 = bench_now();
                require_ok(ds4_gpu_begin_commands(), "hcn bench begin");
                for (uint32_t i = 0; i < 16u; i++) {
                    require_ok(ds4_gpu_qwen4_hc_norm_tensor(m ? gxn_w10 : gxn_ref, m ? ginj_w10 : ginj_ref, gR,
                               a->base, a->size, gamma_off, inj_off, 1u, T, E, hc, 4u, 1e-6f, NULL), "hcn bench");
                }
                require_ok(ds4_gpu_end_commands(), "hcn bench end");
                hcn_s[m][rep] = 1e6 * (bench_now() - t0) / 16.0;
            }
        }
        unsetenv("DS4_QWEN4_W10");
        const double hcn_bytes = (double)T * dim * 8.0 + (double)(dim * 4u + 4u * dim * 2u);
        const double hcn_leg = hc_norm_median7(hcn_s[0]), hcn_w10 = hc_norm_median7(hcn_s[1]);
        printf("  W10 Prefill hc_norm T=2048: W10=0 %.1f us (%.1f GB/s, %.1f%%) -> W10=1 %.1f us (%.1f GB/s, %.1f%%)\n",
               hcn_leg, hcn_bytes / (hcn_leg * 1e3), 100.0 * (hcn_bytes / (hcn_leg * 1e3)) / peak_bw,
               hcn_w10, hcn_bytes / (hcn_w10 * 1e3), 100.0 * (hcn_bytes / (hcn_w10 * 1e3)) / peak_bw);

        float *x_dm = rand_vec((uint64_t)(T + 1u) * E, 1.0f);
        float *p_dm = poison_vec((uint64_t)(T + 1u) * out_rows);
        ds4_gpu_tensor *gxdm = upload(x_dm, (uint64_t)(T + 1u) * E);
        ds4_gpu_tensor *godm_ref = upload(p_dm, (uint64_t)(T + 1u) * out_rows);
        ds4_gpu_tensor *godm_w10 = upload(p_dm, (uint64_t)(T + 1u) * out_rows);
        const uint32_t dm_types[3] = { 0u, 1u, 8u };
        const uint64_t dm_offs[3] = { dm_w_f32, dm_w_f16, dm_w_q8 };
        const uint32_t dm_T_cases[2] = { 35u, 2048u };
        for (uint32_t ti = 0; ti < 3u; ti++) {
            for (uint32_t ci = 0; ci < 2u; ci++) {
                const uint32_t tc = dm_T_cases[ci];
                require_ok(ds4_gpu_tensor_write(godm_ref, 0, p_dm, (uint64_t)(tc + 1u) * out_rows * 4u) &&
                           ds4_gpu_tensor_write(godm_w10, 0, p_dm, (uint64_t)(tc + 1u) * out_rows * 4u),
                           "w10 dm reset");
                setenv("DS4_QWEN4_W10", "0", 1);
                require_ok(ds4_gpu_qwen4_dense_mm_tensor(godm_ref, gxdm, a->base, a->size, dm_offs[ti], dm_types[ti],
                                                         tc, E, out_rows), "w10 dm ref");
                unsetenv("DS4_QWEN4_W10");
                require_ok(ds4_gpu_qwen4_dense_mm_tensor(godm_w10, gxdm, a->base, a->size, dm_offs[ti], dm_types[ti],
                                                         tc, E, out_rows), "w10 dm w10");
                float *want_dm = download(godm_ref, (uint64_t)(tc + 1u) * out_rows);
                char lbl[128];
                snprintf(lbl, sizeof(lbl), "W10 dense_mm type=%u T=%u 0-ULP == W10=0", dm_types[ti], tc);
                check_bits(lbl, godm_w10, want_dm, (uint64_t)(tc + 1u) * out_rows);
                free(want_dm);
            }
        }

        double dm_s[2][7];
        for (uint32_t rep = 0; rep < 7u; rep++) {
            for (uint32_t ord = 0; ord < 2u; ord++) {
                const uint32_t m = (rep + ord) & 1u;
                if (m == 0u) setenv("DS4_QWEN4_W10", "0", 1);
                else unsetenv("DS4_QWEN4_W10");
                const double t0 = bench_now();
                require_ok(ds4_gpu_begin_commands(), "dm bench begin");
                for (uint32_t i = 0; i < 32u; i++) {
                    require_ok(ds4_gpu_qwen4_dense_mm_tensor(m ? godm_w10 : godm_ref, gxdm, a->base, a->size,
                               dm_w_f32, 0u, T, E, out_rows), "dm bench");
                }
                require_ok(ds4_gpu_end_commands(), "dm bench end");
                dm_s[m][rep] = 1e6 * (bench_now() - t0) / 32.0;
            }
        }
        unsetenv("DS4_QWEN4_W10");
        const double dm_bytes = (double)((uint64_t)T * E + (uint64_t)E * out_rows + (uint64_t)T * out_rows) * 4.0;
        const double dm_flops = 2.0 * (double)T * (double)E * (double)out_rows;
        const double dm_leg = hc_norm_median7(dm_s[0]), dm_w10 = hc_norm_median7(dm_s[1]);
        printf("  W10 Prefill dense_mm F32 2048x2560x48: W10=0 %.1f us (%.1f GB/s, %.2f TF) -> "
               "W10=1 %.1f us (%.1f GB/s, %.1f%% BW, %.2f TF) speedup=%.2fx\n",
               dm_leg, dm_bytes / (dm_leg * 1e3), dm_flops / (dm_leg * 1e6),
               dm_w10, dm_bytes / (dm_w10 * 1e3), 100.0 * (dm_bytes / (dm_w10 * 1e3)) / peak_bw,
               dm_flops / (dm_w10 * 1e6), dm_leg / dm_w10);

        ds4_gpu_tensor_free(godm_w10); ds4_gpu_tensor_free(godm_ref); ds4_gpu_tensor_free(gxdm);
        ds4_gpu_tensor_free(ginj_w10); ds4_gpu_tensor_free(ginj_ref);
        ds4_gpu_tensor_free(gxn_w10); ds4_gpu_tensor_free(gxn_ref); ds4_gpu_tensor_free(gR);
        free(p_dm); free(x_dm); free(R_f32);
    }

    a->used = saved_used;
}
#endif

int main(void) {
    arena_t arena;
    arena.size = (uint64_t)2048 << 20;
    arena.base = mmap(NULL, arena.size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    arena.used = 0;
    if (arena.base == MAP_FAILED) { perror("mmap"); return 1; }
    setenv("DS4_QWEN4_ATTN_SPLIT_KEYS", "8", 1);
    require_ok(ds4_gpu_init(), "GPU initialization");
    require_ok(ds4_gpu_set_model_map(arena.base, arena.size), "model map registration");

#ifndef __APPLE__
    if (getenv("DS4_TEST_QWEN4_ATTN_GROUPS")) { test_attn_groups(); return 0; }
    if (getenv("DS4_TEST_QWEN4_DENSE_ONLY")) {
        test_dense_mm_large(&arena, 1u);
        test_dense_mm_large(&arena, 8u);
        test_dense_mm(&arena, 10240, 1700, 32, 8u);
        test_dense_mm(&arena, 320, 10240, 40, 1u);
        test_dense_mm(&arena, 67, 97, 35, 1u);
        test_dense_mm(&arena, 96, 129, 35, 8u);
        return 0;
    }
    if (getenv("DS4_TEST_QWEN4_EXPERT_TILES")) {
        test_half_expert_tiles(&arena,33,16,10,64);
        test_half_expert_tiles(&arena,33,12,39,64);
        test_half_expert_tiles(&arena,2049,16,10,192);
        test_half_expert_tiles(&arena,2049,12,39,192);
        return 0;
    }
#endif
#ifdef __APPLE__
    if (getenv("DS4_TEST_QWEN4_W10_ONLY")) {
        test_wave10_qwen4_roofline(&arena);
        printf("all wave10 qwen4 roofline tests passed\n");
        return 0;
    }
#endif
    if (getenv("DS4_TEST_QWEN4_DECODE_FUSIONS")) { test_decode_fusions(&arena); return 0; }
#ifdef __APPLE__
    if (getenv("DS4_TEST_QWEN4_ROWS_FUSIONS")) { test_rows_fusions(&arena); return 0; }
    if (getenv("DS4_TEST_QWEN4_ONE_ROW_FUSIONS")) { check_down_reduce(&arena); check_gdn_one(&arena); return 0; }
    if (getenv("DS4_TEST_QWEN4_EXPERT_ROWS")) {
        routed_experts_rows(&arena);
        check_down_reduce(&arena);
        if (expert_rows_time_on()) time_expert_rows(&arena);
        printf("all qwen4 expert rows tests passed\n");
        return 0;
    }
#endif
#ifdef __APPLE__
    if (getenv("DS4_TEST_QWEN4_F16_ROWS_ONLY")) {
        test_f16_rows_layouts(&arena);
        printf("all qwen4 F16 rows layout tests passed\n");
        return 0;
    }
    if (getenv("DS4_TEST_QWEN4_DENSE_ROWS_ONLY")) {
        dense_rows_forms(&arena, true);
        printf("all qwen4 dense rows form tests passed\n");
        return 0;
    }
#endif
    if (getenv("DS4_TEST_QWEN4_MV_EXACT")) {
        test_moe_types(&arena, 8, 6, 2560, 640, 1, 16u, 10u);
        test_moe_types(&arena, 8, 6, 2560, 640, 2, 16u, 10u);
        test_moe_types(&arena, 8, 6, 256, 256, 9, 16u, 10u);
        test_moe_types(&arena, 8, 6, 256, 672, 3, 16u, 10u);
        test_moe_types(&arena, 8, 6, 2560, 768, 1, 16u, 16u);
        test_moe_types(&arena, 8, 6, 2560, 768, 3, 16u, 16u);
        test_moe_types(&arena, 8, 6, 2560, 640, 1, 12u, 39u);
        test_moe_types(&arena, 8, 6, 2560, 640, 2, 12u, 39u);
        test_moe_types(&arena, 8, 6, 256, 256, 9, 12u, 39u);
        test_moe_types(&arena, 8, 6, 256, 672, 3, 12u, 39u);
        printf("all Qwen MoE decode specialization tests passed\n");
        return 0;
    }
    if (getenv("DS4_TEST_QWEN4_IDX_PREFILTER_ONLY")) { test_idx_prefilter(); printf("all qwen4 indexer prefilter tests passed\n"); return 0; }
    const char *q4k_ordered_only = getenv("DS4_TEST_QWEN4_Q4K_ORDERED_ONLY");
    if (q4k_ordered_only && q4k_ordered_only[0] && strcmp(q4k_ordered_only, "0") != 0) {
        test_q4k_ordered_exact(&arena, 1, 640, true);
        test_q4k_ordered_exact(&arena, 2, 640, false);
        test_q4k_ordered_exact(&arena, 1, 641, false);
        test_q4k_ordered_exact(&arena, 2, 641, true);
        printf("all qwen4 ordered Q4K geometry tests passed\n");
        return 0;
    }
    const char *hc_norm_only = getenv("DS4_TEST_QWEN4_HC_NORM_REUSE_ONLY");
    if (hc_norm_only && hc_norm_only[0] && strcmp(hc_norm_only, "0") != 0) {
        test_hc_norm_reuse(&arena);
        printf("all qwen4 HC norm reuse tests passed\n");
        return 0;
    }
    const char *hc_norm_bench = getenv("DS4_TEST_QWEN4_HC_NORM_REUSE_BENCH");
    if (hc_norm_bench && hc_norm_bench[0] && strcmp(hc_norm_bench, "0") != 0) {
        bench_hc_norm_reuse(&arena);
        return 0;
    }
    if (getenv("DS4_TEST_QWEN4_GDN_OUT_HALF_ONLY")) {
        test_gdn_out_half(&arena);
        printf("all qwen4 gated norm half tests passed\n");
        return 0;
    }
    if (getenv("DS4_TEST_QWEN4_HC_QUAD_BENCH")) {
        bench_hc_quad(&arena);
        return 0;
    }
    if (getenv("QWEN4_BENCH")) {
        bench_dispatch(&arena);
        return 0;
    }
    routed_experts_rows(&arena);
#ifdef __APPLE__
    check_down_reduce(&arena);
    if (expert_rows_time_on()) time_expert_rows(&arena);
#endif
    printf("hyper-connections\n");
    test_decode_fusions(&arena);
    test_qwen4_argmax();
#ifdef __APPLE__
    test_rows_fusions(&arena);
#endif
    test_compact_topk_values();
    test_hc_pair_groups(&arena);
    test_mv_ext_groups(&arena);
    test_verify_window(&arena);
#ifdef __APPLE__
    test_f16_rows_layouts(&arena);
    dense_rows_forms(&arena, false);
    test_moe_grouped(&arena);
    test_moe_direct(&arena);
#endif
    test_hc_mix_prefetch(&arena);
    test_hc_mix_prefetch_q8(&arena);
    test_hc_mix_rows(&arena);
    test_hc_half_outputs(&arena, 40, false);
    test_hc_half_outputs(&arena, 40, true);
    test_hc_half_outputs(&arena, 300, false);
    test_hc_half_outputs(&arena, 300, true);
    {
        const uint32_t xn_half_T[] = { 9, 40, 64, 200, 2048 };
        for (size_t i = 0; i < sizeof(xn_half_T) / sizeof(xn_half_T[0]); i++) {
            test_hc_xn_half(&arena, xn_half_T[i], false);
            test_hc_xn_half(&arena, xn_half_T[i], true);
        }
    }
    test_gdn_out_half(&arena);
    test_hc(&arena, 2560, 320, 3, 1u);
    test_hc(&arena, 2560, 320, 2, 1u);
    test_hc(&arena, 2560, 320, 2, 0u);
    test_hc(&arena, 2560, 320, 1, 0u);
    test_hc(&arena, 2560, 320, 2, 8u);
    test_hc(&arena, 2560, 320, 1, 8u);
    test_hc(&arena, 64, 8, 5, 1u);
    test_hc(&arena, 64, 8, 2, 0u);
    test_hc(&arena, 64, 8, 1, 8u);
    test_hc(&arena, 64, 8, 3, 8u);
    test_hc(&arena, 2560, 320, 2, 1u);
    test_hc(&arena, 2560, 320, 3, 1u);
    test_hc(&arena, 2560, 320, 4, 1u);
    test_hc(&arena, 2560, 320, 1, 1u);
    test_hc(&arena, 2560, 320, 5, 1u);
    test_hc(&arena, 2560, 320, 6, 1u);
    test_hc(&arena, 2560, 320, 7, 1u);
    test_hc(&arena, 2560, 320, 8, 1u);
    test_hc(&arena, 2560, 320, 5, 8u);
    test_hc(&arena, 2560, 320, 8, 8u);
    test_mv_combine(&arena, 2560, 6144);
    test_projection_rows_exact(&arena);
    test_mv_combine(&arena, 2560, 2560);
    test_mv_combine(&arena, 64, 96);
    test_mv_combine_rows(&arena);
    test_q4_draft_head(&arena, 4096, 2560);
    test_q4_draft_head(&arena, 70, 64);
    printf("gated delta net\n");
    test_gdn(&arena, 16, 48, 128, 5);
    test_gdn(&arena, 16, 48, 128, 40);
    test_gdn(&arena, 16, 48, 128, 200);
    check_linear_rows_exact(&arena, 16, 48, 128);
    check_linear_front_rows_exact(&arena, 8u);
    check_linear_front_rows_exact(&arena, 0u);
    check_linear_front_rows_exact(&arena, 1u);
    printf("  linear front rows: the rows form at 1, 2, 3, 4 and 8 sessions == the one-row front a session at a time; "
           "the window form at 2..8 rows == the one-row front's rows in turn\n");
#ifdef __APPLE__
    check_gdn_one(&arena);
#endif
    test_idx_score_mm(37, 3001, 11000);
    test_idx_score_mm(3, 70, 100);
    test_idx_select(4, 70001, 512, 69000);
    test_idx_select(3, 600, 512, 599);
    test_idx_select(2, 3000, 512, 520);
    test_attn_mm(40, 0, false);
    test_attn_mm(37, 3000, true);
    test_attn_mm(3, 100, true);
    test_attn_mm(4, 128, false);
    test_attn_mm(8, 128, false);
    test_attn_mm(9, 128, false);
#ifndef __APPLE__
    test_attn_groups();
#endif
    test_gdn(&arena, 2, 6, 32, 7);
    test_gdn(&arena, 2, 6, 64, 9);
    test_gdn(&arena, 2, 6, 96, 17);
    printf("ple\n");
    test_ple(&arena, 2560, 3);
    test_ple(&arena, 64, 12);
    test_ple_rows(&arena, 0u);
    test_ple_rows(&arena, 1u);
    printf("router\n");
    test_router(&arena, 512, 10, 3);
    test_router(&arena, 32, 10, 5);
    printf("attention\n");
    test_attention(&arena, 24, 2, 256, 64, 4, 128, 2, 21);
    test_attention(&arena, 4, 2, 32, 8, 4, 32, 2, 30);
#ifdef __APPLE__
    test_attention_rows(&arena);
    test_attention_rows_tp_split(&arena, 8, 2, 2);
    test_attention_rows_tp_split(&arena, 24, 2, 4);
    test_attention_verify_rows(24, 2, 256);
    test_attention_verify_rows(8, 2, 128);
    test_gqa_6x2_and_max16();
#endif
    printf("routed experts\n");
    test_moe(&arena, 16, 10, 2560, 640, 2, 8u);
    test_moe(&arena, 16, 10, 2560, 640, 1, 12u);
    test_moe(&arena, 16, 10, 2560, 640, 2, 12u);
    test_moe_types(&arena, 16, 10, 2560, 640, 2, 12u, 39u);
    test_moe_types(&arena, 16, 10, 2560, 640, 1, 16u, 10u);
    test_moe_types(&arena, 16, 10, 2560, 640, 37, 16u, 10u);
    test_moe_types(&arena, 8, 6, 256, 256, 9, 16u, 10u);
    test_moe(&arena, 16, 10, 2560, 640, 37, 12u);
    test_moe(&arena, 16, 10, 2560, 640, 100, 12u);
    test_moe(&arena, 16, 10, 2560, 640, 37, 10u);
    test_moe(&arena, 16, 10, 2560, 640, 37, 16u);
    test_moe(&arena, 8, 10, 2560, 640, 1, 0u);
    test_moe(&arena, 32, 10, 64, 32, 3, 8u);
    test_moe(&arena, 32, 10, 64, 32, 3, 0u);
    test_moe_shared_rows(&arena, 12u, 39u);
    test_moe_shared_rows(&arena, 8u, 8u);
    test_q4k_ordered_exact(&arena, 1, 640, true);
    test_q4k_ordered_exact(&arena, 2, 640, false);
    test_q4k_ordered_exact(&arena, 1, 641, false);
    test_q4k_ordered_exact(&arena, 2, 641, true);
    test_moe_mm_tiles_exact(&arena, 8u);
    test_moe_mm_tiles_exact(&arena, 39u);
    test_moe_mm_tiles_iq2(&arena);
    printf("dense mm\n");
    test_dense_mm(&arena, 2560, 512, 37, 0u);
    static const uint32_t short_rows[] = { 4u, 8u, 9u, 16u, 17u, 31u, 32u };
    for (size_t i = 0; i < sizeof(short_rows) / sizeof(short_rows[0]); i++) {
        if (short_rows[i] > 8u) test_dense_mm(&arena, 2560, 512, short_rows[i], 0u);
        if (short_rows[i] > 8u) test_dense_mm(&arena, 2560, 48, short_rows[i], 0u);
        test_dense_mm(&arena, 10240, 4, short_rows[i], 1u);
        test_dense_mm(&arena, 10240, 320, short_rows[i], 1u);
        test_dense_mm(&arena, 320, 10240, short_rows[i], 1u);
    }
#ifdef __APPLE__
    test_batch_mm_q8(&arena, 2560, 640, 16);
    test_batch_mm_q8(&arena, 6144, 2560, 16);
    test_batch_mm_q8(&arena, 2560, 128, 8);
#endif
    test_dense_mm(&arena, 10240, 320, 33, 1u);
    test_dense_mm(&arena, 320, 10240, 40, 1u);
    test_dense_mm(&arena, 2560, 100, 9, 8u);
#ifndef __APPLE__
    test_half_expert_tiles(&arena,33,16,10,64);
    test_half_expert_tiles(&arena,2049,16,10,64);
    test_half_expert_tiles(&arena,8193,16,10,64);
    test_half_expert_tiles(&arena,33,12,39,64);
    test_half_expert_tiles(&arena,2049,12,39,64);
    test_half_expert_tiles(&arena,8193,12,39,64);
    test_half_expert_tiles(&arena,2049,16,10,192);
    test_half_expert_tiles(&arena,2049,12,39,192);
    test_dense_mm(&arena, 2560, 100, 37, 8u);
    test_dense_mm(&arena, 10240, 1700, 32, 8u);
    test_dense_mm_large(&arena, 1u);
    test_dense_mm_large(&arena, 8u);
    test_dense_mm(&arena, 67, 97, 35, 1u);
    test_dense_mm(&arena, 96, 129, 35, 8u);
    test_dense_mm(&arena, 32, 7, 1, 8u);
    test_dense_mm(&arena, 96, 9, 1, 8u);
    test_dense_mm(&arena, 68, 9, 1, 1u);
    test_dense_mm(&arena, 67, 7, 1, 1u);
    for (uint32_t T = 2; T <= 8; T++) {
        test_dense_mm(&arena, 96, 9, T, 8u);
        test_dense_mm(&arena, 68, 9, T, 1u);
        test_dense_mm(&arena, 67, 7, T, 1u);
    }
#endif
    test_dense_mm(&arena, 64, 32, 70, 0u);
    printf("multi gemv\n");
    test_multi_gemv(&arena, 2560, 2);
    test_multi_gemv(&arena, 64, 3);
    printf("mtp\n");
    test_mtp(&arena, 2560, 4);
    test_mtp(&arena, 64, 4);
    test_hc_norm_reuse(&arena);
#ifdef __APPLE__
    test_b8_kernel_opts(&arena);
    test_b16_kernel_opts(&arena);
    test_wave3_qwen4_kernels(&arena);
    test_wave10_qwen4_roofline(&arena);
#endif
    test_gdn_prefill_dispatch();
    require_ok(hc_mix_partings == 0, "hc T-row mix == one-row, bit for bit (each piece's count above)");
    printf("all qwen4 kernel tests passed\n");
    return 0;
}

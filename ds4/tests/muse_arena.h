#ifndef DS4_TESTS_MUSE_ARENA_H
#define DS4_TESTS_MUSE_ARENA_H

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

typedef struct {
    uint8_t *base;
    uint64_t size;
    uint64_t used;
} muse_arena;

static uint32_t muse_rng_state = 0x9e3779b9u;

static inline float muse_frand(void) {
    muse_rng_state ^= muse_rng_state << 13;
    muse_rng_state ^= muse_rng_state >> 17;
    muse_rng_state ^= muse_rng_state << 5;
    return ((float)(muse_rng_state & 0xffffffu) / 8388608.0f) - 1.0f;
}

static inline uint32_t muse_rand_u32(void) {
    muse_rng_state ^= muse_rng_state << 13;
    muse_rng_state ^= muse_rng_state >> 17;
    muse_rng_state ^= muse_rng_state << 5;
    return muse_rng_state;
}

static inline int muse_arena_open(muse_arena *a, uint64_t bytes) {
    a->size = bytes;
    a->used = 0;
    a->base = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    return a->base != MAP_FAILED;
}

static inline uint64_t muse_arena_alloc(muse_arena *a, uint64_t bytes) {
    const uint64_t off = (a->used + 63u) & ~UINT64_C(63);
    if (off + bytes > a->size) {
        fprintf(stderr, "muse arena exhausted: %llu of %llu bytes\n",
                (unsigned long long)(off + bytes), (unsigned long long)a->size);
        exit(1);
    }
    a->used = off + bytes;
    return off;
}

static inline uint16_t muse_f32_to_f16(float f) {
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

static inline float muse_f16_to_f32(uint16_t h) {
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

static inline uint64_t muse_arena_f32(muse_arena *a, uint64_t n, double **shadow, float lo, float hi) {
    const uint64_t off = muse_arena_alloc(a, n * sizeof(float));
    float *w = (float *)(a->base + off);
    *shadow = malloc(n * sizeof(double));
    for (uint64_t i = 0; i < n; i++) {
        w[i] = lo + (hi - lo) * (0.5f * muse_frand() + 0.5f);
        (*shadow)[i] = w[i];
    }
    return off;
}

static inline void muse_q8_0_fill(uint8_t *w, uint64_t rows, uint64_t cols, double **shadow, float scale) {
    const uint64_t blocks = cols / 32;
    *shadow = malloc(rows * cols * sizeof(double));
    for (uint64_t r = 0; r < rows; r++) {
        for (uint64_t b = 0; b < blocks; b++) {
            float vals[32];
            float amax = 0.0f;
            for (int j = 0; j < 32; j++) {
                vals[j] = scale * muse_frand();
                if (fabsf(vals[j]) > amax) amax = fabsf(vals[j]);
            }
            const float d = amax / 127.0f;
            const uint16_t dh = muse_f32_to_f16(d);
            const float dq = muse_f16_to_f32(dh);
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
}

static inline void muse_q4_K_fill(uint8_t *w, uint64_t rows, uint64_t cols, double **shadow, float scale) {
    const uint64_t blocks = cols / 256;
    *shadow = malloc(rows * cols * sizeof(double));
    for (uint64_t r = 0; r < rows; r++) {
        for (uint64_t b = 0; b < blocks; b++) {
            uint8_t *blk = w + (r * blocks + b) * 144u;
            const float d = scale / 63.0f / 15.0f, dmin = d;
            const uint16_t dh = muse_f32_to_f16(d), mh = muse_f32_to_f16(dmin);
            const float dq = muse_f16_to_f32(dh), mq = muse_f16_to_f32(mh);
            memcpy(blk, &dh, 2);
            memcpy(blk + 2, &mh, 2);
            uint8_t sc[8], mn[8];
            for (int g = 0; g < 8; g++) {
                sc[g] = (uint8_t)(1 + (int)(62.0f * (0.5f * muse_frand() + 0.5f)));
                mn[g] = (uint8_t)((int)(63.0f * (0.5f * muse_frand() + 0.5f)));
            }
            uint8_t *s = blk + 4;
            memset(s, 0, 12);
            for (int g = 0; g < 4; g++) { s[g] = sc[g] & 63; s[g + 4] = mn[g] & 63; }
            for (int g = 4; g < 8; g++) {
                s[g + 4] = (uint8_t)((sc[g] & 0xF) | ((mn[g] & 0xF) << 4));
                s[g - 4] |= (uint8_t)((sc[g] >> 4) << 6);
                s[g] |= (uint8_t)((mn[g] >> 4) << 6);
            }
            memset(blk + 16, 0, 128);
            for (int g = 0; g < 8; g++) {
                for (int j = 0; j < 32; j++) {
                    const int q = (int)(15.0f * (0.5f * muse_frand() + 0.5f));
                    blk[16 + (g >> 1) * 32 + j] |= (uint8_t)(q << ((g & 1) * 4));
                    (*shadow)[r * cols + b * 256 + g * 32 + j] = dq * sc[g] * q - mq * mn[g];
                }
            }
        }
    }
}

static inline void muse_q5_K_fill(uint8_t *w, uint64_t rows, uint64_t cols, double **shadow, float scale) {
    const uint64_t blocks = cols / 256;
    *shadow = malloc(rows * cols * sizeof(double));
    for (uint64_t r = 0; r < rows; r++) {
        for (uint64_t b = 0; b < blocks; b++) {
            uint8_t *blk = w + (r * blocks + b) * 176u;
            const float d = scale / 63.0f / 31.0f, dmin = d;
            const uint16_t dh = muse_f32_to_f16(d), mh = muse_f32_to_f16(dmin);
            const float dq = muse_f16_to_f32(dh), mq = muse_f16_to_f32(mh);
            memcpy(blk, &dh, 2);
            memcpy(blk + 2, &mh, 2);
            uint8_t sc[8], mn[8];
            for (int g = 0; g < 8; g++) {
                sc[g] = (uint8_t)(1 + (int)(62.0f * (0.5f * muse_frand() + 0.5f)));
                mn[g] = (uint8_t)((int)(63.0f * (0.5f * muse_frand() + 0.5f)));
            }
            uint8_t *s = blk + 4;
            memset(s, 0, 12);
            for (int g = 0; g < 4; g++) { s[g] = sc[g] & 63; s[g + 4] = mn[g] & 63; }
            for (int g = 4; g < 8; g++) {
                s[g + 4] = (uint8_t)((sc[g] & 0xF) | ((mn[g] & 0xF) << 4));
                s[g - 4] |= (uint8_t)((sc[g] >> 4) << 6);
                s[g] |= (uint8_t)((mn[g] >> 4) << 6);
            }
            uint8_t *qh = blk + 16, *qs = blk + 48;
            memset(qh, 0, 160);
            for (int g = 0; g < 8; g++) {
                for (int j = 0; j < 32; j++) {
                    const int q = (int)(31.0f * (0.5f * muse_frand() + 0.5f));
                    qs[(g >> 1) * 32 + j] |= (uint8_t)((q & 15) << ((g & 1) * 4));
                    qh[j] |= (uint8_t)((q >> 4) << g);
                    (*shadow)[r * cols + b * 256 + g * 32 + j] = dq * sc[g] * q - mq * mn[g];
                }
            }
        }
    }
}

static inline void muse_q6_K_fill(uint8_t *w, uint64_t rows, uint64_t cols, double **shadow, float scale) {
    const uint64_t blocks = cols / 256;
    *shadow = malloc(rows * cols * sizeof(double));
    for (uint64_t r = 0; r < rows; r++) {
        for (uint64_t b = 0; b < blocks; b++) {
            uint8_t *blk = w + (r * blocks + b) * 210u;
            uint8_t *ql = blk, *qh = blk + 128;
            int8_t *sc = (int8_t *)(blk + 192);
            const float d = scale / 32.0f / 64.0f;
            const uint16_t dh = muse_f32_to_f16(d);
            const float dq = muse_f16_to_f32(dh);
            memcpy(blk + 208, &dh, 2);
            for (int i = 0; i < 16; i++) sc[i] = (int8_t)((int)(126.0f * (0.5f * muse_frand() + 0.5f)) - 63);
            int q6[256];
            for (int i = 0; i < 256; i++) q6[i] = (int)(muse_rand_u32() & 63u);
            memset(ql, 0, 128);
            memset(qh, 0, 64);
            for (int n = 0; n < 2; n++) {
                const int *q = q6 + 128 * n;
                uint8_t *qln = ql + 64 * n, *qhn = qh + 32 * n;
                for (int l = 0; l < 32; l++) {
                    const int q1 = q[l], q2 = q[l + 32], q3 = q[l + 64], q4 = q[l + 96];
                    qln[l] = (uint8_t)((q1 & 0xF) | ((q3 & 0xF) << 4));
                    qln[l + 32] = (uint8_t)((q2 & 0xF) | ((q4 & 0xF) << 4));
                    qhn[l] = (uint8_t)((q1 >> 4) | ((q2 >> 4) << 2) | ((q3 >> 4) << 4) | ((q4 >> 4) << 6));
                }
            }
            for (int i = 0; i < 256; i++) {
                const int n = i / 128, rem = i % 128, p = rem / 32, l = rem % 32;
                const int s = sc[8 * n + l / 16 + 2 * p];
                (*shadow)[r * cols + b * 256 + i] = (double)dq * s * (q6[i] - 32);
            }
        }
    }
}

static const uint64_t muse_iq2xxs_grid[256] = {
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

static inline uint8_t muse_iq2xs_signs(uint8_t s7) {
    uint8_t p = s7;
    p ^= p >> 4; p ^= p >> 2; p ^= p >> 1;
    return (uint8_t)(s7 | ((p & 1u) << 7));
}

static inline void muse_iq2_xxs_fill(uint8_t *w, uint64_t rows, uint64_t cols, double **shadow, float scale) {
    const uint64_t blocks = cols / 256;
    *shadow = malloc(rows * cols * sizeof(double));
    for (uint64_t r = 0; r < rows; r++) {
        for (uint64_t b = 0; b < blocks; b++) {
            uint8_t *blk = w + (r * blocks + b) * 66u;
            const uint16_t dh = muse_f32_to_f16(scale / 16.0f);
            const float dq = muse_f16_to_f32(dh);
            memcpy(blk, &dh, 2);
            for (int ib32 = 0; ib32 < 8; ib32++) {
                uint32_t aux_g = 0, aux_s = 0;
                for (int j = 0; j < 4; j++) {
                    aux_g |= (muse_rand_u32() & 0xFFu) << (8 * j);
                    aux_s |= (muse_rand_u32() & 0x7Fu) << (7 * j);
                }
                aux_s |= (muse_rand_u32() & 0xFu) << 28;
                uint16_t q2[4] = { (uint16_t)aux_g, (uint16_t)(aux_g >> 16), (uint16_t)aux_s, (uint16_t)(aux_s >> 16) };
                memcpy(blk + 2 + ib32 * 8, q2, 8);
                const float dl = dq * (0.5f + (float)(aux_s >> 28)) * 0.25f;
                for (int j = 0; j < 4; j++) {
                    const uint8_t *grid = (const uint8_t *)(muse_iq2xxs_grid + ((aux_g >> (8 * j)) & 0xFF));
                    const uint8_t signs = muse_iq2xs_signs((uint8_t)((aux_s >> (7 * j)) & 127));
                    for (int i = 0; i < 8; i++)
                        (*shadow)[r * cols + b * 256 + ib32 * 32 + j * 8 + i] =
                            dl * grid[i] * (((signs >> i) & 1) ? -1.0 : 1.0);
                }
            }
        }
    }
}

static inline uint64_t muse_arena_rows_bytes(uint32_t type, uint64_t rows, uint64_t cols) {
    switch (type) {
        case 8: return rows * (cols / 32) * 34u;
        case 12: return rows * (cols / 256) * 144u;
        case 13: return rows * (cols / 256) * 176u;
        case 14: return rows * (cols / 256) * 210u;
        case 16: return rows * (cols / 256) * 66u;
        default: fprintf(stderr, "muse arena: no writer for type %u\n", type); exit(1);
    }
}

static inline void muse_arena_rows_fill(uint8_t *w, uint32_t type, uint64_t rows, uint64_t cols, double **shadow, float scale) {
    switch (type) {
        case 8: muse_q8_0_fill(w, rows, cols, shadow, scale); return;
        case 12: muse_q4_K_fill(w, rows, cols, shadow, scale); return;
        case 13: muse_q5_K_fill(w, rows, cols, shadow, scale); return;
        case 14: muse_q6_K_fill(w, rows, cols, shadow, scale); return;
        case 16: muse_iq2_xxs_fill(w, rows, cols, shadow, scale); return;
        default: fprintf(stderr, "muse arena: no writer for type %u\n", type); exit(1);
    }
}

static inline uint64_t muse_arena_rows(muse_arena *a, uint32_t type, uint64_t rows, uint64_t cols, double **shadow, float scale) {
    const uint64_t off = muse_arena_alloc(a, muse_arena_rows_bytes(type, rows, cols));
    muse_arena_rows_fill(a->base + off, type, rows, cols, shadow, scale);
    return off;
}

static inline void muse_arena_rows_at(muse_arena *a, uint64_t off, uint32_t type, uint64_t rows, uint64_t cols, double **shadow, float scale) {
    const uint64_t bytes = muse_arena_rows_bytes(type, rows, cols);
    if ((off & 63u) != 0 || off > a->used || bytes > a->used - off) {
        fprintf(stderr, "muse arena: rows at %llu (%llu bytes) are not inside the allocated %llu bytes on a 64-byte boundary\n",
                (unsigned long long)off, (unsigned long long)bytes, (unsigned long long)a->used);
        exit(1);
    }
    muse_arena_rows_fill(a->base + off, type, rows, cols, shadow, scale);
}

#endif

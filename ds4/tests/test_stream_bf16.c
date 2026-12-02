#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#include "ds4.h"
#include "ds4_gpu.h"

bool ds4_log_is_tty(FILE *fp) {
    (void)fp;
    return false;
}

#define E 4096u
#define HC 4u
#define MIX 24u
#define K (HC * E)
#define SENT 12345.0f
#define SENT_N 64u

static int g_failures;
static uint64_t g_rng = 0x2545f4914f6cdd1dull;
static float rnd(void) {
    g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17;
    return (float)((double)(g_rng >> 11) / 9007199254740992.0 * 2.0 - 1.0);
}
static uint16_t bf16_rne(float v) {
    uint32_t u; memcpy(&u, &v, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40u);
    u += 0x7fffu + ((u >> 16) & 1u); return (uint16_t)(u >> 16);
}
static float bf16_f(uint16_t h) { uint32_t u = (uint32_t)h << 16; float f; memcpy(&f, &u, 4); return f; }
static float poison(void) { const uint32_t p = 0x7fc0dead; float f; memcpy(&f, &p, 4); return f; }

static uint8_t *g_map;
static uint64_t g_map_bytes, g_scale_off, g_base_off, g_normw_off, g_fn_off[2];

static void build_map(void) {
    g_scale_off = 0; g_base_off = 256; g_normw_off = 4096;
    g_fn_off[0] = 65536; g_fn_off[1] = g_fn_off[0] + (((uint64_t)MIX * K * 2u + 4095u) & ~4095ull);
    g_map_bytes = (g_fn_off[1] + (uint64_t)MIX * K * 2u + 16383u) & ~16383ull;
    g_map = mmap(NULL, g_map_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (g_map == MAP_FAILED) { perror("mmap"); exit(1); }
    float *scale = (float *)(g_map + g_scale_off), *base = (float *)(g_map + g_base_off);
    scale[0] = 0.8f; scale[1] = 1.1f; scale[2] = 0.6f;
    for (uint32_t i = 0; i < MIX; i++) base[i] = rnd() * 0.5f;
    float *nw = (float *)(g_map + g_normw_off);
    for (uint32_t i = 0; i < E; i++) nw[i] = 1.0f + rnd() * 0.25f;
    uint16_t *wb = (uint16_t *)(g_map + g_fn_off[0]);
    __fp16 *wh = (__fp16 *)(g_map + g_fn_off[1]);
    const float sc = 4.0f / sqrtf((float)K);
    for (uint64_t i = 0; i < (uint64_t)MIX * K; i++) { const float v = rnd() * sc; wb[i] = bf16_rne(v); wh[i] = (__fp16)v; }
}

static ds4_gpu_tensor *tf(uint64_t n, const float *src) {
    ds4_gpu_tensor *t = ds4_gpu_tensor_alloc((n + SENT_N) * sizeof(float));
    float *h = malloc((n + SENT_N) * sizeof(float));
    for (uint64_t i = 0; i < n; i++) h[i] = src ? src[i] : poison();
    for (uint32_t i = 0; i < SENT_N; i++) h[n + i] = SENT;
    if (!t || !ds4_gpu_tensor_write(t, 0, h, (n + SENT_N) * sizeof(float))) { printf("FAIL: alloc\n"); exit(1); }
    free(h);
    return t;
}
static ds4_gpu_tensor *g_whole[64], *g_view[64]; static int g_nwhole;
static ds4_gpu_tensor *tb(uint64_t n, const uint16_t *src) {
    ds4_gpu_tensor *w = ds4_gpu_tensor_alloc(n * 2u + SENT_N * sizeof(float));
    uint16_t *h = malloc(n * 2u + SENT_N * sizeof(float));
    for (uint64_t i = 0; i < n; i++) h[i] = src ? src[i] : 0x7fc1u;
    float *s = (float *)(h + n);
    for (uint32_t i = 0; i < SENT_N; i++) { const float v = SENT; memcpy(&s[i], &v, 4); }
    if (!w || !ds4_gpu_tensor_write(w, 0, h, n * 2u + SENT_N * sizeof(float))) { printf("FAIL: alloc\n"); exit(1); }
    free(h);
    ds4_gpu_tensor *v = ds4_gpu_tensor_view(w, 0, n * 2u);
    ds4_gpu_tensor_set_stream_bf16(w, 1);
    ds4_gpu_tensor_set_stream_bf16(v, 1);
    g_whole[g_nwhole] = w; g_view[g_nwhole++] = v;
    return v;
}
static float *rf(ds4_gpu_tensor *t, uint64_t n) {
    float *h = malloc((n + SENT_N) * sizeof(float));
    if (!ds4_gpu_tensor_read(t, 0, h, (n + SENT_N) * sizeof(float))) { printf("FAIL: read\n"); exit(1); }
    for (uint32_t i = 0; i < SENT_N; i++) if (h[n + i] != SENT) { printf("FAIL: wrote past a float output\n"); g_failures++; break; }
    return h;
}
static uint16_t *rb(ds4_gpu_tensor *v, uint64_t n) {
    ds4_gpu_tensor *w = NULL;
    for (int i = 0; i < g_nwhole; i++) if (g_view[i] == v) w = g_whole[i];
    if (!w) { printf("FAIL: no buffer for a stream view\n"); exit(1); }
    uint16_t *h = malloc(n * 2u + SENT_N * sizeof(float));
    if (!ds4_gpu_tensor_read(w, 0, h, n * 2u + SENT_N * sizeof(float))) { printf("FAIL: read\n"); exit(1); }
    const float *s = (const float *)(h + n);
    for (uint32_t i = 0; i < SENT_N; i++) { float x; memcpy(&x, &s[i], 4); if (x != SENT) { printf("FAIL: wrote past a stream output\n"); g_failures++; break; } }
    return h;
}
static void free_wholes(void) {
    for (int i = 0; i < g_nwhole; i++) { ds4_gpu_tensor_free(g_view[i]); ds4_gpu_tensor_free(g_whole[i]); }
    g_nwhole = 0;
}
static ds4_gpu_tensor *vf(ds4_gpu_tensor *t, uint64_t n) { return ds4_gpu_tensor_view(t, 0, n * sizeof(float)); }

static void same_f(const char *what, uint32_t T, const float *a, const float *b, uint64_t n) {
    uint64_t bad = 0, first = 0;
    for (uint64_t i = 0; i < n; i++) if (memcmp(&a[i], &b[i], 4) != 0) { if (!bad) first = i; bad++; }
    if (bad) { printf("FAIL %s rows %u: %llu of %llu floats differ, first at %llu (%.9g vs %.9g)\n", what, T,
                      (unsigned long long)bad, (unsigned long long)n, (unsigned long long)first, a[first], b[first]); g_failures++; }
}
static void rounded(const char *what, uint32_t T, const float *f, const uint16_t *b, uint64_t n) {
    uint64_t bad = 0, first = 0;
    for (uint64_t i = 0; i < n; i++) if (b[i] != bf16_rne(f[i])) { if (!bad) first = i; bad++; }
    if (bad) { printf("FAIL %s rows %u: %llu of %llu stream values are not the float result rounded to nearest even, first at %llu (%.9g -> %04x, got %04x)\n",
                      what, T, (unsigned long long)bad, (unsigned long long)n, (unsigned long long)first, f[first], bf16_rne(f[first]), b[first]); g_failures++; }
}
static void near_rounded(const char *what, uint32_t T, const float *f, const uint16_t *b, uint64_t n, uint64_t row) {
    uint64_t bad = 0, off = 0, first = 0;
    for (uint64_t r0 = 0; r0 < n; r0 += row) {
        float m = 0.0f;
        for (uint64_t i = r0; i < r0 + row && i < n; i++) m = fmaxf(m, fabsf(f[i]));
        const float tol = m * (2.0f / 256.0f);
        for (uint64_t i = r0; i < r0 + row && i < n; i++) {
            if (b[i] == bf16_rne(f[i])) continue;
            off++;
            const uint32_t u = (uint32_t)b[i] << 16; float v; memcpy(&v, &u, 4);
            if (!(fabsf(v - f[i]) <= tol)) { if (!bad) first = i; bad++; }
        }
    }
    if (bad) { printf("FAIL %s rows %u: %llu of %llu stream values are more than two bfloat steps of their row's scale from the float result, first at %llu (%.9g, got %04x)\n",
                      what, T, (unsigned long long)bad, (unsigned long long)n, (unsigned long long)first, f[first], b[first]); g_failures++; }
    else if (off) printf("  %s rows %u: %llu of %llu within two bfloat steps of their row's scale\n", what, T, (unsigned long long)off, (unsigned long long)n);
}

static void one(uint32_t T, uint32_t *cases) {
    const uint64_t ns = (uint64_t)T * K, ne = (uint64_t)T * E, nm = (uint64_t)T * MIX;
    uint16_t *sb = malloc(ns * 2u); float *sf = malloc(ns * sizeof(float));
    for (uint32_t r = 0; r < T; r++) {
        const float mag = ldexpf(1.0f, (int)(r % 13u) - 6);
        for (uint64_t k = 0; k < K; k++) { const uint16_t h = bf16_rne(rnd() * mag); sb[(uint64_t)r * K + k] = h; sf[(uint64_t)r * K + k] = bf16_f(h); }
    }
    float *blk = malloc(ne * sizeof(float)), *split = malloc(nm * sizeof(float)), *mix = malloc(nm * sizeof(float));
    for (uint64_t i = 0; i < ne; i++) blk[i] = rnd() * 3.0f;
    for (uint32_t r = 0; r < T; r++) for (uint32_t j = 0; j < MIX; j++) {
        split[(uint64_t)r * MIX + j] = j < 4 ? 0.5f + 0.5f * rnd() : j < 8 ? 1.0f + rnd() : 0.25f + 0.2f * rnd();
        mix[(uint64_t)r * MIX + j] = rnd() * 2.0f;
    }

    {
        ds4_gpu_tensor *b = tf(ne, blk), *s = tf(nm, split);
        ds4_gpu_tensor *xf = tf(ns, sf), *of = tf(ns, NULL);
        ds4_gpu_tensor *xb = tb(ns, sb), *ob = tb(ns, NULL), *ofv = vf(of, ns);
        const int a1 = ds4_gpu_hc_expand_split_tensor(ofv, b, xf, s, E, HC);
        const int a2 = ds4_gpu_hc_expand_split_tensor(ob, b, xb, s, E, HC);
        if (!a1 || !a2) { printf("FAIL expand rows %u: refused (float %d, bfloat %d)\n", T, a1, a2); g_failures++; }
        else { float *f = rf(of, ns); uint16_t *h = rb(ob, ns); rounded("expand", T, f, h, ns); free(f); free(h); }
        if (ds4_gpu_hc_expand_split_tensor(ofv, b, xb, s, E, HC)) { printf("FAIL expand: took a bfloat stream into a float one\n"); g_failures++; }
        ds4_gpu_tensor_free(ofv); ds4_gpu_tensor_free(b); ds4_gpu_tensor_free(s); ds4_gpu_tensor_free(xf); ds4_gpu_tensor_free(of);
        free_wholes(); *cases += 2;
    }
    {
        ds4_gpu_tensor *m = tf(nm, mix), *sp1 = tf(nm, NULL), *sp2 = tf(nm, NULL), *o1 = tf(ne, NULL), *o2 = tf(ne, NULL);
        ds4_gpu_tensor *xf = tf(ns, sf), *xb = tb(ns, sb);
        ds4_gpu_tensor *o1v = ds4_gpu_tensor_view(o1, 0, ne * sizeof(float)), *o2v = ds4_gpu_tensor_view(o2, 0, ne * sizeof(float));
        const int a1 = ds4_gpu_hc_split_weighted_sum_tensor(o1v, sp1, m, xf, g_map, g_map_bytes, g_scale_off, g_base_off, E, HC, 20, 1e-6f);
        const int a2 = ds4_gpu_hc_split_weighted_sum_tensor(o2v, sp2, m, xb, g_map, g_map_bytes, g_scale_off, g_base_off, E, HC, 20, 1e-6f);
        if (!a1 || !a2) { printf("FAIL split weighted sum rows %u: refused (%d, %d)\n", T, a1, a2); g_failures++; }
        else {
            float *f1 = rf(o1, ne), *f2 = rf(o2, ne), *s1 = rf(sp1, nm), *s2 = rf(sp2, nm);
            same_f("split weighted sum", T, f1, f2, ne); same_f("split weighted sum's split", T, s1, s2, nm);
            free(f1); free(f2); free(s1); free(s2);
        }
        ds4_gpu_tensor_free(o1v); ds4_gpu_tensor_free(o2v);
        ds4_gpu_tensor *n1 = tf(ne, NULL), *n2 = tf(ne, NULL), *p1 = tf(ne, NULL), *p2 = tf(ne, NULL);
        ds4_gpu_tensor *p1v = ds4_gpu_tensor_view(p1, 0, ne * sizeof(float)), *p2v = ds4_gpu_tensor_view(p2, 0, ne * sizeof(float));
        const int c1 = ds4_gpu_hc_split_weighted_sum_norm_tensor(p1v, n1, sp1, m, xf, g_map, g_map_bytes, g_scale_off, g_base_off,
                                                                 g_normw_off, E, HC, 20, 1e-6f, 1e-6f);
        const int c2 = ds4_gpu_hc_split_weighted_sum_norm_tensor(p2v, n2, sp2, m, xb, g_map, g_map_bytes, g_scale_off, g_base_off,
                                                                 g_normw_off, E, HC, 20, 1e-6f, 1e-6f);
        if (!c1 || !c2) { printf("FAIL split weighted sum + norm rows %u: refused (%d, %d)\n", T, c1, c2); g_failures++; }
        else {
            float *f1 = rf(p1, ne), *f2 = rf(p2, ne), *q1 = rf(n1, ne), *q2 = rf(n2, ne);
            same_f("split weighted sum + norm", T, f1, f2, ne); same_f("split weighted sum + norm's norm", T, q1, q2, ne);
            free(f1); free(f2); free(q1); free(q2);
        }
        ds4_gpu_tensor_free(p1v); ds4_gpu_tensor_free(p2v);
        ds4_gpu_tensor_free(m); ds4_gpu_tensor_free(sp1); ds4_gpu_tensor_free(sp2); ds4_gpu_tensor_free(o1); ds4_gpu_tensor_free(o2);
        ds4_gpu_tensor_free(n1); ds4_gpu_tensor_free(n2); ds4_gpu_tensor_free(p1); ds4_gpu_tensor_free(p2);
        ds4_gpu_tensor_free(xf); free_wholes(); *cases += 2;
    }
    {
        float *w = malloc((uint64_t)T * HC * sizeof(float));
        for (uint64_t i = 0; i < (uint64_t)T * HC; i++) w[i] = 0.25f + 0.1f * rnd();
        ds4_gpu_tensor *wt = tf((uint64_t)T * HC, w), *o1 = tf(ne, NULL), *o2 = tf(ne, NULL), *xf = tf(ns, sf), *xb = tb(ns, sb);
        ds4_gpu_tensor *o1v = ds4_gpu_tensor_view(o1, 0, ne * sizeof(float)), *o2v = ds4_gpu_tensor_view(o2, 0, ne * sizeof(float));
        const int a1 = ds4_gpu_hc_weighted_sum_tensor(o1v, xf, wt, E, HC), a2 = ds4_gpu_hc_weighted_sum_tensor(o2v, xb, wt, E, HC);
        if (!a1 || !a2) { printf("FAIL weighted sum rows %u: refused (%d, %d)\n", T, a1, a2); g_failures++; }
        else { float *f1 = rf(o1, ne), *f2 = rf(o2, ne); same_f("weighted sum", T, f1, f2, ne); free(f1); free(f2); }
        ds4_gpu_tensor_free(o1v); ds4_gpu_tensor_free(o2v);
        ds4_gpu_tensor_free(wt); ds4_gpu_tensor_free(o1); ds4_gpu_tensor_free(o2); ds4_gpu_tensor_free(xf);
        free_wholes(); free(w); *cases += 1;
    }
    for (int wbf = 0; wbf < 2 && T >= 32u; wbf++) {
        ds4_gpu_tensor *o1 = tf(nm, NULL), *o2 = tf(nm, NULL), *xf = tf(ns, sf), *xb = tb(ns, sb);
        const int a1 = ds4_gpu_hc_rms_project_rows_tensor(o1, xf, g_map, g_map_bytes, g_fn_off[wbf ? 0 : 1], wbf, K, MIX, T, 1e-6f);
        const int a2 = ds4_gpu_hc_rms_project_rows_tensor(o2, xb, g_map, g_map_bytes, g_fn_off[wbf ? 0 : 1], wbf, K, MIX, T, 1e-6f);
        if (!a1 || !a2) { printf("FAIL projection %s rows %u: refused (%d, %d)\n", wbf ? "bf16" : "f16", T, a1, a2); g_failures++; }
        else { float *f1 = rf(o1, nm), *f2 = rf(o2, nm); same_f(wbf ? "projection (BF16 fn)" : "projection (F16 fn)", T, f1, f2, nm); free(f1); free(f2); }
        ds4_gpu_tensor_free(o1); ds4_gpu_tensor_free(o2); ds4_gpu_tensor_free(xf); free_wholes(); *cases += 1;
    }
    {
        ds4_gpu_tensor *r = tf(ne, blk), *of = tf(ns, NULL), *ob = tb(ns, NULL);
        const int a1 = ds4_gpu_repeat_hc_rows_tensor(of, r, T, E, HC), a2 = ds4_gpu_repeat_hc_rows_tensor(ob, r, T, E, HC);
        if (!a1 || !a2) { printf("FAIL repeat rows %u: refused (%d, %d)\n", T, a1, a2); g_failures++; }
        else { float *f = rf(of, ns); uint16_t *h = rb(ob, ns); rounded("repeat", T, f, h, ns); free(f); free(h); }
        ds4_gpu_tensor_free(r); ds4_gpu_tensor_free(of); free_wholes(); *cases += 1;
    }
    {
        const uint64_t nc = (uint64_t)T * 2u * E;
        ds4_gpu_tensor *o1 = tf(nc, NULL), *o2 = tf(nc, NULL), *xf = tf(ns, sf), *xb = tb(ns, sb);
        const int a1 = ds4_gpu_dflash_hc_capture_tensor(o1, xf, E, HC, T, 2u * E, E);
        const int a2 = ds4_gpu_dflash_hc_capture_tensor(o2, xb, E, HC, T, 2u * E, E);
        if (!a1 || !a2) { printf("FAIL capture rows %u: refused (%d, %d)\n", T, a1, a2); g_failures++; }
        else {
            float *f1 = rf(o1, nc), *f2 = rf(o2, nc);
            same_f("drafter capture", T, f1, f2, nc); free(f1); free(f2);
        }
        ds4_gpu_tensor_free(o1); ds4_gpu_tensor_free(o2); ds4_gpu_tensor_free(xf); free_wholes(); *cases += 1;
    }
    {
        ds4_gpu_tensor *xb = tb(ns, sb), *o = tf(ns, NULL);
        if (!ds4_gpu_stream_to_f32_tensor(o, xb, ns)) { printf("FAIL widening rows %u: refused\n", T); g_failures++; }
        else { float *f = rf(o, ns); same_f("widening", T, f, sf, ns); free(f); }
        ds4_gpu_tensor_free(o); free_wholes(); *cases += 1;
    }
    free(sb); free(sf); free(blk); free(split); free(mix);
}

#define QE 2560u
#define QD (HC * QE)
#define QINJ 4u
#define QVOCAB 1024u
#define QK 4u
#define QDIL 3u
static uint64_t g_q_gamma, g_q_inj, g_q_gk, g_q_gq, g_q_gc, g_q_conv, g_q_embd;
static uint8_t *g_qmap; static uint64_t g_qmap_bytes;

static void build_qmap(void) {
    uint64_t o = 0;
#define QTAKE(var, bytes) do { var = o; o = (o + (bytes) + 4095u) & ~4095ull; } while (0)
    QTAKE(g_q_gamma, (uint64_t)QD * 4u); QTAKE(g_q_inj, (uint64_t)QINJ * QD * 2u);
    QTAKE(g_q_gk, (uint64_t)QD * 4u); QTAKE(g_q_gq, (uint64_t)QD * 4u); QTAKE(g_q_gc, (uint64_t)QD * 4u);
    QTAKE(g_q_conv, (uint64_t)QD * QK * 2u); QTAKE(g_q_embd, (uint64_t)QVOCAB * QE * 2u);
#undef QTAKE
    g_qmap_bytes = (o + 16383u) & ~16383ull;
    g_qmap = mmap(NULL, g_qmap_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (g_qmap == MAP_FAILED) { perror("mmap"); exit(1); }
    float *f;
    f = (float *)(g_qmap + g_q_gamma); for (uint32_t i = 0; i < QD; i++) f[i] = 1.0f + 0.2f * rnd();
    __fp16 *h = (__fp16 *)(g_qmap + g_q_inj); for (uint64_t i = 0; i < (uint64_t)QINJ * QD; i++) h[i] = (__fp16)(rnd() * 0.02f);
    f = (float *)(g_qmap + g_q_gk); for (uint32_t i = 0; i < QD; i++) f[i] = 1.0f + 0.2f * rnd();
    f = (float *)(g_qmap + g_q_gq); for (uint32_t i = 0; i < QD; i++) f[i] = 1.0f + 0.2f * rnd();
    f = (float *)(g_qmap + g_q_gc); for (uint32_t i = 0; i < QD; i++) f[i] = 1.0f + 0.2f * rnd();
    h = (__fp16 *)(g_qmap + g_q_conv); for (uint64_t i = 0; i < (uint64_t)QD * QK; i++) h[i] = (__fp16)(rnd() * 0.5f);
    uint16_t *e = (uint16_t *)(g_qmap + g_q_embd); for (uint64_t i = 0; i < (uint64_t)QVOCAB * QE; i++) e[i] = bf16_rne(rnd());
}

static void qwen_one(uint32_t T, uint32_t *cases) {
    if (!ds4_gpu_set_model_map(g_qmap, g_qmap_bytes)) { printf("FAIL: Qwen map\n"); g_failures++; return; }
    const uint64_t ns = (uint64_t)T * QD, ne = (uint64_t)T * QE, ni = (uint64_t)T * HC * 8u * QINJ;
    uint16_t *sb = malloc(ns * 2u); float *sf = malloc(ns * sizeof(float));
    for (uint32_t r = 0; r < T; r++) {
        const float mag = ldexpf(1.0f, (int)(r % 13u) - 6);
        for (uint64_t k = 0; k < QD; k++) { const uint16_t v = bf16_rne(rnd() * mag); sb[(uint64_t)r * QD + k] = v; sf[(uint64_t)r * QD + k] = bf16_f(v); }
    }
    float *blk = malloc(ne * sizeof(float)), *inj = malloc(ni * sizeof(float));
    for (uint64_t i = 0; i < ne; i++) blk[i] = rnd() * 2.0f;
    for (uint64_t i = 0; i < ni; i++) inj[i] = rnd() * 0.5f;
    for (int reuse = 0; reuse < 2; reuse++) {
        setenv("DS4_QWEN4_HC_NORM_REUSE", reuse ? "1" : "0", 1);
        ds4_gpu_tensor *x1 = tf(ns, NULL), *x2 = tf(ns, NULL), *i1 = tf(ni, NULL), *i2 = tf(ni, NULL);
        ds4_gpu_tensor *h1 = tf(ns / 2u, NULL), *h2 = tf(ns / 2u, NULL), *rf32 = tf(ns, sf), *rb16 = tb(ns, sb);
        const int a1 = ds4_gpu_qwen4_hc_norm_tensor(x1, i1, rf32, g_qmap, g_qmap_bytes, g_q_gamma, g_q_inj, 1u, T, QE, HC, QINJ, 1e-6f, h1);
        const int a2 = ds4_gpu_qwen4_hc_norm_tensor(x2, i2, rb16, g_qmap, g_qmap_bytes, g_q_gamma, g_q_inj, 1u, T, QE, HC, QINJ, 1e-6f, h2);
        if (!a1 || !a2) { printf("FAIL Qwen HC norm%s rows %u: refused (%d, %d)\n", reuse ? " (reuse)" : "", T, a1, a2); g_failures++; }
        else {
            float *f1 = rf(x1, ns), *f2 = rf(x2, ns), *j1 = rf(i1, ni), *j2 = rf(i2, ni), *k1 = rf(h1, ns / 2u), *k2 = rf(h2, ns / 2u);
            same_f(reuse ? "Qwen HC norm (reuse)" : "Qwen HC norm", T, f1, f2, ns);
            same_f(reuse ? "Qwen HC norm's partials (reuse)" : "Qwen HC norm's partials", T, j1, j2, ni);
            same_f(reuse ? "Qwen HC norm's half (reuse)" : "Qwen HC norm's half", T, k1, k2, ns / 2u);
            free(f1); free(f2); free(j1); free(j2); free(k1); free(k2);
        }
        ds4_gpu_tensor_free(x1); ds4_gpu_tensor_free(x2); ds4_gpu_tensor_free(i1); ds4_gpu_tensor_free(i2);
        ds4_gpu_tensor_free(h1); ds4_gpu_tensor_free(h2); ds4_gpu_tensor_free(rf32); free_wholes(); *cases += 1;
    }
    unsetenv("DS4_QWEN4_HC_NORM_REUSE");
    {
        ds4_gpu_tensor *o = tf(ne, blk), *in = tf(ni, inj), *rf32 = tf(ns, sf), *rb16 = tb(ns, sb);
        const int a1 = ds4_gpu_qwen4_hc_combine_tensor(rf32, o, in, T, QE, HC), a2 = ds4_gpu_qwen4_hc_combine_tensor(rb16, o, in, T, QE, HC);
        if (!a1 || !a2) { printf("FAIL Qwen combine rows %u: refused (%d, %d)\n", T, a1, a2); g_failures++; }
        else { float *f = rf(rf32, ns); uint16_t *h = rb(rb16, ns); rounded("Qwen combine", T, f, h, ns); free(f); free(h); }
        ds4_gpu_tensor_free(o); ds4_gpu_tensor_free(in); ds4_gpu_tensor_free(rf32); free_wholes(); *cases += 1;
    }
    {
        const uint32_t slots = 10u, stride = 11u;
        const uint64_t np = (uint64_t)T * stride * QE;
        float *part = malloc(np * sizeof(float)), *wts = malloc((uint64_t)T * slots * sizeof(float)), *sg = malloc((uint64_t)T * sizeof(float));
        for (uint64_t i = 0; i < np; i++) part[i] = rnd();
        for (uint64_t i = 0; i < (uint64_t)T * slots; i++) wts[i] = 0.1f + 0.05f * rnd();
        for (uint32_t i = 0; i < T; i++) sg[i] = rnd();
        ds4_gpu_tensor *pt = tf(np, part), *wt = tf((uint64_t)T * slots, wts), *g = tf(T, sg), *in = tf(ni, inj);
        ds4_gpu_tensor *o1 = tf(ne, NULL), *o2 = tf(ne, NULL), *rf32 = tf(ns, sf), *rb16 = tb(ns, sb);
        const int a1 = ds4_gpu_core_moe_reduce_tensor(o1, pt, wt, g, NULL, rf32, in, T, slots, stride, QE, HC);
        const int a2 = ds4_gpu_core_moe_reduce_tensor(o2, pt, wt, g, NULL, rb16, in, T, slots, stride, QE, HC);
        if (!a1 || !a2) { printf("FAIL Qwen MoE reduce rows %u: refused (%d, %d)\n", T, a1, a2); g_failures++; }
        else {
            float *f1 = rf(o1, ne), *f2 = rf(o2, ne), *f = rf(rf32, ns); uint16_t *h = rb(rb16, ns);
            same_f("Qwen MoE reduce", T, f1, f2, ne); rounded("Qwen MoE reduce's R", T, f, h, ns);
            free(f1); free(f2); free(f); free(h);
        }
        ds4_gpu_tensor_free(pt); ds4_gpu_tensor_free(wt); ds4_gpu_tensor_free(g); ds4_gpu_tensor_free(in);
        ds4_gpu_tensor_free(o1); ds4_gpu_tensor_free(o2); ds4_gpu_tensor_free(rf32); free_wholes();
        free(part); free(wts); free(sg); *cases += 1;
    }
    {
        float *key = malloc(ns * sizeof(float)), *val = malloc(ne * sizeof(float));
        for (uint64_t i = 0; i < ns; i++) key[i] = rnd();
        for (uint64_t i = 0; i < ne; i++) val[i] = rnd();
        ds4_gpu_tensor *k = tf(ns, key), *v = tf(ne, val), *g1 = tf(ns, NULL), *g2 = tf(ns, NULL), *n1 = tf(ns, NULL), *n2 = tf(ns, NULL);
        ds4_gpu_tensor *rf32 = tf(ns, sf), *rb16 = tb(ns, sb);
        const int a1 = ds4_gpu_qwen4_ple_gate_tensor(g1, n1, rf32, k, v, g_qmap, g_qmap_bytes, g_q_gk, g_q_gq, g_q_gc, T, QE, HC, 1e-6f);
        const int a2 = ds4_gpu_qwen4_ple_gate_tensor(g2, n2, rb16, k, v, g_qmap, g_qmap_bytes, g_q_gk, g_q_gq, g_q_gc, T, QE, HC, 1e-6f);
        if (!a1 || !a2) { printf("FAIL Qwen PLE gate rows %u: refused (%d, %d)\n", T, a1, a2); g_failures++; }
        else {
            float *f1 = rf(g1, ns), *f2 = rf(g2, ns), *m1 = rf(n1, ns), *m2 = rf(n2, ns);
            same_f("Qwen PLE gate", T, f1, f2, ns); same_f("Qwen PLE gate's norm", T, m1, m2, ns);
            free(f1); free(f2); free(m1); free(m2);
        }
        const uint64_t nh = (uint64_t)(QK - 1u) * QDIL * QD;
        ds4_gpu_tensor *hs1 = tf(nh, NULL), *hs2 = tf(nh, NULL);
        float *z = calloc(nh, sizeof(float));
        ds4_gpu_tensor_write(hs1, 0, z, nh * sizeof(float)); ds4_gpu_tensor_write(hs2, 0, z, nh * sizeof(float));
        const int c1 = ds4_gpu_qwen4_ple_conv_tensor(rf32, g1, n1, hs1, g_qmap, g_qmap_bytes, g_q_conv, 1u, T, QD, QK, QDIL,
                                                     NULL, UINT32_MAX, NULL, UINT32_MAX, NULL, UINT32_MAX);
        const int c2 = ds4_gpu_qwen4_ple_conv_tensor(rb16, g1, n1, hs2, g_qmap, g_qmap_bytes, g_q_conv, 1u, T, QD, QK, QDIL,
                                                     NULL, UINT32_MAX, NULL, UINT32_MAX, NULL, UINT32_MAX);
        if (!c1 || !c2) { printf("FAIL Qwen PLE conv rows %u: refused (%d, %d)\n", T, c1, c2); g_failures++; }
        else {
            float *f = rf(rf32, ns); uint16_t *h = rb(rb16, ns); near_rounded("Qwen PLE conv", T, f, h, ns, QD);
            float *q1 = rf(hs1, nh), *q2 = rf(hs2, nh); same_f("Qwen PLE conv's history", T, q1, q2, nh);
            free(f); free(h); free(q1); free(q2);
        }
        ds4_gpu_tensor_free(k); ds4_gpu_tensor_free(v); ds4_gpu_tensor_free(g1); ds4_gpu_tensor_free(g2);
        ds4_gpu_tensor_free(n1); ds4_gpu_tensor_free(n2); ds4_gpu_tensor_free(hs1); ds4_gpu_tensor_free(hs2);
        ds4_gpu_tensor_free(rf32); free_wholes(); free(key); free(val); free(z); *cases += 2;
    }
    if (T >= 32u) {
        int32_t *tok = malloc((uint64_t)T * sizeof(int32_t));
        for (uint32_t i = 0; i < T; i++) tok[i] = (int32_t)((uint32_t)(rnd() * 1e6f + 2e6f) % QVOCAB);
        ds4_gpu_tensor *tk = ds4_gpu_tensor_alloc((uint64_t)T * sizeof(int32_t));
        ds4_gpu_tensor_write(tk, 0, tok, (uint64_t)T * sizeof(int32_t));
        ds4_gpu_tensor *of = tf(ns, NULL), *ob = tb(ns, NULL);
        const int a1 = ds4_gpu_embed_tokens_hc_bf16_tensor(of, tk, g_qmap, g_qmap_bytes, g_q_embd, QVOCAB, T, QE, HC);
        const int a2 = ds4_gpu_embed_tokens_hc_bf16_tensor(ob, tk, g_qmap, g_qmap_bytes, g_q_embd, QVOCAB, T, QE, HC);
        if (!a1 || !a2) { printf("FAIL Qwen embedding rows %u: refused (%d, %d)\n", T, a1, a2); g_failures++; }
        else { float *f = rf(of, ns); uint16_t *h = rb(ob, ns); rounded("Qwen embedding", T, f, h, ns); free(f); free(h); }
        ds4_gpu_tensor_free(tk); ds4_gpu_tensor_free(of); free_wholes(); free(tok); *cases += 1;
    }
    free(sb); free(sf); free(blk); free(inj);
}

static void handoff(void) {
    enum { N = 4096 };
    uint16_t *halves = malloc(N * sizeof(halves[0]));
    float *src = malloc(N * sizeof(src[0])), *back = malloc(N * sizeof(back[0]));
    for (int i = 0; i < N; i++) {
        do halves[i] = (uint16_t)(g_rng = g_rng * 6364136223846793005ull + 1442695040888963407ull);
        while ((halves[i] & 0x7c00u) == 0x7c00u);
        src[i] = bf16_f(halves[i]);
    }
    ds4_gpu_tensor *stream = tb(N, halves);
    const int w = ds4_gpu_tensor_write_stream_f32(stream, 0, src, N);
    uint16_t *written = rb(stream, N);
    const int r = ds4_gpu_tensor_read_stream_f32(stream, 0, back, N);
    uint64_t bad = 0;
    for (int i = 0; w && r && i < N; i++) {
        if (written[i] != halves[i] || memcmp(&back[i], &src[i], 4) != 0) bad++;
    }
    if (!w || !r || bad) {
        printf("FAIL hand-off: %s, %llu of %d stream values do not round-trip\n",
               !w ? "write refused" : !r ? "read refused" : "a value differs", (unsigned long long)bad, N);
        g_failures++;
    }
    free(written); free_wholes();
    ds4_gpu_tensor *off = tb(N, halves);
    const int at = 7, n = 33;
    uint16_t head[at];
    if (!ds4_gpu_tensor_read(off, 0, head, sizeof(head))) { printf("FAIL hand-off: read refused\n"); g_failures++; }
    const int w2 = ds4_gpu_tensor_write_stream_f32(off, at, src, n);
    const int r2 = ds4_gpu_tensor_read_stream_f32(off, at, back, n);
    uint16_t kept[at];
    if (!ds4_gpu_tensor_read(off, 0, kept, sizeof(kept))) { printf("FAIL hand-off: read refused\n"); g_failures++; }
    if (!w2 || !r2 || memcmp(kept, head, sizeof(head)) != 0 || memcmp(back, src, (uint64_t)n * 4u) != 0) {
        printf("FAIL hand-off: an offset's rows do not round-trip, or the stream before them moved\n");
        g_failures++;
    }
    free_wholes();
    ds4_gpu_tensor *plain = tf(N, src);
    const int r3 = ds4_gpu_tensor_read_stream_f32(plain, 0, back, N);
    float *odd = malloc(N * sizeof(odd[0]));
    for (int i = 0; i < N; i++) odd[i] = rnd() * 1.0e-3f;
    const int w3 = ds4_gpu_tensor_write_stream_f32(plain, 0, odd, N);
    float *raw = rf(plain, N);
    if (!r3 || memcmp(back, src, (uint64_t)N * 4u) != 0 || !w3 || memcmp(raw, odd, (uint64_t)N * 4u) != 0) {
        printf("FAIL hand-off: a tensor that is not a stream did not read and write raw floats\n");
        g_failures++;
    }
    free(raw); free(odd); ds4_gpu_tensor_free(plain);
    const float tie = 1.0f + 1.0f / 512.0f, up = 1.0f + 3.0f / 512.0f, nan = NAN;
    const float three[3] = {tie, up, nan};
    float three_back[3] = {0.0f, 0.0f, 0.0f};
    ds4_gpu_tensor *small = tb(3, NULL);
    if (!ds4_gpu_tensor_write_stream_f32(small, 0, three, 3) ||
        !ds4_gpu_tensor_read_stream_f32(small, 0, three_back, 3) ||
        three_back[0] != 1.0f || three_back[1] != 1.0f + 1.0f / 128.0f || !isnan(three_back[2])) {
        printf("FAIL hand-off: a value between two bfloats did not narrow to the nearest, ties to even, or a NaN "
               "did not stay one (%.9g, %.9g, %.9g)\n", three_back[0], three_back[1], three_back[2]);
        g_failures++;
    }
    free_wholes();
    free(halves); free(src); free(back);
}

int main(void) {
    if (!ds4_gpu_init()) { printf("FAIL: GPU init\n"); return 1; }
    handoff();
    build_map();
    if (!ds4_gpu_set_model_map(g_map, g_map_bytes)) { printf("FAIL: GPU init\n"); return 1; }
    static const uint32_t rows_list[] = {33, 968, 2048, 4096};
    uint32_t cases = 0;
    for (uint32_t i = 0; i < sizeof(rows_list) / sizeof(rows_list[0]); i++) one(rows_list[i], &cases);
    build_qmap();
    static const uint32_t qrows[] = {33, 968, 4096};
    for (uint32_t i = 0; i < sizeof(qrows) / sizeof(qrows[0]); i++) qwen_one(qrows[i], &cases);
    printf("%s: %u cases\n", g_failures ? "FAILED" : "ok", cases);
    return g_failures ? 1 : 0;
}

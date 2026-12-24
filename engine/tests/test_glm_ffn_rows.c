#define _DARWIN_C_SOURCE
#include "ds4_gpu.h"
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <time.h>

bool ds4_log_is_tty(FILE *fp) {
    (void)fp;
    return false;
}

enum { D = 6144, E = 256, USED = 8, F = 2048, RMAX = 8, Q8 = 8 };
typedef struct { uint16_t d; int8_t qs[32]; } q8_block;

static uint32_t g_rng = 0x9e3779b9u;
static uint32_t rnd(void) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    return g_rng;
}
static float urandf(void) { return (float)(rnd() >> 8) / 8388608.0f - 1.0f; }

static uint64_t parted(const ds4_gpu_tensor *a, const ds4_gpu_tensor *b, uint64_t n, size_t width) {
    void *x = malloc(n * width), *y = malloc(n * width);
    uint64_t bad = 0;
    if (!x || !y || !ds4_gpu_tensor_read(a, 0, x, n * width) || !ds4_gpu_tensor_read(b, 0, y, n * width)) bad = n;
    else for (uint64_t i = 0; i < n; i++) bad += memcmp((char *)x + i * width, (char *)y + i * width, width) != 0;
    free(x); free(y);
    return bad;
}

static ds4_gpu_tensor *alloc_poisoned(uint64_t n) {
    ds4_gpu_tensor *t = ds4_gpu_tensor_alloc(n * 4);
    if (t) ds4_gpu_tensor_fill_f32(t, NAN, n);
    return t;
}

typedef struct { uint8_t scales[16], qs[64]; uint16_t d, dmin; } q2k_block;
typedef struct { uint16_t d, dmin; uint8_t scales[12], qs[128]; } q4k_block;

static int routed_share(const uint32_t *shares, const char *what) {
    enum { RD = 6144, RH = 2048, RE = 256, RNS = 8, ROWS = 8 };
    const uint32_t gate_type = 10, down_type = 12;
    const uint64_t gate_row = RD / 256 * sizeof(q2k_block), down_row = RH / 256 * sizeof(q4k_block);
    const uint64_t gate_expert = (uint64_t)RH * gate_row, down_expert = (uint64_t)RD * down_row;
    const uint64_t tensor = (uint64_t)RE * gate_expert;
    const uint64_t bytes = 2 * tensor + (uint64_t)RE * down_expert;
    void *model = NULL;
    if (posix_memalign(&model, getpagesize(), bytes)) return 0;
    uint32_t *words = model;
    for (uint64_t i = 0; i < bytes / 4; i++) words[i] = rnd();
    for (int w = 0; w < 3; w++) {
        const uint64_t at = (uint64_t)w * tensor, span = w < 2 ? tensor : (uint64_t)RE * down_expert;
        const uint64_t blk = w < 2 ? sizeof(q2k_block) : sizeof(q4k_block);
        for (uint64_t j = 0; j < span / blk; j++) {
            uint16_t *dd = (uint16_t *)((char *)model + at + j * blk +
                                        (blk == sizeof(q4k_block) ? 0 : blk - 4));
            dd[0] = (uint16_t)(0x2000u | (rnd() & 0x3ffu));
            dd[1] = (uint16_t)(0x2000u | (rnd() & 0x3ffu));
        }
    }
    int32_t ids[ROWS * RNS];
    float weights[ROWS * RNS];
    const int32_t pool[] = {0, 3, 7, 11, 19, 64, 101, 127, 150, 163, 201, 230, 255};
    for (uint32_t r = 0; r < ROWS; r++) for (int s = 0; s < RNS; s++) {
        ids[r * RNS + s] = pool[(r * 5 + s * 3) % 13];
        weights[r * RNS + s] = (s + 1) / 37.0f + r / 101.0f;
    }
    for (uint32_t r = 0; r < ROWS; r++) for (int s = 1; s < RNS; s++) for (int q = 0; q < s; q++)
        if (ids[r * RNS + s] == ids[r * RNS + q]) ids[r * RNS + s] = (ids[r * RNS + s] + 17 * (s + 1)) % RE;
    float *x = malloc((uint64_t)ROWS * RD * 4), *one = malloc((uint64_t)ROWS * RD * 4);
    float *whole = malloc((uint64_t)ROWS * RD * 4), *act = malloc((uint64_t)ROWS * RD * 4);
    float *part[2] = {malloc((uint64_t)ROWS * RD * 4), malloc((uint64_t)ROWS * RD * 4)};
    ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc((uint64_t)ROWS * RD * 4);
    ds4_gpu_tensor *it = ds4_gpu_tensor_alloc(sizeof(ids));
    ds4_gpu_tensor *wt = ds4_gpu_tensor_alloc(sizeof(weights));
    ds4_gpu_tensor *gate = ds4_gpu_tensor_alloc((uint64_t)ROWS * RNS * RH * 4);
    ds4_gpu_tensor *up = ds4_gpu_tensor_alloc((uint64_t)ROWS * RNS * RH * 4);
    ds4_gpu_tensor *mid = ds4_gpu_tensor_alloc((uint64_t)ROWS * RNS * RH * 4);
    ds4_gpu_tensor *down = ds4_gpu_tensor_alloc((uint64_t)ROWS * RD * 4);
    ds4_gpu_tensor *out = ds4_gpu_tensor_alloc((uint64_t)ROWS * RD * 4);
    int ok = model && x && one && whole && act && part[0] && part[1] &&
             xt && it && wt && gate && up && mid && down && out;
    for (uint64_t i = 0; i < (uint64_t)ROWS * RD && ok; i++)
        x[i] = urandf() * 2.0f + urandf() * 1.0e-3f;
    ok = ok && ds4_gpu_set_model_map(model, bytes) &&
         ds4_gpu_tensor_write(xt, 0, x, (uint64_t)ROWS * RD * 4) &&
         ds4_gpu_tensor_write(it, 0, ids, sizeof(ids)) &&
         ds4_gpu_tensor_write(wt, 0, weights, sizeof(weights));
    uint64_t bad = 0, values = 0;
    ds4_gpu_core_moe_pair_take_split(true);
    ds4_gpu_core_moe_pair_take_q2(true);
    for (uint32_t r = 0; r < ROWS && ok; r++) {
        ds4_gpu_tensor *xr = ds4_gpu_tensor_view(xt, (uint64_t)r * RD * 4, (uint64_t)RD * 4);
        ds4_gpu_tensor *ir = ds4_gpu_tensor_view(it, (uint64_t)r * RNS * 4, (uint64_t)RNS * 4);
        ds4_gpu_tensor *wr = ds4_gpu_tensor_view(wt, (uint64_t)r * RNS * 4, (uint64_t)RNS * 4);
        ok = xr && ir && wr && ds4_gpu_tensor_fill_f32(out, NAN, (uint64_t)ROWS * RD) &&
             ds4_gpu_routed_moe_one_tensor(out, gate, up, mid, down, model, bytes, 0, tensor, 2 * tensor,
                 gate_type, down_type, gate_expert, gate_row, down_expert, down_row, RD, RH, RD,
                 ir, wr, RE, RNS, 0.0f, xr, NULL, 3, true) &&
             ds4_gpu_tensor_read(out, 0, whole + (uint64_t)r * RD, (uint64_t)RD * 4);
        ds4_gpu_tensor_free(xr); ds4_gpu_tensor_free(ir); ds4_gpu_tensor_free(wr);
    }
    for (uint32_t rank = 0; rank < 2 && ok; rank++) {
        ok = ds4_gpu_tp_init(rank, 2, NULL, 0, 0, 0, NULL, NULL) != 0;
        ds4_gpu_tp_set_expert_shares(shares, 2);
        for (uint32_t r = 0; r < ROWS && ok; r++) {
            ds4_gpu_tensor *xr = ds4_gpu_tensor_view(xt, (uint64_t)r * RD * 4, (uint64_t)RD * 4);
            ds4_gpu_tensor *ir = ds4_gpu_tensor_view(it, (uint64_t)r * RNS * 4, (uint64_t)RNS * 4);
            ds4_gpu_tensor *wr = ds4_gpu_tensor_view(wt, (uint64_t)r * RNS * 4, (uint64_t)RNS * 4);
            ok = xr && ir && wr && ds4_gpu_tensor_fill_f32(out, NAN, (uint64_t)ROWS * RD) &&
                 ds4_gpu_routed_moe_one_tensor(out, gate, up, mid, down, model, bytes, 0, tensor, 2 * tensor,
                     gate_type, down_type, gate_expert, gate_row, down_expert, down_row, RD, RH, RD,
                     ir, wr, RE, RNS, 0.0f, xr, NULL, 3, true) &&
                 ds4_gpu_tensor_read(out, 0, one + (uint64_t)r * RD, (uint64_t)RD * 4);
            ds4_gpu_tensor_free(xr); ds4_gpu_tensor_free(ir); ds4_gpu_tensor_free(wr);
        }
        if (ok) memcpy(part[rank], one, (uint64_t)ROWS * RD * 4);
        for (uint32_t n = 1; n <= ROWS && ok; n++) {
            bool half_mid = false;
            ok = ds4_gpu_tensor_fill_f32(mid, NAN, (uint64_t)ROWS * RNS * RH) &&
                 ds4_gpu_tensor_fill_f32(out, NAN, (uint64_t)ROWS * RD) &&
                 ds4_gpu_routed_moe_batch_tensor(out, gate, up, mid, down, model, bytes, 0, tensor, 2 * tensor,
                     gate_type, down_type, gate_expert, gate_row, down_expert, down_row, RD, RH, RD,
                     it, wt, RE, RNS, 0.0f, xt, 3, n, &half_mid, true) &&
                 ds4_gpu_tensor_read(out, 0, act, (uint64_t)ROWS * RD * 4);
            uint32_t row_bad = 0;
            for (uint64_t j = 0; j < (uint64_t)n * RD && ok; j++) {
                values++;
                if (!(isfinite(act[j]) && act[j] == one[j])) {
                    if (!row_bad)
                        fprintf(stderr,
                                "GLM-5.3 share %s rank %u batch rows=%u: row %llu index %llu "
                                "one-row %.9g batch %.9g\n",
                                what, rank, n, (unsigned long long)(j / RD),
                                (unsigned long long)(j % RD), one[j], act[j]);
                    row_bad++;
                }
            }
            bad += row_bad;
            fprintf(stderr, "GLM-5.3 share %s rank %u batch rows=%u against the one-row partial: %s\n",
                    what, rank, n, ok && !row_bad ? "PASS (bit for bit)" : "FAIL");
        }
        ds4_gpu_tp_shutdown();
    }
    ds4_gpu_tp_set_expert_shares(NULL, 0);
    if (ok) {
        for (uint32_t r = 0; r < ROWS; r++) {
            double mag = 0.0, err = 0.0;
            for (uint32_t d = 0; d < RD; d++) {
                const uint64_t i = (uint64_t)r * RD + d;
                const double s = (double)part[0][i] + (double)part[1][i];
                if (!isfinite(s)) { err = INFINITY; break; }
                if (fabs(whole[i]) > mag) mag = fabs(whole[i]);
                if (fabs(s - whole[i]) > err) err = fabs(s - whole[i]);
            }
            if (!(err <= 1e-3 * mag + 1e-6)) {
                fprintf(stderr, "GLM-5.3 share %s: row %u, rank 0 + rank 1 is off the whole by %.4g "
                                "against magnitude %.4g\n", what, r, err, mag);
                bad++;
            }
            values++;
        }
    }
    fprintf(stderr, "GLM-5.3 share %s, rows 1-8 against the one-row partial and the pair against the whole: "
                    "%llu of %llu values parted: %s\n", what, (unsigned long long)bad,
            (unsigned long long)values, ok && values && !bad ? "PASS" : "FAIL");
    ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(it); ds4_gpu_tensor_free(wt);
    ds4_gpu_tensor_free(gate); ds4_gpu_tensor_free(up); ds4_gpu_tensor_free(mid);
    ds4_gpu_tensor_free(down); ds4_gpu_tensor_free(out);
    free(x); free(one); free(whole); free(act); free(part[0]); free(part[1]); free(model);
    ds4_gpu_core_moe_pair_take_split(false);
    ds4_gpu_core_moe_pair_take_q2(false);
    return ok && values && !bad;
}

static double monotonic_seconds(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec / 1e9;
}

enum { TREPS = 9, TCALLS = 16, TROWS = 4 };
typedef int (*timed_call)(void *ud);

static double median_us(timed_call call, void *ud) {
    double us[TREPS] = {0};
    for (int rep = -1; rep < TREPS; rep++) {
        if (!ds4_gpu_synchronize() || !ds4_gpu_begin_commands()) return -1.0;
        const double begin = monotonic_seconds();
        int ok = 1;
        for (int c = 0; c < TCALLS && ok; c++) ok = call(ud) != 0;
        ok = ds4_gpu_end_commands() && ds4_gpu_synchronize() && ok;
        if (!ok) return -1.0;
        if (rep >= 0) us[rep] = (monotonic_seconds() - begin) * 1e6 / TCALLS;
    }
    for (int a = 1; a < TREPS; a++)
        for (int b = a; b > 0 && us[b] < us[b - 1]; b--) {
            const double t = us[b];
            us[b] = us[b - 1];
            us[b - 1] = t;
        }
    return us[TREPS / 2];
}

static void q8_fill(void *at, uint64_t bytes) {
    static const uint16_t scales[] = {0x2000, 0x2155, 0x1e66, 0x2312};
    for (uint64_t off = 0; off + sizeof(q8_block) <= bytes; off += sizeof(q8_block)) {
        q8_block *b = (q8_block *)((char *)at + off);
        b->d = scales[(off / sizeof(q8_block)) % 4];
        for (int j = 0; j < 32; j++) b->qs[j] = (int8_t)((int)(rnd() % 255) - 127);
    }
}

static int write_rows(ds4_gpu_tensor *x, float *h, uint64_t count) {
    for (uint64_t i = 0; i < count; i++) h[i] = urandf() * 2.0f + urandf() * 1.0e-3f;
    return ds4_gpu_tensor_write(x, 0, h, count * 4);
}

typedef struct {
    ds4_gpu_tensor *a, *b, *x;
    const void *model;
    uint64_t bytes, off_b;
    uint32_t in, na, nb, n;
} pair_call;

static int q8_pair_fused(void *ud) {
    const pair_call *c = ud;
    return ds4_gpu_matmul_q8_0_pair_rows_tensor(c->a, c->b, c->model, c->bytes, 0, c->off_b,
                                                c->in, c->na, c->nb, c->x, c->n);
}

static int q8_pair_split(void *ud) {
    const pair_call *c = ud;
    return ds4_gpu_matmul_quant_tensor(c->a, c->model, c->bytes, 0, Q8, c->in, c->na, c->x, c->n) &&
           ds4_gpu_matmul_quant_tensor(c->b, c->model, c->bytes, c->off_b, Q8, c->in, c->nb, c->x, c->n);
}

static int bf16_pair_fused(void *ud) {
    const pair_call *c = ud;
    return ds4_gpu_core_matmul_bf16_pair_rows(c->a, c->b, c->model, c->bytes, 0, c->off_b,
                                              c->in, c->na, c->x, c->n);
}

static int bf16_one_fused(void *ud) {
    const pair_call *c = ud;
    const ds4_gpu_matvec_item kg[2] = {
        { c->a, 0,        c->in, c->na, c->x },
        { c->b, c->off_b, c->in, c->nb, c->x },
    };
    return ds4_gpu_core_matmul_bf16_multi_decode_tensor(kg, 2, c->model, c->bytes);
}

static int bf16_pair_split(void *ud) {
    const pair_call *c = ud;
    return ds4_gpu_core_matmul_bf16(c->a, c->model, c->bytes, 0, c->in, c->na, c->x, c->n) &&
           ds4_gpu_core_matmul_bf16(c->b, c->model, c->bytes, c->off_b, c->in, c->nb, c->x, c->n);
}

static int pair_rows_check(const char *what, timed_call fused, timed_call split, const void *model, uint64_t bytes,
                           uint64_t off_b, uint32_t in, uint32_t na, uint32_t nb, uint32_t n_first, uint32_t n_last,
                           int rounds) {
    ds4_gpu_tensor *x = ds4_gpu_tensor_alloc((uint64_t)RMAX * in * 4);
    ds4_gpu_tensor *fa = alloc_poisoned((uint64_t)RMAX * na), *fb = alloc_poisoned((uint64_t)RMAX * nb);
    ds4_gpu_tensor *sa = alloc_poisoned((uint64_t)RMAX * na), *sb = alloc_poisoned((uint64_t)RMAX * nb);
    float *h = malloc((uint64_t)RMAX * in * 4);
    int ok = x && fa && fb && sa && sb && h;
    uint64_t bad = 0, values = 0, taken = 0, calls = 0;
    for (int round = 0; round < rounds && ok; round++) {
        for (uint32_t n = n_first; n <= n_last && ok; n++) {
            pair_call f = {fa, fb, x, model, bytes, off_b, in, na, nb, n};
            pair_call s = {sa, sb, x, model, bytes, off_b, in, na, nb, n};
            ok = write_rows(x, h, (uint64_t)n * in) &&
                 ds4_gpu_tensor_fill_f32(fa, NAN, (uint64_t)RMAX * na) &&
                 ds4_gpu_tensor_fill_f32(fb, NAN, (uint64_t)RMAX * nb) &&
                 ds4_gpu_tensor_fill_f32(sa, NAN, (uint64_t)RMAX * na) &&
                 ds4_gpu_tensor_fill_f32(sb, NAN, (uint64_t)RMAX * nb) &&
                 ds4_gpu_begin_commands();
            if (!ok) break;
            const int took = fused(&f);
            const int ran = split(&s);
            ok = ds4_gpu_end_commands() && ran;
            calls++;
            if (!ok || !took) continue;
            taken++;
            bad += parted(fa, sa, (uint64_t)n * na, 4) + parted(fb, sb, (uint64_t)n * nb, 4);
            values += (uint64_t)n * (na + nb);
        }
    }
    const uint32_t tn = n_last < TROWS ? n_last : TROWS;
    pair_call f = {fa, fb, x, model, bytes, off_b, in, na, nb, tn};
    pair_call s = {sa, sb, x, model, bytes, off_b, in, na, nb, tn};
    const double fused_us = ok && taken ? median_us(fused, &f) : -1.0;
    const double split_us = ok ? median_us(split, &s) : -1.0;
    const int pass = ok && calls && taken == calls && values && !bad;
    fprintf(stderr, "GLM-5.3 Flash %s (%u -> %u and %u), rows %u-%u, %llu of %llu calls taken: "
                    "%llu of %llu values parted from the separate dispatches: %s\n",
            what, in, na, nb, n_first, n_last, (unsigned long long)taken, (unsigned long long)calls,
            (unsigned long long)bad, (unsigned long long)values, pass ? "PASS (bit for bit)" : "FAIL");
    fprintf(stderr, "GLM-5.3 Flash %s at %u rows: fused %.1f us, unfused %.1f us a call "
                    "(medians of %d batches of %d calls)\n", what, tn, fused_us, split_us, TREPS, TCALLS);
    ds4_gpu_tensor_free(x); ds4_gpu_tensor_free(fa); ds4_gpu_tensor_free(fb);
    ds4_gpu_tensor_free(sa); ds4_gpu_tensor_free(sb);
    free(h);
    return pass;
}

static int check_qkv_rows(void) {
    enum { IN = 4096, QA = 1536, KV_MAX = 576 };
    static const uint32_t kv_dims[] = {512, KV_MAX};
    const uint64_t row = (uint64_t)IN / 32 * sizeof(q8_block);
    const uint64_t off_b = QA * row, used = off_b + KV_MAX * row;
    const uint64_t bytes = (used + 16383) / 16384 * 16384;
    void *model = NULL;
    if (posix_memalign(&model, getpagesize(), bytes)) return 0;
    memset(model, 0, bytes);
    q8_fill(model, used);
    int pass = ds4_gpu_set_model_map(model, bytes);
    for (unsigned k = 0; k < sizeof(kv_dims) / sizeof(*kv_dims); k++)
        pass = pair_rows_check("verify rows q_a and kv in one dispatch", q8_pair_fused, q8_pair_split,
                               model, bytes, off_b, IN, QA, kv_dims[k], 2, RMAX, 6) && pass;
    free(model);
    return pass;
}

static int check_indexer_pair(void) {
    enum { IN = 4096, OUT = 128 };
    const uint64_t off_b = (uint64_t)IN * OUT * 2, used = 2 * off_b;
    const uint64_t bytes = (used + 16383) / 16384 * 16384;
    void *model = NULL;
    if (posix_memalign(&model, getpagesize(), bytes)) return 0;
    memset(model, 0, bytes);
    uint16_t *w = model;
    for (uint64_t i = 0; i < used / 2; i++) {
        const float v = urandf() * 0.05f;
        uint32_t u;
        memcpy(&u, &v, 4);
        w[i] = (uint16_t)(u >> 16);
    }
    int pass = ds4_gpu_set_model_map(model, bytes);
    pass = pass && pair_rows_check("verify rows indexer key and gate in one dispatch", bf16_pair_fused,
                                   bf16_pair_split, model, bytes, off_b, IN, OUT, OUT, 2, RMAX, 6);
    pass = pair_rows_check("decode's indexer key and gate in one dispatch", bf16_one_fused, bf16_pair_split,
                           model, bytes, off_b, IN, OUT, OUT, 1, 1, 48) && pass;
    free(model);
    return pass;
}

typedef struct {
    ds4_gpu_tensor *tok, *logits, *partials;
    uint32_t v, n;
} argmax_call;

static int argmax_fused(void *ud) {
    const argmax_call *c = ud;
    return ds4_gpu_core_argmax_rows_tensor(c->tok, c->logits, c->v, c->n);
}

static int argmax_split(void *ud) {
    const argmax_call *c = ud;
    int ok = 1;
    for (uint32_t r = 0; r < c->n && ok; r++) {
        ds4_gpu_tensor *row = ds4_gpu_tensor_view(c->logits, (uint64_t)r * c->v * 4, (uint64_t)c->v * 4);
        ds4_gpu_tensor *slot = ds4_gpu_tensor_view(c->tok, (uint64_t)r * 4, 4);
        ok = row && slot && ds4_gpu_core_argmax_tensor(slot, c->partials, row, c->v) != 0;
        ds4_gpu_tensor_free(row);
        ds4_gpu_tensor_free(slot);
    }
    return ok;
}

enum { ARGMAX_KINDS = 13 };

static bool argmax_row(float *v, uint32_t n, int kind, uint32_t salt) {
    const uint32_t a = (salt * 2654435761u) % (n - 8192u), b = a + 1024u, c = a + 4097u;
    const uint32_t nan_bits = 0xffc12345u;
    for (uint32_t i = 0; i < n; i++) v[i] = urandf() * 8.0f;
    switch (kind) {
    case 1: v[a] = v[b] = v[c] = 9.5f; return true;
    case 2: for (uint32_t i = 0; i < n; i++) v[i] = 1.25f; return true;
    case 3: v[n - 1u] = v[n - 2u] = v[c] = 11.0f; return true;
    case 4:
        v[a] = NAN;
        v[0] = NAN;
        memcpy(&v[n - 1u], &nan_bits, 4);
        v[b] = v[c] = 9.5f;
        return true;
    case 5: v[a] = -INFINITY; v[b] = v[c] = INFINITY; return true;
    case 6: for (uint32_t i = 0; i < n; i++) v[i] = (i & 1u) ? 0.0f : -0.0f; return true;
    case 7: for (uint32_t i = 0; i < n; i++) v[i] = -3.0e30f; v[77] = -2.0e30f; return false;
    case 8: for (uint32_t i = 0; i < n; i++) v[i] = -INFINITY; return true;
    case 9: for (uint32_t i = 0; i < n; i++) v[i] = NAN; return false;
    case 10: for (uint32_t i = 0; i < n; i++) v[i] = -INFINITY; v[9] = -1.0e30f; return false;
    case 11:
        for (uint32_t i = 0; i < n; i++) v[i] = -fabsf(v[i]) - 1.0f;
        v[a] = v[a + 1u] = v[b] = -0.5f;
        return true;
    case 12: v[0] = v[n - 1u] = 12.0f; return true;
    default: return false;
    }
}

static int check_argmax_rows(void) {
    enum { V = 154880 };
    ds4_gpu_tensor *logits = ds4_gpu_tensor_alloc((uint64_t)RMAX * V * 4);
    ds4_gpu_tensor *tf = alloc_poisoned(RMAX), *ts = alloc_poisoned(RMAX);
    ds4_gpu_tensor *partials = ds4_gpu_tensor_alloc((uint64_t)(V + 4095) / 4096 * 8);
    float *h = malloc((uint64_t)RMAX * V * 4);
    int ok = logits && tf && ts && partials && h;
    uint64_t bad = 0, values = 0, ties = 0;
    for (int kind = 0; kind < ARGMAX_KINDS && ok; kind++) {
        for (uint32_t n = 1; n <= RMAX && ok; n++) {
            for (uint32_t r = 0; r < n; r++)
                ties += argmax_row(h + (uint64_t)r * V, V, (kind + (int)r) % ARGMAX_KINDS,
                                   (uint32_t)kind * 131u + n * 17u + r);
            argmax_call f = {tf, logits, partials, V, n}, s = {ts, logits, partials, V, n};
            int32_t got_f[RMAX], got_s[RMAX];
            ok = ds4_gpu_tensor_write(logits, 0, h, (uint64_t)n * V * 4) &&
                 ds4_gpu_tensor_fill_f32(tf, NAN, RMAX) && ds4_gpu_tensor_fill_f32(ts, NAN, RMAX) &&
                 ds4_gpu_begin_commands();
            if (!ok) break;
            const int took = argmax_fused(&f);
            const int ran = argmax_split(&s);
            ok = ds4_gpu_end_commands() && took && ran &&
                 ds4_gpu_tensor_read(tf, 0, got_f, (uint64_t)n * 4) &&
                 ds4_gpu_tensor_read(ts, 0, got_s, (uint64_t)n * 4);
            for (uint32_t r = 0; r < n && ok; r++) {
                values++;
                if (got_f[r] == got_s[r]) continue;
                if (!bad)
                    fprintf(stderr, "GLM-5.3 Flash verify head argmax rows=%u row %u (kind %d): one dispatch %d, "
                                    "a row at a time %d\n", n, r, (kind + (int)r) % ARGMAX_KINDS,
                            (int)got_f[r], (int)got_s[r]);
                bad++;
            }
        }
    }
    static const uint32_t timed_rows[] = {2, 4, 8};
    double fused_us[3] = {-1.0, -1.0, -1.0}, split_us[3] = {-1.0, -1.0, -1.0};
    for (unsigned k = 0; k < 3 && ok; k++) {
        argmax_call f = {tf, logits, partials, V, timed_rows[k]}, s = {ts, logits, partials, V, timed_rows[k]};
        fused_us[k] = median_us(argmax_fused, &f);
        split_us[k] = median_us(argmax_split, &s);
    }
    const int pass = ok && values && !bad;
    fprintf(stderr, "GLM-5.3 Flash verify head argmax in one dispatch (%d logits a row), rows 1-8, %llu rows with "
                    "exact ties at the top: %llu of %llu picks parted from a row at a time: %s\n", V,
            (unsigned long long)ties, (unsigned long long)bad, (unsigned long long)values,
            pass ? "PASS (bit for bit)" : "FAIL");
    fprintf(stderr, "GLM-5.3 Flash verify head argmax at 2, 4 and 8 rows: fused %.1f / %.1f / %.1f us, unfused "
                    "%.1f / %.1f / %.1f us a call (medians of %d batches of %d calls)\n", fused_us[0], fused_us[1],
            fused_us[2], split_us[0], split_us[1], split_us[2], TREPS, TCALLS);
    ds4_gpu_tensor_free(logits); ds4_gpu_tensor_free(tf); ds4_gpu_tensor_free(ts);
    ds4_gpu_tensor_free(partials);
    free(h);
    return pass;
}

static int check_pair_batch_slots(void) {
    enum { SD = 4096, SH = 2048, SE = 288, SU = 8, ROWS = 8, POOL = 13 };
    const uint32_t q4k = 12;
    static const uint32_t slots[2] = {5, 3};
    static const int32_t pool[POOL] = {0, 3, 7, 11, 19, 64, 101, 127, 150, 163, 201, 230, 287};
    const uint64_t gate_row = SD / 256 * sizeof(q4k_block), down_row = SH / 256 * sizeof(q4k_block);
    const uint64_t gate_expert = (uint64_t)SH * gate_row, down_expert = (uint64_t)SD * down_row;
    const uint64_t tensor = (uint64_t)SE * gate_expert;
    const uint64_t bytes = 2 * tensor + (uint64_t)SE * down_expert;
    const uint64_t out_floats = (uint64_t)ROWS * SD;
    void *model = NULL;
    if (posix_memalign(&model, getpagesize(), bytes)) return 0;
    for (int w = 0; w < 3; w++) {
        const uint64_t expert = w < 2 ? gate_expert : down_expert;
        for (int p = 0; p < POOL; p++) {
            q4k_block *blk = (q4k_block *)((char *)model + (uint64_t)w * tensor + (uint64_t)pool[p] * expert);
            for (uint64_t j = 0; j < expert / sizeof(q4k_block); j++) {
                uint32_t words[sizeof(q4k_block) / 4];
                for (unsigned q = 0; q < sizeof(q4k_block) / 4; q++) words[q] = rnd();
                memcpy(&blk[j], words, sizeof(q4k_block));
                blk[j].d = (uint16_t)(0x2000u | (rnd() & 0x3ffu));
                blk[j].dmin = (uint16_t)(0x2000u | (rnd() & 0x3ffu));
            }
        }
    }
    int32_t ids[ROWS * SU];
    float weights[ROWS * SU], own[ROWS * SU];
    for (uint32_t r = 0; r < ROWS; r++) for (uint32_t s = 0; s < SU; s++) {
        ids[r * SU + s] = pool[(r * 5 + s) % POOL];
        weights[r * SU + s] = (float)(s + 1) / 37.0f + (float)r / 101.0f;
    }
    float *x = malloc(out_floats * 4), *whole = malloc(out_floats * 4), *act = malloc(out_floats * 4);
    float *ref = malloc((uint64_t)ROWS * out_floats * 4);
    float *part[2] = {malloc(out_floats * 4), malloc(out_floats * 4)};
    ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc(out_floats * 4);
    ds4_gpu_tensor *it = ds4_gpu_tensor_alloc(sizeof(ids)), *ot = ds4_gpu_tensor_alloc(sizeof(own));
    ds4_gpu_tensor *wt = ds4_gpu_tensor_alloc(sizeof(weights));
    ds4_gpu_tensor *mid = ds4_gpu_tensor_alloc((uint64_t)ROWS * SU * SH * 4);
    ds4_gpu_tensor *out = ds4_gpu_tensor_alloc(out_floats * 4);
    int ok = x && whole && act && ref && part[0] && part[1] && xt && it && ot && wt && mid && out;
    for (uint64_t i = 0; i < out_floats && ok; i++) x[i] = urandf() * 2.0f + urandf() * 1.0e-3f;
    ok = ok && ds4_gpu_set_model_map(model, bytes) &&
         ds4_gpu_tensor_write(xt, 0, x, out_floats * 4) &&
         ds4_gpu_tensor_write(it, 0, ids, sizeof(ids)) &&
         ds4_gpu_tensor_write(wt, 0, weights, sizeof(weights));
#define PAIR_BATCH(weights_, n_) \
    (ds4_gpu_tensor_fill_f32(mid, NAN, (uint64_t)ROWS * SU * SH) && \
     ds4_gpu_tensor_fill_f32(out, NAN, out_floats) && \
     ds4_gpu_core_moe_pair_batch_tensor(out, mid, model, bytes, 0, tensor, 2 * tensor, q4k, q4k, q4k, \
         gate_expert, gate_row, gate_expert, gate_row, down_expert, down_row, SD, SH, SD, it, (weights_), \
         SE, SU, 10.0f, 5, xt, (n_), SU * SH, true, DS4_GPU_MOE_SUM_F32))
    ok = ok && PAIR_BATCH(wt, ROWS) && ds4_gpu_tensor_read(out, 0, whole, out_floats * 4);
    uint64_t bad = 0, values = 0;
    for (uint32_t rank = 0; rank < 2 && ok; rank++) {
        const uint32_t first = rank ? slots[0] : 0u;
        for (uint32_t i = 0; i < ROWS * SU; i++) own[i] = i % SU - first < slots[rank] ? weights[i] : 0.0f;
        ok = ds4_gpu_tensor_write(ot, 0, own, sizeof(own));
        for (uint32_t n = 1; n <= ROWS && ok; n++)
            ok = PAIR_BATCH(ot, n) && ds4_gpu_tensor_read(out, 0, ref + (uint64_t)(n - 1u) * out_floats,
                                                         (uint64_t)n * SD * 4);
        ok = ok && ds4_gpu_tp_init(rank, 2, NULL, 0, 0, 0, NULL, NULL) != 0;
        ds4_gpu_tp_set_expert_slots(slots, 2);
        uint64_t rank_bad = 0;
        for (uint32_t n = 1; n <= ROWS && ok; n++) {
            ok = PAIR_BATCH(wt, n) && ds4_gpu_tensor_read(out, 0, act, (uint64_t)n * SD * 4);
            const float *want = ref + (uint64_t)(n - 1u) * out_floats;
            for (uint64_t j = 0; j < (uint64_t)n * SD && ok; j++) {
                values++;
                if (isfinite(act[j]) && memcmp(&act[j], &want[j], 4) == 0) continue;
                if (!rank_bad)
                    fprintf(stderr, "GLM-5.3 Flash Q4_K experts by slot 5+3 rank %u rows=%u: row %llu index %llu "
                                    "its own slots alone %.9g, the rows pass %.9g\n", rank, n,
                            (unsigned long long)(j / SD), (unsigned long long)(j % SD), want[j], act[j]);
                rank_bad++;
            }
        }
        if (ok) memcpy(part[rank], act, out_floats * 4);
        ds4_gpu_tp_shutdown();
        ds4_gpu_tp_set_expert_slots(NULL, 0);
        bad += rank_bad;
        fprintf(stderr, "GLM-5.3 Flash Q4_K experts by slot 5+3 rank %u, rows 1-8 against one machine's pass with "
                        "the other rank's slots weighted zero: %s\n",
                rank, ok && !rank_bad ? "PASS (bit for bit)" : "FAIL");
    }
#undef PAIR_BATCH
    for (uint32_t r = 0; r < ROWS && ok; r++) {
        double mag = 0.0, err = 0.0;
        for (uint32_t d = 0; d < SD; d++) {
            const uint64_t i = (uint64_t)r * SD + d;
            const double s = (double)part[0][i] + (double)part[1][i];
            if (!isfinite(s)) { err = INFINITY; break; }
            if (fabs(whole[i]) > mag) mag = fabs(whole[i]);
            if (fabs(s - whole[i]) > err) err = fabs(s - whole[i]);
        }
        if (!(err <= 1e-3 * mag + 1e-6)) {
            fprintf(stderr, "GLM-5.3 Flash Q4_K experts by slot 5+3: row %u, rank 0 + rank 1 is off the whole by "
                            "%.4g against magnitude %.4g\n", r, err, mag);
            bad++;
        }
        values++;
    }
    const int pass = ok && values && !bad;
    fprintf(stderr, "GLM-5.3 Flash Q4_K routed pair batch with experts by slot 5+3, rows 1-8 on each rank against "
                    "each row's own slots alone and the pair against the whole: %llu of %llu values parted: %s\n",
            (unsigned long long)bad, (unsigned long long)values, pass ? "PASS" : "FAIL");
    ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(it); ds4_gpu_tensor_free(ot); ds4_gpu_tensor_free(wt);
    ds4_gpu_tensor_free(mid); ds4_gpu_tensor_free(out);
    free(x); free(whole); free(act); free(ref); free(part[0]); free(part[1]); free(model);
    return pass;
}

typedef struct { uint16_t d; uint16_t qs[32]; } iq2_block;

static int routed_rows_form(void) {
    enum { RD = 4096, RH = 2048, RE = 288, RNS = 8, ROWS = 8, POOL = 13 };
    const uint32_t gate_type = 16, down_type = 10;
    static const int32_t pool[POOL] = {0, 3, 7, 11, 19, 64, 101, 127, 150, 163, 201, 230, 287};
    const uint64_t gate_row = RD / 256 * sizeof(iq2_block), down_row = RH / 256 * sizeof(q2k_block);
    const uint64_t gate_expert = (uint64_t)RH * gate_row, down_expert = (uint64_t)RD * down_row;
    const uint64_t tensor = (uint64_t)RE * gate_expert;
    const uint64_t used = 2 * tensor + (uint64_t)RE * down_expert;
    const uint64_t bytes = (used + 16383) / 16384 * 16384;
    const uint64_t out_floats = (uint64_t)ROWS * RD, mid_floats = (uint64_t)ROWS * RNS * RH;
    void *model = NULL;
    if (posix_memalign(&model, getpagesize(), bytes)) return 0;
    for (int w = 0; w < 3; w++) {
        const uint64_t expert = w < 2 ? gate_expert : down_expert;
        for (int p = 0; p < POOL; p++) {
            uint32_t *words = (uint32_t *)((char *)model + (uint64_t)w * tensor + (uint64_t)pool[p] * expert);
            for (uint64_t j = 0; j < expert / 4; j++) words[j] = rnd();
            if (w < 2) {
                iq2_block *blk = (iq2_block *)words;
                for (uint64_t j = 0; j < expert / sizeof(iq2_block); j++)
                    blk[j].d = (uint16_t)(0x2000u | (rnd() & 0x3ffu));
            } else {
                q2k_block *blk = (q2k_block *)words;
                for (uint64_t j = 0; j < expert / sizeof(q2k_block); j++) {
                    blk[j].d = (uint16_t)(0x2000u | (rnd() & 0x3ffu));
                    blk[j].dmin = (uint16_t)(0x2000u | (rnd() & 0x3ffu));
                }
            }
        }
    }
    int32_t ids[ROWS * RNS];
    float weights[ROWS * RNS];
    for (uint32_t r = 0; r < ROWS; r++) for (uint32_t s = 0; s < RNS; s++) {
        ids[r * RNS + s] = pool[(r * 5 + s) % POOL];
        weights[r * RNS + s] = (float)(s + 1) / 37.0f + (float)r / 101.0f;
    }
    float *x = malloc(out_floats * 4);
    ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc(out_floats * 4);
    ds4_gpu_tensor *it = ds4_gpu_tensor_alloc(sizeof(ids)), *wt = ds4_gpu_tensor_alloc(sizeof(weights));
    ds4_gpu_tensor *gate = ds4_gpu_tensor_alloc(mid_floats * 4), *up = ds4_gpu_tensor_alloc(mid_floats * 4);
    ds4_gpu_tensor *mid = ds4_gpu_tensor_alloc(mid_floats * 4);
    ds4_gpu_tensor *experts = ds4_gpu_tensor_alloc((uint64_t)ROWS * RNS * RD * 4);
    ds4_gpu_tensor *batch = alloc_poisoned(out_floats), *rows = alloc_poisoned(out_floats);
    int ok = x && xt && it && wt && gate && up && mid && experts && batch && rows;
    for (uint64_t i = 0; i < out_floats && ok; i++) x[i] = urandf() * 2.0f + urandf() * 1.0e-3f;
    ok = ok && ds4_gpu_set_model_map(model, bytes) &&
         ds4_gpu_tensor_write(xt, 0, x, out_floats * 4) &&
         ds4_gpu_tensor_write(it, 0, ids, sizeof(ids)) &&
         ds4_gpu_tensor_write(wt, 0, weights, sizeof(weights));
    uint64_t bad = 0, values = 0, declined = 0;
    for (uint32_t world = 1; world <= 2 && ok; world++) {
        for (uint32_t rank = 0; rank < world && ok; rank++) {
            if (world > 1) ok = ds4_gpu_tp_init(rank, world, NULL, 0, 0, 0, NULL, NULL) != 0;
            uint64_t by_rows[ROWS + 1] = {0};
            for (uint32_t n = 1; n <= ROWS && ok; n++) {
                bool half_mid = false;
                ok = ds4_gpu_tensor_fill_f32(mid, NAN, mid_floats) &&
                     ds4_gpu_tensor_fill_f32(batch, NAN, out_floats) &&
                     ds4_gpu_routed_moe_batch_tensor(batch, gate, up, mid, experts, model, bytes, 0, tensor,
                         2 * tensor, gate_type, down_type, gate_expert, gate_row, down_expert, down_row,
                         RD, RH, RD, it, wt, RE, RNS, 10.0f, xt, 3, n, &half_mid, true) &&
                     ds4_gpu_tensor_fill_f32(mid, NAN, mid_floats) &&
                     ds4_gpu_tensor_fill_f32(rows, NAN, out_floats);
                if (!ok) break;
                if (!ds4_gpu_routed_moe_rows_tensor(rows, gate, up, mid, experts, model, bytes, 0, tensor,
                        2 * tensor, gate_type, down_type, gate_expert, gate_row, down_expert, down_row,
                        RD, RH, RD, it, wt, RE, RNS, 10.0f, xt, NULL, 3, true, n)) {
                    declined++;
                    continue;
                }
                by_rows[n] = parted(batch, rows, (uint64_t)n * RD, 4);
                bad += by_rows[n];
                values += (uint64_t)n * RD;
            }
            if (world > 1) ds4_gpu_tp_shutdown();
            fprintf(stderr, "GLM-5.3 Flash IQ2_XXS routed experts, the one-row kernels over rows against the verify "
                            "rows' batch form, %s %u of %u, parted at 1..8 rows:", world > 1 ? "rank" : "machine",
                    rank, world);
            for (uint32_t n = 1; n <= ROWS; n++) fprintf(stderr, " %llu", (unsigned long long)by_rows[n]);
            fprintf(stderr, "\n");
        }
    }
    const int pass = ok && values && !bad && !declined;
    fprintf(stderr, "GLM-5.3 Flash IQ2_XXS routed experts, rows form against batch form: %llu of %llu values parted, "
                    "%llu calls declined: %s\n", (unsigned long long)bad, (unsigned long long)values,
            (unsigned long long)declined, pass ? "PASS (bit for bit)" : "FAIL");
    ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(it); ds4_gpu_tensor_free(wt); ds4_gpu_tensor_free(gate);
    ds4_gpu_tensor_free(up); ds4_gpu_tensor_free(mid); ds4_gpu_tensor_free(experts);
    ds4_gpu_tensor_free(batch); ds4_gpu_tensor_free(rows);
    free(x); free(model);
    return pass;
}

static int verify_fusions(void) {
    const int qkv = check_qkv_rows();
    const int indexer = check_indexer_pair();
    const int argmax = check_argmax_rows();
    const int by_slot = check_pair_batch_slots();
    return qkv && indexer && argmax && by_slot;
}


int main(int argc, char **argv) {
    if (!ds4_gpu_init()) return 1;
    ds4_gpu_set_quality(false);
    if (argc > 1 && strcmp(argv[1], "--verify-fusions") == 0) {
        const int fusions = verify_fusions();
        ds4_gpu_cleanup();
        return fusions ? 0 : 1;
    }
    if (argc > 1 && strcmp(argv[1], "--routed-rows-form") == 0) {
        const int same = routed_rows_form();
        ds4_gpu_cleanup();
        return same ? 0 : 1;
    }
    const uint64_t router_off = 0, router_bytes = (uint64_t)E * D * 4;
    const uint64_t bias_off = router_off + router_bytes, bias_bytes = (uint64_t)E * 4;
    const uint64_t gate_off = (bias_off + bias_bytes + 4095) / 4096 * 4096;
    const uint64_t gate_bytes = (uint64_t)F * (D / 32) * sizeof(q8_block);
    const uint64_t up_off = gate_off + gate_bytes;
    const uint64_t down_off = up_off + gate_bytes, down_bytes = (uint64_t)D * (F / 32) * sizeof(q8_block);
    const uint64_t bytes = (down_off + down_bytes + 16383) / 16384 * 16384;
    void *model = NULL;
    if (posix_memalign(&model, getpagesize(), bytes)) return 1;
    memset(model, 0, bytes);
    float *rw = (float *)((char *)model + router_off);
    for (uint64_t i = 0; i < (uint64_t)E * D; i++) rw[i] = urandf() * 0.05f;
    float *bias = (float *)((char *)model + bias_off);
    for (int i = 0; i < E; i++) bias[i] = urandf() * 0.01f;
    static const uint16_t scales[] = {0x2000, 0x2155, 0x1e66, 0x2312};
    for (uint64_t off = gate_off; off < down_off + down_bytes; off += sizeof(q8_block)) {
        q8_block *b = (q8_block *)((char *)model + off);
        b->d = scales[(off / sizeof(q8_block)) % 4];
        for (int j = 0; j < 32; j++) b->qs[j] = (int8_t)((int)(rnd() % 255) - 127);
    }
    for (uint64_t i = 0; i < (uint64_t)E * D; i++) {
        uint32_t u;
        memcpy(&u, &rw[i], 4);
        u &= 0xffff0000u;
        memcpy(&rw[i], &u, 4);
    }
    int ok = ds4_gpu_set_model_map(model, bytes);
    uint64_t narrow_file = 0;
    const int narrow = ok && ds4_gpu_narrow_enabled() &&
        ds4_gpu_narrow_build(model, bytes, router_off, 1, D, E, &narrow_file) == 1;
    if (!narrow) fprintf(stderr, "router narrow copy: not built (enabled %d)\n", ds4_gpu_narrow_enabled());
    ds4_gpu_tensor *x = ds4_gpu_tensor_alloc((uint64_t)RMAX * D * 4);
    ds4_gpu_tensor *xf = ds4_gpu_tensor_alloc((uint64_t)RMAX * F * 4);
    float *h = malloc((uint64_t)RMAX * D * 4);
    ok = ok && x && xf && h;
    uint64_t bad[6] = {0, 0, 0, 0, 0, 0}, values[6] = {0, 0, 0, 0, 0, 0};
    for (uint32_t n = 2; n <= RMAX && ok; n++) {
        for (uint64_t i = 0; i < (uint64_t)n * D; i++) h[i] = urandf() * 2.0f + urandf() * 1.0e-3f;
        ok = ds4_gpu_tensor_write(x, 0, h, (uint64_t)n * D * 4);
        for (uint64_t i = 0; i < (uint64_t)n * F; i++) h[i] = urandf();
        ok = ok && ds4_gpu_tensor_write(xf, 0, h, (uint64_t)n * F * 4);
        ds4_gpu_tensor *l1 = alloc_poisoned((uint64_t)n * E), *ln = alloc_poisoned((uint64_t)n * E);
        for (uint32_t r = 0; r < n && ok; r++) {
            ds4_gpu_tensor *xr = ds4_gpu_tensor_view(x, (uint64_t)r * D * 4, (uint64_t)D * 4);
            ds4_gpu_tensor *lr = ds4_gpu_tensor_view(l1, (uint64_t)r * E * 4, (uint64_t)E * 4);
            ok = xr && lr && ds4_gpu_matmul_f32_tensor(lr, model, bytes, router_off, D, E, xr, 1);
            ds4_gpu_tensor_free(xr); ds4_gpu_tensor_free(lr);
        }
        const int exact = ok ? ds4_gpu_matmul_f32_rows_exact_tensor(ln, model, bytes, router_off, D, E, x, n) : 0;
        if (ok && !exact) fprintf(stderr, "router logits rows=%u: the exact rows kernel declined this shape\n", n);
        if (ok && exact) { bad[0] += parted(l1, ln, (uint64_t)n * E, 4); values[0] += (uint64_t)n * E; }
        if (ok && narrow && exact) {
            ds4_gpu_tensor *lw = alloc_poisoned((uint64_t)n * E);
            for (uint32_t r = 0; r < n && ok; r++) {
                ds4_gpu_tensor *xr = ds4_gpu_tensor_view(x, (uint64_t)r * D * 4, (uint64_t)D * 4);
                ds4_gpu_tensor *lr = ds4_gpu_tensor_view(lw, (uint64_t)r * E * 4, (uint64_t)E * 4);
                ok = xr && lr && ds4_gpu_matmul_narrow_tensor(lr, model, router_off, D, E, xr);
                ds4_gpu_tensor_free(xr); ds4_gpu_tensor_free(lr);
            }
            if (ok) {
                const uint64_t nb = parted(lw, ln, (uint64_t)n * E, 4);
                bad[5] += nb;
                values[5] += (uint64_t)n * E;
                if (nb) {
                    float a, b;
                    for (uint64_t i = 0; i < (uint64_t)n * E; i++) {
                        if (!ds4_gpu_tensor_read(lw, i * 4, &a, 4) || !ds4_gpu_tensor_read(ln, i * 4, &b, 4)) break;
                        if (memcmp(&a, &b, 4)) {
                            fprintf(stderr, "router logits rows=%u: decode's narrow copy %.9g, the verify rows' F32 %.9g at %llu\n",
                                    n, a, b, (unsigned long long)i);
                            break;
                        }
                    }
                }
            }
            ds4_gpu_tensor_free(lw);
        }
        ds4_gpu_tensor *s1 = alloc_poisoned((uint64_t)n * USED), *w1 = alloc_poisoned((uint64_t)n * USED),
                       *p1 = alloc_poisoned((uint64_t)n * E);
        ds4_gpu_tensor *sn = alloc_poisoned((uint64_t)n * USED), *wn = alloc_poisoned((uint64_t)n * USED),
                       *pn = alloc_poisoned((uint64_t)n * E);
        for (uint32_t r = 0; r < n && ok; r++) {
            ds4_gpu_tensor *lr = ds4_gpu_tensor_view(l1, (uint64_t)r * E * 4, (uint64_t)E * 4);
            ds4_gpu_tensor *sr = ds4_gpu_tensor_view(s1, (uint64_t)r * USED * 4, (uint64_t)USED * 4);
            ds4_gpu_tensor *wr = ds4_gpu_tensor_view(w1, (uint64_t)r * USED * 4, (uint64_t)USED * 4);
            ds4_gpu_tensor *pr = ds4_gpu_tensor_view(p1, (uint64_t)r * E * 4, (uint64_t)E * 4);
            ok = lr && sr && wr && pr &&
                 ds4_gpu_router_sigmoid_select_tensor(sr, wr, pr, model, bytes, bias_off, lr, E, USED, 2.5f);
            ds4_gpu_tensor_free(lr); ds4_gpu_tensor_free(sr); ds4_gpu_tensor_free(wr); ds4_gpu_tensor_free(pr);
        }
        ok = ok && ds4_gpu_router_sigmoid_select_batch_tensor(sn, wn, pn, model, bytes, bias_off, l1, E, USED, 2.5f, n);
        if (ok) {
            bad[1] += parted(s1, sn, (uint64_t)n * USED, 4) + parted(w1, wn, (uint64_t)n * USED, 4) +
                      parted(p1, pn, (uint64_t)n * E, 4);
            values[1] += (uint64_t)n * (2 * USED + E);
        }
        ds4_gpu_tensor *g1 = alloc_poisoned((uint64_t)n * F), *u1 = alloc_poisoned((uint64_t)n * F),
                       *m1 = alloc_poisoned((uint64_t)n * F);
        ds4_gpu_tensor *gn = alloc_poisoned((uint64_t)n * F), *un = alloc_poisoned((uint64_t)n * F),
                       *mn = alloc_poisoned((uint64_t)n * F);
        for (uint32_t r = 0; r < n && ok; r++) {
            ds4_gpu_tensor *xr = ds4_gpu_tensor_view(x, (uint64_t)r * D * 4, (uint64_t)D * 4);
            ds4_gpu_tensor *v[3] = {ds4_gpu_tensor_view(g1, (uint64_t)r * F * 4, (uint64_t)F * 4),
                                    ds4_gpu_tensor_view(u1, (uint64_t)r * F * 4, (uint64_t)F * 4),
                                    ds4_gpu_tensor_view(m1, (uint64_t)r * F * 4, (uint64_t)F * 4)};
            ok = xr && v[0] && v[1] && v[2] &&
                 ds4_gpu_shared_gate_up_swiglu_q8_0_tensor(v[0], v[1], v[2], model, bytes, gate_off, up_off,
                                                           D, F, xr, 0.0f);
            ds4_gpu_tensor_free(xr);
            for (int j = 0; j < 3; j++) ds4_gpu_tensor_free(v[j]);
        }
        ok = ok && ds4_gpu_shared_gate_up_swiglu_q8_0_rows_scalar_tensor(gn, un, mn, model, bytes, gate_off, up_off,
                                                                         D, F, x, n, 0.0f);
        if (ok) {
            bad[2] += parted(g1, gn, (uint64_t)n * F, 4) + parted(u1, un, (uint64_t)n * F, 4) +
                      parted(m1, mn, (uint64_t)n * F, 4);
            values[2] += 3ull * n * F;
        }
        ds4_gpu_tensor *md = alloc_poisoned((uint64_t)n * F);
        for (uint32_t r = 0; r < n && ok; r++) {
            ds4_gpu_tensor *xr = ds4_gpu_tensor_view(x, (uint64_t)r * D * 4, (uint64_t)D * 4);
            ds4_gpu_tensor *mr = ds4_gpu_tensor_view(md, (uint64_t)r * F * 4, (uint64_t)F * 4);
            ok = xr && mr && ds4_gpu_shared_mid_swiglu_q8_0_tensor(mr, model, bytes, gate_off, up_off, D, F, xr, 0.0f);
            ds4_gpu_tensor_free(xr); ds4_gpu_tensor_free(mr);
        }
        if (ok) {
            const uint64_t mid_bad = parted(md, mn, (uint64_t)n * F, 4);
            bad[4] += mid_bad;
            values[4] += (uint64_t)n * F;
            if (mid_bad) {
                float a[4], b[4];
                for (uint64_t i = 0; i < (uint64_t)n * F && ds4_gpu_tensor_read(md, i * 4, a, 4) &&
                                     ds4_gpu_tensor_read(mn, i * 4, b, 4); i++)
                    if (memcmp(a, b, 4)) {
                        fprintf(stderr, "decode's shared mid rows=%u: first parted index %llu: decode %.9g, verify rows %.9g\n",
                                n, (unsigned long long)i, a[0], b[0]);
                        break;
                    }
            }
        }
        ds4_gpu_tensor_free(md);
        ds4_gpu_tensor *d1 = alloc_poisoned((uint64_t)n * D), *dn = alloc_poisoned((uint64_t)n * D);
        for (uint32_t r = 0; r < n && ok; r++) {
            ds4_gpu_tensor *xr = ds4_gpu_tensor_view(xf, (uint64_t)r * F * 4, (uint64_t)F * 4);
            ds4_gpu_tensor *dr = ds4_gpu_tensor_view(d1, (uint64_t)r * D * 4, (uint64_t)D * 4);
            ok = xr && dr && ds4_gpu_matmul_quant_tensor(dr, model, bytes, down_off, Q8, F, D, xr, 1);
            ds4_gpu_tensor_free(xr); ds4_gpu_tensor_free(dr);
        }
        const int down_rows = ok ? ds4_gpu_matmul_quant_rows_scalar_tensor(dn, model, bytes, down_off, Q8, F, D, xf, n) : 0;
        if (ok && !down_rows) fprintf(stderr, "shared down rows=%u: the rows kernel declined this shape\n", n);
        if (ok && down_rows) { bad[3] += parted(d1, dn, (uint64_t)n * D, 4); values[3] += (uint64_t)n * D; }
        ds4_gpu_tensor *all[] = {l1, ln, s1, w1, p1, sn, wn, pn, g1, u1, m1, gn, un, mn, d1, dn};
        for (unsigned i = 0; i < sizeof(all) / sizeof(*all); i++) ds4_gpu_tensor_free(all[i]);
    }
    static const char *names[] = {"router logits", "router choice (ids, weights, probabilities)",
                                  "shared gate, up and mid", "shared down",
                                  "shared mid, decode's own kernel (shared_mid_swiglu) against the verify rows'",
                                  "router logits, decode's narrow 16-bit copy against the verify rows' F32 rows"};
    int exact_all = ok;
    for (int k = 0; k < 6; k++) {
        fprintf(stderr, "GLM-5.3 %s, rows 2-8 against the one-row kernel: %llu of %llu values parted: %s\n",
                names[k], (unsigned long long)bad[k], (unsigned long long)values[k],
                ok && values[k] && !bad[k] ? "PASS (bit for bit)" : "FAIL");
        exact_all &= values[k] && !bad[k];
    }
    static const uint32_t shares_even[] = {128, 128};
    static const uint32_t shares_204[] = {204, 52};
    static const uint32_t shares_193[] = {193, 63};
    static const uint32_t shares_220[] = {220, 36};
    const int routed_even = ok ? routed_share(shares_even, "128+128") : 0;
    const int routed_204 = ok ? routed_share(shares_204, "204+52") : 0;
    const int routed_193 = ok ? routed_share(shares_193, "193+63") : 0;
    const int routed_220 = ok ? routed_share(shares_220, "220+36") : 0;
    const int fusions = ok ? verify_fusions() : 0;
    ds4_gpu_tensor_free(x); ds4_gpu_tensor_free(xf);
    ds4_gpu_cleanup();
    free(h); free(model);
    return exact_all && routed_even && routed_204 && routed_193 && routed_220 && fusions ? 0 : 1;
}

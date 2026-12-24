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
#ifdef __APPLE__
#include "models/mistral5/ds4_mistral5_gpu.h"
#endif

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

static void require_ok(int ok, const char *what) {
    if (!ok) {
        fprintf(stderr, "%s failed\n", what);
        exit(1);
    }
}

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

static uint64_t arena_f32(arena_t *a, uint64_t n, float lo, float hi) {
    const uint64_t off = arena_alloc(a, n * sizeof(float));
    float *w = (float *)(a->base + off);
    for (uint64_t i = 0; i < n; i++) w[i] = lo + (hi - lo) * (0.5f * frand() + 0.5f);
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
    require_ok(out != NULL, "download malloc");
    require_ok(ds4_gpu_tensor_read(t, 0, out, n * sizeof(float)), "tensor read");
    return out;
}

static void check_close(const char *what, const float *got, const double *ref, uint64_t n, double tol) {
    double worst = 0.0;
    uint64_t wi = 0;
    for (uint64_t i = 0; i < n; i++) {
        if (isnan(got[i]) || isinf(got[i])) {
            fprintf(stderr, "%s: non-finite at %llu\n", what, (unsigned long long)i);
            exit(1);
        }
        const double d = fabs((double)got[i] - ref[i]);
        if (d > worst) { worst = d; wi = i; }
    }
    if (worst > tol * (1.0 + fabs(ref[wi]))) {
        fprintf(stderr, "%s: mismatch at %llu got %.7g want %.7g (diff %.3g)\n",
                what, (unsigned long long)wi, (double)got[wi], ref[wi], worst);
        exit(1);
    }
}

static float *rand_vec(uint64_t n, float scale) {
    float *v = malloc(n * sizeof(float));
    for (uint64_t i = 0; i < n; i++) v[i] = scale * frand();
    return v;
}

static double sigmoid_d(double x) { return 1.0 / (1.0 + exp(-x)); }

static void test_clamped_relu2(void) {
    const uint32_t n = 777;
    float *x = rand_vec(n, 30.0f);
    ds4_gpu_tensor *xt = upload(x, n), *ot = upload(NULL, n);
    require_ok(ds4_gpu_m5_clamped_relu2(ot, xt, n, 4.0f), "clamped_relu2");
    float *got = download(ot, n);
    double *ref = malloc(n * sizeof(double));
    for (uint32_t i = 0; i < n; i++) {
        const double t = 4.0 * tanh((double)x[i] / 4.0);
        const double r = t > 0.0 ? t : 0.0;
        ref[i] = r * r;
    }
    check_close("clamped_relu2", got, ref, n, 1e-5);
    printf("clamped_relu2 ok\n");
    free(ref); free(got); free(x);
    ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(ot);
}

static void test_wide_mix_norm(arena_t *a) {
    const uint32_t T = 3, E = 64, S = 3;
    float *streams = rand_vec((uint64_t)T * S * E, 1.0f);
    const uint64_t read_off = arena_f32(a, S, -1.5f, 1.5f);
    const uint64_t w_off = arena_f32(a, E, 0.5f, 1.5f);
    const float *read_logits = (const float *)(a->base + read_off);
    const float *weight = (const float *)(a->base + w_off);
    ds4_gpu_tensor *st = upload(streams, (uint64_t)T * S * E), *ot = upload(NULL, (uint64_t)T * E);
    const float eps = 1e-5f;
    require_ok(ds4_gpu_m5_wide_mix_norm(ot, st, a->base, a->size, read_off, w_off, T, E, S, eps),
               "wide_mix_norm");
    float *got = download(ot, (uint64_t)T * E);
    double *ref = malloc((size_t)T * E * sizeof(double));
    double fac[4];
    for (uint32_t s = 0; s < S; s++) fac[s] = sigmoid_d(read_logits[s]);
    for (uint32_t t = 0; t < T; t++) {
        double ss = 0.0;
        for (uint32_t c = 0; c < E; c++) {
            double v = 0.0;
            for (uint32_t s = 0; s < S; s++) v += fac[s] * streams[((uint64_t)t * S + s) * E + c];
            ss += v * v;
        }
        const double inv = 1.0 / sqrt(ss / E + eps);
        for (uint32_t c = 0; c < E; c++) {
            double v = 0.0;
            for (uint32_t s = 0; s < S; s++) v += fac[s] * streams[((uint64_t)t * S + s) * E + c];
            ref[(size_t)t * E + c] = v * inv * weight[c];
        }
    }
    check_close("wide_mix_norm", got, ref, (uint64_t)T * E, 1e-4);
    printf("wide_mix_norm ok\n");
    free(ref); free(got); free(streams);
    ds4_gpu_tensor_free(st); ds4_gpu_tensor_free(ot);
}

static void test_wide_write(arena_t *a) {
    const uint32_t T = 2, E = 48, S = 3;
    float *streams = rand_vec((uint64_t)T * S * E, 1.0f);
    float *upd = rand_vec((uint64_t)T * E, 1.0f);
    const uint64_t wl_off = arena_f32(a, S, -2.0f, 2.0f);
    const uint64_t rl_off = arena_f32(a, S, -2.0f, 2.0f);
    const float *wl = (const float *)(a->base + wl_off);
    const float *rl = (const float *)(a->base + rl_off);
    ds4_gpu_tensor *st = upload(streams, (uint64_t)T * S * E), *ut = upload(upd, (uint64_t)T * E);
    const float max_forget = 0.1f;
    require_ok(ds4_gpu_m5_wide_write(st, ut, a->base, a->size, wl_off, rl_off, T, E, S, max_forget),
               "wide_write");
    float *got = download(st, (uint64_t)T * S * E);
    double *ref = malloc((size_t)T * S * E * sizeof(double));
    for (uint32_t t = 0; t < T; t++)
        for (uint32_t s = 0; s < S; s++) {
            const double w = 2.0 / (1.0 + exp(-(double)wl[s]));
            const double r = 1.0 - (double)max_forget / (1.0 + exp((double)rl[s]));
            for (uint32_t c = 0; c < E; c++) {
                const uint64_t at = ((uint64_t)t * S + s) * E + c;
                ref[at] = r * streams[at] + w * upd[(size_t)t * E + c];
            }
        }
    check_close("wide_write", got, ref, (uint64_t)T * S * E, 1e-5);
    printf("wide_write ok\n");
    free(ref); free(got); free(streams); free(upd);
    ds4_gpu_tensor_free(st); ds4_gpu_tensor_free(ut);
}

static void test_gdp_conv(arena_t *a) {
    const uint32_t T = 5, C = 12, K = 4;
    float *x = rand_vec((uint64_t)T * C, 1.0f);
    float *state = rand_vec((uint64_t)C * (K - 1), 0.5f);
    const uint64_t w_off = arena_f32(a, (uint64_t)C * K, -1.0f, 1.0f);
    const float *w = (const float *)(a->base + w_off);
    ds4_gpu_tensor *xt = upload(x, (uint64_t)T * C), *st = upload(state, (uint64_t)C * (K - 1));
    ds4_gpu_tensor *ot = upload(NULL, (uint64_t)T * C);
    require_ok(ds4_gpu_m5_gdp_conv_silu(ot, st, xt, a->base, a->size, w_off, T, C, K), "gdp_conv");
    float *got = download(ot, (uint64_t)T * C);
    float *gstate = download(st, (uint64_t)C * (K - 1));
    double *ref = malloc((size_t)T * C * sizeof(double));
    double *sref = malloc((size_t)C * (K - 1) * sizeof(double));
    for (uint32_t c = 0; c < C; c++) {
        double h0 = state[c * (K - 1) + 0], h1 = state[c * (K - 1) + 1], h2 = state[c * (K - 1) + 2];
        for (uint32_t t = 0; t < T; t++) {
            const double xv = x[(size_t)t * C + c];
            double acc = (double)w[c * K] * h0 + w[c * K + 1] * h1 + w[c * K + 2] * h2 + w[c * K + 3] * xv;
            h0 = h1; h1 = h2; h2 = xv;
            ref[(size_t)t * C + c] = acc / (1.0 + exp(-acc));
        }
        sref[c * (K - 1) + 0] = h0; sref[c * (K - 1) + 1] = h1; sref[c * (K - 1) + 2] = h2;
    }
    check_close("gdp_conv out", got, ref, (uint64_t)T * C, 1e-5);
    check_close("gdp_conv state", gstate, sref, (uint64_t)C * (K - 1), 1e-6);
    printf("gdp_conv ok\n");
    free(ref); free(sref); free(got); free(gstate); free(x); free(state);
    ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(st); ds4_gpu_tensor_free(ot);
}

static void test_gdp_gates(arena_t *a) {
    const uint32_t T = 3, H = 8, house = 3;
    float *decay = rand_vec((uint64_t)T * H, 1.0f);
    float *beta = rand_vec((uint64_t)T * H * house, 1.0f);
    const uint64_t al_off = arena_f32(a, H, -1.0f, 0.5f);
    const uint64_t db_off = arena_f32(a, H, -1.0f, 1.0f);
    const float *al = (const float *)(a->base + al_off);
    const float *db = (const float *)(a->base + db_off);
    for (uint32_t clamped = 0; clamped < 2; clamped++) {
        ds4_gpu_tensor *dt = upload(decay, (uint64_t)T * H), *bt = upload(beta, (uint64_t)T * H * house);
        ds4_gpu_tensor *gt = upload(NULL, (uint64_t)T * H), *ot = upload(NULL, (uint64_t)T * H * house);
        const float lower = -0.5f;
        require_ok(ds4_gpu_m5_gdp_gates(gt, ot, dt, bt, a->base, a->size, al_off, db_off,
                                        T, H, house, clamped, lower), "gdp_gates");
        float *gg = download(gt, (uint64_t)T * H);
        float *bg = download(ot, (uint64_t)T * H * house);
        double *gref = malloc((size_t)T * H * sizeof(double));
        double *bref = malloc((size_t)T * H * house * sizeof(double));
        for (uint32_t t = 0; t < T; t++)
            for (uint32_t h = 0; h < H; h++) {
                const double xx = (double)decay[(size_t)t * H + h] + db[h];
                const double sp = xx > 20.0 ? xx : (xx < -20.0 ? exp(xx) : log1p(exp(xx)));
                double g = -exp((double)al[h]) * sp;
                if (clamped && g < lower) g = lower;
                gref[(size_t)t * H + h] = g;
                for (uint32_t f = 0; f < house; f++)
                    bref[((size_t)t * H + h) * house + f] =
                        1.0 / (1.0 + exp(-(double)beta[((size_t)t * H + h) * house + f]));
            }
        check_close("gdp_gates g", gg, gref, (uint64_t)T * H, 1e-4);
        check_close("gdp_gates beta", bg, bref, (uint64_t)T * H * house, 1e-5);
        free(gref); free(bref); free(gg); free(bg);
        ds4_gpu_tensor_free(dt); ds4_gpu_tensor_free(bt); ds4_gpu_tensor_free(gt); ds4_gpu_tensor_free(ot);
    }
    printf("gdp_gates ok\n");
    free(decay); free(beta);
}

static void test_gdp_scan(void) {
    const uint32_t T = 2, H = 2, D = 128, V = 64, house = 3;
    float *q = rand_vec((uint64_t)T * H * D, 1.0f);
    float *k = rand_vec((uint64_t)T * H * house * D, 1.0f);
    float *v = rand_vec((uint64_t)T * H * house * V, 1.0f);
    float *g = rand_vec((uint64_t)T * H, 0.2f);
    float *beta = malloc((size_t)T * H * house * sizeof(float));
    for (uint64_t i = 0; i < (uint64_t)T * H * house; i++) beta[i] = 0.5f + 0.5f * fabsf(frand());
    float *state = rand_vec((uint64_t)H * V * D, 0.02f);
    ds4_gpu_tensor *qt = upload(q, (uint64_t)T * H * D), *kt = upload(k, (uint64_t)T * H * house * D);
    ds4_gpu_tensor *vt = upload(v, (uint64_t)T * H * house * V), *gt = upload(g, (uint64_t)T * H);
    ds4_gpu_tensor *bt = upload(beta, (uint64_t)T * H * house), *st = upload(state, (uint64_t)H * V * D);
    ds4_gpu_tensor *ot = upload(NULL, (uint64_t)T * H * V);
    require_ok(ds4_gpu_m5_gdp_scan(ot, st, qt, kt, vt, gt, bt, T, H, house, D, V), "gdp_scan");
    float *got = download(ot, (uint64_t)T * H * V);
    float *gstate = download(st, (uint64_t)H * V * D);
    double *ref = malloc((size_t)T * H * V * sizeof(double));
    double *sref = malloc((size_t)H * V * D * sizeof(double));
    double *S = malloc((size_t)V * D * sizeof(double));
    for (uint32_t h = 0; h < H; h++) {
        for (uint32_t i = 0; i < (uint64_t)V * D; i++) S[i] = state[(size_t)h * V * D + i];
        for (uint32_t t = 0; t < T; t++) {
            const double decay = exp((double)g[(size_t)t * H + h]);
            for (uint32_t i = 0; i < (uint64_t)V * D; i++) S[i] *= decay;
            const float *kb = k + ((size_t)t * H + h) * house * D;
            const float *vb = v + ((size_t)t * H + h) * house * V;
            const float *bb = beta + (size_t)(t * H + h) * house;
            for (uint32_t f = 0; f < house; f++) {
                const float *kf = kb + (size_t)f * D;
                double kn = 0.0;
                for (uint32_t d = 0; d < D; d++) kn += (double)kf[d] * kf[d];
                const double kinv = 1.0 / sqrt(kn + 1.0e-6);
                for (uint32_t r = 0; r < V; r++) {
                    double pred = 0.0;
                    for (uint32_t d = 0; d < D; d++) pred += S[(size_t)r * D + d] * ((double)kf[d] * kinv);
                    const double delta = ((double)vb[(size_t)f * V + r] - pred) * (double)bb[f];
                    for (uint32_t d = 0; d < D; d++) S[(size_t)r * D + d] += delta * ((double)kf[d] * kinv);
                }
            }
            const float *qq = q + ((size_t)t * H + h) * D;
            double qn = 0.0;
            for (uint32_t d = 0; d < D; d++) qn += (double)qq[d] * qq[d];
            const double qinv = 1.0 / sqrt(qn + 1.0e-6);
            for (uint32_t r = 0; r < V; r++) {
                double o = 0.0;
                for (uint32_t d = 0; d < D; d++) o += S[(size_t)r * D + d] * ((double)qq[d] * qinv);
                ref[((size_t)t * H + h) * V + r] = o * 0.08838834764831845;
            }
        }
        for (uint32_t i = 0; i < (uint64_t)V * D; i++) sref[(size_t)h * V * D + i] = S[i];
    }
    check_close("gdp_scan out", got, ref, (uint64_t)T * H * V, 3e-4);
    check_close("gdp_scan state", gstate, sref, (uint64_t)H * V * D, 3e-4);
    printf("gdp_scan ok\n");
    free(S); free(ref); free(sref); free(got); free(gstate); free(q); free(k); free(v); free(g); free(beta); free(state);
    ds4_gpu_tensor_free(qt); ds4_gpu_tensor_free(kt); ds4_gpu_tensor_free(vt); ds4_gpu_tensor_free(gt);
    ds4_gpu_tensor_free(bt); ds4_gpu_tensor_free(st); ds4_gpu_tensor_free(ot);
}

static void test_gdp_norm_gate(arena_t *a) {
    const uint32_t T = 2, H = 2, D = 16;
    float *x = rand_vec((uint64_t)T * H * D, 1.0f), *gate = rand_vec((uint64_t)T * H * D, 2.0f);
    const uint64_t w_off = arena_f32(a, (uint64_t)H * D, 0.5f, 1.5f);
    const float *w = (const float *)(a->base + w_off);
    ds4_gpu_tensor *xt = upload(x, (uint64_t)T * H * D), *gt = upload(gate, (uint64_t)T * H * D);
    ds4_gpu_tensor *ot = upload(NULL, (uint64_t)T * H * D);
    const float eps = 1e-6f;
    require_ok(ds4_gpu_m5_gdp_norm_gate(ot, xt, gt, a->base, a->size, w_off, T, H, D, eps), "gdp_norm_gate");
    float *got = download(ot, (uint64_t)T * H * D);
    double *ref = malloc((size_t)T * H * D * sizeof(double));
    for (uint32_t t = 0; t < T; t++)
        for (uint32_t h = 0; h < H; h++) {
            const uint64_t base = ((uint64_t)t * H + h) * D;
            double ss = 0.0;
            for (uint32_t d = 0; d < D; d++) {
                const double gv = gate[base + d];
                const double gated = x[base + d] * (gv / (1.0 + exp(-gv)));
                ss += gated * gated;
            }
            const double inv = 1.0 / sqrt(ss / D + eps);
            for (uint32_t d = 0; d < D; d++) {
                const double gv = gate[base + d];
                const double gated = x[base + d] * (gv / (1.0 + exp(-gv)));
                ref[base + d] = gated * inv * w[h * D + d];
            }
        }
    check_close("gdp_norm_gate", got, ref, (uint64_t)T * H * D, 1e-4);
    printf("gdp_norm_gate ok\n");
    free(ref); free(got); free(x); free(gate);
    ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(gt); ds4_gpu_tensor_free(ot);
}

static void test_idx_scores(void) {
    const uint32_t T = 2, NK = 4, H = 2, D = 128, pos0 = 1;
    float *q = rand_vec((uint64_t)T * H * D, 1.0f);
    float *w = rand_vec((uint64_t)T * H, 1.0f);
    float *keys = rand_vec((uint64_t)NK * D, 1.0f);
    ds4_gpu_tensor *qt = upload(q, (uint64_t)T * H * D), *wt = upload(w, (uint64_t)T * H);
    ds4_gpu_tensor *kt = upload(keys, (uint64_t)NK * D), *st = upload(NULL, (uint64_t)T * NK);
    const float scale = 0.5f;
    require_ok(ds4_gpu_core_indexer_scores_batch_tensor(st, qt, wt, kt, NK, T, pos0, 1u, H, D, scale,
                                                       DS4_GPU_INDEX_KEYS_F32), "idx_scores batch");
    float *got = download(st, (uint64_t)T * NK);
    for (uint32_t t = 0; t < T; t++) {
        const uint32_t last = pos0 + t;
        for (uint32_t j = 0; j <= last; j++) {
            double s = 0.0;
            for (uint32_t h = 0; h < H; h++) {
                double dot = 0.0;
                for (uint32_t d = 0; d < D; d++) dot += (double)q[((size_t)t * H + h) * D + d] * keys[(size_t)j * D + d];
                if (dot < 0.0) dot = 0.0;
                s += dot * w[(size_t)t * H + h];
            }
            const double want = s * scale;
            const double a = got[(size_t)t * NK + j];
            if (!(fabs(a - want) <= 1e-4 * (fabs(a) > 1.0 ? fabs(a) : 1.0))) {
                fprintf(stderr, "idx_scores batch mismatch t=%u j=%u got %.6f want %.6f\n", t, j, a, want);
                exit(1);
            }
        }
        for (uint32_t j = last + 1u; j < NK; j++)
            if (!(isinf(got[(size_t)t * NK + j]) && got[(size_t)t * NK + j] < 0.0f)) {
                fprintf(stderr, "idx_scores future key not masked t=%u j=%u %g\n", t, j, got[(size_t)t * NK + j]);
                exit(1);
            }
    }
    printf("idx_scores batch ok (future keys masked to -inf)\n");

    ds4_gpu_tensor *stb = upload(NULL, (uint64_t)T * NK);
    require_ok(ds4_gpu_m5_idx_scores_block(stb, qt, wt, kt, T, NK, H, D, pos0, scale), "idx_scores block");
    float *gotb = download(stb, (uint64_t)T * NK);
    for (uint32_t t = 0; t < T; t++) {
        for (uint32_t j = 0; j < NK; j++) {
            const double a = got[(size_t)t * NK + j], b = gotb[(size_t)t * NK + j];
            if (j <= pos0 + t) {
                if (!(fabs(a - b) <= 1e-5 * (fabs(a) > 1.0 ? fabs(a) : 1.0))) {
                    fprintf(stderr, "idx_scores block mismatch t=%u j=%u %.6f vs shared %.6f\n", t, j, b, a);
                    exit(1);
                }
            } else if (!(b <= -1.0e30f)) {
                fprintf(stderr, "idx_scores block future not masked t=%u j=%u %g\n", t, j, b);
                exit(1);
            }
        }
    }
    printf("idx_scores block ok\n");
    free(gotb); ds4_gpu_tensor_free(stb);

    float *q1 = rand_vec((uint64_t)H * D, 1.0f);
    float *w1 = rand_vec((uint64_t)H, 1.0f);
    ds4_gpu_tensor *q1t = upload(q1, (uint64_t)H * D), *w1t = upload(w1, (uint64_t)H);
    ds4_gpu_tensor *s1 = upload(NULL, NK);
    require_ok(ds4_gpu_core_indexer_score_one_tensor(s1, q1t, w1t, kt, NK, H, D, scale,
                                                    DS4_GPU_INDEX_KEYS_F32), "idx_scores one");
    float *g1 = download(s1, NK);
    for (uint32_t j = 0; j < NK; j++) {
        double s = 0.0;
        for (uint32_t h = 0; h < H; h++) {
            double dot = 0.0;
            for (uint32_t d = 0; d < D; d++) dot += (double)q1[h * D + d] * keys[(size_t)j * D + d];
            if (dot < 0.0) dot = 0.0;
            s += dot * w1[h];
        }
        const double want = s * scale;
        const double a = g1[j];
        if (!(fabs(a - want) <= 1e-4 * (fabs(a) > 1.0 ? fabs(a) : 1.0))) {
            fprintf(stderr, "idx_scores one mismatch j=%u got %.6f want %.6f\n", j, a, want);
            exit(1);
        }
    }
    printf("idx_scores one ok\n");
    free(g1); free(q1); free(w1); free(got); free(q); free(w); free(keys);
    ds4_gpu_tensor_free(q1t); ds4_gpu_tensor_free(w1t); ds4_gpu_tensor_free(s1);
    ds4_gpu_tensor_free(qt); ds4_gpu_tensor_free(wt); ds4_gpu_tensor_free(kt); ds4_gpu_tensor_free(st);
}

static void test_sel(void) {
    const uint32_t T = 4, topk = 4, pos0 = 0;
    ds4_gpu_tensor *nt = upload(NULL, T), *st = upload(NULL, (uint64_t)T * topk);
    require_ok(ds4_gpu_m5_sel_counts(nt, T, pos0, topk), "sel_counts");
    require_ok(ds4_gpu_m5_sel_identity(st, T, pos0, topk), "sel_identity");
    uint32_t *ng = malloc(T * sizeof(uint32_t));
    int32_t *sg = malloc((size_t)T * topk * sizeof(int32_t));
    require_ok(ds4_gpu_tensor_read(nt, 0, ng, T * sizeof(uint32_t)), "sel_counts read");
    require_ok(ds4_gpu_tensor_read(st, 0, sg, (size_t)T * topk * sizeof(int32_t)), "sel_identity read");
    for (uint32_t t = 0; t < T; t++) {
        uint32_t avail = pos0 + t + 1u;
        if (avail > topk) avail = topk;
        if (ng[t] != avail) { fprintf(stderr, "sel_counts mismatch t=%u %u != %u\n", t, ng[t], avail); exit(1); }
        for (uint32_t k = 0; k < topk; k++) {
            const int32_t want = k < pos0 + t + 1u ? (int32_t)k : -1;
            if (sg[t * topk + k] != want) { fprintf(stderr, "sel_identity mismatch\n"); exit(1); }
        }
    }
    printf("sel_counts / sel_identity ok\n");
    free(ng); free(sg);
    ds4_gpu_tensor_free(nt); ds4_gpu_tensor_free(st);
}

static void test_router(arena_t *a) {
    const uint32_t T = 2, N = 8, K = 3;
    for (uint32_t bias_logit = 0; bias_logit < 2; bias_logit++) {
        float *logits = rand_vec((uint64_t)T * N, 2.0f);
        const uint64_t bias_off = arena_f32(a, N, -0.5f, 0.5f);
        const float *bias = (const float *)(a->base + bias_off);
        ds4_gpu_tensor *lt = upload(logits, (uint64_t)T * N);
        ds4_gpu_tensor *st = upload(NULL, (uint64_t)T * K), *wt = upload(NULL, (uint64_t)T * K);
        const float routed_scale = 3.16f;
        require_ok(ds4_gpu_m5_router_topk(st, wt, lt, a->base, a->size, bias_off, T, N, K,
                                          bias_logit, routed_scale), "router_topk");
        int32_t *sg = malloc((size_t)T * K * sizeof(int32_t));
        float *wg = download(wt, (uint64_t)T * K);
        require_ok(ds4_gpu_tensor_read(st, 0, sg, (size_t)T * K * sizeof(int32_t)), "router sel read");
        for (uint32_t t = 0; t < T; t++) {
            double score[8];
            int used[8] = {0};
            for (uint32_t e = 0; e < N; e++) score[e] = sigmoid_d(logits[(size_t)t * N + e]);
            double sum = 0.0;
            for (uint32_t k = 0; k < K; k++) {
                int best = -1; double bk = -1e30;
                for (uint32_t e = 0; e < N; e++) {
                    if (used[e]) continue;
                    const double key = bias_logit ? logits[(size_t)t * N + e] + bias[e]
                                                  : score[e] + bias[e];
                    if (key > bk) { bk = key; best = (int)e; }
                }
                if (sg[t * K + k] != best) {
                    fprintf(stderr, "router_topk(bias %u) sel mismatch t=%u k=%u got %d want %d\n",
                            bias_logit, t, k, sg[t * K + k], best);
                    exit(1);
                }
                used[best] = 1;
                sum += score[best];
            }
            for (uint32_t k = 0; k < K; k++) {
                const double want = score[sg[t * K + k]] * (double)routed_scale / sum;
                if (fabs((double)wg[t * K + k] - want) > 1e-5 * (1.0 + fabs(want))) {
                    fprintf(stderr, "router_topk weight mismatch\n"); exit(1);
                }
            }
        }
        free(sg); free(wg); free(logits);
        ds4_gpu_tensor_free(lt); ds4_gpu_tensor_free(st); ds4_gpu_tensor_free(wt);
    }
    printf("router_topk ok (score and logit bias)\n");
}

static void test_layernorm(arena_t *a) {
    const uint32_t T = 2, W = 32;
    float *x = rand_vec((uint64_t)T * W, 1.0f);
    const uint64_t w_off = arena_f32(a, W, 0.5f, 1.5f), b_off = arena_f32(a, W, -0.5f, 0.5f);
    const float *w = (const float *)(a->base + w_off), *b = (const float *)(a->base + b_off);
    ds4_gpu_tensor *xt = upload(x, (uint64_t)T * W), *ot = upload(NULL, (uint64_t)T * W);
    require_ok(ds4_gpu_m5_layernorm(ot, xt, a->base, a->size, w_off, b_off, T, W, 1e-6f), "layernorm");
    float *got = download(ot, (uint64_t)T * W);
    double *ref = malloc((size_t)T * W * sizeof(double));
    for (uint32_t t = 0; t < T; t++) {
        double mean = 0.0;
        for (uint32_t c = 0; c < W; c++) mean += x[(size_t)t * W + c];
        mean /= W;
        double ss = 0.0;
        for (uint32_t c = 0; c < W; c++) { const double d = x[(size_t)t * W + c] - mean; ss += d * d; }
        const double inv = 1.0 / sqrt(ss / W + 1e-6);
        for (uint32_t c = 0; c < W; c++)
            ref[(size_t)t * W + c] = (x[(size_t)t * W + c] - mean) * inv * w[c] + b[c];
    }
    check_close("layernorm", got, ref, (uint64_t)T * W, 1e-4);
    printf("layernorm ok\n");
    free(ref); free(got); free(x);
    ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(ot);
}

static void test_moe_io(void) {
    const uint32_t rows = 4, dim = 5, nr = 3;
    float *x = rand_vec((uint64_t)rows * dim, 1.0f);
    int32_t idx[3] = {2, 0, 3};
    ds4_gpu_tensor *xt = upload(x, (uint64_t)rows * dim), *it = ds4_gpu_tensor_alloc(nr * 4);
    require_ok(ds4_gpu_tensor_write(it, 0, idx, nr * 4), "moe idx write");
    ds4_gpu_tensor *ot = upload(NULL, (uint64_t)nr * dim);
    require_ok(ds4_gpu_m5_moe_gather(ot, xt, it, nr, dim), "moe_gather");
    float *got = download(ot, (uint64_t)nr * dim);
    for (uint32_t r = 0; r < nr; r++)
        for (uint32_t c = 0; c < dim; c++)
            if (got[r * dim + c] != x[idx[r] * dim + c]) { fprintf(stderr, "moe_gather mismatch\n"); exit(1); }
    float *dst = malloc((size_t)rows * dim * sizeof(float));
    for (uint32_t i = 0; i < rows * dim; i++) dst[i] = 0.25f;
    ds4_gpu_tensor *dt = upload(dst, (uint64_t)rows * dim);
    float *src = rand_vec((uint64_t)nr * dim, 1.0f);
    ds4_gpu_tensor *srt = upload(src, (uint64_t)nr * dim);
    require_ok(ds4_gpu_m5_moe_scatter(dt, srt, it, nr, dim), "moe_scatter");
    float *dg = download(dt, (uint64_t)rows * dim);
    for (uint32_t r = 0; r < rows; r++) {
        int srcrow = -1;
        for (uint32_t k = 0; k < nr; k++) if (idx[k] == (int32_t)r) srcrow = (int)k;
        for (uint32_t c = 0; c < dim; c++) {
            const float want = srcrow >= 0 ? src[srcrow * dim + c] : 0.25f;
            if (dg[r * dim + c] != want) { fprintf(stderr, "moe_scatter mismatch\n"); exit(1); }
        }
    }
    printf("moe gather/scatter ok\n");
    free(x); free(got); free(dst); free(src); free(dg);
    ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(it); ds4_gpu_tensor_free(ot); ds4_gpu_tensor_free(dt); ds4_gpu_tensor_free(srt);
}

static void test_weighted_sum(void) {
    const uint32_t T = 2, K = 3, W = 4;
    float *parts = rand_vec((uint64_t)T * K * W, 1.0f), *w = rand_vec((uint64_t)T * K, 1.0f);
    ds4_gpu_tensor *pt = upload(parts, (uint64_t)T * K * W), *wt = upload(w, (uint64_t)T * K);
    ds4_gpu_tensor *ot = upload(NULL, (uint64_t)T * W);
    require_ok(ds4_gpu_m5_weighted_sum(ot, pt, wt, T, K, W), "weighted_sum");
    float *got = download(ot, (uint64_t)T * W);
    double *ref = malloc((size_t)T * W * sizeof(double));
    for (uint32_t t = 0; t < T; t++)
        for (uint32_t c = 0; c < W; c++) {
            double acc = 0.0;
            for (uint32_t k = 0; k < K; k++) acc += w[t * K + k] * parts[(t * K + k) * W + c];
            ref[t * W + c] = acc;
        }
    check_close("weighted_sum", got, ref, (uint64_t)T * W, 1e-5);
    printf("weighted_sum ok\n");
    free(ref); free(got); free(parts); free(w);
    ds4_gpu_tensor_free(pt); ds4_gpu_tensor_free(wt); ds4_gpu_tensor_free(ot);
}

static void test_wide_mix_norm_large(arena_t *a) {
    const uint32_t T = 4, E = 4096, S = 3;
    float *streams = rand_vec((uint64_t)T * S * E, 1.0f);
    const uint64_t read_off = arena_f32(a, S, -1.5f, 1.5f);
    const uint64_t w_off = arena_f32(a, E, 0.5f, 1.5f);
    const float *read_logits = (const float *)(a->base + read_off);
    const float *weight = (const float *)(a->base + w_off);
    ds4_gpu_tensor *st = upload(streams, (uint64_t)T * S * E), *ot = upload(NULL, (uint64_t)T * E);
    const float eps = 1e-5f;
    require_ok(ds4_gpu_m5_wide_mix_norm(ot, st, a->base, a->size, read_off, w_off, T, E, S, eps),
               "wide_mix_norm large");
    float *got = download(ot, (uint64_t)T * E);
    double *ref = malloc((size_t)T * E * sizeof(double));
    double fac[4];
    for (uint32_t s = 0; s < S; s++) fac[s] = sigmoid_d(read_logits[s]);
    for (uint32_t t = 0; t < T; t++) {
        double ss = 0.0;
        for (uint32_t c = 0; c < E; c++) {
            double v = 0.0;
            for (uint32_t s = 0; s < S; s++) v += fac[s] * streams[((uint64_t)t * S + s) * E + c];
            ss += v * v;
        }
        const double inv = 1.0 / sqrt(ss / E + eps);
        for (uint32_t c = 0; c < E; c++) {
            double v = 0.0;
            for (uint32_t s = 0; s < S; s++) v += fac[s] * streams[((uint64_t)t * S + s) * E + c];
            ref[(size_t)t * E + c] = v * inv * weight[c];
        }
    }
    check_close("wide_mix_norm_large", got, ref, (uint64_t)T * E, 1e-4);
    printf("wide_mix_norm large (E=4096) ok\n");
    free(ref); free(got); free(streams);
    ds4_gpu_tensor_free(st); ds4_gpu_tensor_free(ot);
}

static void test_gdp_conv3_snap(arena_t *a) {
    const uint32_t T = 5, c0 = 64, c1 = 192, c2 = 192, K = 4, hist = K - 1u, snaps = T - 1u;
    const uint32_t ctot = c0 + c1 + c2;
    float *x0 = rand_vec((uint64_t)T * c0, 1.0f);
    float *x1 = rand_vec((uint64_t)T * c1, 1.0f);
    float *x2 = rand_vec((uint64_t)T * c2, 1.0f);
    float *st_init = rand_vec((uint64_t)ctot * hist, 0.5f);
    const uint64_t w0 = arena_f32(a, (uint64_t)c0 * K, -1.0f, 1.0f);
    const uint64_t w1 = arena_f32(a, (uint64_t)c1 * K, -1.0f, 1.0f);
    const uint64_t w2 = arena_f32(a, (uint64_t)c2 * K, -1.0f, 1.0f);

    ds4_gpu_tensor *xt0 = upload(x0, (uint64_t)T * c0), *xt1 = upload(x1, (uint64_t)T * c1), *xt2 = upload(x2, (uint64_t)T * c2);
    ds4_gpu_tensor *ot0 = upload(NULL, (uint64_t)T * c0), *ot1 = upload(NULL, (uint64_t)T * c1), *ot2 = upload(NULL, (uint64_t)T * c2);
    ds4_gpu_tensor *state = upload(st_init, (uint64_t)ctot * hist);
    ds4_gpu_tensor *snap = upload(NULL, (uint64_t)snaps * ctot * hist);
    ds4_gpu_tensor *cs0 = ds4_gpu_tensor_view(state, 0, (uint64_t)c0 * hist * sizeof(float));
    ds4_gpu_tensor *cs1 = ds4_gpu_tensor_view(state, (uint64_t)c0 * hist * sizeof(float), (uint64_t)c1 * hist * sizeof(float));
    ds4_gpu_tensor *cs2 = ds4_gpu_tensor_view(state, (uint64_t)(c0 + c1) * hist * sizeof(float), (uint64_t)c2 * hist * sizeof(float));
    require_ok(ds4_gpu_m5_gdp_conv3_silu_snap(ot0, cs0, xt0, ot1, cs1, xt1, ot2, cs2, xt2, snap,
                                              a->base, a->size, w0, w1, w2, T, c0, c1, c2, K, snaps),
               "gdp_conv3_silu_snap");
    float *got_o0 = download(ot0, (uint64_t)T * c0);
    float *got_o1 = download(ot1, (uint64_t)T * c1);
    float *got_o2 = download(ot2, (uint64_t)T * c2);
    float *got_snap = download(snap, (uint64_t)snaps * ctot * hist);
    float *got_final = download(state, (uint64_t)ctot * hist);

    ds4_gpu_tensor *ref_state = upload(st_init, (uint64_t)ctot * hist);
    ds4_gpu_tensor *rs0 = ds4_gpu_tensor_view(ref_state, 0, (uint64_t)c0 * hist * sizeof(float));
    ds4_gpu_tensor *rs1 = ds4_gpu_tensor_view(ref_state, (uint64_t)c0 * hist * sizeof(float), (uint64_t)c1 * hist * sizeof(float));
    ds4_gpu_tensor *rs2 = ds4_gpu_tensor_view(ref_state, (uint64_t)(c0 + c1) * hist * sizeof(float), (uint64_t)c2 * hist * sizeof(float));
    for (uint32_t t = 0; t < T; t++) {
        ds4_gpu_tensor *rx0 = upload(x0 + (size_t)t * c0, c0);
        ds4_gpu_tensor *rx1 = upload(x1 + (size_t)t * c1, c1);
        ds4_gpu_tensor *rx2 = upload(x2 + (size_t)t * c2, c2);
        ds4_gpu_tensor *ro0 = upload(NULL, c0), *ro1 = upload(NULL, c1), *ro2 = upload(NULL, c2);
        require_ok(ds4_gpu_m5_gdp_conv3_silu(ro0, rs0, rx0, ro1, rs1, rx1, ro2, rs2, rx2,
                                             a->base, a->size, w0, w1, w2, 1u, c0, c1, c2, K),
                   "gdp_conv3 step");
        float *ref_o0 = download(ro0, c0);
        float *ref_o1 = download(ro1, c1);
        float *ref_o2 = download(ro2, c2);
        if (memcmp(ref_o0, got_o0 + (size_t)t * c0, (size_t)c0 * sizeof(float)) != 0 ||
            memcmp(ref_o1, got_o1 + (size_t)t * c1, (size_t)c1 * sizeof(float)) != 0 ||
            memcmp(ref_o2, got_o2 + (size_t)t * c2, (size_t)c2 * sizeof(float)) != 0) {
            fprintf(stderr, "gdp_conv3_snap output bit mismatch at t=%u\n", t);
            exit(1);
        }
        free(ref_o0); free(ref_o1); free(ref_o2);
        float *ref_st = download(ref_state, (uint64_t)ctot * hist);
        const float *cmp = t < snaps ? (got_snap + (size_t)t * ctot * hist) : got_final;
        if (memcmp(ref_st, cmp, (size_t)ctot * hist * sizeof(float)) != 0) {
            fprintf(stderr, "gdp_conv3_snap bit mismatch at t=%u\n", t);
            exit(1);
        }
        free(ref_st);
        ds4_gpu_tensor_free(rx0); ds4_gpu_tensor_free(rx1); ds4_gpu_tensor_free(rx2);
        ds4_gpu_tensor_free(ro0); ds4_gpu_tensor_free(ro1); ds4_gpu_tensor_free(ro2);
    }
    printf("gdp_conv3_snap bit-exact ok\n");
    free(got_o0); free(got_o1); free(got_o2);
    free(got_snap); free(got_final); free(x0); free(x1); free(x2); free(st_init);
    ds4_gpu_tensor_free(cs0); ds4_gpu_tensor_free(cs1); ds4_gpu_tensor_free(cs2);
    ds4_gpu_tensor_free(rs0); ds4_gpu_tensor_free(rs1); ds4_gpu_tensor_free(rs2);
    ds4_gpu_tensor_free(state); ds4_gpu_tensor_free(snap); ds4_gpu_tensor_free(ref_state);
    ds4_gpu_tensor_free(xt0); ds4_gpu_tensor_free(xt1); ds4_gpu_tensor_free(xt2);
    ds4_gpu_tensor_free(ot0); ds4_gpu_tensor_free(ot1); ds4_gpu_tensor_free(ot2);
}

static void test_gdp_scan_snap(void) {
    const uint32_t T = 4, H = 4, D = 128, V = 64, house = 3, snaps = T - 1u;
    const uint64_t s_floats = (uint64_t)H * V * D;
    float *q = rand_vec((uint64_t)T * H * D, 1.0f);
    float *k = rand_vec((uint64_t)T * H * house * D, 1.0f);
    float *v = rand_vec((uint64_t)T * H * house * V, 1.0f);
    float *g = rand_vec((uint64_t)T * H, 0.2f);
    float *beta = malloc((size_t)T * H * house * sizeof(float));
    for (uint64_t i = 0; i < (uint64_t)T * H * house; i++) beta[i] = 0.5f + 0.5f * fabsf(frand());
    float *st_init = rand_vec(s_floats, 0.02f);

    ds4_gpu_tensor *qt = upload(q, (uint64_t)T * H * D), *kt = upload(k, (uint64_t)T * H * house * D);
    ds4_gpu_tensor *vt = upload(v, (uint64_t)T * H * house * V), *gt = upload(g, (uint64_t)T * H);
    ds4_gpu_tensor *bt = upload(beta, (uint64_t)T * H * house), *st = upload(st_init, s_floats);
    ds4_gpu_tensor *snap = upload(NULL, (uint64_t)snaps * s_floats);
    ds4_gpu_tensor *ot = upload(NULL, (uint64_t)T * H * V);
    require_ok(ds4_gpu_m5_gdp_scan_snap(ot, st, snap, qt, kt, vt, gt, bt, T, H, house, D, V, snaps),
               "gdp_scan_snap");
    float *got_out = download(ot, (uint64_t)T * H * V);
    float *got_snap = download(snap, (uint64_t)snaps * s_floats);
    float *got_final = download(st, s_floats);

    ds4_gpu_tensor *ref_st = upload(st_init, s_floats);
    for (uint32_t t = 0; t < T; t++) {
        ds4_gpu_tensor *rq = upload(q + (size_t)t * H * D, (uint64_t)H * D);
        ds4_gpu_tensor *rk = upload(k + (size_t)t * H * house * D, (uint64_t)H * house * D);
        ds4_gpu_tensor *rv = upload(v + (size_t)t * H * house * V, (uint64_t)H * house * V);
        ds4_gpu_tensor *rg = upload(g + (size_t)t * H, H);
        ds4_gpu_tensor *rb = upload(beta + (size_t)t * H * house, (uint64_t)H * house);
        ds4_gpu_tensor *ro = upload(NULL, (uint64_t)H * V);
        require_ok(ds4_gpu_m5_gdp_scan(ro, ref_st, rq, rk, rv, rg, rb, 1u, H, house, D, V), "gdp_scan step");
        float *step_o = download(ro, (uint64_t)H * V);
        float *step_s = download(ref_st, s_floats);
        if (memcmp(step_o, got_out + (size_t)t * H * V, (size_t)H * V * sizeof(float)) != 0) {
            fprintf(stderr, "gdp_scan_snap out bit mismatch at t=%u\n", t);
            exit(1);
        }
        const float *cmp = t < snaps ? (got_snap + (size_t)t * s_floats) : got_final;
        if (memcmp(step_s, cmp, (size_t)s_floats * sizeof(float)) != 0) {
            fprintf(stderr, "gdp_scan_snap state bit mismatch at t=%u\n", t);
            exit(1);
        }
        free(step_o); free(step_s);
        ds4_gpu_tensor_free(rq); ds4_gpu_tensor_free(rk); ds4_gpu_tensor_free(rv);
        ds4_gpu_tensor_free(rg); ds4_gpu_tensor_free(rb); ds4_gpu_tensor_free(ro);
    }
    printf("gdp_scan_snap bit-exact ok\n");
    free(got_out); free(got_snap); free(got_final);
    free(q); free(k); free(v); free(g); free(beta); free(st_init);
    ds4_gpu_tensor_free(qt); ds4_gpu_tensor_free(kt); ds4_gpu_tensor_free(vt); ds4_gpu_tensor_free(gt);
    ds4_gpu_tensor_free(bt); ds4_gpu_tensor_free(st); ds4_gpu_tensor_free(snap); ds4_gpu_tensor_free(ot);
    ds4_gpu_tensor_free(ref_st);
}

static void test_router_256(arena_t *a) {
    const uint32_t T = 4, N = 256, K = 8;
    float *logits = rand_vec((uint64_t)T * N, 2.0f);
    logits[17] = logits[5];
    logits[99] = logits[5];
    const uint64_t bias_off = arena_f32(a, N, -0.5f, 0.5f);
    float *bias_w = (float *)(a->base + bias_off);
    bias_w[17] = bias_w[5];
    bias_w[99] = bias_w[5];
    const float *bias = (const float *)(a->base + bias_off);
    ds4_gpu_tensor *lt = upload(logits, (uint64_t)T * N);
    ds4_gpu_tensor *st = upload(NULL, (uint64_t)T * K), *wt = upload(NULL, (uint64_t)T * K);
    const float routed_scale = 2.5f;
    require_ok(ds4_gpu_m5_router_topk(st, wt, lt, a->base, a->size, bias_off, T, N, K, 1u, routed_scale),
               "router_topk 256");
    int32_t *sg = malloc((size_t)T * K * sizeof(int32_t));
    float *wg = download(wt, (uint64_t)T * K);
    require_ok(ds4_gpu_tensor_read(st, 0, sg, (size_t)T * K * sizeof(int32_t)), "router256 sel read");
    for (uint32_t t = 0; t < T; t++) {
        float score[256], key[256];
        int used[256] = {0};
        for (uint32_t e = 0; e < N; e++) {
            score[e] = 1.0f / (1.0f + expf(-logits[(size_t)t * N + e]));
            key[e] = logits[(size_t)t * N + e] + bias[e];
        }
        double sum = 0.0;
        for (uint32_t k = 0; k < K; k++) {
            int best = -1; float bk = -3.0e38f;
            for (uint32_t e = 0; e < N; e++) {
                if (used[e]) continue;
                if (key[e] > bk || (key[e] == bk && (int)e < best)) { bk = key[e]; best = (int)e; }
            }
            if (sg[t * K + k] != best) {
                fprintf(stderr, "router256 mismatch t=%u k=%u got %d want %d\n", t, k, sg[t * K + k], best);
                exit(1);
            }
            used[best] = 1;
            sum += score[best];
        }
        for (uint32_t k = 0; k < K; k++) {
            const double want = (double)score[sg[t * K + k]] * (double)routed_scale / sum;
            if (fabs((double)wg[t * K + k] - want) > 1e-5 * (1.0 + fabs(want))) {
                fprintf(stderr, "router256 weight mismatch\n"); exit(1);
            }
        }
    }
    printf("router_topk 256 (with ties) ok\n");
    free(sg); free(wg); free(logits);
    ds4_gpu_tensor_free(lt); ds4_gpu_tensor_free(st); ds4_gpu_tensor_free(wt);
}

static void test_concat2(void) {
    const uint32_t T = 5, D = 256;
    float *x0 = rand_vec((uint64_t)T * D, 1.0f), *x1 = rand_vec((uint64_t)T * D, 1.0f);
    ds4_gpu_tensor *t0 = upload(x0, (uint64_t)T * D), *t1 = upload(x1, (uint64_t)T * D);
    ds4_gpu_tensor *out = upload(NULL, (uint64_t)T * 2u * D);
    require_ok(ds4_gpu_m5_concat2(out, t0, t1, T, D), "concat2");
    float *got = download(out, (uint64_t)T * 2u * D);
    for (uint32_t t = 0; t < T; t++) {
        if (memcmp(got + (size_t)t * 2u * D, x0 + (size_t)t * D, D * sizeof(float)) != 0 ||
            memcmp(got + (size_t)t * 2u * D + D, x1 + (size_t)t * D, D * sizeof(float)) != 0) {
            fprintf(stderr, "concat2 mismatch at t=%u\n", t);
            exit(1);
        }
    }
    printf("concat2 ok\n");
    free(got); free(x0); free(x1);
    ds4_gpu_tensor_free(t0); ds4_gpu_tensor_free(t1); ds4_gpu_tensor_free(out);
}

static void test_mxfp4_mid_relu2_tiled(arena_t *a) {
    const uint32_t NE = 16, K = 4, LAT = 1024, FF = 512;
    const uint64_t row_bytes = (LAT / 32u) * 17u;
    const uint64_t w1_bytes = (uint64_t)NE * FF * row_bytes;
    const uint64_t w1_off = arena_alloc(a, w1_bytes);
    uint8_t *w1 = a->base + w1_off;
    for (uint64_t i = 0; i < w1_bytes; i++) {
        const uint64_t pos = i % 17u;
        w1[i] = pos == 0u ? (uint8_t)(124u + (g_rng & 7u)) : (uint8_t)(g_rng & 0xffu);
        (void)frand();
    }
    const float clamp_scale = 7.0f;
    const uint32_t ts[] = {2u, 3u, 4u, 6u};
    for (uint32_t ti = 0; ti < 4u; ti++) {
        const uint32_t T = ts[ti];
        float *x = rand_vec((uint64_t)T * LAT, 0.5f);
        int32_t *sel = malloc((size_t)T * K * sizeof(int32_t));
        for (uint32_t r = 0; r < T * K; r++) sel[r] = (int32_t)((r * 5u + r / K) % NE);
        ds4_gpu_tensor *xt = upload(x, (uint64_t)T * LAT);
        ds4_gpu_tensor *st = ds4_gpu_tensor_alloc((uint64_t)T * K * sizeof(int32_t));
        require_ok(ds4_gpu_tensor_write(st, 0, sel, (uint64_t)T * K * sizeof(int32_t)), "sel write");
        ds4_gpu_tensor *ref_mid = upload(NULL, (uint64_t)T * K * FF);
        ds4_gpu_tensor *got_mid = upload(NULL, (uint64_t)T * K * FF);
        require_ok(ds4_gpu_core_moe_mv_mid_relu2_tensor(ref_mid, xt, st, a->base, a->size, w1_off,
                                                        39u, NE, T, K, LAT, FF, clamp_scale),
                   "mid_relu2 ref");
        require_ok(ds4_gpu_core_moe_mv_tiles_plan_tensor(st, NE, T, K, 39u, 39u, FF, LAT, 0u, NE),
                   "tiles plan");
        require_ok(ds4_gpu_core_moe_mv_mid_relu2_tiled_tensor(got_mid, xt, a->base, a->size, w1_off,
                                                              39u, NE, T, K, LAT, FF, clamp_scale),
                   "mid_relu2 tiled");
        float *rf = download(ref_mid, (uint64_t)T * K * FF);
        float *gf = download(got_mid, (uint64_t)T * K * FF);
        if (memcmp(rf, gf, (size_t)T * K * FF * sizeof(float)) != 0) {
            fprintf(stderr, "mid_relu2_tiled bit mismatch T=%u\n", T);
            exit(1);
        }
        free(rf); free(gf); free(x); free(sel);
        ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(st);
        ds4_gpu_tensor_free(ref_mid); ds4_gpu_tensor_free(got_mid);
    }
    printf("mxfp4 mid_relu2_tiled bit-exact (T=2,3,4,6) ok\n");
}

static void test_wide_mix_norm2(arena_t *a) {
    const uint32_t T = 4, E = 3072, S = 3;
    float *streams = rand_vec((uint64_t)T * S * E, 1.0f);
    const uint64_t r0_off = arena_f32(a, S, -1.5f, 1.5f);
    const uint64_t w0_off = arena_f32(a, E, 0.5f, 1.5f);
    const uint64_t r1_off = arena_f32(a, S, -1.5f, 1.5f);
    const uint64_t w1_off = arena_f32(a, E, 0.5f, 1.5f);
    ds4_gpu_tensor *st = upload(streams, (uint64_t)T * S * E);
    ds4_gpu_tensor *ref0 = upload(NULL, (uint64_t)T * E), *ref1 = upload(NULL, (uint64_t)T * E);
    ds4_gpu_tensor *got0 = upload(NULL, (uint64_t)T * E), *got1 = upload(NULL, (uint64_t)T * E);
    const float eps = 1e-5f;
    require_ok(ds4_gpu_m5_wide_mix_norm(ref0, st, a->base, a->size, r0_off, w0_off, T, E, S, eps), "wmn2 ref0");
    require_ok(ds4_gpu_m5_wide_mix_norm(ref1, st, a->base, a->size, r1_off, w1_off, T, E, S, eps), "wmn2 ref1");
    require_ok(ds4_gpu_m5_wide_mix_norm2(got0, got1, st, a->base, a->size, r0_off, w0_off, r1_off, w1_off, T, E, S, eps),
               "wide_mix_norm2");
    float *r0 = download(ref0, (uint64_t)T * E), *r1 = download(ref1, (uint64_t)T * E);
    float *g0 = download(got0, (uint64_t)T * E), *g1 = download(got1, (uint64_t)T * E);
    if (memcmp(r0, g0, (size_t)T * E * sizeof(float)) != 0 ||
        memcmp(r1, g1, (size_t)T * E * sizeof(float)) != 0) {
        fprintf(stderr, "wide_mix_norm2 mismatch\n");
        exit(1);
    }
    printf("wide_mix_norm2 bit-exact ok\n");
    free(r0); free(r1); free(g0); free(g1); free(streams);
    ds4_gpu_tensor_free(st); ds4_gpu_tensor_free(ref0); ds4_gpu_tensor_free(ref1);
    ds4_gpu_tensor_free(got0); ds4_gpu_tensor_free(got1);
}

static void test_weighted_sum_rms_norm(arena_t *a) {
    const uint32_t T = 5, K = 10, W = 768;
    float *parts = rand_vec((uint64_t)T * K * W, 1.0f);
    float *weights = rand_vec((uint64_t)T * K, 0.5f);
    const uint64_t nw_off = arena_f32(a, W, 0.5f, 1.5f);
    ds4_gpu_tensor *pt = upload(parts, (uint64_t)T * K * W);
    ds4_gpu_tensor *wt = upload(weights, (uint64_t)T * K);
    ds4_gpu_tensor *sum_t = upload(NULL, (uint64_t)T * W);
    ds4_gpu_tensor *ref_t = upload(NULL, (uint64_t)T * W);
    ds4_gpu_tensor *got_t = upload(NULL, (uint64_t)T * W);
    const float eps = 1e-5f;
    require_ok(ds4_gpu_m5_weighted_sum(sum_t, pt, wt, T, K, W), "wsn ref sum");
    require_ok(ds4_gpu_rms_norm_weight_rows_tensor(ref_t, sum_t, a->base, a->size, nw_off, W, T, eps), "wsn ref norm");
    require_ok(ds4_gpu_m5_weighted_sum_rms_norm(got_t, pt, wt, a->base, a->size, nw_off, T, K, W, eps), "wsn fused");
    float *rf = download(ref_t, (uint64_t)T * W);
    float *gf = download(got_t, (uint64_t)T * W);
    double *rd = malloc((size_t)T * W * sizeof(double));
    for (uint64_t i = 0; i < (uint64_t)T * W; i++) rd[i] = rf[i];
    check_close("weighted_sum_rms_norm", gf, rd, (uint64_t)T * W, 1e-5);
    printf("weighted_sum_rms_norm ok\n");
    free(rd); free(rf); free(gf); free(parts); free(weights);
    ds4_gpu_tensor_free(pt); ds4_gpu_tensor_free(wt); ds4_gpu_tensor_free(sum_t);
    ds4_gpu_tensor_free(ref_t); ds4_gpu_tensor_free(got_t);
}

static void test_gdp_decode_fused(arena_t *a) {
    const uint32_t H = 4, D = 128, V = 64, house = 3, K = 4, hist = K - 1u;
    const uint32_t qdim = H * D, kdim = qdim * house, vdim = H * house * V, odim = H * V;
    float *qraw = rand_vec(qdim, 1.0f), *kraw = rand_vec(kdim, 1.0f), *vraw = rand_vec(vdim, 1.0f);
    float *gate = rand_vec(odim, 1.5f), *dlog = rand_vec(H, 1.0f), *blog = rand_vec(H * house, 1.0f);
    float *cs0 = rand_vec((uint64_t)(qdim + kdim + vdim) * hist, 0.5f);
    float *ss0 = rand_vec((uint64_t)H * V * D, 0.05f);
    const uint64_t wq_off = arena_f32(a, (uint64_t)qdim * K, -0.5f, 0.5f);
    const uint64_t wk_off = arena_f32(a, (uint64_t)kdim * K, -0.5f, 0.5f);
    const uint64_t wv_off = arena_f32(a, (uint64_t)vdim * K, -0.5f, 0.5f);
    const uint64_t al_off = arena_f32(a, H, -1.0f, 0.5f);
    const uint64_t db_off = arena_f32(a, H, -1.0f, 1.0f);
    const uint64_t on_off = arena_f32(a, odim, 0.5f, 1.5f);
    ds4_gpu_tensor *qt = upload(qraw, qdim), *kt = upload(kraw, kdim), *vt = upload(vraw, vdim);
    ds4_gpu_tensor *gt = upload(gate, odim), *dlt = upload(dlog, H), *blt = upload(blog, H * house);
    ds4_gpu_tensor *cs_ref = upload(cs0, (uint64_t)(qdim + kdim + vdim) * hist);
    ds4_gpu_tensor *cs_got = upload(cs0, (uint64_t)(qdim + kdim + vdim) * hist);
    ds4_gpu_tensor *ss_ref = upload(ss0, (uint64_t)H * V * D);
    ds4_gpu_tensor *ss_got = upload(ss0, (uint64_t)H * V * D);
    ds4_gpu_tensor *qc = upload(NULL, qdim), *kc = upload(NULL, kdim), *vc = upload(NULL, vdim);
    ds4_gpu_tensor *gg = upload(NULL, H), *bg = upload(NULL, H * house);
    ds4_gpu_tensor *os = upload(NULL, odim), *out_ref = upload(NULL, odim), *out_got = upload(NULL, odim);
    const uint64_t hb = (uint64_t)hist * sizeof(float);
    ds4_gpu_tensor *csq = ds4_gpu_tensor_view(cs_ref, 0, (uint64_t)qdim * hb);
    ds4_gpu_tensor *csk = ds4_gpu_tensor_view(cs_ref, (uint64_t)qdim * hb, (uint64_t)kdim * hb);
    ds4_gpu_tensor *csv = ds4_gpu_tensor_view(cs_ref, (uint64_t)(qdim + kdim) * hb, (uint64_t)vdim * hb);
    const float eps = 1e-5f, lb = -0.5f;
    require_ok(ds4_gpu_m5_gdp_conv3_silu(qc, csq, qt, kc, csk, kt, vc, csv, vt, a->base, a->size,
                                         wq_off, wk_off, wv_off, 1u, qdim, kdim, vdim, K), "gdpf ref conv3");
    require_ok(ds4_gpu_m5_gdp_gates(gg, bg, dlt, blt, a->base, a->size, al_off, db_off, 1u, H, house, 1u, lb),
               "gdpf ref gates");
    require_ok(ds4_gpu_m5_gdp_scan(os, ss_ref, qc, kc, vc, gg, bg, 1u, H, house, D, V), "gdpf ref scan");
    require_ok(ds4_gpu_m5_gdp_norm_gate(out_ref, os, gt, a->base, a->size, on_off, 1u, H, V, eps), "gdpf ref ng");
    require_ok(ds4_gpu_m5_gdp_decode_fused(out_got, cs_got, ss_got, qt, kt, vt, gt, dlt, blt,
                                           a->base, a->size, wq_off, wk_off, wv_off, al_off, db_off, on_off,
                                           H, K, 1u, lb, eps), "gdpf fused");
    float *or_f = download(out_ref, odim), *og_f = download(out_got, odim);
    float *cr_f = download(cs_ref, (uint64_t)(qdim + kdim + vdim) * hist);
    float *cg_f = download(cs_got, (uint64_t)(qdim + kdim + vdim) * hist);
    float *sr_f = download(ss_ref, (uint64_t)H * V * D), *sg_f = download(ss_got, (uint64_t)H * V * D);
    if (memcmp(or_f, og_f, (size_t)odim * sizeof(float)) != 0 ||
        memcmp(cr_f, cg_f, (size_t)(qdim + kdim + vdim) * hist * sizeof(float)) != 0 ||
        memcmp(sr_f, sg_f, (size_t)H * V * D * sizeof(float)) != 0) {
        double *ord = malloc((size_t)odim * sizeof(double));
        double *srd = malloc((size_t)H * V * D * sizeof(double));
        for (uint32_t i = 0; i < odim; i++) ord[i] = or_f[i];
        for (uint32_t i = 0; i < H * V * D; i++) srd[i] = sr_f[i];
        check_close("gdp_decode_fused out", og_f, ord, odim, 1e-6);
        check_close("gdp_decode_fused ssm", sg_f, srd, (uint64_t)H * V * D, 1e-6);
        if (memcmp(cr_f, cg_f, (size_t)(qdim + kdim + vdim) * hist * sizeof(float)) != 0) {
            fprintf(stderr, "gdp_decode_fused conv_state mismatch\n");
            exit(1);
        }
        free(ord); free(srd);
        printf("gdp_decode_fused ok (tol 1e-6)\n");
    } else {
        printf("gdp_decode_fused bit-exact ok\n");
    }
    free(or_f); free(og_f); free(cr_f); free(cg_f); free(sr_f); free(sg_f);
    free(qraw); free(kraw); free(vraw); free(gate); free(dlog); free(blog); free(cs0); free(ss0);
    ds4_gpu_tensor_free(csq); ds4_gpu_tensor_free(csk); ds4_gpu_tensor_free(csv);
    ds4_gpu_tensor_free(qt); ds4_gpu_tensor_free(kt); ds4_gpu_tensor_free(vt); ds4_gpu_tensor_free(gt);
    ds4_gpu_tensor_free(dlt); ds4_gpu_tensor_free(blt); ds4_gpu_tensor_free(cs_ref); ds4_gpu_tensor_free(cs_got);
    ds4_gpu_tensor_free(ss_ref); ds4_gpu_tensor_free(ss_got); ds4_gpu_tensor_free(qc); ds4_gpu_tensor_free(kc);
    ds4_gpu_tensor_free(vc); ds4_gpu_tensor_free(gg); ds4_gpu_tensor_free(bg); ds4_gpu_tensor_free(os);
    ds4_gpu_tensor_free(out_ref); ds4_gpu_tensor_free(out_got);
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static uint16_t f32_to_f16_bits(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16u) & 0x8000u;
    int exp = (int)((x >> 23u) & 0xffu) - 127 + 15;
    uint32_t mant = x & 0x7fffffu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7c00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10u) | (mant >> 13u));
}

static void test_wave4_kernels(arena_t *a) {
    {
        const uint32_t T = 4, E = 3072, S = 3;
        const float eps = 1e-5f, mf = 0.1f;
        float *s_init = rand_vec((uint64_t)T * S * E, 1.0f);
        float *in0 = rand_vec((uint64_t)T * E, 1.0f);
        float *in1 = rand_vec((uint64_t)T * E, 1.0f);
        const uint64_t wl_off = arena_f32(a, S, -1.5f, 1.5f);
        const uint64_t rl_off = arena_f32(a, S, -1.5f, 1.5f);
        const uint64_t rd0_off = arena_f32(a, S, -1.5f, 1.5f);
        const uint64_t nw0_off = arena_f32(a, E, 0.5f, 1.5f);
        const uint64_t rd1_off = arena_f32(a, S, -1.5f, 1.5f);
        const uint64_t nw1_off = arena_f32(a, E, 0.5f, 1.5f);
        ds4_gpu_tensor *t_in0 = upload(in0, (uint64_t)T * E);
        ds4_gpu_tensor *t_in1 = upload(in1, (uint64_t)T * E);
        for (int mask = 0; mask < 4; mask++) {
            const bool has_in1 = (mask & 1) != 0;
            const bool has_out1 = (mask & 2) != 0;
            ds4_gpu_tensor *st_ref = upload(s_init, (uint64_t)T * S * E);
            ds4_gpu_tensor *st_got = upload(s_init, (uint64_t)T * S * E);
            ds4_gpu_tensor *ro0 = upload(NULL, (uint64_t)T * E);
            ds4_gpu_tensor *ro1 = upload(NULL, (uint64_t)T * E);
            ds4_gpu_tensor *go0 = upload(NULL, (uint64_t)T * E);
            ds4_gpu_tensor *go1 = upload(NULL, (uint64_t)T * E);
            if (has_in1) {
                require_ok(ds4_gpu_m5_add_wide_write(st_ref, t_in0, t_in1, a->base, a->size,
                                                     wl_off, rl_off, T, E, S, mf), "ex ref add_ww");
            } else {
                require_ok(ds4_gpu_m5_wide_write(st_ref, t_in0, a->base, a->size,
                                                 wl_off, rl_off, T, E, S, mf), "ex ref ww");
            }
            if (has_out1) {
                require_ok(ds4_gpu_m5_wide_mix_norm2(ro0, ro1, st_ref, a->base, a->size,
                                                     rd0_off, nw0_off, rd1_off, nw1_off,
                                                     T, E, S, eps), "ex ref mix2");
            } else {
                require_ok(ds4_gpu_m5_wide_mix_norm(ro0, st_ref, a->base, a->size,
                                                    rd0_off, nw0_off, T, E, S, eps), "ex ref mix1");
            }
            require_ok(ds4_gpu_m5_wide_write_mix_norm_ex(
                           go0, has_out1 ? go1 : NULL, st_got, t_in0, has_in1 ? t_in1 : NULL,
                           a->base, a->size, wl_off, rl_off, rd0_off, nw0_off,
                           has_out1 ? rd1_off : 0u, has_out1 ? nw1_off : 0u,
                           T, E, S, eps, mf), "wide_write_mix_norm_ex");
            float *sr = download(st_ref, (uint64_t)T * S * E);
            float *sg = download(st_got, (uint64_t)T * S * E);
            float *o0r = download(ro0, (uint64_t)T * E);
            float *o0g = download(go0, (uint64_t)T * E);
            if (memcmp(sr, sg, (size_t)T * S * E * sizeof(float)) != 0 ||
                memcmp(o0r, o0g, (size_t)T * E * sizeof(float)) != 0) {
                fprintf(stderr, "wide_write_mix_norm_ex bit mismatch mask=%d\n", mask);
                exit(1);
            }
            if (has_out1) {
                float *o1r = download(ro1, (uint64_t)T * E);
                float *o1g = download(go1, (uint64_t)T * E);
                if (memcmp(o1r, o1g, (size_t)T * E * sizeof(float)) != 0) {
                    double worst = 0.0;
                    uint64_t wi = 0;
                    for (uint64_t i = 0; i < (uint64_t)T * E; i++) {
                        double d = fabs((double)o1r[i] - (double)o1g[i]);
                        if (d > worst) { worst = d; wi = i; }
                    }
                    fprintf(stderr, "wide_write_mix_norm_ex out1 mismatch mask=%d at %llu: ref=%.8g got=%.8g diff=%.3g\n",
                            mask, (unsigned long long)wi, (double)o1r[wi], (double)o1g[wi], worst);
                    exit(1);
                }
                free(o1r); free(o1g);
            }
            free(sr); free(sg); free(o0r); free(o0g);
            ds4_gpu_tensor_free(st_ref); ds4_gpu_tensor_free(st_got);
            ds4_gpu_tensor_free(ro0); ds4_gpu_tensor_free(ro1);
            ds4_gpu_tensor_free(go0); ds4_gpu_tensor_free(go1);
        }
        free(s_init); free(in0); free(in1);
        ds4_gpu_tensor_free(t_in0); ds4_gpu_tensor_free(t_in1);
        printf("wide_write_mix_norm_ex 4-mode bit-exact ok\n");
    }

    {
        const uint32_t NK = 32768, H = 4, D = 128, pos0 = 32760;
        const float scale = 0.08838834764831845f / 2.0f;
        float *keys = rand_vec((uint64_t)NK * D, 1.0f);
        float *q = rand_vec(7ull * H * D, 1.0f);
        float *w = rand_vec(7ull * H, 1.0f);
        ds4_gpu_tensor *kt = upload(keys, (uint64_t)NK * D);
        ds4_gpu_tensor *qt = upload(q, 7ull * H * D);
        ds4_gpu_tensor *wt = upload(w, 7ull * H);
        ds4_gpu_tensor *s_ref = upload(NULL, 7ull * NK);
        ds4_gpu_tensor *s_got = upload(NULL, 7ull * NK);

        require_ok(ds4_gpu_core_indexer_score_one_tensor(s_ref, qt, wt, kt, NK, H, D, scale,
                                                        DS4_GPU_INDEX_KEYS_F32), "idx32k ref1");
        require_ok(ds4_gpu_m5_idx_scores_rows(s_got, qt, wt, kt, 1u, NK, H, D, NK - 1u, scale), "idx32k got1");
        float *r1 = download(s_ref, NK), *g1 = download(s_got, NK);
        if (memcmp(r1, g1, (size_t)NK * sizeof(float)) != 0) {
            fprintf(stderr, "idx_scores_rows T=1 bit mismatch vs score_one\n");
            exit(1);
        }
        free(r1); free(g1);

        require_ok(ds4_gpu_core_indexer_scores_batch_tensor(s_ref, qt, wt, kt, NK, 7u, pos0, 1u, H, D,
                                                           scale, DS4_GPU_INDEX_KEYS_F32), "idx32k ref7");
        require_ok(ds4_gpu_m5_idx_scores_rows(s_got, qt, wt, kt, 7u, NK, H, D, pos0, scale), "idx32k got7");
        float *r7 = download(s_ref, 7ull * NK), *g7 = download(s_got, 7ull * NK);
        if (memcmp(r7, g7, 7ull * NK * sizeof(float)) != 0) {
            fprintf(stderr, "idx_scores_rows T=7 bit mismatch vs scores_batch\n");
            exit(1);
        }
        free(r7); free(g7);

        const double tw0 = now_ms();
        while (now_ms() - tw0 < 160.0) {
            require_ok(ds4_gpu_begin_commands(), "idx warm begin");
            for (int it = 0; it < 16; it++)
                require_ok(ds4_gpu_m5_idx_scores_rows(s_got, qt, wt, kt, 7u, NK, H, D, pos0, scale), "idx warm");
            require_ok(ds4_gpu_end_commands(), "idx warm end");
        }
        const int iters = 64;
        const double t0 = now_ms();
        require_ok(ds4_gpu_begin_commands(), "idx bench begin");
        for (int it = 0; it < iters; it++)
            require_ok(ds4_gpu_m5_idx_scores_rows(s_got, qt, wt, kt, 7u, NK, H, D, pos0, scale), "idx bench");
        require_ok(ds4_gpu_end_commands(), "idx bench end");
        const double dt_ms = (now_ms() - t0) / iters;
        const double bytes = ((double)NK * D + 7.0 * NK) * sizeof(float);
        printf("idx_scores_rows @32K T=1 & T=7 0-ULP bit-exact ok (%.3f ms, %.1f GB/s)\n",
               dt_ms, (bytes / 1e9) / (dt_ms / 1e3));

        free(keys); free(q); free(w);
        ds4_gpu_tensor_free(kt); ds4_gpu_tensor_free(qt); ds4_gpu_tensor_free(wt);
        ds4_gpu_tensor_free(s_ref); ds4_gpu_tensor_free(s_got);
    }

    {
        const uint32_t T = 4, N = 512, K = 10;
        for (uint32_t bias_logit = 0; bias_logit < 2; bias_logit++) {
            const uint64_t lg_off = arena_f32(a, (uint64_t)T * N, -2.0f, 2.0f);
            float *logits = (float *)(a->base + lg_off);
            logits[11] = logits[3];
            logits[257] = logits[3];
            logits[511] = logits[3];
            const uint64_t bias_off = arena_f32(a, N, -0.5f, 0.5f);
            float *bw = (float *)(a->base + bias_off);
            bw[11] = bw[3];
            bw[257] = bw[3];
            bw[511] = bw[3];
            ds4_gpu_tensor *lt = upload(logits, (uint64_t)T * N);
            ds4_gpu_tensor *s_fast = upload(NULL, (uint64_t)T * K), *w_fast = upload(NULL, (uint64_t)T * K);
            ds4_gpu_tensor *s_ref = upload(NULL, (uint64_t)T * K), *w_ref = upload(NULL, (uint64_t)T * K);
            require_ok(ds4_gpu_m5_router_topk(s_fast, w_fast, lt, a->base, a->size, bias_off,
                                              T, N, K, bias_logit, 2.5f), "router512 fast");
            setenv("DS4_M5_DISABLE_FAST_ROUTER", "1", 1);
            require_ok(ds4_gpu_m5_router_topk(s_ref, w_ref, lt, a->base, a->size, bias_off,
                                              T, N, K, bias_logit, 2.5f), "router512 ref");
            unsetenv("DS4_M5_DISABLE_FAST_ROUTER");
            int32_t *sf = malloc((size_t)T * K * 4), *sr = malloc((size_t)T * K * 4);
            require_ok(ds4_gpu_tensor_read(s_fast, 0, sf, (size_t)T * K * 4), "r512 sf");
            require_ok(ds4_gpu_tensor_read(s_ref, 0, sr, (size_t)T * K * 4), "r512 sr");
            float *wf = download(w_fast, (uint64_t)T * K), *wr = download(w_ref, (uint64_t)T * K);
            if (memcmp(sf, sr, (size_t)T * K * 4) != 0 ||
                memcmp(wf, wr, (size_t)T * K * sizeof(float)) != 0) {
                fprintf(stderr, "router_topk 512 bit mismatch bias_logit=%u\n", bias_logit);
                exit(1);
            }
            free(sf); free(sr); free(wf); free(wr);
            ds4_gpu_tensor_free(lt); ds4_gpu_tensor_free(s_fast); ds4_gpu_tensor_free(w_fast);
            ds4_gpu_tensor_free(s_ref); ds4_gpu_tensor_free(w_ref);
        }
        printf("router_topk 512 fast path (with ties, score & logit) 0-ULP bit-exact ok\n");
    }

    {
        const uint32_t E = 3072, NF = 512, NQ = 768, T = 7;
        const uint64_t wf_off = arena_f32(a, (uint64_t)NF * E, -0.25f, 0.25f);
        const uint64_t q8_row_bytes = (E / 32u) * 34u;
        const uint64_t wq_off = arena_alloc(a, (uint64_t)NQ * q8_row_bytes);
        uint8_t *wq = a->base + wq_off;
        for (uint32_t r = 0; r < NQ; r++) {
            for (uint32_t b = 0; b < E / 32u; b++) {
                uint8_t *blk = wq + (uint64_t)r * q8_row_bytes + (uint64_t)b * 34u;
                const uint16_t d16 = f32_to_f16_bits(0.02f * (0.5f + 0.5f * fabsf(frand())));
                memcpy(blk, &d16, 2);
                for (uint32_t j = 0; j < 32u; j++) blk[2u + j] = (uint8_t)((int8_t)(frand() * 64.0f));
            }
        }
        float *x = rand_vec((uint64_t)T * E, 1.0f);
        ds4_gpu_tensor *xt = upload(x, (uint64_t)T * E);
        ds4_gpu_tensor *of_got = upload(NULL, (uint64_t)T * NF), *oq_got = upload(NULL, (uint64_t)T * NQ);
        ds4_gpu_tensor *of_ref = upload(NULL, (uint64_t)T * NF), *oq_ref = upload(NULL, (uint64_t)T * NQ);
        ds4_gpu_tensor *of_1 = upload(NULL, NF), *oq_1 = upload(NULL, NQ);
        require_ok(ds4_gpu_m5_moe_gate_latent_mv(of_got, oq_got, xt, a->base, a->size,
                                                 wf_off, NF, wq_off, NQ, T, E), "gate_latent T=7");
        require_ok(ds4_gpu_m5_moe_gate_latent_mv(of_1, oq_1, xt, a->base, a->size,
                                                 wf_off, NF, wq_off, NQ, 1u, E), "gate_latent T=1");
        require_ok(ds4_gpu_matmul_f32_tensor(of_ref, a->base, a->size, wf_off, E, NF, xt, T), "gl ref f32");
        require_ok(ds4_gpu_matmul_q8_0_batch_rows_tensor(oq_ref, a->base, a->size, wq_off, E, NQ, xt, T), "gl ref q8");
        float *fg = download(of_got, (uint64_t)T * NF), *qg = download(oq_got, (uint64_t)T * NQ);
        float *fr = download(of_ref, (uint64_t)T * NF), *qr = download(oq_ref, (uint64_t)T * NQ);
        float *f1 = download(of_1, NF), *q1 = download(oq_1, NQ);
        if (memcmp(fg, f1, (size_t)NF * sizeof(float)) != 0 ||
            memcmp(qg, q1, (size_t)NQ * sizeof(float)) != 0) {
            fprintf(stderr, "moe_gate_latent_mv T=1 vs T=7 row0 bit mismatch\n");
            exit(1);
        }
        double *frd = malloc((size_t)T * NF * sizeof(double));
        double *qrd = malloc((size_t)T * NQ * sizeof(double));
        for (uint64_t i = 0; i < (uint64_t)T * NF; i++) frd[i] = fr[i];
        for (uint64_t i = 0; i < (uint64_t)T * NQ; i++) qrd[i] = qr[i];
        check_close("moe_gate_latent f32", fg, frd, (uint64_t)T * NF, 1e-5);
        check_close("moe_gate_latent q8", qg, qrd, (uint64_t)T * NQ, 1e-5);

        const int iters = 64;
        const double t0 = now_ms();
        require_ok(ds4_gpu_begin_commands(), "gl bench begin");
        for (int it = 0; it < iters; it++)
            require_ok(ds4_gpu_m5_moe_gate_latent_mv(of_1, oq_1, xt, a->base, a->size,
                                                     wf_off, NF, wq_off, NQ, 1u, E), "gl bench");
        require_ok(ds4_gpu_end_commands(), "gl bench end");
        const double dt_ms = (now_ms() - t0) / iters;
        const double w_bytes = (double)NF * E * sizeof(float) + (double)NQ * q8_row_bytes;
        printf("moe_gate_latent_mv parity & T=1/T=7 0-ULP ok (T=1: %.3f ms, %.1f GB/s)\n",
               dt_ms, (w_bytes / 1e9) / (dt_ms / 1e3));

        free(frd); free(qrd); free(fg); free(qg); free(fr); free(qr); free(f1); free(q1); free(x);
        ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(of_got); ds4_gpu_tensor_free(oq_got);
        ds4_gpu_tensor_free(of_ref); ds4_gpu_tensor_free(oq_ref);
        ds4_gpu_tensor_free(of_1); ds4_gpu_tensor_free(oq_1);
    }

    {
        const uint32_t T = 128, c0 = 256, c1 = 768, c2 = 384, K = 4, hist = 3;
        const uint32_t ctot = c0 + c1 + c2;
        float *x0 = rand_vec((uint64_t)T * c0, 1.0f);
        float *x1 = rand_vec((uint64_t)T * c1, 1.0f);
        float *x2 = rand_vec((uint64_t)T * c2, 1.0f);
        float *st0 = rand_vec((uint64_t)ctot * hist, 0.5f);
        const uint64_t w0 = arena_f32(a, (uint64_t)c0 * K, -1.0f, 1.0f);
        const uint64_t w1 = arena_f32(a, (uint64_t)c1 * K, -1.0f, 1.0f);
        const uint64_t w2 = arena_f32(a, (uint64_t)c2 * K, -1.0f, 1.0f);
        ds4_gpu_tensor *xt0 = upload(x0, (uint64_t)T * c0), *xt1 = upload(x1, (uint64_t)T * c1), *xt2 = upload(x2, (uint64_t)T * c2);
        ds4_gpu_tensor *go0 = upload(NULL, (uint64_t)T * c0), *go1 = upload(NULL, (uint64_t)T * c1), *go2 = upload(NULL, (uint64_t)T * c2);
        ds4_gpu_tensor *ro0 = upload(NULL, (uint64_t)T * c0), *ro1 = upload(NULL, (uint64_t)T * c1), *ro2 = upload(NULL, (uint64_t)T * c2);
        ds4_gpu_tensor *gs = upload(st0, (uint64_t)ctot * hist), *rs = upload(st0, (uint64_t)ctot * hist);
        ds4_gpu_tensor *gs0 = ds4_gpu_tensor_view(gs, 0, (uint64_t)c0 * hist * 4);
        ds4_gpu_tensor *gs1 = ds4_gpu_tensor_view(gs, (uint64_t)c0 * hist * 4, (uint64_t)c1 * hist * 4);
        ds4_gpu_tensor *gs2 = ds4_gpu_tensor_view(gs, (uint64_t)(c0 + c1) * hist * 4, (uint64_t)c2 * hist * 4);
        ds4_gpu_tensor *rs0 = ds4_gpu_tensor_view(rs, 0, (uint64_t)c0 * hist * 4);
        ds4_gpu_tensor *rs1 = ds4_gpu_tensor_view(rs, (uint64_t)c0 * hist * 4, (uint64_t)c1 * hist * 4);
        ds4_gpu_tensor *rs2 = ds4_gpu_tensor_view(rs, (uint64_t)(c0 + c1) * hist * 4, (uint64_t)c2 * hist * 4);
        require_ok(ds4_gpu_m5_gdp_conv3_silu(go0, gs0, xt0, go1, gs1, xt1, go2, gs2, xt2,
                                             a->base, a->size, w0, w1, w2, T, c0, c1, c2, K), "conv3 vec4");
        setenv("DS4_M5_DISABLE_CONV3_VEC4", "1", 1);
        require_ok(ds4_gpu_m5_gdp_conv3_silu(ro0, rs0, xt0, ro1, rs1, xt1, ro2, rs2, xt2,
                                             a->base, a->size, w0, w1, w2, T, c0, c1, c2, K), "conv3 ref");
        unsetenv("DS4_M5_DISABLE_CONV3_VEC4");
        float *g0f = download(go0, (uint64_t)T * c0), *r0f = download(ro0, (uint64_t)T * c0);
        float *g1f = download(go1, (uint64_t)T * c1), *r1f = download(ro1, (uint64_t)T * c1);
        float *g2f = download(go2, (uint64_t)T * c2), *r2f = download(ro2, (uint64_t)T * c2);
        float *gsf = download(gs, (uint64_t)ctot * hist), *rsf = download(rs, (uint64_t)ctot * hist);
        if (memcmp(g0f, r0f, (size_t)T * c0 * 4) != 0 ||
            memcmp(g1f, r1f, (size_t)T * c1 * 4) != 0 ||
            memcmp(g2f, r2f, (size_t)T * c2 * 4) != 0 ||
            memcmp(gsf, rsf, (size_t)ctot * hist * 4) != 0) {
            fprintf(stderr, "gdp_conv3_silu_vec4 bit mismatch\n");
            exit(1);
        }
        printf("gdp_conv3_silu_vec4 (t_tile=32) 0-ULP bit-exact ok\n");
        free(g0f); free(r0f); free(g1f); free(r1f); free(g2f); free(r2f); free(gsf); free(rsf);
        free(x0); free(x1); free(x2); free(st0);
        ds4_gpu_tensor_free(gs0); ds4_gpu_tensor_free(gs1); ds4_gpu_tensor_free(gs2);
        ds4_gpu_tensor_free(rs0); ds4_gpu_tensor_free(rs1); ds4_gpu_tensor_free(rs2);
        ds4_gpu_tensor_free(gs); ds4_gpu_tensor_free(rs);
        ds4_gpu_tensor_free(xt0); ds4_gpu_tensor_free(xt1); ds4_gpu_tensor_free(xt2);
        ds4_gpu_tensor_free(go0); ds4_gpu_tensor_free(go1); ds4_gpu_tensor_free(go2);
        ds4_gpu_tensor_free(ro0); ds4_gpu_tensor_free(ro1); ds4_gpu_tensor_free(ro2);
    }

    {
        const uint32_t T = 64, H = 24, D = 128, V = 64, house = 3;
        const uint64_t s_n = (uint64_t)H * V * D;
        float *q = rand_vec((uint64_t)T * H * D, 1.0f);
        float *k = rand_vec((uint64_t)T * H * house * D, 1.0f);
        float *v = rand_vec((uint64_t)T * H * house * V, 1.0f);
        float *g = rand_vec((uint64_t)T * H, 0.1f);
        float *beta = malloc((size_t)T * H * house * sizeof(float));
        for (uint64_t i = 0; i < (uint64_t)T * H * house; i++) beta[i] = 0.5f + 0.5f * fabsf(frand());
        float *st0 = rand_vec(s_n, 0.02f);
        ds4_gpu_tensor *qt = upload(q, (uint64_t)T * H * D), *kt = upload(k, (uint64_t)T * H * house * D);
        ds4_gpu_tensor *vt = upload(v, (uint64_t)T * H * house * V), *gt = upload(g, (uint64_t)T * H);
        ds4_gpu_tensor *bt = upload(beta, (uint64_t)T * H * house);
        ds4_gpu_tensor *st_v32 = upload(st0, s_n), *st_v16 = upload(st0, s_n);
        ds4_gpu_tensor *o_v32 = upload(NULL, (uint64_t)T * H * V), *o_v16 = upload(NULL, (uint64_t)T * H * V);
        setenv("DS4_M5_GDP_WY_SCAN_V32", "1", 1);
        require_ok(ds4_gpu_m5_gdp_scan(o_v32, st_v32, qt, kt, vt, gt, bt, T, H, house, D, V), "wy scan v32");
        unsetenv("DS4_M5_GDP_WY_SCAN_V32");
        setenv("DS4_M5_DISABLE_GDP_WY_SCAN_V32", "1", 1);
        require_ok(ds4_gpu_m5_gdp_scan(o_v16, st_v16, qt, kt, vt, gt, bt, T, H, house, D, V), "wy scan v16");
        unsetenv("DS4_M5_DISABLE_GDP_WY_SCAN_V32");
        float *go = download(o_v32, (uint64_t)T * H * V), *ro = download(o_v16, (uint64_t)T * H * V);
        float *gs = download(st_v32, s_n), *rs = download(st_v16, s_n);
        if (memcmp(go, ro, (size_t)T * H * V * 4) != 0 ||
            memcmp(gs, rs, (size_t)s_n * 4) != 0) {
            fprintf(stderr, "gdp_wy_scan_v32 bit mismatch vs v16\n");
            exit(1);
        }
        printf("gdp_wy_scan_v32 (T=64, H=24) 0-ULP bit-exact ok\n");
        free(go); free(ro); free(gs); free(rs); free(q); free(k); free(v); free(g); free(beta); free(st0);
        ds4_gpu_tensor_free(qt); ds4_gpu_tensor_free(kt); ds4_gpu_tensor_free(vt); ds4_gpu_tensor_free(gt);
        ds4_gpu_tensor_free(bt); ds4_gpu_tensor_free(st_v32); ds4_gpu_tensor_free(st_v16);
        ds4_gpu_tensor_free(o_v32); ds4_gpu_tensor_free(o_v16);
    }

    {
        const uint32_t T = 40, H = 4, D = 128, V = 64, house = 3;
        const uint64_t s_n = (uint64_t)H * V * D;
        float *q = rand_vec((uint64_t)T * H * D, 1.0f);
        float *k = rand_vec((uint64_t)T * H * house * D, 1.0f);
        float *v = rand_vec((uint64_t)T * H * house * V, 1.0f);
        float *g = malloc((size_t)T * H * sizeof(float));
        for (uint64_t i = 0; i < (uint64_t)T * H; i++) g[i] = -7.5f - 2.0f * fabsf(frand());
        float *beta = malloc((size_t)T * H * house * sizeof(float));
        for (uint64_t i = 0; i < (uint64_t)T * H * house; i++) beta[i] = 0.5f + 0.5f * fabsf(frand());
        float *st0 = rand_vec(s_n, 0.02f);
        ds4_gpu_tensor *qt = upload(q, (uint64_t)T * H * D), *kt = upload(k, (uint64_t)T * H * house * D);
        ds4_gpu_tensor *vt = upload(v, (uint64_t)T * H * house * V), *gt = upload(g, (uint64_t)T * H);
        ds4_gpu_tensor *bt = upload(beta, (uint64_t)T * H * house);
        ds4_gpu_tensor *st_wy = upload(st0, s_n), *st_pf = upload(st0, s_n);
        ds4_gpu_tensor *o_wy = upload(NULL, (uint64_t)T * H * V), *o_pf = upload(NULL, (uint64_t)T * H * V);
        setenv("DS4_M5_GDP_WY_SCAN_V32", "1", 1);
        require_ok(ds4_gpu_m5_gdp_scan(o_wy, st_wy, qt, kt, vt, gt, bt, T, H, house, D, V), "wy steep");
        unsetenv("DS4_M5_GDP_WY_SCAN_V32");
        setenv("DS4_M5_DISABLE_GDP_WY", "1", 1);
        require_ok(ds4_gpu_m5_gdp_scan(o_pf, st_pf, qt, kt, vt, gt, bt, T, H, house, D, V), "pf steep");
        unsetenv("DS4_M5_DISABLE_GDP_WY");
        float *go = download(o_wy, (uint64_t)T * H * V), *ro = download(o_pf, (uint64_t)T * H * V);
        float *gs = download(st_wy, s_n), *rs = download(st_pf, s_n);
        double *rod = malloc((size_t)T * H * V * sizeof(double));
        double *rsd = malloc((size_t)s_n * sizeof(double));
        for (uint64_t i = 0; i < (uint64_t)T * H * V; i++) rod[i] = ro[i];
        for (uint64_t i = 0; i < s_n; i++) rsd[i] = rs[i];
        check_close("gdp_wy_steep_decay out", go, rod, (uint64_t)T * H * V, 2e-3);
        check_close("gdp_wy_steep_decay state", gs, rsd, s_n, 2e-3);
        printf("gdp_wy_scan steep-decay (-120 log-decay, no NaN/Inf) ok\n");
        free(rod); free(rsd); free(go); free(ro); free(gs); free(rs);
        free(q); free(k); free(v); free(g); free(beta); free(st0);
        ds4_gpu_tensor_free(qt); ds4_gpu_tensor_free(kt); ds4_gpu_tensor_free(vt); ds4_gpu_tensor_free(gt);
        ds4_gpu_tensor_free(bt); ds4_gpu_tensor_free(st_wy); ds4_gpu_tensor_free(st_pf);
        ds4_gpu_tensor_free(o_wy); ds4_gpu_tensor_free(o_pf);
    }
}

static uint64_t arena_q8_0(arena_t *a, uint32_t in_dim, uint32_t out_dim) {
    const uint64_t row_bytes = ((uint64_t)in_dim / 32u) * 34u;
    const uint64_t off = arena_alloc(a, (uint64_t)out_dim * row_bytes);
    uint8_t *w = a->base + off;
    for (uint32_t r = 0; r < out_dim; r++) {
        for (uint32_t b = 0; b < in_dim / 32u; b++) {
            uint8_t *blk = w + (uint64_t)r * row_bytes + (uint64_t)b * 34u;
            const uint16_t d16 = f32_to_f16_bits(0.02f * (0.5f + 0.5f * fabsf(frand())));
            memcpy(blk, &d16, 2);
            for (uint32_t j = 0; j < 32u; j++) blk[2u + j] = (uint8_t)((int8_t)(frand() * 64.0f));
        }
    }
    return off;
}

static void test_wave9_kernels(arena_t *a) {
    {
        const uint32_t E = 3072, NF = 512, NQ = 768;
        const uint64_t q8_row_bytes = ((uint64_t)E / 32u) * 34u;
        const uint32_t n_rot = 14u;
        uint64_t wf_offs[14], wq_offs[14];
        for (uint32_t s = 0; s < n_rot; s++) {
            wf_offs[s] = arena_f32(a, (uint64_t)NF * E, -0.25f, 0.25f);
            wq_offs[s] = arena_q8_0(a, E, NQ);
        }
        float *x = rand_vec(8ull * E, 1.0f);
        ds4_gpu_tensor *xt = upload(x, 8ull * E);
        ds4_gpu_tensor *of_1 = upload(NULL, NF), *oq_1 = upload(NULL, NQ);
        require_ok(ds4_gpu_m5_moe_gate_latent_mv(of_1, oq_1, xt, a->base, a->size,
                                                 wf_offs[0], NF, wq_offs[0], NQ, 1u, E), "w9 gl T=1");
        float *f1 = download(of_1, NF), *q1 = download(oq_1, NQ);
        for (uint32_t T = 2u; T <= 8u; T++) {
            ds4_gpu_tensor *of_t = upload(NULL, (uint64_t)T * NF);
            ds4_gpu_tensor *oq_t = upload(NULL, (uint64_t)T * NQ);
            require_ok(ds4_gpu_m5_moe_gate_latent_mv(of_t, oq_t, xt, a->base, a->size,
                                                     wf_offs[0], NF, wq_offs[0], NQ, T, E), "w9 gl T");
            float *ft = download(of_t, (uint64_t)T * NF);
            float *qt = download(oq_t, (uint64_t)T * NQ);
            if (memcmp(ft, f1, (size_t)NF * sizeof(float)) != 0 ||
                memcmp(qt, q1, (size_t)NQ * sizeof(float)) != 0) {
                fprintf(stderr, "w9 moe_gate_latent_mv row0 bit mismatch T=%u\n", T);
                exit(1);
            }
            free(ft); free(qt);
            ds4_gpu_tensor_free(of_t); ds4_gpu_tensor_free(oq_t);
        }
        ds4_gpu_tensor *of_7 = upload(NULL, 7ull * NF), *oq_7 = upload(NULL, 7ull * NQ);
        const double tw0 = now_ms();
        while (now_ms() - tw0 < 160.0) {
            require_ok(ds4_gpu_begin_commands(), "w9 gl warm begin");
            for (uint32_t s = 0; s < n_rot; s++)
                require_ok(ds4_gpu_m5_moe_gate_latent_mv(of_7, oq_7, xt, a->base, a->size,
                                                         wf_offs[s], NF, wq_offs[s], NQ, 7u, E), "w9 gl warm");
            require_ok(ds4_gpu_end_commands(), "w9 gl warm end");
        }
        const int batches = 8;
        const double t1_0 = now_ms();
        require_ok(ds4_gpu_begin_commands(), "w9 gl1 begin");
        for (int b = 0; b < batches; b++)
            for (uint32_t s = 0; s < n_rot; s++)
                require_ok(ds4_gpu_m5_moe_gate_latent_mv(of_1, oq_1, xt, a->base, a->size,
                                                         wf_offs[s], NF, wq_offs[s], NQ, 1u, E), "w9 gl1");
        require_ok(ds4_gpu_end_commands(), "w9 gl1 end");
        const double dt1_ms = (now_ms() - t1_0) / (batches * (int)n_rot);

        const double t7_0 = now_ms();
        require_ok(ds4_gpu_begin_commands(), "w9 gl7 begin");
        for (int b = 0; b < batches; b++)
            for (uint32_t s = 0; s < n_rot; s++)
                require_ok(ds4_gpu_m5_moe_gate_latent_mv(of_7, oq_7, xt, a->base, a->size,
                                                         wf_offs[s], NF, wq_offs[s], NQ, 7u, E), "w9 gl7");
        require_ok(ds4_gpu_end_commands(), "w9 gl7 end");
        const double dt7_ms = (now_ms() - t7_0) / (batches * (int)n_rot);
        const double w_bytes = (double)NF * E * sizeof(float) + (double)NQ * q8_row_bytes;
        printf("w9 moe_gate_latent_mv T=1..8 0-ULP ok (cold-DRAM T=1: %.3f ms %.1f GB/s | T=7: %.3f ms %.1f GB/s)\n",
               dt1_ms, (w_bytes / 1e9) / (dt1_ms / 1e3),
               dt7_ms, ((w_bytes + 7.0 * (E + NF + NQ) * 4.0) / 1e9) / (dt7_ms / 1e3));
        free(f1); free(q1); free(x);
        ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(of_1); ds4_gpu_tensor_free(oq_1);
        ds4_gpu_tensor_free(of_7); ds4_gpu_tensor_free(oq_7);
    }

    {
        const uint32_t E = 3072;
        const uint64_t dims[6] = { 512, 1536, 768, 256, 24, 72 };
        uint64_t w_offs[6];
        for (int i = 0; i < 6; i++) w_offs[i] = arena_q8_0(a, E, (uint32_t)dims[i]);
        float *x = rand_vec(7ull * E, 1.0f);
        ds4_gpu_tensor *xt = upload(x, 7ull * E);
        const uint32_t ts[3] = { 1u, 3u, 7u };
        for (int ti = 0; ti < 3; ti++) {
            const uint32_t T = ts[ti];
            for (uint32_t cnt = 5u; cnt <= 6u; cnt++) {
                ds4_gpu_tensor *got[6] = {0}, *ref[6] = {0};
                for (uint32_t i = 0; i < cnt; i++) {
                    got[i] = upload(NULL, (uint64_t)T * dims[i]);
                    ref[i] = upload(NULL, (uint64_t)T * dims[i]);
                }
                require_ok(ds4_gpu_m5_join6_q8_mv(cnt, got, w_offs, dims, xt, a->base, a->size, T, E),
                           "w9 join6");
                ds4_gpu_matvec_join_item items0[4], items1[2];
                for (uint32_t i = 0; i < 4u; i++) {
                    items0[i] = (ds4_gpu_matvec_join_item){
                        .out = ref[i], .weight_offset = w_offs[i], .weight_type = 8u, .out_dim = dims[i], .x = xt
                    };
                }
                if (T == 1u) {
                    require_ok(ds4_gpu_matmul_join_decode_tensor(items0, 4, a->base, a->size, E, xt), "w9 j4 dec");
                    if (cnt == 5u) {
                        require_ok(ds4_gpu_matmul_q8_0_tensor(ref[4], a->base, a->size, w_offs[4], E, dims[4], xt, 1u),
                                   "w9 j1 dec");
                    } else {
                        for (uint32_t i = 0; i < 2u; i++) {
                            items1[i] = (ds4_gpu_matvec_join_item){
                                .out = ref[4u + i], .weight_offset = w_offs[4u + i],
                                .weight_type = 8u, .out_dim = dims[4u + i], .x = xt
                            };
                        }
                        require_ok(ds4_gpu_matmul_join_decode_tensor(items1, 2, a->base, a->size, E, xt), "w9 j2 dec");
                    }
                } else {
                    require_ok(ds4_gpu_matmul_join_rows_tensor(items0, 4, a->base, a->size, E, xt, T), "w9 j4 rows");
                    if (cnt == 5u) {
                        require_ok(ds4_gpu_matmul_q8_0_batch_rows_tensor(ref[4], a->base, a->size, w_offs[4], E, dims[4], xt, T),
                                   "w9 j1 rows");
                    } else {
                        for (uint32_t i = 0; i < 2u; i++) {
                            items1[i] = (ds4_gpu_matvec_join_item){
                                .out = ref[4u + i], .weight_offset = w_offs[4u + i],
                                .weight_type = 8u, .out_dim = dims[4u + i], .x = xt
                            };
                        }
                        require_ok(ds4_gpu_matmul_join_rows_tensor(items1, 2, a->base, a->size, E, xt, T), "w9 j2 rows");
                    }
                }
                for (uint32_t i = 0; i < cnt; i++) {
                    float *gf = download(got[i], (uint64_t)T * dims[i]);
                    float *rf = download(ref[i], (uint64_t)T * dims[i]);
                    if (memcmp(gf, rf, (size_t)T * dims[i] * sizeof(float)) != 0) {
                        fprintf(stderr, "w9 join6 bit mismatch cnt=%u T=%u out=%u\n", cnt, T, i);
                        exit(1);
                    }
                    free(gf); free(rf);
                    ds4_gpu_tensor_free(got[i]); ds4_gpu_tensor_free(ref[i]);
                }
            }
        }
        printf("w9 join6_q8_mv (5-way & 6-way, T=1,3,7) 0-ULP bit-exact ok\n");
        free(x);
        ds4_gpu_tensor_free(xt);
    }

    {
        const uint32_t E = 3072;
        const uint32_t out_dims[2] = { 4096u, 777u };
        const uint32_t ts[3] = { 1u, 3u, 7u };
        float *x = rand_vec(7ull * E, 1.5f);
        ds4_gpu_tensor *xt = upload(x, 7ull * E);
        for (int oi = 0; oi < 2; oi++) {
            const uint32_t OD = out_dims[oi];
            const uint64_t w_off = arena_q8_0(a, E, OD);
            for (int ti = 0; ti < 3; ti++) {
                const uint32_t T = ts[ti];
                ds4_gpu_tensor *got = upload(NULL, (uint64_t)T * OD);
                ds4_gpu_tensor *ref = upload(NULL, (uint64_t)T * OD);
                require_ok(ds4_gpu_m5_q8_0_relu2_mv(got, a->base, a->size, w_off, E, OD, xt, T, 7.0f),
                           "w9 q8_relu2 fused");
                if (T == 1u) {
                    require_ok(ds4_gpu_matmul_q8_0_tensor(ref, a->base, a->size, w_off, E, OD, xt, 1u),
                               "w9 q8_relu2 ref1");
                } else {
                    require_ok(ds4_gpu_matmul_q8_0_batch_rows_tensor(ref, a->base, a->size, w_off, E, OD, xt, T),
                               "w9 q8_relu2 refT");
                }
                require_ok(ds4_gpu_m5_clamped_relu2(ref, ref, T * OD, 7.0f), "w9 q8_relu2 clamp");
                float *gf = download(got, (uint64_t)T * OD);
                float *rf = download(ref, (uint64_t)T * OD);
                if (memcmp(gf, rf, (size_t)T * OD * sizeof(float)) != 0) {
                    fprintf(stderr, "w9 q8_0_relu2_mv bit mismatch OD=%u T=%u\n", OD, T);
                    exit(1);
                }
                free(gf); free(rf);
                ds4_gpu_tensor_free(got); ds4_gpu_tensor_free(ref);
            }
        }
        float probe_src[16];
        float probe_dst[8] = {0};
        for (int i = 0; i < 16; i++) probe_src[i] = (float)(i + 1) * 0.25f;
        ds4_gpu_tensor *pt = upload(probe_src, 16u);
        require_ok(ds4_gpu_m5_read_synced_tensor_unwaited(pt, 4u * sizeof(float), probe_dst, 8u * sizeof(float)),
                   "w9 unwaited read");
        require_ok(memcmp(probe_dst, probe_src + 4, 8u * sizeof(float)) == 0, "w9 unwaited bytes");
        require_ok(ds4_gpu_m5_read_synced_tensor_unwaited(pt, 12u * sizeof(float), probe_dst, 8u * sizeof(float)) == 0,
                   "w9 unwaited oob");
        ds4_gpu_tensor_free(pt);
        printf("w9 q8_0_relu2_mv (vec4 & scalar, T=1,3,7) 0-ULP & unwaited read ok\n");
        free(x);
        ds4_gpu_tensor_free(xt);
    }

    {
        const uint32_t T = 1024, H = 24, D = 128, V = 64, house = 3;
        const uint64_t s_n = (uint64_t)H * V * D;
        float *q = rand_vec((uint64_t)T * H * D, 1.0f);
        float *k = rand_vec((uint64_t)T * H * house * D, 1.0f);
        float *v = rand_vec((uint64_t)T * H * house * V, 1.0f);
        float *g = rand_vec((uint64_t)T * H, 0.1f);
        float *beta = malloc((size_t)T * H * house * sizeof(float));
        for (uint64_t i = 0; i < (uint64_t)T * H * house; i++) beta[i] = 0.5f + 0.5f * fabsf(frand());
        float *st0 = rand_vec(s_n, 0.02f);
        ds4_gpu_tensor *qt = upload(q, (uint64_t)T * H * D), *kt = upload(k, (uint64_t)T * H * house * D);
        ds4_gpu_tensor *vt = upload(v, (uint64_t)T * H * house * V), *gt = upload(g, (uint64_t)T * H);
        ds4_gpu_tensor *bt = upload(beta, (uint64_t)T * H * house);
        ds4_gpu_tensor *st = upload(st0, s_n), *ot = upload(NULL, (uint64_t)T * H * V);
        const double tw0 = now_ms();
        while (now_ms() - tw0 < 160.0) {
            require_ok(ds4_gpu_begin_commands(), "wy warm begin");
            for (int it = 0; it < 4; it++)
                require_ok(ds4_gpu_m5_gdp_scan(ot, st, qt, kt, vt, gt, bt, T, H, house, D, V), "wy warm");
            require_ok(ds4_gpu_end_commands(), "wy warm end");
        }
        require_ok(ds4_gpu_tensor_write(st, 0, st0, s_n * sizeof(float)), "wy96 reset st");
        require_ok(ds4_gpu_begin_commands(), "wy96 parity begin");
        require_ok(ds4_gpu_m5_gdp_scan(ot, st, qt, kt, vt, gt, bt, T, H, house, D, V), "wy96 parity");
        require_ok(ds4_gpu_end_commands(), "wy96 parity end");
        float *out96 = download(ot, (uint64_t)T * H * V);
        float *st96 = download(st, s_n);
        double *ref_out96 = malloc((size_t)T * H * V * sizeof(double));
        double *ref_st96 = malloc((size_t)s_n * sizeof(double));
        require_ok(ref_out96 != NULL && ref_st96 != NULL, "wy96 ref alloc");
        for (uint64_t i = 0; i < (uint64_t)T * H * V; i++) ref_out96[i] = (double)out96[i];
        for (uint64_t i = 0; i < s_n; i++) ref_st96[i] = (double)st96[i];

        const int iters = 16;
        const double t96_0 = now_ms();
        require_ok(ds4_gpu_begin_commands(), "wy96 begin");
        for (int it = 0; it < iters; it++)
            require_ok(ds4_gpu_m5_gdp_scan(ot, st, qt, kt, vt, gt, bt, T, H, house, D, V), "wy96");
        require_ok(ds4_gpu_end_commands(), "wy96 end");
        const double dt96_ms = (now_ms() - t96_0) / iters;

        setenv("DS4_M5_GDP_WY_SCAN_V32", "1", 1);
        require_ok(ds4_gpu_tensor_write(st, 0, st0, s_n * sizeof(float)), "wy48 reset st");
        require_ok(ds4_gpu_tensor_fill_f32(ot, 0.0f, (uint64_t)T * H * V), "wy48 zero ot");
        require_ok(ds4_gpu_begin_commands(), "wy48 parity begin");
        require_ok(ds4_gpu_m5_gdp_scan(ot, st, qt, kt, vt, gt, bt, T, H, house, D, V), "wy48 parity");
        require_ok(ds4_gpu_end_commands(), "wy48 parity end");
        float *out48 = download(ot, (uint64_t)T * H * V);
        float *st48 = download(st, s_n);
        check_close("wy48 vs wy96 out", out48, ref_out96, (uint64_t)T * H * V, 1e-4);
        check_close("wy48 vs wy96 state", st48, ref_st96, s_n, 1e-4);
        free(out96); free(st96); free(ref_out96); free(ref_st96); free(out48); free(st48);

        const double t48_0 = now_ms();
        require_ok(ds4_gpu_begin_commands(), "wy48 begin");
        for (int it = 0; it < iters; it++)
            require_ok(ds4_gpu_m5_gdp_scan(ot, st, qt, kt, vt, gt, bt, T, H, house, D, V), "wy48");
        require_ok(ds4_gpu_end_commands(), "wy48 end");
        const double dt48_ms = (now_ms() - t48_0) / iters;
        unsetenv("DS4_M5_GDP_WY_SCAN_V32");
        printf("w9 gdp_wy_scan T=1024 H=24: default 96-TG %.3f ms vs v32 48-TG %.3f ms (parity ok)\n", dt96_ms, dt48_ms);
        free(q); free(k); free(v); free(g); free(beta); free(st0);
        ds4_gpu_tensor_free(qt); ds4_gpu_tensor_free(kt); ds4_gpu_tensor_free(vt); ds4_gpu_tensor_free(gt);
        ds4_gpu_tensor_free(bt); ds4_gpu_tensor_free(st); ds4_gpu_tensor_free(ot);
    }
}

static void test_weighted_sum_masked(void) {
    const uint32_t widths[2] = { 768u, 770u };
    for (int wi = 0; wi < 2; wi++) {
        const uint32_t T = 4u, K = 10u, W = widths[wi];
        float *parts = rand_vec((uint64_t)T * K * W, 1.0f);
        float *w = rand_vec((uint64_t)T * K, 1.0f);
        int32_t *sel = malloc((size_t)T * K * sizeof(int32_t));
        double *ref = calloc((size_t)T * W, sizeof(double));
        for (uint32_t t = 0; t < T; t++) {
            for (uint32_t k = 0; k < K; k++) {
                const bool owned = ((t + k) % 3u) != 0u;
                sel[(size_t)t * K + k] = owned ? (int32_t)(k * 17u) : -1;
                if (!owned) {
                    const uint32_t qnan = 0x7fc00000u;
                    for (uint32_t c = 0; c < W; c++)
                        memcpy(&parts[((uint64_t)t * K + k) * W + c], &qnan, sizeof(float));
                } else {
                    for (uint32_t c = 0; c < W; c++)
                        ref[(size_t)t * W + c] += (double)w[(size_t)t * K + k] *
                                                  (double)parts[((uint64_t)t * K + k) * W + c];
                }
            }
        }
        ds4_gpu_tensor *pt = upload(parts, (uint64_t)T * K * W);
        ds4_gpu_tensor *wt = upload(w, (uint64_t)T * K);
        ds4_gpu_tensor *st = ds4_gpu_tensor_alloc((uint64_t)T * K * sizeof(int32_t));
        require_ok(ds4_gpu_tensor_write(st, 0, sel, (uint64_t)T * K * sizeof(int32_t)), "wsm write sel");
        ds4_gpu_tensor *ot = upload(NULL, (uint64_t)T * W);
        require_ok(ds4_gpu_m5_weighted_sum_masked(ot, pt, wt, st, T, K, W), "weighted_sum_masked");
        float *got = download(ot, (uint64_t)T * W);
        check_close("weighted_sum_masked", got, ref, (uint64_t)T * W, 1e-5);
        free(parts); free(w); free(sel); free(ref); free(got);
        ds4_gpu_tensor_free(pt); ds4_gpu_tensor_free(wt); ds4_gpu_tensor_free(st); ds4_gpu_tensor_free(ot);
    }
    printf("weighted_sum_masked (vec4 & scalar, NaN-safe) ok\n");
}

static void test_weighted_sum_masked_i64_associative(void) {
    const uint32_t T = 5u, K = 8u, W = 1280u;
    const uint64_t n = (uint64_t)T * W;
    float *parts = rand_vec((uint64_t)T * K * W, 3.0f);
    float *w = rand_vec((uint64_t)T * K, 1.0f);
    float *shared = rand_vec(n, 2.0f);
    int32_t *sel_all = malloc((size_t)T * K * sizeof(int32_t));
    for (uint32_t i = 0; i < T * K; i++) sel_all[i] = (int32_t)(i % 64u);

    ds4_gpu_tensor *pt_all = upload(parts, (uint64_t)T * K * W);
    ds4_gpu_tensor *wt = upload(w, (uint64_t)T * K);
    ds4_gpu_tensor *st_all = ds4_gpu_tensor_alloc((uint64_t)T * K * sizeof(int32_t));
    require_ok(ds4_gpu_tensor_write(st_all, 0, sel_all, (uint64_t)T * K * sizeof(int32_t)), "wsmi64 write sel_all");
    ds4_gpu_tensor *sh_t = upload(shared, n);
    ds4_gpu_tensor *i64_1 = ds4_gpu_tensor_alloc(n * sizeof(int64_t));
    ds4_gpu_tensor *i64_sh = ds4_gpu_tensor_alloc(n * sizeof(int64_t));
    ds4_gpu_tensor *out_1 = upload(NULL, n);

    require_ok(ds4_gpu_m5_weighted_sum_masked_i64(i64_1, pt_all, wt, st_all, T, K, W), "wsmi64 solo");
    require_ok(ds4_gpu_m5_f32_to_exact_i64(i64_sh, sh_t, (uint32_t)n), "f32_to_exact_i64");
    int64_t *h_1 = malloc(n * sizeof(int64_t));
    int64_t *h_sh = malloc(n * sizeof(int64_t));
    require_ok(ds4_gpu_tensor_read(i64_1, 0, h_1, n * sizeof(int64_t)), "read i64_1");
    require_ok(ds4_gpu_tensor_read(i64_sh, 0, h_sh, n * sizeof(int64_t)), "read i64_sh");
    for (uint64_t i = 0; i < n; i++) h_1[i] += h_sh[i];
    require_ok(ds4_gpu_tensor_write(i64_1, 0, h_1, n * sizeof(int64_t)), "write i64_1+sh");
    require_ok(ds4_gpu_core_moe_exact_to_f32_tensor(out_1, i64_1, n), "exact_to_f32 solo");
    float *f_1 = download(out_1, n);

    for (uint32_t world = 2u; world <= 3u; world++) {
        int64_t *acc = calloc(n, sizeof(int64_t));
        for (uint32_t r = 0; r < world; r++) {
            float *p_r = malloc((size_t)T * K * W * sizeof(float));
            int32_t *s_r = malloc((size_t)T * K * sizeof(int32_t));
            memcpy(p_r, parts, (size_t)T * K * W * sizeof(float));
            for (uint32_t i = 0; i < T * K; i++) {
                const bool own = ((uint32_t)sel_all[i] % world) == r;
                s_r[i] = own ? sel_all[i] : -1;
                if (!own) {
                    const uint32_t qnan = 0x7fc00000u;
                    for (uint32_t c = 0; c < W; c++)
                        memcpy(&p_r[(uint64_t)i * W + c], &qnan, sizeof(float));
                }
            }
            ds4_gpu_tensor *pt_r = upload(p_r, (uint64_t)T * K * W);
            ds4_gpu_tensor *st_r = ds4_gpu_tensor_alloc((uint64_t)T * K * sizeof(int32_t));
            require_ok(ds4_gpu_tensor_write(st_r, 0, s_r, (uint64_t)T * K * sizeof(int32_t)), "wsmi64 write s_r");
            ds4_gpu_tensor *i64_r = ds4_gpu_tensor_alloc(n * sizeof(int64_t));
            require_ok(ds4_gpu_m5_weighted_sum_masked_i64(i64_r, pt_r, wt, st_r, T, K, W), "wsmi64 rank");
            int64_t *h_r = malloc(n * sizeof(int64_t));
            require_ok(ds4_gpu_tensor_read(i64_r, 0, h_r, n * sizeof(int64_t)), "read i64_r");
            for (uint64_t i = 0; i < n; i++) {
                acc[i] += h_r[i];
                if (r == 0u) acc[i] += h_sh[i];
            }
            free(h_r); free(s_r); free(p_r);
            ds4_gpu_tensor_free(i64_r); ds4_gpu_tensor_free(st_r); ds4_gpu_tensor_free(pt_r);
        }
        require_ok(ds4_gpu_tensor_write(i64_1, 0, acc, n * sizeof(int64_t)), "write acc");
        ds4_gpu_tensor *out_w = upload(NULL, n);
        require_ok(ds4_gpu_core_moe_exact_to_f32_tensor(out_w, i64_1, n), "exact_to_f32 world");
        float *f_w = download(out_w, n);
        if (memcmp(f_1, f_w, n * sizeof(float)) != 0) {
            fprintf(stderr, "weighted_sum_masked_i64 non-0-ULP at world=%u\n", world);
            exit(1);
        }
        free(f_w); free(acc);
        ds4_gpu_tensor_free(out_w);
    }
    printf("weighted_sum_masked_i64 + f32_to_exact_i64 (1/2/3-rank 0-ULP associative) ok\n");
    free(f_1); free(h_sh); free(h_1); free(sel_all); free(shared); free(w); free(parts);
    ds4_gpu_tensor_free(out_1); ds4_gpu_tensor_free(i64_sh); ds4_gpu_tensor_free(i64_1);
    ds4_gpu_tensor_free(sh_t); ds4_gpu_tensor_free(st_all); ds4_gpu_tensor_free(wt); ds4_gpu_tensor_free(pt_all);
}

int main(void) {
    arena_t arena;
    arena.size = (uint64_t)256 << 20;
    arena.base = mmap(NULL, arena.size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    arena.used = 0;
    if (arena.base == MAP_FAILED) { perror("mmap"); return 1; }
    require_ok(ds4_gpu_init(), "GPU initialization");
    require_ok(ds4_gpu_set_model_map(arena.base, arena.size), "model map registration");

    test_clamped_relu2();
    test_wide_mix_norm(&arena);
    test_wide_mix_norm_large(&arena);
    test_wide_write(&arena);
    test_gdp_conv(&arena);
    test_gdp_conv3_snap(&arena);
    test_gdp_gates(&arena);
    test_gdp_scan();
    test_gdp_scan_snap();
    test_gdp_norm_gate(&arena);
    test_idx_scores();
    test_sel();
    test_router(&arena);
    test_router_256(&arena);
    test_layernorm(&arena);
    test_moe_io();
    test_concat2();
    test_weighted_sum();
    test_weighted_sum_masked();
    test_mxfp4_mid_relu2_tiled(&arena);
    test_wide_mix_norm2(&arena);
    test_weighted_sum_rms_norm(&arena);
    test_gdp_decode_fused(&arena);
    test_wave4_kernels(&arena);
    test_wave9_kernels(&arena);
    test_weighted_sum_masked_i64_associative();
    printf("all mistral5 kernel tests passed\n");
    ds4_gpu_cleanup();
    munmap(arena.base, arena.size);
    return 0;
}

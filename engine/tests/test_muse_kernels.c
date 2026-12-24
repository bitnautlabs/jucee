#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>
#include <time.h>
#include <unistd.h>

#include "ds4.h"
#include "ds4_gpu.h"
#include "models/muse/ds4_muse_gpu.h"
#include "muse_arena.h"
#include "muse_ref.h"

bool ds4_log_is_tty(FILE *fp) {
    (void)fp;
    return false;
}

static muse_arena g_arena;
static int g_trace;
static int g_no_batch;

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec / 1e6;
}

static void require_ok(int ok, const char *what) {
    if (!ok) {
        fprintf(stderr, "%s failed\n", what);
        exit(1);
    }
    if (g_trace) fprintf(stderr, "    [ok] %s\n", what);
}

static ds4_gpu_tensor *upload_f32(const float *data, uint64_t n) {
    ds4_gpu_tensor *t = ds4_gpu_tensor_alloc(n * sizeof(float));
    require_ok(t != NULL, "tensor alloc");
    require_ok(ds4_gpu_tensor_write(t, 0, data, n * sizeof(float)), "tensor write");
    return t;
}

static ds4_gpu_tensor *poisoned(uint64_t bytes) {
    ds4_gpu_tensor *t = ds4_gpu_tensor_alloc(bytes);
    require_ok(t != NULL, "tensor alloc");
    uint8_t *p = malloc(bytes);
    memset(p, 0xff, bytes);
    require_ok(ds4_gpu_tensor_write(t, 0, p, bytes), "tensor poison");
    free(p);
    return t;
}

static float *download_f32(const ds4_gpu_tensor *t, uint64_t n) {
    float *out = malloc(n * sizeof(float));
    require_ok(ds4_gpu_tensor_read(t, 0, out, n * sizeof(float)), "tensor read");
    return out;
}

static float *rand_f32(uint64_t n, float scale) {
    float *x = malloc(n * sizeof(float));
    for (uint64_t i = 0; i < n; i++) x[i] = scale * muse_frand();
    return x;
}

static double *to_double(const float *x, uint64_t n) {
    double *d = malloc(n * sizeof(double));
    for (uint64_t i = 0; i < n; i++) d[i] = x[i];
    return d;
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
    printf("  %-62s ok  max|d|=%.2e (scale %.2e)\n", what, worst, scale);
}

static void test_softcap(void) {
    const uint64_t n = 202048;
    float *x = rand_f32(n, 60.0f);
    double *ref = malloc(n * sizeof(double));
    for (uint64_t i = 0; i < n; i++) ref[i] = 20.0 * tanh(x[i] * 0.1767766922712326 / 20.0);
    ds4_gpu_tensor *t = upload_f32(x, n);
    require_ok(ds4_gpu_muse_logit_softcap_tensor(t, n, 0.1767766922712326f, 20.0f), "softcap");
    float *got = download_f32(t, n);
    check_close("head: scale then softcap, 202048 logits", got, ref, n, 2e-6);
    free(x); free(ref); free(got); ds4_gpu_tensor_free(t);
}

static void test_norm_residual(uint32_t n, uint32_t rows, bool with_scale) {
    double *alpha_d, *beta_d, *scale_d = NULL;
    const uint64_t alpha_off = muse_arena_f32(&g_arena, n, &alpha_d, 0.3f, 0.95f);
    const uint64_t beta_off = muse_arena_f32(&g_arena, n, &beta_d, 0.2f, 0.9f);
    const uint64_t scale_off = with_scale ? muse_arena_f32(&g_arena, n, &scale_d, 0.5f, 1.8f) : UINT64_MAX;
    float *stream = rand_f32((uint64_t)n * rows, 2.0f), *branch = rand_f32((uint64_t)n * rows, 0.7f);
    double *ref = malloc((uint64_t)n * rows * sizeof(double)), *tmp = malloc(n * sizeof(double));
    double *b_d = to_double(branch, (uint64_t)n * rows);
    for (uint32_t r = 0; r < rows; r++) {
        if (with_scale) muse_ref_scale_rms_norm(tmp, b_d + (size_t)r * n, scale_d, n, 1e-8);
        else muse_ref_rms_norm(tmp, b_d + (size_t)r * n, NULL, n, 1e-8);
        for (uint32_t i = 0; i < n; i++)
            ref[(size_t)r * n + i] = alpha_d[i] * stream[(size_t)r * n + i] + beta_d[i] * tmp[i];
    }
    ds4_gpu_tensor *gs = upload_f32(stream, (uint64_t)n * rows), *gb = upload_f32(branch, (uint64_t)n * rows);
    ds4_gpu_tensor *out = poisoned((uint64_t)n * rows * sizeof(float));
    require_ok(ds4_gpu_core_rms_norm_residual_tensor(out, gs, gb, g_arena.base, g_arena.size, scale_off, alpha_off, beta_off,
                                                 n, rows, 1e-8f), "norm residual");
    float *got = download_f32(out, (uint64_t)n * rows);
    char what[96];
    snprintf(what, sizeof(what), "norm-preserving residual, %s, n=%u rows=%u", with_scale ? "input scaled" : "weightless", n, rows);
    check_close(what, got, ref, (uint64_t)n * rows, 1e-4);
    {
        ds4_gpu_tensor *out1 = poisoned((uint64_t)n * rows * sizeof(float));
        setenv("DS4_CORE_NORM_RESIDUAL_ONE_PASS", "1", 1);
        require_ok(ds4_gpu_core_rms_norm_residual_tensor(out1, gs, gb, g_arena.base, g_arena.size, scale_off, alpha_off, beta_off,
                                                     n, rows, 1e-8f), "norm residual, one pass");
        unsetenv("DS4_CORE_NORM_RESIDUAL_ONE_PASS");
        float *got1 = download_f32(out1, (uint64_t)n * rows);
        const bool same = memcmp(got, got1, (size_t)n * rows * sizeof(float)) == 0;
        printf("  %s, two passes against one: %s\n", what, same ? "ok  every bit the one-pass kernel's" : "DIFFER");
        if (!same) exit(1);
        free(got1); ds4_gpu_tensor_free(out1);
    }
    free(alpha_d); free(beta_d); free(scale_d); free(stream); free(branch); free(ref); free(tmp); free(b_d); free(got);
    ds4_gpu_tensor_free(gs); ds4_gpu_tensor_free(gb); ds4_gpu_tensor_free(out);
}

static void test_norm_residual_reinitialize(void) {
    unsetenv("DS4_CORE_NORM_RESIDUAL_ONE_PASS");
    test_norm_residual(256, 1, true);
    FILE *log = tmpfile();
    const int saved = dup(STDERR_FILENO);
    require_ok(log && saved >= 0 && fflush(stderr) == 0 && dup2(fileno(log), STDERR_FILENO) >= 0, "capture GPU cleanup");
    ds4_gpu_cleanup();
    const bool flushed = fflush(stderr) == 0;
    require_ok(dup2(saved, STDERR_FILENO) >= 0 && flushed, "restore GPU cleanup output");
    close(saved);
    rewind(log);
    char line[512];
    while (fgets(line, sizeof(line), log)) {
        fputs(line, stderr);
        require_ok(!strstr(line, "Metal cleanup discarded"), "residual norm cleanup released its tracked tensor");
    }
    require_ok(!ferror(log), "read GPU cleanup output");
    fclose(log);
    require_ok(ds4_gpu_init(), "GPU reinitialization after residual norm");
    require_ok(ds4_gpu_set_model_map(g_arena.base, g_arena.size), "model map registration after cleanup");
    test_norm_residual(256, 1, true);
}

enum { RESIDUAL_NORM_GUARD = 64, RESIDUAL_NORM_BATCHES = 5, RESIDUAL_NORM_CALLS = 20 };

static int residual_norm_call(ds4_gpu_tensor *h, ds4_gpu_tensor *f, ds4_gpu_tensor *stream, ds4_gpu_tensor *branch,
                              const uint64_t off[4], uint32_t n, uint32_t rows, bool fused) {
    if (fused) unsetenv("DS4_METAL_DISABLE_RESIDUAL_NORM_FUSED");
    else setenv("DS4_METAL_DISABLE_RESIDUAL_NORM_FUSED", "1", 1);
    ds4_gpu_test_set_flags(fused ? DS4_GPU_TEST_REQUIRE_RESIDUAL_NORM_FUSED : 0u);
    const int ok = ds4_gpu_core_rms_norm_residual_norm_tensor(h, f, stream, branch, g_arena.base, g_arena.size,
                                                              off[0], off[1], off[2], off[3], n, rows, 1e-8f, 1e-5f);
    ds4_gpu_test_set_flags(0u);
    unsetenv("DS4_METAL_DISABLE_RESIDUAL_NORM_FUSED");
    return ok;
}

static int compare_double(const void *a, const void *b) {
    const double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

static double residual_norm_time(ds4_gpu_tensor *h, ds4_gpu_tensor *f, ds4_gpu_tensor *stream, ds4_gpu_tensor *branch,
                                 const uint64_t off[4], uint32_t n, uint32_t rows, bool fused) {
    double us[RESIDUAL_NORM_BATCHES];
    for (int b = -1; b < RESIDUAL_NORM_BATCHES; b++) {
        const double t0 = now_ms();
        require_ok(ds4_gpu_begin_commands(), "timed batch");
        for (int c = 0; c < RESIDUAL_NORM_CALLS; c++)
            require_ok(residual_norm_call(h, f, stream, branch, off, n, rows, fused), "timed residual and norm");
        require_ok(ds4_gpu_end_commands(), "timed batch end");
        if (b >= 0) us[b] = (now_ms() - t0) * 1000.0 / RESIDUAL_NORM_CALLS;
    }
    qsort(us, RESIDUAL_NORM_BATCHES, sizeof(us[0]), compare_double);
    return us[RESIDUAL_NORM_BATCHES / 2];
}

static size_t differing_floats(const float *got, const float *want, uint64_t n) {
    size_t d = 0;
    for (uint64_t i = 0; i < n; i++) d += memcmp(&got[i], &want[i], sizeof(float)) != 0;
    return d;
}

static bool guard_kept(const float *t, uint64_t from) {
    const uint8_t *p = (const uint8_t *)(t + from);
    for (size_t i = 0; i < RESIDUAL_NORM_GUARD * sizeof(float); i++) if (p[i] != 0xffu) return false;
    return true;
}

static void test_residual_norm_fused(uint32_t n, uint32_t rows, bool with_scale, bool timed) {
    double *alpha_d, *beta_d, *norm_d, *scale_d = NULL;
    uint64_t off[4];
    off[0] = with_scale ? muse_arena_f32(&g_arena, n, &scale_d, 0.5f, 1.8f) : UINT64_MAX;
    off[1] = muse_arena_f32(&g_arena, n, &alpha_d, 0.3f, 0.95f);
    off[2] = muse_arena_f32(&g_arena, n, &beta_d, 0.2f, 0.9f);
    off[3] = muse_arena_f32(&g_arena, n, &norm_d, 0.4f, 1.6f);
    const uint64_t floats = (uint64_t)n * rows, bytes = (floats + RESIDUAL_NORM_GUARD) * sizeof(float);
    float *stream_h = rand_f32(floats, 2.0f), *branch_h = rand_f32(floats, 0.7f);
    ds4_gpu_tensor *stream = upload_f32(stream_h, floats), *branch = upload_f32(branch_h, floats);
    ds4_gpu_tensor *h0 = poisoned(bytes), *f0 = poisoned(bytes), *h1 = poisoned(bytes), *f1 = poisoned(bytes);
    require_ok(residual_norm_call(h0, f0, stream, branch, off, n, rows, false), "residual, then the norm");
    require_ok(residual_norm_call(h1, f1, stream, branch, off, n, rows, true), "residual and norm in one dispatch");
    float *hw = download_f32(h0, floats + RESIDUAL_NORM_GUARD), *fw = download_f32(f0, floats + RESIDUAL_NORM_GUARD);
    float *hg = download_f32(h1, floats + RESIDUAL_NORM_GUARD), *fg = download_f32(f1, floats + RESIDUAL_NORM_GUARD);
    const size_t dh = differing_floats(hg, hw, floats), df = differing_floats(fg, fw, floats);
    const bool guards = guard_kept(hg, floats) && guard_kept(fg, floats);
    printf("  residual and the next norm in one dispatch, %s, n=%u rows=%u: ", with_scale ? "input scaled" : "weightless",
           n, rows);
    if (dh || df || !guards) {
        printf("DIFFER (residual %zu floats, norm %zu floats of %llu%s)\n", dh, df, (unsigned long long)floats,
               guards ? "" : ", wrote past the rows");
        exit(1);
    }
    printf("ok  every bit the two dispatches'");
    if (timed) {
        const double two = residual_norm_time(h0, f0, stream, branch, off, n, rows, false);
        const double one = residual_norm_time(h1, f1, stream, branch, off, n, rows, true);
        printf(", %.2f us against %.2f (%.2fx)", one, two, two / one);
    }
    printf("\n");
    free(alpha_d); free(beta_d); free(norm_d); free(scale_d); free(stream_h); free(branch_h);
    free(hw); free(fw); free(hg); free(fg);
    ds4_gpu_tensor_free(stream); ds4_gpu_tensor_free(branch);
    ds4_gpu_tensor_free(h0); ds4_gpu_tensor_free(f0); ds4_gpu_tensor_free(h1); ds4_gpu_tensor_free(f1);
}

static void test_head_norm_gate(uint32_t rows) {
    const uint32_t D = 64;
    float *o = rand_f32((uint64_t)rows * D, 1.5f), *g = rand_f32((uint64_t)rows * D, 3.0f);
    double *ref = malloc((uint64_t)rows * D * sizeof(double)), *o_d = to_double(o, (uint64_t)rows * D), tmp[64];
    for (uint32_t r = 0; r < rows; r++) {
        muse_ref_rms_norm(tmp, o_d + (size_t)r * D, NULL, D, 1e-5);
        for (uint32_t i = 0; i < D; i++) ref[(size_t)r * D + i] = tmp[i] * muse_ref_sigmoid(g[(size_t)r * D + i]);
    }
    ds4_gpu_tensor *go = upload_f32(o, (uint64_t)rows * D), *gg = upload_f32(g, (uint64_t)rows * D);
    require_ok(ds4_gpu_core_rms_norm_gate_rows_tensor(go, gg, rows, D, 1e-5f), "head norm gate");
    float *got = download_f32(go, (uint64_t)rows * D);
    char what[96];
    snprintf(what, sizeof(what), "attention output: per-head norm, sigmoid gate, %u rows", rows);
    check_close(what, got, ref, (uint64_t)rows * D, 1e-4);
    free(o); free(g); free(ref); free(o_d); free(got); ds4_gpu_tensor_free(go); ds4_gpu_tensor_free(gg);
}

static void test_combine(uint32_t T, uint32_t slots, uint32_t stride, uint32_t dim, uint32_t mask_every) {
    double *norm_d;
    const uint64_t norm_off = muse_arena_f32(&g_arena, dim, &norm_d, 0.6f, 1.6f);
    float *part = rand_f32((uint64_t)T * stride * dim, 1.0f), *w = rand_f32((uint64_t)T * slots, 0.5f);
    double *ref = calloc((uint64_t)T * dim, sizeof(double)), *tmp = malloc(dim * sizeof(double));
    double *part_d = to_double(part, (uint64_t)T * stride * dim);
    int32_t *sel = malloc((uint64_t)T * slots * sizeof(int32_t));
    for (uint32_t t = 0; t < T; t++)
        for (uint32_t s = 0; s < slots; s++) {
            const bool mine = !mask_every || ((t * slots + s) % mask_every) != 0;
            sel[(size_t)t * slots + s] = mine ? (int32_t)s : -1;
            if (!mine) continue;
            muse_ref_scale_rms_norm(tmp, part_d + ((size_t)t * stride + s) * dim, norm_d, dim, 1e-8);
            for (uint32_t i = 0; i < dim; i++) ref[(size_t)t * dim + i] += w[(size_t)t * slots + s] * tmp[i];
        }
    ds4_gpu_tensor *gp = upload_f32(part, (uint64_t)T * stride * dim), *gw = upload_f32(w, (uint64_t)T * slots);
    ds4_gpu_tensor *gs = NULL;
    if (mask_every) {
        gs = ds4_gpu_tensor_alloc((uint64_t)T * slots * sizeof(int32_t));
        require_ok(gs && ds4_gpu_tensor_write(gs, 0, sel, (uint64_t)T * slots * sizeof(int32_t)), "selection write");
    }
    ds4_gpu_tensor *out = poisoned((uint64_t)T * dim * sizeof(float));
    require_ok(ds4_gpu_core_moe_reduce_norm_tensor(out, gp, gw, gs, 0, g_arena.base, g_arena.size, norm_off, T, slots, stride, dim, 1e-8f),
               "expert combine");
    float *got = download_f32(out, (uint64_t)T * dim);
    char what[112];
    snprintf(what, sizeof(what), "per-expert norm and combine, T=%u slots=%u/%u dim=%u%s", T, slots, stride, dim,
             mask_every ? ", another rank's slots skipped" : "");
    check_close(what, got, ref, (uint64_t)T * dim, 1e-4);
    {
        ds4_gpu_tensor *out1 = poisoned((uint64_t)T * dim * sizeof(float));
        setenv("DS4_CORE_MOE_REDUCE_ONE_PASS", "1", 1);
        require_ok(ds4_gpu_core_moe_reduce_norm_tensor(out1, gp, gw, gs, 0, g_arena.base, g_arena.size, norm_off, T, slots, stride, dim, 1e-8f),
                   "expert combine, one pass");
        unsetenv("DS4_CORE_MOE_REDUCE_ONE_PASS");
        float *got1 = download_f32(out1, (uint64_t)T * dim);
        const bool same = memcmp(got, got1, (size_t)T * dim * sizeof(float)) == 0;
        printf("  %s, two passes against one: %s\n", what, same ? "ok  every bit the one-pass kernel's" : "DIFFER");
        if (!same) exit(1);
        free(got1);
        ds4_gpu_tensor_free(out1);
    }
    free(norm_d); free(part); free(w); free(ref); free(tmp); free(part_d); free(got); free(sel);
    ds4_gpu_tensor_free(gp); ds4_gpu_tensor_free(gw); ds4_gpu_tensor_free(out); if (gs) ds4_gpu_tensor_free(gs);
}

static void test_router(uint32_t T, uint32_t E, uint32_t K, bool tie) {
    muse_ref_shape s = { .n_expert = E, .n_used = K, .route_floor = 6.103515625e-5 };
    double *bias_d;
    const uint64_t bias_off = muse_arena_f32(&g_arena, E, &bias_d, -0.2f, 0.2f);
    float *logits = rand_f32((uint64_t)T * E, 4.0f);
    if (tie) {
        for (uint32_t e = 0; e < E; e++) { logits[e] = 0.5f; ((float *)(g_arena.base + bias_off))[e] = 0.0f; bias_d[e] = 0.0; }
    }
    double *scores = malloc(E * sizeof(double)), *w_ref = malloc((uint64_t)T * K * sizeof(double));
    int32_t *sel_ref = malloc((uint64_t)T * K * sizeof(int32_t));
    double *l_d = to_double(logits, (uint64_t)T * E);
    for (uint32_t t = 0; t < T; t++)
        muse_ref_route(&s, l_d + (size_t)t * E, bias_d, scores, sel_ref + (size_t)t * K, w_ref + (size_t)t * K);
    ds4_gpu_tensor *gl = upload_f32(logits, (uint64_t)T * E);
    ds4_gpu_tensor *gsel = poisoned((uint64_t)T * K * sizeof(int32_t)), *gw = poisoned((uint64_t)T * K * sizeof(float));
    require_ok(ds4_gpu_core_moe_router_sigmoid_topk_tensor(gsel, gw, gl, g_arena.base, g_arena.size, bias_off, T, E, K, 6.103515625e-5f), "router");
    int32_t *sel = malloc((uint64_t)T * K * sizeof(int32_t));
    require_ok(ds4_gpu_tensor_read(gsel, 0, sel, (uint64_t)T * K * sizeof(int32_t)), "selected read");
    for (uint64_t i = 0; i < (uint64_t)T * K; i++)
        if (sel[i] != sel_ref[i]) {
            fprintf(stderr, "router: selection %llu is %d, the reference %d\n", (unsigned long long)i, sel[i], sel_ref[i]);
            exit(1);
        }
    float *got = download_f32(gw, (uint64_t)T * K);
    char what[96];
    snprintf(what, sizeof(what), "router: sigmoid, biased top-%u of %u, normalised weights%s, T=%u", K, E, tie ? ", a tie" : "", T);
    check_close(what, got, w_ref, (uint64_t)T * K, 1e-5);
    free(bias_d); free(logits); free(scores); free(w_ref); free(sel_ref); free(l_d); free(sel); free(got);
    ds4_gpu_tensor_free(gl); ds4_gpu_tensor_free(gsel); ds4_gpu_tensor_free(gw);
}

static void test_attention(uint32_t H, uint32_t HK, uint32_t pos0, uint32_t T, uint32_t cap, uint32_t window, bool ring) {
    const uint32_t D = 64, n_pos = pos0 + T;
    const uint32_t QD = H * D, KD = HK * D;
    float *q = rand_f32((uint64_t)T * QD, 1.0f);
    float *k = rand_f32((uint64_t)n_pos * KD, 1.0f), *v = rand_f32((uint64_t)n_pos * KD, 1.0f);
    double *K = malloc((uint64_t)n_pos * KD * sizeof(double)), *V = malloc((uint64_t)n_pos * KD * sizeof(double));
    for (uint64_t i = 0; i < (uint64_t)n_pos * KD; i++) {
        K[i] = muse_f16_to_f32(muse_f32_to_f16(k[i]));
        V[i] = muse_f16_to_f32(muse_f32_to_f16(v[i]));
    }
    double *ref = malloc((uint64_t)T * QD * sizeof(double)), *p = malloc(n_pos * sizeof(double));
    const double scale = 1.0 / 8.0;
    for (uint32_t t = 0; t < T; t++) {
        const uint32_t pos = pos0 + t;
        const uint32_t lo = (ring && pos + 1 > window) ? pos + 1 - window : 0;
        for (uint32_t hh = 0; hh < H; hh++) {
            const uint32_t kh = hh / (H / HK);
            const float *qh = q + (size_t)t * QD + (size_t)hh * D;
            double mx = -INFINITY;
            for (uint32_t j = lo; j <= pos; j++) {
                double dot = 0.0;
                for (uint32_t i = 0; i < D; i++) dot += (double)qh[i] * K[((size_t)j * HK + kh) * D + i];
                p[j] = dot * scale;
                if (p[j] > mx) mx = p[j];
            }
            double sum = 0.0;
            for (uint32_t j = lo; j <= pos; j++) { p[j] = exp(p[j] - mx); sum += p[j]; }
            double *oh = ref + (size_t)t * QD + (size_t)hh * D;
            for (uint32_t i = 0; i < D; i++) oh[i] = 0.0;
            for (uint32_t j = lo; j <= pos; j++)
                for (uint32_t i = 0; i < D; i++) oh[i] += p[j] / sum * V[((size_t)j * HK + kh) * D + i];
        }
    }
    ds4_gpu_tensor *kc = poisoned((uint64_t)HK * cap * D * 2u), *vc = poisoned((uint64_t)HK * cap * D * 2u);
    const uint32_t cuts[3] = { pos0 / 2, pos0, n_pos };
    uint32_t start = 0;
    for (int c = 0; c < 3; c++) {
        const uint32_t n = cuts[c] - start;
        if (n == 0) continue;
        ds4_gpu_tensor *gk = upload_f32(k + (size_t)start * KD, (uint64_t)n * KD);
        ds4_gpu_tensor *gv = upload_f32(v + (size_t)start * KD, (uint64_t)n * KD);
        require_ok(ds4_gpu_core_kv_store_tensor(kc, vc, gk, gv, n, HK, D, cap, start, ring), "kv store");
        ds4_gpu_tensor_free(gk); ds4_gpu_tensor_free(gv);
        start = cuts[c];
    }
    ds4_gpu_tensor *gq = upload_f32(q, (uint64_t)T * QD), *heads = poisoned((uint64_t)T * QD * sizeof(float));
    ds4_gpu_tensor *mask = NULL;
    const uint32_t n_keys = ring && n_pos > cap ? cap : n_pos;
    if (ring) {
        mask = poisoned((uint64_t)T * n_keys * 2u);
        require_ok(ds4_gpu_core_window_mask_tensor(mask, T, cap, window, pos0, n_keys), "window mask");
    }
    setenv("DS4_CORE_ATTN_NAX", "0", 1);
    require_ok(ds4_gpu_core_attention_tensor(heads, gq, kc, vc, mask, T, pos0, n_keys, cap, H, HK, D), "attention");
    unsetenv("DS4_CORE_ATTN_NAX");
    float *got = download_f32(heads, (uint64_t)T * QD);
    char what[128];
    snprintf(what, sizeof(what), "attention %s H=%u HK=%u pos0=%u T=%u cap=%u%s", ring ? "ring" : "causal", H, HK, pos0, T, cap,
             ring ? " window" : "");
    check_close(what, got, ref, (uint64_t)T * QD, 1.5e-2);
    if (T == 1) {
        ds4_gpu_tensor *heads2 = poisoned((uint64_t)T * QD * sizeof(float));
        require_ok(ds4_gpu_core_attention_tensor(heads2, gq, kc, vc, mask, T, pos0, n_keys, cap, H, HK, D),
                   "attention, decode tensor units");
        float *got2 = download_f32(heads2, (uint64_t)T * QD);
        char what2[160];
        snprintf(what2, sizeof(what2), "%s, decode tensor units", what);
        check_close(what2, got2, ref, (uint64_t)T * QD, 1.5e-2);
        free(got2); ds4_gpu_tensor_free(heads2);
    } else {
        ds4_gpu_tensor *heads3 = poisoned((uint64_t)T * QD * sizeof(float));
        require_ok(ds4_gpu_core_attention_tensor(heads3, gq, kc, vc, mask, T, pos0, n_keys, cap, H, HK, D), "attention, tensor units");
        float *got3 = download_f32(heads3, (uint64_t)T * QD);
        char what3[160];
        snprintf(what3, sizeof(what3), "%s, tensor units", what);
        check_close(what3, got3, ref, (uint64_t)T * QD, 1.5e-2);
        if (T <= 8 && !ring && ds4_gpu_core_attention_decode_causal_ok(T, pos0, H, HK, D)) {
            ds4_gpu_tensor *heads_d = poisoned((uint64_t)T * QD * sizeof(float));
            require_ok(ds4_gpu_core_attention_decode_rows_tensor(heads_d, gq, kc, vc, NULL, T, pos0, n_keys, cap, H, HK, D),
                       "attention decode rows, tensor units");
            float *got_d = download_f32(heads_d, (uint64_t)T * QD);
            char what_d[160];
            snprintf(what_d, sizeof(what_d), "%s, decode rows tensor units", what);
            check_close(what_d, got_d, ref, (uint64_t)T * QD, 1.5e-2);
            free(got_d); ds4_gpu_tensor_free(heads_d);
        }
        if (ring) {
            ds4_gpu_tensor *heads4 = poisoned((uint64_t)T * QD * sizeof(float));
            setenv("DS4_CORE_ATTN_SKIP_CLOSED", "0", 1);
            require_ok(ds4_gpu_core_attention_tensor(heads4, gq, kc, vc, mask, T, pos0, n_keys, cap, H, HK, D), "attention, every tile");
            unsetenv("DS4_CORE_ATTN_SKIP_CLOSED");
            float *got4 = download_f32(heads4, (uint64_t)T * QD);
            if (memcmp(got3, got4, (uint64_t)T * QD * sizeof(float)) != 0) {
                fprintf(stderr, "FAIL %s: skipping the closed tiles changed the bits\n", what3);
                exit(1);
            }
            printf("ok  %s: closed tiles skipped, the same bits\n", what3);
            free(got4); ds4_gpu_tensor_free(heads4);
        }
        free(got3); ds4_gpu_tensor_free(heads3);
    }
    free(q); free(k); free(v); free(K); free(V); free(ref); free(p); free(got);
    ds4_gpu_tensor_free(kc); ds4_gpu_tensor_free(vc); ds4_gpu_tensor_free(gq); ds4_gpu_tensor_free(heads);
    if (mask) ds4_gpu_tensor_free(mask);
}

typedef struct {
    uint64_t attn_norm, wq, wk, wv, wgate, q_norm, k_norm, wo, alpha_a, beta_a, ffn_norm, router, bias;
    uint64_t latent_down, pre_exp_norm, gate, up, down, post_exp_norm, latent_up, post_ffw_norm, alpha_f, beta_f;
    uint32_t dense_type, q_type, expert_type;
} layer_offsets;

static layer_offsets make_layer(const muse_ref_shape *s, bool sliding, uint32_t expert_type, muse_ref_layer *L) {
    const uint32_t E = s->n_embd, QD = s->n_head * s->head_dim, KD = s->n_head_kv * s->head_dim;
    const uint32_t LAT = s->n_latent, FF = s->n_ff, NE = s->n_expert, D = s->head_dim;
    layer_offsets o;
    memset(&o, 0, sizeof(o));
    o.dense_type = 8;
    o.q_type = 14;
    o.expert_type = expert_type;
    double *d;
    L->sliding = sliding;
    o.attn_norm = muse_arena_f32(&g_arena, E, &d, 0.7f, 1.4f); L->attn_norm = d;
    o.wq = muse_arena_rows(&g_arena, o.q_type, QD, E, &d, 0.05f); L->wq = d;
    o.wk = muse_arena_rows(&g_arena, o.dense_type, KD, E, &d, 0.05f); L->wk = d;
    o.wv = muse_arena_rows(&g_arena, o.dense_type, KD, E, &d, 0.05f); L->wv = d;
    o.wgate = muse_arena_rows(&g_arena, o.dense_type, QD, E, &d, 0.05f); L->wgate = d;
    o.q_norm = muse_arena_f32(&g_arena, D, &d, 4.5f, 6.5f); L->q_norm = d;
    o.k_norm = muse_arena_f32(&g_arena, D, &d, 0.8f, 1.2f); L->k_norm = d;
    o.wo = muse_arena_rows(&g_arena, o.q_type, E, QD, &d, 0.05f); L->wo = d;
    o.alpha_a = muse_arena_f32(&g_arena, E, &d, 0.5f, 0.95f); L->alpha_attn = d;
    o.beta_a = muse_arena_f32(&g_arena, E, &d, 0.2f, 0.8f); L->beta_attn = d;
    o.ffn_norm = muse_arena_f32(&g_arena, E, &d, 0.7f, 1.4f); L->ffn_norm = d;
    o.router = muse_arena_f32(&g_arena, (uint64_t)NE * E, &d, -0.08f, 0.08f); L->router = d;
    o.bias = muse_arena_f32(&g_arena, NE, &d, -0.3f, 0.3f); L->router_bias = d;
    o.latent_down = muse_arena_rows(&g_arena, o.dense_type, LAT, E, &d, 0.05f); L->latent_down = d;
    o.pre_exp_norm = muse_arena_f32(&g_arena, LAT, &d, 0.7f, 1.4f); L->pre_exp_norm = d;
    o.gate = muse_arena_rows(&g_arena, expert_type, (uint64_t)NE * FF, LAT, &d, 0.08f); L->gate = d;
    o.up = muse_arena_rows(&g_arena, expert_type, (uint64_t)NE * FF, LAT, &d, 0.08f); L->up = d;
    o.down = muse_arena_rows(&g_arena, expert_type, (uint64_t)NE * LAT, FF, &d, 0.08f); L->down = d;
    o.post_exp_norm = muse_arena_f32(&g_arena, LAT, &d, 0.7f, 1.4f); L->post_exp_norm = d;
    o.latent_up = muse_arena_rows(&g_arena, o.dense_type, E, LAT, &d, 0.05f); L->latent_up = d;
    o.post_ffw_norm = muse_arena_f32(&g_arena, E, &d, 0.7f, 1.4f); L->post_ffw_norm = d;
    o.alpha_f = muse_arena_f32(&g_arena, E, &d, 0.5f, 0.95f); L->alpha_ffn = d;
    o.beta_f = muse_arena_f32(&g_arena, E, &d, 0.2f, 0.8f); L->beta_ffn = d;
    return o;
}

static void free_layer(muse_ref_layer *L) {
    const double *ptrs[] = { L->attn_norm, L->wq, L->wk, L->wv, L->wgate, L->q_norm, L->k_norm, L->wo, L->alpha_attn,
        L->beta_attn, L->ffn_norm, L->router, L->router_bias, L->latent_down, L->pre_exp_norm, L->gate, L->up, L->down,
        L->post_exp_norm, L->latent_up, L->post_ffw_norm, L->alpha_ffn, L->beta_ffn };
    for (size_t i = 0; i < sizeof(ptrs) / sizeof(ptrs[0]); i++) free((void *)ptrs[i]);
}

typedef struct {
    ds4_gpu_tensor *a, *q, *k, *v, *g, *qn, *kn, *heads, *o, *h, *f, *logits, *selected, *weights, *ld, *l;
    ds4_gpu_tensor *mid, *part, *lists, *counts, *m, *u, *out, *mask;
} layer_buffers;

static void gpu_layer_forward(const muse_ref_shape *s, const layer_offsets *o, bool sliding, bool use_mm,
                              uint32_t pos0, uint32_t T, uint32_t cap, const ds4_gpu_tensor *x,
                              ds4_gpu_tensor *kc, ds4_gpu_tensor *vc, layer_buffers *b) {
    const uint32_t E = s->n_embd, H = s->n_head, HK = s->n_head_kv, D = s->head_dim, QD = H * D, KD = HK * D;
    const uint32_t LAT = s->n_latent, FF = s->n_ff, NE = s->n_expert, K = s->n_used;
    const void *map = g_arena.base;
    const uint64_t size = g_arena.size;
    const float eps = (float)s->eps_norm, eps_post = (float)s->eps_post;
    if (!g_no_batch) require_ok(ds4_gpu_begin_commands(), "begin commands");
    require_ok(ds4_gpu_rms_norm_weight_rows_tensor(b->a, x, map, size, o->attn_norm, E, T, eps), "attn norm");
    require_ok(ds4_gpu_matmul_quant_tensor(b->q, map, size, o->wq, o->q_type, E, QD, b->a, T), "q projection");
    require_ok(ds4_gpu_matmul_quant_tensor(b->k, map, size, o->wk, o->dense_type, E, KD, b->a, T), "k projection");
    require_ok(ds4_gpu_matmul_quant_tensor(b->v, map, size, o->wv, o->dense_type, E, KD, b->a, T), "v projection");
    require_ok(ds4_gpu_matmul_quant_tensor(b->g, map, size, o->wgate, o->dense_type, E, QD, b->a, T), "gate projection");
    require_ok(ds4_gpu_rms_norm_weight_rows_tensor(b->qn, b->q, map, size, o->q_norm, D, T * H, eps), "q norm");
    require_ok(ds4_gpu_rms_norm_weight_rows_tensor(b->kn, b->k, map, size, o->k_norm, D, T * HK, eps), "k norm");
    if (sliding) {
        require_ok(ds4_gpu_rope_tail_tensor(b->qn, T, H, D, D, pos0, 262144, false, (float)s->rope_theta, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f), "q rope");
        require_ok(ds4_gpu_rope_tail_tensor(b->kn, T, HK, D, D, pos0, 262144, false, (float)s->rope_theta, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f), "k rope");
    }
    require_ok(ds4_gpu_core_kv_store_tensor(kc, vc, b->kn, b->v, T, HK, D, cap, pos0, sliding), "kv store");
    const uint32_t n_keys = sliding && pos0 + T > cap ? cap : pos0 + T;
    if (sliding) require_ok(ds4_gpu_core_window_mask_tensor(b->mask, T, cap, s->window, pos0, n_keys), "window mask");
    require_ok(ds4_gpu_core_attention_tensor(b->heads, b->qn, kc, vc, sliding ? b->mask : NULL, T, pos0,
                                             n_keys, cap, H, HK, D), "attention");
    require_ok(ds4_gpu_core_rms_norm_gate_rows_tensor(b->heads, b->g, T * H, D, eps), "head norm gate");
    require_ok(ds4_gpu_matmul_quant_tensor(b->o, map, size, o->wo, o->q_type, QD, E, b->heads, T), "output projection");
    require_ok(ds4_gpu_core_rms_norm_residual_tensor(b->h, x, b->o, map, size, UINT64_MAX, o->alpha_a, o->beta_a, E, T, eps_post),
               "attention residual");
    require_ok(ds4_gpu_rms_norm_weight_rows_tensor(b->f, b->h, map, size, o->ffn_norm, E, T, eps), "ffn norm");
    require_ok(ds4_gpu_matmul_f32_tensor(b->logits, map, size, o->router, E, NE, b->f, T), "router projection");
    require_ok(ds4_gpu_core_moe_router_sigmoid_topk_tensor(b->selected, b->weights, b->logits, map, size, o->bias, T, NE, K,
                                          (float)s->route_floor), "router");
    require_ok(ds4_gpu_matmul_quant_tensor(b->ld, map, size, o->latent_down, o->dense_type, E, LAT, b->f, T), "latent down");
    require_ok(ds4_gpu_rms_norm_weight_rows_tensor(b->l, b->ld, map, size, o->pre_exp_norm, LAT, T, eps), "pre-expert norm");
    if (use_mm) {
        const uint32_t list_cap = T * K;
        require_ok(ds4_gpu_core_moe_build_lists_tensor(b->lists, b->counts, b->selected, T, K, NE, list_cap), "expert lists");
        require_ok(ds4_gpu_core_moe_mm_mid_tensor(b->mid, b->l, b->lists, b->counts, map, size, o->gate, o->up,
                                                  o->expert_type, NE, T, K, K, LAT, FF, list_cap), "expert gate/up tiles");
        require_ok(ds4_gpu_core_moe_mm_down_tensor(b->part, b->mid, b->lists, b->counts, map, size, o->down,
                                                   o->expert_type, NE, T, K, K, FF, LAT, list_cap), "expert down tiles");
    } else {
        require_ok(ds4_gpu_core_moe_mv_mid_tensor(b->mid, b->l, b->selected, map, size, o->gate, o->up, o->expert_type,
                                                  NE, T, K, LAT, FF, 0, 0, UINT32_MAX), "expert gate/up rows");
        require_ok(ds4_gpu_core_moe_mv_down_tensor(b->part, b->mid, b->selected, map, size, o->down, o->expert_type,
                                                   NE, T, K, FF, LAT, 0, UINT32_MAX), "expert down rows");
    }
    require_ok(ds4_gpu_core_moe_reduce_norm_tensor(b->m, b->part, b->weights, b->selected, 0, map, size, o->post_exp_norm, T, K, K, LAT, eps_post),
               "expert combine");
    require_ok(ds4_gpu_matmul_quant_tensor(b->u, map, size, o->latent_up, o->dense_type, LAT, E, b->m, T), "latent up");
    require_ok(ds4_gpu_core_rms_norm_residual_tensor(b->out, b->h, b->u, map, size, o->post_ffw_norm, o->alpha_f, o->beta_f, E, T, eps_post),
               "ffn residual");
    if (!g_no_batch) require_ok(ds4_gpu_end_commands(), "end commands");
}

static layer_buffers alloc_layer_buffers(const muse_ref_shape *s, uint32_t T, uint32_t cap) {
    const uint32_t E = s->n_embd, QD = s->n_head * s->head_dim, KD = s->n_head_kv * s->head_dim;
    const uint32_t LAT = s->n_latent, FF = s->n_ff, NE = s->n_expert, K = s->n_used;
    layer_buffers b;
    b.a = poisoned((uint64_t)T * E * 4); b.q = poisoned((uint64_t)T * QD * 4); b.k = poisoned((uint64_t)T * KD * 4);
    b.v = poisoned((uint64_t)T * KD * 4); b.g = poisoned((uint64_t)T * QD * 4); b.qn = poisoned((uint64_t)T * QD * 4);
    b.kn = poisoned((uint64_t)T * KD * 4); b.heads = poisoned((uint64_t)T * QD * 4); b.o = poisoned((uint64_t)T * E * 4);
    b.h = poisoned((uint64_t)T * E * 4); b.f = poisoned((uint64_t)T * E * 4); b.logits = poisoned((uint64_t)T * NE * 4);
    b.selected = poisoned((uint64_t)T * K * 4); b.weights = poisoned((uint64_t)T * K * 4); b.ld = poisoned((uint64_t)T * LAT * 4);
    b.l = poisoned((uint64_t)T * LAT * 4); b.mid = poisoned((uint64_t)T * K * FF * 4); b.part = poisoned((uint64_t)T * K * LAT * 4);
    b.lists = poisoned((uint64_t)NE * T * K * 4); b.counts = poisoned((uint64_t)NE * 4); b.m = poisoned((uint64_t)T * LAT * 4);
    b.u = poisoned((uint64_t)T * E * 4); b.out = poisoned((uint64_t)T * E * 4); b.mask = poisoned((uint64_t)T * cap * 2);
    return b;
}

static void free_layer_buffers(layer_buffers *b) {
    ds4_gpu_tensor *all[] = { b->a, b->q, b->k, b->v, b->g, b->qn, b->kn, b->heads, b->o, b->h, b->f, b->logits, b->selected,
        b->weights, b->ld, b->l, b->mid, b->part, b->lists, b->counts, b->m, b->u, b->out, b->mask };
    for (size_t i = 0; i < sizeof(all) / sizeof(all[0]); i++) ds4_gpu_tensor_free(all[i]);
}

static void test_tp_ffn_partials(const muse_ref_shape *s, bool use_mm, uint32_t T, uint32_t world,
                                 const uint32_t *shares) {
    const uint32_t E = s->n_embd, LAT = s->n_latent, FF = s->n_ff, NE = s->n_expert, K = s->n_used;
    const void *map = g_arena.base;
    const uint64_t size = g_arena.size;
    const float eps = (float)s->eps_norm, eps_post = (float)s->eps_post;
    muse_ref_layer L;
    const uint64_t arena_mark = g_arena.used;
    layer_offsets o = make_layer(s, false, 16, &L);
    layer_buffers b = alloc_layer_buffers(s, T, 64);
    float *f = rand_f32((uint64_t)T * E, 1.0f);
    ds4_gpu_tensor *gf = upload_f32(f, (uint64_t)T * E);
    require_ok(ds4_gpu_begin_commands(), "begin commands");
    require_ok(ds4_gpu_matmul_f32_tensor(b.logits, map, size, o.router, E, NE, gf, T), "router projection");
    require_ok(ds4_gpu_core_moe_router_sigmoid_topk_tensor(b.selected, b.weights, b.logits, map, size, o.bias, T, NE, K,
                                          (float)s->route_floor), "router");
    require_ok(ds4_gpu_end_commands(), "end commands");
    int32_t *sel = malloc((uint64_t)T * K * sizeof(int32_t));
    require_ok(ds4_gpu_tensor_read(b.selected, 0, sel, (uint64_t)T * K * sizeof(int32_t)), "selected read");
    ds4_gpu_tensor *gsel = ds4_gpu_tensor_alloc((uint64_t)T * K * sizeof(int32_t));
    float *whole = NULL;
    int64_t *sum_i64 = calloc((uint64_t)T * LAT, sizeof(int64_t));
    ds4_gpu_tensor *gi64 = ds4_gpu_tensor_alloc((uint64_t)T * LAT * sizeof(int64_t));
    ds4_gpu_tensor *gsum = ds4_gpu_tensor_alloc((uint64_t)T * LAT * sizeof(int64_t)), *gout = poisoned((uint64_t)T * LAT * sizeof(float));
    for (uint32_t rank = 0; rank <= world; rank++) {
        uint32_t first = 0, count = NE;
        if (rank < world) {
            for (uint32_t r = 0; r < rank; r++) first += shares[r];
            count = shares[rank];
        }
        require_ok(ds4_gpu_tensor_write(gsel, 0, sel, (uint64_t)T * K * sizeof(int32_t)), "selection write");
        ds4_gpu_core_moe_set_expert_window(rank < world ? first : 0u, rank < world ? count : 0u);
        require_ok(ds4_gpu_begin_commands(), "begin commands");
        if (rank < world)
            require_ok(ds4_gpu_core_moe_tp_owner_mask_tensor(gsel, T * K, first, count), "owner mask");
        require_ok(ds4_gpu_matmul_quant_tensor(b.ld, map, size, o.latent_down, o.dense_type, E, LAT, gf, T), "latent down");
        require_ok(ds4_gpu_rms_norm_weight_rows_tensor(b.l, b.ld, map, size, o.pre_exp_norm, LAT, T, eps), "pre-expert norm");
        if (use_mm) {
            require_ok(ds4_gpu_core_moe_build_lists_tensor(b.lists, b.counts, gsel, T, K, NE, T * K), "expert lists");
            require_ok(ds4_gpu_core_moe_mm_mid_tensor(b.mid, b.l, b.lists, b.counts, map, size, o.gate, o.up,
                                                      16, NE, T, K, K, LAT, FF, T * K), "expert gate/up tiles");
            require_ok(ds4_gpu_core_moe_mm_down_tensor(b.part, b.mid, b.lists, b.counts, map, size, o.down,
                                                       16, NE, T, K, K, FF, LAT, T * K), "expert down tiles");
        } else {
            require_ok(ds4_gpu_core_moe_mv_mid_tensor(b.mid, b.l, gsel, map, size, o.gate, o.up, 16,
                                                      NE, T, K, LAT, FF, 0, 0, UINT32_MAX), "expert gate/up rows");
            require_ok(ds4_gpu_core_moe_mv_down_tensor(b.part, b.mid, gsel, map, size, o.down, 16,
                                                       NE, T, K, FF, LAT, 0, UINT32_MAX), "expert down rows");
        }
        require_ok(ds4_gpu_core_moe_reduce_norm_tensor(rank < world ? gi64 : b.m, b.part, b.weights, rank < world ? gsel : NULL,
                                                       rank < world, map, size, o.post_exp_norm, T, K, K, LAT, eps_post), "expert combine");
        require_ok(ds4_gpu_end_commands(), "end commands");
        if (rank < world) {
            require_ok(ds4_gpu_tensor_write(gsum, 0, sum_i64, (uint64_t)T * LAT * sizeof(int64_t)), "sum write");
            require_ok(ds4_gpu_core_moe_exact_add_tensor(gsum, gsum, gi64, T * LAT), "exact add");
            require_ok(ds4_gpu_tensor_read(gsum, 0, sum_i64, (uint64_t)T * LAT * sizeof(int64_t)), "sum read");
        } else {
            whole = download_f32(b.m, (uint64_t)T * LAT);
        }
    }
    ds4_gpu_core_moe_set_expert_window(0, 0);
    require_ok(ds4_gpu_tensor_write(gsum, 0, sum_i64, (uint64_t)T * LAT * sizeof(int64_t)), "sum write");
    require_ok(ds4_gpu_core_moe_exact_to_f32_tensor(gout, gsum, T * LAT), "exact sum to float");
    float *sum = download_f32(gout, (uint64_t)T * LAT);
    char what[160];
    snprintf(what, sizeof(what), "tensor split: %u ranks' FFN partials (%u", world, shares[0]);
    for (uint32_t r = 1; r < world; r++) snprintf(what + strlen(what), sizeof(what) - strlen(what), "+%u", shares[r]);
    snprintf(what + strlen(what), sizeof(what) - strlen(what), " of %u experts) are the whole, bit for bit, T=%u %s", NE, T,
             use_mm ? "tiles" : "rows");
    uint64_t off = 0;
    for (uint64_t i = 0; i < (uint64_t)T * LAT; i++) if (memcmp(&sum[i], &whole[i], sizeof(float)) != 0) off++;
    if (off) {
        fprintf(stderr, "%s: %llu of %llu values differ\n", what, (unsigned long long)off, (unsigned long long)T * LAT);
        exit(1);
    }
    printf("  %-62s ok  every value the whole's\n", what);
    free(f); free(sel); free(whole); free(sum); free(sum_i64);
    ds4_gpu_tensor_free(gf); ds4_gpu_tensor_free(gsel); ds4_gpu_tensor_free(gi64); ds4_gpu_tensor_free(gsum); ds4_gpu_tensor_free(gout);
    free_layer_buffers(&b); free_layer(&L);
    g_arena.used = arena_mark;
}

static uint64_t cut_row_bytes(uint32_t type, uint32_t n) {
    return type == 8u ? (uint64_t)n / 32u * 34u : (uint64_t)n / 256u * 210u;
}

static void test_tp_attention_cut(const char *name, const muse_ref_shape *s, bool sliding, uint32_t T, uint32_t world) {
    const uint32_t E = s->n_embd, H = s->n_head, HK = s->n_head_kv, D = s->head_dim, QD = H * D, group = H / HK;
    const void *map = g_arena.base;
    const uint64_t size = g_arena.size;
    const float eps = (float)s->eps_norm;
    muse_ref_layer L;
    const uint64_t arena_mark = g_arena.used;
    layer_offsets o = make_layer(s, sliding, 16, &L);
    const uint32_t cap = sliding && 2u * s->window > 64u ? 2u * s->window : 64u, pos0 = 0;
    float *x = rand_f32((uint64_t)T * E, 1.0f);
    ds4_gpu_tensor *gx = upload_f32(x, (uint64_t)T * E);
    float *whole = NULL, *sum = calloc((uint64_t)T * E, sizeof(float));
    for (uint32_t rank = 0; rank <= world; rank++) {
        uint32_t kv0 = 0, nkv = HK;
        if (rank < world) {
            const uint32_t base = HK / world, rem = HK % world;
            nkv = base + (rank < rem ? 1u : 0u);
            kv0 = rank * base + (rank < rem ? rank : rem);
        }
        if (nkv == 0) continue;
        const uint32_t Hr = nkv * group, h0 = kv0 * group, QDr = Hr * D, KDr = nkv * D;
        layer_buffers b = alloc_layer_buffers(s, T, cap);
        ds4_gpu_tensor *kc = poisoned((uint64_t)nkv * cap * D * 2u), *vc = poisoned((uint64_t)nkv * cap * D * 2u);
        ds4_gpu_tensor *part = poisoned((uint64_t)T * E * sizeof(float));
        require_ok(ds4_gpu_begin_commands(), "begin commands");
        require_ok(ds4_gpu_rms_norm_weight_rows_tensor(b.a, gx, map, size, o.attn_norm, E, T, eps), "attn norm");
        require_ok(ds4_gpu_matmul_quant_tensor(b.q, map, size, o.wq + (uint64_t)h0 * D * cut_row_bytes(o.q_type, E), o.q_type, E, QDr, b.a, T), "q rows");
        require_ok(ds4_gpu_matmul_quant_tensor(b.k, map, size, o.wk + (uint64_t)kv0 * D * cut_row_bytes(o.dense_type, E), o.dense_type, E, KDr, b.a, T), "k rows");
        require_ok(ds4_gpu_matmul_quant_tensor(b.v, map, size, o.wv + (uint64_t)kv0 * D * cut_row_bytes(o.dense_type, E), o.dense_type, E, KDr, b.a, T), "v rows");
        require_ok(ds4_gpu_matmul_quant_tensor(b.g, map, size, o.wgate + (uint64_t)h0 * D * cut_row_bytes(o.dense_type, E), o.dense_type, E, QDr, b.a, T), "gate rows");
        require_ok(ds4_gpu_rms_norm_weight_rows_tensor(b.qn, b.q, map, size, o.q_norm, D, T * Hr, eps), "q norm");
        require_ok(ds4_gpu_rms_norm_weight_rows_tensor(b.kn, b.k, map, size, o.k_norm, D, T * nkv, eps), "k norm");
        if (sliding) {
            require_ok(ds4_gpu_rope_tail_tensor(b.qn, T, Hr, D, D, pos0, 262144, false, (float)s->rope_theta, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f), "q rope");
            require_ok(ds4_gpu_rope_tail_tensor(b.kn, T, nkv, D, D, pos0, 262144, false, (float)s->rope_theta, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f), "k rope");
        }
        require_ok(ds4_gpu_core_kv_store_tensor(kc, vc, b.kn, b.v, T, nkv, D, cap, pos0, sliding), "kv store");
        const uint32_t n_keys = sliding && pos0 + T > cap ? cap : pos0 + T;
        if (sliding) require_ok(ds4_gpu_core_window_mask_tensor(b.mask, T, cap, s->window, pos0, n_keys), "window mask");
        require_ok(ds4_gpu_core_attention_tensor(b.heads, b.qn, kc, vc, sliding ? b.mask : NULL, T, pos0, n_keys, cap, Hr, nkv, D), "attention");
        require_ok(ds4_gpu_core_rms_norm_gate_rows_tensor(b.heads, b.g, T * Hr, D, eps), "head norm gate");
        if (rank < world)
            require_ok(ds4_gpu_matmul_quant_kslice_rows_tensor(part, map, size, o.wo, o.q_type, QD, (uint64_t)h0 * D, QDr, E, b.heads, T), "output slice");
        else
            require_ok(ds4_gpu_matmul_quant_tensor(b.o, map, size, o.wo, o.q_type, QD, E, b.heads, T), "output projection");
        require_ok(ds4_gpu_end_commands(), "end commands");
        if (rank < world) {
            float *pf = download_f32(part, (uint64_t)T * E);
            for (uint64_t i = 0; i < (uint64_t)T * E; i++) sum[i] += pf[i];
            free(pf);
        } else {
            whole = download_f32(b.o, (uint64_t)T * E);
        }
        ds4_gpu_tensor_free(kc); ds4_gpu_tensor_free(vc); ds4_gpu_tensor_free(part);
        free_layer_buffers(&b);
    }
    char what[160];
    snprintf(what, sizeof(what), "attention cut: %u ranks' partials of %s (%u KV heads) are the whole, T=%u %s", world, name, HK, T,
             sliding ? "sliding" : "global");
    double *ref = to_double(whole, (uint64_t)T * E);
    check_close(what, sum, ref, (uint64_t)T * E, 2e-3);
    free(x); free(whole); free(sum); free(ref);
    ds4_gpu_tensor_free(gx); free_layer(&L);
    g_arena.used = arena_mark;
}

static void test_rows_split(const char *name, const muse_ref_shape *s, bool sliding, uint32_t before, uint32_t T,
                            uint32_t parts, const uint32_t *rows) {
    const uint32_t E = s->n_embd, HK = s->n_head_kv, D = s->head_dim, QD = s->n_head * D, KD = HK * D, LAT = s->n_latent;
    enum { STAGES = 10 };
    static const char *const stage_name[STAGES] = { "attention norm", "q projection", "k projection", "attention",
        "output projection", "attention residual", "ffn norm", "pre-expert norm", "expert combine", "ffn residual" };
    const uint32_t width[STAGES] = { E, QD, KD, QD, E, E, E, LAT, LAT, E };
    muse_ref_layer L;
    const uint64_t arena_mark = g_arena.used;
    layer_offsets o = make_layer(s, sliding, 16, &L);
    const uint32_t cap = sliding ? 2u * s->window : before + T;
    float *x0 = before ? rand_f32((uint64_t)before * E, 1.0f) : NULL, *x = rand_f32((uint64_t)T * E, 1.0f);
    ds4_gpu_tensor *gx0 = before ? upload_f32(x0, (uint64_t)before * E) : NULL, *gx = upload_f32(x, (uint64_t)T * E);
    float *got[2][STAGES] = { { NULL }, { NULL } };
    for (int form = 0; form < 2; form++) {
        ds4_gpu_tensor *kc = poisoned((uint64_t)HK * cap * D * 2u), *vc = poisoned((uint64_t)HK * cap * D * 2u);
        layer_buffers b = alloc_layer_buffers(s, before > T ? before : T, cap);
        ds4_gpu_tensor *const stage_t[STAGES] = { b.a, b.q, b.k, b.heads, b.o, b.h, b.f, b.l, b.m, b.out };
        if (before) gpu_layer_forward(s, &o, sliding, true, 0, before, cap, gx0, kc, vc, &b);
        for (int st = 0; st < STAGES; st++) got[form][st] = malloc((uint64_t)T * width[st] * sizeof(float));
        for (uint32_t k = 0, r0 = 0; k < (form ? parts : 1u); r0 += form ? rows[k] : T, k++) {
            const uint32_t n = form ? rows[k] : T;
            ds4_gpu_tensor *xv = ds4_gpu_tensor_view(gx, (uint64_t)r0 * E * sizeof(float), (uint64_t)n * E * sizeof(float));
            require_ok(xv != NULL, "rows view");
            gpu_layer_forward(s, &o, sliding, true, before + r0, n, cap, xv, kc, vc, &b);
            for (int st = 0; st < STAGES; st++) {
                float *v = download_f32(stage_t[st], (uint64_t)n * width[st]);
                memcpy(got[form][st] + (uint64_t)r0 * width[st], v, (uint64_t)n * width[st] * sizeof(float));
                free(v);
            }
            ds4_gpu_tensor_free(xv);
        }
        ds4_gpu_tensor_free(kc); ds4_gpu_tensor_free(vc);
        free_layer_buffers(&b);
    }
    char what[160];
    snprintf(what, sizeof(what), "rows split: %s %s layer, %u rows after %u in %u parts (%u", name,
             sliding ? "sliding" : "global", T, before, parts, rows[0]);
    for (uint32_t k = 1; k < parts; k++) snprintf(what + strlen(what), sizeof(what) - strlen(what), "+%u", rows[k]);
    snprintf(what + strlen(what), sizeof(what) - strlen(what), ") are the whole chunk");
    int first = -1;
    for (int st = 0; st < STAGES && first < 0; st++) {
        uint64_t off = 0;
        for (uint64_t i = 0; i < (uint64_t)T * width[st]; i++)
            if (memcmp(&got[0][st][i], &got[1][st][i], sizeof(float)) != 0) off++;
        if (off) {
            fprintf(stderr, "%s: the %s parts first, %llu of %llu values\n", what, stage_name[st],
                    (unsigned long long)off, (unsigned long long)T * width[st]);
            first = st;
        }
    }
    if (first >= 0) exit(1);
    printf("  %-62s ok  every value the whole's\n", what);
    for (int form = 0; form < 2; form++) for (int st = 0; st < STAGES; st++) free(got[form][st]);
    free(x0); free(x);
    ds4_gpu_tensor_free(gx0); ds4_gpu_tensor_free(gx); free_layer(&L);
    g_arena.used = arena_mark;
}

static void test_streamed_experts(const muse_ref_shape *s, uint32_t T, bool mask_one) {
    const uint32_t E = s->n_embd, LAT = s->n_latent, FF = s->n_ff, NE = s->n_expert, K = s->n_used;
    const void *map = g_arena.base;
    const uint64_t size = g_arena.size;
    const float eps = (float)s->eps_norm;
    muse_ref_layer L;
    const uint64_t arena_mark = g_arena.used;
    layer_offsets o = make_layer(s, false, 16, &L);
    layer_buffers b = alloc_layer_buffers(s, T, 64);
    float *f = rand_f32((uint64_t)T * E, 1.0f);
    ds4_gpu_tensor *gf = upload_f32(f, (uint64_t)T * E);
    require_ok(ds4_gpu_begin_commands(), "begin commands");
    require_ok(ds4_gpu_matmul_f32_tensor(b.logits, map, size, o.router, E, NE, gf, T), "router projection");
    require_ok(ds4_gpu_core_moe_router_sigmoid_topk_tensor(b.selected, b.weights, b.logits, map, size, o.bias, T, NE, K,
                                          (float)s->route_floor), "router");
    require_ok(ds4_gpu_matmul_quant_tensor(b.ld, map, size, o.latent_down, o.dense_type, E, LAT, gf, T), "latent down");
    require_ok(ds4_gpu_rms_norm_weight_rows_tensor(b.l, b.ld, map, size, o.pre_exp_norm, LAT, T, eps), "pre-expert norm");
    require_ok(ds4_gpu_end_commands(), "end commands");
    int32_t *sel = malloc((uint64_t)T * K * sizeof(int32_t));
    require_ok(ds4_gpu_tensor_read(b.selected, 0, sel, (uint64_t)T * K * sizeof(int32_t)), "selected read");
    if (mask_one) {
        sel[1] = -1;
        require_ok(ds4_gpu_tensor_write(b.selected, 0, sel, (uint64_t)T * K * sizeof(int32_t)), "selected write");
    }
    ds4_gpu_tensor *mid_r = poisoned((uint64_t)T * K * FF * 4u), *part_r = poisoned((uint64_t)T * K * LAT * 4u);
    require_ok(ds4_gpu_begin_commands(), "begin commands");
    require_ok(ds4_gpu_core_moe_mv_mid_tensor(mid_r, b.l, b.selected, map, size, o.gate, o.up, 16, NE, T, K, LAT, FF, 0, 0, UINT32_MAX), "resident gate/up rows");
    require_ok(ds4_gpu_core_moe_mv_down_tensor(part_r, mid_r, b.selected, map, size, o.down, 16, NE, T, K, FF, LAT, 0, UINT32_MAX), "resident down rows");
    require_ok(ds4_gpu_end_commands(), "end commands");
    float *mid_ref = download_f32(mid_r, (uint64_t)T * K * FF), *part_ref = download_f32(part_r, (uint64_t)T * K * LAT);
    int32_t ids[384]; uint32_t n_ids = 0; uint8_t seen[384] = { 0 };
    for (uint64_t i = 0; i < (uint64_t)T * K; i++) if (sel[i] >= 0 && !seen[sel[i]]) { seen[sel[i]] = 1; ids[n_ids++] = sel[i]; }
    const ds4_gpu_stream_expert_table table = {
        .model_map = map, .model_size = size, .layer = 3, .n_total_expert = NE,
        .gate_offset = o.gate, .up_offset = o.up, .down_offset = o.down,
        .gate_expert_bytes = (uint64_t)LAT / 256u * 66u * FF, .down_expert_bytes = (uint64_t)FF / 256u * 66u * LAT,
    };
    ds4_gpu_set_ssd_streaming(true);
    ds4_gpu_set_streaming_expert_cache_expert_bytes(2u * table.gate_expert_bytes + table.down_expert_bytes);
    ds4_gpu_set_streaming_expert_cache_budget(NE + 8u);
    ds4_gpu_tensor *mid_s = poisoned((uint64_t)T * K * FF * 4u), *part_s = poisoned((uint64_t)T * K * LAT * 4u);
    require_ok(ds4_gpu_begin_commands(), "begin commands");
    require_ok(!ds4_gpu_core_moe_mv_mid_streamed_tensor(mid_s, b.l, b.selected, &table, ids, n_ids, 16, T, K, LAT, FF), "an unseeded expert is refused");
    require_ok(ds4_gpu_stream_expert_cache_seed_experts_gpu_copy(&table, ids, NULL, n_ids), "seed the cache from the map");
    require_ok(ds4_gpu_end_commands(), "end commands");
    require_ok(ds4_gpu_synchronize(), "the copies done");
    for (int pass = 0; pass < 2; pass++) {
        if (pass == 1) {
            int32_t others[384]; uint32_t n_others = 0;
            for (uint32_t ex = 0; ex < NE && n_others < n_ids; ex++) if (!seen[ex]) others[n_others++] = (int32_t)ex;
            ds4_gpu_set_streaming_expert_cache_budget(n_ids);
            require_ok(ds4_gpu_begin_commands(), "begin commands");
            require_ok(ds4_gpu_stream_expert_cache_seed_experts_gpu_copy(&table, others, NULL, n_others), "seed other experts");
            require_ok(ds4_gpu_end_commands(), "end commands");
            require_ok(ds4_gpu_synchronize(), "the copies done");
            require_ok(ds4_gpu_begin_commands(), "begin commands");
            require_ok(ds4_gpu_stream_expert_cache_seed_experts_gpu_copy(&table, ids, NULL, n_ids), "seed the cache again");
            require_ok(ds4_gpu_end_commands(), "end commands");
            require_ok(ds4_gpu_synchronize(), "the copies done");
        }
        require_ok(ds4_gpu_begin_commands(), "begin commands");
        require_ok(ds4_gpu_core_moe_mv_mid_streamed_tensor(mid_s, b.l, b.selected, &table, ids, n_ids, 16, T, K, LAT, FF), "streamed gate/up rows");
        require_ok(ds4_gpu_core_moe_mv_down_streamed_tensor(part_s, mid_s, b.selected, &table, ids, n_ids, 16, T, K, FF, LAT), "streamed down rows");
        require_ok(ds4_gpu_end_commands(), "end commands");
        float *mid_got = download_f32(mid_s, (uint64_t)T * K * FF), *part_got = download_f32(part_s, (uint64_t)T * K * LAT);
        char what[160];
        snprintf(what, sizeof(what), "streamed experts: %u distinct of %u by address are the resident rows, bit for bit, T=%u%s%s",
                 n_ids, NE, T, mask_one ? ", a masked slot" : "", pass ? ", seeded again" : "");
        uint64_t off = 0;
        for (uint64_t i = 0; i < (uint64_t)T * K * FF; i++) if (memcmp(&mid_got[i], &mid_ref[i], 4) != 0) off++;
        for (uint64_t i = 0; i < (uint64_t)T * K * LAT; i++) if (memcmp(&part_got[i], &part_ref[i], 4) != 0) off++;
        if (off) { fprintf(stderr, "%s: %llu values differ\n", what, (unsigned long long)off); exit(1); }
        printf("  %-62s ok  every value the resident's\n", what);
        free(mid_got); free(part_got);
    }
    ds4_gpu_set_streaming_expert_cache_budget(0);
    ds4_gpu_set_ssd_streaming(false);
    free(f); free(sel); free(mid_ref); free(part_ref);
    ds4_gpu_tensor_free(gf); ds4_gpu_tensor_free(mid_r); ds4_gpu_tensor_free(part_r); ds4_gpu_tensor_free(mid_s); ds4_gpu_tensor_free(part_s);
    free_layer_buffers(&b); free_layer(&L);
    g_arena.used = arena_mark;
}

static double vit_gelu(double x) { return 0.5 * x * (1.0 + erf(x / sqrt(2.0))); }

static void vit_layernorm(const double *x, const double *w, const double *b, double *out, uint32_t rows, uint32_t E, double eps) {
    for (uint32_t r = 0; r < rows; r++) {
        double mean = 0.0, var = 0.0;
        for (uint32_t i = 0; i < E; i++) mean += x[(uint64_t)r * E + i];
        mean /= E;
        for (uint32_t i = 0; i < E; i++) { const double d = x[(uint64_t)r * E + i] - mean; var += d * d; }
        const double rs = 1.0 / sqrt(var / E + eps);
        for (uint32_t i = 0; i < E; i++) out[(uint64_t)r * E + i] = (x[(uint64_t)r * E + i] - mean) * rs * w[i] + b[i];
    }
}

static void vit_matmul(const double *x, const double *w, const double *bias, double *out, uint32_t rows, uint32_t in, uint32_t outd) {
    for (uint32_t r = 0; r < rows; r++)
        for (uint32_t o = 0; o < outd; o++) {
            double acc = bias ? bias[o] : 0.0;
            for (uint32_t i = 0; i < in; i++) acc += x[(uint64_t)r * in + i] * w[(uint64_t)o * in + i];
            out[(uint64_t)r * outd + o] = acc;
        }
}

static void test_vit_encoder(uint32_t projector_width, uint32_t projector_offset) {
    const uint32_t E = 192, H = 2, D = 96, FF = 256, IN = 48;
    const uint32_t GH = projector_offset ? 16 : projector_width ? 8 : 4;
    const uint32_t GW = projector_offset ? 8 : 6, WIN = 2, M = 2, L = 2, OUT = 64;
    const uint32_t P0 = projector_width ? projector_width : 128;
    const uint32_t rows = GH * GW, n_out = (GH / M) * (GW / M), ME = E * M * M, P1 = P0;
    const double eps = 1e-5, theta = 10000.0;
    const uint64_t arena_mark = g_arena.used;
    ds4_gpu_core_vit_weights w;
    memset(&w, 0, sizeof(w));
    w.map = g_arena.base; w.size = g_arena.size;
    w.n_embd = E; w.n_ff = FF; w.n_head = H; w.head_dim = D; w.in_patch = IN; w.n_layer = L; w.merge = M; w.n_out = OUT;
    w.mm0_out = P0; w.mm1_out = projector_width ? 0 : P1; w.eps = (float)eps; w.rope_theta = (float)theta;
    double *patch_w, *pre_w, *pre_b, *post_w, *post_b, *mm0, *mm1 = NULL, *mm2;
    w.patch_w = muse_arena_f32(&g_arena, (uint64_t)E * IN, &patch_w, -0.2f, 0.2f);
    w.pre_ln_w = muse_arena_f32(&g_arena, E, &pre_w, 0.8f, 1.2f); w.pre_ln_b = muse_arena_f32(&g_arena, E, &pre_b, -0.1f, 0.1f);
    w.post_ln_w = muse_arena_f32(&g_arena, E, &post_w, 0.8f, 1.2f); w.post_ln_b = muse_arena_f32(&g_arena, E, &post_b, -0.1f, 0.1f);
    w.mm0_w = muse_arena_rows(&g_arena, 8, P0, ME, &mm0, 0.05f); w.mm0_type = 8;
    if (w.mm1_out) {
        w.mm1_w = muse_arena_rows(&g_arena, 8, P1, P0, &mm1, 0.1f);
        w.mm1_type = 8;
    }
    w.mm2_w = muse_arena_alloc(&g_arena, projector_offset + (uint64_t)OUT * P1 * sizeof(uint16_t)) + projector_offset;
    w.mm2_type = 30;
    uint16_t *mm2_bf16 = (uint16_t *)(g_arena.base + w.mm2_w);
    mm2 = malloc((uint64_t)OUT * P1 * sizeof(*mm2));
    require_ok(mm2 != NULL, "vit BF16 projector reference allocation");
    for (uint32_t i = 0; i < OUT * P1; i++) {
        float value = 0.1f * muse_frand();
        uint32_t bits;
        memcpy(&bits, &value, sizeof(bits));
        mm2_bf16[i] = (uint16_t)(bits >> 16);
        bits &= 0xffff0000u;
        memcpy(&value, &bits, sizeof(value));
        mm2[i] = value;
    }
    double *ln1w[2], *ln1b[2], *ln2w[2], *ln2b[2], *qw[2], *qb[2], *kw[2], *kb[2], *vw[2], *vb[2], *ow[2], *ob[2], *uw[2], *ub[2], *dw[2], *db[2];
    for (uint32_t il = 0; il < L; il++) {
        ds4_gpu_core_vit_layer *l = &w.layer[il];
        l->ln1_w = muse_arena_f32(&g_arena, E, &ln1w[il], 0.8f, 1.2f); l->ln1_b = muse_arena_f32(&g_arena, E, &ln1b[il], -0.1f, 0.1f);
        l->ln2_w = muse_arena_f32(&g_arena, E, &ln2w[il], 0.8f, 1.2f); l->ln2_b = muse_arena_f32(&g_arena, E, &ln2b[il], -0.1f, 0.1f);
        l->q_w = muse_arena_rows(&g_arena, 8, E, E, &qw[il], 0.08f); l->q_b = muse_arena_f32(&g_arena, E, &qb[il], -0.1f, 0.1f); l->q_type = 8;
        l->k_w = muse_arena_rows(&g_arena, 8, E, E, &kw[il], 0.08f); l->k_b = muse_arena_f32(&g_arena, E, &kb[il], -0.1f, 0.1f); l->k_type = 8;
        l->v_w = muse_arena_rows(&g_arena, 8, E, E, &vw[il], 0.08f); l->v_b = muse_arena_f32(&g_arena, E, &vb[il], -0.1f, 0.1f); l->v_type = 8;
        l->out_w = muse_arena_rows(&g_arena, 8, E, E, &ow[il], 0.08f); l->out_b = muse_arena_f32(&g_arena, E, &ob[il], -0.1f, 0.1f); l->out_type = 8;
        l->up_w = muse_arena_rows(&g_arena, 8, FF, E, &uw[il], 0.08f); l->up_b = muse_arena_f32(&g_arena, FF, &ub[il], -0.1f, 0.1f); l->up_type = 8;
        l->down_w = muse_arena_rows(&g_arena, 8, E, FF, &dw[il], 0.08f); l->down_b = muse_arena_f32(&g_arena, E, &db[il], -0.1f, 0.1f); l->down_type = 8;
        l->global = il + 1u == L;
    }
    require_ok(ds4_gpu_set_model_map(g_arena.base, g_arena.size), "model map registration");
    float *patches = rand_f32((uint64_t)rows * IN, 1.0f), *pos = rand_f32((uint64_t)rows * E, 0.5f);
    double *patch_b, *mm2_b;
    const uint64_t patch_b_off = muse_arena_f32(&g_arena, E, &patch_b, -1.5f, -0.1f);
    const uint64_t mm2_b_off = muse_arena_f32(&g_arena, OUT, &mm2_b, 0.05f, 0.35f);
    ds4_gpu_tensor *bias_out = ds4_gpu_tensor_alloc(2u * sizeof(float));
    ds4_gpu_tensor *misaligned = ds4_gpu_tensor_view(bias_out, 1, sizeof(float));
    require_ok(misaligned != NULL, "vit row bias misaligned view");
    require_ok(!ds4_gpu_core_add_row_bias_f32_tensor(misaligned, w.map, w.size, patch_b_off, 1, 1),
               "vit row bias rejects misaligned output");
    require_ok(!ds4_gpu_core_add_row_bias_f32_tensor(bias_out, w.map, w.size, patch_b_off + 1, 1, 1),
               "vit row bias rejects misaligned weight");
    ds4_gpu_tensor_free(misaligned);
    ds4_gpu_tensor_free(bias_out);
    int32_t perm[rows], inv[rows], pos_wh[2 * rows];
    uint32_t seg_end[rows], n_seg = 0, n = 0;
    for (uint32_t wy = 0; wy < (GH + WIN - 1) / WIN; wy++)
        for (uint32_t wx = 0; wx < (GW + WIN - 1) / WIN; wx++) {
            uint32_t count = 0;
            for (uint32_t hh = 0; hh < WIN; hh++) for (uint32_t ww = 0; ww < WIN; ww++) {
                const uint32_t gy = wy * WIN + hh, gx = wx * WIN + ww;
                if (gy < GH && gx < GW) { perm[n++] = (int32_t)(gy * GW + gx); count++; }
            }
            if (count) seg_end[n_seg++] = n;
        }
    for (uint32_t i = 0; i < rows; i++) { const uint32_t o = (uint32_t)perm[i]; pos_wh[2 * i] = (int32_t)(o % GW) + 1; pos_wh[2 * i + 1] = (int32_t)(o / GW) + 1; inv[o] = (int32_t)i; }
    float *got = malloc((uint64_t)n_out * OUT * sizeof(float));
    double *x = malloc((uint64_t)rows * E * 8), *t = malloc((uint64_t)rows * E * 8), *q = malloc((uint64_t)rows * E * 8);
    double *k = malloc((uint64_t)rows * E * 8), *v = malloc((uint64_t)rows * E * 8), *att = malloc((uint64_t)rows * E * 8), *f = malloc((uint64_t)rows * FF * 8);
    double *pd = to_double(patches, (uint64_t)rows * IN), *posd = to_double(pos, (uint64_t)rows * E);
    double *shuf = malloc((uint64_t)n_out * ME * 8), *p0 = malloc((uint64_t)n_out * P0 * 8), *p1 = malloc((uint64_t)n_out * P1 * 8), *ref = malloc((uint64_t)n_out * OUT * 8);
    const char *const disables[] = { NULL, "DS4_METAL_DISABLE_GLM53_BF16_MV_WIDE",
                                          "DS4_METAL_DISABLE_GLM53_BF16_MV_MULTI" };
    char name[128];
    snprintf(name, sizeof(name), "ViT BF16 projector: width %u, offset %% 16 = %u, %u rows",
             P1, (unsigned)(w.mm2_w % 16u), n_out);
    for (size_t pass = 0; pass < sizeof(disables) / sizeof(*disables); pass++) {
        w.patch_b = pass ? patch_b_off : 0;
        w.mm2_b = pass ? mm2_b_off : 0;
        const char *disable = disables[pass];
        const bool set_disable = disable && getenv(disable) == NULL;
        if (set_disable) require_ok(setenv(disable, "1", 1) == 0, disable);
        for (uint64_t i = 0; i < (uint64_t)n_out * OUT; i++) got[i] = NAN;
        require_ok(ds4_gpu_core_vit_encode(&w, patches, rows, GH, GW, pos, perm, inv, pos_wh, seg_end, n_seg, got), "vit encode");
        if (set_disable) require_ok(unsetenv(disable) == 0, disable);
        vit_matmul(pd, patch_w, pass ? patch_b : NULL, t, rows, IN, E);
        for (uint64_t i = 0; i < (uint64_t)rows * E; i++) t[i] += posd[i];
        vit_layernorm(t, pre_w, pre_b, x, rows, E, eps);
        for (uint32_t il = 0; il < L; il++) {
            vit_layernorm(x, ln1w[il], ln1b[il], t, rows, E, eps);
            vit_matmul(t, qw[il], qb[il], q, rows, E, E); vit_matmul(t, kw[il], kb[il], k, rows, E, E); vit_matmul(t, vw[il], vb[il], v, rows, E, E);
            for (uint32_t r = 0; r < rows; r++) {
                const double wp = (double)(r % GW) + 1.0, hp = (double)(r / GW) + 1.0;
                for (uint32_t h = 0; h < H; h++) for (uint32_t i = 0; i < D / 2; i++) {
                    const uint32_t j = i < D / 4 ? i : i - D / 4;
                    const uint32_t d0 = i < D / 4 ? 2 * j : D / 2 + 2 * j, d1 = d0 + 1;
                    const double angle = (i < D / 4 ? wp : hp) * pow(theta, -2.0 * j / (double)(D / 2));
                    const double c = cos(angle), sn = sin(angle);
                    double *qr = q + (uint64_t)r * E + h * D, *kr = k + (uint64_t)r * E + h * D;
                    const double q0 = qr[d0], q1 = qr[d1], k0 = kr[d0], k1 = kr[d1];
                    qr[d0] = q0 * c - q1 * sn; qr[d1] = q0 * sn + q1 * c;
                    kr[d0] = k0 * c - k1 * sn; kr[d1] = k0 * sn + k1 * c;
                }
            }
            const bool global = w.layer[il].global;
            for (uint32_t r = 0; r < rows; r++) for (uint32_t h = 0; h < H; h++) {
                double sc[rows], mx = -1e300;
                for (uint32_t c = 0; c < rows; c++) {
                    const bool same = global || ((r / GW) / WIN == (c / GW) / WIN && (r % GW) / WIN == (c % GW) / WIN);
                    if (!same) { sc[c] = -1e300; continue; }
                    double dot = 0.0;
                    for (uint32_t i = 0; i < D; i++) dot += q[(uint64_t)r * E + h * D + i] * k[(uint64_t)c * E + h * D + i];
                    sc[c] = dot / sqrt((double)D);
                    if (sc[c] > mx) mx = sc[c];
                }
                double sum = 0.0;
                for (uint32_t c = 0; c < rows; c++) { sc[c] = sc[c] <= -1e299 ? 0.0 : exp(sc[c] - mx); sum += sc[c]; }
                for (uint32_t i = 0; i < D; i++) {
                    double acc = 0.0;
                    for (uint32_t c = 0; c < rows; c++) acc += sc[c] * v[(uint64_t)c * E + h * D + i];
                    att[(uint64_t)r * E + h * D + i] = acc / sum;
                }
            }
            vit_matmul(att, ow[il], ob[il], t, rows, E, E);
            for (uint64_t i = 0; i < (uint64_t)rows * E; i++) x[i] += t[i];
            vit_layernorm(x, ln2w[il], ln2b[il], t, rows, E, eps);
            vit_matmul(t, uw[il], ub[il], f, rows, E, FF);
            for (uint64_t i = 0; i < (uint64_t)rows * FF; i++) f[i] = vit_gelu(f[i]);
            vit_matmul(f, dw[il], db[il], t, rows, FF, E);
            for (uint64_t i = 0; i < (uint64_t)rows * E; i++) x[i] += t[i];
        }
        vit_layernorm(x, post_w, post_b, t, rows, E, eps);
        for (uint32_t o = 0; o < n_out; o++) for (uint32_t c = 0; c < E; c++) for (uint32_t s2 = 0; s2 < M * M; s2++) {
            const uint32_t oy = o / (GW / M), ox = o % (GW / M), ry = s2 / M, rx = s2 % M;
            shuf[(uint64_t)o * ME + c * M * M + s2] = t[(uint64_t)((oy * M + ry) * GW + ox * M + rx) * E + c];
        }
        vit_matmul(shuf, mm0, NULL, p0, n_out, ME, P0);
        for (uint64_t i = 0; i < (uint64_t)n_out * P0; i++) p0[i] = vit_gelu(p0[i]);
        const double *projector_input = p0;
        if (w.mm1_out) {
            vit_matmul(p0, mm1, NULL, p1, n_out, P0, P1);
            for (uint64_t i = 0; i < (uint64_t)n_out * P1; i++) p1[i] = vit_gelu(p1[i]);
            projector_input = p1;
        }
        vit_matmul(projector_input, mm2, pass ? mm2_b : NULL, ref, n_out, P1, OUT);
        check_close(name, got, ref, (uint64_t)n_out * OUT, 2e-3);
    }
    free(patches); free(pos); free(got); free(x); free(t); free(q); free(k); free(v); free(att); free(f); free(pd); free(posd);
    free(shuf); free(p0); free(p1); free(ref);
    free(patch_w); free(pre_w); free(pre_b); free(post_w); free(post_b); free(mm0); free(mm1); free(mm2);
    free(patch_b); free(mm2_b);
    for (uint32_t il = 0; il < L; il++) { free(ln1w[il]); free(ln1b[il]); free(ln2w[il]); free(ln2b[il]); free(qw[il]); free(qb[il]); free(kw[il]); free(kb[il]); free(vw[il]); free(vb[il]); free(ow[il]); free(ob[il]); free(uw[il]); free(ub[il]); free(dw[il]); free(db[il]); }
    g_arena.used = arena_mark;
}

static void test_layer(const char *name, const muse_ref_shape *s, bool sliding, uint32_t expert_type, bool use_mm,
                       const uint32_t *chunks, uint32_t n_chunks, uint32_t cap, double tol) {
    const uint32_t E = s->n_embd, HK = s->n_head_kv, D = s->head_dim, K = s->n_used;
    muse_ref_layer L;
    const uint64_t arena_mark = g_arena.used;
    layer_offsets o = make_layer(s, sliding, expert_type, &L);
    if (g_trace) fprintf(stderr, "    [ok] %s: weights written, arena at %.1f MiB\n", name, (double)g_arena.used / 1048576.0);
    uint32_t n_pos = 0;
    for (uint32_t c = 0; c < n_chunks; c++) n_pos = chunks[2 * c] + chunks[2 * c + 1];
    double *Kr = calloc((uint64_t)n_pos * HK * D, sizeof(double)), *Vr = calloc((uint64_t)n_pos * HK * D, sizeof(double));
    ds4_gpu_tensor *kc = poisoned((uint64_t)HK * cap * D * 2u), *vc = poisoned((uint64_t)HK * cap * D * 2u);
    for (uint32_t c = 0; c < n_chunks; c++) {
        const uint32_t pos0 = chunks[2 * c], T = chunks[2 * c + 1];
        float *x = rand_f32((uint64_t)T * E, 1.0f);
        double *x_d = to_double(x, (uint64_t)T * E), *ref = malloc((uint64_t)T * E * sizeof(double));
        ds4_gpu_tensor *gx = upload_f32(x, (uint64_t)T * E);
        layer_buffers b = alloc_layer_buffers(s, T, cap);
        const double t0 = now_ms();
        gpu_layer_forward(s, &o, sliding, use_mm, pos0, T, cap, gx, kc, vc, &b);
        float *logits = download_f32(b.logits, (uint64_t)T * s->n_expert);
        printf("  %s: chunk %u pos0=%u T=%u took %.2f ms on the GPU%s\n", name, c, pos0, T, now_ms() - t0,
               g_no_batch ? " (no batch)" : "");
        muse_ref_trace tr;
        memset(&tr, 0, sizeof(tr));
        tr.logits_in = logits;
        tr.selected = malloc((uint64_t)T * K * sizeof(int32_t));
        muse_ref_layer_forward(s, &L, pos0, T, x_d, Kr, Vr, ref, &tr);
        free(logits);
        int32_t *sel = malloc((uint64_t)T * K * sizeof(int32_t));
        require_ok(ds4_gpu_tensor_read(b.selected, 0, sel, (uint64_t)T * K * sizeof(int32_t)), "selected read");
        for (uint64_t i = 0; i < (uint64_t)T * K; i++)
            if (sel[i] != tr.selected[i]) {
                fprintf(stderr, "%s: chunk %u selection %llu is %d, the reference %d\n", name, c,
                        (unsigned long long)i, sel[i], tr.selected[i]);
                exit(1);
            }
        float *got = download_f32(b.out, (uint64_t)T * E);
        char what[160];
        snprintf(what, sizeof(what), "%s: chunk %u pos0=%u T=%u", name, c, pos0, T);
        check_close(what, got, ref, (uint64_t)T * E, tol);
        free(x); free(x_d); free(ref); free(tr.selected); free(sel); free(got);
        ds4_gpu_tensor_free(gx); free_layer_buffers(&b);
    }
    ds4_gpu_tensor_free(kc); ds4_gpu_tensor_free(vc);
    free(Kr); free(Vr); free_layer(&L);
    g_arena.used = arena_mark;
}


static uint64_t bench_raw_rows(uint32_t type, uint64_t rows, uint64_t cols) {
    const uint64_t blk = type == 8 ? 34u : 210u, per = type == 8 ? 32u : 256u;
    const uint64_t bytes = rows * (cols / per) * blk;
    const uint64_t off = muse_arena_alloc(&g_arena, bytes);
    uint8_t *w = g_arena.base + off;
    for (uint64_t i = 0; i < bytes; i++) w[i] = (uint8_t)(rand() & 0x7f);
    const uint16_t d = muse_f32_to_f16(0.001f);
    for (uint64_t b = 0; b < bytes / blk; b++) memcpy(w + b * blk + (type == 8 ? 0 : blk - 2), &d, 2);
    return off;
}

static void bench_matvec(const char *name, uint32_t type, uint32_t in, uint32_t out, uint32_t copies, uint32_t reps) {
    const uint64_t per = type == 8 ? 32u : 256u, blk = type == 8 ? 34u : 210u;
    const uint64_t bytes = (uint64_t)out * (in / per) * blk;
    uint64_t *offs = malloc(copies * sizeof(uint64_t));
    for (uint32_t c = 0; c < copies; c++) offs[c] = bench_raw_rows(type, out, in);
    float *xin = rand_f32(in, 1.0f);
    ds4_gpu_tensor *x = upload_f32(xin, in), *y = ds4_gpu_tensor_alloc((uint64_t)out * sizeof(float));
    for (int pass = 0; pass < 2; pass++) {
        const double t0 = now_ms() / 1e3;
        require_ok(ds4_gpu_begin_commands(), "bench batch");
        for (uint32_t r = 0; r < reps; r++)
            for (uint32_t c = 0; c < copies; c++)
                require_ok(ds4_gpu_matmul_quant_tensor(y, g_arena.base, g_arena.size, offs[c], type, in, out, x, 1), "bench matvec");
        require_ok(ds4_gpu_end_commands(), "bench batch end");
        const double dt = now_ms() / 1e3 - t0;
        if (pass == 1) {
            const double n = (double)reps * copies;
            printf("  %-26s %5u x %5u  %7.1f us a call  %6.1f GB/s\n", name, in, out, dt / n * 1e6, bytes * n / dt / 1e9);
        }
    }
    free(offs); free(xin); ds4_gpu_tensor_free(x); ds4_gpu_tensor_free(y);
    g_arena.used = 0;
}

static void run_bench(void) {
    printf("Muse Spark dense one-row matvecs (MUSE_BENCH)\n");
    bench_matvec("q8_0 attention gate", 8, 8192, 8192, 16, 4);
    bench_matvec("q8_0 latent down", 8, 8192, 4096, 24, 4);
    bench_matvec("q8_0 latent up", 8, 4096, 8192, 24, 4);
    bench_matvec("q8_0 k or v", 8, 8192, 1024, 64, 8);
    bench_matvec("q6_K q or output", 14, 8192, 8192, 16, 4);
}

static uint64_t q8_0_rows_random(uint64_t rows, uint64_t cols) {
    const uint64_t blocks = rows * (cols / 32u);
    const uint64_t off = muse_arena_alloc(&g_arena, blocks * 34u);
    uint8_t *w = g_arena.base + off;
    for (uint64_t b = 0; b < blocks; b++) {
        const uint16_t d = muse_f32_to_f16(0.002f + 0.009f * (1.0f + muse_frand()));
        memcpy(w + b * 34u, &d, sizeof(d));
        for (int j = 0; j < 32; j++) w[b * 34u + 2u + j] = (uint8_t)(int8_t)((int)(muse_rand_u32() % 255u) - 127);
    }
    return off;
}

static int kvg_separate(ds4_gpu_tensor *const out[3], const uint64_t off[3], const uint32_t rows[3], uint32_t E,
                        ds4_gpu_tensor *x) {
    for (int i = 0; i < 3; i++)
        if (!ds4_gpu_matmul_quant_tensor(out[i], g_arena.base, g_arena.size, off[i], 8u, E, rows[i], x, 1)) return 0;
    return 1;
}

static int kvg_one(ds4_gpu_tensor *const out[3], const uint64_t off[3], const uint32_t rows[3], uint32_t E,
                   ds4_gpu_tensor *x) {
    const ds4_gpu_q8_0_matvec_item items[3] = {
        { out[0], off[0], E, rows[0], x }, { out[1], off[1], E, rows[1], x }, { out[2], off[2], E, rows[2], x },
    };
    return ds4_gpu_matmul_q8_0_multi_decode_tensor(items, 3, g_arena.base, g_arena.size);
}

static double kvg_time(ds4_gpu_tensor *const out[3], const uint64_t off[3], const uint32_t rows[3], uint32_t E,
                       ds4_gpu_tensor *x, bool one) {
    double us[RESIDUAL_NORM_BATCHES];
    for (int b = -1; b < RESIDUAL_NORM_BATCHES; b++) {
        const double t0 = now_ms();
        require_ok(ds4_gpu_begin_commands(), "timed batch");
        for (int c = 0; c < RESIDUAL_NORM_CALLS; c++)
            require_ok(one ? kvg_one(out, off, rows, E, x) : kvg_separate(out, off, rows, E, x), "timed k, v and gate");
        require_ok(ds4_gpu_end_commands(), "timed batch end");
        if (b >= 0) us[b] = (now_ms() - t0) * 1000.0 / RESIDUAL_NORM_CALLS;
    }
    qsort(us, RESIDUAL_NORM_BATCHES, sizeof(us[0]), compare_double);
    return us[RESIDUAL_NORM_BATCHES / 2];
}

static void test_kvg_one_dispatch(uint32_t E, uint32_t KD, uint32_t QD, uint32_t world, uint32_t rank, bool timed) {
    const uint64_t used = g_arena.used;
    const uint64_t row = (uint64_t)(E / 32u) * 34u;
    const uint64_t k_base = q8_0_rows_random(KD, E), v_base = q8_0_rows_random(KD, E), g_base = q8_0_rows_random(QD, E);
    const uint32_t rows[3] = { KD / world, KD / world, QD / world };
    const uint64_t off[3] = { k_base + (uint64_t)rank * rows[0] * row, v_base + (uint64_t)rank * rows[1] * row,
                              g_base + (uint64_t)rank * rows[2] * row };
    float *xh = rand_f32(E, 1.5f);
    ds4_gpu_tensor *x = upload_f32(xh, E);
    ds4_gpu_tensor *want[3], *got[3];
    for (int i = 0; i < 3; i++) {
        want[i] = poisoned(((uint64_t)rows[i] + RESIDUAL_NORM_GUARD) * sizeof(float));
        got[i] = poisoned(((uint64_t)rows[i] + RESIDUAL_NORM_GUARD) * sizeof(float));
    }
    require_ok(kvg_separate(want, off, rows, E, x), "k, v and gate, one call each");
    require_ok(kvg_one(got, off, rows, E, x), "k, v and gate in one dispatch");
    size_t d = 0;
    bool guards = true;
    for (int i = 0; i < 3; i++) {
        float *w = download_f32(want[i], rows[i] + RESIDUAL_NORM_GUARD), *gv = download_f32(got[i], rows[i] + RESIDUAL_NORM_GUARD);
        d += differing_floats(gv, w, rows[i]);
        guards = guards && guard_kept(gv, rows[i]);
        free(w); free(gv);
    }
    printf("  k, v and gate in one dispatch, %u -> %u, %u, %u (rank %u of %u): ", E, rows[0], rows[1], rows[2], rank, world);
    if (d || !guards) {
        printf("DIFFER (%zu floats%s)\n", d, guards ? "" : ", wrote past the rows");
        exit(1);
    }
    printf("ok  every bit the one-row calls'");
    if (timed) {
        const double three = kvg_time(want, off, rows, E, x, false);
        const double one = kvg_time(got, off, rows, E, x, true);
        printf(", %.2f us against %.2f (%.2fx)", one, three, three / one);
    }
    printf("\n");
    free(xh);
    ds4_gpu_tensor_free(x);
    for (int i = 0; i < 3; i++) { ds4_gpu_tensor_free(want[i]); ds4_gpu_tensor_free(got[i]); }
    g_arena.used = used;
}

enum { QKVG = 4, QKVG_Q8_0 = 8, QKVG_Q6_K = 14, QKVG_FOUR_CALLS = 0, QKVG_Q_THEN_KVG = 1, QKVG_JOINED = 2 };

static uint64_t q6_K_rows_random(uint64_t rows, uint64_t cols) {
    const uint64_t blocks = rows * (cols / 256u);
    const uint64_t off = muse_arena_alloc(&g_arena, blocks * 210u);
    uint8_t *w = g_arena.base + off;
    for (uint64_t b = 0; b < blocks; b++) {
        uint8_t *blk = w + b * 210u;
        for (int j = 0; j < 192; j += 4) {
            const uint32_t bits = muse_rand_u32();
            memcpy(blk + j, &bits, sizeof(bits));
        }
        for (int j = 0; j < 16; j++) blk[192 + j] = (uint8_t)(int8_t)((int)(muse_rand_u32() % 127u) - 63);
        const uint16_t d = muse_f32_to_f16(0.0001f + 0.0001f * (1.0f + muse_frand()));
        memcpy(blk + 208, &d, sizeof(d));
    }
    return off;
}

static int qkvg_call(ds4_gpu_tensor *const out[QKVG], const uint64_t off[QKVG], const uint32_t type[QKVG],
                     const uint32_t rows[QKVG], uint32_t E, ds4_gpu_tensor *x, int arm) {
    if (arm == QKVG_JOINED) {
        const ds4_gpu_matvec_join_item items[QKVG] = {
            { out[0], off[0], type[0], rows[0], NULL }, { out[1], off[1], type[1], rows[1], NULL },
            { out[2], off[2], type[2], rows[2], NULL }, { out[3], off[3], type[3], rows[3], NULL },
        };
        return ds4_gpu_matmul_join_decode_tensor(items, QKVG, g_arena.base, g_arena.size, E, x);
    }
    if (arm == QKVG_Q_THEN_KVG)
        return ds4_gpu_matmul_quant_tensor(out[0], g_arena.base, g_arena.size, off[0], type[0], E, rows[0], x, 1) &&
               kvg_one(out + 1, off + 1, rows + 1, E, x);
    for (int i = 0; i < QKVG; i++)
        if (!ds4_gpu_matmul_quant_tensor(out[i], g_arena.base, g_arena.size, off[i], type[i], E, rows[i], x, 1)) return 0;
    return 1;
}

static double qkvg_time(ds4_gpu_tensor *const out[QKVG], const uint64_t off[QKVG], const uint32_t type[QKVG],
                        const uint32_t rows[QKVG], uint32_t E, ds4_gpu_tensor *x, int arm) {
    double us[RESIDUAL_NORM_BATCHES];
    for (int b = -1; b < RESIDUAL_NORM_BATCHES; b++) {
        const double t0 = now_ms();
        require_ok(ds4_gpu_begin_commands(), "timed batch");
        for (int c = 0; c < RESIDUAL_NORM_CALLS; c++)
            require_ok(qkvg_call(out, off, type, rows, E, x, arm), "timed q, k, v and gate");
        require_ok(ds4_gpu_end_commands(), "timed batch end");
        if (b >= 0) us[b] = (now_ms() - t0) * 1000.0 / RESIDUAL_NORM_CALLS;
    }
    qsort(us, RESIDUAL_NORM_BATCHES, sizeof(us[0]), compare_double);
    return us[RESIDUAL_NORM_BATCHES / 2];
}

static void test_qkvg_one_dispatch(uint32_t q_type, uint32_t E, uint32_t HK, uint32_t q_per_kv, uint32_t D) {
    const uint64_t used = g_arena.used;
    const char *q_name = q_type == QKVG_Q6_K ? "Q6_K" : "Q8_0";
    const uint32_t KD = HK * D, QD = KD * q_per_kv;
    const uint32_t type[QKVG] = { q_type, QKVG_Q8_0, QKVG_Q8_0, QKVG_Q8_0 };
    const uint64_t q8_row = (uint64_t)(E / 32u) * 34u, q_row = q_type == QKVG_Q6_K ? (uint64_t)(E / 256u) * 210u : q8_row;
    const uint64_t q_base = q_type == QKVG_Q6_K ? q6_K_rows_random(QD, E) : q8_0_rows_random(QD, E);
    const uint64_t k_base = q8_0_rows_random(KD, E), v_base = q8_0_rows_random(KD, E), g_base = q8_0_rows_random(QD, E);
    float *xh = rand_f32(E, 1.5f);
    ds4_gpu_tensor *x = upload_f32(xh, E);
    size_t differing = 0, floats = 0;
    uint32_t cuts = 0;
    double joined_us = 0.0, two_us = 0.0, four_us = 0.0;
    for (uint32_t world = 1; world <= HK; world++) {
        uint32_t kv0 = 0;
        for (uint32_t rank = 0; rank < world; rank++) {
            const uint32_t nkv = HK / world + (rank < HK % world ? 1u : 0u), h0 = kv0 * q_per_kv;
            const uint32_t rows[QKVG] = { nkv * q_per_kv * D, nkv * D, nkv * D, nkv * q_per_kv * D };
            const uint64_t off[QKVG] = { q_base + (uint64_t)h0 * D * q_row, k_base + (uint64_t)kv0 * D * q8_row,
                                         v_base + (uint64_t)kv0 * D * q8_row, g_base + (uint64_t)h0 * D * q8_row };
            ds4_gpu_tensor *want[QKVG], *got[QKVG];
            for (int i = 0; i < QKVG; i++) {
                want[i] = poisoned(((uint64_t)rows[i] + RESIDUAL_NORM_GUARD) * sizeof(float));
                got[i] = poisoned(((uint64_t)rows[i] + RESIDUAL_NORM_GUARD) * sizeof(float));
            }
            require_ok(qkvg_call(want, off, type, rows, E, x, QKVG_FOUR_CALLS), "q, k, v and gate, one call each");
            if (!qkvg_call(got, off, type, rows, E, x, QKVG_JOINED)) {
                printf("  FAIL q (%s), k, v and gate in one dispatch, rank %u of %u: the joined dispatch refused %u -> %u, %u, %u, %u\n",
                       q_name, rank, world, E, rows[0], rows[1], rows[2], rows[3]);
                exit(1);
            }
            size_t d = 0;
            bool guards = true;
            for (int i = 0; i < QKVG; i++) {
                float *w = download_f32(want[i], rows[i] + RESIDUAL_NORM_GUARD), *gv = download_f32(got[i], rows[i] + RESIDUAL_NORM_GUARD);
                d += differing_floats(gv, w, rows[i]);
                guards = guards && guard_kept(gv, rows[i]);
                floats += rows[i];
                free(w); free(gv);
            }
            if (d || !guards) {
                printf("  FAIL q (%s), k, v and gate in one dispatch, %u -> %u, %u, %u, %u (rank %u of %u, KV heads %u-%u): %zu floats differ%s\n",
                       q_name, E, rows[0], rows[1], rows[2], rows[3], rank, world, kv0, kv0 + nkv - 1u, d,
                       guards ? "" : ", wrote past the rows");
                exit(1);
            }
            differing += d;
            cuts++;
            if (world == 1u) {
                four_us = qkvg_time(want, off, type, rows, E, x, QKVG_FOUR_CALLS);
                two_us = qkvg_time(want, off, type, rows, E, x, QKVG_Q_THEN_KVG);
                joined_us = qkvg_time(got, off, type, rows, E, x, QKVG_JOINED);
            }
            for (int i = 0; i < QKVG; i++) { ds4_gpu_tensor_free(want[i]); ds4_gpu_tensor_free(got[i]); }
            kv0 += nkv;
        }
    }
    printf("  q (%s), k, v and gate in one dispatch, %u -> %u, %u, %u, %u, every rank of 1 to %u ranks (%u cuts): "
           "ok  %zu of %zu floats differ from the one-row calls'\n", q_name, E, QD, KD, KD, QD, HK, cuts, differing, floats);
    printf("  q (%s), k, v and gate in one dispatch, whole: %.2f us a call against %.2f for q then k, v and gate in one "
           "(%.2fx) and %.2f for four calls (%.2fx)\n", q_name, joined_us, two_us, two_us / joined_us, four_us, four_us / joined_us);
    free(xh);
    ds4_gpu_tensor_free(x);
    g_arena.used = used;
}

static void run_qkvg(void) {
    test_qkvg_one_dispatch(QKVG_Q6_K, 8192, 16, 8, 64);
    test_qkvg_one_dispatch(QKVG_Q8_0, 8192, 16, 8, 64);
}

static double head_rows_time(ds4_gpu_tensor *out, uint64_t off, uint32_t E, uint32_t rows, ds4_gpu_tensor *x) {
    double us[RESIDUAL_NORM_BATCHES];
    for (int b = -1; b < RESIDUAL_NORM_BATCHES; b++) {
        const double t0 = now_ms();
        require_ok(ds4_gpu_begin_commands(), "timed batch");
        for (int c = 0; c < RESIDUAL_NORM_CALLS; c++)
            require_ok(ds4_gpu_matmul_quant_tensor(out, g_arena.base, g_arena.size, off, QKVG_Q6_K, E, rows, x, 1), "timed head rows");
        require_ok(ds4_gpu_end_commands(), "timed batch end");
        if (b >= 0) us[b] = (now_ms() - t0) * 1000.0 / RESIDUAL_NORM_CALLS;
    }
    qsort(us, RESIDUAL_NORM_BATCHES, sizeof(us[0]), compare_double);
    return us[RESIDUAL_NORM_BATCHES / 2];
}

static void test_head_rows_by_rank(uint32_t E, uint32_t V, uint32_t max_world) {
    enum { VOCAB_BLOCK = 32 };
    const uint64_t used = g_arena.used;
    const uint64_t row = (uint64_t)(E / 256u) * 210u, base = q6_K_rows_random(V, E);
    float *xh = rand_f32(E, 1.5f);
    ds4_gpu_tensor *x = upload_f32(xh, E);
    ds4_gpu_tensor *whole = poisoned(((uint64_t)V + RESIDUAL_NORM_GUARD) * sizeof(float));
    require_ok(ds4_gpu_matmul_quant_tensor(whole, g_arena.base, g_arena.size, base, QKVG_Q6_K, E, V, x, 1), "the whole head");
    float *want = download_f32(whole, V);
    size_t floats = 0;
    uint32_t cuts = 0;
    double whole_us = 0.0, half_us = 0.0;
    for (uint32_t world = 2; world <= max_world; world++) {
        const uint32_t share = V / world / VOCAB_BLOCK * VOCAB_BLOCK;
        for (uint32_t rank = 0; rank < world; rank++) {
            const uint32_t v0 = rank * share, nv = rank + 1u == world ? V - v0 : share;
            ds4_gpu_tensor *part = poisoned(((uint64_t)nv + RESIDUAL_NORM_GUARD) * sizeof(float));
            require_ok(ds4_gpu_matmul_quant_tensor(part, g_arena.base, g_arena.size, base + (uint64_t)v0 * row, QKVG_Q6_K, E, nv, x, 1),
                       "a rank's rows of the head");
            float *got = download_f32(part, nv + RESIDUAL_NORM_GUARD);
            const size_t d = differing_floats(got, want + v0, nv);
            const bool guard = guard_kept(got, nv);
            if (d || !guard) {
                printf("  FAIL head rows %u-%u of %u (rank %u of %u), Q6_K %u wide: %zu floats differ from the whole head's%s\n",
                       v0, v0 + nv - 1u, V, rank, world, E, d, guard ? "" : ", wrote past the rows");
                exit(1);
            }
            if (world == 2u && rank == 0u) half_us = head_rows_time(part, base, E, nv, x);
            floats += nv;
            cuts++;
            free(got);
            ds4_gpu_tensor_free(part);
        }
    }
    whole_us = head_rows_time(whole, base, E, V, x);
    printf("  head rows by rank, Q6_K %u -> %u, every rank of 2 to %u ranks on 32-row blocks (%u cuts): "
           "ok  0 of %zu floats differ from the whole head's rows\n", E, V, max_world, cuts, floats);
    printf("  head rows by rank: %.2f us a call for a rank's half against %.2f for the whole head (%.2fx)\n",
           half_us, whole_us, whole_us / half_us);
    free(xh); free(want);
    ds4_gpu_tensor_free(x); ds4_gpu_tensor_free(whole);
    g_arena.used = used;
}

enum { BW_POOL = 64, BW_SLOTS = 8, BW_DIM = 4096, BW_CALLS = 40, BW_REPS = 7, BW_IQ2_TYPE = 16 };

typedef struct {
    void *model;
    uint64_t bytes, off_g, off_u, off_d, expert_bytes;
    ds4_gpu_tensor *x, *mid_in, *mid, *part, *sel[BW_CALLS], *same[BW_CALLS];
} bw_bench;

typedef struct {
    const char *name, *nr, *threads, *probe;
    bool cached;
    const char *arm;
} bw_arm;

static void bw_env(const char *name, const char *value) {
    if (value) setenv(name, value, 1);
    else unsetenv(name);
}

static void bw_set(const bw_arm *a, bool down) {
    bw_env(down ? "DS4_CORE_MOE_IQ2_DOWN_NR" : "DS4_CORE_MOE_IQ2_MID_NR", a ? a->nr : NULL);
    bw_env(down ? "DS4_CORE_MOE_IQ2_MID_NR" : "DS4_CORE_MOE_IQ2_DOWN_NR", NULL);
    bw_env("DS4_CORE_MOE_IQ2_THREADS", a ? a->threads : NULL);
    bw_env("DS4_CORE_MOE_IQ2_PROBE", a ? a->probe : NULL);
    bw_env("DS4_CORE_MOE_IQ2_ARM", a ? a->arm : NULL);
}

static int bw_call(const bw_bench *w, ds4_gpu_tensor *sel, bool down) {
    return down
        ? ds4_gpu_core_moe_mv_down_tensor(w->part, w->mid_in, sel, w->model, w->bytes, w->off_d, BW_IQ2_TYPE, BW_POOL, 1,
                                          BW_SLOTS, BW_DIM, BW_DIM, 0, UINT32_MAX)
        : ds4_gpu_core_moe_mv_mid_tensor(w->mid, w->x, sel, w->model, w->bytes, w->off_g, w->off_u, BW_IQ2_TYPE, BW_POOL,
                                         1, BW_SLOTS, BW_DIM, BW_DIM, 0, 0, UINT32_MAX);
}

static double bw_median(double *t, int n) {
    qsort(t, (size_t)n, sizeof(t[0]), compare_double);
    return t[n / 2];
}

static double bw_time(const bw_bench *w, const bw_arm *a, bool down) {
    double t[BW_REPS];
    bw_set(a, down);
    for (int rep = -3; rep < BW_REPS; rep++) {
        const double t0 = now_ms();
        require_ok(ds4_gpu_begin_commands(), "bench batch");
        for (int c = 0; c < BW_CALLS; c++) require_ok(bw_call(w, a && a->cached ? w->same[c] : w->sel[c], down), a ? a->name : "shipped");
        require_ok(ds4_gpu_end_commands() && ds4_gpu_synchronize(), "bench batch end");
        if (rep >= 0) t[rep] = (now_ms() - t0) * 1000.0 / BW_CALLS;
    }
    bw_set(NULL, down);
    return bw_median(t, BW_REPS);
}

static float *bw_output(const bw_bench *w, const bw_arm *a, bool down) {
    ds4_gpu_tensor *out = down ? w->part : w->mid;
    const uint64_t out_bytes = (uint64_t)BW_SLOTS * BW_DIM * sizeof(float);
    uint8_t *p = malloc(out_bytes);
    memset(p, 0xff, out_bytes);
    require_ok(ds4_gpu_tensor_write(out, 0, p, out_bytes), "bench output poison");
    free(p);
    bw_set(a, down);
    require_ok(bw_call(w, w->sel[0], down) && ds4_gpu_synchronize(), "bench output call");
    bw_set(NULL, down);
    return download_f32(out, (uint64_t)BW_SLOTS * BW_DIM);
}

static void bw_kind(const bw_bench *w, bool down) {
    const char *kind = down ? "down" : "gate/up";
    const char *shipped_nr = down ? "2" : "1";
    const double weights = (double)BW_SLOTS * (down ? 1.0 : 2.0) * (double)w->expert_bytes;
    const bw_arm fixed[] = {
        {"shipped kernel, fresh experts", NULL, NULL, NULL, false, NULL},
        {"shipped kernel, the same eight experts every call", NULL, NULL, NULL, true, NULL},
        {"stub: the weight bytes only", shipped_nr, NULL, "weights", false, NULL},
        {"stub: weights and the activations as the kernel reads them", shipped_nr, NULL, "acts", false, NULL},
        {"stub: weights, activations and the grid and sign gathers", shipped_nr, NULL, "gathers", false, NULL},
        {"stub: the weight bytes only, without the table copy and its barrier", shipped_nr, NULL, "weights_untabled", false, NULL},
        {"stub: the weight bytes only, as aligned uint2 words over the lanes a block needs", shipped_nr, NULL, "weights_words2", false, NULL},
        {"stub: the weight bytes only, as aligned uint4 words over the lanes a block needs", shipped_nr, NULL, "weights_words4", false, NULL},
    };
    for (size_t i = 0; i < sizeof(fixed) / sizeof(fixed[0]); i++) {
        const double us = bw_time(w, i ? &fixed[i] : NULL, down);
        printf("muse routed bw: %s, %s: %.1f us a call, %.0f GB/s of weights\n", kind, fixed[i].name, us,
               weights / us / 1e3);
    }
    float *ref = bw_output(w, NULL, down);
    const bw_arm arms[] = {
        {"the tables read where they live, no copy and no barrier", shipped_nr, NULL, NULL, false, "device_tables"},
        {"a block's bytes as uint2 words a lane, shared by simd_shuffle", shipped_nr, NULL, NULL, false, "words2"},
        {"a block's bytes as uint4 words a lane, shared by simd_shuffle", shipped_nr, NULL, NULL, false, "words4"},
        {"a 1-D grid (row groups x slots on x) against the shipped rows x slots grid", shipped_nr, NULL, NULL, false, "grid1d"},
    };
    for (size_t i = 0; i < sizeof(arms) / sizeof(arms[0]); i++) {
        const double us = bw_time(w, &arms[i], down);
        float *got = bw_output(w, &arms[i], down);
        const size_t d = differing_floats(got, ref, (uint64_t)BW_SLOTS * BW_DIM);
        printf("muse routed bw: %s, %s: %.1f us a call, %.0f GB/s of weights, %s\n", kind, arms[i].name, us,
               weights / us / 1e3, d ? "DIFFERS from the shipped kernel" : "every bit the shipped kernel's");
        free(got);
    }
    if (getenv("MUSE_ROUTED_BW_SWEEP") == NULL) { free(ref); return; }
    static const char *nrs[] = {"1", "2", "4"}, *ths[] = {"128", "256", "512", "1024"};
    for (size_t r = 0; r < 3; r++)
        for (size_t t = 0; t < 4; t++) {
            char name[64];
            snprintf(name, sizeof(name), "%s rows a simdgroup, %s threads", nrs[r], ths[t]);
            const bw_arm a = {name, nrs[r], ths[t], NULL, false, NULL};
            const double us = bw_time(w, &a, down);
            float *got = bw_output(w, &a, down);
            const size_t d = differing_floats(got, ref, (uint64_t)BW_SLOTS * BW_DIM);
            const double act = (double)BW_SLOTS * BW_DIM / atoi(nrs[r]) * BW_DIM * sizeof(float) * (down ? 1.0 : 2.0);
            printf("muse routed bw: %s, %s: %.1f us a call, %.0f GB/s of weights, %.0f MB of activation requests, %s\n",
                   kind, name, us, weights / us / 1e3, act / 1e6,
                   d ? "DIFFERS from the shipped kernel" : "every bit the shipped kernel's");
            free(got);
        }
    free(ref);
}

static void bw_q8_reference(const bw_bench *w, uint64_t bytes) {
    const uint32_t rows = (uint32_t)(bytes / (BW_DIM / 32u * 34u)) / 32u * 32u;
    const uint64_t mb = (uint64_t)rows * (BW_DIM / 32u) * 34u, stride = (mb + 4095u) / 4096u * 4096u;
    const uint64_t fit = w->bytes / stride;
    require_ok(fit >= 2u, "Q8_0 reference fits the pool twice");
    ds4_gpu_tensor *y = ds4_gpu_tensor_alloc((uint64_t)rows * sizeof(float));
    require_ok(y != NULL, "Q8_0 reference output");
    double t[BW_REPS];
    for (int rep = -3; rep < BW_REPS; rep++) {
        const double t0 = now_ms();
        require_ok(ds4_gpu_begin_commands(), "reference batch");
        for (int c = 0; c < BW_CALLS; c++)
            require_ok(ds4_gpu_matmul_quant_tensor(y, w->model, w->bytes, (uint64_t)(c % fit) * stride, 8u, BW_DIM, rows, w->x, 1),
                       "Q8_0 reference");
        require_ok(ds4_gpu_end_commands() && ds4_gpu_synchronize(), "reference batch end");
        if (rep >= 0) t[rep] = (now_ms() - t0) * 1000.0 / BW_CALLS;
    }
    const double us = bw_median(t, BW_REPS);
    printf("muse routed bw: a Q8_0 matvec %u -> %u (%.1f MB), fresh a call (%llu copies in turn): %.1f us, %.0f GB/s of weights\n",
           BW_DIM, rows, (double)mb / 1e6, (unsigned long long)fit, us, (double)mb / us / 1e3);
    ds4_gpu_tensor_free(y);
}

static void run_routed_rows(bw_bench *w);

static void run_routed_bw(void) {
    bw_bench w = {0};
    w.expert_bytes = (uint64_t)BW_DIM * (BW_DIM / 256u) * 66u;
    w.off_g = 0;
    w.off_u = BW_POOL * w.expert_bytes;
    w.off_d = 2u * BW_POOL * w.expert_bytes;
    const uint64_t page = (uint64_t)getpagesize();
    w.bytes = (3u * BW_POOL * w.expert_bytes + page - 1u) / page * page;
    require_ok(posix_memalign(&w.model, page, w.bytes) == 0, "expert pool");
    uint8_t *m = w.model;
    for (uint64_t i = 0; i + 4 <= w.bytes; i += 4) {
        const uint32_t r = muse_rand_u32();
        memcpy(m + i, &r, 4);
    }
    for (uint64_t b = 0; b + 66 <= 3u * BW_POOL * w.expert_bytes; b += 66) {
        const uint16_t d = muse_f32_to_f16(0.002f + 0.0005f * (1.0f + muse_frand()));
        memcpy(m + b, &d, sizeof(d));
    }
    require_ok(ds4_gpu_set_model_map(w.model, w.bytes), "expert pool map");
    float *xh = rand_f32(BW_DIM, 1.0f), *mh = rand_f32((uint64_t)BW_SLOTS * BW_DIM, 1.0f);
    w.x = upload_f32(xh, BW_DIM);
    w.mid_in = upload_f32(mh, (uint64_t)BW_SLOTS * BW_DIM);
    w.mid = ds4_gpu_tensor_alloc((uint64_t)BW_SLOTS * BW_DIM * sizeof(float));
    w.part = ds4_gpu_tensor_alloc((uint64_t)BW_SLOTS * BW_DIM * sizeof(float));
    require_ok(w.mid && w.part, "bench outputs");
    for (int c = 0; c < BW_CALLS; c++) {
        int32_t ids[BW_SLOTS], same[BW_SLOTS];
        for (int s = 0; s < BW_SLOTS; s++) {
            ids[s] = (int32_t)((c * BW_SLOTS + s) % BW_POOL);
            same[s] = s;
        }
        w.sel[c] = ds4_gpu_tensor_alloc(sizeof(ids));
        w.same[c] = ds4_gpu_tensor_alloc(sizeof(same));
        require_ok(w.sel[c] && w.same[c] && ds4_gpu_tensor_write(w.sel[c], 0, ids, sizeof(ids)) &&
                   ds4_gpu_tensor_write(w.same[c], 0, same, sizeof(same)), "bench selections");
    }
    printf("Muse Spark routed experts at decode (MUSE_ROUTED_BW): %u slots of a %u-expert pool, %u x %u IQ2_XXS, "
           "%.2f MB an expert matrix, fresh experts each call (each reused after %u calls)\n", BW_SLOTS, BW_POOL, BW_DIM,
           BW_DIM, (double)w.expert_bytes / 1e6, BW_POOL / BW_SLOTS);
    bw_kind(&w, false);
    bw_kind(&w, true);
    bw_q8_reference(&w, 2u * BW_SLOTS * w.expert_bytes);
    bw_q8_reference(&w, BW_SLOTS * w.expert_bytes);
    if (getenv("MUSE_ROUTED_ROWS")) run_routed_rows(&w);
    for (int c = 0; c < BW_CALLS; c++) { ds4_gpu_tensor_free(w.sel[c]); ds4_gpu_tensor_free(w.same[c]); }
    ds4_gpu_tensor_free(w.x); ds4_gpu_tensor_free(w.mid_in); ds4_gpu_tensor_free(w.mid); ds4_gpu_tensor_free(w.part);
    free(xh); free(mh); free(w.model);
}

static double bw_rows_time(const bw_bench *w, ds4_gpu_tensor *const *sel, uint32_t rows, bool down, const char *nr) {
    double t[BW_REPS];
    bw_env(down ? "DS4_CORE_MOE_IQ2_DOWN_NR" : "DS4_CORE_MOE_IQ2_MID_NR", nr);
    for (int rep = -3; rep < BW_REPS; rep++) {
        const double t0 = now_ms();
        require_ok(ds4_gpu_begin_commands(), "rows batch");
        for (int c = 0; c < BW_CALLS; c++)
            require_ok(down ? ds4_gpu_core_moe_mv_down_tensor(w->part, w->mid_in, sel[c], w->model, w->bytes, w->off_d,
                                                              BW_IQ2_TYPE, BW_POOL, rows, BW_SLOTS, BW_DIM, BW_DIM, 0,
                                                              UINT32_MAX)
                            : ds4_gpu_core_moe_mv_mid_tensor(w->mid, w->x, sel[c], w->model, w->bytes, w->off_g,
                                                             w->off_u, BW_IQ2_TYPE, BW_POOL, rows, BW_SLOTS, BW_DIM,
                                                             BW_DIM, 0, 0, UINT32_MAX),
                       "rows call");
        require_ok(ds4_gpu_end_commands() && ds4_gpu_synchronize(), "rows batch end");
        if (rep >= 0) t[rep] = (now_ms() - t0) * 1000.0 / BW_CALLS;
    }
    bw_env(down ? "DS4_CORE_MOE_IQ2_DOWN_NR" : "DS4_CORE_MOE_IQ2_MID_NR", NULL);
    return bw_median(t, BW_REPS);
}

static ds4_gpu_tensor *bw_upload_ids(const int32_t *ids, uint32_t n) {
    ds4_gpu_tensor *t = ds4_gpu_tensor_alloc((uint64_t)n * sizeof(int32_t));
    require_ok(t && ds4_gpu_tensor_write(t, 0, ids, (uint64_t)n * sizeof(int32_t)), "rows selections");
    return t;
}

static void run_routed_rows(bw_bench *w) {
    enum { RMAX = 8 };
    static const uint32_t rows_at[] = {1, 2, 4, 8};
    static const char *nrs[] = {"1", "2", "4"};
    float *xh = rand_f32((uint64_t)RMAX * BW_DIM, 1.0f), *mh = rand_f32((uint64_t)RMAX * BW_SLOTS * BW_DIM, 1.0f);
    ds4_gpu_tensor *x1 = w->x, *m1 = w->mid_in, *mid1 = w->mid, *part1 = w->part;
    w->x = upload_f32(xh, (uint64_t)RMAX * BW_DIM);
    w->mid_in = upload_f32(mh, (uint64_t)RMAX * BW_SLOTS * BW_DIM);
    w->mid = ds4_gpu_tensor_alloc((uint64_t)RMAX * BW_SLOTS * BW_DIM * sizeof(float));
    w->part = ds4_gpu_tensor_alloc((uint64_t)RMAX * BW_SLOTS * BW_DIM * sizeof(float));
    require_ok(w->mid && w->part, "rows outputs");
    ds4_gpu_tensor *fresh[BW_CALLS], *shared[BW_CALLS];
    for (size_t k = 0; k < sizeof(rows_at) / sizeof(rows_at[0]); k++) {
        const uint32_t rows = rows_at[k];
        for (int c = 0; c < BW_CALLS; c++) {
            int32_t ids[RMAX * BW_SLOTS], same[RMAX * BW_SLOTS];
            for (uint32_t r = 0; r < rows; r++)
                for (int s = 0; s < BW_SLOTS; s++) {
                    ids[r * BW_SLOTS + s] = (int32_t)(((uint32_t)c * rows * BW_SLOTS + r * BW_SLOTS + (uint32_t)s) % BW_POOL);
                    same[r * BW_SLOTS + s] = (int32_t)(((uint32_t)c * BW_SLOTS + (uint32_t)s) % BW_POOL);
                }
            fresh[c] = bw_upload_ids(ids, rows * BW_SLOTS);
            shared[c] = bw_upload_ids(same, rows * BW_SLOTS);
        }
        for (int down = 0; down < 2; down++)
            for (size_t n = 0; n < 3; n++) {
                const double us_fresh = bw_rows_time(w, fresh, rows, down, nrs[n]);
                const double us_shared = bw_rows_time(w, shared, rows, down, nrs[n]);
                printf("muse routed rows: %s, %u rows, %s rows a simdgroup: %.1f us a call with each row's own eight "
                       "experts, %.1f us when every row picks the same eight\n", down ? "down" : "gate/up", rows,
                       nrs[n], us_fresh, us_shared);
            }
        for (int c = 0; c < BW_CALLS; c++) { ds4_gpu_tensor_free(fresh[c]); ds4_gpu_tensor_free(shared[c]); }
    }
    ds4_gpu_tensor_free(w->x); ds4_gpu_tensor_free(w->mid_in); ds4_gpu_tensor_free(w->mid); ds4_gpu_tensor_free(w->part);
    w->x = x1; w->mid_in = m1; w->mid = mid1; w->part = part1;
    free(xh); free(mh);
}

static void test_dflash_attn_out_fast(uint32_t D, uint32_t rows, uint32_t block_pos, uint32_t ctx_lo, uint32_t n_ctx) {
    const uint32_t H = 128, HK = 16, cap = 2048, window = 2048;
    const uint32_t n_keys = n_ctx + rows;
    const uint64_t qn = (uint64_t)rows * H * D, kvn = (uint64_t)rows * HK * D, ringn = (uint64_t)cap * HK * D;
    float *qh = rand_f32(qn, 1.0f), *bkh = rand_f32(kvn, 1.0f), *bvh = rand_f32(kvn, 1.0f);
    float *rkh = rand_f32(ringn, 1.0f), *rvh = rand_f32(ringn, 1.0f);
    ds4_gpu_tensor *q = upload_f32(qh, qn), *bk = upload_f32(bkh, kvn), *bv = upload_f32(bvh, kvn);
    ds4_gpu_tensor *rk = upload_f32(rkh, ringn), *rv = upload_f32(rvh, ringn);
    ds4_gpu_tensor *scores = poisoned((uint64_t)rows * H * n_keys * sizeof(float));
    ds4_gpu_tensor *o0 = poisoned(qn * sizeof(float)), *o1 = poisoned(qn * sizeof(float));
    setenv("DS4_DFLASH_ATTN_OUT_FAST", "0", 1);
    require_ok(ds4_gpu_dflash_attention_tensor(o0, scores, q, bk, bv, rk, rv, rows, H, HK, D, cap, block_pos, ctx_lo, n_ctx, window),
               "dflash attention reference");
    unsetenv("DS4_DFLASH_ATTN_OUT_FAST");
    require_ok(ds4_gpu_dflash_attention_tensor(o1, scores, q, bk, bv, rk, rv, rows, H, HK, D, cap, block_pos, ctx_lo, n_ctx, window),
               "dflash attention fast");
    float *g0 = download_f32(o0, qn), *g1 = download_f32(o1, qn);
    const size_t diff = differing_floats(g1, g0, qn);
    printf("  dflash attn out fast, D=%u rows=%u pos=%u ctx=%u: %s", D, rows, block_pos, n_ctx,
           diff == 0 ? "ok  bit-exact" : "DIFFER");
    if (diff) {
        printf(" (%zu of %llu floats)\n", diff, (unsigned long long)qn);
        exit(1);
    }
    if (D == 64 && rows == 8 && n_ctx == 2048) {
        double ms0 = 0.0, ms1 = 0.0;
        for (int pass = 0; pass < 2; pass++) {
            if (pass == 0) setenv("DS4_DFLASH_ATTN_OUT_FAST", "0", 1);
            else unsetenv("DS4_DFLASH_ATTN_OUT_FAST");
            require_ok(ds4_gpu_dflash_attention_tensor(o1, scores, q, bk, bv, rk, rv, rows, H, HK, D, cap, block_pos, ctx_lo, n_ctx, window) &&
                       ds4_gpu_synchronize(), "dflash attn warmup");
            const double t0 = now_ms();
            require_ok(ds4_gpu_begin_commands(), "dflash attn begin");
            for (int c = 0; c < 10; c++)
                require_ok(ds4_gpu_dflash_attention_tensor(o1, scores, q, bk, bv, rk, rv, rows, H, HK, D, cap, block_pos, ctx_lo, n_ctx, window),
                           "dflash attn bench");
            require_ok(ds4_gpu_end_commands() && ds4_gpu_synchronize(), "dflash attn end");
            if (pass == 0) ms0 = (now_ms() - t0) / 10.0;
            else ms1 = (now_ms() - t0) / 10.0;
        }
        printf(", %.3f ms against %.3f ms (%.2fx)", ms1, ms0, ms0 / ms1);
    }
    printf("\n");
    free(qh); free(bkh); free(bvh); free(rkh); free(rvh); free(g0); free(g1);
    ds4_gpu_tensor_free(q); ds4_gpu_tensor_free(bk); ds4_gpu_tensor_free(bv);
    ds4_gpu_tensor_free(rk); ds4_gpu_tensor_free(rv); ds4_gpu_tensor_free(scores);
    ds4_gpu_tensor_free(o0); ds4_gpu_tensor_free(o1);
}

static void test_dflash_topk_fast(uint32_t n, uint32_t rows, uint32_t k, int mode) {
    float *xh = rand_f32((uint64_t)rows * n, 10.0f);
    if (mode == 1) {
        for (uint32_t r = 0; r < rows; r++)
            for (uint32_t j = 0; j < n; j += 701u) xh[(uint64_t)r * n + j] = 12.5f;
    } else if (mode == 2) {
        for (uint32_t r = 0; r < rows; r++) {
            for (uint32_t j = 0; j < n; j++) xh[(uint64_t)r * n + j] = (j % 3u == 0u) ? NAN : -INFINITY;
            if (r == 0) xh[1234] = -5.0f;
        }
    }
    ds4_gpu_tensor *x = upload_f32(xh, (uint64_t)rows * n);
    ds4_gpu_tensor *v0 = poisoned((uint64_t)rows * k * sizeof(float)), *v1 = poisoned((uint64_t)rows * k * sizeof(float));
    ds4_gpu_tensor *i0 = poisoned((uint64_t)rows * k * sizeof(int32_t)), *i1 = poisoned((uint64_t)rows * k * sizeof(int32_t));
    setenv("DS4_DFLASH_TOPK_FAST", "0", 1);
    require_ok(ds4_gpu_dflash_topk_tensor(v0, i0, x, n, rows, k), "dflash topk reference");
    unsetenv("DS4_DFLASH_TOPK_FAST");
    require_ok(ds4_gpu_dflash_topk_tensor(v1, i1, x, n, rows, k), "dflash topk fast");
    float *gv0 = download_f32(v0, (uint64_t)rows * k), *gv1 = download_f32(v1, (uint64_t)rows * k);
    int32_t *gi0 = malloc((uint64_t)rows * k * sizeof(int32_t)), *gi1 = malloc((uint64_t)rows * k * sizeof(int32_t));
    require_ok(ds4_gpu_tensor_read(i0, 0, gi0, (uint64_t)rows * k * sizeof(int32_t)) &&
               ds4_gpu_tensor_read(i1, 0, gi1, (uint64_t)rows * k * sizeof(int32_t)), "dflash topk readback");
    const size_t dv = differing_floats(gv1, gv0, (uint64_t)rows * k);
    size_t di = 0;
    for (uint64_t i = 0; i < (uint64_t)rows * k; i++) di += gi0[i] != gi1[i];
    printf("  dflash topk fast, n=%u rows=%u k=%u%s: %s", n, rows, k,
           mode == 1 ? " (ties)" : mode == 2 ? " (nan/-inf)" : "",
           dv == 0 && di == 0 ? "ok  bit-exact" : "DIFFER");
    if (dv || di) {
        printf(" (vals %zu, ids %zu)\n", dv, di);
        exit(1);
    }
    if (n == 202048 && rows == 7 && mode == 0) {
        double ms0 = 0.0, ms1 = 0.0;
        for (int pass = 0; pass < 2; pass++) {
            if (pass == 0) setenv("DS4_DFLASH_TOPK_FAST", "0", 1);
            else unsetenv("DS4_DFLASH_TOPK_FAST");
            require_ok(ds4_gpu_dflash_topk_tensor(v1, i1, x, n, rows, k) && ds4_gpu_synchronize(), "dflash topk warmup");
            const double t0 = now_ms();
            require_ok(ds4_gpu_begin_commands(), "dflash topk begin");
            for (int c = 0; c < 10; c++)
                require_ok(ds4_gpu_dflash_topk_tensor(v1, i1, x, n, rows, k), "dflash topk bench");
            require_ok(ds4_gpu_end_commands() && ds4_gpu_synchronize(), "dflash topk end");
            if (pass == 0) ms0 = (now_ms() - t0) / 10.0;
            else ms1 = (now_ms() - t0) / 10.0;
        }
        printf(", %.3f ms against %.3f ms (%.2fx)", ms1, ms0, ms0 / ms1);
    }
    printf("\n");
    free(xh); free(gv0); free(gv1); free(gi0); free(gi1);
    ds4_gpu_tensor_free(x); ds4_gpu_tensor_free(v0); ds4_gpu_tensor_free(v1);
    ds4_gpu_tensor_free(i0); ds4_gpu_tensor_free(i1);
}

static void test_muse_qk_norm_rope_kv(uint32_t H, uint32_t HK, uint32_t T, uint32_t pos0,
                                      uint32_t cap, bool sliding, bool want_kn) {
    const uint32_t D = 64u, QD = H * D, KD = HK * D;
    double *qn_d = NULL, *kn_d = NULL;
    const uint64_t q_norm_off = muse_arena_f32(&g_arena, D, &qn_d, 4.5f, 6.5f);
    const uint64_t k_norm_off = muse_arena_f32(&g_arena, D, &kn_d, 0.8f, 1.2f);
    float *qh = rand_f32((uint64_t)T * QD, 1.2f);
    float *kh = rand_f32((uint64_t)T * KD, 1.2f);
    float *vh = rand_f32((uint64_t)T * KD, 1.2f);
    ds4_gpu_tensor *q = upload_f32(qh, (uint64_t)T * QD);
    ds4_gpu_tensor *k = upload_f32(kh, (uint64_t)T * KD);
    ds4_gpu_tensor *v = upload_f32(vh, (uint64_t)T * KD);
    const uint64_t kv_bytes = (uint64_t)HK * cap * D * sizeof(uint16_t);
    ds4_gpu_tensor *qn0 = poisoned((uint64_t)T * QD * sizeof(float));
    ds4_gpu_tensor *kn0 = poisoned((uint64_t)T * KD * sizeof(float));
    ds4_gpu_tensor *kc0 = poisoned(kv_bytes), *vc0 = poisoned(kv_bytes);
    ds4_gpu_tensor *qn1 = poisoned((uint64_t)T * QD * sizeof(float));
    ds4_gpu_tensor *kn1 = want_kn ? poisoned((uint64_t)T * KD * sizeof(float)) : NULL;
    ds4_gpu_tensor *kc1 = poisoned(kv_bytes), *vc1 = poisoned(kv_bytes);

    require_ok(ds4_gpu_begin_commands(), "muse qk ref begin");
    require_ok(ds4_gpu_rms_norm_weight_rows_tensor(qn0, q, g_arena.base, g_arena.size, q_norm_off, D, T * H, 1e-5f),
               "muse qk ref q norm");
    require_ok(ds4_gpu_rms_norm_weight_rows_tensor(kn0, k, g_arena.base, g_arena.size, k_norm_off, D, T * HK, 1e-5f),
               "muse qk ref k norm");
    if (sliding) {
        require_ok(ds4_gpu_rope_tail_tensor(qn0, T, H, D, D, pos0, 262144, false, 500000.0f,
                                            1.0f, 0.0f, 1.0f, 32.0f, 1.0f), "muse qk ref q rope");
        require_ok(ds4_gpu_rope_tail_tensor(kn0, T, HK, D, D, pos0, 262144, false, 500000.0f,
                                            1.0f, 0.0f, 1.0f, 32.0f, 1.0f), "muse qk ref k rope");
    }
    require_ok(ds4_gpu_core_kv_store_tensor(kc0, vc0, kn0, v, T, HK, D, cap, pos0, sliding), "muse qk ref kv store");
    require_ok(ds4_gpu_end_commands(), "muse qk ref end");

    require_ok(ds4_gpu_begin_commands(), "muse qk fused begin");
    require_ok(ds4_gpu_muse_qk_norm_rope_kv_tensor(qn1, kn1, kc1, vc1, q, k, v,
                                                   g_arena.base, g_arena.size, q_norm_off, k_norm_off,
                                                   T, H, HK, D, cap, pos0, sliding ? 1 : 0, 1e-5f, 500000.0f),
               "muse qk fused");
    require_ok(ds4_gpu_end_commands(), "muse qk fused end");

    float *gqn0 = download_f32(qn0, (uint64_t)T * QD), *gqn1 = download_f32(qn1, (uint64_t)T * QD);
    double *gqn0_d = to_double(gqn0, (uint64_t)T * QD);
    char what_q[128];
    snprintf(what_q, sizeof(what_q), "muse fused qk_norm_rope_kv qn %s H=%u/%u T=%u pos0=%u",
             sliding ? "sliding" : "global", H, HK, T, pos0);
    check_close(what_q, gqn1, gqn0_d, (uint64_t)T * QD, 1e-5);
    free(gqn0_d);
    if (want_kn) {
        float *gkn0 = download_f32(kn0, (uint64_t)T * KD), *gkn1 = download_f32(kn1, (uint64_t)T * KD);
        double *gkn0_d = to_double(gkn0, (uint64_t)T * KD);
        char what_k[128];
        snprintf(what_k, sizeof(what_k), "muse fused qk_norm_rope_kv kn %s H=%u/%u T=%u pos0=%u",
                 sliding ? "sliding" : "global", H, HK, T, pos0);
        check_close(what_k, gkn1, gkn0_d, (uint64_t)T * KD, 1e-5);
        free(gkn0_d); free(gkn0); free(gkn1);
    }
    uint16_t *gkc0 = malloc(kv_bytes), *gkc1 = malloc(kv_bytes);
    uint16_t *gvc0 = malloc(kv_bytes), *gvc1 = malloc(kv_bytes);
    require_ok(gkc0 && gkc1 && gvc0 && gvc1 &&
               ds4_gpu_tensor_read(kc0, 0, gkc0, kv_bytes) && ds4_gpu_tensor_read(kc1, 0, gkc1, kv_bytes) &&
               ds4_gpu_tensor_read(vc0, 0, gvc0, kv_bytes) && ds4_gpu_tensor_read(vc1, 0, gvc1, kv_bytes),
               "muse qk kv readback");
    const bool vc_same = memcmp(gvc0, gvc1, kv_bytes) == 0;
    bool kc_ok = true;
    uint8_t *written = calloc(cap, 1);
    require_ok(written != NULL, "muse qk written alloc");
    for (uint32_t t = 0; t < T; t++) {
        const uint32_t slot = sliding ? ((pos0 + t) % cap) : (pos0 + t);
        written[slot] = 1u;
    }
    for (uint32_t kh_i = 0; kh_i < HK && kc_ok; kh_i++) {
        for (uint32_t sl = 0; sl < cap && kc_ok; sl++) {
            const size_t base = ((size_t)kh_i * cap + sl) * D;
            if (!written[sl]) {
                if (memcmp(gkc0 + base, gkc1 + base, D * sizeof(uint16_t)) != 0) kc_ok = false;
            } else {
                for (uint32_t d = 0; d < D; d++) {
                    const float a = muse_f16_to_f32(gkc0[base + d]);
                    const float b = muse_f16_to_f32(gkc1[base + d]);
                    if (!isfinite(b) || fabsf(a - b) > 2e-3f * (1.0f + fabsf(a))) { kc_ok = false; break; }
                }
            }
        }
    }
    free(written);
    if (T > 1u && kc_ok && vc_same) {
        ds4_gpu_tensor *qn_one = poisoned((uint64_t)T * QD * sizeof(float));
        ds4_gpu_tensor *kc_one = poisoned(kv_bytes), *vc_one = poisoned(kv_bytes);
        for (uint32_t t = 0; t < T; t++) {
            ds4_gpu_tensor *qt = ds4_gpu_tensor_view(q, (uint64_t)t * QD * sizeof(float), (uint64_t)QD * sizeof(float));
            ds4_gpu_tensor *kt = ds4_gpu_tensor_view(k, (uint64_t)t * KD * sizeof(float), (uint64_t)KD * sizeof(float));
            ds4_gpu_tensor *vt = ds4_gpu_tensor_view(v, (uint64_t)t * KD * sizeof(float), (uint64_t)KD * sizeof(float));
            ds4_gpu_tensor *qnt = ds4_gpu_tensor_view(qn_one, (uint64_t)t * QD * sizeof(float), (uint64_t)QD * sizeof(float));
            require_ok(qt && kt && vt && qnt &&
                       ds4_gpu_muse_qk_norm_rope_kv_tensor(qnt, NULL, kc_one, vc_one, qt, kt, vt,
                                                           g_arena.base, g_arena.size, q_norm_off, k_norm_off,
                                                           1u, H, HK, D, cap, pos0 + t, sliding ? 1 : 0, 1e-5f, 500000.0f),
                       "muse qk T=1 step");
            ds4_gpu_tensor_free(qt); ds4_gpu_tensor_free(kt); ds4_gpu_tensor_free(vt); ds4_gpu_tensor_free(qnt);
        }
        float *gqn_one = download_f32(qn_one, (uint64_t)T * QD);
        uint16_t *gkc_one = malloc(kv_bytes), *gvc_one = malloc(kv_bytes);
        require_ok(gkc_one && gvc_one &&
                   ds4_gpu_tensor_read(kc_one, 0, gkc_one, kv_bytes) &&
                   ds4_gpu_tensor_read(vc_one, 0, gvc_one, kv_bytes), "muse qk T=1 kv read");
        if (differing_floats(gqn1, gqn_one, (uint64_t)T * QD) != 0 ||
            memcmp(gkc1, gkc_one, kv_bytes) != 0 || memcmp(gvc1, gvc_one, kv_bytes) != 0)
            kc_ok = false;
        free(gqn_one); free(gkc_one); free(gvc_one);
        ds4_gpu_tensor_free(qn_one); ds4_gpu_tensor_free(kc_one); ds4_gpu_tensor_free(vc_one);
    }
    printf("  muse fused qk_norm_rope_kv kv %s H=%u/%u T=%u pos0=%u kn=%d: %s\n",
           sliding ? "sliding" : "global", H, HK, T, pos0, (int)want_kn,
           (kc_ok && vc_same) ? "ok  vc+T1 bit-exact, kc<=1ulp" : "DIFFER");
    if (!kc_ok || !vc_same) exit(1);

    free(qn_d); free(kn_d); free(qh); free(kh); free(vh);
    free(gqn0); free(gqn1); free(gkc0); free(gkc1); free(gvc0); free(gvc1);
    ds4_gpu_tensor_free(q); ds4_gpu_tensor_free(k); ds4_gpu_tensor_free(v);
    ds4_gpu_tensor_free(qn0); ds4_gpu_tensor_free(kn0); ds4_gpu_tensor_free(kc0); ds4_gpu_tensor_free(vc0);
    ds4_gpu_tensor_free(qn1); if (kn1) ds4_gpu_tensor_free(kn1);
    ds4_gpu_tensor_free(kc1); ds4_gpu_tensor_free(vc1);
}

static void test_muse_attn_decode_nax_gate(uint32_t H, uint32_t HK, uint32_t pos0, uint32_t T,
                                           uint32_t cap, uint32_t swa, bool sliding) {
    const uint32_t D = 64u, QD = H * D, KD = HK * D;
    const uint32_t n_pos = pos0 + T;
    const uint32_t n_keys = sliding && n_pos > cap ? cap : n_pos;
    if (!ds4_gpu_muse_attn_decode_nax_ok(T, pos0, n_keys, cap, swa, sliding ? 1 : 0, H, HK, D))
        return;
    float *qh = rand_f32((uint64_t)T * QD, 1.0f);
    float *gh = rand_f32((uint64_t)T * QD, 2.0f);
    float *kh = rand_f32((uint64_t)n_pos * KD, 1.0f);
    float *vh = rand_f32((uint64_t)n_pos * KD, 1.0f);
    ds4_gpu_tensor *kc = poisoned((uint64_t)HK * cap * D * sizeof(uint16_t));
    ds4_gpu_tensor *vc = poisoned((uint64_t)HK * cap * D * sizeof(uint16_t));
    {
        for (uint32_t off = 0u; off < n_pos; ) {
            const uint32_t step = n_pos - off > cap ? cap : n_pos - off;
            ds4_gpu_tensor *gk = upload_f32(kh + (size_t)off * KD, (uint64_t)step * KD);
            ds4_gpu_tensor *gv = upload_f32(vh + (size_t)off * KD, (uint64_t)step * KD);
            require_ok(ds4_gpu_core_kv_store_tensor(kc, vc, gk, gv, step, HK, D, cap, off, sliding), "nax gate kv store");
            ds4_gpu_tensor_free(gk); ds4_gpu_tensor_free(gv);
            off += step;
        }
    }
    ds4_gpu_tensor *gq = upload_f32(qh, (uint64_t)T * QD);
    ds4_gpu_tensor *gg = upload_f32(gh, (uint64_t)T * QD);
    ds4_gpu_tensor *ref_out = poisoned((uint64_t)T * QD * sizeof(float));
    ds4_gpu_tensor *got_out = poisoned((uint64_t)T * QD * sizeof(float));
    ds4_gpu_tensor *one_out = poisoned((uint64_t)T * QD * sizeof(float));
    ds4_gpu_tensor *part = ds4_gpu_tensor_alloc(ds4_gpu_muse_attn_part_bytes(16u, H, 64u));
    require_ok(part != NULL, "nax gate part alloc");
    ds4_gpu_tensor *mask = NULL;
    if (sliding) {
        mask = poisoned((uint64_t)T * n_keys * sizeof(uint16_t));
        require_ok(ds4_gpu_core_window_mask_tensor(mask, T, cap, swa, pos0, n_keys), "nax gate window mask");
    }
    require_ok(ds4_gpu_core_attention_tensor(ref_out, gq, kc, vc, mask, T, pos0, n_keys, cap, H, HK, D) &&
               ds4_gpu_core_rms_norm_gate_rows_tensor(ref_out, gg, T * H, D, 1e-5f),
               "nax gate core reference");
    require_ok(ds4_gpu_muse_attn_decode_nax_gate_tensor(got_out, gq, gg, kc, vc, part,
                                                        T, pos0, n_keys, cap, swa, sliding ? 1 : 0,
                                                        H, HK, D, 1e-5f),
               "nax gate multi-token");
    for (uint32_t t = 0; t < T; t++) {
        const uint32_t p1 = pos0 + t;
        const uint32_t nk1 = sliding && p1 + 1u > cap ? cap : p1 + 1u;
        ds4_gpu_tensor *q1 = ds4_gpu_tensor_view(gq, (uint64_t)t * QD * sizeof(float), (uint64_t)QD * sizeof(float));
        ds4_gpu_tensor *g1 = ds4_gpu_tensor_view(gg, (uint64_t)t * QD * sizeof(float), (uint64_t)QD * sizeof(float));
        ds4_gpu_tensor *o1 = ds4_gpu_tensor_view(one_out, (uint64_t)t * QD * sizeof(float), (uint64_t)QD * sizeof(float));
        require_ok(q1 && g1 && o1 &&
                   ds4_gpu_muse_attn_decode_nax_gate_tensor(o1, q1, g1, kc, vc, part,
                                                            1u, p1, nk1, cap, swa, sliding ? 1 : 0,
                                                            H, HK, D, 1e-5f),
                   "nax gate single-token");
        ds4_gpu_tensor_free(q1); ds4_gpu_tensor_free(g1); ds4_gpu_tensor_free(o1);
    }
    float *ref_f = download_f32(ref_out, (uint64_t)T * QD);
    float *got_f = download_f32(got_out, (uint64_t)T * QD);
    float *one_f = download_f32(one_out, (uint64_t)T * QD);
    double *ref_d = to_double(ref_f, (uint64_t)T * QD);
    char what[160];
    snprintf(what, sizeof(what), "muse decode nax+gate %s H=%u/%u pos0=%u T=%u cap=%u",
             sliding ? "sliding" : "global", H, HK, pos0, T, cap);
    check_close(what, got_f, ref_d, (uint64_t)T * QD, 1.5e-2);
    const size_t diff1 = differing_floats(got_f, one_f, (uint64_t)T * QD);
    if (diff1 != 0) {
        fprintf(stderr, "FAIL %s: %zu of %llu floats differed from T=1 decode\n",
                what, diff1, (unsigned long long)T * QD);
        exit(1);
    }
    printf("  %-62s ok  bit-exact vs T=1\n", what);

    free(qh); free(gh); free(kh); free(vh); free(ref_f); free(got_f); free(one_f); free(ref_d);
    ds4_gpu_tensor_free(kc); ds4_gpu_tensor_free(vc); ds4_gpu_tensor_free(gq); ds4_gpu_tensor_free(gg);
    ds4_gpu_tensor_free(ref_out); ds4_gpu_tensor_free(got_out); ds4_gpu_tensor_free(one_out);
    ds4_gpu_tensor_free(part);
    if (mask) ds4_gpu_tensor_free(mask);
}

static void test_decode_attn_nax_bench(void) {
    if (!ds4_gpu_core_attention_decode_causal_ok(8, 16375, 128, 16, 64)) return;
    const uint32_t H = 128, HK = 16, D = 64, cap = 16384, pos0 = 16375;
    const uint32_t rows_set[] = {1, 4, 8};
    const uint64_t kv_bytes = (uint64_t)HK * cap * D * sizeof(uint16_t);
    ds4_gpu_tensor *kc = ds4_gpu_tensor_alloc(kv_bytes), *vc = ds4_gpu_tensor_alloc(kv_bytes);
    require_ok(kc && vc, "decode attn bench cache");
    uint16_t *zero_kv = calloc((uint64_t)HK * cap * D, sizeof(uint16_t));
    require_ok(zero_kv && ds4_gpu_tensor_write(kc, 0, zero_kv, kv_bytes) &&
               ds4_gpu_tensor_write(vc, 0, zero_kv, kv_bytes), "decode attn bench init");
    free(zero_kv);
    float *qh = rand_f32((uint64_t)8 * H * D, 1.0f);
    ds4_gpu_tensor *q = upload_f32(qh, (uint64_t)8 * H * D);
    ds4_gpu_tensor *o = poisoned((uint64_t)8 * H * D * sizeof(float));
    ds4_gpu_tensor *mask = ds4_gpu_tensor_alloc((uint64_t)8 * cap * sizeof(uint16_t));
    require_ok(mask != NULL, "decode attn bench mask");
    for (size_t k = 0; k < sizeof(rows_set) / sizeof(rows_set[0]); k++) {
        const uint32_t T = rows_set[k], n_keys = pos0 + T;
        require_ok(ds4_gpu_core_window_mask_tensor(mask, T, cap, cap, pos0, n_keys), "decode attn bench mask fill");
        double ms0 = 0.0, ms1 = 0.0;
        for (int pass = 0; pass < 2; pass++) {
            if (pass == 0) setenv("DS4_CORE_ATTN_DECODE_NAX", "0", 1);
            else unsetenv("DS4_CORE_ATTN_DECODE_NAX");
            const ds4_gpu_tensor *m = pass == 0 ? mask : NULL;
            require_ok(ds4_gpu_core_attention_decode_rows_tensor(o, q, kc, vc, m, T, pos0, n_keys, cap, H, HK, D) &&
                       ds4_gpu_synchronize(), "decode attn bench warmup");
            const double t0 = now_ms();
            require_ok(ds4_gpu_begin_commands(), "decode attn bench begin");
            for (int c = 0; c < 8; c++)
                require_ok(ds4_gpu_core_attention_decode_rows_tensor(o, q, kc, vc, m, T, pos0, n_keys, cap, H, HK, D),
                           "decode attn bench call");
            require_ok(ds4_gpu_end_commands() && ds4_gpu_synchronize(), "decode attn bench end");
            if (pass == 0) ms0 = (now_ms() - t0) / 8.0;
            else ms1 = (now_ms() - t0) / 8.0;
        }
        printf("  decode attn nax, cap=%u T=%u: %.3f ms against %.3f ms (%.2fx)\n", cap, T, ms1, ms0, ms0 / ms1);
    }
    unsetenv("DS4_CORE_ATTN_DECODE_NAX");
    free(qh);
    ds4_gpu_tensor_free(kc); ds4_gpu_tensor_free(vc); ds4_gpu_tensor_free(q);
    ds4_gpu_tensor_free(o); ds4_gpu_tensor_free(mask);
}

static void require_0ulp_bytes(const char *what, const void *got, const void *ref, size_t bytes) {
    if (memcmp(got, ref, bytes) == 0) return;
    fflush(stdout);
    const uint32_t *g32 = (const uint32_t *)got;
    const uint32_t *r32 = (const uint32_t *)ref;
    const size_t words = bytes / sizeof(uint32_t);
    for (size_t i = 0; i < words; i++) {
        if (g32[i] != r32[i]) {
            float gf = 0.0f, rf = 0.0f;
            memcpy(&gf, &g32[i], sizeof(float));
            memcpy(&rf, &r32[i], sizeof(float));
            fprintf(stderr, "FAIL 0-ULP %s at word %zu/%zu: got 0x%08x (%.8g) vs ref 0x%08x (%.8g)\n",
                    what, i, words, g32[i], gf, r32[i], rf);
            exit(1);
        }
    }
    fprintf(stderr, "FAIL 0-ULP %s: byte mismatch\n", what);
    exit(1);
}

static void test_muse_w10_router_pre_norm_exact(uint32_t T, uint32_t NE, uint32_t K, uint32_t LAT,
                                                bool force_ties, bool with_pre_norm) {
    const uint64_t mark = g_arena.used;
    double *bias_d = NULL, *pn_d = NULL;
    const uint64_t bias_off = muse_arena_f32(&g_arena, NE, &bias_d, -0.25f, 0.25f);
    const uint64_t pn_off = muse_arena_f32(&g_arena, LAT, &pn_d, 0.5f, 1.5f);
    float *rh = rand_f32((uint64_t)T * NE, 3.0f);
    float *ldh = rand_f32((uint64_t)T * LAT, 1.5f);
    if (force_ties && NE >= 12u) {
        float *bp = (float *)(g_arena.base + bias_off);
        for (uint32_t t = 0; t < T; t++) {
            for (uint32_t e = 0; e < 12u; e++) {
                bp[e] = 0.125f;
                rh[(uint64_t)t * NE + e] = 1.75f;
            }
        }
    }
    const uint64_t guard = 16u;
    ds4_gpu_tensor *gr = upload_f32(rh, (uint64_t)T * NE);
    ds4_gpu_tensor *gld = upload_f32(ldh, (uint64_t)T * LAT);
    ds4_gpu_tensor *ref_sel = poisoned(((uint64_t)T * K + guard) * sizeof(int32_t));
    ds4_gpu_tensor *ref_w = poisoned(((uint64_t)T * K + guard) * sizeof(float));
    ds4_gpu_tensor *ref_l = poisoned(((uint64_t)T * LAT + guard) * sizeof(float));
    ds4_gpu_tensor *got_sel = poisoned(((uint64_t)T * K + guard) * sizeof(int32_t));
    ds4_gpu_tensor *got_w = poisoned(((uint64_t)T * K + guard) * sizeof(float));
    ds4_gpu_tensor *got_l = poisoned(((uint64_t)T * LAT + guard) * sizeof(float));
    const float floor_v = 6.103515625e-5f, eps = 1e-5f;

    require_ok(ds4_gpu_core_moe_router_sigmoid_topk_tensor(ref_sel, ref_w, gr, g_arena.base, g_arena.size,
                                                           bias_off, T, NE, K, floor_v),
               "w10 router core ref");
    if (with_pre_norm)
        require_ok(ds4_gpu_rms_norm_weight_rows_tensor(ref_l, gld, g_arena.base, g_arena.size,
                                                       pn_off, LAT, T, eps),
                   "w10 pre_norm core ref");
    require_ok(ds4_gpu_synchronize(), "w10 router ref sync");

    for (int mode = 1; mode >= 0; mode--) {
        setenv("DS4_MUSE_W10", mode ? "1" : "0", 1);
        require_ok(ds4_gpu_muse_router_pre_norm_tensor(got_sel, got_w, with_pre_norm ? got_l : NULL,
                                                       gr, with_pre_norm ? gld : NULL,
                                                       g_arena.base, g_arena.size, bias_off, pn_off,
                                                       T, NE, K, LAT, floor_v, eps) &&
                   ds4_gpu_synchronize(),
                   "w10 router_pre_norm run");
        int32_t *rs = malloc(((uint64_t)T * K + guard) * sizeof(int32_t));
        int32_t *gs = malloc(((uint64_t)T * K + guard) * sizeof(int32_t));
        require_ok(ds4_gpu_tensor_read(ref_sel, 0, rs, ((uint64_t)T * K + guard) * sizeof(int32_t)) &&
                   ds4_gpu_tensor_read(got_sel, 0, gs, ((uint64_t)T * K + guard) * sizeof(int32_t)),
                   "w10 router sel read");
        float *rw = download_f32(ref_w, (uint64_t)T * K + guard);
        float *gw = download_f32(got_w, (uint64_t)T * K + guard);
        char label[160];
        snprintf(label, sizeof(label), "w10=%d router_pre_norm T=%u NE=%u K=%u LAT=%u ties=%d pre=%d",
                 mode, T, NE, K, LAT, (int)force_ties, (int)with_pre_norm);
        require_0ulp_bytes(label, gs, rs, ((uint64_t)T * K + guard) * sizeof(int32_t));
        require_0ulp_bytes(label, gw, rw, ((uint64_t)T * K + guard) * sizeof(float));
        if (with_pre_norm) {
            float *rl = download_f32(ref_l, (uint64_t)T * LAT + guard);
            float *gl = download_f32(got_l, (uint64_t)T * LAT + guard);
            require_0ulp_bytes(label, gl, rl, ((uint64_t)T * LAT + guard) * sizeof(float));
            free(rl); free(gl);
        }
        free(rs); free(gs); free(rw); free(gw);
    }
    unsetenv("DS4_MUSE_W10");
    printf("  %-62s ok  0-ULP (W10=1 & W10=0)\n",
           force_ties ? "w10 router+pre_norm tie-break" : "w10 router+pre_norm");
    free(bias_d); free(pn_d); free(rh); free(ldh);
    ds4_gpu_tensor_free(gr); ds4_gpu_tensor_free(gld);
    ds4_gpu_tensor_free(ref_sel); ds4_gpu_tensor_free(ref_w); ds4_gpu_tensor_free(ref_l);
    ds4_gpu_tensor_free(got_sel); ds4_gpu_tensor_free(got_w); ds4_gpu_tensor_free(got_l);
    g_arena.used = mark;
}

static void test_muse_w10_reduce_norm_exact(uint32_t T, uint32_t K, uint32_t stride, uint32_t dim,
                                            bool masked, bool partial_i64) {
    const uint64_t mark = g_arena.used;
    double *norm_d = NULL;
    const uint64_t norm_off = muse_arena_f32(&g_arena, dim, &norm_d, 0.4f, 1.6f);
    const uint64_t part_n = (uint64_t)T * stride * dim;
    float *ph = rand_f32(part_n, 1.8f);
    float *wh = rand_f32((uint64_t)T * K, 0.5f);
    for (uint64_t i = 0; i < (uint64_t)T * K; i++) wh[i] = fabsf(wh[i]) + 0.01f;
    int32_t *sh = malloc((uint64_t)T * K * sizeof(int32_t));
    for (uint64_t i = 0; i < (uint64_t)T * K; i++)
        sh[i] = (masked && ((i * 7u + 3u) % 3u == 0u)) ? -1 : (int32_t)(i % 256u);

    const uint64_t elem_b = partial_i64 ? sizeof(int64_t) : sizeof(float);
    const uint64_t out_b = ((uint64_t)T * dim + 16u) * elem_b;
    ds4_gpu_tensor *gp = upload_f32(ph, part_n);
    ds4_gpu_tensor *gw = upload_f32(wh, (uint64_t)T * K);
    ds4_gpu_tensor *gs = ds4_gpu_tensor_alloc((uint64_t)T * K * sizeof(int32_t));
    ds4_gpu_tensor *gsc = poisoned((uint64_t)T * K * sizeof(float));
    require_ok(gs && ds4_gpu_tensor_write(gs, 0, sh, (uint64_t)T * K * sizeof(int32_t)), "w10 reduce sel upload");
    ds4_gpu_tensor *ref_o = poisoned(out_b);
    ds4_gpu_tensor *got_o = poisoned(out_b);

    require_ok(ds4_gpu_core_moe_reduce_norm_tensor(ref_o, gp, gw, masked ? gs : NULL, partial_i64 ? 1 : 0,
                                                   g_arena.base, g_arena.size, norm_off,
                                                   T, K, stride, dim, 1e-8f) &&
               ds4_gpu_synchronize(), "w10 reduce core ref");
    void *ref_h = malloc(out_b), *got_h = malloc(out_b);
    require_ok(ds4_gpu_tensor_read(ref_o, 0, ref_h, out_b), "w10 reduce ref read");

    for (int mode = 1; mode >= 0; mode--) {
        setenv("DS4_MUSE_W10", mode ? "1" : "0", 1);
        require_ok(ds4_gpu_muse_moe_reduce_norm_tensor(got_o, gsc, gp, gw, masked ? gs : NULL,
                                                       partial_i64 ? 1 : 0, g_arena.base, g_arena.size,
                                                       norm_off, T, K, stride, dim, 1e-8f) &&
                   ds4_gpu_synchronize() &&
                   ds4_gpu_tensor_read(got_o, 0, got_h, out_b),
                   "w10 reduce run");
        char label[160];
        snprintf(label, sizeof(label), "w10=%d reduce_norm T=%u K=%u/%u dim=%u masked=%d i64=%d",
                 mode, T, K, stride, dim, (int)masked, (int)partial_i64);
        require_0ulp_bytes(label, got_h, ref_h, out_b);
    }
    unsetenv("DS4_MUSE_W10");
    char summary[128];
    snprintf(summary, sizeof(summary), "w10 reduce_norm T=%u dim=%u mask=%d i64=%d",
             T, dim, (int)masked, (int)partial_i64);
    printf("  %-62s ok  0-ULP (W10=1 & W10=0)\n", summary);

    free(norm_d); free(ph); free(wh); free(sh); free(ref_h); free(got_h);
    ds4_gpu_tensor_free(gp); ds4_gpu_tensor_free(gw); ds4_gpu_tensor_free(gs); ds4_gpu_tensor_free(gsc);
    ds4_gpu_tensor_free(ref_o); ds4_gpu_tensor_free(got_o);
    g_arena.used = mark;
}

static void test_muse_w10_residual_norm_exact(uint32_t n, uint32_t rows, bool with_scale) {
    const uint64_t mark = g_arena.used;
    double *alpha_d = NULL, *beta_d = NULL, *scale_d = NULL, *nw_d = NULL;
    const uint64_t alpha_off = muse_arena_f32(&g_arena, n, &alpha_d, 0.3f, 0.95f);
    const uint64_t beta_off = muse_arena_f32(&g_arena, n, &beta_d, 0.2f, 0.9f);
    const uint64_t scale_off = with_scale ? muse_arena_f32(&g_arena, n, &scale_d, 0.5f, 1.8f) : UINT64_MAX;
    const uint64_t nw_off = muse_arena_f32(&g_arena, n, &nw_d, 0.4f, 1.6f);
    const uint64_t cnt = (uint64_t)n * rows;
    const uint64_t out_cnt = cnt + 16u;
    float *sh = rand_f32(cnt, 2.0f), *bh = rand_f32(cnt, 0.8f);
    ds4_gpu_tensor *gs = upload_f32(sh, cnt), *gb = upload_f32(bh, cnt);
    ds4_gpu_tensor *ref_o = poisoned(out_cnt * sizeof(float)), *ref_no = poisoned(out_cnt * sizeof(float));
    ds4_gpu_tensor *got_o = poisoned(out_cnt * sizeof(float)), *got_no = poisoned(out_cnt * sizeof(float));

    require_ok(ds4_gpu_core_rms_norm_residual_norm_tensor(ref_o, ref_no, gs, gb, g_arena.base, g_arena.size,
                                                          scale_off, alpha_off, beta_off, nw_off,
                                                          n, rows, 1e-8f, 1e-5f) &&
               ds4_gpu_synchronize(), "w10 residual_norm core ref");
    float *ro = download_f32(ref_o, out_cnt), *rno = download_f32(ref_no, out_cnt);

    for (int mode = 1; mode >= 0; mode--) {
        setenv("DS4_MUSE_W10", mode ? "1" : "0", 1);
        require_ok(ds4_gpu_muse_rms_norm_residual_norm_tensor(got_o, got_no, gs, gb, g_arena.base, g_arena.size,
                                                              scale_off, alpha_off, beta_off, nw_off,
                                                              n, rows, 1e-8f, 1e-5f) &&
                   ds4_gpu_synchronize(), "w10 residual_norm run");
        float *go = download_f32(got_o, out_cnt), *gno = download_f32(got_no, out_cnt);
        char label[160];
        snprintf(label, sizeof(label), "w10=%d residual_norm n=%u rows=%u scale=%d",
                 mode, n, rows, (int)with_scale);
        require_0ulp_bytes(label, go, ro, out_cnt * sizeof(float));
        require_0ulp_bytes(label, gno, rno, out_cnt * sizeof(float));
        free(go); free(gno);
    }
    unsetenv("DS4_MUSE_W10");
    char summary[128];
    snprintf(summary, sizeof(summary), "w10 residual_norm n=%u rows=%u scale=%d", n, rows, (int)with_scale);
    printf("  %-62s ok  0-ULP (W10=1 & W10=0)\n", summary);

    free(alpha_d); free(beta_d); free(scale_d); free(nw_d); free(sh); free(bh); free(ro); free(rno);
    ds4_gpu_tensor_free(gs); ds4_gpu_tensor_free(gb);
    ds4_gpu_tensor_free(ref_o); ds4_gpu_tensor_free(ref_no);
    ds4_gpu_tensor_free(got_o); ds4_gpu_tensor_free(got_no);
    g_arena.used = mark;
}

static void test_muse_w10_qk_prep_exact(uint32_t H, uint32_t HK, uint32_t T, uint32_t pos0, uint32_t cap,
                                        bool sliding, bool write_kn) {
    const uint64_t mark = g_arena.used;
    const uint32_t D = 64u, QD = H * D, KD = HK * D;
    double *qnw_d = NULL, *knw_d = NULL;
    const uint64_t qnw_off = muse_arena_f32(&g_arena, D, &qnw_d, 0.5f, 1.5f);
    const uint64_t knw_off = muse_arena_f32(&g_arena, D, &knw_d, 0.5f, 1.5f);
    float *qh = rand_f32((uint64_t)T * QD, 1.4f);
    float *kh = rand_f32((uint64_t)T * KD, 1.4f);
    float *vh = rand_f32((uint64_t)T * KD, 1.4f);
    const uint64_t cache_b = (uint64_t)HK * cap * D * sizeof(uint16_t);
    ds4_gpu_tensor *gq = upload_f32(qh, (uint64_t)T * QD);
    ds4_gpu_tensor *gk = upload_f32(kh, (uint64_t)T * KD);
    ds4_gpu_tensor *gv = upload_f32(vh, (uint64_t)T * KD);
    ds4_gpu_tensor *rqn = poisoned((uint64_t)T * QD * sizeof(float));
    ds4_gpu_tensor *rkn = poisoned((uint64_t)T * KD * sizeof(float));
    ds4_gpu_tensor *rkc = poisoned(cache_b), *rvc = poisoned(cache_b);
    ds4_gpu_tensor *gqn = poisoned((uint64_t)T * QD * sizeof(float));
    ds4_gpu_tensor *gkn = poisoned((uint64_t)T * KD * sizeof(float));
    ds4_gpu_tensor *gkc = poisoned(cache_b), *gvc = poisoned(cache_b);

    setenv("DS4_MUSE_W10", "0", 1);
    require_ok(ds4_gpu_muse_qk_norm_rope_kv_tensor(rqn, write_kn ? rkn : NULL, rkc, rvc, gq, gk, gv,
                                                   g_arena.base, g_arena.size, qnw_off, knw_off,
                                                   T, H, HK, D, cap, pos0, sliding ? 1 : 0, 1e-5f, 500000.0f) &&
               ds4_gpu_synchronize(), "w10=0 qk_prep ref");
    setenv("DS4_MUSE_W10", "1", 1);
    require_ok(ds4_gpu_muse_qk_norm_rope_kv_tensor(gqn, write_kn ? gkn : NULL, gkc, gvc, gq, gk, gv,
                                                   g_arena.base, g_arena.size, qnw_off, knw_off,
                                                   T, H, HK, D, cap, pos0, sliding ? 1 : 0, 1e-5f, 500000.0f) &&
               ds4_gpu_synchronize(), "w10=1 qk_prep got");
    unsetenv("DS4_MUSE_W10");

    float *rqn_h = download_f32(rqn, (uint64_t)T * QD), *gqn_h = download_f32(gqn, (uint64_t)T * QD);
    void *rkc_h = malloc(cache_b), *gkc_h = malloc(cache_b);
    void *rvc_h = malloc(cache_b), *gvc_h = malloc(cache_b);
    require_ok(ds4_gpu_tensor_read(rkc, 0, rkc_h, cache_b) && ds4_gpu_tensor_read(gkc, 0, gkc_h, cache_b) &&
               ds4_gpu_tensor_read(rvc, 0, rvc_h, cache_b) && ds4_gpu_tensor_read(gvc, 0, gvc_h, cache_b),
               "w10 qk_prep cache read");
    char label[160];
    snprintf(label, sizeof(label), "w10 qk_norm_rope_kv T=%u pos0=%u cap=%u slide=%d kn=%d",
             T, pos0, cap, (int)sliding, (int)write_kn);
    require_0ulp_bytes(label, gqn_h, rqn_h, (uint64_t)T * QD * sizeof(float));
    require_0ulp_bytes(label, gkc_h, rkc_h, cache_b);
    require_0ulp_bytes(label, gvc_h, rvc_h, cache_b);
    if (write_kn) {
        float *rkn_h = download_f32(rkn, (uint64_t)T * KD), *gkn_h = download_f32(gkn, (uint64_t)T * KD);
        require_0ulp_bytes(label, gkn_h, rkn_h, (uint64_t)T * KD * sizeof(float));
        free(rkn_h); free(gkn_h);
    }
    printf("  %-62s ok  0-ULP (W10=1 vs W10=0)\n", label);

    free(qnw_d); free(knw_d); free(qh); free(kh); free(vh);
    free(rqn_h); free(gqn_h); free(rkc_h); free(gkc_h); free(rvc_h); free(gvc_h);
    ds4_gpu_tensor_free(gq); ds4_gpu_tensor_free(gk); ds4_gpu_tensor_free(gv);
    ds4_gpu_tensor_free(rqn); ds4_gpu_tensor_free(rkn); ds4_gpu_tensor_free(rkc); ds4_gpu_tensor_free(rvc);
    ds4_gpu_tensor_free(gqn); ds4_gpu_tensor_free(gkn); ds4_gpu_tensor_free(gkc); ds4_gpu_tensor_free(gvc);
    g_arena.used = mark;
}

static double muse_w10_peak_bw_gbs(char *brand_out, size_t cap) {
    char brand[128] = {0};
    size_t len = sizeof(brand) - 1;
    if (sysctlbyname("machdep.cpu.brand_string", brand, &len, NULL, 0) != 0)
        snprintf(brand, sizeof(brand), "Apple Silicon");
    if (brand_out && cap > 0) snprintf(brand_out, cap, "%s", brand);
    if (strstr(brand, "Ultra") != NULL) return 1228.8;
    return 614.4;
}

static void test_muse_w10_roofline_bench(void) {
    const uint64_t mark = g_arena.used;
    char dev[128] = {0};
    const double peak_bw = muse_w10_peak_bw_gbs(dev, sizeof(dev));
    const uint32_t E = 8192u, LAT = 4096u, NE = 256u, K = 8u, H = 128u, HK = 16u, D = 64u;
    const uint32_t QD = H * D, KD = HK * D;
    const uint32_t NLAYERS = 62u;

    uint64_t bias_off[62], pre_off[62], post_off[62], a1_off[62], b1_off[62], fn_off[62];
    uint64_t ps_off[62], a2_off[62], b2_off[62], an_off[62];
    for (uint32_t l = 0; l < NLAYERS; l++) {
        double *tmp = NULL;
        bias_off[l] = muse_arena_f32(&g_arena, NE, &tmp, -0.2f, 0.2f); free(tmp);
        pre_off[l] = muse_arena_f32(&g_arena, LAT, &tmp, 0.5f, 1.5f); free(tmp);
        post_off[l] = muse_arena_f32(&g_arena, LAT, &tmp, 0.5f, 1.5f); free(tmp);
        a1_off[l] = muse_arena_f32(&g_arena, E, &tmp, 0.5f, 1.0f); free(tmp);
        b1_off[l] = muse_arena_f32(&g_arena, E, &tmp, 0.2f, 0.8f); free(tmp);
        fn_off[l] = muse_arena_f32(&g_arena, E, &tmp, 0.5f, 1.5f); free(tmp);
        ps_off[l] = muse_arena_f32(&g_arena, E, &tmp, 0.5f, 1.5f); free(tmp);
        a2_off[l] = muse_arena_f32(&g_arena, E, &tmp, 0.5f, 1.0f); free(tmp);
        b2_off[l] = muse_arena_f32(&g_arena, E, &tmp, 0.2f, 0.8f); free(tmp);
        an_off[l] = muse_arena_f32(&g_arena, E, &tmp, 0.5f, 1.5f); free(tmp);
    }

    enum { RING_SLOTS = 32 };
    const uint32_t max_t = 8u;
    ds4_gpu_tensor *r_part[RING_SLOTS], *r_st[RING_SLOTS], *r_br[RING_SLOTS];
    ds4_gpu_tensor *r_out[RING_SLOTS], *r_no[RING_SLOTS], *r_ld[RING_SLOTS], *r_l[RING_SLOTS];
    ds4_gpu_tensor *r_rout[RING_SLOTS], *r_sel[RING_SLOTS], *r_w[RING_SLOTS], *r_m[RING_SLOTS];
    ds4_gpu_tensor *r_sc = ds4_gpu_tensor_alloc((uint64_t)max_t * K * sizeof(float));
    require_ok(r_sc != NULL, "w10 bench scale alloc");
    float *seed_part = rand_f32((uint64_t)max_t * K * LAT, 1.0f);
    float *seed_e = rand_f32((uint64_t)max_t * E, 1.0f);
    float *seed_lat = rand_f32((uint64_t)max_t * LAT, 1.0f);
    float *seed_rout = rand_f32((uint64_t)max_t * NE, 1.0f);
    for (int s = 0; s < RING_SLOTS; s++) {
        r_part[s] = upload_f32(seed_part, (uint64_t)max_t * K * LAT);
        r_st[s] = upload_f32(seed_e, (uint64_t)max_t * E);
        r_br[s] = upload_f32(seed_e, (uint64_t)max_t * E);
        r_out[s] = upload_f32(seed_e, (uint64_t)max_t * E);
        r_no[s] = upload_f32(seed_e, (uint64_t)max_t * E);
        r_ld[s] = upload_f32(seed_lat, (uint64_t)max_t * LAT);
        r_l[s] = upload_f32(seed_lat, (uint64_t)max_t * LAT);
        r_rout[s] = upload_f32(seed_rout, (uint64_t)max_t * NE);
        r_sel[s] = poisoned((uint64_t)max_t * K * sizeof(int32_t));
        r_w[s] = upload_f32(seed_rout, (uint64_t)max_t * K);
        r_m[s] = upload_f32(seed_lat, (uint64_t)max_t * LAT);
    }
    free(seed_part); free(seed_e); free(seed_lat); free(seed_rout);

    const double warm_start = now_ms();
    while (now_ms() - warm_start < 180.0) {
        require_ok(ds4_gpu_begin_commands(), "w10 dvfs warmup begin");
        for (uint32_t l = 0; l < NLAYERS; l++) {
            const int s = (int)(l % RING_SLOTS);
            require_ok(ds4_gpu_muse_rms_norm_residual_norm_tensor(
                           r_out[s], r_no[s], r_st[s], r_br[s], g_arena.base, g_arena.size,
                           ps_off[l], a2_off[l], b2_off[l], an_off[l], E, max_t, 1e-8f, 1e-5f) &&
                       ds4_gpu_muse_router_pre_norm_tensor(
                           r_sel[s], r_w[s], r_l[s], r_rout[s], r_ld[s], g_arena.base, g_arena.size,
                           bias_off[l], pre_off[l], max_t, NE, K, LAT, 6.103515625e-5f, 1e-5f) &&
                       ds4_gpu_muse_moe_reduce_norm_tensor(
                           r_m[s], r_sc, r_part[s], r_w[s], NULL, 0, g_arena.base, g_arena.size,
                           post_off[l], max_t, K, K, LAT, 1e-8f),
                       "w10 dvfs warmup step");
        }
        require_ok(ds4_gpu_end_commands() && ds4_gpu_synchronize(), "w10 dvfs warmup end");
    }

    const uint32_t t_cases[2] = { 1u, 8u };
    for (int tc = 0; tc < 2; tc++) {
        const uint32_t T = t_cases[tc];
        const int reps = 12;
        double ms_mode[2] = { 0.0, 0.0 };
        const double per_layer_bytes =
            (double)((uint64_t)T * E * 4u * 2u + (uint64_t)E * 3u +
                     (uint64_t)T * E * 4u * 2u + (uint64_t)E * 4u +
                     (uint64_t)T * (NE + 2u * K + 2u * LAT) + NE + LAT +
                     (uint64_t)T * (K * LAT + K + LAT) + LAT) * (double)sizeof(float);
        const double step_bytes = per_layer_bytes * (double)NLAYERS;
        for (int mode = 0; mode <= 1; mode++) {
            setenv("DS4_MUSE_W10", mode ? "1" : "0", 1);
            require_ok(ds4_gpu_begin_commands(), "w10 step warm begin");
            for (uint32_t l = 0; l < NLAYERS; l++) {
                const int s = (int)(l % RING_SLOTS);
                require_ok(ds4_gpu_muse_rms_norm_residual_norm_tensor(
                               r_out[s], r_no[s], r_st[s], r_br[s], g_arena.base, g_arena.size,
                               UINT64_MAX, a1_off[l], b1_off[l], fn_off[l], E, T, 1e-8f, 1e-5f) &&
                           ds4_gpu_muse_router_pre_norm_tensor(
                               r_sel[s], r_w[s], r_l[s], r_rout[s], r_ld[s], g_arena.base, g_arena.size,
                               bias_off[l], pre_off[l], T, NE, K, LAT, 6.103515625e-5f, 1e-5f) &&
                           ds4_gpu_muse_moe_reduce_norm_tensor(
                               r_m[s], r_sc, r_part[s], r_w[s], NULL, 0, g_arena.base, g_arena.size,
                               post_off[l], T, K, K, LAT, 1e-8f) &&
                           ds4_gpu_muse_rms_norm_residual_norm_tensor(
                               r_out[s], r_no[s], r_st[s], r_br[s], g_arena.base, g_arena.size,
                               ps_off[l], a2_off[l], b2_off[l], an_off[l], E, T, 1e-8f, 1e-5f),
                           "w10 step warm");
            }
            require_ok(ds4_gpu_end_commands() && ds4_gpu_synchronize(), "w10 step warm end");

            const double t0 = now_ms();
            for (int r = 0; r < reps; r++) {
                require_ok(ds4_gpu_begin_commands(), "w10 step timed begin");
                for (uint32_t l = 0; l < NLAYERS; l++) {
                    const int s = (int)((l + (uint32_t)r * 5u) % RING_SLOTS);
                    require_ok(ds4_gpu_muse_rms_norm_residual_norm_tensor(
                                   r_out[s], r_no[s], r_st[s], r_br[s], g_arena.base, g_arena.size,
                                   UINT64_MAX, a1_off[l], b1_off[l], fn_off[l], E, T, 1e-8f, 1e-5f) &&
                               ds4_gpu_muse_router_pre_norm_tensor(
                                   r_sel[s], r_w[s], r_l[s], r_rout[s], r_ld[s], g_arena.base, g_arena.size,
                                   bias_off[l], pre_off[l], T, NE, K, LAT, 6.103515625e-5f, 1e-5f) &&
                               ds4_gpu_muse_moe_reduce_norm_tensor(
                                   r_m[s], r_sc, r_part[s], r_w[s], NULL, 0, g_arena.base, g_arena.size,
                                   post_off[l], T, K, K, LAT, 1e-8f) &&
                               ds4_gpu_muse_rms_norm_residual_norm_tensor(
                                   r_out[s], r_no[s], r_st[s], r_br[s], g_arena.base, g_arena.size,
                                   ps_off[l], a2_off[l], b2_off[l], an_off[l], E, T, 1e-8f, 1e-5f),
                               "w10 step timed");
                }
                require_ok(ds4_gpu_end_commands() && ds4_gpu_synchronize(), "w10 step timed end");
            }
            ms_mode[mode] = (now_ms() - t0) / (double)reps;
        }
        const double gbs0 = (step_bytes / 1e9) / (ms_mode[0] / 1e3);
        const double gbs1 = (step_bytes / 1e9) / (ms_mode[1] / 1e3);
        printf("  [PhaseA %s] 62L glue (router+pre_norm+reduce_norm+2x resid_norm) T=%u:\n"
               "    W10=0: %.3f ms/step  (%6.1f GB/s, %5.1f%% of %.1f GB/s)\n"
               "    W10=1: %.3f ms/step  (%6.1f GB/s, %5.1f%% of %.1f GB/s)  saved %.3f ms/step (%.2fx)\n",
               dev[0] ? dev : "GPU", T,
               ms_mode[0], gbs0, 100.0 * gbs0 / peak_bw, peak_bw,
               ms_mode[1], gbs1, 100.0 * gbs1 / peak_bw, peak_bw,
               ms_mode[0] - ms_mode[1], ms_mode[0] / ms_mode[1]);
    }
    for (int s = 0; s < RING_SLOTS; s++) {
        ds4_gpu_tensor_free(r_part[s]); ds4_gpu_tensor_free(r_st[s]); ds4_gpu_tensor_free(r_br[s]);
        ds4_gpu_tensor_free(r_out[s]); ds4_gpu_tensor_free(r_no[s]); ds4_gpu_tensor_free(r_ld[s]);
        ds4_gpu_tensor_free(r_l[s]); ds4_gpu_tensor_free(r_rout[s]); ds4_gpu_tensor_free(r_sel[s]);
        ds4_gpu_tensor_free(r_w[s]); ds4_gpu_tensor_free(r_m[s]);
    }
    ds4_gpu_tensor_free(r_sc);

    {
        const uint32_t PT = 512u, PCAP = 2048u;
        enum { PSLOTS = 4 };
        double *qnw_d = NULL, *knw_d = NULL;
        const uint64_t qnw_off = muse_arena_f32(&g_arena, D, &qnw_d, 0.5f, 1.5f); free(qnw_d);
        const uint64_t knw_off = muse_arena_f32(&g_arena, D, &knw_d, 0.5f, 1.5f); free(knw_d);
        ds4_gpu_tensor *pst[PSLOTS], *pbr[PSLOTS], *pout[PSLOTS], *pno[PSLOTS];
        ds4_gpu_tensor *pq[PSLOTS], *pk[PSLOTS], *pv[PSLOTS], *pqn[PSLOTS], *pkc[PSLOTS], *pvc[PSLOTS];
        float *se = rand_f32((uint64_t)PT * E, 1.0f);
        float *sq = rand_f32((uint64_t)PT * QD, 1.0f);
        float *sk = rand_f32((uint64_t)PT * KD, 1.0f);
        for (int s = 0; s < PSLOTS; s++) {
            pst[s] = upload_f32(se, (uint64_t)PT * E);
            pbr[s] = upload_f32(se, (uint64_t)PT * E);
            pout[s] = upload_f32(se, (uint64_t)PT * E);
            pno[s] = upload_f32(se, (uint64_t)PT * E);
            pq[s] = upload_f32(sq, (uint64_t)PT * QD);
            pk[s] = upload_f32(sk, (uint64_t)PT * KD);
            pv[s] = upload_f32(sk, (uint64_t)PT * KD);
            pqn[s] = upload_f32(sq, (uint64_t)PT * QD);
            pkc[s] = poisoned((uint64_t)HK * PCAP * D * sizeof(uint16_t));
            pvc[s] = poisoned((uint64_t)HK * PCAP * D * sizeof(uint16_t));
        }
        free(se); free(sq); free(sk);

        double p_ms[2] = { 0.0, 0.0 };
        const int p_calls = 16;
        const double p_bytes_one =
            (double)((uint64_t)PT * E * 4u + E * 4u) * sizeof(float) +
            (double)((uint64_t)PT * (2u * QD + 2u * KD) + 2u * D) * sizeof(float) +
            (double)((uint64_t)PT * 2u * KD) * sizeof(uint16_t);
        for (int mode = 0; mode <= 1; mode++) {
            setenv("DS4_MUSE_W10", mode ? "1" : "0", 1);
            require_ok(ds4_gpu_begin_commands(), "w10 prefill glue warm");
            for (int c = 0; c < 4; c++) {
                const int s = c % PSLOTS;
                require_ok(ds4_gpu_muse_rms_norm_residual_norm_tensor(
                               pout[s], pno[s], pst[s], pbr[s], g_arena.base, g_arena.size,
                               ps_off[c], a2_off[c], b2_off[c], an_off[c], E, PT, 1e-8f, 1e-5f) &&
                           ds4_gpu_muse_qk_norm_rope_kv_tensor(
                               pqn[s], NULL, pkc[s], pvc[s], pq[s], pk[s], pv[s],
                               g_arena.base, g_arena.size, qnw_off, knw_off,
                               PT, H, HK, D, PCAP, 0u, 1, 1e-5f, 500000.0f),
                           "w10 prefill glue warm call");
            }
            require_ok(ds4_gpu_end_commands() && ds4_gpu_synchronize(), "w10 prefill glue warm end");

            const double t0 = now_ms();
            require_ok(ds4_gpu_begin_commands(), "w10 prefill glue timed begin");
            for (int c = 0; c < p_calls; c++) {
                const int s = c % PSLOTS;
                require_ok(ds4_gpu_muse_rms_norm_residual_norm_tensor(
                               pout[s], pno[s], pst[s], pbr[s], g_arena.base, g_arena.size,
                               ps_off[c], a2_off[c], b2_off[c], an_off[c], E, PT, 1e-8f, 1e-5f) &&
                           ds4_gpu_muse_qk_norm_rope_kv_tensor(
                               pqn[s], NULL, pkc[s], pvc[s], pq[s], pk[s], pv[s],
                               g_arena.base, g_arena.size, qnw_off, knw_off,
                               PT, H, HK, D, PCAP, 0u, 1, 1e-5f, 500000.0f),
                           "w10 prefill glue timed call");
            }
            require_ok(ds4_gpu_end_commands() && ds4_gpu_synchronize(), "w10 prefill glue timed end");
            p_ms[mode] = (now_ms() - t0) / (double)p_calls;
        }
        const double pgbs0 = (p_bytes_one / 1e9) / (p_ms[0] / 1e3);
        const double pgbs1 = (p_bytes_one / 1e9) / (p_ms[1] / 1e3);
        printf("  [PhaseA %s] Prefill resid_norm + qk_norm_rope_kv (T=%u, cold-DRAM rotated):\n"
               "    W10=0: %.3f ms/layer  (%6.1f GB/s, %5.1f%% of %.1f GB/s)\n"
               "    W10=1: %.3f ms/layer  (%6.1f GB/s, %5.1f%% of %.1f GB/s)  (%.2fx)\n",
               dev[0] ? dev : "GPU", PT,
               p_ms[0], pgbs0, 100.0 * pgbs0 / peak_bw, peak_bw,
               p_ms[1], pgbs1, 100.0 * pgbs1 / peak_bw, peak_bw,
               p_ms[0] / p_ms[1]);

        const uint64_t q_bytes = (uint64_t)QD * (E / 32u) * 34u;
        const uint64_t kv_bytes = (uint64_t)KD * (E / 32u) * 34u;
        const uint64_t ld_bytes = (uint64_t)LAT * (E / 32u) * 34u;
        const uint64_t rt_bytes = (uint64_t)NE * E * sizeof(float);
        const uint64_t wq_off = muse_arena_alloc(&g_arena, q_bytes);
        const uint64_t wk_off = muse_arena_alloc(&g_arena, kv_bytes);
        const uint64_t wv_off = muse_arena_alloc(&g_arena, kv_bytes);
        const uint64_t wg_off = muse_arena_alloc(&g_arena, q_bytes);
        const uint64_t wr_off = muse_arena_alloc(&g_arena, rt_bytes);
        const uint64_t wl_off = muse_arena_alloc(&g_arena, ld_bytes);
        memset(g_arena.base + wq_off, 0x11, q_bytes);
        memset(g_arena.base + wk_off, 0x22, kv_bytes);
        memset(g_arena.base + wv_off, 0x33, kv_bytes);
        memset(g_arena.base + wg_off, 0x44, q_bytes);
        for (uint64_t i = 0; i < (uint64_t)NE * E; i++)
            ((float *)(g_arena.base + wr_off))[i] = 0.01f * muse_frand();
        memset(g_arena.base + wl_off, 0x55, ld_bytes);

        ds4_gpu_tensor *og0 = poisoned((uint64_t)PT * QD * sizeof(float));
        ds4_gpu_tensor *og1 = poisoned((uint64_t)PT * QD * sizeof(float));
        ds4_gpu_tensor *or0 = poisoned((uint64_t)PT * NE * sizeof(float));
        ds4_gpu_tensor *or1 = poisoned((uint64_t)PT * NE * sizeof(float));
        ds4_gpu_tensor *ol0 = poisoned((uint64_t)PT * LAT * sizeof(float));
        ds4_gpu_tensor *ol1 = poisoned((uint64_t)PT * LAT * sizeof(float));

        double mm_ms[2] = { 0.0, 0.0 };
        const int mm_calls = 8;
        const double mm_flops = 2.0 * (double)PT * (double)E * (double)(QD + KD + KD + QD + NE + LAT);
        const double mm_bytes = (double)(q_bytes + kv_bytes + kv_bytes + q_bytes + rt_bytes + ld_bytes) +
            (double)((uint64_t)PT * (2u * E + 2u * QD + 2u * KD + NE + LAT) * sizeof(float));
        for (int mode = 0; mode <= 1; mode++) {
            ds4_gpu_tensor *og = mode ? og1 : og0;
            ds4_gpu_tensor *ort = mode ? or1 : or0;
            ds4_gpu_tensor *old = mode ? ol1 : ol0;
            require_ok(ds4_gpu_begin_commands(), "w10 mm warm begin");
            if (mode) ds4_gpu_core_mm_same_input(1);
            require_ok(ds4_gpu_matmul_quant_tensor(pq[0], g_arena.base, g_arena.size, wq_off, 8, E, QD, pst[0], PT) &&
                       ds4_gpu_matmul_quant_tensor(pk[0], g_arena.base, g_arena.size, wk_off, 8, E, KD, pst[0], PT) &&
                       ds4_gpu_matmul_quant_tensor(pv[0], g_arena.base, g_arena.size, wv_off, 8, E, KD, pst[0], PT) &&
                       ds4_gpu_matmul_quant_tensor(og, g_arena.base, g_arena.size, wg_off, 8, E, QD, pst[0], PT),
                       "w10 mm qkvg warm");
            if (mode) ds4_gpu_core_mm_same_input(0);
            if (mode) ds4_gpu_core_mm_same_input(1);
            require_ok(ds4_gpu_matmul_f32_tensor(ort, g_arena.base, g_arena.size, wr_off, E, NE, pbr[0], PT) &&
                       ds4_gpu_matmul_quant_tensor(old, g_arena.base, g_arena.size, wl_off, 8, E, LAT, pbr[0], PT),
                       "w10 mm ffn warm");
            if (mode) ds4_gpu_core_mm_same_input(0);
            require_ok(ds4_gpu_end_commands() && ds4_gpu_synchronize(), "w10 mm warm end");

            const double t0 = now_ms();
            require_ok(ds4_gpu_begin_commands(), "w10 mm timed begin");
            for (int c = 0; c < mm_calls; c++) {
                const int s = c % PSLOTS;
                if (mode) ds4_gpu_core_mm_same_input(1);
                require_ok(ds4_gpu_matmul_quant_tensor(pq[s], g_arena.base, g_arena.size, wq_off, 8, E, QD, pst[s], PT) &&
                           ds4_gpu_matmul_quant_tensor(pk[s], g_arena.base, g_arena.size, wk_off, 8, E, KD, pst[s], PT) &&
                           ds4_gpu_matmul_quant_tensor(pv[s], g_arena.base, g_arena.size, wv_off, 8, E, KD, pst[s], PT) &&
                           ds4_gpu_matmul_quant_tensor(og, g_arena.base, g_arena.size, wg_off, 8, E, QD, pst[s], PT),
                           "w10 mm qkvg timed");
                if (mode) ds4_gpu_core_mm_same_input(0);
                if (mode) ds4_gpu_core_mm_same_input(1);
                require_ok(ds4_gpu_matmul_f32_tensor(ort, g_arena.base, g_arena.size, wr_off, E, NE, pbr[s], PT) &&
                           ds4_gpu_matmul_quant_tensor(old, g_arena.base, g_arena.size, wl_off, 8, E, LAT, pbr[s], PT),
                           "w10 mm ffn timed");
                if (mode) ds4_gpu_core_mm_same_input(0);
            }
            require_ok(ds4_gpu_end_commands() && ds4_gpu_synchronize(), "w10 mm timed end");
            mm_ms[mode] = (now_ms() - t0) / (double)mm_calls;
        }
        {
            require_ok(ds4_gpu_begin_commands(), "w10 mm parity 0");
            require_ok(ds4_gpu_matmul_quant_tensor(pq[0], g_arena.base, g_arena.size, wq_off, 8, E, QD, pst[0], PT) &&
                       ds4_gpu_matmul_quant_tensor(og0, g_arena.base, g_arena.size, wg_off, 8, E, QD, pst[0], PT) &&
                       ds4_gpu_matmul_f32_tensor(or0, g_arena.base, g_arena.size, wr_off, E, NE, pbr[0], PT) &&
                       ds4_gpu_matmul_quant_tensor(ol0, g_arena.base, g_arena.size, wl_off, 8, E, LAT, pbr[0], PT) &&
                       ds4_gpu_end_commands() && ds4_gpu_synchronize(), "w10 mm parity 0 end");
            require_ok(ds4_gpu_begin_commands(), "w10 mm parity 1");
            ds4_gpu_core_mm_same_input(1);
            require_ok(ds4_gpu_matmul_quant_tensor(pqn[0], g_arena.base, g_arena.size, wq_off, 8, E, QD, pst[0], PT) &&
                       ds4_gpu_matmul_quant_tensor(og1, g_arena.base, g_arena.size, wg_off, 8, E, QD, pst[0], PT),
                       "w10 mm parity 1 qg");
            ds4_gpu_core_mm_same_input(0);
            ds4_gpu_core_mm_same_input(1);
            require_ok(ds4_gpu_matmul_f32_tensor(or1, g_arena.base, g_arena.size, wr_off, E, NE, pbr[0], PT) &&
                       ds4_gpu_matmul_quant_tensor(ol1, g_arena.base, g_arena.size, wl_off, 8, E, LAT, pbr[0], PT),
                       "w10 mm parity 1 rl");
            ds4_gpu_core_mm_same_input(0);
            require_ok(ds4_gpu_end_commands() && ds4_gpu_synchronize(), "w10 mm parity 1 end");
            float *g0h = download_f32(og0, (uint64_t)PT * QD), *g1h = download_f32(og1, (uint64_t)PT * QD);
            float *l0h = download_f32(ol0, (uint64_t)PT * LAT), *l1h = download_f32(ol1, (uint64_t)PT * LAT);
            require_0ulp_bytes("w10 same_input attn_gate", g1h, g0h, (uint64_t)PT * QD * sizeof(float));
            require_0ulp_bytes("w10 same_input ffn_latent_down", l1h, l0h, (uint64_t)PT * LAT * sizeof(float));
            free(g0h); free(g1h); free(l0h); free(l1h);
        }
        const double tf0 = (mm_flops / 1e12) / (mm_ms[0] / 1e3);
        const double tf1 = (mm_flops / 1e12) / (mm_ms[1] / 1e3);
        const double mgbs0 = (mm_bytes / 1e9) / (mm_ms[0] / 1e3);
        const double mgbs1 = (mm_bytes / 1e9) / (mm_ms[1] / 1e3);
        printf("  [PhaseA %s] Prefill shared-input NAX projections (T=%u, QKVG + Router/LatDown, 0-ULP):\n"
               "    W10=0: %.3f ms/layer  (%6.2f TFLOPS, %6.1f GB/s, %5.1f%% of %.1f GB/s)\n"
               "    W10=1: %.3f ms/layer  (%6.2f TFLOPS, %6.1f GB/s, %5.1f%% of %.1f GB/s)  (%.2fx)\n",
               dev[0] ? dev : "GPU", PT,
               mm_ms[0], tf0, mgbs0, 100.0 * mgbs0 / peak_bw, peak_bw,
               mm_ms[1], tf1, mgbs1, 100.0 * mgbs1 / peak_bw, peak_bw,
               mm_ms[0] / mm_ms[1]);

        for (int s = 0; s < PSLOTS; s++) {
            ds4_gpu_tensor_free(pst[s]); ds4_gpu_tensor_free(pbr[s]);
            ds4_gpu_tensor_free(pout[s]); ds4_gpu_tensor_free(pno[s]);
            ds4_gpu_tensor_free(pq[s]); ds4_gpu_tensor_free(pk[s]);
            ds4_gpu_tensor_free(pv[s]); ds4_gpu_tensor_free(pqn[s]);
            ds4_gpu_tensor_free(pkc[s]); ds4_gpu_tensor_free(pvc[s]);
        }
        ds4_gpu_tensor_free(og0); ds4_gpu_tensor_free(og1);
        ds4_gpu_tensor_free(or0); ds4_gpu_tensor_free(or1);
        ds4_gpu_tensor_free(ol0); ds4_gpu_tensor_free(ol1);
    }

    unsetenv("DS4_MUSE_W10");
    g_arena.used = mark;
}

int main(void) {
    g_trace = getenv("MUSE_TEST_TRACE") != NULL;
    g_no_batch = getenv("MUSE_TEST_NO_BATCH") != NULL;
    require_ok(muse_arena_open(&g_arena, (uint64_t)2048 << 20), "arena mmap");
    require_ok(ds4_gpu_init(), "GPU initialization");
    if (getenv("MUSE_ROUTED_BW")) { run_routed_bw(); return 0; }
    require_ok(ds4_gpu_set_model_map(g_arena.base, g_arena.size), "model map registration");
    if (getenv("MUSE_BENCH")) { run_bench(); return 0; }
    if (getenv("MUSE_QKVG")) {
        printf("Muse Spark's q, k, v and gate projections in one dispatch and its head's rows by rank (MUSE_QKVG)\n");
        run_qkvg();
        test_head_rows_by_rank(8192, 202048, 4);
        return 0;
    }
    printf("Muse Spark kernel tests\n");

    test_norm_residual_reinitialize();
    test_softcap();
    test_kvg_one_dispatch(8192, 1024, 8192, 1, 0, true);
    test_kvg_one_dispatch(8192, 1024, 8192, 2, 1, false);
    test_kvg_one_dispatch(8192, 1024, 8192, 3, 2, false);
    run_qkvg();
    test_head_rows_by_rank(8192, 202048, 4);
    test_norm_residual(8192, 1, false);
    test_norm_residual(8192, 40, true);
    test_norm_residual(256, 7, true);
    test_norm_residual(8192, 1, true);
    test_norm_residual(8192, 4, false);
    for (uint32_t rows = 1; rows <= 8; rows++) {
        test_residual_norm_fused(8192, rows, false, rows == 1);
        test_residual_norm_fused(8192, rows, true, rows == 1);
    }
    test_residual_norm_fused(4096, 1, true, false);
    test_residual_norm_fused(8192, 9, true, false);
    test_residual_norm_fused(8192, 40, false, false);
    test_residual_norm_fused(256, 7, true, false);
    test_head_norm_gate(128);
    test_head_norm_gate(40 * 128);
    test_combine(1, 8, 8, 4096, 0);
    test_combine(40, 8, 8, 4096, 0);
    test_combine(3, 4, 5, 256, 0);
    test_combine(1, 8, 8, 4096, 2);
    test_combine(40, 8, 8, 4096, 3);
    test_router(1, 256, 8, false);
    test_router(40, 256, 8, false);
    test_router(2, 16, 4, true);

    test_attention(128, 16, 0, 37, 64, 0, false);
    test_attention(128, 16, 100, 1, 128, 0, false);
    test_attention(8, 2, 61, 40, 128, 0, false);
    test_attention(128, 16, 0, 64, 64, 0, false);
    test_attention(8, 2, 30, 8, 32, 16, true);
    test_attention(128, 16, 45, 1, 32, 16, true);
    test_attention(8, 2, 0, 12, 32, 16, true);
    test_attention(128, 16, 300, 137, 512, 0, false);
    test_attention(128, 16, 200, 64, 384, 128, true);
    test_attention(16, 2, 600, 70, 512, 256, true);
    test_attention(128, 16, 4096, 1, 8192, 0, false);
    test_attention(128, 16, 5117, 5, 8192, 0, false);
    test_attention(128, 16, 5117, 8, 8192, 0, false);
    test_attention(128, 16, 5117, 1, 8192, 0, false);
    test_attention(8, 2, 5117, 4, 8192, 0, false);
    test_dflash_attn_out_fast(64, 4, 1500, 0, 1500);
    test_dflash_attn_out_fast(64, 8, 5000, 2952, 2048);
    test_dflash_attn_out_fast(64, 2, 0, 0, 0);
    test_dflash_attn_out_fast(128, 4, 2500, 452, 2048);
    test_dflash_topk_fast(202048, 1, 16, 0);
    test_dflash_topk_fast(202048, 7, 16, 0);
    test_dflash_topk_fast(202048, 4, 16, 1);
    test_dflash_topk_fast(4096, 2, 16, 0);
    test_dflash_topk_fast(4111, 3, 1, 1);
    test_dflash_topk_fast(4096, 2, 16, 2);
    test_muse_qk_norm_rope_kv(128, 16, 1, 45, 64, true, false);
    test_muse_qk_norm_rope_kv(128, 16, 9, 4092, 4096, true, true);
    test_muse_qk_norm_rope_kv(128, 16, 40, 100, 512, false, true);
    test_muse_attn_decode_nax_gate(128, 16, 123, 1, 512, 0, false);
    test_muse_attn_decode_nax_gate(128, 16, 123, 9, 512, 0, false);
    test_muse_attn_decode_nax_gate(128, 16, 4092, 9, 8192, 0, false);
    test_muse_attn_decode_nax_gate(128, 16, 5117, 9, 8192, 0, false);
    test_muse_attn_decode_nax_gate(128, 16, 2044, 9, 4096, 2048, true);
    test_muse_attn_decode_nax_gate(128, 16, 5000, 9, 4096, 2048, true);
    test_decode_attn_nax_bench();

    test_muse_w10_router_pre_norm_exact(1, 256, 8, 4096, false, true);
    test_muse_w10_router_pre_norm_exact(8, 256, 8, 4096, false, true);
    test_muse_w10_router_pre_norm_exact(9, 256, 8, 4096, true, true);
    test_muse_w10_router_pre_norm_exact(40, 256, 8, 4096, false, false);
    test_muse_w10_router_pre_norm_exact(3, 16, 4, 256, true, true);
    test_muse_w10_reduce_norm_exact(1, 8, 8, 4096, false, false);
    test_muse_w10_reduce_norm_exact(4, 8, 8, 384, true, false);
    test_muse_w10_reduce_norm_exact(4, 8, 8, 384, false, true);
    test_muse_w10_reduce_norm_exact(4, 8, 8, 4096, false, false);
    test_muse_w10_reduce_norm_exact(8, 8, 8, 4096, true, false);
    test_muse_w10_reduce_norm_exact(9, 8, 8, 4096, true, true);
    test_muse_w10_reduce_norm_exact(16, 8, 10, 4096, false, false);
    test_muse_w10_reduce_norm_exact(40, 8, 8, 4096, true, true);
    test_muse_w10_residual_norm_exact(8192, 1, false);
    test_muse_w10_residual_norm_exact(8192, 8, true);
    test_muse_w10_residual_norm_exact(8192, 9, false);
    test_muse_w10_residual_norm_exact(8192, 16, true);
    test_muse_w10_residual_norm_exact(8192, 128, true);
    test_muse_w10_residual_norm_exact(4096, 9, true);
    test_muse_w10_qk_prep_exact(128, 16, 1, 45, 64, true, false);
    test_muse_w10_qk_prep_exact(128, 16, 8, 4090, 4096, true, true);
    test_muse_w10_qk_prep_exact(128, 16, 9, 4092, 4096, true, true);
    test_muse_w10_qk_prep_exact(128, 16, 64, 100, 512, false, true);
    test_muse_w10_roofline_bench();

    muse_ref_shape mini = {
        .n_embd = 256, .n_head = 8, .n_head_kv = 2, .head_dim = 64, .n_latent = 256, .n_ff = 256,
        .n_expert = 16, .n_used = 4, .n_vocab = 512, .window = 16,
        .eps_norm = 1e-5, .eps_post = 1e-8, .rope_theta = 500000.0, .logit_scale = 0.1767766922712326,
        .softcap = 20.0, .route_floor = 6.103515625e-5,
    };
    const uint32_t decode_chunks[] = { 0, 20, 20, 1 };
    const uint32_t prefill_chunks[] = { 0, 40 };
    const uint32_t ring_chunks[] = { 0, 24, 24, 10, 34, 1 };
    test_layer("mini global layer, one-row experts", &mini, false, 16, false, decode_chunks, 2, 64, 2e-2);
    test_layer("mini global layer, expert tiles", &mini, false, 16, true, prefill_chunks, 1, 64, 2e-2);
    test_layer("mini sliding layer, one-row experts, ring", &mini, true, 16, false, ring_chunks, 3, 32, 2e-2);
    test_layer("mini global layer, Q4_K experts, tiles", &mini, false, 12, true, prefill_chunks, 1, 64, 2e-2);
    muse_ref_shape wide = mini;
    wide.n_embd = 8192; wide.n_head = 128; wide.n_head_kv = 16; wide.n_latent = 4096; wide.n_ff = 4096;
    wide.n_expert = 16; wide.n_used = 8; wide.window = 2048;
    test_layer("wide global layer, one-row experts", &wide, false, 16, false, decode_chunks, 2, 64, 2e-2);
    test_layer("wide sliding layer, expert tiles", &wide, true, 16, true, prefill_chunks, 1, 4096, 2e-2);

    const uint32_t two[2] = { 5, 11 }, three[3] = { 7, 4, 5 };
    test_tp_ffn_partials(&mini, false, 1, 2, two);
    test_tp_ffn_partials(&mini, false, 3, 3, three);
    { const uint32_t even[2] = { 8, 8 }; test_tp_ffn_partials(&mini, true, 40, 2, even); }
    test_tp_ffn_partials(&mini, true, 40, 2, two);
    test_tp_ffn_partials(&mini, true, 40, 3, three);
    test_tp_ffn_partials(&wide, false, 1, 2, two);
    test_tp_attention_cut("mini", &mini, true, 1, 2);
    test_tp_attention_cut("mini", &mini, true, 40, 2);
    test_tp_attention_cut("wide", &wide, false, 1, 2);
    test_tp_attention_cut("wide", &wide, true, 40, 2);
    test_tp_attention_cut("wide", &wide, false, 40, 3);
    { const uint32_t two_rows[2] = { 1184, 864 }, three_rows[3] = { 704, 704, 640 };
      const uint32_t floor_rows[2] = { 544, 544 }, floor_three[3] = { 960, 544, 544 };
      test_rows_split("wide", &wide, false, 256, 2048, 2, two_rows);
      test_rows_split("wide", &wide, true, 256, 2048, 2, two_rows);
      test_rows_split("wide", &wide, true, 0, 2048, 3, three_rows);
      test_rows_split("wide", &wide, false, 96, 1088, 2, floor_rows);
      test_rows_split("wide", &wide, true, 96, 2048, 3, floor_three); }
    test_streamed_experts(&mini, 1, false);
    test_streamed_experts(&mini, 40, true);
    test_streamed_experts(&wide, 1, false);
    test_vit_encoder(0, 0);
    test_vit_encoder(3073, 0);
    test_vit_encoder(3072, 8);
    test_vit_encoder(3073, 8);

    printf("all Muse Spark kernel tests passed\n");
    return 0;
}

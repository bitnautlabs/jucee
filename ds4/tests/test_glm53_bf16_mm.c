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

#define SENTINEL 12345.0f
#define SENTINEL_FLOATS 64u

typedef struct { const char *name; uint32_t in, out; } shape;
static const shape g_shapes[] = {
    {"kda_f_a 4096->128", 4096, 128},   {"kda_f_b 128->8192", 128, 8192},
    {"kda_beta 4096->64", 4096, 64},    {"indexer_q_b 1536->4096", 1536, 4096},
    {"indexer_proj 4096->32", 4096, 32}, {"hc_fn 16384->24", 16384, 24},
    {"vision_qkv 1024->3072", 1024, 3072}, {"vision_proj 1024->1024", 1024, 1024},
    {"vision_up 1024->4096", 1024, 4096}, {"vision_down 4096->1024", 4096, 1024},
    {"partial K 3080->64", 3080, 64},
};
#define N_SHAPES (sizeof(g_shapes) / sizeof(g_shapes[0]))
#define PARTIAL_K_SHAPE (N_SHAPES - 1u)
#define PARTIAL_K_ROWS 9u
#define PARTIAL_K_POISON 32u
static const uint32_t g_rows[] = {9, 31, 32, 33, 64, 901, 2048, 2500, 4096};
#define N_ROWS (sizeof(g_rows) / sizeof(g_rows[0]))

static int g_failures;
static uint64_t g_rng = 0x9e3779b97f4a7c15ull;
static float rnd(void) {
    g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17;
    return (float)((double)(g_rng >> 11) / 9007199254740992.0 * 2.0 - 1.0);
}
static uint16_t f32_to_bf16(float v) {
    uint32_t u; memcpy(&u, &v, 4); u += 0x7fffu + ((u >> 16) & 1u); return (uint16_t)(u >> 16);
}
static float bf16_to_f32(uint16_t v) { uint32_t u = (uint32_t)v << 16; float f; memcpy(&f, &u, 4); return f; }

static uint8_t *g_map;
static uint64_t g_map_bytes, g_off[N_SHAPES], g_router_off, g_router_bf16_off;
#define ROUTER_IN 4096u
#define ROUTER_OUT 288u
static float *g_x;

static void build(bool partial_k) {
    const uint32_t first = partial_k ? PARTIAL_K_SHAPE : 0;
    const uint32_t end = partial_k ? N_SHAPES : PARTIAL_K_SHAPE;
    uint64_t total = 0;
    for (uint32_t s = first; s < end; s++) {
        g_off[s] = total;
        const uint64_t count = (uint64_t)g_shapes[s].in * g_shapes[s].out;
        const uint64_t bytes = (count + (partial_k ? PARTIAL_K_POISON : 0)) * sizeof(uint16_t);
        total += (bytes + 4095u) & ~4095ull;
    }
    if (!partial_k) {
        g_router_off = total;
        total += ((uint64_t)ROUTER_IN * ROUTER_OUT * 4u + 4095u) & ~4095ull;
        g_router_bf16_off = total;
        total += ((uint64_t)ROUTER_IN * ROUTER_OUT * 2u + 4095u) & ~4095ull;
    }
    g_map_bytes = (total + 16383u) & ~16383ull;
    g_map = mmap(NULL, g_map_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (g_map == MAP_FAILED) { perror("mmap"); exit(1); }
    for (uint32_t s = first; s < end; s++) {
        uint16_t *w = (uint16_t *)(g_map + g_off[s]);
        const float sc = 1.0f / sqrtf((float)g_shapes[s].in);
        const uint64_t count = (uint64_t)g_shapes[s].in * g_shapes[s].out;
        for (uint64_t i = 0; i < count; i++) w[i] = f32_to_bf16(rnd() * sc * 1.7f);
        if (partial_k)
            for (uint32_t i = 0; i < PARTIAL_K_POISON; i++) w[count + i] = 0x7fc0u;
    }
    if (!partial_k) {
        float *rf = (float *)(g_map + g_router_off);
        uint16_t *rb = (uint16_t *)(g_map + g_router_bf16_off);
        for (uint64_t i = 0; i < (uint64_t)ROUTER_IN * ROUTER_OUT; i++) {
            rf[i] = rnd() * 0.05f;
            rb[i] = f32_to_bf16(rf[i]);
        }
    }
    const uint64_t xn = (uint64_t)(partial_k ? PARTIAL_K_ROWS : 4096u) * 16384u;
    g_x = malloc(xn * sizeof(float));
    for (uint64_t i = 0; i < xn; i++) g_x[i] = rnd() * 2.0f;
}

static float *run(uint32_t s, uint32_t rows, const char *mode, bool singleton) {
    const shape *sh = &g_shapes[s];
    const bool vision = mode && mode[0] == '1';
    const uint64_t xn = (uint64_t)rows * sh->in, on = (uint64_t)rows * sh->out;
    float *xs = malloc(xn * sizeof(float));
    for (uint32_t r = 0; r < rows; r++) memcpy(xs + (uint64_t)r * sh->in, g_x + (uint64_t)r * 16384, sh->in * sizeof(float));
    ds4_gpu_tensor *tx = ds4_gpu_tensor_alloc(xn * sizeof(float));
    ds4_gpu_tensor *to = ds4_gpu_tensor_alloc((on + SENTINEL_FLOATS) * sizeof(float));
    float *got = malloc((on + SENTINEL_FLOATS) * sizeof(float));
    const uint32_t poison = 0x7fc0dead; float pf; memcpy(&pf, &poison, 4);
    for (uint64_t i = 0; i < on; i++) got[i] = pf;
    for (uint32_t i = 0; i < SENTINEL_FLOATS; i++) got[on + i] = SENTINEL;
    const ds4_gpu_matvec_item item = {to, g_off[s], sh->in, sh->out, tx};
    if (!tx || !to || !ds4_gpu_tensor_write(tx, 0, xs, xn * sizeof(float)) ||
        !ds4_gpu_tensor_write(to, 0, got, (on + SENTINEL_FLOATS) * sizeof(float)) ||
        !(singleton ? ds4_gpu_core_matmul_bf16_multi_rows_tensor(&item, 1, rows, g_map, g_map_bytes)
          : vision ? ds4_gpu_core_vision_matmul_bf16(to, g_map, g_map_bytes, g_off[s], sh->in, sh->out, tx, rows)
                   : ds4_gpu_core_matmul_bf16(to, g_map, g_map_bytes, g_off[s], sh->in, sh->out, tx, rows)) ||
        !ds4_gpu_tensor_read(to, 0, got, (on + SENTINEL_FLOATS) * sizeof(float))) {
        printf("FAIL %s rows %u mode %s: the call failed\n", sh->name, rows, mode ? mode : "unset"); g_failures++;
    }
    for (uint32_t i = 0; i < SENTINEL_FLOATS; i++) if (got[on + i] != SENTINEL) {
        printf("FAIL %s rows %u mode %s: wrote past the output\n", sh->name, rows, mode ? mode : "unset"); g_failures++; break;
    }
    ds4_gpu_tensor_free(tx); ds4_gpu_tensor_free(to); free(xs);
    return got;
}

static bool checked_row(uint32_t r, uint32_t rows) { return r < 16u || r + 40u >= rows || r % 97u == 0u; }

static void check(uint32_t s, uint32_t rows, const float *got, const char *mode) {
    const shape *sh = &g_shapes[s];
    const uint16_t *w = (const uint16_t *)(g_map + g_off[s]);
    uint32_t bad = 0;
    for (uint32_t r = 0; r < rows; r++) {
        if (!checked_row(r, rows)) continue;
        const float *x = g_x + (uint64_t)r * 16384;
        for (uint32_t o = 0; o < sh->out; o++) {
            double ref = 0.0, mag = 0.0;
            const uint16_t *wr = w + (uint64_t)o * sh->in;
            for (uint32_t k = 0; k < sh->in; k++) { const double p = (double)bf16_to_f32(wr[k]) * x[k]; ref += p; mag += fabs(p); }
            const float g = got[(uint64_t)r * sh->out + o];
            if (!isfinite(g) || fabs((double)g - ref) > 1.0e-3 * mag + 1.0e-6) {
                if (bad++ < 3) printf("FAIL %s rows %u mode %s: row %u col %u got %.9g, fp64 %.9g (mag %.3g)\n",
                                      sh->name, rows, mode ? mode : "unset", r, o, g, ref, mag);
            }
        }
    }
    if (bad) g_failures++;
}

static float *router_run(uint32_t rows, bool bf16_call) {
    const uint64_t xn = (uint64_t)rows * ROUTER_IN, on = (uint64_t)rows * ROUTER_OUT;
    float *xs = malloc(xn * sizeof(float));
    for (uint32_t r = 0; r < rows; r++) memcpy(xs + (uint64_t)r * ROUTER_IN, g_x + (uint64_t)r * 16384, ROUTER_IN * sizeof(float));
    ds4_gpu_tensor *tx = ds4_gpu_tensor_alloc(xn * sizeof(float));
    ds4_gpu_tensor *to = ds4_gpu_tensor_alloc((on + SENTINEL_FLOATS) * sizeof(float));
    float *got = malloc((on + SENTINEL_FLOATS) * sizeof(float));
    const uint32_t poison = 0x7fc0dead; float pf; memcpy(&pf, &poison, 4);
    for (uint64_t i = 0; i < on; i++) got[i] = pf;
    for (uint32_t i = 0; i < SENTINEL_FLOATS; i++) got[on + i] = SENTINEL;
    if (!tx || !to || !ds4_gpu_tensor_write(tx, 0, xs, xn * sizeof(float)) ||
        !ds4_gpu_tensor_write(to, 0, got, (on + SENTINEL_FLOATS) * sizeof(float)) ||
        !(bf16_call ? ds4_gpu_core_matmul_bf16(to, g_map, g_map_bytes, g_router_bf16_off, ROUTER_IN, ROUTER_OUT, tx, rows)
                    : ds4_gpu_glm53_router_weights_bf16_prepare(0, g_map, g_map_bytes, g_router_off, ROUTER_IN, ROUTER_OUT) &&
                      ds4_gpu_glm53_router_matmul_bf16_prepared(to, 0, ROUTER_IN, ROUTER_OUT, tx, rows)) ||
        !ds4_gpu_tensor_read(to, 0, got, (on + SENTINEL_FLOATS) * sizeof(float))) {
        printf("FAIL router rows %u%s: the call failed\n", rows, bf16_call ? " (BF16 copy)" : ""); g_failures++;
    }
    for (uint32_t i = 0; i < SENTINEL_FLOATS; i++) if (got[on + i] != SENTINEL) {
        printf("FAIL router rows %u: wrote past the output\n", rows); g_failures++; break;
    }
    ds4_gpu_tensor_free(tx); ds4_gpu_tensor_free(to); free(xs);
    return got;
}

static void router_check(uint32_t rows, const float *got) {
    const uint16_t *w = (const uint16_t *)(g_map + g_router_bf16_off);
    uint32_t bad = 0;
    for (uint32_t r = 0; r < rows; r++) {
        if (!checked_row(r, rows)) continue;
        const float *x = g_x + (uint64_t)r * 16384;
        for (uint32_t o = 0; o < ROUTER_OUT; o++) {
            double ref = 0.0, mag = 0.0;
            for (uint32_t k = 0; k < ROUTER_IN; k++) { const double p = (double)bf16_to_f32(w[(uint64_t)o * ROUTER_IN + k]) * x[k]; ref += p; mag += fabs(p); }
            const float g = got[(uint64_t)r * ROUTER_OUT + o];
            if (!isfinite(g) || fabs((double)g - ref) > 1.0e-3 * mag + 1.0e-6) {
                if (bad++ < 3) printf("FAIL router rows %u: row %u col %u got %.9g, fp64 %.9g\n", rows, r, o, g, ref);
            }
        }
    }
    if (bad) g_failures++;
}

int main(int argc, char **argv) {
    const bool partial_k = argc == 2 && strcmp(argv[1], "--partial-k") == 0;
    if (argc != 1 && !partial_k) return 2;
    if (partial_k && setenv("DS4_METAL_MATH_SAFE", "1", 1) != 0) return 1;
    build(partial_k);
    if (!ds4_gpu_init() || !ds4_gpu_set_model_map(g_map, g_map_bytes)) { printf("FAIL: GPU init\n"); return 1; }
    if (partial_k) {
        float *got = run(PARTIAL_K_SHAPE, PARTIAL_K_ROWS, NULL, false);
        check(PARTIAL_K_SHAPE, PARTIAL_K_ROWS, got, "aligned partial K with trailing weight poison");
        free(got);
        if (!g_failures) puts("ok: aligned partial K ignores trailing weight poison");
        return g_failures ? 1 : 0;
    }
    const char *core = getenv("DS4_GLM53_BF16_CORE");
    const bool text_simd = core && strcmp(core, "0") == 0;
    const char *narrow_env = getenv("DS4_GLM53_BF16_NARROW_CORE");
    const bool narrow = !text_simd && !(narrow_env && strcmp(narrow_env, "0") == 0);
    uint32_t cases = 0, differ_wide = 0, wide_cases = 0, tail_cases = 0, tail_differ = 0;
    for (uint32_t s = 0; s < PARTIAL_K_SHAPE; s++) {
        for (uint32_t ri = 0; ri < N_ROWS; ri++) {
            const uint32_t rows = g_rows[ri];
            float *base = run(s, rows, NULL, false);
            float *off = run(s, rows, "0", false);
            float *mpp = run(s, rows, "1", false);
            check(s, rows, base, NULL); check(s, rows, mpp, "1");
            const uint64_t on = (uint64_t)rows * g_shapes[s].out;
            if (memcmp(base, off, on * sizeof(float)) != 0) {
                printf("FAIL %s rows %u: two text calls part in their bits\n", g_shapes[s].name, rows); g_failures++;
            }
            const bool eligible = rows >= 32u && (g_shapes[s].in % 32u) == 0 && (g_shapes[s].out % 64u) == 0 &&
                                  ((rows % 32u) == 0 || g_shapes[s].out >= 1024u);
            const bool same = memcmp(base, mpp, on * sizeof(float)) == 0;
            const bool tail_case = narrow && rows >= 32u && (rows % 32u) != 0 &&
                                   (g_shapes[s].in % 32u) == 0 && (g_shapes[s].out % 64u) == 0;
            if (tail_case) { tail_cases++; if (!same) tail_differ++; }
            if (!text_simd && !same && !tail_case) {
                printf("FAIL %s rows %u: the text default and the vision call part in their bits\n", g_shapes[s].name, rows); g_failures++;
            }
            if (text_simd && !eligible && !same) {
                printf("FAIL %s rows %u: not a tensor-op case, yet its bits moved\n", g_shapes[s].name, rows); g_failures++;
            }
            if (eligible && g_shapes[s].out >= 1024u) { wide_cases++; if (!same) differ_wide++; }
            free(base); free(off); free(mpp); cases++;
        }
    }
    const char *const disables[] = {
        "DS4_METAL_DISABLE_GLM53_BF16_MV_WIDE",
        "DS4_METAL_DISABLE_GLM53_BF16_MV_MULTI",
        "DS4_METAL_DISABLE_GLM53_BF16_MV_SPLITK",
    };
    const uint32_t fallback_rows[] = { 1, 9 };
    for (size_t i = 0; i < sizeof(disables) / sizeof(*disables); i++) {
        const char *disable = disables[i];
        const bool already_disabled = getenv(disable) != NULL;
        if (!already_disabled && setenv(disable, "1", 1) != 0) return 1;
        for (size_t j = 0; j < sizeof(fallback_rows) / sizeof(*fallback_rows); j++) {
            const uint32_t rows = fallback_rows[j];
            float *got = run(0, rows, disable, true);
            check(0, rows, got, disable);
            free(got);
            cases++;
        }
        if (!already_disabled && unsetenv(disable) != 0) return 1;
    }
    uint32_t router_differ = 0, router_cases = 0;
    for (uint32_t ri = 0; ri < N_ROWS; ri++) {
        const uint32_t rows = g_rows[ri];
        float *a = router_run(rows, false), *b = router_run(rows, true);
        router_check(rows, a);
        const bool same = memcmp(a, b, (uint64_t)rows * ROUTER_OUT * sizeof(float)) == 0;
        if (narrow && rows >= 32u) { router_cases++; if (!same) router_differ++; }
        else if (!same) { printf("FAIL router rows %u: the prepared slab parts from the BF16 call\n", rows); g_failures++; }
        free(a); free(b); cases++;
    }
    if (narrow) {
        if (tail_cases && tail_differ == 0) { printf("FAIL: no text call's remainder left the simdgroup kernel\n"); g_failures++; }
        if (router_cases && router_differ == 0) { printf("FAIL: the router never left the simdgroup kernel\n"); g_failures++; }
        printf("%s: %u cases, %u of %u remainders and %u of %u router calls on the core\n",
               g_failures ? "FAILED" : "ok", cases, tail_differ, tail_cases, router_differ, router_cases);
        return g_failures ? 1 : 0;
    }
    if (!text_simd) {
        printf("%s: %u cases, text default and vision give the same bits\n", g_failures ? "FAILED" : "ok", cases);
        return g_failures ? 1 : 0;
    }
    if (wide_cases && differ_wide == 0) { printf("FAIL: the tensor-op path never ran (no wide case differs from the simdgroup kernel)\n"); g_failures++; }
    printf("%s: %u cases, %u of %u wide tensor-op cases round differently from the simdgroup kernel\n",
           g_failures ? "FAILED" : "ok", cases, differ_wide, wide_cases);
    return g_failures ? 1 : 0;
}

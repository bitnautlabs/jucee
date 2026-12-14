#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "ds4.h"
#include "ds4_gpu.h"
#include "models/dsv41/ds4_deepseek41_gpu.h"

bool ds4_log_is_tty(FILE *fp) {
    (void)fp;
    return false;
}

enum { MAX_ROWS = 2048, GUARD = 64, TIMED_RUNS = 5, WINDOW_CAP = 16 };

static const uint32_t poison_bits = 0x7fbadbadu;

typedef struct { uint32_t width, outputs; } shape;

static const shape shapes[] = {
    {4096, 512}, {4096, 1024}, {5120, 512}, {512, 128}, {1280, 4096}, {5120, 32}, {20480, 24},
};

static const uint32_t row_counts[] = {1, 2, 3, 7, 8, 9, 15, 16, 257, 1032, 2048};

typedef struct {
    const char *name;
    bool grid;
} arm;

static const arm arms[] = {
    {"grid", true},
    {"rows", false},
};

enum { N_ARMS = sizeof(arms) / sizeof(arms[0]) };

typedef struct {
    size_t differing, first;
    uint32_t got, want;
    bool call_failed, overrun;
} outcome;

static uint32_t g_rng = 0x9e3779b9u;

static uint32_t next_random(void) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    return g_rng;
}

static float random_unit(void) {
    return (float)((double)next_random() / 4294967296.0 * 2.0 - 1.0);
}

static void require(int ok, const char *what) {
    if (!ok) {
        printf("FAIL f16 rows exact: %s\n", what);
        fflush(stdout);
        exit(1);
    }
}

static void poison(ds4_gpu_tensor *t, size_t floats) {
    uint32_t *p = ds4_gpu_tensor_contents(t);
    for (size_t i = 0; i < floats; i++) p[i] = poison_bits;
}

static bool guard_intact(ds4_gpu_tensor *t, size_t from) {
    const uint32_t *p = ds4_gpu_tensor_contents(t);
    for (size_t i = from; i < from + GUARD; i++) if (p[i] != poison_bits) return false;
    return true;
}

static void set_arm(const arm *a) {
    if (a && a->grid) setenv("DS4_METAL_DISABLE_F16_ROWS_EXACT", "1", 1);
    else unsetenv("DS4_METAL_DISABLE_F16_ROWS_EXACT");
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

static int compare_double(const void *a, const void *b) {
    const double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

static int project(ds4_gpu_tensor *out, const void *model, size_t model_bytes, const shape *s,
                   uint32_t rows, const ds4_gpu_tensor *in, bool window) {
    if (!window)
        return ds4_gpu_dsv41_projection_rows(out, model, model_bytes, 0, s->width, s->outputs, rows, in) &&
               ds4_gpu_synchronize();
    ds4_gpu_set_verify_rows_exact(WINDOW_CAP);
    const int ok = ds4_gpu_matmul_f16_tensor(out, model, model_bytes, 0, s->width, s->outputs, in, rows) &&
                   ds4_gpu_synchronize();
    ds4_gpu_set_verify_rows_exact(0u);
    return ok;
}

static void compare(outcome *o, ds4_gpu_tensor *out, const float *ref, size_t floats) {
    const uint32_t *got = ds4_gpu_tensor_contents(out);
    const uint32_t *want = (const uint32_t *)ref;
    for (size_t i = 0; i < floats; i++) {
        if (got[i] == want[i]) continue;
        if (!o->differing) {
            o->first = i;
            o->got = got[i];
            o->want = want[i];
        }
        o->differing++;
    }
    if (!guard_intact(out, floats)) o->overrun = true;
}

static outcome check_arm(const arm *a, ds4_gpu_tensor *out, const float *ref, const void *model,
                         size_t model_bytes, const shape *s, uint32_t rows, const ds4_gpu_tensor *in,
                         bool window) {
    outcome o = {0};
    const size_t floats = (size_t)rows * s->outputs;
    set_arm(a);
    poison(out, floats + GUARD);
    if (!project(out, model, model_bytes, s, rows, in, window)) o.call_failed = true;
    else compare(&o, out, ref, floats);
    return o;
}

static bool exact(const outcome *o) {
    return !o->differing && !o->call_failed && !o->overrun;
}

static void report(const outcome *o, const arm *a, const char *path, const shape *s, uint32_t rows) {
    if (o->call_failed) printf(" %s%s call-refused", a->name, path);
    if (o->overrun) printf(" %s%s wrote-past-rows", a->name, path);
    if (o->differing)
        printf(" %s%s differs(%zu of %zu floats, first row %zu output %zu got=%08x want=%08x)", a->name, path,
               o->differing, (size_t)rows * s->outputs, o->first / s->outputs, o->first % s->outputs,
               o->got, o->want);
}

static double time_arm(const arm *a, ds4_gpu_tensor *out, const void *model, size_t model_bytes,
                       const shape *s, uint32_t rows, const ds4_gpu_tensor *in) {
    double ms[TIMED_RUNS];
    set_arm(a);
    if (!project(out, model, model_bytes, s, rows, in, false)) return NAN;
    for (int i = 0; i < TIMED_RUNS; i++) {
        const double t0 = now_ms();
        if (!project(out, model, model_bytes, s, rows, in, false)) return NAN;
        ms[i] = now_ms() - t0;
    }
    qsort(ms, TIMED_RUNS, sizeof(ms[0]), compare_double);
    return ms[TIMED_RUNS / 2];
}

static void run_shape(const shape *s) {
    const size_t model_bytes = (size_t)s->width * s->outputs * sizeof(uint16_t);
    const size_t page = (size_t)getpagesize();
    void *model = NULL;
    require(posix_memalign(&model, page, (model_bytes + page - 1) / page * page) == 0, "weight allocation");
    _Float16 *w = model;
    for (size_t i = 0; i < model_bytes / sizeof(uint16_t); i++) w[i] = (_Float16)(random_unit() * 0.0625f);
    require(ds4_gpu_set_model_map(model, model_bytes), "model map");

    ds4_gpu_tensor *in = ds4_gpu_tensor_alloc_managed((uint64_t)MAX_ROWS * s->width * sizeof(float));
    ds4_gpu_tensor *ref = ds4_gpu_tensor_alloc_managed(((uint64_t)MAX_ROWS * s->outputs + GUARD) * sizeof(float));
    ds4_gpu_tensor *out = ds4_gpu_tensor_alloc_managed(((uint64_t)MAX_ROWS * s->outputs + GUARD) * sizeof(float));
    require(in && ref && out, "tensor allocation");
    float *x = ds4_gpu_tensor_contents(in);
    for (size_t i = 0; i < (size_t)MAX_ROWS * s->width; i++) x[i] = random_unit() * 2.5f;

    set_arm(NULL);
    poison(ref, (size_t)MAX_ROWS * s->outputs + GUARD);
    require(ds4_gpu_begin_commands(), "reference batch");
    for (uint32_t t = 0; t < MAX_ROWS; t++) {
        ds4_gpu_tensor *xr = ds4_gpu_tensor_view(in, (uint64_t)t * s->width * sizeof(float),
                                                 (uint64_t)s->width * sizeof(float));
        ds4_gpu_tensor *yr = ds4_gpu_tensor_view(ref, (uint64_t)t * s->outputs * sizeof(float),
                                                 (uint64_t)s->outputs * sizeof(float));
        require(xr && yr && ds4_gpu_matmul_f16_tensor(yr, model, model_bytes, 0, s->width, s->outputs, xr, 1),
                "one-row reference call");
        ds4_gpu_tensor_free(yr);
        ds4_gpu_tensor_free(xr);
    }
    require(ds4_gpu_end_commands() && ds4_gpu_synchronize(), "reference batch end");
    const float *expected = ds4_gpu_tensor_contents(ref);
    for (size_t i = 0; i < (size_t)MAX_ROWS * s->outputs; i++)
        require(isfinite(expected[i]), "one-row reference wrote every output");

    for (size_t ci = 0; ci < sizeof(row_counts) / sizeof(row_counts[0]); ci++) {
        const uint32_t rows = row_counts[ci];
        for (int a = 0; a < N_ARMS; a++) {
            for (int window = 0; window < 2; window++) {
                if (window && (rows < 2 || rows > WINDOW_CAP)) continue;
                const outcome o = check_arm(&arms[a], out, expected, model, model_bytes, s, rows, in, window);
                if (exact(&o)) continue;
                printf("FAIL f16 rows exact width=%u outputs=%u rows=%u:", s->width, s->outputs, rows);
                report(&o, &arms[a], window ? "-window" : "", s, rows);
                printf("\n");
                fflush(stdout);
                exit(1);
            }
        }
        printf("f16 rows exact width=%u outputs=%u rows=%u: grid and rows equal to one-row calls (memcmp)%s PASS\n",
               s->width, s->outputs, rows, rows >= 2 && rows <= WINDOW_CAP ? ", verify window too" : "");
        fflush(stdout);
    }

    if (s->width >= 1024u && s->outputs <= 512u && (s->width % 128u) == 0u) {
        const uint32_t b16_rows[] = {9u, 12u, 16u};
        ds4_gpu_tensor *out_b = ds4_gpu_tensor_alloc_managed(((uint64_t)16u * s->outputs + GUARD) * sizeof(float));
        require(out_b != NULL, "f16 pair b16 tensor");
        for (size_t bi = 0; bi < sizeof(b16_rows) / sizeof(b16_rows[0]); bi++) {
            const uint32_t rows = b16_rows[bi];
            const size_t floats = (size_t)rows * s->outputs;
            poison(out, floats + GUARD);
            require(ds4_gpu_matmul_f16_rows_exact_tensor(out, s->outputs, model, model_bytes, 0,
                                                         s->width, s->outputs, in, rows) &&
                    ds4_gpu_synchronize(), "f16 rows exact b16");
            outcome o = {0};
            compare(&o, out, expected, floats);
            require(exact(&o), "f16 rows exact b16 bit-exact");
            poison(out, floats + GUARD);
            poison(out_b, floats + GUARD);
            require(ds4_gpu_matmul_f16_pair_rows_tensor(out, out_b, s->outputs, model, model_bytes, 0, 0,
                                                        s->width, s->outputs, in, rows) &&
                    ds4_gpu_synchronize(), "f16 pair rows b16");
            outcome oa = {0}, ob = {0};
            compare(&oa, out, expected, floats);
            compare(&ob, out_b, expected, floats);
            require(exact(&oa) && exact(&ob), "f16 pair rows b16 bit-exact");
        }
        ds4_gpu_tensor_free(out_b);
        if ((s->width % 32u) == 0u && (s->outputs % 32u) == 0u) {
            const size_t cbytes = (size_t)s->width * s->outputs;
            const size_t sbytes = (size_t)(s->width / 32u) * (s->outputs / 32u) * sizeof(float);
            uint8_t *codes_h = malloc(cbytes);
            float *scales_h = malloc(sbytes);
            ds4_gpu_tensor *codes_t = ds4_gpu_tensor_alloc(cbytes);
            ds4_gpu_tensor *scales_t = ds4_gpu_tensor_alloc(sbytes);
            ds4_gpu_tensor *eref = ds4_gpu_tensor_alloc_managed(((uint64_t)16u * s->outputs + GUARD) * sizeof(float));
            require(codes_h && scales_h && codes_t && scales_t && eref, "e4m3b alloc");
            for (size_t i = 0; i < cbytes; i++) {
                uint8_t c = (uint8_t)(next_random() & 0xffu);
                if ((c & 0x7fu) == 0x7fu) c &= 0xfeu;
                codes_h[i] = c;
            }
            for (size_t i = 0; i < sbytes / sizeof(float); i++) {
                scales_h[i] = ldexpf(1.0f, (int)(next_random() & 7u) - 4);
            }
            require(ds4_gpu_tensor_write(codes_t, 0, codes_h, cbytes) &&
                    ds4_gpu_tensor_write(scales_t, 0, scales_h, sbytes), "e4m3b write");
            require(ds4_gpu_begin_commands(), "e4m3b ref begin");
            for (uint32_t t = 0; t < 16u; t++) {
                ds4_gpu_tensor *xr = ds4_gpu_tensor_view(in, (uint64_t)t * s->width * sizeof(float),
                                                         (uint64_t)s->width * sizeof(float));
                ds4_gpu_tensor *yr = ds4_gpu_tensor_view(eref, (uint64_t)t * s->outputs * sizeof(float),
                                                         (uint64_t)s->outputs * sizeof(float));
                require(xr && yr && ds4_gpu_matmul_e4m3b_tensor(yr, codes_t, scales_t, s->width, s->outputs, xr),
                        "e4m3b one-row ref");
                ds4_gpu_tensor_free(yr);
                ds4_gpu_tensor_free(xr);
            }
            require(ds4_gpu_end_commands() && ds4_gpu_synchronize(), "e4m3b ref end");
            const float *eexp = ds4_gpu_tensor_contents(eref);
            for (size_t bi = 0; bi < sizeof(b16_rows) / sizeof(b16_rows[0]); bi++) {
                const uint32_t rows = b16_rows[bi];
                const size_t floats = (size_t)rows * s->outputs;
                poison(out, floats + GUARD);
                require(ds4_gpu_matmul_e4m3b_rows_tensor(out, codes_t, scales_t, s->width, s->outputs, in, rows) &&
                        ds4_gpu_synchronize(), "e4m3b rows b16");
                outcome oe = {0};
                compare(&oe, out, eexp, floats);
                require(exact(&oe), "e4m3b rows b16 bit-exact");
            }
            ds4_gpu_tensor_free(eref);
            ds4_gpu_tensor_free(scales_t);
            ds4_gpu_tensor_free(codes_t);
            free(scales_h);
            free(codes_h);
        }
    }

    for (uint32_t rows = 1032; rows <= MAX_ROWS; rows = rows == 1032 ? 2048 : MAX_ROWS + 1) {
        const double grid = time_arm(&arms[0], out, model, model_bytes, s, rows, in);
        const double t = time_arm(&arms[1], out, model, model_bytes, s, rows, in);
        printf("f16 rows time width=%u outputs=%u rows=%u: grid %.3f ms, rows %.3f ms (%.2fx)\n",
               s->width, s->outputs, rows, grid, t, grid / t);
    }
    fflush(stdout);
    set_arm(NULL);

    ds4_gpu_tensor_free(out);
    ds4_gpu_tensor_free(ref);
    ds4_gpu_tensor_free(in);
    ds4_gpu_cleanup();
    free(model);
    require(ds4_gpu_init(), "re-init");
}

int main(void) {
    require(ds4_gpu_init(), "Metal init");
    for (size_t i = 0; i < sizeof(shapes) / sizeof(shapes[0]); i++) run_shape(&shapes[i]);
    ds4_gpu_cleanup();
    printf("f16 rows exact: every shape and row count equal to one-row calls PASS\n");
    return 0;
}

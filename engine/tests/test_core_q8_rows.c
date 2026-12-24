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

bool ds4_log_is_tty(FILE *fp) {
    (void)fp;
    return false;
}

enum { RMAX = 8, GUARD = 64, TIMED_BATCHES = 5, TIMED_CALLS = 20, Q8_0_TYPE = 8, BLOCK_BYTES = 34 };

static const uint32_t poison_bits = 0x7fbadbadu;

typedef struct {
    const char *name;
    uint32_t in, out;
} shape;

static const shape shapes[] = {
    {"GLM-5.3 Flash kda q/k/v, V4/V4.1 attention output a, Muse latent up", 4096, 8192},
    {"GLM-5.3 Flash kda output, V4 attention output b", 8192, 4096},
    {"GLM-5.3 Flash q_a", 4096, 1536},
    {"GLM-5.3 Flash q_b", 1536, 16384},
    {"GLM-5.3 Flash kv_a, V4 kv", 4096, 512},
    {"GLM-5.3 Flash attention output", 16384, 4096},
    {"GLM-5.3 Flash dense and DFlash gate/up", 4096, 12288},
    {"GLM-5.3 Flash dense and DFlash down, V4 DSpark main", 12288, 4096},
    {"GLM-5.3 Flash and V4 shared gate/up", 4096, 2048},
    {"GLM-5.3 Flash and V4 shared down", 2048, 4096},
    {"GLM-5.3 Flash head", 4096, 154880},
    {"DFlash q and output", 4096, 4096},
    {"DFlash k/v/conv, V4 q_a", 4096, 1024},
    {"DFlash fc", 20480, 4096},
    {"DFlash selector, V4 DSpark router", 4096, 256},
    {"V4 q_b", 1024, 32768},
    {"V4 head", 4096, 129280},
    {"edge, no caller: K 256 takes one simdgroup", 256, 4096},
    {"V4.1 kv", 5120, 512},
    {"V4.1 attention output b", 8192, 5120},
    {"V4.1 q_a", 5120, 1280},
    {"V4.1 q_b", 1280, 32768},
    {"V4.1 shared down", 2304, 5120},
    {"V4.1 shared gate/up", 5120, 2304},
    {"V4.1 head", 5120, 129280},
    {"V4.1 indexer weights", 5120, 64},
    {"Qwen3.8 attention gate", 2560, 6144},
    {"Qwen3.8 k/v, indexer q", 2560, 512},
    {"Qwen3.8 attention output, ssm out", 6144, 2560},
    {"Qwen3.8 q", 2560, 12288},
    {"Qwen3.8 qkv, PLE key", 2560, 10240},
    {"Qwen3.8 shared down", 640, 2560},
    {"Qwen3.8 shared gate/up", 2560, 640},
    {"Qwen3.8 indexer k", 2560, 128},
    {"Qwen3.8 nextn eh", 5120, 2560},
    {"Qwen3.8 PLE value", 2560, 2560},
    {"Qwen3.8 head", 2560, 248320},
    {"HY4 q_a", 3072, 1024},
    {"HY4 swa q_b", 1024, 16384},
    {"HY4 sparse q_b", 1024, 8192},
    {"HY4 swa gate", 3072, 16384},
    {"HY4 sparse gate", 3072, 8192},
    {"HY4 swa attention output", 16384, 3072},
    {"HY4 shared gate/up", 3072, 1536},
    {"HY4 shared down", 1536, 3072},
    {"HY4 attention output", 8192, 3072},
    {"HY4 head", 3072, 120832},
    {"Muse Spark attention gate", 8192, 8192},
    {"Muse Spark k/v", 8192, 1024},
    {"Muse Spark latent down", 8192, 4096},
    {"Muse Spark head", 8192, 202048},
    {"edge: 4,097 outputs, one live output in the last threadgroup", 2048, 4097},
};

typedef struct {
    const char *name;
    uint32_t full_in, k_off, k_cnt, out, x_row_stride, x_elem_off;
} kslice;

static const kslice kslices[] = {
    {"GLM-5.3 Flash shared down, a pair's half", 2048, 1024, 1024, 4096, 1024, 0},
    {"GLM-5.3 Flash attention output, a pair's heads", 16384, 8192, 8192, 4096, 16384, 8192},
    {"a 256-wide K slice", 2048, 1792, 256, 4096, 256, 0},
};

typedef struct {
    const char *name;
    bool old_tok, r8, grid, rows, entry;
} arm;

static const arm arms[] = {
    {"tok", true, false, false, false, false},
    {"tok/r8", true, true, false, false, false},
    {"grid", false, false, true, false, false},
    {"rows", false, false, false, true, false},
    {"entry", false, false, false, false, true},
};

enum { N_ARMS = sizeof(arms) / sizeof(arms[0]) };

typedef struct {
    size_t differing, first;
    uint32_t got, want;
    bool call_failed, overrun, store_refused;
} outcome;

static uint32_t g_rng = 0x2545f491u;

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
        printf("FAIL q8 rows: %s\n", what);
        fflush(stdout);
        exit(1);
    }
}

static void set_arm(const arm *a) {
    setenv("DS4_CORE_NAX_MIN_ROWS", "32", 1);
    if (a && (a->old_tok || a->grid)) setenv("DS4_METAL_DISABLE_Q8_ROWS_REGS", "1", 1);
    else unsetenv("DS4_METAL_DISABLE_Q8_ROWS_REGS");
    if (a && a->grid) setenv("DS4_METAL_DISABLE_Q8_EXACT_ROWS_TABLE", "1", 1);
    else unsetenv("DS4_METAL_DISABLE_Q8_EXACT_ROWS_TABLE");
    ds4_gpu_test_set_flags(a && a->rows ? DS4_GPU_TEST_Q8_ROWS_EVERY_SHAPE : 0u);
    if (a && a->r8) setenv("DS4_VERIFY_ROWS_R8", "1", 1);
    else unsetenv("DS4_VERIFY_ROWS_R8");
    ds4_gpu_set_rows_r8(a && a->r8);
}

static bool calls_entry(const arm *a) {
    return a && (a->grid || a->entry);
}

static int arm_call(const arm *a, ds4_gpu_tensor *y, ds4_gpu_tensor *x, const void *model, uint64_t bytes,
                    const shape *s, uint32_t rows) {
    return calls_entry(a)
        ? ds4_gpu_matmul_q8_0_decode_rows_exact_tensor(y, model, bytes, 0, s->in, s->out, x, rows)
        : ds4_gpu_matmul_q8_0_tensor(y, model, bytes, 0, s->in, s->out, x, rows);
}

static int kslice_call(ds4_gpu_tensor *y, ds4_gpu_tensor *x, const void *model, uint64_t bytes, const kslice *k,
                       uint32_t rows) {
    return rows == 1u
        ? ds4_gpu_matmul_q8_0_kslice_tensor(y, model, bytes, 0, k->full_in, k->k_off, k->k_cnt, k->out, x,
                                            k->x_elem_off)
        : ds4_gpu_matmul_q8_0_kslice_tok_tensor(y, model, bytes, 0, k->full_in, k->k_off, k->k_cnt, k->out, x,
                                                k->x_elem_off, k->x_row_stride, rows);
}

static void poison(ds4_gpu_tensor *t, size_t floats) {
    uint32_t *p = ds4_gpu_tensor_contents(t);
    for (size_t i = 0; i < floats; i++) p[i] = poison_bits;
}

static void compare(outcome *o, ds4_gpu_tensor *got_t, ds4_gpu_tensor *want_t, size_t floats) {
    const uint32_t *got = ds4_gpu_tensor_contents(got_t);
    const uint32_t *want = ds4_gpu_tensor_contents(want_t);
    for (size_t i = 0; i < floats; i++) {
        if (got[i] == want[i]) continue;
        if (!o->differing) {
            o->first = i;
            o->got = got[i];
            o->want = want[i];
        }
        o->differing++;
    }
    for (size_t i = floats; i < floats + GUARD; i++) if (got[i] != poison_bits) o->overrun = true;
}

static bool exact(const outcome *o) {
    return !o->differing && !o->call_failed && !o->overrun && !o->store_refused;
}

static void report(const outcome *o, const char *arm_name, const char *path, uint32_t out) {
    if (exact(o)) {
        printf(" %s%s equal", arm_name, path);
        return;
    }
    if (o->call_failed) printf(" %s%s call-refused", arm_name, path);
    if (o->overrun) printf(" %s%s wrote-past-rows", arm_name, path);
    if (o->store_refused) printf(" %s%s bf16-store-not-taken", arm_name, path);
    if (o->differing)
        printf(" %s%s differs(%zu floats, first row %zu output %zu got=%08x want=%08x)", arm_name, path,
               o->differing, o->first / out, o->first % out, o->got, o->want);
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

static ds4_gpu_tensor *row_view(ds4_gpu_tensor *t, uint64_t first_float, uint64_t floats) {
    return ds4_gpu_tensor_view(t, first_float * sizeof(float), floats * sizeof(float));
}

static int one_row(ds4_gpu_tensor *y, ds4_gpu_tensor *x, const void *model, uint64_t bytes, uint64_t w_off,
                   const shape *s, uint32_t row, bool rounded) {
    ds4_gpu_tensor *xr = row_view(x, (uint64_t)row * s->in, s->in);
    ds4_gpu_tensor *yr = row_view(y, (uint64_t)row * s->out, s->out);
    if (rounded) ds4_gpu_core_store_bf16_begin();
    int ok = xr && yr && ds4_gpu_matmul_q8_0_tensor(yr, model, bytes, w_off, s->in, s->out, xr, 1);
    if (rounded && !ds4_gpu_core_store_bf16_end()) ok = ok && ds4_gpu_core_quantize(yr, s->out, 1, DS4_GPU_ACT_BF16);
    ds4_gpu_tensor_free(xr);
    ds4_gpu_tensor_free(yr);
    return ok;
}

static outcome check_shape_arm(const arm *a, ds4_gpu_tensor *y, ds4_gpu_tensor *ref, ds4_gpu_tensor *x,
                               const void *model, uint64_t bytes, const shape *s, uint32_t rows, bool rounded) {
    outcome o = {0};
    const size_t floats = (size_t)rows * s->out;
    set_arm(a);
    poison(y, floats + GUARD);
    if (!ds4_gpu_begin_commands()) {
        o.call_failed = true;
        return o;
    }
    if (rounded) ds4_gpu_core_store_bf16_begin();
    int ok = arm_call(a, y, x, model, bytes, s, rows);
    const int taken = rounded ? ds4_gpu_core_store_bf16_end() : 1;
    if (!taken && calls_entry(a)) ok = ok && ds4_gpu_core_quantize(y, s->out, rows, DS4_GPU_ACT_BF16);
    if (!ds4_gpu_end_commands() || !ok || !ds4_gpu_synchronize()) {
        o.call_failed = true;
        return o;
    }
    if (!taken && !calls_entry(a)) o.store_refused = true;
    compare(&o, y, ref, floats);
    return o;
}

static int timed_call(const arm *a, ds4_gpu_tensor *y, ds4_gpu_tensor *x, const void *model, uint64_t bytes,
                      const shape *s, const kslice *k, uint32_t rows) {
    return k ? kslice_call(y, x, model, bytes, k, rows) : arm_call(a, y, x, model, bytes, s, rows);
}

static double time_call(const arm *a, ds4_gpu_tensor *y, ds4_gpu_tensor *x, const void *model, uint64_t bytes,
                        const shape *s, const kslice *k, uint32_t rows) {
    double ms[TIMED_BATCHES];
    set_arm(a);
    for (int b = -1; b < TIMED_BATCHES; b++) {
        const double t0 = now_ms();
        if (!ds4_gpu_begin_commands()) return NAN;
        for (int c = 0; c < TIMED_CALLS; c++)
            if (!timed_call(a, y, x, model, bytes, s, k, rows)) return NAN;
        if (!ds4_gpu_end_commands()) return NAN;
        if (b >= 0) ms[b] = (now_ms() - t0) / TIMED_CALLS;
    }
    qsort(ms, TIMED_BATCHES, sizeof(ms[0]), compare_double);
    return ms[TIMED_BATCHES / 2] * 1000.0;
}

static void time_rows(const char *what, ds4_gpu_tensor *y, ds4_gpu_tensor *x, const void *model, uint64_t bytes,
                      const shape *s, const kslice *k) {
    const double single = time_call(NULL, y, x, model, bytes, s, k, 1);
    for (uint32_t rows = 2; rows <= RMAX; rows++) {
        printf("q8 rows time %s rows=%u: one row %.2f us", what, rows, single);
        const double tok = time_call(&arms[0], y, x, model, bytes, s, k, rows);
        printf(", tok %.2f us", tok);
        for (int a = 1; a < N_ARMS; a++) {
            if (k && (calls_entry(&arms[a]) || arms[a].r8)) continue;
            const double t = time_call(&arms[a], y, x, model, bytes, s, k, rows);
            printf(", %s %.2f us (%.2fx)", arms[a].name, t, tok / t);
        }
        printf("\n");
        fflush(stdout);
    }
}

static bool run_shape(const shape *s, ds4_gpu_tensor *x, ds4_gpu_tensor *y, ds4_gpu_tensor *ref,
                      const void *model, uint64_t bytes) {
    bool arm_exact[N_ARMS];
    for (int a = 0; a < N_ARMS; a++) arm_exact[a] = true;
    for (uint32_t rows = 1; rows <= RMAX; rows++) {
        const shape ref_shape = {s->name, s->in, s->out + (rows == 1u ? s->out & 1u : 0u)};
        printf("q8 rows %s (%u -> %u) rows=%u:", s->name, s->in, s->out, rows);
        for (int rounded = 0; rounded < 2; rounded++) {
            set_arm(NULL);
            poison(ref, (size_t)rows * s->out + GUARD);
            require(ds4_gpu_begin_commands(), "reference batch");
            for (uint32_t r = 0; r < rows; r++)
                require(one_row(ref, x, model, bytes, 0, &ref_shape, r, rounded), "one-row call");
            require(ds4_gpu_end_commands() && ds4_gpu_synchronize(), "reference batch end");
            for (int a = 0; a < N_ARMS; a++) {
                const outcome o = check_shape_arm(&arms[a], y, ref, x, model, bytes, s, rows, rounded);
                report(&o, arms[a].name, rounded ? "-bf16" : "", s->out);
                arm_exact[a] = arm_exact[a] && exact(&o);
            }
        }
        printf("\n");
        fflush(stdout);
    }
    char what[192];
    snprintf(what, sizeof(what), "%s (%u -> %u)", s->name, s->in, s->out);
    time_rows(what, y, x, model, bytes, s, NULL);
    bool all = true;
    printf("q8 rows %s (%u -> %u): exact at every row count:", s->name, s->in, s->out);
    for (int a = 0; a < N_ARMS; a++) {
        if (arm_exact[a]) printf(" %s", arms[a].name);
        all = all && arm_exact[a];
    }
    printf("; not:");
    for (int a = 0; a < N_ARMS; a++) if (!arm_exact[a]) printf(" %s", arms[a].name);
    printf("\n");
    fflush(stdout);
    return all;
}

static bool run_kslice(const kslice *k, ds4_gpu_tensor *x, ds4_gpu_tensor *y, ds4_gpu_tensor *ref,
                       const void *model, uint64_t bytes) {
    bool arm_exact[N_ARMS];
    for (int a = 0; a < N_ARMS; a++) arm_exact[a] = true;
    for (uint32_t rows = 2; rows <= RMAX; rows++) {
        printf("q8 rows K slice %s (%u of %u -> %u) rows=%u:", k->name, k->k_cnt, k->full_in, k->out, rows);
        set_arm(NULL);
        poison(ref, (size_t)rows * k->out + GUARD);
        require(ds4_gpu_begin_commands(), "K slice reference batch");
        for (uint32_t r = 0; r < rows; r++) {
            ds4_gpu_tensor *yr = row_view(ref, (uint64_t)r * k->out, k->out);
            require(yr && ds4_gpu_matmul_q8_0_kslice_tensor(yr, model, bytes, 0, k->full_in, k->k_off, k->k_cnt,
                                                            k->out, x, k->x_elem_off + (uint64_t)r * k->x_row_stride),
                    "one-row K slice call");
            ds4_gpu_tensor_free(yr);
        }
        require(ds4_gpu_end_commands() && ds4_gpu_synchronize(), "K slice reference batch end");
        for (int a = 0; a < N_ARMS; a++) {
            if (calls_entry(&arms[a])) continue;
            outcome o = {0};
            set_arm(&arms[a]);
            poison(y, (size_t)rows * k->out + GUARD);
            if (!kslice_call(y, x, model, bytes, k, rows) ||
                !ds4_gpu_synchronize()) o.call_failed = true;
            else compare(&o, y, ref, (size_t)rows * k->out);
            report(&o, arms[a].name, "", k->out);
            arm_exact[a] = arm_exact[a] && exact(&o);
        }
        printf("\n");
        fflush(stdout);
    }
    char what[192];
    snprintf(what, sizeof(what), "K slice %s (%u of %u -> %u)", k->name, k->k_cnt, k->full_in, k->out);
    time_rows(what, y, x, model, bytes, NULL, k);
    bool all = true;
    printf("q8 rows K slice %s: exact at every row count:", k->name);
    for (int a = 0; a < N_ARMS; a++) {
        if (arm_exact[a]) printf(" %s", arms[a].name);
        all = all && arm_exact[a];
    }
    printf("; not:");
    for (int a = 0; a < N_ARMS; a++) if (!arm_exact[a]) printf(" %s", arms[a].name);
    printf("\n");
    fflush(stdout);
    return all;
}

enum {
    PAIR_IN = 2560, PAIR_QKV = 10240, PAIR_GATE = 6144, PAIR_POOL = 8, PAIR_LAYERS = 34, PAIR_BATCHES = 7,
    PAIR_WINDOW = 16
};

typedef enum {
    PAIR_ENGINE, PAIR_SEQUENTIAL, PAIR_QKV_ALONE, PAIR_GATE_ALONE, PAIR_KERNEL, PAIR_FIX, PAIR_FORMS
} pair_form;

static const char *const pair_form_names[PAIR_FORMS] = {
    "engine", "sequential", "qkv alone", "gate alone", "pair kernel", "fix",
};

static const shape pair_qkv = {"Qwen3.8 delta-net qkv", PAIR_IN, PAIR_QKV};
static const shape pair_gate = {"Qwen3.8 delta-net gate", PAIR_IN, PAIR_GATE};

typedef struct {
    const void *model;
    uint64_t bytes;
    ds4_gpu_tensor *x0, *zero, *x, *yq, *yg, *both, *sq, *sg, *refq, *refg;
    uint32_t next_slot;
} pair_bench;

static bool pair_rows_timing(void) {
    const char *e = getenv("QWEN4_PAIR_ROWS_TIME");
    return e && strcmp(e, "1") == 0;
}

static uint64_t matrix_bytes(const shape *s) {
    return (uint64_t)s->in / 32u * BLOCK_BYTES * s->out;
}

static uint64_t pair_qkv_offset(uint32_t slot) {
    return (uint64_t)slot * (matrix_bytes(&pair_qkv) + matrix_bytes(&pair_gate));
}

static uint64_t pair_gate_offset(uint32_t slot) {
    return pair_qkv_offset(slot) + matrix_bytes(&pair_qkv);
}

static int pair_product(const pair_bench *b, ds4_gpu_tensor *y, uint64_t w_off, const shape *s, uint32_t rows) {
    return ds4_gpu_qwen4_matmul_q8_0_tensor(y, b->model, b->bytes, w_off, s->in, s->out, b->x, rows);
}

static int pair_form_call(const pair_bench *b, pair_form f, uint32_t rows, uint32_t slot) {
    const uint64_t q = pair_qkv_offset(slot), g = pair_gate_offset(slot);
    int ok = 0;
    switch (f) {
    case PAIR_ENGINE:
        ds4_gpu_core_mm_same_input(1);
        ok = pair_product(b, b->yq, q, &pair_qkv, rows) && pair_product(b, b->yg, g, &pair_gate, rows);
        ds4_gpu_core_mm_same_input(0);
        break;
    case PAIR_SEQUENTIAL:
        ok = pair_product(b, b->sq, q, &pair_qkv, rows) && pair_product(b, b->sg, g, &pair_gate, rows);
        break;
    case PAIR_QKV_ALONE:
        ok = pair_product(b, b->yq, q, &pair_qkv, rows);
        break;
    case PAIR_GATE_ALONE:
        ok = pair_product(b, b->yg, g, &pair_gate, rows);
        break;
    case PAIR_KERNEL:
        ok = ds4_gpu_qwen4_q8_pair_tensor(b->yq, b->yg, b->model, b->bytes, q, g, PAIR_IN, PAIR_QKV, PAIR_GATE,
                                          b->x, rows);
        break;
    case PAIR_FIX:
        ok = pair_form_call(b, PAIR_KERNEL, rows, slot) || pair_form_call(b, PAIR_ENGINE, rows, slot);
        break;
    case PAIR_FORMS:
        break;
    }
    return ok;
}

static int pair_layer(const pair_bench *b, pair_form f, uint32_t rows, uint32_t slot) {
    return ds4_gpu_add_tensor(b->x, b->x0, b->zero, rows * PAIR_IN) && pair_form_call(b, f, rows, slot);
}

static bool pair_writes(pair_form f, bool gate) {
    return gate ? f != PAIR_QKV_ALONE : f != PAIR_GATE_ALONE;
}

static ds4_gpu_tensor *pair_out(const pair_bench *b, pair_form f, bool gate) {
    if (f == PAIR_SEQUENTIAL) return gate ? b->sg : b->sq;
    return gate ? b->yg : b->yq;
}

static bool untouched(ds4_gpu_tensor *t, size_t floats) {
    const uint32_t *p = ds4_gpu_tensor_contents(t);
    for (size_t i = 0; i < floats; i++) if (p[i] != poison_bits) return false;
    return true;
}

static void pair_refs(const pair_bench *b, uint32_t rows, uint32_t slot) {
    set_arm(NULL);
    poison(b->refq, (size_t)rows * PAIR_QKV + GUARD);
    poison(b->refg, (size_t)rows * PAIR_GATE + GUARD);
    require(ds4_gpu_begin_commands(), "pair reference batch");
    for (uint32_t r = 0; r < rows; r++)
        require(one_row(b->refq, b->x0, b->model, b->bytes, pair_qkv_offset(slot), &pair_qkv, r, false) &&
                one_row(b->refg, b->x0, b->model, b->bytes, pair_gate_offset(slot), &pair_gate, r, false),
                "pair one-row call");
    require(ds4_gpu_end_commands() && ds4_gpu_synchronize(), "pair reference batch end");
}

static bool pair_check(const pair_bench *b, pair_form f, uint32_t rows, uint32_t slot) {
    const shape *s[2] = {&pair_qkv, &pair_gate};
    ds4_gpu_tensor *ref[2] = {b->refq, b->refg};
    for (int k = 0; k < 2; k++) poison(pair_out(b, f, k), (size_t)rows * s[k]->out + GUARD);
    poison(b->x, (size_t)rows * PAIR_IN);
    require(ds4_gpu_begin_commands(), "pair form batch");
    const int took = pair_layer(b, f, rows, slot);
    require(ds4_gpu_end_commands() && ds4_gpu_synchronize(), "pair form batch end");
    if (!took && f == PAIR_KERNEL) {
        const bool kept = untouched(b->yq, (size_t)rows * PAIR_QKV + GUARD) &&
                          untouched(b->yg, (size_t)rows * PAIR_GATE + GUARD);
        printf(" %s %s", pair_form_names[f], kept ? "refused, outputs untouched" : "refused and wrote its outputs");
        return kept;
    }
    bool ok = true;
    for (int k = 0; k < 2; k++) {
        if (!pair_writes(f, k)) continue;
        outcome o = {0};
        if (took) compare(&o, pair_out(b, f, k), ref[k], (size_t)rows * s[k]->out);
        else o.call_failed = true;
        report(&o, pair_form_names[f], k ? " gate" : " qkv", s[k]->out);
        ok = ok && exact(&o);
    }
    return ok;
}

static double pair_time(pair_bench *b, pair_form f, uint32_t rows) {
    double us[PAIR_BATCHES];
    for (int k = -1; k < PAIR_BATCHES; k++) {
        const double t0 = now_ms();
        if (!ds4_gpu_begin_commands()) return NAN;
        int ok = 1;
        for (uint32_t layer = 0; ok && layer < PAIR_LAYERS; layer++) {
            ok = pair_layer(b, f, rows, b->next_slot);
            b->next_slot = (b->next_slot + 1u) % PAIR_POOL;
        }
        if (!ds4_gpu_end_commands() || !ok) return NAN;
        if (k >= 0) us[k] = (now_ms() - t0) * 1000.0 / PAIR_LAYERS;
    }
    qsort(us, PAIR_BATCHES, sizeof(us[0]), compare_double);
    return us[PAIR_BATCHES / 2];
}

static int run_pair_rows(const void *model, uint64_t bytes) {
    require(pair_qkv_offset(PAIR_POOL) <= bytes, "pair weight pool inside the weights");
    const uint64_t xf = (uint64_t)RMAX * PAIR_IN;
    const uint64_t qf = (uint64_t)RMAX * PAIR_QKV + GUARD, gf = (uint64_t)RMAX * PAIR_GATE + GUARD;
    pair_bench b = {.model = model, .bytes = bytes};
    b.x0 = ds4_gpu_tensor_alloc_managed(xf * sizeof(float));
    b.zero = ds4_gpu_tensor_alloc_managed(xf * sizeof(float));
    b.x = ds4_gpu_tensor_alloc_managed(xf * sizeof(float));
    b.yq = ds4_gpu_tensor_alloc_managed(qf * sizeof(float));
    b.yg = ds4_gpu_tensor_alloc_managed(gf * sizeof(float));
    b.both = ds4_gpu_tensor_alloc_managed((qf + gf) * sizeof(float));
    b.refq = ds4_gpu_tensor_alloc_managed(qf * sizeof(float));
    b.refg = ds4_gpu_tensor_alloc_managed(gf * sizeof(float));
    b.sq = b.both ? row_view(b.both, 0, qf) : NULL;
    b.sg = b.both ? row_view(b.both, qf, gf) : NULL;
    require(b.x0 && b.zero && b.x && b.yq && b.yg && b.both && b.refq && b.refg && b.sq && b.sg,
            "pair tensor allocation");
    float *xh = ds4_gpu_tensor_contents(b.x0);
    for (uint64_t i = 0; i < xf; i++) xh[i] = random_unit() * 2.5f;
    require(ds4_gpu_tensor_fill_f32(b.zero, 0.0f, xf), "pair zero rows");
    set_arm(NULL);
    ds4_gpu_set_verify_rows_exact(PAIR_WINDOW);

    bool all = true;
    for (uint32_t rows = 2; rows <= RMAX; rows++) {
        const uint32_t slot = rows % PAIR_POOL;
        pair_refs(&b, rows, slot);
        printf("pair rows check rows=%u (weights copy %u):", rows, slot);
        for (int f = 0; f < PAIR_FORMS; f++) all = pair_check(&b, (pair_form)f, rows, slot) && all;
        printf("\n");
        fflush(stdout);
    }
    if (all) {
        printf("pair rows: %s %u -> %u and %s %u -> %u, Q8_0, verify cap %u; us a pair, %u pairs a batch each after "
               "an add writing its activations, weights rotated through %u copies, median of %u batches; "
               "DS4_METAL_ENCODER_TIMELINE %s\n", pair_qkv.name, PAIR_IN, PAIR_QKV, pair_gate.name, PAIR_IN, PAIR_GATE,
               PAIR_WINDOW, PAIR_LAYERS, PAIR_POOL, PAIR_BATCHES,
               getenv("DS4_METAL_ENCODER_TIMELINE")
                   ? "set (an encoder a dispatch where stderr says ds4: encoder timeline ->)"
                   : "unset (one serial encoder)");
        for (uint32_t rows = 2; rows <= RMAX; rows++) {
            printf("pair rows: rows %u:", rows);
            for (int f = 0; f < PAIR_FORMS; f++) {
                const double us = pair_time(&b, (pair_form)f, rows);
                printf("%s %s ", f ? "," : "", pair_form_names[f]);
                if (isnan(us)) printf("-");
                else printf("%.2f us", us);
            }
            printf("\n");
            fflush(stdout);
        }
    }
    ds4_gpu_set_verify_rows_exact(0u);
    ds4_gpu_tensor *ts[] = {b.sg, b.sq, b.refg, b.refq, b.both, b.yg, b.yq, b.x, b.zero, b.x0};
    for (size_t i = 0; i < sizeof(ts) / sizeof(ts[0]); i++) ds4_gpu_tensor_free(ts[i]);
    if (!all) {
        printf("FAIL q8 rows: a qkv+gate pair form is not the one-row call's bits (the check lines above name it)\n");
        return 1;
    }
    printf("pair rows: every form equal to the one-row call at 2-%u rows PASS\n", RMAX);
    return 0;
}

static uint32_t check_q8_rows_heads_and_b16(const void *model, uint64_t bytes, uint64_t in_max, uint64_t out_max) {
    static const shape check_shapes[] = {
        {"Qwen3.8 head", 2560, 248320},
        {"HY4 head", 3072, 120832},
        {"GLM-5.3 head", 4096, 154880},
        {"V4.1 head", 5120, 129280},
        {"Muse head", 8192, 202048},
        {"HY4 swa out", 16384, 3072},
        {"edge odd out", 2048, 4097},
    };
    const uint32_t check_rows[] = {4u, 8u, 9u, 12u, 16u};
    const char *const arm_names[] = {"default", "no_cohort", "no_packed"};
    ds4_gpu_tensor *x16 = ds4_gpu_tensor_alloc_managed(16ull * in_max * sizeof(float));
    ds4_gpu_tensor *y16 = ds4_gpu_tensor_alloc_managed((16ull * out_max + GUARD) * sizeof(float));
    ds4_gpu_tensor *r16 = ds4_gpu_tensor_alloc_managed((16ull * out_max + GUARD) * sizeof(float));
    require(x16 && y16 && r16, "b16 check tensor allocation");
    float *xh = ds4_gpu_tensor_contents(x16);
    for (uint64_t i = 0; i < 16ull * in_max; i++) xh[i] = random_unit() * 2.5f;

    uint32_t fails = 0;
    for (size_t si = 0; si < sizeof(check_shapes) / sizeof(check_shapes[0]); si++) {
        const shape *s = &check_shapes[si];
        for (size_t ri = 0; ri < sizeof(check_rows) / sizeof(check_rows[0]); ri++) {
            const uint32_t rows = check_rows[ri];
            const size_t floats = (size_t)rows * s->out;
            for (int rounded = 0; rounded < 2; rounded++) {
                if (s->out > 65536u && rounded && rows != 8u && rows != 16u) continue;
                set_arm(NULL);
                poison(r16, floats + GUARD);
                require(ds4_gpu_begin_commands(), "b16 ref begin");
                for (uint32_t r = 0; r < rows; r++)
                    require(one_row(r16, x16, model, bytes, 0, s, r, rounded), "b16 one_row");
                require(ds4_gpu_end_commands() && ds4_gpu_synchronize(), "b16 ref end");
                for (int ai = 0; ai < 3; ai++) {
                    outcome o = {0};
                    unsetenv("DS4_METAL_DISABLE_Q8_ROWS_REGS");
                    unsetenv("DS4_METAL_DISABLE_Q8_EXACT_ROWS_TABLE");
                    unsetenv("DS4_VERIFY_ROWS_R8");
                    ds4_gpu_set_rows_r8(false);
                    ds4_gpu_test_set_flags(DS4_GPU_TEST_Q8_ROWS_EVERY_SHAPE);
                    if (ai == 1) setenv("DS4_METAL_DISABLE_Q8_ROWS_COHORT", "1", 1);
                    else unsetenv("DS4_METAL_DISABLE_Q8_ROWS_COHORT");
                    if (ai == 2) setenv("DS4_METAL_DISABLE_Q8_ROWS_PACKED", "1", 1);
                    else unsetenv("DS4_METAL_DISABLE_Q8_ROWS_PACKED");
                    poison(y16, floats + GUARD);
                    if (!ds4_gpu_begin_commands()) { o.call_failed = true; }
                    else {
                        if (rounded) ds4_gpu_core_store_bf16_begin();
                        const int ok = ds4_gpu_matmul_q8_0_tensor(y16, model, bytes, 0, s->in, s->out, x16, rows);
                        const int taken = rounded ? ds4_gpu_core_store_bf16_end() : 1;
                        if (!ds4_gpu_end_commands() || !ok || !ds4_gpu_synchronize()) o.call_failed = true;
                        else {
                            if (!taken) o.store_refused = true;
                            compare(&o, y16, r16, floats);
                        }
                    }
                    if (!exact(&o)) {
                        printf("FAIL q8 rows b16 %s (%u->%u) rows=%u %s%s:", s->name, s->in, s->out, rows,
                               arm_names[ai], rounded ? "-bf16" : "");
                        report(&o, arm_names[ai], rounded ? "-bf16" : "", s->out);
                        printf("\n");
                        fflush(stdout);
                        fails++;
                    }
                }
            }
        }
    }
    unsetenv("DS4_METAL_DISABLE_Q8_ROWS_COHORT");
    unsetenv("DS4_METAL_DISABLE_Q8_ROWS_PACKED");
    set_arm(NULL);
    ds4_gpu_tensor_free(r16);
    ds4_gpu_tensor_free(y16);
    ds4_gpu_tensor_free(x16);
    return fails;
}

int main(void) {
    uint64_t weight_bytes = 0, in_max = 0, out_max = 0;
    for (size_t i = 0; i < sizeof(shapes) / sizeof(shapes[0]); i++) {
        const uint64_t ref_out = shapes[i].out + (shapes[i].out & 1u);
        const uint64_t b = (uint64_t)shapes[i].in / 32u * BLOCK_BYTES * ref_out;
        if (b > weight_bytes) weight_bytes = b;
        if (shapes[i].in > in_max) in_max = shapes[i].in;
        if (shapes[i].out > out_max) out_max = shapes[i].out;
    }
    for (size_t i = 0; i < sizeof(kslices) / sizeof(kslices[0]); i++) {
        const uint64_t b = (uint64_t)kslices[i].full_in / 32u * BLOCK_BYTES * kslices[i].out;
        const uint64_t xs = kslices[i].x_elem_off + (uint64_t)(RMAX - 1u) * kslices[i].x_row_stride + kslices[i].k_cnt;
        if (b > weight_bytes) weight_bytes = b;
        if (xs > (uint64_t)RMAX * in_max) in_max = (xs + RMAX - 1u) / RMAX;
    }
    const uint64_t page = (uint64_t)getpagesize();
    const uint64_t bytes = (weight_bytes + page - 1u) / page * page;
    void *model = NULL;
    require(posix_memalign(&model, page, bytes) == 0, "weight allocation");
    uint8_t *w = model;
    for (uint64_t b = 0; b + BLOCK_BYTES <= bytes; b += BLOCK_BYTES) {
        const _Float16 d = (_Float16)(0.002f + 0.018f * (0.5f + 0.5f * random_unit()));
        memcpy(w + b, &d, sizeof(d));
        for (int j = 0; j < 32; j++) w[b + 2 + j] = (uint8_t)(int8_t)((int)(next_random() % 255u) - 127);
    }

    require(ds4_gpu_init(), "Metal init");
    require(ds4_gpu_set_model_map(model, bytes), "model map");
    if (pair_rows_timing()) {
        const int rc = run_pair_rows(model, bytes);
        ds4_gpu_cleanup();
        free(model);
        return rc;
    }
    ds4_gpu_tensor *x = ds4_gpu_tensor_alloc_managed((uint64_t)RMAX * in_max * sizeof(float));
    ds4_gpu_tensor *y = ds4_gpu_tensor_alloc_managed(((uint64_t)RMAX * out_max + GUARD) * sizeof(float));
    ds4_gpu_tensor *ref = ds4_gpu_tensor_alloc_managed(((uint64_t)RMAX * out_max + GUARD) * sizeof(float));
    require(x && y && ref, "tensor allocation");
    float *xh = ds4_gpu_tensor_contents(x);
    for (uint64_t i = 0; i < (uint64_t)RMAX * in_max; i++) xh[i] = random_unit() * 2.5f;

    uint32_t failed = 0;
    failed += check_q8_rows_heads_and_b16(model, bytes, in_max, out_max);
    for (size_t i = 0; i < sizeof(shapes) / sizeof(shapes[0]); i++)
        failed += !run_shape(&shapes[i], x, y, ref, model, bytes);
    for (size_t i = 0; i < sizeof(kslices) / sizeof(kslices[0]); i++)
        failed += !run_kslice(&kslices[i], x, y, ref, model, bytes);
    {
        const shape hy4_rb = {"HY4 q_a", 3072, 1024};
        setenv("DS4_METAL_DISABLE_Q8_EXACT_ROWS_DEFAULT_TOK", "1", 1);
        for (uint32_t rows = 2u; rows <= 7u; rows += 5u) {
            set_arm(NULL);
            poison(ref, (size_t)rows * hy4_rb.out + GUARD);
            require(ds4_gpu_begin_commands(), "rollback ref batch");
            for (uint32_t r = 0; r < rows; r++)
                require(one_row(ref, x, model, bytes, 0, &hy4_rb, r, false), "rollback one-row");
            require(ds4_gpu_end_commands() && ds4_gpu_synchronize(), "rollback ref end");
            const outcome o = check_shape_arm(&arms[4], y, ref, x, model, bytes, &hy4_rb, rows, false);
            if (!exact(&o)) {
                printf("FAIL q8 rows rollback default_tok rows=%u\n", rows);
                failed++;
            }
        }
        unsetenv("DS4_METAL_DISABLE_Q8_EXACT_ROWS_DEFAULT_TOK");
    }
    {
        const shape nax8 = {"DFlash q and output", 4096, 4096};
        const uint32_t rows = 8u;
        const size_t floats = (size_t)rows * nax8.out;
        set_arm(NULL);
        poison(ref, floats + GUARD);
        require(ds4_gpu_begin_commands(), "nax8 ref begin");
        for (uint32_t r = 0; r < rows; r++)
            require(one_row(ref, x, model, bytes, 0, &nax8, r, false), "nax8 one-row");
        require(ds4_gpu_end_commands() && ds4_gpu_synchronize(), "nax8 ref end");
        unsetenv("DS4_CORE_NAX_MIN_ROWS");
        poison(y, floats + GUARD);
        require(ds4_gpu_begin_commands() &&
                ds4_gpu_matmul_q8_0_tensor(y, model, bytes, 0, nax8.in, nax8.out, x, rows) &&
                ds4_gpu_end_commands() && ds4_gpu_synchronize(), "nax8 default call");
        const float *yf = ds4_gpu_tensor_contents(y);
        const float *rf = ds4_gpu_tensor_contents(ref);
        const uint32_t *yu = ds4_gpu_tensor_contents(y);
        bool def_guard = true;
        for (size_t i = floats; i < floats + GUARD; i++) if (yu[i] != poison_bits) def_guard = false;
        if (!def_guard || memcmp(yf, rf, floats * sizeof(float)) != 0) {
            printf("FAIL q8 rows default tok8 exact: guard=%d\n", def_guard);
            failed++;
        }
        setenv("DS4_CORE_NAX_MIN_ROWS", "8", 1);
        poison(y, floats + GUARD);
        require(ds4_gpu_begin_commands() &&
                ds4_gpu_matmul_q8_0_tensor(y, model, bytes, 0, nax8.in, nax8.out, x, rows) &&
                ds4_gpu_end_commands() && ds4_gpu_synchronize(), "nax8 forced call");
        unsetenv("DS4_CORE_NAX_MIN_ROWS");
        bool guard_ok = true, close_ok = true, differs = false;
        for (size_t i = floats; i < floats + GUARD; i++) if (yu[i] != poison_bits) guard_ok = false;
        for (uint32_t r = 0; r < rows && close_ok; r++) {
            double mag = 0.0;
            for (uint32_t o = 0; o < nax8.out; o++) mag = fmax(mag, fabs((double)rf[(size_t)r * nax8.out + o]));
            for (uint32_t o = 0; o < nax8.out; o++) {
                const float gv = yf[(size_t)r * nax8.out + o], rv = rf[(size_t)r * nax8.out + o];
                if (!isfinite(gv) || fabs((double)gv - rv) > mag / 1024.0 + 1.0e-6) { close_ok = false; break; }
                if (gv != rv) differs = true;
            }
        }
        if (!guard_ok || !close_ok || (ds4_gpu_device_is_m5_apple_silicon() && !differs)) {
            printf("FAIL q8 rows forced nax8: guard=%d close=%d differs=%d\n", guard_ok, close_ok, differs);
            failed++;
        }
    }
    set_arm(NULL);
    unsetenv("DS4_CORE_NAX_MIN_ROWS");

    ds4_gpu_tensor_free(ref);
    ds4_gpu_tensor_free(y);
    ds4_gpu_tensor_free(x);
    ds4_gpu_cleanup();
    free(model);
    if (failed) {
        printf("FAIL q8 rows: %u of %zu shapes have an arm that is not the one-row call's bits "
               "(the shape lines above name them)\n", failed,
               sizeof(shapes) / sizeof(shapes[0]) + sizeof(kslices) / sizeof(kslices[0]));
        return 1;
    }
    printf("q8 rows: every arm equal to the one-row call at every shape and row count PASS\n");
    return 0;
}

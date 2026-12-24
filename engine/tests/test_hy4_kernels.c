#include <float.h>
#include <math.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>
#include <unistd.h>

static double now_sec(void) {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (double)tv.tv_sec + (double)tv.tv_usec * 1e-6;
}

#include "ds4.h"
#include "ds4_gpu.h"
#include "ds4_gpu_tp.h"
#include "core/ds4_core_moe_exact.h"
#include "models/hy4/ds4_hy4_gpu.h"
#include "muse_arena.h"

bool ds4_log_is_tty(FILE *fp) {
    (void)fp;
    return false;
}

static muse_arena g_arena;

static void require_ok(int ok, const char *what) {
    if (!ok) {
        fprintf(stderr, "%s failed\n", what);
        exit(1);
    }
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

static float *random_f32(uint64_t n, float lo, float hi) {
    float *v = malloc(n * sizeof(float));
    require_ok(v != NULL, "random alloc");
    for (uint64_t i = 0; i < n; i++) v[i] = lo + (hi - lo) * (0.5f * muse_frand() + 0.5f);
    return v;
}

enum { HY4_LAT = 1536, HY4_TOPK = 16, HY4_EXPERTS = 512, HY4_POOL = 20,
       HY4_Q8_0 = 8, HY4_Q4_K = 12, HY4_Q6_K = 14 };
enum { HY4_TAIL_ASYMMETRIC = 3072 };

static int64_t compact_test_term(uint32_t i, uint32_t slot) {
    const int64_t limit = INT64_C(1) << 62;
    const int64_t half_ulp = INT64_C(1) << 39;
    switch (i % 13u) {
    case 0: return limit;
    case 1: return -limit;
    case 2: return slot < 8u ? limit : -limit;
    case 3: return slot < 7u ? limit : slot == 7u ? 1 : slot < 15u ? -limit : 0;
    case 4: return slot < 7u ? -limit : slot == 7u ? -1 : slot < 15u ? limit : 0;
    case 5: return slot < 2u ? limit : slot == 2u ? half_ulp : slot == 3u ? -1 : 0;
    case 6: return slot < 2u ? limit : slot == 2u ? half_ulp : 0;
    case 7: return slot < 2u ? limit : slot == 2u ? half_ulp : slot == 3u ? 1 : 0;
    case 8: return slot < 2u ? -limit : slot == 2u ? -half_ulp : slot == 3u ? -1 : 0;
    case 9: return slot < 2u ? limit : slot == 2u ? 3 * half_ulp : 0;
    case 10: return slot < 2u ? limit : slot == 2u ? -1 : 0;
    case 11: return slot < 2u ? -limit : 0;
    default: return (int64_t)(slot + 1u) * 131071 - (INT64_C(1) << 34);
    }
}

static void compact_test_put(uint8_t *row, uint32_t dim, uint32_t i, __int128 q) {
    const uint64_t low = (uint64_t)q;
    const int8_t high = (int8_t)((q - (__int128)low) / ((__int128)1 << 64));
    memcpy(row + (uint64_t)i * sizeof(low), &low, sizeof(low));
    memcpy(row + (uint64_t)dim * sizeof(low) + i, &high, sizeof(high));
}

static void test_compact_exact_add(void) {
    enum { ROWS = 3, DIM = 9, N = ROWS * DIM };
    const uint64_t stride = ds4_moe_exact_compact_row_bytes(DIM), bytes = ROWS * stride + sizeof(uint64_t);
    uint8_t *part_h = malloc(bytes), *got_h = malloc(bytes), *want_h = malloc(bytes);
    require_ok(part_h && got_h && want_h && stride == 88u, "compact odd-dimension test buffers");
    ds4_gpu_tensor *sum = poisoned(bytes), *part = poisoned(bytes);
    ds4_gpu_tensor *f32 = poisoned((N + 1u) * sizeof(float)), *old = poisoned(N * sizeof(int64_t));
    ds4_gpu_tensor *old_f32 = poisoned(N * sizeof(float));
    ds4_gpu_tensor *unaligned_compact = ds4_gpu_tensor_view(part, 4u, ROWS * stride);
    ds4_gpu_tensor *unaligned_f32 = ds4_gpu_tensor_view(f32, 1u, N * sizeof(float));
    require_ok(unaligned_compact && unaligned_f32, "misaligned exact test views");
    require_ok(!ds4_gpu_core_moe_exact_add_compact_tensor(sum, part, NULL, ROWS, DIM) &&
               !ds4_gpu_core_moe_exact_add_compact_tensor(unaligned_compact, sum, part, ROWS, DIM) &&
               !ds4_gpu_core_moe_exact_add_compact_tensor(sum, part, unaligned_compact, ROWS, DIM) &&
               !ds4_gpu_core_moe_exact_to_f32_compact_tensor(f32, unaligned_compact, ROWS, DIM) &&
               !ds4_gpu_core_moe_exact_to_f32_compact_tensor(unaligned_f32, sum, ROWS, DIM),
               "compact operands must exist and every plane must start at its natural alignment");
    ds4_gpu_tensor_free(unaligned_compact); ds4_gpu_tensor_free(unaligned_f32);
    __int128 want[N] = {0};
    int64_t normal[N];
    memset(want_h, 0xff, bytes);
    for (uint32_t i = 0; i < N; i++) {
        for (uint32_t slot = 0; slot < HY4_TOPK; slot++) want[i] += compact_test_term(i, slot);
        compact_test_put(want_h + i / DIM * stride, DIM, i % DIM, want[i]);
        normal[i] = want[i] >= INT64_MIN && want[i] <= INT64_MAX ? (int64_t)want[i] : 0;
    }
    require_ok(ds4_gpu_tensor_write(old, 0, normal, sizeof(normal)) &&
               ds4_gpu_core_moe_exact_to_f32_tensor(old_f32, old, N), "narrow fixed-point reference");
    float *legacy = download_f32(old_f32, N);
    for (uint32_t world = 1; world <= 3u; world++) {
        memset(part_h, 0xff, bytes);
        for (uint32_t r = 0; r < ROWS; r++) memset(part_h + r * stride, 0, (uint64_t)DIM * 9u);
        require_ok(ds4_gpu_tensor_write(sum, 0, part_h, bytes), "compact zero with poisoned padding");
        for (uint32_t rank = 0; rank < world; rank++) {
            for (uint32_t i = 0; i < N; i++) {
                __int128 q = 0;
                for (uint32_t slot = 0; slot < HY4_TOPK; slot++) {
                    const uint32_t owner = i % 13u < 2u ? world - 1u : slot * world / HY4_TOPK;
                    if (owner == rank) q += compact_test_term(i, slot);
                }
                compact_test_put(part_h + i / DIM * stride, DIM, i % DIM, q);
            }
            require_ok(ds4_gpu_tensor_write(part, 0, part_h, bytes), "compact rank payload");
            require_ok(rank % 2u == 0u ?
                       ds4_gpu_core_moe_exact_add_compact_tensor(sum, sum, part, ROWS, DIM) :
                       ds4_gpu_core_moe_exact_add_compact_tensor(sum, part, sum, ROWS, DIM),
                       "in-place compact rank add");
        }
        require_ok(ds4_gpu_tensor_read(sum, 0, got_h, bytes) && memcmp(got_h, want_h, bytes) == 0,
                   "compact limbs, cancellation and untouched padding against signed int128");
        require_ok(ds4_gpu_core_moe_exact_to_f32_compact_tensor(f32, sum, ROWS, DIM), "compact float conversion");
        float *got = download_f32(f32, N + 1u);
        for (uint32_t i = 0; i < N; i++) {
            const float expect = ldexpf((float)want[i], -40);
            require_ok(memcmp(&got[i], &expect, sizeof(expect)) == 0, "compact float rounds the whole sum once");
            if (want[i] >= INT64_MIN && want[i] <= INT64_MAX)
                require_ok(memcmp(&got[i], &legacy[i], sizeof(got[i])) == 0, "compact in-range float matches legacy bits");
        }
        uint32_t guard;
        memcpy(&guard, got + N, sizeof(guard));
        require_ok(guard == UINT32_MAX, "compact conversion leaves the float guard untouched");
        free(got);
    }
    free(part_h); free(got_h); free(want_h); free(legacy);
    ds4_gpu_tensor_free(sum); ds4_gpu_tensor_free(part); ds4_gpu_tensor_free(f32);
    ds4_gpu_tensor_free(old); ds4_gpu_tensor_free(old_f32);
    printf("  compact fixed-point sum: signed limits, 1–3 ranks, cancellation, rounding and poisoned padding\n");
}

#define HY4_LOUD_ROW_SCALE 40.0f

static const int32_t hy4_pool[HY4_POOL] = { 0, 1, 2, 85, 168, 169, 170, 171, 254, 255,
                                            256, 257, 338, 339, 340, 341, 425, 509, 510, 511 };

static uint64_t fnv64(const void *data, uint64_t bytes) {
    const uint8_t *p = data;
    uint64_t h = 0xcbf29ce484222325ull;
    for (uint64_t i = 0; i < bytes; i++) h = (h ^ p[i]) * 0x100000001b3ull;
    return h;
}

enum { HY4_DIGESTS_MAX = 64, HY4_DIGEST_NAME = 64 };

static struct {
    char name[HY4_DIGEST_NAME];
    uint64_t value;
} g_digests[HY4_DIGESTS_MAX];
static uint32_t g_n_digests;

static void hy4_digest_note(const void *data, uint64_t bytes, const char *fmt, ...) {
    require_ok(g_n_digests < HY4_DIGESTS_MAX, "digest table room");
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(g_digests[g_n_digests].name, HY4_DIGEST_NAME, fmt, ap);
    va_end(ap);
    g_digests[g_n_digests].value = fnv64(data, bytes);
    printf("hy4 digest %s %016llx\n", g_digests[g_n_digests].name,
           (unsigned long long)g_digests[g_n_digests].value);
    g_n_digests++;
}

static int hy4_digests_write(const char *path) {
    FILE *fp = fopen(path, "w");
    if (!fp) {
        fprintf(stderr, "hy4 digests: %s cannot be written\n", path);
        return 1;
    }
    for (uint32_t i = 0; i < g_n_digests; i++)
        fprintf(fp, "%s %016llx\n", g_digests[i].name, (unsigned long long)g_digests[i].value);
    if (fclose(fp) != 0) return 1;
    printf("hy4 digests: %u written to %s\n", g_n_digests, path);
    return 0;
}

static int hy4_digests_compare(const char *path) {
    FILE *fp = fopen(path, "r");
    if (!fp) {
        fprintf(stderr, "FAIL hy4 digests: no reference digests at %s; write them on the reference machine "
                        "with tests/test_hy4_kernels --write-digests %s\n", path, path);
        return 1;
    }
    bool seen[HY4_DIGESTS_MAX] = {false};
    int bad = 0;
    char line[160];
    while (fgets(line, sizeof(line), fp)) {
        char *sp = strrchr(line, ' ');
        if (!sp) continue;
        *sp = '\0';
        const uint64_t want = strtoull(sp + 1, NULL, 16);
        uint32_t i = 0;
        while (i < g_n_digests && strcmp(g_digests[i].name, line) != 0) i++;
        if (i == g_n_digests) {
            fprintf(stderr, "FAIL hy4 digests: the reference has %s, which this run did not compute\n", line);
            bad++;
            continue;
        }
        seen[i] = true;
        if (g_digests[i].value != want) {
            fprintf(stderr, "FAIL hy4 digests: %s is %016llx, the reference's %016llx\n", line,
                    (unsigned long long)g_digests[i].value, (unsigned long long)want);
            bad++;
        }
    }
    fclose(fp);
    for (uint32_t i = 0; i < g_n_digests; i++)
        if (!seen[i]) {
            fprintf(stderr, "FAIL hy4 digests: %s has no reference digest\n", g_digests[i].name);
            bad++;
        }
    if (bad) return 1;
    printf("hy4 digests: all %u equal the reference's bit for bit\n", g_n_digests);
    return 0;
}

typedef struct {
    uint64_t mark, gate, up, down, gate_row, down_row, gate_expert, down_expert;
    uint32_t gate_type, down_type;
    double *gate_d, *up_d, *down_d;
} hy_experts;

typedef struct {
    uint32_t T;
    float *x, *wt;
    float *mwt;
    int32_t *sel;
    ds4_gpu_tensor *gx, *gw, *gs, *gmw;
} hy4_route;

static const char *hy4_type_name(uint32_t type) {
    return type == HY4_Q8_0 ? "Q8_0" : type == HY4_Q4_K ? "Q4_K" : "Q6_K";
}

static uint64_t hy4_arena_rows(uint32_t type, uint64_t rows, uint64_t cols, float scale) {
    double *shadow;
    const uint64_t off = muse_arena_rows(&g_arena, type, rows, cols, &shadow, scale);
    free(shadow);
    return off;
}

static uint64_t hy4_pool_index(int32_t e) {
    uint64_t i = 0;
    while (i < HY4_POOL && hy4_pool[i] != e) i++;
    require_ok(i < HY4_POOL, "a routed expert is in the pool");
    return i;
}

static void hy4_expert_rows(uint64_t off, uint32_t type, double *keep) {
    double *shadow;
    muse_arena_rows_at(&g_arena, off, type, HY4_LAT, HY4_LAT, &shadow, 0.05f);
    memcpy(keep, shadow, (uint64_t)HY4_LAT * HY4_LAT * sizeof(double));
    free(shadow);
}

static hy_experts hy4_experts_make(uint32_t gate_type, uint32_t down_type) {
    const uint64_t L = HY4_LAT, NE = HY4_EXPERTS, per = L * L;
    hy_experts ex;
    ex.mark = g_arena.used;
    ex.gate_type = gate_type;
    ex.down_type = down_type;
    ex.gate_row = muse_arena_rows_bytes(gate_type, 1, L);
    ex.down_row = muse_arena_rows_bytes(down_type, 1, L);
    ex.gate_expert = L * ex.gate_row;
    ex.down_expert = L * ex.down_row;
    ex.gate = muse_arena_alloc(&g_arena, NE * ex.gate_expert);
    ex.up = muse_arena_alloc(&g_arena, NE * ex.gate_expert);
    ex.down = muse_arena_alloc(&g_arena, NE * ex.down_expert);
    ex.gate_d = malloc(HY4_POOL * per * sizeof(double));
    ex.up_d = malloc(HY4_POOL * per * sizeof(double));
    ex.down_d = malloc(HY4_POOL * per * sizeof(double));
    require_ok(ex.gate_d && ex.up_d && ex.down_d, "expert reference alloc");
    for (uint32_t i = 0; i < HY4_POOL; i++) {
        const uint64_t e = (uint64_t)hy4_pool[i];
        hy4_expert_rows(ex.gate + e * ex.gate_expert, gate_type, ex.gate_d + i * per);
        hy4_expert_rows(ex.up + e * ex.gate_expert, gate_type, ex.up_d + i * per);
        hy4_expert_rows(ex.down + e * ex.down_expert, down_type, ex.down_d + i * per);
    }
    return ex;
}

static void hy4_experts_drop(const hy_experts *ex) {
    for (uint32_t i = 0; i < HY4_POOL; i++) {
        const uint64_t e = (uint64_t)hy4_pool[i];
        memset(g_arena.base + ex->gate + e * ex->gate_expert, 0, ex->gate_expert);
        memset(g_arena.base + ex->up + e * ex->gate_expert, 0, ex->gate_expert);
        memset(g_arena.base + ex->down + e * ex->down_expert, 0, ex->down_expert);
    }
    free(ex->gate_d); free(ex->up_d); free(ex->down_d);
    g_arena.used = ex->mark;
}

static hy4_route hy4_route_make_input(uint32_t T, uint32_t in_dim, const int32_t pool[HY4_POOL]) {
    const uint32_t K = HY4_TOPK;
    hy4_route r;
    r.T = T;
    r.x = malloc((uint64_t)T * in_dim * sizeof(float));
    r.wt = malloc((uint64_t)T * K * sizeof(float));
    r.sel = malloc((uint64_t)T * K * sizeof(int32_t));
    r.mwt = malloc((uint64_t)T * K * sizeof(float));
    require_ok(r.x && r.wt && r.sel && r.mwt, "route alloc");
    for (uint32_t t = 0; t < T; t++)
        for (uint32_t i = 0; i < in_dim; i++)
            r.x[(uint64_t)t * in_dim + i] = muse_frand() * (t % 2u == 0u ? HY4_LOUD_ROW_SCALE : 1.0f);
    for (uint32_t t = 0; t < T; t++)
        for (uint32_t k = 0; k < K; k++) {
            r.sel[t * K + k] = pool[(t * 7u + k * 3u) % HY4_POOL];
            r.wt[t * K + k] = 0.02f + (0.5f * muse_frand() + 0.5f) * 0.1f;
        }
    const uint64_t sel_bytes = (uint64_t)T * K * sizeof(int32_t);
    r.gx = upload_f32(r.x, (uint64_t)T * in_dim);
    r.gw = upload_f32(r.wt, (uint64_t)T * K);
    r.gs = ds4_gpu_tensor_alloc(sel_bytes);
    r.gmw = ds4_gpu_tensor_alloc((uint64_t)T * K * sizeof(float));
    require_ok(r.gs && r.gmw && ds4_gpu_tensor_write(r.gs, 0, r.sel, sel_bytes), "selection write");
    return r;
}

static hy4_route hy4_route_make(uint32_t T) {
    return hy4_route_make_input(T, HY4_LAT, hy4_pool);
}

static void hy4_route_free(hy4_route *r) {
    free(r->x); free(r->wt); free(r->sel); free(r->mwt);
    ds4_gpu_tensor_free(r->gx); ds4_gpu_tensor_free(r->gw);
    ds4_gpu_tensor_free(r->gs); ds4_gpu_tensor_free(r->gmw);
}

static void hy4_rank_experts(uint32_t rank, uint32_t world, int32_t *first, int32_t *last) {
    const int32_t per = HY4_EXPERTS / (int32_t)world;
    *first = (int32_t)rank * per;
    *last = rank + 1u == world ? HY4_EXPERTS : *first + per;
}

static void hy4_route_mask(hy4_route *r, int32_t first, int32_t last) {
    const uint64_t slots = (uint64_t)r->T * HY4_TOPK;
    for (uint64_t s = 0; s < slots; s++)
        r->mwt[s] = r->sel[s] >= first && r->sel[s] < last ? r->wt[s] : 0.0f;
    require_ok(ds4_gpu_tensor_write(r->gmw, 0, r->mwt, slots * sizeof(float)), "owned-slot weights write");
}

static void hy4_same_values(const float *part, const float *ref, uint64_t n) {
    for (uint64_t i = 0; i < n; i++)
        require_ok(isfinite(part[i]) && isfinite(ref[i]) && part[i] == ref[i],
                   "a rank's down partial is one machine's with foreign weights zero, value for value");
}

static void hy4_mid_written(const float *mid, uint64_t slots) {
    for (uint64_t i = 0; i < slots * HY4_LAT; i++)
        require_ok(isfinite(mid[i]), "one machine writes every slot's gate/up rows");
}

static uint32_t hy4_mid_split(const float *part_mid, const float *whole_mid, const int32_t *sel, uint64_t slots,
                              int32_t first, int32_t last) {
    const uint64_t row_bytes = (uint64_t)HY4_LAT * sizeof(float);
    uint32_t owned = 0;
    for (uint64_t s = 0; s < slots; s++) {
        const uint8_t *p = (const uint8_t *)(part_mid + s * HY4_LAT);
        if (sel[s] >= first && sel[s] < last) {
            owned++;
            require_ok(memcmp(p, whole_mid + s * HY4_LAT, row_bytes) == 0,
                       "a rank's owned gate/up slots are one machine's bit for bit");
            continue;
        }
        for (uint64_t b = 0; b < row_bytes; b++)
            require_ok(p[b] == 0xffu, "a rank leaves a foreign slot's gate/up rows as it found them");
    }
    return owned;
}

static void hy4_mid_written_f16(const float *mid, uint64_t slots) {
    const uint8_t *p = (const uint8_t *)mid;
    for (uint64_t i = 0; i < slots * HY4_LAT; i++) {
        uint16_t h;
        memcpy(&h, p + i * sizeof(uint16_t), sizeof(h));
        require_ok((h & 0x7c00u) != 0x7c00u, "one machine's grouped pass writes every slot's half gate/up rows");
    }
}

static uint32_t hy4_mid_split_f16(const float *part_mid, const float *whole_mid, const int32_t *sel, uint64_t slots,
                                  int32_t first, int32_t last, uint64_t mid_bytes) {
    const uint64_t row_bytes = (uint64_t)HY4_LAT * sizeof(uint16_t);
    const uint8_t *p = (const uint8_t *)part_mid, *w = (const uint8_t *)whole_mid;
    uint32_t owned = 0;
    for (uint64_t s = 0; s < slots; s++) {
        if (sel[s] >= first && sel[s] < last) {
            owned++;
            require_ok(memcmp(p + s * row_bytes, w + s * row_bytes, row_bytes) == 0,
                       "a rank's owned half gate/up rows are one machine's bit for bit");
            continue;
        }
        for (uint64_t b = 0; b < row_bytes; b++)
            require_ok(p[s * row_bytes + b] == 0u, "a rank's grouped pass gives a foreign slot zero gate/up rows");
    }
    for (uint64_t b = slots * row_bytes; b < mid_bytes; b++)
        require_ok(p[b] == 0xffu, "the grouped pass writes nothing past its half gate/up rows");
    return owned;
}

static int pair_batch(const hy_experts *ex, ds4_gpu_tensor *out, ds4_gpu_tensor *mid, ds4_gpu_tensor *sel,
                      ds4_gpu_tensor *w, ds4_gpu_tensor *x, uint32_t T, ds4_gpu_moe_sum_format format) {
    const uint32_t L = HY4_LAT, K = HY4_TOPK;
    return ds4_gpu_core_moe_pair_batch_tensor(out, mid, g_arena.base, g_arena.size, ex->gate, ex->up, ex->down,
                                              ex->gate_type, ex->gate_type, ex->down_type,
                                              ex->gate_expert, ex->gate_row, ex->gate_expert, ex->gate_row,
                                              ex->down_expert, ex->down_row, L, L, L, sel, w,
                                              HY4_EXPERTS, K, 10.0f, 1, x, T, K * L, false, format);
}

static int pair_one(const hy_experts *ex, ds4_gpu_tensor *out, ds4_gpu_tensor *mid, const ds4_gpu_tensor *sel,
                    const ds4_gpu_tensor *w, const ds4_gpu_tensor *x) {
    const uint32_t L = HY4_LAT, K = HY4_TOPK;
    return ds4_gpu_core_moe_pair_one_tensor(out, mid, g_arena.base, g_arena.size, ex->gate, ex->up, ex->down,
                                            ex->gate_type, ex->gate_type, ex->down_type,
                                            ex->gate_expert, ex->gate_row, ex->gate_expert, ex->gate_row,
                                            ex->down_expert, ex->down_row, L, L, L, sel, w,
                                            HY4_EXPERTS, K, 10.0f, 1, x, false);
}

static float *pairs_per_row(const hy_experts *ex, const hy4_route *r) {
    const uint32_t L = HY4_LAT, K = HY4_TOPK;
    float *rows = malloc((uint64_t)r->T * L * sizeof(float));
    require_ok(rows != NULL, "per-row alloc");
    for (uint32_t t = 0; t < r->T; t++) {
        ds4_gpu_tensor *xo = ds4_gpu_tensor_view(r->gx, (uint64_t)t * L * 4u, (uint64_t)L * 4u);
        ds4_gpu_tensor *so = ds4_gpu_tensor_view(r->gs, (uint64_t)t * K * 4u, (uint64_t)K * 4u);
        ds4_gpu_tensor *wo = ds4_gpu_tensor_view(r->gw, (uint64_t)t * K * 4u, (uint64_t)K * 4u);
        ds4_gpu_tensor *ro = poisoned((uint64_t)L * 4u), *mo = poisoned((uint64_t)K * L * 4u);
        require_ok(xo && so && wo && pair_one(ex, ro, mo, so, wo, xo), "per-row pair");
        require_ok(ds4_gpu_tensor_read(ro, 0, rows + (uint64_t)t * L, (uint64_t)L * 4u), "per-row read");
        ds4_gpu_tensor_free(xo); ds4_gpu_tensor_free(so); ds4_gpu_tensor_free(wo);
        ds4_gpu_tensor_free(ro); ds4_gpu_tensor_free(mo);
    }
    return rows;
}

static double hy4_rel(const float *got, const float *want, uint64_t n) {
    double worst = 0.0, scale = 0.0;
    for (uint64_t i = 0; i < n; i++) {
        require_ok(isfinite(got[i]) && isfinite(want[i]), "pair outputs are finite");
        const double d = fabs((double)got[i] - (double)want[i]);
        if (d > worst) worst = d;
        if (fabs((double)want[i]) > scale) scale = fabs((double)want[i]);
    }
    require_ok(scale > 0.0, "reference pairs are not all zero");
    return worst / scale;
}

static void test_float_twin_digest(const hy_experts *ex) {
    hy4_route r = hy4_route_make(4);
    float *rows = pairs_per_row(ex, &r);
    hy4_digest_note(rows, (uint64_t)r.T * HY4_LAT * sizeof(float), "float_twin gate=%s down=%s T=%u",
                    hy4_type_name(ex->gate_type), hy4_type_name(ex->down_type), r.T);
    free(rows);
    hy4_route_free(&r);
}

static void hy4_pair_one_simdgroup(const hy_experts *ex, const hy4_route *r, uint32_t T, const int64_t *whole) {
    static const char *const name = "DS4_METAL_MOE_DOWN_SLOTS";
    static const char *const gname = "DS4_CORE_MOE_Q6_DOWN_GROUPED";
    const uint64_t n = (uint64_t)T * HY4_LAT, bytes = n * sizeof(int64_t), mn = (uint64_t)T * HY4_TOPK * HY4_LAT;
    const char *v = getenv(name), *gv = getenv(gname);
    char *saved = v ? strdup(v) : NULL, *gsaved = gv ? strdup(gv) : NULL;
    require_ok((!v || saved) && (!gv || gsaved), "switch save");
    require_ok(setenv(name, "0", 1) == 0 && setenv(gname, "0", 1) == 0, "switch off");
    ds4_gpu_tensor *out = poisoned(bytes), *mid = poisoned(mn * sizeof(float));
    const int ok = pair_batch(ex, out, mid, r->gs, r->gw, r->gx, T, DS4_GPU_MOE_SUM_I64);
    require_ok((saved ? setenv(name, saved, 1) == 0 : unsetenv(name) == 0) &&
               (gsaved ? setenv(gname, gsaved, 1) == 0 : unsetenv(gname) == 0), "switch restore");
    free(saved); free(gsaved);
    require_ok(ok, "one machine's pairs with one simdgroup a row's experts");
    int64_t *one = malloc(bytes);
    require_ok(one && ds4_gpu_tensor_read(out, 0, one, bytes), "one-simdgroup read");
    require_ok(memcmp(one, whole, bytes) == 0,
               "a row's experts split over four simdgroups sum to one simdgroup's integers");
    free(one);
    ds4_gpu_tensor_free(out); ds4_gpu_tensor_free(mid);
}

static void expect_compact_matches_i64(const ds4_gpu_tensor *out, const int64_t *legacy, uint32_t rows) {
    const uint32_t L = HY4_LAT;
    const uint64_t stride = ds4_moe_exact_compact_row_bytes(L);
    uint8_t *actual = malloc(rows * stride), *expected = malloc(rows * stride);
    require_ok(actual && expected && ds4_gpu_tensor_read(out, 0, actual, rows * stride), "read compact normal range");
    for (uint32_t t = 0; t < rows; t++)
        for (uint32_t i = 0; i < L; i++)
            compact_test_put(expected + t * stride, L, i, legacy[(uint64_t)t * L + i]);
    require_ok(memcmp(actual, expected, rows * stride) == 0, "normal range's compact and legacy sums are bit-exact");
    free(actual); free(expected);
}

static void test_pair_exact(const hy_experts *ex, uint32_t T) {
    const uint32_t L = HY4_LAT, K = HY4_TOPK;
    hy4_route r = hy4_route_make(T);
    const uint64_t n = (uint64_t)T * L, bytes = n * sizeof(int64_t), mn = (uint64_t)T * K * L;
    int64_t *whole = malloc(bytes), *part = malloc(bytes), *sum = malloc(bytes);
    require_ok(whole && part && sum, "exact alloc");
    ds4_gpu_tensor *out = poisoned(bytes), *mid = poisoned(mn * sizeof(float));
    require_ok(pair_batch(ex, out, mid, r.gs, r.gw, r.gx, T, DS4_GPU_MOE_SUM_I64), "one machine's pairs");
    require_ok(ds4_gpu_tensor_read(out, 0, whole, bytes), "one machine's read");
    float *whole_mid = download_f32(mid, mn);
    hy4_mid_written(whole_mid, (uint64_t)T * K);
    if (T == 1u) {
        ds4_gpu_tensor *compact = poisoned(ds4_moe_exact_compact_row_bytes(L));
        require_ok(pair_batch(ex, compact, mid, r.gs, r.gw, r.gx, T, DS4_GPU_MOE_SUM_COMPACT),
                   "pair compact normal range");
        expect_compact_matches_i64(compact, whole, T);
        ds4_gpu_tensor_free(compact);
    }
    const char *gname = hy4_type_name(ex->gate_type), *dname = hy4_type_name(ex->down_type);
    hy4_pair_one_simdgroup(ex, &r, T, whole);
    printf("  exact pairs, gate %s, down %s, T=%u: the experts split over four simdgroups are the one-simdgroup "
           "kernel's integers\n", gname, dname, T);
    hy4_digest_note(whole, bytes, "int64 gate=%s down=%s T=%u", gname, dname, T);
    for (uint32_t world = 2; world <= 3; world++) {
        memset(sum, 0, bytes);
        for (uint32_t rank = 0; rank < world; rank++) {
            int32_t first, last;
            hy4_rank_experts(rank, world, &first, &last);
            require_ok(ds4_gpu_tp_init(rank, world, NULL, 0, 0, 0, NULL, NULL), "tensor world");
            ds4_gpu_tensor *o = poisoned(bytes), *md = poisoned(mn * sizeof(float));
            const int ok = pair_batch(ex, o, md, r.gs, r.gw, r.gx, T, DS4_GPU_MOE_SUM_I64);
            ds4_gpu_tp_shutdown();
            require_ok(ok && ds4_gpu_tensor_read(o, 0, part, bytes), "rank's pairs");
            float *part_mid = download_f32(md, mn);
            const uint32_t owned = hy4_mid_split(part_mid, whole_mid, r.sel, (uint64_t)T * K, first, last);
            require_ok(owned > 0 && owned < T * K, "the rank owns some slots and not all");
            for (uint64_t i = 0; i < n; i++) sum[i] += part[i];
            free(part_mid);
            ds4_gpu_tensor_free(o);
            ds4_gpu_tensor_free(md);
        }
        require_ok(memcmp(sum, whole, bytes) == 0, "the ranks' integer sums are one machine's");
        printf("  exact pairs, gate %s, down %s, T=%u: %u ranks' int64 partials sum to one machine's bit for bit, "
               "owned gate/up slots bit for bit, foreign slots untouched\n", gname, dname, T, world);
    }
    ds4_gpu_tensor *lat = poisoned(n * sizeof(float));
    require_ok(ds4_gpu_core_moe_exact_to_f32_tensor(lat, out, (uint32_t)n), "integer sum to float");
    float *exact = download_f32(lat, n), *rows = pairs_per_row(ex, &r);
    const double rel = hy4_rel(exact, rows, n);
    require_ok(rel < 1e-5, "the exact pairs are the per-row pairs within 1e-5");
    printf("  exact pairs, gate %s, down %s, T=%u: within %.1e of the per-row float pairs\n", gname, dname, T, rel);
    free(whole); free(part); free(sum); free(whole_mid); free(exact); free(rows);
    ds4_gpu_tensor_free(out); ds4_gpu_tensor_free(mid); ds4_gpu_tensor_free(lat);
    hy4_route_free(&r);
}

static void pair_tail_case(const hy_experts *ex, const hy4_route *r, uint32_t in_dim, uint32_t out_dim,
                           uint32_t n_experts, const char *slots) {
    const uint32_t T = r->T, L = HY4_LAT, K = HY4_TOPK;
    const uint64_t n = (uint64_t)T * out_dim, bytes = T * ds4_moe_exact_compact_row_bytes(out_dim);
    const uint64_t mn = (uint64_t)T * K * L, guard = sizeof(uint64_t);
    const char *const name = "DS4_METAL_MOE_DOWN_SLOTS";
    const char *v = slots ? getenv(name) : NULL;
    char *saved = v ? strdup(v) : NULL;
    require_ok(!v || saved, "switch save");
    if (slots) require_ok(setenv(name, slots, 1) == 0, "switch set");
    float *gh = random_f32(L, -6.0f, 6.0f), *uh = random_f32(L, -6.0f, 6.0f);
    ds4_gpu_tensor *sg = upload_f32(gh, L), *su = upload_f32(uh, L);
    ds4_gpu_tensor *oa = poisoned(bytes), *ma = poisoned(mn * sizeof(float)), *fa = poisoned(n * sizeof(float));
    ds4_gpu_tensor *ob = poisoned(bytes + guard), *mb = poisoned(mn * sizeof(float));
    ds4_gpu_tensor *fb = poisoned((n + 1u) * sizeof(float));
    ds4_gpu_tensor *sa = poisoned((uint64_t)L * sizeof(float)), *sb = poisoned((uint64_t)L * sizeof(float));
    require_ok(ds4_gpu_core_moe_pair_batch_tensor(oa, ma, g_arena.base, g_arena.size, ex->gate, ex->up, ex->down,
                                                   ex->gate_type, ex->gate_type, ex->down_type, ex->gate_expert,
                                                   ex->gate_row, ex->gate_expert, ex->gate_row, ex->down_expert,
                                                   ex->down_row, in_dim, L, out_dim, r->gs, r->gw, n_experts, K,
                                                   10.0f, 1, r->gx, T, K * L, false, DS4_GPU_MOE_SUM_COMPACT) &&
               ds4_gpu_core_moe_exact_to_f32_compact_tensor(fa, oa, T, out_dim) &&
               ds4_gpu_swiglu_tensor(sa, sg, su, L, 0.0f, 1.0f),
               "separate pairs, integer sum to float and shared SwiGLU");
    const ds4_gpu_moe_tail tail = { fb, sg, su, sb, L };
    require_ok(ds4_gpu_core_moe_pair_batch_tail_tensor(ob, mb, g_arena.base, g_arena.size, ex->gate, ex->up, ex->down,
                                                       ex->gate_type, ex->gate_type, ex->down_type, ex->gate_expert,
                                                       ex->gate_row, ex->gate_expert, ex->gate_row, ex->down_expert,
                                                       ex->down_row, in_dim, L, out_dim, r->gs, r->gw, n_experts, K,
                                                       10.0f, 1, r->gx, T, K * L, DS4_GPU_MOE_SUM_COMPACT, &tail),
               "pairs with the float sum and the shared SwiGLU riding");
    if (slots) require_ok(saved ? setenv(name, saved, 1) == 0 : unsetenv(name) == 0, "switch restore");
    free(saved);
    uint8_t *a = malloc(bytes), *b = malloc(bytes + guard);
    require_ok(a && b && ds4_gpu_tensor_read(oa, 0, a, bytes) && ds4_gpu_tensor_read(ob, 0, b, bytes + guard),
               "integer sums read");
    require_ok(memcmp(a, b, bytes) == 0, "the integer sums with the tail riding are the plain pairs' bits");
    for (uint64_t i = bytes; i < bytes + guard; i++) require_ok(b[i] == 0xffu, "the integer tail leaves its guard untouched");
    free(a); free(b);
    float *ga = download_f32(ma, mn), *gb = download_f32(mb, mn);
    require_ok(memcmp(ga, gb, mn * sizeof(float)) == 0, "the expert gate/up rows are unchanged by the tail");
    free(ga); free(gb);
    float *xa = download_f32(fa, n), *xb = download_f32(fb, n + 1u);
    require_ok(memcmp(xb, xa, n * sizeof(float)) == 0,
               "the down's float sum is the integer sum's conversion bit for bit");
    uint32_t float_guard;
    memcpy(&float_guard, xb + n, sizeof(float_guard));
    require_ok(float_guard == UINT32_MAX, "the float tail leaves its guard untouched");
    free(xa); free(xb);
    float *ya = download_f32(sa, L), *yb = download_f32(sb, L);
    require_ok(memcmp(yb, ya, (uint64_t)L * sizeof(float)) == 0,
               "the pair dispatch's shared SwiGLU is the SwiGLU kernel's bits");
    free(ya); free(yb);
    printf("  exact pairs with the tail, gate %s, down %s, %u -> %u -> %u, T=%u, %s: all outputs bit for bit\n",
           hy4_type_name(ex->gate_type), hy4_type_name(ex->down_type), in_dim, L, out_dim, T,
           slots ? (slots[0] == '1' ? "slots on" : "slots off") : "default slots");
    free(gh); free(uh);
    ds4_gpu_tensor *const all[] = { sg, su, oa, ma, fa, ob, mb, fb, sa, sb };
    for (size_t i = 0; i < sizeof(all) / sizeof(all[0]); i++) ds4_gpu_tensor_free(all[i]);
}

static void test_pair_tail(const hy_experts *ex, uint32_t T) {
    hy4_route r = hy4_route_make(T);
    pair_tail_case(ex, &r, HY4_LAT, HY4_LAT, HY4_EXPERTS, "1");
    pair_tail_case(ex, &r, HY4_LAT, HY4_LAT, HY4_EXPERTS, "0");
    hy4_route_free(&r);
}

static void test_q4_down_tail_shape(uint32_t width) {
    enum { F = HY4_LAT, NE = HY4_POOL };
    hy_experts ex = { .mark = g_arena.used, .gate_type = HY4_Q4_K, .down_type = HY4_Q4_K };
    ex.gate_row = muse_arena_rows_bytes(HY4_Q4_K, 1, width);
    ex.down_row = muse_arena_rows_bytes(HY4_Q4_K, 1, F);
    ex.gate_expert = F * ex.gate_row;
    ex.down_expert = width * ex.down_row;
    ex.gate = muse_arena_alloc(&g_arena, NE * ex.gate_expert);
    ex.up = muse_arena_alloc(&g_arena, NE * ex.gate_expert);
    ex.down = muse_arena_alloc(&g_arena, NE * ex.down_expert);
    int32_t pool[NE];
    for (uint32_t e = 0; e < NE; e++) {
        pool[e] = (int32_t)e;
        double *shadow;
        muse_arena_rows_at(&g_arena, ex.gate + e * ex.gate_expert, HY4_Q4_K, F, width, &shadow, 0.05f);
        free(shadow);
        muse_arena_rows_at(&g_arena, ex.up + e * ex.gate_expert, HY4_Q4_K, F, width, &shadow, 0.05f);
        free(shadow);
        muse_arena_rows_at(&g_arena, ex.down + e * ex.down_expert, HY4_Q4_K, width, F, &shadow, 0.05f);
        free(shadow);
    }
    const uint64_t block_bytes = muse_arena_rows_bytes(HY4_Q4_K, 1, 256);
    const uint16_t dmin = muse_f32_to_f16(0.075f / 63.0f / 15.0f);
    for (uint64_t at = 0; at < NE * ex.down_expert; at += block_bytes)
        memcpy(g_arena.base + ex.down + at + sizeof(dmin), &dmin, sizeof(dmin));
    const uint32_t rows[] = { 1, 5 };
    for (size_t i = 0; i < sizeof(rows) / sizeof(rows[0]); i++) {
        hy4_route r = hy4_route_make_input(rows[i], width, pool);
        pair_tail_case(&ex, &r, width, width, NE, NULL);
        hy4_route_free(&r);
    }
    g_arena.used = ex.mark;
}

static double *hy4_pairs_reference(const hy_experts *ex, const hy4_route *r) {
    const uint64_t L = HY4_LAT, K = HY4_TOPK, T = r->T;
    double *mid = malloc(L * sizeof(double)), *out = calloc(T * L, sizeof(double));
    require_ok(mid && out, "reference alloc");
    for (uint64_t s = 0; s < T * K; s++) {
        const uint64_t p = hy4_pool_index(r->sel[s]), t = s / K;
        const float *xt = r->x + t * L;
        for (uint64_t j = 0; j < L; j++) {
            const double *gr = ex->gate_d + (p * L + j) * L, *ur = ex->up_d + (p * L + j) * L;
            double gd = 0.0, ud = 0.0;
            for (uint64_t i = 0; i < L; i++) { gd += gr[i] * xt[i]; ud += ur[i] * xt[i]; }
            gd = gd < 10.0 ? gd : 10.0;
            ud = ud < -10.0 ? -10.0 : ud > 10.0 ? 10.0 : ud;
            mid[j] = gd / (1.0 + exp(-gd)) * ud * r->wt[s];
        }
        for (uint64_t o = 0; o < L; o++) {
            const double *dr = ex->down_d + (p * L + o) * L;
            double acc = 0.0;
            for (uint64_t j = 0; j < L; j++) acc += dr[j] * mid[j];
            out[t * L + o] += acc;
        }
    }
    free(mid);
    return out;
}

static double hy4_rel_to_reference(const float *got, const double *want, uint64_t n) {
    double worst = 0.0, scale = 0.0;
    for (uint64_t i = 0; i < n; i++) {
        require_ok(isfinite(got[i]), "float pair outputs are finite");
        if (fabs((double)got[i] - want[i]) > worst) worst = fabs((double)got[i] - want[i]);
        if (fabs(want[i]) > scale) scale = fabs(want[i]);
    }
    require_ok(scale > 0.0, "the pair reference is not all zero");
    return worst / scale;
}

static void test_pair_split_float(const hy_experts *ex, uint32_t T) {
    const uint32_t L = HY4_LAT, K = HY4_TOPK;
    hy4_route r = hy4_route_make(T);
    const uint64_t n = (uint64_t)T * L, mn = (uint64_t)T * K * L, slots = (uint64_t)T * K;
    const bool grouped = T >= 96u;
    ds4_gpu_tensor *out = poisoned(n * sizeof(float)), *mid = poisoned(mn * sizeof(float));
    require_ok(pair_batch(ex, out, mid, r.gs, r.gw, r.gx, T, DS4_GPU_MOE_SUM_F32), "one machine's float pairs");
    float *whole = download_f32(out, n), *whole_mid = download_f32(mid, mn);
    if (grouped) {
        hy4_mid_written_f16(whole_mid, slots);
        hy4_mid_split_f16(whole_mid, whole_mid, r.sel, slots, 0, HY4_EXPERTS, mn * sizeof(float));
    } else {
        hy4_mid_written(whole_mid, slots);
    }
    float *sum = malloc(n * sizeof(float));
    require_ok(sum != NULL, "sum alloc");
    const char *gname = hy4_type_name(ex->gate_type), *dname = hy4_type_name(ex->down_type);
    double *want = hy4_pairs_reference(ex, &r);
    const double whole_rel = hy4_rel_to_reference(whole, want, n);
    const double ref_tol = grouped ? 2e-3 : 1e-4;
    require_ok(whole_rel < ref_tol, grouped ? "one machine's grouped float pairs, through half gate/up rows, are the "
                                              "double reference's within 2e-3"
                                            : "one machine's float pairs are the double reference's within 1e-4");
    for (uint32_t world = 2; world <= 3; world++) {
        memset(sum, 0, n * sizeof(float));
        for (uint32_t rank = 0; rank < world; rank++) {
            int32_t first, last;
            hy4_rank_experts(rank, world, &first, &last);
            require_ok(ds4_gpu_tp_init(rank, world, NULL, 0, 0, 0, NULL, NULL), "tensor world");
            ds4_gpu_tensor *o = poisoned(n * sizeof(float)), *md = poisoned(mn * sizeof(float));
            const int ok = pair_batch(ex, o, md, r.gs, r.gw, r.gx, T, DS4_GPU_MOE_SUM_F32);
            ds4_gpu_tp_shutdown();
            require_ok(ok, "rank's float pairs");
            float *part = download_f32(o, n), *part_mid = download_f32(md, mn);
            const uint32_t owned = grouped
                ? hy4_mid_split_f16(part_mid, whole_mid, r.sel, slots, first, last, mn * sizeof(float))
                : hy4_mid_split(part_mid, whole_mid, r.sel, slots, first, last);
            require_ok(owned > 0 && owned < T * K, "the rank owns some slots and not all");
            hy4_route_mask(&r, first, last);
            ds4_gpu_tensor *ro = poisoned(n * sizeof(float)), *rm = poisoned(mn * sizeof(float));
            require_ok(pair_batch(ex, ro, rm, r.gs, r.gmw, r.gx, T, DS4_GPU_MOE_SUM_F32),
                       "one machine's owned-weight pairs");
            float *ref = download_f32(ro, n);
            hy4_same_values(part, ref, n);
            for (uint64_t i = 0; i < n; i++) sum[i] += part[i];
            free(part); free(part_mid); free(ref);
            ds4_gpu_tensor_free(o); ds4_gpu_tensor_free(md);
            ds4_gpu_tensor_free(ro); ds4_gpu_tensor_free(rm);
        }
        const double rel = hy4_rel(sum, whole, n);
        require_ok(rel < 1e-5, "the ranks' float sum is one machine's within 1e-5");
        const double sum_rel = hy4_rel_to_reference(sum, want, n);
        require_ok(sum_rel < ref_tol, "the ranks' float sum is the double reference's within the path's tolerance");
        printf("  float pairs (%s), gate %s, down %s, T=%u: one machine within %.1e of the double reference; "
               "%u ranks' partials equal one machine's with foreign weights zero value for value (bit for bit but "
               "the sign of an exact zero), owned gate/up rows bit for bit, foreign rows %s, their sum within %.1e "
               "of it and %.1e of the reference\n", grouped ? "grouped" : "per slot", gname, dname, T, whole_rel,
               world, grouped ? "zero" : "untouched", rel, sum_rel);
    }
    free(whole); free(whole_mid); free(sum); free(want);
    ds4_gpu_tensor_free(out); ds4_gpu_tensor_free(mid);
    hy4_route_free(&r);
}

static void test_pair_decode_split(const hy_experts *ex) {
    const uint32_t L = HY4_LAT, K = HY4_TOPK, T = 4;
    hy4_route r = hy4_route_make(T);
    const char *gname = hy4_type_name(ex->gate_type), *dname = hy4_type_name(ex->down_type);
    const uint64_t ob = (uint64_t)L * sizeof(float), mb = (uint64_t)K * L * sizeof(float);
    float sum[HY4_LAT];
    uint32_t owned[4] = { 0, 0, 0, 0 };
    for (uint32_t t = 0; t < T; t++) {
        ds4_gpu_tensor *xo = ds4_gpu_tensor_view(r.gx, (uint64_t)t * ob, ob);
        ds4_gpu_tensor *so = ds4_gpu_tensor_view(r.gs, (uint64_t)t * K * 4u, (uint64_t)K * 4u);
        ds4_gpu_tensor *wo = ds4_gpu_tensor_view(r.gw, (uint64_t)t * K * 4u, (uint64_t)K * 4u);
        ds4_gpu_tensor *mo = ds4_gpu_tensor_view(r.gmw, (uint64_t)t * K * 4u, (uint64_t)K * 4u);
        require_ok(xo && so && mo && wo, "decode views");
        ds4_gpu_tensor *out = poisoned(ob), *mid = poisoned(mb);
        require_ok(pair_one(ex, out, mid, so, wo, xo), "one machine's decode pairs");
        float *whole = download_f32(out, L), *whole_mid = download_f32(mid, (uint64_t)K * L);
        hy4_mid_written(whole_mid, K);
        const int32_t *sel = r.sel + (uint64_t)t * K;
        for (uint32_t world = 2; world <= 3; world++) {
            memset(sum, 0, sizeof(sum));
            for (uint32_t rank = 0; rank < world; rank++) {
                int32_t first, last;
                hy4_rank_experts(rank, world, &first, &last);
                require_ok(ds4_gpu_tp_init(rank, world, NULL, 0, 0, 0, NULL, NULL), "tensor world");
                ds4_gpu_tensor *o = poisoned(ob), *md = poisoned(mb);
                const int ok = pair_one(ex, o, md, so, wo, xo);
                ds4_gpu_tp_shutdown();
                require_ok(ok, "rank's decode pairs");
                float *part = download_f32(o, L), *part_mid = download_f32(md, (uint64_t)K * L);
                owned[world] += hy4_mid_split(part_mid, whole_mid, sel, K, first, last);
                hy4_route_mask(&r, first, last);
                ds4_gpu_tensor *ro = poisoned(ob), *rm = poisoned(mb);
                require_ok(pair_one(ex, ro, rm, so, mo, xo), "one machine's owned-weight decode pairs");
                float *ref = download_f32(ro, L);
                hy4_same_values(part, ref, L);
                for (uint32_t i = 0; i < L; i++) sum[i] += part[i];
                free(part); free(part_mid); free(ref);
                ds4_gpu_tensor_free(o); ds4_gpu_tensor_free(md);
                ds4_gpu_tensor_free(ro); ds4_gpu_tensor_free(rm);
            }
            require_ok(hy4_rel(sum, whole, L) < 1e-5, "the ranks' decode sum is one machine's within 1e-5");
        }
        free(whole); free(whole_mid);
        ds4_gpu_tensor_free(xo); ds4_gpu_tensor_free(so); ds4_gpu_tensor_free(mo); ds4_gpu_tensor_free(wo);
        ds4_gpu_tensor_free(out); ds4_gpu_tensor_free(mid);
    }
    require_ok(owned[2] == T * K && owned[3] == T * K, "every decode slot is owned by exactly one rank");
    printf("  decode pairs, gate %s, down %s, %u rows: 2 and 3 ranks' partials equal one machine's with foreign "
           "weights zero value for value (bit for bit but the sign of an exact zero), owned gate/up rows bit for "
           "bit, foreign rows untouched, their sums within 1e-5\n", gname, dname, T);
    hy4_route_free(&r);
}

static void test_pair_exact_few_grouped(const hy_experts *ex) {
    if (ex->down_type != HY4_Q6_K) return;
    const uint32_t L = HY4_LAT, K = HY4_TOPK;
    const char *gname = hy4_type_name(ex->gate_type), *dname = hy4_type_name(ex->down_type);
    const char *const env = "DS4_CORE_MOE_Q6_DOWN_GROUPED";
    const char *prev = getenv(env);
    char *saved = prev ? strdup(prev) : NULL;
    for (uint32_t T = 3; T <= 8; T++) {
        for (int mode = 0; mode < 4; mode++) {
            hy4_route r = hy4_route_make(T);
            if (mode == 1) {
                for (uint32_t t = 0; t < T; t++)
                    for (uint32_t s = 0; s < K; s++)
                        r.sel[(uint64_t)t * K + s] = (int32_t)(((t * K + s) * 3u) % HY4_EXPERTS);
            } else if (mode == 2) {
                for (uint32_t t = 0; t < T; t++)
                    for (uint32_t s = 0; s < K; s++)
                        r.sel[(uint64_t)t * K + s] = r.sel[s];
            } else if (mode == 3) {
                for (uint32_t t = 0; t < T; t++)
                    for (uint32_t s = 0; s < K; s++)
                        r.sel[(uint64_t)t * K + s] = -1;
            }
            require_ok(ds4_gpu_tensor_write(r.gs, 0, r.sel, (uint64_t)T * K * sizeof(int32_t)), "few sel write");
            const uint64_t cbytes = T * ds4_moe_exact_compact_row_bytes(L);
            const uint64_t mbytes = (uint64_t)T * K * L * sizeof(float);
            const uint64_t fbytes = (uint64_t)T * L * sizeof(float);
            ds4_gpu_tensor *oa = poisoned(cbytes), *ma = poisoned(mbytes), *fa = poisoned(fbytes);
            ds4_gpu_tensor *ob = poisoned(cbytes), *mb = poisoned(mbytes), *fb = poisoned(fbytes);
            const ds4_gpu_moe_tail ta = { fa, NULL, NULL, NULL, 0u };
            const ds4_gpu_moe_tail tb = { fb, NULL, NULL, NULL, 0u };
            require_ok(setenv(env, "0", 1) == 0, "q6 grouped off");
            require_ok(ds4_gpu_core_moe_pair_batch_tail_tensor(
                           oa, ma, g_arena.base, g_arena.size, ex->gate, ex->up, ex->down,
                           ex->gate_type, ex->gate_type, ex->down_type, ex->gate_expert, ex->gate_row,
                           ex->gate_expert, ex->gate_row, ex->down_expert, ex->down_row,
                           L, L, L, r.gs, r.gw, HY4_EXPERTS, K, 10.0f, 1, r.gx, T, K * L,
                           DS4_GPU_MOE_SUM_COMPACT, &ta),
                       "q6 grouped ref");
            require_ok(setenv(env, "1", 1) == 0, "q6 grouped on");
            require_ok(ds4_gpu_core_moe_pair_batch_tail_tensor(
                           ob, mb, g_arena.base, g_arena.size, ex->gate, ex->up, ex->down,
                           ex->gate_type, ex->gate_type, ex->down_type, ex->gate_expert, ex->gate_row,
                           ex->gate_expert, ex->gate_row, ex->down_expert, ex->down_row,
                           L, L, L, r.gs, r.gw, HY4_EXPERTS, K, 10.0f, 1, r.gx, T, K * L,
                           DS4_GPU_MOE_SUM_COMPACT, &tb),
                       "q6 grouped cand");
            uint8_t *ca = malloc(cbytes), *cb = malloc(cbytes);
            float *mha = download_f32(ma, (uint64_t)T * K * L), *mhb = download_f32(mb, (uint64_t)T * K * L);
            float *fha = download_f32(fa, (uint64_t)T * L), *fhb = download_f32(fb, (uint64_t)T * L);
            require_ok(ca && cb && ds4_gpu_tensor_read(oa, 0, ca, cbytes) &&
                       ds4_gpu_tensor_read(ob, 0, cb, cbytes), "q6 grouped read");
            require_ok(memcmp(mha, mhb, mbytes) == 0, "q6 grouped mid bit-exact");
            if (memcmp(ca, cb, cbytes) != 0) {
                for (uint64_t ii = 0; ii < (uint64_t)T * L; ii++) {
                    if (memcmp(&fha[ii], &fhb[ii], sizeof(float)) != 0) {
                        uint32_t ua, ub;
                        memcpy(&ua, &fha[ii], 4); memcpy(&ub, &fhb[ii], 4);
                        fprintf(stderr, "Q6 DIFF T=%u mode=%d idx=%llu a=%.8g (%08x) b=%.8g (%08x)\n",
                                T, mode, (unsigned long long)ii, fha[ii], ua, fhb[ii], ub);
                        break;
                    }
                }
                require_ok(0, "q6 grouped compact bit-exact");
            }
            require_ok(memcmp(fha, fhb, fbytes) == 0, "q6 grouped f32 bit-exact");
            free(ca); free(cb); free(mha); free(mhb); free(fha); free(fhb);
            ds4_gpu_tensor_free(oa); ds4_gpu_tensor_free(ma); ds4_gpu_tensor_free(fa);
            ds4_gpu_tensor_free(ob); ds4_gpu_tensor_free(mb); ds4_gpu_tensor_free(fb);
            hy4_route_free(&r);
        }
    }
    const uint32_t uniq_cases[2] = { 40u, 24u };
    for (int uc = 0; uc < 2; uc++) {
        const uint32_t T = 5, n_sets = 12, uniq = uniq_cases[uc];
        hy4_route r = hy4_route_make(T);
        ds4_gpu_tensor *sels[12];
        for (uint32_t s = 0; s < n_sets; s++) {
            const uint32_t base = (s * uniq) % (HY4_EXPERTS - uniq);
            int32_t ids[5 * HY4_TOPK];
            for (uint32_t t = 0; t < T; t++)
                for (uint32_t k = 0; k < K; k++)
                    ids[t * K + k] = (int32_t)(base + ((k * 5u + t * 3u) % uniq));
            sels[s] = ds4_gpu_tensor_alloc(sizeof(ids));
            require_ok(sels[s] && ds4_gpu_tensor_write(sels[s], 0, ids, sizeof(ids)), "cold sel write");
        }
        const uint64_t cbytes = T * ds4_moe_exact_compact_row_bytes(L);
        const uint64_t mbytes = (uint64_t)T * K * L * sizeof(float);
        const uint64_t fbytes = (uint64_t)T * L * sizeof(float);
        ds4_gpu_tensor *o = poisoned(cbytes), *m = poisoned(mbytes), *f = poisoned(fbytes);
        const ds4_gpu_moe_tail tb = { f, NULL, NULL, NULL, 0u };
        double us[2] = { 0 };
        for (int on = 0; on < 2; on++) {
            require_ok(setenv(env, on ? "1" : "0", 1) == 0, "q6 bench mode");
            require_ok(ds4_gpu_core_moe_pair_batch_tail_tensor(
                           o, m, g_arena.base, g_arena.size, ex->gate, ex->up, ex->down,
                           ex->gate_type, ex->gate_type, ex->down_type, ex->gate_expert, ex->gate_row,
                           ex->gate_expert, ex->gate_row, ex->down_expert, ex->down_row,
                           L, L, L, sels[0], r.gw, HY4_EXPERTS, K, 10.0f, 1, r.gx, T, K * L,
                           DS4_GPU_MOE_SUM_COMPACT, &tb),
                       "q6 bench warm");
            const double t0 = now_sec();
            require_ok(ds4_gpu_begin_commands(), "q6 bench begin");
            for (int rep = 0; rep < 36; rep++)
                require_ok(ds4_gpu_core_moe_pair_batch_tail_tensor(
                               o, m, g_arena.base, g_arena.size, ex->gate, ex->up, ex->down,
                               ex->gate_type, ex->gate_type, ex->down_type, ex->gate_expert, ex->gate_row,
                               ex->gate_expert, ex->gate_row, ex->down_expert, ex->down_row,
                               L, L, L, sels[(uint32_t)rep % n_sets], r.gw, HY4_EXPERTS, K, 10.0f, 1, r.gx, T, K * L,
                               DS4_GPU_MOE_SUM_COMPACT, &tb),
                           "q6 bench rep");
            require_ok(ds4_gpu_end_commands(), "q6 bench end");
            us[on] = (now_sec() - t0) * 1e6 / 36.0;
        }
        printf("  few-row Q6_K down grouped cold DRAM (gate %s, down %s, T=5, %u unique/80 pairs): "
               "off %.1f us -> on %.1f us (%.2fx)\n",
               gname, dname, uniq, us[0], us[1], us[0] / us[1]);
        for (uint32_t s = 0; s < n_sets; s++) ds4_gpu_tensor_free(sels[s]);
        ds4_gpu_tensor_free(o); ds4_gpu_tensor_free(m); ds4_gpu_tensor_free(f);
        hy4_route_free(&r);
    }
    require_ok(saved ? setenv(env, saved, 1) == 0 : unsetenv(env) == 0, "q6 grouped restore");
    free(saved);
    printf("  few-row Q6_K down grouped (gate %s, down %s): bit-exact for T=3..8 across overlap, disjoint and identical routing\n",
           gname, dname);
}

static void test_pair_layout(uint32_t gate_type, uint32_t down_type) {
    const hy_experts ex = hy4_experts_make(gate_type, down_type);
    const uint32_t exact_rows[] = { 1, 5, 64, 1024 };
    const uint32_t float_rows[] = { 1, 5, 64, 128 };
    test_float_twin_digest(&ex);
    for (size_t i = 0; i < sizeof(exact_rows) / sizeof(exact_rows[0]); i++) test_pair_exact(&ex, exact_rows[i]);
    test_pair_tail(&ex, 1);
    test_pair_tail(&ex, 5);
    test_pair_exact_few_grouped(&ex);
    for (size_t i = 0; i < sizeof(float_rows) / sizeof(float_rows[0]); i++) test_pair_split_float(&ex, float_rows[i]);
    test_pair_decode_split(&ex);
    hy4_experts_drop(&ex);
}

enum { HY4_TILE_ROWS = 4096, HY4_TILE_REF_ROWS = 96 };

#define HY4_TILE_TOL 2e-3

static int pair_tiles(const hy_experts *ex, ds4_gpu_tensor *out, ds4_gpu_tensor *mid, const ds4_gpu_tensor *sel,
                      const ds4_gpu_tensor *w, const ds4_gpu_tensor *x, uint32_t T, ds4_gpu_moe_sum_format format) {
    const uint32_t L = HY4_LAT, K = HY4_TOPK;
    return ds4_gpu_core_moe_pair_batch_tiles_tensor(out, mid, g_arena.base, g_arena.size, ex->gate, ex->up, ex->down,
                                                    ex->gate_type, ex->gate_type, ex->down_type,
                                                    ex->gate_expert, ex->gate_row, ex->gate_expert, ex->gate_row,
                                                    ex->down_expert, ex->down_row, L, L, L, sel, w,
                                                    HY4_EXPERTS, K, 10.0f, 1, x, T, K * L, true, format);
}

static int64_t *tiles_run(const hy_experts *ex, const hy4_route *r, uint32_t T) {
    const uint64_t L = HY4_LAT, K = HY4_TOPK, row = L * sizeof(int64_t);
    ds4_gpu_tensor *x = ds4_gpu_tensor_view(r->gx, 0, (uint64_t)T * L * sizeof(float));
    ds4_gpu_tensor *s = ds4_gpu_tensor_view(r->gs, 0, (uint64_t)T * K * sizeof(int32_t));
    ds4_gpu_tensor *w = ds4_gpu_tensor_view(r->gw, 0, (uint64_t)T * K * sizeof(float));
    ds4_gpu_tensor *out = poisoned(((uint64_t)T + 1u) * row), *mid = poisoned((uint64_t)T * K * L * sizeof(float));
    require_ok(x && s && w && pair_tiles(ex, out, mid, s, w, x, T, DS4_GPU_MOE_SUM_I64), "expert tiles");
    int64_t *h = malloc(((uint64_t)T + 1u) * row);
    require_ok(h && ds4_gpu_tensor_read(out, 0, h, ((uint64_t)T + 1u) * row), "expert tiles read");
    const uint8_t *past = (const uint8_t *)(h + (uint64_t)T * L);
    for (uint64_t b = 0; b < row; b++) require_ok(past[b] == 0xffu, "the tiles write nothing past their rows");
    ds4_gpu_tensor_free(x); ds4_gpu_tensor_free(s); ds4_gpu_tensor_free(w);
    ds4_gpu_tensor_free(out); ds4_gpu_tensor_free(mid);
    return h;
}

static void tiles_reference(const hy_experts *ex, const hy4_route *r, uint32_t T, double *out, double *drop) {
    const uint64_t L = HY4_LAT, K = HY4_TOPK;
    double *mid = malloc(L * sizeof(double));
    require_ok(mid != NULL, "tile reference alloc");
    memset(out, 0, (uint64_t)T * L * sizeof(double));
    memset(drop, 0, (uint64_t)T * L * sizeof(double));
    for (uint64_t s = 0; s < (uint64_t)T * K; s++) {
        const uint64_t p = hy4_pool_index(r->sel[s]), t = s / K;
        const float *xt = r->x + t * L;
        for (uint64_t j = 0; j < L; j++) {
            const double *gr = ex->gate_d + (p * L + j) * L, *ur = ex->up_d + (p * L + j) * L;
            double gd = 0.0, ud = 0.0;
            for (uint64_t i = 0; i < L; i++) { gd += gr[i] * xt[i]; ud += ur[i] * xt[i]; }
            gd = gd < 10.0 ? gd : 10.0;
            ud = ud < -10.0 ? -10.0 : ud > 10.0 ? 10.0 : ud;
            mid[j] = gd / (1.0 + exp(-gd)) * ud * r->wt[s];
        }
        for (uint64_t o = 0; o < L; o++) {
            const double *dr = ex->down_d + (p * L + o) * L;
            double acc = 0.0;
            for (uint64_t j = 0; j < L; j++) acc += dr[j] * mid[j];
            out[t * L + o] += acc;
            if (s % K != 0) drop[t * L + o] += acc;
        }
    }
    free(mid);
}

static double tiles_rel(const int64_t *got, const double *want, uint64_t n) {
    double worst = 0.0, scale = 0.0;
    for (uint64_t i = 0; i < n; i++) {
        const double v = (double)got[i] * 9.094947017729282e-13;
        if (fabs(v - want[i]) > worst) worst = fabs(v - want[i]);
        if (fabs(want[i]) > scale) scale = fabs(want[i]);
    }
    require_ok(scale > 0.0, "the tile reference is not all zero");
    return worst / scale;
}

static void test_moe_tiles(uint32_t gate_type, uint32_t down_type) {
    const hy_experts ex = hy4_experts_make(gate_type, down_type);
    const uint32_t L = HY4_LAT, K = HY4_TOPK;
    const uint64_t row = (uint64_t)L * sizeof(int64_t);
    const char *gname = hy4_type_name(gate_type), *dname = hy4_type_name(down_type);
    hy4_route r = hy4_route_make(HY4_TILE_ROWS);
    int64_t *all = tiles_run(&ex, &r, HY4_TILE_ROWS);
    {
        const uint32_t T = HY4_TILE_REF_ROWS;
        ds4_gpu_tensor *compact = poisoned(T * ds4_moe_exact_compact_row_bytes(L));
        ds4_gpu_tensor *mid = poisoned((uint64_t)T * K * L * sizeof(float));
        require_ok(pair_tiles(&ex, compact, mid, r.gs, r.gw, r.gx, T, DS4_GPU_MOE_SUM_COMPACT),
                   "grouped compact normal range");
        expect_compact_matches_i64(compact, all, T);
        ds4_gpu_tensor_free(compact); ds4_gpu_tensor_free(mid);
    }
    const uint32_t counts[] = { HY4_TILE_REF_ROWS, 97, 1000, 1024 };
    for (size_t c = 0; c < sizeof(counts) / sizeof(counts[0]); c++) {
        int64_t *part = tiles_run(&ex, &r, counts[c]);
        require_ok(memcmp(part, all, (uint64_t)counts[c] * row) == 0,
                   "each row's int64 tile partial is the same bits at 96, 97, 1,000, 1,024 and 4,096 rows");
        free(part);
    }
    {
        const uint32_t T = 1024;
        hy4_route p = hy4_route_make(T);
        for (uint32_t i = 0; i < T; i++) {
            const uint32_t from = (i * 389u) % T;
            memcpy(p.x + (uint64_t)i * L, r.x + (uint64_t)from * L, (uint64_t)L * sizeof(float));
            memcpy(p.sel + (uint64_t)i * K, r.sel + (uint64_t)from * K, (uint64_t)K * sizeof(int32_t));
            memcpy(p.wt + (uint64_t)i * K, r.wt + (uint64_t)from * K, (uint64_t)K * sizeof(float));
        }
        require_ok(ds4_gpu_tensor_write(p.gx, 0, p.x, (uint64_t)T * L * sizeof(float)) &&
                   ds4_gpu_tensor_write(p.gs, 0, p.sel, (uint64_t)T * K * sizeof(int32_t)) &&
                   ds4_gpu_tensor_write(p.gw, 0, p.wt, (uint64_t)T * K * sizeof(float)), "permuted route write");
        int64_t *perm = tiles_run(&ex, &p, T);
        for (uint32_t i = 0; i < T; i++)
            require_ok(memcmp(perm + (uint64_t)i * L, all + (uint64_t)((i * 389u) % T) * L, row) == 0,
                       "a row's int64 tile partial is the same bits wherever the row sits in the chunk");
        free(perm);
        hy4_route_free(&p);
    }
    {
        const uint32_t T = 1024;
        const uint64_t n = (uint64_t)T * L;
        int64_t *sum = malloc(n * sizeof(int64_t)), *part = malloc(n * sizeof(int64_t));
        require_ok(sum && part, "tile rank alloc");
        ds4_gpu_tensor *x = ds4_gpu_tensor_view(r.gx, 0, n * sizeof(float));
        ds4_gpu_tensor *s = ds4_gpu_tensor_view(r.gs, 0, (uint64_t)T * K * sizeof(int32_t));
        ds4_gpu_tensor *w = ds4_gpu_tensor_view(r.gw, 0, (uint64_t)T * K * sizeof(float));
        require_ok(x && s && w, "tile rank views");
        for (uint32_t world = 2; world <= 3; world++) {
            memset(sum, 0, n * sizeof(int64_t));
            for (uint32_t rank = 0; rank < world; rank++) {
                require_ok(ds4_gpu_tp_init(rank, world, NULL, 0, 0, 0, NULL, NULL), "tensor world");
                ds4_gpu_tensor *o = poisoned(n * sizeof(int64_t)), *md = poisoned((uint64_t)T * K * L * sizeof(float));
                const int ok = pair_tiles(&ex, o, md, s, w, x, T, DS4_GPU_MOE_SUM_I64);
                ds4_gpu_tp_shutdown();
                require_ok(ok && ds4_gpu_tensor_read(o, 0, part, n * sizeof(int64_t)), "rank's expert tiles");
                for (uint64_t i = 0; i < n; i++) sum[i] += part[i];
                ds4_gpu_tensor_free(o);
                ds4_gpu_tensor_free(md);
            }
            require_ok(memcmp(sum, all, n * sizeof(int64_t)) == 0,
                       "the ranks' int64 tile partials of their own experts sum to one machine's bit for bit");
        }
        ds4_gpu_tensor *po = poisoned(n * sizeof(int64_t)), *pm = poisoned((uint64_t)T * K * L * sizeof(float));
        require_ok(pair_batch(&ex, po, pm, s, w, x, T, DS4_GPU_MOE_SUM_I64) &&
                   ds4_gpu_tensor_read(po, 0, part, n * sizeof(int64_t)),
                   "pair kernels for the same chunk");
        require_ok(memcmp(part, all, n * sizeof(int64_t)) != 0, "the chunk took the tiles, not the pair kernels");
        free(sum); free(part);
        ds4_gpu_tensor_free(x); ds4_gpu_tensor_free(s); ds4_gpu_tensor_free(w);
        ds4_gpu_tensor_free(po); ds4_gpu_tensor_free(pm);
    }
    const uint64_t rn = (uint64_t)HY4_TILE_REF_ROWS * L;
    double *want = malloc(rn * sizeof(double)), *drop = malloc(rn * sizeof(double));
    require_ok(want && drop, "tile reference alloc");
    tiles_reference(&ex, &r, HY4_TILE_REF_ROWS, want, drop);
    const double rel = tiles_rel(all, want, rn), dropped = tiles_rel(all, drop, rn);
    require_ok(rel <= HY4_TILE_TOL, "the int64 tiles are the double reference's within 2e-3");
    require_ok(dropped > HY4_TILE_TOL, "a dropped router weight exceeds the bound");
    printf("  expert tiles, gate %s, down %s: %u rows within %.2e of the double reference (bound %.0e, a dropped "
           "router weight %.2e); each row the same bits at 96, 97, 1,000, 1,024 and 4,096 rows and permuted; 2 and "
           "3 ranks' int64 partials sum to one machine's bit for bit\n", gname, dname, (unsigned)HY4_TILE_REF_ROWS,
           rel, HY4_TILE_TOL, dropped);
    free(want); free(drop); free(all);
    hy4_route_free(&r);
    hy4_experts_drop(&ex);
}

enum { HY4_NAX_ROWS = 1024, HY4_NAX_REF_ROWS = 97 };

static int nax_experts(const hy_experts *ex, ds4_gpu_tensor *out, const ds4_gpu_tensor *sel, const ds4_gpu_tensor *w,
                       const ds4_gpu_tensor *x, uint32_t T, ds4_gpu_moe_sum_format format) {
    const uint32_t L = HY4_LAT;
    if (!ds4_gpu_begin_commands()) return 0;
    const int ok = ds4_gpu_core_moe_mm_exact_tensor(out, g_arena.base, g_arena.size, ex->gate, ex->up, ex->down,
                                                    ex->gate_type, ex->down_type, L, L, L, sel, w, HY4_EXPERTS,
                                                    HY4_TOPK, 10.0f, x, T, format);
    return ds4_gpu_end_commands() && ok;
}

static void compact_fixture_row(uint8_t *dst, uint32_t type, uint64_t row_bytes, int sign, float scale) {
    const uint32_t block_bytes = type == HY4_Q8_0 ? 34u : type == HY4_Q4_K ? 144u : 210u;
    const uint16_t d = muse_f32_to_f16(scale);
    memset(dst, 0, row_bytes);
    for (uint64_t i = 0; i < row_bytes; i += block_bytes) {
        uint8_t *b = dst + i;
        if (type == HY4_Q8_0) {
            memcpy(b, &d, sizeof(d));
            memset(b + 2, (uint8_t)sign, 32);
        } else if (type == HY4_Q4_K) {
            memcpy(b + (sign < 0 ? 2 : 0), &d, sizeof(d));
            memset(b + 4 + (sign < 0 ? 4 : 0), 1, 4);
            memset(b + 12, sign < 0 ? 0x10 : 0x01, 4);
            if (sign > 0) memset(b + 16, 0x11, 128);
        } else {
            memset(b, 0x11, 128);
            memset(b + 128, 0xaa, 64);
            memset(b + 192, (uint8_t)sign, 16);
            memcpy(b + 208, &d, sizeof(d));
        }
    }
}

static int compact_fixture_sign(uint32_t slot, uint32_t i) {
    switch (i % 5u) {
    case 0: return 1;
    case 1: return -1;
    case 2: return slot < 8u ? 1 : -1;
    case 3: return slot < 8u ? -1 : 1;
    default: return slot == 0u ? 1 : 0;
    }
}

static void compact_fixture_expect(const ds4_gpu_tensor *got, const __int128 want[5], uint32_t rows) {
    const uint64_t stride = ds4_moe_exact_compact_row_bytes(HY4_LAT), bytes = rows * stride;
    uint8_t *actual = malloc(bytes + 8u), *expected = malloc(bytes + 8u);
    require_ok(actual && expected && ds4_gpu_tensor_read(got, 0, actual, bytes + 8u), "read compact producer");
    memset(expected + bytes, 0xff, 8u);
    for (uint32_t t = 0; t < rows; t++)
        for (uint32_t i = 0; i < HY4_LAT; i++)
            compact_test_put(expected + t * stride, HY4_LAT, i, want[i % 5u]);
    require_ok(memcmp(actual, expected, bytes + 8u) == 0, "producer's signed sum and guard match int128");
    free(actual); free(expected);
}

static void test_compact_producer(const hy_experts *ex, uint32_t route, uint32_t rows) {
    const uint32_t L = HY4_LAT, K = HY4_TOPK;
    const uint64_t bytes = rows * ds4_moe_exact_compact_row_bytes(L);
    int32_t *ids = malloc((uint64_t)rows * K * sizeof(int32_t));
    float *w = malloc((uint64_t)rows * K * sizeof(float)), *x = malloc((uint64_t)rows * L * sizeof(float));
    require_ok(ids && w && x, "compact producer inputs");
    for (uint32_t i = 0; i < rows * K; i++) {
        ids[i] = (int32_t)((i % K) * 32u);
        w[i] = 1.0f / (float)K;
    }
    for (uint32_t i = 0; i < rows * L; i++) x[i] = 1.0f;
    ds4_gpu_tensor *gs = poisoned((uint64_t)rows * K * sizeof(int32_t));
    require_ok(ds4_gpu_tensor_write(gs, 0, ids, (uint64_t)rows * K * sizeof(int32_t)), "write compact selected ids");
    ds4_gpu_tensor *gw = upload_f32(w, (uint64_t)rows * K), *gx = upload_f32(x, (uint64_t)rows * L);
    ds4_gpu_tensor *out = poisoned(bytes + 8u), *sum = poisoned(bytes + 8u);
    ds4_gpu_tensor *f32 = poisoned((uint64_t)rows * L * sizeof(float));
    ds4_gpu_tensor *mid = poisoned((uint64_t)rows * K * L * sizeof(float));
    const double magnitude = 10.0 / (1.0 + exp(-10.0)) * 10.0 * 1024.0 * L / K;
    require_ok(magnitude > 0x1p22, "the independently dequantized terms reach the clamp");
    __int128 total[5] = {0};
    for (uint32_t world = 1; world <= 3u; world++) {
        require_ok(ds4_gpu_tensor_fill_f32(sum, 0, bytes / sizeof(float)), "clear only compact sum rows");
        for (uint32_t rank = 0; rank < world; rank++) {
            int32_t first = 0, last = HY4_EXPERTS;
            if (world > 1u) {
                hy4_rank_experts(rank, world, &first, &last);
                require_ok(ds4_gpu_tp_init(rank, world, NULL, 0, 0, 0, NULL, NULL), "compact producer rank");
            }
            __int128 local[5] = {0};
            for (uint32_t slot = 0; slot < K; slot++) {
                if (ids[slot] < first || ids[slot] >= last) continue;
                for (uint32_t i = 0; i < 5u; i++)
                    local[i] += (int64_t)compact_fixture_sign(slot, i) * (INT64_C(1) << 62);
            }
            const int ok = route == 0u ? pair_batch(ex, out, mid, gs, gw, gx, rows, DS4_GPU_MOE_SUM_COMPACT) :
                           route == 1u ? pair_tiles(ex, out, mid, gs, gw, gx, rows, DS4_GPU_MOE_SUM_COMPACT) :
                                         nax_experts(ex, out, gs, gw, gx, rows, DS4_GPU_MOE_SUM_COMPACT);
            if (world > 1u) ds4_gpu_tp_shutdown();
            require_ok(ok, "compact expert producer");
            compact_fixture_expect(out, local, rows);
            require_ok(ds4_gpu_core_moe_exact_add_compact_tensor(sum, sum, out, rows, L), "compact rank sum");
            if (world == 1u) memcpy(total, local, sizeof(total));
        }
        compact_fixture_expect(sum, total, rows);
        require_ok(ds4_gpu_core_moe_exact_to_f32_compact_tensor(f32, sum, rows, L), "compact producer to float");
        float *got = download_f32(f32, (uint64_t)rows * L);
        for (uint32_t i = 0; i < rows * L; i++)
            require_ok(got[i] == ldexpf((float)total[(i % L) % 5u], -40), "compact producer float reference");
        free(got);
    }
    if (route == 0u && rows == 1u) {
        ds4_gpu_tensor *fused = poisoned((uint64_t)L * sizeof(float));
        const ds4_gpu_moe_tail tail = { .out_f32 = fused };
        require_ok(ds4_gpu_core_moe_pair_batch_tail_tensor(out, mid, g_arena.base, g_arena.size,
                   ex->gate, ex->up, ex->down, ex->gate_type, ex->gate_type, ex->down_type, ex->gate_expert,
                   ex->gate_row, ex->gate_expert, ex->gate_row, ex->down_expert, ex->down_row, L, L, L,
                   gs, gw, HY4_EXPERTS, K, 10.0f, 1u, gx, 1u, K * L, DS4_GPU_MOE_SUM_COMPACT, &tail),
                   "compact pair tail");
        compact_fixture_expect(out, total, 1u);
        float *got = download_f32(fused, L);
        for (uint32_t i = 0; i < L; i++)
            require_ok(got[i] == ldexpf((float)total[i % 5u], -40), "compact pair tail rounds the signed sum once");
        free(got);
        ds4_gpu_tensor_free(fused);
    }
    if (route == 1u) {
        uint16_t first, after_half;
        require_ok(ds4_gpu_tensor_read(mid, 0, &first, sizeof(first)) && first != UINT16_MAX &&
                   ds4_gpu_tensor_read(mid, (uint64_t)rows * K * L * sizeof(uint16_t), &after_half, sizeof(after_half)) &&
                   after_half == UINT16_MAX, "compact grouped dispatch writes half gate/up rows");
    }
    ds4_gpu_tensor_free(gs); ds4_gpu_tensor_free(gw); ds4_gpu_tensor_free(gx);
    ds4_gpu_tensor_free(out); ds4_gpu_tensor_free(sum); ds4_gpu_tensor_free(f32); ds4_gpu_tensor_free(mid);
    free(ids); free(w); free(x);
}

static void test_compact_producers(uint32_t gate_type, uint32_t down_type) {
    const uint32_t L = HY4_LAT;
    hy_experts ex = { .mark = g_arena.used, .gate_type = gate_type, .down_type = down_type };
    ex.gate_row = muse_arena_rows_bytes(gate_type, 1, L);
    ex.down_row = muse_arena_rows_bytes(down_type, 1, L);
    ex.gate_expert = ex.gate_row * L;
    ex.down_expert = ex.down_row * L;
    ex.gate = muse_arena_alloc(&g_arena, HY4_EXPERTS * ex.gate_expert);
    ex.up = muse_arena_alloc(&g_arena, HY4_EXPERTS * ex.gate_expert);
    ex.down = muse_arena_alloc(&g_arena, HY4_EXPERTS * ex.down_expert);
    for (uint32_t slot = 0; slot < HY4_TOPK; slot++) {
        const uint64_t e = slot * 32u;
        for (uint32_t i = 0; i < L; i++) {
            const uint64_t at = e * ex.gate_expert + i * ex.gate_row;
            compact_fixture_row(g_arena.base + ex.gate + at, gate_type, ex.gate_row, 1, 1.0f);
            memcpy(g_arena.base + ex.up + at, g_arena.base + ex.gate + at, ex.gate_row);
            compact_fixture_row(g_arena.base + ex.down + e * ex.down_expert + i * ex.down_row,
                                down_type, ex.down_row, compact_fixture_sign(slot, i), 1024.0f);
        }
    }
    if (down_type == HY4_Q6_K) {
        const char *const name = "DS4_METAL_MOE_DOWN_SLOTS", *value = getenv(name);
        char *saved = value ? strdup(value) : NULL;
        require_ok(!value || saved, "save compact Q6_K slot mode");
        require_ok(setenv(name, "1", 1) == 0, "compact Q6_K with four simdgroups");
        test_compact_producer(&ex, 0u, 1u);
        test_compact_producer(&ex, 0u, 4u);
        require_ok(setenv(name, "0", 1) == 0, "compact Q6_K with one simdgroup");
        test_compact_producer(&ex, 0u, 1u);
        require_ok(saved ? setenv(name, saved, 1) == 0 : unsetenv(name) == 0, "restore compact Q6_K slot mode");
        free(saved);
    } else {
        test_compact_producer(&ex, 0u, 1u);
        test_compact_producer(&ex, 0u, 4u);
    }
    test_compact_producer(&ex, 1u, 96u);
    test_compact_producer(&ex, 2u, 97u);
    for (uint32_t slot = 0; slot < HY4_TOPK; slot++) {
        const uint64_t e = slot * 32u;
        memset(g_arena.base + ex.gate + e * ex.gate_expert, 0, ex.gate_expert);
        memset(g_arena.base + ex.up + e * ex.gate_expert, 0, ex.gate_expert);
        memset(g_arena.base + ex.down + e * ex.down_expert, 0, ex.down_expert);
    }
    g_arena.used = ex.mark;
}

static int64_t *nax_run(const hy_experts *ex, const hy4_route *r, uint32_t T) {
    const uint64_t L = HY4_LAT, K = HY4_TOPK, row = L * sizeof(int64_t);
    ds4_gpu_tensor *x = ds4_gpu_tensor_view(r->gx, 0, (uint64_t)T * L * sizeof(float));
    ds4_gpu_tensor *s = ds4_gpu_tensor_view(r->gs, 0, (uint64_t)T * K * sizeof(int32_t));
    ds4_gpu_tensor *w = ds4_gpu_tensor_view(r->gw, 0, (uint64_t)T * K * sizeof(float));
    ds4_gpu_tensor *out = poisoned(((uint64_t)T + 1u) * row);
    require_ok(x && s && w && nax_experts(ex, out, s, w, x, T, DS4_GPU_MOE_SUM_I64), "NAX experts");
    int64_t *h = malloc(((uint64_t)T + 1u) * row);
    require_ok(h && ds4_gpu_tensor_read(out, 0, h, ((uint64_t)T + 1u) * row), "NAX experts read");
    const uint8_t *past = (const uint8_t *)(h + (uint64_t)T * L);
    for (uint64_t b = 0; b < row; b++) require_ok(past[b] == 0xffu, "the NAX experts write nothing past their rows");
    ds4_gpu_tensor_free(x); ds4_gpu_tensor_free(s); ds4_gpu_tensor_free(w);
    ds4_gpu_tensor_free(out);
    return h;
}

static void test_raw16_loader(uint32_t type) {
    const uint64_t mark = g_arena.used;
    const uint32_t rows = 64, dim = HY4_LAT;
    const uint64_t n = (uint64_t)rows * dim;
    const uint64_t w = hy4_arena_rows(type, rows, dim, 0.05f);
    ds4_gpu_tensor *got = poisoned(n * sizeof(uint16_t)), *want = poisoned(n * sizeof(uint16_t));
    ds4_gpu_tensor *staged = poisoned(n * sizeof(uint16_t));
    require_ok(ds4_gpu_core_moe_raw16_check_tensor(got, staged, want, g_arena.base, g_arena.size, w, type, rows, dim),
               "NAX loader check");
    uint16_t *gh = malloc(n * sizeof(uint16_t)), *sh = malloc(n * sizeof(uint16_t)), *wh = malloc(n * sizeof(uint16_t));
    require_ok(gh && sh && wh && ds4_gpu_tensor_read(got, 0, gh, n * sizeof(uint16_t)) &&
               ds4_gpu_tensor_read(staged, 0, sh, n * sizeof(uint16_t)) &&
               ds4_gpu_tensor_read(want, 0, wh, n * sizeof(uint16_t)), "NAX loader read");
    uint64_t nonzero = 0, poison = 0;
    for (uint64_t i = 0; i < n; i++) {
        nonzero += (wh[i] & 0x7fffu) != 0u;
        poison += wh[i] == 0xffffu || gh[i] == 0xffffu || sh[i] == 0xffffu;
    }
    require_ok(poison == 0, "the check kernel wrote every half");
    require_ok(nonzero > n / 2u, "the reference dequant is not mostly zero");
    require_ok(memcmp(gh, wh, n * sizeof(uint16_t)) == 0, "the NAX loader's halves are the core dequant's bits");
    require_ok(memcmp(sh, wh, n * sizeof(uint16_t)) == 0, "the Q4_K staging's halves are the core dequant's bits");
    printf("  NAX loader, %s: %u rows of %u are the core's %s dequant bit for bit%s\n", hy4_type_name(type), rows,
           dim, hy4_type_name(type), type == HY4_Q4_K ? ", and so is the Q4_K staging the experts take" : "");
    free(gh); free(sh); free(wh);
    ds4_gpu_tensor_free(got); ds4_gpu_tensor_free(staged); ds4_gpu_tensor_free(want);
    g_arena.used = mark;
}

static void test_moe_nax(uint32_t gate_type, uint32_t down_type) {
    const hy_experts ex = hy4_experts_make(gate_type, down_type);
    const uint32_t L = HY4_LAT, K = HY4_TOPK, T = HY4_NAX_ROWS;
    const uint64_t row = (uint64_t)L * sizeof(int64_t), n = (uint64_t)T * L;
    const char *gname = hy4_type_name(gate_type), *dname = hy4_type_name(down_type);
    require_ok(ds4_gpu_core_moe_mm_exact_available(gate_type, gate_type, down_type, L, L, L, HY4_EXPERTS),
               "the NAX experts take this layout here");
    hy4_route r = hy4_route_make(T);
    int64_t *all = nax_run(&ex, &r, T);
    {
        const uint32_t rows = HY4_NAX_REF_ROWS;
        ds4_gpu_tensor *compact = poisoned(rows * ds4_moe_exact_compact_row_bytes(L));
        require_ok(nax_experts(&ex, compact, r.gs, r.gw, r.gx, rows, DS4_GPU_MOE_SUM_COMPACT),
                   "NAX compact normal range");
        expect_compact_matches_i64(compact, all, rows);
        ds4_gpu_tensor_free(compact);
    }
    const uint32_t counts[] = { 96, HY4_NAX_REF_ROWS, 1000 };
    for (size_t c = 0; c < sizeof(counts) / sizeof(counts[0]); c++) {
        int64_t *part = nax_run(&ex, &r, counts[c]);
        require_ok(memcmp(part, all, (uint64_t)counts[c] * row) == 0,
                   "each row's int64 NAX partial is the same bits at 96, 97, 1,000 and 1,024 rows");
        free(part);
    }
    {
        hy4_route p = hy4_route_make(T);
        for (uint32_t i = 0; i < T; i++) {
            const uint32_t from = (i * 389u) % T;
            memcpy(p.x + (uint64_t)i * L, r.x + (uint64_t)from * L, (uint64_t)L * sizeof(float));
            memcpy(p.sel + (uint64_t)i * K, r.sel + (uint64_t)from * K, (uint64_t)K * sizeof(int32_t));
            memcpy(p.wt + (uint64_t)i * K, r.wt + (uint64_t)from * K, (uint64_t)K * sizeof(float));
        }
        require_ok(ds4_gpu_tensor_write(p.gx, 0, p.x, n * sizeof(float)) &&
                   ds4_gpu_tensor_write(p.gs, 0, p.sel, (uint64_t)T * K * sizeof(int32_t)) &&
                   ds4_gpu_tensor_write(p.gw, 0, p.wt, (uint64_t)T * K * sizeof(float)), "permuted route write");
        int64_t *perm = nax_run(&ex, &p, T);
        for (uint32_t i = 0; i < T; i++)
            require_ok(memcmp(perm + (uint64_t)i * L, all + (uint64_t)((i * 389u) % T) * L, row) == 0,
                       "a row's int64 NAX partial is the same bits wherever the row sits in the chunk");
        free(perm);
        hy4_route_free(&p);
    }
    {
        int64_t *sum = malloc(n * sizeof(int64_t)), *part = malloc(n * sizeof(int64_t));
        require_ok(sum && part, "NAX rank alloc");
        ds4_gpu_tensor *x = ds4_gpu_tensor_view(r.gx, 0, n * sizeof(float));
        ds4_gpu_tensor *s = ds4_gpu_tensor_view(r.gs, 0, (uint64_t)T * K * sizeof(int32_t));
        ds4_gpu_tensor *w = ds4_gpu_tensor_view(r.gw, 0, (uint64_t)T * K * sizeof(float));
        require_ok(x && s && w, "NAX rank views");
        for (uint32_t world = 2; world <= 3; world++) {
            memset(sum, 0, n * sizeof(int64_t));
            for (uint32_t rank = 0; rank < world; rank++) {
                require_ok(ds4_gpu_tp_init(rank, world, NULL, 0, 0, 0, NULL, NULL), "tensor world");
                ds4_gpu_tensor *o = poisoned(n * sizeof(int64_t));
                const int ok = nax_experts(&ex, o, s, w, x, T, DS4_GPU_MOE_SUM_I64);
                ds4_gpu_tp_shutdown();
                require_ok(ok && ds4_gpu_tensor_read(o, 0, part, n * sizeof(int64_t)), "rank's NAX experts");
                for (uint64_t i = 0; i < n; i++) sum[i] += part[i];
                ds4_gpu_tensor_free(o);
            }
            require_ok(memcmp(sum, all, n * sizeof(int64_t)) == 0,
                       "the ranks' int64 NAX partials of their own experts sum to one machine's bit for bit");
        }
        int64_t *tiles = tiles_run(&ex, &r, T);
        require_ok(memcmp(tiles, all, n * sizeof(int64_t)) != 0, "the chunk took the NAX experts, not the tiles");
        free(tiles); free(sum); free(part);
        ds4_gpu_tensor_free(x); ds4_gpu_tensor_free(s); ds4_gpu_tensor_free(w);
    }
    const uint64_t rn = (uint64_t)HY4_NAX_REF_ROWS * L;
    double *want = malloc(rn * sizeof(double)), *drop = malloc(rn * sizeof(double));
    require_ok(want && drop, "NAX reference alloc");
    tiles_reference(&ex, &r, HY4_NAX_REF_ROWS, want, drop);
    const double rel = tiles_rel(all, want, rn), dropped = tiles_rel(all, drop, rn);
    require_ok(rel <= HY4_TILE_TOL, "the int64 NAX experts are the double reference's within 2e-3");
    require_ok(dropped > HY4_TILE_TOL, "a dropped router weight exceeds the bound");
    printf("  NAX experts, gate %s, down %s: %u rows within %.2e of the double reference (bound %.0e, a dropped "
           "router weight %.2e); each row the same bits at 96, 97, 1,000 and 1,024 rows and permuted; 2 and 3 "
           "ranks' int64 partials sum to one machine's bit for bit\n", gname, dname, (unsigned)HY4_NAX_REF_ROWS, rel,
           HY4_TILE_TOL, dropped);
    if (gate_type == HY4_Q4_K) {
        const char *const mnames[4] = { "q4kv", "routed64", "routed128", "pair+db" };
        const char *const env = "DS4_CORE_MOE_EXACT_NAX_ROUTED";
        const char *prev = getenv(env);
        char *saved = prev ? strdup(prev) : NULL;
        ds4_gpu_tensor *bo = poisoned(T * ds4_moe_exact_compact_row_bytes(L));
        double ms[4] = { 0 };
        for (int m = 0; m < 4; m++) {
            char buf[4];
            snprintf(buf, sizeof(buf), "%d", m);
            require_ok(setenv(env, buf, 1) == 0, "set exact nax mode");
            int64_t *chk = nax_run(&ex, &r, HY4_NAX_REF_ROWS);
            const double mrel = tiles_rel(chk, want, rn);
            require_ok(mrel <= HY4_TILE_TOL, "each exact NAX mode matches the double reference within 2e-3");
            free(chk);
            require_ok(nax_experts(&ex, bo, r.gs, r.gw, r.gx, T, DS4_GPU_MOE_SUM_COMPACT), "warm exact nax");
            const double t0 = now_sec();
            require_ok(ds4_gpu_begin_commands(), "begin exact nax bench");
            for (int rep = 0; rep < 6; rep++)
                require_ok(ds4_gpu_core_moe_mm_exact_tensor(bo, g_arena.base, g_arena.size, ex.gate, ex.up, ex.down,
                                                            ex.gate_type, ex.down_type, L, L, L, r.gs, r.gw,
                                                            HY4_EXPERTS, HY4_TOPK, 10.0f, r.gx, T,
                                                            DS4_GPU_MOE_SUM_COMPACT),
                           "bench exact nax");
            require_ok(ds4_gpu_end_commands(), "end exact nax bench");
            ms[m] = (now_sec() - t0) * 1e3 / 6.0;
        }
        require_ok(saved ? setenv(env, saved, 1) == 0 : unsetenv(env) == 0, "restore exact nax mode");
        free(saved);
        ds4_gpu_tensor_free(bo);
        printf("  NAX experts bench (gate %s, down %s, T=%u): %s %.2f ms | %s %.2f ms (%.2fx) | %s %.2f ms (%.2fx) | %s %.2f ms (%.2fx)\n",
               gname, dname, (unsigned)T,
               mnames[0], ms[0],
               mnames[1], ms[1], ms[0] / ms[1],
               mnames[2], ms[2], ms[0] / ms[2],
               mnames[3], ms[3], ms[0] / ms[3]);
    }
    free(want); free(drop); free(all);
    hy4_route_free(&r);
    hy4_experts_drop(&ex);
}

enum { HY4_ATTN_SPARSE_TOPK = 8, HY4_ATTN_SPARSE_POS0 = 40 };

static void hy4_attention_select(uint32_t *sel, uint32_t T, uint32_t pos0) {
    for (uint32_t r = 0; r < T; r++) {
        const uint32_t p = pos0 + r;
        const uint32_t row[HY4_ATTN_SPARSE_TOPK] = {p, p - 1u, p - 4u, 3u, 17u, 0xffffffffu, p + 1u, 31u};
        memcpy(sel + (uint64_t)r * HY4_ATTN_SPARSE_TOPK, row, sizeof(row));
    }
}

static double hy4_attention_reference_rel(const float *got, const float *q_abs, const float *q_rope,
                                          const float *ring_l, const float *ring_r, const float *sinks,
                                          const uint32_t *sel, uint32_t NH, uint32_t T, uint32_t KV, uint32_t R,
                                          uint32_t KEY, uint32_t ring, uint32_t pos0, uint32_t window) {
    double worst = 0.0, scale = 0.0;
    double *acc = malloc((uint64_t)KV * sizeof(double));
    uint32_t cand[HY4_ATTN_SPARSE_TOPK + 1024];
    require_ok(acc != NULL, "attention reference alloc");
    for (uint32_t r = 0; r < T; r++) {
        const uint32_t p = pos0 + r;
        uint32_t n = 0;
        if (sel) {
            for (uint32_t i = 0; i < HY4_ATTN_SPARSE_TOPK; i++)
                if (sel[(uint64_t)r * HY4_ATTN_SPARSE_TOPK + i] <= p) cand[n++] = sel[(uint64_t)r * HY4_ATTN_SPARSE_TOPK + i];
        } else {
            for (uint32_t t = p + 1u > window ? p + 1u - window : 0u; t <= p; t++) cand[n++] = t;
        }
        for (uint32_t h = 0; h < NH; h++) {
            const float *qa = q_abs + ((uint64_t)r * NH + h) * KV, *qr = q_rope + ((uint64_t)r * NH + h) * R;
            double s[HY4_ATTN_SPARSE_TOPK + 1024], mx = sinks[h];
            for (uint32_t i = 0; i < n; i++) {
                const uint32_t slot = cand[i] % ring;
                double dot = 0.0;
                for (uint32_t j = 0; j < KV; j++) dot += (double)qa[j] * ring_l[(uint64_t)slot * KV + j];
                for (uint32_t j = 0; j < R; j++) dot += (double)qr[j] * ring_r[(uint64_t)slot * R + j];
                s[i] = dot / sqrt((double)KEY);
                if (s[i] > mx) mx = s[i];
            }
            double sum = exp(sinks[h] - mx);
            for (uint32_t i = 0; i < n; i++) { s[i] = exp(s[i] - mx); sum += s[i]; }
            for (uint32_t j = 0; j < KV; j++) acc[j] = 0.0;
            for (uint32_t i = 0; i < n; i++) {
                const uint32_t slot = cand[i] % ring;
                for (uint32_t j = 0; j < KV; j++) acc[j] += s[i] / sum * ring_l[(uint64_t)slot * KV + j];
            }
            const float *o = got + ((uint64_t)r * NH + h) * KV;
            for (uint32_t j = 0; j < KV; j++) {
                require_ok(isfinite(o[j]), "attention heads are finite");
                if (fabs((double)o[j] - acc[j]) > worst) worst = fabs((double)o[j] - acc[j]);
                if (fabs(acc[j]) > scale) scale = fabs(acc[j]);
            }
        }
    }
    free(acc);
    require_ok(scale > 0.0, "the attention reference is not all zero");
    return worst / scale;
}

static ds4_gpu_tensor *upload_q_rot(const float *rot, uint64_t heads, uint32_t head_w, uint32_t rot_w) {
    const uint64_t n = heads * head_w;
    float *q = malloc(n * sizeof(float));
    require_ok(q != NULL, "query rows alloc");
    memset(q, 0xff, n * sizeof(float));
    for (uint64_t h = 0; h < heads; h++)
        memcpy(q + h * head_w + (head_w - rot_w), rot + h * rot_w, (uint64_t)rot_w * sizeof(float));
    ds4_gpu_tensor *t = upload_f32(q, n);
    free(q);
    return t;
}

static float *round_half(const float *v, uint64_t n) {
    float *r = malloc(n * sizeof(float));
    require_ok(r != NULL, "rounded ring alloc");
    for (uint64_t i = 0; i < n; i++) r[i] = (float)(_Float16)v[i];
    return r;
}

static ds4_gpu_tensor *upload_ring(const float *v, uint64_t n, bool half) {
    if (!half) return upload_f32(v, n);
    _Float16 *h = malloc(n * sizeof(_Float16));
    require_ok(h != NULL, "half ring alloc");
    for (uint64_t i = 0; i < n; i++) h[i] = (_Float16)v[i];
    ds4_gpu_tensor *t = ds4_gpu_tensor_alloc(n * sizeof(_Float16));
    require_ok(t && ds4_gpu_tensor_write(t, 0, h, n * sizeof(_Float16)), "half ring upload");
    free(h);
    return t;
}

static void test_kv_store_half(void) {
    const uint32_t KV = 512, R = 64, RING = 40, T = 13, POS0 = 33;
    float *lat = random_f32((uint64_t)T * KV, -3.0f, 3.0f), *rot = random_f32((uint64_t)T * R, -3.0f, 3.0f);
    ds4_gpu_tensor *glat = upload_f32(lat, (uint64_t)T * KV), *grot = upload_f32(rot, (uint64_t)T * R);
    ds4_gpu_tensor *rl = poisoned((uint64_t)RING * KV * 2u), *rr = poisoned((uint64_t)RING * R * 2u);
    require_ok(ds4_gpu_hy4_kv_store_tensor(rl, rr, glat, grot, KV, R, RING, POS0, T, true), "half KV store");
    _Float16 *hl = malloc((uint64_t)RING * KV * 2u), *hr = malloc((uint64_t)RING * R * 2u);
    require_ok(hl && hr && ds4_gpu_tensor_read(rl, 0, hl, (uint64_t)RING * KV * 2u) &&
               ds4_gpu_tensor_read(rr, 0, hr, (uint64_t)RING * R * 2u), "half KV read");
    for (uint32_t t = 0; t < T; t++) {
        const uint32_t slot = (POS0 + t) % RING;
        for (uint32_t i = 0; i < KV; i++) {
            const _Float16 want = (_Float16)lat[(uint64_t)t * KV + i];
            require_ok(memcmp(&hl[(uint64_t)slot * KV + i], &want, 2) == 0,
                       "the half ring holds each latent rounded to nearest even");
        }
        for (uint32_t i = 0; i < R; i++) {
            const _Float16 want = (_Float16)rot[(uint64_t)t * R + i];
            require_ok(memcmp(&hr[(uint64_t)slot * R + i], &want, 2) == 0,
                       "the half ring holds each rotary value rounded to nearest even");
        }
    }
    printf("  half KV store: %u rows into a ring of %u are the host's round-to-nearest-even halves bit for bit\n",
           T, RING);
    free(lat); free(rot); free(hl); free(hr);
    ds4_gpu_tensor_free(glat); ds4_gpu_tensor_free(grot); ds4_gpu_tensor_free(rl); ds4_gpu_tensor_free(rr);
}

static void test_attention_heads(const char *name, bool sparse, uint32_t NH, uint32_t T, uint32_t world,
                                 const uint32_t *shares) {
    const uint64_t mark = g_arena.used;
    const uint32_t KV = 512, R = 64, ring = 64, LO = 1024, VALUE = 256, KEY = 256;
    const uint32_t pos0 = sparse ? HY4_ATTN_SPARSE_POS0 : 0u, top_k = sparse ? HY4_ATTN_SPARSE_TOPK : 0u;
    double *d;
    const uint64_t sinks = muse_arena_f32(&g_arena, NH, &d, -0.2f, 0.2f);
    free(d);
    const uint64_t oa = hy4_arena_rows(8, LO, (uint64_t)NH * VALUE, 0.03f);
    const uint64_t vb = hy4_arena_rows(8, VALUE, (uint64_t)NH * KV, 0.02f);
    float *q_abs_h = malloc((uint64_t)T * NH * KV * sizeof(float));
    float *q_rope_h = malloc((uint64_t)T * NH * R * sizeof(float));
    float *ring_l_h = malloc((uint64_t)ring * KV * sizeof(float));
    float *ring_r_h = malloc((uint64_t)ring * R * sizeof(float));
    float *gate_h = malloc((uint64_t)T * NH * VALUE * sizeof(float));
    for (uint64_t i = 0; i < (uint64_t)T * NH * KV; i++) q_abs_h[i] = muse_frand() * 0.1f;
    for (uint64_t i = 0; i < (uint64_t)T * NH * R; i++) q_rope_h[i] = muse_frand() * 0.1f;
    for (uint64_t i = 0; i < (uint64_t)ring * KV; i++) ring_l_h[i] = muse_frand() * 0.1f;
    for (uint64_t i = 0; i < (uint64_t)ring * R; i++) ring_r_h[i] = muse_frand() * 0.1f;
    for (uint64_t i = 0; i < (uint64_t)T * NH * VALUE; i++) gate_h[i] = muse_frand() * 2.0f - 1.0f;
    ds4_gpu_tensor *q_abs = upload_f32(q_abs_h, (uint64_t)T * NH * KV);
    ds4_gpu_tensor *q = upload_q_rot(q_rope_h, (uint64_t)T * NH, KEY, R);
    ds4_gpu_tensor *ring_l = upload_f32(ring_l_h, (uint64_t)ring * KV);
    ds4_gpu_tensor *ring_r = upload_f32(ring_r_h, (uint64_t)ring * R);
    ds4_gpu_tensor *gate = upload_f32(gate_h, (uint64_t)T * NH * VALUE);
    uint32_t *sel_h = sparse ? malloc((uint64_t)T * top_k * sizeof(uint32_t)) : NULL;
    ds4_gpu_tensor *sel = NULL;
    if (sparse) {
        require_ok(sel_h != NULL, "selection alloc");
        hy4_attention_select(sel_h, T, pos0);
        sel = ds4_gpu_tensor_alloc((uint64_t)T * top_k * sizeof(uint32_t));
        require_ok(sel && ds4_gpu_tensor_write(sel, 0, sel_h, (uint64_t)T * top_k * sizeof(uint32_t)), "selection write");
    }
    ds4_gpu_tensor *whole = poisoned((uint64_t)T * NH * KV * sizeof(float));
    ds4_gpu_tensor *whole_v = poisoned((uint64_t)T * NH * VALUE * sizeof(float));
    require_ok(ds4_gpu_hy4_attention_tensor(whole, q_abs, q, ring_l, ring_r,
                                            g_arena.base, g_arena.size, sinks, sel,
                                            NH, NH, 0, KV, R, KEY, ring, pos0, T, 512, top_k, sparse, false),
               "whole attention");
    require_ok(ds4_gpu_core_head_rowdot_rows_tensor(whole_v, whole, g_arena.base, g_arena.size, vb, 8,
                                                    NH, NH, 0, KV, KV, VALUE, T), "whole value absorption");
    require_ok(ds4_gpu_hy4_gate_mul_tensor(whole_v, gate, NH, VALUE, T), "whole attention gate");
    float *whole_h = download_f32(whole, (uint64_t)T * NH * KV);
    const double attn_rel = hy4_attention_reference_rel(whole_h, q_abs_h, q_rope_h, ring_l_h, ring_r_h,
                                                        (const float *)(g_arena.base + sinks), sel_h, NH, T, KV, R,
                                                        KEY, ring, pos0, 512);
    require_ok(attn_rel < 1e-5, sparse ? "the sparse heads attend to the selected rows within 1e-5"
                                       : "the window heads attend to the window within 1e-5");
    float *whole_v_h = download_f32(whole_v, (uint64_t)T * NH * VALUE);
    ds4_gpu_tensor *whole_a = poisoned((uint64_t)T * LO * sizeof(float));
    require_ok(ds4_gpu_matmul_q8_0_tensor(whole_a, g_arena.base, g_arena.size, oa, (uint64_t)NH * VALUE, LO,
                                          whole_v, T), "whole output projection");
    float *whole_a_h = download_f32(whole_a, (uint64_t)T * LO);
    float *sum = calloc((uint64_t)T * LO, sizeof(float));
    require_ok(sum != NULL, "sum alloc");
    for (uint32_t r = 0; r < world; r++) {
        uint32_t h0 = 0;
        for (uint32_t p = 0; p < r; p++) h0 += shares[p];
        const uint32_t hrun = shares[r];
        ds4_gpu_tensor *part = poisoned((uint64_t)T * NH * KV * sizeof(float));
        require_ok(ds4_gpu_hy4_attention_tensor(part, q_abs, q, ring_l, ring_r,
                                                g_arena.base, g_arena.size, sinks, sel,
                                                NH, hrun, h0, KV, R, KEY, ring, pos0, T, 512, top_k, sparse, false),
                   "rank attention");
        float *part_h = download_f32(part, (uint64_t)T * NH * KV);
        for (uint32_t t = 0; t < T; t++)
            require_ok(memcmp(part_h + ((uint64_t)t * NH + h0) * KV,
                              whole_h + ((uint64_t)t * NH + h0) * KV,
                              (uint64_t)hrun * KV * sizeof(float)) == 0,
                       "rank's heads are the whole's");
        ds4_gpu_tensor *part_v = poisoned((uint64_t)T * NH * VALUE * sizeof(float));
        require_ok(ds4_gpu_core_head_rowdot_rows_tensor(part_v, part, g_arena.base, g_arena.size, vb, 8,
                                                        hrun, NH, h0, KV, KV, VALUE, T),
                   "rank value absorption");
        require_ok(ds4_gpu_hy4_gate_mul_tensor(part_v, gate, NH, VALUE, T), "rank attention gate");
        float *part_v_h = download_f32(part_v, (uint64_t)T * NH * VALUE);
        for (uint32_t t = 0; t < T; t++)
            require_ok(memcmp(part_v_h + ((uint64_t)t * NH + h0) * VALUE,
                              whole_v_h + ((uint64_t)t * NH + h0) * VALUE,
                              (uint64_t)hrun * VALUE * sizeof(float)) == 0,
                       "rank's gated heads are the whole's");
        ds4_gpu_tensor *part_a = poisoned((uint64_t)T * LO * sizeof(float));
        require_ok(ds4_gpu_hy4_attn_out_kslice_tensor(part_a, g_arena.base, g_arena.size, oa, NH, VALUE,
                                                      h0, hrun, LO, part_v, T),
                   "rank output projection");
        float *part_a_h = download_f32(part_a, (uint64_t)T * LO);
        for (uint64_t i = 0; i < (uint64_t)T * LO; i++) sum[i] += part_a_h[i];
        free(part_a_h); free(part_v_h); free(part_h);
        ds4_gpu_tensor_free(part_a); ds4_gpu_tensor_free(part_v); ds4_gpu_tensor_free(part);
    }
    double worst = 0.0, scale = 0.0;
    for (uint64_t i = 0; i < (uint64_t)T * LO; i++) {
        require_ok(isfinite(sum[i]) && isfinite(whole_a_h[i]), "output projections are finite");
        const double diff = fabs((double)sum[i] - (double)whole_a_h[i]);
        if (diff > worst) worst = diff;
        if (fabs((double)whole_a_h[i]) > scale) scale = fabs((double)whole_a_h[i]);
    }
    require_ok(scale > 0.0, "whole output projection is not all zero");
    const double rel = worst / scale;
    require_ok(rel < 1e-5, "ranks' output projection sums to the whole's");
    printf("  %s: %u heads within %.1e of the reference; in %u ranks they are the whole's heads bit for bit; "
           "their output projections sum to the whole's within %.1e, T=%u\n",
           name, NH, attn_rel, world, rel, T);
    free(whole_h); free(whole_v_h); free(whole_a_h);
    ds4_gpu_tensor_free(whole); ds4_gpu_tensor_free(whole_v); ds4_gpu_tensor_free(whole_a);
    ds4_gpu_tensor_free(q_abs); ds4_gpu_tensor_free(q);
    ds4_gpu_tensor_free(ring_l); ds4_gpu_tensor_free(ring_r); ds4_gpu_tensor_free(gate);
    if (sel) ds4_gpu_tensor_free(sel);
    free(q_abs_h); free(q_rope_h); free(ring_l_h); free(ring_r_h); free(gate_h); free(sel_h);
    free(sum);
    g_arena.used = mark;
}

static void test_attn_out_rows(uint32_t NH, uint32_t world, const uint32_t *shares) {
    const uint64_t mark = g_arena.used;
    const uint32_t VALUE = 256, LO = 1024, T = 17;
    const uint64_t W = (uint64_t)NH * VALUE, ob = (uint64_t)LO * sizeof(float);
    const uint64_t oa = hy4_arena_rows(8, LO, W, 0.03f);
    float *heads_h = malloc((uint64_t)T * W * sizeof(float));
    require_ok(heads_h != NULL, "heads alloc");
    for (uint64_t i = 0; i < (uint64_t)T * W; i++) heads_h[i] = muse_frand();
    ds4_gpu_tensor *heads = upload_f32(heads_h, (uint64_t)T * W);
    uint32_t h0 = 0;
    for (uint32_t r = 0; r < world; r++) {
        const uint32_t hrun = shares[r];
        ds4_gpu_tensor *part = poisoned((uint64_t)T * ob);
        require_ok(ds4_gpu_hy4_attn_out_kslice_tensor(part, g_arena.base, g_arena.size, oa, NH, VALUE,
                                                      h0, hrun, LO, heads, T), "rank's 17-row projection");
        float *got = download_f32(part, (uint64_t)T * LO);
        require_ok(memcmp(got + (uint64_t)8 * LO, got, ob) != 0, "row 8's projection is not row 0's");
        for (uint32_t t = 0; t < T; t++) {
            ds4_gpu_tensor *hv = ds4_gpu_tensor_view(heads, (uint64_t)t * W * sizeof(float), W * sizeof(float));
            ds4_gpu_tensor *one = poisoned(ob);
            require_ok(hv && ds4_gpu_hy4_attn_out_kslice_tensor(one, g_arena.base, g_arena.size, oa, NH, VALUE,
                                                                h0, hrun, LO, hv, 1), "one row's projection");
            float *want = download_f32(one, LO);
            require_ok(memcmp(got + (uint64_t)t * LO, want, ob) == 0,
                       "each of 17 rows' projection is its own row's projection bit for bit");
            free(want);
            ds4_gpu_tensor_free(hv); ds4_gpu_tensor_free(one);
        }
        free(got);
        ds4_gpu_tensor_free(part);
        h0 += hrun;
    }
    require_ok(h0 == NH, "the ranks' heads cover every head");
    printf("  %u heads in %u ranks, heads from 0 and past it: each of 17 rows' output projection is that row "
           "projected alone, bit for bit\n", NH, world);
    free(heads_h);
    ds4_gpu_tensor_free(heads);
    g_arena.used = mark;
}

static float *fusion_single(uint64_t w, uint32_t in, uint32_t out, const ds4_gpu_tensor *x) {
    ds4_gpu_tensor *o = poisoned((uint64_t)out * sizeof(float));
    require_ok(ds4_gpu_matmul_q8_0_tensor(o, g_arena.base, g_arena.size, w, in, out, x, 1), "one-row matvec");
    float *h = download_f32(o, out);
    ds4_gpu_tensor_free(o);
    return h;
}

static void fusion_join(const char *what, uint32_t in, uint32_t n, const uint32_t *outs, bool own) {
    ds4_gpu_tensor *xs[4] = { NULL, NULL, NULL, NULL };
    for (uint32_t i = 0; i < (own ? n : 1u); i++) {
        float *xh = malloc((uint64_t)in * sizeof(float));
        require_ok(xh != NULL, "join input alloc");
        for (uint32_t k = 0; k < in; k++) xh[k] = muse_frand();
        xs[i] = upload_f32(xh, in);
        free(xh);
    }
    ds4_gpu_matvec_join_item items[4];
    for (uint32_t i = 0; i < n; i++) {
        items[i] = (ds4_gpu_matvec_join_item){ poisoned((uint64_t)outs[i] * sizeof(float)),
                                               hy4_arena_rows(8, outs[i], in, 0.02f), 8, outs[i],
                                               own ? xs[i] : NULL };
    }
    require_ok(ds4_gpu_matmul_join_decode_takes(items, (int)n, in), "the join takes these shapes");
    require_ok(ds4_gpu_matmul_join_decode_tensor(items, (int)n, g_arena.base, g_arena.size, in, xs[0]),
               "joined matvecs");
    for (uint32_t i = 0; i < n; i++) {
        float *want = fusion_single(items[i].weight_offset, in, outs[i], own ? xs[i] : xs[0]);
        float *got = download_f32(items[i].out, outs[i]);
        require_ok(memcmp(got, want, (uint64_t)outs[i] * sizeof(float)) == 0,
                   "each joined output is the one-row matvec's bits");
        free(got); free(want);
        ds4_gpu_tensor_free(items[i].out);
    }
    printf("  join %s: %u matrices, %s %u-wide row, are each the one-row matvec bit for bit\n", what, n,
           own ? "each from its own" : "from one", in);
    for (uint32_t i = 0; i < 4u; i++)
        if (xs[i]) ds4_gpu_tensor_free(xs[i]);
}

static void fusion_swiglu(const char *what, uint32_t in, uint32_t out) {
    float *xh = malloc((uint64_t)in * sizeof(float));
    require_ok(xh != NULL, "SwiGLU input alloc");
    for (uint32_t i = 0; i < in; i++) xh[i] = 4.0f * muse_frand();
    ds4_gpu_tensor *x = upload_f32(xh, in);
    const uint64_t wg = hy4_arena_rows(8, out, in, 0.05f), wu = hy4_arena_rows(8, out, in, 0.05f);
    const uint64_t ob = (uint64_t)out * sizeof(float);
    ds4_gpu_tensor *gate = poisoned(ob), *up = poisoned(ob), *mid = poisoned(ob), *fused = poisoned(ob);
    require_ok(ds4_gpu_matmul_q8_0_tensor(gate, g_arena.base, g_arena.size, wg, in, out, x, 1) &&
               ds4_gpu_matmul_q8_0_tensor(up, g_arena.base, g_arena.size, wu, in, out, x, 1) &&
               ds4_gpu_swiglu_tensor(mid, gate, up, out, 0.0f, 1.0f), "separate gate, up and SwiGLU");
    require_ok(ds4_gpu_shared_mid_swiglu_q8_0_tensor(fused, g_arena.base, g_arena.size, wg, wu, in, out, x, 0.0f),
               "fused gate, up and SwiGLU");
    float *want = download_f32(mid, out), *got = download_f32(fused, out), *gh = download_f32(gate, out);
    float lo = 0.0f, hi = 0.0f;
    for (uint32_t i = 0; i < out; i++) {
        if (gh[i] < lo) lo = gh[i];
        if (gh[i] > hi) hi = gh[i];
    }
    require_ok(lo < -1.0f && hi > 1.0f, "the gates reach both sides of the SiLU's bend");
    require_ok(memcmp(got, want, ob) == 0, "the fused SwiGLU is the separate one's bits");
    printf("  fused SwiGLU %s: %u -> %u, gates %.1f to %.1f, the separate gate, up and SwiGLU bit for bit\n", what,
           in, out, lo, hi);
    free(want); free(got); free(gh); free(xh);
    ds4_gpu_tensor_free(x); ds4_gpu_tensor_free(gate); ds4_gpu_tensor_free(up);
    ds4_gpu_tensor_free(mid); ds4_gpu_tensor_free(fused);
}

static void fusion_join_rows_case(const char *what, uint32_t in, uint32_t n, const uint32_t *outs, bool own,
                                  uint32_t rows, bool bench) {
    ds4_gpu_tensor *xs[4] = { NULL, NULL, NULL, NULL };
    for (uint32_t i = 0; i < (own ? n : 1u); i++) {
        const uint64_t elems = (uint64_t)rows * in;
        float *xh = malloc(elems * sizeof(float));
        require_ok(xh != NULL, "join rows input alloc");
        for (uint64_t k = 0; k < elems; k++) xh[k] = muse_frand();
        xs[i] = upload_f32(xh, elems);
        free(xh);
    }
    ds4_gpu_matvec_join_item items[4];
    ds4_gpu_tensor *refs[4] = { NULL, NULL, NULL, NULL };
    for (uint32_t i = 0; i < n; i++) {
        const uint64_t ob = (uint64_t)rows * outs[i] * sizeof(float);
        items[i] = (ds4_gpu_matvec_join_item){ poisoned(ob), hy4_arena_rows(8, outs[i], in, 0.02f), 8, outs[i],
                                               own ? xs[i] : NULL };
        refs[i] = poisoned(ob);
    }
    require_ok(ds4_gpu_matmul_join_rows_takes(items, (int)n, in, rows), "the rows join takes these shapes");
    require_ok(ds4_gpu_matmul_join_rows_tensor(items, (int)n, g_arena.base, g_arena.size, in, xs[0], rows),
               "joined rows matvecs");
    for (uint32_t i = 0; i < n; i++) {
        const ds4_gpu_tensor *xin = own ? xs[i] : xs[0];
        require_ok(ds4_gpu_matmul_q8_0_tensor(refs[i], g_arena.base, g_arena.size, items[i].weight_offset, in,
                                              outs[i], xin, rows),
                   "separate multi-row matvec");
        const uint64_t elems = (uint64_t)rows * outs[i];
        float *got = download_f32(items[i].out, elems);
        float *want = download_f32(refs[i], elems);
        require_ok(memcmp(got, want, elems * sizeof(float)) == 0,
                   "each joined rows output is the separate multi-row matvec bit for bit");
        free(got); free(want);
    }
    if (bench) {
        enum { WARM = 10, ITERS = 60 };
        for (int it = 0; it < WARM; it++) {
            require_ok(ds4_gpu_begin_commands(), "bench warm begin");
            for (uint32_t i = 0; i < n; i++)
                require_ok(ds4_gpu_matmul_q8_0_tensor(refs[i], g_arena.base, g_arena.size, items[i].weight_offset, in,
                                                      outs[i], own ? xs[i] : xs[0], rows), "bench sep warm");
            require_ok(ds4_gpu_matmul_join_rows_tensor(items, (int)n, g_arena.base, g_arena.size, in, xs[0], rows),
                       "bench join warm");
            require_ok(ds4_gpu_end_commands(), "bench warm end");
        }
        ds4_gpu_synchronize();
        double t0 = now_sec();
        require_ok(ds4_gpu_begin_commands(), "bench sep begin");
        for (int it = 0; it < ITERS; it++) {
            for (uint32_t i = 0; i < n; i++)
                require_ok(ds4_gpu_matmul_q8_0_tensor(refs[i], g_arena.base, g_arena.size, items[i].weight_offset, in,
                                                      outs[i], own ? xs[i] : xs[0], rows), "bench sep");
        }
        require_ok(ds4_gpu_end_commands(), "bench sep end");
        ds4_gpu_synchronize();
        double sep_us = (now_sec() - t0) * 1e6 / ITERS;

        t0 = now_sec();
        require_ok(ds4_gpu_begin_commands(), "bench join begin");
        for (int it = 0; it < ITERS; it++) {
            require_ok(ds4_gpu_matmul_join_rows_tensor(items, (int)n, g_arena.base, g_arena.size, in, xs[0], rows),
                       "bench join");
        }
        require_ok(ds4_gpu_end_commands(), "bench join end");
        ds4_gpu_synchronize();
        double join_us = (now_sec() - t0) * 1e6 / ITERS;
        printf("  join rows T=%u %s: %u matrices (%s %u-wide): bit-exact, sep %.1f us -> join %.1f us (%.2fx)\n",
               rows, what, n, own ? "own" : "shared", in, sep_us, join_us, sep_us / join_us);
    }
    for (uint32_t i = 0; i < n; i++) {
        ds4_gpu_tensor_free(items[i].out);
        ds4_gpu_tensor_free(refs[i]);
    }
    for (uint32_t i = 0; i < 4u; i++)
        if (xs[i]) ds4_gpu_tensor_free(xs[i]);
}

static void test_decode_fusion(void) {
    const uint64_t mark = g_arena.used;
    const uint32_t from_normed[4] = { 1024, 576, 16384, 128 }, from_q[2] = { 8192, 2048 }, from_k[2] = { 128, 128 };
    const uint32_t from_ffn[3] = { 1536, 1536, 1536 }, to_ffn[2] = { 3072, 3072 }, dense_gu[2] = { 13824, 13824 };
    const uint32_t odd_outs[2] = { 127, 129 };
    fusion_join("q_a, kv_a, gate, indexer key", 3072, 4, from_normed, false);
    fusion_join("q_a, kv_a, gate", 3072, 3, from_normed, false);
    fusion_join("q_b, indexer query", 1024, 2, from_q, false);
    fusion_join("compressor value, gate", 128, 2, from_k, false);
    fusion_join("latent down, shared gate, shared up", 3072, 3, from_ffn, false);
    fusion_join("expert up, shared down", 1536, 2, to_ffn, true);
    fusion_swiglu("shared expert", 3072, 1536);
    fusion_swiglu("leading dense", 3072, 13824);
    fusion_swiglu("DFly2 hidden correction", 6144, 3072);
    g_arena.used = mark;
    ds4_gpu_tensor *dummy = poisoned(256u * sizeof(float));
    ds4_gpu_matvec_join_item bad[2] = {
        { dummy, 0, 8, 128, NULL },
        { dummy, 0, 8, 128, NULL },
    };
    require_ok(!ds4_gpu_matmul_join_rows_takes(bad, 1, 3072, 5), "rows join rejects count=1");
    require_ok(!ds4_gpu_matmul_join_rows_takes(bad, 5, 3072, 5), "rows join rejects count=5");
    require_ok(!ds4_gpu_matmul_join_rows_takes(bad, 2, 3072, 1), "rows join rejects n_rows=1");
    require_ok(!ds4_gpu_matmul_join_rows_takes(bad, 2, 3072, 9), "rows join rejects n_rows=9");
    require_ok(!ds4_gpu_matmul_join_rows_takes(bad, 2, 30, 5), "rows join rejects unaligned in_dim");
    bad[1].out_dim = 65537u;
    require_ok(!ds4_gpu_matmul_join_rows_takes(bad, 2, 3072, 5), "rows join rejects out_dim > 65536");
    bad[1].out_dim = 128u;
    bad[1].weight_type = 14;
    require_ok(!ds4_gpu_matmul_join_rows_takes(bad, 2, 3072, 5), "rows join rejects Q6_K");
    ds4_gpu_tensor_free(dummy);
    for (uint32_t r = 2u; r <= 8u; r++) {
        g_arena.used = mark;
        fusion_join_rows_case("latent down, shared gate, shared up", 3072, 3, from_ffn, false, r, r == 5u);
        fusion_join_rows_case("expert up, shared down", 1536, 2, to_ffn, true, r, r == 5u);
        fusion_join_rows_case("compressor value, gate", 128, 2, from_k, false, r, false);
        fusion_join_rows_case("odd output rows", 128, 2, odd_outs, false, r, false);
        if (r == 2u || r == 5u || r == 8u) {
            fusion_join_rows_case("q_a, kv_a, gate, indexer key", 3072, 4, from_normed, false, r, r == 5u);
            fusion_join_rows_case("q_b, indexer query", 1024, 2, from_q, false, r, r == 5u);
            fusion_join_rows_case("leading dense gate, up", 3072, 2, dense_gu, false, r, r == 5u);
        }
    }
    printf("  joined rows T=2..8 bit-exact across all HY4 shapes\n");
    g_arena.used = mark;
}

enum { HY4_HEAD_MM_ROWS = 1024, HY4_HEAD_MM_HEADS = 64 };

#define HY4_HEAD_MM_TOL 1e-3

static float *head_mm_run(const ds4_gpu_tensor *x, uint64_t w, uint32_t n_in, uint32_t x_stride, uint32_t n_out,
                          uint32_t h0, uint32_t hrun, uint32_t rows, bool mm) {
    const uint32_t NH = HY4_HEAD_MM_HEADS;
    const uint64_t n = (uint64_t)rows * NH * n_out;
    ds4_gpu_tensor *out = poisoned(n * sizeof(float));
    require_ok(mm ? ds4_gpu_core_head_mm_rows_tensor(out, x, g_arena.base, g_arena.size, w, 8, hrun, NH, h0, n_in,
                                                     x_stride, n_out, rows)
                  : ds4_gpu_core_head_rowdot_rows_tensor(out, x, g_arena.base, g_arena.size, w, 8, hrun, NH, h0,
                                                         n_in, x_stride, n_out, rows),
               mm ? "head matmul" : "head row dot");
    float *h = download_f32(out, n);
    ds4_gpu_tensor_free(out);
    return h;
}

static void test_head_rejections(const ds4_gpu_tensor *x, uint64_t w, uint32_t n_in,
                                 uint32_t x_stride, uint32_t n_out, bool mm) {
    const uint32_t heads = HY4_HEAD_MM_HEADS;
    const uint64_t x_bytes = (uint64_t)heads * x_stride * sizeof(float);
    const uint64_t out_bytes = (uint64_t)heads * n_out * sizeof(float);
    ds4_gpu_tensor *out = ds4_gpu_tensor_alloc(out_bytes);
    ds4_gpu_tensor *short_x = ds4_gpu_tensor_view(x, 0, x_bytes - sizeof(float));
    ds4_gpu_tensor *short_out = ds4_gpu_tensor_view(out, 0, out_bytes - sizeof(float));
    ds4_gpu_tensor *misaligned_x = ds4_gpu_tensor_view(x, mm ? sizeof(float) : 1u, x_bytes);
    require_ok(out && short_x && short_out && misaligned_x, "head geometry buffers");
    int (*run)(ds4_gpu_tensor *, const ds4_gpu_tensor *, const void *, uint64_t, uint64_t,
               uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t) =
        mm ? ds4_gpu_core_head_mm_rows_tensor : ds4_gpu_core_head_rowdot_rows_tensor;
    require_ok(ds4_gpu_begin_commands() && ds4_gpu_tape_begin(), "begin head validation tape");
    require_ok(!run(out, x, g_arena.base, g_arena.size, w, HY4_Q8_0, 1, heads, heads + 1u,
                    n_in, x_stride, n_out, 1), "head start beyond total");
    require_ok(!run(out, x, g_arena.base, g_arena.size, w, HY4_Q8_0, 2, heads, heads - 1u,
                    n_in, x_stride, n_out, 1), "head run extends beyond total");
    require_ok(!run(out, x, g_arena.base, g_arena.size, w, HY4_Q8_0, 1, heads, 0,
                    0, x_stride, n_out, 1), "head input width must be nonzero");
    require_ok(!run(out, x, g_arena.base, g_arena.size, w, HY4_Q8_0, 1, heads, 0,
                    n_in, n_in - 1u, n_out, 1), "head input stride is shorter than its width");
    require_ok(!run(out, short_x, g_arena.base, g_arena.size, w, HY4_Q8_0, heads, heads, 0,
                    n_in, x_stride, n_out, 1), "incomplete head input tensor");
    require_ok(!run(short_out, x, g_arena.base, g_arena.size, w, HY4_Q8_0, heads, heads, 0,
                    n_in, x_stride, n_out, 1), "incomplete head output tensor");
    require_ok(!run(out, x, g_arena.base, g_arena.size, g_arena.size - 64u, HY4_Q8_0, heads, heads, 0,
                    n_in, x_stride, n_out, 1), "incomplete head weight mapping");
    require_ok(!run(out, misaligned_x, g_arena.base, g_arena.size, w, HY4_Q8_0, heads, heads, 0,
                    n_in, x_stride, n_out, 1), "head input is not aligned for its shader load");
    if (!mm) {
        require_ok(!run(out, x, g_arena.base, g_arena.size, w, HY4_Q4_K, 1, heads, 0,
                        64, x_stride, n_out, 1), "head row dot requires a complete Q4_K block");
    }
    void *tape = ds4_gpu_tape_end();
    require_ok(tape && ds4_gpu_tape_steps(tape) == 0, "invalid head geometry records no dispatches");
    ds4_gpu_tape_free(tape);
    require_ok(ds4_gpu_end_commands(), "end head validation batch");
    ds4_gpu_tensor_free(misaligned_x);
    ds4_gpu_tensor_free(short_out);
    ds4_gpu_tensor_free(short_x);
    ds4_gpu_tensor_free(out);
}

static void test_head_mm(const char *name, uint32_t n_in, uint32_t x_stride, uint32_t n_out) {
    const uint64_t mark = g_arena.used;
    const uint32_t NH = HY4_HEAD_MM_HEADS, T = HY4_HEAD_MM_ROWS;
    require_ok(ds4_gpu_core_head_mm_rows_available(8, n_in, x_stride, n_out), "the head matmul takes Q8_0 here");
    require_ok(!ds4_gpu_core_head_mm_rows_available(HY4_Q8_0, 0, x_stride, n_out) &&
               !ds4_gpu_core_head_mm_rows_available(HY4_Q8_0, n_in, x_stride, 0),
               "head matmul availability rejects zero widths");
    require_ok(!ds4_gpu_core_head_mm_rows_available(HY4_Q6_K, 64, 64, n_out),
               "head matmul availability requires a complete Q6_K block");
    const uint32_t oversized = (uint32_t)INT32_MAX + 1u;
    require_ok(!ds4_gpu_core_head_mm_rows_available(HY4_Q8_0, oversized, oversized, n_out) &&
               !ds4_gpu_core_head_mm_rows_available(HY4_Q8_0, n_in, oversized, n_out) &&
               !ds4_gpu_core_head_mm_rows_available(HY4_Q8_0, n_in, x_stride, oversized),
               "head matmul availability rejects widths and strides beyond signed kernel limits");
    double *wd;
    const uint64_t w = muse_arena_rows(&g_arena, 8, (uint64_t)NH * n_out, n_in, &wd, 0.02f);
    const uint64_t nx = (uint64_t)T * NH * x_stride, row_out = (uint64_t)NH * n_out;
    float *xh = malloc(nx * sizeof(float)), *ph = malloc(nx * sizeof(float));
    require_ok(wd && xh && ph, "head matmul inputs alloc");
    for (uint64_t i = 0; i < nx; i++) xh[i] = muse_frand();
    for (uint32_t t = 0; t < T; t++)
        memcpy(ph + (uint64_t)t * NH * x_stride, xh + (uint64_t)((t * 389u) % T) * NH * x_stride,
               (uint64_t)NH * x_stride * sizeof(float));
    ds4_gpu_tensor *x = upload_f32(xh, nx), *xp = upload_f32(ph, nx);
    test_head_rejections(x, w, n_in, x_stride, n_out, true);
    float *all = head_mm_run(x, w, n_in, x_stride, n_out, 0, NH, T, true);
    double worst = 0.0;
    const uint32_t ref_rows[] = { 0, 1, 95, 96, 511, T - 1u };
    for (size_t k = 0; k < sizeof(ref_rows) / sizeof(ref_rows[0]); k++) {
        const uint32_t t = ref_rows[k];
        for (uint32_t h = 0; h < NH; h++) {
            double diff = 0.0, scale = 0.0;
            for (uint32_t o = 0; o < n_out; o++) {
                const double *wr = wd + ((uint64_t)h * n_out + o) * n_in;
                const float *xr = xh + ((uint64_t)t * NH + h) * x_stride;
                double ref = 0.0;
                for (uint32_t i = 0; i < n_in; i++) ref += wr[i] * (double)xr[i];
                const float got = all[(uint64_t)t * row_out + (uint64_t)h * n_out + o];
                require_ok(isfinite(got), "head matmul outputs are finite");
                if (fabs((double)got - ref) > diff) diff = fabs((double)got - ref);
                if (fabs(ref) > scale) scale = fabs(ref);
            }
            require_ok(scale > 0.0, "a reference head is not all zero");
            if (diff / scale > worst) worst = diff / scale;
        }
    }
    require_ok(worst <= HY4_HEAD_MM_TOL, "the head matmul is the double reference's within 1e-3");
    const uint32_t counts[] = { 96, 97 };
    for (size_t c = 0; c < sizeof(counts) / sizeof(counts[0]); c++) {
        float *part = head_mm_run(x, w, n_in, x_stride, n_out, 0, NH, counts[c], true);
        require_ok(memcmp(part, all, (uint64_t)counts[c] * row_out * sizeof(float)) == 0,
                   "each row's heads are the same bits at 96, 97 and 1,024 rows");
        free(part);
    }
    float *perm = head_mm_run(xp, w, n_in, x_stride, n_out, 0, NH, T, true);
    for (uint32_t t = 0; t < T; t++)
        require_ok(memcmp(perm + (uint64_t)t * row_out, all + (uint64_t)((t * 389u) % T) * row_out,
                          row_out * sizeof(float)) == 0,
                   "a row's heads are the same bits wherever the row sits in the chunk");
    free(perm);
    const uint32_t runs[3][2] = { { 0, 21 }, { 21, 22 }, { 43, 21 } };
    for (uint32_t s = 0; s < 3u; s++) {
        const uint32_t h0 = runs[s][0], hrun = runs[s][1];
        float *got = head_mm_run(x, w, n_in, x_stride, n_out, h0, hrun, T, true);
        for (uint32_t t = 0; t < T; t++) {
            const float *gr = got + (uint64_t)t * row_out;
            require_ok(memcmp(gr + (uint64_t)h0 * n_out, all + (uint64_t)t * row_out + (uint64_t)h0 * n_out,
                              (uint64_t)hrun * n_out * sizeof(float)) == 0,
                       "a rank's heads are the whole run's bit for bit");
            for (uint64_t i = 0; i < row_out; i++) {
                if (i >= (uint64_t)h0 * n_out && i < (uint64_t)(h0 + hrun) * n_out) continue;
                uint32_t bits;
                memcpy(&bits, gr + i, sizeof(bits));
                require_ok(bits == 0xffffffffu, "heads outside the run keep their poison");
            }
        }
        free(got);
    }
    float *dot = head_mm_run(x, w, n_in, x_stride, n_out, 0, NH, T, false);
    require_ok(memcmp(dot, all, (uint64_t)T * row_out * sizeof(float)) != 0,
               "the chunk took the matmul, not the row dot");
    free(dot);
    printf("  head matmul %s (%u heads, %u -> %u, stride %u): within %.2e of the double reference (bound %.0e); "
           "each row the same bits at 96, 97 and 1,024 rows and permuted; heads 0+21, 21+22 and 43+21 are the "
           "whole run's\n", name, NH, n_in, n_out, x_stride, worst, HY4_HEAD_MM_TOL);
    free(all); free(xh); free(ph); free(wd);
    ds4_gpu_tensor_free(x); ds4_gpu_tensor_free(xp);
    g_arena.used = mark;
}

static float *f32_mv_run(uint64_t w, uint32_t in_dim, uint32_t out_dim, const float *x, uint32_t rows) {
    ds4_gpu_tensor *gx = upload_f32(x, (uint64_t)rows * in_dim);
    ds4_gpu_tensor *out = poisoned((uint64_t)rows * out_dim * sizeof(float));
    require_ok(rows == 1u ? ds4_gpu_matmul_f32_tensor(out, g_arena.base, g_arena.size, w, in_dim, out_dim, gx, 1)
                          : ds4_gpu_matmul_f32_rows_exact_tensor(out, g_arena.base, g_arena.size, w, in_dim, out_dim,
                                                                 gx, rows),
               rows == 1u ? "f32 one-row matvec" : "f32 rows-exact matvec");
    float *h = download_f32(out, (uint64_t)rows * out_dim);
    ds4_gpu_tensor_free(gx);
    ds4_gpu_tensor_free(out);
    return h;
}

static void test_f32_matvec(const char *name, uint32_t in_dim, uint32_t out_dim) {
    const uint64_t mark = g_arena.used;
    const uint32_t T = 8;
    require_ok(getenv("DS4_METAL_PLAIN_MV_NR0") == NULL, "the suite runs with the default matvec grouping");
    double *wd;
    const uint64_t w = muse_arena_f32(&g_arena, (uint64_t)in_dim * out_dim, &wd, -0.05f, 0.05f);
    float *x = random_f32((uint64_t)T * in_dim, -1.0f, 1.0f);
    float *one[8];
    for (uint32_t t = 0; t < T; t++) {
        one[t] = f32_mv_run(w, in_dim, out_dim, x + (uint64_t)t * in_dim, 1);
        double worst = 0.0;
        for (uint32_t o = 0; o < out_dim; o++) {
            double ref = 0.0;
            for (uint32_t i = 0; i < in_dim; i++) ref += wd[(uint64_t)o * in_dim + i] * (double)x[(uint64_t)t * in_dim + i];
            const double err = fabs((double)one[t][o] - ref);
            if (!(err <= worst)) worst = err;
        }
        require_ok(worst <= 1e-4, "the f32 one-row matvec is the double reference's within 1e-4");
    }
    require_ok(setenv("DS4_METAL_PLAIN_MV_NR0", "1", 1) == 0, "one output a threadgroup");
    for (uint32_t t = 0; t < T; t++) {
        float *narrow = f32_mv_run(w, in_dim, out_dim, x + (uint64_t)t * in_dim, 1);
        require_ok(memcmp(narrow, one[t], out_dim * sizeof(float)) == 0,
                   "four outputs a threadgroup are one output a threadgroup's bits");
        free(narrow);
    }
    require_ok(unsetenv("DS4_METAL_PLAIN_MV_NR0") == 0, "default outputs a threadgroup");
    for (uint32_t rows = 2; rows <= T; rows++) {
        float *many = f32_mv_run(w, in_dim, out_dim, x, rows);
        for (uint32_t t = 0; t < rows; t++)
            require_ok(memcmp(many + (uint64_t)t * out_dim, one[t], out_dim * sizeof(float)) == 0,
                       "a row of the rows-exact matvec is the one-row matvec's bits");
        free(many);
    }
    printf("  f32 matvec %s (%u -> %u): one row within 1e-4 of the double reference, the same bits at one output a "
           "threadgroup and in the rows-exact matvec at 2 to %u rows\n", name, in_dim, out_dim, T);
    for (uint32_t t = 0; t < T; t++) free(one[t]);
    free(x); free(wd);
    g_arena.used = mark;
}

static void test_head_rowdot(const char *name, uint32_t n_in, uint32_t x_stride, uint32_t n_out) {
    const uint64_t mark = g_arena.used;
    const uint32_t NH = HY4_HEAD_MM_HEADS, T = 97;
    double *wd;
    const uint64_t w = muse_arena_rows(&g_arena, 8, (uint64_t)NH * n_out, n_in, &wd, 0.02f);
    const uint64_t nx = (uint64_t)T * NH * x_stride, row_out = (uint64_t)NH * n_out;
    float *xh = malloc(nx * sizeof(float));
    require_ok(wd && xh, "head row dot inputs alloc");
    for (uint64_t i = 0; i < nx; i++) xh[i] = muse_frand() * 2.0f - 1.0f;
    ds4_gpu_tensor *x = upload_f32(xh, nx);
    test_head_rejections(x, w, n_in, x_stride, n_out, false);
    float *all = head_mm_run(x, w, n_in, x_stride, n_out, 0, NH, T, false);
    double worst = 0.0;
    for (uint32_t t = 0; t < T; t += 16u) {
        for (uint32_t h = 0; h < NH; h++) {
            double diff = 0.0, scale = 0.0;
            for (uint32_t o = 0; o < n_out; o++) {
                const double *wr = wd + ((uint64_t)h * n_out + o) * n_in;
                const float *xr = xh + ((uint64_t)t * NH + h) * x_stride;
                double ref = 0.0;
                for (uint32_t i = 0; i < n_in; i++) ref += wr[i] * (double)xr[i];
                const double err = fabs((double)all[(uint64_t)t * row_out + (uint64_t)h * n_out + o] - ref);
                if (!(err <= diff)) diff = err;
                if (fabs(ref) > scale) scale = fabs(ref);
            }
            require_ok(scale > 0.0, "a reference head is not all zero");
            if (!(diff / scale <= worst)) worst = diff / scale;
        }
    }
    require_ok(worst <= 1e-5, "the head row dot is the double reference's within 1e-5");
    const uint32_t singles[] = { 0, 1, 48, T - 1u };
    for (size_t k = 0; k < sizeof(singles) / sizeof(singles[0]); k++) {
        const uint32_t t = singles[k];
        ds4_gpu_tensor *x1 = upload_f32(xh + (uint64_t)t * NH * x_stride, (uint64_t)NH * x_stride);
        float *one = head_mm_run(x1, w, n_in, x_stride, n_out, 0, NH, 1, false);
        require_ok(memcmp(one, all + (uint64_t)t * row_out, row_out * sizeof(float)) == 0,
                   "a row's heads are the same bits alone and in a batch");
        free(one);
        ds4_gpu_tensor_free(x1);
    }
    const uint32_t runs[3][2] = { { 0, 21 }, { 21, 22 }, { 43, 21 } };
    for (uint32_t s = 0; s < 3u; s++) {
        const uint32_t h0 = runs[s][0], hrun = runs[s][1];
        float *got = head_mm_run(x, w, n_in, x_stride, n_out, h0, hrun, T, false);
        for (uint32_t t = 0; t < T; t++) {
            const float *gr = got + (uint64_t)t * row_out;
            require_ok(memcmp(gr + (uint64_t)h0 * n_out, all + (uint64_t)t * row_out + (uint64_t)h0 * n_out,
                              (uint64_t)hrun * n_out * sizeof(float)) == 0,
                       "a rank's row-dot heads are the whole run's bit for bit");
            for (uint64_t i = 0; i < row_out; i++) {
                if (i >= (uint64_t)h0 * n_out && i < (uint64_t)(h0 + hrun) * n_out) continue;
                uint32_t bits;
                memcpy(&bits, gr + i, sizeof(bits));
                require_ok(bits == 0xffffffffu, "heads outside the run keep their poison");
            }
        }
        free(got);
    }
    printf("  head row dot %s (%u heads, %u -> %u, stride %u): within %.2e of the double reference; each row the "
           "same bits alone and in %u rows; heads 0+21, 21+22 and 43+21 are the whole run's\n",
           name, NH, n_in, n_out, x_stride, worst, T);
    free(all); free(xh); free(wd);
    ds4_gpu_tensor_free(x);
    g_arena.used = mark;
}

enum { HEAD_F32 = 0, HEAD_F16 = 1, HEAD_Q5_K = 13, HEAD_BF16 = 30 };

static uint64_t head_rowdot_weights(uint32_t type, uint32_t rows, uint32_t cols, double **ref) {
    if (type == HY4_Q4_K || type == HEAD_Q5_K || type == HY4_Q6_K)
        return muse_arena_rows(&g_arena, type, rows, cols, ref, 0.02f);
    const uint64_t n = (uint64_t)rows * cols;
    const size_t elem = type == HEAD_F32 ? sizeof(float) : sizeof(uint16_t);
    const uint64_t w = muse_arena_alloc(&g_arena, n * elem);
    *ref = malloc(n * sizeof(double));
    require_ok(*ref != NULL, "typed head reference weights");
    for (uint64_t i = 0; i < n; i++) {
        float v = 0.02f * muse_frand();
        uint8_t *dst = g_arena.base + w + i * elem;
        if (type == HEAD_F32) {
            memcpy(dst, &v, sizeof(v));
        } else if (type == HEAD_F16) {
            const uint16_t half = muse_f32_to_f16(v);
            memcpy(dst, &half, sizeof(half));
            v = muse_f16_to_f32(half);
        } else {
            uint32_t bits;
            memcpy(&bits, &v, sizeof(bits));
            const uint16_t bf16 = (uint16_t)(bits >> 16);
            memcpy(dst, &bf16, sizeof(bf16));
            bits = (uint32_t)bf16 << 16;
            memcpy(&v, &bits, sizeof(v));
        }
        (*ref)[i] = v;
    }
    return w;
}

static void test_head_rowdot_format(uint32_t type, const char *name, uint32_t n_in) {
    const uint64_t mark = g_arena.used;
    const uint32_t rng = muse_rng_state;
    enum { HEADS = 3, ROWS = 4, OUT = 257 };
    const uint32_t stride = n_in + 4u;
    const uint64_t nx = (uint64_t)ROWS * HEADS * stride;
    const uint64_t ny = (uint64_t)ROWS * HEADS * OUT;
    double *wd;
    const uint64_t w = head_rowdot_weights(type, HEADS * OUT, n_in, &wd);
    float *xh = malloc(nx * sizeof(float));
    require_ok(wd && xh, "typed head projections");
    for (uint64_t i = 0; i < nx; i++) xh[i] = i % stride < n_in ? muse_frand() : NAN;
    ds4_gpu_tensor *x = upload_f32(xh, nx);
    ds4_gpu_tensor *out = poisoned(ny * sizeof(float));
    ds4_gpu_tensor *part = poisoned(ny * sizeof(float));
    require_ok(ds4_gpu_core_head_rowdot_rows_tensor(out, x, g_arena.base, g_arena.size, w, type, HEADS, HEADS, 0,
                                                    n_in, stride, OUT, ROWS), name);
    require_ok(ds4_gpu_core_head_rowdot_rows_tensor(part, x, g_arena.base, g_arena.size, w, type, 2, HEADS, 1,
                                                    n_in, stride, OUT, ROWS), name);
    float *all = download_f32(out, ny), *run = download_f32(part, ny);
    for (uint32_t t = 0; t < ROWS; t++) {
        for (uint32_t h = 0; h < HEADS; h++) {
            double diff = 0.0, scale = 0.0;
            const float *xr = xh + ((uint64_t)t * HEADS + h) * stride;
            const uint64_t y = ((uint64_t)t * HEADS + h) * OUT;
            for (uint32_t o = 0; o < OUT; o++) {
                const double *wr = wd + ((uint64_t)h * OUT + o) * n_in;
                double want = 0.0;
                for (uint32_t i = 0; i < n_in; i++) want += wr[i] * (double)xr[i];
                require_ok(isfinite(all[y + o]), name);
                diff = fmax(diff, fabs(want - all[y + o]));
                scale = fmax(scale, fabs(want));
                if (h == 0) {
                    uint32_t bits;
                    memcpy(&bits, run + y + o, sizeof(bits));
                    require_ok(bits == UINT32_MAX, "head outside typed subrange keeps its poison");
                }
            }
            require_ok(scale > 0.0 && diff <= 1e-5 * scale, name);
            if (h != 0)
                require_ok(memcmp(run + y, all + y, OUT * sizeof(float)) == 0, "typed head subrange matches whole");
        }
    }
    printf("  head row dot %s: double reference and head subrange agree\n", name);
    free(run); free(all); free(xh); free(wd);
    ds4_gpu_tensor_free(part); ds4_gpu_tensor_free(out); ds4_gpu_tensor_free(x);
    g_arena.used = mark;
    muse_rng_state = rng;
}

enum { HY4_ATTN_KV = 512, HY4_ATTN_ROT = 64, HY4_ATTN_KEY = 256, HY4_ATTN_WINDOW = 512,
       HY4_ATTN_SELECTED = 2052, HY4_ATTN_RING = 2560, HY4_ATTN_ROWS = 1024 };

#define HY4_ATTN_TOL 1e-5

typedef struct {
    const float *q_abs, *q_rope, *ring_l, *ring_r, *ring_l0, *ring_r0;
    const uint32_t *sel;
    ds4_gpu_tensor *gq_abs, *gq, *gring_l, *gring_r, *gsel;
    uint32_t n_head, pos0;
    bool half, nax;
} hy4_attn_case;

static float *hy4_attn_run(const hy4_attn_case *c, uint64_t sinks, uint32_t rows, uint32_t h0, uint32_t hrun,
                           bool sparse) {
    const uint64_t n = (uint64_t)rows * c->n_head * HY4_ATTN_KV;
    ds4_gpu_tensor *out = poisoned(n * sizeof(float));
    require_ok(c->nax ? ds4_gpu_hy4_attention_nax_tensor(out, c->gq_abs, c->gq, c->gring_l, c->gring_r, g_arena.base,
                                                         g_arena.size, sinks, sparse ? c->gsel : NULL, c->n_head, hrun,
                                                         h0, HY4_ATTN_KV, HY4_ATTN_ROT, HY4_ATTN_KEY, HY4_ATTN_RING,
                                                         c->pos0, rows, HY4_ATTN_WINDOW, HY4_ATTN_SELECTED, sparse)
                      : ds4_gpu_hy4_attention_tensor(out, c->gq_abs, c->gq, c->gring_l, c->gring_r, g_arena.base,
                                                     g_arena.size, sinks, sparse ? c->gsel : NULL, c->n_head, hrun,
                                                     h0, HY4_ATTN_KV, HY4_ATTN_ROT, HY4_ATTN_KEY, HY4_ATTN_RING,
                                                     c->pos0, rows, HY4_ATTN_WINDOW, HY4_ATTN_SELECTED, sparse,
                                                     c->half),
               "attention");
    float *h = download_f32(out, n);
    ds4_gpu_tensor_free(out);
    return h;
}

static double hy4_attn_ref_rel(const float *got, const hy4_attn_case *c, const float *sinks, uint32_t row,
                               uint32_t h, bool sparse) {
    static double score[HY4_ATTN_SELECTED], ref[HY4_ATTN_KV];
    static uint32_t slot[HY4_ATTN_SELECTED];
    const uint32_t p = c->pos0 + row;
    const uint32_t lo = p + 1u > HY4_ATTN_WINDOW ? p + 1u - HY4_ATTN_WINDOW : 0u;
    const uint32_t n_list = sparse ? HY4_ATTN_SELECTED : HY4_ATTN_WINDOW;
    const float *qa = c->q_abs + ((uint64_t)row * c->n_head + h) * HY4_ATTN_KV;
    const float *qr = c->q_rope + ((uint64_t)row * c->n_head + h) * HY4_ATTN_ROT;
    double mx = sinks[h];
    uint32_t n = 0;
    for (uint32_t i = 0; i < n_list; i++) {
        const uint32_t t = sparse ? c->sel[(uint64_t)row * HY4_ATTN_SELECTED + i] : lo + i;
        if (t > p) continue;
        const uint32_t s = t % HY4_ATTN_RING;
        double dot = 0.0;
        for (uint32_t j = 0; j < HY4_ATTN_KV; j++) dot += (double)qa[j] * c->ring_l[(uint64_t)s * HY4_ATTN_KV + j];
        for (uint32_t j = 0; j < HY4_ATTN_ROT; j++) dot += (double)qr[j] * c->ring_r[(uint64_t)s * HY4_ATTN_ROT + j];
        slot[n] = s;
        score[n] = dot / sqrt((double)HY4_ATTN_KEY);
        if (score[n] > mx) mx = score[n];
        n++;
    }
    double den = exp((double)sinks[h] - mx);
    for (uint32_t i = 0; i < n; i++) {
        score[i] = exp(score[i] - mx);
        den += score[i];
    }
    for (uint32_t d = 0; d < HY4_ATTN_KV; d++) ref[d] = 0.0;
    for (uint32_t i = 0; i < n; i++)
        for (uint32_t d = 0; d < HY4_ATTN_KV; d++)
            ref[d] += score[i] * c->ring_l[(uint64_t)slot[i] * HY4_ATTN_KV + d];
    double diff = 0.0, scale = 0.0;
    for (uint32_t d = 0; d < HY4_ATTN_KV; d++) {
        require_ok(isfinite(got[d]), "attention heads are finite");
        const double r = ref[d] / den;
        if (fabs((double)got[d] - r) > diff) diff = fabs((double)got[d] - r);
        if (fabs(r) > scale) scale = fabs(r);
    }
    require_ok(scale > 0.0, "a reference head is not all zero");
    return diff / scale;
}

static double hy4_attn_half_bound(const float *got, const hy4_attn_case *c, const float *sinks, uint32_t row,
                                  uint32_t h, bool sparse) {
    static double score[HY4_ATTN_SELECTED], ref[HY4_ATTN_KV], vmax[HY4_ATTN_KV];
    static uint32_t slot[HY4_ATTN_SELECTED];
    const double u = ldexp(1.0, -11), scale = 1.0 / sqrt((double)HY4_ATTN_KEY);
    const uint32_t p = c->pos0 + row;
    const uint32_t lo = p + 1u > HY4_ATTN_WINDOW ? p + 1u - HY4_ATTN_WINDOW : 0u;
    const uint32_t n_list = sparse ? HY4_ATTN_SELECTED : HY4_ATTN_WINDOW;
    const float *qa = c->q_abs + ((uint64_t)row * c->n_head + h) * HY4_ATTN_KV;
    const float *qr = c->q_rope + ((uint64_t)row * c->n_head + h) * HY4_ATTN_ROT;
    double mx = sinks[h], amax = 0.0;
    uint32_t n = 0;
    for (uint32_t i = 0; i < n_list; i++) {
        const uint32_t t = sparse ? c->sel[(uint64_t)row * HY4_ATTN_SELECTED + i] : lo + i;
        if (t > p) continue;
        const uint32_t s = t % HY4_ATTN_RING;
        double dot = 0.0, a = 0.0;
        for (uint32_t j = 0; j < HY4_ATTN_KV; j++) {
            dot += (double)qa[j] * c->ring_l0[(uint64_t)s * HY4_ATTN_KV + j];
            a += fabs((double)qa[j] * c->ring_l0[(uint64_t)s * HY4_ATTN_KV + j]);
        }
        for (uint32_t j = 0; j < HY4_ATTN_ROT; j++) {
            dot += (double)qr[j] * c->ring_r0[(uint64_t)s * HY4_ATTN_ROT + j];
            a += fabs((double)qr[j] * c->ring_r0[(uint64_t)s * HY4_ATTN_ROT + j]);
        }
        if (a * scale > amax) amax = a * scale;
        slot[n] = s;
        score[n] = dot * scale;
        if (score[n] > mx) mx = score[n];
        n++;
    }
    double den = exp((double)sinks[h] - mx);
    for (uint32_t i = 0; i < n; i++) {
        score[i] = exp(score[i] - mx);
        den += score[i];
    }
    for (uint32_t d = 0; d < HY4_ATTN_KV; d++) ref[d] = vmax[d] = 0.0;
    for (uint32_t i = 0; i < n; i++)
        for (uint32_t d = 0; d < HY4_ATTN_KV; d++) {
            const double v = c->ring_l0[(uint64_t)slot[i] * HY4_ATTN_KV + d];
            ref[d] += score[i] * v;
            if (fabs(v) > vmax[d]) vmax[d] = fabs(v);
        }
    double out = 0.0, worst = 0.0;
    for (uint32_t d = 0; d < HY4_ATTN_KV; d++)
        if (fabs(ref[d] / den) > out) out = fabs(ref[d] / den);
    for (uint32_t d = 0; d < HY4_ATTN_KV; d++) {
        const double bound = 1.1 * (u * (1.0 + 2.0 * amax) * vmax[d] + HY4_ATTN_TOL * out);
        const double ratio = fabs((double)got[d] - ref[d] / den) / bound;
        if (!(ratio <= worst)) worst = ratio;
    }
    return worst;
}

static void hy4_attn_same(const float *got, const float *want, uint32_t rows, uint32_t n_head, uint32_t h0,
                          uint32_t hrun, uint32_t pos0, int sparse) {
    for (uint32_t t = 0; t < rows; t++) {
        for (uint32_t h = 0; h < n_head; h++) {
            const uint64_t at = ((uint64_t)t * n_head + h) * HY4_ATTN_KV;
            if (h < h0 || h >= h0 + hrun) {
                for (uint32_t d = 0; d < HY4_ATTN_KV; d++) {
                    uint32_t g;
                    memcpy(&g, got + at + d, sizeof(g));
                    require_ok(g == 0xffffffffu, "heads outside the run keep their poison");
                }
                continue;
            }
            if (memcmp(got + at, want + at, HY4_ATTN_KV * sizeof(float)) != 0) {
                uint32_t d = 0;
                while (d < HY4_ATTN_KV && memcmp(got + at + d, want + at + d, sizeof(float)) == 0) d++;
                fprintf(stderr, "  %s at %u, %u rows, heads %u+%u of %u: row %u head %u differs first at %u "
                        "(%.9g against %.9g)\n", sparse ? "selected" : "window", pos0, rows, h0, hrun, n_head, t, h,
                        d, got[at + d], want[at + d]);
            }
            require_ok(memcmp(got + at, want + at, HY4_ATTN_KV * sizeof(float)) == 0,
                       "a row's head is the same bits in any batch and any head run, split or not");
        }
    }
}

static void hy4_attn_selected(uint32_t *sel, uint32_t rows, uint32_t pos0) {
    for (uint32_t t = 0; t < rows; t++) {
        const uint32_t p = pos0 + t;
        for (uint32_t i = 0; i < HY4_ATTN_SELECTED; i++) {
            uint32_t v;
            if (i % 97u == 5u) v = 0xffffffffu;
            else if (i % 13u == 7u) v = p + 1u + i % 50u;
            else {
                v = (uint32_t)((0.5f * muse_frand() + 0.5f) * (float)(p + 1u));
                if (v > p) v = p;
            }
            sel[(uint64_t)t * HY4_ATTN_SELECTED + i] = v;
        }
    }
}

static void test_attention(uint32_t NH, bool half) {
    const uint64_t mark = g_arena.used;
    double *d;
    const uint64_t sinks = muse_arena_f32(&g_arena, NH, &d, -1.0f, 3.0f);
    free(d);
    const uint64_t dropped = muse_arena_f32(&g_arena, NH, &d, -1e30f, -1e30f);
    free(d);
    const float *sinks_h = (const float *)(g_arena.base + sinks);
    const uint64_t nl = (uint64_t)HY4_ATTN_RING * HY4_ATTN_KV, nr = (uint64_t)HY4_ATTN_RING * HY4_ATTN_ROT;
    const uint64_t na = (uint64_t)HY4_ATTN_ROWS * NH * HY4_ATTN_KV, nq = (uint64_t)HY4_ATTN_ROWS * NH * HY4_ATTN_ROT;
    const uint64_t ns = (uint64_t)HY4_ATTN_ROWS * HY4_ATTN_SELECTED;
    float *ring_l_h = malloc(nl * sizeof(float)), *ring_r_h = malloc(nr * sizeof(float));
    float *qa = malloc(na * sizeof(float)), *qr = malloc(nq * sizeof(float));
    uint32_t *sel = malloc(ns * sizeof(uint32_t));
    require_ok(ring_l_h && ring_r_h && qa && qr && sel, "attention inputs alloc");
    for (uint64_t i = 0; i < nl; i++) ring_l_h[i] = muse_frand();
    for (uint64_t i = 0; i < nr; i++) ring_r_h[i] = muse_frand();
    for (uint64_t i = 0; i < na; i++) qa[i] = 2.0f * muse_frand();
    for (uint64_t i = 0; i < nq; i++) qr[i] = 2.0f * muse_frand();
    float *ring_l_q = half ? round_half(ring_l_h, nl) : NULL, *ring_r_q = half ? round_half(ring_r_h, nr) : NULL;
    hy4_attn_case c = { .q_abs = qa, .q_rope = qr, .ring_l = half ? ring_l_q : ring_l_h,
                        .ring_r = half ? ring_r_q : ring_r_h, .ring_l0 = ring_l_h, .ring_r0 = ring_r_h, .sel = sel,
                        .gq_abs = upload_f32(qa, na), .gq = upload_q_rot(qr, nq / HY4_ATTN_ROT, HY4_ATTN_KEY, HY4_ATTN_ROT),
                        .gring_l = upload_ring(ring_l_h, nl, half), .gring_r = upload_ring(ring_r_h, nr, half),
                        .n_head = NH, .half = half };
    const uint32_t row_counts[] = { 1, 4, 64, 97, HY4_ATTN_ROWS };
    const uint32_t ref_rows[] = { 0, 1, 3, 63, 511, HY4_ATTN_ROWS - 1u };
    const uint32_t positions[] = { 1, 100, 511, 512, 2047, 2048, 4000 };
    const uint32_t third = NH / 3u;
    const uint32_t spans[4][2] = { { 0, NH }, { NH / 2u, NH - NH / 2u }, { 0, third }, { third, NH - 2u * third } };
    double worst[2] = { 0.0, 0.0 }, broken[2] = { 0.0, 0.0 }, rounded = 0.0;
    for (size_t pi = 0; pi < sizeof(positions) / sizeof(positions[0]); pi++) {
        c.pos0 = positions[pi];
        hy4_attn_selected(sel, HY4_ATTN_ROWS, c.pos0);
        c.gsel = ds4_gpu_tensor_alloc(ns * sizeof(uint32_t));
        require_ok(c.gsel && ds4_gpu_tensor_write(c.gsel, 0, sel, ns * sizeof(uint32_t)), "selected upload");
        for (int sparse = 0; sparse < 2; sparse++) {
            float *want = hy4_attn_run(&c, sinks, HY4_ATTN_ROWS, 0, NH, sparse);
            for (size_t k = 0; k < sizeof(ref_rows) / sizeof(ref_rows[0]); k++) {
                for (uint32_t h = 0; h < NH; h++) {
                    const uint32_t r = ref_rows[k];
                    const double rel = hy4_attn_ref_rel(want + ((uint64_t)r * NH + h) * HY4_ATTN_KV, &c, sinks_h,
                                                        r, h, sparse);
                    if (rel > worst[sparse]) worst[sparse] = rel;
                    if (rel > HY4_ATTN_TOL)
                        fprintf(stderr, "  %u heads %s pos %u row %u head %u: %.3e\n", NH,
                                sparse ? "selected" : "window", c.pos0, r, h, rel);
                    require_ok(rel <= HY4_ATTN_TOL, "attention is the double reference's within 1e-5");
                    if (!half) continue;
                    const double ratio = hy4_attn_half_bound(want + ((uint64_t)r * NH + h) * HY4_ATTN_KV, &c,
                                                             sinks_h, r, h, sparse);
                    if (ratio > rounded) rounded = ratio;
                    require_ok(ratio <= 1.0, "half-ring attention is the unrounded double reference's within the "
                                             "bound its 2^-11 rounding allows");
                }
            }
            for (size_t ri = 0; ri < sizeof(row_counts) / sizeof(row_counts[0]); ri++) {
                for (uint32_t si = 0; si < 4u; si++) {
                    if (row_counts[ri] == HY4_ATTN_ROWS && si == 0) continue;
                    float *got = hy4_attn_run(&c, sinks, row_counts[ri], spans[si][0], spans[si][1], sparse);
                    hy4_attn_same(got, want, row_counts[ri], NH, spans[si][0], spans[si][1], c.pos0, sparse);
                    free(got);
                }
            }
            for (uint32_t rep = 0; rep < 3u; rep++) {
                float *again = hy4_attn_run(&c, sinks, 1, 0, NH, sparse);
                hy4_attn_same(again, want, 1, NH, 0, NH, c.pos0, sparse);
                free(again);
            }
            if (c.pos0 == 100u) {
                float *drop = hy4_attn_run(&c, dropped, 4, 0, NH, sparse);
                for (uint32_t r = 0; r < 4u; r++)
                    for (uint32_t h = 0; h < NH; h++) {
                        const double rel = hy4_attn_ref_rel(drop + ((uint64_t)r * NH + h) * HY4_ATTN_KV, &c,
                                                            sinks_h, r, h, sparse);
                        if (rel > broken[sparse]) broken[sparse] = rel;
                    }
                require_ok(broken[sparse] > HY4_ATTN_TOL, "a dropped sink is caught");
                free(drop);
            }
            free(want);
        }
        ds4_gpu_tensor_free(c.gsel);
    }
    printf("  %u heads, %s ring: against double, window %u keys worst %.2e, selected %u worst %.2e (bound %.0e); "
           "rows 1/4/64/97/1024 and heads 0+%u/%u+%u/0+%u/%u+%u are the same bits split or not, in groups of 8 "
           "heads or 16; a dropped sink "
           "differs by %.2e / %.2e", NH, half ? "half" : "f32", (unsigned)HY4_ATTN_WINDOW, worst[0],
           (unsigned)HY4_ATTN_SELECTED, worst[1], HY4_ATTN_TOL, NH, NH / 2u, NH - NH / 2u, third, third,
           NH - 2u * third, broken[0], broken[1]);
    if (half) printf("; against the unrounded keys and values at most %.2f of the rounding bound", rounded);
    printf("\n");
    ds4_gpu_tensor_free(c.gq_abs); ds4_gpu_tensor_free(c.gq);
    ds4_gpu_tensor_free(c.gring_l); ds4_gpu_tensor_free(c.gring_r);
    free(ring_l_h); free(ring_r_h); free(ring_l_q); free(ring_r_q); free(qa); free(qr); free(sel);
    g_arena.used = mark;
}

static void test_attention_dead(uint32_t NH, bool half) {
    const uint64_t mark = g_arena.used;
    double *d;
    const uint64_t sinks = muse_arena_f32(&g_arena, NH, &d, -1.0f, 3.0f);
    free(d);
    const float *sinks_h = (const float *)(g_arena.base + sinks);
    const uint64_t nl = (uint64_t)HY4_ATTN_RING * HY4_ATTN_KV, nr = (uint64_t)HY4_ATTN_RING * HY4_ATTN_ROT;
    const uint64_t na = (uint64_t)HY4_ATTN_ROWS * NH * HY4_ATTN_KV, nq = (uint64_t)HY4_ATTN_ROWS * NH * HY4_ATTN_ROT;
    const uint64_t ns = (uint64_t)HY4_ATTN_ROWS * HY4_ATTN_SELECTED;
    float *ring_l_h = random_f32(nl, 0.0f, 1.0f), *ring_r_h = random_f32(nr, 0.0f, 1.0f);
    float *ring_l_q = half ? round_half(ring_l_h, nl) : NULL, *ring_r_q = half ? round_half(ring_r_h, nr) : NULL;
    float *qa = random_f32(na, 0.0f, 2.0f), *qr = random_f32(nq, 0.0f, 2.0f);
    uint32_t *sel = malloc(ns * sizeof(uint32_t));
    require_ok(sel != NULL, "dead-suffix selection alloc");
    hy4_attn_case c = { .q_abs = qa, .q_rope = qr, .ring_l = half ? ring_l_q : ring_l_h,
                        .ring_r = half ? ring_r_q : ring_r_h, .ring_l0 = ring_l_h, .ring_r0 = ring_r_h, .sel = sel,
                        .gq_abs = upload_f32(qa, na), .gq = upload_q_rot(qr, nq / HY4_ATTN_ROT, HY4_ATTN_KEY, HY4_ATTN_ROT),
                        .gring_l = upload_ring(ring_l_h, nl, half), .gring_r = upload_ring(ring_r_h, nr, half),
                        .n_head = NH, .half = half };
    const uint32_t positions[] = { 0, 100, 300 };
    const uint32_t row_counts[] = { 1, 97 }, third = NH / 3u;
    double worst = 0.0;
    for (size_t pi = 0; pi < sizeof(positions) / sizeof(positions[0]); pi++) {
        c.pos0 = positions[pi];
        for (uint32_t t = 0; t < HY4_ATTN_ROWS; t++) {
            const uint32_t p = c.pos0 + t, tail = HY4_ATTN_SELECTED - 4u;
            const uint32_t live = p + 1u < tail ? p + 1u : tail;
            uint32_t *row = sel + (uint64_t)t * HY4_ATTN_SELECTED;
            for (uint32_t i = 0; i < tail; i++) {
                uint32_t v = (uint32_t)((0.5f * muse_frand() + 0.5f) * (float)(p + 1u));
                row[i] = i < live ? (v > p ? p : v) : 0xffffffffu;
            }
            for (uint32_t k = 0; k < 4u; k++) row[tail + k] = p >= k ? p - k : 0u;
        }
        c.gsel = ds4_gpu_tensor_alloc(ns * sizeof(uint32_t));
        require_ok(c.gsel && ds4_gpu_tensor_write(c.gsel, 0, sel, ns * sizeof(uint32_t)), "dead-suffix upload");
        for (int sparse = 0; sparse < 2; sparse++) {
            float *want = hy4_attn_run(&c, sinks, HY4_ATTN_ROWS, 0, NH, sparse);
            const uint32_t ref_rows[] = { 0, 96, HY4_ATTN_ROWS - 1u };
            for (size_t k = 0; k < sizeof(ref_rows) / sizeof(ref_rows[0]); k++)
                for (uint32_t h = 0; h < NH; h++) {
                    const uint32_t r = ref_rows[k];
                    const double rel = hy4_attn_ref_rel(want + ((uint64_t)r * NH + h) * HY4_ATTN_KV, &c, sinks_h, r,
                                                        h, sparse);
                    if (rel > worst) worst = rel;
                    require_ok(rel <= HY4_ATTN_TOL, "attention over dead key blocks is the double reference's");
                }
            for (size_t ri = 0; ri < sizeof(row_counts) / sizeof(row_counts[0]); ri++)
                for (uint32_t si = 0; si < 2u; si++) {
                    const uint32_t h0 = si ? third : 0u, hrun = si ? NH - 2u * third : NH;
                    float *got = hy4_attn_run(&c, sinks, row_counts[ri], h0, hrun, sparse);
                    hy4_attn_same(got, want, row_counts[ri], NH, h0, hrun, c.pos0, sparse);
                    free(got);
                }
            free(want);
        }
        ds4_gpu_tensor_free(c.gsel);
    }
    printf("  %u heads, %s ring, dead key suffixes (window rows before 511, selected pools past the tail): within "
           "%.2e of the double reference; rows 1 and 97 and heads 0+%u and %u+%u are the 1,024-row run's bits\n",
           NH, half ? "half" : "f32", worst, NH, third, NH - 2u * third);
    ds4_gpu_tensor_free(c.gq_abs); ds4_gpu_tensor_free(c.gq);
    ds4_gpu_tensor_free(c.gring_l); ds4_gpu_tensor_free(c.gring_r);
    free(ring_l_h); free(ring_r_h); free(ring_l_q); free(ring_r_q); free(qa); free(qr); free(sel);
    g_arena.used = mark;
}

static void hy4_attn_nax_ref_row(const float *out, const hy4_attn_case *c, const float *sinks_h, uint32_t r,
                                 int sparse, double *worst, double *rounded) {
    for (uint32_t h = 0; h < c->n_head; h++) {
        const float *got = out + ((uint64_t)r * c->n_head + h) * HY4_ATTN_KV;
        const double rel = hy4_attn_ref_rel(got, c, sinks_h, r, h, sparse);
        if (rel > *worst) *worst = rel;
        if (rel > HY4_ATTN_TOL)
            fprintf(stderr, "  %u heads %s pos %u row %u head %u on the tensor units: %.3e\n", c->n_head,
                    sparse ? "selected" : "window", c->pos0, r, h, rel);
        require_ok(rel <= HY4_ATTN_TOL, "tensor-unit attention is the double reference's within 1e-5");
        const double ratio = hy4_attn_half_bound(got, c, sinks_h, r, h, sparse);
        if (ratio > *rounded) *rounded = ratio;
        require_ok(ratio <= 1.0, "tensor-unit attention is the unrounded double reference's within "
                                 "the bound the ring's 2^-11 rounding allows");
    }
}

static void hy4_attn_few_four(const hy4_attn_case *c, uint64_t sinks, const float *sinks_h, uint32_t FEW,
                              int sparse, double *worst, double *rounded) {
    static const char *const name = "DS4_HY4_ATTN_DEC_WIDE";
    const char *v = getenv(name);
    char *saved = v ? strdup(v) : NULL;
    require_ok(!v || saved, "switch save");
    require_ok(setenv(name, "0", 1) == 0, "four simdgroups a tile");
    float *few = hy4_attn_run(c, sinks, FEW, 0, c->n_head, sparse);
    for (uint32_t r = 0; r < FEW; r++) hy4_attn_nax_ref_row(few, c, sinks_h, r, sparse, worst, rounded);
    for (uint32_t rr = 1; rr < FEW; rr += 3u) {
        float *got = hy4_attn_run(c, sinks, rr, 0, c->n_head, sparse);
        hy4_attn_same(got, few, rr, c->n_head, 0, c->n_head, c->pos0, sparse);
        free(got);
    }
    require_ok(saved ? setenv(name, saved, 1) == 0 : unsetenv(name) == 0, "switch restore");
    free(saved);
    free(few);
}

static void test_attention_nax(uint32_t NH) {
    if (!ds4_gpu_hy4_attention_nax_available()) {
        printf("  %u heads on the tensor units: this device has no tensor API, the prefill keeps the exact kernel\n",
               NH);
        return;
    }
    const uint64_t mark = g_arena.used;
    double *d;
    const uint64_t sinks = muse_arena_f32(&g_arena, NH, &d, -1.0f, 3.0f);
    free(d);
    const uint64_t dropped = muse_arena_f32(&g_arena, NH, &d, -1e30f, -1e30f);
    free(d);
    const float *sinks_h = (const float *)(g_arena.base + sinks);
    const uint64_t nl = (uint64_t)HY4_ATTN_RING * HY4_ATTN_KV, nr = (uint64_t)HY4_ATTN_RING * HY4_ATTN_ROT;
    const uint64_t na = (uint64_t)HY4_ATTN_ROWS * NH * HY4_ATTN_KV, nq = (uint64_t)HY4_ATTN_ROWS * NH * HY4_ATTN_ROT;
    const uint64_t ns = (uint64_t)HY4_ATTN_ROWS * HY4_ATTN_SELECTED;
    float *ring_l_h = random_f32(nl, -1.0f, 1.0f), *ring_r_h = random_f32(nr, -1.0f, 1.0f);
    float *ring_l_q = round_half(ring_l_h, nl), *ring_r_q = round_half(ring_r_h, nr);
    float *qa = random_f32(na, -2.0f, 2.0f), *qr = random_f32(nq, -2.0f, 2.0f);
    uint32_t *sel = malloc(ns * sizeof(uint32_t));
    require_ok(sel != NULL, "tensor-unit attention selection alloc");
    hy4_attn_case c = { .q_abs = qa, .q_rope = qr, .ring_l = ring_l_q, .ring_r = ring_r_q, .ring_l0 = ring_l_h,
                        .ring_r0 = ring_r_h, .sel = sel, .gq_abs = upload_f32(qa, na),
                        .gq = upload_q_rot(qr, nq / HY4_ATTN_ROT, HY4_ATTN_KEY, HY4_ATTN_ROT),
                        .gring_l = upload_ring(ring_l_h, nl, true), .gring_r = upload_ring(ring_r_h, nr, true),
                        .n_head = NH, .half = true, .nax = true };
    const uint32_t ref_rows[] = { 0, 1, 3, 63, 95, 96, 511, HY4_ATTN_ROWS - 1u };
    const uint32_t positions[] = { 0, 1, 100, 511, 512, 2047, 4000 };
    const uint32_t row_counts[] = { 9, 15, 96, 97 }, few_counts[] = { 1, 4, 7 }, third = NH / 3u;
    const uint32_t FEW = DS4_HY4_ATTN_NAX_FEW_ROWS;
    const uint32_t spans[3][2] = { { NH / 2u, NH - NH / 2u }, { 0, third }, { third, NH - 2u * third } };
    double worst[2] = { 0.0, 0.0 }, broken[2] = { 0.0, 0.0 }, rounded = 0.0;
    for (size_t pi = 0; pi < sizeof(positions) / sizeof(positions[0]); pi++) {
        c.pos0 = positions[pi];
        hy4_attn_selected(sel, HY4_ATTN_ROWS, c.pos0);
        c.gsel = ds4_gpu_tensor_alloc(ns * sizeof(uint32_t));
        require_ok(c.gsel && ds4_gpu_tensor_write(c.gsel, 0, sel, ns * sizeof(uint32_t)), "selected upload");
        for (int sparse = 0; sparse < 2; sparse++) {
            float *want = hy4_attn_run(&c, sinks, HY4_ATTN_ROWS, 0, NH, sparse);
            float *few = hy4_attn_run(&c, sinks, FEW, 0, NH, sparse);
            for (size_t k = 0; k < sizeof(ref_rows) / sizeof(ref_rows[0]); k++)
                hy4_attn_nax_ref_row(want, &c, sinks_h, ref_rows[k], sparse, &worst[sparse], &rounded);
            for (uint32_t r = 0; r < FEW; r++)
                hy4_attn_nax_ref_row(few, &c, sinks_h, r, sparse, &worst[sparse], &rounded);
            for (size_t ri = 0; ri < sizeof(row_counts) / sizeof(row_counts[0]); ri++) {
                float *got = hy4_attn_run(&c, sinks, row_counts[ri], 0, NH, sparse);
                hy4_attn_same(got, want, row_counts[ri], NH, 0, NH, c.pos0, sparse);
                free(got);
            }
            for (size_t ri = 0; ri < sizeof(few_counts) / sizeof(few_counts[0]); ri++) {
                float *got = hy4_attn_run(&c, sinks, few_counts[ri], 0, NH, sparse);
                hy4_attn_same(got, few, few_counts[ri], NH, 0, NH, c.pos0, sparse);
                free(got);
            }
            for (uint32_t si = 0; si < 3u; si++) {
                for (uint32_t rr = 4; rr <= 97u; rr += 93u) {
                    float *got = hy4_attn_run(&c, sinks, rr, spans[si][0], spans[si][1], sparse);
                    hy4_attn_same(got, rr <= FEW ? few : want, rr, NH, spans[si][0], spans[si][1], c.pos0, sparse);
                    free(got);
                }
            }
            if (c.pos0 == 100u) {
                for (uint32_t rr = 4; rr <= 96u; rr += 92u) {
                    float *drop = hy4_attn_run(&c, dropped, rr, 0, NH, sparse);
                    double b = 0.0;
                    for (uint32_t r = 0; r < 4u; r++)
                        for (uint32_t h = 0; h < NH; h++) {
                            const double rel = hy4_attn_ref_rel(drop + ((uint64_t)r * NH + h) * HY4_ATTN_KV, &c,
                                                                sinks_h, r, h, sparse);
                            if (rel > b) b = rel;
                        }
                    if (rr <= FEW || b < broken[sparse]) broken[sparse] = b;
                    require_ok(b > HY4_ATTN_TOL, "a dropped sink is caught on the tensor units");
                    free(drop);
                }
            }
            hy4_attn_few_four(&c, sinks, sinks_h, FEW, sparse, &worst[sparse], &rounded);
            free(few);
            free(want);
        }
        ds4_gpu_tensor_free(c.gsel);
    }
    printf("  %u heads on the tensor units, half ring: against double, window %u keys worst %.2e, selected %u worst "
           "%.2e (bound %.0e), against the unrounded keys and values at most %.2f of the rounding bound; rows 1, 4 "
           "and 7 (32 keys a threadgroup on twelve simdgroups, and on four, then folded) are the %u-row run's bits "
           "and rows 9, 15, 96 and 97 (whole "
           "rows) the 1,024-row run's, and heads %u+%u/0+%u/%u+%u at 4 and 97 rows likewise; a dropped sink "
           "differs by at least %.2e / %.2e\n",
           NH, (unsigned)HY4_ATTN_WINDOW, worst[0], (unsigned)HY4_ATTN_SELECTED, worst[1], HY4_ATTN_TOL, rounded, FEW,
           NH / 2u, NH - NH / 2u, third, third, NH - 2u * third, broken[0], broken[1]);
    if (NH == 32u) {
        const uint32_t df_rows = 5u, df_keys = 2060u, df_pos = 4000u;
        uint32_t *dsel_h = malloc((size_t)df_rows * df_keys * sizeof(uint32_t));
        require_ok(dsel_h != NULL, "dfly nax sel alloc");
        for (uint32_t r = 0; r < df_rows; r++) {
            for (uint32_t k = 0; k < 2048u; k++) dsel_h[(size_t)r * df_keys + k] = (k * 37u + 11u) % df_pos;
            for (uint32_t k = 2048u; k < df_keys; k++) dsel_h[(size_t)r * df_keys + k] = (df_pos - 4u) + (k - 2048u);
        }
        ds4_gpu_tensor *dsel = ds4_gpu_tensor_alloc((uint64_t)df_rows * df_keys * sizeof(uint32_t));
        require_ok(dsel && ds4_gpu_tensor_write(dsel, 0, dsel_h, (uint64_t)df_rows * df_keys * sizeof(uint32_t)),
                   "dfly nax sel upload");
        const uint64_t dn = (uint64_t)df_rows * NH * HY4_ATTN_KV;
        ds4_gpu_tensor *oa = poisoned(dn * sizeof(float)), *ob = poisoned(dn * sizeof(float));
        require_ok(ds4_gpu_hy4_attention_tensor(oa, c.gq_abs, c.gq, c.gring_l, c.gring_r, g_arena.base, g_arena.size,
                                                sinks, dsel, NH, NH, 0, HY4_ATTN_KV, HY4_ATTN_ROT, HY4_ATTN_KEY,
                                                HY4_ATTN_RING, df_pos, df_rows, HY4_ATTN_WINDOW, df_keys, true, true),
                   "dfly attn non-nax");
        require_ok(ds4_gpu_hy4_attention_nax_tensor(ob, c.gq_abs, c.gq, c.gring_l, c.gring_r, g_arena.base,
                                                    g_arena.size, sinks, dsel, NH, NH, 0, HY4_ATTN_KV, HY4_ATTN_ROT,
                                                    HY4_ATTN_KEY, HY4_ATTN_RING, df_pos, df_rows, HY4_ATTN_WINDOW,
                                                    df_keys, true),
                   "dfly attn nax");
        float *ha = download_f32(oa, dn), *hb = download_f32(ob, dn);
        const double df_rel = hy4_rel(hb, ha, dn);
        require_ok(df_rel < 1e-5, "dfly 2060-key NAX attention matches exact attention within 1e-5");
        const int reps = 40;
        double t0 = now_sec();
        require_ok(ds4_gpu_begin_commands(), "dfly attn off begin");
        for (int r = 0; r < reps; r++)
            require_ok(ds4_gpu_hy4_attention_tensor(oa, c.gq_abs, c.gq, c.gring_l, c.gring_r, g_arena.base,
                                                    g_arena.size, sinks, dsel, NH, NH, 0, HY4_ATTN_KV, HY4_ATTN_ROT,
                                                    HY4_ATTN_KEY, HY4_ATTN_RING, df_pos, df_rows, HY4_ATTN_WINDOW,
                                                    df_keys, true, true),
                       "dfly attn off bench");
        require_ok(ds4_gpu_end_commands(), "dfly attn off end");
        const double t_off = (now_sec() - t0) * 1e6 / reps;
        t0 = now_sec();
        require_ok(ds4_gpu_begin_commands(), "dfly attn on begin");
        for (int r = 0; r < reps; r++)
            require_ok(ds4_gpu_hy4_attention_nax_tensor(ob, c.gq_abs, c.gq, c.gring_l, c.gring_r, g_arena.base,
                                                        g_arena.size, sinks, dsel, NH, NH, 0, HY4_ATTN_KV,
                                                        HY4_ATTN_ROT, HY4_ATTN_KEY, HY4_ATTN_RING, df_pos, df_rows,
                                                        HY4_ATTN_WINDOW, df_keys, true),
                       "dfly attn on bench");
        require_ok(ds4_gpu_end_commands(), "dfly attn on end");
        const double t_on = (now_sec() - t0) * 1e6 / reps;
        printf("  dfly attention (32 heads, 2060 keys, 5 rows): rel %.2e, off %.1f us -> nax %.1f us (%.2fx)\n",
               df_rel, t_off, t_on, t_off / t_on);
        free(ha); free(hb); free(dsel_h);
        ds4_gpu_tensor_free(oa); ds4_gpu_tensor_free(ob); ds4_gpu_tensor_free(dsel);
    }
    ds4_gpu_tensor_free(c.gq_abs); ds4_gpu_tensor_free(c.gq);
    ds4_gpu_tensor_free(c.gring_l); ds4_gpu_tensor_free(c.gring_r);
    free(ring_l_h); free(ring_r_h); free(ring_l_q); free(ring_r_q); free(qa); free(qr); free(sel);
    g_arena.used = mark;
}

static double rel_err(const float *got, const double *want, uint64_t n) {
    double worst = 0.0, scale = 0.0;
    for (uint64_t i = 0; i < n; i++) {
        const double d = fabs((double)got[i] - want[i]);
        if (d > worst) worst = d;
        if (fabs(want[i]) > scale) scale = fabs(want[i]);
    }
    return scale > 0.0 ? worst / scale : worst;
}

static void pool_run(ds4_gpu_tensor *pool, ds4_gpu_tensor *carry, const float *value, const float *gate,
                     uint64_t ape_off, uint64_t norm_off, uint32_t IDXW, uint32_t RATIO,
                     const uint32_t *steps, uint32_t n_steps) {
    uint32_t pos = 0;
    for (uint32_t s = 0; s < n_steps; s++) {
        const uint32_t rows = steps[s];
        ds4_gpu_tensor *gv = upload_f32(value + (uint64_t)pos * IDXW, (uint64_t)rows * IDXW);
        ds4_gpu_tensor *gg = upload_f32(gate + (uint64_t)pos * IDXW, (uint64_t)rows * IDXW);
        const uint32_t first = pos / RATIO, n_new = (pos + rows) / RATIO - first;
        require_ok(ds4_gpu_hy4_pool_write_tensor(pool, gv, gg, carry, g_arena.base, g_arena.size, ape_off,
                                                 IDXW, pos, rows, RATIO, first, n_new), "pool write");
        require_ok(ds4_gpu_hy4_pool_carry_tensor(carry, gv, gg, IDXW, pos, rows, RATIO), "pool carry");
        if (n_new)
            require_ok(ds4_gpu_hy4_pool_norm_rope_tensor(pool, g_arena.base, g_arena.size, norm_off, 1e-5f,
                                                         1.0e7f, IDXW, 64, first, n_new, RATIO, NULL, 0, 0),
                       "pool norm");
        ds4_gpu_tensor_free(gv);
        ds4_gpu_tensor_free(gg);
        pos += rows;
    }
}

static void test_indexer(void) {
    const uint32_t IDXW = 128, IH = 16, RATIO = 4, T = 12, NP = T / RATIO, NT = 1;
    const void *map = g_arena.base;
    const uint64_t mark = g_arena.used;
    double *d;
    const uint64_t ape_off = muse_arena_f32(&g_arena, (uint64_t)RATIO * IDXW, &d, -0.2f, 0.2f);
    free(d);
    const uint64_t norm_off = muse_arena_f32(&g_arena, IDXW, &d, 0.5f, 1.5f);
    free(d);
    float *value = malloc((uint64_t)T * IDXW * sizeof(float));
    float *gate = malloc((uint64_t)T * IDXW * sizeof(float));
    float *q = malloc((uint64_t)T * IH * IDXW * sizeof(float));
    float *w = malloc((uint64_t)T * IH * sizeof(float));
    for (uint64_t i = 0; i < (uint64_t)T * IDXW; i++) {
        value[i] = (float)(muse_frand() * 2.0 - 1.0);
        gate[i] = (float)(muse_frand() * 2.0 - 1.0);
    }
    for (uint64_t i = 0; i < (uint64_t)T * IH; i++) w[i] = (float)(muse_frand() * 0.5);
    for (uint64_t i = 0; i < (uint64_t)T * IH * IDXW; i++) q[i] = (float)(muse_frand() * 2.0 - 1.0);
    const float *ape = (const float *)((const char *)map + ape_off);
    const float *nw = (const float *)((const char *)map + norm_off);
    const uint64_t pool_bytes = (uint64_t)NP * IDXW * sizeof(float);
    const uint64_t carry_bytes = (uint64_t)RATIO * 2u * IDXW * sizeof(float);

    ds4_gpu_tensor *pool = poisoned(pool_bytes);
    ds4_gpu_tensor *carry = poisoned(carry_bytes);
    const uint32_t whole[] = {T};
    pool_run(pool, carry, value, gate, ape_off, norm_off, IDXW, RATIO, whole, 1);
    double *want = calloc((uint64_t)NP * IDXW, sizeof(double));
    for (uint32_t c = 0; c < NP; c++) {
        for (uint32_t x = 0; x < IDXW; x++) {
            double l[4], mx = -1e30, sum = 0.0;
            for (uint32_t i = 0; i < RATIO; i++) {
                l[i] = gate[((uint64_t)c * RATIO + i) * IDXW + x] + ape[i * IDXW + x];
                if (l[i] > mx) mx = l[i];
            }
            for (uint32_t i = 0; i < RATIO; i++) { l[i] = exp(l[i] - mx); sum += l[i]; }
            double acc = 0.0;
            for (uint32_t i = 0; i < RATIO; i++)
                acc += l[i] / sum * value[((uint64_t)c * RATIO + i) * IDXW + x];
            want[(uint64_t)c * IDXW + x] = acc;
        }
        double ss = 0.0;
        for (uint32_t x = 0; x < IDXW; x++) ss += want[(uint64_t)c * IDXW + x] * want[(uint64_t)c * IDXW + x];
        const double r = 1.0 / sqrt(ss / IDXW + 1e-5);
        for (uint32_t x = 0; x < IDXW; x++) want[(uint64_t)c * IDXW + x] *= r * nw[x];
        const double pos = (double)(c * RATIO);
        for (uint32_t i = 0; i < 32; i++) {
            const double theta = pos * pow(1.0e7, -2.0 * (double)i / 64.0);
            const double cs = cos(theta), sn = sin(theta);
            const uint64_t at = (uint64_t)c * IDXW + (IDXW - 64) + 2u * i;
            const double a0 = want[at], a1 = want[at + 1];
            want[at] = a0 * cs - a1 * sn;
            want[at + 1] = a0 * sn + a1 * cs;
        }
    }
    float *pool_h = download_f32(pool, (uint64_t)NP * IDXW);
    const double pool_rel = rel_err(pool_h, want, (uint64_t)NP * IDXW);
    require_ok(pool_rel < 1e-5, "pool matches the reference");
    printf("  key pool: pooled, normed and rotated in pairs within %.1e of the reference\n", pool_rel);

    const uint32_t chunks[] = {3, 1, 6, 2};
    uint32_t singles[12];
    for (uint32_t i = 0; i < T; i++) singles[i] = 1;
    const struct { const uint32_t *steps; uint32_t n; const char *what; } runs[] = {
        {chunks, 4, "chunks of 3, 1, 6 and 2 rows"}, {singles, T, "one row a step"},
    };
    for (uint32_t k = 0; k < 2; k++) {
        ds4_gpu_tensor *p2 = poisoned(pool_bytes);
        ds4_gpu_tensor *c2 = poisoned(carry_bytes);
        pool_run(p2, c2, value, gate, ape_off, norm_off, IDXW, RATIO, runs[k].steps, runs[k].n);
        float *p2_h = download_f32(p2, (uint64_t)NP * IDXW);
        require_ok(memcmp(p2_h, pool_h, pool_bytes) == 0, "a pool across steps is the whole run's");
        printf("  key pool across steps: %s give the whole run's pools bit for bit\n", runs[k].what);
        free(p2_h);
        ds4_gpu_tensor_free(p2);
        ds4_gpu_tensor_free(c2);
    }

    ds4_gpu_tensor *gq = upload_f32(q, (uint64_t)T * IH * IDXW);
    ds4_gpu_tensor *gw = upload_f32(w, (uint64_t)T * IH);
    ds4_gpu_tensor *scores = poisoned((uint64_t)T * NP * sizeof(float));
    require_ok(ds4_gpu_hy4_select_score_tensor(scores, gq, pool, gw, IH, IDXW, NP, 0, T, RATIO, false),
               "score");
    const double wscale = 1.0 / sqrt((double)IDXW * IH);
    double *want_s = calloc((uint64_t)T * NP, sizeof(double));
    for (uint32_t r = 0; r < T; r++)
        for (uint32_t c = 0; c < NP; c++) {
            if (c >= r / RATIO) {
                want_s[(uint64_t)r * NP + c] = -3.402823466e+38f;
                continue;
            }
            double tot = 0.0;
            for (uint32_t h = 0; h < IH; h++) {
                double dot = 0.0;
                for (uint32_t x = 0; x < IDXW; x++)
                    dot += (double)q[((uint64_t)r * IH + h) * IDXW + x] * pool_h[(uint64_t)c * IDXW + x];
                tot += w[(uint64_t)r * IH + h] * wscale * (dot > 0.0 ? dot : 0.0);
            }
            want_s[(uint64_t)r * NP + c] = tot;
        }
    float *score_h = download_f32(scores, (uint64_t)T * NP);
    double worst = 0.0, top = 0.0;
    uint32_t live = 0;
    for (uint32_t r = 0; r < T; r++)
        for (uint32_t c = 0; c < NP; c++) {
            const uint64_t at = (uint64_t)r * NP + c;
            if (c >= r / RATIO) {
                require_ok(score_h[at] == -3.402823466e+38f, "a group not yet complete is masked");
                continue;
            }
            live++;
            if (fabs(want_s[at]) > top) top = fabs(want_s[at]);
            const double err = fabs((double)score_h[at] - want_s[at]);
            if (!(err <= worst)) worst = err;
        }
    const double score_rel = top > 0.0 ? worst / top : worst;
    require_ok(live > 0 && top > 0.0 && score_rel < 1e-5, "score matches the reference");
    printf("  indexer score: %u live scores of sixteen weighted relu heads within %.1e\n", live, score_rel);

    const uint32_t SW = NT * RATIO + RATIO;
    ds4_gpu_tensor *picked = poisoned((uint64_t)T * NT * sizeof(uint32_t));
    require_ok(ds4_gpu_indexer_topk_tensor(picked, scores, NP, T, NT), "topk");
    ds4_gpu_tensor *sel = poisoned((uint64_t)T * SW * sizeof(uint32_t));
    require_ok(ds4_gpu_hy4_pool_expand_tensor(sel, picked, NT, NP, 0, T, RATIO), "expand");
    uint32_t *picked_h = malloc((uint64_t)T * NT * sizeof(uint32_t));
    uint32_t *sel_h = malloc((uint64_t)T * SW * sizeof(uint32_t));
    require_ok(ds4_gpu_tensor_read(picked, 0, picked_h, (uint64_t)T * NT * sizeof(uint32_t)), "read picked");
    require_ok(ds4_gpu_tensor_read(sel, 0, sel_h, (uint64_t)T * SW * sizeof(uint32_t)), "read sel");
    for (uint32_t r = 0; r < T; r++) {
        const uint32_t tail = r / RATIO;
        const uint32_t *row = sel_h + (uint64_t)r * SW;
        if (tail == 0) {
            for (uint32_t i = 0; i < RATIO; i++)
                require_ok(row[i] == 0xffffffffu, "no earlier group selects nothing");
        } else {
            uint32_t best = 0;
            for (uint32_t c = 1; c < tail; c++)
                if (want_s[(uint64_t)r * NP + c] > want_s[(uint64_t)r * NP + best]) best = c;
            require_ok(picked_h[(uint64_t)r * NT] == best, "top pool is the reference's");
            for (uint32_t i = 0; i < RATIO; i++)
                require_ok(row[i] == best * RATIO + i, "a picked pool's members are its positions");
        }
        for (uint32_t i = 0; i < RATIO; i++)
            require_ok(row[NT * RATIO + i] == tail * RATIO + i, "the current group is forced once");
    }
    printf("  indexer selection: the best earlier group's members plus the current group, never twice\n");
    free(value); free(gate); free(q); free(w); free(want); free(want_s);
    free(pool_h); free(score_h); free(picked_h); free(sel_h);
    ds4_gpu_tensor_free(gq); ds4_gpu_tensor_free(gw); ds4_gpu_tensor_free(pool); ds4_gpu_tensor_free(carry);
    ds4_gpu_tensor_free(scores); ds4_gpu_tensor_free(picked); ds4_gpu_tensor_free(sel);
    g_arena.used = mark;
}

typedef struct {
    uint32_t key, idx;
} topk_ref;

static uint32_t topk_key(float s) {
    if (isnan(s)) return 0u;
    uint32_t b;
    memcpy(&b, &s, sizeof(b));
    if (b == 0x80000000u) b = 0u;
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

static int topk_ref_order(const void *a, const void *b) {
    const topk_ref *x = a, *y = b;
    if (x->key != y->key) return x->key > y->key ? -1 : 1;
    return x->idx < y->idx ? -1 : x->idx > y->idx;
}

static int float_desc(const void *a, const void *b) {
    const float x = *(const float *)a, y = *(const float *)b;
    return x > y ? -1 : x < y;
}

static void test_topk_radix(uint32_t NC, uint32_t rows, uint32_t NT) {
    const uint32_t P = 4u, SW = NT * P + P;
    const uint32_t pos0 = NC * P > rows + 8u * P ? NC * P - rows - 8u * P : 0u;
    require_ok(ds4_gpu_hy4_topk_expand_takes(NT, NC), "the radix top-k takes this shape");
    float *s = malloc((uint64_t)rows * NC * sizeof(float));
    uint32_t *order = malloc((uint64_t)rows * NT * sizeof(uint32_t));
    topk_ref *ref = malloc((uint64_t)NC * sizeof(topk_ref));
    require_ok(s && order && ref, "top-k alloc");
    for (uint32_t r = 0; r < rows; r++) {
        float *row = s + (uint64_t)r * NC;
        const uint32_t tail = (pos0 + r) / P;
        const uint32_t live = r % 3u == 0u && tail > NT / 2u ? NT / 2u : tail;
        const float dead = r % 3u == 1u ? -3.402823466e+38f : -INFINITY;
        for (uint32_t c = 0; c < NC; c++) {
            const float v = muse_frand();
            row[c] = r % 2u == 0u ? floorf(v * 32.0f) / 32.0f : v;
            if (r % 2u != 0u && c >= 3u && c % 17u == 5u) row[c] = row[c - 3u];
        }
        if (NC > 2u) {
            row[1] = -0.0f;
            row[2] = 0.0f;
        }
        for (uint32_t c = live; c < NC; c++) row[c] = dead;
        for (uint32_t c = 0; c < NC; c++) ref[c] = (topk_ref){ topk_key(row[c]), c };
        qsort(ref, NC, sizeof(*ref), topk_ref_order);
        for (uint32_t i = 0; i < NT; i++) order[(uint64_t)r * NT + i] = ref[i].idx;
    }
    ds4_gpu_tensor *scores = upload_f32(s, (uint64_t)rows * NC);
    ds4_gpu_tensor *got = poisoned((uint64_t)rows * SW * sizeof(uint32_t));
    require_ok(ds4_gpu_hy4_topk_expand_tensor(got, scores, NT, NC, pos0, rows, P), "radix top-k");
    ds4_gpu_tensor *picked = ds4_gpu_tensor_alloc((uint64_t)rows * NT * sizeof(uint32_t));
    require_ok(picked && ds4_gpu_tensor_write(picked, 0, order, (uint64_t)rows * NT * sizeof(uint32_t)),
               "reference order upload");
    ds4_gpu_tensor *want = poisoned((uint64_t)rows * SW * sizeof(uint32_t));
    require_ok(ds4_gpu_hy4_pool_expand_tensor(want, picked, NT, NC, pos0, rows, P), "expand the reference order");
    ds4_gpu_tensor *core = poisoned((uint64_t)rows * NT * sizeof(uint32_t));
    require_ok(ds4_gpu_indexer_topk_tensor(core, scores, NC, rows, NT), "core top-k");
    uint32_t *got_h = malloc((uint64_t)rows * SW * sizeof(uint32_t));
    uint32_t *want_h = malloc((uint64_t)rows * SW * sizeof(uint32_t));
    uint32_t *core_h = malloc((uint64_t)rows * NT * sizeof(uint32_t));
    float *a = malloc((uint64_t)NT * sizeof(float)), *b = malloc((uint64_t)NT * sizeof(float));
    uint8_t *seen = malloc(NC);
    require_ok(got_h && want_h && core_h && a && b && seen, "top-k read alloc");
    require_ok(ds4_gpu_tensor_read(got, 0, got_h, (uint64_t)rows * SW * sizeof(uint32_t)) &&
               ds4_gpu_tensor_read(want, 0, want_h, (uint64_t)rows * SW * sizeof(uint32_t)) &&
               ds4_gpu_tensor_read(core, 0, core_h, (uint64_t)rows * NT * sizeof(uint32_t)), "top-k read");
    require_ok(memcmp(got_h, want_h, (uint64_t)rows * SW * sizeof(uint32_t)) == 0,
               "the radix top-k writes pool_expand of the score-then-index order");
    uint32_t tied_cuts = 0;
    for (uint32_t r = 0; r < rows; r++) {
        const float *row = s + (uint64_t)r * NC;
        const uint32_t *mine = order + (uint64_t)r * NT, *theirs = core_h + (uint64_t)r * NT;
        memset(seen, 0, NC);
        for (uint32_t i = 0; i < NT; i++) {
            require_ok(theirs[i] < NC && !seen[theirs[i]], "the core top-k picks distinct pools");
            seen[theirs[i]] = 1;
            a[i] = row[mine[i]];
            b[i] = row[theirs[i]];
        }
        const uint32_t cut = topk_key(row[mine[NT - 1u]]);
        for (uint32_t i = 0; i < NT; i++)
            require_ok(topk_key(row[mine[i]]) == cut || seen[mine[i]],
                       "every pool above the cut score is in the core top-k's set");
        qsort(b, NT, sizeof(*b), float_desc);
        for (uint32_t i = 0; i < NT; i++)
            require_ok(a[i] == b[i], "the radix and core top-k pick the same scores");
        for (uint32_t c = 0; c < NC; c++)
            if (topk_key(row[c]) == cut && !seen[c]) {
                tied_cuts++;
                break;
            }
    }
    printf("  radix top-k, %u of %u pools, %u rows: score-then-index order, pool_expand's bits, the core set "
           "(%u rows tied at the cut)\n", NT, NC, rows, tied_cuts);
    free(s); free(order); free(ref); free(got_h); free(want_h); free(core_h); free(a); free(b); free(seen);
    ds4_gpu_tensor_free(scores); ds4_gpu_tensor_free(got); ds4_gpu_tensor_free(picked);
    ds4_gpu_tensor_free(want); ds4_gpu_tensor_free(core);
}

static void test_topk_radix_shapes(void) {
    const uint32_t comps[6] = { 511, 600, 2048, 4097, 12288, 65536 }, row_counts[3] = { 1, 4, 97 };
    for (uint32_t c = 0; c < 6u; c++)
        for (uint32_t r = 0; r < 3u; r++) test_topk_radix(comps[c], row_counts[r], 511);
    test_topk_radix(2048, 4, 512);
}

static void test_router_select(uint32_t NE) {
    const uint32_t USED = 16;
    const uint64_t mark = g_arena.used;
    double *bd;
    const uint64_t bias_off = muse_arena_f32(&g_arena, NE, &bd, -0.2f, 0.2f);
    free(bd);
    float *bias = (float *)(g_arena.base + bias_off);
    float logits[512];
    for (uint32_t j = 0; j < NE; j++) logits[j] = muse_frand() * 8.0f - 4.0f;
    for (uint32_t j = 1; j < NE; j += 7) {
        logits[j] = logits[j - 1];
        bias[j] = bias[j - 1];
    }
    for (uint32_t j = 0; j < 24; j++) {
        logits[j * 11u % NE] = 4.0f;
        bias[j * 11u % NE] = 0.25f;
    }
    ds4_gpu_tensor *gl = upload_f32(logits, NE);
    ds4_gpu_tensor *sel = poisoned(USED * sizeof(int32_t)), *wt = poisoned(USED * sizeof(float));
    ds4_gpu_tensor *pr = poisoned(NE * sizeof(float));
    require_ok(ds4_gpu_router_sigmoid_select_tensor(sel, wt, pr, g_arena.base, g_arena.size, bias_off, gl, NE, USED,
                                                   2.5f), "router select");
    int32_t got[16];
    float w[16], *probs = download_f32(pr, NE);
    require_ok(ds4_gpu_tensor_read(sel, 0, got, sizeof(got)) && ds4_gpu_tensor_read(wt, 0, w, sizeof(w)),
               "router select read");
    float score[512];
    for (uint32_t j = 0; j < NE; j++) {
        require_ok(isfinite(probs[j]), "router probabilities are written");
        score[j] = probs[j] + bias[j];
    }
    bool taken[512] = { false };
    float sum = 0.0f;
    for (uint32_t k = 0; k < USED; k++) {
        int32_t best = -1;
        for (uint32_t j = 0; j < NE; j++)
            if (!taken[j] && (best < 0 || score[j] > score[best])) best = (int32_t)j;
        taken[best] = true;
        require_ok(got[k] == best, "the router picks the reference's experts in its order, ties by index");
        sum += probs[best];
    }
    for (uint32_t k = 0; k < USED; k++) {
        const double want = (double)probs[got[k]] / (double)sum * 2.5;
        require_ok(fabs(w[k] - want) <= 1e-6 * fabs(want), "router weights are the picked probabilities normalised");
    }
    {
        static const char *const name = "DS4_METAL_ROUTER_SELECT_SHUFFLE";
        const char *v = getenv(name);
        char *saved = v ? strdup(v) : NULL;
        require_ok(!v || saved, "switch save");
        require_ok(setenv(name, "0", 1) == 0, "the barrier network");
        ds4_gpu_tensor *sel2 = poisoned(USED * sizeof(int32_t)), *wt2 = poisoned(USED * sizeof(float));
        ds4_gpu_tensor *pr2 = poisoned(NE * sizeof(float));
        const int ok = ds4_gpu_router_sigmoid_select_tensor(sel2, wt2, pr2, g_arena.base, g_arena.size, bias_off, gl,
                                                            NE, USED, 2.5f);
        require_ok(saved ? setenv(name, saved, 1) == 0 : unsetenv(name) == 0, "switch restore");
        free(saved);
        require_ok(ok, "router select on the barrier network");
        int32_t got2[16];
        float w2[16], *probs2 = download_f32(pr2, NE);
        require_ok(ds4_gpu_tensor_read(sel2, 0, got2, sizeof(got2)) && ds4_gpu_tensor_read(wt2, 0, w2, sizeof(w2)),
                   "network read");
        require_ok(memcmp(got2, got, sizeof(got)) == 0 && memcmp(w2, w, sizeof(w)) == 0 &&
                       memcmp(probs2, probs, NE * sizeof(float)) == 0,
                   "the shuffle exchanges pick, weigh and write the barrier network's bits");
        free(probs2);
        ds4_gpu_tensor_free(sel2); ds4_gpu_tensor_free(wt2); ds4_gpu_tensor_free(pr2);
    }
    printf("  router select, %u experts: the top %u in order with 24 equal leaders and repeated pairs, weights "
           "normalised; the shuffle exchanges are the barrier network's bits\n", NE, USED);
    free(probs);
    ds4_gpu_tensor_free(gl); ds4_gpu_tensor_free(sel); ds4_gpu_tensor_free(wt); ds4_gpu_tensor_free(pr);
    g_arena.used = mark;
}

static void test_select_wide(void) {
    const uint32_t IH = 16, D = 128, NP = 37, T = 4, POS0 = 140, RATIO = 4;
    const uint64_t nq = (uint64_t)T * IH * D, np = (uint64_t)NP * D, nw = (uint64_t)T * IH;
    float *q = malloc(nq * sizeof(float)), *pool = malloc(np * sizeof(float)), *w = malloc(nw * sizeof(float));
    for (uint64_t i = 0; i < nq; i++) q[i] = muse_frand() * 2.0f - 1.0f;
    for (uint64_t i = 0; i < np; i++) pool[i] = muse_frand() * 2.0f - 1.0f;
    for (uint64_t i = 0; i < nw; i++) w[i] = muse_frand() * 2.0f - 1.0f;
    ds4_gpu_tensor *gq = upload_f32(q, nq), *gp = upload_f32(pool, np), *gw = upload_f32(w, nw);
    ds4_gpu_tensor *scores = poisoned((uint64_t)T * NP * sizeof(float));
    require_ok(ds4_gpu_hy4_select_score_tensor(scores, gq, gp, gw, IH, D, NP, POS0, T, RATIO, false), "wide score");
    float *got = download_f32(scores, (uint64_t)T * NP);
    const double scale = 1.0 / sqrt((double)D * IH);
    double worst = 0.0, top = 0.0;
    uint32_t live = 0, masked = 0;
    for (uint32_t r = 0; r < T; r++)
        for (uint32_t c = 0; c < NP; c++) {
            const float s = got[(uint64_t)r * NP + c];
            if (c >= (POS0 + r) / RATIO) {
                require_ok(s == -3.402823466e+38f, "a pool past the row's complete groups is masked");
                masked++;
                continue;
            }
            double tot = 0.0;
            for (uint32_t h = 0; h < IH; h++) {
                double dot = 0.0;
                for (uint32_t x = 0; x < D; x++)
                    dot += (double)q[((uint64_t)r * IH + h) * D + x] * pool[(uint64_t)c * D + x];
                tot += w[(uint64_t)r * IH + h] * scale * (dot > 0.0 ? dot : 0.0);
            }
            if (fabs(tot) > top) top = fabs(tot);
            const double err = fabs((double)s - tot);
            if (!(err <= worst)) worst = err;
            live++;
        }
    const double rel = top > 0.0 ? worst / top : worst;
    require_ok(live > 0 && masked > 0 && rel < 1e-5, "every live score across threadgroups matches the reference");
    printf("  indexer score, %u pools over %u threadgroups: %u live within %.1e, %u masked\n",
           NP, (NP + 7u) / 8u, live, rel, masked);
    free(q); free(pool); free(w); free(got);
    ds4_gpu_tensor_free(gq); ds4_gpu_tensor_free(gp); ds4_gpu_tensor_free(gw); ds4_gpu_tensor_free(scores);
}

static float *select_nax_run(ds4_gpu_tensor *gq, ds4_gpu_tensor *gp, ds4_gpu_tensor *gw, uint32_t NP, uint32_t pos0,
                             uint32_t rows) {
    ds4_gpu_tensor *scores = poisoned((uint64_t)rows * NP * sizeof(float));
    require_ok(ds4_gpu_hy4_select_score_tensor(scores, gq, gp, gw, 16, 128, NP, pos0, rows, 4, true),
               "tensor-unit score");
    float *got = download_f32(scores, (uint64_t)rows * NP);
    ds4_gpu_tensor_free(scores);
    return got;
}

static void test_select_nax(uint32_t NP, uint32_t POS0) {
    if (!ds4_gpu_hy4_attention_nax_available()) {
        printf("  indexer score on the tensor units: this device has no tensor API, the scalar kernel runs\n");
        return;
    }
    require_ok(ds4_gpu_hy4_select_score_nax_available(), "the tensor-unit score kernel is built where the device "
                                                         "has the tensor API");
    const uint32_t IH = 16, D = 128, T = 97, RATIO = 4;
    const uint64_t nq = (uint64_t)T * IH * D, np = (uint64_t)NP * D, nw = (uint64_t)T * IH;
    float *q = random_f32(nq, -1.0f, 1.0f), *pool = random_f32(np, -1.0f, 1.0f), *w = random_f32(nw, -1.0f, 1.0f);
    ds4_gpu_tensor *gq = upload_f32(q, nq), *gp = upload_f32(pool, np), *gw = upload_f32(w, nw);
    float *got = select_nax_run(gq, gp, gw, NP, POS0, T);
    const double scale = 1.0 / sqrt((double)D * IH);
    double worst = 0.0, top = 0.0;
    uint32_t live = 0, masked = 0;
    for (uint32_t r = 0; r < T; r++)
        for (uint32_t c = 0; c < NP; c++) {
            const float s = got[(uint64_t)r * NP + c];
            if (c >= (POS0 + r) / RATIO) {
                require_ok(s == -3.402823466e+38f, "a pool past the row's complete groups is masked");
                masked++;
                continue;
            }
            double tot = 0.0;
            for (uint32_t h = 0; h < IH; h++) {
                double dot = 0.0;
                for (uint32_t x = 0; x < D; x++)
                    dot += (double)q[((uint64_t)r * IH + h) * D + x] * pool[(uint64_t)c * D + x];
                tot += w[(uint64_t)r * IH + h] * scale * (dot > 0.0 ? dot : 0.0);
            }
            if (fabs(tot) > top) top = fabs(tot);
            const double err = fabs((double)s - tot);
            if (!(err <= worst)) worst = err;
            live++;
        }
    const double rel = top > 0.0 ? worst / top : worst;
    require_ok(live > 0 && rel < 1e-5, "every live tensor-unit score matches the reference within 1e-5");
    const uint32_t singles[] = { 0, 1, 48, T - 1u };
    for (size_t k = 0; k < sizeof(singles) / sizeof(singles[0]); k++) {
        const uint32_t r = singles[k];
        ds4_gpu_tensor *q1 = upload_f32(q + (uint64_t)r * IH * D, (uint64_t)IH * D);
        ds4_gpu_tensor *w1 = upload_f32(w + (uint64_t)r * IH, IH);
        float *one = select_nax_run(q1, gp, w1, NP, POS0 + r, 1);
        require_ok(memcmp(one, got + (uint64_t)r * NP, (uint64_t)NP * sizeof(float)) == 0,
                   "a row's tensor-unit scores are the same bits alone and in a batch");
        free(one);
        ds4_gpu_tensor_free(q1); ds4_gpu_tensor_free(w1);
    }
    printf("  indexer score on the tensor units, %u pools over %u threadgroups from position %u: %u live within "
           "%.1e, %u masked; rows 0, 1, 48 and 96 alone are the 97-row run's bits\n",
           NP, (NP + 127u) / 128u, POS0, live, rel, masked);
    free(q); free(pool); free(w); free(got);
    ds4_gpu_tensor_free(gq); ds4_gpu_tensor_free(gp); ds4_gpu_tensor_free(gw);
}

static void hc_pre_read_run(const float *x, uint32_t rows, uint64_t fn_off, uint64_t scale_off, uint64_t base_off,
                            uint64_t w_off, float eps, float *split, float *pre, float *normed) {
    const uint32_t E = 3072, HC = 4, n = HC * E, slices = (n + 255u) / 256u;
    ds4_gpu_tensor *gx = upload_f32(x, (uint64_t)rows * n);
    ds4_gpu_tensor *gs = poisoned((uint64_t)rows * 2u * HC * sizeof(float));
    ds4_gpu_tensor *gp = poisoned((uint64_t)rows * E * sizeof(float));
    ds4_gpu_tensor *gn = poisoned((uint64_t)rows * E * sizeof(float));
    ds4_gpu_tensor *part = poisoned((uint64_t)rows * slices * 9u * sizeof(float));
    require_ok(ds4_gpu_hy4_hc_pre_read_tensor(gs, gp, gn, part, gx, g_arena.base, g_arena.size, fn_off, scale_off,
                                              base_off, w_off, E, HC, rows, eps),
               "fused hc mix, gates and read");
    require_ok(ds4_gpu_tensor_read(gs, 0, split, (uint64_t)rows * 2u * HC * sizeof(float)) &&
               ds4_gpu_tensor_read(gp, 0, pre, (uint64_t)rows * E * sizeof(float)) &&
               ds4_gpu_tensor_read(gn, 0, normed, (uint64_t)rows * E * sizeof(float)),
               "fused hc read back");
    ds4_gpu_tensor_free(gx); ds4_gpu_tensor_free(gs); ds4_gpu_tensor_free(gp); ds4_gpu_tensor_free(gn);
    ds4_gpu_tensor_free(part);
}

static void test_hc_pre_read(void) {
    const uint32_t E = 3072, HC = 4, n = HC * E, T = 97;
    const float eps = 1e-6f;
    const uint64_t mark = g_arena.used;
    double *d;
    const uint64_t fn_off = muse_arena_f32(&g_arena, 2u * HC * n, &d, -0.05f, 0.05f);
    free(d);
    const uint64_t scale_off = muse_arena_f32(&g_arena, 2, &d, 0.5f, 1.5f);
    free(d);
    const uint64_t base_off = muse_arena_f32(&g_arena, 2u * HC, &d, -1.0f, 1.0f);
    free(d);
    const uint64_t w_off = muse_arena_f32(&g_arena, E, &d, 0.5f, 1.5f);
    free(d);
    const float *fn = (const float *)((const char *)g_arena.base + fn_off);
    const float *scale = (const float *)((const char *)g_arena.base + scale_off);
    const float *base = (const float *)((const char *)g_arena.base + base_off);
    const float *w = (const float *)((const char *)g_arena.base + w_off);
    float *x = malloc((uint64_t)T * n * sizeof(float));
    for (uint64_t i = 0; i < (uint64_t)T * n; i++) x[i] = (float)(muse_frand() * 4.0 - 2.0);
    float *split = malloc((uint64_t)T * 2u * HC * sizeof(float));
    float *pre = malloc((uint64_t)T * E * sizeof(float)), *normed = malloc((uint64_t)T * E * sizeof(float));
    hc_pre_read_run(x, T, fn_off, scale_off, base_off, w_off, eps, split, pre, normed);
    double worst_g = 0.0, worst_p = 0.0, worst_n = 0.0, top_p = 0.0, top_n = 0.0;
    double *rp = malloc((uint64_t)E * sizeof(double));
    for (uint32_t r = 0; r < T; r++) {
        const float *xr = x + (uint64_t)r * n;
        double ss = 0.0, mix[8], gate[8];
        for (uint32_t i = 0; i < n; i++) ss += (double)xr[i] * xr[i];
        const double inv = 1.0 / sqrt(ss / n + eps);
        for (uint32_t k = 0; k < 2u * HC; k++) {
            double dot = 0.0;
            for (uint32_t i = 0; i < n; i++) dot += (double)fn[(uint64_t)k * n + i] * xr[i];
            mix[k] = dot * inv;
            gate[k] = k < HC ? 1.0 / (1.0 + exp(-(mix[k] * scale[0] + base[k]))) + 1e-6
                             : 2.0 / (1.0 + exp(-(mix[k] * scale[1] + base[k]))) + 1e-6;
            const double err = fabs(gate[k] - split[(uint64_t)r * 2u * HC + k]);
            if (!(err <= worst_g)) worst_g = err;
        }
        double ps = 0.0;
        for (uint32_t e = 0; e < E; e++) {
            double acc = 0.0;
            for (uint32_t s = 0; s < HC; s++) acc += (double)xr[(uint64_t)s * E + e] * gate[s];
            rp[e] = acc;
            ps += acc * acc;
        }
        const double sc = 1.0 / sqrt(ps / E + eps);
        for (uint32_t e = 0; e < E; e++) {
            const double nv = rp[e] * sc * w[e];
            if (fabs(rp[e]) > top_p) top_p = fabs(rp[e]);
            if (fabs(nv) > top_n) top_n = fabs(nv);
            const double ep = fabs(rp[e] - pre[(uint64_t)r * E + e]), en = fabs(nv - normed[(uint64_t)r * E + e]);
            if (!(ep <= worst_p)) worst_p = ep;
            if (!(en <= worst_n)) worst_n = en;
        }
    }
    worst_p /= top_p;
    worst_n /= top_n;
    require_ok(worst_g < 1e-5 && worst_p < 1e-5 && worst_n < 1e-5,
               "the fused hc gates, pre and normed rows match the double reference within 1e-5");
    const uint32_t singles[] = { 0, 1, 48, T - 1u };
    float *s1 = malloc(2u * HC * sizeof(float)), *p1 = malloc(E * sizeof(float)), *n1 = malloc(E * sizeof(float));
    for (size_t k = 0; k < sizeof(singles) / sizeof(singles[0]); k++) {
        const uint32_t r = singles[k];
        hc_pre_read_run(x + (uint64_t)r * n, 1, fn_off, scale_off, base_off, w_off, eps, s1, p1, n1);
        require_ok(memcmp(s1, split + (uint64_t)r * 2u * HC, 2u * HC * sizeof(float)) == 0 &&
                   memcmp(p1, pre + (uint64_t)r * E, E * sizeof(float)) == 0 &&
                   memcmp(n1, normed + (uint64_t)r * E, E * sizeof(float)) == 0,
                   "a row's fused hc gates, pre and normed row are the same bits alone and in a 97-row batch");
    }
    printf("  fused hc mix, gates and read, %u rows of %u stream values in %u slices: gates within %.1e, pre %.1e, "
           "normed %.1e of the double reference; rows 0, 1, 48 and 96 alone are the 97-row run's bits\n",
           T, n, (n + 255u) / 256u, worst_g, worst_p, worst_n);
    free(s1); free(p1); free(n1); free(rp); free(x); free(split); free(pre); free(normed);
    g_arena.used = mark;
}

static void test_hc_gates(void) {
    const uint32_t E = 64, HC = 4, ROWS = 3;
    const void *map = g_arena.base;
    const uint64_t size = g_arena.size;
    const uint64_t mark = g_arena.used;
    double *d;
    const uint64_t scale_off = muse_arena_f32(&g_arena, 2, &d, 0.5f, 1.5f);
    free(d);
    const uint64_t base_off = muse_arena_f32(&g_arena, 2u * HC, &d, -1.0f, 1.0f);
    free(d);
    const float *scale = (const float *)((const char *)map + scale_off);
    const float *base = (const float *)((const char *)map + base_off);
    float *mix = malloc((uint64_t)ROWS * 2u * HC * sizeof(float));
    for (uint64_t i = 0; i < (uint64_t)ROWS * 2u * HC; i++) mix[i] = (float)(muse_frand() * 6.0 - 3.0);
    ds4_gpu_tensor *gmix = upload_f32(mix, (uint64_t)ROWS * 2u * HC);
    ds4_gpu_tensor *split = poisoned((uint64_t)ROWS * 2u * HC * sizeof(float));
    require_ok(ds4_gpu_hy4_hc_pre_tensor(split, gmix, map, size, scale_off, base_off, E, HC, ROWS),
               "hc pre");
    float *got = malloc((uint64_t)ROWS * 2u * HC * sizeof(float));
    require_ok(ds4_gpu_tensor_read(split, 0, got, (uint64_t)ROWS * 2u * HC * sizeof(float)),
               "hc pre read");
    for (uint32_t r = 0; r < ROWS; r++) {
        for (uint32_t s = 0; s < HC; s++) {
            const double pre = 1.0 / (1.0 + exp(-(mix[(uint64_t)r * 2u * HC + s] * scale[0] +
                                                 base[s]))) + 1e-6;
            const double post = 2.0 / (1.0 + exp(-(mix[(uint64_t)r * 2u * HC + HC + s] * scale[1] +
                                                  base[HC + s]))) + 1e-6;
            require_ok(fabs(got[(uint64_t)r * 2u * HC + s] - pre) < 1e-5,
                       "the pre gate is sigmoid of its own scale and base, plus the file's epsilon");
            require_ok(fabs(got[(uint64_t)r * 2u * HC + HC + s] - post) < 1e-5,
                       "the post gate carries the file's magnitude, and its own scale");
        }
    }
    printf("  hc gates: %u rows, %u streams, pre and post from their own scale and base\n", ROWS, HC);
    free(mix); free(got);
    ds4_gpu_tensor_free(gmix); ds4_gpu_tensor_free(split);
    g_arena.used = mark;
}

static void require_same(const ds4_gpu_tensor *got, const ds4_gpu_tensor *want, uint64_t n, const char *what) {
    float *g = download_f32(got, n), *w = download_f32(want, n);
    for (uint64_t i = 0; i < n; i++) require_ok(isfinite(g[i]), what);
    require_ok(memcmp(g, w, n * sizeof(float)) == 0, what);
    free(g); free(w);
}

static void require_ring_same(const ds4_gpu_tensor *got, const ds4_gpu_tensor *want, uint32_t ring, uint32_t width,
                              uint32_t elem, const char *what) {
    const uint64_t bytes = (uint64_t)ring * width * elem;
    uint8_t *g = malloc(bytes), *w = malloc(bytes);
    require_ok(g && w && ds4_gpu_tensor_read(got, 0, g, bytes) && ds4_gpu_tensor_read(want, 0, w, bytes),
               "ring read");
    for (uint64_t i = 0; i < bytes; i += elem) {
        if (memcmp(g + i, w + i, elem) == 0) continue;
        fprintf(stderr, "%s: the %s ring differs first at slot %llu, element %llu\n", what, elem == 2u ? "half" : "f32",
                (unsigned long long)(i / elem / width), (unsigned long long)(i / elem % width));
        require_ok(false, what);
    }
    free(g); free(w);
}

static void ride_case(bool sparse, bool half, uint32_t pos0, uint32_t ring) {
    const uint32_t LQ = 1024, KV = 512, R = 64, D = 256, KM = 192, IQ = 2048, NH = sparse ? 32u : 64u, QO = NH * D;
    const uint32_t rope0 = pos0 + 3u, elem = half ? 2u : 4u;
    const float eps = 1e-6f, base = sparse ? 10000.0f : 160000.0f;
    const void *map = g_arena.base;
    const uint64_t size = g_arena.size, mark = g_arena.used;
    double *d;
    const uint64_t qb = hy4_arena_rows(HY4_Q8_0, QO, LQ, 0.02f), iqb = hy4_arena_rows(HY4_Q8_0, IQ, LQ, 0.02f);
    const uint64_t kb = hy4_arena_rows(HY4_Q8_0, (uint64_t)NH * KV, KM, 0.02f);
    const uint64_t kvw = muse_arena_f32(&g_arena, KV, &d, 0.25f, 2.0f);
    free(d);
    float *xh = random_f32(LQ, -2.0f, 2.0f), *kvh = random_f32(KV + R, -3.0f, 3.0f);
    ds4_gpu_tensor *x = upload_f32(xh, LQ), *kv = upload_f32(kvh, KV + R);
    ds4_gpu_tensor *qa = poisoned((uint64_t)QO * 4u), *iqa = poisoned((uint64_t)IQ * 4u);
    ds4_gpu_tensor *qr = poisoned((uint64_t)QO * 4u), *iqr = poisoned((uint64_t)IQ * 4u);
    ds4_gpu_tensor *rla = poisoned((uint64_t)ring * KV * elem), *rra = poisoned((uint64_t)ring * R * elem);
    ds4_gpu_tensor *rlr = poisoned((uint64_t)ring * KV * elem), *rrr = poisoned((uint64_t)ring * R * elem);
    ds4_gpu_tensor *lata = poisoned(KV * 4u), *rota = poisoned(R * 4u), *latr = poisoned(KV * 4u);
    ds4_gpu_tensor *rotr = poisoned(R * 4u);
    ds4_gpu_tensor *oa = poisoned((uint64_t)NH * KV * 4u), *orr = poisoned((uint64_t)NH * KV * 4u);
    if (sparse) {
        ds4_gpu_matvec_join_item items[2] = { { qa, qb, HY4_Q8_0, QO, NULL }, { iqa, iqb, HY4_Q8_0, IQ, NULL } };
        require_ok(ds4_gpu_matmul_join_decode_tensor(items, 2, map, size, LQ, x), "separate q_b and indexer q_b join");
    } else {
        require_ok(ds4_gpu_matmul_q8_0_tensor(qa, map, size, qb, LQ, QO, x, 1), "separate q_b matvec");
    }
    require_ok(ds4_gpu_hy4_kv_fold_tensor(rla, rra, lata, rota, kv, map, size, kvw, KV, R, ring, pos0, rope0, 4096u,
                                          base, 1, eps, half) &&
               ds4_gpu_rope_tail_tensor(qa, 1, NH, D, R, rope0, 4096u, false, base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f) &&
               ds4_gpu_core_head_rowdot_rows_tensor(oa, qa, map, size, kb, HY4_Q8_0, NH, NH, 0, KM, D, KV, 1),
               "separate KV fold, q rope and k_b row dot");
    require_ok(ds4_gpu_hy4_qb_kv_fold_available(LQ, QO, KV), "the q_b matvec's threadgroup is the KV fold's");
    require_ok(ds4_gpu_hy4_qb_kv_fold_tensor(qr, qb, QO, sparse ? iqr : NULL, iqb, sparse ? IQ : 0u, x, LQ, rlr, rrr,
                                             latr, rotr, kv, map, size, kvw, KV, R, ring, pos0, rope0, 4096u, base,
                                             eps, half) &&
               ds4_gpu_hy4_rowdot_q_rope_tensor(orr, qr, map, size, kb, NH, KM, D, KV, R, rope0, 4096u, base),
               "q_b with the KV fold, row dot with q's rope");
    require_same(qr, qa, QO, "q_b with the KV fold and the row dot with the rope give the separate dispatches' q");
    if (sparse) require_same(iqr, iqa, IQ, "the joined indexer q_b with the KV fold is the separate join's");
    require_same(latr, lata, KV, "the KV fold inside q_b writes the separate fold's latent");
    require_same(rotr, rota, R, "the KV fold inside q_b writes the separate fold's rotary values");
    require_ring_same(rlr, rla, ring, KV, elem, "the KV fold inside q_b writes the separate fold's latent ring");
    require_ring_same(rrr, rra, ring, R, elem, "the KV fold inside q_b writes the separate fold's rotary ring");
    require_same(orr, oa, (uint64_t)NH * KV, "the row dot with q's rope is the separate row dot's bits");
    ds4_gpu_tensor *const all[] = { x, kv, qa, iqa, qr, iqr, rla, rra, rlr, rrr, lata, rota, latr, rotr, oa, orr };
    for (size_t i = 0; i < sizeof(all) / sizeof(all[0]); i++) ds4_gpu_tensor_free(all[i]);
    free(xh); free(kvh);
    g_arena.used = mark;
}

static void rowdot_gate_case(uint32_t NH) {
    const uint32_t n_in = 512, stride = 512, n_out = 256;
    const uint64_t mark = g_arena.used;
    const uint64_t w = hy4_arena_rows(HY4_Q8_0, (uint64_t)NH * n_out, n_in, 0.02f);
    const uint32_t row_counts[] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16, 17 };
    const char *saved = getenv("DS4_CORE_HEAD_ROWDOT_ROWS");
    char saved_buf[32];
    const bool had_saved = saved != NULL;
    if (had_saved) snprintf(saved_buf, sizeof(saved_buf), "%s", saved);
    for (uint32_t c = 0; c < (uint32_t)(sizeof(row_counts) / sizeof(row_counts[0])); c++) {
        const uint32_t rows = row_counts[c];
        const uint64_t nx = (uint64_t)rows * NH * stride, n = (uint64_t)rows * NH * n_out;
        float *xh = random_f32(nx, -1.0f, 1.0f), *gh = random_f32(n, -6.0f, 6.0f);
        ds4_gpu_tensor *x = upload_f32(xh, nx), *gate = upload_f32(gh, n);
        ds4_gpu_tensor *a = poisoned(n * sizeof(float)), *b = poisoned(n * sizeof(float));
        ds4_gpu_tensor *a0 = poisoned(n * sizeof(float)), *a1 = poisoned(n * sizeof(float));
        setenv("DS4_CORE_HEAD_ROWDOT_ROWS", "0", 1);
        require_ok(ds4_gpu_core_head_rowdot_rows_tensor(a0, x, g_arena.base, g_arena.size, w, HY4_Q8_0, NH, NH, 0, n_in,
                                                        stride, n_out, rows),
                   "plain head row dot off");
        require_ok(ds4_gpu_core_head_rowdot_rows_tensor(a, x, g_arena.base, g_arena.size, w, HY4_Q8_0, NH, NH, 0, n_in,
                                                        stride, n_out, rows) &&
                   ds4_gpu_hy4_gate_mul_tensor(a, gate, NH, n_out, rows),
                   "v_b row dot then the attention gate");
        setenv("DS4_CORE_HEAD_ROWDOT_ROWS", "1", 1);
        require_ok(ds4_gpu_core_head_rowdot_rows_tensor(a1, x, g_arena.base, g_arena.size, w, HY4_Q8_0, NH, NH, 0, n_in,
                                                        stride, n_out, rows),
                   "weight-reuse head row dot on");
        require_ok(ds4_gpu_hy4_rowdot_gate_tensor(b, x, gate, g_arena.base, g_arena.size, w, NH, n_in, stride, n_out,
                                                  rows),
                   "v_b row dot with the gate riding");
        float *ha0 = download_f32(a0, n), *ha1 = download_f32(a1, n);
        require_ok(memcmp(ha0, ha1, n * sizeof(float)) == 0, "multi-row head row dot is one-row's bits");
        float *ha = download_f32(a, n), *hb = download_f32(b, n);
        require_ok(memcmp(ha, hb, n * sizeof(float)) == 0, "the gated row dot is the row dot and the gate kernel's bits");
        if (NH == 64 && (rows == 5 || rows == 16)) {
            const int reps = 40;
            double t_off = 0.0, t_on = 0.0;
            setenv("DS4_CORE_HEAD_ROWDOT_ROWS", "0", 1);
            require_ok(ds4_gpu_hy4_rowdot_gate_tensor(b, x, gate, g_arena.base, g_arena.size, w, NH, n_in, stride, n_out, rows), "warm off");
            double t0 = now_sec();
            require_ok(ds4_gpu_begin_commands(), "begin off");
            for (int r = 0; r < reps; r++)
                require_ok(ds4_gpu_hy4_rowdot_gate_tensor(b, x, gate, g_arena.base, g_arena.size, w, NH, n_in, stride, n_out, rows), "bench off");
            require_ok(ds4_gpu_end_commands(), "end off");
            t_off = (now_sec() - t0) * 1e6 / reps;
            setenv("DS4_CORE_HEAD_ROWDOT_ROWS", "1", 1);
            require_ok(ds4_gpu_hy4_rowdot_gate_tensor(b, x, gate, g_arena.base, g_arena.size, w, NH, n_in, stride, n_out, rows), "warm on");
            t0 = now_sec();
            require_ok(ds4_gpu_begin_commands(), "begin on");
            for (int r = 0; r < reps; r++)
                require_ok(ds4_gpu_hy4_rowdot_gate_tensor(b, x, gate, g_arena.base, g_arena.size, w, NH, n_in, stride, n_out, rows), "bench on");
            require_ok(ds4_gpu_end_commands(), "end on");
            t_on = (now_sec() - t0) * 1e6 / reps;
            printf("  v_b rowdot_gate 64h x %u rows: off %.1f us -> on %.1f us (%.2fx)\n",
                   rows, t_off, t_on, t_off / (t_on > 0.0 ? t_on : 1.0));
        }
        free(ha0); free(ha1); free(ha); free(hb);
        ds4_gpu_tensor_free(a0); ds4_gpu_tensor_free(a1);
        ds4_gpu_tensor_free(a); ds4_gpu_tensor_free(b);
        free(xh); free(gh);
        ds4_gpu_tensor_free(x); ds4_gpu_tensor_free(gate);
    }
    if (had_saved) setenv("DS4_CORE_HEAD_ROWDOT_ROWS", saved_buf, 1);
    else unsetenv("DS4_CORE_HEAD_ROWDOT_ROWS");
    printf("  v_b row dot with the attention gate (%u heads, 512 -> 256): bit-exact for 1..9, 12 and 15..17 rows\n", NH);
    g_arena.used = mark;
}

static void test_rowdot_gate(void) {
    rowdot_gate_case(64);
    rowdot_gate_case(32);
}

static float e4m3fn_ref_value(uint8_t code) {
    const int exp = (code >> 3) & 15;
    const int man = code & 7;
    float v = exp ? ldexpf(1.0f + (float)man / 8.0f, exp - 7) : ldexpf((float)man, -9);
    return (code & 0x80u) ? -v : v;
}

static void test_head_mm_gate(void) {
    for (uint32_t c = 0; c < 256u; c++) {
        if ((c & 0x7fu) == 0x7fu) continue;
        const float orig = e4m3fn_ref_value((uint8_t)c);
        const _Float16 h = (_Float16)orig;
        const float rt = (float)h;
        require_ok(memcmp(&orig, &rt, sizeof(float)) == 0, "E4M3FN lossless FP16 round-trip");
    }
    if (!ds4_gpu_core_head_mm_rows_available(HY4_Q8_0, 512u, 512u, 256u)) {
        printf("  v_b NAX head_mm_gate skipped (no MPP tensor units on this device)\n");
        return;
    }
    const uint64_t mark = g_arena.used;
    const uint32_t n_in = 512u, stride = 512u, n_out = 256u;
    const uint32_t nh_cases[] = { 32u, 64u };
    const uint32_t row_cases[] = { 16u, 17u, 32u, 33u, 96u, 97u, 256u };
    for (size_t hi = 0; hi < sizeof(nh_cases) / sizeof(nh_cases[0]); hi++) {
        const uint32_t NH = nh_cases[hi];
        const uint64_t w = hy4_arena_rows(HY4_Q8_0, (uint64_t)NH * n_out, n_in, 0.03f);
        const struct { uint32_t h0, hrun; } slices[] = {
            { 0u, NH },
            { NH / 2u, NH - NH / 2u },
            { NH == 64u ? 22u : 11u, NH == 64u ? 21u : 11u },
        };
        for (size_t ri = 0; ri < sizeof(row_cases) / sizeof(row_cases[0]); ri++) {
            const uint32_t rows = row_cases[ri];
            const uint64_t xn = (uint64_t)rows * NH * stride;
            const uint64_t on = (uint64_t)rows * NH * n_out;
            float *xh = random_f32(xn, -1.5f, 1.5f);
            float *gh = random_f32(on, -4.0f, 4.0f);
            ds4_gpu_tensor *x = upload_f32(xh, xn);
            ds4_gpu_tensor *gate = upload_f32(gh, on);
            ds4_gpu_tensor *full_t = poisoned((on + 16u) * sizeof(float));
            require_ok(ds4_gpu_core_head_mm_rows_tensor(full_t, x, g_arena.base, g_arena.size, w, HY4_Q8_0,
                                                        NH, NH, 0u, n_in, stride, n_out, rows) &&
                       ds4_gpu_hy4_gate_mul_tensor(full_t, gate, NH, n_out, rows),
                       "head_mm + gate_mul full reference");
            float *full_h = download_f32(full_t, on + 16u);
            ds4_gpu_tensor_free(full_t);
            for (size_t si = 0; si < sizeof(slices) / sizeof(slices[0]); si++) {
                const uint32_t h0 = slices[si].h0, hrun = slices[si].hrun;
                ds4_gpu_tensor *un_t = poisoned((on + 16u) * sizeof(float));
                ds4_gpu_tensor *want_t = poisoned((on + 16u) * sizeof(float));
                ds4_gpu_tensor *got_t = poisoned((on + 16u) * sizeof(float));
                require_ok(ds4_gpu_core_head_mm_rows_tensor(un_t, x, g_arena.base, g_arena.size, w, HY4_Q8_0,
                                                            hrun, NH, h0, n_in, stride, n_out, rows),
                           "head_mm slice reference");
                float *un_h = download_f32(un_t, on + 16u);
                float *want = download_f32(want_t, on + 16u);
                for (uint32_t r = 0; r < rows; r++) {
                    memcpy(want + ((uint64_t)r * NH + h0) * n_out,
                           full_h + ((uint64_t)r * NH + h0) * n_out,
                           (size_t)hrun * n_out * sizeof(float));
                }
                require_ok(ds4_gpu_hy4_head_mm_gate_rows_tensor(got_t, x, gate, g_arena.base, g_arena.size, w,
                                                                hrun, NH, h0, n_in, stride, n_out, rows),
                           "head_mm_gate");
                float *got = download_f32(got_t, on + 16u);
                require_ok(memcmp(got, want, (size_t)((on + 16u) * sizeof(float))) == 0,
                           "head_mm_gate 0-ULP bit-exact and untouched NaN guards preserved");
                for (uint32_t r = 0; r < rows; r++) {
                    for (uint32_t h = h0; h < h0 + hrun; h++) {
                        const uint64_t base = ((uint64_t)r * NH + h) * n_out;
                        for (uint32_t c = 0; c < n_out; c++) {
                            const float cpu_want = un_h[base + c] * (1.0f / (1.0f + expf(-gh[base + c])));
                            require_ok(fabsf(got[base + c] - cpu_want) <= 2e-6f,
                                       "head_mm_gate matches CPU IEEE sigmoid within 2e-6");
                        }
                    }
                }
                free(un_h); free(want); free(got);
                ds4_gpu_tensor_free(un_t); ds4_gpu_tensor_free(want_t); ds4_gpu_tensor_free(got_t);
            }
            free(full_h);
            ds4_gpu_tensor *tiny_g = ds4_gpu_tensor_alloc(64u);
            ds4_gpu_tensor *out_ok = ds4_gpu_tensor_alloc(on * sizeof(float));
            require_ok(!ds4_gpu_hy4_head_mm_gate_rows_tensor(out_ok, x, tiny_g, g_arena.base, g_arena.size, w,
                                                             NH, NH, 0u, n_in, stride, n_out, rows) &&
                       !ds4_gpu_hy4_head_mm_gate_rows_tensor(out_ok, x, gate, g_arena.base, g_arena.size, w,
                                                             NH, NH, 1u, n_in, stride, n_out, rows),
                       "head_mm_gate rejects undersized gate and out-of-range head slice");
            ds4_gpu_tensor_free(tiny_g);
            ds4_gpu_tensor_free(out_ok);
            free(xh); free(gh);
            ds4_gpu_tensor_free(x); ds4_gpu_tensor_free(gate);
        }
    }
    {
        enum { BENCH_SLABS = 16, BENCH_ROWS = 512, BENCH_NH = 64 };
        uint64_t slabs[BENCH_SLABS];
        for (int s = 0; s < BENCH_SLABS; s++)
            slabs[s] = hy4_arena_rows(HY4_Q8_0, (uint64_t)BENCH_NH * n_out, n_in, 0.03f);
        const uint64_t xn = (uint64_t)BENCH_ROWS * BENCH_NH * stride;
        const uint64_t on = (uint64_t)BENCH_ROWS * BENCH_NH * n_out;
        float *xh = random_f32(xn, -1.0f, 1.0f), *gh = random_f32(on, -2.0f, 2.0f);
        ds4_gpu_tensor *x = upload_f32(xh, xn), *gate = upload_f32(gh, on);
        ds4_gpu_tensor *out = ds4_gpu_tensor_alloc(on * sizeof(float));
        require_ok(out != NULL, "bench head_mm_gate out");
        double t_warm = now_sec();
        while ((now_sec() - t_warm) < 0.16) {
            require_ok(ds4_gpu_begin_commands(), "warm begin");
            for (int s = 0; s < 4; s++)
                require_ok(ds4_gpu_hy4_head_mm_gate_rows_tensor(out, x, gate, g_arena.base, g_arena.size, slabs[s],
                                                                BENCH_NH, BENCH_NH, 0u, n_in, stride, n_out, BENCH_ROWS),
                           "warm head_mm_gate");
            require_ok(ds4_gpu_end_commands(), "warm end");
        }
        const int reps = 32;
        double t0 = now_sec();
        require_ok(ds4_gpu_begin_commands(), "unfused begin");
        for (int r = 0; r < reps; r++) {
            const uint64_t w = slabs[r % BENCH_SLABS];
            require_ok(ds4_gpu_core_head_mm_rows_tensor(out, x, g_arena.base, g_arena.size, w, HY4_Q8_0,
                                                        BENCH_NH, BENCH_NH, 0u, n_in, stride, n_out, BENCH_ROWS) &&
                       ds4_gpu_hy4_gate_mul_tensor(out, gate, BENCH_NH, n_out, BENCH_ROWS),
                       "unfused bench");
        }
        require_ok(ds4_gpu_end_commands(), "unfused end");
        const double s_unfused = (now_sec() - t0) / reps;

        t0 = now_sec();
        require_ok(ds4_gpu_begin_commands(), "fused begin");
        for (int r = 0; r < reps; r++) {
            const uint64_t w = slabs[r % BENCH_SLABS];
            require_ok(ds4_gpu_hy4_head_mm_gate_rows_tensor(out, x, gate, g_arena.base, g_arena.size, w,
                                                            BENCH_NH, BENCH_NH, 0u, n_in, stride, n_out, BENCH_ROWS),
                       "fused bench");
        }
        require_ok(ds4_gpu_end_commands(), "fused end");
        const double s_fused = (now_sec() - t0) / reps;
        const double flops = 2.0 * (double)BENCH_ROWS * BENCH_NH * n_in * n_out;
        const double logical_bytes = (double)BENCH_NH * n_out * (n_in / 32u) * 34.0 +
                                     (double)(xn + 2ull * on) * sizeof(float);
        printf("  v_b NAX head_mm_gate 64h x %d rows (16 rotating weight slabs > SLC): unfused %.3f ms (%.2f TF) -> "
               "fused %.3f ms (%.2f TF, %.1f GB/s effective, %.2fx)\n",
               BENCH_ROWS, s_unfused * 1e3, flops / (s_unfused * 1e12),
               s_fused * 1e3, flops / (s_fused * 1e12), logical_bytes / (s_fused * 1e9),
               s_unfused / (s_fused > 0.0 ? s_fused : 1.0));
        free(xh); free(gh);
        ds4_gpu_tensor_free(x); ds4_gpu_tensor_free(gate); ds4_gpu_tensor_free(out);
    }
    g_arena.used = mark;
    printf("  v_b NAX head_mm_gate: 0-ULP bit-exact across 32h/64h, TP head slices, and BM=16/32/64 ragged rows\n");
}

static void test_ride(void) {
    const uint32_t ring = 520u, at[4] = { 0u, 519u, 520u, 1301u };
    for (uint32_t s = 0; s < 2u; s++)
        for (uint32_t h = 0; h < 2u; h++)
            for (uint32_t p = 0; p < 4u; p++) ride_case(s != 0, h != 0, at[p], ring);
    printf("  ride: q_b (window) and q_b with the indexer q_b (sparse) carrying the KV fold, and the k_b row dot "
           "carrying q's rope, are the separate dispatches' bits, f32 and half rings of %u rows at positions 0, "
           "519, 520 and 1301\n", ring);
}

static void test_norm_folds(void) {
    const uint32_t E = 3072, HC = 4, KV = 512, R = 64;
    const float eps = 1e-6f;
    const void *map = g_arena.base;
    const uint64_t size = g_arena.size;
    const uint64_t mark = g_arena.used;
    double *d;
    const uint64_t kv_w = muse_arena_f32(&g_arena, KV, &d, 0.25f, 2.0f);
    free(d);
    const uint64_t e_w = muse_arena_f32(&g_arena, E, &d, 0.25f, 2.0f);
    free(d);
    const uint32_t counts[] = { 1, 4, 64, 97, 1024 };
    for (size_t c = 0; c < sizeof(counts) / sizeof(counts[0]); c++) {
        const uint32_t T = counts[c];
        const uint64_t nkv = (uint64_t)T * (KV + R), nl = (uint64_t)T * KV, nr = (uint64_t)T * R;
        const uint64_t ne = (uint64_t)T * E, nhc = (uint64_t)T * HC * E, ns = (uint64_t)T * 2u * HC;
        float *kv = random_f32(nkv, -3.0f, 3.0f);
        float *lat = malloc(nl * sizeof(float)), *rot = malloc(nr * sizeof(float));
        require_ok(lat && rot, "split alloc");
        for (uint32_t t = 0; t < T; t++) {
            memcpy(lat + (uint64_t)t * KV, kv + (uint64_t)t * (KV + R), KV * sizeof(float));
            memcpy(rot + (uint64_t)t * R, kv + (uint64_t)t * (KV + R) + KV, R * sizeof(float));
        }
        ds4_gpu_tensor *gkv = upload_f32(kv, nkv), *glat = upload_f32(lat, nl), *grot = upload_f32(rot, nr);
        ds4_gpu_tensor *flat = poisoned(nl * sizeof(float)), *frot = poisoned(nr * sizeof(float));
        ds4_gpu_tensor *slat = poisoned(nl * sizeof(float));
        require_ok(ds4_gpu_hy4_kv_norm_tensor(flat, frot, gkv, map, size, kv_w, KV, R, T, eps), "KV norm");
        require_ok(ds4_gpu_rms_norm_weight_rows_tensor(slat, glat, map, size, kv_w, KV, T, eps), "KV latent norm");
        require_same(flat, slat, nl, "the KV norm's latent is the split then the core norm's bits");
        require_same(frot, grot, nr, "the KV norm's rotary half is the row's tail");

        float *x = random_f32(nhc, -2.0f, 2.0f), *split = random_f32(ns, 0.0f, 2.0f);
        float *value = random_f32(ne, -6.0f, 6.0f);
        ds4_gpu_tensor *gx = upload_f32(x, nhc), *gsplit = upload_f32(split, ns), *gvalue = upload_f32(value, ne);
        ds4_gpu_tensor *fpre = poisoned(ne * sizeof(float)), *fnorm = poisoned(ne * sizeof(float));
        ds4_gpu_tensor *spre = poisoned(ne * sizeof(float)), *snorm = poisoned(ne * sizeof(float));
        require_ok(ds4_gpu_hy4_hc_read_norm_tensor(fpre, fnorm, gx, gsplit, map, size, e_w, E, HC, T, eps),
                   "hc read and norm");
        require_ok(ds4_gpu_hc_weighted_sum_rows_tensor(spre, E * sizeof(float), gx, gsplit,
                                                       2u * HC * sizeof(float), E, HC, T) &&
                   ds4_gpu_rms_norm_weight_rows_tensor(snorm, spre, map, size, e_w, E, T, eps), "hc read, norm");
        require_same(fpre, spre, ne, "the fused read's streams sum is the core weighted sum's bits");
        require_same(fnorm, snorm, ne, "the fused read's norm is the core norm's bits");

        ds4_gpu_tensor *fhc = upload_f32(x, nhc), *shc = upload_f32(x, nhc);
        ds4_gpu_tensor *fpost = poisoned(ne * sizeof(float)), *spost = poisoned(ne * sizeof(float));
        require_ok(ds4_gpu_hy4_norm_hc_post_tensor(fhc, fpost, gvalue, NULL, gsplit, map, size, e_w, E, HC, T, eps),
                   "norm and hc post");
        require_ok(ds4_gpu_rms_norm_weight_rows_tensor(spost, gvalue, map, size, e_w, E, T, eps) &&
                   ds4_gpu_hy4_hc_post_tensor(shc, spost, gsplit, NULL, NULL, NULL, E, HC, T), "norm, hc post");
        require_same(fpost, spost, ne, "the fused post's norm is the core norm's bits");
        require_same(fhc, shc, nhc, "the fused post's streams are the separate post's bits");
        float *value2 = random_f32(ne, -6.0f, 6.0f);
        ds4_gpu_tensor *gvalue2 = upload_f32(value2, ne), *gsum = poisoned(ne * sizeof(float));
        ds4_gpu_tensor *ahc = upload_f32(x, nhc), *bhc = upload_f32(x, nhc);
        ds4_gpu_tensor *apost = poisoned(ne * sizeof(float)), *bpost = poisoned(ne * sizeof(float));
        require_ok(ds4_gpu_hy4_norm_hc_post_tensor(ahc, apost, gvalue, gvalue2, gsplit, map, size, e_w, E, HC, T, eps),
                   "add, norm and hc post");
        require_ok(ds4_gpu_add_tensor(gsum, gvalue, gvalue2, (uint32_t)ne) &&
                   ds4_gpu_hy4_norm_hc_post_tensor(bhc, bpost, gsum, NULL, gsplit, map, size, e_w, E, HC, T, eps),
                   "add, then norm and hc post");
        require_same(apost, bpost, ne, "the post's shared expert add is the add kernel's bits");
        require_same(ahc, bhc, nhc, "the post with the shared expert add writes the separate add's streams");
        const uint32_t ring = T + 3u, pos0 = 2u * ring - 2u, rope0 = 1000u + T;
        for (uint32_t half = 0; half < 2u; half++) {
            const uint64_t elem = half ? 2u : 4u;
            ds4_gpu_tensor *arl = poisoned((uint64_t)ring * KV * elem), *arr = poisoned((uint64_t)ring * R * elem);
            ds4_gpu_tensor *brl = poisoned((uint64_t)ring * KV * elem), *brr = poisoned((uint64_t)ring * R * elem);
            ds4_gpu_tensor *alat = poisoned(nl * sizeof(float)), *arot = poisoned(nr * sizeof(float));
            ds4_gpu_tensor *blat = poisoned(nl * sizeof(float)), *brot = poisoned(nr * sizeof(float));
            require_ok(ds4_gpu_hy4_kv_fold_tensor(arl, arr, alat, arot, gkv, map, size, kv_w, KV, R, ring, pos0, rope0,
                                                  4096u, 10000.0f, T, eps, half != 0),
                       "KV norm, rope and store");
            require_ok(ds4_gpu_hy4_kv_norm_tensor(blat, brot, gkv, map, size, kv_w, KV, R, T, eps) &&
                       ds4_gpu_rope_tail_tensor(brot, T, 1, R, R, rope0, 4096u, false, 10000.0f, 1.0f, 0.0f, 1.0f,
                                                0.0f, 0.0f) &&
                       ds4_gpu_hy4_kv_store_tensor(brl, brr, blat, brot, KV, R, ring, pos0, T, half != 0),
                       "KV norm, rope, store");
            require_same(alat, blat, nl, "the folded KV latent is the KV norm's bits");
            require_same(arot, brot, nr, "the folded KV rotary values are the core rope's bits");
            require_ring_same(arl, brl, ring, KV, (uint32_t)elem, "the folded latent ring is the store's bits");
            require_ring_same(arr, brr, ring, R, (uint32_t)elem, "the folded rotary ring is the store's bits");
            ds4_gpu_tensor_free(arl); ds4_gpu_tensor_free(arr); ds4_gpu_tensor_free(brl); ds4_gpu_tensor_free(brr);
            ds4_gpu_tensor_free(alat); ds4_gpu_tensor_free(arot); ds4_gpu_tensor_free(blat);
            ds4_gpu_tensor_free(brot);
        }
        printf("  decode folds, %u rows: the post's shared expert add, and the KV norm, rope and store into a "
               "%u-row ring wrapping at %u (f32 and half), are the separate kernels' bits\n", T, ring, pos0 % ring);
        free(value2);
        ds4_gpu_tensor_free(gvalue2); ds4_gpu_tensor_free(gsum); ds4_gpu_tensor_free(ahc);
        ds4_gpu_tensor_free(bhc); ds4_gpu_tensor_free(apost); ds4_gpu_tensor_free(bpost);
        printf("  norm folds, %u rows: KV split and norm, stream read and norm, norm and stream post are the "
               "separate kernels' bits\n", T);
        free(kv); free(lat); free(rot); free(x); free(split); free(value);
        ds4_gpu_tensor_free(gkv); ds4_gpu_tensor_free(glat); ds4_gpu_tensor_free(grot);
        ds4_gpu_tensor_free(flat); ds4_gpu_tensor_free(frot); ds4_gpu_tensor_free(slat);
        ds4_gpu_tensor_free(gx); ds4_gpu_tensor_free(gsplit); ds4_gpu_tensor_free(gvalue);
        ds4_gpu_tensor_free(fpre); ds4_gpu_tensor_free(fnorm); ds4_gpu_tensor_free(spre); ds4_gpu_tensor_free(snorm);
        ds4_gpu_tensor_free(fhc); ds4_gpu_tensor_free(shc); ds4_gpu_tensor_free(fpost); ds4_gpu_tensor_free(spost);
    }
    g_arena.used = mark;
}

static void test_seam_fold(void) {
    const uint32_t E = 3072, HC = 4, n = HC * E, slices = n / 256u;
    const float eps = 1e-6f;
    const void *map = g_arena.base;
    const uint64_t size = g_arena.size;
    const uint64_t mark = g_arena.used;
    double *d;
    const uint64_t e_w = muse_arena_f32(&g_arena, E, &d, 0.25f, 2.0f);
    free(d);
    const uint64_t r_w = muse_arena_f32(&g_arena, E, &d, 0.25f, 2.0f);
    free(d);
    const uint64_t fn_off = muse_arena_f32(&g_arena, 2u * HC * n, &d, -0.05f, 0.05f);
    free(d);
    const uint64_t scale_off = muse_arena_f32(&g_arena, 2, &d, 0.5f, 1.5f);
    free(d);
    const uint64_t base_off = muse_arena_f32(&g_arena, 2u * HC, &d, -1.0f, 1.0f);
    free(d);
    require_ok(ds4_gpu_hy4_norm_hc_post_mix_available(E), "the folded post and mix take the post's thread count");
    const uint32_t counts[] = { 1, 4, 8, 9, 16, 64, 1024 };
    for (size_t c = 0; c < sizeof(counts) / sizeof(counts[0]); c++) {
        const uint32_t T = counts[c];
        const uint64_t ne = (uint64_t)T * E, nhc = (uint64_t)T * n, ns = (uint64_t)T * 2u * HC;
        const uint64_t np = (uint64_t)T * slices * 9u;
        float *x = random_f32(nhc, -2.0f, 2.0f), *split = random_f32(ns, 0.0f, 2.0f);
        float *value = random_f32(ne, -6.0f, 6.0f), *value2 = random_f32(ne, -6.0f, 6.0f);
        ds4_gpu_tensor *gsplit = upload_f32(split, ns), *gvalue = upload_f32(value, ne);
        ds4_gpu_tensor *gvalue2 = upload_f32(value2, ne);
        for (uint32_t add = 0; add < 2u; add++) {
            const ds4_gpu_tensor *second = add ? gvalue2 : NULL;
            ds4_gpu_tensor *ahc = upload_f32(x, nhc), *bhc = upload_f32(x, nhc);
            ds4_gpu_tensor *apost = poisoned(ne * sizeof(float)), *bpost = poisoned(ne * sizeof(float));
            ds4_gpu_tensor *apart = poisoned(np * sizeof(float)), *bpart = poisoned(np * sizeof(float));
            ds4_gpu_tensor *asplit = poisoned(ns * sizeof(float)), *bsplit = poisoned(ns * sizeof(float));
            ds4_gpu_tensor *apre = poisoned(ne * sizeof(float)), *bpre = poisoned(ne * sizeof(float));
            ds4_gpu_tensor *anorm = poisoned(ne * sizeof(float)), *bnorm = poisoned(ne * sizeof(float));
            require_ok(ds4_gpu_hy4_norm_hc_post_mix_tensor(ahc, apost, apart, gvalue, second, gsplit, map, size, e_w,
                                                           fn_off, E, HC, T, eps),
                       "folded post and mix");
            require_ok(ds4_gpu_hy4_norm_hc_post_tensor(bhc, bpost, gvalue, second, gsplit, map, size, e_w, E, HC, T,
                                                       eps),
                       "separate post");
            require_ok(ds4_gpu_hy4_hc_pre_read_tensor(bsplit, bpre, bnorm, bpart, bhc, map, size, fn_off, scale_off,
                                                      base_off, r_w, E, HC, T, eps),
                       "mix, gates and read after the separate post");
            require_ok(ds4_gpu_hy4_hc_read_mixed_tensor(asplit, apre, anorm, apart, ahc, map, size, fn_off, scale_off,
                                                        base_off, r_w, E, HC, T, eps),
                       "gates and read after the folded post");
            require_same(ahc, bhc, nhc, "the folded post's streams are the separate post's bits");
            require_same(apost, bpost, ne, "the folded post's norm is the separate post's bits");
            require_same(apart, bpart, np, "the folded post's mix partials are the separate mix's bits");
            require_same(asplit, bsplit, ns, "the read after the folded post gives the same gates");
            require_same(apre, bpre, ne, "the read after the folded post gives the same streams sum");
            require_same(anorm, bnorm, ne, "the read after the folded post gives the same norm");
            for (uint32_t rep = 0; rep < 2u; rep++) {
                ds4_gpu_tensor *rhc = upload_f32(x, nhc), *rsplit = upload_f32(split, ns);
                ds4_gpu_tensor *rnorm = poisoned(ne * sizeof(float)), *rpart = poisoned(np * sizeof(float));
                ds4_gpu_tensor *rpre = poisoned(ne * sizeof(float));
                bool rode = false;
                if (T >= 2u && T <= 16u && rep == 1u) setenv("DS4_HY4_SEAM_ROWS", "0", 1);
                require_ok(ds4_gpu_hy4_norm_hc_post_mix_read_tensor(rhc, rnorm, rpart, gvalue, second, rsplit, rpre,
                                                                    map, size, e_w, fn_off, scale_off, base_off, r_w,
                                                                    E, HC, T, eps, eps, &rode) &&
                               rode,
                           "the post with the read riding in its last threadgroup");
                if (T >= 2u && T <= 16u && rep == 1u) unsetenv("DS4_HY4_SEAM_ROWS");
                require_same(rhc, ahc, nhc, "the riding post's streams are the folded post's bits");
                require_same(rpart, apart, np, "the riding post's mix partials are the folded post's bits");
                require_same(rsplit, asplit, ns, "the riding read's gates are the separate read's bits");
                require_same(rpre, apre, ne, "the riding read's streams sum is the separate read's bits");
                require_same(rnorm, anorm, ne, "the riding read's norm is the separate read's bits");
                ds4_gpu_tensor_free(rhc); ds4_gpu_tensor_free(rsplit); ds4_gpu_tensor_free(rnorm);
                ds4_gpu_tensor_free(rpart); ds4_gpu_tensor_free(rpre);
            }
            if ((T == 8u || T == 16u) && add == 0u) {
                ds4_gpu_tensor *bhc2 = upload_f32(x, nhc), *bsplit2 = upload_f32(split, ns);
                ds4_gpu_tensor *bnorm2 = poisoned(ne * sizeof(float)), *bpart2 = poisoned(np * sizeof(float));
                ds4_gpu_tensor *bpre2 = poisoned(ne * sizeof(float));
                double us[2] = { 0.0, 0.0 };
                for (int mode = 0; mode < 2; mode++) {
                    if (mode == 0) setenv("DS4_HY4_SEAM_ROWS", "0", 1);
                    else unsetenv("DS4_HY4_SEAM_ROWS");
                    bool rode = false;
                    for (int w = 0; w < 8; w++)
                        require_ok(ds4_gpu_hy4_norm_hc_post_mix_read_tensor(bhc2, bnorm2, bpart2, gvalue, NULL, bsplit2,
                                                                            bpre2, map, size, e_w, fn_off, scale_off,
                                                                            base_off, r_w, E, HC, T, eps, eps, &rode),
                                   "warm seam bench");
                    const double t0 = now_sec();
                    require_ok(ds4_gpu_begin_commands(), "begin seam bench");
                    for (int r = 0; r < 160; r++)
                        require_ok(ds4_gpu_hy4_norm_hc_post_mix_read_tensor(bhc2, bnorm2, bpart2, gvalue, NULL, bsplit2,
                                                                            bpre2, map, size, e_w, fn_off, scale_off,
                                                                            base_off, r_w, E, HC, T, eps, eps, &rode),
                                   "run seam bench");
                    require_ok(ds4_gpu_end_commands(), "end seam bench");
                    us[mode] = (now_sec() - t0) * 1e6 / 160.0;
                }
                unsetenv("DS4_HY4_SEAM_ROWS");
                printf("  seam rows bench (T=%u, 79 seams/step eq): off %.2f us -> on %.2f us (%.2fx, %.2f ms/step saved)\n",
                       T, us[0], us[1], us[0] / (us[1] > 0.0 ? us[1] : 1.0), (us[0] - us[1]) * 79.0 / 1000.0);
                ds4_gpu_tensor_free(bhc2); ds4_gpu_tensor_free(bsplit2); ds4_gpu_tensor_free(bnorm2);
                ds4_gpu_tensor_free(bpart2); ds4_gpu_tensor_free(bpre2);
            }
            ds4_gpu_tensor_free(ahc); ds4_gpu_tensor_free(bhc); ds4_gpu_tensor_free(apost);
            ds4_gpu_tensor_free(bpost); ds4_gpu_tensor_free(apart); ds4_gpu_tensor_free(bpart);
            ds4_gpu_tensor_free(asplit); ds4_gpu_tensor_free(bsplit); ds4_gpu_tensor_free(apre);
            ds4_gpu_tensor_free(bpre); ds4_gpu_tensor_free(anorm); ds4_gpu_tensor_free(bnorm);
        }
        printf("  seam fold, %u rows: the post and the post with the shared expert add, each with the next block's "
               "stream mix over %u slices, are the separate post and mix's bits, and so is the read after them; "
               "the read riding in the post's last threadgroup is the same, twice over the row counters\n",
               T, slices);
        free(x); free(split); free(value); free(value2);
        ds4_gpu_tensor_free(gsplit); ds4_gpu_tensor_free(gvalue); ds4_gpu_tensor_free(gvalue2);
    }
    g_arena.used = mark;
}

static void test_engram_gate(void) {
    const uint32_t E = 3072, HC = 4, ROWS = 5;
    const void *map = g_arena.base;
    const uint64_t size = g_arena.size;
    const uint64_t mark = g_arena.used;
    double *w;
    const uint64_t w_off = muse_arena_f32(&g_arena, (uint64_t)HC * E, &w, -1.0f, 1.0f);
    const uint64_t nx = (uint64_t)ROWS * HC * E, nk = (uint64_t)ROWS * (HC + 1u) * E;
    float *x = malloc(nx * sizeof(float)), *kv = malloc(nk * sizeof(float));
    for (uint64_t i = 0; i < nx; i++) x[i] = muse_frand() * 2.0f - 1.0f;
    for (uint64_t i = 0; i < nk; i++) kv[i] = muse_frand() * 4.0f - 2.0f;
    ds4_gpu_tensor *gx = upload_f32(x, nx), *gkv = upload_f32(kv, nk);
    ds4_gpu_tensor *gate = poisoned((uint64_t)ROWS * HC * sizeof(float));
    require_ok(ds4_gpu_hy4_engram_gate_tensor(gate, gx, gkv, map, size, w_off, E, HC, ROWS), "engram gate");
    float *got = download_f32(gate, (uint64_t)ROWS * HC);
    double worst = 0.0;
    for (uint32_t r = 0; r < ROWS; r++)
        for (uint32_t h = 0; h < HC; h++) {
            const float *xv = x + ((uint64_t)r * HC + h) * E;
            const float *kh = kv + ((uint64_t)r * (HC + 1u) + h) * E;
            double sx = 0.0, sk = 0.0, dot = 0.0;
            for (uint32_t e = 0; e < E; e++) { sx += (double)xv[e] * xv[e]; sk += (double)kh[e] * kh[e]; }
            const double rx = 1.0 / sqrt(sx / E + FLT_EPSILON), rk = 1.0 / sqrt(sk / E + FLT_EPSILON);
            for (uint32_t e = 0; e < E; e++) dot += xv[e] * rx * kh[e] * rk * w[(uint64_t)h * E + e];
            dot /= sqrt((double)E);
            const double mag = sqrt(fmax(fabs(dot), 1e-6));
            const double want = 1.0 / (1.0 + exp(-copysign(mag, dot)));
            const double err = fabs(got[(uint64_t)r * HC + h] - want);
            if (!(err <= worst)) worst = err;
        }
    require_ok(worst < 1e-5, "the Engram gate matches the double reference");
    for (uint32_t r = 0; r < ROWS; r++) {
        ds4_gpu_tensor *x1 = upload_f32(x + (uint64_t)r * HC * E, (uint64_t)HC * E);
        ds4_gpu_tensor *k1 = upload_f32(kv + (uint64_t)r * (HC + 1u) * E, (uint64_t)(HC + 1u) * E);
        ds4_gpu_tensor *g1 = poisoned(HC * sizeof(float));
        require_ok(ds4_gpu_hy4_engram_gate_tensor(g1, x1, k1, map, size, w_off, E, HC, 1), "engram gate row");
        float *one = download_f32(g1, HC);
        require_ok(memcmp(one, got + (uint64_t)r * HC, HC * sizeof(float)) == 0,
                   "a row's Engram gate is the same bits alone and in a batch");
        free(one);
        ds4_gpu_tensor_free(x1); ds4_gpu_tensor_free(k1); ds4_gpu_tensor_free(g1);
    }
    printf("  engram gate: %u rows x %u streams at %u wide within %.1e, each row's bits alone and batched\n",
           ROWS, HC, E, worst);
    free(w); free(x); free(kv); free(got);
    ds4_gpu_tensor_free(gx); ds4_gpu_tensor_free(gkv); ds4_gpu_tensor_free(gate);
    g_arena.used = mark;
}

static void test_engram_delta(void) {
    const uint32_t E = 3072, HC = 4, ROWS = 5;
    const void *map = g_arena.base;
    const uint64_t size = g_arena.size;
    const uint64_t mark = g_arena.used;
    double *gamma, *scale;
    const uint64_t gamma_off = muse_arena_f32(&g_arena, E, &gamma, 0.5f, 1.5f);
    const uint64_t scale_off = muse_arena_f32(&g_arena, (uint64_t)HC * E, &scale, -1.0f, 1.0f);
    const uint64_t nk = (uint64_t)ROWS * (HC + 1u) * E, nh = (uint64_t)ROWS * HC * E;
    float *kv = malloc(nk * sizeof(float)), *hc = malloc(nh * sizeof(float));
    float gate[5 * 4], valid[5] = { 1.0f, 0.0f, 1.0f, 1.0f, 0.0f };
    for (uint64_t i = 0; i < nk; i++) kv[i] = muse_frand() * 4.0f - 2.0f;
    for (uint64_t i = 0; i < nh; i++) hc[i] = muse_frand() * 2.0f - 1.0f;
    for (uint32_t i = 0; i < ROWS * HC; i++) gate[i] = muse_frand();
    ds4_gpu_tensor *gkv = upload_f32(kv, nk), *ggate = upload_f32(gate, ROWS * HC), *gvalid = upload_f32(valid, ROWS);
    ds4_gpu_tensor *ghc = upload_f32(hc, nh);
    require_ok(ds4_gpu_hy4_engram_delta_tensor(ghc, gkv, ggate, gvalid, map, size, gamma_off, scale_off, E, HC, ROWS),
               "engram delta");
    float *got = download_f32(ghc, nh);
    double worst = 0.0, top = 0.0;
    for (uint32_t r = 0; r < ROWS; r++) {
        const float *v = kv + ((uint64_t)r * (HC + 1u) + HC) * E;
        double ss = 0.0;
        for (uint32_t e = 0; e < E; e++) ss += (double)v[e] * v[e];
        const double rms = 1.0 / sqrt(ss / E + FLT_EPSILON);
        for (uint32_t s = 0; s < HC; s++)
            for (uint32_t e = 0; e < E; e++) {
                const uint64_t at = ((uint64_t)r * HC + s) * E + e;
                const double delta = valid[r] > 0.0f
                    ? v[e] * rms * gamma[e] * (gate[r * HC + s] + scale[(uint64_t)s * E + e]) : 0.0;
                if (fabs(delta) > top) top = fabs(delta);
                const double err = fabs((double)got[at] - (hc[at] + delta));
                if (!(err <= worst)) worst = err;
            }
    }
    require_ok(top > 0.0 && worst / top < 1e-6, "the Engram delta matches the double reference");
    for (uint32_t r = 0; r < ROWS; r++) {
        ds4_gpu_tensor *k1 = upload_f32(kv + (uint64_t)r * (HC + 1u) * E, (uint64_t)(HC + 1u) * E);
        ds4_gpu_tensor *g1 = upload_f32(gate + r * HC, HC), *v1 = upload_f32(valid + r, 1);
        ds4_gpu_tensor *h1 = upload_f32(hc + (uint64_t)r * HC * E, (uint64_t)HC * E);
        require_ok(ds4_gpu_hy4_engram_delta_tensor(h1, k1, g1, v1, map, size, gamma_off, scale_off, E, HC, 1),
                   "engram delta row");
        float *one = download_f32(h1, (uint64_t)HC * E);
        require_ok(memcmp(one, got + (uint64_t)r * HC * E, (uint64_t)HC * E * sizeof(float)) == 0,
                   "a row's Engram delta is the same bits alone and in a batch");
        free(one);
        ds4_gpu_tensor_free(k1); ds4_gpu_tensor_free(g1); ds4_gpu_tensor_free(v1); ds4_gpu_tensor_free(h1);
    }
    printf("  engram delta: %u rows x %u streams at %u wide within %.1e of the largest delta, masked rows "
           "unchanged, each row's bits alone and batched\n", ROWS, HC, E, worst / top);
    free(gamma); free(scale); free(kv); free(hc); free(got);
    ds4_gpu_tensor_free(gkv); ds4_gpu_tensor_free(ggate); ds4_gpu_tensor_free(gvalid); ds4_gpu_tensor_free(ghc);
    g_arena.used = mark;
}

static float engram_e4m3fn_ref(uint8_t code) {
    const uint32_t e = (code >> 3) & 15u, m = code & 7u;
    const float v = e ? ldexpf(1.0f + (float)m / 8.0f, (int)e - 7) : ldexpf((float)m / 8.0f, -6);
    return code & 128u ? -v : v;
}

static void engram_fill_finite_table(uint8_t *dst, uint64_t table_rows, uint32_t head_dim) {
    uint32_t code = 0u;
    for (uint64_t r = 0; r < table_rows; r++) {
        for (uint32_t d = 0; d < head_dim; d++) {
            uint8_t b;
            if (code < 256u) {
                while (code < 256u && (code & 0x7fu) == 0x7fu) code++;
                b = code < 256u ? (uint8_t)code++ : 0u;
            } else {
                b = (uint8_t)(muse_rand_u32() & 0xffu);
                if ((b & 0x7fu) == 0x7fu) b ^= 1u;
            }
            dst[r * head_dim + d] = b;
        }
    }
}

static void engram_ref_gather(const uint8_t *table, const uint32_t *ids, uint32_t rows, uint32_t cols,
                              uint32_t head_dim, float *out) {
    for (uint32_t r = 0; r < rows; r++) {
        for (uint32_t c = 0; c < cols; c++) {
            const uint32_t id = ids[(size_t)r * cols + c];
            const uint8_t *src = table + (uint64_t)id * head_dim;
            float *dst = out + ((size_t)r * cols + c) * head_dim;
            for (uint32_t d = 0; d < head_dim; d++) dst[d] = engram_e4m3fn_ref(src[d]);
        }
    }
}

static void test_engram_gather(void) {
    enum { TABLE_ROWS = 512, COLS = 16, HEAD_DIM = 96, MAX_ROWS = 32 };
    const uint64_t table_bytes = (uint64_t)TABLE_ROWS * HEAD_DIM;
    const uint64_t max_slots = (uint64_t)MAX_ROWS * COLS;
    const uint64_t out_cap_elems = (uint64_t)(MAX_ROWS + 1u) * COLS * HEAD_DIM;
    const uint64_t out_cap_bytes = out_cap_elems * sizeof(float);
    const uint64_t mark = g_arena.used;

    uint32_t *ids_h = malloc(max_slots * sizeof(uint32_t));
    float *want = malloc(out_cap_bytes);
    uint8_t *poison_buf = malloc(out_cap_bytes);
    require_ok(ids_h && want && poison_buf, "engram gather host buffers");
    memset(poison_buf, 0xff, out_cap_bytes);

    ds4_gpu_tensor *gids = ds4_gpu_tensor_alloc(max_slots * sizeof(uint32_t));
    ds4_gpu_tensor *gout = poisoned(out_cap_bytes);
    ds4_gpu_tensor *gbad = ds4_gpu_tensor_alloc(sizeof(uint32_t) * 2u);
    require_ok(gids && gout && gbad, "engram gather gpu buffers");

    const uint64_t base_off = muse_arena_alloc(&g_arena, table_bytes + 32768u);
    const uint64_t deltas[] = { 0u, 17u, 32u, 96u, 4096u, 4097u, 16383u, 16416u };
    const uint32_t batch_sizes[] = { 1u, 2u, 4u, 8u, 15u, 16u, 17u, 32u };
    uint32_t cases = 0u;

    for (size_t di = 0; di < sizeof(deltas) / sizeof(deltas[0]); di++) {
        const uint64_t off = base_off + deltas[di];
        uint8_t *table = g_arena.base + off;
        engram_fill_finite_table(table, TABLE_ROWS, HEAD_DIM);
        const size_t n_sizes = di == 0u ? sizeof(batch_sizes) / sizeof(batch_sizes[0]) : 2u;
        for (size_t bi = 0; bi < n_sizes; bi++) {
            const uint32_t rows = di == 0u ? batch_sizes[bi] : (bi == 0u ? 1u : 8u);
            const uint64_t slots = (uint64_t)rows * COLS;
            for (uint64_t s = 0; s < slots; s++) ids_h[s] = muse_rand_u32() % TABLE_ROWS;
            ids_h[0] = 0u;
            if (slots > 1u) ids_h[1] = 1u;
            if (slots > 2u) ids_h[2] = 2u;
            ids_h[slots - 1u] = TABLE_ROWS - 1u;

            engram_ref_gather(table, ids_h, rows, COLS, HEAD_DIM, want);
            const uint32_t dirty_bad = 0xdeadbeefu;
            require_ok(ds4_gpu_tensor_write(gids, 0, ids_h, slots * sizeof(uint32_t)) &&
                       ds4_gpu_tensor_write(gout, 0, poison_buf, out_cap_bytes) &&
                       ds4_gpu_tensor_write(gbad, 0, &dirty_bad, sizeof(dirty_bad)),
                       "engram gather upload");
            require_ok(ds4_gpu_hy4_engram_gather_tensor(gout, gbad, gids, g_arena.base, g_arena.size,
                                                        off, TABLE_ROWS, COLS, HEAD_DIM, rows, true),
                       "engram gather dispatch");
            float *got = download_f32(gout, out_cap_elems);
            uint32_t bad_val = 2u;
            require_ok(ds4_gpu_tensor_read(gbad, 0, &bad_val, sizeof(bad_val)), "engram gather bad read");
            require_ok(bad_val == 0u, "engram gather cleared bad flag for finite rows");
            const size_t active_bytes = (size_t)slots * HEAD_DIM * sizeof(float);
            require_ok(memcmp(got, want, active_bytes) == 0,
                       "engram gather matches CPU E4M3FN bit for bit including -0.0f");
            require_ok(memcmp((const uint8_t *)got + active_bytes, poison_buf, out_cap_bytes - active_bytes) == 0,
                       "engram gather did not overwrite past active rows");
            free(got);
            cases++;
        }
    }

    const uint64_t page = (uint64_t)getpagesize();
    const uint64_t sep_delta = 4192u;
    const uint64_t sep_bytes = ((table_bytes + sep_delta + page - 1u) / page) * page;
    uint8_t *sep_map = mmap(NULL, (size_t)sep_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    require_ok(sep_map != MAP_FAILED, "engram separate mmap");
    memset(sep_map, 0x7f, (size_t)sep_bytes);
    uint8_t *sep_table = sep_map + sep_delta;
    engram_fill_finite_table(sep_table, TABLE_ROWS, HEAD_DIM);
    uint64_t res = 0u, lim = 0u;
    const int kept = ds4_gpu_keep_weight_map_resident(sep_map, sep_bytes, 0u, &res, &lim);
    if (kept != DS4_GPU_KEEP_RESIDENT) {
        require_ok(kept == DS4_GPU_KEEP_NO_SET && ds4_gpu_add_weight_map(sep_map, sep_bytes),
                   "engram separate map registration");
    }

    const uint32_t check_rows = 8u;
    const uint64_t check_slots = (uint64_t)check_rows * COLS;
    for (uint64_t s = 0; s < check_slots; s++) ids_h[s] = (uint32_t)((s * 37u) % TABLE_ROWS);
    ids_h[0] = 0u; ids_h[1] = 1u; ids_h[2] = 2u; ids_h[check_slots - 1u] = TABLE_ROWS - 1u;
    engram_ref_gather(sep_table, ids_h, check_rows, COLS, HEAD_DIM, want);
    require_ok(ds4_gpu_tensor_write(gids, 0, ids_h, check_slots * sizeof(uint32_t)) &&
               ds4_gpu_tensor_write(gout, 0, poison_buf, out_cap_bytes), "engram sep upload");
    require_ok(ds4_gpu_hy4_engram_gather_tensor(gout, gbad, gids, sep_map, sep_bytes,
                                                sep_delta, TABLE_ROWS, COLS, HEAD_DIM, check_rows, true),
               "engram sep gather");
    float *sep_got = download_f32(gout, check_slots * HEAD_DIM);
    uint32_t bad_val = 2u;
    require_ok(ds4_gpu_tensor_read(gbad, 0, &bad_val, sizeof(bad_val)) && bad_val == 0u,
               "engram sep gather bad==0");
    require_ok(memcmp(sep_got, want, (size_t)check_slots * HEAD_DIM * sizeof(float)) == 0,
               "engram sep gather bit-exact");
    free(sep_got);

    const uint32_t oob_ids[] = { TABLE_ROWS, TABLE_ROWS + 1u, UINT32_MAX };
    const uint32_t saved_id = ids_h[5u * COLS + 11u];
    for (size_t k = 0; k < sizeof(oob_ids) / sizeof(oob_ids[0]); k++) {
        ids_h[5u * COLS + 11u] = oob_ids[k];
        require_ok(ds4_gpu_tensor_write(gids, 0, ids_h, check_slots * sizeof(uint32_t)), "engram oob write");
        require_ok(ds4_gpu_hy4_engram_gather_tensor(gout, gbad, gids, sep_map, sep_bytes,
                                                    sep_delta, TABLE_ROWS, COLS, HEAD_DIM, check_rows, true),
                   "engram oob dispatch");
        bad_val = 0u;
        require_ok(ds4_gpu_tensor_read(gbad, 0, &bad_val, sizeof(bad_val)) && bad_val == 1u,
                   "engram oob row flagged");
    }
    ids_h[5u * COLS + 11u] = saved_id;

    const uint32_t victim_row = 123u, victim_col = 77u;
    ids_h[2u * COLS + 7u] = victim_row;
    const uint8_t saved_byte = sep_table[(uint64_t)victim_row * HEAD_DIM + victim_col];
    const uint8_t nan_codes[2] = { 0x7fu, 0xffu };
    require_ok(ds4_gpu_tensor_write(gids, 0, ids_h, check_slots * sizeof(uint32_t)), "engram nan ids");
    for (size_t k = 0; k < 2u; k++) {
        sep_table[(uint64_t)victim_row * HEAD_DIM + victim_col] = nan_codes[k];
        require_ok(ds4_gpu_hy4_engram_gather_tensor(gout, gbad, gids, sep_map, sep_bytes,
                                                    sep_delta, TABLE_ROWS, COLS, HEAD_DIM, check_rows, true),
                   "engram nan dispatch");
        bad_val = 0u;
        require_ok(ds4_gpu_tensor_read(gbad, 0, &bad_val, sizeof(bad_val)) && bad_val == 1u,
                   "engram E4M3 NaN flagged");
    }

    {
        ds4_gpu_tensor *gids_clean = ds4_gpu_tensor_alloc(check_slots * sizeof(uint32_t));
        uint32_t clean_ids[8u * COLS];
        for (uint64_t s = 0; s < check_slots; s++) clean_ids[s] = (uint32_t)(s % 16u);
        require_ok(gids_clean && ds4_gpu_tensor_write(gids_clean, 0, clean_ids, sizeof(clean_ids)),
                   "engram multi clean ids");
        const uint32_t dirty = 0xfeedfaceu;
        require_ok(ds4_gpu_tensor_write(gbad, 0, &dirty, sizeof(dirty)), "engram multi dirty bad");
        require_ok(ds4_gpu_begin_commands() &&
                   ds4_gpu_hy4_engram_gather_tensor(gout, gbad, gids, sep_map, sep_bytes,
                                                    sep_delta, TABLE_ROWS, COLS, HEAD_DIM, check_rows, true) &&
                   ds4_gpu_hy4_engram_gather_tensor(gout, gbad, gids_clean, sep_map, sep_bytes,
                                                    sep_delta, TABLE_ROWS, COLS, HEAD_DIM, check_rows, false) &&
                   ds4_gpu_end_commands(),
                   "engram multi module cb 1");
        bad_val = 0u;
        require_ok(ds4_gpu_tensor_read(gbad, 0, &bad_val, sizeof(bad_val)) && bad_val == 1u,
                   "engram multi module preserved bad from call 0");
        require_ok(ds4_gpu_begin_commands() &&
                   ds4_gpu_hy4_engram_gather_tensor(gout, gbad, gids_clean, sep_map, sep_bytes,
                                                    sep_delta, TABLE_ROWS, COLS, HEAD_DIM, check_rows, true) &&
                   ds4_gpu_hy4_engram_gather_tensor(gout, gbad, gids, sep_map, sep_bytes,
                                                    sep_delta, TABLE_ROWS, COLS, HEAD_DIM, check_rows, false) &&
                   ds4_gpu_end_commands(),
                   "engram multi module cb 2");
        bad_val = 0u;
        require_ok(ds4_gpu_tensor_read(gbad, 0, &bad_val, sizeof(bad_val)) && bad_val == 1u,
                   "engram multi module flagged bad from call 1");
        sep_table[(uint64_t)victim_row * HEAD_DIM + victim_col] = saved_byte;
        require_ok(ds4_gpu_begin_commands() &&
                   ds4_gpu_hy4_engram_gather_tensor(gout, gbad, gids_clean, sep_map, sep_bytes,
                                                    sep_delta, TABLE_ROWS, COLS, HEAD_DIM, check_rows, true) &&
                   ds4_gpu_hy4_engram_gather_tensor(gout, gbad, gids, sep_map, sep_bytes,
                                                    sep_delta, TABLE_ROWS, COLS, HEAD_DIM, check_rows, false) &&
                   ds4_gpu_end_commands(),
                   "engram multi module cb clean");
        bad_val = 2u;
        require_ok(ds4_gpu_tensor_read(gbad, 0, &bad_val, sizeof(bad_val)) && bad_val == 0u,
                   "engram multi module clean after restore");
        ds4_gpu_tensor_free(gids_clean);
    }

    {
        ds4_gpu_tensor *tiny = ds4_gpu_tensor_alloc(4u);
        ds4_gpu_tensor *misaligned = ds4_gpu_tensor_view(gbad, 1u, 4u);
        require_ok(tiny && misaligned, "engram bad arg views");
        require_ok(!ds4_gpu_hy4_engram_gather_tensor(gout, gbad, gids, sep_map, sep_bytes, sep_delta, TABLE_ROWS, COLS, HEAD_DIM, 0u, true) &&
                   !ds4_gpu_hy4_engram_gather_tensor(gout, gbad, gids, sep_map, sep_bytes, sep_delta, TABLE_ROWS, 0u, HEAD_DIM, 1u, true) &&
                   !ds4_gpu_hy4_engram_gather_tensor(gout, gbad, gids, sep_map, sep_bytes, sep_delta, TABLE_ROWS, COLS, 0u, 1u, true) &&
                   !ds4_gpu_hy4_engram_gather_tensor(gout, gbad, gids, sep_map, sep_bytes, sep_delta, 0u, COLS, HEAD_DIM, 1u, true) &&
                   !ds4_gpu_hy4_engram_gather_tensor(gout, gbad, gids, sep_map, sep_bytes, sep_bytes, TABLE_ROWS, COLS, HEAD_DIM, 1u, true) &&
                   !ds4_gpu_hy4_engram_gather_tensor(gout, gbad, gids, sep_map, sep_bytes, sep_bytes - table_bytes + 1u, TABLE_ROWS, COLS, HEAD_DIM, 1u, true) &&
                   !ds4_gpu_hy4_engram_gather_tensor(tiny, gbad, gids, sep_map, sep_bytes, sep_delta, TABLE_ROWS, COLS, HEAD_DIM, 1u, true) &&
                   !ds4_gpu_hy4_engram_gather_tensor(gout, gbad, tiny, sep_map, sep_bytes, sep_delta, TABLE_ROWS, COLS, HEAD_DIM, 1u, true) &&
                   !ds4_gpu_hy4_engram_gather_tensor(gout, misaligned, gids, sep_map, sep_bytes, sep_delta, TABLE_ROWS, COLS, HEAD_DIM, 1u, true),
                   "engram gather rejects invalid dimensions, offsets, sizes and alignment");
        ds4_gpu_tensor_free(misaligned);
        ds4_gpu_tensor_free(tiny);
    }

    printf("  engram gather: %u cases across rows 1..%u and %zu offsets (0..16416 + separate resident map delta=%llu) "
           "match E4M3FN bit for bit (all 254 finite codes incl. -0.0f), OOB/0x7f/0xff/multi-module/bounds OK\n",
           cases, (unsigned)MAX_ROWS, sizeof(deltas) / sizeof(deltas[0]), (unsigned long long)sep_delta);
    free(ids_h); free(want); free(poison_buf);
    ds4_gpu_tensor_free(gids); ds4_gpu_tensor_free(gout); ds4_gpu_tensor_free(gbad);
    g_arena.used = mark;
}

static void test_mrope(void) {
    const uint32_t T = 4, NH = 3, D = 256, R = 64, NOPE = D - R;
    const float base = 1.0e7f;
    const uint32_t pos3[4 * 3] = { 7, 7, 7, 40, 41, 52, 40, 43, 40, 1000, 1000, 1001 };
    float *x_h = malloc((uint64_t)T * NH * D * sizeof(float));
    for (uint64_t i = 0; i < (uint64_t)T * NH * D; i++) x_h[i] = muse_frand() * 2.0f - 1.0f;
    ds4_gpu_tensor *x = upload_f32(x_h, (uint64_t)T * NH * D);
    ds4_gpu_tensor *p = ds4_gpu_tensor_alloc(sizeof(pos3));
    require_ok(p && ds4_gpu_tensor_write(p, 0, pos3, sizeof(pos3)), "positions");
    require_ok(ds4_gpu_hy4_mrope_tensor(x, p, T, NH, D, R, 10, 10, base), "interleaved mrope");
    float *got = download_f32(x, (uint64_t)T * NH * D);
    double worst = 0.0;
    for (uint32_t t = 0; t < T; t++) {
        for (uint32_t h = 0; h < NH; h++) {
            const float *src = x_h + ((uint64_t)t * NH + h) * D;
            const float *out = got + ((uint64_t)t * NH + h) * D;
            require_ok(memcmp(src, out, (uint64_t)NOPE * sizeof(float)) == 0, "the head's front is not rotated");
            for (uint32_t i = 0; i < R / 2u; i++) {
                const uint32_t plane = (i % 3u == 1u && i < 30u) ? 1u : (i % 3u == 2u && i < 30u) ? 2u : 0u;
                const double theta = (double)pos3[t * 3u + plane] * pow((double)base, -2.0 * i / R);
                const double a = src[NOPE + 2u * i], b = src[NOPE + 2u * i + 1u];
                const double want0 = a * cos(theta) - b * sin(theta), want1 = a * sin(theta) + b * cos(theta);
                worst = fmax(worst, fabs(want0 - out[NOPE + 2u * i]));
                worst = fmax(worst, fabs(want1 - out[NOPE + 2u * i + 1u]));
            }
        }
    }
    require_ok(worst < 2e-3, "each pair turns by its own plane's position");
    printf("  interleaved mrope: %u rows of %u heads, worst %.2e\n", T, NH, worst);
    free(x_h); free(got);
    ds4_gpu_tensor_free(x); ds4_gpu_tensor_free(p);
}

static void test_head_rows(void) {
    enum { E = 3072, V = 120832, ROWS = 7 };
    const uint64_t mark = g_arena.used;
    const uint64_t off = muse_arena_alloc(&g_arena, (uint64_t)E * V * sizeof(uint16_t));
    uint16_t *w = (uint16_t *)(g_arena.base + off);
    for (uint64_t i = 0; i < (uint64_t)E * V; i++) w[i] = (uint16_t)(muse_rand_u32() & 0x3fffu) | 0x3c00u;
    float *x_h = malloc((uint64_t)ROWS * E * sizeof(float));
    for (uint64_t i = 0; i < (uint64_t)ROWS * E; i++) x_h[i] = muse_frand();
    ds4_gpu_tensor *x = upload_f32(x_h, (uint64_t)ROWS * E);
    float *one = malloc((uint64_t)ROWS * V * sizeof(float));
    for (uint32_t r = 0; r < ROWS; r++) {
        ds4_gpu_tensor *alone = poisoned((uint64_t)V * sizeof(float));
        ds4_gpu_tensor *xr = ds4_gpu_tensor_view(x, (uint64_t)r * E * sizeof(float), (uint64_t)E * sizeof(float));
        require_ok(xr && ds4_gpu_core_matmul_bf16_decode_rows_tensor(alone, g_arena.base, g_arena.size, off, E, V,
                                                                     xr, 1),
                   "one-row head");
        ds4_gpu_tensor_free(xr);
        float *got = download_f32(alone, V);
        ds4_gpu_tensor_free(alone);
        for (uint32_t i = 0; i < V; i++) require_ok(isfinite(got[i]), "the one-row head writes every logit");
        memcpy(one + (uint64_t)r * V, got, (uint64_t)V * sizeof(float));
        free(got);
    }
    for (uint32_t n = 2; n <= ROWS; n++) {
        ds4_gpu_tensor *rows = poisoned((uint64_t)ROWS * V * sizeof(float) + sizeof(float));
        require_ok(ds4_gpu_core_matmul_bf16(rows, g_arena.base, g_arena.size, off, E, V, x, n), "verify-row head");
        float *got = download_f32(rows, (uint64_t)ROWS * V + 1u);
        for (uint64_t i = (uint64_t)n * V; i <= (uint64_t)ROWS * V; i++) {
            uint32_t word;
            memcpy(&word, got + i, sizeof(word));
            require_ok(word == 0xffffffffu, "the verify-row head writes nothing past its rows");
        }
        require_ok(memcmp(got, one, (uint64_t)n * V * sizeof(float)) == 0,
                   "each verify row of the head carries one-row decode's bits");
        free(got);
        ds4_gpu_tensor_free(rows);
    }
    printf("  head rows: %u x %u BF16, 2..%u rows in one read give each row one-row decode's bits\n", E, V, ROWS);
    free(x_h); free(one);
    ds4_gpu_tensor_free(x);
    g_arena.used = mark;
}

static void test_rope_tail_batch(void) {
    const struct { uint32_t rows, heads, dim, rot; float base; } cases[] = {
        { 1u, 64u, 256u, 64u, 1.0e4f },
        { 2u, 64u, 256u, 64u, 1.0e4f },
        { 4u, 32u, 256u, 64u, 1.0e7f },
        { 8u, 64u, 256u, 64u, 1.0e4f },
        { 16u, 16u, 128u, 64u, 1.0e7f },
        { 7u, 5u, 128u, 32u, 1.0e6f },
        { 5u, 3u, 256u, 128u, 1.0e5f },
        { 3u, 1u, 64u, 64u, 1.0e4f },
    };
    const uint32_t pos_table[16] = {
        0u, 1u, 7u, 63u, 511u, 512u, 2047u, 4096u, 8193u, 32769u, 17u, 1024u, 99u, 4095u, 131071u, 2u,
    };
    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ci++) {
        const uint32_t R = cases[ci].rows, H = cases[ci].heads, D = cases[ci].dim, ROT = cases[ci].rot;
        const float base = cases[ci].base;
        const uint64_t row_elems = (uint64_t)H * D;
        const uint64_t total_elems = (uint64_t)R * row_elems;
        float *src = random_f32(total_elems, -2.5f, 2.5f);
        ds4_gpu_tensor *bat = upload_f32(src, total_elems);
        ds4_gpu_tensor *ref = upload_f32(src, total_elems);
        require_ok(ds4_gpu_hy4_rope_tail_batch_tensor(bat, pos_table, R, H, D, ROT, 4096u, base),
                   "batch tail RoPE dispatch");
        for (uint32_t r = 0; r < R; r++) {
            ds4_gpu_tensor *rv = ds4_gpu_tensor_view(ref, (uint64_t)r * row_elems * sizeof(float),
                                                     row_elems * sizeof(float));
            require_ok(rv && ds4_gpu_rope_tail_tensor(rv, 1u, H, D, ROT, pos_table[r], 4096u, false,
                                                      base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f),
                       "reference single-row tail RoPE");
            ds4_gpu_tensor_free(rv);
        }
        float *got_h = download_f32(bat, total_elems);
        float *want_h = download_f32(ref, total_elems);
        require_ok(memcmp(got_h, want_h, total_elems * sizeof(float)) == 0,
                   "batch tail RoPE matches per-row tail RoPE bit for bit");
        for (uint32_t r = 0; r < R; r++) {
            for (uint32_t h = 0; h < H; h++) {
                const uint64_t off = ((uint64_t)r * H + h) * D;
                if (D > ROT)
                    require_ok(memcmp(got_h + off, src + off, (size_t)(D - ROT) * sizeof(float)) == 0,
                               "batch tail RoPE preserves nope prefix bit for bit");
            }
        }
        free(src); free(got_h); free(want_h);
        ds4_gpu_tensor_free(bat); ds4_gpu_tensor_free(ref);
    }
    ds4_gpu_tensor *tiny = ds4_gpu_tensor_alloc(64u * sizeof(float));
    require_ok(tiny != NULL, "tiny RoPE tensor");
    require_ok(!ds4_gpu_hy4_rope_tail_batch_tensor(NULL, pos_table, 2u, 1u, 64u, 64u, 4096u, 1.0e4f),
               "batch tail RoPE rejects NULL tensor");
    require_ok(!ds4_gpu_hy4_rope_tail_batch_tensor(tiny, NULL, 1u, 1u, 64u, 64u, 4096u, 1.0e4f),
               "batch tail RoPE rejects NULL positions");
    require_ok(!ds4_gpu_hy4_rope_tail_batch_tensor(tiny, pos_table, 0u, 1u, 64u, 64u, 4096u, 1.0e4f),
               "batch tail RoPE rejects zero rows");
    require_ok(!ds4_gpu_hy4_rope_tail_batch_tensor(tiny, pos_table, 1025u, 1u, 64u, 64u, 4096u, 1.0e4f),
               "batch tail RoPE rejects >1024 rows");
    require_ok(!ds4_gpu_hy4_rope_tail_batch_tensor(tiny, pos_table, 1u, 1u, 64u, 63u, 4096u, 1.0e4f),
               "batch tail RoPE rejects odd n_rot");
    require_ok(!ds4_gpu_hy4_rope_tail_batch_tensor(tiny, pos_table, 2u, 1u, 64u, 64u, 4096u, 1.0e4f),
               "batch tail RoPE rejects undersized tensor");
    require_ok(!ds4_gpu_hy4_rope_tail_batch_tensor(tiny, pos_table, 1u, 1u, 64u, 64u, 4096u, 0.0f),
               "batch tail RoPE rejects non-positive base");
    ds4_gpu_tensor_free(tiny);
    printf("  batch tail RoPE: %zu shapes (1..16 rows, heterogeneous positions, SWA/sparse/indexer/odd heads) match "
           "per-row tail RoPE bit for bit and reject invalid arguments\n",
           sizeof(cases) / sizeof(cases[0]));
}

static void test_attn_batch_kernels(void) {
    const uint64_t mark = g_arena.used;
    const uint32_t KV = 512u, ROT = 64u, IDXW = 128u, RATIO = 4u, IH = 16u, KEY = 256u, WIN = 512u, SEL_STRIDE = 2052u;
    const uint32_t counts[] = { 1u, 2u, 4u, 8u, 16u, 65u };
    double *wd = NULL;
    const uint64_t kv_norm = muse_arena_f32(&g_arena, KV, &wd, 0.5f, 1.5f); free(wd);
    const uint64_t ape_off = muse_arena_f32(&g_arena, RATIO * IDXW, &wd, -0.5f, 0.5f); free(wd);
    const uint64_t pool_norm = muse_arena_f32(&g_arena, IDXW, &wd, 0.5f, 1.5f); free(wd);
    const uint64_t sinks64 = muse_arena_f32(&g_arena, 64u, &wd, -1.0f, 3.0f); free(wd);

    for (size_t ci = 0; ci < sizeof(counts) / sizeof(counts[0]); ci++) {
        const uint32_t R = counts[ci];
        for (int half = 0; half < 2; half++) {
            const uint64_t elem = half ? sizeof(uint16_t) : sizeof(float);
            float *kv_h = random_f32((uint64_t)R * (KV + ROT), -1.5f, 1.5f);
            ds4_gpu_tensor *gkv = upload_f32(kv_h, (uint64_t)R * (KV + ROT));
            ds4_gpu_tensor *blat = poisoned((uint64_t)R * KV * sizeof(float));
            ds4_gpu_tensor *brot = poisoned((uint64_t)R * ROT * sizeof(float));
            ds4_gpu_tensor *rlat = poisoned((uint64_t)R * KV * sizeof(float));
            ds4_gpu_tensor *rrot = poisoned((uint64_t)R * ROT * sizeof(float));
            ds4_gpu_hy4_kv_fold_row *bdesc = calloc(R, sizeof(*bdesc));
            ds4_gpu_tensor **ref_rl = calloc(R, sizeof(*ref_rl));
            ds4_gpu_tensor **ref_rr = calloc(R, sizeof(*ref_rr));
            require_ok(bdesc && ref_rl && ref_rr, "kv_fold_batch alloc");
            for (uint32_t r = 0; r < R; r++) {
                const uint32_t ring = (r % 3u) == 0u ? 128u : (r % 3u) == 1u ? 512u : 640u;
                const uint32_t pos = (r * 97u + 3u) % 4000u;
                const uint32_t rpos = pos + (r & 1u ? 13u : 0u);
                bdesc[r].ring = ring;
                bdesc[r].pos0 = pos;
                bdesc[r].rope_pos0 = rpos;
                bdesc[r].ring_latent = poisoned((uint64_t)ring * KV * elem);
                bdesc[r].ring_rot = poisoned((uint64_t)ring * ROT * elem);
                ref_rl[r] = poisoned((uint64_t)ring * KV * elem);
                ref_rr[r] = poisoned((uint64_t)ring * ROT * elem);
            }
            require_ok(ds4_gpu_hy4_kv_fold_batch_tensor(bdesc, blat, brot, gkv, g_arena.base, g_arena.size, kv_norm,
                                                        KV, ROT, 65536u, 1.0e4f, R, 1e-6f, half != 0),
                       "kv_fold_batch dispatch");
            for (uint32_t r = 0; r < R; r++) {
                ds4_gpu_tensor *kvv = ds4_gpu_tensor_view(gkv, (uint64_t)r * (KV + ROT) * sizeof(float),
                                                          (uint64_t)(KV + ROT) * sizeof(float));
                ds4_gpu_tensor *lv = ds4_gpu_tensor_view(rlat, (uint64_t)r * KV * sizeof(float),
                                                         (uint64_t)KV * sizeof(float));
                ds4_gpu_tensor *rv = ds4_gpu_tensor_view(rrot, (uint64_t)r * ROT * sizeof(float),
                                                         (uint64_t)ROT * sizeof(float));
                require_ok(kvv && lv && rv &&
                           ds4_gpu_hy4_kv_fold_tensor(ref_rl[r], ref_rr[r], lv, rv, kvv, g_arena.base, g_arena.size,
                                                      kv_norm, KV, ROT, bdesc[r].ring, bdesc[r].pos0,
                                                      bdesc[r].rope_pos0, 65536u, 1.0e4f, 1u, 1e-6f, half != 0),
                           "kv_fold ref");
                ds4_gpu_tensor_free(kvv); ds4_gpu_tensor_free(lv); ds4_gpu_tensor_free(rv);
            }
            float *gl = download_f32(blat, (uint64_t)R * KV), *wl = download_f32(rlat, (uint64_t)R * KV);
            float *gr = download_f32(brot, (uint64_t)R * ROT), *wr = download_f32(rrot, (uint64_t)R * ROT);
            require_ok(memcmp(gl, wl, (uint64_t)R * KV * sizeof(float)) == 0 &&
                       memcmp(gr, wr, (uint64_t)R * ROT * sizeof(float)) == 0,
                       "kv_fold_batch latent/rot bit-exact");
            free(gl); free(wl); free(gr); free(wr);
            for (uint32_t r = 0; r < R; r++) {
                const uint64_t lb = (uint64_t)bdesc[r].ring * KV * elem;
                const uint64_t rb = (uint64_t)bdesc[r].ring * ROT * elem;
                uint8_t *a = malloc(lb), *b = malloc(lb);
                require_ok(a && b && ds4_gpu_tensor_read(bdesc[r].ring_latent, 0, a, lb) &&
                           ds4_gpu_tensor_read(ref_rl[r], 0, b, lb) && memcmp(a, b, lb) == 0,
                           "kv_fold_batch ring_latent bit-exact");
                free(a); free(b);
                a = malloc(rb); b = malloc(rb);
                require_ok(a && b && ds4_gpu_tensor_read(bdesc[r].ring_rot, 0, a, rb) &&
                           ds4_gpu_tensor_read(ref_rr[r], 0, b, rb) && memcmp(a, b, rb) == 0,
                           "kv_fold_batch ring_rot bit-exact");
                free(a); free(b);
                ds4_gpu_tensor_free(bdesc[r].ring_latent); ds4_gpu_tensor_free(bdesc[r].ring_rot);
                ds4_gpu_tensor_free(ref_rl[r]); ds4_gpu_tensor_free(ref_rr[r]);
            }
            free(bdesc); free(ref_rl); free(ref_rr); free(kv_h);
            ds4_gpu_tensor_free(gkv); ds4_gpu_tensor_free(blat); ds4_gpu_tensor_free(brot);
            ds4_gpu_tensor_free(rlat); ds4_gpu_tensor_free(rrot);
        }

        {
            float *vh = random_f32((uint64_t)R * IDXW, -1.0f, 1.0f);
            float *gh = random_f32((uint64_t)R * IDXW, -1.0f, 1.0f);
            uint32_t *p3h = calloc((size_t)R * 3u, sizeof(uint32_t));
            require_ok(p3h != NULL, "pool_step pos3 alloc");
            for (uint32_t r = 0; r < R; r++) {
                p3h[3u * r] = 10u + r * 3u;
                p3h[3u * r + 1u] = 2u + (r % 5u);
                p3h[3u * r + 2u] = 4u + (r % 7u);
            }
            ds4_gpu_tensor *gv = upload_f32(vh, (uint64_t)R * IDXW);
            ds4_gpu_tensor *gg = upload_f32(gh, (uint64_t)R * IDXW);
            ds4_gpu_tensor *gp3 = ds4_gpu_tensor_alloc((uint64_t)R * 3u * sizeof(uint32_t));
            require_ok(gp3 && ds4_gpu_tensor_write(gp3, 0, p3h, (uint64_t)R * 3u * sizeof(uint32_t)), "pos3 upload");
            ds4_gpu_hy4_pool_step_row *pdesc = calloc(R, sizeof(*pdesc));
            ds4_gpu_tensor **rpool = calloc(R, sizeof(*rpool));
            ds4_gpu_tensor **rcarry = calloc(R, sizeof(*rcarry));
            require_ok(pdesc && rpool && rcarry, "pool_step desc alloc");
            const uint32_t pools_cap = 32u;
            const uint64_t pool_bytes = (uint64_t)pools_cap * IDXW * sizeof(float);
            const uint64_t carry_bytes = (uint64_t)RATIO * 2u * IDXW * sizeof(float);
            for (uint32_t r = 0; r < R; r++) {
                const uint32_t pos = ((r * 5u) % 28u) * RATIO + (r % RATIO);
                const uint32_t fp = pos / RATIO;
                const uint32_t nn = (pos + 1u) / RATIO - fp;
                float *init_p = random_f32((uint64_t)pools_cap * IDXW, -0.5f, 0.5f);
                float *init_c = random_f32((uint64_t)RATIO * 2u * IDXW, -0.5f, 0.5f);
                pdesc[r].pool = upload_f32(init_p, (uint64_t)pools_cap * IDXW);
                pdesc[r].carry = upload_f32(init_c, (uint64_t)RATIO * 2u * IDXW);
                rpool[r] = upload_f32(init_p, (uint64_t)pools_cap * IDXW);
                rcarry[r] = upload_f32(init_c, (uint64_t)RATIO * 2u * IDXW);
                pdesc[r].pos0 = pos;
                pdesc[r].first_pool = fp;
                pdesc[r].n_new = nn;
                pdesc[r].positioned = (r & 1u) != 0u;
                free(init_p); free(init_c);
            }
            require_ok(ds4_gpu_hy4_pool_step_batch_tensor(pdesc, gv, gg, g_arena.base, g_arena.size, ape_off,
                                                          pool_norm, 1e-5f, 1.0e7f, IDXW, ROT, RATIO, gp3, 10u, 11u, R),
                       "pool_step_batch dispatch");
            for (uint32_t r = 0; r < R; r++) {
                ds4_gpu_tensor *vv = ds4_gpu_tensor_view(gv, (uint64_t)r * IDXW * sizeof(float),
                                                         (uint64_t)IDXW * sizeof(float));
                ds4_gpu_tensor *gv_r = ds4_gpu_tensor_view(gg, (uint64_t)r * IDXW * sizeof(float),
                                                           (uint64_t)IDXW * sizeof(float));
                ds4_gpu_tensor *pv = ds4_gpu_tensor_view(gp3, (uint64_t)r * 3u * sizeof(uint32_t),
                                                         3u * sizeof(uint32_t));
                require_ok(vv && gv_r && pv &&
                           ds4_gpu_hy4_pool_write_tensor(rpool[r], vv, gv_r, rcarry[r], g_arena.base, g_arena.size,
                                                         ape_off, IDXW, pdesc[r].pos0, 1u, RATIO,
                                                         pdesc[r].first_pool, pdesc[r].n_new) &&
                           ds4_gpu_hy4_pool_carry_tensor(rcarry[r], vv, gv_r, IDXW, pdesc[r].pos0, 1u, RATIO) &&
                           (!pdesc[r].n_new ||
                            ds4_gpu_hy4_pool_norm_rope_tensor(rpool[r], g_arena.base, g_arena.size, pool_norm, 1e-5f,
                                                              1.0e7f, IDXW, ROT, pdesc[r].first_pool, pdesc[r].n_new,
                                                              RATIO, pdesc[r].positioned ? pv : NULL, 10u, 11u)),
                           "pool_step ref");
                ds4_gpu_tensor_free(vv); ds4_gpu_tensor_free(gv_r); ds4_gpu_tensor_free(pv);
                uint8_t *a = malloc(pool_bytes), *b = malloc(pool_bytes);
                require_ok(a && b && ds4_gpu_tensor_read(pdesc[r].pool, 0, a, pool_bytes) &&
                           ds4_gpu_tensor_read(rpool[r], 0, b, pool_bytes) && memcmp(a, b, pool_bytes) == 0,
                           "pool_step_batch pool bit-exact");
                free(a); free(b);
                a = malloc(carry_bytes); b = malloc(carry_bytes);
                require_ok(a && b && ds4_gpu_tensor_read(pdesc[r].carry, 0, a, carry_bytes) &&
                           ds4_gpu_tensor_read(rcarry[r], 0, b, carry_bytes) && memcmp(a, b, carry_bytes) == 0,
                           "pool_step_batch carry bit-exact");
                free(a); free(b);
                ds4_gpu_tensor_free(pdesc[r].pool); ds4_gpu_tensor_free(pdesc[r].carry);
                ds4_gpu_tensor_free(rpool[r]); ds4_gpu_tensor_free(rcarry[r]);
            }
            free(pdesc); free(rpool); free(rcarry); free(vh); free(gh); free(p3h);
            ds4_gpu_tensor_free(gv); ds4_gpu_tensor_free(gg); ds4_gpu_tensor_free(gp3);
        }

        if (ds4_gpu_hy4_select_score_nax_available() && ds4_gpu_hy4_attention_nax_batch_available()) {
            const uint32_t stride = 600u;
            float *iq_h = random_f32((uint64_t)R * IH * IDXW, -1.0f, 1.0f);
            float *iw_h = random_f32((uint64_t)R * IH, -0.5f, 0.5f);
            ds4_gpu_tensor *giq = upload_f32(iq_h, (uint64_t)R * IH * IDXW);
            ds4_gpu_tensor *giw = upload_f32(iw_h, (uint64_t)R * IH);
            ds4_gpu_tensor *bsc = poisoned((uint64_t)R * stride * sizeof(float));
            ds4_gpu_tensor *bsel = poisoned((uint64_t)R * SEL_STRIDE * sizeof(uint32_t));
            ds4_gpu_hy4_select_row *sdesc = calloc(R, sizeof(*sdesc));
            ds4_gpu_hy4_topk_row *tdesc = calloc(R, sizeof(*tdesc));
            ds4_gpu_tensor **pools = calloc(R, sizeof(*pools));
            require_ok(sdesc && tdesc && pools, "select/topk batch alloc");
            for (uint32_t r = 0; r < R; r++) {
                const uint32_t n_comp = (r & 1u) ? 550u : 128u;
                const uint32_t n_top = (r & 1u) ? 512u : 32u;
                const uint32_t pos = (r & 1u) ? (1200u + (r * 19u) % 900u) : (20u + (r * 13u) % 450u);
                float *ph = random_f32((uint64_t)n_comp * IDXW, -1.0f, 1.0f);
                pools[r] = upload_f32(ph, (uint64_t)n_comp * IDXW);
                free(ph);
                sdesc[r] = (ds4_gpu_hy4_select_row){ pools[r], n_comp, pos };
                tdesc[r] = (ds4_gpu_hy4_topk_row){ n_comp, n_top, pos };
            }
            require_ok(ds4_gpu_hy4_select_score_batch_tensor(bsc, stride, giq, sdesc, giw, IH, IDXW, RATIO, R),
                       "select_score_batch dispatch");
            require_ok(ds4_gpu_hy4_topk_expand_batch_tensor(bsel, SEL_STRIDE, bsc, stride, tdesc, RATIO, R),
                       "topk_expand_batch dispatch");
            for (uint32_t r = 0; r < R; r++) {
                const uint32_t nc = sdesc[r].n_pool, nt = tdesc[r].n_top, pos = tdesc[r].pos0;
                const uint32_t sw = nt * RATIO + RATIO;
                ds4_gpu_tensor *qv = ds4_gpu_tensor_view(giq, (uint64_t)r * IH * IDXW * sizeof(float),
                                                         (uint64_t)IH * IDXW * sizeof(float));
                ds4_gpu_tensor *wv = ds4_gpu_tensor_view(giw, (uint64_t)r * IH * sizeof(float),
                                                         (uint64_t)IH * sizeof(float));
                ds4_gpu_tensor *rsc = poisoned((uint64_t)nc * sizeof(float));
                ds4_gpu_tensor *rsel = poisoned((uint64_t)sw * sizeof(uint32_t));
                require_ok(qv && wv &&
                           ds4_gpu_hy4_select_score_tensor(rsc, qv, pools[r], wv, IH, IDXW, nc, pos, 1u, RATIO, true) &&
                           ds4_gpu_hy4_topk_expand_tensor(rsel, rsc, nt, nc, pos, 1u, RATIO),
                           "select/topk ref");
                float *gs = malloc(nc * sizeof(float)), *ws = malloc(nc * sizeof(float));
                uint32_t *gk = malloc(sw * sizeof(uint32_t)), *wk = malloc(sw * sizeof(uint32_t));
                require_ok(gs && ws && gk && wk &&
                           ds4_gpu_tensor_read(bsc, (uint64_t)r * stride * sizeof(float), gs, nc * sizeof(float)) &&
                           ds4_gpu_tensor_read(rsc, 0, ws, nc * sizeof(float)) &&
                           memcmp(gs, ws, nc * sizeof(float)) == 0 &&
                           ds4_gpu_tensor_read(bsel, (uint64_t)r * SEL_STRIDE * sizeof(uint32_t), gk, sw * sizeof(uint32_t)) &&
                           ds4_gpu_tensor_read(rsel, 0, wk, sw * sizeof(uint32_t)) &&
                           memcmp(gk, wk, sw * sizeof(uint32_t)) == 0,
                           "select_score_batch + topk_expand_batch bit-exact");
                free(gs); free(ws); free(gk); free(wk);
                ds4_gpu_tensor_free(qv); ds4_gpu_tensor_free(wv); ds4_gpu_tensor_free(rsc); ds4_gpu_tensor_free(rsel);
                ds4_gpu_tensor_free(pools[r]);
            }
            free(sdesc); free(tdesc); free(pools); free(iq_h); free(iw_h);
            ds4_gpu_tensor_free(giq); ds4_gpu_tensor_free(giw); ds4_gpu_tensor_free(bsc); ds4_gpu_tensor_free(bsel);

            for (int sparse = 0; sparse < 2; sparse++) {
                const uint32_t NH = sparse ? 32u : 64u;
                const uint32_t head_cases[][2] = { { 0u, NH }, { NH / 3u, NH / 3u } };
                const size_t n_hc = R <= 16u ? 2u : 1u;
                float *qa_h = random_f32((uint64_t)R * NH * KV, -1.5f, 1.5f);
                float *qr_h = random_f32((uint64_t)R * NH * ROT, -1.5f, 1.5f);
                ds4_gpu_tensor *gqa = upload_f32(qa_h, (uint64_t)R * NH * KV);
                ds4_gpu_tensor *gq = upload_q_rot(qr_h, (uint64_t)R * NH, KEY, ROT);
                uint32_t *sel_h = calloc((size_t)R * SEL_STRIDE, sizeof(uint32_t));
                ds4_gpu_hy4_attn_row *adesc = calloc(R, sizeof(*adesc));
                ds4_gpu_tensor **rls = calloc(R, sizeof(*rls));
                ds4_gpu_tensor **rrs = calloc(R, sizeof(*rrs));
                require_ok(sel_h && adesc && rls && rrs, "attn_batch alloc");
                for (uint32_t r = 0; r < R; r++) {
                    const uint32_t ring = (r & 1u) ? 512u : 256u;
                    const uint32_t pos = (r % 5u == 0u) ? (r * 7u) : (200u + (r * 53u) % 2400u);
                    const uint32_t tk = sparse ? ((r & 1u) ? 2052u : 132u) : 0u;
                    float *lh = random_f32((uint64_t)ring * KV, -1.0f, 1.0f);
                    float *rh = random_f32((uint64_t)ring * ROT, -1.0f, 1.0f);
                    rls[r] = upload_ring(lh, (uint64_t)ring * KV, true);
                    rrs[r] = upload_ring(rh, (uint64_t)ring * ROT, true);
                    free(lh); free(rh);
                    adesc[r] = (ds4_gpu_hy4_attn_row){ rls[r], rrs[r], ring, pos, tk };
                    for (uint32_t i = 0; i < tk; i++)
                        sel_h[(size_t)r * SEL_STRIDE + i] = (i % 9u == 0u) ? (pos + 5u) : ((i * 31u + r * 7u) % (pos + 1u));
                }
                ds4_gpu_tensor *gsel = ds4_gpu_tensor_alloc((uint64_t)R * SEL_STRIDE * sizeof(uint32_t));
                require_ok(gsel && ds4_gpu_tensor_write(gsel, 0, sel_h, (uint64_t)R * SEL_STRIDE * sizeof(uint32_t)),
                           "attn_batch sel upload");
                for (size_t hi = 0; hi < n_hc; hi++) {
                    const uint32_t h0 = head_cases[hi][0], hrun = head_cases[hi][1];
                    ds4_gpu_tensor *bout = poisoned((uint64_t)R * NH * KV * sizeof(float));
                    ds4_gpu_tensor *rout = poisoned((uint64_t)R * NH * KV * sizeof(float));
                    for (uint32_t r = 0; r < R; r++) {
                        ds4_gpu_tensor *qav = ds4_gpu_tensor_view(gqa, (uint64_t)r * NH * KV * sizeof(float),
                                                                  (uint64_t)NH * KV * sizeof(float));
                        ds4_gpu_tensor *qv = ds4_gpu_tensor_view(gq, (uint64_t)r * NH * KEY * sizeof(float),
                                                                 (uint64_t)NH * KEY * sizeof(float));
                        ds4_gpu_tensor *ov = ds4_gpu_tensor_view(rout, (uint64_t)r * NH * KV * sizeof(float),
                                                                 (uint64_t)NH * KV * sizeof(float));
                        ds4_gpu_tensor *sv = sparse ? ds4_gpu_tensor_view(gsel, (uint64_t)r * SEL_STRIDE * sizeof(uint32_t),
                                                                          (uint64_t)adesc[r].top_k * sizeof(uint32_t)) : NULL;
                        require_ok(qav && qv && ov && (!sparse || sv) &&
                                   ds4_gpu_hy4_attention_nax_tensor(ov, qav, qv, rls[r], rrs[r], g_arena.base,
                                                                    g_arena.size, sinks64, sv, NH, hrun, h0, KV, ROT,
                                                                    KEY, adesc[r].ring, adesc[r].pos0, 1u, WIN,
                                                                    adesc[r].top_k, sparse != 0),
                                   "attn_batch ref");
                        ds4_gpu_tensor_free(qav); ds4_gpu_tensor_free(qv); ds4_gpu_tensor_free(ov);
                        if (sv) ds4_gpu_tensor_free(sv);
                    }
                    const char *nsgs[3] = { "1", "2", "4" };
                    const size_t n_nsg = (R == 8u && hi == 0u) ? 3u : 1u;
                    for (size_t ni = 0; ni < n_nsg; ni++) {
                        if (n_nsg > 1u) setenv("DS4_HY4_ATTN_MERGE_NSG", nsgs[ni], 1);
                        else unsetenv("DS4_HY4_ATTN_MERGE_NSG");
                        require_ok(ds4_gpu_hy4_attention_nax_batch_tensor(bout, gqa, gq, adesc, g_arena.base,
                                                                          g_arena.size, sinks64, sparse ? gsel : NULL,
                                                                          SEL_STRIDE, NH, hrun, h0, KV, ROT, KEY, R,
                                                                          WIN, sparse != 0),
                                   "attn_batch dispatch");
                        float *gb = download_f32(bout, (uint64_t)R * NH * KV);
                        float *wr = download_f32(rout, (uint64_t)R * NH * KV);
                        for (uint32_t r = 0; r < R; r++) {
                            const uint64_t off = ((uint64_t)r * NH + h0) * KV;
                            require_ok(memcmp(gb + off, wr + off, (uint64_t)hrun * KV * sizeof(float)) == 0,
                                       "attn_batch matches per-row NAX attention bit for bit");
                        }
                        free(gb); free(wr);
                    }
                    unsetenv("DS4_HY4_ATTN_MERGE_NSG");
                    ds4_gpu_tensor_free(bout); ds4_gpu_tensor_free(rout);
                }
                for (uint32_t r = 0; r < R; r++) { ds4_gpu_tensor_free(rls[r]); ds4_gpu_tensor_free(rrs[r]); }
                free(qa_h); free(qr_h); free(sel_h); free(adesc); free(rls); free(rrs);
                ds4_gpu_tensor_free(gqa); ds4_gpu_tensor_free(gq); ds4_gpu_tensor_free(gsel);
            }
        }
    }

    if (ds4_gpu_hy4_attention_nax_batch_available() && ds4_gpu_hy4_select_score_nax_available()) {
        enum { BM = 16u, RING = 2048u, NPOOL = 512u, WARM = 6, ITERS = 30 };
        const uint32_t bs_list[2] = { 8u, 16u };
        float *qa_h = random_f32((uint64_t)BM * 64u * KV, -1.5f, 1.5f);
        float *qr_h = random_f32((uint64_t)BM * 64u * ROT, -1.5f, 1.5f);
        float *kv_h = random_f32((uint64_t)BM * (KV + ROT), -1.5f, 1.5f);
        float *iv_h = random_f32((uint64_t)BM * IDXW, -1.0f, 1.0f);
        float *ig_h = random_f32((uint64_t)BM * IDXW, -1.0f, 1.0f);
        float *iq_h = random_f32((uint64_t)BM * IH * IDXW, -1.0f, 1.0f);
        float *iw_h = random_f32((uint64_t)BM * IH, -0.5f, 0.5f);
        uint32_t *sel_h = calloc((size_t)BM * SEL_STRIDE, sizeof(uint32_t));
        for (uint32_t r = 0; r < BM; r++)
            for (uint32_t i = 0; i < SEL_STRIDE; i++) sel_h[(size_t)r * SEL_STRIDE + i] = (i * 17u + r * 3u) % 2048u;
        ds4_gpu_tensor *gqa = upload_f32(qa_h, (uint64_t)BM * 64u * KV);
        ds4_gpu_tensor *gq = upload_q_rot(qr_h, (uint64_t)BM * 64u, KEY, ROT);
        ds4_gpu_tensor *gkv = upload_f32(kv_h, (uint64_t)BM * (KV + ROT));
        ds4_gpu_tensor *glat = poisoned((uint64_t)BM * KV * sizeof(float));
        ds4_gpu_tensor *grot = poisoned((uint64_t)BM * ROT * sizeof(float));
        ds4_gpu_tensor *giv = upload_f32(iv_h, (uint64_t)BM * IDXW);
        ds4_gpu_tensor *gig = upload_f32(ig_h, (uint64_t)BM * IDXW);
        ds4_gpu_tensor *giq = upload_f32(iq_h, (uint64_t)BM * IH * IDXW);
        ds4_gpu_tensor *giw = upload_f32(iw_h, (uint64_t)BM * IH);
        ds4_gpu_tensor *gsc = poisoned((uint64_t)BM * NPOOL * sizeof(float));
        ds4_gpu_tensor *gsel = ds4_gpu_tensor_alloc((uint64_t)BM * SEL_STRIDE * sizeof(uint32_t));
        ds4_gpu_tensor *gout = poisoned((uint64_t)BM * 64u * KV * sizeof(float));
        require_ok(gsel && ds4_gpu_tensor_write(gsel, 0, sel_h, (uint64_t)BM * SEL_STRIDE * sizeof(uint32_t)), "bm sel");
        ds4_gpu_hy4_kv_fold_row kvd[BM];
        ds4_gpu_hy4_pool_step_row pld[BM];
        ds4_gpu_hy4_select_row sld[BM];
        ds4_gpu_hy4_topk_row tkd[BM];
        ds4_gpu_hy4_attn_row awd[BM], asd[BM];
        ds4_gpu_tensor *rls[BM], *rrs[BM], *pls[BM], *crs[BM];
        float *lh = random_f32((uint64_t)RING * KV, -1.0f, 1.0f);
        float *rh = random_f32((uint64_t)RING * ROT, -1.0f, 1.0f);
        float *ph = random_f32((uint64_t)NPOOL * IDXW, -1.0f, 1.0f);
        float *ch = random_f32((uint64_t)RATIO * 2u * IDXW, -1.0f, 1.0f);
        for (uint32_t r = 0; r < BM; r++) {
            const uint32_t pos = 2040u + (r % RATIO);
            rls[r] = upload_ring(lh, (uint64_t)RING * KV, true);
            rrs[r] = upload_ring(rh, (uint64_t)RING * ROT, true);
            pls[r] = upload_f32(ph, (uint64_t)NPOOL * IDXW);
            crs[r] = upload_f32(ch, (uint64_t)RATIO * 2u * IDXW);
            kvd[r] = (ds4_gpu_hy4_kv_fold_row){ rls[r], rrs[r], RING, pos, pos };
            pld[r] = (ds4_gpu_hy4_pool_step_row){ pls[r], crs[r], pos, pos / RATIO, (pos + 1u) / RATIO - pos / RATIO, false };
            sld[r] = (ds4_gpu_hy4_select_row){ pls[r], NPOOL, pos };
            tkd[r] = (ds4_gpu_hy4_topk_row){ NPOOL, NPOOL, pos };
            awd[r] = (ds4_gpu_hy4_attn_row){ rls[r], rrs[r], RING, pos, 0u };
            asd[r] = (ds4_gpu_hy4_attn_row){ rls[r], rrs[r], RING, pos, SEL_STRIDE };
        }
        free(lh); free(rh); free(ph); free(ch);
        for (int sparse = 0; sparse < 2; sparse++) {
            const uint32_t NH = sparse ? 32u : 64u;
            const uint32_t ns[4] = { 1u, 4u, 8u, 16u };
            for (size_t ni = 0; ni < 4u; ni++) {
                const uint32_t B = ns[ni];
                const char *nsgs[3] = { "1", "2", "4" };
                double t_nsg[3] = { 0.0, 0.0, 0.0 };
                for (int si = 0; si < 3; si++) {
                    setenv("DS4_HY4_ATTN_MERGE_NSG", nsgs[si], 1);
                    setenv("DS4_HY4_ATTN_WAVE", "8", 1);
                    for (int it = 0; it < WARM; it++) {
                        require_ok(ds4_gpu_begin_commands(), "bm merge warm b");
                        require_ok(B == 1u
                            ? ds4_gpu_hy4_attention_nax_tensor(gout, gqa, gq, rls[0], rrs[0], g_arena.base, g_arena.size,
                                                               sinks64, sparse ? gsel : NULL, NH, NH, 0u, KV, ROT, KEY,
                                                               RING, 2040u, 1u, WIN, sparse ? SEL_STRIDE : 0u, sparse != 0)
                            : ds4_gpu_hy4_attention_nax_batch_tensor(gout, gqa, gq, sparse ? asd : awd, g_arena.base,
                                                                     g_arena.size, sinks64, sparse ? gsel : NULL,
                                                                     SEL_STRIDE, NH, NH, 0u, KV, ROT, KEY, B, WIN,
                                                                     sparse != 0), "bm merge warm");
                        require_ok(ds4_gpu_end_commands(), "bm merge warm e");
                    }
                    ds4_gpu_synchronize();
                    double t0 = now_sec();
                    require_ok(ds4_gpu_begin_commands(), "bm merge b");
                    for (int it = 0; it < ITERS; it++) {
                        require_ok(B == 1u
                            ? ds4_gpu_hy4_attention_nax_tensor(gout, gqa, gq, rls[0], rrs[0], g_arena.base, g_arena.size,
                                                               sinks64, sparse ? gsel : NULL, NH, NH, 0u, KV, ROT, KEY,
                                                               RING, 2040u, 1u, WIN, sparse ? SEL_STRIDE : 0u, sparse != 0)
                            : ds4_gpu_hy4_attention_nax_batch_tensor(gout, gqa, gq, sparse ? asd : awd, g_arena.base,
                                                                     g_arena.size, sinks64, sparse ? gsel : NULL,
                                                                     SEL_STRIDE, NH, NH, 0u, KV, ROT, KEY, B, WIN,
                                                                     sparse != 0), "bm merge");
                    }
                    require_ok(ds4_gpu_end_commands(), "bm merge e");
                    ds4_gpu_synchronize();
                    t_nsg[si] = (now_sec() - t0) * 1e6 / ITERS;
                }
                unsetenv("DS4_HY4_ATTN_MERGE_NSG");
                unsetenv("DS4_HY4_ATTN_WAVE");
                printf("  attn_nax_batch merge_nsg (%s %uh, B=%u): s1 %.1f us | s2 %.1f us | s4 %.1f us\n",
                       sparse ? "sparse" : "window", NH, B, t_nsg[0], t_nsg[1], t_nsg[2]);
            }
        }
        for (size_t bi = 0; bi < 2u; bi++) {
            const uint32_t B = bs_list[bi];
            const char *waves[3] = { "4", "8", "16" };
            for (int sparse = 0; sparse < 2; sparse++) {
                const uint32_t NH = sparse ? 32u : 64u;
                double tw[3] = { 0.0, 0.0, 0.0 };
                for (int wi = 0; wi < 3; wi++) {
                    setenv("DS4_HY4_ATTN_WAVE", waves[wi], 1);
                    for (int it = 0; it < WARM; it++) {
                        require_ok(ds4_gpu_begin_commands(), "bm wave warm b");
                        require_ok(ds4_gpu_hy4_attention_nax_batch_tensor(gout, gqa, gq, sparse ? asd : awd, g_arena.base,
                                                                          g_arena.size, sinks64, sparse ? gsel : NULL,
                                                                          SEL_STRIDE, NH, NH, 0u, KV, ROT, KEY, B, WIN,
                                                                          sparse != 0), "bm wave warm");
                        require_ok(ds4_gpu_end_commands(), "bm wave warm e");
                    }
                    ds4_gpu_synchronize();
                    double t0 = now_sec();
                    require_ok(ds4_gpu_begin_commands(), "bm wave b");
                    for (int it = 0; it < ITERS; it++) {
                        require_ok(ds4_gpu_hy4_attention_nax_batch_tensor(gout, gqa, gq, sparse ? asd : awd, g_arena.base,
                                                                          g_arena.size, sinks64, sparse ? gsel : NULL,
                                                                          SEL_STRIDE, NH, NH, 0u, KV, ROT, KEY, B, WIN,
                                                                          sparse != 0), "bm wave");
                    }
                    require_ok(ds4_gpu_end_commands(), "bm wave e");
                    ds4_gpu_synchronize();
                    tw[wi] = (now_sec() - t0) * 1e6 / ITERS;
                }
                unsetenv("DS4_HY4_ATTN_WAVE");
                double t_per_row = 0.0;
                require_ok(ds4_gpu_begin_commands(), "bm pr b");
                double t0 = now_sec();
                for (int it = 0; it < ITERS; it++) {
                    for (uint32_t r = 0; r < B; r++) {
                        require_ok(ds4_gpu_hy4_attention_nax_tensor(gout, gqa, gq, rls[r], rrs[r], g_arena.base, g_arena.size,
                                                                    sinks64, sparse ? gsel : NULL, NH, NH, 0u, KV, ROT, KEY,
                                                                    RING, 2040u, 1u, WIN, sparse ? SEL_STRIDE : 0u, sparse != 0),
                                   "bm pr");
                    }
                }
                require_ok(ds4_gpu_end_commands(), "bm pr e");
                ds4_gpu_synchronize();
                t_per_row = (now_sec() - t0) * 1e6 / ITERS;
                printf("  attn_nax_batch wave (%s %uh, B=%u): per-row %.1f us | w4 %.1f us (%.2fx) | w8 %.1f us (%.2fx) | w16 %.1f us (%.2fx)\n",
                       sparse ? "sparse" : "window", NH, B, t_per_row, tw[0], t_per_row / tw[0],
                       tw[1], t_per_row / tw[1], tw[2], t_per_row / tw[2]);
            }
            double t_own_pr = 0.0, t_own_bat = 0.0, t_idx_pr = 0.0, t_idx_bat = 0.0;
            require_ok(ds4_gpu_begin_commands(), "bm own pr b");
            double t0 = now_sec();
            for (int it = 0; it < ITERS; it++) {
                for (uint32_t r = 0; r < B; r++) {
                    require_ok(ds4_gpu_hy4_kv_fold_tensor(rls[r], rrs[r], glat, grot, gkv, g_arena.base, g_arena.size,
                                                          kv_norm, KV, ROT, RING, kvd[r].pos0, kvd[r].rope_pos0, 65536u,
                                                          1.0e7f, 1u, 1e-6f, true) &&
                               ds4_gpu_hy4_pool_write_tensor(pls[r], giv, gig, crs[r], g_arena.base, g_arena.size,
                                                             ape_off, IDXW, pld[r].pos0, 1u, RATIO, pld[r].first_pool,
                                                             pld[r].n_new) &&
                               ds4_gpu_hy4_pool_carry_tensor(crs[r], giv, gig, IDXW, pld[r].pos0, 1u, RATIO) &&
                               (!pld[r].n_new ||
                                ds4_gpu_hy4_pool_norm_rope_tensor(pls[r], g_arena.base, g_arena.size, pool_norm, 1e-5f,
                                                                  1.0e7f, IDXW, ROT, pld[r].first_pool, pld[r].n_new,
                                                                  RATIO, NULL, 0u, 0u)), "bm own pr");
                }
            }
            require_ok(ds4_gpu_end_commands(), "bm own pr e");
            ds4_gpu_synchronize();
            t_own_pr = (now_sec() - t0) * 1e6 / ITERS;

            require_ok(ds4_gpu_begin_commands(), "bm own bat b");
            t0 = now_sec();
            for (int it = 0; it < ITERS; it++) {
                require_ok(ds4_gpu_hy4_kv_fold_batch_tensor(kvd, glat, grot, gkv, g_arena.base, g_arena.size, kv_norm,
                                                            KV, ROT, 65536u, 1.0e7f, B, 1e-6f, true) &&
                           ds4_gpu_hy4_pool_step_batch_tensor(pld, giv, gig, g_arena.base, g_arena.size, ape_off,
                                                              pool_norm, 1e-5f, 1.0e7f, IDXW, ROT, RATIO, NULL, 0u, 0u,
                                                              B), "bm own bat");
            }
            require_ok(ds4_gpu_end_commands(), "bm own bat e");
            ds4_gpu_synchronize();
            t_own_bat = (now_sec() - t0) * 1e6 / ITERS;

            require_ok(ds4_gpu_begin_commands(), "bm idx pr b");
            t0 = now_sec();
            for (int it = 0; it < ITERS; it++) {
                for (uint32_t r = 0; r < B; r++) {
                    require_ok(ds4_gpu_hy4_select_score_tensor(gsc, giq, pls[r], giw, IH, IDXW, NPOOL, sld[r].pos0, 1u,
                                                               RATIO, true) &&
                               ds4_gpu_hy4_topk_expand_tensor(gsel, gsc, NPOOL, NPOOL, tkd[r].pos0, 1u, RATIO),
                               "bm idx pr");
                }
            }
            require_ok(ds4_gpu_end_commands(), "bm idx pr e");
            ds4_gpu_synchronize();
            t_idx_pr = (now_sec() - t0) * 1e6 / ITERS;

            require_ok(ds4_gpu_begin_commands(), "bm idx bat b");
            t0 = now_sec();
            for (int it = 0; it < ITERS; it++) {
                require_ok(ds4_gpu_hy4_select_score_batch_tensor(gsc, NPOOL, giq, sld, giw, IH, IDXW, RATIO, B) &&
                           ds4_gpu_hy4_topk_expand_batch_tensor(gsel, SEL_STRIDE, gsc, NPOOL, tkd, RATIO, B),
                           "bm idx bat");
            }
            require_ok(ds4_gpu_end_commands(), "bm idx bat e");
            ds4_gpu_synchronize();
            t_idx_bat = (now_sec() - t0) * 1e6 / ITERS;
            printf("  own/idx batch (B=%u): kv+pool per-row %.1f us -> batch %.1f us (%.2fx) | select+topk per-row %.1f us -> batch %.1f us (%.2fx)\n",
                   B, t_own_pr, t_own_bat, t_own_pr / t_own_bat, t_idx_pr, t_idx_bat, t_idx_pr / t_idx_bat);
        }
        for (uint32_t r = 0; r < BM; r++) {
            ds4_gpu_tensor_free(rls[r]); ds4_gpu_tensor_free(rrs[r]);
            ds4_gpu_tensor_free(pls[r]); ds4_gpu_tensor_free(crs[r]);
        }
        free(qa_h); free(qr_h); free(kv_h); free(iv_h); free(ig_h); free(iq_h); free(iw_h); free(sel_h);
        ds4_gpu_tensor_free(gqa); ds4_gpu_tensor_free(gq); ds4_gpu_tensor_free(gkv); ds4_gpu_tensor_free(glat);
        ds4_gpu_tensor_free(grot); ds4_gpu_tensor_free(giv); ds4_gpu_tensor_free(gig); ds4_gpu_tensor_free(giq);
        ds4_gpu_tensor_free(giw); ds4_gpu_tensor_free(gsc); ds4_gpu_tensor_free(gsel); ds4_gpu_tensor_free(gout);
    }

    {
        ds4_gpu_tensor *tiny = ds4_gpu_tensor_alloc(64u * sizeof(float));
        require_ok(tiny != NULL, "tiny batch attn rejection tensor");
        ds4_gpu_hy4_kv_fold_row bad_kv = { tiny, tiny, 0u, 0u, 0u };
        ds4_gpu_hy4_pool_step_row bad_pl = { tiny, tiny, 0u, 0u, 2u, false };
        ds4_gpu_hy4_pool_step_row pos_pl = { tiny, tiny, 3u, 0u, 1u, true };
        ds4_gpu_hy4_select_row bad_sl = { tiny, 0u, 0u };
        ds4_gpu_hy4_topk_row bad_tk = { 512u, 0u, 0u };
        ds4_gpu_hy4_attn_row bad_at = { tiny, tiny, 0u, 0u, 0u };
        require_ok(!ds4_gpu_hy4_kv_fold_batch_tensor(NULL, tiny, tiny, tiny, g_arena.base, g_arena.size, kv_norm, KV, ROT, 65536u, 1.0e4f, 1u, 1e-6f, true) &&
                   !ds4_gpu_hy4_kv_fold_batch_tensor(&bad_kv, tiny, tiny, tiny, g_arena.base, g_arena.size, kv_norm, KV, ROT, 65536u, 1.0e4f, 0u, 1e-6f, true) &&
                   !ds4_gpu_hy4_kv_fold_batch_tensor(&bad_kv, tiny, tiny, tiny, g_arena.base, g_arena.size, kv_norm, 8u, 2u, 65536u, 1.0e4f, 2u, 1e-6f, true) &&
                   !ds4_gpu_hy4_pool_step_batch_tensor(&bad_pl, tiny, tiny, g_arena.base, g_arena.size, ape_off, pool_norm, 1e-5f, 1.0e7f, IDXW, ROT, RATIO, NULL, 0u, 0u, 1u) &&
                   !ds4_gpu_hy4_pool_step_batch_tensor(&pos_pl, tiny, tiny, g_arena.base, g_arena.size, ape_off, pool_norm, 1e-5f, 1.0e7f, IDXW, ROT, RATIO, NULL, 0u, 0u, 1u) &&
                   !ds4_gpu_hy4_select_score_batch_tensor(tiny, 128u, tiny, &bad_sl, tiny, IH, IDXW, RATIO, 1u) &&
                   !ds4_gpu_hy4_topk_expand_batch_tensor(tiny, SEL_STRIDE, tiny, 512u, &bad_tk, RATIO, 1u) &&
                   !ds4_gpu_hy4_attention_nax_batch_tensor(tiny, tiny, tiny, &bad_at, g_arena.base, g_arena.size, sinks64, NULL, 0u, 64u, 64u, 0u, KV, ROT, KEY, 1u, WIN, false),
                   "batch attention/cache kernels reject invalid descriptors and bounds");
        if (ds4_gpu_hy4_attention_nax_batch_available()) {
            const uint32_t R5 = 5u, NH = 32u, RING = 64u;
            const uint64_t out_n = (uint64_t)R5 * NH * KV, q_n = (uint64_t)R5 * NH * KEY;
            ds4_gpu_tensor *out5 = poisoned(out_n * sizeof(float));
            ds4_gpu_tensor *qa5 = poisoned(out_n * sizeof(float));
            ds4_gpu_tensor *q5 = poisoned(q_n * sizeof(float));
            ds4_gpu_tensor *sel5 = ds4_gpu_tensor_alloc((uint64_t)R5 * SEL_STRIDE * sizeof(uint32_t));
            ds4_gpu_tensor *rl5 = ds4_gpu_tensor_alloc((uint64_t)RING * KV * sizeof(uint16_t));
            ds4_gpu_tensor *rr5 = ds4_gpu_tensor_alloc((uint64_t)RING * ROT * sizeof(uint16_t));
            require_ok(out5 && qa5 && q5 && sel5 && rl5 && rr5, "multi-wave rejection tensors");
            float *before = download_f32(out5, out_n);
            ds4_gpu_hy4_attn_row d5[5];
            for (uint32_t i = 0; i < 4u; i++) d5[i] = (ds4_gpu_hy4_attn_row){ rl5, rr5, RING, 32u, 64u };
            d5[4] = (ds4_gpu_hy4_attn_row){ rl5, rr5, 0u, 32u, 64u };
            require_ok(ds4_gpu_begin_commands() != 0, "multi-wave rejection begin");
            const int rc = ds4_gpu_hy4_attention_nax_batch_tensor(out5, qa5, q5, d5, g_arena.base, g_arena.size,
                                                                  sinks64, sel5, SEL_STRIDE, NH, NH, 0u, KV, ROT, KEY,
                                                                  R5, WIN, true);
            require_ok(ds4_gpu_end_commands() != 0 && rc == 0,
                       "multi-wave sparse attention rejects invalid row in wave 1 without partial encode");
            float *after = download_f32(out5, out_n);
            require_ok(memcmp(before, after, (size_t)(out_n * sizeof(float))) == 0,
                       "multi-wave rejection leaves wave-0 output bytes untouched");
            free(before); free(after);
            ds4_gpu_tensor_free(out5); ds4_gpu_tensor_free(qa5); ds4_gpu_tensor_free(q5);
            ds4_gpu_tensor_free(sel5); ds4_gpu_tensor_free(rl5); ds4_gpu_tensor_free(rr5);
        }
        ds4_gpu_tensor_free(tiny);
    }

    g_arena.used = mark;
    printf("  batch attention/cache kernels: kv_fold_batch (half/f32), pool_step_batch (mixed n_new/mrope), "
           "select_score_nax_batch, topk_expand_batch, attention_nax_batch (32h/64h, TP slices, s1/s2/s4, R=1..65) "
           "all 0-ULP bit-exact\n");
}

static void test_wave8_parity_and_bench(void) {
    const uint32_t L = HY4_LAT, K = HY4_TOPK;
    const uint32_t dtypes[2] = { HY4_Q4_K, HY4_Q6_K };
    const uint32_t ts[] = { 1u, 2u, 3u, 4u, 5u, 6u, 8u };
    const char *prev_min_env = getenv("DS4_HY4_MOE_FAST_EXACT_MIN_TOKENS");
    char saved_min_env[32] = "";
    if (prev_min_env) snprintf(saved_min_env, sizeof(saved_min_env), "%s", prev_min_env);
    setenv("DS4_HY4_MOE_FAST_EXACT_MIN_TOKENS", "2", 1);

    for (size_t di = 0; di < 2u; di++) {
        hy_experts ex = hy4_experts_make(HY4_Q4_K, dtypes[di]);
        for (size_t ti = 0; ti < sizeof(ts) / sizeof(ts[0]); ti++) {
            const uint32_t T = ts[ti];
            hy4_route r = hy4_route_make(T);
            if (T >= 2u) {
                for (uint32_t k = 0; k < K / 2u; k++) r.sel[1u * K + k] = r.sel[0u * K + k];
                if (T >= 3u) r.sel[2u * K + 3u] = -1;
                require_ok(ds4_gpu_tensor_write(r.gs, 0, r.sel, (uint64_t)T * K * sizeof(int32_t)), "sel overlap wr");
            }
            const uint64_t cstride = ds4_moe_exact_compact_row_bytes(L);
            const uint64_t cbytes = (uint64_t)T * cstride, guard = sizeof(uint64_t);
            const uint64_t n = (uint64_t)T * L, mn = (uint64_t)T * K * L;
            ds4_gpu_tensor *ref_c = poisoned(cbytes + guard), *got_c = poisoned(cbytes + guard);
            ds4_gpu_tensor *ref_m = poisoned(mn * sizeof(float)), *got_m = poisoned(mn * sizeof(float));
            ds4_gpu_tensor *ref_f = poisoned((n + 1u) * sizeof(float)), *got_f = poisoned((n + 1u) * sizeof(float));
            const ds4_gpu_moe_tail rtail = { ref_f, NULL, NULL, NULL, 0u };
            require_ok(ds4_gpu_core_moe_pair_batch_tail_tensor(
                           ref_c, ref_m, g_arena.base, g_arena.size, ex.gate, ex.up, ex.down,
                           ex.gate_type, ex.gate_type, ex.down_type,
                           ex.gate_expert, ex.gate_row, ex.gate_expert, ex.gate_row, ex.down_expert, ex.down_row,
                           L, L, L, r.gs, r.gw, HY4_EXPERTS, K, 10.0f, 1, r.gx, T, K * L,
                           DS4_GPU_MOE_SUM_COMPACT, &rtail), "wave8 ref tail");
            const int fast_rc = ds4_gpu_hy4_moe_fast_exact_tensor(
                           got_c, got_f, got_m, g_arena.base, g_arena.size, ex.gate, ex.up, ex.down,
                           ex.gate_type, ex.gate_type, ex.down_type,
                           ex.gate_expert, ex.gate_row, ex.gate_expert, ex.gate_row, ex.down_expert, ex.down_row,
                           L, L, L, r.gs, r.gw, HY4_EXPERTS, K, 10.0f, 1, r.gx, T, K * L, true);
            if (T == 1u) {
                require_ok(fast_rc == 0, "wave8 T=1 delegates to core 4-slot kernel");
                ds4_gpu_tensor *const all[] = { ref_c, got_c, ref_m, got_m, ref_f, got_f };
                for (size_t i = 0; i < sizeof(all) / sizeof(all[0]); i++) ds4_gpu_tensor_free(all[i]);
                hy4_route_free(&r);
                continue;
            }
            require_ok(fast_rc != 0, "wave8 fast exact");
            float *rm_h = download_f32(ref_m, mn), *gm_h = download_f32(got_m, mn);
            require_ok(memcmp(rm_h, gm_h, mn * sizeof(float)) == 0, "wave8 mid 0-ULP bit-exact");
            free(rm_h); free(gm_h);
            uint8_t *rc_h = malloc(cbytes + guard), *gc_h = malloc(cbytes + guard);
            require_ok(rc_h && gc_h &&
                       ds4_gpu_tensor_read(ref_c, 0, rc_h, cbytes + guard) &&
                       ds4_gpu_tensor_read(got_c, 0, gc_h, cbytes + guard), "wave8 compact rd");
            require_ok(memcmp(rc_h, gc_h, cbytes + guard) == 0, "wave8 compact+guard 0-ULP bit-exact");
            free(rc_h); free(gc_h);
            float *rf_h = download_f32(ref_f, n + 1u), *gf_h = download_f32(got_f, n + 1u);
            require_ok(memcmp(rf_h, gf_h, (n + 1u) * sizeof(float)) == 0, "wave8 out_f32+guard 0-ULP bit-exact");
            free(rf_h); free(gf_h);

            if (T == 3u) {
                uint8_t *sum_h = calloc(cbytes, 1), *part_h = malloc(cbytes);
                uint8_t *whole_h = malloc(cbytes);
                require_ok(sum_h && part_h && whole_h && ds4_gpu_tensor_read(got_c, 0, whole_h, cbytes), "tp alloc");
                for (uint32_t rank = 0; rank < 2u; rank++) {
                    require_ok(ds4_gpu_tp_init(rank, 2u, NULL, 0, 0, 0, NULL, NULL), "wave8 tp init");
                    ds4_gpu_tensor *po = poisoned(cbytes), *pm = poisoned(mn * sizeof(float));
                    const int ok = ds4_gpu_hy4_moe_fast_exact_tensor(
                        po, NULL, pm, g_arena.base, g_arena.size, ex.gate, ex.up, ex.down,
                        ex.gate_type, ex.gate_type, ex.down_type,
                        ex.gate_expert, ex.gate_row, ex.gate_expert, ex.gate_row, ex.down_expert, ex.down_row,
                        L, L, L, r.gs, r.gw, HY4_EXPERTS, K, 10.0f, 1, r.gx, T, K * L, true);
                    ds4_gpu_tp_shutdown();
                    require_ok(ok && ds4_gpu_tensor_read(po, 0, part_h, cbytes), "wave8 tp part");
                    for (uint32_t tr = 0; tr < T; tr++) {
                        uint64_t *dl = (uint64_t *)(void *)(sum_h + tr * cstride);
                        const uint64_t *sl = (const uint64_t *)(const void *)(part_h + tr * cstride);
                        int8_t *dh = (int8_t *)(dl + L);
                        const int8_t *sh = (const int8_t *)(sl + L);
                        for (uint32_t i = 0; i < L; i++) {
                            const uint64_t low = dl[i] + sl[i];
                            dh[i] = (int8_t)(dh[i] + sh[i] + (low < dl[i]));
                            dl[i] = low;
                        }
                    }
                    ds4_gpu_tensor_free(po); ds4_gpu_tensor_free(pm);
                }
                require_ok(memcmp(sum_h, whole_h, cbytes) == 0, "wave8 2-rank TP sum 0-ULP bit-exact");
                free(sum_h); free(part_h); free(whole_h);
            }

            ds4_gpu_tensor *const all[] = { ref_c, got_c, ref_m, got_m, ref_f, got_f };
            for (size_t i = 0; i < sizeof(all) / sizeof(all[0]); i++) ds4_gpu_tensor_free(all[i]);
            hy4_route_free(&r);
        }
        hy4_experts_drop(&ex);
    }
    printf("  wave8 HY4 fast exact grouped MoE (Q4_K+Q4_K and Q4_K+Q6_K T=2..8, 2-rank TP): 0-ULP bit-exact\n");

    if (!getenv("DS4_BENCH_HY4_WAVE8")) {
        if (prev_min_env) setenv("DS4_HY4_MOE_FAST_EXACT_MIN_TOKENS", saved_min_env, 1);
        else unsetenv("DS4_HY4_MOE_FAST_EXACT_MIN_TOKENS");
        return;
    }

    printf("\n=== WAVE 8 PHASE A COLD-DRAM ROOFLINE BENCHMARKS ===\n");
    const uint64_t mark = g_arena.used;
    {
        enum { N_ROT = 3, N_EXP_BM = 256, BMAX = 6 };
        for (int di = 0; di < 2; di++) {
            const uint32_t dtype = di == 0 ? HY4_Q4_K : HY4_Q6_K;
            const uint64_t grb = muse_arena_rows_bytes(HY4_Q4_K, 1, L);
            const uint64_t drb = muse_arena_rows_bytes(dtype, 1, L);
            const uint64_t geb = L * grb, deb = L * drb;
            const uint64_t lmark = g_arena.used;
            uint64_t goff[N_ROT], uoff[N_ROT], doff[N_ROT];
            for (int ri = 0; ri < N_ROT; ri++) {
                goff[ri] = muse_arena_alloc(&g_arena, (uint64_t)N_EXP_BM * geb);
                uoff[ri] = muse_arena_alloc(&g_arena, (uint64_t)N_EXP_BM * geb);
                doff[ri] = muse_arena_alloc(&g_arena, (uint64_t)N_EXP_BM * deb);
                memset(g_arena.base + goff[ri], 0x35 + ri, (uint64_t)N_EXP_BM * geb);
                memset(g_arena.base + uoff[ri], 0x47 + ri, (uint64_t)N_EXP_BM * geb);
                memset(g_arena.base + doff[ri], 0x29 + ri, (uint64_t)N_EXP_BM * deb);
            }
            float *xh = random_f32(BMAX * L, -1.0f, 1.0f), *wh = random_f32(BMAX * K, 0.02f, 0.1f);
            ds4_gpu_tensor *gx = upload_f32(xh, BMAX * L), *gw = upload_f32(wh, BMAX * K);
            ds4_gpu_tensor *gs = ds4_gpu_tensor_alloc(BMAX * K * sizeof(int32_t));
            ds4_gpu_tensor *gc = ds4_gpu_tensor_alloc(BMAX * ds4_moe_exact_compact_row_bytes(L));
            ds4_gpu_tensor *gf = ds4_gpu_tensor_alloc(BMAX * L * sizeof(float));
            ds4_gpu_tensor *gm = ds4_gpu_tensor_alloc(BMAX * K * L * sizeof(float));
            const uint32_t b_cases[3] = { 2u, 4u, 5u };
            for (size_t bi = 0; bi < 3u; bi++) {
                const uint32_t T = b_cases[bi];
                int32_t sel[BMAX * K];
                bool seen[N_EXP_BM] = {false};
                uint32_t uniq = 0u;
                for (uint32_t t = 0; t < T; t++) {
                    for (uint32_t k = 0; k < K; k++) {
                        int32_t e = (int32_t)((t == 0 ? k * 13u : (k < 4u ? sel[(t - 1u) * K + k] : (t * 37u + k * 13u))) % N_EXP_BM);
                        sel[t * K + k] = e;
                        if (!seen[e]) { seen[e] = true; uniq++; }
                    }
                }
                require_ok(ds4_gpu_tensor_write(gs, 0, sel, T * K * sizeof(int32_t)), "bm sel");
                const double active_bytes = (double)uniq * (double)(2ull * geb + deb);
                for (int fast = 0; fast < 2; fast++) {
                    setenv("DS4_HY4_MOE_FAST_EXACT", fast ? "1" : "0", 1);
                    const ds4_gpu_moe_tail tail = { gf, NULL, NULL, NULL, 0u };
                    const double tw = now_sec();
                    int rot = 0;
                    do {
                        require_ok(ds4_gpu_begin_commands(), "moe warm b");
                        for (int j = 0; j < 4; j++, rot = (rot + 1) % N_ROT) {
                            require_ok(fast
                                ? ds4_gpu_hy4_moe_fast_exact_tensor(
                                      gc, gf, gm, g_arena.base, g_arena.size, goff[rot], uoff[rot], doff[rot],
                                      HY4_Q4_K, HY4_Q4_K, dtype, geb, grb, geb, grb, deb, drb,
                                      L, L, L, gs, gw, N_EXP_BM, K, 10.0f, 1, gx, T, K * L, true)
                                : ds4_gpu_core_moe_pair_batch_tail_tensor(
                                      gc, gm, g_arena.base, g_arena.size, goff[rot], uoff[rot], doff[rot],
                                      HY4_Q4_K, HY4_Q4_K, dtype, geb, grb, geb, grb, deb, drb,
                                      L, L, L, gs, gw, N_EXP_BM, K, 10.0f, 1, gx, T, K * L, DS4_GPU_MOE_SUM_COMPACT, &tail),
                                "moe warm");
                        }
                        require_ok(ds4_gpu_end_commands(), "moe warm e");
                    } while ((now_sec() - tw) < 0.16);
                    const int reps = 32;
                    const double t0 = now_sec();
                    require_ok(ds4_gpu_begin_commands(), "moe bm b");
                    for (int it = 0; it < reps; it++, rot = (rot + 1) % N_ROT) {
                        require_ok(fast
                            ? ds4_gpu_hy4_moe_fast_exact_tensor(
                                  gc, gf, gm, g_arena.base, g_arena.size, goff[rot], uoff[rot], doff[rot],
                                  HY4_Q4_K, HY4_Q4_K, dtype, geb, grb, geb, grb, deb, drb,
                                  L, L, L, gs, gw, N_EXP_BM, K, 10.0f, 1, gx, T, K * L, true)
                            : ds4_gpu_core_moe_pair_batch_tail_tensor(
                                  gc, gm, g_arena.base, g_arena.size, goff[rot], uoff[rot], doff[rot],
                                  HY4_Q4_K, HY4_Q4_K, dtype, geb, grb, geb, grb, deb, drb,
                                  L, L, L, gs, gw, N_EXP_BM, K, 10.0f, 1, gx, T, K * L, DS4_GPU_MOE_SUM_COMPACT, &tail),
                            "moe bm");
                    }
                    require_ok(ds4_gpu_end_commands(), "moe bm e");
                    const double us = (now_sec() - t0) * 1e6 / reps;
                    const double gbs = active_bytes / (us * 1e3);
                    printf("  MOE down=%s T=%u (uniq=%2u/%2u, %6.2f MB): %-5s %7.1f us | %6.1f GB/s (%.1f%% of 614.4 / %.1f%% of 1228.8)\n",
                           hy4_type_name(dtype), T, uniq, T * K, active_bytes / 1e6, fast ? "WAVE8" : "CORE",
                           us, gbs, 100.0 * gbs / 614.4, 100.0 * gbs / 1228.8);
                }
                unsetenv("DS4_HY4_MOE_FAST_EXACT");
            }
            free(xh); free(wh);
            ds4_gpu_tensor_free(gx); ds4_gpu_tensor_free(gw); ds4_gpu_tensor_free(gs);
            ds4_gpu_tensor_free(gc); ds4_gpu_tensor_free(gf); ds4_gpu_tensor_free(gm);
            g_arena.used = lmark;
        }
    }
    g_arena.used = mark;
    if (prev_min_env) setenv("DS4_HY4_MOE_FAST_EXACT_MIN_TOKENS", saved_min_env, 1);
    else unsetenv("DS4_HY4_MOE_FAST_EXACT_MIN_TOKENS");
}

int main(int argc, char **argv) {
    const char *digests = NULL;
    bool write_digests = false;
    if (argc == 3 && (!strcmp(argv[1], "--digests") || !strcmp(argv[1], "--write-digests"))) {
        digests = argv[2];
        write_digests = !strcmp(argv[1], "--write-digests");
    } else if (argc != 1) {
        fprintf(stderr, "usage: %s [--digests FILE | --write-digests FILE]\n", argv[0]);
        return 2;
    }
    require_ok(muse_arena_open(&g_arena, 4ull * 1024 * 1024 * 1024), "arena");
    require_ok(ds4_gpu_init(), "gpu init");
    require_ok(ds4_gpu_set_model_map(g_arena.base, g_arena.size), "model map registration");
    if (getenv("DS4_WAVE8_ONLY")) {
        printf("HY4-Flash Wave 8 exact grouped MoE (DS4_WAVE8_ONLY)\n");
        test_wave8_parity_and_bench();
        printf("HY4-Flash Wave 8 exact grouped MoE: PASS\n");
        return 0;
    }
    const uint32_t layouts[][2] = {
        { HY4_Q4_K, HY4_Q4_K }, { HY4_Q4_K, HY4_Q6_K },
        { HY4_Q8_0, HY4_Q8_0 },
    };
    test_q4_down_tail_shape(HY4_LAT);
    test_q4_down_tail_shape(HY4_TAIL_ASYMMETRIC);
    test_compact_exact_add();
    printf("HY4-Flash expert pairs, 512 experts, exact and float, one machine and 2 and 3 ranks\n");
    for (size_t i = 0; i < sizeof(layouts) / sizeof(layouts[0]); i++) test_pair_layout(layouts[i][0], layouts[i][1]);
    printf("HY4-Flash expert pairs: PASS\n");
    printf("HY4-Flash expert tiles, int64, rows 96/1,024/4,096, one machine and 2 and 3 ranks\n");
    for (size_t i = 0; i < sizeof(layouts) / sizeof(layouts[0]); i++) test_moe_tiles(layouts[i][0], layouts[i][1]);
    printf("HY4-Flash expert tiles: PASS\n");
    printf("HY4-Flash expert tiles on the tensor units, int64, rows 96/97/1,000/1,024, one machine and 2 and 3 ranks\n");
    test_raw16_loader(HY4_Q4_K);
    test_raw16_loader(HY4_Q6_K);
    test_raw16_loader(HY4_Q8_0);
    for (size_t i = 0; i < sizeof(layouts) / sizeof(layouts[0]); i++) test_moe_nax(layouts[i][0], layouts[i][1]);
    printf("HY4-Flash NAX experts: PASS\n");
    for (size_t i = 0; i < sizeof(layouts) / sizeof(layouts[0]); i++)
        test_compact_producers(layouts[i][0], layouts[i][1]);
    printf("HY4-Flash compact experts: signed fixed-point limits and cancellation at 1, 2 and 3 ranks: PASS\n");
    const uint32_t a16[2] = { 16, 16 };
    const uint32_t a11[3] = { 11, 11, 10 };
    const uint32_t a32[2] = { 32, 32 };
    const uint32_t a22[3] = { 22, 21, 21 };
    printf("HY4-Flash attention heads by rank\n");
    test_attention_heads("sparse", true, 32, 1, 2, a16);
    test_attention_heads("sparse", true, 32, 3, 3, a11);
    test_attention_heads("window", false, 64, 9, 2, a32);
    test_attention_heads("window", false, 64, 2, 3, a22);
    printf("HY4-Flash attention heads by rank: PASS\n");
    printf("HY4-Flash attention output projection, 17 rows by rank\n");
    test_attn_out_rows(32, 2, a16);
    test_attn_out_rows(32, 3, a11);
    test_attn_out_rows(64, 2, a32);
    test_attn_out_rows(64, 3, a22);
    printf("HY4-Flash attention output projection, 17 rows by rank: PASS\n");
    test_head_mm("k_b", 192, 256, 512);
    test_head_mm("v_b", 512, 512, 256);
    test_head_rowdot("k_b", 192, 256, 512);
    test_head_rowdot("v_b", 512, 512, 256);
    test_head_rowdot("partial group", 192, 256, 203);
    test_head_rowdot_format(HY4_Q4_K, "Q4_K", 512);
    test_head_rowdot_format(HEAD_Q5_K, "Q5_K", 512);
    test_head_rowdot_format(HY4_Q6_K, "Q6_K", 512);
    test_head_rowdot_format(HEAD_F16, "F16", 192);
    test_head_rowdot_format(HEAD_BF16, "BF16", 192);
    test_head_rowdot_format(HEAD_F32, "F32", 192);
    test_rowdot_gate();
    test_head_mm_gate();
    test_f32_matvec("HY4 router", 3072, 512);
    test_f32_matvec("V4.1 router", 5120, 384);
    test_f32_matvec("four simdgroups", 2048, 256);
    test_f32_matvec("4096 inputs", 4096, 256);
    test_f32_matvec("6144 inputs", 6144, 256);
    test_decode_fusion();
    printf("HY4-Flash one-row decode fusion against the separate matvecs: PASS\n");
    printf("HY4-Flash attention against double and split against whole, rows 1/4/64/1024 at positions 1 to 4000\n");
    test_kv_store_half();
    test_attention(32, true);
    test_attention(64, true);
    test_attention(32, false);
    test_attention(64, false);
    test_attention_dead(32, true);
    test_attention_dead(64, true);
    test_attention_dead(32, false);
    test_attention_nax(32);
    test_attention_nax(64);
    printf("HY4-Flash attention against double and split against whole: PASS\n");
    printf("HY4-Flash key pool and indexer\n");
    test_indexer();
    test_topk_radix_shapes();
    test_select_wide();
    test_select_nax(37, 100);
    test_select_nax(300, 1100);
    test_router_select(512);
    test_router_select(256);
    printf("HY4-Flash key pool and indexer: PASS\n");
    printf("HY4-Flash residual stream gates\n");
    test_hc_gates();
    test_hc_pre_read();
    test_norm_folds();
    test_seam_fold();
    test_ride();
    printf("HY4-Flash residual stream gates: PASS\n");
    printf("HY4-Flash Engram gate\n");
    test_engram_gate();
    printf("HY4-Flash Engram gate: PASS\n");
    printf("HY4-Flash Engram delta\n");
    test_engram_delta();
    printf("HY4-Flash Engram delta: PASS\n");
    printf("HY4-Flash Engram gather\n");
    test_engram_gather();
    printf("HY4-Flash Engram gather: PASS\n");
    printf("HY4-Flash interleaved MRoPE\n");
    test_mrope();
    printf("HY4-Flash interleaved MRoPE: PASS\n");
    printf("HY4-Flash batch tail RoPE\n");
    test_rope_tail_batch();
    printf("HY4-Flash batch tail RoPE: PASS\n");
    printf("HY4-Flash batch attention and cache kernels\n");
    test_attn_batch_kernels();
    printf("HY4-Flash batch attention and cache kernels: PASS\n");
    printf("HY4-Flash head verify rows\n");
    test_head_rows();
    printf("HY4-Flash head verify rows: PASS\n");
    printf("HY4-Flash Wave 8 exact grouped MoE\n");
    test_wave8_parity_and_bench();
    printf("HY4-Flash Wave 8 exact grouped MoE: PASS\n");
    if (!digests) return 0;
    return write_digests ? hy4_digests_write(digests) : hy4_digests_compare(digests);
}

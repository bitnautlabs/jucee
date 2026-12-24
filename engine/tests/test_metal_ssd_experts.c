#define _DARWIN_C_SOURCE
#include "ds4_gpu.h"
#include "ds4_gpu_tp.h"
#include "ds4_ssd.h"
#include "core/ds4_core_moe_exact.h"

#include <errno.h>
#include <math.h>
#include <mach/mach.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

enum { STEPS = 48 };
static int D = 256, H = 512, E = 256, N = 8;
static uint32_t quant_type = 16;
typedef struct { uint16_t d; uint8_t qs[64]; } iq2_block;
typedef struct { uint8_t scales[16], qs[64]; uint16_t d, dmin; } q2_block;
typedef struct { uint16_t d, dmin; uint8_t scales[12], qs[128]; } q4_block;
typedef struct { uint8_t e, qs[16]; } mxfp4_block;
static uint64_t block_bytes = sizeof(iq2_block);
static uint32_t block_values = 256;

static uint32_t rng = 1;
static uint32_t random_u32(void) {
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    return rng;
}

static void *remap_readonly(void *rw, size_t bytes, int fd) {
    const int synced = msync(rw, bytes, MS_SYNC) == 0;
    munmap(rw, bytes);
    if (!synced) return MAP_FAILED;
    return mmap(NULL, bytes, PROT_READ, MAP_SHARED, fd, 0);
}

static int check_streaming_table_admission(void) {
    const char *flags[] = {"DS4_METAL_ENABLE_PRO_Q4_EXPERT_TABLE_AUTO",
        "DS4_METAL_ENABLE_Q4_EXPERT_TABLE", "DS4_METAL_ENABLE_PRO_Q4_EXPERT_ADDRESS_AUTO"};
    int ok = 1;
    ds4_gpu_set_ssd_streaming(true);
    for (size_t i = 0; i < sizeof(flags) / sizeof(*flags); i++) {
        if (getenv(flags[i])) {
            fprintf(stderr, "Run the SSD admission test without Q4 table overrides\n");
            return 0;
        }
    }
    ok = ds4_gpu_pro_q4_expert_table_auto_available() == 0;
    for (size_t i = 0; i < sizeof(flags) / sizeof(*flags); i++) {
        if (setenv(flags[i], "1", 1)) return 0;
        ok = ok && ds4_gpu_pro_q4_expert_table_auto_available() == 0;
        if (unsetenv(flags[i])) return 0;
    }
    fprintf(stderr, "Metal SSD excludes persistent full-expert tables: %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

static int check_mapping_lifetime(void) {
    const uint64_t page = getpagesize(), bytes = 4100 * page;
    float *target = mmap(NULL, bytes, PROT_READ | PROT_WRITE,
                          MAP_PRIVATE | MAP_ANON, -1, 0);
    float *aux = mmap(NULL, page, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANON, -1, 0);
    if (target == MAP_FAILED || aux == MAP_FAILED) {
        if (target != MAP_FAILED) munmap(target, bytes);
        if (aux != MAP_FAILED) munmap(aux, page);
        return 0;
    }
    aux[0] = 3.25f;
    target[0] = 2.0f;
    target[(bytes - page) / sizeof(float)] = 4.25f;
    ds4_gpu_tensor *x = ds4_gpu_tensor_alloc(sizeof(float));
    ds4_gpu_tensor *out = ds4_gpu_tensor_alloc(sizeof(float));
    const float input = 2.0f;
    int ok = x && out && ds4_gpu_tensor_write(x, 0, &input, sizeof(input)) &&
             ds4_gpu_set_model_map_range(aux, page, 0, page, sizeof(float));
    for (uint64_t i = 0; i < 4100 && ok; i++) {
        const uint64_t offset = i * page;
        ok = ds4_gpu_set_model_map_spans(target, bytes, &offset, &page, 1, sizeof(float));
    }
    float actual = NAN;
    ok = ok && ds4_gpu_matmul_f32_tensor(out, target, bytes, bytes - page, 1, 1, x, 1) &&
         ds4_gpu_tensor_read(out, 0, &actual, sizeof(actual)) && actual == 8.5f;
    const uint64_t offsets[] = {0, 2 * page}, sizes[] = {page, page};
    ok = ok && ds4_gpu_set_model_map_spans(target, bytes, offsets, sizes, 2, sizeof(float));
    ok = ok && ds4_gpu_matmul_f32_tensor(out, target, bytes, 0, 1, 1, x, 1) &&
         ds4_gpu_tensor_read(out, 0, &actual, sizeof(actual)) && actual == 4.0f;
    ok = ok && ds4_gpu_matmul_f32_tensor(out, aux, page, 0, 1, 1, x, 1) &&
         ds4_gpu_tensor_read(out, 0, &actual, sizeof(actual)) && actual == 6.5f;
    ds4_gpu_tensor_free(x);
    ds4_gpu_tensor_free(out);
    ds4_gpu_cleanup();
    munmap(target, bytes);
    munmap(aux, page);
    fprintf(stderr, "Metal SSD bounded target views and auxiliary mapping: %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

static int check_batch_cache(void *model, uint64_t bytes, uint64_t expert) {
    enum { T = 257 };
    const uint64_t tensor = E * expert;
    const uint64_t row = D / block_values * block_bytes;
    const uint64_t down_row = H / block_values * block_bytes;
    const size_t xb = T * D * sizeof(float), mb = T * N * H * sizeof(float);
    const size_t ob = T * D * sizeof(float), ib = T * N * sizeof(int32_t);
    float *x = malloc(xb), *weights = malloc(ib), *ref = malloc(ob), *got = malloc(ob);
    float *ref_mid = malloc(mb), *got_mid = malloc(mb);
    int32_t *ids = malloc(ib);
    ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc(xb), *it = ds4_gpu_tensor_alloc(ib);
    ds4_gpu_tensor *wt = ds4_gpu_tensor_alloc(ib), *gate = ds4_gpu_tensor_alloc(mb);
    ds4_gpu_tensor *up = ds4_gpu_tensor_alloc(mb), *mid = ds4_gpu_tensor_alloc(mb);
    ds4_gpu_tensor *down = ds4_gpu_tensor_alloc(T * N * D * sizeof(float));
    ds4_gpu_tensor *out = ds4_gpu_tensor_alloc(ob);
    int ok = x && weights && ref && got && ref_mid && got_mid && ids &&
             xt && it && wt && gate && up && mid && down && out;
    if (!ok) goto done;
    for (int i = 0; i < T * D; i++) x[i] = ((int)(random_u32() % 101) - 50) / 32.0f;
    for (int t = 0; t < T; t++) for (int k = 0; k < N; k++) {
        ids[t * N + k] = (t * 13 + k * 17) % E;
        weights[t * N + k] = (k + 1) / 36.0f;
    }
    ok = ds4_gpu_tensor_write(xt, 0, x, xb) &&
         ds4_gpu_tensor_write(it, 0, ids, ib) &&
         ds4_gpu_tensor_write(wt, 0, weights, ib);
    const uint32_t counts[] = {1, 2, 5, 6, 7, 16, 31, 32, 43, 114, 255, 256, 257, 16, 43};
    for (int quality = 0; quality < 2 && ok; quality++) {
        ds4_gpu_set_quality(quality);
        ds4_gpu_set_streaming_expert_cache_budget(E);
        for (size_t c = 0; c < sizeof(counts) / sizeof(*counts) && ok; c++) {
            const uint32_t n = counts[c];
            if (c + 1 == sizeof(counts) / sizeof(*counts))
                ds4_gpu_set_streaming_expert_cache_budget(E - 1);
            bool half[2] = {false, false};
            for (int streamed = 0; streamed < 2 && ok; streamed++) {
                ok = ds4_gpu_tensor_fill_f32(mid, NAN, T * N * H) &&
                     ds4_gpu_tensor_fill_f32(out, NAN, T * D) &&
                     ds4_gpu_begin_commands() && ds4_gpu_routed_moe_batch_tensor(
                        out, gate, up, mid, down, model, bytes, 0, tensor, 2 * tensor,
                        quant_type, quant_type, expert, row, expert, down_row, D, H, D,
                        it, wt, E, N, 7.0f, xt, 3 + c % 2, n, &half[streamed],
                        !streamed) && ds4_gpu_end_commands() &&
                     ds4_gpu_tensor_read(out, 0, streamed ? got : ref, n * D * sizeof(float)) &&
                     ds4_gpu_tensor_read(mid, 0, streamed ? got_mid : ref_mid,
                        n * N * H * (half[streamed] ? sizeof(uint16_t) : sizeof(float)));
                if (c == 0 && !streamed && quant_type != 16 && !quality &&
                    ds4_gpu_stream_expert_cache_current_count() != 0) {
                    fprintf(stderr, "Resident type=%u single-row batch populated the SSD cache\n", quant_type);
                    ok = 0;
                }
            }
            if (!ok || half[0] != half[1] || memcmp(ref, got, n * D * sizeof(float)) ||
                memcmp(ref_mid, got_mid, n * N * H *
                    (half[0] ? sizeof(uint16_t) : sizeof(float)))) {
                fprintf(stderr, "SSD batch mismatch tokens=%u quality=%d\n", n, quality);
                ok = 0;
            }
            if (c == 0 && (quant_type == 16 || !quality) &&
                ds4_gpu_stream_expert_cache_current_count() == 0) {
                fprintf(stderr, "SSD batch did not populate the expert cache\n");
                ok = 0;
            }
            for (size_t i = 0; i < n * D && ok; i++) if (!isfinite(got[i])) ok = 0;
        }
    }
    ds4_gpu_set_quality(false);
done:
    free(x); free(weights); free(ref); free(got); free(ref_mid); free(got_mid); free(ids);
    ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(it); ds4_gpu_tensor_free(wt);
    ds4_gpu_tensor_free(gate); ds4_gpu_tensor_free(up); ds4_gpu_tensor_free(mid);
    ds4_gpu_tensor_free(down); ds4_gpu_tensor_free(out);
    fprintf(stderr, "Metal SSD type=%u batch cache exact outputs: %s\n", quant_type, ok ? "PASS" : "FAIL");
    return ok;
}

static int check_tp_streaming(void *model, uint64_t bytes, uint64_t expert) {
    enum { MAX_T = 96, MAX_W = 3 };
    const uint64_t tensor = (uint64_t)E * expert;
    const uint64_t row = (uint64_t)(D / block_values) * block_bytes;
    const uint64_t down_row = (uint64_t)(H / block_values) * block_bytes;
    const size_t xb = (size_t)MAX_T * D * sizeof(float);
    const size_t mb = (size_t)MAX_T * N * H * sizeof(float);
    const size_t ob = (size_t)MAX_T * D * sizeof(float);
    const size_t ib = (size_t)MAX_T * N * sizeof(int32_t);
    float *x = malloc(xb), *weights = malloc(ib), *ref = malloc(ob), *acc = malloc(ob), *part = malloc(ob);
    int32_t *ids_mix = malloc(ib), *ids_r0 = malloc(ib);
    ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc(xb), *it = ds4_gpu_tensor_alloc(ib);
    ds4_gpu_tensor *wt = ds4_gpu_tensor_alloc(ib), *gate = ds4_gpu_tensor_alloc(mb);
    ds4_gpu_tensor *up = ds4_gpu_tensor_alloc(mb), *mid = ds4_gpu_tensor_alloc(mb);
    ds4_gpu_tensor *down = ds4_gpu_tensor_alloc((size_t)MAX_T * N * D * sizeof(float));
    ds4_gpu_tensor *out = ds4_gpu_tensor_alloc(ob);
    int ok = x && weights && ref && acc && part && ids_mix && ids_r0 &&
             xt && it && wt && gate && up && mid && down && out;
    if (!ok) goto done;
    for (int i = 0; i < MAX_T * D; i++) x[i] = ((int)(random_u32() % 101) - 50) / 64.0f;
    for (int t = 0; t < MAX_T; t++) {
        for (int k = 0; k < N; k++) {
            ids_mix[t * N + k] = (t * 29 + k * (E / N + 3)) % E;
            ids_r0[t * N + k] = k;
            weights[t * N + k] = (k + 1) / 36.0f;
        }
    }
    setenv("DS4_TP_NO_KEEPALIVE", "1", 1);
    ok = ds4_gpu_tensor_write(xt, 0, x, xb) && ds4_gpu_tensor_write(wt, 0, weights, ib);
    ds4_gpu_set_quality(false);
    ds4_gpu_set_ssd_streaming(true);
    ds4_gpu_set_streaming_expert_cache_budget((uint32_t)E);
    const uint32_t worlds[4] = { 2, 2, 3, 3 };
    const uint32_t u2[2] = { (uint32_t)(E / 3), (uint32_t)(E - E / 3) };
    const uint32_t u3[3] = { (uint32_t)(E / 4), (uint32_t)(E / 3), (uint32_t)(E - E / 4 - E / 3) };
    const uint32_t *share_tbl[4] = { NULL, u2, NULL, u3 };
    const uint32_t batch_ts[3] = { 2, 7, 32 };
    for (int mode = 0; mode < 2 && ok; mode++) {
        const int32_t *cur_ids = mode == 0 ? ids_mix : ids_r0;
        ok = ds4_gpu_tensor_write(it, 0, cur_ids, ib);
        if (!ok) break;
        ok = ds4_gpu_tensor_fill_f32(mid, NAN, (uint64_t)N * H) &&
             ds4_gpu_tensor_fill_f32(out, NAN, (uint64_t)D) &&
             ds4_gpu_begin_commands() &&
             ds4_gpu_routed_moe_one_tensor(
                 out, gate, up, mid, down, model, bytes, 0, tensor, 2 * tensor,
                 quant_type, quant_type, expert, row, expert, down_row, (uint32_t)D, (uint32_t)H, (uint32_t)D,
                 it, wt, (uint32_t)E, (uint32_t)N, 7.0f, xt, NULL, 3, true) &&
             ds4_gpu_end_commands() &&
             ds4_gpu_tensor_read(out, 0, ref, (uint64_t)D * sizeof(float));
        for (int cfg = 0; cfg < 4 && ok; cfg++) {
            const uint32_t W = worlds[cfg];
            ds4_gpu_tp_set_expert_shares(share_tbl[cfg], share_tbl[cfg] ? W : 0u);
            memset(acc, 0, (size_t)D * sizeof(float));
            for (uint32_t r = 0; r < W && ok; r++) {
                ds4_gpu_set_streaming_expert_cache_budget(0);
                ds4_gpu_set_streaming_expert_cache_budget((uint32_t)E);
                ok = ds4_gpu_tp_init(r, W, NULL, 0, 0, 0, NULL, NULL) &&
                     ds4_gpu_tensor_fill_f32(mid, NAN, (uint64_t)N * H) &&
                     ds4_gpu_tensor_fill_f32(out, NAN, (uint64_t)D) &&
                     ds4_gpu_begin_commands() &&
                     (mode == 0 || r == 0 ||
                      ds4_gpu_tensor_copy(out, 0, xt, 0, (uint64_t)D * sizeof(float))) &&
                     ds4_gpu_routed_moe_one_tensor(
                         out, gate, up, mid, down, model, bytes, 0, tensor, 2 * tensor,
                         quant_type, quant_type, expert, row, expert, down_row, (uint32_t)D, (uint32_t)H, (uint32_t)D,
                         it, wt, (uint32_t)E, (uint32_t)N, 7.0f, xt, NULL, 3, false) &&
                     ds4_gpu_end_commands() &&
                     ds4_gpu_tensor_read(out, 0, part, (uint64_t)D * sizeof(float));
                if (ok && mode == 1 && r > 0) {
                    if (ds4_gpu_stream_expert_cache_current_count() != 0) ok = 0;
                    for (int i = 0; i < D && ok; i++) if (part[i] != 0.0f) ok = 0;
                    float added[256];
                    ok = ok && ds4_gpu_tensor_fill_f32(out, NAN, (uint64_t)D) &&
                         ds4_gpu_begin_commands() &&
                         ds4_gpu_routed_moe_one_tensor(
                             out, gate, up, mid, down, model, bytes, 0, tensor, 2 * tensor,
                             quant_type, quant_type, expert, row, expert, down_row, (uint32_t)D, (uint32_t)H, (uint32_t)D,
                             it, wt, (uint32_t)E, (uint32_t)N, 7.0f, xt, xt, 3, false) &&
                         ds4_gpu_end_commands() &&
                         ds4_gpu_tensor_read(out, 0, added, (uint64_t)D * sizeof(float));
                    for (int i = 0; i < D && ok; i++) if (added[i] != x[i]) ok = 0;
                }
                ds4_gpu_tp_shutdown();
                for (int i = 0; i < D && ok; i++) acc[i] += part[i];
            }
            ds4_gpu_tp_set_expert_shares(NULL, 0);
            for (int i = 0; i < D && ok; i++) {
                if (!isfinite(acc[i]) || fabsf(acc[i] - ref[i]) > 1e-4f * (1.0f + fabsf(ref[i]))) {
                    fprintf(stderr, "SSD+TP decode mismatch type=%u mode=%d W=%u cfg=%d i=%d ref=%g got=%g\n",
                            quant_type, mode, W, cfg, i, ref[i], acc[i]);
                    ok = 0;
                }
            }
        }
        for (int bi = 0; bi < (mode == 0 ? 3 : 1) && ok; bi++) {
            const uint32_t T = batch_ts[bi];
            bool half = false;
            ok = ds4_gpu_tensor_fill_f32(mid, NAN, (uint64_t)T * N * H) &&
                 ds4_gpu_tensor_fill_f32(out, NAN, (uint64_t)T * D) &&
                 ds4_gpu_begin_commands() &&
                 ds4_gpu_routed_moe_batch_tensor(
                     out, gate, up, mid, down, model, bytes, 0, tensor, 2 * tensor,
                     quant_type, quant_type, expert, row, expert, down_row, (uint32_t)D, (uint32_t)H, (uint32_t)D,
                     it, wt, (uint32_t)E, (uint32_t)N, 7.0f, xt, 4, T, &half, true) &&
                 ds4_gpu_end_commands() &&
                 ds4_gpu_tensor_read(out, 0, ref, (uint64_t)T * D * sizeof(float));
            for (int cfg = 0; cfg < 4 && ok; cfg++) {
                const uint32_t W = worlds[cfg];
                ds4_gpu_tp_set_expert_shares(share_tbl[cfg], share_tbl[cfg] ? W : 0u);
                memset(acc, 0, (size_t)T * D * sizeof(float));
                for (uint32_t r = 0; r < W && ok; r++) {
                    bool rhalf = false;
                    ds4_gpu_set_streaming_expert_cache_budget(0);
                    ds4_gpu_set_streaming_expert_cache_budget((uint32_t)E);
                    ok = ds4_gpu_tp_init(r, W, NULL, 0, 0, 0, NULL, NULL) &&
                         ds4_gpu_tensor_fill_f32(mid, NAN, (uint64_t)T * N * H) &&
                         ds4_gpu_tensor_fill_f32(out, NAN, (uint64_t)T * D) &&
                         ds4_gpu_begin_commands() &&
                         ds4_gpu_routed_moe_batch_tensor(
                             out, gate, up, mid, down, model, bytes, 0, tensor, 2 * tensor,
                             quant_type, quant_type, expert, row, expert, down_row, (uint32_t)D, (uint32_t)H, (uint32_t)D,
                             it, wt, (uint32_t)E, (uint32_t)N, 7.0f, xt, 4, T, &rhalf, false) &&
                         ds4_gpu_end_commands() &&
                         ds4_gpu_tensor_read(out, 0, part, (uint64_t)T * D * sizeof(float));
                    if (ok && mode == 1 && r > 0) {
                        if (ds4_gpu_stream_expert_cache_current_count() != 0) ok = 0;
                        for (uint64_t i = 0; i < (uint64_t)T * D && ok; i++) if (part[i] != 0.0f) ok = 0;
                    }
                    ds4_gpu_tp_shutdown();
                    for (uint64_t i = 0; i < (uint64_t)T * D && ok; i++) acc[i] += part[i];
                }
                ds4_gpu_tp_set_expert_shares(NULL, 0);
                for (uint64_t i = 0; i < (uint64_t)T * D && ok; i++) {
                    if (!isfinite(acc[i]) || fabsf(acc[i] - ref[i]) > 1e-3f * (1.0f + fabsf(ref[i]))) {
                        fprintf(stderr, "SSD+TP batch mismatch type=%u mode=%d T=%u W=%u cfg=%d i=%llu ref=%g got=%g\n",
                                quant_type, mode, T, W, cfg, (unsigned long long)i, ref[i], acc[i]);
                        ok = 0;
                    }
                }
            }
        }
        if (quant_type == 12 && ok) {
            ok = ds4_gpu_tensor_fill_f32(mid, NAN, (uint64_t)N * H) &&
                 ds4_gpu_tensor_fill_f32(out, NAN, (uint64_t)D) &&
                 ds4_gpu_begin_commands() &&
                 ds4_gpu_core_moe_pair_one_tensor(
                     out, mid, model, bytes, 0, tensor, 2 * tensor,
                     quant_type, quant_type, quant_type, expert, row, expert, row, expert, down_row,
                     (uint32_t)D, (uint32_t)H, (uint32_t)D, it, wt, (uint32_t)E, (uint32_t)N, 7.0f, 5, xt, true) &&
                 ds4_gpu_end_commands() &&
                 ds4_gpu_tensor_read(out, 0, ref, (uint64_t)D * sizeof(float));
            for (int cfg = 0; cfg < 4 && ok; cfg++) {
                const uint32_t W = worlds[cfg];
                ds4_gpu_tp_set_expert_shares(share_tbl[cfg], share_tbl[cfg] ? W : 0u);
                memset(acc, 0, (size_t)D * sizeof(float));
                for (uint32_t r = 0; r < W && ok; r++) {
                    ds4_gpu_set_streaming_expert_cache_budget(0);
                    ds4_gpu_set_streaming_expert_cache_budget((uint32_t)E);
                    ok = ds4_gpu_tp_init(r, W, NULL, 0, 0, 0, NULL, NULL) &&
                         ds4_gpu_tensor_fill_f32(mid, NAN, (uint64_t)N * H) &&
                         ds4_gpu_tensor_fill_f32(out, NAN, (uint64_t)D) &&
                         ds4_gpu_begin_commands() &&
                         (mode == 0 || r == 0 ||
                          ds4_gpu_tensor_copy(out, 0, xt, 0, (uint64_t)D * sizeof(float))) &&
                         ds4_gpu_core_moe_pair_one_tensor(
                             out, mid, model, bytes, 0, tensor, 2 * tensor,
                             quant_type, quant_type, quant_type, expert, row, expert, row, expert, down_row,
                             (uint32_t)D, (uint32_t)H, (uint32_t)D, it, wt, (uint32_t)E, (uint32_t)N, 7.0f, 5, xt, false) &&
                         ds4_gpu_end_commands() &&
                         ds4_gpu_tensor_read(out, 0, part, (uint64_t)D * sizeof(float));
                    if (ok && mode == 1 && r > 0) {
                        if (ds4_gpu_stream_expert_cache_current_count() != 0) ok = 0;
                        for (int i = 0; i < D && ok; i++) if (part[i] != 0.0f) ok = 0;
                    }
                    ds4_gpu_tp_shutdown();
                    for (int i = 0; i < D && ok; i++) acc[i] += part[i];
                }
                ds4_gpu_tp_set_expert_shares(NULL, 0);
                for (int i = 0; i < D && ok; i++) {
                    if (!isfinite(acc[i]) || fabsf(acc[i] - ref[i]) > 1e-4f * (1.0f + fabsf(ref[i]))) {
                        fprintf(stderr, "SSD+TP pair decode mismatch mode=%d W=%u cfg=%d i=%d ref=%g got=%g\n",
                                mode, W, cfg, i, ref[i], acc[i]);
                        ok = 0;
                    }
                }
            }
            const uint32_t pair_ts[3] = { 2, 32, 96 };
            for (int bi = 0; bi < (mode == 0 ? 3 : 1) && ok; bi++) {
                const uint32_t T = pair_ts[bi];
                ok = ds4_gpu_tensor_fill_f32(mid, NAN, (uint64_t)T * N * H) &&
                     ds4_gpu_tensor_fill_f32(out, NAN, (uint64_t)T * D) &&
                     ds4_gpu_begin_commands() &&
                     ds4_gpu_core_moe_pair_batch_tensor(
                         out, mid, model, bytes, 0, tensor, 2 * tensor,
                         quant_type, quant_type, quant_type, expert, row, expert, row, expert, down_row,
                         (uint32_t)D, (uint32_t)H, (uint32_t)D, it, wt, (uint32_t)E, (uint32_t)N, 7.0f, 5, xt,
                         T, (uint32_t)N * (uint32_t)H, true, DS4_GPU_MOE_SUM_F32) &&
                     ds4_gpu_end_commands() &&
                     ds4_gpu_tensor_read(out, 0, ref, (uint64_t)T * D * sizeof(float));
                for (int cfg = 0; cfg < 4 && ok; cfg++) {
                    const uint32_t W = worlds[cfg];
                    ds4_gpu_tp_set_expert_shares(share_tbl[cfg], share_tbl[cfg] ? W : 0u);
                    memset(acc, 0, (size_t)T * D * sizeof(float));
                    for (uint32_t r = 0; r < W && ok; r++) {
                        ds4_gpu_set_streaming_expert_cache_budget(0);
                        ds4_gpu_set_streaming_expert_cache_budget((uint32_t)E);
                        ok = ds4_gpu_tp_init(r, W, NULL, 0, 0, 0, NULL, NULL) &&
                             ds4_gpu_tensor_fill_f32(mid, NAN, (uint64_t)T * N * H) &&
                             ds4_gpu_tensor_fill_f32(out, NAN, (uint64_t)T * D) &&
                             ds4_gpu_begin_commands() &&
                             ds4_gpu_core_moe_pair_batch_tensor(
                                 out, mid, model, bytes, 0, tensor, 2 * tensor,
                                 quant_type, quant_type, quant_type, expert, row, expert, row, expert, down_row,
                                 (uint32_t)D, (uint32_t)H, (uint32_t)D, it, wt, (uint32_t)E, (uint32_t)N, 7.0f, 5, xt,
                                 T, (uint32_t)N * (uint32_t)H, false, DS4_GPU_MOE_SUM_F32) &&
                             ds4_gpu_end_commands() &&
                             ds4_gpu_tensor_read(out, 0, part, (uint64_t)T * D * sizeof(float));
                        if (ok && mode == 1 && r > 0) {
                            if (ds4_gpu_stream_expert_cache_current_count() != 0) ok = 0;
                            for (uint64_t i = 0; i < (uint64_t)T * D && ok; i++) if (part[i] != 0.0f) ok = 0;
                        }
                        ds4_gpu_tp_shutdown();
                        for (uint64_t i = 0; i < (uint64_t)T * D && ok; i++) acc[i] += part[i];
                    }
                    ds4_gpu_tp_set_expert_shares(NULL, 0);
                    for (uint64_t i = 0; i < (uint64_t)T * D && ok; i++) {
                        if (!isfinite(acc[i]) || fabsf(acc[i] - ref[i]) > 1e-3f * (1.0f + fabsf(ref[i]))) {
                            fprintf(stderr, "SSD+TP pair batch mismatch mode=%d T=%u W=%u cfg=%d i=%llu ref=%g got=%g\n",
                                    mode, T, W, cfg, (unsigned long long)i, ref[i], acc[i]);
                            ok = 0;
                        }
                    }
                }
            }
        }
    }
done:
    ds4_gpu_tp_set_expert_shares(NULL, 0);
    free(x); free(weights); free(ref); free(acc); free(part); free(ids_mix); free(ids_r0);
    ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(it); ds4_gpu_tensor_free(wt);
    ds4_gpu_tensor_free(gate); ds4_gpu_tensor_free(up); ds4_gpu_tensor_free(mid);
    ds4_gpu_tensor_free(down); ds4_gpu_tensor_free(out);
    fprintf(stderr, "Metal SSD+TP type=%u N=2..3 even+uneven+empty exact outputs: %s\n", quant_type, ok ? "PASS" : "FAIL");
    return ok;
}

static int check_tp_streaming_iq2_q2(void *orig_model, uint64_t orig_bytes, uint64_t orig_expert, int orig_fd) {
    enum { K = 6, MAX_T = 16 };
    const uint64_t gate_row = (uint64_t)(D / 256) * sizeof(iq2_block);
    const uint64_t down_row = (uint64_t)(H / 256) * sizeof(q2_block);
    const uint64_t gate_exp = (uint64_t)H * gate_row;
    const uint64_t down_exp = (uint64_t)D * down_row;
    const uint64_t gate_tensor = (uint64_t)E * gate_exp;
    const uint64_t down_tensor = (uint64_t)E * down_exp;
    const uint64_t bytes = 2 * gate_tensor + down_tensor;
    FILE *file = tmpfile();
    if (!file || ftruncate(fileno(file), (off_t)bytes) != 0) {
        if (file) fclose(file);
        return 0;
    }
    uint8_t *model = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fileno(file), 0);
    if (model == MAP_FAILED) {
        fclose(file);
        return 0;
    }
    const size_t gate_blocks = (size_t)((2 * gate_tensor) / sizeof(iq2_block));
    for (size_t i = 0; i < gate_blocks; i++) {
        iq2_block *b = (iq2_block *)model + i;
        b->d = 0x1400;
        for (size_t j = 0; j < sizeof(b->qs); j++) b->qs[j] = (uint8_t)random_u32();
    }
    const size_t down_blocks = (size_t)(down_tensor / sizeof(q2_block));
    q2_block *dbase = (q2_block *)(model + 2 * gate_tensor);
    for (size_t i = 0; i < down_blocks; i++) {
        q2_block *b = dbase + i;
        b->d = 0x1400;
        b->dmin = 0x1000;
        for (size_t j = 0; j < sizeof(b->scales); j++) b->scales[j] = (uint8_t)random_u32();
        for (size_t j = 0; j < sizeof(b->qs); j++) b->qs[j] = (uint8_t)random_u32();
    }
    model = remap_readonly(model, bytes, fileno(file));
    if (model == MAP_FAILED) {
        fclose(file);
        return 0;
    }
    const size_t xb = (size_t)MAX_T * D * sizeof(float);
    const size_t mb = (size_t)MAX_T * K * H * sizeof(float);
    const size_t ob = (size_t)MAX_T * D * sizeof(float);
    const size_t ib = (size_t)MAX_T * K * sizeof(int32_t);
    float *x = malloc(xb), *weights = malloc(ib), *ref = malloc(ob), *acc = malloc(ob), *part = malloc(ob);
    int32_t *ids_mix = malloc(ib), *ids_r0 = malloc(ib);
    ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc(xb), *it = ds4_gpu_tensor_alloc(ib);
    ds4_gpu_tensor *wt = ds4_gpu_tensor_alloc(ib), *gate = ds4_gpu_tensor_alloc(mb);
    ds4_gpu_tensor *up = ds4_gpu_tensor_alloc(mb), *mid = ds4_gpu_tensor_alloc(mb);
    ds4_gpu_tensor *down = ds4_gpu_tensor_alloc((size_t)MAX_T * K * D * sizeof(float));
    ds4_gpu_tensor *out = ds4_gpu_tensor_alloc(ob);
    int ok = x && weights && ref && acc && part && ids_mix && ids_r0 &&
             xt && it && wt && gate && up && mid && down && out;
    if (!ok) goto done;
    ds4_gpu_set_streaming_expert_cache_budget(0);
    ds4_gpu_set_streaming_expert_cache_expert_bytes(2 * gate_exp + down_exp);
    ok = ds4_gpu_set_model_map(model, bytes) && ds4_gpu_set_model_fd(fileno(file));
    for (int i = 0; i < MAX_T * D; i++) x[i] = ((int)(random_u32() % 101) - 50) / 64.0f;
    for (int t = 0; t < MAX_T; t++) {
        for (int k = 0; k < K; k++) {
            ids_mix[t * K + k] = (t * 23 + k * (E / K + 3)) % E;
            ids_r0[t * K + k] = k;
            weights[t * K + k] = (k + 1) / 21.0f;
        }
    }
    ok = ok && ds4_gpu_tensor_write(xt, 0, x, xb) && ds4_gpu_tensor_write(wt, 0, weights, ib);
    ds4_gpu_set_quality(false);
    ds4_gpu_set_ssd_streaming(true);
    ds4_gpu_set_streaming_expert_cache_budget((uint32_t)E);
    const uint32_t worlds[2] = { 2, 3 };
    for (int mode = 0; mode < 2 && ok; mode++) {
        ok = ds4_gpu_tensor_write(it, 0, mode == 0 ? ids_mix : ids_r0, ib);
        if (!ok) break;
        ok = ds4_gpu_tensor_fill_f32(mid, NAN, (uint64_t)K * H) &&
             ds4_gpu_tensor_fill_f32(out, NAN, (uint64_t)D) &&
             ds4_gpu_begin_commands() &&
             ds4_gpu_routed_moe_one_tensor(
                 out, gate, up, mid, down, model, bytes, 0, gate_tensor, 2 * gate_tensor,
                 16, 10, gate_exp, gate_row, down_exp, down_row, (uint32_t)D, (uint32_t)H, (uint32_t)D,
                 it, wt, (uint32_t)E, K, 7.0f, xt, NULL, 6, true) &&
             ds4_gpu_end_commands() &&
             ds4_gpu_tensor_read(out, 0, ref, (uint64_t)D * sizeof(float));
        for (int wi = 0; wi < 2 && ok; wi++) {
            const uint32_t W = worlds[wi];
            memset(acc, 0, (size_t)D * sizeof(float));
            for (uint32_t r = 0; r < W && ok; r++) {
                ds4_gpu_set_streaming_expert_cache_budget(0);
                ds4_gpu_set_streaming_expert_cache_budget((uint32_t)E);
                ok = ds4_gpu_tp_init(r, W, NULL, 0, 0, 0, NULL, NULL) &&
                     ds4_gpu_tensor_fill_f32(mid, NAN, (uint64_t)K * H) &&
                     ds4_gpu_tensor_fill_f32(out, NAN, (uint64_t)D) &&
                     ds4_gpu_begin_commands() &&
                     (mode == 0 || r == 0 ||
                      ds4_gpu_tensor_copy(out, 0, xt, 0, (uint64_t)D * sizeof(float))) &&
                     ds4_gpu_routed_moe_one_tensor(
                         out, gate, up, mid, down, model, bytes, 0, gate_tensor, 2 * gate_tensor,
                         16, 10, gate_exp, gate_row, down_exp, down_row, (uint32_t)D, (uint32_t)H, (uint32_t)D,
                         it, wt, (uint32_t)E, K, 7.0f, xt, NULL, 6, false) &&
                     ds4_gpu_end_commands() &&
                     ds4_gpu_tensor_read(out, 0, part, (uint64_t)D * sizeof(float));
                if (ok && mode == 1 && r > 0) {
                    if (ds4_gpu_stream_expert_cache_current_count() != 0) ok = 0;
                    for (int i = 0; i < D && ok; i++) if (part[i] != 0.0f) ok = 0;
                }
                ds4_gpu_tp_shutdown();
                for (int i = 0; i < D && ok; i++) acc[i] += part[i];
            }
            for (int i = 0; i < D && ok; i++) {
                if (!isfinite(acc[i]) || fabsf(acc[i] - ref[i]) > 1e-4f * (1.0f + fabsf(ref[i]))) {
                    fprintf(stderr, "SSD+TP IQ2+Q2 decode mismatch mode=%d W=%u i=%d ref=%g got=%g\n",
                            mode, W, i, ref[i], acc[i]);
                    ok = 0;
                }
            }
        }
        bool half = false;
        const uint32_t T = 16;
        ok = ok && ds4_gpu_tensor_fill_f32(mid, NAN, (uint64_t)T * K * H) &&
             ds4_gpu_tensor_fill_f32(out, NAN, (uint64_t)T * D) &&
             ds4_gpu_begin_commands() &&
             ds4_gpu_routed_moe_batch_tensor(
                 out, gate, up, mid, down, model, bytes, 0, gate_tensor, 2 * gate_tensor,
                 16, 10, gate_exp, gate_row, down_exp, down_row, (uint32_t)D, (uint32_t)H, (uint32_t)D,
                 it, wt, (uint32_t)E, K, 7.0f, xt, 7, T, &half, true) &&
             ds4_gpu_end_commands() &&
             ds4_gpu_tensor_read(out, 0, ref, (uint64_t)T * D * sizeof(float));
        for (int wi = 0; wi < 2 && ok; wi++) {
            const uint32_t W = worlds[wi];
            memset(acc, 0, (size_t)T * D * sizeof(float));
            for (uint32_t r = 0; r < W && ok; r++) {
                bool rhalf = false;
                ds4_gpu_set_streaming_expert_cache_budget(0);
                ds4_gpu_set_streaming_expert_cache_budget((uint32_t)E);
                ok = ds4_gpu_tp_init(r, W, NULL, 0, 0, 0, NULL, NULL) &&
                     ds4_gpu_tensor_fill_f32(mid, NAN, (uint64_t)T * K * H) &&
                     ds4_gpu_tensor_fill_f32(out, NAN, (uint64_t)T * D) &&
                     ds4_gpu_begin_commands() &&
                     ds4_gpu_routed_moe_batch_tensor(
                         out, gate, up, mid, down, model, bytes, 0, gate_tensor, 2 * gate_tensor,
                         16, 10, gate_exp, gate_row, down_exp, down_row, (uint32_t)D, (uint32_t)H, (uint32_t)D,
                         it, wt, (uint32_t)E, K, 7.0f, xt, 7, T, &rhalf, false) &&
                     ds4_gpu_end_commands() &&
                     ds4_gpu_tensor_read(out, 0, part, (uint64_t)T * D * sizeof(float));
                if (ok && mode == 1 && r > 0) {
                    if (ds4_gpu_stream_expert_cache_current_count() != 0) ok = 0;
                    for (uint64_t i = 0; i < (uint64_t)T * D && ok; i++) if (part[i] != 0.0f) ok = 0;
                }
                ds4_gpu_tp_shutdown();
                for (uint64_t i = 0; i < (uint64_t)T * D && ok; i++) acc[i] += part[i];
            }
            for (uint64_t i = 0; i < (uint64_t)T * D && ok; i++) {
                if (!isfinite(acc[i]) || fabsf(acc[i] - ref[i]) > 1e-3f * (1.0f + fabsf(ref[i]))) {
                    fprintf(stderr, "SSD+TP IQ2+Q2 batch mismatch mode=%d W=%u i=%llu ref=%g got=%g\n",
                            mode, W, (unsigned long long)i, ref[i], acc[i]);
                    ok = 0;
                }
            }
        }
    }
done:
    ds4_gpu_set_streaming_expert_cache_budget(0);
    ds4_gpu_set_streaming_expert_cache_expert_bytes(orig_expert * 3);
    ds4_gpu_set_model_map(orig_model, orig_bytes);
    ds4_gpu_set_model_fd(orig_fd);
    free(x); free(weights); free(ref); free(acc); free(part); free(ids_mix); free(ids_r0);
    ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(it); ds4_gpu_tensor_free(wt);
    ds4_gpu_tensor_free(gate); ds4_gpu_tensor_free(up); ds4_gpu_tensor_free(mid);
    ds4_gpu_tensor_free(down); ds4_gpu_tensor_free(out);
    munmap(model, bytes);
    fclose(file);
    fprintf(stderr, "Metal SSD+TP IQ2+Q2 N=2..3 exact outputs: %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

static uint64_t memory_footprint(void) {
    task_vm_info_data_t info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &count) != KERN_SUCCESS)
        return UINT64_MAX;
    return info.phys_footprint;
}

static int check_seed_release(void *model, uint64_t bytes, uint64_t expert) {
    int32_t ids[E];
    for (int i = 0; i < E; i++) ids[i] = i;
    const ds4_gpu_stream_expert_table table = {
        .model_map = model, .model_size = bytes, .layer = 3, .n_total_expert = E,
        .gate_offset = 0, .up_offset = E * expert, .down_offset = 2 * E * expert,
        .gate_expert_bytes = expert, .down_expert_bytes = expert,
    };
    uint64_t baseline = 0;
    for (unsigned pass = 0; pass < 10; pass++) {
        ds4_gpu_set_streaming_expert_cache_budget(E);
        const int began = ds4_gpu_begin_commands();
        const int seeded = began && ds4_gpu_stream_expert_cache_seed_experts_gpu_copy(&table, ids, NULL, E);
        const int ended = seeded && ds4_gpu_end_commands();
        const uint32_t held = ds4_gpu_stream_expert_cache_current_count();
        if (!ended || held != (uint32_t)E) {
            fprintf(stderr, "seed/release %u: begin=%d seed=%d end=%d held=%u\n",
                    pass, began, seeded, ended, held);
            return 0;
        }
        ds4_gpu_set_streaming_expert_cache_budget(0);
        const uint32_t released = ds4_gpu_stream_expert_cache_current_count();
        if (released != 0) {
            fprintf(stderr, "seed/release %u: released count %u\n", pass, released);
            return 0;
        }
        ds4_gpu_synchronize();
        const uint64_t footprint = memory_footprint();
        if (footprint == UINT64_MAX) {
            fprintf(stderr, "seed/release %u: no footprint\n", pass);
            return 0;
        }
        if (pass == 1) baseline = footprint;
        fprintf(stderr, "Metal SSD seed/release %u: %.2f MiB footprint\n",
                pass, footprint / 1048576.0);
        const uint64_t limit = baseline + 3 * bytes + (UINT64_C(32) << 20);
        uint64_t settled = footprint;
        for (int retry = 0; pass > 1 && settled > limit && retry < 5; retry++) {
            usleep(200000);
            ds4_gpu_synchronize();
            settled = memory_footprint();
        }
        if (pass > 1 && settled > limit) {
            fprintf(stderr, "Metal SSD seed/release retains discarded buffers (%.2f MiB after a second)\n",
                    settled / 1048576.0);
            return 0;
        }
    }
    return 1;
}

enum { HY4_EXPERTS = 512, HY4_TOPK = 16, HY4_LAT = 1536, HY4_POOL = 64, HY4_COUNTS = 8 };

static uint64_t hy4_block_bytes(uint32_t type) {
    return type == 8 ? 34 : type == 12 ? 144 : type == 14 ? 210 : 0;
}

static uint64_t hy4_row_bytes(uint32_t type) {
    return (uint64_t)HY4_LAT / (type == 8 ? 32u : 256u) * hy4_block_bytes(type);
}

static void hy4_fill(uint8_t *p, uint64_t bytes, uint32_t type) {
    const uint64_t block = hy4_block_bytes(type);
    const uint16_t d = 0x1400, dmin = 0x1000;
    for (uint64_t at = 0; at + block <= bytes; at += block) {
        uint8_t *q = p + at;
        for (uint64_t i = 0; i < block; i++) q[i] = (uint8_t)random_u32();
        if (type == 14) {
            for (int i = 0; i < 16; i++) q[192 + i] = (uint8_t)((int)(random_u32() % 64u) - 32);
            memcpy(q + 208, &d, sizeof(d));
        } else {
            memcpy(q, &d, sizeof(d));
            if (type != 8) memcpy(q + 2, &dmin, sizeof(dmin));
        }
    }
}

static int pwrite_all(int fd, const void *buf, size_t len, off_t off) {
    const uint8_t *p = (const uint8_t *)buf;
    while (len > 0) {
        const ssize_t n = pwrite(fd, p, len, off);
        if (n < 0) {
            if (errno == EINTR) continue;
            return 0;
        }
        if (n == 0) return 0;
        p += (size_t)n;
        off += (off_t)n;
        len -= (size_t)n;
    }
    return 1;
}

typedef struct { uint32_t gate, down; } hy4_layer;

static int check_hy4_layout(const hy4_layer *layer) {
    const char *const disable_addr = "DS4_METAL_DISABLE_EXACT_STREAMING_EXPERT_ADDR";
    if (getenv(disable_addr) || getenv("DS4_METAL_DISABLE_STREAMING_EXPERT_ADDR_TABLE")) {
        fprintf(stderr, "HY4 SSD fixture requires the expert address arm enabled at startup\n");
        return 0;
    }
    static const uint32_t counts[HY4_COUNTS] = {1, 2, 7, 16, 33, 95, 96, 128};
    static const uint32_t budgets[2] = {HY4_POOL, 1024};
    enum { TMAX = 128, LAYERS = 2 };
    const uint64_t L = HY4_LAT, K = HY4_TOPK;
    uint64_t gate_row[LAYERS], gate_expert[LAYERS], down_row[LAYERS], down_expert[LAYERS];
    const uint64_t page = (uint64_t)getpagesize(), dense_offset = 0, resident_offset = page;
    uint64_t gate_off[LAYERS], up_off[LAYERS], down_off[LAYERS], bytes = resident_offset + 32, slot = 0;
    uint64_t max_tensor = 0;
    for (uint32_t l = 0; l < LAYERS; l++) {
        gate_row[l] = hy4_row_bytes(layer[l].gate);
        gate_expert[l] = gate_row[l] * L;
        down_row[l] = hy4_row_bytes(layer[l].down);
        down_expert[l] = down_row[l] * L;
        gate_off[l] = bytes;
        up_off[l] = gate_off[l] + HY4_EXPERTS * gate_expert[l];
        down_off[l] = up_off[l] + HY4_EXPERTS * gate_expert[l];
        bytes = down_off[l] + HY4_EXPERTS * down_expert[l];
        const uint64_t tensor = HY4_EXPERTS * (gate_expert[l] > down_expert[l] ? gate_expert[l] : down_expert[l]);
        if (tensor > max_tensor) max_tensor = tensor;
        if (2u * gate_expert[l] + down_expert[l] > slot) slot = 2u * gate_expert[l] + down_expert[l];
    }
    FILE *file = tmpfile();
    if (!file) return 0;
    if (ftruncate(fileno(file), (off_t)bytes)) { fclose(file); return 0; }
    uint8_t *model = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (model == MAP_FAILED) { fclose(file); return 0; }
    int32_t pool[HY4_POOL];
    int wrote_ok = 1;
    for (int k = 0; k < HY4_POOL && wrote_ok; k++) {
        pool[k] = k == 3 ? HY4_EXPERTS - 1 : (k * 37 + 11) % HY4_EXPERTS;
        for (uint32_t l = 0; l < LAYERS && wrote_ok; l++) {
            const uint64_t go = gate_off[l] + (uint64_t)pool[k] * gate_expert[l];
            const uint64_t uo = up_off[l] + (uint64_t)pool[k] * gate_expert[l];
            const uint64_t doff = down_off[l] + (uint64_t)pool[k] * down_expert[l];
            hy4_fill(model + go, gate_expert[l], layer[l].gate);
            hy4_fill(model + uo, gate_expert[l], layer[l].gate);
            hy4_fill(model + doff, down_expert[l], layer[l].down);
            wrote_ok = pwrite_all(fileno(file), model + go, (size_t)gate_expert[l], (off_t)go) &&
                       pwrite_all(fileno(file), model + uo, (size_t)gate_expert[l], (off_t)uo) &&
                       pwrite_all(fileno(file), model + doff, (size_t)down_expert[l], (off_t)doff);
        }
    }
    if (!wrote_ok || mprotect(model, bytes, PROT_READ) != 0) {
        munmap(model, bytes);
        fclose(file);
        return 0;
    }
    if (!ds4_gpu_init()) { munmap(model, bytes); fclose(file); return 0; }
    const size_t xb = TMAX * L * sizeof(float), sb = TMAX * K * sizeof(int32_t);
    const size_t exact_row = ds4_moe_exact_compact_row_bytes(HY4_LAT), mid_slot = L * sizeof(float);
    const size_t mb = TMAX * K * mid_slot, ob = TMAX * exact_row;
    float *x = malloc(xb), *w = malloc(sb);
    int32_t *sel = malloc(sb);
    uint8_t *ref_out[HY4_COUNTS][LAYERS] = {{NULL}}, *ref_mid[HY4_COUNTS][LAYERS] = {{NULL}};
    enum { COMPARE_ROWS = 2 };
    float fp_out[LAYERS][COMPARE_ROWS * HY4_LAT], *fp_mid[LAYERS] = {NULL};
    uint8_t *got_out = malloc(ob), *got_mid = malloc(mb);
    ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc(xb), *st = ds4_gpu_tensor_alloc(sb), *wt = ds4_gpu_tensor_alloc(sb);
    ds4_gpu_tensor *mid = ds4_gpu_tensor_alloc(mb), *out = ds4_gpu_tensor_alloc(ob);
    ds4_gpu_set_quality(false);
    ds4_gpu_set_ssd_streaming(false);
    int ok = x && w && sel && got_out && got_mid &&
             xt && st && wt && mid && out &&
             ds4_gpu_set_model_map_range(model, bytes, resident_offset, bytes - resident_offset, max_tensor) &&
             ds4_gpu_set_model_fd(fileno(file));
    for (uint64_t i = 0; ok && i < TMAX * L; i++) x[i] = (float)((double)random_u32() / 4294967296.0 - 0.5);
    for (uint64_t i = 0; ok && i < TMAX * K; i++) w[i] = 0.02f + (float)(random_u32() % 1000u) / 10000.0f;
    ok = ok && ds4_gpu_tensor_write(xt, 0, x, xb) && ds4_gpu_tensor_write(wt, 0, w, sb);
#define HY4_SELECT(c) \
    do { \
        for (uint64_t t = 0; t < TMAX; t++) \
            for (uint64_t k = 0; k < K; k++) \
                sel[t * K + k] = pool[((c) * 11u + t * 5u + k * 3u) % HY4_POOL]; \
    } while (0)
#define HY4_PAIR_ARGS(l, rows) \
    out, mid, model, bytes, gate_off[l], up_off[l], down_off[l], layer[l].gate, layer[l].gate, layer[l].down, \
    gate_expert[l], gate_row[l], gate_expert[l], gate_row[l], down_expert[l], down_row[l], HY4_LAT, HY4_LAT, \
    HY4_LAT, st, wt, HY4_EXPERTS, HY4_TOPK, 10.0f, 3u + (l), xt, (rows), HY4_TOPK * HY4_LAT
#define HY4_RUN(l, rows, tiles, dst_out, dst_mid) \
    (ds4_gpu_tensor_write(st, 0, sel, (uint64_t)(rows) * K * sizeof(*sel)) && \
     ds4_gpu_tensor_fill_f32(mid, NAN, (rows) * K * L) && \
     ds4_gpu_tensor_fill_f32(out, NAN, (rows) * exact_row / sizeof(float)) && \
     ds4_gpu_begin_commands() && \
     ((tiles) ? ds4_gpu_core_moe_pair_batch_tiles_tensor(HY4_PAIR_ARGS(l, rows), false, DS4_GPU_MOE_SUM_COMPACT) : \
                ds4_gpu_core_moe_pair_batch_tensor(HY4_PAIR_ARGS(l, rows), false, DS4_GPU_MOE_SUM_COMPACT)) && \
     ds4_gpu_end_commands() && \
     ds4_gpu_tensor_read(out, 0, (dst_out), (uint64_t)(rows) * exact_row) && \
     ds4_gpu_tensor_read(mid, 0, (dst_mid), (uint64_t)(rows) * K * L * sizeof(float)))
#define HY4_REGISTERED(l) \
    ds4_gpu_core_moe_expert_ranges_registered(model, bytes, \
        (const uint64_t[]){gate_off[l], up_off[l], down_off[l]}, \
        (const uint64_t[]){gate_expert[l], gate_expert[l], down_expert[l]}, HY4_EXPERTS)
    for (uint32_t l = 0; ok && l < LAYERS; l++) ok = HY4_REGISTERED(l);
    for (uint32_t c = 0; ok && c < HY4_COUNTS; c++) {
        HY4_SELECT(c);
        for (uint32_t l = 0; ok && l < LAYERS; l++) {
            const uint32_t T = counts[c];
            ref_out[c][l] = malloc((size_t)T * exact_row);
            ref_mid[c][l] = malloc((size_t)T * K * L * sizeof(float));
            ok = ref_out[c][l] && ref_mid[c][l] && HY4_RUN(l, T, false, ref_out[c][l], ref_mid[c][l]);
            uint8_t any = 0;
            for (size_t i = 0; ok && i < T * exact_row; i++) any |= ref_out[c][l][i];
            if (ok && !any) {
                fprintf(stderr, "HY4 resident pairs gave all zeros (gate=%u down=%u tokens=%u)\n",
                        layer[l].gate, layer[l].down, T);
                ok = 0;
            }
            if (ok && ds4_gpu_stream_expert_cache_current_count() != 0) {
                fprintf(stderr, "HY4 resident pairs touched the SSD cache\n");
                ok = 0;
            }
        }
    }
    if (ok) HY4_SELECT(0u);
    ok = ok && ds4_gpu_tensor_write(st, 0, sel, COMPARE_ROWS * K * sizeof(*sel));
    for (uint32_t l = 0; ok && l < LAYERS; l++) {
        fp_mid[l] = malloc(COMPARE_ROWS * K * mid_slot);
        ok = fp_mid[l] && ds4_gpu_tensor_fill_f32(out, NAN, COMPARE_ROWS * L) &&
             ds4_gpu_tensor_fill_f32(mid, NAN, COMPARE_ROWS * K * L) && ds4_gpu_begin_commands();
        for (uint32_t r = 0; ok && r < COMPARE_ROWS; r++) {
            const uint64_t id_bytes = K * sizeof(*sel);
            ds4_gpu_tensor *o = ds4_gpu_tensor_view(out, r * mid_slot, mid_slot);
            ds4_gpu_tensor *m = ds4_gpu_tensor_view(mid, r * K * mid_slot, K * mid_slot);
            ds4_gpu_tensor *s = ds4_gpu_tensor_view(st, r * id_bytes, id_bytes);
            ds4_gpu_tensor *wt_row = ds4_gpu_tensor_view(wt, r * id_bytes, id_bytes);
            ds4_gpu_tensor *v = ds4_gpu_tensor_view(xt, r * mid_slot, mid_slot);
            ok = o && m && s && wt_row && v &&
                 ds4_gpu_core_moe_pair_one_tensor(o, m, model, bytes, gate_off[l], up_off[l], down_off[l],
                    layer[l].gate, layer[l].gate, layer[l].down, gate_expert[l], gate_row[l],
                    gate_expert[l], gate_row[l], down_expert[l], down_row[l], L, L, L, s, wt_row,
                    HY4_EXPERTS, K, 10.0f, 3u + l, v, false);
            ds4_gpu_tensor_free(v);
            ds4_gpu_tensor_free(wt_row);
            ds4_gpu_tensor_free(s);
            ds4_gpu_tensor_free(m);
            ds4_gpu_tensor_free(o);
        }
        ok = ok && ds4_gpu_end_commands() && ds4_gpu_tensor_read(out, 0, fp_out[l], sizeof(fp_out[l])) &&
             ds4_gpu_tensor_read(mid, 0, fp_mid[l], COMPARE_ROWS * K * mid_slot);
        for (uint32_t i = 0; ok && i < COMPARE_ROWS * L; i++) ok = isfinite(fp_out[l][i]);
        ok = ok && memcmp(fp_out[l], fp_out[l] + HY4_LAT, mid_slot) != 0;
    }
    ds4_gpu_set_ssd_streaming(true);
    ok = ok && ds4_gpu_set_model_map_spans(model, bytes, &dense_offset, &page, 1, page);
    for (uint32_t l = 0; ok && l < LAYERS; l++) {
        if (HY4_REGISTERED(l)) {
            fprintf(stderr, "HY4 sparse registration still covers layer %u's expert tensors\n", l);
            ok = 0;
        }
    }
    ds4_gpu_set_streaming_expert_cache_largest_slot(true);
    ds4_gpu_set_streaming_expert_cache_expert_bytes(slot);
    for (int b = 0; ok && b < 2; b++) {
        ds4_gpu_set_streaming_expert_cache_budget(budgets[b]);
        for (int pass = 0; ok && pass < 2; pass++)
            for (uint32_t c = 0; ok && c < HY4_COUNTS; c++) {
                HY4_SELECT(c);
                for (uint32_t l = 0; ok && l < LAYERS; l++) {
                    const uint32_t T = counts[c];
                    ok = HY4_RUN(l, T, true, got_out, got_mid);
                    const uint32_t held = ds4_gpu_stream_expert_cache_current_count();
                    if (ok && (held == 0 || held > budgets[b])) {
                        fprintf(stderr, "HY4 streamed pairs held %u experts under a budget of %u\n",
                                held, budgets[b]);
                        ok = 0;
                    }
                    if (ok && (memcmp(got_out, ref_out[c][l], (size_t)T * exact_row) ||
                               memcmp(got_mid, ref_mid[c][l], (size_t)T * K * L * sizeof(float)))) {
                        fprintf(stderr, "HY4 stream-address pairs differ from resident: gate=%u down=%u "
                                        "tokens=%u budget=%u pass=%d\n",
                                layer[l].gate, layer[l].down, T, budgets[b], pass);
                        ok = 0;
                    }
                }
            }
    }
    const uint32_t zero_slots = ds4_ssd_cache_experts_for_byte_budget(slot - 1u, slot);
    ok = ok && zero_slots == 0 && ds4_gpu_tensor_fill_f32(out, 0, exact_row / sizeof(float)) &&
         ds4_gpu_core_moe_exact_add_compact_tensor(out, out, out, 1, HY4_LAT);
    for (uint32_t mode = 0; ok && mode < 3u; mode++) {
        const uint32_t budget = mode == 0u ? zero_slots : mode == 1u ? 1u : HY4_POOL;
        if (mode == 2u && setenv(disable_addr, "1", 1)) { ok = 0; break; }
        ds4_gpu_set_streaming_expert_cache_budget(budget);
        for (uint32_t l = 0; ok && l < LAYERS; l++) {
            const uint64_t allocated_before = ds4_gpu_current_allocated_size();
            if (mode == 1u) {
                sel[0] = pool[1];
                for (uint32_t k = 1; k < K; k++) sel[k] = -1;
                ok = HY4_RUN(l, 1u, true, got_out, got_mid) &&
                     ds4_gpu_stream_expert_cache_current_count() == 1u;
            } else if (mode == 2u) {
                const ds4_gpu_stream_expert_table table = {
                    .model_map = model, .model_size = bytes, .layer = 3u + l, .n_total_expert = HY4_EXPERTS,
                    .gate_offset = gate_off[l], .up_offset = up_off[l], .down_offset = down_off[l],
                    .gate_expert_bytes = gate_expert[l], .down_expert_bytes = down_expert[l],
                };
                ok = ds4_gpu_stream_expert_cache_seed_selected(&table, pool + 1, 1u) &&
                     ds4_gpu_stream_expert_cache_current_count() == 1u;
            }
            for (uint32_t c = 0; ok && c < HY4_COUNTS; c++) {
                const uint32_t rows = counts[c];
                if (rows != 1u && rows != (mode == 0u ? 95u : 96u)) continue;
                HY4_SELECT(c);
                ok = HY4_RUN(l, rows, true, got_out, got_mid) &&
                     ds4_gpu_stream_expert_cache_current_count() == 0 &&
                     !memcmp(got_out, ref_out[c][l], rows * exact_row) &&
                     !memcmp(got_mid, ref_mid[c][l], rows * K * mid_slot);
                if (!ok) {
                    fprintf(stderr, "HY4 direct pairs differ or retained experts: gate=%u down=%u "
                                    "rows=%u budget=%u address_disabled=%d\n",
                            layer[l].gate, layer[l].down, rows, budget, mode == 2u);
                }
                const uint64_t allocated = ds4_gpu_current_allocated_size();
                if (ok && allocated > allocated_before) {
                    fprintf(stderr, "HY4 direct SSD retained %llu Metal bytes after commands\n",
                            (unsigned long long)(allocated - allocated_before));
                    ok = 0;
                }
            }
        }
        if (mode == 2u && unsetenv(disable_addr)) ok = 0;
    }
    if (ok) HY4_SELECT(0u);
    for (uint32_t budget = 0; ok && budget <= 1; budget++) {
        ds4_gpu_set_streaming_expert_cache_budget(budget);
        for (uint32_t l = 0; ok && l < LAYERS; l++) {
            const uint64_t offsets[] = {gate_off[l], up_off[l], down_off[l]};
            const uint32_t types[] = {layer[l].gate, layer[l].gate, layer[l].down};
            const uint64_t row_bytes[] = {gate_row[l], gate_row[l], down_row[l]};
            const uint64_t allocated_before = ds4_gpu_current_allocated_size();
            int32_t ids[COMPARE_ROWS * HY4_TOPK];
            ok = ds4_gpu_tensor_write(st, 0, sel, sizeof(ids)) &&
                 ds4_gpu_tensor_fill_f32(out, NAN, COMPARE_ROWS * L) &&
                 ds4_gpu_tensor_fill_f32(mid, NAN, COMPARE_ROWS * K * L) && ds4_gpu_begin_commands() &&
                 ds4_gpu_core_moe_pair_stream_compare_rows_tensor(out, mid, model, bytes, offsets, types,
                     row_bytes, L, st, wt, HY4_EXPERTS, K, 10.0f, 3u + l, xt, COMPARE_ROWS) &&
                 ds4_gpu_end_commands() && ds4_gpu_tensor_read(out, 0, got_out, sizeof(fp_out[l])) &&
                 ds4_gpu_tensor_read(mid, 0, got_mid, COMPARE_ROWS * K * mid_slot) &&
                 ds4_gpu_tensor_read(st, 0, ids, sizeof(ids)) && !memcmp(ids, sel, sizeof(ids)) &&
                 !memcmp(got_out, fp_out[l], sizeof(fp_out[l])) &&
                 !memcmp(got_mid, fp_mid[l], COMPARE_ROWS * K * mid_slot) &&
                 ds4_gpu_stream_expert_cache_current_count() == 0 &&
                 ds4_gpu_current_allocated_size() <= allocated_before;
            if (!ok)
                fprintf(stderr, "HY4 SSD FP32 compare differed or retained resources: gate=%u down=%u budget=%u\n",
                        layer[l].gate, layer[l].down, budget);
        }
    }
    if (ok) {
        enum { WORLD = 3, OWNER = 1, RANK_ROWS = 2, OWN_PER_ROW = 7 };
        const uint32_t first[WORLD] = {0, 170, 340}, share[WORLD] = {170, 170, 172};
        const uint32_t lo = first[OWNER], hi = lo + share[OWNER];
        uint64_t offsets[LAYERS * 3], sizes[LAYERS * 3];
        for (uint32_t l = 0; l < LAYERS; l++) {
            offsets[3 * l] = gate_off[l] + lo * gate_expert[l];
            offsets[3 * l + 1] = up_off[l] + lo * gate_expert[l];
            offsets[3 * l + 2] = down_off[l] + lo * down_expert[l];
            sizes[3 * l] = sizes[3 * l + 1] = share[OWNER] * gate_expert[l];
            sizes[3 * l + 2] = share[OWNER] * down_expert[l];
        }
        for (uint32_t row = 0; row < RANK_ROWS; row++) {
            for (uint32_t k = 0; k < K; k++) sel[row * K + k] = -1;
            sel[row * K] = pool[0];
            sel[row * K + K - 1u] = pool[9];
        }
        uint32_t n_owned = 0;
        for (uint32_t k = 0; k < HY4_POOL && n_owned < RANK_ROWS * OWN_PER_ROW; k++) {
            const uint32_t id = (uint32_t)pool[k];
            if (id < lo || id >= hi) continue;
            sel[n_owned / OWN_PER_ROW * K + 2u * (n_owned % OWN_PER_ROW) + 1u] = pool[k];
            n_owned++;
        }
        ok = n_owned == RANK_ROWS * OWN_PER_ROW && (uint32_t)pool[0] < lo && (uint32_t)pool[9] >= hi;
        ds4_gpu_tp_set_expert_shares(share, WORLD);
        ds4_gpu_tp_set_expert_windows(first, share, WORLD);
        const float poison_f32 = NAN;
        uint32_t poison_word;
        memcpy(&poison_word, &poison_f32, sizeof(poison_word));
        const uint64_t poison = (uint64_t)poison_word << 32 | poison_word;
        for (int streamed = 0; ok && streamed < 2; streamed++) {
            ds4_gpu_set_ssd_streaming(streamed);
            ok = streamed ?
                ds4_gpu_set_model_map_spans(model, bytes, &dense_offset, &page, 1, page) :
                ds4_gpu_set_model_map_spans(model, bytes, offsets, sizes, LAYERS * 3, max_tensor);
            for (uint32_t rank = 0; ok && rank < WORLD; rank++) {
                ok = ds4_gpu_tp_init(rank, WORLD, NULL, 0, 0, 0, NULL, NULL);
                if (!ok) break;
                for (uint32_t l = 0; ok && l < LAYERS; l++) {
                    const uint64_t bases[] = {gate_off[l], up_off[l], down_off[l]};
                    const uint64_t strides[] = {gate_expert[l], gate_expert[l], down_expert[l]};
                    for (uint32_t tensor = 0; ok && tensor < 3; tensor++) {
                        const uint64_t base = bases[tensor], stride = strides[tensor];
                        const bool registered = ds4_gpu_core_moe_expert_ranges_registered(model, bytes,
                            (const uint64_t[]){base, base, base},
                            (const uint64_t[]){stride, stride, stride}, HY4_EXPERTS);
                        ok = registered == (!streamed && rank == OWNER);
                    }
                    if (!ok || rank != OWNER) continue;
                    uint8_t *const want = ref_out[1][l], *const want_mid = ref_mid[1][l];
                    int32_t ids[RANK_ROWS * HY4_TOPK];
                    if (streamed) {
                        ds4_gpu_set_streaming_expert_cache_budget(n_owned);
                        memcpy(ids, sel, K * sizeof(*sel));
                        for (uint32_t k = 0; k < K; k++) {
                            const uint32_t id = (uint32_t)sel[k];
                            if (id >= lo && id < hi) sel[k] = -1;
                        }
                        ok = HY4_RUN(l, 1u, true, got_out, got_mid) && ds4_gpu_stream_expert_cache_current_count() == 0;
                        for (size_t b = 0; ok && b < exact_row; b++) ok = got_out[b] == 0;
                        memcpy(sel, ids, K * sizeof(*sel));
                    }
                    ok = ok && HY4_RUN(l, RANK_ROWS, true, streamed ? got_out : want, streamed ? got_mid : want_mid) &&
                         ds4_gpu_tensor_read(st, 0, ids, sizeof(ids)) && !memcmp(ids, sel, sizeof(ids));
                    const uint32_t held = ds4_gpu_stream_expert_cache_current_count();
                    ok = ok && held == (streamed ? n_owned : 0u);
                    if (!streamed) {
                        for (uint32_t row = 0; ok && row < RANK_ROWS; row++) {
                            uint64_t any = 0;
                            for (uint32_t d = 0; ok && d < L; d++) {
                                uint64_t value;
                                memcpy(&value, want + row * exact_row + d * sizeof(value), sizeof(value));
                                const int8_t high = (int8_t)want[row * exact_row + L * sizeof(value) + d];
                                ok = value != poison && high >= -4 && high <= 4;
                                any |= value;
                            }
                            ok = ok && any != 0;
                        }
                        ok = ok && memcmp(want, want + exact_row, exact_row) != 0;
                    } else {
                        ok = ok && !memcmp(got_out, want, RANK_ROWS * exact_row);
                        for (uint32_t i = 0; ok && i < RANK_ROWS * K; i++) {
                            const uint32_t id = (uint32_t)sel[i];
                            if (id < lo || id >= hi) continue;
                            const uint8_t *const reference = want_mid + i * mid_slot;
                            ok = !memcmp(got_mid + i * mid_slot, reference, mid_slot);
                            for (uint32_t d = 0; ok && d < L; d++) {
                                float value;
                                memcpy(&value, reference + d * sizeof(value), sizeof(value));
                                ok = isfinite(value);
                            }
                        }
                    }
                }
                if (!ok) {
                    ds4_gpu_synchronize();
                    fprintf(stderr, "HY4 rank %u of %u failed the %s registration or exact-row comparison\n",
                            rank, (unsigned)WORLD, streamed ? "sparse SSD" : "resident local");
                }
                ds4_gpu_tp_shutdown();
            }
        }
        ds4_gpu_tp_set_expert_windows(NULL, NULL, 0);
        ds4_gpu_tp_set_expert_shares(NULL, 0);
    }
#undef HY4_REGISTERED
#undef HY4_RUN
#undef HY4_PAIR_ARGS
#undef HY4_SELECT
    ds4_gpu_set_ssd_streaming(false);
    ds4_gpu_set_streaming_expert_cache_largest_slot(false);
    for (uint32_t c = 0; c < HY4_COUNTS; c++)
        for (uint32_t l = 0; l < LAYERS; l++) { free(ref_out[c][l]); free(ref_mid[c][l]); }
    for (uint32_t l = 0; l < LAYERS; l++) free(fp_mid[l]);
    free(x); free(w); free(sel); free(got_out); free(got_mid);
    ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(st); ds4_gpu_tensor_free(wt);
    ds4_gpu_tensor_free(mid); ds4_gpu_tensor_free(out);
    ds4_gpu_cleanup();
    munmap(model, bytes);
    fclose(file);
    fprintf(stderr, "Metal SSD HY4 layers %u/%u + %u/%u sparse-registration twins: %s\n",
            layer[0].gate, layer[0].down, layer[1].gate, layer[1].down, ok ? "PASS" : "FAIL");
    return ok;
}

static int check_hy4_twins(void) {
    static const hy4_layer q4_q6[2] = {{12, 12}, {12, 14}};
    static const hy4_layer q6_q8[2] = {{12, 14}, {8, 8}};
    const int a = check_hy4_layout(q4_q6);
    const int b = check_hy4_layout(q6_q8);
    return a && b;
}

static int check_io_coordinator_prefetch(void *model, uint64_t bytes, uint64_t expert) {
    const char *coordinator = getenv("DS4_SSD_IO_COORDINATOR");
    if (!coordinator || !coordinator[0] || !strcmp(coordinator, "0")) return 1;
    const uint64_t tensor = (uint64_t)E * expert;
    const uint64_t row = D / block_values * block_bytes;
    const uint64_t down_row = H / block_values * block_bytes;
    float *x = malloc((size_t)D * sizeof(float));
    float *weights = malloc((size_t)N * sizeof(float));
    float *reference = malloc((size_t)D * sizeof(float));
    float *actual = malloc((size_t)D * sizeof(float));
    int32_t *ids = malloc((size_t)N * sizeof(int32_t));
    int32_t *sel = malloc((size_t)N * sizeof(int32_t));
    ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc(sizeof(float) * (size_t)D);
    ds4_gpu_tensor *it = ds4_gpu_tensor_alloc(sizeof(int32_t) * (size_t)N);
    ds4_gpu_tensor *wt = ds4_gpu_tensor_alloc(sizeof(float) * (size_t)N);
    ds4_gpu_tensor *gate = ds4_gpu_tensor_alloc((size_t)N * H * sizeof(float));
    ds4_gpu_tensor *up = ds4_gpu_tensor_alloc((size_t)N * H * sizeof(float));
    ds4_gpu_tensor *mid = ds4_gpu_tensor_alloc((size_t)N * H * sizeof(float));
    ds4_gpu_tensor *down = ds4_gpu_tensor_alloc((size_t)N * D * sizeof(float));
    ds4_gpu_tensor *out = ds4_gpu_tensor_alloc((size_t)D * sizeof(float));
    int ok = x && weights && reference && actual && ids && sel &&
             xt && it && wt && gate && up && mid && down && out;
    if (ok) {
        for (int i = 0; i < D; i++)
            x[i] = (float)((double)random_u32() / 4294967296.0 - 0.5) * 0.375f;
        for (int i = 0; i < N; i++) weights[i] = (i + 1) / 36.0f;
        ok = ds4_gpu_tensor_write(xt, 0, x, sizeof(float) * (size_t)D) &&
             ds4_gpu_tensor_write(wt, 0, weights, sizeof(float) * (size_t)N);
    }
    const ds4_gpu_stream_expert_table table = {
        .model_map = model, .model_size = bytes, .layer = 3,
        .n_total_expert = (uint32_t)E,
        .gate_offset = 0, .up_offset = tensor, .down_offset = 2 * tensor,
        .gate_expert_bytes = expert, .down_expert_bytes = expert,
    };
    ds4_gpu_stream_expert_prefetch_stats s0 = { 0 }, s1 = { 0 };
    ds4_gpu_set_streaming_expert_cache_budget(16);
    ds4_gpu_stream_expert_cache_prefetch_clear();
    ds4_gpu_stream_expert_cache_prefetch_stats(&s0);
    int staged = 0;
    for (int round = 0; round < 2 && ok; round++) {
        for (int i = 0; i < N; i++) ids[i] = (i * 37 + 11) % E;
        staged = ds4_gpu_stream_expert_cache_prefetch_experts(&table, ids, (uint32_t)N);
        ok = staged > 0;
        for (int i = 0; i < N; i++)
            sel[i] = round == 0 ? (ids[i] + 1) % E : ids[i];
        if (ok) ok = ds4_gpu_tensor_write(it, 0, sel, sizeof(int32_t) * (size_t)N);
        if (getenv("DS4_SSD_IO_PREFETCH_DEBUG"))
            fprintf(stderr, "coord debug round=%d staged=%d budget=%u count=%u\n",
                    round, staged, ds4_gpu_stream_expert_cache_configured_count(),
                    ds4_gpu_stream_expert_cache_current_count());
        for (int pass = 0; pass < 2 && ok; pass++) {
            ok = ds4_gpu_tensor_fill_f32(mid, NAN, N * H) &&
                 ds4_gpu_tensor_fill_f32(out, NAN, D) &&
                 ds4_gpu_begin_commands() &&
                 ds4_gpu_routed_moe_one_tensor(
                    out, gate, up, mid, down, model, bytes, 0, tensor, 2 * tensor,
                    quant_type, quant_type, expert, row, expert, down_row, D, H, D,
                    it, wt, E, N, 7.0f, xt, NULL, 3, pass == 0) &&
                 ds4_gpu_end_commands() &&
                 ds4_gpu_tensor_read(out, 0, pass == 0 ? reference : actual,
                                     sizeof(float) * (size_t)D);
            if (getenv("DS4_SSD_IO_PREFETCH_DEBUG"))
                fprintf(stderr, "coord debug round=%d pass=%d ok=%d\n", round, pass, ok);
        }
        ds4_gpu_stream_expert_cache_prefetch_stats(&s1);
        if (getenv("DS4_SSD_IO_PREFETCH_DEBUG"))
            fprintf(stderr, "coord debug round=%d staged_after=%u promoted=%llu dropped=%llu cancelled=%llu\n",
                    round, s1.staged, (unsigned long long)s1.prefetch_promoted,
                    (unsigned long long)s1.prefetch_dropped,
                    (unsigned long long)s1.cancelled_jobs);
        ok = ok && s1.staged == 0;
        if (round == 0)
            ok = ok && s1.prefetch_dropped - s0.prefetch_dropped == (uint64_t)staged &&
                 s1.prefetch_promoted == s0.prefetch_promoted;
        else
            ok = ok && s1.prefetch_promoted - s0.prefetch_promoted == (uint64_t)staged &&
                 s1.prefetch_dropped == s0.prefetch_dropped;
        for (int i = 0; i < D && ok; i++) {
            if (!isfinite(actual[i]) || !isfinite(reference[i]) ||
                fabsf(actual[i] - reference[i]) > 2e-5f * (1 + fabsf(reference[i]))) {
                fprintf(stderr, "SSD coordinator prefetch mismatch round=%d element=%d ref=%g actual=%g\n",
                        round, i, reference[i], actual[i]);
                ok = 0;
            }
        }
        s0 = s1;
    }
    if (ok && ds4_gpu_ssd_prefill_prefetch_enabled()) {
        const uint32_t cached_before =
            ds4_gpu_stream_expert_cache_current_count();
        const uint64_t one_slot = (uint64_t)E * 3u * expert;
        const uint64_t headroom = one_slot * 2u;
        ds4_gpu_ssd_prefill_stage stage;
        ok = ds4_gpu_ssd_prefill_stage_prepare(&table, headroom) == 1 &&
             ds4_gpu_ssd_prefill_stage_get(3, &stage) == 1 &&
             stage.model_size == bytes && stage.gate_offset == 0 &&
             stage.up_offset == (uint64_t)E * expert &&
             stage.down_offset == (uint64_t)E * 2u * expert &&
             ds4_gpu_ssd_prefill_stage_get(4, &stage) == 0;
        ok = ok && ds4_gpu_stream_expert_cache_current_count() == cached_before;
        ds4_gpu_ssd_prefill_stage_release();
        ok = ok && ds4_gpu_ssd_prefill_stage_get(3, &stage) == 0;
        if (ok)
            ok = ds4_gpu_ssd_prefill_stage_submit(&table, one_slot) == 0 &&
                 ds4_gpu_ssd_prefill_stage_get(3, &stage) == 0 &&
                 ds4_gpu_stream_expert_cache_current_count() == cached_before;
        ds4_gpu_ssd_prefill_stage_release();
        if (ok)
            ok = ds4_gpu_ssd_prefill_stage_prepare(&table, 0) == 0 &&
                 ds4_gpu_ssd_prefill_stage_get(3, &stage) == 0;
    }
    ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(it); ds4_gpu_tensor_free(wt);
    ds4_gpu_tensor_free(gate); ds4_gpu_tensor_free(up); ds4_gpu_tensor_free(mid);
    ds4_gpu_tensor_free(down); ds4_gpu_tensor_free(out);
    free(x); free(weights); free(reference); free(actual); free(ids); free(sel);
    return ok;
}

int main(int argc, char **argv) {
    ds4_gpu_model_residency_skip(1);
    if (argc == 2 && !strcmp(argv[1], "--table-admission")) {
        const int ok = ds4_gpu_init() && check_streaming_table_admission();
        ds4_gpu_cleanup();
        return ok ? 0 : 1;
    } else if (argc == 2 && !strcmp(argv[1], "--hy4")) {
        const int ok = ds4_gpu_init() && check_hy4_twins();
        ds4_gpu_cleanup();
        return ok ? 0 : 1;
    } else if (argc == 2 && !strcmp(argv[1], "--full-glm-shape")) {
        D = 6144;
        H = 2048;
    } else if (argc == 2 && !strcmp(argv[1], "--q4")) {
        E = 384;
        N = 6;
        quant_type = 12;
        block_bytes = sizeof(q4_block);
    } else if (argc == 2 && !strcmp(argv[1], "--mxfp4")) {
        N = 6;
        quant_type = 39;
        block_bytes = sizeof(mxfp4_block);
        block_values = 32;
    } else if (argc != 1) {
        fprintf(stderr, "usage: %s [--full-glm-shape | --q4 | --mxfp4 | --hy4 | --table-admission]\n", argv[0]);
        return 1;
    }
    const uint64_t row = D / block_values * block_bytes;
    const uint64_t down_row = H / block_values * block_bytes;
    const uint64_t expert = H * row;
    const uint64_t tensor = E * expert;
    const size_t bytes = 3 * tensor;
    FILE *file = tmpfile();
    if (!file || ftruncate(fileno(file), bytes)) {
        if (file) fclose(file);
        return 1;
    }
    void *model = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_SHARED,
                       fileno(file), 0);
    if (model == MAP_FAILED) {
        fclose(file);
        return 1;
    }
    for (size_t i = 0; i < bytes / block_bytes; i++) {
        if (quant_type == 12) {
            q4_block *block = (q4_block *)model + i;
            block->d = 0x0400;
            block->dmin = 0x1000;
            for (size_t j = 0; j < sizeof(block->scales); j++)
                block->scales[j] = random_u32();
            for (size_t j = 0; j < sizeof(block->qs); j++)
                block->qs[j] = random_u32();
        } else if (quant_type == 39) {
            mxfp4_block *block = (mxfp4_block *)model + i;
            block->e = 118 + random_u32() % 5;
            for (size_t j = 0; j < sizeof(block->qs); j++)
                block->qs[j] = random_u32();
        } else {
            iq2_block *block = (iq2_block *)model + i;
            block->d = 0x1400;
            for (size_t j = 0; j < sizeof(block->qs); j++)
                block->qs[j] = random_u32();
        }
    }
    model = remap_readonly(model, bytes, fileno(file));
    if (model == MAP_FAILED) {
        fclose(file);
        return 1;
    }
    int ok = ds4_gpu_init();
    if (ok) ok = check_streaming_table_admission();
    ds4_gpu_set_quality(false);
    ds4_gpu_set_q4_selected_paths_off(quant_type == 16);
    ds4_gpu_set_ssd_streaming(true);
    ds4_gpu_set_streaming_expert_cache_budget(16);
    ds4_gpu_set_streaming_expert_cache_expert_bytes(expert * 3);
    ok = ok && ds4_gpu_set_model_map(model, bytes) &&
         ds4_gpu_set_model_fd(fileno(file));
    float x[D], weights[N], reference[D], actual[D], first_pass[STEPS][D];
    int32_t ids[N];
    for (int i = 0; i < D; i++) x[i] = (float)((double)random_u32() / 4294967296.0 - 0.5) * 0.375f;
    for (int i = 0; i < N; i++) weights[i] = (i + 1) / 36.0f;
    ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc(sizeof(x));
    ds4_gpu_tensor *it = ds4_gpu_tensor_alloc(sizeof(ids));
    ds4_gpu_tensor *wt = ds4_gpu_tensor_alloc(sizeof(weights));
    ds4_gpu_tensor *gate = ds4_gpu_tensor_alloc(N * H * sizeof(float));
    ds4_gpu_tensor *up = ds4_gpu_tensor_alloc(N * H * sizeof(float));
    ds4_gpu_tensor *mid = ds4_gpu_tensor_alloc(N * H * sizeof(float));
    ds4_gpu_tensor *down = ds4_gpu_tensor_alloc(N * D * sizeof(float));
    ds4_gpu_tensor *out = ds4_gpu_tensor_alloc(sizeof(actual));
    ok = ok && xt && it && wt && gate && up && mid && down && out &&
         ds4_gpu_tensor_write(xt, 0, x, sizeof(x)) &&
         ds4_gpu_tensor_write(wt, 0, weights, sizeof(weights));
    for (int step = 0; step < STEPS * 2 && ok; step++) {
        const int turn = step % STEPS;
        const uint32_t budget = step < STEPS ? 16u : 24u;
        if (step == STEPS) {
            ds4_gpu_set_streaming_expert_cache_budget(budget);
        }
        if (turn % 4 != 3) {
            for (int i = 0; i < N; i++) {
                const int slot = (i + turn) % N;
                ids[slot] = i < 4 ? i : 4 + (turn * 4 + i) % (E - 4);
            }
        }
        ok = ds4_gpu_tensor_write(it, 0, ids, sizeof(ids));
        for (int streamed = 0; streamed < 2 && ok; streamed++) {
            ok = ds4_gpu_tensor_fill_f32(mid, NAN, N * H) &&
                 ds4_gpu_tensor_fill_f32(out, NAN, D) &&
                 ds4_gpu_begin_commands() &&
                 ds4_gpu_routed_moe_one_tensor(
                    out, gate, up, mid, down, model, bytes, 0, tensor, 2 * tensor,
                    quant_type, quant_type, expert, row, expert, down_row, D, H, D,
                    it, wt, E, N, 7.0f, xt, NULL, 3, !streamed) &&
                 ds4_gpu_end_commands() &&
                 ds4_gpu_tensor_read(out, 0, streamed ? actual : reference,
                                      sizeof(actual));
        }
        for (int i = 0; i < D && ok; i++) {
            if (!isfinite(actual[i]) || !isfinite(reference[i]) ||
                fabsf(actual[i] - reference[i]) > 2e-5f * (1 + fabsf(reference[i]))) {
                fprintf(stderr, "SSD expert mismatch step=%d element=%d ref=%g actual=%g\n",
                        step, i, reference[i], actual[i]);
                ok = 0;
            }
        }
        if (step < STEPS) memcpy(first_pass[turn], actual, sizeof(actual));
        else if (memcmp(first_pass[turn], actual, sizeof(actual))) {
            fprintf(stderr, "SSD cache capacity changed output at step %d\n", turn);
            ok = 0;
        }
        const uint32_t cached = ds4_gpu_stream_expert_cache_current_count();
        if (cached == 0 || cached > budget) ok = 0;
        if (turn == STEPS / 2) ds4_gpu_stream_expert_cache_reset_route_hotness();
    }
    ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(it); ds4_gpu_tensor_free(wt);
    ds4_gpu_tensor_free(gate); ds4_gpu_tensor_free(up); ds4_gpu_tensor_free(mid);
    ds4_gpu_tensor_free(down); ds4_gpu_tensor_free(out);
    if (ok) ok = check_batch_cache(model, bytes, expert);
    if (ok && D == 256) ok = check_tp_streaming(model, bytes, expert);
    if (ok && D == 256 && quant_type == 16) ok = check_tp_streaming_iq2_q2(model, bytes, expert, fileno(file));
    if (ok && D == 256) ok = check_seed_release(model, bytes, expert);
    if (ok) ok = check_io_coordinator_prefetch(model, bytes, expert);
    ds4_gpu_print_memory_report("SSD expert test");
    if (ok) ok = check_mapping_lifetime();
    ds4_gpu_cleanup();
    munmap(model, bytes);
    fclose(file);
    fprintf(stderr, "Metal SSD type=%u %d-expert eviction: %s\n", quant_type, N, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

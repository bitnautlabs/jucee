#define _DARWIN_C_SOURCE
#include "ds4_gpu.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

enum { SELECTED = 6 };
static uint32_t INPUT = 256, MID = 512, OUTPUT = 260, EXPERTS = 256;
typedef struct { uint16_t d; uint8_t qs[64]; } iq2_block;
typedef struct { uint8_t scales[16], qs[64]; uint16_t d, dmin; } q2_block;
typedef struct { uint16_t d, dmin; uint8_t scales[12], qs[128]; } q4_block;
typedef struct { uint8_t e, qs[16]; } mxfp4_block;

static uint32_t rng = 1;
static double now_seconds(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec / 1e9;
}
static uint32_t random_u32(void) {
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    return rng;
}

static float random_input(void) {
    return (float)((double)random_u32() / 4294967296.0 - 0.5) * 0.375f;
}
static uint16_t random_scale(uint16_t base) {
    return (uint16_t)(base | (random_u32() & 0x3ffu));
}

static uint64_t aligned(uint64_t n, uint64_t page) {
    return (n + page - 1) / page * page;
}

static uint32_t own_first, own_count;
static bool rank_owns(int32_t expert, int tp_rank) {
    const uint32_t first = own_count ? own_first : (uint32_t)tp_rank * (EXPERTS / 2);
    const uint32_t count = own_count ? own_count : EXPERTS / 2;
    return (uint32_t)expert >= first && (uint32_t)expert < first + count;
}

static int check_case(const void *model, uint64_t model_size,
                      uint64_t up_off, uint64_t down_off, uint32_t tokens,
                      bool mxfp4, int tp_rank) {
    const uint64_t gate_row = mxfp4 ? INPUT / 32 * sizeof(mxfp4_block) : INPUT / 256 * sizeof(iq2_block);
    const uint64_t down_row = mxfp4 ? MID / 32 * sizeof(mxfp4_block) : MID / 256 * sizeof(q2_block);
    const uint64_t pairs = (uint64_t)tokens * SELECTED;
    const bool v41_decode = !mxfp4 && tokens <= 8 && EXPERTS == 384 &&
        INPUT == 5120 && MID == 2304 && OUTPUT == 5120;
    const uint64_t counts[] = {pairs * MID, pairs * MID, pairs * MID,
                              pairs * OUTPUT, (uint64_t)tokens * OUTPUT};
    ds4_gpu_tensor *result[5] = {0};
    void *reference[5] = {0};
    const uint64_t max_count = counts[0] > counts[3] ? counts[0] : counts[3];
    float *actual = malloc(max_count * sizeof(float));
    float *x = malloc((uint64_t)tokens * INPUT * sizeof(float));
    int32_t *ids = malloc(pairs * sizeof(int32_t));
    float *weights = malloc(pairs * sizeof(float));
    ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc((uint64_t)tokens * INPUT * sizeof(float));
    ds4_gpu_tensor *it = ds4_gpu_tensor_alloc(pairs * sizeof(int32_t));
    ds4_gpu_tensor *wt = ds4_gpu_tensor_alloc(pairs * sizeof(float));
    int ok = actual && x && ids && weights && xt && it && wt;
    for (int i = 0; i < 5 && ok; i++) {
        result[i] = ds4_gpu_tensor_alloc(counts[i] * sizeof(float));
        reference[i] = malloc(counts[i] * sizeof(float));
        ok = result[i] && reference[i];
    }
    if (!ok) goto cleanup;
    for (uint64_t i = 0; i < (uint64_t)tokens * INPUT; i++)
        x[i] = random_input();
    for (uint32_t t = 0; t < tokens; t++) {
        ids[(uint64_t)t * SELECTED] = 0;
        weights[(uint64_t)t * SELECTED] = 1.0f / SELECTED;
        for (uint32_t s = 1; s < SELECTED; s++) {
            ids[(uint64_t)t * SELECTED + s] = 1 + (t * 7 + s * 19) % (EXPERTS - 17);
            weights[(uint64_t)t * SELECTED + s] = 1.0f / SELECTED;
        }
    }
    ok = ds4_gpu_tensor_write(xt, 0, x, (uint64_t)tokens * INPUT * sizeof(float)) &&
         ds4_gpu_tensor_write(it, 0, ids, pairs * sizeof(int32_t)) &&
         ds4_gpu_tensor_write(wt, 0, weights, pairs * sizeof(float));
    const bool packed = (ds4_gpu_kernel_class() & DS4_GPU_CLASS_TENSOR_UNITS) && tokens >= 512 &&
        tokens <= (EXPERTS == 384 && INPUT == 5120 && MID == 2304 ? 8192u : 4096u);
    for (int run = 0; run < (tp_rank >= 0 ? 6 : 5) && ok; run++) {
        if (run == 5) setenv("DS4_METAL_DISABLE_ROUTED_OWNED_PAIRS", "1", 1);
        else unsetenv("DS4_METAL_DISABLE_ROUTED_OWNED_PAIRS");
        if (run == 0) setenv("DS4_METAL_DISABLE_ROUTED_MPP_PACKED", "1", 1);
        else unsetenv("DS4_METAL_DISABLE_ROUTED_MPP_PACKED");
        if (run == 0) setenv("DS4_METAL_DISABLE_MOE_MM_ID_PAIR_SWIGLU", "1", 1);
        else unsetenv("DS4_METAL_DISABLE_MOE_MM_ID_PAIR_SWIGLU");
        if (run == 1 || run == 4) setenv("DS4_METAL_DISABLE_V41_PACKED_M32N128", "1", 1);
        else unsetenv("DS4_METAL_DISABLE_V41_PACKED_M32N128");
        if (run == 0 && tokens < 32)
            setenv("DS4_METAL_DISABLE_TINY_PAIR_SWIGLU_FUSION", "1", 1);
        else unsetenv("DS4_METAL_DISABLE_TINY_PAIR_SWIGLU_FUSION");
        for (int i = 0; i < 5 && ok; i++)
            ok = ds4_gpu_tensor_fill_f32(result[i], NAN, counts[i]);
        bool half_mid = false;
        const double begin = now_seconds();
        ok = ok && ds4_gpu_routed_moe_batch_tensor(
            result[4], result[0], result[1], result[2], result[3],
            model, model_size, 0, up_off, down_off, mxfp4 ? 39 : 16, mxfp4 ? 39 : 10,
            MID * gate_row, gate_row, OUTPUT * down_row, down_row,
            INPUT, MID, OUTPUT, it, wt, EXPERTS, SELECTED, 7.0f,
            xt, 0, tokens, &half_mid, true);
        fprintf(stderr, "MoE tile tokens=%u run=%d %.3f ms\n", tokens, run, (now_seconds() - begin) * 1000);
        ok = ok && half_mid == (tokens >= 32);
        for (int i = 0; i < 5 && ok; i++) {
            if ((tokens <= 4 || v41_decode) && i == 3) continue;
            if (run && i < 2) continue;
            const uint64_t bytes = counts[i] * (i == 2 && half_mid ? sizeof(uint16_t) : sizeof(float));
            ok = ds4_gpu_tensor_read(result[i], 0, actual, bytes);
            const uint32_t width = i == 3 ? OUTPUT : MID;
            const uint64_t element = i == 2 && half_mid ? sizeof(uint16_t) : sizeof(float);
            const bool owned_pairs = run && run < 5 && tp_rank >= 0 && tokens >= 512 && (i == 2 || i == 3);
            bool unowned_written = false;
            for (uint64_t j = 0; j < counts[i] && ok; j++) {
                if (tokens < 32 && i < 3 && tp_rank >= 0 && !rank_owns(ids[j / MID], tp_rank)) continue;
                if (owned_pairs && !rank_owns(ids[j / width], tp_rank)) {
                    if (i == 3 && !isnan(actual[j])) unowned_written = true;
                    continue;
                }
                const float v = i == 2 && half_mid ? (float)((_Float16 *)actual)[j] : actual[j];
                if (!isfinite(v)) {
                    fprintf(stderr, "MoE nonfinite tokens=%u run=%d tensor=%d index=%llu\n",
                            tokens, run, i, (unsigned long long)j);
                    ok = 0;
                }
                if (run && tokens < 32) {
                    const float ref = ((float *)reference[i])[j];
                    if (fabsf(v - ref) > 2e-5f * (1.0f + fabsf(ref))) {
                        fprintf(stderr, "MoE tiny mismatch tokens=%u run=%d tensor=%d index=%llu ref=%g actual=%g\n",
                                tokens, run, i, (unsigned long long)j, ref, v);
                        ok = 0;
                    }
                }
                if (owned_pairs && memcmp((char *)reference[i] + j * element, (char *)actual + j * element, element)) {
                    fprintf(stderr, "MoE owned pair mismatch tokens=%u run=%d tensor=%d index=%llu\n",
                            tokens, run, i, (unsigned long long)j);
                    ok = 0;
                }
            }
            if (owned_pairs && packed && unowned_written) {
                fprintf(stderr, "MoE tokens=%u run=%d: a pair this rank does not own has a down row written, "
                                "so the pass over owned pairs did not run\n", tokens, run);
                ok = 0;
            }
            if (run == 0) memcpy(reference[i], actual, bytes);
            else if (tokens >= 32 && !owned_pairs && memcmp(reference[i], actual, bytes)) {
                fprintf(stderr, "MoE prefill mismatch tokens=%u run=%d tensor=%d\n", tokens, run, i);
                ok = 0;
            }
        }
    }
cleanup:
    unsetenv("DS4_METAL_DISABLE_MOE_MM_ID_PAIR_SWIGLU");
    unsetenv("DS4_METAL_DISABLE_ROUTED_OWNED_PAIRS");
    unsetenv("DS4_METAL_DISABLE_V41_PACKED_M32N128");
    unsetenv("DS4_METAL_DISABLE_ROUTED_MPP_PACKED");
    unsetenv("DS4_METAL_DISABLE_TINY_PAIR_SWIGLU_FUSION");
    for (int i = 0; i < 5; i++) {
        ds4_gpu_tensor_free(result[i]);
        free(reference[i]);
    }
    ds4_gpu_tensor_free(xt);
    ds4_gpu_tensor_free(it);
    ds4_gpu_tensor_free(wt);
    free(actual);
    free(x);
    free(ids);
    free(weights);
    fprintf(stderr, "MoE prefill %s tokens=%u: %s\n", mxfp4 ? "MXFP4" : "IQ2/Q2", tokens, ok ? "PASS" : "FAIL");
    return ok;
}

static int check_static_batch(bool q4) {
    const uint32_t D = q4 ? 5120 : 4096, H = q4 ? 2304 : 2048;
    const uint32_t N = q4 ? 8 : 6, E = q4 ? 384 : 256;
    const uint32_t type = q4 ? 12 : 39;
    const uint64_t row = q4 ? D / 256 * sizeof(q4_block) : D / 32 * sizeof(mxfp4_block);
    const uint64_t down_row = q4 ? H / 256 * sizeof(q4_block) : H / 32 * sizeof(mxfp4_block);
    const uint64_t expert = H * row, tensor = E * expert, bytes = 3 * tensor;
    void *model = NULL;
    if (posix_memalign(&model, getpagesize(), bytes)) return 0;
    memset(model, 0, bytes);
    const int32_t mx_active[] = {0, 1, 63, 125, 126, 127, 128, 129, 130, 192, 254, 255};
    const int32_t q4_active[] = {0, 1, 63, 127, 190, 191, 192, 193, 255, 381, 382, 383};
    const int32_t *active = q4 ? q4_active : mx_active;
    for (int w = 0; w < 3; w++) {
        for (unsigned e = 0; e < 12; e++) {
            void *data = (char *)model + w * tensor + active[e] * expert;
            if (q4) {
                q4_block *b = data;
                for (uint64_t j = 0; j < expert / sizeof(*b); j++) {
                    b[j].d = random_scale(0x1800); b[j].dmin = random_scale(0x1800);
                    for (unsigned k = 0; k < sizeof(b[j].scales); k++) b[j].scales[k] = random_u32();
                    for (unsigned k = 0; k < sizeof(b[j].qs); k++) b[j].qs[k] = random_u32();
                }
            } else {
                mxfp4_block *b = data;
                for (uint64_t j = 0; j < expert / sizeof(*b); j++) {
                    b[j].e = 118 + random_u32() % 5;
                    for (int k = 0; k < 16; k++) b[j].qs[k] = random_u32();
                }
            }
        }
    }
    float *x = malloc(N * D * sizeof(float));
    float *reference = malloc(N * D * sizeof(float));
    float *actual = malloc(N * D * sizeof(float));
    int32_t ids[N * SELECTED];
    float weights[N * SELECTED];
    ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc(N * D * sizeof(float));
    ds4_gpu_tensor *it = ds4_gpu_tensor_alloc(sizeof(ids));
    ds4_gpu_tensor *wt = ds4_gpu_tensor_alloc(sizeof(weights));
    ds4_gpu_tensor *gate = ds4_gpu_tensor_alloc(N * SELECTED * H * sizeof(float));
    ds4_gpu_tensor *up = ds4_gpu_tensor_alloc(N * SELECTED * H * sizeof(float));
    ds4_gpu_tensor *mid = ds4_gpu_tensor_alloc(N * SELECTED * H * sizeof(float));
    ds4_gpu_tensor *down = ds4_gpu_tensor_alloc(N * SELECTED * D * sizeof(float));
    ds4_gpu_tensor *out = ds4_gpu_tensor_alloc(N * D * sizeof(float));
    int ok = x && reference && actual && xt && it && wt && gate && up && mid && down && out;
    if (!ok) goto done;
    for (uint32_t i = 0; i < N * D; i++) x[i] = random_input();
    for (uint32_t r = 0; r < N; r++) for (int s = 0; s < SELECTED; s++) {
        ids[r * SELECTED + s] = active[(r * 3 + s) % 12];
        weights[r * SELECTED + s] = q4 ? (s + 1) / 21.0f : 1.0f / SELECTED;
    }
    ok = ds4_gpu_set_model_map(model, bytes) &&
         ds4_gpu_tensor_write(xt, 0, x, N * D * sizeof(float)) &&
         ds4_gpu_tensor_write(it, 0, ids, sizeof(ids)) &&
         ds4_gpu_tensor_write(wt, 0, weights, sizeof(weights));
    setenv("DS4_TP_NO_KEEPALIVE", "1", 1);
    for (int rank = q4 ? -1 : 0; rank < 2 && ok; rank++) {
        if (rank >= 0) ok = ds4_gpu_tp_init((uint32_t)rank, 2, NULL, 0, 0, 0, NULL, NULL);
        for (uint32_t r = 0; r < N && ok; r++) {
            ds4_gpu_tensor *xr = ds4_gpu_tensor_view(xt, r * D * sizeof(float), D * sizeof(float));
            ds4_gpu_tensor *ir = ds4_gpu_tensor_view(it, r * SELECTED * sizeof(int32_t), SELECTED * sizeof(int32_t));
            ds4_gpu_tensor *wr = ds4_gpu_tensor_view(wt, r * SELECTED * sizeof(float), SELECTED * sizeof(float));
            ok = xr && ir && wr && ds4_gpu_routed_moe_one_tensor(
                out, gate, up, mid, down, model, bytes, 0, tensor, 2 * tensor,
                type, type, expert, row, expert, down_row, D, H, D,
                ir, wr, E, SELECTED, 7.0f, xr, NULL, 0, true) &&
                ds4_gpu_tensor_read(out, 0, reference + r * D, D * sizeof(float));
            ds4_gpu_tensor_free(xr);
            ds4_gpu_tensor_free(ir);
            ds4_gpu_tensor_free(wr);
        }
        const uint32_t sizes[] = {6, 2, 5, 3, 4, 6};
        const uint32_t q4_sizes[] = {8, 1, 2, 3, 4, 5, 6, 7, 8};
        const unsigned n_sizes = q4 ? sizeof(q4_sizes) / sizeof(*q4_sizes) : sizeof(sizes) / sizeof(*sizes);
        for (unsigned i = 0; i < n_sizes && ok; i++) {
            bool half_mid = true;
            const uint32_t n = q4 ? q4_sizes[i] : sizes[i];
            ok = ds4_gpu_tensor_fill_f32(mid, NAN, N * SELECTED * H) &&
                 ds4_gpu_tensor_fill_f32(out, NAN, N * D) &&
                 ds4_gpu_routed_moe_batch_tensor(
                    out, gate, up, mid, down, model, bytes, 0, tensor, 2 * tensor,
                    type, type, expert, row, expert, down_row, D, H, D,
                    it, wt, E, SELECTED, 7.0f, xt, 0, n, &half_mid, true) &&
                 !half_mid && ds4_gpu_tensor_read(out, 0, actual, N * D * sizeof(float));
            for (uint32_t j = 0; j < N * D && ok; j++) {
                ok = j >= n * D ? isnan(actual[j]) :
                    isfinite(actual[j]) && isfinite(reference[j]) && actual[j] == reference[j];
                if (!ok) fprintf(stderr, "decode mismatch index=%u expected=%.9g actual=%.9g\n",
                    j, j < n * D ? reference[j] : NAN, actual[j]);
            }
            fprintf(stderr, "%s static batch rank=%d rows=%u exact: %s\n",
                q4 ? "V4.1 Q4" : "MXFP4", rank, n, ok ? "PASS" : "FAIL");
        }
        if (rank >= 0) ds4_gpu_tp_shutdown();
    }
    unsetenv("DS4_TP_NO_KEEPALIVE");
done:
    ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(it); ds4_gpu_tensor_free(wt);
    ds4_gpu_tensor_free(gate); ds4_gpu_tensor_free(up); ds4_gpu_tensor_free(mid);
    ds4_gpu_tensor_free(down); ds4_gpu_tensor_free(out);
    ds4_gpu_cleanup();
    free(x); free(reference); free(actual); free(model);
    return ok;
}

static int check_q2k_tp_decode(void) {
    enum { GLM_SELECTED = 8 };
    const uint32_t D = 4096, H = 2048, E = 288;
    const uint64_t gate_row = D / 256 * sizeof(q2_block);
    const uint64_t down_row = H / 256 * sizeof(q4_block);
    const uint64_t gate_expert = (uint64_t)H * gate_row;
    const uint64_t down_expert = (uint64_t)D * down_row;
    const uint64_t tensor = (uint64_t)E * gate_expert;
    const uint64_t bytes = 2 * tensor + (uint64_t)E * down_expert;
    void *model = NULL;
    if (posix_memalign(&model, getpagesize(), bytes)) return 0;
    uint32_t *words = model;
    for (uint64_t i = 0; i < bytes / 4; i++) words[i] = random_u32();
    for (int w = 0; w < 2; w++) {
        q2_block *b = (q2_block *)((char *)model + (uint64_t)w * tensor);
        for (uint64_t j = 0; j < (uint64_t)E * gate_expert / sizeof(*b); j++)
            { b[j].d = random_scale(0x2000); b[j].dmin = random_scale(0x2000); }
    }
    q4_block *d4 = (q4_block *)((char *)model + 2 * tensor);
    for (uint64_t j = 0; j < (uint64_t)E * down_expert / sizeof(*d4); j++)
        { d4[j].d = random_scale(0x1800); d4[j].dmin = random_scale(0x1800); }
    const int32_t sel[GLM_SELECTED] = {3, 7, 11, 19, 150, 163, 201, 287};
    int32_t ids[GLM_SELECTED];
    float weights[GLM_SELECTED];
    float *x = malloc(D * sizeof(float));
    float *reference = malloc(D * sizeof(float));
    float *partial[2] = {malloc(D * sizeof(float)), malloc(D * sizeof(float))};
    ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc(D * sizeof(float));
    ds4_gpu_tensor *it = ds4_gpu_tensor_alloc(sizeof(ids));
    ds4_gpu_tensor *wt = ds4_gpu_tensor_alloc(sizeof(weights));
    ds4_gpu_tensor *gate = ds4_gpu_tensor_alloc(GLM_SELECTED * H * sizeof(float));
    ds4_gpu_tensor *up = ds4_gpu_tensor_alloc(GLM_SELECTED * H * sizeof(float));
    ds4_gpu_tensor *mid = ds4_gpu_tensor_alloc(GLM_SELECTED * H * sizeof(float));
    ds4_gpu_tensor *down = ds4_gpu_tensor_alloc(GLM_SELECTED * D * sizeof(float));
    ds4_gpu_tensor *out = ds4_gpu_tensor_alloc(D * sizeof(float));
    int ok = x && reference && partial[0] && partial[1] && xt && it && wt &&
             gate && up && mid && down && out;
    if (!ok) goto done;
    for (uint32_t i = 0; i < D; i++) x[i] = random_input();
    for (int s = 0; s < GLM_SELECTED; s++) {
        ids[s] = sel[s];
        weights[s] = (s + 1) / 36.0f;
    }
    ok = ds4_gpu_set_model_map(model, bytes) &&
         ds4_gpu_tensor_write(xt, 0, x, D * sizeof(float)) &&
         ds4_gpu_tensor_write(it, 0, ids, sizeof(ids)) &&
         ds4_gpu_tensor_write(wt, 0, weights, sizeof(weights));
    setenv("DS4_TP_NO_KEEPALIVE", "1", 1);
    ok = ok && ds4_gpu_tensor_fill_f32(mid, NAN, GLM_SELECTED * H) &&
         ds4_gpu_tensor_fill_f32(out, NAN, D) &&
         ds4_gpu_routed_moe_one_tensor(out, gate, up, mid, down,
            model, bytes, 0, tensor, 2 * tensor,
            10, 12, gate_expert, gate_row, down_expert, down_row,
            D, H, D, it, wt, E, GLM_SELECTED, 7.0f, xt, NULL, 0, true) &&
         ds4_gpu_tensor_read(out, 0, reference, D * sizeof(float));
    for (uint32_t rank = 0; rank < 2 && ok; rank++) {
        ok = ds4_gpu_tp_init(rank, 2, NULL, 0, 0, 0, NULL, NULL) &&
             ds4_gpu_tensor_fill_f32(mid, NAN, GLM_SELECTED * H) &&
             ds4_gpu_tensor_fill_f32(out, NAN, D) &&
             ds4_gpu_routed_moe_one_tensor(out, gate, up, mid, down,
                model, bytes, 0, tensor, 2 * tensor,
                10, 12, gate_expert, gate_row, down_expert, down_row,
                D, H, D, it, wt, E, GLM_SELECTED, 7.0f, xt, NULL, 0, true) &&
             ds4_gpu_tensor_read(out, 0, partial[rank], D * sizeof(float));
        ds4_gpu_tp_shutdown();
    }
    unsetenv("DS4_TP_NO_KEEPALIVE");
    for (uint32_t j = 0; j < D && ok; j++) {
        const float v = partial[0][j] + partial[1][j];
        ok = isfinite(v) && isfinite(reference[j]) &&
             fabsf(v - reference[j]) <= 2e-5f * (1.0f + fabsf(reference[j]));
        if (!ok)
            fprintf(stderr, "GLM-5.3 Q2_K tensor index=%u world one=%g rank0=%g rank1=%g\n",
                    j, reference[j], partial[0][j], partial[1][j]);
    }
    fprintf(stderr, "GLM-5.3 Q2_K tensor decode versus the world-one pair: %s\n",
            ok ? "PASS" : "FAIL");
done:
    ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(it); ds4_gpu_tensor_free(wt);
    ds4_gpu_tensor_free(gate); ds4_gpu_tensor_free(up); ds4_gpu_tensor_free(mid);
    ds4_gpu_tensor_free(down); ds4_gpu_tensor_free(out);
    ds4_gpu_cleanup();
    free(x); free(reference); free(partial[0]); free(partial[1]); free(model);
    return ok;
}

static int check_q2k_tp_prefill(void) {
    enum { GLM_SELECTED = 8 };
    const uint32_t D = 4096, H = 2048, E = 288;
    const uint64_t gate_row = D / 256 * sizeof(q2_block);
    const uint64_t down_row = H / 256 * sizeof(q4_block);
    const uint64_t gate_expert = (uint64_t)H * gate_row;
    const uint64_t down_expert = (uint64_t)D * down_row;
    const uint64_t tensor = (uint64_t)E * gate_expert;
    const uint64_t bytes = 2 * tensor + (uint64_t)E * down_expert;
    const uint32_t rows[] = {32, 33, 64, 2, 5, 8};
    const int32_t sel[GLM_SELECTED] = {3, 7, 11, 19, 150, 163, 201, 287};
    void *model = NULL;
    if (posix_memalign(&model, getpagesize(), bytes)) return 0;
    uint32_t *words = model;
    for (uint64_t i = 0; i < bytes / 4; i++) words[i] = random_u32();
    for (int w = 0; w < 2; w++) {
        q2_block *b = (q2_block *)((char *)model + (uint64_t)w * tensor);
        for (uint64_t j = 0; j < (uint64_t)E * gate_expert / sizeof(*b); j++)
            { b[j].d = random_scale(0x2000); b[j].dmin = random_scale(0x2000); }
    }
    q4_block *d4 = (q4_block *)((char *)model + 2 * tensor);
    for (uint64_t j = 0; j < (uint64_t)E * down_expert / sizeof(*d4); j++)
        { d4[j].d = random_scale(0x1800); d4[j].dmin = random_scale(0x1800); }
    const uint32_t N = 64;
    int32_t *ids = malloc(N * GLM_SELECTED * sizeof(int32_t));
    float *weights = malloc(N * GLM_SELECTED * sizeof(float));
    float *x = malloc(N * D * sizeof(float));
    float *reference = malloc(N * D * sizeof(float));
    float *partial[2] = {malloc(N * D * sizeof(float)), malloc(N * D * sizeof(float))};
    float *again = malloc(N * D * sizeof(float));
    ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc(N * D * sizeof(float));
    ds4_gpu_tensor *it = ds4_gpu_tensor_alloc(N * GLM_SELECTED * sizeof(int32_t));
    ds4_gpu_tensor *wt = ds4_gpu_tensor_alloc(N * GLM_SELECTED * sizeof(float));
    ds4_gpu_tensor *gate = ds4_gpu_tensor_alloc(N * GLM_SELECTED * H * sizeof(float));
    ds4_gpu_tensor *up = ds4_gpu_tensor_alloc(N * GLM_SELECTED * H * sizeof(float));
    ds4_gpu_tensor *mid = ds4_gpu_tensor_alloc(N * GLM_SELECTED * H * sizeof(float));
    ds4_gpu_tensor *down = ds4_gpu_tensor_alloc(N * GLM_SELECTED * D * sizeof(float));
    ds4_gpu_tensor *out = ds4_gpu_tensor_alloc(N * D * sizeof(float));
    int ok = ids && weights && x && reference && partial[0] && partial[1] && again &&
             xt && it && wt && gate && up && mid && down && out;
    if (!ok) goto done;
    for (uint32_t i = 0; i < N * D; i++) x[i] = random_input();
    for (uint32_t r = 0; r < N; r++)
        for (int s = 0; s < GLM_SELECTED; s++) {
            ids[r * GLM_SELECTED + s] = sel[(r * 3 + s) % GLM_SELECTED];
            weights[r * GLM_SELECTED + s] = (s + 1) / 36.0f;
        }
    ok = ds4_gpu_set_model_map(model, bytes) &&
         ds4_gpu_tensor_write(xt, 0, x, N * D * sizeof(float)) &&
         ds4_gpu_tensor_write(it, 0, ids, N * GLM_SELECTED * sizeof(int32_t)) &&
         ds4_gpu_tensor_write(wt, 0, weights, N * GLM_SELECTED * sizeof(float));
    setenv("DS4_TP_NO_KEEPALIVE", "1", 1);
    for (unsigned c = 0; c < sizeof(rows) / sizeof(*rows) && ok; c++) {
        const uint32_t n = rows[c];
        const bool pair_batch = n >= 32u;
        const uint32_t mid_stride = GLM_SELECTED * H;
        bool half_mid = true;
        ok = ds4_gpu_tensor_fill_f32(mid, NAN, N * GLM_SELECTED * H) &&
             ds4_gpu_tensor_fill_f32(out, NAN, N * D) &&
             (pair_batch ?
                 ds4_gpu_core_moe_pair_batch_tensor(out, mid, model, bytes, 0, tensor, 2 * tensor,
                     10, 10, 12, gate_expert, gate_row, gate_expert, gate_row,
                     down_expert, down_row, D, H, D, it, wt, E, GLM_SELECTED, 7.0f, 0,
                     xt, n, mid_stride, true, DS4_GPU_MOE_SUM_F32) :
                 ds4_gpu_routed_moe_batch_tensor(out, gate, up, mid, down, model, bytes,
                     0, tensor, 2 * tensor, 10, 12, gate_expert, gate_row,
                     down_expert, down_row, D, H, D,
                     it, wt, E, GLM_SELECTED, 7.0f, xt, 0, n, &half_mid, true)) &&
             ds4_gpu_tensor_read(out, 0, reference, n * D * sizeof(float));
        for (uint32_t rank = 0; rank < 2 && ok; rank++) {
            half_mid = true;
            ok = ds4_gpu_tp_init(rank, 2, NULL, 0, 0, 0, NULL, NULL) &&
                 ds4_gpu_tensor_fill_f32(mid, NAN, N * GLM_SELECTED * H) &&
                 ds4_gpu_tensor_fill_f32(out, NAN, N * D) &&
                 (pair_batch ?
                     ds4_gpu_core_moe_pair_batch_tensor(out, mid, model, bytes, 0, tensor, 2 * tensor,
                         10, 10, 12, gate_expert, gate_row, gate_expert, gate_row,
                         down_expert, down_row, D, H, D, it, wt, E, GLM_SELECTED, 7.0f, 0,
                         xt, n, mid_stride, true, DS4_GPU_MOE_SUM_F32) :
                     ds4_gpu_routed_moe_batch_tensor(out, gate, up, mid, down, model, bytes,
                         0, tensor, 2 * tensor, 10, 12, gate_expert, gate_row,
                         down_expert, down_row, D, H, D,
                         it, wt, E, GLM_SELECTED, 7.0f, xt, 0, n, &half_mid, true)) &&
                 ds4_gpu_tensor_read(out, 0, partial[rank], n * D * sizeof(float));
            if (ok) {
                half_mid = true;
                ok = ds4_gpu_tensor_fill_f32(mid, NAN, N * GLM_SELECTED * H) &&
                     ds4_gpu_tensor_fill_f32(out, NAN, N * D) &&
                     (pair_batch ?
                         ds4_gpu_core_moe_pair_batch_tensor(out, mid, model, bytes, 0, tensor, 2 * tensor,
                             10, 10, 12, gate_expert, gate_row, gate_expert, gate_row,
                             down_expert, down_row, D, H, D, it, wt, E, GLM_SELECTED, 7.0f, 0,
                             xt, n, mid_stride, true, DS4_GPU_MOE_SUM_F32) :
                         ds4_gpu_routed_moe_batch_tensor(out, gate, up, mid, down, model, bytes,
                             0, tensor, 2 * tensor, 10, 12, gate_expert, gate_row,
                             down_expert, down_row, D, H, D,
                             it, wt, E, GLM_SELECTED, 7.0f, xt, 0, n, &half_mid, true)) &&
                     ds4_gpu_tensor_read(out, 0, again, n * D * sizeof(float));
                for (uint32_t j = 0; j < n * D && ok; j++) {
                    ok = again[j] == partial[rank][j] ||
                         (isnan(again[j]) && isnan(partial[rank][j]));
                    if (!ok)
                        fprintf(stderr, "GLM-5.3 Q2_K prefill rank=%u rows=%u moves between identical calls at index=%u: %g then %g\n",
                                rank, n, j, partial[rank][j], again[j]);
                }
            }
            ds4_gpu_tp_shutdown();
        }
        for (uint32_t j = 0; j < n * D && ok; j++) {
            const float v = partial[0][j] + partial[1][j];
            ok = isfinite(v) && isfinite(reference[j]) &&
                 fabsf(v - reference[j]) <= 2e-5f * (1.0f + fabsf(reference[j]));
            if (!ok)
                fprintf(stderr, "GLM-5.3 Q2_K prefill rows=%u index=%u world one=%g rank0=%g rank1=%g\n",
                        n, j, reference[j], partial[0][j], partial[1][j]);
        }
        fprintf(stderr, "GLM-5.3 Q2_K tensor %s rows=%u versus the world-one answer: %s\n",
                pair_batch ? "pair batch" : "verify batch", n, ok ? "PASS" : "FAIL");
    }
    unsetenv("DS4_TP_NO_KEEPALIVE");
done:
    ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(it); ds4_gpu_tensor_free(wt);
    ds4_gpu_tensor_free(gate); ds4_gpu_tensor_free(up); ds4_gpu_tensor_free(mid);
    ds4_gpu_tensor_free(down); ds4_gpu_tensor_free(out);
    ds4_gpu_cleanup();
    free(ids); free(weights); free(x); free(reference); free(again);
    free(partial[0]); free(partial[1]); free(model);
    return ok;
}

static int check_address_batch(const void *model, uint64_t bytes,
                               uint64_t up_off, uint64_t down_off) {
    enum { T = 512 };
    FILE *source = tmpfile();
    const uint64_t xb = T * INPUT * sizeof(float), ob = T * OUTPUT * sizeof(float);
    const uint64_t mb = T * SELECTED * MID * sizeof(float), ib = T * SELECTED * sizeof(int32_t);
    float *x = malloc(xb), *weights = malloc(ib), *reference = malloc(ob), *actual = malloc(ob);
    int32_t *ids = malloc(ib);
    ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc(xb), *it = ds4_gpu_tensor_alloc(ib);
    ds4_gpu_tensor *wt = ds4_gpu_tensor_alloc(ib), *gate = ds4_gpu_tensor_alloc(mb);
    ds4_gpu_tensor *up = ds4_gpu_tensor_alloc(mb), *mid = ds4_gpu_tensor_alloc(mb);
    ds4_gpu_tensor *experts = ds4_gpu_tensor_alloc(T * SELECTED * OUTPUT * sizeof(float));
    ds4_gpu_tensor *out = ds4_gpu_tensor_alloc(ob);
    int ok = source && fwrite(model, 1, bytes, source) == bytes && fflush(source) == 0 &&
        ds4_gpu_set_model_fd(fileno(source)) &&
        x && weights && reference && actual && ids && xt && it && wt && gate && up && mid && experts && out;
    if (!ok) goto done;
    for (uint32_t i = 0; i < T * INPUT; i++) x[i] = random_input();
    for (int t = 0; t < T; t++) for (int k = 0; k < SELECTED; k++) {
        ids[t * SELECTED + k] = (t * 13 + k * 17) % EXPERTS;
        weights[t * SELECTED + k] = (k + 1) / 21.0f;
    }
    ds4_gpu_set_ssd_streaming(true);
    ds4_gpu_set_streaming_expert_cache_budget(EXPERTS);
    ds4_gpu_set_streaming_expert_cache_expert_bytes(
        2u * MID * sizeof(iq2_block) + OUTPUT * 2u * sizeof(q2_block));
    ok = ds4_gpu_tensor_write(xt, 0, x, xb) && ds4_gpu_tensor_write(it, 0, ids, ib) &&
         ds4_gpu_tensor_write(wt, 0, weights, ib);
    const uint32_t sizes[] = {169, 170, 171, 257, 512};
    for (unsigned c = 0; ok && c < sizeof(sizes) / sizeof(*sizes); c++) {
        for (int split = 1; split >= 0 && ok; split--) {
            for (uint32_t start = 0; start < sizes[c] && ok;) {
                uint32_t n = sizes[c] - start;
                if (split && n > 128) n = 128;
                ds4_gpu_tensor *xr = ds4_gpu_tensor_view(xt, (uint64_t)start * INPUT * 4u, (uint64_t)n * INPUT * 4u);
                ds4_gpu_tensor *ir = ds4_gpu_tensor_view(it, (uint64_t)start * SELECTED * 4u, (uint64_t)n * SELECTED * 4u);
                ds4_gpu_tensor *wr = ds4_gpu_tensor_view(wt, (uint64_t)start * SELECTED * 4u, (uint64_t)n * SELECTED * 4u);
                bool half = true;
                ok = xr && ir && wr && ds4_gpu_begin_commands() &&
                    ds4_gpu_routed_moe_batch_tensor(out, gate, up, mid, experts,
                        model, bytes, 0, up_off, down_off, 16, 10,
                        MID * sizeof(iq2_block), sizeof(iq2_block),
                        OUTPUT * 2u * sizeof(q2_block), 2u * sizeof(q2_block),
                        INPUT, MID, OUTPUT, ir, wr, EXPERTS, SELECTED, 7.0f,
                        xr, 0, n, &half, false) && !half;
                if (ds4_gpu_commands_active() && !ds4_gpu_end_commands()) ok = 0;
                if (ok) ok = ds4_gpu_tensor_read(out, 0,
                    (split ? reference : actual) + (uint64_t)start * OUTPUT, (uint64_t)n * OUTPUT * 4u);
                ds4_gpu_tensor_free(xr); ds4_gpu_tensor_free(ir); ds4_gpu_tensor_free(wr);
                start += n;
            }
        }
        for (uint32_t i = 0; ok && i < sizes[c] * OUTPUT; i++)
            ok = isfinite(actual[i]) && reference[i] == actual[i];
        fprintf(stderr, "SSD IQ2/Q2 batch versus split batches, rows=%u: %s\n", sizes[c], ok ? "PASS" : "FAIL");
    }
done:
    ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(it); ds4_gpu_tensor_free(wt);
    ds4_gpu_tensor_free(gate); ds4_gpu_tensor_free(up); ds4_gpu_tensor_free(mid);
    ds4_gpu_tensor_free(experts); ds4_gpu_tensor_free(out);
    free(x); free(weights); free(reference); free(actual); free(ids);
    ds4_gpu_set_model_fd(-1);
    if (source) fclose(source);
    return ok;
}

static int check_glm_batch_decode(uint32_t gate_type, uint32_t down_type, bool as_verify) {
    enum { NS = 8, ROWS = 8 };
    const uint32_t D = 6144, H = 2048, E = 256;
    const uint64_t gblk = gate_type == 12 ? sizeof(q4_block) : sizeof(q2_block);
    const uint64_t dblk = down_type == 12 ? sizeof(q4_block) : sizeof(q2_block);
    const uint64_t gate_row = D / 256 * gblk, down_row = H / 256 * dblk;
    const uint64_t gate_expert = (uint64_t)H * gate_row, down_expert = (uint64_t)D * down_row;
    const uint64_t tensor = (uint64_t)E * gate_expert;
    const uint64_t bytes = 2 * tensor + (uint64_t)E * down_expert;
    void *model = NULL;
    if (posix_memalign(&model, getpagesize(), bytes)) return 0;
    uint32_t *words = model;
    for (uint64_t i = 0; i < bytes / 4; i++) words[i] = random_u32();
    for (int w = 0; w < 3; w++) {
        const uint64_t at = (uint64_t)w * tensor, span = w < 2 ? tensor : (uint64_t)E * down_expert;
        const uint64_t blk = w < 2 ? gblk : dblk;
        for (uint64_t j = 0; j < span / blk; j++) {
            uint16_t *dd = (uint16_t *)((char *)model + at + j * blk + (blk == sizeof(q4_block) ? 0 : blk - 4));
            const uint16_t base = blk == sizeof(q4_block) ? 0x1800 : 0x2000;
            dd[0] = random_scale(base);
            dd[1] = random_scale(base);
        }
    }
    int32_t ids[ROWS * NS];
    float weights[ROWS * NS];
    const int32_t pool[] = {0, 3, 7, 11, 19, 64, 101, 127, 150, 163, 201, 230, 255};
    for (uint32_t r = 0; r < ROWS; r++) for (int s = 0; s < NS; s++) {
        ids[r * NS + s] = pool[(r * 5 + s * 3) % 13];
        weights[r * NS + s] = (s + 1) / 37.0f + r / 101.0f;
    }
    for (uint32_t r = 0; r < ROWS; r++) for (int s = 1; s < NS; s++) for (int q = 0; q < s; q++)
        if (ids[r * NS + s] == ids[r * NS + q]) ids[r * NS + s] = (ids[r * NS + s] + 17 * (s + 1)) % E;
    float *x = malloc((uint64_t)ROWS * D * sizeof(float));
    float *reference = malloc((uint64_t)ROWS * D * sizeof(float));
    float *actual = malloc((uint64_t)ROWS * D * sizeof(float));
    ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc((uint64_t)ROWS * D * sizeof(float));
    ds4_gpu_tensor *it = ds4_gpu_tensor_alloc(sizeof(ids));
    ds4_gpu_tensor *wt = ds4_gpu_tensor_alloc(sizeof(weights));
    ds4_gpu_tensor *gate = ds4_gpu_tensor_alloc((uint64_t)ROWS * NS * H * sizeof(float));
    ds4_gpu_tensor *up = ds4_gpu_tensor_alloc((uint64_t)ROWS * NS * H * sizeof(float));
    ds4_gpu_tensor *mid = ds4_gpu_tensor_alloc((uint64_t)ROWS * NS * H * sizeof(float));
    ds4_gpu_tensor *down = ds4_gpu_tensor_alloc((uint64_t)ROWS * NS * D * sizeof(float));
    ds4_gpu_tensor *out = ds4_gpu_tensor_alloc((uint64_t)ROWS * D * sizeof(float));
    int ok = model && x && reference && actual && xt && it && wt && gate && up && mid && down && out;
    if (ok) {
        for (uint64_t i = 0; i < (uint64_t)ROWS * D; i++)
            x[i] = random_input();
        ok = ds4_gpu_set_model_map(model, bytes) &&
             ds4_gpu_tensor_write(xt, 0, x, (uint64_t)ROWS * D * sizeof(float)) &&
             ds4_gpu_tensor_write(it, 0, ids, sizeof(ids)) &&
             ds4_gpu_tensor_write(wt, 0, weights, sizeof(weights));
    }
    for (uint32_t r = 0; r < ROWS && ok; r++) {
        ds4_gpu_tensor *xr = ds4_gpu_tensor_view(xt, (uint64_t)r * D * sizeof(float), D * sizeof(float));
        ds4_gpu_tensor *ir = ds4_gpu_tensor_view(it, (uint64_t)r * NS * sizeof(int32_t), NS * sizeof(int32_t));
        ds4_gpu_tensor *wr = ds4_gpu_tensor_view(wt, (uint64_t)r * NS * sizeof(float), NS * sizeof(float));
        ok = xr && ir && wr && ds4_gpu_tensor_fill_f32(out, NAN, (uint64_t)ROWS * D) &&
             ds4_gpu_routed_moe_one_tensor(out, gate, up, mid, down, model, bytes, 0, tensor, 2 * tensor,
                 gate_type, down_type, gate_expert, gate_row, down_expert, down_row, D, H, D,
                 ir, wr, E, NS, 0.0f, xr, NULL, 3, true) &&
             ds4_gpu_tensor_read(out, 0, reference + (uint64_t)r * D, D * sizeof(float));
        ds4_gpu_tensor_free(xr); ds4_gpu_tensor_free(ir); ds4_gpu_tensor_free(wr);
    }
    int exact = ok;
    for (uint32_t n = 1; n <= ROWS && ok; n++) {
        bool half_mid = false;
        if (as_verify) ds4_gpu_core_mm_same_input(1);
        ok = ds4_gpu_tensor_fill_f32(mid, NAN, (uint64_t)ROWS * NS * H) &&
             ds4_gpu_tensor_fill_f32(out, NAN, (uint64_t)ROWS * D) &&
             ds4_gpu_routed_moe_batch_tensor(out, gate, up, mid, down, model, bytes, 0, tensor, 2 * tensor,
                 gate_type, down_type, gate_expert, gate_row, down_expert, down_row, D, H, D,
                 it, wt, E, NS, 0.0f, xt, 3, n, &half_mid, !as_verify) &&
             ds4_gpu_tensor_read(out, 0, actual, (uint64_t)ROWS * D * sizeof(float));
        uint32_t bad = 0, first = 0;
        double worst = 0.0;
        for (uint64_t j = 0; j < (uint64_t)n * D && ok; j++) {
            if (!(isfinite(actual[j]) && actual[j] == reference[j])) {
                if (!bad) first = (uint32_t)j;
                bad++;
                const double dlt = fabs((double)actual[j] - reference[j]);
                if (isfinite(dlt) && dlt > worst) worst = dlt;
            }
        }
        if (as_verify) ds4_gpu_core_mm_same_input(0);
        fprintf(stderr, "GLM-5.3 gate type %u down type %u batch rows=%u%s against one-row decode: %s",
                gate_type, down_type, n, as_verify ? " (as the verify rows call it)" : "", ok && !bad ? "PASS (bit for bit)\n" : "FAIL");
        if (ok && bad) fprintf(stderr, " %u of %u values differ, first index %u (row %u): one-row %.9g batch %.9g, worst %.3g%s\n",
                               bad, n * D, first, first / D, reference[first], actual[first], worst, half_mid ? ", half mid" : "");
        if (bad) exact = 0;
    }
    ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(it); ds4_gpu_tensor_free(wt);
    ds4_gpu_tensor_free(gate); ds4_gpu_tensor_free(up); ds4_gpu_tensor_free(mid);
    ds4_gpu_tensor_free(down); ds4_gpu_tensor_free(out);
    free(x); free(reference); free(actual); free(model);
    return ok && exact;
}

int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "--glm-decode")) {
        if (!ds4_gpu_init()) return 1;
        ds4_gpu_set_quality(false);
        ds4_gpu_set_ssd_streaming(false);
        ds4_gpu_core_moe_pair_take_q2(true);
        const int a = check_glm_batch_decode(10, 12, false);
        const int b = check_glm_batch_decode(10, 10, false);
        const int c = check_glm_batch_decode(10, 12, true);
        const int d = check_glm_batch_decode(12, 12, false);
        const int f = check_glm_batch_decode(12, 12, true);
        ds4_gpu_cleanup();
        return a && b && c && d && f ? 0 : 1;
    }
    if (argc == 2 && !strcmp(argv[1], "--v41-q4-decode")) {
        if (!ds4_gpu_init()) return 1;
        ds4_gpu_set_quality(false);
        ds4_gpu_set_ssd_streaming(false);
        return check_static_batch(true) ? 0 : 1;
    }
    const bool address = argc == 2 && !strcmp(argv[1], "--ssd-address");
    const bool v41_tp = argc == 2 && !strcmp(argv[1], "--v41-tp");
    const bool v41_decode = argc == 2 && !strcmp(argv[1], "--v41-decode");
    const bool v41 = v41_tp || v41_decode || (argc == 2 && !strcmp(argv[1], "--v41"));
    if (argc != 1 && !address && !v41) {
        fprintf(stderr, "usage: %s [--ssd-address | --v41 | --v41-tp | --v41-decode | --v41-q4-decode | --glm-decode]\n", argv[0]);
        return 1;
    }
    if (v41) { INPUT = 5120; MID = 2304; OUTPUT = 5124; EXPERTS = 384; }
    if (v41_decode) OUTPUT = 5120;
    const uint64_t page = getpagesize();
    const uint64_t up_off = aligned((uint64_t)EXPERTS * MID * INPUT / 256 * sizeof(iq2_block), page);
    const uint64_t down_off = up_off * 2;
    const uint64_t model_size = aligned(down_off + (uint64_t)EXPERTS * OUTPUT * MID / 256 * sizeof(q2_block), page);
    void *model = NULL;
    if (posix_memalign(&model, page, model_size)) return 1;
    memset(model, 0, model_size);
    for (uint64_t off = 0; off < down_off; off += up_off) {
        iq2_block *w = (iq2_block *)((char *)model + off);
        for (uint64_t b = 0; b < (uint64_t)EXPERTS * MID * INPUT / 256; b++) {
            w[b].d = random_scale(0x1400);
            for (uint32_t j = 0; j < sizeof(w[b].qs); j++) w[b].qs[j] = random_u32();
        }
    }
    q2_block *w = (q2_block *)((char *)model + down_off);
    for (uint64_t b = 0; b < (uint64_t)EXPERTS * OUTPUT * MID / 256; b++) {
        w[b].d = random_scale(0x2000); w[b].dmin = random_scale(0x2000);
        for (uint32_t j = 0; j < sizeof(w[b].scales); j++) w[b].scales[j] = random_u32();
        for (uint32_t j = 0; j < sizeof(w[b].qs); j++) w[b].qs[j] = random_u32();
    }
    int ok = ds4_gpu_init() && ds4_gpu_set_model_map(model, model_size);
    ds4_gpu_set_quality(false);
    ds4_gpu_set_ssd_streaming(false);
    if (v41_decode) {
        setenv("DS4_TP_NO_KEEPALIVE", "1", 1);
        for (int rank = -1; rank < 2 && ok; rank++) {
            if (rank >= 0) ok = ds4_gpu_tp_init((uint32_t)rank, 2, NULL, 0, 0, 0, NULL, NULL);
            for (uint32_t rows = 1; rows <= 9 && ok; rows++)
                ok = check_case(model, model_size, up_off, down_off, rows, false, rank);
            if (rank >= 0) ds4_gpu_tp_shutdown();
        }
        unsetenv("DS4_TP_NO_KEEPALIVE");
        ds4_gpu_cleanup();
        free(model);
        return ok ? 0 : 1;
    }
    if (v41_tp) {
        setenv("DS4_TP_NO_KEEPALIVE", "1", 1);
        const uint32_t shares[][2] = {{0, 0}, {346, 38}, {383, 1}, {96, 288}};
        const uint32_t tp_sizes[] = {512, 513, 2048, 6000, 8192};
        for (unsigned s = 0; s < sizeof(shares) / sizeof(*shares) && ok; s++) {
            for (uint32_t rank = 0; rank < 2 && ok; rank++) {
                ok = ds4_gpu_tp_init(rank, 2, NULL, 0, 0, 0, NULL, NULL);
                ds4_gpu_tp_set_expert_shares(shares[s][0] ? shares[s] : NULL, shares[s][0] ? 2u : 0u);
                own_first = rank ? shares[s][0] : 0u;
                own_count = shares[s][rank];
                for (unsigned i = 0; i < sizeof(tp_sizes) / sizeof(*tp_sizes) && ok; i++)
                    ok = check_case(model, model_size, up_off, down_off, tp_sizes[i], false, (int)rank);
                fprintf(stderr, "V4.1 packed pass by rank, shares %u+%u, rank %u, rows 512 to 8192, "
                                "out and owned pairs against the zero-filled pass: %s\n",
                        shares[s][0], shares[s][1], rank, ok ? "PASS" : "FAIL");
                ds4_gpu_tp_set_expert_shares(NULL, 0);
                ds4_gpu_tp_shutdown();
            }
        }
        const uint32_t three[3] = {150, 117, 117};
        const uint32_t three_sizes[] = {513, 6000};
        for (uint32_t rank = 0; rank < 3 && ok; rank++) {
            ok = ds4_gpu_tp_init(rank, 3, NULL, 0, 0, 0, NULL, NULL);
            ds4_gpu_tp_set_expert_shares(three, 3);
            own_first = rank == 0 ? 0u : rank == 1 ? three[0] : three[0] + three[1];
            own_count = three[rank];
            for (unsigned i = 0; i < sizeof(three_sizes) / sizeof(*three_sizes) && ok; i++)
                ok = check_case(model, model_size, up_off, down_off, three_sizes[i], false, (int)rank);
            fprintf(stderr, "V4.1 packed pass by rank, shares 150+117+117, rank %u of 3, rows 513 and 6000, "
                            "out and owned pairs against the zero-filled pass: %s\n", rank, ok ? "PASS" : "FAIL");
            ds4_gpu_tp_set_expert_shares(NULL, 0);
            ds4_gpu_tp_shutdown();
        }
        own_first = own_count = 0;
        unsetenv("DS4_TP_NO_KEEPALIVE");
        ds4_gpu_cleanup();
        free(model);
        return ok ? 0 : 1;
    }
    if (address) {
        if (ok) ok = check_address_batch(model, model_size, up_off, down_off);
        ds4_gpu_cleanup();
        free(model);
        return ok ? 0 : 1;
    }
    const uint32_t sizes[] = {511, 512, 513, 1024, 2048, 4096, 8191, 8192, 8193, 512};
    for (unsigned i = 0; i < sizeof(sizes) / sizeof(*sizes) && ok; i++)
        ok = check_case(model, model_size, up_off, down_off, sizes[i], false, -1);
    if (v41 && ok) {
        ds4_gpu_set_ssd_streaming(true);
        ds4_gpu_set_streaming_expert_cache_budget(EXPERTS);
        for (unsigned i = 0; i < sizeof(sizes) / sizeof(*sizes) && ok; i++)
            ok = check_case(model, model_size, up_off, down_off, sizes[i], false, -1);
    }
    ds4_gpu_cleanup();
    free(model);
    if (!ok || v41) return ok ? 0 : 1;

    const uint64_t mx_up = aligned((uint64_t)EXPERTS * MID * INPUT / 32 * sizeof(mxfp4_block), page);
    const uint64_t mx_down = mx_up * 2;
    const uint64_t mx_size = aligned(mx_down + (uint64_t)EXPERTS * OUTPUT * MID / 32 * sizeof(mxfp4_block), page);
    if (posix_memalign(&model, page, mx_size)) return 1;
    memset(model, 0, mx_size);
    const uint64_t offsets[] = {0, mx_up, mx_down};
    for (int i = 0; i < 3; i++) {
        mxfp4_block *b = (mxfp4_block *)((char *)model + offsets[i]);
        const uint64_t count = (uint64_t)EXPERTS * (i == 2 ? OUTPUT * MID : MID * INPUT) / 32;
        for (uint64_t j = 0; j < count; j++) {
            b[j].e = 118 + random_u32() % 5;
            for (int q = 0; q < 16; q++) b[j].qs[q] = random_u32();
        }
    }
    ok = ds4_gpu_init() && ds4_gpu_set_model_map(model, mx_size);
    ds4_gpu_set_quality(false);
    ds4_gpu_set_ssd_streaming(false);
    setenv("DS4_TP_NO_KEEPALIVE", "1", 1);
    for (uint32_t rank = 0; rank < 2 && ok; rank++) {
        ok = ds4_gpu_tp_init(rank, 2, NULL, 0, 0, 0, NULL, NULL);
        for (unsigned i = 0; i < sizeof(sizes) / sizeof(*sizes) && ok; i++)
            ok = check_case(model, mx_size, mx_up, mx_down, sizes[i], true, (int)rank);
        for (uint32_t n = 2; n <= 6 && ok; n++)
            ok = check_case(model, mx_size, mx_up, mx_down, n, true, (int)rank);
        ds4_gpu_tp_shutdown();
    }
    unsetenv("DS4_TP_NO_KEEPALIVE");
    ds4_gpu_cleanup();
    free(model);
    if (ok) {
        ok = ds4_gpu_init();
        if (ok && ds4_gpu_device_is_m5_apple_silicon()) ok = check_static_batch(false);
        ds4_gpu_cleanup();
    }
    if (ok) {
        ok = ds4_gpu_init();
        if (ok) ok = check_q2k_tp_decode();
        ds4_gpu_cleanup();
    }
    if (ok) {
        ok = ds4_gpu_init();
        if (ok) ok = check_q2k_tp_prefill();
        ds4_gpu_cleanup();
    }
    return ok ? 0 : 1;
}

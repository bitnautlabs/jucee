#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "ds4.h"
#include "ds4_gpu.h"
#include "ds4_image.h"

bool ds4_log_is_tty(FILE *fp) {
    (void)fp;
    return false;
}

enum { HEADS = 2, DIM = 512, RATIO = 4, TOP_K = 512, MAX_TOKENS = 8, MAX_COMP = 520 };

static int g_failures;

static void require(bool ok, const char *what) {
    if (!ok) {
        fprintf(stderr, "FAIL: %s\n", what);
        exit(1);
    }
}

static float neg_inf(void) {
    const uint32_t bits = 0xff800000u;
    float v;
    memcpy(&v, &bits, sizeof(v));
    return v;
}

static float comp_value(uint32_t c) {
    return c >= 511 ? 8.0f : (float)(c % 7 + 1) / 8.0f;
}

static float raw_value(uint32_t k) {
    return (float)(k + 1) / 16.0f;
}

static void measure_future_selection(void) {
    const uint32_t pos0 = 2044, tokens = MAX_TOKENS, n_comp = (pos0 + tokens) / RATIO;
    ds4_gpu_tensor *scores = ds4_gpu_tensor_alloc((uint64_t)tokens * n_comp * sizeof(float));
    ds4_gpu_tensor *selected = ds4_gpu_tensor_alloc((uint64_t)tokens * TOP_K * sizeof(int32_t));
    ds4_gpu_tensor *mask = ds4_gpu_tensor_alloc((uint64_t)tokens * n_comp * sizeof(float));
    float *host = malloc((size_t)tokens * n_comp * sizeof(float));
    require(scores && selected && mask && host, "allocate the selection measurement");
    uint32_t seed = 0x2545f491u;
    for (uint32_t t = 0; t < tokens; t++) {
        const uint32_t visible = (pos0 + t + 1) / RATIO;
        for (uint32_t c = 0; c < n_comp; c++) {
            seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
            host[t * n_comp + c] = c < visible ? (float)(seed & 0xffff) / 65536.0f : neg_inf();
        }
    }
    require(ds4_gpu_tensor_write(scores, 0, host, (uint64_t)tokens * n_comp * sizeof(float)) != 0, "write scores");
    require(ds4_gpu_indexer_topk_tensor(selected, scores, n_comp, tokens, TOP_K) != 0, "indexer top-k");
    require(ds4_gpu_core_topk_mask_tensor(mask, selected, n_comp, tokens, TOP_K) != 0, "top-k mask");
    require(ds4_gpu_tensor_read(mask, 0, host, (uint64_t)tokens * n_comp * sizeof(float)) != 0, "read mask");
    uint32_t future = 0;
    for (uint32_t t = 0; t < tokens; t++) {
        const uint32_t visible = (pos0 + t + 1) / RATIO;
        for (uint32_t c = visible; c < n_comp; c++) {
            if (host[t * n_comp + c] == 0.0f) future++;
        }
    }
    printf("selection: %u future compressed rows enabled by top-k over %u rows at position %u "
           "(top_k %u, ratio %u)\n", future, tokens, pos0, TOP_K, RATIO);
    require(future > 0, "the top-k selects no future row here, so the attention cases test nothing");
    free(host);
    ds4_gpu_tensor_free(mask);
    ds4_gpu_tensor_free(selected);
    ds4_gpu_tensor_free(scores);
}

static bool chosen(uint32_t mode, uint32_t t, uint32_t c) {
    return c < TOP_K && mode != 3 && (mode != 2 || (c + t) % 3 != 1);
}

static uint32_t check_rows(const float *actual, uint32_t tokens, uint32_t pos0, uint32_t n_comp,
                           uint32_t mode, uint32_t image_end, uint32_t raw_first_pos,
                           float *max_error) {
    uint32_t bad = 0;
    for (uint32_t t = 0; t < tokens; t++) {
        const uint32_t qpos = pos0 + t;
        float sum = 0.0f;
        uint32_t count = 1;
        const uint32_t last_raw = t < image_end ? image_end - 1 : t;
        for (uint32_t k = 0; k <= last_raw; k++) {
            sum += raw_value(raw_first_pos + k - pos0);
            count++;
        }
        for (uint32_t c = 0; c < n_comp; c++) {
            if (c >= (qpos + 1) / RATIO) continue;
            if (mode != 0 && !chosen(mode, t, c)) continue;
            sum += comp_value(c);
            count++;
        }
        const float expected = sum / (float)count;
        for (uint32_t d = 0; d < HEADS * DIM; d++) {
            const float a = actual[(uint64_t)t * HEADS * DIM + d];
            const float e = fabsf(a - expected);
            if (!(e <= 0.001f)) bad++;
            if (e > *max_error || isnan(a)) *max_error = isnan(a) ? INFINITY : e;
        }
    }
    return bad;
}

int main(void) {
    const uint64_t page = (uint64_t)getpagesize();
    void *model = NULL;
    require(posix_memalign(&model, (size_t)page, (size_t)page) == 0, "model page");
    memset(model, 0, (size_t)page);
    require(ds4_gpu_set_model_map(model, page) != 0, "map the zero sinks page");

    measure_future_selection();

    const uint64_t out_bytes = (uint64_t)MAX_TOKENS * HEADS * DIM * sizeof(float);
    ds4_gpu_tensor *q = ds4_gpu_tensor_alloc(out_bytes);
    ds4_gpu_tensor *out = ds4_gpu_tensor_alloc(out_bytes);
    ds4_gpu_tensor *raw = ds4_gpu_tensor_alloc((uint64_t)MAX_TOKENS * DIM * sizeof(float));
    ds4_gpu_tensor *comp = ds4_gpu_tensor_alloc((uint64_t)MAX_COMP * DIM * sizeof(float));
    ds4_gpu_tensor *comp_half = ds4_gpu_tensor_alloc((uint64_t)MAX_COMP * DIM * sizeof(uint16_t));
    ds4_gpu_tensor *mask_base = ds4_gpu_tensor_alloc(((uint64_t)MAX_TOKENS * MAX_COMP + 4) * sizeof(float));
    ds4_gpu_tensor *mask = mask_base
        ? ds4_gpu_tensor_view(mask_base, 4 * sizeof(float), (uint64_t)MAX_TOKENS * MAX_COMP * sizeof(float))
        : NULL;
    float *values = malloc((size_t)MAX_COMP * DIM * sizeof(float));
    float *selected = malloc((size_t)MAX_TOKENS * MAX_COMP * sizeof(float));
    float *actual = malloc((size_t)out_bytes);
    float *poison = malloc((size_t)out_bytes);
    require(q && out && raw && comp && comp_half && mask && values && selected && actual && poison,
            "allocate the attention cases");
    for (uint64_t i = 0; i < out_bytes / sizeof(float); i++) poison[i] = NAN;
    require(ds4_gpu_tensor_fill_f32(q, 0.0f, (uint64_t)MAX_TOKENS * HEADS * DIM) != 0, "zero q");
    for (uint32_t c = 0; c < MAX_COMP; c++)
        for (uint32_t d = 0; d < DIM; d++) values[(uint64_t)c * DIM + d] = comp_value(c);
    require(ds4_gpu_tensor_write(comp, 0, values, (uint64_t)MAX_COMP * DIM * sizeof(float)) != 0, "write comp");
    require(ds4_gpu_tensor_copy_f32_to_f16(comp_half, 0, comp, 0, (uint64_t)MAX_COMP * DIM) != 0, "comp to f16");

    const uint32_t positions[] = {0, 1, 2044, 2048};
    const uint32_t row_counts[] = {1, 5, MAX_TOKENS};
    const uint32_t vocab = 129280;
    uint32_t cases = 0;
    float max_error = 0.0f;
    for (size_t pi = 0; pi < sizeof(positions) / sizeof(positions[0]); pi++) {
        for (size_t ri = 0; ri < sizeof(row_counts) / sizeof(row_counts[0]); ri++) {
            const uint32_t pos0 = positions[pi], tokens = row_counts[ri];
            const uint32_t n_comp = (pos0 + tokens) / RATIO;
            for (uint32_t k = 0; k < tokens; k++)
                for (uint32_t d = 0; d < DIM; d++) values[(uint64_t)k * DIM + d] = raw_value(k);
            require(ds4_gpu_tensor_write(raw, 0, values, (uint64_t)tokens * DIM * sizeof(float)) != 0, "write raw");
            for (uint32_t c = 0; c < MAX_COMP; c++)
                for (uint32_t d = 0; d < DIM; d++) values[(uint64_t)c * DIM + d] = comp_value(c);
            for (uint32_t mode = 0; mode < 4; mode++) {
                for (uint32_t t = 0; t < tokens; t++)
                    for (uint32_t c = 0; c < n_comp; c++)
                        selected[t * n_comp + c] = chosen(mode, t, c) ? 0.0f : neg_inf();
                if (n_comp)
                    require(ds4_gpu_tensor_write(mask, 0, selected, (uint64_t)tokens * n_comp * sizeof(float)) != 0,
                            "write selection");
                for (uint32_t half = 0; half < 2; half++) {
                    for (uint32_t visual = 0; visual < 2; visual++) {
                        if (visual && tokens < 5) continue;
                        if (n_comp == 0 && mode != 0) continue;
                        int32_t image_tokens[MAX_TOKENS];
                        for (uint32_t t = 0; t < tokens; t++) image_tokens[t] = 1;
                        if (visual) {
                            image_tokens[0] = (int32_t)(vocab + DS4_DEEPSEEK4_IMAGE_START);
                            image_tokens[1] = (int32_t)(vocab + DS4_DEEPSEEK4_IMAGE_PAD);
                            image_tokens[2] = (int32_t)(vocab + DS4_DEEPSEEK4_IMAGE_PAD);
                            image_tokens[3] = (int32_t)(vocab + DS4_DEEPSEEK4_IMAGE_END);
                        }
                        require(ds4_gpu_tensor_write(out, 0, poison, out_bytes) != 0, "poison out");
                        int ok;
                        if (visual) {
                            ok = ds4_gpu_attention_visual_mixed_batch_heads_tensor(
                                out, model, page, 0, q, raw, half ? comp_half : comp, half,
                                mask, mode != 0, image_tokens, vocab, tokens, pos0, tokens, tokens, 0,
                                n_comp, 128, RATIO, HEADS, DIM);
                        } else {
                            ok = ds4_gpu_attention_decode_mixed_batch_heads_tensor(
                                out, model, page, 0, q, raw, half ? comp_half : comp, half,
                                mask, mode != 0, tokens, pos0, tokens, tokens, 0,
                                n_comp, 128, RATIO, HEADS, DIM);
                        }
                        require(ok != 0, visual ? "visual mixed batch attention" : "decode mixed batch attention");
                        require(ds4_gpu_tensor_read(out, 0, actual, (uint64_t)tokens * HEADS * DIM * sizeof(float)) != 0,
                                "read out");
                        const uint32_t bad = check_rows(actual, tokens, pos0, n_comp, mode,
                                                        visual ? 4u : 0u, pos0, &max_error);
                        if (bad) {
                            fprintf(stderr, "FAIL: %s pos0 %u rows %u mode %u comp %s: %u values off\n",
                                    visual ? "visual" : "decode", pos0, tokens, mode, half ? "f16" : "f32", bad);
                            g_failures++;
                        }
                        cases++;
                    }
                }
            }
        }
    }

    const uint32_t prefill_tokens[] = {8};
    for (size_t pi = 0; pi < sizeof(prefill_tokens) / sizeof(prefill_tokens[0]); pi++) {
        const uint32_t tokens = prefill_tokens[pi], n_comp = tokens / RATIO;
        for (uint32_t k = 0; k < tokens; k++)
            for (uint32_t d = 0; d < DIM; d++) values[(uint64_t)k * DIM + d] = raw_value(k);
        require(ds4_gpu_tensor_write(raw, 0, values, (uint64_t)tokens * DIM * sizeof(float)) != 0, "write raw");
        for (uint32_t mode = 1; mode < 4; mode++) {
            for (uint32_t t = 0; t < tokens; t++)
                for (uint32_t c = 0; c < n_comp; c++)
                    selected[t * n_comp + c] = chosen(mode, t, c) ? 0.0f : neg_inf();
            require(ds4_gpu_tensor_write(mask, 0, selected, (uint64_t)tokens * n_comp * sizeof(float)) != 0,
                    "write selection");
            for (uint32_t half = 0; half < 2; half++) {
                require(ds4_gpu_tensor_write(out, 0, poison, out_bytes) != 0, "poison out");
                require(ds4_gpu_attention_prefill_masked_mixed_heads_tensor(
                            out, model, page, 0, q, raw, half ? comp_half : comp, half, mask,
                            tokens, n_comp, 128, RATIO, HEADS, DIM) != 0,
                        "masked prefill attention");
                require(ds4_gpu_tensor_read(out, 0, actual, (uint64_t)tokens * HEADS * DIM * sizeof(float)) != 0,
                        "read out");
                const uint32_t bad = check_rows(actual, tokens, 0, n_comp, mode, 0, 0, &max_error);
                if (bad) {
                    fprintf(stderr, "FAIL: masked prefill rows %u mode %u comp %s: %u values off\n",
                            tokens, mode, half ? "f16" : "f32", bad);
                    g_failures++;
                }
                cases++;
            }
        }
    }

    printf("attention: %u cases, %d failing, max abs error %g\n", cases, g_failures, max_error);
    free(poison); free(actual); free(selected); free(values); free(model);
    ds4_gpu_tensor_free(mask); ds4_gpu_tensor_free(mask_base);
    ds4_gpu_tensor_free(comp_half); ds4_gpu_tensor_free(comp);
    ds4_gpu_tensor_free(raw); ds4_gpu_tensor_free(out); ds4_gpu_tensor_free(q);
    if (g_failures) return 1;
    printf("test-core-causal-comp-mask: ok\n");
    return 0;
}

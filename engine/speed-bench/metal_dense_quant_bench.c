#define _DARWIN_C_SOURCE
#include "ds4_gpu.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

enum { TYPE_Q8_0 = 8, TYPE_Q4_K = 12, WARMUP = 4, REPEATS = 20 };

typedef struct {
    const char *name;
    uint32_t in_dim;
    uint32_t out_dim;
} bench_shape;

static double seconds_now(void) {
    struct timespec value;
    clock_gettime(CLOCK_MONOTONIC, &value);
    return (double)value.tv_sec + 1e-9 * (double)value.tv_nsec;
}

static int compare_double(const void *a, const void *b) {
    const double av = *(const double *)a;
    const double bv = *(const double *)b;
    return (av > bv) - (av < bv);
}

static uint64_t align_up(uint64_t value, uint64_t alignment) {
    return (value + alignment - 1u) / alignment * alignment;
}

static uint64_t row_bytes(uint32_t type, uint32_t in_dim) {
    if (type == TYPE_Q8_0 && in_dim % 32u == 0) {
        return (uint64_t)in_dim / 32u * 34u;
    }
    if (type == TYPE_Q4_K && in_dim % 256u == 0) {
        return (uint64_t)in_dim / 256u * 144u;
    }
    return 0;
}

static double timed_matmul(
        ds4_gpu_tensor *out,
        ds4_gpu_tensor *input,
        const void     *model,
        uint64_t        model_bytes,
        uint64_t        offset,
        uint32_t        type,
        uint32_t        rows,
        uint32_t        in_dim,
        uint32_t        out_dim) {
    const double start = seconds_now();
    if (!ds4_gpu_matmul_quant_tensor(out, model, model_bytes, offset, type,
                                     in_dim, out_dim, input, rows) ||
        !ds4_gpu_synchronize()) {
        return -1.0;
    }
    return seconds_now() - start;
}

static double timed_affine_q4(
        ds4_gpu_tensor *out,
        ds4_gpu_tensor *scratch,
        ds4_gpu_tensor *input,
        const void     *model,
        uint64_t        model_bytes,
        uint64_t        weight_offset,
        uint64_t        scale_bias_offset,
        uint32_t        rows,
        uint32_t        in_dim,
        uint32_t        out_dim) {
    const double start = seconds_now();
    if (!ds4_gpu_matmul_affine_q4_lane_tensor(
            out, scratch, model, model_bytes, weight_offset, scale_bias_offset,
            in_dim, out_dim, input, rows) ||
        !ds4_gpu_synchronize()) {
        return -1.0;
    }
    return seconds_now() - start;
}

static double timed_affine_q4_prepared(
        ds4_gpu_tensor *out,
        ds4_gpu_tensor *scratch,
        const void     *model,
        uint64_t        model_bytes,
        uint64_t        weight_offset,
        uint64_t        scale_bias_offset,
        uint32_t        rows,
        uint32_t        in_dim,
        uint32_t        out_dim) {
    const double start = seconds_now();
    if (!ds4_gpu_matmul_affine_q4_lane_prepared_tensor(
            out, scratch, model, model_bytes, weight_offset, scale_bias_offset,
            in_dim, out_dim, rows) ||
        !ds4_gpu_synchronize()) {
        return -1.0;
    }
    return seconds_now() - start;
}

static uint16_t f32_to_bf16(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    bits += 0x7fffu + ((bits >> 16u) & 1u);
    return (uint16_t)(bits >> 16u);
}

static int run_shape(const bench_shape *shape) {
    const uint64_t page = (uint64_t)getpagesize();
    const uint64_t q8_bytes = row_bytes(TYPE_Q8_0, shape->in_dim) * shape->out_dim;
    const uint64_t q4_bytes = row_bytes(TYPE_Q4_K, shape->in_dim) * shape->out_dim;
    const uint64_t q4_offset = align_up(q8_bytes, page);
    const uint64_t affine_weight_bytes = (uint64_t)shape->in_dim * shape->out_dim / 2u;
    const uint64_t affine_sb_bytes = (uint64_t)(shape->in_dim / 64u) *
                                     shape->out_dim * 2u * sizeof(uint16_t);
    const uint64_t affine_offset = align_up(q4_offset + q4_bytes, page);
    const uint64_t affine_sb_offset = align_up(affine_offset + affine_weight_bytes, page);
    const uint64_t model_bytes = align_up(affine_sb_offset + affine_sb_bytes, page);
    void *model = NULL;
    if (posix_memalign(&model, (size_t)page, (size_t)model_bytes) != 0 || !model) {
        fprintf(stderr, "allocation failed for %s weights\n", shape->name);
        return 0;
    }
    memset(model, 1, (size_t)model_bytes);
    uint16_t *affine_sb = (uint16_t *)((uint8_t *)model + affine_sb_offset);
    const uint16_t affine_scale = f32_to_bf16(1.0f / 128.0f);
    const uint16_t affine_bias = f32_to_bf16(-8.0f / 128.0f);
    const uint64_t affine_groups = shape->in_dim / 64u;
    for (uint64_t i = 0; i < affine_groups * shape->out_dim; i++) {
        affine_sb[2u * i + 0u] = affine_scale;
        affine_sb[2u * i + 1u] = affine_bias;
    }
    if (!ds4_gpu_set_model_map(model, model_bytes)) {
        free(model);
        return 0;
    }

    const uint32_t max_rows = 4;
    const uint64_t input_count = (uint64_t)max_rows * shape->in_dim;
    const uint64_t output_count = (uint64_t)max_rows * shape->out_dim;
    float *host_input = malloc((size_t)input_count * sizeof(float));
    if (!host_input) {
        ds4_gpu_cleanup();
        free(model);
        return 0;
    }
    for (uint64_t i = 0; i < input_count; i++) {
        host_input[i] = (float)((int)(i % 29u) - 14) / 64.0f;
    }
    ds4_gpu_tensor *input = ds4_gpu_tensor_alloc(input_count * sizeof(float));
    ds4_gpu_tensor *output = ds4_gpu_tensor_alloc(output_count * sizeof(float));
    const uint64_t scratch_bytes = input_count * sizeof(uint16_t) +
                                   affine_groups * max_rows * sizeof(float);
    ds4_gpu_tensor *scratch = ds4_gpu_tensor_alloc(scratch_bytes);
    int ok = input && output && scratch &&
        ds4_gpu_tensor_write(input, 0, host_input, input_count * sizeof(float));
    free(host_input);
    if (!ok) {
        ds4_gpu_tensor_free(output);
        ds4_gpu_tensor_free(scratch);
        ds4_gpu_tensor_free(input);
        ds4_gpu_cleanup();
        free(model);
        return 0;
    }

    const uint32_t row_counts[] = {1, 2, 3, 4};
    for (size_t ti = 0; ti < sizeof(row_counts) / sizeof(row_counts[0]); ti++) {
        const uint32_t rows = row_counts[ti];
        double q8_samples[REPEATS];
        double q4_samples[REPEATS];
        double affine_samples[REPEATS];
        double prepared_samples[REPEATS];
        if (timed_affine_q4(output, scratch, input, model, model_bytes,
                            affine_offset, affine_sb_offset, rows,
                            shape->in_dim, shape->out_dim) <= 0.0) {
            ok = 0;
            break;
        }
        for (int repeat = -WARMUP; repeat < REPEATS; repeat++) {
            double q8, q4, affine, prepared;
            const int order = ((repeat % 3) + 3) % 3;
            if (order == 0) {
                q8 = timed_matmul(output, input, model, model_bytes, 0,
                                  TYPE_Q8_0, rows, shape->in_dim, shape->out_dim);
                q4 = timed_matmul(output, input, model, model_bytes, q4_offset,
                                  TYPE_Q4_K, rows, shape->in_dim, shape->out_dim);
                affine = timed_affine_q4(output, scratch, input, model, model_bytes,
                                         affine_offset, affine_sb_offset, rows,
                                         shape->in_dim, shape->out_dim);
                prepared = timed_affine_q4_prepared(
                    output, scratch, model, model_bytes, affine_offset,
                    affine_sb_offset, rows, shape->in_dim, shape->out_dim);
            } else if (order == 1) {
                prepared = timed_affine_q4_prepared(
                    output, scratch, model, model_bytes, affine_offset,
                    affine_sb_offset, rows, shape->in_dim, shape->out_dim);
                affine = timed_affine_q4(output, scratch, input, model, model_bytes,
                                         affine_offset, affine_sb_offset, rows,
                                         shape->in_dim, shape->out_dim);
                q4 = timed_matmul(output, input, model, model_bytes, q4_offset,
                                  TYPE_Q4_K, rows, shape->in_dim, shape->out_dim);
                q8 = timed_matmul(output, input, model, model_bytes, 0,
                                  TYPE_Q8_0, rows, shape->in_dim, shape->out_dim);
            } else {
                q4 = timed_matmul(output, input, model, model_bytes, q4_offset,
                                  TYPE_Q4_K, rows, shape->in_dim, shape->out_dim);
                affine = timed_affine_q4(output, scratch, input, model, model_bytes,
                                         affine_offset, affine_sb_offset, rows,
                                         shape->in_dim, shape->out_dim);
                prepared = timed_affine_q4_prepared(
                    output, scratch, model, model_bytes, affine_offset,
                    affine_sb_offset, rows, shape->in_dim, shape->out_dim);
                q8 = timed_matmul(output, input, model, model_bytes, 0,
                                  TYPE_Q8_0, rows, shape->in_dim, shape->out_dim);
            }
            if (q8 <= 0.0 || q4 <= 0.0 || affine <= 0.0 || prepared <= 0.0) {
                fprintf(stderr, "matmul failed for %s T=%u\n", shape->name, rows);
                ok = 0;
                break;
            }
            if (repeat >= 0) {
                q8_samples[repeat] = q8;
                q4_samples[repeat] = q4;
                affine_samples[repeat] = affine;
                prepared_samples[repeat] = prepared;
            }
        }
        if (!ok) break;
        qsort(q8_samples, REPEATS, sizeof(q8_samples[0]), compare_double);
        qsort(q4_samples, REPEATS, sizeof(q4_samples[0]), compare_double);
        qsort(affine_samples, REPEATS, sizeof(affine_samples[0]), compare_double);
        qsort(prepared_samples, REPEATS, sizeof(prepared_samples[0]), compare_double);
        const double q8 = 0.5 * (q8_samples[REPEATS / 2 - 1] + q8_samples[REPEATS / 2]);
        const double q4 = 0.5 * (q4_samples[REPEATS / 2 - 1] + q4_samples[REPEATS / 2]);
        const double affine = 0.5 * (affine_samples[REPEATS / 2 - 1] +
                                     affine_samples[REPEATS / 2]);
        const double prepared = 0.5 * (prepared_samples[REPEATS / 2 - 1] +
                                       prepared_samples[REPEATS / 2]);
        printf("%s,%u,%.4f,%.4f,%.4f,%.4f,%.3f,%.3f,%.3f\n",
               shape->name, rows, q8 * 1e3, q4 * 1e3, affine * 1e3,
               prepared * 1e3, q8 / affine, q8 / prepared, q4 / prepared);
        fflush(stdout);
    }

    ds4_gpu_tensor_free(scratch);
    ds4_gpu_tensor_free(output);
    ds4_gpu_tensor_free(input);
    ds4_gpu_cleanup();
    free(model);
    return ok;
}

int main(void) {
    const bench_shape shapes[] = {
        {"glm-4096x8192", 4096, 8192},
        {"qwen-2560x10240", 2560, 10240},
    };
    if (!ds4_gpu_init()) return 1;
    if (!ds4_gpu_device_is_m5_apple_silicon()) {
        fprintf(stderr, "dense quant benchmark skipped: requires Apple M5\n");
        ds4_gpu_cleanup();
        return 0;
    }
    ds4_gpu_cleanup();
    printf("shape,T,q8_ms,q4k_ms,affine_q4_ms,prepared_ms,affine_vs_q8,prepared_vs_q8,prepared_vs_q4k\n");
    for (size_t i = 0; i < sizeof(shapes) / sizeof(shapes[0]); i++) {
        if (!ds4_gpu_init() || !run_shape(&shapes[i])) return 1;
    }
    return 0;
}

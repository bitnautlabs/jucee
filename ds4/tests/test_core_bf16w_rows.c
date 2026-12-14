#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ds4.h"
#include "ds4_gpu.h"

bool ds4_log_is_tty(FILE *fp) {
    (void)fp;
    return false;
}

enum { RMAX = 16 };

typedef struct {
    uint32_t in, out;
    const char *name;
} shape;

static const shape g_shapes[] = {
    {4096, 288, "GLM-5.3 Flash router"},
    {2560, 512, "Qwen3.8 Flash router"},
    {5120, 384, "V4.1 router, 384 experts"},
};

static uint64_t g_rng = 0x9e3779b97f4a7c15ull;

static float next_float(float centre, float spread) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return centre + spread * ((float)(g_rng >> 40) / (float)(1u << 24) * 2.0f - 1.0f);
}

static uint16_t bf16_bits(float v) {
    uint32_t u;
    memcpy(&u, &v, sizeof(u));
    return (uint16_t)(u >> 16);
}

static ds4_gpu_tensor *upload(const void *data, uint64_t bytes) {
    ds4_gpu_tensor *t = ds4_gpu_tensor_alloc(bytes);
    if (!t || !ds4_gpu_tensor_write(t, 0, data, bytes)) {
        fprintf(stderr, "FAIL allocating %llu bytes\n", (unsigned long long)bytes);
        exit(1);
    }
    return t;
}

static ds4_gpu_tensor *poisoned(uint64_t floats) {
    ds4_gpu_tensor *t = ds4_gpu_tensor_alloc(floats * sizeof(float));
    if (!t || !ds4_gpu_tensor_fill_f32(t, NAN, floats)) {
        fprintf(stderr, "FAIL allocating %llu floats\n", (unsigned long long)floats);
        exit(1);
    }
    return t;
}

static void check_shape(const shape *s) {
    const uint64_t w_count = (uint64_t)s->in * s->out;
    uint16_t *w = malloc(w_count * sizeof(uint16_t));
    float *x = malloc((uint64_t)RMAX * s->in * sizeof(float));
    uint32_t *alone = malloc((uint64_t)RMAX * s->out * sizeof(uint32_t));
    uint32_t *batched = malloc((uint64_t)RMAX * s->out * sizeof(uint32_t));
    if (!w || !x || !alone || !batched) exit(1);
    for (uint64_t i = 0; i < w_count; i++) w[i] = bf16_bits(next_float(0.0f, 0.02f));
    ds4_gpu_tensor *w16 = upload(w, w_count * sizeof(uint16_t));
    for (uint32_t rows = 1; rows <= RMAX; rows++) {
        for (uint64_t i = 0; i < (uint64_t)rows * s->in; i++) x[i] = next_float(0.0f, 1.0f);
        ds4_gpu_tensor *xt = upload(x, (uint64_t)rows * s->in * sizeof(float));
        ds4_gpu_tensor *alone_t = poisoned((uint64_t)RMAX * s->out);
        ds4_gpu_tensor *batched_t = poisoned((uint64_t)RMAX * s->out);
        if (!ds4_gpu_begin_commands()) exit(1);
        for (uint32_t r = 0; r < rows; r++) {
            ds4_gpu_tensor *xv = ds4_gpu_tensor_view(xt, (uint64_t)r * s->in * sizeof(float), (uint64_t)s->in * sizeof(float));
            ds4_gpu_tensor *ov = ds4_gpu_tensor_view(alone_t, (uint64_t)r * s->out * sizeof(float), (uint64_t)s->out * sizeof(float));
            if (!xv || !ov || !ds4_gpu_matmul_bf16w_tensor(ov, w16, s->in, s->out, xv)) {
                fprintf(stderr, "FAIL %s: the one-row matvec refused row %u\n", s->name, r);
                exit(1);
            }
            ds4_gpu_tensor_free(xv);
            ds4_gpu_tensor_free(ov);
        }
        if (!ds4_gpu_matmul_bf16w_rows_tensor(batched_t, w16, s->in, s->out, xt, rows)) {
            fprintf(stderr, "FAIL %s: the rows matvec refused %u rows\n", s->name, rows);
            exit(1);
        }
        if (!ds4_gpu_end_commands()) exit(1);
        if (!ds4_gpu_tensor_read(alone_t, 0, alone, (uint64_t)RMAX * s->out * sizeof(float)) ||
            !ds4_gpu_tensor_read(batched_t, 0, batched, (uint64_t)RMAX * s->out * sizeof(float))) exit(1);
        for (uint64_t i = 0; i < (uint64_t)RMAX * s->out; i++) {
            if (batched[i] == alone[i]) continue;
            const bool written = i < (uint64_t)rows * s->out;
            fprintf(stderr, "FAIL %s (%u -> %u), %u rows: row %llu, word %llu: rows matvec 0x%08x, one row at a time 0x%08x%s\n",
                    s->name, s->in, s->out, rows, (unsigned long long)(i / s->out),
                    (unsigned long long)(i % s->out), batched[i], alone[i],
                    written ? "" : " (past the rows asked: written where nothing should be)");
            exit(1);
        }
        ds4_gpu_tensor_free(xt);
        ds4_gpu_tensor_free(alone_t);
        ds4_gpu_tensor_free(batched_t);
    }
    fprintf(stderr, "%s (%u -> %u): the rows matvec equals one row at a time, bit for bit, at 1-%u rows\n",
            s->name, s->in, s->out, RMAX);
    ds4_gpu_tensor_free(w16);
    free(w);
    free(x);
    free(alone);
    free(batched);
}

int main(void) {
    if (!ds4_gpu_init()) {
        fprintf(stderr, "FAIL GPU initialization\n");
        return 1;
    }
    for (size_t s = 0; s < sizeof(g_shapes) / sizeof(g_shapes[0]); s++) check_shape(&g_shapes[s]);
    fprintf(stderr, "PASS the BF16 router rows matvec at every family's router shape\n");
    return 0;
}

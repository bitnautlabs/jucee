#include "ds4_internal.h"

#ifndef DS4_NO_GPU
uint32_t ds4_segments_wanted(uint32_t rows) {
    static int parts = -1, min_rows = -1;
    if (parts < 0) {
        const char *env = getenv("DS4_PREFILL_SEGMENTS");
        const long v = env && env[0] ? strtol(env, NULL, 10) : 0;
        parts = v >= 2 && v <= 4 ? (int)v : 0;
        const char *menv = getenv("DS4_PREFILL_SEGMENT_MIN_ROWS");
        const long m = menv && menv[0] ? strtol(menv, NULL, 10) : 4096;
        min_rows = m >= 32 && m <= 65536 ? (int)m : 4096;
    }
    if (!parts) return 1u;
    return rows >= (uint32_t)parts * (uint32_t)min_rows ? (uint32_t)parts : 1u;
}

void ds4_segments_span(uint32_t n, uint32_t parts, uint32_t align, uint32_t k, uint32_t *row0, uint32_t *rows) {
    const uint32_t a = align ? align : 1u;
    uint32_t each = (n / parts + a - 1u) / a * a;
    if (each * (parts - 1u) >= n) each = n / parts / a * a;
    *row0 = each * k;
    *rows = k + 1u < parts ? each : n - each * (parts - 1u);
}

int ds4_segments_drive(uint32_t n, uint32_t parts, uint32_t align, uint32_t layer0, uint32_t layer_end,
                       const ds4_segments_ops *ops) {
    if (parts < 2u || !ds4_gpu_segments_begin(parts)) return 0;
    for (uint32_t il = layer0; il <= layer_end; il++) {
        const bool early = ops->wait_pre && ops->wait_pre(ops->ctx, il);
        for (uint32_t k = 0; k < parts; k++) {
            uint32_t row0 = 0, rows = 0;
            ds4_segments_span(n, parts, align, k, &row0, &rows);
            bool ok = ds4_gpu_segment_use(k) && ops->enter(ops->ctx, k, row0, rows);
            if (ok && k > 0 && early) ok = ds4_gpu_segment_wait(k, il) != 0;
            if (ok) ok = ops->pre(ops->ctx, k, il);
            if (ok && k > 0 && !early) ok = ds4_gpu_segment_wait(k, il) != 0;
            if (ok) ok = ops->mixer(ops->ctx, k, il);
            if (ok && k + 1u < parts) ok = ds4_gpu_segment_signal(k, il) != 0;
            if (ok) ok = ops->post(ops->ctx, k, il);
            ops->leave(ops->ctx, k);
            if (!ok) {
                ds4_gpu_segments_abort();
                return -1;
            }
        }
        if (ops->flush_after && ops->flush_after(ops->ctx, il) && !ds4_gpu_segments_flush()) {
            ds4_gpu_segments_abort();
            return -1;
        }
    }
    return ds4_gpu_segments_end() ? 1 : -1;
}
#endif

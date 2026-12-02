#include "ds4_internal.h"

#include <dispatch/dispatch.h>
#include <math.h>
#include <string.h>

static const float kvpack_e2m1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};

static float kvpack_e4m3_table[128];
static dispatch_once_t kvpack_e4m3_once;

static void kvpack_e4m3_init(void *ud) {
    (void)ud;
    for (uint32_t code = 0; code < 128u; code++) kvpack_e4m3_table[code] = ds4_e4m3fn_value((uint8_t)code);
}

static inline float kvpack_e4m3_value(uint32_t code) {
    return kvpack_e4m3_table[code & 127u];
}

static inline int kvpack_e4m3_code(float q) {
    uint32_t b;
    memcpy(&b, &q, 4);
    if (b == 0) return 0;
    if (b >> 31 || q > 448.0f) return -1;
    const int exp = (int)(b >> 23) - 127;
    const uint32_t man = b & 0x7fffffu;
    int code;
    if (exp >= -6) {
        if (man & 0xfffffu) return -1;
        code = ((exp + 7) << 3) | (int)(man >> 20);
    } else {
        const float m = q * 512.0f;
        if (m != (float)(int)m || m < 1.0f || m > 7.0f) return -1;
        code = (int)m;
    }
    return code <= 126 ? code : -1;
}

static inline float kvpack_f16(float x) {
    return (float)(__fp16)x;
}

static int kvpack_block(int format) {
    return format == DS4_GPU_ACT_FP4_E4M3 ? 16 : format == DS4_KVPACK_E4M3_64_F16 ? 64 :
        format == DS4_KVPACK_F16 ? 1 : 32;
}

static int kvpack_block_bytes(int format) {
    return format == DS4_GPU_ACT_FP8_E8M0 ? 33 : format == DS4_GPU_ACT_FP4_E8M0 ? 17 :
        format == DS4_KVPACK_E4M3_64_F16 ? 65 : format == DS4_KVPACK_F16 ? 2 : 9;
}

uint64_t ds4_kvpack_row_bytes(int format, uint32_t width) {
    const bool known = (format >= DS4_GPU_ACT_FP8_E8M0 && format <= DS4_GPU_ACT_FP4_E4M3) ||
        format == DS4_KVPACK_F16 || format == DS4_KVPACK_E4M3_64_F16;
    if (!known || !width || width % (uint32_t)kvpack_block(format)) return 0;
    return (uint64_t)(width / (uint32_t)kvpack_block(format)) * (uint64_t)kvpack_block_bytes(format);
}

static bool kvpack_codes(int format, const float *v, int n, float s, uint8_t *codes) {
    for (int i = 0; i < n; i++) {
        const float a = fabsf(v[i]);
        const uint8_t sign = signbit(v[i]) ? 1u : 0u;
        int c = -1;
        if (format == DS4_GPU_ACT_FP8_E8M0) {
            c = kvpack_e4m3_code(a * (1.0f / s));
            if (c >= 0 && kvpack_e4m3_value((uint32_t)c) * s != a) c = -1;
            if (c < 0) return false;
            codes[i] = (uint8_t)(sign << 7 | (uint8_t)c);
        } else if (format == DS4_KVPACK_E4M3_64_F16) {
            c = kvpack_e4m3_code(a * (1.0f / s));
            if (c >= 0 && kvpack_f16(kvpack_e4m3_value((uint32_t)c) * s) != a) c = -1;
            for (int k = 0; k < 127 && c < 0; k++)
                if (kvpack_f16(kvpack_e4m3_value((uint32_t)k) * s) == a) c = k;
            if (c < 0) return false;
            codes[i] = (uint8_t)(sign << 7 | (uint8_t)c);
        } else {
            for (int k = 0; k < 8 && c < 0; k++)
                if (kvpack_e2m1[k] * s == a) c = k;
            if (c < 0) return false;
            codes[i] = (uint8_t)(sign << 3 | (uint8_t)c);
        }
    }
    return true;
}

static int kvpack_candidates(int format, float vmax, float *out) {
    int n = 0;
    if (format == DS4_GPU_ACT_FP8_E8M0 || format == DS4_KVPACK_E4M3_64_F16) {
        if (vmax > 0.0f) {
            const int e = ilogbf(vmax);
            for (int k = e - 9; k <= e - 7; k++) out[n++] = ldexpf(1.0f, k);
        }
        out[n++] = ldexpf(1.0f, -22);
    } else if (format == DS4_GPU_ACT_FP4_E8M0) {
        static const float c[3] = {6.0f, 4.0f, 3.0f};
        for (int i = 0; i < 3 && vmax > 0.0f; i++) {
            const float s = vmax / c[i];
            int e;
            if (frexpf(s, &e) == 0.5f && s * c[i] == vmax && s >= ldexpf(1.0f, -126)) out[n++] = s;
        }
        out[n++] = ldexpf(1.0f, -126);
    } else {
        static const float c[7] = {6.0f, 4.0f, 3.0f, 2.0f, 1.5f, 1.0f, 0.5f};
        for (int i = 0; i < 7 && vmax > 0.0f; i++) {
            const float s = vmax / c[i];
            if (s * c[i] == vmax && kvpack_e4m3_code(s) > 0) out[n++] = s;
        }
        out[n++] = ldexpf(1.0f, -9);
    }
    return n;
}

bool ds4_kvpack_row(int format, const float *v, uint32_t width, uint8_t *out) {
    if (!ds4_kvpack_row_bytes(format, width)) return false;
    if (format == DS4_KVPACK_F16) {
        for (uint32_t i = 0; i < width; i++) {
            const __fp16 h = (__fp16)v[i];
            const float back = (float)h;
            if (!isfinite(v[i]) || memcmp(&back, &v[i], 4) != 0) return false;
            memcpy(out + 2u * i, &h, 2);
        }
        return true;
    }
    dispatch_once_f(&kvpack_e4m3_once, NULL, kvpack_e4m3_init);
    const int bn = kvpack_block(format);
    for (uint32_t b = 0; b < width; b += (uint32_t)bn, out += kvpack_block_bytes(format)) {
        float vmax = 0.0f;
        for (int i = 0; i < bn; i++) {
            if (!isfinite(v[b + (uint32_t)i])) return false;
            vmax = fmaxf(vmax, fabsf(v[b + (uint32_t)i]));
        }
        float cand[8];
        const int nc = kvpack_candidates(format, vmax, cand);
        uint8_t codes[64];
        int found = -1;
        for (int c = 0; c < nc && found < 0; c++)
            if (kvpack_codes(format, v + b, bn, cand[c], codes)) found = c;
        if (found < 0) return false;
        const float s = cand[found];
        if (format == DS4_GPU_ACT_FP4_E4M3) {
            out[0] = (uint8_t)kvpack_e4m3_code(s);
        } else {
            out[0] = (uint8_t)(ilogbf(s) + 127);
        }
        if (format == DS4_GPU_ACT_FP8_E8M0 || format == DS4_KVPACK_E4M3_64_F16) {
            memcpy(out + 1, codes, (size_t)bn);
        } else {
            for (int i = 0; i < bn; i += 2) out[1 + i / 2] = (uint8_t)(codes[i] | codes[i + 1] << 4);
        }
    }
    return true;
}

void ds4_kvpack_unpack_row(int format, const uint8_t *in, uint32_t width, float *v) {
    if (format == DS4_KVPACK_F16) {
        for (uint32_t i = 0; i < width; i++) {
            __fp16 h;
            memcpy(&h, in + 2u * i, 2);
            v[i] = (float)h;
        }
        return;
    }
    dispatch_once_f(&kvpack_e4m3_once, NULL, kvpack_e4m3_init);
    const int bn = kvpack_block(format);
    for (uint32_t b = 0; b < width; b += (uint32_t)bn, in += kvpack_block_bytes(format)) {
        const float s = format == DS4_GPU_ACT_FP4_E4M3 ? kvpack_e4m3_value(in[0])
                                                        : ldexpf(1.0f, (int)in[0] - 127);
        for (int i = 0; i < bn; i++) {
            float a;
            uint8_t sign;
            if (format == DS4_GPU_ACT_FP8_E8M0 || format == DS4_KVPACK_E4M3_64_F16) {
                a = kvpack_e4m3_value(in[1 + i] & 0x7fu);
                sign = in[1 + i] >> 7;
            } else {
                const uint8_t c = (uint8_t)(in[1 + i / 2] >> (i & 1 ? 4 : 0)) & 0xfu;
                a = kvpack_e2m1[c & 7u];
                sign = c >> 3;
            }
            const float x = a * s;
            const float y = format == DS4_KVPACK_E4M3_64_F16 ? kvpack_f16(x) : x;
            v[b + (uint32_t)i] = sign ? -y : y;
        }
    }
}

uint64_t ds4_kvpack_segs_row_bytes(const ds4_kvpack_seg *segs, int nsegs) {
    uint64_t bytes = 0;
    for (int k = 0; k < nsegs; k++) {
        const uint64_t b = ds4_kvpack_row_bytes(segs[k].format, segs[k].width);
        if (!b) return 0;
        bytes += b;
    }
    return bytes;
}

typedef struct {
    const ds4_kvpack_seg *segs;
    int nsegs;
    uint32_t width;
    uint64_t rows, packed;
    float *f;
    uint8_t *p;
    bool unpack;
    _Atomic(int) refused;
} kvpack_job;

static void kvpack_job_group(void *ud, size_t group) {
    kvpack_job *j = ud;
    const uint64_t r0 = (uint64_t)group * 64u, r1 = r0 + 64u < j->rows ? r0 + 64u : j->rows;
    for (uint64_t r = r0; r < r1; r++) {
        float *f = j->f + r * j->width;
        uint8_t *p = j->p + r * j->packed;
        for (int k = 0; k < j->nsegs; k++) {
            const ds4_kvpack_seg *sg = &j->segs[k];
            if (j->unpack) ds4_kvpack_unpack_row(sg->format, p, sg->width, f);
            else if (!ds4_kvpack_row(sg->format, f, sg->width, p)) j->refused = 1;
            f += sg->width;
            p += ds4_kvpack_row_bytes(sg->format, sg->width);
        }
    }
}

bool ds4_kvpack_rows_segs(const ds4_kvpack_seg *segs, int nsegs, uint64_t rows, float *f, uint8_t *p,
                          bool unpack) {
    uint32_t width = 0;
    for (int k = 0; k < nsegs; k++) width += segs[k].width;
    kvpack_job j = {segs, nsegs, width, rows, ds4_kvpack_segs_row_bytes(segs, nsegs), f, p, unpack, 0};
    if (!j.packed) return false;
    dispatch_apply_f((size_t)((rows + 63u) / 64u), DISPATCH_APPLY_AUTO, &j, kvpack_job_group);
    return !j.refused;
}

bool ds4_kvpack_rows(int format, uint32_t width, uint64_t rows, float *f, uint8_t *p, bool unpack) {
    const ds4_kvpack_seg seg = {format, width};
    return ds4_kvpack_rows_segs(&seg, 1, rows, f, p, unpack);
}

#ifndef DS4_NO_GPU
int payload_write_tensor_rows_packed(FILE *fp, const ds4_gpu_tensor *tensor, uint64_t offset, uint64_t rows,
                                     bool f16, const ds4_kvpack_seg *segs, int nsegs,
                                     uint8_t *buf, size_t cap, char *err, size_t errlen) {
    uint32_t width = 0;
    for (int k = 0; k < nsegs; k++) width += segs[k].width;
    const uint64_t packed = ds4_kvpack_segs_row_bytes(segs, nsegs);
    const uint64_t row_f32 = (uint64_t)width * sizeof(float), row_src = f16 ? (uint64_t)width * 2u : row_f32;
    const uint64_t per = cap / (row_f32 + (f16 ? row_src : 0u) + packed);
    if (!packed || !per || !tensor || offset > ds4_gpu_tensor_bytes(tensor) ||
        rows * row_src > ds4_gpu_tensor_bytes(tensor) - offset) {
        payload_set_err(err, errlen, "session tensor cannot be packed into the payload");
        return 1;
    }
    float *f = (float *)(void *)buf;
    __fp16 *h = (__fp16 *)(void *)(buf + per * row_f32);
    uint8_t *p = buf + per * row_f32 + (f16 ? per * row_src : 0u);
    for (uint64_t done = 0; done < rows;) {
        const uint64_t n = rows - done < per ? rows - done : per;
        if (ds4_gpu_tensor_read(tensor, offset + done * row_src, f16 ? (void *)h : (void *)f,
                                (size_t)(n * row_src)) == 0) {
            payload_set_err(err, errlen, "failed to read accelerator session tensor");
            return 1;
        }
        if (f16) for (uint64_t e = 0; e < n * width; e++) f[e] = (float)h[e];
        if (!ds4_kvpack_rows_segs(segs, nsegs, n, f, p, false)) {
            payload_set_err(err, errlen, "a session cache value is not its quantizer's: not packed");
            return 1;
        }
        if (payload_write_bytes(fp, p, n * packed, err, errlen) != 0) return 1;
        done += n;
    }
    return 0;
}

int payload_read_tensor_rows_packed(FILE *fp, ds4_gpu_tensor *tensor, uint64_t offset, uint64_t rows,
                                    bool f16, const ds4_kvpack_seg *segs, int nsegs,
                                    uint8_t *buf, size_t cap, uint64_t *remaining, char *err, size_t errlen) {
    uint32_t width = 0;
    for (int k = 0; k < nsegs; k++) width += segs[k].width;
    const uint64_t packed = ds4_kvpack_segs_row_bytes(segs, nsegs);
    const uint64_t row_f32 = (uint64_t)width * sizeof(float), row_src = f16 ? (uint64_t)width * 2u : row_f32;
    const uint64_t per = cap / (row_f32 + (f16 ? row_src : 0u) + packed);
    if (!packed || !per || !tensor || offset > ds4_gpu_tensor_bytes(tensor) ||
        rows * row_src > ds4_gpu_tensor_bytes(tensor) - offset) {
        payload_set_err(err, errlen, "session tensor cannot hold the packed payload");
        return 1;
    }
    float *f = (float *)(void *)buf;
    __fp16 *h = (__fp16 *)(void *)(buf + per * row_f32);
    uint8_t *p = buf + per * row_f32 + (f16 ? per * row_src : 0u);
    for (uint64_t done = 0; done < rows;) {
        const uint64_t n = rows - done < per ? rows - done : per;
        if (payload_read_bytes(fp, p, n * packed, remaining, err, errlen) != 0) return 1;
        ds4_kvpack_rows_segs(segs, nsegs, n, f, p, true);
        if (f16) for (uint64_t e = 0; e < n * width; e++) h[e] = (__fp16)f[e];
        if (ds4_gpu_tensor_write(tensor, offset + done * row_src, f16 ? (const void *)h : (const void *)f,
                                 (size_t)(n * row_src)) == 0) {
            payload_set_err(err, errlen, "failed to restore accelerator session tensor");
            return 1;
        }
        done += n;
    }
    return 0;
}

int payload_write_tensor_span_packed(FILE *fp, const ds4_gpu_tensor *tensor,
                                     uint64_t offset, uint64_t rows, uint32_t width, int format,
                                     uint8_t *buf, size_t cap, char *err, size_t errlen) {
    const ds4_kvpack_seg seg = {format, width};
    return payload_write_tensor_rows_packed(fp, tensor, offset, rows, false, &seg, 1, buf, cap, err, errlen);
}

int payload_read_tensor_span_packed(FILE *fp, ds4_gpu_tensor *tensor,
                                    uint64_t offset, uint64_t rows, uint32_t width, int format,
                                    uint8_t *buf, size_t cap, uint64_t *remaining,
                                    char *err, size_t errlen) {
    const ds4_kvpack_seg seg = {format, width};
    return payload_read_tensor_rows_packed(fp, tensor, offset, rows, false, &seg, 1, buf, cap, remaining,
                                           err, errlen);
}

int payload_write_packed_tensor_rows_f32(FILE *fp, const ds4_gpu_tensor *tensor,
                                         uint64_t offset, uint64_t rows, uint32_t width, int format,
                                         uint8_t *buf, size_t cap, char *err, size_t errlen) {
    const uint64_t packed = ds4_kvpack_row_bytes(format, width), row_f32 = (uint64_t)width * sizeof(float);
    const uint64_t per = cap / (row_f32 + packed);
    if (!packed || !per || !tensor || offset > ds4_gpu_tensor_bytes(tensor) ||
        rows * packed > ds4_gpu_tensor_bytes(tensor) - offset) {
        payload_set_err(err, errlen, "packed session tensor cannot be written as f32");
        return 1;
    }
    float *f = (float *)(void *)buf;
    uint8_t *p = buf + per * row_f32;
    for (uint64_t done = 0; done < rows;) {
        const uint64_t n = rows - done < per ? rows - done : per;
        if (ds4_gpu_tensor_read(tensor, offset + done * packed, p, (size_t)(n * packed)) == 0) {
            payload_set_err(err, errlen, "failed to read accelerator session tensor");
            return 1;
        }
        ds4_kvpack_rows(format, width, n, f, p, true);
        if (payload_write_bytes(fp, f, n * row_f32, err, errlen) != 0) return 1;
        done += n;
    }
    return 0;
}

int payload_read_f32_into_packed_tensor_rows(FILE *fp, ds4_gpu_tensor *tensor,
                                             uint64_t offset, uint64_t rows, uint32_t width, int format,
                                             uint8_t *buf, size_t cap, uint64_t *remaining,
                                             char *err, size_t errlen) {
    const uint64_t packed = ds4_kvpack_row_bytes(format, width), row_f32 = (uint64_t)width * sizeof(float);
    const uint64_t per = cap / (row_f32 + packed);
    if (!packed || !per || !tensor || offset > ds4_gpu_tensor_bytes(tensor) ||
        rows * packed > ds4_gpu_tensor_bytes(tensor) - offset) {
        payload_set_err(err, errlen, "packed session tensor cannot hold the f32 payload");
        return 1;
    }
    float *f = (float *)(void *)buf;
    uint8_t *p = buf + per * row_f32;
    for (uint64_t done = 0; done < rows;) {
        const uint64_t n = rows - done < per ? rows - done : per;
        if (payload_read_bytes(fp, f, n * row_f32, remaining, err, errlen) != 0) return 1;
        if (!ds4_kvpack_rows(format, width, n, f, p, false)) {
            payload_set_err(err, errlen, "a session cache value is not its quantizer's: not packed");
            return 1;
        }
        if (ds4_gpu_tensor_write(tensor, offset + done * packed, p, (size_t)(n * packed)) == 0) {
            payload_set_err(err, errlen, "failed to restore accelerator session tensor");
            return 1;
        }
        done += n;
    }
    return 0;
}
#endif

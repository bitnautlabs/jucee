#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/sysctl.h>
#include <time.h>
#include <unistd.h>

#include "ds4.h"
#include "ds4_gpu.h"
#include "core/ds4_core_moe_exact.h"
#include "models/mistral5/ds4_mistral5_gpu.h"
#include "models/hy4/ds4_hy4_gpu.h"
#include "models/dsv41/ds4_deepseek41_gpu.h"
#include "models/qwen4/ds4_qwen4_gpu.h"

bool ds4_log_is_tty(FILE *fp) {
    (void)fp;
    return false;
}

static uint64_t g_rng = 0x9e3779b97f4a7c15ull;

static uint32_t rng_u32(void) {
    g_rng = g_rng * 6364136223846793005ull + 1442695040888963407ull;
    return (uint32_t)(g_rng >> 32);
}

static float rng_f32(float scale) {
    return ((float)(rng_u32() & 0xffffffu) / 8388608.0f - 1.0f) * scale;
}

static uint16_t f32_to_f16(float f) {
    __fp16 h = (__fp16)f;
    uint16_t u;
    memcpy(&u, &h, 2);
    return u;
}

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void die(const char *msg) {
    fprintf(stderr, "FAIL: %s\n", msg);
    exit(1);
}

static void require_ok(int ok, const char *msg) {
    if (!ok) die(msg);
}

typedef struct {
    void *ptr;
    uint64_t size;
} deferred_mmap_entry;

static deferred_mmap_entry g_deferred_mmaps[64];
static size_t g_deferred_mmap_count = 0;

static void defer_model_unmap(void *ptr, uint64_t size) {
    if (!ptr || ptr == MAP_FAILED || size == 0) return;
    if (g_deferred_mmap_count >= sizeof(g_deferred_mmaps) / sizeof(g_deferred_mmaps[0])) {
        die("too many deferred model mmaps");
    }
    g_deferred_mmaps[g_deferred_mmap_count++] = (deferred_mmap_entry){ ptr, size };
}

static void flush_deferred_model_unmaps(void) {
    for (size_t i = 0; i < g_deferred_mmap_count; i++) {
        munmap(g_deferred_mmaps[i].ptr, (size_t)g_deferred_mmaps[i].size);
    }
    g_deferred_mmap_count = 0;
}

static double peak_bw_gbs(void) {
    const char *env = getenv("DS4_PEAK_BW_GBS");
    if (env && env[0]) {
        const double v = atof(env);
        if (v > 10.0) return v;
    }
    char brand[128] = {0};
    size_t len = sizeof(brand) - 1;
    if (sysctlbyname("machdep.cpu.brand_string", brand, &len, NULL, 0) == 0 &&
        strstr(brand, "Ultra") != NULL) {
        return 1228.8;
    }
    return 614.4;
}

static void fill_q4k(uint8_t *p, uint64_t nblocks) {
    for (uint64_t b = 0; b < nblocks; b++, p += 144u) {
        const uint16_t d = f32_to_f16(0.002f * (1.0f + 0.4f * rng_f32(1.0f)));
        const uint16_t dm = f32_to_f16(0.001f * (1.0f + 0.4f * rng_f32(1.0f)));
        memcpy(p, &d, 2);
        memcpy(p + 2, &dm, 2);
        for (int i = 0; i < 12; i++) p[4 + i] = (uint8_t)(rng_u32() & 0xffu);
        for (int i = 0; i < 128; i++) p[16 + i] = (uint8_t)(rng_u32() & 0xffu);
    }
}

static void fill_q6k(uint8_t *p, uint64_t nblocks) {
    for (uint64_t b = 0; b < nblocks; b++, p += 210u) {
        for (int i = 0; i < 192; i++) p[i] = (uint8_t)(rng_u32() & 0xffu);
        for (int i = 0; i < 16; i++) p[192 + i] = (uint8_t)((int8_t)((int)(rng_u32() % 31u) - 15));
        const uint16_t d = f32_to_f16(0.002f * (1.0f + 0.4f * rng_f32(1.0f)));
        memcpy(p + 208, &d, 2);
    }
}

static void fill_q2k(uint8_t *p, uint64_t nblocks) {
    for (uint64_t b = 0; b < nblocks; b++, p += 84u) {
        for (int i = 0; i < 80; i++) p[i] = (uint8_t)(rng_u32() & 0xffu);
        const uint16_t d = f32_to_f16(0.003f * (1.0f + 0.4f * rng_f32(1.0f)));
        const uint16_t dm = f32_to_f16(0.001f * (1.0f + 0.4f * rng_f32(1.0f)));
        memcpy(p + 80, &d, 2);
        memcpy(p + 82, &dm, 2);
    }
}

static void fill_iq2xxs(uint8_t *p, uint64_t nblocks) {
    for (uint64_t b = 0; b < nblocks; b++, p += 66u) {
        const uint16_t d = f32_to_f16(0.005f * (1.0f + 0.4f * rng_f32(1.0f)));
        memcpy(p, &d, 2);
        for (int i = 2; i < 66; i++) p[i] = (uint8_t)(rng_u32() & 0xffu);
    }
}

static void fill_mxfp4(uint8_t *p, uint64_t nblocks) {
    for (uint64_t b = 0; b < nblocks; b++, p += 17u) {
        p[0] = (uint8_t)(124u + (rng_u32() & 7u));
        for (int i = 1; i < 17; i++) p[i] = (uint8_t)(rng_u32() & 0xffu);
    }
}

static void fill_nan_tensor(ds4_gpu_tensor *t, uint64_t n_f32) {
    float *buf = malloc(n_f32 * sizeof(float));
    require_ok(buf != NULL, "nan malloc");
    for (uint64_t i = 0; i < n_f32; i++) buf[i] = NAN;
    require_ok(ds4_gpu_tensor_write(t, 0, buf, n_f32 * sizeof(float)), "nan write");
    free(buf);
}

static void check_close_f32(const char *what, const float *got, const float *ref, uint64_t n, float tol) {
    double max_abs = 1.0;
    for (uint64_t i = 0; i < n; i++) {
        const double a = fabs((double)ref[i]);
        if (a > max_abs) max_abs = a;
    }
    double worst = 0.0;
    uint64_t wi = 0;
    for (uint64_t i = 0; i < n; i++) {
        if (!isfinite(got[i]) || !isfinite(ref[i])) {
            fprintf(stderr, "FAIL %s: non-finite at %llu got=%g ref=%g\n",
                    what, (unsigned long long)i, (double)got[i], (double)ref[i]);
            exit(1);
        }
        const double d = fabs((double)got[i] - (double)ref[i]);
        const double scale = 1.0 + fabs((double)ref[i]) + 1e-2 * max_abs;
        if (d / scale > worst) {
            worst = d / scale;
            wi = i;
        }
    }
    if (worst > (double)tol) {
        fprintf(stderr, "FAIL %s: rel_err=%.6g at %llu got=%.7g ref=%.7g (tol=%.6g, max_abs=%.3g)\n",
                what, worst, (unsigned long long)wi, (double)got[wi], (double)ref[wi], (double)tol, max_abs);
        exit(1);
    }
}

static void test_tensor_copy(void) {
    const uint64_t cap = 512u * 1024u;
    uint8_t *src_h = malloc(cap);
    uint8_t *dst_h = malloc(cap);
    uint8_t *got_h = malloc(cap);
    require_ok(src_h && dst_h && got_h, "copy host alloc");
    for (uint64_t i = 0; i < cap; i++) src_h[i] = (uint8_t)(rng_u32() & 0xffu);

    ds4_gpu_tensor *src = ds4_gpu_tensor_alloc(cap);
    ds4_gpu_tensor *dst = ds4_gpu_tensor_alloc(cap);
    ds4_gpu_tensor *dummy = ds4_gpu_tensor_alloc(4096u * sizeof(float));
    require_ok(src && dst && dummy, "copy gpu alloc");
    require_ok(ds4_gpu_tensor_write(src, 0, src_h, cap), "copy write src");
    require_ok(ds4_gpu_tensor_fill_f32(dummy, 1.0f, 4096u), "copy fill dummy");

    const struct { uint64_t dst_off, src_off, bytes; bool same_buf; } cases[] = {
        {0, 0, 512, false},
        {4, 12, 1024, false},
        {16, 32, 16384, false},
        {0, 0, 262144, false},
        {0, 0, 393216, false},
        {1, 3, 257, false},
        {0, 4, 4096, true},   
        {4096, 0, 4096, true},
    };
    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ci++) {
        memset(dst_h, 0xA5, cap);
        if (cases[ci].same_buf) {
            memcpy(dst_h, src_h, cap);
            require_ok(ds4_gpu_tensor_write(dst, 0, dst_h, cap), "copy write same");
        } else {
            require_ok(ds4_gpu_tensor_write(dst, 0, dst_h, cap), "copy write dst");
        }
        require_ok(ds4_gpu_begin_commands(), "copy begin");
        
        require_ok(ds4_gpu_add_tensor(dummy, dummy, dummy, 1024u), "copy pre compute");
        require_ok(ds4_gpu_tensor_copy(dst, cases[ci].dst_off,
                                       cases[ci].same_buf ? dst : src,
                                       cases[ci].src_off, cases[ci].bytes), "copy call");
        require_ok(ds4_gpu_add_tensor(dummy, dummy, dummy, 1024u), "copy post compute");
        require_ok(ds4_gpu_end_commands(), "copy end");
        require_ok(ds4_gpu_tensor_read(dst, 0, got_h, cap), "copy read");
        memmove(dst_h + cases[ci].dst_off,
                (cases[ci].same_buf ? dst_h : src_h) + cases[ci].src_off,
                cases[ci].bytes);
        if (memcmp(got_h, dst_h, cap) != 0) {
            fprintf(stderr, "FAIL copy case %zu (dst=%llu src=%llu bytes=%llu same=%d)\n",
                    ci, (unsigned long long)cases[ci].dst_off, (unsigned long long)cases[ci].src_off,
                    (unsigned long long)cases[ci].bytes, (int)cases[ci].same_buf);
            exit(1);
        }
    }

    
    const int iters = 30;
    for (int w = 0; w < 5; w++) {
        require_ok(ds4_gpu_begin_commands(), "copy warm begin");
        for (int l = 0; l < 40; l++) {
            require_ok(ds4_gpu_add_tensor(dummy, dummy, dummy, 4096u), "warm add");
            require_ok(ds4_gpu_tensor_copy(dst, (uint64_t)l * 8192u, src, (uint64_t)l * 8192u, 8192u), "warm cp");
        }
        require_ok(ds4_gpu_end_commands(), "copy warm end");
    }
    const double t0 = now_sec();
    for (int it = 0; it < iters; it++) {
        require_ok(ds4_gpu_begin_commands(), "copy bench begin");
        for (int l = 0; l < 40; l++) {
            require_ok(ds4_gpu_add_tensor(dummy, dummy, dummy, 4096u), "bench add");
            require_ok(ds4_gpu_tensor_copy(dst, (uint64_t)l * 8192u, src, (uint64_t)l * 8192u, 8192u), "bench cp");
        }
        require_ok(ds4_gpu_end_commands(), "copy bench end");
    }
    const double ms = (now_sec() - t0) * 1000.0 / iters;
    printf("PASS tensor_copy: 8 cases exact | 40x(add+8KB_copy) = %.3f ms/step\n", ms);

    ds4_gpu_tensor_free(dummy);
    ds4_gpu_tensor_free(dst);
    ds4_gpu_tensor_free(src);
    free(got_h); free(dst_h); free(src_h);
}

static void make_selected(int32_t *sel, float *wts, uint32_t T, uint32_t K, uint32_t base_e, uint32_t bank_n,
                          uint32_t *unique_out) {
    uint8_t seen[512] = {0};
    uint32_t uniq = 0;
    for (uint32_t t = 0; t < T; t++) {
        uint8_t row_seen[512] = {0};
        for (uint32_t s = 0; s < K; s++) {
            int32_t e;
            if (t > 0 && (s % 3u) == 0u) {
                e = sel[s]; 
            } else {
                do {
                    e = (int32_t)(base_e + (rng_u32() % bank_n));
                } while (row_seen[e]);
            }
            row_seen[e] = 1;
            sel[t * K + s] = e;
            wts[t * K + s] = 1.0f / (float)K;
            if (!seen[e]) { seen[e] = 1; uniq++; }
        }
    }
    if (unique_out) *unique_out = uniq;
}

static void test_muse_iq2xxs_moe(void) {
    const uint32_t NE = 64u, K = 8u, LAT = 4096u, FF = 4096u;
    const uint64_t row_b = (LAT / 256u) * 66u;
    const uint64_t exp_b = row_b * FF; 
    const uint64_t total_b = (uint64_t)NE * exp_b;
    const uint64_t map_sz = (total_b * 3u + 65535u) & ~65535ull;
    uint8_t *map = mmap(NULL, map_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    require_ok(map != MAP_FAILED, "muse mmap");
    const uint64_t gate_off = 0u, up_off = total_b, down_off = total_b * 2u;
    fill_iq2xxs(map + gate_off, (uint64_t)NE * FF * (LAT / 256u));
    fill_iq2xxs(map + up_off,   (uint64_t)NE * FF * (LAT / 256u));
    fill_iq2xxs(map + down_off, (uint64_t)NE * LAT * (FF / 256u));
    require_ok(ds4_gpu_set_model_map(map, map_sz), "muse map");

    const uint32_t T = 4u;
    float *xh = malloc((size_t)T * LAT * sizeof(float));
    int32_t sel_h[4 * 8];
    float wts_h[4 * 8];
    require_ok(xh != NULL, "muse xh");
    for (uint32_t i = 0; i < T * LAT; i++) xh[i] = rng_f32(0.5f);
    uint32_t uniq = 0;
    make_selected(sel_h, wts_h, T, K, 0u, NE, &uniq);

    ds4_gpu_tensor *x = ds4_gpu_tensor_alloc((uint64_t)T * LAT * sizeof(float));
    ds4_gpu_tensor *sel = ds4_gpu_tensor_alloc((uint64_t)T * K * sizeof(int32_t));
    ds4_gpu_tensor *mid_ref = ds4_gpu_tensor_alloc((uint64_t)T * K * FF * sizeof(float));
    ds4_gpu_tensor *mid_got = ds4_gpu_tensor_alloc((uint64_t)T * K * FF * sizeof(float));
    ds4_gpu_tensor *part_ref = ds4_gpu_tensor_alloc((uint64_t)T * K * LAT * sizeof(float));
    ds4_gpu_tensor *part_got = ds4_gpu_tensor_alloc((uint64_t)T * K * LAT * sizeof(float));
    require_ok(x && sel && mid_ref && mid_got && part_ref && part_got, "muse gpu alloc");
    require_ok(ds4_gpu_tensor_write(x, 0, xh, (uint64_t)T * LAT * sizeof(float)), "muse x");
    require_ok(ds4_gpu_tensor_write(sel, 0, sel_h, (uint64_t)T * K * sizeof(int32_t)), "muse sel");

    
    fill_nan_tensor(mid_ref, (uint64_t)T * K * FF);
    fill_nan_tensor(mid_got, (uint64_t)T * K * FF);
    fill_nan_tensor(part_ref, (uint64_t)T * K * LAT);
    fill_nan_tensor(part_got, (uint64_t)T * K * LAT);
    require_ok(ds4_gpu_begin_commands(), "muse ref begin");
    require_ok(ds4_gpu_core_moe_mv_mid_tensor(mid_ref, x, sel, map, map_sz, gate_off, up_off,
                                              16u, NE, T, K, LAT, FF, 0, 0, UINT32_MAX), "muse mid ref");
    require_ok(ds4_gpu_core_moe_mv_down_tensor(part_ref, mid_ref, sel, map, map_sz, down_off,
                                               16u, NE, T, K, FF, LAT, 0, UINT32_MAX), "muse down ref");
    require_ok(ds4_gpu_end_commands(), "muse ref end");

    require_ok(ds4_gpu_begin_commands(), "muse tiled begin");
    require_ok(ds4_gpu_core_moe_mv_tiles_plan_tensor(sel, NE, T, K, 16u, 16u, FF, LAT, 0u, NE), "muse plan");
    require_ok(ds4_gpu_core_moe_mv_mid_tiled_tensor(mid_got, x, map, map_sz, gate_off, up_off,
                                                    16u, NE, T, K, LAT, FF, 0.0f, 0, 0, UINT32_MAX), "muse mid tiled");
    require_ok(ds4_gpu_core_moe_mv_down_tiled_tensor(part_got, mid_got, map, map_sz, down_off,
                                                     16u, NE, T, K, FF, LAT, 0, UINT32_MAX), "muse down tiled");
    require_ok(ds4_gpu_end_commands(), "muse tiled end");

    float *mr = malloc((size_t)T * K * FF * sizeof(float));
    float *mg = malloc((size_t)T * K * FF * sizeof(float));
    float *pr = malloc((size_t)T * K * LAT * sizeof(float));
    float *pg = malloc((size_t)T * K * LAT * sizeof(float));
    require_ok(mr && mg && pr && pg, "muse read malloc");
    require_ok(ds4_gpu_tensor_read(mid_ref, 0, mr, (uint64_t)T * K * FF * sizeof(float)), "mr");
    require_ok(ds4_gpu_tensor_read(mid_got, 0, mg, (uint64_t)T * K * FF * sizeof(float)), "mg");
    require_ok(ds4_gpu_tensor_read(part_ref, 0, pr, (uint64_t)T * K * LAT * sizeof(float)), "pr");
    require_ok(ds4_gpu_tensor_read(part_got, 0, pg, (uint64_t)T * K * LAT * sizeof(float)), "pg");
    if (!getenv("DS4_CORE_MOE_IQ2_PROBE")) {
        check_close_f32("muse iq2xxs mid T=4 tiled vs untiled", mg, mr, (uint64_t)T * K * FF, 0.0f);
        check_close_f32("muse iq2xxs down T=4 tiled vs untiled", pg, pr, (uint64_t)T * K * LAT, 0.0f);
    }
    free(mr); free(mg); free(pr); free(pg);

    
    ds4_gpu_tensor *sel_rot[8];
    for (int b = 0; b < 8; b++) {
        int32_t s1[8];
        for (uint32_t k = 0; k < K; k++) s1[k] = b * 8 + (int32_t)k;
        sel_rot[b] = ds4_gpu_tensor_alloc(K * sizeof(int32_t));
        require_ok(sel_rot[b] && ds4_gpu_tensor_write(sel_rot[b], 0, s1, K * sizeof(int32_t)), "rot sel");
    }
    const double peak = peak_bw_gbs();
    const int reps = 16;
    
    const double tw_m = now_sec();
    do {
        require_ok(ds4_gpu_begin_commands(), "muse warm b");
        for (int i = 0; i < 8; i++) {
            require_ok(ds4_gpu_core_moe_mv_mid_tensor(mid_got, x, sel_rot[i], map, map_sz, gate_off, up_off,
                                                      16u, NE, 1u, K, LAT, FF, 0, 0, UINT32_MAX) &&
                       ds4_gpu_core_moe_mv_down_tensor(part_got, mid_got, sel_rot[i], map, map_sz, down_off,
                                                       16u, NE, 1u, K, FF, LAT, 0, UINT32_MAX), "muse warm");
        }
        require_ok(ds4_gpu_end_commands(), "muse warm e");
    } while ((now_sec() - tw_m) < 0.04);
    double t0 = now_sec();
    require_ok(ds4_gpu_begin_commands(), "m1 b");
    for (int i = 0; i < reps; i++) {
        require_ok(ds4_gpu_core_moe_mv_mid_tensor(mid_got, x, sel_rot[i & 7], map, map_sz, gate_off, up_off,
                                                  16u, NE, 1u, K, LAT, FF, 0, 0, UINT32_MAX), "m1");
    }
    require_ok(ds4_gpu_end_commands(), "m1 e");
    double us_mid1 = (now_sec() - t0) * 1e6 / reps;
    double bw_mid1 = ((double)(2u * K * exp_b) / 1e9) / (us_mid1 * 1e-6);

    
    t0 = now_sec();
    require_ok(ds4_gpu_begin_commands(), "d1 b");
    for (int i = 0; i < reps; i++) {
        require_ok(ds4_gpu_core_moe_mv_down_tensor(part_got, mid_got, sel_rot[i & 7], map, map_sz, down_off,
                                                   16u, NE, 1u, K, FF, LAT, 0, UINT32_MAX), "d1");
    }
    require_ok(ds4_gpu_end_commands(), "d1 e");
    double us_dn1 = (now_sec() - t0) * 1e6 / reps;
    double bw_dn1 = ((double)(K * exp_b) / 1e9) / (us_dn1 * 1e-6);

    
    ds4_gpu_tensor *sel4[2];
    uint32_t uniq4[2];
    for (int b = 0; b < 2; b++) {
        int32_t s4[4 * 8]; float w4[4 * 8];
        make_selected(s4, w4, T, K, (uint32_t)(b * 32), 32u, &uniq4[b]);
        sel4[b] = ds4_gpu_tensor_alloc((uint64_t)T * K * sizeof(int32_t));
        require_ok(sel4[b] && ds4_gpu_tensor_write(sel4[b], 0, s4, (uint64_t)T * K * sizeof(int32_t)), "sel4");
    }
    const double avg_uniq = 0.5 * (uniq4[0] + uniq4[1]);
    t0 = now_sec();
    require_ok(ds4_gpu_begin_commands(), "t4 b");
    for (int i = 0; i < reps; i++) {
        require_ok(ds4_gpu_core_moe_mv_tiles_plan_tensor(sel4[i & 1], NE, T, K, 16u, 16u, FF, LAT, 0u, NE) &&
                   ds4_gpu_core_moe_mv_mid_tiled_tensor(mid_got, x, map, map_sz, gate_off, up_off,
                                                        16u, NE, T, K, LAT, FF, 0.0f, 0, 0, UINT32_MAX) &&
                   ds4_gpu_core_moe_mv_down_tiled_tensor(part_got, mid_got, map, map_sz, down_off,
                                                         16u, NE, T, K, FF, LAT, 0, UINT32_MAX), "t4");
    }
    require_ok(ds4_gpu_end_commands(), "t4 e");
    double us_t4 = (now_sec() - t0) * 1e6 / reps;
    double bw_t4 = ((avg_uniq * 3.0 * (double)exp_b) / 1e9) / (us_t4 * 1e-6);

    printf("PASS muse_iq2xxs: T1 mid=%.1fus (%.1f GB/s, %.1f%%) | T1 down=%.1fus (%.1f GB/s, %.1f%%) | T4 tiled(uniq=%.1f)=%.1fus (%.1f GB/s, %.1f%%)\n",
           us_mid1, bw_mid1, 100.0 * bw_mid1 / peak,
           us_dn1, bw_dn1, 100.0 * bw_dn1 / peak,
           avg_uniq, us_t4, bw_t4, 100.0 * bw_t4 / peak);

    for (int b = 0; b < 8; b++) ds4_gpu_tensor_free(sel_rot[b]);
    for (int b = 0; b < 2; b++) ds4_gpu_tensor_free(sel4[b]);
    ds4_gpu_tensor_free(x); ds4_gpu_tensor_free(sel);
    ds4_gpu_tensor_free(mid_ref); ds4_gpu_tensor_free(mid_got);
    ds4_gpu_tensor_free(part_ref); ds4_gpu_tensor_free(part_got);
    free(xh);
    defer_model_unmap(map, map_sz);
}

static void test_hy4_q4k_q6k_tiled(void) {
    const uint32_t NE = 96u, K = 16u, D = 1536u;
    const uint64_t q4_row = (D / 256u) * 144u, q4_exp = q4_row * D; 
    const uint64_t q6_row = (D / 256u) * 210u, q6_exp = q6_row * D; 
    const uint64_t q4_tot = (uint64_t)NE * q4_exp; 
    const uint64_t q6_tot = (uint64_t)NE * q6_exp; 
    const uint64_t map_sz = (q4_tot * 3u + q6_tot + 65535u) & ~65535ull;
    uint8_t *map = mmap(NULL, map_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    require_ok(map != MAP_FAILED, "hy4 mmap");
    const uint64_t gate_off = 0u, up_off = q4_tot, dn4_off = q4_tot * 2u, dn6_off = q4_tot * 3u;
    fill_q4k(map + gate_off, (uint64_t)NE * D * (D / 256u));
    fill_q4k(map + up_off,   (uint64_t)NE * D * (D / 256u));
    fill_q4k(map + dn4_off,  (uint64_t)NE * D * (D / 256u));
    fill_q6k(map + dn6_off,  (uint64_t)NE * D * (D / 256u));
    require_ok(ds4_gpu_set_model_map(map, map_sz), "hy4 map");

    const uint32_t T = 4u;
    float *xh = malloc((size_t)T * D * sizeof(float));
    int32_t sel_h[4 * 16];
    float wts_h[4 * 16];
    for (uint32_t i = 0; i < T * D; i++) xh[i] = rng_f32(0.5f);
    uint32_t uniq = 0;
    make_selected(sel_h, wts_h, T, K, 0u, 64u, &uniq);

    ds4_gpu_tensor *x = ds4_gpu_tensor_alloc((uint64_t)T * D * sizeof(float));
    ds4_gpu_tensor *sel = ds4_gpu_tensor_alloc((uint64_t)T * K * sizeof(int32_t));
    ds4_gpu_tensor *wts = ds4_gpu_tensor_alloc((uint64_t)T * K * sizeof(float));
    ds4_gpu_tensor *mid_ref = ds4_gpu_tensor_alloc((uint64_t)T * K * D * sizeof(float));
    ds4_gpu_tensor *mid_got = ds4_gpu_tensor_alloc((uint64_t)T * K * D * sizeof(float));
    ds4_gpu_tensor *p4_ref = ds4_gpu_tensor_alloc((uint64_t)T * K * D * sizeof(float));
    ds4_gpu_tensor *p4_got = ds4_gpu_tensor_alloc((uint64_t)T * K * D * sizeof(float));
    ds4_gpu_tensor *p6_ref = ds4_gpu_tensor_alloc((uint64_t)T * K * D * sizeof(float));
    ds4_gpu_tensor *p6_got = ds4_gpu_tensor_alloc((uint64_t)T * K * D * sizeof(float));
    require_ok(x && sel && wts && mid_ref && mid_got && p4_ref && p4_got && p6_ref && p6_got, "hy4 alloc");
    require_ok(ds4_gpu_tensor_write(x, 0, xh, (uint64_t)T * D * sizeof(float)), "hy4 x");
    require_ok(ds4_gpu_tensor_write(sel, 0, sel_h, (uint64_t)T * K * sizeof(int32_t)), "hy4 sel");
    require_ok(ds4_gpu_tensor_write(wts, 0, wts_h, (uint64_t)T * K * sizeof(float)), "hy4 wts");

    
    fill_nan_tensor(mid_got, (uint64_t)T * K * D);
    fill_nan_tensor(p4_got, (uint64_t)T * K * D);
    fill_nan_tensor(p6_got, (uint64_t)T * K * D);
    require_ok(ds4_gpu_begin_commands(), "hy4 ref begin");
    require_ok(ds4_gpu_core_moe_mv_mid_tensor(mid_ref, x, sel, map, map_sz, gate_off, up_off,
                                              12u, NE, T, K, D, D, 0, 0, UINT32_MAX), "hy4 mid ref");
    require_ok(ds4_gpu_core_moe_mv_down_tensor(p4_ref, mid_ref, sel, map, map_sz, dn4_off,
                                               12u, NE, T, K, D, D, 0, UINT32_MAX), "hy4 dn4 ref");
    for (uint32_t p = 0; p < T * K; p++) {
        ds4_gpu_tensor *mv = ds4_gpu_tensor_view(mid_ref, (uint64_t)p * D * 4u, (uint64_t)D * 4u);
        ds4_gpu_tensor *pv = ds4_gpu_tensor_view(p6_ref,  (uint64_t)p * D * 4u, (uint64_t)D * 4u);
        require_ok(mv && pv &&
                   ds4_gpu_matmul_q6_K_batch_rows_tensor(pv, map, map_sz,
                                                         dn6_off + (uint64_t)sel_h[p] * q6_exp,
                                                         D, D, mv, 1u, false), "hy4 dn6 ref");
        ds4_gpu_tensor_free(mv);
        ds4_gpu_tensor_free(pv);
    }
    require_ok(ds4_gpu_end_commands(), "hy4 ref end");

    require_ok(ds4_gpu_begin_commands() &&
               ds4_gpu_core_moe_mv_tiles_plan_tensor(sel, NE, T, K, 12u, 12u, D, D, 0u, NE) &&
               ds4_gpu_core_moe_mv_mid_tiled_tensor(mid_got, x, map, map_sz, gate_off, up_off,
                                                    12u, NE, T, K, D, D, 0.0f, 0, 0, UINT32_MAX) &&
               ds4_gpu_core_moe_mv_down_tiled_tensor(p4_got, mid_ref, map, map_sz, dn4_off,
                                                     12u, NE, T, K, D, D, 0, UINT32_MAX) &&
               ds4_gpu_core_moe_mv_tiles_plan_tensor(sel, NE, T, K, 12u, 14u, D, D, 0u, NE) &&
               ds4_gpu_core_moe_mv_down_tiled_tensor(p6_got, mid_ref, map, map_sz, dn6_off,
                                                     14u, NE, T, K, D, D, 0, UINT32_MAX) &&
               ds4_gpu_end_commands(), "hy4 tiled");

    const size_t n_el = (size_t)T * K * D;
    float *r = malloc(n_el * sizeof(float)), *g = malloc(n_el * sizeof(float));
    require_ok(r && g, "hy4 cmp alloc");
    require_ok(ds4_gpu_tensor_read(mid_ref, 0, r, n_el * 4) && ds4_gpu_tensor_read(mid_got, 0, g, n_el * 4), "m");
    check_close_f32("hy4 mid_q4k_tiled", g, r, n_el, 1e-4f);
    require_ok(ds4_gpu_tensor_read(p4_ref, 0, r, n_el * 4) && ds4_gpu_tensor_read(p4_got, 0, g, n_el * 4), "p4");
    check_close_f32("hy4 down_q4k_tiled", g, r, n_el, 1e-4f);
    require_ok(ds4_gpu_tensor_read(p6_ref, 0, r, n_el * 4) && ds4_gpu_tensor_read(p6_got, 0, g, n_el * 4), "p6");
    check_close_f32("hy4 down_q6k_tiled", g, r, n_el, 1e-4f);
    free(r); free(g);

    
    ds4_gpu_tensor *sel_r[2];
    uint32_t ur[2];
    for (int b = 0; b < 2; b++) {
        int32_t sb[4 * 16]; float wb[4 * 16];
        make_selected(sb, wb, T, K, (uint32_t)(b * 48), 48u, &ur[b]);
        sel_r[b] = ds4_gpu_tensor_alloc((uint64_t)T * K * sizeof(int32_t));
        require_ok(sel_r[b] && ds4_gpu_tensor_write(sel_r[b], 0, sb, (uint64_t)T * K * sizeof(int32_t)), "hy4 sr");
    }
    const double avg_u = 0.5 * (ur[0] + ur[1]);
    const double peak = peak_bw_gbs();
    const int reps = 20;
    
    const double tw_h = now_sec();
    do {
        require_ok(ds4_gpu_begin_commands(), "hm warm b");
        for (int i = 0; i < 4; i++) {
            require_ok(ds4_gpu_core_moe_mv_tiles_plan_tensor(sel_r[i & 1], NE, T, K, 12u, 12u, D, D, 0u, NE) &&
                       ds4_gpu_core_moe_mv_mid_tiled_tensor(mid_got, x, map, map_sz, gate_off, up_off,
                                                            12u, NE, T, K, D, D, 0.0f, 0, 0, UINT32_MAX) &&
                       ds4_gpu_core_moe_mv_down_tiled_tensor(p4_got, mid_got, map, map_sz, dn4_off,
                                                             12u, NE, T, K, D, D, 0, UINT32_MAX) &&
                       ds4_gpu_core_moe_mv_tiles_plan_tensor(sel_r[i & 1], NE, T, K, 12u, 14u, D, D, 0u, NE) &&
                       ds4_gpu_core_moe_mv_down_tiled_tensor(p6_got, mid_got, map, map_sz, dn6_off,
                                                             14u, NE, T, K, D, D, 0, UINT32_MAX), "hm warm");
        }
        require_ok(ds4_gpu_end_commands(), "hm warm e");
    } while ((now_sec() - tw_h) < 0.04);

    double t0 = now_sec();
    require_ok(ds4_gpu_begin_commands(), "hm b");
    for (int i = 0; i < reps; i++) {
        require_ok(ds4_gpu_core_moe_mv_tiles_plan_tensor(sel_r[i & 1], NE, T, K, 12u, 12u, D, D, 0u, NE) &&
                   ds4_gpu_core_moe_mv_mid_tiled_tensor(mid_got, x, map, map_sz, gate_off, up_off,
                                                        12u, NE, T, K, D, D, 0.0f, 0, 0, UINT32_MAX), "hm");
    }
    require_ok(ds4_gpu_end_commands(), "hm e");
    double us_m = (now_sec() - t0) * 1e6 / reps;
    double bw_m = ((avg_u * 2.0 * (double)q4_exp) / 1e9) / (us_m * 1e-6);

    t0 = now_sec();
    require_ok(ds4_gpu_begin_commands(), "hd4 b");
    for (int i = 0; i < reps; i++) {
        require_ok(ds4_gpu_core_moe_mv_tiles_plan_tensor(sel_r[i & 1], NE, T, K, 12u, 12u, D, D, 0u, NE) &&
                   ds4_gpu_core_moe_mv_down_tiled_tensor(p4_got, mid_got, map, map_sz, dn4_off,
                                                         12u, NE, T, K, D, D, 0, UINT32_MAX), "hd4");
    }
    require_ok(ds4_gpu_end_commands(), "hd4 e");
    double us_d4 = (now_sec() - t0) * 1e6 / reps;
    double bw_d4 = ((avg_u * (double)q4_exp) / 1e9) / (us_d4 * 1e-6);

    t0 = now_sec();
    require_ok(ds4_gpu_begin_commands(), "hd6 b");
    for (int i = 0; i < reps; i++) {
        require_ok(ds4_gpu_core_moe_mv_tiles_plan_tensor(sel_r[i & 1], NE, T, K, 12u, 14u, D, D, 0u, NE) &&
                   ds4_gpu_core_moe_mv_down_tiled_tensor(p6_got, mid_got, map, map_sz, dn6_off,
                                                         14u, NE, T, K, D, D, 0, UINT32_MAX), "hd6");
    }
    require_ok(ds4_gpu_end_commands(), "hd6 e");
    double us_d6 = (now_sec() - t0) * 1e6 / reps;
    double bw_d6 = ((avg_u * (double)q6_exp) / 1e9) / (us_d6 * 1e-6);

    printf("PASS hy4_tiled(T=4,uniq=%.1f): mid_q4k=%.1fus (%.1f GB/s, %.1f%%) | dn_q4k=%.1fus (%.1f GB/s, %.1f%%) | dn_q6k=%.1fus (%.1f GB/s, %.1f%%)\n",
           avg_u, us_m, bw_m, 100.0 * bw_m / peak,
           us_d4, bw_d4, 100.0 * bw_d4 / peak,
           us_d6, bw_d6, 100.0 * bw_d6 / peak);

    ds4_gpu_tensor_free(sel_r[0]); ds4_gpu_tensor_free(sel_r[1]);
    ds4_gpu_tensor_free(x); ds4_gpu_tensor_free(sel); ds4_gpu_tensor_free(wts);
    ds4_gpu_tensor_free(mid_ref); ds4_gpu_tensor_free(mid_got);
    ds4_gpu_tensor_free(p4_ref); ds4_gpu_tensor_free(p4_got);
    ds4_gpu_tensor_free(p6_ref); ds4_gpu_tensor_free(p6_got);
    free(xh);
    defer_model_unmap(map, map_sz);
}

static void test_mxfp4_and_qwen_moe(void) {
    const uint32_t NE = 96u, K = 8u, E = 4096u, FF = 768u;
    const uint64_t up_row = (E / 32u) * 17u, up_exp = up_row * FF; 
    const uint64_t dn_row = (FF / 32u) * 17u, dn_exp = dn_row * E; 
    const uint64_t tot = (uint64_t)NE * up_exp; 
    const uint64_t map_sz = (tot * 2u + 65535u) & ~65535ull;
    uint8_t *map = mmap(NULL, map_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    require_ok(map != MAP_FAILED, "m5 mmap");
    fill_mxfp4(map, (uint64_t)NE * FF * (E / 32u));
    fill_mxfp4(map + tot, (uint64_t)NE * E * (FF / 32u));
    require_ok(ds4_gpu_set_model_map(map, map_sz), "m5 map");

    float *xh = malloc((size_t)E * sizeof(float));
    for (uint32_t i = 0; i < E; i++) xh[i] = rng_f32(0.5f);
    ds4_gpu_tensor *x = ds4_gpu_tensor_alloc((uint64_t)E * sizeof(float));
    ds4_gpu_tensor *mid = ds4_gpu_tensor_alloc((uint64_t)K * FF * sizeof(float));
    ds4_gpu_tensor *part = ds4_gpu_tensor_alloc((uint64_t)K * E * sizeof(float));
    require_ok(x && mid && part && ds4_gpu_tensor_write(x, 0, xh, (uint64_t)E * sizeof(float)), "m5 x");

    ds4_gpu_tensor *sel_r[12];
    for (int b = 0; b < 12; b++) {
        int32_t s[8];
        for (uint32_t k = 0; k < K; k++) s[k] = b * 8 + (int32_t)k;
        sel_r[b] = ds4_gpu_tensor_alloc(K * sizeof(int32_t));
        require_ok(sel_r[b] && ds4_gpu_tensor_write(sel_r[b], 0, s, K * sizeof(int32_t)), "m5 s");
    }
    
    fill_nan_tensor(mid, (uint64_t)K * FF);
    fill_nan_tensor(part, (uint64_t)K * E);
    require_ok(ds4_gpu_begin_commands() &&
               ds4_gpu_core_moe_mv_mid_relu2_tensor(mid, x, sel_r[0], map, map_sz, 0u, 39u, NE, 1u, K, E, FF, 4.0f) &&
               ds4_gpu_core_moe_mv_down_tensor(part, mid, sel_r[0], map, map_sz, tot, 39u, NE, 1u, K, FF, E, 0, UINT32_MAX) &&
               ds4_gpu_end_commands(), "m5 sanity");
    float *chk = malloc((size_t)K * E * sizeof(float));
    require_ok(chk && ds4_gpu_tensor_read(part, 0, chk, (uint64_t)K * E * sizeof(float)), "m5 read");
    for (uint32_t i = 0; i < K * E; i++) require_ok(isfinite(chk[i]), "m5 finite");
    free(chk);

    const double peak = peak_bw_gbs();
    const int reps = 36;
    const double tw_m5 = now_sec();
    do {
        require_ok(ds4_gpu_begin_commands(), "m5 warm b");
        for (int i = 0; i < 12; i++)
            require_ok(ds4_gpu_core_moe_mv_mid_relu2_tensor(mid, x, sel_r[i], map, map_sz, 0u, 39u, NE, 1u, K, E, FF, 4.0f) &&
                       ds4_gpu_core_moe_mv_down_tensor(part, mid, sel_r[i], map, map_sz, tot, 39u, NE, 1u, K, FF, E, 0, UINT32_MAX), "m5w");
        require_ok(ds4_gpu_end_commands(), "m5 warm e");
    } while ((now_sec() - tw_m5) < 0.04);
    double t0 = now_sec();
    require_ok(ds4_gpu_begin_commands(), "m5 mid b");
    for (int i = 0; i < reps; i++)
        require_ok(ds4_gpu_core_moe_mv_mid_relu2_tensor(mid, x, sel_r[i % 12], map, map_sz, 0u, 39u, NE, 1u, K, E, FF, 4.0f), "m5m");
    require_ok(ds4_gpu_end_commands(), "m5 mid e");
    double us_m = (now_sec() - t0) * 1e6 / reps;
    double bw_m = ((double)(K * up_exp) / 1e9) / (us_m * 1e-6);

    t0 = now_sec();
    require_ok(ds4_gpu_begin_commands(), "m5 dn b");
    for (int i = 0; i < reps; i++)
        require_ok(ds4_gpu_core_moe_mv_down_tensor(part, mid, sel_r[i % 12], map, map_sz, tot, 39u, NE, 1u, K, FF, E, 0, UINT32_MAX), "m5d");
    require_ok(ds4_gpu_end_commands(), "m5 dn e");
    double us_d = (now_sec() - t0) * 1e6 / reps;
    double bw_d = ((double)(K * dn_exp) / 1e9) / (us_d * 1e-6);

    printf("PASS m5_mxfp4(T=1): mid_relu2=%.1fus (%.1f GB/s, %.1f%%) | down_mxfp4=%.1fus (%.1f GB/s, %.1f%%)\n",
           us_m, bw_m, 100.0 * bw_m / peak, us_d, bw_d, 100.0 * bw_d / peak);

    const uint32_t T4 = 4u;
    float *xh4 = malloc((size_t)T4 * E * sizeof(float));
    int32_t sel4_h[4 * 8];
    float wts4_h[4 * 8];
    uint32_t uniq4 = 0u;
    require_ok(xh4 != NULL, "m5 t4 xh");
    for (uint32_t i = 0; i < T4 * E; i++) xh4[i] = rng_f32(0.5f);
    make_selected(sel4_h, wts4_h, T4, K, 0u, NE, &uniq4);
    ds4_gpu_tensor *x4 = ds4_gpu_tensor_alloc((uint64_t)T4 * E * sizeof(float));
    ds4_gpu_tensor *sel4 = ds4_gpu_tensor_alloc((uint64_t)T4 * K * sizeof(int32_t));
    ds4_gpu_tensor *mid4_ref = ds4_gpu_tensor_alloc((uint64_t)T4 * K * FF * sizeof(float));
    ds4_gpu_tensor *mid4_got = ds4_gpu_tensor_alloc((uint64_t)T4 * K * FF * sizeof(float));
    ds4_gpu_tensor *part4_ref = ds4_gpu_tensor_alloc((uint64_t)T4 * K * E * sizeof(float));
    ds4_gpu_tensor *part4_got = ds4_gpu_tensor_alloc((uint64_t)T4 * K * E * sizeof(float));
    require_ok(x4 && sel4 && mid4_ref && mid4_got && part4_ref && part4_got, "m5 t4 alloc");
    require_ok(ds4_gpu_tensor_write(x4, 0, xh4, (uint64_t)T4 * E * sizeof(float)) &&
               ds4_gpu_tensor_write(sel4, 0, sel4_h, (uint64_t)T4 * K * sizeof(int32_t)), "m5 t4 wr");
    fill_nan_tensor(mid4_ref, (uint64_t)T4 * K * FF);
    fill_nan_tensor(mid4_got, (uint64_t)T4 * K * FF);
    fill_nan_tensor(part4_ref, (uint64_t)T4 * K * E);
    fill_nan_tensor(part4_got, (uint64_t)T4 * K * E);
    require_ok(ds4_gpu_begin_commands(), "m5 t4 ref b");
    for (uint32_t t = 0u; t < T4; t++) {
        ds4_gpu_tensor *xv = ds4_gpu_tensor_view(x4, (uint64_t)t * E * 4u, (uint64_t)E * 4u);
        ds4_gpu_tensor *sv = ds4_gpu_tensor_view(sel4, (uint64_t)t * K * 4u, (uint64_t)K * 4u);
        ds4_gpu_tensor *mv = ds4_gpu_tensor_view(mid4_ref, (uint64_t)t * K * FF * 4u, (uint64_t)K * FF * 4u);
        ds4_gpu_tensor *pv = ds4_gpu_tensor_view(part4_ref, (uint64_t)t * K * E * 4u, (uint64_t)K * E * 4u);
        require_ok(xv && sv && mv && pv &&
                   ds4_gpu_core_moe_mv_mid_relu2_tensor(mv, xv, sv, map, map_sz, 0u, 39u, NE, 1u, K, E, FF, 4.0f) &&
                   ds4_gpu_core_moe_mv_down_tensor(pv, mv, sv, map, map_sz, tot, 39u, NE, 1u, K, FF, E, 0, UINT32_MAX),
                   "m5 t4 ref row");
        ds4_gpu_tensor_free(xv); ds4_gpu_tensor_free(sv);
        ds4_gpu_tensor_free(mv); ds4_gpu_tensor_free(pv);
    }
    require_ok(ds4_gpu_end_commands(), "m5 t4 ref e");
    require_ok(ds4_gpu_begin_commands() &&
               ds4_gpu_core_moe_mv_tiles_plan_tensor(sel4, NE, T4, K, 39u, 39u, FF, E, 0u, NE) &&
               ds4_gpu_core_moe_mv_mid_relu2_tiled_tensor(mid4_got, x4, map, map_sz, 0u, 39u, NE, T4, K, E, FF, 4.0f) &&
               ds4_gpu_core_moe_mv_down_tiled_tensor(part4_got, mid4_got, map, map_sz, tot, 39u, NE, T4, K, FF, E, 0, UINT32_MAX) &&
               ds4_gpu_end_commands(), "m5 t4 tiled");
    float *mr4 = malloc((size_t)T4 * K * FF * 4u), *mg4 = malloc((size_t)T4 * K * FF * 4u);
    float *pr4 = malloc((size_t)T4 * K * E * 4u), *pg4 = malloc((size_t)T4 * K * E * 4u);
    require_ok(mr4 && mg4 && pr4 && pg4, "m5 t4 cmp alloc");
    require_ok(ds4_gpu_tensor_read(mid4_ref, 0, mr4, (uint64_t)T4 * K * FF * 4u) &&
               ds4_gpu_tensor_read(mid4_got, 0, mg4, (uint64_t)T4 * K * FF * 4u) &&
               ds4_gpu_tensor_read(part4_ref, 0, pr4, (uint64_t)T4 * K * E * 4u) &&
               ds4_gpu_tensor_read(part4_got, 0, pg4, (uint64_t)T4 * K * E * 4u), "m5 t4 rd");
    check_close_f32("m5_t4_mid_relu2_tiled_exact", mg4, mr4, (uint64_t)T4 * K * FF, 0.0f);
    check_close_f32("m5_t4_down_mxfp4_tiled_exact", pg4, pr4, (uint64_t)T4 * K * E, 0.0f);
    free(mr4); free(mg4); free(pr4); free(pg4);
    ds4_gpu_tensor *sel4_r[3];
    uint32_t u4[3];
    for (int b = 0; b < 3; b++) {
        int32_t sb[4 * 8]; float wb[4 * 8];
        make_selected(sb, wb, T4, K, (uint32_t)(b * 32), 32u, &u4[b]);
        sel4_r[b] = ds4_gpu_tensor_alloc((uint64_t)T4 * K * 4u);
        require_ok(sel4_r[b] && ds4_gpu_tensor_write(sel4_r[b], 0, sb, (uint64_t)T4 * K * 4u), "m5 s4r");
    }
    const double avg_u4 = (u4[0] + u4[1] + u4[2]) / 3.0;
    const int reps4 = 24;
    const double tw_m54 = now_sec();
    do {
        require_ok(ds4_gpu_begin_commands(), "m5 t4w b");
        for (int i = 0; i < 6; i++)
            require_ok(ds4_gpu_core_moe_mv_tiles_plan_tensor(sel4_r[i % 3], NE, T4, K, 39u, 39u, FF, E, 0u, NE) &&
                       ds4_gpu_core_moe_mv_mid_relu2_tiled_tensor(mid4_got, x4, map, map_sz, 0u, 39u, NE, T4, K, E, FF, 4.0f) &&
                       ds4_gpu_core_moe_mv_down_tiled_tensor(part4_got, mid4_got, map, map_sz, tot, 39u, NE, T4, K, FF, E, 0, UINT32_MAX), "m5 t4w");
        require_ok(ds4_gpu_end_commands(), "m5 t4w e");
    } while ((now_sec() - tw_m54) < 0.04);
    t0 = now_sec();
    require_ok(ds4_gpu_begin_commands(), "m5 t4m b");
    for (int i = 0; i < reps4; i++)
        require_ok(ds4_gpu_core_moe_mv_tiles_plan_tensor(sel4_r[i % 3], NE, T4, K, 39u, 39u, FF, E, 0u, NE) &&
                   ds4_gpu_core_moe_mv_mid_relu2_tiled_tensor(mid4_got, x4, map, map_sz, 0u, 39u, NE, T4, K, E, FF, 4.0f), "m5 t4m");
    require_ok(ds4_gpu_end_commands(), "m5 t4m e");
    const double us_m4 = (now_sec() - t0) * 1e6 / reps4;
    const double bw_m4 = ((avg_u4 * (double)up_exp) / 1e9) / (us_m4 * 1e-6);
    t0 = now_sec();
    require_ok(ds4_gpu_begin_commands(), "m5 t4d b");
    for (int i = 0; i < reps4; i++)
        require_ok(ds4_gpu_core_moe_mv_tiles_plan_tensor(sel4_r[i % 3], NE, T4, K, 39u, 39u, FF, E, 0u, NE) &&
                   ds4_gpu_core_moe_mv_down_tiled_tensor(part4_got, mid4_got, map, map_sz, tot, 39u, NE, T4, K, FF, E, 0, UINT32_MAX), "m5 t4d");
    require_ok(ds4_gpu_end_commands(), "m5 t4d e");
    const double us_d4 = (now_sec() - t0) * 1e6 / reps4;
    const double bw_d4 = ((avg_u4 * (double)dn_exp) / 1e9) / (us_d4 * 1e-6);
    printf("PASS m5_mxfp4(T=4,uniq=%.1f,0-ULP): mid_tiled=%.1fus (%.1f GB/s, %.1f%%) | dn_tiled=%.1fus (%.1f GB/s, %.1f%%)\n",
           avg_u4, us_m4, bw_m4, 100.0 * bw_m4 / peak, us_d4, bw_d4, 100.0 * bw_d4 / peak);
    for (int b = 0; b < 3; b++) ds4_gpu_tensor_free(sel4_r[b]);
    ds4_gpu_tensor_free(x4); ds4_gpu_tensor_free(sel4);
    ds4_gpu_tensor_free(mid4_ref); ds4_gpu_tensor_free(mid4_got);
    ds4_gpu_tensor_free(part4_ref); ds4_gpu_tensor_free(part4_got);
    free(xh4);

    for (int b = 0; b < 12; b++) ds4_gpu_tensor_free(sel_r[b]);
    ds4_gpu_tensor_free(x); ds4_gpu_tensor_free(mid); ds4_gpu_tensor_free(part);
    free(xh);
    defer_model_unmap(map, map_sz);
}

static void test_dsv41_q2k_down(void) {
    const uint32_t NE = 48u, K = 6u, IN = 5120u, MID = 2304u, OUT = 5120u;
    const uint64_t g_row = (IN / 256u) * 66u, g_exp = g_row * MID;   
    const uint64_t d_row = (MID / 256u) * 84u, d_exp = d_row * OUT;  
    const uint64_t g_tot = (uint64_t)NE * g_exp;
    const uint64_t d_tot = (uint64_t)NE * d_exp;
    const uint64_t map_sz = (g_tot * 2u + d_tot + 65535u) & ~65535ull;
    uint8_t *map = mmap(NULL, map_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    require_ok(map != MAP_FAILED, "v41 mmap");
    const uint64_t g_off = 0u, u_off = g_tot, d_off = g_tot * 2u;
    fill_iq2xxs(map + g_off, (uint64_t)NE * MID * (IN / 256u));
    fill_iq2xxs(map + u_off, (uint64_t)NE * MID * (IN / 256u));
    fill_q2k(map + d_off,    (uint64_t)NE * OUT * (MID / 256u));
    require_ok(ds4_gpu_set_model_map(map, map_sz), "v41 map");

    float *xh = malloc((size_t)IN * sizeof(float));
    for (uint32_t i = 0; i < IN; i++) xh[i] = rng_f32(0.5f);
    ds4_gpu_tensor *x = ds4_gpu_tensor_alloc((uint64_t)IN * sizeof(float));
    ds4_gpu_tensor *out = ds4_gpu_tensor_alloc((uint64_t)OUT * sizeof(float));
    ds4_gpu_tensor *gate = ds4_gpu_tensor_alloc((uint64_t)K * MID * sizeof(float));
    ds4_gpu_tensor *up = ds4_gpu_tensor_alloc((uint64_t)K * MID * sizeof(float));
    ds4_gpu_tensor *mid = ds4_gpu_tensor_alloc((uint64_t)K * MID * sizeof(float));
    ds4_gpu_tensor *exps = ds4_gpu_tensor_alloc((uint64_t)K * OUT * sizeof(float));
    ds4_gpu_tensor *wts = ds4_gpu_tensor_alloc((uint64_t)K * sizeof(float));
    float wh[6] = {0.2f, 0.2f, 0.2f, 0.15f, 0.15f, 0.1f};
    require_ok(x && out && gate && up && mid && exps && wts, "v41 alloc");
    require_ok(ds4_gpu_tensor_write(x, 0, xh, (uint64_t)IN * sizeof(float)), "v41 x");
    require_ok(ds4_gpu_tensor_write(wts, 0, wh, sizeof(wh)), "v41 wts");

    ds4_gpu_tensor *sel_r[8];
    for (int b = 0; b < 8; b++) {
        int32_t s[6];
        for (uint32_t k = 0; k < K; k++) s[k] = b * 6 + (int32_t)k;
        sel_r[b] = ds4_gpu_tensor_alloc(K * sizeof(int32_t));
        require_ok(sel_r[b] && ds4_gpu_tensor_write(sel_r[b], 0, s, sizeof(s)), "v41 s");
    }

    
    fill_nan_tensor(out, OUT);
    require_ok(ds4_gpu_begin_commands() &&
               ds4_gpu_routed_moe_one_tensor(out, gate, up, mid, exps, map, map_sz,
                                             g_off, u_off, d_off, 16u, 10u,
                                             g_exp, g_row, d_exp, d_row,
                                             IN, MID, OUT, sel_r[0], wts, NE, K, 7.0f, x, NULL, 0u, true) &&
               ds4_gpu_end_commands(), "v41 one");
    float *o1 = malloc((size_t)OUT * sizeof(float));
    require_ok(o1 && ds4_gpu_tensor_read(out, 0, o1, (uint64_t)OUT * sizeof(float)), "v41 o1");
    for (uint32_t i = 0; i < OUT; i++) require_ok(isfinite(o1[i]), "v41 finite");

    
    ds4_gpu_tensor *x2 = ds4_gpu_tensor_alloc((uint64_t)2u * IN * sizeof(float));
    ds4_gpu_tensor *s2 = ds4_gpu_tensor_alloc((uint64_t)2u * K * sizeof(int32_t));
    ds4_gpu_tensor *w2 = ds4_gpu_tensor_alloc((uint64_t)2u * K * sizeof(float));
    ds4_gpu_tensor *o2t = ds4_gpu_tensor_alloc((uint64_t)2u * OUT * sizeof(float));
    ds4_gpu_tensor *m2t = ds4_gpu_tensor_alloc((uint64_t)2u * K * MID * sizeof(float));
    int32_t s2h[12]; float w2h[12];
    for (uint32_t k = 0; k < K; k++) { s2h[k] = s2h[K + k] = (int32_t)k; w2h[k] = w2h[K + k] = wh[k]; }
    require_ok(x2 && s2 && w2 && o2t && m2t, "v41 t2 alloc");
    require_ok(ds4_gpu_tensor_write(x2, 0, xh, (uint64_t)IN * sizeof(float)) &&
               ds4_gpu_tensor_write(x2, (uint64_t)IN * sizeof(float), xh, (uint64_t)IN * sizeof(float)) &&
               ds4_gpu_tensor_write(s2, 0, s2h, sizeof(s2h)) &&
               ds4_gpu_tensor_write(w2, 0, w2h, sizeof(w2h)), "v41 t2 write");
    fill_nan_tensor(o2t, 2u * OUT);
    require_ok(ds4_gpu_begin_commands() &&
               ds4_gpu_core_moe_tiled_tensor(o2t, m2t, map, map_sz, g_off, u_off, d_off,
                                             16u, 16u, 10u, IN, MID, OUT, s2, w2, NE, K, 7.0f, 0u, x2, 2u,
                                             DS4_GPU_MOE_SUM_F32) &&
               ds4_gpu_end_commands(), "v41 t2 tiled");
    float *o2 = malloc((size_t)2u * OUT * sizeof(float));
    require_ok(o2 && ds4_gpu_tensor_read(o2t, 0, o2, (uint64_t)2u * OUT * sizeof(float)), "v41 o2");
    check_close_f32("v41 routed_one vs tiled row0", o2, o1, OUT, 1e-4f);
    check_close_f32("v41 routed_one vs tiled row1", o2 + OUT, o1, OUT, 1e-4f);
    free(o1); free(o2);
    ds4_gpu_tensor_free(x2); ds4_gpu_tensor_free(s2); ds4_gpu_tensor_free(w2);
    ds4_gpu_tensor_free(o2t); ds4_gpu_tensor_free(m2t);

    
    const double peak = peak_bw_gbs();
    const int reps = 24;
    const double tw_v41 = now_sec();
    do {
        require_ok(ds4_gpu_begin_commands(), "v41 warm b");
        for (int i = 0; i < 8; i++)
            require_ok(ds4_gpu_routed_moe_one_tensor(out, gate, up, mid, exps, map, map_sz,
                                                     g_off, u_off, d_off, 16u, 10u,
                                                     g_exp, g_row, d_exp, d_row,
                                                     IN, MID, OUT, sel_r[i], wts, NE, K, 7.0f, x, NULL, 0u, true), "v41w");
        require_ok(ds4_gpu_end_commands(), "v41 warm e");
    } while ((now_sec() - tw_v41) < 0.04);
    double t0 = now_sec();
    require_ok(ds4_gpu_begin_commands(), "v41 bench b");
    for (int i = 0; i < reps; i++) {
        require_ok(ds4_gpu_routed_moe_one_tensor(out, gate, up, mid, exps, map, map_sz,
                                                 g_off, u_off, d_off, 16u, 10u,
                                                 g_exp, g_row, d_exp, d_row,
                                                 IN, MID, OUT, sel_r[i & 7], wts, NE, K, 7.0f, x, NULL, 0u, true), "v41b");
    }
    require_ok(ds4_gpu_end_commands(), "v41 bench e");
    double us = (now_sec() - t0) * 1e6 / reps;
    double bytes = (double)K * (2.0 * (double)g_exp + (double)d_exp);
    double bw = (bytes / 1e9) / (us * 1e-6);
    printf("PASS dsv41_iq2_q2k(T=1,nb=9): mid+down=%.1fus (%.1f GB/s, %.1f%%)\n", us, bw, 100.0 * bw / peak);

    for (int b = 0; b < 8; b++) ds4_gpu_tensor_free(sel_r[b]);
    ds4_gpu_tensor_free(x); ds4_gpu_tensor_free(out); ds4_gpu_tensor_free(gate);
    ds4_gpu_tensor_free(up); ds4_gpu_tensor_free(mid); ds4_gpu_tensor_free(exps); ds4_gpu_tensor_free(wts);
    free(xh);
    defer_model_unmap(map, map_sz);
}

static void test_q6k_dense_toks(void) {
    const uint32_t IN = 8192u, OUT = 8192u, NBUF = 4u;
    const uint64_t mat_b = (uint64_t)OUT * (IN / 256u) * 210u; 
    const uint64_t stride = (mat_b + 4095u) & ~4095ull;
    const uint64_t map_sz = (stride * NBUF + 65535u) & ~65535ull;
    uint8_t *map = mmap(NULL, map_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    require_ok(map != MAP_FAILED, "q6k mmap");
    for (uint32_t b = 0; b < NBUF; b++) fill_q6k(map + b * stride, (uint64_t)OUT * (IN / 256u));
    require_ok(ds4_gpu_set_model_map(map, map_sz), "q6k map");

    const uint32_t TMAX = 6u;
    float *xh = malloc((size_t)TMAX * IN * sizeof(float));
    for (uint32_t i = 0; i < TMAX * IN; i++) xh[i] = rng_f32(0.5f);
    ds4_gpu_tensor *x = ds4_gpu_tensor_alloc((uint64_t)TMAX * IN * sizeof(float));
    ds4_gpu_tensor *o1 = ds4_gpu_tensor_alloc((uint64_t)TMAX * OUT * sizeof(float));
    ds4_gpu_tensor *ot = ds4_gpu_tensor_alloc((uint64_t)TMAX * OUT * sizeof(float));
    require_ok(x && o1 && ot && ds4_gpu_tensor_write(x, 0, xh, (uint64_t)TMAX * IN * sizeof(float)), "q6k x");

    
    require_ok(ds4_gpu_begin_commands(), "q6 ref b");
    for (uint32_t t = 0; t < TMAX; t++) {
        ds4_gpu_tensor *xv = ds4_gpu_tensor_view(x, (uint64_t)t * IN * 4u, (uint64_t)IN * 4u);
        ds4_gpu_tensor *ov = ds4_gpu_tensor_view(o1, (uint64_t)t * OUT * 4u, (uint64_t)OUT * 4u);
        require_ok(xv && ov && ds4_gpu_matmul_q6_K_batch_rows_tensor(ov, map, map_sz, 0u, IN, OUT, xv, 1u, false), "q6r");
        ds4_gpu_tensor_free(xv); ds4_gpu_tensor_free(ov);
    }
    require_ok(ds4_gpu_end_commands(), "q6 ref e");
    float *ref = malloc((size_t)TMAX * OUT * sizeof(float));
    float *got = malloc((size_t)TMAX * OUT * sizeof(float));
    require_ok(ref && got && ds4_gpu_tensor_read(o1, 0, ref, (uint64_t)TMAX * OUT * 4u), "q6 read ref");

    const double peak = peak_bw_gbs();
    const double tw_q6 = now_sec();
    do {
        require_ok(ds4_gpu_begin_commands(), "q6 warm b");
        for (uint32_t b = 0; b < NBUF; b++)
            require_ok(ds4_gpu_matmul_q6_K_batch_rows_tensor(ot, map, map_sz, (uint64_t)b * stride, IN, OUT, x, 1u, false), "q6w");
        require_ok(ds4_gpu_end_commands(), "q6 warm e");
    } while ((now_sec() - tw_q6) < 0.04);
    const uint32_t ts[] = {1u, 3u, 4u, 5u, 6u};
    printf("PASS q6k_dense(8192x8192):");
    for (size_t ti = 0; ti < sizeof(ts) / sizeof(ts[0]); ti++) {
        const uint32_t T = ts[ti];
        fill_nan_tensor(ot, (uint64_t)T * OUT);
        require_ok(ds4_gpu_begin_commands() &&
                   ds4_gpu_matmul_q6_K_batch_rows_tensor(ot, map, map_sz, 0u, IN, OUT, x, T, false) &&
                   ds4_gpu_end_commands(), "q6 parity");
        require_ok(ds4_gpu_tensor_read(ot, 0, got, (uint64_t)T * OUT * 4u), "q6 read got");
        check_close_f32("q6k_dense", got, ref, (uint64_t)T * OUT, 1e-4f);

        const int reps = 20;
        const double t0 = now_sec();
        require_ok(ds4_gpu_begin_commands(), "q6 bench b");
        for (int i = 0; i < reps; i++) {
            require_ok(ds4_gpu_matmul_q6_K_batch_rows_tensor(ot, map, map_sz, (uint64_t)(i & 3) * stride,
                                                             IN, OUT, x, T, false), "q6b");
        }
        require_ok(ds4_gpu_end_commands(), "q6 bench e");
        const double us = (now_sec() - t0) * 1e6 / reps;
        const double bw = ((double)mat_b / 1e9) / (us * 1e-6);
        printf(" T%u=%.1fus(%.0fGB/s,%.0f%%)", T, us, bw, 100.0 * bw / peak);
    }
    printf("\n");

    free(ref); free(got); free(xh);
    ds4_gpu_tensor_free(x); ds4_gpu_tensor_free(o1); ds4_gpu_tensor_free(ot);
    defer_model_unmap(map, map_sz);
}

static void test_gqa_attention_long_kv(void) {
    const uint32_t MAX_KV = 65536u, MAX_HKV = 2u, D = 256u, MAX_H = 24u, T = 4u;
    const uint64_t kv_el = (uint64_t)(MAX_KV + T) * MAX_HKV * D;
    uint16_t *kh = malloc(kv_el * sizeof(uint16_t));
    uint16_t *vh = malloc(kv_el * sizeof(uint16_t));
    float *qh = malloc((size_t)T * MAX_H * D * sizeof(float));
    float *gh = malloc((size_t)T * MAX_H * D * sizeof(float));
    require_ok(kh && vh && qh && gh, "gqa host");
    for (uint64_t i = 0; i < kv_el; i++) {
        kh[i] = f32_to_f16(rng_f32(0.25f));
        vh[i] = f32_to_f16(rng_f32(0.25f));
    }
    for (uint32_t i = 0; i < T * MAX_H * D; i++) {
        qh[i] = rng_f32(0.25f);
        gh[i] = rng_f32(1.0f);
    }

    ds4_gpu_tensor *k_t = ds4_gpu_tensor_alloc(kv_el * sizeof(uint16_t));
    ds4_gpu_tensor *v_t = ds4_gpu_tensor_alloc(kv_el * sizeof(uint16_t));
    ds4_gpu_tensor *q_t = ds4_gpu_tensor_alloc((uint64_t)T * MAX_H * D * sizeof(float));
    ds4_gpu_tensor *g_t = ds4_gpu_tensor_alloc((uint64_t)T * MAX_H * D * sizeof(float));
    ds4_gpu_tensor *o_ref = ds4_gpu_tensor_alloc((uint64_t)T * MAX_H * D * sizeof(float));
    ds4_gpu_tensor *o_got = ds4_gpu_tensor_alloc((uint64_t)T * MAX_H * D * sizeof(float));
    ds4_gpu_tensor *part = ds4_gpu_tensor_alloc(ds4_gpu_core_gqa_attn_part_floats(T, MAX_H, D) * sizeof(float));
    require_ok(k_t && v_t && q_t && g_t && o_ref && o_got && part, "gqa gpu");
    require_ok(ds4_gpu_tensor_write(k_t, 0, kh, kv_el * 2u) &&
               ds4_gpu_tensor_write(v_t, 0, vh, kv_el * 2u) &&
               ds4_gpu_tensor_write(q_t, 0, qh, (uint64_t)T * MAX_H * D * 4u) &&
               ds4_gpu_tensor_write(g_t, 0, gh, (uint64_t)T * MAX_H * D * 4u), "gqa write");

    const struct { const char *name; uint32_t H, Hkv, pos; } cfg[] = {
        {"m5_2k",   16u, 1u,  2048u},
        {"m5_32k",  16u, 1u, 32768u},
        {"q38_2k",  24u, 2u,  2048u},
        {"q38_32k", 24u, 2u, 32768u},
        {"q38_64k", 24u, 2u, 65532u},
    };
    const float scale = 1.0f / sqrtf((float)D);
    const double peak = peak_bw_gbs();
    float *r = malloc((size_t)T * MAX_H * D * sizeof(float));
    float *g = malloc((size_t)T * MAX_H * D * sizeof(float));
    require_ok(r && g, "gqa cmp");

    for (size_t ci = 0; ci < sizeof(cfg) / sizeof(cfg[0]); ci++) {
        const uint32_t H = cfg[ci].H, Hkv = cfg[ci].Hkv, pos = cfg[ci].pos;
        
        fill_nan_tensor(o_got, (uint64_t)T * H * D);
        require_ok(ds4_gpu_begin_commands() &&
                   ds4_gpu_core_gqa_attn_tensor(o_ref, q_t, g_t, k_t, v_t, NULL, NULL, NULL,
                                                T, H, Hkv, D, pos, false, 0u, scale, 0u, 0u) &&
                   ds4_gpu_core_gqa_attn_tensor(o_got, q_t, g_t, k_t, v_t, NULL, NULL, part,
                                                T, H, Hkv, D, pos, false, 0u, scale, 0u, 0u) &&
                   ds4_gpu_end_commands(), "gqa parity");
        require_ok(ds4_gpu_tensor_read(o_ref, 0, r, (uint64_t)T * H * D * 4u) &&
                   ds4_gpu_tensor_read(o_got, 0, g, (uint64_t)T * H * D * 4u), "gqa read");
        check_close_f32(cfg[ci].name, g, r, (uint64_t)T * H * D, 5e-4f);

        
        require_ok(ds4_gpu_begin_commands() &&
                   ds4_gpu_core_gqa_attn_tensor(o_got, q_t, g_t, k_t, v_t, NULL, NULL, part,
                                                1u, H, Hkv, D, pos, false, 0u, scale, 0u, 0u) &&
                   ds4_gpu_end_commands(), "gqa1 prime");
        const int reps = pos >= 32768u ? 10 : 30;
        const double tw0 = now_sec();
        do {
            require_ok(ds4_gpu_begin_commands(), "gqa1 w b");
            for (int i = 0; i < 4; i++)
                require_ok(ds4_gpu_core_gqa_attn_tensor(o_got, q_t, g_t, k_t, v_t, NULL, NULL, part,
                                                        1u, H, Hkv, D, pos, false, 0u, scale, 0u, 0u), "gqa1 w");
            require_ok(ds4_gpu_end_commands(), "gqa1 w e");
        } while ((now_sec() - tw0) < 0.04);
        double t0 = now_sec();
        require_ok(ds4_gpu_begin_commands(), "gqa1 b");
        for (int i = 0; i < reps; i++)
            require_ok(ds4_gpu_core_gqa_attn_tensor(o_got, q_t, g_t, k_t, v_t, NULL, NULL, part,
                                                    1u, H, Hkv, D, pos, false, 0u, scale, 0u, 0u), "gqa1");
        require_ok(ds4_gpu_end_commands(), "gqa1 e");
        const double us1 = (now_sec() - t0) * 1e6 / reps;
        const double kv_bytes = (double)(pos + 1u) * Hkv * D * 4.0; 
        const double bw1 = (kv_bytes / 1e9) / (us1 * 1e-6);

        const double tw4 = now_sec();
        do {
            require_ok(ds4_gpu_begin_commands(), "gqa4 w b");
            for (int i = 0; i < 4; i++)
                require_ok(ds4_gpu_core_gqa_attn_tensor(o_got, q_t, g_t, k_t, v_t, NULL, NULL, part,
                                                        T, H, Hkv, D, pos, false, 0u, scale, 0u, 0u), "gqa4 w");
            require_ok(ds4_gpu_end_commands(), "gqa4 w e");
        } while ((now_sec() - tw4) < 0.04);
        t0 = now_sec();
        require_ok(ds4_gpu_begin_commands(), "gqa4 b");
        for (int i = 0; i < reps; i++)
            require_ok(ds4_gpu_core_gqa_attn_tensor(o_got, q_t, g_t, k_t, v_t, NULL, NULL, part,
                                                    T, H, Hkv, D, pos, false, 0u, scale, 0u, 0u), "gqa4");
        require_ok(ds4_gpu_end_commands(), "gqa4 e");
        const double us4 = (now_sec() - t0) * 1e6 / reps;

        printf("PASS gqa_%s: T1=%.1fus (%.1f GB/s, %.1f%%) | T4=%.1fus (%.1f GB/s, %.1f%%)\n",
               cfg[ci].name, us1, bw1, 100.0 * bw1 / peak, us4, (kv_bytes / 1e9) / (us4 * 1e-6),
               100.0 * ((kv_bytes / 1e9) / (us4 * 1e-6)) / peak);
    }

    free(r); free(g); free(kh); free(vh); free(qh); free(gh);
    ds4_gpu_tensor_free(k_t); ds4_gpu_tensor_free(v_t); ds4_gpu_tensor_free(q_t);
    ds4_gpu_tensor_free(g_t); ds4_gpu_tensor_free(o_ref); ds4_gpu_tensor_free(o_got);
    ds4_gpu_tensor_free(part);
}

static void fill_q8_0(uint8_t *p, uint64_t nblocks) {
    for (uint64_t b = 0; b < nblocks; b++, p += 34u) {
        const uint16_t d = f32_to_f16(0.002f * (1.0f + 0.4f * rng_f32(1.0f)));
        memcpy(p, &d, 2);
        for (int i = 2; i < 34; i++) p[i] = (uint8_t)((int8_t)((int)(rng_u32() % 31u) - 15));
    }
}

static uint64_t align_up_u64(uint64_t v, uint64_t a) {
    return (v + a - 1u) / a * a;
}

static void test_nax_prefill_roofline(void) {
    const uint32_t M = 4096u, K = 4096u, N = 4096u;
    const uint64_t f16_bytes = (uint64_t)N * K * sizeof(uint16_t);
    const uint64_t q8_bytes  = (uint64_t)N * (K / 32u) * 34ull;
    const uint64_t q4k_bytes = (uint64_t)N * (K / 256u) * 144ull;
    const uint64_t q6k_bytes = (uint64_t)N * (K / 256u) * 210ull;
    const uint64_t mxf_bytes = (uint64_t)N * (K / 32u) * 17ull;
    const uint64_t page = (uint64_t)getpagesize();
    const uint64_t off_q8  = align_up_u64(f16_bytes, page);
    const uint64_t off_q4k = align_up_u64(off_q8 + q8_bytes, page);
    const uint64_t off_q6k = align_up_u64(off_q4k + q4k_bytes, page);
    const uint64_t off_mxf = align_up_u64(off_q6k + q6k_bytes, page);
    const uint64_t map_sz  = align_up_u64(off_mxf + mxf_bytes, page);
    uint8_t *map = mmap(NULL, map_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    require_ok(map != MAP_FAILED, "nax mmap");

    uint16_t *wf16 = (uint16_t *)map;
    for (uint64_t i = 0; i < (uint64_t)N * K; i++) wf16[i] = f32_to_f16(0.01f * (float)((int)(i % 15u) - 7));
    fill_q8_0(map + off_q8, (uint64_t)N * (K / 32u));
    fill_q4k(map + off_q4k, (uint64_t)N * (K / 256u));
    fill_q6k(map + off_q6k, (uint64_t)N * (K / 256u));
    fill_mxfp4(map + off_mxf, (uint64_t)N * (K / 32u));
    require_ok(ds4_gpu_set_model_map(map, map_sz), "nax map");

    float *xh = malloc((size_t)M * K * sizeof(float));
    require_ok(xh != NULL, "nax xh");
    for (uint64_t i = 0; i < (uint64_t)M * K; i++) xh[i] = 0.01f * (float)((int)(i % 17u) - 8);
    ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc((uint64_t)M * K * sizeof(float));
    ds4_gpu_tensor *ot = ds4_gpu_tensor_alloc((uint64_t)M * N * sizeof(float));
    require_ok(xt && ot && ds4_gpu_tensor_write(xt, 0, xh, (uint64_t)M * K * sizeof(float)), "nax write");

    const double flops = 2.0 * (double)M * (double)K * (double)N;
    const int reps = 8;
    double best_f16_tf = 0.0;
    const char *modes[] = {"staged", "tile", "rhs"};
    printf("PASS nax_fp16_peak(%ux%ux%u):", M, K, N);
    for (size_t mi = 0; mi < 3; mi++) {
        setenv("DS4_CORE_MM_KERNEL", modes[mi], 1);
        require_ok(ds4_gpu_begin_commands() &&
                   ds4_gpu_matmul_f16_tensor(ot, map, map_sz, 0u, K, N, xt, M) &&
                   ds4_gpu_end_commands(), "nax f16 warm");
        const double t0 = now_sec();
        require_ok(ds4_gpu_begin_commands(), "nax f16 b");
        for (int i = 0; i < reps; i++)
            require_ok(ds4_gpu_matmul_f16_tensor(ot, map, map_sz, 0u, K, N, xt, M), "nax f16");
        require_ok(ds4_gpu_end_commands(), "nax f16 e");
        const double ms = (now_sec() - t0) * 1e3 / reps;
        const double tf = flops / (ms * 1e-3) / 1e12;
        if (tf > best_f16_tf) best_f16_tf = tf;
        printf(" %s=%.2fms(%.1fTF)", modes[mi], ms, tf);
    }
    unsetenv("DS4_CORE_MM_KERNEL");
    printf(" | peak=%.1fTF\n", best_f16_tf);

    const struct { uint32_t bm, bn, nsg; bool f16; const char *tag; } dcfg[] = {
        {64u,  64u,  4u, false, "64x64_f32"},
        {64u,  128u, 4u, false, "64x128_f32"},
        {128u, 64u,  4u, false, "128x64_f32"},
        {128u, 128u, 8u, false, "128x128_f32"},
        {64u,  128u, 4u, true,  "64x128_f16"},
        {128u, 128u, 8u, true,  "128x128_f16"},
    };
    uint16_t *xh16 = malloc((size_t)M * K * sizeof(uint16_t));
    require_ok(xh16 != NULL, "nax xh16");
    for (uint64_t i = 0; i < (uint64_t)M * K; i++) xh16[i] = f32_to_f16(xh[i]);
    ds4_gpu_tensor *at16 = ds4_gpu_tensor_alloc(f16_bytes);
    ds4_gpu_tensor *bt16 = ds4_gpu_tensor_alloc((uint64_t)M * K * sizeof(uint16_t));
    require_ok(at16 && bt16 &&
               ds4_gpu_tensor_write(at16, 0, wf16, f16_bytes) &&
               ds4_gpu_tensor_write(bt16, 0, xh16, (uint64_t)M * K * sizeof(uint16_t)), "nax direct write");
    double direct_peak_f32 = 0.0, direct_peak_f16 = 0.0;
    printf("PASS nax_raw_fp16_peak(%ux%ux%u):", M, K, N);
    for (size_t di = 0; di < sizeof(dcfg) / sizeof(dcfg[0]); di++) {
        if (!ds4_gpu_matmul_f16_direct_nax_tensor(ot, at16, bt16, M, K, N,
                                                  dcfg[di].bm, dcfg[di].bn, dcfg[di].nsg, dcfg[di].f16)) {
            printf(" %s=skip", dcfg[di].tag);
            continue;
        }
        const double t0 = now_sec();
        require_ok(ds4_gpu_begin_commands(), "nax dir b");
        for (int i = 0; i < reps; i++)
            require_ok(ds4_gpu_matmul_f16_direct_nax_tensor(ot, at16, bt16, M, K, N,
                                                            dcfg[di].bm, dcfg[di].bn, dcfg[di].nsg, dcfg[di].f16),
                       "nax dir");
        require_ok(ds4_gpu_end_commands(), "nax dir e");
        const double ms = (now_sec() - t0) * 1e3 / reps;
        const double tf = flops / (ms * 1e-3) / 1e12;
        if (!dcfg[di].f16 && tf > direct_peak_f32) direct_peak_f32 = tf;
        if (dcfg[di].f16 && tf > direct_peak_f16) direct_peak_f16 = tf;
        printf(" %s=%.2fms(%.1fTF)", dcfg[di].tag, ms, tf);
    }
    printf(" | raw_f32=%.1fTF raw_f16=%.1fTF\n", direct_peak_f32, direct_peak_f16);
    ds4_gpu_tensor_free(at16); ds4_gpu_tensor_free(bt16); free(xh16);

    const struct { const char *name; uint64_t off; uint32_t type; } qcfg[] = {
        {"q8_0",  off_q8,  8u},
        {"q4_K",  off_q4k, 12u},
        {"q6_K",  off_q6k, 14u},
        {"mxfp4", off_mxf, 39u},
    };
    printf("PASS nax_quant_prefill(%ux%ux%u):", M, K, N);
    for (size_t qi = 0; qi < sizeof(qcfg) / sizeof(qcfg[0]); qi++) {
        ds4_gpu_core_mm_same_input(1);
        require_ok(ds4_gpu_begin_commands() &&
                   ds4_gpu_matmul_quant_tensor(ot, map, map_sz, qcfg[qi].off, qcfg[qi].type, K, N, xt, M) &&
                   ds4_gpu_end_commands(), "nax q warm");
        const double t0 = now_sec();
        require_ok(ds4_gpu_begin_commands(), "nax q b");
        for (int i = 0; i < reps; i++)
            require_ok(ds4_gpu_matmul_quant_tensor(ot, map, map_sz, qcfg[qi].off, qcfg[qi].type, K, N, xt, M), "nax q");
        require_ok(ds4_gpu_end_commands(), "nax q e");
        ds4_gpu_core_mm_same_input(0);
        const double ms = (now_sec() - t0) * 1e3 / reps;
        const double tf = flops / (ms * 1e-3) / 1e12;
        const double ref_tf = direct_peak_f32 > best_f16_tf ? direct_peak_f32 : best_f16_tf;
        printf(" %s=%.2fms(%.1fTF,%.0f%%)", qcfg[qi].name, ms, tf, ref_tf > 0 ? 100.0 * tf / ref_tf : 0.0);
    }
    printf("\n");
    const uint32_t ms_sweep[] = { 512u, 1024u, 2048u };
    for (size_t si = 0; si < 3; si++) {
        const uint32_t ms_m = ms_sweep[si];
        const double fl_s = 2.0 * (double)ms_m * (double)K * (double)N;
        printf("PASS nax_q4k_m%u:", ms_m);
        for (int up = 0; up < 2; up++) {
            if (up == 0) setenv("DS4_CORE_MM_NO_UNPACK", "1", 1);
            else         unsetenv("DS4_CORE_MM_NO_UNPACK");
            ds4_gpu_core_mm_same_input(1);
            require_ok(ds4_gpu_begin_commands() &&
                       ds4_gpu_matmul_quant_tensor(ot, map, map_sz, off_q4k, 12u, K, N, xt, ms_m) &&
                       ds4_gpu_end_commands(), "nax sw w");
            const double t0 = now_sec();
            require_ok(ds4_gpu_begin_commands(), "nax sw b");
            for (int i = 0; i < reps; i++)
                require_ok(ds4_gpu_matmul_quant_tensor(ot, map, map_sz, off_q4k, 12u, K, N, xt, ms_m), "nax sw");
            require_ok(ds4_gpu_end_commands(), "nax sw e");
            ds4_gpu_core_mm_same_input(0);
            const double ms = (now_sec() - t0) * 1e3 / reps;
            const double tf = fl_s / (ms * 1e-3) / 1e12;
            printf(" %s=%.2fms(%.1fTF)", up == 0 ? "staged" : "unpack", ms, tf);
        }
        printf("\n");
    }
    unsetenv("DS4_CORE_MM_NO_UNPACK");

    free(xh);
    ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(ot);
    defer_model_unmap(map, map_sz);
}

static void test_q8_0_dense_decode(void) {
    const struct { const char *name; uint32_t in_d, out_d; } shapes[] = {
        {"2048x8192", 2048u, 8192u},
        {"4096x4096", 4096u, 4096u},
        {"4096x8192", 4096u, 8192u},
        {"8192x4096", 8192u, 4096u},
    };
    const uint32_t NBUF = 12u, TMAX = 4u;
    const uint64_t max_mat = 8192ull * (4096u / 32u) * 34ull;
    const uint64_t stride = align_up_u64(max_mat, (uint64_t)getpagesize());
    const uint64_t map_sz = align_up_u64(stride * NBUF, 65536ull);
    uint8_t *map = mmap(NULL, map_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    require_ok(map != MAP_FAILED, "q8 mmap");
    for (uint32_t b = 0; b < NBUF; b++) fill_q8_0(map + b * stride, 8192ull * (4096u / 32u));
    require_ok(ds4_gpu_set_model_map(map, map_sz), "q8 map");

    float *xh = malloc((size_t)TMAX * 8192u * sizeof(float));
    require_ok(xh != NULL, "q8 xh");
    for (uint32_t i = 0; i < TMAX * 8192u; i++) xh[i] = rng_f32(0.5f);
    ds4_gpu_tensor *x = ds4_gpu_tensor_alloc((uint64_t)TMAX * 8192u * sizeof(float));
    ds4_gpu_tensor *o1 = ds4_gpu_tensor_alloc((uint64_t)TMAX * 8192u * sizeof(float));
    ds4_gpu_tensor *ot = ds4_gpu_tensor_alloc((uint64_t)TMAX * 8192u * sizeof(float));
    require_ok(x && o1 && ot && ds4_gpu_tensor_write(x, 0, xh, (uint64_t)TMAX * 8192u * sizeof(float)), "q8 x");
    float *ref = malloc((size_t)TMAX * 8192u * sizeof(float));
    float *got = malloc((size_t)TMAX * 8192u * sizeof(float));
    require_ok(ref && got, "q8 cmp");
    const double peak = peak_bw_gbs();

    for (size_t si = 0; si < sizeof(shapes) / sizeof(shapes[0]); si++) {
        const uint32_t IN = shapes[si].in_d, OUT = shapes[si].out_d;
        const uint64_t bytes = (uint64_t)OUT * (IN / 32u) * 34ull;
        require_ok(ds4_gpu_begin_commands(), "q8 ref b");
        for (uint32_t t = 0; t < TMAX; t++) {
            ds4_gpu_tensor *xv = ds4_gpu_tensor_view(x, (uint64_t)t * IN * 4u, (uint64_t)IN * 4u);
            ds4_gpu_tensor *ov = ds4_gpu_tensor_view(o1, (uint64_t)t * OUT * 4u, (uint64_t)OUT * 4u);
            require_ok(xv && ov && ds4_gpu_matmul_q8_0_tensor(ov, map, map_sz, 0u, IN, OUT, xv, 1u), "q8 ref");
            ds4_gpu_tensor_free(xv); ds4_gpu_tensor_free(ov);
        }
        require_ok(ds4_gpu_end_commands(), "q8 ref e");
        require_ok(ds4_gpu_tensor_read(o1, 0, ref, (uint64_t)TMAX * OUT * 4u), "q8 rref");

        fill_nan_tensor(ot, (uint64_t)TMAX * OUT);
        require_ok(ds4_gpu_begin_commands() &&
                   ds4_gpu_matmul_rows_exact_tensor(ot, map, map_sz, 0u, 8u, IN, OUT, x, TMAX, false) &&
                   ds4_gpu_end_commands(), "q8 t4 parity");
        require_ok(ds4_gpu_tensor_read(ot, 0, got, (uint64_t)TMAX * OUT * 4u), "q8 rgot");
        check_close_f32("q8_0 dense T4 vs T1", got, ref, (uint64_t)TMAX * OUT, 1e-5f);

        const int reps = 36;
        const double tw = now_sec();
        do {
            require_ok(ds4_gpu_begin_commands(), "q8 w b");
            for (uint32_t b = 0; b < NBUF; b++)
                require_ok(ds4_gpu_matmul_q8_0_tensor(ot, map, map_sz, b * stride, IN, OUT, x, 1u), "q8 w");
            require_ok(ds4_gpu_end_commands(), "q8 w e");
        } while ((now_sec() - tw) < 0.04);

        double t0 = now_sec();
        require_ok(ds4_gpu_begin_commands(), "q8 b1");
        for (int i = 0; i < reps; i++)
            require_ok(ds4_gpu_matmul_q8_0_tensor(ot, map, map_sz, (uint64_t)(i % (int)NBUF) * stride, IN, OUT, x, 1u), "q8 1");
        require_ok(ds4_gpu_end_commands(), "q8 e1");
        const double us1 = (now_sec() - t0) * 1e6 / reps;
        const double bw1 = ((double)bytes / 1e9) / (us1 * 1e-6);

        t0 = now_sec();
        require_ok(ds4_gpu_begin_commands(), "q8 b4");
        for (int i = 0; i < reps; i++)
            require_ok(ds4_gpu_matmul_rows_exact_tensor(ot, map, map_sz, (uint64_t)(i % (int)NBUF) * stride,
                                                        8u, IN, OUT, x, TMAX, false), "q8 4");
        require_ok(ds4_gpu_end_commands(), "q8 e4");
        const double us4 = (now_sec() - t0) * 1e6 / reps;
        const double bw4 = ((double)bytes / 1e9) / (us4 * 1e-6);
        printf("PASS q8_0_dense(%s): T1=%.1fus (%.1f GB/s, %.1f%%) | T4=%.1fus (%.1f GB/s, %.1f%%)\n",
               shapes[si].name, us1, bw1, 100.0 * bw1 / peak, us4, bw4, 100.0 * bw4 / peak);
    }

    free(ref); free(got); free(xh);
    ds4_gpu_tensor_free(x); ds4_gpu_tensor_free(o1); ds4_gpu_tensor_free(ot);
    defer_model_unmap(map, map_sz);
}

static void test_hy4_grouped_nb6_exact(void) {
    const uint32_t NE = 64u, K = 8u, D = 1536u, T = 6u;
    const uint64_t row_b = (D / 256u) * 144ull, exp_b = row_b * D, tot = (uint64_t)NE * exp_b;
    const uint64_t map_sz = align_up_u64(tot * 3u, 65536ull);
    uint8_t *map = mmap(NULL, map_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    require_ok(map != MAP_FAILED, "hy4g mmap");
    const uint64_t g_off = 0u, u_off = tot, d_off = tot * 2u;
    fill_q4k(map + g_off, (uint64_t)NE * D * (D / 256u));
    fill_q4k(map + u_off, (uint64_t)NE * D * (D / 256u));
    fill_q4k(map + d_off, (uint64_t)NE * D * (D / 256u));
    require_ok(ds4_gpu_set_model_map(map, map_sz), "hy4g map");

    float *xh = malloc((size_t)T * D * sizeof(float));
    int32_t sel_h[6 * 8];
    float wts_h[6 * 8];
    require_ok(xh != NULL, "hy4g xh");
    for (uint32_t i = 0; i < T * D; i++) xh[i] = rng_f32(0.5f);
    make_selected(sel_h, wts_h, T, K, 0u, 20u, NULL);

    const uint64_t compact_rb = ds4_moe_exact_compact_row_bytes(D);
    ds4_gpu_tensor *x = ds4_gpu_tensor_alloc((uint64_t)T * D * sizeof(float));
    ds4_gpu_tensor *sel = ds4_gpu_tensor_alloc((uint64_t)T * K * sizeof(int32_t));
    ds4_gpu_tensor *wts = ds4_gpu_tensor_alloc((uint64_t)T * K * sizeof(float));
    ds4_gpu_tensor *mid = ds4_gpu_tensor_alloc((uint64_t)T * K * D * sizeof(float));
    ds4_gpu_tensor *p_ref = ds4_gpu_tensor_alloc((uint64_t)T * compact_rb);
    ds4_gpu_tensor *p_got = ds4_gpu_tensor_alloc((uint64_t)T * compact_rb);
    require_ok(x && sel && wts && mid && p_ref && p_got, "hy4g alloc");
    require_ok(ds4_gpu_tensor_write(x, 0, xh, (uint64_t)T * D * sizeof(float)) &&
               ds4_gpu_tensor_write(sel, 0, sel_h, sizeof(sel_h)) &&
               ds4_gpu_tensor_write(wts, 0, wts_h, sizeof(wts_h)), "hy4g write");

    require_ok(ds4_gpu_begin_commands(), "hy4g ref b");
    for (uint32_t t = 0; t < T; t++) {
        ds4_gpu_tensor *xv = ds4_gpu_tensor_view(x, (uint64_t)t * D * 4u, (uint64_t)D * 4u);
        ds4_gpu_tensor *sv = ds4_gpu_tensor_view(sel, (uint64_t)t * K * 4u, (uint64_t)K * 4u);
        ds4_gpu_tensor *wv = ds4_gpu_tensor_view(wts, (uint64_t)t * K * 4u, (uint64_t)K * 4u);
        ds4_gpu_tensor *pv = ds4_gpu_tensor_view(p_ref, (uint64_t)t * compact_rb, compact_rb);
        require_ok(xv && sv && wv && pv &&
                   ds4_gpu_core_moe_pair_batch_tensor(pv, mid, map, map_sz, g_off, u_off, d_off,
                                                      12u, 12u, 12u, exp_b, row_b, exp_b, row_b, exp_b, row_b,
                                                      D, D, D, sv, wv, NE, K, 7.0f, 0u, xv, 1u, K * D, false,
                                                      DS4_GPU_MOE_SUM_COMPACT), "hy4g t1");
        ds4_gpu_tensor_free(xv); ds4_gpu_tensor_free(sv); ds4_gpu_tensor_free(wv); ds4_gpu_tensor_free(pv);
    }
    require_ok(ds4_gpu_end_commands(), "hy4g ref e");

    require_ok(ds4_gpu_begin_commands() &&
               ds4_gpu_core_moe_pair_batch_tensor(p_got, mid, map, map_sz, g_off, u_off, d_off,
                                                  12u, 12u, 12u, exp_b, row_b, exp_b, row_b, exp_b, row_b,
                                                  D, D, D, sel, wts, NE, K, 7.0f, 0u, x, T, K * D, false,
                                                  DS4_GPU_MOE_SUM_COMPACT) &&
               ds4_gpu_end_commands(), "hy4g grouped");

    uint8_t *r64 = malloc((size_t)T * compact_rb);
    uint8_t *g64 = malloc((size_t)T * compact_rb);
    require_ok(r64 && g64 &&
               ds4_gpu_tensor_read(p_ref, 0, r64, (uint64_t)T * compact_rb) &&
               ds4_gpu_tensor_read(p_got, 0, g64, (uint64_t)T * compact_rb), "hy4g read");
    if (memcmp(r64, g64, (size_t)T * compact_rb) != 0) {
        for (size_t i = 0; i < (size_t)T * compact_rb; i++) {
            if (r64[i] != g64[i]) {
                fprintf(stderr, "FAIL hy4_grouped_nb6_exact at byte %zu: got=%u ref=%u\n",
                        i, (unsigned)g64[i], (unsigned)r64[i]);
                exit(1);
            }
        }
    }
    printf("PASS hy4_grouped_nb6_exact: T=6 grouped Q4_K (nb=6) 0-ULP bit-exact vs T=1\n");
    free(r64); free(g64); free(xh);
    ds4_gpu_tensor_free(x); ds4_gpu_tensor_free(sel); ds4_gpu_tensor_free(wts);
    ds4_gpu_tensor_free(mid); ds4_gpu_tensor_free(p_ref); ds4_gpu_tensor_free(p_got);
    defer_model_unmap(map, map_sz);
}

static void test_dram_bw_probe(void) {
    const double peak = peak_bw_gbs();
    const uint64_t copy_bytes = 256ull * 1024ull * 1024ull;
    ds4_gpu_tensor *a = ds4_gpu_tensor_alloc(copy_bytes);
    ds4_gpu_tensor *b = ds4_gpu_tensor_alloc(copy_bytes);
    require_ok(a && b, "bw copy alloc");
    require_ok(ds4_gpu_tensor_fill_f32(a, 1.0f, 1024u) && ds4_gpu_tensor_fill_f32(b, 2.0f, 1024u), "bw copy touch");
    const double tw = now_sec();
    do {
        require_ok(ds4_gpu_begin_commands() &&
                   ds4_gpu_tensor_copy(b, 0, a, 0, copy_bytes) &&
                   ds4_gpu_end_commands(), "bw copy warm");
    } while ((now_sec() - tw) < 0.04);
    const int reps = 12;
    double t0 = now_sec();
    require_ok(ds4_gpu_begin_commands(), "bw copy b");
    for (int i = 0; i < reps; i++)
        require_ok(ds4_gpu_tensor_copy((i & 1) ? a : b, 0, (i & 1) ? b : a, 0, copy_bytes), "bw copy");
    require_ok(ds4_gpu_end_commands(), "bw copy e");
    const double us_cp = (now_sec() - t0) * 1e6 / reps;
    const double bw_cp = ((2.0 * (double)copy_bytes) / 1e9) / (us_cp * 1e-6);
    ds4_gpu_tensor_free(a);
    ds4_gpu_tensor_free(b);

    const uint32_t IN = 4096u, OUT = 32768u;
    const uint64_t mat_b = (uint64_t)OUT * IN * sizeof(uint16_t);
    const uint64_t map_sz = align_up_u64(mat_b, 65536ull);
    uint8_t *map = mmap(NULL, map_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    require_ok(map != MAP_FAILED, "bw f16 mmap");
    memset(map, 0x38, (size_t)mat_b);
    require_ok(ds4_gpu_set_model_map(map, map_sz), "bw f16 map");
    ds4_gpu_tensor *x = ds4_gpu_tensor_alloc((uint64_t)IN * sizeof(float));
    ds4_gpu_tensor *o = ds4_gpu_tensor_alloc((uint64_t)OUT * sizeof(float));
    require_ok(x && o && ds4_gpu_tensor_fill_f32(x, 0.25f, IN), "bw f16 x");
    fill_nan_tensor(o, OUT);
    const double tw2 = now_sec();
    do {
        require_ok(ds4_gpu_begin_commands() &&
                   ds4_gpu_matmul_f16_tensor(o, map, map_sz, 0u, IN, OUT, x, 1u) &&
                   ds4_gpu_end_commands(), "bw f16 warm");
    } while ((now_sec() - tw2) < 0.04);
    t0 = now_sec();
    require_ok(ds4_gpu_begin_commands(), "bw f16 b");
    for (int i = 0; i < reps; i++)
        require_ok(ds4_gpu_matmul_f16_tensor(o, map, map_sz, 0u, IN, OUT, x, 1u), "bw f16");
    require_ok(ds4_gpu_end_commands(), "bw f16 e");
    const double us_f16 = (now_sec() - t0) * 1e6 / reps;
    float o0 = 0.0f;
    require_ok(ds4_gpu_tensor_read(o, 0, &o0, sizeof(o0)) && isfinite(o0) && fabsf(o0) > 1.0f, "bw f16 check");
    const double bw_f16 = ((double)mat_b / 1e9) / (us_f16 * 1e-6);
    printf("PASS dram_bw_probe: mtl_copy_256MB=%.1fus (%.1f GB/s, %.1f%%) | mmap_f16_256MB=%.1fus (%.1f GB/s, %.1f%%)\n",
           us_cp, bw_cp, 100.0 * bw_cp / peak, us_f16, bw_f16, 100.0 * bw_f16 / peak);
    ds4_gpu_tensor_free(x);
    ds4_gpu_tensor_free(o);
    defer_model_unmap(map, map_sz);
}

static bool bench_enabled(const char *name) {
    const char *f = getenv("DS4_ROOFLINE_ONLY");
    return !f || !f[0] || strstr(name, f) != NULL;
}

static void test_prefill_scan_bottlenecks(void) {
    const double peak = peak_bw_gbs();
    if (bench_enabled("m5_gdp_scan")) {
        const uint32_t H = 64u, D = 128u, V = 64u, house = 3u, TMAX = 512u;
        float *q = malloc((size_t)TMAX * H * D * 4u);
        float *k = malloc((size_t)TMAX * H * house * D * 4u);
        float *v = malloc((size_t)TMAX * H * house * V * 4u);
        float *g = malloc((size_t)TMAX * H * 4u);
        float *b = malloc((size_t)TMAX * H * house * 4u);
        float *st = malloc((size_t)H * V * D * 4u);
        require_ok(q && k && v && g && b && st, "gdp host");
        for (size_t i = 0; i < (size_t)TMAX * H * D; i++) q[i] = rng_f32(1.0f);
        for (size_t i = 0; i < (size_t)TMAX * H * house * D; i++) k[i] = rng_f32(1.0f);
        for (size_t i = 0; i < (size_t)TMAX * H * house * V; i++) v[i] = rng_f32(1.0f);
        for (size_t i = 0; i < (size_t)TMAX * H; i++) g[i] = -0.05f - 0.15f * fabsf(rng_f32(1.0f));
        for (size_t i = 0; i < (size_t)TMAX * H * house; i++) b[i] = 0.25f + 0.5f * fabsf(rng_f32(1.0f));
        for (size_t i = 0; i < (size_t)H * V * D; i++) st[i] = rng_f32(0.05f);
        ds4_gpu_tensor *qt = ds4_gpu_tensor_alloc((uint64_t)TMAX * H * D * 4u);
        ds4_gpu_tensor *kt = ds4_gpu_tensor_alloc((uint64_t)TMAX * H * house * D * 4u);
        ds4_gpu_tensor *vt = ds4_gpu_tensor_alloc((uint64_t)TMAX * H * house * V * 4u);
        ds4_gpu_tensor *gt = ds4_gpu_tensor_alloc((uint64_t)TMAX * H * 4u);
        ds4_gpu_tensor *bt = ds4_gpu_tensor_alloc((uint64_t)TMAX * H * house * 4u);
        ds4_gpu_tensor *stt = ds4_gpu_tensor_alloc((uint64_t)H * V * D * 4u);
        ds4_gpu_tensor *ot = ds4_gpu_tensor_alloc((uint64_t)TMAX * H * V * 4u);
        require_ok(qt && kt && vt && gt && bt && stt && ot, "gdp gpu");
        require_ok(ds4_gpu_tensor_write(qt, 0, q, (uint64_t)TMAX * H * D * 4u) &&
                   ds4_gpu_tensor_write(kt, 0, k, (uint64_t)TMAX * H * house * D * 4u) &&
                   ds4_gpu_tensor_write(vt, 0, v, (uint64_t)TMAX * H * house * V * 4u) &&
                   ds4_gpu_tensor_write(gt, 0, g, (uint64_t)TMAX * H * 4u) &&
                   ds4_gpu_tensor_write(bt, 0, b, (uint64_t)TMAX * H * house * 4u) &&
                   ds4_gpu_tensor_write(stt, 0, st, (uint64_t)H * V * D * 4u), "gdp wr");
        const uint32_t TP_GDP = 275u;
        ds4_gpu_tensor *st_ref = ds4_gpu_tensor_alloc((uint64_t)H * V * D * 4u);
        ds4_gpu_tensor *o_ref = ds4_gpu_tensor_alloc((uint64_t)TP_GDP * H * V * 4u);
        require_ok(st_ref && o_ref &&
                   ds4_gpu_tensor_write(st_ref, 0, st, (uint64_t)H * V * D * 4u), "gdp ref");
        fill_nan_tensor(o_ref, (uint64_t)TP_GDP * H * V);
        fill_nan_tensor(ot, (uint64_t)TP_GDP * H * V);
        setenv("DS4_M5_DISABLE_GDP_WY", "1", 1);
        require_ok(ds4_gpu_begin_commands() &&
                   ds4_gpu_m5_gdp_scan(o_ref, st_ref, qt, kt, vt, gt, bt, TP_GDP, H, house, D, V) &&
                   ds4_gpu_end_commands(), "gdp ref run");
        unsetenv("DS4_M5_DISABLE_GDP_WY");
        require_ok(ds4_gpu_tensor_write(stt, 0, st, (uint64_t)H * V * D * 4u) &&
                   ds4_gpu_begin_commands() &&
                   ds4_gpu_m5_gdp_scan(ot, stt, qt, kt, vt, gt, bt, TP_GDP, H, house, D, V) &&
                   ds4_gpu_end_commands(), "gdp wy run");
        float *gr = malloc((size_t)TP_GDP * H * V * 4u), *gg = malloc((size_t)TP_GDP * H * V * 4u);
        float *sr = malloc((size_t)H * V * D * 4u), *sg = malloc((size_t)H * V * D * 4u);
        require_ok(gr && gg && sr && sg &&
                   ds4_gpu_tensor_read(o_ref, 0, gr, (uint64_t)TP_GDP * H * V * 4u) &&
                   ds4_gpu_tensor_read(ot, 0, gg, (uint64_t)TP_GDP * H * V * 4u) &&
                   ds4_gpu_tensor_read(st_ref, 0, sr, (uint64_t)H * V * D * 4u) &&
                   ds4_gpu_tensor_read(stt, 0, sg, (uint64_t)H * V * D * 4u), "gdp cmp rd");
        check_close_f32("m5_gdp_scan_wy out", gg, gr, (uint64_t)TP_GDP * H * V, 5e-3f);
        check_close_f32("m5_gdp_scan_wy state", sg, sr, (uint64_t)H * V * D, 5e-3f);
        free(gr); free(gg); free(sr); free(sg);
        ds4_gpu_tensor_free(st_ref); ds4_gpu_tensor_free(o_ref);
        const double tw = now_sec();
        do {
            require_ok(ds4_gpu_begin_commands() &&
                       ds4_gpu_m5_gdp_scan(ot, stt, qt, kt, vt, gt, bt, 64u, H, house, D, V) &&
                       ds4_gpu_end_commands(), "gdp warm");
        } while ((now_sec() - tw) < 0.04);
        const int r1 = 200;
        const double tw1 = now_sec();
        do {
            require_ok(ds4_gpu_begin_commands(), "gdp1 w b");
            for (int i = 0; i < 32; i++)
                require_ok(ds4_gpu_m5_gdp_scan(ot, stt, qt, kt, vt, gt, bt, 1u, H, house, D, V), "gdp1w");
            require_ok(ds4_gpu_end_commands(), "gdp1 w e");
        } while ((now_sec() - tw1) < 0.04);
        double t0 = now_sec();
        require_ok(ds4_gpu_begin_commands(), "gdp1 b");
        for (int i = 0; i < r1; i++)
            require_ok(ds4_gpu_m5_gdp_scan(ot, stt, qt, kt, vt, gt, bt, 1u, H, house, D, V), "gdp1");
        require_ok(ds4_gpu_end_commands(), "gdp1 e");
        const double us1 = (now_sec() - t0) * 1e6 / r1;
        t0 = now_sec();
        require_ok(ds4_gpu_begin_commands(), "gdp4 b");
        for (int i = 0; i < r1; i++)
            require_ok(ds4_gpu_m5_gdp_scan(ot, stt, qt, kt, vt, gt, bt, 4u, H, house, D, V), "gdp4");
        require_ok(ds4_gpu_end_commands(), "gdp4 e");
        const double us4 = (now_sec() - t0) * 1e6 / r1;
        const int rp = 8;
        t0 = now_sec();
        require_ok(ds4_gpu_begin_commands(), "gdp512 b");
        for (int i = 0; i < rp; i++)
            require_ok(ds4_gpu_m5_gdp_scan(ot, stt, qt, kt, vt, gt, bt, TMAX, H, house, D, V), "gdp512");
        require_ok(ds4_gpu_end_commands(), "gdp512 e");
        const double ms512 = (now_sec() - t0) * 1e3 / rp;
        const double st_bytes = 2.0 * (double)H * V * D * 4.0;
        const double bw1 = (st_bytes / 1e9) / (us1 * 1e-6);
        printf("PASS m5_gdp_scan(H=64,D=128,V=64,h=3): T1=%.1fus (%.1f GB/s, %.1f%%) | T4=%.1fus | T512=%.2fms\n",
               us1, bw1, 100.0 * bw1 / peak, us4, ms512);
        free(q); free(k); free(v); free(g); free(b); free(st);
        ds4_gpu_tensor_free(qt); ds4_gpu_tensor_free(kt); ds4_gpu_tensor_free(vt);
        ds4_gpu_tensor_free(gt); ds4_gpu_tensor_free(bt); ds4_gpu_tensor_free(stt); ds4_gpu_tensor_free(ot);
    }
    if (bench_enabled("m5_idx_scores")) {
        const uint32_t T = 512u, NK = 32768u, H = 4u, D = 128u, pos0 = NK - T;
        float *qh = malloc((size_t)T * H * D * 4u);
        float *wh = malloc((size_t)T * H * 4u);
        float *kh = malloc((size_t)NK * D * 4u);
        require_ok(qh && wh && kh, "idx host");
        for (size_t i = 0; i < (size_t)T * H * D; i++) qh[i] = rng_f32(0.5f);
        for (size_t i = 0; i < (size_t)T * H; i++) wh[i] = rng_f32(0.5f);
        for (size_t i = 0; i < (size_t)NK * D; i++) kh[i] = rng_f32(0.5f);
        ds4_gpu_tensor *qt = ds4_gpu_tensor_alloc((uint64_t)T * H * D * 4u);
        ds4_gpu_tensor *wt = ds4_gpu_tensor_alloc((uint64_t)T * H * 4u);
        ds4_gpu_tensor *kt = ds4_gpu_tensor_alloc((uint64_t)NK * D * 4u);
        ds4_gpu_tensor *st = ds4_gpu_tensor_alloc((uint64_t)T * NK * 4u);
        require_ok(qt && wt && kt && st, "idx gpu");
        require_ok(ds4_gpu_tensor_write(qt, 0, qh, (uint64_t)T * H * D * 4u) &&
                   ds4_gpu_tensor_write(wt, 0, wh, (uint64_t)T * H * 4u) &&
                   ds4_gpu_tensor_write(kt, 0, kh, (uint64_t)NK * D * 4u), "idx wr");
        ds4_gpu_tensor *st_ref = ds4_gpu_tensor_alloc((uint64_t)32u * 512u * 4u);
        ds4_gpu_tensor *st_got = ds4_gpu_tensor_alloc((uint64_t)32u * 512u * 4u);
        require_ok(st_ref && st_got, "idx cmp gpu");
        fill_nan_tensor(st_ref, (uint64_t)32u * 512u);
        fill_nan_tensor(st_got, (uint64_t)32u * 512u);
        setenv("DS4_M5_DISABLE_IDX_NAX", "1", 1);
        require_ok(ds4_gpu_begin_commands() &&
                   ds4_gpu_m5_idx_scores_block(st_ref, qt, wt, kt, 32u, 512u, H, D, 480u, 0.0441941738f) &&
                   ds4_gpu_end_commands(), "idx ref run");
        unsetenv("DS4_M5_DISABLE_IDX_NAX");
        require_ok(ds4_gpu_begin_commands() &&
                   ds4_gpu_m5_idx_scores_block(st_got, qt, wt, kt, 32u, 512u, H, D, 480u, 0.0441941738f) &&
                   ds4_gpu_end_commands(), "idx nax run");
        float *ir = malloc((size_t)32u * 512u * 4u), *ig = malloc((size_t)32u * 512u * 4u);
        require_ok(ir && ig &&
                   ds4_gpu_tensor_read(st_ref, 0, ir, (uint64_t)32u * 512u * 4u) &&
                   ds4_gpu_tensor_read(st_got, 0, ig, (uint64_t)32u * 512u * 4u), "idx cmp rd");
        check_close_f32("m5_idx_scores_nax", ig, ir, (uint64_t)32u * 512u, 2e-3f);
        free(ir); free(ig);
        ds4_gpu_tensor_free(st_ref); ds4_gpu_tensor_free(st_got);
        const double tw = now_sec();
        do {
            require_ok(ds4_gpu_begin_commands() &&
                       ds4_gpu_m5_idx_scores_block(st, qt, wt, kt, T, NK, H, D, pos0, 0.0441941738f) &&
                       ds4_gpu_end_commands(), "idx warm");
        } while ((now_sec() - tw) < 0.04);
        const int rp = 6;
        const double t0 = now_sec();
        require_ok(ds4_gpu_begin_commands(), "idx b");
        for (int i = 0; i < rp; i++)
            require_ok(ds4_gpu_m5_idx_scores_block(st, qt, wt, kt, T, NK, H, D, pos0, 0.0441941738f), "idx");
        require_ok(ds4_gpu_end_commands(), "idx e");
        const double ms = (now_sec() - t0) * 1e3 / rp;
        const double flops = 2.0 * (double)T * H * NK * D;
        printf("PASS m5_idx_scores(T=512,NK=32768,H=4,D=128): %.2fms (%.1f TF)\n", ms, flops / (ms * 1e9));
        free(qh); free(wh); free(kh);
        ds4_gpu_tensor_free(qt); ds4_gpu_tensor_free(wt); ds4_gpu_tensor_free(kt); ds4_gpu_tensor_free(st);
    }
    if (bench_enabled("core_idx_scores")) {
        const uint32_t T = 512u, NK = 32768u, H = 32u, D = 128u, pos0 = NK - T;
        float *qh = malloc((size_t)T * H * D * 4u);
        float *wh = malloc((size_t)T * H * 4u);
        float *kh = malloc((size_t)NK * D * 4u);
        require_ok(qh && wh && kh, "cidx host");
        for (size_t i = 0; i < (size_t)T * H * D; i++) qh[i] = rng_f32(0.5f);
        for (size_t i = 0; i < (size_t)T * H; i++) wh[i] = rng_f32(0.5f);
        for (size_t i = 0; i < (size_t)NK * D; i++) kh[i] = rng_f32(0.5f);
        ds4_gpu_tensor *qt = ds4_gpu_tensor_alloc((uint64_t)T * H * D * 4u);
        ds4_gpu_tensor *wt = ds4_gpu_tensor_alloc((uint64_t)T * H * 4u);
        ds4_gpu_tensor *kt = ds4_gpu_tensor_alloc((uint64_t)NK * D * 4u);
        ds4_gpu_tensor *st = ds4_gpu_tensor_alloc((uint64_t)T * NK * 4u);
        require_ok(qt && wt && kt && st, "cidx gpu");
        require_ok(ds4_gpu_tensor_write(qt, 0, qh, (uint64_t)T * H * D * 4u) &&
                   ds4_gpu_tensor_write(wt, 0, wh, (uint64_t)T * H * 4u) &&
                   ds4_gpu_tensor_write(kt, 0, kh, (uint64_t)NK * D * 4u), "cidx wr");
        if (getenv("DS4_METAL_DISABLE_INDEXER_NAX_DIRECT") == NULL) {
            ds4_gpu_tensor *st_ref = ds4_gpu_tensor_alloc((uint64_t)64u * 512u * 4u);
            ds4_gpu_tensor *st_got = ds4_gpu_tensor_alloc((uint64_t)64u * 512u * 4u);
            require_ok(st_ref && st_got, "cidx cmp");
            fill_nan_tensor(st_ref, (uint64_t)64u * 512u);
            fill_nan_tensor(st_got, (uint64_t)64u * 512u);
            setenv("DS4_METAL_DISABLE_INDEXER_NAX_DIRECT", "1", 1);
            require_ok(ds4_gpu_begin_commands() &&
                       ds4_gpu_core_indexer_scores_batch_tensor(st_ref, qt, wt, kt, 512u, 64u, 448u, 1u, H, D, 0.0883883476f, DS4_GPU_INDEX_KEYS_F32) &&
                       ds4_gpu_end_commands(), "cidx ref");
            unsetenv("DS4_METAL_DISABLE_INDEXER_NAX_DIRECT");
            require_ok(ds4_gpu_begin_commands() &&
                       ds4_gpu_core_indexer_scores_batch_tensor(st_got, qt, wt, kt, 512u, 64u, 448u, 1u, H, D, 0.0883883476f, DS4_GPU_INDEX_KEYS_F32) &&
                       ds4_gpu_end_commands(), "cidx got");
            float *ir = malloc((size_t)64u * 512u * 4u), *ig = malloc((size_t)64u * 512u * 4u);
            require_ok(ir && ig &&
                       ds4_gpu_tensor_read(st_ref, 0, ir, (uint64_t)64u * 512u * 4u) &&
                       ds4_gpu_tensor_read(st_got, 0, ig, (uint64_t)64u * 512u * 4u), "cidx rd");
            double max_abs = 1e-6, max_d = 0.0;
            for (size_t i = 0; i < (size_t)64u * 512u; i++) {
                if (isinf(ir[i]) && ir[i] < 0.0f) {
                    require_ok(isinf(ig[i]) && ig[i] < 0.0f, "cidx -inf mismatch");
                } else {
                    require_ok(isfinite(ig[i]) && isfinite(ir[i]), "cidx finite");
                    double a = fabs((double)ir[i]);
                    if (a > max_abs) max_abs = a;
                    double d = fabs((double)ig[i] - (double)ir[i]);
                    if (d > max_d) max_d = d;
                }
            }
            require_ok(max_d / max_abs <= 2e-3, "core_idx_scores_direct parity");
            free(ir); free(ig);
            ds4_gpu_tensor_free(st_ref); ds4_gpu_tensor_free(st_got);
        }
        const double tw = now_sec();
        do {
            require_ok(ds4_gpu_begin_commands() &&
                       ds4_gpu_core_indexer_scores_batch_tensor(st, qt, wt, kt, NK, T, pos0, 1u, H, D, 0.0883883476f, DS4_GPU_INDEX_KEYS_F32) &&
                       ds4_gpu_end_commands(), "cidx warm");
        } while ((now_sec() - tw) < 0.04);
        const int rp = 4;
        const double t0 = now_sec();
        require_ok(ds4_gpu_begin_commands(), "cidx b");
        for (int i = 0; i < rp; i++)
            require_ok(ds4_gpu_core_indexer_scores_batch_tensor(st, qt, wt, kt, NK, T, pos0, 1u, H, D, 0.0883883476f, DS4_GPU_INDEX_KEYS_F32), "cidx");
        require_ok(ds4_gpu_end_commands(), "cidx e");
        const double ms = (now_sec() - t0) * 1e3 / rp;
        const double flops = 2.0 * (double)T * H * NK * D;
        printf("PASS core_idx_scores(T=512,NK=32768,H=32,D=128): %.2fms (%.1f TF)\n", ms, flops / (ms * 1e9));
        free(qh); free(wh); free(kh);
        ds4_gpu_tensor_free(qt); ds4_gpu_tensor_free(wt); ds4_gpu_tensor_free(kt); ds4_gpu_tensor_free(st);
    }
    if (bench_enabled("dsv41_carry")) {
        const uint32_t R = 2048u, W_BF = 16384u, W_MK = 4096u;
        ds4_gpu_tensor *p_bf = ds4_gpu_tensor_alloc((uint64_t)R * (W_BF / 2u) * 4u);
        ds4_gpu_tensor *f_bf = ds4_gpu_tensor_alloc((uint64_t)R * W_BF * 4u);
        ds4_gpu_tensor *p_mk = ds4_gpu_tensor_alloc((uint64_t)R * (W_MK / 32u) * 4u);
        ds4_gpu_tensor *f_mk = ds4_gpu_tensor_alloc((uint64_t)R * W_MK * 4u);
        require_ok(p_bf && f_bf && p_mk && f_mk, "carry gpu");
        require_ok(ds4_gpu_tensor_fill_f32(f_bf, 0.5f, R * W_BF) &&
                   ds4_gpu_tensor_fill_f32(f_mk, 0.0f, R * W_MK), "carry fill");
        require_ok(ds4_gpu_begin_commands() &&
                   ds4_gpu_dsv41_carry_copy(p_bf, 0u, f_bf, W_BF, W_BF, R, 0u, true) &&
                   ds4_gpu_dsv41_carry_copy(p_mk, 0u, f_mk, W_MK, W_MK, R, 1u, true) &&
                   ds4_gpu_end_commands(), "carry pack");
        fill_nan_tensor(f_bf, 256u);
        fill_nan_tensor(f_mk, 256u);
        require_ok(ds4_gpu_begin_commands() &&
                   ds4_gpu_dsv41_carry_copy(p_bf, 0u, f_bf, W_BF, W_BF, R, 0u, false) &&
                   ds4_gpu_dsv41_carry_copy(p_mk, 0u, f_mk, W_MK, W_MK, R, 1u, false) &&
                   ds4_gpu_end_commands(), "carry unpack");
        float bf_chk[64], mk_chk[64];
        require_ok(ds4_gpu_tensor_read(f_bf, 0, bf_chk, sizeof(bf_chk)) &&
                   ds4_gpu_tensor_read(f_mk, 0, mk_chk, sizeof(mk_chk)), "carry rd");
        for (int i = 0; i < 64; i++) {
            require_ok(isfinite(bf_chk[i]) && fabsf(bf_chk[i] - 0.5f) < 1e-2f, "carry bf16 rt");
            require_ok(isfinite(mk_chk[i]) && mk_chk[i] == 0.0f, "carry mask rt");
        }
        const double tw = now_sec();
        do {
            require_ok(ds4_gpu_begin_commands() &&
                       ds4_gpu_dsv41_carry_copy(p_bf, 0u, f_bf, W_BF, W_BF, R, 0u, true) &&
                       ds4_gpu_dsv41_carry_copy(p_mk, 0u, f_mk, W_MK, W_MK, R, 1u, true) &&
                       ds4_gpu_end_commands(), "carry warm");
        } while ((now_sec() - tw) < 0.04);
        const int rp = 10;
        double t0 = now_sec();
        require_ok(ds4_gpu_begin_commands(), "carry bf b");
        for (int i = 0; i < rp; i++) {
            require_ok(ds4_gpu_dsv41_carry_copy(p_bf, 0u, f_bf, W_BF, W_BF, R, 0u, true), "carry bfp");
            require_ok(ds4_gpu_dsv41_carry_copy(p_bf, 0u, f_bf, W_BF, W_BF, R, 0u, false), "carry bfu");
        }
        require_ok(ds4_gpu_end_commands(), "carry bf e");
        const double ms_bf = (now_sec() - t0) * 1e3 / rp;
        const double bw_bf = (2.0 * (double)R * W_BF * 6.0 / 1e9) / (ms_bf * 1e-3);
        t0 = now_sec();
        require_ok(ds4_gpu_begin_commands(), "carry mk b");
        for (int i = 0; i < rp; i++) {
            require_ok(ds4_gpu_dsv41_carry_copy(p_mk, 0u, f_mk, W_MK, W_MK, R, 1u, true), "carry mkp");
            require_ok(ds4_gpu_dsv41_carry_copy(p_mk, 0u, f_mk, W_MK, W_MK, R, 1u, false), "carry mku");
        }
        require_ok(ds4_gpu_end_commands(), "carry mk e");
        const double ms_mk = (now_sec() - t0) * 1e3 / rp;
        const double bw_mk = (2.0 * (double)R * W_MK * 4.125 / 1e9) / (ms_mk * 1e-3);
        printf("PASS dsv41_carry(R=2048): bf16_io=%.2fms (%.0f GB/s, %.0f%%) | mask_io=%.2fms (%.0f GB/s, %.0f%%)\n",
               ms_bf, bw_bf, 100.0 * bw_bf / peak, ms_mk, bw_mk, 100.0 * bw_mk / peak);
        ds4_gpu_tensor_free(p_bf); ds4_gpu_tensor_free(f_bf);
        ds4_gpu_tensor_free(p_mk); ds4_gpu_tensor_free(f_mk);
    }
    if (bench_enabled("hy4_attn_prefill") && ds4_gpu_hy4_attention_nax_available()) {
        const uint32_t T = 512u, L = 512u, R = 64u, QH = 256u, RING = 4096u, HMAX = 64u, TOPK = 2048u;
        const uint64_t map_sz = 65536ull;
        uint8_t *map = mmap(NULL, map_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        require_ok(map != MAP_FAILED, "hy4a map");
        memset(map, 0, map_sz);
        require_ok(ds4_gpu_set_model_map(map, map_sz), "hy4a setmap");
        ds4_gpu_tensor *qa = ds4_gpu_tensor_alloc((uint64_t)T * HMAX * L * 4u);
        ds4_gpu_tensor *q = ds4_gpu_tensor_alloc((uint64_t)T * HMAX * QH * 4u);
        ds4_gpu_tensor *rl = ds4_gpu_tensor_alloc((uint64_t)RING * L * 2u);
        ds4_gpu_tensor *rr = ds4_gpu_tensor_alloc((uint64_t)RING * R * 2u);
        ds4_gpu_tensor *sel = ds4_gpu_tensor_alloc((uint64_t)T * TOPK * 4u);
        ds4_gpu_tensor *out = ds4_gpu_tensor_alloc((uint64_t)T * HMAX * L * 4u);
        require_ok(qa && q && rl && rr && sel && out, "hy4a gpu");
        uint32_t *sh = malloc((size_t)T * TOPK * 4u);
        float *qah = malloc((size_t)T * HMAX * L * 4u);
        float *qh = malloc((size_t)T * HMAX * QH * 4u);
        uint16_t *rlh = malloc((size_t)RING * L * 2u);
        uint16_t *rrh = malloc((size_t)RING * R * 2u);
        require_ok(sh && qah && qh && rlh && rrh, "hy4a host");
        for (uint32_t t = 0; t < T; t++)
            for (uint32_t k = 0; k < TOPK; k++) sh[(size_t)t * TOPK + k] = k;
        for (size_t i = 0; i < (size_t)T * HMAX * L; i++) qah[i] = rng_f32(0.25f);
        for (size_t i = 0; i < (size_t)T * HMAX * QH; i++) qh[i] = rng_f32(0.25f);
        for (size_t i = 0; i < (size_t)RING * L; i++) rlh[i] = f32_to_f16(rng_f32(0.25f));
        for (size_t i = 0; i < (size_t)RING * R; i++) rrh[i] = f32_to_f16(rng_f32(0.25f));
        require_ok(ds4_gpu_tensor_write(qa, 0, qah, (uint64_t)T * HMAX * L * 4u) &&
                   ds4_gpu_tensor_write(q, 0, qh, (uint64_t)T * HMAX * QH * 4u) &&
                   ds4_gpu_tensor_write(rl, 0, rlh, (uint64_t)RING * L * 2u) &&
                   ds4_gpu_tensor_write(rr, 0, rrh, (uint64_t)RING * R * 2u) &&
                   ds4_gpu_tensor_write(sel, 0, sh, (uint64_t)T * TOPK * 4u), "hy4a wr");
        {
            ds4_gpu_tensor *oref = ds4_gpu_tensor_alloc((uint64_t)16u * HMAX * L * 4u);
            ds4_gpu_tensor *ogot = ds4_gpu_tensor_alloc((uint64_t)16u * HMAX * L * 4u);
            float *hr = malloc((size_t)16u * HMAX * L * 4u), *hg = malloc((size_t)16u * HMAX * L * 4u);
            require_ok(oref && ogot && hr && hg, "hy4a cmp");
            fill_nan_tensor(oref, (uint64_t)16u * 32u * L);
            fill_nan_tensor(ogot, (uint64_t)16u * 32u * L);
            require_ok(ds4_gpu_begin_commands() &&
                       ds4_gpu_hy4_attention_nax_tensor(oref, qa, q, rl, rr, map, map_sz, 0u, sel,
                                                        32u, 32u, 0u, L, R, QH, RING, 2048u, 16u, 512u, TOPK, true) &&
                       ds4_gpu_end_commands() &&
                       ds4_gpu_tensor_read(oref, 0, hr, (uint64_t)16u * 32u * L * 4u), "hy4a ref");
            require_ok(ds4_gpu_begin_commands() &&
                       ds4_gpu_hy4_attention_nax_prefill_tensor(ogot, qa, q, rl, rr, map, map_sz, 0u, sel,
                                                                32u, 32u, 0u, L, R, QH, RING, 2048u, 16u, 512u, TOPK, true) &&
                       ds4_gpu_end_commands() &&
                       ds4_gpu_tensor_read(ogot, 0, hg, (uint64_t)16u * 32u * L * 4u), "hy4a got");
            check_close_f32("hy4_attn_f16 parity", hg, hr, (uint64_t)16u * 32u * L, 2e-3f);
            free(hr); free(hg); ds4_gpu_tensor_free(oref); ds4_gpu_tensor_free(ogot);
        }
        free(qah); free(qh); free(rlh); free(rrh);
        require_ok(ds4_gpu_begin_commands() &&
                   ds4_gpu_hy4_attention_nax_prefill_tensor(out, qa, q, rl, rr, map, map_sz, 0u, NULL,
                                                            64u, 64u, 0u, L, R, QH, RING, 2048u, T, 512u, 0u, false) &&
                   ds4_gpu_end_commands(), "hy4a prime");
        const double tw = now_sec();
        do {
            require_ok(ds4_gpu_begin_commands() &&
                       ds4_gpu_hy4_attention_nax_prefill_tensor(out, qa, q, rl, rr, map, map_sz, 0u, NULL,
                                                                64u, 64u, 0u, L, R, QH, RING, 2048u, T, 512u, 0u, false) &&
                       ds4_gpu_end_commands(), "hy4a warm");
        } while ((now_sec() - tw) < 0.06);
        const int rp = 6;
        double t0 = now_sec();
        require_ok(ds4_gpu_begin_commands(), "hy4a swa b");
        for (int i = 0; i < rp; i++)
            require_ok(ds4_gpu_hy4_attention_nax_prefill_tensor(out, qa, q, rl, rr, map, map_sz, 0u, NULL,
                                                                64u, 64u, 0u, L, R, QH, RING, 2048u, T, 512u, 0u, false), "hy4a swa");
        require_ok(ds4_gpu_end_commands(), "hy4a swa e");
        const double ms_swa = (now_sec() - t0) * 1e3 / rp;
        const double fl_swa = 2.0 * (double)T * 64.0 * 512.0 * (576.0 + 512.0);
        t0 = now_sec();
        require_ok(ds4_gpu_begin_commands(), "hy4a sp b");
        for (int i = 0; i < rp; i++)
            require_ok(ds4_gpu_hy4_attention_nax_prefill_tensor(out, qa, q, rl, rr, map, map_sz, 0u, sel,
                                                                32u, 32u, 0u, L, R, QH, RING, 2048u, T, 512u, TOPK, true), "hy4a sp");
        require_ok(ds4_gpu_end_commands(), "hy4a sp e");
        const double ms_sp = (now_sec() - t0) * 1e3 / rp;
        const double fl_sp = 2.0 * (double)T * 32.0 * TOPK * (576.0 + 512.0);
        printf("PASS hy4_attn_prefill(T=512): swa64_w512=%.2fms (%.1f TF) | sparse32_k2048=%.2fms (%.1f TF)\n",
               ms_swa, fl_swa / (ms_swa * 1e9), ms_sp, fl_sp / (ms_sp * 1e9));
        free(sh);
        ds4_gpu_tensor_free(qa); ds4_gpu_tensor_free(q); ds4_gpu_tensor_free(rl);
        ds4_gpu_tensor_free(rr); ds4_gpu_tensor_free(sel); ds4_gpu_tensor_free(out);
        defer_model_unmap(map, map_sz);
    }
    if (bench_enabled("hy4_select_score") && ds4_gpu_hy4_select_score_nax_available()) {
        const uint32_t T = 512u, NP = 8192u, H = 16u, D = 128u, P = 4u, POS0 = (NP - T / P) * P;
        float *qh = malloc((size_t)T * H * D * 4u);
        float *ph = malloc((size_t)NP * D * 4u);
        float *wh = malloc((size_t)T * H * 4u);
        require_ok(qh && ph && wh, "hsel host");
        for (size_t i = 0; i < (size_t)T * H * D; i++) qh[i] = rng_f32(0.5f);
        for (size_t i = 0; i < (size_t)NP * D; i++) ph[i] = rng_f32(0.5f);
        for (size_t i = 0; i < (size_t)T * H; i++) wh[i] = rng_f32(0.5f);
        ds4_gpu_tensor *qt = ds4_gpu_tensor_alloc((uint64_t)T * H * D * 4u);
        ds4_gpu_tensor *pt = ds4_gpu_tensor_alloc((uint64_t)NP * D * 4u);
        ds4_gpu_tensor *wt = ds4_gpu_tensor_alloc((uint64_t)T * H * 4u);
        ds4_gpu_tensor *st = ds4_gpu_tensor_alloc((uint64_t)T * NP * 4u);
        ds4_gpu_tensor *st_ref = ds4_gpu_tensor_alloc((uint64_t)67u * 517u * 4u);
        ds4_gpu_tensor *st_got = ds4_gpu_tensor_alloc((uint64_t)67u * 517u * 4u);
        require_ok(qt && pt && wt && st && st_ref && st_got &&
                   ds4_gpu_tensor_write(qt, 0, qh, (uint64_t)T * H * D * 4u) &&
                   ds4_gpu_tensor_write(pt, 0, ph, (uint64_t)NP * D * 4u) &&
                   ds4_gpu_tensor_write(wt, 0, wh, (uint64_t)T * H * 4u), "hsel gpu");
        fill_nan_tensor(st_ref, (uint64_t)67u * 517u);
        fill_nan_tensor(st_got, (uint64_t)67u * 517u);
        require_ok(ds4_gpu_begin_commands() &&
                   ds4_gpu_hy4_select_score_tensor(st_ref, qt, pt, wt, H, D, 517u, 1800u, 67u, P, true) &&
                   ds4_gpu_hy4_select_score_prefill_tensor(st_got, qt, pt, wt, H, D, 517u, 1800u, 67u, P, true) &&
                   ds4_gpu_end_commands(), "hsel cmp");
        float *sr = malloc((size_t)67u * 517u * 4u), *sg = malloc((size_t)67u * 517u * 4u);
        require_ok(sr && sg &&
                   ds4_gpu_tensor_read(st_ref, 0, sr, (uint64_t)67u * 517u * 4u) &&
                   ds4_gpu_tensor_read(st_got, 0, sg, (uint64_t)67u * 517u * 4u), "hsel rd");
        double mx = 1e-6, md = 0.0;
        for (size_t i = 0; i < (size_t)67u * 517u; i++) {
            if (sr[i] < -1e30f) require_ok(sg[i] < -1e30f, "hsel mask");
            else {
                require_ok(isfinite(sr[i]) && isfinite(sg[i]), "hsel finite");
                double a = fabs((double)sr[i]); if (a > mx) mx = a;
                double d = fabs((double)sg[i] - (double)sr[i]); if (d > md) md = d;
            }
        }
        require_ok(md / mx <= 2e-3, "hy4_select_score_pf parity");
        free(sr); free(sg);
        require_ok(ds4_gpu_begin_commands() &&
                   ds4_gpu_hy4_select_score_prefill_tensor(st, qt, pt, wt, H, D, NP, POS0, T, P, true) &&
                   ds4_gpu_end_commands(), "hsel prime");
        const double tw = now_sec();
        do {
            require_ok(ds4_gpu_begin_commands() &&
                       ds4_gpu_hy4_select_score_prefill_tensor(st, qt, pt, wt, H, D, NP, POS0, T, P, true) &&
                       ds4_gpu_end_commands(), "hsel warm");
        } while ((now_sec() - tw) < 0.04);
        const int rp = 6;
        double t0 = now_sec();
        require_ok(ds4_gpu_begin_commands(), "hsel old b");
        for (int i = 0; i < rp; i++)
            require_ok(ds4_gpu_hy4_select_score_tensor(st, qt, pt, wt, H, D, NP, POS0, T, P, true), "hsel old");
        require_ok(ds4_gpu_end_commands(), "hsel old e");
        const double ms_old = (now_sec() - t0) * 1e3 / rp;
        t0 = now_sec();
        require_ok(ds4_gpu_begin_commands(), "hsel new b");
        for (int i = 0; i < rp; i++)
            require_ok(ds4_gpu_hy4_select_score_prefill_tensor(st, qt, pt, wt, H, D, NP, POS0, T, P, true), "hsel new");
        require_ok(ds4_gpu_end_commands(), "hsel new e");
        const double ms_new = (now_sec() - t0) * 1e3 / rp;
        const double fl = 2.0 * (double)T * H * NP * D;
        printf("PASS hy4_select_score(T=512,NP=8192,H=16): old=%.2fms(%.1fTF) -> pf=%.2fms(%.1fTF) (%.2fx, rel=%.2e)\n",
               ms_old, fl / (ms_old * 1e9), ms_new, fl / (ms_new * 1e9), ms_old / ms_new, md / mx);
        free(qh); free(ph); free(wh);
        ds4_gpu_tensor_free(qt); ds4_gpu_tensor_free(pt); ds4_gpu_tensor_free(wt);
        ds4_gpu_tensor_free(st); ds4_gpu_tensor_free(st_ref); ds4_gpu_tensor_free(st_got);
    }
    if (bench_enabled("q38_block_scores")) {
        const uint32_t T = 2048u, NB = 512u, H = 4u, D = 128u, R = 64u, POS0 = (NB - T / R) * R;
        float *iqh = malloc((size_t)T * H * D * 4u);
        uint16_t *bkh = malloc((size_t)NB * D * 2u);
        require_ok(iqh && bkh, "bs host");
        for (size_t i = 0; i < (size_t)T * H * D; i++) iqh[i] = rng_f32(0.5f);
        for (size_t i = 0; i < (size_t)NB * D; i++) bkh[i] = f32_to_f16(rng_f32(0.5f));
        ds4_gpu_tensor *iqt = ds4_gpu_tensor_alloc((uint64_t)T * H * D * 4u);
        ds4_gpu_tensor *bkt = ds4_gpu_tensor_alloc((uint64_t)NB * D * 2u);
        ds4_gpu_tensor *st = ds4_gpu_tensor_alloc((uint64_t)T * NB * 4u);
        ds4_gpu_tensor *st_ref = ds4_gpu_tensor_alloc((uint64_t)71u * 263u * 4u);
        ds4_gpu_tensor *st_got = ds4_gpu_tensor_alloc((uint64_t)71u * 263u * 4u);
        require_ok(iqt && bkt && st && st_ref && st_got &&
                   ds4_gpu_tensor_write(iqt, 0, iqh, (uint64_t)T * H * D * 4u) &&
                   ds4_gpu_tensor_write(bkt, 0, bkh, (uint64_t)NB * D * 2u), "bs gpu");
        fill_nan_tensor(st_ref, (uint64_t)71u * 263u);
        fill_nan_tensor(st_got, (uint64_t)71u * 263u);
        setenv("DS4_METAL_DISABLE_BLOCK_SCORES_NAX", "1", 1);
        require_ok(ds4_gpu_begin_commands() &&
                   ds4_gpu_core_indexer_block_scores_tensor(st_ref, NULL, iqt, bkt, 71u, 263u, H, D, 12000u, R) &&
                   ds4_gpu_end_commands(), "bs ref");
        unsetenv("DS4_METAL_DISABLE_BLOCK_SCORES_NAX");
        require_ok(ds4_gpu_begin_commands() &&
                   ds4_gpu_core_indexer_block_scores_tensor(st_got, NULL, iqt, bkt, 71u, 263u, H, D, 12000u, R) &&
                   ds4_gpu_end_commands(), "bs got");
        float *sr = malloc((size_t)71u * 263u * 4u), *sg = malloc((size_t)71u * 263u * 4u);
        require_ok(sr && sg &&
                   ds4_gpu_tensor_read(st_ref, 0, sr, (uint64_t)71u * 263u * 4u) &&
                   ds4_gpu_tensor_read(st_got, 0, sg, (uint64_t)71u * 263u * 4u), "bs rd");
        double mx = 1e-6, md = 0.0;
        for (size_t i = 0; i < (size_t)71u * 263u; i++) {
            if (sr[i] < -1e30f) require_ok(sg[i] < -1e30f, "bs mask");
            else {
                require_ok(isfinite(sr[i]) && isfinite(sg[i]), "bs finite");
                double a = fabs((double)sr[i]); if (a > mx) mx = a;
                double d = fabs((double)sg[i] - (double)sr[i]); if (d > md) md = d;
            }
        }
        require_ok(md / mx <= 2e-3, "q38_block_scores_nax parity");
        free(sr); free(sg);
        require_ok(ds4_gpu_begin_commands() &&
                   ds4_gpu_core_indexer_block_scores_tensor(st, NULL, iqt, bkt, T, NB, H, D, POS0, R) &&
                   ds4_gpu_end_commands(), "bs prime");
        const double tw = now_sec();
        do {
            require_ok(ds4_gpu_begin_commands() &&
                       ds4_gpu_core_indexer_block_scores_tensor(st, NULL, iqt, bkt, T, NB, H, D, POS0, R) &&
                       ds4_gpu_end_commands(), "bs warm");
        } while ((now_sec() - tw) < 0.04);
        const int rp = 10;
        setenv("DS4_METAL_DISABLE_BLOCK_SCORES_NAX", "1", 1);
        double t0 = now_sec();
        require_ok(ds4_gpu_begin_commands(), "bs old b");
        for (int i = 0; i < rp; i++)
            require_ok(ds4_gpu_core_indexer_block_scores_tensor(st, NULL, iqt, bkt, T, NB, H, D, POS0, R), "bs old");
        require_ok(ds4_gpu_end_commands(), "bs old e");
        const double ms_old = (now_sec() - t0) * 1e3 / rp;
        unsetenv("DS4_METAL_DISABLE_BLOCK_SCORES_NAX");
        t0 = now_sec();
        require_ok(ds4_gpu_begin_commands(), "bs new b");
        for (int i = 0; i < rp; i++)
            require_ok(ds4_gpu_core_indexer_block_scores_tensor(st, NULL, iqt, bkt, T, NB, H, D, POS0, R), "bs new");
        require_ok(ds4_gpu_end_commands(), "bs new e");
        const double ms_new = (now_sec() - t0) * 1e3 / rp;
        const double fl = 2.0 * (double)T * H * NB * D;
        printf("PASS q38_block_scores(T=2048,NB=512,H=4): mm=%.2fms(%.1fTF) -> nax=%.2fms(%.1fTF) (%.2fx, rel=%.2e)\n",
               ms_old, fl / (ms_old * 1e9), ms_new, fl / (ms_new * 1e9), ms_old / ms_new, md / mx);
        free(iqh); free(bkh);
        ds4_gpu_tensor_free(iqt); ds4_gpu_tensor_free(bkt); ds4_gpu_tensor_free(st);
        ds4_gpu_tensor_free(st_ref); ds4_gpu_tensor_free(st_got);
    }
    if (bench_enabled("gqa_prefill")) {
        const uint32_t T = 512u, D = 256u, TOPK = 2048u, POS = 2048u;
        const uint32_t MAX_KV = POS + T;
        ds4_gpu_tensor *k_t = ds4_gpu_tensor_alloc((uint64_t)MAX_KV * 2u * D * 2u);
        ds4_gpu_tensor *v_t = ds4_gpu_tensor_alloc((uint64_t)MAX_KV * 2u * D * 2u);
        ds4_gpu_tensor *q_t = ds4_gpu_tensor_alloc((uint64_t)T * 24u * D * 4u);
        ds4_gpu_tensor *g_t = ds4_gpu_tensor_alloc((uint64_t)T * 24u * D * 4u);
        ds4_gpu_tensor *o_t = ds4_gpu_tensor_alloc((uint64_t)T * 24u * D * 4u);
        ds4_gpu_tensor *sel = ds4_gpu_tensor_alloc((uint64_t)T * TOPK * 4u);
        ds4_gpu_tensor *nsel = ds4_gpu_tensor_alloc((uint64_t)T * 4u);
        require_ok(k_t && v_t && q_t && g_t && o_t && sel && nsel, "gqap gpu");
        int32_t *sh = malloc((size_t)T * TOPK * 4u);
        uint32_t *nh = malloc((size_t)T * 4u);
        require_ok(sh && nh, "gqap host");
        for (uint32_t t = 0; t < T; t++) {
            nh[t] = TOPK;
            for (uint32_t k = 0; k < TOPK; k++) sh[(size_t)t * TOPK + k] = (int32_t)k;
        }
        require_ok(ds4_gpu_tensor_fill_f32(q_t, 0.1f, T * 24u * D) &&
                   ds4_gpu_tensor_fill_f32(g_t, 1.0f, T * 24u * D) &&
                   ds4_gpu_tensor_write(sel, 0, sh, (uint64_t)T * TOPK * 4u) &&
                   ds4_gpu_tensor_write(nsel, 0, nh, (uint64_t)T * 4u), "gqap wr");
        fill_nan_tensor(o_t, (uint64_t)T * 24u * D);
        const float sc = 1.0f / sqrtf((float)D);
        const double tw = now_sec();
        do {
            require_ok(ds4_gpu_begin_commands() &&
                       ds4_gpu_core_gqa_attn_tensor(o_t, q_t, g_t, k_t, v_t, sel, nsel, NULL,
                                                    T, 24u, 2u, D, POS, true, TOPK, sc, 0u, 0u) &&
                       ds4_gpu_end_commands(), "gqap warm");
        } while ((now_sec() - tw) < 0.04);
        float o_chk[64];
        require_ok(ds4_gpu_tensor_read(o_t, 0, o_chk, sizeof(o_chk)), "gqap chk rd");
        for (int i = 0; i < 64; i++) require_ok(isfinite(o_chk[i]), "gqap finite");
        const int rp = 6;
        double t0 = now_sec();
        require_ok(ds4_gpu_begin_commands(), "gqap q38 b");
        for (int i = 0; i < rp; i++)
            require_ok(ds4_gpu_core_gqa_attn_tensor(o_t, q_t, g_t, k_t, v_t, sel, nsel, NULL,
                                                    T, 24u, 2u, D, POS, true, TOPK, sc, 0u, 0u), "gqap q38");
        require_ok(ds4_gpu_end_commands(), "gqap q38 e");
        const double ms_q38 = (now_sec() - t0) * 1e3 / rp;
        t0 = now_sec();
        require_ok(ds4_gpu_begin_commands(), "gqap m5 b");
        for (int i = 0; i < rp; i++)
            require_ok(ds4_gpu_core_gqa_attn_tensor(o_t, q_t, g_t, k_t, v_t, sel, nsel, NULL,
                                                    T, 16u, 1u, D, POS, true, TOPK, sc, 0u, 0u), "gqap m5");
        require_ok(ds4_gpu_end_commands(), "gqap m5 e");
        const double ms_m5 = (now_sec() - t0) * 1e3 / rp;
        const double fl_q38 = 4.0 * (double)T * 24.0 * TOPK * D;
        const double fl_m5 = 4.0 * (double)T * 16.0 * TOPK * D;
        printf("PASS gqa_prefill(T=512,top_k=2048): q38_24h=%.2fms (%.1f TF) | m5_16h=%.2fms (%.1f TF)\n",
               ms_q38, fl_q38 / (ms_q38 * 1e9), ms_m5, fl_m5 / (ms_m5 * 1e9));
        free(sh); free(nh);
        ds4_gpu_tensor_free(k_t); ds4_gpu_tensor_free(v_t); ds4_gpu_tensor_free(q_t);
        ds4_gpu_tensor_free(g_t); ds4_gpu_tensor_free(o_t); ds4_gpu_tensor_free(sel); ds4_gpu_tensor_free(nsel);
    }
    if (bench_enabled("qwen4_gdn_scan")) {
        const uint32_t HK = 16u, HV = 32u, D = 128u, TMAX = 2048u;
        const uint64_t conv_dim = (uint64_t)(2u * HK + HV) * D;
        ds4_gpu_tensor *qkv = ds4_gpu_tensor_alloc((uint64_t)TMAX * conv_dim * 4u);
        ds4_gpu_tensor *ga = ds4_gpu_tensor_alloc((uint64_t)TMAX * HV * 4u);
        ds4_gpu_tensor *gb = ds4_gpu_tensor_alloc((uint64_t)TMAX * HV * 4u);
        ds4_gpu_tensor *st = ds4_gpu_tensor_alloc((uint64_t)HV * D * D * 4u);
        ds4_gpu_tensor *st2 = ds4_gpu_tensor_alloc((uint64_t)HV * D * D * 4u);
        ds4_gpu_tensor *ot = ds4_gpu_tensor_alloc((uint64_t)TMAX * HV * D * 4u);
        ds4_gpu_tensor *ot2 = ds4_gpu_tensor_alloc((uint64_t)TMAX * HV * D * 4u);
        require_ok(qkv && ga && gb && st && st2 && ot && ot2, "gdn gpu");
        float *qkvh = malloc((size_t)TMAX * conv_dim * 4u);
        float *gah = malloc((size_t)TMAX * HV * 4u);
        float *gbh = malloc((size_t)TMAX * HV * 4u);
        float *sth = malloc((size_t)HV * D * D * 4u);
        require_ok(qkvh && gah && gbh && sth, "gdn host");
        for (uint32_t t = 0; t < TMAX; t++) {
            for (uint32_t h = 0; h < 2u * HK; h++) {
                float ss = 0.0f;
                for (uint32_t d = 0; d < D; d++) {
                    float v = rng_f32(1.0f);
                    qkvh[(size_t)t * conv_dim + h * D + d] = v;
                    ss += v * v;
                }
                float inv = 1.0f / sqrtf(ss + 1e-6f);
                if (h < HK) inv *= 0.0883883476f;
                for (uint32_t d = 0; d < D; d++) qkvh[(size_t)t * conv_dim + h * D + d] *= inv;
            }
            for (uint32_t h = 0; h < HV; h++) {
                for (uint32_t d = 0; d < D; d++)
                    qkvh[(size_t)t * conv_dim + (2u * HK + h) * D + d] = rng_f32(0.5f);
                gah[(size_t)t * HV + h] = 0.80f + 0.19f * (0.5f + rng_f32(0.5f));
                gbh[(size_t)t * HV + h] = 0.05f + 0.35f * (0.5f + rng_f32(0.5f));
            }
        }
        for (size_t i = 0; i < (size_t)HV * D * D; i++) sth[i] = rng_f32(0.05f);
        require_ok(ds4_gpu_tensor_write(qkv, 0, qkvh, (uint64_t)TMAX * conv_dim * 4u) &&
                   ds4_gpu_tensor_write(ga, 0, gah, (uint64_t)TMAX * HV * 4u) &&
                   ds4_gpu_tensor_write(gb, 0, gbh, (uint64_t)TMAX * HV * 4u) &&
                   ds4_gpu_tensor_write(st, 0, sth, (uint64_t)HV * D * D * 4u) &&
                   ds4_gpu_tensor_write(st2, 0, sth, (uint64_t)HV * D * D * 4u), "gdn wr");
        const uint32_t TP = 577u;
        fill_nan_tensor(ot, (uint64_t)TP * HV * D);
        fill_nan_tensor(ot2, (uint64_t)TP * HV * D);
        setenv("DS4_QWEN4_DISABLE_GDN_WY", "1", 1);
        require_ok(ds4_gpu_begin_commands() &&
                   ds4_gpu_qwen4_gdn_scan_tensor(ot, st, qkv, ga, gb, TP, HK, HV, D,
                                                 NULL, 0u, NULL, 0u, NULL, 0u) &&
                   ds4_gpu_end_commands(), "gdn ref");
        unsetenv("DS4_QWEN4_DISABLE_GDN_WY");
        require_ok(ds4_gpu_begin_commands() &&
                   ds4_gpu_qwen4_gdn_scan_tensor(ot2, st2, qkv, ga, gb, TP, HK, HV, D,
                                                 NULL, 0u, NULL, 0u, NULL, 0u) &&
                   ds4_gpu_end_commands(), "gdn wy");
        float *o1h = malloc((size_t)TP * HV * D * 4u), *o2h = malloc((size_t)TP * HV * D * 4u);
        float *s1h = malloc((size_t)HV * D * D * 4u), *s2h = malloc((size_t)HV * D * D * 4u);
        require_ok(o1h && o2h && s1h && s2h &&
                   ds4_gpu_tensor_read(ot, 0, o1h, (uint64_t)TP * HV * D * 4u) &&
                   ds4_gpu_tensor_read(ot2, 0, o2h, (uint64_t)TP * HV * D * 4u) &&
                   ds4_gpu_tensor_read(st, 0, s1h, (uint64_t)HV * D * D * 4u) &&
                   ds4_gpu_tensor_read(st2, 0, s2h, (uint64_t)HV * D * D * 4u), "gdn rd");
        check_close_f32("qwen4_gdn_wy out", o2h, o1h, (uint64_t)TP * HV * D, 5e-3f);
        check_close_f32("qwen4_gdn_wy state", s2h, s1h, (uint64_t)HV * D * D, 5e-3f);
        double omx = 1e-9, omd = 0.0, smx = 1e-9, smd = 0.0;
        for (size_t i = 0; i < (size_t)TP * HV * D; i++) {
            double a = fabs((double)o1h[i]); if (a > omx) omx = a;
            double d = fabs((double)o2h[i] - (double)o1h[i]); if (d > omd) omd = d;
        }
        for (size_t i = 0; i < (size_t)HV * D * D; i++) {
            double a = fabs((double)s1h[i]); if (a > smx) smx = a;
            double d = fabs((double)s2h[i] - (double)s1h[i]); if (d > smd) smd = d;
        }
        free(o1h); free(o2h); free(s1h); free(s2h);
        free(qkvh); free(gah); free(gbh); free(sth);
        require_ok(ds4_gpu_begin_commands() &&
                   ds4_gpu_qwen4_gdn_scan_tensor(ot, st, qkv, ga, gb, 512u, HK, HV, D,
                                                 NULL, 0u, NULL, 0u, NULL, 0u) &&
                   ds4_gpu_end_commands(), "gdn prime");
        const double tw = now_sec();
        do {
            require_ok(ds4_gpu_begin_commands() &&
                       ds4_gpu_qwen4_gdn_scan_tensor(ot, st, qkv, ga, gb, 512u, HK, HV, D,
                                                     NULL, 0u, NULL, 0u, NULL, 0u) &&
                       ds4_gpu_end_commands(), "gdn warm");
        } while ((now_sec() - tw) < 0.05);
        const int r1 = 200;
        double t0 = now_sec();
        require_ok(ds4_gpu_begin_commands(), "gdn1 b");
        for (int i = 0; i < r1; i++)
            require_ok(ds4_gpu_qwen4_gdn_scan_tensor(ot, st, qkv, ga, gb, 1u, HK, HV, D,
                                                     NULL, 0u, NULL, 0u, NULL, 0u), "gdn1");
        require_ok(ds4_gpu_end_commands(), "gdn1 e");
        const double us1 = (now_sec() - t0) * 1e6 / r1;
        const int rp = 8;
        t0 = now_sec();
        require_ok(ds4_gpu_begin_commands(), "gdn512 b");
        for (int i = 0; i < rp; i++)
            require_ok(ds4_gpu_qwen4_gdn_scan_tensor(ot, st, qkv, ga, gb, 512u, HK, HV, D,
                                                     NULL, 0u, NULL, 0u, NULL, 0u), "gdn512");
        require_ok(ds4_gpu_end_commands(), "gdn512 e");
        const double ms512 = (now_sec() - t0) * 1e3 / rp;
        t0 = now_sec();
        require_ok(ds4_gpu_begin_commands(), "gdn2048 b");
        for (int i = 0; i < 4; i++)
            require_ok(ds4_gpu_qwen4_gdn_scan_tensor(ot, st, qkv, ga, gb, 2048u, HK, HV, D,
                                                     NULL, 0u, NULL, 0u, NULL, 0u), "gdn2048");
        require_ok(ds4_gpu_end_commands(), "gdn2048 e");
        const double ms2048 = (now_sec() - t0) * 1e3 / 4.0;
        const double st_bytes = 2.0 * (double)HV * D * D * 4.0;
        const double bw1 = (st_bytes / 1e9) / (us1 * 1e-6);
        printf("PASS qwen4_gdn_scan(HV=32,HK=16,D=128): T1=%.1fus (%.1f GB/s, %.1f%%) | T512=%.2fms | T2048=%.2fms (out_rel=%.2e st_rel=%.2e)\n",
               us1, bw1, 100.0 * bw1 / peak, ms512, ms2048, omd / omx, smd / smx);
        ds4_gpu_tensor_free(qkv); ds4_gpu_tensor_free(ga); ds4_gpu_tensor_free(gb);
        ds4_gpu_tensor_free(st); ds4_gpu_tensor_free(st2); ds4_gpu_tensor_free(ot); ds4_gpu_tensor_free(ot2);
    }
    if (bench_enabled("m5_moe_pf")) {
        const uint32_t E = 512u, K = 16u, IN = 1024u, FF = 1024u, OUT = 1024u, TMAX = 4096u;
        const uint64_t up_rb = (uint64_t)(IN / 32u) * 17u, dn_rb = (uint64_t)(FF / 32u) * 17u;
        const uint64_t up_b = align_up_u64((uint64_t)E * FF * up_rb, 256ull);
        const uint64_t dn_b = align_up_u64((uint64_t)E * OUT * dn_rb, 256ull);
        const uint64_t map_sz = align_up_u64(up_b + dn_b, 65536ull);
        uint8_t *map = mmap(NULL, map_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        require_ok(map != MAP_FAILED, "m5pf mmap");
        fill_mxfp4(map, (uint64_t)E * FF * (IN / 32u));
        fill_mxfp4(map + up_b, (uint64_t)E * OUT * (FF / 32u));
        require_ok(ds4_gpu_set_model_map(map, map_sz), "m5pf map");
        ds4_gpu_tensor *x = ds4_gpu_tensor_alloc((uint64_t)TMAX * IN * 4u);
        ds4_gpu_tensor *sel = ds4_gpu_tensor_alloc((uint64_t)TMAX * K * 4u);
        ds4_gpu_tensor *part = ds4_gpu_tensor_alloc((uint64_t)TMAX * K * OUT * 4u);
        require_ok(x && sel && part, "m5pf gpu");
        int32_t *sh = malloc((size_t)TMAX * K * 4u);
        float *xh = malloc((size_t)TMAX * IN * 4u);
        float *p_ref = malloc((size_t)1024u * K * OUT * 4u);
        float *p_got = malloc((size_t)1024u * K * OUT * 4u);
        require_ok(sh && xh && p_ref && p_got, "m5pf host");
        for (size_t i = 0; i < (size_t)TMAX * IN; i++) xh[i] = rng_f32(0.5f);
        for (uint32_t t = 0; t < TMAX; t++)
            for (uint32_t s = 0; s < K; s++) sh[(size_t)t * K + s] = (int32_t)((t * 7u + s * 31u) % E);
        require_ok(ds4_gpu_tensor_write(x, 0, xh, (uint64_t)TMAX * IN * 4u) &&
                   ds4_gpu_tensor_write(sel, 0, sh, (uint64_t)TMAX * K * 4u), "m5pf wr");
        const char *modes[4] = { "old", "routed64", "routed128", "nax16" };
        const uint32_t ts[3] = { 1024u, 2048u, 4096u };
        for (int ti = 0; ti < 3; ti++) {
            const uint32_t T = ts[ti];
            double ms[4] = {0};
            for (int mi = 0; mi < 4; mi++) {
                setenv("DS4_CORE_MOE_RELU2_NAX_MODE", modes[mi], 1);
                if (ti == 0) fill_nan_tensor(part, (uint64_t)T * K * OUT);
                const double tw = now_sec();
                do {
                    require_ok(ds4_gpu_begin_commands() &&
                               ds4_gpu_core_moe_mm_relu2_bf16_tensor(part, x, sel, NULL, NULL, NULL,
                                   map, map_sz, 0u, up_b, 39u, 39u, E, 0u, E, T, K, IN, FF, OUT, 0.0f) &&
                               ds4_gpu_end_commands(), "m5pf warm");
                } while ((now_sec() - tw) < 0.04);
                if (ti == 0) {
                    require_ok(ds4_gpu_tensor_read(part, 0, mi == 0 ? p_ref : p_got,
                                                   (uint64_t)T * K * OUT * 4u), "m5pf rd");
                    if (mi > 0) check_close_f32(modes[mi], p_got, p_ref, (uint64_t)T * K * OUT, 5e-2f);
                }
                const int rp = 4;
                const double t0 = now_sec();
                require_ok(ds4_gpu_begin_commands(), "m5pf b");
                for (int r = 0; r < rp; r++)
                    require_ok(ds4_gpu_core_moe_mm_relu2_bf16_tensor(part, x, sel, NULL, NULL, NULL,
                                   map, map_sz, 0u, up_b, 39u, 39u, E, 0u, E, T, K, IN, FF, OUT, 0.0f), "m5pf");
                require_ok(ds4_gpu_end_commands(), "m5pf e");
                ms[mi] = (now_sec() - t0) * 1e3 / rp;
            }
            const double fl = 4.0 * (double)T * K * IN * FF;
            printf("PASS m5_moe_pf(T=%u,E=512,K=16): old=%.2fms(%.1fTF) r64=%.2fms(%.1fTF) r128=%.2fms(%.1fTF) n16=%.2fms(%.1fTF)\n",
                   T, ms[0], fl / (ms[0] * 1e9), ms[1], fl / (ms[1] * 1e9),
                   ms[2], fl / (ms[2] * 1e9), ms[3], fl / (ms[3] * 1e9));
        }
        unsetenv("DS4_CORE_MOE_RELU2_NAX_MODE");
        free(sh); free(xh); free(p_ref); free(p_got);
        ds4_gpu_tensor_free(x); ds4_gpu_tensor_free(sel); ds4_gpu_tensor_free(part);
        defer_model_unmap(map, map_sz);
    }
    if (bench_enabled("dsv41_moe_pf")) {
        const uint32_t E = 256u, K = 6u, IN = 4096u, FF = 1536u, OUT = 4096u, T = 2048u;
        const uint64_t g_rb = (uint64_t)(IN / 256u) * 66u, d_rb = (uint64_t)(FF / 256u) * 84u;
        const uint64_t g_b = align_up_u64((uint64_t)E * FF * g_rb, 256ull);
        const uint64_t u_b = g_b;
        const uint64_t d_b = align_up_u64((uint64_t)E * OUT * d_rb, 256ull);
        const uint64_t map_sz = align_up_u64(g_b + u_b + d_b, 65536ull);
        uint8_t *map = mmap(NULL, map_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        require_ok(map != MAP_FAILED, "v41pf mmap");
        fill_iq2xxs(map, (uint64_t)E * FF * (IN / 256u));
        fill_iq2xxs(map + g_b, (uint64_t)E * FF * (IN / 256u));
        fill_q2k(map + g_b + u_b, (uint64_t)E * OUT * (FF / 256u));
        require_ok(ds4_gpu_set_model_map(map, map_sz), "v41pf map");
        ds4_gpu_tensor *x = ds4_gpu_tensor_alloc((uint64_t)T * IN * 4u);
        ds4_gpu_tensor *sel = ds4_gpu_tensor_alloc((uint64_t)T * K * 4u);
        ds4_gpu_tensor *lists = ds4_gpu_tensor_alloc((uint64_t)E * T * 4u);
        ds4_gpu_tensor *counts = ds4_gpu_tensor_alloc((uint64_t)E * 4u);
        ds4_gpu_tensor *mid = ds4_gpu_tensor_alloc((uint64_t)T * K * FF * 4u);
        ds4_gpu_tensor *part = ds4_gpu_tensor_alloc((uint64_t)T * K * OUT * 4u);
        require_ok(x && sel && lists && counts && mid && part, "v41pf gpu");
        int32_t *sh = malloc((size_t)T * K * 4u);
        float *xh = malloc((size_t)T * IN * 4u);
        float *p_ref = malloc((size_t)64u * K * OUT * 4u);
        float *p_got = malloc((size_t)64u * K * OUT * 4u);
        require_ok(sh && xh && p_ref && p_got, "v41pf host");
        for (size_t i = 0; i < (size_t)T * IN; i++) xh[i] = rng_f32(0.5f);
        for (uint32_t t = 0; t < T; t++)
            for (uint32_t s = 0; s < K; s++) sh[(size_t)t * K + s] = (int32_t)((t * 5u + s * 41u) % E);
        require_ok(ds4_gpu_tensor_write(x, 0, xh, (uint64_t)T * IN * 4u) &&
                   ds4_gpu_tensor_write(sel, 0, sh, (uint64_t)T * K * 4u), "v41pf wr");
        double ms_m[2] = {0}, ms_d[2] = {0};
        for (int ri = 0; ri < 2; ri++) {
            setenv("DS4_CORE_MOE_ROUTED_IQ2", ri ? "1" : "0", 1);
            fill_nan_tensor(part, (uint64_t)64u * K * OUT);
            const double tw = now_sec();
            do {
                require_ok(ds4_gpu_begin_commands() &&
                           ds4_gpu_core_moe_build_lists_tensor(lists, counts, sel, T, K, E, T) &&
                           ds4_gpu_core_moe_mm_mid_tensor(mid, x, lists, counts, map, map_sz, 0u, g_b,
                               16u, E, T, K, K, IN, FF, T) &&
                           ds4_gpu_core_moe_mm_down_tensor(part, mid, lists, counts, map, map_sz, g_b + u_b,
                               10u, E, T, K, K, FF, OUT, T) &&
                           ds4_gpu_end_commands(), "v41pf warm");
            } while ((now_sec() - tw) < 0.04);
            require_ok(ds4_gpu_tensor_read(part, 0, ri == 0 ? p_ref : p_got,
                                           (uint64_t)64u * K * OUT * 4u), "v41pf rd");
            if (ri == 1) check_close_f32("dsv41_moe_pf routed", p_got, p_ref, (uint64_t)64u * K * OUT, 5e-2f);
            const int rp = 3;
            double t0 = now_sec();
            require_ok(ds4_gpu_begin_commands(), "v41pf mb");
            for (int r = 0; r < rp; r++)
                require_ok(ds4_gpu_core_moe_mm_mid_tensor(mid, x, lists, counts, map, map_sz, 0u, g_b,
                               16u, E, T, K, K, IN, FF, T), "v41pf mid");
            require_ok(ds4_gpu_end_commands(), "v41pf me");
            ms_m[ri] = (now_sec() - t0) * 1e3 / rp;
            t0 = now_sec();
            require_ok(ds4_gpu_begin_commands(), "v41pf db");
            for (int r = 0; r < rp; r++)
                require_ok(ds4_gpu_core_moe_mm_mid_tensor(mid, x, lists, counts, map, map_sz, 0u, g_b,
                               16u, E, T, K, K, IN, FF, T) &&
                           ds4_gpu_core_moe_mm_down_tensor(part, mid, lists, counts, map, map_sz, g_b + u_b,
                               10u, E, T, K, K, FF, OUT, T), "v41pf both");
            require_ok(ds4_gpu_end_commands(), "v41pf de");
            ms_d[ri] = (now_sec() - t0) * 1e3 / rp - ms_m[ri];
        }
        unsetenv("DS4_CORE_MOE_ROUTED_IQ2");
        const double fl_m = 4.0 * (double)T * K * IN * FF;
        const double fl_d = 2.0 * (double)T * K * FF * OUT;
        printf("PASS dsv41_moe_pf(T=%u,E=256,K=6): def mid=%.2fms(%.1fTF) dn=%.2fms(%.1fTF) tot=%.2fms | routed mid=%.2fms(%.1fTF) dn=%.2fms(%.1fTF) tot=%.2fms\n",
               T, ms_m[0], fl_m / (ms_m[0] * 1e9), ms_d[0], fl_d / (ms_d[0] * 1e9), ms_m[0] + ms_d[0],
               ms_m[1], fl_m / (ms_m[1] * 1e9), ms_d[1], fl_d / (ms_d[1] * 1e9), ms_m[1] + ms_d[1]);
        free(sh); free(xh); free(p_ref); free(p_got);
        ds4_gpu_tensor_free(x); ds4_gpu_tensor_free(sel); ds4_gpu_tensor_free(lists);
        ds4_gpu_tensor_free(counts); ds4_gpu_tensor_free(mid); ds4_gpu_tensor_free(part);
        defer_model_unmap(map, map_sz);
    }
    if (bench_enabled("q38_moe_pf")) {
        const uint32_t E = 512u, K = 10u, IN = 4096u, FF = 1024u, OUT = 4096u, T = 1024u;
        const uint64_t g_rb = (uint64_t)(IN / 256u) * 144u, d_rb = (uint64_t)(FF / 32u) * 17u;
        const uint64_t g_b = align_up_u64((uint64_t)E * FF * g_rb, 256ull);
        const uint64_t u_b = g_b;
        const uint64_t d_b = align_up_u64((uint64_t)E * OUT * d_rb, 256ull);
        const uint64_t map_sz = align_up_u64(g_b + u_b + d_b, 65536ull);
        uint8_t *map = mmap(NULL, map_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        require_ok(map != MAP_FAILED, "q38pf mmap");
        fill_q4k(map, (uint64_t)E * FF * (IN / 256u));
        fill_q4k(map + g_b, (uint64_t)E * FF * (IN / 256u));
        fill_mxfp4(map + g_b + u_b, (uint64_t)E * OUT * (FF / 32u));
        require_ok(ds4_gpu_set_model_map(map, map_sz), "q38pf map");
        ds4_gpu_tensor *x = ds4_gpu_tensor_alloc((uint64_t)T * IN * 4u);
        ds4_gpu_tensor *sel = ds4_gpu_tensor_alloc((uint64_t)T * K * 4u);
        ds4_gpu_tensor *lists = ds4_gpu_tensor_alloc((uint64_t)E * T * 4u);
        ds4_gpu_tensor *counts = ds4_gpu_tensor_alloc((uint64_t)E * 4u);
        ds4_gpu_tensor *mid = ds4_gpu_tensor_alloc((uint64_t)T * K * FF * 4u);
        ds4_gpu_tensor *part = ds4_gpu_tensor_alloc((uint64_t)T * K * OUT * 4u);
        require_ok(x && sel && lists && counts && mid && part, "q38pf gpu");
        int32_t *sh = malloc((size_t)T * K * 4u);
        float *xh = malloc((size_t)T * IN * 4u);
        float *p_ref = malloc((size_t)64u * K * OUT * 4u);
        float *p_got = malloc((size_t)64u * K * OUT * 4u);
        require_ok(sh && xh && p_ref && p_got, "q38pf host");
        for (size_t i = 0; i < (size_t)T * IN; i++) xh[i] = rng_f32(0.5f);
        for (uint32_t t = 0; t < T; t++)
            for (uint32_t s = 0; s < K; s++) sh[(size_t)t * K + s] = (int32_t)((t * 7u + s * 47u) % E);
        require_ok(ds4_gpu_tensor_write(x, 0, xh, (uint64_t)T * IN * 4u) &&
                   ds4_gpu_tensor_write(sel, 0, sh, (uint64_t)T * K * 4u), "q38pf wr");
        double ms_m[2] = {0}, ms_d[2] = {0};
        for (int ri = 0; ri < 2; ri++) {
            setenv("DS4_QWEN4_MOE_MID_ROUTED", ri ? "1" : "0", 1);
            setenv("DS4_QWEN4_MOE_DOWN_ROUTED", ri ? "1" : "0", 1);
            fill_nan_tensor(part, (uint64_t)64u * K * OUT);
            const double tw = now_sec();
            do {
                require_ok(ds4_gpu_begin_commands() &&
                           ds4_gpu_core_moe_build_lists_tensor(lists, counts, sel, T, K, E, T) &&
                           ds4_gpu_core_moe_mm_mid_tensor(mid, x, lists, counts, map, map_sz, 0u, g_b,
                               12u, E, T, K, K, IN, FF, T) &&
                           ds4_gpu_core_moe_mm_down_tensor(part, mid, lists, counts, map, map_sz, g_b + u_b,
                               39u, E, T, K, K, FF, OUT, T) &&
                           ds4_gpu_end_commands(), "q38pf warm");
            } while ((now_sec() - tw) < 0.04);
            require_ok(ds4_gpu_tensor_read(part, 0, ri == 0 ? p_ref : p_got,
                                           (uint64_t)64u * K * OUT * 4u), "q38pf rd");
            if (ri == 1) check_close_f32("q38_moe_pf routed", p_got, p_ref, (uint64_t)64u * K * OUT, 5e-2f);
            const int rp = 3;
            double t0 = now_sec();
            require_ok(ds4_gpu_begin_commands(), "q38pf mb");
            for (int r = 0; r < rp; r++)
                require_ok(ds4_gpu_core_moe_mm_mid_tensor(mid, x, lists, counts, map, map_sz, 0u, g_b,
                               12u, E, T, K, K, IN, FF, T), "q38pf mid");
            require_ok(ds4_gpu_end_commands(), "q38pf me");
            ms_m[ri] = (now_sec() - t0) * 1e3 / rp;
            t0 = now_sec();
            require_ok(ds4_gpu_begin_commands(), "q38pf db");
            for (int r = 0; r < rp; r++)
                require_ok(ds4_gpu_core_moe_mm_mid_tensor(mid, x, lists, counts, map, map_sz, 0u, g_b,
                               12u, E, T, K, K, IN, FF, T) &&
                           ds4_gpu_core_moe_mm_down_tensor(part, mid, lists, counts, map, map_sz, g_b + u_b,
                               39u, E, T, K, K, FF, OUT, T), "q38pf both");
            require_ok(ds4_gpu_end_commands(), "q38pf de");
            ms_d[ri] = (now_sec() - t0) * 1e3 / rp - ms_m[ri];
        }
        unsetenv("DS4_QWEN4_MOE_MID_ROUTED");
        unsetenv("DS4_QWEN4_MOE_DOWN_ROUTED");
        const double fl_m = 4.0 * (double)T * K * IN * FF;
        const double fl_d = 2.0 * (double)T * K * FF * OUT;
        printf("PASS q38_moe_pf(T=%u,E=512,K=10): naxsg mid=%.2fms(%.1fTF) dn=%.2fms(%.1fTF) tot=%.2fms | routed mid=%.2fms(%.1fTF) dn=%.2fms(%.1fTF) tot=%.2fms\n",
               T, ms_m[0], fl_m / (ms_m[0] * 1e9), ms_d[0], fl_d / (ms_d[0] * 1e9), ms_m[0] + ms_d[0],
               ms_m[1], fl_m / (ms_m[1] * 1e9), ms_d[1], fl_d / (ms_d[1] * 1e9), ms_m[1] + ms_d[1]);
        free(sh); free(xh); free(p_ref); free(p_got);
        ds4_gpu_tensor_free(x); ds4_gpu_tensor_free(sel); ds4_gpu_tensor_free(lists);
        ds4_gpu_tensor_free(counts); ds4_gpu_tensor_free(mid); ds4_gpu_tensor_free(part);
        defer_model_unmap(map, map_sz);
    }
    if (bench_enabled("q4_0_draft_head")) {
        const uint32_t IN = 8192u, OUT = 65536u + 7u, R = 7u;
        const uint64_t rb = (uint64_t)(IN / 32u) * 18u;
        const uint64_t wb = (uint64_t)OUT * rb;
        ds4_gpu_tensor *wt = ds4_gpu_tensor_alloc(wb);
        ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc((uint64_t)R * IN * 4u);
        ds4_gpu_tensor *ot = ds4_gpu_tensor_alloc((uint64_t)R * OUT * 4u);
        ds4_gpu_tensor *oref = ds4_gpu_tensor_alloc((uint64_t)OUT * 4u);
        require_ok(wt && xt && ot && oref, "q4dh gpu");
        uint8_t *wh = malloc((size_t)wb);
        float *xh = malloc((size_t)R * IN * 4u);
        float *oh = malloc((size_t)R * OUT * 4u);
        float *rh = malloc((size_t)OUT * 4u);
        require_ok(wh && xh && oh && rh, "q4dh host");
        for (uint64_t b = 0; b < (uint64_t)OUT * (IN / 32u); b++) {
            uint8_t *p = wh + b * 18u;
            p[0] = 0x00; p[1] = 0x24;
            for (int j = 0; j < 16; j++) p[2 + j] = (uint8_t)(((b + (uint64_t)j) * 37u) & 0xffu);
        }
        for (size_t i = 0; i < (size_t)R * IN; i++) xh[i] = rng_f32(0.25f);
        require_ok(ds4_gpu_tensor_write(wt, 0, wh, wb) &&
                   ds4_gpu_tensor_write(xt, 0, xh, (uint64_t)R * IN * 4u), "q4dh wr");
        fill_nan_tensor(ot, (uint64_t)R * OUT);
        const double tw = now_sec();
        do {
            require_ok(ds4_gpu_begin_commands() &&
                       ds4_gpu_core_matmul_q4_0_weights_tensor(ot, wt, IN, OUT, xt, R) &&
                       ds4_gpu_end_commands(), "q4dh warm");
        } while ((now_sec() - tw) < 0.04);
        const int rp = 8;
        const double t0 = now_sec();
        require_ok(ds4_gpu_begin_commands(), "q4dh b");
        for (int r = 0; r < rp; r++)
            require_ok(ds4_gpu_core_matmul_q4_0_weights_tensor(ot, wt, IN, OUT, xt, R), "q4dh");
        require_ok(ds4_gpu_end_commands(), "q4dh e");
        const double ms = (now_sec() - t0) * 1e3 / rp;
        require_ok(ds4_gpu_tensor_read(ot, 0, oh, (uint64_t)R * OUT * 4u), "q4dh rd");
        double max_d = 0.0;
        for (uint32_t row = 0u; row < R; row++) {
            fill_nan_tensor(oref, OUT);
            ds4_gpu_tensor *xv = ds4_gpu_tensor_view(xt, (uint64_t)row * IN * 4u, (uint64_t)IN * 4u);
            require_ok(xv && ds4_gpu_begin_commands() &&
                       ds4_gpu_core_matvec_q4_0_weights_tensor(oref, wt, IN, OUT, xv) &&
                       ds4_gpu_end_commands() &&
                       ds4_gpu_tensor_read(oref, 0, rh, (uint64_t)OUT * 4u), "q4dh ref");
            ds4_gpu_tensor_free(xv);
            check_close_f32("q4_0_draft_head", oh + (size_t)row * OUT, rh, OUT, 5e-2f);
            for (uint32_t c = 0u; c < OUT; c++) {
                double d = fabs((double)oh[(size_t)row * OUT + c] - (double)rh[c]);
                if (d > max_d) max_d = d;
            }
        }
        printf("PASS q4_0_draft_head(8192x%u,R=%u): %.2fms (%.1f GB/s, %.1f%%) max_d=%.2e\n",
               OUT, R, ms, ((double)wb / 1e9) / (ms * 1e-3),
               100.0 * (((double)wb / 1e9) / (ms * 1e-3)) / peak, max_d);
        free(wh); free(xh); free(oh); free(rh);
        ds4_gpu_tensor_free(wt); ds4_gpu_tensor_free(xt);
        ds4_gpu_tensor_free(ot); ds4_gpu_tensor_free(oref);
    }
    if (bench_enabled("glm_split_attn")) {
        const uint32_t NH = 64u, KV = 512u, ROPE = 64u, VD = 256u, NSEL = 2048u, CAP = 2048u, NBLK = 16u;
        const uint64_t row_b = (KV / 32u) * 34u;
        const uint64_t wb = (uint64_t)NH * VD * row_b;
        const uint64_t map_sz = (wb + 65535ull) & ~65535ull;
        uint8_t *wmap = mmap(NULL, map_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        require_ok(wmap != MAP_FAILED, "glm_sa map");
        for (uint32_t r = 0; r < NH * VD; r++) {
            uint8_t *row = wmap + (uint64_t)r * row_b;
            for (uint32_t b = 0; b < KV / 32u; b++) {
                uint16_t d = f32_to_f16(0.01f);
                memcpy(row + b * 34u, &d, 2);
                for (uint32_t j = 0; j < 32u; j++) row[b * 34u + 2u + j] = (uint8_t)(int8_t)((int)((r + b + j) % 15u) - 7);
            }
        }
        require_ok(ds4_gpu_set_model_map(wmap, map_sz), "glm_sa reg");
        ds4_gpu_tensor *heads = ds4_gpu_tensor_alloc((uint64_t)NH * VD * 4u);
        ds4_gpu_tensor *plora = ds4_gpu_tensor_alloc((uint64_t)NBLK * NH * KV * 4u);
        ds4_gpu_tensor *pms = ds4_gpu_tensor_alloc((uint64_t)NBLK * NH * 2u * 4u);
        ds4_gpu_tensor *q = ds4_gpu_tensor_alloc((uint64_t)NH * (128u + ROPE) * 4u);
        ds4_gpu_tensor *qk = ds4_gpu_tensor_alloc((uint64_t)NH * KV * 4u);
        ds4_gpu_tensor *kv = ds4_gpu_tensor_alloc((uint64_t)CAP * KV * 2u);
        ds4_gpu_tensor *kr = ds4_gpu_tensor_alloc((uint64_t)CAP * ROPE * 2u);
        ds4_gpu_tensor *sel = ds4_gpu_tensor_alloc((uint64_t)NSEL * 4u);
        require_ok(heads && plora && pms && q && qk && kv && kr && sel, "glm_sa gpu");
        int32_t *sh = malloc((size_t)NSEL * 4u);
        uint16_t *kvh = malloc((size_t)CAP * KV * 2u);
        uint16_t *krh = malloc((size_t)CAP * ROPE * 2u);
        require_ok(sh && kvh && krh, "glm_sa sh");
        for (uint32_t i = 0; i < NSEL; i++) sh[i] = (int32_t)i;
        for (size_t i = 0; i < (size_t)CAP * KV; i++) kvh[i] = f32_to_f16(rng_f32(0.25f));
        for (size_t i = 0; i < (size_t)CAP * ROPE; i++) krh[i] = f32_to_f16(rng_f32(0.25f));
        require_ok(ds4_gpu_tensor_fill_f32(q, 0.05f, NH * (128u + ROPE)) &&
                   ds4_gpu_tensor_fill_f32(qk, 0.05f, NH * KV) &&
                   ds4_gpu_tensor_write(kv, 0, kvh, (uint64_t)CAP * KV * 2u) &&
                   ds4_gpu_tensor_write(kr, 0, krh, (uint64_t)CAP * ROPE * 2u) &&
                   ds4_gpu_tensor_write(sel, 0, sh, (uint64_t)NSEL * 4u), "glm_sa wr");
        free(kvh); free(krh);
        {
            float *h_sc = malloc((size_t)NH * VD * 4u), *h_nx = malloc((size_t)NH * VD * 4u);
            require_ok(h_sc && h_nx, "glm_sa cmp host");
            const char *prev_en = getenv("DS4_METAL_ENABLE_GLM_SPLIT_NAX");
            char prev_en_buf[16] = {0};
            if (prev_en) snprintf(prev_en_buf, sizeof(prev_en_buf), "%s", prev_en);
            fill_nan_tensor(heads, (uint64_t)NH * VD);
            setenv("DS4_METAL_DISABLE_GLM_SPLIT_NAX", "1", 1);
            require_ok(ds4_gpu_begin_commands() &&
                       ds4_gpu_glm_attention_indexed_decode_split_group8_typed_tensor(
                           heads, plora, pms, q, qk, kv, kr, wmap, map_sz, 0u, 8u,
                           sel, NSEL - 1u, true, CAP, true, NH, KV, 128u, ROPE, VD, 4096u, 128u, NBLK,
                           1e6f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f) &&
                       ds4_gpu_end_commands() &&
                       ds4_gpu_tensor_read(heads, 0, h_sc, (uint64_t)NH * VD * 4u), "glm_sa sc");
            unsetenv("DS4_METAL_DISABLE_GLM_SPLIT_NAX");
            fill_nan_tensor(heads, (uint64_t)NH * VD);
            setenv("DS4_METAL_ENABLE_GLM_SPLIT_NAX", "1", 1);
            require_ok(ds4_gpu_begin_commands() &&
                       ds4_gpu_glm_attention_indexed_decode_split_group8_typed_tensor(
                           heads, plora, pms, q, qk, kv, kr, wmap, map_sz, 0u, 8u,
                           sel, NSEL - 1u, true, CAP, true, NH, KV, 128u, ROPE, VD, 4096u, 128u, NBLK,
                           1e6f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f) &&
                       ds4_gpu_end_commands() &&
                       ds4_gpu_tensor_read(heads, 0, h_nx, (uint64_t)NH * VD * 4u), "glm_sa nx");
            if (prev_en) setenv("DS4_METAL_ENABLE_GLM_SPLIT_NAX", prev_en_buf, 1);
            else unsetenv("DS4_METAL_ENABLE_GLM_SPLIT_NAX");
            double max_sc = 0.0;
            for (size_t i = 0; i < (size_t)NH * VD; i++) {
                double a = fabs((double)h_sc[i]);
                if (a > max_sc) max_sc = a;
            }
            require_ok(max_sc > 1e-4, "glm_sa non-zero");
            check_close_f32("glm_split_attn nax", h_nx, h_sc, (uint64_t)NH * VD, 5e-3f);
            free(h_sc); free(h_nx);
        }
        const double tw = now_sec();
        do {
            require_ok(ds4_gpu_begin_commands(), "glm_sa warm b");
            for (int w = 0; w < 16; w++) {
                require_ok(ds4_gpu_glm_attention_indexed_decode_split_group8_typed_tensor(
                               heads, plora, pms, q, qk, kv, kr, wmap, map_sz, 0u, 8u,
                               sel, NSEL, true, CAP, true, NH, KV, 128u, ROPE, VD, 4096u, 128u, NBLK,
                               1e6f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f), "glm_sa warm");
            }
            require_ok(ds4_gpu_end_commands(), "glm_sa warm e");
        } while ((now_sec() - tw) < 0.15);
        const int rp = 40;
        const double t0 = now_sec();
        require_ok(ds4_gpu_begin_commands(), "glm_sa b");
        for (int i = 0; i < rp; i++) {
            require_ok(ds4_gpu_glm_attention_indexed_decode_split_group8_typed_tensor(
                           heads, plora, pms, q, qk, kv, kr, wmap, map_sz, 0u, 8u,
                           sel, NSEL, true, CAP, true, NH, KV, 128u, ROPE, VD, 4096u, 128u, NBLK,
                           1e6f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f), "glm_sa run");
        }
        require_ok(ds4_gpu_end_commands(), "glm_sa e");
        const double us = (now_sec() - t0) * 1e6 / rp;
        const double bytes = (double)wb + (double)NSEL * (KV + ROPE) * 2.0;
        const double gbs = (bytes / 1e9) / (us * 1e-6);
        printf("PASS glm_split_attn(H=64,K=2048,Q8_0): %.1fus (%.1f GB/s, %.1f%%)\n",
               us, gbs, 100.0 * gbs / peak);
        free(sh);
        ds4_gpu_tensor_free(heads); ds4_gpu_tensor_free(plora); ds4_gpu_tensor_free(pms);
        ds4_gpu_tensor_free(q); ds4_gpu_tensor_free(qk); ds4_gpu_tensor_free(kv);
        ds4_gpu_tensor_free(kr); ds4_gpu_tensor_free(sel);
        defer_model_unmap(wmap, map_sz);
    }
    if (bench_enabled("gqa_sparse_dec")) {
        const uint32_t D = 256u, TOPK = 2048u, CAP = 4096u, MAX_T = 4u, MAX_H = 24u;
        const float sc = 1.0f / sqrtf((float)D);
        ds4_gpu_tensor *k_t = ds4_gpu_tensor_alloc((uint64_t)CAP * 2u * D * 2u);
        ds4_gpu_tensor *v_t = ds4_gpu_tensor_alloc((uint64_t)CAP * 2u * D * 2u);
        ds4_gpu_tensor *q_t = ds4_gpu_tensor_alloc((uint64_t)MAX_T * MAX_H * D * 4u);
        ds4_gpu_tensor *g_t = ds4_gpu_tensor_alloc((uint64_t)MAX_T * MAX_H * D * 4u);
        ds4_gpu_tensor *o_ref = ds4_gpu_tensor_alloc((uint64_t)MAX_T * MAX_H * D * 4u);
        ds4_gpu_tensor *o_got = ds4_gpu_tensor_alloc((uint64_t)MAX_T * MAX_H * D * 4u);
        ds4_gpu_tensor *sel = ds4_gpu_tensor_alloc((uint64_t)MAX_T * TOPK * 4u);
        ds4_gpu_tensor *nsel = ds4_gpu_tensor_alloc((uint64_t)MAX_T * 4u);
        ds4_gpu_tensor *part = ds4_gpu_tensor_alloc(ds4_gpu_core_gqa_attn_part_floats(MAX_T, MAX_H, D) * 4u);
        require_ok(k_t && v_t && q_t && g_t && o_ref && o_got && sel && nsel && part, "gqasd gpu");
        uint16_t *kh = malloc((size_t)CAP * 2u * D * 2u), *vh = malloc((size_t)CAP * 2u * D * 2u);
        float *qh = malloc((size_t)MAX_T * MAX_H * D * 4u), *gh = malloc((size_t)MAX_T * MAX_H * D * 4u);
        float *rh = malloc((size_t)MAX_T * MAX_H * D * 4u), *oh = malloc((size_t)MAX_T * MAX_H * D * 4u);
        int32_t *sh = malloc((size_t)MAX_T * TOPK * 4u);
        uint32_t *nh = malloc((size_t)MAX_T * 4u);
        require_ok(kh && vh && qh && gh && rh && oh && sh && nh, "gqasd host");
        for (size_t i = 0; i < (size_t)CAP * 2u * D; i++) {
            kh[i] = f32_to_f16(rng_f32(0.25f));
            vh[i] = f32_to_f16(rng_f32(0.25f));
        }
        for (size_t i = 0; i < (size_t)MAX_T * MAX_H * D; i++) {
            qh[i] = rng_f32(0.25f);
            gh[i] = rng_f32(1.0f);
        }
        for (uint32_t t = 0; t < MAX_T; t++) {
            nh[t] = TOPK;
            for (uint32_t k = 0; k < TOPK; k++) sh[(size_t)t * TOPK + k] = (int32_t)((k * 2u) % CAP);
        }
        require_ok(ds4_gpu_tensor_write(k_t, 0, kh, (uint64_t)CAP * 2u * D * 2u) &&
                   ds4_gpu_tensor_write(v_t, 0, vh, (uint64_t)CAP * 2u * D * 2u) &&
                   ds4_gpu_tensor_write(q_t, 0, qh, (uint64_t)MAX_T * MAX_H * D * 4u) &&
                   ds4_gpu_tensor_write(g_t, 0, gh, (uint64_t)MAX_T * MAX_H * D * 4u) &&
                   ds4_gpu_tensor_write(sel, 0, sh, (uint64_t)MAX_T * TOPK * 4u) &&
                   ds4_gpu_tensor_write(nsel, 0, nh, (uint64_t)MAX_T * 4u), "gqasd wr");
        const struct { const char *name; uint32_t H, Hkv; } cfgs[2] = {
            { "m5_16h", 16u, 1u }, { "q38_24h", 24u, 2u }
        };
        for (int ci = 0; ci < 2; ci++) {
            const uint32_t H = cfgs[ci].H, Hkv = cfgs[ci].Hkv;
            fill_nan_tensor(o_ref, (uint64_t)MAX_T * H * D);
            setenv("DS4_METAL_DISABLE_GQA_SEL_NAX", "1", 1);
            require_ok(ds4_gpu_begin_commands() &&
                       ds4_gpu_core_gqa_attn_tensor(o_ref, q_t, g_t, k_t, v_t, sel, nsel, part,
                                                    MAX_T, H, Hkv, D, CAP - MAX_T, true, TOPK, sc, 0u, 0u) &&
                       ds4_gpu_end_commands() &&
                       ds4_gpu_tensor_read(o_ref, 0, rh, (uint64_t)MAX_T * H * D * 4u), "gqasd ref");
            const double tw0 = now_sec();
            do {
                require_ok(ds4_gpu_begin_commands() &&
                           ds4_gpu_core_gqa_attn_tensor(o_ref, q_t, g_t, k_t, v_t, sel, nsel, part,
                                                        1u, H, Hkv, D, CAP - 1u, true, TOPK, sc, 0u, 0u) &&
                           ds4_gpu_end_commands(), "gqasd wold");
            } while ((now_sec() - tw0) < 0.03);
            const int rp = 40;
            double t0 = now_sec();
            require_ok(ds4_gpu_begin_commands(), "gqasd old b");
            for (int i = 0; i < rp; i++)
                require_ok(ds4_gpu_core_gqa_attn_tensor(o_ref, q_t, g_t, k_t, v_t, sel, nsel, part,
                                                        1u, H, Hkv, D, CAP - 1u, true, TOPK, sc, 0u, 0u), "gqasd old");
            require_ok(ds4_gpu_end_commands(), "gqasd old e");
            const double us_old1 = (now_sec() - t0) * 1e6 / rp;
            unsetenv("DS4_METAL_DISABLE_GQA_SEL_NAX");
            fill_nan_tensor(o_got, (uint64_t)MAX_T * H * D);
            require_ok(ds4_gpu_begin_commands() &&
                       ds4_gpu_core_gqa_attn_tensor(o_got, q_t, g_t, k_t, v_t, sel, nsel, part,
                                                    MAX_T, H, Hkv, D, CAP - MAX_T, true, TOPK, sc, 0u, 0u) &&
                       ds4_gpu_end_commands() &&
                       ds4_gpu_tensor_read(o_got, 0, oh, (uint64_t)MAX_T * H * D * 4u), "gqasd got");
            check_close_f32(cfgs[ci].name, oh, rh, (uint64_t)MAX_T * H * D, 5e-3f);
            double max_d = 0.0;
            for (size_t i = 0; i < (size_t)MAX_T * H * D; i++) {
                double d = fabs((double)oh[i] - (double)rh[i]);
                if (d > max_d) max_d = d;
            }
            const double tw1 = now_sec();
            do {
                require_ok(ds4_gpu_begin_commands() &&
                           ds4_gpu_core_gqa_attn_tensor(o_got, q_t, g_t, k_t, v_t, sel, nsel, part,
                                                        1u, H, Hkv, D, CAP - 1u, true, TOPK, sc, 0u, 0u) &&
                           ds4_gpu_end_commands(), "gqasd wnew");
            } while ((now_sec() - tw1) < 0.03);
            t0 = now_sec();
            require_ok(ds4_gpu_begin_commands(), "gqasd new b");
            for (int i = 0; i < rp; i++)
                require_ok(ds4_gpu_core_gqa_attn_tensor(o_got, q_t, g_t, k_t, v_t, sel, nsel, part,
                                                        1u, H, Hkv, D, CAP - 1u, true, TOPK, sc, 0u, 0u), "gqasd new");
            require_ok(ds4_gpu_end_commands(), "gqasd new e");
            const double us_new1 = (now_sec() - t0) * 1e6 / rp;
            t0 = now_sec();
            require_ok(ds4_gpu_begin_commands(), "gqasd new4 b");
            for (int i = 0; i < rp; i++)
                require_ok(ds4_gpu_core_gqa_attn_tensor(o_got, q_t, g_t, k_t, v_t, sel, nsel, part,
                                                        MAX_T, H, Hkv, D, CAP - MAX_T, true, TOPK, sc, 0u, 0u), "gqasd new4");
            require_ok(ds4_gpu_end_commands(), "gqasd new4 e");
            const double us_new4 = (now_sec() - t0) * 1e6 / rp;
            printf("PASS gqa_sparse_dec(%s,K=2048): T1 old=%.1fus -> nax=%.1fus (%.2fx) | T4 nax=%.1fus max_d=%.2e\n",
                   cfgs[ci].name, us_old1, us_new1, us_old1 / us_new1, us_new4, max_d);
        }
        free(kh); free(vh); free(qh); free(gh); free(rh); free(oh); free(sh); free(nh);
        ds4_gpu_tensor_free(k_t); ds4_gpu_tensor_free(v_t); ds4_gpu_tensor_free(q_t);
        ds4_gpu_tensor_free(g_t); ds4_gpu_tensor_free(o_ref); ds4_gpu_tensor_free(o_got);
        ds4_gpu_tensor_free(sel); ds4_gpu_tensor_free(nsel); ds4_gpu_tensor_free(part);
    }
}

static void test_m4_inter_cb_ordering(void) {
    const uint32_t N = 131072u;
    const uint64_t bytes = (uint64_t)N * sizeof(float);
    float *h0 = malloc(bytes), *h1 = malloc(bytes), *got = malloc(bytes);
    require_ok(h0 && h1 && got, "m4_flush alloc");
    for (uint32_t i = 0; i < N; i++) {
        h0[i] = 1.0f + (float)(i & 15u);
        h1[i] = 0.5f;
    }
    ds4_gpu_tensor *a = ds4_gpu_tensor_alloc(bytes);
    ds4_gpu_tensor *b = ds4_gpu_tensor_alloc(bytes);
    ds4_gpu_tensor *inc = ds4_gpu_tensor_alloc(bytes);
    require_ok(a && b && inc &&
               ds4_gpu_tensor_write(a, 0, h0, bytes) &&
               ds4_gpu_tensor_write(inc, 0, h1, bytes), "m4_flush init");
    require_ok(ds4_gpu_begin_commands(), "m4_flush begin");
    for (int step = 0; step < 40; step++) {
        require_ok(ds4_gpu_add_tensor(b, a, inc, N) &&
                   ds4_gpu_flush_commands() &&
                   ds4_gpu_add_tensor(a, b, inc, N) &&
                   ds4_gpu_flush_commands(), "m4_flush step");
    }
    require_ok(ds4_gpu_end_commands() && ds4_gpu_tensor_read(a, 0, got, bytes), "m4_flush end");
    for (uint32_t i = 0; i < N; i++) {
        const float want = h0[i] + 40.0f;
        if (fabsf(got[i] - want) > 1e-4f) {
            fprintf(stderr, "FAIL m4_flush i=%u got=%g want=%g\n", i, got[i], want);
            exit(1);
        }
    }
    free(h0); free(h1); free(got);
    ds4_gpu_tensor_free(a); ds4_gpu_tensor_free(b); ds4_gpu_tensor_free(inc);
    printf("PASS m4_flush: 80 flushed inter-CB dependent dispatches exact\n");
}

static void test_wave8_roofline(void) {
    const double peak = peak_bw_gbs();
    if (bench_enabled("wave8_q8_nsg")) {
        const struct { const char *name; uint32_t in_d, out_d; } shapes[] = {
            {"512x4096",   512u, 4096u},
            {"640x2560",   640u, 2560u},
            {"1536x4096", 1536u, 4096u},
            {"2560x5120", 2560u, 5120u},
            {"3072x3072", 3072u, 3072u},
            {"4096x4096", 4096u, 4096u},
        };
        const uint32_t NBUF = 16u;
        const uint64_t max_mat = 5120ull * (4096u / 32u) * 34ull;
        const uint64_t stride = align_up_u64(max_mat, (uint64_t)getpagesize());
        const uint64_t map_sz = align_up_u64(stride * NBUF, 65536ull);
        uint8_t *map = mmap(NULL, map_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        require_ok(map != MAP_FAILED, "w8q8 mmap");
        for (uint32_t b = 0; b < NBUF; b++) fill_q8_0(map + b * stride, 5120ull * (4096u / 32u));
        require_ok(ds4_gpu_set_model_map(map, map_sz), "w8q8 map");
        float *xh = malloc(10240u * sizeof(float));
        require_ok(xh != NULL, "w8q8 xh");
        for (uint32_t i = 0; i < 10240u; i++) xh[i] = rng_f32(0.5f);
        ds4_gpu_tensor *x = ds4_gpu_tensor_alloc(10240u * sizeof(float));
        ds4_gpu_tensor *o = ds4_gpu_tensor_alloc(5120u * sizeof(float));
        require_ok(x && o && ds4_gpu_tensor_write(x, 0, xh, 10240u * sizeof(float)), "w8q8 io");
        const char *nsgs[3] = {"1", "2", "4"};
        for (size_t si = 0; si < sizeof(shapes) / sizeof(shapes[0]); si++) {
            const uint32_t IN = shapes[si].in_d, OUT = shapes[si].out_d;
            const uint64_t bytes = (uint64_t)OUT * (IN / 32u) * 34ull;
            double us[3] = {0}, bw[3] = {0};
            for (int ni = 0; ni < 3; ni++) {
                setenv("DS4_METAL_Q8_MV_NSG", nsgs[ni], 1);
                const double tw = now_sec();
                do {
                    require_ok(ds4_gpu_begin_commands(), "w8q8 wb");
                    for (uint32_t b = 0; b < NBUF; b++)
                        require_ok(ds4_gpu_matmul_q8_0_tensor(o, map, map_sz, b * stride, IN, OUT, x, 1u), "w8q8 w");
                    require_ok(ds4_gpu_end_commands(), "w8q8 we");
                } while ((now_sec() - tw) < 0.03);
                const int reps = 48;
                const double t0 = now_sec();
                require_ok(ds4_gpu_begin_commands(), "w8q8 b");
                for (int r = 0; r < reps; r++)
                    require_ok(ds4_gpu_matmul_q8_0_tensor(o, map, map_sz, (uint64_t)(r % (int)NBUF) * stride,
                                                          IN, OUT, x, 1u), "w8q8 r");
                require_ok(ds4_gpu_end_commands(), "w8q8 e");
                us[ni] = (now_sec() - t0) * 1e6 / reps;
                bw[ni] = ((double)bytes / 1e9) / (us[ni] * 1e-6);
            }
            printf("PASS w8_q8_nsg(%s): nsg1=%.1fus(%.0fGB/s,%.1f%%) | nsg2=%.1fus(%.0fGB/s,%.1f%%) | nsg4=%.1fus(%.0fGB/s,%.1f%%)\n",
                   shapes[si].name,
                   us[0], bw[0], 100.0 * bw[0] / peak,
                   us[1], bw[1], 100.0 * bw[1] / peak,
                   us[2], bw[2], 100.0 * bw[2] / peak);
        }
        unsetenv("DS4_METAL_Q8_MV_NSG");
        ds4_gpu_tensor *jo[4];
        for (int k = 0; k < 4; k++) {
            jo[k] = ds4_gpu_tensor_alloc(2048u * sizeof(float));
            require_ok(jo[k] != NULL, "w8j o");
        }
        const uint32_t JIN = 4096u, JOUT[4] = {2048u, 1024u, 1024u, 512u};
        const uint64_t jbytes = (uint64_t)(JOUT[0] + JOUT[1] + JOUT[2] + JOUT[3]) * (JIN / 32u) * 34ull;
        for (int ni = 0; ni < 2; ni++) {
            setenv("DS4_METAL_Q8_MV_NSG", ni == 0 ? "2" : "4", 1);
            double us_join = 0.0, us_conc = 0.0;
            for (int mode = 0; mode < 2; mode++) {
                const double tw = now_sec();
                do {
                    require_ok(ds4_gpu_begin_commands(), "w8j wb");
                    for (uint32_t b = 0; b < 8u; b++) {
                        ds4_gpu_matvec_join_item it[4];
                        uint64_t off = b * stride;
                        for (int k = 0; k < 4; k++) {
                            it[k] = (ds4_gpu_matvec_join_item){jo[k], off, 8u, JOUT[k], x};
                            off += (uint64_t)JOUT[k] * (JIN / 32u) * 34ull;
                        }
                        if (mode == 0) {
                            require_ok(ds4_gpu_matmul_join_decode_tensor(it, 4, map, map_sz, JIN, x), "w8j w0");
                        } else {
                            int cg = ds4_gpu_concurrent_group_begin();
                            for (int k = 0; k < 4; k++)
                                require_ok(ds4_gpu_matmul_q8_0_tensor(it[k].out, map, map_sz, it[k].weight_offset,
                                                                      JIN, JOUT[k], x, 1u), "w8j w1");
                            ds4_gpu_concurrent_group_end(cg);
                        }
                    }
                    require_ok(ds4_gpu_end_commands(), "w8j we");
                } while ((now_sec() - tw) < 0.03);
                const int reps = 32;
                const double t0 = now_sec();
                require_ok(ds4_gpu_begin_commands(), "w8j b");
                for (int r = 0; r < reps; r++) {
                    ds4_gpu_matvec_join_item it[4];
                    uint64_t off = (uint64_t)(r % (int)NBUF) * stride;
                    for (int k = 0; k < 4; k++) {
                        it[k] = (ds4_gpu_matvec_join_item){jo[k], off, 8u, JOUT[k], x};
                        off += (uint64_t)JOUT[k] * (JIN / 32u) * 34ull;
                    }
                    if (mode == 0) {
                        require_ok(ds4_gpu_matmul_join_decode_tensor(it, 4, map, map_sz, JIN, x), "w8j r0");
                    } else {
                        int cg = ds4_gpu_concurrent_group_begin();
                        for (int k = 0; k < 4; k++)
                            require_ok(ds4_gpu_matmul_q8_0_tensor(it[k].out, map, map_sz, it[k].weight_offset,
                                                                  JIN, JOUT[k], x, 1u), "w8j r1");
                        ds4_gpu_concurrent_group_end(cg);
                    }
                }
                require_ok(ds4_gpu_end_commands(), "w8j e");
                if (mode == 0) us_join = (now_sec() - t0) * 1e6 / reps;
                else us_conc = (now_sec() - t0) * 1e6 / reps;
            }
            const double bwj = ((double)jbytes / 1e9) / (us_join * 1e-6);
            const double bwc = ((double)jbytes / 1e9) / (us_conc * 1e-6);
            printf("PASS w8_join4(nsg=%s,4096->4608): join4=%.1fus(%.0fGB/s,%.1f%%) | conc4=%.1fus(%.0fGB/s,%.1f%%)\n",
                   ni == 0 ? "2" : "4", us_join, bwj, 100.0 * bwj / peak, us_conc, bwc, 100.0 * bwc / peak);
        }
        unsetenv("DS4_METAL_Q8_MV_NSG");
        for (int k = 0; k < 4; k++) ds4_gpu_tensor_free(jo[k]);
        const uint32_t FIN = 10240u, FOUT = 320u;
        const uint64_t fbytes = (uint64_t)FIN * FOUT * 2ull;
        double fus[2] = {0}, fbw[2] = {0};
        for (int ni = 0; ni < 2; ni++) {
            setenv("DS4_METAL_PLAIN_MV_NR0", ni == 0 ? "1" : "2", 1);
            const double tw = now_sec();
            do {
                require_ok(ds4_gpu_begin_commands(), "w8f16 wb");
                for (uint32_t b = 0; b < NBUF; b++)
                    require_ok(ds4_gpu_matmul_f16_tensor(o, map, map_sz, b * stride, FIN, FOUT, x, 1u), "w8f16 w");
                require_ok(ds4_gpu_end_commands(), "w8f16 we");
            } while ((now_sec() - tw) < 0.03);
            const int reps = 48;
            const double t0 = now_sec();
            require_ok(ds4_gpu_begin_commands(), "w8f16 b");
            for (int r = 0; r < reps; r++)
                require_ok(ds4_gpu_matmul_f16_tensor(o, map, map_sz, (uint64_t)(r % (int)NBUF) * stride,
                                                     FIN, FOUT, x, 1u), "w8f16 r");
            require_ok(ds4_gpu_end_commands(), "w8f16 e");
            fus[ni] = (now_sec() - t0) * 1e6 / reps;
            fbw[ni] = ((double)fbytes / 1e9) / (fus[ni] * 1e-6);
        }
        unsetenv("DS4_METAL_PLAIN_MV_NR0");
        printf("PASS w8_f16_hcdown(10240->320): nr0=1 %.1fus(%.0fGB/s,%.1f%%) | nr0=2 %.1fus(%.0fGB/s,%.1f%%)\n",
               fus[0], fbw[0], 100.0 * fbw[0] / peak, fus[1], fbw[1], 100.0 * fbw[1] / peak);
        free(xh);
        ds4_gpu_tensor_free(x); ds4_gpu_tensor_free(o);
        defer_model_unmap(map, map_sz);
    }
    if (bench_enabled("wave8_glm_kda")) {
        const uint32_t H = 32u, D = 128u, T = 4096u, C = H * D;
        const uint64_t w_conv_b = align_up_u64((uint64_t)C * 4u * sizeof(float), 256ull);
        const uint64_t w_alog_b = align_up_u64((uint64_t)H * sizeof(float), 256ull);
        const uint64_t w_dt_b   = align_up_u64((uint64_t)C * sizeof(float), 256ull);
        const uint64_t w_norm_b = align_up_u64((uint64_t)D * sizeof(float), 256ull);
        const uint64_t off_qc = 0u, off_kc = w_conv_b, off_vc = 2u * w_conv_b;
        const uint64_t off_al = 3u * w_conv_b, off_dt = off_al + w_alog_b, off_nm = off_dt + w_dt_b;
        const uint64_t map_sz = align_up_u64(off_nm + w_norm_b, 65536ull);
        uint8_t *map = mmap(NULL, map_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        require_ok(map != MAP_FAILED, "w8kda mmap");
        float *wf = (float *)map;
        for (size_t i = 0; i < (off_nm + w_norm_b) / 4u; i++) wf[i] = rng_f32(0.15f);
        for (uint32_t i = 0; i < H; i++) ((float *)(map + off_al))[i] = -1.5f + 0.1f * rng_f32(1.0f);
        for (uint32_t i = 0; i < D; i++) ((float *)(map + off_nm))[i] = 1.0f + 0.1f * rng_f32(1.0f);
        require_ok(ds4_gpu_set_model_map(map, map_sz), "w8kda map");
        const uint64_t tok_b = (uint64_t)T * C * sizeof(float);
        const uint64_t st_b  = (uint64_t)H * D * D * sizeof(float);
        const uint64_t cs_b  = (uint64_t)3u * C * 3u * sizeof(float);
        ds4_gpu_tensor *q = ds4_gpu_tensor_alloc(tok_b), *k = ds4_gpu_tensor_alloc(tok_b);
        ds4_gpu_tensor *v = ds4_gpu_tensor_alloc(tok_b), *rg = ds4_gpu_tensor_alloc(tok_b);
        ds4_gpu_tensor *og = ds4_gpu_tensor_alloc(tok_b), *rb = ds4_gpu_tensor_alloc((uint64_t)T * H * 4u);
        ds4_gpu_tensor *cs0 = ds4_gpu_tensor_alloc(cs_b), *cs1 = ds4_gpu_tensor_alloc(cs_b);
        ds4_gpu_tensor *st0 = ds4_gpu_tensor_alloc(st_b), *st1 = ds4_gpu_tensor_alloc(st_b);
        ds4_gpu_tensor *o0 = ds4_gpu_tensor_alloc(tok_b), *o1 = ds4_gpu_tensor_alloc(tok_b);
        require_ok(q && k && v && rg && og && rb && cs0 && cs1 && st0 && st1 && o0 && o1, "w8kda gpu");
        float *tmp = malloc(tok_b);
        float *ref_o = malloc(tok_b), *got_o = malloc(tok_b);
        float *ref_s = malloc(st_b), *got_s = malloc(st_b);
        require_ok(tmp && ref_o && got_o && ref_s && got_s, "w8kda host");
        for (size_t i = 0; i < (size_t)T * C; i++) tmp[i] = rng_f32(0.3f);
        require_ok(ds4_gpu_tensor_write(q, 0, tmp, tok_b), "w8kda q");
        for (size_t i = 0; i < (size_t)T * C; i++) tmp[i] = rng_f32(0.3f);
        require_ok(ds4_gpu_tensor_write(k, 0, tmp, tok_b), "w8kda k");
        for (size_t i = 0; i < (size_t)T * C; i++) tmp[i] = rng_f32(0.3f);
        require_ok(ds4_gpu_tensor_write(v, 0, tmp, tok_b), "w8kda v");
        for (size_t i = 0; i < (size_t)T * C; i++) tmp[i] = -0.5f + rng_f32(0.5f);
        require_ok(ds4_gpu_tensor_write(rg, 0, tmp, tok_b), "w8kda rg");
        for (size_t i = 0; i < (size_t)T * C; i++) tmp[i] = rng_f32(0.5f);
        require_ok(ds4_gpu_tensor_write(og, 0, tmp, tok_b), "w8kda og");
        for (size_t i = 0; i < (size_t)T * H; i++) tmp[i] = rng_f32(0.5f);
        require_ok(ds4_gpu_tensor_write(rb, 0, tmp, (uint64_t)T * H * 4u), "w8kda rb");
        require_ok(ds4_gpu_tensor_fill_f32(cs0, 0.0f, 3u * C * 3u) &&
                   ds4_gpu_tensor_fill_f32(cs1, 0.0f, 3u * C * 3u) &&
                   ds4_gpu_tensor_fill_f32(st0, 0.0f, H * D * D) &&
                   ds4_gpu_tensor_fill_f32(st1, 0.0f, H * D * D), "w8kda zero");
        setenv("DS4_GLM53_DISABLE_KDA_WY", "1", 1);
        require_ok(ds4_gpu_begin_commands() &&
                   ds4_gpu_glm53_kda_prefill(o0, NULL, cs0, st0, q, k, v, rg, rb, og,
                       map, map_sz, off_qc, off_kc, off_vc, off_al, off_dt, off_nm, H, T, -5.0f, 1e-5f) &&
                   ds4_gpu_end_commands() &&
                   ds4_gpu_tensor_read(o0, 0, ref_o, tok_b) &&
                   ds4_gpu_tensor_read(st0, 0, ref_s, st_b), "w8kda ref");
        unsetenv("DS4_GLM53_DISABLE_KDA_WY");
        require_ok(ds4_gpu_begin_commands() &&
                   ds4_gpu_glm53_kda_prefill(o1, NULL, cs1, st1, q, k, v, rg, rb, og,
                       map, map_sz, off_qc, off_kc, off_vc, off_al, off_dt, off_nm, H, T, -5.0f, 1e-5f) &&
                   ds4_gpu_end_commands() &&
                   ds4_gpu_tensor_read(o1, 0, got_o, tok_b) &&
                   ds4_gpu_tensor_read(st1, 0, got_s, st_b), "w8kda wy");
        check_close_f32("w8_glm_kda out", got_o, ref_o, (uint64_t)T * C, 5e-3f);
        check_close_f32("w8_glm_kda state", got_s, ref_s, (uint64_t)H * D * D, 5e-3f);
        double ms[2] = {0};
        for (int mi = 0; mi < 2; mi++) {
            if (mi == 0) setenv("DS4_GLM53_DISABLE_KDA_WY", "1", 1);
            else unsetenv("DS4_GLM53_DISABLE_KDA_WY");
            const int rp = 4;
            require_ok(ds4_gpu_begin_commands() &&
                       ds4_gpu_glm53_kda_prefill(o1, NULL, cs1, st1, q, k, v, rg, rb, og,
                           map, map_sz, off_qc, off_kc, off_vc, off_al, off_dt, off_nm, H, T, -5.0f, 1e-5f) &&
                       ds4_gpu_end_commands(), "w8kda warm");
            const double t0 = now_sec();
            require_ok(ds4_gpu_begin_commands(), "w8kda b");
            for (int r = 0; r < rp; r++)
                require_ok(ds4_gpu_glm53_kda_prefill(o1, NULL, cs1, st1, q, k, v, rg, rb, og,
                    map, map_sz, off_qc, off_kc, off_vc, off_al, off_dt, off_nm, H, T, -5.0f, 1e-5f), "w8kda r");
            require_ok(ds4_gpu_end_commands(), "w8kda e");
            ms[mi] = (now_sec() - t0) * 1e3 / rp;
        }
        printf("PASS w8_glm_kda(H=32,D=128,T=4096): legacy=%.2fms -> wy_nax=%.2fms (%.2fx)\n",
               ms[0], ms[1], ms[0] / ms[1]);
        free(tmp); free(ref_o); free(got_o); free(ref_s); free(got_s);
        ds4_gpu_tensor_free(q); ds4_gpu_tensor_free(k); ds4_gpu_tensor_free(v);
        ds4_gpu_tensor_free(rg); ds4_gpu_tensor_free(og); ds4_gpu_tensor_free(rb);
        ds4_gpu_tensor_free(cs0); ds4_gpu_tensor_free(cs1); ds4_gpu_tensor_free(st0);
        ds4_gpu_tensor_free(st1); ds4_gpu_tensor_free(o0); ds4_gpu_tensor_free(o1);
        defer_model_unmap(map, map_sz);
    }
    if (bench_enabled("wave8_v41_attn") && !getenv("DS4_METAL_DISABLE_METAL4")) {
        const uint32_t H = 64u, D = 512u, CAP = 2048u, COMP_CAP = 2048u, STRIDE = 288u;
        const uint64_t map_sz = 65536ull;
        uint8_t *map = mmap(NULL, map_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        require_ok(map != MAP_FAILED, "w8v41 mmap");
        for (uint32_t i = 0; i < H; i++) ((float *)map)[i] = -2.0f;
        require_ok(ds4_gpu_set_model_map(map, map_sz), "w8v41 map");
        ds4_gpu_tensor *q = ds4_gpu_tensor_alloc((uint64_t)H * D * 4u);
        ds4_gpu_tensor *hd = ds4_gpu_tensor_alloc((uint64_t)H * D * 4u);
        ds4_gpu_tensor *hd_ref = ds4_gpu_tensor_alloc((uint64_t)H * D * 4u);
        ds4_gpu_tensor *rkv = ds4_gpu_tensor_alloc((uint64_t)CAP * D * 4u);
        ds4_gpu_tensor *ckv = ds4_gpu_tensor_alloc((uint64_t)COMP_CAP * STRIDE);
        ds4_gpu_tensor *cids = ds4_gpu_tensor_alloc((uint64_t)COMP_CAP * 4u);
        require_ok(q && hd && hd_ref && rkv && ckv && cids, "w8v41 gpu");
        float *fh = malloc((size_t)CAP * D * 4u);
        float *ref_h = malloc((size_t)H * D * 4u), *got_h = malloc((size_t)H * D * 4u);
        int32_t *ih = malloc((size_t)COMP_CAP * 4u);
        uint8_t *ch = malloc((size_t)COMP_CAP * STRIDE);
        require_ok(fh && ref_h && got_h && ih && ch, "w8v41 host");
        for (size_t i = 0; i < (size_t)CAP * D; i++) fh[i] = rng_f32(0.3f);
        for (uint32_t i = 0; i < COMP_CAP; i++) ih[i] = (int32_t)i;
        for (size_t i = 0; i < (size_t)COMP_CAP * STRIDE; i++) ch[i] = ((i % STRIDE) % 9u) == 0u ? 0x38u : (uint8_t)(rng_u32() & 0xffu);
        require_ok(ds4_gpu_tensor_write(q, 0, fh, (uint64_t)H * D * 4u) &&
                   ds4_gpu_tensor_write(rkv, 0, fh, (uint64_t)CAP * D * 4u) &&
                   ds4_gpu_tensor_write(ckv, 0, ch, (uint64_t)COMP_CAP * STRIDE) &&
                   ds4_gpu_tensor_write(cids, 0, ih, (uint64_t)COMP_CAP * 4u), "w8v41 wr");
        const uint32_t cfgs[2][2] = {{512u, 512u}, {2048u, 2048u}};
        for (int ci = 0; ci < 2; ci++) {
            const uint32_t nr = cfgs[ci][0], nc = cfgs[ci][1], rs = 0u, cr = COMP_CAP, nkc = 0u, br = 0u, pos = nr + nc;
            setenv("DS4_DSV41_ATTN_NAX_KT", "128", 1);
            require_ok(ds4_gpu_begin_commands() &&
                       ds4_gpu_dsv41_attention_nax_sessions(hd_ref, map, map_sz, 0u, q, &rkv, &nr, CAP, &rs,
                           &ckv, 2u, &cr, &cids, &nc, NULL, &nkc, &br, &pos, H, 1u, true, false) > 0 &&
                       ds4_gpu_end_commands() &&
                       ds4_gpu_tensor_read(hd_ref, 0, ref_h, (uint64_t)H * D * 4u), "w8v41 ref");
            const double tw0 = now_sec();
            do {
                require_ok(ds4_gpu_begin_commands() &&
                           ds4_gpu_dsv41_attention_nax_sessions(hd_ref, map, map_sz, 0u, q, &rkv, &nr, CAP, &rs,
                               &ckv, 2u, &cr, &cids, &nc, NULL, &nkc, &br, &pos, H, 1u, true, true) > 0 &&
                           ds4_gpu_end_commands(), "w8v41 w0");
            } while ((now_sec() - tw0) < 0.03);
            const int reps = 40;
            double t0 = now_sec();
            require_ok(ds4_gpu_begin_commands(), "w8v41 b0");
            for (int r = 0; r < reps; r++)
                require_ok(ds4_gpu_dsv41_attention_nax_sessions(hd_ref, map, map_sz, 0u, q, &rkv, &nr, CAP, &rs,
                    &ckv, 2u, &cr, &cids, &nc, NULL, &nkc, &br, &pos, H, 1u, true, true) > 0, "w8v41 r0");
            require_ok(ds4_gpu_end_commands(), "w8v41 e0");
            const double us_old = (now_sec() - t0) * 1e6 / reps;
            unsetenv("DS4_DSV41_ATTN_NAX_KT");
            require_ok(ds4_gpu_begin_commands() &&
                       ds4_gpu_dsv41_attention_nax_sessions(hd, map, map_sz, 0u, q, &rkv, &nr, CAP, &rs,
                           &ckv, 2u, &cr, &cids, &nc, NULL, &nkc, &br, &pos, H, 1u, true, false) > 0 &&
                       ds4_gpu_end_commands() &&
                       ds4_gpu_tensor_read(hd, 0, got_h, (uint64_t)H * D * 4u), "w8v41 got");
            check_close_f32("w8_v41_attn dynamic kt", got_h, ref_h, (uint64_t)H * D, 1e-3f);
            const double tw = now_sec();
            do {
                require_ok(ds4_gpu_begin_commands() &&
                           ds4_gpu_dsv41_attention_nax_sessions(hd, map, map_sz, 0u, q, &rkv, &nr, CAP, &rs,
                               &ckv, 2u, &cr, &cids, &nc, NULL, &nkc, &br, &pos, H, 1u, true, true) > 0 &&
                           ds4_gpu_end_commands(), "w8v41 w");
            } while ((now_sec() - tw) < 0.03);
            t0 = now_sec();
            require_ok(ds4_gpu_begin_commands(), "w8v41 b");
            for (int r = 0; r < reps; r++)
                require_ok(ds4_gpu_dsv41_attention_nax_sessions(hd, map, map_sz, 0u, q, &rkv, &nr, CAP, &rs,
                    &ckv, 2u, &cr, &cids, &nc, NULL, &nkc, &br, &pos, H, 1u, true, true) > 0, "w8v41 r");
            require_ok(ds4_gpu_end_commands(), "w8v41 e");
            const double us = (now_sec() - t0) * 1e6 / reps;
            const double kv_bytes = (double)nr * D * 4.0 + (double)nc * STRIDE;
            const double bw = (kv_bytes / 1e9) / (us * 1e-6);
            printf("PASS w8_v41_attn(raw=%u,comp=%u): kt128=%.1fus -> dyn=%.1fus (%.2fx, unique_kv=%.1fGB/s, %.1f%%)\n",
                   nr, nc, us_old, us, us_old / us, bw, 100.0 * bw / peak);
        }
        free(fh); free(ref_h); free(got_h); free(ih); free(ch);
        ds4_gpu_tensor_free(q); ds4_gpu_tensor_free(hd); ds4_gpu_tensor_free(hd_ref); ds4_gpu_tensor_free(rkv);
        ds4_gpu_tensor_free(ckv); ds4_gpu_tensor_free(cids);
        defer_model_unmap(map, map_sz);
    }
}

static void test_wave9_roofline(void) {
    const double peak = peak_bw_gbs();
    if (bench_enabled("w9_muse_swa") &&
        ds4_gpu_core_attention_decode_window_ok(1u, 4500u, 8192u, 8192u, 4096u, 128u, 16u, 64u)) {
        const uint32_t H = 128u, Hkv = 16u, D = 64u, WIN = 4096u, CAP = 8192u;
        const uint64_t kv_el = (uint64_t)Hkv * CAP * D;
        uint16_t *kh = malloc(kv_el * 2u), *vh = malloc(kv_el * 2u);
        float *qh = malloc((size_t)4u * H * D * 4u);
        float *ref_h = malloc((size_t)4u * H * D * 4u), *got_h = malloc((size_t)4u * H * D * 4u);
        require_ok(kh && vh && qh && ref_h && got_h, "w9swa host");
        for (uint64_t i = 0; i < kv_el; i++) {
            kh[i] = f32_to_f16(rng_f32(0.4f));
            vh[i] = f32_to_f16(rng_f32(0.4f));
        }
        for (size_t i = 0; i < (size_t)4u * H * D; i++) qh[i] = rng_f32(0.4f);
        ds4_gpu_tensor *qt = ds4_gpu_tensor_alloc((uint64_t)4u * H * D * 4u);
        ds4_gpu_tensor *kt = ds4_gpu_tensor_alloc(kv_el * 2u);
        ds4_gpu_tensor *vt = ds4_gpu_tensor_alloc(kv_el * 2u);
        ds4_gpu_tensor *mt = ds4_gpu_tensor_alloc((uint64_t)4u * CAP * 2u);
        ds4_gpu_tensor *out_r = ds4_gpu_tensor_alloc((uint64_t)4u * H * D * 4u);
        ds4_gpu_tensor *out_g = ds4_gpu_tensor_alloc((uint64_t)4u * H * D * 4u);
        require_ok(qt && kt && vt && mt && out_r && out_g &&
                   ds4_gpu_tensor_write(qt, 0, qh, (uint64_t)4u * H * D * 4u) &&
                   ds4_gpu_tensor_write(kt, 0, kh, kv_el * 2u) &&
                   ds4_gpu_tensor_write(vt, 0, vh, kv_el * 2u), "w9swa wr");
        const uint32_t cases[3][2] = {{1u, 500u}, {1u, 4500u}, {4u, 4500u}};
        for (int ci = 0; ci < 3; ci++) {
            const uint32_t T = cases[ci][0], pos0 = cases[ci][1];
            const uint32_t nk = pos0 + T > CAP ? CAP : pos0 + T;
            ds4_gpu_tensor *qv = ds4_gpu_tensor_view(qt, 0, (uint64_t)T * H * D * 4u);
            ds4_gpu_tensor *orv = ds4_gpu_tensor_view(out_r, 0, (uint64_t)T * H * D * 4u);
            ds4_gpu_tensor *ogv = ds4_gpu_tensor_view(out_g, 0, (uint64_t)T * H * D * 4u);
            require_ok(qv && orv && ogv, "w9swa view");
            require_ok(ds4_gpu_begin_commands() &&
                       ds4_gpu_core_window_mask_tensor(mt, T, CAP, WIN, pos0, nk) &&
                       (T == 1u
                            ? ds4_gpu_core_attention_tensor(orv, qv, kt, vt, mt, T, pos0, nk, CAP, H, Hkv, D)
                            : ds4_gpu_core_attention_decode_rows_tensor(orv, qv, kt, vt, mt, T, pos0, nk, CAP, H, Hkv, D)) &&
                       ds4_gpu_core_attention_decode_window_tensor(ogv, qv, kt, vt, T, pos0, nk, CAP, WIN, H, Hkv, D) &&
                       ds4_gpu_end_commands() &&
                       ds4_gpu_tensor_read(orv, 0, ref_h, (uint64_t)T * H * D * 4u) &&
                       ds4_gpu_tensor_read(ogv, 0, got_h, (uint64_t)T * H * D * 4u), "w9swa run");
            check_close_f32("w9_muse_swa parity", got_h, ref_h, (uint64_t)T * H * D, 2e-3f);
            if (ci == 1) {
                const double tw = now_sec();
                do {
                    require_ok(ds4_gpu_begin_commands(), "w9swa wb");
                    for (int k = 0; k < 16; k++)
                        require_ok(ds4_gpu_core_attention_decode_window_tensor(ogv, qv, kt, vt, 1u, pos0, nk, CAP, WIN, H, Hkv, D), "w9swa w");
                    require_ok(ds4_gpu_end_commands(), "w9swa we");
                } while ((now_sec() - tw) < 0.15);
                const int reps = 80;
                double t0 = now_sec();
                require_ok(ds4_gpu_begin_commands(), "w9swa ob");
                for (int r = 0; r < reps; r++)
                    require_ok(ds4_gpu_core_window_mask_tensor(mt, 1u, CAP, WIN, pos0, nk) &&
                               ds4_gpu_core_attention_tensor(orv, qv, kt, vt, mt, 1u, pos0, nk, CAP, H, Hkv, D), "w9swa old");
                require_ok(ds4_gpu_end_commands(), "w9swa oe");
                const double us_old = (now_sec() - t0) * 1e6 / reps;
                t0 = now_sec();
                require_ok(ds4_gpu_begin_commands(), "w9swa nb");
                for (int r = 0; r < reps; r++)
                    require_ok(ds4_gpu_core_attention_decode_window_tensor(ogv, qv, kt, vt, 1u, pos0, nk, CAP, WIN, H, Hkv, D), "w9swa new");
                require_ok(ds4_gpu_end_commands(), "w9swa ne");
                const double us_new = (now_sec() - t0) * 1e6 / reps;
                const double bytes = 2.0 * (double)Hkv * WIN * D * 2.0;
                const double bw = (bytes / 1e9) / (us_new * 1e-6);
                printf("PASS w9_muse_swa(H=128,Hkv=16,W=4096,pos=4500): old=%.1fus -> nax=%.1fus (%.2fx, %.1fGB/s, %.1f%%)\n",
                       us_old, us_new, us_old / us_new, bw, 100.0 * bw / peak);
            }
            if (ci == 2) {
                float *t1_h = (float *)malloc((uint64_t)T * H * D * 4u);
                require_ok(t1_h != NULL, "w9swa t1");
                for (uint32_t r = 0; r < T; r++) {
                    ds4_gpu_tensor *q1 = ds4_gpu_tensor_view(qt, (uint64_t)r * H * D * 4u, (uint64_t)H * D * 4u);
                    ds4_gpu_tensor *o1 = ds4_gpu_tensor_view(out_r, 0, (uint64_t)H * D * 4u);
                    const uint32_t p1 = pos0 + r;
                    const uint32_t nk1 = p1 + 1u > CAP ? CAP : p1 + 1u;
                    require_ok(q1 && o1 &&
                               ds4_gpu_core_attention_decode_window_ok(1u, p1, nk1, CAP, WIN, H, Hkv, D) != 0 &&
                               ds4_gpu_begin_commands() &&
                               ds4_gpu_core_attention_decode_window_tensor(o1, q1, kt, vt, 1u, p1, nk1, CAP, WIN, H, Hkv, D) &&
                               ds4_gpu_end_commands() &&
                               ds4_gpu_tensor_read(o1, 0, t1_h + (uint64_t)r * H * D, (uint64_t)H * D * 4u), "w9swa t1 run");
                    ds4_gpu_tensor_free(q1); ds4_gpu_tensor_free(o1);
                }
                require_ok(memcmp(got_h, t1_h, (uint64_t)T * H * D * 4u) == 0, "w9swa T4==T1 exact 0-ULP");
                free(t1_h);
            }
            ds4_gpu_tensor_free(qv); ds4_gpu_tensor_free(orv); ds4_gpu_tensor_free(ogv);
        }
        free(kh); free(vh); free(qh); free(ref_h); free(got_h);
        ds4_gpu_tensor_free(qt); ds4_gpu_tensor_free(kt); ds4_gpu_tensor_free(vt);
        ds4_gpu_tensor_free(mt); ds4_gpu_tensor_free(out_r); ds4_gpu_tensor_free(out_g);
    }
    if (bench_enabled("w9_f32_router")) {
        const uint32_t shapes[2][2] = {{4096u, 256u}, {3072u, 512u}};
        for (int si = 0; si < 2; si++) {
            const uint32_t IN = shapes[si][0], OUT = shapes[si][1], SLOTS = 12u;
            const uint64_t sb = ((uint64_t)IN * OUT * 4u + 255ull) & ~255ull;
            const uint64_t map_sz = (uint64_t)SLOTS * sb;
            uint8_t *map = mmap(NULL, map_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
            require_ok(map != MAP_FAILED, "w9r mmap");
            float *wf = (float *)map;
            for (uint64_t i = 0; i < (uint64_t)SLOTS * (sb / 4u); i++) wf[i] = rng_f32(0.1f);
            require_ok(ds4_gpu_set_model_map(map, map_sz), "w9r map");
            ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc((uint64_t)IN * 4u);
            ds4_gpu_tensor *ot = ds4_gpu_tensor_alloc((uint64_t)OUT * 4u);
            require_ok(xt && ot, "w9r gpu");
            require_ok(ds4_gpu_tensor_write(xt, 0, wf, (uint64_t)IN * 4u), "w9r wr");
            const char *modes[3] = {NULL, "1", "2"};
            double us[3] = {0, 0, 0};
            for (int mi = 0; mi < 3; mi++) {
                if (modes[mi]) setenv("DS4_METAL_PLAIN_MV_NR0", modes[mi], 1);
                else unsetenv("DS4_METAL_PLAIN_MV_NR0");
                const double tw = now_sec();
                do {
                    require_ok(ds4_gpu_begin_commands(), "w9r wb");
                    for (uint32_t k = 0; k < 16u; k++)
                        require_ok(ds4_gpu_matmul_f32_tensor(ot, map, map_sz, (uint64_t)(k % SLOTS) * sb, IN, OUT, xt, 1u), "w9r w");
                    require_ok(ds4_gpu_end_commands(), "w9r we");
                } while ((now_sec() - tw) < 0.15);
                const int reps = 96;
                const double t0 = now_sec();
                require_ok(ds4_gpu_begin_commands(), "w9r b");
                for (int r = 0; r < reps; r++)
                    require_ok(ds4_gpu_matmul_f32_tensor(ot, map, map_sz, (uint64_t)(r % (int)SLOTS) * sb, IN, OUT, xt, 1u), "w9r r");
                require_ok(ds4_gpu_end_commands(), "w9r e");
                us[mi] = (now_sec() - t0) * 1e6 / reps;
            }
            unsetenv("DS4_METAL_PLAIN_MV_NR0");
            const double bytes = (double)IN * OUT * 4.0;
            printf("PASS w9_f32_router(%ux%u): def=%.1fus(%.1fGB/s,%.1f%%) nr1=%.1fus(%.1fGB/s,%.1f%%) nr2=%.1fus(%.1fGB/s,%.1f%%)\n",
                   IN, OUT,
                   us[0], (bytes/1e9)/(us[0]*1e-6), 100.0*(bytes/1e9)/(us[0]*1e-6)/peak,
                   us[1], (bytes/1e9)/(us[1]*1e-6), 100.0*(bytes/1e9)/(us[1]*1e-6)/peak,
                   us[2], (bytes/1e9)/(us[2]*1e-6), 100.0*(bytes/1e9)/(us[2]*1e-6)/peak);
            const uint32_t PF = 4096u;
            ds4_gpu_tensor *xp = ds4_gpu_tensor_alloc((uint64_t)PF * IN * 4u);
            ds4_gpu_tensor *op_ref = ds4_gpu_tensor_alloc((uint64_t)PF * OUT * 4u);
            ds4_gpu_tensor *op_nax = ds4_gpu_tensor_alloc((uint64_t)PF * OUT * 4u);
            float *xh = (float *)malloc((uint64_t)PF * IN * 4u);
            float *oh_r = (float *)malloc((uint64_t)PF * OUT * 4u);
            float *oh_n = (float *)malloc((uint64_t)PF * OUT * 4u);
            require_ok(xp && op_ref && op_nax && xh && oh_r && oh_n, "w9r pf alloc");
            for (uint64_t i = 0; i < (uint64_t)PF * IN; i++) xh[i] = rng_f32(0.1f);
            require_ok(ds4_gpu_tensor_write(xp, 0, xh, (uint64_t)PF * IN * 4u), "w9r pf wr");
            setenv("DS4_METAL_DISABLE_F32_NAX", "1", 1);
            require_ok(ds4_gpu_begin_commands() &&
                       ds4_gpu_matmul_f32_tensor(op_ref, map, map_sz, 0u, IN, OUT, xp, PF) &&
                       ds4_gpu_end_commands() &&
                       ds4_gpu_tensor_read(op_ref, 0, oh_r, (uint64_t)PF * OUT * 4u), "w9r pf ref");
            const double tw0 = now_sec();
            do {
                require_ok(ds4_gpu_begin_commands() &&
                           ds4_gpu_matmul_f32_tensor(op_ref, map, map_sz, 0u, IN, OUT, xp, PF) &&
                           ds4_gpu_end_commands(), "w9r pf rw");
            } while ((now_sec() - tw0) < 0.15);
            double tp0 = now_sec();
            require_ok(ds4_gpu_begin_commands(), "w9r pf rb");
            for (int r = 0; r < 16; r++)
                require_ok(ds4_gpu_matmul_f32_tensor(op_ref, map, map_sz, 0u, IN, OUT, xp, PF), "w9r pf rr");
            require_ok(ds4_gpu_end_commands(), "w9r pf re");
            const double us_pf_old = (now_sec() - tp0) * 1e6 / 16.0;
            unsetenv("DS4_METAL_DISABLE_F32_NAX");
            require_ok(ds4_gpu_begin_commands() &&
                       ds4_gpu_matmul_f32_tensor(op_nax, map, map_sz, 0u, IN, OUT, xp, PF) &&
                       ds4_gpu_end_commands() &&
                       ds4_gpu_tensor_read(op_nax, 0, oh_n, (uint64_t)PF * OUT * 4u), "w9r pf nax");
            check_close_f32("w9_f32_router_pf", oh_n, oh_r, (uint64_t)PF * OUT, 5e-3f);
            tp0 = now_sec();
            require_ok(ds4_gpu_begin_commands(), "w9r pf nb");
            for (int r = 0; r < 16; r++)
                require_ok(ds4_gpu_matmul_f32_tensor(op_nax, map, map_sz, 0u, IN, OUT, xp, PF), "w9r pf nr");
            require_ok(ds4_gpu_end_commands(), "w9r pf ne");
            const double us_pf_new = (now_sec() - tp0) * 1e6 / 16.0;
            const double pf_tf = 2.0 * (double)PF * IN * OUT / (us_pf_new * 1e6);
            printf("PASS w9_f32_router_pf(T=4096,%ux%u): old=%.1fus -> nax=%.1fus (%.2fx, %.1f TF)\n",
                   IN, OUT, us_pf_old, us_pf_new, us_pf_old / us_pf_new, pf_tf);
            free(xh); free(oh_r); free(oh_n);
            ds4_gpu_tensor_free(xp); ds4_gpu_tensor_free(op_ref); ds4_gpu_tensor_free(op_nax);
            ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(ot);
            defer_model_unmap(map, map_sz);
        }
    }
    if (bench_enabled("w9_glm_hc")) {
        const uint32_t E = 4096u, N = 4u * E, SLOTS = 32u;
        const uint64_t w_sz = ((uint64_t)N * 24u * 2u + 255ull) & ~255ull;
        const uint64_t sc_off = (uint64_t)SLOTS * w_sz;
        const uint64_t base_off = sc_off + 256ull;
        const uint64_t nw_off = base_off + 256ull;
        const uint64_t map_sz = nw_off + (uint64_t)E * 4u + 256ull;
        uint8_t *map = mmap(NULL, map_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        require_ok(map != MAP_FAILED, "w9hc mmap");
        uint16_t *w16 = (uint16_t *)map;
        for (uint64_t i = 0; i < sc_off / 2u; i++) {
            const float fv = rng_f32(0.05f);
            uint32_t u;
            memcpy(&u, &fv, sizeof(u));
            w16[i] = (uint16_t)(u >> 16);
        }
        float *sc = (float *)(map + sc_off), *ba = (float *)(map + base_off), *nw = (float *)(map + nw_off);
        for (int i = 0; i < 3; i++) sc[i] = 0.2f;
        for (int i = 0; i < 24; i++) ba[i] = rng_f32(0.1f);
        for (uint32_t i = 0; i < E; i++) nw[i] = 1.0f + rng_f32(0.1f);
        require_ok(ds4_gpu_set_model_map(map, map_sz), "w9hc map");
        ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc((uint64_t)N * 4u);
        ds4_gpu_tensor *col = ds4_gpu_tensor_alloc((uint64_t)E * 4u);
        ds4_gpu_tensor *nrm = ds4_gpu_tensor_alloc((uint64_t)E * 4u);
        ds4_gpu_tensor *spl = ds4_gpu_tensor_alloc(24u * 4u);
        ds4_gpu_tensor *mix = ds4_gpu_tensor_alloc(24u * 4u);
        ds4_gpu_tensor *bo = ds4_gpu_tensor_alloc((uint64_t)E * 4u);
        ds4_gpu_tensor *rp = ds4_gpu_tensor_alloc((uint64_t)N * 4u);
        require_ok(xt && col && nrm && spl && mix && bo && rp, "w9hc gpu");
        require_ok(ds4_gpu_tensor_write(rp, 0, nw, (uint64_t)E * 4u) &&
                   ds4_gpu_tensor_write(bo, 0, nw, (uint64_t)E * 4u) &&
                   ds4_gpu_tensor_write(spl, 0, ba, 24u * 4u), "w9hc wr");
        const double tw = now_sec();
        do {
            require_ok(ds4_gpu_begin_commands(), "w9hc wb");
            for (uint32_t k = 0; k < 16u; k++)
                require_ok(ds4_gpu_hc_expand_pre_bf16_tensor(xt, col, nrm, spl, mix, bo, rp, spl, 1u,
                    map, map_sz, (uint64_t)(k % SLOTS) * w_sz, sc_off, base_off, nw_off,
                    E, 4u, 20u, 1e-6f, 1e-6f, 1e-5f), "w9hc w");
            require_ok(ds4_gpu_end_commands(), "w9hc we");
        } while ((now_sec() - tw) < 0.15);
        const int reps = 96;
        const double t0 = now_sec();
        require_ok(ds4_gpu_begin_commands(), "w9hc b");
        for (int r = 0; r < reps; r++)
            require_ok(ds4_gpu_hc_expand_pre_bf16_tensor(xt, col, nrm, spl, mix, bo, rp, spl, 1u,
                map, map_sz, (uint64_t)(r % (int)SLOTS) * w_sz, sc_off, base_off, nw_off,
                E, 4u, 20u, 1e-6f, 1e-6f, 1e-5f), "w9hc r");
        require_ok(ds4_gpu_end_commands(), "w9hc e");
        const double us = (now_sec() - t0) * 1e6 / reps;
        const double bytes = (double)N * 24.0 * 2.0 + (double)(3u * N + 3u * E) * 4.0;
        const double bw = (bytes / 1e9) / (us * 1e-6);
        printf("PASS w9_glm_hc_pre(E=4096,T=1): %.1fus (%.1fGB/s, %.1f%%)\n", us, bw, 100.0 * bw / peak);
        ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(col); ds4_gpu_tensor_free(nrm);
        ds4_gpu_tensor_free(spl); ds4_gpu_tensor_free(mix); ds4_gpu_tensor_free(bo); ds4_gpu_tensor_free(rp);
        defer_model_unmap(map, map_sz);
    }
}

static void fill_q4_0_blocks(uint8_t *p, uint64_t nblocks) {
    for (uint64_t b = 0; b < nblocks; b++, p += 18u) {
        const uint16_t d = f32_to_f16(0.004f * (1.0f + 0.3f * rng_f32(1.0f)));
        memcpy(p, &d, 2);
        for (int i = 2; i < 18; i++) p[i] = (uint8_t)(rng_u32() & 0xffu);
    }
}

static void poison_tail_words(ds4_gpu_tensor *t, uint64_t start_word, uint32_t count) {
    uint32_t *p = malloc((size_t)count * sizeof(uint32_t));
    require_ok(p != NULL, "poison alloc");
    for (uint32_t i = 0; i < count; i++) p[i] = 0x7fc01234u;
    require_ok(ds4_gpu_tensor_write(t, start_word * sizeof(uint32_t), p, (uint64_t)count * sizeof(uint32_t)), "poison wr");
    free(p);
}

static void verify_tail_words(const char *what, ds4_gpu_tensor *t, uint64_t start_word, uint32_t count) {
    uint32_t *p = malloc((size_t)count * sizeof(uint32_t));
    require_ok(p != NULL, "poison rd alloc");
    require_ok(ds4_gpu_tensor_read(t, start_word * sizeof(uint32_t), p, (uint64_t)count * sizeof(uint32_t)), "poison rd");
    for (uint32_t i = 0; i < count; i++) {
        if (p[i] != 0x7fc01234u) {
            fprintf(stderr, "FAIL %s: tail word +%u clobbered (0x%08x != 0x7fc01234)\n", what, i, p[i]);
            exit(1);
        }
    }
    free(p);
}

static void require_0ulp_f32(const char *what, const float *got, const float *ref, uint64_t n) {
    if (memcmp(got, ref, (size_t)(n * sizeof(float))) != 0) {
        for (uint64_t i = 0; i < n; i++) {
            uint32_t ug = 0, ur = 0;
            memcpy(&ug, &got[i], 4);
            memcpy(&ur, &ref[i], 4);
            if (ug != ur) {
                fprintf(stderr, "FAIL %s: non-0-ULP at %llu got=%.8g(0x%08x) ref=%.8g(0x%08x)\n",
                        what, (unsigned long long)i, (double)got[i], ug, (double)ref[i], ur);
                exit(1);
            }
        }
    }
}

static void test_wave1_core_phase_a(void) {
    const double peak = peak_bw_gbs();
    const bool mpp_on = getenv("DS4_METAL_DISABLE_METAL4") == NULL;

    if (bench_enabled("w1_moe_routed") && mpp_on) {
        {
            const uint32_t E = 288u, K = 8u, IN = 2048u, FF = 1024u, OUT = 2048u, TMAX = 4096u;
            const uint64_t g_rb = (uint64_t)(IN / 256u) * 66u, d_rb = (uint64_t)(FF / 256u) * 84u;
            const uint64_t g_eb = g_rb * FF, d_eb = d_rb * OUT;
            const uint64_t g_b = align_up_u64((uint64_t)E * g_eb, 256ull);
            const uint64_t u_b = g_b;
            const uint64_t d_b = align_up_u64((uint64_t)E * d_eb, 256ull);
            const uint64_t map_sz = align_up_u64(g_b + u_b + d_b, 65536ull);
            uint8_t *map = mmap(NULL, map_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
            require_ok(map != MAP_FAILED, "w1_glm_moe mmap");
            fill_iq2xxs(map, (uint64_t)E * FF * (IN / 256u));
            fill_iq2xxs(map + g_b, (uint64_t)E * FF * (IN / 256u));
            fill_q2k(map + g_b + u_b, (uint64_t)E * OUT * (FF / 256u));
            require_ok(ds4_gpu_set_model_map(map, map_sz), "w1_glm_moe map");

            float *xh = malloc((size_t)TMAX * IN * 4u);
            int32_t *sh = malloc((size_t)TMAX * K * 4u);
            float *wh = malloc((size_t)TMAX * K * 4u);
            float *oref = malloc((size_t)1024u * OUT * 4u);
            float *ogot = malloc((size_t)1024u * OUT * 4u);
            require_ok(xh && sh && wh && oref && ogot, "w1_glm_moe host");
            for (size_t i = 0; i < (size_t)TMAX * IN; i++) xh[i] = rng_f32(0.4f);
            for (uint32_t t = 0; t < TMAX; t++) {
                for (uint32_t s = 0; s < K; s++) {
                    sh[(size_t)t * K + s] = (int32_t)((t * 11u + s * 37u) % E);
                    wh[(size_t)t * K + s] = (s == 0u) ? 0.30f : (0.70f / (float)(K - 1u));
                }
            }
            ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc((uint64_t)TMAX * IN * 4u);
            ds4_gpu_tensor *st = ds4_gpu_tensor_alloc((uint64_t)TMAX * K * 4u);
            ds4_gpu_tensor *wt = ds4_gpu_tensor_alloc((uint64_t)TMAX * K * 4u);
            ds4_gpu_tensor *ot = ds4_gpu_tensor_alloc(((uint64_t)TMAX * OUT + 64u) * 4u);
            require_ok(xt && st && wt && ot, "w1_glm_moe gpu");
            require_ok(ds4_gpu_tensor_write(xt, 0, xh, (uint64_t)TMAX * IN * 4u) &&
                       ds4_gpu_tensor_write(st, 0, sh, (uint64_t)TMAX * K * 4u) &&
                       ds4_gpu_tensor_write(wt, 0, wh, (uint64_t)TMAX * K * 4u), "w1_glm_moe wr");

            setenv("DS4_CORE_MOE_ROUTED_BM", "64", 1);
            setenv("DS4_CORE_MOE_PART_BF16", "0", 1);
            require_ok(ds4_gpu_begin_commands() &&
                       ds4_gpu_core_moe_mm_tensor(ot, map, map_sz, 0u, g_b, g_b + u_b,
                           16u, 16u, 10u, g_eb, g_rb, g_eb, d_eb, d_rb, IN, FF, OUT,
                           st, wt, E, K, 0.0f, xt, 1024u) &&
                       ds4_gpu_end_commands() &&
                       ds4_gpu_tensor_read(ot, 0, oref, (uint64_t)1024u * OUT * 4u), "w1_glm ref64");

            const char *bms[3] = { "32", "64", "128" };
            for (int bi = 0; bi < 3; bi++) {
                setenv("DS4_CORE_MOE_ROUTED_BM", bms[bi], 1);
                setenv("DS4_CORE_MOE_PART_BF16", "0", 1);
                fill_nan_tensor(ot, (uint64_t)1024u * OUT);
                poison_tail_words(ot, (uint64_t)1024u * OUT, 64u);
                require_ok(ds4_gpu_begin_commands() &&
                           ds4_gpu_core_moe_mm_tensor(ot, map, map_sz, 0u, g_b, g_b + u_b,
                               16u, 16u, 10u, g_eb, g_rb, g_eb, d_eb, d_rb, IN, FF, OUT,
                               st, wt, E, K, 0.0f, xt, 1024u) &&
                           ds4_gpu_end_commands() &&
                           ds4_gpu_tensor_read(ot, 0, ogot, (uint64_t)1024u * OUT * 4u), "w1_glm bm f32");
                verify_tail_words("w1_glm_moe f32 tail", ot, (uint64_t)1024u * OUT, 64u);
                check_close_f32("w1_glm_moe bm_f32", ogot, oref, (uint64_t)1024u * OUT, 1e-3f);

                setenv("DS4_CORE_MOE_PART_BF16", "1", 1);
                fill_nan_tensor(ot, (uint64_t)1024u * OUT);
                poison_tail_words(ot, (uint64_t)1024u * OUT, 64u);
                require_ok(ds4_gpu_begin_commands() &&
                           ds4_gpu_core_moe_mm_tensor(ot, map, map_sz, 0u, g_b, g_b + u_b,
                               16u, 16u, 10u, g_eb, g_rb, g_eb, d_eb, d_rb, IN, FF, OUT,
                               st, wt, E, K, 0.0f, xt, 1024u) &&
                           ds4_gpu_end_commands() &&
                           ds4_gpu_tensor_read(ot, 0, ogot, (uint64_t)1024u * OUT * 4u), "w1_glm bm");
                verify_tail_words("w1_glm_moe tail", ot, (uint64_t)1024u * OUT, 64u);
                check_close_f32("w1_glm_moe bm+pbf16", ogot, oref, (uint64_t)1024u * OUT, 2.5e-2f);
            }
            unsetenv("DS4_CORE_MOE_ROUTED_BM");
            unsetenv("DS4_CORE_MOE_PART_BF16");

            const uint32_t ts[4] = { 512u, 1024u, 2048u, 4096u };
            for (int ti = 0; ti < 4; ti++) {
                const uint32_t T = ts[ti];
                const double tw = now_sec();
                do {
                    require_ok(ds4_gpu_begin_commands() &&
                               ds4_gpu_core_moe_mm_tensor(ot, map, map_sz, 0u, g_b, g_b + u_b,
                                   16u, 16u, 10u, g_eb, g_rb, g_eb, d_eb, d_rb, IN, FF, OUT,
                                   st, wt, E, K, 0.0f, xt, T) &&
                               ds4_gpu_end_commands(), "w1_glm warm");
                } while ((now_sec() - tw) < 0.15);
                double ms_f32 = 0.0, ms_bf16 = 0.0;
                for (int mode = 0; mode < 2; mode++) {
                    if (mode == 0) {
                        setenv("DS4_CORE_MOE_ROUTED_BM", "64", 1);
                        setenv("DS4_CORE_MOE_PART_BF16", "0", 1);
                    } else {
                        unsetenv("DS4_CORE_MOE_ROUTED_BM");
                        unsetenv("DS4_CORE_MOE_PART_BF16");
                    }
                    const int rp = T >= 2048u ? 4 : 6;
                    const double t0 = now_sec();
                    require_ok(ds4_gpu_begin_commands(), "w1_glm b");
                    for (int r = 0; r < rp; r++)
                        require_ok(ds4_gpu_core_moe_mm_tensor(ot, map, map_sz, 0u, g_b, g_b + u_b,
                                   16u, 16u, 10u, g_eb, g_rb, g_eb, d_eb, d_rb, IN, FF, OUT,
                                   st, wt, E, K, 0.0f, xt, T), "w1_glm r");
                    require_ok(ds4_gpu_end_commands(), "w1_glm e");
                    if (mode == 0) ms_f32 = (now_sec() - t0) * 1e3 / rp;
                    else ms_bf16 = (now_sec() - t0) * 1e3 / rp;
                }
                const double fl = 6.0 * (double)T * K * IN * FF;
                printf("PASS w1_moe_iq2_q2k(T=%u,avg=%.1f): bm64_f32=%.2fms(%.1fTF) -> adapt_pbf16=%.2fms(%.1fTF, %.2fx)\n",
                       T, (double)T * K / E, ms_f32, fl / (ms_f32 * 1e9), ms_bf16, fl / (ms_bf16 * 1e9), ms_f32 / ms_bf16);
            }
            free(xh); free(sh); free(wh); free(oref); free(ogot);
            ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(st); ds4_gpu_tensor_free(wt); ds4_gpu_tensor_free(ot);
            defer_model_unmap(map, map_sz);
        }
        {
            const uint32_t E = 512u, K = 16u, IN = 1024u, FF = 1024u, OUT = 1024u, T = 1024u;
            const uint64_t rb = (uint64_t)(IN / 32u) * 17u, eb = rb * FF;
            const uint64_t g_b = align_up_u64((uint64_t)E * eb, 256ull);
            const uint64_t map_sz = align_up_u64(3u * g_b, 65536ull);
            uint8_t *map = mmap(NULL, map_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
            require_ok(map != MAP_FAILED, "w1_hy4_exact mmap");
            fill_mxfp4(map, (uint64_t)E * FF * (IN / 32u));
            fill_mxfp4(map + g_b, (uint64_t)E * FF * (IN / 32u));
            fill_mxfp4(map + 2u * g_b, (uint64_t)E * OUT * (FF / 32u));
            for (uint64_t b = 0; b < 3ull * E * FF * (IN / 32u); b++) {
                map[b * 17u] = (uint8_t)(119u + (rng_u32() % 5u));
            }
            require_ok(ds4_gpu_set_model_map(map, map_sz), "w1_hy4_exact map");

            float *xh = malloc((size_t)T * IN * 4u);
            int32_t *sh = malloc((size_t)T * K * 4u);
            float *wh = malloc((size_t)T * K * 4u);
            float *oref = malloc((size_t)T * OUT * 4u), *ogot = malloc((size_t)T * OUT * 4u);
            require_ok(xh && sh && wh && oref && ogot, "w1_hy4 host");
            for (size_t i = 0; i < (size_t)T * IN; i++) xh[i] = rng_f32(0.4f);
            for (uint32_t t = 0; t < T; t++) {
                for (uint32_t s = 0; s < K; s++) {
                    sh[(size_t)t * K + s] = (int32_t)((t * 13u + s * 29u) % E);
                    wh[(size_t)t * K + s] = 1.0f / (float)K;
                }
            }
            ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc((uint64_t)T * IN * 4u);
            ds4_gpu_tensor *st = ds4_gpu_tensor_alloc((uint64_t)T * K * 4u);
            ds4_gpu_tensor *wt = ds4_gpu_tensor_alloc((uint64_t)T * K * 4u);
            ds4_gpu_tensor *ot = ds4_gpu_tensor_alloc(((uint64_t)T * OUT + 64u) * 4u);
            const uint64_t crb = ds4_moe_exact_compact_row_bytes(OUT);
            ds4_gpu_tensor *oc0 = ds4_gpu_tensor_alloc((uint64_t)64u * crb);
            ds4_gpu_tensor *oc1 = ds4_gpu_tensor_alloc((uint64_t)64u * crb);
            require_ok(xt && st && wt && ot && oc0 && oc1, "w1_hy4 gpu");
            require_ok(ds4_gpu_tensor_write(xt, 0, xh, (uint64_t)T * IN * 4u) &&
                       ds4_gpu_tensor_write(st, 0, sh, (uint64_t)T * K * 4u) &&
                       ds4_gpu_tensor_write(wt, 0, wh, (uint64_t)T * K * 4u), "w1_hy4 wr");

            setenv("DS4_CORE_MOE_EXACT_NAX_ROUTED", "0", 1);
            require_ok(ds4_gpu_begin_commands() &&
                       ds4_gpu_core_moe_mm_exact_tensor(ot, map, map_sz, 0u, g_b, 2u * g_b,
                           39u, 39u, IN, FF, OUT, st, wt, E, K, 7.0f, xt, T, DS4_GPU_MOE_SUM_F32) &&
                       ds4_gpu_core_moe_mm_exact_tensor(oc0, map, map_sz, 0u, g_b, 2u * g_b,
                           39u, 39u, IN, FF, OUT, st, wt, E, K, 7.0f, xt, 64u, DS4_GPU_MOE_SUM_COMPACT) &&
                       ds4_gpu_end_commands() &&
                       ds4_gpu_tensor_read(ot, 0, oref, (uint64_t)T * OUT * 4u), "w1_hy4 ref");
            const double tw = now_sec();
            do {
                require_ok(ds4_gpu_begin_commands() &&
                           ds4_gpu_core_moe_mm_exact_tensor(ot, map, map_sz, 0u, g_b, 2u * g_b,
                               39u, 39u, IN, FF, OUT, st, wt, E, K, 7.0f, xt, T, DS4_GPU_MOE_SUM_F32) &&
                           ds4_gpu_end_commands(), "w1_hy4 w0");
            } while ((now_sec() - tw) < 0.15);
            double t0 = now_sec();
            require_ok(ds4_gpu_begin_commands(), "w1_hy4 b0");
            for (int r = 0; r < 6; r++)
                require_ok(ds4_gpu_core_moe_mm_exact_tensor(ot, map, map_sz, 0u, g_b, 2u * g_b,
                               39u, 39u, IN, FF, OUT, st, wt, E, K, 7.0f, xt, T, DS4_GPU_MOE_SUM_F32), "w1_hy4 r0");
            require_ok(ds4_gpu_end_commands(), "w1_hy4 e0");
            const double ms_old = (now_sec() - t0) * 1e3 / 6.0;

            unsetenv("DS4_CORE_MOE_EXACT_NAX_ROUTED");
            setenv("DS4_CORE_MOE_PART_BF16", "0", 1);
            poison_tail_words(ot, (uint64_t)T * OUT, 64u);
            require_ok(ds4_gpu_begin_commands() &&
                       ds4_gpu_core_moe_mm_exact_tensor(ot, map, map_sz, 0u, g_b, 2u * g_b,
                           39u, 39u, IN, FF, OUT, st, wt, E, K, 7.0f, xt, T, DS4_GPU_MOE_SUM_F32) &&
                       ds4_gpu_end_commands() &&
                       ds4_gpu_tensor_read(ot, 0, ogot, (uint64_t)T * OUT * 4u), "w1_hy4 new f32");
            verify_tail_words("w1_hy4_exact f32 tail", ot, (uint64_t)T * OUT, 64u);
            check_close_f32("w1_hy4_exact mxfp4 routed_f32", ogot, oref, (uint64_t)T * OUT, 1e-3f);

            unsetenv("DS4_CORE_MOE_PART_BF16");
            poison_tail_words(ot, (uint64_t)T * OUT, 64u);
            require_ok(ds4_gpu_begin_commands() &&
                       ds4_gpu_core_moe_mm_exact_tensor(ot, map, map_sz, 0u, g_b, 2u * g_b,
                           39u, 39u, IN, FF, OUT, st, wt, E, K, 7.0f, xt, T, DS4_GPU_MOE_SUM_F32) &&
                       ds4_gpu_core_moe_mm_exact_tensor(oc1, map, map_sz, 0u, g_b, 2u * g_b,
                           39u, 39u, IN, FF, OUT, st, wt, E, K, 7.0f, xt, 64u, DS4_GPU_MOE_SUM_COMPACT) &&
                       ds4_gpu_end_commands() &&
                       ds4_gpu_tensor_read(ot, 0, ogot, (uint64_t)T * OUT * 4u), "w1_hy4 new");
            verify_tail_words("w1_hy4_exact tail", ot, (uint64_t)T * OUT, 64u);
            check_close_f32("w1_hy4_exact mxfp4 routed+pbf16", ogot, oref, (uint64_t)T * OUT, 2.5e-2f);
            ds4_gpu_tensor *cf0 = ds4_gpu_tensor_alloc(64u * OUT * 4u);
            ds4_gpu_tensor *cf1 = ds4_gpu_tensor_alloc(64u * OUT * 4u);
            float *ch0 = malloc(64u * OUT * 4u), *ch1 = malloc(64u * OUT * 4u);
            require_ok(cf0 && cf1 && ch0 && ch1 &&
                       ds4_gpu_begin_commands() &&
                       ds4_gpu_core_moe_exact_to_f32_tensor(cf0, oc0, 64u * OUT) &&
                       ds4_gpu_core_moe_exact_to_f32_tensor(cf1, oc1, 64u * OUT) &&
                       ds4_gpu_end_commands() &&
                       ds4_gpu_tensor_read(cf0, 0, ch0, 64u * OUT * 4u) &&
                       ds4_gpu_tensor_read(cf1, 0, ch1, 64u * OUT * 4u), "w1_hy4 compact f32");
            check_close_f32("w1_hy4_exact SUM_COMPACT guard", ch1, ch0, 64u * OUT, 1.2e-2f);
            free(ch0); free(ch1); ds4_gpu_tensor_free(cf0); ds4_gpu_tensor_free(cf1);

            t0 = now_sec();
            require_ok(ds4_gpu_begin_commands(), "w1_hy4 b1");
            for (int r = 0; r < 6; r++)
                require_ok(ds4_gpu_core_moe_mm_exact_tensor(ot, map, map_sz, 0u, g_b, 2u * g_b,
                               39u, 39u, IN, FF, OUT, st, wt, E, K, 7.0f, xt, T, DS4_GPU_MOE_SUM_F32), "w1_hy4 r1");
            require_ok(ds4_gpu_end_commands(), "w1_hy4 e1");
            const double ms_new = (now_sec() - t0) * 1e3 / 6.0;
            const double fl = 6.0 * (double)T * K * IN * FF;
            printf("PASS w1_hy4_exact_mxfp4(T=%u,E=512,K=16): fallback=%.2fms(%.1fTF) -> routed32_pbf16=%.2fms(%.1fTF, %.2fx)\n",
                   T, ms_old, fl / (ms_old * 1e9), ms_new, fl / (ms_new * 1e9), ms_old / ms_new);

            free(xh); free(sh); free(wh); free(oref); free(ogot);
            ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(st); ds4_gpu_tensor_free(wt);
            ds4_gpu_tensor_free(ot); ds4_gpu_tensor_free(oc0); ds4_gpu_tensor_free(oc1);
            defer_model_unmap(map, map_sz);
        }
        {
            const uint32_t E = 64u, K = 8u, D = 1024u, T = 256u;
            const uint64_t rb = (uint64_t)(D / 256u) * 210u, eb = rb * D;
            const uint64_t g_b = align_up_u64((uint64_t)E * eb, 256ull);
            const uint64_t norm_off = 3u * g_b;
            const uint64_t map_sz = align_up_u64(norm_off + D * 4u, 65536ull);
            uint8_t *map = mmap(NULL, map_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
            require_ok(map != MAP_FAILED, "w1_muse_rn mmap");
            fill_q6k(map, (uint64_t)E * D * (D / 256u));
            fill_q6k(map + g_b, (uint64_t)E * D * (D / 256u));
            fill_q6k(map + 2u * g_b, (uint64_t)E * D * (D / 256u));
            for (uint32_t i = 0; i < D; i++) ((float *)(map + norm_off))[i] = 1.0f + 0.1f * rng_f32(1.0f);
            require_ok(ds4_gpu_set_model_map(map, map_sz), "w1_muse_rn map");

            float *xh = malloc((size_t)T * D * 4u), *wh = malloc((size_t)T * K * 4u);
            int32_t *sh = malloc((size_t)T * K * 4u);
            float *o0 = malloc((size_t)T * D * 4u), *o1 = malloc((size_t)T * D * 4u);
            require_ok(xh && wh && sh && o0 && o1, "w1_muse_rn host");
            for (size_t i = 0; i < (size_t)T * D; i++) xh[i] = rng_f32(0.4f);
            for (uint32_t t = 0; t < T; t++) {
                for (uint32_t s = 0; s < K; s++) {
                    sh[(size_t)t * K + s] = (int32_t)((t * 5u + s * 7u) % E);
                    wh[(size_t)t * K + s] = (s == 0u) ? 0.86f : 0.02f;
                }
            }
            ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc((uint64_t)T * D * 4u);
            ds4_gpu_tensor *st = ds4_gpu_tensor_alloc((uint64_t)T * K * 4u);
            ds4_gpu_tensor *wt = ds4_gpu_tensor_alloc((uint64_t)T * K * 4u);
            ds4_gpu_tensor *lists = ds4_gpu_tensor_alloc((uint64_t)E * T * 4u);
            ds4_gpu_tensor *counts = ds4_gpu_tensor_alloc((uint64_t)E * 4u);
            ds4_gpu_tensor *mid_full = ds4_gpu_tensor_alloc((uint64_t)T * K * D * 4u);
            ds4_gpu_tensor *mid_tiny = ds4_gpu_tensor_alloc(4u);
            ds4_gpu_tensor *part = ds4_gpu_tensor_alloc((uint64_t)T * K * D * 4u);
            ds4_gpu_tensor *out = ds4_gpu_tensor_alloc((uint64_t)T * D * 4u);
            require_ok(xt && st && wt && lists && counts && mid_full && mid_tiny && part && out, "w1_muse_rn gpu");
            require_ok(ds4_gpu_tensor_write(xt, 0, xh, (uint64_t)T * D * 4u) &&
                       ds4_gpu_tensor_write(st, 0, sh, (uint64_t)T * K * 4u) &&
                       ds4_gpu_tensor_write(wt, 0, wh, (uint64_t)T * K * 4u), "w1_muse_rn wr");

            require_ok(ds4_gpu_begin_commands() &&
                       ds4_gpu_core_moe_build_lists_tensor(lists, counts, st, T, K, E, T) &&
                       ds4_gpu_core_moe_mm_mid_tensor(mid_full, xt, lists, counts, map, map_sz, 0u, g_b,
                           14u, E, T, K, K, D, D, T) &&
                       ds4_gpu_core_moe_mm_down_tensor(part, mid_full, lists, counts, map, map_sz, 2u * g_b,
                           14u, E, T, K, K, D, D, T) &&
                       ds4_gpu_core_moe_reduce_norm_tensor(out, part, wt, st, 0, map, map_sz, norm_off,
                           T, K, K, D, 1e-6f) &&
                       ds4_gpu_end_commands() &&
                       ds4_gpu_tensor_read(out, 0, o0, (uint64_t)T * D * 4u), "w1_muse_rn full");
            require_ok(ds4_gpu_begin_commands() &&
                       ds4_gpu_core_moe_mm_mid_sorted_tensor(mid_tiny, xt, lists, counts, map, map_sz, 0u, g_b,
                           14u, E, T, K, K, D, D, T) &&
                       ds4_gpu_core_moe_mm_down_tensor(part, mid_tiny, lists, counts, map, map_sz, 2u * g_b,
                           14u, E, T, K, K, D, D, T) &&
                       ds4_gpu_core_moe_reduce_norm_tensor(out, part, wt, st, 0, map, map_sz, norm_off,
                           T, K, K, D, 1e-6f) &&
                       ds4_gpu_end_commands() &&
                       ds4_gpu_tensor_read(out, 0, o1, (uint64_t)T * D * 4u), "w1_muse_rn sorted");
            require_0ulp_f32("w1_muse_q6k_sorted_and_reduce_norm_guard", o1, o0, (uint64_t)T * D);

            {
                const uint32_t TM = 16u;
                const uint64_t q4_rb = (uint64_t)(D / 256u) * 144u, q4_eb = q4_rb * D;
                const uint64_t q4_b = align_up_u64((uint64_t)E * q4_eb, 256ull);
                const uint64_t mix_sz = align_up_u64(2u * q4_b + g_b, 65536ull);
                uint8_t *mix_map = mmap(NULL, mix_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
                require_ok(mix_map != MAP_FAILED, "w1_mix_q4_q6 mmap");
                fill_q4k(mix_map, (uint64_t)E * D * (D / 256u));
                fill_q4k(mix_map + q4_b, (uint64_t)E * D * (D / 256u));
                memcpy(mix_map + 2u * q4_b, map + 2u * g_b, (size_t)E * eb);
                require_ok(ds4_gpu_set_model_map(mix_map, mix_sz), "w1_mix_q4_q6 map");

                setenv("DS4_CORE_MOE_NAX16", "1", 1);
                require_ok(ds4_gpu_begin_commands() &&
                           ds4_gpu_core_moe_mm_tensor(out, mix_map, mix_sz, 0u, q4_b, 2u * q4_b,
                               12u, 12u, 14u, q4_eb, q4_rb, q4_eb, eb, rb, D, D, D,
                               st, wt, E, K, 0.0f, xt, TM) &&
                           ds4_gpu_end_commands() &&
                           ds4_gpu_tensor_read(out, 0, o0, (uint64_t)TM * D * 4u), "w1_mix_q4_q6 nax16_env");
                unsetenv("DS4_CORE_MOE_NAX16");
                require_ok(ds4_gpu_begin_commands() &&
                           ds4_gpu_core_moe_mm_tensor(out, mix_map, mix_sz, 0u, q4_b, 2u * q4_b,
                               12u, 12u, 14u, q4_eb, q4_rb, q4_eb, eb, rb, D, D, D,
                               st, wt, E, K, 0.0f, xt, TM) &&
                           ds4_gpu_end_commands() &&
                           ds4_gpu_tensor_read(out, 0, o1, (uint64_t)TM * D * 4u), "w1_mix_q4_q6 auto");
                require_0ulp_f32("w1_mix_q4_q6 T=16 no_nax16_down guard", o1, o0, (uint64_t)TM * D);
                setenv("DS4_QWEN4_MOE_MID_ROUTED", "0", 1);
                setenv("DS4_CORE_MOE_PART_BF16", "0", 1);
                require_ok(ds4_gpu_begin_commands() &&
                           ds4_gpu_core_moe_mm_tensor(out, mix_map, mix_sz, 0u, q4_b, 2u * q4_b,
                               12u, 12u, 14u, q4_eb, q4_rb, q4_eb, eb, rb, D, D, D,
                               st, wt, E, K, 0.0f, xt, TM) &&
                           ds4_gpu_end_commands() &&
                           ds4_gpu_tensor_read(out, 0, o0, (uint64_t)TM * D * 4u), "w1_mix_q4_q6 ref");
                unsetenv("DS4_QWEN4_MOE_MID_ROUTED");
                unsetenv("DS4_CORE_MOE_PART_BF16");
                check_close_f32("w1_mix_q4_q6 T=16 vs unrouted", o1, o0, (uint64_t)TM * D, 2e-2f);
                defer_model_unmap(mix_map, mix_sz);
            }
            printf("PASS w1_muse_q6k_routed_reduce_norm_guard: 0-ULP mid_sorted(4B) vs mid_full + raw part RMSNorm + Q4_K/Q6_K T=16 intact\n");

            free(xh); free(wh); free(sh); free(o0); free(o1);
            ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(st); ds4_gpu_tensor_free(wt);
            ds4_gpu_tensor_free(lists); ds4_gpu_tensor_free(counts);
            ds4_gpu_tensor_free(mid_full); ds4_gpu_tensor_free(mid_tiny);
            ds4_gpu_tensor_free(part); ds4_gpu_tensor_free(out);
            defer_model_unmap(map, map_sz);
        }
    }

    if (bench_enabled("w1_q6k_single_read")) {
        {
            const uint32_t IN = 8192u, OUT = 8192u, NBUF = 6u, TMAX = 16u;
            const uint64_t mat_b = (uint64_t)OUT * (IN / 256u) * 210u;
            const uint64_t stride = align_up_u64(mat_b, 4096ull);
            const uint64_t map_sz = align_up_u64(stride * NBUF, 65536ull);
            uint8_t *map = mmap(NULL, map_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
            require_ok(map != MAP_FAILED, "w1q6 mmap");
            for (uint32_t b = 0; b < NBUF; b++) fill_q6k(map + b * stride, (uint64_t)OUT * (IN / 256u));
            require_ok(ds4_gpu_set_model_map(map, map_sz), "w1q6 map");

            float *xh = malloc((size_t)TMAX * IN * 4u);
            float *ref = malloc((size_t)TMAX * OUT * 4u);
            float *got = malloc((size_t)TMAX * OUT * 4u);
            float *ks0 = malloc((size_t)9u * OUT * 4u), *ks1 = malloc((size_t)9u * OUT * 4u);
            require_ok(xh && ref && got && ks0 && ks1, "w1q6 host");
            for (size_t i = 0; i < (size_t)TMAX * IN; i++) xh[i] = rng_f32(0.5f);
            ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc((uint64_t)TMAX * IN * 4u);
            ds4_gpu_tensor *ot = ds4_gpu_tensor_alloc(((uint64_t)TMAX * OUT + 64u) * 4u);
            ds4_gpu_tensor *x_lo = ds4_gpu_tensor_alloc((uint64_t)9u * 4096u * 4u);
            ds4_gpu_tensor *x_hi = ds4_gpu_tensor_alloc((uint64_t)9u * 4096u * 4u);
            require_ok(xt && ot && x_lo && x_hi, "w1q6 gpu");
            require_ok(ds4_gpu_tensor_write(xt, 0, xh, (uint64_t)TMAX * IN * 4u), "w1q6 wr");
            for (uint32_t r = 0; r < 9u; r++) {
                require_ok(ds4_gpu_tensor_write(x_lo, (uint64_t)r * 4096u * 4u, xh + (size_t)r * IN, 4096u * 4u) &&
                           ds4_gpu_tensor_write(x_hi, (uint64_t)r * 4096u * 4u, xh + (size_t)r * IN + 4096u, 4096u * 4u), "w1q6 xhl");
            }

            require_ok(ds4_gpu_begin_commands(), "w1q6 ref b");
            for (uint32_t t = 0; t < TMAX; t++) {
                ds4_gpu_tensor *xv = ds4_gpu_tensor_view(xt, (uint64_t)t * IN * 4u, (uint64_t)IN * 4u);
                ds4_gpu_tensor *ov = ds4_gpu_tensor_view(ot, (uint64_t)t * OUT * 4u, (uint64_t)OUT * 4u);
                require_ok(xv && ov && ds4_gpu_matmul_quant_tensor(ov, map, map_sz, 0u, 14u, IN, OUT, xv, 1u), "w1q6 r1");
                ds4_gpu_tensor_free(xv); ds4_gpu_tensor_free(ov);
            }
            require_ok(ds4_gpu_end_commands() && ds4_gpu_tensor_read(ot, 0, ref, (uint64_t)TMAX * OUT * 4u), "w1q6 ref e");

            const double tw = now_sec();
            do {
                require_ok(ds4_gpu_begin_commands(), "w1q6 wb");
                for (uint32_t b = 0; b < NBUF; b++)
                    require_ok(ds4_gpu_matmul_q6_K_batch_rows_tensor(ot, map, map_sz, b * stride, IN, OUT, xt, 9u, false), "w1q6 w");
                require_ok(ds4_gpu_end_commands(), "w1q6 we");
            } while ((now_sec() - tw) < 0.15);

            const uint32_t ts[] = { 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 12u, 16u };
            printf("PASS w1_q6k_0ulp(8192x8192,cold_323MB):");
            for (size_t ti = 0; ti < sizeof(ts) / sizeof(ts[0]); ti++) {
                const uint32_t T = ts[ti];
                if (T <= 8u) {
                    fill_nan_tensor(ot, (uint64_t)T * OUT);
                    poison_tail_words(ot, (uint64_t)T * OUT, 64u);
                    require_ok(ds4_gpu_begin_commands() &&
                               ds4_gpu_matmul_quant_tensor(ot, map, map_sz, 0u, 14u, IN, OUT, xt, T) &&
                               ds4_gpu_end_commands() &&
                               ds4_gpu_tensor_read(ot, 0, got, (uint64_t)T * OUT * 4u), "w1q6 quant");
                    verify_tail_words("w1q6 quant tail", ot, (uint64_t)T * OUT, 64u);
                    require_0ulp_f32("w1q6 quant_tensor 0-ULP", got, ref, (uint64_t)T * OUT);
                }

                fill_nan_tensor(ot, (uint64_t)T * OUT);
                poison_tail_words(ot, (uint64_t)T * OUT, 64u);
                require_ok(ds4_gpu_begin_commands() &&
                           ds4_gpu_matmul_q6_K_decode_rows_exact_tensor(ot, map, map_sz, 0u, IN, OUT, xt, T, false) &&
                           ds4_gpu_end_commands() &&
                           ds4_gpu_tensor_read(ot, 0, got, (uint64_t)T * OUT * 4u), "w1q6 exact");
                verify_tail_words("w1q6 exact tail", ot, (uint64_t)T * OUT, 64u);
                require_0ulp_f32("w1q6 decode_rows_exact 0-ULP", got, ref, (uint64_t)T * OUT);

                fill_nan_tensor(ot, (uint64_t)T * OUT);
                poison_tail_words(ot, (uint64_t)T * OUT, 64u);
                require_ok(ds4_gpu_begin_commands() &&
                           ds4_gpu_matmul_q6_K_batch_rows_tensor(ot, map, map_sz, 0u, IN, OUT, xt, T, false) &&
                           ds4_gpu_end_commands() &&
                           ds4_gpu_tensor_read(ot, 0, got, (uint64_t)T * OUT * 4u), "w1q6 batch");
                verify_tail_words("w1q6 batch tail", ot, (uint64_t)T * OUT, 64u);
                require_0ulp_f32("w1q6 batch_rows 0-ULP", got, ref, (uint64_t)T * OUT);

                require_ok(ds4_gpu_begin_commands() &&
                           ds4_gpu_matmul_q6_K_batch_rows_tensor(ot, map, map_sz, 0u, IN, OUT, xt, T, false) &&
                           ds4_gpu_end_commands(), "w1q6 pipe_warm");
                const int reps = 18;
                const double t0 = now_sec();
                require_ok(ds4_gpu_begin_commands(), "w1q6 bb");
                for (int r = 0; r < reps; r++)
                    require_ok(ds4_gpu_matmul_q6_K_batch_rows_tensor(ot, map, map_sz, (uint64_t)(r % (int)NBUF) * stride,
                                                                     IN, OUT, xt, T, false), "w1q6 br");
                require_ok(ds4_gpu_end_commands(), "w1q6 be");
                const double us = (now_sec() - t0) * 1e6 / reps;
                const double bw = (((double)mat_b + (double)T * (IN + OUT) * 4.0) / 1e9) / (us * 1e-6);
                printf(" T%u=%.0fus(%.0fGB/s,%.0f%%)", T, us, bw, 100.0 * bw / peak);
            }
            printf("\n");

            require_ok(ds4_gpu_begin_commands() &&
                       ds4_gpu_matmul_quant_kslice_rows_tensor(ot, map, map_sz, 0u, 14u, IN, 0u, 4096u, OUT, x_lo, 9u) &&
                       ds4_gpu_end_commands() &&
                       ds4_gpu_tensor_read(ot, 0, ks0, (uint64_t)9u * OUT * 4u), "w1q6 ks0");
            require_ok(ds4_gpu_begin_commands() &&
                       ds4_gpu_matmul_quant_kslice_rows_tensor(ot, map, map_sz, 0u, 14u, IN, 4096u, 4096u, OUT, x_hi, 9u) &&
                       ds4_gpu_end_commands() &&
                       ds4_gpu_tensor_read(ot, 0, ks1, (uint64_t)9u * OUT * 4u), "w1q6 ks1");
            for (size_t i = 0; i < (size_t)9u * OUT; i++) ks0[i] += ks1[i];
            check_close_f32("w1q6 kslice_rows T=9 sum", ks0, ref, (uint64_t)9u * OUT, 1e-5f);

            free(xh); free(ref); free(got); free(ks0); free(ks1);
            ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(ot);
            ds4_gpu_tensor_free(x_lo); ds4_gpu_tensor_free(x_hi);
            defer_model_unmap(map, map_sz);
        }
        {
            const uint32_t IN = 8192u, OUT = 202048u;
            const uint64_t mat_b = (uint64_t)OUT * (IN / 256u) * 210u;
            const uint64_t map_sz = align_up_u64(mat_b, 65536ull);
            uint8_t *map = mmap(NULL, map_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
            require_ok(map != MAP_FAILED, "w1q6_lm mmap");
            for (uint64_t b = 0; b < (uint64_t)OUT * (IN / 256u); b++) {
                uint8_t *p = map + b * 210u;
                memset(p, (int)(b & 0x7fu), 192u);
                memset(p + 192u, 3, 16u);
                const uint16_t d = 0x2c00u;
                memcpy(p + 208u, &d, 2u);
            }
            require_ok(ds4_gpu_set_model_map(map, map_sz), "w1q6_lm map");
            float *xh = malloc((size_t)9u * IN * 4u);
            float *r1 = malloc((size_t)OUT * 4u), *g9 = malloc((size_t)9u * OUT * 4u);
            require_ok(xh && r1 && g9, "w1q6_lm host");
            for (size_t i = 0; i < (size_t)9u * IN; i++) xh[i] = rng_f32(0.2f);
            ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc((uint64_t)9u * IN * 4u);
            ds4_gpu_tensor *ot = ds4_gpu_tensor_alloc(((uint64_t)9u * OUT + 64u) * 4u);
            require_ok(xt && ot && ds4_gpu_tensor_write(xt, 0, xh, (uint64_t)9u * IN * 4u), "w1q6_lm wr");
            ds4_gpu_tensor *x8 = ds4_gpu_tensor_view(xt, 8ull * IN * 4u, (uint64_t)IN * 4u);
            require_ok(x8 && ds4_gpu_begin_commands() &&
                       ds4_gpu_matmul_quant_tensor(ot, map, map_sz, 0u, 14u, IN, OUT, x8, 1u) &&
                       ds4_gpu_end_commands() &&
                       ds4_gpu_tensor_read(ot, 0, r1, (uint64_t)OUT * 4u), "w1q6_lm r1");
            ds4_gpu_tensor_free(x8);

            poison_tail_words(ot, (uint64_t)9u * OUT, 64u);
            require_ok(ds4_gpu_begin_commands() &&
                       ds4_gpu_matmul_q6_K_batch_rows_tensor(ot, map, map_sz, 0u, IN, OUT, xt, 9u, false) &&
                       ds4_gpu_end_commands() &&
                       ds4_gpu_tensor_read(ot, 0, g9, (uint64_t)9u * OUT * 4u), "w1q6_lm g9");
            verify_tail_words("w1q6_lm tail", ot, (uint64_t)9u * OUT, 64u);
            require_0ulp_f32("w1q6_lm row8 0-ULP", g9 + 8ull * OUT, r1, OUT);

            const double tw = now_sec();
            do {
                require_ok(ds4_gpu_begin_commands() &&
                           ds4_gpu_matmul_q6_K_batch_rows_tensor(ot, map, map_sz, 0u, IN, OUT, xt, 8u, false) &&
                           ds4_gpu_matmul_q6_K_batch_rows_tensor(ot, map, map_sz, 0u, IN, OUT, xt, 9u, false) &&
                           ds4_gpu_end_commands(), "w1q6_lm warm");
            } while ((now_sec() - tw) < 0.15);
            double ms8 = 0.0, ms9 = 0.0;
            for (int mode = 0; mode < 2; mode++) {
                const uint32_t T = mode == 0 ? 8u : 9u;
                const double t0 = now_sec();
                require_ok(ds4_gpu_begin_commands(), "w1q6_lm b");
                for (int r = 0; r < 4; r++)
                    require_ok(ds4_gpu_matmul_q6_K_batch_rows_tensor(ot, map, map_sz, 0u, IN, OUT, xt, T, false), "w1q6_lm r");
                require_ok(ds4_gpu_end_commands(), "w1q6_lm e");
                if (mode == 0) ms8 = (now_sec() - t0) * 1e3 / 4.0;
                else ms9 = (now_sec() - t0) * 1e3 / 4.0;
            }
            const double bw8 = (((double)mat_b + 8.0 * (IN + OUT) * 4.0) / 1e9) / (ms8 * 1e-3);
            const double bw9 = (((double)mat_b + 9.0 * (IN + OUT) * 4.0) / 1e9) / (ms9 * 1e-3);
            printf("PASS w1_q6k_muse_lm_head(8192x202048,1.358GB,0-ULP): T8=%.2fms(%.1fGB/s,%.1f%%) | T9=%.2fms(%.1fGB/s,%.1f%%)\n",
                   ms8, bw8, 100.0 * bw8 / peak, ms9, bw9, 100.0 * bw9 / peak);
            free(xh); free(r1); free(g9);
            ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(ot);
            defer_model_unmap(map, map_sz);
        }
    }

    if (bench_enabled("w1_cold_matvec_0ulp")) {
        {
            const uint32_t NE = 64u, K = 8u, IN = 4096u, MID = 2048u, OUT = 4096u;
            const uint64_t g_rb = (IN / 256u) * 66u, g_eb = g_rb * MID;
            const uint64_t d_rb = (MID / 256u) * 84u, d_eb = d_rb * OUT;
            const uint64_t g_tot = (uint64_t)NE * g_eb, d_tot = (uint64_t)NE * d_eb;
            const uint64_t map_sz = align_up_u64(2u * g_tot + d_tot, 65536ull);
            uint8_t *map = mmap(NULL, map_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
            require_ok(map != MAP_FAILED, "w1_iq2_q2 mmap");
            fill_iq2xxs(map, (uint64_t)NE * MID * (IN / 256u));
            fill_iq2xxs(map + g_tot, (uint64_t)NE * MID * (IN / 256u));
            fill_q2k(map + 2u * g_tot, (uint64_t)NE * OUT * (MID / 256u));
            require_ok(ds4_gpu_set_model_map(map, map_sz), "w1_iq2_q2 map");

            float *xh = malloc((size_t)IN * 4u);
            float *oref = malloc((size_t)OUT * 4u), *ogot = malloc((size_t)OUT * 4u);
            require_ok(xh && oref && ogot, "w1_iq2_q2 host");
            for (uint32_t i = 0; i < IN; i++) xh[i] = rng_f32(0.5f);
            float wh[8] = {0.15f, 0.15f, 0.14f, 0.13f, 0.12f, 0.11f, 0.10f, 0.10f};
            ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc((uint64_t)IN * 4u);
            ds4_gpu_tensor *wt = ds4_gpu_tensor_alloc((uint64_t)K * 4u);
            ds4_gpu_tensor *ot = ds4_gpu_tensor_alloc(((uint64_t)OUT + 64u) * 4u);
            ds4_gpu_tensor *gt = ds4_gpu_tensor_alloc((uint64_t)K * MID * 4u);
            ds4_gpu_tensor *ut = ds4_gpu_tensor_alloc((uint64_t)K * MID * 4u);
            ds4_gpu_tensor *mt = ds4_gpu_tensor_alloc((uint64_t)K * MID * 4u);
            ds4_gpu_tensor *et = ds4_gpu_tensor_alloc((uint64_t)K * OUT * 4u);
            require_ok(xt && wt && ot && gt && ut && mt && et, "w1_iq2_q2 gpu");
            require_ok(ds4_gpu_tensor_write(xt, 0, xh, (uint64_t)IN * 4u) &&
                       ds4_gpu_tensor_write(wt, 0, wh, sizeof(wh)), "w1_iq2_q2 wr");
            ds4_gpu_tensor *sel_r[8];
            for (int b = 0; b < 8; b++) {
                int32_t s[8];
                for (uint32_t k = 0; k < K; k++) s[k] = b * 8 + (int32_t)k;
                sel_r[b] = ds4_gpu_tensor_alloc(sizeof(s));
                require_ok(sel_r[b] && ds4_gpu_tensor_write(sel_r[b], 0, s, sizeof(s)), "w1_iq2_q2 sel");
            }

            setenv("DS4_METAL_IQ2_PACK_NR", "2", 1);
            setenv("DS4_METAL_Q2_SLOT_SUM_NR", "4", 1);
            require_ok(ds4_gpu_begin_commands() &&
                       ds4_gpu_routed_moe_one_tensor(ot, gt, ut, mt, et, map, map_sz, 0u, g_tot, 2u * g_tot,
                           16u, 10u, g_eb, g_rb, d_eb, d_rb, IN, MID, OUT, sel_r[0], wt, NE, K, 7.0f, xt, NULL, 0u, true) &&
                       ds4_gpu_end_commands() &&
                       ds4_gpu_tensor_read(ot, 0, oref, (uint64_t)OUT * 4u), "w1_iq2_q2 ref");

            const struct { const char *pnr; const char *snr; const char *tag; } cfgs[3] = {
                { "2", "4", "pack2+slot4" },
                { "4", "4", "pack4+slot4" },
                { "4", "8", "pack4+slot8" },
            };
            printf("PASS w1_glm_iq2_q2k_0ulp(4096->2048->4096,K=8,cold_452MB):");
            for (int ci = 0; ci < 3; ci++) {
                setenv("DS4_METAL_IQ2_PACK_NR", cfgs[ci].pnr, 1);
                setenv("DS4_METAL_Q2_SLOT_SUM_NR", cfgs[ci].snr, 1);
                poison_tail_words(ot, OUT, 64u);
                require_ok(ds4_gpu_begin_commands() &&
                           ds4_gpu_routed_moe_one_tensor(ot, gt, ut, mt, et, map, map_sz, 0u, g_tot, 2u * g_tot,
                               16u, 10u, g_eb, g_rb, d_eb, d_rb, IN, MID, OUT, sel_r[0], wt, NE, K, 7.0f, xt, NULL, 0u, true) &&
                           ds4_gpu_end_commands() &&
                           ds4_gpu_tensor_read(ot, 0, ogot, (uint64_t)OUT * 4u), "w1_iq2_q2 run");
                verify_tail_words("w1_iq2_q2 tail", ot, OUT, 64u);
                require_0ulp_f32(cfgs[ci].tag, ogot, oref, OUT);

                const double tw = now_sec();
                do {
                    require_ok(ds4_gpu_begin_commands(), "w1_iq2 wb");
                    for (int b = 0; b < 8; b++)
                        require_ok(ds4_gpu_routed_moe_one_tensor(ot, gt, ut, mt, et, map, map_sz, 0u, g_tot, 2u * g_tot,
                            16u, 10u, g_eb, g_rb, d_eb, d_rb, IN, MID, OUT, sel_r[b], wt, NE, K, 7.0f, xt, NULL, 0u, true), "w1_iq2 w");
                    require_ok(ds4_gpu_end_commands(), "w1_iq2 we");
                } while ((now_sec() - tw) < 0.15);
                const int reps = 32;
                const double t0 = now_sec();
                require_ok(ds4_gpu_begin_commands(), "w1_iq2 b");
                for (int r = 0; r < reps; r++)
                    require_ok(ds4_gpu_routed_moe_one_tensor(ot, gt, ut, mt, et, map, map_sz, 0u, g_tot, 2u * g_tot,
                        16u, 10u, g_eb, g_rb, d_eb, d_rb, IN, MID, OUT, sel_r[r & 7], wt, NE, K, 7.0f, xt, NULL, 0u, true), "w1_iq2 r");
                require_ok(ds4_gpu_end_commands(), "w1_iq2 e");
                const double us = (now_sec() - t0) * 1e6 / reps;
                const double bytes = (double)K * (2.0 * (double)g_eb + (double)d_eb);
                const double bw = (bytes / 1e9) / (us * 1e-6);
                printf(" %s=%.1fus(%.1fGB/s,%.1f%%)", cfgs[ci].tag, us, bw, 100.0 * bw / peak);
            }
            printf("\n");
            unsetenv("DS4_METAL_IQ2_PACK_NR");
            unsetenv("DS4_METAL_Q2_SLOT_SUM_NR");
            for (int b = 0; b < 8; b++) ds4_gpu_tensor_free(sel_r[b]);
            free(xh); free(oref); free(ogot);
            ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(wt); ds4_gpu_tensor_free(ot);
            ds4_gpu_tensor_free(gt); ds4_gpu_tensor_free(ut); ds4_gpu_tensor_free(mt); ds4_gpu_tensor_free(et);
            defer_model_unmap(map, map_sz);
        }
        {
            const uint32_t IN = 4096u, OUT = 151936u, NBUF = 3u;
            const uint64_t row_b = (IN / 32u) * 18u, mat_b = (uint64_t)OUT * row_b;
            uint8_t *wh = malloc((size_t)mat_b);
            float *xh = malloc((size_t)IN * 4u);
            float *r2 = malloc((size_t)OUT * 4u), *g4 = malloc((size_t)OUT * 4u);
            require_ok(wh && xh && r2 && g4, "w1_q40 host");
            fill_q4_0_blocks(wh, (uint64_t)OUT * (IN / 32u));
            for (uint32_t i = 0; i < IN; i++) xh[i] = rng_f32(0.4f);
            ds4_gpu_tensor *wt[3];
            for (uint32_t b = 0; b < NBUF; b++) {
                wt[b] = ds4_gpu_tensor_alloc(mat_b);
                require_ok(wt[b] && ds4_gpu_tensor_write(wt[b], 0, wh, mat_b), "w1_q40 wt");
            }
            ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc((uint64_t)IN * 4u);
            ds4_gpu_tensor *ot = ds4_gpu_tensor_alloc(((uint64_t)OUT + 64u) * 4u);
            ds4_gpu_tensor *stop0 = ds4_gpu_tensor_alloc(4u), *stop1 = ds4_gpu_tensor_alloc(4u);
            uint32_t z0 = 0u, z1 = 1u;
            require_ok(xt && ot && stop0 && stop1 &&
                       ds4_gpu_tensor_write(xt, 0, xh, (uint64_t)IN * 4u) &&
                       ds4_gpu_tensor_write(stop0, 0, &z0, 4u) &&
                       ds4_gpu_tensor_write(stop1, 0, &z1, 4u), "w1_q40 io");

            setenv("DS4_CORE_Q4_0_NR4", "0", 1);
            require_ok(ds4_gpu_begin_commands() &&
                       ds4_gpu_core_matvec_q4_0_weights_tensor(ot, wt[0], IN, OUT, xt) &&
                       ds4_gpu_end_commands() &&
                       ds4_gpu_tensor_read(ot, 0, r2, (uint64_t)OUT * 4u), "w1_q40 nr2");
            setenv("DS4_CORE_Q4_0_NR4", "1", 1);
            poison_tail_words(ot, OUT, 64u);
            require_ok(ds4_gpu_begin_commands() &&
                       ds4_gpu_core_matvec_q4_0_weights_tensor(ot, wt[0], IN, OUT, xt) &&
                       ds4_gpu_end_commands() &&
                       ds4_gpu_tensor_read(ot, 0, g4, (uint64_t)OUT * 4u), "w1_q40 nr4");
            verify_tail_words("w1_q40 nr4 tail", ot, OUT, 64u);
            require_0ulp_f32("w1_q40 nr4 vs nr2 0-ULP", g4, r2, OUT);

            poison_tail_words(ot, OUT, 64u);
            require_ok(ds4_gpu_begin_commands() &&
                       ds4_gpu_core_matvec_q4_0_weights_gated_tensor(ot, wt[0], IN, OUT, xt, stop0) &&
                       ds4_gpu_end_commands() &&
                       ds4_gpu_tensor_read(ot, 0, g4, (uint64_t)OUT * 4u), "w1_q40 gated0");
            verify_tail_words("w1_q40 gated0 tail", ot, OUT, 64u);
            require_0ulp_f32("w1_q40 gated(stop=0) 0-ULP", g4, r2, OUT);

            fill_nan_tensor(ot, OUT);
            require_ok(ds4_gpu_begin_commands() &&
                       ds4_gpu_core_matvec_q4_0_weights_gated_tensor(ot, wt[0], IN, OUT, xt, stop1) &&
                       ds4_gpu_end_commands() &&
                       ds4_gpu_tensor_read(ot, 0, g4, (uint64_t)OUT * 4u), "w1_q40 gated1");
            for (uint32_t i = 0; i < OUT; i++) require_ok(isnan(g4[i]), "w1_q40 gated(stop=1) untouched");

            double us_q4[2] = {0};
            for (int mi = 0; mi < 2; mi++) {
                setenv("DS4_CORE_Q4_0_NR4", mi ? "1" : "0", 1);
                const double tw = now_sec();
                do {
                    require_ok(ds4_gpu_begin_commands(), "w1_q40 wb");
                    for (uint32_t b = 0; b < NBUF; b++)
                        require_ok(ds4_gpu_core_matvec_q4_0_weights_tensor(ot, wt[b], IN, OUT, xt), "w1_q40 w");
                    require_ok(ds4_gpu_end_commands(), "w1_q40 we");
                } while ((now_sec() - tw) < 0.15);
                const int reps = 15;
                const double t0 = now_sec();
                require_ok(ds4_gpu_begin_commands(), "w1_q40 b");
                for (int r = 0; r < reps; r++)
                    require_ok(ds4_gpu_core_matvec_q4_0_weights_tensor(ot, wt[r % (int)NBUF], IN, OUT, xt), "w1_q40 r");
                require_ok(ds4_gpu_end_commands(), "w1_q40 e");
                us_q4[mi] = (now_sec() - t0) * 1e6 / reps;
            }
            unsetenv("DS4_CORE_Q4_0_NR4");
            const double bw2 = ((double)mat_b / 1e9) / (us_q4[0] * 1e-6);
            const double bw4 = ((double)mat_b / 1e9) / (us_q4[1] * 1e-6);
            printf("PASS w1_q4_0_head_0ulp(4096x151936,cold_1.05GB): nr2=%.0fus(%.1fGB/s,%.1f%%) -> nr4=%.0fus(%.1fGB/s,%.1f%%)\n",
                   us_q4[0], bw2, 100.0 * bw2 / peak, us_q4[1], bw4, 100.0 * bw4 / peak);
            for (uint32_t b = 0; b < NBUF; b++) ds4_gpu_tensor_free(wt[b]);
            ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(ot);
            ds4_gpu_tensor_free(stop0); ds4_gpu_tensor_free(stop1);
            free(wh); free(xh); free(r2); free(g4);
        }
        {
            const uint32_t IN = 4096u, MAX_OUT = 65536u, NBUF = 3u, TMAX = 8u;
            const uint64_t max_mat = (uint64_t)MAX_OUT * (IN / 32u) * 34u;
            const uint64_t stride = align_up_u64(max_mat, 4096ull);
            const uint64_t map_sz = align_up_u64(stride * NBUF, 65536ull);
            uint8_t *map = mmap(NULL, map_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
            require_ok(map != MAP_FAILED, "w1_q8r8 mmap");
            for (uint32_t b = 0; b < NBUF; b++) fill_q8_0(map + b * stride, (uint64_t)MAX_OUT * (IN / 32u));
            require_ok(ds4_gpu_set_model_map(map, map_sz), "w1_q8r8 map");
            float *xh = malloc((size_t)TMAX * IN * 4u);
            float *r2 = malloc((size_t)TMAX * MAX_OUT * 4u), *g8 = malloc((size_t)TMAX * MAX_OUT * 4u);
            require_ok(xh && r2 && g8, "w1_q8r8 host");
            for (size_t i = 0; i < (size_t)TMAX * IN; i++) xh[i] = rng_f32(0.4f);
            ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc((uint64_t)TMAX * IN * 4u);
            ds4_gpu_tensor *ot = ds4_gpu_tensor_alloc(((uint64_t)TMAX * MAX_OUT + 64u) * 4u);
            require_ok(xt && ot && ds4_gpu_tensor_write(xt, 0, xh, (uint64_t)TMAX * IN * 4u), "w1_q8r8 wr");

            const uint32_t outs[4] = { 4096u, 8192u, 16384u, 65536u };
            const uint32_t toks[2] = { 3u, 8u };
            for (int oi = 0; oi < 4; oi++) {
                const uint32_t OUT = outs[oi];
                const uint64_t mat_b = (uint64_t)OUT * (IN / 32u) * 34u;
                printf("PASS w1_q8_tok_r8(4096x%u):", OUT);
                for (int ti = 0; ti < 2; ti++) {
                    const uint32_t T = toks[ti];
                    unsetenv("DS4_CORE_Q8_TOK_R8_MIN_OUT");
                    require_ok(ds4_gpu_begin_commands() &&
                               ds4_gpu_matmul_q8_0_tensor(ot, map, map_sz, 0u, IN, OUT, xt, T) &&
                               ds4_gpu_end_commands() &&
                               ds4_gpu_tensor_read(ot, 0, r2, (uint64_t)T * OUT * 4u), "w1_q8 nr2");
                    setenv("DS4_CORE_Q8_TOK_R8_MIN_OUT", "4096", 1);
                    poison_tail_words(ot, (uint64_t)T * OUT, 64u);
                    require_ok(ds4_gpu_begin_commands() &&
                               ds4_gpu_matmul_q8_0_tensor(ot, map, map_sz, 0u, IN, OUT, xt, T) &&
                               ds4_gpu_end_commands() &&
                               ds4_gpu_tensor_read(ot, 0, g8, (uint64_t)T * OUT * 4u), "w1_q8 r8");
                    verify_tail_words("w1_q8 r8 tail", ot, (uint64_t)T * OUT, 64u);
                    require_0ulp_f32("w1_q8 tok r8 vs nr2 0-ULP", g8, r2, (uint64_t)T * OUT);

                    double us_m[2] = {0};
                    for (int mi = 0; mi < 2; mi++) {
                        if (mi == 0) unsetenv("DS4_CORE_Q8_TOK_R8_MIN_OUT");
                        else setenv("DS4_CORE_Q8_TOK_R8_MIN_OUT", "4096", 1);
                        const double tw = now_sec();
                        do {
                            require_ok(ds4_gpu_begin_commands(), "w1_q8 wb");
                            for (uint32_t b = 0; b < NBUF; b++)
                                require_ok(ds4_gpu_matmul_q8_0_tensor(ot, map, map_sz, b * stride, IN, OUT, xt, T), "w1_q8 w");
                            require_ok(ds4_gpu_end_commands(), "w1_q8 we");
                        } while ((now_sec() - tw) < 0.08);
                        const int reps = OUT >= 65536u ? 12 : 30;
                        const double t0 = now_sec();
                        require_ok(ds4_gpu_begin_commands(), "w1_q8 b");
                        for (int r = 0; r < reps; r++)
                            require_ok(ds4_gpu_matmul_q8_0_tensor(ot, map, map_sz, (uint64_t)(r % (int)NBUF) * stride,
                                                                  IN, OUT, xt, T), "w1_q8 r");
                        require_ok(ds4_gpu_end_commands(), "w1_q8 e");
                        us_m[mi] = (now_sec() - t0) * 1e6 / reps;
                    }
                    printf(" T%u:nr2=%.0fus(%.0f%%)->r8=%.0fus(%.0f%%)",
                           T, us_m[0], 100.0 * (((double)mat_b / 1e9) / (us_m[0] * 1e-6)) / peak,
                           us_m[1], 100.0 * (((double)mat_b / 1e9) / (us_m[1] * 1e-6)) / peak);
                }
                printf("\n");
            }
            unsetenv("DS4_CORE_Q8_TOK_R8_MIN_OUT");
            free(xh); free(r2); free(g8);
            ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(ot);
            defer_model_unmap(map, map_sz);
        }
    }

    if (bench_enabled("w1_f32_q8_nax_tails") && mpp_on) {
        {
            const uint32_t IN = 3072u, MAX_OUT = 288u, TMAX = 4096u;
            const uint64_t f32_b = align_up_u64((uint64_t)MAX_OUT * IN * 4u, 4096ull);
            const uint64_t q8_b = align_up_u64((uint64_t)MAX_OUT * (IN / 32u) * 34u, 4096ull);
            const uint64_t map_sz = align_up_u64(f32_b + q8_b, 65536ull);
            uint8_t *map = mmap(NULL, map_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
            require_ok(map != MAP_FAILED, "w1_tails mmap");
            for (uint64_t i = 0; i < (uint64_t)MAX_OUT * IN; i++) ((float *)map)[i] = rng_f32(0.08f);
            fill_q8_0(map + f32_b, (uint64_t)MAX_OUT * (IN / 32u));
            require_ok(ds4_gpu_set_model_map(map, map_sz), "w1_tails map");

            float *xh = malloc((size_t)TMAX * IN * 4u);
            float *oref = malloc((size_t)TMAX * MAX_OUT * 4u);
            float *ogot = malloc((size_t)TMAX * MAX_OUT * 4u);
            require_ok(xh && oref && ogot, "w1_tails host");
            for (size_t i = 0; i < (size_t)TMAX * IN; i++) xh[i] = rng_f32(0.25f);
            ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc((uint64_t)TMAX * IN * 4u);
            ds4_gpu_tensor *ot = ds4_gpu_tensor_alloc(((uint64_t)TMAX * MAX_OUT + 64u) * 4u);
            require_ok(xt && ot && ds4_gpu_tensor_write(xt, 0, xh, (uint64_t)TMAX * IN * 4u), "w1_tails wr");

            const uint32_t outs[] = { 1u, 4u, 5u, 8u, 16u, 24u, 32u, 48u, 72u, 288u };
            const uint32_t ts[]   = { 17u, 64u, 294u, 512u, 4096u };
            for (size_t oi = 0; oi < sizeof(outs) / sizeof(outs[0]); oi++) {
                const uint32_t OUT = outs[oi];
                for (size_t ti = 0; ti < sizeof(ts) / sizeof(ts[0]); ti++) {
                    const uint32_t T = ts[ti];
                    setenv("DS4_METAL_DISABLE_F32_NAX", "1", 1);
                    setenv("DS4_METAL_F32_PREFILL_MM", "0", 1);
                    require_ok(ds4_gpu_begin_commands() &&
                               ds4_gpu_matmul_f32_tensor(ot, map, map_sz, 0u, IN, OUT, xt, T) &&
                               ds4_gpu_end_commands() &&
                               ds4_gpu_tensor_read(ot, 0, oref, (uint64_t)T * OUT * 4u), "w1_f32_tail ref");
                    unsetenv("DS4_METAL_DISABLE_F32_NAX");
                    unsetenv("DS4_METAL_F32_PREFILL_MM");
                    fill_nan_tensor(ot, (uint64_t)T * OUT);
                    poison_tail_words(ot, (uint64_t)T * OUT, 64u);
                    require_ok(ds4_gpu_begin_commands() &&
                               ds4_gpu_matmul_f32_tensor(ot, map, map_sz, 0u, IN, OUT, xt, T) &&
                               ds4_gpu_end_commands() &&
                               ds4_gpu_tensor_read(ot, 0, ogot, (uint64_t)T * OUT * 4u), "w1_f32_tail nax");
                    verify_tail_words("w1_f32_tail poison", ot, (uint64_t)T * OUT, 64u);
                    check_close_f32("w1_f32_tail parity", ogot, oref, (uint64_t)T * OUT, 2e-3f);

                    if (T <= 294u) {
                        require_ok(ds4_gpu_begin_commands(), "w1_q8_tail ref b");
                        for (uint32_t r = 0; r < T; r++) {
                            ds4_gpu_tensor *xv = ds4_gpu_tensor_view(xt, (uint64_t)r * IN * 4u, (uint64_t)IN * 4u);
                            ds4_gpu_tensor *ov = ds4_gpu_tensor_view(ot, (uint64_t)r * OUT * 4u, (uint64_t)OUT * 4u);
                            require_ok(xv && ov && ds4_gpu_matmul_quant_tensor(ov, map, map_sz, f32_b, 8u, IN, OUT, xv, 1u), "w1_q8_tail r1");
                            ds4_gpu_tensor_free(xv); ds4_gpu_tensor_free(ov);
                        }
                        require_ok(ds4_gpu_end_commands() &&
                                   ds4_gpu_tensor_read(ot, 0, oref, (uint64_t)T * OUT * 4u), "w1_q8_tail ref e");
                        fill_nan_tensor(ot, (uint64_t)T * OUT);
                        poison_tail_words(ot, (uint64_t)T * OUT, 64u);
                        ds4_gpu_core_mm_same_input(1);
                        require_ok(ds4_gpu_begin_commands() &&
                                   ds4_gpu_matmul_quant_tensor(ot, map, map_sz, f32_b, 8u, IN, OUT, xt, T) &&
                                   ds4_gpu_end_commands() &&
                                   ds4_gpu_tensor_read(ot, 0, ogot, (uint64_t)T * OUT * 4u), "w1_q8_tail nax");
                        ds4_gpu_core_mm_same_input(0);
                        verify_tail_words("w1_q8_tail poison", ot, (uint64_t)T * OUT, 64u);
                        check_close_f32("w1_q8_tail parity", ogot, oref, (uint64_t)T * OUT, 3e-3f);
                    }
                }
            }
            const double tw = now_sec();
            do {
                require_ok(ds4_gpu_begin_commands() &&
                           ds4_gpu_matmul_quant_tensor(ot, map, map_sz, f32_b, 8u, IN, 24u, xt, 2048u) &&
                           ds4_gpu_matmul_quant_tensor(ot, map, map_sz, f32_b, 8u, IN, 72u, xt, 2048u) &&
                           ds4_gpu_matmul_f32_tensor(ot, map, map_sz, 0u, IN, 48u, xt, 2048u) &&
                           ds4_gpu_end_commands(), "w1_tails warm");
            } while ((now_sec() - tw) < 0.15);
            double us_q8_pair = 0.0, us_f32_48_old = 0.0, us_f32_48_new = 0.0;
            {
                ds4_gpu_core_mm_same_input(1);
                const double t0 = now_sec();
                require_ok(ds4_gpu_begin_commands(), "w1_gdp_q8 b");
                for (int r = 0; r < 24; r++) {
                    require_ok(ds4_gpu_matmul_quant_tensor(ot, map, map_sz, f32_b, 8u, IN, 24u, xt, 2048u) &&
                               ds4_gpu_matmul_quant_tensor(ot, map, map_sz, f32_b, 8u, IN, 72u, xt, 2048u), "w1_gdp_q8");
                }
                require_ok(ds4_gpu_end_commands(), "w1_gdp_q8 e");
                ds4_gpu_core_mm_same_input(0);
                us_q8_pair = (now_sec() - t0) * 1e6 / 24.0;
            }
            for (int mi = 0; mi < 2; mi++) {
                if (mi == 0) { setenv("DS4_METAL_DISABLE_F32_NAX", "1", 1); setenv("DS4_METAL_F32_PREFILL_MM", "0", 1); }
                else { unsetenv("DS4_METAL_DISABLE_F32_NAX"); unsetenv("DS4_METAL_F32_PREFILL_MM"); }
                const double t0 = now_sec();
                require_ok(ds4_gpu_begin_commands(), "w1_f32_48 b");
                for (int r = 0; r < 16; r++)
                    require_ok(ds4_gpu_matmul_f32_tensor(ot, map, map_sz, 0u, IN, 48u, xt, 2048u), "w1_f32_48");
                require_ok(ds4_gpu_end_commands(), "w1_f32_48 e");
                if (mi == 0) us_f32_48_old = (now_sec() - t0) * 1e6 / 16.0;
                else us_f32_48_new = (now_sec() - t0) * 1e6 / 16.0;
            }
            printf("PASS w1_unaligned_nax_tails(10_out_dims,0_OOB): m5_gdp_q8_24+72(T=2048)=%.1fus | f32_3072x48(T=2048) %.1fus -> %.1fus (%.1fx)\n",
                   us_q8_pair, us_f32_48_old, us_f32_48_new, us_f32_48_old / us_f32_48_new);

            free(xh); free(oref); free(ogot);
            ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(ot);
            defer_model_unmap(map, map_sz);
        }
        {
            const uint32_t IN = 5120u, OUT = 384u, T = 2048u;
            const uint64_t map_sz = align_up_u64((uint64_t)IN * OUT * 4u, 65536ull);
            uint8_t *map = mmap(NULL, map_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
            require_ok(map != MAP_FAILED, "w1_v41_rtr mmap");
            float *wf = (float *)map;
            for (uint64_t i = 0; i < (uint64_t)IN * OUT; i++) {
                float v = rng_f32(0.08f);
                uint32_t u = 0;
                memcpy(&u, &v, 4);
                u &= 0xffff0000u;
                memcpy(&v, &u, 4);
                wf[i] = nextafterf(v, v >= 0.0f ? 1.0f : -1.0f);
            }
            require_ok(ds4_gpu_set_model_map(map, map_sz), "w1_v41_rtr map");

            float *xh = malloc((size_t)T * IN * 4u);
            float *whole = malloc((size_t)T * OUT * 4u);
            float *exact = malloc((size_t)T * OUT * 4u);
            float *part = malloc((size_t)T * OUT * 4u);
            require_ok(xh && whole && exact && part, "w1_v41_rtr host");
            for (size_t i = 0; i < (size_t)T * IN; i++) xh[i] = rng_f32(0.3f);
            ds4_gpu_tensor *xt = ds4_gpu_tensor_alloc((uint64_t)T * IN * 4u);
            ds4_gpu_tensor *ot = ds4_gpu_tensor_alloc(((uint64_t)T * OUT + 64u) * 4u);
            ds4_gpu_tensor *pt = ds4_gpu_tensor_alloc(((uint64_t)T * OUT + 64u) * 4u);
            require_ok(xt && ot && pt && ds4_gpu_tensor_write(xt, 0, xh, (uint64_t)T * IN * 4u), "w1_v41_rtr wr");

            setenv("DS4_METAL_DISABLE_F32_NAX", "1", 1);
            require_ok(ds4_gpu_begin_commands() &&
                       ds4_gpu_matmul_f32_tensor(ot, map, map_sz, 0u, IN, OUT, xt, T) &&
                       ds4_gpu_end_commands() &&
                       ds4_gpu_tensor_read(ot, 0, exact, (uint64_t)T * OUT * 4u), "w1_v41_rtr exact");
            double us_old = 0.0, us_new = 0.0;
            const double tw0 = now_sec();
            do {
                require_ok(ds4_gpu_begin_commands() &&
                           ds4_gpu_matmul_f32_tensor(ot, map, map_sz, 0u, IN, OUT, xt, T) &&
                           ds4_gpu_end_commands(), "w1_v41_rtr w0");
            } while ((now_sec() - tw0) < 0.08);
            double t0 = now_sec();
            require_ok(ds4_gpu_begin_commands(), "w1_v41_rtr b0");
            for (int r = 0; r < 16; r++)
                require_ok(ds4_gpu_matmul_f32_tensor(ot, map, map_sz, 0u, IN, OUT, xt, T), "w1_v41_rtr r0");
            require_ok(ds4_gpu_end_commands(), "w1_v41_rtr e0");
            us_old = (now_sec() - t0) * 1e6 / 16.0;

            unsetenv("DS4_METAL_DISABLE_F32_NAX");
            poison_tail_words(ot, (uint64_t)T * OUT, 64u);
            require_ok(ds4_gpu_begin_commands() &&
                       ds4_gpu_matmul_f32_tensor(ot, map, map_sz, 0u, IN, OUT, xt, T) &&
                       ds4_gpu_end_commands() &&
                       ds4_gpu_tensor_read(ot, 0, whole, (uint64_t)T * OUT * 4u), "w1_v41_rtr whole");
            verify_tail_words("w1_v41_rtr tail", ot, (uint64_t)T * OUT, 64u);

            double max_diff = 0.0;
            for (size_t i = 0; i < (size_t)T * OUT; i++) {
                double d = fabs((double)whole[i] - (double)exact[i]);
                if (d > max_diff) max_diff = d;
            }
            require_ok(max_diff <= 1e-4, "w1_v41_rtr bf16split precision");

            const uint32_t slices[10] = { 1u, 7u, 16u, 17u, 33u, 100u, 255u, 256u, 512u, 2047u };
            for (int si = 0; si < 10; si++) {
                const uint32_t n = slices[si];
                const uint32_t first = (n < T) ? ((uint32_t)(si * 73u + 11u) % (T - n)) : 0u;
                ds4_gpu_tensor *xv = ds4_gpu_tensor_view(xt, (uint64_t)first * IN * 4u, (uint64_t)n * IN * 4u);
                poison_tail_words(pt, (uint64_t)n * OUT, 64u);
                require_ok(xv && ds4_gpu_begin_commands() &&
                           ds4_gpu_matmul_f32_plan_tensor(pt, map, map_sz, 0u, IN, OUT, xv, n, T) &&
                           ds4_gpu_end_commands() &&
                           ds4_gpu_tensor_read(pt, 0, part, (uint64_t)n * OUT * 4u), "w1_v41_rtr slice");
                ds4_gpu_tensor_free(xv);
                verify_tail_words("w1_v41_rtr slice tail", pt, (uint64_t)n * OUT, 64u);
                require_0ulp_f32("w1_v41_rtr 10-slice 0-ULP invariance", part, whole + (size_t)first * OUT, (uint64_t)n * OUT);
            }

            t0 = now_sec();
            require_ok(ds4_gpu_begin_commands(), "w1_v41_rtr b1");
            for (int r = 0; r < 16; r++)
                require_ok(ds4_gpu_matmul_f32_tensor(ot, map, map_sz, 0u, IN, OUT, xt, T), "w1_v41_rtr r1");
            require_ok(ds4_gpu_end_commands(), "w1_v41_rtr e1");
            us_new = (now_sec() - t0) * 1e6 / 16.0;
            const double tf = 2.0 * (double)T * IN * OUT / (us_new * 1e6);
            printf("PASS w1_v41_router_plan(5120x384,T=2048,10_slices_0ULP): old=%.1fus -> bf16split_nax=%.1fus (%.2fx, %.1fTF, max_d=%.2e)\n",
                   us_old, us_new, us_old / us_new, tf, max_diff);

            free(xh); free(whole); free(exact); free(part);
            ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(ot); ds4_gpu_tensor_free(pt);
            defer_model_unmap(map, map_sz);
        }
    }
}

int main(void) {
    if (!ds4_gpu_init()) die("ds4_gpu_init failed");
    printf("carbon roofline benchmark: peak_bw=%.1f GB/s\n", peak_bw_gbs());
    test_wave1_core_phase_a();
    test_wave8_roofline();
    test_wave9_roofline();
    if (bench_enabled("m4_flush")) test_m4_inter_cb_ordering();
    if (bench_enabled("dram_bw")) test_dram_bw_probe();
    if (bench_enabled("dispatch_modes")) require_ok(ds4_gpu_bench_dispatch_modes(peak_bw_gbs()), "dispatch_modes");
    if (bench_enabled("nax_prefill")) test_nax_prefill_roofline();
    if (bench_enabled("q8_0")) test_q8_0_dense_decode();
    if (bench_enabled("hy4_grouped")) test_hy4_grouped_nb6_exact();
    if (bench_enabled("tensor_copy")) test_tensor_copy();
    if (bench_enabled("muse_iq2xxs")) test_muse_iq2xxs_moe();
    if (bench_enabled("hy4_tiled")) test_hy4_q4k_q6k_tiled();
    if (bench_enabled("m5_mxfp4")) test_mxfp4_and_qwen_moe();
    if (bench_enabled("dsv41_iq2")) test_dsv41_q2k_down();
    if (bench_enabled("q6k_dense")) test_q6k_dense_toks();
    if (bench_enabled("gqa_long")) test_gqa_attention_long_kv();
    test_prefill_scan_bottlenecks();
    printf("ALL carbon roofline kernel checks passed\n");
    ds4_gpu_cleanup();
    flush_deferred_model_unmaps();
    return 0;
}

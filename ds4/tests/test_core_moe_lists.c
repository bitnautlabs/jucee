#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "ds4.h"
#include "ds4_gpu.h"

bool ds4_log_is_tty(FILE *fp) {
    (void)fp;
    return false;
}

static uint32_t g_rng = 0x9e3779b9u;

static uint32_t urand(void) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    return g_rng;
}

static void require(int ok, const char *what) {
    if (!ok) {
        fprintf(stderr, "test_core_moe_lists: %s failed\n", what);
        exit(1);
    }
}

#define POISON ((int32_t)0x7eadbeef)

static void make_selection(int32_t *sel, uint32_t T, uint32_t S, uint32_t E, bool hot, bool owned) {
    for (uint32_t t = 0; t < T; t++) {
        for (uint32_t s = 0; s < S; s++) {
            int32_t e;
            bool again;
            do {
                e = hot && s == 0 && urand() % 8u ? 3 : (int32_t)(urand() % E);
                again = false;
                for (uint32_t k = 0; k < s; k++) again = again || sel[t * S + k] == e;
            } while (again && S <= E);
            if (owned && urand() % 3u == 0) e = -1;
            else if (owned && urand() % 50u == 0) e = (int32_t)(E + urand() % 7u);
            sel[t * S + s] = e;
        }
    }
}

static int check_call(ds4_gpu_tensor *gsel, ds4_gpu_tensor *glists, ds4_gpu_tensor *gcounts, const int32_t *sel,
                      uint32_t T, uint32_t S, uint32_t E, uint32_t cap, int32_t *lists, int32_t *counts,
                      const char *what) {
    require(ds4_gpu_tensor_write(gsel, 0, sel, (uint64_t)T * S * sizeof(int32_t)), "selection upload");
    for (uint64_t i = 0; i < (uint64_t)E * cap; i++) lists[i] = POISON;
    require(ds4_gpu_tensor_write(glists, 0, lists, (uint64_t)E * cap * sizeof(int32_t)), "lists poison");
    for (uint32_t e = 0; e < E; e++) counts[e] = POISON;
    require(ds4_gpu_tensor_write(gcounts, 0, counts, (uint64_t)E * sizeof(int32_t)), "counts poison");
    require(ds4_gpu_core_moe_build_lists_tensor(glists, gcounts, gsel, T, S, E, cap) != 0, what);
    require(ds4_gpu_synchronize() != 0, "synchronize");
    require(ds4_gpu_tensor_read(glists, 0, lists, (uint64_t)E * cap * sizeof(int32_t)), "lists read");
    require(ds4_gpu_tensor_read(gcounts, 0, counts, (uint64_t)E * sizeof(int32_t)), "counts read");
    uint32_t *want = calloc(E, sizeof(uint32_t));
    require(want != NULL, "host counts");
    for (uint32_t p = 0; p < T * S; p++) {
        const uint32_t e = (uint32_t)sel[p];
        if (e >= E) continue;
        if (want[e] < cap && lists[(uint64_t)e * cap + want[e]] != (int32_t)p) {
            fprintf(stderr, "%s T=%u S=%u E=%u: expert %u entry %u holds %d, the pair order gives %u\n",
                    what, T, S, E, e, want[e], lists[(uint64_t)e * cap + want[e]], p);
            free(want);
            return 0;
        }
        want[e]++;
    }
    for (uint32_t e = 0; e < E; e++) {
        const uint32_t c = want[e] < cap ? want[e] : cap;
        if ((uint32_t)counts[e] != c) {
            fprintf(stderr, "%s T=%u S=%u E=%u: expert %u count %d, want %u\n", what, T, S, E, e, counts[e], c);
            free(want);
            return 0;
        }
        for (uint32_t i = c; i < cap; i++)
            if (lists[(uint64_t)e * cap + i] != POISON) {
                fprintf(stderr, "%s T=%u S=%u E=%u: expert %u entry %u past its count written (%d)\n",
                        what, T, S, E, e, i, lists[(uint64_t)e * cap + i]);
                free(want);
                return 0;
            }
    }
    free(want);
    return 1;
}

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static double time_calls(ds4_gpu_tensor *gsel, ds4_gpu_tensor *glists, ds4_gpu_tensor *gcounts,
                         uint32_t T, uint32_t S, uint32_t E, int n) {
    require(ds4_gpu_core_moe_build_lists_tensor(glists, gcounts, gsel, T, S, E, T) != 0, "warm call");
    require(ds4_gpu_synchronize() != 0, "synchronize");
    const double t0 = now();
    require(ds4_gpu_begin_commands() != 0, "begin");
    for (int i = 0; i < n; i++)
        require(ds4_gpu_core_moe_build_lists_tensor(glists, gcounts, gsel, T, S, E, T) != 0, "timed call");
    require(ds4_gpu_end_commands() != 0, "end");
    require(ds4_gpu_synchronize() != 0, "synchronize");
    return (now() - t0) * 1e6 / n;
}

int main(void) {
    require(ds4_gpu_init() != 0, "Metal init");
    const uint32_t Tmax = 9000, Smax = 10, Emax = 512;
    int32_t *sel = malloc((size_t)Tmax * Smax * sizeof(int32_t));
    int32_t *lists = malloc((size_t)Emax * Tmax * sizeof(int32_t));
    int32_t *counts = malloc(Emax * sizeof(int32_t));
    ds4_gpu_tensor *gsel = ds4_gpu_tensor_alloc((uint64_t)Tmax * Smax * sizeof(int32_t));
    ds4_gpu_tensor *glists = ds4_gpu_tensor_alloc((uint64_t)Emax * Tmax * sizeof(int32_t));
    ds4_gpu_tensor *gcounts = ds4_gpu_tensor_alloc(Emax * sizeof(int32_t));
    require(sel && lists && counts && gsel && glists && gcounts, "buffers");
    static const uint32_t Ts[] = {1, 7, 255, 256, 257, 2048, 2056, 4096, 8192, 9000};
    static const uint32_t Ss[] = {6, 8, 10};
    static const uint32_t Es[] = {16, 128, 256, 384, 512};
    unsigned calls = 0;
    for (int ti = (int)(sizeof(Ts) / sizeof(*Ts)) - 1; ti >= 0; ti--)
        for (size_t si = 0; si < sizeof(Ss) / sizeof(*Ss); si++)
            for (size_t ei = 0; ei < sizeof(Es) / sizeof(*Es); ei++)
                for (int mode = 0; mode < 3; mode++) {
                    const uint32_t T = Ts[ti], S = Ss[si], E = Es[ei];
                    if (S > E) continue;
                    make_selection(sel, T, S, E, mode == 1, mode == 2);
                    const uint32_t cap = T;
                    if (!check_call(gsel, glists, gcounts, sel, T, S, E, cap, lists, counts,
                                    mode == 0 ? "lists" : mode == 1 ? "lists, a hot expert" : "lists, another rank's slots"))
                        return 1;
                    calls++;
                }
    fprintf(stderr, "test_core_moe_lists: %u calls, every list in pair order, every count, nothing past a count: PASS\n",
            calls);
    for (int mode = 0; mode < 2; mode++) {
        const uint32_t T = 8192, S = 10, E = 512;
        make_selection(sel, T, S, E, mode == 1, false);
        setenv("DS4_METAL_MOE_LISTS_SERIAL", "1", 1);
        require(check_call(gsel, glists, gcounts, sel, T, S, E, T, lists, counts, "the serial lists"), "serial");
        const double serial_us = time_calls(gsel, glists, gcounts, T, S, E, 20);
        unsetenv("DS4_METAL_MOE_LISTS_SERIAL");
        require(check_call(gsel, glists, gcounts, sel, T, S, E, T, lists, counts, "the counting sort"), "counting");
        const double sorted_us = time_calls(gsel, glists, gcounts, T, S, E, 20);
        fprintf(stderr, "test_core_moe_lists: T=%u S=%u E=%u%s: the single threadgroup's sort %.1f us a call, "
                "the counting sort %.1f us\n", T, S, E, mode ? ", a hot expert" : "", serial_us, sorted_us);
    }
    ds4_gpu_tensor_free(gsel);
    ds4_gpu_tensor_free(glists);
    ds4_gpu_tensor_free(gcounts);
    free(sel);
    free(lists);
    free(counts);
    ds4_gpu_cleanup();
    return 0;
}

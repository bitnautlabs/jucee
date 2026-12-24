#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "ds4_ssd.h"

static void ssd_io_fill(uint8_t *buf, uint64_t offset, uint64_t len) {
    for (uint64_t i = 0; i < len; i++) {
        const uint64_t p = offset + i;
        buf[i] = (uint8_t)((p * 131u) ^ (p >> 8) ^ (p >> 17));
    }
}

static int ssd_io_write_file(int fd, uint64_t size) {
    uint8_t *gold = malloc((size_t)size);
    if (!gold) return 0;
    ssd_io_fill(gold, 0, size);
    uint64_t at = 0;
    while (at < size) {
        const ssize_t n = pwrite(fd, gold + at, (size_t)(size - at), (off_t)at);
        if (n <= 0) { free(gold); return 0; }
        at += (uint64_t)n;
    }
    free(gold);
    return 1;
}

static int ssd_io_wait_prefetch_chunks(ds4_ssd_io *io, uint64_t want) {
    for (int i = 0; i < 50000; i++) {
        ds4_ssd_io_stats s;
        ds4_ssd_io_get_stats(io, &s);
        if (s.prefetch_chunks >= want) return 1;
        usleep(200);
    }
    return 0;
}

static int ssd_io_test_preemption(void) {
    const uint64_t size = 64ull << 20;
    const uint64_t chunk = 1024;
    FILE *file = tmpfile();
    if (!file || ftruncate(fileno(file), (off_t)size) != 0) {
        if (file) fclose(file);
        return 0;
    }
    const int fd = fileno(file);
    int ok = ssd_io_write_file(fd, size);
    uint8_t *gold = malloc((size_t)size);
    uint8_t *pre = calloc(1, (size_t)size);
    uint8_t *dem = calloc(1, 1u << 20);
    ds4_ssd_io *io = ok && gold && pre && dem ?
        ds4_ssd_io_create(fd, 1, chunk, 0) : NULL;
    if (!ok || !gold || !pre || !dem || !io) ok = 0;
    if (ok) {
        ssd_io_fill(gold, 0, size);
        const ds4_ssd_io_span pre_span = { 0, size, pre };
        ds4_ssd_io_job *prefetch = ds4_ssd_io_submit(
            io, &pre_span, 1, 3, 7, DS4_SSD_IO_PREFETCH);
        ok = prefetch && ds4_ssd_io_job_layer(prefetch) == 3 &&
             ds4_ssd_io_job_expert(prefetch) == 7;
        if (ok) ok = ssd_io_wait_prefetch_chunks(io, 2);
        if (ok) {
            const ds4_ssd_io_span dem_span = { 16ull << 20, 1ull << 20, dem };
            ds4_ssd_io_job *demand = ds4_ssd_io_submit(
                io, &dem_span, 1, 3, 6, DS4_SSD_IO_DEMAND);
            ok = demand && ds4_ssd_io_wait(demand) == DS4_SSD_IO_OK;
            if (ok) {
                ok = ds4_ssd_io_status(prefetch) == -1;
                ds4_ssd_io_stats s;
                ds4_ssd_io_get_stats(io, &s);
                ok = ok && s.demand_jobs == 1 && s.prefetch_jobs == 1 &&
                     s.demand_chunks == (1ull << 20) / chunk &&
                     s.demand_bytes == (1ull << 20) &&
                     s.promoted_jobs == 0;
                ok = ok && memcmp(dem, gold + (16ull << 20), 1ull << 20) == 0;
            }
            if (ok) {
                ok = ds4_ssd_io_wait(prefetch) == DS4_SSD_IO_OK &&
                     memcmp(pre, gold, (size_t)size) == 0;
                ds4_ssd_io_stats s;
                ds4_ssd_io_get_stats(io, &s);
                ok = ok && s.prefetch_bytes == size &&
                     s.prefetch_chunks == size / chunk &&
                     s.demand_bytes == (1ull << 20);
            }
            if (demand) ds4_ssd_io_release(demand);
        }
        if (prefetch) ds4_ssd_io_release(prefetch);
        if (io && ok) {
            uint32_t live = 1, queued = 1, inflight = 1;
            ds4_ssd_io_get_pending(io, &live, &queued, &inflight);
            ok = live == 0 && queued == 0 && inflight == 0;
        }
    }
    if (io) ds4_ssd_io_destroy(io);
    free(gold); free(pre); free(dem);
    fclose(file);
    return ok;
}

static int ssd_io_test_promote(void) {
    const uint64_t size = 8ull << 20;
    const uint64_t chunk = 4096;
    FILE *file = tmpfile();
    if (!file || ftruncate(fileno(file), (off_t)size) != 0) {
        if (file) fclose(file);
        return 0;
    }
    const int fd = fileno(file);
    int ok = ssd_io_write_file(fd, size);
    uint8_t *gold = malloc((size_t)size);
    uint8_t *buf = calloc(1, (size_t)size);
    ds4_ssd_io *io = ok && gold && buf ?
        ds4_ssd_io_create(fd, 1, chunk, 0) : NULL;
    if (!ok || !gold || !buf || !io) ok = 0;
    if (ok) {
        ssd_io_fill(gold, 0, size);
        const ds4_ssd_io_span span = { 0, size, buf };
        ds4_ssd_io_job *job = ds4_ssd_io_submit(
            io, &span, 1, 4, 9, DS4_SSD_IO_PREFETCH);
        ok = job != NULL;
        if (ok) ok = ssd_io_wait_prefetch_chunks(io, 16);
        if (ok) ok = ds4_ssd_io_promote(job) == 1;
        if (ok) ok = ds4_ssd_io_wait(job) == DS4_SSD_IO_OK;
        if (ok) {
            ds4_ssd_io_stats s;
            ds4_ssd_io_get_stats(io, &s);
            ok = s.promoted_jobs == 1 &&
                 s.prefetch_chunks >= 16 &&
                 s.demand_chunks > 0 &&
                 s.prefetch_bytes > 0 && s.demand_bytes > 0 &&
                 s.prefetch_bytes + s.demand_bytes == size &&
                 s.prefetch_chunks + s.demand_chunks == size / chunk;
            ok = ok && memcmp(buf, gold, (size_t)size) == 0;
            ok = ok && ds4_ssd_io_promote(job) == 1;
            ds4_ssd_io_get_stats(io, &s);
            ok = ok && s.promoted_jobs == 1;
        }
        if (job) ds4_ssd_io_release(job);
        if (io && ok) {
            uint32_t live = 1, queued = 1, inflight = 1;
            ds4_ssd_io_get_pending(io, &live, &queued, &inflight);
            ok = live == 0 && queued == 0 && inflight == 0;
        }
    }
    if (io) ds4_ssd_io_destroy(io);
    free(gold); free(buf);
    fclose(file);
    return ok;
}

static int ssd_io_test_cancel(void) {
    const uint64_t size = 16ull << 20;
    const uint64_t chunk = 2048;
    FILE *file = tmpfile();
    if (!file || ftruncate(fileno(file), (off_t)size) != 0) {
        if (file) fclose(file);
        return 0;
    }
    const int fd = fileno(file);
    int ok = ssd_io_write_file(fd, size);
    uint8_t *gold = malloc((size_t)size);
    uint8_t *slot = malloc((size_t)size);
    ds4_ssd_io *io = ok && gold && slot ?
        ds4_ssd_io_create(fd, 1, chunk, 0) : NULL;
    if (!ok || !gold || !slot || !io) ok = 0;
    if (ok) {
        ssd_io_fill(gold, 0, size);
        for (int round = 0; round < 8 && ok; round++) {
            memset(slot, 0xA5, (size_t)size);
            const ds4_ssd_io_span span = { 0, size, slot };
            ds4_ssd_io_job *job = ds4_ssd_io_submit(
                io, &span, 1, 5, round, DS4_SSD_IO_PREFETCH);
            ok = job != NULL;
            if (ok) ok = ssd_io_wait_prefetch_chunks(io,
                (uint64_t)(round + 1) * 2);
            if (ok) ok = ds4_ssd_io_cancel(job) == DS4_SSD_IO_CANCELLED;
            if (ok) {
                uint32_t live = 1, queued = 1, inflight = 1;
                ds4_ssd_io_get_pending(io, &live, &queued, &inflight);
                ok = live == 0 && queued == 0 && inflight == 0;
            }
            if (job) ds4_ssd_io_release(job);
            if (ok) {
                uint32_t live = 1, queued = 1, inflight = 1;
                ds4_ssd_io_get_pending(io, &live, &queued, &inflight);
                ok = live == 0 && queued == 0 && inflight == 0;
            }
        }
        if (ok) {
            ds4_ssd_io_stats s;
            ds4_ssd_io_get_stats(io, &s);
            ok = s.cancelled_jobs == 8 && s.prefetch_jobs == 8 &&
                 s.demand_bytes == 0;
        }
        if (ok) {
            memset(slot, 0x5A, (size_t)size);
            const ds4_ssd_io_span span = { 0, size, slot };
            ds4_ssd_io_job *job = ds4_ssd_io_submit(
                io, &span, 1, 5, 99, DS4_SSD_IO_DEMAND);
            ok = job && ds4_ssd_io_wait(job) == DS4_SSD_IO_OK &&
                 memcmp(slot, gold, (size_t)size) == 0;
            if (job) ds4_ssd_io_release(job);
        }
        if (io && ok) {
            uint32_t live = 1, queued = 1, inflight = 1;
            ds4_ssd_io_get_pending(io, &live, &queued, &inflight);
            ok = live == 0 && queued == 0 && inflight == 0;
        }
    }
    if (io) ds4_ssd_io_destroy(io);
    free(gold); free(slot);
    fclose(file);
    return ok;
}

int main(void) {
    const uint64_t gib = 1ull << 30;
    ds4_ssd_cache_plan p;
    unsetenv("DS4_SSD_AUTO_CACHE_PCT");
    assert(ds4_ssd_auto_cache_plan(100 * gib, 86, 0, 10 * gib, gib, 1000, &p));
    assert(p.model_target_bytes == 86 * gib && p.cache_experts == 76);
    assert(ds4_ssd_auto_cache_plan(100 * gib, 80, 0, 10 * gib, gib, 1000, &p));
    assert(p.model_target_bytes == 80 * gib && p.cache_experts == 70);
    assert(ds4_ssd_auto_cache_plan(100 * gib, 86, 65 * gib, 10 * gib, gib, 1000, &p));
    assert(p.model_target_bytes == 65 * gib && p.cache_experts == 55);
    assert(p.effective_cache_bytes == 55 * gib);
    setenv("DS4_SSD_AUTO_CACHE_PCT", "95", 1);
    assert(ds4_ssd_auto_cache_plan(100 * gib, 86, 65 * gib, 10 * gib, gib, 1000, &p));
    assert(p.model_target_bytes == 65 * gib && p.cache_experts == 55);
    assert(ds4_ssd_auto_cache_plan(100 * gib, 86, 65 * gib, 10 * gib, gib, 8, &p));
    assert(p.cache_experts == 8 && p.effective_cache_bytes == 8 * gib);
    assert(ds4_ssd_auto_cache_plan(100 * gib, 86, 5 * gib, 10 * gib, gib, 1000, &p));
    assert(p.cache_experts == 1);
    assert(!ds4_ssd_auto_cache_plan(0, 86, 0, 0, gib, 0, &p));
    assert(!ds4_ssd_auto_cache_plan(gib, 86, 0, 0, 0, 0, &p));
    assert(!ds4_ssd_auto_cache_plan(gib, 100, 0, 0, gib, 0, &p));
    unsetenv("DS4_SSD_AUTO_CACHE_PCT");

    uint32_t experts = 0;
    uint64_t bytes = 0;
    assert(ds4_parse_streaming_cache_experts_arg("256", &experts, &bytes) && experts == 256 && bytes == 0);
    assert(ds4_parse_streaming_cache_experts_arg("8GB", &experts, &bytes) && experts == 0 && bytes == 8 * gib);
    assert(ds4_parse_streaming_cache_experts_arg("8G", &experts, &bytes) && experts == 0 && bytes == 8 * gib);
    assert(ds4_parse_streaming_cache_experts_arg("8GiB", &experts, &bytes) && experts == 0 && bytes == 8 * gib);
    assert(ds4_parse_streaming_cache_experts_arg("8gib", &experts, &bytes) && experts == 0 && bytes == 8 * gib);
    assert(ds4_parse_streaming_cache_experts_arg("512M", &experts, &bytes) && experts == 0 && bytes == (512ull << 20));
    assert(ds4_parse_streaming_cache_experts_arg("512MiB", &experts, &bytes) && experts == 0 && bytes == (512ull << 20));
    assert(ds4_parse_streaming_cache_experts_arg("512MB", &experts, &bytes) && experts == 0 && bytes == (512ull << 20));
    assert(ds4_parse_streaming_cache_experts_arg("1T", &experts, &bytes) && experts == 0 && bytes == (1ull << 40));
    assert(ds4_parse_streaming_cache_experts_arg("1024KiB", &experts, &bytes) && experts == 0 && bytes == (1024ull << 10));
    assert(!ds4_parse_streaming_cache_experts_arg("", &experts, &bytes));
    assert(!ds4_parse_streaming_cache_experts_arg("0", &experts, &bytes));
    assert(!ds4_parse_streaming_cache_experts_arg("0G", &experts, &bytes));
    assert(!ds4_parse_streaming_cache_experts_arg("0GiB", &experts, &bytes));
    assert(!ds4_parse_streaming_cache_experts_arg("-8G", &experts, &bytes));
    assert(!ds4_parse_streaming_cache_experts_arg("8B", &experts, &bytes));
    assert(!ds4_parse_streaming_cache_experts_arg("8GBB", &experts, &bytes));
    assert(!ds4_parse_streaming_cache_experts_arg("8G ", &experts, &bytes));
    assert(ds4_parse_gib_arg("64", &bytes) && bytes == 64 * gib);
    assert(ds4_parse_gib_arg("64G", &bytes) && bytes == 64 * gib);
    assert(ds4_parse_gib_arg("64GB", &bytes) && bytes == 64 * gib);
    assert(ds4_parse_gib_arg("64GiB", &bytes) && bytes == 64 * gib);
    assert(!ds4_parse_gib_arg("0GiB", &bytes));
    assert(!ds4_parse_gib_arg("64MB", &bytes));
    puts("SSD cache sizing: PASS");
    if (!ssd_io_test_preemption()) {
        fprintf(stderr, "SSD I/O coordinator: DEMAND preempts PREFETCH FAIL\n");
        return 1;
    }
    if (!ssd_io_test_promote()) {
        fprintf(stderr, "SSD I/O coordinator: promote keeps partial chunks FAIL\n");
        return 1;
    }
    if (!ssd_io_test_cancel()) {
        fprintf(stderr, "SSD I/O coordinator: cancel frees slots FAIL\n");
        return 1;
    }
    puts("SSD I/O coordinator: PASS");
    return 0;
}

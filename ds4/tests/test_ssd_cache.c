#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include "ds4_ssd.h"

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
    return 0;
}

#include "ds4_unity.c"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

static int g_failures = 0;

static void check(bool ok, const char *what) {
    if (!ok) {
        fprintf(stderr, "FAIL test_engine_teardown: %s\n", what);
        g_failures++;
    }
}

static void *g_hook_model_map = NULL;
static void *g_hook_mtp_map = NULL;
static void *g_hook_vision_map = NULL;
static size_t g_hook_page_size = 0;
static int g_hook_model_fd = -1;
static int g_hook_mtp_fd = -1;
static int g_hook_vision_fd = -1;
static int g_hook_calls = 0;
static bool g_hook_all_mapped_during_cleanup = false;
static bool g_hook_all_fds_open_during_cleanup = false;

static void on_gpu_cleanup(void) {
    g_hook_calls++;
    const bool m0 = g_hook_model_map && msync(g_hook_model_map, g_hook_page_size, MS_ASYNC) == 0;
    const bool m1 = g_hook_mtp_map && msync(g_hook_mtp_map, g_hook_page_size, MS_ASYNC) == 0;
    const bool m2 = g_hook_vision_map && msync(g_hook_vision_map, g_hook_page_size, MS_ASYNC) == 0;
    g_hook_all_mapped_during_cleanup = m0 && m1 && m2;

    const bool f0 = g_hook_model_fd >= 0 && fcntl(g_hook_model_fd, F_GETFD) != -1;
    const bool f1 = g_hook_mtp_fd >= 0 && fcntl(g_hook_mtp_fd, F_GETFD) != -1;
    const bool f2 = g_hook_vision_fd >= 0 && fcntl(g_hook_vision_fd, F_GETFD) != -1;
    g_hook_all_fds_open_during_cleanup = f0 && f1 && f2;
}

static int make_dummy_fd(void) {
    int pfd[2] = { -1, -1 };
    if (pipe(pfd) != 0) return -1;
    close(pfd[1]);
    return pfd[0];
}

static void test_engine_close_order(void) {
    const size_t page = (size_t)getpagesize();
    void *m0 = mmap(NULL, page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    void *m1 = mmap(NULL, page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    void *m2 = mmap(NULL, page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    const int fd0 = make_dummy_fd();
    const int fd1 = make_dummy_fd();
    const int fd2 = make_dummy_fd();

    check(m0 != MAP_FAILED && m1 != MAP_FAILED && m2 != MAP_FAILED, "anonymous test maps created");
    check(fd0 >= 0 && fd1 >= 0 && fd2 >= 0, "dummy fds created");
    if (m0 == MAP_FAILED || m1 == MAP_FAILED || m2 == MAP_FAILED || fd0 < 0 || fd1 < 0 || fd2 < 0) {
        return;
    }

    ds4_engine *e = calloc(1, sizeof(*e));
    check(e != NULL, "engine allocated");
    if (!e) return;

    e->backend = DS4_BACKEND_METAL;
    e->metal_ready = false;
    e->model.map = m0;
    e->model.size = (uint64_t)page;
    e->model.fd = fd0;
    e->model.ngram_fd = -1;
    e->mtp_model.map = m1;
    e->mtp_model.size = (uint64_t)page;
    e->mtp_model.fd = fd1;
    e->mtp_model.ngram_fd = -1;
    e->vision_model.map = m2;
    e->vision_model.size = (uint64_t)page;
    e->vision_model.fd = fd2;
    e->vision_model.ngram_fd = -1;

    g_hook_model_map = m0;
    g_hook_mtp_map = m1;
    g_hook_vision_map = m2;
    g_hook_page_size = page;
    g_hook_model_fd = fd0;
    g_hook_mtp_fd = fd1;
    g_hook_vision_fd = fd2;
    g_hook_calls = 0;
    g_hook_all_mapped_during_cleanup = false;
    g_hook_all_fds_open_during_cleanup = false;

    ds4_gpu_set_cleanup_test_hook(on_gpu_cleanup);
    ds4_engine_close(e);
    ds4_gpu_set_cleanup_test_hook(NULL);

    check(g_hook_calls == 1, "ds4_gpu_cleanup called once during ds4_engine_close");
    check(g_hook_all_mapped_during_cleanup,
          "primary, mtp, and vision mmaps remain mapped during ds4_gpu_cleanup");
    check(g_hook_all_fds_open_during_cleanup,
          "primary, mtp, and vision fds remain open during ds4_gpu_cleanup");

    errno = 0;
    check(msync(m0, page, MS_ASYNC) == -1 && errno == ENOMEM, "primary mmap unmapped after ds4_engine_close");
    errno = 0;
    check(msync(m1, page, MS_ASYNC) == -1 && errno == ENOMEM, "mtp mmap unmapped after ds4_engine_close");
    errno = 0;
    check(msync(m2, page, MS_ASYNC) == -1 && errno == ENOMEM, "vision mmap unmapped after ds4_engine_close");
    errno = 0;
    check(fcntl(fd0, F_GETFD) == -1 && errno == EBADF, "primary fd closed after ds4_engine_close");
    errno = 0;
    check(fcntl(fd1, F_GETFD) == -1 && errno == EBADF, "mtp fd closed after ds4_engine_close");
    errno = 0;
    check(fcntl(fd2, F_GETFD) == -1 && errno == EBADF, "vision fd closed after ds4_engine_close");
}

static void test_model_close_dontneed_switch(void) {
    unsetenv("DS4_MODEL_CLOSE_DONTNEED");
    check(ds4_model_close_dontneed_enabled(), "MADV_DONTNEED enabled by default");
    setenv("DS4_MODEL_CLOSE_DONTNEED", "0", 1);
    check(!ds4_model_close_dontneed_enabled(), "DS4_MODEL_CLOSE_DONTNEED=0 disables MADV_DONTNEED");
    setenv("DS4_MODEL_CLOSE_DONTNEED", "1", 1);
    check(ds4_model_close_dontneed_enabled(), "DS4_MODEL_CLOSE_DONTNEED=1 enables MADV_DONTNEED");
    unsetenv("DS4_MODEL_CLOSE_DONTNEED");
}

static void test_companion_residency_append_policy(void) {
    const void *primary = (const void *)0x100000;
    const void *drafter = (const void *)0x200000;
    const void *vision = (const void *)0x300000;

    check(!ds4_gpu_model_residency_can_append(1, 0, 0, NULL, primary, 0),
          "initial primary map builds fresh residency set");
    check(ds4_gpu_model_residency_can_append(1, 1, 2, primary, drafter, 0) == 1,
          "companion drafter appends incrementally without clearing residency set");
    check(ds4_gpu_model_residency_can_append(1, 1, 3, primary, vision, 0) == 1,
          "companion vision encoder appends incrementally without clearing residency set");
    check(!ds4_gpu_model_residency_can_append(1, 1, 2, primary, primary, 0),
          "primary map re-registration triggers full clear");
    check(!ds4_gpu_model_residency_can_append(1, 1, 2, primary, drafter, 1),
          "already-viewed map re-registration triggers full clear");
    check(!ds4_gpu_model_residency_can_append(0, 1, 2, primary, drafter, 0),
          "rollback switch forces legacy full clear");
    check(!ds4_gpu_model_residency_can_append(1, 0, 2, primary, drafter, 0),
          "missing residency set takes fresh creation path");
}

static void test_streaming_mlock_ceiling_compute(void) {
    const uint64_t gib = 1024ull * 1024ull * 1024ull;

    const uint64_t stu_phys = 256ull * gib;
    const uint64_t stu_usable = 273631952896ull;
    const uint64_t stu_work = 248ull * gib;
    const uint64_t stu_ceil = 250771275776ull;
    const uint64_t stu_uwire = (stu_phys * 85ull) / 100ull;
    const uint64_t stu_nowire = stu_phys - stu_uwire;
    const uint64_t stu_sys_wired = 9159000000ull;
    const uint64_t stu_cap = ds4_gpu_streaming_budget_compute(
            stu_work, stu_ceil, stu_phys, stu_usable, true,
            stu_uwire, stu_uwire, stu_nowire, stu_sys_wired);
    const uint64_t want_stu = stu_uwire - stu_sys_wired - 2ull * gib;
    check(stu_cap == want_stu, "Studio 256 GiB M5 streaming budget subtracts system wired once from the global wire limit");
    check(stu_cap > 200ull * gib, "Studio 256 GiB M5 streaming budget uses the corrected wireable room");
    check(stu_cap < stu_ceil, "Studio 256 GiB M5 streaming budget strictly tighter than the 233.5 GiB ceiling");

    const uint64_t mbp_phys = 128ull * gib;
    const uint64_t mbp_usable = 136472231936ull;
    const uint64_t mbp_work = 120ull * gib;
    const uint64_t mbp_ceil = 112ull * gib;
    const uint64_t mbp_uwire = 116823110451ull;
    const uint64_t mbp_nowire = 20615843021ull;
    const uint64_t mbp_sys_wired = 5ull * gib;
    const uint64_t mbp_cap = ds4_gpu_streaming_budget_compute(
            mbp_work, mbp_ceil, mbp_phys, mbp_usable, true,
            mbp_uwire, mbp_uwire, mbp_nowire, mbp_sys_wired);
    const uint64_t want_mbp = mbp_uwire - mbp_sys_wired - 2ull * gib;
    check(mbp_cap == want_mbp, "MBP 128 GiB M5 streaming budget subtracts system wired once from the global wire limit");
    check(mbp_cap < mbp_uwire, "MBP 128 GiB M5 streaming budget stays below vm.user_wire_limit");
    const uint64_t mbp_cap_ignoring_no_user = ds4_gpu_streaming_budget_compute(
            mbp_work, mbp_ceil, mbp_phys, mbp_usable, true,
            mbp_uwire, mbp_uwire, 0, mbp_sys_wired);
    check(mbp_cap_ignoring_no_user == mbp_cap,
          "global_no_user_wire_amount is not a second reserve");

    const uint64_t non_mte_cap = ds4_gpu_streaming_budget_compute(
            mbp_work, mbp_ceil, mbp_phys, mbp_usable, false,
            mbp_uwire, mbp_uwire, mbp_nowire, mbp_sys_wired);
    check(non_mte_cap == mbp_cap,
          "non-MTE Mac streaming budget keeps the same wire limit when the MTE cap is not binding");

    const uint64_t mte_only_cap = ds4_gpu_streaming_budget_compute(
            stu_work, 0, stu_phys, stu_usable, true,
            0, 0, 0, stu_sys_wired);
    const uint64_t want_mte_only = (stu_usable - stu_phys / 32ull) - (stu_sys_wired + 4ull * gib);
    check(mte_only_cap == want_mte_only && mte_only_cap < stu_work,
          "CLI launch without --memory-ceiling still enforces M5 MTE unwireable ceiling");

    const uint64_t rank_share = 56ull * gib;
    const uint64_t rank_cap = ds4_gpu_streaming_budget_compute(
            mbp_work, rank_share, mbp_phys, mbp_usable, true,
            mbp_uwire, mbp_uwire, mbp_nowire, mbp_sys_wired);
    check(rank_cap == rank_share, "per-rank memory ceiling share wins when smaller than host wireable cap");

    const uint64_t ctx_6g = 6ull * gib;
    const uint64_t stu_safe = ds4_streaming_safe_model_target(stu_work, stu_cap, ctx_6g);
    const uint64_t want_stu_safe = ((stu_cap - ctx_6g) / gib) * gib;
    check(stu_safe == want_stu_safe && stu_safe >= 190ull * gib,
          "Studio safe target clamps to net stream_limit without 7/8 double-haircut");

    const uint64_t ctx_5g = 5ull * gib;
    const uint64_t mbp_safe = ds4_streaming_safe_model_target(mbp_work, mbp_cap, ctx_5g);
    const uint64_t want_mbp_safe = ((mbp_cap - ctx_5g) / gib) * gib;
    check(mbp_safe == want_mbp_safe && mbp_safe >= 90ull * gib,
          "MBP safe target clamps to net stream_limit without 7/8 double-haircut");

    const uint64_t rank_safe = ds4_streaming_safe_model_target(mbp_work, rank_share, ctx_5g);
    check(rank_safe == 51ull * gib,
          "per-rank stream_limit is not double-haircut by 7/8");

    ds4_ssd_cache_plan plan;
    const uint64_t non_routed = 21ull * gib;
    const uint64_t slot = 26ull * 1024ull * 1024ull;
    check(ds4_ssd_auto_cache_plan(stu_work, 86u, stu_safe, non_routed, slot, 8192u, &plan),
          "auto cache plan succeeds with working_set base and net stream_limit cap");
    check(plan.model_target_bytes == stu_safe,
          "auto cache plan uses full net stream_limit target rather than 86% of stream_limit");
}

static void test_solo_residency_renewal_policy(void) {
    const uint64_t ms = 1000000ull;

    check(ds4_gpu_residency_renew_ms_from_str(NULL) == 1000u,
          "unset DS4_METAL_RESIDENCY_RENEW_MS defaults to 1000 ms");
    check(ds4_gpu_residency_renew_ms_from_str("") == 1000u,
          "empty DS4_METAL_RESIDENCY_RENEW_MS defaults to 1000 ms");
    check(ds4_gpu_residency_renew_ms_from_str("abc") == 1000u,
          "non-numeric DS4_METAL_RESIDENCY_RENEW_MS defaults to 1000 ms");
    check(ds4_gpu_residency_renew_ms_from_str("-5") == 1000u,
          "negative DS4_METAL_RESIDENCY_RENEW_MS defaults to 1000 ms");
    check(ds4_gpu_residency_renew_ms_from_str("+5") == 1000u,
          "signed DS4_METAL_RESIDENCY_RENEW_MS defaults to 1000 ms");
    check(ds4_gpu_residency_renew_ms_from_str("0") == 0u,
          "DS4_METAL_RESIDENCY_RENEW_MS=0 disables solo residency renewal");
    check(ds4_gpu_residency_renew_ms_from_str(" 0 ") == 0u,
          "whitespace-padded zero disables solo residency renewal");
    check(ds4_gpu_residency_renew_ms_from_str("10") == 50u,
          "non-zero renewal below 50 ms clamps to 50 ms floor");
    check(ds4_gpu_residency_renew_ms_from_str("500") == 500u,
          "valid DS4_METAL_RESIDENCY_RENEW_MS parses verbatim");
    check(ds4_gpu_residency_renew_ms_from_str("120000") == 60000u,
          "renewal above 60000 ms clamps to 60000 ms ceiling");

    check(!ds4_gpu_residency_should_renew(0, 200u, 1000u, 1500u * ms, 1000u * ms, 1, 0u, 0u),
          "solo renewal waits until renew_ms elapses");
    check(ds4_gpu_residency_should_renew(0, 200u, 1000u, 2000u * ms, 1000u * ms, 1, 0u, 0u) == 1,
          "solo renewal fires during active batches once renew_ms elapses");
    check(!ds4_gpu_residency_should_renew(0, 200u, 0u, 5000u * ms, 1000u * ms, 1, 0u, 0u),
          "solo renewal stays off when DS4_METAL_RESIDENCY_RENEW_MS=0");
    check(ds4_gpu_residency_should_renew(0, 200u, 1000u, 5000u * ms, 1000u * ms, 0, 10000u * ms, 30000u * ms) == 1,
          "solo renewal continues while idle under keep_warm_ns");
    check(!ds4_gpu_residency_should_renew(0, 200u, 1000u, 5000u * ms, 1000u * ms, 0, 31000u * ms, 30000u * ms),
          "solo renewal stops once idle exceeds keep_warm_ns");
    check(ds4_gpu_residency_should_renew(0, 200u, 1000u, 5000u * ms, 1000u * ms, 1, 31000u * ms, 30000u * ms) == 1,
          "active engine still renews even if keep_warm_ns is configured");
    check(ds4_gpu_residency_should_renew(1, 200u, 0u, 1200u * ms, 1000u * ms, 1, 0u, 0u) == 1,
          "shared-GPU off-queue mode keeps period_ms renewal even when solo renew_ms is 0");
    check(!ds4_gpu_residency_should_renew(1, 200u, 50u, 1100u * ms, 1000u * ms, 1, 0u, 0u),
          "shared-GPU off-queue mode honors period_ms cadence even if tick_ms is shorter");

    const uint64_t gib = 1024ull * 1024ull * 1024ull;
    check(!ds4_gpu_residency_views_approach_working_set(0u, 4u),
          "zero resident views never force off-queue residency even on tiny synthetic working set");
    check(!ds4_gpu_residency_views_approach_working_set(200u * gib, 0u),
          "zero GPU working set does not force off-queue residency");
    check(!ds4_gpu_residency_views_approach_working_set(184u * gib, 248u * gib),
          "74% working-set resident model stays on queue");
    check(!ds4_gpu_residency_views_approach_working_set(((248u * gib) / 25u) * 21u - 1u, 248u * gib),
          "just under 84% of working set stays on queue in solo mode");
    check(ds4_gpu_residency_views_approach_working_set(((248u * gib) / 25u) * 21u, 248u * gib) == 1,
          "exact 84% of working set moves residency sets off queue in solo mode");
    check(ds4_gpu_residency_views_approach_working_set(210u * gib, 248u * gib) == 1,
          "210 GiB model on 248 GiB working set moves residency sets off queue on primary load");
    check(!ds4_gpu_residency_views_approach_working_set(100u * gib, 120u * gib),
          "100 GiB solo model on 120 GiB working set stays on queue");
    check(ds4_gpu_residency_views_approach_working_set(101u * gib, 120u * gib) == 1,
          "101 GiB solo model on 120 GiB working set moves residency sets off queue");
    check(!ds4_gpu_residency_views_approach_working_set_mode(95u * gib, 120u * gib, 1),
          "95 GiB distributed shard on 120 GiB working set stays on queue");
    check(ds4_gpu_residency_views_approach_working_set_mode(99u * gib, 120u * gib, 1) == 1,
          "99 GiB distributed pipeline slice on 120 GiB working set moves residency sets off queue");
    check(!ds4_gpu_residency_views_approach_working_set(330u * gib, 496u * gib),
          "330 GiB solo model on 496 GiB working set stays on queue");
    check(ds4_gpu_residency_views_approach_working_set(429u * gib, 496u * gib) == 1,
          "429 GiB solo model on 496 GiB working set moves residency sets off queue");
}

int main(void) {
    test_engine_close_order();
    test_model_close_dontneed_switch();
    test_companion_residency_append_policy();
    test_streaming_mlock_ceiling_compute();
    test_solo_residency_renewal_policy();
    if (g_failures) {
        fprintf(stderr, "test_engine_teardown: %d failure(s)\n", g_failures);
        return 1;
    }
    puts("test_engine_teardown: ok");
    return 0;
}

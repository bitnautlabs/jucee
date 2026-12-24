#include "ds4_gpu.h"
#include "ds4_tp.h"
#include <mach/mach.h>
#include <malloc/malloc.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#define CHECK(x) do { if (!(x)) { \
    fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); goto done; \
} } while (0)

static int exchange(void *ud, uint32_t layer, uint32_t gate, uint64_t seq) {
    (void)layer; (void)gate;
    return seq == __atomic_add_fetch((uint64_t *)ud, 1, __ATOMIC_RELAXED);
}

static int batch_exchange(void *ud, uint32_t bslot, uint32_t row0, uint32_t rows, uint64_t seq) {
    (void)bslot; (void)row0;
    return rows == 1 && exchange(ud, 0, 1, seq);
}

static int big_exchange(void *ud, uint32_t layer, uint64_t seq,
                         const void *out, void *in, uint64_t bytes,
                         uint64_t in_bytes, uint32_t shape) {
    (void)in_bytes; (void)shape;
    if (bytes != 1024 || !exchange(ud, layer, 1, seq)) return 0;
    memcpy(in, out, (size_t)bytes);
    return 1;
}

static uint64_t phys_footprint(void) {
    task_vm_info_data_t info = {0};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &count) != KERN_SUCCESS)
        return 0;
    return info.phys_footprint;
}

static int check_tensor_memory(void) {
    enum { WARMUP = 8, ROUNDS = 40 };
    const uint64_t bytes = 16u * 1024u * 1024u;
    const uint64_t one_buffer_a_round = (ROUNDS - WARMUP) * bytes;
    const uint64_t bookkeeping = 32u * 1024u * 1024u;
    ds4_gpu_tensor *tensor = NULL;
    uint64_t baseline = 0, footprint = 0;
    int rc = 1;
    CHECK(ds4_gpu_init());
    for (int i = 0; i < ROUNDS; i++) {
        tensor = ds4_gpu_tensor_alloc(bytes);
        CHECK(tensor);
        unsigned char *data = ds4_gpu_tensor_contents(tensor);
        CHECK(data);
        memset(data, i, (size_t)bytes);
        const uint32_t value = (uint32_t)i + 1234u, unwaited = value + 1u;
        uint32_t readback = 0, readback_unwaited = 0;
        CHECK(ds4_gpu_tensor_write(tensor, bytes - sizeof(value), &value, sizeof(value)));
        CHECK(ds4_gpu_tensor_write_unwaited(tensor, 0, &unwaited, sizeof(unwaited)));
        CHECK(ds4_gpu_tensor_read(tensor, bytes - sizeof(value), &readback, sizeof(readback)));
        CHECK(ds4_gpu_tensor_read(tensor, 0, &readback_unwaited, sizeof(readback_unwaited)));
        CHECK(readback == value && readback_unwaited == unwaited && data[4] == (unsigned char)i);
        ds4_gpu_tensor_free(tensor);
        tensor = NULL;
        if (i == WARMUP - 1) baseline = phys_footprint();
        if (i == ROUNDS - 1) footprint = phys_footprint();
    }
    fprintf(stderr, "Metal CPU-touched buffers: footprint %.3f -> %.3f MiB over %d freed 16 MiB tensors "
            "(a buffer kept each round would add %.0f MiB)\n",
            baseline / 1048576.0, footprint / 1048576.0, ROUNDS - WARMUP,
            one_buffer_a_round / 1048576.0);
    CHECK(baseline && footprint <= baseline + bookkeeping);
    puts("Metal CPU-touched buffer lifetime: PASS");
    rc = 0;
done:
    ds4_gpu_tensor_free(tensor);
    ds4_gpu_cleanup();
    return rc;
}

static int check_model_view_overlap(void) {
    const uint64_t mib = 1024ull * 1024ull;
    const uint64_t map_bytes = 1792ull * mib;
    const uint64_t span0_bytes = 1536ull * mib;
    const uint64_t span1_off = 1664ull * mib;
    const uint64_t span1_bytes = 128ull * mib;
    const uint64_t max_tensor = 512ull * mib;
    const uint64_t second_bytes = 128ull * mib;
    const uint64_t slack = 64ull * mib;
    void *map = MAP_FAILED, *map2 = MAP_FAILED;
    int rc = 1;
    setenv("DS4_METAL_MODEL_VIEW_MAX_GIB", "1", 1);
    setenv("DS4_METAL_NO_RESIDENCY", "1", 1);
    setenv("DS4_METAL_NO_MODEL_WARMUP", "1", 1);
    map = mmap(NULL, (size_t)map_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    map2 = mmap(NULL, (size_t)second_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    CHECK(map != MAP_FAILED && map2 != MAP_FAILED);
    CHECK(ds4_gpu_init());
    const uint64_t before = ds4_gpu_current_allocated_size();
    CHECK(ds4_gpu_set_model_map_range(map, map_bytes, 0, span0_bytes, max_tensor));
    const uint64_t after_range = ds4_gpu_current_allocated_size();
    const uint64_t delta_range = after_range > before ? after_range - before : 0;
    fprintf(stderr, "Metal overlapping range: unique %.1f MiB, reported delta %.1f MiB\n",
            (double)span0_bytes / (double)mib, (double)delta_range / (double)mib);
    CHECK(delta_range + slack >= span0_bytes && delta_range <= span0_bytes + slack);
    const uint64_t offs[2] = { 0, span1_off };
    const uint64_t sizes[2] = { span0_bytes, span1_bytes };
    CHECK(ds4_gpu_set_model_map_spans(map, map_bytes, offs, sizes, 2u, max_tensor));
    const uint64_t after_spans = ds4_gpu_current_allocated_size();
    const uint64_t delta_spans = after_spans > before ? after_spans - before : 0;
    const uint64_t unique_spans = span0_bytes + span1_bytes;
    fprintf(stderr, "Metal overlapping spans: unique %.1f MiB, reported delta %.1f MiB\n",
            (double)unique_spans / (double)mib, (double)delta_spans / (double)mib);
    CHECK(delta_spans + slack >= unique_spans && delta_spans <= unique_spans + slack);
    CHECK(ds4_gpu_set_model_map_range(map2, second_bytes, 0, second_bytes, second_bytes));
    const uint64_t after_two = ds4_gpu_current_allocated_size();
    const uint64_t delta_two = after_two > before ? after_two - before : 0;
    const uint64_t unique_two = unique_spans + second_bytes;
    fprintf(stderr, "Metal two maps: unique %.1f MiB, reported delta %.1f MiB\n",
            (double)unique_two / (double)mib, (double)delta_two / (double)mib);
    CHECK(delta_two > delta_spans && delta_two + slack >= unique_two && delta_two <= unique_two + slack);
    puts("Metal overlapping model views allocated size: PASS");
    rc = 0;
done:
    ds4_gpu_cleanup();
    unsetenv("DS4_METAL_MODEL_VIEW_MAX_GIB");
    unsetenv("DS4_METAL_NO_RESIDENCY");
    unsetenv("DS4_METAL_NO_MODEL_WARMUP");
    if (map2 != MAP_FAILED) munmap(map2, (size_t)second_bytes);
    if (map != MAP_FAILED) munmap(map, (size_t)map_bytes);
    return rc;
}

static int check_tp_memory(int mode) {
    ds4_gpu_tensor *a = NULL, *slab = NULL, *out = NULL, *in = NULL;
    uint64_t exchanges = 0;
    int rc = 1;
    CHECK(ds4_gpu_init());
    a = ds4_gpu_tensor_alloc(1024);
    in = ds4_gpu_tensor_alloc(1024);
    slab = ds4_gpu_tensor_alloc(8192);
    CHECK(a && in && slab);
    CHECK(ds4_gpu_tensor_fill_f32(slab, 0, 2048));
    out = ds4_gpu_tensor_view(slab, 4096, 1024);
    CHECK(out);
    CHECK(ds4_gpu_tp_init(0, 2, slab, 0, 4096, 1024, exchange, &exchanges));
    if (mode == 1) ds4_gpu_tp_set_session_batch_mode(1);
    ds4_gpu_tp_set_batch_exchange(batch_exchange);
    ds4_gpu_tp_set_big_exchange(big_exchange);
    float input[256], output[256];
    for (int j = 0; j < 256; j++) input[j] = j / 4.0f;
    CHECK(ds4_gpu_tensor_write(a, 0, input, sizeof(input)));
    size_t baseline = 0;
    for (int i = 0; i < 8192; i++) {
        CHECK(ds4_gpu_begin_commands());
        CHECK(ds4_gpu_add_tensor(out, a, a, 256));
        if (mode == 3) CHECK(ds4_gpu_tp_big_gate_encode(0, 1, out, in, 1024, DS4_TP_BIG_SHAPE_REDUCE));
        else if (mode == 2) CHECK(ds4_gpu_tp_batch_gate_encode(0, 1, 1));
        else CHECK(ds4_gpu_tp_gate_encode(0, 0));
        CHECK(ds4_gpu_end_commands());
        CHECK(!ds4_gpu_tp_failed());
        CHECK(ds4_gpu_tensor_read(mode == 3 ? in : out, 0, output, sizeof(output)));
        for (int j = 0; j < 256; j++) CHECK(output[j] == 2 * input[j]);
        if (i % 1024 == 1023) {
            malloc_statistics_t stats;
            malloc_zone_statistics(NULL, &stats);
            if (!baseline) baseline = stats.size_in_use;
            fprintf(stderr, "Metal TP mode %d: %d gates, heap %.3f MiB\n",
                    mode, i + 1, stats.size_in_use / 1048576.0);
            CHECK(stats.size_in_use <= baseline + 8u * 1024u * 1024u);
        }
    }
    CHECK(__atomic_load_n(&exchanges, __ATOMIC_RELAXED) == 8192);
    puts("Metal TP payloads, ordered loopback exchanges and bounded command heap: PASS");
    rc = 0;
done:
    if (ds4_gpu_commands_active()) ds4_gpu_end_commands();
    ds4_gpu_tp_shutdown();
    ds4_gpu_tensor_free(out);
    ds4_gpu_tensor_free(slab);
    ds4_gpu_tensor_free(in);
    ds4_gpu_tensor_free(a);
    ds4_gpu_cleanup();
    return rc;
}

extern int ds4_gpu_test_metal_encode_caches(void);
extern int ds4_gpu_test_session_residency_ceiling(void);
extern int ds4_gpu_test_companion_residency_incremental(void);
extern int ds4_gpu_test_solo_residency_renewal(void);
extern uint32_t ds4_gpu_test_tp_checksum_u32(const uint32_t *data, uint32_t w0, uint32_t w1);
extern void ds4_gpu_test_tp_batch_coherent_stats(uint64_t *coherent_gates, uint64_t *prefetches);

typedef struct {
    uint64_t seq;
    uint8_t *slab_base;
    uint64_t batch_out_off;
    uint64_t batch_in_off;
    uint64_t slot_stride;
    uint64_t row_bytes;
    uint32_t max_rows;
} tp_batch_loopback_ctx;

static int batch_loopback_exchange(void *ud, uint32_t bslot, uint32_t row0, uint32_t rows, uint64_t seq) {
    tp_batch_loopback_ctx *ctx = (tp_batch_loopback_ctx *)ud;
    if (seq != __atomic_add_fetch(&ctx->seq, 1, __ATOMIC_RELAXED)) return 0;
    if (!rows || rows > ctx->max_rows || row0 > ctx->max_rows - rows) return 0;
    const uint64_t off = (uint64_t)bslot * ctx->slot_stride + (uint64_t)row0 * ctx->row_bytes;
    const float *src = (const float *)(ctx->slab_base + ctx->batch_out_off + off);
    float *dst = (float *)(ctx->slab_base + ctx->batch_in_off + off);
    const uint64_t count = (uint64_t)rows * (ctx->row_bytes / sizeof(float));
    for (uint64_t i = 0; i < count; i++) dst[i] = src[i] + 1.5f;
    return 1;
}

static int check_tp_checksum(void) {
    const uint32_t cap = 262160u;
    uint32_t *buf = (uint32_t *)malloc((size_t)cap * sizeof(uint32_t));
    int rc = 1;
    CHECK(buf != NULL);
    for (uint32_t i = 0; i < cap; i++) buf[i] = i * 2654435761u ^ 0xA5A55A5Au;
    const uint32_t offsets[] = {0u, 1u, 3u, 7u};
    const uint32_t lens[] = {0u, 1u, 2u, 3u, 4u, 5u, 7u, 15u, 16u, 17u, 31u, 32u, 33u, 63u, 64u, 65u, 255u, 2048u, 32768u, 65536u, 131072u, 262144u};
    for (size_t oi = 0; oi < sizeof(offsets) / sizeof(offsets[0]); oi++) {
        for (size_t li = 0; li < sizeof(lens) / sizeof(lens[0]); li++) {
            const uint32_t w0 = offsets[oi];
            const uint32_t w1 = w0 + lens[li];
            uint32_t want = 0u;
            for (uint32_t i = w0; i < w1; i++) want += buf[i];
            const uint32_t got = ds4_gpu_test_tp_checksum_u32(buf, w0, w1);
            CHECK(got == want);
        }
    }
    rc = 0;
done:
    free(buf);
    return rc;
}

static int check_tp_batch_coherent_pass(uint32_t vec_floats, int enable_batch_coherent) {
    const uint32_t layers = vec_floats > 4096u ? 4u : 8u;
    const uint32_t gates_per_layer = (uint32_t)DS4_TP_GATES_PER_LAYER;
    const uint32_t max_rows = (uint32_t)DS4_TP_BATCH_MAX_ROWS;
    const uint32_t n_slots = layers * gates_per_layer;
    const uint64_t row_bytes = (uint64_t)vec_floats * sizeof(float);
    const uint64_t slot_stride = (uint64_t)max_rows * row_bytes;
    const uint64_t flags_off = 0u;
    const uint64_t one_out_off = 4096u;
    const uint64_t batch_out_off = one_out_off + (uint64_t)n_slots * row_bytes;
    const uint64_t batch_in_off = batch_out_off + (uint64_t)n_slots * slot_stride;
    const uint64_t slab_bytes = batch_in_off + (uint64_t)n_slots * slot_stride;
    const uint64_t map_bytes = 256ull * 1024ull;
    ds4_gpu_tensor *src = NULL, *slab = NULL, *res = NULL;
    float *input = NULL, *output = NULL;
    void *map = MAP_FAILED;
    int rc = 1;
    if (enable_batch_coherent) unsetenv("DS4_TP_BATCH_COHERENT_GATES");
    else setenv("DS4_TP_BATCH_COHERENT_GATES", "0", 1);
    map = mmap(NULL, (size_t)map_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    CHECK(map != MAP_FAILED);
    memset(map, 0x5A, (size_t)map_bytes);
    CHECK(ds4_gpu_init());
    CHECK(ds4_gpu_set_model_map_range(map, map_bytes, 0, map_bytes, map_bytes));
    src = ds4_gpu_tensor_alloc(slot_stride);
    res = ds4_gpu_tensor_alloc(slot_stride);
    slab = ds4_gpu_tensor_alloc(slab_bytes);
    input = (float *)malloc((size_t)slot_stride);
    output = (float *)malloc((size_t)slot_stride);
    CHECK(src && res && slab && input && output);
    memset(ds4_gpu_tensor_contents(slab), 0, (size_t)slab_bytes);
    tp_batch_loopback_ctx lctx = {
        .seq = 0,
        .slab_base = (uint8_t *)ds4_gpu_tensor_contents(slab),
        .batch_out_off = batch_out_off,
        .batch_in_off = batch_in_off,
        .slot_stride = slot_stride,
        .row_bytes = row_bytes,
        .max_rows = max_rows,
    };
    ds4_gpu_tp_prefer_coherent_gates(1);
    CHECK(ds4_gpu_tp_init(0, 2, slab, flags_off, one_out_off, row_bytes, exchange, &lctx));
    ds4_gpu_tp_set_batch_slots(batch_out_off, slot_stride);
    ds4_gpu_tp_set_batch_exchange(batch_loopback_exchange);
    ds4_gpu_tp_set_session_batch_mode(1);
    uint32_t row_cases[6];
    uint32_t n_cases = 0;
    row_cases[n_cases++] = 1u;
    if (max_rows >= 2u) row_cases[n_cases++] = 2u;
    if (max_rows >= 4u) row_cases[n_cases++] = 4u;
    if (max_rows / 2u > 4u) row_cases[n_cases++] = max_rows / 2u;
    if (max_rows > 4u) row_cases[n_cases++] = max_rows - 1u;
    if (max_rows > 1u) row_cases[n_cases++] = max_rows;
    const uint32_t rounds = n_cases * 3u;
    uint64_t expected_gates = 0;
    for (uint32_t round = 0; round < rounds; round++) {
        const uint32_t rows = row_cases[round % n_cases];
        const uint32_t elems = rows * vec_floats;
        for (uint32_t j = 0; j < elems; j++) input[j] = (float)((round * 31u + j) % 251u) * 0.25f;
        CHECK(ds4_gpu_tensor_write(src, 0, input, (uint64_t)elems * sizeof(float)));
        CHECK(ds4_gpu_begin_commands());
        for (uint32_t il = 0; il < layers; il++) {
            const uint32_t slot0 = il * gates_per_layer + 0u;
            const uint32_t slot1 = il * gates_per_layer + 1u;
            const uint64_t bytes = (uint64_t)rows * row_bytes;
            ds4_gpu_tensor *out0 = ds4_gpu_tensor_view(slab, batch_out_off + (uint64_t)slot0 * slot_stride, bytes);
            ds4_gpu_tensor *in0 = ds4_gpu_tensor_view(slab, batch_in_off + (uint64_t)slot0 * slot_stride, bytes);
            const uint64_t p_off = 0u, p_len = 65536u;
            int step_ok = out0 && in0 &&
                ds4_gpu_add_tensor(out0, src, src, elems) &&
                ds4_gpu_tp_gate_prefetch_plan(0u, map, map_bytes, &p_off, &p_len, 1u) &&
                ds4_gpu_tp_batch_gate_encode(il, 0u, rows) &&
                ds4_gpu_add_tensor(res, out0, in0, elems);
            ds4_gpu_tensor_free(out0);
            ds4_gpu_tensor_free(in0);
            CHECK(step_ok);
            expected_gates++;
            if (rows == max_rows && max_rows >= 2u) {
                const uint32_t half = max_rows / 2u;
                const uint32_t tail = max_rows - half;
                const uint64_t hbytes = (uint64_t)half * row_bytes;
                const uint64_t tbytes = (uint64_t)tail * row_bytes;
                ds4_gpu_tensor *oa = ds4_gpu_tensor_view(slab, batch_out_off + (uint64_t)slot1 * slot_stride, hbytes);
                ds4_gpu_tensor *ia = ds4_gpu_tensor_view(slab, batch_in_off + (uint64_t)slot1 * slot_stride, hbytes);
                ds4_gpu_tensor *ob = ds4_gpu_tensor_view(slab, batch_out_off + (uint64_t)slot1 * slot_stride + hbytes, tbytes);
                ds4_gpu_tensor *ib = ds4_gpu_tensor_view(slab, batch_in_off + (uint64_t)slot1 * slot_stride + hbytes, tbytes);
                ds4_gpu_tensor *sa = ds4_gpu_tensor_view(src, 0, hbytes);
                ds4_gpu_tensor *sb = ds4_gpu_tensor_view(src, hbytes, tbytes);
                ds4_gpu_tensor *ra = ds4_gpu_tensor_view(res, 0, hbytes);
                ds4_gpu_tensor *rb = ds4_gpu_tensor_view(res, hbytes, tbytes);
                uint64_t seq_a = 0, seq_b = 0;
                int split_ok = oa && ia && ob && ib && sa && sb && ra && rb &&
                    ds4_gpu_add_tensor(oa, sa, sa, half * vec_floats) &&
                    (seq_a = ds4_gpu_tp_batch_gate_publish(il, 1u, 0u, half)) != 0 &&
                    ds4_gpu_add_tensor(ob, sb, sb, tail * vec_floats) &&
                    (seq_b = ds4_gpu_tp_batch_gate_publish(il, 1u, half, tail)) != 0 &&
                    ds4_gpu_tp_batch_gate_wait(seq_a) &&
                    ds4_gpu_add_tensor(ra, oa, ia, half * vec_floats) &&
                    ds4_gpu_tp_batch_gate_wait(seq_b) &&
                    ds4_gpu_add_tensor(rb, ob, ib, tail * vec_floats);
                ds4_gpu_tensor_free(oa);
                ds4_gpu_tensor_free(ia);
                ds4_gpu_tensor_free(ob);
                ds4_gpu_tensor_free(ib);
                ds4_gpu_tensor_free(sa);
                ds4_gpu_tensor_free(sb);
                ds4_gpu_tensor_free(ra);
                ds4_gpu_tensor_free(rb);
                CHECK(split_ok);
                expected_gates += 2u;
            }
        }
        CHECK(ds4_gpu_end_commands());
        CHECK(!ds4_gpu_tp_failed());
        CHECK(ds4_gpu_tensor_read(res, 0, output, (uint64_t)elems * sizeof(float)));
        for (uint32_t j = 0; j < elems; j++) {
            const float want = 4.0f * input[j] + 1.5f;
            CHECK(output[j] == want);
        }
    }
    CHECK(__atomic_load_n(&lctx.seq, __ATOMIC_RELAXED) == expected_gates);
    uint64_t coherent_gates = 0, prefetches = 0;
    ds4_gpu_test_tp_batch_coherent_stats(&coherent_gates, &prefetches);
    fprintf(stderr, "Metal TP session-batch coherent=%d vec=%u max_rows=%u: gates=%llu coherent=%llu prefetches=%llu\n",
            enable_batch_coherent, vec_floats, max_rows, (unsigned long long)expected_gates,
            (unsigned long long)coherent_gates, (unsigned long long)prefetches);
    if (enable_batch_coherent) {
        CHECK(coherent_gates == expected_gates);
        CHECK(prefetches > 0u);
    } else {
        CHECK(coherent_gates == 0u);
        CHECK(prefetches == 0u);
    }
    rc = 0;
done:
    if (ds4_gpu_commands_active()) ds4_gpu_end_commands();
    ds4_gpu_tp_shutdown();
    ds4_gpu_tp_set_batch_slots(0, 0);
    ds4_gpu_tp_prefer_coherent_gates(0);
    unsetenv("DS4_TP_BATCH_COHERENT_GATES");
    free(output);
    free(input);
    ds4_gpu_tensor_free(slab);
    ds4_gpu_tensor_free(res);
    ds4_gpu_tensor_free(src);
    ds4_gpu_cleanup();
    if (map != MAP_FAILED) munmap(map, (size_t)map_bytes);
    return rc;
}

static int check_tp_batch_coherent(void) {
    if (check_tp_checksum()) return 1;
    if (check_tp_batch_coherent_pass(4096u, 1)) return 1;
    if (check_tp_batch_coherent_pass(16384u, 1)) return 1;
    if (check_tp_batch_coherent_pass(256u, 1)) return 1;
    if (check_tp_batch_coherent_pass(4096u, 0)) return 1;
    puts("Metal TP session-batch coherent gates, split publish, prefetch and rollback: PASS");
    return 0;
}

static int check_encode_caches(void) {
    int rc = 1;
    CHECK(ds4_gpu_test_metal_encode_caches());
    puts("Metal encode caches, model view index and view pool: PASS");
    rc = 0;
done:
    return rc;
}

static int check_session_residency_ceiling(void) {
    int rc = 1;
    CHECK(ds4_gpu_test_session_residency_ceiling());
    puts("Metal session residency budget respects memory ceiling: PASS");
    rc = 0;
done:
    return rc;
}

static int check_companion_residency_incremental(void) {
    int rc = 1;
    CHECK(ds4_gpu_test_companion_residency_incremental());
    puts("Metal companion residency appends incrementally without clearing primary set: PASS");
    rc = 0;
done:
    return rc;
}

static int check_solo_residency_renewal(void) {
    int rc = 1;
    CHECK(ds4_gpu_test_solo_residency_renewal());
    puts("Metal solo residency renews without command buffer commits during active batches: PASS");
    rc = 0;
done:
    return rc;
}

typedef struct {
    int release;
    int delay_ms;
    int ret;
} tp_hang_exchange_ctx;

static double test_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static int stalled_exchange(void *ud, uint32_t layer, uint32_t gate, uint64_t seq) {
    (void)layer; (void)gate; (void)seq;
    tp_hang_exchange_ctx *ctx = (tp_hang_exchange_ctx *)ud;
    if (ctx->delay_ms > 0) {
        usleep((useconds_t)ctx->delay_ms * 1000u);
        return ctx->ret;
    }
    for (int i = 0; i < 600 && !__atomic_load_n(&ctx->release, __ATOMIC_ACQUIRE); i++)
        usleep(5000);
    return ctx->ret;
}

static int stalled_batch_exchange(void *ud, uint32_t bslot, uint32_t row0, uint32_t rows, uint64_t seq) {
    (void)bslot; (void)row0; (void)rows;
    return stalled_exchange(ud, 0, 1, seq);
}

static int check_tp_coherent_safety(void) {
    ds4_gpu_tensor *a = NULL, *slab = NULL, *out = NULL;
    tp_hang_exchange_ctx *active_stall = NULL;
    int rc = 1;
    CHECK(ds4_gpu_init());
    a = ds4_gpu_tensor_alloc(1024);
    slab = ds4_gpu_tensor_alloc(65536);
    CHECK(a && slab);
    CHECK(ds4_gpu_tensor_fill_f32(slab, 0, 16384));
    out = ds4_gpu_tensor_view(slab, 4096, 1024);
    CHECK(out);
    float input[256], output[256];
    for (int j = 0; j < 256; j++) input[j] = (float)j * 0.25f;
    CHECK(ds4_gpu_tensor_write(a, 0, input, sizeof(input)));

    tp_hang_exchange_ctx stall = { .release = 0, .delay_ms = 0, .ret = 0 };
    active_stall = &stall;
    ds4_gpu_tp_prefer_coherent_gates(1);
    CHECK(ds4_gpu_tp_init(0, 2, slab, 0, 4096, 1024, stalled_exchange, &stall));
    CHECK(ds4_gpu_begin_commands());
    CHECK(ds4_gpu_add_tensor(out, a, a, 256));
    CHECK(ds4_gpu_tp_gate_encode(0, 0));
    const double t0 = test_now_ms();
    const int end_ok = ds4_gpu_end_commands();
    const double timeout_ms = test_now_ms() - t0;
    const int failed_before_unblock = ds4_gpu_tp_failed();
    fprintf(stderr, "Metal TP coherent wait timeout: %.1f ms (end_ok=%d failed=%d)\n",
            timeout_ms, end_ok, failed_before_unblock);
    CHECK(end_ok == 1);
    CHECK(failed_before_unblock == 1);
    if (!getenv("DS4_TP_COHERENT_MAX_SPINS"))
        CHECK(timeout_ms < 3000.0);
    CHECK(ds4_gpu_begin_commands());
    CHECK(ds4_gpu_tp_gate_encode(0, 1) == 0);
    CHECK(ds4_gpu_end_commands());
    __atomic_store_n(&stall.release, 1, __ATOMIC_RELEASE);
    active_stall = NULL;
    ds4_gpu_tp_shutdown();

    tp_hang_exchange_ctx bstall = { .release = 0, .delay_ms = 0, .ret = 0 };
    active_stall = &bstall;
    CHECK(ds4_gpu_tp_init(0, 2, slab, 0, 4096, 1024, exchange, &bstall));
    ds4_gpu_tp_set_batch_slots(8192, 4096);
    ds4_gpu_tp_set_batch_exchange(stalled_batch_exchange);
    ds4_gpu_tp_set_session_batch_mode(1);
    CHECK(ds4_gpu_begin_commands());
    CHECK(ds4_gpu_add_tensor(out, a, a, 256));
    CHECK(ds4_gpu_tp_batch_gate_encode(0, 0, 1));
    const double tb0 = test_now_ms();
    const int bend_ok = ds4_gpu_end_commands();
    const double btimeout_ms = test_now_ms() - tb0;
    const int bfailed = ds4_gpu_tp_failed();
    fprintf(stderr, "Metal TP batch coherent wait timeout: %.1f ms (end_ok=%d failed=%d)\n",
            btimeout_ms, bend_ok, bfailed);
    CHECK(bend_ok == 1);
    CHECK(bfailed == 1);
    if (!getenv("DS4_TP_COHERENT_MAX_SPINS"))
        CHECK(btimeout_ms < 3000.0);
    __atomic_store_n(&bstall.release, 1, __ATOMIC_RELEASE);
    active_stall = NULL;
    ds4_gpu_tp_shutdown();
    ds4_gpu_tp_set_batch_slots(0, 0);

    tp_hang_exchange_ctx fail = { .release = 1, .delay_ms = 20, .ret = 0 };
    CHECK(ds4_gpu_tp_init(0, 2, slab, 0, 4096, 1024, stalled_exchange, &fail));
    CHECK(ds4_gpu_begin_commands());
    CHECK(ds4_gpu_add_tensor(out, a, a, 256));
    CHECK(ds4_gpu_tp_gate_encode(0, 0));
    const double t1 = test_now_ms();
    CHECK(ds4_gpu_end_commands());
    const double abort_ms = test_now_ms() - t1;
    fprintf(stderr, "Metal TP coherent wait abort on exchange failure: %.1f ms (failed=%d)\n",
            abort_ms, ds4_gpu_tp_failed());
    CHECK(ds4_gpu_tp_failed() == 1);
    CHECK(abort_ms < 250.0);
    ds4_gpu_tp_shutdown();

    uint64_t unused_ex = 0;
    CHECK(ds4_gpu_tp_init(0, 2, slab, 0, 4096, 1024, exchange, &unused_ex));
    CHECK(ds4_gpu_begin_commands());
    CHECK(ds4_gpu_add_tensor(out, a, a, 256));
    CHECK(ds4_gpu_tp_gate_encode(0, 0));
    ds4_gpu_tp_world_fail();
    CHECK(ds4_gpu_end_commands());
    CHECK(ds4_gpu_tp_failed() == 1);
    ds4_gpu_tp_shutdown();

    uint64_t exchanges = 0;
    CHECK(ds4_gpu_tp_init(1, 2, slab, 0, 4096, 1024, exchange, &exchanges));
    ds4_gpu_tp_keepalive_idle(1);
    usleep(30000);
    ds4_gpu_tp_keepalive_idle(0);
    CHECK(ds4_gpu_begin_commands());
    CHECK(ds4_gpu_add_tensor(out, a, a, 256));
    CHECK(ds4_gpu_tp_gate_encode(0, 0));
    CHECK(ds4_gpu_end_commands());
    CHECK(!ds4_gpu_tp_failed());
    CHECK(ds4_gpu_tensor_read(out, 0, output, sizeof(output)));
    for (int j = 0; j < 256; j++) CHECK(output[j] == 2.0f * input[j]);
    ds4_gpu_tp_shutdown();

    puts("Metal TP coherent wait timeout, abort and idle keepalive drain: PASS");
    rc = 0;
done:
    if (active_stall) __atomic_store_n(&active_stall->release, 1, __ATOMIC_RELEASE);
    if (ds4_gpu_commands_active()) ds4_gpu_end_commands();
    ds4_gpu_tp_shutdown();
    ds4_gpu_tp_set_batch_slots(0, 0);
    ds4_gpu_tp_prefer_coherent_gates(0);
    ds4_gpu_tensor_free(out);
    ds4_gpu_tensor_free(slab);
    ds4_gpu_tensor_free(a);
    ds4_gpu_cleanup();
    return rc;
}

int main(int argc, char **argv) {
    if (argc == 2) {
        if (!strcmp(argv[1], "caches")) return check_encode_caches();
        if (!strcmp(argv[1], "residency")) return check_session_residency_ceiling() || check_companion_residency_incremental() || check_solo_residency_renewal();
        if (!strcmp(argv[1], "buffers")) return check_tensor_memory() || check_model_view_overlap() || check_encode_caches() || check_session_residency_ceiling() || check_companion_residency_incremental() || check_solo_residency_renewal();
        if (!strcmp(argv[1], "overlap")) return check_model_view_overlap();
        if (!strcmp(argv[1], "batch-coherent")) return check_tp_batch_coherent();
        if (!strcmp(argv[1], "coherent-safety")) return check_tp_coherent_safety();
        if (!strcmp(argv[1], "batch")) return check_tp_memory(2) || check_tp_batch_coherent() || check_tp_coherent_safety();
        const char *modes[] = {"row", "session", "batch", "big"};
        for (int i = 0; i < 4; i++)
            if (!strcmp(argv[1], modes[i])) return check_tp_memory(i);
    }
    if (argc != 1) {
        fprintf(stderr, "usage: %s [caches|residency|buffers|overlap|row|session|batch|batch-coherent|coherent-safety|big]\n", argv[0]);
        return 2;
    }
    ds4_gpu_tensor *a = NULL, *b = NULL;
    int rc = 1;
    CHECK(ds4_gpu_init());
    a = ds4_gpu_tensor_alloc(1024);
    b = ds4_gpu_tensor_alloc(1024);
    CHECK(a && b);
    float input[256], output[256];
    for (int i = 0; i < 256; i++) input[i] = (float)i / 4.0f;
    CHECK(ds4_gpu_tensor_write(a, 0, input, sizeof(input)));
    size_t baseline = 0;
    for (int i = 0; i < 8192; i++) {
        CHECK(ds4_gpu_begin_commands());
        for (int j = 0; j < 8; j++) {
            CHECK(ds4_gpu_add_tensor(b, a, a, 256));
            CHECK(ds4_gpu_tensor_copy(b, 0, a, 0, sizeof(input)));
            if (j == 3 && i % 2) CHECK(ds4_gpu_flush_commands());
        }
        CHECK(ds4_gpu_add_tensor(b, a, a, 256));
        CHECK(ds4_gpu_end_commands());
        CHECK(ds4_gpu_tensor_read(b, 0, output, sizeof(output)));
        for (int j = 0; j < 256; j++) CHECK(output[j] == 2.0f * input[j]);
        if (i % 1024 == 1023) {
            malloc_statistics_t stats;
            malloc_zone_statistics(NULL, &stats);
            if (!baseline) baseline = stats.size_in_use;
            fprintf(stderr, "Metal copies: %d batches, heap %.3f MiB\n",
                    i + 1, stats.size_in_use / 1048576.0);
            CHECK(stats.size_in_use <= baseline + 8u * 1024u * 1024u);
        }
    }
    puts("Metal copy contents, asynchronous flush and bounded command heap: PASS");
    rc = 0;
done:
    if (ds4_gpu_commands_active()) ds4_gpu_end_commands();
    ds4_gpu_tensor_free(a);
    ds4_gpu_tensor_free(b);
    ds4_gpu_cleanup();
    return rc;
}

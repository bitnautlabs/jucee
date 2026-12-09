#include "ds4_gpu.h"
#include <mach/mach.h>
#include <malloc/malloc.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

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

static int check_encode_caches(void) {
    int rc = 1;
    CHECK(ds4_gpu_test_metal_encode_caches());
    puts("Metal encode caches, model view index and view pool: PASS");
    rc = 0;
done:
    return rc;
}

int main(int argc, char **argv) {
    if (argc == 2) {
        if (!strcmp(argv[1], "caches")) return check_encode_caches();
        if (!strcmp(argv[1], "buffers")) return check_tensor_memory() || check_model_view_overlap() || check_encode_caches();
        if (!strcmp(argv[1], "overlap")) return check_model_view_overlap();
        const char *modes[] = {"row", "session", "batch", "big"};
        for (int i = 0; i < 4; i++)
            if (!strcmp(argv[1], modes[i])) return check_tp_memory(i);
    }
    if (argc != 1) {
        fprintf(stderr, "usage: %s [caches|buffers|overlap|row|session|batch|big]\n", argv[0]);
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

bool ds4_tp_slot_copy(ds4_gpu_tensor *dst, const ds4_gpu_tensor *src, uint64_t bytes) {
    ds4_gpu_tensor *d[4] = { dst, NULL, NULL, NULL };
    const ds4_gpu_tensor *sv[4] = { src, NULL, NULL, NULL };
    const uint64_t off[4] = { 0, 0, 0, 0 };
    const uint64_t b[4] = { bytes, 0, 0, 0 };
    return ds4_gpu_tensor_copy4(d, off, sv, off, b, 1) != 0;
}

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#define DS4_TP_COHERENT_BATCH_WORD 8u

static id<MTLComputePipelineState> g_tp_coherent_wait;

static id<MTLBuffer> g_tp_coherent_buffer;
#define DS4_TP_COHERENT_MAX_SPINS_DEFAULT (1u << 22)
#define DS4_TP_COHERENT_ABORT_SENTINEL 0xffffffffu

static inline int ds4_gpu_tp_failed_load(void) {
    return __atomic_load_n(&g_tp_failed_flag, __ATOMIC_ACQUIRE);
}

static inline int ds4_gpu_tp_failed_mark(void) {
    return __atomic_exchange_n(&g_tp_failed_flag, 1, __ATOMIC_SEQ_CST);
}

static uint32_t ds4_gpu_tp_coherent_max_spins(void) {
    if (!g_tp_coherent_max_spins) {
        const uint32_t fallback = g_tp_coherent_calibrated_spins
            ? g_tp_coherent_calibrated_spins
            : DS4_TP_COHERENT_MAX_SPINS_DEFAULT;
        g_tp_coherent_max_spins = (uint32_t)ds4_gpu_env_u64("DS4_TP_COHERENT_MAX_SPINS",
                                                           fallback, 1024u, 0xffffffffu);
    }
    return g_tp_coherent_max_spins;
}

static int ds4_gpu_tp_batch_gate_wait_seq(uint64_t seq, bool coherent, uint32_t role) {
    if (role == DS4_TP_ROLE_SEND) return 1;
    if (!g_batch_cb || seq == 0 || ds4_gpu_tp_failed()) return 0;
    @autoreleasepool {
        if (coherent) {
            const uint32_t release = (uint32_t)seq;
            const uint32_t max_spins = ds4_gpu_tp_coherent_max_spins();
            id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(g_batch_cb);
            [enc setComputePipelineState:g_tp_coherent_wait];
            [enc setBuffer:g_tp_coherent_buffer
                    offset:(NSUInteger)DS4_TP_COHERENT_BATCH_WORD * sizeof(uint32_t)
                   atIndex:0];
            [enc setBytes:&release length:sizeof(release) atIndex:1];
            [enc setBytes:&max_spins length:sizeof(max_spins) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            ds4_gpu_end_compute_encoder(g_batch_cb, enc);
        } else {
            ds4_gpu_close_batch_encoder();
            [g_batch_cb encodeWaitForEvent:g_tp_batch_cpu_event value:seq];
        }
        return 1;
    }
}

#define DS4_TP_BATCH_FLAG_TAG 0x80000000u

#define DS4_TP_POLL_LINES 8192u

#define DS4_TP_POLL_LINE_BYTES 128u

#define DS4_TP_POLL_RING 16u

#define DS4_TP_PREFETCH_BYTES_PER_US 450000ull

#define DS4_TP_PREFETCH_MARGIN_US 8.0

#define DS4_TP_POLL_MAX_INFLIGHT 32u

#define DS4_TP_PUBLISH_PARTS_MAX 16u

#define DS4_TP_BALANCE_MAX_ROWS DS4_TP_BATCH_MAX_ROWS

#define DS4_TP_SLOT_MASK_COPIES 1024u

#define DS4_TP_SLOT_MASK_ROWS 64u

#define DS4_TP_SLOT_MASK_SLOTS 16u

static id<MTLSharedEvent> g_tp_gpu_event;

static id<MTLSharedEvent> g_tp_cpu_event;

static int g_tp_poll_prev_valid;

static uint32_t g_tp_poll_prev_slot;

static uint64_t g_tp_poll_prev_seq;

enum { DS4_TP_EXCHANGE_ONE_ROW = 0, DS4_TP_EXCHANGE_BATCH = 1, DS4_TP_EXCHANGE_PATHS = 2 };

static double g_tp_exchange_ewma_us[DS4_TP_EXCHANGE_PATHS][DS4_GPU_TP_GATES_PER_LAYER];

static id<MTLBuffer> g_tp_prefetch_scratch;

static uint64_t g_tp_stat_poll_lines;

static uint64_t g_tp_stat_poll_max_line;

static uint64_t g_tp_stat_poll_count;

static uint64_t g_tp_stat_encode_lead;

static uint64_t g_tp_stat_encode_lead_n;

static double g_tp_stat_release_ms;

static double g_tp_stat_cbwait_ms;

static id<MTLBuffer> g_tp_flag2_buffer;

static volatile uint32_t *g_tp_flag2_words;

static inline uint32_t ds4_gpu_tp_check_slot(uint32_t slot, uint32_t row0) {
    return row0 != 0u ? slot + DS4_TP_POLL_MAX_SLOTS / 2u : slot;
}

static volatile uint8_t *g_tp_slab_cpu;

static volatile uint32_t *g_tp_gpu_flags;

static uint64_t g_tp_stat_gates;

static uint64_t g_tp_stat_one_row_gates;

static double g_tp_stat_batch_release_ms;

static uint64_t g_tp_stat_batch_coherent_gates;

static uint64_t g_tp_stat_batch_prefetch_count;

static uint64_t g_tp_stat_big_gates[2];

static double g_tp_stat_big_bytes[2];

static double g_tp_stat_big_gpu_wait_ms[2];

static double g_tp_stat_big_exchange_ms[2];

static double g_tp_stat_gpu_wait_ms;

static double g_tp_stat_exchange_ms;

static uint64_t g_tp_stat_gate_count[DS4_GPU_TP_GATES_PER_LAYER];

static double g_tp_stat_gate_gpu_wait_ms[DS4_GPU_TP_GATES_PER_LAYER];

static double g_tp_stat_gate_exchange_ms[DS4_GPU_TP_GATES_PER_LAYER];

static uint64_t g_tp_stat_first_count;

static double g_tp_stat_first_gpu_wait_ms;

static double g_tp_stat_first_exchange_ms;

static uint32_t g_tp_pass_gates;

static uint64_t g_tp_pass_n, g_tp_pass_idle_n, g_tp_pass_gates_sum;

static double g_tp_pass_wall_sum, g_tp_pass_gated_sum, g_tp_pass_between_sum,
              g_tp_pass_compute_sum;

enum { DS4_GPU_TP_SPIN_KINDS = DS4_GPU_TP_GATES_PER_LAYER + 1 };

static uint64_t g_tp_stat_spin_count[DS4_GPU_TP_SPIN_KINDS];

static double g_tp_stat_spin_sum[DS4_GPU_TP_SPIN_KINDS];

static uint32_t g_tp_stat_spin_max[DS4_GPU_TP_SPIN_KINDS];

static int g_tp_stat_spin_prev_kind = -1;

static int g_tp_stat_spin_prev_batch;

static void ds4_gpu_encode_touch_table(id<MTLComputeCommandEncoder> enc,
                                       id<MTLComputePipelineState> touch,
                                       const ds4_tp_prefetch_range *plan,
                                       uint32_t n,
                                       uint64_t budget) {
    const uint64_t stride = 128;
    uint64_t addr[DS4_TP_PREFETCH_MAX] = {0};
    uint32_t lines[DS4_TP_PREFETCH_MAX] = {0};
    id<MTLResource> views[DS4_TP_PREFETCH_MAX];
    uint32_t count = 0;
    uint64_t total_lines = 0;
    for (uint32_t i = 0; i < n && budget != 0u; i++) {
        uint64_t inner = 0;
        uint64_t bytes = plan[i].bytes;
        if (bytes > budget) bytes = budget;
        budget -= bytes;
        if (bytes == 0u) continue;
        id<MTLBuffer> src = ds4_gpu_wrap_model_range(
            g_tp_prefetch_map, g_tp_prefetch_map_size, plan[i].offset, bytes, &inner);
        if (!src) continue;
        const uint64_t range_lines = (bytes + stride - 1u) / stride;
        if (total_lines + range_lines > (1u << 20)) break;
        const uint64_t address = ds4_gpu_buffer_address(src, (NSUInteger)inner);
        if (address == 0u) continue;
        addr[count] = address;
        lines[count] = (uint32_t)range_lines;
        views[count] = src;
        total_lines += range_lines;
        count++;
    }
    if (count == 0u) return;
    [enc setComputePipelineState:touch];
    [enc useResources:views count:count usage:MTLResourceUsageRead];
    [enc setBytes:addr length:sizeof(addr) atIndex:0];
    [enc setBytes:lines length:sizeof(lines) atIndex:1];
    [enc setBytes:&count length:sizeof(count) atIndex:2];
    [enc setBuffer:g_tp_prefetch_scratch offset:0 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((total_lines + 255u) / 256u), 1, 1)
         threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static int ds4_gpu_tp_encode_gate_prefetch(uint32_t gate, uint32_t exchange_path) {
    const uint32_t n = g_tp_prefetch_count[gate];
    g_tp_prefetch_count[gate] = 0;
    if (n == 0 || !g_batch_cb) return 1;
    if (!g_tp_prefetch_scratch) {
        g_tp_prefetch_scratch =
            [g_device newBufferWithLength:(NSUInteger)(1u << 20)
                                  options:MTLResourceStorageModePrivate];
        if (!g_tp_prefetch_scratch) return 1;
    }
    id<MTLComputePipelineState> touch = ds4_gpu_get_pipeline("kernel_touch_u8_stride_table");
    if (!touch) return 1;
    const double wait_us = g_tp_exchange_ewma_us[exchange_path][gate];
    static double margin_us = -1.0;
    static double bytes_per_us = -1.0;
    if (margin_us < 0.0) {
        margin_us = (double)ds4_gpu_env_u64("DS4_TP_PREFETCH_MARGIN_US",
                                            (uint64_t)DS4_TP_PREFETCH_MARGIN_US, 0u, 1000u);
        bytes_per_us = (double)ds4_gpu_env_u64("DS4_TP_PREFETCH_BYTES_PER_US",
                                               DS4_TP_PREFETCH_BYTES_PER_US, 1000u, 10000000ull);
    }
    uint64_t budget = wait_us > margin_us
        ? (uint64_t)((wait_us - margin_us) * bytes_per_us)
        : 0u;
    if (wait_us == 0.0) budget = 4u << 20;
    if (budget == 0u) return 1;
    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(g_batch_cb);
    ds4_gpu_encode_touch_table(enc, touch, g_tp_prefetch_plan[gate], n, budget);
    ds4_gpu_end_compute_encoder(g_batch_cb, enc);
    return 1;
}

static bool ds4_gpu_tp_coherent_prefetch_on(void) {
    static int coherent_prefetch = -1;
    if (coherent_prefetch < 0) {
        const char *env = getenv("DS4_TP_COHERENT_PREFETCH");
        coherent_prefetch = !(env && strcmp(env, "0") == 0);
    }
    return coherent_prefetch != 0;
}

static void ds4_gpu_tp_batch_gate_prefetch(uint32_t gate, uint64_t seq, bool coherent, uint32_t role) {
    if (seq != 0 && coherent && role == DS4_TP_ROLE_BOTH && ds4_gpu_tp_coherent_prefetch_on()) {
        if (g_tp_prefetch_count[gate] != 0u) g_tp_stat_batch_prefetch_count++;
        (void)ds4_gpu_tp_encode_gate_prefetch(gate, DS4_TP_EXCHANGE_BATCH);
    }
}

static uint32_t ds4_gpu_tp_keepalive_tgs_from_env(void) {
    uint32_t ka_tgs = 1;
    const char *tgs_env = getenv("DS4_TP_KEEPALIVE_TGS");
    if (tgs_env) {
        int v = atoi(tgs_env);
        if (v > 0 && v <= 2048) ka_tgs = (uint32_t)v;
    }
    return ka_tgs;
}

static void *ds4_gpu_tp_keepalive_thread(void *arg) {
    (void)arg;
    uint32_t iters = 1200000;
    const char *env = getenv("DS4_TP_KEEPALIVE_ITERS");
    if (env) iters = (uint32_t)atoi(env);
    uint32_t ka_tgs = ds4_gpu_tp_keepalive_tgs_from_env();
    id<MTLComputePipelineState> pipeline =
        ds4_gpu_get_pipeline("kernel_core_tp_keepalive");
    if (!pipeline) {
        fprintf(stderr, "ds4: TP keep-alive pipeline missing\n");
        return NULL;
    }
    while (!g_tp_shutdown) {
        if (g_tp_keepalive_paused) {
            usleep(200);
            continue;
        }
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [g_tp_keepalive_queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pipeline];
            [enc setBuffer:g_tp_keepalive_buffer offset:0 atIndex:0];
            [enc setBytes:&iters length:sizeof(iters) atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)ka_tgs, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            ds4_gpu_note_commit(cb, "tensor keep-alive");
            [cb waitUntilCompleted];
        }
    }
    return NULL;
}

static bool g_tp_coherent_gates;

static bool g_tp_batch_coherent_gates;

static id<MTLComputePipelineState> g_tp_coherent_publish;

static id<MTLComputePipelineState> g_tp_coherent_publish_parts;

static id<MTLComputePipelineState> g_tp_coherent_keepalive;

static id<MTLBuffer> g_tp_part_flags_buffer;

static id<MTLBuffer> g_tp_part_checks_buffer;

static volatile uint32_t *g_tp_part_flags;

static volatile uint32_t *g_tp_part_checks;

static volatile uint32_t *g_tp_coherent_words;

static const char *g_tp_coherent_source =
    "#pragma METAL internals : enable\n"
    "#ifndef __METAL_MEMORY_SCOPE_SYSTEM__\n"
    "#define __METAL_MEMORY_SCOPE_SYSTEM__ 3\n"
    "#endif\n"
    "namespace metal {\n"
    "constexpr constant metal::thread_scope thread_scope_system =\n"
    "    static_cast<thread_scope>(__METAL_MEMORY_SCOPE_SYSTEM__);\n"
    "}\n"
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "kernel void ds4_tp_coherent_publish(\n"
    "        volatile coherent(system) device uint *payload [[buffer(0)]],\n"
    "        constant uint &words [[buffer(1)]],\n"
    "        volatile coherent(system) device uint *flag [[buffer(2)]],\n"
    "        volatile coherent(system) device uint *check [[buffer(3)]],\n"
    "        constant uint &value [[buffer(4)]],\n"
    "        uint tid [[thread_index_in_threadgroup]],\n"
    "        ushort tiisg [[thread_index_in_simdgroup]],\n"
    "        ushort sgitg [[simdgroup_index_in_threadgroup]]) {\n"
    "    threadgroup uint shmem[8];\n"
    "    uint sum = 0u;\n"
    "    for (uint i = tid; i < words; i += 256u) { const uint v = payload[i]; payload[i] = v; sum += v; }\n"
    "    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_system);\n"
    "    sum = simd_sum(sum);\n"
    "    if (tiisg == 0) shmem[sgitg] = sum;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);\n"
    "    if (tid == 0) {\n"
    "        uint total = 0u;\n"
    "        for (uint k = 0; k < 8u; k++) total += shmem[k];\n"
    "        check[0] = total ^ (value * 0x9E3779B9u);\n"
    "        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_system);\n"
    "        flag[0] = value;\n"
    "        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_system);\n"
    "    }\n"
    "}\n"
    "kernel void ds4_tp_coherent_publish_parts(\n"
    "        volatile coherent(system) device uint *payload [[buffer(0)]],\n"
    "        constant uint &words [[buffer(1)]],\n"
    "        volatile coherent(system) device uint *flag [[buffer(2)]],\n"
    "        volatile coherent(system) device uint *check [[buffer(3)]],\n"
    "        constant uint &value [[buffer(4)]],\n"
    "        uint tid [[thread_index_in_threadgroup]],\n"
    "        uint part [[threadgroup_position_in_grid]],\n"
    "        uint parts [[threadgroups_per_grid]],\n"
    "        ushort tiisg [[thread_index_in_simdgroup]],\n"
    "        ushort sgitg [[simdgroup_index_in_threadgroup]]) {\n"
    "    threadgroup uint shmem[8];\n"
    "    const uint per = (words + parts - 1u) / parts;\n"
    "    const uint w0 = part * per;\n"
    "    const uint w1 = min(words, w0 + per);\n"
    "    uint sum = 0u;\n"
    "    for (uint i = w0 + tid; i < w1; i += 256u) { const uint v = payload[i]; payload[i] = v; sum += v; }\n"
    "    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_system);\n"
    "    sum = simd_sum(sum);\n"
    "    if (tiisg == 0) shmem[sgitg] = sum;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);\n"
    "    if (tid == 0) {\n"
    "        uint total = 0u;\n"
    "        for (uint k = 0; k < 8u; k++) total += shmem[k];\n"
    "        check[part] = total ^ (value * 0x9E3779B9u);\n"
    "        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_system);\n"
    "        flag[part] = value;\n"
    "        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_system);\n"
    "    }\n"
    "}\n"
    "kernel void ds4_tp_coherent_wait(\n"
    "        volatile coherent(system) device uint *words [[buffer(0)]],\n"
    "        constant uint &value [[buffer(1)]],\n"
    "        constant uint &max_spins [[buffer(2)]]) {\n"
    "    uint i = 0u;\n"
    "    if (words[1] != 0u) { words[2] = 0u; return; }\n"
    "    for (; i < max_spins; i++) {\n"
    "        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_system);\n"
    "        if ((int)(words[0] - value) >= 0) break;\n"
    "        if (words[1] != 0u) break;\n"
    "    }\n"
    "    if (i == max_spins && words[1] == 0u)\n"
    "        words[1] = (value != 0u && value != 0xffffffffu) ? value : 1u;\n"
    "    words[2] = i;\n"
    "    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_system);\n"
    "}\n"
    "kernel void ds4_tp_coherent_keepalive(\n"
    "        volatile coherent(system) device uint *stop [[buffer(0)]],\n"
    "        device float *out [[buffer(1)]],\n"
    "        constant uint &max_iters [[buffer(2)]],\n"
    "        uint tid [[thread_index_in_threadgroup]]) {\n"
    "    float a = out[tid];\n"
    "    for (uint i = 0u; i < max_iters; i++) {\n"
    "        a = fma(a, 1.000001f, 0.000001f);\n"
    "        a = fma(a, 1.000001f, -0.000001f);\n"
    "        if ((i & 255u) == 0u) {\n"
    "            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_system);\n"
    "            if (stop[0] != 0u) break;\n"
    "        }\n"
    "    }\n"
    "    out[tid] = a;\n"
    "}\n";

static bool ds4_gpu_tp_coherent_setup(void) {
    if (!g_tp_coherent_publish) {
        NSError *error = nil;
        id<MTLLibrary> lib = [g_device
            newLibraryWithSource:[NSString stringWithUTF8String:g_tp_coherent_source]
                         options:[MTLCompileOptions new]
                           error:&error];
        if (!lib) {
            fprintf(stderr, "ds4: TP coherent gates: compile failed: %s\n",
                    error ? [[error localizedDescription] UTF8String] : "(unknown)");
            return false;
        }
        id<MTLFunction> pf = [lib newFunctionWithName:@"ds4_tp_coherent_publish"];
        id<MTLFunction> wf = [lib newFunctionWithName:@"ds4_tp_coherent_wait"];
        g_tp_coherent_publish = pf ? [g_device newComputePipelineStateWithFunction:pf error:&error] : nil;
        g_tp_coherent_wait = wf ? [g_device newComputePipelineStateWithFunction:wf error:&error] : nil;
        id<MTLFunction> ppf = [lib newFunctionWithName:@"ds4_tp_coherent_publish_parts"];
        g_tp_coherent_publish_parts = ppf ? [g_device newComputePipelineStateWithFunction:ppf error:&error] : nil;
        id<MTLFunction> kaf = [lib newFunctionWithName:@"ds4_tp_coherent_keepalive"];
        g_tp_coherent_keepalive = kaf ? [g_device newComputePipelineStateWithFunction:kaf error:&error] : nil;
        if (!g_tp_coherent_publish || !g_tp_coherent_wait) {
            fprintf(stderr, "ds4: TP coherent gates: pipelines failed\n");
            g_tp_coherent_publish = nil;
            g_tp_coherent_wait = nil;
            return false;
        }
    }
    if (!g_tp_coherent_buffer)
        g_tp_coherent_buffer = [g_device newBufferWithLength:64
                                                     options:MTLResourceStorageModeShared];
    if (!g_tp_coherent_buffer) return false;
    memset([g_tp_coherent_buffer contents], 0, 64);
    g_tp_coherent_words = (volatile uint32_t *)[g_tp_coherent_buffer contents];
    if (!getenv("DS4_TP_COHERENT_MAX_SPINS") && !g_tp_coherent_calibrated_spins &&
        g_queue && !g_batch_cb) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [g_queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
            if (enc) {
                const uint32_t cal_val = 1u;
                const uint32_t cal_spins = 1u << 16;
                [enc setComputePipelineState:g_tp_coherent_wait];
                [enc setBuffer:g_tp_coherent_buffer offset:0 atIndex:0];
                [enc setBytes:&cal_val length:sizeof(cal_val) atIndex:1];
                [enc setBytes:&cal_spins length:sizeof(cal_spins) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                     threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status == MTLCommandBufferStatusCompleted &&
                    cb.GPUEndTime > cb.GPUStartTime) {
                    const double dt_s = cb.GPUEndTime - cb.GPUStartTime;
                    if (dt_s > 0.0005 && dt_s < 0.5) {
                        uint64_t est = (uint64_t)((double)cal_spins * (1.5 / dt_s));
                        if (est < (1u << 18)) est = (1u << 18);
                        if (est > (1u << 23)) est = (1u << 23);
                        g_tp_coherent_calibrated_spins = (uint32_t)est;
                        fprintf(stderr, "ds4: TP coherent wait limit: %u spins (~1500 ms calibrated from %.2f ms)\n",
                                g_tp_coherent_calibrated_spins, dt_s * 1e3);
                    }
                }
            }
        }
        memset([g_tp_coherent_buffer contents], 0, 64);
    }
    return true;
}

static void ds4_gpu_tp_abort_coherent_waits(void) {
    if (!g_tp_thread_running || !g_tp_coherent_words) return;
    uint32_t expected = 0u;
    __atomic_compare_exchange_n(g_tp_coherent_words + 1, &expected,
                                DS4_TP_COHERENT_ABORT_SENTINEL, false,
                                __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
    expected = 0u;
    __atomic_compare_exchange_n(g_tp_coherent_words + DS4_TP_COHERENT_BATCH_WORD + 1u,
                                &expected, DS4_TP_COHERENT_ABORT_SENTINEL, false,
                                __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
}

static void ds4_gpu_tp_fail_and_abort(void) {
    if (!g_tp_thread_running) return;
    ds4_gpu_tp_failed_mark();
    ds4_gpu_tp_abort_coherent_waits();
}

static uint32_t ds4_gpu_tp_coherent_timed_out_seq(int *is_batch) {
    if (!g_tp_coherent_words) return 0u;
    const uint32_t seq = __atomic_load_n(g_tp_coherent_words + 1, __ATOMIC_ACQUIRE);
    if (seq && seq != DS4_TP_COHERENT_ABORT_SENTINEL) {
        if (is_batch) *is_batch = 0;
        return seq;
    }
    const uint32_t bseq = __atomic_load_n(
        g_tp_coherent_words + DS4_TP_COHERENT_BATCH_WORD + 1u, __ATOMIC_ACQUIRE);
    if (bseq && bseq != DS4_TP_COHERENT_ABORT_SENTINEL) {
        if (is_batch) *is_batch = 1;
        return bseq;
    }
    return 0u;
}

#define DS4_TP_KEEPALIVE_IDLE_MS_DEFAULT 5000ull
#define DS4_TP_KEEPALIVE_IDLE_MS_MAX 3600000ull

static uint64_t ds4_gpu_tp_keepalive_idle_bound_ns(void) {
    static uint64_t bound_ns;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        uint64_t ms = DS4_TP_KEEPALIVE_IDLE_MS_DEFAULT;
        const char *env = getenv("DS4_TP_KEEPALIVE_IDLE_MS");
        if (env && env[0] >= '0' && env[0] <= '9') {
            char *end = NULL;
            const unsigned long long v = strtoull(env, &end, 10);
            if (end && *end == '\0' && v <= DS4_TP_KEEPALIVE_IDLE_MS_MAX) ms = (uint64_t)v;
        }
        bound_ns = ms * 1000000ull;
    });
    return bound_ns;
}

static uint64_t ds4_gpu_tp_keepalive_grace_ns(void) {
    static uint64_t grace_ns;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        uint64_t us = 400ull;
        const char *env = getenv("DS4_TP_KEEPALIVE_GRACE_US");
        if (env && env[0] >= '0' && env[0] <= '9') {
            char *end = NULL;
            const unsigned long long v = strtoull(env, &end, 10);
            if (end && *end == '\0' && v <= 100000ull) us = (uint64_t)v;
        }
        grace_ns = us * 1000ull;
    });
    return grace_ns;
}

static bool ds4_gpu_tp_keepalive_grace_elapsed(const uint64_t *wait_ns) {
    const uint64_t grace_ns = ds4_gpu_tp_keepalive_grace_ns();
    if (grace_ns == 0) return true;
    const uint64_t start_ns = __atomic_load_n(wait_ns, __ATOMIC_SEQ_CST);
    const uint64_t now_ns = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    return now_ns > start_ns && (now_ns - start_ns) >= grace_ns;
}

static uint64_t ds4_gpu_tp_keepalive_idle_left_ns(const uint64_t *wait_ns) {
    const uint64_t bound_ns = ds4_gpu_tp_keepalive_idle_bound_ns();
    if (bound_ns == 0) return UINT64_MAX;
    const uint64_t start_ns = __atomic_load_n(wait_ns, __ATOMIC_SEQ_CST);
    const uint64_t now_ns = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    const uint64_t age_ns = now_ns > start_ns ? now_ns - start_ns : 0;
    return age_ns < bound_ns ? bound_ns - age_ns : 0;
}

static void *ds4_gpu_tp_idle_keepalive_thread(void *arg) {
    (void)arg;
    const uint32_t max_iters = 500000u;
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    while (!g_tp_shutdown) {
        if (!__atomic_load_n(&g_tp_idle_keepalive_waiting, __ATOMIC_SEQ_CST)) {
            usleep(100);
            continue;
        }
        if (!ds4_gpu_tp_keepalive_grace_elapsed(&g_tp_idle_keepalive_wait_ns)) {
            usleep(50);
            continue;
        }
        const uint64_t left_ns = ds4_gpu_tp_keepalive_idle_left_ns(&g_tp_idle_keepalive_wait_ns);
        if (left_ns == 0) {
            usleep(100);
            continue;
        }
        __atomic_store_n(&g_tp_idle_keepalive_inflight, 1, __ATOMIC_SEQ_CST);
        __atomic_store_n(g_tp_idle_keepalive_stop, 0u, __ATOMIC_SEQ_CST);
        if (!__atomic_load_n(&g_tp_idle_keepalive_waiting, __ATOMIC_SEQ_CST)) {
            __atomic_store_n(g_tp_idle_keepalive_stop, 1u, __ATOMIC_SEQ_CST);
            __atomic_store_n(&g_tp_idle_keepalive_inflight, 0, __ATOMIC_SEQ_CST);
            continue;
        }
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [g_tp_keepalive_queue commandBuffer];
            if (!cb) {
                __atomic_store_n(&g_tp_idle_keepalive_inflight, 0, __ATOMIC_SEQ_CST);
                usleep(100);
                continue;
            }
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (!enc) {
                __atomic_store_n(&g_tp_idle_keepalive_inflight, 0, __ATOMIC_SEQ_CST);
                usleep(100);
                continue;
            }
            [enc setComputePipelineState:g_tp_coherent_keepalive];
            [enc setBuffer:g_tp_idle_keepalive_stop_buffer offset:0 atIndex:0];
            [enc setBuffer:g_tp_keepalive_buffer offset:0 atIndex:1];
            [enc setBytes:&max_iters length:sizeof(max_iters) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb addCompletedHandler:^(id<MTLCommandBuffer> finished) {
                (void)finished;
                __atomic_store_n(&g_tp_idle_keepalive_inflight, 0, __ATOMIC_RELEASE);
                dispatch_semaphore_signal(done);
            }];
            [cb commit];
            ds4_gpu_note_commit(cb, "tensor idle keep-alive");
            if (left_ns == UINT64_MAX) {
                dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
            } else if (dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, (int64_t)left_ns)) != 0) {
                __atomic_store_n(g_tp_idle_keepalive_stop, 1u, __ATOMIC_SEQ_CST);
                dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
            }
        }
    }
    return NULL;
}

static double g_tp_bal_token_ms;

static double g_tp_bal_sum_ms;

static uint64_t g_tp_bal_tokens;

static double g_tp_bal_seg_token_ms[DS4_GPU_TP_GATES_PER_LAYER];

static double g_tp_bal_seg_sum_ms[DS4_GPU_TP_GATES_PER_LAYER];

static double g_tp_pf_ms[2], g_tp_pf_rows[2];

static uint64_t g_tp_pf_gates;

static double g_tp_pf_lag_ms;

static uint64_t g_tp_pf_lag_n;

static bool ds4_gpu_tp_pf_arrivals_on(void) {
    static int on = -1;
    if (on < 0) {
        const char *env = getenv("DS4_TP_PF_ARRIVALS");
        on = !(env && env[0] && strcmp(env, "0") == 0);
    }
    return on != 0;
}

static double g_tp_bal_rows_sum;

static uint32_t g_tp_bal_pass_rows;

typedef struct {
    uint32_t compute_us[DS4_TP_DECODE_WINDOW_PASSES], attention_us[DS4_TP_DECODE_WINDOW_PASSES],
        ffn_us[DS4_TP_DECODE_WINDOW_PASSES], rows[DS4_TP_DECODE_WINDOW_PASSES];
    uint64_t compute_sum, attention_sum, ffn_sum, rows_sum, passes;
    uint32_t next, held, epoch;
} ds4_gpu_tp_decode_window;

static pthread_mutex_t g_tp_decode_mu = PTHREAD_MUTEX_INITIALIZER;
static ds4_gpu_tp_decode_window g_tp_decode_window;
static ds4_tp_decode_figure g_tp_decode_latched;
static uint32_t g_tp_decode_epoch;
static char g_tp_decode_experts[128] = "-", g_tp_decode_heads[64] = "-";

static uint32_t ds4_gpu_tp_pass_us(double ms) {
    const double us = ms * 1000.0;
    return us >= 4294967295.0 ? UINT32_MAX : us > 0.0 ? (uint32_t)(us + 0.5) : 0u;
}

static void ds4_gpu_tp_decode_window_figure(const ds4_gpu_tp_decode_window *w, ds4_tp_decode_figure *out) {
    const uint64_t n = w->held ? w->held : 1u;
    *out = (ds4_tp_decode_figure){
        .passes = w->passes, .rank = (uint32_t)g_tp_split_rank, .epoch = w->epoch, .window = w->held,
        .compute_us = (uint32_t)(w->compute_sum / n), .attention_us = (uint32_t)(w->attention_sum / n),
        .ffn_us = (uint32_t)(w->ffn_sum / n), .rows = (uint32_t)w->rows_sum,
    };
}

static void ds4_gpu_tp_decode_window_reset(void) {
    pthread_mutex_lock(&g_tp_decode_mu);
    memset(&g_tp_decode_window, 0, sizeof(g_tp_decode_window));
    memset(&g_tp_decode_latched, 0, sizeof(g_tp_decode_latched));
    g_tp_decode_epoch = 0;
    snprintf(g_tp_decode_experts, sizeof(g_tp_decode_experts), "-");
    snprintf(g_tp_decode_heads, sizeof(g_tp_decode_heads), "-");
    pthread_mutex_unlock(&g_tp_decode_mu);
}

static void ds4_gpu_tp_decode_window_note(double compute_ms, double attention_ms, double ffn_ms, uint32_t rows,
                                          bool say) {
    ds4_tp_decode_figure now;
    char experts[sizeof(g_tp_decode_experts)], heads[sizeof(g_tp_decode_heads)];
    pthread_mutex_lock(&g_tp_decode_mu);
    ds4_gpu_tp_decode_window *w = &g_tp_decode_window;
    const uint64_t passes = w->passes + 1u;
    if (w->epoch != g_tp_decode_epoch) {
        memset(w, 0, sizeof(*w));
        w->epoch = g_tp_decode_epoch;
    } else {
        const uint32_t at = w->next;
        if (w->held == DS4_TP_DECODE_WINDOW_PASSES) {
            w->compute_sum -= w->compute_us[at];
            w->attention_sum -= w->attention_us[at];
            w->ffn_sum -= w->ffn_us[at];
            w->rows_sum -= w->rows[at];
        } else {
            w->held++;
        }
        w->compute_us[at] = ds4_gpu_tp_pass_us(compute_ms);
        w->attention_us[at] = ds4_gpu_tp_pass_us(attention_ms);
        w->ffn_us[at] = ds4_gpu_tp_pass_us(ffn_ms);
        w->rows[at] = rows;
        w->compute_sum += w->compute_us[at];
        w->attention_sum += w->attention_us[at];
        w->ffn_sum += w->ffn_us[at];
        w->rows_sum += rows;
        w->next = (at + 1u) % DS4_TP_DECODE_WINDOW_PASSES;
    }
    w->passes = passes;
    if (passes % DS4_TP_DECODE_WINDOW_PASSES == 0u) ds4_gpu_tp_decode_window_figure(w, &g_tp_decode_latched);
    ds4_gpu_tp_decode_window_figure(w, &now);
    memcpy(experts, g_tp_decode_experts, sizeof(experts));
    memcpy(heads, g_tp_decode_heads, sizeof(heads));
    pthread_mutex_unlock(&g_tp_decode_mu);
    if (say && now.window)
        fprintf(stderr, "ds4-tp: balance window: rank %u of %u computes %u us a token between gates over %u "
                        "passes; attention %u us, ffn %u us; rows a pass %.1f; at epoch %u: experts %s, heads %s\n",
                now.rank, (uint32_t)g_tp_split_world, now.compute_us, now.window, now.attention_us, now.ffn_us,
                (double)now.rows / (double)now.window, now.epoch, experts, heads);
    if (say && now.window) {
        char event[512];
        ds4_json j;
        ds4_json_init(&j, event, sizeof event, "balance", "window");
        ds4_json_uint(&j, "rank", now.rank);
        ds4_json_uint(&j, "world", (uint32_t)g_tp_split_world);
        ds4_json_uint(&j, "us", now.compute_us);
        ds4_json_uint(&j, "passes", now.window);
        ds4_json_uint(&j, "attnUs", now.attention_us);
        ds4_json_uint(&j, "ffnUs", now.ffn_us);
        ds4_json_double(&j, "rowsPass", (double)now.rows / (double)now.window);
        ds4_json_uint(&j, "epoch", now.epoch);
        ds4_json_text(&j, "experts", experts);
        ds4_json_text(&j, "heads", heads);
        ds4_json_send(&j);
    }
}

int ds4_gpu_tp_decode_figure(ds4_tp_decode_figure *out) {
    pthread_mutex_lock(&g_tp_decode_mu);
    *out = g_tp_decode_latched;
    pthread_mutex_unlock(&g_tp_decode_mu);
    return out->passes != 0u;
}

void ds4_gpu_tp_decode_tables_said(uint32_t epoch, const char *experts, const char *heads) {
    pthread_mutex_lock(&g_tp_decode_mu);
    g_tp_decode_epoch = epoch;
    snprintf(g_tp_decode_experts, sizeof(g_tp_decode_experts), "%s", experts && experts[0] ? experts : "-");
    snprintf(g_tp_decode_heads, sizeof(g_tp_decode_heads), "%s", heads && heads[0] ? heads : "-");
    pthread_mutex_unlock(&g_tp_decode_mu);
}

static void ds4_gpu_tp_balance_note(const ds4_gpu_tp_request *req, double wait_ms) {
    const uint32_t key = req->layer * DS4_GPU_TP_GATES_PER_LAYER + req->gate;
    const uint32_t rows = req->rows ? req->rows : 1u;
    if (key <= g_tp_bal_prev_key || g_tp_bal_prev_key == UINT32_MAX) {
        if (g_tp_bal_prev_key != UINT32_MAX && g_tp_bal_token_ms > 0.0) {
            g_tp_bal_sum_ms += g_tp_bal_token_ms;
            g_tp_bal_rows_sum += (double)g_tp_bal_pass_rows;
            for (uint32_t g = 0; g < DS4_GPU_TP_GATES_PER_LAYER; g++)
                g_tp_bal_seg_sum_ms[g] += g_tp_bal_seg_token_ms[g];
            const bool say = ++g_tp_bal_tokens % 64u == 0u && !ds4_gpu_tp_slots_on();
            if (say) {
                const double n = (double)g_tp_bal_tokens;
                fprintf(stderr, "ds4-tp: balance: rank %d of %d computes %.1f us a token "
                                "between gates (%llu tokens); attention %.1f us, ffn %.1f us; "
                                "rows a pass %.2f\n",
                        (int)g_tp_split_rank, (int)g_tp_split_world,
                        g_tp_bal_sum_ms * 1000.0 / n, (unsigned long long)g_tp_bal_tokens,
                        g_tp_bal_seg_sum_ms[0] * 1000.0 / n, g_tp_bal_seg_sum_ms[1] * 1000.0 / n,
                        g_tp_bal_rows_sum / n);
                char event[384];
                ds4_json j;
                ds4_json_init(&j, event, sizeof event, "balance", "compute");
                ds4_json_uint(&j, "rank", (unsigned)g_tp_split_rank);
                ds4_json_uint(&j, "world", (unsigned)g_tp_split_world);
                ds4_json_double(&j, "us", g_tp_bal_sum_ms * 1000.0 / n);
                ds4_json_uint(&j, "tokens", g_tp_bal_tokens);
                ds4_json_double(&j, "attnUs", g_tp_bal_seg_sum_ms[0] * 1000.0 / n);
                ds4_json_double(&j, "ffnUs", g_tp_bal_seg_sum_ms[1] * 1000.0 / n);
                ds4_json_double(&j, "rowsPass", g_tp_bal_rows_sum / n);
                ds4_json_send(&j);
            }
            ds4_gpu_tp_decode_window_note(g_tp_bal_token_ms, g_tp_bal_seg_token_ms[0], g_tp_bal_seg_token_ms[1],
                                          g_tp_bal_pass_rows, say);
        }
        g_tp_bal_token_ms = 0.0;
        g_tp_bal_pass_rows = rows;
        for (uint32_t g = 0; g < DS4_GPU_TP_GATES_PER_LAYER; g++) g_tp_bal_seg_token_ms[g] = 0.0;
    } else {
        if (rows > g_tp_bal_pass_rows) g_tp_bal_pass_rows = rows;
        g_tp_bal_token_ms += wait_ms;
        if (req->gate < DS4_GPU_TP_GATES_PER_LAYER) g_tp_bal_seg_token_ms[req->gate] += wait_ms;
    }
    g_tp_bal_prev_key = key;
}

static void ds4_gpu_tp_spin_note(int kind, uint32_t spins) {
    g_tp_stat_spin_count[kind]++;
    g_tp_stat_spin_sum[kind] += (double)spins;
    if (spins > g_tp_stat_spin_max[kind]) g_tp_stat_spin_max[kind] = spins;
}
static ds4_gpu_tp_agree_min_fn g_tp_agree_min_fn;
static void *g_tp_agree_min_ud;

void ds4_gpu_tp_set_agree_min(ds4_gpu_tp_agree_min_fn fn, void *ud) {
    g_tp_agree_min_fn = fn;
    g_tp_agree_min_ud = ud;
}

int ds4_gpu_tp_agree_min_carry(uint32_t *rows, const void *mine, void *by_rank, size_t len) {
    if (!rows) return 0;
    if (!g_tp_agree_min_fn) return 1;
    return g_tp_agree_min_fn(g_tp_agree_min_ud, rows, mine, by_rank, len);
}

int ds4_gpu_tp_agree_min_u32(uint32_t *rows) {
    return ds4_gpu_tp_agree_min_carry(rows, NULL, NULL, 0);
}

void ds4_gpu_tp_world_fail(void) {
    ds4_gpu_tp_failed_mark();
    ds4_gpu_tp_abort_coherent_waits();
}

static pthread_mutex_t g_tp_wait_mu = PTHREAD_MUTEX_INITIALIZER;
static bool g_tp_wait_open;
static uint64_t g_tp_wait_gates;
static double g_tp_wait_first_ms;
static double g_tp_wait_sum_ms;
static double g_tp_wait_max_ms;
static uint32_t g_tp_wait_max_layer;
static uint32_t g_tp_wait_max_gate;
enum { DS4_TP_WAIT_TENS = 26, DS4_TP_WAIT_GATES = 2 };
static double g_tp_wait_tens_ms[DS4_TP_WAIT_TENS];
static double g_tp_wait_gate_ms[DS4_TP_WAIT_GATES];

#define DS4_TP_ROWS_MARKS 1024u
#define DS4_TP_ROWS_REPORT_MIN_LAYERS 8u

typedef struct {
    uint64_t seq;
    uint32_t own, total, tail_min, rank_min;
} ds4_gpu_tp_rows_mark;

static ds4_gpu_tp_rows_mark g_tp_rows_marks[DS4_TP_ROWS_MARKS];
static ds4_gpu_tp_rows_mark g_tp_rows_home;
static uint64_t g_tp_rows_home_busy_ns;

typedef struct {
    bool open, have_layer, layer_split, have_split;
    uint32_t last_layer, layer, layers, own_rows, total_rows, tail_min_rows, rank_min_rows, own_row_layers,
        total_row_layers;
    double last_release_ms, pending_ms, pending_wait_ms, handoff_ms, handoff_wait_ms, stages_ms, experts_ms,
        mix_wait_ms, partial_wait_ms, split_mix_wait_ms;
} ds4_gpu_tp_rows_window;

static ds4_gpu_tp_rows_window g_tp_rows_window;
static ds4_gpu_tp_rows_window g_tp_rows_taken;
static uint32_t g_tp_rows_takes;
static char g_tp_rows_plan[192];
static uint32_t g_tp_rows_plan_epoch;
static char g_tp_rows_plan_weights[48];
static char g_tp_rows_plan_experts[128];
static uint32_t g_tp_rows_order_layers;
static uint32_t g_tp_rows_order_own;
static double g_tp_rows_order_min_ms;

static void ds4_gpu_tp_rows_fold(ds4_gpu_tp_rows_window *sum, const ds4_gpu_tp_rows_window *w) {
    sum->layers += w->layers;
    sum->own_row_layers += w->own_row_layers;
    sum->total_row_layers += w->total_row_layers;
    sum->handoff_ms += w->handoff_ms;
    sum->handoff_wait_ms += w->handoff_wait_ms;
    sum->stages_ms += w->stages_ms;
    sum->experts_ms += w->experts_ms;
    sum->mix_wait_ms += w->mix_wait_ms;
    sum->partial_wait_ms += w->partial_wait_ms;
    if (w->total_rows > sum->total_rows) {
        sum->total_rows = w->total_rows;
        sum->own_rows = w->own_rows;
        sum->tail_min_rows = w->tail_min_rows;
        sum->rank_min_rows = w->rank_min_rows;
    }
}

static uint32_t ds4_gpu_tp_rows_layer_us(double ms, uint32_t layers) {
    const double us = layers ? ms * 1000.0 / (double)layers : 0.0;
    return us >= 4294967295.0 ? UINT32_MAX : us > 0.0 ? (uint32_t)(us + 0.5) : 0u;
}

void ds4_gpu_tp_rows_chunk_take(ds4_tp_rows_figures *out) {
    pthread_mutex_lock(&g_tp_wait_mu);
    ds4_gpu_tp_rows_window *w = &g_tp_rows_window;
    const uint64_t busy_ns = __atomic_load_n(&g_tp_pf_busy_ns[0], __ATOMIC_RELAXED) +
                             __atomic_load_n(&g_tp_pf_busy_ns[1], __ATOMIC_RELAXED);
    const bool home = g_tp_rows_home.own != 0 && w->layers != 0;
    if (home && g_tp_pf_listener && busy_ns > g_tp_rows_home_busy_ns)
        w->handoff_ms = (double)(busy_ns - g_tp_rows_home_busy_ns) / 1e6;
    if (home) g_tp_pf_last_kick = 0;
    g_tp_rows_home_busy_ns = busy_ns;
    *out = (ds4_tp_rows_figures){
        .chunk = g_tp_rows_takes++, .layers = w->layers, .own_rows = w->own_rows, .total_rows = w->total_rows,
        .own_row_layers = w->own_row_layers, .total_row_layers = w->total_row_layers,
        .handoff_us = ds4_gpu_tp_rows_layer_us(w->handoff_ms, w->layers),
        .stages_us = ds4_gpu_tp_rows_layer_us(w->stages_ms, w->layers),
        .experts_us = ds4_gpu_tp_rows_layer_us(w->experts_ms, w->layers),
        .handoff_wait_us = ds4_gpu_tp_rows_layer_us(w->handoff_wait_ms, w->layers),
        .mix_wait_us = ds4_gpu_tp_rows_layer_us(w->mix_wait_ms, w->layers),
        .partial_wait_us = ds4_gpu_tp_rows_layer_us(w->partial_wait_ms, w->layers),
    };
    ds4_gpu_tp_rows_fold(&g_tp_rows_taken, w);
    w->layers = w->own_rows = w->total_rows = w->tail_min_rows = w->rank_min_rows = 0;
    w->own_row_layers = w->total_row_layers = 0;
    w->handoff_ms = w->handoff_wait_ms = w->stages_ms = w->experts_ms = w->mix_wait_ms = w->partial_wait_ms = 0.0;
    memset(&g_tp_rows_home, 0, sizeof(g_tp_rows_home));
    pthread_mutex_unlock(&g_tp_wait_mu);
}

void ds4_gpu_tp_rows_plan_said(const char *plan) {
    pthread_mutex_lock(&g_tp_wait_mu);
    snprintf(g_tp_rows_plan, sizeof(g_tp_rows_plan), "%s", plan ? plan : "");
    g_tp_rows_plan_epoch = 0;
    g_tp_rows_plan_weights[0] = '\0';
    g_tp_rows_plan_experts[0] = '\0';
    pthread_mutex_unlock(&g_tp_wait_mu);
}

void ds4_gpu_tp_rows_plan_fields(uint32_t epoch, const char *weights, const char *experts) {
    pthread_mutex_lock(&g_tp_wait_mu);
    g_tp_rows_plan_epoch = epoch;
    snprintf(g_tp_rows_plan_weights, sizeof(g_tp_rows_plan_weights), "%s", weights ? weights : "");
    snprintf(g_tp_rows_plan_experts, sizeof(g_tp_rows_plan_experts), "%s", experts ? experts : "");
    pthread_mutex_unlock(&g_tp_wait_mu);
}

int ds4_gpu_tp_rows_last_mix_wait(double *wait_ms) {
    pthread_mutex_lock(&g_tp_wait_mu);
    const bool have = g_tp_rows_window.have_split;
    *wait_ms = have ? g_tp_rows_window.split_mix_wait_ms : 0.0;
    pthread_mutex_unlock(&g_tp_wait_mu);
    return have;
}

void ds4_gpu_tp_rows_order_note(int own_first, double min_ms) {
    pthread_mutex_lock(&g_tp_wait_mu);
    g_tp_rows_order_layers++;
    if (own_first) g_tp_rows_order_own++;
    g_tp_rows_order_min_ms = min_ms;
    pthread_mutex_unlock(&g_tp_wait_mu);
}

void ds4_gpu_tp_rows_gate_mark(uint64_t seq, uint32_t own_rows, uint32_t total_rows, uint32_t tail_min_rows,
                               uint32_t rank_min_rows) {
    ds4_gpu_tp_rows_mark *m = &g_tp_rows_marks[seq % DS4_TP_ROWS_MARKS];
    __atomic_store_n(&m->seq, 0, __ATOMIC_RELAXED);
    m->own = own_rows;
    m->total = total_rows;
    m->tail_min = tail_min_rows;
    m->rank_min = rank_min_rows;
    __atomic_store_n(&m->seq, seq, __ATOMIC_RELEASE);
}

void ds4_gpu_tp_rows_home_mark(uint32_t own_rows, uint32_t total_rows, uint32_t tail_min_rows,
                               uint32_t rank_min_rows) {
    pthread_mutex_lock(&g_tp_wait_mu);
    g_tp_rows_home = (ds4_gpu_tp_rows_mark){.seq = 0, .own = own_rows, .total = total_rows,
                                            .tail_min = tail_min_rows, .rank_min = rank_min_rows};
    pthread_mutex_unlock(&g_tp_wait_mu);
}

static bool ds4_gpu_tp_rows_mark_of(uint64_t seq, ds4_gpu_tp_rows_mark *out) {
    const ds4_gpu_tp_rows_mark *m = &g_tp_rows_marks[seq % DS4_TP_ROWS_MARKS];
    if (__atomic_load_n(&m->seq, __ATOMIC_ACQUIRE) != seq) return false;
    *out = (ds4_gpu_tp_rows_mark){.seq = seq, .own = m->own, .total = m->total, .tail_min = m->tail_min,
                                  .rank_min = m->rank_min};
    return __atomic_load_n(&m->seq, __ATOMIC_ACQUIRE) == seq;
}

static void ds4_gpu_tp_rows_note(uint32_t layer, uint32_t shape, uint64_t seq, double arrived_ms,
                                 double released_ms) {
    pthread_mutex_lock(&g_tp_wait_mu);
    ds4_gpu_tp_rows_window *w = &g_tp_rows_window;
    if (!(shape & DS4_TP_BIG_SHAPE_ROWS)) {
        memset(w, 0, sizeof(*w));
        memset(&g_tp_rows_taken, 0, sizeof(g_tp_rows_taken));
        memset(&g_tp_rows_home, 0, sizeof(g_tp_rows_home));
        pthread_mutex_unlock(&g_tp_wait_mu);
        return;
    }
    const bool joined = w->open && layer >= w->last_layer && layer <= w->last_layer + 1u;
    const double since = joined ? arrived_ms - w->last_release_ms : 0.0;
    if (!joined) w->pending_ms = w->pending_wait_ms = 0.0;
    if (shape & DS4_TP_BIG_SHAPE_ROWS_MIX) {
        if (!w->have_layer || layer != w->layer) {
            ds4_gpu_tp_rows_mark m;
            w->have_layer = true;
            w->layer = layer;
            w->layer_split = ds4_gpu_tp_rows_mark_of(seq, &m) && m.own && m.own < m.total;
            if (w->layer_split) {
                w->handoff_ms += w->pending_ms;
                w->handoff_wait_ms += w->pending_wait_ms;
                w->layers++;
                w->own_row_layers += m.own;
                w->total_row_layers += m.total;
                w->have_split = true;
                w->split_mix_wait_ms = 0.0;
                if (m.total > w->total_rows) {
                    w->total_rows = m.total;
                    w->own_rows = m.own;
                    w->tail_min_rows = m.tail_min;
                    w->rank_min_rows = m.rank_min;
                }
            }
            w->pending_ms = w->pending_wait_ms = 0.0;
        }
        if (w->layer_split) {
            w->stages_ms += since;
            w->mix_wait_ms += released_ms - arrived_ms;
            w->split_mix_wait_ms += released_ms - arrived_ms;
        }
    } else if (shape & DS4_TP_BIG_SHAPE_ROWS_PARTIAL) {
        if (w->have_layer && layer == w->layer && w->layer_split) {
            w->experts_ms += since;
            w->partial_wait_ms += released_ms - arrived_ms;
        }
    } else {
        const ds4_gpu_tp_rows_mark home = g_tp_rows_home;
        if (home.own && home.own < home.total) {
            if (!w->have_layer || layer != w->layer) {
                w->have_layer = true;
                w->layer = layer;
                w->layer_split = true;
                w->layers++;
                w->own_row_layers += home.own;
                w->total_row_layers += home.total;
                if (home.total > w->total_rows) {
                    w->total_rows = home.total;
                    w->own_rows = home.own;
                    w->tail_min_rows = home.tail_min;
                    w->rank_min_rows = home.rank_min;
                }
            }
            w->handoff_ms += since;
            w->handoff_wait_ms += released_ms - arrived_ms;
        } else {
            w->pending_ms += since;
            w->pending_wait_ms += released_ms - arrived_ms;
        }
    }
    w->open = true;
    w->last_layer = layer;
    w->last_release_ms = released_ms;
    pthread_mutex_unlock(&g_tp_wait_mu);
}

static void ds4_gpu_tp_wait_note(uint32_t layer, uint32_t gate, double arrived_ms, double released_ms) {
    const double waited = released_ms - arrived_ms;
    pthread_mutex_lock(&g_tp_wait_mu);
    if (g_tp_wait_open) {
        if (g_tp_wait_gates == 0) g_tp_wait_first_ms = arrived_ms;
        g_tp_wait_gates++;
        g_tp_wait_sum_ms += waited;
        if (layer / 10u < DS4_TP_WAIT_TENS) g_tp_wait_tens_ms[layer / 10u] += waited;
        if (gate < DS4_TP_WAIT_GATES) g_tp_wait_gate_ms[gate] += waited;
        if (waited > g_tp_wait_max_ms) {
            g_tp_wait_max_ms = waited;
            g_tp_wait_max_layer = layer;
            g_tp_wait_max_gate = gate;
        }
    }
    pthread_mutex_unlock(&g_tp_wait_mu);
}

void ds4_gpu_tp_gate_waits_begin(void) {
    pthread_mutex_lock(&g_tp_wait_mu);
    g_tp_wait_open = true;
    g_tp_wait_gates = 0;
    g_tp_wait_first_ms = 0.0;
    g_tp_wait_sum_ms = 0.0;
    g_tp_wait_max_ms = 0.0;
    g_tp_wait_max_layer = 0;
    g_tp_wait_max_gate = 0;
    memset(g_tp_wait_tens_ms, 0, sizeof(g_tp_wait_tens_ms));
    memset(g_tp_wait_gate_ms, 0, sizeof(g_tp_wait_gate_ms));
    memset(&g_tp_rows_window, 0, sizeof(g_tp_rows_window));
    memset(&g_tp_rows_taken, 0, sizeof(g_tp_rows_taken));
    g_tp_rows_takes = 0;
    g_tp_rows_order_layers = g_tp_rows_order_own = 0;
    pthread_mutex_unlock(&g_tp_wait_mu);
}

void ds4_gpu_tp_gate_waits_report(uint32_t tokens) {
    pthread_mutex_lock(&g_tp_wait_mu);
    const bool open = g_tp_wait_open;
    const uint64_t gates = g_tp_wait_gates;
    const double first_ms = g_tp_wait_first_ms;
    const double sum_ms = g_tp_wait_sum_ms;
    const double max_ms = g_tp_wait_max_ms;
    const uint32_t max_layer = g_tp_wait_max_layer;
    const uint32_t max_gate = g_tp_wait_max_gate;
    double tens_ms[DS4_TP_WAIT_TENS], gate_ms[DS4_TP_WAIT_GATES];
    memcpy(tens_ms, g_tp_wait_tens_ms, sizeof(tens_ms));
    memcpy(gate_ms, g_tp_wait_gate_ms, sizeof(gate_ms));
    ds4_gpu_tp_rows_window rows = g_tp_rows_taken;
    ds4_gpu_tp_rows_fold(&rows, &g_tp_rows_window);
    const uint32_t order_layers = g_tp_rows_order_layers, order_own = g_tp_rows_order_own;
    const double order_min_ms = g_tp_rows_order_min_ms;
    char plan[sizeof(g_tp_rows_plan)];
    memcpy(plan, g_tp_rows_plan, sizeof(plan));
    const uint32_t plan_epoch = g_tp_rows_plan_epoch;
    char plan_weights[sizeof(g_tp_rows_plan_weights)], plan_experts[sizeof(g_tp_rows_plan_experts)];
    memcpy(plan_weights, g_tp_rows_plan_weights, sizeof(plan_weights));
    memcpy(plan_experts, g_tp_rows_plan_experts, sizeof(plan_experts));
    memset(&g_tp_rows_window, 0, sizeof(g_tp_rows_window));
    memset(&g_tp_rows_taken, 0, sizeof(g_tp_rows_taken));
    g_tp_rows_takes = 0;
    g_tp_rows_order_layers = g_tp_rows_order_own = 0;
    g_tp_wait_open = false;
    pthread_mutex_unlock(&g_tp_wait_mu);
    if (open && rows.layers >= DS4_TP_ROWS_REPORT_MIN_LAYERS) {
        const double n = (double)rows.layers;
        fprintf(stderr, "ds4-tp: balance prefill by rows: rank %d of %d runs %u of %u rows, the tail at least %u, "
                        "every rank at least %u; before the hand-offs %.3f ms, per-row stages %.3f ms, experts %.3f ms "
                        "a layer; waits %.3f ms at the hand-offs, %.3f ms at the mix gate, %.3f ms at the partial gate "
                        "(%u layers)%s%s\n",
                (int)g_tp_split_rank, (int)g_tp_split_world, rows.own_rows, rows.total_rows, rows.tail_min_rows,
                rows.rank_min_rows,
                rows.handoff_ms / n, rows.stages_ms / n, rows.experts_ms / n, rows.handoff_wait_ms / n,
                rows.mix_wait_ms / n, rows.partial_wait_ms / n, rows.layers, plan[0] ? "; the plan is " : "", plan);
    }
    if (open && rows.layers >= DS4_TP_ROWS_REPORT_MIN_LAYERS) {
        const double n = (double)rows.layers;
        char event[768];
        ds4_json j;
        ds4_json_init(&j, event, sizeof event, "balance", "prefillRows");
        ds4_json_uint(&j, "rank", (unsigned)g_tp_split_rank);
        ds4_json_uint(&j, "world", (unsigned)g_tp_split_world);
        ds4_json_uint(&j, "own", rows.own_rows);
        ds4_json_uint(&j, "total", rows.total_rows);
        ds4_json_uint(&j, "tailMin", rows.tail_min_rows);
        ds4_json_uint(&j, "rankMin", rows.rank_min_rows);
        ds4_json_double(&j, "handoffMs", rows.handoff_ms / n);
        ds4_json_double(&j, "stageMs", rows.stages_ms / n);
        ds4_json_double(&j, "expertMs", rows.experts_ms / n);
        ds4_json_double(&j, "mixWaitMs", rows.mix_wait_ms / n);
        ds4_json_double(&j, "partWaitMs", rows.partial_wait_ms / n);
        ds4_json_uint(&j, "layers", rows.layers);
        if (plan_epoch) {
            ds4_json_uint(&j, "planEpoch", plan_epoch);
            ds4_json_text(&j, "planWeights", plan_weights);
            ds4_json_text(&j, "planExperts", plan_experts);
        }
        ds4_json_send(&j);
    }
    if (open && order_layers)
        fprintf(stderr, "ds4-tp: rows by rank: rank %d took its own rows first on %u of %u layers "
                        "(DS4_TP_ROWS_IDLE_OWN_FIRST=%g)\n",
                (int)g_tp_split_rank, order_own, order_layers, order_min_ms);
    if (!open || gates == 0) return;
    const double span_ms = ds4_gpu_now_ms() - first_ms;
    char tens[320];
    size_t used = 0;
    for (uint32_t t = 0; t < DS4_TP_WAIT_TENS && used < sizeof(tens); t++) {
        if (tens_ms[t] <= 0.0) continue;
        used += (size_t)snprintf(tens + used, sizeof(tens) - used, "%s%u-%u %.0f", used ? ", " : "",
                                 t * 10u, t * 10u + 9u, tens_ms[t]);
    }
    if (!used) tens[0] = '\0';
    {
        char event[512];
        ds4_json j;
        ds4_json_init(&j, event, sizeof event, "link", "gates");
        ds4_json_uint(&j, "tokens", tokens);
        ds4_json_uint(&j, "rank", (unsigned)g_tp_split_rank);
        ds4_json_uint(&j, "world", (unsigned)g_tp_split_world);
        ds4_json_uint(&j, "gates", (unsigned)gates);
        ds4_json_double(&j, "longestMs", max_ms);
        ds4_json_uint(&j, "longestLayer", max_layer);
        ds4_json_uint(&j, "longestGate", max_gate);
        ds4_json_double(&j, "sumMs", sum_ms);
        ds4_json_double(&j, "spanMs", span_ms);
        ds4_json_uint(&j, "boundMs", (unsigned)DS4_TP_PREFILL_GATE_WAIT_MS);
        ds4_json_send(&j);
    }
    fprintf(stderr, "ds4-tp: gate waits for a prompt of %u tokens: rank %d of %d, %llu gates, longest %.1f ms "
                    "(layer %u gate %u), %.1f ms at the gates of %.1f ms (%.1f%%), a gate's bound %u ms; "
                    "gate 0 %.0f ms, gate 1 %.0f ms; by layers %s\n",
            tokens, (int)g_tp_split_rank, (int)g_tp_split_world, (unsigned long long)gates, max_ms,
            max_layer, max_gate, sum_ms, span_ms, span_ms > 0.0 ? 100.0 * sum_ms / span_ms : 0.0,
            (unsigned)DS4_TP_PREFILL_GATE_WAIT_MS, gate_ms[0], gate_ms[1], tens);
}

static void ds4_gpu_tp_poll_prev_check(bool profile) {
    if (profile && g_tp_poll_prev_valid) {
        const uint32_t hit = g_tp_poll_status[g_tp_poll_prev_slot * 2u];
        if (hit != 0xffffffffu) {
            g_tp_stat_poll_lines += hit;
            if (hit > g_tp_stat_poll_max_line) g_tp_stat_poll_max_line = hit;
            g_tp_stat_poll_count++;
        }
    }
    if (g_tp_poll_prev_valid &&
        g_tp_poll_status[g_tp_poll_prev_slot * 2u] == 0xffffffffu &&
        !g_tp_shutdown) {
        if (!ds4_gpu_tp_failed_mark())
            fprintf(stderr,
                    "ds4: TP poll gate timed out (seq %llu, slot %u)\n",
                    (unsigned long long)g_tp_poll_prev_seq,
                    g_tp_poll_prev_slot);
        ds4_gpu_tp_abort_coherent_waits();
    }
}

static uint32_t ds4_gpu_tp_checksum_u32(const volatile uint32_t *payload, uint32_t w0, uint32_t w1) {
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    const uint32_t *p = (const uint32_t *)(uintptr_t)(payload + w0);
    uint32_t n = w1 > w0 ? w1 - w0 : 0u;
    uint32_t sum = 0u;
#if defined(__aarch64__)
    uint32x4_t s0 = vdupq_n_u32(0u);
    uint32x4_t s1 = vdupq_n_u32(0u);
    uint32x4_t s2 = vdupq_n_u32(0u);
    uint32x4_t s3 = vdupq_n_u32(0u);
    while (n >= 16u) {
        s0 = vaddq_u32(s0, vld1q_u32(p));
        s1 = vaddq_u32(s1, vld1q_u32(p + 4));
        s2 = vaddq_u32(s2, vld1q_u32(p + 8));
        s3 = vaddq_u32(s3, vld1q_u32(p + 12));
        p += 16;
        n -= 16u;
    }
    while (n >= 4u) {
        s0 = vaddq_u32(s0, vld1q_u32(p));
        p += 4;
        n -= 4u;
    }
    s0 = vaddq_u32(vaddq_u32(s0, s1), vaddq_u32(s2, s3));
    sum = vaddvq_u32(s0);
#else
    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    while (n >= 4u) {
        a0 += p[0];
        a1 += p[1];
        a2 += p[2];
        a3 += p[3];
        p += 4;
        n -= 4u;
    }
    sum = a0 + a1 + a2 + a3;
#endif
    while (n--) sum += *p++;
    __asm__ __volatile__("" ::: "memory");
    return sum;
}

static void *ds4_gpu_tp_service_thread(void *arg) {
    (void)arg;
    const bool profile = getenv("DS4_TP_GATE_PROFILE") != NULL;
    while (1) {
        pthread_mutex_lock(&g_tp_mutex);
        while (g_tp_queue_count == 0 && !g_tp_shutdown)
            pthread_cond_wait(&g_tp_cond, &g_tp_mutex);
        if (g_tp_shutdown && g_tp_queue_count == 0) {
            pthread_mutex_unlock(&g_tp_mutex);
            break;
        }
        ds4_gpu_tp_request req = g_tp_queue[g_tp_queue_head];
        g_tp_queue_head = (g_tp_queue_head + 1) % DS4_GPU_TP_QUEUE;
        g_tp_queue_count--;
        pthread_mutex_unlock(&g_tp_mutex);

        const double t0 = ds4_gpu_now_ms();
        uint32_t spins = 0;
        const bool skip_arrival = req.role == DS4_TP_ROLE_RECV;
        if (!skip_arrival) {
            if (req.big) {
                static int64_t big_spin_us = -1;
                if (big_spin_us < 0)
                    big_spin_us = (int64_t)ds4_gpu_env_u64("DS4_TP_BIG_GATE_SPIN_US", 20u, 0u, 5000u);
                while (g_tp_batch_gpu_event.signaledValue < req.seq) {
                    if (g_tp_shutdown || ds4_gpu_tp_failed_load()) break;
                    if (big_spin_us > 0) usleep((useconds_t)big_spin_us);
                    else if (++spins > (1u << 16)) sched_yield();
                }
            } else if (!req.event_arrival) {
                const uint32_t slot =
                    req.layer * DS4_GPU_TP_GATES_PER_LAYER + req.gate;
                uint32_t want = (uint32_t)req.seq;
                if (req.rows > 0)
                    want = DS4_TP_BATCH_FLAG_TAG | (uint32_t)req.seq;
                volatile uint32_t *const flagp =
                    req.rows > 0 && req.row0 != 0u ? &g_tp_flag2_words[slot] : &g_tp_gpu_flags[slot];
                if (req.parts > 1u) {
                    volatile uint32_t *const pf = &g_tp_part_flags[
                        (uint64_t)ds4_gpu_tp_check_slot(slot, req.rows > 0 ? req.row0 : 0u) *
                        DS4_TP_PUBLISH_PARTS_MAX];
                    for (uint32_t k = 0; k < req.parts && !g_tp_shutdown && !ds4_gpu_tp_failed_load(); k++) {
                        while (__atomic_load_n(&pf[k], __ATOMIC_ACQUIRE) != want) {
                            if (g_tp_shutdown || ds4_gpu_tp_failed_load()) break;
                            if (++spins > (1u << 12) && (spins & 63u) == 0u) sched_yield();
                        }
                    }
                } else {
                    while (__atomic_load_n(flagp, __ATOMIC_ACQUIRE) != want) {
                        if (g_tp_shutdown || ds4_gpu_tp_failed_load()) break;
                        if (++spins > (1u << 12) && (spins & 63u) == 0u) sched_yield();
                    }
                }
            } else if (req.rows > 0) {
                while (g_tp_batch_gpu_event.signaledValue < req.seq) {
                    if (g_tp_shutdown || ds4_gpu_tp_failed_load()) break;
                    if (++spins > (1u << 12) && (spins & 63u) == 0u) sched_yield();
                }
            } else {
                while (g_tp_gpu_event.signaledValue < req.seq) {
                    if (g_tp_shutdown || ds4_gpu_tp_failed_load()) break;
                    if (++spins > (1u << 12) && (spins & 63u) == 0u) sched_yield();
                }
            }
        }
        const double t1 = ds4_gpu_now_ms();
        const uint64_t encoded = req.rows > 0 ? g_tp_batch_seq : g_tp_seq;
        if (profile && encoded >= req.seq) {
            g_tp_stat_encode_lead += encoded - req.seq;
            g_tp_stat_encode_lead_n++;
        }
        if (req.poll && g_tp_check_words && g_tp_slab_cpu && !req.big &&
            req.role != DS4_TP_ROLE_RECV && !g_tp_shutdown && !ds4_gpu_tp_failed_load()) {
            const uint32_t slot = req.layer * DS4_GPU_TP_GATES_PER_LAYER + req.gate;
            const bool batch = req.rows > 0;
            const uint64_t row_bytes = tp_gpu_row_bytes(slot);
            const uint32_t words = (uint32_t)((batch ? req.rows : 1u) * row_bytes / 4u);
            const volatile uint32_t *payload = (const volatile uint32_t *)(g_tp_slab_cpu +
                    (batch ? g_tp_batch_out_off + req.row0 * row_bytes : g_tp_out_off) +
                    tp_gpu_slot_offset(slot, batch));
            const uint32_t mix = (req.rows > 0 ? (DS4_TP_BATCH_FLAG_TAG | (uint32_t)req.seq)
                                               : (uint32_t)req.seq) * 0x9E3779B9u;
            uint64_t tries = 0;
            if (req.parts > 1u) {
                const uint32_t per = (words + req.parts - 1u) / req.parts;
                const volatile uint32_t *const pc = &g_tp_part_checks[
                    (uint64_t)ds4_gpu_tp_check_slot(slot, req.rows > 0 ? req.row0 : 0u) *
                    DS4_TP_PUBLISH_PARTS_MAX];
                for (uint32_t k = 0; k < req.parts && !ds4_gpu_tp_failed_load() && !g_tp_shutdown; k++) {
                    const uint32_t w0 = k * per;
                    const uint32_t w1 = w0 + per < words ? w0 + per : words;
                    for (;;) {
                        const uint32_t want = __atomic_load_n(&pc[k], __ATOMIC_ACQUIRE) ^ mix;
                        if (ds4_gpu_tp_checksum_u32(payload, w0, w1) == want) break;
                        if (++tries > 20000000ull || g_tp_shutdown || ds4_gpu_tp_failed_load()) {
                            if (!g_tp_shutdown && !ds4_gpu_tp_failed_mark())
                                fprintf(stderr, "ds4: TP gate payload part %u never matched its checksum (seq %llu)\n",
                                        k, (unsigned long long)req.seq);
                            ds4_gpu_tp_abort_coherent_waits();
                            break;
                        }
                    }
                }
            }
            for (; req.parts <= 1u && !ds4_gpu_tp_failed_load() && !g_tp_shutdown;) {
                const uint32_t want = __atomic_load_n(
                        &g_tp_check_words[ds4_gpu_tp_check_slot(slot, req.rows > 0 ? req.row0 : 0u)],
                        __ATOMIC_ACQUIRE) ^ mix;
                if (ds4_gpu_tp_checksum_u32(payload, 0u, words) == want) break;
                if (++tries > 20000000ull || g_tp_shutdown || ds4_gpu_tp_failed_load()) {
                    if (!g_tp_shutdown && !ds4_gpu_tp_failed_mark())
                        fprintf(stderr, "ds4: TP gate payload never matched its checksum (seq %llu)\n",
                                (unsigned long long)req.seq);
                    ds4_gpu_tp_abort_coherent_waits();
                    break;
                }
            }
            if (profile) g_tp_stat_cbwait_ms += ds4_gpu_now_ms() - t1;
        }
        if (req.role == DS4_TP_ROLE_SEND && g_tp_slab_cpu && g_tp_tag_ready) {
            const uint32_t slot = req.layer * DS4_GPU_TP_GATES_PER_LAYER + req.gate;
            const bool batch = req.rows > 0;
            const uint64_t row_bytes = tp_gpu_row_bytes(slot);
            volatile uint8_t *const out = g_tp_slab_cpu +
                (batch ? g_tp_batch_out_off + req.row0 * row_bytes : g_tp_out_off) +
                tp_gpu_slot_offset(slot, batch);
            ds4_gpu_tp_tag_write(out, row_bytes, req.layer,
                                 (uint32_t)req.tag, (uint32_t)(req.tag >> 32),
                                 (uint32_t)req.seq);
        }
        int ok = 0;
        if (!g_tp_shutdown && !ds4_gpu_tp_failed_load()) {
            static int gate_noop = -1;
            if (gate_noop < 0) {
                const char *env = getenv("DS4_TP_GATE_NOOP");
                gate_noop = env && env[0] && strcmp(env, "0") != 0;
                if (gate_noop) fprintf(stderr, "ds4: TP gates released without exchanging (DS4_TP_GATE_NOOP): timing only\n");
            }
            if (gate_noop) {
                ok = 1;
            } else if (req.big) {
                const double gx0 = profile ? ds4_gpu_now_ms() : 0.0;
                if (g_tp_big_exchange_fn)
                    ok = g_tp_big_exchange_fn(g_tp_exchange_ud, req.layer,
                                              req.seq, req.big_out,
                                              req.big_in, req.big_bytes,
                                              req.big_in_bytes, req.shape);
                if (profile) {
                    const uint32_t sh = (req.shape & 0x0fu) == DS4_TP_BIG_SHAPE_ROW ? 1u : 0u;
                    g_tp_stat_big_gates[sh]++;
                    g_tp_stat_big_bytes[sh] += (double)req.big_bytes;
                    g_tp_stat_big_gpu_wait_ms[sh] += t1 - t0;
                    g_tp_stat_big_exchange_ms[sh] += ds4_gpu_now_ms() - gx0;
                    if (g_tp_stat_big_gates[sh] % 43u == 0u) {
                        const double nb = (double)g_tp_stat_big_gates[sh];
                        fprintf(stderr, "ds4: TP big gates (%s) %llu: %.1f MB each, gpu-wait %.2f ms, "
                                        "exchange %.2f ms a gate (%.1f GB/s)\n",
                                sh ? "row" : "reduce",
                                (unsigned long long)g_tp_stat_big_gates[sh],
                                g_tp_stat_big_bytes[sh] / nb / 1048576.0,
                                g_tp_stat_big_gpu_wait_ms[sh] / nb,
                                g_tp_stat_big_exchange_ms[sh] / nb,
                                g_tp_stat_big_exchange_ms[sh] > 0.0
                                    ? g_tp_stat_big_bytes[sh] / (g_tp_stat_big_exchange_ms[sh] * 1e6) : 0.0);
                    }
                }
                {
                    const uint32_t kind = req.gate < 2u ? req.gate : 1u;
                    g_tp_pf_ms[kind] += t1 - t0;
                    g_tp_pf_rows[kind] += (double)req.rows;
                    if (profile && g_tp_pf_listener && t1 - t0 > 0.05) {
                        const uint32_t i = (uint32_t)(req.seq % DS4_TP_PF_RING);
                        if (__atomic_load_n(&g_tp_pf_arr_seq[i], __ATOMIC_ACQUIRE) == req.seq) {
                            g_tp_pf_lag_ms += ds4_gpu_tp_pf_load_ms(&g_tp_pf_arr_bits[i]) - t1;
                            g_tp_pf_lag_n++;
                        }
                    }
                    const bool attn_seen = g_tp_pf_rows[0] > 0.0;
                    if (kind == (attn_seen ? 0u : 1u) && ++g_tp_pf_gates % 94u == 0u &&
                        g_tp_pf_rows[1] > 0.0) {
                        double a = attn_seen ? g_tp_pf_ms[0] * 1000.0 / g_tp_pf_rows[0] : 0.0;
                        double f = g_tp_pf_ms[1] * 1000.0 / g_tp_pf_rows[1];
                        const uint64_t brows0 = __atomic_load_n(&g_tp_pf_busy_rows[0], __ATOMIC_RELAXED);
                        const uint64_t brows1 = __atomic_load_n(&g_tp_pf_busy_rows[1], __ATOMIC_RELAXED);
                        if (g_tp_pf_listener && brows1 > 0 && (!attn_seen || brows0 > 0)) {
                            const double a_wait = a, f_wait = f;
                            a = attn_seen ? (double)__atomic_load_n(&g_tp_pf_busy_ns[0], __ATOMIC_RELAXED) /
                                                1000.0 / (double)brows0 : 0.0;
                            f = (double)__atomic_load_n(&g_tp_pf_busy_ns[1], __ATOMIC_RELAXED) /
                                1000.0 / (double)brows1;
                            if (profile)
                                fprintf(stderr, "ds4-tp: prefill feed from the GPU's arrivals: %.3f us a row a "
                                                "layer (between gates %.3f); the listener %+.0f us after "
                                                "the gate thread (%llu kicks)\n",
                                        a + f, a_wait + f_wait,
                                        g_tp_pf_lag_n ? g_tp_pf_lag_ms * 1000.0 / (double)g_tp_pf_lag_n : 0.0,
                                        (unsigned long long)g_tp_pf_lag_n);
                        }
                        fprintf(stderr, "ds4-tp: balance prefill: rank %d of %d computes %.3f us a row "
                                        "a layer between gates (%.0f rows); attention %.3f us, ffn %.3f us\n",
                                (int)g_tp_split_rank, (int)g_tp_split_world, a + f,
                                g_tp_pf_rows[attn_seen ? 0 : 1], a, f);
                        {
                            char event[320];
                            ds4_json j;
                            ds4_json_init(&j, event, sizeof event, "balance", "prefill");
                            ds4_json_uint(&j, "rank", (unsigned)g_tp_split_rank);
                            ds4_json_uint(&j, "world", (unsigned)g_tp_split_world);
                            ds4_json_double(&j, "us", a + f);
                            ds4_json_double(&j, "rows", g_tp_pf_rows[attn_seen ? 0 : 1]);
                            ds4_json_double(&j, "attnUs", a);
                            ds4_json_double(&j, "ffnUs", f);
                            ds4_json_send(&j);
                        }
                    }
                }
            } else if (req.rows > 0) {
                const double bx0 = profile ? ds4_gpu_now_ms() : 0.0;
                if (g_tp_batch_exchange_fn)
                    ok = g_tp_batch_exchange_fn(g_tp_exchange_ud,
                                                req.layer * DS4_GPU_TP_GATES_PER_LAYER + req.gate,
                                                req.row0, req.rows, req.seq);
                if (profile) {
                    g_tp_stat_batch_gates++;
                    g_tp_stat_batch_gpu_wait_ms += t1 - t0;
                    g_tp_stat_batch_exchange_ms += ds4_gpu_now_ms() - bx0;
                }
            } else if (g_tp_exchange_fn) {
                ok = g_tp_exchange_fn(g_tp_exchange_ud, req.layer, req.gate,
                                      req.seq);
            }
        }
        if (!ok && !g_tp_shutdown) {
            if (!ds4_gpu_tp_failed_mark())
                fprintf(stderr, "ds4: TP gate exchange failed (layer %u gate %u seq %llu)\n",
                        req.layer, req.gate, (unsigned long long)req.seq);
            ds4_gpu_tp_abort_coherent_waits();
        }
        if (ok && req.role == DS4_TP_ROLE_RECV && g_tp_slab_cpu && g_tp_tag_ready) {
            const uint32_t slot = req.layer * DS4_GPU_TP_GATES_PER_LAYER + req.gate;
            const bool batch = req.rows > 0;
            const uint64_t row_bytes = tp_gpu_row_bytes(slot);
            const volatile uint8_t *const in = g_tp_slab_cpu +
                (batch ? g_tp_batch_in_off + req.row0 * row_bytes : g_tp_in_off) +
                tp_gpu_slot_offset(slot, batch);
            const int tag_ok = ds4_gpu_tp_tag_check(in, row_bytes, req.layer,
                                                    (uint32_t)req.tag,
                                                    (uint32_t)(req.tag >> 32),
                                                    (uint32_t)req.seq);
            if (!tag_ok && !g_tp_shutdown) {
                if (!ds4_gpu_tp_failed_mark())
                    fprintf(stderr, "ds4: TP select gate tag mismatch (layer %u gate %u seq %llu)\n",
                            req.layer, req.gate, (unsigned long long)req.seq);
                ok = 0;
                ds4_gpu_tp_abort_coherent_waits();
            }
        }
        if (!ok && req.role == DS4_TP_ROLE_RECV && g_tp_select_poison_fn)
            g_tp_select_poison_fn(g_tp_select_poison_ud, req.layer, req.gate, req.rows);
        const double t_ex = ds4_gpu_now_ms();
        if (ok && req.gate != DS4_GPU_TP_GATE_SELECT)
            ds4_gpu_tp_wait_note(req.layer, req.gate, t1, t_ex);
        if (ok && req.big) ds4_gpu_tp_rows_note(req.layer, req.shape, req.seq, t1, t_ex);
        if (!req.big && req.gate < 2u && (req.rows == 0 || req.coherent)) {
            double *const ewma_us =
                &g_tp_exchange_ewma_us[req.rows == 0 ? DS4_TP_EXCHANGE_ONE_ROW : DS4_TP_EXCHANGE_BATCH][req.gate];
            const double ex_us = (t_ex - t1) * 1000.0;
            *ewma_us = *ewma_us == 0.0 ? ex_us : 0.9 * *ewma_us + 0.1 * ex_us;
        }
        if (req.role == DS4_TP_ROLE_SEND) {
            ds4_gpu_tp_poll_prev_check(profile);
            g_tp_poll_prev_valid = 0;
        } else if (req.rows > 0 && req.coherent) {
            const uint32_t timed_out = __atomic_load_n(
                g_tp_coherent_words + DS4_TP_COHERENT_BATCH_WORD + 1u, __ATOMIC_ACQUIRE);
            if (timed_out && timed_out != DS4_TP_COHERENT_ABORT_SENTINEL && !g_tp_shutdown) {
                if (!ds4_gpu_tp_failed_mark())
                    fprintf(stderr, "ds4: TP coherent batch gate wait timed out (seq %u)\n", timed_out);
                ds4_gpu_tp_abort_coherent_waits();
            }
            if (profile && g_tp_stat_spin_prev_batch) {
                ds4_gpu_tp_spin_note(DS4_GPU_TP_GATES_PER_LAYER,
                                     g_tp_coherent_words[DS4_TP_COHERENT_BATCH_WORD + 2u]);
            }
            g_tp_stat_spin_prev_batch = 1;
            const double br0 = profile ? ds4_gpu_now_ms() : 0.0;
            __atomic_thread_fence(__ATOMIC_SEQ_CST);
            __atomic_store_n(&g_tp_coherent_words[DS4_TP_COHERENT_BATCH_WORD],
                             (uint32_t)req.seq, __ATOMIC_SEQ_CST);
            __atomic_thread_fence(__ATOMIC_SEQ_CST);
            if (profile) g_tp_stat_batch_release_ms += ds4_gpu_now_ms() - br0;
        } else if (req.rows > 0) {
            const double br0 = profile ? ds4_gpu_now_ms() : 0.0;
            if (req.big && g_tp_pf_listener) {
                const uint32_t i = (uint32_t)(req.seq % DS4_TP_PF_RING);
                ds4_gpu_tp_pf_store_ms(&g_tp_pf_rel_bits[i], ds4_gpu_now_ms());
                __atomic_store_n(&g_tp_pf_rel_seq[i], req.seq, __ATOMIC_RELEASE);
            }
            g_tp_batch_cpu_event.signaledValue = req.seq;
            if (profile) g_tp_stat_batch_release_ms += ds4_gpu_now_ms() - br0;
        } else if (req.coherent) {
            const uint32_t timed_out = __atomic_load_n(g_tp_coherent_words + 1, __ATOMIC_ACQUIRE);
            if (timed_out && timed_out != DS4_TP_COHERENT_ABORT_SENTINEL && !g_tp_shutdown) {
                if (!ds4_gpu_tp_failed_mark())
                    fprintf(stderr, "ds4: TP coherent gate wait timed out (seq %u)\n", timed_out);
                ds4_gpu_tp_abort_coherent_waits();
            }
            if (profile && g_tp_stat_spin_prev_kind >= 0) {
                ds4_gpu_tp_spin_note(g_tp_stat_spin_prev_kind, g_tp_coherent_words[2]);
            }
            g_tp_stat_spin_prev_kind = req.gate < DS4_GPU_TP_GATES_PER_LAYER ? (int)req.gate : -1;
            const double rel_t0 = profile ? ds4_gpu_now_ms() : 0.0;
            __atomic_thread_fence(__ATOMIC_SEQ_CST);
            __atomic_store_n(&g_tp_coherent_words[0], (uint32_t)req.seq, __ATOMIC_SEQ_CST);
            __atomic_thread_fence(__ATOMIC_SEQ_CST);
            if (profile) g_tp_stat_release_ms += ds4_gpu_now_ms() - rel_t0;
            g_tp_poll_prev_valid = 0;
        } else if (req.poll) {
            const uint32_t slot = req.layer * DS4_GPU_TP_GATES_PER_LAYER + req.gate;
            ds4_gpu_tp_poll_prev_check(profile);
            const uint32_t v = (uint32_t)req.seq;
            const double rel_t0 = profile ? ds4_gpu_now_ms() : 0.0;
            volatile uint32_t *region =
                g_tp_poll_region +
                (size_t)(req.seq % DS4_TP_POLL_RING) *
                    DS4_TP_POLL_LINES * (DS4_TP_POLL_LINE_BYTES / 4u);
            for (uint32_t j = 0; j < DS4_TP_POLL_LINES; j++) {
                __atomic_store_n(&region[j * (DS4_TP_POLL_LINE_BYTES / 4u)],
                                 v, __ATOMIC_RELAXED);
            }
            __atomic_thread_fence(__ATOMIC_SEQ_CST);
            if (profile) g_tp_stat_release_ms += ds4_gpu_now_ms() - rel_t0;
            g_tp_poll_prev_valid = 1;
            g_tp_poll_prev_slot = slot;
            g_tp_poll_prev_seq = req.seq;
        } else {
            g_tp_cpu_event.signaledValue = req.seq;
        }
        if (req.rows > 0 || !req.poll) g_tp_poll_prev_valid = 0;
        if (req.rows == 0 && !req.big) g_tp_last_release_ms = ds4_gpu_now_ms();
        if (profile && !req.big) {
            const double t_rel = ds4_gpu_now_ms();
            const uint32_t pkey = req.layer * DS4_GPU_TP_GATES_PER_LAYER + req.gate;
            if (g_tp_pass_prev_key == UINT32_MAX || pkey <= g_tp_pass_prev_key) {
                if (g_tp_pass_prev_key != UINT32_MAX) {
                    const double between = t1 - g_tp_pass_last_rel_t;
                    if (between > 250.0) {
                        g_tp_pass_idle_n++;
                    } else {
                        g_tp_pass_n++;
                        g_tp_pass_wall_sum += t1 - g_tp_pass_first_t;
                        g_tp_pass_gated_sum += g_tp_pass_last_rel_t - g_tp_pass_first_t;
                        g_tp_pass_between_sum += between;
                        g_tp_pass_compute_sum += g_tp_pass_compute;
                        g_tp_pass_gates_sum += g_tp_pass_gates;
                    }
                }
                g_tp_pass_first_t = t1;
                g_tp_pass_compute = 0.0;
                g_tp_pass_gates = 0;
            } else {
                g_tp_pass_compute += t1 - t0;
            }
            g_tp_pass_gates++;
            g_tp_pass_last_rel_t = t_rel;
            g_tp_pass_prev_key = pkey;
        }
        if (!req.big && req.rows <= DS4_TP_BALANCE_MAX_ROWS)
            ds4_gpu_tp_balance_note(&req, t1 - t0);
        const bool one_row = req.rows == 0 && !req.big;
        if (profile) {
            const double gpu_wait_ms = t1 - t0;
            const double exchange_ms = t_ex - t1;
            if (one_row) {
                g_tp_stat_one_row_gates++;
                g_tp_stat_gpu_wait_ms += gpu_wait_ms;
                g_tp_stat_exchange_ms += exchange_ms;
            }
            if (one_row) {
                const uint32_t key = req.layer * DS4_GPU_TP_GATES_PER_LAYER + req.gate;
                if (g_tp_stat_prev_key == UINT32_MAX || key <= g_tp_stat_prev_key) {
                    g_tp_stat_first_count++;
                    g_tp_stat_first_gpu_wait_ms += gpu_wait_ms;
                    g_tp_stat_first_exchange_ms += exchange_ms;
                }
                g_tp_stat_prev_key = key;
            }
            if (one_row && req.gate < DS4_GPU_TP_GATES_PER_LAYER) {
                g_tp_stat_gate_count[req.gate]++;
                g_tp_stat_gate_gpu_wait_ms[req.gate] += gpu_wait_ms;
                g_tp_stat_gate_exchange_ms[req.gate] += exchange_ms;
            }
            if (++g_tp_stat_gates % 860 == 0) {
                const double attn_count =
                    (double)(g_tp_stat_gate_count[DS4_GPU_TP_GATE_ATTN]
                                 ? g_tp_stat_gate_count[DS4_GPU_TP_GATE_ATTN] : 1u);
                const double ffn_count =
                    (double)(g_tp_stat_gate_count[DS4_GPU_TP_GATE_FFN]
                                 ? g_tp_stat_gate_count[DS4_GPU_TP_GATE_FFN] : 1u);
                const double one_rows = g_tp_stat_one_row_gates ? (double)g_tp_stat_one_row_gates : 1.0;
                fprintf(stderr,
                        "ds4: TP gates %llu: avg gpu-wait %.1f us, exchange %.1f us; "
                        "attn %.1f/%.1f us, ffn %.1f/%.1f us\n",
                        (unsigned long long)g_tp_stat_one_row_gates,
                        g_tp_stat_gpu_wait_ms / one_rows * 1000.0,
                        g_tp_stat_exchange_ms / one_rows * 1000.0,
                        g_tp_stat_gate_gpu_wait_ms[DS4_GPU_TP_GATE_ATTN] /
                            attn_count * 1000.0,
                        g_tp_stat_gate_exchange_ms[DS4_GPU_TP_GATE_ATTN] /
                            attn_count * 1000.0,
                        g_tp_stat_gate_gpu_wait_ms[DS4_GPU_TP_GATE_FFN] /
                            ffn_count * 1000.0,
                        g_tp_stat_gate_exchange_ms[DS4_GPU_TP_GATE_FFN] /
                            ffn_count * 1000.0);
                if (g_tp_stat_batch_gates)
                    fprintf(stderr, "ds4: TP batch gates: %llu, arrival wait %.1f us, exchange %.1f us, release %.1f us per gate\n",
                            (unsigned long long)g_tp_stat_batch_gates,
                            g_tp_stat_batch_gpu_wait_ms * 1e3 / (double)g_tp_stat_batch_gates,
                            g_tp_stat_batch_exchange_ms * 1e3 / (double)g_tp_stat_batch_gates,
                            g_tp_stat_batch_release_ms * 1e3 / (double)g_tp_stat_batch_gates);
                if (g_tp_stat_first_count)
                    fprintf(stderr, "ds4: TP gates: a token's first gate %llu: gpu-wait %.1f us, exchange %.1f us\n",
                            (unsigned long long)g_tp_stat_first_count,
                            g_tp_stat_first_gpu_wait_ms * 1e3 / (double)g_tp_stat_first_count,
                            g_tp_stat_first_exchange_ms * 1e3 / (double)g_tp_stat_first_count);
                static const char *const spin_names[DS4_GPU_TP_SPIN_KINDS] = { "attn", "ffn", "select", "batch" };
                for (int k = 0; k < DS4_GPU_TP_SPIN_KINDS; k++) {
                    if (!g_tp_stat_spin_count[k]) continue;
                    fprintf(stderr, "ds4: TP coherent wait %s: %llu gates, spins avg %.0f max %u\n",
                            spin_names[k], (unsigned long long)g_tp_stat_spin_count[k],
                            g_tp_stat_spin_sum[k] / (double)g_tp_stat_spin_count[k],
                            g_tp_stat_spin_max[k]);
                }
                if (g_tp_pass_n) {
                    const double n = (double)g_tp_pass_n;
                    fprintf(stderr,
                            "ds4: TP passes %llu (%llu after an idle gap left out): "
                            "%.1f us a pass = gated %.1f us (compute %.1f us, exchanges %.1f us; "
                            "%.1f gates) + between passes %.1f us "
                            "(control frames %.1f us, gpu tail %.1f us)\n",
                            (unsigned long long)g_tp_pass_n,
                            (unsigned long long)g_tp_pass_idle_n,
                            g_tp_pass_wall_sum * 1e3 / n,
                            g_tp_pass_gated_sum * 1e3 / n,
                            g_tp_pass_compute_sum * 1e3 / n,
                            (g_tp_pass_gated_sum - g_tp_pass_compute_sum) * 1e3 / n,
                            (double)g_tp_pass_gates_sum / n,
                            g_tp_pass_between_sum * 1e3 / n,
                            g_tp_pass_host_ms[0] * 1e3 / n,
                            g_tp_pass_host_ms[1] * 1e3 / n);
                }
                fprintf(stderr,
                        "ds4: TP gates: encode lead %.2f gates; verify %.1f us; release %.1f us; poll hit line avg %.1f max %llu over %llu\n",
                        g_tp_stat_encode_lead_n ?
                            (double)g_tp_stat_encode_lead / (double)g_tp_stat_encode_lead_n : 0.0,
                        g_tp_stat_cbwait_ms / (double)g_tp_stat_gates * 1000.0,
                        g_tp_stat_release_ms / (double)g_tp_stat_gates * 1000.0,
                        g_tp_stat_poll_count ?
                            (double)g_tp_stat_poll_lines / (double)g_tp_stat_poll_count : 0.0,
                        (unsigned long long)g_tp_stat_poll_max_line,
                        (unsigned long long)g_tp_stat_poll_count);
            }
        }
    }
    return NULL;
}

int ds4_gpu_tp_init(uint32_t rank,
                    uint32_t world,
                    ds4_gpu_tensor *slab, uint64_t gpu_flags_off,
                    uint64_t out_off, uint64_t vec_bytes,
                    ds4_gpu_tp_exchange_fn fn, void *ud) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (g_tp_thread_running || world < 2u || world > 8u || rank >= world) return 0;
    g_tp_split_rank = (int32_t)rank;
    g_tp_split_world = (int32_t)world;
    g_tp_slab_buffer = slab ? ds4_gpu_tensor_buffer(slab) : nil;
    g_tp_slab_buffer_off = slab ? ds4_gpu_tensor_offset(slab) : 0;
    g_tp_gpu_flags_off = gpu_flags_off;
    g_tp_out_off = out_off;
    g_tp_vec_bytes = vec_bytes;
    g_tp_ffn_bytes = 0;
    g_tp_slab_cpu = slab ? (volatile uint8_t *)ds4_gpu_tensor_contents(slab) : NULL;
    g_tp_check_buffer = [g_device newBufferWithLength:(NSUInteger)DS4_TP_POLL_MAX_SLOTS * sizeof(uint32_t)
                                              options:MTLResourceStorageModeShared];
    if (g_tp_check_buffer) {
        memset([g_tp_check_buffer contents], 0, (size_t)DS4_TP_POLL_MAX_SLOTS * sizeof(uint32_t));
        g_tp_check_words = (volatile uint32_t *)[g_tp_check_buffer contents];
        const NSUInteger part_bytes =
            (NSUInteger)DS4_TP_POLL_MAX_SLOTS * DS4_TP_PUBLISH_PARTS_MAX * sizeof(uint32_t);
        g_tp_part_flags_buffer = [g_device newBufferWithLength:part_bytes
                                                       options:[g_tp_check_buffer resourceOptions]];
        g_tp_part_checks_buffer = [g_device newBufferWithLength:part_bytes
                                                        options:[g_tp_check_buffer resourceOptions]];
        g_tp_part_flags = NULL;
        g_tp_part_checks = NULL;
        if (g_tp_part_flags_buffer && g_tp_part_checks_buffer) {
            memset([g_tp_part_flags_buffer contents], 0, (size_t)part_bytes);
            memset([g_tp_part_checks_buffer contents], 0, (size_t)part_bytes);
            g_tp_part_flags = (volatile uint32_t *)[g_tp_part_flags_buffer contents];
            g_tp_part_checks = (volatile uint32_t *)[g_tp_part_checks_buffer contents];
        }
        g_tp_flag2_buffer = [g_device newBufferWithLength:(NSUInteger)DS4_TP_POLL_MAX_SLOTS * sizeof(uint32_t)
                                                  options:[g_tp_check_buffer resourceOptions]];
        if (g_tp_flag2_buffer) {
            memset([g_tp_flag2_buffer contents], 0, (size_t)DS4_TP_POLL_MAX_SLOTS * sizeof(uint32_t));
            g_tp_flag2_words = (volatile uint32_t *)[g_tp_flag2_buffer contents];
        }
    } else {
        g_tp_check_words = NULL;
    }
    g_tp_gpu_flags = slab ?
        (volatile uint32_t *)((uint8_t *)ds4_gpu_tensor_contents(slab) + gpu_flags_off) : NULL;
    g_tp_flag_gates = g_tp_gpu_flags != NULL && getenv("DS4_TP_EVENT_GATES") == NULL &&
                      getenv("DS4_TP_DISABLE_POLL_GATES") == NULL && !g_tp_event_default;
    if (g_tp_event_default)
        fprintf(stderr, "ds4: TP gates: event gates, another rank of this world shares this machine's GPU\n");
    g_tp_poll_gates = false;
    g_tp_poll_buffer = nil;
    g_tp_poll_region = NULL;
    g_tp_poll_status = NULL;
    g_tp_poll_prev_valid = 0;
    g_tp_gate_prefetch = getenv("DS4_TP_DISABLE_GATE_PREFETCH") == NULL;
    memset(g_tp_prefetch_count, 0, sizeof(g_tp_prefetch_count));
    if (g_tp_flag_gates && getenv("DS4_TP_DISABLE_POLL_GATES") == NULL) {
        const NSUInteger region_bytes =
            (NSUInteger)DS4_TP_POLL_LINES * DS4_TP_POLL_LINE_BYTES * DS4_TP_POLL_RING;
        const NSUInteger status_bytes =
            (NSUInteger)DS4_TP_POLL_MAX_SLOTS * 2u * sizeof(uint32_t);
        g_tp_poll_buffer =
            [g_device newBufferWithLength:region_bytes + status_bytes
                                  options:MTLResourceStorageModeShared];
        if (g_tp_poll_buffer) {
            memset([g_tp_poll_buffer contents], 0, region_bytes + status_bytes);
            g_tp_poll_region = (volatile uint32_t *)[g_tp_poll_buffer contents];
            g_tp_poll_status =
                (volatile uint32_t *)((uint8_t *)[g_tp_poll_buffer contents] + region_bytes);
            g_tp_poll_gates = true;
        } else {
            fprintf(stderr, "ds4: TP poll gate buffer failed; using event gates\n");
        }
    }
    g_tp_coherent_gates = false;
    g_tp_batch_coherent_gates = false;
    g_tp_stat_batch_coherent_gates = 0;
    g_tp_stat_batch_prefetch_count = 0;
    const char *coherent_env = getenv("DS4_TP_COHERENT_GATES");
    const bool want_coherent = coherent_env ? strcmp(coherent_env, "0") != 0 : g_tp_coherent_default;
    if (g_tp_poll_gates && want_coherent) {
        g_tp_coherent_gates = ds4_gpu_tp_coherent_setup();
        fprintf(stderr, "ds4: TP coherent gates: %s\n",
                g_tp_coherent_gates ? "on" : "unavailable, poll gates stay");
    }
    g_tp_coherent_max_spins = 0;
    (void)ds4_gpu_tp_coherent_max_spins();
    const char *batch_coh_env = getenv("DS4_TP_BATCH_COHERENT_GATES");
    g_tp_batch_coherent_gates = g_tp_coherent_gates &&
        !(batch_coh_env && batch_coh_env[0] && strcmp(batch_coh_env, "0") == 0);
    if (g_tp_coherent_gates && !g_tp_batch_coherent_gates)
        fprintf(stderr, "ds4: TP batch coherent gates: off (DS4_TP_BATCH_COHERENT_GATES=0)\n");
    g_tp_gpu_event = [g_device newSharedEvent];
    g_tp_cpu_event = [g_device newSharedEvent];
    g_tp_batch_gpu_event = [g_device newSharedEvent];
    g_tp_batch_cpu_event = [g_device newSharedEvent];
    if (!g_tp_gpu_event || !g_tp_cpu_event ||
        !g_tp_batch_gpu_event || !g_tp_batch_cpu_event) {
        fprintf(stderr, "ds4: failed to create TP shared events\n");
        return 0;
    }
    if (ds4_gpu_tp_pf_arrivals_on() && !g_tp_pf_listener) {
        g_tp_pf_listener = [[MTLSharedEventListener alloc] init];
        fprintf(stderr, "ds4: TP prefill feed: %s\n", g_tp_pf_listener
                ? "the GPU's arrivals (DS4_TP_PF_ARRIVALS=0 for the time between gates)"
                : "no event listener, the time between gates");
    }
    g_tp_exchange_fn = fn;
    g_tp_exchange_ud = ud;
    g_tp_seq = 0;
    g_tp_pending_release = 0;
    g_tp_kick_first = 0;
    g_tp_kick_last = 0;
    g_tp_batch_seq = 0;
    g_tp_shutdown = 0;
    __atomic_store_n(&g_tp_failed_flag, 0, __ATOMIC_SEQ_CST);
    ds4_gpu_tp_decode_window_reset();
    g_tp_queue_head = 0;
    g_tp_queue_count = 0;
    g_tp_stat_gates = 0;
    g_tp_stat_one_row_gates = 0;
    g_tp_stat_encode_lead = 0;
    g_tp_stat_encode_lead_n = 0;
    g_tp_stat_gpu_wait_ms = 0.0;
    g_tp_stat_exchange_ms = 0.0;
    memset(g_tp_stat_gate_count, 0, sizeof(g_tp_stat_gate_count));
    memset(g_tp_stat_gate_gpu_wait_ms, 0,
           sizeof(g_tp_stat_gate_gpu_wait_ms));
    memset(g_tp_stat_gate_exchange_ms, 0,
           sizeof(g_tp_stat_gate_exchange_ms));
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_set_qos_class_np(&attr, QOS_CLASS_USER_INTERACTIVE, 0);
    if (pthread_create(&g_tp_thread, &attr, ds4_gpu_tp_service_thread, NULL) != 0) {
        pthread_attr_destroy(&attr);
        fprintf(stderr, "ds4: failed to start TP gate service thread\n");
        return 0;
    }
    pthread_attr_destroy(&attr);
    g_tp_thread_running = 1;
    const bool keepalive = getenv("DS4_TP_NO_KEEPALIVE") == NULL &&
        ((!g_tp_coherent_gates && !g_tp_event_default) || getenv("DS4_TP_KEEPALIVE") != NULL);
    fprintf(stderr, "ds4: TP keep-alive: %s\n",
            keepalive ? "on" :
            g_tp_coherent_gates ? "off, the coherent gates spin on the GPU" :
            g_tp_event_default ? "off, another rank of this world shares this machine's GPU" : "off");
    if (keepalive) {
        uint32_t ka_tgs = ds4_gpu_tp_keepalive_tgs_from_env();
        g_tp_keepalive_queue = [g_device newCommandQueue];
        ds4_gpu_configure_queue_priority(g_tp_keepalive_queue, 0);
        g_tp_keepalive_buffer = [g_device newBufferWithLength:(NSUInteger)ka_tgs * 256u * sizeof(float)
                                                      options:MTLResourceStorageModeShared];
        if (g_tp_keepalive_queue && g_tp_keepalive_buffer &&
            pthread_create(&g_tp_keepalive_thread, NULL,
                           ds4_gpu_tp_keepalive_thread, NULL) == 0) {
            g_tp_keepalive_running = 1;
        } else {
            fprintf(stderr, "ds4: TP keep-alive setup failed (continuing without)\n");
        }
    }
    const char *idle_env = getenv("DS4_TP_KEEPALIVE_IDLE");
    if (!keepalive && rank > 0u && g_tp_coherent_gates && !g_tp_event_default &&
        g_tp_coherent_keepalive && !(idle_env && strcmp(idle_env, "0") == 0)) {
        g_tp_keepalive_queue = [g_device newCommandQueue];
        ds4_gpu_configure_queue_priority(g_tp_keepalive_queue, 0);
        g_tp_keepalive_buffer = [g_device newBufferWithLength:256u * sizeof(float)
                                                      options:MTLResourceStorageModeShared];
        g_tp_idle_keepalive_stop_buffer = [g_device newBufferWithLength:64
                                                                options:MTLResourceStorageModeShared];
        if (g_tp_keepalive_queue && g_tp_keepalive_buffer && g_tp_idle_keepalive_stop_buffer) {
            memset([g_tp_keepalive_buffer contents], 0, 256u * sizeof(float));
            g_tp_idle_keepalive_stop = (uint32_t *)[g_tp_idle_keepalive_stop_buffer contents];
            __atomic_store_n(g_tp_idle_keepalive_stop, 1u, __ATOMIC_SEQ_CST);
            __atomic_store_n(&g_tp_idle_keepalive_waiting, 0, __ATOMIC_SEQ_CST);
            __atomic_store_n(&g_tp_idle_keepalive_inflight, 0, __ATOMIC_SEQ_CST);
            if (pthread_create(&g_tp_keepalive_thread, NULL,
                               ds4_gpu_tp_idle_keepalive_thread, NULL) == 0) {
                g_tp_keepalive_running = 1;
                g_tp_idle_keepalive = 1;
                const uint64_t idle_ms = ds4_gpu_tp_keepalive_idle_bound_ns() / 1000000ull;
                if (idle_ms)
                    fprintf(stderr, "ds4: TP keep-alive: while this worker waits for the leader's next command, for at most %llu ms of a wait\n",
                            (unsigned long long)idle_ms);
                else
                    fprintf(stderr, "ds4: TP keep-alive: while this worker waits for the leader's next command\n");
            }
        }
        if (!g_tp_idle_keepalive)
            fprintf(stderr, "ds4: TP worker keep-alive setup failed (continuing without)\n");
    }
    return 1;
}

double ds4_gpu_measure_read_gbps(const void *model_map, uint64_t model_size,
                                 uint64_t offset, uint64_t bytes) {
    if (!g_initialized && !ds4_gpu_init()) return 0.0;
    if (bytes < 16u * 1024u * 1024u || g_batch_cb) return 0.0;
    id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_tp_read_bandwidth");
    if (!pipeline) return 0.0;
    double best_ms = 0.0;
    @autoreleasepool {
        uint64_t inner = 0;
        id<MTLBuffer> buf = ds4_gpu_wrap_model_range(model_map, model_size, offset, bytes, &inner);
        id<MTLBuffer> sink = [g_device newBufferWithLength:16 options:MTLResourceStorageModeShared];
        if (!buf || !sink) return 0.0;
        const uint64_t n_words = bytes / 16u;
        for (int pass = 0; pass < 4; pass++) {
            id<MTLCommandBuffer> cb = ds4_gpu_new_command_buffer();
            if (!cb) return 0.0;
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pipeline];
            [enc setBuffer:buf offset:(NSUInteger)inner atIndex:0];
            [enc setBuffer:sink offset:0 atIndex:1];
            [enc setBytes:&n_words length:sizeof(n_words) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(4096, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            ds4_gpu_note_commit(cb, "tensor service");
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) return 0.0;
            const double ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
            if (pass > 0 && ms > 0.0 && (best_ms == 0.0 || ms < best_ms)) best_ms = ms;
        }
    }
    return best_ms > 0.0 ? (double)bytes / (best_ms * 1e-3) / 1e9 : 0.0;
}

static bool ds4_gpu_tp_coherent_flush_due_rows(uint32_t rows) {
    static int explicit_every = -1;
    static uint32_t since_flush = 0;
    if (explicit_every < 0) {
        const char *env = getenv("DS4_TP_COHERENT_FLUSH_EVERY");
        explicit_every = (env && env[0])
            ? (int)ds4_gpu_env_u64("DS4_TP_COHERENT_FLUSH_EVERY", 4u, 1u, 64u)
            : 0;
    }
    uint32_t every = 4u;
    if (explicit_every > 0) {
        every = (uint32_t)explicit_every;
    } else if (rows >= 4u && [g_pending_cbs count] >= 2u) {
        every = rows >= 8u ? 12u : 8u;
    }
    if (++since_flush >= every) {
        since_flush = 0;
        return true;
    }
    return false;
}

static uint32_t ds4_gpu_tp_publish_parts(uint32_t words) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("DS4_TP_PUBLISH_PARTS");
        on = !(v && v[0] && strcmp(v, "0") == 0);
        if (on) fprintf(stderr, "ds4: TP gates publish their rows in parts, a threadgroup each\n");
    }
    if (!on || !g_tp_coherent_publish_parts || !g_tp_part_flags || !g_tp_part_checks) return 1u;
    uint32_t parts = (words + 1023u) / 1024u;
    if (parts > DS4_TP_PUBLISH_PARTS_MAX) parts = DS4_TP_PUBLISH_PARTS_MAX;
    return parts ? parts : 1u;
}

int ds4_gpu_tp_gate_encode(uint32_t layer, uint32_t gate) {
    return ds4_gpu_tp_gate_encode_role(layer, gate, DS4_TP_ROLE_BOTH, 0);
}

int ds4_gpu_tp_gate_encode_role(uint32_t layer, uint32_t gate, uint32_t role, uint64_t tag) {
    @autoreleasepool {
        if (!g_batch_cb) {
            fprintf(stderr, "ds4: TP gate encode without an open command batch (layer %u gate %u)\n",
                    layer, gate);
            return 0;
        }
        if (!g_tp_thread_running) {
            fprintf(stderr, "ds4: TP gate encode without the gate service (layer %u)\n", layer);
            return 0;
        }
        if (ds4_gpu_tp_failed()) return 0;
        g_tp_fold_req_active = 0;
        static int skip = -1;
        if (skip < 0) {
            skip = getenv("DS4_TP_GATE_SKIP") != NULL;
            if (skip) fprintf(stderr, "ds4: TP one-row gates skipped (DS4_TP_GATE_SKIP): timing only\n");
        }
        if (skip) return 1;
        const uint64_t seq = ++g_tp_seq;
        ds4_gpu_note_batch_tp_gate(layer, gate, seq);
        const bool event_arrival = g_tp_session_batch_mode || !g_tp_flag_gates;
        const uint32_t slot = layer * DS4_GPU_TP_GATES_PER_LAYER + gate;
        const bool send = role == DS4_TP_ROLE_SEND;
        const bool recv = role == DS4_TP_ROLE_RECV;
        uint32_t pub_parts = 1u;
        if (!event_arrival && !recv) {
            const uint32_t value = (uint32_t)seq;
            int owned = 0;
            id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
            if (!cb || owned) return 0;
            const uint64_t row_bytes = tp_gpu_row_bytes(slot);
            const bool checked =
                g_tp_poll_gates && !g_ssd_streaming_mode && g_tp_check_words != NULL &&
                slot < DS4_TP_POLL_MAX_SLOTS && row_bytes != 0;
            const bool coherent = checked && g_tp_coherent_gates;
            const bool prepublished = checked && !coherent && g_tp_flag_prepublished_seq == seq;
            g_tp_flag_prepublished_seq = 0;
            if (coherent) {
                const uint32_t words = (uint32_t)(row_bytes / 4u);
                pub_parts = ds4_gpu_tp_publish_parts(words);
                id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
                [enc setComputePipelineState:pub_parts > 1u ? g_tp_coherent_publish_parts
                                                            : g_tp_coherent_publish];
                [enc setBuffer:g_tp_slab_buffer
                        offset:(NSUInteger)(g_tp_slab_buffer_off + g_tp_out_off + tp_gpu_slot_offset(slot, false))
                       atIndex:0];
                [enc setBytes:&words length:sizeof(words) atIndex:1];
                if (pub_parts > 1u) {
                    const NSUInteger at = (NSUInteger)slot * DS4_TP_PUBLISH_PARTS_MAX * sizeof(uint32_t);
                    [enc setBuffer:g_tp_part_flags_buffer offset:at atIndex:2];
                    [enc setBuffer:g_tp_part_checks_buffer offset:at atIndex:3];
                } else {
                    [enc setBuffer:g_tp_slab_buffer
                            offset:(NSUInteger)(g_tp_slab_buffer_off + g_tp_gpu_flags_off + (uint64_t)slot * 4u)
                           atIndex:2];
                    [enc setBuffer:g_tp_check_buffer offset:(NSUInteger)slot * 4u atIndex:3];
                }
                [enc setBytes:&value length:sizeof(value) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(pub_parts, 1, 1)
                     threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                ds4_gpu_end_compute_encoder(cb, enc);
                ds4_gpu_close_batch_encoder();
            } else if (prepublished) {
                ds4_gpu_close_batch_encoder();
            } else {
            id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline(
                checked ? "kernel_core_tp_flag_set_checked" : "kernel_core_tp_flag_set");
            if (!pipeline) return 0;
            id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
            [enc setComputePipelineState:pipeline];
            [enc setBuffer:g_tp_slab_buffer
                    offset:(NSUInteger)(g_tp_slab_buffer_off + g_tp_gpu_flags_off + (uint64_t)slot * 4u)
                   atIndex:0];
            if (checked) {
                const uint32_t words = (uint32_t)(row_bytes / 4u);
                [enc setBuffer:g_tp_check_buffer offset:(NSUInteger)slot * 4u atIndex:1];
                [enc setBytes:&value length:sizeof(value) atIndex:2];
                [enc setBuffer:g_tp_slab_buffer
                        offset:(NSUInteger)(g_tp_slab_buffer_off + g_tp_out_off + tp_gpu_slot_offset(slot, false))
                       atIndex:3];
                [enc setBytes:&words length:sizeof(words) atIndex:4];
                [enc setThreadgroupMemoryLength:8 * sizeof(uint32_t) atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                     threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                [enc setBytes:&value length:sizeof(value) atIndex:1];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                     threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            }
            ds4_gpu_end_compute_encoder(cb, enc);
            ds4_gpu_close_batch_encoder();
            }
        } else {
            ds4_gpu_close_batch_encoder();
            if (!recv) [g_batch_cb encodeSignalEvent:g_tp_gpu_event value:seq];
        }
        const bool poll_gate =
            !event_arrival && g_tp_poll_gates && !g_ssd_streaming_mode &&
            slot < DS4_TP_POLL_MAX_SLOTS;
        if (send) {
            if (!ds4_gpu_flush_commands()) return 0;
            if ([g_pending_cbs count] > DS4_TP_POLL_MAX_INFLIGHT) {
                id<MTLCommandBuffer> old_cb =
                    g_pending_cbs[[g_pending_cbs count] - 1u - DS4_TP_POLL_MAX_INFLIGHT];
                [old_cb waitUntilCompleted];
            }
        } else if (poll_gate) {
            if (!g_tp_coherent_gates || ds4_gpu_tp_coherent_flush_due_rows(1u)) {
                if (!ds4_gpu_flush_commands()) return 0;
                if ([g_pending_cbs count] > DS4_TP_POLL_MAX_INFLIGHT) {
                    id<MTLCommandBuffer> old_cb =
                        g_pending_cbs[[g_pending_cbs count] - 1u - DS4_TP_POLL_MAX_INFLIGHT];
                    [old_cb waitUntilCompleted];
                }
            }
            if (g_tp_coherent_gates) {
                ds4_gpu_note_batch_tp_gate(layer, gate, seq);
                if (ds4_gpu_tp_coherent_prefetch_on())
                    (void)ds4_gpu_tp_encode_gate_prefetch(gate, DS4_TP_EXCHANGE_ONE_ROW);
                const uint32_t value = (uint32_t)seq;
                const uint32_t max_spins = ds4_gpu_tp_coherent_max_spins();
                id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(g_batch_cb);
                [enc setComputePipelineState:g_tp_coherent_wait];
                [enc setBuffer:g_tp_coherent_buffer offset:0 atIndex:0];
                [enc setBytes:&value length:sizeof(value) atIndex:1];
                [enc setBytes:&max_spins length:sizeof(max_spins) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                     threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                ds4_gpu_end_compute_encoder(g_batch_cb, enc);
                goto queue_request;
            }
            (void)ds4_gpu_tp_encode_gate_prefetch(gate, DS4_TP_EXCHANGE_ONE_ROW);
            id<MTLComputePipelineState> poll_pipeline =
                ds4_gpu_get_pipeline("kernel_core_tp_poll_release");
            if (!poll_pipeline) return 0;
            const uint32_t value = (uint32_t)seq;
            const uint32_t nlines = DS4_TP_POLL_LINES;
            id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(g_batch_cb);
            [enc setComputePipelineState:poll_pipeline];
            [enc setBuffer:g_tp_poll_buffer
                    offset:(NSUInteger)(seq % DS4_TP_POLL_RING) *
                           DS4_TP_POLL_LINES * DS4_TP_POLL_LINE_BYTES
                   atIndex:0];
            [enc setBytes:&value length:sizeof(value) atIndex:1];
            [enc setBytes:&nlines length:sizeof(nlines) atIndex:2];
            [enc setBuffer:g_tp_poll_buffer
                    offset:(NSUInteger)DS4_TP_POLL_LINES * DS4_TP_POLL_LINE_BYTES *
                               DS4_TP_POLL_RING +
                           (NSUInteger)slot * 2u * sizeof(uint32_t)
                   atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            ds4_gpu_end_compute_encoder(g_batch_cb, enc);
        } else {
            static int event_flush = -1;
            if (event_flush < 0) {
                const char *env = getenv("DS4_TP_EVENT_GATE_FLUSH");
                event_flush = env && env[0] && strcmp(env, "0") != 0;
                if (event_flush)
                    fprintf(stderr, "ds4: TP event gates end their command buffer at each arrival\n");
            }
            if ((event_flush || g_ssd_streaming_mode) && !ds4_gpu_flush_commands()) return 0;
            [g_batch_cb encodeWaitForEvent:g_tp_cpu_event value:seq];
        }
queue_request:
        pthread_mutex_lock(&g_tp_mutex);
        if (g_tp_queue_count >= DS4_GPU_TP_QUEUE) {
            pthread_mutex_unlock(&g_tp_mutex);
            fprintf(stderr, "ds4: TP gate queue overflow\n");
            return 0;
        }
        uint32_t tail = (g_tp_queue_head + g_tp_queue_count) % DS4_GPU_TP_QUEUE;
        g_tp_queue[tail].layer = layer;
        g_tp_queue[tail].gate = gate;
        g_tp_queue[tail].rows = 0;
        g_tp_queue[tail].row0 = 0;
        g_tp_queue[tail].poll = poll_gate ? 1u : 0u;
        g_tp_queue[tail].coherent = (poll_gate && g_tp_coherent_gates) ? 1u : 0u;
        g_tp_queue[tail].parts = pub_parts;
        g_tp_queue[tail].event_arrival = event_arrival ? 1u : 0u;
        g_tp_queue[tail].seq = seq;
        g_tp_queue[tail].big_out = NULL;
        g_tp_queue[tail].big_in = NULL;
        g_tp_queue[tail].big_bytes = 0;
        g_tp_queue[tail].big = 0u;
        g_tp_queue[tail].role = role;
        g_tp_queue[tail].tag = tag;
        g_tp_queue_count++;
        pthread_cond_signal(&g_tp_cond);
        pthread_mutex_unlock(&g_tp_mutex);
        return 1;
    }
}

static uint64_t ds4_gpu_tp_batch_gate_publish_rows(uint32_t layer, uint32_t gate, uint32_t row0,
                                                   uint32_t rows, uint32_t role, uint64_t tag,
                                                   bool *coherent_out) {
    @autoreleasepool {
        if (!g_batch_cb) return 0;
        if (!g_tp_thread_running || !ds4_tp_batch_range_fits(row0, rows) || gate >= DS4_GPU_TP_GATES_PER_LAYER)
            return 0;
        if (ds4_gpu_tp_failed()) return 0;
        const uint64_t seq = ++g_tp_batch_seq;
        ds4_gpu_note_batch_tp_gate(layer, gate, seq);
        const uint32_t slot = layer * DS4_GPU_TP_GATES_PER_LAYER + gate;
        const bool send = role == DS4_TP_ROLE_SEND;
        const bool recv = role == DS4_TP_ROLE_RECV;
        const uint64_t row_bytes = tp_gpu_row_bytes(slot);
        const bool can_coherent =
            g_tp_flag_gates && g_tp_poll_gates && g_tp_coherent_gates &&
            !g_ssd_streaming_mode && g_tp_check_words != NULL &&
            slot < DS4_TP_POLL_MAX_SLOTS / 2u && row_bytes != 0 &&
            g_tp_batch_stride != 0 &&
            (row0 == 0u || g_tp_flag2_words != NULL);
        const bool coherent = can_coherent &&
            (!g_tp_session_batch_mode || g_tp_batch_coherent_gates);
        const bool event_arrival =
            (g_tp_session_batch_mode && !coherent) || !g_tp_flag_gates ||
            (row0 != 0u && g_tp_flag2_words == NULL);
        uint32_t pub_parts = 1u;
        if (coherent && !recv) {
            const uint32_t value = DS4_TP_BATCH_FLAG_TAG | (uint32_t)seq;
            const uint32_t words = (uint32_t)(rows * row_bytes / 4u);
            int owned = 0;
            id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
            if (!cb || owned) return 0;
            pub_parts = ds4_gpu_tp_publish_parts(words);
            id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
            [enc setComputePipelineState:pub_parts > 1u ? g_tp_coherent_publish_parts
                                                        : g_tp_coherent_publish];
            [enc setBuffer:g_tp_slab_buffer
                    offset:(NSUInteger)(g_tp_slab_buffer_off + g_tp_batch_out_off +
                                        tp_gpu_slot_offset(slot, true) + row0 * row_bytes)
                   atIndex:0];
            [enc setBytes:&words length:sizeof(words) atIndex:1];
            if (pub_parts > 1u) {
                const NSUInteger at = (NSUInteger)ds4_gpu_tp_check_slot(slot, row0) *
                                      DS4_TP_PUBLISH_PARTS_MAX * sizeof(uint32_t);
                [enc setBuffer:g_tp_part_flags_buffer offset:at atIndex:2];
                [enc setBuffer:g_tp_part_checks_buffer offset:at atIndex:3];
            } else {
                if (row0 == 0u) {
                    [enc setBuffer:g_tp_slab_buffer
                            offset:(NSUInteger)(g_tp_slab_buffer_off + g_tp_gpu_flags_off + (uint64_t)slot * 4u)
                           atIndex:2];
                } else {
                    [enc setBuffer:g_tp_flag2_buffer offset:(NSUInteger)slot * 4u atIndex:2];
                }
                [enc setBuffer:g_tp_check_buffer
                        offset:(NSUInteger)ds4_gpu_tp_check_slot(slot, row0) * 4u
                       atIndex:3];
            }
            [enc setBytes:&value length:sizeof(value) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(pub_parts, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ds4_gpu_end_compute_encoder(cb, enc);
            ds4_gpu_close_batch_encoder();
            if (!send && ds4_gpu_tp_coherent_flush_due_rows(rows)) {
                if (!ds4_gpu_flush_commands()) return 0;
                ds4_gpu_note_batch_tp_gate(layer, gate, seq);
                if ([g_pending_cbs count] > DS4_TP_POLL_MAX_INFLIGHT) {
                    id<MTLCommandBuffer> old_cb =
                        g_pending_cbs[[g_pending_cbs count] - 1u - DS4_TP_POLL_MAX_INFLIGHT];
                    [old_cb waitUntilCompleted];
                }
            }
        } else if (!event_arrival && !recv) {
            const uint32_t value = DS4_TP_BATCH_FLAG_TAG | (uint32_t)seq;
            int owned = 0;
            id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
            if (!cb || owned) return 0;
            id<MTLComputePipelineState> pipeline =
                ds4_gpu_get_pipeline("kernel_core_tp_flag_set");
            if (!pipeline) return 0;
            id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
            [enc setComputePipelineState:pipeline];
            if (row0 == 0u) {
                [enc setBuffer:g_tp_slab_buffer
                        offset:(NSUInteger)(g_tp_slab_buffer_off + g_tp_gpu_flags_off + (uint64_t)slot * 4u)
                       atIndex:0];
            } else {
                [enc setBuffer:g_tp_flag2_buffer offset:(NSUInteger)slot * 4u atIndex:0];
            }
            [enc setBytes:&value length:sizeof(value) atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            ds4_gpu_end_compute_encoder(cb, enc);
            ds4_gpu_close_batch_encoder();
        } else {
            ds4_gpu_close_batch_encoder();
            if (!recv) [g_batch_cb encodeSignalEvent:g_tp_batch_gpu_event value:seq];
        }
        if (send) {
            if (!ds4_gpu_flush_commands()) return 0;
            if ([g_pending_cbs count] > DS4_TP_POLL_MAX_INFLIGHT) {
                id<MTLCommandBuffer> old_cb =
                    g_pending_cbs[[g_pending_cbs count] - 1u - DS4_TP_POLL_MAX_INFLIGHT];
                [old_cb waitUntilCompleted];
            }
        }
        pthread_mutex_lock(&g_tp_mutex);
        if (g_tp_queue_count >= DS4_GPU_TP_QUEUE) {
            pthread_mutex_unlock(&g_tp_mutex);
            fprintf(stderr, "ds4: TP gate queue overflow\n");
            return 0;
        }
        uint32_t tail = (g_tp_queue_head + g_tp_queue_count) % DS4_GPU_TP_QUEUE;
        g_tp_queue[tail].layer = layer;
        g_tp_queue[tail].gate = gate;
        g_tp_queue[tail].rows = rows;
        g_tp_queue[tail].row0 = row0;
        g_tp_queue[tail].poll = coherent ? 1u : 0u;
        g_tp_queue[tail].coherent = coherent ? 1u : 0u;
        g_tp_queue[tail].parts = pub_parts;
        g_tp_queue[tail].event_arrival = event_arrival ? 1u : 0u;
        g_tp_queue[tail].seq = seq;
        g_tp_queue[tail].big_out = NULL;
        g_tp_queue[tail].big_in = NULL;
        g_tp_queue[tail].big_bytes = 0;
        g_tp_queue[tail].big = 0u;
        g_tp_queue[tail].role = role;
        g_tp_queue[tail].tag = tag;
        g_tp_queue_count++;
        pthread_cond_signal(&g_tp_cond);
        pthread_mutex_unlock(&g_tp_mutex);
        if (coherent) g_tp_stat_batch_coherent_gates++;
        *coherent_out = coherent;
        return seq;
    }
}

int ds4_gpu_tp_batch_gate_encode_rows(uint32_t layer, uint32_t gate, uint32_t row0, uint32_t rows) {
    bool coherent = false;
    const uint64_t seq = ds4_gpu_tp_batch_gate_publish_rows(layer, gate, row0, rows,
                                                            DS4_TP_ROLE_BOTH, 0, &coherent);
    ds4_gpu_tp_batch_gate_prefetch(gate, seq, coherent, DS4_TP_ROLE_BOTH);
    return seq != 0 && ds4_gpu_tp_batch_gate_wait_seq(seq, coherent, DS4_TP_ROLE_BOTH);
}

int ds4_gpu_tp_batch_gate_encode_role(uint32_t layer, uint32_t gate, uint32_t rows,
                                      uint32_t role, uint64_t tag) {
    bool coherent = false;
    const uint64_t seq = ds4_gpu_tp_batch_gate_publish_rows(layer, gate, 0, rows,
                                                            role, tag, &coherent);
    ds4_gpu_tp_batch_gate_prefetch(gate, seq, coherent, role);
    return seq != 0 && ds4_gpu_tp_batch_gate_wait_seq(seq, coherent, role);
}

uint64_t ds4_gpu_tp_batch_gate_publish(uint32_t layer, uint32_t gate, uint32_t row0, uint32_t rows) {
    bool coherent = false;
    const uint64_t seq = ds4_gpu_tp_batch_gate_publish_rows(layer, gate, row0, rows,
                                                            DS4_TP_ROLE_BOTH, 0, &coherent);
    if (seq) g_tp_batch_wait_mode[seq & 255u] = coherent ? 1u : 0u;
    return seq;
}

uint64_t ds4_gpu_tp_batch_gate_publish_role(uint32_t layer, uint32_t gate, uint32_t row0,
                                            uint32_t rows, uint32_t role, uint64_t tag) {
    bool coherent = false;
    const uint64_t seq = ds4_gpu_tp_batch_gate_publish_rows(layer, gate, row0, rows,
                                                            role, tag, &coherent);
    if (seq) g_tp_batch_wait_mode[seq & 255u] = coherent ? 1u : 0u;
    return seq;
}


int ds4_gpu_tp_batch_gate_wait_role(uint64_t seq, uint32_t role) {
    return ds4_gpu_tp_batch_gate_wait_seq(seq, g_tp_batch_wait_mode[seq & 255u] != 0u, role);
}

int ds4_gpu_warm_command_queue(void) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (g_batch_cb) return 1;
    id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_core_tp_keepalive");
    if (!pipeline) return 0;
    const double t0 = ds4_gpu_now_ms();
    @autoreleasepool {
        id<MTLBuffer> scratch = [g_device newBufferWithLength:256u * sizeof(float)
                                                      options:MTLResourceStorageModeShared];
        if (!scratch) return 0;
        memset(scratch.contents, 0, 256u * sizeof(float));
        id<MTLCommandBuffer> cb = ds4_gpu_new_command_buffer();
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        const uint32_t iters = 1u;
        [enc setComputePipelineState:pipeline];
        [enc setBuffer:scratch offset:0 atIndex:0];
        [enc setBytes:&iters length:sizeof(iters) atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        ds4_gpu_note_commit(cb, "queue warm-up");
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return 0;
    }
    if (getenv("DS4_METAL_CB_TIMES"))
        fprintf(stderr, "ds4: command queue warm in %.1f ms\n", ds4_gpu_now_ms() - t0);
    ds4_gpu_queue_keepalive_start();
    return 1;
}

static void *ds4_gpu_queue_keepalive_thread(void *arg) {
    (void)arg;
    id<MTLComputePipelineState> pipeline = nil;
    id<MTLBuffer> scratch = nil;
    @autoreleasepool {
        pipeline = ds4_gpu_get_pipeline("kernel_core_tp_keepalive");
        scratch = [g_device newBufferWithLength:256u * sizeof(float)
                                        options:MTLResourceStorageModeShared];
    }
    if (!pipeline || !scratch) return NULL;
    memset(scratch.contents, 0, 256u * sizeof(float));
    const uint32_t iters = 1u;
    const uint64_t period_ms = ds4_gpu_env_u64("DS4_METAL_QUEUE_KEEPALIVE_MS", 200u, 50u, 10000u);
    const uint64_t period_ns = period_ms * NSEC_PER_MSEC;
    const uint64_t renew_ms =
        ds4_gpu_residency_renew_ms_from_str(getenv("DS4_METAL_RESIDENCY_RENEW_MS"));
    const uint64_t tick_ms = (renew_ms > 0u && renew_ms < period_ms) ? renew_ms : period_ms;
    const uint64_t keep_warm_ns =
        ds4_gpu_env_u64("DS4_METAL_KEEP_WARM_S", 0u, 0u, 86400u) * NSEC_PER_SEC;
    uint64_t last_renew_ns = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    uint64_t last_keepwarm_ns = last_renew_ns;
    int off_queue_said = 0;
    int solo_renew_said = 0;
    while (!__atomic_load_n(&g_queue_keepalive_stop, __ATOMIC_ACQUIRE)) {
        for (uint64_t slept = 0;
             slept < tick_ms && !__atomic_load_n(&g_queue_keepalive_stop, __ATOMIC_ACQUIRE); ) {
            const uint64_t step_ms = (tick_ms - slept) < 50u ? (tick_ms - slept) : 50u;
            usleep((useconds_t)(step_ms * 1000u));
            slept += step_ms;
        }
        if (__atomic_load_n(&g_queue_keepalive_stop, __ATOMIC_ACQUIRE)) break;
        const uint64_t now_ns = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        const int off_queue = __atomic_load_n(&g_residency_sets_off_queue, __ATOMIC_ACQUIRE);
        const int waiting_or_inflight =
            __atomic_load_n(&g_engine_gpu_waiting, __ATOMIC_ACQUIRE) ||
            __atomic_load_n(&g_pending_cbs_inflight, __ATOMIC_ACQUIRE)
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
            || __atomic_load_n(&g_m4_has_pending_atomic, __ATOMIC_ACQUIRE)
#endif
            ;
        const uint64_t last_ns = __atomic_load_n(&g_last_engine_batch_ns, __ATOMIC_ACQUIRE);
        const uint64_t idle_ns = (last_ns > 0u && now_ns >= last_ns) ? (now_ns - last_ns) : 0u;
        const int engine_active = waiting_or_inflight || (last_ns > 0u && idle_ns < period_ns);
        int m4_busy = 0;
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (!off_queue && engine_active && __atomic_load_n(&g_m4_in_use, __ATOMIC_ACQUIRE)) {
            m4_busy = 1;
        }
#endif
        if (ds4_gpu_residency_should_renew(off_queue, period_ms, renew_ms, now_ns,
                                           last_renew_ns, engine_active, idle_ns, keep_warm_ns)) {
            int renewed = 0;
            @autoreleasepool {
                renewed = ds4_gpu_residency_sets_request_again_mode(m4_busy);
            }
            last_renew_ns = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
            if (off_queue) {
                if (!off_queue_said) {
                    off_queue_said = 1;
                    fprintf(stderr, "ds4: Metal residency sets: requested again every %llu ms by the queue's "
                                    "keep-warm tick\n", (unsigned long long)period_ms);
                }
            } else if (renewed && !solo_renew_said) {
                solo_renew_said = 1;
                fprintf(stderr, "ds4: Metal residency sets: renewed every %llu ms by the queue's "
                                "keep-warm tick\n", (unsigned long long)renew_ms);
            }
        } else if (m4_busy) {
            ds4_gpu_activity_assertion_maybe_expire();
        }
        if (waiting_or_inflight) continue;
        if (last_ns > 0u && now_ns >= last_ns) {
            if (idle_ns < period_ns) continue;
            if (keep_warm_ns > 0u && idle_ns > keep_warm_ns) {
                @autoreleasepool {
                    ds4_gpu_session_residency_commit();
                }
                continue;
            }
        }
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (!off_queue && __atomic_load_n(&g_m4_in_use, __ATOMIC_ACQUIRE)) {
            @autoreleasepool {
                ds4_gpu_session_residency_commit();
            }
            continue;
        }
#endif
        if (last_keepwarm_ns > 0u && now_ns >= last_keepwarm_ns &&
            (now_ns - last_keepwarm_ns) < period_ns) {
            continue;
        }
        @autoreleasepool {
            id<MTLCommandBuffer> cb = nil;
            pthread_mutex_lock(&g_session_residency_mu);
            ds4_gpu_session_residency_commit_locked();
            cb = [g_queue commandBuffer];
            if (cb) {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                if (enc) {
                    [enc setComputePipelineState:pipeline];
                    [enc setBuffer:scratch offset:0 atIndex:0];
                    [enc setBytes:&iters length:sizeof(iters) atIndex:1];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding];
                    [cb commit];
                    __atomic_fetch_add(&g_queue_keepwarm_commits, 1u, __ATOMIC_RELEASE);
                } else {
                    cb = nil;
                }
            }
            pthread_mutex_unlock(&g_session_residency_mu);
            if (!cb) continue;
            ds4_gpu_note_commit(cb, "queue keep-warm");
            [cb waitUntilCompleted];
            last_keepwarm_ns = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        }
    }
    return NULL;
}

static void ds4_gpu_queue_keepalive_start(void) {
    if (g_queue_keepalive_running) return;
    if (getenv("DS4_METAL_DISABLE_QUEUE_KEEPALIVE")) return;
    __atomic_store_n(&g_queue_keepalive_stop, 0, __ATOMIC_RELEASE);
    if (pthread_create(&g_queue_keepalive_thread, NULL, ds4_gpu_queue_keepalive_thread, NULL) == 0)
        g_queue_keepalive_running = 1;
}

static id<MTLCommandQueue> g_pl_keepalive_queue;
static id<MTLBuffer> g_pl_keepalive_buffer;
static pthread_t g_pl_keepalive_thread;
static volatile int g_pl_keepalive_running;
static volatile int g_pl_keepalive_stop;
static volatile int g_pl_keepalive_waiting;
static uint64_t g_pl_keepalive_wait_ns;
static id<MTLBuffer> g_pl_keepalive_stop_buffer;
static uint32_t *g_pl_keepalive_stop_word;
void ds4_gpu_pipeline_keepalive_idle(int idle) {
    if (!g_pl_keepalive_stop_word) return;
    if (idle) {
        if (!__atomic_load_n(&g_pl_keepalive_waiting, __ATOMIC_SEQ_CST))
            __atomic_store_n(&g_pl_keepalive_wait_ns, clock_gettime_nsec_np(CLOCK_UPTIME_RAW), __ATOMIC_SEQ_CST);
        __atomic_store_n(&g_pl_keepalive_waiting, 1, __ATOMIC_SEQ_CST);
    } else {
        __atomic_store_n(&g_pl_keepalive_waiting, 0, __ATOMIC_SEQ_CST);
        __atomic_store_n(g_pl_keepalive_stop_word, 1u, __ATOMIC_SEQ_CST);
    }
}
static void ds4_gpu_pipeline_keepalive_idle_loop(void) {
    uint32_t iters = 30000u;
    const char *env = getenv("DS4_PIPELINE_KEEPALIVE_ITERS");
    if (env && atoi(env) > 0) iters = (uint32_t)atoi(env);
    dispatch_semaphore_t slots = dispatch_semaphore_create(1);
    while (!g_pl_keepalive_stop) {
        if (!__atomic_load_n(&g_pl_keepalive_waiting, __ATOMIC_SEQ_CST)) {
            usleep(50);
            continue;
        }
        const uint64_t left_ns = ds4_gpu_tp_keepalive_idle_left_ns(&g_pl_keepalive_wait_ns);
        if (left_ns == 0) {
            if (!__atomic_load_n(g_pl_keepalive_stop_word, __ATOMIC_SEQ_CST))
                __atomic_store_n(g_pl_keepalive_stop_word, 1u, __ATOMIC_SEQ_CST);
            usleep(50);
            continue;
        }
        __atomic_store_n(g_pl_keepalive_stop_word, 0u, __ATOMIC_SEQ_CST);
        if (!__atomic_load_n(&g_pl_keepalive_waiting, __ATOMIC_SEQ_CST)) {
            __atomic_store_n(g_pl_keepalive_stop_word, 1u, __ATOMIC_SEQ_CST);
            continue;
        }
        const uint64_t slot_ns = left_ns < 20 * NSEC_PER_MSEC ? left_ns : 20 * NSEC_PER_MSEC;
        if (dispatch_semaphore_wait(slots, dispatch_time(DISPATCH_TIME_NOW, (int64_t)slot_ns)) != 0) continue;
        @autoreleasepool {
            id<MTLCommandBuffer> cb = nil;
            pthread_mutex_lock(&g_session_residency_mu);
            ds4_gpu_session_residency_commit_locked();
            cb = [g_queue commandBuffer];
            if (cb) {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                if (enc) {
                    [enc setComputePipelineState:g_tp_coherent_keepalive];
                    [enc setBuffer:g_pl_keepalive_stop_buffer offset:0 atIndex:0];
                    [enc setBuffer:g_pl_keepalive_buffer offset:0 atIndex:1];
                    [enc setBytes:&iters length:sizeof(iters) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding];
                    [cb addCompletedHandler:^(id<MTLCommandBuffer> done) { (void)done; dispatch_semaphore_signal(slots); }];
                    [cb commit];
                } else {
                    cb = nil;
                }
            }
            pthread_mutex_unlock(&g_session_residency_mu);
            if (!cb) {
                dispatch_semaphore_signal(slots);
                continue;
            }
            ds4_gpu_note_commit(cb, "pipeline keep-alive");
        }
    }
    if (g_pl_keepalive_stop_word) __atomic_store_n(g_pl_keepalive_stop_word, 1u, __ATOMIC_SEQ_CST);
    dispatch_semaphore_wait(slots, DISPATCH_TIME_FOREVER);
    dispatch_semaphore_signal(slots);
}

static void *ds4_gpu_pipeline_keepalive_thread(void *arg) {
    (void)arg;
    uint32_t iters = 1200000;
    const char *env = getenv("DS4_TP_KEEPALIVE_ITERS");
    if (env) iters = (uint32_t)atoi(env);
    if (g_pl_keepalive_stop_word) {
        ds4_gpu_pipeline_keepalive_idle_loop();
        return NULL;
    }
    id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_core_tp_keepalive");
    if (!pipeline) return NULL;
    while (!g_pl_keepalive_stop) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [g_pl_keepalive_queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pipeline];
            [enc setBuffer:g_pl_keepalive_buffer offset:0 atIndex:0];
            [enc setBytes:&iters length:sizeof(iters) atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            ds4_gpu_note_commit(cb, "pipeline keep-alive cadence");
            [cb waitUntilCompleted];
            if (cb.GPUStartTime > 0 && cb.GPUEndTime > cb.GPUStartTime) {
                static double last_end;
                const double span_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
                const double gap_ms = last_end > 0 ? (cb.GPUStartTime - last_end) * 1e3 : 0.0;
                last_end = cb.GPUEndTime;
                if (span_ms > 200.0 || gap_ms > 200.0)
                    fprintf(stderr, "ds4: pipeline keep-alive anomaly: gpu span %.1f ms, gap since previous %.1f ms\n",
                            span_ms, gap_ms);
            }
        }
    }
    return NULL;
}

void ds4_gpu_pipeline_keepalive_start(void) {
    if (g_pl_keepalive_running) return;
    const char *want = getenv("DS4_PIPELINE_KEEPALIVE");
    if ((want && strcmp(want, "0") == 0) || getenv("DS4_TP_NO_KEEPALIVE")) return;
    if (!g_device && !ds4_gpu_init()) return;
    g_pl_keepalive_stop = 0;
    g_pl_keepalive_queue = [g_device newCommandQueue];
    ds4_gpu_configure_queue_priority(g_pl_keepalive_queue, 0);
    g_pl_keepalive_buffer = [g_device newBufferWithLength:256u * sizeof(float) options:MTLResourceStorageModeShared];
    if (!g_pl_keepalive_queue || !g_pl_keepalive_buffer) {
        g_pl_keepalive_queue = nil;
        g_pl_keepalive_buffer = nil;
        return;
    }
    memset(g_pl_keepalive_buffer.contents, 0, 256u * sizeof(float));
    const char *idle_env = getenv("DS4_PIPELINE_KEEPALIVE_IDLE");
    if (!(idle_env && strcmp(idle_env, "0") == 0) && ds4_gpu_tp_coherent_setup() && g_tp_coherent_keepalive) {
        g_pl_keepalive_stop_buffer = [g_device newBufferWithLength:64 options:MTLResourceStorageModeShared];
        g_pl_keepalive_stop_word = g_pl_keepalive_stop_buffer ? (uint32_t *)[g_pl_keepalive_stop_buffer contents] : NULL;
        if (g_pl_keepalive_stop_word) __atomic_store_n(g_pl_keepalive_stop_word, 1u, __ATOMIC_SEQ_CST);
    }
    if (pthread_create(&g_pl_keepalive_thread, NULL, ds4_gpu_pipeline_keepalive_thread, NULL) == 0) {
        g_pl_keepalive_running = 1;
        const uint64_t idle_ms = ds4_gpu_tp_keepalive_idle_bound_ns() / 1000000ull;
        if (g_pl_keepalive_stop_word && idle_ms)
            fprintf(stderr, "ds4: pipeline keep-alive: on, while this stage waits, for at most %llu ms of a wait\n",
                    (unsigned long long)idle_ms);
        else
            fprintf(stderr, "ds4: pipeline keep-alive: on%s\n", g_pl_keepalive_stop_word ? ", while this stage waits" : "");
    } else {
        g_pl_keepalive_queue = nil;
        g_pl_keepalive_buffer = nil;
    }
}

void ds4_gpu_pipeline_keepalive_stop(void) {
    if (!g_pl_keepalive_running) return;
    g_pl_keepalive_stop = 1;
    if (g_pl_keepalive_stop_word) __atomic_store_n(g_pl_keepalive_stop_word, 1u, __ATOMIC_SEQ_CST);
    pthread_join(g_pl_keepalive_thread, NULL);
    g_pl_keepalive_stop_word = NULL;
    g_pl_keepalive_stop_buffer = nil;
    __atomic_store_n(&g_pl_keepalive_waiting, 0, __ATOMIC_SEQ_CST);
    __atomic_store_n(&g_pl_keepalive_wait_ns, 0u, __ATOMIC_SEQ_CST);
    g_pl_keepalive_running = 0;
    g_pl_keepalive_queue = nil;
    g_pl_keepalive_buffer = nil;
}

static ds4_gpu_tensor *g_tp_slot_mask_buf;

static ds4_gpu_tensor *g_tp_slot_mask_view[DS4_TP_SLOT_MASK_COPIES];

static uint32_t g_tp_slot_mask_next;

static const ds4_gpu_tensor *ds4_gpu_tp_slot_mask(const ds4_gpu_tensor *selected, uint32_t n_tokens,
                                                  uint32_t n_used, uint32_t layer_index) {
    if (!ds4_gpu_tp_slots_on() || g_tp_expert_phase_prefill || !selected) return selected;
    if (g_tp_slot_mask_buf && ds4_gpu_tensor_buffer(selected) == ds4_gpu_tensor_buffer(g_tp_slot_mask_buf))
        return selected;
    if (n_tokens == 0u || n_tokens > DS4_TP_SLOT_MASK_ROWS || n_used == 0u ||
        n_used > DS4_TP_SLOT_MASK_SLOTS || g_batch_encoder_concurrent) {
        fprintf(stderr, "ds4: experts by slot: a pass of %u rows of %u slots%s is not masked\n",
                n_tokens, n_used, g_batch_encoder_concurrent ? " in a concurrent encoder" : "");
        return NULL;
    }
    (void)layer_index;
    const uint64_t slice = (uint64_t)DS4_TP_SLOT_MASK_ROWS * DS4_TP_SLOT_MASK_SLOTS * sizeof(int32_t);
    if (!g_tp_slot_mask_buf) {
        g_tp_slot_mask_buf = ds4_gpu_tensor_alloc(slice * DS4_TP_SLOT_MASK_COPIES);
        if (!g_tp_slot_mask_buf) return NULL;
    }
    const uint32_t ci = g_tp_slot_mask_next;
    g_tp_slot_mask_next = (g_tp_slot_mask_next + 1u) % DS4_TP_SLOT_MASK_COPIES;
    if (!g_tp_slot_mask_view[ci]) {
        g_tp_slot_mask_view[ci] = ds4_gpu_tensor_view(g_tp_slot_mask_buf, (uint64_t)ci * slice, slice);
        if (!g_tp_slot_mask_view[ci]) return NULL;
    }
    ds4_gpu_tensor *dst = g_tp_slot_mask_view[ci];
    id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_tp_slot_mask");
    id<MTLBuffer> srcbuf = ds4_gpu_tensor_buffer(selected);
    id<MTLBuffer> dstbuf = ds4_gpu_tensor_buffer(dst);
    if (!pipeline || !srcbuf || !dstbuf ||
        ds4_gpu_tensor_bytes(selected) < (uint64_t)n_tokens * n_used * sizeof(int32_t)) return NULL;
    uint32_t first = 0;
    for (int32_t r = 0; r < g_tp_split_rank; r++) first += g_tp_expert_slots[r];
    const struct { uint32_t n, n_used, first, count; } args =
        { n_tokens * n_used, n_used, first, g_tp_expert_slots[g_tp_split_rank] };
    int owned = 0;
    id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
    if (!cb) return NULL;
    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:srcbuf offset:ds4_gpu_tensor_offset(selected) atIndex:1];
    [enc setBuffer:dstbuf offset:ds4_gpu_tensor_offset(dst) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((args.n + 63u) / 64u, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    if (!ds4_gpu_finish_command_buffer(cb, owned, "tp slot mask")) return NULL;
    return dst;
}

const ds4_gpu_tensor *ds4_gpu_tp_slot_masked_ids(const ds4_gpu_tensor *selected, uint32_t n_tokens,
                                                 uint32_t n_used) {
    return ds4_gpu_tp_slot_mask(selected, n_tokens, n_used, 0u);
}

uint32_t ds4_gpu_test_tp_checksum_u32(const uint32_t *data, uint32_t w0, uint32_t w1) {
    return ds4_gpu_tp_checksum_u32(data, w0, w1);
}

void ds4_gpu_test_tp_batch_coherent_stats(uint64_t *coherent_gates, uint64_t *prefetches) {
    if (coherent_gates) *coherent_gates = g_tp_stat_batch_coherent_gates;
    if (prefetches) *prefetches = g_tp_stat_batch_prefetch_count;
}

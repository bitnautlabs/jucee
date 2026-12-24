#include "ds4_core_moe_exact.h"

static int ds4_gpu_encode_mul_mv_id(
        id<MTLCommandBuffer>        cb,
        id<MTLComputePipelineState> pipeline,
        const ds4_gpu_mul_mv_id_args *args,
        id<MTLBuffer>               src0,
        NSUInteger                  src0_off,
        id<MTLBuffer>               src1,
        NSUInteger                  src1_off,
        id<MTLBuffer>               dst,
        NSUInteger                  dst_off,
        id<MTLBuffer>               ids,
        NSUInteger                  ids_off,
        NSUInteger                  threadgroup_bytes,
        NSUInteger                  nsg,
        bool                        rows_per_group_is_nr0) {
    if (!cb || !pipeline || !args || !src0 || !src1 || !dst || !ids ||
        args->ne00 <= 0 || args->ne01 <= 0 || args->nei0 <= 0 || args->nei1 <= 0) {
        return 0;
    }

    const NSUInteger nr0 = (NSUInteger)args->nr0;
    const NSUInteger rows_per_group = rows_per_group_is_nr0 ? nr0 : nr0 * nsg;
    const NSUInteger row_groups = ((NSUInteger)args->ne01 + rows_per_group - 1u) / rows_per_group;
    const NSUInteger pairs = (NSUInteger)args->nei0 * (NSUInteger)args->nei1;

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:pipeline];
    [enc setBytes:args length:sizeof(*args) atIndex:0];
    [enc setBuffer:src0 offset:src0_off atIndex:1];
    [enc setBuffer:src1 offset:src1_off atIndex:2];
    [enc setBuffer:dst  offset:dst_off  atIndex:3];
    [enc setBuffer:ids  offset:ids_off  atIndex:4];
    if (threadgroup_bytes != 0) {
        [enc setThreadgroupMemoryLength:threadgroup_bytes atIndex:0];
    }
    [enc dispatchThreadgroups:MTLSizeMake(row_groups, 1, pairs)
         threadsPerThreadgroup:MTLSizeMake(32, nsg, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return 1;
}

static int ds4_gpu_encode_mul_mm_id_map(
        id<MTLCommandBuffer>        cb,
        id<MTLComputePipelineState> map_pipeline,
        const ds4_gpu_mul_mm_id_map_args *map_args,
        const ds4_gpu_mul_mm_id_args *mm_args,
        id<MTLBuffer>               ids,
        NSUInteger                  ids_off) {
    if (!cb || !map_pipeline || !map_args || !mm_args || !ids ||
        mm_args->ne20 <= 0 || mm_args->ne21 <= 0 || mm_args->ne02 <= 0) {
        return 0;
    }

    const NSUInteger tpe_bytes = (NSUInteger)mm_args->ne02 * sizeof(int32_t);
    const NSUInteger hids_bytes =
        (NSUInteger)mm_args->ne02 * (NSUInteger)mm_args->ne21 * sizeof(int32_t);
    if (tpe_bytes > NSUIntegerMax - hids_bytes) return 0;
    const NSUInteger work_offset = (tpe_bytes + hids_bytes + 7u) & ~7u;
    const uint64_t pair_rows =
        (uint64_t)(uint32_t)mm_args->ne20 * (uint32_t)mm_args->ne21;
    const uint64_t work_cap =
        (pair_rows + 31u * (uint32_t)mm_args->ne02 + 31u) / 32u;
    const NSUInteger work_item_bytes = 2u * sizeof(uint32_t);
    if (work_cap > (NSUIntegerMax - 8u) / work_item_bytes ||
        work_offset > NSUIntegerMax - 8u -
                          (NSUInteger)work_cap * work_item_bytes) {
        return 0;
    }
    const NSUInteger total_bytes =
        work_offset + 8u + (NSUInteger)work_cap * work_item_bytes;
    if (!ds4_gpu_ensure_scratch_buffer(&g_moe_id_map_buffer,
                                         &g_moe_id_map_bytes,
                                         total_bytes,
                                         "ds4_moe_id_map")) {
        return 0;
    }

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:map_pipeline];
    [enc setBytes:map_args length:sizeof(*map_args) atIndex:0];
    [enc setBuffer:ids offset:ids_off atIndex:1];
    [enc setBuffer:g_moe_id_map_buffer offset:0 atIndex:2];
    [enc setBuffer:g_moe_id_map_buffer offset:tpe_bytes atIndex:3];
    [enc setBuffer:g_moe_id_map_buffer offset:work_offset atIndex:4];
    [enc setThreadgroupMemoryLength:(NSUInteger)mm_args->ne02 * (NSUInteger)mm_args->ne20 * sizeof(uint16_t) atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
         threadsPerThreadgroup:MTLSizeMake((NSUInteger)mm_args->ne02, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return 1;
}

static int ds4_gpu_encode_mul_mm_id_mapped_tile_resources(
        id<MTLCommandBuffer>        cb,
        id<MTLComputePipelineState> mm_pipeline,
        const ds4_gpu_mul_mm_id_args *mm_args,
        id<MTLBuffer>               src0,
        NSUInteger                  src0_off,
        id<MTLBuffer>               src1,
        NSUInteger                  src1_off,
        id<MTLBuffer>               dst,
        NSUInteger                  dst_off,
        NSUInteger                  threadgroup_bytes,
        ds4_gpu_stream_expert_cache_entry * const *resources,
        uint32_t                    resource_count,
        uint32_t                    resource_kind,
        id<MTLBuffer>               overflow_resource,
        uint32_t                    tile_rows) {
    if (!cb || !mm_pipeline || !mm_args || !src0 || !src1 || !dst ||
        !g_moe_id_map_buffer ||
        mm_args->ne00 <= 0 || mm_args->ne0 <= 0 ||
        mm_args->ne20 <= 0 || mm_args->ne21 <= 0 || mm_args->ne02 <= 0 ||
        (tile_rows != 32u && tile_rows != 64u)) {
        return 0;
    }
    const bool use_resource_hints =
        getenv("DS4_METAL_MOE_MM_ID_USE_RESOURCES") != NULL &&
        getenv("DS4_METAL_DISABLE_MOE_MM_ID_USE_RESOURCES") == NULL;

    const NSUInteger tpe_bytes = (NSUInteger)mm_args->ne02 * sizeof(int32_t);
    const NSUInteger hids_bytes = (NSUInteger)mm_args->ne02 * (NSUInteger)mm_args->ne21 * sizeof(int32_t);
    if (tpe_bytes > NSUIntegerMax - hids_bytes) {
        return 0;
    }
    const NSUInteger work_offset = (tpe_bytes + hids_bytes + 7u) & ~7u;
    const uint64_t pair_rows =
        (uint64_t)(uint32_t)mm_args->ne20 * (uint32_t)mm_args->ne21;
    const uint64_t work_cap =
        (pair_rows + 31u * (uint32_t)mm_args->ne02 + 31u) / 32u;
    const NSUInteger work_item_bytes = 2u * sizeof(uint32_t);
    if (work_cap > NSUIntegerMax ||
        work_offset > NSUIntegerMax - 8u ||
        (NSUInteger)work_cap >
            (NSUIntegerMax - work_offset - 8u) / work_item_bytes ||
        g_moe_id_map_bytes <
            work_offset + 8u + (NSUInteger)work_cap * work_item_bytes) {
        return 0;
    }

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:mm_pipeline];
    [enc setBytes:mm_args length:sizeof(*mm_args) atIndex:0];
    [enc setBuffer:src0 offset:src0_off atIndex:1];
    [enc setBuffer:src1 offset:src1_off atIndex:2];
    [enc setBuffer:g_moe_id_map_buffer offset:0 atIndex:3];
    [enc setBuffer:g_moe_id_map_buffer offset:tpe_bytes atIndex:4];
    [enc setBuffer:dst offset:dst_off atIndex:5];
    [enc setBuffer:g_moe_id_map_buffer offset:work_offset atIndex:6];
    for (uint32_t i = 0; resources && i < resource_count; i++) {
        ds4_gpu_stream_expert_cache_entry *entry = resources[i];
        id<MTLBuffer> b = resource_kind == 0 ? entry->gate_buffer :
                          resource_kind == 1 ? entry->up_buffer : entry->down_buffer;
        [enc useResource:b usage:MTLResourceUsageRead];
    }
    if (overflow_resource) [enc useResource:overflow_resource usage:MTLResourceUsageRead];
    if (use_resource_hints) {
        [enc useResource:src0 usage:MTLResourceUsageRead];
    }
    [enc setThreadgroupMemoryLength:threadgroup_bytes atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)work_cap,
                                          ((NSUInteger)mm_args->ne0 + tile_rows - 1u) / tile_rows,
                                          1)
         threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return 1;
}

static int ds4_gpu_encode_mul_mm_id_addr_mapped_tile(
        id<MTLCommandBuffer>        cb,
        id<MTLComputePipelineState> mm_pipeline,
        const ds4_gpu_mul_mm_id_args *mm_args,
        id<MTLBuffer>               src0_addrs,
        id<MTLBuffer>               src1,
        NSUInteger                  src1_off,
        id<MTLBuffer>               dst,
        NSUInteger                  dst_off,
        NSUInteger                  threadgroup_bytes,
        ds4_gpu_stream_expert_cache_entry * const *resources,
        uint32_t                    resource_count,
        uint32_t                    resource_kind,
        id<MTLBuffer>               overflow_resource) {
    if (!cb || !mm_pipeline || !mm_args || !src0_addrs || !src1 || !dst ||
        !g_moe_id_map_buffer ||
        mm_args->ne00 <= 0 || mm_args->ne0 <= 0 ||
        mm_args->ne20 <= 0 || mm_args->ne21 <= 0 || mm_args->ne02 <= 0) {
        return 0;
    }

    const NSUInteger tile_n = 32u;
    const NSUInteger tpe_bytes = (NSUInteger)mm_args->ne02 * sizeof(int32_t);
    const NSUInteger hids_bytes =
        (NSUInteger)mm_args->ne02 * (NSUInteger)mm_args->ne21 * sizeof(int32_t);
    if (tpe_bytes > NSUIntegerMax - hids_bytes ||
        g_moe_id_map_bytes < tpe_bytes + hids_bytes) {
        return 0;
    }

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:mm_pipeline];
    [enc setBytes:mm_args length:sizeof(*mm_args) atIndex:0];
    [enc setBuffer:src0_addrs offset:0 atIndex:1];
    [enc setBuffer:src1 offset:src1_off atIndex:2];
    [enc setBuffer:g_moe_id_map_buffer offset:0 atIndex:3];
    [enc setBuffer:g_moe_id_map_buffer offset:tpe_bytes atIndex:4];
    [enc setBuffer:dst offset:dst_off atIndex:5];
    [enc useResource:src0_addrs usage:MTLResourceUsageRead];
    for (uint32_t i = 0; resources && i < resource_count; i++) {
        ds4_gpu_stream_expert_cache_entry *entry = resources[i];
        if (!entry) continue;
        id<MTLBuffer> b =
            resource_kind == 0 ? entry->gate_buffer :
            resource_kind == 1 ? entry->up_buffer :
                                 entry->down_buffer;
        if (b) [enc useResource:b usage:MTLResourceUsageRead];
    }
    if (overflow_resource) {
        [enc useResource:overflow_resource usage:MTLResourceUsageRead];
    }
    [enc setThreadgroupMemoryLength:threadgroup_bytes atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)mm_args->ne21 + tile_n - 1u) / tile_n,
                                          ((NSUInteger)mm_args->ne0 + 63u) / 64u,
                                          (NSUInteger)mm_args->ne02)
         threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return 1;
}

static id<MTLComputePipelineState> ds4_gpu_new_mul_mv_tg_multiple_pipeline(
        const char *function_name,
        int16_t     nsg) {
    MTLFunctionConstantValues *constants = [[MTLFunctionConstantValues alloc] init];
    [constants setConstantValue:&nsg type:MTLDataTypeShort atIndex:600];

    NSError *error = nil;
    NSString *name = [NSString stringWithUTF8String:function_name];
    id<MTLFunction> fn = [g_library newFunctionWithName:name
                                         constantValues:constants
                                                  error:&error];
    if (!fn) {
        fprintf(stderr, "ds4: Metal %s tg-multiple function not found: %s\n",
                function_name, [[error localizedDescription] UTF8String]);
        return nil;
    }

    MTLComputePipelineDescriptor *descriptor = [[MTLComputePipelineDescriptor alloc] init];
    descriptor.label = name;
    descriptor.computeFunction = fn;
    descriptor.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;

    error = nil;
    id<MTLComputePipelineState> pipeline =
        [g_device newComputePipelineStateWithDescriptor:descriptor
                                                options:MTLPipelineOptionNone
                                             reflection:nil
                                                  error:&error];
    if (!pipeline) {
        fprintf(stderr, "ds4: Metal %s tg-multiple pipeline failed: %s\n",
                function_name, [[error localizedDescription] UTF8String]);
        return nil;
    }
    return pipeline;
}

static bool ds4_gpu_q4_table_queue_residency_requested(void) {
    return getenv("DS4_METAL_Q4_TABLE_QUEUE_RESIDENCY_SET") != NULL;
}

static bool ds4_gpu_q4_non_streaming_opt_in_enabled(void) {
    return getenv("DS4_METAL_ENABLE_Q4_SELECTED_EXPERT_VIEWS") != NULL ||
           getenv("DS4_METAL_ENABLE_PRO_Q4_SELECTED_EXPERT_VIEWS") != NULL ||
           getenv("DS4_METAL_ENABLE_Q4_EXPERT_TABLE") != NULL ||
           getenv("DS4_METAL_ENABLE_Q4_EXPERT_ADDRESS_TABLE") != NULL ||
           getenv("DS4_METAL_ENABLE_PRO_Q4_EXPERT_TABLE_AUTO") != NULL ||
           getenv("DS4_METAL_ENABLE_PRO_Q4_EXPERT_ADDRESS_AUTO") != NULL;
}

static bool ds4_gpu_q4_selected_paths_allowed(void) {
    if (g_ssd_streaming_mode) return true;
    if (g_q4_selected_paths_off) return false;
    return ds4_gpu_q4_non_streaming_opt_in_enabled();
}

static bool ds4_gpu_q4_table_queue_residency_enabled(bool auto_queue_residency) {
    return (auto_queue_residency || ds4_gpu_q4_table_queue_residency_requested()) &&
           ds4_gpu_q4_table_queue_residency_available();
}

static bool ds4_gpu_pro_q4_expert_indirect_shape_supported(
        uint32_t n_total_expert,
        uint32_t n_expert,
        uint64_t gate_tensor_bytes,
        uint64_t down_tensor_bytes) {
    const uint64_t q4_selected_min_tensor_bytes = 2ull * 1024ull * 1024ull * 1024ull;
    return n_total_expert == 384 &&
           n_expert == 6 &&
           gate_tensor_bytes >= q4_selected_min_tensor_bytes &&
           down_tensor_bytes >= q4_selected_min_tensor_bytes;
}

static bool ds4_gpu_pro_q4_expert_table_auto_enabled(
        uint32_t n_total_expert,
        uint32_t n_expert,
        uint64_t gate_tensor_bytes,
        uint64_t down_tensor_bytes) {
    return ds4_gpu_pro_q4_expert_indirect_shape_supported(n_total_expert,
                                                          n_expert,
                                                          gate_tensor_bytes,
                                                          down_tensor_bytes) &&
           ds4_gpu_pro_q4_expert_table_auto_available();
}

static bool ds4_gpu_pro_q4_expert_address_auto_enabled(
        uint32_t n_total_expert,
        uint32_t n_expert,
        uint64_t gate_tensor_bytes,
        uint64_t down_tensor_bytes) {
    return !g_ssd_streaming_mode &&
           getenv("DS4_METAL_ENABLE_PRO_Q4_EXPERT_ADDRESS_AUTO") != NULL &&
           ds4_gpu_q4_selected_paths_allowed() &&
           ds4_gpu_pro_q4_expert_indirect_shape_supported(n_total_expert,
                                                          n_expert,
                                                          gate_tensor_bytes,
                                                          down_tensor_bytes) &&
           g_moe_mul_mv_addr_q4_k_pair_swiglu_pipeline != nil &&
           g_moe_mul_mv_addr_q4_k_sum6_pipeline != nil &&
           getenv("DS4_METAL_DISABLE_PRO_Q4_EXPERT_TABLE_AUTO") == NULL &&
           getenv("DS4_METAL_DISABLE_PRO_Q4_EXPERT_ADDRESS_AUTO") == NULL &&
           getenv("DS4_METAL_DISABLE_Q4_EXPERT_ADDRESS_TABLE") == NULL &&
           ds4_gpu_q4_table_queue_residency_available();
}

static void ds4_gpu_q4_residency_add_table(id residency_set,
                                           DS4MetalQ4ExpertTable *table) {
#if TARGET_OS_OSX
    if (!residency_set || !table) return;
    if (@available(macOS 15.0, *)) {
        if (table.argumentBuffer) {
            [residency_set addAllocation:table.argumentBuffer];
        }
        if (table.addressBuffer) {
            [residency_set addAllocation:table.addressBuffer];
        }
        for (id<MTLBuffer> buffer in table.expertBuffers) {
            [residency_set addAllocation:buffer];
        }
    }
#else
    (void)residency_set;
    (void)table;
#endif
}

static id ds4_gpu_q4_expert_layer_residency_set(DS4MetalQ4ExpertTable *gate_table,
                                                DS4MetalQ4ExpertTable *up_table,
                                                DS4MetalQ4ExpertTable *down_table,
                                                bool auto_queue_residency) {
    const bool queue_residency =
        ds4_gpu_q4_table_queue_residency_enabled(auto_queue_residency);
    if (!gate_table || !up_table || !down_table ||
        !g_device || !g_q4_expert_layer_residency_cache ||
        (getenv("DS4_METAL_Q4_TABLE_RESIDENCY_SET") == NULL &&
         !queue_residency)) {
        return nil;
    }
#if TARGET_OS_OSX
    if (@available(macOS 15.0, *)) {
        NSString *key = [NSString stringWithFormat:@"%p:%p:%p",
                         gate_table, up_table, down_table];
        DS4MetalQ4LayerResidency *cached =
            [g_q4_expert_layer_residency_cache objectForKey:key];
        if (cached) return cached.residencySet;

        const NSUInteger capacity =
            [gate_table.expertBuffers count] +
            [up_table.expertBuffers count] +
            [down_table.expertBuffers count] + 3u;
        MTLResidencySetDescriptor *desc = [[MTLResidencySetDescriptor alloc] init];
        desc.label = @"ds4_q4_expert_layer";
        desc.initialCapacity = capacity;
        NSError *error = nil;
        id residency_set = [g_device newResidencySetWithDescriptor:desc error:&error];
        if (!residency_set) {
            fprintf(stderr,
                    "ds4: Metal Q4 expert layer residency set creation failed: %s\n",
                    [[error localizedDescription] UTF8String]);
            return nil;
        }

        ds4_gpu_q4_residency_add_table(residency_set, gate_table);
        ds4_gpu_q4_residency_add_table(residency_set, up_table);
        ds4_gpu_q4_residency_add_table(residency_set, down_table);
        [residency_set commit];
        [residency_set requestResidency];

        DS4MetalQ4LayerResidency *entry = [DS4MetalQ4LayerResidency new];
        entry.residencySet = residency_set;
        if (queue_residency) {
            [g_queue addResidencySet:residency_set];
            entry.addedToQueue = YES;
        }
        [g_q4_expert_layer_residency_cache setObject:entry forKey:key];
        return residency_set;
    }
#endif
    return nil;
}

int ds4_gpu_preload_q4_expert_tables(const void *model_map, uint64_t model_size,
                                     uint64_t gate_offset, uint64_t up_offset, uint64_t down_offset,
                                     uint64_t gate_expert_bytes, uint64_t down_expert_bytes,
                                     uint32_t n_total_expert) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!model_map || model_size == 0 || gate_expert_bytes == 0 ||
        down_expert_bytes == 0 || n_total_expert == 0) {
        return 0;
    }
    if ((uint64_t)n_total_expert > UINT64_MAX / gate_expert_bytes ||
        (uint64_t)n_total_expert > UINT64_MAX / down_expert_bytes) {
        fprintf(stderr, "ds4: Metal Q4 expert table preload byte size overflow\n");
        return 0;
    }

    const uint64_t gate_tensor_bytes = (uint64_t)n_total_expert * gate_expert_bytes;
    const uint64_t down_tensor_bytes = (uint64_t)n_total_expert * down_expert_bytes;
    const bool address_auto =
        ds4_gpu_pro_q4_expert_address_auto_enabled(n_total_expert,
                                                   6,
                                                   gate_tensor_bytes,
                                                   down_tensor_bytes);
    const bool table_auto =
        ds4_gpu_pro_q4_expert_table_auto_enabled(n_total_expert,
                                                 6,
                                                 gate_tensor_bytes,
                                                 down_tensor_bytes);
    if (!address_auto && !table_auto) {
        return 1;
    }

    if (address_auto) {
        @autoreleasepool {
            DS4MetalQ4ExpertTable *gate_table =
                ds4_gpu_q4_expert_address_table(model_map,
                                                model_size,
                                                gate_offset,
                                                gate_expert_bytes,
                                                n_total_expert);
            DS4MetalQ4ExpertTable *up_table =
                ds4_gpu_q4_expert_address_table(model_map,
                                                model_size,
                                                up_offset,
                                                gate_expert_bytes,
                                                n_total_expert);
            DS4MetalQ4ExpertTable *down_table =
                ds4_gpu_q4_expert_address_table(model_map,
                                                model_size,
                                                down_offset,
                                                down_expert_bytes,
                                                n_total_expert);
            if (!gate_table || !up_table || !down_table) {
                return 0;
            }
            id residency = ds4_gpu_q4_expert_layer_residency_set(gate_table,
                                                                 up_table,
                                                                 down_table,
                                                                 true);
            if (!residency) {
                fprintf(stderr, "ds4: Metal Q4 expert address table preload failed to create queue residency set\n");
                return 0;
            }
        }
        return 1;
    }

    if (!g_moe_table_q4_pair_gate_encoder || !g_moe_table_q4_pair_up_encoder ||
        !g_moe_table_q4_sum_down_encoder) {
        fprintf(stderr, "ds4: Metal Q4 expert table preload missing argument encoders\n");
        return 0;
    }

    @autoreleasepool {
        DS4MetalQ4ExpertTable *gate_table =
            ds4_gpu_q4_expert_table(model_map,
                                    model_size,
                                    gate_offset,
                                    gate_expert_bytes,
                                    n_total_expert,
                                    g_moe_table_q4_pair_gate_encoder);
        DS4MetalQ4ExpertTable *up_table =
            ds4_gpu_q4_expert_table(model_map,
                                    model_size,
                                    up_offset,
                                    gate_expert_bytes,
                                    n_total_expert,
                                    g_moe_table_q4_pair_up_encoder);
        DS4MetalQ4ExpertTable *down_table =
            ds4_gpu_q4_expert_table(model_map,
                                    model_size,
                                    down_offset,
                                    down_expert_bytes,
                                    n_total_expert,
                                    g_moe_table_q4_sum_down_encoder);
        if (!gate_table || !up_table || !down_table) {
            return 0;
        }
        id residency = ds4_gpu_q4_expert_layer_residency_set(gate_table,
                                                             up_table,
                                                             down_table,
                                                             true);
        if (!residency) {
            fprintf(stderr, "ds4: Metal Q4 expert table preload failed to create queue residency set\n");
            return 0;
        }
    }
    return 1;
}

static int g_moe_selected_trace_record_initialized;

static FILE *g_moe_selected_trace_record_fp;

static uint64_t g_moe_selected_trace_record_count;

static int g_moe_selected_trace_replay_initialized;

static int32_t *g_moe_selected_trace_replay_ids;

static uint64_t g_moe_selected_trace_replay_count;

static uint64_t g_moe_selected_trace_replay_pos;

static void ds4_gpu_moe_selected_trace_record_close(void) {
    if (g_moe_selected_trace_record_fp) {
        const char *path = getenv("DS4_MOE_RECORD_SELECTED_IDS");
        fclose(g_moe_selected_trace_record_fp);
        g_moe_selected_trace_record_fp = NULL;
        fprintf(stderr,
                "ds4: recorded %" PRIu64 " routed-MoE selected-id entries to %s\n",
                g_moe_selected_trace_record_count,
                path && path[0] ? path : "(unknown)");
    }
}

static int ds4_gpu_moe_selected_trace_record(
        const int32_t selected_ids[6],
        uint32_t      n_selected) {
    const char *path = getenv("DS4_MOE_RECORD_SELECTED_IDS");
    if (!path || !path[0]) return 1;
    if (n_selected != 6) {
        fprintf(stderr, "ds4: selected-id recording expects exactly 6 selected experts\n");
        return 0;
    }

    if (!g_moe_selected_trace_record_initialized) {
        g_moe_selected_trace_record_initialized = 1;
        g_moe_selected_trace_record_fp = fopen(path, "wb");
        if (!g_moe_selected_trace_record_fp) {
            fprintf(stderr, "ds4: failed to open selected-id record file %s\n", path);
            return 0;
        }
        setvbuf(g_moe_selected_trace_record_fp, NULL, _IOFBF, 1u << 20);
        atexit(ds4_gpu_moe_selected_trace_record_close);
    }

    if (fwrite(selected_ids, sizeof(selected_ids[0]), n_selected, g_moe_selected_trace_record_fp) != n_selected) {
        fprintf(stderr, "ds4: failed to write selected-id record file %s\n", path);
        return 0;
    }
    if (fflush(g_moe_selected_trace_record_fp) != 0) {
        fprintf(stderr, "ds4: failed to flush selected-id record file %s\n", path);
        return 0;
    }
    g_moe_selected_trace_record_count++;
    return 1;
}

static int ds4_gpu_moe_selected_trace_replay(
        int32_t  selected_ids[6],
        uint32_t n_selected) {
    const char *path = getenv("DS4_MOE_REPLAY_SELECTED_IDS");
    if (!path || !path[0]) return 0;
    if (n_selected != 6) {
        fprintf(stderr, "ds4: selected-id replay expects exactly 6 selected experts\n");
        return -1;
    }

    if (!g_moe_selected_trace_replay_initialized) {
        g_moe_selected_trace_replay_initialized = 1;
        FILE *fp = fopen(path, "rb");
        if (!fp) {
            fprintf(stderr, "ds4: failed to open selected-id replay file %s\n", path);
            return -1;
        }
        if (fseeko(fp, 0, SEEK_END) != 0) {
            fprintf(stderr, "ds4: failed to seek selected-id replay file %s\n", path);
            fclose(fp);
            return -1;
        }
        const off_t end = ftello(fp);
        if (end < 0) {
            fprintf(stderr, "ds4: failed to size selected-id replay file %s\n", path);
            fclose(fp);
            return -1;
        }
        if (fseeko(fp, 0, SEEK_SET) != 0) {
            fprintf(stderr, "ds4: failed to rewind selected-id replay file %s\n", path);
            fclose(fp);
            return -1;
        }

        const uint64_t bytes = (uint64_t)end;
        const uint64_t entry_bytes = (uint64_t)n_selected * sizeof(selected_ids[0]);
        if (bytes == 0 || (bytes % entry_bytes) != 0) {
            fprintf(stderr,
                    "ds4: selected-id replay file %s has invalid size %" PRIu64 "\n",
                    path,
                    bytes);
            fclose(fp);
            return -1;
        }
        if (bytes > SIZE_MAX) {
            fprintf(stderr, "ds4: selected-id replay file %s is too large\n", path);
            fclose(fp);
            return -1;
        }
        g_moe_selected_trace_replay_count = bytes / entry_bytes;
        g_moe_selected_trace_replay_ids = malloc((size_t)bytes);
        if (!g_moe_selected_trace_replay_ids) {
            fprintf(stderr, "ds4: failed to allocate selected-id replay buffer\n");
            fclose(fp);
            return -1;
        }
        if (fread(g_moe_selected_trace_replay_ids, 1, (size_t)bytes, fp) != (size_t)bytes) {
            fprintf(stderr, "ds4: failed to read selected-id replay file %s\n", path);
            fclose(fp);
            free(g_moe_selected_trace_replay_ids);
            g_moe_selected_trace_replay_ids = NULL;
            return -1;
        }
        fclose(fp);
        fprintf(stderr,
                "ds4: loaded %" PRIu64 " routed-MoE selected-id entries from %s\n",
                g_moe_selected_trace_replay_count,
                path);
    }

    if (g_moe_selected_trace_replay_pos >= g_moe_selected_trace_replay_count) {
        fprintf(stderr,
                "ds4: selected-id replay exhausted after %" PRIu64 " entries\n",
                g_moe_selected_trace_replay_pos);
        return -1;
    }
    memcpy(selected_ids,
           g_moe_selected_trace_replay_ids + g_moe_selected_trace_replay_pos * n_selected,
           (size_t)n_selected * sizeof(selected_ids[0]));
    g_moe_selected_trace_replay_pos++;
    return 1;
}

static float ds4_gpu_positive_infinity(void) {
    union { uint32_t u; float f; } v = { 0x7f800000u };
    return v.f;
}

static ds4_gpu_bin_args ds4_gpu_make_bin_same_rows_args(uint32_t n, uint32_t rows) {
    const uint64_t row_bytes = (uint64_t)n * sizeof(float);
    return (ds4_gpu_bin_args) {
        .ne00 = (int32_t)n,
        .ne01 = (int32_t)rows,
        .ne02 = 1,
        .ne03 = 1,
        .nb00 = sizeof(float),
        .nb01 = row_bytes,
        .nb02 = (uint64_t)rows * row_bytes,
        .nb03 = (uint64_t)rows * row_bytes,
        .ne10 = (int32_t)n,
        .ne11 = (int32_t)rows,
        .ne12 = 1,
        .ne13 = 1,
        .nb10 = sizeof(float),
        .nb11 = row_bytes,
        .nb12 = (uint64_t)rows * row_bytes,
        .nb13 = (uint64_t)rows * row_bytes,
        .ne0 = (int32_t)n,
        .ne1 = (int32_t)rows,
        .ne2 = 1,
        .ne3 = 1,
        .nb0 = sizeof(float),
        .nb1 = row_bytes,
        .nb2 = (uint64_t)rows * row_bytes,
        .nb3 = (uint64_t)rows * row_bytes,
        .offs = 0,
        .o1 = { 0 },
    };
}

typedef struct {
    uint32_t n_total_expert;
    uint32_t n_expert;
} ds4_gpu_stream_expert_validate_args;

typedef struct {
    uint32_t active_mask;
    uint32_t accumulate;
} ds4_gpu_stream_expert_split_args;

typedef struct {
    uint32_t hash_rows;
    uint32_t vocab_size;
    uint32_t n_tokens;
    uint32_t has_bias;
    uint32_t hash_mode;
} ds4_gpu_core_router_select_visual_args;

typedef struct {
    uint32_t width;
    uint32_t rows;
    uint64_t gate_row_stride;
    uint64_t up_row_stride;
    uint64_t mid_row_stride;
    uint64_t weight_stride;
    uint32_t write_clamped;
    float    clamp_value;
} ds4_gpu_core_moe_swiglu_weight_args;

typedef struct {
    uint32_t expert_base;
    uint32_t expert_count;
    uint32_t accumulate;
    uint32_t pad0;
} ds4_gpu_moe_expert_group_args;

typedef struct {
    uint64_t expert_bytes;
    uint32_t group_size;
    uint32_t n_slots;
} ds4_gpu_q4_gather_slots6_args;

typedef struct {
    uint32_t width;
    uint32_t tokens;
    uint64_t src_token_stride;
    uint64_t dst_token_stride;
} ds4_gpu_core_moe_sum6_args;

typedef struct {
    int32_t n_total;
    int32_t tp_rank;
    int32_t tp_world;
    int32_t tp_own_first;
    int32_t tp_own_count;
} ds4_gpu_core_moe_owned_args;

typedef struct {
    ds4_gpu_core_moe_swiglu_weight_args act;
    ds4_gpu_core_moe_owned_args own;
} ds4_gpu_core_moe_swiglu_weight_owned_args;

typedef struct {
    ds4_gpu_core_moe_sum6_args sum;
    uint64_t selected_token_stride;
    ds4_gpu_core_moe_owned_args own;
} ds4_gpu_core_moe_sum6_owned_args;

static void ds4_gpu_parallel_ffn_scope_cleanup(BOOL *armed) {
    if (armed && *armed && g_parallel_q8_pending) {
        ds4_gpu_parallel_ffn_abort();
    }
}

static void ds4_gpu_encode_parallel_q8_down(
        id<MTLComputeCommandEncoder> enc) {
    [enc setComputePipelineState:g_parallel_q8_pipeline];
    [enc setBytes:&g_parallel_q8_args
           length:sizeof(g_parallel_q8_args)
          atIndex:0];
    if (g_parallel_split_active) {
        [enc setBytes:&g_parallel_split_args
               length:sizeof(g_parallel_split_args)
              atIndex:1];
        [enc setBuffer:g_parallel_q8_weight
                offset:g_parallel_q8_weight_offset
               atIndex:2];
        [enc setBuffer:g_parallel_q8_x offset:g_parallel_q8_x_offset atIndex:3];
        [enc setBuffer:g_parallel_q8_out offset:g_parallel_q8_out_offset atIndex:4];
        [enc setBuffer:g_parallel_split_ids
                offset:g_parallel_split_ids_offset
               atIndex:5];
    } else {
    [enc setBuffer:g_parallel_q8_weight
            offset:g_parallel_q8_weight_offset
           atIndex:1];
    [enc setBuffer:g_parallel_q8_x offset:g_parallel_q8_x_offset atIndex:2];
    [enc setBuffer:g_parallel_q8_out offset:g_parallel_q8_out_offset atIndex:3];
    }
    [enc setThreadgroupMemoryLength:32u * 2u * sizeof(float) atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(
             ((NSUInteger)g_parallel_q8_args.ne0 + 1u) / 2u, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(32, g_parallel_q8_nsg, 1)];
}

static int ds4_gpu_parallel_q8_matvec_encode_pending(
        id<MTLCommandBuffer> cb,
        id<MTLBuffer>        routed_mid) {
    if (!g_parallel_q8_pending || g_parallel_ffn_mode != 2 ||
        g_parallel_ffn_stage != 0 || !g_batch_encoder_concurrent ||
        !g_batch_cb || cb != g_batch_cb) {
        return 0;
    }
    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    if (!enc || enc.dispatchType != MTLDispatchTypeConcurrent) return 0;

    [enc setComputePipelineState:g_parallel_gate_up_pipeline];
    if (g_parallel_split_active) {
        [enc setBytes:&g_parallel_gate_up_args
               length:sizeof(g_parallel_gate_up_args)
              atIndex:0];
        [enc setBytes:&g_parallel_split_args
               length:sizeof(g_parallel_split_args)
              atIndex:1];
        [enc setBuffer:g_parallel_gate_weight
                offset:g_parallel_gate_weight_offset
               atIndex:2];
        [enc setBuffer:g_parallel_up_weight
                offset:g_parallel_up_weight_offset
               atIndex:3];
        [enc setBuffer:g_parallel_gate_x
                offset:g_parallel_gate_x_offset
               atIndex:4];
        [enc setBuffer:g_parallel_gate_out
                offset:g_parallel_gate_out_offset
               atIndex:5];
        [enc setBuffer:g_parallel_up_out
                offset:g_parallel_up_out_offset
               atIndex:6];
        [enc setBuffer:g_parallel_mid_out
                offset:g_parallel_mid_out_offset
               atIndex:7];
        [enc setBytes:&g_parallel_gate_up_clamp
               length:sizeof(g_parallel_gate_up_clamp)
              atIndex:8];
        [enc setBuffer:g_parallel_split_ids
                offset:g_parallel_split_ids_offset
               atIndex:9];
    } else {
        [enc setBytes:&g_parallel_gate_up_args
               length:sizeof(g_parallel_gate_up_args)
              atIndex:0];
        [enc setBuffer:g_parallel_gate_weight
                offset:g_parallel_gate_weight_offset
               atIndex:1];
        [enc setBuffer:g_parallel_up_weight
                offset:g_parallel_up_weight_offset
               atIndex:2];
        [enc setBuffer:g_parallel_gate_x
                offset:g_parallel_gate_x_offset
               atIndex:3];
        [enc setBuffer:g_parallel_gate_out
                offset:g_parallel_gate_out_offset
               atIndex:4];
        [enc setBuffer:g_parallel_up_out
                offset:g_parallel_up_out_offset
               atIndex:5];
        [enc setBuffer:g_parallel_mid_out
                offset:g_parallel_mid_out_offset
               atIndex:6];
        [enc setBytes:&g_parallel_gate_up_clamp
               length:sizeof(g_parallel_gate_up_clamp)
              atIndex:7];
    }
        [enc setThreadgroupMemoryLength:2u * g_parallel_gate_up_smem atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(
                 ((NSUInteger)g_parallel_gate_up_args.ne0 +
                  g_parallel_gate_up_nr0 - 1u) / g_parallel_gate_up_nr0,
                 1, 1)
             threadsPerThreadgroup:MTLSizeMake(32, g_parallel_gate_up_nsg, 1)];
    g_parallel_ffn_stage = 1;

    id<MTLResource> barrier_resources[2] = {
        routed_mid,
        g_parallel_mid_out,
    };
    [enc memoryBarrierWithResources:barrier_resources count:2u];
    return 1;
}

static int ds4_gpu_parallel_ffn_encode_second_stage(
        id<MTLCommandBuffer> cb) {
    if (!g_parallel_q8_pending || g_parallel_ffn_mode != 2 ||
        g_parallel_ffn_stage != 1 || !g_batch_encoder_concurrent ||
        !g_batch_cb || cb != g_batch_cb) {
        return 0;
    }
    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    if (!enc || enc.dispatchType != MTLDispatchTypeConcurrent) return 0;
    ds4_gpu_encode_parallel_q8_down(enc);
    g_parallel_ffn_stage = 2;
    g_parallel_q8_encoded = YES;
    return 1;
}

static int ds4_gpu_signal_batch_and_wait_event(const char *label) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    ds4_gpu_parallel_ffn_reset_state(YES);
    if (!g_batch_cb || ds4_gpu_held_refuses("a commit")) return 0;

    if (@available(macOS 12.0, *)) {
        if (!g_selected_readback_event) {
            g_selected_readback_event = [g_device newSharedEvent];
            if (!g_selected_readback_event) {
                fprintf(stderr, "ds4: failed to create Metal shared event for %s\n",
                        label ? label : "selected-id readback");
                return 0;
            }
        }

        ds4_gpu_close_batch_encoder();
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (@available(macOS 26.0, *)) {
            if (g_m4_active) {
                const uint64_t value = ++g_selected_readback_event_value;
                if (!ds4_gpu_m4_commit_current(NO, NO, g_selected_readback_event, value,
                                               label ? label : "selected-id readback")) {
                    return 0;
                }
                ds4_gpu_stream_expert_cache_note_batch_committed();
                const BOOL signaled = [g_selected_readback_event waitUntilSignaledValue:value timeoutMS:60000];
                if (!signaled) {
                    fprintf(stderr, "ds4: timeout waiting for Metal 4 shared event in %s\n",
                            label ? label : "selected-id readback");
                    (void)ds4_gpu_m4_drain(label ? label : "selected-id readback");
                    ds4_gpu_release_transient_array(g_transient_buffers);
                    return 0;
                }
                if (!ds4_gpu_m4_begin_slot()) {
                    fprintf(stderr, "ds4: failed to create Metal 4 command buffer after %s\n",
                            label ? label : "selected-id readback");
                    return 0;
                }
                ds4_gpu_stream_expert_cache_note_batch_created();
                return 1;
            }
        }
#endif
        id<MTLCommandBuffer> cb = g_batch_cb;
        g_batch_cb = nil;
        const uint64_t value = ++g_selected_readback_event_value;
        [cb encodeSignalEvent:g_selected_readback_event value:value];
        g_batch_has_work = YES;
        ds4_gpu_note_engine_activity();
        [cb commit];
        g_engine_commits++;
        ds4_gpu_stream_expert_cache_note_batch_committed();

        const BOOL signaled = [g_selected_readback_event waitUntilSignaledValue:value timeoutMS:60000];
        ds4_gpu_track_pending_cb(cb);
        ds4_gpu_note_commit(cb, "selected-id readback");
        if (!signaled) {
            fprintf(stderr, "ds4: timeout waiting for Metal shared event in %s\n",
                    label ? label : "selected-id readback");
            (void)ds4_gpu_wait_pending_command_buffers(label ? label : "selected-id readback");
            ds4_gpu_release_transient_array(g_transient_buffers);
            return 0;
        }
        if (cb.status == MTLCommandBufferStatusError) {
            fprintf(stderr, "ds4: Metal %s failed: %s\n",
                    label ? label : "selected-id readback",
                    [[cb.error localizedDescription] UTF8String]);
            (void)ds4_gpu_wait_pending_command_buffers(label ? label : "selected-id readback");
            ds4_gpu_release_transient_array(g_transient_buffers);
            return 0;
        }

        g_batch_cb = ds4_gpu_new_command_buffer();
        g_batch_has_work = NO;
        if (g_batch_cb) ds4_gpu_stream_expert_cache_note_batch_created();
        if (!g_batch_cb) {
            (void)ds4_gpu_wait_pending_command_buffers(label ? label : "selected-id readback");
            ds4_gpu_release_transient_array(g_transient_buffers);
            return 0;
        }
        return 1;
    } else {
        ds4_gpu_close_batch_encoder();
        id<MTLCommandBuffer> cb = g_batch_cb;
        g_batch_cb = nil;
        g_batch_has_work = NO;
        if (ds4_gpu_finish_command_buffer(cb, 1, label ? label : "selected-id readback") == 0) {
            return 0;
        }
        return ds4_gpu_begin_commands();
    }
}

static id<MTLBuffer> ds4_gpu_wrap_model_exact_range_transient(
        const void *model_map,
        uint64_t    model_size,
        uint64_t    offset,
        uint64_t    len,
        uint64_t   *inner_offset) {
    return ds4_gpu_wrap_model_exact_range_impl(model_map,
                                               model_size,
                                               offset,
                                               len,
                                               inner_offset,
                                               DS4_GPU_EXACT_VIEW_TRANSIENT);
}

static int ds4_gpu_stream_compact_addr_requested(void) {
    return g_ssd_streaming_mode &&
           getenv("DS4_METAL_ENABLE_STREAMING_COMPACT_ADDR") != NULL &&
           getenv("DS4_METAL_DISABLE_STREAMING_COMPACT_ADDR") == NULL &&
           getenv("DS4_METAL_DISABLE_STREAMING_EXPERT_ADDR_TABLE") == NULL;
}

static int ds4_gpu_stream_expert_addr_table_kernel_requested(void) {
    return g_ssd_streaming_mode &&
           (getenv("DS4_METAL_ENABLE_STREAMING_EXPERT_ADDR_TABLE") != NULL ||
            getenv("DS4_METAL_ENABLE_STREAMING_EXPERT_HIT_VALIDATOR") != NULL ||
            getenv("DS4_METAL_ENABLE_STREAMING_EXPERT_MASKED_ADDR") != NULL ||
            ds4_gpu_stream_expert_split_ready()) &&
           getenv("DS4_METAL_DISABLE_STREAMING_EXPERT_ADDR_TABLE") == NULL;
}

static int ds4_gpu_stream_expert_masked_addr_requested(void) {
    return g_ssd_streaming_mode &&
           (getenv("DS4_METAL_ENABLE_STREAMING_EXPERT_MASKED_ADDR") != NULL ||
            ds4_gpu_stream_expert_split_ready()) &&
           getenv("DS4_METAL_DISABLE_STREAMING_EXPERT_MASKED_ADDR") == NULL;
}

static int ds4_gpu_stream_expert_hit_validator_requested(void) {
    return g_ssd_streaming_mode &&
           getenv("DS4_METAL_ENABLE_STREAMING_EXPERT_HIT_VALIDATOR") != NULL &&
           getenv("DS4_METAL_DISABLE_STREAMING_EXPERT_HIT_VALIDATOR") == NULL;
}

static uint32_t ds4_gpu_stream_prefill_batch_selected_addr_auto_max(
        uint32_t n_total_expert) {
    const char *env = getenv("DS4_METAL_STREAMING_PREFILL_BATCH_SELECTED_ADDR_MAX");
    if (env && env[0]) {
        char *end = NULL;
        const long v = strtol(env, &end, 10);
        if (end != env) {
            if (v <= 0) return 0;
            if ((unsigned long)v > (unsigned long)UINT32_MAX) return UINT32_MAX;
            return (uint32_t)v;
        }
    }
    if (n_total_expert == 384) return 800u;
    if (n_total_expert == 256) return 760u;
    return 0;
}

static uint32_t ds4_gpu_stream_prefill_batch_selected_addr_auto_min(
        uint32_t n_total_expert) {
    const char *env = getenv("DS4_METAL_STREAMING_PREFILL_BATCH_SELECTED_ADDR_MIN");
    if (env && env[0]) {
        char *end = NULL;
        const long v = strtol(env, &end, 10);
        if (end != env) {
            if (v <= 0) return 0;
            if ((unsigned long)v > (unsigned long)UINT32_MAX) return UINT32_MAX;
            return (uint32_t)v;
        }
    }
    if (n_total_expert == 384 || n_total_expert == 256) return 2u;
    return 0;
}

static int ds4_gpu_stream_prefill_batch_selected_addr_enabled(
        uint32_t n_tokens,
        uint32_t n_total_expert,
        uint32_t n_expert,
        uint32_t gate_type,
        uint32_t down_type) {
    if (!g_ssd_streaming_mode ||
        n_tokens <= 1 ||
        n_total_expert == 0 ||
        n_expert != 6 ||
        gate_type != DS4_METAL_TENSOR_IQ2_XXS ||
        down_type != DS4_METAL_TENSOR_Q2_K ||
        g_quality_mode ||
        getenv("DS4_METAL_DISABLE_STREAMING_PREFILL_BATCH_SELECTED_ADDR") != NULL ||
        getenv("DS4_METAL_DISABLE_STREAMING_EXPERT_ADDR_TABLE") != NULL ||
        getenv("DS4_METAL_MOE_WRITE_CLAMPED_ACT") != NULL ||
        getenv("DS4_METAL_DISABLE_ROUTED_PAIR_SWIGLU_FUSION") != NULL) {
        return 0;
    }
    if (ds4_gpu_stream_expert_cache_configured_count() < n_total_expert) {
        return 0;
    }
    if (getenv("DS4_METAL_ENABLE_STREAMING_PREFILL_BATCH_SELECTED_ADDR") != NULL) {
        return 1;
    }
    const uint32_t max_tokens =
        ds4_gpu_stream_prefill_batch_selected_addr_auto_max(n_total_expert);
    const uint32_t min_tokens =
        ds4_gpu_stream_prefill_batch_selected_addr_auto_min(n_total_expert);
    return max_tokens != 0 && n_tokens >= min_tokens && n_tokens <= max_tokens;
}

static int ds4_gpu_stream_full_expert_addr_table_requested(void) {
    return g_ssd_streaming_mode &&
           getenv("DS4_METAL_ENABLE_STREAMING_FULL_EXPERT_ADDR_TABLE") != NULL &&
           getenv("DS4_METAL_DISABLE_STREAMING_FULL_EXPERT_ADDR_TABLE") == NULL;
}

static int ds4_gpu_stream_compact_addr_ensure_buffers(uint32_t layer) {
    if (!g_device || layer >= DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER) return 0;

    const NSUInteger addr_bytes = 6u * sizeof(uint64_t);
    const NSUInteger ids_bytes = 6u * sizeof(int32_t);
    for (uint32_t i = 0; i < 4; i++) {
        id<MTLBuffer> current = nil;
        NSUInteger bytes = addr_bytes;
        NSString *label = @"ds4_stream_compact_gate_addresses";
        switch (i) {
        case 0:
            current = g_stream_compact_gate_addr_buffers[layer];
            label = @"ds4_stream_compact_gate_addresses";
            break;
        case 1:
            current = g_stream_compact_up_addr_buffers[layer];
            label = @"ds4_stream_compact_up_addresses";
            break;
        case 2:
            current = g_stream_compact_down_addr_buffers[layer];
            label = @"ds4_stream_compact_down_addresses";
            break;
        default:
            current = g_stream_compact_selected_buffers[layer];
            bytes = ids_bytes;
            label = @"ds4_stream_compact_selected_ids";
            break;
        }
        if (current) continue;
        id<MTLBuffer> b = [g_device newBufferWithLength:bytes
                                                options:MTLResourceStorageModeShared];
        if (!b) {
            fprintf(stderr, "ds4: Metal streaming compact address buffer allocation failed\n");
            return 0;
        }
        b.label = label;
        memset([b contents], 0, bytes);
        switch (i) {
        case 0:
            g_stream_compact_gate_addr_buffers[layer] = b;
            break;
        case 1:
            g_stream_compact_up_addr_buffers[layer] = b;
            break;
        case 2:
            g_stream_compact_down_addr_buffers[layer] = b;
            break;
        default:
            g_stream_compact_selected_buffers[layer] = b;
            break;
        }
    }
    return 1;
}

static int ds4_gpu_stream_compact_addr_prepare(
        uint32_t layer,
        ds4_gpu_stream_expert_cache_entry * const entries[6],
        uint32_t n_entries,
        id<MTLBuffer> *gate_addrs,
        id<MTLBuffer> *up_addrs,
        id<MTLBuffer> *down_addrs,
        id<MTLBuffer> *selected_ids) {
    if (layer >= DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER ||
        !entries || !gate_addrs || !up_addrs || !down_addrs || !selected_ids ||
        n_entries == 0 || n_entries > 6) {
        return 0;
    }
    if (!ds4_gpu_stream_compact_addr_ensure_buffers(layer)) return 0;

    uint64_t gate_values[6] = {0, 0, 0, 0, 0, 0};
    uint64_t up_values[6] = {0, 0, 0, 0, 0, 0};
    uint64_t down_values[6] = {0, 0, 0, 0, 0, 0};
    int32_t slot_ids[6] = {0, 1, 2, 3, 4, 5};

    for (uint32_t i = 0; i < n_entries; i++) {
        ds4_gpu_stream_expert_cache_entry *e = entries[i];
        if (!e || !e->gate_buffer || !e->up_buffer || !e->down_buffer) {
            return 0;
        }
        gate_values[i] = ds4_gpu_buffer_address(e->gate_buffer, e->gate_inner);
        up_values[i] = ds4_gpu_buffer_address(e->up_buffer, e->up_inner);
        down_values[i] = ds4_gpu_buffer_address(e->down_buffer, e->down_inner);
        if (gate_values[i] == 0 || up_values[i] == 0 || down_values[i] == 0) {
            fprintf(stderr, "ds4: Metal streaming compact address path requires GPU addresses\n");
            return 0;
        }
    }

    const NSUInteger addr_bytes = 6u * sizeof(uint64_t);
    const NSUInteger ids_bytes = 6u * sizeof(int32_t);
    id<MTLBuffer> gb = g_stream_compact_gate_addr_buffers[layer];
    id<MTLBuffer> ub = g_stream_compact_up_addr_buffers[layer];
    id<MTLBuffer> db = g_stream_compact_down_addr_buffers[layer];
    id<MTLBuffer> ib = g_stream_compact_selected_buffers[layer];
    memcpy([gb contents], gate_values, addr_bytes);
    memcpy([ub contents], up_values, addr_bytes);
    memcpy([db contents], down_values, addr_bytes);
    memcpy([ib contents], slot_ids, ids_bytes);

    *gate_addrs = gb;
    *up_addrs = ub;
    *down_addrs = db;
    *selected_ids = ib;
    return 1;
}

static int ds4_gpu_stream_selected_ids_prepare(
        uint32_t       layer,
        const int32_t *selected_ids,
        uint32_t       n_selected,
        id<MTLBuffer> *selected_buf,
        NSUInteger    *selected_off) {
    if (!g_device ||
        !selected_ids ||
        !selected_buf ||
        !selected_off ||
        layer >= DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER ||
        n_selected == 0 ||
        n_selected > DS4_METAL_MAX_ROUTED_EXPERT_USED) {
        return 0;
    }

    const NSUInteger bytes =
        (NSUInteger)DS4_METAL_MAX_ROUTED_EXPERT_USED * sizeof(int32_t);
    id<MTLBuffer> b = g_stream_selected_id_buffers[layer];
    if (!b) {
        b = [g_device newBufferWithLength:bytes
                                  options:MTLResourceStorageModeShared];
        if (!b) {
            fprintf(stderr, "ds4: Metal streaming selected-id buffer allocation failed\n");
            return 0;
        }
        b.label = @"ds4_stream_selected_ids";
        g_stream_selected_id_buffers[layer] = b;
    }

    int32_t ids[DS4_METAL_MAX_ROUTED_EXPERT_USED] = {0};
    memcpy(ids, selected_ids, (size_t)n_selected * sizeof(ids[0]));
    memcpy([b contents], ids, bytes);

    *selected_buf = b;
    *selected_off = 0;
    return 1;
}

static int ds4_gpu_stream_full_expert_addr_table_prepare(
        const void    *model_map,
        uint64_t       model_size,
        uint32_t       layer,
        uint32_t       n_total_expert,
        uint64_t       gate_abs_offset,
        uint64_t       up_abs_offset,
        uint64_t       down_abs_offset,
        uint64_t       gate_expert_bytes,
        uint64_t       down_expert_bytes,
        id<MTLBuffer> *gate_addrs,
        id<MTLBuffer> *up_addrs,
        id<MTLBuffer> *down_addrs,
        ds4_gpu_stream_expert_cache_entry **entry_out) {
    if (!ds4_gpu_stream_full_expert_addr_table_requested()) return 0;
    if (!model_map || model_size == 0 ||
        layer >= DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER ||
        n_total_expert == 0 ||
        n_total_expert > DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT ||
        gate_expert_bytes == 0 ||
        down_expert_bytes == 0 ||
        n_total_expert > UINT64_MAX / gate_expert_bytes ||
        n_total_expert > UINT64_MAX / down_expert_bytes) {
        return 0;
    }

    const uint64_t gate_tensor_bytes = (uint64_t)n_total_expert * gate_expert_bytes;
    const uint64_t down_tensor_bytes = (uint64_t)n_total_expert * down_expert_bytes;
    if (gate_abs_offset > model_size ||
        up_abs_offset > model_size ||
        down_abs_offset > model_size ||
        gate_tensor_bytes > model_size - gate_abs_offset ||
        gate_tensor_bytes > model_size - up_abs_offset ||
        down_tensor_bytes > model_size - down_abs_offset) {
        return 0;
    }

    ds4_gpu_stream_expert_cache_entry *entry =
        &g_stream_full_expert_addr_entry[layer];
    if (!entry->valid ||
        entry->model_map != model_map ||
        entry->model_size != model_size ||
        entry->gate_abs_offset != gate_abs_offset ||
        entry->up_abs_offset != up_abs_offset ||
        entry->down_abs_offset != down_abs_offset ||
        entry->gate_expert_bytes != gate_expert_bytes ||
        entry->down_expert_bytes != down_expert_bytes ||
        !entry->gate_buffer ||
        !entry->up_buffer ||
        !entry->down_buffer) {
        ds4_gpu_stream_full_expert_addr_clear_layer(layer);

        uint64_t gate_inner = 0;
        uint64_t up_inner = 0;
        uint64_t down_inner = 0;
        id<MTLBuffer> gate_buf =
            ds4_gpu_wrap_model_exact_range_owned(model_map,
                                                 model_size,
                                                 gate_abs_offset,
                                                 gate_tensor_bytes,
                                                 &gate_inner);
        id<MTLBuffer> up_buf =
            ds4_gpu_wrap_model_exact_range_owned(model_map,
                                                 model_size,
                                                 up_abs_offset,
                                                 gate_tensor_bytes,
                                                 &up_inner);
        id<MTLBuffer> down_buf =
            ds4_gpu_wrap_model_exact_range_owned(model_map,
                                                 model_size,
                                                 down_abs_offset,
                                                 down_tensor_bytes,
                                                 &down_inner);
        if (!gate_buf || !up_buf || !down_buf) return 0;

        entry->gate_buffer = gate_buf;
        entry->up_buffer = up_buf;
        entry->down_buffer = down_buf;
        entry->model_map = model_map;
        entry->model_size = model_size;
        entry->gate_abs_offset = gate_abs_offset;
        entry->up_abs_offset = up_abs_offset;
        entry->down_abs_offset = down_abs_offset;
        entry->gate_expert_bytes = gate_expert_bytes;
        entry->down_expert_bytes = down_expert_bytes;
        entry->logical_bytes = gate_tensor_bytes * 2ull + down_tensor_bytes;
        entry->gate_inner = (NSUInteger)gate_inner;
        entry->up_inner = (NSUInteger)up_inner;
        entry->down_inner = (NSUInteger)down_inner;
        entry->valid = 1;

        if (!ds4_gpu_stream_expert_cache_ensure_addr_buffers(layer)) {
            ds4_gpu_stream_full_expert_addr_clear_layer(layer);
            return 0;
        }

        const uint64_t gate_base = ds4_gpu_buffer_address(entry->gate_buffer,
                                                          entry->gate_inner);
        const uint64_t up_base = ds4_gpu_buffer_address(entry->up_buffer,
                                                        entry->up_inner);
        const uint64_t down_base = ds4_gpu_buffer_address(entry->down_buffer,
                                                          entry->down_inner);
        if (gate_base == 0 || up_base == 0 || down_base == 0) {
            fprintf(stderr, "ds4: Metal full streaming expert address table requires GPU addresses\n");
            ds4_gpu_stream_full_expert_addr_clear_layer(layer);
            return 0;
        }

        id<MTLBuffer> buffers[3] = {
            g_stream_expert_cache_gate_addr_buffers[layer],
            g_stream_expert_cache_up_addr_buffers[layer],
            g_stream_expert_cache_down_addr_buffers[layer],
        };
        uint64_t *gate_addr = (uint64_t *)[buffers[0] contents];
        uint64_t *up_addr = (uint64_t *)[buffers[1] contents];
        uint64_t *down_addr = (uint64_t *)[buffers[2] contents];
        for (uint32_t expert = 0; expert < DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT; expert++) {
            if (expert < n_total_expert) {
                gate_addr[expert] = gate_base + (uint64_t)expert * gate_expert_bytes;
                up_addr[expert] = up_base + (uint64_t)expert * gate_expert_bytes;
                down_addr[expert] = down_base + (uint64_t)expert * down_expert_bytes;
            } else {
                gate_addr[expert] = 0;
                up_addr[expert] = 0;
                down_addr[expert] = 0;
            }
        }
    }

    if (gate_addrs) *gate_addrs = g_stream_expert_cache_gate_addr_buffers[layer];
    if (up_addrs) *up_addrs = g_stream_expert_cache_up_addr_buffers[layer];
    if (down_addrs) *down_addrs = g_stream_expert_cache_down_addr_buffers[layer];
    if (entry_out) *entry_out = entry;
    return entry->valid &&
           g_stream_expert_cache_gate_addr_buffers[layer] &&
           g_stream_expert_cache_up_addr_buffers[layer] &&
           g_stream_expert_cache_down_addr_buffers[layer];
}

static id<MTLBuffer> ds4_gpu_stream_expert_validate_status_buffer(void) {
    if (!g_device) return nil;
    if (g_stream_expert_validate_status_buffer) {
        return g_stream_expert_validate_status_buffer;
    }

    const NSUInteger bytes =
        (NSUInteger)DS4_METAL_STREAM_EXPERT_VALIDATE_WORDS * sizeof(uint32_t);
    id<MTLBuffer> b = [g_device newBufferWithLength:bytes
                                            options:MTLResourceStorageModeShared];
    if (!b) {
        fprintf(stderr, "ds4: Metal streaming expert validator allocation failed\n");
        return nil;
    }
    b.label = @"ds4_stream_expert_validate_status";
    memset([b contents], 0, bytes);
    g_stream_expert_validate_status_buffer = b;
    return b;
}

static int ds4_gpu_encode_stream_expert_cache_validate(
        id<MTLCommandBuffer> cb,
        const ds4_gpu_stream_expert_validate_args *args,
        id<MTLBuffer> selected,
        NSUInteger selected_off,
        id<MTLBuffer> gate_addrs,
        id<MTLBuffer> up_addrs,
        id<MTLBuffer> down_addrs,
        id<MTLBuffer> status) {
    if (!cb || !args || !selected || !gate_addrs || !up_addrs || !down_addrs ||
        !status || !g_moe_stream_expert_cache_validate_pipeline ||
        args->n_total_expert == 0 || args->n_total_expert > 384 ||
        args->n_expert == 0 || args->n_expert > 6) {
        return 0;
    }

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:g_moe_stream_expert_cache_validate_pipeline];
    [enc setBytes:args length:sizeof(*args) atIndex:0];
    [enc setBuffer:selected offset:selected_off atIndex:1];
    [enc setBuffer:gate_addrs offset:0 atIndex:2];
    [enc setBuffer:up_addrs offset:0 atIndex:3];
    [enc setBuffer:down_addrs offset:0 atIndex:4];
    [enc setBuffer:status offset:0 atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return 1;
}

static int ds4_gpu_stream_expert_cache_validate_selected(
        const ds4_gpu_tensor *selected,
        id<MTLBuffer> gate_addrs,
        id<MTLBuffer> up_addrs,
        id<MTLBuffer> down_addrs,
        uint32_t n_total_expert,
        uint32_t n_expert,
        int32_t selected_ids[6],
        uint32_t *all_cached,
        uint32_t *miss_mask,
        uint32_t *invalid_mask) {
    if (!selected || !selected_ids || !all_cached || !miss_mask || !invalid_mask) {
        return 0;
    }
    id<MTLBuffer> selectedbuf = ds4_gpu_tensor_buffer(selected);
    id<MTLBuffer> status = ds4_gpu_stream_expert_validate_status_buffer();
    if (!selectedbuf || !status) return 0;

    const NSUInteger status_bytes =
        (NSUInteger)DS4_METAL_STREAM_EXPERT_VALIDATE_WORDS * sizeof(uint32_t);
    memset([status contents], 0, status_bytes);

    ds4_gpu_stream_expert_validate_args args = {
        .n_total_expert = n_total_expert,
        .n_expert = n_expert,
    };

    const int had_batch = g_batch_cb != nil;
    int owned = 0;
    id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
    if (!cb) return 0;
    if (!ds4_gpu_encode_stream_expert_cache_validate(cb,
                                                     &args,
                                                     selectedbuf,
                                                     ds4_gpu_tensor_offset(selected),
                                                     gate_addrs,
                                                     up_addrs,
                                                     down_addrs,
                                                     status)) {
        return 0;
    }

    if (had_batch) {
        if (ds4_gpu_end_commands() == 0) return 0;
    } else if (!ds4_gpu_finish_command_buffer(cb, owned,
                                              "streaming expert cache validator")) {
        return 0;
    }

    const uint32_t *words = (const uint32_t *)[status contents];
    *all_cached = words[0];
    *miss_mask = words[1];
    *invalid_mask = words[2];
    for (uint32_t i = 0; i < 6; i++) {
        selected_ids[i] = (int32_t)words[4 + i];
    }

    if (had_batch && ds4_gpu_begin_commands() == 0) return 0;
    return 1;
}

static bool ds4_gpu_q4_table_model_residency_enabled(void) {
    return getenv("DS4_METAL_Q4_TABLE_MODEL_RESIDENCY_SET") != NULL;
}

static bool ds4_gpu_q4_table_bind_anchors_enabled(void) {
    return getenv("DS4_METAL_Q4_TABLE_BIND_ANCHORS") != NULL;
}

static int ds4_gpu_use_model_residency_set(id<MTLCommandBuffer> cb) {
    if (!ds4_gpu_q4_table_model_residency_enabled()) return 1;
#if TARGET_OS_OSX
    if (@available(macOS 15.0, *)) {
        if (cb && g_model_residency_set && [cb respondsToSelector:@selector(useResidencySet:)]) {
            [cb useResidencySet:g_model_residency_set];
            return 1;
        }
    }
#endif
    fprintf(stderr, "ds4: Metal Q4 table model residency set is not available\n");
    return 0;
}

static int ds4_gpu_bind_q4_expert_table_anchors(
        id<MTLComputeCommandEncoder> enc,
        DS4MetalQ4ExpertTable       *table,
        NSUInteger                   first_index,
        NSUInteger                   max_count) {
    if (!ds4_gpu_q4_table_bind_anchors_enabled()) return 1;
    if (!enc || !table || !table.expertBuffers) return 0;

    const NSUInteger count = [table.expertBuffers count];
    if (count > max_count) {
        fprintf(stderr,
                "ds4: Metal Q4 table anchor count %lu exceeds available slots %lu\n",
                (unsigned long)count,
                (unsigned long)max_count);
        return 0;
    }
    for (NSUInteger i = 0; i < count; i++) {
        [enc setBuffer:[table.expertBuffers objectAtIndex:i]
                offset:0
               atIndex:first_index + i];
    }
    return 1;
}

static void ds4_gpu_use_q4_expert_table_resources(
        id<MTLCommandBuffer>        cb,
        id<MTLComputeCommandEncoder> enc,
        DS4MetalQ4ExpertTable       *table,
        bool                         queue_residency) {
    if (!enc || !table) return;
    if (table.argumentBuffer) {
        [enc useResource:table.argumentBuffer usage:MTLResourceUsageRead];
    }
    if (table.addressBuffer) {
        [enc useResource:table.addressBuffer usage:MTLResourceUsageRead];
    }
    if (!queue_residency &&
        getenv("DS4_METAL_Q4_TABLE_RESIDENCY_SET") != NULL &&
        table.residencySet &&
        cb &&
        [cb respondsToSelector:@selector(useResidencySet:)]) {
        [cb useResidencySet:table.residencySet];
    }
    if (getenv("DS4_METAL_Q4_TABLE_USE_RESOURCES") == NULL &&
        getenv("DS4_METAL_Q4_ADDR_USE_RESOURCES") == NULL) {
        return;
    }
    const NSUInteger count = [table.expertBuffers count];
    for (NSUInteger base = 0; base < count; base += 64u) {
        const NSUInteger n = count - base < 64u ? count - base : 64u;
        __unsafe_unretained id<MTLResource> resources[64];
        for (NSUInteger i = 0; i < n; i++) {
            resources[i] = [table.expertBuffers objectAtIndex:base + i];
        }
        [enc useResources:resources count:n usage:MTLResourceUsageRead];
    }
}

static int ds4_gpu_encode_unary_f32_rows(
        id<MTLCommandBuffer>        cb,
        id<MTLComputePipelineState> pipeline,
        id<MTLBuffer>               src,
        NSUInteger                  src_off,
        id<MTLBuffer>               dst,
        NSUInteger                  dst_off,
        uint32_t                    width,
        uint32_t                    rows,
        int                         c4,
        float                       min,
        float                       max) {
    if (!cb || !pipeline || !src || !dst || width == 0 || rows == 0) return 0;
    if (c4 && (width & 3u) != 0) return 0;

    ds4_gpu_unary_args args = ds4_gpu_make_unary_rows_args(width, rows, c4, 0.0f, 0.0f);
    args.min = min;
    args.max = max;

    NSUInteger nth_max = pipeline.maxTotalThreadsPerThreadgroup;
    if (nth_max > 256u) nth_max = 256u;
    NSUInteger nth = (NSUInteger)args.ne00;
    if (nth > nth_max) nth = nth_max;
    if (nth == 0) nth = 1u;
    const NSUInteger nk0 = ((NSUInteger)args.ne00 + nth - 1u) / nth;

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:src offset:src_off atIndex:1];
    [enc setBuffer:dst offset:dst_off atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(nk0 * (NSUInteger)args.ne01,
                                          (NSUInteger)args.ne02,
                                          (NSUInteger)args.ne03)
         threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return 1;
}

static ds4_gpu_bin_args ds4_gpu_make_bin_rowwise_scalar_args(uint32_t width, uint32_t rows) {
    const uint64_t lhs_row_bytes = (uint64_t)width * sizeof(float);
    const uint64_t rhs_row_bytes = sizeof(float);
    return (ds4_gpu_bin_args) {
        .ne00 = (int32_t)width,
        .ne01 = (int32_t)rows,
        .ne02 = 1,
        .ne03 = 1,
        .nb00 = sizeof(float),
        .nb01 = lhs_row_bytes,
        .nb02 = (uint64_t)rows * lhs_row_bytes,
        .nb03 = (uint64_t)rows * lhs_row_bytes,
        .ne10 = 1,
        .ne11 = (int32_t)rows,
        .ne12 = 1,
        .ne13 = 1,
        .nb10 = sizeof(float),
        .nb11 = rhs_row_bytes,
        .nb12 = (uint64_t)rows * rhs_row_bytes,
        .nb13 = (uint64_t)rows * rhs_row_bytes,
        .ne0 = (int32_t)width,
        .ne1 = (int32_t)rows,
        .ne2 = 1,
        .ne3 = 1,
        .nb0 = sizeof(float),
        .nb1 = lhs_row_bytes,
        .nb2 = (uint64_t)rows * lhs_row_bytes,
        .nb3 = (uint64_t)rows * lhs_row_bytes,
        .offs = 0,
        .o1 = { 0 },
    };
}

static ds4_gpu_mul_mv_id_args ds4_gpu_make_mul_mv_id_args(
        uint32_t src0_cols,
        uint32_t src0_rows,
        uint32_t src0_experts,
        uint64_t src0_row_bytes,
        uint64_t src0_expert_bytes,
        uint32_t src1_expert_rows,
        uint32_t selected_experts,
        uint32_t n_tokens,
        uint32_t nr0) {
    const uint64_t src1_row_bytes = (uint64_t)src0_cols * sizeof(float);
    const uint64_t src0_blocks = src0_cols / 256u;
    const uint64_t src0_block_bytes = src0_blocks ? src0_row_bytes / src0_blocks : 1u;
    return (ds4_gpu_mul_mv_id_args) {
        .nei0 = (int32_t)selected_experts,
        .nei1 = (int32_t)n_tokens,
        .nbi1 = (uint64_t)selected_experts * sizeof(int32_t),
        .ne00 = (int32_t)src0_cols,
        .ne01 = (int32_t)src0_rows,
        .ne02 = (int32_t)src0_experts,
        .nb00 = src0_block_bytes,
        .nb01 = src0_row_bytes,
        .nb02 = src0_expert_bytes,
        .ne10 = (int32_t)src0_cols,
        .ne11 = (int32_t)src1_expert_rows,
        .ne12 = (int32_t)n_tokens,
        .ne13 = 1,
        .nb10 = sizeof(float),
        .nb11 = src1_row_bytes,
        .nb12 = (uint64_t)src1_expert_rows * src1_row_bytes,
        .ne0 = (int32_t)src0_rows,
        .ne1 = (int32_t)selected_experts,
        .nb1 = (uint64_t)src0_rows * sizeof(float),
        .nr0 = (int32_t)nr0,
        .tp_slot_mask = 0xffffffffu,
    };
}

static uint32_t ds4_gpu_routed_mv_nr0(uint32_t type) {
    switch (type) {
    case DS4_METAL_TENSOR_Q8_0:    return 2;
    case DS4_METAL_TENSOR_Q8_K:    return 2;
    case DS4_METAL_TENSOR_Q4_K:    return 2;
    case DS4_METAL_TENSOR_MXFP4:   return 2;
    case DS4_METAL_TENSOR_Q2_K:
    case DS4_METAL_TENSOR_IQ2_XXS: return 4;
    default:                       return 0;
    }
}

static NSUInteger ds4_gpu_routed_mv_smem(uint32_t type) {
    if (type == DS4_METAL_TENSOR_Q8_0) {
        return 32u * 2u * sizeof(float);
    }
    if (type == DS4_METAL_TENSOR_IQ2_XXS) {
        return 256u * sizeof(uint64_t) + 128u * sizeof(uint8_t);
    }
    if (type == DS4_METAL_TENSOR_MXFP4) {
        return 32u * sizeof(float);
    }
    return 0;
}

static NSUInteger ds4_gpu_routed_mv_nsg(uint32_t type) {
    return type == DS4_METAL_TENSOR_Q8_0 ? 4u : 2u;
}

static bool ds4_gpu_routed_mv_rows_per_group_is_nr0(uint32_t type) {
    return type == DS4_METAL_TENSOR_Q8_0;
}

static id<MTLComputePipelineState> ds4_gpu_routed_mv_pipeline(uint32_t type) {
    switch (type) {
    case DS4_METAL_TENSOR_Q8_0:
        return ds4_gpu_get_mul_mv_pipeline("kernel_mul_mv_id_q8_0_f32", 4);
    case DS4_METAL_TENSOR_Q8_K:
        return ds4_gpu_get_mul_mv_pipeline("kernel_mul_mv_id_q8_K_f32", 2);
    case DS4_METAL_TENSOR_IQ2_XXS: return g_moe_mul_mv_id_iq2_xxs_pipeline;
    case DS4_METAL_TENSOR_Q2_K:    return g_moe_mul_mv_id_q2_k_pipeline;
    case DS4_METAL_TENSOR_Q4_K:    return g_moe_mul_mv_id_q4_k_pipeline;
    case DS4_METAL_TENSOR_MXFP4:   return g_moe_mul_mv_id_mxfp4_pipeline;
    default:                       return nil;
    }
}

static int ds4_gpu_routed_mm_mpp_mask(void) {
    return ds4_gpu_mpp_available() ? 7 : 0;
}

static int ds4_gpu_encode_mul_mv_id_pair(
        id<MTLCommandBuffer>        cb,
        id<MTLComputePipelineState> pipeline,
        const ds4_gpu_mul_mv_id_args *args,
        id<MTLBuffer>               src0_a,
        NSUInteger                  src0_a_off,
        id<MTLBuffer>               src0_b,
        NSUInteger                  src0_b_off,
        id<MTLBuffer>               src1,
        NSUInteger                  src1_off,
        id<MTLBuffer>               dst_a,
        NSUInteger                  dst_a_off,
        id<MTLBuffer>               dst_b,
        NSUInteger                  dst_b_off,
        id<MTLBuffer>               ids,
        NSUInteger                  ids_off,
        NSUInteger                  threadgroup_bytes,
        NSUInteger                  nsg,
        bool                        rows_per_group_is_nr0) {
    if (!cb || !pipeline || !args || !src0_a || !src0_b || !src1 || !dst_a || !dst_b || !ids ||
        args->ne00 <= 0 || args->ne01 <= 0 || args->nei0 <= 0 || args->nei1 <= 0) {
        return 0;
    }

    const NSUInteger nr0 = (NSUInteger)args->nr0;
    const NSUInteger rows_per_group = rows_per_group_is_nr0 ? nr0 : nr0 * nsg;
    const NSUInteger row_groups = ((NSUInteger)args->ne01 + rows_per_group - 1u) / rows_per_group;
    const NSUInteger pairs = (NSUInteger)args->nei0 * (NSUInteger)args->nei1;

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:pipeline];
    [enc setBytes:args length:sizeof(*args) atIndex:0];
    [enc setBuffer:src0_a offset:src0_a_off atIndex:1];
    [enc setBuffer:src0_b offset:src0_b_off atIndex:2];
    [enc setBuffer:src1   offset:src1_off   atIndex:3];
    [enc setBuffer:dst_a  offset:dst_a_off  atIndex:4];
    [enc setBuffer:dst_b  offset:dst_b_off  atIndex:5];
    [enc setBuffer:ids    offset:ids_off    atIndex:6];
    if (threadgroup_bytes != 0) {
        [enc setThreadgroupMemoryLength:threadgroup_bytes atIndex:0];
    }
    [enc dispatchThreadgroups:MTLSizeMake(row_groups, 1, pairs)
         threadsPerThreadgroup:MTLSizeMake(32, nsg, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return 1;
}

static int ds4_gpu_encode_mul_mv_id_pair_swiglu(
        id<MTLCommandBuffer>        cb,
        id<MTLComputePipelineState> pipeline,
        const ds4_gpu_mul_mv_id_args *args,
        const ds4_gpu_core_moe_swiglu_weight_args *act,
        id<MTLBuffer>               src0_a,
        NSUInteger                  src0_a_off,
        id<MTLBuffer>               src0_b,
        NSUInteger                  src0_b_off,
        id<MTLBuffer>               src1,
        NSUInteger                  src1_off,
        id<MTLBuffer>               dst_a,
        NSUInteger                  dst_a_off,
        id<MTLBuffer>               dst_b,
        NSUInteger                  dst_b_off,
        id<MTLBuffer>               dst_mid,
        NSUInteger                  dst_mid_off,
        id<MTLBuffer>               ids,
        NSUInteger                  ids_off,
        id<MTLBuffer>               weights,
        NSUInteger                  weights_off,
        NSUInteger                  threadgroup_bytes,
        NSUInteger                  nsg,
        bool                        rows_per_group_is_nr0) {
    if (!cb || !pipeline || !args || !act ||
        !src0_a || !src0_b || !src1 || !dst_a || !dst_b || !dst_mid || !ids || !weights ||
        args->ne00 <= 0 || args->ne01 <= 0 || args->nei0 <= 0 || args->nei1 <= 0) {
        return 0;
    }

    const NSUInteger nr0 = (NSUInteger)args->nr0;
    const NSUInteger rows_per_group = rows_per_group_is_nr0 ? nr0 : nr0 * nsg;
    const NSUInteger row_groups = ((NSUInteger)args->ne01 + rows_per_group - 1u) / rows_per_group;
    const NSUInteger pairs = (NSUInteger)args->nei0 * (NSUInteger)args->nei1;

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:pipeline];
    [enc setBytes:args length:sizeof(*args) atIndex:0];
    [enc setBytes:act  length:sizeof(*act)  atIndex:1];
    [enc setBuffer:src0_a  offset:src0_a_off  atIndex:2];
    [enc setBuffer:src0_b  offset:src0_b_off  atIndex:3];
    [enc setBuffer:src1    offset:src1_off    atIndex:4];
    [enc setBuffer:dst_a   offset:dst_a_off   atIndex:5];
    [enc setBuffer:dst_b   offset:dst_b_off   atIndex:6];
    [enc setBuffer:dst_mid offset:dst_mid_off atIndex:7];
    [enc setBuffer:ids     offset:ids_off     atIndex:8];
    [enc setBuffer:weights offset:weights_off atIndex:9];
    if (threadgroup_bytes != 0) {
        [enc setThreadgroupMemoryLength:threadgroup_bytes atIndex:0];
    }
    [enc dispatchThreadgroups:MTLSizeMake(row_groups, 1, pairs)
         threadsPerThreadgroup:MTLSizeMake(32, nsg, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return 1;
}

static struct {
    bool                       pending;
    uint32_t                   rows;
    NSUInteger                 w_off, x_off, out_off;
    ds4_gpu_q8_0_matvec_args   args;
} g_routed_shared_down;
static id<MTLBuffer> g_routed_shared_w, g_routed_shared_x, g_routed_shared_out;

int ds4_gpu_routed_moe_shared_down_q8_0_rows_next(
        ds4_gpu_tensor       *shared_out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              in_dim,
        uint64_t              out_dim,
        const ds4_gpu_tensor *shared_mid,
        uint32_t              rows) {
    g_routed_shared_down.pending = false;
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!shared_out || !shared_mid || !model_map || (in_dim % 32u) != 0 || in_dim > UINT32_MAX ||
        out_dim == 0 || out_dim > UINT32_MAX || rows == 0u || rows > 8u) return 0;
    const ds4_gpu_mv_dispatch d = ds4_gpu_make_q8_0_mv_dispatch();
    if (ds4_gpu_q8_0_mv_nsg_for_k(d.nsg, in_dim) != 4 || d.nr0 != 2 || out_dim > 0xffffffu) return 0;
    if (rows > 1u && (out_dim > 65536u || g_rows_r8 || g_rows_r8_min_out != 0u ||
                      getenv("DS4_METAL_DISABLE_Q8_MV_TOK") != NULL ||
                      ds4_gpu_q8_rows_wins_at(rows, in_dim, out_dim))) return 0;
    const uint64_t row_bytes = in_dim / 32u * 34u, bytes = row_bytes * out_dim;
    if (weight_offset > model_size || bytes > model_size - weight_offset ||
        ds4_gpu_tensor_bytes(shared_mid) < (uint64_t)rows * in_dim * sizeof(float) ||
        ds4_gpu_tensor_bytes(shared_out) < (uint64_t)rows * out_dim * sizeof(float)) return 0;
    uint64_t inner = 0;
    id<MTLBuffer> w = ds4_gpu_wrap_model_range(model_map, model_size, weight_offset, bytes, &inner);
    id<MTLBuffer> x = ds4_gpu_tensor_buffer(shared_mid), out = ds4_gpu_tensor_buffer(shared_out);
    if (!w || !x || !out) return 0;
    g_routed_shared_w = w;
    g_routed_shared_down.w_off = (NSUInteger)inner;
    g_routed_shared_x = x;
    g_routed_shared_down.x_off = ds4_gpu_tensor_offset(shared_mid);
    g_routed_shared_out = out;
    g_routed_shared_down.out_off = ds4_gpu_tensor_offset(shared_out);
    g_routed_shared_down.args = ds4_gpu_make_q8_0_mv_args(in_dim, out_dim);
    g_routed_shared_down.args.nb01 = row_bytes;
    g_routed_shared_down.args.nr0 = d.nr0;
    g_routed_shared_down.rows = rows;
    g_routed_shared_down.pending = true;
    return 1;
}

int ds4_gpu_routed_moe_shared_down_q8_0_next(
        ds4_gpu_tensor       *shared_out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              in_dim,
        uint64_t              out_dim,
        const ds4_gpu_tensor *shared_mid) {
    return ds4_gpu_routed_moe_shared_down_q8_0_rows_next(shared_out, model_map, model_size, weight_offset,
                                                         in_dim, out_dim, shared_mid, 1u);
}

static int ds4_gpu_encode_mul_mv_id_pair_swiglu_shared_q8_0(
        id<MTLCommandBuffer>        cb,
        id<MTLComputePipelineState> pipeline,
        const ds4_gpu_mul_mv_id_args *args,
        const ds4_gpu_core_moe_swiglu_weight_args *act,
        id<MTLBuffer>               src0_a,
        NSUInteger                  src0_a_off,
        id<MTLBuffer>               src0_b,
        NSUInteger                  src0_b_off,
        id<MTLBuffer>               src1,
        NSUInteger                  src1_off,
        id<MTLBuffer>               dst_a,
        NSUInteger                  dst_a_off,
        id<MTLBuffer>               dst_b,
        NSUInteger                  dst_b_off,
        id<MTLBuffer>               dst_mid,
        NSUInteger                  dst_mid_off,
        id<MTLBuffer>               ids,
        NSUInteger                  ids_off,
        id<MTLBuffer>               weights,
        NSUInteger                  weights_off,
        NSUInteger                  threadgroup_bytes,
        NSUInteger                  nsg) {
    if (!cb || !pipeline || !args || !act || !g_routed_shared_w || !g_routed_shared_x || !g_routed_shared_out ||
        !src0_a || !src0_b || !src1 || !dst_a || !dst_b || !dst_mid || !ids || !weights ||
        args->ne00 <= 0 || args->ne01 <= 0 || args->nei0 <= 0 || args->nei1 <= 0) {
        return 0;
    }
    const NSUInteger rows_per_group = (NSUInteger)args->nr0 * nsg;
    const NSUInteger row_groups = ((NSUInteger)args->ne01 + rows_per_group - 1u) / rows_per_group;
    const NSUInteger pairs = (NSUInteger)args->nei0 * (NSUInteger)args->nei1;
    const NSUInteger shared_groups = ((NSUInteger)g_routed_shared_down.args.ne01 +
                                      (NSUInteger)g_routed_shared_down.args.nr0 - 1u) /
                                     (NSUInteger)g_routed_shared_down.args.nr0;
    const NSUInteger shared_slices = (shared_groups + row_groups - 1u) / row_groups;
    const NSUInteger shared_smem = (NSUInteger)g_routed_shared_down.args.nr0 * 32u * sizeof(float) *
                                   (NSUInteger)g_routed_shared_down.rows;

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:pipeline];
    [enc setBytes:args length:sizeof(*args) atIndex:0];
    [enc setBytes:act  length:sizeof(*act)  atIndex:1];
    [enc setBuffer:src0_a  offset:src0_a_off  atIndex:2];
    [enc setBuffer:src0_b  offset:src0_b_off  atIndex:3];
    [enc setBuffer:src1    offset:src1_off    atIndex:4];
    [enc setBuffer:dst_a   offset:dst_a_off   atIndex:5];
    [enc setBuffer:dst_b   offset:dst_b_off   atIndex:6];
    [enc setBuffer:dst_mid offset:dst_mid_off atIndex:7];
    [enc setBuffer:ids     offset:ids_off     atIndex:8];
    [enc setBuffer:weights offset:weights_off atIndex:9];
    [enc setBytes:&g_routed_shared_down.args length:sizeof(g_routed_shared_down.args) atIndex:10];
    [enc setBuffer:g_routed_shared_w   offset:g_routed_shared_down.w_off   atIndex:11];
    [enc setBuffer:g_routed_shared_x   offset:g_routed_shared_down.x_off   atIndex:12];
    [enc setBuffer:g_routed_shared_out offset:g_routed_shared_down.out_off atIndex:13];
    [enc setThreadgroupMemoryLength:MAX(threadgroup_bytes, shared_smem) atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(row_groups, 1, pairs + shared_slices)
         threadsPerThreadgroup:MTLSizeMake(32, nsg, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    g_routed_shared_w = g_routed_shared_x = g_routed_shared_out = nil;
    static bool said[2];
    const bool many = g_routed_shared_down.rows > 1u;
    if (!said[many]) {
        said[many] = true;
        fprintf(stderr, "ds4: the shared expert's down runs in the routed pair's dispatch (%u rows past %u pairs%s)\n",
                (unsigned)g_routed_shared_down.args.ne01, (unsigned)pairs, many ? ", verify rows" : "");
    }
    return 1;
}

static int ds4_gpu_encode_mul_mv_table_q4_pair_swiglu(
        id<MTLCommandBuffer>        cb,
        id<MTLComputePipelineState> pipeline,
        const ds4_gpu_mul_mv_id_args *args,
        const ds4_gpu_core_moe_swiglu_weight_args *act,
        DS4MetalQ4ExpertTable      *gate_table,
        DS4MetalQ4ExpertTable      *up_table,
        id<MTLBuffer>               src1,
        NSUInteger                  src1_off,
        id<MTLBuffer>               dst_a,
        NSUInteger                  dst_a_off,
        id<MTLBuffer>               dst_b,
        NSUInteger                  dst_b_off,
        id<MTLBuffer>               dst_mid,
        NSUInteger                  dst_mid_off,
        id<MTLBuffer>               ids,
        NSUInteger                  ids_off,
        id<MTLBuffer>               weights,
        NSUInteger                  weights_off,
        NSUInteger                  threadgroup_bytes,
        NSUInteger                  nsg,
        bool                        rows_per_group_is_nr0,
        bool                        queue_residency) {
    if (!cb || !pipeline || !args || !act || !gate_table || !up_table ||
        !gate_table.argumentBuffer || !up_table.argumentBuffer ||
        !src1 || !dst_a || !dst_b || !dst_mid || !ids || !weights ||
        args->ne00 <= 0 || args->ne01 <= 0 || args->nei0 != 6 || args->nei1 <= 0 ||
        args->ne02 <= 0 || args->ne02 > 384) {
        return 0;
    }

    const NSUInteger nr0 = (NSUInteger)args->nr0;
    const NSUInteger rows_per_group = rows_per_group_is_nr0 ? nr0 : nr0 * nsg;
    const NSUInteger row_groups = ((NSUInteger)args->ne01 + rows_per_group - 1u) / rows_per_group;
    const NSUInteger pairs = (NSUInteger)args->nei0 * (NSUInteger)args->nei1;

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:pipeline];
    [enc setBytes:args length:sizeof(*args) atIndex:0];
    [enc setBytes:act  length:sizeof(*act)  atIndex:1];
    [enc setBuffer:gate_table.argumentBuffer offset:0 atIndex:2];
    [enc setBuffer:up_table.argumentBuffer   offset:0 atIndex:3];
    [enc setBuffer:src1    offset:src1_off    atIndex:4];
    [enc setBuffer:dst_a   offset:dst_a_off   atIndex:5];
    [enc setBuffer:dst_b   offset:dst_b_off   atIndex:6];
    [enc setBuffer:dst_mid offset:dst_mid_off atIndex:7];
    [enc setBuffer:ids     offset:ids_off     atIndex:8];
    [enc setBuffer:weights offset:weights_off atIndex:9];
    if (!ds4_gpu_bind_q4_expert_table_anchors(enc, gate_table, 10, 6) ||
        !ds4_gpu_bind_q4_expert_table_anchors(enc, up_table, 16, 6)) {
        ds4_gpu_end_compute_encoder(cb, enc);
        return 0;
    }
    ds4_gpu_use_q4_expert_table_resources(cb, enc, gate_table, queue_residency);
    ds4_gpu_use_q4_expert_table_resources(cb, enc, up_table, queue_residency);
    if (threadgroup_bytes != 0) {
        [enc setThreadgroupMemoryLength:threadgroup_bytes atIndex:0];
    }
    [enc dispatchThreadgroups:MTLSizeMake(row_groups, 1, pairs)
         threadsPerThreadgroup:MTLSizeMake(32, nsg, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return 1;
}

static int ds4_gpu_encode_mul_mv_addr_q4_pair_swiglu(
        id<MTLCommandBuffer>        cb,
        id<MTLComputePipelineState> pipeline,
        const ds4_gpu_mul_mv_id_args *args,
        const ds4_gpu_core_moe_swiglu_weight_args *act,
        DS4MetalQ4ExpertTable      *gate_table,
        DS4MetalQ4ExpertTable      *up_table,
        id<MTLBuffer>               src1,
        NSUInteger                  src1_off,
        id<MTLBuffer>               dst_a,
        NSUInteger                  dst_a_off,
        id<MTLBuffer>               dst_b,
        NSUInteger                  dst_b_off,
        id<MTLBuffer>               dst_mid,
        NSUInteger                  dst_mid_off,
        id<MTLBuffer>               ids,
        NSUInteger                  ids_off,
        id<MTLBuffer>               weights,
        NSUInteger                  weights_off,
        NSUInteger                  threadgroup_bytes,
        NSUInteger                  nsg,
        bool                        rows_per_group_is_nr0) {
    if (!cb || !pipeline || !args || !act || !gate_table || !up_table ||
        !gate_table.addressBuffer || !up_table.addressBuffer ||
        !src1 || !dst_a || !dst_b || !dst_mid || !ids || !weights ||
        args->ne00 <= 0 || args->ne01 <= 0 || args->nei0 != 6 || args->nei1 <= 0 ||
        args->ne02 <= 0 || args->ne02 > 384) {
        return 0;
    }

    const NSUInteger nr0 = (NSUInteger)args->nr0;
    const NSUInteger rows_per_group = rows_per_group_is_nr0 ? nr0 : nr0 * nsg;
    const NSUInteger row_groups = ((NSUInteger)args->ne01 + rows_per_group - 1u) / rows_per_group;
    const NSUInteger pairs = (NSUInteger)args->nei0 * (NSUInteger)args->nei1;

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:pipeline];
    [enc setBytes:args length:sizeof(*args) atIndex:0];
    [enc setBytes:act  length:sizeof(*act)  atIndex:1];
    [enc setBuffer:gate_table.addressBuffer offset:0 atIndex:2];
    [enc setBuffer:up_table.addressBuffer   offset:0 atIndex:3];
    [enc setBuffer:src1    offset:src1_off    atIndex:4];
    [enc setBuffer:dst_a   offset:dst_a_off   atIndex:5];
    [enc setBuffer:dst_b   offset:dst_b_off   atIndex:6];
    [enc setBuffer:dst_mid offset:dst_mid_off atIndex:7];
    [enc setBuffer:ids     offset:ids_off     atIndex:8];
    [enc setBuffer:weights offset:weights_off atIndex:9];
    if (!ds4_gpu_bind_q4_expert_table_anchors(enc, gate_table, 10, 6) ||
        !ds4_gpu_bind_q4_expert_table_anchors(enc, up_table, 16, 6)) {
        ds4_gpu_end_compute_encoder(cb, enc);
        return 0;
    }
    if (getenv("DS4_METAL_Q4_ADDR_USE_RESOURCES") != NULL) {
        ds4_gpu_use_q4_expert_table_resources(cb, enc, gate_table, false);
        ds4_gpu_use_q4_expert_table_resources(cb, enc, up_table, false);
    }
    if (threadgroup_bytes != 0) {
        [enc setThreadgroupMemoryLength:threadgroup_bytes atIndex:0];
    }
    [enc dispatchThreadgroups:MTLSizeMake(row_groups, 1, pairs)
         threadsPerThreadgroup:MTLSizeMake(32, nsg, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return 1;
}

static int ds4_gpu_encode_mul_mv_table_q4_sum6(
        id<MTLCommandBuffer>        cb,
        id<MTLComputePipelineState> pipeline,
        const ds4_gpu_mul_mv_id_args *args,
        DS4MetalQ4ExpertTable      *table,
        id<MTLBuffer>               src1,
        NSUInteger                  src1_off,
        id<MTLBuffer>               dst,
        NSUInteger                  dst_off,
        id<MTLBuffer>               ids,
        NSUInteger                  ids_off,
        NSUInteger                  threadgroup_bytes,
        NSUInteger                  nsg,
        bool                        queue_residency) {
    if (!cb || !pipeline || !args || !table || !table.argumentBuffer ||
        !src1 || !dst || !ids ||
        args->ne00 <= 0 || args->ne01 <= 0 || args->nei0 != 6 || args->nei1 <= 0 ||
        args->ne02 <= 0 || args->ne02 > 384) {
        return 0;
    }

    const NSUInteger rows_per_group = (NSUInteger)args->nr0 * nsg;
    const NSUInteger row_groups = ((NSUInteger)args->ne01 + rows_per_group - 1u) / rows_per_group;

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:pipeline];
    [enc setBytes:args length:sizeof(*args) atIndex:0];
    [enc setBuffer:table.argumentBuffer offset:0 atIndex:1];
    [enc setBuffer:src1 offset:src1_off atIndex:2];
    [enc setBuffer:dst  offset:dst_off  atIndex:3];
    [enc setBuffer:ids  offset:ids_off  atIndex:4];
    if (!ds4_gpu_bind_q4_expert_table_anchors(enc, table, 5, 6)) {
        ds4_gpu_end_compute_encoder(cb, enc);
        return 0;
    }
    ds4_gpu_use_q4_expert_table_resources(cb, enc, table, queue_residency);
    if (threadgroup_bytes != 0) {
        [enc setThreadgroupMemoryLength:threadgroup_bytes atIndex:0];
    }
    [enc dispatchThreadgroups:MTLSizeMake(row_groups, (NSUInteger)args->nei1, 1)
         threadsPerThreadgroup:MTLSizeMake(32, nsg, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return 1;
}

static int ds4_gpu_encode_mul_mv_addr_q4_sum6(
        id<MTLCommandBuffer>        cb,
        id<MTLComputePipelineState> pipeline,
        const ds4_gpu_mul_mv_id_args *args,
        DS4MetalQ4ExpertTable      *table,
        id<MTLBuffer>               src1,
        NSUInteger                  src1_off,
        id<MTLBuffer>               dst,
        NSUInteger                  dst_off,
        id<MTLBuffer>               ids,
        NSUInteger                  ids_off,
        NSUInteger                  threadgroup_bytes,
        NSUInteger                  nsg) {
    if (!cb || !pipeline || !args || !table || !table.addressBuffer ||
        !src1 || !dst || !ids ||
        args->ne00 <= 0 || args->ne01 <= 0 || args->nei0 != 6 || args->nei1 <= 0 ||
        args->ne02 <= 0 || args->ne02 > 384) {
        return 0;
    }

    const NSUInteger rows_per_group = (NSUInteger)args->nr0 * nsg;
    const NSUInteger row_groups = ((NSUInteger)args->ne01 + rows_per_group - 1u) / rows_per_group;

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:pipeline];
    [enc setBytes:args length:sizeof(*args) atIndex:0];
    [enc setBuffer:table.addressBuffer offset:0 atIndex:1];
    [enc setBuffer:src1 offset:src1_off atIndex:2];
    [enc setBuffer:dst  offset:dst_off  atIndex:3];
    [enc setBuffer:ids  offset:ids_off  atIndex:4];
    if (!ds4_gpu_bind_q4_expert_table_anchors(enc, table, 5, 6)) {
        ds4_gpu_end_compute_encoder(cb, enc);
        return 0;
    }
    if (getenv("DS4_METAL_Q4_ADDR_USE_RESOURCES") != NULL) {
        ds4_gpu_use_q4_expert_table_resources(cb, enc, table, false);
    }
    if (threadgroup_bytes != 0) {
        [enc setThreadgroupMemoryLength:threadgroup_bytes atIndex:0];
    }
    [enc dispatchThreadgroups:MTLSizeMake(row_groups, (NSUInteger)args->nei1, 1)
         threadsPerThreadgroup:MTLSizeMake(32, nsg, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return 1;
}

static uint32_t ds4_gpu_q4_expert_group_size(uint32_t n_total_expert) {
    uint32_t group_size = 32;
    const char *env = getenv("DS4_METAL_Q4_EXPERT_GROUP_SIZE");
    if (env && env[0]) {
        char *end = NULL;
        unsigned long v = strtoul(env, &end, 10);
        if (end != env && *end == '\0' && v > 0 && v <= UINT32_MAX) {
            group_size = (uint32_t)v;
        }
    }
    if (group_size == 0) group_size = 1;
    if (group_size > n_total_expert) group_size = n_total_expert;
    return group_size;
}

static int ds4_gpu_encode_mul_mv_group_q4_pair_swiglu(
        id<MTLCommandBuffer>        cb,
        id<MTLComputePipelineState> pipeline,
        const ds4_gpu_mul_mv_id_args *args,
        const ds4_gpu_core_moe_swiglu_weight_args *act,
        const ds4_gpu_moe_expert_group_args *group,
        id<MTLBuffer>               src0_a,
        NSUInteger                  src0_a_off,
        id<MTLBuffer>               src0_b,
        NSUInteger                  src0_b_off,
        id<MTLBuffer>               src1,
        NSUInteger                  src1_off,
        id<MTLBuffer>               dst_a,
        NSUInteger                  dst_a_off,
        id<MTLBuffer>               dst_b,
        NSUInteger                  dst_b_off,
        id<MTLBuffer>               dst_mid,
        NSUInteger                  dst_mid_off,
        id<MTLBuffer>               ids,
        NSUInteger                  ids_off,
        id<MTLBuffer>               weights,
        NSUInteger                  weights_off,
        NSUInteger                  threadgroup_bytes,
        NSUInteger                  nsg,
        bool                        rows_per_group_is_nr0) {
    if (!cb || !pipeline || !args || !act || !group ||
        !src0_a || !src0_b || !src1 || !dst_a || !dst_b || !dst_mid || !ids || !weights ||
        args->ne00 <= 0 || args->ne01 <= 0 || args->nei0 <= 0 || args->nei1 <= 0 ||
        group->expert_count == 0) {
        return 0;
    }

    const NSUInteger nr0 = (NSUInteger)args->nr0;
    const NSUInteger rows_per_group = rows_per_group_is_nr0 ? nr0 : nr0 * nsg;
    const NSUInteger row_groups = ((NSUInteger)args->ne01 + rows_per_group - 1u) / rows_per_group;
    const NSUInteger pairs = (NSUInteger)args->nei0 * (NSUInteger)args->nei1;

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:pipeline];
    [enc setBytes:args  length:sizeof(*args)  atIndex:0];
    [enc setBytes:act   length:sizeof(*act)   atIndex:1];
    [enc setBytes:group length:sizeof(*group) atIndex:2];
    [enc setBuffer:src0_a  offset:src0_a_off  atIndex:3];
    [enc setBuffer:src0_b  offset:src0_b_off  atIndex:4];
    [enc setBuffer:src1    offset:src1_off    atIndex:5];
    [enc setBuffer:dst_a   offset:dst_a_off   atIndex:6];
    [enc setBuffer:dst_b   offset:dst_b_off   atIndex:7];
    [enc setBuffer:dst_mid offset:dst_mid_off atIndex:8];
    [enc setBuffer:ids     offset:ids_off     atIndex:9];
    [enc setBuffer:weights offset:weights_off atIndex:10];
    if (threadgroup_bytes != 0) {
        [enc setThreadgroupMemoryLength:threadgroup_bytes atIndex:0];
    }
    [enc dispatchThreadgroups:MTLSizeMake(row_groups, 1, pairs)
         threadsPerThreadgroup:MTLSizeMake(32, nsg, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return 1;
}

static int ds4_gpu_encode_mul_mv_group_q4_sum6(
        id<MTLCommandBuffer>        cb,
        id<MTLComputePipelineState> pipeline,
        const ds4_gpu_mul_mv_id_args *args,
        const ds4_gpu_moe_expert_group_args *group,
        id<MTLBuffer>               src0,
        NSUInteger                  src0_off,
        id<MTLBuffer>               src1,
        NSUInteger                  src1_off,
        id<MTLBuffer>               dst,
        NSUInteger                  dst_off,
        id<MTLBuffer>               ids,
        NSUInteger                  ids_off,
        NSUInteger                  threadgroup_bytes,
        NSUInteger                  nsg) {
    if (!cb || !pipeline || !args || !group || !src0 || !src1 || !dst || !ids ||
        args->ne00 <= 0 || args->ne01 <= 0 || args->nei0 != 6 || args->nei1 <= 0 ||
        group->expert_count == 0) {
        return 0;
    }

    const NSUInteger rows_per_group = (NSUInteger)args->nr0 * nsg;
    const NSUInteger row_groups = ((NSUInteger)args->ne01 + rows_per_group - 1u) / rows_per_group;

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:pipeline];
    [enc setBytes:args  length:sizeof(*args)  atIndex:0];
    [enc setBytes:group length:sizeof(*group) atIndex:1];
    [enc setBuffer:src0 offset:src0_off atIndex:2];
    [enc setBuffer:src1 offset:src1_off atIndex:3];
    [enc setBuffer:dst  offset:dst_off  atIndex:4];
    [enc setBuffer:ids  offset:ids_off  atIndex:5];
    if (threadgroup_bytes != 0) {
        [enc setThreadgroupMemoryLength:threadgroup_bytes atIndex:0];
    }
    [enc dispatchThreadgroups:MTLSizeMake(row_groups, (NSUInteger)args->nei1, 1)
         threadsPerThreadgroup:MTLSizeMake(32, nsg, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return 1;
}

static int ds4_gpu_encode_mul_mv_id_sum6(
        id<MTLCommandBuffer>        cb,
        id<MTLComputePipelineState> pipeline,
        const ds4_gpu_mul_mv_id_args *args,
        id<MTLBuffer>               src0,
        NSUInteger                  src0_off,
        id<MTLBuffer>               src1,
        NSUInteger                  src1_off,
        id<MTLBuffer>               dst,
        NSUInteger                  dst_off,
        id<MTLBuffer>               ids,
        NSUInteger                  ids_off,
        id<MTLBuffer>               add_in,
        NSUInteger                  add_in_off,
        NSUInteger                  threadgroup_bytes,
        NSUInteger                  nsg) {
    if (!cb || !pipeline || !args || !src0 || !src1 || !dst || !ids ||
        args->ne00 <= 0 || args->ne01 <= 0 ||
        args->nei0 <= 0 || args->nei0 > 8 || args->nei1 <= 0) {
        return 0;
    }

    const NSUInteger rows_per_group = (NSUInteger)args->nr0 * nsg;
    const NSUInteger row_groups = ((NSUInteger)args->ne01 + rows_per_group - 1u) / rows_per_group;

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:pipeline];
    [enc setBytes:args length:sizeof(*args) atIndex:0];
    [enc setBuffer:src0 offset:src0_off atIndex:1];
    [enc setBuffer:src1 offset:src1_off atIndex:2];
    [enc setBuffer:dst  offset:dst_off  atIndex:3];
    [enc setBuffer:ids  offset:ids_off  atIndex:4];
    [enc setBuffer:(add_in ? add_in : dst) offset:(add_in ? add_in_off : dst_off) atIndex:5];
    if (threadgroup_bytes != 0) {
        [enc setThreadgroupMemoryLength:threadgroup_bytes atIndex:0];
    }
    [enc dispatchThreadgroups:MTLSizeMake(row_groups, (NSUInteger)args->nei1, 1)
         threadsPerThreadgroup:MTLSizeMake(32, nsg, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return 1;
}

static int ds4_gpu_encode_mul_mv_id_slot_sum(
        id<MTLCommandBuffer>        cb,
        id<MTLComputePipelineState> pipeline,
        const ds4_gpu_mul_mv_id_args *args,
        id<MTLBuffer>               src0,
        NSUInteger                  src0_off,
        id<MTLBuffer>               src1,
        NSUInteger                  src1_off,
        id<MTLBuffer>               dst,
        NSUInteger                  dst_off,
        id<MTLBuffer>               ids,
        NSUInteger                  ids_off,
        id<MTLBuffer>               add_in,
        NSUInteger                  add_in_off) {
    if (!cb || !pipeline || !args || !src0 || !src1 || !dst || !ids ||
        args->ne00 <= 0 || args->ne01 <= 0 || args->nr0 <= 0 ||
        args->nei0 <= 0 || args->nei0 > 8 || args->nei1 <= 0) {
        return 0;
    }

    const NSUInteger rows_per_group = (NSUInteger)args->nr0;
    const NSUInteger row_groups = ((NSUInteger)args->ne01 + rows_per_group - 1u) / rows_per_group;

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:pipeline];
    [enc setBytes:args length:sizeof(*args) atIndex:0];
    [enc setBuffer:src0 offset:src0_off atIndex:1];
    [enc setBuffer:src1 offset:src1_off atIndex:2];
    [enc setBuffer:dst  offset:dst_off  atIndex:3];
    [enc setBuffer:ids  offset:ids_off  atIndex:4];
    [enc setBuffer:(add_in ? add_in : dst) offset:(add_in ? add_in_off : dst_off) atIndex:5];
    [enc setThreadgroupMemoryLength:(NSUInteger)args->nei0 * rows_per_group * sizeof(float) atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(row_groups, (NSUInteger)args->nei1, 1)
         threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)args->nei0, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return 1;
}

static int ds4_gpu_encode_q4_gather_slots6(
        id<MTLCommandBuffer>        cb,
        id<MTLComputePipelineState> pipeline,
        const ds4_gpu_q4_gather_slots6_args *args,
        __unsafe_unretained id<MTLBuffer> src_groups[6],
        const NSUInteger            src_group_offsets[6],
        id<MTLBuffer>               ids,
        NSUInteger                  ids_off,
        id<MTLBuffer>               dst,
        NSUInteger                  dst_off) {
    if (!cb || !pipeline || !args || !src_groups || !src_group_offsets || !ids || !dst ||
        args->expert_bytes == 0 || (args->expert_bytes & 15u) != 0 ||
        args->group_size == 0 || args->n_slots == 0 || args->n_slots > 6) {
        return 0;
    }
    for (uint32_t i = 0; i < 6; i++) {
        if (!src_groups[i]) return 0;
    }

    const uint64_t chunks = args->expert_bytes >> 4;
    if (chunks == 0 || chunks > NSUIntegerMax) return 0;

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:pipeline];
    [enc setBytes:args length:sizeof(*args) atIndex:0];
    for (uint32_t i = 0; i < 6; i++) {
        [enc setBuffer:src_groups[i] offset:src_group_offsets[i] atIndex:1 + i];
    }
    [enc setBuffer:ids offset:ids_off atIndex:7];
    [enc setBuffer:dst offset:dst_off atIndex:8];
    const NSUInteger threads = 256u;
    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)chunks + threads - 1u) / threads,
                                          (NSUInteger)args->n_slots,
                                          1)
         threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return 1;
}

static int ds4_gpu_encode_mul_mv_slots6_pair_swiglu(
        id<MTLCommandBuffer>        cb,
        id<MTLComputePipelineState> pipeline,
        const ds4_gpu_mul_mv_id_args *args,
        const ds4_gpu_core_moe_swiglu_weight_args *act,
        __unsafe_unretained id<MTLBuffer> src0_a[6],
        const NSUInteger            src0_a_off[6],
        __unsafe_unretained id<MTLBuffer> src0_b[6],
        const NSUInteger            src0_b_off[6],
        id<MTLBuffer>               src1,
        NSUInteger                  src1_off,
        id<MTLBuffer>               dst_a,
        NSUInteger                  dst_a_off,
        id<MTLBuffer>               dst_b,
        NSUInteger                  dst_b_off,
        id<MTLBuffer>               dst_mid,
        NSUInteger                  dst_mid_off,
        id<MTLBuffer>               weights,
        NSUInteger                  weights_off,
        NSUInteger                  threadgroup_bytes,
        NSUInteger                  nsg,
        bool                        rows_per_group_is_nr0) {
    if (!cb || !pipeline || !args || !act || !src0_a || !src0_a_off || !src0_b || !src0_b_off ||
        !src1 || !dst_a || !dst_b || !dst_mid || !weights ||
        args->ne00 <= 0 || args->ne01 <= 0 || args->nei0 != 6 || args->nei1 <= 0) {
        return 0;
    }
    for (uint32_t i = 0; i < 6; i++) {
        if (!src0_a[i] || !src0_b[i]) return 0;
    }

    const NSUInteger nr0 = (NSUInteger)args->nr0;
    const NSUInteger rows_per_group = rows_per_group_is_nr0 ? nr0 : nr0 * nsg;
    const NSUInteger row_groups = ((NSUInteger)args->ne01 + rows_per_group - 1u) / rows_per_group;
    const NSUInteger pairs = (NSUInteger)args->nei0 * (NSUInteger)args->nei1;

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:pipeline];
    [enc setBytes:args length:sizeof(*args) atIndex:0];
    [enc setBytes:act  length:sizeof(*act)  atIndex:1];
    for (uint32_t i = 0; i < 6; i++) {
        [enc setBuffer:src0_a[i] offset:src0_a_off[i] atIndex:2 + i];
    }
    for (uint32_t i = 0; i < 6; i++) {
        [enc setBuffer:src0_b[i] offset:src0_b_off[i] atIndex:8 + i];
    }
    [enc setBuffer:src1    offset:src1_off    atIndex:14];
    [enc setBuffer:dst_a   offset:dst_a_off   atIndex:15];
    [enc setBuffer:dst_b   offset:dst_b_off   atIndex:16];
    [enc setBuffer:dst_mid offset:dst_mid_off atIndex:17];
    [enc setBuffer:weights offset:weights_off atIndex:18];
    if (threadgroup_bytes != 0) {
        [enc setThreadgroupMemoryLength:threadgroup_bytes atIndex:0];
    }
    [enc dispatchThreadgroups:MTLSizeMake(row_groups, 1, pairs)
         threadsPerThreadgroup:MTLSizeMake(32, nsg, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return 1;
}

static int ds4_gpu_encode_mul_mv_slots6_sum6(
        id<MTLCommandBuffer>        cb,
        id<MTLComputePipelineState> pipeline,
        const ds4_gpu_mul_mv_id_args *args,
        __unsafe_unretained id<MTLBuffer> src0[6],
        const NSUInteger            src0_off[6],
        id<MTLBuffer>               src1,
        NSUInteger                  src1_off,
        id<MTLBuffer>               dst,
        NSUInteger                  dst_off,
        NSUInteger                  threadgroup_bytes,
        NSUInteger                  nsg) {
    if (!cb || !pipeline || !args || !src0 || !src0_off || !src1 || !dst ||
        args->ne00 <= 0 || args->ne01 <= 0 || args->nei0 != 6 || args->nei1 <= 0) {
        return 0;
    }
    for (uint32_t i = 0; i < 6; i++) {
        if (!src0[i]) return 0;
    }

    const NSUInteger rows_per_group = (NSUInteger)args->nr0 * nsg;
    const NSUInteger row_groups = ((NSUInteger)args->ne01 + rows_per_group - 1u) / rows_per_group;

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:pipeline];
    [enc setBytes:args length:sizeof(*args) atIndex:0];
    for (uint32_t i = 0; i < 6; i++) {
        [enc setBuffer:src0[i] offset:src0_off[i] atIndex:1 + i];
    }
    [enc setBuffer:src1 offset:src1_off atIndex:7];
    [enc setBuffer:dst  offset:dst_off  atIndex:8];
    if (threadgroup_bytes != 0) {
        [enc setThreadgroupMemoryLength:threadgroup_bytes atIndex:0];
    }
    [enc dispatchThreadgroups:MTLSizeMake(row_groups, (NSUInteger)args->nei1, 1)
         threadsPerThreadgroup:MTLSizeMake(32, nsg, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return 1;
}

static int ds4_gpu_encode_mul_mv_group6_pair_swiglu(
        id<MTLCommandBuffer>        cb,
        id<MTLComputePipelineState> pipeline,
        const ds4_gpu_mul_mv_id_args *args,
        const ds4_gpu_core_moe_swiglu_weight_args *act,
        __unsafe_unretained id<MTLBuffer> src0_a[6],
        const NSUInteger            src0_a_off[6],
        __unsafe_unretained id<MTLBuffer> src0_b[6],
        const NSUInteger            src0_b_off[6],
        id<MTLBuffer>               src1,
        NSUInteger                  src1_off,
        id<MTLBuffer>               dst_a,
        NSUInteger                  dst_a_off,
        id<MTLBuffer>               dst_b,
        NSUInteger                  dst_b_off,
        id<MTLBuffer>               dst_mid,
        NSUInteger                  dst_mid_off,
        id<MTLBuffer>               ids,
        NSUInteger                  ids_off,
        id<MTLBuffer>               weights,
        NSUInteger                  weights_off,
        NSUInteger                  threadgroup_bytes,
        NSUInteger                  nsg,
        bool                        rows_per_group_is_nr0) {
    if (!cb || !pipeline || !args || !act || !src0_a || !src0_a_off || !src0_b || !src0_b_off ||
        !src1 || !dst_a || !dst_b || !dst_mid || !ids || !weights ||
        args->ne00 <= 0 || args->ne01 <= 0 || args->nei0 != 6 || args->nei1 <= 0 ||
        args->ne02 != 384) {
        return 0;
    }
    for (uint32_t i = 0; i < 6; i++) {
        if (!src0_a[i] || !src0_b[i]) return 0;
    }

    const NSUInteger nr0 = (NSUInteger)args->nr0;
    const NSUInteger rows_per_group = rows_per_group_is_nr0 ? nr0 : nr0 * nsg;
    const NSUInteger row_groups = ((NSUInteger)args->ne01 + rows_per_group - 1u) / rows_per_group;
    const NSUInteger pairs = (NSUInteger)args->nei0 * (NSUInteger)args->nei1;

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:pipeline];
    [enc setBytes:args length:sizeof(*args) atIndex:0];
    [enc setBytes:act  length:sizeof(*act)  atIndex:1];
    for (uint32_t i = 0; i < 6; i++) {
        [enc setBuffer:src0_a[i] offset:src0_a_off[i] atIndex:2 + i];
    }
    for (uint32_t i = 0; i < 6; i++) {
        [enc setBuffer:src0_b[i] offset:src0_b_off[i] atIndex:8 + i];
    }
    [enc setBuffer:src1    offset:src1_off    atIndex:14];
    [enc setBuffer:dst_a   offset:dst_a_off   atIndex:15];
    [enc setBuffer:dst_b   offset:dst_b_off   atIndex:16];
    [enc setBuffer:dst_mid offset:dst_mid_off atIndex:17];
    [enc setBuffer:ids     offset:ids_off     atIndex:18];
    [enc setBuffer:weights offset:weights_off atIndex:19];
    if (threadgroup_bytes != 0) {
        [enc setThreadgroupMemoryLength:threadgroup_bytes atIndex:0];
    }
    [enc dispatchThreadgroups:MTLSizeMake(row_groups, 1, pairs)
         threadsPerThreadgroup:MTLSizeMake(32, nsg, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return 1;
}

static int ds4_gpu_encode_mul_mv_group6_sum6(
        id<MTLCommandBuffer>        cb,
        id<MTLComputePipelineState> pipeline,
        const ds4_gpu_mul_mv_id_args *args,
        __unsafe_unretained id<MTLBuffer> src0[6],
        const NSUInteger            src0_off[6],
        id<MTLBuffer>               src1,
        NSUInteger                  src1_off,
        id<MTLBuffer>               dst,
        NSUInteger                  dst_off,
        id<MTLBuffer>               ids,
        NSUInteger                  ids_off,
        NSUInteger                  threadgroup_bytes,
        NSUInteger                  nsg) {
    if (!cb || !pipeline || !args || !src0 || !src0_off || !src1 || !dst || !ids ||
        args->ne00 <= 0 || args->ne01 <= 0 || args->nei0 != 6 || args->nei1 <= 0 ||
        args->ne02 != 384) {
        return 0;
    }
    for (uint32_t i = 0; i < 6; i++) {
        if (!src0[i]) return 0;
    }

    const NSUInteger rows_per_group = (NSUInteger)args->nr0 * nsg;
    const NSUInteger row_groups = ((NSUInteger)args->ne01 + rows_per_group - 1u) / rows_per_group;

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:pipeline];
    [enc setBytes:args length:sizeof(*args) atIndex:0];
    for (uint32_t i = 0; i < 6; i++) {
        [enc setBuffer:src0[i] offset:src0_off[i] atIndex:1 + i];
    }
    [enc setBuffer:src1 offset:src1_off atIndex:7];
    [enc setBuffer:dst  offset:dst_off  atIndex:8];
    [enc setBuffer:ids  offset:ids_off  atIndex:9];
    if (threadgroup_bytes != 0) {
        [enc setThreadgroupMemoryLength:threadgroup_bytes atIndex:0];
    }
    [enc dispatchThreadgroups:MTLSizeMake(row_groups, (NSUInteger)args->nei1, 1)
         threadsPerThreadgroup:MTLSizeMake(32, nsg, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return 1;
}

static int ds4_gpu_encode_mul_mv_addr_iq2_pair_swiglu(
        id<MTLCommandBuffer>        cb,
        id<MTLComputePipelineState> pipeline,
        const ds4_gpu_mul_mv_id_args *args,
        const ds4_gpu_core_moe_swiglu_weight_args *act,
        ds4_gpu_stream_expert_cache_entry * const *entries,
        uint32_t                    n_entries,
        id<MTLBuffer>               gate_addrs,
        id<MTLBuffer>               up_addrs,
        id<MTLBuffer>               src1,
        NSUInteger                  src1_off,
        id<MTLBuffer>               dst_a,
        NSUInteger                  dst_a_off,
        id<MTLBuffer>               dst_b,
        NSUInteger                  dst_b_off,
        id<MTLBuffer>               dst_mid,
        NSUInteger                  dst_mid_off,
        id<MTLBuffer>               ids,
        NSUInteger                  ids_off,
        id<MTLBuffer>               weights,
        NSUInteger                  weights_off,
        NSUInteger                  threadgroup_bytes,
        NSUInteger                  nsg,
        bool                        rows_per_group_is_nr0,
        id<MTLBuffer>               overflow_gate,
        id<MTLBuffer>               overflow_up) {
    if (!cb || !pipeline || !args || !act || !entries ||
        (n_entries == 0 && !overflow_gate) ||
        !gate_addrs || !up_addrs ||
        !src1 || !dst_a || !dst_b || !dst_mid || !ids || !weights ||
        args->ne00 <= 0 || args->ne01 <= 0 ||
        args->nei0 <= 0 || args->nei0 > DS4_METAL_MAX_ROUTED_EXPERT_USED ||
        args->nei1 <= 0 ||
        args->ne02 <= 0 || args->ne02 > 384) {
        return 0;
    }
    for (uint32_t i = 0; i < n_entries; i++) {
        if (!entries[i] || !entries[i]->gate_buffer || !entries[i]->up_buffer) return 0;
    }
    if (!ds4_gpu_stream_expert_cache_mark_entries_inflight(entries,
                                                           n_entries,
                                                           0)) {
        return 0;
    }

    const NSUInteger nr0 = (NSUInteger)args->nr0;
    const NSUInteger rows_per_group = rows_per_group_is_nr0 ? nr0 : nr0 * nsg;
    const NSUInteger row_groups = ((NSUInteger)args->ne01 + rows_per_group - 1u) / rows_per_group;
    const NSUInteger pairs = (NSUInteger)args->nei0 * (NSUInteger)args->nei1;

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:pipeline];
    [enc setBytes:args length:sizeof(*args) atIndex:0];
    [enc setBytes:act  length:sizeof(*act)  atIndex:1];
    [enc setBuffer:gate_addrs offset:0 atIndex:2];
    [enc setBuffer:up_addrs   offset:0 atIndex:3];
    [enc setBuffer:src1       offset:src1_off    atIndex:4];
    [enc setBuffer:dst_a      offset:dst_a_off   atIndex:5];
    [enc setBuffer:dst_b      offset:dst_b_off   atIndex:6];
    [enc setBuffer:dst_mid    offset:dst_mid_off atIndex:7];
    [enc setBuffer:ids        offset:ids_off     atIndex:8];
    [enc setBuffer:weights    offset:weights_off atIndex:9];
    for (uint32_t i = 0; i < n_entries; i++) {
        [enc useResource:entries[i]->gate_buffer usage:MTLResourceUsageRead];
        [enc useResource:entries[i]->up_buffer usage:MTLResourceUsageRead];
    }
    if (overflow_gate) [enc useResource:overflow_gate usage:MTLResourceUsageRead];
    if (overflow_up) [enc useResource:overflow_up usage:MTLResourceUsageRead];
    if (threadgroup_bytes != 0) {
        [enc setThreadgroupMemoryLength:threadgroup_bytes atIndex:0];
    }
    [enc dispatchThreadgroups:MTLSizeMake(row_groups, 1, pairs)
         threadsPerThreadgroup:MTLSizeMake(32, nsg, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return 1;
}

static int ds4_gpu_encode_mul_mv_addr_iq2(
        id<MTLCommandBuffer>        cb,
        id<MTLComputePipelineState> pipeline,
        const ds4_gpu_mul_mv_id_args *args,
        ds4_gpu_stream_expert_cache_entry * const *entries,
        uint32_t                    n_entries,
        id<MTLBuffer>               addrs,
        id<MTLBuffer>               src1,
        NSUInteger                  src1_off,
        id<MTLBuffer>               dst,
        NSUInteger                  dst_off,
        id<MTLBuffer>               ids,
        NSUInteger                  ids_off,
        NSUInteger                  threadgroup_bytes,
        NSUInteger                  nsg,
        bool                        rows_per_group_is_nr0,
        uint32_t                    resource_kind,
        id<MTLBuffer>               overflow_resource) {
    if (!cb || !pipeline || !args || !entries ||
        (n_entries == 0 && !overflow_resource) ||
        n_entries > DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT || resource_kind > 2 ||
        !addrs || !src1 || !dst || !ids ||
        args->ne00 <= 0 || args->ne01 <= 0 ||
        args->nei0 <= 0 || args->nei0 > DS4_METAL_MAX_ROUTED_EXPERT_USED ||
        args->nei1 <= 0 ||
        args->ne02 <= 0 || args->ne02 > 384) {
        return 0;
    }
    for (uint32_t i = 0; i < n_entries; i++) {
        if (!entries[i] || !entries[i]->gate_buffer ||
            !entries[i]->up_buffer || !entries[i]->down_buffer) return 0;
    }
    if (n_entries && !ds4_gpu_stream_expert_cache_mark_entries_inflight(entries,
                                                           n_entries,
                                                           0)) {
        return 0;
    }

    const NSUInteger nr0 = (NSUInteger)args->nr0;
    const NSUInteger rows_per_group = rows_per_group_is_nr0 ? nr0 : nr0 * nsg;
    const NSUInteger row_groups = ((NSUInteger)args->ne01 + rows_per_group - 1u) / rows_per_group;
    const NSUInteger pairs = (NSUInteger)args->nei0 * (NSUInteger)args->nei1;

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:pipeline];
    [enc setBytes:args length:sizeof(*args) atIndex:0];
    [enc setBuffer:addrs offset:0 atIndex:1];
    [enc setBuffer:src1  offset:src1_off atIndex:2];
    [enc setBuffer:dst   offset:dst_off  atIndex:3];
    [enc setBuffer:ids   offset:ids_off  atIndex:4];
    for (uint32_t i = 0; i < n_entries; i++) {
        id<MTLBuffer> b = resource_kind == 0 ? entries[i]->gate_buffer :
                          resource_kind == 1 ? entries[i]->up_buffer :
                                               entries[i]->down_buffer;
        [enc useResource:b usage:MTLResourceUsageRead];
    }
    if (overflow_resource) [enc useResource:overflow_resource usage:MTLResourceUsageRead];
    if (threadgroup_bytes != 0) {
        [enc setThreadgroupMemoryLength:threadgroup_bytes atIndex:0];
    }
    [enc dispatchThreadgroups:MTLSizeMake(row_groups, 1, pairs)
         threadsPerThreadgroup:MTLSizeMake(32, nsg, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return 1;
}

static int ds4_gpu_encode_mul_mv_addr_q2_sum6(
        id<MTLCommandBuffer>        cb,
        id<MTLComputePipelineState> pipeline,
        const ds4_gpu_mul_mv_id_args *args,
        ds4_gpu_stream_expert_cache_entry * const *entries,
        uint32_t                    n_entries,
        id<MTLBuffer>               addrs,
        id<MTLBuffer>               src1,
        NSUInteger                  src1_off,
        id<MTLBuffer>               dst,
        NSUInteger                  dst_off,
        id<MTLBuffer>               ids,
        NSUInteger                  ids_off,
        NSUInteger                  threadgroup_bytes,
        NSUInteger                  nsg,
        id<MTLBuffer>               overflow_down) {
    if (!cb || !pipeline || !args || !entries ||
        (n_entries == 0 && !overflow_down) ||
        !addrs || !src1 || !dst || !ids ||
        args->ne00 <= 0 || args->ne01 <= 0 || args->nei0 != 6 || args->nei1 <= 0 ||
        args->ne02 <= 0 || args->ne02 > 384) {
        return 0;
    }
    for (uint32_t i = 0; i < n_entries; i++) {
        if (!entries[i] || !entries[i]->down_buffer) return 0;
    }
    if (!ds4_gpu_stream_expert_cache_mark_entries_inflight(entries,
                                                           n_entries,
                                                           0)) {
        return 0;
    }

    const NSUInteger rows_per_group = (NSUInteger)args->nr0 * nsg;
    const NSUInteger row_groups = ((NSUInteger)args->ne01 + rows_per_group - 1u) / rows_per_group;

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:pipeline];
    [enc setBytes:args length:sizeof(*args) atIndex:0];
    [enc setBuffer:addrs offset:0 atIndex:1];
    [enc setBuffer:src1  offset:src1_off atIndex:2];
    [enc setBuffer:dst   offset:dst_off  atIndex:3];
    [enc setBuffer:ids   offset:ids_off  atIndex:4];
    for (uint32_t i = 0; i < n_entries; i++) {
        [enc useResource:entries[i]->down_buffer usage:MTLResourceUsageRead];
    }
    if (overflow_down) [enc useResource:overflow_down usage:MTLResourceUsageRead];
    if (threadgroup_bytes != 0) {
        [enc setThreadgroupMemoryLength:threadgroup_bytes atIndex:0];
    }
    [enc dispatchThreadgroups:MTLSizeMake(row_groups, (NSUInteger)args->nei1, 1)
         threadsPerThreadgroup:MTLSizeMake(32, nsg, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return 1;
}

static int ds4_gpu_encode_mul_mv_addr_iq2_pair_swiglu_masked(
        id<MTLCommandBuffer>        cb,
        id<MTLComputePipelineState> pipeline,
        const ds4_gpu_mul_mv_id_args *args,
        const ds4_gpu_core_moe_swiglu_weight_args *act,
        const ds4_gpu_stream_expert_split_args *split,
        ds4_gpu_stream_expert_cache_entry * const entries[6],
        id<MTLBuffer>               gate_addrs,
        id<MTLBuffer>               up_addrs,
        id<MTLBuffer>               src1,
        NSUInteger                  src1_off,
        id<MTLBuffer>               dst_a,
        NSUInteger                  dst_a_off,
        id<MTLBuffer>               dst_b,
        NSUInteger                  dst_b_off,
        id<MTLBuffer>               dst_mid,
        NSUInteger                  dst_mid_off,
        id<MTLBuffer>               ids,
        NSUInteger                  ids_off,
        id<MTLBuffer>               weights,
        NSUInteger                  weights_off,
        NSUInteger                  threadgroup_bytes,
        NSUInteger                  nsg,
        bool                        rows_per_group_is_nr0) {
    if (!cb || !pipeline || !args || !act || !split || !entries ||
        !gate_addrs || !up_addrs || !src1 || !dst_a || !dst_b || !dst_mid ||
        !ids || !weights ||
        args->ne00 <= 0 || args->ne01 <= 0 || args->nei0 != 6 || args->nei1 <= 0 ||
        args->ne02 <= 0 || args->ne02 > 384) {
        return 0;
    }
    for (uint32_t i = 0; i < 6; i++) {
        if ((split->active_mask & (1u << i)) == 0) continue;
        if (!entries[i] || !entries[i]->gate_buffer || !entries[i]->up_buffer) return 0;
    }
    if (!ds4_gpu_stream_expert_cache_mark_entries_inflight(entries,
                                                           6,
                                                           split->active_mask)) {
        return 0;
    }

    const NSUInteger nr0 = (NSUInteger)args->nr0;
    const NSUInteger rows_per_group = rows_per_group_is_nr0 ? nr0 : nr0 * nsg;
    const NSUInteger row_groups = ((NSUInteger)args->ne01 + rows_per_group - 1u) / rows_per_group;
    const NSUInteger pairs = (NSUInteger)args->nei0 * (NSUInteger)args->nei1;

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:pipeline];
    [enc setBytes:args  length:sizeof(*args)  atIndex:0];
    [enc setBytes:act   length:sizeof(*act)   atIndex:1];
    [enc setBytes:split length:sizeof(*split) atIndex:2];
    [enc setBuffer:gate_addrs offset:0 atIndex:3];
    [enc setBuffer:up_addrs   offset:0 atIndex:4];
    [enc setBuffer:src1       offset:src1_off    atIndex:5];
    [enc setBuffer:dst_a      offset:dst_a_off   atIndex:6];
    [enc setBuffer:dst_b      offset:dst_b_off   atIndex:7];
    [enc setBuffer:dst_mid    offset:dst_mid_off atIndex:8];
    [enc setBuffer:ids        offset:ids_off     atIndex:9];
    [enc setBuffer:weights    offset:weights_off atIndex:10];
    for (uint32_t i = 0; i < 6; i++) {
        if ((split->active_mask & (1u << i)) == 0) continue;
        [enc useResource:entries[i]->gate_buffer usage:MTLResourceUsageRead];
        [enc useResource:entries[i]->up_buffer usage:MTLResourceUsageRead];
    }
    if (threadgroup_bytes != 0) {
        [enc setThreadgroupMemoryLength:threadgroup_bytes atIndex:0];
    }
    [enc dispatchThreadgroups:MTLSizeMake(row_groups, 1, pairs)
         threadsPerThreadgroup:MTLSizeMake(32, nsg, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return 1;
}

static int ds4_gpu_encode_mul_mv_addr_q2_sum6_masked(
        id<MTLCommandBuffer>        cb,
        id<MTLComputePipelineState> pipeline,
        const ds4_gpu_mul_mv_id_args *args,
        const ds4_gpu_stream_expert_split_args *split,
        ds4_gpu_stream_expert_cache_entry * const entries[6],
        id<MTLBuffer>               addrs,
        id<MTLBuffer>               src1,
        NSUInteger                  src1_off,
        id<MTLBuffer>               dst,
        NSUInteger                  dst_off,
        id<MTLBuffer>               ids,
        NSUInteger                  ids_off,
        NSUInteger                  threadgroup_bytes,
        NSUInteger                  nsg) {
    if (!cb || !pipeline || !args || !split || !entries || !addrs ||
        !src1 || !dst || !ids ||
        args->ne00 <= 0 || args->ne01 <= 0 || args->nei0 != 6 || args->nei1 <= 0 ||
        args->ne02 <= 0 || args->ne02 > 384) {
        return 0;
    }
    for (uint32_t i = 0; i < 6; i++) {
        if ((split->active_mask & (1u << i)) == 0) continue;
        if (!entries[i] || !entries[i]->down_buffer) return 0;
    }
    if (!ds4_gpu_stream_expert_cache_mark_entries_inflight(entries,
                                                           6,
                                                           split->active_mask)) {
        return 0;
    }

    const NSUInteger rows_per_group = (NSUInteger)args->nr0 * nsg;
    const NSUInteger row_groups = ((NSUInteger)args->ne01 + rows_per_group - 1u) / rows_per_group;

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:pipeline];
    [enc setBytes:args  length:sizeof(*args)  atIndex:0];
    [enc setBytes:split length:sizeof(*split) atIndex:1];
    [enc setBuffer:addrs offset:0 atIndex:2];
    [enc setBuffer:src1  offset:src1_off atIndex:3];
    [enc setBuffer:dst   offset:dst_off  atIndex:4];
    [enc setBuffer:ids   offset:ids_off  atIndex:5];
    for (uint32_t i = 0; i < 6; i++) {
        if ((split->active_mask & (1u << i)) == 0) continue;
        [enc useResource:entries[i]->down_buffer usage:MTLResourceUsageRead];
    }
    if (threadgroup_bytes != 0) {
        [enc setThreadgroupMemoryLength:threadgroup_bytes atIndex:0];
    }
    [enc dispatchThreadgroups:MTLSizeMake(row_groups, (NSUInteger)args->nei1, 1)
         threadsPerThreadgroup:MTLSizeMake(32, nsg, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return 1;
}

static int ds4_gpu_encode_mul_mv_group8_pair_swiglu(
        id<MTLCommandBuffer>        cb,
        id<MTLComputePipelineState> pipeline,
        const ds4_gpu_mul_mv_id_args *args,
        const ds4_gpu_core_moe_swiglu_weight_args *act,
        __unsafe_unretained id<MTLBuffer> src0_a[8],
        const NSUInteger            src0_a_off[8],
        __unsafe_unretained id<MTLBuffer> src0_b[8],
        const NSUInteger            src0_b_off[8],
        id<MTLBuffer>               src1,
        NSUInteger                  src1_off,
        id<MTLBuffer>               dst_a,
        NSUInteger                  dst_a_off,
        id<MTLBuffer>               dst_b,
        NSUInteger                  dst_b_off,
        id<MTLBuffer>               dst_mid,
        NSUInteger                  dst_mid_off,
        id<MTLBuffer>               ids,
        NSUInteger                  ids_off,
        id<MTLBuffer>               weights,
        NSUInteger                  weights_off,
        NSUInteger                  threadgroup_bytes,
        NSUInteger                  nsg,
        bool                        rows_per_group_is_nr0) {
    if (!cb || !pipeline || !args || !act || !src0_a || !src0_a_off || !src0_b || !src0_b_off ||
        !src1 || !dst_a || !dst_b || !dst_mid || !ids || !weights ||
        args->ne00 <= 0 || args->ne01 <= 0 || args->nei0 != 6 || args->nei1 <= 0 ||
        args->ne02 != 384) {
        return 0;
    }
    for (uint32_t i = 0; i < 8; i++) {
        if (!src0_a[i] || !src0_b[i]) return 0;
    }

    const NSUInteger nr0 = (NSUInteger)args->nr0;
    const NSUInteger rows_per_group = rows_per_group_is_nr0 ? nr0 : nr0 * nsg;
    const NSUInteger row_groups = ((NSUInteger)args->ne01 + rows_per_group - 1u) / rows_per_group;
    const NSUInteger pairs = (NSUInteger)args->nei0 * (NSUInteger)args->nei1;

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:pipeline];
    [enc setBytes:args length:sizeof(*args) atIndex:0];
    [enc setBytes:act  length:sizeof(*act)  atIndex:1];
    for (uint32_t i = 0; i < 8; i++) {
        [enc setBuffer:src0_a[i] offset:src0_a_off[i] atIndex:2 + i];
    }
    for (uint32_t i = 0; i < 8; i++) {
        [enc setBuffer:src0_b[i] offset:src0_b_off[i] atIndex:10 + i];
    }
    [enc setBuffer:src1    offset:src1_off    atIndex:18];
    [enc setBuffer:dst_a   offset:dst_a_off   atIndex:19];
    [enc setBuffer:dst_b   offset:dst_b_off   atIndex:20];
    [enc setBuffer:dst_mid offset:dst_mid_off atIndex:21];
    [enc setBuffer:ids     offset:ids_off     atIndex:22];
    [enc setBuffer:weights offset:weights_off atIndex:23];
    if (threadgroup_bytes != 0) {
        [enc setThreadgroupMemoryLength:threadgroup_bytes atIndex:0];
    }
    [enc dispatchThreadgroups:MTLSizeMake(row_groups, 1, pairs)
         threadsPerThreadgroup:MTLSizeMake(32, nsg, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return 1;
}

static int ds4_gpu_encode_mul_mv_group8_sum6(
        id<MTLCommandBuffer>        cb,
        id<MTLComputePipelineState> pipeline,
        const ds4_gpu_mul_mv_id_args *args,
        __unsafe_unretained id<MTLBuffer> src0[8],
        const NSUInteger            src0_off[8],
        id<MTLBuffer>               src1,
        NSUInteger                  src1_off,
        id<MTLBuffer>               dst,
        NSUInteger                  dst_off,
        id<MTLBuffer>               ids,
        NSUInteger                  ids_off,
        NSUInteger                  threadgroup_bytes,
        NSUInteger                  nsg) {
    if (!cb || !pipeline || !args || !src0 || !src0_off || !src1 || !dst || !ids ||
        args->ne00 <= 0 || args->ne01 <= 0 || args->nei0 != 6 || args->nei1 <= 0 ||
        args->ne02 != 384) {
        return 0;
    }
    for (uint32_t i = 0; i < 8; i++) {
        if (!src0[i]) return 0;
    }

    const NSUInteger rows_per_group = (NSUInteger)args->nr0 * nsg;
    const NSUInteger row_groups = ((NSUInteger)args->ne01 + rows_per_group - 1u) / rows_per_group;

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:pipeline];
    [enc setBytes:args length:sizeof(*args) atIndex:0];
    for (uint32_t i = 0; i < 8; i++) {
        [enc setBuffer:src0[i] offset:src0_off[i] atIndex:1 + i];
    }
    [enc setBuffer:src1 offset:src1_off atIndex:9];
    [enc setBuffer:dst  offset:dst_off  atIndex:10];
    [enc setBuffer:ids  offset:ids_off  atIndex:11];
    if (threadgroup_bytes != 0) {
        [enc setThreadgroupMemoryLength:threadgroup_bytes atIndex:0];
    }
    [enc dispatchThreadgroups:MTLSizeMake(row_groups, (NSUInteger)args->nei1, 1)
         threadsPerThreadgroup:MTLSizeMake(32, nsg, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return 1;
}

static int ds4_gpu_encode_mul_mv_group24_id(
        id<MTLCommandBuffer>        cb,
        id<MTLComputePipelineState> pipeline,
        const ds4_gpu_mul_mv_id_args *args,
        __unsafe_unretained id<MTLBuffer> src0[24],
        const NSUInteger            src0_off[24],
        id<MTLBuffer>               src1,
        NSUInteger                  src1_off,
        id<MTLBuffer>               dst,
        NSUInteger                  dst_off,
        id<MTLBuffer>               ids,
        NSUInteger                  ids_off,
        NSUInteger                  threadgroup_bytes,
        NSUInteger                  nsg,
        bool                        rows_per_group_is_nr0) {
    if (!cb || !pipeline || !args || !src0 || !src0_off || !src1 || !dst || !ids ||
        args->ne00 <= 0 || args->ne01 <= 0 || args->nei0 != 6 || args->nei1 <= 0 ||
        args->ne02 != 384) {
        return 0;
    }
    for (uint32_t i = 0; i < 24; i++) {
        if (!src0[i]) return 0;
    }

    const NSUInteger nr0 = (NSUInteger)args->nr0;
    const NSUInteger rows_per_group = rows_per_group_is_nr0 ? nr0 : nr0 * nsg;
    const NSUInteger row_groups = ((NSUInteger)args->ne01 + rows_per_group - 1u) / rows_per_group;
    const NSUInteger pairs = (NSUInteger)args->nei0 * (NSUInteger)args->nei1;

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:pipeline];
    [enc setBytes:args length:sizeof(*args) atIndex:0];
    for (uint32_t i = 0; i < 24; i++) {
        [enc setBuffer:src0[i] offset:src0_off[i] atIndex:1 + i];
    }
    [enc setBuffer:src1 offset:src1_off atIndex:25];
    [enc setBuffer:dst  offset:dst_off  atIndex:26];
    [enc setBuffer:ids  offset:ids_off  atIndex:27];
    if (threadgroup_bytes != 0) {
        [enc setThreadgroupMemoryLength:threadgroup_bytes atIndex:0];
    }
    [enc dispatchThreadgroups:MTLSizeMake(row_groups, 1, pairs)
         threadsPerThreadgroup:MTLSizeMake(32, nsg, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return 1;
}

static int ds4_gpu_encode_mul_mv_group24_sum6(
        id<MTLCommandBuffer>        cb,
        id<MTLComputePipelineState> pipeline,
        const ds4_gpu_mul_mv_id_args *args,
        __unsafe_unretained id<MTLBuffer> src0[24],
        const NSUInteger            src0_off[24],
        id<MTLBuffer>               src1,
        NSUInteger                  src1_off,
        id<MTLBuffer>               dst,
        NSUInteger                  dst_off,
        id<MTLBuffer>               ids,
        NSUInteger                  ids_off,
        NSUInteger                  threadgroup_bytes,
        NSUInteger                  nsg) {
    if (!cb || !pipeline || !args || !src0 || !src0_off || !src1 || !dst || !ids ||
        args->ne00 <= 0 || args->ne01 <= 0 || args->nei0 != 6 || args->nei1 <= 0 ||
        args->ne02 != 384) {
        return 0;
    }
    for (uint32_t i = 0; i < 24; i++) {
        if (!src0[i]) return 0;
    }

    const NSUInteger rows_per_group = (NSUInteger)args->nr0 * nsg;
    const NSUInteger row_groups = ((NSUInteger)args->ne01 + rows_per_group - 1u) / rows_per_group;

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:pipeline];
    [enc setBytes:args length:sizeof(*args) atIndex:0];
    for (uint32_t i = 0; i < 24; i++) {
        [enc setBuffer:src0[i] offset:src0_off[i] atIndex:1 + i];
    }
    [enc setBuffer:src1 offset:src1_off atIndex:25];
    [enc setBuffer:dst  offset:dst_off  atIndex:26];
    [enc setBuffer:ids  offset:ids_off  atIndex:27];
    if (threadgroup_bytes != 0) {
        [enc setThreadgroupMemoryLength:threadgroup_bytes atIndex:0];
    }
    [enc dispatchThreadgroups:MTLSizeMake(row_groups, (NSUInteger)args->nei1, 1)
         threadsPerThreadgroup:MTLSizeMake(32, nsg, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return 1;
}

static int ds4_gpu_encode_moe_packed_rhs(
        id<MTLCommandBuffer> cb,
        const ds4_gpu_mul_mm_id_args *args,
        id<MTLBuffer> src, NSUInteger offset, bool f16, NSUInteger limit) {
    if (!cb || !args || !src || !g_moe_id_map_buffer ||
        args->ne00 <= 0 || args->ne20 <= 0 || args->ne21 <= 0 || args->ne02 <= 0)
        return 0;
    const uint64_t rows = (uint64_t)args->ne20*args->ne21;
    const uint64_t tiles = (rows + 31u*(uint64_t)args->ne02 + 31u)/32u;
    const uint64_t row_bytes = (uint64_t)args->ne00*sizeof(uint16_t);
    const NSUInteger tile_n = 32u;
    const uint64_t header = ((uint64_t)args->ne02 + 31u) / 32u * 32u * sizeof(uint32_t);
    if (rows > (NSUIntegerMax - header)/row_bytes) return 0;
    const NSUInteger bytes = (NSUInteger)(header + rows*row_bytes);
    if (bytes > limit ||
        !ds4_gpu_ensure_scratch_buffer(&g_moe_packed_rhs_buffer,
            &g_moe_packed_rhs_bytes, bytes, "ds4_moe_packed_rhs")) return 0;
    const NSUInteger counts_bytes = (NSUInteger)args->ne02*sizeof(uint32_t);
    const NSUInteger ids_bytes = (NSUInteger)args->ne02*args->ne21*sizeof(int32_t);
    const NSUInteger work_offset = (counts_bytes + ids_bytes + 7u) & ~7u;
    id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline(
        f16 ? "kernel_moe_pack_rhs_f16" : "kernel_moe_pack_rhs_f32");
    id<MTLComputePipelineState> offsets = ds4_gpu_get_pipeline("kernel_moe_packed_offsets");
    if (!pipeline || !offsets) return 0;
    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    const uint32_t experts = (uint32_t)args->ne02;
    [enc setComputePipelineState:offsets];
    [enc setBytes:&experts length:sizeof(experts) atIndex:0];
    [enc setBuffer:g_moe_id_map_buffer offset:0 atIndex:1];
    [enc setBuffer:g_moe_packed_rhs_buffer offset:0 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:pipeline];
    [enc setBytes:args length:sizeof(*args) atIndex:0];
    [enc setBuffer:src offset:offset atIndex:1];
    [enc setBuffer:g_moe_id_map_buffer offset:0 atIndex:2];
    [enc setBuffer:g_moe_id_map_buffer offset:counts_bytes atIndex:3];
    [enc setBuffer:g_moe_id_map_buffer offset:work_offset atIndex:4];
    [enc setBuffer:g_moe_packed_rhs_buffer offset:0 atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)tiles*tile_n, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return 1;
}

static int ds4_gpu_encode_mul_mm_id_iq2_pair_swiglu_f16(
        id<MTLCommandBuffer>        cb,
        id<MTLComputePipelineState> pipeline,
        bool                        compact_tile,
        const ds4_gpu_mul_mm_id_args *mm_args,
        const ds4_gpu_core_moe_swiglu_weight_args *act_args,
        id<MTLBuffer>               gate_src0,
        NSUInteger                  gate_src0_off,
        id<MTLBuffer>               up_src0,
        NSUInteger                  up_src0_off,
        id<MTLBuffer>               src1,
        NSUInteger                  src1_off,
        id<MTLBuffer>               mid,
        NSUInteger                  mid_off,
        id<MTLBuffer>               weights,
        NSUInteger                  weights_off) {
    if (!cb || !pipeline || !mm_args || !act_args ||
        !gate_src0 || !up_src0 || !src1 || !mid || !weights ||
        !g_moe_id_map_buffer ||
        mm_args->ne00 <= 0 || mm_args->ne0 <= 0 ||
        mm_args->ne20 <= 0 || mm_args->ne21 <= 0 || mm_args->ne02 <= 0) {
        return 0;
    }

    const NSUInteger tpe_bytes = (NSUInteger)mm_args->ne02 * sizeof(int32_t);
    const NSUInteger hids_bytes = (NSUInteger)mm_args->ne02 * (NSUInteger)mm_args->ne21 * sizeof(int32_t);
    if (tpe_bytes > NSUIntegerMax - hids_bytes) {
        return 0;
    }
    const NSUInteger work_offset = (tpe_bytes + hids_bytes + 7u) & ~7u;
    const uint64_t pair_rows =
        (uint64_t)(uint32_t)mm_args->ne20 * (uint32_t)mm_args->ne21;
    const uint64_t work_cap =
        (pair_rows + 31u * (uint32_t)mm_args->ne02 + 31u) / 32u;
    const NSUInteger work_item_bytes = 2u * sizeof(uint32_t);
    if (work_cap > NSUIntegerMax ||
        work_offset > NSUIntegerMax - 8u ||
        (NSUInteger)work_cap >
            (NSUIntegerMax - work_offset - 8u) / work_item_bytes ||
        g_moe_id_map_bytes <
            work_offset + 8u + (NSUInteger)work_cap * work_item_bytes) {
        return 0;
    }

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:pipeline];
    [enc setBytes:mm_args length:sizeof(*mm_args) atIndex:0];
    [enc setBytes:act_args length:sizeof(*act_args) atIndex:1];
    [enc setBuffer:gate_src0 offset:gate_src0_off atIndex:2];
    [enc setBuffer:up_src0 offset:up_src0_off atIndex:3];
    [enc setBuffer:src1 offset:src1_off atIndex:4];
    [enc setBuffer:g_moe_id_map_buffer offset:0 atIndex:5];
    [enc setBuffer:g_moe_id_map_buffer offset:tpe_bytes atIndex:6];
    [enc setBuffer:mid offset:mid_off atIndex:7];
    [enc setBuffer:weights offset:weights_off atIndex:8];
    [enc setBuffer:g_moe_id_map_buffer offset:work_offset atIndex:9];
    const NSUInteger tile_m = compact_tile ? 32u : 64u;
    [enc setThreadgroupMemoryLength:compact_tile ? 8192u : 16384u atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)work_cap,
                                          ((NSUInteger)mm_args->ne0 + tile_m - 1u) / tile_m,
                                          1)
         threadsPerThreadgroup:MTLSizeMake(compact_tile ? 64u : 128u, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return 1;
}

static int ds4_gpu_encode_swiglu_flat(
        id<MTLCommandBuffer> cb,
        id<MTLBuffer>        gate,
        NSUInteger           gate_off,
        id<MTLBuffer>        up,
        NSUInteger           up_off,
        id<MTLBuffer>        out,
        NSUInteger           out_off,
        uint32_t             n) {
    if (!cb || !gate || !up || !out || n == 0) return 0;

    ds4_gpu_glu_args args = {
        .ne00 = (int32_t)n,
        .nb01 = (uint64_t)n * sizeof(float),
        .ne10 = (int32_t)n,
        .nb11 = (uint64_t)n * sizeof(float),
        .ne0 = (int32_t)n,
        .nb1 = (uint64_t)n * sizeof(float),
        .i00 = 0,
        .i10 = 0,
        .alpha = 1.0f,
        .limit = 0.0f,
    };
    NSUInteger nth = g_swiglu_flat_pipeline.maxTotalThreadsPerThreadgroup;
    if (nth > 256u) nth = 256u;
    if (nth > (NSUInteger)n) nth = (NSUInteger)n;
    if (nth == 0u) nth = 1u;
    const NSUInteger groups = ((NSUInteger)n + nth - 1u) / nth;

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:g_swiglu_flat_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:gate offset:gate_off atIndex:1];
    [enc setBuffer:up   offset:up_off   atIndex:2];
    [enc setBuffer:out  offset:out_off  atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return 1;
}

static int ds4_gpu_encode_moe_swiglu_weight(
        id<MTLCommandBuffer> cb,
        id<MTLBuffer>        gate,
        NSUInteger           gate_off,
        id<MTLBuffer>        up,
        NSUInteger           up_off,
        id<MTLBuffer>        mid,
        NSUInteger           mid_off,
        id<MTLBuffer>        weights,
        NSUInteger           weights_off,
        uint32_t             width,
        uint32_t             rows,
        float                clamp_value,
        bool                 mid_f16) {
    if (!cb || !gate || !up || !mid || !weights || width == 0 || rows == 0) return 0;

    id<MTLComputePipelineState> pipeline =
        ds4_gpu_get_pipeline(mid_f16 ? "kernel_core_moe_swiglu_weight_f16" :
                                         "kernel_core_moe_swiglu_weight");
    if (!pipeline) return 0;

    ds4_gpu_core_moe_swiglu_weight_args args = {
        .width = width,
        .rows = rows,
        .gate_row_stride = (uint64_t)width * sizeof(float),
        .up_row_stride = (uint64_t)width * sizeof(float),
        .mid_row_stride = (uint64_t)width * (mid_f16 ? sizeof(uint16_t) : sizeof(float)),
        .weight_stride = sizeof(float),
        .write_clamped = getenv("DS4_METAL_MOE_WRITE_CLAMPED_ACT") != NULL ? 1u : 0u,
        .clamp_value = clamp_value,
    };

    NSUInteger nth = pipeline.maxTotalThreadsPerThreadgroup;
    if (nth > 256u) nth = 256u;
    if (nth > width) nth = width;
    if (nth == 0) nth = 1u;

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:gate    offset:gate_off    atIndex:1];
    [enc setBuffer:up      offset:up_off      atIndex:2];
    [enc setBuffer:mid     offset:mid_off     atIndex:3];
    [enc setBuffer:weights offset:weights_off atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return 1;
}

static int ds4_gpu_encode_moe_sum6(
        id<MTLCommandBuffer> cb,
        id<MTLBuffer>        experts,
        NSUInteger           experts_off,
        id<MTLBuffer>        out,
        NSUInteger           out_off,
        uint32_t             out_dim,
        uint32_t             n_tokens) {
    if (!cb || !experts || !out || out_dim == 0 || n_tokens == 0) return 0;

    if (!g_moe_sum6_pipeline) return 0;

    const uint64_t out_row_bytes = (uint64_t)out_dim * sizeof(float);
    ds4_gpu_core_moe_sum6_args args = {
        .width = out_dim,
        .tokens = n_tokens,
        .src_token_stride = 6u * out_row_bytes,
        .dst_token_stride = out_row_bytes,
    };

    NSUInteger nth = g_moe_sum6_pipeline.maxTotalThreadsPerThreadgroup;
    if (nth > 256u) nth = 256u;
    if (nth > out_dim) nth = out_dim;
    if (nth == 0) nth = 1u;
    const NSUInteger chunks = getenv("DS4_METAL_MOE_SUM_ONE_TG") != NULL ?
        1u : ((NSUInteger)out_dim + nth - 1u) / nth;

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:g_moe_sum6_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:experts offset:experts_off atIndex:1];
    [enc setBuffer:out     offset:out_off     atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(chunks, (NSUInteger)n_tokens, 1)
         threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return 1;
}

static int ds4_gpu_encode_moe_swiglu_weight_owned(
        id<MTLCommandBuffer> cb,
        id<MTLBuffer>        gate,
        NSUInteger           gate_off,
        id<MTLBuffer>        up,
        NSUInteger           up_off,
        id<MTLBuffer>        mid,
        NSUInteger           mid_off,
        id<MTLBuffer>        weights,
        NSUInteger           weights_off,
        id<MTLBuffer>        selected,
        NSUInteger           selected_off,
        const ds4_gpu_core_moe_owned_args *own,
        uint32_t             width,
        uint32_t             rows,
        float                clamp_value) {
    if (!cb || !gate || !up || !mid || !weights || !selected || !own || width == 0 || rows == 0) return 0;

    id<MTLComputePipelineState> pipeline =
        ds4_gpu_get_pipeline("kernel_core_moe_swiglu_weight_f16_owned");
    if (!pipeline) return 0;

    ds4_gpu_core_moe_swiglu_weight_owned_args args = {
        .act = {
            .width = width,
            .rows = rows,
            .gate_row_stride = (uint64_t)width * sizeof(float),
            .up_row_stride = (uint64_t)width * sizeof(float),
            .mid_row_stride = (uint64_t)width * sizeof(uint16_t),
            .weight_stride = sizeof(float),
            .write_clamped = getenv("DS4_METAL_MOE_WRITE_CLAMPED_ACT") != NULL ? 1u : 0u,
            .clamp_value = clamp_value,
        },
        .own = *own,
    };

    NSUInteger nth = pipeline.maxTotalThreadsPerThreadgroup;
    if (nth > 256u) nth = 256u;
    if (nth > width) nth = width;
    if (nth == 0) nth = 1u;

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:gate     offset:gate_off     atIndex:1];
    [enc setBuffer:up       offset:up_off       atIndex:2];
    [enc setBuffer:mid      offset:mid_off      atIndex:3];
    [enc setBuffer:weights  offset:weights_off  atIndex:4];
    [enc setBuffer:selected offset:selected_off atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return 1;
}

static int ds4_gpu_encode_moe_sum6_owned(
        id<MTLCommandBuffer> cb,
        id<MTLBuffer>        experts,
        NSUInteger           experts_off,
        id<MTLBuffer>        out,
        NSUInteger           out_off,
        id<MTLBuffer>        selected,
        NSUInteger           selected_off,
        const ds4_gpu_core_moe_owned_args *own,
        uint32_t             out_dim,
        uint32_t             n_tokens) {
    if (!cb || !experts || !out || !selected || !own || out_dim == 0 || n_tokens == 0) return 0;

    id<MTLComputePipelineState> pipeline =
        ds4_gpu_get_pipeline("kernel_core_moe_sum6_f32_owned");
    if (!pipeline) return 0;

    const uint64_t out_row_bytes = (uint64_t)out_dim * sizeof(float);
    ds4_gpu_core_moe_sum6_owned_args args = {
        .sum = {
            .width = out_dim,
            .tokens = n_tokens,
            .src_token_stride = 6u * out_row_bytes,
            .dst_token_stride = out_row_bytes,
        },
        .selected_token_stride = 6u * sizeof(int32_t),
        .own = *own,
    };

    NSUInteger nth = pipeline.maxTotalThreadsPerThreadgroup;
    if (nth > 256u) nth = 256u;
    if (nth > out_dim) nth = out_dim;
    if (nth == 0) nth = 1u;
    const NSUInteger chunks = getenv("DS4_METAL_MOE_SUM_ONE_TG") != NULL ?
        1u : ((NSUInteger)out_dim + nth - 1u) / nth;

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:experts  offset:experts_off  atIndex:1];
    [enc setBuffer:out      offset:out_off      atIndex:2];
    [enc setBuffer:selected offset:selected_off atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(chunks, (NSUInteger)n_tokens, 1)
         threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return 1;
}

static int ds4_gpu_encode_moe_sum8(
        id<MTLCommandBuffer> cb,
        id<MTLBuffer>        experts,
        NSUInteger           experts_off,
        id<MTLBuffer>        out,
        NSUInteger           out_off,
        uint32_t             out_dim,
        uint32_t             n_tokens) {
    if (!cb || !experts || !out || out_dim == 0 || n_tokens == 0) return 0;

    if (!g_moe_sum8_pipeline) return 0;

    const uint64_t out_row_bytes = (uint64_t)out_dim * sizeof(float);
    ds4_gpu_core_moe_sum6_args args = {
        .width = out_dim,
        .tokens = n_tokens,
        .src_token_stride = 8u * out_row_bytes,
        .dst_token_stride = out_row_bytes,
    };

    NSUInteger nth = g_moe_sum8_pipeline.maxTotalThreadsPerThreadgroup;
    if (nth > 256u) nth = 256u;
    if (nth > out_dim) nth = out_dim;
    if (nth == 0) nth = 1u;
    const NSUInteger chunks = getenv("DS4_METAL_MOE_SUM_ONE_TG") != NULL ?
        1u : ((NSUInteger)out_dim + nth - 1u) / nth;

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:g_moe_sum8_pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:experts offset:experts_off atIndex:1];
    [enc setBuffer:out     offset:out_off     atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(chunks, (NSUInteger)n_tokens, 1)
         threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return 1;
}

static ds4_gpu_bin_args ds4_gpu_make_moe_add_args(
        uint32_t out_dim,
        uint32_t n_tokens,
        uint64_t src0_token_stride,
        uint64_t src1_token_stride,
        uint64_t dst_token_stride) {
    return (ds4_gpu_bin_args) {
        .ne00 = (int32_t)out_dim,
        .ne01 = (int32_t)n_tokens,
        .ne02 = 1,
        .ne03 = 1,
        .nb00 = sizeof(float),
        .nb01 = src0_token_stride,
        .nb02 = (uint64_t)n_tokens * src0_token_stride,
        .nb03 = (uint64_t)n_tokens * src0_token_stride,
        .ne10 = (int32_t)out_dim,
        .ne11 = (int32_t)n_tokens,
        .ne12 = 1,
        .ne13 = 1,
        .nb10 = sizeof(float),
        .nb11 = src1_token_stride,
        .nb12 = (uint64_t)n_tokens * src1_token_stride,
        .nb13 = (uint64_t)n_tokens * src1_token_stride,
        .ne0 = (int32_t)out_dim,
        .ne1 = (int32_t)n_tokens,
        .ne2 = 1,
        .ne3 = 1,
        .nb0 = sizeof(float),
        .nb1 = dst_token_stride,
        .nb2 = (uint64_t)n_tokens * dst_token_stride,
        .nb3 = (uint64_t)n_tokens * dst_token_stride,
        .offs = 0,
        .o1 = { 0 },
    };
}

static int ds4_gpu_encode_moe_sum_experts(
        id<MTLCommandBuffer> cb,
        id<MTLBuffer>        experts,
        NSUInteger           experts_off,
        id<MTLBuffer>        out,
        NSUInteger           out_off,
        uint32_t             out_dim,
        uint32_t             n_expert,
        uint32_t             n_tokens) {
    if (!cb || !experts || !out || out_dim == 0 || n_expert < 2 || n_tokens == 0) return 0;

    const uint64_t out_row_bytes = (uint64_t)out_dim * sizeof(float);
    const uint64_t expert_token_stride = (uint64_t)n_expert * out_row_bytes;

    if (n_expert == 6 &&
        ds4_gpu_encode_moe_sum6(cb,
                                  experts,
                                  experts_off,
                                  out,
                                  out_off,
                                  out_dim,
                                  n_tokens)) {
        return 1;
    }

    if (n_expert == 8 &&
        ds4_gpu_encode_moe_sum8(cb,
                                  experts,
                                  experts_off,
                                  out,
                                  out_off,
                                  out_dim,
                                  n_tokens)) {
        return 1;
    }

    ds4_gpu_bin_args first =
        ds4_gpu_make_moe_add_args(out_dim, n_tokens, expert_token_stride, expert_token_stride, out_row_bytes);
    if (!ds4_gpu_encode_bin_f32_rows(cb,
                                       g_add_pipeline,
                                       &first,
                                       experts,
                                       experts_off,
                                       experts,
                                       experts_off + (NSUInteger)out_row_bytes,
                                       out,
                                       out_off)) {
        return 0;
    }

    ds4_gpu_bin_args accum =
        ds4_gpu_make_moe_add_args(out_dim, n_tokens, out_row_bytes, expert_token_stride, out_row_bytes);
    for (uint32_t slot = 2; slot < n_expert; slot++) {
        if (!ds4_gpu_encode_bin_f32_rows(cb,
                                           g_add_pipeline,
                                           &accum,
                                           out,
                                           out_off,
                                           experts,
                                           experts_off + (NSUInteger)((uint64_t)slot * out_row_bytes),
                                           out,
                                           out_off)) {
            return 0;
        }
    }
    return 1;
}

static uint32_t ds4_gpu_router_sort_regs(void) {
    const char *v = getenv("DS4_METAL_ROUTER_SORT_REGS");
    const bool on = v && strcmp(v, "1") == 0;
    static bool said;
    if (!said) {
        said = true;
        fprintf(stderr, "ds4: the router's top-6 over 257-512 experts sorts %s\n",
                on ? "in registers (DS4_METAL_ROUTER_SORT_REGS)" : "in threadgroup memory");
    }
    return on ? 1u : 0u;
}

static int ds4_gpu_encode_router_select(
        id<MTLCommandBuffer>  cb,
        ds4_gpu_tensor     *selected,
        ds4_gpu_tensor     *weights,
        ds4_gpu_tensor     *probs,
        id<MTLBuffer>         logitsbuf,
        NSUInteger            logits_off,
        id<MTLBuffer>         biasbuf,
        NSUInteger            bias_off,
        id<MTLBuffer>         hashbuf,
        NSUInteger            hash_off,
        id<MTLBuffer>         tokensbuf,
        NSUInteger            tokens_off,
        id<MTLBuffer>         visual_biasbuf,
        NSUInteger            visual_bias_off,
        const int32_t        *single_token,
        uint32_t              hash_rows,
        uint32_t              vocab_size,
        uint32_t              n_tokens,
        uint32_t              n_expert,
        uint32_t              n_expert_used,
        float                 expert_weight_scale,
        bool                  has_bias,
        bool                  hash_mode,
        bool                  mixed_visual) {
    id<MTLBuffer> selectedbuf = ds4_gpu_tensor_buffer(selected);
    id<MTLBuffer> weightsbuf = ds4_gpu_tensor_buffer(weights);
    id<MTLBuffer> probsbuf = ds4_gpu_tensor_buffer(probs);
    const NSUInteger selected_off = ds4_gpu_tensor_offset(selected);
    const NSUInteger weights_off = ds4_gpu_tensor_offset(weights);
    const NSUInteger probs_off = ds4_gpu_tensor_offset(probs);

    if (!cb || !selectedbuf || !weightsbuf || !probsbuf || !logitsbuf ||
        (mixed_visual && (!visual_biasbuf || !tokensbuf || single_token)) ||
        n_tokens == 0 || n_expert == 0 || n_expert_used == 0) return 0;

    const NSUInteger probs_bytes = (NSUInteger)n_tokens * (NSUInteger)n_expert * sizeof(float);
    const bool flash_router_fast_path =
        n_expert == 256u &&
        n_expert_used == 6u &&
        fabsf(expert_weight_scale - 1.5f) <= 1.0e-6f;

    int ok = 0;
    if (!hash_mode && !mixed_visual && !g_quality_mode && n_tokens == 1u &&
        n_expert > 256u && n_expert <= 512u && (n_expert & 3u) == 0u && n_expert_used == 6u &&
        (!has_bias || biasbuf) && (logits_off & 15u) == 0u && (probs_off & 15u) == 0u &&
        getenv("DS4_METAL_DISABLE_ROUTER_SELECT_WIDE") == NULL) {
        id<MTLComputePipelineState> wide =
            ds4_gpu_get_pipeline("kernel_core_router_select_weights_one_wide");
        if (wide && wide.maxTotalThreadsPerThreadgroup >= 512u) {
            struct { uint32_t n_expert, has_bias; float scale; uint32_t n_used, sort_regs; } wargs = {
                n_expert, has_bias ? 1u : 0u, expert_weight_scale, 6u, ds4_gpu_router_sort_regs(),
            };
            const float zero_f32 = 0.0f;
            id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
            [enc setComputePipelineState:wide];
            [enc setBytes:&wargs length:sizeof(wargs) atIndex:0];
            [enc setBuffer:logitsbuf offset:logits_off atIndex:1];
            [enc setBuffer:probsbuf offset:probs_off atIndex:2];
            if (has_bias) [enc setBuffer:biasbuf offset:bias_off atIndex:3];
            else [enc setBytes:&zero_f32 length:sizeof(zero_f32) atIndex:3];
            [enc setBuffer:selectedbuf offset:selected_off atIndex:4];
            [enc setBuffer:weightsbuf offset:weights_off atIndex:5];
            [enc setThreadgroupMemoryLength:1536u * sizeof(float) atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
            ds4_gpu_end_compute_encoder(cb, enc);
            return 1;
        }
    }
    if ((g_test_flags & DS4_GPU_TEST_REQUIRE_ROUTER_WIDE) != 0u && n_tokens == 1u && n_expert > 256u &&
        getenv("DS4_METAL_DISABLE_ROUTER_SELECT_WIDE") == NULL) {
        fprintf(stderr, "ds4: the wide router was required and did not run\n");
        return 0;
    }

    if (flash_router_fast_path && !mixed_visual &&
        !g_quality_mode && n_tokens == 1 &&
        getenv("DS4_METAL_DISABLE_ROUTER_SELECT_FUSION") == NULL) {
        const bool pre_m5_device =
            ds4_gpu_device_is_pre_m5_apple_silicon();
        const bool use_simd_finalize =
            !hash_mode &&
            g_core_router_finalize_one_simd_pipeline != nil &&
            g_core_router_finalize_one_simd_pipeline.threadExecutionWidth == 32u &&
            g_core_router_finalize_one_simd_pipeline.maxTotalThreadsPerThreadgroup >= 256u &&
            (pre_m5_device ||
             ds4_gpu_device_name_contains("M5")) &&
            (!pre_m5_device ||
             getenv("DS4_METAL_DISABLE_PRE_M5_ROUTER_SIMD_FINALIZE") == NULL);
        const bool use_simd_weights_fusion =
            use_simd_finalize &&
            g_core_router_finalize_weights_one_simd_pipeline != nil &&
            g_core_router_finalize_weights_one_simd_pipeline.threadExecutionWidth == 32u &&
            g_core_router_finalize_weights_one_simd_pipeline.maxTotalThreadsPerThreadgroup >= 256u &&
            (pre_m5_device ||
             ds4_gpu_device_name_contains("M5")) &&
            (!pre_m5_device ||
             getenv("DS4_METAL_DISABLE_PRE_M5_ROUTER_SIMD_WEIGHTS_FUSION") == NULL);
        const bool use_pre_m5_transform_finalize_fusion_default =
            !g_ssd_streaming_mode &&
            (pre_m5_device || ds4_gpu_device_name_contains("M5")) &&
            getenv("DS4_METAL_DISABLE_PRE_M5_ROUTER_TRANSFORM_FINALIZE_FUSION") == NULL;
        const bool use_transform_finalize_fusion =
            use_simd_weights_fusion &&
            !hash_mode &&
            use_pre_m5_transform_finalize_fusion_default &&
            (pre_m5_device ||
             ds4_gpu_device_name_contains("M5")) &&
            g_core_router_transform_finalize_weights_one_simd_pipeline != nil &&
            g_core_router_transform_finalize_weights_one_simd_pipeline.threadExecutionWidth == 32u &&
            g_core_router_transform_finalize_weights_one_simd_pipeline.maxTotalThreadsPerThreadgroup >= 256u;
        id<MTLComputePipelineState> softplus_sqrt_pipeline =
            use_transform_finalize_fusion
                ? nil
                : ds4_gpu_hot_pipeline(g_core_softplus_sqrt_pipeline,
                                          "kernel_core_softplus_sqrt_f32_4");
        id<MTLComputePipelineState> router_finalize_pipeline =
            ds4_gpu_hot_pipeline(
                use_transform_finalize_fusion
                    ? g_core_router_transform_finalize_weights_one_simd_pipeline
                    : use_simd_weights_fusion
                    ? g_core_router_finalize_weights_one_simd_pipeline
                    : use_simd_finalize
                    ? g_core_router_finalize_one_simd_pipeline
                    : g_core_router_finalize_one_pipeline,
                use_transform_finalize_fusion
                    ? "kernel_core_router_transform_finalize_weights_one_simd"
                    : use_simd_weights_fusion
                    ? "kernel_core_router_finalize_weights_one_simd"
                    : use_simd_finalize
                    ? "kernel_core_router_finalize_one_simd"
                    : "kernel_core_router_finalize_one");
        id<MTLComputePipelineState> router_weights_pipeline = use_simd_weights_fusion
            ? nil
            : ds4_gpu_hot_pipeline(g_core_router_weights_one_pipeline,
                                      "kernel_core_router_weights_one");
        if ((!use_transform_finalize_fusion && !softplus_sqrt_pipeline) ||
            !router_finalize_pipeline ||
            (!use_simd_weights_fusion && !router_weights_pipeline)) return 0;

        if (!use_transform_finalize_fusion) {
            ok = ds4_gpu_encode_unary_f32_rows(cb,
                                                 softplus_sqrt_pipeline,
                                                 logitsbuf,
                                                 logits_off,
                                                 probsbuf,
                                                 probs_off,
                                                 n_expert,
                                                 1,
                                                 1,
                                                 0.0f,
                                                 0.0f);
            if (!ok) return 0;
        }

        const bool use_token_buffer = single_token == NULL;
        ds4_gpu_core_router_select_one_args args = {
            .has_bias = has_bias ? 1u : 0u,
            .hash_mode = hash_mode ? 1u : 0u,
            .use_token_buffer = use_token_buffer ? 1u : 0u,
            .token = single_token ? (uint32_t)*single_token : 0u,
            .hash_rows = hash_rows,
        };

        const float zero_f32 = 0.0f;
        const int32_t zero_i32 = 0;
        if ((has_bias && !biasbuf) ||
            (hash_mode && !hashbuf) ||
            (use_token_buffer && !tokensbuf)) {
            return 0;
        }

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:router_finalize_pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        if (use_transform_finalize_fusion) {
            [enc setBuffer:logitsbuf offset:logits_off atIndex:1];
            [enc setBuffer:probsbuf offset:probs_off atIndex:2];
            if (has_bias) {
                [enc setBuffer:biasbuf offset:bias_off atIndex:3];
            } else {
                [enc setBytes:&zero_f32 length:sizeof(zero_f32) atIndex:3];
            }
            [enc setBytes:&zero_i32 length:sizeof(zero_i32) atIndex:4];
            if (use_token_buffer) {
                [enc setBuffer:tokensbuf offset:tokens_off atIndex:5];
            } else {
                [enc setBytes:&zero_i32 length:sizeof(zero_i32) atIndex:5];
            }
            [enc setBuffer:selectedbuf offset:selected_off atIndex:6];
            [enc setBuffer:weightsbuf offset:weights_off atIndex:7];
        } else {
            [enc setBuffer:probsbuf offset:probs_off atIndex:1];
            if (has_bias) {
                [enc setBuffer:biasbuf offset:bias_off atIndex:2];
            } else {
                [enc setBytes:&zero_f32 length:sizeof(zero_f32) atIndex:2];
            }
            if (hash_mode) {
                [enc setBuffer:hashbuf offset:hash_off atIndex:3];
            } else {
                [enc setBytes:&zero_i32 length:sizeof(zero_i32) atIndex:3];
            }
            if (use_token_buffer) {
                [enc setBuffer:tokensbuf offset:tokens_off atIndex:4];
            } else {
                [enc setBytes:&zero_i32 length:sizeof(zero_i32) atIndex:4];
            }
            [enc setBuffer:selectedbuf offset:selected_off atIndex:5];
            if (use_simd_weights_fusion) {
                [enc setBuffer:weightsbuf offset:weights_off atIndex:6];
            }
        }
        const NSUInteger router_finalize_scratch_bytes = use_simd_finalize
            ? 2u * (256u * sizeof(float) + 256u * sizeof(int32_t))
            : 256u * sizeof(float) + 256u * sizeof(int32_t);
        [enc setThreadgroupMemoryLength:router_finalize_scratch_bytes atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        if (use_simd_weights_fusion) return 1;

        enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:router_weights_pipeline];
        [enc setBuffer:probsbuf offset:probs_off atIndex:0];
        [enc setBuffer:selectedbuf offset:selected_off atIndex:1];
        [enc setBuffer:weightsbuf offset:weights_off atIndex:2];
        [enc dispatchThreads:MTLSizeMake(6, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(6, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return 1;
    }

    if (flash_router_fast_path && !mixed_visual && !g_quality_mode && n_tokens == 1) {
        id<MTLComputePipelineState> softplus_sqrt_pipeline =
            ds4_gpu_hot_pipeline(g_core_softplus_sqrt_pipeline,
                                    "kernel_core_softplus_sqrt_f32_4");
        ok = softplus_sqrt_pipeline &&
             ds4_gpu_encode_unary_f32_rows(cb,
                                             softplus_sqrt_pipeline,
                                             logitsbuf,
                                             logits_off,
                                             probsbuf,
                                             probs_off,
                                             n_expert,
                                             1,
                                             1,
                                             0.0f,
                                             0.0f);
    } else {
        ok = ds4_gpu_encode_unary_f32_rows(cb,
                                             g_unary_softplus_pipeline,
                                             logitsbuf,
                                             logits_off,
                                             probsbuf,
                                             probs_off,
                                             n_expert,
                                             n_tokens,
                                             1,
                                             0.0f,
                                             0.0f) &&
             ds4_gpu_encode_unary_f32_rows(cb,
                                             g_unary_sqrt_pipeline,
                                             probsbuf,
                                             probs_off,
                                             probsbuf,
                                             probs_off,
                                             n_expert,
                                             n_tokens,
                                             1,
                                             0.0f,
                                             0.0f);
    }
    if (!ok) return 0;

    if (mixed_visual) {
        if (!g_core_router_select_visual_batch_pipeline ||
            n_expert != 256u || n_expert_used != 6u) return 0;
        ds4_gpu_core_router_select_visual_args args = {
            .hash_rows = hash_rows,
            .vocab_size = vocab_size,
            .n_tokens = n_tokens,
            .has_bias = has_bias ? 1u : 0u,
            .hash_mode = hash_mode ? 1u : 0u,
        };
        const float zero_f32 = 0.0f;
        const int32_t zero_i32 = 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:g_core_router_select_visual_batch_pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:probsbuf offset:probs_off atIndex:1];
        if (has_bias) [enc setBuffer:biasbuf offset:bias_off atIndex:2];
        else [enc setBytes:&zero_f32 length:sizeof(zero_f32) atIndex:2];
        [enc setBuffer:visual_biasbuf offset:visual_bias_off atIndex:3];
        if (hash_mode) [enc setBuffer:hashbuf offset:hash_off atIndex:4];
        else [enc setBytes:&zero_i32 length:sizeof(zero_i32) atIndex:4];
        [enc setBuffer:tokensbuf offset:tokens_off atIndex:5];
        [enc setBuffer:selectedbuf offset:selected_off atIndex:6];
        [enc setThreadgroupMemoryLength:
                256u * (sizeof(float) + sizeof(int32_t)) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(n_tokens, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        ok = 1;
    } else if (hash_mode) {
        ok = ds4_gpu_encode_get_rows_i32_token_rows(cb,
                                                      hashbuf,
                                                      hash_off,
                                                      tokensbuf,
                                                      tokens_off,
                                                      single_token,
                                                      selectedbuf,
                                                      selected_off,
                                                      hash_rows,
                                                      n_expert_used,
                                                      n_tokens);
    } else {
        ds4_gpu_tensor *score_tensor = probs;
        DS4MetalTensor *selection_view = nil;

        if (has_bias) {
            if (!biasbuf ||
                !ds4_gpu_ensure_scratch_buffer(&g_router_selection_buffer,
                                                 &g_router_selection_bytes,
                                                 probs_bytes,
                                                 "ds4_router_selection")) {
                return 0;
            }

            ds4_gpu_bin_args add_args = ds4_gpu_make_bin_rows_args(n_expert, n_tokens, n_expert);
            ok = ds4_gpu_encode_bin_f32_rows(cb,
                                               g_add_pipeline,
                                               &add_args,
                                               probsbuf,
                                               probs_off,
                                               biasbuf,
                                               bias_off,
                                               g_router_selection_buffer,
                                               0);
            if (!ok) return 0;

            selection_view = [DS4MetalTensor new];
            selection_view.buffer = g_router_selection_buffer;
            selection_view.offset = 0;
            selection_view.bytes = probs_bytes;
            selection_view.owner = 0;
            score_tensor = (__bridge ds4_gpu_tensor *)selection_view;
        }

        ok = ds4_gpu_indexer_topk_tensor(selected, score_tensor, n_expert, n_tokens, n_expert_used) != 0;
    }
    if (!ok) return 0;

    const bool use_batch_weights_fusion =
        flash_router_fast_path && !g_quality_mode && n_tokens > 1u &&
        g_core_router_weights_batch_pipeline != nil &&
        ds4_gpu_device_name_contains("M3") &&
        getenv("DS4_METAL_DISABLE_ROUTER_WEIGHTS_BATCH_FUSION") == NULL &&
        getenv("DS4_METAL_DISABLE_ROUTER_SELECT_FUSION") == NULL;
    if (use_batch_weights_fusion) {
        const float scale = expert_weight_scale;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:g_core_router_weights_batch_pipeline];
        [enc setBytes:&scale length:sizeof(scale) atIndex:0];
        [enc setBuffer:probsbuf offset:probs_off atIndex:1];
        [enc setBuffer:selectedbuf offset:selected_off atIndex:2];
        [enc setBuffer:weightsbuf offset:weights_off atIndex:3];
        [enc setThreadgroupMemoryLength:40u * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(n_tokens, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(6, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return 1;
    }

    if (flash_router_fast_path && !g_quality_mode && n_tokens == 1) {
        id<MTLComputePipelineState> router_weights_pipeline =
            ds4_gpu_hot_pipeline(g_core_router_weights_one_pipeline,
                                    "kernel_core_router_weights_one");
        if (!router_weights_pipeline) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:router_weights_pipeline];
        [enc setBuffer:probsbuf offset:probs_off atIndex:0];
        [enc setBuffer:selectedbuf offset:selected_off atIndex:1];
        [enc setBuffer:weightsbuf offset:weights_off atIndex:2];
        [enc dispatchThreads:MTLSizeMake(6, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(6, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return 1;
    }

    const NSUInteger sum_bytes = (NSUInteger)n_tokens * sizeof(float);
    if (!ds4_gpu_ensure_scratch_buffer(&g_router_weight_sum_buffer,
                                         &g_router_weight_sum_bytes,
                                         sum_bytes,
                                         "ds4_router_weight_sum")) {
        return 0;
    }

    ok = ds4_gpu_encode_get_rows_f32_router_weights(cb,
                                                      probsbuf,
                                                      probs_off,
                                                      selectedbuf,
                                                      selected_off,
                                                      weightsbuf,
                                                      weights_off,
                                                      n_expert,
                                                      n_expert_used,
                                                      n_tokens) &&
         ds4_gpu_encode_sum_rows_f32(cb,
                                       weightsbuf,
                                       weights_off,
                                       g_router_weight_sum_buffer,
                                       0,
                                       n_expert_used,
                                       n_tokens) &&
         ds4_gpu_encode_unary_f32_rows(cb,
                                         g_unary_clamp_pipeline,
                                         g_router_weight_sum_buffer,
                                         0,
                                         g_router_weight_sum_buffer,
                                         0,
                                         1,
                                         n_tokens,
                                         0,
                                         6.103515625e-5f,
                                         ds4_gpu_positive_infinity());
    if (!ok) return 0;

    ds4_gpu_bin_args div_args = ds4_gpu_make_bin_rowwise_scalar_args(n_expert_used, n_tokens);
    const float scale = expert_weight_scale;
    ds4_gpu_bin_args scale_args = ds4_gpu_make_bin_rows_args(n_expert_used, n_tokens, 1);

    ok = ds4_gpu_encode_bin_f32_rows(cb,
                                       g_bin_div_row_pipeline,
                                       &div_args,
                                       weightsbuf,
                                       weights_off,
                                       g_router_weight_sum_buffer,
                                       0,
                                       weightsbuf,
                                       weights_off);
    if (!ok) return 0;

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:g_bin_mul_scalar_pipeline];
    [enc setBytes:&scale_args length:sizeof(scale_args) atIndex:0];
    [enc setBuffer:weightsbuf offset:weights_off atIndex:1];
    [enc setBytes:&scale length:sizeof(scale) atIndex:2];
    [enc setBuffer:weightsbuf offset:weights_off atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)scale_args.ne1,
                                          (NSUInteger)scale_args.ne2,
                                          (NSUInteger)scale_args.ne3)
         threadsPerThreadgroup:MTLSizeMake(ds4_gpu_bin_threads(n_expert_used, g_bin_mul_scalar_pipeline), 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);

    return 1;
}

int ds4_gpu_router_select_tensor(
        ds4_gpu_tensor       *selected,
        ds4_gpu_tensor       *weights,
        ds4_gpu_tensor       *probs,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                bias_offset,
        uint64_t                hash_offset,
        uint32_t                hash_rows,
        uint32_t                token,
        uint32_t                n_expert,
        uint32_t                n_expert_used,
        float                   expert_weight_scale,
        uint32_t                n_expert_groups,
        uint32_t                n_group_used,
        bool                    has_bias,
        bool                    hash_mode,
        const ds4_gpu_tensor *logits) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!selected || !weights || !probs || !logits || !model_map ||
        n_expert == 0 || n_expert_used == 0) return 0;
    if (hash_mode && token >= hash_rows) return 0;
    if (n_expert_groups > 1u || n_group_used > 0u) {
        fprintf(stderr, "ds4: Metal router group gating is not part of this DeepSeek V4 path\n");
        return 0;
    }

    @autoreleasepool {
        id<MTLBuffer> logitsbuf = ds4_gpu_tensor_buffer(logits);
        id<MTLBuffer> selectedbuf = ds4_gpu_tensor_buffer(selected);
        id<MTLBuffer> weightsbuf = ds4_gpu_tensor_buffer(weights);
        id<MTLBuffer> probsbuf = ds4_gpu_tensor_buffer(probs);
        if (!logitsbuf || !selectedbuf || !weightsbuf || !probsbuf ||
            ds4_gpu_tensor_bytes(logits) < (uint64_t)n_expert * sizeof(float) ||
            ds4_gpu_tensor_bytes(selected) < (uint64_t)n_expert_used * sizeof(int) ||
            ds4_gpu_tensor_bytes(weights) < (uint64_t)n_expert_used * sizeof(float) ||
            ds4_gpu_tensor_bytes(probs) < (uint64_t)n_expert * sizeof(float)) {
            fprintf(stderr, "ds4: Metal router select received undersized buffers\n");
            return 0;
        }

        uint64_t bias_inner = 0;
        uint64_t hash_inner = 0;
        id<MTLBuffer> biasbuf = nil;
        id<MTLBuffer> hashbuf = nil;
        NSUInteger bias_set_offset = 0;
        NSUInteger hash_set_offset = 0;
        if (has_bias && !hash_mode) {
            const uint64_t bias_bytes = (uint64_t)n_expert * sizeof(float);
            biasbuf = ds4_gpu_wrap_model_range(model_map, model_size, bias_offset, bias_bytes, &bias_inner);
            if (!biasbuf) return 0;
            bias_set_offset = (NSUInteger)bias_inner;
        }
        if (hash_mode) {
            const uint64_t hash_bytes = (uint64_t)hash_rows * n_expert_used * sizeof(int32_t);
            hashbuf = ds4_gpu_wrap_model_range(model_map, model_size, hash_offset, hash_bytes, &hash_inner);
            if (!hashbuf) return 0;
            hash_set_offset = (NSUInteger)hash_inner;
        }

        const bool had_batch = g_batch_cb != nil;
        if (!had_batch && ds4_gpu_begin_commands() == 0) return 0;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        const int32_t token_i32 = (int32_t)token;
        int ok = cb &&
                 ds4_gpu_encode_router_select(cb,
                                                      selected,
                                                      weights,
                                                      probs,
                                                      logitsbuf,
                                                      ds4_gpu_tensor_offset(logits),
                                                      biasbuf,
                                                      bias_set_offset,
                                                      hashbuf,
                                                      hash_set_offset,
                                                      nil,
                                                      0,
                                                      nil,
                                                      0,
                                                      &token_i32,
                                                      hash_rows,
                                                      0,
                                                      1,
                                                      n_expert,
                                                      n_expert_used,
                                                      expert_weight_scale,
                                                      has_bias && !hash_mode,
                                                      hash_mode,
                                                      false);
        if (!had_batch) {
            ok = ds4_gpu_end_commands() != 0 && ok;
        }
        if (!ok) return 0;
    }

    return 1;
}

int ds4_gpu_router_select_rows_tensor(
        ds4_gpu_tensor       *selected,
        ds4_gpu_tensor       *weights,
        ds4_gpu_tensor       *probs,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              bias_offset,
        bool                  has_bias,
        uint32_t              n_expert,
        uint32_t              n_expert_used,
        float                 expert_weight_scale,
        const ds4_gpu_tensor *logits,
        uint32_t              rows) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!selected || !weights || !probs || !logits || !model_map || rows == 0 || g_batch_cb == nil ||
        g_quality_mode || n_expert <= 256u || n_expert > 512u || (n_expert & 3u) != 0u || n_expert_used != 6u ||
        getenv("DS4_METAL_DISABLE_ROUTER_SELECT_WIDE") != NULL) return 0;
    if (ds4_gpu_tensor_bytes(logits) < (uint64_t)rows * n_expert * sizeof(float) ||
        ds4_gpu_tensor_bytes(probs) < (uint64_t)rows * n_expert * sizeof(float) ||
        ds4_gpu_tensor_bytes(selected) < (uint64_t)rows * n_expert_used * sizeof(int32_t) ||
        ds4_gpu_tensor_bytes(weights) < (uint64_t)rows * n_expert_used * sizeof(float) ||
        (ds4_gpu_tensor_offset(logits) & 15u) != 0u || (ds4_gpu_tensor_offset(probs) & 15u) != 0u) return 0;
    @autoreleasepool {
        id<MTLComputePipelineState> wide = ds4_gpu_get_pipeline("kernel_core_router_select_weights_one_wide");
        if (!wide || wide.maxTotalThreadsPerThreadgroup < 512u) return 0;
        uint64_t bias_inner = 0;
        id<MTLBuffer> biasbuf = has_bias ? ds4_gpu_wrap_model_range(model_map, model_size, bias_offset,
            (uint64_t)n_expert * sizeof(float), &bias_inner) : nil;
        if (has_bias && !biasbuf) return 0;
        struct { uint32_t n_expert, has_bias; float scale; uint32_t n_used, sort_regs; } wargs = {
            n_expert, has_bias ? 1u : 0u, expert_weight_scale, 6u, ds4_gpu_router_sort_regs(),
        };
        const float zero_f32 = 0.0f;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(g_batch_cb);
        [enc setComputePipelineState:wide];
        [enc setBytes:&wargs length:sizeof(wargs) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(logits) offset:ds4_gpu_tensor_offset(logits) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(probs) offset:ds4_gpu_tensor_offset(probs) atIndex:2];
        if (has_bias) [enc setBuffer:biasbuf offset:(NSUInteger)bias_inner atIndex:3];
        else [enc setBytes:&zero_f32 length:sizeof(zero_f32) atIndex:3];
        [enc setBuffer:ds4_gpu_tensor_buffer(selected) offset:ds4_gpu_tensor_offset(selected) atIndex:4];
        [enc setBuffer:ds4_gpu_tensor_buffer(weights) offset:ds4_gpu_tensor_offset(weights) atIndex:5];
        [enc setThreadgroupMemoryLength:1536u * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
        ds4_gpu_end_compute_encoder(g_batch_cb, enc);
    }
    return 1;
}

int ds4_gpu_router_select_batch_tensor(
        ds4_gpu_tensor       *selected,
        ds4_gpu_tensor       *weights,
        ds4_gpu_tensor       *probs,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                bias_offset,
        uint64_t                hash_offset,
        uint32_t                hash_rows,
        uint32_t                n_expert_groups,
        uint32_t                n_group_used,
        bool                    has_bias,
        bool                    hash_mode,
        const ds4_gpu_tensor *logits,
        const ds4_gpu_tensor *tokens,
        uint32_t                n_expert,
        uint32_t                n_expert_used,
        float                   expert_weight_scale,
        uint32_t                n_tokens) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!selected || !weights || !probs || !logits || !tokens || !model_map ||
        n_expert == 0 || n_expert_used == 0 || n_tokens == 0) return 0;
    if (n_expert_groups > 1u || n_group_used > 0u) {
        fprintf(stderr, "ds4: Metal router group gating is not part of this DeepSeek V4 path\n");
        return 0;
    }

    @autoreleasepool {
        id<MTLBuffer> logitsbuf = ds4_gpu_tensor_buffer(logits);
        id<MTLBuffer> selectedbuf = ds4_gpu_tensor_buffer(selected);
        id<MTLBuffer> weightsbuf = ds4_gpu_tensor_buffer(weights);
        id<MTLBuffer> probsbuf = ds4_gpu_tensor_buffer(probs);
        id<MTLBuffer> tokensbuf = ds4_gpu_tensor_buffer(tokens);
        if (!logitsbuf || !selectedbuf || !weightsbuf || !probsbuf || !tokensbuf ||
            ds4_gpu_tensor_bytes(logits) < (uint64_t)n_tokens * n_expert * sizeof(float) ||
            ds4_gpu_tensor_bytes(selected) < (uint64_t)n_tokens * n_expert_used * sizeof(int) ||
            ds4_gpu_tensor_bytes(weights) < (uint64_t)n_tokens * n_expert_used * sizeof(float) ||
            ds4_gpu_tensor_bytes(probs) < (uint64_t)n_tokens * n_expert * sizeof(float) ||
            ds4_gpu_tensor_bytes(tokens) < (uint64_t)n_tokens * sizeof(int32_t)) {
            fprintf(stderr, "ds4: Metal router batch select received undersized buffers\n");
            return 0;
        }

        uint64_t bias_inner = 0;
        uint64_t hash_inner = 0;
        id<MTLBuffer> biasbuf = nil;
        id<MTLBuffer> hashbuf = nil;
        NSUInteger bias_set_offset = 0;
        NSUInteger hash_set_offset = 0;
        if (has_bias && !hash_mode) {
            const uint64_t bias_bytes = (uint64_t)n_expert * sizeof(float);
            biasbuf = ds4_gpu_wrap_model_range(model_map, model_size, bias_offset, bias_bytes, &bias_inner);
            if (!biasbuf) return 0;
            bias_set_offset = (NSUInteger)bias_inner;
        }
        if (hash_mode) {
            const uint64_t hash_bytes = (uint64_t)hash_rows * n_expert_used * sizeof(int32_t);
            hashbuf = ds4_gpu_wrap_model_range(model_map, model_size, hash_offset, hash_bytes, &hash_inner);
            if (!hashbuf) return 0;
            hash_set_offset = (NSUInteger)hash_inner;
        }

        const bool had_batch = g_batch_cb != nil;
        if (!had_batch && ds4_gpu_begin_commands() == 0) return 0;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        int ok = cb &&
                 ds4_gpu_encode_router_select(cb,
                                                      selected,
                                                      weights,
                                                      probs,
                                                      logitsbuf,
                                                      ds4_gpu_tensor_offset(logits),
                                                      biasbuf,
                                                      bias_set_offset,
                                                      hashbuf,
                                                      hash_set_offset,
                                                      tokensbuf,
                                                      ds4_gpu_tensor_offset(tokens),
                                                      nil,
                                                      0,
                                                      NULL,
                                                      hash_rows,
                                                      0,
                                                      n_tokens,
                                                      n_expert,
                                                      n_expert_used,
                                                      expert_weight_scale,
                                                      has_bias && !hash_mode,
                                                      hash_mode,
                                                      false);
        if (!had_batch) {
            ok = ds4_gpu_end_commands() != 0 && ok;
        }
        if (!ok) return 0;
    }

    return 1;
}

static bool ds4_gpu_mxfp4_moe_decode_nsg1_enabled(uint32_t n_tokens) {
    if (n_tokens != 1) return false;
    return ds4_gpu_device_is_pre_m5_apple_silicon() &&
           getenv("DS4_METAL_DISABLE_PRE_M5_MXFP4_MOE_DECODE_NSG1") == NULL;
}

static bool g_core_moe_pair_q2;

void ds4_gpu_core_moe_pair_take_q2(bool on) { g_core_moe_pair_q2 = on; }

static bool g_core_moe_pair_split;

void ds4_gpu_core_moe_pair_take_split(bool on) { g_core_moe_pair_split = on; }

static bool core_moe_pair_takes(uint32_t gate_type, uint32_t down_type, const ds4_gpu_tensor *add_in) {
    static int env = -1, q2_env = 0, q4_env = 1;
    if (env < 0) {
        const char *v = getenv("DS4_METAL_PAIR_EXPERTS");
        env = v != NULL;
        if (v) {
            q2_env = strcmp(v, "Q4_K") != 0 && strcmp(v, "0") != 0;
            q4_env = strcmp(v, "Q2_K") != 0 && strcmp(v, "0") != 0;
        }
    }
    const bool q2 = env ? q2_env : g_core_moe_pair_q2;
    const bool q4 = env ? q4_env : true;
    const bool fmt = (q2 && gate_type == DS4_METAL_TENSOR_Q2_K) || (q4 && gate_type == DS4_METAL_TENSOR_Q4_K);
    const bool down_ok = down_type == DS4_METAL_TENSOR_Q2_K || down_type == DS4_METAL_TENSOR_Q4_K ||
                         down_type == DS4_METAL_TENSOR_Q5_K || down_type == DS4_METAL_TENSOR_Q6_K;
    const bool share_split = g_core_moe_pair_split && g_tp_split_world > 1 && !ds4_gpu_tp_expert_slots_on();
    const bool takes = fmt && down_ok && !add_in &&
                       ((g_tp_split_world <= 1 && g_tp_split_world_saved <= 1) || share_split) &&
                       !g_ssd_streaming_mode && g_routed_moe_selected_override_n == 0;
    static bool said_q2 = false, said_q4 = false;
    bool *said = gate_type == DS4_METAL_TENSOR_Q2_K ? &said_q2 : &said_q4;
    if (takes && !*said) {
        *said = true;
        fprintf(stderr, "ds4: the routed experts' %s layers run the pair/down kernels\n",
                gate_type == DS4_METAL_TENSOR_Q2_K ? "Q2_K" : "Q4_K");
    }
    return takes;
}

bool ds4_gpu_core_moe_pair_takes_types(uint32_t gate_type, uint32_t down_type) {
    return core_moe_pair_takes(gate_type, down_type, NULL);
}

static bool core_routed_iq2_pair_pack2(uint32_t gate_type, uint32_t n_tokens, uint32_t n_expert,
                                       uint32_t n_total_expert, uint32_t expert_in_dim, uint32_t expert_mid_dim) {
    const char *pack2_any_env = getenv("DS4_METAL_IQ2_PACK2_ANY");
    return gate_type == DS4_METAL_TENSOR_IQ2_XXS && n_tokens == 1 &&
           ((n_expert == 6 && n_total_expert == 256) ||
            !(pack2_any_env && strcmp(pack2_any_env, "0") == 0)) &&
           expert_in_dim % 256u == 0 && expert_in_dim >= 1024u && expert_mid_dim % 16u == 0 &&
           getenv("DS4_METAL_DISABLE_M5_IQ2_PAIR_PACK2") == NULL &&
           ds4_gpu_device_is_m5_apple_silicon();
}

static bool core_routed_fuse_pair_swiglu(bool write_clamped_moe, id<MTLComputePipelineState> pair_swiglu_pipeline) {
    return !g_quality_mode &&
           !write_clamped_moe &&
           getenv("DS4_METAL_DISABLE_ROUTED_PAIR_SWIGLU_FUSION") == NULL &&
           pair_swiglu_pipeline != nil;
}

static id<MTLComputePipelineState> core_routed_q2_slot_sum_pipeline(uint32_t down_type, uint32_t n_tokens,
                                                                    uint32_t n_expert, uint32_t out_dim,
                                                                    int32_t *nr0_out) {
    if (down_type != DS4_METAL_TENSOR_Q2_K || n_tokens != 1 ||
        n_expert < 2 || n_expert > 8 || g_quality_mode ||
        (getenv("DS4_METAL_Q2_SLOT_SUM") &&
         strcmp(getenv("DS4_METAL_Q2_SLOT_SUM"), "0") == 0)) {
        return nil;
    }
    const uint64_t req_nr = ds4_gpu_env_u64("DS4_METAL_Q2_SLOT_SUM_NR", 4u, 4u, 8u);
    const bool use_nr8 = req_nr == 8u && out_dim >= 1024u;
    const bool rbf16 = ds4_gpu_store_bf16_wanted();
    if (nr0_out) *nr0_out = use_nr8 ? 8 : 4;
    return ds4_gpu_get_pipeline(
        use_nr8 ? (rbf16 ? "kernel_mul_mv_id_q2_K_slot_sum_nr8_f32_rbf16" : "kernel_mul_mv_id_q2_K_slot_sum_nr8_f32")
                : (rbf16 ? "kernel_mul_mv_id_q2_K_slot_sum_f32_rbf16" : "kernel_mul_mv_id_q2_K_slot_sum_f32"));
}

static bool core_routed_direct_down_sum(uint32_t n_tokens, uint32_t n_expert, bool use_q2_slot_sum,
                                        id<MTLComputePipelineState> down_sum6_pipeline) {
    static int glm_direct_sum = -1;
    if (glm_direct_sum < 0) glm_direct_sum = getenv("DS4_METAL_GLM_DIRECT_SUM") != NULL;
    return !g_quality_mode &&
           (n_expert == 6 || use_q2_slot_sum ||
            (n_expert == 8 && (g_tp_split_world > 1 || glm_direct_sum))) &&
           n_tokens == 1 &&
           down_sum6_pipeline != nil;
}

typedef struct {
    uint32_t gate_type, down_type, n_tokens, n_expert, n_total_expert, expert_in_dim, expert_mid_dim, out_dim;
    uint64_t gate_row_bytes, gate_expert_bytes, down_row_bytes, down_expert_bytes;
    uint32_t first_expert, n_bind_expert;
    bool no_add_in, force_resident, write_clamped_moe, fuse_pair_swiglu, direct_down_sum, use_q2_slot_sum;
} core_parallel_route;

static bool core_parallel_ffn_route_takes(const core_parallel_route *r) {
    const bool iq2_q2 = r->gate_type == DS4_METAL_TENSOR_IQ2_XXS && r->down_type == DS4_METAL_TENSOR_Q2_K;
    const bool iq2_q2_shape =
        iq2_q2 && r->n_tokens == 1 &&
        r->expert_in_dim == 4096 && r->expert_mid_dim == 2048 &&
        r->out_dim == 4096 && r->gate_row_bytes == 1056 &&
        r->gate_expert_bytes == 2162688 && r->down_row_bytes == 672 &&
        r->down_expert_bytes == 2752512;
    const bool resident = r->no_add_in && (r->force_resident || !g_ssd_streaming_mode) && !r->write_clamped_moe;
    const bool whole = r->first_expert == 0 && r->n_bind_expert == r->n_total_expert &&
                       g_tp_split_rank == 0 && g_tp_split_world == 1;
    const bool split = g_tp_split_world >= 2 && g_tp_split_rank < g_tp_split_world;
    const bool parallel_iq2_route =
        iq2_q2_shape && r->n_expert == 6 && r->n_total_expert == 256 && whole && resident &&
        r->fuse_pair_swiglu && r->direct_down_sum;
    const bool parallel_mxfp4_tp_route =
        r->gate_type == DS4_METAL_TENSOR_MXFP4 &&
        r->down_type == DS4_METAL_TENSOR_MXFP4 &&
        r->n_tokens == 1 && r->n_expert == 6 && r->n_total_expert == 256 &&
        r->expert_in_dim == 4096 && r->expert_mid_dim == 2048 &&
        r->out_dim == 4096 && r->gate_row_bytes == 2176 &&
        r->gate_expert_bytes == 4456448 && r->down_row_bytes == 1088 &&
        r->down_expert_bytes == 4456448 &&
        ((g_tp_split_rank == 0 && r->first_expert == 0u) ||
         (g_tp_split_rank == 1 &&
          r->first_expert + r->n_bind_expert == r->n_total_expert)) &&
        g_tp_split_world == 2 && resident && r->fuse_pair_swiglu && r->direct_down_sum;
    const bool parallel_glm_iq2_route =
        iq2_q2_shape && r->n_expert == 8 && r->n_total_expert == 288 && whole && resident &&
        r->fuse_pair_swiglu && (!r->direct_down_sum || r->use_q2_slot_sum);
    const bool parallel_glm_iq2_tp_route =
        iq2_q2_shape && r->n_expert == 8 && r->n_total_expert == 288 && split && resident &&
        r->fuse_pair_swiglu && r->direct_down_sum;
    const bool parallel_v4_iq2_tp_route =
        iq2_q2_shape && r->n_expert == 6 && r->n_total_expert == 256 && split && resident &&
        r->fuse_pair_swiglu && r->direct_down_sum;
    return parallel_iq2_route || parallel_mxfp4_tp_route || parallel_glm_iq2_route ||
           parallel_glm_iq2_tp_route || parallel_v4_iq2_tp_route;
}

bool ds4_gpu_parallel_ffn_routed_takes(
        uint32_t gate_type,
        uint32_t down_type,
        uint32_t n_expert,
        uint32_t n_total_expert,
        uint32_t expert_in_dim,
        uint32_t expert_mid_dim,
        uint32_t out_dim,
        uint64_t gate_expert_bytes,
        uint64_t gate_row_bytes,
        uint64_t down_expert_bytes,
        uint64_t down_row_bytes,
        bool     force_resident) {
    if (!g_initialized && !ds4_gpu_init()) return false;
    if (gate_type != DS4_METAL_TENSOR_IQ2_XXS || down_type != DS4_METAL_TENSOR_Q2_K) return false;
    @autoreleasepool {
        uint32_t first_expert = 0;
        uint32_t n_bind_expert = 0;
        ds4_gpu_tp_expert_range(n_total_expert, &first_expert, &n_bind_expert);
        const bool write_clamped_moe = getenv("DS4_METAL_MOE_WRITE_CLAMPED_ACT") != NULL;
        id<MTLComputePipelineState> pair = g_moe_mul_mv_id_iq2_xxs_pair_swiglu_pipeline;
        if (core_routed_iq2_pair_pack2(gate_type, 1u, n_expert, n_total_expert, expert_in_dim, expert_mid_dim) &&
            g_moe_mul_mv_id_iq2_xxs_pair_swiglu_pack2_pipeline) {
            pair = g_moe_mul_mv_id_iq2_xxs_pair_swiglu_pack2_pipeline;
        }
        id<MTLComputePipelineState> down = g_moe_mul_mv_id_q2_k_sum6_pipeline;
        id<MTLComputePipelineState> slot = core_routed_q2_slot_sum_pipeline(down_type, 1u, n_expert, out_dim, NULL);
        if (slot) down = slot;
        const bool use_q2_slot_sum = slot != nil;
        const core_parallel_route route = {
            gate_type, down_type, 1u, n_expert, n_total_expert, expert_in_dim, expert_mid_dim, out_dim,
            gate_row_bytes, gate_expert_bytes, down_row_bytes, down_expert_bytes, first_expert, n_bind_expert,
            true, force_resident, write_clamped_moe, core_routed_fuse_pair_swiglu(write_clamped_moe, pair),
            core_routed_direct_down_sum(1u, n_expert, use_q2_slot_sum, down), use_q2_slot_sum,
        };
        return core_parallel_ffn_route_takes(&route);
    }
}

static int core_routed_moe_rows(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *gate,
        ds4_gpu_tensor       *up,
        ds4_gpu_tensor       *mid,
        ds4_gpu_tensor       *experts,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                gate_offset,
        uint64_t                up_offset,
        uint64_t                down_offset,
        uint32_t                gate_type,
        uint32_t                down_type,
        uint64_t                gate_expert_bytes,
        uint64_t                gate_row_bytes,
        uint64_t                down_expert_bytes,
        uint64_t                down_row_bytes,
        uint32_t                expert_in_dim,
        uint32_t                expert_mid_dim,
        uint32_t                out_dim,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *weights,
        uint32_t                n_total_expert,
        uint32_t                n_expert,
        float                   clamp,
        const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *add_in,
        uint32_t                layer_index,
        bool                    force_resident,
        uint32_t                rows) {
    BOOL parallel_ffn_scope
        __attribute__((cleanup(ds4_gpu_parallel_ffn_scope_cleanup))) =
            g_parallel_q8_pending;
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (rows == 0u) return 0;
    static int tp_rows = -1;
    if (tp_rows < 0) {
        const char *v = getenv("DS4_METAL_TP_ROUTED_ROWS");
        tp_rows = !(v && strcmp(v, "0") == 0);
    }
    const bool shared_down = g_routed_shared_down.pending;
    bool shared_down_done = false;
    g_routed_shared_down.pending = false;
    if (shared_down && g_routed_shared_down.rows != rows) return 0;
    if (rows > 1u && (shared_down != (add_in != NULL) || core_moe_pair_takes(gate_type, down_type, add_in) ||
                      (g_tp_split_world > 1 && !tp_rows) || g_quality_mode ||
                      (g_ssd_streaming_mode && !force_resident) || g_parallel_q8_pending || g_parallel_ffn_mode ||
                      (gate_type != DS4_METAL_TENSOR_IQ2_XXS && gate_type != DS4_METAL_TENSOR_MXFP4)))
        return 0;
    if (core_moe_pair_takes(gate_type, down_type, add_in)) {
        if (shared_down) return 0;
        return ds4_gpu_core_moe_pair_one_tensor(out, mid, model_map, model_size, gate_offset, up_offset, down_offset,
                                                gate_type, gate_type, down_type, gate_expert_bytes, gate_row_bytes,
                                                gate_expert_bytes, gate_row_bytes, down_expert_bytes, down_row_bytes,
                                                expert_in_dim, expert_mid_dim, out_dim, selected, weights,
                                                n_total_expert, n_expert, clamp, layer_index, x, force_resident);
    }
    selected = ds4_gpu_tp_slot_mask(selected, rows, n_expert, layer_index);
    if (!selected) return 0;
    uint32_t first_expert = 0;
    uint32_t n_bind_expert = 0;
    ds4_gpu_tp_expert_range(n_total_expert, &first_expert, &n_bind_expert);
    const int32_t tp_expert_base_host = (int32_t)first_expert;
    const uint64_t gate_blob = gate_offset, up_blob = up_offset, down_blob = down_offset;
    gate_offset += (uint64_t)first_expert * gate_expert_bytes;
    up_offset += (uint64_t)first_expert * gate_expert_bytes;
    down_offset += (uint64_t)first_expert * down_expert_bytes;

    if (!out || !gate || !up || !mid || !x || !model_map || !selected || !weights ||
        n_total_expert == 0 || n_expert == 0 ||
        n_expert > DS4_METAL_MAX_ROUTED_EXPERT_USED ||
        gate_expert_bytes == 0 || down_expert_bytes == 0 ||
        gate_row_bytes == 0 || down_row_bytes == 0) {
        if (getenv("DS4_GLM_TP_DEBUG")) fprintf(stderr, "ds4: routed_moe_one silent return at line %d\n", 32044);
        return 0;
    }
    if ((expert_in_dim % 256u) != 0 || (expert_mid_dim % 256u) != 0) { if (getenv("DS4_GLM_TP_DEBUG")) fprintf(stderr, "ds4: routed_moe_one silent return at line %d\n", 32047); return 0; }
    ds4_gpu_stream_expert_cache_note_token(layer_index);

    @autoreleasepool {
        id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(x);
        id<MTLBuffer> gatebuf = ds4_gpu_tensor_buffer(gate);
        id<MTLBuffer> upbuf = ds4_gpu_tensor_buffer(up);
        id<MTLBuffer> midbuf = ds4_gpu_tensor_buffer(mid);
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out);
        id<MTLBuffer> expertsbuf = ds4_gpu_tensor_buffer(experts);
        id<MTLBuffer> selectedbuf = ds4_gpu_tensor_buffer(selected);
        id<MTLBuffer> selected_exec_buf = selectedbuf;
        NSUInteger selected_exec_off = ds4_gpu_tensor_offset(selected);
        id<MTLBuffer> weightsbuf = ds4_gpu_tensor_buffer(weights);
        const uint64_t x_bytes = (uint64_t)rows * expert_in_dim * sizeof(float);
        const uint64_t mid_bytes = (uint64_t)rows * n_expert * expert_mid_dim * sizeof(float);
        const uint64_t out_bytes = (uint64_t)rows * out_dim * sizeof(float);
        if (!xbuf || !gatebuf || !upbuf || !midbuf || !outbuf || !selectedbuf || !weightsbuf ||
            ds4_gpu_tensor_bytes(x) < x_bytes ||
            ds4_gpu_tensor_bytes(gate) < mid_bytes ||
            ds4_gpu_tensor_bytes(up) < mid_bytes ||
            ds4_gpu_tensor_bytes(mid) < mid_bytes ||
            ds4_gpu_tensor_bytes(out) < out_bytes ||
            ds4_gpu_tensor_bytes(selected) < (uint64_t)rows * n_expert * sizeof(int) ||
            ds4_gpu_tensor_bytes(weights) < (uint64_t)rows * n_expert * sizeof(float)) {
            fprintf(stderr, "ds4: Metal routed tensor MoE received undersized activation buffers\n");
            return 0;
        }
        if (n_expert > 1 &&
            (!expertsbuf ||
             ds4_gpu_tensor_bytes(experts) < (uint64_t)n_expert * out_dim * sizeof(float))) {
            fprintf(stderr, "ds4: Metal routed tensor MoE received undersized expert output buffer\n");
            return 0;
        }

        if ((uint64_t)n_total_expert > UINT64_MAX / gate_expert_bytes ||
            (uint64_t)n_total_expert > UINT64_MAX / down_expert_bytes) {
            fprintf(stderr, "ds4: Metal routed MoE tensor byte size overflow\n");
            return 0;
        }
        const uint64_t gate_tensor_bytes = (uint64_t)n_bind_expert * gate_expert_bytes;
        const uint64_t down_tensor_bytes = (uint64_t)n_bind_expert * down_expert_bytes;
        uint64_t gate_inner = 0;
        uint64_t up_inner = 0;
        uint64_t down_inner = 0;
        id<MTLBuffer> gate_buf = nil;
        id<MTLBuffer> up_buf = nil;
        id<MTLBuffer> down_buf = nil;
        __unsafe_unretained id<MTLBuffer> gate_slot_bufs[DS4_METAL_MAX_ROUTED_EXPERT_USED] = { nil };
        __unsafe_unretained id<MTLBuffer> up_slot_bufs[DS4_METAL_MAX_ROUTED_EXPERT_USED] = { nil };
        __unsafe_unretained id<MTLBuffer> down_slot_bufs[DS4_METAL_MAX_ROUTED_EXPERT_USED] = { nil };
        ds4_gpu_stream_expert_cache_entry *stream_slot_entries[DS4_METAL_MAX_ROUTED_EXPERT_USED] = { NULL };
        NSUInteger gate_slot_offsets[DS4_METAL_MAX_ROUTED_EXPERT_USED] = { 0 };
        NSUInteger up_slot_offsets[DS4_METAL_MAX_ROUTED_EXPERT_USED] = { 0 };
        NSUInteger down_slot_offsets[DS4_METAL_MAX_ROUTED_EXPERT_USED] = { 0 };
        uint64_t stream_gate_abs_offsets[DS4_METAL_MAX_ROUTED_EXPERT_USED] = { 0 };
        uint64_t stream_up_abs_offsets[DS4_METAL_MAX_ROUTED_EXPERT_USED] = { 0 };
        uint64_t stream_down_abs_offsets[DS4_METAL_MAX_ROUTED_EXPERT_USED] = { 0 };
        id<MTLBuffer> stream_gate_addr_buf = nil;
        id<MTLBuffer> stream_up_addr_buf = nil;
        id<MTLBuffer> stream_down_addr_buf = nil;
        bool use_stream_expert_addr_table = false;
        bool use_stream_expert_masked_addr_table = false;
        bool use_stream_compact_addr_table = false;
        bool use_stream_expert_cache = false;
        bool use_stream_expert_split_candidate = false;
        bool use_stream_expert_split_deferred = false;
        bool stream_expert_split_completed = false;
        uint32_t stream_expert_resident_mask = 0;
        uint32_t stream_expert_missing_mask = 0;
        uint32_t stream_owned_mask = (n_expert >= 32u) ? 0xffffffffu : ((1u << n_expert) - 1u);
        __unsafe_unretained id<MTLBuffer> gate_group6_bufs[6] = { nil, nil, nil, nil, nil, nil };
        __unsafe_unretained id<MTLBuffer> up_group6_bufs[6] = { nil, nil, nil, nil, nil, nil };
        __unsafe_unretained id<MTLBuffer> down_group6_bufs[6] = { nil, nil, nil, nil, nil, nil };
        NSUInteger gate_group6_offsets[6] = { 0, 0, 0, 0, 0, 0 };
        NSUInteger up_group6_offsets[6] = { 0, 0, 0, 0, 0, 0 };
        NSUInteger down_group6_offsets[6] = { 0, 0, 0, 0, 0, 0 };
        __unsafe_unretained id<MTLBuffer> gate_group8_bufs[8] = { nil, nil, nil, nil, nil, nil, nil, nil };
        __unsafe_unretained id<MTLBuffer> up_group8_bufs[8] = { nil, nil, nil, nil, nil, nil, nil, nil };
        __unsafe_unretained id<MTLBuffer> down_group8_bufs[8] = { nil, nil, nil, nil, nil, nil, nil, nil };
        NSUInteger gate_group8_offsets[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
        NSUInteger up_group8_offsets[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
        NSUInteger down_group8_offsets[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
        __unsafe_unretained id<MTLBuffer> gate_group24_bufs[24] = { nil };
        __unsafe_unretained id<MTLBuffer> up_group24_bufs[24] = { nil };
        __unsafe_unretained id<MTLBuffer> down_group24_bufs[24] = { nil };
        NSUInteger gate_group24_offsets[24] = { 0 };
        NSUInteger up_group24_offsets[24] = { 0 };
        NSUInteger down_group24_offsets[24] = { 0 };
        DS4MetalQ4ExpertTable *gate_table = nil;
        DS4MetalQ4ExpertTable *up_table = nil;
        DS4MetalQ4ExpertTable *down_table = nil;
        id q4_table_layer_residency = nil;
        int32_t selected_ids[DS4_METAL_MAX_ROUTED_EXPERT_USED] = { 0 };

        const uint32_t n_tokens = 1;
        const uint32_t pair_rows = rows * n_expert;
        const uint64_t down_scratch_bytes = (uint64_t)pair_rows * out_dim * sizeof(float);
        if ((n_expert > 1 && !expertsbuf &&
             !ds4_gpu_ensure_scratch_buffer(&g_moe_down_scratch_buffer,
                                              &g_moe_down_scratch_bytes,
                                              (NSUInteger)down_scratch_bytes,
                                              "ds4_moe_down_scratch"))) {
            if (getenv("DS4_GLM_TP_DEBUG")) fprintf(stderr, "ds4: routed_moe_one silent return at line %d\n", 32148);
            return 0;
        }

        const uint32_t gate_nr0 = ds4_gpu_routed_mv_nr0(gate_type);
        const uint32_t down_nr0 = ds4_gpu_routed_mv_nr0(down_type);
        id<MTLComputePipelineState> gate_mv_pipeline = ds4_gpu_routed_mv_pipeline(gate_type);
        id<MTLComputePipelineState> down_mv_pipeline = ds4_gpu_routed_mv_pipeline(down_type);
        if (gate_nr0 == 0 || down_nr0 == 0 || !gate_mv_pipeline || !down_mv_pipeline) {
            fprintf(stderr, "ds4: unsupported Metal routed MoE quant types gate=%u down=%u\n",
                    gate_type, down_type);
            if (getenv("DS4_GLM_TP_DEBUG")) fprintf(stderr, "ds4: routed_moe_one silent return at line %d\n", 32158);
            return 0;
        }

        ds4_gpu_mul_mv_id_args gate_args =
            ds4_gpu_make_mul_mv_id_args(expert_in_dim, expert_mid_dim, n_total_expert,
                                          gate_row_bytes, gate_expert_bytes,
                                          1, n_expert, n_tokens, gate_nr0);
        ds4_gpu_mul_mv_id_args down_args =
            ds4_gpu_make_mul_mv_id_args(expert_mid_dim, out_dim, n_total_expert,
                                          down_row_bytes, down_expert_bytes,
                                          n_expert, n_expert, n_tokens, down_nr0);
        gate_args.tp_rank = g_tp_split_rank;
        gate_args.tp_world = g_tp_split_world;
        ds4_gpu_tp_own_fill(n_total_expert, &gate_args.tp_own_first, &gate_args.tp_own_count);
        gate_args.tp_expert_base = tp_expert_base_host;
        down_args.tp_rank = g_tp_split_rank;
        down_args.tp_world = g_tp_split_world;
        ds4_gpu_tp_own_fill(n_total_expert, &down_args.tp_own_first, &down_args.tp_own_count);
        down_args.tp_addend = add_in != NULL;
        down_args.tp_expert_base = tp_expert_base_host;

        const NSUInteger gate_smem = ds4_gpu_routed_mv_smem(gate_type);
        const NSUInteger down_smem = ds4_gpu_routed_mv_smem(down_type);
        const NSUInteger gate_nsg = ds4_gpu_routed_mv_nsg(gate_type);
        NSUInteger down_nsg = ds4_gpu_routed_mv_nsg(down_type);
        if (down_type == DS4_METAL_TENSOR_Q2_K) {
            const uint64_t want = ds4_gpu_env_u64("DS4_METAL_Q2_DOWN_NSG", 2u, 1u, 8u);
            if (want != down_nsg) {
                id<MTLComputePipelineState> p =
                    ds4_gpu_get_mul_mv_pipeline("kernel_mul_mv_id_q2_K_f32", (int16_t)want);
                if (p) {
                    down_mv_pipeline = p;
                    down_nsg = (NSUInteger)want;
                }
            }
        }
        const bool gate_rows_per_group_is_nr0 = ds4_gpu_routed_mv_rows_per_group_is_nr0(gate_type);
        const bool down_rows_per_group_is_nr0 = ds4_gpu_routed_mv_rows_per_group_is_nr0(down_type);
        int pair_swiglu_nsg = 2;
        int down_sum6_nsg = 2;
        int ok = 1;
        const bool write_clamped_moe =
            getenv("DS4_METAL_MOE_WRITE_CLAMPED_ACT") != NULL;
        const bool use_mxfp4_moe_decode_tg_multiple =
            ds4_gpu_device_is_pre_m5_apple_silicon() &&
            getenv("DS4_METAL_DISABLE_PRE_M5_MXFP4_MOE_DECODE_TG_MULTIPLE") == NULL &&
            gate_type == DS4_METAL_TENSOR_MXFP4 &&
            down_type == DS4_METAL_TENSOR_MXFP4 &&
            n_tokens == 1 &&
            n_expert == 6 &&
            g_tp_split_world == 1 &&
            add_in == NULL &&
            !g_quality_mode &&
            !write_clamped_moe &&
            (force_resident || !g_ssd_streaming_mode);
        const bool use_mxfp4_moe_decode_fixed_route_pair =
            use_mxfp4_moe_decode_tg_multiple &&
            getenv("DS4_METAL_DISABLE_PRE_M5_MXFP4_MOE_DECODE_FIXED_ROUTE_PAIR") == NULL &&
            expert_in_dim == 4096 &&
            expert_mid_dim == 2048 &&
            n_total_expert == 256 &&
            gate_row_bytes == 2176 &&
            gate_args.nei0 == 6 &&
            gate_args.nei1 == 1 &&
            gate_args.ne11 == 1 &&
            gate_args.tp_world == 1 &&
            gate_args.tp_expert_base == 0 &&
            g_moe_mul_mv_id_mxfp4_pair_swiglu_fixed_route_pipeline_nsg1 != nil;
        const bool use_mxfp4_moe_decode_fixed_route_sum6 =
            use_mxfp4_moe_decode_fixed_route_pair &&
            getenv("DS4_METAL_DISABLE_PRE_M5_MXFP4_MOE_DECODE_FIXED_ROUTE_SUM6") == NULL &&
            out_dim == 4096 &&
            down_row_bytes == 1088 &&
            down_expert_bytes == 4456448 &&
            down_args.nei0 == 6 &&
            down_args.nei1 == 1 &&
            down_args.ne11 == 6 &&
            down_args.tp_world == 1 &&
            down_args.tp_expert_base == 0 &&
            !down_args.tp_addend &&
            g_moe_mul_mv_id_mxfp4_sum6_fixed_route_pipeline_nsg1 != nil;
        const bool use_mxfp4_moe_decode_sum6_full_rows =
            use_mxfp4_moe_decode_fixed_route_sum6 &&
            getenv("DS4_METAL_DISABLE_PRE_M5_MXFP4_MOE_DECODE_SUM6_FULL_ROWS") == NULL &&
            down_args.ne00 == 2048 &&
            down_args.ne01 == 4096 &&
            down_args.ne0 == 4096 &&
            down_args.nr0 == 2 &&
            g_moe_mul_mv_id_mxfp4_sum6_fixed_route_full_rows_pipeline_nsg1 != nil;
        const bool use_mxfp4_moe_decode_static_trip_pair =
            use_mxfp4_moe_decode_fixed_route_pair &&
            getenv("DS4_METAL_DISABLE_PRE_M5_MXFP4_MOE_DECODE_STATIC_TRIP") == NULL &&
            gate_args.ne00 == 4096 &&
            gate_args.nb01 == 2176 &&
            g_moe_mul_mv_id_mxfp4_pair_swiglu_fixed_route_static_pipeline_nsg1 != nil;
        const bool use_mxfp4_moe_decode_static_trip_down =
            use_mxfp4_moe_decode_sum6_full_rows &&
            use_mxfp4_moe_decode_static_trip_pair &&
            down_args.nb01 == 1088 &&
            down_args.nei0 == 6 &&
            g_moe_mul_mv_id_mxfp4_sum6_fixed_route_full_rows_static_pipeline_nsg1 != nil;
        const bool use_m5_tp_mxfp4_static =
            ds4_gpu_device_is_m5_apple_silicon() &&
            getenv("DS4_METAL_DISABLE_M5_TP_MXFP4_STATIC") == NULL &&
            gate_type == DS4_METAL_TENSOR_MXFP4 &&
            down_type == DS4_METAL_TENSOR_MXFP4 &&
            n_expert == 6 && n_total_expert == 256 &&
            expert_in_dim == 4096 && expert_mid_dim == 2048 &&
            out_dim == 4096 && gate_row_bytes == 2176 &&
            gate_expert_bytes == 4456448 && down_row_bytes == 1088 &&
            down_expert_bytes == 4456448 &&
            gate_args.nei0 == 6 && gate_args.nei1 == 1 &&
            gate_args.ne11 == 1 && down_args.nei0 == 6 &&
            down_args.nei1 == 1 && down_args.ne11 == 6 &&
            gate_args.tp_world == 2 && down_args.tp_world == 2 &&
            ((g_tp_split_rank == 0 && first_expert == 0u) ||
             (g_tp_split_rank == 1 &&
              first_expert + n_bind_expert == n_total_expert)) &&
            !g_quality_mode && !write_clamped_moe &&
            (force_resident || !g_ssd_streaming_mode) &&
            g_moe_mul_mv_id_mxfp4_pair_swiglu_tp_static_pipeline_nsg1 != nil &&
            g_moe_mul_mv_id_mxfp4_sum6_tp_full_rows_static_pipeline_nsg1 != nil;
        id<MTLComputePipelineState> pair_swiglu_pipeline = nil;
        if (gate_type == DS4_METAL_TENSOR_IQ2_XXS) {
            pair_swiglu_pipeline = g_moe_mul_mv_id_iq2_xxs_pair_swiglu_pipeline;
        } else if (gate_type == DS4_METAL_TENSOR_Q2_K) {
            pair_swiglu_pipeline = g_moe_mul_mv_id_q2_k_pair_swiglu_pipeline;
        } else if (gate_type == DS4_METAL_TENSOR_Q4_K) {
            pair_swiglu_pipeline = g_moe_mul_mv_id_q4_k_pair_swiglu_pipeline;
        } else if (gate_type == DS4_METAL_TENSOR_MXFP4) {
            pair_swiglu_pipeline = g_moe_mul_mv_id_mxfp4_pair_swiglu_pipeline;
            if (use_m5_tp_mxfp4_static) {
                pair_swiglu_pipeline =
                    g_moe_mul_mv_id_mxfp4_pair_swiglu_tp_static_pipeline_nsg1;
                pair_swiglu_nsg = 1;
            } else if (ds4_gpu_mxfp4_moe_decode_nsg1_enabled(n_tokens)) {
                pair_swiglu_pipeline =
                    use_mxfp4_moe_decode_static_trip_pair ?
                        g_moe_mul_mv_id_mxfp4_pair_swiglu_fixed_route_static_pipeline_nsg1 :
                    use_mxfp4_moe_decode_fixed_route_pair ?
                        g_moe_mul_mv_id_mxfp4_pair_swiglu_fixed_route_pipeline_nsg1 :
                        (use_mxfp4_moe_decode_tg_multiple ?
                            g_moe_mul_mv_id_mxfp4_pair_swiglu_pipeline_nsg1_tg_multiple :
                            g_moe_mul_mv_id_mxfp4_pair_swiglu_pipeline_nsg1);
                pair_swiglu_nsg = 1;
            }
        }
        const bool use_iq2_pair_pack2 =
            core_routed_iq2_pair_pack2(gate_type, n_tokens, n_expert, n_total_expert, expert_in_dim, expert_mid_dim);
        bool iq2_hgrid = false;
        uint32_t iq2_pack_nr = 2u;
        if (use_iq2_pair_pack2 &&
            g_moe_mul_mv_id_iq2_xxs_pair_swiglu_pack2_pipeline) {
            pair_swiglu_pipeline =
                g_moe_mul_mv_id_iq2_xxs_pair_swiglu_pack2_pipeline;
            pair_swiglu_nsg = 4;
            if (getenv("DS4_METAL_IQ2_PACK2_BYTE_GRID") == NULL) {
                const uint64_t def_pnr =
                    (!ds4_gpu_device_name_contains("M5 Ultra") && expert_mid_dim >= 512u) ? 4u : 2u;
                const uint64_t req_pnr = ds4_gpu_env_u64("DS4_METAL_IQ2_PACK_NR", def_pnr, 2u, 4u);
                const bool want_p4 = req_pnr == 4u;
                id<MTLComputePipelineState> hp = ds4_gpu_get_pipeline(
                    want_p4 ? "kernel_mul_mv_id_iq2_xxs_pair_swiglu_pack4_hgrid_f32"
                            : "kernel_mul_mv_id_iq2_xxs_pair_swiglu_pack2_hgrid_f32");
                if (hp) {
                    pair_swiglu_pipeline = hp;
                    iq2_hgrid = true;
                    iq2_pack_nr = want_p4 ? 4u : 2u;
                    gate_args.nr0 = (int32_t)iq2_pack_nr;
                }
            }
        }
        const bool fuse_pair_swiglu = core_routed_fuse_pair_swiglu(write_clamped_moe, pair_swiglu_pipeline);
        id<MTLComputePipelineState> down_sum6_pipeline = nil;
        if (down_type == DS4_METAL_TENSOR_Q2_K) {
            down_sum6_pipeline = g_moe_mul_mv_id_q2_k_sum6_pipeline;
        } else if (down_type == DS4_METAL_TENSOR_Q4_K) {
            down_sum6_pipeline = g_moe_mul_mv_id_q4_k_sum6_pipeline;
        } else if (down_type == DS4_METAL_TENSOR_MXFP4) {
            down_sum6_pipeline = g_moe_mul_mv_id_mxfp4_sum6_pipeline;
            if (use_m5_tp_mxfp4_static) {
                down_sum6_pipeline =
                    g_moe_mul_mv_id_mxfp4_sum6_tp_full_rows_static_pipeline_nsg1;
                down_sum6_nsg = 1;
            } else if (ds4_gpu_mxfp4_moe_decode_nsg1_enabled(n_tokens)) {
                down_sum6_pipeline =
                    use_mxfp4_moe_decode_static_trip_down ?
                        g_moe_mul_mv_id_mxfp4_sum6_fixed_route_full_rows_static_pipeline_nsg1 :
                    use_mxfp4_moe_decode_sum6_full_rows ?
                        g_moe_mul_mv_id_mxfp4_sum6_fixed_route_full_rows_pipeline_nsg1 :
                        (use_mxfp4_moe_decode_fixed_route_sum6 ?
                            g_moe_mul_mv_id_mxfp4_sum6_fixed_route_pipeline_nsg1 :
                            (use_mxfp4_moe_decode_tg_multiple ?
                                g_moe_mul_mv_id_mxfp4_sum6_pipeline_nsg1_tg_multiple :
                                g_moe_mul_mv_id_mxfp4_sum6_pipeline_nsg1));
                down_sum6_nsg = 1;
            }
        } else if (down_type == DS4_METAL_TENSOR_IQ2_XXS &&
                   g_tp_split_world > 1) {
            down_sum6_pipeline = g_moe_mul_mv_id_iq2_xxs_sum6_pipeline;
        }
        int32_t q2_slot_nr0 = 2;
        id<MTLComputePipelineState> q2_slot_sum_pipeline =
            core_routed_q2_slot_sum_pipeline(down_type, n_tokens, n_expert, out_dim, &q2_slot_nr0);
        if (q2_slot_sum_pipeline) {
            down_sum6_pipeline = q2_slot_sum_pipeline;
            down_args.nr0 = q2_slot_nr0;
        }
        const bool use_q2_slot_sum = q2_slot_sum_pipeline != nil;
        const bool direct_down_sum = core_routed_direct_down_sum(n_tokens, n_expert, use_q2_slot_sum, down_sum6_pipeline);

        if (g_parallel_q8_pending) {
            const core_parallel_route route = {
                gate_type, down_type, n_tokens, n_expert, n_total_expert, expert_in_dim, expert_mid_dim, out_dim,
                gate_row_bytes, gate_expert_bytes, down_row_bytes, down_expert_bytes, first_expert, n_bind_expert,
                add_in == NULL, force_resident, write_clamped_moe, fuse_pair_swiglu, direct_down_sum,
                use_q2_slot_sum,
            };
            if (g_parallel_ffn_mode != 2 || !core_parallel_ffn_route_takes(&route)) {
                fprintf(stderr,
                        "ds4: concurrent FFN requires a supported resident "
                        "fused pair-SwiGLU + direct sum6 route\n");
                return 0;
            }
        }

        if ((g_tp_split_world > 1 || add_in) && !(fuse_pair_swiglu && direct_down_sum)) {
            fprintf(stderr, "ds4: tensor-parallel routed MoE requires the fused pair+sum6 decode path\n");
            return 0;
        }
        const uint64_t q4_selected_min_tensor_bytes = 2ull * 1024ull * 1024ull * 1024ull;
        const bool enable_q4_grouped_experts =
            !g_ssd_streaming_mode &&
            getenv("DS4_METAL_ENABLE_Q4_GROUPED_EXPERTS") != NULL &&
            getenv("DS4_METAL_DISABLE_Q4_GROUPED_EXPERTS") == NULL;
        const bool use_q4_grouped_experts =
            gate_type == DS4_METAL_TENSOR_Q4_K &&
            down_type == DS4_METAL_TENSOR_Q4_K &&
            n_expert == 6 &&
            n_tokens == 1 &&
            n_total_expert >= 128 &&
            gate_tensor_bytes >= q4_selected_min_tensor_bytes &&
            down_tensor_bytes >= q4_selected_min_tensor_bytes &&
            fuse_pair_swiglu &&
            direct_down_sum &&
            g_moe_mul_mv_group_q4_k_pair_swiglu_pipeline != nil &&
            g_moe_mul_mv_group_q4_k_sum6_pipeline != nil &&
            enable_q4_grouped_experts;
        const uint32_t q4_expert_group_size =
            use_q4_grouped_experts ? ds4_gpu_q4_expert_group_size(n_total_expert) : 0;
        const bool q4_grouped_boundary =
            use_q4_grouped_experts &&
            g_batch_cb != nil &&
            getenv("DS4_METAL_DISABLE_Q4_GROUPED_BOUNDARY") == NULL;
        const bool q4_grouped_cache_views =
            getenv("DS4_METAL_Q4_GROUPED_CACHE_VIEWS") != NULL;
        const uint32_t q4_group6_expert_group_size = 64;
        const bool use_q4_group6_experts =
            !g_ssd_streaming_mode &&
            !use_q4_grouped_experts &&
            gate_type == DS4_METAL_TENSOR_Q4_K &&
            down_type == DS4_METAL_TENSOR_Q4_K &&
            n_expert == 6 &&
            n_tokens == 1 &&
            n_total_expert == q4_group6_expert_group_size * 6u &&
            gate_tensor_bytes >= q4_selected_min_tensor_bytes &&
            down_tensor_bytes >= q4_selected_min_tensor_bytes &&
            fuse_pair_swiglu &&
            direct_down_sum &&
            g_moe_mul_mv_group6_q4_k_pair_swiglu_pipeline != nil &&
            g_moe_mul_mv_group6_q4_k_sum6_pipeline != nil &&
            getenv("DS4_METAL_ENABLE_Q4_GROUP6_EXPERT_TABLE") != NULL &&
            getenv("DS4_METAL_DISABLE_Q4_GROUP6_EXPERT_TABLE") == NULL;
        const uint32_t q4_group8_expert_group_size = 48;
        const bool use_q4_group8_experts =
            !g_ssd_streaming_mode &&
            !use_q4_grouped_experts &&
            !use_q4_group6_experts &&
            gate_type == DS4_METAL_TENSOR_Q4_K &&
            down_type == DS4_METAL_TENSOR_Q4_K &&
            n_expert == 6 &&
            n_tokens == 1 &&
            n_total_expert == q4_group8_expert_group_size * 8u &&
            gate_tensor_bytes >= q4_selected_min_tensor_bytes &&
            down_tensor_bytes >= q4_selected_min_tensor_bytes &&
            fuse_pair_swiglu &&
            direct_down_sum &&
            g_moe_mul_mv_group8_q4_k_pair_swiglu_pipeline != nil &&
            g_moe_mul_mv_group8_q4_k_sum6_pipeline != nil &&
            getenv("DS4_METAL_ENABLE_Q4_GROUP8_EXPERT_TABLE") != NULL &&
            getenv("DS4_METAL_DISABLE_Q4_GROUP8_EXPERT_TABLE") == NULL;
        const uint32_t q4_group24_expert_group_size = 16;
        const bool use_q4_group24_experts =
            !g_ssd_streaming_mode &&
            !use_q4_grouped_experts &&
            !use_q4_group6_experts &&
            !use_q4_group8_experts &&
            gate_type == DS4_METAL_TENSOR_Q4_K &&
            down_type == DS4_METAL_TENSOR_Q4_K &&
            n_expert == 6 &&
            n_tokens == 1 &&
            n_total_expert == q4_group24_expert_group_size * 24u &&
            gate_tensor_bytes >= q4_selected_min_tensor_bytes &&
            down_tensor_bytes >= q4_selected_min_tensor_bytes &&
            direct_down_sum &&
            g_moe_mul_mv_group24_q4_k_id_pipeline != nil &&
            g_moe_mul_mv_group24_q4_k_sum6_pipeline != nil &&
            getenv("DS4_METAL_ENABLE_Q4_GROUP24_EXPERT_TABLE") != NULL &&
            getenv("DS4_METAL_DISABLE_Q4_GROUP24_EXPERT_TABLE") == NULL;
        const bool q4_group24_exact_views =
            use_q4_group24_experts &&
            getenv("DS4_METAL_Q4_GROUP24_EXACT_VIEWS") != NULL &&
            getenv("DS4_METAL_Q4_GROUP24_BASE_VIEWS") == NULL;
        const uint64_t max_buffer_len = g_device ? (uint64_t)[g_device maxBufferLength] : 0;
        const bool can_wrap_q4_exact_tensors =
            max_buffer_len != 0 &&
            gate_tensor_bytes <= max_buffer_len &&
            down_tensor_bytes <= max_buffer_len;
        const bool enable_q4_exact_tensor_id =
            !g_ssd_streaming_mode &&
            getenv("DS4_METAL_ENABLE_Q4_EXACT_TENSOR_ID") != NULL &&
            getenv("DS4_METAL_DISABLE_Q4_EXACT_TENSOR_ID") == NULL;
        const bool use_q4_exact_tensor_id =
            !use_q4_grouped_experts &&
            !use_q4_group6_experts &&
            !use_q4_group8_experts &&
            !use_q4_group24_experts &&
            gate_type == DS4_METAL_TENSOR_Q4_K &&
            down_type == DS4_METAL_TENSOR_Q4_K &&
            n_expert == 6 &&
            n_tokens == 1 &&
            n_total_expert == 384 &&
            gate_tensor_bytes >= q4_selected_min_tensor_bytes &&
            down_tensor_bytes >= q4_selected_min_tensor_bytes &&
            can_wrap_q4_exact_tensors &&
            fuse_pair_swiglu &&
            direct_down_sum &&
            enable_q4_exact_tensor_id;
        const bool q4_exact_boundary =
            use_q4_exact_tensor_id &&
            g_batch_cb != nil &&
            getenv("DS4_METAL_DISABLE_Q4_EXACT_BOUNDARY") == NULL;
        const bool q4_expert_table_auto =
            gate_type == DS4_METAL_TENSOR_Q4_K &&
            down_type == DS4_METAL_TENSOR_Q4_K &&
            ds4_gpu_pro_q4_expert_table_auto_enabled(n_total_expert,
                                                     n_expert,
                                                     gate_tensor_bytes,
                                                     down_tensor_bytes);
        const bool q4_expert_address_auto =
            gate_type == DS4_METAL_TENSOR_Q4_K &&
            down_type == DS4_METAL_TENSOR_Q4_K &&
            ds4_gpu_pro_q4_expert_address_auto_enabled(n_total_expert,
                                                       n_expert,
                                                       gate_tensor_bytes,
                                                       down_tensor_bytes);
        const bool q4_table_queue_residency =
            ds4_gpu_q4_table_queue_residency_enabled(q4_expert_table_auto ||
                                                     q4_expert_address_auto);
        const bool use_q4_expert_address_table =
            !g_ssd_streaming_mode &&
            !use_q4_grouped_experts &&
            !use_q4_group6_experts &&
            !use_q4_group8_experts &&
            !use_q4_group24_experts &&
            !use_q4_exact_tensor_id &&
            gate_type == DS4_METAL_TENSOR_Q4_K &&
            down_type == DS4_METAL_TENSOR_Q4_K &&
            n_expert == 6 &&
            n_tokens == 1 &&
            n_total_expert == 384 &&
            gate_tensor_bytes >= q4_selected_min_tensor_bytes &&
            down_tensor_bytes >= q4_selected_min_tensor_bytes &&
            fuse_pair_swiglu &&
            direct_down_sum &&
            g_moe_mul_mv_addr_q4_k_pair_swiglu_pipeline != nil &&
            g_moe_mul_mv_addr_q4_k_sum6_pipeline != nil &&
            (getenv("DS4_METAL_ENABLE_Q4_EXPERT_ADDRESS_TABLE") != NULL ||
             q4_expert_address_auto) &&
            (getenv("DS4_METAL_Q4_ADDR_USE_RESOURCES") != NULL ||
             getenv("DS4_METAL_Q4_TABLE_RESIDENCY_SET") != NULL ||
             q4_table_queue_residency ||
             ds4_gpu_q4_table_model_residency_enabled() ||
             getenv("DS4_METAL_USE_QUEUE_RESIDENCY_SET") != NULL) &&
            getenv("DS4_METAL_DISABLE_Q4_EXPERT_ADDRESS_TABLE") == NULL;
        const bool enable_q4_expert_table =
            getenv("DS4_METAL_ENABLE_Q4_EXPERT_TABLE") != NULL ||
            q4_expert_table_auto;
        const bool use_q4_expert_table =
            !g_ssd_streaming_mode &&
            !use_q4_grouped_experts &&
            !use_q4_group6_experts &&
            !use_q4_group8_experts &&
            !use_q4_group24_experts &&
            !use_q4_exact_tensor_id &&
            !use_q4_expert_address_table &&
            gate_type == DS4_METAL_TENSOR_Q4_K &&
            down_type == DS4_METAL_TENSOR_Q4_K &&
            n_expert == 6 &&
            n_tokens == 1 &&
            n_total_expert == 384 &&
            gate_tensor_bytes >= q4_selected_min_tensor_bytes &&
            down_tensor_bytes >= q4_selected_min_tensor_bytes &&
            fuse_pair_swiglu &&
            direct_down_sum &&
            g_moe_mul_mv_table_q4_k_pair_swiglu_pipeline != nil &&
            g_moe_mul_mv_table_q4_k_sum6_pipeline != nil &&
            g_moe_table_q4_pair_gate_encoder != nil &&
            g_moe_table_q4_pair_up_encoder != nil &&
            g_moe_table_q4_sum_down_encoder != nil &&
            enable_q4_expert_table &&
            (getenv("DS4_METAL_Q4_TABLE_USE_RESOURCES") != NULL ||
             getenv("DS4_METAL_Q4_TABLE_RESIDENCY_SET") != NULL ||
             q4_table_queue_residency ||
             ds4_gpu_q4_table_model_residency_enabled() ||
             getenv("DS4_METAL_USE_QUEUE_RESIDENCY_SET") != NULL) &&
            getenv("DS4_METAL_DISABLE_Q4_EXPERT_TABLE") == NULL;
        const bool q4_table_boundary =
            use_q4_expert_table &&
            g_batch_cb != nil &&
            getenv("DS4_METAL_Q4_TABLE_RESIDENCY_SET") != NULL &&
            !q4_table_queue_residency &&
            getenv("DS4_METAL_DISABLE_Q4_TABLE_BOUNDARY") == NULL;
        const bool enable_q4_gather_slots =
            !g_ssd_streaming_mode &&
            getenv("DS4_METAL_ENABLE_Q4_GATHER_SLOTS") != NULL &&
            getenv("DS4_METAL_DISABLE_Q4_GATHER_SLOTS") == NULL;
        const bool use_q4_gather_slots =
            !use_q4_grouped_experts &&
            !use_q4_group6_experts &&
            !use_q4_group8_experts &&
            !use_q4_group24_experts &&
            !use_q4_exact_tensor_id &&
            !use_q4_expert_address_table &&
            !use_q4_expert_table &&
            gate_type == DS4_METAL_TENSOR_Q4_K &&
            down_type == DS4_METAL_TENSOR_Q4_K &&
            n_expert == 6 &&
            n_tokens == 1 &&
            n_total_expert == q4_group6_expert_group_size * 6u &&
            gate_tensor_bytes >= q4_selected_min_tensor_bytes &&
            down_tensor_bytes >= q4_selected_min_tensor_bytes &&
            fuse_pair_swiglu &&
            direct_down_sum &&
            g_moe_q4_gather_slots6_pipeline != nil &&
            g_moe_mul_mv_slots6_q4_k_pair_swiglu_pipeline != nil &&
            g_moe_mul_mv_slots6_q4_k_sum6_pipeline != nil &&
            enable_q4_gather_slots;
        const bool use_q4_selected_slots =
            !force_resident &&
            !use_q4_grouped_experts &&
            !use_q4_group6_experts &&
            !use_q4_group8_experts &&
            !use_q4_group24_experts &&
            !use_q4_exact_tensor_id &&
            !use_q4_expert_address_table &&
            !use_q4_expert_table &&
            !use_q4_gather_slots &&
            gate_type == DS4_METAL_TENSOR_Q4_K &&
            down_type == DS4_METAL_TENSOR_Q4_K &&
            n_expert == 6 &&
            n_tokens == 1 &&
            n_total_expert >= 128 &&
            (g_ssd_streaming_mode ||
             (gate_tensor_bytes >= q4_selected_min_tensor_bytes &&
              down_tensor_bytes >= q4_selected_min_tensor_bytes)) &&
            fuse_pair_swiglu &&
            direct_down_sum &&
            ds4_gpu_q4_selected_paths_allowed() &&
            g_moe_mul_mv_slots6_q4_k_pair_swiglu_pipeline != nil &&
            g_moe_mul_mv_slots6_q4_k_sum6_pipeline != nil &&
            getenv("DS4_METAL_DISABLE_Q4_SELECTED_EXPERT_VIEWS") == NULL;
        const bool use_iq2_selected_slots =
            !force_resident &&
            g_ssd_streaming_mode &&
            gate_type == DS4_METAL_TENSOR_IQ2_XXS &&
            down_type == DS4_METAL_TENSOR_Q2_K &&
            n_expert == 6 &&
            n_tokens == 1 &&
            fuse_pair_swiglu &&
            direct_down_sum &&
            g_moe_mul_mv_slots6_iq2_xxs_pair_swiglu_pipeline != nil &&
            g_moe_mul_mv_slots6_q2_k_sum6_pipeline != nil &&
            getenv("DS4_METAL_DISABLE_IQ2_SELECTED_EXPERT_VIEWS") == NULL;
        const bool use_mxfp4_selected_slots =
            !force_resident &&
            g_ssd_streaming_mode &&
            gate_type == DS4_METAL_TENSOR_MXFP4 &&
            down_type == DS4_METAL_TENSOR_MXFP4 &&
            n_expert == 6 &&
            n_tokens == 1 &&
            n_total_expert >= 128 &&
            fuse_pair_swiglu &&
            direct_down_sum &&
            g_moe_mul_mv_slots6_mxfp4_pair_swiglu_pipeline != nil &&
            g_moe_mul_mv_slots6_mxfp4_sum6_pipeline != nil &&
            getenv("DS4_METAL_DISABLE_MXFP4_SELECTED_EXPERT_VIEWS") == NULL;
        const bool use_iq2_stream_addr_table =
            !force_resident &&
            g_ssd_streaming_mode &&
            gate_type == DS4_METAL_TENSOR_IQ2_XXS &&
            down_type == DS4_METAL_TENSOR_IQ2_XXS &&
            n_expert <= DS4_METAL_MAX_ROUTED_EXPERT_USED &&
            n_tokens == 1 &&
            fuse_pair_swiglu &&
            g_moe_mul_mv_addr_iq2_xxs_pair_swiglu_pipeline != nil &&
            g_moe_mul_mv_addr_iq2_xxs_pipeline != nil &&
            getenv("DS4_METAL_DISABLE_IQ2_STREAM_ADDR_TABLE") == NULL;
        const bool use_selected_slots =
            use_q4_selected_slots || use_iq2_selected_slots ||
            use_mxfp4_selected_slots || use_iq2_stream_addr_table;
        id<MTLComputePipelineState> slots_pair_swiglu_pipeline =
            use_iq2_selected_slots ? g_moe_mul_mv_slots6_iq2_xxs_pair_swiglu_pipeline :
            (use_mxfp4_selected_slots ? g_moe_mul_mv_slots6_mxfp4_pair_swiglu_pipeline :
            g_moe_mul_mv_slots6_q4_k_pair_swiglu_pipeline);
        id<MTLComputePipelineState> slots_sum6_pipeline =
            use_iq2_selected_slots ? g_moe_mul_mv_slots6_q2_k_sum6_pipeline :
            (use_mxfp4_selected_slots ? g_moe_mul_mv_slots6_mxfp4_sum6_pipeline :
            g_moe_mul_mv_slots6_q4_k_sum6_pipeline);
        if (rows > 1u) {
            if (!fuse_pair_swiglu || !direct_down_sum || use_selected_slots || use_q4_grouped_experts ||
                use_q4_group6_experts || use_q4_group8_experts || use_q4_group24_experts ||
                use_q4_exact_tensor_id || use_q4_expert_address_table || use_q4_expert_table ||
                use_q4_gather_slots)
                return 0;
            if (shared_down && (!use_q2_slot_sum || !iq2_hgrid || pair_swiglu_nsg != 4 ||
                                ds4_gpu_tensor_bytes(add_in) < out_bytes))
                return 0;
            gate_args.nei1 = gate_args.ne12 = (int32_t)rows;
            down_args.nei1 = down_args.ne12 = (int32_t)rows;
        }
        const char *selected_profile_env = getenv("DS4_METAL_SELECTED_PROFILE");
        if (!selected_profile_env) {
            selected_profile_env = getenv("DS4_METAL_Q4_SELECTED_PROFILE");
        }
        const char *selected_profile_layer_env = getenv("DS4_METAL_SELECTED_PROFILE_LAYER");
        if (!selected_profile_layer_env) {
            selected_profile_layer_env = getenv("DS4_METAL_Q4_SELECTED_PROFILE_LAYER");
        }
        bool selected_profile_layer_match = true;
        if (selected_profile_layer_env && selected_profile_layer_env[0]) {
            char *end = NULL;
            long layer = strtol(selected_profile_layer_env, &end, 10);
            selected_profile_layer_match =
                end && *end == '\0' && layer >= 0 && (uint32_t)layer == layer_index;
        }
        const bool selected_profile =
            use_selected_slots &&
            selected_profile_env != NULL &&
            selected_profile_layer_match;
        const bool q4_selected_shared_event =
            use_q4_selected_slots &&
            getenv("DS4_METAL_Q4_SELECTED_SHARED_EVENT") != NULL;
        const bool q4_selected_base_views =
            use_q4_selected_slots &&
            getenv("DS4_METAL_Q4_SELECTED_USE_BASE_VIEWS") != NULL &&
            getenv("DS4_METAL_Q4_SELECTED_EXACT_VIEWS") == NULL;
        const bool q4_selected_transient_views =
            use_q4_selected_slots &&
            !q4_selected_base_views &&
            getenv("DS4_METAL_Q4_SELECTED_TRANSIENT_VIEWS") != NULL;
        const char *q4_selected_view_mode =
            q4_selected_base_views ? "base" :
            (q4_selected_transient_views ? "transient" : "cached");
        if (!use_selected_slots) {
            g_routed_moe_selected_override_n = 0;
        }
        if (use_q4_expert_address_table) {
            gate_table = ds4_gpu_q4_expert_address_table(model_map,
                                                         model_size,
                                                         gate_offset,
                                                         gate_expert_bytes,
                                                         n_total_expert);
            up_table = ds4_gpu_q4_expert_address_table(model_map,
                                                       model_size,
                                                       up_offset,
                                                       gate_expert_bytes,
                                                       n_total_expert);
            down_table = ds4_gpu_q4_expert_address_table(model_map,
                                                         model_size,
                                                         down_offset,
                                                         down_expert_bytes,
                                                         n_total_expert);
            if (!gate_table || !up_table || !down_table) {
                if (getenv("DS4_GLM_TP_DEBUG")) fprintf(stderr, "ds4: routed_moe_one silent return at line %d\n", 32546);
                return 0;
            }
            q4_table_layer_residency =
                ds4_gpu_q4_expert_layer_residency_set(gate_table,
                                                       up_table,
                                                       down_table,
                                                       q4_expert_address_auto);
        } else if (use_q4_expert_table) {
            gate_table = ds4_gpu_q4_expert_table(model_map,
                                                 model_size,
                                                 gate_offset,
                                                 gate_expert_bytes,
                                                 n_total_expert,
                                                 g_moe_table_q4_pair_gate_encoder);
            up_table = ds4_gpu_q4_expert_table(model_map,
                                               model_size,
                                               up_offset,
                                               gate_expert_bytes,
                                               n_total_expert,
                                               g_moe_table_q4_pair_up_encoder);
            down_table = ds4_gpu_q4_expert_table(model_map,
                                                 model_size,
                                                 down_offset,
                                                 down_expert_bytes,
                                                 n_total_expert,
                                                 g_moe_table_q4_sum_down_encoder);
            if (!gate_table || !up_table || !down_table) {
                if (getenv("DS4_GLM_TP_DEBUG")) fprintf(stderr, "ds4: routed_moe_one silent return at line %d\n", 32573);
                return 0;
            }
            q4_table_layer_residency =
                ds4_gpu_q4_expert_layer_residency_set(gate_table,
                                                       up_table,
                                                       down_table,
                                                       q4_expert_table_auto);
        } else if (use_q4_exact_tensor_id) {
            gate_buf = ds4_gpu_wrap_model_exact_range(model_map,
                                                      model_size,
                                                      gate_offset,
                                                      gate_tensor_bytes,
                                                      &gate_inner);
            up_buf = ds4_gpu_wrap_model_exact_range(model_map,
                                                    model_size,
                                                    up_offset,
                                                    gate_tensor_bytes,
                                                    &up_inner);
            down_buf = ds4_gpu_wrap_model_exact_range(model_map,
                                                      model_size,
                                                      down_offset,
                                                      down_tensor_bytes,
                                                      &down_inner);
            if (!gate_buf || !up_buf || !down_buf) { if (getenv("DS4_GLM_TP_DEBUG")) fprintf(stderr, "ds4: routed_moe_one silent return at line %d\n", 32601); return 0; }
        } else if (use_q4_group6_experts || use_q4_gather_slots) {
            if ((uint64_t)q4_group6_expert_group_size > UINT64_MAX / gate_expert_bytes ||
                (uint64_t)q4_group6_expert_group_size > UINT64_MAX / down_expert_bytes) {
                fprintf(stderr, "ds4: Metal routed MoE Q4 group6 byte size overflow\n");
                return 0;
            }
            const uint64_t gate_group_bytes =
                (uint64_t)q4_group6_expert_group_size * gate_expert_bytes;
            const uint64_t down_group_bytes =
                (uint64_t)q4_group6_expert_group_size * down_expert_bytes;
            for (uint32_t i = 0; i < 6; i++) {
                const uint64_t gate_rel = (uint64_t)i * gate_group_bytes;
                const uint64_t down_rel = (uint64_t)i * down_group_bytes;
                if (gate_rel > gate_tensor_bytes ||
                    gate_group_bytes > gate_tensor_bytes - gate_rel ||
                    down_rel > down_tensor_bytes ||
                    down_group_bytes > down_tensor_bytes - down_rel ||
                    gate_rel > UINT64_MAX - gate_offset ||
                    gate_rel > UINT64_MAX - up_offset ||
                    down_rel > UINT64_MAX - down_offset) {
                    fprintf(stderr, "ds4: Metal routed MoE Q4 group6 offset overflow\n");
                    return 0;
                }

                uint64_t group_inner = 0;
                gate_group6_bufs[i] = ds4_gpu_wrap_model_range(model_map,
                                                                model_size,
                                                                gate_offset + gate_rel,
                                                                gate_group_bytes,
                                                                &group_inner);
                gate_group6_offsets[i] = (NSUInteger)group_inner;
                group_inner = 0;
                up_group6_bufs[i] = ds4_gpu_wrap_model_range(model_map,
                                                              model_size,
                                                              up_offset + gate_rel,
                                                              gate_group_bytes,
                                                              &group_inner);
                up_group6_offsets[i] = (NSUInteger)group_inner;
                group_inner = 0;
                down_group6_bufs[i] = ds4_gpu_wrap_model_range(model_map,
                                                                model_size,
                                                                down_offset + down_rel,
                                                                down_group_bytes,
                                                                &group_inner);
                down_group6_offsets[i] = (NSUInteger)group_inner;
                if (!gate_group6_bufs[i] || !up_group6_bufs[i] || !down_group6_bufs[i]) {
                    if (getenv("DS4_GLM_TP_DEBUG")) fprintf(stderr, "ds4: routed_moe_one silent return at line %d\n", 32643);
                    return 0;
                }
            }
            if (use_q4_gather_slots) {
                if (gate_expert_bytes > NSUIntegerMax ||
                    down_expert_bytes > NSUIntegerMax ||
                    gate_expert_bytes > UINT64_MAX / 6u ||
                    down_expert_bytes > UINT64_MAX / 6u ||
                    6ull * gate_expert_bytes > NSUIntegerMax ||
                    6ull * down_expert_bytes > NSUIntegerMax) {
                    fprintf(stderr, "ds4: Metal routed MoE Q4 gather scratch byte size overflow\n");
                    return 0;
                }
                const NSUInteger gate_slots_bytes = (NSUInteger)(6ull * gate_expert_bytes);
                const NSUInteger down_slots_bytes = (NSUInteger)(6ull * down_expert_bytes);
                if (!ds4_gpu_ensure_scratch_buffer(&g_moe_q4_gate_slots_buffer,
                                                    &g_moe_q4_gate_slots_bytes,
                                                    gate_slots_bytes,
                                                    "ds4_moe_q4_gate_slots") ||
                    !ds4_gpu_ensure_scratch_buffer(&g_moe_q4_up_slots_buffer,
                                                    &g_moe_q4_up_slots_bytes,
                                                    gate_slots_bytes,
                                                    "ds4_moe_q4_up_slots") ||
                    !ds4_gpu_ensure_scratch_buffer(&g_moe_q4_down_slots_buffer,
                                                    &g_moe_q4_down_slots_bytes,
                                                    down_slots_bytes,
                                                    "ds4_moe_q4_down_slots")) {
                    if (getenv("DS4_GLM_TP_DEBUG")) fprintf(stderr, "ds4: routed_moe_one silent return at line %d\n", 32670);
                    return 0;
                }
                for (uint32_t i = 0; i < 6; i++) {
                    gate_slot_bufs[i] = g_moe_q4_gate_slots_buffer;
                    up_slot_bufs[i] = g_moe_q4_up_slots_buffer;
                    down_slot_bufs[i] = g_moe_q4_down_slots_buffer;
                    gate_slot_offsets[i] = (NSUInteger)((uint64_t)i * gate_expert_bytes);
                    up_slot_offsets[i] = (NSUInteger)((uint64_t)i * gate_expert_bytes);
                    down_slot_offsets[i] = (NSUInteger)((uint64_t)i * down_expert_bytes);
                }
            }
        } else if (use_q4_group8_experts) {
            if ((uint64_t)q4_group8_expert_group_size > UINT64_MAX / gate_expert_bytes ||
                (uint64_t)q4_group8_expert_group_size > UINT64_MAX / down_expert_bytes) {
                fprintf(stderr, "ds4: Metal routed MoE Q4 group8 byte size overflow\n");
                return 0;
            }
            const uint64_t gate_group_bytes =
                (uint64_t)q4_group8_expert_group_size * gate_expert_bytes;
            const uint64_t down_group_bytes =
                (uint64_t)q4_group8_expert_group_size * down_expert_bytes;
            for (uint32_t i = 0; i < 8; i++) {
                const uint64_t gate_rel = (uint64_t)i * gate_group_bytes;
                const uint64_t down_rel = (uint64_t)i * down_group_bytes;
                if (gate_rel > gate_tensor_bytes ||
                    gate_group_bytes > gate_tensor_bytes - gate_rel ||
                    down_rel > down_tensor_bytes ||
                    down_group_bytes > down_tensor_bytes - down_rel ||
                    gate_rel > UINT64_MAX - gate_offset ||
                    gate_rel > UINT64_MAX - up_offset ||
                    down_rel > UINT64_MAX - down_offset) {
                    fprintf(stderr, "ds4: Metal routed MoE Q4 group8 offset overflow\n");
                    return 0;
                }

                uint64_t group_inner = 0;
                gate_group8_bufs[i] = ds4_gpu_wrap_model_range(model_map,
                                                                model_size,
                                                                gate_offset + gate_rel,
                                                                gate_group_bytes,
                                                                &group_inner);
                gate_group8_offsets[i] = (NSUInteger)group_inner;
                group_inner = 0;
                up_group8_bufs[i] = ds4_gpu_wrap_model_range(model_map,
                                                              model_size,
                                                              up_offset + gate_rel,
                                                              gate_group_bytes,
                                                              &group_inner);
                up_group8_offsets[i] = (NSUInteger)group_inner;
                group_inner = 0;
                down_group8_bufs[i] = ds4_gpu_wrap_model_range(model_map,
                                                                model_size,
                                                                down_offset + down_rel,
                                                                down_group_bytes,
                                                                &group_inner);
                down_group8_offsets[i] = (NSUInteger)group_inner;
                if (!gate_group8_bufs[i] || !up_group8_bufs[i] || !down_group8_bufs[i]) {
                    if (getenv("DS4_GLM_TP_DEBUG")) fprintf(stderr, "ds4: routed_moe_one silent return at line %d\n", 32727);
                    return 0;
                }
            }
        } else if (use_q4_group24_experts) {
            if ((uint64_t)q4_group24_expert_group_size > UINT64_MAX / gate_expert_bytes ||
                (uint64_t)q4_group24_expert_group_size > UINT64_MAX / down_expert_bytes) {
                fprintf(stderr, "ds4: Metal routed MoE Q4 group24 byte size overflow\n");
                return 0;
            }
            const uint64_t gate_group_bytes =
                (uint64_t)q4_group24_expert_group_size * gate_expert_bytes;
            const uint64_t down_group_bytes =
                (uint64_t)q4_group24_expert_group_size * down_expert_bytes;
            for (uint32_t i = 0; i < 24; i++) {
                const uint64_t gate_rel = (uint64_t)i * gate_group_bytes;
                const uint64_t down_rel = (uint64_t)i * down_group_bytes;
                if (gate_rel > gate_tensor_bytes ||
                    gate_group_bytes > gate_tensor_bytes - gate_rel ||
                    down_rel > down_tensor_bytes ||
                    down_group_bytes > down_tensor_bytes - down_rel ||
                    gate_rel > UINT64_MAX - gate_offset ||
                    gate_rel > UINT64_MAX - up_offset ||
                    down_rel > UINT64_MAX - down_offset) {
                    fprintf(stderr, "ds4: Metal routed MoE Q4 group24 offset overflow\n");
                    return 0;
                }

                uint64_t group_inner = 0;
                gate_group24_bufs[i] = q4_group24_exact_views ?
                    ds4_gpu_wrap_model_exact_range(model_map,
                                                   model_size,
                                                   gate_offset + gate_rel,
                                                   gate_group_bytes,
                                                   &group_inner) :
                    ds4_gpu_wrap_model_range(model_map,
                                             model_size,
                                             gate_offset + gate_rel,
                                             gate_group_bytes,
                                             &group_inner);
                gate_group24_offsets[i] = (NSUInteger)group_inner;
                group_inner = 0;
                up_group24_bufs[i] = q4_group24_exact_views ?
                    ds4_gpu_wrap_model_exact_range(model_map,
                                                   model_size,
                                                   up_offset + gate_rel,
                                                   gate_group_bytes,
                                                   &group_inner) :
                    ds4_gpu_wrap_model_range(model_map,
                                             model_size,
                                             up_offset + gate_rel,
                                             gate_group_bytes,
                                             &group_inner);
                up_group24_offsets[i] = (NSUInteger)group_inner;
                group_inner = 0;
                down_group24_bufs[i] = q4_group24_exact_views ?
                    ds4_gpu_wrap_model_exact_range(model_map,
                                                   model_size,
                                                   down_offset + down_rel,
                                                   down_group_bytes,
                                                   &group_inner) :
                    ds4_gpu_wrap_model_range(model_map,
                                             model_size,
                                             down_offset + down_rel,
                                             down_group_bytes,
                                             &group_inner);
                down_group24_offsets[i] = (NSUInteger)group_inner;
                if (!gate_group24_bufs[i] || !up_group24_bufs[i] || !down_group24_bufs[i]) {
                    if (getenv("DS4_GLM_TP_DEBUG")) fprintf(stderr, "ds4: routed_moe_one silent return at line %d\n", 32794);
                    return 0;
                }
            }
        } else if (use_selected_slots) {
            const bool selected_timing =
                selected_profile ||
                ds4_gpu_stream_expert_timing_summary_enabled();
            double selected_t0 = selected_timing ? ds4_gpu_now_ms() : 0.0;
            double selected_read_ms = 0.0;
            double selected_sync_ms = 0.0;
            double selected_copy_ms = 0.0;
            double selected_wrap_ms = 0.0;
            uint64_t selected_cache_hits0 = g_stream_expert_cache_hits;
            uint64_t selected_cache_misses0 = g_stream_expert_cache_misses;
            uint64_t selected_cache_wraps0 = g_stream_expert_cache_wraps;
            uint64_t selected_cache_evictions0 = g_stream_expert_cache_evictions;
            const char *selected_id_source = "readback";
            bool selected_ids_available = true;
            bool selected_exec_ids_from_host = false;
            const int stream_expert_cache_size_known =
                ds4_gpu_stream_expert_cache_note_expert_size(gate_expert_bytes,
                                                             down_expert_bytes);
            const bool use_iq2_full_expert_addr_table =
                use_iq2_selected_slots &&
                ds4_gpu_stream_full_expert_addr_table_requested() &&
                g_moe_mul_mv_addr_iq2_xxs_pair_swiglu_pipeline != nil &&
                g_moe_mul_mv_addr_q2_k_sum6_pipeline != nil;
            use_stream_expert_cache =
                !use_iq2_full_expert_addr_table &&
                (use_iq2_selected_slots || use_iq2_stream_addr_table ||
                 use_q4_selected_slots || use_mxfp4_selected_slots) &&
                stream_expert_cache_size_known &&
                ds4_gpu_stream_expert_cache_effective_cap(layer_index,
                                                          n_total_expert,
                                                          n_expert) != 0;
            if (use_iq2_stream_addr_table && !use_stream_expert_cache) {
                fprintf(stderr,
                        "ds4: Metal IQ2/IQ2 streaming decode requires a non-empty expert cache\n");
                if (getenv("DS4_GLM_TP_DEBUG")) fprintf(stderr, "ds4: routed_moe_one silent return at line %d\n", 32831);
                return 0;
            }
            const bool stream_split_ready =
                use_stream_expert_cache &&
                ds4_gpu_stream_expert_split_ready();
            const bool use_stream_compact_addr =
                g_tp_split_world <= 1 &&
                use_stream_expert_cache &&
                use_iq2_selected_slots &&
                ds4_gpu_stream_compact_addr_requested() &&
                !stream_split_ready &&
                !ds4_gpu_stream_expert_masked_addr_requested() &&
                g_moe_mul_mv_addr_iq2_xxs_pair_swiglu_pipeline != nil &&
                g_moe_mul_mv_addr_q2_k_sum6_pipeline != nil;
            use_stream_expert_split_candidate =
                use_stream_expert_cache &&
                use_iq2_selected_slots &&
                !use_stream_compact_addr &&
                stream_split_ready &&
                g_moe_mul_mv_addr_iq2_xxs_pair_swiglu_masked_pipeline != nil &&
                g_moe_mul_mv_addr_q2_k_sum6_masked_pipeline != nil;
            const bool use_stream_hit_validator =
                g_tp_split_world <= 1 &&
                use_stream_expert_cache &&
                use_iq2_selected_slots &&
                ds4_gpu_stream_expert_hit_validator_requested() &&
                g_moe_stream_expert_cache_validate_pipeline != nil &&
                g_moe_mul_mv_addr_iq2_xxs_pair_swiglu_pipeline != nil &&
                g_moe_mul_mv_addr_q2_k_sum6_pipeline != nil &&
                ds4_gpu_stream_expert_cache_addr_buffers(layer_index,
                                                         &stream_gate_addr_buf,
                                                         &stream_up_addr_buf,
                                                         &stream_down_addr_buf);
            if (use_iq2_full_expert_addr_table) {
                selected_id_source = "gpu-full-addr";
                selected_ids_available = false;
                g_routed_moe_selected_override_n = 0;
                ds4_gpu_stream_expert_cache_entry *full_entry = NULL;
                if (!ds4_gpu_stream_full_expert_addr_table_prepare(model_map,
                                                                   model_size,
                                                                   layer_index,
                                                                   n_total_expert,
                                                                   gate_blob,
                                                                   up_blob,
                                                                   down_blob,
                                                                   gate_expert_bytes,
                                                                   down_expert_bytes,
                                                                   &stream_gate_addr_buf,
                                                                   &stream_up_addr_buf,
                                                                   &stream_down_addr_buf,
                                                                   &full_entry)) {
                    if (getenv("DS4_GLM_TP_DEBUG")) fprintf(stderr, "ds4: routed_moe_one silent return at line %d\n", 32880);
                    return 0;
                }
                for (uint32_t i = 0; i < n_expert; i++) {
                    stream_slot_entries[i] = full_entry;
                }
                use_stream_expert_addr_table = true;
            } else {
                const int replayed_selected_ids =
                    ds4_gpu_moe_selected_trace_replay(selected_ids, n_expert);
                if (replayed_selected_ids < 0) {
                    if (getenv("DS4_GLM_TP_DEBUG")) fprintf(stderr, "ds4: routed_moe_one silent return at line %d\n", 32890);
                    return 0;
                } else if (replayed_selected_ids > 0) {
                    selected_id_source = "replay";
                    selected_exec_ids_from_host = true;
                    g_routed_moe_selected_override_n = 0;
                } else if (g_routed_moe_selected_override_n == n_expert) {
                    memcpy(selected_ids,
                           g_routed_moe_selected_override,
                           (size_t)n_expert * sizeof(selected_ids[0]));
                    selected_id_source = "override";
                    selected_exec_ids_from_host = true;
                    g_routed_moe_selected_override_n = 0;
                } else if (use_stream_expert_cache &&
                           ds4_gpu_stream_selected_prefetch_take(
                               model_map, model_size, layer_index,
                               n_total_expert, n_expert,
                               gate_blob, up_blob, down_blob,
                               gate_expert_bytes, down_expert_bytes,
                               selected_ids)) {
                    selected_id_source = "prefetched";
                    if (g_batch_cb && g_batch_has_work &&
                        g_stream_expert_pending_load.active &&
                        !ds4_gpu_flush_commands()) return 0;
                } else if (use_stream_hit_validator) {
                    g_routed_moe_selected_override_n = 0;
                    uint32_t validator_all_cached = 0;
                    uint32_t validator_miss_mask = 0;
                    uint32_t validator_invalid_mask = 0;
                    if (!ds4_gpu_stream_expert_cache_validate_selected(selected,
                                                                       stream_gate_addr_buf,
                                                                       stream_up_addr_buf,
                                                                       stream_down_addr_buf,
                                                                       n_total_expert,
                                                                       n_expert,
                                                                       selected_ids,
                                                                       &validator_all_cached,
                                                                       &validator_miss_mask,
                                                                       &validator_invalid_mask)) {
                        if (getenv("DS4_GLM_TP_DEBUG")) fprintf(stderr, "ds4: routed_moe_one silent return at line %d\n", 32917);
                        return 0;
                    }
                    selected_id_source =
                        validator_invalid_mask != 0 ? "validator-invalid" :
                        (validator_miss_mask != 0 ? "validator-miss" :
                        (validator_all_cached != 0 ? "validator-hit" : "validator-miss"));
                } else {
                    g_routed_moe_selected_override_n = 0;
                    if (g_batch_cb != nil) {
                        double selected_boundary_t0 =
                            selected_timing ? ds4_gpu_now_ms() : 0.0;
                        if (q4_selected_shared_event) {
                            if (ds4_gpu_signal_batch_and_wait_event("selected-id readback") == 0) { if (getenv("DS4_GLM_TP_DEBUG")) fprintf(stderr, "ds4: routed_moe_one silent return at line %d\n", 32942); return 0; }
                        } else if (ds4_gpu_end_commands() == 0) {
                            if (getenv("DS4_GLM_TP_DEBUG")) fprintf(stderr, "ds4: routed_moe_one silent return at line %d\n", 32931);
                            return 0;
                        }
                        if (selected_timing) {
                            selected_sync_ms +=
                                ds4_gpu_now_ms() - selected_boundary_t0;
                        }
                        double selected_copy_t0 =
                            selected_timing ? ds4_gpu_now_ms() : 0.0;
                        if (ds4_gpu_tensor_read(selected,
                                                0,
                                                selected_ids,
                                                (uint64_t)n_expert * sizeof(selected_ids[0])) == 0) {
                            if (getenv("DS4_GLM_TP_DEBUG")) fprintf(stderr, "ds4: routed_moe_one silent return at line %d\n", 32943);
                            return 0;
                        }
                        if (selected_timing) {
                            selected_copy_ms +=
                                ds4_gpu_now_ms() - selected_copy_t0;
                        }
                        if (!q4_selected_shared_event) {
                            selected_boundary_t0 =
                                selected_timing ? ds4_gpu_now_ms() : 0.0;
                            if (ds4_gpu_begin_commands() == 0) { if (getenv("DS4_GLM_TP_DEBUG")) fprintf(stderr, "ds4: routed_moe_one silent return at line %d\n", 32967); return 0; }
                            if (selected_timing) {
                                selected_sync_ms +=
                                    ds4_gpu_now_ms() - selected_boundary_t0;
                            }
                        }
                    } else {
                        double selected_copy_t0 =
                            selected_timing ? ds4_gpu_now_ms() : 0.0;
                        if (ds4_gpu_tensor_read(selected,
                                                0,
                                                selected_ids,
                                                (uint64_t)n_expert * sizeof(selected_ids[0])) == 0) {
                            if (getenv("DS4_GLM_TP_DEBUG")) fprintf(stderr, "ds4: routed_moe_one silent return at line %d\n", 32965);
                            return 0;
                        }
                        if (selected_timing) {
                            selected_copy_ms +=
                                ds4_gpu_now_ms() - selected_copy_t0;
                        }
                    }
                }
            }
            if (selected_timing) {
                selected_read_ms = selected_sync_ms + selected_copy_ms;
                selected_t0 = ds4_gpu_now_ms();
            }

            if (selected_ids_available) {
                stream_owned_mask = 0;
                for (uint32_t i = 0; i < n_expert; i++) {
                    if (selected_ids[i] < 0) {
                        if (g_tp_split_world > 1) continue;
                        fprintf(stderr,
                                "ds4: Metal routed MoE selected expert id %d is outside 0..%u\n",
                                selected_ids[i],
                                n_total_expert);
                        if (getenv("DS4_GLM_TP_DEBUG")) fprintf(stderr, "ds4: routed_moe_one silent return at line %d\n", 32986);
                        return 0;
                    }
                    if ((uint32_t)selected_ids[i] >= n_total_expert) {
                        fprintf(stderr,
                                "ds4: Metal routed MoE selected expert id %d is outside 0..%u\n",
                                selected_ids[i],
                                n_total_expert);
                        if (getenv("DS4_GLM_TP_DEBUG")) fprintf(stderr, "ds4: routed_moe_one silent return at line %d\n", 32986);
                        return 0;
                    }
                    if (ds4_gpu_tp_owns_expert_host(selected_ids[i], n_total_expert)) {
                        stream_owned_mask |= 1u << i;
                    }
                }
                gate_args.tp_slot_mask = stream_owned_mask;
                down_args.tp_slot_mask = stream_owned_mask;
                if (g_tp_split_world > 1 && stream_owned_mask == 0) {
                    return ds4_gpu_zero_or_copy_tensor_ordered(
                        out, add_in, (uint64_t)out_dim * sizeof(float), "routed_moe_empty");
                }
                ds4_gpu_stream_expert_cache_note_selected_hotness(layer_index,
                                                                  selected_ids,
                                                                  n_expert);
                if (!ds4_gpu_moe_selected_trace_record(selected_ids, n_expert) ||
                    !ds4_gpu_moe_selected_hotlist_record(layer_index,
                                                         selected_ids,
                                                         n_expert,
                                                         n_total_expert)) {
                    if (getenv("DS4_GLM_TP_DEBUG")) fprintf(stderr, "ds4: routed_moe_one silent return at line %d\n", 32997);
                    return 0;
                }
                if (use_stream_expert_cache) {
                    const ds4_gpu_stream_expert_table route_table = {
                        .model_map = model_map,
                        .model_size = model_size,
                        .layer = layer_index,
                        .n_total_expert = n_total_expert,
                        .gate_offset = gate_blob,
                        .up_offset = up_blob,
                        .down_offset = down_blob,
                        .gate_expert_bytes = gate_expert_bytes,
                        .down_expert_bytes = down_expert_bytes,
                    };
                    (void)ds4_gpu_stream_expert_cache_route_known(
                        &route_table, selected_ids, n_expert);
                }

                for (uint32_t i = 0; i < n_expert; i++) {
                    if ((stream_owned_mask & (1u << i)) == 0) continue;
                    const uint64_t expert_id = (uint64_t)(uint32_t)selected_ids[i];
                    if (expert_id > UINT64_MAX / gate_expert_bytes ||
                        expert_id > UINT64_MAX / down_expert_bytes) {
                        fprintf(stderr, "ds4: Metal routed MoE selected expert offset overflow\n");
                        return 0;
                    }
                    const uint64_t gate_rel = expert_id * gate_expert_bytes;
                    const uint64_t down_rel = expert_id * down_expert_bytes;
                    if (gate_rel > UINT64_MAX - gate_blob ||
                        gate_rel > UINT64_MAX - up_blob ||
                        down_rel > UINT64_MAX - down_blob) {
                        fprintf(stderr, "ds4: Metal routed MoE selected expert offset overflow\n");
                        return 0;
                    }
                    stream_gate_abs_offsets[i] = gate_blob + gate_rel;
                    stream_up_abs_offsets[i] = up_blob + gate_rel;
                    stream_down_abs_offsets[i] = down_blob + down_rel;

                    if (use_stream_expert_cache) {
                        ds4_gpu_stream_expert_cache_entry *entry = NULL;
                        entry = ds4_gpu_stream_expert_cache_peek(model_map,
                                                                 model_size,
                                                                 layer_index,
                                                                 (uint32_t)selected_ids[i],
                                                                 n_total_expert,
                                                                 n_expert,
                                                                 stream_gate_abs_offsets[i],
                                                                 stream_up_abs_offsets[i],
                                                                 stream_down_abs_offsets[i],
                                                                 gate_expert_bytes,
                                                                 down_expert_bytes);
                        if (!entry) {
                            stream_expert_missing_mask |= 1u << i;
                            continue;
                        }
                        stream_expert_resident_mask |= 1u << i;
                        stream_slot_entries[i] = entry;
                        gate_slot_bufs[i] = entry->gate_buffer;
                        gate_slot_offsets[i] = entry->gate_inner;
                        up_slot_bufs[i] = entry->up_buffer;
                        up_slot_offsets[i] = entry->up_inner;
                        down_slot_bufs[i] = entry->down_buffer;
                        down_slot_offsets[i] = entry->down_inner;
                        continue;
                    }

                    uint64_t slot_inner = 0;
                    gate_slot_bufs[i] = q4_selected_base_views ?
                        ds4_gpu_wrap_model_range(model_map,
                                                 model_size,
                                                 gate_blob + gate_rel,
                                                 gate_expert_bytes,
                                                 &slot_inner) :
                        (q4_selected_transient_views ?
                            ds4_gpu_wrap_model_exact_range_transient(model_map,
                                                                     model_size,
                                                                     gate_blob + gate_rel,
                                                                     gate_expert_bytes,
                                                                     &slot_inner) :
                            ds4_gpu_wrap_model_exact_range(model_map,
                                                           model_size,
                                                           gate_blob + gate_rel,
                                                           gate_expert_bytes,
                                                           &slot_inner));
                    gate_slot_offsets[i] = (NSUInteger)slot_inner;
                    slot_inner = 0;
                    up_slot_bufs[i] = q4_selected_base_views ?
                        ds4_gpu_wrap_model_range(model_map,
                                                 model_size,
                                                 up_blob + gate_rel,
                                                 gate_expert_bytes,
                                                 &slot_inner) :
                        (q4_selected_transient_views ?
                            ds4_gpu_wrap_model_exact_range_transient(model_map,
                                                                     model_size,
                                                                     up_blob + gate_rel,
                                                                     gate_expert_bytes,
                                                                     &slot_inner) :
                            ds4_gpu_wrap_model_exact_range(model_map,
                                                           model_size,
                                                           up_blob + gate_rel,
                                                           gate_expert_bytes,
                                                           &slot_inner));
                    up_slot_offsets[i] = (NSUInteger)slot_inner;
                    slot_inner = 0;
                    down_slot_bufs[i] = q4_selected_base_views ?
                        ds4_gpu_wrap_model_range(model_map,
                                                 model_size,
                                                 down_blob + down_rel,
                                                 down_expert_bytes,
                                                 &slot_inner) :
                        (q4_selected_transient_views ?
                            ds4_gpu_wrap_model_exact_range_transient(model_map,
                                                                     model_size,
                                                                     down_blob + down_rel,
                                                                     down_expert_bytes,
                                                                     &slot_inner) :
                            ds4_gpu_wrap_model_exact_range(model_map,
                                                           model_size,
                                                           down_blob + down_rel,
                                                           down_expert_bytes,
                                                           &slot_inner));
                    down_slot_offsets[i] = (NSUInteger)slot_inner;
                    if (!gate_slot_bufs[i] || !up_slot_bufs[i] || !down_slot_bufs[i]) {
                        if (getenv("DS4_GLM_TP_DEBUG")) fprintf(stderr, "ds4: routed_moe_one silent return at line %d\n", 33105);
                        return 0;
                    }
                }
            }
            if (use_stream_expert_cache) {
                use_stream_expert_addr_table =
                    ((use_iq2_selected_slots &&
                      ds4_gpu_stream_expert_addr_table_kernel_requested() &&
                      g_moe_mul_mv_addr_iq2_xxs_pair_swiglu_pipeline != nil &&
                      g_moe_mul_mv_addr_q2_k_sum6_pipeline != nil) ||
                     use_iq2_stream_addr_table) &&
                    ds4_gpu_stream_expert_cache_addr_buffers(layer_index,
                                                             &stream_gate_addr_buf,
                                                             &stream_up_addr_buf,
                                                             &stream_down_addr_buf);
                if (use_iq2_stream_addr_table && !use_stream_expert_addr_table) {
                    fprintf(stderr,
                            "ds4: Metal IQ2/IQ2 streaming decode could not prepare expert address buffers\n");
                    if (getenv("DS4_GLM_TP_DEBUG")) fprintf(stderr, "ds4: routed_moe_one silent return at line %d\n", 33123);
                    return 0;
                }
                use_stream_expert_masked_addr_table =
                    use_stream_expert_addr_table &&
                    use_iq2_selected_slots &&
                    ds4_gpu_stream_expert_masked_addr_requested() &&
                    g_moe_mul_mv_addr_iq2_xxs_pair_swiglu_masked_pipeline != nil &&
                    g_moe_mul_mv_addr_q2_k_sum6_masked_pipeline != nil;
                use_stream_expert_split_deferred =
                    use_stream_expert_split_candidate &&
                    use_stream_expert_masked_addr_table &&
                    stream_expert_resident_mask != 0 &&
                    stream_expert_missing_mask != 0 &&
                    ds4_gpu_stream_expert_split_worthwhile(stream_expert_resident_mask,
                                                           stream_expert_missing_mask) &&
                    g_batch_cb != nil &&
                    getenv("DS4_METAL_MOE_ONE_STAGE_PROFILE") == NULL;
                if (use_stream_expert_split_deferred) {
                    const ds4_gpu_stream_expert_table table = {
                        .model_map = model_map,
                        .model_size = model_size,
                        .layer = layer_index,
                        .n_total_expert = n_total_expert,
                        .gate_offset = gate_blob,
                        .up_offset = up_blob,
                        .down_offset = down_blob,
                        .gate_expert_bytes = gate_expert_bytes,
                        .down_expert_bytes = down_expert_bytes,
                    };
                    if (!ds4_gpu_stream_expert_cache_begin_selected_load(
                                &table,
                                selected_ids,
                                n_expert)) {
                        if (getenv("DS4_GLM_TP_DEBUG")) fprintf(stderr, "ds4: routed_moe_one silent return at line %d\n", 33156);
                        return 0;
                    }
                }
                if (stream_expert_missing_mask != 0 &&
                    !use_stream_expert_split_deferred) {
                    if (!ds4_gpu_stream_expert_cache_load_selected_missing(
                            model_map,
                            model_size,
                            layer_index,
                            selected_ids,
                            n_total_expert,
                            n_expert,
                            stream_gate_abs_offsets,
                            stream_up_abs_offsets,
                            stream_down_abs_offsets,
                            gate_expert_bytes,
                            down_expert_bytes,
                            stream_expert_missing_mask,
                            stream_slot_entries)) {
                        if (getenv("DS4_GLM_TP_DEBUG")) fprintf(stderr, "ds4: routed_moe_one silent return at line %d\n", 33175);
                        return 0;
                    }
                    for (uint32_t i = 0; i < n_expert; i++) {
                        if ((stream_expert_missing_mask & (1u << i)) == 0) continue;
                        ds4_gpu_stream_expert_cache_entry *entry = stream_slot_entries[i];
                        if (!entry) { if (getenv("DS4_GLM_TP_DEBUG")) fprintf(stderr, "ds4: routed_moe_one silent return at line %d\n", 33202); return 0; }
                        gate_slot_bufs[i] = entry->gate_buffer;
                        gate_slot_offsets[i] = entry->gate_inner;
                        up_slot_bufs[i] = entry->up_buffer;
                        up_slot_offsets[i] = entry->up_inner;
                        down_slot_bufs[i] = entry->down_buffer;
                        down_slot_offsets[i] = entry->down_inner;
                    }
                }
                if (use_iq2_stream_addr_table && use_stream_expert_addr_table) {
                    for (uint32_t i = 0; i < n_expert; i++) {
                        if ((stream_owned_mask & (1u << i)) == 0) continue;
                        ds4_gpu_stream_expert_cache_entry *entry = stream_slot_entries[i];
                        if (!entry) { if (getenv("DS4_GLM_TP_DEBUG")) fprintf(stderr, "ds4: routed_moe_one silent return at line %d\n", 33214); return 0; }
                        if (!ds4_gpu_stream_expert_cache_set_addr_slot_raw(
                                    layer_index,
                                    (uint32_t)selected_ids[i],
                                    entry->gate_buffer,
                                    entry->gate_inner,
                                    entry->up_buffer,
                                    entry->up_inner,
                                    entry->down_buffer,
                                    entry->down_inner)) {
                            if (getenv("DS4_GLM_TP_DEBUG")) fprintf(stderr, "ds4: routed_moe_one silent return at line %d\n", 33202);
                            return 0;
                        }
                    }
                }
                ds4_gpu_stream_expert_cache_prune_layer(layer_index,
                                                        n_total_expert,
                                                        n_expert,
                                                        selected_ids,
                                                        n_expert);
                ds4_gpu_stream_expert_cache_prune_global(layer_index,
                                                         selected_ids,
                                                         n_expert);
                if (use_stream_compact_addr) {
                    id<MTLBuffer> compact_selected = nil;
                    if (!ds4_gpu_stream_compact_addr_prepare(layer_index,
                                                             stream_slot_entries,
                                                             n_expert,
                                                             &stream_gate_addr_buf,
                                                             &stream_up_addr_buf,
                                                             &stream_down_addr_buf,
                                                             &compact_selected)) {
                        if (getenv("DS4_GLM_TP_DEBUG")) fprintf(stderr, "ds4: routed_moe_one silent return at line %d\n", 33223);
                        return 0;
                    }
                    selected_exec_buf = compact_selected;
                    selected_exec_off = 0;
                    use_stream_expert_addr_table = true;
                    use_stream_expert_masked_addr_table = false;
                    use_stream_compact_addr_table = true;
                }
                if (use_stream_expert_addr_table &&
                    !use_stream_compact_addr_table &&
                    selected_exec_ids_from_host) {
                    if (!ds4_gpu_stream_selected_ids_prepare(layer_index,
                                                             selected_ids,
                                                             n_expert,
                                                             &selected_exec_buf,
                                                             &selected_exec_off)) {
                        if (getenv("DS4_GLM_TP_DEBUG")) fprintf(stderr, "ds4: routed_moe_one silent return at line %d\n", 33239);
                        return 0;
                    }
                }
            }
            if (g_tp_split_world > 1 && !use_stream_expert_addr_table && selected_ids_available) {
                uint32_t first_owned = n_expert;
                for (uint32_t i = 0; i < n_expert; i++) {
                    if ((stream_owned_mask & (1u << i)) != 0 && gate_slot_bufs[i]) {
                        first_owned = i;
                        break;
                    }
                }
                if (first_owned < n_expert) {
                    for (uint32_t i = 0; i < n_expert; i++) {
                        if ((stream_owned_mask & (1u << i)) == 0) {
                            gate_slot_bufs[i] = gate_slot_bufs[first_owned];
                            gate_slot_offsets[i] = gate_slot_offsets[first_owned];
                            up_slot_bufs[i] = up_slot_bufs[first_owned];
                            up_slot_offsets[i] = up_slot_offsets[first_owned];
                            down_slot_bufs[i] = down_slot_bufs[first_owned];
                            down_slot_offsets[i] = down_slot_offsets[first_owned];
                        }
                    }
                }
            }
            if (selected_timing) {
                selected_wrap_ms = ds4_gpu_now_ms() - selected_t0;
                if (use_stream_expert_cache) {
                    ds4_gpu_stream_expert_timing_note_cache_class(
                            stream_expert_resident_mask,
                            stream_expert_missing_mask);
                }
                ds4_gpu_stream_expert_timing_note_selected(selected_sync_ms,
                                                           selected_copy_ms,
                                                           selected_wrap_ms);
            }
            if (selected_profile) {
                const uint64_t selected_cache_hits =
                    g_stream_expert_cache_hits - selected_cache_hits0;
                const uint64_t selected_cache_misses =
                    g_stream_expert_cache_misses - selected_cache_misses0;
                const uint64_t selected_cache_wraps =
                    g_stream_expert_cache_wraps - selected_cache_wraps0;
                const uint64_t selected_cache_evictions =
                    g_stream_expert_cache_evictions - selected_cache_evictions0;
                const char *selected_path =
                    use_iq2_stream_addr_table ? "iq2/iq2" :
                    (use_iq2_selected_slots ? "iq2/q2" :
                    (use_mxfp4_selected_slots ? "mxfp4/mxfp4" : "q4/q4"));
                const char *selected_view_mode =
                    use_stream_expert_split_deferred ? "stream-split" :
                    use_stream_expert_masked_addr_table ? "stream-addr-mask" :
                    use_stream_compact_addr_table ? "stream-compact-addr" :
                    use_stream_expert_addr_table ? "stream-addr" :
                    (use_stream_expert_cache ? "stream-cache" :
                    (use_iq2_selected_slots ? "exact-cache" : q4_selected_view_mode));
                fprintf(stderr,
                        "ds4: Metal selected views layer=%u path=%s mode=%s ids=%s "
                        "experts=",
                        layer_index, selected_path, selected_view_mode,
                        selected_id_source);
                for (uint32_t i = 0; i < n_expert; i++)
                    fprintf(stderr, "%s%d", i ? "," : "",
                            selected_ids_available ? selected_ids[i] : -1);
                fprintf(stderr,
                        " expert_gate=%.2f MiB "
                        "expert_down=%.2f MiB read=%.3f ms bind=%.3f ms "
                        "cache_hits=%llu cache_misses=%llu cache_wraps=%llu cache_evictions=%llu\n",
                        ds4_gpu_mib(gate_expert_bytes),
                        ds4_gpu_mib(down_expert_bytes),
                        selected_read_ms,
                        selected_wrap_ms,
                        (unsigned long long)selected_cache_hits,
                        (unsigned long long)selected_cache_misses,
                        (unsigned long long)selected_cache_wraps,
                        (unsigned long long)selected_cache_evictions);
            }
        } else if (!use_q4_grouped_experts) {
            gate_buf = ds4_gpu_wrap_model_range(model_map, model_size, gate_offset, gate_tensor_bytes, &gate_inner);
            up_buf = ds4_gpu_wrap_model_range(model_map, model_size, up_offset, gate_tensor_bytes, &up_inner);
            down_buf = ds4_gpu_wrap_model_range(model_map, model_size, down_offset, down_tensor_bytes, &down_inner);
            if (!gate_buf || !up_buf || !down_buf) { if (getenv("DS4_GLM_TP_DEBUG")) fprintf(stderr, "ds4: routed_moe_one silent return at line %d\n", 33326); return 0; }
        }
        if (q4_grouped_boundary || q4_exact_boundary || q4_table_boundary) {
            if (ds4_gpu_end_commands() == 0 || ds4_gpu_begin_commands() == 0) {
                if (getenv("DS4_GLM_TP_DEBUG")) fprintf(stderr, "ds4: routed_moe_one silent return at line %d\n", 33305);
                return 0;
            }
        }

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) { if (getenv("DS4_GLM_TP_DEBUG")) fprintf(stderr, "ds4: routed_moe_one silent return at line %d\n", 33337); return 0; }
        if ((use_q4_expert_address_table || use_q4_expert_table) &&
            !ds4_gpu_use_model_residency_set(cb)) {
            if (getenv("DS4_GLM_TP_DEBUG")) fprintf(stderr, "ds4: routed_moe_one silent return at line %d\n", 33314);
            return 0;
        }
        if (!q4_table_queue_residency &&
            q4_table_layer_residency &&
            [cb respondsToSelector:@selector(useResidencySet:)]) {
            [cb useResidencySet:q4_table_layer_residency];
        }

        const bool moe_one_stage_profile =
            g_batch_cb != nil &&
            ds4_gpu_stage_profile_enabled_for_layer("DS4_METAL_MOE_ONE_STAGE_PROFILE",
                                                    "DS4_METAL_MOE_ONE_STAGE_PROFILE_LAYER",
                                                    layer_index);
        const char *moe_one_stage_filter = getenv("DS4_METAL_MOE_STAGE_PROFILE_FILTER");
        const char *moe_one_path =
            use_q4_grouped_experts ? "q4_grouped_pair_swiglu" :
            use_q4_group6_experts ? "q4_group6_pair_swiglu" :
            use_q4_group8_experts ? "q4_group8_pair_swiglu" :
            use_q4_group24_experts ? "q4_group24_split_gate_up" :
            use_q4_exact_tensor_id ? "q4_exact_pair_swiglu" :
            use_q4_expert_address_table ? "q4_addr_pair_swiglu" :
            use_q4_expert_table ? "q4_table_pair_swiglu" :
            use_q4_gather_slots ? "q4_gather_slots6_pair_swiglu" :
            use_stream_expert_split_deferred ? "iq2_stream_split_pair_swiglu" :
            use_stream_expert_masked_addr_table ? "iq2_stream_addr_mask_pair_swiglu" :
            use_stream_expert_addr_table ? "iq2_stream_addr_pair_swiglu" :
            use_iq2_selected_slots ? "iq2_slots6_pair_swiglu" :
            use_mxfp4_selected_slots ? "mxfp4_slots6_pair_swiglu" :
            use_q4_selected_slots ? "q4_slots6_pair_swiglu" :
            (fuse_pair_swiglu ? "pair_swiglu" :
            ((!g_quality_mode &&
              ((gate_type == DS4_METAL_TENSOR_IQ2_XXS && g_moe_mul_mv_id_iq2_xxs_pair_pipeline) ||
               (gate_type == DS4_METAL_TENSOR_Q4_K && g_moe_mul_mv_id_q4_k_pair_pipeline))) ? "pair" : "single"));
        double moe_one_stage_t0 = moe_one_stage_profile ? ds4_gpu_now_ms() : 0.0;
        if (moe_one_stage_profile) {
            if (ds4_gpu_end_commands() == 0 || ds4_gpu_begin_commands() == 0) {
                if (getenv("DS4_GLM_TP_DEBUG")) fprintf(stderr, "ds4: routed_moe_one silent return at line %d\n", 33349);
                return 0;
            }
            cb = ds4_gpu_command_buffer(&owned);
            if (!cb) { if (getenv("DS4_GLM_TP_DEBUG")) fprintf(stderr, "ds4: routed_moe_one silent return at line %d\n", 33380); return 0; }
            moe_one_stage_t0 = ds4_gpu_now_ms();
        }
#define DS4_METAL_PROFILE_MOE_ONE_STAGE(name) do { \
            if (ok && moe_one_stage_profile) { \
                if (ds4_gpu_end_commands() == 0) { \
                    ok = 0; \
                } else { \
                    const char *stage_name = (name); \
                    const double now_ms = ds4_gpu_now_ms(); \
                    const int print_stage = \
                        !moe_one_stage_filter || !moe_one_stage_filter[0] || \
                        strstr(stage_name, moe_one_stage_filter) != NULL; \
                    if (print_stage) { \
                        fprintf(stderr, \
                                "ds4: Metal routed MoE one stage layer=%u pairs=%u experts=%u " \
                                "gate=%s down=%s path=%s %s=%.3f ms\n", \
                                layer_index, pair_rows, n_expert, \
                                ds4_gpu_metal_tensor_type_name(gate_type), \
                                ds4_gpu_metal_tensor_type_name(down_type), \
                                moe_one_path, \
                                stage_name, now_ms - moe_one_stage_t0); \
                    } \
                    moe_one_stage_t0 = now_ms; \
                    if (ds4_gpu_begin_commands() == 0) { \
                        ok = 0; \
                    } else { \
                        cb = ds4_gpu_command_buffer(&owned); \
                        if (!cb) ok = 0; \
                    } \
                } \
            } \
        } while (0)
        if (use_q4_gather_slots) {
            ds4_gpu_q4_gather_slots6_args gate_gather_args = {
                .expert_bytes = gate_expert_bytes,
                .group_size = q4_group6_expert_group_size,
                .n_slots = n_expert,
            };
            ds4_gpu_q4_gather_slots6_args down_gather_args = {
                .expert_bytes = down_expert_bytes,
                .group_size = q4_group6_expert_group_size,
                .n_slots = n_expert,
            };
            ok = ds4_gpu_encode_q4_gather_slots6(cb,
                                                  g_moe_q4_gather_slots6_pipeline,
                                                  &gate_gather_args,
                                                  gate_group6_bufs,
                                                  gate_group6_offsets,
                                                  selectedbuf,
                                                  ds4_gpu_tensor_offset(selected),
                                                  g_moe_q4_gate_slots_buffer,
                                                  0) &&
                 ds4_gpu_encode_q4_gather_slots6(cb,
                                                  g_moe_q4_gather_slots6_pipeline,
                                                  &gate_gather_args,
                                                  up_group6_bufs,
                                                  up_group6_offsets,
                                                  selectedbuf,
                                                  ds4_gpu_tensor_offset(selected),
                                                  g_moe_q4_up_slots_buffer,
                                                  0) &&
                 ds4_gpu_encode_q4_gather_slots6(cb,
                                                  g_moe_q4_gather_slots6_pipeline,
                                                  &down_gather_args,
                                                  down_group6_bufs,
                                                  down_group6_offsets,
                                                  selectedbuf,
                                                  ds4_gpu_tensor_offset(selected),
                                                  g_moe_q4_down_slots_buffer,
                                                  0);
        }
        if (use_q4_gather_slots) {
            DS4_METAL_PROFILE_MOE_ONE_STAGE("q4_gather");
        }
        if (!ok) { if (getenv("DS4_GLM_TP_DEBUG")) fprintf(stderr, "ds4: routed_moe_one silent return at line %d\n", 33455); return 0; }
        if (use_q4_grouped_experts) {
            ds4_gpu_core_moe_swiglu_weight_args act_args = {
                .width = expert_mid_dim,
                .rows = pair_rows,
                .gate_row_stride = (uint64_t)expert_mid_dim * sizeof(float),
                .up_row_stride = (uint64_t)expert_mid_dim * sizeof(float),
                .mid_row_stride = (uint64_t)expert_mid_dim * sizeof(float),
                .weight_stride = sizeof(float),
                .write_clamped = 0,
                .clamp_value = clamp,
            };
            for (uint32_t expert_base = 0; ok && expert_base < n_total_expert; expert_base += q4_expert_group_size) {
                const uint32_t expert_count =
                    q4_expert_group_size < n_total_expert - expert_base ?
                    q4_expert_group_size : n_total_expert - expert_base;
                if ((uint64_t)expert_base > UINT64_MAX / gate_expert_bytes ||
                    (uint64_t)expert_count > UINT64_MAX / gate_expert_bytes) {
                    ok = 0;
                    break;
                }
                const uint64_t group_rel = (uint64_t)expert_base * gate_expert_bytes;
                const uint64_t group_bytes = (uint64_t)expert_count * gate_expert_bytes;
                if (group_rel > UINT64_MAX - gate_offset ||
                    group_rel > UINT64_MAX - up_offset) {
                    ok = 0;
                    break;
                }
                uint64_t gate_group_inner = 0;
                uint64_t up_group_inner = 0;
                id<MTLBuffer> gate_group_buf =
                    q4_grouped_cache_views ?
                    ds4_gpu_wrap_model_exact_range(model_map,
                                                   model_size,
                                                   gate_offset + group_rel,
                                                   group_bytes,
                                                   &gate_group_inner) :
                    ds4_gpu_wrap_model_exact_range_transient(model_map,
                                                             model_size,
                                                             gate_offset + group_rel,
                                                             group_bytes,
                                                             &gate_group_inner);
                id<MTLBuffer> up_group_buf =
                    q4_grouped_cache_views ?
                    ds4_gpu_wrap_model_exact_range(model_map,
                                                   model_size,
                                                   up_offset + group_rel,
                                                   group_bytes,
                                                   &up_group_inner) :
                    ds4_gpu_wrap_model_exact_range_transient(model_map,
                                                             model_size,
                                                             up_offset + group_rel,
                                                             group_bytes,
                                                             &up_group_inner);
                if (!gate_group_buf || !up_group_buf) {
                    ok = 0;
                    break;
                }
                ds4_gpu_moe_expert_group_args group_args = {
                    .expert_base = expert_base,
                    .expert_count = expert_count,
                    .accumulate = 0,
                    .pad0 = 0,
                };
                ok = ds4_gpu_encode_mul_mv_group_q4_pair_swiglu(cb,
                                                                g_moe_mul_mv_group_q4_k_pair_swiglu_pipeline,
                                                                &gate_args,
                                                                &act_args,
                                                                &group_args,
                                                                gate_group_buf,
                                                                (NSUInteger)gate_group_inner,
                                                                up_group_buf,
                                                                (NSUInteger)up_group_inner,
                                                                xbuf,
                                                                ds4_gpu_tensor_offset(x),
                                                                gatebuf,
                                                                ds4_gpu_tensor_offset(gate),
                                                                upbuf,
                                                                ds4_gpu_tensor_offset(up),
                                                                midbuf,
                                                                ds4_gpu_tensor_offset(mid),
                                                                selectedbuf,
                                                                ds4_gpu_tensor_offset(selected),
                                                                weightsbuf,
                                                                ds4_gpu_tensor_offset(weights),
                                                                gate_smem,
                                                                2,
                                                                false);
            }
        } else if (use_q4_expert_address_table) {
            ds4_gpu_core_moe_swiglu_weight_args act_args = {
                .width = expert_mid_dim,
                .rows = pair_rows,
                .gate_row_stride = (uint64_t)expert_mid_dim * sizeof(float),
                .up_row_stride = (uint64_t)expert_mid_dim * sizeof(float),
                .mid_row_stride = (uint64_t)expert_mid_dim * sizeof(float),
                .weight_stride = sizeof(float),
                .write_clamped = 0,
                .clamp_value = clamp,
            };
            ok = ds4_gpu_encode_mul_mv_addr_q4_pair_swiglu(cb,
                                                           g_moe_mul_mv_addr_q4_k_pair_swiglu_pipeline,
                                                           &gate_args,
                                                           &act_args,
                                                           gate_table,
                                                           up_table,
                                                           xbuf,
                                                           ds4_gpu_tensor_offset(x),
                                                           gatebuf,
                                                           ds4_gpu_tensor_offset(gate),
                                                           upbuf,
                                                           ds4_gpu_tensor_offset(up),
                                                           midbuf,
                                                           ds4_gpu_tensor_offset(mid),
                                                           selectedbuf,
                                                           ds4_gpu_tensor_offset(selected),
                                                           weightsbuf,
                                                           ds4_gpu_tensor_offset(weights),
                                                           gate_smem,
                                                           2,
                                                           false);
        } else if (use_q4_expert_table) {
            ds4_gpu_core_moe_swiglu_weight_args act_args = {
                .width = expert_mid_dim,
                .rows = pair_rows,
                .gate_row_stride = (uint64_t)expert_mid_dim * sizeof(float),
                .up_row_stride = (uint64_t)expert_mid_dim * sizeof(float),
                .mid_row_stride = (uint64_t)expert_mid_dim * sizeof(float),
                .weight_stride = sizeof(float),
                .write_clamped = 0,
                .clamp_value = clamp,
            };
            ok = ds4_gpu_encode_mul_mv_table_q4_pair_swiglu(cb,
                                                            g_moe_mul_mv_table_q4_k_pair_swiglu_pipeline,
                                                            &gate_args,
                                                            &act_args,
                                                            gate_table,
                                                            up_table,
                                                            xbuf,
                                                            ds4_gpu_tensor_offset(x),
                                                            gatebuf,
                                                            ds4_gpu_tensor_offset(gate),
                                                            upbuf,
                                                            ds4_gpu_tensor_offset(up),
                                                            midbuf,
                                                            ds4_gpu_tensor_offset(mid),
                                                            selectedbuf,
                                                            ds4_gpu_tensor_offset(selected),
                                                            weightsbuf,
                                                            ds4_gpu_tensor_offset(weights),
                                                            gate_smem,
                                                            2,
                                                            false,
                                                            q4_table_queue_residency);
        } else if (use_q4_group6_experts) {
            ds4_gpu_core_moe_swiglu_weight_args act_args = {
                .width = expert_mid_dim,
                .rows = pair_rows,
                .gate_row_stride = (uint64_t)expert_mid_dim * sizeof(float),
                .up_row_stride = (uint64_t)expert_mid_dim * sizeof(float),
                .mid_row_stride = (uint64_t)expert_mid_dim * sizeof(float),
                .weight_stride = sizeof(float),
                .write_clamped = 0,
                .clamp_value = clamp,
            };
            ok = ds4_gpu_encode_mul_mv_group6_pair_swiglu(cb,
                                                            g_moe_mul_mv_group6_q4_k_pair_swiglu_pipeline,
                                                            &gate_args,
                                                            &act_args,
                                                            gate_group6_bufs,
                                                            gate_group6_offsets,
                                                            up_group6_bufs,
                                                            up_group6_offsets,
                                                            xbuf,
                                                            ds4_gpu_tensor_offset(x),
                                                            gatebuf,
                                                            ds4_gpu_tensor_offset(gate),
                                                            upbuf,
                                                            ds4_gpu_tensor_offset(up),
                                                            midbuf,
                                                            ds4_gpu_tensor_offset(mid),
                                                            selectedbuf,
                                                            ds4_gpu_tensor_offset(selected),
                                                            weightsbuf,
                                                            ds4_gpu_tensor_offset(weights),
                                                            gate_smem,
                                                            2,
                                                            false);
        } else if (use_q4_group8_experts) {
            ds4_gpu_core_moe_swiglu_weight_args act_args = {
                .width = expert_mid_dim,
                .rows = pair_rows,
                .gate_row_stride = (uint64_t)expert_mid_dim * sizeof(float),
                .up_row_stride = (uint64_t)expert_mid_dim * sizeof(float),
                .mid_row_stride = (uint64_t)expert_mid_dim * sizeof(float),
                .weight_stride = sizeof(float),
                .write_clamped = 0,
                .clamp_value = clamp,
            };
            ok = ds4_gpu_encode_mul_mv_group8_pair_swiglu(cb,
                                                            g_moe_mul_mv_group8_q4_k_pair_swiglu_pipeline,
                                                            &gate_args,
                                                            &act_args,
                                                            gate_group8_bufs,
                                                            gate_group8_offsets,
                                                            up_group8_bufs,
                                                            up_group8_offsets,
                                                            xbuf,
                                                            ds4_gpu_tensor_offset(x),
                                                            gatebuf,
                                                            ds4_gpu_tensor_offset(gate),
                                                            upbuf,
                                                            ds4_gpu_tensor_offset(up),
                                                            midbuf,
                                                            ds4_gpu_tensor_offset(mid),
                                                            selectedbuf,
                                                            ds4_gpu_tensor_offset(selected),
                                                            weightsbuf,
                                                            ds4_gpu_tensor_offset(weights),
                                                            gate_smem,
                                                            2,
                                                            false);
        } else if (use_q4_group24_experts) {
            ok = ds4_gpu_encode_mul_mv_group24_id(cb,
                                                  g_moe_mul_mv_group24_q4_k_id_pipeline,
                                                  &gate_args,
                                                  gate_group24_bufs,
                                                  gate_group24_offsets,
                                                  xbuf,
                                                  ds4_gpu_tensor_offset(x),
                                                  gatebuf,
                                                  ds4_gpu_tensor_offset(gate),
                                                  selectedbuf,
                                                  ds4_gpu_tensor_offset(selected),
                                                  gate_smem,
                                                  2,
                                                  false) &&
                 ds4_gpu_encode_mul_mv_group24_id(cb,
                                                  g_moe_mul_mv_group24_q4_k_id_pipeline,
                                                  &gate_args,
                                                  up_group24_bufs,
                                                  up_group24_offsets,
                                                  xbuf,
                                                  ds4_gpu_tensor_offset(x),
                                                  upbuf,
                                                  ds4_gpu_tensor_offset(up),
                                                  selectedbuf,
                                                  ds4_gpu_tensor_offset(selected),
                                                  gate_smem,
                                                  2,
                                                  false);
        } else if (use_q4_gather_slots || use_selected_slots) {
            ds4_gpu_core_moe_swiglu_weight_args act_args = {
                .width = expert_mid_dim,
                .rows = pair_rows,
                .gate_row_stride = (uint64_t)expert_mid_dim * sizeof(float),
                .up_row_stride = (uint64_t)expert_mid_dim * sizeof(float),
                .mid_row_stride = (uint64_t)expert_mid_dim * sizeof(float),
                .weight_stride = sizeof(float),
                .write_clamped = 0,
                .clamp_value = clamp,
            };
            if (use_stream_expert_addr_table) {
                if (use_stream_expert_masked_addr_table) {
                    if (use_stream_expert_split_deferred) {
                        const bool stream_split_profile =
                            getenv("DS4_METAL_STREAMING_EXPERT_SPLIT_PROFILE") != NULL;
                        const bool stream_split_timing =
                            stream_split_profile ||
                            ds4_gpu_stream_expert_timing_summary_enabled();
                        double stream_split_t0 =
                            stream_split_timing ? ds4_gpu_now_ms() : 0.0;
                        ds4_gpu_stream_expert_split_args resident_pair_args = {
                            .active_mask = stream_expert_resident_mask,
                            .accumulate = 0u,
                        };
                        ok = ds4_gpu_encode_mul_mv_addr_iq2_pair_swiglu_masked(cb,
                                                                               g_moe_mul_mv_addr_iq2_xxs_pair_swiglu_masked_pipeline,
                                                                               &gate_args,
                                                                               &act_args,
                                                                               &resident_pair_args,
                                                                               stream_slot_entries,
                                                                               stream_gate_addr_buf,
                                                                               stream_up_addr_buf,
                                                                               xbuf,
                                                                               ds4_gpu_tensor_offset(x),
                                                                               gatebuf,
                                                                               ds4_gpu_tensor_offset(gate),
                                                                               upbuf,
                                                                               ds4_gpu_tensor_offset(up),
                                                                               midbuf,
                                                                               ds4_gpu_tensor_offset(mid),
                                                                               selected_exec_buf,
                                                                               selected_exec_off,
                                                                               weightsbuf,
                                                                               ds4_gpu_tensor_offset(weights),
                                                                               gate_smem,
                                                                               2,
                                                                               false);
                        if (ok) {
                            ok = ds4_gpu_flush_commands();
                            if (ok) {
                                cb = ds4_gpu_command_buffer(&owned);
                                if (!cb) ok = 0;
                            }
                        }
                        const double stream_split_resident_ms =
                            stream_split_timing ? ds4_gpu_now_ms() - stream_split_t0 : 0.0;
                        if (stream_split_timing) stream_split_t0 = ds4_gpu_now_ms();
                        const double stream_split_missing_start_ms = stream_split_t0;
                        double stream_split_missing_load_ms = 0.0;
                        double stream_split_missing_slot_ms = 0.0;
                        double stream_split_missing_prune_ms = 0.0;
                        double stream_split_missing_addr_ms = 0.0;
                        double stream_split_missing_wait_ms = 0.0;
                        if (ok) {
                            ok = ds4_gpu_stream_expert_cache_load_selected_missing(
                                    model_map,
                                    model_size,
                                    layer_index,
                                    selected_ids,
                                    n_total_expert,
                                    n_expert,
                                    stream_gate_abs_offsets,
                                    stream_up_abs_offsets,
                                    stream_down_abs_offsets,
                                    gate_expert_bytes,
                                    down_expert_bytes,
                                    stream_expert_missing_mask,
                                    stream_slot_entries);
                            if (stream_split_timing) {
                                const double now_ms = ds4_gpu_now_ms();
                                stream_split_missing_load_ms =
                                    now_ms - stream_split_t0;
                                stream_split_t0 = now_ms;
                            }
                            if (ok) {
                                for (uint32_t i = 0; i < n_expert; i++) {
                                    if ((stream_expert_missing_mask & (1u << i)) == 0) continue;
                                    ds4_gpu_stream_expert_cache_entry *entry =
                                        stream_slot_entries[i];
                                    if (!entry) {
                                        ok = 0;
                                        break;
                                    }
                                    gate_slot_bufs[i] = entry->gate_buffer;
                                    gate_slot_offsets[i] = entry->gate_inner;
                                    up_slot_bufs[i] = entry->up_buffer;
                                    up_slot_offsets[i] = entry->up_inner;
                                    down_slot_bufs[i] = entry->down_buffer;
                                    down_slot_offsets[i] = entry->down_inner;
                                }
                            }
                        }
                        if (stream_split_timing) {
                            const double now_ms = ds4_gpu_now_ms();
                            stream_split_missing_slot_ms =
                                now_ms - stream_split_t0;
                            stream_split_t0 = now_ms;
                        }
                        if (ok) {
                            ds4_gpu_stream_expert_cache_prune_layer(layer_index,
                                                                    n_total_expert,
                                                                    n_expert,
                                                                    selected_ids,
                                                                    n_expert);
                            ds4_gpu_stream_expert_cache_prune_global(layer_index,
                                                                     selected_ids,
                                                                     n_expert);
                            if (stream_split_timing) {
                                const double now_ms = ds4_gpu_now_ms();
                                stream_split_missing_prune_ms =
                                    now_ms - stream_split_t0;
                                stream_split_t0 = now_ms;
                            }
                            ok = ds4_gpu_stream_expert_cache_addr_buffers(layer_index,
                                                                          &stream_gate_addr_buf,
                                                                          &stream_up_addr_buf,
                                                                          &stream_down_addr_buf);
                            if (stream_split_timing) {
                                const double now_ms = ds4_gpu_now_ms();
                                stream_split_missing_addr_ms =
                                    now_ms - stream_split_t0;
                                stream_split_t0 = now_ms;
                            }
                        }
                        if (ok) {
                            ok = ds4_gpu_wait_pending_command_buffers(
                                    "streaming expert split resident");
                            if (stream_split_timing) {
                                const double now_ms = ds4_gpu_now_ms();
                                stream_split_missing_wait_ms =
                                    now_ms - stream_split_t0;
                                stream_split_t0 = now_ms;
                            }
                        }
                        const double stream_split_missing_ms =
                            stream_split_timing ?
                                ds4_gpu_now_ms() - stream_split_missing_start_ms :
                                0.0;
                        ds4_gpu_stream_expert_split_args missing_pair_args = {
                            .active_mask = stream_expert_missing_mask,
                            .accumulate = 0u,
                        };
                        ds4_gpu_stream_expert_split_args all_down_args = {
                            .active_mask = stream_owned_mask,
                            .accumulate = 0u,
                        };
                        if (ok) {
                            ok = ds4_gpu_encode_mul_mv_addr_iq2_pair_swiglu_masked(cb,
                                                                                   g_moe_mul_mv_addr_iq2_xxs_pair_swiglu_masked_pipeline,
                                                                                   &gate_args,
                                                                                   &act_args,
                                                                                   &missing_pair_args,
                                                                                   stream_slot_entries,
                                                                                   stream_gate_addr_buf,
                                                                                   stream_up_addr_buf,
                                                                                   xbuf,
                                                                                   ds4_gpu_tensor_offset(x),
                                                                                   gatebuf,
                                                                                   ds4_gpu_tensor_offset(gate),
                                                                                   upbuf,
                                                                                   ds4_gpu_tensor_offset(up),
                                                                                   midbuf,
                                                                                   ds4_gpu_tensor_offset(mid),
                                                                                   selected_exec_buf,
                                                                                   selected_exec_off,
                                                                                   weightsbuf,
                                                                                   ds4_gpu_tensor_offset(weights),
                                                                                   gate_smem,
                                                                                   2,
                                                                                   false);
                        }
                        if (ok) {
                            ok = ds4_gpu_encode_mul_mv_addr_q2_sum6_masked(cb,
                                                                           g_moe_mul_mv_addr_q2_k_sum6_masked_pipeline,
                                                                           &down_args,
                                                                           &all_down_args,
                                                                           stream_slot_entries,
                                                                           stream_down_addr_buf,
                                                                           midbuf,
                                                                           ds4_gpu_tensor_offset(mid),
                                                                           outbuf,
                                                                           ds4_gpu_tensor_offset(out),
                                                                           selected_exec_buf,
                                                                           selected_exec_off,
                                                                           down_smem,
                                                                           2);
                        }
                        stream_expert_split_completed = ok;
                        if (stream_split_timing) {
                            ds4_gpu_stream_expert_timing_note_split(
                                    stream_expert_resident_mask,
                                    stream_expert_missing_mask,
                                    stream_split_resident_ms,
                                    stream_split_missing_ms);
                            ds4_gpu_stream_expert_timing_note_split_missing_detail(
                                    stream_split_missing_load_ms,
                                    stream_split_missing_slot_ms,
                                    stream_split_missing_prune_ms,
                                    stream_split_missing_addr_ms,
                                    stream_split_missing_wait_ms);
                        }
                        if (stream_split_profile) {
                            fprintf(stderr,
                                    "ds4: Metal streaming expert split layer=%u "
                                    "resident=0x%02x missing=0x%02x resident_submit=%.3f ms "
                                    "missing_bind=%.3f ms\n",
                                    layer_index,
                                    stream_expert_resident_mask,
                                    stream_expert_missing_mask,
                                    stream_split_resident_ms,
                                    stream_split_missing_ms);
                        }
                    } else {
                        ds4_gpu_stream_expert_split_args split_args = {
                            .active_mask = stream_owned_mask,
                            .accumulate = 0u,
                        };
                        ok = ds4_gpu_encode_mul_mv_addr_iq2_pair_swiglu_masked(cb,
                                                                               g_moe_mul_mv_addr_iq2_xxs_pair_swiglu_masked_pipeline,
                                                                               &gate_args,
                                                                               &act_args,
                                                                               &split_args,
                                                                               stream_slot_entries,
                                                                               stream_gate_addr_buf,
                                                                               stream_up_addr_buf,
                                                                               xbuf,
                                                                               ds4_gpu_tensor_offset(x),
                                                                               gatebuf,
                                                                               ds4_gpu_tensor_offset(gate),
                                                                               upbuf,
                                                                               ds4_gpu_tensor_offset(up),
                                                                               midbuf,
                                                                               ds4_gpu_tensor_offset(mid),
                                                                               selected_exec_buf,
                                                                               selected_exec_off,
                                                                               weightsbuf,
                                                                               ds4_gpu_tensor_offset(weights),
                                                                               gate_smem,
                                                                               2,
                                                                               false);
                    }
                } else {
                    ds4_gpu_stream_expert_cache_entry *owned_entries[DS4_METAL_MAX_ROUTED_EXPERT_USED] = { NULL };
                    uint32_t owned_count = 0;
                    for (uint32_t i = 0; i < n_expert; i++) {
                        if ((stream_owned_mask & (1u << i)) != 0 && stream_slot_entries[i]) {
                            owned_entries[owned_count++] = stream_slot_entries[i];
                        }
                    }
                    ok = ds4_gpu_encode_mul_mv_addr_iq2_pair_swiglu(cb,
                                                                    g_moe_mul_mv_addr_iq2_xxs_pair_swiglu_pipeline,
                                                                    &gate_args,
                                                                    &act_args,
                                                                    owned_entries,
                                                                    owned_count,
                                                                    stream_gate_addr_buf,
                                                                    stream_up_addr_buf,
                                                                    xbuf,
                                                                    ds4_gpu_tensor_offset(x),
                                                                    gatebuf,
                                                                    ds4_gpu_tensor_offset(gate),
                                                                    upbuf,
                                                                    ds4_gpu_tensor_offset(up),
                                                                    midbuf,
                                                                    ds4_gpu_tensor_offset(mid),
                                                                    selected_exec_buf,
                                                                    selected_exec_off,
                                                                    weightsbuf,
                                                                    ds4_gpu_tensor_offset(weights),
                                                                    gate_smem,
                                                                    2,
                                                                    false,
                                                                    nil,
                                                                    nil);
                }
            } else {
                ok = (!use_stream_expert_cache ||
                      ds4_gpu_stream_expert_cache_mark_entries_inflight(
                              stream_slot_entries,
                              n_expert,
                              stream_owned_mask)) &&
                     ds4_gpu_encode_mul_mv_slots6_pair_swiglu(cb,
                                                              slots_pair_swiglu_pipeline,
                                                              &gate_args,
                                                              &act_args,
                                                              gate_slot_bufs,
                                                              gate_slot_offsets,
                                                              up_slot_bufs,
                                                              up_slot_offsets,
                                                              xbuf,
                                                              ds4_gpu_tensor_offset(x),
                                                              gatebuf,
                                                              ds4_gpu_tensor_offset(gate),
                                                              upbuf,
                                                              ds4_gpu_tensor_offset(up),
                                                              midbuf,
                                                              ds4_gpu_tensor_offset(mid),
                                                              weightsbuf,
                                                              ds4_gpu_tensor_offset(weights),
                                                              gate_smem,
                                                              2,
                                                              false);
            }
        } else if (fuse_pair_swiglu) {
            ds4_gpu_core_moe_swiglu_weight_args act_args = {
                .width = expert_mid_dim,
                .rows = pair_rows,
                .gate_row_stride = (uint64_t)expert_mid_dim * sizeof(float),
                .up_row_stride = (uint64_t)expert_mid_dim * sizeof(float),
                .mid_row_stride = (uint64_t)expert_mid_dim * sizeof(float),
                .weight_stride = sizeof(float),
                .write_clamped = 0,
                .clamp_value = clamp,
            };
            char shared_fn[96];
            if (rows > 1u) {
                snprintf(shared_fn, sizeof(shared_fn),
                         "kernel_mul_mv_id_iq2_xxs_pair_swiglu_pack%u_hgrid_shared_q8_0_tok%u_f32",
                         (unsigned)iq2_pack_nr, (unsigned)rows);
            } else {
                snprintf(shared_fn, sizeof(shared_fn),
                         "kernel_mul_mv_id_iq2_xxs_pair_swiglu_pack%u_hgrid_shared_q8_0_f32",
                         (unsigned)iq2_pack_nr);
            }
            id<MTLComputePipelineState> shared_pipeline = shared_down && iq2_hgrid && n_tokens == 1 &&
                pair_swiglu_nsg == 4 ?
                ds4_gpu_get_mul_mv_pipeline(shared_fn, 4) : nil;
            if (shared_down) {
                ok = shared_pipeline &&
                     ds4_gpu_encode_mul_mv_id_pair_swiglu_shared_q8_0(cb, shared_pipeline, &gate_args, &act_args,
                         gate_buf, (NSUInteger)gate_inner, up_buf, (NSUInteger)up_inner, xbuf,
                         ds4_gpu_tensor_offset(x), gatebuf, ds4_gpu_tensor_offset(gate), upbuf,
                         ds4_gpu_tensor_offset(up), midbuf, ds4_gpu_tensor_offset(mid), selectedbuf,
                         ds4_gpu_tensor_offset(selected), weightsbuf, ds4_gpu_tensor_offset(weights),
                         (NSUInteger)(256u * 8u * 2u + 256u), 4);
                shared_down_done = ok;
            } else
            ok = ds4_gpu_encode_mul_mv_id_pair_swiglu(cb,
                                                        pair_swiglu_pipeline,
                                                        &gate_args,
                                                        &act_args,
                                                        gate_buf,
                                                        (NSUInteger)gate_inner,
                                                        up_buf,
                                                        (NSUInteger)up_inner,
                                                        xbuf,
                                                        ds4_gpu_tensor_offset(x),
                                                        gatebuf,
                                                        ds4_gpu_tensor_offset(gate),
                                                        upbuf,
                                                        ds4_gpu_tensor_offset(up),
                                                        midbuf,
                                                        ds4_gpu_tensor_offset(mid),
                                                        selectedbuf,
                                                        ds4_gpu_tensor_offset(selected),
                                                        weightsbuf,
                                                        ds4_gpu_tensor_offset(weights),
                                                        iq2_hgrid ? (NSUInteger)(256u * 8u * 2u + 256u) : gate_smem,
                                                        pair_swiglu_nsg,
                                                        false);
        } else if (!g_quality_mode &&
                   gate_type == DS4_METAL_TENSOR_IQ2_XXS &&
                   g_moe_mul_mv_id_iq2_xxs_pair_pipeline) {
            ok = ds4_gpu_encode_mul_mv_id_pair(cb,
                                                 g_moe_mul_mv_id_iq2_xxs_pair_pipeline,
                                                 &gate_args,
                                                 gate_buf,
                                                 (NSUInteger)gate_inner,
                                                 up_buf,
                                                 (NSUInteger)up_inner,
                                                 xbuf,
                                                 ds4_gpu_tensor_offset(x),
                                                 gatebuf,
                                                 ds4_gpu_tensor_offset(gate),
                                                 upbuf,
                                                 ds4_gpu_tensor_offset(up),
                                                 selectedbuf,
                                                 ds4_gpu_tensor_offset(selected),
                                                 gate_smem,
                                                 2,
                                                 false);
        } else if (!g_quality_mode &&
                   gate_type == DS4_METAL_TENSOR_Q4_K &&
                   g_moe_mul_mv_id_q4_k_pair_pipeline) {
            ok = ds4_gpu_encode_mul_mv_id_pair(cb,
                                                 g_moe_mul_mv_id_q4_k_pair_pipeline,
                                                 &gate_args,
                                                 gate_buf,
                                                 (NSUInteger)gate_inner,
                                                 up_buf,
                                                 (NSUInteger)up_inner,
                                                 xbuf,
                                                 ds4_gpu_tensor_offset(x),
                                                 gatebuf,
                                                 ds4_gpu_tensor_offset(gate),
                                                 upbuf,
                                                 ds4_gpu_tensor_offset(up),
                                                 selectedbuf,
                                                 ds4_gpu_tensor_offset(selected),
                                                 gate_smem,
                                                 2,
                                                 false);
        } else {
            ok = ds4_gpu_encode_mul_mv_id(cb,
                                            gate_mv_pipeline,
                                            &gate_args,
                                            gate_buf,
                                            (NSUInteger)gate_inner,
                                            xbuf,
                                            ds4_gpu_tensor_offset(x),
                                            gatebuf,
                                            ds4_gpu_tensor_offset(gate),
                                            selectedbuf,
                                            ds4_gpu_tensor_offset(selected),
                                            gate_smem,
                                            gate_nsg,
                                            gate_rows_per_group_is_nr0) &&
                 ds4_gpu_encode_mul_mv_id(cb,
                                            gate_mv_pipeline,
                                            &gate_args,
                                            up_buf,
                                            (NSUInteger)up_inner,
                                            xbuf,
                                            ds4_gpu_tensor_offset(x),
                                            upbuf,
                                            ds4_gpu_tensor_offset(up),
                                            selectedbuf,
                                            ds4_gpu_tensor_offset(selected),
                                            gate_smem,
                                            gate_nsg,
                                            gate_rows_per_group_is_nr0);
        }
        DS4_METAL_PROFILE_MOE_ONE_STAGE("gate_up");
        if (ok && (!fuse_pair_swiglu || use_q4_group24_experts)) {
            ok = ds4_gpu_encode_moe_swiglu_weight(cb,
                                                    gatebuf,
                                                    ds4_gpu_tensor_offset(gate),
                                                    upbuf,
                                                    ds4_gpu_tensor_offset(up),
                                                    midbuf,
                                                    ds4_gpu_tensor_offset(mid),
                                                    weightsbuf,
                                                    ds4_gpu_tensor_offset(weights),
                                                    expert_mid_dim,
                                                    pair_rows,
                                                    clamp,
                                                    false);
        }
        DS4_METAL_PROFILE_MOE_ONE_STAGE("activation_weight");
        if (ok && shared_down && !shared_down_done) {
            fprintf(stderr, "ds4: the routed step's pair could not carry the shared down recorded for it\n");
            return 0;
        }
        if (ok && g_parallel_q8_pending) {
            ok = ds4_gpu_parallel_q8_matvec_encode_pending(cb, midbuf) != 0;
        }

        id<MTLBuffer> down_dst = n_expert == 1 ? outbuf : (expertsbuf ? expertsbuf : g_moe_down_scratch_buffer);
        NSUInteger down_dst_off = n_expert == 1 ? ds4_gpu_tensor_offset(out) :
            (expertsbuf ? ds4_gpu_tensor_offset(experts) : 0);
        if (ok && stream_expert_split_completed) {
        } else if (ok && use_q4_grouped_experts) {
            bool first_group = true;
            for (uint32_t expert_base = 0; ok && expert_base < n_total_expert; expert_base += q4_expert_group_size) {
                const uint32_t expert_count =
                    q4_expert_group_size < n_total_expert - expert_base ?
                    q4_expert_group_size : n_total_expert - expert_base;
                if ((uint64_t)expert_base > UINT64_MAX / down_expert_bytes ||
                    (uint64_t)expert_count > UINT64_MAX / down_expert_bytes) {
                    ok = 0;
                    break;
                }
                const uint64_t group_rel = (uint64_t)expert_base * down_expert_bytes;
                const uint64_t group_bytes = (uint64_t)expert_count * down_expert_bytes;
                if (group_rel > UINT64_MAX - down_offset) {
                    ok = 0;
                    break;
                }
                uint64_t down_group_inner = 0;
                id<MTLBuffer> down_group_buf =
                    q4_grouped_cache_views ?
                    ds4_gpu_wrap_model_exact_range(model_map,
                                                   model_size,
                                                   down_offset + group_rel,
                                                   group_bytes,
                                                   &down_group_inner) :
                    ds4_gpu_wrap_model_exact_range_transient(model_map,
                                                             model_size,
                                                             down_offset + group_rel,
                                                             group_bytes,
                                                             &down_group_inner);
                if (!down_group_buf) {
                    ok = 0;
                    break;
                }
                ds4_gpu_moe_expert_group_args group_args = {
                    .expert_base = expert_base,
                    .expert_count = expert_count,
                    .accumulate = first_group ? 0u : 1u,
                    .pad0 = 0,
                };
                ok = ds4_gpu_encode_mul_mv_group_q4_sum6(cb,
                                                          g_moe_mul_mv_group_q4_k_sum6_pipeline,
                                                          &down_args,
                                                          &group_args,
                                                          down_group_buf,
                                                          (NSUInteger)down_group_inner,
                                                          midbuf,
                                                          ds4_gpu_tensor_offset(mid),
                                                          outbuf,
                                                          ds4_gpu_tensor_offset(out),
                                                          selectedbuf,
                                                          ds4_gpu_tensor_offset(selected),
                                                          down_smem,
                                                          2);
                first_group = false;
            }
        } else if (ok && use_q4_expert_address_table) {
            ok = ds4_gpu_encode_mul_mv_addr_q4_sum6(cb,
                                                    g_moe_mul_mv_addr_q4_k_sum6_pipeline,
                                                    &down_args,
                                                    down_table,
                                                    midbuf,
                                                    ds4_gpu_tensor_offset(mid),
                                                    outbuf,
                                                    ds4_gpu_tensor_offset(out),
                                                    selectedbuf,
                                                    ds4_gpu_tensor_offset(selected),
                                                    down_smem,
                                                    2);
        } else if (ok && use_q4_expert_table) {
            ok = ds4_gpu_encode_mul_mv_table_q4_sum6(cb,
                                                    g_moe_mul_mv_table_q4_k_sum6_pipeline,
                                                    &down_args,
                                                    down_table,
                                                    midbuf,
                                                    ds4_gpu_tensor_offset(mid),
                                                    outbuf,
                                                    ds4_gpu_tensor_offset(out),
                                                    selectedbuf,
                                                    ds4_gpu_tensor_offset(selected),
                                                    down_smem,
                                                    2,
                                                    q4_table_queue_residency);
        } else if (ok && use_q4_group6_experts) {
            ok = ds4_gpu_encode_mul_mv_group6_sum6(cb,
                                                    g_moe_mul_mv_group6_q4_k_sum6_pipeline,
                                                    &down_args,
                                                    down_group6_bufs,
                                                    down_group6_offsets,
                                                    midbuf,
                                                    ds4_gpu_tensor_offset(mid),
                                                    outbuf,
                                                    ds4_gpu_tensor_offset(out),
                                                    selectedbuf,
                                                    ds4_gpu_tensor_offset(selected),
                                                    down_smem,
                                                    2);
        } else if (ok && use_q4_group8_experts) {
            ok = ds4_gpu_encode_mul_mv_group8_sum6(cb,
                                                    g_moe_mul_mv_group8_q4_k_sum6_pipeline,
                                                    &down_args,
                                                    down_group8_bufs,
                                                    down_group8_offsets,
                                                    midbuf,
                                                    ds4_gpu_tensor_offset(mid),
                                                    outbuf,
                                                    ds4_gpu_tensor_offset(out),
                                                    selectedbuf,
                                                    ds4_gpu_tensor_offset(selected),
                                                    down_smem,
                                                    2);
        } else if (ok && use_q4_group24_experts) {
            ok = ds4_gpu_encode_mul_mv_group24_sum6(cb,
                                                    g_moe_mul_mv_group24_q4_k_sum6_pipeline,
                                                    &down_args,
                                                    down_group24_bufs,
                                                    down_group24_offsets,
                                                    midbuf,
                                                    ds4_gpu_tensor_offset(mid),
                                                    outbuf,
                                                    ds4_gpu_tensor_offset(out),
                                                    selectedbuf,
                                                    ds4_gpu_tensor_offset(selected),
                                                    down_smem,
                                                    2);
        } else if (ok && (use_q4_gather_slots || use_selected_slots)) {
            if (use_stream_expert_addr_table) {
                ds4_gpu_stream_expert_cache_entry *owned_entries[DS4_METAL_MAX_ROUTED_EXPERT_USED] = { NULL };
                uint32_t owned_count = 0;
                for (uint32_t i = 0; i < n_expert; i++) {
                    if ((stream_owned_mask & (1u << i)) != 0 && stream_slot_entries[i]) {
                        owned_entries[owned_count++] = stream_slot_entries[i];
                    }
                }
                if (down_type == DS4_METAL_TENSOR_IQ2_XXS) {
                    ok = ds4_gpu_encode_mul_mv_addr_iq2(cb,
                                                        g_moe_mul_mv_addr_iq2_xxs_pipeline,
                                                        &down_args,
                                                        owned_entries,
                                                        owned_count,
                                                        stream_down_addr_buf,
                                                        midbuf,
                                                        ds4_gpu_tensor_offset(mid),
                                                        down_dst,
                                                        down_dst_off,
                                                        selected_exec_buf,
                                                        selected_exec_off,
                                                        down_smem,
                                                        2,
                                                        false, 2, nil);
                } else if (use_stream_expert_masked_addr_table) {
                    ds4_gpu_stream_expert_split_args split_args = {
                        .active_mask = stream_owned_mask,
                        .accumulate = 0u,
                    };
                    ok = ds4_gpu_encode_mul_mv_addr_q2_sum6_masked(cb,
                                                                   g_moe_mul_mv_addr_q2_k_sum6_masked_pipeline,
                                                                   &down_args,
                                                                   &split_args,
                                                                   stream_slot_entries,
                                                                   stream_down_addr_buf,
                                                                   midbuf,
                                                                   ds4_gpu_tensor_offset(mid),
                                                                   outbuf,
                                                                   ds4_gpu_tensor_offset(out),
                                                                   selected_exec_buf,
                                                                   selected_exec_off,
                                                                   down_smem,
                                                                   2);
                } else {
                    ok = ds4_gpu_encode_mul_mv_addr_q2_sum6(cb,
                                                             g_moe_mul_mv_addr_q2_k_sum6_pipeline,
                                                             &down_args,
                                                             owned_entries,
                                                             owned_count,
                                                             stream_down_addr_buf,
                                                             midbuf,
                                                             ds4_gpu_tensor_offset(mid),
                                                             outbuf,
                                                             ds4_gpu_tensor_offset(out),
                                                             selected_exec_buf,
                                                             selected_exec_off,
                                                             down_smem,
                                                             2,
                                                             nil);
                }
            } else {
                ok = (!use_stream_expert_cache ||
                      ds4_gpu_stream_expert_cache_mark_entries_inflight(
                              stream_slot_entries,
                              n_expert,
                              stream_owned_mask)) &&
                     ds4_gpu_encode_mul_mv_slots6_sum6(cb,
                                                       slots_sum6_pipeline,
                                                       &down_args,
                                                       down_slot_bufs,
                                                       down_slot_offsets,
                                                       midbuf,
                                                       ds4_gpu_tensor_offset(mid),
                                                       outbuf,
                                                       ds4_gpu_tensor_offset(out),
                                                       down_smem,
                                                       2);
            }
        } else if (ok && direct_down_sum && use_q2_slot_sum) {
            ok = ds4_gpu_encode_mul_mv_id_slot_sum(cb,
                                                     down_sum6_pipeline,
                                                     &down_args,
                                                     down_buf,
                                                     (NSUInteger)down_inner,
                                                     midbuf,
                                                     ds4_gpu_tensor_offset(mid),
                                                     outbuf,
                                                     ds4_gpu_tensor_offset(out),
                                                     selectedbuf,
                                                     ds4_gpu_tensor_offset(selected),
                                                     add_in ? ds4_gpu_tensor_buffer(add_in) : nil,
                                                     add_in ? ds4_gpu_tensor_offset(add_in) : 0);
            if (ok && ds4_gpu_store_bf16_wanted()) ds4_gpu_store_bf16_took();
        } else if (ok && direct_down_sum) {
            ok = ds4_gpu_encode_mul_mv_id_sum6(cb,
                                                 down_sum6_pipeline,
                                                 &down_args,
                                                 down_buf,
                                                 (NSUInteger)down_inner,
                                                 midbuf,
                                                 ds4_gpu_tensor_offset(mid),
                                                 outbuf,
                                                 ds4_gpu_tensor_offset(out),
                                                 selectedbuf,
                                                 ds4_gpu_tensor_offset(selected),
                                                 add_in ? ds4_gpu_tensor_buffer(add_in) : nil,
                                                 add_in ? ds4_gpu_tensor_offset(add_in) : 0,
                                                 down_smem,
                                                 down_sum6_nsg);
        } else if (ok) {
            ok = ds4_gpu_encode_mul_mv_id(cb,
                                                 down_mv_pipeline,
                                                 &down_args,
                                                 down_buf,
                                                 (NSUInteger)down_inner,
                                                 midbuf,
                                                 ds4_gpu_tensor_offset(mid),
                                                 down_dst,
                                                 down_dst_off,
                                                 selectedbuf,
                                                 ds4_gpu_tensor_offset(selected),
                                                 down_smem,
                                                 down_nsg,
                                                 down_rows_per_group_is_nr0);
        }
        DS4_METAL_PROFILE_MOE_ONE_STAGE("down");
        const bool need_iq2_addr_sum =
            use_selected_slots && use_stream_expert_addr_table &&
            down_type == DS4_METAL_TENSOR_IQ2_XXS;
        if (ok && n_expert > 1 && (!direct_down_sum || need_iq2_addr_sum) &&
            !stream_expert_split_completed) {
            if (g_parallel_ffn_mode == 2 && g_parallel_ffn_stage == 1) {
                ok = ds4_gpu_parallel_ffn_encode_second_stage(cb) != 0;
                if (ok) {
                    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
                    if (!enc || enc.dispatchType != MTLDispatchTypeConcurrent) {
                        ok = 0;
                    } else {
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    }
                }
            }
            if (ok) ok = ds4_gpu_encode_moe_sum_experts(cb,
                                                       down_dst,
                                                       down_dst_off,
                                                       outbuf,
                                                       ds4_gpu_tensor_offset(out),
                                                       out_dim,
                                                       n_expert,
                                                       n_tokens);
        }
        DS4_METAL_PROFILE_MOE_ONE_STAGE("sum");
        if (ok && g_parallel_ffn_mode == 2 && g_parallel_ffn_stage == 1) {
            ok = ds4_gpu_parallel_ffn_encode_second_stage(cb) != 0;
        }
        if (!ok) { if (getenv("DS4_GLM_TP_DEBUG")) fprintf(stderr, "ds4: routed_moe_one silent return at line %d\n", 34395); return 0; }

        if (!ds4_gpu_finish_command_buffer(cb, owned, "routed tensor MoE")) { if (getenv("DS4_GLM_TP_DEBUG")) fprintf(stderr, "ds4: routed_moe_one silent return at line %d\n", 34397); return 0; }
        if (q4_grouped_boundary || q4_exact_boundary || q4_table_boundary) {
            if (ds4_gpu_end_commands() == 0 || ds4_gpu_begin_commands() == 0) {
                if (getenv("DS4_GLM_TP_DEBUG")) fprintf(stderr, "ds4: routed_moe_one silent return at line %d\n", 34372);
                return 0;
            }
        }
#undef DS4_METAL_PROFILE_MOE_ONE_STAGE
    }

    parallel_ffn_scope = NO;
    return 1;
}

#define CORE_ROUTED_MOE_PARAMS \
        ds4_gpu_tensor *out, ds4_gpu_tensor *gate, ds4_gpu_tensor *up, ds4_gpu_tensor *mid, \
        ds4_gpu_tensor *experts, const void *model_map, uint64_t model_size, uint64_t gate_offset, \
        uint64_t up_offset, uint64_t down_offset, uint32_t gate_type, uint32_t down_type, \
        uint64_t gate_expert_bytes, uint64_t gate_row_bytes, uint64_t down_expert_bytes, uint64_t down_row_bytes, \
        uint32_t expert_in_dim, uint32_t expert_mid_dim, uint32_t out_dim, const ds4_gpu_tensor *selected, \
        const ds4_gpu_tensor *weights, uint32_t n_total_expert, uint32_t n_expert, float clamp, \
        const ds4_gpu_tensor *x, const ds4_gpu_tensor *add_in, uint32_t layer_index, bool force_resident
#define CORE_ROUTED_MOE_ARGS \
        out, gate, up, mid, experts, model_map, model_size, gate_offset, up_offset, down_offset, gate_type, \
        down_type, gate_expert_bytes, gate_row_bytes, down_expert_bytes, down_row_bytes, expert_in_dim, \
        expert_mid_dim, out_dim, selected, weights, n_total_expert, n_expert, clamp, x, add_in, layer_index, \
        force_resident

int ds4_gpu_routed_moe_one_tensor(CORE_ROUTED_MOE_PARAMS) {
    return core_routed_moe_rows(CORE_ROUTED_MOE_ARGS, 1u);
}

int ds4_gpu_routed_moe_rows_tensor(CORE_ROUTED_MOE_PARAMS, uint32_t rows) {
    return core_routed_moe_rows(CORE_ROUTED_MOE_ARGS, rows);
}
#undef CORE_ROUTED_MOE_PARAMS
#undef CORE_ROUTED_MOE_ARGS

int ds4_gpu_routed_moe_batch_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *gate,
        ds4_gpu_tensor       *up,
        ds4_gpu_tensor       *mid,
        ds4_gpu_tensor       *experts,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                gate_offset,
        uint64_t                up_offset,
        uint64_t                down_offset,
        uint32_t                gate_type,
        uint32_t                down_type,
        uint64_t                gate_expert_bytes,
        uint64_t                gate_row_bytes,
        uint64_t                down_expert_bytes,
        uint64_t                down_row_bytes,
        uint32_t                expert_in_dim,
        uint32_t                expert_mid_dim,
        uint32_t                out_dim,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *weights,
        uint32_t                n_total_expert,
        uint32_t                n_expert,
        float                   clamp,
        const ds4_gpu_tensor *x,
        uint32_t                layer_index,
        uint32_t                n_tokens,
        bool                   *mid_is_f16,
        bool                    force_resident) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (n_tokens < 16u && core_moe_pair_takes(gate_type, down_type, NULL)) {
        if (mid_is_f16) *mid_is_f16 = false;
        return ds4_gpu_core_moe_pair_batch_tensor(out, mid, model_map, model_size, gate_offset, up_offset, down_offset,
                                                  gate_type, gate_type, down_type, gate_expert_bytes, gate_row_bytes,
                                                  gate_expert_bytes, gate_row_bytes, down_expert_bytes, down_row_bytes,
                                                  expert_in_dim, expert_mid_dim, out_dim, selected, weights,
                                                  n_total_expert, n_expert, clamp, layer_index, x, n_tokens,
                                                  n_expert * expert_mid_dim, force_resident, DS4_GPU_MOE_SUM_F32);
    }
    selected = ds4_gpu_tp_slot_mask(selected, n_tokens, n_expert, layer_index);
    if (!selected) return 0;
    uint32_t first_expert = 0;
    uint32_t n_bind_expert = 0;
    ds4_gpu_tp_expert_range(n_total_expert, &first_expert, &n_bind_expert);
    const int32_t tp_expert_base_host = (int32_t)first_expert;
    const uint64_t gate_blob = gate_offset, up_blob = up_offset, down_blob = down_offset;
    gate_offset += (uint64_t)first_expert * gate_expert_bytes;
    up_offset += (uint64_t)first_expert * gate_expert_bytes;
    down_offset += (uint64_t)first_expert * down_expert_bytes;
    if (!out || !gate || !up || !mid || !x || !model_map || !selected || !weights ||
        n_tokens == 0 || n_total_expert == 0 || n_expert == 0 ||
        n_expert > DS4_METAL_MAX_ROUTED_EXPERT_USED) {
        return 0;
    }
    if (gate_expert_bytes == 0 || down_expert_bytes == 0 ||
        gate_row_bytes == 0 || down_row_bytes == 0) {
        return 0;
    }
    if ((expert_in_dim % 256u) != 0 || (expert_mid_dim % 256u) != 0) return 0;
    if ((uint64_t)n_total_expert > UINT64_MAX / gate_expert_bytes ||
        (uint64_t)n_total_expert > UINT64_MAX / down_expert_bytes) {
        fprintf(stderr, "ds4: Metal routed batch MoE tensor byte size overflow\n");
        return 0;
    }
    const uint64_t gate_tensor_bytes = (uint64_t)n_bind_expert * gate_expert_bytes;
    const uint64_t down_tensor_bytes = (uint64_t)n_bind_expert * down_expert_bytes;

    const uint64_t q4_selected_min_tensor_bytes = 2ull * 1024ull * 1024ull * 1024ull;
    const bool can_single_token_q4_grouped =
        getenv("DS4_METAL_ENABLE_Q4_GROUPED_EXPERTS") != NULL &&
        getenv("DS4_METAL_DISABLE_Q4_GROUPED_EXPERTS") == NULL &&
        g_moe_mul_mv_group_q4_k_pair_swiglu_pipeline != nil &&
        g_moe_mul_mv_group_q4_k_sum6_pipeline != nil;
    const bool can_single_token_q4_selected_slots =
        ds4_gpu_q4_selected_paths_allowed() &&
        getenv("DS4_METAL_DISABLE_Q4_SELECTED_EXPERT_VIEWS") == NULL &&
        g_moe_mul_mv_slots6_q4_k_pair_swiglu_pipeline != nil &&
        g_moe_mul_mv_slots6_q4_k_sum6_pipeline != nil;
    const bool can_single_token_q4_group6 =
        n_total_expert == 384 &&
        getenv("DS4_METAL_ENABLE_Q4_GROUP6_EXPERT_TABLE") != NULL &&
        getenv("DS4_METAL_DISABLE_Q4_GROUP6_EXPERT_TABLE") == NULL &&
        g_moe_mul_mv_group6_q4_k_pair_swiglu_pipeline != nil &&
        g_moe_mul_mv_group6_q4_k_sum6_pipeline != nil;
    const bool can_single_token_q4_group8 =
        n_total_expert == 384 &&
        getenv("DS4_METAL_ENABLE_Q4_GROUP8_EXPERT_TABLE") != NULL &&
        getenv("DS4_METAL_DISABLE_Q4_GROUP8_EXPERT_TABLE") == NULL &&
        g_moe_mul_mv_group8_q4_k_pair_swiglu_pipeline != nil &&
        g_moe_mul_mv_group8_q4_k_sum6_pipeline != nil;
    const bool can_single_token_q4_group24 =
        n_total_expert == 384 &&
        getenv("DS4_METAL_ENABLE_Q4_GROUP24_EXPERT_TABLE") != NULL &&
        getenv("DS4_METAL_DISABLE_Q4_GROUP24_EXPERT_TABLE") == NULL &&
        g_moe_mul_mv_group24_q4_k_id_pipeline != nil &&
        g_moe_mul_mv_group24_q4_k_sum6_pipeline != nil;
    const uint64_t max_buffer_len = g_device ? (uint64_t)[g_device maxBufferLength] : 0;
    const bool can_single_token_q4_exact_tensor_id =
        n_total_expert == 384 &&
        max_buffer_len != 0 &&
        gate_tensor_bytes <= max_buffer_len &&
        down_tensor_bytes <= max_buffer_len &&
        getenv("DS4_METAL_ENABLE_Q4_EXACT_TENSOR_ID") != NULL &&
        getenv("DS4_METAL_DISABLE_Q4_EXACT_TENSOR_ID") == NULL;
    const bool enable_single_token_q4_expert_table =
        getenv("DS4_METAL_ENABLE_Q4_EXPERT_TABLE") != NULL ||
        ds4_gpu_pro_q4_expert_table_auto_enabled(n_total_expert,
                                                 n_expert,
                                                 gate_tensor_bytes,
                                                 down_tensor_bytes);
    const bool can_single_token_q4_expert_table =
        n_total_expert == 384 &&
        enable_single_token_q4_expert_table &&
        getenv("DS4_METAL_DISABLE_Q4_EXPERT_TABLE") == NULL &&
        g_moe_mul_mv_table_q4_k_pair_swiglu_pipeline != nil &&
        g_moe_mul_mv_table_q4_k_sum6_pipeline != nil &&
        g_moe_table_q4_pair_gate_encoder != nil &&
        g_moe_table_q4_pair_up_encoder != nil &&
        g_moe_table_q4_sum_down_encoder != nil;
    const bool can_single_token_q4_expert_address_table =
        n_total_expert == 384 &&
        getenv("DS4_METAL_ENABLE_Q4_EXPERT_ADDRESS_TABLE") != NULL &&
        getenv("DS4_METAL_DISABLE_Q4_EXPERT_ADDRESS_TABLE") == NULL &&
        g_moe_mul_mv_addr_q4_k_pair_swiglu_pipeline != nil &&
        g_moe_mul_mv_addr_q4_k_sum6_pipeline != nil;
    const bool use_single_token_q4_one_tensor =
        gate_type == DS4_METAL_TENSOR_Q4_K &&
        down_type == DS4_METAL_TENSOR_Q4_K &&
        n_tokens == 1 &&
        n_expert == 6 &&
        n_total_expert >= 128 &&
        (g_ssd_streaming_mode ||
         (gate_tensor_bytes >= q4_selected_min_tensor_bytes &&
          down_tensor_bytes >= q4_selected_min_tensor_bytes)) &&
        !g_quality_mode &&
        getenv("DS4_METAL_MOE_WRITE_CLAMPED_ACT") == NULL &&
        getenv("DS4_METAL_DISABLE_ROUTED_PAIR_SWIGLU_FUSION") == NULL &&
        (can_single_token_q4_grouped ||
         can_single_token_q4_group6 ||
         can_single_token_q4_group8 ||
         can_single_token_q4_group24 ||
         can_single_token_q4_exact_tensor_id ||
         can_single_token_q4_expert_address_table ||
         can_single_token_q4_expert_table ||
         can_single_token_q4_selected_slots);
    const bool use_single_token_mxfp4_one_tensor =
        gate_type == DS4_METAL_TENSOR_MXFP4 &&
        down_type == DS4_METAL_TENSOR_MXFP4 &&
        n_tokens == 1 &&
        n_expert == 6 &&
        n_total_expert >= 128 &&
        !g_quality_mode &&
        getenv("DS4_METAL_MOE_WRITE_CLAMPED_ACT") == NULL &&
        getenv("DS4_METAL_DISABLE_ROUTED_PAIR_SWIGLU_FUSION") == NULL &&
        g_moe_mul_mv_id_mxfp4_pair_swiglu_pipeline != nil &&
        g_moe_mul_mv_id_mxfp4_sum6_pipeline != nil &&
        (!g_ssd_streaming_mode ||
         (g_moe_mul_mv_slots6_mxfp4_pair_swiglu_pipeline != nil &&
          g_moe_mul_mv_slots6_mxfp4_sum6_pipeline != nil));
    if (use_single_token_q4_one_tensor || use_single_token_mxfp4_one_tensor) {
        if (mid_is_f16) *mid_is_f16 = false;
        return ds4_gpu_routed_moe_one_tensor(out,
                                             gate,
                                             up,
                                             mid,
                                             experts,
                                             model_map,
                                             model_size,
                                             gate_blob,
                                             up_blob,
                                             down_blob,
                                             gate_type,
                                             down_type,
                                             gate_expert_bytes,
                                             gate_row_bytes,
                                             down_expert_bytes,
                                             down_row_bytes,
                                             expert_in_dim,
                                             expert_mid_dim,
                                             out_dim,
                                             selected,
                                             weights,
                                             n_total_expert,
                                             n_expert,
                                             clamp,
                                             x,
                                             NULL,
                                             layer_index,
                                             force_resident);
    }

    @autoreleasepool {
        id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(x);
        id<MTLBuffer> gatebuf = ds4_gpu_tensor_buffer(gate);
        id<MTLBuffer> upbuf = ds4_gpu_tensor_buffer(up);
        id<MTLBuffer> midbuf = ds4_gpu_tensor_buffer(mid);
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out);
        id<MTLBuffer> expertsbuf = ds4_gpu_tensor_buffer(experts);
        id<MTLBuffer> selectedbuf = ds4_gpu_tensor_buffer(selected);
        id<MTLBuffer> weightsbuf = ds4_gpu_tensor_buffer(weights);
        const uint64_t x_bytes = (uint64_t)n_tokens * expert_in_dim * sizeof(float);
        const uint64_t mid_bytes = (uint64_t)n_tokens * n_expert * expert_mid_dim * sizeof(float);
        const uint64_t out_bytes = (uint64_t)n_tokens * out_dim * sizeof(float);
        const uint64_t selected_bytes = (uint64_t)n_tokens * n_expert * sizeof(int);
        const uint64_t weights_bytes = (uint64_t)n_tokens * n_expert * sizeof(float);
        if (!xbuf || !gatebuf || !upbuf || !midbuf || !outbuf || !selectedbuf || !weightsbuf ||
            ds4_gpu_tensor_bytes(x) < x_bytes ||
            ds4_gpu_tensor_bytes(gate) < mid_bytes ||
            ds4_gpu_tensor_bytes(up) < mid_bytes ||
            ds4_gpu_tensor_bytes(mid) < mid_bytes ||
            ds4_gpu_tensor_bytes(out) < out_bytes ||
            ds4_gpu_tensor_bytes(selected) < selected_bytes ||
            ds4_gpu_tensor_bytes(weights) < weights_bytes) {
            fprintf(stderr, "ds4: Metal routed batch MoE received undersized activation buffers\n");
            return 0;
        }
        uint64_t gate_inner = 0;
        uint64_t up_inner = 0;
        uint64_t down_inner = 0;
        id<MTLBuffer> gate_buf = nil;
        id<MTLBuffer> up_buf = nil;
        id<MTLBuffer> down_buf = nil;
        DS4MetalQ4ExpertTable *gate_table = nil;
        DS4MetalQ4ExpertTable *up_table = nil;
        DS4MetalQ4ExpertTable *down_table = nil;
        id q4_table_layer_residency = nil;
        id<MTLBuffer> stream_gate_addr_buf = nil;
        id<MTLBuffer> stream_up_addr_buf = nil;
        id<MTLBuffer> stream_down_addr_buf = nil;
        id<MTLBuffer> stream_overflow_gate = nil;
        id<MTLBuffer> stream_overflow_up = nil;
        id<MTLBuffer> stream_overflow_down = nil;
        ds4_gpu_stream_expert_cache_entry
            *stream_resources[DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT] = { NULL };
        uint32_t stream_resource_count = 0;
        uint32_t stream_unique = 0;

        const uint32_t pair_rows = n_tokens * n_expert;
        const uint64_t down_scratch_bytes = (uint64_t)pair_rows * out_dim * sizeof(float);

        const uint32_t gate_nr0 = ds4_gpu_routed_mv_nr0(gate_type);
        const uint32_t down_nr0 = ds4_gpu_routed_mv_nr0(down_type);
        id<MTLComputePipelineState> gate_mv_pipeline = ds4_gpu_routed_mv_pipeline(gate_type);
        id<MTLComputePipelineState> down_mv_pipeline = ds4_gpu_routed_mv_pipeline(down_type);
        id<MTLComputePipelineState> gate_mm_pipeline = nil;
        id<MTLComputePipelineState> up_mm_pipeline = nil;
        id<MTLComputePipelineState> down_mm_pipeline = nil;
        id<MTLComputePipelineState> pair_swiglu_mm_pipeline = nil;
        if (gate_nr0 == 0 || down_nr0 == 0 || !gate_mv_pipeline || !down_mv_pipeline) {
            fprintf(stderr, "ds4: unsupported Metal routed batch MoE quant types gate=%u down=%u\n",
                    gate_type, down_type);
            return 0;
        }
        const bool use_iq2_batch_selected_addr =
            !force_resident &&
            ds4_gpu_stream_prefill_batch_selected_addr_enabled(n_tokens,
                                                               n_total_expert,
                                                               n_expert,
                                                               gate_type,
                                                               down_type) &&
            n_tokens > 1 &&
            n_total_expert <= DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT &&
            !g_quality_mode &&
            getenv("DS4_METAL_MOE_WRITE_CLAMPED_ACT") == NULL &&
            getenv("DS4_METAL_DISABLE_ROUTED_PAIR_SWIGLU_FUSION") == NULL &&
            g_moe_mul_mv_addr_iq2_xxs_pair_swiglu_pipeline != nil &&
            g_moe_mul_mv_addr_q2_k_sum6_pipeline != nil;
        const bool use_iq2_cached_batch =
            g_ssd_streaming_mode && !force_resident && g_tp_split_world == 1 &&
            !ds4_gpu_streaming_prefill_full_layer_active() &&
            gate_type == DS4_METAL_TENSOR_IQ2_XXS &&
            down_type == DS4_METAL_TENSOR_IQ2_XXS && n_expert == 8 &&
            n_tokens < 256 &&
            n_total_expert <= DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT &&
            ds4_gpu_stream_expert_cache_note_expert_size(gate_expert_bytes,
                                                         down_expert_bytes) &&
            ds4_gpu_stream_expert_cache_configured_count() >= n_total_expert &&
            getenv("DS4_METAL_GLM_DISABLE_STREAMING_EXPERT_CACHE") == NULL &&
            getenv("DS4_METAL_DISABLE_IQ2_STREAM_ADDR_TABLE") == NULL &&
            getenv("DS4_METAL_DISABLE_STREAMING_EXPERT_ADDR_TABLE") == NULL &&
            getenv("DS4_METAL_DISABLE_ROUTED_PAIR_SWIGLU_FUSION") == NULL &&
            getenv("DS4_METAL_DISABLE_TINY_PAIR_SWIGLU_FUSION") == NULL &&
            getenv("DS4_METAL_MOE_WRITE_CLAMPED_ACT") == NULL &&
            getenv("DS4_METAL_DISABLE_STREAMING_PREFILL_BATCH_SELECTED_ADDR") == NULL;
        const bool use_cached_batch = use_iq2_batch_selected_addr || use_iq2_cached_batch;

        ds4_gpu_mul_mv_id_args gate_args =
            ds4_gpu_make_mul_mv_id_args(expert_in_dim, expert_mid_dim, n_total_expert,
                                          gate_row_bytes, gate_expert_bytes,
                                          1, n_expert, n_tokens, gate_nr0);
        gate_args.tp_rank = g_tp_split_rank;
        gate_args.tp_world = g_tp_split_world;
        ds4_gpu_tp_own_fill(n_total_expert, &gate_args.tp_own_first, &gate_args.tp_own_count);
        gate_args.tp_expert_base = tp_expert_base_host;
        ds4_gpu_mul_mv_id_args down_args =
            ds4_gpu_make_mul_mv_id_args(expert_mid_dim, out_dim, n_total_expert,
                                          down_row_bytes, down_expert_bytes,
                                          n_expert, n_expert, n_tokens, down_nr0);
        down_args.tp_rank = g_tp_split_rank;
        down_args.tp_world = g_tp_split_world;
        ds4_gpu_tp_own_fill(n_total_expert, &down_args.tp_own_first, &down_args.tp_own_count);
        down_args.tp_expert_base = tp_expert_base_host;
        const bool q4_batch_expert_table_auto =
            gate_type == DS4_METAL_TENSOR_Q4_K &&
            down_type == DS4_METAL_TENSOR_Q4_K &&
            ds4_gpu_pro_q4_expert_table_auto_enabled(n_total_expert,
                                                     n_expert,
                                                     gate_tensor_bytes,
                                                     down_tensor_bytes);
        const bool q4_batch_table_queue_residency =
            ds4_gpu_q4_table_queue_residency_enabled(q4_batch_expert_table_auto);
        const bool enable_q4_batch_expert_table =
            getenv("DS4_METAL_ENABLE_Q4_BATCH_EXPERT_TABLE") != NULL ||
            getenv("DS4_METAL_ENABLE_Q4_EXPERT_TABLE") != NULL ||
            q4_batch_expert_table_auto;
        const bool use_q4_batch_expert_table =
            !g_ssd_streaming_mode &&
            gate_type == DS4_METAL_TENSOR_Q4_K &&
            down_type == DS4_METAL_TENSOR_Q4_K &&
            n_expert == 6 &&
            n_tokens > 1 &&
            n_total_expert == 384 &&
            gate_tensor_bytes >= q4_selected_min_tensor_bytes &&
            down_tensor_bytes >= q4_selected_min_tensor_bytes &&
            !g_quality_mode &&
            getenv("DS4_METAL_MOE_WRITE_CLAMPED_ACT") == NULL &&
            getenv("DS4_METAL_DISABLE_ROUTED_PAIR_SWIGLU_FUSION") == NULL &&
            getenv("DS4_METAL_DISABLE_Q4_BATCH_EXPERT_TABLE") == NULL &&
            getenv("DS4_METAL_DISABLE_Q4_EXPERT_TABLE") == NULL &&
            g_moe_mul_mv_table_q4_k_pair_swiglu_pipeline != nil &&
            g_moe_mul_mv_table_q4_k_sum6_pipeline != nil &&
            g_moe_table_q4_pair_gate_encoder != nil &&
            g_moe_table_q4_pair_up_encoder != nil &&
            g_moe_table_q4_sum_down_encoder != nil &&
            enable_q4_batch_expert_table &&
            (getenv("DS4_METAL_Q4_TABLE_USE_RESOURCES") != NULL ||
             getenv("DS4_METAL_Q4_TABLE_RESIDENCY_SET") != NULL ||
             q4_batch_table_queue_residency ||
             ds4_gpu_q4_table_model_residency_enabled());
        const bool by_slot = ds4_gpu_tp_slots_on() && !g_tp_expert_phase_prefill;
        const bool use_mm_id =
            !use_q4_batch_expert_table &&
            !use_iq2_batch_selected_addr &&
            !by_slot &&
            n_tokens >= 32u &&
            ds4_gpu_mul_mm_id_map0_name(n_expert) != NULL;
        bool mm_id_mpp_active = false;
        const uint64_t packed_rows = (uint64_t)n_tokens * n_expert;
        const uint64_t packed_header = ((uint64_t)n_total_expert + 31u) / 32u * 32u * sizeof(uint32_t);
        const uint64_t packed_width = expert_in_dim > expert_mid_dim ? expert_in_dim : expert_mid_dim;
        const bool v41_packed = n_total_expert == 384u && expert_in_dim == 5120u &&
            expert_mid_dim == 2304u;
        const uint64_t packed_limit = (v41_packed ? UINT64_C(512) : UINT64_C(256)) << 20;
        const bool use_packed_mpp = use_mm_id && !g_quality_mode &&
            (!g_ssd_streaming_mode || force_resident) && n_tokens >= 512u &&
            n_tokens <= (v41_packed ? 8192u : 4096u) &&
            n_expert == 6u && n_total_expert <= 384u &&
            expert_in_dim <= 5120u && expert_mid_dim <= 4096u &&
            packed_header + packed_rows * packed_width * sizeof(uint16_t) <= packed_limit &&
            ds4_gpu_routed_mm_mpp_mask() == 7 &&
            ((gate_type == DS4_METAL_TENSOR_IQ2_XXS && down_type == DS4_METAL_TENSOR_Q2_K) ||
             (g_tp_split_world == 2 && gate_type == DS4_METAL_TENSOR_MXFP4 &&
              down_type == DS4_METAL_TENSOR_MXFP4 &&
              getenv("DS4_METAL_DISABLE_MXFP4_MM_ID_MPP") == NULL)) &&
            getenv("DS4_METAL_DISABLE_ROUTED_MPP_PACKED") == NULL;
        const bool packed_m32n128 = use_packed_mpp && n_tokens >= 8192u &&
            n_total_expert == 384u && expert_in_dim == 5120u && expert_mid_dim == 2304u &&
            gate_type == DS4_METAL_TENSOR_IQ2_XXS && down_type == DS4_METAL_TENSOR_Q2_K &&
            !getenv("DS4_METAL_DISABLE_V41_PACKED_M32N128");
        const bool owned_pairs = use_packed_mpp && g_tp_split_world > 1 &&
            getenv("DS4_METAL_GRAPH_DUMP_PREFIX") == NULL &&
            getenv("DS4_METAL_DISABLE_ROUTED_OWNED_PAIRS") == NULL;
        if (owned_pairs) {
            static int said;
            if (!said) {
                said = 1;
                fprintf(stderr, "ds4: routed prefill's packed pass runs rank %d of %d's own pairs alone "
                                "(DS4_METAL_DISABLE_ROUTED_OWNED_PAIRS=1 runs every pair and zero-fills the others')\n",
                        (int)g_tp_split_rank, (int)g_tp_split_world);
            }
        }
        const bool v41_decode_batch = n_tokens <= 8u && n_total_expert == 384u &&
            n_expert == 6u && expert_in_dim == 5120u && expert_mid_dim == 2304u &&
            out_dim == 5120u &&
            ((gate_type == DS4_METAL_TENSOR_IQ2_XXS && down_type == DS4_METAL_TENSOR_Q2_K) ||
             (gate_type == DS4_METAL_TENSOR_Q4_K && down_type == DS4_METAL_TENSOR_Q4_K));
        const bool use_tiny_pair_mv =
            !g_quality_mode &&
            (n_tokens <= 5u || v41_decode_batch ||
             (n_tokens == 6u && ds4_gpu_device_is_m5_apple_silicon() &&
              (gate_type == DS4_METAL_TENSOR_IQ2_XXS ||
               gate_type == DS4_METAL_TENSOR_Q4_K ||
               ((g_tp_split_world == 2 || n_expert == 3u) &&
                gate_type == DS4_METAL_TENSOR_MXFP4)))) &&
            !use_q4_batch_expert_table &&
            !use_mm_id &&
            ((gate_type == DS4_METAL_TENSOR_IQ2_XXS && g_moe_mul_mv_id_iq2_xxs_pair_pipeline) ||
             (gate_type == DS4_METAL_TENSOR_Q4_K && g_moe_mul_mv_id_q4_k_pair_pipeline) ||
             (gate_type == DS4_METAL_TENSOR_MXFP4 &&
              g_moe_mul_mv_id_mxfp4_pair_swiglu_pipeline &&
              getenv("DS4_METAL_DISABLE_TINY_PAIR_SWIGLU_FUSION") == NULL &&
              getenv("DS4_METAL_MOE_WRITE_CLAMPED_ACT") == NULL));
        id<MTLComputePipelineState> tiny_pair_swiglu_pipeline = nil;
        const bool use_tp_mxfp4_static_batch = use_tiny_pair_mv &&
            ds4_gpu_device_is_m5_apple_silicon() && g_tp_split_world == 2 &&
            gate_type == DS4_METAL_TENSOR_MXFP4 && down_type == DS4_METAL_TENSOR_MXFP4 &&
            n_expert == 6 && n_total_expert == 256 &&
            expert_in_dim == 4096 && expert_mid_dim == 2048 && out_dim == 4096 &&
            gate_row_bytes == 2176 && gate_expert_bytes == 4456448 &&
            down_row_bytes == 1088 && down_expert_bytes == 4456448 &&
            !g_ssd_streaming_mode &&
            getenv("DS4_METAL_DISABLE_M5_TP_MXFP4_STATIC") == NULL &&
            g_moe_mul_mv_id_mxfp4_pair_swiglu_tp_static_pipeline_nsg1 != nil &&
            g_moe_mul_mv_id_mxfp4_sum6_tp_full_rows_static_pipeline_nsg1 != nil;
        if (gate_type == DS4_METAL_TENSOR_IQ2_XXS) {
            tiny_pair_swiglu_pipeline = g_moe_mul_mv_id_iq2_xxs_pair_swiglu_pipeline;
        } else if (gate_type == DS4_METAL_TENSOR_Q4_K) {
            tiny_pair_swiglu_pipeline = g_moe_mul_mv_id_q4_k_pair_swiglu_pipeline;
        } else if (gate_type == DS4_METAL_TENSOR_MXFP4) {
            tiny_pair_swiglu_pipeline = use_tp_mxfp4_static_batch ?
                g_moe_mul_mv_id_mxfp4_pair_swiglu_tp_static_pipeline_nsg1 :
                g_moe_mul_mv_id_mxfp4_pair_swiglu_pipeline;
        }
        const bool use_tiny_pair_swiglu =
            use_tiny_pair_mv &&
            tiny_pair_swiglu_pipeline != nil &&
            getenv("DS4_METAL_DISABLE_TINY_PAIR_SWIGLU_FUSION") == NULL &&
            getenv("DS4_METAL_MOE_WRITE_CLAMPED_ACT") == NULL;
        ds4_gpu_mul_mm_id_map_args gate_map_args = { 0 };
        ds4_gpu_mul_mm_id_args gate_mm_args = { 0 };
        ds4_gpu_mul_mm_id_args down_mm_args = { 0 };
        id<MTLComputePipelineState> map_pipeline = nil;
        const bool request_mid_f16 =
            !g_quality_mode &&
            !use_q4_batch_expert_table &&
            !use_iq2_batch_selected_addr;
        const bool use_mm_id_pair_swiglu =
            use_mm_id &&
            !(gate_type == DS4_METAL_TENSOR_IQ2_XXS &&
              (ds4_gpu_routed_mm_mpp_mask() & 3) == 3) &&
            g_tp_split_world <= 1 &&
            request_mid_f16 &&
            n_expert == 6 &&
            ((gate_type == DS4_METAL_TENSOR_IQ2_XXS &&
              down_type == DS4_METAL_TENSOR_Q2_K) ||
             (gate_type == DS4_METAL_TENSOR_Q4_K &&
              down_type == DS4_METAL_TENSOR_Q4_K) ||
             (gate_type == DS4_METAL_TENSOR_MXFP4 &&
              down_type == DS4_METAL_TENSOR_MXFP4)) &&
            getenv("DS4_METAL_DISABLE_MOE_MM_ID_PAIR_SWIGLU") == NULL &&
            getenv("DS4_METAL_MOE_WRITE_CLAMPED_ACT") == NULL &&
            getenv("DS4_METAL_GRAPH_DUMP_PREFIX") == NULL;
        const bool use_pre_m5_mxfp4_mm_id_pair_swiglu_compact_tile_default =
            ds4_gpu_device_is_pre_m5_apple_silicon() &&
            !g_ssd_streaming_mode &&
            n_tokens >= 2048u &&
            getenv("DS4_METAL_DISABLE_PRE_M5_MXFP4_MOE_MM_ID_PAIR_SWIGLU_COMPACT_TILE") == NULL;
        const bool use_mxfp4_mm_id_pair_swiglu_compact_tile =
            use_mm_id_pair_swiglu &&
            gate_type == DS4_METAL_TENSOR_MXFP4 &&
            down_type == DS4_METAL_TENSOR_MXFP4 &&
            g_tp_split_world == 1 &&
            (use_pre_m5_mxfp4_mm_id_pair_swiglu_compact_tile_default ||
             (g_test_flags & DS4_GPU_TEST_MXFP4_PAIR_COMPACT_TILE) != 0u);
        const bool use_pre_m5_mxfp4_mm_id_map_scatter_default =
            ds4_gpu_device_is_pre_m5_apple_silicon() &&
            n_tokens >= 2048u &&
            getenv("DS4_METAL_DISABLE_PRE_M5_MXFP4_MOE_MM_ID_MAP_SCATTER") == NULL;
        const bool use_mxfp4_mm_id_map_scatter =
            use_mxfp4_mm_id_pair_swiglu_compact_tile &&
            gate_type == DS4_METAL_TENSOR_MXFP4 &&
            down_type == DS4_METAL_TENSOR_MXFP4 &&
            n_expert == 6 &&
            !g_ssd_streaming_mode &&
            g_tp_split_world == 1 &&
            (use_pre_m5_mxfp4_mm_id_map_scatter_default ||
             (g_test_flags & DS4_GPU_TEST_MXFP4_MAP_SCATTER) != 0u);
        const bool use_pre_m5_mxfp4_mm_id_pair_tail_simdgroup_cull_default =
            ds4_gpu_device_is_pre_m5_apple_silicon() &&
            !g_ssd_streaming_mode &&
            n_tokens >= 2048u &&
            getenv("DS4_METAL_DISABLE_PRE_M5_MXFP4_MOE_MM_ID_PAIR_TAIL_SIMDGROUP_CULL") == NULL;
        const bool use_mxfp4_mm_id_pair_tail_simdgroup_cull =
            use_mm_id_pair_swiglu &&
            gate_type == DS4_METAL_TENSOR_MXFP4 &&
            down_type == DS4_METAL_TENSOR_MXFP4 &&
            g_tp_split_world == 1 &&
            (use_pre_m5_mxfp4_mm_id_pair_tail_simdgroup_cull_default ||
             (g_test_flags & DS4_GPU_TEST_MXFP4_PAIR_TAIL_CULL) != 0u);
        const bool use_pre_m5_mxfp4_mm_id_down_tail_simdgroup_cull_default =
            ds4_gpu_device_is_pre_m5_apple_silicon() &&
            !g_ssd_streaming_mode &&
            n_tokens >= 2048u &&
            getenv("DS4_METAL_DISABLE_PRE_M5_MXFP4_MOE_MM_ID_DOWN_TAIL_SIMDGROUP_CULL") == NULL;
        const bool use_mxfp4_mm_id_down_tail_simdgroup_cull =
            use_mm_id &&
            request_mid_f16 &&
            gate_type == DS4_METAL_TENSOR_MXFP4 &&
            down_type == DS4_METAL_TENSOR_MXFP4 &&
            g_tp_split_world == 1 &&
            (use_pre_m5_mxfp4_mm_id_down_tail_simdgroup_cull_default ||
             (g_test_flags & DS4_GPU_TEST_MXFP4_DOWN_TAIL_CULL) != 0u);
        const bool use_pre_m5_mxfp4_mm_id_down_half_lut_default =
            ds4_gpu_device_is_pre_m5_apple_silicon() &&
            n_tokens >= 2048u &&
            getenv("DS4_METAL_DISABLE_PRE_M5_MXFP4_MOE_MM_ID_DOWN_HALF_LUT") == NULL;
        const bool use_mxfp4_mm_id_down_half_lut =
            use_mm_id &&
            request_mid_f16 &&
            gate_type == DS4_METAL_TENSOR_MXFP4 &&
            down_type == DS4_METAL_TENSOR_MXFP4 &&
            n_expert == 6 &&
            !g_ssd_streaming_mode &&
            g_tp_split_world == 1 &&
            (use_pre_m5_mxfp4_mm_id_down_half_lut_default ||
             (g_test_flags & DS4_GPU_TEST_MXFP4_DOWN_HALF_LUT) != 0u);
        if (use_mm_id) {
            gate_map_args =
                ds4_gpu_make_mul_mm_id_map_args(expert_in_dim, n_total_expert, 1, n_expert, n_tokens);
            gate_mm_args =
                ds4_gpu_make_mul_mm_id_args(expert_in_dim, expert_mid_dim, n_total_expert,
                                              gate_row_bytes, gate_expert_bytes,
                                              1, n_expert, n_tokens);
            down_mm_args =
                ds4_gpu_make_mul_mm_id_args_src1_size(expert_mid_dim, out_dim, n_total_expert,
                                                        down_row_bytes, down_expert_bytes,
                                                        n_expert, n_expert, n_tokens,
                                                        request_mid_f16 ? sizeof(uint16_t) : sizeof(float));
            gate_mm_args.tp_rank = g_tp_split_rank;
            gate_mm_args.tp_world = g_tp_split_world;
            ds4_gpu_tp_own_fill(n_total_expert, &gate_mm_args.tp_own_first, &gate_mm_args.tp_own_count);
            gate_mm_args.tp_expert_base = tp_expert_base_host;
            down_mm_args.tp_rank = g_tp_split_rank;
            down_mm_args.tp_world = g_tp_split_world;
            ds4_gpu_tp_own_fill(n_total_expert, &down_mm_args.tp_own_first, &down_mm_args.tp_own_count);
            down_mm_args.tp_expert_base = tp_expert_base_host;
            if (owned_pairs) {
                gate_map_args.tp_rank = gate_mm_args.tp_rank;
                gate_map_args.tp_world = gate_mm_args.tp_world;
                gate_map_args.tp_own_first = gate_mm_args.tp_own_first;
                gate_map_args.tp_own_count = gate_mm_args.tp_own_count;
            }

            map_pipeline = ds4_gpu_get_pipeline(
                use_mxfp4_mm_id_map_scatter ?
                    "kernel_mul_mm_id_map_scatter_work_ne20_6" :
                    ds4_gpu_mul_mm_id_map0_name(n_expert));
            gate_mm_pipeline = ds4_gpu_routed_mm_pipeline(gate_type);
            up_mm_pipeline = ds4_gpu_routed_mm_pipeline(gate_type);
            down_mm_pipeline = use_mxfp4_mm_id_down_half_lut ?
                ds4_gpu_get_mul_mm_id_pipeline(
                    use_mxfp4_mm_id_down_tail_simdgroup_cull ?
                        "kernel_mul_mm_id_mxfp4_f16_half_lut_tail_cull" :
                        "kernel_mul_mm_id_mxfp4_f16_half_lut",
                    false) :
                use_mxfp4_mm_id_down_tail_simdgroup_cull ?
                    ds4_gpu_get_mul_mm_id_pipeline(
                        "kernel_mul_mm_id_mxfp4_f16_tail_cull", false) :
                request_mid_f16 ?
                    ds4_gpu_routed_mm_f16_rhs_pipeline(down_type) :
                    ds4_gpu_routed_mm_pipeline(down_type);
            const int mpp_mask = ds4_gpu_routed_mm_mpp_mask();
            if (mpp_mask && gate_type == DS4_METAL_TENSOR_IQ2_XXS) {
                id<MTLComputePipelineState> mpp =
                    ds4_gpu_get_mul_mm_id_pipeline("kernel_mul_mm_id_iq2_xxs_f32_mpp", false);
                if (mpp) {
                    if (mpp_mask & 1) gate_mm_pipeline = mpp;
                    if (mpp_mask & 2) up_mm_pipeline = mpp;
                }
            }
            static int mxfp4_mpp = -1;
            if (mxfp4_mpp < 0)
                mxfp4_mpp = getenv("DS4_METAL_DISABLE_MXFP4_MM_ID_MPP") == NULL;
            if (mpp_mask && mxfp4_mpp && gate_type == DS4_METAL_TENSOR_MXFP4) {
                id<MTLComputePipelineState> mpp =
                    ds4_gpu_get_mul_mm_id_pipeline("kernel_mul_mm_id_mxfp4_f32_mpp", false);
                if (mpp) {
                    if (mpp_mask & 1) gate_mm_pipeline = mpp;
                    if (mpp_mask & 2) up_mm_pipeline = mpp;
                }
            }
            static int q4_k_mpp = -1;
            if (q4_k_mpp < 0)
                q4_k_mpp = getenv("DS4_METAL_DISABLE_Q4_K_MM_ID_MPP") == NULL;
            if (mpp_mask && q4_k_mpp && gate_type == DS4_METAL_TENSOR_Q4_K) {
                id<MTLComputePipelineState> mpp =
                    ds4_gpu_get_mul_mm_id_pipeline("kernel_mul_mm_id_q4_K_f32_dbuf_mpp", false);
                if (mpp) {
                    if (mpp_mask & 1) gate_mm_pipeline = mpp;
                    if (mpp_mask & 2) up_mm_pipeline = mpp;
                    mm_id_mpp_active = true;
                }
            }
            if ((mpp_mask & 4) && mxfp4_mpp && request_mid_f16 &&
                down_type == DS4_METAL_TENSOR_MXFP4) {
                id<MTLComputePipelineState> mpp =
                    ds4_gpu_get_mul_mm_id_pipeline("kernel_mul_mm_id_mxfp4_f16_mpp", false);
                if (mpp) {
                    down_mm_pipeline = mpp;
                }
            }
            if ((mpp_mask & 4) && q4_k_mpp && request_mid_f16 &&
                down_type == DS4_METAL_TENSOR_Q4_K) {
                id<MTLComputePipelineState> mpp =
                    ds4_gpu_get_mul_mm_id_pipeline("kernel_mul_mm_id_q4_K_f16_dbuf_mpp", false);
                if (mpp) {
                    down_mm_pipeline = mpp;
                    mm_id_mpp_active = true;
                }
            }
            if ((mpp_mask & 4) && request_mid_f16 &&
                (down_type == DS4_METAL_TENSOR_Q2_K || down_type == DS4_METAL_TENSOR_IQ2_XXS)) {
                id<MTLComputePipelineState> mpp = ds4_gpu_get_mul_mm_id_pipeline(
                    down_type == DS4_METAL_TENSOR_Q2_K ?
                        "kernel_mul_mm_id_q2_K_f16_mpp" :
                        "kernel_mul_mm_id_iq2_xxs_f16_mpp", false);
                if (mpp) {
                    down_mm_pipeline = mpp;
                }
            }
            if (use_packed_mpp) {
                gate_mm_pipeline = up_mm_pipeline =
                    ds4_gpu_get_pipeline(gate_type == DS4_METAL_TENSOR_MXFP4 ?
                        "kernel_mul_mm_id_mxfp4_mpp_packed" : packed_m32n128 ?
                        "kernel_mul_mm_id_iq2_xxs_mpp_packed_m32n128" : "kernel_mul_mm_id_iq2_xxs_mpp_packed");
                down_mm_pipeline = ds4_gpu_get_pipeline(down_type == DS4_METAL_TENSOR_MXFP4 ?
                        "kernel_mul_mm_id_mxfp4_mpp_packed" : packed_m32n128 ?
                        "kernel_mul_mm_id_q2_K_mpp_packed_m32n128" : "kernel_mul_mm_id_q2_K_mpp_packed");
            }
            if (use_packed_mpp) mm_id_mpp_active = false;
            if (use_mm_id_pair_swiglu) {
                const bool use_mxfp4_mm_id_pair_half_scale =
                    gate_type == DS4_METAL_TENSOR_MXFP4 &&
                    ds4_gpu_device_is_pre_m5_apple_silicon() &&
                    getenv("DS4_METAL_DISABLE_PRE_M5_MXFP4_MM_ID_PAIR_HALF_SCALE") == NULL &&
                    !g_quality_mode &&
                    !g_ssd_streaming_mode &&
                    g_tp_split_world == 1;
                pair_swiglu_mm_pipeline =
                    ds4_gpu_get_pipeline(
                        gate_type == DS4_METAL_TENSOR_Q4_K ?
                            "kernel_mul_mm_id_q4_K_pair_swiglu_f16" :
                        gate_type == DS4_METAL_TENSOR_MXFP4 ?
                            (use_mxfp4_mm_id_pair_swiglu_compact_tile ?
                                (use_mxfp4_mm_id_pair_half_scale ?
                                    "kernel_mul_mm_id_mxfp4_pair_swiglu_f16_compact_tail_cull_half_scale" :
                                    "kernel_mul_mm_id_mxfp4_pair_swiglu_f16_compact_tail_cull") :
                             use_mxfp4_mm_id_pair_tail_simdgroup_cull ?
                                (use_mxfp4_mm_id_pair_half_scale ?
                                    "kernel_mul_mm_id_mxfp4_pair_swiglu_f16_tail_cull_half_scale" :
                                    "kernel_mul_mm_id_mxfp4_pair_swiglu_f16_tail_cull") :
                                (use_mxfp4_mm_id_pair_half_scale ?
                                    "kernel_mul_mm_id_mxfp4_pair_swiglu_f16_half_scale" :
                                    "kernel_mul_mm_id_mxfp4_pair_swiglu_f16")) :
                            "kernel_mul_mm_id_iq2_xxs_pair_swiglu_f16");
            }
            if (!map_pipeline || !gate_mm_pipeline || !up_mm_pipeline || !down_mm_pipeline ||
                (use_mm_id_pair_swiglu && !pair_swiglu_mm_pipeline)) {
                return 0;
            }
        }

        if (use_iq2_cached_batch && use_mm_id) {
            const int mpp = ds4_gpu_routed_mm_mpp_mask();
            gate_mm_pipeline = up_mm_pipeline = ds4_gpu_get_mul_mm_id_pipeline(
                mpp ? "kernel_mul_mm_id_iq2_xxs_cached_f32_mpp" :
                      "kernel_mul_mm_id_iq2_xxs_cached_f32", false);
            down_mm_pipeline = ds4_gpu_get_mul_mm_id_pipeline(
                request_mid_f16 ? (mpp ? "kernel_mul_mm_id_iq2_xxs_cached_f16_mpp" :
                                        "kernel_mul_mm_id_iq2_xxs_cached_f16") :
                                  "kernel_mul_mm_id_iq2_xxs_cached_f32", false);
            if (!gate_mm_pipeline || !down_mm_pipeline) return 0;
        }
        if (use_cached_batch) {
            const int had_batch = g_batch_cb != nil;
            if (had_batch && ds4_gpu_end_commands() == 0) {
                return 0;
            }
            if (ds4_gpu_stream_expert_cache_prepare_selected_batch(
                        model_map,
                        model_size,
                        layer_index,
                        selected,
                        n_tokens,
                        n_total_expert,
                        n_expert,
                        gate_blob,
                        up_blob,
                        down_blob,
                        gate_expert_bytes,
                        down_expert_bytes,
                        false,
                        &stream_gate_addr_buf,
                        &stream_up_addr_buf,
                        &stream_down_addr_buf,
                        stream_resources,
                        &stream_resource_count,
                        &stream_unique,
                        &stream_overflow_gate,
                        &stream_overflow_up,
                        &stream_overflow_down) != DS4_STREAM_EXPERT_BATCH_READY) {
                return 0;
            }
            if (stream_unique == 0) {
                if (g_tp_split_world > 1) {
                    if (had_batch && ds4_gpu_begin_commands() == 0) {
                        ds4_gpu_stream_expert_cache_clear_layer(layer_index);
                        return 0;
                    }
                    if (mid_is_f16) *mid_is_f16 = false;
                    return ds4_gpu_zero_or_copy_tensor_ordered(
                        out, NULL, (uint64_t)n_tokens * out_dim * sizeof(float), "routed_moe_batch_empty");
                }
                ds4_gpu_stream_expert_cache_clear_layer(layer_index);
                fprintf(stderr,
                        "ds4: Metal streaming prefill batch selected addr layer=%u "
                        "produced no resident experts\n",
                        layer_index);
                return 0;
            }
            for (uint32_t i = 0; i < stream_resource_count; i++) {
                ds4_gpu_stream_expert_cache_entry *entry = stream_resources[i];
                if (!entry ||
                    !entry->valid ||
                    !entry->gate_buffer ||
                    !entry->up_buffer ||
                    !entry->down_buffer) {
                    fprintf(stderr,
                            "ds4: Metal streaming prefill batch selected addr layer=%u "
                            "lost resident expert resource %u/%u during preparation\n",
                            layer_index,
                            i,
                            stream_resource_count);
                    ds4_gpu_stream_expert_cache_clear_layer(layer_index);
                    return 0;
                }
            }
            if (had_batch && ds4_gpu_begin_commands() == 0) {
                fprintf(stderr,
                        "ds4: Metal streaming prefill batch selected addr layer=%u "
                        "failed to reopen command batch after preparation\n",
                        layer_index);
                ds4_gpu_stream_expert_cache_clear_layer(layer_index);
                return 0;
            }
        }

        if (use_q4_batch_expert_table) {
            gate_table = ds4_gpu_q4_expert_table(model_map,
                                                 model_size,
                                                 gate_offset,
                                                 gate_expert_bytes,
                                                 n_total_expert,
                                                 g_moe_table_q4_pair_gate_encoder);
            up_table = ds4_gpu_q4_expert_table(model_map,
                                               model_size,
                                               up_offset,
                                               gate_expert_bytes,
                                               n_total_expert,
                                               g_moe_table_q4_pair_up_encoder);
            down_table = ds4_gpu_q4_expert_table(model_map,
                                                 model_size,
                                                 down_offset,
                                                 down_expert_bytes,
                                                 n_total_expert,
                                                 g_moe_table_q4_sum_down_encoder);
            if (!gate_table || !up_table || !down_table) {
                return 0;
            }
            q4_table_layer_residency =
                ds4_gpu_q4_expert_layer_residency_set(gate_table,
                                                       up_table,
                                                       down_table,
                                                       q4_batch_expert_table_auto);
            if ((q4_batch_table_queue_residency ||
                 getenv("DS4_METAL_Q4_TABLE_RESIDENCY_SET") != NULL) &&
                !q4_table_layer_residency &&
                !ds4_gpu_q4_table_model_residency_enabled()) {
                fprintf(stderr, "ds4: Metal Q4 batch expert table residency set is not available\n");
                return 0;
            }
        } else if (use_cached_batch) {
            if (n_expert > 1 && (!expertsbuf ||
                ds4_gpu_tensor_bytes(experts) < down_scratch_bytes)) {
                if (!ds4_gpu_ensure_scratch_buffer(&g_moe_down_scratch_buffer,
                                                   &g_moe_down_scratch_bytes,
                                                   (NSUInteger)down_scratch_bytes,
                                                   "ds4_moe_down_scratch")) {
                    ds4_gpu_stream_expert_cache_clear_layer(layer_index);
                    return 0;
                }
            }
        } else {
            if (n_expert > 1 && (!expertsbuf ||
                ds4_gpu_tensor_bytes(experts) < down_scratch_bytes)) {
                if (!ds4_gpu_ensure_scratch_buffer(&g_moe_down_scratch_buffer,
                                                   &g_moe_down_scratch_bytes,
                                                   (NSUInteger)down_scratch_bytes,
                                                   "ds4_moe_down_scratch")) {
                    return 0;
                }
            }
            gate_buf = ds4_gpu_wrap_model_range(model_map,
                                                model_size,
                                                gate_offset,
                                                gate_tensor_bytes,
                                                &gate_inner);
            up_buf = ds4_gpu_wrap_model_range(model_map,
                                              model_size,
                                              up_offset,
                                              gate_tensor_bytes,
                                              &up_inner);
            down_buf = ds4_gpu_wrap_model_range(model_map,
                                                model_size,
                                                down_offset,
                                                down_tensor_bytes,
                                                &down_inner);
            if (!gate_buf || !up_buf || !down_buf) return 0;
            if (getenv("DS4_GLM_TP_DEBUG") && layer_index == 3) {
                fprintf(stderr,
                        "ds4: batch mv binds l=%u rank=%d base=%d gate=%llu+%llu "
                        "up=%llu down=%llu inner=%llu/%llu/%llu ne02=%d nei0=%d nr0=%d\n",
                        layer_index, g_tp_split_rank, tp_expert_base_host,
                        (unsigned long long)gate_offset,
                        (unsigned long long)gate_tensor_bytes,
                        (unsigned long long)up_offset,
                        (unsigned long long)down_offset,
                        (unsigned long long)gate_inner,
                        (unsigned long long)up_inner,
                        (unsigned long long)down_inner,
                        gate_args.ne02, gate_args.nei0, gate_args.nr0);
            }
        }

        const bool q4_batch_table_boundary =
            use_q4_batch_expert_table &&
            g_batch_cb != nil &&
            getenv("DS4_METAL_Q4_TABLE_RESIDENCY_SET") != NULL &&
            !q4_batch_table_queue_residency &&
            getenv("DS4_METAL_DISABLE_Q4_TABLE_BOUNDARY") == NULL;
        if (q4_batch_table_boundary) {
            if (ds4_gpu_end_commands() == 0 || ds4_gpu_begin_commands() == 0) {
                return 0;
            }
        }

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        if (use_q4_batch_expert_table && !ds4_gpu_use_model_residency_set(cb)) {
            return 0;
        }
        if (!q4_batch_table_queue_residency &&
            q4_table_layer_residency &&
            [cb respondsToSelector:@selector(useResidencySet:)]) {
            [cb useResidencySet:q4_table_layer_residency];
        }
        const bool moe_stage_profile =
            g_batch_cb != nil &&
            ds4_gpu_stage_profile_enabled_for_layer("DS4_METAL_MOE_STAGE_PROFILE",
                                                    "DS4_METAL_MOE_STAGE_PROFILE_LAYER",
                                                    layer_index);
        const char *moe_stage_filter = getenv("DS4_METAL_MOE_STAGE_PROFILE_FILTER");
        const char *moe_path =
            use_q4_batch_expert_table ? "q4_table_pair_swiglu" :
            use_iq2_batch_selected_addr ? "iq2_batch_stream_addr" :
            use_iq2_cached_batch ? (use_mm_id ? "iq2_cached_mm" : "iq2_cached_mv") :
            use_mm_id_pair_swiglu ? "mm_id_pair_swiglu" :
            use_mm_id ? "mm_id" :
            use_tiny_pair_swiglu ? "tiny_pair_swiglu" :
            (use_tiny_pair_mv ? "tiny_pair_mv" : "mv");
        double moe_stage_t0 = moe_stage_profile ? ds4_gpu_now_ms() : 0.0;
        if (moe_stage_profile) {
            if (ds4_gpu_end_commands() == 0 || ds4_gpu_begin_commands() == 0) {
                return 0;
            }
            cb = ds4_gpu_command_buffer(&owned);
            if (!cb) return 0;
            moe_stage_t0 = ds4_gpu_now_ms();
        }
        if (use_iq2_cached_batch && stream_resource_count &&
            !ds4_gpu_stream_expert_cache_mark_entries_inflight(
                stream_resources, stream_resource_count, 0)) return 0;
#define DS4_METAL_PROFILE_MOE_STAGE(name) do { \
            if (ok && moe_stage_profile) { \
                if (ds4_gpu_end_commands() == 0) { \
                    ok = 0; \
                } else { \
                    const char *stage_name = (name); \
                    const double now_ms = ds4_gpu_now_ms(); \
                    const int print_stage = \
                        !moe_stage_filter || !moe_stage_filter[0] || \
                        strstr(stage_name, moe_stage_filter) != NULL; \
                    if (print_stage) { \
                        fprintf(stderr, \
                                "ds4: Metal routed MoE stage layer=%u tokens=%u pairs=%u experts=%u " \
                                "gate=%s down=%s path=%s mid=%s %s=%.3f ms\n", \
                                layer_index, n_tokens, pair_rows, n_expert, \
                                ds4_gpu_metal_tensor_type_name(gate_type), \
                                ds4_gpu_metal_tensor_type_name(down_type), \
                                moe_path, \
                                request_mid_f16 ? "f16" : "f32", \
                                stage_name, now_ms - moe_stage_t0); \
                    } \
                    moe_stage_t0 = now_ms; \
                    if (ds4_gpu_begin_commands() == 0) { \
                        ok = 0; \
                    } else { \
                        cb = ds4_gpu_command_buffer(&owned); \
                        if (!cb) ok = 0; \
                    } \
                } \
            } \
        } while (0)

        const NSUInteger gate_smem = ds4_gpu_routed_mv_smem(gate_type);
        const NSUInteger down_smem = ds4_gpu_routed_mv_smem(down_type);
        const NSUInteger gate_nsg = ds4_gpu_routed_mv_nsg(gate_type);
        const NSUInteger down_nsg = ds4_gpu_routed_mv_nsg(down_type);
        const bool gate_rows_per_group_is_nr0 = ds4_gpu_routed_mv_rows_per_group_is_nr0(gate_type);
        const bool down_rows_per_group_is_nr0 = ds4_gpu_routed_mv_rows_per_group_is_nr0(down_type);
        id<MTLComputePipelineState> down_sum6_pipeline = nil;
        if (down_type == DS4_METAL_TENSOR_Q2_K) {
            down_sum6_pipeline = g_moe_mul_mv_id_q2_k_sum6_pipeline;
        } else if (down_type == DS4_METAL_TENSOR_Q4_K) {
            down_sum6_pipeline = g_moe_mul_mv_id_q4_k_sum6_pipeline;
        } else if (down_type == DS4_METAL_TENSOR_MXFP4) {
            down_sum6_pipeline = use_tp_mxfp4_static_batch ?
                g_moe_mul_mv_id_mxfp4_sum6_tp_full_rows_static_pipeline_nsg1 :
                g_moe_mul_mv_id_mxfp4_sum6_pipeline;
        }
        const bool direct_down_sum =
            !g_quality_mode &&
            !use_q4_batch_expert_table &&
            !use_mm_id &&
            n_expert == 6 &&
            (n_tokens <= 4u || v41_decode_batch || use_tp_mxfp4_static_batch) &&
            down_sum6_pipeline != nil;
        int ok = 0;
        if (use_iq2_batch_selected_addr) {
            ds4_gpu_core_moe_swiglu_weight_args act_args = {
                .width = expert_mid_dim,
                .rows = pair_rows,
                .gate_row_stride = (uint64_t)expert_mid_dim * sizeof(float),
                .up_row_stride = (uint64_t)expert_mid_dim * sizeof(float),
                .mid_row_stride = (uint64_t)expert_mid_dim * sizeof(float),
                .weight_stride = sizeof(float),
                .write_clamped = 0,
                .clamp_value = clamp,
            };
            ok = ds4_gpu_encode_mul_mv_addr_iq2_pair_swiglu(
                    cb,
                    g_moe_mul_mv_addr_iq2_xxs_pair_swiglu_pipeline,
                    &gate_args,
                    &act_args,
                    stream_resources,
                    stream_resource_count,
                    stream_gate_addr_buf,
                    stream_up_addr_buf,
                    xbuf,
                    ds4_gpu_tensor_offset(x),
                    gatebuf,
                    ds4_gpu_tensor_offset(gate),
                    upbuf,
                    ds4_gpu_tensor_offset(up),
                    midbuf,
                    ds4_gpu_tensor_offset(mid),
                    selectedbuf,
                    ds4_gpu_tensor_offset(selected),
                    weightsbuf,
                    ds4_gpu_tensor_offset(weights),
                    gate_smem,
                    2,
                    false,
                    stream_overflow_gate,
                    stream_overflow_up);
            if (!ok) {
                fprintf(stderr,
                        "ds4: Metal streaming prefill batch selected addr layer=%u "
                        "failed to encode gate/up path tokens=%u unique=%u\n",
                        layer_index,
                        n_tokens,
                        stream_unique);
            }
        } else if (use_q4_batch_expert_table) {
            ds4_gpu_core_moe_swiglu_weight_args act_args = {
                .width = expert_mid_dim,
                .rows = pair_rows,
                .gate_row_stride = (uint64_t)expert_mid_dim * sizeof(float),
                .up_row_stride = (uint64_t)expert_mid_dim * sizeof(float),
                .mid_row_stride = (uint64_t)expert_mid_dim * sizeof(float),
                .weight_stride = sizeof(float),
                .write_clamped = 0,
                .clamp_value = clamp,
            };
            ok = ds4_gpu_encode_mul_mv_table_q4_pair_swiglu(cb,
                                                            g_moe_mul_mv_table_q4_k_pair_swiglu_pipeline,
                                                            &gate_args,
                                                            &act_args,
                                                            gate_table,
                                                            up_table,
                                                            xbuf,
                                                            ds4_gpu_tensor_offset(x),
                                                            gatebuf,
                                                            ds4_gpu_tensor_offset(gate),
                                                            upbuf,
                                                            ds4_gpu_tensor_offset(up),
                                                            midbuf,
                                                            ds4_gpu_tensor_offset(mid),
                                                            selectedbuf,
                                                            ds4_gpu_tensor_offset(selected),
                                                            weightsbuf,
                                                            ds4_gpu_tensor_offset(weights),
                                                            gate_smem,
                                                            2,
                                                            false,
                                                            q4_batch_table_queue_residency);
        } else if (use_mm_id) {
            ok = ds4_gpu_encode_mul_mm_id_map(cb,
                                                map_pipeline,
                                                &gate_map_args,
                                                &gate_mm_args,
                                                selectedbuf,
                                                ds4_gpu_tensor_offset(selected));
            if (ok && use_packed_mpp)
                ok = ds4_gpu_encode_moe_packed_rhs(cb, &gate_mm_args,
                                                  xbuf, ds4_gpu_tensor_offset(x), false, packed_limit);
            DS4_METAL_PROFILE_MOE_STAGE("map");
            if (ok && use_mm_id_pair_swiglu) {
                ds4_gpu_core_moe_swiglu_weight_args act_args = {
                    .width = expert_mid_dim,
                    .rows = pair_rows,
                    .gate_row_stride = (uint64_t)expert_mid_dim * sizeof(float),
                    .up_row_stride = (uint64_t)expert_mid_dim * sizeof(float),
                    .mid_row_stride = (uint64_t)expert_mid_dim * sizeof(uint16_t),
                    .weight_stride = sizeof(float),
                    .write_clamped = 0,
                    .clamp_value = clamp,
                };
                ok = ds4_gpu_encode_mul_mm_id_iq2_pair_swiglu_f16(cb,
                                                                   pair_swiglu_mm_pipeline,
                                                                   use_mxfp4_mm_id_pair_swiglu_compact_tile,
                                                                   &gate_mm_args,
                                                                   &act_args,
                                                                   gate_buf,
                                                                   (NSUInteger)gate_inner,
                                                                   up_buf,
                                                                   (NSUInteger)up_inner,
                                                                   xbuf,
                                                                   ds4_gpu_tensor_offset(x),
                                                                   midbuf,
                                                                   ds4_gpu_tensor_offset(mid),
                                                                   weightsbuf,
                                                                   ds4_gpu_tensor_offset(weights));
                DS4_METAL_PROFILE_MOE_STAGE("gate_up_fused");
            } else if (ok) {
                ok = ds4_gpu_encode_mul_mm_id_mapped_tile_resources(cb,
                                                           gate_mm_pipeline,
                                                           &gate_mm_args,
                                                           use_iq2_cached_batch ? stream_gate_addr_buf : gate_buf,
                                                           (NSUInteger)gate_inner,
                                                           use_packed_mpp ? g_moe_packed_rhs_buffer : xbuf,
                                                           use_packed_mpp ? 0 : ds4_gpu_tensor_offset(x),
                                                           gatebuf,
                                                           ds4_gpu_tensor_offset(gate),
                                                           packed_m32n128 ? 16384u : mm_id_mpp_active ? 12288u : 8192u,
                                                           use_iq2_cached_batch ? stream_resources : NULL,
                                                           stream_resource_count, 0, stream_overflow_gate,
                                                           packed_m32n128 ? 32u : 64u);
                DS4_METAL_PROFILE_MOE_STAGE("gate");
            }
            if (ok && !use_mm_id_pair_swiglu) {
                ok = ds4_gpu_encode_mul_mm_id_mapped_tile_resources(cb,
                                                   up_mm_pipeline,
                                                   &gate_mm_args,
                                                   use_iq2_cached_batch ? stream_up_addr_buf : up_buf,
                                                   (NSUInteger)up_inner,
                                                   use_packed_mpp ? g_moe_packed_rhs_buffer : xbuf,
                                                   use_packed_mpp ? 0 : ds4_gpu_tensor_offset(x),
                                                   upbuf,
                                                   ds4_gpu_tensor_offset(up),
                                                   packed_m32n128 ? 16384u : mm_id_mpp_active ? 12288u : 8192u,
                                                   use_iq2_cached_batch ? stream_resources : NULL,
                                                   stream_resource_count, 1, stream_overflow_up,
                                                   packed_m32n128 ? 32u : 64u);
                DS4_METAL_PROFILE_MOE_STAGE("up");
            }
        } else if (use_iq2_cached_batch && use_tiny_pair_swiglu) {
            ds4_gpu_core_moe_swiglu_weight_args act_args = {
                .width = expert_mid_dim, .rows = pair_rows,
                .gate_row_stride = (uint64_t)expert_mid_dim * sizeof(float),
                .up_row_stride = (uint64_t)expert_mid_dim * sizeof(float),
                .mid_row_stride = (uint64_t)expert_mid_dim * sizeof(float),
                .weight_stride = sizeof(float), .clamp_value = clamp,
            };
            ok = ds4_gpu_encode_mul_mv_addr_iq2_pair_swiglu(cb,
                g_moe_mul_mv_addr_iq2_xxs_pair_swiglu_pipeline, &gate_args, &act_args,
                stream_resources, stream_resource_count, stream_gate_addr_buf, stream_up_addr_buf,
                xbuf, ds4_gpu_tensor_offset(x), gatebuf, ds4_gpu_tensor_offset(gate),
                upbuf, ds4_gpu_tensor_offset(up), midbuf, ds4_gpu_tensor_offset(mid),
                selectedbuf, ds4_gpu_tensor_offset(selected), weightsbuf, ds4_gpu_tensor_offset(weights),
                gate_smem, 2, false, stream_overflow_gate, stream_overflow_up);
        } else if (use_iq2_cached_batch) {
            ok = ds4_gpu_encode_mul_mv_addr_iq2(cb,
                g_moe_mul_mv_addr_iq2_xxs_pipeline, &gate_args,
                stream_resources, stream_resource_count, stream_gate_addr_buf,
                xbuf, ds4_gpu_tensor_offset(x), gatebuf, ds4_gpu_tensor_offset(gate),
                selectedbuf, ds4_gpu_tensor_offset(selected), gate_smem, gate_nsg,
                gate_rows_per_group_is_nr0, 0, stream_overflow_gate) &&
                 ds4_gpu_encode_mul_mv_addr_iq2(cb,
                g_moe_mul_mv_addr_iq2_xxs_pipeline, &gate_args,
                stream_resources, stream_resource_count, stream_up_addr_buf,
                xbuf, ds4_gpu_tensor_offset(x), upbuf, ds4_gpu_tensor_offset(up),
                selectedbuf, ds4_gpu_tensor_offset(selected), gate_smem, gate_nsg,
                gate_rows_per_group_is_nr0, 1, stream_overflow_up);
        } else if (use_tiny_pair_swiglu) {
            ds4_gpu_core_moe_swiglu_weight_args act_args = {
                .width = expert_mid_dim,
                .rows = pair_rows,
                .gate_row_stride = (uint64_t)expert_mid_dim * sizeof(float),
                .up_row_stride = (uint64_t)expert_mid_dim * sizeof(float),
                .mid_row_stride = (uint64_t)expert_mid_dim * sizeof(float),
                .weight_stride = sizeof(float),
                .write_clamped = 0,
                .clamp_value = clamp,
            };
            ok = ds4_gpu_encode_mul_mv_id_pair_swiglu(cb,
                                                       tiny_pair_swiglu_pipeline,
                                                       &gate_args,
                                                       &act_args,
                                                       gate_buf,
                                                       (NSUInteger)gate_inner,
                                                       up_buf,
                                                       (NSUInteger)up_inner,
                                                       xbuf,
                                                       ds4_gpu_tensor_offset(x),
                                                       gatebuf,
                                                       ds4_gpu_tensor_offset(gate),
                                                       upbuf,
                                                       ds4_gpu_tensor_offset(up),
                                                       midbuf,
                                                       ds4_gpu_tensor_offset(mid),
                                                       selectedbuf,
                                                       ds4_gpu_tensor_offset(selected),
                                                       weightsbuf,
                                                       ds4_gpu_tensor_offset(weights),
                                                       gate_smem,
                                                       use_tp_mxfp4_static_batch ? 1 : 2,
                                                       false);
        } else if (use_tiny_pair_mv) {
            id<MTLComputePipelineState> pair_pipeline =
                gate_type == DS4_METAL_TENSOR_IQ2_XXS ?
                    g_moe_mul_mv_id_iq2_xxs_pair_pipeline :
                    g_moe_mul_mv_id_q4_k_pair_pipeline;
            ok = ds4_gpu_encode_mul_mv_id_pair(cb,
                                                 pair_pipeline,
                                                 &gate_args,
                                                 gate_buf,
                                                 (NSUInteger)gate_inner,
                                                 up_buf,
                                                 (NSUInteger)up_inner,
                                                 xbuf,
                                                 ds4_gpu_tensor_offset(x),
                                                 gatebuf,
                                                 ds4_gpu_tensor_offset(gate),
                                                 upbuf,
                                                 ds4_gpu_tensor_offset(up),
                                                 selectedbuf,
                                                 ds4_gpu_tensor_offset(selected),
                                                 gate_smem,
                                                 2,
                                                 false);
        } else {
            ok = ds4_gpu_encode_mul_mv_id(cb,
                                                  gate_mv_pipeline,
                                                  &gate_args,
                                                  gate_buf,
                                                  (NSUInteger)gate_inner,
                                                  xbuf,
                                                  ds4_gpu_tensor_offset(x),
                                                  gatebuf,
                                                  ds4_gpu_tensor_offset(gate),
                                                  selectedbuf,
                                                  ds4_gpu_tensor_offset(selected),
                                                  gate_smem,
                                                  gate_nsg,
                                                  gate_rows_per_group_is_nr0) &&
                 ds4_gpu_encode_mul_mv_id(cb,
                                                  gate_mv_pipeline,
                                                  &gate_args,
                                                  up_buf,
                                                  (NSUInteger)up_inner,
                                                  xbuf,
                                                  ds4_gpu_tensor_offset(x),
                                                  upbuf,
                                                  ds4_gpu_tensor_offset(up),
                                                  selectedbuf,
                                                  ds4_gpu_tensor_offset(selected),
                                                  gate_smem,
                                                  gate_nsg,
                                                  gate_rows_per_group_is_nr0);
        }
        DS4_METAL_PROFILE_MOE_STAGE("gate_up");
        const bool use_fused_activation = !g_quality_mode && !use_q4_batch_expert_table;
        const bool use_mid_f16 =
            use_mm_id &&
            use_fused_activation &&
            request_mid_f16;
        if (mid_is_f16) *mid_is_f16 = use_mid_f16;
        if (ok && use_iq2_batch_selected_addr) {
        } else if (ok && use_q4_batch_expert_table) {
        } else if (ok && use_mm_id_pair_swiglu) {
        } else if (ok && use_tiny_pair_swiglu) {
        } else if (ok && use_fused_activation && owned_pairs && use_mid_f16) {
            const ds4_gpu_core_moe_owned_args own = {
                .n_total = (int32_t)n_total_expert,
                .tp_rank = gate_mm_args.tp_rank,
                .tp_world = gate_mm_args.tp_world,
                .tp_own_first = gate_mm_args.tp_own_first,
                .tp_own_count = gate_mm_args.tp_own_count,
            };
            ok = ds4_gpu_encode_moe_swiglu_weight_owned(cb,
                                                          gatebuf,
                                                          ds4_gpu_tensor_offset(gate),
                                                          upbuf,
                                                          ds4_gpu_tensor_offset(up),
                                                          midbuf,
                                                          ds4_gpu_tensor_offset(mid),
                                                          weightsbuf,
                                                          ds4_gpu_tensor_offset(weights),
                                                          selectedbuf,
                                                          ds4_gpu_tensor_offset(selected),
                                                          &own,
                                                          expert_mid_dim,
                                                          pair_rows,
                                                          clamp);
        } else if (ok && use_fused_activation) {
            ok = ds4_gpu_encode_moe_swiglu_weight(cb,
                                                    gatebuf,
                                                    ds4_gpu_tensor_offset(gate),
                                                    upbuf,
                                                    ds4_gpu_tensor_offset(up),
                                                    midbuf,
                                                    ds4_gpu_tensor_offset(mid),
                                                    weightsbuf,
                                                    ds4_gpu_tensor_offset(weights),
                                                    expert_mid_dim,
                                                    pair_rows,
                                                    clamp,
                                                    use_mid_f16);
        } else if (ok && clamp > 1.0e-6f) {
            ok = ds4_gpu_encode_unary_f32_rows(cb,
                                                 g_unary_clamp_pipeline,
                                                 gatebuf,
                                                 ds4_gpu_tensor_offset(gate),
                                                 gatebuf,
                                                 ds4_gpu_tensor_offset(gate),
                                                 expert_mid_dim,
                                                 pair_rows,
                                                 0,
                                                 -FLT_MAX,
                                                 clamp);
            if (ok) {
                ok = ds4_gpu_encode_unary_f32_rows(cb,
                                                     g_unary_silu_pipeline,
                                                     gatebuf,
                                                     ds4_gpu_tensor_offset(gate),
                                                     midbuf,
                                                     ds4_gpu_tensor_offset(mid),
                                                     expert_mid_dim,
                                                     pair_rows,
                                                     1,
                                                     0.0f,
                                                     0.0f);
            }
            if (ok) {
                ok = ds4_gpu_encode_unary_f32_rows(cb,
                                                 g_unary_clamp_pipeline,
                                                 upbuf,
                                                 ds4_gpu_tensor_offset(up),
                                                 upbuf,
                                                 ds4_gpu_tensor_offset(up),
                                                 expert_mid_dim,
                                                 pair_rows,
                                                 0,
                                                 -clamp,
                                                 clamp);
            }
            if (ok) {
                ds4_gpu_bin_args mul_args =
                    ds4_gpu_make_bin_same_rows_args(expert_mid_dim, pair_rows);
                ok = ds4_gpu_encode_bin_f32_rows(cb,
                                                   g_mul_pipeline,
                                                   &mul_args,
                                                   midbuf,
                                                   ds4_gpu_tensor_offset(mid),
                                                   upbuf,
                                                   ds4_gpu_tensor_offset(up),
                                                   midbuf,
                                                   ds4_gpu_tensor_offset(mid));
            }
        } else if (ok) {
            ok = ds4_gpu_encode_swiglu_flat(cb,
                                              gatebuf,
                                              ds4_gpu_tensor_offset(gate),
                                              upbuf,
                                              ds4_gpu_tensor_offset(up),
                                              midbuf,
                                              ds4_gpu_tensor_offset(mid),
                                              (uint32_t)((uint64_t)pair_rows * expert_mid_dim));
        }
        if (ok && !use_fused_activation && !use_q4_batch_expert_table) {
            ds4_gpu_bin_args weight_args =
                ds4_gpu_make_bin_rowwise_scalar_args(expert_mid_dim, pair_rows);
            ok = ds4_gpu_encode_bin_f32_rows(cb,
                                               g_bin_mul_scalar_pipeline,
                                               &weight_args,
                                               midbuf,
                                               ds4_gpu_tensor_offset(mid),
                                               weightsbuf,
                                               ds4_gpu_tensor_offset(weights),
                                               midbuf,
                                               ds4_gpu_tensor_offset(mid));
        }
        DS4_METAL_PROFILE_MOE_STAGE("activation_weight");

        id<MTLBuffer> down_dst = n_expert == 1 ? outbuf : (expertsbuf ? expertsbuf : g_moe_down_scratch_buffer);
        NSUInteger down_dst_off = n_expert == 1 ? ds4_gpu_tensor_offset(out) :
            (expertsbuf ? ds4_gpu_tensor_offset(experts) : 0);
        if (ok) {
            if (use_iq2_batch_selected_addr) {
                ok = ds4_gpu_encode_mul_mv_addr_q2_sum6(
                        cb,
                        g_moe_mul_mv_addr_q2_k_sum6_pipeline,
                        &down_args,
                        stream_resources,
                        stream_resource_count,
                        stream_down_addr_buf,
                        midbuf,
                        ds4_gpu_tensor_offset(mid),
                        outbuf,
                        ds4_gpu_tensor_offset(out),
                        selectedbuf,
                        ds4_gpu_tensor_offset(selected),
                        down_smem,
                        2,
                        stream_overflow_down);
                if (!ok) {
                    fprintf(stderr,
                            "ds4: Metal streaming prefill batch selected addr layer=%u "
                            "failed to encode down path tokens=%u unique=%u\n",
                            layer_index,
                            n_tokens,
                            stream_unique);
                }
            } else if (use_q4_batch_expert_table) {
                ok = ds4_gpu_encode_mul_mv_table_q4_sum6(cb,
                                                         g_moe_mul_mv_table_q4_k_sum6_pipeline,
                                                         &down_args,
                                                         down_table,
                                                         midbuf,
                                                         ds4_gpu_tensor_offset(mid),
                                                         outbuf,
                                                         ds4_gpu_tensor_offset(out),
                                                         selectedbuf,
                                                         ds4_gpu_tensor_offset(selected),
                                                         down_smem,
                                                         2,
                                                         q4_batch_table_queue_residency);
            } else if (direct_down_sum) {
                ok = ds4_gpu_encode_mul_mv_id_sum6(cb,
                                                     down_sum6_pipeline,
                                                     &down_args,
                                                     down_buf,
                                                     (NSUInteger)down_inner,
                                                     midbuf,
                                                     ds4_gpu_tensor_offset(mid),
                                                     outbuf,
                                                     ds4_gpu_tensor_offset(out),
                                                     selectedbuf,
                                                     ds4_gpu_tensor_offset(selected),
                                                     nil,
                                                     0,
                                                     down_smem,
                                                     use_tp_mxfp4_static_batch ? 1 : 2);
            } else if (use_mm_id) {
                if (use_packed_mpp)
                    ok = ds4_gpu_encode_moe_packed_rhs(cb, &down_mm_args,
                                                      midbuf, ds4_gpu_tensor_offset(mid), true, packed_limit);
                if (ok) ok = ds4_gpu_encode_mul_mm_id_mapped_tile_resources(cb,
                                                       down_mm_pipeline,
                                                       &down_mm_args,
                                                       use_iq2_cached_batch ? stream_down_addr_buf : down_buf,
                                                       (NSUInteger)down_inner,
                                                       use_packed_mpp ? g_moe_packed_rhs_buffer : midbuf,
                                                       use_packed_mpp ? 0 : ds4_gpu_tensor_offset(mid),
                                                       down_dst,
                                                       down_dst_off,
                                                       packed_m32n128 ? 16384u : mm_id_mpp_active ? 12288u : 8192u,
                                                       use_iq2_cached_batch ? stream_resources : NULL,
                                                       stream_resource_count, 2, stream_overflow_down,
                                                       packed_m32n128 ? 32u : 64u);
            } else if (use_iq2_cached_batch) {
                ok = ds4_gpu_encode_mul_mv_addr_iq2(cb,
                    g_moe_mul_mv_addr_iq2_xxs_pipeline, &down_args,
                    stream_resources, stream_resource_count, stream_down_addr_buf,
                    midbuf, ds4_gpu_tensor_offset(mid), down_dst, down_dst_off,
                    selectedbuf, ds4_gpu_tensor_offset(selected), down_smem, down_nsg,
                    down_rows_per_group_is_nr0, 2, stream_overflow_down);
            } else {
                ok = ds4_gpu_encode_mul_mv_id(cb,
                                                     down_mv_pipeline,
                                                     &down_args,
                                                     down_buf,
                                                     (NSUInteger)down_inner,
                                                     midbuf,
                                                     ds4_gpu_tensor_offset(mid),
                                                     down_dst,
                                                     down_dst_off,
                                                     selectedbuf,
                                                     ds4_gpu_tensor_offset(selected),
                                                     down_smem,
                                                     down_nsg,
                                                     down_rows_per_group_is_nr0);
            }
        }
        DS4_METAL_PROFILE_MOE_STAGE("down");
        if (ok && owned_pairs && n_expert == 6u && !direct_down_sum) {
            const ds4_gpu_core_moe_owned_args own = {
                .n_total = (int32_t)n_total_expert,
                .tp_rank = down_mm_args.tp_rank,
                .tp_world = down_mm_args.tp_world,
                .tp_own_first = down_mm_args.tp_own_first,
                .tp_own_count = down_mm_args.tp_own_count,
            };
            ok = ds4_gpu_encode_moe_sum6_owned(cb,
                                                 down_dst,
                                                 down_dst_off,
                                                 outbuf,
                                                 ds4_gpu_tensor_offset(out),
                                                 selectedbuf,
                                                 ds4_gpu_tensor_offset(selected),
                                                 &own,
                                                 out_dim,
                                                 n_tokens);
        } else if (ok &&
            n_expert > 1 &&
            !direct_down_sum &&
            !use_q4_batch_expert_table &&
            !use_iq2_batch_selected_addr) {
            ok = ds4_gpu_encode_moe_sum_experts(cb,
                                                       down_dst,
                                                       down_dst_off,
                                                       outbuf,
                                                       ds4_gpu_tensor_offset(out),
                                                       out_dim,
                                                       n_expert,
                                                       n_tokens);
        }
        DS4_METAL_PROFILE_MOE_STAGE("sum");
        if (!ok) {
            fprintf(stderr,
                    "ds4: Metal routed batch MoE failed before submit layer=%u tokens=%u "
                    "gate=%s down=%s path=%s\n",
                    layer_index,
                    n_tokens,
                    ds4_gpu_metal_tensor_type_name(gate_type),
                    ds4_gpu_metal_tensor_type_name(down_type),
                    moe_path);
            return 0;
        }

        if (!ds4_gpu_finish_command_buffer(cb, owned, "routed batch MoE")) {
            if (use_cached_batch) {
                ds4_gpu_stream_expert_cache_clear_layer(layer_index);
            }
            return 0;
        }
        if (use_cached_batch) {
            if (!owned) {
                if (ds4_gpu_end_commands() == 0) {
                    ds4_gpu_stream_expert_cache_clear_layer(layer_index);
                    return 0;
                }
                if (ds4_gpu_begin_commands() == 0) {
                    fprintf(stderr,
                            "ds4: Metal streaming prefill batch selected addr layer=%u "
                            "failed to reopen command batch after execution\n",
                            layer_index);
                    return 0;
                }
            }
        }
        if (q4_batch_table_boundary) {
            if (ds4_gpu_end_commands() == 0 || ds4_gpu_begin_commands() == 0) {
                return 0;
            }
        }
#undef DS4_METAL_PROFILE_MOE_STAGE
    }

    return 1;
}

static const char *ds4_gpu_mul_mm_id_map0_name(uint32_t ne20) {
    switch (ne20) {
        case 1:  return "kernel_mul_mm_id_map0_ne20_1";
        case 2:  return "kernel_mul_mm_id_map0_ne20_2";
        case 4:  return "kernel_mul_mm_id_map0_ne20_4";
        case 5:  return "kernel_mul_mm_id_map0_ne20_5";
        case 6:  return "kernel_mul_mm_id_map0_ne20_6";
        case 8:  return "kernel_mul_mm_id_map0_ne20_8";
        case 10: return "kernel_mul_mm_id_map0_ne20_10";
        case 16: return "kernel_mul_mm_id_map0_ne20_16";
        case 22: return "kernel_mul_mm_id_map0_ne20_22";
        default: return NULL;
    }
}

int ds4_gpu_test_mxfp4_down_half_lut(uint16_t *legacy_bits,
                                     uint16_t *lut_bits) {
    if (!legacy_bits || !lut_bits) return 0;
    if (!g_initialized && !ds4_gpu_init()) return 0;

    @autoreleasepool {
        const NSUInteger count = 4096u;
        const NSUInteger bytes = count * sizeof(uint16_t);
        id<MTLComputePipelineState> pipeline =
            ds4_gpu_get_pipeline("kernel_test_mxfp4_down_half_lut");
        id<MTLBuffer> legacy = [g_device newBufferWithLength:bytes
                                                    options:MTLResourceStorageModeShared];
        id<MTLBuffer> lut = [g_device newBufferWithLength:bytes
                                                 options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cb = ds4_gpu_new_command_buffer();
        if (!pipeline || !legacy || !lut || !cb) {
            fprintf(stderr, "ds4: Metal MXFP4 half-LUT test setup failed\n");
            return 0;
        }

        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBuffer:legacy offset:0 atIndex:0];
        [enc setBuffer:lut offset:0 atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake((count + 255u) / 256u, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];
        [enc endEncoding];
        [cb commit];
        if (!ds4_gpu_wait_command_buffer(cb, "MXFP4 half-LUT raw-bit test")) {
            return 0;
        }
        memcpy(legacy_bits, [legacy contents], bytes);
        memcpy(lut_bits, [lut contents], bytes);
    }
    return 1;
}

static id<MTLComputePipelineState> ds4_gpu_routed_mm_pipeline(uint32_t type) {
    switch (type) {
    case DS4_METAL_TENSOR_Q8_0:
        return ds4_gpu_get_mul_mm_id_pipeline("kernel_mul_mm_id_q8_0_f32", false);
    case DS4_METAL_TENSOR_IQ2_XXS:
        return ds4_gpu_get_mul_mm_id_pipeline("kernel_mul_mm_id_iq2_xxs_f32", false);
    case DS4_METAL_TENSOR_Q2_K:
        return ds4_gpu_get_mul_mm_id_pipeline("kernel_mul_mm_id_q2_K_f32", false);
    case DS4_METAL_TENSOR_Q4_K:
        return ds4_gpu_get_mul_mm_id_pipeline("kernel_mul_mm_id_q4_K_f32", false);
    case DS4_METAL_TENSOR_Q5_K:
        return ds4_gpu_get_mul_mm_id_pipeline("kernel_mul_mm_id_q5_K_f32", false);
    case DS4_METAL_TENSOR_Q6_K:
        return ds4_gpu_get_mul_mm_id_pipeline("kernel_mul_mm_id_q6_K_f32", false);
    case DS4_METAL_TENSOR_MXFP4:
        return ds4_gpu_get_mul_mm_id_pipeline("kernel_mul_mm_id_mxfp4_f32", false);
    default:
        return nil;
    }
}

static id<MTLComputePipelineState> ds4_gpu_routed_mm_addr_pipeline(uint32_t type) {
    switch (type) {
    case DS4_METAL_TENSOR_Q2_K:
        return ds4_gpu_get_mul_mm_id_pipeline("kernel_mul_mm_id_addr_q2_K_f32", false);
    case DS4_METAL_TENSOR_Q4_K:
        return ds4_gpu_get_mul_mm_id_pipeline("kernel_mul_mm_id_addr_q4_K_f32", false);
    case DS4_METAL_TENSOR_MXFP4:
        return ds4_gpu_get_mul_mm_id_pipeline("kernel_mul_mm_id_addr_mxfp4_f32", false);
    default:
        return nil;
    }
}

static id<MTLComputePipelineState> ds4_gpu_routed_mm_f16_rhs_pipeline(uint32_t type) {
    switch (type) {
    case DS4_METAL_TENSOR_Q8_0:
        return ds4_gpu_get_mul_mm_id_pipeline("kernel_mul_mm_id_q8_0_f16", false);
    case DS4_METAL_TENSOR_IQ2_XXS:
        return ds4_gpu_get_mul_mm_id_pipeline("kernel_mul_mm_id_iq2_xxs_f16", false);
    case DS4_METAL_TENSOR_Q2_K:
        return ds4_gpu_get_mul_mm_id_pipeline("kernel_mul_mm_id_q2_K_f16", false);
    case DS4_METAL_TENSOR_Q4_K:
        return ds4_gpu_get_mul_mm_id_pipeline("kernel_mul_mm_id_q4_K_f16", false);
    case DS4_METAL_TENSOR_Q5_K:
        return ds4_gpu_get_mul_mm_id_pipeline("kernel_mul_mm_id_q5_K_f16", false);
    case DS4_METAL_TENSOR_Q6_K:
        return ds4_gpu_get_mul_mm_id_pipeline("kernel_mul_mm_id_q6_K_f16", false);
    case DS4_METAL_TENSOR_MXFP4:
        return ds4_gpu_get_mul_mm_id_pipeline("kernel_mul_mm_id_mxfp4_f16", false);
    default:
        return nil;
    }
}

static id<MTLComputePipelineState> ds4_gpu_routed_mm_addr_f16_rhs_pipeline(uint32_t type) {
    switch (type) {
    case DS4_METAL_TENSOR_Q2_K:
        return ds4_gpu_get_mul_mm_id_pipeline("kernel_mul_mm_id_addr_q2_K_f16", false);
    case DS4_METAL_TENSOR_Q4_K:
        return ds4_gpu_get_mul_mm_id_pipeline("kernel_mul_mm_id_addr_q4_K_f16", false);
    case DS4_METAL_TENSOR_MXFP4:
        return ds4_gpu_get_mul_mm_id_pipeline("kernel_mul_mm_id_addr_mxfp4_f16", false);
    default:
        return nil;
    }
}

typedef struct {
    uint32_t n_tokens, n_slots, n_out, in_dim, out_rows, weight_type, row_bytes, list_cap;
    uint64_t expert_bytes;
    uint32_t n_expert, tiles_per_launch, tail_base, expert_major;
    uint32_t expert_first, pad;
    float clamp_scale;
} core_moe_mm_args;

enum {
    DS4_CORE_MOE_K_MOE_REDUCE,
    DS4_CORE_MOE_K_MOE_BUILD_LISTS,
    DS4_CORE_MOE_K_MOE_LIST_BLOCK_COUNTS,
    DS4_CORE_MOE_K_MOE_LIST_OFFSETS,
    DS4_CORE_MOE_K_MOE_LIST_SCATTER,
    DS4_CORE_MOE_K_MOE_MM_MID,
    DS4_CORE_MOE_K_MOE_MM_MID_NT1,
    DS4_CORE_MOE_K_MOE_MM_MID_NT2,
    DS4_CORE_MOE_K_MOE_MM_DOWN,
    DS4_CORE_MOE_K_MOE_MM_DOWN_NT1,
    DS4_CORE_MOE_K_MOE_MM_DOWN_NT2,
    DS4_CORE_MOE_K_MOE_MM_DOWN_NT8,
    DS4_CORE_MOE_K_MOE_MM_MID_NT8,
    DS4_CORE_MOE_K_MOE_MM_MID_NAX,
    DS4_CORE_MOE_K_MOE_MM_DOWN_NAX,
    DS4_CORE_MOE_K_MOE_MM_MID_NAX64,
    DS4_CORE_MOE_K_MOE_MM_DOWN_NAX64,
    DS4_CORE_MOE_K_MOE_MM_MID_NAXF,
    DS4_CORE_MOE_K_MOE_MM_DOWN_NAXF,
    DS4_CORE_MOE_K_MOE_MM_MID_NAXF64,
    DS4_CORE_MOE_K_MOE_MM_DOWN_NAXF64,
    DS4_CORE_MOE_K_MOE_MM_MID_NAXC,
    DS4_CORE_MOE_K_MOE_MM_DOWN_NAXC,
    DS4_CORE_MOE_K_MOE_MM_MID_NAXC64,
    DS4_CORE_MOE_K_MOE_MM_DOWN_NAXC64,
    DS4_CORE_MOE_K_ROWS_F32_TO_F16,
    DS4_CORE_MOE_K_TP_OWNER_MASK,
    DS4_CORE_MOE_K_MOE_GATHER_SORTED,
    DS4_CORE_MOE_K_MOE_MM_MID_NAXSG,
    DS4_CORE_MOE_K_MOE_MM_DOWN_NAXSG,
    DS4_CORE_MOE_K_MOE_MM_MID_NAXSG_Q4KV,
    DS4_CORE_MOE_K_MOE_MM_DOWN_NAXSG_Q4KV,
    DS4_CORE_MOE_K_MOE_MM_DOWN_NAXSG_DB,
    DS4_CORE_MOE_K_MOE_MM_DOWN_NAXSG_DB_MXFP4,
    DS4_CORE_MOE_K_MOE_MM_DOWN_NAXSG_DB_IQ2,
    DS4_CORE_MOE_K_MOE_MM_DOWN_NAXSG_DB_Q2K,
    DS4_CORE_MOE_K_MOE_MM_MID_NAXSG_PAIR,
    DS4_CORE_MOE_K_MOE_MM_MID_NAXSG_PAIR_ALL,
    DS4_CORE_MOE_K_MOE_MM_MID_NAXSG_PAIR_ALL_IQ2,
    DS4_CORE_MOE_K_MOE_MM_MID_NAXSG_PAIR_ALL_Q2K,
    DS4_CORE_MOE_K_MOE_REDUCE_SBF16,
    DS4_CORE_MOE_K_MV_MID,
    DS4_CORE_MOE_K_MV_MID_Q4K,
    DS4_CORE_MOE_K_MV_MID_Q4K_NR1,
    DS4_CORE_MOE_K_MV_DOWN,
    DS4_CORE_MOE_K_MV_DOWN_MXFP4_PF,
    DS4_CORE_MOE_K_MV_MID_Q4K_GROUPED,
    DS4_CORE_MOE_K_MV_DOWN_MXFP4_GROUPED,
    DS4_CORE_MOE_K_MV_MID_Q4K_DIRECT,
    DS4_CORE_MOE_K_MV_DOWN_MXFP4_DIRECT,
    DS4_CORE_MOE_K_MV_MID_ADDR,
    DS4_CORE_MOE_K_MV_DOWN_ADDR,
    DS4_CORE_MOE_K_MV_MID_IQ2XXS,
    DS4_CORE_MOE_K_MV_DOWN_IQ2XXS,
    DS4_CORE_MOE_K_MV_MID_IQ2XXS_NR2,
    DS4_CORE_MOE_K_MV_DOWN_IQ2XXS_NR2,
    DS4_CORE_MOE_K_MV_MID_IQ2XXS_NR4,
    DS4_CORE_MOE_K_MV_DOWN_IQ2XXS_NR4,
    DS4_CORE_MOE_K_MV_DOWN_MXFP4_PF_REDUCE,
    DS4_CORE_MOE_K_MV_DOWN_MXFP4_PF_REDUCE_SH,
    DS4_CORE_MOE_K_MV_MID_Q4K_DIRECT_ROWS,
    DS4_CORE_MOE_K_MV_MID_Q4K_DIRECT_ROWS_NR2,
    DS4_CORE_MOE_K_MV_WALK_MID_Q4K,
    DS4_CORE_MOE_K_MV_WALK_MID_Q4K_NR1,
    DS4_CORE_MOE_K_MV_WALK_MID_Q4K_WORDS,
    DS4_CORE_MOE_K_MV_WALK_MID_Q4K_WORDS_NR2,
    DS4_CORE_MOE_K_MV_WALK_DOWN_MXFP4,
    DS4_CORE_MOE_K_WALK_REDUCE,
    DS4_CORE_MOE_K_ACTIVE_TILES,
    DS4_CORE_MOE_K_MV_MID_Q4K_TILED,
    DS4_CORE_MOE_K_MV_MID_Q4K_TILED_NR1,
    DS4_CORE_MOE_K_MV_MID_MXFP4_TILED,
    DS4_CORE_MOE_K_MV_MID_MXFP4_TILED_NR1,
    DS4_CORE_MOE_K_MV_MID_MXFP4_TILED_W4,
    DS4_CORE_MOE_K_MV_MID_MXFP4_TILED_W4_NR1,
    DS4_CORE_MOE_K_MV_DOWN_Q4K_TILED,
    DS4_CORE_MOE_K_MV_DOWN_Q6K_TILED,
    DS4_CORE_MOE_K_MV_DOWN_MXFP4_TILED,
    DS4_CORE_MOE_K_MV_DOWN_MXFP4_TILED_W4,
    DS4_CORE_MOE_K_MV_MID_IQ2XXS_TILED,
    DS4_CORE_MOE_K_MV_MID_IQ2XXS_TILED_NR2,
    DS4_CORE_MOE_K_MV_MID_IQ2XXS_TILED_NR4,
    DS4_CORE_MOE_K_MV_MID_IQ2XXS_WEIGHTED_TILED,
    DS4_CORE_MOE_K_MV_MID_IQ2XXS_WEIGHTED_TILED_NR2,
    DS4_CORE_MOE_K_MV_MID_IQ2XXS_WEIGHTED_TILED_NR4,
    DS4_CORE_MOE_K_MV_DOWN_IQ2XXS_TILED,
    DS4_CORE_MOE_K_MV_DOWN_IQ2XXS_TILED_NR2,
    DS4_CORE_MOE_K_MV_DOWN_IQ2XXS_TILED_NR4,
    DS4_CORE_MOE_K_MV_DOWN_Q2K_TILED,
    DS4_CORE_MOE_K_MV_DOWN_Q2K_EXACT_TILED,
    DS4_CORE_MOE_K_MV_SHARED_MID,
    DS4_CORE_MOE_K_MV_SHARED_DOWN,
    DS4_CORE_MOE_K_MV_SHARED_MID_Q8_0_T1,
    DS4_CORE_MOE_K_MV_SHARED_MID_Q8_0_T2,
    DS4_CORE_MOE_K_MV_SHARED_MID_Q8_0_T4,
    DS4_CORE_MOE_K_MV_SHARED_MID_Q8_0_T8,
    DS4_CORE_MOE_K_MV_SHARED_MID_Q8_0_T16,
    DS4_CORE_MOE_K_MV_SHARED_DOWN_Q8_0_T1,
    DS4_CORE_MOE_K_MV_SHARED_DOWN_Q8_0_T2,
    DS4_CORE_MOE_K_MV_SHARED_DOWN_Q8_0_T4,
    DS4_CORE_MOE_K_MV_SHARED_DOWN_Q8_0_T8,
    DS4_CORE_MOE_K_MV_SHARED_DOWN_Q8_0_T16,
    DS4_CORE_MOE_K_MOE_GATHER_SORTED_BF16,
    DS4_CORE_MOE_K_MOE_MM_UP_RELU2_NAXSG_DB_BF16_IQ2,
    DS4_CORE_MOE_K_MOE_MM_UP_RELU2_NAXSG_DB_BF16_Q2K,
    DS4_CORE_MOE_K_MOE_MM_UP_RELU2_NAXSG_DB_BF16_MXFP4,
    DS4_CORE_MOE_K_MOE_MM_DOWN_NAXSG_DB_BF16_IQ2,
    DS4_CORE_MOE_K_MOE_MM_DOWN_NAXSG_DB_BF16_Q2K,
    DS4_CORE_MOE_K_MOE_MM_DOWN_NAXSG_DB_BF16_MXFP4,
    DS4_CORE_MOE_K_QUANT_MM_BF16_IQ2,
    DS4_CORE_MOE_K_QUANT_MM_BF16_Q2K,
    DS4_CORE_MOE_K_QUANT_MM_BF16_MXFP4,
    DS4_CORE_MOE_K_MOE_MM_UP_RELU2_M3_BF16_IQ2,
    DS4_CORE_MOE_K_MOE_MM_UP_RELU2_M3_BF16_Q2K,
    DS4_CORE_MOE_K_MOE_MM_UP_RELU2_M3_BF16_MXFP4,
    DS4_CORE_MOE_K_MOE_MM_DOWN_M3_BF16_IQ2,
    DS4_CORE_MOE_K_MOE_MM_DOWN_M3_BF16_Q2K,
    DS4_CORE_MOE_K_MOE_MM_DOWN_M3_BF16_MXFP4,
    DS4_CORE_MOE_K_MOE_MM_UP_RELU2_M3_BF16_BM64_IQ2,
    DS4_CORE_MOE_K_MOE_MM_UP_RELU2_M3_BF16_BM64_Q2K,
    DS4_CORE_MOE_K_MOE_MM_UP_RELU2_M3_BF16_BM64_MXFP4,
    DS4_CORE_MOE_K_MOE_MM_DOWN_M3_BF16_BM64_IQ2,
    DS4_CORE_MOE_K_MOE_MM_DOWN_M3_BF16_BM64_Q2K,
    DS4_CORE_MOE_K_MOE_MM_DOWN_M3_BF16_BM64_MXFP4,
    DS4_CORE_MOE_K_QUANT_MM_BF16_M3_IQ2,
    DS4_CORE_MOE_K_QUANT_MM_BF16_M3_Q2K,
    DS4_CORE_MOE_K_QUANT_MM_BF16_M3_MXFP4,
    DS4_CORE_MOE_K_QUANT_MM_BF16_BM16_IQ2,
    DS4_CORE_MOE_K_QUANT_MM_BF16_BM16_Q2K,
    DS4_CORE_MOE_K_QUANT_MM_BF16_BM16_MXFP4,
    DS4_CORE_MOE_K_MOE_NAX16_TILES,
    DS4_CORE_MOE_K_MOE_NAX16_GATHER_H16,
    DS4_CORE_MOE_K_MOE_NAX16_GATHER_F16,
    DS4_CORE_MOE_K_MOE_NAX16_GATHER_BF16,
    DS4_CORE_MOE_K_MOE_MM_MID_NAX16_Q4K,
    DS4_CORE_MOE_K_MOE_MM_MID_NAX16_MXFP4,
    DS4_CORE_MOE_K_MOE_MM_MID_NAX16_IQ2,
    DS4_CORE_MOE_K_MOE_MM_MID_NAX16_Q2K,
    DS4_CORE_MOE_K_MOE_MM_MID_NAX16_Q8_0,
    DS4_CORE_MOE_K_MOE_MM_MID_NAX16_ALL_Q4K,
    DS4_CORE_MOE_K_MOE_MM_MID_NAX16_ALL_MXFP4,
    DS4_CORE_MOE_K_MOE_MM_MID_NAX16_ALL_IQ2,
    DS4_CORE_MOE_K_MOE_MM_MID_NAX16_ALL_Q2K,
    DS4_CORE_MOE_K_MOE_MM_MID_NAX16_ALL_Q8_0,
    DS4_CORE_MOE_K_MOE_MM_UP_RELU2_NAX16_BF16_IQ2,
    DS4_CORE_MOE_K_MOE_MM_UP_RELU2_NAX16_BF16_Q2K,
    DS4_CORE_MOE_K_MOE_MM_UP_RELU2_NAX16_BF16_MXFP4,
    DS4_CORE_MOE_K_MOE_MM_DOWN_NAX16_Q4K,
    DS4_CORE_MOE_K_MOE_MM_DOWN_NAX16_MXFP4,
    DS4_CORE_MOE_K_MOE_MM_DOWN_NAX16_IQ2,
    DS4_CORE_MOE_K_MOE_MM_DOWN_NAX16_Q2K,
    DS4_CORE_MOE_K_MOE_MM_DOWN_NAX16_Q8_0,
    DS4_CORE_MOE_K_MOE_MM_DOWN_NAX16_BF16_IQ2,
    DS4_CORE_MOE_K_MOE_MM_DOWN_NAX16_BF16_Q2K,
    DS4_CORE_MOE_K_MOE_MM_DOWN_NAX16_BF16_MXFP4,
    DS4_CORE_MOE_K_MV_MID_RELU2_ADDR,
    DS4_CORE_MOE_K_MV_MID_RELU2,
    DS4_CORE_MOE_K_MV_MID_Q4K_TILED_W4,
    DS4_CORE_MOE_K_MV_MID_Q4K_TILED_W4_NR1,
    DS4_CORE_MOE_K_MV_DOWN_Q4K_TILED_W4,
    DS4_CORE_MOE_K_MV_MID_RELU2_MXFP4_TILED,
    DS4_CORE_MOE_K_MV_MID_RELU2_MXFP4_TILED_NR1,
    DS4_CORE_MOE_K_MV_MID_RELU2_MXFP4_TILED_W4,
    DS4_CORE_MOE_K_MV_MID_RELU2_MXFP4_TILED_W4_NR1,
    DS4_CORE_MOE_K_MOE_REDUCE_PBF16,
    DS4_CORE_MOE_K_MOE_REDUCE_PBF16_SBF16,
    DS4_CORE_MOE_K_COUNT,
};

static const char *const core_moe_kernel_names[DS4_CORE_MOE_K_COUNT] = {
    "kernel_core_moe_reduce",
    "kernel_core_moe_build_lists",
    "kernel_core_moe_list_block_counts",
    "kernel_core_moe_list_offsets",
    "kernel_core_moe_list_scatter",
    "kernel_core_moe_mm_mid",
    "kernel_core_moe_mm_mid_nt1",
    "kernel_core_moe_mm_mid_nt2",
    "kernel_core_moe_mm_down",
    "kernel_core_moe_mm_down_nt1",
    "kernel_core_moe_mm_down_nt2",
    "kernel_core_moe_mm_down_nt8",
    "kernel_core_moe_mm_mid_nt8",
    "kernel_core_moe_mm_mid_nax",
    "kernel_core_moe_mm_down_nax",
    "kernel_core_moe_mm_mid_nax64",
    "kernel_core_moe_mm_down_nax64",
    "kernel_core_moe_mm_mid_naxf",
    "kernel_core_moe_mm_down_naxf",
    "kernel_core_moe_mm_mid_naxf64",
    "kernel_core_moe_mm_down_naxf64",
    "kernel_core_moe_mm_mid_naxc",
    "kernel_core_moe_mm_down_naxc",
    "kernel_core_moe_mm_mid_naxc64",
    "kernel_core_moe_mm_down_naxc64",
    "kernel_core_moe_rows_f32_to_f16",
    "kernel_core_moe_tp_owner_mask",
    "kernel_core_moe_gather_sorted",
    "kernel_core_moe_mm_mid_naxsg",
    "kernel_core_moe_mm_down_naxsg",
    "kernel_core_moe_mm_mid_naxsg_q4kv",
    "kernel_core_moe_mm_down_naxsg_q4kv",
    "kernel_core_moe_mm_down_naxsg_db",
    "kernel_core_moe_mm_down_naxsg_db_mxfp4",
    "kernel_core_moe_mm_down_naxsg_db_iq2",
    "kernel_core_moe_mm_down_naxsg_db_q2k",
    "kernel_core_moe_mm_mid_naxsg_pair",
    "kernel_core_moe_mm_mid_naxsg_pair_all",
    "kernel_core_moe_mm_mid_naxsg_pair_all_iq2",
    "kernel_core_moe_mm_mid_naxsg_pair_all_q2k",
    "kernel_core_moe_reduce_sbf16",
    "kernel_core_moe_mv_mid",
    "kernel_core_moe_mv_mid_q4k",
    "kernel_core_moe_mv_mid_q4k_nr1",
    "kernel_core_moe_mv_down",
    "kernel_core_moe_mv_down_mxfp4_pf",
    "kernel_core_moe_mv_mid_q4k_grouped",
    "kernel_core_moe_mv_down_mxfp4_grouped",
    "kernel_core_moe_mv_mid_q4k_direct",
    "kernel_core_moe_mv_down_mxfp4_direct",
    "kernel_core_moe_mv_mid_addr",
    "kernel_core_moe_mv_down_addr",
    "kernel_core_moe_mv_mid_iq2xxs",
    "kernel_core_moe_mv_down_iq2xxs",
    "kernel_core_moe_mv_mid_iq2xxs_nr2",
    "kernel_core_moe_mv_down_iq2xxs_nr2",
    "kernel_core_moe_mv_mid_iq2xxs_nr4",
    "kernel_core_moe_mv_down_iq2xxs_nr4",
    "kernel_core_moe_mv_down_mxfp4_pf_reduce",
    "kernel_core_moe_mv_down_mxfp4_pf_reduce_sh",
    "kernel_core_moe_mv_mid_q4k_direct_rows",
    "kernel_core_moe_mv_mid_q4k_direct_rows_nr2",
    "kernel_core_moe_mv_walk_mid_q4k",
    "kernel_core_moe_mv_walk_mid_q4k_nr1",
    "kernel_core_moe_mv_walk_mid_q4k_words",
    "kernel_core_moe_mv_walk_mid_q4k_words_nr2",
    "kernel_core_moe_mv_walk_down_mxfp4",
    "kernel_core_moe_walk_reduce",
    "kernel_core_moe_active_tiles",
    "kernel_core_moe_mv_mid_q4k_tiled",
    "kernel_core_moe_mv_mid_q4k_tiled_nr1",
    "kernel_core_moe_mv_mid_mxfp4_tiled",
    "kernel_core_moe_mv_mid_mxfp4_tiled_nr1",
    "kernel_core_moe_mv_mid_mxfp4_tiled_w4",
    "kernel_core_moe_mv_mid_mxfp4_tiled_w4_nr1",
    "kernel_core_moe_mv_down_q4k_tiled",
    "kernel_core_moe_mv_down_q6k_tiled",
    "kernel_core_moe_mv_down_mxfp4_tiled",
    "kernel_core_moe_mv_down_mxfp4_tiled_w4",
    "kernel_core_moe_mv_mid_iq2xxs_tiled",
    "kernel_core_moe_mv_mid_iq2xxs_tiled_nr2",
    "kernel_core_moe_mv_mid_iq2xxs_tiled_nr4",
    "kernel_core_moe_mv_mid_iq2xxs_weighted_tiled",
    "kernel_core_moe_mv_mid_iq2xxs_weighted_tiled_nr2",
    "kernel_core_moe_mv_mid_iq2xxs_weighted_tiled_nr4",
    "kernel_core_moe_mv_down_iq2xxs_tiled",
    "kernel_core_moe_mv_down_iq2xxs_tiled_nr2",
    "kernel_core_moe_mv_down_iq2xxs_tiled_nr4",
    "kernel_core_moe_mv_down_q2k_tiled",
    "kernel_core_moe_mv_down_q2k_exact_tiled",
    "kernel_core_moe_mv_shared_mid",
    "kernel_core_moe_mv_shared_down",
    "kernel_core_moe_mv_shared_mid_q8_0_t1",
    "kernel_core_moe_mv_shared_mid_q8_0_t2",
    "kernel_core_moe_mv_shared_mid_q8_0_t4",
    "kernel_core_moe_mv_shared_mid_q8_0_t8",
    "kernel_core_moe_mv_shared_mid_q8_0_t16",
    "kernel_core_moe_mv_shared_down_q8_0_t1",
    "kernel_core_moe_mv_shared_down_q8_0_t2",
    "kernel_core_moe_mv_shared_down_q8_0_t4",
    "kernel_core_moe_mv_shared_down_q8_0_t8",
    "kernel_core_moe_mv_shared_down_q8_0_t16",
    "kernel_core_moe_gather_sorted_bf16",
    "kernel_core_moe_mm_up_relu2_naxsg_db_bf16_iq2",
    "kernel_core_moe_mm_up_relu2_naxsg_db_bf16_q2k",
    "kernel_core_moe_mm_up_relu2_naxsg_db_bf16_mxfp4",
    "kernel_core_moe_mm_down_naxsg_db_bf16_iq2",
    "kernel_core_moe_mm_down_naxsg_db_bf16_q2k",
    "kernel_core_moe_mm_down_naxsg_db_bf16_mxfp4",
    "kernel_core_quant_mm_bf16_iq2",
    "kernel_core_quant_mm_bf16_q2k",
    "kernel_core_quant_mm_bf16_mxfp4",
    "kernel_core_moe_mm_up_relu2_m3_bf16_iq2",
    "kernel_core_moe_mm_up_relu2_m3_bf16_q2k",
    "kernel_core_moe_mm_up_relu2_m3_bf16_mxfp4",
    "kernel_core_moe_mm_down_m3_bf16_iq2",
    "kernel_core_moe_mm_down_m3_bf16_q2k",
    "kernel_core_moe_mm_down_m3_bf16_mxfp4",
    "kernel_core_moe_mm_up_relu2_m3_bf16_bm64_iq2",
    "kernel_core_moe_mm_up_relu2_m3_bf16_bm64_q2k",
    "kernel_core_moe_mm_up_relu2_m3_bf16_bm64_mxfp4",
    "kernel_core_moe_mm_down_m3_bf16_bm64_iq2",
    "kernel_core_moe_mm_down_m3_bf16_bm64_q2k",
    "kernel_core_moe_mm_down_m3_bf16_bm64_mxfp4",
    "kernel_core_quant_mm_bf16_m3_iq2",
    "kernel_core_quant_mm_bf16_m3_q2k",
    "kernel_core_quant_mm_bf16_m3_mxfp4",
    "kernel_core_quant_mm_bf16_bm16_iq2",
    "kernel_core_quant_mm_bf16_bm16_q2k",
    "kernel_core_quant_mm_bf16_bm16_mxfp4",
    "kernel_core_moe_nax16_tiles",
    "kernel_core_moe_nax16_gather_h16",
    "kernel_core_moe_nax16_gather_f16",
    "kernel_core_moe_nax16_gather_bf16",
    "kernel_core_moe_mm_mid_nax16_q4k",
    "kernel_core_moe_mm_mid_nax16_mxfp4",
    "kernel_core_moe_mm_mid_nax16_iq2",
    "kernel_core_moe_mm_mid_nax16_q2k",
    "kernel_core_moe_mm_mid_nax16_q8_0",
    "kernel_core_moe_mm_mid_nax16_all_q4k",
    "kernel_core_moe_mm_mid_nax16_all_mxfp4",
    "kernel_core_moe_mm_mid_nax16_all_iq2",
    "kernel_core_moe_mm_mid_nax16_all_q2k",
    "kernel_core_moe_mm_mid_nax16_all_q8_0",
    "kernel_core_moe_mm_up_relu2_nax16_bf16_iq2",
    "kernel_core_moe_mm_up_relu2_nax16_bf16_q2k",
    "kernel_core_moe_mm_up_relu2_nax16_bf16_mxfp4",
    "kernel_core_moe_mm_down_nax16_q4k",
    "kernel_core_moe_mm_down_nax16_mxfp4",
    "kernel_core_moe_mm_down_nax16_iq2",
    "kernel_core_moe_mm_down_nax16_q2k",
    "kernel_core_moe_mm_down_nax16_q8_0",
    "kernel_core_moe_mm_down_nax16_bf16_iq2",
    "kernel_core_moe_mm_down_nax16_bf16_q2k",
    "kernel_core_moe_mm_down_nax16_bf16_mxfp4",
    "kernel_core_moe_mv_mid_relu2_addr",
    "kernel_core_moe_mv_mid_relu2",
    "kernel_core_moe_mv_mid_q4k_tiled_w4",
    "kernel_core_moe_mv_mid_q4k_tiled_w4_nr1",
    "kernel_core_moe_mv_down_q4k_tiled_w4",
    "kernel_core_moe_mv_mid_relu2_mxfp4_tiled",
    "kernel_core_moe_mv_mid_relu2_mxfp4_tiled_nr1",
    "kernel_core_moe_mv_mid_relu2_mxfp4_tiled_w4",
    "kernel_core_moe_mv_mid_relu2_mxfp4_tiled_w4_nr1",
    "kernel_core_moe_reduce_pbf16",
    "kernel_core_moe_reduce_pbf16_sbf16",
};
static id<MTLComputePipelineState> g_core_moe_pipelines[DS4_CORE_MOE_K_COUNT];

typedef struct {
    uint32_t n_tokens, n_slots, in_dim, out_rows, weight_type, row_bytes;
    uint64_t expert_bytes;
    uint32_t has_shared, shared_type, shared_row_bytes, n_total_expert;
    uint32_t list_cap, expert_first, shared_rows, row_groups;
    float    swiglu_clamp;
    uint32_t pad0;
} core_moe_mv_args;

typedef struct {
    uint32_t n_tokens, n_slots, n_total_expert, own_first, own_count;
    uint32_t mid_row_groups, down_row_groups, tile_w;
} core_moe_tiles_args;

static uint32_t core_moe_shared_rows(bool has_shared, uint32_t n_tokens) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("DS4_QWEN4_MOE_SHARED_ROWS"); on = !(e && strcmp(e, "0") == 0); }
    return on && has_shared && n_tokens >= 2u && n_tokens <= 8u ? 1u : 0u;
}

int ds4_gpu_core_moe_routed_rows_disabled(void) {
    static int off = -1;
    if (off < 0) {
        const char *e = getenv("DS4_METAL_DISABLE_QWEN4_ROUTED_ROWS");
        off = e && e[0] && strcmp(e, "0") != 0;
        if (off) {
            fprintf(stderr, "ds4: the routed experts of 2 to 8 rows (Q4_K gate/up, MXFP4 down with prefetch) take "
                            "the grid a row after another and gate/up at their row count's geometry again; one-row "
                            "decode is unchanged (DS4_METAL_DISABLE_QWEN4_ROUTED_ROWS=1)\n");
        }
    }
    return off;
}

static bool core_moe_routed_rows(uint32_t n_tokens) {
    return n_tokens >= 2u && n_tokens <= 8u && !ds4_gpu_core_moe_routed_rows_disabled() &&
           (g_test_flags & DS4_GPU_TEST_ROUTED_ROWS_OFF) == 0u;
}

static bool core_moe_walk(void) {
    return (g_test_flags & DS4_GPU_TEST_MOE_WALK) != 0u;
}

static MTLSize core_moe_mv_grid(core_moe_mv_args *a, bool rows, uint32_t row_groups, uint32_t n_out) {
    a->row_groups = rows ? row_groups : 0u;
    return rows ? MTLSizeMake(a->n_tokens, (NSUInteger)row_groups * n_out, 1) : MTLSizeMake(row_groups, n_out, a->n_tokens);
}

static bool core_moe_mv_specialize(uint32_t type) {
    const int override = ds4_gpu_env_bool("DS4_QWEN4_MOE_MV_SPECIALIZE");
    return override >= 0 ? override != 0 :
        ((type == 16u || type == 10u || type == 39u) && ds4_gpu_device_name_contains("M3 Ultra")) ||
        ((type == 39u || type == 16u) && ds4_gpu_device_is_m5_apple_silicon());
}

static bool core_moe_iq2_tg(uint32_t type) {
    if (type != 16u) return false;
    const int override = ds4_gpu_env_bool("DS4_CORE_MOE_IQ2_TG");
    return override >= 0 ? override > 0 : ds4_gpu_device_is_m5_apple_silicon();
}

static uint32_t core_moe_iq2_nr(const char *env, uint32_t fallback) {
    const uint64_t nr = ds4_gpu_env_u64(env, fallback, 1u, 4u);
    return nr == 1u || nr == 2u || nr == 4u ? (uint32_t)nr : fallback;
}

static uint32_t core_moe_mv_rows_for(uint32_t type) {
    const uint32_t fallback = type == 39u && ds4_gpu_device_is_m5_apple_silicon() ? 2u : 1u;
    return (uint32_t)ds4_gpu_env_u64("DS4_QWEN4_MOE_MV_NR", fallback, 1u, 4u);
}

static uint32_t core_moe_mv_rows(void) {
    return core_moe_mv_rows_for(0u);
}

static uint32_t core_moe_mv_groups(uint32_t type) {
    const uint32_t default_nsg =
        ((type == 10u || type == 39u) && ds4_gpu_device_name_contains("M3 Ultra")) ? 16u :
        (type == 39u && ds4_gpu_device_is_m5_apple_silicon()) ? 2u : 8u;
    return (uint32_t)ds4_gpu_env_u64("DS4_QWEN4_MOE_MV_NSG", default_nsg, 1u, 16u);
}

typedef struct {
    core_moe_mv_args mv;
    uint32_t n_hc, rows;
} core_moe_mv_reduce_args;

static uint32_t core_moe_mv_reduce_rows(uint32_t n_tokens) {
    const uint32_t fallback = n_tokens == 1u && getenv("DS4_QWEN4_MOE_MV_NR") ? core_moe_mv_rows()
                              : n_tokens >= 4u ? 4u : 2u;
    return (uint32_t)ds4_gpu_env_u64("DS4_QWEN4_DOWN_REDUCE_NR", fallback, 1u, 4u);
}

static id<MTLComputePipelineState> core_moe_mv_pipeline(int kernel, const core_moe_mv_args *a, uint32_t rows) {
    const bool specialize = core_moe_mv_specialize(a->weight_type);
    const uint32_t values[] = {a->weight_type, a->shared_type, specialize ? a->in_dim : 0u, specialize ? rows : 0u};
    NSString *key = [NSString stringWithFormat:@"%s_type=%u_shared=%u_dim=%u_rows=%u",
                     core_moe_kernel_names[kernel], values[0], values[1], values[2], values[3]];
    id<MTLComputePipelineState> pipeline = [g_pipeline_cache objectForKey:key];
    if (pipeline) return pipeline;
    MTLFunctionConstantValues *constants = [[MTLFunctionConstantValues alloc] init];
    for (uint32_t i = 0; specialize && i < 4u; i++)
        [constants setConstantValue:&values[i] type:MTLDataTypeUInt atIndex:901u+i];
    NSError *error = nil;
    id<MTLFunction> fn = [g_library newFunctionWithName:
        [NSString stringWithUTF8String:core_moe_kernel_names[kernel]]
        constantValues:constants error:&error];
    if (fn) pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!pipeline) {
        fprintf(stderr, "ds4: routed-expert decode pipeline failed: %s\n", [[error localizedDescription] UTF8String]);
        return nil;
    }
    [g_pipeline_cache setObject:pipeline forKey:key];
    return pipeline;
}

static id<MTLComputePipelineState> core_moe_mm_pipeline(int kernel, uint32_t weight_type, uint32_t tail_base) {
    const int override = ds4_gpu_env_bool("DS4_QWEN4_MOE_MM_SPECIALIZE");
    const bool specialize = override >= 0 ? override != 0 :
        ds4_gpu_device_name_contains("M3 Ultra") || ds4_gpu_device_is_m5_apple_silicon();
    const uint32_t type = specialize ? weight_type : 0u;
    if (type >= 40u) return nil;
    NSString *key = [NSString stringWithFormat:@"%s_type=%u_tail=%u", core_moe_kernel_names[kernel], type, tail_base];
    id<MTLComputePipelineState> pipeline = [g_pipeline_cache objectForKey:key];
    if (pipeline) return pipeline;
    MTLFunctionConstantValues *constants = [[MTLFunctionConstantValues alloc] init];
    [constants setConstantValue:&type type:MTLDataTypeUInt atIndex:900];
    [constants setConstantValue:&tail_base type:MTLDataTypeUInt atIndex:905];
    NSError *error = nil;
    id<MTLFunction> fn = [g_library newFunctionWithName:[NSString stringWithUTF8String:core_moe_kernel_names[kernel]]
                                        constantValues:constants error:&error];
    if (fn) pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!pipeline) {
        fprintf(stderr, "ds4: routed-expert matmul pipeline failed: %s\n", [[error localizedDescription] UTF8String]);
        return nil;
    }
    [g_pipeline_cache setObject:pipeline forKey:key];
    return pipeline;
}

static int core_moe_dispatch_res(int kernel, const void *args, size_t args_len,
                                 const ds4_core_bind *binds, int n_binds, MTLSize grid, MTLSize tg, NSUInteger tg_mem,
                                 id<MTLBuffer> __unsafe_unretained const *res, uint32_t n_res) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline = nil;
        if ((kernel >= DS4_CORE_MOE_K_MOE_MM_MID && kernel <= DS4_CORE_MOE_K_MOE_MM_DOWN_NAXC64) ||
                   kernel == DS4_CORE_MOE_K_MOE_MM_MID_NAXSG || kernel == DS4_CORE_MOE_K_MOE_MM_DOWN_NAXSG ||
                   kernel == DS4_CORE_MOE_K_MOE_MM_MID_NAXSG_Q4KV || kernel == DS4_CORE_MOE_K_MOE_MM_DOWN_NAXSG_Q4KV) {
            const core_moe_mm_args *mm = args;
            pipeline = core_moe_mm_pipeline(kernel, mm->weight_type, mm->tail_base);
            if (!pipeline) return 0;
        } else if (kernel == DS4_CORE_MOE_K_MV_MID || kernel == DS4_CORE_MOE_K_MV_DOWN || kernel == DS4_CORE_MOE_K_MV_DOWN_MXFP4_PF ||
                   kernel == DS4_CORE_MOE_K_MV_DOWN_MXFP4_PF_REDUCE || kernel == DS4_CORE_MOE_K_MV_DOWN_MXFP4_PF_REDUCE_SH ||
                   kernel == DS4_CORE_MOE_K_MV_WALK_DOWN_MXFP4 ||
                   kernel == DS4_CORE_MOE_K_MV_MID_ADDR || kernel == DS4_CORE_MOE_K_MV_DOWN_ADDR ||
                   kernel == DS4_CORE_MOE_K_MV_MID_RELU2_ADDR ||
                   kernel == DS4_CORE_MOE_K_MV_MID_RELU2) {
            pipeline = core_moe_mv_pipeline(kernel, args, (kernel == DS4_CORE_MOE_K_MV_DOWN_MXFP4_PF_REDUCE ||
                                                           kernel == DS4_CORE_MOE_K_MV_DOWN_MXFP4_PF_REDUCE_SH)
                                                              ? ((const core_moe_mv_reduce_args *)args)->rows
                                                              : core_moe_mv_rows_for(((const core_moe_mv_args *)args)->weight_type));
            if (!pipeline) return 0;
        } else {
            if (!g_core_moe_pipelines[kernel]) {
                g_core_moe_pipelines[kernel] = ds4_gpu_get_pipeline(core_moe_kernel_names[kernel]);
                if (!g_core_moe_pipelines[kernel]) {
                    fprintf(stderr, "ds4: routed-expert kernel '%s' is absent from the compiled Metal sources\n",
                            core_moe_kernel_names[kernel]);
                    return 0;
                }
            }
            pipeline = g_core_moe_pipelines[kernel];
        }
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:args length:args_len atIndex:0];
        for (int i = 0; i < n_binds; i++) {
            [enc setBuffer:binds[i].buf offset:binds[i].off atIndex:(NSUInteger)(i + 1)];
        }
        for (uint32_t i = 0; i < n_res; i++) [enc useResource:res[i] usage:MTLResourceUsageRead];
        if (tg_mem) [enc setThreadgroupMemoryLength:tg_mem atIndex:0];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, core_moe_kernel_names[kernel]);
    }
}

static int core_moe_dispatch(int kernel, const void *args, size_t args_len,
                             const ds4_core_bind *binds, int n_binds, MTLSize grid, MTLSize tg, NSUInteger tg_mem) {
    return core_moe_dispatch_res(kernel, args, args_len, binds, n_binds, grid, tg, tg_mem, NULL, 0);
}

static int core_moe_dispatch_indirect_mem(int kernel, const void *args, size_t args_len,
                                          const ds4_core_bind *binds, int n_binds,
                                          id<MTLBuffer> indirect_buf, NSUInteger indirect_off,
                                          MTLSize tg, NSUInteger tg_mem) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    @autoreleasepool {
        if (!g_core_moe_pipelines[kernel]) {
            g_core_moe_pipelines[kernel] = ds4_gpu_get_pipeline(core_moe_kernel_names[kernel]);
            if (!g_core_moe_pipelines[kernel]) {
                fprintf(stderr, "ds4: routed-expert kernel '%s' is absent from the compiled Metal sources\n",
                        core_moe_kernel_names[kernel]);
                return 0;
            }
        }
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:g_core_moe_pipelines[kernel]];
        [enc setBytes:args length:args_len atIndex:0];
        for (int i = 0; i < n_binds; i++) {
            [enc setBuffer:binds[i].buf offset:binds[i].off atIndex:(NSUInteger)(i + 1)];
        }
        if (tg_mem) [enc setThreadgroupMemoryLength:tg_mem atIndex:0];
        [enc dispatchThreadgroupsWithIndirectBuffer:indirect_buf
                               indirectBufferOffset:indirect_off
                              threadsPerThreadgroup:tg];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, core_moe_kernel_names[kernel]);
    }
}

static int core_moe_dispatch_indirect(int kernel, const void *args, size_t args_len,
                                      const ds4_core_bind *binds, int n_binds,
                                      id<MTLBuffer> indirect_buf, NSUInteger indirect_off, MTLSize tg) {
    return core_moe_dispatch_indirect_mem(kernel, args, args_len, binds, n_binds,
                                          indirect_buf, indirect_off, tg, 0);
}

static id<MTLBuffer> g_core_moe_tiles_pairs;
static id<MTLBuffer> g_core_moe_tiles_list;
static id<MTLBuffer> g_core_moe_tiles_indirect;

static bool core_moe_tiles_scratch_ready(void) {
    if (!g_initialized && !ds4_gpu_init()) return false;
    if (!g_core_moe_tiles_pairs) {
        g_core_moe_tiles_pairs = [g_device newBufferWithLength:256u * sizeof(uint32_t)
                                                       options:MTLResourceStorageModePrivate];
        if (!g_core_moe_tiles_pairs) return false;
        g_core_moe_tiles_pairs.label = @"ds4_core_moe_tiles_pairs";
    }
    if (!g_core_moe_tiles_list) {
        g_core_moe_tiles_list = [g_device newBufferWithLength:256u * 4u * sizeof(uint32_t)
                                                      options:MTLResourceStorageModePrivate];
        if (!g_core_moe_tiles_list) return false;
        g_core_moe_tiles_list.label = @"ds4_core_moe_tiles_list";
    }
    if (!g_core_moe_tiles_indirect) {
        g_core_moe_tiles_indirect = [g_device newBufferWithLength:6u * sizeof(uint32_t)
                                                          options:MTLResourceStorageModePrivate];
        if (!g_core_moe_tiles_indirect) return false;
        g_core_moe_tiles_indirect.label = @"ds4_core_moe_tiles_indirect";
    }
    return true;
}

static uint32_t core_moe_tiled_mid_rows_tg(uint32_t gate_type) {
    if (gate_type == 16u) return 4u * core_moe_iq2_nr("DS4_CORE_MOE_IQ2_TILED_MID_NR", 2u);
    if (gate_type == 39u) {
        const uint32_t def_nr = ds4_gpu_device_name_contains("M5 Ultra") ? 1u : 2u;
        const uint32_t nr = (uint32_t)ds4_gpu_env_u64("DS4_CORE_MOE_TILED_MXFP4_MID_NR", def_nr, 1u, 2u);
        const uint32_t nsg = (uint32_t)ds4_gpu_env_u64("DS4_CORE_MOE_TILED_MXFP4_MID_NSG", 4u, 1u, 8u);
        return nr * nsg;
    }
    const uint32_t nr = (uint32_t)ds4_gpu_env_u64("DS4_CORE_MOE_TILED_Q4K_MID_NR", 2u, 1u, 2u);
    const uint32_t nsg = (uint32_t)ds4_gpu_env_u64("DS4_CORE_MOE_TILED_Q4K_MID_NSG", 4u, 1u, 8u);
    return nr * nsg;
}

static uint32_t core_moe_tiled_down_rows_tg(uint32_t down_type) {
    if (down_type == 16u) return 8u * core_moe_iq2_nr("DS4_CORE_MOE_IQ2_TILED_DOWN_NR", 2u);
    if (down_type == 39u) return 8u;
    if (down_type == 10u) return 8u;
    if (down_type == 14u) return 8u;
    const uint32_t nsg = (uint32_t)ds4_gpu_env_u64("DS4_CORE_MOE_TILED_Q4K_DOWN_NSG", 4u, 1u, 8u);
    return 2u * nsg;
}

static int core_moe_iq2_dispatch(const char *kind, int shipped, uint32_t nr, const void *args, size_t args_len,
                                 const ds4_core_bind *b, int n_binds, uint32_t out_rows, uint32_t n_out,
                                 uint32_t n_tokens) {
    const uint64_t def_threads = !strcmp(kind, "down") ? 256u : 128u;
    const uint64_t threads = ds4_gpu_env_u64("DS4_CORE_MOE_IQ2_THREADS", def_threads, 64u, 1024u);
    const uint32_t nth = (threads & (threads - 1u)) == 0u ? (uint32_t)threads : (uint32_t)def_threads;
    const uint32_t rows_tg = nth / 32u * nr;
    const MTLSize grid = MTLSizeMake((out_rows + rows_tg - 1u) / rows_tg, n_out, n_tokens);
    const char *probe = getenv("DS4_CORE_MOE_IQ2_PROBE");
    const int mode = !probe ? -1 : !strcmp(probe, "weights") ? 0 : !strcmp(probe, "acts") ? 1 :
                     !strcmp(probe, "gathers") ? 2 : !strcmp(probe, "weights_untabled") ? 3 :
                     !strcmp(probe, "weights_words2") ? 4 : !strcmp(probe, "weights_words4") ? 5 : -1;
    const char *arm_env = getenv("DS4_CORE_MOE_IQ2_ARM");
    const int arm = mode >= 0 || !arm_env || nr == 4u ? -1 : !strcmp(arm_env, "device_tables") ? 0 :
                    !strcmp(arm_env, "words2") ? 1 : !strcmp(arm_env, "words4") ? 2 : !strcmp(arm_env, "grid1d") ? 3 : -1;
    if (mode < 0 && arm < 0)
        return core_moe_dispatch(shipped, args, args_len, b, n_binds, grid, MTLSizeMake(nth, 1, 1), 0);
    char name[64];
    if (arm >= 0) {
        snprintf(name, sizeof(name), "kernel_core_moe_mv_%s_iq2xxs_arm%d_nr%u", kind, arm, nr);
        const MTLSize arm_grid = arm == 3 ? MTLSizeMake(grid.width * grid.height, 1, grid.depth) : grid;
        return ds4_core_dispatch_pipe(ds4_gpu_get_pipeline(name), name, args, args_len, b, n_binds, arm_grid,
                                      MTLSizeMake(nth, 1, 1));
    }
    if (mode >= 0) snprintf(name, sizeof(name), "kernel_core_moe_mv_%s_iq2xxs_probe%d_nr%u", kind, mode, nr);
    else if (nr == 1u) snprintf(name, sizeof(name), "kernel_core_moe_mv_%s_iq2xxs", kind);
    else snprintf(name, sizeof(name), "kernel_core_moe_mv_%s_iq2xxs_nr%u", kind, nr);
    return ds4_core_dispatch_pipe(ds4_gpu_get_pipeline(name), name, args, args_len, b, n_binds, grid,
                                  MTLSizeMake(nth, 1, 1));
}

static bool core_moe_prefill_reuse(uint32_t n_tokens) {
    if (n_tokens <= 8u) return false;
    const int override = ds4_gpu_env_bool("DS4_QWEN4_PREFILL_REUSE");
    return override >= 0 ? override > 0 : (n_tokens >= 1024u && ds4_gpu_device_name_contains("M3 Ultra"));
}

static uint32_t core_moe_mm_expert_major(void) {
    const int override = ds4_gpu_env_bool("DS4_QWEN4_MOE_MM_ORDER");
    return override >= 0 ? (uint32_t)override : ds4_gpu_device_is_m5_apple_silicon() ? 1u : 0u;
}

static bool core_moe_q4k_vec(uint32_t weight_type) {
    return weight_type == 12u && ds4_gpu_env_bool("DS4_QWEN4_MOE_Q4K_VEC") != 0;
}

static MTLSize core_moe_mm_grid(uint32_t row_blocks, uint32_t n_expert, uint32_t tiles, uint32_t expert_major) {
    return expert_major ? MTLSizeMake((NSUInteger)row_blocks * tiles, n_expert, 1)
                        : MTLSizeMake(row_blocks, n_expert, tiles);
}

static uint32_t g_core_moe_expert_first;

static uint32_t g_core_moe_expert_count;

void ds4_gpu_core_moe_set_expert_window(uint32_t first, uint32_t count) {
    g_core_moe_expert_first = first;
    g_core_moe_expert_count = count;
}

static uint32_t core_moe_window_first(uint32_t n_total) {
    return g_core_moe_expert_count && g_core_moe_expert_first + g_core_moe_expert_count <= n_total
        ? g_core_moe_expert_first : 0u;
}

static uint32_t core_moe_window_count(uint32_t n_total) {
    return g_core_moe_expert_count && g_core_moe_expert_first + g_core_moe_expert_count <= n_total
        ? g_core_moe_expert_count : n_total;
}

static bool core_moe_bind_experts(ds4_core_bind *b, const void *map, uint64_t size, uint64_t offset,
                               uint64_t expert_bytes, uint32_t n_total, const char *what) {
    const bool window = g_core_moe_expert_count &&
        g_core_moe_expert_first + g_core_moe_expert_count <= n_total;
    const uint32_t first = window ? g_core_moe_expert_first : 0u;
    const uint32_t count = window ? g_core_moe_expert_count : n_total;
    return ds4_core_bind_weight(b, map, size, offset + (uint64_t)first * expert_bytes,
                             (uint64_t)count * expert_bytes, what);
}

static id<MTLLibrary> g_core_moe_routed_library;

static const char *const core_moe_routed_names[] = {
    "kernel_core_moe_routed_tiles32", "kernel_core_moe_routed_tiles64", "kernel_core_moe_routed_tiles128",
    "kernel_core_moe_routed_down_q4k_32", "kernel_core_moe_routed_down_q4k_64", "kernel_core_moe_routed_down_q4k_128",
    "kernel_core_moe_routed_down_mx_32", "kernel_core_moe_routed_down_mx_64", "kernel_core_moe_routed_down_mx_128",
    "kernel_core_moe_routed_down_iq2_32", "kernel_core_moe_routed_down_iq2_64", "kernel_core_moe_routed_down_iq2_128",
    "kernel_core_moe_routed_down_q2k_32", "kernel_core_moe_routed_down_q2k_64", "kernel_core_moe_routed_down_q2k_128",
    "kernel_core_moe_routed_down_q6k_32", "kernel_core_moe_routed_down_q6k_64", "kernel_core_moe_routed_down_q6k_128",
    "kernel_core_moe_routed_down_bf16_iq2_32", "kernel_core_moe_routed_down_bf16_iq2_64", "kernel_core_moe_routed_down_bf16_iq2_128",
    "kernel_core_moe_routed_down_bf16_q2k_32", "kernel_core_moe_routed_down_bf16_q2k_64", "kernel_core_moe_routed_down_bf16_q2k_128",
    "kernel_core_moe_routed_down_bf16_mx_32", "kernel_core_moe_routed_down_bf16_mx_64", "kernel_core_moe_routed_down_bf16_mx_128",
    "kernel_core_moe_routed_down_wbf16_q4k_32", "kernel_core_moe_routed_down_wbf16_q4k_64", "kernel_core_moe_routed_down_wbf16_q4k_128",
    "kernel_core_moe_routed_down_wbf16_mx_32", "kernel_core_moe_routed_down_wbf16_mx_64", "kernel_core_moe_routed_down_wbf16_mx_128",
    "kernel_core_moe_routed_down_wbf16_iq2_32", "kernel_core_moe_routed_down_wbf16_iq2_64", "kernel_core_moe_routed_down_wbf16_iq2_128",
    "kernel_core_moe_routed_down_wbf16_q2k_32", "kernel_core_moe_routed_down_wbf16_q2k_64", "kernel_core_moe_routed_down_wbf16_q2k_128",
    "kernel_core_moe_routed_down_wbf16_q6k_32", "kernel_core_moe_routed_down_wbf16_q6k_64", "kernel_core_moe_routed_down_wbf16_q6k_128",
    "kernel_core_moe_routed_up_relu2_iq2_32", "kernel_core_moe_routed_up_relu2_iq2_64", "kernel_core_moe_routed_up_relu2_iq2_128",
    "kernel_core_moe_routed_up_relu2_q2k_32", "kernel_core_moe_routed_up_relu2_q2k_64", "kernel_core_moe_routed_up_relu2_q2k_128",
    "kernel_core_moe_routed_up_relu2_mx_32", "kernel_core_moe_routed_up_relu2_mx_64", "kernel_core_moe_routed_up_relu2_mx_128",
    "kernel_core_moe_routed_mid_q4k_32", "kernel_core_moe_routed_mid_q4k_64", "kernel_core_moe_routed_mid_q4k_128",
    "kernel_core_moe_routed_mid_q4k_32_all", "kernel_core_moe_routed_mid_q4k_64_all", "kernel_core_moe_routed_mid_q4k_128_all",
    "kernel_core_moe_routed_mid_iq2_32", "kernel_core_moe_routed_mid_iq2_64", "kernel_core_moe_routed_mid_iq2_128",
    "kernel_core_moe_routed_mid_iq2_32_all", "kernel_core_moe_routed_mid_iq2_64_all", "kernel_core_moe_routed_mid_iq2_128_all",
    "kernel_core_moe_routed_mid_q2k_32", "kernel_core_moe_routed_mid_q2k_64", "kernel_core_moe_routed_mid_q2k_128",
    "kernel_core_moe_routed_mid_q2k_32_all", "kernel_core_moe_routed_mid_q2k_64_all", "kernel_core_moe_routed_mid_q2k_128_all",
    "kernel_core_moe_routed_mid_mx_32", "kernel_core_moe_routed_mid_mx_64", "kernel_core_moe_routed_mid_mx_128",
    "kernel_core_moe_routed_mid_mx_32_all", "kernel_core_moe_routed_mid_mx_64_all", "kernel_core_moe_routed_mid_mx_128_all",
    "kernel_core_moe_routed_mid_q6k_32", "kernel_core_moe_routed_mid_q6k_64", "kernel_core_moe_routed_mid_q6k_128",
    "kernel_core_moe_routed_mid_q6k_32_all", "kernel_core_moe_routed_mid_q6k_64_all", "kernel_core_moe_routed_mid_q6k_128_all" };

enum { CORE_MOE_ROUTED_PIPE_COUNT = sizeof(core_moe_routed_names) / sizeof(core_moe_routed_names[0]) };

static id<MTLComputePipelineState> g_core_moe_routed_pipes[CORE_MOE_ROUTED_PIPE_COUNT];

static id<MTLComputePipelineState> core_moe_routed_pipeline(int which) {
    static int failed;
    if (failed || which < 0 || which >= CORE_MOE_ROUTED_PIPE_COUNT) return nil;
    if (g_core_moe_routed_pipes[which]) return g_core_moe_routed_pipes[which];
    if (!g_core_moe_routed_library) {
        NSFileManager *fm = [NSFileManager defaultManager];
        const char *env = getenv("DS4_METAL_CORE_MOE_ROUTED_SOURCE");
        NSArray<NSString *> *paths = @[ env && env[0] ? [NSString stringWithUTF8String:env] : @"",
                                        @"core/core_moe_routed.metal", @"./core/core_moe_routed.metal",
                                        @"metal/core_moe_routed.metal" ];
        NSString *src = nil;
        for (NSString *path in paths) {
            if (path.length && [fm fileExistsAtPath:path]) { src = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:nil]; if (src) break; }
        }
        NSError *error = nil;
        if (src) g_core_moe_routed_library = [g_device newLibraryWithSource:src options:[MTLCompileOptions new] error:&error];
        if (!g_core_moe_routed_library) {
            failed = 1;
            fprintf(stderr, "ds4: the routed down tiles' library (core_moe_routed.metal) did not build%s%s; the engine's own tiles run\n",
                    error ? ": " : "", error ? [[error localizedDescription] UTF8String] : " (source not found)");
            return nil;
        }
    }
    NSError *error = nil;
    id<MTLFunction> fn = [g_core_moe_routed_library newFunctionWithName:[NSString stringWithUTF8String:core_moe_routed_names[which]]];
    if (fn) g_core_moe_routed_pipes[which] = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_core_moe_routed_pipes[which]) { failed = 1; fprintf(stderr, "ds4: routed down pipeline %s failed\n", core_moe_routed_names[which]); }
    return g_core_moe_routed_pipes[which];
}

static id<MTLComputePipelineState> core_moe_routed_pipeline_named(const char *name) {
    if (!name) return nil;
    for (int i = 0; i < CORE_MOE_ROUTED_PIPE_COUNT; i++) {
        if (strcmp(core_moe_routed_names[i], name) == 0) return core_moe_routed_pipeline(i);
    }
    return nil;
}

static const char *core_moe_routed_qtag(uint32_t wt) {
    switch (wt) {
    case 12u: return "q4k";
    case 39u: return "mx";
    case 16u: return "iq2";
    case 10u: return "q2k";
    case 14u: return "q6k";
    default:  return NULL;
    }
}

static bool core_moe_routed_type_ok(uint32_t wt, uint32_t in_dim, uint32_t out_rows,
                                    NSUInteger w_off, uint32_t bm, bool is_mid_pair) {
    if (bm != 32u && bm != 64u && bm != 128u) return false;
    const uint32_t bk = bm == 128u ? 128u : 64u;
    if ((in_dim % bk) != 0u || (out_rows % (is_mid_pair ? 32u : 64u)) != 0u) return false;
    switch (wt) {
    case 12u: return (in_dim % 256u) == 0u && (w_off & 3u) == 0u;
    case 10u: return (in_dim % 256u) == 0u && (w_off & 3u) == 0u;
    case 16u: return (in_dim % 256u) == 0u && (w_off & 1u) == 0u;
    case 14u: return (in_dim % 256u) == 0u && (w_off & 1u) == 0u;
    case 39u: return true;
    default:  return false;
    }
}

static id<MTLComputePipelineState> core_moe_routed_tiles_pipe(uint32_t bm) {
    char name[64];
    snprintf(name, sizeof(name), "kernel_core_moe_routed_tiles%u", (unsigned)bm);
    return core_moe_routed_pipeline_named(name);
}

static id<MTLComputePipelineState> core_moe_routed_mid_pipe(uint32_t wt, uint32_t bm, bool write_all) {
    const char *q = core_moe_routed_qtag(wt);
    if (!q) return nil;
    char name[64];
    snprintf(name, sizeof(name), "kernel_core_moe_routed_mid_%s_%u%s", q, (unsigned)bm, write_all ? "_all" : "");
    return core_moe_routed_pipeline_named(name);
}

static id<MTLComputePipelineState> core_moe_routed_down_pipe(uint32_t wt, uint32_t bm, bool bf16_in, bool out_bf16) {
    const char *q = core_moe_routed_qtag(wt);
    if (!q) return nil;
    char name[64];
    if (bf16_in) {
        snprintf(name, sizeof(name), "kernel_core_moe_routed_down_bf16_%s_%u", q, (unsigned)bm);
    } else if (out_bf16) {
        snprintf(name, sizeof(name), "kernel_core_moe_routed_down_wbf16_%s_%u", q, (unsigned)bm);
    } else {
        snprintf(name, sizeof(name), "kernel_core_moe_routed_down_%s_%u", q, (unsigned)bm);
    }
    return core_moe_routed_pipeline_named(name);
}

static id<MTLComputePipelineState> core_moe_routed_up_relu2_pipe(uint32_t wt, uint32_t bm) {
    const char *q = core_moe_routed_qtag(wt);
    if (!q) return nil;
    char name[64];
    snprintf(name, sizeof(name), "kernel_core_moe_routed_up_relu2_%s_%u", q, (unsigned)bm);
    return core_moe_routed_pipeline_named(name);
}

static uint32_t core_moe_pick_routed_bm(uint64_t pairs, uint32_t n_expert,
                                        uint32_t in_dim, uint32_t n_cols) {
    if (pairs == 0u || n_expert == 0u || n_expert > 1024u || n_cols == 0u) return 0u;
    const char *bm_env = getenv("DS4_CORE_MOE_ROUTED_BM");
    if (bm_env && bm_env[0]) {
        const long req = strtol(bm_env, NULL, 10);
        if (req <= 0) return 0u;
        if (req == 128 && (in_dim % 128u) == 0u) return 128u;
        if (req == 64 && (in_dim % 64u) == 0u) return 64u;
        if (req == 32 && (in_dim % 64u) == 0u) return 32u;
    }
    const bool is_ultra = ds4_gpu_device_name_contains("M5 Ultra");
    const uint64_t avg_x10 = (pairs * 10ull) / (uint64_t)n_expert;
    const uint32_t min_tgs = is_ultra ? 160u : 80u;
    const uint64_t est_tiles32 = pairs / 32ull + (n_expert < pairs ? n_expert / 2u : (uint32_t)(pairs / 2ull));
    if (avg_x10 < 20ull && est_tiles32 * n_cols < min_tgs) return 0u;
    const char *big_env = getenv("DS4_CORE_MOE_ROUTED_BIG_AVG");
    const uint64_t bm128_min_x10 = big_env && big_env[0]
        ? ds4_gpu_env_u64("DS4_CORE_MOE_ROUTED_BIG_AVG", 96u, 16u, 256u) * 10ull
        : (is_ultra ? 960ull : 880ull);
    const uint64_t bm64_min_x10 = is_ultra ? 480ull : 440ull;
    if ((in_dim % 128u) == 0u && avg_x10 >= bm128_min_x10 && (pairs / 128ull) * n_cols >= min_tgs) {
        return 128u;
    }
    if ((in_dim % 64u) == 0u && avg_x10 >= bm64_min_x10 && (pairs / 64ull) * n_cols >= min_tgs) {
        return 64u;
    }
    return (in_dim % 64u) == 0u ? 32u : 0u;
}

static inline MTLSize core_moe_routed_grid(uint32_t bm, uint32_t n_cols, uint32_t max_tiles) {
    return bm == 128u ? MTLSizeMake(32, ((max_tiles + 31u) / 32u) * n_cols, 1)
                      : MTLSizeMake(n_cols, max_tiles, 1);
}

static inline MTLSize core_moe_routed_tptg(uint32_t bm) {
    return MTLSizeMake(32, 2, bm == 128u ? 4u : 2u);
}

static ds4_gpu_tensor *g_core_moe_list_blocks;
static uint64_t g_core_moe_list_blocks_bytes;
static ds4_gpu_tensor *g_core_moe_routed_tiles, *g_core_moe_routed_tile_count;
static uint64_t g_core_moe_routed_tiles_bytes, g_core_moe_routed_tile_count_bytes;
static ds4_gpu_tensor *g_core_moe_mm_lists, *g_core_moe_mm_counts, *g_core_moe_mm_mid, *g_core_moe_mm_part, *g_core_moe_mm_owned;
static uint64_t g_core_moe_mm_lists_bytes, g_core_moe_mm_counts_bytes, g_core_moe_mm_mid_bytes, g_core_moe_mm_part_bytes,
                g_core_moe_mm_owned_bytes;
static ds4_gpu_tensor *g_core_moe_exact_part;
static uint64_t g_core_moe_exact_part_bytes;
static ds4_gpu_tensor *g_core_moe_reduce_scale;
static uint64_t g_core_moe_reduce_scale_bytes;
static ds4_gpu_tensor *g_core_moe_nax_half_x, *g_core_moe_nax_half_mid, *g_core_moe_nax_half_midr;
static uint64_t g_core_moe_nax_half_x_bytes, g_core_moe_nax_half_mid_bytes, g_core_moe_nax_half_midr_bytes;
static ds4_gpu_tensor *g_core_moe_nax_sorted_x, *g_core_moe_nax_sorted_offs, *g_core_moe_nax_sorted_mid;
static uint64_t g_core_moe_nax_sorted_x_bytes, g_core_moe_nax_sorted_offs_bytes, g_core_moe_nax_sorted_mid_bytes;
static const ds4_gpu_tensor *g_core_moe_nax_sorted_mid_for, *g_core_moe_nax_half_mid_for;
static uint64_t g_core_moe_nax_sorted_mid_rows, g_core_moe_nax_half_mid_count;
static ds4_gpu_tensor *g_core_moe_nax16_tiles, *g_core_moe_nax16_indirect;
static uint64_t g_core_moe_nax16_tiles_bytes, g_core_moe_nax16_indirect_bytes;
static const ds4_gpu_tensor *g_core_moe_nax16_mid_for;
static uint64_t g_core_moe_nax16_mid_rows;
static uint32_t g_core_moe_nax16_down_cols;

static uint32_t g_core_moe_tiles_width = 4u;

static void core_moe_release_scratch_tensor(ds4_gpu_tensor **slot, uint64_t *slot_bytes) {
    ds4_gpu_tensor_free(*slot);
    *slot = NULL;
    *slot_bytes = 0;
}

static void core_moe_release_scratch(void) {
    g_core_moe_nax_sorted_mid_for = NULL;
    g_core_moe_nax_half_mid_for = NULL;
    g_core_moe_nax_sorted_mid_rows = 0;
    g_core_moe_nax_half_mid_count = 0;
    g_core_moe_nax16_mid_for = NULL;
    g_core_moe_nax16_mid_rows = 0;
    g_core_moe_nax16_down_cols = 0;
    core_moe_release_scratch_tensor(&g_core_moe_nax16_tiles, &g_core_moe_nax16_tiles_bytes);
    core_moe_release_scratch_tensor(&g_core_moe_nax16_indirect, &g_core_moe_nax16_indirect_bytes);
    core_moe_release_scratch_tensor(&g_core_moe_list_blocks, &g_core_moe_list_blocks_bytes);
    core_moe_release_scratch_tensor(&g_core_moe_routed_tiles, &g_core_moe_routed_tiles_bytes);
    core_moe_release_scratch_tensor(&g_core_moe_routed_tile_count, &g_core_moe_routed_tile_count_bytes);
    core_moe_release_scratch_tensor(&g_core_moe_mm_lists, &g_core_moe_mm_lists_bytes);
    core_moe_release_scratch_tensor(&g_core_moe_mm_counts, &g_core_moe_mm_counts_bytes);
    core_moe_release_scratch_tensor(&g_core_moe_mm_mid, &g_core_moe_mm_mid_bytes);
    core_moe_release_scratch_tensor(&g_core_moe_mm_part, &g_core_moe_mm_part_bytes);
    core_moe_release_scratch_tensor(&g_core_moe_mm_owned, &g_core_moe_mm_owned_bytes);
    core_moe_release_scratch_tensor(&g_core_moe_exact_part, &g_core_moe_exact_part_bytes);
    core_moe_release_scratch_tensor(&g_core_moe_reduce_scale, &g_core_moe_reduce_scale_bytes);
    core_moe_release_scratch_tensor(&g_core_moe_nax_half_x, &g_core_moe_nax_half_x_bytes);
    core_moe_release_scratch_tensor(&g_core_moe_nax_half_mid, &g_core_moe_nax_half_mid_bytes);
    core_moe_release_scratch_tensor(&g_core_moe_nax_half_midr, &g_core_moe_nax_half_midr_bytes);
    core_moe_release_scratch_tensor(&g_core_moe_nax_sorted_x, &g_core_moe_nax_sorted_x_bytes);
    core_moe_release_scratch_tensor(&g_core_moe_nax_sorted_offs, &g_core_moe_nax_sorted_offs_bytes);
    core_moe_release_scratch_tensor(&g_core_moe_nax_sorted_mid, &g_core_moe_nax_sorted_mid_bytes);
    g_core_moe_tiles_pairs = nil;
    g_core_moe_tiles_list = nil;
    g_core_moe_tiles_indirect = nil;
    g_core_moe_tiles_width = 4u;
}

static ds4_gpu_tensor *core_moe_nax_scratch(ds4_gpu_tensor **slot, uint64_t *slot_bytes, uint64_t bytes) {
    if (!*slot || *slot_bytes < bytes) {
        if (*slot) ds4_gpu_tensor_free(*slot);
        *slot = ds4_gpu_tensor_alloc(bytes);
        *slot_bytes = *slot ? bytes : 0;
    }
    return *slot;
}

static uint32_t core_moe_expert_row_bytes(uint32_t weight_type, uint32_t in_dim) {
    if (in_dim == 0 || (in_dim % 32u) != 0) return 0;
    switch (weight_type) {
    case 8u:  return (in_dim / 32u) * 34u;
    case 14u: return (in_dim % 256u) ? 0u : (in_dim / 256u) * 210u;
    case 12u: return (in_dim % 256u) ? 0u : (in_dim / 256u) * 144u;
    case 10u: return (in_dim % 256u) ? 0u : (in_dim / 256u) * 84u;
    case 16u: return (in_dim % 256u) ? 0u : (in_dim / 256u) * 66u;
    case 39u: return (in_dim / 32u) * 17u;
    case 2u:  return (in_dim / 32u) * 18u;
    case 1u:  return in_dim * 2u;
    case 30u: return in_dim * 2u;
    case 0u:  return in_dim * 4u;
    default:  return 0;
    }
}

static int core_moe_reduce_ex(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *part, const ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *shared_gate, const ds4_gpu_tensor *shared, ds4_gpu_tensor *R, const ds4_gpu_tensor *inj,
        const ds4_gpu_tensor *owned,
        uint32_t n_tokens, uint32_t n_slots, uint32_t part_stride, uint32_t dim, uint32_t n_hc, bool part_bf16) {
    const uint32_t shared_src = !shared_gate ? 0u : shared ? 2u : 1u;
    const uint32_t preweighted = weights ? 0u : 1u;
    struct { uint32_t n_tokens, n_slots, dim, shared_src, n_hc, part_stride, owned_only, preweighted; } args =
        { n_tokens, n_slots, dim, shared_src, R ? n_hc : 0u, part_stride, owned ? 1u : 0u, preweighted };
    ds4_core_bind b[8];
    const uint64_t part_elem_bytes = part_bf16 ? sizeof(uint16_t) : sizeof(float);
    if (n_tokens == 0 || n_slots == 0 || dim == 0 || (R && n_hc == 0) || n_hc > 8 || part_stride < n_slots ||
        (shared_src == 1u && part_stride < n_slots + 1u) ||
        !ds4_core_bind_tensor(&b[0], part, (uint64_t)n_tokens * part_stride * dim * part_elem_bytes, "moe partial") ||
        (weights && !ds4_core_bind_tensor(&b[1], weights, (uint64_t)n_tokens * n_slots * sizeof(float), "moe weights")) ||
        !ds4_core_bind_tensor(&b[3], out, (uint64_t)n_tokens * dim * sizeof(float), "moe out")) {
        return 0;
    }
    if (!weights) b[1] = b[0];
    if (shared_gate) {
        if (!ds4_core_bind_tensor(&b[2], shared_gate, (uint64_t)n_tokens * sizeof(float), "shared gate")) return 0;
    } else {
        b[2] = b[1];
    }
    if (R) {
        if (!ds4_core_bind_tensor(&b[4], R, (uint64_t)n_tokens * dim * n_hc *
                                         (ds4_gpu_tensor_is_stream_bf16(R) ? 2u : sizeof(float)), "moe residual") ||
            !ds4_core_bind_tensor(&b[5], inj, (uint64_t)n_tokens * n_hc * DS4_QWEN4_HC_CHUNKS * n_hc * sizeof(float),
                               "moe inject")) {
            return 0;
        }
    } else {
        b[4] = b[3];
        b[5] = b[1];
    }
    if (shared_src == 2u) {
        if (!ds4_core_bind_tensor(&b[6], shared, (uint64_t)n_tokens * dim * sizeof(float), "shared expert output")) {
            return 0;
        }
    } else {
        b[6] = b[0];
    }
    if (owned) {
        if (!ds4_core_bind_tensor(&b[7], owned, (uint64_t)n_tokens * n_slots * sizeof(int32_t), "moe owned selection")) {
            return 0;
        }
    } else {
        b[7] = b[1];
    }
    const bool sbf = R && ds4_gpu_tensor_is_stream_bf16(R) != 0;
    const bool walk = !part_bf16 && core_moe_walk() != 0;
    const bool vec4 = !walk && (dim & 3u) == 0u &&
        (b[0].off & (part_bf16 ? 7u : 15u)) == 0u &&
        (b[3].off & 15u) == 0u &&
        (!R || (b[4].off & (sbf ? 7u : 15u)) == 0u) &&
        (shared_src != 2u || (b[6].off & 15u) == 0u);
    if (vec4) args.owned_only |= 2u;
    const uint32_t nw = vec4 ? (dim >> 2) : dim;
    const int kernel = walk ? DS4_CORE_MOE_K_WALK_REDUCE :
        part_bf16 ? (sbf ? DS4_CORE_MOE_K_MOE_REDUCE_PBF16_SBF16 : DS4_CORE_MOE_K_MOE_REDUCE_PBF16) :
        (sbf ? DS4_CORE_MOE_K_MOE_REDUCE_SBF16 : DS4_CORE_MOE_K_MOE_REDUCE);
    return core_moe_dispatch(kernel,
                          &args, sizeof(args), b, 8,
                          MTLSizeMake((nw + 255) / 256, n_tokens, 1), MTLSizeMake(256, 1, 1), 0);
}

static int core_moe_reduce(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *part, const ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *shared_gate, const ds4_gpu_tensor *shared, ds4_gpu_tensor *R, const ds4_gpu_tensor *inj,
        const ds4_gpu_tensor *owned,
        uint32_t n_tokens, uint32_t n_slots, uint32_t part_stride, uint32_t dim, uint32_t n_hc) {
    return core_moe_reduce_ex(out, part, weights, shared_gate, shared, R, inj, owned,
                              n_tokens, n_slots, part_stride, dim, n_hc, false);
}

int ds4_gpu_core_moe_reduce_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *part, const ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *shared_gate, const ds4_gpu_tensor *shared, ds4_gpu_tensor *R, const ds4_gpu_tensor *inj,
        uint32_t n_tokens, uint32_t n_slots, uint32_t part_stride, uint32_t dim, uint32_t n_hc) {
    return core_moe_reduce(out, part, weights, shared_gate, shared, R, inj, NULL,
                            n_tokens, n_slots, part_stride, dim, n_hc);
}

int ds4_gpu_core_moe_reduce_owned_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *part, const ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *shared_gate, const ds4_gpu_tensor *shared, const ds4_gpu_tensor *selected,
        uint32_t n_tokens, uint32_t n_slots, uint32_t part_stride, uint32_t dim) {
    return core_moe_reduce(out, part, weights, shared_gate, shared, NULL, NULL, selected,
                            n_tokens, n_slots, part_stride, dim, 0u);
}

int ds4_gpu_core_moe_tp_owner_mask_tensor(ds4_gpu_tensor *selected, uint32_t n,
                                       uint32_t first, uint32_t count) {
    struct { uint32_t n, first, count, pad; } args = { n, first, count, 0 };
    ds4_core_bind b[1];
    if (n == 0 || !ds4_core_bind_tensor(&b[0], selected, (uint64_t)n * sizeof(int32_t), "tp owner selection")) {
        return 0;
    }
    return core_moe_dispatch(DS4_CORE_MOE_K_TP_OWNER_MASK, &args, sizeof(args), b, 1,
                          MTLSizeMake((n + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1), 0);
}

int ds4_gpu_core_moe_build_lists_tensor(
        ds4_gpu_tensor *lists, ds4_gpu_tensor *counts, const ds4_gpu_tensor *selected,
        uint32_t n_tokens, uint32_t n_slots, uint32_t n_expert, uint32_t list_cap) {
    core_moe_mm_args args = { n_tokens, n_slots, 0, 0, 0, 0, 0, list_cap, 0, n_expert, 0, 0, 0, 0, 0, 0.0f };
    ds4_core_bind b[3];
    if (n_tokens == 0 || n_slots == 0 || n_expert == 0 || n_expert > 512 || list_cap == 0 ||
        !ds4_core_bind_tensor(&b[0], selected, (uint64_t)n_tokens * n_slots * sizeof(int32_t), "moe selected") ||
        !ds4_core_bind_tensor(&b[1], lists, (uint64_t)n_expert * list_cap * sizeof(int32_t), "moe lists") ||
        !ds4_core_bind_tensor(&b[2], counts, (uint64_t)n_expert * sizeof(int32_t), "moe counts")) {
        return 0;
    }
    const char *serial = getenv("DS4_METAL_MOE_LISTS_SERIAL");
    if (serial && serial[0] && strcmp(serial, "0") != 0)
        return core_moe_dispatch(DS4_CORE_MOE_K_MOE_BUILD_LISTS, &args, sizeof(args), b, 3,
                              MTLSizeMake(1, 1, 1), MTLSizeMake(512, 1, 1), 0);
    const uint32_t n_blocks = (uint32_t)(((uint64_t)n_tokens * n_slots + 255u) / 256u);
    const uint64_t want = (uint64_t)n_blocks * n_expert * sizeof(int32_t);
    ds4_gpu_tensor *blocks_t = core_moe_nax_scratch(&g_core_moe_list_blocks, &g_core_moe_list_blocks_bytes, want);
    ds4_core_bind c[3];
    if (!blocks_t) return 0;
    c[0] = b[0];
    if (!ds4_core_bind_tensor(&c[1], blocks_t, want, "moe list blocks")) return 0;
    if (!core_moe_dispatch(DS4_CORE_MOE_K_MOE_LIST_BLOCK_COUNTS, &args, sizeof(args), c, 2,
                           MTLSizeMake(n_blocks, 1, 1), MTLSizeMake(256, 1, 1), 0)) return 0;
    c[0] = c[1];
    c[1] = b[2];
    if (!core_moe_dispatch(DS4_CORE_MOE_K_MOE_LIST_OFFSETS, &args, sizeof(args), c, 2,
                           MTLSizeMake((n_expert + 63u) / 64u, 1, 1), MTLSizeMake(64, 1, 1), 0)) return 0;
    c[1] = c[0];
    c[0] = b[0];
    c[2] = b[1];
    return core_moe_dispatch(DS4_CORE_MOE_K_MOE_LIST_SCATTER, &args, sizeof(args), c, 3,
                          MTLSizeMake(n_blocks, 1, 1), MTLSizeMake(256, 1, 1), 0);
}

static uint32_t core_moe_mm_tiles(uint32_t n_tokens, bool mid) {
    uint32_t tiles = (n_tokens + 31u) / 32u;
    const bool spread = ds4_gpu_device_name_contains("M3 Ultra") ||
                        (mid && ds4_gpu_device_is_m5_apple_silicon());
    const uint32_t default_cap = spread ?
        (n_tokens >= 8192u ? 32u : n_tokens >= 4096u ? 16u : 8u) : 8u;
    const uint32_t cap = (uint32_t)ds4_gpu_env_u64(
        mid ? "DS4_QWEN4_MOE_MID_TILES" : "DS4_QWEN4_MOE_DOWN_TILES", default_cap, 1u, 32u);
    return tiles > cap ? cap : tiles;
}

static uint32_t core_moe_mm_nt(uint32_t n_tokens, uint32_t type, const char *env_name) {
    uint32_t default_nt = 4u;
    if ((type == 16u || type == 10u) && ds4_gpu_device_name_contains("M3 Ultra")) {
        if (n_tokens <= 512u) default_nt = 1u;
        else if (n_tokens <= 1024u) default_nt = 2u;
    }
    const bool down = strstr(env_name, "DOWN") != NULL;
    if (down && type == 10u && n_tokens >= 8192u && core_moe_prefill_reuse(n_tokens)) default_nt = 8u;
    if ((type == 12u || type == 39u) && n_tokens >= 4096u && ds4_gpu_device_is_m5_apple_silicon()) default_nt = 8u;
    const uint32_t nt = (uint32_t)ds4_gpu_env_u64(env_name, default_nt, 1u, 8u);
    return nt == 1u || nt == 2u || nt == 4u || nt == 8u ? nt : default_nt;
}

static long core_moe_mm_nax_level(uint32_t type) {
    const char *v = getenv("DS4_QWEN4_MOE_MM_NAX");
    if (!v || !v[0]) return (type == 12u || type == 14u || type == 39u || type == 16u || type == 10u || type == 8u) ? 2 : 0;
    return strtol(v, NULL, 10);
}
static uint32_t core_moe_mm_nax(uint32_t type) {
    if (!ds4_gpu_mpp_available()) return 0;
    if (!(type == 12u || type == 14u || type == 39u || type == 16u || type == 10u || type == 8u)) return 0;
    const long n = core_moe_mm_nax_level(type);
    if (n <= 0) return 0;
    return (n == 1 || n == 4 || n == 6) ? 32u : 64u;
}

typedef struct {
    uint32_t n_expert, expert_first, expert_count, gather_x;
    uint32_t mid_cols, down_cols, max_tiles, update_down_only;
} core_moe_nax16_tiles_args;

static bool g_core_moe_mm_skip_nax16;
static bool g_core_moe_mm_no_nax16_down;

static uint32_t core_moe_nax_min_tokens(void) {
    return (uint32_t)ds4_gpu_env_u64("DS4_CORE_MOE_NAX_MIN_TOKENS", 8u, 1u, 65536u);
}

static bool core_moe_use_nax16(uint32_t n_tokens, uint32_t n_slots, uint32_t active_expert_span) {
    if (!ds4_gpu_mpp_available()) return false;
    const int ov = ds4_gpu_env_bool("DS4_CORE_MOE_NAX16");
    if (ov >= 0) return ov != 0;
    if (n_tokens >= 96u) return false;
    const uint64_t max_avg = ds4_gpu_env_u64("DS4_CORE_MOE_NAX16_MAX_AVG", 12u, 1u, 64u);
    const uint64_t span = active_expert_span ? active_expert_span : 1u;
    return (uint64_t)n_tokens * n_slots <= max_avg * span;
}

static bool core_moe_auto_nax16_mid(uint32_t weight_type, uint32_t ff_dim,
                                    uint32_t n_tokens, uint32_t n_slots, uint32_t win_count) {
    if (!ds4_gpu_mpp_available() || g_core_moe_mm_no_nax16_down) return false;
    const int ov = ds4_gpu_env_bool("DS4_CORE_MOE_NAX16");
    if (ov >= 0) return ov != 0;
    if (g_core_moe_mm_skip_nax16 || weight_type == 39u ||
        (weight_type == 12u && ff_dim < 1024u) || n_tokens > 32u) {
        return false;
    }
    return core_moe_use_nax16(n_tokens, n_slots, win_count);
}

static bool core_moe_naxsg_pinned(uint32_t weight_type) {
    if (ds4_gpu_env_bool("DS4_CORE_MOE_NAX16") >= 0) return false;
    if (core_moe_mm_nax_level(weight_type) != 2) return true;
    if (ds4_gpu_env_bool("DS4_QWEN4_MOE_MID_NAXSG") == 0) return true;
    if (ds4_gpu_env_bool("DS4_QWEN4_MOE_DOWN_NAXSG") == 0) return true;
    return getenv("DS4_QWEN4_MOE_MID_ROUTED") != NULL ||
           getenv("DS4_QWEN4_MOE_DOWN_ROUTED") != NULL ||
           getenv("DS4_QWEN4_MOE_MID_PAIR") != NULL ||
           getenv("DS4_QWEN4_MOE_DOWN_DB") != NULL ||
           getenv("DS4_CORE_MOE_ROUTED_IQ2") != NULL ||
           getenv("DS4_CORE_MOE_NAXSG_DB_IQ2") != NULL ||
           getenv("DS4_QWEN4_MOE_MID_NAX_WIDTH") != NULL;
}

static bool core_moe_nax16_type_ok(uint32_t wt, uint32_t in_dim, uint32_t out_rows,
                                   NSUInteger w_off, bool is_down) {
    if ((in_dim % 64u) != 0u || (out_rows % 4u) != 0u) return false;
    switch (wt) {
    case 12u: return (in_dim % 256u) == 0u && (w_off & 3u) == 0u;
    case 10u: return (is_down || (in_dim % 256u) == 0u) && (w_off & 3u) == 0u;
    case 16u: return (in_dim % 256u) == 0u && (w_off & 1u) == 0u;
    case 39u: return true;
    case 8u:  return (w_off & 1u) == 0u;
    default:  return false;
    }
}

static int core_moe_nax16_mid_kernel(uint32_t wt, bool write_all) {
    if (write_all) {
        switch (wt) {
        case 12u: return DS4_CORE_MOE_K_MOE_MM_MID_NAX16_ALL_Q4K;
        case 39u: return DS4_CORE_MOE_K_MOE_MM_MID_NAX16_ALL_MXFP4;
        case 16u: return DS4_CORE_MOE_K_MOE_MM_MID_NAX16_ALL_IQ2;
        case 10u: return DS4_CORE_MOE_K_MOE_MM_MID_NAX16_ALL_Q2K;
        case 8u:  return DS4_CORE_MOE_K_MOE_MM_MID_NAX16_ALL_Q8_0;
        default:  return -1;
        }
    }
    switch (wt) {
    case 12u: return DS4_CORE_MOE_K_MOE_MM_MID_NAX16_Q4K;
    case 39u: return DS4_CORE_MOE_K_MOE_MM_MID_NAX16_MXFP4;
    case 16u: return DS4_CORE_MOE_K_MOE_MM_MID_NAX16_IQ2;
    case 10u: return DS4_CORE_MOE_K_MOE_MM_MID_NAX16_Q2K;
    case 8u:  return DS4_CORE_MOE_K_MOE_MM_MID_NAX16_Q8_0;
    default:  return -1;
    }
}

static int core_moe_nax16_down_kernel(uint32_t wt) {
    switch (wt) {
    case 12u: return DS4_CORE_MOE_K_MOE_MM_DOWN_NAX16_Q4K;
    case 39u: return DS4_CORE_MOE_K_MOE_MM_DOWN_NAX16_MXFP4;
    case 16u: return DS4_CORE_MOE_K_MOE_MM_DOWN_NAX16_IQ2;
    case 10u: return DS4_CORE_MOE_K_MOE_MM_DOWN_NAX16_Q2K;
    case 8u:  return DS4_CORE_MOE_K_MOE_MM_DOWN_NAX16_Q8_0;
    default:  return -1;
    }
}
static bool core_moe_mm_nax_fx(uint32_t type) {
    const long n = core_moe_mm_nax_level(type);
    return n == 3 || n == 4;
}
static bool core_moe_mm_nax_comp(uint32_t type) {
    const long n = core_moe_mm_nax_level(type);
    return n == 5 || n == 6;
}

static ds4_gpu_tensor *core_moe_nax_half_operand(ds4_gpu_tensor **slot, uint64_t *slot_bytes,
                                              const ds4_gpu_tensor *src, uint64_t count) {
    const uint64_t bytes = count * sizeof(uint16_t);
    if (count == 0 || (count % 4u) != 0) return NULL;
    ds4_gpu_tensor *dst = core_moe_nax_scratch(slot, slot_bytes, bytes);
    if (!dst) return NULL;
    struct { uint32_t n4; } args = { (uint32_t)(count / 4u) };
    ds4_core_bind b[2];
    if (!ds4_core_bind_tensor(&b[0], src, count * sizeof(float), "nax half operand source") ||
        !ds4_core_bind_tensor(&b[1], dst, bytes, "nax half operand")) return NULL;
    const uint32_t n_threads = (args.n4 + 3u) / 4u;
    if (!core_moe_dispatch(DS4_CORE_MOE_K_ROWS_F32_TO_F16, &args, sizeof(args), b, 2,
                        MTLSizeMake((n_threads + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1), 0)) return NULL;
    return dst;
}

static bool core_moe_mm_tails(uint32_t type, uint32_t nt) {
    const int override = ds4_gpu_env_bool("DS4_QWEN4_MOE_TAILS");
    return nt > 1u && (override >= 0 ? override != 0 :
        ((type == 16u || type == 10u) && ds4_gpu_device_name_contains("M3 Ultra")) ||
        ((type == 12u || type == 39u) && ds4_gpu_device_is_m5_apple_silicon()));
}

static int core_moe_mm_mid_impl(
        ds4_gpu_tensor *mid, const ds4_gpu_tensor *x, const ds4_gpu_tensor *lists, const ds4_gpu_tensor *counts,
        const void *model_map, uint64_t model_size, uint64_t gate_offset, uint64_t up_offset,
        uint32_t weight_type, uint32_t n_expert, uint32_t n_tokens, uint32_t n_slots, uint32_t n_out,
        uint32_t in_dim, uint32_t ff_dim, uint32_t list_cap, float swiglu_limit, bool write_all);

int ds4_gpu_core_moe_mm_mid_tensor(
        ds4_gpu_tensor *mid, const ds4_gpu_tensor *x, const ds4_gpu_tensor *lists, const ds4_gpu_tensor *counts,
        const void *model_map, uint64_t model_size, uint64_t gate_offset, uint64_t up_offset,
        uint32_t weight_type, uint32_t n_expert, uint32_t n_tokens, uint32_t n_slots, uint32_t n_out,
        uint32_t in_dim, uint32_t ff_dim, uint32_t list_cap) {
    return core_moe_mm_mid_impl(mid, x, lists, counts, model_map, model_size, gate_offset, up_offset,
                                 weight_type, n_expert, n_tokens, n_slots, n_out, in_dim, ff_dim,
                                 list_cap, 0.0f, true);
}

int ds4_gpu_core_moe_mm_mid_sorted_tensor(
        ds4_gpu_tensor *mid, const ds4_gpu_tensor *x, const ds4_gpu_tensor *lists, const ds4_gpu_tensor *counts,
        const void *model_map, uint64_t model_size, uint64_t gate_offset, uint64_t up_offset,
        uint32_t weight_type, uint32_t n_expert, uint32_t n_tokens, uint32_t n_slots, uint32_t n_out,
        uint32_t in_dim, uint32_t ff_dim, uint32_t list_cap) {
    return core_moe_mm_mid_impl(mid, x, lists, counts, model_map, model_size, gate_offset, up_offset,
                                 weight_type, n_expert, n_tokens, n_slots, n_out, in_dim, ff_dim,
                                 list_cap, 0.0f, false);
}

static int core_moe_mm_mid_impl(
        ds4_gpu_tensor *mid, const ds4_gpu_tensor *x, const ds4_gpu_tensor *lists, const ds4_gpu_tensor *counts,
        const void *model_map, uint64_t model_size, uint64_t gate_offset, uint64_t up_offset,
        uint32_t weight_type, uint32_t n_expert, uint32_t n_tokens, uint32_t n_slots, uint32_t n_out,
        uint32_t in_dim, uint32_t ff_dim, uint32_t list_cap, float swiglu_limit, bool write_all) {
    g_core_moe_nax16_mid_for = NULL;
    g_core_moe_nax_sorted_mid_for = NULL;
    g_core_moe_nax_half_mid_for = NULL;
    g_core_moe_nax_half_mid_count = 0;
    const uint32_t row_bytes = core_moe_expert_row_bytes(weight_type, in_dim);
    const uint64_t expert_bytes = (uint64_t)row_bytes * ff_dim;
    const uint32_t tiles = core_moe_mm_tiles(n_tokens, true);
    const uint32_t nt = core_moe_mm_nt(n_tokens, weight_type, "DS4_QWEN4_MOE_MID_NT");
    const int kernel = nt == 1u ? DS4_CORE_MOE_K_MOE_MM_MID_NT1 :
                       nt == 2u ? DS4_CORE_MOE_K_MOE_MM_MID_NT2 :
                       nt == 8u ? DS4_CORE_MOE_K_MOE_MM_MID_NT8 : DS4_CORE_MOE_K_MOE_MM_MID;
    uint32_t limit_bits = 0;
    memcpy(&limit_bits, &swiglu_limit, sizeof(limit_bits));
    core_moe_mm_args args = { n_tokens, n_slots, n_out, in_dim, ff_dim, weight_type, row_bytes, list_cap,
                               expert_bytes, n_expert, tiles, 0, core_moe_mm_expert_major(),
                               core_moe_window_first(n_expert), limit_bits, 0.0f };
    const bool tails = core_moe_mm_tails(weight_type, nt);
    if (tails) args.tail_base = nt * 8u;
    uint32_t nax = core_moe_mm_nax(weight_type);
    ds4_core_bind b[9];
    if (n_tokens == 0 || n_slots == 0 || n_out < n_slots || row_bytes == 0 ||
        (weight_type != 8u && weight_type != 39u && weight_type != 14u && weight_type != 12u && weight_type != 10u && weight_type != 16u && weight_type != 2u) ||
        (in_dim % 64) != 0 || ff_dim == 0 || n_expert == 0 || n_expert > 512 ||
        !core_moe_bind_experts(&b[0], model_map, model_size, gate_offset, expert_bytes, n_expert, "moe gate experts") ||
        !core_moe_bind_experts(&b[1], model_map, model_size, up_offset, expert_bytes, n_expert, "moe up experts") ||
        !ds4_core_bind_tensor(&b[2], lists, (uint64_t)n_expert * list_cap * sizeof(int32_t), "moe lists") ||
        !ds4_core_bind_tensor(&b[3], counts, (uint64_t)n_expert * sizeof(int32_t), "moe counts") ||
        !ds4_core_bind_tensor(&b[4], x, (uint64_t)n_tokens * in_dim * sizeof(float), "moe input") ||
        ((!nax || write_all) && !ds4_core_bind_tensor(&b[5], mid, (uint64_t)n_tokens * n_out * ff_dim * sizeof(float), "moe mid"))) {
        return 0;
    }
    if (nax && !write_all) b[5] = b[4];
    const bool nax_fx = core_moe_mm_nax_fx(weight_type);
    const bool nax_comp = core_moe_mm_nax_comp(weight_type);
    if (nax && !nax_fx && !nax_comp) {
        const uint32_t preferred = nax == 64u && weight_type == 12u && n_tokens >= 128u &&
            core_moe_m5_ultra_tuning() ? 32u : nax;
        const uint32_t requested = (uint32_t)ds4_gpu_env_u64("DS4_QWEN4_MOE_MID_NAX_WIDTH", preferred, 32u, 64u);
        nax = requested == 32u || requested == 64u ? requested : preferred;
    }
    if (nax) {
        args.tail_base = 0;
        const uint64_t mid_count = (uint64_t)n_tokens * n_out * ff_dim;
        const uint32_t win_count = core_moe_window_count(n_expert);
        const int mid16_k = core_moe_nax16_mid_kernel(weight_type, write_all);
        if (!nax_comp && !nax_fx && mid16_k >= 0 && !core_moe_naxsg_pinned(weight_type) &&
            core_moe_auto_nax16_mid(weight_type, ff_dim, n_tokens, n_slots, win_count) &&
            core_moe_nax16_type_ok(weight_type, in_dim, ff_dim, b[0].off, false) &&
            core_moe_nax16_type_ok(weight_type, in_dim, ff_dim, b[1].off, false) &&
            (!write_all || (b[5].off & 15u) == 0u)) {
            ds4_gpu_tensor *xh_reg = (ds4_gpu_tensor *)ds4_core_mm_half_rows_of(x, (uint64_t)n_tokens * in_dim);
            ds4_core_bind x_src = b[4];
            int gather_k = DS4_CORE_MOE_K_MOE_NAX16_GATHER_F16;
            bool x_ok = (x_src.off & 15u) == 0u;
            if (xh_reg) {
                x_ok = ds4_core_bind_tensor(&x_src, xh_reg, (uint64_t)n_tokens * in_dim * sizeof(uint16_t),
                                            "moe input half") && (x_src.off & 15u) == 0u;
                gather_k = DS4_CORE_MOE_K_MOE_NAX16_GATHER_H16;
            }
            if (x_ok) {
                const uint64_t slots = (uint64_t)n_tokens * n_slots;
                const uint32_t max_tiles = (uint32_t)(slots / 16u) + win_count + 1u;
                const uint32_t down_cols = (in_dim + 63u) / 64u;
                ds4_gpu_tensor *xs = core_moe_nax_scratch(&g_core_moe_nax_sorted_x, &g_core_moe_nax_sorted_x_bytes,
                                                          slots * in_dim * sizeof(uint16_t));
                ds4_gpu_tensor *offs = core_moe_nax_scratch(&g_core_moe_nax_sorted_offs, &g_core_moe_nax_sorted_offs_bytes,
                                                            (uint64_t)n_expert * sizeof(uint32_t));
                ds4_gpu_tensor *ms = core_moe_nax_scratch(&g_core_moe_nax_sorted_mid, &g_core_moe_nax_sorted_mid_bytes,
                                                          slots * ff_dim * sizeof(uint16_t));
                ds4_gpu_tensor *tl = core_moe_nax_scratch(&g_core_moe_nax16_tiles, &g_core_moe_nax16_tiles_bytes,
                                                          (uint64_t)max_tiles * 16u);
                ds4_gpu_tensor *ind = core_moe_nax_scratch(&g_core_moe_nax16_indirect, &g_core_moe_nax16_indirect_bytes,
                                                           64u);
                ds4_gpu_tensor *mh = write_all
                    ? core_moe_nax_scratch(&g_core_moe_nax_half_mid, &g_core_moe_nax_half_mid_bytes,
                                           mid_count * sizeof(uint16_t))
                    : ms;
                if (!xs || !offs || !ms || !tl || !ind || !mh) return 0;
                const core_moe_nax16_tiles_args targs = {
                    n_expert, args.expert_first, win_count, 1u,
                    (ff_dim + 31u) / 32u, down_cols, max_tiles, 0u
                };
                ds4_core_bind tb[4], gb[4], mb16[8];
                tb[0] = b[3];
                if (!ds4_core_bind_tensor(&tb[1], offs, (uint64_t)n_expert * sizeof(uint32_t), "moe nax16 offs") ||
                    !ds4_core_bind_tensor(&tb[2], tl, (uint64_t)max_tiles * 16u, "moe nax16 tiles") ||
                    !ds4_core_bind_tensor(&tb[3], ind, 9u * sizeof(uint32_t), "moe nax16 indirect")) return 0;
                if (!core_moe_dispatch(DS4_CORE_MOE_K_MOE_NAX16_TILES, &targs, sizeof(targs), tb, 4,
                                       MTLSizeMake(1, 1, 1), MTLSizeMake(512, 1, 1), 0)) return 0;
                gb[0] = b[2];
                gb[1] = x_src;
                if (!ds4_core_bind_tensor(&gb[2], xs, slots * in_dim * sizeof(uint16_t), "moe nax16 sorted x")) return 0;
                gb[3] = tb[2];
                if (!core_moe_dispatch_indirect_mem(gather_k, &args, sizeof(args), gb, 4,
                                                    tb[3].buf, tb[3].off, MTLSizeMake(128, 1, 1), 0)) return 0;
                mb16[0] = b[0];
                mb16[1] = b[1];
                mb16[2] = b[2];
                mb16[3] = gb[2];
                mb16[4] = b[5];
                if (write_all) {
                    if (!ds4_core_bind_tensor(&mb16[5], mh, mid_count * sizeof(uint16_t), "moe mid half")) return 0;
                } else {
                    mb16[5] = b[5];
                }
                if (!ds4_core_bind_tensor(&mb16[6], ms, slots * ff_dim * sizeof(uint16_t), "moe nax16 sorted mid")) return 0;
                mb16[7] = tb[2];
                if (!core_moe_dispatch_indirect_mem(mid16_k, &args, sizeof(args), mb16, 8,
                                                    tb[3].buf, tb[3].off + 3u * sizeof(uint32_t),
                                                    MTLSizeMake(64, 1, 1), 2u * 64u * 72u * sizeof(uint16_t))) return 0;
                g_core_moe_nax16_mid_for = mid;
                g_core_moe_nax16_mid_rows = slots;
                g_core_moe_nax16_down_cols = down_cols;
                if (write_all) {
                    g_core_moe_nax_half_mid_for = mid;
                    g_core_moe_nax_half_mid_count = mid_count;
                }
                return 1;
            }
        }
        if (nax_comp) {
            ds4_gpu_tensor *mh = core_moe_nax_scratch(&g_core_moe_nax_half_mid, &g_core_moe_nax_half_mid_bytes, mid_count * sizeof(uint16_t));
            ds4_gpu_tensor *mr = core_moe_nax_scratch(&g_core_moe_nax_half_midr, &g_core_moe_nax_half_midr_bytes, mid_count * sizeof(uint16_t));
            if (!mh || !mr || !ds4_core_bind_tensor(&b[6], mh, mid_count * sizeof(uint16_t), "moe mid half") ||
                !ds4_core_bind_tensor(&b[7], mr, mid_count * sizeof(uint16_t), "moe mid residual")) return 0;
            g_core_moe_nax_half_mid_for = mid;
            g_core_moe_nax_half_mid_count = mid_count;
        } else if (nax_fx) {
            if (!ds4_core_bind_tensor(&b[6], mid, mid_count * sizeof(uint16_t), "moe mid")) return 0;
        } else {
            ds4_gpu_tensor *xh = (ds4_gpu_tensor *)ds4_core_mm_half_rows_of(x, (uint64_t)n_tokens * in_dim);
            if (!xh) xh = core_moe_nax_half_operand(&g_core_moe_nax_half_x, &g_core_moe_nax_half_x_bytes, x, (uint64_t)n_tokens * in_dim);
            if (!xh || !ds4_core_bind_tensor(&b[4], xh, (uint64_t)n_tokens * in_dim * sizeof(uint16_t), "moe input half")) return 0;
            if (write_all) {
                ds4_gpu_tensor *mh = core_moe_nax_scratch(&g_core_moe_nax_half_mid, &g_core_moe_nax_half_mid_bytes, mid_count * sizeof(uint16_t));
                if (!mh || !ds4_core_bind_tensor(&b[6], mh, mid_count * sizeof(uint16_t), "moe mid half")) return 0;
                g_core_moe_nax_half_mid_for = mid;
                g_core_moe_nax_half_mid_count = mid_count;
            } else {
                b[6] = b[4];
            }
        }
        if (!nax_comp && !nax_fx && ds4_gpu_env_bool("DS4_QWEN4_MOE_MID_NAXSG") != 0) {
            const uint64_t xs_rows = (uint64_t)n_tokens * n_slots + 64u * (uint64_t)n_expert;
            ds4_gpu_tensor *xs = core_moe_nax_scratch(&g_core_moe_nax_sorted_x, &g_core_moe_nax_sorted_x_bytes,
                                                   xs_rows * in_dim * sizeof(uint16_t));
            ds4_gpu_tensor *offs = core_moe_nax_scratch(&g_core_moe_nax_sorted_offs, &g_core_moe_nax_sorted_offs_bytes,
                                                     (uint64_t)n_expert * sizeof(uint32_t));
            ds4_core_bind gb[5];
            if (!xs || !offs) return 0;
            gb[0] = b[2]; gb[1] = b[3]; gb[2] = b[4];
            if (!ds4_core_bind_tensor(&gb[3], xs, xs_rows * in_dim * sizeof(uint16_t), "moe sorted rows") ||
                !ds4_core_bind_tensor(&gb[4], offs, (uint64_t)n_expert * sizeof(uint32_t), "moe sorted offsets")) return 0;
            if (!core_moe_dispatch(DS4_CORE_MOE_K_MOE_GATHER_SORTED, &args, sizeof(args), gb, 5,
                                MTLSizeMake((n_tokens + 63u) / 64u, n_expert, 1), MTLSizeMake(256, 1, 1), 0)) return 0;
            ds4_gpu_tensor *ms = core_moe_nax_scratch(&g_core_moe_nax_sorted_mid, &g_core_moe_nax_sorted_mid_bytes,
                                                   xs_rows * ff_dim * sizeof(uint16_t));
            if (!ms || !ds4_core_bind_tensor(&b[8], ms, xs_rows * ff_dim * sizeof(uint16_t), "moe sorted mid")) return 0;
            b[4] = gb[3];
            b[7] = gb[4];
            const uint64_t mid_rows = (uint64_t)n_tokens * n_slots;
            const int mid_env = ds4_gpu_env_bool("DS4_QWEN4_MOE_MID_ROUTED");
            const bool mid_iq2_enabled = (weight_type != 16u && weight_type != 10u) ||
                ds4_gpu_env_bool("DS4_CORE_MOE_ROUTED_IQ2") != 0;
            const bool mid_q4k_enabled = weight_type != 12u || core_moe_q4k_vec(weight_type);
            const uint32_t n_cols = ff_dim / 32u;
            uint32_t bm = (mid_env == 0 || !mid_iq2_enabled || !mid_q4k_enabled)
                ? 0u
                : core_moe_pick_routed_bm(mid_rows, n_expert, in_dim, n_cols);
            if (mid_env > 0 && bm == 0u && (in_dim % 64u) == 0u) bm = 64u;
            if (bm && core_moe_routed_type_ok(weight_type, in_dim, ff_dim, b[0].off, bm, true) &&
                core_moe_routed_type_ok(weight_type, in_dim, ff_dim, b[1].off, bm, true) &&
                n_expert <= 1024u) {
                const uint32_t max_tiles = (uint32_t)((mid_rows + bm - 1u) / bm) + n_expert;
                id<MTLComputePipelineState> pt = core_moe_routed_tiles_pipe(bm);
                id<MTLComputePipelineState> pm = core_moe_routed_mid_pipe(weight_type, bm, write_all);
                ds4_gpu_tensor *tl = core_moe_nax_scratch(&g_core_moe_routed_tiles, &g_core_moe_routed_tiles_bytes, (uint64_t)max_tiles * 16u);
                ds4_gpu_tensor *tc = core_moe_nax_scratch(&g_core_moe_routed_tile_count, &g_core_moe_routed_tile_count_bytes, 16u);
                if (pt && pm && tl && tc) {
                    ds4_core_bind tb[4], rb[11];
                    tb[0] = b[3]; tb[1] = b[7];
                    if (!ds4_core_bind_tensor(&tb[2], tl, (uint64_t)max_tiles * 16u, "routed tiles") ||
                        !ds4_core_bind_tensor(&tb[3], tc, 16u, "routed tile count")) return 0;
                    if (!ds4_core_dispatch_pipe(pt, "qwen4 routed tiles", &args, sizeof(args), tb, 4, MTLSizeMake(1, 1, 1), MTLSizeMake(1024, 1, 1))) return 0;
                    for (int i = 0; i < 9; i++) rb[i] = b[i];
                    rb[9] = tb[2]; rb[10] = tb[3];
                    if (!ds4_core_dispatch_pipe(pm, "qwen4 routed gate/up", &args, sizeof(args), rb, 11,
                                                core_moe_routed_grid(bm, n_cols, max_tiles), core_moe_routed_tptg(bm))) return 0;
                    g_core_moe_nax_sorted_mid_for = mid;
                    g_core_moe_nax_sorted_mid_rows = xs_rows;
                    return 1;
                }
            }
            if (!write_all) {
                ds4_gpu_tensor *mh = core_moe_nax_scratch(&g_core_moe_nax_half_mid, &g_core_moe_nax_half_mid_bytes, mid_count * sizeof(uint16_t));
                if (!mh || !ds4_core_bind_tensor(&b[5], mid, mid_count * sizeof(float), "moe mid") ||
                    !ds4_core_bind_tensor(&b[6], mh, mid_count * sizeof(uint16_t), "moe mid half")) return 0;
                g_core_moe_nax_half_mid_for = mid;
                g_core_moe_nax_half_mid_count = mid_count;
            }
            const int pair_env = ds4_gpu_env_bool("DS4_QWEN4_MOE_MID_PAIR");
            const bool naxsg_db_iq2 = ds4_gpu_env_bool("DS4_CORE_MOE_NAXSG_DB_IQ2") != 0;
            if (naxsg_db_iq2 && (weight_type == 16u || weight_type == 10u) && in_dim % 64u == 0u && ff_dim % 4u == 0u &&
                pair_env != 0) {
                const int k = weight_type == 16u ? DS4_CORE_MOE_K_MOE_MM_MID_NAXSG_PAIR_ALL_IQ2
                                                 : DS4_CORE_MOE_K_MOE_MM_MID_NAXSG_PAIR_ALL_Q2K;
                if (!core_moe_dispatch(k, &args, sizeof(args), b, 9,
                                    core_moe_mm_grid((ff_dim + 31u) / 32u, n_expert, tiles, args.expert_major),
                                    MTLSizeMake(128, 1, 1), 2u * 64u * 72u * 2u)) return 0;
                g_core_moe_nax_sorted_mid_for = mid;
                g_core_moe_nax_sorted_mid_rows = xs_rows;
                return 1;
            }
            if (core_moe_q4k_vec(weight_type) && in_dim % 64u == 0u && ff_dim % 4u == 0u &&
                (pair_env >= 0 ? pair_env != 0 : ds4_gpu_device_name_contains("M5 Ultra") && ff_dim >= 1024u)) {
                if (!core_moe_dispatch(DS4_CORE_MOE_K_MOE_MM_MID_NAXSG_PAIR_ALL, &args, sizeof(args), b, 9,
                                    core_moe_mm_grid((ff_dim + 31u) / 32u, n_expert, tiles, args.expert_major),
                                    MTLSizeMake(128, 1, 1), 2u * 64u * 72u * 2u)) return 0;
                g_core_moe_nax_sorted_mid_for = mid;
                g_core_moe_nax_sorted_mid_rows = xs_rows;
                return 1;
            }
            if (!core_moe_dispatch(core_moe_q4k_vec(weight_type) ? DS4_CORE_MOE_K_MOE_MM_MID_NAXSG_Q4KV : DS4_CORE_MOE_K_MOE_MM_MID_NAXSG,
                                &args, sizeof(args), b, 9,
                                core_moe_mm_grid((ff_dim + 31u) / 32u, n_expert, tiles, args.expert_major),
                                MTLSizeMake(64, 1, 1), 8192u)) return 0;
            g_core_moe_nax_sorted_mid_for = mid;
            g_core_moe_nax_sorted_mid_rows = xs_rows;
            return 1;
        }
        const bool nax_tails = nax == 64u && core_moe_mm_tails(weight_type, 8u);
        if (nax_tails) args.tail_base = 64u;
        const int nax_mid = nax_comp ? (nax == 64u ? DS4_CORE_MOE_K_MOE_MM_MID_NAXC64 : DS4_CORE_MOE_K_MOE_MM_MID_NAXC)
                          : nax_fx ? (nax == 64u ? DS4_CORE_MOE_K_MOE_MM_MID_NAXF64 : DS4_CORE_MOE_K_MOE_MM_MID_NAXF)
                          : (nax == 64u ? DS4_CORE_MOE_K_MOE_MM_MID_NAX64 : DS4_CORE_MOE_K_MOE_MM_MID_NAX);
        const int nax_mid_tail = nax_comp ? DS4_CORE_MOE_K_MOE_MM_MID_NAXC : nax_fx ? DS4_CORE_MOE_K_MOE_MM_MID_NAXF : DS4_CORE_MOE_K_MOE_MM_MID_NAX;
        if (!core_moe_dispatch(nax_mid, &args, sizeof(args), b, nax_comp ? 8 : 7,
                            core_moe_mm_grid((ff_dim + 63u) / 64u, n_expert, tiles, args.expert_major),
                            MTLSizeMake(128, 1, 1), nax == 64u ? 16384u : nax_fx || nax_comp ? 12288u : 10240u)) return 0;
        if (!nax_tails) return 1;
        args.tiles_per_launch = 1;
        return core_moe_dispatch(nax_mid_tail, &args, sizeof(args), b, nax_comp ? 8 : 7,
                              core_moe_mm_grid((ff_dim + 63u) / 64u, n_expert, 1, args.expert_major),
                              MTLSizeMake(128, 1, 1), nax_fx || nax_comp ? 12288u : 10240u);
    }
    if (!core_moe_dispatch(kernel, &args, sizeof(args), b, 6,
                          core_moe_mm_grid((ff_dim + 31u) / 32u, n_expert, tiles, args.expert_major),
                          MTLSizeMake(128, 1, 1), 0)) return 0;
    if (tails) {
        const MTLSize tail_grid = MTLSizeMake((ff_dim + 31u) / 32u, n_expert, 1);
        if (!core_moe_dispatch(DS4_CORE_MOE_K_MOE_MM_MID_NT1, &args, sizeof(args), b, 6, tail_grid, MTLSizeMake(128, 1, 1), 0)) return 0;
        if (nt > 2u && !core_moe_dispatch(DS4_CORE_MOE_K_MOE_MM_MID_NT2, &args, sizeof(args), b, 6, tail_grid, MTLSizeMake(128, 1, 1), 0)) return 0;
        if (nt > 4u && !core_moe_dispatch(DS4_CORE_MOE_K_MOE_MM_MID, &args, sizeof(args), b, 6, tail_grid, MTLSizeMake(128, 1, 1), 0)) return 0;
    }
    return 1;
}

static int core_moe_mm_down_impl(
        ds4_gpu_tensor *part, const ds4_gpu_tensor *mid, const ds4_gpu_tensor *lists, const ds4_gpu_tensor *counts,
        const void *model_map, uint64_t model_size, uint64_t down_offset,
        uint32_t weight_type, uint32_t n_expert, uint32_t n_tokens, uint32_t n_slots, uint32_t n_out,
        uint32_t ff_dim, uint32_t out_dim, uint32_t list_cap,
        const ds4_gpu_tensor *weights_bf16, bool *wrote_pbf16) {
    if (wrote_pbf16) *wrote_pbf16 = false;
    const uint32_t weight_dim = weight_type == 10u ? (ff_dim + 255u) / 256u * 256u : ff_dim;
    const uint32_t row_bytes = core_moe_expert_row_bytes(weight_type, weight_dim);
    const uint64_t expert_bytes = (uint64_t)row_bytes * out_dim;
    const uint32_t tiles = core_moe_mm_tiles(n_tokens, false);
    const uint32_t nt = core_moe_mm_nt(n_tokens, weight_type, "DS4_QWEN4_MOE_DOWN_NT");
    const int kernel = nt == 1u ? DS4_CORE_MOE_K_MOE_MM_DOWN_NT1 :
                       nt == 2u ? DS4_CORE_MOE_K_MOE_MM_DOWN_NT2 :
                       nt == 8u ? DS4_CORE_MOE_K_MOE_MM_DOWN_NT8 : DS4_CORE_MOE_K_MOE_MM_DOWN;
    core_moe_mm_args args = { n_tokens, n_slots, n_out, ff_dim, out_dim, weight_type, row_bytes, list_cap,
                               expert_bytes, n_expert, tiles, 0, core_moe_mm_expert_major(),
                               core_moe_window_first(n_expert), 0, 0.0f };
    const bool tails = core_moe_mm_tails(weight_type, nt);
    if (tails) args.tail_base = nt * 8u;
    const bool sorted_ready = g_core_moe_nax16_mid_for == mid || g_core_moe_nax_sorted_mid_for == mid;
    ds4_core_bind b[6];
    if (n_tokens == 0 || n_slots == 0 || n_out < n_slots || row_bytes == 0 ||
        (weight_type != 8u && weight_type != 39u && weight_type != 14u && weight_type != 12u && weight_type != 10u && weight_type != 16u && weight_type != 2u) ||
        (ff_dim % 64) != 0 || out_dim == 0 || n_expert == 0 || n_expert > 512 ||
        !core_moe_bind_experts(&b[0], model_map, model_size, down_offset, expert_bytes, n_expert, "moe down experts") ||
        !ds4_core_bind_tensor(&b[1], lists, (uint64_t)n_expert * list_cap * sizeof(int32_t), "moe lists") ||
        !ds4_core_bind_tensor(&b[2], counts, (uint64_t)n_expert * sizeof(int32_t), "moe counts") ||
        (!sorted_ready && !ds4_core_bind_tensor(&b[3], mid, (uint64_t)n_tokens * n_out * ff_dim * sizeof(float), "moe mid")) ||
        !ds4_core_bind_tensor(&b[4], part, (uint64_t)n_tokens * n_out * out_dim * (weights_bf16 ? sizeof(uint16_t) : sizeof(float)), "moe partial")) {
        return 0;
    }
    if (sorted_ready && !ds4_core_bind_tensor(&b[3], mid, sizeof(float), "moe mid")) b[3] = b[1];
    const uint32_t nax = core_moe_mm_nax(weight_type);
    const bool nax_fx = core_moe_mm_nax_fx(weight_type);
    bool nax_comp = core_moe_mm_nax_comp(weight_type);
    if (g_core_moe_nax16_mid_for == mid) {
        const uint64_t rows16 = g_core_moe_nax16_mid_rows;
        const uint32_t prev_cols = g_core_moe_nax16_down_cols;
        g_core_moe_nax16_mid_for = NULL;
        const int down16_k = core_moe_nax16_down_kernel(weight_type);
        if (nax && !nax_comp && !nax_fx && down16_k >= 0 && !core_moe_naxsg_pinned(weight_type) &&
            g_core_moe_nax_sorted_mid && g_core_moe_nax_sorted_offs &&
            g_core_moe_nax16_tiles && g_core_moe_nax16_indirect &&
            (b[4].off & 15u) == 0u &&
            core_moe_nax16_type_ok(weight_type, ff_dim, out_dim, b[0].off, true)) {
            args.tail_base = 0;
            g_core_moe_nax_half_mid_for = NULL;
            g_core_moe_nax_half_mid_count = 0;
            const uint32_t want_cols = (out_dim + 63u) / 64u;
            ds4_core_bind tb[4], db16[5];
            tb[0] = b[2];
            if (!ds4_core_bind_tensor(&tb[1], g_core_moe_nax_sorted_offs, (uint64_t)n_expert * sizeof(uint32_t),
                                      "moe nax16 offs") ||
                !ds4_core_bind_tensor(&tb[2], g_core_moe_nax16_tiles, g_core_moe_nax16_tiles_bytes,
                                      "moe nax16 tiles") ||
                !ds4_core_bind_tensor(&tb[3], g_core_moe_nax16_indirect, 9u * sizeof(uint32_t),
                                      "moe nax16 indirect")) return 0;
            if (want_cols != prev_cols) {
                const core_moe_nax16_tiles_args uargs = {
                    n_expert, args.expert_first, core_moe_window_count(n_expert), 1u,
                    0u, want_cols, 0u, 1u
                };
                if (!core_moe_dispatch(DS4_CORE_MOE_K_MOE_NAX16_TILES, &uargs, sizeof(uargs), tb, 4,
                                       MTLSizeMake(1, 1, 1), MTLSizeMake(32, 1, 1), 0)) return 0;
            }
            db16[0] = b[0];
            db16[1] = b[1];
            if (!ds4_core_bind_tensor(&db16[2], g_core_moe_nax_sorted_mid, rows16 * ff_dim * sizeof(uint16_t),
                                      "moe nax16 sorted mid")) return 0;
            db16[3] = b[4];
            db16[4] = tb[2];
            return core_moe_dispatch_indirect_mem(down16_k, &args, sizeof(args), db16, 5,
                                                  tb[3].buf, tb[3].off + 6u * sizeof(uint32_t),
                                                  MTLSizeMake(64, 1, 1), 2u * 64u * 72u * sizeof(uint16_t));
        }
    }
    if (nax && !nax_comp && !nax_fx && g_core_moe_nax_sorted_mid_for == mid && g_core_moe_nax_sorted_mid &&
        g_core_moe_nax_sorted_offs && ds4_gpu_env_bool("DS4_QWEN4_MOE_DOWN_NAXSG") != 0) {
        ds4_core_bind db[6];
        db[0] = b[0]; db[1] = b[1]; db[2] = b[2]; db[4] = b[4];
        const uint64_t rows = g_core_moe_nax_sorted_mid_rows;
        g_core_moe_nax_sorted_mid_for = NULL;
        if (!ds4_core_bind_tensor(&db[3], g_core_moe_nax_sorted_mid, rows * ff_dim * sizeof(uint16_t), "moe sorted mid") ||
            !ds4_core_bind_tensor(&db[5], g_core_moe_nax_sorted_offs, (uint64_t)n_expert * sizeof(uint32_t), "moe sorted offsets")) return 0;
        args.tail_base = 0;
        g_core_moe_nax_half_mid_for = NULL;
        g_core_moe_nax_half_mid_count = 0;
        const uint64_t rows_routed = (uint64_t)n_tokens * n_slots;
        const int routed_env = ds4_gpu_env_bool("DS4_QWEN4_MOE_DOWN_ROUTED");
        const bool down_iq2_enabled = (weight_type != 16u && weight_type != 10u) ||
            ds4_gpu_env_bool("DS4_CORE_MOE_ROUTED_IQ2") != 0;
        const bool down_q4k_enabled = weight_type != 12u || core_moe_q4k_vec(weight_type);
        const uint32_t n_cols = out_dim / 64u;
        uint32_t bm = (routed_env == 0 || !down_iq2_enabled || !down_q4k_enabled || (out_dim % 64u) != 0u)
            ? 0u
            : core_moe_pick_routed_bm(rows_routed, n_expert, ff_dim, n_cols);
        if (routed_env > 0 && bm == 0u && (ff_dim % 64u) == 0u && (out_dim % 64u) == 0u) bm = 64u;
        if (bm && core_moe_routed_type_ok(weight_type, ff_dim, out_dim, db[0].off, bm, false) &&
            n_expert <= 1024u) {
            const uint32_t max_tiles = (uint32_t)((rows_routed + bm - 1u) / bm) + n_expert;
            ds4_core_bind wb;
            const bool want_wbf16 = weights_bf16 != NULL && wrote_pbf16 != NULL &&
                n_out == n_slots && (db[4].off & 7u) == 0u &&
                ds4_core_bind_tensor(&wb, weights_bf16, rows_routed * sizeof(float), "routed weights");
            id<MTLComputePipelineState> pt = core_moe_routed_tiles_pipe(bm);
            id<MTLComputePipelineState> pd = core_moe_routed_down_pipe(weight_type, bm, false, want_wbf16);
            ds4_gpu_tensor *tl = core_moe_nax_scratch(&g_core_moe_routed_tiles, &g_core_moe_routed_tiles_bytes, (uint64_t)max_tiles * 16u);
            ds4_gpu_tensor *tc = core_moe_nax_scratch(&g_core_moe_routed_tile_count, &g_core_moe_routed_tile_count_bytes, 16u);
            if (pt && pd && tl && tc) {
                ds4_core_bind tb[4], rb[9];
                tb[0] = db[2]; tb[1] = db[5];
                if (!ds4_core_bind_tensor(&tb[2], tl, (uint64_t)max_tiles * 16u, "routed tiles") ||
                    !ds4_core_bind_tensor(&tb[3], tc, 16u, "routed tile count")) return 0;
                if (!ds4_core_dispatch_pipe(pt, "qwen4 routed tiles", &args, sizeof(args), tb, 4, MTLSizeMake(1, 1, 1), MTLSizeMake(1024, 1, 1))) return 0;
                for (int i = 0; i < 6; i++) rb[i] = db[i];
                rb[6] = tb[2]; rb[7] = tb[3];
                if (want_wbf16) rb[8] = wb;
                if (!ds4_core_dispatch_pipe(pd, "qwen4 routed down", &args, sizeof(args), rb, want_wbf16 ? 9 : 8,
                                            core_moe_routed_grid(bm, n_cols, max_tiles), core_moe_routed_tptg(bm))) return 0;
                if (want_wbf16) *wrote_pbf16 = true;
                return 1;
            }
        }
        if (weights_bf16 && !ds4_core_bind_tensor(&db[4], part, (uint64_t)n_tokens * n_out * out_dim * sizeof(float), "moe partial")) return 0;
        const bool db_mxfp4 = weight_type == 39u &&
            (!ds4_gpu_device_name_contains("M5 Ultra") || (uint64_t)n_tokens * n_slots >= 120ull * n_expert);
        const bool db_iq2 = (weight_type == 16u || weight_type == 10u) &&
            ds4_gpu_env_bool("DS4_CORE_MOE_NAXSG_DB_IQ2") != 0;
        if ((core_moe_q4k_vec(weight_type) || db_mxfp4 || db_iq2) && ff_dim % 64u == 0u && out_dim % 4u == 0u &&
            ds4_gpu_env_bool("DS4_QWEN4_MOE_DOWN_DB") != 0) {
            const int k = weight_type == 39u ? DS4_CORE_MOE_K_MOE_MM_DOWN_NAXSG_DB_MXFP4
                        : weight_type == 16u ? DS4_CORE_MOE_K_MOE_MM_DOWN_NAXSG_DB_IQ2
                        : weight_type == 10u ? DS4_CORE_MOE_K_MOE_MM_DOWN_NAXSG_DB_Q2K
                        : DS4_CORE_MOE_K_MOE_MM_DOWN_NAXSG_DB;
            return core_moe_dispatch(k, &args, sizeof(args), db, 6,
                                  core_moe_mm_grid((out_dim + 63u) / 64u, n_expert, tiles, args.expert_major),
                                  MTLSizeMake(128, 1, 1), 2u * 64u * 72u * 2u);
        }
        return core_moe_dispatch(core_moe_q4k_vec(weight_type) ? DS4_CORE_MOE_K_MOE_MM_DOWN_NAXSG_Q4KV : DS4_CORE_MOE_K_MOE_MM_DOWN_NAXSG,
                              &args, sizeof(args), db, 6,
                              core_moe_mm_grid((out_dim + 63u) / 64u, n_expert, tiles, args.expert_major),
                              MTLSizeMake(128, 1, 1), 16384u);
    }
    if (nax) {
        if (weights_bf16 && !ds4_core_bind_tensor(&b[4], part, (uint64_t)n_tokens * n_out * out_dim * sizeof(float), "moe partial")) return 0;
        args.tail_base = 0;
        const uint64_t mid_count = (uint64_t)n_tokens * n_out * ff_dim;
        if (nax_comp) {
            if (g_core_moe_nax_half_mid_for == mid && g_core_moe_nax_half_mid_count == mid_count &&
                g_core_moe_nax_half_mid && g_core_moe_nax_half_midr) {
                if (!ds4_core_bind_tensor(&b[3], g_core_moe_nax_half_mid, mid_count * sizeof(uint16_t), "moe mid half") ||
                    !ds4_core_bind_tensor(&b[5], g_core_moe_nax_half_midr, mid_count * sizeof(uint16_t), "moe mid residual")) return 0;
                g_core_moe_nax_half_mid_for = NULL;
                g_core_moe_nax_half_mid_count = 0;
            } else {
                nax_comp = false;
            }
        }
        if (!nax_comp && !nax_fx) {
            ds4_gpu_tensor *mh = g_core_moe_nax_half_mid_for == mid && g_core_moe_nax_half_mid_count == mid_count && g_core_moe_nax_half_mid
                                 ? g_core_moe_nax_half_mid
                                 : core_moe_nax_half_operand(&g_core_moe_nax_half_mid, &g_core_moe_nax_half_mid_bytes, mid, mid_count);
            g_core_moe_nax_half_mid_for = NULL;
            g_core_moe_nax_half_mid_count = 0;
            if (!mh || !ds4_core_bind_tensor(&b[3], mh, mid_count * sizeof(uint16_t), "moe mid half")) return 0;
        }
        const bool nax_tails = nax == 64u && core_moe_mm_tails(weight_type, 8u);
        if (nax_tails) args.tail_base = 64u;
        const int nax_down = nax_comp ? (nax == 64u ? DS4_CORE_MOE_K_MOE_MM_DOWN_NAXC64 : DS4_CORE_MOE_K_MOE_MM_DOWN_NAXC)
                           : nax_fx ? (nax == 64u ? DS4_CORE_MOE_K_MOE_MM_DOWN_NAXF64 : DS4_CORE_MOE_K_MOE_MM_DOWN_NAXF)
                           : (nax == 64u ? DS4_CORE_MOE_K_MOE_MM_DOWN_NAX64 : DS4_CORE_MOE_K_MOE_MM_DOWN_NAX);
        const int nax_down_tail = nax_comp ? DS4_CORE_MOE_K_MOE_MM_DOWN_NAXC : nax_fx ? DS4_CORE_MOE_K_MOE_MM_DOWN_NAXF : DS4_CORE_MOE_K_MOE_MM_DOWN_NAX;
        if (!core_moe_dispatch(nax_down, &args, sizeof(args), b, nax_comp ? 6 : 5,
                            core_moe_mm_grid((out_dim + 63u) / 64u, n_expert, tiles, args.expert_major),
                            MTLSizeMake(128, 1, 1), nax == 64u ? 16384u : 8192u)) return 0;
        if (!nax_tails) return 1;
        args.tiles_per_launch = 1;
        return core_moe_dispatch(nax_down_tail, &args, sizeof(args), b, nax_comp ? 6 : 5,
                              core_moe_mm_grid((out_dim + 63u) / 64u, n_expert, 1, args.expert_major),
                              MTLSizeMake(128, 1, 1), 8192u);
    }
    if (weights_bf16 && !ds4_core_bind_tensor(&b[4], part, (uint64_t)n_tokens * n_out * out_dim * sizeof(float), "moe partial")) return 0;
    if (!core_moe_dispatch(kernel, &args, sizeof(args), b, 5,
                          core_moe_mm_grid((out_dim + 31u) / 32u, n_expert, tiles, args.expert_major),
                          MTLSizeMake(128, 1, 1), 0)) return 0;
    if (tails) {
        const MTLSize tail_grid = MTLSizeMake((out_dim + 31u) / 32u, n_expert, 1);
        if (!core_moe_dispatch(DS4_CORE_MOE_K_MOE_MM_DOWN_NT1, &args, sizeof(args), b, 5, tail_grid, MTLSizeMake(128, 1, 1), 0)) return 0;
        if (nt > 2u && !core_moe_dispatch(DS4_CORE_MOE_K_MOE_MM_DOWN_NT2, &args, sizeof(args), b, 5, tail_grid, MTLSizeMake(128, 1, 1), 0)) return 0;
        if (nt > 4u && !core_moe_dispatch(DS4_CORE_MOE_K_MOE_MM_DOWN, &args, sizeof(args), b, 5, tail_grid, MTLSizeMake(128, 1, 1), 0)) return 0;
    }
    return 1;
}

int ds4_gpu_core_moe_mm_down_tensor(
        ds4_gpu_tensor *part, const ds4_gpu_tensor *mid, const ds4_gpu_tensor *lists, const ds4_gpu_tensor *counts,
        const void *model_map, uint64_t model_size, uint64_t down_offset,
        uint32_t weight_type, uint32_t n_expert, uint32_t n_tokens, uint32_t n_slots, uint32_t n_out,
        uint32_t ff_dim, uint32_t out_dim, uint32_t list_cap) {
    return core_moe_mm_down_impl(part, mid, lists, counts, model_map, model_size, down_offset,
                                 weight_type, n_expert, n_tokens, n_slots, n_out, ff_dim, out_dim, list_cap,
                                 NULL, NULL);
}

int ds4_gpu_core_moe_mv_mid_tensor(
        ds4_gpu_tensor *mid, const ds4_gpu_tensor *x, const ds4_gpu_tensor *selected,
        const void *model_map, uint64_t model_size, uint64_t gate_offset, uint64_t up_offset,
        uint32_t weight_type, uint32_t n_total_expert, uint32_t n_tokens, uint32_t n_slots,
        uint32_t in_dim, uint32_t ff_dim,
        uint64_t shared_gate_offset, uint64_t shared_up_offset, uint32_t shared_type) {
    const uint32_t row_bytes = core_moe_expert_row_bytes(weight_type, in_dim);
    const uint64_t expert_bytes = (uint64_t)row_bytes * ff_dim;
    const bool has_shared = shared_type != UINT32_MAX;
    const uint32_t sh_row_bytes = has_shared ? core_moe_expert_row_bytes(shared_type, in_dim) : 0u;
    const uint32_t n_out = n_slots + (has_shared ? 1u : 0u);
    const uint64_t shared_bytes = (uint64_t)sh_row_bytes * ff_dim;
    core_moe_mv_args args = { n_tokens, n_slots, in_dim, ff_dim, weight_type, row_bytes, expert_bytes,
                            has_shared ? 1u : 0u, has_shared ? shared_type : 0u, sh_row_bytes, n_total_expert, 0u,
                            core_moe_window_first(n_total_expert), core_moe_shared_rows(has_shared, n_tokens), 0u, 0.0f, 0u };
    ds4_core_bind b[7];
    if (n_tokens == 0 || n_slots == 0 || row_bytes == 0 || ff_dim == 0 || (has_shared && sh_row_bytes == 0) ||
        !core_moe_bind_experts(&b[0], model_map, model_size, gate_offset, expert_bytes, n_total_expert, "moe gate experts") ||
        !core_moe_bind_experts(&b[1], model_map, model_size, up_offset, expert_bytes, n_total_expert, "moe up experts") ||
        !ds4_core_bind_tensor(&b[2], selected, (uint64_t)n_tokens * n_slots * sizeof(int32_t), "moe selected") ||
        !ds4_core_bind_tensor(&b[3], x, (uint64_t)n_tokens * in_dim * sizeof(float), "moe input") ||
        !ds4_core_bind_tensor(&b[4], mid, (uint64_t)n_tokens * n_out * ff_dim * sizeof(float), "moe mid")) {
        return 0;
    }
    if (has_shared) {
        if (!ds4_core_bind_weight(&b[5], model_map, model_size, shared_gate_offset, shared_bytes, "shared gate") ||
            !ds4_core_bind_weight(&b[6], model_map, model_size, shared_up_offset, shared_bytes, "shared up")) {
            return 0;
        }
    } else {
        b[5] = b[0];
        b[6] = b[1];
    }
    const bool q4k = weight_type == 12u && getenv("DS4_QWEN4_NO_Q4K_MID") == NULL;
    const bool rows = q4k && core_moe_routed_rows(n_tokens);
    const uint32_t geometry_rows = rows ? 1u : n_tokens;
    const bool m3_ultra = q4k && ds4_gpu_device_name_contains("M3 Ultra");
    const bool m5_single = q4k && (geometry_rows <= 2u || geometry_rows <= g_verify_rows_exact) &&
        ds4_gpu_device_is_m5_apple_silicon();
    const uint32_t default_nr = (m3_ultra && geometry_rows <= 2u) || m5_single ? 1u : 2u;
    const bool specialize = !q4k && core_moe_mv_specialize(weight_type);
    const uint64_t nr_env = q4k ?
        ds4_gpu_env_u64("DS4_QWEN4_Q4K_MID_NR", default_nr, 1u, UINT64_MAX) :
        (specialize ? core_moe_mv_rows_for(weight_type) : 2u);
    const uint32_t nr = nr_env >= 1u && nr_env <= (q4k ? 2u : 4u) ? (uint32_t)nr_env : default_nr;
    const uint32_t default_nsg = nr != 1u ? 2u : m3_ultra ? 8u : m5_single ? 4u : 2u;
    const uint32_t nsg = q4k ?
        (uint32_t)ds4_gpu_env_u64("DS4_QWEN4_Q4K_MID_NSG", default_nsg, 1u, 8u) :
        (specialize ? core_moe_mv_groups(weight_type) : 4u);
    const uint32_t rows_per_tg = nr * nsg;
    if (core_moe_iq2_tg(weight_type)) {
        const uint32_t inr = core_moe_iq2_nr("DS4_CORE_MOE_IQ2_MID_NR", 4u);
        const int ik = inr == 4u ? DS4_CORE_MOE_K_MV_MID_IQ2XXS_NR4 :
                       inr == 2u ? DS4_CORE_MOE_K_MV_MID_IQ2XXS_NR2 : DS4_CORE_MOE_K_MV_MID_IQ2XXS;
        return core_moe_iq2_dispatch("mid", ik, inr,
                                     &args, sizeof(args), b, 7, ff_dim, n_out, n_tokens);
    }
    const int kernel = !q4k ? DS4_CORE_MOE_K_MV_MID :
        core_moe_walk() ? (nr == 1u ? DS4_CORE_MOE_K_MV_WALK_MID_Q4K_NR1 : DS4_CORE_MOE_K_MV_WALK_MID_Q4K) :
        nr == 1u ? DS4_CORE_MOE_K_MV_MID_Q4K_NR1 : DS4_CORE_MOE_K_MV_MID_Q4K;
    return core_moe_dispatch(kernel, &args, sizeof(args), b, 7,
                          core_moe_mv_grid(&args, rows, (ff_dim + rows_per_tg - 1) / rows_per_tg, n_out),
                          MTLSizeMake(32u * nsg, 1, 1), 0);
}


int ds4_gpu_core_moe_mv_mid_relu2_tensor(
        ds4_gpu_tensor *mid, const ds4_gpu_tensor *x, const ds4_gpu_tensor *selected,
        const void *model_map, uint64_t model_size, uint64_t up_offset,
        uint32_t weight_type, uint32_t n_total_expert, uint32_t n_tokens, uint32_t n_slots,
        uint32_t in_dim, uint32_t ff_dim, float clamp_scale) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    const uint32_t row_bytes = core_moe_expert_row_bytes(weight_type, in_dim);
    const uint64_t expert_bytes = (uint64_t)row_bytes * ff_dim;
    if (n_tokens == 0 || n_slots == 0 || row_bytes == 0 || ff_dim == 0 || clamp_scale <= 1.0e-6f) return 0;
    core_moe_mv_args args = { n_tokens, n_slots, in_dim, ff_dim, weight_type, row_bytes, expert_bytes,
                            0u, 0u, 0u, n_total_expert, 0u,
                            core_moe_window_first(n_total_expert), 0u, 0u,
                            clamp_scale, 0u };
    ds4_core_bind b[4];
    if (!core_moe_bind_experts(&b[0], model_map, model_size, up_offset, expert_bytes, n_total_expert,
                               "moe relu2 up experts") ||
        !ds4_core_bind_tensor(&b[1], selected, (uint64_t)n_tokens * n_slots * sizeof(int32_t),
                              "moe selected") ||
        !ds4_core_bind_tensor(&b[2], x, (uint64_t)n_tokens * in_dim * sizeof(float), "moe input") ||
        !ds4_core_bind_tensor(&b[3], mid, (uint64_t)n_tokens * n_slots * ff_dim * sizeof(float),
                              "moe mid")) return 0;
    const bool specialize = core_moe_mv_specialize(weight_type);
    const uint32_t nr = specialize ? core_moe_mv_rows_for(weight_type) : 2u;
    const uint32_t nsg = specialize ? core_moe_mv_groups(weight_type) : 4u;
    const uint32_t rows_per_tg = nr * nsg;
    return core_moe_dispatch(DS4_CORE_MOE_K_MV_MID_RELU2, &args, sizeof(args), b, 4,
                             MTLSizeMake((ff_dim + rows_per_tg - 1) / rows_per_tg, n_slots, n_tokens),
                             MTLSizeMake(32u * nsg, 1, 1), 0);
}

static bool core_moe_mv_down_prefetch(uint32_t weight_type, uint32_t ff_dim) {
    const int override = ds4_gpu_env_bool("DS4_QWEN4_MOE_DOWN_PREFETCH");
    return weight_type == 39u && (ff_dim % 32u) == 0 &&
        (override >= 0 ? override > 0 : ds4_gpu_device_is_m5_apple_silicon());
}

int ds4_gpu_core_moe_mv_down_tensor(
        ds4_gpu_tensor *part, const ds4_gpu_tensor *mid, const ds4_gpu_tensor *selected,
        const void *model_map, uint64_t model_size, uint64_t down_offset,
        uint32_t weight_type, uint32_t n_total_expert, uint32_t n_tokens, uint32_t n_slots,
        uint32_t ff_dim, uint32_t out_dim,
        uint64_t shared_down_offset, uint32_t shared_type) {
    const uint32_t weight_dim = weight_type == 10u ? (ff_dim + 255u) / 256u * 256u : ff_dim;
    const uint32_t row_bytes = core_moe_expert_row_bytes(weight_type, weight_dim);
    const uint64_t expert_bytes = (uint64_t)row_bytes * out_dim;
    const bool has_shared = shared_type != UINT32_MAX;
    const uint32_t sh_row_bytes = has_shared ? core_moe_expert_row_bytes(shared_type, ff_dim) : 0u;
    const uint32_t n_out = n_slots + (has_shared ? 1u : 0u);
    const uint64_t shared_bytes = (uint64_t)sh_row_bytes * out_dim;
    core_moe_mv_args args = { n_tokens, n_slots, ff_dim, out_dim, weight_type, row_bytes, expert_bytes,
                            has_shared ? 1u : 0u, has_shared ? shared_type : 0u, sh_row_bytes, 0u, 0u,
                            core_moe_window_first(n_total_expert), core_moe_shared_rows(has_shared, n_tokens), 0u, 0.0f, 0u };
    ds4_core_bind b[5];
    if (n_tokens == 0 || n_slots == 0 || row_bytes == 0 || (ff_dim % 32u) != 0 ||
        out_dim == 0 || (has_shared && sh_row_bytes == 0) ||
        !core_moe_bind_experts(&b[0], model_map, model_size, down_offset, expert_bytes, n_total_expert, "moe down experts") ||
        !ds4_core_bind_tensor(&b[1], selected, (uint64_t)n_tokens * n_slots * sizeof(int32_t), "moe selected") ||
        !ds4_core_bind_tensor(&b[2], mid, (uint64_t)n_tokens * n_out * ff_dim * sizeof(float), "moe mid") ||
        !ds4_core_bind_tensor(&b[3], part, (uint64_t)n_tokens * n_out * out_dim * sizeof(float), "moe partial")) {
        return 0;
    }
    if (has_shared) {
        if (!ds4_core_bind_weight(&b[4], model_map, model_size, shared_down_offset, shared_bytes, "shared down")) return 0;
    } else {
        b[4] = b[0];
    }
    const uint32_t nsg = core_moe_mv_specialize(weight_type)
        ? core_moe_mv_groups(weight_type)
        : 4u;
    const uint32_t rows_per_tg = nsg * (core_moe_mv_specialize(weight_type) ? core_moe_mv_rows_for(weight_type) : 2u);
    const bool prefetch = core_moe_mv_down_prefetch(weight_type, ff_dim);
    if (core_moe_iq2_tg(weight_type) && (ff_dim % 256u) == 0) {
        const uint32_t inr = core_moe_iq2_nr("DS4_CORE_MOE_IQ2_DOWN_NR", 4u);
        const int ik = inr == 4u ? DS4_CORE_MOE_K_MV_DOWN_IQ2XXS_NR4 :
                       inr == 2u ? DS4_CORE_MOE_K_MV_DOWN_IQ2XXS_NR2 : DS4_CORE_MOE_K_MV_DOWN_IQ2XXS;
        return core_moe_iq2_dispatch("down", ik, inr,
                                     &args, sizeof(args), b, 5, out_dim, n_out, n_tokens);
    }
    const int kernel = !prefetch ? DS4_CORE_MOE_K_MV_DOWN :
        core_moe_walk() ? DS4_CORE_MOE_K_MV_WALK_DOWN_MXFP4 : DS4_CORE_MOE_K_MV_DOWN_MXFP4_PF;
    return core_moe_dispatch(kernel, &args, sizeof(args), b, 5,
                          core_moe_mv_grid(&args, prefetch && core_moe_routed_rows(n_tokens),
                                           (out_dim + rows_per_tg - 1) / rows_per_tg, n_out),
                          MTLSizeMake(32u * nsg, 1, 1), 0);
}

static bool core_moe_mv_reduce_fits(const core_moe_mv_reduce_args *args, uint32_t n_out) {
    if (!g_initialized && !ds4_gpu_init()) return false;
    id<MTLComputePipelineState> pipeline = core_moe_mv_pipeline(DS4_CORE_MOE_K_MV_DOWN_MXFP4_PF_REDUCE, &args->mv,
                                                                args->rows);
    return pipeline && 32u * n_out <= pipeline.maxTotalThreadsPerThreadgroup;
}

int ds4_gpu_core_moe_mv_down_reduce_tensor(
        ds4_gpu_tensor *part, ds4_gpu_tensor *out, ds4_gpu_tensor *R,
        const ds4_gpu_tensor *mid, const ds4_gpu_tensor *selected, const ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *shared_gate, const ds4_gpu_tensor *inj,
        const void *model_map, uint64_t model_size, uint64_t down_offset,
        uint32_t weight_type, uint32_t n_total_expert, uint32_t n_tokens, uint32_t n_slots, uint32_t ff_dim,
        uint32_t out_dim, uint64_t shared_down_offset, uint32_t shared_type, uint32_t n_hc) {
    const uint32_t row_bytes = core_moe_expert_row_bytes(weight_type, ff_dim);
    const uint64_t expert_bytes = (uint64_t)row_bytes * out_dim;
    const uint32_t sh_row_bytes = shared_type != UINT32_MAX ? core_moe_expert_row_bytes(shared_type, ff_dim) : 0u;
    const uint32_t n_out = n_slots + 1u;
    const uint32_t nr = core_moe_mv_specialize(weight_type) ? core_moe_mv_reduce_rows(n_tokens) : 2u;
    core_moe_mv_reduce_args args = {
        { n_tokens, n_slots, ff_dim, out_dim, weight_type, row_bytes, expert_bytes, 1u, shared_type, sh_row_bytes, 0u,
          0u, core_moe_window_first(n_total_expert), 0u, 0u, 0.0f, 0u },
        n_hc, nr };
    const uint64_t T = n_tokens;
    ds4_core_bind b[10];
    if (!core_moe_mv_down_prefetch(weight_type, ff_dim) || n_tokens == 0 || n_tokens > 8u || n_slots == 0 ||
        n_out > 32u || nr > 4u ||
        row_bytes == 0 || sh_row_bytes == 0 || out_dim == 0 || n_hc == 0 || n_hc > 8u || !R ||
        ds4_gpu_tensor_is_stream_bf16(R) || !core_moe_mv_reduce_fits(&args, n_out) ||
        !core_moe_bind_experts(&b[0], model_map, model_size, down_offset, expert_bytes, n_total_expert, "moe down experts") ||
        !ds4_core_bind_tensor(&b[1], selected, T * n_slots * sizeof(int32_t), "moe selected") ||
        !ds4_core_bind_tensor(&b[2], mid, T * n_out * ff_dim * sizeof(float), "moe mid") ||
        !ds4_core_bind_tensor(&b[3], part, T * n_out * out_dim * sizeof(float), "moe partial") ||
        !ds4_core_bind_weight(&b[4], model_map, model_size, shared_down_offset, (uint64_t)sh_row_bytes * out_dim,
                              "shared down") ||
        !ds4_core_bind_tensor(&b[5], weights, T * n_slots * sizeof(float), "moe weights") ||
        !ds4_core_bind_tensor(&b[6], shared_gate, T * sizeof(float), "shared gate") ||
        !ds4_core_bind_tensor(&b[7], out, T * out_dim * sizeof(float), "moe out") ||
        !ds4_core_bind_tensor(&b[8], R, T * out_dim * n_hc * sizeof(float), "moe residual") ||
        !ds4_core_bind_tensor(&b[9], inj, T * n_hc * DS4_QWEN4_HC_CHUNKS * n_hc * sizeof(float), "moe inject")) {
        return 0;
    }
    return core_moe_dispatch(DS4_CORE_MOE_K_MV_DOWN_MXFP4_PF_REDUCE, &args, sizeof(args), b, 10,
                             MTLSizeMake(n_tokens, (out_dim + nr - 1u) / nr, 1), MTLSizeMake(32u * n_out, 1, 1), 0);
}

int ds4_gpu_core_moe_mv_down_reduce_sh_tensor(
        ds4_gpu_tensor *out, ds4_gpu_tensor *R,
        const ds4_gpu_tensor *mid, const ds4_gpu_tensor *selected, const ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *shared_gate, const ds4_gpu_tensor *sh_out, const ds4_gpu_tensor *inj,
        const void *model_map, uint64_t model_size, uint64_t down_offset,
        uint32_t weight_type, uint32_t n_total_expert, uint32_t n_tokens, uint32_t n_slots, uint32_t ff_dim,
        uint32_t out_dim, uint32_t n_hc) {
    const uint32_t row_bytes = core_moe_expert_row_bytes(weight_type, ff_dim);
    const uint64_t expert_bytes = (uint64_t)row_bytes * out_dim;
    const uint32_t nr = core_moe_mv_specialize(weight_type) ? core_moe_mv_reduce_rows(n_tokens) : 2u;
    core_moe_mv_reduce_args args = {
        { n_tokens, n_slots, ff_dim, out_dim, weight_type, row_bytes, expert_bytes, 0u, 0u, 0u, 0u,
          0u, core_moe_window_first(n_total_expert), 0u, 0u, 0.0f, 0u },
        n_hc, nr };
    const uint64_t T = n_tokens;
    ds4_core_bind b[9];
    if (!core_moe_mv_down_prefetch(weight_type, ff_dim) || n_tokens == 0 || n_tokens > 8u || n_slots == 0 ||
        n_slots > 32u || nr > 4u || row_bytes == 0 || out_dim == 0 || n_hc == 0 || n_hc > 8u || !R ||
        ds4_gpu_tensor_is_stream_bf16(R) ||
        !core_moe_bind_experts(&b[0], model_map, model_size, down_offset, expert_bytes, n_total_expert, "moe down experts") ||
        !ds4_core_bind_tensor(&b[1], selected, T * n_slots * sizeof(int32_t), "moe selected") ||
        !ds4_core_bind_tensor(&b[2], mid, T * n_slots * ff_dim * sizeof(float), "moe mid") ||
        !ds4_core_bind_tensor(&b[3], sh_out, T * out_dim * sizeof(float), "shared down out") ||
        !ds4_core_bind_tensor(&b[4], weights, T * n_slots * sizeof(float), "moe weights") ||
        !ds4_core_bind_tensor(&b[5], shared_gate, T * sizeof(float), "shared gate") ||
        !ds4_core_bind_tensor(&b[6], out, T * out_dim * sizeof(float), "moe out") ||
        !ds4_core_bind_tensor(&b[7], R, T * out_dim * n_hc * sizeof(float), "moe residual") ||
        !ds4_core_bind_tensor(&b[8], inj, T * n_hc * DS4_QWEN4_HC_CHUNKS * n_hc * sizeof(float), "moe inject")) {
        return 0;
    }
    id<MTLComputePipelineState> pipeline = core_moe_mv_pipeline(DS4_CORE_MOE_K_MV_DOWN_MXFP4_PF_REDUCE_SH, &args.mv, nr);
    if (!pipeline || 32u * n_slots > pipeline.maxTotalThreadsPerThreadgroup) return 0;
    return core_moe_dispatch(DS4_CORE_MOE_K_MV_DOWN_MXFP4_PF_REDUCE_SH, &args, sizeof(args), b, 9,
                             MTLSizeMake(n_tokens, (out_dim + nr - 1u) / nr, 1), MTLSizeMake(32u * n_slots, 1, 1), 0);
}

int ds4_gpu_core_moe_mv_shared_mid_q8_t1_tensor(
        ds4_gpu_tensor *sh_mid, const ds4_gpu_tensor *x,
        const void *model_map, uint64_t model_size,
        uint64_t shared_gate_offset, uint64_t shared_up_offset,
        uint32_t in_dim, uint32_t ff_dim) {
    const uint32_t sh_rb = core_moe_expert_row_bytes(8u, in_dim);
    if (sh_rb == 0 || ff_dim == 0 || (in_dim % 32u) != 0u) return 0;
    core_moe_mv_args args = {
        1u, 0u, in_dim, ff_dim, 8u, sh_rb, 0u, 1u, 8u, sh_rb, 0u, 0u, 0u, 0u, 0u, 0.0f, 0u
    };
    ds4_core_bind b[4];
    if (!ds4_core_bind_weight(&b[0], model_map, model_size, shared_gate_offset, (uint64_t)sh_rb * ff_dim, "sh gate") ||
        !ds4_core_bind_weight(&b[1], model_map, model_size, shared_up_offset, (uint64_t)sh_rb * ff_dim, "sh up") ||
        !ds4_core_bind_tensor(&b[2], x, (uint64_t)in_dim * sizeof(float), "sh x") ||
        !ds4_core_bind_tensor(&b[3], sh_mid, (uint64_t)ff_dim * sizeof(float), "sh mid")) {
        return 0;
    }
    const uint32_t nsg = 4u;
    return core_moe_dispatch(DS4_CORE_MOE_K_MV_SHARED_MID_Q8_0_T1, &args, sizeof(args), b, 4,
                             MTLSizeMake((ff_dim + nsg - 1u) / nsg, 1u, 1u), MTLSizeMake(32u * nsg, 1u, 1u), 0);
}

int ds4_gpu_core_moe_mv_shared_down_q8_t1_tensor(
        ds4_gpu_tensor *sh_out, const ds4_gpu_tensor *sh_mid,
        const void *model_map, uint64_t model_size,
        uint64_t shared_down_offset, uint32_t ff_dim, uint32_t out_dim) {
    const uint32_t sh_rb = core_moe_expert_row_bytes(8u, ff_dim);
    if (sh_rb == 0 || out_dim == 0 || (ff_dim % 32u) != 0u) return 0;
    core_moe_mv_args args = {
        1u, 0u, ff_dim, out_dim, 8u, sh_rb, 0u, 1u, 8u, sh_rb, 0u, 0u, 0u, 0u, 0u, 0.0f, 0u
    };
    ds4_core_bind b[3];
    if (!ds4_core_bind_weight(&b[0], model_map, model_size, shared_down_offset, (uint64_t)sh_rb * out_dim, "sh down") ||
        !ds4_core_bind_tensor(&b[1], sh_mid, (uint64_t)ff_dim * sizeof(float), "sh mid") ||
        !ds4_core_bind_tensor(&b[2], sh_out, (uint64_t)out_dim * sizeof(float), "sh out")) {
        return 0;
    }
    const uint32_t nsg = 4u;
    return core_moe_dispatch(DS4_CORE_MOE_K_MV_SHARED_DOWN_Q8_0_T1, &args, sizeof(args), b, 3,
                             MTLSizeMake((out_dim + nsg - 1u) / nsg, 1u, 1u), MTLSizeMake(32u * nsg, 1u, 1u), 0);
}


static id<MTLBuffer> g_core_moe_addr_tables[3][DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER];

static int core_moe_streamed_addrs(const ds4_gpu_stream_expert_table *t, const int32_t *ids, uint32_t n_ids,
                                   uint32_t n_slots, id<MTLBuffer> __strong tables[3],
                                   id<MTLBuffer> __unsafe_unretained *res, uint32_t *n_res, uint32_t res_cap) {
    if (!t || !ids || n_ids == 0 || t->layer >= DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER ||
        t->n_total_expert == 0 || t->n_total_expert > DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT) return 0;
    const NSUInteger bytes = (NSUInteger)t->n_total_expert * sizeof(uint64_t);
    for (int k = 0; k < 3; k++) {
        id<MTLBuffer> b = g_core_moe_addr_tables[k][t->layer];
        if (!b || [b length] < bytes) {
            b = [g_device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            if (!b) return 0;
            b.label = @"ds4_core_moe_addr_table";
            g_core_moe_addr_tables[k][t->layer] = b;
        }
        memset([b contents], 0, bytes);
        tables[k] = b;
    }
    uint64_t *ga = (uint64_t *)[tables[0] contents], *ua = (uint64_t *)[tables[1] contents], *da = (uint64_t *)[tables[2] contents];
    *n_res = 0;
    for (uint32_t i = 0; i < n_ids; i++) {
        const int32_t ex = ids[i];
        if (ex < 0 || (uint32_t)ex >= t->n_total_expert) continue;
        ds4_gpu_stream_expert_cache_entry *e = ds4_gpu_stream_expert_cache_peek(
            t->model_map, t->model_size, t->layer, (uint32_t)ex, t->n_total_expert, n_slots,
            t->gate_offset + (uint64_t)ex * t->gate_expert_bytes, t->up_offset + (uint64_t)ex * t->gate_expert_bytes,
            t->down_offset + (uint64_t)ex * t->down_expert_bytes, t->gate_expert_bytes, t->down_expert_bytes);
        if (!e || !e->valid || !e->gate_buffer || !e->up_buffer || !e->down_buffer) {
            fprintf(stderr, "ds4: layer %u's expert %d is not in the streaming cache\n", t->layer, ex);
            return 0;
        }
        ga[ex] = ds4_gpu_buffer_address(e->gate_buffer, e->gate_inner);
        ua[ex] = ds4_gpu_buffer_address(e->up_buffer, e->up_inner);
        da[ex] = ds4_gpu_buffer_address(e->down_buffer, e->down_inner);
        if (!ga[ex] || !ua[ex] || !da[ex]) {
            fprintf(stderr, "ds4: the streaming cache's buffers have no GPU address for layer %u's expert %d\n", t->layer, ex);
            return 0;
        }
        id<MTLBuffer> bufs[3] = { e->gate_buffer, e->up_buffer, e->down_buffer };
        for (int k = 0; k < 3; k++) {
            bool seen = false;
            for (uint32_t j = 0; j < *n_res && !seen; j++) seen = res[j] == bufs[k];
            if (!seen) {
                if (*n_res >= res_cap) return 0;
                res[(*n_res)++] = bufs[k];
            }
        }
    }
    return 1;
}

int ds4_gpu_core_moe_mv_mid_streamed_tensor(
        ds4_gpu_tensor *mid, const ds4_gpu_tensor *x, const ds4_gpu_tensor *selected,
        const ds4_gpu_stream_expert_table *table, const int32_t *expert_ids, uint32_t n_ids,
        uint32_t weight_type, uint32_t n_tokens, uint32_t n_slots, uint32_t in_dim, uint32_t ff_dim) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    const uint32_t row_bytes = core_moe_expert_row_bytes(weight_type, in_dim);
    const uint64_t expert_bytes = (uint64_t)row_bytes * ff_dim;
    if (!table || n_tokens == 0 || n_slots == 0 || row_bytes == 0 || ff_dim == 0 || expert_bytes != table->gate_expert_bytes) return 0;
    core_moe_mv_args args = { n_tokens, n_slots, in_dim, ff_dim, weight_type, row_bytes, expert_bytes,
                            0u, 0u, 0u, table->n_total_expert, 0u, 0u, 0u, 0u, 0.0f, 0u };
    @autoreleasepool {
        id<MTLBuffer> tables[3] = { nil, nil, nil };
        id<MTLBuffer> __unsafe_unretained res[3u * DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT];
        uint32_t n_res = 0;
        if (!core_moe_streamed_addrs(table, expert_ids, n_ids, n_slots, tables, res, &n_res, 3u * DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT)) return 0;
        ds4_core_bind b[5] = { { tables[0], 0 }, { tables[1], 0 }, { nil, 0 }, { nil, 0 }, { nil, 0 } };
        if (!ds4_core_bind_tensor(&b[2], selected, (uint64_t)n_tokens * n_slots * sizeof(int32_t), "moe selected") ||
            !ds4_core_bind_tensor(&b[3], x, (uint64_t)n_tokens * in_dim * sizeof(float), "moe input") ||
            !ds4_core_bind_tensor(&b[4], mid, (uint64_t)n_tokens * n_slots * ff_dim * sizeof(float), "moe mid")) return 0;
        const bool specialize = core_moe_mv_specialize(weight_type);
        const uint32_t nr = specialize ? core_moe_mv_rows_for(weight_type) : 2u;
        const uint32_t nsg = specialize ? core_moe_mv_groups(weight_type) : 4u;
        const uint32_t rows_per_tg = nr * nsg;
        return core_moe_dispatch_res(DS4_CORE_MOE_K_MV_MID_ADDR, &args, sizeof(args), b, 5,
                                     MTLSizeMake((ff_dim + rows_per_tg - 1) / rows_per_tg, n_slots, n_tokens),
                                     MTLSizeMake(32u * nsg, 1, 1), 0, res, n_res);
    }
}

int ds4_gpu_core_moe_mv_mid_streamed_relu2_tensor(
        ds4_gpu_tensor *mid, const ds4_gpu_tensor *x, const ds4_gpu_tensor *selected,
        const ds4_gpu_stream_expert_table *table, const int32_t *expert_ids, uint32_t n_ids,
        uint32_t weight_type, uint32_t n_tokens, uint32_t n_slots, uint32_t in_dim, uint32_t ff_dim,
        float clamp_scale) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    const uint32_t row_bytes = core_moe_expert_row_bytes(weight_type, in_dim);
    const uint64_t expert_bytes = (uint64_t)row_bytes * ff_dim;
    if (!table || n_tokens == 0 || n_slots == 0 || row_bytes == 0 || ff_dim == 0 ||
        expert_bytes != table->gate_expert_bytes || clamp_scale <= 1.0e-6f) return 0;
    core_moe_mv_args args = { n_tokens, n_slots, in_dim, ff_dim, weight_type, row_bytes, expert_bytes,
                            0u, 0u, 0u, table->n_total_expert, 0u, 0u, 0u, 0u, clamp_scale, 0u };
    @autoreleasepool {
        id<MTLBuffer> tables[3] = { nil, nil, nil };
        id<MTLBuffer> __unsafe_unretained res[3u * DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT];
        uint32_t n_res = 0;
        if (!core_moe_streamed_addrs(table, expert_ids, n_ids, n_slots, tables, res, &n_res,
                                     3u * DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT)) return 0;
        ds4_core_bind b[4] = { { tables[1], 0 }, { nil, 0 }, { nil, 0 }, { nil, 0 } };
        if (!ds4_core_bind_tensor(&b[1], selected, (uint64_t)n_tokens * n_slots * sizeof(int32_t),
                                  "moe selected") ||
            !ds4_core_bind_tensor(&b[2], x, (uint64_t)n_tokens * in_dim * sizeof(float), "moe input") ||
            !ds4_core_bind_tensor(&b[3], mid, (uint64_t)n_tokens * n_slots * ff_dim * sizeof(float),
                                  "moe mid")) return 0;
        const bool specialize = core_moe_mv_specialize(weight_type);
        const uint32_t nr = specialize ? core_moe_mv_rows_for(weight_type) : 2u;
        const uint32_t nsg = specialize ? core_moe_mv_groups(weight_type) : 4u;
        const uint32_t rows_per_tg = nr * nsg;
        return core_moe_dispatch_res(DS4_CORE_MOE_K_MV_MID_RELU2_ADDR, &args, sizeof(args), b, 4,
                                     MTLSizeMake((ff_dim + rows_per_tg - 1) / rows_per_tg, n_slots, n_tokens),
                                     MTLSizeMake(32u * nsg, 1, 1), 0, res, n_res);
    }
}

int ds4_gpu_core_moe_mv_down_streamed_tensor(
        ds4_gpu_tensor *part, const ds4_gpu_tensor *mid, const ds4_gpu_tensor *selected,
        const ds4_gpu_stream_expert_table *table, const int32_t *expert_ids, uint32_t n_ids,
        uint32_t weight_type, uint32_t n_tokens, uint32_t n_slots, uint32_t ff_dim, uint32_t out_dim) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    const uint32_t weight_dim = weight_type == 10u ? (ff_dim + 255u) / 256u * 256u : ff_dim;
    const uint32_t row_bytes = core_moe_expert_row_bytes(weight_type, weight_dim);
    const uint64_t expert_bytes = (uint64_t)row_bytes * out_dim;
    if (!table || n_tokens == 0 || n_slots == 0 || row_bytes == 0 || (ff_dim % 32u) != 0 || out_dim == 0 ||
        expert_bytes != table->down_expert_bytes) return 0;
    core_moe_mv_args args = { n_tokens, n_slots, ff_dim, out_dim, weight_type, row_bytes, expert_bytes,
                            0u, 0u, 0u, table->n_total_expert, 0u, 0u, 0u, 0u, 0.0f, 0u };
    @autoreleasepool {
        id<MTLBuffer> tables[3] = { nil, nil, nil };
        id<MTLBuffer> __unsafe_unretained res[3u * DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT];
        uint32_t n_res = 0;
        if (!core_moe_streamed_addrs(table, expert_ids, n_ids, n_slots, tables, res, &n_res, 3u * DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT)) return 0;
        ds4_core_bind b[4] = { { tables[2], 0 }, { nil, 0 }, { nil, 0 }, { nil, 0 } };
        if (!ds4_core_bind_tensor(&b[1], selected, (uint64_t)n_tokens * n_slots * sizeof(int32_t), "moe selected") ||
            !ds4_core_bind_tensor(&b[2], mid, (uint64_t)n_tokens * n_slots * ff_dim * sizeof(float), "moe mid") ||
            !ds4_core_bind_tensor(&b[3], part, (uint64_t)n_tokens * n_slots * out_dim * sizeof(float), "moe partial")) return 0;
        const bool specialize = core_moe_mv_specialize(weight_type);
        const uint32_t nsg = specialize ? core_moe_mv_groups(weight_type) : 4u;
        const uint32_t rows_per_tg = nsg * (specialize ? core_moe_mv_rows_for(weight_type) : 2u);
        return core_moe_dispatch_res(DS4_CORE_MOE_K_MV_DOWN_ADDR, &args, sizeof(args), b, 4,
                                     MTLSizeMake((out_dim + rows_per_tg - 1) / rows_per_tg, n_slots, n_tokens),
                                     MTLSizeMake(32u * nsg, 1, 1), 0, res, n_res);
    }
}

int ds4_gpu_core_moe_mv_mid_grouped_tensor(
        ds4_gpu_tensor *mid, const ds4_gpu_tensor *x, const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *lists, const ds4_gpu_tensor *counts, uint32_t list_cap,
        const void *model_map, uint64_t model_size, uint64_t gate_offset, uint64_t up_offset,
        uint32_t weight_type, uint32_t n_total_expert, uint32_t n_tokens, uint32_t n_slots,
        uint32_t in_dim, uint32_t ff_dim) {
    if (weight_type != 12u || (in_dim % 256u) != 0) return 0;
    const uint32_t row_bytes = core_moe_expert_row_bytes(weight_type, in_dim);
    const uint64_t expert_bytes = (uint64_t)row_bytes * ff_dim;
    core_moe_mv_args args = { n_tokens, n_slots, in_dim, ff_dim, weight_type, row_bytes, expert_bytes,
                            0u, 0u, 0u, n_total_expert, list_cap, core_moe_window_first(n_total_expert), 0u, 0u, 0.0f, 0u };
    ds4_core_bind b[7];
    if (n_tokens == 0 || n_slots == 0 || row_bytes == 0 || ff_dim == 0 || list_cap == 0 ||
        !core_moe_bind_experts(&b[0], model_map, model_size, gate_offset, expert_bytes, n_total_expert, "moe gate experts") ||
        !core_moe_bind_experts(&b[1], model_map, model_size, up_offset, expert_bytes, n_total_expert, "moe up experts") ||
        !ds4_core_bind_tensor(&b[2], selected, (uint64_t)n_tokens * n_slots * sizeof(int32_t), "moe selected") ||
        !ds4_core_bind_tensor(&b[3], x, (uint64_t)n_tokens * in_dim * sizeof(float), "moe input") ||
        !ds4_core_bind_tensor(&b[4], mid, (uint64_t)n_tokens * n_slots * ff_dim * sizeof(float), "moe mid") ||
        !ds4_core_bind_tensor(&b[5], lists, (uint64_t)n_total_expert * list_cap * sizeof(int32_t), "moe lists") ||
        !ds4_core_bind_tensor(&b[6], counts, (uint64_t)n_total_expert * sizeof(int32_t), "moe counts")) {
        return 0;
    }
    const uint32_t nsg = 2u, rows_per_tg = 2u * nsg;
    return core_moe_dispatch(DS4_CORE_MOE_K_MV_MID_Q4K_GROUPED, &args, sizeof(args), b, 7,
                          MTLSizeMake((ff_dim + rows_per_tg - 1) / rows_per_tg, n_slots, n_tokens),
                          MTLSizeMake(32u * nsg, 1, 1), 0);
}

int ds4_gpu_core_moe_mv_down_grouped_tensor(
        ds4_gpu_tensor *part, const ds4_gpu_tensor *mid, const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *lists, const ds4_gpu_tensor *counts, uint32_t list_cap,
        const void *model_map, uint64_t model_size, uint64_t down_offset,
        uint32_t weight_type, uint32_t n_total_expert, uint32_t n_tokens, uint32_t n_slots,
        uint32_t ff_dim, uint32_t out_dim) {
    if (weight_type != 39u || (ff_dim % 32u) != 0) return 0;
    const uint32_t row_bytes = core_moe_expert_row_bytes(weight_type, ff_dim);
    const uint64_t expert_bytes = (uint64_t)row_bytes * out_dim;
    core_moe_mv_args args = { n_tokens, n_slots, ff_dim, out_dim, weight_type, row_bytes, expert_bytes,
                            0u, 0u, 0u, n_total_expert, list_cap, core_moe_window_first(n_total_expert), 0u, 0u, 0.0f, 0u };
    ds4_core_bind b[6];
    if (n_tokens == 0 || n_slots == 0 || row_bytes == 0 || out_dim == 0 || list_cap == 0 ||
        !core_moe_bind_experts(&b[0], model_map, model_size, down_offset, expert_bytes, n_total_expert, "moe down experts") ||
        !ds4_core_bind_tensor(&b[1], selected, (uint64_t)n_tokens * n_slots * sizeof(int32_t), "moe selected") ||
        !ds4_core_bind_tensor(&b[2], mid, (uint64_t)n_tokens * n_slots * ff_dim * sizeof(float), "moe mid") ||
        !ds4_core_bind_tensor(&b[3], part, (uint64_t)n_tokens * n_slots * out_dim * sizeof(float), "moe partial") ||
        !ds4_core_bind_tensor(&b[4], lists, (uint64_t)n_total_expert * list_cap * sizeof(int32_t), "moe lists") ||
        !ds4_core_bind_tensor(&b[5], counts, (uint64_t)n_total_expert * sizeof(int32_t), "moe counts")) {
        return 0;
    }
    const uint32_t nsg = 4u, rows_per_tg = 2u * nsg;
    return core_moe_dispatch(DS4_CORE_MOE_K_MV_DOWN_MXFP4_GROUPED, &args, sizeof(args), b, 6,
                          MTLSizeMake((out_dim + rows_per_tg - 1) / rows_per_tg, n_slots, n_tokens),
                          MTLSizeMake(32u * nsg, 1, 1), 0);
}

int ds4_gpu_core_moe_mv_mid_direct_tensor(
        ds4_gpu_tensor *mid, const ds4_gpu_tensor *x, const ds4_gpu_tensor *selected,
        const void *model_map, uint64_t model_size, uint64_t gate_offset, uint64_t up_offset,
        uint32_t weight_type, uint32_t n_total_expert, uint32_t n_tokens, uint32_t n_slots,
        uint32_t in_dim, uint32_t ff_dim,
        uint64_t shared_gate_offset, uint64_t shared_up_offset, uint32_t shared_type) {
    if (weight_type != 12u || (in_dim % 256u) != 0 || n_tokens < 2u || n_tokens > 4u ||
        shared_type == UINT32_MAX) return 0;
    const uint32_t row_bytes = core_moe_expert_row_bytes(weight_type, in_dim);
    const uint32_t sh_row_bytes = core_moe_expert_row_bytes(shared_type, in_dim);
    const uint64_t expert_bytes = (uint64_t)row_bytes * ff_dim;
    const uint64_t shared_bytes = (uint64_t)sh_row_bytes * ff_dim;
    const uint32_t n_out = n_slots + 1u;
    core_moe_mv_args args = { n_tokens, n_slots, in_dim, ff_dim, weight_type, row_bytes, expert_bytes,
                            1u, shared_type, sh_row_bytes, n_total_expert, 0u, core_moe_window_first(n_total_expert), 0u, 0u, 0.0f, 0u };
    ds4_core_bind b[7];
    if (n_slots == 0 || row_bytes == 0 || sh_row_bytes == 0 || ff_dim == 0 ||
        !core_moe_bind_experts(&b[0], model_map, model_size, gate_offset, expert_bytes, n_total_expert, "moe gate experts") ||
        !core_moe_bind_experts(&b[1], model_map, model_size, up_offset, expert_bytes, n_total_expert, "moe up experts") ||
        !ds4_core_bind_tensor(&b[2], selected, (uint64_t)n_tokens * n_slots * sizeof(int32_t), "moe selected") ||
        !ds4_core_bind_tensor(&b[3], x, (uint64_t)n_tokens * in_dim * sizeof(float), "moe input") ||
        !ds4_core_bind_tensor(&b[4], mid, (uint64_t)n_tokens * n_out * ff_dim * sizeof(float), "moe mid") ||
        !ds4_core_bind_weight(&b[5], model_map, model_size, shared_gate_offset, shared_bytes, "shared gate") ||
        !ds4_core_bind_weight(&b[6], model_map, model_size, shared_up_offset, shared_bytes, "shared up")) {
        return 0;
    }
    const uint32_t nsg = 4u;
    if (core_moe_walk()) args.shared_rows = 1u;
    return core_moe_dispatch(core_moe_walk() ? DS4_CORE_MOE_K_MV_WALK_MID_Q4K_WORDS : DS4_CORE_MOE_K_MV_MID_Q4K_DIRECT,
                          &args, sizeof(args), b, 7,
                          MTLSizeMake((ff_dim + nsg - 1u) / nsg, n_out, n_tokens),
                          MTLSizeMake(32u * nsg, 1, 1), 0);
}

int ds4_gpu_core_moe_mv_mid_direct_rows_tensor(
        ds4_gpu_tensor *mid, const ds4_gpu_tensor *x, const ds4_gpu_tensor *selected,
        const void *model_map, uint64_t model_size, uint64_t gate_offset, uint64_t up_offset,
        uint32_t weight_type, uint32_t n_total_expert, uint32_t n_tokens, uint32_t n_slots,
        uint32_t in_dim, uint32_t ff_dim,
        uint64_t shared_gate_offset, uint64_t shared_up_offset, uint32_t shared_type, uint32_t rows_a_simdgroup) {
    const bool has_shared = shared_type != UINT32_MAX;
    const uint32_t row_bytes = core_moe_expert_row_bytes(weight_type, in_dim);
    const uint32_t sh_row_bytes = has_shared ? core_moe_expert_row_bytes(shared_type, in_dim) : 0u;
    const uint64_t expert_bytes = (uint64_t)row_bytes * ff_dim;
    const uint64_t shared_bytes = (uint64_t)sh_row_bytes * ff_dim;
    const uint32_t n_out = n_slots + (has_shared ? 1u : 0u);
    const uint32_t nr = rows_a_simdgroup;
    if (weight_type != 12u || (in_dim % 256u) != 0 || n_tokens < 2u || n_tokens > 8u || n_slots == 0 ||
        (uint64_t)n_tokens * n_slots > 128u || row_bytes == 0 || ff_dim == 0 || (has_shared && sh_row_bytes == 0) ||
        (nr != 1u && nr != 2u)) return 0;
    core_moe_mv_args args = { n_tokens, n_slots, in_dim, ff_dim, weight_type, row_bytes, expert_bytes,
                            has_shared ? 1u : 0u, has_shared ? shared_type : 0u, sh_row_bytes, n_total_expert, 0u,
                            core_moe_window_first(n_total_expert), has_shared ? 1u : 0u, 0u, 0.0f, 0u };
    ds4_core_bind b[7];
    if (!core_moe_bind_experts(&b[0], model_map, model_size, gate_offset, expert_bytes, n_total_expert, "moe gate experts") ||
        !core_moe_bind_experts(&b[1], model_map, model_size, up_offset, expert_bytes, n_total_expert, "moe up experts") ||
        !ds4_core_bind_tensor(&b[2], selected, (uint64_t)n_tokens * n_slots * sizeof(int32_t), "moe selected") ||
        !ds4_core_bind_tensor(&b[3], x, (uint64_t)n_tokens * in_dim * sizeof(float), "moe input") ||
        !ds4_core_bind_tensor(&b[4], mid, (uint64_t)n_tokens * n_out * ff_dim * sizeof(float), "moe mid")) {
        return 0;
    }
    if (has_shared) {
        if (!ds4_core_bind_weight(&b[5], model_map, model_size, shared_gate_offset, shared_bytes, "shared gate") ||
            !ds4_core_bind_weight(&b[6], model_map, model_size, shared_up_offset, shared_bytes, "shared up")) return 0;
    } else {
        b[5] = b[0];
        b[6] = b[1];
    }
    const uint32_t nsg = 4u, rows_tg = nsg * nr;
    const int kernel = core_moe_walk()
        ? (nr == 1u ? DS4_CORE_MOE_K_MV_WALK_MID_Q4K_WORDS : DS4_CORE_MOE_K_MV_WALK_MID_Q4K_WORDS_NR2)
        : (nr == 1u ? DS4_CORE_MOE_K_MV_MID_Q4K_DIRECT_ROWS : DS4_CORE_MOE_K_MV_MID_Q4K_DIRECT_ROWS_NR2);
    return core_moe_dispatch(kernel, &args, sizeof(args), b, 7,
                          MTLSizeMake((ff_dim + rows_tg - 1u) / rows_tg, n_out, n_tokens),
                          MTLSizeMake(32u * nsg, 1, 1), 0);
}

int ds4_gpu_core_moe_mv_down_direct_tensor(
        ds4_gpu_tensor *part, const ds4_gpu_tensor *mid, const ds4_gpu_tensor *selected,
        const void *model_map, uint64_t model_size, uint64_t down_offset,
        uint32_t weight_type, uint32_t n_total_expert, uint32_t n_tokens, uint32_t n_slots,
        uint32_t ff_dim, uint32_t out_dim,
        uint64_t shared_down_offset, uint32_t shared_type) {
    if (weight_type != 39u || (ff_dim % 32u) != 0 || n_tokens < 2u || n_tokens > 4u ||
        shared_type == UINT32_MAX) return 0;
    const uint32_t row_bytes = core_moe_expert_row_bytes(weight_type, ff_dim);
    const uint32_t sh_row_bytes = core_moe_expert_row_bytes(shared_type, ff_dim);
    const uint64_t expert_bytes = (uint64_t)row_bytes * out_dim;
    const uint64_t shared_bytes = (uint64_t)sh_row_bytes * out_dim;
    const uint32_t n_out = n_slots + 1u;
    core_moe_mv_args args = { n_tokens, n_slots, ff_dim, out_dim, weight_type, row_bytes, expert_bytes,
                            1u, shared_type, sh_row_bytes, n_total_expert, 0u, core_moe_window_first(n_total_expert), 0u, 0u, 0.0f, 0u };
    ds4_core_bind b[5];
    if (n_slots == 0 || row_bytes == 0 || sh_row_bytes == 0 || out_dim == 0 ||
        !core_moe_bind_experts(&b[0], model_map, model_size, down_offset, expert_bytes, n_total_expert, "moe down experts") ||
        !ds4_core_bind_tensor(&b[1], selected, (uint64_t)n_tokens * n_slots * sizeof(int32_t), "moe selected") ||
        !ds4_core_bind_tensor(&b[2], mid, (uint64_t)n_tokens * n_out * ff_dim * sizeof(float), "moe mid") ||
        !ds4_core_bind_tensor(&b[3], part, (uint64_t)n_tokens * n_out * out_dim * sizeof(float), "moe partial") ||
        !ds4_core_bind_weight(&b[4], model_map, model_size, shared_down_offset, shared_bytes, "shared down")) {
        return 0;
    }
    const uint32_t nsg = 16u, rows_per_tg = nsg;
    return core_moe_dispatch(DS4_CORE_MOE_K_MV_DOWN_MXFP4_DIRECT, &args, sizeof(args), b, 5,
                          MTLSizeMake((out_dim + rows_per_tg - 1u) / rows_per_tg, n_out, n_tokens),
                          MTLSizeMake(32u * nsg, 1, 1), 0);
}

static uint64_t g_core_moe_tiled_shared_fast_calls;

uint64_t ds4_gpu_core_moe_mv_tiled_shared_fast_calls(void) {
    return g_core_moe_tiled_shared_fast_calls;
}

static bool core_moe_mv_tiled_shared_fast(uint32_t shared_type, uint32_t in_dim,
                                          uint32_t sh_row_bytes, NSUInteger act_off,
                                          NSUInteger w0_off, NSUInteger w1_off) {
    return shared_type == 8u && (in_dim % 32u) == 0u &&
           sh_row_bytes == (in_dim / 32u) * 34u &&
           (act_off & 7u) == 0u && (w0_off & 1u) == 0u && (w1_off & 1u) == 0u &&
           ds4_gpu_env_bool("DS4_METAL_MOE_TILED_SHARED_FAST") != 0;
}

bool ds4_gpu_core_moe_mv_tiled_enabled(void) {
    if (g_quality_mode) return false;
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("DS4_METAL_MOE_TILED");
        on = !(e && strcmp(e, "0") == 0);
    }
    return on != 0;
}

bool ds4_gpu_core_moe_mv_tiled_supported(uint32_t gate_type, uint32_t down_type,
                                         uint32_t n_total_expert, uint32_t n_tokens, uint32_t n_slots,
                                         uint32_t in_dim, uint32_t ff_dim) {
    const bool gate_ok = ((gate_type == 12u || gate_type == 16u) && (in_dim % 256u) == 0u) ||
                         (gate_type == 39u && (in_dim % 32u) == 0u &&
                          ds4_gpu_env_bool("DS4_METAL_MOE_TILED_MXFP4") != 0);
    const bool down_ok = (down_type == 12u && (ff_dim % 256u) == 0u) ||
                         (down_type == 14u && (ff_dim % 256u) == 0u &&
                          ds4_gpu_env_bool("DS4_METAL_MOE_TILED_Q6K") != 0) ||
                         (down_type == 16u && (ff_dim % 256u) == 0u) ||
                         (down_type == 10u && (ff_dim % 32u) == 0u) ||
                         (down_type == 39u && (ff_dim % 32u) == 0u);
    return gate_ok && down_ok && n_tokens >= 2u && n_slots > 0u &&
           (uint64_t)n_tokens * n_slots <= 256u && n_total_expert > 0u && n_total_expert <= 512u;
}

static uint32_t core_moe_tiled_width(uint32_t n_tokens, uint32_t gate_type, uint32_t down_type) {
    const bool tw8_ok = (gate_type == 12u || gate_type == 39u) &&
                        (down_type == 12u || down_type == 39u);
    if (!tw8_ok) return 4u;
    const uint32_t def = ((gate_type == 39u && down_type == 39u && n_tokens >= 5u) ||
                          (gate_type == 12u && down_type == 12u && n_tokens >= 5u) ||
                          (gate_type == 12u && down_type == 39u && n_tokens >= 9u)) ? 8u : 4u;
    return ds4_gpu_env_u64("DS4_METAL_MOE_TILED_WIDTH", def, 4u, 8u) >= 8u ? 8u : 4u;
}

int ds4_gpu_core_moe_mv_tiles_plan_tensor(
        const ds4_gpu_tensor *selected, uint32_t n_total_expert, uint32_t n_tokens, uint32_t n_slots,
        uint32_t gate_type, uint32_t down_type, uint32_t ff_dim, uint32_t out_dim,
        uint32_t own_first, uint32_t own_count) {
    if (!selected || n_tokens == 0u || n_slots == 0u || (uint64_t)n_tokens * n_slots > 256u ||
        n_total_expert == 0u || n_total_expert > 512u || ff_dim == 0u || out_dim == 0u ||
        !core_moe_tiles_scratch_ready()) {
        return 0;
    }
    const uint32_t mid_rtg = core_moe_tiled_mid_rows_tg(gate_type);
    const uint32_t down_rtg = core_moe_tiled_down_rows_tg(down_type);
    const uint32_t tile_w = core_moe_tiled_width(n_tokens, gate_type, down_type);
    const core_moe_tiles_args args = {
        n_tokens, n_slots, n_total_expert, own_first, own_count,
        (ff_dim + mid_rtg - 1u) / mid_rtg, (out_dim + down_rtg - 1u) / down_rtg, tile_w,
    };
    ds4_core_bind b[4];
    if (!ds4_core_bind_tensor(&b[0], selected, (uint64_t)n_tokens * n_slots * sizeof(int32_t), "moe selected")) {
        return 0;
    }
    b[1] = (ds4_core_bind){ g_core_moe_tiles_pairs, 0 };
    b[2] = (ds4_core_bind){ g_core_moe_tiles_list, 0 };
    b[3] = (ds4_core_bind){ g_core_moe_tiles_indirect, 0 };
    const int ok = core_moe_dispatch(DS4_CORE_MOE_K_ACTIVE_TILES, &args, sizeof(args), b, 4,
                                     MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1), 0);
    if (ok) g_core_moe_tiles_width = tile_w;
    return ok;
}

int ds4_gpu_core_moe_mv_mid_tiled_tensor(
        ds4_gpu_tensor *mid, const ds4_gpu_tensor *x,
        const void *model_map, uint64_t model_size, uint64_t gate_offset, uint64_t up_offset,
        uint32_t weight_type, uint32_t n_total_expert, uint32_t n_tokens, uint32_t n_slots,
        uint32_t in_dim, uint32_t ff_dim, float swiglu_clamp,
        uint64_t shared_gate_offset, uint64_t shared_up_offset, uint32_t shared_type) {
    if (!(((weight_type == 12u || weight_type == 16u) && (in_dim % 256u) == 0u) ||
          (weight_type == 39u && (in_dim % 32u) == 0u)) || !core_moe_tiles_scratch_ready()) {
        return 0;
    }
    const uint32_t row_bytes = core_moe_expert_row_bytes(weight_type, in_dim);
    const uint64_t expert_bytes = (uint64_t)row_bytes * ff_dim;
    const bool has_shared = shared_type != UINT32_MAX;
    const uint32_t sh_row_bytes = has_shared ? core_moe_expert_row_bytes(shared_type, in_dim) : 0u;
    const uint32_t n_out = n_slots + (has_shared ? 1u : 0u);
    core_moe_mv_args args = { n_tokens, n_slots, in_dim, ff_dim, weight_type, row_bytes, expert_bytes,
                              has_shared ? 1u : 0u, has_shared ? shared_type : 0u, sh_row_bytes, n_total_expert, 0u,
                              core_moe_window_first(n_total_expert), has_shared ? 1u : 0u, 0u, swiglu_clamp, 0u };
    ds4_core_bind b[6];
    if (n_tokens == 0 || n_slots == 0 || row_bytes == 0 || ff_dim == 0 || (has_shared && sh_row_bytes == 0) ||
        !core_moe_bind_experts(&b[0], model_map, model_size, gate_offset, expert_bytes, n_total_expert, "moe gate experts") ||
        !core_moe_bind_experts(&b[1], model_map, model_size, up_offset, expert_bytes, n_total_expert, "moe up experts") ||
        !ds4_core_bind_tensor(&b[4], x, (uint64_t)n_tokens * in_dim * sizeof(float), "moe input") ||
        !ds4_core_bind_tensor(&b[5], mid, (uint64_t)n_tokens * n_out * ff_dim * sizeof(float), "moe mid")) {
        return 0;
    }
    b[2] = (ds4_core_bind){ g_core_moe_tiles_pairs, 0 };
    b[3] = (ds4_core_bind){ g_core_moe_tiles_list, 0 };
    int kernel;
    uint32_t nsg;
    if (weight_type == 16u) {
        const uint32_t inr = core_moe_iq2_nr("DS4_CORE_MOE_IQ2_TILED_MID_NR", ff_dim >= 1024u ? 4u : 2u);
        kernel = inr == 4u ? DS4_CORE_MOE_K_MV_MID_IQ2XXS_TILED_NR4 :
                 inr == 2u ? DS4_CORE_MOE_K_MV_MID_IQ2XXS_TILED_NR2 : DS4_CORE_MOE_K_MV_MID_IQ2XXS_TILED;
        nsg = 4u;
    } else if (weight_type == 39u) {
        const uint32_t def_nr = ds4_gpu_device_name_contains("M5 Ultra") ? 1u : 2u;
        const uint32_t nr = (uint32_t)ds4_gpu_env_u64("DS4_CORE_MOE_TILED_MXFP4_MID_NR", def_nr, 1u, 2u);
        const bool w4 = g_core_moe_tiles_width <= 4u;
        kernel = w4 ? (nr == 2u ? DS4_CORE_MOE_K_MV_MID_MXFP4_TILED_W4 : DS4_CORE_MOE_K_MV_MID_MXFP4_TILED_W4_NR1)
                    : (nr == 2u ? DS4_CORE_MOE_K_MV_MID_MXFP4_TILED : DS4_CORE_MOE_K_MV_MID_MXFP4_TILED_NR1);
        nsg = (uint32_t)ds4_gpu_env_u64("DS4_CORE_MOE_TILED_MXFP4_MID_NSG", 4u, 1u, 8u);
    } else {
        const uint32_t nr = (uint32_t)ds4_gpu_env_u64("DS4_CORE_MOE_TILED_Q4K_MID_NR", 2u, 1u, 2u);
        const bool w4 = g_core_moe_tiles_width <= 4u;
        kernel = w4 ? (nr == 1u ? DS4_CORE_MOE_K_MV_MID_Q4K_TILED_W4_NR1 : DS4_CORE_MOE_K_MV_MID_Q4K_TILED_W4)
                    : (nr == 1u ? DS4_CORE_MOE_K_MV_MID_Q4K_TILED_NR1 : DS4_CORE_MOE_K_MV_MID_Q4K_TILED);
        nsg = (uint32_t)ds4_gpu_env_u64("DS4_CORE_MOE_TILED_Q4K_MID_NSG", 4u, 1u, 8u);
    }
    if (!core_moe_dispatch_indirect(kernel, &args, sizeof(args), b, 6,
                                    g_core_moe_tiles_indirect, 0u, MTLSizeMake(32u * nsg, 1, 1))) {
        return 0;
    }
    if (has_shared) {
        ds4_core_bind sb[4];
        const uint64_t shared_bytes = (uint64_t)sh_row_bytes * ff_dim;
        if (!ds4_core_bind_weight(&sb[0], model_map, model_size, shared_gate_offset, shared_bytes, "shared gate") ||
            !ds4_core_bind_weight(&sb[1], model_map, model_size, shared_up_offset, shared_bytes, "shared up")) {
            return 0;
        }
        sb[2] = b[4];
        sb[3] = b[5];
        if (core_moe_mv_tiled_shared_fast(shared_type, in_dim, sh_row_bytes, sb[2].off, sb[0].off, sb[1].off)) {
            const uint32_t nt = n_tokens <= 2u ? 2u :
                                n_tokens <= 4u ? 4u :
                                (n_tokens <= 8u || getenv("DS4_METAL_DISABLE_MOE_SHARED_T16") != NULL) ? 8u : 16u;
            const int sk = nt == 2u ? DS4_CORE_MOE_K_MV_SHARED_MID_Q8_0_T2 :
                           nt == 4u ? DS4_CORE_MOE_K_MV_SHARED_MID_Q8_0_T4 :
                           nt == 8u ? DS4_CORE_MOE_K_MV_SHARED_MID_Q8_0_T8 :
                                      DS4_CORE_MOE_K_MV_SHARED_MID_Q8_0_T16;
            const uint32_t s_nsg = (uint32_t)ds4_gpu_env_u64("DS4_CORE_MOE_SHARED_NSG", 4u, 1u, 8u);
            const int ok = core_moe_dispatch(sk, &args, sizeof(args), sb, 4,
                                             MTLSizeMake((ff_dim + s_nsg - 1u) / s_nsg,
                                                         (n_tokens + nt - 1u) / nt, 1),
                                             MTLSizeMake(32u * s_nsg, 1, 1), 0);
            if (ok) g_core_moe_tiled_shared_fast_calls++;
            return ok;
        }
        const uint32_t s_nsg = 4u, s_rtg = 2u * s_nsg;
        return core_moe_dispatch(DS4_CORE_MOE_K_MV_SHARED_MID, &args, sizeof(args), sb, 4,
                                 MTLSizeMake((ff_dim + s_rtg - 1u) / s_rtg, 1, 1),
                                 MTLSizeMake(32u * s_nsg, 1, 1), 0);
    }
    return 1;
}

int ds4_gpu_core_moe_mv_mid_relu2_tiled_tensor(
        ds4_gpu_tensor *mid, const ds4_gpu_tensor *x,
        const void *model_map, uint64_t model_size, uint64_t up_offset,
        uint32_t weight_type, uint32_t n_total_expert, uint32_t n_tokens, uint32_t n_slots,
        uint32_t in_dim, uint32_t ff_dim, float clamp_scale) {
    if (weight_type != 39u || (in_dim % 32u) != 0u || !core_moe_tiles_scratch_ready()) {
        return 0;
    }
    const uint32_t row_bytes = core_moe_expert_row_bytes(weight_type, in_dim);
    const uint64_t expert_bytes = (uint64_t)row_bytes * ff_dim;
    core_moe_mv_args args = { n_tokens, n_slots, in_dim, ff_dim, weight_type, row_bytes, expert_bytes,
                              0u, 0u, 0u, n_total_expert, 0u, core_moe_window_first(n_total_expert),
                              0u, 0u, clamp_scale, 0u };
    ds4_core_bind b[5];
    if (n_tokens == 0 || n_slots == 0 || row_bytes == 0 || ff_dim == 0 ||
        !core_moe_bind_experts(&b[0], model_map, model_size, up_offset, expert_bytes, n_total_expert, "moe up experts") ||
        !ds4_core_bind_tensor(&b[3], x, (uint64_t)n_tokens * in_dim * sizeof(float), "moe input") ||
        !ds4_core_bind_tensor(&b[4], mid, (uint64_t)n_tokens * n_slots * ff_dim * sizeof(float), "moe mid")) {
        return 0;
    }
    b[1] = (ds4_core_bind){ g_core_moe_tiles_pairs, 0 };
    b[2] = (ds4_core_bind){ g_core_moe_tiles_list, 0 };
    const uint32_t def_nr = ds4_gpu_device_name_contains("M5 Ultra") ? 1u : 2u;
    const uint32_t nr = (uint32_t)ds4_gpu_env_u64("DS4_CORE_MOE_TILED_MXFP4_MID_NR", def_nr, 1u, 2u);
    const uint32_t nsg = (uint32_t)ds4_gpu_env_u64("DS4_CORE_MOE_TILED_MXFP4_MID_NSG", 4u, 1u, 8u);
    const bool w4 = g_core_moe_tiles_width <= 4u;
    const int kernel = w4 ? (nr == 2u ? DS4_CORE_MOE_K_MV_MID_RELU2_MXFP4_TILED_W4 : DS4_CORE_MOE_K_MV_MID_RELU2_MXFP4_TILED_W4_NR1)
                          : (nr == 2u ? DS4_CORE_MOE_K_MV_MID_RELU2_MXFP4_TILED : DS4_CORE_MOE_K_MV_MID_RELU2_MXFP4_TILED_NR1);
    return core_moe_dispatch_indirect(kernel, &args, sizeof(args), b, 5,
                                      g_core_moe_tiles_indirect, 0u, MTLSizeMake(32u * nsg, 1, 1));
}

static int core_moe_mv_mid_iq2xxs_weighted_tiled_tensor(
        ds4_gpu_tensor *mid, const ds4_gpu_tensor *x, const ds4_gpu_tensor *weights,
        const void *model_map, uint64_t model_size, uint64_t gate_offset, uint64_t up_offset,
        uint32_t n_total_expert, uint32_t n_tokens, uint32_t n_slots,
        uint32_t in_dim, uint32_t ff_dim, float swiglu_clamp) {
    if ((in_dim % 256u) != 0u || !core_moe_tiles_scratch_ready()) return 0;
    const uint32_t row_bytes = core_moe_expert_row_bytes(16u, in_dim);
    const uint64_t expert_bytes = (uint64_t)row_bytes * ff_dim;
    core_moe_mv_args args = { n_tokens, n_slots, in_dim, ff_dim, 16u, row_bytes, expert_bytes,
                              0u, 0u, 0u, n_total_expert, 0u, core_moe_window_first(n_total_expert),
                              0u, 0u, swiglu_clamp, 0u };
    ds4_core_bind b[7];
    if (n_tokens == 0 || n_slots == 0 || row_bytes == 0 || ff_dim == 0 || !weights ||
        !core_moe_bind_experts(&b[0], model_map, model_size, gate_offset, expert_bytes, n_total_expert, "moe gate experts") ||
        !core_moe_bind_experts(&b[1], model_map, model_size, up_offset, expert_bytes, n_total_expert, "moe up experts") ||
        !ds4_core_bind_tensor(&b[4], x, (uint64_t)n_tokens * in_dim * sizeof(float), "moe input") ||
        !ds4_core_bind_tensor(&b[5], mid, (uint64_t)n_tokens * n_slots * ff_dim * sizeof(float), "moe mid") ||
        !ds4_core_bind_tensor(&b[6], weights, (uint64_t)n_tokens * n_slots * sizeof(float), "moe weights")) {
        return 0;
    }
    b[2] = (ds4_core_bind){ g_core_moe_tiles_pairs, 0 };
    b[3] = (ds4_core_bind){ g_core_moe_tiles_list, 0 };
    const uint32_t inr = core_moe_iq2_nr("DS4_CORE_MOE_IQ2_TILED_MID_NR", ff_dim >= 1024u ? 4u : 2u);
    const int kernel = inr == 4u ? DS4_CORE_MOE_K_MV_MID_IQ2XXS_WEIGHTED_TILED_NR4 :
                       inr == 2u ? DS4_CORE_MOE_K_MV_MID_IQ2XXS_WEIGHTED_TILED_NR2 :
                                   DS4_CORE_MOE_K_MV_MID_IQ2XXS_WEIGHTED_TILED;
    return core_moe_dispatch_indirect(kernel, &args, sizeof(args), b, 7,
                                      g_core_moe_tiles_indirect, 0u, MTLSizeMake(32u * 4u, 1, 1));
}

int ds4_gpu_core_moe_mv_down_tiled_tensor(
        ds4_gpu_tensor *part, const ds4_gpu_tensor *mid,
        const void *model_map, uint64_t model_size, uint64_t down_offset,
        uint32_t weight_type, uint32_t n_total_expert, uint32_t n_tokens, uint32_t n_slots,
        uint32_t ff_dim, uint32_t out_dim,
        uint64_t shared_down_offset, uint32_t shared_type) {
    if ((weight_type != 12u && weight_type != 14u && weight_type != 16u && weight_type != 10u && weight_type != 39u) ||
        !core_moe_tiles_scratch_ready()) {
        return 0;
    }
    const uint32_t weight_dim = weight_type == 10u ? (ff_dim + 255u) / 256u * 256u : ff_dim;
    const uint32_t row_bytes = weight_type == 14u
        ? ((weight_dim % 256u) == 0u ? (weight_dim / 256u) * 210u : 0u)
        : core_moe_expert_row_bytes(weight_type, weight_dim);
    const uint64_t expert_bytes = (uint64_t)row_bytes * out_dim;
    const bool has_shared = shared_type != UINT32_MAX;
    const uint32_t sh_row_bytes = has_shared ? core_moe_expert_row_bytes(shared_type, ff_dim) : 0u;
    const uint32_t n_out = n_slots + (has_shared ? 1u : 0u);
    core_moe_mv_args args = { n_tokens, n_slots, ff_dim, out_dim, weight_type, row_bytes, expert_bytes,
                              has_shared ? 1u : 0u, has_shared ? shared_type : 0u, sh_row_bytes, n_total_expert, 0u,
                              core_moe_window_first(n_total_expert), has_shared ? 1u : 0u, 0u, 0.0f, 0u };
    ds4_core_bind b[5];
    if (n_tokens == 0 || n_slots == 0 || row_bytes == 0 || (ff_dim % 32u) != 0 || out_dim == 0 ||
        (has_shared && sh_row_bytes == 0) ||
        !core_moe_bind_experts(&b[0], model_map, model_size, down_offset, expert_bytes, n_total_expert, "moe down experts") ||
        (weight_type == 14u && (b[0].off & 1u) != 0u) ||
        !ds4_core_bind_tensor(&b[3], mid, (uint64_t)n_tokens * n_out * ff_dim * sizeof(float), "moe mid") ||
        !ds4_core_bind_tensor(&b[4], part, (uint64_t)n_tokens * n_out * out_dim * sizeof(float), "moe partial")) {
        return 0;
    }
    b[1] = (ds4_core_bind){ g_core_moe_tiles_pairs, 0 };
    b[2] = (ds4_core_bind){ g_core_moe_tiles_list, 0 };
    int kernel;
    uint32_t nsg;
    if (weight_type == 16u) {
        const uint32_t inr = core_moe_iq2_nr("DS4_CORE_MOE_IQ2_TILED_DOWN_NR", out_dim >= 1024u ? 4u : 2u);
        kernel = inr == 4u ? DS4_CORE_MOE_K_MV_DOWN_IQ2XXS_TILED_NR4 :
                 inr == 2u ? DS4_CORE_MOE_K_MV_DOWN_IQ2XXS_TILED_NR2 : DS4_CORE_MOE_K_MV_DOWN_IQ2XXS_TILED;
        nsg = 8u;
    } else if (weight_type == 39u) {
        kernel = g_core_moe_tiles_width <= 4u ? DS4_CORE_MOE_K_MV_DOWN_MXFP4_TILED_W4 : DS4_CORE_MOE_K_MV_DOWN_MXFP4_TILED;
        nsg = 4u;
    } else if (weight_type == 10u) {
        kernel = (ff_dim % 256u) == 0u ? DS4_CORE_MOE_K_MV_DOWN_Q2K_EXACT_TILED : DS4_CORE_MOE_K_MV_DOWN_Q2K_TILED;
        nsg = 4u;
    } else if (weight_type == 14u) {
        kernel = DS4_CORE_MOE_K_MV_DOWN_Q6K_TILED;
        nsg = 4u;
    } else {
        kernel = g_core_moe_tiles_width <= 4u ? DS4_CORE_MOE_K_MV_DOWN_Q4K_TILED_W4 : DS4_CORE_MOE_K_MV_DOWN_Q4K_TILED;
        nsg = (uint32_t)ds4_gpu_env_u64("DS4_CORE_MOE_TILED_Q4K_DOWN_NSG", 4u, 1u, 8u);
    }
    if (!core_moe_dispatch_indirect(kernel, &args, sizeof(args), b, 5,
                                    g_core_moe_tiles_indirect, 3u * sizeof(uint32_t), MTLSizeMake(32u * nsg, 1, 1))) {
        return 0;
    }
    if (has_shared) {
        ds4_core_bind sb[3];
        const uint64_t shared_bytes = (uint64_t)sh_row_bytes * out_dim;
        if (!ds4_core_bind_weight(&sb[0], model_map, model_size, shared_down_offset, shared_bytes, "shared down")) {
            return 0;
        }
        sb[1] = b[3];
        sb[2] = b[4];
        if (core_moe_mv_tiled_shared_fast(shared_type, ff_dim, sh_row_bytes, sb[1].off, sb[0].off, 0u)) {
            const uint32_t nt = n_tokens <= 2u ? 2u :
                                n_tokens <= 4u ? 4u :
                                (n_tokens <= 8u || getenv("DS4_METAL_DISABLE_MOE_SHARED_T16") != NULL) ? 8u : 16u;
            const int sk = nt == 2u ? DS4_CORE_MOE_K_MV_SHARED_DOWN_Q8_0_T2 :
                           nt == 4u ? DS4_CORE_MOE_K_MV_SHARED_DOWN_Q8_0_T4 :
                           nt == 8u ? DS4_CORE_MOE_K_MV_SHARED_DOWN_Q8_0_T8 :
                                      DS4_CORE_MOE_K_MV_SHARED_DOWN_Q8_0_T16;
            const uint32_t s_nsg = (uint32_t)ds4_gpu_env_u64("DS4_CORE_MOE_SHARED_NSG", 4u, 1u, 8u);
            const int ok = core_moe_dispatch(sk, &args, sizeof(args), sb, 3,
                                             MTLSizeMake((out_dim + s_nsg - 1u) / s_nsg,
                                                         (n_tokens + nt - 1u) / nt, 1),
                                             MTLSizeMake(32u * s_nsg, 1, 1), 0);
            if (ok) g_core_moe_tiled_shared_fast_calls++;
            return ok;
        }
        const uint32_t s_nsg = 4u, s_rtg = 2u * s_nsg;
        return core_moe_dispatch(DS4_CORE_MOE_K_MV_SHARED_DOWN, &args, sizeof(args), sb, 3,
                                 MTLSizeMake((out_dim + s_rtg - 1u) / s_rtg, 1, 1),
                                 MTLSizeMake(32u * s_nsg, 1, 1), 0);
    }
    return 1;
}

int ds4_gpu_core_moe_mm_tensor(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              gate_offset,
        uint64_t              up_offset,
        uint64_t              down_offset,
        uint32_t              gate_type,
        uint32_t              up_type,
        uint32_t              down_type,
        uint64_t              gate_expert_bytes,
        uint64_t              gate_row_bytes,
        uint64_t              up_expert_bytes,
        uint64_t              down_expert_bytes,
        uint64_t              down_row_bytes,
        uint32_t              in_dim,
        uint32_t              mid_dim,
        uint32_t              out_dim,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *weights,
        uint32_t              n_total_expert,
        uint32_t              n_expert,
        float                 swiglu_clamp,
        const ds4_gpu_tensor *x,
        uint32_t              n_tokens) {
    if (g_quality_mode || getenv("DS4_METAL_DISABLE_GLM_MOE_NAX") != NULL) return 0;
    const bool tp = g_tp_split_world > 1;
    if (tp && ds4_gpu_env_bool("DS4_GLM_TP_MOE_NAX") == 0) return 0;
    if (gate_type != up_type || !core_moe_mm_nax(gate_type) || !core_moe_mm_nax(down_type)) return 0;
    if (core_moe_mm_nax_comp(gate_type) || core_moe_mm_nax_comp(down_type)) return 0;
    if (n_tokens < core_moe_nax_min_tokens() || n_expert == 0 || n_expert > 16u || n_total_expert > 512u ||
        (in_dim % 64u) != 0 || (mid_dim % 64u) != 0) return 0;
    const uint32_t gate_rb = core_moe_expert_row_bytes(gate_type, in_dim);
    const uint32_t down_dim = down_type == 10u ? (mid_dim + 255u) / 256u * 256u : mid_dim;
    const uint32_t down_rb = core_moe_expert_row_bytes(down_type, down_dim);
    if (gate_rb != gate_row_bytes || (uint64_t)gate_rb * mid_dim != gate_expert_bytes ||
        up_expert_bytes != gate_expert_bytes ||
        down_rb != down_row_bytes || (uint64_t)down_rb * out_dim != down_expert_bytes) return 0;
    if (tp) {
        selected = ds4_gpu_tp_slot_mask(selected, n_tokens, n_expert, 0u);
        if (!selected) return 0;
    }

    const uint64_t list_cap = n_tokens;
    ds4_gpu_tensor *lists = core_moe_nax_scratch(&g_core_moe_mm_lists, &g_core_moe_mm_lists_bytes,
                                              (uint64_t)n_total_expert * list_cap * sizeof(int32_t));
    ds4_gpu_tensor *counts = core_moe_nax_scratch(&g_core_moe_mm_counts, &g_core_moe_mm_counts_bytes,
                                               (uint64_t)n_total_expert * sizeof(int32_t));
    ds4_gpu_tensor *part = core_moe_nax_scratch(&g_core_moe_mm_part, &g_core_moe_mm_part_bytes,
                                             (uint64_t)n_tokens * n_expert * out_dim * sizeof(float));
    if (!lists || !counts || !part) return 0;
    const bool no_nax16_down = core_moe_nax16_down_kernel(down_type) < 0;
    const bool write_all = (out_dim % 4u) != 0u || (ds4_gpu_tensor_offset(part) & 15u) != 0u ||
                           (no_nax16_down && down_type != 14u) ||
                           ds4_gpu_env_bool("DS4_QWEN4_MOE_MID_NAXSG") == 0 ||
                           ds4_gpu_env_bool("DS4_QWEN4_MOE_DOWN_NAXSG") == 0 ||
                           core_moe_naxsg_pinned(gate_type) || core_moe_naxsg_pinned(down_type);
    const uint32_t mid_bm = !tp && !write_all
        ? core_moe_pick_routed_bm((uint64_t)n_tokens * n_expert, n_total_expert, in_dim, mid_dim / 32u)
        : 0u;
    const uint32_t down_bm = !tp && !write_all && (out_dim % 64u) == 0u
        ? core_moe_pick_routed_bm((uint64_t)n_tokens * n_expert, n_total_expert, mid_dim, out_dim / 64u)
        : 0u;
    const bool sorted_only_safe = !tp && !write_all && mid_bm > 0u && down_bm > 0u &&
        core_moe_mm_nax(gate_type) != 0u && core_moe_mm_nax(down_type) != 0u &&
        !core_moe_mm_nax_fx(gate_type) && !core_moe_mm_nax_comp(gate_type) &&
        !core_moe_mm_nax_fx(down_type) && !core_moe_mm_nax_comp(down_type) &&
        ds4_gpu_env_bool("DS4_QWEN4_MOE_MID_NAXSG") != 0 &&
        ds4_gpu_env_bool("DS4_QWEN4_MOE_DOWN_NAXSG") != 0 &&
        ds4_gpu_env_bool("DS4_QWEN4_MOE_MID_ROUTED") != 0 &&
        ds4_gpu_env_bool("DS4_QWEN4_MOE_DOWN_ROUTED") != 0 &&
        ((gate_type != 16u && gate_type != 10u) || ds4_gpu_env_bool("DS4_CORE_MOE_ROUTED_IQ2") != 0) &&
        ((down_type != 16u && down_type != 10u) || ds4_gpu_env_bool("DS4_CORE_MOE_ROUTED_IQ2") != 0) &&
        (gate_type != 12u || core_moe_q4k_vec(gate_type)) &&
        (down_type != 12u || core_moe_q4k_vec(down_type)) &&
        (out_dim % 64u) == 0u && n_total_expert <= 1024u &&
        core_moe_routed_type_ok(gate_type, in_dim, mid_dim, (NSUInteger)gate_offset, mid_bm, true) &&
        core_moe_routed_type_ok(gate_type, in_dim, mid_dim, (NSUInteger)up_offset, mid_bm, true) &&
        core_moe_routed_type_ok(down_type, mid_dim, out_dim, (NSUInteger)down_offset, down_bm, false) &&
        core_moe_routed_tiles_pipe(mid_bm) != nil &&
        core_moe_routed_mid_pipe(gate_type, mid_bm, false) != nil &&
        core_moe_routed_tiles_pipe(down_bm) != nil &&
        core_moe_routed_down_pipe(down_type, down_bm, false, false) != nil;
    const uint64_t mid_need = sorted_only_safe ? sizeof(float) : (uint64_t)n_tokens * n_expert * mid_dim * sizeof(float);
    ds4_gpu_tensor *mid = core_moe_nax_scratch(&g_core_moe_mm_mid, &g_core_moe_mm_mid_bytes, mid_need);
    const bool allow_pbf16 = !g_quality_mode && !core_moe_walk() && (out_dim % 64u) == 0u &&
                             ds4_gpu_env_bool("DS4_CORE_MOE_PART_BF16") != 0;
    if (!mid) return 0;
    const bool skip_nax16 = no_nax16_down || (down_type == 39u && ds4_gpu_env_bool("DS4_CORE_MOE_NAX16") < 0);
    if (!tp) {
        if (!ds4_gpu_core_moe_build_lists_tensor(lists, counts, selected, n_tokens, n_expert,
                                                 n_total_expert, (uint32_t)list_cap)) return 0;
        g_core_moe_mm_skip_nax16 = skip_nax16;
        g_core_moe_mm_no_nax16_down = no_nax16_down;
        const int mid_ok = core_moe_mm_mid_impl(mid, x, lists, counts, model_map, model_size, gate_offset, up_offset,
                                                gate_type, n_total_expert, n_tokens, n_expert, n_expert,
                                                in_dim, mid_dim, (uint32_t)list_cap, swiglu_clamp, write_all);
        g_core_moe_mm_skip_nax16 = false;
        g_core_moe_mm_no_nax16_down = false;
        bool wrote_pbf16 = false;
        return mid_ok &&
               core_moe_mm_down_impl(part, mid, lists, counts, model_map, model_size, down_offset,
                                     down_type, n_total_expert, n_tokens, n_expert, n_expert,
                                     mid_dim, out_dim, (uint32_t)list_cap,
                                     allow_pbf16 ? weights : NULL, &wrote_pbf16) &&
               core_moe_reduce_ex(out, part, wrote_pbf16 ? NULL : weights, NULL, NULL, NULL, NULL, NULL,
                                  n_tokens, n_expert, n_expert, out_dim, 0u, wrote_pbf16);
    }
    uint32_t window_first = 0, window_count = 0;
    int32_t own_first = 0, own_count = 0;
    ds4_gpu_tp_expert_range(n_total_expert, &window_first, &window_count);
    ds4_gpu_tp_own_fill(n_total_expert, &own_first, &own_count);
    const uint32_t per = n_total_expert / (uint32_t)g_tp_split_world;
    const uint32_t mask_first = own_count > 0 ? (uint32_t)own_first : (uint32_t)g_tp_split_rank * per;
    const uint32_t mask_count = own_count > 0 ? (uint32_t)own_count
        : g_tp_split_rank + 1 == g_tp_split_world ? n_total_expert - mask_first : per;
    if (window_count == 0 || mask_count == 0 ||
        mask_first < window_first ||
        mask_first + mask_count > window_first + window_count) return 0;
    const uint64_t slots = (uint64_t)n_tokens * n_expert;
    const ds4_gpu_tensor *ids = selected;
    if (mask_count < n_total_expert) {
        ds4_gpu_tensor *owned = core_moe_nax_scratch(&g_core_moe_mm_owned, &g_core_moe_mm_owned_bytes,
                                                     slots * sizeof(int32_t));
        if (!owned ||
            !ds4_gpu_zero_or_copy_tensor_ordered(owned, selected, slots * sizeof(int32_t), "moe_tp_owned_copy") ||
            !ds4_gpu_core_moe_tp_owner_mask_tensor(owned, (uint32_t)slots, mask_first, mask_count)) {
            return 0;
        }
        ids = owned;
    }
    static int said;
    if (!said) {
        said = 1;
        fprintf(stderr, "ds4: routed prefill on the tensor units: rank %d computes experts %u+%u "
                        "of the window %u+%u\n", (int)g_tp_split_rank, mask_first, mask_count,
                window_first, window_count);
    }
    const uint32_t was_first = g_core_moe_expert_first, was_count = g_core_moe_expert_count;
    ds4_gpu_core_moe_set_expert_window(window_first, window_count);
    int ok = ds4_gpu_core_moe_build_lists_tensor(lists, counts, ids, n_tokens, n_expert,
                                                 n_total_expert, (uint32_t)list_cap);
    if (ok) {
        g_core_moe_mm_skip_nax16 = skip_nax16;
        g_core_moe_mm_no_nax16_down = no_nax16_down;
        ok = core_moe_mm_mid_impl(mid, x, lists, counts, model_map, model_size, gate_offset, up_offset,
                                  gate_type, n_total_expert, n_tokens, n_expert, n_expert,
                                  in_dim, mid_dim, (uint32_t)list_cap, swiglu_clamp, write_all);
        g_core_moe_mm_skip_nax16 = false;
        g_core_moe_mm_no_nax16_down = false;
    }
    bool wrote_pbf16 = false;
    ok = ok &&
        core_moe_mm_down_impl(part, mid, lists, counts, model_map, model_size, down_offset,
                              down_type, n_total_expert, n_tokens, n_expert, n_expert,
                              mid_dim, out_dim, (uint32_t)list_cap,
                              allow_pbf16 ? weights : NULL, &wrote_pbf16) &&
        core_moe_reduce_ex(out, part, wrote_pbf16 ? NULL : weights, NULL, NULL, NULL, NULL, ids,
                           n_tokens, n_expert, n_expert, out_dim, 0u, wrote_pbf16);
    ds4_gpu_core_moe_set_expert_window(was_first, was_count);
    return ok;
}

static int ds4_core_quant_mm_bf16_encode(
        id<MTLCommandBuffer> cb,
        id<MTLBuffer>        wbuf,
        NSUInteger           woff,
        id<MTLBuffer>        xbuf,
        NSUInteger           xoff,
        id<MTLBuffer>        outbuf,
        NSUInteger           outoff,
        uint32_t             qt,
        uint32_t             in_dim,
        uint32_t             out_dim,
        uint32_t             out_stride,
        uint32_t             out_col0,
        uint32_t             batch) {
    const uint32_t q_align = qt == 39u ? 32u : 256u;
    const uint32_t w_align = qt == 10u ? 4u : qt == 16u ? 2u : 1u;
    if (!cb || !wbuf || !xbuf || !outbuf || g_quality_mode ||
        (qt != 16u && qt != 10u && qt != 39u) ||
        batch == 0 || in_dim == 0 || (in_dim % 64u) != 0 || (in_dim % q_align) != 0 ||
        out_dim == 0 || (out_dim % 4u) != 0 || out_stride < out_col0 + out_dim ||
        (out_col0 % 4u) != 0u || (out_stride % 4u) != 0u ||
        (xoff & 15u) != 0u || (outoff & 15u) != 0u || (woff & (w_align - 1u)) != 0u) {
        return 0;
    }
    const uint32_t row_bytes = core_moe_expert_row_bytes(qt, in_dim);
    if (row_bytes == 0) return 0;
    const NSUInteger w_bytes = [wbuf length];
    const NSUInteger out_bytes = [outbuf length];
    if (woff > w_bytes || (uint64_t)out_dim * row_bytes > (uint64_t)(w_bytes - woff) ||
        outoff > out_bytes || (uint64_t)batch * out_stride * sizeof(float) > (uint64_t)(out_bytes - outoff)) {
        return 0;
    }
    const bool mpp = ds4_gpu_mpp_available() != 0;
    const bool use_bm16 = mpp && batch <= 32u && ds4_gpu_env_bool("DS4_CORE_QUANT_MM_BF16_BM16") != 0;
    const uint32_t bm = mpp ? (use_bm16 ? 16u : 64u) : 32u;
    const NSUInteger n_threads = use_bm16 ? 64u : 128u;
    const int kernel = mpp
        ? (use_bm16
           ? (qt == 16u ? DS4_CORE_MOE_K_QUANT_MM_BF16_BM16_IQ2
            : qt == 10u ? DS4_CORE_MOE_K_QUANT_MM_BF16_BM16_Q2K
                        : DS4_CORE_MOE_K_QUANT_MM_BF16_BM16_MXFP4)
           : (qt == 16u ? DS4_CORE_MOE_K_QUANT_MM_BF16_IQ2
            : qt == 10u ? DS4_CORE_MOE_K_QUANT_MM_BF16_Q2K
                        : DS4_CORE_MOE_K_QUANT_MM_BF16_MXFP4))
        : (qt == 16u ? DS4_CORE_MOE_K_QUANT_MM_BF16_M3_IQ2
         : qt == 10u ? DS4_CORE_MOE_K_QUANT_MM_BF16_M3_Q2K
                     : DS4_CORE_MOE_K_QUANT_MM_BF16_M3_MXFP4);
    if (!g_core_moe_pipelines[kernel]) {
        g_core_moe_pipelines[kernel] = ds4_gpu_get_pipeline(core_moe_kernel_names[kernel]);
        if (!g_core_moe_pipelines[kernel]) return 0;
    }
    const BOOL saved_conc = ds4_core_mm_pause_conc();
    id<MTLBuffer> bfbuf = ds4_core_mm_ensure_bf16_x(cb, xbuf, xoff, (uint64_t)batch * in_dim);
    if (!bfbuf) {
        ds4_core_mm_resume_conc(saved_conc);
        return 0;
    }
    const core_moe_mm_args args = {
        batch, out_col0, out_stride, in_dim, out_dim, qt, row_bytes, 0u,
        0u, 1u, 1u, 0u, 0u, 0u, 0u, 0.0f
    };
    const NSUInteger tg_mem = mpp ? (2u * 64u * 72u * sizeof(uint16_t)) : ((64u + 32u) * 36u * sizeof(float));
    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    if (!enc) {
        ds4_core_mm_resume_conc(saved_conc);
        return 0;
    }
    [enc setComputePipelineState:g_core_moe_pipelines[kernel]];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:wbuf offset:woff atIndex:1];
    [enc setBuffer:bfbuf offset:0 atIndex:2];
    [enc setBuffer:outbuf offset:outoff atIndex:3];
    [enc setThreadgroupMemoryLength:tg_mem atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake((out_dim + 63u) / 64u, (batch + bm - 1u) / bm, 1)
         threadsPerThreadgroup:MTLSizeMake(n_threads, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    ds4_core_mm_resume_conc(saved_conc);
    return 1;
}

bool ds4_gpu_core_moe_mm_relu2_bf16_available(void) {
    return (g_initialized || ds4_gpu_init()) && !g_quality_mode;
}

int ds4_gpu_core_moe_mm_relu2_bf16_tensor(
        ds4_gpu_tensor       *part,
        const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *selected,
        ds4_gpu_tensor       *owned_out,
        ds4_gpu_tensor       *scratch_xs,
        ds4_gpu_tensor       *scratch_mids,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              up_offset,
        uint64_t              down_offset,
        uint32_t              up_type,
        uint32_t              down_type,
        uint32_t              n_total_expert,
        uint32_t              own_first,
        uint32_t              own_count,
        uint32_t              n_tokens,
        uint32_t              n_slots,
        uint32_t              in_dim,
        uint32_t              ff_dim,
        uint32_t              out_dim,
        float                 clamp_scale) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (g_quality_mode || !part || !x || !selected || !model_map) return 0;
    if ((up_type != 16u && up_type != 10u && up_type != 39u) ||
        (down_type != 16u && down_type != 10u && down_type != 39u)) return 0;
    const uint32_t up_align = up_type == 39u ? 32u : 256u;
    const uint32_t dn_align = down_type == 39u ? 32u : 256u;
    if (n_tokens == 0 || n_slots == 0 || n_total_expert == 0 || n_total_expert > 512u ||
        own_count == 0 || own_first > n_total_expert || own_count > n_total_expert - own_first ||
        in_dim == 0 || (in_dim % 64u) != 0 || (in_dim % up_align) != 0 ||
        ff_dim == 0 || (ff_dim % 64u) != 0 || (ff_dim % dn_align) != 0 ||
        out_dim == 0 || (out_dim % 4u) != 0) {
        return 0;
    }
    const uint32_t up_rb = core_moe_expert_row_bytes(up_type, in_dim);
    const uint32_t dn_rb = core_moe_expert_row_bytes(down_type, ff_dim);
    if (!up_rb || !dn_rb) return 0;
    const uint64_t up_exp_bytes = (uint64_t)up_rb * ff_dim;
    const uint64_t dn_exp_bytes = (uint64_t)dn_rb * out_dim;
    const uint64_t slots = (uint64_t)n_tokens * n_slots;
    const uint64_t xs_bytes = slots * in_dim * sizeof(uint16_t);
    const uint64_t mids_bytes = slots * ff_dim * sizeof(uint16_t);
    const uint64_t part_bytes = slots * out_dim * sizeof(float);
    if (ds4_gpu_tensor_bytes(x) < (uint64_t)n_tokens * in_dim * sizeof(float) ||
        ds4_gpu_tensor_bytes(selected) < slots * sizeof(int32_t) ||
        ds4_gpu_tensor_bytes(part) < part_bytes ||
        (owned_out && ds4_gpu_tensor_bytes(owned_out) < slots * sizeof(int32_t)) ||
        (ds4_gpu_tensor_offset(x) & 15u) != 0u ||
        (ds4_gpu_tensor_offset(part) & 15u) != 0u) {
        return 0;
    }

    ds4_core_bind ub[5];
    ds4_core_bind db[6];
    const uint32_t up_w_align = up_type == 10u ? 4u : up_type == 16u ? 2u : 1u;
    const uint32_t dn_w_align = down_type == 10u ? 4u : down_type == 16u ? 2u : 1u;
    if (!ds4_core_bind_weight(&ub[0], model_map, model_size,
                              up_offset + (uint64_t)own_first * up_exp_bytes,
                              (uint64_t)own_count * up_exp_bytes, "moe up experts") ||
        !ds4_core_bind_weight(&db[0], model_map, model_size,
                              down_offset + (uint64_t)own_first * dn_exp_bytes,
                              (uint64_t)own_count * dn_exp_bytes, "moe down experts") ||
        (ub[0].off & (up_w_align - 1u)) != 0u ||
        (db[0].off & (dn_w_align - 1u)) != 0u) {
        return 0;
    }

    const uint32_t list_cap = n_tokens;
    ds4_gpu_tensor *lists = core_moe_nax_scratch(&g_core_moe_mm_lists, &g_core_moe_mm_lists_bytes,
                                                 (uint64_t)n_total_expert * list_cap * sizeof(int32_t));
    ds4_gpu_tensor *counts = core_moe_nax_scratch(&g_core_moe_mm_counts, &g_core_moe_mm_counts_bytes,
                                                  (uint64_t)n_total_expert * sizeof(int32_t));
    ds4_gpu_tensor *offs = core_moe_nax_scratch(&g_core_moe_nax_sorted_offs, &g_core_moe_nax_sorted_offs_bytes,
                                                (uint64_t)n_total_expert * sizeof(uint32_t));
    ds4_gpu_tensor *xs = (scratch_xs && ds4_gpu_tensor_buffer(scratch_xs) &&
                          ds4_gpu_tensor_bytes(scratch_xs) >= xs_bytes &&
                          (ds4_gpu_tensor_offset(scratch_xs) & 15u) == 0u &&
                          ds4_gpu_tensor_buffer(scratch_xs) != ds4_gpu_tensor_buffer(x))
        ? scratch_xs
        : core_moe_nax_scratch(&g_core_moe_nax_sorted_x, &g_core_moe_nax_sorted_x_bytes, xs_bytes);
    ds4_gpu_tensor *mids = (scratch_mids && ds4_gpu_tensor_buffer(scratch_mids) &&
                            ds4_gpu_tensor_bytes(scratch_mids) >= mids_bytes &&
                            (ds4_gpu_tensor_offset(scratch_mids) & 7u) == 0u)
        ? scratch_mids
        : core_moe_nax_scratch(&g_core_moe_nax_sorted_mid, &g_core_moe_nax_sorted_mid_bytes, mids_bytes);
    if (!lists || !counts || !offs || !xs || !mids) return 0;
    if ((ds4_gpu_tensor_offset(xs) & 15u) != 0u ||
        (ds4_gpu_tensor_offset(mids) & 7u) != 0u ||
        ds4_gpu_tensor_buffer(xs) == ds4_gpu_tensor_buffer(x) ||
        ds4_gpu_tensor_buffer(xs) == ds4_gpu_tensor_buffer(mids) ||
        ds4_gpu_tensor_buffer(mids) == ds4_gpu_tensor_buffer(part)) {
        return 0;
    }

    const ds4_gpu_tensor *ids = selected;
    if (own_count < n_total_expert) {
        ds4_gpu_tensor *owned = owned_out ? owned_out
            : core_moe_nax_scratch(&g_core_moe_mm_owned, &g_core_moe_mm_owned_bytes, slots * sizeof(int32_t));
        if (!owned ||
            !ds4_gpu_zero_or_copy_tensor_ordered(owned, selected, slots * sizeof(int32_t), "moe_tp_owned_copy") ||
            !ds4_gpu_core_moe_tp_owner_mask_tensor(owned, (uint32_t)slots, own_first, own_count)) {
            return 0;
        }
        ids = owned;
    } else if (owned_out && owned_out != selected) {
        if (!ds4_gpu_zero_or_copy_tensor_ordered(owned_out, selected, slots * sizeof(int32_t), "moe_tp_owned_copy")) return 0;
    }

    if (!ds4_gpu_core_moe_build_lists_tensor(lists, counts, ids, n_tokens, n_slots, n_total_expert, list_cap)) {
        return 0;
    }

    const bool mpp = ds4_gpu_mpp_available() != 0;
    const uint64_t avg_tok = ((uint64_t)n_tokens * n_slots) / n_total_expert;
    uint32_t routed_bm = 0u;
    bool want_nax16 = false;
    if (mpp) {
        const char *me = getenv("DS4_CORE_MOE_RELU2_NAX_MODE");
        if (me && !strcmp(me, "old")) routed_bm = 0u;
        else if (me && !strcmp(me, "routed32")) routed_bm = 32u;
        else if (me && !strcmp(me, "routed64")) routed_bm = 64u;
        else if (me && !strcmp(me, "routed128")) routed_bm = 128u;
        else if (me && !strcmp(me, "nax16")) want_nax16 = true;
        else {
            const int ov16 = ds4_gpu_env_bool("DS4_CORE_MOE_NAX16");
            want_nax16 = ov16 >= 0
                ? ov16 != 0
                : (up_type != 39u && down_type != 39u && n_tokens <= 24u &&
                   core_moe_use_nax16(n_tokens, n_slots, own_count));
            if (!want_nax16 && (ff_dim % 64u) == 0u && (out_dim % 64u) == 0u) {
                const uint32_t min_cols = (ff_dim < out_dim ? ff_dim : out_dim) / 64u;
                const uint32_t min_in = in_dim < ff_dim ? in_dim : ff_dim;
                routed_bm = core_moe_pick_routed_bm(slots, own_count, min_in, min_cols);
            }
        }
    }
    const bool m3_bm64 = !mpp && avg_tok >= 20u;
    const uint32_t default_tiles = m3_bm64
        ? (avg_tok >= 96u ? 4u : avg_tok >= 48u ? 2u : 1u)
        : (n_tokens >= 1024u ? 4u : n_tokens >= 256u ? 2u : 1u);
    const uint32_t tiles = (uint32_t)ds4_gpu_env_u64("DS4_CORE_MOE_RELU2_TILES", default_tiles, 1u, 16u);
    const uint32_t exp_major = core_moe_mm_expert_major();
    const NSUInteger tg_mem = mpp
        ? (2u * 64u * 72u * sizeof(uint16_t))
        : (m3_bm64 ? ((64u + 64u) * 36u * sizeof(float)) : ((64u + 32u) * 36u * sizeof(float)));
    const NSUInteger tg_threads = m3_bm64 ? 256u : 128u;

    core_moe_mm_args gargs = {
        n_tokens, n_slots, n_slots, in_dim, ff_dim, up_type, up_rb, list_cap,
        up_exp_bytes, n_total_expert, tiles, 0u, exp_major, own_first, 0u, clamp_scale
    };
    const int up_q_idx = up_type == 16u ? 0 : up_type == 10u ? 1 : 2;
    const int dn_q_idx = down_type == 16u ? 0 : down_type == 10u ? 1 : 2;
    core_moe_mm_args dargs = {
        n_tokens, n_slots, n_slots, ff_dim, out_dim, down_type, dn_rb, list_cap,
        dn_exp_bytes, n_total_expert, tiles, 0u, exp_major, own_first, 0u, 0.0f
    };
    if (mpp && want_nax16) {
        const uint32_t max_tiles = (uint32_t)(slots / 16u) + own_count + 1u;
        ds4_gpu_tensor *tl = core_moe_nax_scratch(&g_core_moe_nax16_tiles, &g_core_moe_nax16_tiles_bytes,
                                                  (uint64_t)max_tiles * 16u);
        ds4_gpu_tensor *ind = core_moe_nax_scratch(&g_core_moe_nax16_indirect, &g_core_moe_nax16_indirect_bytes, 64u);
        if (!tl || !ind) return 0;
        const core_moe_nax16_tiles_args targs = {
            n_total_expert, own_first, own_count, 1u,
            (ff_dim + 63u) / 64u, (out_dim + 63u) / 64u, max_tiles, 0u
        };
        ds4_core_bind tb[4], gb16[4], ub16[4], db16[5];
        if (!ds4_core_bind_tensor(&tb[0], counts, (uint64_t)n_total_expert * sizeof(int32_t), "moe counts") ||
            !ds4_core_bind_tensor(&tb[1], offs, (uint64_t)n_total_expert * sizeof(uint32_t), "moe sorted offsets") ||
            !ds4_core_bind_tensor(&tb[2], tl, (uint64_t)max_tiles * 16u, "moe nax16 tiles") ||
            !ds4_core_bind_tensor(&tb[3], ind, 9u * sizeof(uint32_t), "moe nax16 indirect")) return 0;
        if (!core_moe_dispatch(DS4_CORE_MOE_K_MOE_NAX16_TILES, &targs, sizeof(targs), tb, 4,
                               MTLSizeMake(1, 1, 1), MTLSizeMake(512, 1, 1), 0)) return 0;
        if (!ds4_core_bind_tensor(&gb16[0], lists, (uint64_t)n_total_expert * list_cap * sizeof(int32_t), "moe lists") ||
            !ds4_core_bind_tensor(&gb16[1], x, (uint64_t)n_tokens * in_dim * sizeof(float), "moe input") ||
            !ds4_core_bind_tensor(&gb16[2], xs, xs_bytes, "moe sorted bf16 input")) return 0;
        gb16[3] = tb[2];
        if (!core_moe_dispatch_indirect_mem(DS4_CORE_MOE_K_MOE_NAX16_GATHER_BF16, &gargs, sizeof(gargs), gb16, 4,
                                            tb[3].buf, tb[3].off, MTLSizeMake(128, 1, 1), 0)) return 0;
        ub16[0] = ub[0];
        ub16[1] = gb16[2];
        if (!ds4_core_bind_tensor(&ub16[2], mids, mids_bytes, "moe sorted bf16 mid")) return 0;
        ub16[3] = tb[2];
        if (!core_moe_dispatch_indirect_mem(DS4_CORE_MOE_K_MOE_MM_UP_RELU2_NAX16_BF16_IQ2 + up_q_idx,
                                            &gargs, sizeof(gargs), ub16, 4,
                                            tb[3].buf, tb[3].off + 3u * sizeof(uint32_t),
                                            MTLSizeMake(64, 1, 1), tg_mem)) return 0;
        db16[0] = db[0];
        db16[1] = gb16[0];
        db16[2] = ub16[2];
        if (!ds4_core_bind_tensor(&db16[3], part, part_bytes, "moe partial")) return 0;
        db16[4] = tb[2];
        return core_moe_dispatch_indirect_mem(DS4_CORE_MOE_K_MOE_MM_DOWN_NAX16_BF16_IQ2 + dn_q_idx,
                                              &dargs, sizeof(dargs), db16, 5,
                                              tb[3].buf, tb[3].off + 6u * sizeof(uint32_t),
                                              MTLSizeMake(64, 1, 1), tg_mem);
    }
    ds4_core_bind gb[5];
    if (!ds4_core_bind_tensor(&gb[0], lists, (uint64_t)n_total_expert * list_cap * sizeof(int32_t), "moe lists") ||
        !ds4_core_bind_tensor(&gb[1], counts, (uint64_t)n_total_expert * sizeof(int32_t), "moe counts") ||
        !ds4_core_bind_tensor(&gb[2], x, (uint64_t)n_tokens * in_dim * sizeof(float), "moe input") ||
        !ds4_core_bind_tensor(&gb[3], xs, xs_bytes, "moe sorted bf16 input") ||
        !ds4_core_bind_tensor(&gb[4], offs, (uint64_t)n_total_expert * sizeof(uint32_t), "moe sorted offsets")) {
        return 0;
    }
    if (!core_moe_dispatch(DS4_CORE_MOE_K_MOE_GATHER_SORTED_BF16, &gargs, sizeof(gargs), gb, 5,
                           MTLSizeMake((n_tokens + 63u) / 64u, own_count, 1),
                           MTLSizeMake(256, 1, 1), 0)) {
        return 0;
    }

    if (!ds4_core_bind_tensor(&ub[1], counts, (uint64_t)n_total_expert * sizeof(int32_t), "moe counts") ||
        !ds4_core_bind_tensor(&ub[2], xs, xs_bytes, "moe sorted bf16 input") ||
        !ds4_core_bind_tensor(&ub[3], mids, mids_bytes, "moe sorted bf16 mid") ||
        !ds4_core_bind_tensor(&ub[4], offs, (uint64_t)n_total_expert * sizeof(uint32_t), "moe sorted offsets")) {
        return 0;
    }
    if (!ds4_core_bind_tensor(&db[1], lists, (uint64_t)n_total_expert * list_cap * sizeof(int32_t), "moe lists") ||
        !ds4_core_bind_tensor(&db[2], counts, (uint64_t)n_total_expert * sizeof(int32_t), "moe counts") ||
        !ds4_core_bind_tensor(&db[3], mids, mids_bytes, "moe sorted bf16 mid") ||
        !ds4_core_bind_tensor(&db[4], part, part_bytes, "moe partial") ||
        !ds4_core_bind_tensor(&db[5], offs, (uint64_t)n_total_expert * sizeof(uint32_t), "moe sorted offsets")) {
        return 0;
    }
    const uint32_t up_off_align = up_type == 10u ? 3u : up_type == 16u ? 1u : 0u;
    const uint32_t dn_off_align = down_type == 10u ? 3u : down_type == 16u ? 1u : 0u;
    if (mpp && routed_bm > 0u && ff_dim % 64u == 0u && out_dim % 64u == 0u && n_total_expert <= 1024u &&
        (ub[0].off & up_off_align) == 0u && (db[0].off & dn_off_align) == 0u) {
        const uint32_t bk = routed_bm == 128u ? 128u : 64u;
        const uint32_t bm = (in_dim % bk == 0u && ff_dim % bk == 0u) ? routed_bm : 64u;
        if (in_dim % 64u == 0u && ff_dim % 64u == 0u) {
            const uint32_t max_tiles = (uint32_t)((slots + bm - 1u) / bm) + n_total_expert;
            id<MTLComputePipelineState> pt = core_moe_routed_tiles_pipe(bm);
            id<MTLComputePipelineState> pu = core_moe_routed_up_relu2_pipe(up_type, bm);
            id<MTLComputePipelineState> pd = core_moe_routed_down_pipe(down_type, bm, true, false);
            ds4_gpu_tensor *tl = core_moe_nax_scratch(&g_core_moe_routed_tiles, &g_core_moe_routed_tiles_bytes, (uint64_t)max_tiles * 16u);
            ds4_gpu_tensor *tc = core_moe_nax_scratch(&g_core_moe_routed_tile_count, &g_core_moe_routed_tile_count_bytes, 16u);
            if (pt && pu && pd && tl && tc) {
                ds4_core_bind tb[4], rb_up[7], rb_dn[8];
                tb[0] = ub[1]; tb[1] = ub[4];
                if (!ds4_core_bind_tensor(&tb[2], tl, (uint64_t)max_tiles * 16u, "routed tiles") ||
                    !ds4_core_bind_tensor(&tb[3], tc, 16u, "routed tile count")) return 0;
                if (!ds4_core_dispatch_pipe(pt, "ergo routed tiles", &gargs, sizeof(gargs), tb, 4,
                                            MTLSizeMake(1, 1, 1), MTLSizeMake(1024, 1, 1))) return 0;
                for (int i = 0; i < 5; i++) rb_up[i] = ub[i];
                rb_up[5] = tb[2]; rb_up[6] = tb[3];
                const uint32_t up_cols = ff_dim / 64u;
                if (!ds4_core_dispatch_pipe(pu, "ergo routed up", &gargs, sizeof(gargs), rb_up, 7,
                                            core_moe_routed_grid(bm, up_cols, max_tiles),
                                            core_moe_routed_tptg(bm))) return 0;
                for (int i = 0; i < 6; i++) rb_dn[i] = db[i];
                rb_dn[6] = tb[2]; rb_dn[7] = tb[3];
                const uint32_t dn_cols = out_dim / 64u;
                return ds4_core_dispatch_pipe(pd, "ergo routed down", &dargs, sizeof(dargs), rb_dn, 8,
                                              core_moe_routed_grid(bm, dn_cols, max_tiles),
                                              core_moe_routed_tptg(bm));
            }
        }
    }
    const int uk = mpp
        ? (DS4_CORE_MOE_K_MOE_MM_UP_RELU2_NAXSG_DB_BF16_IQ2 + up_q_idx)
        : m3_bm64
        ? (DS4_CORE_MOE_K_MOE_MM_UP_RELU2_M3_BF16_BM64_IQ2 + up_q_idx)
        : (DS4_CORE_MOE_K_MOE_MM_UP_RELU2_M3_BF16_IQ2 + up_q_idx);
    if (!core_moe_dispatch(uk, &gargs, sizeof(gargs), ub, 5,
                           core_moe_mm_grid((ff_dim + 63u) / 64u, own_count, tiles, exp_major),
                           MTLSizeMake(tg_threads, 1, 1), tg_mem)) {
        return 0;
    }

    const int dk = mpp
        ? (DS4_CORE_MOE_K_MOE_MM_DOWN_NAXSG_DB_BF16_IQ2 + dn_q_idx)
        : m3_bm64
        ? (DS4_CORE_MOE_K_MOE_MM_DOWN_M3_BF16_BM64_IQ2 + dn_q_idx)
        : (DS4_CORE_MOE_K_MOE_MM_DOWN_M3_BF16_IQ2 + dn_q_idx);
    return core_moe_dispatch(dk, &dargs, sizeof(dargs), db, 6,
                             core_moe_mm_grid((out_dim + 63u) / 64u, own_count, tiles, exp_major),
                             MTLSizeMake(tg_threads, 1, 1), tg_mem);
}

static bool core_moe_model_vector(const void *model_map, uint64_t model_size, uint64_t offset, uint64_t bytes,
                                  id<MTLBuffer> __strong *buf, uint64_t *inner) {
    if (!model_map || offset > model_size || bytes > model_size - offset) return false;
    *buf = ds4_gpu_wrap_model_range(model_map, model_size, offset, bytes, inner);
    return *buf != nil;
}

int ds4_gpu_core_moe_reduce_norm_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *part, const ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *selected, int partial_i64,
        const void *model_map, uint64_t model_size, uint64_t norm_offset,
        uint32_t n_tokens, uint32_t n_slots, uint32_t part_stride, uint32_t dim, float eps) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    const uint64_t out_elem = partial_i64 ? sizeof(int64_t) : sizeof(float);
    if (n_tokens == 0 || n_slots == 0 || part_stride < n_slots || dim == 0 || dim > 4096u || !(eps > 0.0f) ||
        !out || !ds4_gpu_tensor_buffer(out) || ds4_gpu_tensor_bytes(out) < (uint64_t)n_tokens * dim * out_elem ||
        !part || !ds4_gpu_tensor_buffer(part) || ds4_gpu_tensor_bytes(part) < (uint64_t)n_tokens * part_stride * dim * sizeof(float) ||
        !weights || !ds4_gpu_tensor_buffer(weights) || ds4_gpu_tensor_bytes(weights) < (uint64_t)n_tokens * n_slots * sizeof(float)) return 0;
    @autoreleasepool {
        id<MTLBuffer> norm = nil;
        uint64_t norm_in = 0;
        if (!core_moe_model_vector(model_map, model_size, norm_offset, (uint64_t)dim * sizeof(float), &norm, &norm_in)) return 0;
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_core_moe_reduce_norm");
        if (!pipeline) return 0;
        if (selected && (!ds4_gpu_tensor_buffer(selected) ||
                         ds4_gpu_tensor_bytes(selected) < (uint64_t)n_tokens * n_slots * sizeof(int32_t))) return 0;
        const struct { uint32_t n_tokens, n_slots, part_stride, dim; float eps; uint32_t has_selected, partial_i64; } args =
            { n_tokens, n_slots, part_stride, dim, eps, selected ? 1u : 0u, partial_i64 ? 1u : 0u };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(out) offset:ds4_gpu_tensor_offset(out) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(part) offset:ds4_gpu_tensor_offset(part) atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(weights) offset:ds4_gpu_tensor_offset(weights) atIndex:3];
        [enc setBuffer:norm offset:norm_in atIndex:4];
        const ds4_gpu_tensor *sel = selected ? selected : weights;
        [enc setBuffer:ds4_gpu_tensor_buffer(sel) offset:ds4_gpu_tensor_offset(sel) atIndex:5];
        [enc setBuffer:ds4_gpu_tensor_buffer(out) offset:ds4_gpu_tensor_offset(out) atIndex:6];
        const bool out_aligned = partial_i64
            ? ((ds4_gpu_tensor_offset(out) & 7u) == 0u)
            : ((ds4_gpu_tensor_offset(out) & 15u) == 0u);
        const bool fast_one_pass = (dim & 127u) == 0u && dim <= 4096u && n_slots <= 8u &&
            out_aligned && ((ds4_gpu_tensor_offset(part) | norm_in) & 15u) == 0u &&
            (NSUInteger)(dim >> 2u) <= pipeline.maxTotalThreadsPerThreadgroup;
        const int one_pass = fast_one_pass || getenv("DS4_CORE_MOE_REDUCE_ONE_PASS") != NULL;
        const uint64_t scale_bytes = (uint64_t)n_tokens * n_slots * sizeof(float);
        id<MTLComputePipelineState> ps = one_pass ? nil : ds4_gpu_get_pipeline("kernel_core_moe_reduce_norm_scale");
        id<MTLComputePipelineState> pc = one_pass ? nil : ds4_gpu_get_pipeline("kernel_core_moe_reduce_norm_combine");
        ds4_gpu_tensor *scale = ps && pc
            ? core_moe_nax_scratch(&g_core_moe_reduce_scale, &g_core_moe_reduce_scale_bytes, scale_bytes)
            : NULL;
        if (scale) {
            [enc setThreadgroupMemoryLength:8u * sizeof(float) atIndex:0];
            [enc setComputePipelineState:ps];
            [enc setBuffer:ds4_gpu_tensor_buffer(scale) offset:ds4_gpu_tensor_offset(scale) atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(n_slots, n_tokens, 1)
                 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc setComputePipelineState:pc];
            [enc setBuffer:ds4_gpu_tensor_buffer(out) offset:ds4_gpu_tensor_offset(out) atIndex:1];
            [enc setBuffer:ds4_gpu_tensor_buffer(scale) offset:ds4_gpu_tensor_offset(scale) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(dim, n_tokens, 1)
               threadsPerThreadgroup:MTLSizeMake(MIN(dim, 256u), 1, 1)];
        } else {
            const NSUInteger nth = fast_one_pass ? (NSUInteger)(dim >> 2u) : 256u;
            const NSUInteger smem = fast_one_pass ? (NSUInteger)n_slots * 32u * sizeof(float) : 8u * sizeof(float);
            [enc setThreadgroupMemoryLength:smem atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(n_tokens, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
        }
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "core expert reduce with per-slot norm");
    }
}

typedef struct {
    uint32_t n, dim;
    uint64_t row_bytes;
} core_moe_exact_elements;

static int core_moe_exact_elementwise_encode(id<MTLCommandBuffer> cb, const char *kernel,
                                             id<MTLBuffer> out, NSUInteger out_off, id<MTLBuffer> a,
                                             NSUInteger a_off, id<MTLBuffer> b, NSUInteger b_off,
                                             const void *args, NSUInteger args_size, uint32_t n) {
    id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline(kernel);
    id<MTLComputeCommandEncoder> enc = (cb && pipeline) ? ds4_gpu_compute_encoder(cb) : nil;
    if (!enc) return 0;
    [enc setComputePipelineState:pipeline];
    [enc setBuffer:out offset:out_off atIndex:0];
    [enc setBuffer:a offset:a_off atIndex:1];
    if (b) [enc setBuffer:b offset:b_off atIndex:2];
    [enc setBytes:args length:args_size atIndex:(b ? 3 : 2)];
    [enc dispatchThreadgroups:MTLSizeMake(((uint64_t)n + 255u) / 256u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return 1;
}

static int core_moe_exact_elementwise(const char *kernel, ds4_gpu_tensor *out, const ds4_gpu_tensor *a,
                                      const ds4_gpu_tensor *b, const void *args, NSUInteger args_size, uint32_t n,
                                      uint64_t out_bytes, uint64_t in_bytes, bool compact) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!n || !out || !a || !ds4_gpu_tensor_buffer(out) || !ds4_gpu_tensor_buffer(a) ||
        ds4_gpu_tensor_bytes(out) < out_bytes || ds4_gpu_tensor_bytes(a) < in_bytes ||
        (b && (!ds4_gpu_tensor_buffer(b) || ds4_gpu_tensor_bytes(b) < in_bytes))) return 0;
    const uint64_t out_off = ds4_gpu_tensor_offset(out), a_off = ds4_gpu_tensor_offset(a);
    const uint64_t b_off = b ? ds4_gpu_tensor_offset(b) : 0u;
    if (compact && (((a_off | b_off) & 7u) || (out_off & (b ? 7u : 3u)))) return 0;
    @autoreleasepool {
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        return core_moe_exact_elementwise_encode(cb, kernel, ds4_gpu_tensor_buffer(out), out_off,
                                                  ds4_gpu_tensor_buffer(a), a_off,
                                                  b ? ds4_gpu_tensor_buffer(b) : nil, b_off, args, args_size, n) &&
               ds4_gpu_finish_command_buffer(cb, owned, kernel);
    }
}

int ds4_gpu_core_moe_exact_add_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *a, const ds4_gpu_tensor *b, uint32_t n) {
    if (!b) return 0;
    const uint64_t bytes = (uint64_t)n * sizeof(int64_t);
    return core_moe_exact_elementwise("kernel_core_moe_exact_add", out, a, b, &n, sizeof(n), n, bytes, bytes, false);
}

int ds4_gpu_core_moe_exact_to_f32_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *in, uint32_t n) {
    return core_moe_exact_elementwise("kernel_core_moe_exact_to_f32", out, in, NULL, &n, sizeof(n), n,
                                      (uint64_t)n * sizeof(float), (uint64_t)n * sizeof(int64_t), false);
}

int ds4_gpu_core_moe_exact_add_compact_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *a,
                                             const ds4_gpu_tensor *b, uint32_t rows, uint32_t dim) {
    const uint64_t n = (uint64_t)rows * dim, row_bytes = ds4_moe_exact_compact_row_bytes(dim);
    if (!b || n > UINT32_MAX) return 0;
    const core_moe_exact_elements args = {(uint32_t)n, dim, row_bytes};
    return core_moe_exact_elementwise("kernel_core_moe_exact_add_compact", out, a, b, &args, sizeof(args), args.n,
                                      rows * row_bytes, rows * row_bytes, true);
}

int ds4_gpu_core_moe_exact_to_f32_compact_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *in,
                                                uint32_t rows, uint32_t dim) {
    const uint64_t n = (uint64_t)rows * dim, row_bytes = ds4_moe_exact_compact_row_bytes(dim);
    if (n > UINT32_MAX) return 0;
    const core_moe_exact_elements args = {(uint32_t)n, dim, row_bytes};
    return core_moe_exact_elementwise("kernel_core_moe_exact_to_f32_compact", out, in, NULL, &args, sizeof(args), args.n,
                                      n * sizeof(float), rows * row_bytes, true);
}

int ds4_gpu_core_moe_router_sigmoid_topk_tensor(
        ds4_gpu_tensor *selected, ds4_gpu_tensor *weights, const ds4_gpu_tensor *logits,
        const void *model_map, uint64_t model_size, uint64_t bias_offset,
        uint32_t n_tokens, uint32_t n_expert, uint32_t n_used, float floor) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (n_tokens == 0 || n_expert == 0 || n_expert > 256u || n_used == 0 || n_used > n_expert || !(floor > 0.0f) ||
        !logits || !ds4_gpu_tensor_buffer(logits) || ds4_gpu_tensor_bytes(logits) < (uint64_t)n_tokens * n_expert * sizeof(float) ||
        !selected || !ds4_gpu_tensor_buffer(selected) || ds4_gpu_tensor_bytes(selected) < (uint64_t)n_tokens * n_used * sizeof(int32_t) ||
        !weights || !ds4_gpu_tensor_buffer(weights) || ds4_gpu_tensor_bytes(weights) < (uint64_t)n_tokens * n_used * sizeof(float)) return 0;
    @autoreleasepool {
        id<MTLBuffer> bias = nil;
        uint64_t bias_in = 0;
        if (!core_moe_model_vector(model_map, model_size, bias_offset, (uint64_t)n_expert * sizeof(float), &bias, &bias_in)) return 0;
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_core_moe_router_sigmoid_topk");
        if (!pipeline) return 0;
        const struct { uint32_t n_tokens, n_expert, n_used; float floor; } args = { n_tokens, n_expert, n_used, floor };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(logits) offset:ds4_gpu_tensor_offset(logits) atIndex:1];
        [enc setBuffer:bias offset:bias_in atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(selected) offset:ds4_gpu_tensor_offset(selected) atIndex:3];
        [enc setBuffer:ds4_gpu_tensor_buffer(weights) offset:ds4_gpu_tensor_offset(weights) atIndex:4];
        [enc setThreadgroupMemoryLength:8u * sizeof(float) atIndex:0];
        [enc setThreadgroupMemoryLength:8u * sizeof(int32_t) atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(n_tokens, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "core sigmoid router");
    }
}

typedef struct {
    uint32_t n_expert;
    uint32_t n_expert_used;
    float    expert_weight_scale;
    uint32_t pad0;
} ds4_gpu_core_router_sigmoid_select_args;

int ds4_gpu_router_sigmoid_select_tensor(
        ds4_gpu_tensor       *selected,
        ds4_gpu_tensor       *weights,
        ds4_gpu_tensor       *probs,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                bias_offset,
        const ds4_gpu_tensor *logits,
        uint32_t                n_expert,
        uint32_t                n_expert_used,
        float                   expert_weight_scale) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!selected || !weights || !probs || !logits || !model_map ||
        n_expert == 0 || n_expert > 512u ||
        n_expert_used == 0 || n_expert_used > n_expert) {
        return 0;
    }

    @autoreleasepool {
        id<MTLBuffer> logitsbuf = ds4_gpu_tensor_buffer(logits);
        id<MTLBuffer> selectedbuf = ds4_gpu_tensor_buffer(selected);
        id<MTLBuffer> weightsbuf = ds4_gpu_tensor_buffer(weights);
        id<MTLBuffer> probsbuf = ds4_gpu_tensor_buffer(probs);
        if (!logitsbuf || !selectedbuf || !weightsbuf || !probsbuf ||
            ds4_gpu_tensor_bytes(logits) < (uint64_t)n_expert * sizeof(float) ||
            ds4_gpu_tensor_bytes(selected) < (uint64_t)n_expert_used * sizeof(int32_t) ||
            ds4_gpu_tensor_bytes(weights) < (uint64_t)n_expert_used * sizeof(float) ||
            ds4_gpu_tensor_bytes(probs) < (uint64_t)n_expert * sizeof(float)) {
            fprintf(stderr, "ds4: Metal sigmoid router received undersized buffers\n");
            return 0;
        }

        const uint64_t bias_bytes = (uint64_t)n_expert * sizeof(float);
        if (bias_offset > model_size || bias_bytes > model_size - bias_offset) {
            fprintf(stderr, "ds4: Metal sigmoid router bias range is outside the mapped model\n");
            return 0;
        }
        const bool exact_bias_view =
            bias_bytes <= (1ull << 20) &&
            getenv("DS4_METAL_DISABLE_DECODE_ROUTER_BIAS_EXACT_VIEWS") == NULL;
        uint64_t bias_inner = 0;
        id<MTLBuffer> biasbuf = exact_bias_view ?
            ds4_gpu_wrap_model_exact_range(model_map,
                                           model_size,
                                           bias_offset,
                                           bias_bytes,
                                           &bias_inner) :
            ds4_gpu_wrap_model_range(model_map,
                                     model_size,
                                     bias_offset,
                                     bias_bytes,
                                     &bias_inner);
        if (!biasbuf) return 0;

        const bool shuffle = ds4_gpu_env_u64("DS4_METAL_ROUTER_SELECT_SHUFFLE", 1u, 0u, 1u) != 0;
        id<MTLComputePipelineState> pipeline = shuffle
            ? ds4_gpu_get_pipeline("kernel_core_router_sigmoid_select_shuffle")
            : ds4_gpu_hot_pipeline(g_core_router_sigmoid_select_pipeline, "kernel_core_router_sigmoid_select");
        if (!pipeline) return 0;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        ds4_gpu_core_router_sigmoid_select_args args = {
            .n_expert = n_expert,
            .n_expert_used = n_expert_used,
            .expert_weight_scale = expert_weight_scale,
            .pad0 = 0,
        };

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:logitsbuf offset:ds4_gpu_tensor_offset(logits) atIndex:1];
        [enc setBuffer:biasbuf offset:(NSUInteger)bias_inner atIndex:2];
        [enc setBuffer:selectedbuf offset:ds4_gpu_tensor_offset(selected) atIndex:3];
        [enc setBuffer:weightsbuf offset:ds4_gpu_tensor_offset(weights) atIndex:4];
        [enc setBuffer:probsbuf offset:ds4_gpu_tensor_offset(probs) atIndex:5];
        const NSUInteger router_threads = n_expert > 256u ? 512u : 256u;
        [enc setThreadgroupMemoryLength:router_threads * (shuffle ? 6u * sizeof(float) :
                                                                    sizeof(float) + sizeof(int32_t)) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(router_threads, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(cb, owned, "sigmoid router select")) return 0;
    }

    return 1;
}

int ds4_gpu_router_sigmoid_select_batch_tensor(
        ds4_gpu_tensor       *selected,
        ds4_gpu_tensor       *weights,
        ds4_gpu_tensor       *probs,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                bias_offset,
        const ds4_gpu_tensor *logits,
        uint32_t                n_expert,
        uint32_t                n_expert_used,
        float                   expert_weight_scale,
        uint32_t                n_tokens) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!selected || !weights || !probs || !logits || !model_map ||
        n_tokens == 0 ||
        n_expert == 0 || n_expert > 512u ||
        n_expert_used == 0 || n_expert_used > n_expert) {
        return 0;
    }

    @autoreleasepool {
        id<MTLBuffer> logitsbuf = ds4_gpu_tensor_buffer(logits);
        id<MTLBuffer> selectedbuf = ds4_gpu_tensor_buffer(selected);
        id<MTLBuffer> weightsbuf = ds4_gpu_tensor_buffer(weights);
        id<MTLBuffer> probsbuf = ds4_gpu_tensor_buffer(probs);
        const uint64_t logits_bytes = (uint64_t)n_tokens * n_expert * sizeof(float);
        const uint64_t selected_bytes = (uint64_t)n_tokens * n_expert_used * sizeof(int32_t);
        const uint64_t weights_bytes = (uint64_t)n_tokens * n_expert_used * sizeof(float);
        const uint64_t probs_bytes = (uint64_t)n_tokens * n_expert * sizeof(float);
        if (!logitsbuf || !selectedbuf || !weightsbuf || !probsbuf ||
            ds4_gpu_tensor_bytes(logits) < logits_bytes ||
            ds4_gpu_tensor_bytes(selected) < selected_bytes ||
            ds4_gpu_tensor_bytes(weights) < weights_bytes ||
            ds4_gpu_tensor_bytes(probs) < probs_bytes) {
            fprintf(stderr, "ds4: Metal sigmoid batch router received undersized buffers\n");
            return 0;
        }

        const uint64_t bias_bytes = (uint64_t)n_expert * sizeof(float);
        if (bias_offset > model_size || bias_bytes > model_size - bias_offset) {
            fprintf(stderr, "ds4: Metal sigmoid batch router bias range is outside the mapped model\n");
            return 0;
        }
        uint64_t bias_inner = 0;
        id<MTLBuffer> biasbuf = ds4_gpu_wrap_model_range(model_map, model_size,
                                                         bias_offset, bias_bytes,
                                                         &bias_inner);
        if (!biasbuf) return 0;

        const bool shuffle = ds4_gpu_env_u64("DS4_METAL_ROUTER_SELECT_SHUFFLE", 1u, 0u, 1u) != 0;
        id<MTLComputePipelineState> pipeline = shuffle
            ? ds4_gpu_get_pipeline("kernel_core_router_sigmoid_select_shuffle")
            : ds4_gpu_hot_pipeline(g_core_router_sigmoid_select_pipeline, "kernel_core_router_sigmoid_select");
        if (!pipeline) return 0;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        ds4_gpu_core_router_sigmoid_select_args args = {
            .n_expert = n_expert,
            .n_expert_used = n_expert_used,
            .expert_weight_scale = expert_weight_scale,
            .pad0 = 0,
        };

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:logitsbuf offset:ds4_gpu_tensor_offset(logits) atIndex:1];
        [enc setBuffer:biasbuf offset:(NSUInteger)bias_inner atIndex:2];
        [enc setBuffer:selectedbuf offset:ds4_gpu_tensor_offset(selected) atIndex:3];
        [enc setBuffer:weightsbuf offset:ds4_gpu_tensor_offset(weights) atIndex:4];
        [enc setBuffer:probsbuf offset:ds4_gpu_tensor_offset(probs) atIndex:5];
        const NSUInteger router_threads = n_expert > 256u ? 512u : 256u;
        [enc setThreadgroupMemoryLength:router_threads * (shuffle ? 6u * sizeof(float) :
                                                                    sizeof(float) + sizeof(int32_t)) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_tokens, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(router_threads, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(cb, owned, "sigmoid batch router select")) return 0;
    }

    return 1;
}

int ds4_gpu_router_shared_gate_up_q8_0_tensor(
        ds4_gpu_tensor       *router_logits,
        ds4_gpu_tensor       *gate,
        ds4_gpu_tensor       *up,
        ds4_gpu_tensor       *mid,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              router_weight_offset,
        uint64_t              gate_offset,
        uint64_t              up_offset,
        uint64_t              in_dim,
        uint64_t              router_out_dim,
        uint64_t              out_dim,
        const ds4_gpu_tensor *x,
        float                 clamp,
        bool                  router_only) {
    if (!g_initialized && !ds4_gpu_init()) return -1;
    if (!router_logits || !gate || !up || !mid || !model_map || !x ||
        (in_dim & 31u) != 0 || in_dim > UINT32_MAX ||
        router_out_dim > UINT32_MAX || out_dim > UINT32_MAX ||
        (router_out_dim & 1u) != 0 || (out_dim & 3u) != 0 ||
        !isfinite(clamp) || clamp < 0.0f) {
        return -1;
    }
    if (in_dim != 4096u) return 0;

    @autoreleasepool {
        const uint64_t router_row_bytes = in_dim * sizeof(uint16_t);
        const uint64_t router_weight_bytes = router_row_bytes * router_out_dim;
        const uint64_t q8_row_bytes = (in_dim / 32u) * 34u;
        const uint64_t q8_weight_bytes = q8_row_bytes * out_dim;
        if (router_weight_offset > model_size ||
            router_weight_bytes > model_size - router_weight_offset ||
            gate_offset > model_size || q8_weight_bytes > model_size - gate_offset ||
            up_offset > model_size || q8_weight_bytes > model_size - up_offset) {
            return -1;
        }

        id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(x);
        id<MTLBuffer> rbuf = ds4_gpu_tensor_buffer(router_logits);
        id<MTLBuffer> gatebuf = ds4_gpu_tensor_buffer(gate);
        id<MTLBuffer> upbuf = ds4_gpu_tensor_buffer(up);
        id<MTLBuffer> midbuf = ds4_gpu_tensor_buffer(mid);
        if (!xbuf || !rbuf || !gatebuf || !upbuf || !midbuf ||
            ds4_gpu_tensor_bytes(x) < in_dim * sizeof(float) ||
            ds4_gpu_tensor_bytes(router_logits) < router_out_dim * sizeof(float) ||
            ds4_gpu_tensor_bytes(gate) < out_dim * sizeof(float) ||
            ds4_gpu_tensor_bytes(up) < out_dim * sizeof(float) ||
            ds4_gpu_tensor_bytes(mid) < out_dim * sizeof(float)) {
            return -1;
        }

        uint64_t router_inner = 0, gate_inner = 0, up_inner = 0;
        id<MTLBuffer> router_wbuf = ds4_gpu_wrap_model_range(model_map, model_size, router_weight_offset, router_weight_bytes, &router_inner);
        id<MTLBuffer> gate_wbuf = ds4_gpu_wrap_model_range(model_map, model_size, gate_offset, q8_weight_bytes, &gate_inner);
        id<MTLBuffer> up_wbuf = ds4_gpu_wrap_model_range(model_map, model_size, up_offset, q8_weight_bytes, &up_inner);
        if (!router_wbuf || !gate_wbuf || !up_wbuf) return -1;

        ds4_gpu_f16_matvec_args rargs = ds4_gpu_make_f16_mv_args(in_dim, router_out_dim);
        rargs.nr0 = 2;
        ds4_gpu_q8_0_matvec_args sargs = ds4_gpu_make_q8_0_mv_args(in_dim, out_dim);
        sargs.nr0 = 2;
        id<MTLComputePipelineState> pipeline =
            ds4_gpu_get_pipeline("kernel_core_router_shared_gate_up_q8_0");
        if (!pipeline) return -1;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return -1;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&rargs length:sizeof(rargs) atIndex:0];
        [enc setBytes:&sargs length:sizeof(sargs) atIndex:1];
        [enc setBuffer:router_wbuf offset:(NSUInteger)router_inner atIndex:2];
        [enc setBuffer:gate_wbuf offset:(NSUInteger)gate_inner atIndex:3];
        [enc setBuffer:up_wbuf offset:(NSUInteger)up_inner atIndex:4];
        [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(x) atIndex:5];
        [enc setBuffer:rbuf offset:ds4_gpu_tensor_offset(router_logits) atIndex:6];
        [enc setBuffer:gatebuf offset:ds4_gpu_tensor_offset(gate) atIndex:7];
        [enc setBuffer:upbuf offset:ds4_gpu_tensor_offset(up) atIndex:8];
        [enc setBuffer:midbuf offset:ds4_gpu_tensor_offset(mid) atIndex:9];
        [enc setBytes:&clamp length:sizeof(clamp) atIndex:10];
        [enc setThreadgroupMemoryLength:256u * sizeof(float) atIndex:0];
        const NSUInteger router_tgs = ((NSUInteger)router_out_dim + 1u) / 2u;
        const NSUInteger shared_tgs = ((NSUInteger)out_dim / 2u + 1u) / 2u;
        [enc dispatchThreadgroups:MTLSizeMake(router_tgs +
                                              (router_only ? 0u : shared_tgs),
                                              1, 1)
             threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(cb, owned, "router + shared gate/up fused")) {
            return -1;
        }
    }

    return 1;
}

static int ds4_gpu_router_shared_mid_select_rbf16_impl(
        const ds4_gpu_tensor *router_bf16,
        ds4_gpu_tensor       *selected,
        ds4_gpu_tensor       *weights,
        ds4_gpu_tensor       *probs,
        ds4_gpu_tensor       *router_logits,
        ds4_gpu_tensor       *mid,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              router_weight_offset,
        uint64_t              bias_offset,
        bool                  has_bias,
        uint64_t              gate_offset,
        uint64_t              up_offset,
        uint64_t              in_dim,
        uint32_t              n_expert,
        uint64_t              shared_dim,
        const ds4_gpu_tensor *x,
        float                 clamp,
        float                 expert_weight_scale,
        const ds4_gpu_seam_mix *seam,
        uint32_t              sigmoid_used,
        uint32_t              n_rows) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (sigmoid_used && (!router_bf16 || !has_bias || seam || sigmoid_used > 8u || sigmoid_used > n_expert)) return 0;
    if (n_rows == 0 || (n_rows > 1u && (!sigmoid_used || n_rows > 64u))) return 0;
    if (!selected || !weights || !probs || !router_logits || !mid || !model_map || !x ||
        (in_dim % 128u) != 0 || in_dim > UINT32_MAX || (!sigmoid_used && n_expert <= 256u) || n_expert > 512u ||
        (n_expert & 3u) != 0 || (shared_dim & 3u) != 0 || shared_dim > UINT32_MAX ||
        !isfinite(clamp) || clamp < 0.0f || g_quality_mode ||
        getenv("DS4_METAL_DISABLE_ROUTER_SELECT_WIDE") != NULL) {
        return 0;
    }
    @autoreleasepool {
        const uint64_t router_bytes = in_dim * (router_bf16 ? sizeof(uint16_t) : sizeof(float)) * n_expert;
        const uint64_t q8_bytes = (in_dim / 32u) * 34u * shared_dim;
        const uint64_t bias_bytes = (uint64_t)n_expert * sizeof(float);
        if (router_bf16 && (!ds4_gpu_tensor_buffer(router_bf16) ||
                            ds4_gpu_tensor_bytes(router_bf16) < router_bytes)) return 0;
        if ((!router_bf16 && (router_weight_offset > model_size || router_bytes > model_size - router_weight_offset)) ||
            gate_offset > model_size || q8_bytes > model_size - gate_offset ||
            up_offset > model_size || q8_bytes > model_size - up_offset ||
            (has_bias && (bias_offset > model_size || bias_bytes > model_size - bias_offset))) return 0;
        id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(x);
        id<MTLBuffer> logitsbuf = ds4_gpu_tensor_buffer(router_logits);
        id<MTLBuffer> probsbuf = ds4_gpu_tensor_buffer(probs);
        id<MTLBuffer> selbuf = ds4_gpu_tensor_buffer(selected);
        id<MTLBuffer> wbuf = ds4_gpu_tensor_buffer(weights);
        id<MTLBuffer> midbuf = ds4_gpu_tensor_buffer(mid);
        if (!xbuf || !logitsbuf || !probsbuf || !selbuf || !wbuf || !midbuf ||
            ds4_gpu_tensor_bytes(x) < (uint64_t)n_rows * in_dim * sizeof(float) ||
            ds4_gpu_tensor_bytes(router_logits) < (uint64_t)n_rows * bias_bytes ||
            ds4_gpu_tensor_bytes(probs) < (uint64_t)n_rows * bias_bytes ||
            (ds4_gpu_tensor_offset(probs) & 15u) != 0 ||
            ds4_gpu_tensor_bytes(selected) < (uint64_t)n_rows * (sigmoid_used ? sigmoid_used : 6u) * sizeof(int32_t) ||
            ds4_gpu_tensor_bytes(weights) < (uint64_t)n_rows * (sigmoid_used ? sigmoid_used : 6u) * sizeof(float) ||
            ds4_gpu_tensor_bytes(mid) < (uint64_t)n_rows * shared_dim * sizeof(float)) return 0;
        uint64_t router_inner = 0, gate_inner = 0, up_inner = 0, bias_inner = 0;
        id<MTLBuffer> router_wbuf = router_bf16 ? ds4_gpu_tensor_buffer(router_bf16) :
            ds4_gpu_wrap_model_range(model_map, model_size, router_weight_offset, router_bytes, &router_inner);
        if (router_bf16) router_inner = ds4_gpu_tensor_offset(router_bf16);
        id<MTLBuffer> gate_wbuf = ds4_gpu_wrap_model_range(model_map, model_size, gate_offset, q8_bytes, &gate_inner);
        id<MTLBuffer> up_wbuf = ds4_gpu_wrap_model_range(model_map, model_size, up_offset, q8_bytes, &up_inner);
        id<MTLBuffer> biasbuf = has_bias ?
            ds4_gpu_wrap_model_range(model_map, model_size, bias_offset, bias_bytes, &bias_inner) : nil;
        if (!router_wbuf || !gate_wbuf || !up_wbuf || (has_bias && !biasbuf)) return 0;
        ds4_gpu_seam_mix_bound mixb;
        if (seam && !ds4_gpu_seam_mix_prepare(seam, model_map, model_size, &mixb)) return 0;
        id<MTLComputePipelineState> pipeline = sigmoid_used ?
            ds4_gpu_get_pipeline(n_rows > 1u ? "kernel_core_router_bf16w_shared_mid_sigmoid_select_rows" :
                                               "kernel_core_router_bf16w_shared_mid_sigmoid_select") :
            ds4_gpu_get_pipeline(seam ?
            (router_bf16 ? "kernel_core_router_bf16w_shared_mid_select_rbf16_seam_mix" :
                           "kernel_core_router_f32_shared_mid_select_rbf16_seam_mix") :
            (router_bf16 ? "kernel_core_router_bf16w_shared_mid_select_rbf16" :
                           "kernel_core_router_f32_shared_mid_select_rbf16"));
        if (!pipeline || pipeline.maxTotalThreadsPerThreadgroup < 256u || !g_core_completion_cache) return 0;
        NSString *key = n_rows > 1u ?
            [NSString stringWithFormat:@"routerwide:%p:%llu:%u", (void *)logitsbuf,
             (unsigned long long)ds4_gpu_tensor_offset(router_logits), n_rows] :
            [NSString stringWithFormat:@"routerwide:%p:%llu", (void *)logitsbuf,
             (unsigned long long)ds4_gpu_tensor_offset(router_logits)];
        id<MTLBuffer> completion = [g_core_completion_cache objectForKey:key];
        if (!completion) {
            completion = [g_device newBufferWithLength:(NSUInteger)n_rows * sizeof(uint32_t)
                                               options:MTLResourceStorageModeShared];
            if (!completion) return 0;
            memset([completion contents], 0, (size_t)n_rows * sizeof(uint32_t));
            [g_core_completion_cache setObject:completion forKey:key];
        }
        [g_transient_buffers addObject:completion];
        ds4_gpu_q8_0_matvec_args rargs = ds4_gpu_make_f32_mv_args(in_dim, n_expert, 1);
        rargs.nr0 = 2;
        if (router_bf16) {
            rargs.nb00 = sizeof(uint16_t);
            rargs.nb01 = in_dim * sizeof(uint16_t);
            rargs.nb02 = rargs.nb03 = rargs.nb01 * n_expert;
        }
        ds4_gpu_q8_0_matvec_args sargs = ds4_gpu_make_q8_0_mv_args(in_dim, shared_dim);
        sargs.nr0 = 2;
        struct { uint32_t n_expert, has_bias; float scale; uint32_t n_used, sort_regs; } wargs = {
            n_expert, has_bias ? 1u : 0u, expert_weight_scale, sigmoid_used ? sigmoid_used : 6u,
            sigmoid_used ? 0u : ds4_gpu_router_sort_regs(),
        };
        const float zero_f32 = 0.0f;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&rargs length:sizeof(rargs) atIndex:0];
        [enc setBytes:&sargs length:sizeof(sargs) atIndex:1];
        [enc setBytes:&wargs length:sizeof(wargs) atIndex:2];
        [enc setBuffer:router_wbuf offset:(NSUInteger)router_inner atIndex:3];
        [enc setBuffer:gate_wbuf offset:(NSUInteger)gate_inner atIndex:4];
        [enc setBuffer:up_wbuf offset:(NSUInteger)up_inner atIndex:5];
        [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(x) atIndex:6];
        [enc setBuffer:logitsbuf offset:ds4_gpu_tensor_offset(router_logits) atIndex:7];
        [enc setBuffer:probsbuf offset:ds4_gpu_tensor_offset(probs) atIndex:8];
        if (has_bias) [enc setBuffer:biasbuf offset:(NSUInteger)bias_inner atIndex:9];
        else [enc setBytes:&zero_f32 length:sizeof(zero_f32) atIndex:9];
        [enc setBuffer:selbuf offset:ds4_gpu_tensor_offset(selected) atIndex:10];
        [enc setBuffer:wbuf offset:ds4_gpu_tensor_offset(weights) atIndex:11];
        [enc setBuffer:midbuf offset:ds4_gpu_tensor_offset(mid) atIndex:12];
        [enc setBytes:&clamp length:sizeof(clamp) atIndex:13];
        [enc setBuffer:completion offset:0 atIndex:14];
        if (seam) ds4_gpu_seam_mix_set(enc, &mixb, 15u);
        [enc setThreadgroupMemoryLength:1536u * sizeof(float) atIndex:0];
        const NSUInteger router_tgs = ((NSUInteger)n_expert + 1u) / 2u;
        const NSUInteger shared_tgs = ((NSUInteger)shared_dim / 2u + 1u) / 2u;
        [enc dispatchThreadgroups:n_rows > 1u ?
                MTLSizeMake((NSUInteger)n_rows, router_tgs + shared_tgs, 1) :
                MTLSizeMake((seam ? 6u : 0u) + router_tgs + shared_tgs, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        if (!ds4_gpu_finish_command_buffer(cb, owned, sigmoid_used ? "GLM router + shared mid" :
                                           "V4.1 router + shared mid")) return -1;
    }
    return 1;
}

int ds4_gpu_router_f32_shared_mid_select_rbf16_tensor(
        ds4_gpu_tensor *selected, ds4_gpu_tensor *weights, ds4_gpu_tensor *probs,
        ds4_gpu_tensor *router_logits, ds4_gpu_tensor *mid, const void *model_map, uint64_t model_size,
        uint64_t router_weight_offset, uint64_t bias_offset, bool has_bias, uint64_t gate_offset,
        uint64_t up_offset, uint64_t in_dim, uint32_t n_expert, uint64_t shared_dim,
        const ds4_gpu_tensor *x, float clamp, float expert_weight_scale) {
    return ds4_gpu_router_shared_mid_select_rbf16_impl(NULL, selected, weights, probs, router_logits, mid,
        model_map, model_size, router_weight_offset, bias_offset, has_bias, gate_offset, up_offset,
        in_dim, n_expert, shared_dim, x, clamp, expert_weight_scale, NULL, 0u, 1u);
}

int ds4_gpu_router_bf16w_shared_mid_select_rbf16_tensor(
        const ds4_gpu_tensor *router_bf16,
        ds4_gpu_tensor *selected, ds4_gpu_tensor *weights, ds4_gpu_tensor *probs,
        ds4_gpu_tensor *router_logits, ds4_gpu_tensor *mid, const void *model_map, uint64_t model_size,
        uint64_t bias_offset, bool has_bias, uint64_t gate_offset,
        uint64_t up_offset, uint64_t in_dim, uint32_t n_expert, uint64_t shared_dim,
        const ds4_gpu_tensor *x, float clamp, float expert_weight_scale) {
    if (!router_bf16) return 0;
    return ds4_gpu_router_shared_mid_select_rbf16_impl(router_bf16, selected, weights, probs, router_logits, mid,
        model_map, model_size, 0, bias_offset, has_bias, gate_offset, up_offset,
        in_dim, n_expert, shared_dim, x, clamp, expert_weight_scale, NULL, 0u, 1u);
}

int ds4_gpu_router_f32_shared_mid_select_rbf16_seam_mix_tensor(
        ds4_gpu_tensor *selected, ds4_gpu_tensor *weights, ds4_gpu_tensor *probs,
        ds4_gpu_tensor *router_logits, ds4_gpu_tensor *mid, const void *model_map, uint64_t model_size,
        uint64_t router_weight_offset, uint64_t bias_offset, bool has_bias, uint64_t gate_offset,
        uint64_t up_offset, uint64_t in_dim, uint32_t n_expert, uint64_t shared_dim,
        const ds4_gpu_tensor *x, float clamp, float expert_weight_scale, const ds4_gpu_seam_mix *seam) {
    if (!seam) return 0;
    return ds4_gpu_router_shared_mid_select_rbf16_impl(NULL, selected, weights, probs, router_logits, mid,
        model_map, model_size, router_weight_offset, bias_offset, has_bias, gate_offset, up_offset,
        in_dim, n_expert, shared_dim, x, clamp, expert_weight_scale, seam, 0u, 1u);
}

int ds4_gpu_router_bf16w_shared_mid_select_rbf16_seam_mix_tensor(
        const ds4_gpu_tensor *router_bf16,
        ds4_gpu_tensor *selected, ds4_gpu_tensor *weights, ds4_gpu_tensor *probs,
        ds4_gpu_tensor *router_logits, ds4_gpu_tensor *mid, const void *model_map, uint64_t model_size,
        uint64_t bias_offset, bool has_bias, uint64_t gate_offset,
        uint64_t up_offset, uint64_t in_dim, uint32_t n_expert, uint64_t shared_dim,
        const ds4_gpu_tensor *x, float clamp, float expert_weight_scale, const ds4_gpu_seam_mix *seam) {
    if (!router_bf16 || !seam) return 0;
    return ds4_gpu_router_shared_mid_select_rbf16_impl(router_bf16, selected, weights, probs, router_logits, mid,
        model_map, model_size, 0, bias_offset, has_bias, gate_offset, up_offset,
        in_dim, n_expert, shared_dim, x, clamp, expert_weight_scale, seam, 0u, 1u);
}

int ds4_gpu_router_bf16w_shared_mid_sigmoid_select_tensor(
        const ds4_gpu_tensor *router_bf16,
        ds4_gpu_tensor *selected, ds4_gpu_tensor *weights, ds4_gpu_tensor *probs,
        ds4_gpu_tensor *router_logits, ds4_gpu_tensor *mid, const void *model_map, uint64_t model_size,
        uint64_t bias_offset, uint64_t gate_offset, uint64_t up_offset, uint64_t in_dim, uint32_t n_expert,
        uint32_t n_used, uint64_t shared_dim, const ds4_gpu_tensor *x, float clamp, float expert_weight_scale) {
    if (!router_bf16 || n_used == 0) return 0;
    return ds4_gpu_router_shared_mid_select_rbf16_impl(router_bf16, selected, weights, probs, router_logits, mid,
        model_map, model_size, 0, bias_offset, true, gate_offset, up_offset,
        in_dim, n_expert, shared_dim, x, clamp, expert_weight_scale, NULL, n_used, 1u);
}

int ds4_gpu_router_bf16w_shared_mid_sigmoid_select_rows_tensor(
        const ds4_gpu_tensor *router_bf16,
        ds4_gpu_tensor *selected, ds4_gpu_tensor *weights, ds4_gpu_tensor *probs,
        ds4_gpu_tensor *router_logits, ds4_gpu_tensor *mid, const void *model_map, uint64_t model_size,
        uint64_t bias_offset, uint64_t gate_offset, uint64_t up_offset, uint64_t in_dim, uint32_t n_expert,
        uint32_t n_used, uint64_t shared_dim, const ds4_gpu_tensor *x, float clamp, float expert_weight_scale,
        uint32_t n_rows) {
    if (!router_bf16 || n_used == 0 || n_rows < 2u) return 0;
    return ds4_gpu_router_shared_mid_select_rbf16_impl(router_bf16, selected, weights, probs, router_logits, mid,
        model_map, model_size, 0, bias_offset, true, gate_offset, up_offset,
        in_dim, n_expert, shared_dim, x, clamp, expert_weight_scale, NULL, n_used, n_rows);
}

int ds4_gpu_router_project_select_fused_tensor(
        ds4_gpu_tensor       *router_logits,
        ds4_gpu_tensor       *probs,
        ds4_gpu_tensor       *selected,
        ds4_gpu_tensor       *weights,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              router_weight_offset,
        uint64_t              bias_offset,
        bool                  has_bias,
        const ds4_gpu_tensor *x) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!router_logits || !probs || !selected || !weights || !model_map || !x) {
        return 0;
    }
    @autoreleasepool {
        const uint32_t in_dim = 4096u;
        const uint32_t n_expert = 256u;
        const uint32_t n_used = 6u;
        const uint64_t row_bytes = (uint64_t)in_dim * sizeof(uint16_t);
        const uint64_t weight_bytes = row_bytes * n_expert;
        const uint64_t bias_bytes = (uint64_t)n_expert * sizeof(float);
        if (router_weight_offset > model_size ||
            weight_bytes > model_size - router_weight_offset ||
            (has_bias && (bias_offset > model_size ||
                          bias_bytes > model_size - bias_offset))) {
            return 0;
        }
        id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(x);
        id<MTLBuffer> logitsbuf = ds4_gpu_tensor_buffer(router_logits);
        id<MTLBuffer> probsbuf = ds4_gpu_tensor_buffer(probs);
        id<MTLBuffer> selectedbuf = ds4_gpu_tensor_buffer(selected);
        id<MTLBuffer> weightsbuf = ds4_gpu_tensor_buffer(weights);
        if (!xbuf || !logitsbuf || !probsbuf || !selectedbuf || !weightsbuf ||
            ds4_gpu_tensor_bytes(x) < (uint64_t)in_dim * sizeof(float) ||
            ds4_gpu_tensor_bytes(router_logits) < bias_bytes ||
            ds4_gpu_tensor_bytes(probs) < bias_bytes ||
            ds4_gpu_tensor_bytes(selected) < (uint64_t)n_used * sizeof(int32_t) ||
            ds4_gpu_tensor_bytes(weights) < (uint64_t)n_used * sizeof(float)) {
            return 0;
        }
        uint64_t router_inner = 0;
        uint64_t bias_inner = 0;
        id<MTLBuffer> routerbuf = ds4_gpu_wrap_model_range(
            model_map, model_size, router_weight_offset,
            weight_bytes, &router_inner);
        id<MTLBuffer> biasbuf = has_bias ? ds4_gpu_wrap_model_range(
            model_map, model_size, bias_offset, bias_bytes, &bias_inner) : nil;
        if (!routerbuf || (has_bias && !biasbuf)) return 0;
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline(
            "kernel_core_router_project_select_fused");
        if (!pipeline || pipeline.maxTotalThreadsPerThreadgroup < 256u) return 0;
        if (!g_core_completion_cache) return 0;
        NSString *completion_key = [NSString stringWithFormat:@"router:%p:%llu",
            (void *)logitsbuf,
            (unsigned long long)ds4_gpu_tensor_offset(router_logits)];
        id<MTLBuffer> completion =
            [g_core_completion_cache objectForKey:completion_key];
        if (!completion) {
            completion = [g_device newBufferWithLength:sizeof(uint32_t)
                options:MTLResourceStorageModeShared];
            if (!completion) return 0;
            *((uint32_t *)[completion contents]) = 0u;
            [g_core_completion_cache setObject:completion
                                        forKey:completion_key];
        }
        [g_transient_buffers addObject:completion];
        ds4_gpu_f16_matvec_args rargs =
            ds4_gpu_make_f16_mv_args(in_dim, n_expert);
        rargs.nr0 = 2;
        ds4_gpu_core_router_select_one_args select_args = {
            .has_bias = has_bias ? 1u : 0u,
            .hash_mode = 0u,
            .use_token_buffer = 0u,
            .token = 0u,
            .hash_rows = 0u,
        };
        const float zero_f32 = 0.0f;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&rargs length:sizeof(rargs) atIndex:0];
        [enc setBytes:&select_args length:sizeof(select_args) atIndex:1];
        [enc setBuffer:routerbuf offset:(NSUInteger)router_inner atIndex:2];
        [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(x) atIndex:3];
        [enc setBuffer:logitsbuf offset:ds4_gpu_tensor_offset(router_logits) atIndex:4];
        [enc setBuffer:probsbuf offset:ds4_gpu_tensor_offset(probs) atIndex:5];
        if (has_bias) {
            [enc setBuffer:biasbuf offset:(NSUInteger)bias_inner atIndex:6];
        } else {
            [enc setBytes:&zero_f32 length:sizeof(zero_f32) atIndex:6];
        }
        [enc setBuffer:selectedbuf offset:ds4_gpu_tensor_offset(selected) atIndex:7];
        [enc setBuffer:weightsbuf offset:ds4_gpu_tensor_offset(weights) atIndex:8];
        [enc setBuffer:completion offset:0 atIndex:9];
        [enc setThreadgroupMemoryLength:1024u * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(128, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        if (!ds4_gpu_finish_command_buffer(
                cb, owned, "router project/select fused")) return -1;
    }
    return 1;
}

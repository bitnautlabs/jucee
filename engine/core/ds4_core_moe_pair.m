typedef struct {
    uint32_t in_dim;
    uint32_t mid_dim;
    uint32_t out_dim;
    uint32_t n_total_expert;
    uint32_t n_expert_used;
    uint32_t n_tokens;
    uint32_t mid_token_stride;
    uint32_t down_type;
    float    swiglu_clamp;
    int32_t  tp_rank;
    int32_t  tp_world;
    int32_t  tp_expert_base;
    uint64_t gate_expert_bytes;
    uint64_t gate_row_bytes;
    uint64_t up_expert_bytes;
    uint64_t up_row_bytes;
    uint64_t down_expert_bytes;
    uint64_t down_row_bytes;
    int32_t  tp_own_first;
    int32_t  tp_own_count;
    uint64_t exact_row_bytes;
} ds4_gpu_core_moe_pair_args;

typedef struct {
    const ds4_gpu_moe_tail *want;
    bool f32_done;
    bool swiglu_done;
} ds4_gpu_core_moe_tail_state;

enum { DS4_CORE_MOE_DOWN_SLOTS = 4 };

static bool ds4_gpu_core_moe_pair_gate_type_supported(
        uint32_t gate_type,
        uint32_t up_type) {
    return gate_type == up_type &&
           (gate_type == DS4_METAL_TENSOR_Q2_K ||
            gate_type == DS4_METAL_TENSOR_Q4_K ||
            gate_type == DS4_METAL_TENSOR_Q5_K ||
            gate_type == DS4_METAL_TENSOR_Q8_0);
}

static bool ds4_gpu_core_moe_pair_down_type_supported(uint32_t gate_type, uint32_t down_type) {
    if (gate_type == DS4_METAL_TENSOR_Q8_0 || down_type == DS4_METAL_TENSOR_Q8_0)
        return gate_type == down_type;
    return down_type == DS4_METAL_TENSOR_Q2_K ||
           down_type == DS4_METAL_TENSOR_Q4_K ||
           down_type == DS4_METAL_TENSOR_Q5_K ||
           down_type == DS4_METAL_TENSOR_Q6_K;
}

bool ds4_gpu_core_moe_pair_runs_types(uint32_t gate_type, uint32_t up_type, uint32_t down_type) {
    return ds4_gpu_core_moe_pair_gate_type_supported(gate_type, up_type) &&
           ds4_gpu_core_moe_pair_down_type_supported(gate_type, down_type);
}

static id<MTLComputePipelineState> ds4_gpu_core_moe_pair_addr_i64_pipeline(
        uint32_t type,
        bool     pair) {
    switch (type) {
    case DS4_METAL_TENSOR_Q4_K:
        return pair ? ds4_gpu_hot_pipeline(g_core_moe_q4_k_addr_pair_swiglu4_f32_pipeline,
                                           "kernel_core_moe_q4_K_addr_pair_swiglu4_f32")
                    : ds4_gpu_hot_pipeline(g_core_moe_q4_k_addr_down_i64_pipeline,
                                           "kernel_core_moe_q4_K_addr_down_simd_i64");
    case DS4_METAL_TENSOR_Q6_K:
        return pair ? nil
                    : ds4_gpu_hot_pipeline(g_core_moe_q6_k_addr_down_i64_pipeline,
                                           "kernel_core_moe_q6_K_addr_down_i64");
    case DS4_METAL_TENSOR_Q8_0:
        return pair ? ds4_gpu_hot_pipeline(g_core_moe_q8_0_addr_pair_swiglu_f32_pipeline,
                                           "kernel_core_moe_q8_0_addr_pair_swiglu_f32")
                    : ds4_gpu_hot_pipeline(g_core_moe_q8_0_addr_down_i64_pipeline,
                                           "kernel_core_moe_q8_0_addr_down_i64");
    default:
        return nil;
    }
}

static int ds4_gpu_core_moe_pair_one_tensor_impl(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *mid,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                gate_offset,
        uint64_t                up_offset,
        uint64_t                down_offset,
        uint32_t                gate_type,
        uint32_t                up_type,
        uint32_t                down_type,
        uint64_t                gate_expert_bytes,
        uint64_t                gate_row_bytes,
        uint64_t                up_expert_bytes,
        uint64_t                up_row_bytes,
        uint64_t                down_expert_bytes,
        uint64_t                down_row_bytes,
        uint32_t                expert_in_dim,
        uint32_t                expert_mid_dim,
        uint32_t                out_dim,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *weights,
        uint32_t                n_total_expert,
        uint32_t                n_expert,
        float                   swiglu_clamp,
        uint32_t                layer_index,
        const ds4_gpu_tensor *x,
        bool                    force_resident,
        id<MTLBuffer>          packed,
        uint32_t                packed_row) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    uint32_t first_expert = 0;
    uint32_t n_bind_expert = 0;
    ds4_gpu_tp_expert_range(n_total_expert, &first_expert, &n_bind_expert);
    const bool streaming_tp =
        g_ssd_streaming_mode && g_tp_split_world > 1;
    if (streaming_tp) {
        first_expert = 0;
        n_bind_expert = n_total_expert;
    }
    const int32_t tp_expert_base_host = (int32_t)first_expert;
    gate_offset += (uint64_t)first_expert * gate_expert_bytes;
    up_offset += (uint64_t)first_expert * up_expert_bytes;
    down_offset += (uint64_t)first_expert * down_expert_bytes;

    if (!out || !mid || !model_map || !selected || !weights || !x ||
        n_total_expert == 0 || n_expert == 0 || n_expert > 256u ||
        n_expert > n_total_expert ||
        expert_in_dim == 0 || expert_mid_dim == 0 || out_dim == 0 ||
        gate_expert_bytes == 0 || gate_row_bytes == 0 ||
        up_expert_bytes == 0 || up_row_bytes == 0 ||
        down_expert_bytes == 0 || down_row_bytes == 0 ||
        (expert_in_dim % 256u) != 0 ||
        (expert_mid_dim % 256u) != 0 ||
        !ds4_gpu_core_moe_pair_gate_type_supported(gate_type, up_type) ||
        !ds4_gpu_core_moe_pair_down_type_supported(gate_type, down_type)) {
        return 0;
    }

    if ((uint64_t)n_total_expert > UINT64_MAX / gate_expert_bytes ||
        (uint64_t)n_total_expert > UINT64_MAX / up_expert_bytes ||
        (uint64_t)n_total_expert > UINT64_MAX / down_expert_bytes ||
        (uint64_t)expert_mid_dim > UINT64_MAX / gate_row_bytes ||
        (uint64_t)expert_mid_dim > UINT64_MAX / up_row_bytes ||
        (uint64_t)out_dim > UINT64_MAX / down_row_bytes) {
        fprintf(stderr, "ds4: Metal GLM routed MoE tensor byte size overflow\n");
        return 0;
    }

    const uint64_t gate_tensor_bytes = (uint64_t)n_bind_expert * gate_expert_bytes;
    const uint64_t up_tensor_bytes = (uint64_t)n_bind_expert * up_expert_bytes;
    const uint64_t down_tensor_bytes = (uint64_t)n_bind_expert * down_expert_bytes;
    if (gate_expert_bytes != (uint64_t)expert_mid_dim * gate_row_bytes ||
        up_expert_bytes != (uint64_t)expert_mid_dim * up_row_bytes ||
        down_expert_bytes != (uint64_t)out_dim * down_row_bytes) {
        fprintf(stderr, "ds4: Metal GLM routed MoE received inconsistent expert strides\n");
        return 0;
    }
    ds4_gpu_stream_expert_cache_note_token(layer_index);
    if (gate_offset > model_size || gate_tensor_bytes > model_size - gate_offset ||
        up_offset > model_size || up_tensor_bytes > model_size - up_offset ||
        down_offset > model_size || down_tensor_bytes > model_size - down_offset) {
        fprintf(stderr, "ds4: Metal GLM routed MoE tensor range is outside the mapped model\n");
        return 0;
    }

    @autoreleasepool {
        id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(x);
        id<MTLBuffer> midbuf = ds4_gpu_tensor_buffer(mid);
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out);
        id<MTLBuffer> selectedbuf = ds4_gpu_tensor_buffer(selected);
        id<MTLBuffer> weightsbuf = ds4_gpu_tensor_buffer(weights);
        const uint64_t x_bytes = (uint64_t)expert_in_dim * sizeof(float);
        const uint64_t mid_bytes = (uint64_t)n_expert * expert_mid_dim * sizeof(float);
        const uint64_t out_bytes = (uint64_t)out_dim * sizeof(float);
        if (!xbuf || !midbuf || !outbuf || !selectedbuf || !weightsbuf ||
            ds4_gpu_tensor_bytes(x) < x_bytes ||
            ds4_gpu_tensor_bytes(mid) < mid_bytes ||
            ds4_gpu_tensor_bytes(out) < out_bytes ||
            ds4_gpu_tensor_bytes(selected) < (uint64_t)n_expert * sizeof(int32_t) ||
            ds4_gpu_tensor_bytes(weights) < (uint64_t)n_expert * sizeof(float)) {
            fprintf(stderr, "ds4: Metal GLM routed MoE received undersized activation buffers\n");
            return 0;
        }

        const BOOL gate_pair_q2 = gate_type == DS4_METAL_TENSOR_Q2_K;
        const BOOL gate_pair_q5 = gate_type == DS4_METAL_TENSOR_Q5_K;
        const BOOL gate_pair_q8 = gate_type == DS4_METAL_TENSOR_Q8_0;
        const BOOL down_scalar_q2 = down_type == DS4_METAL_TENSOR_Q2_K;
        const BOOL down_scalar_q4 = down_type == DS4_METAL_TENSOR_Q4_K;
        const BOOL down_simd_q4 = down_scalar_q4;
        const BOOL down_simd_q5 = down_type == DS4_METAL_TENSOR_Q5_K;
        const BOOL down_simd_q6 = down_type == DS4_METAL_TENSOR_Q6_K;
        const BOOL down_simd_q8 = down_type == DS4_METAL_TENSOR_Q8_0;
        const BOOL down_simd = down_simd_q4 || down_simd_q5 || down_simd_q6 || down_simd_q8;
        const BOOL stream_addr_q2 =
            gate_pair_q2 && down_scalar_q2 &&
            g_core_moe_q2_k_addr_pair_swiglu2_f32_pipeline != nil &&
            g_core_moe_q2_k_addr_down_f32_pipeline != nil;
        const BOOL stream_addr_q4 =
            !gate_pair_q2 && !gate_pair_q5 && down_scalar_q4 &&
            g_core_moe_q4_k_addr_pair_swiglu_f32_pipeline != nil &&
            g_core_moe_q4_k_addr_down_f32_pipeline != nil;
        BOOL use_stream_expert_addr_table =
            g_ssd_streaming_mode && !packed &&
            !force_resident &&
            getenv("DS4_METAL_GLM_DISABLE_STREAMING_EXPERT_CACHE") == NULL &&
            (stream_addr_q2 || stream_addr_q4) &&
            layer_index < DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER &&
            n_total_expert <= DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT &&
            n_expert <= 8u &&
            ds4_gpu_stream_expert_cache_configured_budget() >= n_expert &&
            ds4_gpu_stream_expert_cache_note_expert_size(gate_expert_bytes,
                                                         down_expert_bytes) &&
            ds4_gpu_stream_expert_cache_effective_cap(layer_index,
                                                      n_total_expert,
                                                      n_expert) != 0;
        int32_t stream_selected_ids[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        ds4_gpu_stream_expert_cache_entry *stream_entries[8] = {
            NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL
        };
        uint64_t stream_gate_abs_offsets[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        uint64_t stream_up_abs_offsets[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        uint64_t stream_down_abs_offsets[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        uint32_t stream_missing_mask = 0;
        uint32_t stream_owned_mask = (n_expert >= 32u) ? 0xffffffffu : ((1u << n_expert) - 1u);
        uint32_t stream_resident_mask = 0;
        BOOL use_stream_split_deferred = false;
        id<MTLBuffer> stream_gate_addr_buf = nil;
        id<MTLBuffer> stream_up_addr_buf = nil;
        id<MTLBuffer> stream_down_addr_buf = nil;
        const int glm_stream_timing =
            ds4_gpu_stream_expert_timing_summary_enabled();

        if (use_stream_expert_addr_table) {
            const int had_batch = g_batch_cb != nil;
            int stream_ok = 1;
            const int have_prefetched_selected =
                ds4_gpu_stream_selected_prefetch_take(model_map,
                                                          model_size,
                                                          layer_index,
                                                          n_total_expert,
                                                          n_expert,
                                                          gate_offset,
                                                          up_offset,
                                                          down_offset,
                                                          gate_expert_bytes,
                                                          down_expert_bytes,
                                                          stream_selected_ids);
            if (have_prefetched_selected) {
                if (had_batch && g_batch_has_work &&
                    g_stream_expert_pending_load.active &&
                    ds4_gpu_flush_commands() == 0) {
                    stream_ok = 0;
                }
            } else {
                if (had_batch && ds4_gpu_end_commands() == 0) {
                    stream_ok = 0;
                }
                if (stream_ok &&
                    ds4_gpu_tensor_read(selected,
                                        0,
                                        stream_selected_ids,
                                        (uint64_t)n_expert * sizeof(stream_selected_ids[0])) == 0) {
                    stream_ok = 0;
                }
            }
            stream_owned_mask = 0;
            for (uint32_t i = 0; stream_ok && i < n_expert; i++) {
                if (stream_selected_ids[i] < 0) {
                    if (g_tp_split_world > 1) continue;
                    fprintf(stderr,
                            "ds4: Metal GLM routed MoE selected expert id %d is outside 0..%u\n",
                            stream_selected_ids[i],
                            n_total_expert);
                    stream_ok = 0;
                } else if ((uint32_t)stream_selected_ids[i] >= n_total_expert) {
                    fprintf(stderr,
                            "ds4: Metal GLM routed MoE selected expert id %d is outside 0..%u\n",
                            stream_selected_ids[i],
                            n_total_expert);
                    stream_ok = 0;
                } else if (ds4_gpu_tp_owns_expert_host(stream_selected_ids[i], n_total_expert)) {
                    stream_owned_mask |= 1u << i;
                }
            }
            if (stream_ok && g_tp_split_world > 1 && stream_owned_mask == 0) {
                if (!have_prefetched_selected && had_batch &&
                    ds4_gpu_begin_commands() == 0) {
                    return 0;
                }
                return ds4_gpu_zero_or_copy_tensor_ordered(
                    out, NULL, (uint64_t)out_dim * sizeof(float), "glm_moe_one_empty");
            }
            if (stream_ok) {
                ds4_gpu_stream_expert_cache_note_selected_hotness(layer_index,
                                                                  stream_selected_ids,
                                                                  n_expert);
                if (!ds4_gpu_moe_selected_hotlist_record(layer_index,
                                                         stream_selected_ids,
                                                         n_expert,
                                                         n_total_expert)) {
                    stream_ok = 0;
                }
            }
            if (stream_ok) {
                g_stream_expert_addr_table_building++;
                for (uint32_t i = 0; stream_ok && i < n_expert; i++) {
                    if ((stream_owned_mask & (1u << i)) == 0) continue;
                    const uint64_t expert_id = (uint64_t)(uint32_t)stream_selected_ids[i];
                    if (expert_id > UINT64_MAX / gate_expert_bytes ||
                        expert_id > UINT64_MAX / down_expert_bytes) {
                        fprintf(stderr, "ds4: Metal GLM routed MoE selected expert offset overflow\n");
                        stream_ok = 0;
                        break;
                    }
                    const uint64_t gate_rel = expert_id * gate_expert_bytes;
                    const uint64_t down_rel = expert_id * down_expert_bytes;
                    if (gate_rel > UINT64_MAX - gate_offset ||
                        gate_rel > UINT64_MAX - up_offset ||
                        down_rel > UINT64_MAX - down_offset) {
                        fprintf(stderr, "ds4: Metal GLM routed MoE selected expert offset overflow\n");
                        stream_ok = 0;
                        break;
                    }
                    stream_gate_abs_offsets[i] = gate_offset + gate_rel;
                    stream_up_abs_offsets[i] = up_offset + gate_rel;
                    stream_down_abs_offsets[i] = down_offset + down_rel;
                    stream_entries[i] =
                        ds4_gpu_stream_expert_cache_peek(model_map,
                                                         model_size,
                                                         layer_index,
                                                         (uint32_t)stream_selected_ids[i],
                                                         n_total_expert,
                                                         n_expert,
                                                         stream_gate_abs_offsets[i],
                                                         stream_up_abs_offsets[i],
                                                         stream_down_abs_offsets[i],
                                                         gate_expert_bytes,
                                                         down_expert_bytes);
                    if (!stream_entries[i]) {
                        stream_missing_mask |= 1u << i;
                    } else {
                        stream_resident_mask |= 1u << i;
                    }
                }
                if (stream_ok && glm_stream_timing) {
                    ds4_gpu_stream_expert_timing_note_cache_class(
                            stream_resident_mask,
                            stream_missing_mask);
                }
                use_stream_split_deferred =
                    stream_ok &&
                    getenv("DS4_METAL_DISABLE_GLM_STREAMING_EXPERT_SPLIT") == NULL &&
                    stream_missing_mask != 0 &&
                    stream_resident_mask != 0 &&
                    ds4_gpu_stream_expert_split_worthwhile(stream_resident_mask,
                                                           stream_missing_mask) &&
                    ds4_gpu_stream_expert_split_ready() &&
                    ((gate_pair_q2 &&
                      g_core_moe_q2_k_addr_pair_swiglu2_masked_f32_pipeline != nil) ||
                     (!gate_pair_q2 && !gate_pair_q5 &&
                      g_core_moe_q4_k_addr_pair_swiglu_masked_f32_pipeline != nil));
                if (use_stream_split_deferred) {
                    const ds4_gpu_stream_expert_table table = {
                        .model_map = model_map,
                        .model_size = model_size,
                        .layer = layer_index,
                        .n_total_expert = n_total_expert,
                        .gate_offset = gate_offset,
                        .up_offset = up_offset,
                        .down_offset = down_offset,
                        .gate_expert_bytes = gate_expert_bytes,
                        .down_expert_bytes = down_expert_bytes,
                    };
                    if (!ds4_gpu_stream_expert_cache_begin_selected_load(
                                &table,
                                stream_selected_ids,
                                n_expert)) {
                        stream_ok = 0;
                    }
                }
                if (stream_ok && stream_missing_mask != 0 &&
                    !use_stream_split_deferred &&
                    !ds4_gpu_stream_expert_cache_load_selected_missing(
                            model_map,
                            model_size,
                            layer_index,
                            stream_selected_ids,
                            n_total_expert,
                            n_expert,
                            stream_gate_abs_offsets,
                            stream_up_abs_offsets,
                            stream_down_abs_offsets,
                            gate_expert_bytes,
                            down_expert_bytes,
                            stream_missing_mask,
                            stream_entries)) {
                    fprintf(stderr,
                            "ds4: Metal GLM streaming expert cache failed to load "
                            "layer=%u missing=0x%x budget=%u\n",
                            layer_index,
                            stream_missing_mask,
                            ds4_gpu_stream_expert_cache_configured_budget());
                    stream_ok = 0;
                }
                for (uint32_t i = 0; stream_ok && i < n_expert; i++) {
                    if ((stream_owned_mask & (1u << i)) == 0) continue;
                    ds4_gpu_stream_expert_cache_entry *entry = stream_entries[i];
                    if (!entry) {
                        if (use_stream_split_deferred &&
                            (stream_missing_mask & (1u << i)) != 0) {
                            continue;
                        }
                        stream_ok = 0;
                        break;
                    }
                    if (!ds4_gpu_stream_expert_cache_set_addr_slot(
                                layer_index,
                                (uint32_t)stream_selected_ids[i],
                                entry->gate_buffer,
                                entry->gate_inner,
                                entry->up_buffer,
                                entry->up_inner,
                                entry->down_buffer,
                                entry->down_inner)) {
                        stream_ok = 0;
                        break;
                    }
                }
                if (stream_ok &&
                    !ds4_gpu_stream_expert_cache_addr_buffers(layer_index,
                                                              &stream_gate_addr_buf,
                                                              &stream_up_addr_buf,
                                                              &stream_down_addr_buf)) {
                    stream_ok = 0;
                }
                g_stream_expert_addr_table_building--;
            }
            if (!have_prefetched_selected && had_batch &&
                ds4_gpu_begin_commands() == 0) {
                stream_ok = 0;
            }
            if (!stream_ok) return 0;
            ds4_gpu_stream_expert_cache_prune_layer(layer_index,
                                                    n_total_expert,
                                                    n_expert,
                                                    stream_selected_ids,
                                                    n_expert);
            ds4_gpu_stream_expert_cache_prune_global(layer_index,
                                                     stream_selected_ids,
                                                     n_expert);
        }

        uint64_t gate_inner = 0;
        uint64_t up_inner = 0;
        uint64_t down_inner = 0;
        id<MTLBuffer> gatebuf = nil;
        id<MTLBuffer> upbuf = nil;
        id<MTLBuffer> downbuf = nil;
        NSUInteger selected_inner = ds4_gpu_tensor_offset(selected);
        NSUInteger x_inner = ds4_gpu_tensor_offset(x), mid_inner = ds4_gpu_tensor_offset(mid);
        NSUInteger out_inner = ds4_gpu_tensor_offset(out), weights_inner = ds4_gpu_tensor_offset(weights);
        if (packed) {
            gatebuf = upbuf = downbuf = selectedbuf = packed;
            up_inner = n_expert * gate_expert_bytes;
            down_inner = up_inner + n_expert * up_expert_bytes;
            selected_inner = (NSUInteger)(down_inner + n_expert * down_expert_bytes);
            x_inner += packed_row * x_bytes;
            mid_inner += packed_row * mid_bytes;
            out_inner += packed_row * out_bytes;
            weights_inner += (uint64_t)packed_row * n_expert * sizeof(float);
        } else if (!use_stream_expert_addr_table) {
            gatebuf = ds4_gpu_wrap_model_range(model_map, model_size,
                                               gate_offset, gate_tensor_bytes,
                                               &gate_inner);
            upbuf = ds4_gpu_wrap_model_range(model_map, model_size,
                                             up_offset, up_tensor_bytes,
                                             &up_inner);
            downbuf = ds4_gpu_wrap_model_range(model_map, model_size,
                                               down_offset, down_tensor_bytes,
                                               &down_inner);
            if (!gatebuf || !upbuf || !downbuf) return 0;
        }

        id<MTLComputePipelineState> pair_pipeline =
            (use_stream_split_deferred ?
             (gate_pair_q2 ?
              ds4_gpu_hot_pipeline(g_core_moe_q2_k_addr_pair_swiglu2_masked_f32_pipeline,
                                   "kernel_core_moe_q2_K_addr_pair_swiglu2_f32_masked") :
              ds4_gpu_hot_pipeline(g_core_moe_q4_k_addr_pair_swiglu_masked_f32_pipeline,
                                   "kernel_core_moe_q4_K_addr_pair_swiglu_f32_masked")) :
             use_stream_expert_addr_table ?
             (gate_pair_q2 ?
              ds4_gpu_hot_pipeline(g_core_moe_q2_k_addr_pair_swiglu2_f32_pipeline,
                                   "kernel_core_moe_q2_K_addr_pair_swiglu2_f32") :
              ds4_gpu_hot_pipeline(g_core_moe_q4_k_addr_pair_swiglu_f32_pipeline,
                                   "kernel_core_moe_q4_K_addr_pair_swiglu_f32")) :
             gate_pair_q2 ?
             ds4_gpu_hot_pipeline(g_core_moe_q2_k_pair_swiglu_f32_pipeline,
                                  "kernel_core_moe_q2_K_pair_swiglu_f32") :
             gate_pair_q5 ?
             ds4_gpu_hot_pipeline(g_core_moe_q5_k_pair_swiglu_f32_pipeline,
                                  "kernel_core_moe_q5_K_pair_swiglu_f32") :
             gate_pair_q8 ?
             ds4_gpu_hot_pipeline(g_core_moe_q8_0_pair_swiglu_f32_pipeline,
                                  "kernel_core_moe_q8_0_pair_swiglu_f32") :
             ds4_gpu_hot_pipeline(g_core_moe_q4_k_pair_swiglu2_f32_pipeline,
                                  "kernel_core_moe_q4_K_pair_swiglu2_f32"));
        id<MTLComputePipelineState> down_pipeline =
            (use_stream_expert_addr_table ?
             (down_scalar_q2 ?
              ds4_gpu_hot_pipeline(g_core_moe_q2_k_addr_down_f32_pipeline,
                                   "kernel_core_moe_q2_K_addr_down_f32") :
              ds4_gpu_hot_pipeline(g_core_moe_q4_k_addr_down_f32_pipeline,
                                   "kernel_core_moe_q4_K_addr_down_simd_f32")) :
             down_scalar_q2 ?
             ds4_gpu_hot_pipeline(g_core_moe_q2_k_down_f32_pipeline,
                                  "kernel_core_moe_q2_K_down_f32") :
             down_scalar_q4 ?
             ds4_gpu_hot_pipeline(g_core_moe_q4_k_down_f32_pipeline,
                                  "kernel_core_moe_q4_K_down_simd_f32") :
             down_simd_q5 ?
             ds4_gpu_hot_pipeline(g_core_moe_q5_k_down_f32_pipeline,
                                  "kernel_core_moe_q5_K_down_f32") :
             down_simd_q8 ?
             ds4_gpu_hot_pipeline(g_core_moe_q8_0_down_f32_pipeline,
                                  "kernel_core_moe_q8_0_down_f32") :
             ds4_gpu_hot_pipeline(g_core_moe_q6_k_down_f32_pipeline,
                                  "kernel_core_moe_q6_K_down_f32"));
        if (!pair_pipeline || !down_pipeline) return 0;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        const bool glm_moe_stage_profile =
            g_batch_cb != nil &&
            ds4_gpu_stage_profile_enabled_for_layer(
                    "DS4_METAL_GLM_MOE_ONE_STAGE_PROFILE",
                    "DS4_METAL_GLM_MOE_ONE_STAGE_PROFILE_LAYER",
                    layer_index);
        const char *glm_moe_stage_filter =
            getenv("DS4_METAL_GLM_MOE_STAGE_PROFILE_FILTER");
        const char *glm_pair_path =
            use_stream_expert_addr_table ?
            (gate_pair_q2 ? "q2_stream_addr_swiglu" :
                            "q4_stream_addr_swiglu") :
            gate_pair_q2 ? "q2_scalar_swiglu" :
            gate_pair_q5 ? "q5_pair_simd_swiglu" :
            gate_pair_q8 ? "q8_0_pair_simd_swiglu" : "q4_pair2_simd_swiglu";
        const char *glm_down_path =
            use_stream_expert_addr_table ?
            (down_scalar_q2 ? "q2_stream_addr_down" :
                              "q4_stream_addr_down_simd") :
            down_scalar_q2 ? "q2_down_simd" :
            down_scalar_q4 ? "q4_down_simd" :
            down_simd_q5 ? "q5_down_simd" :
            down_simd_q8 ? "q8_0_down_simd" : "q6_down_simd";
        double glm_moe_stage_t0 = 0.0;
        if (glm_moe_stage_profile) {
            if (ds4_gpu_end_commands() == 0 || ds4_gpu_begin_commands() == 0) {
                return 0;
            }
            cb = ds4_gpu_command_buffer(&owned);
            if (!cb) return 0;
            glm_moe_stage_t0 = ds4_gpu_now_ms();
        }
        int ok = 1;
#define DS4_METAL_PROFILE_GLM_MOE_ONE_STAGE(name) do { \
            if (ok && glm_moe_stage_profile) { \
                if (ds4_gpu_end_commands() == 0) { \
                    ok = 0; \
                } else { \
                    const char *stage_name = (name); \
                    const double now_ms = ds4_gpu_now_ms(); \
                    const int print_stage = \
                        !glm_moe_stage_filter || !glm_moe_stage_filter[0] || \
                        strstr(stage_name, glm_moe_stage_filter) != NULL; \
                    if (print_stage) { \
                        fprintf(stderr, \
                                "ds4: Metal GLM routed MoE one stage layer=%u tokens=1 experts=%u " \
                                "gate=%s down=%s pair=%s down_path=%s %s=%.3f ms\n", \
                                layer_index, n_expert, \
                                ds4_gpu_metal_tensor_type_name(gate_type), \
                                ds4_gpu_metal_tensor_type_name(down_type), \
                                glm_pair_path, glm_down_path, \
                                stage_name, now_ms - glm_moe_stage_t0); \
                    } \
                    glm_moe_stage_t0 = now_ms; \
                    if (ds4_gpu_begin_commands() == 0) { \
                        ok = 0; \
                    } else { \
                        cb = ds4_gpu_command_buffer(&owned); \
                        if (!cb) ok = 0; \
                    } \
                } \
            } \
        } while (0)

        ds4_gpu_core_moe_pair_args args = {
            .tp_rank = g_tp_split_rank,
            .tp_world = g_tp_split_world,
            .tp_expert_base = tp_expert_base_host,
            .in_dim = expert_in_dim,
            .mid_dim = expert_mid_dim,
            .out_dim = out_dim,
            .n_total_expert = n_total_expert,
            .n_expert_used = n_expert,
            .n_tokens = 1,
            .mid_token_stride = n_expert * expert_mid_dim,
            .down_type = down_type,
            .swiglu_clamp = swiglu_clamp,
            .gate_expert_bytes = gate_expert_bytes,
            .gate_row_bytes = gate_row_bytes,
            .up_expert_bytes = up_expert_bytes,
            .up_row_bytes = up_row_bytes,
            .down_expert_bytes = down_expert_bytes,
            .down_row_bytes = down_row_bytes,
        };
        ds4_gpu_tp_own_fill(n_total_expert, &args.tp_own_first, &args.tp_own_count);
        const NSUInteger pair_x_groups =
            gate_pair_q2 ? (use_stream_expert_addr_table ?
                            (NSUInteger)((expert_mid_dim + 1u) / 2u) :
                            (NSUInteger)((expert_mid_dim + 7u) / 8u)) :
            gate_pair_q5 ? (NSUInteger)((expert_mid_dim + 7u) / 8u) :
            gate_pair_q8 ? (NSUInteger)((expert_mid_dim + 3u) / 4u) :
            use_stream_expert_addr_table ? (NSUInteger)((expert_mid_dim + 3u) / 4u) :
            (NSUInteger)((expert_mid_dim + 1u) / 2u);
        const NSUInteger pair_threadgroup_bytes = 0u;
        const NSUInteger pair_threads = 64u;
        const NSUInteger down_x_groups =
            down_scalar_q2 ? (NSUInteger)((out_dim + 7u) / 8u) :
            down_simd_q4 ? (NSUInteger)((out_dim + 3u) / 4u) :
            down_simd_q5 ? (NSUInteger)((out_dim + 3u) / 4u) :
            down_simd_q6 ? (NSUInteger)((out_dim + 3u) / 4u) :
            down_simd_q8 ? (NSUInteger)((out_dim + 3u) / 4u) :
            (NSUInteger)out_dim;
        const NSUInteger down_threadgroup_bytes =
            (down_scalar_q2 || down_simd) ? 0u : 256u * sizeof(float);
        const NSUInteger down_threads =
            (down_scalar_q2 || down_simd) ? 64u : 256u;
        if (use_stream_expert_addr_table &&
            !ds4_gpu_stream_expert_cache_mark_entries_inflight(
                    stream_entries,
                    n_expert,
                    use_stream_split_deferred ? stream_resident_mask : stream_owned_mask)) {
            return 0;
        }

        const int glm_stream_split_timing =
            use_stream_split_deferred && glm_stream_timing;
        double glm_stream_split_t0 =
            glm_stream_split_timing ? ds4_gpu_now_ms() : 0.0;
        double glm_stream_split_resident_ms = 0.0;
        double glm_stream_split_missing_load_ms = 0.0;
        double glm_stream_split_missing_wait_ms = 0.0;

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pair_pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        if (use_stream_split_deferred) {
            [enc setBytes:&stream_resident_mask length:sizeof(stream_resident_mask) atIndex:1];
            [enc setBuffer:stream_gate_addr_buf offset:0u atIndex:2];
            [enc setBuffer:stream_up_addr_buf offset:0u atIndex:3];
            [enc setBuffer:xbuf offset:x_inner atIndex:4];
            [enc setBuffer:selectedbuf offset:selected_inner atIndex:5];
            [enc setBuffer:weightsbuf offset:weights_inner atIndex:6];
            [enc setBuffer:midbuf offset:mid_inner atIndex:7];
        } else {
            [enc setBuffer:use_stream_expert_addr_table ? stream_gate_addr_buf : gatebuf
                    offset:use_stream_expert_addr_table ? 0u : (NSUInteger)gate_inner
                   atIndex:1];
            [enc setBuffer:use_stream_expert_addr_table ? stream_up_addr_buf : upbuf
                    offset:use_stream_expert_addr_table ? 0u : (NSUInteger)up_inner
                   atIndex:2];
            [enc setBuffer:xbuf offset:x_inner atIndex:3];
            [enc setBuffer:selectedbuf offset:selected_inner atIndex:4];
            [enc setBuffer:weightsbuf offset:weights_inner atIndex:5];
            [enc setBuffer:midbuf offset:mid_inner atIndex:6];
        }
        if (use_stream_expert_addr_table) {
            const uint32_t use_mask =
                use_stream_split_deferred ? stream_resident_mask : stream_owned_mask;
            for (uint32_t i = 0; i < n_expert; i++) {
                if ((use_mask & (1u << i)) == 0 || !stream_entries[i]) continue;
                [enc useResource:stream_entries[i]->gate_buffer usage:MTLResourceUsageRead];
                [enc useResource:stream_entries[i]->up_buffer usage:MTLResourceUsageRead];
            }
        }
        if (pair_threadgroup_bytes != 0u) {
            [enc setThreadgroupMemoryLength:pair_threadgroup_bytes atIndex:0];
        }
        [enc dispatchThreadgroups:MTLSizeMake(pair_x_groups,
                                              (NSUInteger)n_expert,
                                              1)
             threadsPerThreadgroup:MTLSizeMake(pair_threads, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        DS4_METAL_PROFILE_GLM_MOE_ONE_STAGE("pair");

        if (ok && use_stream_split_deferred) {
            id<MTLCommandBuffer> resident_cb = nil;
            const int resident_owned = owned;
            if (owned) {
                resident_cb = cb;
                [resident_cb commit];
                cb = nil;
            } else {
                ok = ds4_gpu_flush_commands();
            }
            if (glm_stream_split_timing) {
                const double now_ms = ds4_gpu_now_ms();
                glm_stream_split_resident_ms = now_ms - glm_stream_split_t0;
                glm_stream_split_t0 = now_ms;
            }
            if (ok) {
                ok = ds4_gpu_stream_expert_pending_load_finish(stream_entries);
            }
            if (glm_stream_split_timing) {
                const double now_ms = ds4_gpu_now_ms();
                glm_stream_split_missing_load_ms = now_ms - glm_stream_split_t0;
                glm_stream_split_t0 = now_ms;
            }
            if (ok) {
                ds4_gpu_stream_expert_cache_prune_layer(layer_index,
                                                        n_total_expert,
                                                        n_expert,
                                                        stream_selected_ids,
                                                        n_expert);
                ds4_gpu_stream_expert_cache_prune_global(layer_index,
                                                         stream_selected_ids,
                                                         n_expert);
                ok = ds4_gpu_stream_expert_cache_addr_buffers(layer_index,
                                                              &stream_gate_addr_buf,
                                                              &stream_up_addr_buf,
                                                              &stream_down_addr_buf);
            }
            if (ok) {
                if (resident_owned) {
                    ok = ds4_gpu_wait_command_buffer(
                            resident_cb,
                            "GLM streaming split resident pair");
                    ds4_gpu_stream_expert_cache_note_owned_completed();
                } else {
                    ok = ds4_gpu_wait_pending_command_buffers(
                            "GLM streaming split resident pair");
                }
            }
            if (glm_stream_split_timing) {
                const double now_ms = ds4_gpu_now_ms();
                glm_stream_split_missing_wait_ms = now_ms - glm_stream_split_t0;
                glm_stream_split_t0 = now_ms;
                ds4_gpu_stream_expert_timing_note_split(
                        stream_resident_mask,
                        stream_missing_mask,
                        glm_stream_split_resident_ms,
                        glm_stream_split_missing_load_ms +
                        glm_stream_split_missing_wait_ms);
                ds4_gpu_stream_expert_timing_note_split_missing_detail(
                        glm_stream_split_missing_load_ms,
                        0.0,
                        0.0,
                        0.0,
                        glm_stream_split_missing_wait_ms);
            }
            if (ok &&
                !ds4_gpu_stream_expert_cache_mark_entries_inflight(stream_entries,
                                                                   n_expert,
                                                                   stream_missing_mask)) {
                ok = 0;
            }
            if (ok) {
                cb = ds4_gpu_command_buffer(&owned);
                if (!cb) ok = 0;
            }
            if (ok) {
                enc = ds4_gpu_compute_encoder(cb);
                [enc setComputePipelineState:pair_pipeline];
                [enc setBytes:&args length:sizeof(args) atIndex:0];
                [enc setBytes:&stream_missing_mask length:sizeof(stream_missing_mask) atIndex:1];
                [enc setBuffer:stream_gate_addr_buf offset:0u atIndex:2];
                [enc setBuffer:stream_up_addr_buf offset:0u atIndex:3];
                [enc setBuffer:xbuf offset:x_inner atIndex:4];
                [enc setBuffer:selectedbuf offset:selected_inner atIndex:5];
                [enc setBuffer:weightsbuf offset:weights_inner atIndex:6];
                [enc setBuffer:midbuf offset:mid_inner atIndex:7];
                for (uint32_t i = 0; i < n_expert; i++) {
                    if ((stream_missing_mask & (1u << i)) == 0) continue;
                    [enc useResource:stream_entries[i]->gate_buffer usage:MTLResourceUsageRead];
                    [enc useResource:stream_entries[i]->up_buffer usage:MTLResourceUsageRead];
                }
                if (pair_threadgroup_bytes != 0u) {
                    [enc setThreadgroupMemoryLength:pair_threadgroup_bytes atIndex:0];
                }
                [enc dispatchThreadgroups:MTLSizeMake(pair_x_groups,
                                                      (NSUInteger)n_expert,
                                                      1)
                     threadsPerThreadgroup:MTLSizeMake(pair_threads, 1, 1)];
                ds4_gpu_end_compute_encoder(cb, enc);
            }
        }

        if (!ok) return 0;

        enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:down_pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:use_stream_expert_addr_table ? stream_down_addr_buf : downbuf
                offset:use_stream_expert_addr_table ? 0u : (NSUInteger)down_inner
               atIndex:1];
        [enc setBuffer:selectedbuf offset:selected_inner atIndex:2];
        [enc setBuffer:midbuf offset:mid_inner atIndex:3];
        [enc setBuffer:outbuf offset:out_inner atIndex:4];
        if (use_stream_expert_addr_table) {
            for (uint32_t i = 0; i < n_expert; i++) {
                if ((stream_owned_mask & (1u << i)) == 0 || !stream_entries[i]) continue;
                [enc useResource:stream_entries[i]->down_buffer usage:MTLResourceUsageRead];
            }
        }
        if (down_threadgroup_bytes != 0u) {
            [enc setThreadgroupMemoryLength:down_threadgroup_bytes atIndex:0];
        }
        [enc dispatchThreadgroups:MTLSizeMake(down_x_groups, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(down_threads, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        DS4_METAL_PROFILE_GLM_MOE_ONE_STAGE("down");

        if (!ok) return 0;
        if (!ds4_gpu_finish_command_buffer(cb, owned, "GLM routed MoE")) return 0;
#undef DS4_METAL_PROFILE_GLM_MOE_ONE_STAGE
    }

    return 1;
}

int ds4_gpu_core_moe_pair_one_tensor(
        ds4_gpu_tensor *out, ds4_gpu_tensor *mid, const void *model_map, uint64_t model_size,
        uint64_t gate_offset, uint64_t up_offset, uint64_t down_offset,
        uint32_t gate_type, uint32_t up_type, uint32_t down_type,
        uint64_t gate_expert_bytes, uint64_t gate_row_bytes, uint64_t up_expert_bytes, uint64_t up_row_bytes,
        uint64_t down_expert_bytes, uint64_t down_row_bytes, uint32_t in_dim, uint32_t mid_dim, uint32_t out_dim,
        const ds4_gpu_tensor *selected, const ds4_gpu_tensor *weights, uint32_t n_total_expert, uint32_t n_expert,
        float clamp, uint32_t layer, const ds4_gpu_tensor *x, bool force_resident) {
    return ds4_gpu_core_moe_pair_one_tensor_impl(out, mid, model_map, model_size, gate_offset, up_offset, down_offset,
        gate_type, up_type, down_type, gate_expert_bytes, gate_row_bytes, up_expert_bytes, up_row_bytes,
        down_expert_bytes, down_row_bytes, in_dim, mid_dim, out_dim, selected, weights, n_total_expert, n_expert,
        clamp, layer, x, force_resident, nil, 0);
}

int ds4_gpu_core_moe_pair_stream_compare_rows_tensor(
        ds4_gpu_tensor *out, ds4_gpu_tensor *mid, const void *model_map, uint64_t model_size,
        const uint64_t offsets[3], const uint32_t types[3], const uint64_t row_bytes[3], uint32_t dim,
        const ds4_gpu_tensor *selected, const ds4_gpu_tensor *weights, uint32_t n_total_expert, uint32_t slots,
        float clamp, uint32_t layer, const ds4_gpu_tensor *x, uint32_t rows) {
    if (!g_ssd_streaming_mode || g_tp_split_world > 1 || !model_map || !dim || dim % 256u || !rows ||
        !slots || slots > DS4_MOE_EXACT_COMPACT_MAX_SLOTS || slots > n_total_expert ||
        !ds4_gpu_core_moe_pair_runs_types(types[0], types[1], types[2])) return 0;
    uint64_t expert_bytes[3], triplet = 0;
    for (uint32_t t = 0; t < 3; t++) {
        if (offsets[t] > model_size || !row_bytes[t] ||
            row_bytes[t] > (model_size - offsets[t]) / n_total_expert / dim) return 0;
        expert_bytes[t] = row_bytes[t] * dim;
        if (expert_bytes[t] > UINT64_MAX - triplet) return 0;
        triplet += expert_bytes[t];
    }
    if (triplet > UINT64_MAX / slots - sizeof(int32_t)) return 0;
    const uint64_t pack_bytes = ds4_moe_compare_stream_pack_bytes(triplet, slots);
    const uint64_t vec_bytes = (uint64_t)dim * sizeof(float), mid_bytes = slots * vec_bytes;
    const uint64_t ids_bytes = (uint64_t)slots * sizeof(int32_t);
    if (!pack_bytes || !out || !mid || !selected || !weights || !x ||
        ds4_gpu_tensor_bytes(out) / vec_bytes < rows || ds4_gpu_tensor_bytes(mid) / mid_bytes < rows ||
        ds4_gpu_tensor_bytes(x) / vec_bytes < rows || ds4_gpu_tensor_bytes(selected) / ids_bytes < rows ||
        ds4_gpu_tensor_bytes(weights) / ids_bytes < rows) return 0;
    const bool resume = g_batch_cb != nil;
    if (resume ? (!ds4_gpu_end_commands() || g_batch_cb) : !ds4_gpu_wait_committed()) return 0;
    ds4_gpu_stream_expert_cache_release_for_direct();
    @autoreleasepool {
        const uint8_t *source = ds4_gpu_buffer_host_bytes(ds4_gpu_tensor_buffer(selected));
        if (!source || pack_bytes > (uint64_t)[g_device maxBufferLength]) return 0;
        const int32_t *ids = (const int32_t *)(source + ds4_gpu_tensor_offset(selected));
        __attribute__((objc_precise_lifetime)) id<MTLBuffer> packed =
            [g_device newBufferWithLength:(NSUInteger)pack_bytes options:MTLResourceStorageModeShared];
        if (!packed) return 0;
        packed.label = @"ds4_stream_expert_compare_pack";
        uint8_t *dst = ds4_gpu_buffer_host_bytes(packed);
        if (!dst) return 0;
        int32_t *packed_ids = (int32_t *)(dst + slots * triplet);
        for (uint32_t k = 0; k < slots; k++) packed_ids[k] = (int32_t)k;
        const uint64_t panels[3] = {0, slots * expert_bytes[0], slots * (expert_bytes[0] + expert_bytes[1])};
        for (uint32_t row = 0; row < rows; row++) {
            ds4_gpu_stream_expert_pread_task tasks[3 * DS4_MOE_EXACT_COMPACT_MAX_SLOTS];
            uint32_t count = 0;
            for (uint32_t k = 0; k < slots; k++) {
                const int32_t expert = ids[(uint64_t)row * slots + k];
                if (expert < 0 || (uint32_t)expert >= n_total_expert) return 0;
                for (uint32_t t = 0; t < 3; t++) {
                    tasks[count++] = (ds4_gpu_stream_expert_pread_task){
                        .offset = offsets[t] + (uint32_t)expert * expert_bytes[t],
                        .len = expert_bytes[t],
                        .dst = dst + panels[t] + k * expert_bytes[t],
                    };
                }
            }
            uint64_t read_bytes;
            double read_ms;
            if (!ds4_gpu_stream_expert_pread_tasks(tasks, count, &read_bytes, &read_ms)) return 0;
            ds4_gpu_stream_expert_cache_note_pread(layer, read_bytes, read_ms);
            if (!ds4_gpu_core_moe_pair_one_tensor_impl(out, mid, model_map, model_size,
                    offsets[0], offsets[1], offsets[2], types[0], types[1], types[2], expert_bytes[0], row_bytes[0],
                    expert_bytes[1], row_bytes[1], expert_bytes[2], row_bytes[2], dim, dim, dim, selected, weights,
                    n_total_expert, slots, clamp, layer, x, false, packed, row)) return 0;
        }
    }
    return !resume || ds4_gpu_begin_commands();
}

static bool ds4_gpu_core_moe_pair_grouped_fast_default(void) {
    return !g_quality_mode;
}

bool ds4_gpu_core_moe_pair_batch_grouped_available(
        uint32_t gate_type,
        uint32_t up_type,
        uint32_t down_type,
        uint32_t n_expert,
        uint32_t n_tokens) {
    if (n_tokens < 32u ||
        !ds4_gpu_core_moe_pair_gate_type_supported(gate_type, up_type) ||
        !ds4_gpu_core_moe_pair_down_type_supported(gate_type, down_type) ||
        ds4_gpu_mul_mm_id_map0_name(n_expert) == NULL) {
        return false;
    }
    const bool fast_default = ds4_gpu_core_moe_pair_grouped_fast_default();
    if (!fast_default) {
        return false;
    }
    if (n_tokens < 96u) return false;

    return ds4_gpu_get_pipeline(ds4_gpu_mul_mm_id_map0_name(n_expert)) != nil &&
           ds4_gpu_routed_mm_pipeline(gate_type) != nil &&
           ds4_gpu_routed_mm_pipeline(up_type) != nil &&
           ds4_gpu_routed_mm_f16_rhs_pipeline(down_type) != nil;
}

typedef struct {
    uint32_t n_tokens, n_slots, dim, n_total_expert;
    int32_t tp_rank, tp_world, tp_own_first, tp_own_count;
    uint32_t weighted;
    uint64_t exact_row_bytes;
} ds4_gpu_moe_exact_slots_args;

static int ds4_gpu_encode_moe_exact_slot_sum(id<MTLCommandBuffer> cb, id<MTLBuffer> part, NSUInteger part_off,
                                             id<MTLBuffer> selected, NSUInteger selected_off, id<MTLBuffer> out,
                                             NSUInteger out_off, const ds4_gpu_mul_mm_id_args *own,
                                             uint32_t n_total_expert, uint32_t n_slots, uint32_t dim,
                                             uint32_t n_tokens, uint64_t exact_row_bytes) {
    id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline("kernel_core_moe_exact_slot_sum");
    if (!cb || !pipeline || !part || !selected || !out || dim == 0 || n_tokens == 0) return 0;
    const ds4_gpu_moe_exact_slots_args args = { n_tokens, n_slots, dim, n_total_expert,
        own->tp_rank, own->tp_world, own->tp_own_first, own->tp_own_count, 0u, exact_row_bytes };
    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    if (!enc) return 0;
    [enc setComputePipelineState:pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:part offset:part_off atIndex:1];
    [enc setBuffer:selected offset:selected_off atIndex:2];
    [enc setBuffer:out offset:out_off atIndex:3];
    [enc setBuffer:part offset:part_off atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((dim + 255u) / 256u, n_tokens, 1)
         threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return 1;
}

static uint32_t core_moe_exact_row_bytes(uint32_t type, uint32_t dim) {
    if (type == 14u) return dim % 256u ? 0u : dim / 256u * 210u;
    return core_moe_expert_row_bytes(type, dim);
}

static bool core_moe_exact_type(uint32_t type, uint32_t dim) {
    if (type == 12u || type == 14u || type == 10u || type == 16u) return dim % 256u == 0u;
    return (type == 8u || type == 39u) && dim % 64u == 0u;
}

bool ds4_gpu_core_moe_expert_ranges_registered(const void *model_map, uint64_t model_size,
                                                const uint64_t expert_offsets[3], const uint64_t expert_bytes[3],
                                                uint32_t n_total_expert) {
    uint32_t first, count;
    ds4_gpu_tp_expert_range(n_total_expert, &first, &count);
    for (uint32_t i = 0; i < 3u; i++) {
        const uint64_t offset = expert_offsets[i], bytes = expert_bytes[i];
        if (!bytes || offset > model_size || (model_size - offset) / bytes < (uint64_t)first + count ||
            !ds4_gpu_model_views_cover_range(model_map, model_size, offset + first * bytes, count * bytes))
            return false;
    }
    return true;
}

bool ds4_gpu_core_moe_mm_exact_available(uint32_t gate_type, uint32_t up_type, uint32_t down_type, uint32_t in_dim,
                                         uint32_t mid_dim, uint32_t out_dim, uint32_t n_total_expert) {
    return (g_initialized || ds4_gpu_init()) && ds4_gpu_mpp_available() && gate_type == up_type &&
           core_moe_exact_type(gate_type, in_dim) && core_moe_exact_type(down_type, mid_dim) && out_dim > 0u &&
           n_total_expert > 0u && n_total_expert <= 512u;
}

static int core_moe_exact_mid_kernel(uint32_t type) {
    return type == 12u ? DS4_CORE_MOE_K_MOE_MM_MID_NAXSG_Q4KV : DS4_CORE_MOE_K_MOE_MM_MID_NAXSG;
}

static int core_moe_exact_down_kernel(uint32_t type) {
    return type == 12u ? DS4_CORE_MOE_K_MOE_MM_DOWN_NAXSG_Q4KV : DS4_CORE_MOE_K_MOE_MM_DOWN_NAXSG;
}

bool ds4_gpu_core_moe_mm_exact_kernels_available(uint32_t gate_type, uint32_t down_type) {
    @autoreleasepool {
        return core_moe_mm_pipeline(core_moe_exact_mid_kernel(gate_type), gate_type, 0u) != nil &&
               core_moe_mm_pipeline(core_moe_exact_down_kernel(down_type), down_type, 0u) != nil;
    }
}

int ds4_gpu_core_moe_mm_exact_tensor(ds4_gpu_tensor *out, const void *model_map, uint64_t model_size,
                                     uint64_t gate_offset, uint64_t up_offset, uint64_t down_offset,
                                     uint32_t gate_type, uint32_t down_type, uint32_t in_dim, uint32_t mid_dim,
                                     uint32_t out_dim, const ds4_gpu_tensor *selected, const ds4_gpu_tensor *weights,
                                     uint32_t n_total_expert, uint32_t n_slots, float swiglu_clamp,
                                     const ds4_gpu_tensor *x, uint32_t n_tokens, ds4_gpu_moe_sum_format format) {
    if (!ds4_gpu_core_moe_mm_exact_available(gate_type, gate_type, down_type, in_dim, mid_dim, out_dim, n_total_expert) ||
        !out || !selected || !weights || !x || n_tokens == 0u || n_slots == 0u) return 0;
    if (format != DS4_GPU_MOE_SUM_I64 && format != DS4_GPU_MOE_SUM_COMPACT && format != DS4_GPU_MOE_SUM_F32) return 0;
    const bool f32_sum = format == DS4_GPU_MOE_SUM_F32;
    const bool compact = format == DS4_GPU_MOE_SUM_COMPACT;
    if (f32_sum && g_tp_split_world > 1) return 0;
    if (compact && (n_slots > DS4_MOE_EXACT_COMPACT_MAX_SLOTS || (ds4_gpu_tensor_offset(out) & 7u))) return 0;
    const uint64_t stride = f32_sum ? (uint64_t)out_dim * sizeof(float)
                                    : compact ? ds4_moe_exact_compact_row_bytes(out_dim)
                                              : (uint64_t)out_dim * sizeof(int64_t);
    if (n_tokens > UINT64_MAX / stride) return 0;
    const uint32_t gate_rb = core_moe_exact_row_bytes(gate_type, in_dim);
    const uint32_t down_rb = core_moe_exact_row_bytes(down_type, mid_dim);
    const uint64_t gate_eb = (uint64_t)gate_rb * mid_dim, down_eb = (uint64_t)down_rb * out_dim;
    const uint64_t pairs = (uint64_t)n_tokens * n_slots;
    const uint64_t xs_rows = pairs + 63u * (pairs < n_total_expert ? pairs : n_total_expert);
    const uint64_t wide = mid_dim > out_dim ? mid_dim : out_dim;
    const uint64_t list_bytes = (uint64_t)n_total_expert * n_tokens * sizeof(int32_t);
    ds4_gpu_tensor *lists = core_moe_nax_scratch(&g_core_moe_mm_lists, &g_core_moe_mm_lists_bytes, list_bytes);
    ds4_gpu_tensor *counts = core_moe_nax_scratch(&g_core_moe_mm_counts, &g_core_moe_mm_counts_bytes,
                                                  (uint64_t)n_total_expert * sizeof(int32_t));
    ds4_gpu_tensor *part = core_moe_nax_scratch(&g_core_moe_exact_part, &g_core_moe_exact_part_bytes,
                                                pairs * wide * sizeof(float));
    ds4_gpu_tensor *xs = core_moe_nax_scratch(&g_core_moe_nax_sorted_x, &g_core_moe_nax_sorted_x_bytes,
                                              xs_rows * in_dim * sizeof(uint16_t));
    ds4_gpu_tensor *offs = core_moe_nax_scratch(&g_core_moe_nax_sorted_offs, &g_core_moe_nax_sorted_offs_bytes,
                                                (uint64_t)n_total_expert * sizeof(uint32_t));
    ds4_gpu_tensor *mids = core_moe_nax_scratch(&g_core_moe_nax_sorted_mid, &g_core_moe_nax_sorted_mid_bytes,
                                                xs_rows * mid_dim * sizeof(uint16_t));
    if (!lists || !counts || !part || !xs || !offs || !mids) return 0;
    g_core_moe_nax_sorted_mid_for = NULL;
    g_core_moe_nax16_mid_for = NULL;
    const bool tp = g_tp_split_world > 1;
    if (tp) {
        selected = ds4_gpu_tp_slot_mask(selected, n_tokens, n_slots, 0u);
        if (!selected) return 0;
    }
    int32_t own_first = 0, own_count = 0;
    ds4_gpu_tp_own_fill(n_total_expert, &own_first, &own_count);
    uint32_t win_first = 0, win_count = n_total_expert;
    ds4_gpu_tp_expert_range(n_total_expert, &win_first, &win_count);
    uint32_t mask_first = 0, mask_count = n_total_expert;
    if (tp) {
        const uint32_t per = n_total_expert / (uint32_t)g_tp_split_world;
        mask_first = own_count > 0 ? (uint32_t)own_first : (uint32_t)g_tp_split_rank * per;
        mask_count = own_count > 0 ? (uint32_t)own_count
                     : g_tp_split_rank + 1 == g_tp_split_world ? n_total_expert - mask_first : per;
        if (mask_first < win_first || mask_first + mask_count > win_first + win_count) return 0;
    }
    const ds4_gpu_tensor *listed = selected;
    if (tp && mask_count < n_total_expert) {
        ds4_gpu_tensor *owned = core_moe_nax_scratch(&g_core_moe_mm_owned, &g_core_moe_mm_owned_bytes,
                                                     pairs * sizeof(int32_t));
        if (!owned || !ds4_gpu_zero_or_copy_tensor_ordered(owned, selected, pairs * sizeof(int32_t), "moe_tp_owned_copy") ||
            !ds4_gpu_core_moe_tp_owner_mask_tensor(owned, (uint32_t)pairs, mask_first, mask_count)) return 0;
        listed = owned;
    }
    const uint32_t was_first = g_core_moe_expert_first, was_count = g_core_moe_expert_count;
    if (tp) ds4_gpu_core_moe_set_expert_window(win_first, win_count);
    uint32_t limit_bits = 0;
    memcpy(&limit_bits, &swiglu_clamp, sizeof(limit_bits));
    const uint32_t major = core_moe_mm_expert_major(), first = core_moe_window_first(n_total_expert);
    const uint32_t mid_tiles = core_moe_mm_tiles(n_tokens, true), down_tiles = core_moe_mm_tiles(n_tokens, false);
    const core_moe_mm_args mid_args = { n_tokens, n_slots, n_slots, in_dim, mid_dim, gate_type, gate_rb, n_tokens,
                                        gate_eb, n_total_expert, mid_tiles, 0, major, first, limit_bits, 0.0f };
    const core_moe_mm_args down_args = { n_tokens, n_slots, n_slots, mid_dim, out_dim, down_type, down_rb, n_tokens,
                                         down_eb, n_total_expert, down_tiles, 0, major, first, 0, 0.0f };
    const ds4_gpu_moe_exact_slots_args sum_args = { n_tokens, n_slots, out_dim, n_total_expert,
        g_tp_split_rank, g_tp_split_world, own_first, own_count, 1u, compact ? stride : 0u };
    const bool exact_pinned = ds4_gpu_env_bool("DS4_CORE_MOE_NAX16") < 0 &&
        (getenv("DS4_CORE_MOE_EXACT_NAX_ROUTED") != NULL || getenv("DS4_CORE_MOE_EXACT_NAXSG_DB") != NULL);
    const int exact_mid16 = core_moe_nax16_mid_kernel(gate_type, false);
    const int exact_down16 = core_moe_nax16_down_kernel(down_type);
    if (!exact_pinned && exact_mid16 >= 0 && exact_down16 >= 0 &&
        core_moe_use_nax16(n_tokens, n_slots, mask_count) &&
        (ds4_gpu_tensor_offset(x) & 15u) == 0u &&
        (ds4_gpu_tensor_offset(part) & 15u) == 0u) {
        ds4_core_bind gw0, uw0, dw0;
        if (core_moe_bind_experts(&gw0, model_map, model_size, gate_offset, gate_eb, n_total_expert, "exact moe gate") &&
            core_moe_bind_experts(&uw0, model_map, model_size, up_offset, gate_eb, n_total_expert, "exact moe up") &&
            core_moe_bind_experts(&dw0, model_map, model_size, down_offset, down_eb, n_total_expert, "exact moe down") &&
            core_moe_nax16_type_ok(gate_type, in_dim, mid_dim, gw0.off, false) &&
            core_moe_nax16_type_ok(gate_type, in_dim, mid_dim, uw0.off, false) &&
            core_moe_nax16_type_ok(down_type, mid_dim, out_dim, dw0.off, true)) {
            const uint32_t max_tiles = (uint32_t)(pairs / 16u) + mask_count + 1u;
            ds4_gpu_tensor *tl = core_moe_nax_scratch(&g_core_moe_nax16_tiles, &g_core_moe_nax16_tiles_bytes,
                                                      (uint64_t)max_tiles * 16u);
            ds4_gpu_tensor *ind = core_moe_nax_scratch(&g_core_moe_nax16_indirect, &g_core_moe_nax16_indirect_bytes,
                                                       64u);
            const core_moe_nax16_tiles_args targs = {
                n_total_expert, mask_first, mask_count, 1u,
                (mid_dim + 31u) / 32u, (out_dim + 63u) / 64u, max_tiles, 0u
            };
            ds4_core_bind tb[4], gb16[4], mb16[8], db16[5], sb16[4];
            const NSUInteger smem16 = 2u * 64u * 72u * sizeof(uint16_t);
            bool ok16 = tl != NULL && ind != NULL &&
                ds4_gpu_core_moe_build_lists_tensor(lists, counts, listed, n_tokens, n_slots, n_total_expert, n_tokens) &&
                ds4_core_bind_tensor(&tb[0], counts, (uint64_t)n_total_expert * sizeof(int32_t), "exact moe counts") &&
                ds4_core_bind_tensor(&tb[1], offs, (uint64_t)n_total_expert * sizeof(uint32_t), "exact moe offsets") &&
                ds4_core_bind_tensor(&tb[2], tl, (uint64_t)max_tiles * 16u, "exact moe nax16 tiles") &&
                ds4_core_bind_tensor(&tb[3], ind, 9u * sizeof(uint32_t), "exact moe nax16 indirect") &&
                core_moe_dispatch(DS4_CORE_MOE_K_MOE_NAX16_TILES, &targs, sizeof(targs), tb, 4,
                                  MTLSizeMake(1, 1, 1), MTLSizeMake(512, 1, 1), 0) &&
                ds4_core_bind_tensor(&gb16[0], lists, list_bytes, "exact moe lists") &&
                ds4_core_bind_tensor(&gb16[1], x, (uint64_t)n_tokens * in_dim * sizeof(float), "exact moe input") &&
                ds4_core_bind_tensor(&gb16[2], xs, pairs * in_dim * sizeof(uint16_t), "exact moe sorted rows");
            if (ok16) {
                gb16[3] = tb[2];
                ok16 = core_moe_dispatch_indirect_mem(DS4_CORE_MOE_K_MOE_NAX16_GATHER_F16, &mid_args, sizeof(mid_args),
                                                      gb16, 4, tb[3].buf, tb[3].off, MTLSizeMake(128, 1, 1), 0) != 0;
            }
            if (ok16) {
                mb16[0] = gw0;
                mb16[1] = uw0;
                mb16[2] = gb16[0];
                mb16[3] = gb16[2];
                ok16 = ds4_core_bind_tensor(&mb16[4], part, pairs * mid_dim * sizeof(float), "exact moe mid") &&
                       ds4_core_bind_tensor(&mb16[6], mids, pairs * mid_dim * sizeof(uint16_t), "exact moe sorted mid");
                mb16[5] = mb16[4];
                mb16[7] = tb[2];
                ok16 = ok16 && core_moe_dispatch_indirect_mem(exact_mid16, &mid_args, sizeof(mid_args), mb16, 8,
                                                              tb[3].buf, tb[3].off + 3u * sizeof(uint32_t),
                                                              MTLSizeMake(64, 1, 1), smem16) != 0;
            }
            if (ok16) {
                db16[0] = dw0;
                db16[1] = gb16[0];
                db16[2] = mb16[6];
                ok16 = ds4_core_bind_tensor(&db16[3], part, pairs * out_dim * sizeof(float), "exact moe partial");
                db16[4] = tb[2];
                ok16 = ok16 && core_moe_dispatch_indirect_mem(exact_down16, &down_args, sizeof(down_args), db16, 5,
                                                              tb[3].buf, tb[3].off + 6u * sizeof(uint32_t),
                                                              MTLSizeMake(64, 1, 1), smem16) != 0;
            }
            if (ok16) {
                if (f32_sum) {
                    ok16 = ds4_gpu_core_moe_reduce_tensor(out, part, weights, NULL, NULL, NULL, NULL,
                                                          n_tokens, n_slots, n_slots, out_dim, 0u) != 0;
                } else {
                    sb16[0] = db16[3];
                    ok16 = ds4_core_bind_tensor(&sb16[1], selected, pairs * sizeof(int32_t), "exact moe selected") &&
                           ds4_core_bind_tensor(&sb16[2], out, n_tokens * stride, "exact moe sum") &&
                           ds4_core_bind_tensor(&sb16[3], weights, pairs * sizeof(float), "exact moe weights") &&
                           ds4_core_dispatch_pipe(ds4_gpu_get_pipeline("kernel_core_moe_exact_slot_sum"),
                                                  "exact moe slot sum", &sum_args, sizeof(sum_args), sb16, 4,
                                                  MTLSizeMake((out_dim + 255u) / 256u, n_tokens, 1),
                                                  MTLSizeMake(256, 1, 1));
                }
            }
            if (tp) ds4_gpu_core_moe_set_expert_window(was_first, was_count);
            return ok16 ? 1 : 0;
        }
    }
    ds4_core_bind gb[5], mb[9], db[6], sb[4];
    ds4_gpu_tensor *xh = NULL;
    bool ok = ds4_gpu_core_moe_build_lists_tensor(lists, counts, listed, n_tokens, n_slots, n_total_expert, n_tokens) &&
              (xh = core_moe_nax_half_operand(&g_core_moe_nax_half_x, &g_core_moe_nax_half_x_bytes, x,
                                              (uint64_t)n_tokens * in_dim)) != NULL &&
              ds4_core_bind_tensor(&gb[0], lists, list_bytes, "exact moe lists") &&
              ds4_core_bind_tensor(&gb[1], counts, (uint64_t)n_total_expert * sizeof(int32_t), "exact moe counts") &&
              ds4_core_bind_tensor(&gb[2], xh, (uint64_t)n_tokens * in_dim * sizeof(uint16_t), "exact moe input half") &&
              ds4_core_bind_tensor(&gb[3], xs, xs_rows * in_dim * sizeof(uint16_t), "exact moe sorted rows") &&
              ds4_core_bind_tensor(&gb[4], offs, (uint64_t)n_total_expert * sizeof(uint32_t), "exact moe offsets") &&
              core_moe_dispatch(DS4_CORE_MOE_K_MOE_GATHER_SORTED, &mid_args, sizeof(mid_args), gb, 5,
                                MTLSizeMake((n_tokens + 63u) / 64u, n_total_expert, 1), MTLSizeMake(256, 1, 1), 0);
    const char *exact_env = getenv("DS4_CORE_MOE_EXACT_NAX_ROUTED");
    const uint64_t exact_nax_mode = exact_env && exact_env[0]
        ? ds4_gpu_env_u64("DS4_CORE_MOE_EXACT_NAX_ROUTED", 1u, 0u, 4u)
        : 4u;
    const uint32_t eff_exp = mask_count ? mask_count : n_total_expert;
    const bool ultra_mxfp4_low_avg = !(exact_env && exact_env[0]) && !getenv("DS4_CORE_MOE_ROUTED_BM") &&
        ds4_gpu_device_name_contains("M5 Ultra") && gate_type == 39u && down_type == 39u &&
        pairs < 48ull * (uint64_t)(eff_exp ? eff_exp : 1u);
    const bool want_db = exact_nax_mode == 3u;
    const bool want_routed = !ultra_mxfp4_low_avg &&
        (exact_nax_mode == 1u || exact_nax_mode == 2u || exact_nax_mode == 4u);
    const uint32_t min_cols = ((mid_dim / 32u) < (out_dim / 64u)) ? (mid_dim / 32u) : (out_dim / 64u);
    const uint32_t auto_bm = core_moe_pick_routed_bm(pairs, eff_exp,
                                                     in_dim < mid_dim ? in_dim : mid_dim, min_cols);
    const uint32_t routed_bm = exact_nax_mode == 2u ? 128u
                             : exact_nax_mode == 1u ? 64u
                             : (auto_bm ? auto_bm : 64u);
    const uint32_t routed_max_tiles = (uint32_t)((pairs + routed_bm - 1u) / routed_bm) + n_total_expert;
    ds4_gpu_tensor *routed_tl = NULL, *routed_tc = NULL;
    bool routed_tiles_built = false;
    if (ok) {
        mb[2] = gb[0]; mb[3] = gb[1]; mb[4] = gb[3]; mb[7] = gb[4];
        ok = core_moe_bind_experts(&mb[0], model_map, model_size, gate_offset, gate_eb, n_total_expert, "exact moe gate") &&
             core_moe_bind_experts(&mb[1], model_map, model_size, up_offset, gate_eb, n_total_expert, "exact moe up") &&
             ds4_core_bind_tensor(&mb[5], part, pairs * mid_dim * sizeof(float), "exact moe mid") &&
             ds4_core_bind_tensor(&mb[6], part, pairs * mid_dim * sizeof(uint16_t), "exact moe mid half") &&
             ds4_core_bind_tensor(&mb[8], mids, xs_rows * mid_dim * sizeof(uint16_t), "exact moe sorted mid");
        bool mid_done = false;
        if (ok && want_routed &&
            core_moe_routed_type_ok(gate_type, in_dim, mid_dim, mb[0].off, routed_bm, true) &&
            core_moe_routed_type_ok(gate_type, in_dim, mid_dim, mb[1].off, routed_bm, true) &&
            n_total_expert <= 1024u) {
            id<MTLComputePipelineState> pt = core_moe_routed_tiles_pipe(routed_bm);
            id<MTLComputePipelineState> pm = core_moe_routed_mid_pipe(gate_type, routed_bm, false);
            routed_tl = core_moe_nax_scratch(&g_core_moe_routed_tiles, &g_core_moe_routed_tiles_bytes,
                                             (uint64_t)routed_max_tiles * 16u);
            routed_tc = core_moe_nax_scratch(&g_core_moe_routed_tile_count, &g_core_moe_routed_tile_count_bytes, 16u);
            if (pt && pm && routed_tl && routed_tc) {
                ds4_core_bind tb[4], rb[11];
                tb[0] = mb[3]; tb[1] = mb[7];
                ok = ds4_core_bind_tensor(&tb[2], routed_tl, (uint64_t)routed_max_tiles * 16u, "exact routed tiles") &&
                     ds4_core_bind_tensor(&tb[3], routed_tc, 16u, "exact routed tile count") &&
                     ds4_core_dispatch_pipe(pt, "exact routed tiles", &mid_args, sizeof(mid_args), tb, 4,
                                            MTLSizeMake(1, 1, 1), MTLSizeMake(1024, 1, 1));
                if (ok) {
                    routed_tiles_built = true;
                    for (int i = 0; i < 9; i++) rb[i] = mb[i];
                    rb[9] = tb[2]; rb[10] = tb[3];
                    const uint32_t n_cols = mid_dim / 32u;
                    ok = ds4_core_dispatch_pipe(pm, "exact routed gate/up", &mid_args, sizeof(mid_args), rb, 11,
                                                core_moe_routed_grid(routed_bm, n_cols, routed_max_tiles),
                                                core_moe_routed_tptg(routed_bm));
                    mid_done = true;
                }
            }
        }
        if (ok && !mid_done && (want_db || want_routed) && gate_type == 12u && in_dim % 64u == 0u &&
            mid_dim % 4u == 0u) {
            ok = core_moe_dispatch(DS4_CORE_MOE_K_MOE_MM_MID_NAXSG_PAIR, &mid_args, sizeof(mid_args), mb, 9,
                                   core_moe_mm_grid((mid_dim + 31u) / 32u, n_total_expert, mid_tiles, major),
                                   MTLSizeMake(128, 1, 1), 2u * 64u * 72u * 2u);
            mid_done = true;
        }
        if (ok && !mid_done) {
            ok = core_moe_dispatch(core_moe_exact_mid_kernel(gate_type), &mid_args, sizeof(mid_args), mb, 9,
                                   core_moe_mm_grid((mid_dim + 31u) / 32u, n_total_expert, mid_tiles, major),
                                   MTLSizeMake(64, 1, 1), 8192u);
        }
    }
    bool exact_wrote_pbf16 = false;
    if (ok) {
        db[1] = gb[0]; db[2] = gb[1]; db[3] = mb[8]; db[5] = gb[4];
        ok = core_moe_bind_experts(&db[0], model_map, model_size, down_offset, down_eb, n_total_expert, "exact moe down") &&
             ds4_core_bind_tensor(&db[4], part, pairs * out_dim * sizeof(float), "exact moe partial");
        bool down_done = false;
        if (ok && want_routed &&
            core_moe_routed_type_ok(down_type, mid_dim, out_dim, db[0].off, routed_bm, false) &&
            n_total_expert <= 1024u) {
            ds4_core_bind wb;
            const bool want_wbf16 = f32_sum && !g_quality_mode && !core_moe_walk() &&
                (db[4].off & 7u) == 0u &&
                ds4_gpu_env_bool("DS4_CORE_MOE_PART_BF16") != 0 &&
                ds4_core_bind_tensor(&wb, weights, pairs * sizeof(float), "exact routed weights");
            id<MTLComputePipelineState> pd = core_moe_routed_down_pipe(down_type, routed_bm, false, want_wbf16);
            id<MTLComputePipelineState> pt = routed_tiles_built ? nil : core_moe_routed_tiles_pipe(routed_bm);
            if (!routed_tiles_built) {
                routed_tl = core_moe_nax_scratch(&g_core_moe_routed_tiles, &g_core_moe_routed_tiles_bytes,
                                                 (uint64_t)routed_max_tiles * 16u);
                routed_tc = core_moe_nax_scratch(&g_core_moe_routed_tile_count, &g_core_moe_routed_tile_count_bytes, 16u);
            }
            if (pd && routed_tl && routed_tc && (routed_tiles_built || pt)) {
                ds4_core_bind tb[4], rb[9];
                tb[0] = db[2]; tb[1] = db[5];
                ok = ds4_core_bind_tensor(&tb[2], routed_tl, (uint64_t)routed_max_tiles * 16u, "exact routed tiles") &&
                     ds4_core_bind_tensor(&tb[3], routed_tc, 16u, "exact routed tile count");
                if (ok && !routed_tiles_built) {
                    ok = ds4_core_dispatch_pipe(pt, "exact routed tiles", &down_args, sizeof(down_args), tb, 4,
                                                MTLSizeMake(1, 1, 1), MTLSizeMake(1024, 1, 1));
                }
                if (ok) {
                    for (int i = 0; i < 6; i++) rb[i] = db[i];
                    rb[6] = tb[2]; rb[7] = tb[3];
                    if (want_wbf16) rb[8] = wb;
                    const uint32_t n_cols = out_dim / 64u;
                    ok = ds4_core_dispatch_pipe(pd, "exact routed down", &down_args, sizeof(down_args), rb,
                                                want_wbf16 ? 9 : 8,
                                                core_moe_routed_grid(routed_bm, n_cols, routed_max_tiles),
                                                core_moe_routed_tptg(routed_bm));
                    if (ok && want_wbf16) exact_wrote_pbf16 = true;
                    down_done = true;
                }
            }
        }
        if (ok && !down_done && (want_db || want_routed) && down_type == 12u && mid_dim % 64u == 0u &&
            out_dim % 4u == 0u) {
            ok = core_moe_dispatch(DS4_CORE_MOE_K_MOE_MM_DOWN_NAXSG_DB, &down_args, sizeof(down_args), db, 6,
                                   core_moe_mm_grid((out_dim + 63u) / 64u, n_total_expert, down_tiles, major),
                                   MTLSizeMake(128, 1, 1), 2u * 64u * 72u * 2u);
            down_done = true;
        }
        if (ok && !down_done) {
            ok = core_moe_dispatch(core_moe_exact_down_kernel(down_type), &down_args, sizeof(down_args), db, 6,
                                   core_moe_mm_grid((out_dim + 63u) / 64u, n_total_expert, down_tiles, major),
                                   MTLSizeMake(128, 1, 1), 16384u);
        }
    }
    if (ok) {
        if (f32_sum) {
            ok = core_moe_reduce_ex(out, part, exact_wrote_pbf16 ? NULL : weights, NULL, NULL, NULL, NULL, NULL,
                                    n_tokens, n_slots, n_slots, out_dim, 0u, exact_wrote_pbf16) != 0;
        } else {
            sb[0] = db[4];
            ok = ds4_core_bind_tensor(&sb[1], selected, pairs * sizeof(int32_t), "exact moe selected") &&
                 ds4_core_bind_tensor(&sb[2], out, n_tokens * stride, "exact moe sum") &&
                 ds4_core_bind_tensor(&sb[3], weights, pairs * sizeof(float), "exact moe weights") &&
                 ds4_core_dispatch_pipe(ds4_gpu_get_pipeline("kernel_core_moe_exact_slot_sum"), "exact moe slot sum",
                                        &sum_args, sizeof(sum_args), sb, 4,
                                        MTLSizeMake((out_dim + 255u) / 256u, n_tokens, 1), MTLSizeMake(256, 1, 1));
        }
    }
    if (tp) ds4_gpu_core_moe_set_expert_window(was_first, was_count);
    return ok ? 1 : 0;
}

int ds4_gpu_core_moe_tiled_tensor(
        ds4_gpu_tensor *out, ds4_gpu_tensor *mid, const void *model_map, uint64_t model_size,
        uint64_t gate_offset, uint64_t up_offset, uint64_t down_offset,
        uint32_t gate_type, uint32_t up_type, uint32_t down_type,
        uint32_t in_dim, uint32_t mid_dim, uint32_t out_dim,
        const ds4_gpu_tensor *selected, const ds4_gpu_tensor *weights,
        uint32_t n_total_expert, uint32_t n_slots, float swiglu_clamp, uint32_t layer_index,
        const ds4_gpu_tensor *x, uint32_t n_tokens, ds4_gpu_moe_sum_format sum_format) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!ds4_gpu_core_moe_mv_tiled_enabled() || gate_type != up_type ||
        !ds4_gpu_core_moe_mv_tiled_supported(gate_type, down_type, n_total_expert, n_tokens, n_slots, in_dim, mid_dim) ||
        !out || !model_map || !selected || !weights || !x || out_dim == 0u || g_ssd_streaming_mode) {
        return 0;
    }
    const bool partial_i64 = sum_format != DS4_GPU_MOE_SUM_F32;
    const bool compact = sum_format == DS4_GPU_MOE_SUM_COMPACT;
    if (compact && (n_slots > DS4_MOE_EXACT_COMPACT_MAX_SLOTS || (ds4_gpu_tensor_offset(out) & 7u))) return 0;
    const uint64_t stride = compact ? ds4_moe_exact_compact_row_bytes(out_dim)
                                    : (uint64_t)out_dim * (partial_i64 ? sizeof(int64_t) : sizeof(float));
    if (n_tokens > UINT64_MAX / stride || ds4_gpu_tensor_bytes(out) < (uint64_t)n_tokens * stride) return 0;
    selected = ds4_gpu_tp_slot_mask(selected, n_tokens, n_slots, layer_index);
    if (!selected) return 0;
    const uint64_t pairs = (uint64_t)n_tokens * n_slots;
    const uint64_t mid_bytes = pairs * mid_dim * sizeof(float);
    const uint64_t part_bytes = pairs * out_dim * sizeof(float);
    ds4_gpu_tensor *mid_buf = mid && ds4_gpu_tensor_bytes(mid) >= mid_bytes
        ? mid : core_moe_nax_scratch(&g_core_moe_mm_mid, &g_core_moe_mm_mid_bytes, mid_bytes);
    ds4_gpu_tensor *part = core_moe_nax_scratch(&g_core_moe_exact_part, &g_core_moe_exact_part_bytes, part_bytes);
    if (!mid_buf || !part) return 0;
    const bool tp = g_tp_split_world > 1;
    int32_t own_first = 0, own_count = 0;
    ds4_gpu_tp_own_fill(n_total_expert, &own_first, &own_count);
    uint32_t win_first = 0, win_count = n_total_expert;
    ds4_gpu_tp_expert_range(n_total_expert, &win_first, &win_count);
    uint32_t mask_first = 0, mask_count = n_total_expert;
    if (tp) {
        const uint32_t per = n_total_expert / (uint32_t)g_tp_split_world;
        mask_first = own_count > 0 ? (uint32_t)own_first : (uint32_t)g_tp_split_rank * per;
        mask_count = own_count > 0 ? (uint32_t)own_count
                     : g_tp_split_rank + 1 == g_tp_split_world ? n_total_expert - mask_first : per;
        if (mask_first < win_first || mask_first + mask_count > win_first + win_count) return 0;
    }
    const bool preweighted = !partial_i64 && gate_type == 16u && down_type == 10u && in_dim >= 1024u && (mid_dim % 256u) == 0u;
    const uint32_t was_first = g_core_moe_expert_first, was_count = g_core_moe_expert_count;
    if (tp) ds4_gpu_core_moe_set_expert_window(win_first, win_count);
    bool ok = ds4_gpu_core_moe_mv_tiles_plan_tensor(selected, n_total_expert, n_tokens, n_slots,
                                                    gate_type, down_type, mid_dim, out_dim,
                                                    mask_first, mask_count) != 0 &&
              (preweighted
                   ? core_moe_mv_mid_iq2xxs_weighted_tiled_tensor(mid_buf, x, weights, model_map, model_size,
                                                                  gate_offset, up_offset, n_total_expert, n_tokens,
                                                                  n_slots, in_dim, mid_dim, swiglu_clamp) != 0
                   : ds4_gpu_core_moe_mv_mid_tiled_tensor(mid_buf, x, model_map, model_size, gate_offset, up_offset,
                                                          gate_type, n_total_expert, n_tokens, n_slots, in_dim, mid_dim,
                                                          swiglu_clamp, 0u, 0u, UINT32_MAX) != 0) &&
              ds4_gpu_core_moe_mv_down_tiled_tensor(part, mid_buf, model_map, model_size, down_offset,
                                                    down_type, n_total_expert, n_tokens, n_slots, mid_dim, out_dim,
                                                    0u, UINT32_MAX) != 0;
    if (ok && !partial_i64) {
        const ds4_gpu_tensor *owned = selected;
        if (tp && mask_count < n_total_expert) {
            ds4_gpu_tensor *masked = core_moe_nax_scratch(&g_core_moe_mm_owned, &g_core_moe_mm_owned_bytes,
                                                          pairs * sizeof(int32_t));
            ok = masked != NULL &&
                 ds4_gpu_zero_or_copy_tensor_ordered(masked, selected, pairs * sizeof(int32_t), "moe_tp_owned_copy") != 0 &&
                 ds4_gpu_core_moe_tp_owner_mask_tensor(masked, (uint32_t)pairs, mask_first, mask_count) != 0;
            owned = masked;
        }
        if (ok) {
            ok = ds4_gpu_core_moe_reduce_owned_tensor(out, part, preweighted ? NULL : weights, NULL, NULL, owned,
                                                      n_tokens, n_slots, n_slots, out_dim) != 0;
        }
    } else if (ok) {
        const ds4_gpu_moe_exact_slots_args sum_args = {
            n_tokens, n_slots, out_dim, n_total_expert,
            g_tp_split_rank, g_tp_split_world, own_first, own_count, 1u, compact ? stride : 0u,
        };
        ds4_core_bind sb[4];
        ok = ds4_core_bind_tensor(&sb[0], part, part_bytes, "tiled moe partial") &&
             ds4_core_bind_tensor(&sb[1], selected, pairs * sizeof(int32_t), "tiled moe selected") &&
             ds4_core_bind_tensor(&sb[2], out, (uint64_t)n_tokens * stride, "tiled moe sum") &&
             ds4_core_bind_tensor(&sb[3], weights, pairs * sizeof(float), "tiled moe weights") &&
             ds4_core_dispatch_pipe(ds4_gpu_get_pipeline("kernel_core_moe_exact_slot_sum"), "exact moe slot sum",
                                    &sum_args, sizeof(sum_args), sb, 4,
                                    MTLSizeMake((out_dim + 255u) / 256u, n_tokens, 1), MTLSizeMake(256, 1, 1));
    }
    if (tp) ds4_gpu_core_moe_set_expert_window(was_first, was_count);
    return ok ? 1 : 0;
}

int ds4_gpu_core_moe_raw16_check_tensor(ds4_gpu_tensor *got, ds4_gpu_tensor *staged, ds4_gpu_tensor *want,
                                        const void *model_map, uint64_t model_size, uint64_t offset, uint32_t type,
                                        uint32_t rows, uint32_t dim) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    const uint32_t row_bytes = (type == 14u || type == 12u || type == 8u) ? core_moe_exact_row_bytes(type, dim) : 0u;
    if (!row_bytes || rows == 0u) return 0;
    const struct { uint32_t rows, row_bytes, type, chunks; } args = { rows, row_bytes, type, dim / 16u };
    const uint64_t n = (uint64_t)rows * dim;
    ds4_core_bind b[4];
    if (!ds4_core_bind_weight(&b[0], model_map, model_size, offset, (uint64_t)rows * row_bytes, "raw16 check weights") ||
        !ds4_core_bind_tensor(&b[1], got, n * sizeof(uint16_t), "raw16 check loader") ||
        !ds4_core_bind_tensor(&b[2], staged, n * sizeof(uint16_t), "raw16 check Q4_K staging") ||
        !ds4_core_bind_tensor(&b[3], want, n * sizeof(uint16_t), "raw16 check reference")) return 0;
    return ds4_core_dispatch_pipe(ds4_gpu_get_pipeline("kernel_core_moe_raw16_check"), "raw16 check", &args,
                                  sizeof(args), b, 4, MTLSizeMake(((NSUInteger)rows * args.chunks + 63u) / 64u, 1, 1),
                                  MTLSizeMake(64, 1, 1));
}

static int ds4_gpu_core_moe_pair_batch_grouped_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *mid,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                gate_offset,
        uint64_t                up_offset,
        uint64_t                down_offset,
        uint32_t                gate_type,
        uint32_t                up_type,
        uint32_t                down_type,
        uint64_t                gate_expert_bytes,
        uint64_t                gate_row_bytes,
        uint64_t                up_expert_bytes,
        uint64_t                up_row_bytes,
        uint64_t                down_expert_bytes,
        uint64_t                down_row_bytes,
        uint32_t                expert_in_dim,
        uint32_t                expert_mid_dim,
        uint32_t                out_dim,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *weights,
        uint32_t                n_total_expert,
        uint32_t                n_expert,
        float                   swiglu_clamp,
        uint32_t                layer_index,
        const ds4_gpu_tensor *x,
        uint32_t                n_tokens,
        bool                    partial_i64,
        uint64_t                exact_row_bytes) {
    if (exact_row_bytes && (ds4_gpu_tensor_offset(out) & 7u)) return 0;
    if (!ds4_gpu_core_moe_pair_batch_grouped_available(gate_type,
                                                         up_type,
                                                         down_type,
                                                         n_expert,
                                                         n_tokens)) {
        return 0;
    }
    if (!partial_i64 && n_expert <= 8u && ds4_gpu_core_moe_mm_tensor(out, model_map, model_size,
                                                gate_offset, up_offset, down_offset,
                                                gate_type, up_type, down_type,
                                                gate_expert_bytes, gate_row_bytes,
                                                up_expert_bytes,
                                                down_expert_bytes, down_row_bytes,
                                                expert_in_dim, expert_mid_dim, out_dim,
                                                selected, weights, n_total_expert, n_expert,
                                                swiglu_clamp, x, n_tokens)) {
        return 1;
    }
    if (n_expert > UINT32_MAX / n_tokens ||
        (uint64_t)n_total_expert > UINT64_MAX / gate_expert_bytes ||
        (uint64_t)n_total_expert > UINT64_MAX / up_expert_bytes ||
        (uint64_t)n_total_expert > UINT64_MAX / down_expert_bytes) {
        return 0;
    }

    const uint32_t pair_rows = n_tokens * n_expert;
    if ((uint64_t)pair_rows > UINT64_MAX / expert_mid_dim ||
        (uint64_t)pair_rows > UINT64_MAX / out_dim ||
        (uint64_t)n_tokens > UINT64_MAX / expert_in_dim ||
        (uint64_t)n_tokens > UINT64_MAX / out_dim) {
        return 0;
    }

    const bool mid_f16 = true;
    const NSUInteger mm_id_threadgroup_bytes = 8192u;
    const uint64_t compact_mid_values = (uint64_t)pair_rows * expert_mid_dim;
    const uint64_t down_values = (uint64_t)pair_rows * out_dim;
    const uint64_t x_values = (uint64_t)n_tokens * expert_in_dim;
    const uint64_t out_row_bytes = exact_row_bytes ? exact_row_bytes
                                 : (uint64_t)out_dim * (partial_i64 ? sizeof(int64_t) : sizeof(float));
    if (compact_mid_values > UINT64_MAX / sizeof(float) ||
        compact_mid_values > UINT64_MAX / (mid_f16 ? sizeof(uint16_t) : sizeof(float)) ||
        down_values > UINT64_MAX / sizeof(float) ||
        x_values > UINT64_MAX / sizeof(float) ||
        n_tokens > UINT64_MAX / out_row_bytes) {
        return 0;
    }

    const uint64_t gate_scratch_bytes = compact_mid_values * sizeof(float);
    const uint64_t mid_bytes = compact_mid_values * (mid_f16 ? sizeof(uint16_t) : sizeof(float));
    const uint64_t down_scratch_bytes = down_values * sizeof(float);
    const uint64_t x_bytes = x_values * sizeof(float);
    const uint64_t out_bytes = n_tokens * out_row_bytes;
    const uint64_t selected_values = (uint64_t)n_tokens * n_expert;
    const uint64_t selected_bytes = selected_values * sizeof(int32_t);
    const uint64_t weights_bytes = selected_values * sizeof(float);
    if (gate_scratch_bytes > UINT64_MAX - gate_scratch_bytes ||
        gate_scratch_bytes > NSUIntegerMax ||
        gate_scratch_bytes * 2ull > NSUIntegerMax ||
        down_scratch_bytes > NSUIntegerMax) {
        return 0;
    }

    uint32_t first_expert = 0;
    uint32_t n_bind_expert = 0;
    ds4_gpu_tp_expert_range(n_total_expert, &first_expert, &n_bind_expert);
    gate_offset += (uint64_t)first_expert * gate_expert_bytes;
    up_offset += (uint64_t)first_expert * up_expert_bytes;
    down_offset += (uint64_t)first_expert * down_expert_bytes;
    const uint64_t gate_tensor_bytes = (uint64_t)n_bind_expert * gate_expert_bytes;
    const uint64_t up_tensor_bytes = (uint64_t)n_bind_expert * up_expert_bytes;
    const uint64_t down_tensor_bytes = (uint64_t)n_bind_expert * down_expert_bytes;

    @autoreleasepool {
        id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(x);
        id<MTLBuffer> midbuf = ds4_gpu_tensor_buffer(mid);
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out);
        id<MTLBuffer> selectedbuf = ds4_gpu_tensor_buffer(selected);
        id<MTLBuffer> weightsbuf = ds4_gpu_tensor_buffer(weights);
        if (!xbuf || !midbuf || !outbuf || !selectedbuf || !weightsbuf ||
            ds4_gpu_tensor_bytes(x) < x_bytes ||
            ds4_gpu_tensor_bytes(mid) < mid_bytes ||
            ds4_gpu_tensor_bytes(out) < out_bytes ||
            ds4_gpu_tensor_bytes(selected) < selected_bytes ||
            ds4_gpu_tensor_bytes(weights) < weights_bytes) {
            fprintf(stderr, "ds4: Metal GLM grouped routed MoE received undersized activation buffers\n");
            return 0;
        }
        uint64_t gate_inner = 0;
        uint64_t up_inner = 0;
        uint64_t down_inner = 0;
        id<MTLBuffer> gatebuf = ds4_gpu_wrap_model_range(model_map, model_size,
                                                         gate_offset, gate_tensor_bytes,
                                                         &gate_inner);
        id<MTLBuffer> upbuf = ds4_gpu_wrap_model_range(model_map, model_size,
                                                       up_offset, up_tensor_bytes,
                                                       &up_inner);
        id<MTLBuffer> downbuf = ds4_gpu_wrap_model_range(model_map, model_size,
                                                         down_offset, down_tensor_bytes,
                                                         &down_inner);
        if (!gatebuf || !upbuf || !downbuf) return 0;

        if (!ds4_gpu_ensure_scratch_buffer(&g_moe_gate_scratch_buffer,
                                           &g_moe_gate_scratch_bytes,
                                           (NSUInteger)(gate_scratch_bytes * 2ull),
                                           "ds4_glm_moe_gate_up_scratch")) {
            return 0;
        }
        if ((n_expert > 1 || partial_i64) &&
            !ds4_gpu_ensure_scratch_buffer(&g_moe_down_scratch_buffer,
                                           &g_moe_down_scratch_bytes,
                                           (NSUInteger)down_scratch_bytes,
                                           "ds4_glm_moe_down_scratch")) {
            return 0;
        }

        id<MTLComputePipelineState> map_pipeline =
            ds4_gpu_get_pipeline(ds4_gpu_mul_mm_id_map0_name(n_expert));
        id<MTLComputePipelineState> gate_pipeline = ds4_gpu_routed_mm_pipeline(gate_type);
        id<MTLComputePipelineState> up_pipeline = ds4_gpu_routed_mm_pipeline(up_type);
        id<MTLComputePipelineState> down_pipeline =
            ds4_gpu_routed_mm_f16_rhs_pipeline(down_type);
        if (!map_pipeline || !gate_pipeline || !up_pipeline || !down_pipeline) {
            return 0;
        }

        ds4_gpu_mul_mm_id_map_args map_args =
            ds4_gpu_make_mul_mm_id_map_args(expert_in_dim, n_total_expert, 1, n_expert, n_tokens);
        ds4_gpu_mul_mm_id_args gate_args =
            ds4_gpu_make_mul_mm_id_args(expert_in_dim, expert_mid_dim, n_total_expert,
                                          gate_row_bytes, gate_expert_bytes,
                                          1, n_expert, n_tokens);
        ds4_gpu_mul_mm_id_args up_args =
            ds4_gpu_make_mul_mm_id_args(expert_in_dim, expert_mid_dim, n_total_expert,
                                          up_row_bytes, up_expert_bytes,
                                          1, n_expert, n_tokens);
        ds4_gpu_mul_mm_id_args down_args =
            ds4_gpu_make_mul_mm_id_args_src1_size(expert_mid_dim, out_dim, n_total_expert,
                                                    down_row_bytes, down_expert_bytes,
                                                    n_expert, n_expert, n_tokens,
                                                    mid_f16 ? sizeof(uint16_t) : sizeof(float));
        gate_args.tp_rank = g_tp_split_rank;
        gate_args.tp_world = g_tp_split_world;
        ds4_gpu_tp_own_fill(n_total_expert, &gate_args.tp_own_first, &gate_args.tp_own_count);
        gate_args.tp_expert_base = (int32_t)first_expert;
        up_args.tp_rank = g_tp_split_rank;
        up_args.tp_world = g_tp_split_world;
        ds4_gpu_tp_own_fill(n_total_expert, &up_args.tp_own_first, &up_args.tp_own_count);
        up_args.tp_expert_base = (int32_t)first_expert;
        down_args.tp_rank = g_tp_split_rank;
        down_args.tp_world = g_tp_split_world;
        ds4_gpu_tp_own_fill(n_total_expert, &down_args.tp_own_first, &down_args.tp_own_count);
        down_args.tp_expert_base = (int32_t)first_expert;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        const bool glm_moe_stage_profile = false;
        const char *glm_moe_stage_filter = NULL;
        double glm_moe_stage_t0 = 0.0;
        if (glm_moe_stage_profile) {
            if (ds4_gpu_end_commands() == 0 || ds4_gpu_begin_commands() == 0) {
                return 0;
            }
            cb = ds4_gpu_command_buffer(&owned);
            if (!cb) return 0;
            glm_moe_stage_t0 = ds4_gpu_now_ms();
        }

        int ok = 1;
#define DS4_METAL_PROFILE_GLM_GROUPED_MOE_STAGE(name) do { \
            if (ok && glm_moe_stage_profile) { \
                if (ds4_gpu_end_commands() == 0) { \
                    ok = 0; \
                } else { \
                    const char *stage_name = (name); \
                    const double now_ms = ds4_gpu_now_ms(); \
                    const int print_stage = \
                        !glm_moe_stage_filter || !glm_moe_stage_filter[0] || \
                        strstr(stage_name, glm_moe_stage_filter) != NULL; \
                    if (print_stage) { \
                        fprintf(stderr, \
                                "ds4: Metal GLM grouped routed MoE stage layer=%u tokens=%u pairs=%u experts=%u " \
                                "gate=%s down=%s mid=%s %s=%.3f ms\n", \
                                layer_index, n_tokens, pair_rows, n_expert, \
                                ds4_gpu_metal_tensor_type_name(gate_type), \
                                ds4_gpu_metal_tensor_type_name(down_type), \
                                mid_f16 ? "f16" : "f32", \
                                stage_name, now_ms - glm_moe_stage_t0); \
                    } \
                    glm_moe_stage_t0 = now_ms; \
                    if (ds4_gpu_begin_commands() == 0) { \
                        ok = 0; \
                    } else { \
                        cb = ds4_gpu_command_buffer(&owned); \
                        if (!cb) ok = 0; \
                    } \
                } \
            } \
        } while (0)

        ok = ds4_gpu_encode_mul_mm_id_map(cb,
                                           map_pipeline,
                                           &map_args,
                                           &gate_args,
                                           selectedbuf,
                                           ds4_gpu_tensor_offset(selected));
        DS4_METAL_PROFILE_GLM_GROUPED_MOE_STAGE("map");
        if (ok) {
            ok = ds4_gpu_encode_mul_mm_id_mapped_tile(cb,
                                                       gate_pipeline,
                                                       &gate_args,
                                                       gatebuf,
                                                       (NSUInteger)gate_inner,
                                                       xbuf,
                                                       ds4_gpu_tensor_offset(x),
                                                       g_moe_gate_scratch_buffer,
                                                       0,
                                                       mm_id_threadgroup_bytes);
        }
        DS4_METAL_PROFILE_GLM_GROUPED_MOE_STAGE("gate");
        if (ok) {
            ok = ds4_gpu_encode_mul_mm_id_mapped_tile(cb,
                                                       up_pipeline,
                                                       &up_args,
                                                       upbuf,
                                                       (NSUInteger)up_inner,
                                                       xbuf,
                                                       ds4_gpu_tensor_offset(x),
                                                       g_moe_gate_scratch_buffer,
                                                       (NSUInteger)gate_scratch_bytes,
                                                       mm_id_threadgroup_bytes);
        }
        DS4_METAL_PROFILE_GLM_GROUPED_MOE_STAGE("up");
        if (ok) {
            ok = ds4_gpu_encode_moe_swiglu_weight(cb,
                                                   g_moe_gate_scratch_buffer,
                                                   0,
                                                   g_moe_gate_scratch_buffer,
                                                   (NSUInteger)gate_scratch_bytes,
                                                   midbuf,
                                                   ds4_gpu_tensor_offset(mid),
                                                   weightsbuf,
                                                   ds4_gpu_tensor_offset(weights),
                                                   expert_mid_dim,
                                                   pair_rows,
                                                   swiglu_clamp,
                                                   mid_f16);
        }
        DS4_METAL_PROFILE_GLM_GROUPED_MOE_STAGE("activation_weight");

        const bool down_to_out = n_expert == 1 && !partial_i64;
        id<MTLBuffer> down_dst = down_to_out ? outbuf : g_moe_down_scratch_buffer;
        NSUInteger down_dst_off = down_to_out ? ds4_gpu_tensor_offset(out) : 0;
        if (ok) {
            ok = ds4_gpu_encode_mul_mm_id_mapped_tile(cb,
                                                       down_pipeline,
                                                       &down_args,
                                                       downbuf,
                                                       (NSUInteger)down_inner,
                                                       midbuf,
                                                       ds4_gpu_tensor_offset(mid),
                                                       down_dst,
                                                       down_dst_off,
                                                       mm_id_threadgroup_bytes);
        }
        DS4_METAL_PROFILE_GLM_GROUPED_MOE_STAGE("down");
        if (ok && partial_i64) {
            ok = ds4_gpu_encode_moe_exact_slot_sum(cb, down_dst, down_dst_off, selectedbuf,
                                                   ds4_gpu_tensor_offset(selected), outbuf,
                                                   ds4_gpu_tensor_offset(out), &down_args, n_total_expert,
                                                   n_expert, out_dim, n_tokens, exact_row_bytes);
        } else if (ok && n_expert > 1) {
            ok = ds4_gpu_encode_moe_sum_experts(cb,
                                                 down_dst,
                                                 down_dst_off,
                                                 outbuf,
                                                 ds4_gpu_tensor_offset(out),
                                                 out_dim,
                                                 n_expert,
                                                 n_tokens);
        }
        DS4_METAL_PROFILE_GLM_GROUPED_MOE_STAGE("sum");
        if (!ok) return 0;

        if (!ds4_gpu_finish_command_buffer(cb, owned, "GLM grouped routed batch MoE")) {
            return 0;
        }
#undef DS4_METAL_PROFILE_GLM_GROUPED_MOE_STAGE
    }

    return 1;
}

static int ds4_gpu_core_moe_pair_batch_grouped_addr_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *mid,
        id<MTLBuffer>          gate_addrs,
        id<MTLBuffer>          up_addrs,
        id<MTLBuffer>          down_addrs,
        id<MTLBuffer>          overflow_gate,
        id<MTLBuffer>          overflow_up,
        id<MTLBuffer>          overflow_down,
        uint32_t               gate_type,
        uint32_t               up_type,
        uint32_t               down_type,
        uint64_t               gate_expert_bytes,
        uint64_t               gate_row_bytes,
        uint64_t               up_expert_bytes,
        uint64_t               up_row_bytes,
        uint64_t               down_expert_bytes,
        uint64_t               down_row_bytes,
        uint32_t               expert_in_dim,
        uint32_t               expert_mid_dim,
        uint32_t               out_dim,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *weights,
        uint32_t               n_total_expert,
        uint32_t               n_expert,
        float                  swiglu_clamp,
        uint32_t               layer_index,
        const ds4_gpu_tensor *x,
        uint32_t               n_tokens,
        ds4_gpu_stream_expert_cache_entry * const *resources,
        uint32_t               resource_count) {
    if (n_expert > UINT32_MAX / n_tokens ||
        !gate_addrs || !up_addrs || !down_addrs ||
        !ds4_gpu_core_moe_pair_batch_grouped_available(gate_type,
                                                        up_type,
                                                        down_type,
                                                        n_expert,
                                                        n_tokens)) {
        return 0;
    }

    const uint32_t pair_rows = n_tokens * n_expert;
    if ((uint64_t)pair_rows > UINT64_MAX / expert_mid_dim ||
        (uint64_t)pair_rows > UINT64_MAX / out_dim ||
        (uint64_t)n_tokens > UINT64_MAX / expert_in_dim ||
        (uint64_t)n_tokens > UINT64_MAX / out_dim) {
        return 0;
    }

    const bool mid_f16 = true;
    const NSUInteger mm_id_threadgroup_bytes = 8192u;
    const uint64_t compact_mid_values = (uint64_t)pair_rows * expert_mid_dim;
    const uint64_t down_values = (uint64_t)pair_rows * out_dim;
    const uint64_t x_values = (uint64_t)n_tokens * expert_in_dim;
    const uint64_t out_values = (uint64_t)n_tokens * out_dim;
    if (compact_mid_values > UINT64_MAX / sizeof(float) ||
        compact_mid_values > UINT64_MAX / sizeof(uint16_t) ||
        down_values > UINT64_MAX / sizeof(float) ||
        x_values > UINT64_MAX / sizeof(float) ||
        out_values > UINT64_MAX / sizeof(float)) {
        return 0;
    }

    const uint64_t gate_scratch_bytes = compact_mid_values * sizeof(float);
    const uint64_t mid_bytes = compact_mid_values * sizeof(uint16_t);
    const uint64_t down_scratch_bytes = down_values * sizeof(float);
    const uint64_t x_bytes = x_values * sizeof(float);
    const uint64_t out_bytes = out_values * sizeof(float);
    const uint64_t selected_values = (uint64_t)n_tokens * n_expert;
    const uint64_t selected_bytes = selected_values * sizeof(int32_t);
    const uint64_t weights_bytes = selected_values * sizeof(float);
    if (gate_scratch_bytes > UINT64_MAX - gate_scratch_bytes ||
        gate_scratch_bytes > NSUIntegerMax ||
        gate_scratch_bytes * 2ull > NSUIntegerMax ||
        down_scratch_bytes > NSUIntegerMax) {
        return 0;
    }

    @autoreleasepool {
        id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(x);
        id<MTLBuffer> midbuf = ds4_gpu_tensor_buffer(mid);
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out);
        id<MTLBuffer> selectedbuf = ds4_gpu_tensor_buffer(selected);
        id<MTLBuffer> weightsbuf = ds4_gpu_tensor_buffer(weights);
        if (!xbuf || !midbuf || !outbuf || !selectedbuf || !weightsbuf ||
            ds4_gpu_tensor_bytes(x) < x_bytes ||
            ds4_gpu_tensor_bytes(mid) < mid_bytes ||
            ds4_gpu_tensor_bytes(out) < out_bytes ||
            ds4_gpu_tensor_bytes(selected) < selected_bytes ||
            ds4_gpu_tensor_bytes(weights) < weights_bytes) {
            fprintf(stderr, "ds4: Metal GLM grouped-address routed MoE received undersized activation buffers\n");
            return 0;
        }
        if (!ds4_gpu_ensure_scratch_buffer(&g_moe_gate_scratch_buffer,
                                           &g_moe_gate_scratch_bytes,
                                           (NSUInteger)(gate_scratch_bytes * 2ull),
                                           "ds4_glm_moe_gate_up_scratch")) {
            return 0;
        }
        if (n_expert > 1 &&
            !ds4_gpu_ensure_scratch_buffer(&g_moe_down_scratch_buffer,
                                           &g_moe_down_scratch_bytes,
                                           (NSUInteger)down_scratch_bytes,
                                           "ds4_glm_moe_down_scratch")) {
            return 0;
        }

        id<MTLComputePipelineState> map_pipeline =
            ds4_gpu_get_pipeline(ds4_gpu_mul_mm_id_map0_name(n_expert));
        id<MTLComputePipelineState> gate_pipeline =
            ds4_gpu_routed_mm_addr_pipeline(gate_type);
        id<MTLComputePipelineState> up_pipeline =
            ds4_gpu_routed_mm_addr_pipeline(up_type);
        id<MTLComputePipelineState> down_pipeline =
            ds4_gpu_routed_mm_addr_f16_rhs_pipeline(down_type);
        if (!map_pipeline || !gate_pipeline || !up_pipeline || !down_pipeline) {
            return 0;
        }

        ds4_gpu_mul_mm_id_map_args map_args =
            ds4_gpu_make_mul_mm_id_map_args(expert_in_dim, n_total_expert, 1, n_expert, n_tokens);
        ds4_gpu_mul_mm_id_args gate_args =
            ds4_gpu_make_mul_mm_id_args(expert_in_dim, expert_mid_dim, n_total_expert,
                                          gate_row_bytes, gate_expert_bytes,
                                          1, n_expert, n_tokens);
        ds4_gpu_mul_mm_id_args up_args =
            ds4_gpu_make_mul_mm_id_args(expert_in_dim, expert_mid_dim, n_total_expert,
                                          up_row_bytes, up_expert_bytes,
                                          1, n_expert, n_tokens);
        ds4_gpu_mul_mm_id_args down_args =
            ds4_gpu_make_mul_mm_id_args_src1_size(expert_mid_dim, out_dim, n_total_expert,
                                                    down_row_bytes, down_expert_bytes,
                                                    n_expert, n_expert, n_tokens,
                                                    sizeof(uint16_t));
        gate_args.tp_rank = g_tp_split_rank;
        gate_args.tp_world = g_tp_split_world;
        ds4_gpu_tp_own_fill(n_total_expert, &gate_args.tp_own_first, &gate_args.tp_own_count);
        up_args.tp_rank = g_tp_split_rank;
        up_args.tp_world = g_tp_split_world;
        ds4_gpu_tp_own_fill(n_total_expert, &up_args.tp_own_first, &up_args.tp_own_count);
        down_args.tp_rank = g_tp_split_rank;
        down_args.tp_world = g_tp_split_world;
        ds4_gpu_tp_own_fill(n_total_expert, &down_args.tp_own_first, &down_args.tp_own_count);
        if (!ds4_gpu_stream_expert_cache_mark_entries_inflight(resources,
                                                               resource_count,
                                                               0)) {
            return 0;
        }

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        const bool glm_moe_stage_profile = false;
        const char *glm_moe_stage_filter = NULL;
        double glm_moe_stage_t0 = 0.0;
        if (glm_moe_stage_profile) {
            if (ds4_gpu_end_commands() == 0 || ds4_gpu_begin_commands() == 0) {
                return 0;
            }
            cb = ds4_gpu_command_buffer(&owned);
            if (!cb) return 0;
            glm_moe_stage_t0 = ds4_gpu_now_ms();
        }

        int ok = 1;
#define DS4_METAL_PROFILE_GLM_GROUPED_ADDR_MOE_STAGE(name) do { \
            if (ok && glm_moe_stage_profile) { \
                if (ds4_gpu_end_commands() == 0) { \
                    ok = 0; \
                } else { \
                    const char *stage_name = (name); \
                    const double now_ms = ds4_gpu_now_ms(); \
                    const int print_stage = \
                        !glm_moe_stage_filter || !glm_moe_stage_filter[0] || \
                        strstr(stage_name, glm_moe_stage_filter) != NULL; \
                    if (print_stage) { \
                        fprintf(stderr, \
                                "ds4: Metal GLM grouped-address routed MoE stage layer=%u tokens=%u pairs=%u experts=%u " \
                                "gate=%s down=%s mid=f16 %s=%.3f ms\n", \
                                layer_index, n_tokens, pair_rows, n_expert, \
                                ds4_gpu_metal_tensor_type_name(gate_type), \
                                ds4_gpu_metal_tensor_type_name(down_type), \
                                stage_name, now_ms - glm_moe_stage_t0); \
                    } \
                    glm_moe_stage_t0 = now_ms; \
                    if (ds4_gpu_begin_commands() == 0) { \
                        ok = 0; \
                    } else { \
                        cb = ds4_gpu_command_buffer(&owned); \
                        if (!cb) ok = 0; \
                    } \
                } \
            } \
        } while (0)

        ok = ds4_gpu_encode_mul_mm_id_map(cb,
                                           map_pipeline,
                                           &map_args,
                                           &gate_args,
                                           selectedbuf,
                                           ds4_gpu_tensor_offset(selected));
        DS4_METAL_PROFILE_GLM_GROUPED_ADDR_MOE_STAGE("map");
        if (ok) {
            ok = ds4_gpu_encode_mul_mm_id_addr_mapped_tile(cb,
                                                           gate_pipeline,
                                                           &gate_args,
                                                           gate_addrs,
                                                           xbuf,
                                                           ds4_gpu_tensor_offset(x),
                                                           g_moe_gate_scratch_buffer,
                                                           0,
                                                           mm_id_threadgroup_bytes,
                                                           resources,
                                                           resource_count,
                                                           0,
                                                           overflow_gate);
        }
        DS4_METAL_PROFILE_GLM_GROUPED_ADDR_MOE_STAGE("gate");
        if (ok) {
            ok = ds4_gpu_encode_mul_mm_id_addr_mapped_tile(cb,
                                                           up_pipeline,
                                                           &up_args,
                                                           up_addrs,
                                                           xbuf,
                                                           ds4_gpu_tensor_offset(x),
                                                           g_moe_gate_scratch_buffer,
                                                           (NSUInteger)gate_scratch_bytes,
                                                           mm_id_threadgroup_bytes,
                                                           resources,
                                                           resource_count,
                                                           1,
                                                           overflow_up);
        }
        DS4_METAL_PROFILE_GLM_GROUPED_ADDR_MOE_STAGE("up");
        if (ok) {
            ok = ds4_gpu_encode_moe_swiglu_weight(cb,
                                                   g_moe_gate_scratch_buffer,
                                                   0,
                                                   g_moe_gate_scratch_buffer,
                                                   (NSUInteger)gate_scratch_bytes,
                                                   midbuf,
                                                   ds4_gpu_tensor_offset(mid),
                                                   weightsbuf,
                                                   ds4_gpu_tensor_offset(weights),
                                                   expert_mid_dim,
                                                   pair_rows,
                                                   swiglu_clamp,
                                                   mid_f16);
        }
        DS4_METAL_PROFILE_GLM_GROUPED_ADDR_MOE_STAGE("activation_weight");

        id<MTLBuffer> down_dst = n_expert == 1 ? outbuf : g_moe_down_scratch_buffer;
        NSUInteger down_dst_off = n_expert == 1 ? ds4_gpu_tensor_offset(out) : 0;
        if (ok) {
            ok = ds4_gpu_encode_mul_mm_id_addr_mapped_tile(cb,
                                                           down_pipeline,
                                                           &down_args,
                                                           down_addrs,
                                                           midbuf,
                                                           ds4_gpu_tensor_offset(mid),
                                                           down_dst,
                                                           down_dst_off,
                                                           mm_id_threadgroup_bytes,
                                                           resources,
                                                           resource_count,
                                                           2,
                                                           overflow_down);
        }
        DS4_METAL_PROFILE_GLM_GROUPED_ADDR_MOE_STAGE("down");
        if (ok && n_expert > 1) {
            ok = ds4_gpu_encode_moe_sum_experts(cb,
                                                 down_dst,
                                                 down_dst_off,
                                                 outbuf,
                                                 ds4_gpu_tensor_offset(out),
                                                 out_dim,
                                                 n_expert,
                                                 n_tokens);
        }
        DS4_METAL_PROFILE_GLM_GROUPED_ADDR_MOE_STAGE("sum");
        if (!ok) return 0;

        if (!ds4_gpu_finish_command_buffer(cb, owned,
                                           "GLM grouped-address routed batch MoE")) {
            return 0;
        }
#undef DS4_METAL_PROFILE_GLM_GROUPED_ADDR_MOE_STAGE
    }

    return 1;
}

static int ds4_gpu_core_moe_pair_stream_direct(
        const void *model_map, uint64_t model_size, const uint64_t offsets[3], const uint64_t bytes[3],
        ds4_gpu_core_moe_pair_args args, bool compact, bool resume_batch,
        id<MTLComputePipelineState> pair, NSUInteger pair_groups, NSUInteger pair_threads, NSUInteger pair_smem,
        id<MTLComputePipelineState> down, NSUInteger down_groups, NSUInteger down_threads, NSUInteger down_smem,
        ds4_gpu_tensor *out, ds4_gpu_tensor *mid, const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *weights, const ds4_gpu_tensor *x) {
    const bool had_batch = g_batch_cb != nil;
    if (had_batch ? (!ds4_gpu_end_commands() || g_batch_cb) : !ds4_gpu_wait_committed()) return 0;
    const uint32_t rows = args.n_tokens, slots = args.n_expert_used;
    const uint64_t pairs = (uint64_t)rows * slots;
    if (args.n_total_expert > DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT) return 0;
    uint32_t first, count;
    ds4_gpu_tp_effective_ownership(args.n_total_expert, &first, &count);
    id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out), midbuf = ds4_gpu_tensor_buffer(mid);
    id<MTLBuffer> selectedbuf = ds4_gpu_tensor_buffer(selected), weightsbuf = ds4_gpu_tensor_buffer(weights);
    id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(x);
    const uint8_t *ids_host = ds4_gpu_buffer_host_bytes(selectedbuf);
    uint8_t *out_host = ds4_gpu_buffer_host_bytes(outbuf), *mid_host = ds4_gpu_buffer_host_bytes(midbuf);
    if (!ids_host || !out_host || !mid_host) return 0;
    const int32_t *ids = (const int32_t *)(ids_host + ds4_gpu_tensor_offset(selected));
    out_host += ds4_gpu_tensor_offset(out);
    mid_host += ds4_gpu_tensor_offset(mid);
    bool used[DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT] = {false};
    bool have_owned = false;
    for (uint64_t i = 0; i < pairs; i++) {
        const uint32_t expert = (uint32_t)ids[i];
        if (ids[i] == -1) {
            if (args.tp_world < 2 || args.down_type == DS4_METAL_TENSOR_Q8_0)
                memset(mid_host + (i / slots * args.mid_token_stride + i % slots * args.mid_dim) * sizeof(float),
                       0, (uint64_t)args.mid_dim * sizeof(float));
        } else if (expert >= args.n_total_expert) {
            return 0;
        } else if (expert - first < count) {
            used[expert] = have_owned = true;
        }
    }

    const uint64_t term_bytes = compact ? ds4_moe_exact_compact_row_bytes(args.out_dim)
                                        : (uint64_t)args.out_dim * sizeof(int64_t);
    memset(out_host, 0, rows * term_bytes);
    if (!have_owned) return !(resume_batch || had_batch) || ds4_gpu_begin_commands();
    ds4_gpu_stream_expert_cache_release_for_direct();
    __attribute__((objc_precise_lifetime)) id<MTLBuffer> term =
        [g_device newBufferWithLength:(NSUInteger)term_bytes options:MTLResourceStorageModeShared];
    if (!term) return 0;
    term.label = @"ds4_stream_expert_exact_term";
    const char *add_kernel = compact ? "kernel_core_moe_exact_add_compact" : "kernel_core_moe_exact_add";
    const core_moe_exact_elements add_args = {args.out_dim, args.out_dim, term_bytes};
    const void *add = compact ? (const void *)&add_args : (const void *)&add_args.n;
    const NSUInteger add_size = compact ? sizeof(add_args) : sizeof(add_args.n);
    args.n_tokens = 1;
    args.n_expert_used = 1;
    for (uint32_t expert = first; expert < first + count; expert++) {
        if (!used[expert]) continue;
        @autoreleasepool {
            uint64_t gate_inner, up_inner, down_inner;
            __attribute__((objc_precise_lifetime)) id<MTLBuffer> gate =
                ds4_gpu_wrap_model_exact_range_owned(model_map, model_size, offsets[0] + expert * bytes[0],
                                                      bytes[0], &gate_inner);
            __attribute__((objc_precise_lifetime)) id<MTLBuffer> up =
                ds4_gpu_wrap_model_exact_range_owned(model_map, model_size, offsets[1] + expert * bytes[1],
                                                      bytes[1], &up_inner);
            __attribute__((objc_precise_lifetime)) id<MTLBuffer> downbuf =
                ds4_gpu_wrap_model_exact_range_owned(model_map, model_size, offsets[2] + expert * bytes[2],
                                                      bytes[2], &down_inner);
            int owned = 0;
            id<MTLCommandBuffer> cb = gate && up && downbuf ? ds4_gpu_command_buffer(&owned) : nil;
            if (!cb) return 0;
            args.tp_expert_base = (int32_t)expert;
            for (uint64_t i = 0; i < pairs; i++) {
                if ((uint32_t)ids[i] != expert) continue;
                const uint64_t row = i / slots, slot = i % slots;
                const NSUInteger selected_off = ds4_gpu_tensor_offset(selected) + i * sizeof(*ids);
                const NSUInteger mid_off = ds4_gpu_tensor_offset(mid) +
                    (row * args.mid_token_stride + slot * args.mid_dim) * sizeof(float);
                const NSUInteger out_off = ds4_gpu_tensor_offset(out) + row * term_bytes;
                id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
                if (!enc) return 0;
                [enc setComputePipelineState:pair];
                [enc setBytes:&args length:sizeof(args) atIndex:0];
                [enc setBuffer:gate offset:gate_inner atIndex:1];
                [enc setBuffer:up offset:up_inner atIndex:2];
                [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(x) + row * args.in_dim * sizeof(float) atIndex:3];
                [enc setBuffer:selectedbuf offset:selected_off atIndex:4];
                [enc setBuffer:weightsbuf offset:ds4_gpu_tensor_offset(weights) + i * sizeof(float) atIndex:5];
                [enc setBuffer:midbuf offset:mid_off atIndex:6];
                if (pair_smem) [enc setThreadgroupMemoryLength:pair_smem atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(pair_groups, 1, 1)
                     threadsPerThreadgroup:MTLSizeMake(pair_threads, 1, 1)];
                ds4_gpu_end_compute_encoder(cb, enc);

                enc = ds4_gpu_compute_encoder(cb);
                if (!enc) return 0;
                [enc setComputePipelineState:down];
                [enc setBytes:&args length:sizeof(args) atIndex:0];
                [enc setBuffer:downbuf offset:down_inner atIndex:1];
                [enc setBuffer:selectedbuf offset:selected_off atIndex:2];
                [enc setBuffer:midbuf offset:mid_off atIndex:3];
                [enc setBuffer:term offset:0 atIndex:4];
                if (down_smem) [enc setThreadgroupMemoryLength:down_smem atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(down_groups, 1, 1)
                     threadsPerThreadgroup:MTLSizeMake(down_threads, 1, 1)];
                ds4_gpu_end_compute_encoder(cb, enc);
                if (!core_moe_exact_elementwise_encode(cb, add_kernel, outbuf, out_off, outbuf, out_off, term, 0,
                                                        add, add_size, args.out_dim)) return 0;
            }
            if (!ds4_gpu_finish_command_buffer(cb, owned, "SSD direct routed expert")) return 0;
        }
    }
    return !(resume_batch || had_batch) || ds4_gpu_begin_commands();
}

typedef enum {
    CORE_MOE_PAIRS,
    CORE_MOE_ALLOW_GROUPED,
    CORE_MOE_REQUIRE_GROUPED,
} core_moe_pair_path;

static int ds4_gpu_core_moe_pair_batch_tensor_impl(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *mid,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                gate_offset,
        uint64_t                up_offset,
        uint64_t                down_offset,
        uint32_t                gate_type,
        uint32_t                up_type,
        uint32_t                down_type,
        uint64_t                gate_expert_bytes,
        uint64_t                gate_row_bytes,
        uint64_t                up_expert_bytes,
        uint64_t                up_row_bytes,
        uint64_t                down_expert_bytes,
        uint64_t                down_row_bytes,
        uint32_t                expert_in_dim,
        uint32_t                expert_mid_dim,
        uint32_t                out_dim,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *weights,
        uint32_t                n_total_expert,
        uint32_t                n_expert,
        float                   swiglu_clamp,
        uint32_t                layer_index,
        const ds4_gpu_tensor *x,
        uint32_t                n_tokens,
        uint32_t                mid_token_stride,
        core_moe_pair_path      path,
        bool                    force_scalar_q4_pair,
        ds4_gpu_moe_sum_format  sum_format,
        ds4_gpu_core_moe_tail_state *tail) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    const bool partial_i64 = sum_format != DS4_GPU_MOE_SUM_F32;
    const bool compact = sum_format == DS4_GPU_MOE_SUM_COMPACT;
    const uint64_t exact_row_bytes = compact ? ds4_moe_exact_compact_row_bytes(out_dim) : 0;
    const uint64_t out_row_bytes = compact ? exact_row_bytes : (uint64_t)out_dim *
        (partial_i64 ? sizeof(int64_t) : sizeof(float));
    if (!out || !mid || !model_map || !selected || !weights || !x ||
        n_tokens == 0 ||
        n_total_expert == 0 || n_expert == 0 || n_expert > 256u ||
        n_expert > n_total_expert ||
        (compact && n_expert > DS4_MOE_EXACT_COMPACT_MAX_SLOTS) ||
        expert_in_dim == 0 || expert_mid_dim == 0 || out_dim == 0 ||
        gate_expert_bytes == 0 || gate_row_bytes == 0 ||
        up_expert_bytes == 0 || up_row_bytes == 0 ||
        down_expert_bytes == 0 || down_row_bytes == 0 ||
        (expert_in_dim % 256u) != 0 ||
        (expert_mid_dim % 256u) != 0 ||
        !ds4_gpu_core_moe_pair_gate_type_supported(gate_type, up_type) ||
        !ds4_gpu_core_moe_pair_down_type_supported(gate_type, down_type) ||
        (partial_i64 && down_type != DS4_METAL_TENSOR_Q4_K && down_type != DS4_METAL_TENSOR_Q6_K &&
         down_type != DS4_METAL_TENSOR_Q8_0)) {
        return 0;
    }

    const uint64_t per_token_mid = (uint64_t)n_expert * expert_mid_dim;
    if ((uint64_t)mid_token_stride < per_token_mid ||
        (uint64_t)n_total_expert > UINT64_MAX / gate_expert_bytes ||
        (uint64_t)n_total_expert > UINT64_MAX / up_expert_bytes ||
        (uint64_t)n_total_expert > UINT64_MAX / down_expert_bytes ||
        (uint64_t)expert_mid_dim > UINT64_MAX / gate_row_bytes ||
        (uint64_t)expert_mid_dim > UINT64_MAX / up_row_bytes ||
        (uint64_t)out_dim > UINT64_MAX / down_row_bytes ||
        (uint64_t)n_tokens > UINT64_MAX / expert_in_dim ||
        (uint64_t)n_tokens > UINT64_MAX / out_dim) {
        fprintf(stderr, "ds4: Metal GLM routed batch MoE tensor byte size overflow\n");
        return 0;
    }

    const uint64_t full_gate_tensor_bytes =
        (uint64_t)n_total_expert * gate_expert_bytes;
    const uint64_t full_up_tensor_bytes =
        (uint64_t)n_total_expert * up_expert_bytes;
    const uint64_t full_down_tensor_bytes =
        (uint64_t)n_total_expert * down_expert_bytes;
    if (gate_expert_bytes != (uint64_t)expert_mid_dim * gate_row_bytes ||
        up_expert_bytes != (uint64_t)expert_mid_dim * up_row_bytes ||
        down_expert_bytes != (uint64_t)out_dim * down_row_bytes) {
        fprintf(stderr, "ds4: Metal GLM routed batch MoE received inconsistent expert strides\n");
        return 0;
    }
    if (gate_offset > model_size || full_gate_tensor_bytes > model_size - gate_offset ||
        up_offset > model_size || full_up_tensor_bytes > model_size - up_offset ||
        down_offset > model_size || full_down_tensor_bytes > model_size - down_offset) {
        fprintf(stderr, "ds4: Metal GLM routed batch MoE tensor range is outside the mapped model\n");
        return 0;
    }
    selected = ds4_gpu_tp_slot_mask(selected, n_tokens, n_expert, layer_index);
    if (!selected) return 0;

    const uint64_t expert_offsets[] = {gate_offset, up_offset, down_offset};
    const uint64_t expert_bytes[] = {gate_expert_bytes, up_expert_bytes, down_expert_bytes};
    const bool streaming_exact = partial_i64 && g_ssd_streaming_mode;
    const bool allow_grouped = path == CORE_MOE_ALLOW_GROUPED;
    if (path == CORE_MOE_REQUIRE_GROUPED ||
        (allow_grouped && (!g_ssd_streaming_mode || ds4_gpu_streaming_prefill_full_layer_active()) &&
         ds4_gpu_core_moe_pair_batch_grouped_available(gate_type, up_type, down_type, n_expert, n_tokens) &&
         (!streaming_exact || ds4_gpu_core_moe_expert_ranges_registered(model_map, model_size, expert_offsets,
                                                                         expert_bytes, n_total_expert)))) {
        return ds4_gpu_core_moe_pair_batch_grouped_tensor(out,
                                                           mid,
                                                           model_map,
                                                           model_size,
                                                           gate_offset,
                                                           up_offset,
                                                           down_offset,
                                                           gate_type,
                                                           up_type,
                                                           down_type,
                                                           gate_expert_bytes,
                                                           gate_row_bytes,
                                                           up_expert_bytes,
                                                           up_row_bytes,
                                                           down_expert_bytes,
                                                           down_row_bytes,
                                                           expert_in_dim,
                                                           expert_mid_dim,
                                                           out_dim,
                                                           selected,
                                                           weights,
                                                           n_total_expert,
                                                           n_expert,
                                                           swiglu_clamp,
                                                           layer_index,
                                                           x,
                                                           n_tokens,
                                                           partial_i64, exact_row_bytes);
    }

    uint32_t first_expert = 0;
    uint32_t n_bind_expert = 0;
    ds4_gpu_tp_expert_range(n_total_expert, &first_expert, &n_bind_expert);
    if (g_ssd_streaming_mode && g_tp_split_world > 1) {
        first_expert = 0;
        n_bind_expert = n_total_expert;
    }
    const uint64_t gate_tensor_bytes = (uint64_t)n_bind_expert * gate_expert_bytes;
    const uint64_t up_tensor_bytes = (uint64_t)n_bind_expert * up_expert_bytes;
    const uint64_t down_tensor_bytes = (uint64_t)n_bind_expert * down_expert_bytes;

    @autoreleasepool {
        id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(x);
        id<MTLBuffer> midbuf = ds4_gpu_tensor_buffer(mid);
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out);
        id<MTLBuffer> selectedbuf = ds4_gpu_tensor_buffer(selected);
        id<MTLBuffer> weightsbuf = ds4_gpu_tensor_buffer(weights);
        const uint64_t x_values = (uint64_t)n_tokens * expert_in_dim;
        const uint64_t mid_values =
            (uint64_t)(n_tokens - 1u) * mid_token_stride + per_token_mid;
        const uint64_t selected_values = (uint64_t)n_tokens * n_expert;
        if (x_values > UINT64_MAX / sizeof(float) ||
            n_tokens > UINT64_MAX / out_row_bytes ||
            mid_values > UINT64_MAX / sizeof(float) ||
            selected_values > UINT64_MAX / sizeof(int32_t)) {
            fprintf(stderr, "ds4: Metal GLM routed batch MoE activation byte size overflow\n");
            return 0;
        }
        const uint64_t x_bytes = x_values * sizeof(float);
        const uint64_t mid_bytes = mid_values * sizeof(float);
        const uint64_t out_bytes = n_tokens * out_row_bytes;
        const uint64_t selected_bytes = selected_values * sizeof(int32_t);
        const uint64_t weights_bytes = selected_values * sizeof(float);
        if (!xbuf || !midbuf || !outbuf || !selectedbuf || !weightsbuf ||
            ds4_gpu_tensor_bytes(x) < x_bytes ||
            ds4_gpu_tensor_bytes(mid) < mid_bytes ||
            ds4_gpu_tensor_bytes(out) < out_bytes ||
            ds4_gpu_tensor_bytes(selected) < selected_bytes ||
            ds4_gpu_tensor_bytes(weights) < weights_bytes) {
            fprintf(stderr, "ds4: Metal GLM routed batch MoE received undersized activation buffers\n");
            return 0;
        }
        if (compact && (ds4_gpu_tensor_offset(out) & 7u)) return 0;

        uint64_t gate_inner = 0;
        uint64_t up_inner = 0;
        uint64_t down_inner = 0;
        id<MTLBuffer> gatebuf = nil;
        id<MTLBuffer> upbuf = nil;
        id<MTLBuffer> downbuf = nil;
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

        const BOOL gate_pair_q2 = gate_type == DS4_METAL_TENSOR_Q2_K;
        const BOOL gate_pair_q5 = gate_type == DS4_METAL_TENSOR_Q5_K;
        const BOOL gate_pair_q8 = gate_type == DS4_METAL_TENSOR_Q8_0;
        const BOOL down_scalar_q2 = down_type == DS4_METAL_TENSOR_Q2_K;
        const BOOL down_scalar_q4 = down_type == DS4_METAL_TENSOR_Q4_K;
        const BOOL down_simd_q4 = down_scalar_q4;
        const BOOL down_simd_q5 = down_type == DS4_METAL_TENSOR_Q5_K;
        const BOOL down_simd_q6 = down_type == DS4_METAL_TENSOR_Q6_K;
        const BOOL down_simd_q8 = down_type == DS4_METAL_TENSOR_Q8_0;
        const BOOL down_simd = down_simd_q4 || down_simd_q5 || down_simd_q6 || down_simd_q8;
        const BOOL stream_addr_q2 =
            gate_pair_q2 && down_scalar_q2 &&
            g_core_moe_q2_k_addr_pair_swiglu2_f32_pipeline != nil &&
            g_core_moe_q2_k_addr_down_f32_pipeline != nil;
        const BOOL stream_addr_q4 =
            !gate_pair_q2 && !gate_pair_q5 && down_scalar_q4 &&
            g_core_moe_q4_k_addr_pair_swiglu_f32_pipeline != nil &&
            g_core_moe_q4_k_addr_down_f32_pipeline != nil;
        const BOOL stream_addr_i64 = streaming_exact && !gate_pair_q2 &&
            getenv("DS4_METAL_DISABLE_EXACT_STREAMING_EXPERT_ADDR") == NULL &&
            getenv("DS4_METAL_DISABLE_STREAMING_EXPERT_ADDR_TABLE") == NULL &&
            ds4_gpu_core_moe_pair_addr_i64_pipeline(gate_type, true) != nil &&
            ds4_gpu_core_moe_pair_addr_i64_pipeline(down_type, false) != nil;
        BOOL use_stream_expert_addr_table =
            g_ssd_streaming_mode &&
            !ds4_gpu_streaming_prefill_full_layer_active() &&
            (partial_i64 ? stream_addr_i64
                         : n_tokens > 1 && (stream_addr_q2 || stream_addr_q4)) &&
            layer_index < DS4_METAL_STREAM_EXPERT_CACHE_MAX_LAYER &&
            n_total_expert <= DS4_METAL_STREAM_EXPERT_CACHE_MAX_EXPERT &&
            n_expert <= DS4_METAL_STREAM_EXPERT_CACHE_MAX_SELECTED &&
            ds4_gpu_stream_expert_cache_note_expert_size(gate_expert_bytes,
                                                         down_expert_bytes) &&
            ds4_gpu_stream_expert_cache_effective_cap(layer_index,
                                                      n_total_expert,
                                                      n_expert) != 0;
        bool resume_batch = false;
        if (use_stream_expert_addr_table) {
            if (streaming_exact && n_tokens == 1) ds4_gpu_stream_expert_cache_note_token(layer_index);
            resume_batch = g_batch_cb != nil;
            if (resume_batch ? (!ds4_gpu_end_commands() || g_batch_cb) : !ds4_gpu_wait_committed()) return 0;
            const ds4_gpu_stream_expert_batch_status status =
                ds4_gpu_stream_expert_cache_prepare_selected_batch(
                        model_map, model_size, layer_index, selected, n_tokens, n_total_expert, n_expert,
                        gate_offset, up_offset, down_offset, gate_expert_bytes, down_expert_bytes, partial_i64,
                        &stream_gate_addr_buf, &stream_up_addr_buf, &stream_down_addr_buf, stream_resources,
                        &stream_resource_count, &stream_unique, &stream_overflow_gate, &stream_overflow_up,
                        &stream_overflow_down);
            if (status == DS4_STREAM_EXPERT_BATCH_ERROR) return 0;
            use_stream_expert_addr_table = status == DS4_STREAM_EXPERT_BATCH_READY;
            if (use_stream_expert_addr_table && stream_unique == 0 && !partial_i64 && g_tp_split_world > 1) {
                if (resume_batch && !ds4_gpu_begin_commands()) {
                    ds4_gpu_stream_expert_cache_clear_layer(layer_index);
                    return 0;
                }
                return ds4_gpu_zero_or_copy_tensor_ordered(
                    out, NULL, (uint64_t)n_tokens * out_dim * sizeof(float), "glm_moe_batch_empty");
            }
        }
        const bool direct_sparse = streaming_exact && !use_stream_expert_addr_table &&
            !ds4_gpu_core_moe_expert_ranges_registered(model_map, model_size, expert_offsets, expert_bytes,
                                                        n_total_expert);
        if (resume_batch && !direct_sparse && !ds4_gpu_begin_commands()) return 0;
        const BOOL use_stream_grouped_addr_table =
            use_stream_expert_addr_table &&
            !partial_i64 &&
            allow_grouped &&
            getenv("DS4_METAL_GLM_DISABLE_STREAMING_GROUPED_ADDR_PREFILL") == NULL &&
            ds4_gpu_core_moe_pair_batch_grouped_available(gate_type,
                                                           up_type,
                                                           down_type,
                                                           n_expert,
                                                           n_tokens);
        const BOOL enable_q4_pair4 = true;
        const BOOL q4_scalar_pair = false;
        const BOOL q4_pair2 =
            !use_stream_expert_addr_table &&
            !gate_pair_q5 && !gate_pair_q8 && !q4_scalar_pair &&
            (force_scalar_q4_pair || !enable_q4_pair4);
        const BOOL down_slots =
            partial_i64 && down_type == DS4_METAL_TENSOR_Q6_K &&
            ds4_gpu_env_u64("DS4_METAL_MOE_DOWN_SLOTS", 1u, 0u, 1u) != 0;
        id<MTLComputePipelineState> pair_pipeline =
            use_stream_expert_addr_table && partial_i64 ?
             ds4_gpu_core_moe_pair_addr_i64_pipeline(gate_type, true) :
            use_stream_expert_addr_table ?
             (gate_pair_q2 ?
              ds4_gpu_hot_pipeline(g_core_moe_q2_k_addr_pair_swiglu2_f32_pipeline,
                                   "kernel_core_moe_q2_K_addr_pair_swiglu2_f32") :
              ds4_gpu_hot_pipeline(g_core_moe_q4_k_addr_pair_swiglu_f32_pipeline,
                                   "kernel_core_moe_q4_K_addr_pair_swiglu_f32")) :
            gate_pair_q2 ?
             ds4_gpu_hot_pipeline(g_core_moe_q2_k_pair_swiglu_f32_pipeline,
                                  "kernel_core_moe_q2_K_pair_swiglu_f32") :
            gate_pair_q5 ?
             ds4_gpu_hot_pipeline(g_core_moe_q5_k_pair_swiglu_f32_pipeline,
                                  "kernel_core_moe_q5_K_pair_swiglu_f32") :
            gate_pair_q8 ?
             ds4_gpu_hot_pipeline(g_core_moe_q8_0_pair_swiglu_f32_pipeline,
                                  "kernel_core_moe_q8_0_pair_swiglu_f32") :
            (q4_scalar_pair ?
             ds4_gpu_hot_pipeline(g_core_moe_q4_k_pair_swiglu_f32_pipeline,
                                  "kernel_core_moe_q4_K_pair_swiglu_f32") :
             q4_pair2 ?
              ds4_gpu_hot_pipeline(g_core_moe_q4_k_pair_swiglu2_f32_pipeline,
                                   "kernel_core_moe_q4_K_pair_swiglu2_f32") :
              ds4_gpu_hot_pipeline(g_core_moe_q4_k_pair_swiglu4_f32_pipeline,
                                   "kernel_core_moe_q4_K_pair_swiglu4_f32"));
        id<MTLComputePipelineState> down_pipeline =
            use_stream_expert_addr_table ?
             (down_scalar_q2 ?
              ds4_gpu_hot_pipeline(g_core_moe_q2_k_addr_down_f32_pipeline,
                                   "kernel_core_moe_q2_K_addr_down_f32") :
              ds4_gpu_hot_pipeline(g_core_moe_q4_k_addr_down_f32_pipeline,
                                   "kernel_core_moe_q4_K_addr_down_simd_f32")) :
            down_scalar_q2 ?
            ds4_gpu_hot_pipeline(g_core_moe_q2_k_down_f32_pipeline,
                                 "kernel_core_moe_q2_K_down_f32") :
            down_scalar_q4 ?
            ds4_gpu_hot_pipeline(g_core_moe_q4_k_down_f32_pipeline,
                                 "kernel_core_moe_q4_K_down_simd_f32") :
            down_simd_q5 ?
            ds4_gpu_hot_pipeline(g_core_moe_q5_k_down_f32_pipeline,
                                 "kernel_core_moe_q5_K_down_f32") :
            down_simd_q8 ?
            ds4_gpu_hot_pipeline(g_core_moe_q8_0_down_f32_pipeline,
                                 "kernel_core_moe_q8_0_down_f32") :
            ds4_gpu_hot_pipeline(g_core_moe_q6_k_down_f32_pipeline,
                                 "kernel_core_moe_q6_K_down_f32");
        if (partial_i64)
            down_pipeline = use_stream_expert_addr_table ?
                (down_slots ? ds4_gpu_hot_pipeline(g_core_moe_q6_k_addr_down_i64_slots_pipeline,
                                                   "kernel_core_moe_q6_K_addr_down_i64_slots") :
                              ds4_gpu_core_moe_pair_addr_i64_pipeline(down_type, false)) :
                down_slots ? ds4_gpu_hot_pipeline(g_core_moe_q6_k_down_i64_slots_pipeline,
                                                  "kernel_core_moe_q6_K_down_i64_slots") :
                down_scalar_q4 ?
                ds4_gpu_hot_pipeline(g_core_moe_q4_k_down_i64_pipeline, "kernel_core_moe_q4_K_down_simd_i64") :
                down_simd_q8 ?
                ds4_gpu_hot_pipeline(g_core_moe_q8_0_down_i64_pipeline, "kernel_core_moe_q8_0_down_i64") :
                ds4_gpu_hot_pipeline(g_core_moe_q6_k_down_i64_pipeline, "kernel_core_moe_q6_K_down_i64");
        if (!pair_pipeline || !down_pipeline) return 0;

        const BOOL q4_pair_major =
            !partial_i64 && !use_stream_expert_addr_table && !gate_pair_q2 && !gate_pair_q5 &&
            !q4_scalar_pair && !q4_pair2 && down_simd_q4 &&
            n_tokens >= 2u && n_tokens <= 8u &&
            getenv("DS4_METAL_DISABLE_GLM_MOE_PAIR_MAJOR") == NULL &&
            g_core_moe_q4_k_pair_swiglu4_pairmajor_f32_pipeline != nil &&
            g_core_moe_q4_k_down_simd_tokmajor_f32_pipeline != nil;
        if (q4_pair_major) {
            pair_pipeline = ds4_gpu_hot_pipeline(g_core_moe_q4_k_pair_swiglu4_pairmajor_f32_pipeline,
                                                 "kernel_core_moe_q4_K_pair_swiglu4_pairmajor_f32");
            down_pipeline = ds4_gpu_hot_pipeline(g_core_moe_q4_k_down_simd_tokmajor_f32_pipeline,
                                                 "kernel_core_moe_q4_K_down_simd_tokmajor_f32");
        }

        if (use_stream_grouped_addr_table) {
                return ds4_gpu_core_moe_pair_batch_grouped_addr_tensor(
                        out,
                        mid,
                        stream_gate_addr_buf,
                        stream_up_addr_buf,
                        stream_down_addr_buf,
                        stream_overflow_gate,
                        stream_overflow_up,
                        stream_overflow_down,
                        gate_type,
                        up_type,
                        down_type,
                        gate_expert_bytes,
                        gate_row_bytes,
                        up_expert_bytes,
                        up_row_bytes,
                        down_expert_bytes,
                        down_row_bytes,
                        expert_in_dim,
                        expert_mid_dim,
                        out_dim,
                        selected,
                        weights,
                        n_total_expert,
                        n_expert,
                        swiglu_clamp,
                        layer_index,
                        x,
                        n_tokens,
                        stream_resources,
                        stream_resource_count);
        }
        if (!use_stream_expert_addr_table && !direct_sparse) {
            gatebuf = ds4_gpu_wrap_model_range(model_map, model_size,
                                               gate_offset + (uint64_t)first_expert * gate_expert_bytes,
                                               gate_tensor_bytes,
                                               &gate_inner);
            upbuf = ds4_gpu_wrap_model_range(model_map, model_size,
                                             up_offset + (uint64_t)first_expert * up_expert_bytes,
                                             up_tensor_bytes,
                                             &up_inner);
            downbuf = ds4_gpu_wrap_model_range(model_map, model_size,
                                               down_offset + (uint64_t)first_expert * down_expert_bytes,
                                               down_tensor_bytes,
                                               &down_inner);
            if (!gatebuf || !upbuf || !downbuf) return 0;
        }

        ds4_gpu_core_moe_pair_args args = {
            .tp_rank = g_tp_split_rank,
            .tp_world = g_tp_split_world,
            .tp_expert_base = (int32_t)first_expert,
            .in_dim = expert_in_dim,
            .mid_dim = expert_mid_dim,
            .out_dim = out_dim,
            .n_total_expert = n_total_expert,
            .n_expert_used = n_expert,
            .n_tokens = n_tokens,
            .mid_token_stride = mid_token_stride,
            .down_type = down_type,
            .swiglu_clamp = swiglu_clamp,
            .gate_expert_bytes = gate_expert_bytes,
            .gate_row_bytes = gate_row_bytes,
            .up_expert_bytes = up_expert_bytes,
            .up_row_bytes = up_row_bytes,
            .down_expert_bytes = down_expert_bytes,
            .down_row_bytes = down_row_bytes,
            .exact_row_bytes = exact_row_bytes,
        };
        ds4_gpu_tp_own_fill(n_total_expert, &args.tp_own_first, &args.tp_own_count);
        const NSUInteger pair_x_groups =
            gate_pair_q2 ? (use_stream_expert_addr_table ?
                            (NSUInteger)((expert_mid_dim + 1u) / 2u) :
                            (NSUInteger)((expert_mid_dim + 7u) / 8u)) :
            gate_pair_q5 ? (NSUInteger)((expert_mid_dim + 7u) / 8u) :
            gate_pair_q8 ? (NSUInteger)((expert_mid_dim + 3u) / 4u) :
            use_stream_expert_addr_table && !partial_i64 ? (NSUInteger)((expert_mid_dim + 3u) / 4u) :
            q4_scalar_pair ? (NSUInteger)expert_mid_dim :
            q4_pair2 ? (NSUInteger)((expert_mid_dim + 1u) / 2u) :
            (NSUInteger)((expert_mid_dim + 7u) / 8u);
        const NSUInteger pair_threadgroup_bytes =
            q4_scalar_pair ? 512u * sizeof(float) : 0u;
        const NSUInteger pair_threads =
            q4_scalar_pair ? 256u : 64u;
        const NSUInteger down_x_groups =
            down_scalar_q2 ? (NSUInteger)((out_dim + 7u) / 8u) :
            down_simd_q4 ? (NSUInteger)((out_dim + 3u) / 4u) :
            down_simd_q5 ? (NSUInteger)((out_dim + 3u) / 4u) :
            down_simd_q6 ? (NSUInteger)((out_dim + 3u) / 4u) :
            down_simd_q8 ? (NSUInteger)((out_dim + 3u) / 4u) :
            (NSUInteger)out_dim;
        const NSUInteger down_threadgroup_bytes =
            down_simd ? 0u : 256u * sizeof(float);
        const NSUInteger down_threads =
            down_slots ? 64u * DS4_CORE_MOE_DOWN_SLOTS : down_simd ? 64u : 256u;
        if (direct_sparse)
            return ds4_gpu_core_moe_pair_stream_direct(model_map, model_size, expert_offsets, expert_bytes, args,
                        compact, resume_batch, pair_pipeline, pair_x_groups, pair_threads, pair_threadgroup_bytes,
                        down_pipeline, down_x_groups, down_threads, down_threadgroup_bytes, out, mid, selected,
                        weights, x);
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        const bool glm_moe_stage_profile = false;
        const char *glm_moe_stage_filter = NULL;
        const char *glm_pair_path = use_stream_expert_addr_table ?
                                    (gate_pair_q2 ? "q2_stream_addr_swiglu" :
                                                    "q4_stream_addr_swiglu") :
                                    gate_pair_q2 ? "q2_scalar_swiglu" :
                                    gate_pair_q5 ? "q5_pair_simd_swiglu" :
                                    gate_pair_q8 ? "q8_0_pair_simd_swiglu" :
                                    (q4_scalar_pair ? "q4_scalar_swiglu" :
                                    (q4_pair2 ? "q4_pair2_simd_swiglu" :
                                                "q4_pair4_simd_swiglu"));
        const char *glm_down_path =
            use_stream_expert_addr_table ?
            (down_scalar_q2 ? "q2_stream_addr_down" : "q4_stream_addr_down_simd") :
            down_scalar_q2 ? "q2_down_scalar" :
            down_scalar_q4 ? "q4_down_simd" :
            down_simd_q5 ? "q5_down_simd" :
            down_simd_q8 ? "q8_0_down_simd" : "q6_down_simd";
        double glm_moe_stage_t0 = 0.0;
        if (glm_moe_stage_profile) {
            if (ds4_gpu_end_commands() == 0 || ds4_gpu_begin_commands() == 0) {
                return 0;
            }
            cb = ds4_gpu_command_buffer(&owned);
            if (!cb) return 0;
            glm_moe_stage_t0 = ds4_gpu_now_ms();
        }
        int ok = 1;
#define DS4_METAL_PROFILE_GLM_MOE_BATCH_STAGE(name) do { \
            if (ok && glm_moe_stage_profile) { \
                if (ds4_gpu_end_commands() == 0) { \
                    ok = 0; \
                } else { \
                    const char *stage_name = (name); \
                    const double now_ms = ds4_gpu_now_ms(); \
                    const int print_stage = \
                        !glm_moe_stage_filter || !glm_moe_stage_filter[0] || \
                        strstr(stage_name, glm_moe_stage_filter) != NULL; \
                    if (print_stage) { \
                        fprintf(stderr, \
                                "ds4: Metal GLM routed MoE batch stage layer=%u tokens=%u experts=%u " \
                                "gate=%s down=%s pair=%s down_path=%s %s=%.3f ms\n", \
                                layer_index, n_tokens, n_expert, \
                                ds4_gpu_metal_tensor_type_name(gate_type), \
                                ds4_gpu_metal_tensor_type_name(down_type), \
                                glm_pair_path, glm_down_path, \
                                stage_name, now_ms - glm_moe_stage_t0); \
                    } \
                    glm_moe_stage_t0 = now_ms; \
                    if (ds4_gpu_begin_commands() == 0) { \
                        ok = 0; \
                    } else { \
                        cb = ds4_gpu_command_buffer(&owned); \
                        if (!cb) ok = 0; \
                    } \
                } \
            } \
        } while (0)

        const bool tail_here = tail && tail->want && partial_i64 && !use_stream_expert_addr_table && !q4_pair_major &&
                               g_tp_split_world < 2;
        const uint64_t q4_grouped_on = ds4_gpu_env_u64("DS4_CORE_MOE_Q4_GROUPED", 1u, 0u, 1u);
        const uint64_t q4_grouped_min = ds4_gpu_env_u64("DS4_CORE_MOE_Q4_GROUPED_MIN_TOKENS", 2u, 2u, 8u);
        const bool q4_grouped_base =
            !use_stream_expert_addr_table && !direct_sparse &&
            !g_batch_encoder_concurrent && !g_tape_rec &&
            n_tokens >= q4_grouped_min && n_tokens <= 8u &&
            (uint64_t)n_tokens * n_expert <= 256u && n_total_expert <= 1024u &&
            g_core_moe_few_group_pipeline != nil && q4_grouped_on != 0;
        const bool q4_pair_half_nb = (((expert_in_dim / 256u) & 3u) == 2u);
        const bool q4_pair_grouped =
            q4_grouped_base &&
            gate_type == DS4_METAL_TENSOR_Q4_K && up_type == DS4_METAL_TENSOR_Q4_K &&
            !q4_scalar_pair &&
            g_core_moe_q4_k_pair_swiglu1_grouped_f32_pipeline != nil;
        const NSUInteger pair_grp_x_groups = q4_pair_half_nb
            ? (NSUInteger)((expert_mid_dim + 3u) / 4u)
            : (NSUInteger)((expert_mid_dim + 1u) / 2u);
        const bool q4_down_grouped =
            q4_grouped_base && down_simd_q4 &&
            g_core_moe_q4_k_down_grouped_part_pipeline != nil &&
            (partial_i64 || g_core_moe_f32_slot_sum_pipeline != nil) &&
            ds4_gpu_env_u64("DS4_CORE_MOE_Q4_DOWN_GROUPED", 1u, 0u, 1u) != 0;
        const bool q6_down_grouped =
            partial_i64 && !use_stream_expert_addr_table && !direct_sparse && !q4_pair_major &&
            !g_batch_encoder_concurrent && !g_tape_rec &&
            down_simd_q6 &&
            n_tokens >= 3u && n_tokens <= 8u && n_expert <= 32u && n_total_expert <= 1024u &&
            g_core_moe_few_group_pipeline != nil &&
            g_core_moe_q6_k_down_grouped_part_pipeline != nil &&
            ds4_gpu_env_u64("DS4_CORE_MOE_Q6_DOWN_GROUPED", 1u, 0u, 1u) != 0;
        const bool any_down_grouped = q4_down_grouped || q6_down_grouped;
        const bool need_few_group = q4_pair_grouped || any_down_grouped;
        id<MTLComputePipelineState> tail_down = nil, tail_pair = nil;
        if (!any_down_grouped && tail_here && tail->want->out_f32 &&
            ds4_gpu_tensor_bytes(tail->want->out_f32) >= (uint64_t)n_tokens * out_dim * sizeof(float))
            tail_down = ds4_gpu_get_pipeline(down_type == DS4_METAL_TENSOR_Q4_K ? "kernel_core_moe_q4_K_down_simd_i64_f32" :
                                             down_type == DS4_METAL_TENSOR_Q8_0 ? "kernel_core_moe_q8_0_down_i64_f32" :
                                             down_slots ? "kernel_core_moe_q6_K_down_i64_slots_f32" :
                                                          "kernel_core_moe_q6_K_down_i64_f32");
        const ds4_gpu_moe_tail *tw = tail_here ? tail->want : NULL;
        if (!q4_pair_grouped && tw && tw->shared_mid && tw->shared_gate && tw->shared_up && tw->shared_n &&
            !gate_pair_q2 && !gate_pair_q5 && !gate_pair_q8 && !q4_scalar_pair && pair_threads == 64u &&
            !ds4_gpu_store_bf16_wanted() &&
            ds4_gpu_tensor_bytes(tw->shared_mid) >= (uint64_t)tw->shared_n * sizeof(float) &&
            ds4_gpu_tensor_bytes(tw->shared_gate) >= (uint64_t)tw->shared_n * sizeof(float) &&
            ds4_gpu_tensor_bytes(tw->shared_up) >= (uint64_t)tw->shared_n * sizeof(float))
            tail_pair = ds4_gpu_get_pipeline(q4_pair2 ? "kernel_core_moe_q4_K_pair_swiglu2_tail_f32"
                                                      : "kernel_core_moe_q4_K_pair_swiglu4_tail_f32");
        const struct { uint32_t shared_n, pair_groups; float limit, alpha; } tail_args = {
            tail_pair ? tw->shared_n : 0u, (uint32_t)pair_x_groups, 0.0f, 1.0f,
        };
        const NSUInteger tail_groups = tail_pair ? ((NSUInteger)tw->shared_n + 63u) / 64u : 0u;
        if (use_stream_expert_addr_table && stream_unique != 0 &&
            !ds4_gpu_stream_expert_cache_mark_entries_inflight(stream_resources,
                                                               stream_resource_count,
                                                               0)) {
            return 0;
        }

        id<MTLComputePipelineState> sum_pipe = nil;
        bool sum_f32 = false;
        if (need_few_group) {
            const NSUInteger grp_bytes = 32u + 256u * 24u;
            if (!ds4_gpu_ensure_scratch_buffer(&g_moe_few_group_buf, &g_moe_few_group_bytes, grp_bytes,
                                               "ds4_core_moe_few_group"))
                return 0;
            if (any_down_grouped) {
                const uint64_t part_bytes = (uint64_t)n_tokens * n_expert * out_dim * sizeof(float);
                if (!partial_i64) {
                    sum_pipe = g_core_moe_f32_slot_sum_pipeline;
                    sum_f32 = false;
                } else {
                    sum_pipe =
                        tail_here && tail->want->out_f32 &&
                        ds4_gpu_tensor_bytes(tail->want->out_f32) >= (uint64_t)n_tokens * out_dim * sizeof(float) &&
                        g_core_moe_exact_slot_sum_f32_pipeline != nil
                            ? g_core_moe_exact_slot_sum_f32_pipeline
                            : ds4_gpu_get_pipeline("kernel_core_moe_exact_slot_sum");
                    sum_f32 = sum_pipe == g_core_moe_exact_slot_sum_f32_pipeline;
                }
                if (!sum_pipe ||
                    !ds4_gpu_ensure_scratch_buffer(&g_moe_down_scratch_buffer, &g_moe_down_scratch_bytes,
                                                   (NSUInteger)part_bytes, "ds4_core_moe_few_part"))
                    return 0;
            }
            const struct {
                uint32_t n_tokens, n_expert_used, n_total_expert, pair_x_groups, down_x_groups;
                int32_t tp_rank, tp_world, tp_expert_base, tp_own_first, tp_own_count;
            } gargs = {
                n_tokens, n_expert, n_total_expert, (uint32_t)(q4_pair_grouped ? pair_grp_x_groups : pair_x_groups), (uint32_t)down_x_groups,
                args.tp_rank, args.tp_world, args.tp_expert_base, args.tp_own_first, args.tp_own_count,
            };
            id<MTLComputeCommandEncoder> genc = ds4_gpu_compute_encoder(cb);
            if (!genc) return 0;
            [genc setComputePipelineState:g_core_moe_few_group_pipeline];
            [genc setBytes:&gargs length:sizeof(gargs) atIndex:0];
            [genc setBuffer:selectedbuf offset:ds4_gpu_tensor_offset(selected) atIndex:1];
            [genc setBuffer:g_moe_few_group_buf offset:0 atIndex:2];
            [genc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            ds4_gpu_end_compute_encoder(cb, genc);
        }

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        if (!enc) return 0;
        if (q4_pair_grouped) {
            [enc setComputePipelineState:g_core_moe_q4_k_pair_swiglu1_grouped_f32_pipeline];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:gatebuf offset:(NSUInteger)gate_inner atIndex:1];
            [enc setBuffer:upbuf offset:(NSUInteger)up_inner atIndex:2];
            [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(x) atIndex:3];
            [enc setBuffer:g_moe_few_group_buf offset:0 atIndex:4];
            [enc setBuffer:weightsbuf offset:ds4_gpu_tensor_offset(weights) atIndex:5];
            [enc setBuffer:midbuf offset:ds4_gpu_tensor_offset(mid) atIndex:6];
            [enc dispatchThreadgroupsWithIndirectBuffer:g_moe_few_group_buf
                                   indirectBufferOffset:0
                                  threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else {
            [enc setComputePipelineState:tail_pair ? tail_pair : pair_pipeline];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:use_stream_expert_addr_table ? stream_gate_addr_buf : gatebuf
                    offset:use_stream_expert_addr_table ? 0u : (NSUInteger)gate_inner
                   atIndex:1];
            [enc setBuffer:use_stream_expert_addr_table ? stream_up_addr_buf : upbuf
                    offset:use_stream_expert_addr_table ? 0u : (NSUInteger)up_inner
                   atIndex:2];
            [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(x) atIndex:3];
            [enc setBuffer:selectedbuf offset:ds4_gpu_tensor_offset(selected) atIndex:4];
            [enc setBuffer:weightsbuf offset:ds4_gpu_tensor_offset(weights) atIndex:5];
            [enc setBuffer:midbuf offset:ds4_gpu_tensor_offset(mid) atIndex:6];
            if (tail_pair) {
                [enc setBuffer:ds4_gpu_tensor_buffer(tw->shared_gate) offset:ds4_gpu_tensor_offset(tw->shared_gate)
                       atIndex:7];
                [enc setBuffer:ds4_gpu_tensor_buffer(tw->shared_up) offset:ds4_gpu_tensor_offset(tw->shared_up) atIndex:8];
                [enc setBuffer:ds4_gpu_tensor_buffer(tw->shared_mid) offset:ds4_gpu_tensor_offset(tw->shared_mid)
                       atIndex:9];
                [enc setBytes:&tail_args length:sizeof(tail_args) atIndex:10];
            }
            if (use_stream_expert_addr_table) {
                for (uint32_t i = 0; i < stream_resource_count; i++) {
                    [enc useResource:stream_resources[i]->gate_buffer usage:MTLResourceUsageRead];
                    [enc useResource:stream_resources[i]->up_buffer usage:MTLResourceUsageRead];
                }
                if (stream_overflow_gate) [enc useResource:stream_overflow_gate usage:MTLResourceUsageRead];
                if (stream_overflow_up) [enc useResource:stream_overflow_up usage:MTLResourceUsageRead];
            }
            if (pair_threadgroup_bytes != 0u) {
                [enc setThreadgroupMemoryLength:pair_threadgroup_bytes atIndex:0];
            }
            if (q4_pair_major) {
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_tokens * (NSUInteger)n_expert,
                                                      pair_x_groups,
                                                      1)
                     threadsPerThreadgroup:MTLSizeMake(pair_threads, 1, 1)];
            } else {
                [enc dispatchThreadgroups:MTLSizeMake(pair_x_groups + tail_groups,
                                                      (NSUInteger)n_expert,
                                                      (NSUInteger)n_tokens)
                     threadsPerThreadgroup:MTLSizeMake(pair_threads, 1, 1)];
            }
        }
        ds4_gpu_end_compute_encoder(cb, enc);
        DS4_METAL_PROFILE_GLM_MOE_BATCH_STAGE("pair");

        bool f32_done = false;
        if (any_down_grouped) {
            enc = ds4_gpu_compute_encoder(cb);
            if (!enc) return 0;
            [enc setComputePipelineState:q4_down_grouped ? g_core_moe_q4_k_down_grouped_part_pipeline
                                                         : g_core_moe_q6_k_down_grouped_part_pipeline];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:downbuf offset:(NSUInteger)down_inner atIndex:1];
            [enc setBuffer:g_moe_few_group_buf offset:0 atIndex:2];
            [enc setBuffer:midbuf offset:ds4_gpu_tensor_offset(mid) atIndex:3];
            [enc setBuffer:g_moe_down_scratch_buffer offset:0 atIndex:4];
            [enc dispatchThreadgroupsWithIndirectBuffer:g_moe_few_group_buf
                                   indirectBufferOffset:16
                                  threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            ds4_gpu_end_compute_encoder(cb, enc);

            const ds4_gpu_moe_exact_slots_args sargs = {
                n_tokens, n_expert, out_dim, n_total_expert,
                args.tp_rank, args.tp_world, args.tp_own_first, args.tp_own_count, 0u, exact_row_bytes,
            };
            enc = ds4_gpu_compute_encoder(cb);
            if (!enc) return 0;
            [enc setComputePipelineState:sum_pipe];
            [enc setBytes:&sargs length:sizeof(sargs) atIndex:0];
            [enc setBuffer:g_moe_down_scratch_buffer offset:0 atIndex:1];
            [enc setBuffer:selectedbuf offset:ds4_gpu_tensor_offset(selected) atIndex:2];
            [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(out) atIndex:3];
            [enc setBuffer:g_moe_down_scratch_buffer offset:0 atIndex:4];
            if (sum_f32)
                [enc setBuffer:ds4_gpu_tensor_buffer(tail->want->out_f32)
                        offset:ds4_gpu_tensor_offset(tail->want->out_f32)
                       atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((out_dim + 255u) / 256u, n_tokens, 1)
                 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ds4_gpu_end_compute_encoder(cb, enc);
            f32_done = sum_f32;
        } else {
            enc = ds4_gpu_compute_encoder(cb);
            [enc setComputePipelineState:tail_down ? tail_down : down_pipeline];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:use_stream_expert_addr_table ? stream_down_addr_buf : downbuf
                    offset:use_stream_expert_addr_table ? 0u : (NSUInteger)down_inner
                   atIndex:1];
            [enc setBuffer:selectedbuf offset:ds4_gpu_tensor_offset(selected) atIndex:2];
            [enc setBuffer:midbuf offset:ds4_gpu_tensor_offset(mid) atIndex:3];
            [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(out) atIndex:4];
            if (tail_down)
                [enc setBuffer:ds4_gpu_tensor_buffer(tw->out_f32) offset:ds4_gpu_tensor_offset(tw->out_f32) atIndex:5];
            if (use_stream_expert_addr_table) {
                for (uint32_t i = 0; i < stream_resource_count; i++) {
                    [enc useResource:stream_resources[i]->down_buffer usage:MTLResourceUsageRead];
                }
                if (stream_overflow_down) [enc useResource:stream_overflow_down usage:MTLResourceUsageRead];
            }
            if (down_threadgroup_bytes != 0u) {
                [enc setThreadgroupMemoryLength:down_threadgroup_bytes atIndex:0];
            }
            if (q4_pair_major) {
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_tokens, down_x_groups, 1)
                     threadsPerThreadgroup:MTLSizeMake(down_threads, 1, 1)];
            } else {
                [enc dispatchThreadgroups:MTLSizeMake(down_x_groups,
                                                      (NSUInteger)n_tokens,
                                                      1)
                     threadsPerThreadgroup:MTLSizeMake(down_threads, 1, 1)];
            }
            ds4_gpu_end_compute_encoder(cb, enc);
            f32_done = tail_down != nil;
        }
        DS4_METAL_PROFILE_GLM_MOE_BATCH_STAGE("down");

        if (!ok) return 0;
        if (!ds4_gpu_finish_command_buffer(cb, owned, "GLM routed batch MoE")) return 0;
        if (tail) {
            tail->f32_done = f32_done;
            tail->swiglu_done = tail_pair != nil;
        }
#undef DS4_METAL_PROFILE_GLM_MOE_BATCH_STAGE
    }

    return 1;
}

int ds4_gpu_core_moe_pair_batch_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *mid,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                gate_offset,
        uint64_t                up_offset,
        uint64_t                down_offset,
        uint32_t                gate_type,
        uint32_t                up_type,
        uint32_t                down_type,
        uint64_t                gate_expert_bytes,
        uint64_t                gate_row_bytes,
        uint64_t                up_expert_bytes,
        uint64_t                up_row_bytes,
        uint64_t                down_expert_bytes,
        uint64_t                down_row_bytes,
        uint32_t                expert_in_dim,
        uint32_t                expert_mid_dim,
        uint32_t                out_dim,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *weights,
        uint32_t                n_total_expert,
        uint32_t                n_expert,
        float                   swiglu_clamp,
        uint32_t                layer_index,
        const ds4_gpu_tensor *x,
        uint32_t                n_tokens,
        uint32_t                mid_token_stride,
        bool                    force_resident,
        ds4_gpu_moe_sum_format  sum_format) {
    (void)force_resident;
    return ds4_gpu_core_moe_pair_batch_tensor_impl(out,
                                                    mid,
                                                    model_map,
                                                    model_size,
                                                    gate_offset,
                                                    up_offset,
                                                    down_offset,
                                                    gate_type,
                                                    up_type,
                                                    down_type,
                                                    gate_expert_bytes,
                                                    gate_row_bytes,
                                                    up_expert_bytes,
                                                    up_row_bytes,
                                                    down_expert_bytes,
                                                    down_row_bytes,
                                                    expert_in_dim,
                                                    expert_mid_dim,
                                                    out_dim,
                                                    selected,
                                                    weights,
                                                    n_total_expert,
                                                    n_expert,
                                                    swiglu_clamp,
                                                    layer_index,
                                                    x,
                                                    n_tokens,
                                                    mid_token_stride,
                                                    sum_format == DS4_GPU_MOE_SUM_F32 ? CORE_MOE_ALLOW_GROUPED
                                                                                    : CORE_MOE_PAIRS,
                                                    false,
                                                    sum_format,
                                                    NULL);
}

int ds4_gpu_core_moe_pair_batch_tiles_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *mid,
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
        uint64_t              up_row_bytes,
        uint64_t              down_expert_bytes,
        uint64_t              down_row_bytes,
        uint32_t              expert_in_dim,
        uint32_t              expert_mid_dim,
        uint32_t              out_dim,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *weights,
        uint32_t              n_total_expert,
        uint32_t              n_expert,
        float                 swiglu_clamp,
        uint32_t              layer_index,
        const ds4_gpu_tensor *x,
        uint32_t              n_tokens,
        uint32_t              mid_token_stride,
        bool                  require_grouped,
        ds4_gpu_moe_sum_format sum_format) {
    return ds4_gpu_core_moe_pair_batch_tensor_impl(out, mid, model_map, model_size, gate_offset, up_offset,
                                                    down_offset, gate_type, up_type, down_type, gate_expert_bytes,
                                                    gate_row_bytes, up_expert_bytes, up_row_bytes, down_expert_bytes,
                                                    down_row_bytes, expert_in_dim, expert_mid_dim, out_dim, selected,
                                                    weights, n_total_expert, n_expert, swiglu_clamp, layer_index, x,
                                                    n_tokens, mid_token_stride, require_grouped ? CORE_MOE_REQUIRE_GROUPED
                                                                                               : CORE_MOE_ALLOW_GROUPED,
                                                    false, sum_format, NULL);
}

int ds4_gpu_core_moe_pair_batch_decode_rows_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *mid,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                gate_offset,
        uint64_t                up_offset,
        uint64_t                down_offset,
        uint32_t                gate_type,
        uint32_t                up_type,
        uint32_t                down_type,
        uint64_t                gate_expert_bytes,
        uint64_t                gate_row_bytes,
        uint64_t                up_expert_bytes,
        uint64_t                up_row_bytes,
        uint64_t                down_expert_bytes,
        uint64_t                down_row_bytes,
        uint32_t                expert_in_dim,
        uint32_t                expert_mid_dim,
        uint32_t                out_dim,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *weights,
        uint32_t                n_total_expert,
        uint32_t                n_expert,
        float                   swiglu_clamp,
        uint32_t                layer_index,
        const ds4_gpu_tensor *x,
        uint32_t                n_tokens,
        uint32_t                mid_token_stride) {
    return ds4_gpu_core_moe_pair_batch_tensor_impl(out,
                                                    mid,
                                                    model_map,
                                                    model_size,
                                                    gate_offset,
                                                    up_offset,
                                                    down_offset,
                                                    gate_type,
                                                    up_type,
                                                    down_type,
                                                    gate_expert_bytes,
                                                    gate_row_bytes,
                                                    up_expert_bytes,
                                                    up_row_bytes,
                                                    down_expert_bytes,
                                                    down_row_bytes,
                                                    expert_in_dim,
                                                    expert_mid_dim,
                                                    out_dim,
                                                    selected,
                                                    weights,
                                                    n_total_expert,
                                                    n_expert,
                                                    swiglu_clamp,
                                                    layer_index,
                                                    x,
                                                    n_tokens,
                                                    mid_token_stride,
                                                    CORE_MOE_PAIRS,
                                                    true,
                                                    DS4_GPU_MOE_SUM_F32,
                                                    NULL);
}

int ds4_gpu_core_moe_pair_batch_direct_scalar_q4_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *mid,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                gate_offset,
        uint64_t                up_offset,
        uint64_t                down_offset,
        uint32_t                gate_type,
        uint32_t                up_type,
        uint32_t                down_type,
        uint64_t                gate_expert_bytes,
        uint64_t                gate_row_bytes,
        uint64_t                up_expert_bytes,
        uint64_t                up_row_bytes,
        uint64_t                down_expert_bytes,
        uint64_t                down_row_bytes,
        uint32_t                expert_in_dim,
        uint32_t                expert_mid_dim,
        uint32_t                out_dim,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *weights,
        uint32_t                n_total_expert,
        uint32_t                n_expert,
        float                   swiglu_clamp,
        uint32_t                layer_index,
        const ds4_gpu_tensor *x,
        uint32_t                n_tokens,
        uint32_t                mid_token_stride) {
    return ds4_gpu_core_moe_pair_batch_tensor_impl(out,
                                                    mid,
                                                    model_map,
                                                    model_size,
                                                    gate_offset,
                                                    up_offset,
                                                    down_offset,
                                                    gate_type,
                                                    up_type,
                                                    down_type,
                                                    gate_expert_bytes,
                                                    gate_row_bytes,
                                                    up_expert_bytes,
                                                    up_row_bytes,
                                                    down_expert_bytes,
                                                    down_row_bytes,
                                                    expert_in_dim,
                                                    expert_mid_dim,
                                                    out_dim,
                                                    selected,
                                                    weights,
                                                    n_total_expert,
                                                    n_expert,
                                                    swiglu_clamp,
                                                    layer_index,
                                                    x,
                                                    n_tokens,
                                                    mid_token_stride,
                                                    CORE_MOE_PAIRS,
                                                    false,
                                                    DS4_GPU_MOE_SUM_F32,
                                                    NULL);
}

int ds4_gpu_core_moe_pair_batch_tail_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *mid,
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
        uint64_t              up_row_bytes,
        uint64_t              down_expert_bytes,
        uint64_t              down_row_bytes,
        uint32_t              expert_in_dim,
        uint32_t              expert_mid_dim,
        uint32_t              out_dim,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *weights,
        uint32_t              n_total_expert,
        uint32_t              n_expert,
        float                 swiglu_clamp,
        uint32_t              layer_index,
        const ds4_gpu_tensor *x,
        uint32_t              n_tokens,
        uint32_t              mid_token_stride,
        ds4_gpu_moe_sum_format sum_format,
        const ds4_gpu_moe_tail *tail) {
    ds4_gpu_core_moe_tail_state state = { tail, false, false };
    if (!ds4_gpu_core_moe_pair_batch_tensor_impl(out, mid, model_map, model_size, gate_offset, up_offset, down_offset,
                                                 gate_type, up_type, down_type, gate_expert_bytes, gate_row_bytes,
                                                 up_expert_bytes, up_row_bytes, down_expert_bytes, down_row_bytes,
                                                 expert_in_dim, expert_mid_dim, out_dim, selected, weights,
                                                 n_total_expert, n_expert, swiglu_clamp, layer_index, x, n_tokens,
                                                 mid_token_stride, CORE_MOE_PAIRS, false, sum_format, &state))
        return 0;
    if (!tail) return 1;
    if (tail->out_f32 && !state.f32_done &&
        !(sum_format == DS4_GPU_MOE_SUM_COMPACT ?
              ds4_gpu_core_moe_exact_to_f32_compact_tensor(tail->out_f32, out, n_tokens, out_dim) :
              ds4_gpu_core_moe_exact_to_f32_tensor(tail->out_f32, out, n_tokens * out_dim)))
        return 0;
    if (tail->shared_mid && !state.swiglu_done &&
        !ds4_gpu_swiglu_tensor(tail->shared_mid, tail->shared_gate, tail->shared_up, tail->shared_n, 0.0f, 1.0f))
        return 0;
    return 1;
}

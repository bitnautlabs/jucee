static int ds4_gpu_encode_attn_out_low_q8_direct(
        id<MTLCommandBuffer>        cb,
        id<MTLComputePipelineState> pipeline,
        const ds4_gpu_mul_mv_id_args *args,
        id<MTLBuffer>               src0,
        NSUInteger                  src0_off,
        id<MTLBuffer>               src1,
        NSUInteger                  src1_off,
        id<MTLBuffer>               dst,
        NSUInteger                  dst_off,
        NSUInteger                  threadgroup_bytes,
        NSUInteger                  nsg,
        bool                        rows_per_group_is_nr0) {
    if (!cb || !pipeline || !args || !src0 || !src1 || !dst ||
        args->ne00 <= 0 || args->ne01 <= 0 || args->nei0 <= 0 || args->nei1 <= 0) {
        return 0;
    }

    const NSUInteger rows_per_group = rows_per_group_is_nr0 ?
        (NSUInteger)args->nr0 : (NSUInteger)args->nr0 * nsg;
    const NSUInteger row_groups = ((NSUInteger)args->ne01 + rows_per_group - 1u) / rows_per_group;
    const NSUInteger pairs = (NSUInteger)args->nei0 * (NSUInteger)args->nei1;

    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:pipeline];
    [enc setBytes:args length:sizeof(*args) atIndex:0];
    [enc setBuffer:src0 offset:src0_off atIndex:1];
    [enc setBuffer:src1 offset:src1_off atIndex:2];
    [enc setBuffer:dst  offset:dst_off  atIndex:3];
    if (threadgroup_bytes != 0) {
        [enc setThreadgroupMemoryLength:threadgroup_bytes atIndex:0];
    }
    [enc dispatchThreadgroups:MTLSizeMake(row_groups, 1, pairs)
         threadsPerThreadgroup:MTLSizeMake(32, nsg, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return 1;
}

static int ds4_gpu_use_mpp_attn_out_low_matmul(void) {
    return ds4_gpu_mpp_available();
}

static ds4_gpu_mul_mm_id_args ds4_gpu_attn_out_low_mm_args(uint64_t group_dim, uint64_t rank, uint32_t n_groups,
                                                           uint64_t row_a_bytes, uint32_t n_tokens) {
    return ds4_gpu_make_mul_mm_id_args((uint32_t)group_dim, (uint32_t)rank, n_groups, row_a_bytes,
                                       rank * row_a_bytes, n_groups, n_groups, n_tokens);
}

static int ds4_gpu_attention_output_q8_batch_impl(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *low,
        ds4_gpu_tensor       *group_tmp,
        ds4_gpu_tensor       *low_tmp,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                out_a_offset,
        uint64_t                out_b_offset,
        uint64_t                group_dim,
        uint64_t                rank,
        uint32_t                n_groups,
        uint64_t                out_dim,
        const ds4_gpu_tensor *heads,
        uint32_t                n_tokens,
        bool                    round_low_bf16,
        uint64_t                full_low_dim,
        uint64_t                low_offset) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !low || !group_tmp || !low_tmp || !heads || !model_map ||
        group_dim == 0 || rank == 0 || n_groups == 0 || out_dim == 0 || n_tokens == 0 ||
        group_dim > UINT32_MAX || rank > UINT32_MAX || out_dim > UINT32_MAX) {
        return 0;
    }

    @autoreleasepool {
        const uint64_t low_dim = (uint64_t)n_groups * rank;
        if (!full_low_dim) full_low_dim = low_dim;
        if ((group_dim % 32u) != 0 || (low_dim % 32u) != 0 || low_dim > UINT32_MAX ||
            full_low_dim > UINT32_MAX || (full_low_dim % 32u) || (low_offset % 32u) ||
            low_offset > full_low_dim || low_dim > full_low_dim - low_offset) {
            fprintf(stderr, "ds4: Metal attention output batch received invalid q8 dimensions\n");
            return 0;
        }
        const uint64_t row_a_bytes = (group_dim / 32u) * 34u;
        const uint64_t row_b_bytes = (full_low_dim / 32u) * 34u;
        const uint64_t out_a_bytes = (uint64_t)n_groups * rank * row_a_bytes;
        const uint64_t out_b_bytes = out_dim * row_b_bytes;
        if (out_a_offset > model_size || out_a_bytes > model_size - out_a_offset ||
            out_b_offset > model_size || out_b_bytes > model_size - out_b_offset) {
            fprintf(stderr, "ds4: Metal attention output batch weights are outside the mapped model\n");
            return 0;
        }

        const uint64_t heads_bytes = (uint64_t)n_tokens * n_groups * group_dim * sizeof(float);
        const uint64_t low_bytes = (uint64_t)n_tokens * low_dim * sizeof(float);
        const uint64_t out_bytes = (uint64_t)n_tokens * out_dim * sizeof(float);
        if (ds4_gpu_tensor_bytes(heads) < heads_bytes ||
            ds4_gpu_tensor_bytes(low) < low_bytes ||
            ds4_gpu_tensor_bytes(out) < out_bytes) {
            fprintf(stderr, "ds4: Metal attention output batch received undersized buffers\n");
            return 0;
        }
        (void)group_tmp;
        (void)low_tmp;

        const uint64_t attn_nax_min =
            ds4_core_mm_small_nax_enabled(n_tokens) ? ds4_core_nax_min_rows() : 32u;
        const bool use_direct_low =
            n_tokens < attn_nax_min && getenv("DS4_METAL_DISABLE_ATTN_OUT_LOW_DIRECT") == NULL;
        const uint64_t padded_n_tokens_u64 =
            ((uint64_t)n_tokens + DS4_METAL_ATTN_OUT_MPP_TILE_N - 1u) /
            DS4_METAL_ATTN_OUT_MPP_TILE_N * DS4_METAL_ATTN_OUT_MPP_TILE_N;
        const uint32_t padded_n_tokens =
            padded_n_tokens_u64 <= UINT32_MAX ? (uint32_t)padded_n_tokens_u64 : n_tokens;
        const bool use_mpp_padding =
            n_tokens >= 256u &&
            padded_n_tokens > n_tokens &&
            getenv("DS4_METAL_DISABLE_ATTN_OUT_Q8_MPP_PADDING") == NULL &&
            ds4_gpu_tensor_bytes(heads) >=
                (uint64_t)padded_n_tokens * n_groups * group_dim * sizeof(float) &&
            ds4_gpu_tensor_bytes(low) >=
                (uint64_t)padded_n_tokens * low_dim * sizeof(float);
        const bool use_mpp_unpadded =
            n_tokens >= attn_nax_min &&
            (n_tokens % DS4_METAL_ATTN_OUT_MPP_TILE_N) != 0 &&
            (group_dim % 32u) == 0 &&
            ds4_core_mm_small_nax_enabled(n_tokens);
        const bool use_mpp_low =
            n_tokens >= attn_nax_min &&
            ((n_tokens % DS4_METAL_ATTN_OUT_MPP_TILE_N) == 0 || use_mpp_padding || use_mpp_unpadded) &&
            (rank % 64u) == 0 &&
            ds4_gpu_use_mpp_attn_out_low_matmul();
        const NSUInteger ids_bytes = (NSUInteger)n_tokens * (NSUInteger)n_groups * sizeof(int32_t);
        id<MTLBuffer> group_ids_buffer = nil;
        if (!use_direct_low && !use_mpp_low) {
            if (getenv("DS4_METAL_DISABLE_ATTN_OUT_IDS_CACHE") != NULL) {
                group_ids_buffer =
                    ds4_gpu_new_transient_buffer(ids_bytes, "attention output group ids");
                if (!group_ids_buffer) {
                    return 0;
                }
            } else {
                if (!ds4_gpu_ensure_scratch_buffer(&g_attn_out_group_ids_buffer,
                                                     &g_attn_out_group_ids_bytes,
                                                     ids_bytes,
                                                     "ds4_attention_output_group_ids")) {
                    return 0;
                }
                group_ids_buffer = g_attn_out_group_ids_buffer;
            }
            int32_t *ids = (int32_t *)[group_ids_buffer contents];
            for (uint32_t t = 0; t < n_tokens; t++) {
                for (uint32_t group = 0; group < n_groups; group++) {
                    ids[(uint64_t)t * n_groups + group] = (int32_t)group;
                }
            }
        }

        uint64_t out_a_inner = 0;
        id<MTLBuffer> out_a_buf =
            ds4_gpu_wrap_model_range(model_map, model_size,
                                       out_a_offset, out_a_bytes,
                                       &out_a_inner);
        if (!out_a_buf) return 0;

        const bool had_batch = g_batch_cb != nil;
        if (!had_batch && ds4_gpu_begin_commands() == 0) return 0;

        bool ok = true;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb || owned) {
            ok = false;
        }
        const bool attn_out_profile =
            getenv("DS4_METAL_ATTN_OUT_STAGE_PROFILE") != NULL && g_batch_cb != nil;
        if (ok && attn_out_profile) {
            if (ds4_gpu_end_commands() == 0 || ds4_gpu_begin_commands() == 0) {
                ok = false;
            } else {
                cb = ds4_gpu_command_buffer(&owned);
                if (!cb || owned) ok = false;
            }
        }
        double attn_out_t0 = attn_out_profile ? ds4_gpu_now_ms() : 0.0;
#define DS4_METAL_PROFILE_ATTN_OUT_STAGE(name) do { \
            if (ok && attn_out_profile) { \
                if (ds4_gpu_end_commands() == 0) { \
                    ok = false; \
                } else { \
                    const double now_ms = ds4_gpu_now_ms(); \
                    fprintf(stderr, \
                            "ds4: Metal attention output stage tokens=%u %s=%.3f ms\n", \
                            n_tokens, (name), now_ms - attn_out_t0); \
                    attn_out_t0 = now_ms; \
                    if (ds4_gpu_begin_commands() == 0) { \
                        ok = false; \
                    } else { \
                        cb = ds4_gpu_command_buffer(&owned); \
                        if (!cb || owned) ok = false; \
                    } \
                } \
            } \
        } while (0)

        const bool fold_low = round_low_bf16 && ds4_gpu_core_bf16_store_fold();
        bool low_rounded = false;
        if (ok) {
            if (use_mpp_low) {
                ds4_gpu_mul_mm_id_args mm_args = ds4_gpu_attn_out_low_mm_args(
                    group_dim, rank, n_groups, row_a_bytes, use_mpp_padding ? padded_n_tokens : n_tokens);
                bool rbf16 = fold_low;
                ok = ((use_mpp_unpadded && !use_mpp_padding)
                      ? ds4_core_attn_out_low_encode(cb,
                                                     DS4_CORE_MM_Q8_0,
                                                     &mm_args,
                                                     out_a_buf,
                                                     (NSUInteger)out_a_inner,
                                                     ds4_gpu_tensor_buffer(heads),
                                                     ds4_gpu_tensor_offset(heads),
                                                     ds4_gpu_tensor_buffer(low),
                                                     ds4_gpu_tensor_offset(low),
                                                     &rbf16)
                      : ds4_gpu_encode_attn_out_low_mpp(cb,
                                                        DS4_CORE_MM_Q8_0,
                                                        &mm_args,
                                                        out_a_buf,
                                                        (NSUInteger)out_a_inner,
                                                        ds4_gpu_tensor_buffer(heads),
                                                        ds4_gpu_tensor_offset(heads),
                                                        ds4_gpu_tensor_buffer(low),
                                                        ds4_gpu_tensor_offset(low),
                                                        &rbf16)) != 0;
                low_rounded = ok && rbf16;
                if (!ok) {
                    ds4_gpu_warn_mpp_fallback();
                    mm_args = ds4_gpu_attn_out_low_mm_args(group_dim, rank, n_groups, row_a_bytes, n_tokens);
                    if (ds4_gpu_mul_mm_id_map0_name(n_groups) != NULL) {
                        if (getenv("DS4_METAL_DISABLE_ATTN_OUT_IDS_CACHE") != NULL) {
                            group_ids_buffer =
                                ds4_gpu_new_transient_buffer(ids_bytes, "attention output group ids");
                        } else if (ds4_gpu_ensure_scratch_buffer(&g_attn_out_group_ids_buffer,
                                                                   &g_attn_out_group_ids_bytes,
                                                                   ids_bytes,
                                                                   "ds4_attention_output_group_ids")) {
                            group_ids_buffer = g_attn_out_group_ids_buffer;
                        }
                        if (group_ids_buffer) {
                            int32_t *ids = (int32_t *)[group_ids_buffer contents];
                            for (uint32_t t = 0; t < n_tokens; t++) {
                                for (uint32_t group = 0; group < n_groups; group++) {
                                    ids[(uint64_t)t * n_groups + group] = (int32_t)group;
                                }
                            }
                            ds4_gpu_mul_mm_id_map_args map_args =
                                ds4_gpu_make_mul_mm_id_map_args((uint32_t)group_dim,
                                                                  n_groups,
                                                                  n_groups,
                                                                  n_groups,
                                                                  n_tokens);
                            id<MTLComputePipelineState> map_pipeline =
                                ds4_gpu_get_pipeline(ds4_gpu_mul_mm_id_map0_name(n_groups));
                            id<MTLComputePipelineState> fallback_pipeline =
                                ds4_gpu_get_mul_mm_id_pipeline("kernel_mul_mm_id_q8_0_f32", false);
                            ok = ds4_gpu_encode_mul_mm_id(cb,
                                                            map_pipeline,
                                                            fallback_pipeline,
                                                            &map_args,
                                                            &mm_args,
                                                            out_a_buf,
                                                            (NSUInteger)out_a_inner,
                                                            ds4_gpu_tensor_buffer(heads),
                                                            ds4_gpu_tensor_offset(heads),
                                                            ds4_gpu_tensor_buffer(low),
                                                            ds4_gpu_tensor_offset(low),
                                                            group_ids_buffer,
                                                            0) != 0;
                        }
                    }
                }
            } else if (n_tokens >= 32u && ds4_gpu_mul_mm_id_map0_name(n_groups) != NULL) {
                ds4_gpu_mul_mm_id_map_args map_args =
                    ds4_gpu_make_mul_mm_id_map_args((uint32_t)group_dim,
                                                      n_groups,
                                                      n_groups,
                                                      n_groups,
                                                      n_tokens);
                ds4_gpu_mul_mm_id_args mm_args =
                    ds4_gpu_make_mul_mm_id_args((uint32_t)group_dim,
                                                  (uint32_t)rank,
                                                  n_groups,
                                                  row_a_bytes,
                                                  (uint64_t)rank * row_a_bytes,
                                                  n_groups,
                                                  n_groups,
                                                  n_tokens);
                id<MTLComputePipelineState> map_pipeline =
                    ds4_gpu_get_pipeline(ds4_gpu_mul_mm_id_map0_name(n_groups));
                id<MTLComputePipelineState> mm_pipeline =
                    ds4_gpu_get_mul_mm_id_pipeline("kernel_mul_mm_id_q8_0_f32", false);
                ok = ds4_gpu_encode_mul_mm_id(cb,
                                                map_pipeline,
                                                mm_pipeline,
                                                &map_args,
                                                &mm_args,
                                                out_a_buf,
                                                (NSUInteger)out_a_inner,
                                                ds4_gpu_tensor_buffer(heads),
                                                ds4_gpu_tensor_offset(heads),
                                                ds4_gpu_tensor_buffer(low),
                                                ds4_gpu_tensor_offset(low),
                                                group_ids_buffer,
                                                0) != 0;
            } else if (g_draft_kernels && n_tokens >= 2u && n_tokens <= 8u &&
                       !round_low_bf16 && low_offset == 0 &&
                       (full_low_dim == 0 || full_low_dim == low_dim)) {
                ok = ds4_gpu_attention_output_low_q8_rows_tensor(
                         low, model_map, model_size, out_a_offset, group_dim, rank,
                         n_groups, heads, n_tokens) != 0;
            } else if (use_direct_low) {
                ds4_gpu_mul_mv_id_args args = {
                    .nei0 = (int32_t)n_groups,
                    .nei1 = (int32_t)n_tokens,
                    .nbi1 = 0,
                    .ne00 = (int32_t)group_dim,
                    .ne01 = (int32_t)rank,
                    .ne02 = (int32_t)n_groups,
                    .nb00 = 34,
                    .nb01 = row_a_bytes,
                    .nb02 = (uint64_t)rank * row_a_bytes,
                    .ne10 = (int32_t)group_dim,
                    .ne11 = (int32_t)n_groups,
                    .ne12 = (int32_t)n_tokens,
                    .ne13 = 1,
                    .nb10 = sizeof(float),
                    .nb11 = (uint64_t)group_dim * sizeof(float),
                    .nb12 = (uint64_t)n_groups * group_dim * sizeof(float),
                    .ne0 = (int32_t)rank,
                    .ne1 = (int32_t)n_groups,
                    .nb1 = (uint64_t)rank * sizeof(float),
                    .nr0 = 2,
                };
                id<MTLComputePipelineState> pipeline =
                    ds4_gpu_get_mul_mv_pipeline(fold_low ? "kernel_core_attn_out_low_q8_0_f32_rbf16"
                                                         : "kernel_core_attn_out_low_q8_0_f32", 4);
                ok = ds4_gpu_encode_attn_out_low_q8_direct(cb,
                                                             pipeline,
                                                             &args,
                                                             out_a_buf,
                                                             (NSUInteger)out_a_inner,
                                                             ds4_gpu_tensor_buffer(heads),
                                                             ds4_gpu_tensor_offset(heads),
                                                             ds4_gpu_tensor_buffer(low),
                                                             ds4_gpu_tensor_offset(low),
                                                             32u * 2u * sizeof(float),
                                                             4,
                                                             true) != 0;
                low_rounded = ok && fold_low;
            } else {
                ds4_gpu_mul_mv_id_args args = {
                    .nei0 = (int32_t)n_groups,
                    .nei1 = (int32_t)n_tokens,
                    .nbi1 = (uint64_t)n_groups * sizeof(int32_t),
                    .ne00 = (int32_t)group_dim,
                    .ne01 = (int32_t)rank,
                    .ne02 = (int32_t)n_groups,
                    .nb00 = 34,
                    .nb01 = row_a_bytes,
                    .nb02 = (uint64_t)rank * row_a_bytes,
                    .ne10 = (int32_t)group_dim,
                    .ne11 = (int32_t)n_groups,
                    .ne12 = (int32_t)n_tokens,
                    .ne13 = 1,
                    .nb10 = sizeof(float),
                    .nb11 = (uint64_t)group_dim * sizeof(float),
                    .nb12 = (uint64_t)n_groups * group_dim * sizeof(float),
                    .ne0 = (int32_t)rank,
                    .ne1 = (int32_t)n_groups,
                    .nb1 = (uint64_t)rank * sizeof(float),
                    .nr0 = 2,
                };
                id<MTLComputePipelineState> pipeline =
                    ds4_gpu_get_mul_mv_pipeline("kernel_mul_mv_id_q8_0_f32", 4);
                ok = ds4_gpu_encode_mul_mv_id(cb,
                                                pipeline,
                                                &args,
                                                out_a_buf,
                                                (NSUInteger)out_a_inner,
                                                ds4_gpu_tensor_buffer(heads),
                                                ds4_gpu_tensor_offset(heads),
                                                ds4_gpu_tensor_buffer(low),
                                                ds4_gpu_tensor_offset(low),
                                                group_ids_buffer,
                                                0,
                                                32u * 2u * sizeof(float),
                                                4,
                                                true) != 0;
            }
        }
        DS4_METAL_PROFILE_ATTN_OUT_STAGE("low_proj");

        if (ok && round_low_bf16 && !low_rounded)
            ok = ds4_gpu_core_quantize(low, (uint32_t)low_dim, n_tokens, DS4_GPU_ACT_BF16);
        if (ok && full_low_dim != low_dim) {
            const uint32_t matrix_rows = ds4_gpu_mpp_available() ? n_tokens / 32u * 32u : 0;
            if (matrix_rows) {
                ok = ds4_gpu_matmul_q8_0_kslice_rows_impl(out, model_map, model_size,
                    out_b_offset, full_low_dim, out_dim, low_offset, low_dim,
                    low, matrix_rows, low_dim, 0) != 0;
            }
            for (uint32_t t = matrix_rows; ok && t < n_tokens; t++) {
                ds4_gpu_tensor *row = ds4_gpu_tensor_view(out,
                    (uint64_t)t * out_dim * sizeof(float), out_dim * sizeof(float));
                ok = row && ds4_gpu_matmul_q8_0_kslice_tensor(row, model_map, model_size,
                    out_b_offset, full_low_dim, low_offset, low_dim, out_dim,
                    low, (uint64_t)t * low_dim);
                ds4_gpu_tensor_free(row);
            }
        } else if (ok) {
            ok = ds4_gpu_matmul_q8_0_tensor(out, model_map, model_size,
                                              out_b_offset,
                                              low_dim, out_dim, low, n_tokens) != 0;
        }
        DS4_METAL_PROFILE_ATTN_OUT_STAGE("out_proj");

        if (!had_batch) {
            ok = ds4_gpu_end_commands() != 0 && ok;
        }
#undef DS4_METAL_PROFILE_ATTN_OUT_STAGE
        return ok ? 1 : 0;
    }
}

static int ds4_gpu_tp_flag_fold_take(const ds4_gpu_tensor *out, uint64_t out_bytes,
                                     uint32_t *slot_out, uint32_t *value_out) {
    if (!g_tp_fold_req_active || !out) return 0;
    const uint32_t slot = g_tp_fold_req_layer * DS4_GPU_TP_GATES_PER_LAYER + g_tp_fold_req_gate;
    const uint64_t slot_offset = g_tp_slab_buffer_off + g_tp_out_off + tp_gpu_slot_offset(slot, false);
    static int debug_left = -1;
    if (debug_left < 0) debug_left = getenv("DS4_TP_FOLD_DEBUG") ? 8 : 0;
    if (debug_left > 0) {
        debug_left--;
        fprintf(stderr, "ds4: fold take slot %u ok=%d buf_eq=%d off=%llu want=%llu bytes=%llu vec=%llu\n",
                slot, (int)ds4_gpu_tp_flag_fold_ok(slot, out_bytes),
                (int)(ds4_gpu_tensor_buffer(out) == g_tp_slab_buffer),
                (unsigned long long)ds4_gpu_tensor_offset(out),
                (unsigned long long)slot_offset,
                (unsigned long long)out_bytes, (unsigned long long)tp_gpu_row_bytes(slot));
    }
    if (!ds4_gpu_tp_flag_fold_ok(slot, out_bytes) ||
        ds4_gpu_tensor_buffer(out) != g_tp_slab_buffer ||
        ds4_gpu_tensor_offset(out) != slot_offset ||
        !ds4_gpu_tp_fold_ctl_ready()) {
        return 0;
    }
    g_tp_fold_req_active = 0;
    *slot_out = slot;
    *value_out = (uint32_t)(g_tp_seq + 1u);
    return 1;
}

static int16_t ds4_gpu_q8_0_mv_nsg_for_k(int16_t nsg, uint64_t in_dim);
static int16_t ds4_gpu_q8_0_mv_nsg_for_shape(int16_t nsg, uint64_t in_dim, uint64_t out_dim);
static bool ds4_gpu_q8_rows_wins_at(uint64_t n_rows, uint64_t in_dim, uint64_t out_dim);
static const char *const ds4_gpu_q6_tok_fn[17] = { NULL, NULL,
    "kernel_mul_mv_q6_K_dense_tok2_f32", "kernel_mul_mv_q6_K_dense_tok3_f32",
    "kernel_mul_mv_q6_K_dense_tok4_f32", "kernel_mul_mv_q6_K_dense_tok5_f32",
    "kernel_mul_mv_q6_K_dense_tok6_f32", "kernel_mul_mv_q6_K_dense_tok7_f32",
    "kernel_mul_mv_q6_K_dense_tok8_f32", "kernel_mul_mv_q6_K_dense_tok9_f32",
    "kernel_mul_mv_q6_K_dense_tok10_f32", "kernel_mul_mv_q6_K_dense_tok11_f32",
    "kernel_mul_mv_q6_K_dense_tok12_f32", "kernel_mul_mv_q6_K_dense_tok13_f32",
    "kernel_mul_mv_q6_K_dense_tok14_f32", "kernel_mul_mv_q6_K_dense_tok15_f32",
    "kernel_mul_mv_q6_K_dense_tok16_f32" };
static const char *const ds4_gpu_q4_tok_fn[9] = { NULL,
    "kernel_mul_mv_q4_K_dense_tok1_f32", "kernel_mul_mv_q4_K_dense_tok2_f32",
    "kernel_mul_mv_q4_K_dense_tok3_f32", "kernel_mul_mv_q4_K_dense_tok4_f32",
    "kernel_mul_mv_q4_K_dense_tok5_f32", "kernel_mul_mv_q4_K_dense_tok6_f32",
    "kernel_mul_mv_q4_K_dense_tok7_f32", "kernel_mul_mv_q4_K_dense_tok8_f32" };

static inline uint32_t ds4_gpu_tok8_chunk(uint32_t rem) {
    if (rem <= 8u) return rem;
    if (rem <= 16u) return (rem + 1u) / 2u;
    return 8u;
}

static bool ds4_gpu_q6_tok8_enabled(void) {
    return ds4_gpu_env_bool("DS4_CORE_Q6K_OPT") != 0 &&
           getenv("DS4_METAL_DISABLE_Q6_TOK8") == NULL;
}

static bool ds4_gpu_q6_tok16_enabled(void) {
    return ds4_gpu_q6_tok8_enabled() &&
           ds4_gpu_env_bool("DS4_METAL_ENABLE_Q6_TOK16") > 0 &&
           getenv("DS4_METAL_DISABLE_Q6_TOK16") == NULL;
}

static inline int16_t ds4_gpu_q6_tok_nsg(uint32_t t, int16_t base_nsg) {
    return (t >= 7u && t <= 9u) ? 8 : base_nsg;
}

static inline int32_t ds4_gpu_q6_tok_nr0(uint32_t t) {
    (void)t;
    return 2;
}

static inline NSUInteger ds4_gpu_q6_tok_smem(uint32_t t) {
    if (t >= 7u && t <= 9u) {
        const NSUInteger ys_t = t < 8u ? (NSUInteger)t : 8u;
        return ys_t * 512u * sizeof(float);
    }
    return 32u;
}

static bool ds4_gpu_q4_mv_join_enabled(void) {
    const char *env = getenv("DS4_METAL_Q4_MV_JOIN");
    return !env || !env[0] || strcmp(env, "0") != 0;
}

static const char *const ds4_gpu_q4_join_fn[9] = { NULL,
    "kernel_core_mv_join4_q4_K_tok1",
    "kernel_core_mv_join4_q4_K_tok2",
    "kernel_core_mv_join4_q4_K_tok3",
    "kernel_core_mv_join4_q4_K_tok4",
    "kernel_core_mv_join4_q4_K_tok5",
    "kernel_core_mv_join4_q4_K_tok6",
    "kernel_core_mv_join4_q4_K_tok7",
    "kernel_core_mv_join4_q4_K_tok8" };

static inline void ds4_gpu_q4_tok_tile_step(uint64_t rem, uint32_t *tile_out, uint32_t *tiles_out) {
    const uint32_t max_tile = (uint32_t)ds4_gpu_env_u64("DS4_METAL_Q4_MV_TOK_MAX", 8u, 1u, 8u);
    if (max_tile >= 4u) {
        if (rem <= max_tile) { *tile_out = (uint32_t)rem; *tiles_out = 1u; return; }
        if (rem <= 2u * max_tile) {
            const uint32_t half = (uint32_t)((rem + 1u) / 2u);
            if (rem == 2u * half) { *tile_out = half; *tiles_out = 2u; return; }
            *tile_out = half; *tiles_out = 1u; return;
        }
        *tile_out = max_tile;
        *tiles_out = (uint32_t)(rem / max_tile);
        return;
    }
    if (max_tile >= 3u && rem % 3u == 0u) { *tile_out = 3u; *tiles_out = (uint32_t)(rem / 3u); }
    else if (max_tile >= 2u && rem % 2u == 0u) { *tile_out = 2u; *tiles_out = (uint32_t)(rem / 2u); }
    else if (max_tile >= 3u && rem >= 3u) { *tile_out = 3u; *tiles_out = (uint32_t)(rem / 3u); }
    else if (max_tile >= 2u && rem >= 2u) { *tile_out = 2u; *tiles_out = (uint32_t)(rem / 2u); }
    else { *tile_out = 1u; *tiles_out = 1u; }
}

static bool ds4_gpu_q4_mv_tok_enabled(void) {
    const char *v = getenv("DS4_METAL_Q4_MV_TOK");
    return !v || strcmp(v, "0") != 0;
}

static bool ds4_gpu_q8_0_pair_rows_other_kernel(uint32_t n_tok, uint64_t in_dim, uint64_t out0_dim, uint64_t out1_dim) {
    return g_rows_r8 || g_rows_r8_min_out != 0u || getenv("DS4_METAL_DISABLE_Q8_MV_TOK") != NULL ||
           ds4_gpu_q8_rows_wins_at(n_tok, in_dim, out0_dim) || ds4_gpu_q8_rows_wins_at(n_tok, in_dim, out1_dim);
}

static int ds4_gpu_matmul_q8_0_concat_rows(
        ds4_gpu_tensor *out0, ds4_gpu_tensor *out1, const void *model_map, uint64_t model_size,
        uint64_t weight0_offset, uint64_t weight1_offset, uint64_t in_dim, uint64_t out0_dim, uint64_t out1_dim,
        const ds4_gpu_tensor *x, uint32_t n_tok, bool rbf16) {
    if (!out0 || !out1 || !model_map || !x || out0_dim == 0 || out1_dim == 0 || (in_dim & 31u) != 0 ||
        in_dim > UINT32_MAX || out0_dim > 65536u || out1_dim > 65536u) return 0;
    if (rbf16 && ds4_gpu_q8_0_pair_rows_other_kernel(n_tok, in_dim, out0_dim, out1_dim)) return 0;
    @autoreleasepool {
        id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(x);
        id<MTLBuffer> out0buf = ds4_gpu_tensor_buffer(out0);
        id<MTLBuffer> out1buf = ds4_gpu_tensor_buffer(out1);
        if (!xbuf || !out0buf || !out1buf || ds4_gpu_tensor_bytes(x) < (uint64_t)n_tok * in_dim * sizeof(float) ||
            ds4_gpu_tensor_bytes(out0) < (uint64_t)n_tok * out0_dim * sizeof(float) ||
            ds4_gpu_tensor_bytes(out1) < (uint64_t)n_tok * out1_dim * sizeof(float)) {
            fprintf(stderr, "ds4: Metal paired Q8_0 rows matvec received undersized activation buffers\n");
            return 0;
        }
        const uint64_t row_bytes = (in_dim / 32u) * 34u;
        const uint64_t weight0_bytes = out0_dim * row_bytes, weight1_bytes = out1_dim * row_bytes;
        if (weight0_offset > model_size || weight0_bytes > model_size - weight0_offset ||
            weight1_offset > model_size || weight1_bytes > model_size - weight1_offset) {
            fprintf(stderr, "ds4: Metal paired Q8_0 rows matvec range is outside the mapped model\n");
            return 0;
        }
        uint64_t inner0 = 0, inner1 = 0;
        id<MTLBuffer> weight0buf = ds4_gpu_wrap_model_range(model_map, model_size, weight0_offset, weight0_bytes, &inner0);
        id<MTLBuffer> weight1buf = ds4_gpu_wrap_model_range(model_map, model_size, weight1_offset, weight1_bytes, &inner1);
        if (!weight0buf || !weight1buf) return 0;
        ds4_gpu_mv_dispatch d = ds4_gpu_make_q8_0_mv_dispatch();
        d.nsg = ds4_gpu_q8_0_mv_nsg_for_k(d.nsg, in_dim);
        ds4_gpu_q8_0_matvec_args args0 = ds4_gpu_make_q8_0_mv_args(in_dim, out0_dim);
        ds4_gpu_q8_0_matvec_args args1 = ds4_gpu_make_q8_0_mv_args(in_dim, out1_dim);
        args0.nb01 = args1.nb01 = row_bytes;
        args0.nr0 = args1.nr0 = d.nr0;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        const NSUInteger groups = ((NSUInteger)out0_dim + (NSUInteger)d.nr0 - 1u) / (NSUInteger)d.nr0 +
                                  ((NSUInteger)out1_dim + (NSUInteger)d.nr0 - 1u) / (NSUInteger)d.nr0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        for (uint32_t done = 0u; done < n_tok; ) {
            const uint32_t chunk = ds4_gpu_tok8_chunk(n_tok - done);
            char fn[48];
            snprintf(fn, sizeof(fn), "kernel_core_q8_concat_tok%u%s", chunk, rbf16 ? "_rbf16" : "");
            id<MTLComputePipelineState> pipeline = ds4_gpu_get_mul_mv_pipeline(fn, d.nsg);
            if (!pipeline) {
                ds4_gpu_end_compute_encoder(cb, enc);
                return 0;
            }
            [enc setComputePipelineState:pipeline];
            [enc setBytes:&args0 length:sizeof(args0) atIndex:0];
            [enc setBytes:&args1 length:sizeof(args1) atIndex:1];
            [enc setBuffer:weight0buf offset:(NSUInteger)inner0 atIndex:2];
            [enc setBuffer:weight1buf offset:(NSUInteger)inner1 atIndex:3];
            [enc setBuffer:xbuf
                    offset:ds4_gpu_tensor_offset(x) + (NSUInteger)((uint64_t)done * in_dim * sizeof(float))
                   atIndex:4];
            [enc setBuffer:out0buf
                    offset:ds4_gpu_tensor_offset(out0) + (NSUInteger)((uint64_t)done * out0_dim * sizeof(float))
                   atIndex:5];
            [enc setBuffer:out1buf
                    offset:ds4_gpu_tensor_offset(out1) + (NSUInteger)((uint64_t)done * out1_dim * sizeof(float))
                   atIndex:6];
            [enc setThreadgroupMemoryLength:32u * (NSUInteger)d.nr0 * chunk * sizeof(float) atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)d.nsg, 1)];
            done += chunk;
        }
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "paired Q8_0 rows matvec");
    }
}

static int ds4_gpu_matmul_q8_0_pair_impl(
        ds4_gpu_tensor       *out0,
        ds4_gpu_tensor       *out1,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight0_offset,
        uint64_t                weight1_offset,
        uint64_t                in_dim,
        uint64_t                out0_dim,
        uint64_t                out1_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok, bool concat, bool rbf16) {
    if (concat && rbf16) return 0;
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if ((concat || rbf16) && n_tok >= 2u && n_tok <= 16u)
        return ds4_gpu_matmul_q8_0_concat_rows(out0, out1, model_map, model_size, weight0_offset, weight1_offset,
                                               in_dim, out0_dim, out1_dim, x, (uint32_t)n_tok, rbf16);
    if (concat && (!in_dim || ((out0_dim | out1_dim) & 1u))) return 0;
    if (!out0 || !out1 || !model_map || !x || n_tok != 1 ||
        out0_dim == 0 || out1_dim == 0 || (in_dim & 31u) != 0 ||
        in_dim > UINT32_MAX || out0_dim > UINT32_MAX || out1_dim > UINT32_MAX) {
        return 0;
    }

    @autoreleasepool {
        id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(x);
        id<MTLBuffer> out0buf = ds4_gpu_tensor_buffer(out0);
        id<MTLBuffer> out1buf = ds4_gpu_tensor_buffer(out1);
        const uint64_t x_bytes = in_dim * sizeof(float);
        const uint64_t out0_bytes = out0_dim * sizeof(float);
        const uint64_t out1_bytes = out1_dim * sizeof(float);
        if (!xbuf || !out0buf || !out1buf ||
            ds4_gpu_tensor_bytes(x) < x_bytes ||
            ds4_gpu_tensor_bytes(out0) < out0_bytes ||
            ds4_gpu_tensor_bytes(out1) < out1_bytes) {
            fprintf(stderr, "ds4: Metal paired Q8_0 matvec received undersized activation buffers\n");
            return 0;
        }

        const uint64_t row_bytes = (in_dim / 32u) * 34u;
        const uint64_t weight0_bytes = out0_dim * row_bytes;
        const uint64_t weight1_bytes = out1_dim * row_bytes;
        if (weight0_offset > model_size || weight0_bytes > model_size - weight0_offset ||
            weight1_offset > model_size || weight1_bytes > model_size - weight1_offset) {
            fprintf(stderr, "ds4: Metal paired Q8_0 matvec range is outside the mapped model\n");
            return 0;
        }

        uint64_t inner0 = 0;
        uint64_t inner1 = 0;
        id<MTLBuffer> weight0buf =
            ds4_gpu_wrap_model_range(model_map, model_size,
                                     weight0_offset, weight0_bytes, &inner0);
        id<MTLBuffer> weight1buf =
            ds4_gpu_wrap_model_range(model_map, model_size,
                                     weight1_offset, weight1_bytes, &inner1);
        if (!weight0buf || !weight1buf) return 0;

        ds4_gpu_mv_dispatch dispatch0 = ds4_gpu_make_q8_0_mv_dispatch();
        ds4_gpu_mv_dispatch dispatch1 = ds4_gpu_make_q8_0_mv_dispatch();
        dispatch0.nsg = ds4_gpu_q8_0_mv_nsg_for_shape(dispatch0.nsg, in_dim, out0_dim);
        dispatch1.nsg = ds4_gpu_q8_0_mv_nsg_for_shape(dispatch1.nsg, in_dim, out1_dim);
        if (dispatch0.nsg != dispatch1.nsg) return 0;

        ds4_gpu_q8_0_matvec_args args0 = ds4_gpu_make_q8_0_mv_args(in_dim, out0_dim);
        ds4_gpu_q8_0_matvec_args args1 = ds4_gpu_make_q8_0_mv_args(in_dim, out1_dim);
        args0.nr0 = dispatch0.nr0;
        args1.nr0 = dispatch1.nr0;
        id<MTLComputePipelineState> pipeline =
            ds4_gpu_get_mul_mv_pipeline(concat ? "kernel_core_q8_concat" :
                                        rbf16 ? "kernel_mul_mv_q8_0_f32_pair_rbf16" : "kernel_mul_mv_q8_0_f32_pair",
                                        dispatch0.nsg);
        if (!pipeline) return 0;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args0 length:sizeof(args0) atIndex:0];
        [enc setBytes:&args1 length:sizeof(args1) atIndex:1];
        [enc setBuffer:weight0buf offset:(NSUInteger)inner0 atIndex:2];
        [enc setBuffer:weight1buf offset:(NSUInteger)inner1 atIndex:3];
        [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(x) atIndex:4];
        [enc setBuffer:out0buf offset:ds4_gpu_tensor_offset(out0) atIndex:5];
        [enc setBuffer:out1buf offset:ds4_gpu_tensor_offset(out1) atIndex:6];
        [enc setThreadgroupMemoryLength:2u * dispatch0.smem atIndex:0];
        const uint64_t max_out_dim = concat ? out0_dim + out1_dim : (out0_dim > out1_dim ? out0_dim : out1_dim);
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)max_out_dim +
                                               (NSUInteger)dispatch0.nr0 - 1u) /
                                              (NSUInteger)dispatch0.nr0,
                                              1,
                                              1)
             threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)dispatch0.nsg, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(cb, owned, "paired Q8_0 matvec")) return 0;
    }

    return 1;
}

int ds4_gpu_matmul_q8_0_pair_tensor(
        ds4_gpu_tensor       *out0,
        ds4_gpu_tensor       *out1,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight0_offset,
        uint64_t                weight1_offset,
        uint64_t                in_dim,
        uint64_t                out0_dim,
        uint64_t                out1_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok) {
    return ds4_gpu_matmul_q8_0_pair_impl(out0, out1, model_map, model_size, weight0_offset, weight1_offset, in_dim, out0_dim, out1_dim, x, n_tok, false, false);
}

int ds4_gpu_matmul_q8_0_pair_rbf16_tensor(
        ds4_gpu_tensor       *out0,
        ds4_gpu_tensor       *out1,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight0_offset,
        uint64_t              weight1_offset,
        uint64_t              in_dim,
        uint64_t              out0_dim,
        uint64_t              out1_dim,
        const ds4_gpu_tensor *x,
        uint64_t              n_tok) {
    return ds4_gpu_matmul_q8_0_pair_impl(out0, out1, model_map, model_size, weight0_offset, weight1_offset,
                                         in_dim, out0_dim, out1_dim, x, n_tok, false, true);
}

int ds4_gpu_matmul_q8_0_pair_rows_tensor(
        ds4_gpu_tensor       *out0,
        ds4_gpu_tensor       *out1,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight0_offset,
        uint64_t              weight1_offset,
        uint64_t              in_dim,
        uint64_t              out0_dim,
        uint64_t              out1_dim,
        const ds4_gpu_tensor *x,
        uint32_t              n_rows) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (n_rows < 2u || n_rows > 16u || ds4_gpu_store_bf16_wanted() ||
        ds4_gpu_q8_0_pair_rows_other_kernel(n_rows, in_dim, out0_dim, out1_dim)) return 0;
    return ds4_gpu_matmul_q8_0_concat_rows(out0, out1, model_map, model_size, weight0_offset, weight1_offset,
                                           in_dim, out0_dim, out1_dim, x, n_rows, false);
}

static int ds4_gpu_shared_gate_up_swiglu_q8_0_impl(
        ds4_gpu_tensor       *gate,
        ds4_gpu_tensor       *up,
        ds4_gpu_tensor       *mid,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                gate_offset,
        uint64_t                up_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        float                   clamp,
        int                     store_gate_up,
        int                     rbf16,
        uint32_t                n_rows) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (rbf16 && store_gate_up) return 0;
    if (!mid || !x || !model_map ||
        (store_gate_up && (!gate || !up)) ||
        (in_dim & 31u) != 0 ||
        in_dim > UINT32_MAX || out_dim > UINT32_MAX ||
        !isfinite(clamp) || clamp < 0.0f ||
        n_rows == 0 || (n_rows > 1u && !store_gate_up)) {
        return 0;
    }

    @autoreleasepool {
        id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(x);
        id<MTLBuffer> midbuf = ds4_gpu_tensor_buffer(mid);
        id<MTLBuffer> gatebuf = store_gate_up ?
            ds4_gpu_tensor_buffer(gate) : midbuf;
        id<MTLBuffer> upbuf = store_gate_up ?
            ds4_gpu_tensor_buffer(up) : midbuf;
        const uint64_t x_bytes = (uint64_t)n_rows * in_dim * sizeof(float);
        const uint64_t out_bytes = (uint64_t)n_rows * out_dim * sizeof(float);
        if (!xbuf || !gatebuf || !upbuf || !midbuf ||
            ds4_gpu_tensor_bytes(x) < x_bytes ||
            (store_gate_up && ds4_gpu_tensor_bytes(gate) < out_bytes) ||
            (store_gate_up && ds4_gpu_tensor_bytes(up) < out_bytes) ||
            ds4_gpu_tensor_bytes(mid) < out_bytes) {
            fprintf(stderr, "ds4: Metal shared expert fused gate/up received undersized activation buffers\n");
            return 0;
        }

        const uint64_t blocks = in_dim / 32;
        const uint64_t row_bytes = blocks * 34;
        const uint64_t weight_bytes = out_dim * row_bytes;
        if (gate_offset > model_size || weight_bytes > model_size - gate_offset ||
            up_offset > model_size || weight_bytes > model_size - up_offset) {
            fprintf(stderr, "ds4: Metal shared expert fused gate/up range is outside the mapped model\n");
            return 0;
        }

        uint64_t gate_inner = 0;
        uint64_t up_inner = 0;
        id<MTLBuffer> gate_wbuf = ds4_gpu_wrap_model_range(model_map,
                                                           model_size,
                                                           gate_offset,
                                                           weight_bytes,
                                                           &gate_inner);
        id<MTLBuffer> up_wbuf = ds4_gpu_wrap_model_range(model_map,
                                                         model_size,
                                                         up_offset,
                                                         weight_bytes,
                                                         &up_inner);
        if (!gate_wbuf || !up_wbuf) return 0;

        ds4_gpu_q8_0_matvec_args args = ds4_gpu_make_q8_0_mv_args(in_dim, out_dim);
        ds4_gpu_mv_dispatch mv_dispatch = ds4_gpu_make_q8_0_mv_dispatch();
        args.nr0 = mv_dispatch.nr0;
        const char *fn_name = n_rows > 1u ? "kernel_core_shared_gate_up_swiglu_q8_0_rows" :
            store_gate_up ? "kernel_core_shared_gate_up_swiglu_q8_0" :
            rbf16 ? "kernel_core_shared_mid_swiglu_q8_0_rbf16" :
            "kernel_core_shared_mid_swiglu_q8_0";
        id<MTLComputePipelineState> pipeline =
            ds4_gpu_get_mul_mv_pipeline(fn_name, mv_dispatch.nsg);
        if (!pipeline) return 0;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:gate_wbuf offset:(NSUInteger)gate_inner atIndex:1];
        [enc setBuffer:up_wbuf offset:(NSUInteger)up_inner atIndex:2];
        [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(x) atIndex:3];
        [enc setBuffer:gatebuf offset:(store_gate_up ?
                                       ds4_gpu_tensor_offset(gate) :
                                       ds4_gpu_tensor_offset(mid)) atIndex:4];
        [enc setBuffer:upbuf offset:(store_gate_up ?
                                     ds4_gpu_tensor_offset(up) :
                                     ds4_gpu_tensor_offset(mid)) atIndex:5];
        [enc setBuffer:midbuf offset:ds4_gpu_tensor_offset(mid) atIndex:6];
        [enc setBytes:&clamp length:sizeof(clamp) atIndex:7];
        [enc setThreadgroupMemoryLength:2u * mv_dispatch.smem atIndex:0];
        const NSUInteger groups = ((NSUInteger)out_dim + (NSUInteger)mv_dispatch.nr0 - 1u) /
                                  (NSUInteger)mv_dispatch.nr0;
        [enc dispatchThreadgroups:n_rows > 1u ? MTLSizeMake((NSUInteger)n_rows, groups, 1) : MTLSizeMake(groups, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)mv_dispatch.nsg, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(cb,
                                           owned,
                                           store_gate_up ?
                                           "shared expert fused gate/up" :
                                           "shared expert fused mid")) {
            return 0;
        }
    }

    return 1;
}

int ds4_gpu_shared_mid_swiglu_q8_0_tensor(
        ds4_gpu_tensor       *mid,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                gate_offset,
        uint64_t                up_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        float                   clamp) {
    return ds4_gpu_shared_gate_up_swiglu_q8_0_impl(NULL,
                                                   NULL,
                                                   mid,
                                                   model_map,
                                                   model_size,
                                                   gate_offset,
                                                   up_offset,
                                                   in_dim,
                                                   out_dim,
                                                   x,
                                                   clamp,
                                                   0,
                                                   0,
                                                   1);
}

int ds4_gpu_shared_gate_up_swiglu_q8_0_tensor(
        ds4_gpu_tensor       *gate,
        ds4_gpu_tensor       *up,
        ds4_gpu_tensor       *mid,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                gate_offset,
        uint64_t                up_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        float                   clamp) {
    return ds4_gpu_shared_gate_up_swiglu_q8_0_impl(gate,
                                                   up,
                                                   mid,
                                                   model_map,
                                                   model_size,
                                                   gate_offset,
                                                   up_offset,
                                                   in_dim,
                                                   out_dim,
                                                   x,
                                                   clamp,
                                                   1,
                                                   0,
                                                   1);
}

int ds4_gpu_shared_gate_up_swiglu_q8_0_decode_rows_tensor(
        ds4_gpu_tensor       *gate,
        ds4_gpu_tensor       *up,
        ds4_gpu_tensor       *mid,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                gate_offset,
        uint64_t                up_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint32_t                n_rows,
        float                   clamp) {
    return ds4_gpu_shared_gate_up_swiglu_q8_0_impl(gate, up, mid, model_map, model_size,
                                                   gate_offset, up_offset, in_dim, out_dim,
                                                   x, clamp, 1, 0, n_rows);
}

int ds4_gpu_shared_mid_swiglu_q8_0_rbf16_tensor(
        ds4_gpu_tensor       *mid,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              gate_offset,
        uint64_t              up_offset,
        uint64_t              in_dim,
        uint64_t              out_dim,
        const ds4_gpu_tensor *x,
        float                 clamp) {
    return ds4_gpu_shared_gate_up_swiglu_q8_0_impl(NULL, NULL, mid, model_map, model_size,
                                                   gate_offset, up_offset, in_dim, out_dim,
                                                   x, clamp, 0, 1, 1);
}

int ds4_gpu_shared_mid_swiglu_q8_0_rbf16_rows_tensor(
        ds4_gpu_tensor       *mid,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              gate_offset,
        uint64_t              up_offset,
        uint64_t              in_dim,
        uint64_t              out_dim,
        const ds4_gpu_tensor *x,
        float                 clamp,
        uint32_t              rows) {
    if (rows == 1u)
        return ds4_gpu_shared_mid_swiglu_q8_0_rbf16_tensor(mid, model_map, model_size, gate_offset, up_offset,
                                                           in_dim, out_dim, x, clamp);
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!mid || !x || !model_map || rows < 2u || rows > 16u || (in_dim & 31u) != 0 || in_dim > UINT32_MAX ||
        out_dim == 0 || (out_dim & 3u) != 0 || out_dim > 65536u || !isfinite(clamp) || clamp < 0.0f) return 0;
    const ds4_gpu_mv_dispatch d = ds4_gpu_make_q8_0_mv_dispatch();
    if (ds4_gpu_q8_0_mv_nsg_for_k(d.nsg, in_dim) != 4 || d.nr0 != 2 || g_rows_r8 || g_rows_r8_min_out != 0u ||
        getenv("DS4_METAL_DISABLE_Q8_MV_TOK") != NULL || ds4_gpu_q8_rows_wins_at(rows, in_dim, out_dim)) return 0;
    @autoreleasepool {
        id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(x);
        id<MTLBuffer> midbuf = ds4_gpu_tensor_buffer(mid);
        const uint64_t weight_bytes = in_dim / 32u * 34u * out_dim;
        if (!xbuf || !midbuf || ds4_gpu_tensor_bytes(x) < (uint64_t)rows * in_dim * sizeof(float) ||
            ds4_gpu_tensor_bytes(mid) < (uint64_t)rows * out_dim * sizeof(float) ||
            gate_offset > model_size || weight_bytes > model_size - gate_offset ||
            up_offset > model_size || weight_bytes > model_size - up_offset) return 0;
        uint64_t gate_inner = 0, up_inner = 0;
        id<MTLBuffer> gate_wbuf = ds4_gpu_wrap_model_range(model_map, model_size, gate_offset, weight_bytes, &gate_inner);
        id<MTLBuffer> up_wbuf = ds4_gpu_wrap_model_range(model_map, model_size, up_offset, weight_bytes, &up_inner);
        if (!gate_wbuf || !up_wbuf) return 0;
        ds4_gpu_q8_0_matvec_args args = ds4_gpu_make_q8_0_mv_args(in_dim, out_dim);
        args.nr0 = 2;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        for (uint32_t done = 0u; done < rows; ) {
            const uint32_t chunk = ds4_gpu_tok8_chunk(rows - done);
            char fn[64];
            snprintf(fn, sizeof(fn), "kernel_core_shared_mid_swiglu_q8_0_tok%u_rbf16", (unsigned)chunk);
            id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline(fn);
            if (!pipeline || pipeline.maxTotalThreadsPerThreadgroup < 256u) {
                ds4_gpu_end_compute_encoder(cb, enc);
                return 0;
            }
            [enc setComputePipelineState:pipeline];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:gate_wbuf offset:(NSUInteger)gate_inner atIndex:1];
            [enc setBuffer:up_wbuf offset:(NSUInteger)up_inner atIndex:2];
            [enc setBuffer:xbuf
                    offset:ds4_gpu_tensor_offset(x) + (NSUInteger)((uint64_t)done * in_dim * sizeof(float))
                   atIndex:3];
            [enc setBuffer:midbuf
                    offset:ds4_gpu_tensor_offset(mid) + (NSUInteger)((uint64_t)done * out_dim * sizeof(float))
                   atIndex:4];
            [enc setBytes:&clamp length:sizeof(clamp) atIndex:5];
            [enc setThreadgroupMemoryLength:(NSUInteger)chunk * 256u * sizeof(float) atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)out_dim / 2u + 1u) / 2u, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
            done += chunk;
        }
        ds4_gpu_end_compute_encoder(cb, enc);
        if (!ds4_gpu_finish_command_buffer(cb, owned, "shared expert rows fused mid")) return 0;
    }
    return 1;
}

int ds4_gpu_matmul_q8_0_kslice_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                full_in_dim,
        uint64_t                k_off,
        uint64_t                k_cnt,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                x_elem_off) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if ((full_in_dim & 31u) != 0 || (k_off & 31u) != 0 || (k_cnt & 31u) != 0 ||
        k_cnt == 0 || k_off + k_cnt > full_in_dim ||
        full_in_dim > UINT32_MAX || out_dim > UINT32_MAX) {
        return 0;
    }

    @autoreleasepool {
        id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(x);
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out);
        if (!xbuf || !outbuf ||
            ds4_gpu_tensor_bytes(x) < (x_elem_off + k_cnt) * sizeof(float) ||
            ds4_gpu_tensor_bytes(out) < out_dim * sizeof(float)) {
            fprintf(stderr, "ds4: Metal Q8_0 kslice matmul received undersized buffers\n");
            return 0;
        }
        const uint64_t row_bytes = (full_in_dim / 32u) * 34u;
        const uint64_t weight_bytes = out_dim * row_bytes;
        if (weight_offset > model_size || weight_bytes > model_size - weight_offset) {
            fprintf(stderr, "ds4: Metal Q8_0 kslice weights are outside the mapped model\n");
            return 0;
        }
        uint64_t inner = 0;
        id<MTLBuffer> wbuf = ds4_gpu_wrap_model_range(model_map, model_size,
                                                        weight_offset, weight_bytes, &inner);
        if (!wbuf) return 0;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        ds4_gpu_q8_0_matvec_args mv_args = ds4_gpu_make_q8_0_mv_args(full_in_dim, out_dim);
        mv_args.ne00 = (int32_t)k_cnt;
        mv_args.ne10 = (int32_t)k_cnt;
        ds4_gpu_mv_dispatch mv_dispatch = ds4_gpu_make_q8_0_mv_dispatch();
        mv_dispatch.nsg = ds4_gpu_q8_0_mv_nsg_for_shape(mv_dispatch.nsg, k_cnt, out_dim);
        mv_args.nr0 = mv_dispatch.nr0;
        uint32_t fold_slot = 0, fold_value = 0;
        const int fold = !owned &&
            ds4_gpu_tp_flag_fold_take(out, out_dim * sizeof(float), &fold_slot, &fold_value);
        id<MTLComputePipelineState> pipeline =
            ds4_gpu_get_mul_mv_pipeline(
                fold ? "kernel_core_mul_mv_q8_0_f32_tp_flag_checked"
                     : mv_dispatch.function_name,
                mv_dispatch.nsg);
        if (!pipeline) return 0;
        const NSUInteger ntg =
            ((NSUInteger)out_dim + (NSUInteger)mv_dispatch.nr0 - 1u) / (NSUInteger)mv_dispatch.nr0;

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&mv_args length:sizeof(mv_args) atIndex:0];
        [enc setBuffer:wbuf offset:(NSUInteger)(inner + (k_off / 32u) * 34u) atIndex:1];
        [enc setBuffer:xbuf
                offset:(NSUInteger)(ds4_gpu_tensor_offset(x) + x_elem_off * sizeof(float))
               atIndex:2];
        [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(out) atIndex:3];
        if (fold) {
            const uint32_t ntg32 = (uint32_t)ntg;
            [enc setBuffer:g_tp_slab_buffer
                    offset:(NSUInteger)(g_tp_slab_buffer_off + g_tp_gpu_flags_off + (uint64_t)fold_slot * 4u)
                   atIndex:4];
            [enc setBuffer:g_tp_check_buffer offset:(NSUInteger)fold_slot * 4u atIndex:5];
            [enc setBytes:&fold_value length:sizeof(fold_value) atIndex:6];
            [enc setBuffer:g_tp_fold_ctl offset:(NSUInteger)fold_slot * 8u atIndex:7];
            [enc setBytes:&ntg32 length:sizeof(ntg32) atIndex:8];
            [enc setThreadgroupMemoryLength:16 atIndex:1];
        }
        [enc setThreadgroupMemoryLength:mv_dispatch.smem atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)mv_dispatch.nsg, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        if (fold) g_tp_flag_prepublished_seq = g_tp_seq + 1u;

        if (!ds4_gpu_finish_command_buffer(cb, owned, "Q8_0 kslice matvec")) {
            return 0;
        }
        return 1;
    }
}

static id<MTLComputePipelineState> ds4_gpu_get_mul_mv_ext_pipeline(
        const char *function_name,
        int16_t     nsg,
        int16_t     nxpsg) {
    uint16_t fast_name_len = 0;
    uint64_t fast_hash = 0;
    const bool q6k_opt = ds4_gpu_env_bool("DS4_CORE_Q6K_OPT") != 0;
    const bool fast_key_valid =
        q6k_opt &&
        g_decode_pipeline_fast_lookup_active &&
        ds4_gpu_decode_pipeline_fast_key(
            function_name, nsg, nxpsg, &fast_name_len, &fast_hash);
    if (fast_key_valid) {
        id<MTLComputePipelineState> fast_cached =
            ds4_gpu_decode_pipeline_fast_cache_lookup(
                function_name, nsg, nxpsg, fast_name_len, fast_hash);
        if (fast_cached) return fast_cached;
    }

    NSString *key = [NSString stringWithFormat:@"%s_nsg=%d_nxpsg=%d_q6=%d",
                     function_name, (int)nsg, (int)nxpsg, (int)q6k_opt];
    id<MTLComputePipelineState> cached = [g_pipeline_cache objectForKey:key];
    if (cached) {
        if (fast_key_valid) {
            ds4_gpu_decode_pipeline_fast_cache_insert(
                function_name, nsg, nxpsg, fast_name_len, fast_hash, cached);
        }
        return cached;
    }

    MTLFunctionConstantValues *constants = [[MTLFunctionConstantValues alloc] init];
    [constants setConstantValue:&nsg   type:MTLDataTypeShort atIndex:600];
    [constants setConstantValue:&nxpsg type:MTLDataTypeShort atIndex:601];
    [constants setConstantValue:&q6k_opt type:MTLDataTypeBool atIndex:603];

    NSError *error = nil;
    NSString *name = [NSString stringWithUTF8String:function_name];
    id<MTLFunction> fn = [g_library newFunctionWithName:name
                                         constantValues:constants
                                                  error:&error];
    if (!fn) {
        fprintf(stderr, "ds4: Metal %s function not found: %s\n",
                function_name, [[error localizedDescription] UTF8String]);
        return nil;
    }

    error = nil;
    id<MTLComputePipelineState> pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!pipeline) {
        fprintf(stderr, "ds4: Metal %s pipeline failed: %s\n",
                function_name, [[error localizedDescription] UTF8String]);
        return nil;
    }

    [g_pipeline_cache setObject:pipeline forKey:key];
    if (fast_key_valid) {
        ds4_gpu_decode_pipeline_fast_cache_insert(
            function_name, nsg, nxpsg, fast_name_len, fast_hash, pipeline);
    }
    return pipeline;
}

typedef struct {
    int32_t  ne00;
    int32_t  ne01;
    int32_t  ne02;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t  ne10;
    int32_t  ne11;
    int32_t  ne12;
    uint64_t nb10;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb13;
    int32_t  ne0;
    int32_t  ne1;
    int16_t  r2;
    int16_t  r3;
} ds4_gpu_mul_mv_ext_args;

static ds4_gpu_mul_mv_ext_args ds4_gpu_make_mv_ext_args(
        uint64_t in_dim,
        uint64_t out_dim,
        uint64_t n_tok,
        uint64_t elem_bytes,
        uint64_t row_bytes) {
    return (ds4_gpu_mul_mv_ext_args) {
        .ne00 = (int32_t)in_dim,
        .ne01 = (int32_t)out_dim,
        .ne02 = 1,
        .nb00 = elem_bytes,
        .nb01 = row_bytes,
        .nb02 = row_bytes * out_dim,
        .nb03 = row_bytes * out_dim,
        .ne10 = (int32_t)in_dim,
        .ne11 = (int32_t)n_tok,
        .ne12 = 1,
        .nb10 = sizeof(float),
        .nb11 = in_dim * sizeof(float),
        .nb12 = in_dim * n_tok * sizeof(float),
        .nb13 = in_dim * n_tok * sizeof(float),
        .ne0 = (int32_t)out_dim,
        .ne1 = (int32_t)n_tok,
        .r2 = 1,
        .r3 = 1,
    };
}

static int16_t ds4_gpu_mv_ext_nxpsg(uint64_t in_dim, uint64_t n_tok) {
    if ((in_dim % 256u) == 0 && (n_tok < 3 || n_tok <= g_verify_rows_exact)) return 16;
    if ((in_dim % 128u) == 0) return 8;
    return 4;
}

static int16_t ds4_gpu_mv_ext_r1ptg(uint64_t n_tok) {
    switch (n_tok) {
    case 2: return 2;
    case 3:
    case 6: return 3;
    case 4:
    case 7:
    case 8: return 4;
    case 5: return 5;
    default: return n_tok > 8 ? 4 : 0;
    }
}

int ds4_gpu_test_decode_pipeline_fast_lookup(void) {
    if (!g_initialized || !g_pipeline_cache || !g_library || !g_device) {
        return 0;
    }

    static const char base_name[] = "kernel_mul_mv_id_mxfp4_f32";
    char copied_name[sizeof(base_name)];
    memcpy(copied_name, base_name, sizeof(base_name));

    ds4_gpu_decode_pipeline_fast_cache_reset();
    id<MTLComputePipelineState> baseline =
        ds4_gpu_get_mul_mv_pipeline(base_name, 2);
    if (!baseline ||
        g_decode_pipeline_fast_cache_entries != 0u) {
        ds4_gpu_decode_pipeline_fast_cache_reset();
        return 0;
    }

    (void)ds4_gpu_set_decode_pipeline_fast_lookup(1);
    id<MTLComputePipelineState> populated =
        ds4_gpu_get_mul_mv_pipeline(base_name, 2);
    id<MTLComputePipelineState> hit =
        ds4_gpu_get_mul_mv_pipeline(copied_name, 2);
    uint16_t copied_name_len = 0;
    uint64_t copied_hash = 0;
    const bool copied_key_valid =
        ds4_gpu_decode_pipeline_fast_key(
            copied_name, 2,
            DS4_METAL_DECODE_PIPELINE_FAST_NXPSG_NONE,
            &copied_name_len, &copied_hash);
    id<MTLComputePipelineState> direct_hit =
        copied_key_valid ?
            ds4_gpu_decode_pipeline_fast_cache_lookup(
                copied_name, 2,
                DS4_METAL_DECODE_PIPELINE_FAST_NXPSG_NONE,
                copied_name_len, copied_hash) : nil;
    id<MTLComputePipelineState> distinct_name =
        ds4_gpu_get_mul_mv_pipeline(
            "kernel_mul_mv_id_mxfp4_pair_swiglu_f32", 2);
    id<MTLComputePipelineState> distinct_nsg =
        ds4_gpu_get_mul_mv_pipeline(base_name, 4);
    const bool populated_and_hit =
        populated == baseline &&
        hit == baseline &&
        direct_hit == baseline &&
        distinct_name != nil &&
        distinct_nsg != nil &&
        g_decode_pipeline_fast_cache_entries == 3u;

    (void)ds4_gpu_set_decode_pipeline_fast_lookup(0);
    const uint32_t entries_before_disabled_lookup =
        g_decode_pipeline_fast_cache_entries;
    id<MTLComputePipelineState> disabled =
        ds4_gpu_get_mul_mv_pipeline(base_name, 2);
    const bool inactive_unchanged =
        disabled == baseline &&
        g_decode_pipeline_fast_cache_entries == entries_before_disabled_lookup;

    ds4_gpu_decode_pipeline_fast_cache_reset();
    (void)ds4_gpu_set_decode_pipeline_fast_lookup(1);
    bool filled = true;
    for (uint32_t i = 0;
         i < DS4_METAL_DECODE_PIPELINE_FAST_CACHE_SLOTS && filled;
         i++) {
        char synthetic_name[DS4_METAL_DECODE_PIPELINE_FAST_NAME_BYTES];
        const int written = snprintf(
            synthetic_name, sizeof(synthetic_name),
            "ds4_test_decode_pipeline_fast_%u", i);
        uint16_t synthetic_name_len = 0;
        uint64_t synthetic_hash = 0;
        filled = written > 0 &&
                 (size_t)written < sizeof(synthetic_name) &&
                 ds4_gpu_decode_pipeline_fast_key(
                     synthetic_name, 2,
                     DS4_METAL_DECODE_PIPELINE_FAST_NXPSG_NONE,
                     &synthetic_name_len, &synthetic_hash);
        if (filled) {
            ds4_gpu_decode_pipeline_fast_cache_insert(
                synthetic_name, 2,
                DS4_METAL_DECODE_PIPELINE_FAST_NXPSG_NONE,
                synthetic_name_len,
                synthetic_hash, baseline);
        }
    }
    id<MTLComputePipelineState> full_fallback =
        ds4_gpu_get_mul_mv_pipeline(base_name, 2);
    const bool full_table_unchanged =
        filled && full_fallback == baseline &&
        g_decode_pipeline_fast_cache_entries ==
            DS4_METAL_DECODE_PIPELINE_FAST_CACHE_SLOTS;

    ds4_gpu_decode_pipeline_fast_cache_reset();
    return populated_and_hit && inactive_unchanged && full_table_unchanged;
}

int ds4_gpu_test_decode_pipeline_fast_lookup_ext(void) {
    if (!g_initialized || !g_pipeline_cache || !g_library || !g_device) {
        return 0;
    }

    static const char base_name[] = "kernel_mul_mv_id_mxfp4_f32";
    char copied_name[sizeof(base_name)];
    memcpy(copied_name, base_name, sizeof(base_name));

    id<MTLComputePipelineState> baseline =
        ds4_gpu_get_mul_mv_pipeline(base_name, 2);
    if (!baseline) return 0;

    ds4_gpu_decode_pipeline_fast_cache_reset();
    (void)ds4_gpu_set_decode_pipeline_fast_lookup(1);

    const int16_t ext_nsg = 2;
    const int16_t ext_nxpsg = 4;
    uint16_t ext_name_len = 0;
    uint64_t ext_hash = 0;
    const bool ext_key_valid =
        ds4_gpu_decode_pipeline_fast_key(
            copied_name, ext_nsg, ext_nxpsg, &ext_name_len, &ext_hash);
    id<MTLComputePipelineState> ext_populated = nil;
    if (ext_key_valid) {
        ds4_gpu_decode_pipeline_fast_cache_insert(
            copied_name, ext_nsg, ext_nxpsg, ext_name_len, ext_hash, baseline);
        ext_populated = ds4_gpu_decode_pipeline_fast_cache_lookup(
            copied_name, ext_nsg, ext_nxpsg, ext_name_len, ext_hash);
    }

    uint16_t none_name_len = 0;
    uint64_t none_hash = 0;
    const bool none_key_valid =
        ds4_gpu_decode_pipeline_fast_key(
            copied_name, ext_nsg,
            DS4_METAL_DECODE_PIPELINE_FAST_NXPSG_NONE,
            &none_name_len, &none_hash);
    id<MTLComputePipelineState> none_hit =
        none_key_valid ?
            ds4_gpu_decode_pipeline_fast_cache_lookup(
                copied_name, ext_nsg,
                DS4_METAL_DECODE_PIPELINE_FAST_NXPSG_NONE,
                none_name_len, none_hash) : nil;

    const int16_t alt_nxpsg = 8;
    uint16_t alt_name_len = 0;
    uint64_t alt_hash = 0;
    const bool alt_key_valid =
        ds4_gpu_decode_pipeline_fast_key(
            copied_name, ext_nsg, alt_nxpsg, &alt_name_len, &alt_hash);
    id<MTLComputePipelineState> alt_hit =
        alt_key_valid ?
            ds4_gpu_decode_pipeline_fast_cache_lookup(
                copied_name, ext_nsg, alt_nxpsg, alt_name_len, alt_hash) : nil;

    const bool ext_populated_and_hit =
        ext_key_valid &&
        ext_populated == baseline &&
        g_decode_pipeline_fast_cache_entries == 1u &&
        none_hit == nil &&
        alt_hit == nil;

    (void)ds4_gpu_set_decode_pipeline_fast_lookup(0);
    ds4_gpu_decode_pipeline_fast_cache_reset();
    return ext_populated_and_hit;
}

typedef struct {
    int16_t     nsg;
    int32_t     nr0;
    const char *dense_fn;
    const char *pair_fn;
} ds4_gpu_q4_mv_tiling;

static ds4_gpu_q4_mv_tiling ds4_gpu_q4_mv_tiling_get(void) {
    const int16_t nsg = (int16_t)ds4_gpu_env_u64("DS4_METAL_Q4_MV_NSG", 2u, 1u, 8u);
    const uint64_t nr0_req = ds4_gpu_env_u64("DS4_METAL_Q4_MV_NR0", 2u, 1u, 4u);
    if (nr0_req >= 4u) {
        return (ds4_gpu_q4_mv_tiling) { nsg, 4, "kernel_mul_mv_q4_K_dense_nr4_f32",
                                        "kernel_mul_mv_q4_K_dense_pair_nr4_f32" };
    }
    if (nr0_req <= 1u) {
        return (ds4_gpu_q4_mv_tiling) { nsg, 1, "kernel_mul_mv_q4_K_dense_nr1_f32",
                                        "kernel_mul_mv_q4_K_dense_pair_nr1_f32" };
    }
    return (ds4_gpu_q4_mv_tiling) { nsg, 2, "kernel_mul_mv_q4_K_dense_f32",
                                    "kernel_mul_mv_q4_K_dense_pair_f32" };
}

int ds4_gpu_matmul_q4_K_pair_decode_tensor(
        ds4_gpu_tensor       *out0,
        ds4_gpu_tensor       *out1,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight0_offset,
        uint64_t              weight1_offset,
        uint64_t              in_dim,
        uint64_t              out_dim,
        const ds4_gpu_tensor *x) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out0 || !out1 || !x || !model_map ||
        in_dim == 0 || out_dim == 0 || (in_dim % 256u) != 0 ||
        in_dim > UINT32_MAX || out_dim > UINT32_MAX ||
        getenv("DS4_METAL_DISABLE_Q4_MV_CLASSIC") != NULL) {
        return 0;
    }

    @autoreleasepool {
        id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(x);
        id<MTLBuffer> out0buf = ds4_gpu_tensor_buffer(out0);
        id<MTLBuffer> out1buf = ds4_gpu_tensor_buffer(out1);
        if (!xbuf || !out0buf || !out1buf ||
            ds4_gpu_tensor_bytes(x) < in_dim * sizeof(float) ||
            ds4_gpu_tensor_bytes(out0) < out_dim * sizeof(float) ||
            ds4_gpu_tensor_bytes(out1) < out_dim * sizeof(float)) {
            return 0;
        }
        const uint64_t row_bytes = (in_dim / 256u) * 144u;
        if (out_dim > UINT64_MAX / row_bytes) return 0;
        const uint64_t weight_bytes = out_dim * row_bytes;
        if (weight0_offset > model_size || weight_bytes > model_size - weight0_offset ||
            weight1_offset > model_size || weight_bytes > model_size - weight1_offset) {
            return 0;
        }
        uint64_t inner0 = 0, inner1 = 0;
        id<MTLBuffer> w0 = ds4_gpu_wrap_model_range(model_map, model_size,
                                                    weight0_offset, weight_bytes, &inner0);
        id<MTLBuffer> w1 = ds4_gpu_wrap_model_range(model_map, model_size,
                                                    weight1_offset, weight_bytes, &inner1);
        if (!w0 || !w1) return 0;

        const ds4_gpu_q4_mv_tiling tiling = ds4_gpu_q4_mv_tiling_get();
        id<MTLComputePipelineState> pipeline =
            ds4_gpu_get_mul_mv_ext_pipeline(tiling.pair_fn, tiling.nsg, 8);
        if (!pipeline) return 0;

        ds4_gpu_q8_0_matvec_args args = {
            .ne00 = (int32_t)in_dim,
            .ne01 = (int32_t)out_dim,
            .ne02 = 1,
            .nb00 = 1,
            .nb01 = row_bytes,
            .nb02 = row_bytes * out_dim,
            .nb03 = row_bytes * out_dim,
            .ne10 = (int32_t)in_dim,
            .ne11 = 1,
            .ne12 = 1,
            .nb10 = sizeof(float),
            .nb11 = in_dim * sizeof(float),
            .nb12 = in_dim * sizeof(float),
            .nb13 = in_dim * sizeof(float),
            .ne0 = (int32_t)out_dim,
            .ne1 = 1,
            .nr0 = tiling.nr0,
            .r2 = 1,
            .r3 = 1,
        };
        const uint64_t rows_ptg = (uint64_t)tiling.nsg * (uint64_t)tiling.nr0;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:w0 offset:(NSUInteger)inner0 atIndex:1];
        [enc setBuffer:w1 offset:(NSUInteger)inner1 atIndex:2];
        [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(x) atIndex:3];
        [enc setBuffer:out0buf offset:ds4_gpu_tensor_offset(out0) atIndex:4];
        [enc setBuffer:out1buf offset:ds4_gpu_tensor_offset(out1) atIndex:5];
        [enc setThreadgroupMemoryLength:32 atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)out_dim + rows_ptg - 1u) / rows_ptg,
                                              1,
                                              2)
             threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)tiling.nsg, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "Q4_K pair decode matvec");
    }
}

static const char *ds4_gpu_q4_mv_ext_name(uint32_t weight_type, int16_t r1ptg) {
    if (weight_type != DS4_METAL_TENSOR_Q4_K && weight_type != DS4_METAL_TENSOR_Q4_0) return NULL;
    switch (r1ptg) {
    case 1: return weight_type == DS4_METAL_TENSOR_Q4_K ?
        "kernel_mul_mv_ext_q4_K_f32_r1_1" : "kernel_mul_mv_ext_q4_0_f32_r1_1";
    case 2: return weight_type == DS4_METAL_TENSOR_Q4_K ?
        "kernel_mul_mv_ext_q4_K_f32_r1_2" : "kernel_mul_mv_ext_q4_0_f32_r1_2";
    case 3: return weight_type == DS4_METAL_TENSOR_Q4_K ?
        "kernel_mul_mv_ext_q4_K_f32_r1_3" : "kernel_mul_mv_ext_q4_0_f32_r1_3";
    case 4: return weight_type == DS4_METAL_TENSOR_Q4_K ?
        "kernel_mul_mv_ext_q4_K_f32_r1_4" : "kernel_mul_mv_ext_q4_0_f32_r1_4";
    case 5: return weight_type == DS4_METAL_TENSOR_Q4_K ?
        "kernel_mul_mv_ext_q4_K_f32_r1_5" : "kernel_mul_mv_ext_q4_0_f32_r1_5";
    default:
        return NULL;
    }
}

static const char *ds4_gpu_q4_mm_name(uint32_t weight_type) {
    switch (weight_type) {
    case DS4_METAL_TENSOR_Q4_0:    return "kernel_mul_mm_q4_0_f32";
    case DS4_METAL_TENSOR_Q4_K:    return "kernel_mul_mm_q4_K_f32";
    case DS4_METAL_TENSOR_Q5_K:    return "kernel_mul_mm_q5_K_f32";
    case DS4_METAL_TENSOR_Q6_K:    return "kernel_mul_mm_q6_K_f32";
    case DS4_METAL_TENSOR_Q2_K:    return "kernel_mul_mm_q2_K_f32";
    case DS4_METAL_TENSOR_IQ2_XXS: return "kernel_mul_mm_iq2_xxs_f32";
    case DS4_METAL_TENSOR_MXFP4:   return "kernel_mul_mm_mxfp4_f32";
    default: return NULL;
    }
}

static int ds4_gpu_matmul_quant_impl_kslice_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                weight_type,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok,
        bool                    prefer_decode_mpp,
        uint64_t                full_in_dim,
        uint64_t                k_off) {
    uint64_t stride = 0, start = 0;
    if (full_in_dim) {
        if (k_off > full_in_dim || in_dim > full_in_dim - k_off ||
            !ds4_core_quant_row_bytes(weight_type, (uint32_t)full_in_dim, &stride) ||
            (k_off && !ds4_core_quant_row_bytes(weight_type, (uint32_t)k_off, &start))) {
            fprintf(stderr, "ds4: Metal quant matmul K-slice [%llu, +%llu) of %llu is not on blocks\n",
                    (unsigned long long)k_off, (unsigned long long)in_dim, (unsigned long long)full_in_dim);
            return 0;
        }
    }
    if (weight_type == DS4_METAL_TENSOR_Q8_0) {
        return ds4_gpu_matmul_q8_0_legacy_tensor(out,
                                                 model_map,
                                                 model_size,
                                                 weight_offset + start,
                                                 in_dim,
                                                 out_dim,
                                                 stride,
                                                 x,
                                                 n_tok,
                                                 prefer_decode_mpp, false);
    }
    if (!full_in_dim && weight_type == DS4_METAL_TENSOR_F16) {
        return ds4_gpu_matmul_f16_tensor(out, model_map, model_size, weight_offset, in_dim, out_dim, x, n_tok);
    }
    if (!full_in_dim && weight_type == DS4_METAL_TENSOR_BF16 &&
        in_dim <= UINT32_MAX && out_dim <= UINT32_MAX && n_tok <= UINT32_MAX) {
        return ds4_gpu_core_matmul_bf16(out, model_map, model_size, weight_offset,
                                        (uint32_t)in_dim, (uint32_t)out_dim, x, (uint32_t)n_tok);
    }
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !x || !model_map ||
        in_dim == 0 || out_dim == 0 || n_tok == 0 ||
        in_dim > UINT32_MAX || out_dim > UINT32_MAX || n_tok > UINT32_MAX) {
        return 0;
    }

    uint64_t row_bytes = 0;
    if (!ds4_core_quant_row_bytes(weight_type, (uint32_t)in_dim, &row_bytes)) {
        fprintf(stderr, "ds4: Metal quant matmul received unsupported type/dim (%u, in=%llu)\n",
                weight_type,
                (unsigned long long)in_dim);
        return 0;
    }
    if (!stride) stride = row_bytes;
    weight_offset += start;

    @autoreleasepool {
        id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(x);
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out);
        const uint64_t x_bytes = n_tok * in_dim * sizeof(float);
        const uint64_t out_bytes = n_tok * out_dim * sizeof(float);
        if (!xbuf || !outbuf ||
            ds4_gpu_tensor_bytes(x) < x_bytes ||
            ds4_gpu_tensor_bytes(out) < out_bytes) {
            fprintf(stderr, "ds4: Metal quant tensor matmul received undersized activation buffers\n");
            return 0;
        }

        if (out_dim > UINT64_MAX / stride) return 0;
        const uint64_t weight_bytes = (out_dim - 1u) * stride + row_bytes;
        if (weight_offset > model_size || weight_bytes > model_size - weight_offset) {
            fprintf(stderr, "ds4: Metal quant tensor matmul range is outside the mapped model\n");
            return 0;
        }

        uint64_t inner_offset = 0;
        id<MTLBuffer> wbuf = ds4_gpu_wrap_model_range(model_map,
                                                      model_size,
                                                      weight_offset,
                                                      weight_bytes,
                                                      &inner_offset);
        if (!wbuf) return 0;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        const int core_format = ds4_core_mm_format_of_tensor(weight_type);
        const uint32_t w_align = weight_type == DS4_METAL_TENSOR_MXFP4 ? 1u : 2u;
        const bool q4_tok_pinned = weight_type == DS4_METAL_TENSOR_Q4_K &&
            getenv("DS4_METAL_Q4_MV_TOK") != NULL && getenv("DS4_CORE_NAX_MIN_ROWS") == NULL;
        const uint64_t q6_tok_max = ds4_gpu_q6_tok16_enabled() ? 16u
            : (ds4_gpu_q6_tok8_enabled() ? (full_in_dim ? 9u : 8u) : 4u);
        const bool q6_tok8_pinned = weight_type == DS4_METAL_TENSOR_Q6_K &&
            n_tok >= 2u && n_tok <= q6_tok_max && ds4_gpu_q6_tok8_enabled() && (in_dim % 256u) == 0u &&
            getenv("DS4_METAL_DISABLE_Q4_MV_CLASSIC") == NULL &&
            (getenv("DS4_CORE_NAX_MIN_ROWS") == NULL || ds4_core_nax_min_rows() > n_tok);
        const bool small_nax = core_format >= 0 && !q4_tok_pinned && !q6_tok8_pinned &&
            (inner_offset % w_align) == 0u &&
            ds4_core_mm_small_nax_takes(in_dim, out_dim, n_tok);

        const bool k_classic = weight_type == DS4_METAL_TENSOR_Q5_K || weight_type == DS4_METAL_TENSOR_Q6_K;
        ds4_gpu_q4_mv_tiling q4_tiling = ds4_gpu_q4_mv_tiling_get();
        const bool q6_tok = weight_type == DS4_METAL_TENSOR_Q6_K && n_tok >= 2u && n_tok <= q6_tok_max;
        const bool q4_tok = weight_type == DS4_METAL_TENSOR_Q4_K && n_tok >= 1u && n_tok <= 16u &&
                            q4_tiling.nr0 == 2 && ds4_gpu_q4_mv_tok_enabled();
        if (!small_nax &&
            (((weight_type == DS4_METAL_TENSOR_Q4_K || k_classic) && n_tok <= 8u) || q4_tok || q6_tok) &&
            (in_dim % 256u) == 0 &&
            getenv("DS4_METAL_DISABLE_Q4_MV_CLASSIC") == NULL) {
            ds4_gpu_q4_mv_tiling tiling = q4_tiling;
            if (q4_tok) {
                const int16_t tok_nsg = 4;
                const NSUInteger tok_groups = (NSUInteger)((out_dim + (uint64_t)tok_nsg - 1u) / (uint64_t)tok_nsg);
                const uint64_t x_row_b = in_dim * sizeof(float);
                const uint64_t out_row_b = out_dim * sizeof(float);
                id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
                if (!enc) return 0;
                uint64_t done = 0;
                while (done < n_tok) {
                    uint32_t tile = 1u, tiles = 1u;
                    ds4_gpu_q4_tok_tile_step(n_tok - done, &tile, &tiles);
                    const uint32_t chunk = tile * tiles;
                    id<MTLComputePipelineState> pipeline =
                        ds4_gpu_get_mul_mv_ext_pipeline(ds4_gpu_q4_tok_fn[tile], tok_nsg, 8);
                    if (!pipeline) {
                        ds4_gpu_end_compute_encoder(cb, enc);
                        return 0;
                    }
                    ds4_gpu_q8_0_matvec_args args = {
                        .ne00 = (int32_t)in_dim, .ne01 = (int32_t)out_dim, .ne02 = 1,
                        .nb00 = 1, .nb01 = stride, .nb02 = stride * out_dim, .nb03 = stride * out_dim,
                        .ne10 = (int32_t)in_dim, .ne11 = (int32_t)chunk, .ne12 = 1,
                        .nb10 = sizeof(float), .nb11 = x_row_b,
                        .nb12 = x_row_b * chunk, .nb13 = x_row_b * chunk,
                        .ne0 = (int32_t)out_dim, .ne1 = (int32_t)chunk, .nr0 = 1, .r2 = 1, .r3 = 1,
                    };
                    [enc setComputePipelineState:pipeline];
                    [enc setBytes:&args length:sizeof(args) atIndex:0];
                    [enc setBuffer:wbuf offset:(NSUInteger)inner_offset atIndex:1];
                    [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(x) + (NSUInteger)(done * x_row_b) atIndex:2];
                    [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(out) + (NSUInteger)(done * out_row_b) atIndex:3];
                    [enc setThreadgroupMemoryLength:32 atIndex:0];
                    [enc dispatchThreadgroups:MTLSizeMake(tok_groups, tiles, 1)
                         threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)tok_nsg, 1)];
                    done += chunk;
                }
                ds4_gpu_end_compute_encoder(cb, enc);
                if (!ds4_gpu_finish_command_buffer(cb, owned, "Q4_K classic mul_mv")) return 0;
                return 1;
            }
            if (k_classic) {
                tiling.nr0 = q6_tok ? ds4_gpu_q6_tok_nr0((uint32_t)n_tok) : 2;
                tiling.dense_fn = q6_tok ? ds4_gpu_q6_tok_fn[n_tok] :
                                  weight_type == DS4_METAL_TENSOR_Q6_K ? "kernel_mul_mv_q6_K_dense_f32"
                                                                       : "kernel_mul_mv_q5_K_dense_f32";
            }
            const int16_t nsg = q6_tok ? ds4_gpu_q6_tok_nsg((uint32_t)n_tok, tiling.nsg) : tiling.nsg;
            const NSUInteger q6_smem = q6_tok ? ds4_gpu_q6_tok_smem((uint32_t)n_tok) : 32u;
            id<MTLComputePipelineState> pipeline =
                ds4_gpu_get_mul_mv_ext_pipeline(tiling.dense_fn, nsg, 8);
            if (pipeline) {
                ds4_gpu_q8_0_matvec_args args = {
                    .ne00 = (int32_t)in_dim,
                    .ne01 = (int32_t)out_dim,
                    .ne02 = 1,
                    .nb00 = 1,
                    .nb01 = stride,
                    .nb02 = stride * out_dim,
                    .nb03 = stride * out_dim,
                    .ne10 = (int32_t)in_dim,
                    .ne11 = (int32_t)n_tok,
                    .ne12 = 1,
                    .nb10 = sizeof(float),
                    .nb11 = in_dim * sizeof(float),
                    .nb12 = in_dim * n_tok * sizeof(float),
                    .nb13 = in_dim * n_tok * sizeof(float),
                    .ne0 = (int32_t)out_dim,
                    .ne1 = (int32_t)n_tok,
                    .nr0 = tiling.nr0,
                    .r2 = 1,
                    .r3 = 1,
                };
                const uint64_t rows_ptg = (uint64_t)nsg * (uint64_t)tiling.nr0;

                id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
                [enc setComputePipelineState:pipeline];
                [enc setBytes:&args length:sizeof(args) atIndex:0];
                [enc setBuffer:wbuf offset:(NSUInteger)inner_offset atIndex:1];
                [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(x) atIndex:2];
                [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(out) atIndex:3];
                [enc setThreadgroupMemoryLength:q6_smem atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)out_dim + rows_ptg - 1u) / rows_ptg,
                                                      q6_tok ? 1u : (NSUInteger)n_tok,
                                                      1)
                     threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)nsg, 1)];
                ds4_gpu_end_compute_encoder(cb, enc);

                if (!ds4_gpu_finish_command_buffer(cb, owned, "Q4_K classic mul_mv")) return 0;
                return 1;
            }
        }

        if (!small_nax && n_tok <= 8u && (in_dim % 128u) == 0) {
            const int16_t nsg = 2;
            const int16_t nxpsg = ds4_gpu_mv_ext_nxpsg(in_dim, n_tok);
            const int16_t r1ptg = (n_tok == 1u) ? 1 : ds4_gpu_mv_ext_r1ptg(n_tok);
            const char *fn_name = ds4_gpu_q4_mv_ext_name(weight_type, r1ptg);
            id<MTLComputePipelineState> pipeline =
                fn_name ? ds4_gpu_get_mul_mv_ext_pipeline(fn_name, nsg, nxpsg) : nil;
            if (pipeline) {
                const int16_t nypsg = 32 / nxpsg;
                const uint64_t r0ptg = (uint64_t)nypsg * (uint64_t)nsg;
                ds4_gpu_mul_mv_ext_args args =
                    ds4_gpu_make_mv_ext_args(in_dim, out_dim, n_tok, row_bytes, stride);

                id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
                [enc setComputePipelineState:pipeline];
                [enc setBytes:&args length:sizeof(args) atIndex:0];
                [enc setBuffer:wbuf offset:(NSUInteger)inner_offset atIndex:1];
                [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(x) atIndex:2];
                [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(out) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)out_dim + (NSUInteger)r0ptg - 1u) / (NSUInteger)r0ptg,
                                                      ((NSUInteger)n_tok + (NSUInteger)r1ptg - 1u) / (NSUInteger)r1ptg,
                                                      1)
                     threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)nsg, 1)];
                ds4_gpu_end_compute_encoder(cb, enc);

                if (!ds4_gpu_finish_command_buffer(cb, owned, "Q4 tensor mul_mv_ext")) return 0;
                return 1;
            }
        }

        if (core_format >= 0 && (small_nax || n_tok > 16u) &&
            ds4_core_mm_encode_rows(cb, (ds4_core_mm_format)core_format, in_dim, out_dim, n_tok, stride, 192u,
                                    wbuf, (NSUInteger)inner_offset, xbuf, ds4_gpu_tensor_offset(x),
                                    outbuf, ds4_gpu_tensor_offset(out), NULL)) {
            if (!ds4_gpu_finish_command_buffer(cb, owned, "Q4 tensor matmul")) return 0;
            return 1;
        }

        const uint64_t core_rows = small_nax ? (n_tok - (n_tok % 32u)) : ds4_gpu_matmul_core_rows(n_tok);
        uint64_t rest_row0 = 0u, rest_rows = n_tok;
        if (core_format >= 0 && n_tok >= ds4_core_nax_min_rows() && core_rows >= 32u &&
            ds4_core_mm_encode(cb, (ds4_core_mm_format)core_format,
                               ds4_gpu_make_mm_args(in_dim, out_dim, core_rows, stride), 1u,
                               wbuf, (NSUInteger)inner_offset,
                               xbuf, ds4_gpu_tensor_offset(x),
                               outbuf, ds4_gpu_tensor_offset(out), NULL)) {
            if (core_rows == n_tok) {
                if (!ds4_gpu_finish_command_buffer(cb, owned, "Q4 tensor matmul")) return 0;
                return 1;
            }
            rest_row0 = core_rows;
            rest_rows = n_tok - core_rows;
            if (ds4_core_mm_encode_tail(cb, (ds4_core_mm_format)core_format, in_dim, out_dim, rest_rows, stride,
                                        wbuf, (NSUInteger)inner_offset,
                                        xbuf, ds4_gpu_tensor_offset(x) + (NSUInteger)(rest_row0 * in_dim * sizeof(float)),
                                        outbuf, ds4_gpu_tensor_offset(out) + (NSUInteger)(rest_row0 * out_dim * sizeof(float)), NULL)) {
                if (!ds4_gpu_finish_command_buffer(cb, owned, "Q4 tensor matmul")) return 0;
                return 1;
            }
        } else if (core_format >= 0 && small_nax && n_tok < 32u &&
                   ds4_core_mm_encode_tail(cb, (ds4_core_mm_format)core_format, in_dim, out_dim, n_tok, stride,
                                           wbuf, (NSUInteger)inner_offset,
                                           xbuf, ds4_gpu_tensor_offset(x),
                                           outbuf, ds4_gpu_tensor_offset(out), NULL)) {
            if (!ds4_gpu_finish_command_buffer(cb, owned, "Q4 tensor matmul")) return 0;
            return 1;
        }

        const char *mm_fn = ds4_gpu_q4_mm_name(weight_type);
        const bool bc_inp = (in_dim % 32u) != 0;
        const bool bc_out = (out_dim % 64u) != 0 || (rest_rows % 32u) != 0;
        id<MTLComputePipelineState> pipeline =
            mm_fn ? ds4_gpu_get_mul_mm_pipeline(mm_fn, bc_inp, bc_out) : nil;
        if (!pipeline) return 0;

        ds4_gpu_mul_mm_args args = ds4_gpu_make_mm_args(in_dim, out_dim, rest_rows, stride);

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:wbuf offset:(NSUInteger)inner_offset atIndex:1];
        [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(x) + (NSUInteger)(rest_row0 * in_dim * sizeof(float)) atIndex:2];
        [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(out) + (NSUInteger)(rest_row0 * out_dim * sizeof(float)) atIndex:3];
        [enc setThreadgroupMemoryLength:(bc_out ? 8192u : 6144u) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)rest_rows + 31u) / 32u,
                                              ((NSUInteger)out_dim + 63u) / 64u,
                                              1)
             threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(cb, owned, "Q4 tensor matmul")) return 0;
    }

    return 1;
}

static int ds4_gpu_matmul_quant_impl_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                weight_type,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok,
        bool                    prefer_decode_mpp) {
    return ds4_gpu_matmul_quant_impl_kslice_tensor(out, model_map, model_size, weight_offset, weight_type,
                                                   in_dim, out_dim, x, n_tok, prefer_decode_mpp, 0, 0);
}

int ds4_gpu_matmul_quant_kslice_rows_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                weight_type,
        uint64_t                full_in_dim,
        uint64_t                k_off,
        uint64_t                k_cnt,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok) {
    if (full_in_dim == 0 || k_cnt == 0) return 0;
    return ds4_gpu_matmul_quant_impl_kslice_tensor(out, model_map, model_size, weight_offset, weight_type,
                                                   k_cnt, out_dim, x, n_tok, false, full_in_dim, k_off);
}

int ds4_gpu_matmul_quant_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                weight_type,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok) {
    return ds4_gpu_matmul_quant_impl_tensor(out,
                                            model_map,
                                            model_size,
                                            weight_offset,
                                            weight_type,
                                            in_dim,
                                            out_dim,
                                            x,
                                            n_tok,
                                            false);
}

int ds4_gpu_attention_output_q8_batch_tensor(
        ds4_gpu_tensor *out, ds4_gpu_tensor *low,
        ds4_gpu_tensor *group_tmp, ds4_gpu_tensor *low_tmp,
        const void *model_map, uint64_t model_size,
        uint64_t out_a_offset, uint64_t out_b_offset,
        uint64_t group_dim, uint64_t rank, uint32_t n_groups, uint64_t out_dim,
        const ds4_gpu_tensor *heads, uint32_t n_tokens) {
    return ds4_gpu_attention_output_q8_batch_impl(out, low, group_tmp, low_tmp,
        model_map, model_size, out_a_offset, out_b_offset, group_dim, rank,
        n_groups, out_dim, heads, n_tokens, false, 0, 0);
}

int ds4_gpu_attention_output_q4_K_batch_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *low,
        ds4_gpu_tensor       *group_tmp,
        ds4_gpu_tensor       *low_tmp,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                out_a_offset,
        uint64_t                out_b_offset,
        uint32_t                out_b_type,
        uint64_t                group_dim,
        uint64_t                rank,
        uint32_t                n_groups,
        uint64_t                out_dim,
        const ds4_gpu_tensor *heads,
        uint32_t                n_tokens) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !low || !heads || !model_map ||
        group_dim == 0 || rank == 0 || n_groups == 0 || out_dim == 0 || n_tokens == 0 ||
        group_dim > UINT32_MAX || rank > UINT32_MAX || out_dim > UINT32_MAX) {
        return 0;
    }
    if (n_tokens < ds4_core_nax_min_rows()) return 0;

    @autoreleasepool {
        const uint64_t low_dim = (uint64_t)n_groups * rank;
        if ((group_dim % 256u) != 0 || (low_dim % 256u) != 0 || low_dim > UINT32_MAX) {
            return 0;
        }

        uint64_t row_a_bytes = 0;
        uint64_t row_b_bytes = 0;
        if (!ds4_core_quant_row_bytes(DS4_METAL_TENSOR_Q4_K, (uint32_t)group_dim, &row_a_bytes) ||
            !ds4_core_quant_row_bytes(out_b_type, (uint32_t)low_dim, &row_b_bytes)) {
            return 0;
        }

        const uint64_t out_a_bytes = (uint64_t)n_groups * rank * row_a_bytes;
        const uint64_t out_b_bytes = out_dim * row_b_bytes;
        if (out_a_offset > model_size || out_a_bytes > model_size - out_a_offset ||
            out_b_offset > model_size || out_b_bytes > model_size - out_b_offset) {
            fprintf(stderr, "ds4: Metal Q4 attention output batch weights are outside the mapped model\n");
            return 0;
        }

        const uint64_t heads_bytes = (uint64_t)n_tokens * n_groups * group_dim * sizeof(float);
        const uint64_t low_bytes = (uint64_t)n_tokens * low_dim * sizeof(float);
        const uint64_t out_bytes = (uint64_t)n_tokens * out_dim * sizeof(float);
        if (ds4_gpu_tensor_bytes(heads) < heads_bytes ||
            ds4_gpu_tensor_bytes(low) < low_bytes ||
            ds4_gpu_tensor_bytes(out) < out_bytes) {
            fprintf(stderr, "ds4: Metal Q4 attention output batch received undersized buffers\n");
            return 0;
        }
        (void)group_tmp;
        (void)low_tmp;

        const uint64_t padded_n_tokens_u64 =
            ((uint64_t)n_tokens + DS4_METAL_ATTN_OUT_MPP_TILE_N - 1u) /
            DS4_METAL_ATTN_OUT_MPP_TILE_N * DS4_METAL_ATTN_OUT_MPP_TILE_N;
        const uint32_t padded_n_tokens =
            padded_n_tokens_u64 <= UINT32_MAX ? (uint32_t)padded_n_tokens_u64 : n_tokens;
        const bool use_mpp_padding =
            n_tokens >= 256u &&
            padded_n_tokens > n_tokens &&
            ds4_gpu_tensor_bytes(heads) >=
                (uint64_t)padded_n_tokens * n_groups * group_dim * sizeof(float) &&
            ds4_gpu_tensor_bytes(low) >=
                (uint64_t)padded_n_tokens * low_dim * sizeof(float);
        const bool use_mpp_unpadded =
            (n_tokens % DS4_METAL_ATTN_OUT_MPP_TILE_N) != 0 &&
            ds4_core_mm_small_nax_enabled(n_tokens);
        const bool use_mpp_low =
            n_tokens >= ds4_core_nax_min_rows() &&
            ((n_tokens % DS4_METAL_ATTN_OUT_MPP_TILE_N) == 0 ||
             use_mpp_padding || use_mpp_unpadded) &&
            (rank % 64u) == 0 &&
            ds4_gpu_use_mpp_attn_out_low_matmul();
        const NSUInteger ids_bytes = (NSUInteger)n_tokens * (NSUInteger)n_groups * sizeof(int32_t);
        id<MTLBuffer> group_ids_buffer = nil;
        if (!use_mpp_low) {
            if (getenv("DS4_METAL_DISABLE_ATTN_OUT_IDS_CACHE") != NULL) {
                group_ids_buffer =
                    ds4_gpu_new_transient_buffer(ids_bytes, "attention output Q4 group ids");
            } else if (ds4_gpu_ensure_scratch_buffer(&g_attn_out_group_ids_buffer,
                                                     &g_attn_out_group_ids_bytes,
                                                     ids_bytes,
                                                     "ds4_attention_output_group_ids")) {
                group_ids_buffer = g_attn_out_group_ids_buffer;
            }
            if (!group_ids_buffer) return 0;

            int32_t *ids = (int32_t *)[group_ids_buffer contents];
            for (uint32_t t = 0; t < n_tokens; t++) {
                for (uint32_t group = 0; group < n_groups; group++) {
                    ids[(uint64_t)t * n_groups + group] = (int32_t)group;
                }
            }
        }

        uint64_t out_a_inner = 0;
        id<MTLBuffer> out_a_buf =
            ds4_gpu_wrap_model_range(model_map, model_size,
                                     out_a_offset, out_a_bytes,
                                     &out_a_inner);
        if (!out_a_buf) return 0;

        const bool had_batch = g_batch_cb != nil;
        if (!had_batch && ds4_gpu_begin_commands() == 0) return 0;

        bool ok = true;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb || owned) ok = false;

        if (ok) {
            ds4_gpu_mul_mm_id_args mm_args =
                ds4_gpu_make_mul_mm_id_args((uint32_t)group_dim,
                                            (uint32_t)rank,
                                            n_groups,
                                            row_a_bytes,
                                            (uint64_t)rank * row_a_bytes,
                                            n_groups,
                                            n_groups,
                                            use_mpp_low && use_mpp_padding
                                                ? padded_n_tokens
                                                : n_tokens);
            if (use_mpp_low) {
                ok = ((use_mpp_unpadded && !use_mpp_padding)
                      ? ds4_core_attn_out_low_encode(
                              cb,
                              DS4_CORE_MM_Q4_K,
                              &mm_args,
                              out_a_buf,
                              (NSUInteger)out_a_inner,
                              ds4_gpu_tensor_buffer(heads),
                              ds4_gpu_tensor_offset(heads),
                              ds4_gpu_tensor_buffer(low),
                              ds4_gpu_tensor_offset(low), NULL)
                      : ds4_gpu_encode_attn_out_low_mpp(
                              cb,
                              DS4_CORE_MM_Q4_K,
                              &mm_args,
                              out_a_buf,
                              (NSUInteger)out_a_inner,
                              ds4_gpu_tensor_buffer(heads),
                              ds4_gpu_tensor_offset(heads),
                              ds4_gpu_tensor_buffer(low),
                              ds4_gpu_tensor_offset(low), NULL)) != 0;
            } else {
                ds4_gpu_mul_mm_id_map_args map_args =
                    ds4_gpu_make_mul_mm_id_map_args((uint32_t)group_dim,
                                                    n_groups,
                                                    n_groups,
                                                    n_groups,
                                                    n_tokens);
                id<MTLComputePipelineState> map_pipeline =
                    ds4_gpu_get_pipeline(ds4_gpu_mul_mm_id_map0_name(n_groups));
                id<MTLComputePipelineState> mm_pipeline =
                    ds4_gpu_get_mul_mm_id_pipeline("kernel_mul_mm_id_q4_K_f32", false);
                ok = ds4_gpu_encode_mul_mm_id(cb,
                                              map_pipeline,
                                              mm_pipeline,
                                              &map_args,
                                              &mm_args,
                                              out_a_buf,
                                              (NSUInteger)out_a_inner,
                                              ds4_gpu_tensor_buffer(heads),
                                              ds4_gpu_tensor_offset(heads),
                                              ds4_gpu_tensor_buffer(low),
                                              ds4_gpu_tensor_offset(low),
                                              group_ids_buffer,
                                              0) != 0;
            }
        }

        if (ok) {
            ok = ds4_gpu_matmul_quant_tensor(out,
                                             model_map,
                                             model_size,
                                             out_b_offset,
                                             out_b_type,
                                             low_dim,
                                             out_dim,
                                             low,
                                             n_tokens) != 0;
        }

        if (!had_batch) {
            ok = ds4_gpu_end_commands() != 0 && ok;
        }
        return ok ? 1 : 0;
    }
}

int ds4_gpu_matmul_q4_K_kslice_rows_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                full_in_dim,
        uint64_t                k_off,
        uint64_t                k_cnt,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                x_elem_off,
        uint64_t                x_stride_elems,
        uint32_t                n_rows) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    const uint64_t block_elems = 256u, block_bytes = 144u;
    if (!out || !x || !model_map || n_rows == 0 || out_dim == 0 || out_dim > UINT32_MAX ||
        !ds4_gpu_matmul_q4_K_kslice_rows_supported(k_cnt) ||
        full_in_dim == 0 || full_in_dim > UINT32_MAX || k_off + k_cnt > full_in_dim ||
        (full_in_dim % block_elems) != 0 || (k_off % block_elems) != 0 ||
        x_stride_elems < k_cnt) {
        return 0;
    }
    @autoreleasepool {
        id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(x);
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out);
        if (!xbuf || !outbuf ||
            ds4_gpu_tensor_bytes(x) <
                (x_elem_off + (uint64_t)(n_rows - 1u) * x_stride_elems + k_cnt) * sizeof(float) ||
            ds4_gpu_tensor_bytes(out) < (uint64_t)n_rows * out_dim * sizeof(float)) {
            fprintf(stderr, "ds4: Metal Q4_K kslice rows received undersized buffers\n");
            return 0;
        }
        const uint64_t row_bytes = (full_in_dim / block_elems) * block_bytes;
        const uint64_t weight_bytes = out_dim * row_bytes;
        if (weight_offset > model_size || weight_bytes > model_size - weight_offset) {
            fprintf(stderr, "ds4: Metal Q4_K kslice rows weights are outside the mapped model\n");
            return 0;
        }
        uint64_t inner = 0;
        id<MTLBuffer> wbuf = ds4_gpu_wrap_model_range(model_map, model_size,
                                                        weight_offset, weight_bytes, &inner);
        if (!wbuf) return 0;
        const int16_t nsg = 2;
        id<MTLComputePipelineState> pipeline =
            ds4_gpu_get_mul_mv_ext_pipeline("kernel_mul_mv_q4_K_dense_f32", nsg, 8);
        if (!pipeline) return 0;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        ds4_gpu_q8_0_matvec_args args = {
            .ne00 = (int32_t)k_cnt,
            .ne01 = (int32_t)out_dim,
            .ne02 = 1,
            .nb00 = 1,
            .nb01 = row_bytes,
            .nb02 = row_bytes * out_dim,
            .nb03 = row_bytes * out_dim,
            .ne10 = (int32_t)k_cnt,
            .ne11 = (int32_t)n_rows,
            .ne12 = 1,
            .nb10 = sizeof(float),
            .nb11 = x_stride_elems * sizeof(float),
            .nb12 = (uint64_t)n_rows * x_stride_elems * sizeof(float),
            .nb13 = (uint64_t)n_rows * x_stride_elems * sizeof(float),
            .ne0 = (int32_t)out_dim,
            .ne1 = (int32_t)n_rows,
            .nr0 = 2,
            .r2 = 1,
            .r3 = 1,
        };
        const uint64_t rows_ptg = (uint64_t)nsg * 2u;
        const uint64_t w_skip = (k_off / block_elems) * block_bytes;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:wbuf offset:(NSUInteger)(inner + w_skip) atIndex:1];
        [enc setBuffer:xbuf
                offset:(NSUInteger)(ds4_gpu_tensor_offset(x) + x_elem_off * sizeof(float))
               atIndex:2];
        [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(out) atIndex:3];
        [enc setThreadgroupMemoryLength:32 atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)out_dim + rows_ptg - 1u) / rows_ptg,
                                              (NSUInteger)n_rows,
                                              1)
             threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)nsg, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        if (!ds4_gpu_finish_command_buffer(cb, owned, "Q4_K kslice rows matvec")) return 0;
        return 1;
    }
}

int ds4_gpu_matmul_quant_kslice_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                weight_type,
        uint64_t                full_in_dim,
        uint64_t                k_off,
        uint64_t                k_cnt,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                x_elem_off) {
    if (weight_type == DS4_METAL_TENSOR_Q8_0) {
        return ds4_gpu_matmul_q8_0_kslice_tensor(out,
                                                 model_map,
                                                 model_size,
                                                 weight_offset,
                                                 full_in_dim,
                                                 k_off,
                                                 k_cnt,
                                                 out_dim,
                                                 x,
                                                 x_elem_off);
    }
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !x || !model_map ||
        full_in_dim == 0 || k_cnt == 0 || out_dim == 0 ||
        k_off + k_cnt > full_in_dim ||
        full_in_dim > UINT32_MAX || k_cnt > UINT32_MAX ||
        out_dim > UINT32_MAX) {
        return 0;
    }

    uint64_t block_elems = 0;
    uint64_t block_bytes = 0;
    if (weight_type == DS4_METAL_TENSOR_Q4_K) {
        block_elems = 256u;
        block_bytes = 144u;
    } else if (weight_type == DS4_METAL_TENSOR_Q4_0) {
        block_elems = 32u;
        block_bytes = 18u;
    } else {
        fprintf(stderr, "ds4: Metal quant kslice received unsupported type %u\n", weight_type);
        return 0;
    }
    if ((full_in_dim % block_elems) != 0 ||
        (k_off % block_elems) != 0 ||
        (k_cnt % block_elems) != 0) {
        fprintf(stderr, "ds4: Metal quant kslice dimensions are not block aligned\n");
        return 0;
    }

    @autoreleasepool {
        id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(x);
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out);
        if (!xbuf || !outbuf ||
            ds4_gpu_tensor_bytes(x) < (x_elem_off + k_cnt) * sizeof(float) ||
            ds4_gpu_tensor_bytes(out) < out_dim * sizeof(float)) {
            fprintf(stderr, "ds4: Metal quant kslice matmul received undersized buffers\n");
            return 0;
        }

        const uint64_t row_bytes = (full_in_dim / block_elems) * block_bytes;
        const uint64_t weight_bytes = out_dim * row_bytes;
        if (weight_offset > model_size || weight_bytes > model_size - weight_offset) {
            fprintf(stderr, "ds4: Metal quant kslice weights are outside the mapped model\n");
            return 0;
        }
        uint64_t inner = 0;
        id<MTLBuffer> wbuf = ds4_gpu_wrap_model_range(model_map, model_size,
                                                        weight_offset, weight_bytes, &inner);
        if (!wbuf) return 0;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        if (weight_type == DS4_METAL_TENSOR_Q4_K &&
            (k_cnt % 256u) == 0 &&
            getenv("DS4_METAL_DISABLE_Q4_MV_CLASSIC") == NULL) {
            const int16_t nsg = 2;
            id<MTLComputePipelineState> pipeline =
                ds4_gpu_get_mul_mv_ext_pipeline("kernel_mul_mv_q4_K_dense_f32", nsg, 8);
            if (pipeline) {
                ds4_gpu_q8_0_matvec_args args = {
                    .ne00 = (int32_t)k_cnt,
                    .ne01 = (int32_t)out_dim,
                    .ne02 = 1,
                    .nb00 = 1,
                    .nb01 = row_bytes,
                    .nb02 = row_bytes * out_dim,
                    .nb03 = row_bytes * out_dim,
                    .ne10 = (int32_t)k_cnt,
                    .ne11 = 1,
                    .ne12 = 1,
                    .nb10 = sizeof(float),
                    .nb11 = k_cnt * sizeof(float),
                    .nb12 = k_cnt * sizeof(float),
                    .nb13 = k_cnt * sizeof(float),
                    .ne0 = (int32_t)out_dim,
                    .ne1 = 1,
                    .nr0 = 2,
                    .r2 = 1,
                    .r3 = 1,
                };
                const uint64_t rows_ptg = (uint64_t)nsg * 2u;
                const uint64_t w_skip = (k_off / block_elems) * block_bytes;

                id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
                [enc setComputePipelineState:pipeline];
                [enc setBytes:&args length:sizeof(args) atIndex:0];
                [enc setBuffer:wbuf offset:(NSUInteger)(inner + w_skip) atIndex:1];
                [enc setBuffer:xbuf
                        offset:(NSUInteger)(ds4_gpu_tensor_offset(x) + x_elem_off * sizeof(float))
                       atIndex:2];
                [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(out) atIndex:3];
                [enc setThreadgroupMemoryLength:32 atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)out_dim + rows_ptg - 1u) / rows_ptg,
                                                      1,
                                                      1)
                     threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)nsg, 1)];
                ds4_gpu_end_compute_encoder(cb, enc);

                if (!ds4_gpu_finish_command_buffer(cb, owned, "Q4_K kslice matvec")) return 0;
                return 1;
            }
        }

        fprintf(stderr, "ds4: Metal quant kslice has no kernel for type %u\n",
                weight_type);
        return 0;
    }
}

static int ds4_gpu_attn_out_low_q8_groups(
        id<MTLCommandBuffer> cb, id<MTLBuffer> out_a_buf, uint64_t out_a_inner,
        uint64_t group_dim, uint64_t rank, uint32_t group0, uint32_t group_cnt,
        const ds4_gpu_tensor *heads, uint64_t heads_elem_off,
        ds4_gpu_tensor *low, uint64_t low_elem_off) {
    const uint64_t row_a_bytes = (group_dim / 32u) * 34u;
    const uint64_t a_group_bytes = rank * row_a_bytes;
    ds4_gpu_mul_mv_id_args args = {
        .nei0 = (int32_t)group_cnt,
        .nei1 = 1,
        .nbi1 = 0,
        .ne00 = (int32_t)group_dim,
        .ne01 = (int32_t)rank,
        .ne02 = (int32_t)group_cnt,
        .nb00 = 34,
        .nb01 = row_a_bytes,
        .nb02 = a_group_bytes,
        .ne10 = (int32_t)group_dim,
        .ne11 = (int32_t)group_cnt,
        .ne12 = 1,
        .ne13 = 1,
        .nb10 = sizeof(float),
        .nb11 = (uint64_t)group_dim * sizeof(float),
        .nb12 = (uint64_t)group_cnt * group_dim * sizeof(float),
        .ne0 = (int32_t)rank,
        .ne1 = (int32_t)group_cnt,
        .nb1 = (uint64_t)rank * sizeof(float),
        .nr0 = 2,
    };
    id<MTLComputePipelineState> pipeline =
        ds4_gpu_get_mul_mv_pipeline("kernel_core_attn_out_low_q8_0_f32", 4);
    return ds4_gpu_encode_attn_out_low_q8_direct(cb,
            pipeline,
            &args,
            out_a_buf,
            (NSUInteger)(out_a_inner + (uint64_t)group0 * a_group_bytes),
            ds4_gpu_tensor_buffer(heads),
            ds4_gpu_tensor_offset(heads) + (NSUInteger)(heads_elem_off * sizeof(float)),
            ds4_gpu_tensor_buffer(low),
            ds4_gpu_tensor_offset(low) + (NSUInteger)(low_elem_off * sizeof(float)),
            32u * 2u * sizeof(float),
            4,
            true);
}

int ds4_gpu_attention_output_q8_tp_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *low,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                out_a_offset,
        uint64_t                out_b_offset,
        uint64_t                group_dim,
        uint64_t                rank,
        uint32_t                n_groups_total,
        uint32_t                group0,
        uint32_t                group_cnt,
        uint64_t                out_dim,
        const ds4_gpu_tensor *heads) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !low || !heads || !model_map ||
        group_dim == 0 || rank == 0 || group_cnt == 0 ||
        group0 + group_cnt > n_groups_total ||
        (group_dim % 32u) != 0 || ((rank * group_cnt) % 32u) != 0 ||
        group_dim > UINT32_MAX || rank > UINT32_MAX || out_dim > UINT32_MAX) {
        return 0;
    }

    @autoreleasepool {
        const uint64_t low_dim_total = (uint64_t)n_groups_total * rank;
        const uint64_t row_a_bytes = (group_dim / 32u) * 34u;
        const uint64_t a_group_bytes = rank * row_a_bytes;
        const uint64_t out_a_bytes = (uint64_t)n_groups_total * a_group_bytes;
        if (out_a_offset > model_size || out_a_bytes > model_size - out_a_offset) {
            fprintf(stderr, "ds4: Metal TP attention output weights are outside the mapped model\n");
            return 0;
        }
        if (ds4_gpu_tensor_bytes(heads) < (uint64_t)group_cnt * group_dim * sizeof(float) ||
            ds4_gpu_tensor_bytes(low) < (uint64_t)group_cnt * rank * sizeof(float) ||
            ds4_gpu_tensor_bytes(out) < out_dim * sizeof(float)) {
            fprintf(stderr, "ds4: Metal TP attention output received undersized buffers\n");
            return 0;
        }

        uint64_t out_a_inner = 0;
        id<MTLBuffer> out_a_buf =
            ds4_gpu_wrap_model_range(model_map, model_size,
                                       out_a_offset, out_a_bytes, &out_a_inner);
        if (!out_a_buf) return 0;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb || owned) return 0;

        int ok = ds4_gpu_attn_out_low_q8_groups(cb, out_a_buf, out_a_inner,
                group_dim, rank, group0, group_cnt, heads, 0, low, 0);
        if (!ok) return 0;

        return ds4_gpu_matmul_q8_0_kslice_tensor(out, model_map, model_size,
                                                   out_b_offset,
                                                   low_dim_total,
                                                   (uint64_t)group0 * rank,
                                                   (uint64_t)group_cnt * rank,
                                                   out_dim, low, 0);
    }
}

int ds4_gpu_attention_output_q8_tp_heads_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *low,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              out_a_offset,
        uint64_t              out_b_offset,
        uint64_t              group_dim,
        uint64_t              rank,
        uint32_t              n_groups_total,
        uint32_t              group_heads,
        uint32_t              head0,
        uint32_t              n_heads,
        uint64_t              out_dim,
        const ds4_gpu_tensor *heads) {
    if (group_heads == 0 || n_heads == 0 || (group_dim % group_heads) != 0 ||
        head0 + n_heads > n_groups_total * group_heads) {
        return 0;
    }
    const uint32_t g_first = head0 / group_heads;
    const uint32_t g_end = (head0 + n_heads + group_heads - 1u) / group_heads;
    if ((head0 % group_heads) == 0 && (n_heads % group_heads) == 0) {
        return ds4_gpu_attention_output_q8_tp_tensor(out, low, model_map, model_size,
                out_a_offset, out_b_offset, group_dim, rank, n_groups_total,
                g_first, g_end - g_first, out_dim, heads);
    }
    if (!g_initialized && !ds4_gpu_init()) return 0;
    const uint64_t head_dim = group_dim / group_heads;
    const uint64_t row_a_bytes = (group_dim / 32u) * 34u;
    const uint64_t a_group_bytes = rank * row_a_bytes;
    const uint64_t out_a_bytes = (uint64_t)n_groups_total * a_group_bytes;
    if (!out || !low || !heads || !model_map || (group_dim % 32u) != 0 ||
        (head_dim % 32u) != 0 || ((rank * (g_end - g_first)) % 32u) != 0 ||
        out_a_offset > model_size || out_a_bytes > model_size - out_a_offset ||
        ds4_gpu_tensor_bytes(heads) < (uint64_t)n_heads * head_dim * sizeof(float) ||
        ds4_gpu_tensor_bytes(low) < (uint64_t)(g_end - g_first) * rank * sizeof(float)) {
        return 0;
    }
    const uint32_t full0 = (head0 + group_heads - 1u) / group_heads;
    const uint32_t full_end = (head0 + n_heads) / group_heads;
    @autoreleasepool {
        if (full_end > full0) {
            uint64_t out_a_inner = 0;
            id<MTLBuffer> out_a_buf = ds4_gpu_wrap_model_range(model_map, model_size,
                    out_a_offset, out_a_bytes, &out_a_inner);
            if (!out_a_buf) return 0;
            int owned = 0;
            id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
            if (!cb || owned) return 0;
            if (!ds4_gpu_attn_out_low_q8_groups(cb, out_a_buf, out_a_inner, group_dim, rank,
                    full0, full_end - full0, heads,
                    (uint64_t)(full0 * group_heads - head0) * head_dim,
                    low, (uint64_t)(full0 - g_first) * rank)) {
                return 0;
            }
        }
        for (uint32_t gi = g_first; gi < g_end; gi++) {
            if (gi >= full0 && gi < full_end) continue;
            const uint32_t lo = gi * group_heads > head0 ? gi * group_heads : head0;
            const uint32_t hi = (gi + 1u) * group_heads < head0 + n_heads ?
                (gi + 1u) * group_heads : head0 + n_heads;
            ds4_gpu_tensor *low_g = ds4_gpu_tensor_view(low,
                    (uint64_t)(gi - g_first) * rank * sizeof(float), rank * sizeof(float));
            const int ok = low_g && ds4_gpu_matmul_q8_0_kslice_tensor(low_g, model_map, model_size,
                    out_a_offset + (uint64_t)gi * a_group_bytes, group_dim,
                    (uint64_t)(lo - gi * group_heads) * head_dim,
                    (uint64_t)(hi - lo) * head_dim, rank,
                    heads, (uint64_t)(lo - head0) * head_dim);
            ds4_gpu_tensor_free(low_g);
            if (!ok) return 0;
        }
        return ds4_gpu_matmul_q8_0_kslice_tensor(out, model_map, model_size, out_b_offset,
                (uint64_t)n_groups_total * rank, (uint64_t)g_first * rank,
                (uint64_t)(g_end - g_first) * rank, out_dim, low, 0);
    }
}

static int ds4_gpu_attention_output_low_q8_impl(
        ds4_gpu_tensor       *low,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                out_a_offset,
        uint64_t                group_dim,
        uint64_t                rank,
        uint32_t                n_groups,
        const ds4_gpu_tensor *heads,
        uint32_t                n_rows) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!low || !heads || !model_map || group_dim == 0 || rank == 0 ||
        n_groups == 0 || group_dim > UINT32_MAX || rank > UINT32_MAX || n_rows == 0 ||
        (n_rows > 1u && ds4_gpu_store_bf16_wanted())) {
        return 0;
    }

    @autoreleasepool {
        const uint64_t low_dim = (uint64_t)n_groups * rank;
        if ((group_dim % 32u) != 0 || low_dim > UINT32_MAX) {
            fprintf(stderr, "ds4: Metal attention output low received invalid q8 dimensions\n");
            return 0;
        }

        const uint64_t row_a_bytes = (group_dim / 32u) * 34u;
        const uint64_t out_a_bytes = (uint64_t)n_groups * rank * row_a_bytes;
        if (out_a_offset > model_size || out_a_bytes > model_size - out_a_offset) {
            fprintf(stderr, "ds4: Metal attention output low weights are outside the mapped model\n");
            return 0;
        }

        const uint64_t heads_bytes = (uint64_t)n_rows * n_groups * group_dim * sizeof(float);
        const uint64_t low_bytes = (uint64_t)n_rows * low_dim * sizeof(float);
        if (ds4_gpu_tensor_bytes(heads) < heads_bytes ||
            ds4_gpu_tensor_bytes(low) < low_bytes) {
            fprintf(stderr, "ds4: Metal attention output low received undersized buffers\n");
            return 0;
        }

        uint64_t out_a_inner = 0;
        id<MTLBuffer> out_a_buf =
            ds4_gpu_wrap_model_range(model_map, model_size,
                                       out_a_offset, out_a_bytes,
                                       &out_a_inner);
        if (!out_a_buf) return 0;

        const bool had_batch = g_batch_cb != nil;
        if (!had_batch && ds4_gpu_begin_commands() == 0) return 0;

        bool ok = true;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb || owned) {
            ok = false;
        }

        if (ok) {
            ds4_gpu_mul_mv_id_args args = {
                .nei0 = (int32_t)n_groups,
                .nei1 = (int32_t)n_rows,
                .nbi1 = 0,
                .ne00 = (int32_t)group_dim,
                .ne01 = (int32_t)rank,
                .ne02 = (int32_t)n_groups,
                .nb00 = 34,
                .nb01 = row_a_bytes,
                .nb02 = (uint64_t)rank * row_a_bytes,
                .ne10 = (int32_t)group_dim,
                .ne11 = (int32_t)n_groups,
                .ne12 = 1,
                .ne13 = 1,
                .nb10 = sizeof(float),
                .nb11 = (uint64_t)group_dim * sizeof(float),
                .nb12 = (uint64_t)n_groups * group_dim * sizeof(float),
                .ne0 = (int32_t)rank,
                .ne1 = (int32_t)n_groups,
                .nb1 = (uint64_t)rank * sizeof(float),
                .nr0 = 2,
            };
            if (n_rows > 1u) {
                id<MTLComputePipelineState> pipeline =
                    ds4_gpu_get_mul_mv_pipeline("kernel_core_attn_out_low_q8_0_f32_rows", 4);
                ok = pipeline != nil;
                if (ok) {
                    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
                    [enc setComputePipelineState:pipeline];
                    [enc setBytes:&args length:sizeof(args) atIndex:0];
                    [enc setBuffer:out_a_buf offset:(NSUInteger)out_a_inner atIndex:1];
                    [enc setBuffer:ds4_gpu_tensor_buffer(heads) offset:ds4_gpu_tensor_offset(heads) atIndex:2];
                    [enc setBuffer:ds4_gpu_tensor_buffer(low) offset:ds4_gpu_tensor_offset(low) atIndex:3];
                    [enc setThreadgroupMemoryLength:32u * 2u * sizeof(float) atIndex:0];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_rows,
                                                          ((NSUInteger)rank + 1u) / 2u,
                                                          (NSUInteger)n_groups)
                         threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                    ds4_gpu_end_compute_encoder(cb, enc);
                }
            } else {
                id<MTLComputePipelineState> rounding = ds4_gpu_store_bf16_wanted() ?
                    ds4_gpu_get_mul_mv_pipeline("kernel_core_attn_out_low_q8_0_f32_rbf16", 4) : nil;
                id<MTLComputePipelineState> pipeline = rounding ? rounding :
                    ds4_gpu_get_mul_mv_pipeline("kernel_core_attn_out_low_q8_0_f32", 4);
                ok = ds4_gpu_encode_attn_out_low_q8_direct(cb,
                                                             pipeline,
                                                             &args,
                                                             out_a_buf,
                                                             (NSUInteger)out_a_inner,
                                                             ds4_gpu_tensor_buffer(heads),
                                                             ds4_gpu_tensor_offset(heads),
                                                             ds4_gpu_tensor_buffer(low),
                                                             ds4_gpu_tensor_offset(low),
                                                             32u * 2u * sizeof(float),
                                                             4,
                                                             true) != 0;
                if (ok && rounding) ds4_gpu_store_bf16_took();
            }
        }

        if (!had_batch) {
            ok = ds4_gpu_end_commands() != 0 && ok;
        }
        return ok ? 1 : 0;
    }
}

int ds4_gpu_attention_output_low_q8_tensor(
        ds4_gpu_tensor       *low,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                out_a_offset,
        uint64_t                group_dim,
        uint64_t                rank,
        uint32_t                n_groups,
        const ds4_gpu_tensor *heads) {
    return ds4_gpu_attention_output_low_q8_impl(low, model_map, model_size, out_a_offset,
                                                group_dim, rank, n_groups, heads, 1);
}

int ds4_gpu_attention_output_low_q8_decode_rows_tensor(
        ds4_gpu_tensor       *low,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                out_a_offset,
        uint64_t                group_dim,
        uint64_t                rank,
        uint32_t                n_groups,
        const ds4_gpu_tensor *heads,
        uint32_t                n_rows) {
    return ds4_gpu_attention_output_low_q8_impl(low, model_map, model_size, out_a_offset,
                                                group_dim, rank, n_groups, heads, n_rows);
}

typedef struct {
    uint32_t k;
    uint32_t n;
    uint32_t m;
    uint32_t groups;
} ds4_gpu_affine_q4_lane_args;

static ds4_gpu_mv_dispatch ds4_gpu_make_q8_0_mv_dispatch(void) {
    const uint64_t default_nsg = 4u;
    const int16_t nsg = g_q8_mv_nsg_forced > 0 ? (int16_t)g_q8_mv_nsg_forced :
        (int16_t)ds4_gpu_env_u64("DS4_METAL_Q8_MV_NSG", default_nsg, 1u, 8u);
    return (ds4_gpu_mv_dispatch) {
        .function_name = "kernel_mul_mv_q8_0_f32",
        .nsg = nsg,
        .nr0 = 2,
        .smem = 32u * 2u * sizeof(float),
    };
}

static int16_t ds4_gpu_q8_0_mv_nsg_for_k(int16_t nsg, uint64_t in_dim) {
    if (in_dim <= 256u && getenv("DS4_METAL_DISABLE_Q8_MV_SMALL_K") == NULL) return 1;
    return nsg;
}

static int16_t ds4_gpu_q8_0_mv_nsg_for_shape(int16_t nsg, uint64_t in_dim, uint64_t out_dim) {
    if (out_dim > 65536u) {
        const uint64_t ov = ds4_gpu_env_u64("DS4_METAL_Q8_HEAD_NSG", 0u, 0u, 8u);
        if (ov == 1u || ov == 2u || ov == 4u || ov == 8u) {
            nsg = (int16_t)ov;
        } else if (getenv("DS4_METAL_DISABLE_Q8_HEAD_NSG_FIT") == NULL) {
            const uint64_t nb = in_dim / 32u;
            nsg = (nb % 16u == 0u) ? 2 : 4;
        } else {
            nsg = 8;
        }
    }
    return ds4_gpu_q8_0_mv_nsg_for_k(nsg, in_dim);
}

static bool ds4_gpu_plain_mv_single_row(uint64_t out_dim) {
    const uint64_t override = ds4_gpu_env_u64("DS4_METAL_PLAIN_MV_NR0", 0u, 0u, 2u);
    if (override) return override == 1u;
    return out_dim <= 1024u && ds4_gpu_device_is_m5_apple_silicon();
}

static bool ds4_gpu_f32_mv_wide(ds4_gpu_mv_dispatch *d, uint64_t in_dim, uint64_t out_dim) {
    if (ds4_gpu_env_u64("DS4_METAL_PLAIN_MV_NR0", 0u, 0u, 2u) != 0u || in_dim < 2048u || (in_dim % 4u) != 0 ||
        out_dim < 1024u || out_dim > 1024u || (out_dim % 4u) != 0 || !ds4_gpu_device_is_m5_apple_silicon())
        return false;
    const int16_t cap = (int16_t)((in_dim / 32u + 15u) / 16u);
    d->nr0 = 4;
    if (d->nsg > cap) d->nsg = cap;
    d->smem = 32u * 4u * sizeof(float);
    return true;
}

static int16_t ds4_gpu_f16_mv_nr0(uint64_t in_dim, uint64_t out_dim, int16_t plain_nr0) {
    if (ds4_gpu_plain_mv_single_row(out_dim)) return 1;
    if (!g_quality_mode && (out_dim == 512u || out_dim == 1024u) && in_dim >= 4096u) return 4;
    return plain_nr0;
}

static ds4_gpu_mv_dispatch ds4_gpu_make_plain_mv_dispatch(
        uint64_t in_dim,
        int      f32_weights) {
    if (in_dim < 32) {
        return (ds4_gpu_mv_dispatch) {
            .function_name = f32_weights ? "kernel_mul_mv_f32_f32_short" : "kernel_mul_mv_f16_f32_short",
            .nsg = 1,
            .nr0 = 32,
            .smem = 0,
        };
    }

    const int16_t nsg = (int16_t)((in_dim + 127u) / 128u > 8u ? 8u : (in_dim + 127u) / 128u);
    const int use_4 = (in_dim % 4u) == 0;
    return (ds4_gpu_mv_dispatch) {
        .function_name = f32_weights
            ? (use_4 ? "kernel_mul_mv_f32_f32_4" : "kernel_mul_mv_f32_f32")
            : (use_4 ? "kernel_mul_mv_f16_f32_4" : "kernel_mul_mv_f16_f32"),
        .nsg = nsg,
        .nr0 = 2,
        .smem = 32u * 2u * sizeof(float),
    };
}

static int16_t ds4_gpu_mv_ext_nsg(void) {
    return (int16_t)ds4_gpu_env_u64("DS4_METAL_MV_EXT_NSG", 2u, 1u, 8u);
}

static const char *ds4_gpu_mv_ext_name(int q8, int16_t r1ptg) {
    if (q8) {
        switch (r1ptg) {
        case 2: return "kernel_mul_mv_ext_q8_0_f32_r1_2";
        case 3: return "kernel_mul_mv_ext_q8_0_f32_r1_3";
        case 4: return "kernel_mul_mv_ext_q8_0_f32_r1_4";
        case 5: return "kernel_mul_mv_ext_q8_0_f32_r1_5";
        default: return NULL;
        }
    }

    switch (r1ptg) {
    case 2: return "kernel_mul_mv_ext_f16_f32_r1_2";
    case 3: return "kernel_mul_mv_ext_f16_f32_r1_3";
    case 4: return "kernel_mul_mv_ext_f16_f32_r1_4";
    case 5: return "kernel_mul_mv_ext_f16_f32_r1_5";
    default: return NULL;
    }
}

static const char *ds4_gpu_mv_ext_f32_name(int16_t r1ptg) {
    switch (r1ptg) {
    case 2: return "kernel_mul_mv_ext_f32_f32_r1_2";
    case 3: return "kernel_mul_mv_ext_f32_f32_r1_3";
    case 4: return "kernel_mul_mv_ext_f32_f32_r1_4";
    case 5: return "kernel_mul_mv_ext_f32_f32_r1_5";
    default: return NULL;
    }
}

static const char *ds4_gpu_mv_ext_q8_pair_swiglu_name(int16_t r1ptg) {
    switch (r1ptg) {
    case 2: return "kernel_mul_mv_ext_q8_0_pair_swiglu_f32_r1_2";
    case 3: return "kernel_mul_mv_ext_q8_0_pair_swiglu_f32_r1_3";
    case 4: return "kernel_mul_mv_ext_q8_0_pair_swiglu_f32_r1_4";
    case 5: return "kernel_mul_mv_ext_q8_0_pair_swiglu_f32_r1_5";
    default: return NULL;
    }
}

static int ds4_gpu_parallel_ffn_start_range(
        ds4_gpu_tensor       *gate,
        ds4_gpu_tensor       *up,
        ds4_gpu_tensor       *mid,
        ds4_gpu_tensor       *shared_out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              gate_offset,
        uint64_t              up_offset,
        uint64_t              down_offset,
        uint32_t              model_dim,
        uint32_t              shared_dim,
        uint32_t              shared_lane_offset,
        uint32_t              shared_lane_count,
        const ds4_gpu_tensor *x,
        float                 clamp) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!g_batch_cb || g_parallel_q8_pending || g_batch_encoder_concurrent ||
        !gate || !up || !mid || !shared_out || !x || !model_map ||
        model_dim == 0 || shared_dim == 0 || shared_lane_count == 0 ||
        shared_lane_offset > shared_dim ||
        shared_lane_count > shared_dim - shared_lane_offset ||
        (model_dim & 31u) != 0 || (shared_dim & 31u) != 0 ||
        (shared_lane_offset & 31u) != 0 ||
        (shared_lane_count & 31u) != 0 ||
        !isfinite(clamp) || clamp < 0.0f) {
        return 0;
    }

    id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(x);
    id<MTLBuffer> gatebuf = ds4_gpu_tensor_buffer(gate);
    id<MTLBuffer> upbuf = ds4_gpu_tensor_buffer(up);
    id<MTLBuffer> midbuf = ds4_gpu_tensor_buffer(mid);
    id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(shared_out);
    if (!xbuf || !gatebuf || !upbuf || !midbuf || !outbuf ||
        ds4_gpu_tensor_bytes(x) < (uint64_t)model_dim * sizeof(float) ||
        ds4_gpu_tensor_bytes(gate) < (uint64_t)shared_lane_count * sizeof(float) ||
        ds4_gpu_tensor_bytes(up) < (uint64_t)shared_lane_count * sizeof(float) ||
        ds4_gpu_tensor_bytes(mid) < (uint64_t)shared_lane_count * sizeof(float) ||
        ds4_gpu_tensor_bytes(shared_out) < (uint64_t)model_dim * sizeof(float)) {
        return 0;
    }

    const uint64_t gate_row_bytes = ((uint64_t)model_dim / 32u) * 34u;
    const uint64_t gate_weight_bytes =
        (uint64_t)shared_lane_count * gate_row_bytes;
    const uint64_t gate_lane_bytes =
        (uint64_t)shared_lane_offset * gate_row_bytes;
    const uint64_t down_row_bytes = ((uint64_t)shared_dim / 32u) * 34u;
    const uint64_t down_weight_bytes = (uint64_t)model_dim * down_row_bytes;
    if (gate_offset > model_size || gate_lane_bytes > model_size - gate_offset ||
        gate_weight_bytes > model_size - gate_offset - gate_lane_bytes ||
        up_offset > model_size || gate_lane_bytes > model_size - up_offset ||
        gate_weight_bytes > model_size - up_offset - gate_lane_bytes ||
        down_offset > model_size || down_weight_bytes > model_size - down_offset) {
        return 0;
    }

    uint64_t gate_inner = 0, up_inner = 0, down_inner = 0;
    id<MTLBuffer> gate_wbuf = ds4_gpu_wrap_model_range(
        model_map, model_size, gate_offset + gate_lane_bytes,
        gate_weight_bytes, &gate_inner);
    id<MTLBuffer> up_wbuf = ds4_gpu_wrap_model_range(
        model_map, model_size, up_offset + gate_lane_bytes,
        gate_weight_bytes, &up_inner);
    id<MTLBuffer> down_wbuf = ds4_gpu_wrap_model_range(
        model_map, model_size, down_offset, down_weight_bytes, &down_inner);
    if (!gate_wbuf || !up_wbuf || !down_wbuf) return 0;

    ds4_gpu_mv_dispatch gate_dispatch = ds4_gpu_make_q8_0_mv_dispatch();
    const char *gate_fn = "kernel_core_shared_gate_up_swiglu_q8_0";
    id<MTLComputePipelineState> gate_pipeline =
        ds4_gpu_get_mul_mv_pipeline(gate_fn, gate_dispatch.nsg);
    const NSUInteger down_nsg = (NSUInteger)gate_dispatch.nsg;
    id<MTLComputePipelineState> down_pipeline =
        ds4_gpu_get_mul_mv_pipeline("kernel_mul_mv_q8_0_f32", (int)down_nsg);
    if (!gate_pipeline || !down_pipeline ||
        down_pipeline.maxTotalThreadsPerThreadgroup < 32u * down_nsg) {
        return 0;
    }

    ds4_gpu_close_batch_encoder();
    g_batch_encoder_concurrent = YES;

    g_parallel_gate_up_pipeline = gate_pipeline;
    g_parallel_gate_weight = gate_wbuf;
    g_parallel_up_weight = up_wbuf;
    g_parallel_gate_x = xbuf;
    g_parallel_gate_out = gatebuf;
    g_parallel_up_out = upbuf;
    g_parallel_mid_out = midbuf;
    g_parallel_gate_weight_offset = (NSUInteger)gate_inner;
    g_parallel_up_weight_offset = (NSUInteger)up_inner;
    g_parallel_gate_x_offset = ds4_gpu_tensor_offset(x);
    g_parallel_gate_out_offset = ds4_gpu_tensor_offset(gate);
    g_parallel_up_out_offset = ds4_gpu_tensor_offset(up);
    g_parallel_mid_out_offset = ds4_gpu_tensor_offset(mid);
    g_parallel_gate_up_args =
        ds4_gpu_make_q8_0_mv_args(model_dim, shared_lane_count);
    g_parallel_gate_up_args.nr0 = gate_dispatch.nr0;
    g_parallel_gate_up_clamp = clamp;
    g_parallel_gate_up_nsg = gate_dispatch.nsg;
    g_parallel_gate_up_nr0 = gate_dispatch.nr0;
    g_parallel_gate_up_smem = gate_dispatch.smem;

    g_parallel_q8_pipeline = down_pipeline;
    g_parallel_q8_nsg = down_nsg;
    g_parallel_q8_weight = down_wbuf;
    g_parallel_q8_x = midbuf;
    g_parallel_q8_out = outbuf;
    g_parallel_q8_weight_offset =
        (NSUInteger)(down_inner +
                     ((uint64_t)shared_lane_offset / 32u) * 34u);
    g_parallel_q8_x_offset = ds4_gpu_tensor_offset(mid);
    g_parallel_q8_out_offset = ds4_gpu_tensor_offset(shared_out);
    g_parallel_q8_args =
        ds4_gpu_make_q8_0_mv_args(shared_dim, model_dim);
    g_parallel_q8_args.ne00 = (int32_t)shared_lane_count;
    g_parallel_q8_args.ne10 = (int32_t)shared_lane_count;
    g_parallel_q8_args.nr0 = 2;

    g_parallel_ffn_mode = 2;
    g_parallel_ffn_stage = 0;
    g_parallel_q8_pending = YES;
    g_parallel_q8_encoded = NO;
    return 1;
}

int ds4_gpu_parallel_ffn_start(
        ds4_gpu_tensor       *gate,
        ds4_gpu_tensor       *up,
        ds4_gpu_tensor       *mid,
        ds4_gpu_tensor       *shared_out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              gate_offset,
        uint64_t              up_offset,
        uint64_t              down_offset,
        uint32_t              model_dim,
        uint32_t              shared_dim,
        const ds4_gpu_tensor *x,
        float                 clamp) {
    return ds4_gpu_parallel_ffn_start_range(
        gate, up, mid, shared_out, model_map, model_size,
        gate_offset, up_offset, down_offset, model_dim, shared_dim,
        0, shared_dim, x, clamp);
}

int ds4_gpu_parallel_ffn_start_sliced(
        ds4_gpu_tensor       *gate,
        ds4_gpu_tensor       *up,
        ds4_gpu_tensor       *mid,
        ds4_gpu_tensor       *shared_out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              gate_offset,
        uint64_t              up_offset,
        uint64_t              down_offset,
        uint32_t              model_dim,
        uint32_t              shared_dim,
        uint32_t              shared_lane_offset,
        uint32_t              shared_lane_count,
        const ds4_gpu_tensor *x,
        float                 clamp) {
    return ds4_gpu_parallel_ffn_start_range(
        gate, up, mid, shared_out, model_map, model_size,
        gate_offset, up_offset, down_offset, model_dim, shared_dim,
        shared_lane_offset, shared_lane_count, x, clamp);
}

typedef struct {
    uint32_t rows;
    uint32_t dst_stride;
} ds4_gpu_mv_rows_args;

enum { DS4_GPU_Q8_ROWS_OUTPUTS = 4 };

typedef struct {
    const char *device;
    uint32_t rows, min_in, min_out;
} ds4_gpu_q8_rows_win;

static const ds4_gpu_q8_rows_win ds4_gpu_q8_rows_wins[] = {
    {"M5 Max", 4u, 20480u, 0u},
    {"M5 Max", 8u, 8192u, 0u},
    {"M5 Max", 8u, 4096u, 120832u},
    {"M5 Ultra", 8u, 12288u, 0u},
    {"M5 Ultra", 8u, 8192u, 4096u},
    {"M5 Ultra", 8u, 4096u, 120832u},
};

static bool ds4_gpu_q8_rows_forced(void) {
    return (g_test_flags & DS4_GPU_TEST_Q8_ROWS_EVERY_SHAPE) != 0u;
}

static bool ds4_gpu_q8_rows_wins_at(uint64_t n_rows, uint64_t in_dim, uint64_t out_dim) {
    if (ds4_gpu_q8_rows_forced()) return true;
    for (size_t i = 0; i < sizeof(ds4_gpu_q8_rows_wins) / sizeof(ds4_gpu_q8_rows_wins[0]); i++) {
        const ds4_gpu_q8_rows_win *w = &ds4_gpu_q8_rows_wins[i];
        if (n_rows == w->rows && in_dim >= w->min_in && out_dim >= w->min_out &&
            ds4_gpu_device_name_contains(w->device)) return true;
    }
    return false;
}

typedef struct {
    const char *device;
    uint32_t in, out;
    const char *form;
} ds4_gpu_q8_exact_rows_pick;

static const ds4_gpu_q8_exact_rows_pick ds4_gpu_q8_exact_rows_picks[] = {
    {"M5 Ultra", 4096u, 8192u, "ttttttt"},
    {"M5 Ultra", 8192u, 4096u, "ttttttr"},
    {"M5 Ultra", 4096u, 1536u, "-tttttt"},
    {"M5 Ultra", 1536u, 16384u, "ttttttt"},
    {"M5 Ultra", 4096u, 512u, "--ttt-t"},
    {"M5 Ultra", 16384u, 4096u, "tttrrr-"},
    {"M5 Ultra", 4096u, 12288u, "ttttttt"},
    {"M5 Ultra", 12288u, 4096u, "ttttrr-"},
    {"M5 Ultra", 4096u, 2048u, "ttttttt"},
    {"M5 Ultra", 2048u, 4096u, "ttttttt"},
    {"M5 Ultra", 4096u, 154880u, "ttttrr-"},
    {"M5 Ultra", 4096u, 4096u, "ttttttt"},
    {"M5 Ultra", 4096u, 1024u, "ttttttt"},
    {"M5 Ultra", 20480u, 4096u, "tttrrr-"},
    {"M5 Ultra", 1024u, 32768u, "ttttttt"},
    {"M5 Ultra", 4096u, 129280u, "ttttrr-"},
    {"M5 Ultra", 5120u, 512u, "-tttttt"},
    {"M5 Ultra", 8192u, 5120u, "ttttttr"},
    {"M5 Ultra", 5120u, 1280u, "-tttttt"},
    {"M5 Ultra", 1280u, 32768u, "ttttttt"},
    {"M5 Ultra", 2304u, 5120u, "ttttttt"},
    {"M5 Ultra", 5120u, 2304u, "ttttttr"},
    {"M5 Ultra", 5120u, 129280u, "tttrrr-"},
    {"M5 Ultra", 8192u, 8192u, "tttttr-"},
    {"M5 Ultra", 8192u, 1024u, "ttttttt"},
    {"M5 Ultra", 8192u, 202048u, "trrrrr-"},
    {"M5 Ultra", 2560u, 248320u, "ttttttt"},
    {"M5 Ultra", 3072u, 120832u, "ttttttt"},
    {"M5 Ultra", 16384u, 3072u, "tttrrr-"},
    {"M5 Ultra", 8192u, 3072u, "ttttttr"},
    {"M5 Max", 4096u, 8192u, "ttttttt"},
    {"M5 Max", 8192u, 4096u, "tttttr-"},
    {"M5 Max", 4096u, 1536u, "ttttttt"},
    {"M5 Max", 1536u, 16384u, "ttttttt"},
    {"M5 Max", 4096u, 512u, "-tttttt"},
    {"M5 Max", 16384u, 4096u, "ttrrrr-"},
    {"M5 Max", 4096u, 12288u, "ttttttt"},
    {"M5 Max", 12288u, 4096u, "tttrrr-"},
    {"M5 Max", 4096u, 2048u, "ttttttt"},
    {"M5 Max", 2048u, 4096u, "ttttttt"},
    {"M5 Max", 4096u, 154880u, "ttttrr-"},
    {"M5 Max", 4096u, 4096u, "ttttttt"},
    {"M5 Max", 4096u, 1024u, "ttttrrr"},
    {"M5 Max", 20480u, 4096u, "tt-rrr-"},
    {"M5 Max", 4096u, 256u, "-----tt"},
    {"M5 Max", 1024u, 32768u, "tttttrr"},
    {"M5 Max", 4096u, 129280u, "tttrrr-"},
    {"M5 Max", 5120u, 512u, "-tttttt"},
    {"M5 Max", 8192u, 5120u, "ttttrr-"},
    {"M5 Max", 5120u, 1280u, "ttttttt"},
    {"M5 Max", 1280u, 32768u, "ttttttt"},
    {"M5 Max", 2304u, 5120u, "ttttttt"},
    {"M5 Max", 5120u, 2304u, "ttttttt"},
    {"M5 Max", 5120u, 129280u, "tttrrr-"},
    {"M5 Max", 8192u, 8192u, "ttttrr-"},
    {"M5 Max", 8192u, 1024u, "tttrrr-"},
    {"M5 Max", 8192u, 202048u, "trrrrr-"},
    {"M5 Max", 2560u, 248320u, "ttttttt"},
    {"M5 Max", 2560u, 12288u, "ttttttt"},
    {"M5 Max", 2560u, 10240u, "ttttttt"},
    {"M5 Max", 2560u, 6144u, "ttttttt"},
    {"M5 Max", 6144u, 2560u, "ttttttt"},
    {"M5 Max", 2560u, 2560u, "ttttttt"},
    {"M5 Max", 5120u, 2560u, "ttttttt"},
    {"M5 Max", 2560u, 640u, "ttttttt"},
    {"M5 Max", 640u, 2560u, "ttttttt"},
    {"M5 Max", 2560u, 512u, "-tttttt"},
    {"M5 Max", 2560u, 128u, "-t-----"},
    {"M5 Max", 3072u, 120832u, "ttttttt"},
    {"M5 Max", 16384u, 3072u, "ttrrrr-"},
    {"M5 Max", 8192u, 3072u, "tttttr-"},
    {"M5 Max", 3072u, 16384u, "ttttttt"},
    {"M5 Max", 3072u, 8192u, "ttttttt"},
    {"M5 Max", 1024u, 16384u, "ttttttt"},
    {"M5 Max", 1024u, 8192u, "ttttttt"},
    {"M5 Max", 3072u, 1536u, "ttttttt"},
    {"M5 Max", 1536u, 3072u, "ttttttt"},
};

static char ds4_gpu_q8_exact_rows_form(uint32_t n_rows, uint64_t in_dim, uint64_t out_dim, bool table,
                                       bool *measured) {
    const char main_form = ds4_gpu_q8_rows_wins_at(n_rows, in_dim, out_dim) ? 'r' : 'g';
    *measured = false;
    if (!table || getenv("DS4_METAL_DISABLE_Q8_EXACT_ROWS_TABLE") != NULL || ds4_gpu_q8_rows_forced())
        return main_form;
    for (size_t i = 0; i < sizeof(ds4_gpu_q8_exact_rows_picks) / sizeof(ds4_gpu_q8_exact_rows_picks[0]); i++) {
        const ds4_gpu_q8_exact_rows_pick *p = &ds4_gpu_q8_exact_rows_picks[i];
        if (p->in != in_dim || p->out != out_dim || !ds4_gpu_device_name_contains(p->device)) continue;
        const char form = p->form[n_rows - 2u];
        if (form == '-' || (form == 't' && !ds4_gpu_matmul_q8_0_rows_read_weights_once(n_rows))) return main_form;
        *measured = true;
        return form;
    }
    if (main_form == 'g' && ds4_gpu_matmul_q8_0_rows_read_weights_once(n_rows) &&
        getenv("DS4_METAL_DISABLE_Q8_EXACT_ROWS_DEFAULT_TOK") == NULL)
        return 't';
    return main_form;
}

static void ds4_gpu_q8_exact_rows_say(char form, bool measured, uint32_t n_rows, uint64_t in_dim, uint64_t out_dim) {
    static uint64_t said[64];
    static size_t n_said;
    const uint64_t key = in_dim << 32 | out_dim;
    for (size_t i = 0; i < n_said; i++) if (said[i] == key) return;
    if (n_said == sizeof(said) / sizeof(said[0])) return;
    said[n_said++] = key;
    fprintf(stderr, "ds4: Q8_0 exact rows: %llu->%llu first took the %s kernel at %u rows (%s)\n",
            (unsigned long long)in_dim, (unsigned long long)out_dim,
            form == 't' ? "multi-token" : form == 'r' ? "rows" : "grid", (unsigned)n_rows,
            measured ? "measured table" : "main's choice");
}

static id<MTLComputePipelineState> ds4_gpu_q8_rows_pipeline(bool wins, int16_t nsg, bool rounding) {
    if (getenv("DS4_METAL_DISABLE_Q8_ROWS_REGS") != NULL || !wins) return nil;
    id<MTLComputePipelineState> pipeline =
        ds4_gpu_get_mul_mv_pipeline(rounding ? "kernel_mul_mv_q8_0_f32_rows_rbf16" : "kernel_mul_mv_q8_0_f32_rows", nsg);
    return pipeline && 32u * (NSUInteger)nsg <= pipeline.maxTotalThreadsPerThreadgroup ? pipeline : nil;
}

static void ds4_gpu_encode_q8_0_mv_rows(
        id<MTLCommandBuffer>             cb,
        id<MTLComputePipelineState>      pipeline,
        ds4_gpu_q8_0_matvec_args         args,
        int16_t                          nsg,
        bool                             rounding,
        uint64_t                         n_rows,
        uint64_t                         dst_stride,
        id<MTLBuffer>                    wbuf,
        NSUInteger                       w_off,
        id<MTLBuffer>                    xbuf,
        NSUInteger                       x_off,
        id<MTLBuffer>                    outbuf,
        NSUInteger                       out_off) {
    const ds4_gpu_mv_rows_args rows_args = { .rows = (uint32_t)n_rows, .dst_stride = (uint32_t)dst_stride };
    const NSUInteger rmax = 8u;
    const NSUInteger nr0 = DS4_GPU_Q8_ROWS_OUTPUTS;
    NSUInteger cohorts = 1u;
    if (nsg == 2 && args.ne01 > 65536 &&
        ((n_rows >= 8u && args.ne00 >= 8192) || (n_rows >= 13u && args.ne00 >= 4096)) &&
        getenv("DS4_METAL_DISABLE_Q8_ROWS_COHORT") == NULL) {
        const char *cfn = rounding ? "kernel_mul_mv_q8_0_f32_rows_c4_rbf16" : "kernel_mul_mv_q8_0_f32_rows_c4";
        id<MTLComputePipelineState> cp = ds4_gpu_get_mul_mv_pipeline(cfn, nsg);
        if (cp && 32u * (NSUInteger)nsg * 4u <= cp.maxTotalThreadsPerThreadgroup) {
            pipeline = cp;
            cohorts = 4u;
        }
    } else if (nsg == 2 && args.ne01 > 65536 && (n_rows % 8u) == 0u &&
               getenv("DS4_METAL_DISABLE_Q8_ROWS_PACKED") == NULL) {
        const char *pfn = rounding ? "kernel_mul_mv_q8_0_f32_rows_p4_rbf16" : "kernel_mul_mv_q8_0_f32_rows_p4";
        id<MTLComputePipelineState> pp = ds4_gpu_get_mul_mv_pipeline(pfn, nsg);
        if (pp && 32u * (NSUInteger)nsg <= pp.maxTotalThreadsPerThreadgroup) {
            pipeline = pp;
        }
    }
    args.nr0 = (int32_t)nr0;
    const NSUInteger outs_tg = nr0 * cohorts;
    const NSUInteger smem_red = cohorts * 32u * rmax * nr0 * sizeof(float);
    const NSUInteger smem_y = cohorts > 1u ? 8u * (NSUInteger)nsg * 32u * 8u * sizeof(float) : 0u;
    const NSUInteger smem = smem_red > smem_y ? smem_red : smem_y;
    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    if (rounding) ds4_gpu_store_bf16_took();
    [enc setComputePipelineState:pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBytes:&rows_args length:sizeof(rows_args) atIndex:1];
    [enc setBuffer:wbuf offset:w_off atIndex:2];
    [enc setBuffer:xbuf offset:x_off atIndex:3];
    [enc setBuffer:outbuf offset:out_off atIndex:4];
    [enc setThreadgroupMemoryLength:smem atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)args.ne01 + outs_tg - 1u) / outs_tg,
                                          (NSUInteger)((n_rows + rmax - 1u) / rmax), 1)
         threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)nsg * cohorts, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    static bool said;
    if (!said) {
        said = true;
        fprintf(stderr, "ds4: Q8_0 rows: %llu rows of %d->%d in the rows kernel\n",
                (unsigned long long)n_rows, args.ne00, args.ne01);
    }
}

static int ds4_gpu_matmul_q8_0_legacy_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        uint64_t                row_stride,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok,
        bool                    prefer_decode_mpp,
        bool                    prefill_default) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if ((in_dim & 31u) != 0 ||
        in_dim > UINT32_MAX || out_dim > UINT32_MAX || n_tok > UINT32_MAX) {
        return 0;
    }

    @autoreleasepool {
        id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(x);
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out);
        const uint64_t x_bytes = n_tok * in_dim * sizeof(float);
        const uint64_t out_bytes = n_tok * out_dim * sizeof(float);
        if (!xbuf || !outbuf ||
            ds4_gpu_tensor_bytes(x) < x_bytes ||
            ds4_gpu_tensor_bytes(out) < out_bytes) {
            fprintf(stderr, "ds4: Metal Q8_0 tensor matmul received undersized activation buffers\n");
            return 0;
        }

        const uint64_t blocks = in_dim / 32;
        const uint64_t row_bytes = row_stride ? row_stride : blocks * 34;
        if (row_bytes < blocks * 34) return 0;
        const uint64_t weight_bytes = out_dim ? (out_dim - 1u) * row_bytes + blocks * 34 : 0;
        if (weight_offset > model_size || weight_bytes > model_size - weight_offset) {
            fprintf(stderr, "ds4: Metal Q8_0 tensor matmul range is outside the mapped model\n");
            return 0;
        }

        uint64_t inner_offset = 0;
        id<MTLBuffer> wbuf = ds4_gpu_wrap_model_range(model_map,
                                                      model_size,
                                                      weight_offset,
                                                      weight_bytes,
                                                      &inner_offset);
        if (!wbuf) {
            return 0;
        }

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        if (n_tok == 1) {
            if (ds4_gpu_mpp_available() &&
                prefer_decode_mpp &&
                (in_dim % 64u) == 0) {
                const char *nax_fn = "kernel_mul_mm_q8_0_f32_nax_direct_rhs";
                id<MTLComputePipelineState> mpp_pipeline =
                    ds4_gpu_get_mul_mm_pipeline(nax_fn, false, false);
                if (mpp_pipeline) {
                    ds4_gpu_mul_mm_args args =
                        ds4_gpu_make_mm_args(in_dim, out_dim, n_tok, row_bytes);

                    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
                    [enc setComputePipelineState:mpp_pipeline];
                    [enc setBytes:&args length:sizeof(args) atIndex:0];
                    [enc setBuffer:wbuf offset:(NSUInteger)inner_offset atIndex:1];
                    [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(x) atIndex:2];
                    [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(out) atIndex:3];
                    [enc setThreadgroupMemoryLength:2u * 64u * 32u * sizeof(uint16_t) atIndex:0];
                    [enc dispatchThreadgroups:MTLSizeMake(1u,
                                                          ((NSUInteger)out_dim + 63u) / 64u,
                                                          1u)
                         threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    ds4_gpu_end_compute_encoder(cb, enc);

                    if (!ds4_gpu_finish_command_buffer(cb, owned, "Q8_0 decode MPP matmul")) {
                        return 0;
                    }
                    return 1;
                }
                ds4_gpu_warn_mpp_fallback();
            }

            ds4_gpu_q8_0_matvec_args mv_args = ds4_gpu_make_q8_0_mv_args(in_dim, out_dim);
            mv_args.nb01 = row_bytes;
            ds4_gpu_mv_dispatch mv_dispatch = ds4_gpu_make_q8_0_mv_dispatch();
            mv_dispatch.nsg = ds4_gpu_q8_0_mv_nsg_for_shape(mv_dispatch.nsg, in_dim, out_dim);
            mv_args.nr0 = mv_dispatch.nr0;
            id<MTLComputePipelineState> rounding = ds4_gpu_store_bf16_wanted() ?
                ds4_gpu_get_mul_mv_pipeline("kernel_mul_mv_q8_0_f32_rbf16", mv_dispatch.nsg) : nil;
            id<MTLComputePipelineState> pipeline = rounding ? rounding :
                ds4_gpu_get_mul_mv_pipeline(mv_dispatch.function_name, mv_dispatch.nsg);
            if (!pipeline) return 0;

            id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
            if (rounding) ds4_gpu_store_bf16_took();
            [enc setComputePipelineState:pipeline];
            [enc setBytes:&mv_args length:sizeof(mv_args) atIndex:0];
            [enc setBuffer:wbuf offset:(NSUInteger)inner_offset atIndex:1];
            [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(x) atIndex:2];
            [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(out) atIndex:3];
            [enc setThreadgroupMemoryLength:mv_dispatch.smem atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)out_dim + (NSUInteger)mv_dispatch.nr0 - 1u) / (NSUInteger)mv_dispatch.nr0,
                                                  1,
                                                  1)
                 threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)mv_dispatch.nsg, 1)];
            ds4_gpu_end_compute_encoder(cb, enc);

            if (!ds4_gpu_finish_command_buffer(cb, owned, "Q8_0 tensor matvec")) {
                return 0;
            }
            return 1;
        }

        const uint64_t mv_ext_max_tokens =
            ds4_gpu_env_u64("DS4_METAL_Q8_MV_EXT_MAX_TOKENS", 16u, 2u, 128u);
        const uint64_t q8_simt_cap = mv_ext_max_tokens > 16u ? mv_ext_max_tokens : 16u;
        const bool q8_force_nax = getenv("DS4_CORE_NAX_MIN_ROWS") != NULL &&
            ds4_core_nax_min_rows() <= q8_simt_cap;
        const bool q8_rows_test = (g_test_flags & DS4_GPU_TEST_Q8_ROWS_EVERY_SHAPE) != 0u &&
            !q8_force_nax;
        const bool small_nax = !q8_rows_test && (q8_force_nax || n_tok > q8_simt_cap) &&
            (inner_offset % sizeof(uint16_t)) == 0u &&
            ds4_core_mm_small_nax_takes(in_dim, out_dim, n_tok);

        if (!small_nax && ds4_gpu_matmul_q8_0_rows_read_weights_once(n_tok)) {
            ds4_gpu_q8_0_matvec_args mv_args = ds4_gpu_make_q8_0_mv_args(in_dim, out_dim);
            mv_args.nb01 = row_bytes;
            ds4_gpu_mv_dispatch mv_dispatch = ds4_gpu_make_q8_0_mv_dispatch();
            mv_dispatch.nsg = ds4_gpu_q8_0_mv_nsg_for_shape(mv_dispatch.nsg, in_dim, out_dim);
            mv_dispatch.smem = 32u * (NSUInteger)mv_dispatch.nr0 * (NSUInteger)n_tok * sizeof(float);
            mv_args.nr0 = mv_dispatch.nr0;
            const bool rounding = ds4_gpu_store_bf16_wanted();
            id<MTLComputePipelineState> rows_pipeline =
                ds4_gpu_q8_rows_pipeline(ds4_gpu_q8_rows_wins_at(n_tok, in_dim, out_dim), mv_dispatch.nsg, rounding);
            if (rows_pipeline) {
                ds4_gpu_encode_q8_0_mv_rows(cb, rows_pipeline, mv_args, mv_dispatch.nsg, rounding,
                                            n_tok, out_dim, wbuf, (NSUInteger)inner_offset,
                                            xbuf, ds4_gpu_tensor_offset(x), outbuf, ds4_gpu_tensor_offset(out));
                return ds4_gpu_finish_command_buffer(cb, owned, "Q8_0 rows matvec") ? 1 : 0;
            }
            const uint64_t q8_tok_r8_min = ds4_gpu_env_u64("DS4_CORE_Q8_TOK_R8_MIN_OUT", 0u, 0u, 1048576u);
            const bool r8 = g_rows_r8 ||
                (g_rows_r8_min_out != 0u && out_dim >= g_rows_r8_min_out) ||
                (q8_tok_r8_min != 0u && out_dim >= q8_tok_r8_min);
            const NSUInteger rows_tg = r8 ? 8u : (NSUInteger)mv_dispatch.nr0;
            if (r8) mv_dispatch.smem = 32u * 8u * (NSUInteger)n_tok * sizeof(float);
            char tok_fn[48];
            snprintf(tok_fn, sizeof(tok_fn), "kernel_mul_mv_q8_0_f32_tok%u%s%s", (unsigned)n_tok,
                     r8 ? "_r8" : "", rounding ? "_rbf16" : "");
            id<MTLComputePipelineState> pipeline =
                ds4_gpu_get_mul_mv_pipeline(tok_fn, mv_dispatch.nsg);
            if (!pipeline) return 0;

            id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
            if (rounding) ds4_gpu_store_bf16_took();
            [enc setComputePipelineState:pipeline];
            [enc setBytes:&mv_args length:sizeof(mv_args) atIndex:0];
            [enc setBuffer:wbuf offset:(NSUInteger)inner_offset atIndex:1];
            [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(x) atIndex:2];
            [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(out) atIndex:3];
            [enc setThreadgroupMemoryLength:mv_dispatch.smem atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)out_dim + rows_tg - 1u) / rows_tg,
                                                  1,
                                                  1)
                 threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)mv_dispatch.nsg, 1)];
            ds4_gpu_end_compute_encoder(cb, enc);

            if (!ds4_gpu_finish_command_buffer(cb, owned, "Q8_0 multi-token matvec")) {
                return 0;
            }
            return 1;
        }

        if (!small_nax && n_tok >= 9u && n_tok <= 16u && !prefer_decode_mpp &&
            getenv("DS4_METAL_DISABLE_Q8_MV_TOK") == NULL &&
            getenv("DS4_METAL_DISABLE_Q8_ROWS_B16") == NULL) {
            ds4_gpu_q8_0_matvec_args mv_args = ds4_gpu_make_q8_0_mv_args(in_dim, out_dim);
            mv_args.nb01 = row_bytes;
            ds4_gpu_mv_dispatch mv_dispatch = ds4_gpu_make_q8_0_mv_dispatch();
            mv_dispatch.nsg = ds4_gpu_q8_0_mv_nsg_for_shape(mv_dispatch.nsg, in_dim, out_dim);
            const bool rounding = ds4_gpu_store_bf16_wanted();
            id<MTLComputePipelineState> rows_pipeline =
                ds4_gpu_q8_rows_pipeline(true, mv_dispatch.nsg, rounding);
            if (rows_pipeline) {
                ds4_gpu_encode_q8_0_mv_rows(cb, rows_pipeline, mv_args, mv_dispatch.nsg, rounding,
                                            n_tok, out_dim, wbuf, (NSUInteger)inner_offset,
                                            xbuf, ds4_gpu_tensor_offset(x), outbuf, ds4_gpu_tensor_offset(out));
                return ds4_gpu_finish_command_buffer(cb, owned, "Q8_0 rows matvec") ? 1 : 0;
            }
        }

        if (!small_nax && n_tok <= mv_ext_max_tokens && (in_dim % 128u) == 0) {
            const int16_t nsg = ds4_gpu_mv_ext_nsg();
            const int16_t nxpsg = ds4_gpu_mv_ext_nxpsg(in_dim, n_tok);
            const int16_t r1ptg = ds4_gpu_mv_ext_r1ptg(n_tok);
            const char *fn_name = ds4_gpu_mv_ext_name(1, r1ptg);
            id<MTLComputePipelineState> pipeline =
                fn_name ? ds4_gpu_get_mul_mv_ext_pipeline(fn_name, nsg, nxpsg) : nil;
            if (!pipeline) return 0;

            const int16_t nypsg = 32 / nxpsg;
            const uint64_t r0ptg = (uint64_t)nypsg * (uint64_t)nsg;
            ds4_gpu_mul_mv_ext_args args =
                ds4_gpu_make_mv_ext_args(in_dim, out_dim, n_tok, 34, row_bytes);

            id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
            [enc setComputePipelineState:pipeline];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:wbuf offset:(NSUInteger)inner_offset atIndex:1];
            [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(x) atIndex:2];
            [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(out) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)out_dim + (NSUInteger)r0ptg - 1u) / (NSUInteger)r0ptg,
                                                  ((NSUInteger)n_tok + (NSUInteger)r1ptg - 1u) / (NSUInteger)r1ptg,
                                                  1)
                 threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)nsg, 1)];
            ds4_gpu_end_compute_encoder(cb, enc);

            if (!ds4_gpu_finish_command_buffer(cb, owned, "Q8_0 tensor mul_mv_ext")) {
                return 0;
            }
            return 1;
        }

        const bool rbf16 = ds4_gpu_store_bf16_wanted();
        bool rows_rb = rbf16;
        if (!q8_rows_test && (small_nax || n_tok > q8_simt_cap) &&
            ds4_core_mm_encode_rows(cb, DS4_CORE_MM_Q8_0, in_dim, out_dim, n_tok, row_bytes, 192u,
                                    wbuf, (NSUInteger)inner_offset, xbuf, ds4_gpu_tensor_offset(x),
                                    outbuf, ds4_gpu_tensor_offset(out), &rows_rb)) {
            if (rows_rb) ds4_gpu_store_bf16_took();
            if (!ds4_gpu_finish_command_buffer(cb, owned, "Q8_0 tensor matmul")) return 0;
            return 1;
        }
        const bool split_nax_prefix =
            !g_quality_mode && (small_nax || n_tok >= 192u) && (n_tok % 32u) != 0u;
        const uint64_t nax_rows =
            (n_tok % 32u) == 0u ? n_tok :
            (split_nax_prefix ? n_tok - (n_tok % 32u) : 0u);
        uint64_t generic_row0 = 0u;
        uint64_t generic_rows = n_tok;
        bool body_rb = rbf16, tail_rb = rbf16;
        if (n_tok >= ds4_core_nax_min_rows() && nax_rows >= 32u &&
            ds4_core_mm_encode(cb, DS4_CORE_MM_Q8_0,
                               ds4_gpu_make_mm_args(in_dim, out_dim, nax_rows, row_bytes), 1u,
                               wbuf, (NSUInteger)inner_offset,
                               xbuf, ds4_gpu_tensor_offset(x),
                               outbuf, ds4_gpu_tensor_offset(out), &body_rb)) {
            if (nax_rows == n_tok) {
                if (body_rb) ds4_gpu_store_bf16_took();
                if (!ds4_gpu_finish_command_buffer(cb, owned, "Q8_0 tensor matmul")) {
                    return 0;
                }
                return 1;
            }
            generic_row0 = nax_rows;
            generic_rows = n_tok - nax_rows;
            if (ds4_core_mm_encode_tail(cb, DS4_CORE_MM_Q8_0, in_dim, out_dim, generic_rows, row_bytes,
                                        wbuf, (NSUInteger)inner_offset,
                                        xbuf, ds4_gpu_tensor_offset(x) + (NSUInteger)(generic_row0 * in_dim * sizeof(float)),
                                        outbuf, ds4_gpu_tensor_offset(out) + (NSUInteger)(generic_row0 * out_dim * sizeof(float)), &tail_rb)) {
                if (body_rb && tail_rb) ds4_gpu_store_bf16_took();
                if (!ds4_gpu_finish_command_buffer(cb, owned, "Q8_0 tensor matmul")) return 0;
                return 1;
            }
        } else if (small_nax && n_tok < 32u &&
                   ds4_core_mm_encode_tail(cb, DS4_CORE_MM_Q8_0, in_dim, out_dim, n_tok, row_bytes,
                                           wbuf, (NSUInteger)inner_offset,
                                           xbuf, ds4_gpu_tensor_offset(x),
                                           outbuf, ds4_gpu_tensor_offset(out), &tail_rb)) {
            if (tail_rb) ds4_gpu_store_bf16_took();
            if (!ds4_gpu_finish_command_buffer(cb, owned, "Q8_0 tensor matmul")) return 0;
            return 1;
        }

        const bool bc_inp = (in_dim % 32u) != 0;
        const bool bc_out =
            (out_dim % 64u) != 0 || (generic_rows % 32u) != 0;
        const int unpack_override = ds4_gpu_env_bool("DS4_QWEN4_Q8_PREFILL_UNPACK");
        const bool prefill_unpack = generic_rows >= 32u &&
            (unpack_override >= 0 ? unpack_override == 1 : prefill_default);
        const char *fn = "kernel_mul_mm_q8_0_f32";
        id<MTLBuffer> mat_weights = wbuf;
        NSUInteger mat_offset = (NSUInteger)inner_offset;
        uint64_t mat_row_bytes = row_bytes;
        const bool unpack_fits = in_dim > 0u && out_dim > 0u && out_dim <= (64u << 20) / in_dim;
        const uint64_t unpack_bytes = unpack_fits ? in_dim * out_dim * sizeof(uint16_t) : 0u;
        if (prefill_unpack && unpack_fits) {
            if (!ds4_gpu_ensure_scratch_buffer(&g_q8_prefill_scratch_buffer,
                    &g_q8_prefill_scratch_bytes, (NSUInteger)unpack_bytes, "q8 prefill weights")) return 0;
            id<MTLComputePipelineState> unpack = ds4_gpu_get_pipeline("kernel_q8_prefill_unpack");
            if (!unpack) return 0;
            const uint32_t n_blocks = (uint32_t)(in_dim * out_dim / 32u);
            id<MTLComputeCommandEncoder> unpack_enc = ds4_gpu_compute_encoder(cb);
            [unpack_enc setComputePipelineState:unpack];
            [unpack_enc setBytes:&n_blocks length:sizeof(n_blocks) atIndex:0];
            [unpack_enc setBuffer:wbuf offset:(NSUInteger)inner_offset atIndex:1];
            [unpack_enc setBuffer:g_q8_prefill_scratch_buffer offset:0 atIndex:2];
            [unpack_enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)n_blocks * 8u + 255u)/256u, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ds4_gpu_end_compute_encoder(cb, unpack_enc);
            fn = "kernel_mul_mm_f16_f32";
            mat_weights = g_q8_prefill_scratch_buffer;
            mat_offset = 0;
            mat_row_bytes = in_dim * sizeof(uint16_t);
        }
        id<MTLComputePipelineState> pipeline =
            ds4_gpu_get_mul_mm_pipeline(fn, bc_inp, bc_out);
        if (!pipeline) return 0;

        ds4_gpu_mul_mm_args args =
            ds4_gpu_make_mm_args(in_dim, out_dim, generic_rows, mat_row_bytes);

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:mat_weights offset:mat_offset atIndex:1];
        [enc setBuffer:xbuf
                offset:ds4_gpu_tensor_offset(x) +
                       (NSUInteger)(generic_row0 * in_dim * sizeof(float))
               atIndex:2];
        [enc setBuffer:outbuf
                offset:ds4_gpu_tensor_offset(out) +
                       (NSUInteger)(generic_row0 * out_dim * sizeof(float))
               atIndex:3];
        [enc setThreadgroupMemoryLength:(bc_out ? 8192u : 6144u) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)generic_rows + 31u) / 32u,
                                              ((NSUInteger)out_dim + 63u) / 64u,
                                              1)
             threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(cb, owned, "Q8_0 tensor matmul")) {
            return 0;
        }
    }

    return 1;
}

static int ds4_gpu_matmul_q8_0_tensor_impl(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok, bool prefill_default) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if ((in_dim & 31u) != 0 ||
        in_dim > UINT32_MAX || out_dim > UINT32_MAX || n_tok > UINT32_MAX) {
        return 0;
    }

    const int profile_requested =
        n_tok > 8u && ds4_gpu_env_bool("DS4_METAL_Q8_PREFILL_PROFILE") > 0;
    int profile_prefill = 0;
    int split_batch_for_profile = 0;
    const char *profile_label = NULL;
    char profile_label_buf[128];
    char profile_fallback[128];
    if (profile_requested) {
        snprintf(profile_fallback, sizeof(profile_fallback),
                 "q8 weight_off=%llu in=%llu out=%llu tok=%llu",
                 (unsigned long long)weight_offset,
                 (unsigned long long)in_dim,
                 (unsigned long long)out_dim,
                 (unsigned long long)n_tok);
        snprintf(profile_label_buf, sizeof(profile_label_buf), "%s", profile_fallback);
        profile_label = profile_label_buf;
        const char *profile_filter = getenv("DS4_METAL_Q8_PREFILL_PROFILE_FILTER");
        profile_prefill =
            profile_requested &&
            (!profile_filter || !profile_filter[0] ||
             strstr(profile_label, profile_filter) != NULL);
    }
    if (profile_prefill) {
        if (g_batch_cb) {
            if (ds4_gpu_end_commands() == 0 || ds4_gpu_begin_commands() == 0) {
                return 0;
            }
            split_batch_for_profile = 1;
        }
    }

    const double profile_t0 = profile_prefill ? ds4_gpu_now_ms() : 0.0;
    int ok = ds4_gpu_matmul_q8_0_legacy_tensor(out, model_map, model_size,
                                               weight_offset, in_dim, out_dim, 0,
                                               x, n_tok, false, prefill_default);
    if (profile_prefill) {
        if (split_batch_for_profile && ds4_gpu_end_commands() == 0) {
            ok = 0;
        }
        const double elapsed_ms = ds4_gpu_now_ms() - profile_t0;
        fprintf(stderr,
                "ds4: Metal Q8_0 prefill profile %s in=%llu out=%llu tok=%llu %.3f ms\n",
                profile_label ? profile_label : profile_fallback,
                (unsigned long long)in_dim,
                (unsigned long long)out_dim,
                (unsigned long long)n_tok,
                elapsed_ms);
        if (split_batch_for_profile && ds4_gpu_begin_commands() == 0) {
            ok = 0;
        }
    }
    return ok;
}

int ds4_gpu_matmul_q8_0_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok) {
    return ds4_gpu_matmul_q8_0_tensor_impl(out, model_map, model_size, weight_offset, in_dim, out_dim, x, n_tok, false);
}

static int ds4_gpu_matmul_q8_0_decode_rows_exact_impl(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              in_dim,
        uint64_t              out_dim,
        const ds4_gpu_tensor *x,
        uint32_t              n_rows,
        bool                  table,
        bool                  split) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !x || !model_map || n_rows == 0 ||
        n_rows > INT32_MAX || in_dim == 0 || out_dim == 0 ||
        (in_dim & 31u) != 0 || in_dim > UINT32_MAX ||
        out_dim > UINT32_MAX ||
        in_dim > UINT64_MAX / n_rows / sizeof(float) ||
        out_dim > UINT64_MAX / n_rows / sizeof(float) ||
        ds4_gpu_tensor_bytes(x) <
            (uint64_t)n_rows * in_dim * sizeof(float) ||
        ds4_gpu_tensor_bytes(out) <
            (uint64_t)n_rows * out_dim * sizeof(float)) {
        return 0;
    }

    @autoreleasepool {
        id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(x);
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out);
        const uint64_t blocks = in_dim / 32u;
        const uint64_t row_bytes = blocks * 34u;
        if (!xbuf || !outbuf ||
            out_dim > UINT64_MAX / row_bytes) {
            return 0;
        }
        const uint64_t weight_bytes = out_dim * row_bytes;
        if (weight_offset > model_size ||
            weight_bytes > model_size - weight_offset) {
            return 0;
        }

        uint64_t inner_offset = 0;
        id<MTLBuffer> wbuf = ds4_gpu_wrap_model_range(
                model_map, model_size, weight_offset, weight_bytes,
                &inner_offset);
        if (!wbuf) return 0;

        ds4_gpu_mv_dispatch dispatch = ds4_gpu_make_q8_0_mv_dispatch();
        dispatch.nsg = ds4_gpu_q8_0_mv_nsg_for_shape(dispatch.nsg, in_dim, out_dim);
        ds4_gpu_q8_0_matvec_args args =
            ds4_gpu_make_q8_0_mv_args(in_dim, out_dim);
        const uint32_t first = split ? 8u : n_rows;
        const uint32_t tail = n_rows - first;
        args.ne11 = args.ne1 = (int32_t)first;
        args.nb12 = args.nb13 = (uint64_t)first * in_dim * sizeof(float);
        args.nr0 = dispatch.nr0;

        bool measured = false;
        const bool b16_rows = !split && n_rows >= 9u && n_rows <= 16u && table &&
                              getenv("DS4_METAL_DISABLE_Q8_EXACT_ROWS_TABLE") == NULL &&
                              getenv("DS4_METAL_DISABLE_Q8_EXACT_ROWS_B16") == NULL;
        const char picked = n_rows >= 2u && n_rows <= 8u
            ? ds4_gpu_q8_exact_rows_form(n_rows, in_dim, out_dim, table, &measured)
            : b16_rows ? 'r' : 'g';
        id<MTLComputePipelineState> regs =
            picked == 'r' ? ds4_gpu_q8_rows_pipeline(true, dispatch.nsg, false) : nil;
        const char form = picked == 'r' && !regs ? 'g' : picked;
        if (n_rows >= 2u && n_rows <= 8u) ds4_gpu_q8_exact_rows_say(form, measured, n_rows, in_dim, out_dim);
        if (regs) {
            int regs_owned = 0;
            id<MTLCommandBuffer> regs_cb = ds4_gpu_command_buffer(&regs_owned);
            if (!regs_cb) return 0;
            ds4_gpu_q8_0_matvec_args regs_args = ds4_gpu_make_q8_0_mv_args(in_dim, out_dim);
            regs_args.nb01 = row_bytes;
            ds4_gpu_encode_q8_0_mv_rows(regs_cb, regs, regs_args, dispatch.nsg, false, n_rows, out_dim, wbuf,
                                        (NSUInteger)inner_offset, xbuf, ds4_gpu_tensor_offset(x), outbuf,
                                        ds4_gpu_tensor_offset(out));
            return ds4_gpu_finish_command_buffer(regs_cb, regs_owned, "Q8_0 exact decode-row matvec");
        }

        const bool tok = split || form == 't';
        char tok_fn[40];
        snprintf(tok_fn, sizeof(tok_fn), "kernel_mul_mv_q8_0_f32_tok%u", (unsigned)first);
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_mul_mv_pipeline(
                first == 1u ? dispatch.function_name : tok ? tok_fn : "kernel_mul_mv_q8_0_f32_grid_rows",
                dispatch.nsg);
        if (!pipeline) return 0;
        id<MTLComputePipelineState> tail_pipeline = nil;
        if (tail && tail != first) {
            snprintf(tok_fn, sizeof(tok_fn), "kernel_mul_mv_q8_0_f32_tok%u", (unsigned)tail);
            tail_pipeline = ds4_gpu_get_mul_mv_pipeline(tail == 1u ? dispatch.function_name : tok_fn, dispatch.nsg);
            if (!tail_pipeline) return 0;
        }

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:wbuf offset:(NSUInteger)inner_offset atIndex:1];
        const NSUInteger x_off = ds4_gpu_tensor_offset(x);
        const NSUInteger out_off = ds4_gpu_tensor_offset(out);
        [enc setBuffer:xbuf offset:x_off atIndex:2];
        [enc setBuffer:outbuf offset:out_off atIndex:3];
        [enc setThreadgroupMemoryLength:tok ? dispatch.smem * first : dispatch.smem atIndex:0];
        const NSUInteger groups = ((NSUInteger)out_dim + (NSUInteger)dispatch.nr0 - 1u) /
                                  (NSUInteger)dispatch.nr0;
        const MTLSize threads = MTLSizeMake(32, (NSUInteger)dispatch.nsg, 1);
        [enc dispatchThreadgroups:first == 1u || tok ? MTLSizeMake(groups, 1, 1) :
                                                       MTLSizeMake((NSUInteger)first, groups, 1)
             threadsPerThreadgroup:threads];
        if (tail) {
            if (tail_pipeline) {
                args.ne11 = args.ne1 = (int32_t)tail;
                args.nb12 = args.nb13 = (uint64_t)tail * in_dim * sizeof(float);
                [enc setComputePipelineState:tail_pipeline];
                [enc setBytes:&args length:sizeof(args) atIndex:0];
                [enc setThreadgroupMemoryLength:dispatch.smem * tail atIndex:0];
            }
            [enc setBuffer:xbuf offset:x_off + (NSUInteger)first * in_dim * sizeof(float) atIndex:2];
            [enc setBuffer:outbuf offset:out_off + (NSUInteger)first * out_dim * sizeof(float) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:threads];
        }
        ds4_gpu_end_compute_encoder(cb, enc);

        return ds4_gpu_finish_command_buffer(
                cb, owned, "Q8_0 exact decode-row matvec");
    }
}

int ds4_gpu_matmul_q8_0_decode_rows_exact_tensor(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              in_dim,
        uint64_t              out_dim,
        const ds4_gpu_tensor *x,
        uint32_t              n_rows) {
    return ds4_gpu_matmul_q8_0_decode_rows_exact_impl(out, model_map, model_size, weight_offset, in_dim, out_dim,
                                                      x, n_rows, true, false);
}

int ds4_gpu_matmul_q8_0_decode_rows_exact_untabled_tensor(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              in_dim,
        uint64_t              out_dim,
        const ds4_gpu_tensor *x,
        uint32_t              n_rows) {
    return ds4_gpu_matmul_q8_0_decode_rows_exact_impl(out, model_map, model_size, weight_offset, in_dim, out_dim,
                                                      x, n_rows, false, false);
}

int ds4_gpu_matmul_q8_0_decode_rows_split_tensor(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              in_dim,
        uint64_t              out_dim,
        const ds4_gpu_tensor *x,
        uint32_t              n_rows) {
    if (n_rows <= 8u || n_rows > 16u || (out_dim & 1u) != 0 ||
        !ds4_gpu_matmul_q8_0_rows_read_weights_once(8u)) return 0;
    return ds4_gpu_matmul_q8_0_decode_rows_exact_impl(out, model_map, model_size, weight_offset, in_dim, out_dim,
                                                      x, n_rows, false, true);
}

static bool ds4_gpu_batch_dense_fast_enabled(void) {
    const int ov = ds4_gpu_env_bool("DS4_METAL_BATCH_DENSE_FAST");
    return !g_quality_mode && (ov < 0 || ov > 0);
}

static int16_t ds4_gpu_matvec_join_nsg(uint64_t in_dim) {
    return ds4_gpu_q8_0_mv_nsg_for_k(ds4_gpu_make_q8_0_mv_dispatch().nsg, in_dim);
}

static int ds4_gpu_matmul_q8_0_rows_tiled_tensor(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              in_dim,
        uint64_t              out_dim,
        const ds4_gpu_tensor *x,
        uint32_t              n_rows,
        bool                  rounding) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !x || !model_map || n_rows < 2u || n_rows > 16u ||
        in_dim == 0 || out_dim == 0 || (in_dim & 31u) != 0 ||
        in_dim > UINT32_MAX || out_dim > UINT32_MAX ||
        ds4_gpu_tensor_bytes(x) < (uint64_t)n_rows * in_dim * sizeof(float) ||
        ds4_gpu_tensor_bytes(out) < (uint64_t)n_rows * out_dim * sizeof(float)) {
        return 0;
    }
    @autoreleasepool {
        id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(x);
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out);
        const uint64_t row_bytes = (in_dim / 32u) * 34u;
        if (!xbuf || !outbuf || out_dim > UINT64_MAX / row_bytes) return 0;
        const uint64_t weight_bytes = out_dim * row_bytes;
        if (weight_offset > model_size || weight_bytes > model_size - weight_offset) return 0;
        uint64_t inner_offset = 0;
        id<MTLBuffer> wbuf = ds4_gpu_wrap_model_range(model_map, model_size, weight_offset, weight_bytes,
                                                      &inner_offset);
        if (!wbuf) return 0;
        ds4_gpu_mv_dispatch dispatch = ds4_gpu_make_q8_0_mv_dispatch();
        dispatch.nsg = ds4_gpu_q8_0_mv_nsg_for_shape(dispatch.nsg, in_dim, out_dim);
        id<MTLComputePipelineState> pipeline = ds4_gpu_q8_rows_pipeline(true, dispatch.nsg, rounding);
        if (!pipeline) return 0;
        ds4_gpu_q8_0_matvec_args args = ds4_gpu_make_q8_0_mv_args(in_dim, out_dim);
        args.nb01 = row_bytes;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        ds4_gpu_encode_q8_0_mv_rows(cb, pipeline, args, dispatch.nsg, rounding, n_rows, out_dim, wbuf,
                                    (NSUInteger)inner_offset, xbuf, ds4_gpu_tensor_offset(x), outbuf,
                                    ds4_gpu_tensor_offset(out));
        return ds4_gpu_finish_command_buffer(cb, owned, "Q8_0 batch rows tiled");
    }
}

int ds4_gpu_matmul_q8_0_batch_rows_tensor(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              in_dim,
        uint64_t              out_dim,
        const ds4_gpu_tensor *x,
        uint32_t              n_rows) {
    if (n_rows <= 1u || !ds4_gpu_batch_dense_fast_enabled()) {
        return ds4_gpu_matmul_q8_0_decode_rows_exact_tensor(
            out, model_map, model_size, weight_offset, in_dim, out_dim, x, n_rows);
    }
    const bool rounding = ds4_gpu_store_bf16_wanted();
    if (n_rows >= 4u && n_rows <= 16u) {
        bool measured = false;
        const char form = n_rows <= 8u
            ? ds4_gpu_q8_exact_rows_form(n_rows, in_dim, out_dim, true, &measured)
            : 'g';
        const bool allow_tok8 = getenv("DS4_METAL_DISABLE_Q8_BATCH_TOK8") == NULL;
        const bool keep_tok = !rounding && (allow_tok8
            ? (n_rows <= 8u && form == 't')
            : (n_rows <= 6u && measured && form == 't'));
        if (!keep_tok &&
            ds4_gpu_matmul_q8_0_rows_tiled_tensor(out, model_map, model_size, weight_offset,
                                                  in_dim, out_dim, x, n_rows, rounding)) {
            return 1;
        }
    }
    return ds4_gpu_matmul_q8_0_decode_rows_exact_tensor(
        out, model_map, model_size, weight_offset, in_dim, out_dim, x, n_rows);
}

int ds4_gpu_matmul_q6_K_batch_rows_tensor(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              in_dim,
        uint64_t              out_dim,
        const ds4_gpu_tensor *x,
        uint32_t              n_rows,
        bool                  joined) {
    if (n_rows >= 5u && n_rows <= 16u && ds4_gpu_batch_dense_fast_enabled()) {
        if (!g_initialized && !ds4_gpu_init()) return 0;
        if (out && x && model_map && in_dim > 0 && out_dim > 0 && (in_dim % 256u) == 0u &&
            in_dim <= UINT32_MAX && out_dim <= UINT32_MAX &&
            ds4_gpu_tensor_bytes(x) >= (uint64_t)n_rows * in_dim * sizeof(float) &&
            ds4_gpu_tensor_bytes(out) >= (uint64_t)n_rows * out_dim * sizeof(float)) {
            uint64_t row_bytes = 0;
            if (ds4_gpu_quant_row_bytes(DS4_METAL_TENSOR_Q6_K, (uint32_t)in_dim, &row_bytes) &&
                out_dim <= UINT64_MAX / row_bytes &&
                weight_offset <= model_size && out_dim * row_bytes <= model_size - weight_offset) {
                @autoreleasepool {
                    uint64_t inner = 0;
                    id<MTLBuffer> wbuf = ds4_gpu_wrap_model_range(model_map, model_size, weight_offset,
                                                                  out_dim * row_bytes, &inner);
                    const bool q6_tok8 = ds4_gpu_q6_tok8_enabled();
                    const bool q6_tok16 = ds4_gpu_q6_tok16_enabled();
                    const uint32_t tile_w = q6_tok16 ? 16u : (q6_tok8 ? 8u : 4u);
                    const bool single_tok9 = !q6_tok16 && q6_tok8 && n_rows == 9u;
                    const uint32_t full_tiles = single_tok9 ? 0u : (n_rows / tile_w);
                    const uint32_t rem = single_tok9 ? 9u : (n_rows % tile_w);
                    const int16_t base_nsg = joined ? ds4_gpu_matvec_join_nsg(in_dim) : ds4_gpu_q4_mv_tiling_get().nsg;
                    const int16_t full_nsg = ds4_gpu_q6_tok_nsg(tile_w, base_nsg);
                    const int32_t full_nr0 = ds4_gpu_q6_tok_nr0(tile_w);
                    const int16_t rem_nsg = rem > 1u ? ds4_gpu_q6_tok_nsg(rem, base_nsg) : base_nsg;
                    id<MTLComputePipelineState> pipeline = nil;
                    if (full_tiles > 0u) {
                        pipeline = ds4_gpu_get_mul_mv_ext_pipeline(
                            q6_tok16 ? "kernel_mul_mv_q6_K_dense_tok16_tiles_f32"
                                     : q6_tok8 ? "kernel_mul_mv_q6_K_dense_tok8_tiles_f32"
                                               : "kernel_mul_mv_q6_K_dense_tok4_tiles_f32",
                            full_nsg, 8);
                    }
                    id<MTLComputePipelineState> rem_pipeline = nil;
                    if (rem > 0u) {
                        rem_pipeline = ds4_gpu_get_mul_mv_ext_pipeline(
                            rem == 1u ? "kernel_mul_mv_q6_K_dense_f32" : ds4_gpu_q6_tok_fn[rem], rem_nsg, 8);
                    }
                    int owned = 0;
                    id<MTLCommandBuffer> cb = (wbuf && (full_tiles == 0u || pipeline) && (rem == 0u || rem_pipeline))
                                              ? ds4_gpu_command_buffer(&owned) : nil;
                    if (cb) {
                        const uint32_t full_rows = full_tiles * tile_w;
                        ds4_gpu_q8_0_matvec_args args = {
                            .ne00 = (int32_t)in_dim, .ne01 = (int32_t)out_dim, .ne02 = 1,
                            .nb00 = 1, .nb01 = row_bytes, .nb02 = row_bytes * out_dim, .nb03 = row_bytes * out_dim,
                            .ne10 = (int32_t)in_dim, .ne11 = (int32_t)full_rows, .ne12 = 1,
                            .nb10 = sizeof(float), .nb11 = in_dim * sizeof(float),
                            .nb12 = (uint64_t)full_rows * in_dim * sizeof(float),
                            .nb13 = (uint64_t)full_rows * in_dim * sizeof(float),
                            .ne0 = (int32_t)out_dim, .ne1 = (int32_t)full_rows, .nr0 = full_nr0, .r2 = 1, .r3 = 1,
                        };
                        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
                        const uint64_t full_rows_ptg = (uint64_t)full_nsg * (uint64_t)full_nr0;
                        const NSUInteger full_groups = (NSUInteger)((out_dim + full_rows_ptg - 1u) / full_rows_ptg);
                        if (full_tiles > 0u) {
                            [enc setComputePipelineState:pipeline];
                            [enc setBytes:&args length:sizeof(args) atIndex:0];
                            [enc setBuffer:wbuf offset:(NSUInteger)inner atIndex:1];
                            [enc setBuffer:ds4_gpu_tensor_buffer(x) offset:ds4_gpu_tensor_offset(x) atIndex:2];
                            [enc setBuffer:ds4_gpu_tensor_buffer(out) offset:ds4_gpu_tensor_offset(out) atIndex:3];
                            [enc setThreadgroupMemoryLength:ds4_gpu_q6_tok_smem(tile_w) atIndex:0];
                            [enc dispatchThreadgroups:MTLSizeMake(full_groups, (NSUInteger)full_tiles, 1)
                                 threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)full_nsg, 1)];
                        }
                        if (rem > 0u) {
                            const int32_t rem_nr0 = rem > 1u ? ds4_gpu_q6_tok_nr0(rem) : 2;
                            const uint64_t rem_rows_ptg = (uint64_t)rem_nsg * (uint64_t)rem_nr0;
                            const NSUInteger rem_groups = (NSUInteger)((out_dim + rem_rows_ptg - 1u) / rem_rows_ptg);
                            args.ne11 = (int32_t)rem;
                            args.nb12 = (uint64_t)rem * in_dim * sizeof(float);
                            args.nb13 = (uint64_t)rem * in_dim * sizeof(float);
                            args.ne1 = (int32_t)rem;
                            args.nr0 = rem_nr0;
                            [enc setComputePipelineState:rem_pipeline];
                            [enc setBytes:&args length:sizeof(args) atIndex:0];
                            [enc setBuffer:wbuf offset:(NSUInteger)inner atIndex:1];
                            [enc setBuffer:ds4_gpu_tensor_buffer(x)
                                    offset:ds4_gpu_tensor_offset(x) + (NSUInteger)((uint64_t)full_rows * in_dim * sizeof(float))
                                   atIndex:2];
                            [enc setBuffer:ds4_gpu_tensor_buffer(out)
                                    offset:ds4_gpu_tensor_offset(out) + (NSUInteger)((uint64_t)full_rows * out_dim * sizeof(float))
                                   atIndex:3];
                            [enc setThreadgroupMemoryLength:(rem > 1u ? ds4_gpu_q6_tok_smem(rem) : 32u) atIndex:0];
                            [enc dispatchThreadgroups:MTLSizeMake(rem_groups, 1, 1)
                                 threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)rem_nsg, 1)];
                        }
                        ds4_gpu_end_compute_encoder(cb, enc);
                        return ds4_gpu_finish_command_buffer(cb, owned,
                            q6_tok8 ? "Q6_K batch tok8 tiles" : "Q6_K batch tok4 tiles");
                    }
                }
            }
        }
    }
    return ds4_gpu_matmul_q6_K_decode_rows_exact_tensor(
        out, model_map, model_size, weight_offset, in_dim, out_dim, x, n_rows, joined);
}

static bool ds4_gpu_q6_K_rows_takes(uint64_t in_dim) {
    return (in_dim % 256u) == 0 && getenv("DS4_METAL_DISABLE_Q4_MV_CLASSIC") == NULL;
}

int ds4_gpu_matmul_q6_K_decode_rows_exact_tensor(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              in_dim,
        uint64_t              out_dim,
        const ds4_gpu_tensor *x,
        uint32_t              n_rows,
        bool                  joined) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !x || !model_map || n_rows == 0 || n_rows > INT32_MAX || in_dim == 0 || out_dim == 0 ||
        !ds4_gpu_q6_K_rows_takes(in_dim) || in_dim > UINT32_MAX || out_dim > UINT32_MAX ||
        in_dim > UINT64_MAX / n_rows / sizeof(float) || out_dim > UINT64_MAX / n_rows / sizeof(float) ||
        ds4_gpu_tensor_bytes(x) < (uint64_t)n_rows * in_dim * sizeof(float) ||
        ds4_gpu_tensor_bytes(out) < (uint64_t)n_rows * out_dim * sizeof(float)) {
        return 0;
    }

    @autoreleasepool {
        id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(x);
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out);
        uint64_t row_bytes = 0;
        if (!xbuf || !outbuf || !ds4_gpu_quant_row_bytes(DS4_METAL_TENSOR_Q6_K, (uint32_t)in_dim, &row_bytes) ||
            out_dim > UINT64_MAX / row_bytes) {
            return 0;
        }
        const uint64_t weight_bytes = out_dim * row_bytes;
        if (weight_offset > model_size || weight_bytes > model_size - weight_offset) return 0;

        uint64_t inner_offset = 0;
        id<MTLBuffer> wbuf = ds4_gpu_wrap_model_range(model_map, model_size, weight_offset, weight_bytes,
                                                      &inner_offset);
        if (!wbuf) return 0;

        const int16_t base_nsg = joined ? ds4_gpu_matvec_join_nsg(in_dim) : ds4_gpu_q4_mv_tiling_get().nsg;
        const bool q6_tok16 = ds4_gpu_q6_tok16_enabled();
        const bool q6_tok8 = ds4_gpu_q6_tok8_enabled();
        const uint32_t q6_tok_max = q6_tok16 ? 16u : (q6_tok8 ? 9u : 4u);
        const bool tok = n_rows >= 2u && n_rows <= q6_tok_max;
        const bool tiled = n_rows > q6_tok_max && q6_tok8;
        const int16_t nsg = tok ? ds4_gpu_q6_tok_nsg((uint32_t)n_rows, base_nsg) : base_nsg;
        const int32_t nr0 = tok ? ds4_gpu_q6_tok_nr0((uint32_t)n_rows) : (tiled ? 1 : 2);
        ds4_gpu_q8_0_matvec_args args = {
            .ne00 = (int32_t)in_dim,
            .ne01 = (int32_t)out_dim,
            .ne02 = 1,
            .nb00 = 1,
            .nb01 = row_bytes,
            .nb02 = row_bytes * out_dim,
            .nb03 = row_bytes * out_dim,
            .ne10 = (int32_t)in_dim,
            .ne11 = (int32_t)n_rows,
            .ne12 = 1,
            .nb10 = sizeof(float),
            .nb11 = in_dim * sizeof(float),
            .nb12 = (uint64_t)n_rows * in_dim * sizeof(float),
            .nb13 = (uint64_t)n_rows * in_dim * sizeof(float),
            .ne0 = (int32_t)out_dim,
            .ne1 = (int32_t)n_rows,
            .nr0 = nr0,
            .r2 = 1,
            .r3 = 1,
        };
        if (tiled) {
            const uint32_t tile_w = q6_tok16 ? 16u : 8u;
            const uint32_t full_tiles = n_rows / tile_w;
            const uint32_t rem = n_rows % tile_w;
            const uint32_t full_rows = full_tiles * tile_w;
            const int16_t full_nsg = ds4_gpu_q6_tok_nsg(tile_w, base_nsg);
            const int32_t full_nr0 = ds4_gpu_q6_tok_nr0(tile_w);
            const int16_t rem_nsg = rem > 1u ? ds4_gpu_q6_tok_nsg(rem, base_nsg) : base_nsg;
            id<MTLComputePipelineState> full_pipe = ds4_gpu_get_mul_mv_ext_pipeline(
                q6_tok16 ? "kernel_mul_mv_q6_K_dense_tok16_tiles_f32"
                         : "kernel_mul_mv_q6_K_dense_tok8_tiles_f32", full_nsg, 8);
            id<MTLComputePipelineState> rem_pipe = rem > 0u
                ? ds4_gpu_get_mul_mv_ext_pipeline(
                    rem == 1u ? "kernel_mul_mv_q6_K_dense_f32" : ds4_gpu_q6_tok_fn[rem], rem_nsg, 8)
                : nil;
            if (full_pipe && (rem == 0u || rem_pipe)) {
                int owned = 0;
                id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
                if (!cb) return 0;
                id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
                const uint64_t rows_ptg = (uint64_t)full_nsg * (uint64_t)full_nr0;
                const NSUInteger groups = (NSUInteger)((out_dim + rows_ptg - 1u) / rows_ptg);
                args.ne11 = args.ne1 = (int32_t)full_rows;
                args.nb12 = args.nb13 = (uint64_t)full_rows * in_dim * sizeof(float);
                args.nr0 = full_nr0;
                [enc setComputePipelineState:full_pipe];
                [enc setBytes:&args length:sizeof(args) atIndex:0];
                [enc setBuffer:wbuf offset:(NSUInteger)inner_offset atIndex:1];
                [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(x) atIndex:2];
                [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(out) atIndex:3];
                [enc setThreadgroupMemoryLength:ds4_gpu_q6_tok_smem(tile_w) atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(groups, (NSUInteger)full_tiles, 1)
                     threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)full_nsg, 1)];
                if (rem > 0u) {
                    const int32_t rem_nr0 = rem > 1u ? ds4_gpu_q6_tok_nr0(rem) : 2;
                    const uint64_t rem_rows_ptg = (uint64_t)rem_nsg * (uint64_t)rem_nr0;
                    const NSUInteger rem_groups = (NSUInteger)((out_dim + rem_rows_ptg - 1u) / rem_rows_ptg);
                    args.ne11 = args.ne1 = (int32_t)rem;
                    args.nb12 = args.nb13 = (uint64_t)rem * in_dim * sizeof(float);
                    args.nr0 = rem_nr0;
                    [enc setComputePipelineState:rem_pipe];
                    [enc setBytes:&args length:sizeof(args) atIndex:0];
                    [enc setBuffer:wbuf offset:(NSUInteger)inner_offset atIndex:1];
                    [enc setBuffer:xbuf
                            offset:ds4_gpu_tensor_offset(x) + (NSUInteger)((uint64_t)full_rows * in_dim * sizeof(float))
                           atIndex:2];
                    [enc setBuffer:outbuf
                            offset:ds4_gpu_tensor_offset(out) + (NSUInteger)((uint64_t)full_rows * out_dim * sizeof(float))
                           atIndex:3];
                    [enc setThreadgroupMemoryLength:(rem > 1u ? ds4_gpu_q6_tok_smem(rem) : 32u) atIndex:0];
                    [enc dispatchThreadgroups:MTLSizeMake(rem_groups, 1, 1)
                         threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)rem_nsg, 1)];
                }
                ds4_gpu_end_compute_encoder(cb, enc);
                return ds4_gpu_finish_command_buffer(cb, owned, "Q6_K exact decode-row matvec");
            }
        }
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_mul_mv_ext_pipeline(
                n_rows == 1u ? "kernel_mul_mv_q6_K_dense_f32"
                : tok        ? ds4_gpu_q6_tok_fn[n_rows]
                             : "kernel_mul_mv_q6_K_dense_f32_grid_rows", nsg, 8);
        if (!pipeline) return 0;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:wbuf offset:(NSUInteger)inner_offset atIndex:1];
        [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(x) atIndex:2];
        [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(out) atIndex:3];
        [enc setThreadgroupMemoryLength:(tok ? ds4_gpu_q6_tok_smem((uint32_t)n_rows) : 32u) atIndex:0];
        const uint64_t rows_ptg = (uint64_t)nsg * (uint64_t)nr0;
        const NSUInteger groups = (NSUInteger)((out_dim + rows_ptg - 1u) / rows_ptg);
        [enc dispatchThreadgroups:n_rows == 1u || tok ? MTLSizeMake(groups, 1, 1) :
                                                        MTLSizeMake((NSUInteger)n_rows, groups, 1)
             threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)nsg, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        return ds4_gpu_finish_command_buffer(cb, owned, "Q6_K exact decode-row matvec");
    }
}

int ds4_gpu_matmul_q8_0_decode_mpp_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok) {
    return ds4_gpu_matmul_q8_0_legacy_tensor(out, model_map, model_size,
                                             weight_offset, in_dim, out_dim, 0,
                                             x, n_tok, true, false);
}

int ds4_gpu_matmul_q8_0_multi_decode_tensor(
        const ds4_gpu_q8_0_matvec_item *items,
        int                             count,
        const void                     *model_map,
        uint64_t                        model_size) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!items || count < 1 || count > 3 || !model_map) return 0;
    if (getenv("DS4_METAL_DISABLE_Q8_MV_MULTI") != NULL) return 0;

    @autoreleasepool {
        id<MTLBuffer> wbuf[3] = { nil, nil, nil };
        id<MTLBuffer> xbuf[3] = { nil, nil, nil };
        id<MTLBuffer> obuf[3] = { nil, nil, nil };
        uint64_t inner[3] = { 0, 0, 0 };
        ds4_gpu_q8_0_matvec_args args[3];
        uint64_t max_in = 0;
        uint64_t max_rows = 0;
        for (int i = 0; i < count; i++) {
            const ds4_gpu_q8_0_matvec_item *it = &items[i];
            if (!it->out || !it->x || it->in_dim == 0 || it->out_dim == 0 ||
                (it->in_dim & 31u) != 0 ||
                it->in_dim > UINT32_MAX || it->out_dim > UINT32_MAX) {
                return 0;
            }
            xbuf[i] = ds4_gpu_tensor_buffer(it->x);
            obuf[i] = ds4_gpu_tensor_buffer(it->out);
            if (!xbuf[i] || !obuf[i] ||
                ds4_gpu_tensor_bytes(it->x) < it->in_dim * sizeof(float) ||
                ds4_gpu_tensor_bytes(it->out) < it->out_dim * sizeof(float)) {
                return 0;
            }
            const uint64_t row_bytes = (it->in_dim / 32u) * 34u;
            if (it->out_dim > UINT64_MAX / row_bytes) return 0;
            const uint64_t weight_bytes = it->out_dim * row_bytes;
            if (it->weight_offset > model_size ||
                weight_bytes > model_size - it->weight_offset) {
                return 0;
            }
            wbuf[i] = ds4_gpu_wrap_model_range(model_map, model_size,
                                               it->weight_offset, weight_bytes,
                                               &inner[i]);
            if (!wbuf[i]) return 0;
            args[i] = ds4_gpu_make_q8_0_mv_args(it->in_dim, it->out_dim);
            if (it->in_dim > max_in) max_in = it->in_dim;
            if (it->out_dim > max_rows) max_rows = it->out_dim;
        }

        ds4_gpu_mv_dispatch dispatch = ds4_gpu_make_q8_0_mv_dispatch();
        dispatch.nsg = ds4_gpu_q8_0_mv_nsg_for_k(dispatch.nsg, max_in);
        for (int i = 0; i < count; i++) args[i].nr0 = dispatch.nr0;
        id<MTLComputePipelineState> pipeline =
            ds4_gpu_get_mul_mv_pipeline("kernel_mul_mv_q8_0_f32_multi3", dispatch.nsg);
        if (!pipeline) return 0;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        for (int slot = 0; slot < 3; slot++) {
            const int i = slot < count ? slot : count - 1;
            [enc setBytes:&args[i] length:sizeof(args[i]) atIndex:(NSUInteger)slot];
            [enc setBuffer:wbuf[i] offset:(NSUInteger)inner[i] atIndex:(NSUInteger)(3 + slot)];
            [enc setBuffer:xbuf[i] offset:ds4_gpu_tensor_offset(items[i].x) atIndex:(NSUInteger)(6 + slot)];
            [enc setBuffer:obuf[i] offset:ds4_gpu_tensor_offset(items[i].out) atIndex:(NSUInteger)(9 + slot)];
        }
        [enc setThreadgroupMemoryLength:dispatch.smem atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)max_rows + (NSUInteger)dispatch.nr0 - 1u) /
                                                  (NSUInteger)dispatch.nr0,
                                              1,
                                              (NSUInteger)count)
             threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)dispatch.nsg, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "Q8_0 multi decode matvec");
    }
}

static bool ds4_gpu_matmul_join_all_q4_K(
        const ds4_gpu_matvec_join_item *items,
        int                             count,
        uint64_t                        in_dim) {
    enum { JOIN_MAX = 4, JOIN_OUT_MAX = 65536 };
    if (!items || count < 2 || count > JOIN_MAX || in_dim == 0 || (in_dim % 256u) != 0 || in_dim > INT32_MAX ||
        ds4_gpu_store_bf16_wanted() || getenv("DS4_METAL_DISABLE_Q4_MV_CLASSIC") != NULL ||
        !ds4_gpu_q4_mv_join_enabled()) {
        return false;
    }
    for (int i = 0; i < count; i++) {
        if (!items[i].out || items[i].out_dim == 0 || items[i].out_dim > JOIN_OUT_MAX ||
            items[i].weight_type != DS4_METAL_TENSOR_Q4_K) {
            return false;
        }
    }
    return true;
}

static int ds4_gpu_matmul_join_q4_K_rows_impl(
        const ds4_gpu_matvec_join_item *items,
        int                             count,
        const void                     *model_map,
        uint64_t                        model_size,
        uint64_t                        in_dim,
        const ds4_gpu_tensor           *x,
        uint32_t                        n_rows) {
    enum { JOIN_MAX = 4 };
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!ds4_gpu_matmul_join_all_q4_K(items, count, in_dim) || !model_map || !x || n_rows == 0 || n_rows > 16u) {
        return 0;
    }

    @autoreleasepool {
        const int16_t tok_nsg = 4;
        uint64_t row_bytes = 0;
        if (!ds4_gpu_quant_row_bytes(DS4_METAL_TENSOR_Q4_K, (uint32_t)in_dim, &row_bytes)) return 0;
        const uint64_t x_row_b = in_dim * sizeof(float);

        id<MTLBuffer> xbuf[JOIN_MAX] = { nil, nil, nil, nil };
        id<MTLBuffer> wbuf[JOIN_MAX] = { nil, nil, nil, nil };
        id<MTLBuffer> obuf[JOIN_MAX] = { nil, nil, nil, nil };
        uint64_t inner[JOIN_MAX] = { 0, 0, 0, 0 };
        ds4_gpu_q8_0_matvec_args args[JOIN_MAX];
        struct { uint32_t end[JOIN_MAX]; uint32_t q6_k[JOIN_MAX]; } join = { { 0, 0, 0, 0 }, { 0, 0, 0, 0 } };
        uint64_t groups = 0;
        for (int i = 0; i < count; i++) {
            const ds4_gpu_matvec_join_item *it = &items[i];
            const ds4_gpu_tensor *in = it->x ? it->x : x;
            const uint64_t out_row_b = it->out_dim * sizeof(float);
            if (!it->out || ds4_gpu_tensor_bytes(it->out) < (uint64_t)n_rows * out_row_b ||
                ds4_gpu_tensor_bytes(in) < (uint64_t)n_rows * x_row_b) {
                return 0;
            }
            const uint64_t weight_bytes = it->out_dim * row_bytes;
            if (it->weight_offset > model_size || weight_bytes > model_size - it->weight_offset) return 0;
            obuf[i] = ds4_gpu_tensor_buffer(it->out);
            xbuf[i] = ds4_gpu_tensor_buffer(in);
            wbuf[i] = ds4_gpu_wrap_model_range(model_map, model_size, it->weight_offset, weight_bytes, &inner[i]);
            if (!obuf[i] || !wbuf[i] || !xbuf[i]) return 0;
            args[i] = (ds4_gpu_q8_0_matvec_args) {
                .ne00 = (int32_t)in_dim, .ne01 = (int32_t)it->out_dim, .ne02 = 1,
                .nb00 = 1, .nb01 = row_bytes, .nb02 = weight_bytes, .nb03 = weight_bytes,
                .ne10 = (int32_t)in_dim, .ne11 = (int32_t)n_rows, .ne12 = 1,
                .nb10 = sizeof(float), .nb11 = x_row_b,
                .nb12 = (uint64_t)n_rows * x_row_b, .nb13 = (uint64_t)n_rows * x_row_b,
                .ne0 = (int32_t)it->out_dim, .ne1 = (int32_t)n_rows, .nr0 = 1, .r2 = 1, .r3 = 1,
            };
            groups += (it->out_dim + (uint64_t)tok_nsg - 1u) / (uint64_t)tok_nsg;
            join.end[i] = (uint32_t)groups;
        }
        for (int i = count; i < JOIN_MAX; i++) join.end[i] = (uint32_t)groups;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        if (!enc) return 0;

        for (uint32_t done = 0; done < n_rows; ) {
            uint32_t tile = 1u, tiles = 1u;
            ds4_gpu_q4_tok_tile_step(n_rows - done, &tile, &tiles);
            const uint32_t chunk = tile * tiles;
            id<MTLComputePipelineState> pipeline =
                ds4_gpu_get_mul_mv_pipeline(ds4_gpu_q4_join_fn[tile], tok_nsg);
            if (!pipeline) {
                ds4_gpu_end_compute_encoder(cb, enc);
                return 0;
            }
            [enc setComputePipelineState:pipeline];
            [enc setBytes:&join length:sizeof(join) atIndex:0];
            for (int slot = 0; slot < JOIN_MAX; slot++) {
                const int i = slot < count ? slot : count - 1;
                const ds4_gpu_tensor *in = items[i].x ? items[i].x : x;
                const uint64_t out_row_b = items[i].out_dim * sizeof(float);
                [enc setBytes:&args[i] length:sizeof(args[i]) atIndex:(NSUInteger)(1 + slot)];
                [enc setBuffer:wbuf[i] offset:(NSUInteger)inner[i] atIndex:(NSUInteger)(5 + slot)];
                [enc setBuffer:xbuf[i]
                        offset:ds4_gpu_tensor_offset(in) + (NSUInteger)((uint64_t)done * x_row_b)
                       atIndex:(NSUInteger)(9 + slot)];
                [enc setBuffer:obuf[i]
                        offset:ds4_gpu_tensor_offset(items[i].out) + (NSUInteger)((uint64_t)done * out_row_b)
                       atIndex:(NSUInteger)(13 + slot)];
            }
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)groups, tiles, 1)
                 threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)tok_nsg, 1)];
            done += chunk;
        }
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "Q4_K joined matvecs");
    }
}

bool ds4_gpu_matmul_join_decode_takes(
        const ds4_gpu_matvec_join_item *items,
        int                             count,
        uint64_t                        in_dim) {
    enum { JOIN_MAX = 4, JOIN_OUT_MAX = 65536 };
    if (!items || count < 1 || count > JOIN_MAX || in_dim == 0 || (in_dim & 31u) != 0 || in_dim > UINT32_MAX ||
        ds4_gpu_store_bf16_wanted()) return false;
    if (items[0].weight_type == DS4_METAL_TENSOR_Q4_K) {
        return ds4_gpu_matmul_join_all_q4_K(items, count, in_dim);
    }
    const uint64_t q6_k_rows = (uint64_t)ds4_gpu_matvec_join_nsg(in_dim) * 2u;
    for (int i = 0; i < count; i++) {
        const ds4_gpu_matvec_join_item *it = &items[i];
        if (it->out_dim == 0 || it->out_dim > JOIN_OUT_MAX) return false;
        if (it->weight_type == DS4_METAL_TENSOR_Q6_K) {
            if (!ds4_gpu_q6_K_rows_takes(in_dim) || (it->out_dim % q6_k_rows) != 0) return false;
        } else if (it->weight_type != DS4_METAL_TENSOR_Q8_0) {
            return false;
        }
    }
    return true;
}

int ds4_gpu_matmul_join_decode_tensor(
        const ds4_gpu_matvec_join_item *items,
        int                             count,
        const void                     *model_map,
        uint64_t                        model_size,
        uint64_t                        in_dim,
        const ds4_gpu_tensor           *x) {
    enum { JOIN_MAX = 4 };
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!ds4_gpu_matmul_join_decode_takes(items, count, in_dim) || !model_map || !x) return 0;
    if (items[0].weight_type == DS4_METAL_TENSOR_Q4_K) {
        return ds4_gpu_matmul_join_q4_K_rows_impl(items, count, model_map, model_size, in_dim, x, 1u);
    }

    @autoreleasepool {
        ds4_gpu_mv_dispatch dispatch = ds4_gpu_make_q8_0_mv_dispatch();
        dispatch.nsg = ds4_gpu_matvec_join_nsg(in_dim);
        const uint64_t q6_k_rows = (uint64_t)dispatch.nsg * 2u;
        id<MTLBuffer> xbuf[JOIN_MAX] = { nil, nil, nil, nil };
        id<MTLBuffer> wbuf[JOIN_MAX] = { nil, nil, nil, nil };
        id<MTLBuffer> obuf[JOIN_MAX] = { nil, nil, nil, nil };
        uint64_t inner[JOIN_MAX] = { 0, 0, 0, 0 };
        ds4_gpu_q8_0_matvec_args args[JOIN_MAX];
        struct { uint32_t end[JOIN_MAX]; uint32_t q6_k[JOIN_MAX]; } join = { { 0, 0, 0, 0 }, { 0, 0, 0, 0 } };
        uint64_t groups = 0;
        for (int i = 0; i < count; i++) {
            const ds4_gpu_matvec_join_item *it = &items[i];
            const bool q6_k = it->weight_type == DS4_METAL_TENSOR_Q6_K;
            const ds4_gpu_tensor *in = it->x ? it->x : x;
            if (!it->out || ds4_gpu_tensor_bytes(it->out) < it->out_dim * sizeof(float) ||
                ds4_gpu_tensor_bytes(in) < in_dim * sizeof(float)) return 0;
            const uint64_t row_bytes = q6_k ? (in_dim / 256u) * 210u : (in_dim / 32u) * 34u;
            const uint64_t weight_bytes = it->out_dim * row_bytes;
            if (it->weight_offset > model_size || weight_bytes > model_size - it->weight_offset) return 0;
            obuf[i] = ds4_gpu_tensor_buffer(it->out);
            xbuf[i] = ds4_gpu_tensor_buffer(in);
            wbuf[i] = ds4_gpu_wrap_model_range(model_map, model_size, it->weight_offset, weight_bytes, &inner[i]);
            if (!obuf[i] || !wbuf[i] || !xbuf[i]) return 0;
            if (q6_k) {
                args[i] = (ds4_gpu_q8_0_matvec_args) {
                    .ne00 = (int32_t)in_dim,
                    .ne01 = (int32_t)it->out_dim,
                    .ne02 = 1,
                    .nb00 = 1,
                    .nb01 = row_bytes,
                    .nb02 = row_bytes * it->out_dim,
                    .nb03 = row_bytes * it->out_dim,
                    .ne10 = (int32_t)in_dim,
                    .ne11 = 1,
                    .ne12 = 1,
                    .nb10 = sizeof(float),
                    .nb11 = in_dim * sizeof(float),
                    .nb12 = in_dim * sizeof(float),
                    .nb13 = in_dim * sizeof(float),
                    .ne0 = (int32_t)it->out_dim,
                    .ne1 = 1,
                    .nr0 = 2,
                    .r2 = 1,
                    .r3 = 1,
                };
                groups += it->out_dim / q6_k_rows;
            } else {
                args[i] = ds4_gpu_make_q8_0_mv_args(in_dim, it->out_dim);
                args[i].nr0 = dispatch.nr0;
                groups += (it->out_dim + (uint64_t)dispatch.nr0 - 1u) / (uint64_t)dispatch.nr0;
            }
            join.end[i] = (uint32_t)groups;
            join.q6_k[i] = q6_k ? 1u : 0u;
        }
        for (int i = count; i < JOIN_MAX; i++) join.end[i] = (uint32_t)groups;

        id<MTLComputePipelineState> pipeline = ds4_gpu_get_mul_mv_pipeline("kernel_core_mv_join4", dispatch.nsg);
        if (!pipeline) return 0;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        if (!enc) return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&join length:sizeof(join) atIndex:0];
        for (int slot = 0; slot < JOIN_MAX; slot++) {
            const int i = slot < count ? slot : count - 1;
            [enc setBytes:&args[i] length:sizeof(args[i]) atIndex:(NSUInteger)(1 + slot)];
            [enc setBuffer:wbuf[i] offset:(NSUInteger)inner[i] atIndex:(NSUInteger)(5 + slot)];
            [enc setBuffer:xbuf[i] offset:ds4_gpu_tensor_offset(items[i].x ? items[i].x : x) atIndex:(NSUInteger)(9 + slot)];
            [enc setBuffer:obuf[i] offset:ds4_gpu_tensor_offset(items[i].out) atIndex:(NSUInteger)(13 + slot)];
        }
        [enc setThreadgroupMemoryLength:dispatch.smem atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)groups, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)dispatch.nsg, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "joined decode matvecs");
    }
}

bool ds4_gpu_matmul_join_rows_takes(
        const ds4_gpu_matvec_join_item *items,
        int                             count,
        uint64_t                        in_dim,
        uint32_t                        n_rows) {
    if (items && count >= 2 && count <= 4 && n_rows >= 2u && n_rows <= 16u &&
        items[0].weight_type == DS4_METAL_TENSOR_Q4_K) {
        return ds4_gpu_matmul_join_all_q4_K(items, count, in_dim);
    }
    if (!items || count < 2 || count > 4 || in_dim == 0u || (in_dim % 32u) != 0 || in_dim > INT32_MAX ||
        n_rows < 2u || n_rows > 8u || ds4_gpu_store_bf16_wanted() ||
        g_rows_r8 || g_rows_r8_min_out != 0u ||
        !ds4_gpu_matmul_q8_0_rows_read_weights_once(n_rows) ||
        ds4_gpu_env_u64("DS4_CORE_MV_JOIN4_ROWS", 1u, 0u, 1u) == 0)
        return false;
    for (int i = 0; i < count; i++) {
        if (!items[i].out || items[i].out_dim == 0 || items[i].out_dim > 65536u ||
            items[i].weight_type != DS4_METAL_TENSOR_Q8_0 ||
            ds4_gpu_q8_rows_wins_at(n_rows, in_dim, items[i].out_dim))
            return false;
    }
    return true;
}

int ds4_gpu_matmul_join_rows_tensor(
        const ds4_gpu_matvec_join_item *items,
        int                             count,
        const void                     *model_map,
        uint64_t                        model_size,
        uint64_t                        in_dim,
        const ds4_gpu_tensor           *x,
        uint32_t                        n_rows) {
    enum { JOIN_MAX = 4 };
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!ds4_gpu_matmul_join_rows_takes(items, count, in_dim, n_rows) || !model_map || !x) return 0;
    if (items[0].weight_type == DS4_METAL_TENSOR_Q4_K) {
        return ds4_gpu_matmul_join_q4_K_rows_impl(items, count, model_map, model_size, in_dim, x, n_rows);
    }

    @autoreleasepool {
        ds4_gpu_mv_dispatch dispatch = ds4_gpu_make_q8_0_mv_dispatch();
        dispatch.nsg = ds4_gpu_q8_0_mv_nsg_for_k(dispatch.nsg, in_dim);
        dispatch.smem = 32u * (NSUInteger)dispatch.nr0 * (NSUInteger)n_rows * sizeof(float);
        id<MTLBuffer> xbuf[JOIN_MAX] = { nil, nil, nil, nil };
        id<MTLBuffer> wbuf[JOIN_MAX] = { nil, nil, nil, nil };
        id<MTLBuffer> obuf[JOIN_MAX] = { nil, nil, nil, nil };
        uint64_t inner[JOIN_MAX] = { 0, 0, 0, 0 };
        ds4_gpu_q8_0_matvec_args args[JOIN_MAX];
        struct { uint32_t end[JOIN_MAX]; uint32_t q6_k[JOIN_MAX]; } join = { { 0, 0, 0, 0 }, { 0, 0, 0, 0 } };
        uint64_t groups = 0;
        const uint64_t row_bytes = (in_dim / 32u) * 34u;
        for (int i = 0; i < count; i++) {
            const ds4_gpu_matvec_join_item *it = &items[i];
            const ds4_gpu_tensor *in = it->x ? it->x : x;
            if (!it->out || ds4_gpu_tensor_bytes(it->out) < (uint64_t)n_rows * it->out_dim * sizeof(float) ||
                ds4_gpu_tensor_bytes(in) < (uint64_t)n_rows * in_dim * sizeof(float)) return 0;
            const uint64_t weight_bytes = it->out_dim * row_bytes;
            if (it->weight_offset > model_size || weight_bytes > model_size - it->weight_offset) return 0;
            obuf[i] = ds4_gpu_tensor_buffer(it->out);
            xbuf[i] = ds4_gpu_tensor_buffer(in);
            wbuf[i] = ds4_gpu_wrap_model_range(model_map, model_size, it->weight_offset, weight_bytes, &inner[i]);
            if (!obuf[i] || !wbuf[i] || !xbuf[i]) return 0;
            args[i] = ds4_gpu_make_q8_0_mv_args(in_dim, it->out_dim);
            args[i].nb01 = row_bytes;
            args[i].nr0 = dispatch.nr0;
            groups += (it->out_dim + (uint64_t)dispatch.nr0 - 1u) / (uint64_t)dispatch.nr0;
            join.end[i] = (uint32_t)groups;
        }
        for (int i = count; i < JOIN_MAX; i++) join.end[i] = (uint32_t)groups;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        if (!enc) return 0;
        for (uint32_t done = 0u; done < n_rows; ) {
            const uint32_t chunk = ds4_gpu_tok8_chunk(n_rows - done);
            char fn[40];
            snprintf(fn, sizeof(fn), "kernel_core_mv_join4_tok%u", (unsigned)chunk);
            id<MTLComputePipelineState> pipeline = ds4_gpu_get_mul_mv_pipeline(fn, dispatch.nsg);
            if (!pipeline) {
                ds4_gpu_end_compute_encoder(cb, enc);
                return 0;
            }
            [enc setComputePipelineState:pipeline];
            [enc setBytes:&join length:sizeof(join) atIndex:0];
            for (int slot = 0; slot < JOIN_MAX; slot++) {
                const int i = slot < count ? slot : count - 1;
                const ds4_gpu_tensor *in = items[i].x ? items[i].x : x;
                [enc setBytes:&args[i] length:sizeof(args[i]) atIndex:(NSUInteger)(1 + slot)];
                [enc setBuffer:wbuf[i] offset:(NSUInteger)inner[i] atIndex:(NSUInteger)(5 + slot)];
                [enc setBuffer:xbuf[i]
                        offset:ds4_gpu_tensor_offset(in) +
                               (NSUInteger)((uint64_t)done * in_dim * sizeof(float))
                       atIndex:(NSUInteger)(9 + slot)];
                [enc setBuffer:obuf[i]
                        offset:ds4_gpu_tensor_offset(items[i].out) +
                               (NSUInteger)((uint64_t)done * items[i].out_dim * sizeof(float))
                       atIndex:(NSUInteger)(13 + slot)];
            }
            [enc setThreadgroupMemoryLength:32u * (NSUInteger)dispatch.nr0 * (NSUInteger)chunk * sizeof(float)
                                    atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)groups, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)dispatch.nsg, 1)];
            done += chunk;
        }
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "joined rows matvecs");
    }
}

int ds4_gpu_matmul_q8_0_rows_read_weights_once(uint32_t n_rows) {
    return n_rows >= 2u && n_rows <= 8u && getenv("DS4_METAL_DISABLE_Q8_MV_TOK") == NULL;
}

int ds4_gpu_matmul_q8_0_multi_rows_tensor(
        const ds4_gpu_q8_0_matvec_item *items,
        int                             count,
        uint32_t                        n_rows,
        const void                     *model_map,
        uint64_t                        model_size) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!items || count < 1 || count > 3 || n_rows == 0 || !model_map) return 0;
    if (getenv("DS4_METAL_DISABLE_Q8_MV_MULTI") != NULL) return 0;

    @autoreleasepool {
        id<MTLBuffer> wbuf[3] = { nil, nil, nil };
        id<MTLBuffer> xbuf[3] = { nil, nil, nil };
        id<MTLBuffer> obuf[3] = { nil, nil, nil };
        uint64_t inner[3] = { 0, 0, 0 };
        ds4_gpu_q8_0_matvec_args args[3];
        uint64_t max_in = 0;
        uint64_t max_rows = 0;
        for (int i = 0; i < count; i++) {
            const ds4_gpu_q8_0_matvec_item *it = &items[i];
            if (!it->out || !it->x || it->in_dim == 0 || it->out_dim == 0 ||
                (it->in_dim & 31u) != 0 ||
                it->in_dim > UINT32_MAX || it->out_dim > UINT32_MAX) {
                return 0;
            }
            xbuf[i] = ds4_gpu_tensor_buffer(it->x);
            obuf[i] = ds4_gpu_tensor_buffer(it->out);
            if (!xbuf[i] || !obuf[i] ||
                ds4_gpu_tensor_bytes(it->x) < (uint64_t)n_rows * it->in_dim * sizeof(float) ||
                ds4_gpu_tensor_bytes(it->out) < (uint64_t)n_rows * it->out_dim * sizeof(float)) {
                return 0;
            }
            const uint64_t row_bytes = (it->in_dim / 32u) * 34u;
            if (it->out_dim > UINT64_MAX / row_bytes) return 0;
            const uint64_t weight_bytes = it->out_dim * row_bytes;
            if (it->weight_offset > model_size ||
                weight_bytes > model_size - it->weight_offset) {
                return 0;
            }
            wbuf[i] = ds4_gpu_wrap_model_range(model_map, model_size,
                                               it->weight_offset, weight_bytes,
                                               &inner[i]);
            if (!wbuf[i]) return 0;
            args[i] = ds4_gpu_make_q8_0_mv_args(it->in_dim, it->out_dim);
            if (it->in_dim > max_in) max_in = it->in_dim;
            if (it->out_dim > max_rows) max_rows = it->out_dim;
        }

        ds4_gpu_mv_dispatch dispatch = ds4_gpu_make_q8_0_mv_dispatch();
        dispatch.nsg = ds4_gpu_q8_0_mv_nsg_for_k(dispatch.nsg, max_in);
        for (int i = 0; i < count; i++) args[i].nr0 = dispatch.nr0;
        const bool multi_tok = n_rows >= 2u && getenv("DS4_METAL_DISABLE_Q8_MULTI_TOK") == NULL &&
                               getenv("DS4_METAL_DISABLE_Q8_MV_TOK") == NULL;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        if (!enc) return 0;
        if (multi_tok) {
            const NSUInteger groups = ((NSUInteger)max_rows + (NSUInteger)dispatch.nr0 - 1u) /
                                      (NSUInteger)dispatch.nr0;
            for (uint32_t done = 0; done < n_rows; ) {
                const uint32_t chunk = (n_rows - done) >= 8u ? 8u : (n_rows - done);
                char fn[48];
                if (chunk == 1u) snprintf(fn, sizeof(fn), "kernel_mul_mv_q8_0_f32_multi3_rows");
                else snprintf(fn, sizeof(fn), "kernel_mul_mv_q8_0_f32_multi3_tok%u", chunk);
                id<MTLComputePipelineState> pipeline = ds4_gpu_get_mul_mv_pipeline(fn, dispatch.nsg);
                if (!pipeline) {
                    ds4_gpu_end_compute_encoder(cb, enc);
                    return 0;
                }
                [enc setComputePipelineState:pipeline];
                for (int slot = 0; slot < 3; slot++) {
                    const int i = slot < count ? slot : count - 1;
                    [enc setBytes:&args[i] length:sizeof(args[i]) atIndex:(NSUInteger)slot];
                    [enc setBuffer:wbuf[i] offset:(NSUInteger)inner[i] atIndex:(NSUInteger)(3 + slot)];
                    [enc setBuffer:xbuf[i]
                            offset:ds4_gpu_tensor_offset(items[i].x) +
                                   (NSUInteger)((uint64_t)done * items[i].in_dim * sizeof(float))
                           atIndex:(NSUInteger)(6 + slot)];
                    [enc setBuffer:obuf[i]
                            offset:ds4_gpu_tensor_offset(items[i].out) +
                                   (NSUInteger)((uint64_t)done * items[i].out_dim * sizeof(float))
                           atIndex:(NSUInteger)(9 + slot)];
                }
                [enc setThreadgroupMemoryLength:32u * (NSUInteger)dispatch.nr0 * (NSUInteger)chunk * sizeof(float)
                                        atIndex:0];
                [enc dispatchThreadgroups:(chunk == 1u ? MTLSizeMake(1, groups, (NSUInteger)count)
                                                       : MTLSizeMake(groups, 1, (NSUInteger)count))
                     threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)dispatch.nsg, 1)];
                done += chunk;
            }
            ds4_gpu_end_compute_encoder(cb, enc);
            return ds4_gpu_finish_command_buffer(cb, owned, "Q8_0 multi tok matvec");
        }
        id<MTLComputePipelineState> pipeline =
            ds4_gpu_get_mul_mv_pipeline("kernel_mul_mv_q8_0_f32_multi3_rows", dispatch.nsg);
        if (!pipeline) {
            ds4_gpu_end_compute_encoder(cb, enc);
            return 0;
        }
        [enc setComputePipelineState:pipeline];
        for (int slot = 0; slot < 3; slot++) {
            const int i = slot < count ? slot : count - 1;
            [enc setBytes:&args[i] length:sizeof(args[i]) atIndex:(NSUInteger)slot];
            [enc setBuffer:wbuf[i] offset:(NSUInteger)inner[i] atIndex:(NSUInteger)(3 + slot)];
            [enc setBuffer:xbuf[i] offset:ds4_gpu_tensor_offset(items[i].x) atIndex:(NSUInteger)(6 + slot)];
            [enc setBuffer:obuf[i] offset:ds4_gpu_tensor_offset(items[i].out) atIndex:(NSUInteger)(9 + slot)];
        }
        [enc setThreadgroupMemoryLength:dispatch.smem atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_rows,
                                              ((NSUInteger)max_rows + (NSUInteger)dispatch.nr0 - 1u) /
                                                  (NSUInteger)dispatch.nr0,
                                              (NSUInteger)count)
             threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)dispatch.nsg, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "Q8_0 multi rows matvec");
    }
}

int ds4_gpu_matmul_affine_q4_lane_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *scratch,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              scale_bias_offset,
        uint64_t              in_dim,
        uint64_t              out_dim,
        const ds4_gpu_tensor *x,
        uint64_t              n_tok) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!ds4_gpu_mpp_available() || !out || !scratch || !x || !model_map ||
        n_tok == 0u || n_tok > 4u || in_dim == 0u || out_dim == 0u ||
        (in_dim % 64u) != 0u || (out_dim % 64u) != 0u ||
        in_dim > UINT32_MAX || out_dim > UINT32_MAX || n_tok > UINT32_MAX) {
        return 0;
    }
    const uint64_t groups = in_dim / 64u;
    if (groups > UINT32_MAX || in_dim > UINT64_MAX / out_dim) return 0;
    const uint64_t elements = in_dim * out_dim;
    const uint64_t weight_bytes = elements / 2u;
    if (groups > UINT64_MAX / out_dim || groups * out_dim > UINT64_MAX / 4u) return 0;
    const uint64_t scale_bias_bytes = groups * out_dim * 4u;
    const uint64_t packed_x_bytes = n_tok * in_dim * sizeof(uint16_t);
    const uint64_t xsum_bytes = groups * n_tok * sizeof(float);
    if (packed_x_bytes > UINT64_MAX - xsum_bytes) return 0;
    if (weight_offset > model_size || weight_bytes > model_size - weight_offset ||
        scale_bias_offset > model_size || scale_bias_bytes > model_size - scale_bias_offset ||
        ds4_gpu_tensor_bytes(x) < n_tok * in_dim * sizeof(float) ||
        ds4_gpu_tensor_bytes(out) < n_tok * out_dim * sizeof(float) ||
        ds4_gpu_tensor_bytes(scratch) < packed_x_bytes + xsum_bytes) {
        return 0;
    }

    @autoreleasepool {
        uint64_t weight_inner = 0;
        uint64_t scale_bias_inner = 0;
        id<MTLBuffer> weight_buf = ds4_gpu_wrap_model_range(
            model_map, model_size, weight_offset, weight_bytes, &weight_inner);
        id<MTLBuffer> scale_bias_buf = ds4_gpu_wrap_model_range(
            model_map, model_size, scale_bias_offset, scale_bias_bytes,
            &scale_bias_inner);
        id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(x);
        id<MTLBuffer> scratch_buf = ds4_gpu_tensor_buffer(scratch);
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out);
        if (!weight_buf || !scale_bias_buf || !xbuf || !scratch_buf || !outbuf) return 0;

        id<MTLComputePipelineState> xsum_pipeline =
            ds4_gpu_get_pipeline("kernel_affine_q4_lane_xsum_f32");
        id<MTLComputePipelineState> lane_pipeline =
            ds4_gpu_get_pipeline("kernel_affine_q4_lane_f32");
        if (!xsum_pipeline || !lane_pipeline) return 0;

        const ds4_gpu_affine_q4_lane_args args = {
            .k = (uint32_t)in_dim,
            .n = (uint32_t)out_dim,
            .m = (uint32_t)n_tok,
            .groups = (uint32_t)groups,
        };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:xsum_pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(x) atIndex:1];
        [enc setBuffer:scratch_buf offset:ds4_gpu_tensor_offset(scratch) atIndex:2];
        [enc setBuffer:scratch_buf
                offset:(NSUInteger)(ds4_gpu_tensor_offset(scratch) + packed_x_bytes)
               atIndex:3];
        const NSUInteger xsum_threads = (NSUInteger)(groups < 64u ? groups : 64u);
        [enc dispatchThreads:MTLSizeMake((NSUInteger)groups, (NSUInteger)n_tok, 1)
             threadsPerThreadgroup:MTLSizeMake(xsum_threads, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:lane_pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:scratch_buf offset:ds4_gpu_tensor_offset(scratch) atIndex:1];
        [enc setBuffer:scratch_buf
                offset:(NSUInteger)(ds4_gpu_tensor_offset(scratch) + packed_x_bytes)
               atIndex:2];
        [enc setBuffer:weight_buf offset:(NSUInteger)weight_inner atIndex:3];
        [enc setBuffer:scale_bias_buf offset:(NSUInteger)scale_bias_inner atIndex:4];
        [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(out) atIndex:5];
        [enc setThreadgroupMemoryLength:3u * 16u * 64u * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(out_dim / 64u), 1, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        return ds4_gpu_finish_command_buffer(cb, owned, "affine Q4 lane matmul") ? 1 : 0;
    }
}

int ds4_gpu_matmul_affine_q4_lane_prepared_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *scratch,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              scale_bias_offset,
        uint64_t              in_dim,
        uint64_t              out_dim,
        uint64_t              n_tok) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!ds4_gpu_mpp_available() || !out || !scratch || !model_map ||
        n_tok == 0u || n_tok > 4u || in_dim == 0u || out_dim == 0u ||
        (in_dim % 64u) != 0u || (out_dim % 64u) != 0u ||
        in_dim > UINT32_MAX || out_dim > UINT32_MAX || n_tok > UINT32_MAX) {
        return 0;
    }
    const uint64_t groups = in_dim / 64u;
    if (groups > UINT32_MAX || in_dim > UINT64_MAX / out_dim) return 0;
    const uint64_t elements = in_dim * out_dim;
    const uint64_t weight_bytes = elements / 2u;
    if (groups > UINT64_MAX / out_dim || groups * out_dim > UINT64_MAX / 4u) return 0;
    const uint64_t scale_bias_bytes = groups * out_dim * 4u;
    const uint64_t packed_x_bytes = n_tok * in_dim * sizeof(uint16_t);
    const uint64_t xsum_bytes = groups * n_tok * sizeof(float);
    if (packed_x_bytes > UINT64_MAX - xsum_bytes ||
        weight_offset > model_size || weight_bytes > model_size - weight_offset ||
        scale_bias_offset > model_size || scale_bias_bytes > model_size - scale_bias_offset ||
        ds4_gpu_tensor_bytes(out) < n_tok * out_dim * sizeof(float) ||
        ds4_gpu_tensor_bytes(scratch) < packed_x_bytes + xsum_bytes) {
        return 0;
    }

    @autoreleasepool {
        uint64_t weight_inner = 0;
        uint64_t scale_bias_inner = 0;
        id<MTLBuffer> weight_buf = ds4_gpu_wrap_model_range(
            model_map, model_size, weight_offset, weight_bytes, &weight_inner);
        id<MTLBuffer> scale_bias_buf = ds4_gpu_wrap_model_range(
            model_map, model_size, scale_bias_offset, scale_bias_bytes,
            &scale_bias_inner);
        id<MTLBuffer> scratch_buf = ds4_gpu_tensor_buffer(scratch);
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out);
        id<MTLComputePipelineState> lane_pipeline =
            ds4_gpu_get_pipeline("kernel_affine_q4_lane_f32");
        if (!weight_buf || !scale_bias_buf || !scratch_buf || !outbuf || !lane_pipeline) return 0;

        const ds4_gpu_affine_q4_lane_args args = {
            .k = (uint32_t)in_dim,
            .n = (uint32_t)out_dim,
            .m = (uint32_t)n_tok,
            .groups = (uint32_t)groups,
        };
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:lane_pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:scratch_buf offset:ds4_gpu_tensor_offset(scratch) atIndex:1];
        [enc setBuffer:scratch_buf
                offset:(NSUInteger)(ds4_gpu_tensor_offset(scratch) + packed_x_bytes)
               atIndex:2];
        [enc setBuffer:weight_buf offset:(NSUInteger)weight_inner atIndex:3];
        [enc setBuffer:scale_bias_buf offset:(NSUInteger)scale_bias_inner atIndex:4];
        [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(out) atIndex:5];
        [enc setThreadgroupMemoryLength:3u * 16u * 64u * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(out_dim / 64u), 1, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned,
                                              "prepared affine Q4 lane matmul") ? 1 : 0;
    }
}

int ds4_gpu_matmul_q8_0_rows_scalar_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok) {
    if (n_tok == 1) {
        return ds4_gpu_matmul_q8_0_tensor(out,
                                          model_map,
                                          model_size,
                                          weight_offset,
                                          in_dim,
                                          out_dim,
                                          x,
                                          1);
    }
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !x || !model_map ||
        n_tok == 0 || n_tok > INT32_MAX ||
        (in_dim & 31u) != 0 ||
        in_dim > UINT32_MAX || out_dim > UINT32_MAX ||
        in_dim > UINT64_MAX / sizeof(float) ||
        out_dim > UINT64_MAX / sizeof(float)) {
        return 0;
    }

    const uint64_t x_row_bytes = in_dim * sizeof(float);
    const uint64_t out_row_bytes = out_dim * sizeof(float);
    if ((x_row_bytes != 0 && n_tok > UINT64_MAX / x_row_bytes) ||
        (out_row_bytes != 0 && n_tok > UINT64_MAX / out_row_bytes)) {
        return 0;
    }

    @autoreleasepool {
        id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(x);
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out);
        const uint64_t x_bytes = n_tok * x_row_bytes;
        const uint64_t out_bytes = n_tok * out_row_bytes;
        if (!xbuf || !outbuf ||
            ds4_gpu_tensor_bytes(x) < x_bytes ||
            ds4_gpu_tensor_bytes(out) < out_bytes) {
            fprintf(stderr, "ds4: Metal Q8_0 scalar-row matmul received undersized activation buffers\n");
            return 0;
        }

        const uint64_t blocks = in_dim / 32;
        if (blocks > UINT64_MAX / 34u) return 0;
        const uint64_t row_bytes = blocks * 34u;
        if (out_dim > UINT64_MAX / row_bytes) return 0;
        const uint64_t weight_bytes = out_dim * row_bytes;
        if (weight_offset > model_size || weight_bytes > model_size - weight_offset) {
            fprintf(stderr, "ds4: Metal Q8_0 scalar-row matmul range is outside the mapped model\n");
            return 0;
        }

        uint64_t inner_offset = 0;
        id<MTLBuffer> wbuf =
            ds4_gpu_wrap_model_range(model_map, model_size, weight_offset, weight_bytes, &inner_offset);
        if (!wbuf) return 0;

        ds4_gpu_q8_0_matvec_args mv_args = ds4_gpu_make_q8_0_mv_args(in_dim, out_dim);
        ds4_gpu_mv_dispatch mv_dispatch = ds4_gpu_make_q8_0_mv_dispatch();
        mv_dispatch.nsg = ds4_gpu_q8_0_mv_nsg_for_shape(mv_dispatch.nsg, in_dim, out_dim);
        mv_args.nr0 = mv_dispatch.nr0;
        id<MTLComputePipelineState> pipeline =
            ds4_gpu_get_mul_mv_pipeline(mv_dispatch.function_name, mv_dispatch.nsg);
        if (!pipeline) return 0;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&mv_args length:sizeof(mv_args) atIndex:0];
        [enc setBuffer:wbuf offset:(NSUInteger)inner_offset atIndex:1];
        [enc setThreadgroupMemoryLength:mv_dispatch.smem atIndex:0];

        const NSUInteger x_base = ds4_gpu_tensor_offset(x);
        const NSUInteger out_base = ds4_gpu_tensor_offset(out);
        for (uint64_t t = 0; t < n_tok; t++) {
            [enc setBuffer:xbuf offset:x_base + (NSUInteger)(t * x_row_bytes) atIndex:2];
            [enc setBuffer:outbuf offset:out_base + (NSUInteger)(t * out_row_bytes) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)out_dim + (NSUInteger)mv_dispatch.nr0 - 1u) /
                                                      (NSUInteger)mv_dispatch.nr0,
                                                  1,
                                                  1)
                 threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)mv_dispatch.nsg, 1)];
        }
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(cb, owned, "Q8_0 scalar-row matvecs")) {
            return 0;
        }
    }

    return 1;
}

int ds4_gpu_shared_gate_up_swiglu_q8_0_rows_tensor(
        ds4_gpu_tensor       *gate,
        ds4_gpu_tensor       *up,
        ds4_gpu_tensor       *mid,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                gate_offset,
        uint64_t                up_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok,
        float                   clamp) {
    if (n_tok == 1) {
        return ds4_gpu_shared_gate_up_swiglu_q8_0_tensor(gate,
                                                         up,
                                                         mid,
                                                         model_map,
                                                         model_size,
                                                         gate_offset,
                                                         up_offset,
                                                         in_dim,
                                                         out_dim,
                                                         x,
                                                         clamp);
    }
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!gate || !up || !mid || !x || !model_map ||
        n_tok == 0 ||
        (in_dim & 31u) != 0 || (in_dim % 128u) != 0 ||
        in_dim > UINT32_MAX || out_dim > UINT32_MAX || n_tok > UINT32_MAX ||
        !isfinite(clamp) || clamp < 0.0f) {
        return 0;
    }

    const uint64_t mv_ext_max_tokens =
        ds4_gpu_env_u64("DS4_METAL_Q8_MV_EXT_MAX_TOKENS", 16u, 2u, 128u);
    if (n_tok > mv_ext_max_tokens) return 0;

    @autoreleasepool {
        id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(x);
        id<MTLBuffer> gatebuf = ds4_gpu_tensor_buffer(gate);
        id<MTLBuffer> upbuf = ds4_gpu_tensor_buffer(up);
        id<MTLBuffer> midbuf = ds4_gpu_tensor_buffer(mid);
        const uint64_t x_bytes = n_tok * in_dim * sizeof(float);
        const uint64_t out_bytes = n_tok * out_dim * sizeof(float);
        if (!xbuf || !gatebuf || !upbuf || !midbuf ||
            ds4_gpu_tensor_bytes(x) < x_bytes ||
            ds4_gpu_tensor_bytes(gate) < out_bytes ||
            ds4_gpu_tensor_bytes(up) < out_bytes ||
            ds4_gpu_tensor_bytes(mid) < out_bytes) {
            fprintf(stderr, "ds4: Metal fused Q8_0 gate/up rows received undersized activation buffers\n");
            return 0;
        }

        const uint64_t blocks = in_dim / 32;
        const uint64_t row_bytes = blocks * 34;
        const uint64_t weight_bytes = out_dim * row_bytes;
        if (gate_offset > model_size || weight_bytes > model_size - gate_offset ||
            up_offset > model_size || weight_bytes > model_size - up_offset) {
            fprintf(stderr, "ds4: Metal fused Q8_0 gate/up rows range is outside the mapped model\n");
            return 0;
        }

        uint64_t gate_inner = 0;
        uint64_t up_inner = 0;
        id<MTLBuffer> gate_wbuf =
            ds4_gpu_wrap_model_range(model_map, model_size, gate_offset, weight_bytes, &gate_inner);
        id<MTLBuffer> up_wbuf =
            ds4_gpu_wrap_model_range(model_map, model_size, up_offset, weight_bytes, &up_inner);
        if (!gate_wbuf || !up_wbuf) return 0;

        const int16_t nsg = 2;
        const int16_t nxpsg = ds4_gpu_mv_ext_nxpsg(in_dim, n_tok);
        const int16_t r1ptg = ds4_gpu_mv_ext_r1ptg(n_tok);
        const char *fn_name = ds4_gpu_mv_ext_q8_pair_swiglu_name(r1ptg);
        id<MTLComputePipelineState> pipeline =
            fn_name ? ds4_gpu_get_mul_mv_ext_pipeline(fn_name, nsg, nxpsg) : nil;
        if (!pipeline) return 0;

        const int16_t nypsg = 32 / nxpsg;
        const uint64_t r0ptg = (uint64_t)nypsg * (uint64_t)nsg;
        ds4_gpu_mul_mv_ext_args args =
            ds4_gpu_make_mv_ext_args(in_dim, out_dim, n_tok, 34, row_bytes);

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:gate_wbuf offset:(NSUInteger)gate_inner atIndex:1];
        [enc setBuffer:up_wbuf offset:(NSUInteger)up_inner atIndex:2];
        [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(x) atIndex:3];
        [enc setBuffer:gatebuf offset:ds4_gpu_tensor_offset(gate) atIndex:4];
        [enc setBuffer:upbuf offset:ds4_gpu_tensor_offset(up) atIndex:5];
        [enc setBuffer:midbuf offset:ds4_gpu_tensor_offset(mid) atIndex:6];
        [enc setBytes:&clamp length:sizeof(clamp) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)out_dim + (NSUInteger)r0ptg - 1u) /
                                                  (NSUInteger)r0ptg,
                                              ((NSUInteger)n_tok + (NSUInteger)r1ptg - 1u) /
                                                  (NSUInteger)r1ptg,
                                              1)
             threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)nsg, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(cb, owned, "fused Q8_0 gate/up rows")) {
            return 0;
        }
    }

    return 1;
}

int ds4_gpu_shared_gate_up_swiglu_q8_0_rows_scalar_tensor(
        ds4_gpu_tensor       *gate,
        ds4_gpu_tensor       *up,
        ds4_gpu_tensor       *mid,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                gate_offset,
        uint64_t                up_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok,
        float                   clamp) {
    if (n_tok == 1) {
        return ds4_gpu_shared_gate_up_swiglu_q8_0_tensor(gate,
                                                         up,
                                                         mid,
                                                         model_map,
                                                         model_size,
                                                         gate_offset,
                                                         up_offset,
                                                         in_dim,
                                                         out_dim,
                                                         x,
                                                         clamp);
    }
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!gate || !up || !mid || !x || !model_map ||
        n_tok == 0 ||
        (in_dim & 31u) != 0 ||
        in_dim > UINT32_MAX || out_dim > UINT32_MAX || n_tok > UINT32_MAX ||
        in_dim > UINT64_MAX / sizeof(float) ||
        out_dim > UINT64_MAX / sizeof(float) ||
        !isfinite(clamp) || clamp < 0.0f) {
        return 0;
    }

    const uint64_t x_row_bytes = in_dim * sizeof(float);
    const uint64_t out_row_bytes = out_dim * sizeof(float);
    if ((x_row_bytes != 0 && n_tok > UINT64_MAX / x_row_bytes) ||
        (out_row_bytes != 0 && n_tok > UINT64_MAX / out_row_bytes)) {
        return 0;
    }

    @autoreleasepool {
        id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(x);
        id<MTLBuffer> gatebuf = ds4_gpu_tensor_buffer(gate);
        id<MTLBuffer> upbuf = ds4_gpu_tensor_buffer(up);
        id<MTLBuffer> midbuf = ds4_gpu_tensor_buffer(mid);
        const uint64_t x_bytes = n_tok * x_row_bytes;
        const uint64_t out_bytes = n_tok * out_row_bytes;
        if (!xbuf || !gatebuf || !upbuf || !midbuf ||
            ds4_gpu_tensor_bytes(x) < x_bytes ||
            ds4_gpu_tensor_bytes(gate) < out_bytes ||
            ds4_gpu_tensor_bytes(up) < out_bytes ||
            ds4_gpu_tensor_bytes(mid) < out_bytes) {
            fprintf(stderr, "ds4: Metal shared expert scalar-row fused gate/up received undersized activation buffers\n");
            return 0;
        }

        const uint64_t blocks = in_dim / 32;
        if (blocks > UINT64_MAX / 34u) return 0;
        const uint64_t row_bytes = blocks * 34u;
        if (out_dim > UINT64_MAX / row_bytes) return 0;
        const uint64_t weight_bytes = out_dim * row_bytes;
        if (gate_offset > model_size || weight_bytes > model_size - gate_offset ||
            up_offset > model_size || weight_bytes > model_size - up_offset) {
            fprintf(stderr, "ds4: Metal shared expert scalar-row fused gate/up range is outside the mapped model\n");
            return 0;
        }

        uint64_t gate_inner = 0;
        uint64_t up_inner = 0;
        id<MTLBuffer> gate_wbuf =
            ds4_gpu_wrap_model_range(model_map, model_size, gate_offset, weight_bytes, &gate_inner);
        id<MTLBuffer> up_wbuf =
            ds4_gpu_wrap_model_range(model_map, model_size, up_offset, weight_bytes, &up_inner);
        if (!gate_wbuf || !up_wbuf) return 0;

        ds4_gpu_q8_0_matvec_args args = ds4_gpu_make_q8_0_mv_args(in_dim, out_dim);
        ds4_gpu_mv_dispatch mv_dispatch = ds4_gpu_make_q8_0_mv_dispatch();
        args.nr0 = mv_dispatch.nr0;
        if (n_tok >= 2u && n_tok <= 16u &&
            getenv("DS4_METAL_DISABLE_SHARED_Q8_TOK") == NULL) {
            int owned = 0;
            id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
            if (!cb) return 0;
            id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
            const NSUInteger groups = ((NSUInteger)out_dim + (NSUInteger)mv_dispatch.nr0 - 1u) /
                                      (NSUInteger)mv_dispatch.nr0;
            for (uint32_t done = 0u; done < (uint32_t)n_tok; ) {
                const uint32_t chunk = ds4_gpu_tok8_chunk((uint32_t)n_tok - done);
                char tok_fn[64];
                snprintf(tok_fn, sizeof(tok_fn),
                         "kernel_core_shared_gate_up_swiglu_q8_0_tok%u", (unsigned)chunk);
                id<MTLComputePipelineState> tok_pipeline =
                    ds4_gpu_get_mul_mv_pipeline(tok_fn, mv_dispatch.nsg);
                if (!tok_pipeline) {
                    ds4_gpu_end_compute_encoder(cb, enc);
                    return 0;
                }
                const NSUInteger x_off = ds4_gpu_tensor_offset(x) +
                    (NSUInteger)((uint64_t)done * in_dim * sizeof(float));
                const NSUInteger o_off_delta = (NSUInteger)((uint64_t)done * out_dim * sizeof(float));
                [enc setComputePipelineState:tok_pipeline];
                [enc setBytes:&args length:sizeof(args) atIndex:0];
                [enc setBuffer:gate_wbuf offset:(NSUInteger)gate_inner atIndex:1];
                [enc setBuffer:up_wbuf offset:(NSUInteger)up_inner atIndex:2];
                [enc setBuffer:xbuf offset:x_off atIndex:3];
                [enc setBuffer:gatebuf offset:ds4_gpu_tensor_offset(gate) + o_off_delta atIndex:4];
                [enc setBuffer:upbuf offset:ds4_gpu_tensor_offset(up) + o_off_delta atIndex:5];
                [enc setBuffer:midbuf offset:ds4_gpu_tensor_offset(mid) + o_off_delta atIndex:6];
                [enc setBytes:&clamp length:sizeof(clamp) atIndex:7];
                [enc setThreadgroupMemoryLength:2u * mv_dispatch.smem * (NSUInteger)chunk atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                     threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)mv_dispatch.nsg, 1)];
                done += chunk;
            }
            ds4_gpu_end_compute_encoder(cb, enc);
            return ds4_gpu_finish_command_buffer(cb, owned,
                                                 "shared expert multi-row fused gate/up") ? 1 : 0;
        }
        args.ne11 = (int32_t)n_tok;
        args.nb12 = n_tok * x_row_bytes;
        args.nb13 = args.nb12;
        args.ne1 = (int32_t)n_tok;
        const char *fn_name = "kernel_core_shared_gate_up_swiglu_q8_0";
        id<MTLComputePipelineState> pipeline =
            ds4_gpu_get_mul_mv_pipeline(fn_name, mv_dispatch.nsg);
        if (!pipeline) return 0;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:gate_wbuf offset:(NSUInteger)gate_inner atIndex:1];
        [enc setBuffer:up_wbuf offset:(NSUInteger)up_inner atIndex:2];
        [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(x) atIndex:3];
        [enc setBuffer:gatebuf offset:ds4_gpu_tensor_offset(gate) atIndex:4];
        [enc setBuffer:upbuf offset:ds4_gpu_tensor_offset(up) atIndex:5];
        [enc setBuffer:midbuf offset:ds4_gpu_tensor_offset(mid) atIndex:6];
        [enc setBytes:&clamp length:sizeof(clamp) atIndex:7];
        [enc setThreadgroupMemoryLength:2u * mv_dispatch.smem atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(
                ((NSUInteger)out_dim + (NSUInteger)mv_dispatch.nr0 - 1u) /
                    (NSUInteger)mv_dispatch.nr0,
                (NSUInteger)n_tok,
                1)
             threadsPerThreadgroup:
                MTLSizeMake(32, (NSUInteger)mv_dispatch.nsg, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(cb, owned, "shared expert scalar-row fused gate/up")) {
            return 0;
        }
    }

    return 1;
}

#define DS4_F16_ROWS_GROUP 8u
#define DS4_F16_ROWS_NR0 2

static bool ds4_gpu_f16_rows_exact_takes(const ds4_gpu_mv_dispatch *one_row, uint64_t n_tok) {
    return n_tok >= 2u && strcmp(one_row->function_name, "kernel_mul_mv_f16_f32_4") == 0 &&
           getenv("DS4_METAL_DISABLE_F16_ROWS_EXACT") == NULL;
}

static int ds4_gpu_encode_f16_mv_rows_part(
        id<MTLCommandBuffer>             cb,
        id<MTLComputePipelineState>      pipeline,
        ds4_gpu_f16_matvec_args          args,
        int16_t                          nr0,
        int16_t                          nsg,
        NSUInteger                       smem,
        uint64_t                         out_dim,
        uint64_t                         groups,
        id<MTLBuffer>                    wbuf,
        NSUInteger                       w_off,
        id<MTLBuffer>                    xbuf,
        NSUInteger                       x_off,
        id<MTLBuffer>                    outbuf,
        NSUInteger                       out_off) {
    if (!pipeline) return 0;
    args.nr0 = nr0;
    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    [enc setComputePipelineState:pipeline];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:wbuf offset:w_off atIndex:1];
    [enc setBuffer:xbuf offset:x_off atIndex:2];
    [enc setBuffer:outbuf offset:out_off atIndex:3];
    [enc setThreadgroupMemoryLength:smem atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)out_dim + (NSUInteger)nr0 - 1u) / (NSUInteger)nr0,
                                          (NSUInteger)groups,
                                          1)
         threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)nsg, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);
    return 1;
}

static int ds4_gpu_encode_f16_mv_rows_group(
        id<MTLCommandBuffer>             cb,
        ds4_gpu_f16_matvec_args          args,
        int16_t                          nsg,
        uint64_t                         rows,
        uint64_t                         out_dim,
        uint64_t                         groups,
        id<MTLBuffer>                    wbuf,
        NSUInteger                       w_off,
        id<MTLBuffer>                    xbuf,
        NSUInteger                       x_off,
        id<MTLBuffer>                    outbuf,
        NSUInteger                       out_off) {
    char fn[48];
    snprintf(fn, sizeof(fn), "kernel_mul_mv_f16_f32_4_rows%u", (unsigned)rows);
    return ds4_gpu_encode_f16_mv_rows_part(cb, ds4_gpu_get_mul_mv_pipeline(fn, nsg), args,
        DS4_F16_ROWS_NR0, nsg, 32u * DS4_F16_ROWS_NR0 * (NSUInteger)rows * sizeof(float),
        out_dim, groups, wbuf, w_off, xbuf, x_off, outbuf, out_off);
}

static int ds4_gpu_encode_f16_mv_rows(
        id<MTLCommandBuffer>             cb,
        const ds4_gpu_mv_dispatch       *one_row,
        uint64_t                         in_dim,
        uint64_t                         out_dim,
        uint64_t                         n_tok,
        id<MTLBuffer>                    wbuf,
        NSUInteger                       w_off,
        id<MTLBuffer>                    xbuf,
        NSUInteger                       x_off,
        id<MTLBuffer>                    outbuf,
        NSUInteger                       out_off) {
    const ds4_gpu_f16_matvec_args args = ds4_gpu_make_f16_mv_args(in_dim, out_dim);
    const uint64_t groups = n_tok / DS4_F16_ROWS_GROUP;
    const uint64_t rest = n_tok % DS4_F16_ROWS_GROUP;
    const NSUInteger rest_x = x_off + (NSUInteger)(groups * DS4_F16_ROWS_GROUP * in_dim * sizeof(float));
    const NSUInteger rest_out = out_off + (NSUInteger)(groups * DS4_F16_ROWS_GROUP * out_dim * sizeof(float));
    int ok = !groups ||
        ds4_gpu_encode_f16_mv_rows_group(cb, args, one_row->nsg, DS4_F16_ROWS_GROUP, out_dim, groups,
                                         wbuf, w_off, xbuf, x_off, outbuf, out_off);
    if (ok && rest == 1u) {
        ok = ds4_gpu_encode_f16_mv_rows_part(cb,
            ds4_gpu_get_mul_mv_pipeline(one_row->function_name, one_row->nsg), args,
            (int16_t)one_row->nr0, one_row->nsg, one_row->smem, out_dim, 1u, wbuf, w_off,
            xbuf, rest_x, outbuf, rest_out);
    } else if (ok && rest) {
        ok = ds4_gpu_encode_f16_mv_rows_group(cb, args, one_row->nsg, rest, out_dim, 1u,
                                              wbuf, w_off, xbuf, rest_x, outbuf, rest_out);
    }
    static bool said;
    if (ok && !said) {
        said = true;
        fprintf(stderr, "ds4: F16 exact rows: %llu rows of %llu->%llu in the rows kernel "
                        "(eight rows and two outputs a threadgroup)\n",
                (unsigned long long)n_tok, (unsigned long long)in_dim, (unsigned long long)out_dim);
    }
    return ok;
}

static int ds4_gpu_matmul_f16_tensor_impl(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok,
        uint64_t                class_rows,
        bool                    exact_rows) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (in_dim > UINT32_MAX || out_dim > UINT32_MAX || class_rows > UINT32_MAX || n_tok > class_rows) return 0;
    if (class_rows > 1u && g_verify_rows_exact > 4u && class_rows <= g_verify_rows_exact) exact_rows = true;

    @autoreleasepool {
        id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(x);
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out);
        const uint64_t x_bytes = n_tok * in_dim * sizeof(float);
        const uint64_t out_bytes = n_tok * out_dim * sizeof(float);
        if (!xbuf || !outbuf ||
            ds4_gpu_tensor_bytes(x) < x_bytes ||
            ds4_gpu_tensor_bytes(out) < out_bytes) {
            fprintf(stderr, "ds4: Metal F16 tensor matmul received undersized activation buffers\n");
            return 0;
        }

        const uint64_t row_bytes = in_dim * sizeof(uint16_t);
        const uint64_t weight_bytes = row_bytes * out_dim;
        if (weight_offset > model_size || weight_bytes > model_size - weight_offset) {
            fprintf(stderr, "ds4: Metal F16 tensor matmul range is outside the mapped model\n");
            return 0;
        }

        uint64_t inner_offset = 0;
        id<MTLBuffer> wbuf =
            ds4_gpu_wrap_model_range(model_map,
                                     model_size,
                                     weight_offset,
                                     weight_bytes,
                                     &inner_offset);
        if (!wbuf) return 0;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        if (g_draft_kernels && !exact_rows && class_rows >= 2 && class_rows <= 8 &&
            out_dim <= 64u && in_dim >= 1024u && (in_dim % 4u) == 0 &&
            ((inner_offset + ds4_gpu_tensor_offset(x)) % 8u) == 0) {
            id<MTLComputePipelineState> pso = ds4_gpu_get_pipeline("kernel_mul_mv_f16_f32_narrow_rows");
            if (pso) {
                const uint32_t in32 = (uint32_t)in_dim, n32 = (uint32_t)n_tok, out32 = (uint32_t)out_dim;
                id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
                [enc setComputePipelineState:pso];
                [enc setBytes:&in32 length:sizeof(in32) atIndex:0];
                [enc setBytes:&n32 length:sizeof(n32) atIndex:1];
                [enc setBytes:&out32 length:sizeof(out32) atIndex:2];
                [enc setBuffer:wbuf offset:(NSUInteger)inner_offset atIndex:3];
                [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(x) atIndex:4];
                [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(out) atIndex:5];
                NSUInteger nt = 1024u;
                while (nt > 256u && (nt > pso.maxTotalThreadsPerThreadgroup || in_dim / 4u < nt)) nt /= 2u;
                [enc setThreadgroupMemoryLength:(nt / 32u) * 8u * sizeof(float) atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)out_dim, 1, 1)
                     threadsPerThreadgroup:MTLSizeMake(nt, 1, 1)];
                ds4_gpu_end_compute_encoder(cb, enc);
                return ds4_gpu_finish_command_buffer(cb, owned, "draft narrow F16 rows") ? 1 : 0;
            }
        }

        if (class_rows == 1 || exact_rows) {
            ds4_gpu_f16_matvec_args mv_args = ds4_gpu_make_f16_mv_args(in_dim, out_dim);
            mv_args.ne11 = mv_args.ne1 = (int32_t)n_tok;
            mv_args.nb12 = mv_args.nb13 = n_tok * in_dim * sizeof(float);
            ds4_gpu_mv_dispatch mv_dispatch =
                ds4_gpu_make_plain_mv_dispatch(in_dim, 0);
            const int16_t nr0 = ds4_gpu_f16_mv_nr0(in_dim, out_dim, mv_dispatch.nr0);
            if (nr0 != mv_dispatch.nr0) {
                mv_dispatch.nr0 = nr0;
                mv_dispatch.smem = 32u * (uint32_t)nr0 * sizeof(float);
            }
            mv_args.nr0 = mv_dispatch.nr0;
            if (ds4_gpu_f16_rows_exact_takes(&mv_dispatch, n_tok)) {
                if (!ds4_gpu_encode_f16_mv_rows(cb, &mv_dispatch, in_dim, out_dim, n_tok,
                                                wbuf, (NSUInteger)inner_offset,
                                                xbuf, ds4_gpu_tensor_offset(x),
                                                outbuf, ds4_gpu_tensor_offset(out))) {
                    return 0;
                }
                return ds4_gpu_finish_command_buffer(cb, owned, "F16 tensor matvec, rows") ? 1 : 0;
            }
            id<MTLComputePipelineState> pipeline =
                ds4_gpu_get_mul_mv_pipeline(mv_dispatch.function_name, mv_dispatch.nsg);
            if (!pipeline) return 0;

            id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
            [enc setComputePipelineState:pipeline];
            [enc setBytes:&mv_args length:sizeof(mv_args) atIndex:0];
            [enc setBuffer:wbuf offset:(NSUInteger)inner_offset atIndex:1];
            [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(x) atIndex:2];
            [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(out) atIndex:3];
            if (mv_dispatch.smem) {
                [enc setThreadgroupMemoryLength:mv_dispatch.smem atIndex:0];
            }
            [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)out_dim + (NSUInteger)mv_dispatch.nr0 - 1u) / (NSUInteger)mv_dispatch.nr0,
                                                  (NSUInteger)n_tok,
                                                  1)
                 threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)mv_dispatch.nsg, 1)];
            ds4_gpu_end_compute_encoder(cb, enc);

            if (!ds4_gpu_finish_command_buffer(cb, owned, "F16 tensor matvec")) return 0;
            return 1;
        }

        const bool small_nax = n_tok == class_rows && !exact_rows &&
            (inner_offset % sizeof(uint16_t)) == 0u &&
            ds4_core_mm_small_nax_takes(in_dim, out_dim, n_tok);

        if (!small_nax && n_tok >= 2u && n_tok <= 16u && class_rows >= 2u && class_rows <= 16u &&
            in_dim >= 1024u && (in_dim % 4u) == 0 &&
            ds4_gpu_plain_mv_single_row(out_dim) &&
            ds4_gpu_make_plain_mv_dispatch(in_dim, 0).nsg == 8 &&
            getenv("DS4_METAL_DISABLE_F16_MV_TOK") == NULL) {
            ds4_gpu_f16_matvec_args mv_args = ds4_gpu_make_f16_mv_args(in_dim, out_dim);
            mv_args.nr0 = 2;
            const uint32_t dst_stride = (uint32_t)out_dim;
            id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
            for (uint32_t done = 0u; done < (uint32_t)n_tok; ) {
                const uint32_t chunk = ds4_gpu_tok8_chunk((uint32_t)n_tok - done);
                char tok_fn[48];
                snprintf(tok_fn, sizeof(tok_fn), "kernel_mul_mv_f16_f32_4_tok%u", (unsigned)chunk);
                id<MTLComputePipelineState> pipeline = ds4_gpu_get_mul_mv_pipeline(tok_fn, 8);
                if (!pipeline) {
                    ds4_gpu_end_compute_encoder(cb, enc);
                    return 0;
                }
                [enc setComputePipelineState:pipeline];
                [enc setBytes:&mv_args length:sizeof(mv_args) atIndex:0];
                [enc setBytes:&dst_stride length:sizeof(dst_stride) atIndex:1];
                [enc setBuffer:wbuf offset:(NSUInteger)inner_offset atIndex:2];
                [enc setBuffer:xbuf
                        offset:ds4_gpu_tensor_offset(x) + (NSUInteger)((uint64_t)done * in_dim * sizeof(float))
                       atIndex:3];
                [enc setBuffer:outbuf
                        offset:ds4_gpu_tensor_offset(out) + (NSUInteger)((uint64_t)done * out_dim * sizeof(float))
                       atIndex:4];
                [enc setThreadgroupMemoryLength:32u * 2u * (NSUInteger)chunk * sizeof(float) atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)out_dim + 1u) / 2u, 1, 1)
                     threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                done += chunk;
            }
            ds4_gpu_end_compute_encoder(cb, enc);
            if (!ds4_gpu_finish_command_buffer(cb, owned, "F16 tensor matvec, tokens")) return 0;
            return 1;
        }

        if (!small_nax && class_rows <= 8 && (in_dim % 128u) == 0) {
            const int16_t nsg = ds4_gpu_mv_ext_nsg();
            const int16_t nxpsg = ds4_gpu_mv_ext_nxpsg(in_dim, n_tok);
            const int16_t r1ptg = ds4_gpu_mv_ext_r1ptg(n_tok);
            const char *fn_name = ds4_gpu_mv_ext_name(0, r1ptg);
            id<MTLComputePipelineState> pipeline =
                fn_name ? ds4_gpu_get_mul_mv_ext_pipeline(fn_name, nsg, nxpsg) : nil;
            if (!pipeline) return 0;

            const int16_t nypsg = 32 / nxpsg;
            const uint64_t r0ptg = (uint64_t)nypsg * (uint64_t)nsg;
            ds4_gpu_mul_mv_ext_args args =
                ds4_gpu_make_mv_ext_args(in_dim, out_dim, n_tok, sizeof(uint16_t), row_bytes);

            id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
            [enc setComputePipelineState:pipeline];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:wbuf offset:(NSUInteger)inner_offset atIndex:1];
            [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(x) atIndex:2];
            [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(out) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)out_dim + (NSUInteger)r0ptg - 1u) / (NSUInteger)r0ptg,
                                                  ((NSUInteger)n_tok + (NSUInteger)r1ptg - 1u) / (NSUInteger)r1ptg,
                                                  1)
                 threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)nsg, 1)];
            ds4_gpu_end_compute_encoder(cb, enc);

            if (!ds4_gpu_finish_command_buffer(cb, owned, "F16 tensor mul_mv_ext")) return 0;
            return 1;
        }

        const bool tensor_class = small_nax ||
            (class_rows >= ds4_core_nax_min_rows() && ds4_gpu_matmul_core_rows(class_rows) >= 32u);
        if (n_tok < 32u && n_tok != class_rows && tensor_class &&
            ds4_core_mm_encode_tail(cb, DS4_CORE_MM_F16, in_dim, out_dim, n_tok, row_bytes,
                                    wbuf, (NSUInteger)inner_offset, xbuf, ds4_gpu_tensor_offset(x),
                                    outbuf, ds4_gpu_tensor_offset(out), NULL)) {
            if (!ds4_gpu_finish_command_buffer(cb, owned, "F16 tensor matmul rows of a larger class")) return 0;
            return 1;
        }

        if (!exact_rows && (small_nax || n_tok > 16u) &&
            ds4_core_mm_encode_rows(cb, DS4_CORE_MM_F16, in_dim, out_dim, n_tok, row_bytes, 192u,
                                    wbuf, (NSUInteger)inner_offset, xbuf, ds4_gpu_tensor_offset(x),
                                    outbuf, ds4_gpu_tensor_offset(out), NULL)) {
            if (!ds4_gpu_finish_command_buffer(cb, owned, "F16 tensor matmul")) return 0;
            return 1;
        }

        const uint64_t core_rows = tensor_class ? n_tok - n_tok % 32u : 0u;
        uint64_t rest_row0 = 0u, rest_rows = n_tok;
        if (core_rows >= 32u &&
            ds4_core_mm_encode(cb, DS4_CORE_MM_F16,
                               ds4_gpu_make_mm_args(in_dim, out_dim, core_rows, row_bytes), 1u,
                               wbuf, (NSUInteger)inner_offset,
                               xbuf, ds4_gpu_tensor_offset(x),
                               outbuf, ds4_gpu_tensor_offset(out), NULL)) {
            if (core_rows == n_tok) {
                if (!ds4_gpu_finish_command_buffer(cb, owned, "F16 tensor matmul")) return 0;
                return 1;
            }
            rest_row0 = core_rows;
            rest_rows = n_tok - core_rows;
            if (ds4_core_mm_encode_tail(cb, DS4_CORE_MM_F16, in_dim, out_dim, rest_rows, row_bytes,
                                        wbuf, (NSUInteger)inner_offset,
                                        xbuf, ds4_gpu_tensor_offset(x) + (NSUInteger)(rest_row0 * in_dim * sizeof(float)),
                                        outbuf, ds4_gpu_tensor_offset(out) + (NSUInteger)(rest_row0 * out_dim * sizeof(float)), NULL)) {
                if (!ds4_gpu_finish_command_buffer(cb, owned, "F16 tensor matmul")) return 0;
                return 1;
            }
        } else if (small_nax && n_tok < 32u &&
                   ds4_core_mm_encode_tail(cb, DS4_CORE_MM_F16, in_dim, out_dim, n_tok, row_bytes,
                                           wbuf, (NSUInteger)inner_offset,
                                           xbuf, ds4_gpu_tensor_offset(x),
                                           outbuf, ds4_gpu_tensor_offset(out), NULL)) {
            if (!ds4_gpu_finish_command_buffer(cb, owned, "F16 tensor matmul")) return 0;
            return 1;
        }

        const bool bc_inp = (in_dim % 32u) != 0;
        const bool bc_out = (out_dim % 64u) != 0 || (rest_rows % 32u) != 0;
        id<MTLComputePipelineState> pipeline =
            ds4_gpu_get_mul_mm_pipeline("kernel_mul_mm_f16_f32", bc_inp, bc_out);
        if (!pipeline) return 0;

        ds4_gpu_mul_mm_args args = ds4_gpu_make_mm_args(in_dim, out_dim, rest_rows, row_bytes);

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:wbuf offset:(NSUInteger)inner_offset atIndex:1];
        [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(x) + (NSUInteger)(rest_row0 * in_dim * sizeof(float)) atIndex:2];
        [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(out) + (NSUInteger)(rest_row0 * out_dim * sizeof(float)) atIndex:3];
        [enc setThreadgroupMemoryLength:(bc_out ? 8192u : 6144u) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)rest_rows + 31u) / 32u,
                                              ((NSUInteger)out_dim + 63u) / 64u,
                                              1)
             threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(cb, owned, "F16 tensor matmul")) return 0;
    }

    return 1;
}

int ds4_gpu_matmul_f16_tensor(ds4_gpu_tensor *out,
                            const void *model_map, uint64_t model_size,
                            uint64_t weight_offset, uint64_t in_dim,
                            uint64_t out_dim, const ds4_gpu_tensor *x,
                            uint64_t n_tok) {
    return ds4_gpu_matmul_f16_tensor_impl(out, model_map, model_size,
        weight_offset, in_dim, out_dim, x, n_tok, n_tok, false);
}

int ds4_gpu_matmul_f16_class_holds(uint64_t n_tok, uint64_t class_rows) {
    if (n_tok == class_rows) return n_tok != 0;
    if (!n_tok || n_tok > class_rows || class_rows <= 8u) return 0;
    return !getenv("DS4_CORE_MM_KERNEL") && ds4_core_mm_switched_off("DS4_CORE_MM_STAGED_SMALL") &&
        ds4_core_mm_switched_off("DS4_CORE_MM_SPLITK") && ds4_core_mm_tail_enabled();
}

int ds4_gpu_matmul_f16_tensor_class(ds4_gpu_tensor *out,
                                    const void *model_map, uint64_t model_size,
                                    uint64_t weight_offset, uint64_t in_dim,
                                    uint64_t out_dim, const ds4_gpu_tensor *x,
                                    uint64_t n_tok, uint64_t class_rows) {
    if (!ds4_gpu_matmul_f16_class_holds(n_tok, class_rows)) return 0;
    return ds4_gpu_matmul_f16_tensor_impl(out, model_map, model_size,
        weight_offset, in_dim, out_dim, x, n_tok, class_rows, false);
}

static float ds4_gpu_half_bits_to_float(uint16_t bits) {
    _Float16 h;
    memcpy(&h, &bits, sizeof(h));
    return (float)h;
}

static int ds4_e4m3_code(float q, uint8_t *code) {
    const uint8_t sign = signbit(q) ? 0x80u : 0u;
    const float a = fabsf(q);
    if (a == 0.0f) { *code = sign; return 1; }
    if (!(a <= 448.0f)) return 0;
    int e;
    const float m = frexpf(a, &e);
    int E = e - 1;
    if (E < -6) {
        const float n = ldexpf(a, 9);
        if (n != floorf(n) || n < 1.0f || n > 7.0f) return 0;
        *code = sign | (uint8_t)n;
        return 1;
    }
    const float frac = ldexpf(2.0f * m - 1.0f, 3);
    if (frac != floorf(frac) || E + 7 > 15 || (E + 7 == 15 && frac > 6.0f)) return 0;
    *code = sign | (uint8_t)((E + 7) << 3) | (uint8_t)frac;
    return 1;
}

int ds4_gpu_e4m3b_pack_f16(uint8_t *codes, float *scales, const uint16_t *w,
                           uint64_t cols, uint64_t rows) {
    if (!codes || !scales || !w || cols % 32u || rows % 32u) return 0;
    const uint64_t bc = cols / 32u;
    for (uint64_t rb = 0; rb < rows / 32u; rb++) {
        for (uint64_t cb = 0; cb < bc; cb++) {
            float amax = 0.0f;
            for (uint64_t r = rb * 32u; r < rb * 32u + 32u; r++)
                for (uint64_t c = cb * 32u; c < cb * 32u + 32u; c++) {
                    const float v = fabsf((float)ds4_gpu_half_bits_to_float(w[r * cols + c]));
                    if (!isfinite(v)) return 0;
                    if (v > amax) amax = v;
                }
            int k = 0;
            if (amax > 0.0f) {
                k = (int)ceilf(log2f(amax / 448.0f));
                while (ldexpf(448.0f, k) < amax) k++;
                while (ldexpf(448.0f, k - 1) >= amax) k--;
            }
            const float scale = ldexpf(1.0f, k);
            if (scale == 0.0f || !isfinite(scale)) return 0;
            scales[rb * bc + cb] = scale;
            for (uint64_t r = rb * 32u; r < rb * 32u + 32u; r++)
                for (uint64_t c = cb * 32u; c < cb * 32u + 32u; c++) {
                    const float v = (float)ds4_gpu_half_bits_to_float(w[r * cols + c]);
                    uint8_t code;
                    if (!ds4_e4m3_code(ldexpf(v, -k), &code)) return 0;
                    codes[r * cols + c] = code;
                }
        }
    }
    return 1;
}

int ds4_gpu_bf16w_pack_f32(uint16_t *dst, const float *w, uint64_t n) {
    if (!dst || !w) return 0;
    for (uint64_t i = 0; i < n; i++) {
        uint32_t bits;
        memcpy(&bits, &w[i], sizeof(bits));
        if (bits & 0xffffu) return 0;
        dst[i] = (uint16_t)(bits >> 16);
    }
    return 1;
}

static int ds4_gpu_matmul_bf16w_buffer(ds4_gpu_tensor *out, id<MTLBuffer> wbuf, NSUInteger woff,
                                       uint64_t in_dim, uint64_t out_dim, const ds4_gpu_tensor *x);

int ds4_gpu_matmul_bf16w_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *w16,
                                uint64_t in_dim, uint64_t out_dim, const ds4_gpu_tensor *x) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !w16 || ds4_gpu_tensor_bytes(w16) < in_dim * out_dim * sizeof(uint16_t)) return 0;
    return ds4_gpu_matmul_bf16w_buffer(out, ds4_gpu_tensor_buffer(w16), ds4_gpu_tensor_offset(w16),
                                       in_dim, out_dim, x);
}

static int ds4_gpu_matmul_bf16w_buffer_rows(ds4_gpu_tensor *out, id<MTLBuffer> wbuf, NSUInteger woff,
                                            uint64_t in_dim, uint64_t out_dim, const ds4_gpu_tensor *x,
                                            uint32_t rows);

static int ds4_gpu_matmul_bf16w_buffer(ds4_gpu_tensor *out, id<MTLBuffer> wbuf, NSUInteger woff,
                                       uint64_t in_dim, uint64_t out_dim, const ds4_gpu_tensor *x) {
    return ds4_gpu_matmul_bf16w_buffer_rows(out, wbuf, woff, in_dim, out_dim, x, 1u);
}

int ds4_gpu_matmul_bf16w_rows_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *w16,
                                     uint64_t in_dim, uint64_t out_dim, const ds4_gpu_tensor *x, uint32_t rows) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !w16 || rows == 0 || ds4_gpu_tensor_bytes(w16) < in_dim * out_dim * sizeof(uint16_t)) return 0;
    return ds4_gpu_matmul_bf16w_buffer_rows(out, ds4_gpu_tensor_buffer(w16), ds4_gpu_tensor_offset(w16),
                                            in_dim, out_dim, x, rows);
}

static int ds4_gpu_matmul_bf16w_buffer_rows(ds4_gpu_tensor *out, id<MTLBuffer> wbuf, NSUInteger woff,
                                            uint64_t in_dim, uint64_t out_dim, const ds4_gpu_tensor *x,
                                            uint32_t rows) {
    if (!out || !wbuf || !x || in_dim < 32u || in_dim % 4u || rows == 0) return 0;
    if (ds4_gpu_tensor_bytes(x) < (uint64_t)rows * in_dim * sizeof(float) ||
        ds4_gpu_tensor_bytes(out) < (uint64_t)rows * out_dim * sizeof(float)) return 0;
    @autoreleasepool {
        ds4_gpu_q8_0_matvec_args mv_args = ds4_gpu_make_f32_mv_args(in_dim, out_dim, rows);
        mv_args.nb00 = sizeof(uint16_t);
        mv_args.nb01 = in_dim * sizeof(uint16_t);
        mv_args.nb02 = mv_args.nb03 = mv_args.nb01 * out_dim;
        ds4_gpu_mv_dispatch mv_dispatch = ds4_gpu_make_plain_mv_dispatch(in_dim, 1);
        if (ds4_gpu_plain_mv_single_row(out_dim)) {
            mv_dispatch.nr0 = 1;
            mv_dispatch.smem = 32u * sizeof(float);
        }
        mv_args.nr0 = mv_dispatch.nr0;
        const NSUInteger groups = ((NSUInteger)out_dim + (NSUInteger)mv_dispatch.nr0 - 1u) /
                                  (NSUInteger)mv_dispatch.nr0;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        if (!enc) return 0;
        if (rows >= 2u && getenv("DS4_METAL_DISABLE_BF16W_MV_TOK") == NULL) {
            const uint32_t full = rows / 8u;
            const uint32_t rem = rows % 8u;
            if (full > 0u) {
                id<MTLComputePipelineState> p8 = ds4_gpu_get_mul_mv_pipeline("kernel_mul_mv_bf16w_f32_4_tok8",
                                                                             mv_dispatch.nsg);
                if (!p8) {
                    ds4_gpu_end_compute_encoder(cb, enc);
                    return 0;
                }
                [enc setComputePipelineState:p8];
                [enc setBytes:&mv_args length:sizeof(mv_args) atIndex:0];
                [enc setBuffer:wbuf offset:woff atIndex:1];
                [enc setBuffer:ds4_gpu_tensor_buffer(x) offset:ds4_gpu_tensor_offset(x) atIndex:2];
                [enc setBuffer:ds4_gpu_tensor_buffer(out) offset:ds4_gpu_tensor_offset(out) atIndex:3];
                [enc setThreadgroupMemoryLength:32u * (NSUInteger)mv_dispatch.nr0 * 8u * sizeof(float) atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(groups, full, 1)
                     threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)mv_dispatch.nsg, 1)];
            }
            if (rem > 0u) {
                char fn[48];
                if (rem == 1u) snprintf(fn, sizeof(fn), "kernel_mul_mv_bf16w_f32_4");
                else snprintf(fn, sizeof(fn), "kernel_mul_mv_bf16w_f32_4_tok%u", rem);
                id<MTLComputePipelineState> pr = ds4_gpu_get_mul_mv_pipeline(fn, mv_dispatch.nsg);
                if (!pr) {
                    ds4_gpu_end_compute_encoder(cb, enc);
                    return 0;
                }
                const NSUInteger x_off = ds4_gpu_tensor_offset(x) +
                    (NSUInteger)((uint64_t)full * 8u * in_dim * sizeof(float));
                const NSUInteger o_off = ds4_gpu_tensor_offset(out) +
                    (NSUInteger)((uint64_t)full * 8u * out_dim * sizeof(float));
                [enc setComputePipelineState:pr];
                [enc setBytes:&mv_args length:sizeof(mv_args) atIndex:0];
                [enc setBuffer:wbuf offset:woff atIndex:1];
                [enc setBuffer:ds4_gpu_tensor_buffer(x) offset:x_off atIndex:2];
                [enc setBuffer:ds4_gpu_tensor_buffer(out) offset:o_off atIndex:3];
                [enc setThreadgroupMemoryLength:32u * (NSUInteger)mv_dispatch.nr0 * (NSUInteger)rem * sizeof(float)
                                        atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                     threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)mv_dispatch.nsg, 1)];
            }
            ds4_gpu_end_compute_encoder(cb, enc);
            if (!ds4_gpu_finish_command_buffer(cb, owned, "BF16-weight tensor matvec, tokens")) return 0;
            return 1;
        }
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_mul_mv_pipeline(
            rows == 1u ? "kernel_mul_mv_bf16w_f32_4" : "kernel_mul_mv_bf16w_f32_4_rows", mv_dispatch.nsg);
        if (!pipeline) {
            ds4_gpu_end_compute_encoder(cb, enc);
            return 0;
        }
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&mv_args length:sizeof(mv_args) atIndex:0];
        [enc setBuffer:wbuf offset:woff atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(x) offset:ds4_gpu_tensor_offset(x) atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(out) offset:ds4_gpu_tensor_offset(out) atIndex:3];
        if (mv_dispatch.smem) [enc setThreadgroupMemoryLength:mv_dispatch.smem atIndex:0];
        [enc dispatchThreadgroups:rows == 1u ? MTLSizeMake(groups, 1, 1) : MTLSizeMake(rows, groups, 1)
             threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)mv_dispatch.nsg, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        if (!ds4_gpu_finish_command_buffer(cb, owned, "BF16-weight tensor matvec")) return 0;
    }
    return 1;
}

typedef struct {
    const void *map;
    uint64_t offset;
    ds4_gpu_tensor *codes, *scales, *w16;
} ds4_narrow_copy;
static ds4_narrow_copy g_narrow[512];
static uint32_t g_narrow_count;

int ds4_gpu_narrow_enabled(void) {
    static int on = -1;
    if (on < 0) on = getenv("DS4_METAL_DISABLE_NARROW_WEIGHTS") == NULL;
    return on;
}

uint64_t ds4_gpu_narrow_bytes(int f32_weight, uint64_t cols, uint64_t rows) {
    if (!ds4_gpu_narrow_enabled()) return 0;
    return f32_weight ? cols * rows * sizeof(uint16_t) :
                        cols * rows + (cols / 32u) * (rows / 32u) * sizeof(float);
}

static ds4_narrow_copy *ds4_narrow_find(const void *map, uint64_t offset) {
    for (uint32_t i = 0; i < g_narrow_count; i++)
        if (g_narrow[i].map == map && g_narrow[i].offset == offset) return &g_narrow[i];
    return NULL;
}

int ds4_gpu_narrow_build(const void *model_map, uint64_t model_size, uint64_t offset,
                         int f32_weight, uint64_t cols, uint64_t rows, uint64_t *file_bytes) {
    if (!ds4_gpu_narrow_enabled() || !model_map || !cols || !rows) return 0;
    ds4_narrow_copy *c = ds4_narrow_find(model_map, offset);
    if (c) return c->codes || c->w16;
    if (g_narrow_count == sizeof(g_narrow) / sizeof(g_narrow[0])) return 0;
    c = &g_narrow[g_narrow_count++];
    c->map = model_map;
    c->offset = offset;
    const uint64_t bytes = cols * rows * (f32_weight ? sizeof(float) : sizeof(uint16_t));
    if (offset > model_size || bytes > model_size - offset) return 0;
    const uint8_t *src = (const uint8_t *)model_map + offset;
    if (f32_weight) {
        uint16_t *w16 = malloc(cols * rows * sizeof(uint16_t));
        if (w16 && ds4_gpu_bf16w_pack_f32(w16, (const float *)src, cols * rows) &&
            (c->w16 = ds4_gpu_tensor_alloc(cols * rows * sizeof(uint16_t))) != NULL &&
            !ds4_gpu_tensor_write(c->w16, 0, w16, cols * rows * sizeof(uint16_t))) {
            ds4_gpu_tensor_free(c->w16);
            c->w16 = NULL;
        }
        free(w16);
    } else if (cols % 32u == 0 && rows % 32u == 0 && cols >= 128u) {
        uint8_t *codes = malloc(cols * rows);
        float *scales = malloc((rows / 32u) * (cols / 32u) * sizeof(float));
        if (codes && scales && ds4_gpu_e4m3b_pack_f16(codes, scales, (const uint16_t *)src, cols, rows)) {
            c->codes = ds4_gpu_tensor_alloc(cols * rows);
            c->scales = ds4_gpu_tensor_alloc((rows / 32u) * (cols / 32u) * sizeof(float));
            if (!c->codes || !c->scales || !ds4_gpu_tensor_write(c->codes, 0, codes, cols * rows) ||
                !ds4_gpu_tensor_write(c->scales, 0, scales, (rows / 32u) * (cols / 32u) * sizeof(float))) {
                ds4_gpu_tensor_free(c->codes);
                ds4_gpu_tensor_free(c->scales);
                c->codes = c->scales = NULL;
            }
        }
        free(codes);
        free(scales);
    }
    if ((c->codes || c->w16) && file_bytes) *file_bytes += bytes;
    return c->codes || c->w16;
}

int ds4_gpu_narrow_has(const void *model_map, uint64_t offset) {
    const ds4_narrow_copy *c = ds4_narrow_find(model_map, offset);
    return c && (c->codes || c->w16);
}

const ds4_gpu_tensor *ds4_gpu_narrow_w16(const void *model_map, uint64_t offset) {
    const ds4_narrow_copy *c = ds4_narrow_find(model_map, offset);
    return c ? c->w16 : NULL;
}

int ds4_gpu_matmul_narrow_tensor(ds4_gpu_tensor *out, const void *model_map, uint64_t offset,
                                 uint64_t in_dim, uint64_t out_dim, const ds4_gpu_tensor *x) {
    const ds4_narrow_copy *c = ds4_narrow_find(model_map, offset);
    if (!c) return 0;
    if (c->codes) return ds4_gpu_matmul_e4m3b_tensor(out, c->codes, c->scales, in_dim, out_dim, x);
    if (c->w16) return ds4_gpu_matmul_bf16w_tensor(out, c->w16, in_dim, out_dim, x);
    return 0;
}

void ds4_gpu_narrow_forget(const void *model_map) {
    uint32_t kept = 0;
    for (uint32_t i = 0; i < g_narrow_count; i++) {
        if (model_map && g_narrow[i].map != model_map) {
            g_narrow[kept++] = g_narrow[i];
            continue;
        }
        ds4_gpu_tensor_free(g_narrow[i].codes);
        ds4_gpu_tensor_free(g_narrow[i].scales);
        ds4_gpu_tensor_free(g_narrow[i].w16);
    }
    memset(&g_narrow[kept], 0, (g_narrow_count - kept) * sizeof(g_narrow[0]));
    g_narrow_count = kept;
}

int ds4_gpu_matmul_e4m3b_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *codes,
                                const ds4_gpu_tensor *scales, uint64_t in_dim,
                                uint64_t out_dim, const ds4_gpu_tensor *x) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !codes || !scales || !x || in_dim < 128u || in_dim % 32u || out_dim % 32u) return 0;
    if (ds4_gpu_tensor_bytes(codes) < in_dim * out_dim ||
        ds4_gpu_tensor_bytes(scales) < (in_dim / 32u) * (out_dim / 32u) * sizeof(float) ||
        ds4_gpu_tensor_bytes(x) < in_dim * sizeof(float) ||
        ds4_gpu_tensor_bytes(out) < out_dim * sizeof(float)) return 0;
    @autoreleasepool {
        ds4_gpu_f16_matvec_args mv_args = ds4_gpu_make_f16_mv_args(in_dim, out_dim);
        mv_args.nb00 = 1;
        mv_args.nb01 = in_dim;
        mv_args.nb02 = mv_args.nb03 = in_dim * out_dim;
        ds4_gpu_mv_dispatch mv_dispatch = ds4_gpu_make_plain_mv_dispatch(in_dim, 0);
        if (!g_quality_mode && (out_dim == 512u || out_dim == 1024u) && in_dim >= 4096u) {
            mv_dispatch.nr0 = 4;
            mv_dispatch.smem = 32u * 4u * sizeof(float);
        }
        if (ds4_gpu_plain_mv_single_row(out_dim)) {
            mv_dispatch.nr0 = 1;
            mv_dispatch.smem = 32u * sizeof(float);
        }
        mv_args.nr0 = mv_dispatch.nr0;
        id<MTLComputePipelineState> pipeline =
            ds4_gpu_get_mul_mv_pipeline("kernel_mul_mv_e4m3b_f32_4", mv_dispatch.nsg);
        if (!pipeline) return 0;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&mv_args length:sizeof(mv_args) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(codes) offset:ds4_gpu_tensor_offset(codes) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(x) offset:ds4_gpu_tensor_offset(x) atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(out) offset:ds4_gpu_tensor_offset(out) atIndex:3];
        [enc setBuffer:ds4_gpu_tensor_buffer(scales) offset:ds4_gpu_tensor_offset(scales) atIndex:4];
        [enc setThreadgroupMemoryLength:mv_dispatch.smem atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)out_dim + (NSUInteger)mv_dispatch.nr0 - 1u) /
                                                  (NSUInteger)mv_dispatch.nr0, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)mv_dispatch.nsg, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        if (!ds4_gpu_finish_command_buffer(cb, owned, "E4M3 tensor matvec")) return 0;
    }
    return 1;
}

enum {
    DS4_E4M3B_GRID,
    DS4_E4M3B_HELD,
    DS4_E4M3B_TOK,
};

static const char *const g_e4m3b_wide_forms[] = {
    [DS4_E4M3B_GRID] = "grid",
    [DS4_E4M3B_HELD] = "held",
};

static int ds4_e4m3b_wide_form(const char *name) {
    for (int i = DS4_E4M3B_GRID; name && i <= DS4_E4M3B_HELD; i++)
        if (!strcmp(name, g_e4m3b_wide_forms[i])) return i;
    return -1;
}

static int ds4_gpu_matmul_e4m3b_rows_encode(ds4_gpu_tensor *out, const ds4_gpu_tensor *codes,
                                            const ds4_gpu_tensor *scales, uint64_t in_dim,
                                            uint64_t out_dim, const ds4_gpu_tensor *x, uint32_t rows,
                                            int form) {
    const bool grid = form == DS4_E4M3B_GRID;
    if (ds4_gpu_tensor_bytes(codes) < in_dim * out_dim ||
        ds4_gpu_tensor_bytes(scales) < (in_dim / 32u) * (out_dim / 32u) * sizeof(float)) return 0;
    @autoreleasepool {
        ds4_gpu_f16_matvec_args mv_args = ds4_gpu_make_f16_mv_args(in_dim, out_dim);
        mv_args.nb00 = 1;
        mv_args.nb01 = in_dim;
        mv_args.nb02 = mv_args.nb03 = in_dim * out_dim;
        ds4_gpu_mv_dispatch mv_dispatch = ds4_gpu_make_plain_mv_dispatch(in_dim, 0);
        if (!g_quality_mode && (out_dim == 512u || out_dim == 1024u) && in_dim >= 4096u) mv_dispatch.nr0 = 4;
        if (ds4_gpu_plain_mv_single_row(out_dim)) mv_dispatch.nr0 = 1;
        if (form == DS4_E4M3B_HELD && mv_dispatch.nr0 != 2) return 0;
        mv_args.nr0 = mv_dispatch.nr0;
        const NSUInteger groups = ((NSUInteger)out_dim + (NSUInteger)mv_dispatch.nr0 - 1u) /
                                  (NSUInteger)mv_dispatch.nr0;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        if (grid) {
            id<MTLComputePipelineState> pipeline =
                ds4_gpu_get_mul_mv_pipeline("kernel_mul_mv_e4m3b_f32_4", mv_dispatch.nsg);
            if (!pipeline) {
                ds4_gpu_end_compute_encoder(cb, enc);
                return 0;
            }
            [enc setComputePipelineState:pipeline];
            [enc setBytes:&mv_args length:sizeof(mv_args) atIndex:0];
            [enc setBuffer:ds4_gpu_tensor_buffer(codes) offset:ds4_gpu_tensor_offset(codes) atIndex:1];
            [enc setBuffer:ds4_gpu_tensor_buffer(x) offset:ds4_gpu_tensor_offset(x) atIndex:2];
            [enc setBuffer:ds4_gpu_tensor_buffer(out) offset:ds4_gpu_tensor_offset(out) atIndex:3];
            [enc setBuffer:ds4_gpu_tensor_buffer(scales) offset:ds4_gpu_tensor_offset(scales) atIndex:4];
            [enc setThreadgroupMemoryLength:32u * (NSUInteger)mv_dispatch.nr0 * sizeof(float) atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(groups, rows, 1)
                 threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)mv_dispatch.nsg, 1)];
        } else {
            for (uint32_t done = 0u; done < rows; ) {
                const uint32_t chunk = ds4_gpu_tok8_chunk(rows - done);
                char fn[48];
                snprintf(fn, sizeof(fn), "kernel_mul_mv_e4m3b_f32_4_%s%u",
                         form == DS4_E4M3B_HELD ? "held" : "tok", chunk);
                id<MTLComputePipelineState> pipeline = ds4_gpu_get_mul_mv_pipeline(fn, mv_dispatch.nsg);
                if (!pipeline) {
                    ds4_gpu_end_compute_encoder(cb, enc);
                    return 0;
                }
                [enc setComputePipelineState:pipeline];
                [enc setBytes:&mv_args length:sizeof(mv_args) atIndex:0];
                [enc setBuffer:ds4_gpu_tensor_buffer(codes) offset:ds4_gpu_tensor_offset(codes) atIndex:1];
                [enc setBuffer:ds4_gpu_tensor_buffer(x)
                        offset:ds4_gpu_tensor_offset(x) + (NSUInteger)((uint64_t)done * in_dim * sizeof(float))
                       atIndex:2];
                [enc setBuffer:ds4_gpu_tensor_buffer(out)
                        offset:ds4_gpu_tensor_offset(out) + (NSUInteger)((uint64_t)done * out_dim * sizeof(float))
                       atIndex:3];
                [enc setBuffer:ds4_gpu_tensor_buffer(scales) offset:ds4_gpu_tensor_offset(scales) atIndex:4];
                [enc setThreadgroupMemoryLength:32u * (NSUInteger)mv_dispatch.nr0 * (NSUInteger)chunk * sizeof(float)
                                        atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(groups, 1u, 1)
                     threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)mv_dispatch.nsg, 1)];
                done += chunk;
            }
        }
        ds4_gpu_end_compute_encoder(cb, enc);
        if (!ds4_gpu_finish_command_buffer(cb, owned, grid ? "E4M3-block weight matvec, one-row kernel over rows"
                                                           : "E4M3-block weight matvec, rows")) return 0;
    }
    return 1;
}

static bool ds4_gpu_matmul_e4m3b_rows_fit(const ds4_gpu_tensor *out, const ds4_gpu_tensor *codes,
                                          const ds4_gpu_tensor *scales, uint64_t in_dim, uint64_t out_dim,
                                          const ds4_gpu_tensor *x, uint32_t rows) {
    return out && codes && scales && x && rows && in_dim >= 128u && !(in_dim % 32u) && !(out_dim % 32u) &&
        ds4_gpu_tensor_bytes(x) >= rows * in_dim * sizeof(float) &&
        ds4_gpu_tensor_bytes(out) >= rows * out_dim * sizeof(float);
}

int ds4_gpu_matmul_e4m3b_form_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *codes,
                                     const ds4_gpu_tensor *scales, uint64_t in_dim,
                                     uint64_t out_dim, const ds4_gpu_tensor *x, uint32_t rows,
                                     const char *form) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    const int f = ds4_e4m3b_wide_form(form);
    if (f < 0 || rows < 2u || rows > 16u ||
        !ds4_gpu_matmul_e4m3b_rows_fit(out, codes, scales, in_dim, out_dim, x, rows)) return 0;
    return ds4_gpu_matmul_e4m3b_rows_encode(out, codes, scales, in_dim, out_dim, x, rows, f);
}

int ds4_gpu_matmul_e4m3b_rows_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *codes,
                                     const ds4_gpu_tensor *scales, uint64_t in_dim,
                                     uint64_t out_dim, const ds4_gpu_tensor *x, uint32_t rows) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!ds4_gpu_matmul_e4m3b_rows_fit(out, codes, scales, in_dim, out_dim, x, rows)) return 0;
    static int no_tok = -1;
    if (no_tok < 0) no_tok = getenv("DS4_METAL_DISABLE_E4M3B_TOK") != NULL;
    if (rows == 1u || rows > 16u || no_tok) {
        int ok = 1;
        for (uint32_t r = 0; ok && r < rows; r++) {
            ds4_gpu_tensor *xr = ds4_gpu_tensor_view((ds4_gpu_tensor *)x, (uint64_t)r * in_dim * sizeof(float),
                                                     in_dim * sizeof(float));
            ds4_gpu_tensor *yr = ds4_gpu_tensor_view(out, (uint64_t)r * out_dim * sizeof(float),
                                                     out_dim * sizeof(float));
            ok = xr && yr && ds4_gpu_matmul_e4m3b_tensor(yr, codes, scales, in_dim, out_dim, xr);
            ds4_gpu_tensor_free(xr); ds4_gpu_tensor_free(yr);
        }
        return ok;
    }
    if (in_dim <= 512u * (uint64_t)ds4_gpu_make_plain_mv_dispatch(in_dim, 0).nsg)
        return ds4_gpu_matmul_e4m3b_rows_encode(out, codes, scales, in_dim, out_dim, x, rows, DS4_E4M3B_TOK);
    static int chosen = -1;
    if (chosen < 0) {
        const char *name = getenv("DS4_CORE_E4M3_WIDE_ROWS");
        chosen = ds4_e4m3b_wide_form(name);
        if (chosen < 0) {
            chosen = DS4_E4M3B_HELD;
            if (name)
                fprintf(stderr, "ds4: DS4_CORE_E4M3_WIDE_ROWS=%s names no form (held, grid); the default, held, "
                                "runs\n", name);
        }
    }
    int form = chosen;
    int ok = form == DS4_E4M3B_HELD &&
        ds4_gpu_matmul_e4m3b_rows_encode(out, codes, scales, in_dim, out_dim, x, rows, DS4_E4M3B_HELD);
    if (!ok) {
        form = DS4_E4M3B_GRID;
        ok = ds4_gpu_matmul_e4m3b_rows_encode(out, codes, scales, in_dim, out_dim, x, rows, DS4_E4M3B_GRID);
    }
    static bool said[2];
    if (ok && !said[form]) {
        said[form] = true;
        fprintf(stderr, "ds4: E4M3 wide rows: %u rows of %llu->%llu in the %s form%s\n", rows,
                (unsigned long long)in_dim, (unsigned long long)out_dim, g_e4m3b_wide_forms[form],
                form != chosen ? " (held did not take this shape)" :
                form == DS4_E4M3B_HELD ? " (DS4_CORE_E4M3_WIDE_ROWS=grid runs the grid form)" :
                "");
    }
    return ok;
}

int ds4_gpu_matmul_narrow_rows_tensor(ds4_gpu_tensor *out, const void *model_map, uint64_t offset,
                                      uint64_t in_dim, uint64_t out_dim, const ds4_gpu_tensor *x,
                                      uint32_t rows) {
    const ds4_narrow_copy *c = ds4_narrow_find(model_map, offset);
    if (!c) return 0;
    if (c->codes) return ds4_gpu_matmul_e4m3b_rows_tensor(out, c->codes, c->scales, in_dim, out_dim, x, rows);
    if (c->w16) return ds4_gpu_matmul_bf16w_rows_tensor(out, c->w16, in_dim, out_dim, x, rows);
    return 0;
}

int ds4_gpu_matmul_narrow_rows_exact_tensor(ds4_gpu_tensor *out, const void *model_map, uint64_t offset,
                                            uint64_t in_dim, uint64_t out_dim, const ds4_gpu_tensor *x,
                                            uint32_t rows) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    const ds4_narrow_copy *c = ds4_narrow_find(model_map, offset);
    if (!c || rows == 0) return 0;
    if (c->w16) return ds4_gpu_matmul_bf16w_rows_tensor(out, c->w16, in_dim, out_dim, x, rows);
    if (!c->codes) return 0;
    if (rows == 1u) return ds4_gpu_matmul_e4m3b_tensor(out, c->codes, c->scales, in_dim, out_dim, x);
    if (!ds4_gpu_matmul_e4m3b_rows_fit(out, c->codes, c->scales, in_dim, out_dim, x, rows)) return 0;
    return ds4_gpu_matmul_e4m3b_rows_encode(out, c->codes, c->scales, in_dim, out_dim, x, rows, DS4_E4M3B_GRID);
}


int ds4_gpu_matmul_f16_pair_tensor(
        ds4_gpu_tensor       *out_a,
        ds4_gpu_tensor       *out_b,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_a_offset,
        uint64_t                weight_b_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (in_dim > UINT32_MAX || out_dim > UINT32_MAX || n_tok != 1 || (in_dim & 3u) != 0) return 0;

    @autoreleasepool {
        id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(x);
        id<MTLBuffer> outabuf = ds4_gpu_tensor_buffer(out_a);
        id<MTLBuffer> outbbuf = ds4_gpu_tensor_buffer(out_b);
        const uint64_t x_bytes = in_dim * sizeof(float);
        const uint64_t out_bytes = out_dim * sizeof(float);
        if (!xbuf || !outabuf || !outbbuf ||
            ds4_gpu_tensor_bytes(x) < x_bytes ||
            ds4_gpu_tensor_bytes(out_a) < out_bytes ||
            ds4_gpu_tensor_bytes(out_b) < out_bytes) {
            fprintf(stderr, "ds4: Metal F16 paired matvec received undersized activation buffers\n");
            return 0;
        }

        const uint64_t row_bytes = in_dim * sizeof(uint16_t);
        const uint64_t weight_bytes = row_bytes * out_dim;
        if (weight_a_offset > model_size || weight_bytes > model_size - weight_a_offset ||
            weight_b_offset > model_size || weight_bytes > model_size - weight_b_offset) {
            fprintf(stderr, "ds4: Metal F16 paired matvec range is outside the mapped model\n");
            return 0;
        }

        uint64_t inner_a = 0;
        uint64_t inner_b = 0;
        id<MTLBuffer> wabuf = ds4_gpu_wrap_model_range(model_map, model_size,
                                                         weight_a_offset, weight_bytes,
                                                         &inner_a);
        id<MTLBuffer> wbbuf = ds4_gpu_wrap_model_range(model_map, model_size,
                                                         weight_b_offset, weight_bytes,
                                                         &inner_b);
        if (!wabuf || !wbbuf) return 0;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        ds4_gpu_f16_matvec_args mv_args = ds4_gpu_make_f16_mv_args(in_dim, out_dim);
        ds4_gpu_mv_dispatch mv_dispatch = ds4_gpu_make_plain_mv_dispatch(in_dim, 0);
        if (ds4_gpu_use_compressor_pair_nr4() &&
            (out_dim == 512u || out_dim == 1024u) && in_dim >= 4096u) {
            mv_dispatch.nr0 = 4;
            mv_dispatch.smem = 32u * 4u * sizeof(float);
        }
        mv_args.nr0 = mv_dispatch.nr0;
        id<MTLComputePipelineState> pipeline =
            ds4_gpu_get_mul_mv_pipeline("kernel_mul_mv_f16_f32_pair_4", mv_dispatch.nsg);
        if (!pipeline) return 0;

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&mv_args length:sizeof(mv_args) atIndex:0];
        [enc setBuffer:wabuf offset:(NSUInteger)inner_a atIndex:1];
        [enc setBuffer:wbbuf offset:(NSUInteger)inner_b atIndex:2];
        [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(x) atIndex:3];
        [enc setBuffer:outabuf offset:ds4_gpu_tensor_offset(out_a) atIndex:4];
        [enc setBuffer:outbbuf offset:ds4_gpu_tensor_offset(out_b) atIndex:5];
        if (mv_dispatch.smem) {
            [enc setThreadgroupMemoryLength:mv_dispatch.smem atIndex:0];
        }
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)out_dim + (NSUInteger)mv_dispatch.nr0 - 1u) / (NSUInteger)mv_dispatch.nr0,
                                              1,
                                              1)
             threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)mv_dispatch.nsg, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(cb, owned, "F16 paired matvec")) return 0;
    }

    return 1;
}

static int ds4_gpu_matmul_f32_impl(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok,
        uint64_t                plan_tok) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (in_dim > UINT32_MAX || out_dim > UINT32_MAX || n_tok == 0 || n_tok > UINT32_MAX) return 0;
    if (in_dim > UINT64_MAX / n_tok / sizeof(float) ||
        out_dim > UINT64_MAX / n_tok / sizeof(float)) {
        return 0;
    }

    @autoreleasepool {
        id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(x);
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out);
        const uint64_t x_bytes = n_tok * in_dim * sizeof(float);
        const uint64_t out_bytes = n_tok * out_dim * sizeof(float);
        if (!xbuf || !outbuf ||
            ds4_gpu_tensor_bytes(x) < x_bytes ||
            ds4_gpu_tensor_bytes(out) < out_bytes) {
            fprintf(stderr, "ds4: Metal F32 tensor matmul received undersized activation buffers\n");
            return 0;
        }

        const uint64_t row_bytes = in_dim * sizeof(float);
        const uint64_t weight_bytes = row_bytes * out_dim;
        if (weight_offset > model_size || weight_bytes > model_size - weight_offset) {
            fprintf(stderr, "ds4: Metal F32 tensor matmul range is outside the mapped model\n");
            return 0;
        }

        uint64_t inner_offset = 0;
        id<MTLBuffer> wbuf =
            ds4_gpu_wrap_model_range(model_map,
                                     model_size,
                                     weight_offset,
                                     weight_bytes,
                                     &inner_offset);
        if (!wbuf) return 0;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        if (plan_tok == 1) {
            ds4_gpu_q8_0_matvec_args mv_args = ds4_gpu_make_f32_mv_args(in_dim, out_dim, 1);
            ds4_gpu_mv_dispatch mv_dispatch = ds4_gpu_make_plain_mv_dispatch(in_dim, 1);
            if (!ds4_gpu_f32_mv_wide(&mv_dispatch, in_dim, out_dim) && ds4_gpu_plain_mv_single_row(out_dim)) {
                mv_dispatch.nr0 = 1;
                mv_dispatch.smem = 32u * sizeof(float);
            }
            mv_args.nr0 = mv_dispatch.nr0;
            id<MTLComputePipelineState> pipeline =
                ds4_gpu_get_mul_mv_pipeline(mv_dispatch.function_name, mv_dispatch.nsg);
            if (!pipeline) return 0;

            id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
            [enc setComputePipelineState:pipeline];
            [enc setBytes:&mv_args length:sizeof(mv_args) atIndex:0];
            [enc setBuffer:wbuf offset:(NSUInteger)inner_offset atIndex:1];
            [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(x) atIndex:2];
            [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(out) atIndex:3];
            if (mv_dispatch.smem) {
                [enc setThreadgroupMemoryLength:mv_dispatch.smem atIndex:0];
            }
            [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)out_dim + (NSUInteger)mv_dispatch.nr0 - 1u) / (NSUInteger)mv_dispatch.nr0,
                                                  1,
                                                  1)
                 threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)mv_dispatch.nsg, 1)];
            ds4_gpu_end_compute_encoder(cb, enc);

            if (!ds4_gpu_finish_command_buffer(cb, owned, "F32 tensor matvec")) return 0;
            return 1;
        }

        const bool router_batch = in_dim == 5120u && out_dim == 384u &&
            plan_tok >= 32u && !g_quality_mode &&
            !getenv("DS4_METAL_DISABLE_V41_ROUTER_BATCH");
        const bool any_mm = plan_tok >= 17u && out_dim >= 1u && (in_dim % 32u) == 0 &&
            !g_quality_mode && ds4_gpu_env_bool("DS4_METAL_F32_PREFILL_MM") != 0;
        if ((router_batch && plan_tok >= 256u && !getenv("DS4_METAL_DISABLE_V41_ROUTER_MM")) || any_mm) {
            if (router_batch && plan_tok >= 256u && getenv("DS4_METAL_DISABLE_F32_NAX") == NULL &&
                ds4_gpu_env_bool("DS4_METAL_V41_ROUTER_NAX") > 0) {
                if (ds4_core_mm_encode_f32_bf16split_bm64(
                        cb, ds4_gpu_make_mm_args(in_dim, out_dim, n_tok, row_bytes),
                        wbuf, (NSUInteger)inner_offset, xbuf, ds4_gpu_tensor_offset(x),
                        outbuf, ds4_gpu_tensor_offset(out))) {
                    return ds4_gpu_finish_command_buffer(cb, owned, "F32 router prefill BF16-split NAX matmul");
                }
            }
            if (!router_batch && getenv("DS4_METAL_DISABLE_F32_NAX") == NULL) {
                const int nax_ok = (n_tok % 32u) == 0u && n_tok >= 32u
                    ? ds4_core_mm_encode(cb, DS4_CORE_MM_F32,
                                         ds4_gpu_make_mm_args(in_dim, out_dim, n_tok, row_bytes), 1u,
                                         wbuf, (NSUInteger)inner_offset, xbuf, ds4_gpu_tensor_offset(x),
                                         outbuf, ds4_gpu_tensor_offset(out), NULL)
                    : ds4_core_mm_encode_rows(cb, DS4_CORE_MM_F32, in_dim, out_dim, n_tok, row_bytes, 17u,
                                              wbuf, (NSUInteger)inner_offset, xbuf, ds4_gpu_tensor_offset(x),
                                              outbuf, ds4_gpu_tensor_offset(out), NULL);
                if (nax_ok) {
                    return ds4_gpu_finish_command_buffer(cb, owned, "F32 router prefill NAX matmul");
                }
            }
            if ((out_dim % 64u) == 0u && plan_tok >= 256u) {
                const bool bc_out = (n_tok % 32u) != 0;
                id<MTLComputePipelineState> pipeline =
                    ds4_gpu_get_mul_mm_pipeline("kernel_mul_mm_f32_f32_full", false, bc_out);
                if (!pipeline) return 0;
                ds4_gpu_mul_mm_args args = ds4_gpu_make_mm_args(in_dim, out_dim, n_tok, row_bytes);
                id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
                if (!enc) return 0;
                [enc setComputePipelineState:pipeline];
                [enc setBytes:&args length:sizeof(args) atIndex:0];
                [enc setBuffer:wbuf offset:(NSUInteger)inner_offset atIndex:1];
                [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(x) atIndex:2];
                [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(out) atIndex:3];
                [enc setThreadgroupMemoryLength:12288u atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)n_tok + 31u)/32u,
                                                      (NSUInteger)out_dim/64u, 1)
                     threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                ds4_gpu_end_compute_encoder(cb, enc);
                return ds4_gpu_finish_command_buffer(cb, owned, "F32 router prefill matmul");
            }
        }

        if ((plan_tok <= 16 || router_batch) && (in_dim % 128u) == 0) {
            const int16_t nsg = router_batch ? 2 : ds4_gpu_mv_ext_nsg();
            const int16_t nxpsg = ds4_gpu_mv_ext_nxpsg(in_dim, n_tok);
            const int16_t r1ptg = ds4_gpu_mv_ext_r1ptg(n_tok);
            const char *fn_name = ds4_gpu_mv_ext_f32_name(r1ptg);
            id<MTLComputePipelineState> pipeline =
                fn_name ? ds4_gpu_get_mul_mv_ext_pipeline(fn_name, nsg, nxpsg) : nil;
            if (!pipeline) return 0;

            const int16_t nypsg = 32 / nxpsg;
            const uint64_t r0ptg = (uint64_t)nypsg * (uint64_t)nsg;
            ds4_gpu_mul_mv_ext_args args =
                ds4_gpu_make_mv_ext_args(in_dim, out_dim, n_tok, sizeof(float), row_bytes);

            id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
            [enc setComputePipelineState:pipeline];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:wbuf offset:(NSUInteger)inner_offset atIndex:1];
            [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(x) atIndex:2];
            [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(out) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)out_dim + (NSUInteger)r0ptg - 1u) / (NSUInteger)r0ptg,
                                                  ((NSUInteger)n_tok + (NSUInteger)r1ptg - 1u) / (NSUInteger)r1ptg,
                                                  1)
                 threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)nsg, 1)];
            ds4_gpu_end_compute_encoder(cb, enc);

            if (!ds4_gpu_finish_command_buffer(cb, owned, "F32 tensor mul_mv_ext")) return 0;
            return 1;
        }

        {
            ds4_gpu_q8_0_matvec_args mv_args = ds4_gpu_make_f32_mv_args(in_dim, out_dim, n_tok);
            ds4_gpu_mv_dispatch mv_dispatch = ds4_gpu_make_plain_mv_dispatch(in_dim, 1);
            mv_args.nr0 = mv_dispatch.nr0;
            id<MTLComputePipelineState> pipeline =
                ds4_gpu_get_mul_mv_pipeline(mv_dispatch.function_name, mv_dispatch.nsg);
            if (!pipeline) return 0;

            id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
            [enc setComputePipelineState:pipeline];
            [enc setBytes:&mv_args length:sizeof(mv_args) atIndex:0];
            [enc setBuffer:wbuf offset:(NSUInteger)inner_offset atIndex:1];
            [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(x) atIndex:2];
            [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(out) atIndex:3];
            if (mv_dispatch.smem) {
                [enc setThreadgroupMemoryLength:mv_dispatch.smem atIndex:0];
            }
            [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)out_dim + (NSUInteger)mv_dispatch.nr0 - 1u) / (NSUInteger)mv_dispatch.nr0,
                                                  (NSUInteger)n_tok,
                                                  1)
                 threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)mv_dispatch.nsg, 1)];
            ds4_gpu_end_compute_encoder(cb, enc);

            if (!ds4_gpu_finish_command_buffer(cb, owned, "F32 tensor matmul")) return 0;
        }
    }

    return 1;
}

int ds4_gpu_matmul_f32_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok) {
    return ds4_gpu_matmul_f32_impl(out, model_map, model_size, weight_offset, in_dim, out_dim, x, n_tok, n_tok);
}

int ds4_gpu_matmul_f32_plan_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok,
        uint64_t                plan_tok) {
    return ds4_gpu_matmul_f32_impl(out, model_map, model_size, weight_offset, in_dim, out_dim, x, n_tok,
                                   plan_tok > n_tok ? plan_tok : n_tok);
}

int ds4_gpu_matmul_f32_rows_exact_tensor(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              in_dim,
        uint64_t              out_dim,
        const ds4_gpu_tensor *x,
        uint64_t              n_tok) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (n_tok < 2u || n_tok > 16u || in_dim < 32u || (in_dim % 4u) != 0 ||
        in_dim > UINT32_MAX || out_dim > UINT32_MAX ||
        getenv("DS4_METAL_DISABLE_F32_MV_TOK") != NULL) {
        return 0;
    }

    @autoreleasepool {
        id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(x);
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out);
        if (!xbuf || !outbuf ||
            ds4_gpu_tensor_bytes(x) < n_tok * in_dim * sizeof(float) ||
            ds4_gpu_tensor_bytes(out) < n_tok * out_dim * sizeof(float)) {
            return 0;
        }
        const uint64_t row_bytes = in_dim * sizeof(float);
        const uint64_t weight_bytes = row_bytes * out_dim;
        if (weight_offset > model_size || weight_bytes > model_size - weight_offset) return 0;

        uint64_t inner_offset = 0;
        id<MTLBuffer> wbuf =
            ds4_gpu_wrap_model_range(model_map, model_size, weight_offset,
                                     weight_bytes, &inner_offset);
        if (!wbuf) return 0;

        ds4_gpu_q8_0_matvec_args mv_args = ds4_gpu_make_f32_mv_args(in_dim, out_dim, 1);
        ds4_gpu_mv_dispatch mv_dispatch = ds4_gpu_make_plain_mv_dispatch(in_dim, 1);
        if (strcmp(mv_dispatch.function_name, "kernel_mul_mv_f32_f32_4") != 0) return 0;
        if (!ds4_gpu_f32_mv_wide(&mv_dispatch, in_dim, out_dim) && ds4_gpu_plain_mv_single_row(out_dim))
            mv_dispatch.nr0 = 1;
        mv_args.nr0 = mv_dispatch.nr0;
        const NSUInteger groups = ((NSUInteger)out_dim + (NSUInteger)mv_dispatch.nr0 - 1u) /
                                  (NSUInteger)mv_dispatch.nr0;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        for (uint32_t done = 0u; done < (uint32_t)n_tok; ) {
            const uint32_t chunk = ds4_gpu_tok8_chunk((uint32_t)n_tok - done);
            char tok_fn[48];
            snprintf(tok_fn, sizeof(tok_fn), "kernel_mul_mv_f32_f32_4_tok%u", (unsigned)chunk);
            id<MTLComputePipelineState> pipeline =
                ds4_gpu_get_mul_mv_pipeline(tok_fn, mv_dispatch.nsg);
            if (!pipeline) {
                ds4_gpu_end_compute_encoder(cb, enc);
                return 0;
            }
            [enc setComputePipelineState:pipeline];
            [enc setBytes:&mv_args length:sizeof(mv_args) atIndex:0];
            [enc setBuffer:wbuf offset:(NSUInteger)inner_offset atIndex:1];
            [enc setBuffer:xbuf
                    offset:ds4_gpu_tensor_offset(x) + (NSUInteger)((uint64_t)done * in_dim * sizeof(float))
                   atIndex:2];
            [enc setBuffer:outbuf
                    offset:ds4_gpu_tensor_offset(out) + (NSUInteger)((uint64_t)done * out_dim * sizeof(float))
                   atIndex:3];
            [enc setThreadgroupMemoryLength:32u * (NSUInteger)mv_dispatch.nr0 *
                                            (NSUInteger)chunk * sizeof(float)
                                    atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)mv_dispatch.nsg, 1)];
            done += chunk;
        }
        ds4_gpu_end_compute_encoder(cb, enc);
        if (!ds4_gpu_finish_command_buffer(cb, owned, "F32 multi-row exact matvec")) return 0;
    }
    return 1;
}

static int ds4_gpu_matmul_f32_rows_exact_split(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              in_dim,
        uint64_t              out_dim,
        const ds4_gpu_tensor *x,
        uint32_t              n_rows) {
    enum { F32_ROWS_MAX = 8 };
    if (n_rows == 1u) return ds4_gpu_matmul_f32_tensor(out, model_map, model_size, weight_offset, in_dim, out_dim, x, 1);
    if (n_rows <= F32_ROWS_MAX &&
        ds4_gpu_matmul_f32_rows_exact_tensor(out, model_map, model_size, weight_offset, in_dim, out_dim, x, n_rows)) {
        return 1;
    }
    const uint32_t step = n_rows <= F32_ROWS_MAX ? 1u : F32_ROWS_MAX;
    const uint64_t in_row = in_dim * sizeof(float), out_row = out_dim * sizeof(float);
    int ok = 1;
    for (uint32_t r = 0; ok && r < n_rows; r += step) {
        const uint32_t n = n_rows - r < step ? n_rows - r : step;
        ds4_gpu_tensor *out_r = ds4_gpu_tensor_view(out, (uint64_t)r * out_row, (uint64_t)n * out_row);
        ds4_gpu_tensor *x_r = ds4_gpu_tensor_view(x, (uint64_t)r * in_row, (uint64_t)n * in_row);
        ok = out_r && x_r &&
             ds4_gpu_matmul_f32_rows_exact_split(out_r, model_map, model_size, weight_offset, in_dim, out_dim, x_r, n);
        if (x_r) ds4_gpu_tensor_free(x_r);
        if (out_r) ds4_gpu_tensor_free(out_r);
    }
    return ok;
}

static bool ds4_gpu_q4_K_rows_takes(uint64_t in_dim) {
    return (in_dim % 256u) == 0 && getenv("DS4_METAL_DISABLE_Q4_MV_CLASSIC") == NULL;
}

int ds4_gpu_matmul_q4_K_decode_rows_exact_tensor(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              in_dim,
        uint64_t              out_dim,
        const ds4_gpu_tensor *x,
        uint32_t              n_rows) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !x || !model_map || n_rows == 0 || n_rows > INT32_MAX || in_dim == 0 || out_dim == 0 ||
        !ds4_gpu_q4_K_rows_takes(in_dim) || in_dim > INT32_MAX || out_dim > INT32_MAX ||
        in_dim > UINT64_MAX / n_rows / sizeof(float) || out_dim > UINT64_MAX / n_rows / sizeof(float) ||
        ds4_gpu_tensor_bytes(x) < (uint64_t)n_rows * in_dim * sizeof(float) ||
        ds4_gpu_tensor_bytes(out) < (uint64_t)n_rows * out_dim * sizeof(float)) {
        return 0;
    }

    @autoreleasepool {
        id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(x);
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out);
        uint64_t row_bytes = 0;
        if (!xbuf || !outbuf || !ds4_gpu_quant_row_bytes(DS4_METAL_TENSOR_Q4_K, (uint32_t)in_dim, &row_bytes) ||
            out_dim > UINT64_MAX / row_bytes) {
            return 0;
        }
        const uint64_t weight_bytes = out_dim * row_bytes;
        if (weight_offset > model_size || weight_bytes > model_size - weight_offset) return 0;

        uint64_t inner_offset = 0;
        id<MTLBuffer> wbuf = ds4_gpu_wrap_model_range(model_map, model_size, weight_offset, weight_bytes,
                                                      &inner_offset);
        if (!wbuf) return 0;

        ds4_gpu_q4_mv_tiling tiling = ds4_gpu_q4_mv_tiling_get();
        const int16_t nsg = tiling.nsg;
        const bool tok_ok = tiling.nr0 == 2 && ds4_gpu_q4_mv_tok_enabled();
        const uint64_t rows_ptg = (uint64_t)nsg * (uint64_t)tiling.nr0;
        const NSUInteger groups = (NSUInteger)((out_dim + rows_ptg - 1u) / rows_ptg);
        const uint64_t x_row_b = in_dim * sizeof(float);
        const uint64_t out_row_b = out_dim * sizeof(float);

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        if (!enc) return 0;

        if (!tok_ok) {
            id<MTLComputePipelineState> pipeline = ds4_gpu_get_mul_mv_ext_pipeline(tiling.dense_fn, nsg, 8);
            if (!pipeline) {
                ds4_gpu_end_compute_encoder(cb, enc);
                return 0;
            }
            ds4_gpu_q8_0_matvec_args args = {
                .ne00 = (int32_t)in_dim, .ne01 = (int32_t)out_dim, .ne02 = 1,
                .nb00 = 1, .nb01 = row_bytes, .nb02 = weight_bytes, .nb03 = weight_bytes,
                .ne10 = (int32_t)in_dim, .ne11 = (int32_t)n_rows, .ne12 = 1,
                .nb10 = sizeof(float), .nb11 = x_row_b,
                .nb12 = (uint64_t)n_rows * x_row_b, .nb13 = (uint64_t)n_rows * x_row_b,
                .ne0 = (int32_t)out_dim, .ne1 = (int32_t)n_rows, .nr0 = tiling.nr0, .r2 = 1, .r3 = 1,
            };
            [enc setComputePipelineState:pipeline];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:wbuf offset:(NSUInteger)inner_offset atIndex:1];
            [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(x) atIndex:2];
            [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(out) atIndex:3];
            [enc setThreadgroupMemoryLength:32 atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(groups, (NSUInteger)n_rows, 1)
                 threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)nsg, 1)];
        } else {
            const int16_t tok_nsg = 4;
            const NSUInteger tok_groups = (NSUInteger)((out_dim + (uint64_t)tok_nsg - 1u) / (uint64_t)tok_nsg);
            for (uint32_t done = 0; done < n_rows; ) {
                uint32_t tile = 1u, tiles = 1u;
                ds4_gpu_q4_tok_tile_step(n_rows - done, &tile, &tiles);
                const uint32_t chunk = tile * tiles;
                id<MTLComputePipelineState> pipeline =
                    ds4_gpu_get_mul_mv_ext_pipeline(ds4_gpu_q4_tok_fn[tile], tok_nsg, 8);
                if (!pipeline) {
                    ds4_gpu_end_compute_encoder(cb, enc);
                    return 0;
                }
                ds4_gpu_q8_0_matvec_args args = {
                    .ne00 = (int32_t)in_dim, .ne01 = (int32_t)out_dim, .ne02 = 1,
                    .nb00 = 1, .nb01 = row_bytes, .nb02 = weight_bytes, .nb03 = weight_bytes,
                    .ne10 = (int32_t)in_dim, .ne11 = (int32_t)chunk, .ne12 = 1,
                    .nb10 = sizeof(float), .nb11 = x_row_b,
                    .nb12 = (uint64_t)chunk * x_row_b, .nb13 = (uint64_t)chunk * x_row_b,
                    .ne0 = (int32_t)out_dim, .ne1 = (int32_t)chunk, .nr0 = 1, .r2 = 1, .r3 = 1,
                };
                [enc setComputePipelineState:pipeline];
                [enc setBytes:&args length:sizeof(args) atIndex:0];
                [enc setBuffer:wbuf offset:(NSUInteger)inner_offset atIndex:1];
                [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(x) + (NSUInteger)((uint64_t)done * x_row_b) atIndex:2];
                [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(out) + (NSUInteger)((uint64_t)done * out_row_b) atIndex:3];
                [enc setThreadgroupMemoryLength:32 atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(tok_groups, tiles, 1)
                     threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)tok_nsg, 1)];
                done += chunk;
            }
        }
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "Q4_K exact decode-row matvec");
    }
}

bool ds4_gpu_matmul_rows_exact_takes(uint32_t weight_type, uint64_t in_dim) {
    switch (weight_type) {
    case DS4_METAL_TENSOR_Q8_0:
    case DS4_METAL_TENSOR_BF16:
    case DS4_METAL_TENSOR_F32:
        return true;
    case DS4_METAL_TENSOR_Q4_K:
        return ds4_gpu_q4_K_rows_takes(in_dim);
    case DS4_METAL_TENSOR_Q6_K:
        return ds4_gpu_q6_K_rows_takes(in_dim);
    default:
        return false;
    }
}

int ds4_gpu_matmul_rows_exact_tensor(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint32_t              weight_type,
        uint64_t              in_dim,
        uint64_t              out_dim,
        const ds4_gpu_tensor *x,
        uint32_t              n_rows,
        bool                  joined) {
    switch (weight_type) {
    case DS4_METAL_TENSOR_Q8_0:
        return ds4_gpu_matmul_q8_0_decode_rows_exact_tensor(out, model_map, model_size, weight_offset, in_dim, out_dim,
                                                            x, n_rows);
    case DS4_METAL_TENSOR_Q4_K:
        return ds4_gpu_matmul_q4_K_decode_rows_exact_tensor(out, model_map, model_size, weight_offset, in_dim, out_dim,
                                                            x, n_rows);
    case DS4_METAL_TENSOR_Q6_K:
        return ds4_gpu_matmul_q6_K_decode_rows_exact_tensor(out, model_map, model_size, weight_offset, in_dim, out_dim,
                                                            x, n_rows, joined);
    case DS4_METAL_TENSOR_BF16:
        return ds4_gpu_core_matmul_bf16_decode_rows_tensor(out, model_map, model_size, weight_offset, (uint32_t)in_dim,
                                                           (uint32_t)out_dim, x, n_rows);
    case DS4_METAL_TENSOR_F32:
        return ds4_gpu_matmul_f32_rows_exact_split(out, model_map, model_size, weight_offset, in_dim, out_dim, x,
                                                   n_rows);
    default:
        return 0;
    }
}

static int ds4_gpu_matmul_q8_0_kslice_tok_impl(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              full_in_dim,
        uint64_t              k_off,
        uint64_t              k_cnt,
        uint64_t              out_dim,
        const ds4_gpu_tensor *x,
        uint64_t              x_elem_off,
        uint64_t              x_row_stride,
        uint64_t              out_row_stride,
        uint64_t              n_rows) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (n_rows < 2u || n_rows > 16u ||
        (full_in_dim & 31u) != 0 || (k_off & 31u) != 0 || (k_cnt & 31u) != 0 ||
        k_cnt == 0 || k_off + k_cnt > full_in_dim || x_row_stride < k_cnt ||
        out_row_stride < out_dim || out_row_stride > UINT32_MAX ||
        full_in_dim > UINT32_MAX || out_dim > UINT32_MAX) {
        return 0;
    }
    @autoreleasepool {
        id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(x);
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out);
        if (!xbuf || !outbuf ||
            ds4_gpu_tensor_bytes(x) <
                (x_elem_off + (n_rows - 1u) * x_row_stride + k_cnt) * sizeof(float) ||
            ds4_gpu_tensor_bytes(out) < ((n_rows - 1u) * out_row_stride + out_dim) * sizeof(float)) {
            fprintf(stderr, "ds4: Metal Q8_0 kslice rows received undersized buffers\n");
            return 0;
        }
        const uint64_t row_bytes = (full_in_dim / 32u) * 34u;
        const uint64_t weight_bytes = out_dim * row_bytes;
        if (weight_offset > model_size || weight_bytes > model_size - weight_offset) return 0;
        uint64_t inner = 0;
        id<MTLBuffer> wbuf = ds4_gpu_wrap_model_range(model_map, model_size,
                                                      weight_offset, weight_bytes, &inner);
        if (!wbuf) return 0;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        ds4_gpu_q8_0_matvec_args mv_args = ds4_gpu_make_q8_0_mv_args(full_in_dim, out_dim);
        mv_args.ne00 = (int32_t)k_cnt;
        mv_args.ne10 = (int32_t)k_cnt;
        mv_args.nb11 = x_row_stride * sizeof(float);
        ds4_gpu_mv_dispatch mv_dispatch = ds4_gpu_make_q8_0_mv_dispatch();
        mv_dispatch.nsg = ds4_gpu_q8_0_mv_nsg_for_shape(mv_dispatch.nsg, k_cnt, out_dim);
        mv_args.nr0 = mv_dispatch.nr0;
        id<MTLComputePipelineState> rows_pipeline =
            ds4_gpu_q8_rows_pipeline(ds4_gpu_q8_rows_forced() ||
                                     (n_rows > 8u && getenv("DS4_METAL_DISABLE_Q8_ROWS_B16") == NULL),
                                     mv_dispatch.nsg, false);
        if (rows_pipeline) {
            ds4_gpu_encode_q8_0_mv_rows(cb, rows_pipeline, mv_args, mv_dispatch.nsg, false, n_rows,
                                        out_row_stride, wbuf, (NSUInteger)(inner + (k_off / 32u) * 34u),
                                        xbuf, (NSUInteger)(ds4_gpu_tensor_offset(x) + x_elem_off * sizeof(float)),
                                        outbuf, ds4_gpu_tensor_offset(out));
            return ds4_gpu_finish_command_buffer(cb, owned, "Q8_0 kslice rows matvec");
        }
        const bool strided = out_row_stride != out_dim;
        const uint32_t stride32 = (uint32_t)out_row_stride;
        const NSUInteger at = strided ? 1u : 0u;
        const NSUInteger groups = ((NSUInteger)out_dim + (NSUInteger)mv_dispatch.nr0 - 1u) /
                                  (NSUInteger)mv_dispatch.nr0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        for (uint32_t done = 0u; done < (uint32_t)n_rows; ) {
            const uint32_t chunk = ds4_gpu_tok8_chunk((uint32_t)n_rows - done);
            char tok_fn[48];
            snprintf(tok_fn, sizeof(tok_fn), "kernel_mul_mv_q8_0_f32_tok%u%s", (unsigned)chunk,
                     strided ? "_s" : "");
            id<MTLComputePipelineState> pipeline =
                ds4_gpu_get_mul_mv_pipeline(tok_fn, mv_dispatch.nsg);
            if (!pipeline) {
                ds4_gpu_end_compute_encoder(cb, enc);
                return 0;
            }
            [enc setComputePipelineState:pipeline];
            [enc setBytes:&mv_args length:sizeof(mv_args) atIndex:0];
            if (strided) [enc setBytes:&stride32 length:sizeof(stride32) atIndex:1];
            [enc setBuffer:wbuf offset:(NSUInteger)(inner + (k_off / 32u) * 34u) atIndex:1 + at];
            [enc setBuffer:xbuf
                    offset:(NSUInteger)(ds4_gpu_tensor_offset(x) +
                                        (x_elem_off + (uint64_t)done * x_row_stride) * sizeof(float))
                   atIndex:2 + at];
            [enc setBuffer:outbuf
                    offset:ds4_gpu_tensor_offset(out) +
                           (NSUInteger)((uint64_t)done * out_row_stride * sizeof(float))
                   atIndex:3 + at];
            [enc setThreadgroupMemoryLength:32u * (NSUInteger)mv_dispatch.nr0 * (NSUInteger)chunk * sizeof(float)
                                    atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)mv_dispatch.nsg, 1)];
            done += chunk;
        }
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "Q8_0 kslice rows matvec");
    }
}

int ds4_gpu_matmul_q8_0_kslice_tok_tensor(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              full_in_dim,
        uint64_t              k_off,
        uint64_t              k_cnt,
        uint64_t              out_dim,
        const ds4_gpu_tensor *x,
        uint64_t              x_elem_off,
        uint64_t              x_row_stride,
        uint64_t              n_rows) {
    return ds4_gpu_matmul_q8_0_kslice_tok_impl(out, model_map, model_size, weight_offset,
                                               full_in_dim, k_off, k_cnt, out_dim, x, x_elem_off,
                                               x_row_stride, out_dim, n_rows);
}

int ds4_gpu_matmul_q8_0_kslice_tok_strided_tensor(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              full_in_dim,
        uint64_t              k_off,
        uint64_t              k_cnt,
        uint64_t              out_dim,
        const ds4_gpu_tensor *x,
        uint64_t              x_elem_off,
        uint64_t              x_row_stride,
        uint64_t              out_row_stride,
        uint64_t              n_rows) {
    return ds4_gpu_matmul_q8_0_kslice_tok_impl(out, model_map, model_size, weight_offset,
                                               full_in_dim, k_off, k_cnt, out_dim, x, x_elem_off,
                                               x_row_stride, out_row_stride, n_rows);
}

int ds4_gpu_matmul_f16_pair_rows_tensor(
        ds4_gpu_tensor       *out_a,
        ds4_gpu_tensor       *out_b,
        uint32_t              dst_stride,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_a_offset,
        uint64_t              weight_b_offset,
        uint64_t              in_dim,
        uint64_t              width,
        const ds4_gpu_tensor *x,
        uint32_t              n_rows) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out_a || !out_b || !x || !model_map || n_rows == 0 || n_rows > 16 ||
        (in_dim % 32u) != 0 || width == 0 || dst_stride < width ||
        ds4_gpu_tensor_bytes(x) < (uint64_t)n_rows * in_dim * sizeof(float) ||
        ds4_gpu_tensor_bytes(out_a) < ((uint64_t)(n_rows - 1u) * dst_stride + width) * sizeof(float) ||
        ds4_gpu_tensor_bytes(out_b) < ((uint64_t)(n_rows - 1u) * dst_stride + width) * sizeof(float)) {
        return 0;
    }
    @autoreleasepool {
        const uint64_t weight_bytes = width * in_dim * sizeof(uint16_t);
        uint64_t a_inner = 0, b_inner = 0;
        id<MTLBuffer> abuf = ds4_gpu_wrap_model_range(model_map, model_size, weight_a_offset,
                                                      weight_bytes, &a_inner);
        id<MTLBuffer> bbuf = ds4_gpu_wrap_model_range(model_map, model_size, weight_b_offset,
                                                      weight_bytes, &b_inner);
        if (!abuf || !bbuf) return 0;
        ds4_gpu_f16_matvec_args mv_args = ds4_gpu_make_f16_mv_args(in_dim, width);
        mv_args.nr0 = 2;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        for (uint32_t done = 0u; done < n_rows; ) {
            const uint32_t chunk = n_rows == 1u ? 1u : ds4_gpu_tok8_chunk(n_rows - done);
            char fn[48];
            snprintf(fn, sizeof(fn), "kernel_mul_mv_f16_f32_pair_4_tok%u", chunk);
            id<MTLComputePipelineState> pipeline = ds4_gpu_get_mul_mv_pipeline(fn, 8);
            if (!pipeline) {
                ds4_gpu_end_compute_encoder(cb, enc);
                return 0;
            }
            [enc setComputePipelineState:pipeline];
            [enc setBytes:&mv_args length:sizeof(mv_args) atIndex:0];
            [enc setBytes:&dst_stride length:sizeof(dst_stride) atIndex:1];
            [enc setBuffer:abuf offset:(NSUInteger)a_inner atIndex:2];
            [enc setBuffer:bbuf offset:(NSUInteger)b_inner atIndex:3];
            [enc setBuffer:ds4_gpu_tensor_buffer(x)
                    offset:ds4_gpu_tensor_offset(x) + (NSUInteger)((uint64_t)done * in_dim * sizeof(float))
                   atIndex:4];
            [enc setBuffer:ds4_gpu_tensor_buffer(out_a)
                    offset:ds4_gpu_tensor_offset(out_a) + (NSUInteger)((uint64_t)done * dst_stride * sizeof(float))
                   atIndex:5];
            [enc setBuffer:ds4_gpu_tensor_buffer(out_b)
                    offset:ds4_gpu_tensor_offset(out_b) + (NSUInteger)((uint64_t)done * dst_stride * sizeof(float))
                   atIndex:6];
            [enc setThreadgroupMemoryLength:2u * 32u * 2u * (NSUInteger)chunk * sizeof(float) atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)width + 1u) / 2u, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
            done += chunk;
        }
        ds4_gpu_end_compute_encoder(cb, enc);
        if (!ds4_gpu_finish_command_buffer(cb, owned, "F16 pair rows")) return 0;
    }
    return 1;
}

static int ds4_gpu_matmul_f16_rows_exact_impl(
        ds4_gpu_tensor       *out,
        uint32_t              dst_stride,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              in_dim,
        uint64_t              width,
        const ds4_gpu_tensor *x,
        uint32_t              n_rows,
        int16_t               forced_nr0) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    const bool legacy = !forced_nr0 && getenv("DS4_METAL_DISABLE_F16_ROWS_EXACT_LAYOUT") != NULL;
    if (!out || !x || !model_map || n_rows < 2 || n_rows > 16 ||
        (in_dim % 128u) != 0 || width == 0 || dst_stride < width ||
        (legacy && ds4_gpu_plain_mv_single_row(width)) ||
        (forced_nr0 && width % (uint64_t)forced_nr0 != 0) ||
        (in_dim + 127u) / 128u < 8u ||
        ds4_gpu_tensor_bytes(x) < (uint64_t)n_rows * in_dim * sizeof(float) ||
        ds4_gpu_tensor_bytes(out) < ((uint64_t)(n_rows - 1u) * dst_stride + width) * sizeof(float)) {
        return 0;
    }
    const int16_t nr0 = forced_nr0 ? forced_nr0 : legacy ? 2 : ds4_gpu_f16_mv_nr0(in_dim, width, 2);
    static bool said;
    if (!forced_nr0 && nr0 != 2 && !said) {
        said = true;
        fprintf(stderr, "ds4: F16 exact rows read the weight once in the one-row kernel's layout, %d output%s a "
                        "threadgroup (%u rows of %llu->%llu; DS4_METAL_DISABLE_F16_ROWS_EXACT_LAYOUT=1 takes two "
                        "and leaves one-output shapes a row at a time)\n", nr0, nr0 == 1 ? "" : "s", n_rows,
                (unsigned long long)in_dim, (unsigned long long)width);
    }
    @autoreleasepool {
        const uint64_t weight_bytes = width * in_dim * sizeof(uint16_t);
        uint64_t w_inner = 0;
        id<MTLBuffer> wbuf = ds4_gpu_wrap_model_range(model_map, model_size, weight_offset,
                                                      weight_bytes, &w_inner);
        if (!wbuf) return 0;
        ds4_gpu_f16_matvec_args mv_args = ds4_gpu_make_f16_mv_args(in_dim, width);
        mv_args.nr0 = nr0;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        for (uint32_t done = 0u; done < n_rows; ) {
            const uint32_t chunk = ds4_gpu_tok8_chunk(n_rows - done);
            char fn[48];
            if (nr0 == 2) snprintf(fn, sizeof(fn), "kernel_mul_mv_f16_f32_4_tok%u", chunk);
            else snprintf(fn, sizeof(fn), "kernel_mul_mv_f16_f32_4_nr%d_tok%u", nr0, chunk);
            id<MTLComputePipelineState> pipeline = ds4_gpu_get_mul_mv_pipeline(fn, 8);
            if (!pipeline) {
                ds4_gpu_end_compute_encoder(cb, enc);
                return 0;
            }
            [enc setComputePipelineState:pipeline];
            [enc setBytes:&mv_args length:sizeof(mv_args) atIndex:0];
            [enc setBytes:&dst_stride length:sizeof(dst_stride) atIndex:1];
            [enc setBuffer:wbuf offset:(NSUInteger)w_inner atIndex:2];
            [enc setBuffer:ds4_gpu_tensor_buffer(x)
                    offset:ds4_gpu_tensor_offset(x) + (NSUInteger)((uint64_t)done * in_dim * sizeof(float))
                   atIndex:3];
            [enc setBuffer:ds4_gpu_tensor_buffer(out)
                    offset:ds4_gpu_tensor_offset(out) + (NSUInteger)((uint64_t)done * dst_stride * sizeof(float))
                   atIndex:4];
            [enc setThreadgroupMemoryLength:32u * (NSUInteger)nr0 * (NSUInteger)chunk * sizeof(float) atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)width + (NSUInteger)nr0 - 1u) / (NSUInteger)nr0, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
            done += chunk;
        }
        ds4_gpu_end_compute_encoder(cb, enc);
        if (!ds4_gpu_finish_command_buffer(cb, owned, "F16 rows exact")) return 0;
    }
    return 1;
}

int ds4_gpu_matmul_f16_rows_exact_tensor(
        ds4_gpu_tensor       *out,
        uint32_t              dst_stride,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              in_dim,
        uint64_t              width,
        const ds4_gpu_tensor *x,
        uint32_t              n_rows) {
    return ds4_gpu_matmul_f16_rows_exact_impl(out, dst_stride, model_map, model_size, weight_offset,
                                              in_dim, width, x, n_rows, 0);
}

int ds4_gpu_matmul_f16_rows_exact_nr0_tensor(
        ds4_gpu_tensor       *out,
        uint32_t              dst_stride,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              in_dim,
        uint64_t              width,
        const ds4_gpu_tensor *x,
        uint32_t              n_rows,
        uint32_t              nr0) {
    if (nr0 != 1u && nr0 != 2u && nr0 != 4u) return 0;
    return ds4_gpu_matmul_f16_rows_exact_impl(out, dst_stride, model_map, model_size, weight_offset,
                                              in_dim, width, x, n_rows, (int16_t)nr0);
}

static int ds4_gpu_attn_out_low_q8_rows_impl(
        ds4_gpu_tensor       *low,
        uint64_t              low_elem_off,
        uint32_t              low_row_groups,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              out_a_offset,
        uint64_t              group_dim,
        uint64_t              rank,
        uint32_t              n_groups_total,
        uint32_t              group0,
        uint32_t              group_cnt,
        const ds4_gpu_tensor *heads,
        uint64_t              heads_elem_off,
        uint64_t              heads_row_stride,
        uint32_t              n_rows) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!low || !heads || !model_map || group_dim == 0 || rank == 0 ||
        group_cnt == 0 || group0 + group_cnt > n_groups_total ||
        low_row_groups < group_cnt || heads_row_stride < (uint64_t)group_cnt * group_dim ||
        n_rows < 2 || n_rows > 16 || (group_dim % 32u) != 0 ||
        group_dim > UINT32_MAX || rank > UINT32_MAX) {
        return 0;
    }
    @autoreleasepool {
        const uint64_t row_a_bytes = (group_dim / 32u) * 34u;
        const uint64_t a_group_bytes = rank * row_a_bytes;
        const uint64_t range_offset = out_a_offset + (uint64_t)group0 * a_group_bytes;
        const uint64_t range_bytes = (uint64_t)group_cnt * a_group_bytes;
        if (range_offset > model_size || range_bytes > model_size - range_offset ||
            ds4_gpu_tensor_bytes(heads) < (heads_elem_off + (uint64_t)(n_rows - 1u) * heads_row_stride +
                                           (uint64_t)group_cnt * group_dim) * sizeof(float) ||
            ds4_gpu_tensor_bytes(low) < (low_elem_off + (uint64_t)(n_rows - 1u) * low_row_groups * rank +
                                         (uint64_t)group_cnt * rank) * sizeof(float)) {
            return 0;
        }
        uint64_t out_a_inner = 0;
        id<MTLBuffer> out_a_buf = ds4_gpu_wrap_model_range(model_map, model_size,
                                                             range_offset, range_bytes,
                                                             &out_a_inner);
        if (!out_a_buf) return 0;
        ds4_gpu_mul_mv_id_args args = {
            .nei0 = (int32_t)group_cnt,
            .nei1 = 1,
            .nbi1 = 0,
            .ne00 = (int32_t)group_dim,
            .ne01 = (int32_t)rank,
            .ne02 = (int32_t)group_cnt,
            .nb00 = 34,
            .nb01 = row_a_bytes,
            .nb02 = a_group_bytes,
            .ne10 = (int32_t)group_dim,
            .ne11 = (int32_t)group_cnt,
            .ne12 = (int32_t)n_rows,
            .ne13 = 1,
            .nb10 = sizeof(float),
            .nb11 = (uint64_t)group_dim * sizeof(float),
            .nb12 = heads_row_stride * sizeof(float),
            .ne0 = (int32_t)rank,
            .ne1 = (int32_t)low_row_groups,
            .nb1 = (uint64_t)rank * sizeof(float),
            .nr0 = 2,
        };
        const NSUInteger rows_tg = g_rows_r8 ? 8u : 2u;
        const bool rounding = ds4_gpu_store_bf16_wanted();
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        if (rounding) ds4_gpu_store_bf16_took();
        for (uint32_t done = 0u; done < n_rows; ) {
            const uint32_t chunk = ds4_gpu_tok8_chunk(n_rows - done);
            char fn[64];
            snprintf(fn, sizeof(fn), "kernel_core_attn_out_low_q8_0_f32_tok%u%s%s", chunk,
                     g_rows_r8 ? "_r8" : "", rounding ? "_rbf16" : "");
            id<MTLComputePipelineState> pipeline = ds4_gpu_get_mul_mv_pipeline(fn, 4);
            if (!pipeline) {
                ds4_gpu_end_compute_encoder(cb, enc);
                return 0;
            }
            args.ne12 = (int32_t)chunk;
            [enc setComputePipelineState:pipeline];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:out_a_buf offset:(NSUInteger)out_a_inner atIndex:1];
            [enc setBuffer:ds4_gpu_tensor_buffer(heads)
                    offset:ds4_gpu_tensor_offset(heads) +
                           (NSUInteger)((heads_elem_off + (uint64_t)done * heads_row_stride) * sizeof(float))
                   atIndex:2];
            [enc setBuffer:ds4_gpu_tensor_buffer(low)
                    offset:ds4_gpu_tensor_offset(low) +
                           (NSUInteger)((low_elem_off + (uint64_t)done * low_row_groups * rank) * sizeof(float))
                   atIndex:3];
            [enc setThreadgroupMemoryLength:32u * rows_tg * sizeof(float) * (NSUInteger)chunk atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)rank + rows_tg - 1u) / rows_tg, 1, group_cnt)
                 threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            done += chunk;
        }
        ds4_gpu_end_compute_encoder(cb, enc);
        if (!ds4_gpu_finish_command_buffer(cb, owned, "attention output low rows")) return 0;
    }
    return 1;
}

int ds4_gpu_attention_output_low_q8_rows_tensor(
        ds4_gpu_tensor       *low,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                out_a_offset,
        uint64_t                group_dim,
        uint64_t                rank,
        uint32_t                n_groups,
        const ds4_gpu_tensor *heads,
        uint32_t                n_rows) {
    return ds4_gpu_attn_out_low_q8_rows_impl(low, 0, n_groups, model_map, model_size, out_a_offset,
                                             group_dim, rank, n_groups, 0, n_groups, heads, 0,
                                             (uint64_t)n_groups * group_dim, n_rows);
}

void ds4_gpu_set_verify_rows_exact(uint32_t rows) {
    g_verify_rows_exact = rows;
}

uint32_t ds4_gpu_verify_rows_exact(void) {
    return g_verify_rows_exact;
}

int ds4_gpu_core_matvec_q8_0_weights_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *w,
                                            uint32_t in_dim, uint32_t out_dim, const ds4_gpu_tensor *x) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if ((in_dim & 31u) != 0 || !out_dim) return 0;
    const uint64_t row_bytes = (uint64_t)(in_dim / 32u) * 34u;
    @autoreleasepool {
        id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(x);
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out);
        id<MTLBuffer> wbuf = ds4_gpu_tensor_buffer(w);
        if (!xbuf || !outbuf || !wbuf ||
            ds4_gpu_tensor_bytes(x) < (uint64_t)in_dim * sizeof(float) ||
            ds4_gpu_tensor_bytes(out) < (uint64_t)out_dim * sizeof(float) ||
            ds4_gpu_tensor_bytes(w) < (uint64_t)out_dim * row_bytes) {
            fprintf(stderr, "ds4: Metal Q8_0 tensor-weight matvec received undersized buffers\n");
            return 0;
        }
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        ds4_gpu_q8_0_matvec_args mv_args = ds4_gpu_make_q8_0_mv_args(in_dim, out_dim);
        ds4_gpu_mv_dispatch mv_dispatch = ds4_gpu_make_q8_0_mv_dispatch();
        mv_dispatch.nsg = ds4_gpu_q8_0_mv_nsg_for_shape(mv_dispatch.nsg, in_dim, out_dim);
        mv_args.nr0 = mv_dispatch.nr0;
        id<MTLComputePipelineState> pipeline =
            ds4_gpu_get_mul_mv_pipeline(mv_dispatch.function_name, mv_dispatch.nsg);
        if (!pipeline) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&mv_args length:sizeof(mv_args) atIndex:0];
        [enc setBuffer:wbuf offset:ds4_gpu_tensor_offset(w) atIndex:1];
        [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(x) atIndex:2];
        [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(out) atIndex:3];
        [enc setThreadgroupMemoryLength:mv_dispatch.smem atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)out_dim + (NSUInteger)mv_dispatch.nr0 - 1u) / (NSUInteger)mv_dispatch.nr0, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)mv_dispatch.nsg, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "Q8_0 tensor-weight matvec") ? 1 : 0;
    }
}

static int ds4_gpu_core_matvec_q4_0_weights_impl(ds4_gpu_tensor *out, const ds4_gpu_tensor *w,
                                                 uint32_t in_dim, uint32_t out_dim, const ds4_gpu_tensor *x,
                                                 const ds4_gpu_tensor *stop_flag) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if ((in_dim & 31u) != 0 || !out_dim) return 0;
    const uint64_t row_bytes = (uint64_t)(in_dim / 32u) * 18u;
    @autoreleasepool {
        id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(x);
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out);
        id<MTLBuffer> wbuf = ds4_gpu_tensor_buffer(w);
        id<MTLBuffer> sbuf = stop_flag ? ds4_gpu_tensor_buffer(stop_flag) : nil;
        if (!xbuf || !outbuf || !wbuf || (stop_flag && (!sbuf || ds4_gpu_tensor_bytes(stop_flag) < sizeof(uint32_t))) ||
            ds4_gpu_tensor_bytes(x) < (uint64_t)in_dim * sizeof(float) ||
            ds4_gpu_tensor_bytes(out) < (uint64_t)out_dim * sizeof(float) ||
            ds4_gpu_tensor_bytes(w) < (uint64_t)out_dim * row_bytes) {
            fprintf(stderr, "ds4: Metal Q4_0 tensor-weight matvec received undersized buffers\n");
            return 0;
        }
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        ds4_gpu_q8_0_matvec_args mv_args = ds4_gpu_make_q8_0_mv_args(in_dim, out_dim);
        mv_args.nb00 = 18;
        mv_args.nb01 = row_bytes;
        mv_args.nb02 = mv_args.nb03 = row_bytes * out_dim;
        const bool use_nr4 = out_dim >= 1024u && ds4_gpu_env_bool("DS4_CORE_Q4_0_NR4") > 0;
        const int16_t nr0 = use_nr4 ? 4 : 2;
        const int16_t nsg = use_nr4 ? 4 : 2;
        mv_args.nr0 = nr0;
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_mul_mv_pipeline(
            stop_flag
                ? (use_nr4 ? "kernel_core_mv_q4_0_f32_gated_nr4" : "kernel_core_mv_q4_0_f32_gated")
                : (use_nr4 ? "kernel_core_mv_q4_0_f32_nr4" : "kernel_core_mv_q4_0_f32"),
            nsg);
        if (!pipeline) return 0;
        const NSUInteger rows_per_tg = (NSUInteger)nsg * (NSUInteger)nr0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&mv_args length:sizeof(mv_args) atIndex:0];
        [enc setBuffer:wbuf offset:ds4_gpu_tensor_offset(w) atIndex:1];
        [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(x) atIndex:2];
        [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(out) atIndex:3];
        if (stop_flag) [enc setBuffer:sbuf offset:ds4_gpu_tensor_offset(stop_flag) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)out_dim + rows_per_tg - 1u) / rows_per_tg, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)nsg, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "Q4_0 tensor-weight matvec") ? 1 : 0;
    }
}

int ds4_gpu_core_matvec_q4_0_weights_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *w,
                                            uint32_t in_dim, uint32_t out_dim, const ds4_gpu_tensor *x) {
    return ds4_gpu_core_matvec_q4_0_weights_impl(out, w, in_dim, out_dim, x, NULL);
}

int ds4_gpu_core_matvec_q4_0_weights_gated_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *w,
                                                  uint32_t in_dim, uint32_t out_dim, const ds4_gpu_tensor *x,
                                                  const ds4_gpu_tensor *stop_flag) {
    return ds4_gpu_core_matvec_q4_0_weights_impl(out, w, in_dim, out_dim, x, stop_flag);
}

int ds4_gpu_core_matvec_q4_0_swiglu_gated_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *wg,
                                                 const ds4_gpu_tensor *wu, uint32_t in_dim, uint32_t out_dim,
                                                 const ds4_gpu_tensor *x, const ds4_gpu_tensor *stop_flag) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if ((in_dim & 31u) != 0 || !out_dim) return 0;
    const uint64_t row_bytes = (uint64_t)(in_dim / 32u) * 18u;
    @autoreleasepool {
        id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(x);
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out);
        id<MTLBuffer> gbuf = ds4_gpu_tensor_buffer(wg);
        id<MTLBuffer> ubuf = ds4_gpu_tensor_buffer(wu);
        id<MTLBuffer> sbuf = stop_flag ? ds4_gpu_tensor_buffer(stop_flag) : nil;
        if (!xbuf || !outbuf || !gbuf || !ubuf ||
            (stop_flag && (!sbuf || ds4_gpu_tensor_bytes(stop_flag) < sizeof(uint32_t))) ||
            ds4_gpu_tensor_bytes(x) < (uint64_t)in_dim * sizeof(float) ||
            ds4_gpu_tensor_bytes(out) < (uint64_t)out_dim * sizeof(float) ||
            ds4_gpu_tensor_bytes(wg) < (uint64_t)out_dim * row_bytes ||
            ds4_gpu_tensor_bytes(wu) < (uint64_t)out_dim * row_bytes) {
            return 0;
        }
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        ds4_gpu_q8_0_matvec_args mv_args = ds4_gpu_make_q8_0_mv_args(in_dim, out_dim);
        mv_args.nb00 = 18;
        mv_args.nb01 = row_bytes;
        mv_args.nb02 = mv_args.nb03 = row_bytes * out_dim;
        const int16_t nr0 = 2;
        const int16_t nsg = 2;
        mv_args.nr0 = nr0;
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_mul_mv_pipeline(
            stop_flag ? "kernel_core_mv_q4_0_swiglu_f32_gated" : "kernel_core_mv_q4_0_swiglu_f32", nsg);
        if (!pipeline) return 0;
        const NSUInteger rows_per_tg = (NSUInteger)nsg * (NSUInteger)nr0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&mv_args length:sizeof(mv_args) atIndex:0];
        [enc setBuffer:gbuf offset:ds4_gpu_tensor_offset(wg) atIndex:1];
        [enc setBuffer:ubuf offset:ds4_gpu_tensor_offset(wu) atIndex:2];
        [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(x) atIndex:3];
        [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(out) atIndex:4];
        if (stop_flag) [enc setBuffer:sbuf offset:ds4_gpu_tensor_offset(stop_flag) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)out_dim + rows_per_tg - 1u) / rows_per_tg, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)nsg, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "Q4_0 swiglu matvec") ? 1 : 0;
    }
}

int ds4_gpu_core_matvec_q4_0_pair_gated_tensor(ds4_gpu_tensor *out0, ds4_gpu_tensor *out1,
                                               const ds4_gpu_tensor *w0, const ds4_gpu_tensor *w1,
                                               uint32_t in_dim, uint32_t out0_dim, uint32_t out1_dim,
                                               const ds4_gpu_tensor *x, const ds4_gpu_tensor *stop_flag) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if ((in_dim & 31u) != 0 || !out0_dim || !out1_dim) return 0;
    const uint64_t row_bytes = (uint64_t)(in_dim / 32u) * 18u;
    @autoreleasepool {
        id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(x);
        id<MTLBuffer> o0buf = ds4_gpu_tensor_buffer(out0);
        id<MTLBuffer> o1buf = ds4_gpu_tensor_buffer(out1);
        id<MTLBuffer> w0buf = ds4_gpu_tensor_buffer(w0);
        id<MTLBuffer> w1buf = ds4_gpu_tensor_buffer(w1);
        id<MTLBuffer> sbuf = stop_flag ? ds4_gpu_tensor_buffer(stop_flag) : nil;
        if (!xbuf || !o0buf || !o1buf || !w0buf || !w1buf ||
            (stop_flag && (!sbuf || ds4_gpu_tensor_bytes(stop_flag) < sizeof(uint32_t))) ||
            ds4_gpu_tensor_bytes(x) < (uint64_t)in_dim * sizeof(float) ||
            ds4_gpu_tensor_bytes(out0) < (uint64_t)out0_dim * sizeof(float) ||
            ds4_gpu_tensor_bytes(out1) < (uint64_t)out1_dim * sizeof(float) ||
            ds4_gpu_tensor_bytes(w0) < (uint64_t)out0_dim * row_bytes ||
            ds4_gpu_tensor_bytes(w1) < (uint64_t)out1_dim * row_bytes) {
            return 0;
        }
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        const int16_t nr0 = 2;
        const int16_t nsg = 2;
        ds4_gpu_q8_0_matvec_args a0 = ds4_gpu_make_q8_0_mv_args(in_dim, out0_dim);
        ds4_gpu_q8_0_matvec_args a1 = ds4_gpu_make_q8_0_mv_args(in_dim, out1_dim);
        a0.nb00 = a1.nb00 = 18;
        a0.nb01 = a1.nb01 = row_bytes;
        a0.nb02 = a0.nb03 = row_bytes * out0_dim;
        a1.nb02 = a1.nb03 = row_bytes * out1_dim;
        a0.nr0 = a1.nr0 = nr0;
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_mul_mv_pipeline(
            stop_flag ? "kernel_core_mv_q4_0_pair_f32_gated" : "kernel_core_mv_q4_0_pair_f32", nsg);
        if (!pipeline) return 0;
        const NSUInteger rows_per_tg = (NSUInteger)nsg * (NSUInteger)nr0;
        const NSUInteger g0 = ((NSUInteger)out0_dim + rows_per_tg - 1u) / rows_per_tg;
        const NSUInteger g1 = ((NSUInteger)out1_dim + rows_per_tg - 1u) / rows_per_tg;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&a0 length:sizeof(a0) atIndex:0];
        [enc setBytes:&a1 length:sizeof(a1) atIndex:1];
        [enc setBuffer:w0buf offset:ds4_gpu_tensor_offset(w0) atIndex:2];
        [enc setBuffer:w1buf offset:ds4_gpu_tensor_offset(w1) atIndex:3];
        [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(x) atIndex:4];
        [enc setBuffer:o0buf offset:ds4_gpu_tensor_offset(out0) atIndex:5];
        [enc setBuffer:o1buf offset:ds4_gpu_tensor_offset(out1) atIndex:6];
        if (stop_flag) [enc setBuffer:sbuf offset:ds4_gpu_tensor_offset(stop_flag) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(g0 + g1, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)nsg, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "Q4_0 pair matvec") ? 1 : 0;
    }
}

int ds4_gpu_core_matvec_q4_0_grouped_gated_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *w,
                                                  uint32_t in_dim, uint32_t out_dim, uint32_t n_groups,
                                                  const ds4_gpu_tensor *x, const ds4_gpu_tensor *stop_flag) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if ((in_dim & 31u) != 0 || !out_dim || !n_groups) return 0;
    const uint64_t row_bytes = (uint64_t)(in_dim / 32u) * 18u;
    @autoreleasepool {
        id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(x);
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out);
        id<MTLBuffer> wbuf = ds4_gpu_tensor_buffer(w);
        id<MTLBuffer> sbuf = stop_flag ? ds4_gpu_tensor_buffer(stop_flag) : nil;
        if (!xbuf || !outbuf || !wbuf ||
            (stop_flag && (!sbuf || ds4_gpu_tensor_bytes(stop_flag) < sizeof(uint32_t))) ||
            ds4_gpu_tensor_bytes(x) < (uint64_t)n_groups * in_dim * sizeof(float) ||
            ds4_gpu_tensor_bytes(out) < (uint64_t)n_groups * out_dim * sizeof(float) ||
            ds4_gpu_tensor_bytes(w) < (uint64_t)n_groups * out_dim * row_bytes) {
            return 0;
        }
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        ds4_gpu_q8_0_matvec_args mv_args = ds4_gpu_make_q8_0_mv_args(in_dim, out_dim);
        mv_args.nb00 = 18;
        mv_args.nb01 = row_bytes;
        mv_args.nb02 = mv_args.nb03 = row_bytes * out_dim;
        const int16_t nr0 = 2;
        const int16_t nsg = 2;
        mv_args.nr0 = nr0;
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_mul_mv_pipeline(
            stop_flag ? "kernel_core_mv_q4_0_grouped_f32_gated" : "kernel_core_mv_q4_0_grouped_f32", nsg);
        if (!pipeline) return 0;
        const NSUInteger rows_per_tg = (NSUInteger)nsg * (NSUInteger)nr0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&mv_args length:sizeof(mv_args) atIndex:0];
        [enc setBuffer:wbuf offset:ds4_gpu_tensor_offset(w) atIndex:1];
        [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(x) atIndex:2];
        [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(out) atIndex:3];
        if (stop_flag) [enc setBuffer:sbuf offset:ds4_gpu_tensor_offset(stop_flag) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)out_dim + rows_per_tg - 1u) / rows_per_tg, 1, n_groups)
             threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)nsg, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "Q4_0 grouped matvec") ? 1 : 0;
    }
}

typedef struct {
    uint32_t width;
    uint32_t ratio;
    uint32_t pos;
    uint32_t ape_type;
} ds4_gpu_compressor_store_one_args;

int ds4_gpu_parallel_ffn_start_split(
        ds4_gpu_tensor       *gate,
        ds4_gpu_tensor       *up,
        ds4_gpu_tensor       *mid,
        ds4_gpu_tensor       *shared_out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              gate_offset,
        uint64_t              up_offset,
        uint64_t              down_offset,
        uint32_t              model_dim,
        uint32_t              shared_dim,
        const ds4_gpu_tensor *x,
        float                 clamp,
        const ds4_gpu_tensor *selected,
        uint32_t              tp_rank,
        uint32_t              tp_world,
        uint32_t              n_expert,
        uint32_t              n_expert_used,
        uint32_t              rank1_first,
        uint32_t              shift_q16) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!g_batch_cb || g_parallel_q8_pending || g_batch_encoder_concurrent ||
        !gate || !up || !mid || !shared_out || !x || !selected || !model_map ||
        model_dim == 0 || shared_dim == 0 ||
        tp_world < 2 || tp_rank >= tp_world ||
        n_expert == 0 || n_expert_used == 0 ||
        n_expert_used > 64 || shift_q16 > 65536u ||
        (model_dim & 31u) != 0 || (shared_dim & 63u) != 0 ||
        !isfinite(clamp) || clamp < 0.0f) {
        return 0;
    }
    id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(x);
    id<MTLBuffer> gatebuf = ds4_gpu_tensor_buffer(gate);
    id<MTLBuffer> upbuf = ds4_gpu_tensor_buffer(up);
    id<MTLBuffer> midbuf = ds4_gpu_tensor_buffer(mid);
    id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(shared_out);
    id<MTLBuffer> idsbuf = ds4_gpu_tensor_buffer(selected);
    if (!xbuf || !gatebuf || !upbuf || !midbuf || !outbuf || !idsbuf ||
        ds4_gpu_tensor_bytes(x) < (uint64_t)model_dim * sizeof(float) ||
        ds4_gpu_tensor_bytes(gate) < (uint64_t)shared_dim * sizeof(float) ||
        ds4_gpu_tensor_bytes(up) < (uint64_t)shared_dim * sizeof(float) ||
        ds4_gpu_tensor_bytes(mid) < (uint64_t)shared_dim * sizeof(float) ||
        ds4_gpu_tensor_bytes(shared_out) < (uint64_t)model_dim * sizeof(float) ||
        ds4_gpu_tensor_bytes(selected) < (uint64_t)n_expert_used * sizeof(int32_t)) {
        return 0;
    }
    const uint64_t gate_row_bytes = ((uint64_t)model_dim / 32u) * 34u;
    const uint64_t gate_weight_bytes = (uint64_t)shared_dim * gate_row_bytes;
    const uint64_t down_row_bytes = ((uint64_t)shared_dim / 32u) * 34u;
    const uint64_t down_weight_bytes = (uint64_t)model_dim * down_row_bytes;
    if (gate_offset > model_size || gate_weight_bytes > model_size - gate_offset ||
        up_offset > model_size || gate_weight_bytes > model_size - up_offset ||
        down_offset > model_size || down_weight_bytes > model_size - down_offset) {
        return 0;
    }
    uint64_t gate_inner = 0, up_inner = 0, down_inner = 0;
    id<MTLBuffer> gate_wbuf = ds4_gpu_wrap_model_range(
        model_map, model_size, gate_offset, gate_weight_bytes, &gate_inner);
    id<MTLBuffer> up_wbuf = ds4_gpu_wrap_model_range(
        model_map, model_size, up_offset, gate_weight_bytes, &up_inner);
    id<MTLBuffer> down_wbuf = ds4_gpu_wrap_model_range(
        model_map, model_size, down_offset, down_weight_bytes, &down_inner);
    if (!gate_wbuf || !up_wbuf || !down_wbuf) return 0;
    ds4_gpu_mv_dispatch gate_dispatch = ds4_gpu_make_q8_0_mv_dispatch();
    id<MTLComputePipelineState> gate_pipeline =
        ds4_gpu_get_mul_mv_pipeline(
            "kernel_core_shared_gate_up_swiglu_q8_0_split", gate_dispatch.nsg);
    id<MTLComputePipelineState> down_pipeline =
        ds4_gpu_get_mul_mv_pipeline("kernel_core_shared_down_q8_0_split", 4);
    g_parallel_q8_nsg = 4;
    if (!gate_pipeline || !down_pipeline ||
        down_pipeline.maxTotalThreadsPerThreadgroup < 128u) {
        return 0;
    }
    ds4_gpu_close_batch_encoder();
    g_batch_encoder_concurrent = YES;
    g_parallel_gate_up_pipeline = gate_pipeline;
    g_parallel_gate_weight = gate_wbuf;
    g_parallel_up_weight = up_wbuf;
    g_parallel_gate_x = xbuf;
    g_parallel_gate_out = gatebuf;
    g_parallel_up_out = upbuf;
    g_parallel_mid_out = midbuf;
    g_parallel_gate_weight_offset = (NSUInteger)gate_inner;
    g_parallel_up_weight_offset = (NSUInteger)up_inner;
    g_parallel_gate_x_offset = ds4_gpu_tensor_offset(x);
    g_parallel_gate_out_offset = ds4_gpu_tensor_offset(gate);
    g_parallel_up_out_offset = ds4_gpu_tensor_offset(up);
    g_parallel_mid_out_offset = ds4_gpu_tensor_offset(mid);
    g_parallel_gate_up_args = ds4_gpu_make_q8_0_mv_args(model_dim, shared_dim);
    g_parallel_gate_up_args.nr0 = gate_dispatch.nr0;
    g_parallel_gate_up_clamp = clamp;
    g_parallel_gate_up_nsg = gate_dispatch.nsg;
    g_parallel_gate_up_nr0 = gate_dispatch.nr0;
    g_parallel_gate_up_smem = gate_dispatch.smem;
    g_parallel_q8_pipeline = down_pipeline;
    g_parallel_q8_weight = down_wbuf;
    g_parallel_q8_x = midbuf;
    g_parallel_q8_out = outbuf;
    g_parallel_q8_weight_offset = (NSUInteger)down_inner;
    g_parallel_q8_x_offset = ds4_gpu_tensor_offset(mid);
    g_parallel_q8_out_offset = ds4_gpu_tensor_offset(shared_out);
    g_parallel_q8_args = ds4_gpu_make_q8_0_mv_args(shared_dim, model_dim);
    g_parallel_q8_args.nr0 = 2;
    g_parallel_split_active = YES;
    g_parallel_split_args = (ds4_gpu_shared_split_args) {
        .tp_rank = (int32_t)tp_rank,
        .tp_world = (int32_t)tp_world,
        .n_expert = (int32_t)n_expert,
        .n_expert_used = (int32_t)n_expert_used,
        .shared_dim = (int32_t)shared_dim,
        .lane_granule = 64,
        .shift_q16 = (int32_t)shift_q16,
        .rank1_first = (int32_t)rank1_first,
    };
    g_parallel_split_ids = idsbuf;
    g_parallel_split_ids_offset = ds4_gpu_tensor_offset(selected);
    g_parallel_ffn_mode = 2;
    g_parallel_ffn_stage = 0;
    g_parallel_q8_pending = YES;
    g_parallel_q8_encoded = NO;
    return 1;
}

int ds4_gpu_qkv_pair_quad_compressor_store_tensor(
        ds4_gpu_tensor       *qr,
        ds4_gpu_tensor       *kv_raw,
        ds4_gpu_tensor       *out0_kv,
        ds4_gpu_tensor       *out0_score,
        ds4_gpu_tensor       *out1_kv,
        ds4_gpu_tensor       *out1_score,
        ds4_gpu_tensor       *state0_kv,
        ds4_gpu_tensor       *state0_score,
        ds4_gpu_tensor       *state1_kv,
        ds4_gpu_tensor       *state1_score,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              q_a_offset,
        uint64_t              kv_offset,
        uint64_t              weight0_kv_offset,
        uint64_t              weight0_score_offset,
        uint64_t              weight1_kv_offset,
        uint64_t              weight1_score_offset,
        uint64_t              ape0_offset,
        uint32_t              ape0_type,
        uint64_t              ape1_offset,
        uint32_t              ape1_type,
        uint32_t              in_dim,
        uint32_t              q_rank,
        uint32_t              kv_dim,
        uint32_t              width0,
        uint32_t              width1,
        const ds4_gpu_tensor *x,
        uint32_t              ratio,
        uint32_t              pos) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!qr || !kv_raw || !out0_kv || !out0_score || !out1_kv || !out1_score ||
        !state0_kv || !state0_score || !state1_kv || !state1_score ||
        !model_map || !x || ratio == 0u || (in_dim & 31u) != 0 ||
        (width0 & 1u) != 0 || (width1 & 1u) != 0) {
        return 0;
    }

    @autoreleasepool {
        const uint64_t q8_row_bytes = (in_dim / 32u) * 34u;
        const uint64_t f16_row_bytes = (uint64_t)in_dim * sizeof(uint16_t);
        const uint64_t q_a_bytes = (uint64_t)q_rank * q8_row_bytes;
        const uint64_t kv_bytes = (uint64_t)kv_dim * q8_row_bytes;
        const uint64_t weight0_bytes = (uint64_t)width0 * f16_row_bytes;
        const uint64_t weight1_bytes = (uint64_t)width1 * f16_row_bytes;
        const uint64_t state_rows = ratio == 4u ? 2u * ratio : ratio;
        const uint64_t ape0_bytes = (uint64_t)width0 * ratio *
                                    (ape0_type == 1u ? 2u : 4u);
        const uint64_t ape1_bytes = (uint64_t)width1 * ratio *
                                    (ape1_type == 1u ? 2u : 4u);
        if (q_a_offset > model_size || q_a_bytes > model_size - q_a_offset ||
            kv_offset > model_size || kv_bytes > model_size - kv_offset ||
            weight0_kv_offset > model_size ||
            weight0_bytes > model_size - weight0_kv_offset ||
            weight0_score_offset > model_size ||
            weight0_bytes > model_size - weight0_score_offset ||
            weight1_kv_offset > model_size ||
            weight1_bytes > model_size - weight1_kv_offset ||
            weight1_score_offset > model_size ||
            weight1_bytes > model_size - weight1_score_offset ||
            ape0_offset > model_size || ape0_bytes > model_size - ape0_offset ||
            ape1_offset > model_size || ape1_bytes > model_size - ape1_offset) {
            return -1;
        }
        if (ds4_gpu_tensor_bytes(qr) < (uint64_t)q_rank * sizeof(float) ||
            ds4_gpu_tensor_bytes(kv_raw) < (uint64_t)kv_dim * sizeof(float) ||
            ds4_gpu_tensor_bytes(out0_kv) < (uint64_t)width0 * sizeof(float) ||
            ds4_gpu_tensor_bytes(out0_score) < (uint64_t)width0 * sizeof(float) ||
            ds4_gpu_tensor_bytes(out1_kv) < (uint64_t)width1 * sizeof(float) ||
            ds4_gpu_tensor_bytes(out1_score) < (uint64_t)width1 * sizeof(float) ||
            ds4_gpu_tensor_bytes(x) < (uint64_t)in_dim * sizeof(float) ||
            ds4_gpu_tensor_bytes(state0_kv) < state_rows * width0 * sizeof(float) ||
            ds4_gpu_tensor_bytes(state0_score) < state_rows * width0 * sizeof(float) ||
            ds4_gpu_tensor_bytes(state1_kv) < state_rows * width1 * sizeof(float) ||
            ds4_gpu_tensor_bytes(state1_score) < state_rows * width1 * sizeof(float)) {
            return -1;
        }

        uint64_t q_a_inner = 0, kv_inner = 0;
        uint64_t w0kv_inner = 0, w0sc_inner = 0, w1kv_inner = 0, w1sc_inner = 0;
        uint64_t ape0_inner = 0, ape1_inner = 0;
        id<MTLBuffer> qw0buf = ds4_gpu_wrap_model_range(model_map, model_size, q_a_offset, q_a_bytes, &q_a_inner);
        id<MTLBuffer> qw1buf = ds4_gpu_wrap_model_range(model_map, model_size, kv_offset, kv_bytes, &kv_inner);
        id<MTLBuffer> w0kvbuf = ds4_gpu_wrap_model_range(model_map, model_size, weight0_kv_offset, weight0_bytes, &w0kv_inner);
        id<MTLBuffer> w0scbuf = ds4_gpu_wrap_model_range(model_map, model_size, weight0_score_offset, weight0_bytes, &w0sc_inner);
        id<MTLBuffer> w1kvbuf = width1 != 0u
            ? ds4_gpu_wrap_model_range(model_map, model_size, weight1_kv_offset,
                                       weight1_bytes, &w1kv_inner)
            : w0kvbuf;
        id<MTLBuffer> w1scbuf = width1 != 0u
            ? ds4_gpu_wrap_model_range(model_map, model_size, weight1_score_offset,
                                       weight1_bytes, &w1sc_inner)
            : w0scbuf;
        id<MTLBuffer> ape0buf = ds4_gpu_wrap_model_range(model_map, model_size, ape0_offset, ape0_bytes, &ape0_inner);
        id<MTLBuffer> ape1buf = width1 != 0u
            ? ds4_gpu_wrap_model_range(model_map, model_size, ape1_offset,
                                       ape1_bytes, &ape1_inner)
            : ape0buf;
        if (width1 == 0u) {
            w1kv_inner = w0kv_inner;
            w1sc_inner = w0sc_inner;
            ape1_inner = ape0_inner;
        }
        if (!qw0buf || !qw1buf || !w0kvbuf || !w0scbuf ||
            !w1kvbuf || !w1scbuf || !ape0buf || !ape1buf) return -1;

        ds4_gpu_q8_0_matvec_args args0 = ds4_gpu_make_q8_0_mv_args(in_dim, q_rank);
        ds4_gpu_q8_0_matvec_args args1 = ds4_gpu_make_q8_0_mv_args(in_dim, kv_dim);
        args0.nr0 = 2;
        args1.nr0 = 2;
        ds4_gpu_f16_matvec_args cargs = ds4_gpu_make_f16_mv_args(in_dim, width0);
        cargs.nr0 = 2;
        ds4_gpu_compressor_store_one_args store0_args = {
            .width = width0,
            .ratio = ratio,
            .pos = pos,
            .ape_type = ape0_type,
        };
        ds4_gpu_compressor_store_one_args store1_args = {
            .width = width1,
            .ratio = ratio,
            .pos = pos,
            .ape_type = ape1_type,
        };
        const uint32_t max_out = q_rank > kv_dim ? q_rank : kv_dim;
        const uint32_t pair_vtgs = (max_out + 1u) / 2u;
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_mul_mv_pipeline(
            "kernel_core_qkv_pair_quad_compressor_store_q8_0", 8);
        if (!pipeline) return 0;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args0 length:sizeof(args0) atIndex:0];
        [enc setBytes:&args1 length:sizeof(args1) atIndex:1];
        [enc setBytes:&cargs length:sizeof(cargs) atIndex:2];
        [enc setBytes:&store0_args length:sizeof(store0_args) atIndex:3];
        [enc setBytes:&store1_args length:sizeof(store1_args) atIndex:4];
        [enc setBytes:&pair_vtgs length:sizeof(pair_vtgs) atIndex:5];
        [enc setBuffer:qw0buf offset:(NSUInteger)q_a_inner atIndex:6];
        [enc setBuffer:qw1buf offset:(NSUInteger)kv_inner atIndex:7];
        [enc setBuffer:w0kvbuf offset:(NSUInteger)w0kv_inner atIndex:8];
        [enc setBuffer:w0scbuf offset:(NSUInteger)w0sc_inner atIndex:9];
        [enc setBuffer:w1kvbuf offset:(NSUInteger)w1kv_inner atIndex:10];
        [enc setBuffer:w1scbuf offset:(NSUInteger)w1sc_inner atIndex:11];
        [enc setBuffer:ds4_gpu_tensor_buffer(x) offset:ds4_gpu_tensor_offset(x) atIndex:12];
        [enc setBuffer:ds4_gpu_tensor_buffer(qr) offset:ds4_gpu_tensor_offset(qr) atIndex:13];
        [enc setBuffer:ds4_gpu_tensor_buffer(kv_raw) offset:ds4_gpu_tensor_offset(kv_raw) atIndex:14];
        [enc setBuffer:ds4_gpu_tensor_buffer(out0_kv) offset:ds4_gpu_tensor_offset(out0_kv) atIndex:15];
        [enc setBuffer:ds4_gpu_tensor_buffer(out0_score) offset:ds4_gpu_tensor_offset(out0_score) atIndex:16];
        [enc setBuffer:ds4_gpu_tensor_buffer(out1_kv) offset:ds4_gpu_tensor_offset(out1_kv) atIndex:17];
        [enc setBuffer:ds4_gpu_tensor_buffer(out1_score) offset:ds4_gpu_tensor_offset(out1_score) atIndex:18];
        [enc setBuffer:ape0buf offset:(NSUInteger)ape0_inner atIndex:19];
        [enc setBuffer:ape1buf offset:(NSUInteger)ape1_inner atIndex:20];
        [enc setBuffer:ds4_gpu_tensor_buffer(state0_kv) offset:ds4_gpu_tensor_offset(state0_kv) atIndex:21];
        [enc setBuffer:ds4_gpu_tensor_buffer(state0_score) offset:ds4_gpu_tensor_offset(state0_score) atIndex:22];
        [enc setBuffer:ds4_gpu_tensor_buffer(state1_kv) offset:ds4_gpu_tensor_offset(state1_kv) atIndex:23];
        [enc setBuffer:ds4_gpu_tensor_buffer(state1_score) offset:ds4_gpu_tensor_offset(state1_score) atIndex:24];
        [enc setThreadgroupMemoryLength:2u * 2u * 2u * 32u * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(
                (NSUInteger)(pair_vtgs + 1u) / 2u +
                ((NSUInteger)width0 + (NSUInteger)width1 + 1u) / 2u, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(
                cb, owned, "qkv pair + quad compressor store")) {
            return -1;
        }
    }

    return 1;
}

int ds4_gpu_matmul_q8_0_rbf16_seam_mix_tensor(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              in_dim,
        uint64_t              out_dim,
        const ds4_gpu_tensor *x,
        const ds4_gpu_seam_mix *seam) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!out || !x || !model_map || (in_dim % 32u) != 0 || in_dim <= 256u || out_dim == 0 || out_dim > 65536u)
        return 0;
    @autoreleasepool {
        const uint64_t blocks = in_dim / 32u;
        const uint64_t row_bytes = blocks * 34u;
        const uint64_t weight_bytes = (out_dim - 1u) * row_bytes + blocks * 34u;
        if (weight_offset > model_size || weight_bytes > model_size - weight_offset) {
            fprintf(stderr, "ds4: Metal q_b with the seam's mix: q_b's range is outside the mapped model\n");
            return 0;
        }
        id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(x);
        id<MTLBuffer> outbuf = ds4_gpu_tensor_buffer(out);
        if (!xbuf || !outbuf || ds4_gpu_tensor_bytes(x) < in_dim * sizeof(float) ||
            ds4_gpu_tensor_bytes(out) < out_dim * sizeof(float)) {
            fprintf(stderr, "ds4: Metal q_b with the seam's mix received undersized buffers\n");
            return 0;
        }
        uint64_t w_inner = 0;
        id<MTLBuffer> wbuf = ds4_gpu_wrap_model_range(model_map, model_size, weight_offset, weight_bytes, &w_inner);
        ds4_gpu_seam_mix_bound mixb;
        if (!wbuf || !ds4_gpu_seam_mix_prepare(seam, model_map, model_size, &mixb)) return 0;

        ds4_gpu_q8_0_matvec_args mv_args = ds4_gpu_make_q8_0_mv_args(in_dim, out_dim);
        mv_args.nb01 = row_bytes;
        ds4_gpu_mv_dispatch mv_dispatch = ds4_gpu_make_q8_0_mv_dispatch();
        mv_dispatch.nsg = ds4_gpu_q8_0_mv_nsg_for_k(mv_dispatch.nsg, in_dim);
        if (mv_dispatch.nr0 != 2 || mv_dispatch.nsg < 1 || mv_dispatch.nsg > 16) return 0;
        mv_args.nr0 = mv_dispatch.nr0;
        id<MTLComputePipelineState> pipeline =
            ds4_gpu_get_mul_mv_pipeline("kernel_mul_mv_q8_0_f32_rbf16_seam_mix", mv_dispatch.nsg);
        if (!pipeline) return 0;
        const NSUInteger shared = mv_dispatch.smem > DS4_GPU_SEAM_MIX_SHARED ? mv_dispatch.smem : DS4_GPU_SEAM_MIX_SHARED;

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&mv_args length:sizeof(mv_args) atIndex:0];
        [enc setBuffer:wbuf offset:(NSUInteger)w_inner atIndex:1];
        [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(x) atIndex:2];
        [enc setBuffer:outbuf offset:ds4_gpu_tensor_offset(out) atIndex:3];
        ds4_gpu_seam_mix_set(enc, &mixb, 4u);
        [enc setThreadgroupMemoryLength:shared atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(6u + ((NSUInteger)out_dim + 1u) / 2u, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(32, (NSUInteger)mv_dispatch.nsg, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        if (!ds4_gpu_finish_command_buffer(cb, owned, "Q8_0 q_b with the seam's mix")) return -1;
    }
    return 1;
}

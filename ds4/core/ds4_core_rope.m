int ds4_gpu_decode_attn_rope_fuse_available(void) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (g_rope_tail_inplace_pair_affine_pipeline == nil) return 0;
    if (getenv("DS4_METAL_DISABLE_INPLACE_ROPE_PAIR") != NULL) return 0;
    if (getenv("DS4_METAL_DISABLE_AFFINE_ROPE_PAIR") != NULL) return 0;
    if (!ds4_gpu_device_name_contains("M3") && !ds4_gpu_device_name_contains("M5")) return 0;
    return 1;
}

static int ds4_gpu_encode_rope_tail_inplace(
        id<MTLCommandBuffer>                 cb,
        id<MTLBuffer>                        xbuf,
        NSUInteger                           xoff,
        const ds4_gpu_rope_tail_batch_args *args,
        uint32_t                             n_tok,
        uint32_t                             n_head,
        uint32_t                             head_dim,
        uint32_t                             pos0,
        uint32_t                             pos_step) {
    const uint32_t tail_threads = args->n_dims > 0 ? (uint32_t)args->n_dims : 0u;
    const bool lane_compatible =
        tail_threads <= head_dim && ((head_dim - tail_threads) & 31u) == 0u;
    const bool use_inplace_pair =
        g_rope_tail_inplace_pair_pipeline != nil &&
        getenv("DS4_METAL_DISABLE_INPLACE_ROPE_PAIR") == NULL &&
        args->mode == 0 && !args->src2 &&
        lane_compatible &&
        (ds4_gpu_device_name_contains("M3") ||
         (ds4_gpu_device_name_contains("M5") && n_tok == 1u));
    const bool use_shared_coeff =
        use_inplace_pair &&
        g_rope_tail_inplace_pair_shared4_pipeline != nil &&
        getenv("DS4_METAL_DISABLE_SHARED_ROPE_COEFF") == NULL &&
        tail_threads == 64u && n_head >= 4u && n_tok >= 32u;
    const bool use_affine_position =
        use_inplace_pair && !use_shared_coeff &&
        g_rope_tail_inplace_pair_affine_pipeline != nil &&
        getenv("DS4_METAL_DISABLE_AFFINE_ROPE_PAIR") == NULL &&
        n_tok == 1u &&
        (ds4_gpu_device_name_contains("M3") ||
         ds4_gpu_device_name_contains("M5"));

    int32_t pos_stack[256];
    int32_t *pos = NULL;
    id<MTLBuffer> posbuf = nil;
    const NSUInteger pos_bytes = (NSUInteger)n_tok * sizeof(int32_t);
    if (!use_affine_position) {
        pos = pos_stack;
        if (n_tok > (uint32_t)(sizeof(pos_stack) / sizeof(pos_stack[0]))) {
            pos = malloc((size_t)n_tok * sizeof(*pos));
            if (!pos) {
                fprintf(stderr, "ds4: failed to allocate Metal RoPE position buffer\n");
                return 0;
            }
        }
        for (uint32_t t = 0; t < n_tok; t++) {
            pos[t] = (int32_t)(pos0 + t * pos_step);
        }

        if (pos_bytes > 4096u) {
            posbuf = ds4_gpu_new_transient_buffer(
                pos_bytes, "ds4_rope_positions");
            if (!posbuf) {
                if (pos != pos_stack) free(pos);
                return 0;
            }
            memcpy([posbuf contents], pos, pos_bytes);
        }
    }

    ds4_gpu_rope_affine_pair_args affine_args;
    if (use_affine_position) {
        const uint64_t row_bytes = (uint64_t)head_dim * sizeof(float);
        affine_args = (ds4_gpu_rope_affine_pair_args) {
            .row_bytes = row_bytes,
            .token_bytes = (uint64_t)n_head * row_bytes,
            .head_dim = (int32_t)head_dim,
            .n_dims = args->n_dims,
            .n_ctx_orig = args->n_ctx_orig,
            .inverse = args->inverse,
            .pos0 = pos0,
            .pos_step = pos_step,
            .freq_base = args->freq_base,
            .freq_scale = args->freq_scale,
            .ext_factor = args->ext_factor,
            .attn_factor = args->attn_factor,
            .beta_fast = args->beta_fast,
            .beta_slow = args->beta_slow,
        };
    }
    const NSUInteger reference_nth =
        (NSUInteger)(head_dim < 256u ? head_dim : 256u);
    const NSUInteger pair_nth =
        (NSUInteger)(tail_threads < 256u ? tail_threads : 256u);
    const NSUInteger nth = use_shared_coeff ? 256u :
        (use_inplace_pair ? pair_nth : reference_nth);
    const NSUInteger head_groups = use_shared_coeff ?
        (NSUInteger)((n_head + 3u) / 4u) : (NSUInteger)n_head;
    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
    id<MTLComputePipelineState> pipeline = use_affine_position ?
        g_rope_tail_inplace_pair_affine_pipeline :
        (use_shared_coeff ?
            g_rope_tail_inplace_pair_shared4_pipeline :
            (use_inplace_pair ?
                g_rope_tail_inplace_pair_pipeline : g_rope_tail_batch_pipeline));
    [enc setComputePipelineState:pipeline];
    if (use_affine_position) {
        [enc setBytes:&affine_args length:sizeof(affine_args) atIndex:0];
    } else {
        [enc setBytes:args length:sizeof(*args) atIndex:0];
    }
    [enc setBuffer:xbuf offset:xoff atIndex:1];
    if (!use_affine_position) {
        if (posbuf) {
            [enc setBuffer:posbuf offset:0 atIndex:2];
        } else {
            [enc setBytes:pos length:pos_bytes atIndex:2];
        }
        [enc setBuffer:xbuf offset:xoff atIndex:3];
    }
    [enc setBuffer:xbuf offset:xoff atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(head_groups, n_tok, 1)
         threadsPerThreadgroup:MTLSizeMake(nth ? nth : 1u, 1, 1)];
    ds4_gpu_end_compute_encoder(cb, enc);

    if (pos && pos != pos_stack) free(pos);
    return 1;
}
int ds4_gpu_rope_tail_tensor(
        ds4_gpu_tensor *x,
        uint32_t          n_tok,
        uint32_t          n_head,
        uint32_t          head_dim,
        uint32_t          n_rot,
        uint32_t          pos0,
        uint32_t          n_ctx_orig,
        bool              inverse,
        float             freq_base,
        float             freq_scale,
        float             ext_factor,
        float             attn_factor,
        float             beta_fast,
        float             beta_slow) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!x || n_tok == 0 || n_head == 0 || head_dim == 0 || n_rot > head_dim || (n_rot & 1u) != 0) {
        return 0;
    }
    if (n_rot == 0) return 1;

    @autoreleasepool {
        id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(x);
        const uint64_t bytes = (uint64_t)n_tok * n_head * head_dim * sizeof(float);
        if (!xbuf || ds4_gpu_tensor_bytes(x) < bytes) {
            fprintf(stderr, "ds4: Metal RoPE received undersized activation buffer\n");
            return 0;
        }

        ds4_gpu_rope_tail_batch_args args = ds4_gpu_make_rope_tail_args(
            n_tok, n_head, head_dim, n_rot, n_ctx_orig, inverse,
            freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        if (!ds4_gpu_encode_rope_tail_inplace(cb,
                                                xbuf,
                                                ds4_gpu_tensor_offset(x),
                                                &args,
                                                n_tok,
                                                n_head,
                                                head_dim,
                                                pos0,
                                                1)) {
            return 0;
        }

        if (!ds4_gpu_finish_command_buffer(cb, owned, "RoPE tail")) return 0;
    }

    return 1;
}

typedef struct {
    float freq[32];
    float mscale;
    bool  set;
} ds4_core_rope_override;

static void core_rope_override_set(ds4_core_rope_override *o, const float *freq, uint32_t n_pairs, float mscale) {
    memset(o->freq, 0, sizeof(o->freq));
    for (uint32_t i = 0; freq && i < n_pairs && i < 32u; i++) o->freq[i] = freq[i];
    o->mscale = freq ? mscale : 1.0f;
    o->set = freq != NULL;
}

static void core_rope_override_fill(const ds4_core_rope_override *o, float *freq, float *mscale, uint32_t n_rot,
                                    float base) {
    for (uint32_t i = 0; i < 32u; i++) {
        freq[i] = o->set ? o->freq[i] :
                  i < n_rot / 2u ? powf(base, -2.0f * (float)i / (float)n_rot) : 0.0f;
    }
    *mscale = o->set ? o->mscale : 1.0f;
}

int ds4_gpu_core_rope_span_tensor(
        ds4_gpu_tensor *x,
        uint32_t        n_tokens,
        uint32_t        n_head,
        uint32_t        head_dim,
        uint32_t        rot_dim,
        uint32_t        rot_offset,
        uint32_t        pos0,
        uint32_t        n_ctx_orig,
        float           freq_base,
        float           freq_scale,
        float           ext_factor,
        float           attn_factor,
        float           beta_fast,
        float           beta_slow,
        const char     *label) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!x || n_tokens == 0 || n_head == 0 || head_dim == 0 ||
        rot_dim == 0 || rot_offset > head_dim || rot_dim > head_dim - rot_offset ||
        (rot_dim & 1u) != 0 ||
        pos0 > UINT32_MAX - n_tokens ||
        !isfinite(freq_base) || freq_base <= 0.0f ||
        !isfinite(freq_scale) || freq_scale <= 0.0f ||
        !isfinite(ext_factor) || !isfinite(attn_factor) ||
        !isfinite(beta_fast) || !isfinite(beta_slow)) {
        return 0;
    }

    @autoreleasepool {
        id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(x);
        const uint64_t bytes = (uint64_t)n_tokens * n_head * head_dim * sizeof(float);
        if (!xbuf || ds4_gpu_tensor_bytes(x) < bytes) {
            fprintf(stderr, "ds4: Metal %s received undersized buffer\n",
                    label ? label : "RoPE span");
            return 0;
        }

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb || g_rope_tail_inplace_pair_affine_pipeline == nil) return 0;
        const uint64_t row_bytes = (uint64_t)head_dim * sizeof(float);
        ds4_gpu_rope_affine_pair_args affine = {
            .row_bytes = row_bytes,
            .token_bytes = (uint64_t)n_head * row_bytes,
            .head_dim = (int32_t)rot_dim,
            .n_dims = (int32_t)rot_dim,
            .n_ctx_orig = (int32_t)n_ctx_orig,
            .inverse = 0,
            .pos0 = pos0,
            .pos_step = 1,
            .freq_base = freq_base,
            .freq_scale = freq_scale,
            .ext_factor = ext_factor,
            .attn_factor = attn_factor,
            .beta_fast = beta_fast,
            .beta_slow = beta_slow,
        };
        const NSUInteger off = ds4_gpu_tensor_offset(x) + (NSUInteger)rot_offset * sizeof(float);
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:g_rope_tail_inplace_pair_affine_pipeline];
        [enc setBytes:&affine length:sizeof(affine) atIndex:0];
        [enc setBuffer:xbuf offset:off atIndex:1];
        [enc setBuffer:xbuf offset:off atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_head, (NSUInteger)n_tokens, 1)
             threadsPerThreadgroup:MTLSizeMake(rot_dim < 256u ? rot_dim : 256u, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(cb, owned, label ? label : "RoPE span")) return 0;
    }

    return 1;
}

int ds4_gpu_head_rms_norm_rope_tail_tensor(
        ds4_gpu_tensor *x,
        uint32_t          n_tok,
        uint32_t          n_head,
        uint32_t          head_dim,
        uint32_t          n_rot,
        uint32_t          pos0,
        uint32_t          n_ctx_orig,
        bool              inverse,
        float             freq_base,
        float             freq_scale,
        float             ext_factor,
        float             attn_factor,
        float             beta_fast,
        float             beta_slow,
        float             eps) {
    if (!g_initialized && !ds4_gpu_init()) return 0;
    if (!x || n_tok == 0u || n_head == 0u || head_dim == 0u ||
        (head_dim & 3u) != 0u || n_rot > head_dim ||
        pos0 > (uint32_t)INT32_MAX - n_tok) {
        return 0;
    }

    @autoreleasepool {
        id<MTLBuffer> xbuf = ds4_gpu_tensor_buffer(x);
        const uint64_t bytes =
            (uint64_t)n_tok * n_head * head_dim * sizeof(float);
        if (!xbuf || ds4_gpu_tensor_bytes(x) < bytes) {
            fprintf(stderr,
                    "ds4: Metal fused head norm/RoPE received undersized activation buffer\n");
            return 0;
        }

        id<MTLComputePipelineState> pipeline =
            g_use_core_head_rms_norm_rope_tail_pipeline
            ? g_core_head_rms_norm_rope_tail_pipeline
            : ds4_gpu_get_pipeline(
                  "kernel_core_head_rms_norm_rope_tail_f32");
        if (!pipeline) return 0;

        struct {
            int32_t n_head;
            int32_t head_dim;
            int32_t head_dim4;
            int32_t n_dims;
            int32_t n_ctx_orig;
            int32_t pos0;
            int32_t inverse;
            float eps;
            float freq_base;
            float freq_scale;
            float ext_factor;
            float attn_factor;
            float beta_fast;
            float beta_slow;
        } args = {
            .n_head = (int32_t)n_head,
            .head_dim = (int32_t)head_dim,
            .head_dim4 = (int32_t)(head_dim / 4u),
            .n_dims = (int32_t)n_rot,
            .n_ctx_orig = (int32_t)n_ctx_orig,
            .pos0 = (int32_t)pos0,
            .inverse = inverse ? 1 : 0,
            .eps = eps,
            .freq_base = freq_base,
            .freq_scale = freq_scale,
            .ext_factor = ext_factor,
            .attn_factor = attn_factor,
            .beta_fast = beta_fast,
            .beta_slow = beta_slow,
        };

        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb) return 0;

        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:xbuf offset:ds4_gpu_tensor_offset(x) atIndex:1];
        [enc setThreadgroupMemoryLength:32u * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(n_head, n_tok, 1)
             threadsPerThreadgroup:MTLSizeMake(
                 ds4_gpu_rms_norm_pipeline_threads(head_dim, pipeline),
                 1,
                 1)];
        ds4_gpu_end_compute_encoder(cb, enc);

        if (!ds4_gpu_finish_command_buffer(
                cb, owned, "fused head norm/RoPE")) {
            return 0;
        }
    }

    return 1;
}

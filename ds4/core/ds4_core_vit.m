typedef struct { uint32_t rows, width, in_dim, n_head, head_dim, mode, grid_w; float eps, theta; } core_vit_args;

static int core_vit_dispatch_len(const char *kernel, const void *a, size_t len, const ds4_core_bind *b, int n_bind,
                                 MTLSize grid, MTLSize tg, const char *what) {
    id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline(kernel);
    if (!pipeline) {
        fprintf(stderr, "ds4: ViT has no kernel %s\n", kernel);
        return 0;
    }
    int owned = 0;
    id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
    id<MTLComputeCommandEncoder> enc = cb ? ds4_gpu_compute_encoder(cb) : nil;
    if (!enc) {
        fprintf(stderr, "ds4: ViT could not open an encoder for %s\n", kernel);
        return 0;
    }
    [enc setComputePipelineState:pipeline];
    [enc setBytes:a length:len atIndex:0];
    for (int i = 0; i < n_bind; i++) [enc setBuffer:b[i].buf offset:b[i].off atIndex:(NSUInteger)(i + 1)];
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    ds4_gpu_end_compute_encoder(cb, enc);
    const int ok = ds4_gpu_finish_command_buffer(cb, owned, what);
    if (!ok) fprintf(stderr, "ds4: ViT kernel %s failed\n", kernel);
    return ok;
}

typedef struct { uint32_t rows, width; float eps; } core_vit_rows_args;

static int core_vit_norm(const core_vit_args *a, const ds4_core_bind *b, int n, const char *what) {
    const core_vit_rows_args c = { a->rows, a->width, a->eps };
    return core_vit_dispatch_len("kernel_core_vit_layernorm", &c, sizeof(c), b, n,
                                 MTLSizeMake(a->rows, 1, 1), MTLSizeMake(256, 1, 1), what);
}

static int core_vit_rms(const core_vit_args *a, const ds4_core_bind *b, int n, const char *what) {
    const core_vit_rows_args c = { a->rows, a->width, a->eps };
    return core_vit_dispatch_len("kernel_core_vit_rms_norm", &c, sizeof(c), b, n,
                                 MTLSizeMake(a->rows, 1, 1), MTLSizeMake(256, 1, 1), what);
}

static int core_vit_residual(const core_vit_args *a, const ds4_core_bind *b, int n, const char *what) {
    const core_vit_rows_args c = { a->rows, a->width, a->eps };
    const uint64_t count = (uint64_t)a->rows * a->width;
    return core_vit_dispatch_len("kernel_core_vit_bias_residual", &c, sizeof(c), b, n,
                                 MTLSizeMake((NSUInteger)((count + 255u) / 256u), 1, 1), MTLSizeMake(256, 1, 1), what);
}

static int core_vit_dispatch(const char *kernel, const core_vit_args *a, const ds4_core_bind *b, int n_bind,
                             MTLSize grid, MTLSize tg, const char *what) {
    return core_vit_dispatch_len(kernel, a, sizeof(*a), b, n_bind, grid, tg, what);
}

static int core_vit_rows(const char *kernel, const core_vit_args *a, const ds4_core_bind *b, int n, const char *what) {
    return core_vit_dispatch(kernel, a, b, n, MTLSizeMake(a->rows, 1, 1), MTLSizeMake(256, 1, 1), what);
}

static int core_vit_elems(const char *kernel, const core_vit_args *a, const ds4_core_bind *b, int n, uint64_t count, const char *what) {
    return core_vit_dispatch(kernel, a, b, n, MTLSizeMake((NSUInteger)((count + 255u) / 256u), 1, 1), MTLSizeMake(256, 1, 1), what);
}

static bool core_vit_w(ds4_core_bind *b, const void *map, uint64_t size, uint64_t off, uint64_t n, const char *what) {
    return ds4_core_bind_weight(b, map, size, off, n * sizeof(float), what);
}

static bool core_vit_t(ds4_core_bind *b, const ds4_gpu_tensor *t, uint64_t n, const char *what) {
    return ds4_core_bind_tensor(b, t, n * sizeof(float), what);
}

int ds4_gpu_core_add_row_bias_f32_tensor(ds4_gpu_tensor *out, const void *model_map, uint64_t model_size,
                                        uint64_t bias_offset, uint32_t rows, uint32_t width) {
    const uint64_t count = (uint64_t)rows * width;
    if (count == 0 || count > UINT32_MAX || (!g_initialized && !ds4_gpu_init())) return 0;
    @autoreleasepool {
        const core_vit_args a = { .rows = rows, .width = width, .mode = 2 };
        ds4_core_bind b[2];
        return core_vit_t(&b[0], out, count, "F32 row bias output") &&
               b[0].off % sizeof(float) == 0 &&
               core_vit_w(&b[1], model_map, model_size, bias_offset, width, "F32 row bias weights") &&
               b[1].off % sizeof(float) == 0 &&
               core_vit_elems("kernel_core_vit_bias_act", &a, b, 2, count, "F32 row bias");
    }
}

static int core_vit_attention(ds4_gpu_tensor *attn, const ds4_gpu_tensor *q, const ds4_gpu_tensor *k,
                              const ds4_gpu_tensor *v, uint32_t rows, uint32_t W, uint32_t H, uint32_t D,
                              float scale, const uint32_t *seg_end, uint32_t n_seg) {
    if (n_seg == 0) return ds4_gpu_vision_attention_tensor(attn, q, k, v, rows, H, D, scale);
    uint32_t row0 = 0;
    for (uint32_t s = 0; s < n_seg; s++) {
        const uint32_t end = seg_end[s];
        if (end <= row0 || end > rows) return 0;
        const uint64_t off = (uint64_t)row0 * W * sizeof(float), bytes = (uint64_t)(end - row0) * W * sizeof(float);
        ds4_gpu_tensor *ov = ds4_gpu_tensor_view(attn, off, bytes), *qv = ds4_gpu_tensor_view(q, off, bytes);
        ds4_gpu_tensor *kv = ds4_gpu_tensor_view(k, off, bytes), *vv = ds4_gpu_tensor_view(v, off, bytes);
        const int ok = ov && qv && kv && vv && ds4_gpu_vision_attention_tensor(ov, qv, kv, vv, end - row0, H, D, scale);
        ds4_gpu_tensor_free(ov); ds4_gpu_tensor_free(qv); ds4_gpu_tensor_free(kv); ds4_gpu_tensor_free(vv);
        if (!ok) return 0;
        row0 = end;
    }
    return row0 == rows;
}

static int core_vit_mm(ds4_gpu_tensor *out, const void *map, uint64_t size, uint64_t off, uint32_t type,
                       uint64_t in_dim, uint64_t out_dim, const ds4_gpu_tensor *x, uint64_t rows) {
    switch (type) {
    case DS4_METAL_TENSOR_BF16: {
        const ds4_gpu_matvec_item item = {out, off, in_dim, out_dim, x};
        return ds4_gpu_core_matmul_bf16_multi_rows_tensor(&item, 1, (uint32_t)rows, map, size);
    }
    case DS4_METAL_TENSOR_F32:
        return ds4_gpu_matmul_f32_tensor(out, map, size, off, in_dim, out_dim, x, rows);
    case DS4_METAL_TENSOR_F16:
        return ds4_gpu_matmul_f16_tensor(out, map, size, off, in_dim, out_dim, x, rows);
    default:
        return ds4_gpu_matmul_quant_tensor(out, map, size, off, type, in_dim, out_dim, x, rows);
    }
}

int ds4_gpu_core_vit_encode(const ds4_gpu_core_vit_weights *w, const float *patches, uint32_t rows,
                            uint32_t grid_h, uint32_t grid_w, const float *pos_embed, const int32_t *perm,
                            const int32_t *inv_perm, const int32_t *pos_wh, const uint32_t *seg_end,
                            uint32_t n_seg, float *out) {
    if (ds4_gpu_commands_active()) return 0;
    if (!w || !patches || !pos_embed || !perm || !inv_perm || !pos_wh || !out || rows == 0 ||
        rows != grid_h * grid_w || w->n_layer == 0 || w->n_layer > DS4_CORE_VIT_MAX_LAYERS ||
        w->merge == 0 || (grid_h % w->merge) != 0 || (grid_w % w->merge) != 0 || w->n_head == 0 ||
        !ds4_gpu_vision_attention_head_dim_supported(w->head_dim) || w->head_dim * w->n_head != w->n_embd) {
        fprintf(stderr, "ds4: invalid ViT encoder input\n");
        return 0;
    }
    if (!g_initialized && !ds4_gpu_init()) return 0;
    const void *map = w->map;
    const uint64_t size = w->size;
    const uint32_t E = w->n_embd, FF = w->n_ff, H = w->n_head, D = w->head_dim, IN = w->in_patch, M = w->merge;
    const uint32_t n_out = (grid_h / M) * (grid_w / M), ME = E * M * M;
    const uint64_t N = rows;
    core_vit_args a = { rows, E, IN, H, D, 0, grid_w, w->eps, w->rope_theta };
    ds4_core_bind b[10];
    ds4_gpu_tensor *patch = NULL, *pos = NULL, *x = NULL, *tmp = NULL, *x2 = NULL, *qp = NULL, *kp = NULL, *vp = NULL;
    ds4_gpu_tensor *q = NULL, *k = NULL, *v = NULL, *attn = NULL, *ffn = NULL, *shuf = NULL, *p0 = NULL, *p1 = NULL, *res = NULL;
    ds4_gpu_tensor *permt = NULL, *invt = NULL, *post = NULL;
    int ok = 0;
#define VIT_ALLOC(name_, count_) do { \
        name_ = ds4_gpu_tensor_alloc((uint64_t)(count_)); \
        if (!(name_)) { \
            fprintf(stderr, "ds4: ViT could not allocate %s of %llu bytes\n", #name_, \
                    (unsigned long long)(uint64_t)(count_)); \
            goto cleanup; \
        } \
    } while (0)
    VIT_ALLOC(patch, N * IN * 4u); VIT_ALLOC(pos, N * E * 4u); VIT_ALLOC(x, N * E * 4u); VIT_ALLOC(tmp, N * E * 4u);
    VIT_ALLOC(x2, N * E * 4u); VIT_ALLOC(qp, N * E * 4u); VIT_ALLOC(kp, N * E * 4u); VIT_ALLOC(vp, N * E * 4u);
    VIT_ALLOC(q, N * E * 4u); VIT_ALLOC(k, N * E * 4u); VIT_ALLOC(v, N * E * 4u); VIT_ALLOC(attn, N * E * 4u);
    VIT_ALLOC(ffn, N * FF * 4u); VIT_ALLOC(shuf, (uint64_t)n_out * ME * 4u);
    VIT_ALLOC(p0, (uint64_t)n_out * w->mm0_out * 4u);
    VIT_ALLOC(p1, (uint64_t)n_out * (w->mm1_out ? w->mm1_out : 1u) * 4u);
    VIT_ALLOC(res, (uint64_t)n_out * w->n_out * 4u);
    VIT_ALLOC(permt, N * 4u); VIT_ALLOC(invt, N * 4u); VIT_ALLOC(post, N * 8u);
#undef VIT_ALLOC
    if (!ds4_gpu_tensor_write(patch, 0, patches, N * IN * 4u) || !ds4_gpu_tensor_write(pos, 0, pos_embed, N * E * 4u) ||
        !ds4_gpu_tensor_write(permt, 0, perm, N * 4u) || !ds4_gpu_tensor_write(invt, 0, inv_perm, N * 4u) ||
        !ds4_gpu_tensor_write(post, 0, pos_wh, N * 8u)) {
        fprintf(stderr, "ds4: ViT could not upload its %llu rows of %u\n",
                (unsigned long long)N, E);
        goto cleanup;
    }
    if (!ds4_gpu_begin_commands()) {
        fprintf(stderr, "ds4: ViT could not begin a command batch\n");
        goto cleanup;
    }
    ok = core_vit_t(&b[0], patch, N * IN, "vit patches") && core_vit_w(&b[1], map, size, w->patch_w, (uint64_t)E * IN, "vit patch weight") &&
         core_vit_t(&b[2], pos, N * E, "vit positions") && core_vit_t(&b[3], tmp, N * E, "vit x") &&
         core_vit_elems("kernel_core_vit_patch_embed", &a, b, 4, N * E, "vit patch embed");
    if (ok && w->patch_b)
        ok = ds4_gpu_core_add_row_bias_f32_tensor(tmp, map, size, w->patch_b, rows, E);
    if (ok && w->pre_ln_w)
        ok = core_vit_t(&b[0], tmp, N * E, "vit x") && core_vit_w(&b[1], map, size, w->pre_ln_w, E, "vit pre ln") &&
             core_vit_w(&b[2], map, size, w->pre_ln_b, E, "vit pre ln bias") && core_vit_t(&b[3], x2, N * E, "vit tmp") &&
             core_vit_norm(&a, b, 4, "vit pre norm") &&
             core_vit_t(&b[0], x2, N * E, "vit tmp") && core_vit_t(&b[1], permt, N, "vit perm") &&
             core_vit_t(&b[2], x, N * E, "vit x") &&
             core_vit_elems("kernel_core_vit_gather_rows", &a, b, 3, N * E, "vit window order");
    else if (ok)
        ok = core_vit_t(&b[0], tmp, N * E, "vit tmp") && core_vit_t(&b[1], permt, N, "vit perm") &&
             core_vit_t(&b[2], x, N * E, "vit x") &&
             core_vit_elems("kernel_core_vit_gather_rows", &a, b, 3, N * E, "vit window order");
    const float scale = 1.0f / sqrtf((float)D);
    for (uint32_t il = 0; ok && il < w->n_layer; il++) {
        const ds4_gpu_core_vit_layer *l = &w->layer[il];
        a.rows = rows; a.width = E;
        ok = core_vit_t(&b[0], x, N * E, "vit x") && core_vit_w(&b[1], map, size, l->ln1_w, E, "vit ln1") &&
             core_vit_w(&b[2], map, size, l->ln1_b, E, "vit ln1 bias") && core_vit_t(&b[3], tmp, N * E, "vit tmp") &&
             core_vit_norm(&a, b, 4, "vit ln1") &&
             core_vit_mm(qp, map, size, l->q_w, l->q_type, E, E, tmp, rows) &&
             core_vit_mm(kp, map, size, l->k_w, l->k_type, E, E, tmp, rows) &&
             core_vit_mm(vp, map, size, l->v_w, l->v_type, E, E, tmp, rows) &&
             core_vit_t(&b[0], qp, N * E, "vit q") && core_vit_t(&b[1], kp, N * E, "vit k") && core_vit_t(&b[2], vp, N * E, "vit v") &&
             core_vit_w(&b[3], map, size, l->q_b, E, "vit q bias") && core_vit_w(&b[4], map, size, l->k_b, E, "vit k bias") &&
             core_vit_w(&b[5], map, size, l->v_b, E, "vit v bias") && core_vit_t(&b[6], post, 2u * N, "vit positions") &&
             core_vit_t(&b[7], q, N * E, "vit q") && core_vit_t(&b[8], k, N * E, "vit k") && core_vit_t(&b[9], v, N * E, "vit v") &&
             core_vit_rows(w->rope_theta > 0.0f ? "kernel_core_vit_rope2d" : "kernel_core_vit_qkv_bias",
                           &a, b, 10, "vit qkv") &&
             core_vit_attention(attn, q, k, v, rows, E, H, D, scale, l->global ? NULL : seg_end, l->global ? 0u : n_seg) &&
             core_vit_mm(tmp, map, size, l->out_w, l->out_type, E, E, attn, rows) &&
             core_vit_t(&b[0], x, N * E, "vit x") && core_vit_t(&b[1], tmp, N * E, "vit tmp") &&
             core_vit_w(&b[2], map, size, l->out_b, E, "vit out bias") &&
             core_vit_residual(&a, b, 3, "vit attention residual") &&
             core_vit_t(&b[0], x, N * E, "vit x") && core_vit_w(&b[1], map, size, l->ln2_w, E, "vit ln2") &&
             core_vit_w(&b[2], map, size, l->ln2_b, E, "vit ln2 bias") && core_vit_t(&b[3], tmp, N * E, "vit tmp") &&
             core_vit_norm(&a, b, 4, "vit ln2") &&
             core_vit_mm(ffn, map, size, l->up_w, l->up_type, E, FF, tmp, rows);
        if (!ok) break;
        a.width = FF; a.mode = 1;
        ok = core_vit_t(&b[0], ffn, N * FF, "vit ffn") && core_vit_w(&b[1], map, size, l->up_b, FF, "vit up bias") &&
             core_vit_elems(w->gelu_tanh ? "kernel_core_vit_bias_gelu_tanh" : "kernel_core_vit_bias_act",
                            &a, b, 2, N * FF, "vit gelu") &&
             core_vit_mm(tmp, map, size, l->down_w, l->down_type, FF, E, ffn, rows);
        a.width = E;
        ok = ok && core_vit_t(&b[0], x, N * E, "vit x") && core_vit_t(&b[1], tmp, N * E, "vit tmp") &&
             core_vit_w(&b[2], map, size, l->down_b, E, "vit down bias") &&
             core_vit_residual(&a, b, 3, "vit ffn residual");
    }
    if (ok) {
        a.rows = rows; a.width = E;
        ds4_gpu_tensor *tower = x;
        if (w->post_ln_w) {
            ok = core_vit_t(&b[0], x, N * E, "vit x") && core_vit_w(&b[1], map, size, w->post_ln_w, E, "vit post ln") &&
                 core_vit_w(&b[2], map, size, w->post_ln_b, E, "vit post ln bias") && core_vit_t(&b[3], tmp, N * E, "vit tmp") &&
                 core_vit_norm(&a, b, 4, "vit post norm");
            tower = tmp;
        }
        if (ok && w->pre_norm_w) {
            ok = core_vit_t(&b[0], tower, N * E, "vit tower") &&
                 core_vit_w(&b[1], map, size, w->pre_norm_w, E, "vit projector norm") &&
                 core_vit_t(&b[2], tmp, N * E, "vit tmp") && core_vit_rms(&a, b, 3, "vit projector norm");
            tower = tmp;
        }
        ok = ok && core_vit_t(&b[0], tower, N * E, "vit tower") && core_vit_t(&b[1], invt, N, "vit inverse") &&
             core_vit_t(&b[2], x2, N * E, "vit x") &&
             core_vit_elems("kernel_core_vit_gather_rows", &a, b, 3, N * E, "vit grid order");
        a.rows = n_out; a.width = E; a.mode = M;
        ok = ok && core_vit_t(&b[0], x2, N * E, "vit x") && core_vit_t(&b[1], shuf, (uint64_t)n_out * ME, "vit shuffle") &&
             core_vit_elems("kernel_core_vit_pixel_shuffle", &a, b, 2, (uint64_t)n_out * ME, "vit pixel shuffle") &&
             core_vit_mm(p0, map, size, w->mm0_w, w->mm0_type, ME, w->mm0_out, shuf, n_out);
        a.width = w->mm0_out;
        ok = ok && core_vit_t(&b[0], p0, (uint64_t)n_out * w->mm0_out, "vit projector 0") &&
             (w->mm0_b ? (a.mode = 1, core_vit_w(&b[1], map, size, w->mm0_b, w->mm0_out, "vit projector 0 bias"))
                       : (a.mode = 3, core_vit_t(&b[1], p0, 1, "vit no bias"))) &&
             core_vit_elems(w->gelu_tanh ? "kernel_core_vit_bias_gelu_tanh" : "kernel_core_vit_bias_act",
                            &a, b, 2, (uint64_t)n_out * w->mm0_out, "vit projector gelu");
        if (w->mm1_out == 0) {
            ok = ok && core_vit_mm(res, map, size, w->mm2_w, w->mm2_type, w->mm0_out, w->n_out, p0, n_out);
        } else {
            ok = ok && core_vit_mm(p1, map, size, w->mm1_w, w->mm1_type, w->mm0_out, w->mm1_out, p0, n_out);
            a.width = w->mm1_out;
            ok = ok && core_vit_t(&b[0], p1, (uint64_t)n_out * w->mm1_out, "vit projector 1") &&
                 core_vit_t(&b[1], p1, 1, "vit no bias") &&
                 core_vit_elems(w->gelu_tanh ? "kernel_core_vit_bias_gelu_tanh" : "kernel_core_vit_bias_act",
                                &a, b, 2, (uint64_t)n_out * w->mm1_out, "vit projector gelu") &&
                 core_vit_mm(res, map, size, w->mm2_w, w->mm2_type, w->mm1_out, w->n_out, p1, n_out);
        }
        if (ok && w->mm2_b)
            ok = ds4_gpu_core_add_row_bias_f32_tensor(res, map, size, w->mm2_b, n_out, w->n_out);
    }
    if (!ds4_gpu_end_commands()) ok = 0;
    if (ok) ok = ds4_gpu_tensor_read(res, 0, out, (uint64_t)n_out * w->n_out * sizeof(float));
cleanup:
    ds4_gpu_tensor_free(res); ds4_gpu_tensor_free(p1); ds4_gpu_tensor_free(p0); ds4_gpu_tensor_free(shuf);
    ds4_gpu_tensor_free(ffn); ds4_gpu_tensor_free(attn); ds4_gpu_tensor_free(v); ds4_gpu_tensor_free(k); ds4_gpu_tensor_free(q);
    ds4_gpu_tensor_free(vp); ds4_gpu_tensor_free(kp); ds4_gpu_tensor_free(qp); ds4_gpu_tensor_free(x2); ds4_gpu_tensor_free(tmp);
    ds4_gpu_tensor_free(x); ds4_gpu_tensor_free(pos); ds4_gpu_tensor_free(patch);
    ds4_gpu_tensor_free(permt); ds4_gpu_tensor_free(invt); ds4_gpu_tensor_free(post);
    return ok;
}

void ds4_gpu_core_vit_window_order(uint32_t grid_h, uint32_t grid_w, uint32_t win, int32_t *perm,
                                   int32_t *inv, int32_t *pos_wh, uint32_t *seg_end, uint32_t *n_seg) {
    uint32_t n = 0, segs = 0;
    const uint32_t nwin_h = (grid_h + win - 1u) / win, nwin_w = (grid_w + win - 1u) / win;
    for (uint32_t wy = 0; wy < nwin_h; wy++) {
        for (uint32_t wx = 0; wx < nwin_w; wx++) {
            uint32_t count = 0;
            for (uint32_t hh = 0; hh < win; hh++) {
                for (uint32_t ww = 0; ww < win; ww++) {
                    const uint32_t gy = wy * win + hh, gx = wx * win + ww;
                    if (gy < grid_h && gx < grid_w) { perm[n++] = (int32_t)(gy * grid_w + gx); count++; }
                }
            }
            if (count) seg_end[segs++] = n;
        }
    }
    for (uint32_t i = 0; i < n; i++) {
        const uint32_t orig = (uint32_t)perm[i];
        pos_wh[2u * i] = (int32_t)(orig % grid_w) + 1;
        pos_wh[2u * i + 1u] = (int32_t)(orig / grid_w) + 1;
        inv[orig] = (int32_t)i;
    }
    *n_seg = segs;
}

void ds4_gpu_core_vit_pos_embed(const float *table, uint32_t side, uint32_t n_embd,
                                uint32_t grid_h, uint32_t grid_w, float *out) {
    for (uint32_t gy = 0; gy < grid_h; gy++) {
        const double hy = ((double)gy + 0.5) * ((double)side / (double)grid_h) - 0.5;
        const int32_t h0 = (int32_t)floor(hy), h1 = h0 + 1;
        const double dh = hy - (double)h0;
        for (uint32_t gx = 0; gx < grid_w; gx++) {
            const double wx = ((double)gx + 0.5) * ((double)side / (double)grid_w) - 0.5;
            const int32_t w0 = (int32_t)floor(wx), w1 = w0 + 1;
            const double dw = wx - (double)w0;
            const int32_t hs[2] = { h0, h1 }, ws[2] = { w0, w1 };
            const double wh[2] = { 1.0 - dh, dh }, wwt[2] = { 1.0 - dw, dw };
            float *dst = out + ((size_t)gy * grid_w + gx) * n_embd;
            for (uint32_t c = 0; c < n_embd; c++) dst[c] = 0.0f;
            for (int a = 0; a < 2; a++) {
                for (int b = 0; b < 2; b++) {
                    const int32_t hh = hs[a], ww = ws[b];
                    if (hh < 0 || hh >= (int32_t)side || ww < 0 || ww >= (int32_t)side) continue;
                    const float weight = (float)(wh[a] * wwt[b]);
                    const float *src = table + ((size_t)hh * side + ww) * n_embd;
                    for (uint32_t c = 0; c < n_embd; c++) dst[c] += weight * src[c];
                }
            }
        }
    }
}

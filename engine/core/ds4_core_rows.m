static id<MTLComputePipelineState> core_rows_pipeline(const char *name) {
    id<MTLComputePipelineState> p = ds4_gpu_get_pipeline(name);
    if (!p) fprintf(stderr, "ds4: row kernel '%s' is absent from the compiled Metal sources\n", name);
    return p;
}

int ds4_gpu_core_argmax_tensor(ds4_gpu_tensor *out_idx, ds4_gpu_tensor *scratch,
                               const ds4_gpu_tensor *logits, uint32_t n_vocab) {
    if (!n_vocab || n_vocab > INT32_MAX) return 0;
    const uint32_t chunks = (n_vocab + 4095u) / 4096u;
    struct { uint32_t n, finish; } args = {n_vocab, 0};
    ds4_core_bind b[3];
    if (!ds4_core_bind_tensor(&b[0], logits, (uint64_t)n_vocab * sizeof(float), "argmax logits") ||
        !ds4_core_bind_tensor(&b[1], scratch, (uint64_t)chunks * 8u, "argmax partials") ||
        !ds4_core_bind_tensor(&b[2], out_idx, sizeof(int32_t), "argmax index")) return 0;
    if (!ds4_core_dispatch_pipe(core_rows_pipeline("kernel_core_argmax"), "core argmax", &args, sizeof(args), b, 3,
                       MTLSizeMake(chunks, 1, 1), MTLSizeMake(256, 1, 1))) return 0;
    args.n = chunks;
    args.finish = 1;
    return ds4_core_dispatch_pipe(core_rows_pipeline("kernel_core_argmax"), "core argmax", &args, sizeof(args), b, 3,
                          MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
}

int ds4_gpu_core_argmax_prob_gated_tensor(ds4_gpu_tensor *out_idx, ds4_gpu_tensor *out_prob, ds4_gpu_tensor *scratch,
                                          const ds4_gpu_tensor *logits, uint32_t n_vocab,
                                          const ds4_gpu_tensor *stop_flag) {
    if (!n_vocab || n_vocab > INT32_MAX) return 0;
    const uint32_t chunks = (n_vocab + 4095u) / 4096u;
    struct { uint32_t n, finish; } args = {n_vocab, 0};
    ds4_core_bind b[5];
    if (!ds4_core_bind_tensor(&b[0], logits, (uint64_t)n_vocab * sizeof(float), "argmax prob logits") ||
        !ds4_core_bind_tensor(&b[1], scratch, (uint64_t)chunks * 16u, "argmax prob partials") ||
        !ds4_core_bind_tensor(&b[2], out_idx, sizeof(int32_t), "argmax prob index") ||
        !ds4_core_bind_tensor(&b[3], out_prob, sizeof(float), "argmax prob value")) return 0;
    uint32_t nbind = 4u;
    const char *kname = "kernel_core_argmax_prob";
    if (stop_flag) {
        if (!ds4_core_bind_tensor(&b[4], stop_flag, sizeof(uint32_t), "argmax prob stop")) return 0;
        nbind = 5u;
        kname = "kernel_core_argmax_prob_gated";
    }
    if (!ds4_core_dispatch_pipe(core_rows_pipeline(kname), "core argmax prob", &args, sizeof(args),
                                b, nbind, MTLSizeMake(chunks, 1, 1), MTLSizeMake(256, 1, 1))) return 0;
    args.n = chunks;
    args.finish = 1;
    return ds4_core_dispatch_pipe(core_rows_pipeline(kname), "core argmax prob", &args, sizeof(args),
                                  b, nbind, MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
}

int ds4_gpu_core_argmax_prob_tensor(ds4_gpu_tensor *out_idx, ds4_gpu_tensor *out_prob, ds4_gpu_tensor *scratch,
                                    const ds4_gpu_tensor *logits, uint32_t n_vocab) {
    return ds4_gpu_core_argmax_prob_gated_tensor(out_idx, out_prob, scratch, logits, n_vocab, NULL);
}

int ds4_gpu_core_argmax_rows_tensor(ds4_gpu_tensor *out_idx, const ds4_gpu_tensor *logits,
                                    uint32_t n_vocab, uint32_t n_rows) {
    if (!n_vocab || n_vocab > INT32_MAX || !n_rows) return 0;
    struct { uint32_t n, rows; } args = {n_vocab, n_rows};
    ds4_core_bind b[2];
    if (!ds4_core_bind_tensor(&b[0], logits, (uint64_t)n_rows * n_vocab * sizeof(float), "argmax rows logits") ||
        !ds4_core_bind_tensor(&b[1], out_idx, (uint64_t)n_rows * sizeof(int32_t), "argmax rows index")) return 0;
    return ds4_core_dispatch_pipe(core_rows_pipeline("kernel_core_argmax_rows"), "core argmax rows", &args, sizeof(args),
                                  b, 2, MTLSizeMake(n_rows, 1, 1), MTLSizeMake(1024, 1, 1));
}

int ds4_gpu_core_concat_rows_tensor(
        ds4_gpu_tensor *dst, const ds4_gpu_tensor *a, const ds4_gpu_tensor *b,
        uint32_t n_rows, uint32_t a_cols, uint32_t b_cols) {
    struct { uint32_t n_rows, a_cols, b_cols, pad; } args = { n_rows, a_cols, b_cols, 0 };
    ds4_core_bind bind[3];
    const uint64_t total = (uint64_t)n_rows * (a_cols + b_cols);
    if (n_rows == 0 || a_cols == 0 || b_cols == 0 || total > UINT32_MAX ||
        !ds4_core_bind_tensor(&bind[0], a, (uint64_t)n_rows * a_cols * sizeof(float), "concat a") ||
        !ds4_core_bind_tensor(&bind[1], b, (uint64_t)n_rows * b_cols * sizeof(float), "concat b") ||
        !ds4_core_bind_tensor(&bind[2], dst, total * sizeof(float), "concat dst")) {
        return 0;
    }
    return ds4_core_dispatch_pipe(core_rows_pipeline("kernel_core_concat_rows"), "core concat rows", &args, sizeof(args), bind, 3,
                          MTLSizeMake((total + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
}

int ds4_gpu_history_after_rows_tensor(ds4_gpu_tensor *dst, const ds4_gpu_tensor *src,
                                      const ds4_gpu_tensor *rows, uint64_t hist_rows,
                                      uint64_t width, uint32_t n) {
    if (!dst || !src || !rows || hist_rows == 0u || width == 0u || n == 0u || dst == src || dst == rows) return 0;
    const uint64_t row = width * sizeof(float);
    const uint64_t from_rows = n < hist_rows ? n : hist_rows, from_old = hist_rows - from_rows;
    return (from_old == 0u || ds4_gpu_tensor_copy(dst, 0, src, (hist_rows - from_old) * row, from_old * row) != 0) &&
           ds4_gpu_tensor_copy(dst, from_old * row, rows, ((uint64_t)n - from_rows) * row, from_rows * row) != 0;
}

int ds4_gpu_core_index_map_tensor(ds4_gpu_tensor *idx, const ds4_gpu_tensor *map, uint32_t n_map) {
    struct { uint32_t n_map, pad; } args = { n_map, 0 };
    ds4_core_bind b[2];
    if (n_map == 0 ||
        !ds4_core_bind_tensor(&b[0], idx, sizeof(int32_t), "index map index") ||
        !ds4_core_bind_tensor(&b[1], map, (uint64_t)n_map * sizeof(int32_t), "index map")) {
        return 0;
    }
    return ds4_core_dispatch_pipe(core_rows_pipeline("kernel_core_index_map"), "core index map", &args, sizeof(args), b,
                                  2, MTLSizeMake(1, 1, 1), MTLSizeMake(1, 1, 1));
}

int ds4_gpu_core_fill_causal_keys_tensor(
        ds4_gpu_tensor *const *keys,
        uint32_t               n_keys,
        ds4_gpu_tensor        *ac_sel,
        uint32_t               at,
        uint32_t               n) {
    if (!keys || n_keys == 0 || n_keys > 3u || at == 0 || n == 0) return 0;
    const uint64_t kw = (uint64_t)at + (uint64_t)n;
    const uint64_t total = (uint64_t)n * kw;
    if (kw > UINT32_MAX || total > UINT32_MAX) return 0;
    const uint64_t key_bytes = total * sizeof(uint32_t);
    ds4_core_bind b[4];
    for (uint32_t i = 0; i < 3u; i++) {
        ds4_gpu_tensor *kt = i < n_keys ? keys[i] : keys[0];
        if (!ds4_core_bind_tensor(&b[i], kt, key_bytes, "causal keys")) return 0;
    }
    if (ac_sel) {
        if (!ds4_core_bind_tensor(&b[3], ac_sel, (uint64_t)at * sizeof(uint32_t), "causal ac_sel")) return 0;
    } else {
        b[3] = b[0];
    }
    struct { uint32_t at, n, n_keys, has_ac; } args = { at, n, n_keys, ac_sel != NULL ? 1u : 0u };
    return ds4_core_dispatch_pipe(core_rows_pipeline("kernel_core_fill_causal_keys"), "core fill causal keys",
                                  &args, sizeof(args), b, 4,
                                  MTLSizeMake((NSUInteger)((total + 255u) / 256u), 1, 1),
                                  MTLSizeMake(256, 1, 1));
}

int ds4_gpu_core_conf_update_tensor(ds4_gpu_tensor *state, const ds4_gpu_tensor *prob, float tau, float keep_tau) {
    struct { float tau; float keep_tau; } args = { tau, keep_tau };
    ds4_core_bind b[2];
    if (!ds4_core_bind_tensor(&b[0], prob, sizeof(float), "conf update prob") ||
        !ds4_core_bind_tensor(&b[1], state, 16u, "conf update state")) {
        return 0;
    }
    return ds4_core_dispatch_pipe(core_rows_pipeline("kernel_core_conf_update"), "core conf update", &args, sizeof(args),
                                  b, 2, MTLSizeMake(1, 1, 1), MTLSizeMake(1, 1, 1));
}

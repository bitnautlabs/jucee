kernel void kernel_glm53_embedding_bf16(
        constant core_bf16_matmul_args &args,
        device const ushort             *weights,
        device const int                *tokens,
        device float                    *out,
        uint2 gid [[thread_position_in_grid]]) {
    const uint d = gid.x;
    const uint row = gid.y;
    if (d >= args.in_dim || row >= args.n_rows) return;
    const int token = tokens[row];
    out[(ulong)row * args.in_dim + d] =
        token >= 0 && (uint)token < args.out_dim
            ? core_bf16_to_f32(weights[(ulong)(uint)token * args.in_dim + d])
            : 0.0f;
}

kernel void kernel_glm53_cvt_f32_bf16_pad(
        device const float  *src,
        device ushort       *dst,
        constant uint       &count,
        constant uint       &count_padded,
        uint gid [[thread_position_in_grid]]) {
    if (gid >= count_padded) return;
    if (gid >= count) { dst[gid] = 0; return; }
    const uint u = as_type<uint>(src[gid]);
    dst[gid] = (ushort)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

kernel void kernel_glm53_cols_compact(
        device const float *src,
        device       float *dst,
        constant uint      &src_cols,
        constant uint      &dst_cols,
        constant uint      &n,
        uint gid [[thread_position_in_grid]]) {
    if (gid < n) dst[gid] = src[(gid / dst_cols) * src_cols + gid % dst_cols];
}

kernel void kernel_glm53_cvt_f32_bf16(
        device const float  *src,
        device ushort       *dst,
        constant uint       &count,
        uint gid [[thread_position_in_grid]],
        uint tit [[threads_per_grid]]) {
    for (uint i = gid; i < count; i += tit) {
        const uint u = as_type<uint>(src[i]);
        dst[i] = (ushort)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
    }
}

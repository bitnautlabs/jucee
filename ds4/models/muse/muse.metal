struct ds4_metal_args_muse_softcap {
    uint32_t n;
    float scale;
    float cap;
};

kernel void kernel_muse_logit_softcap(
        constant ds4_metal_args_muse_softcap &args,
        device float *x,
        uint gid [[thread_position_in_grid]]) {
    if (gid >= args.n) return;
    x[gid] = args.cap * tanh(x[gid] * args.scale / args.cap);
}

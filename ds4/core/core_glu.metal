struct ds4_metal_args_glu {
    int32_t  ne00;
    uint64_t nb01;
    int32_t  ne10;
    uint64_t nb11;
    int32_t  ne0;
    uint64_t nb1;
    int32_t  i00;
    int32_t  i10;
    float    alpha;
    float    limit;
};

template <bool RB>
kernel void kernel_swiglu_flat_f32_impl(
        constant ds4_metal_args_glu & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint i [[thread_position_in_grid]]) {
    if (i >= (uint)args.ne0) return;

    device const float * src0_f32 = (device const float *) src0 + args.i00;
    device const float * src1_f32 = (device const float *) src1 + args.i10;
    device       float * dst_f32  = (device       float *) dst;

    dst_f32[i] = ds4_store_value<RB>(core_swiglu_flat_value(src0_f32[i], src1_f32[i], args.limit, args.alpha));
}

typedef decltype(kernel_swiglu_flat_f32_impl<false>) kernel_swiglu_flat_f32_t;

template [[host_name("kernel_swiglu_flat_f32")]] kernel kernel_swiglu_flat_f32_t kernel_swiglu_flat_f32_impl<false>;
template [[host_name("kernel_swiglu_flat_f32_rbf16")]] kernel kernel_swiglu_flat_f32_t kernel_swiglu_flat_f32_impl<true>;

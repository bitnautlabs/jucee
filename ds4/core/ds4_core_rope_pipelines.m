static id<MTLComputePipelineState> g_rope_tail_batch_pipeline;
static id<MTLComputePipelineState> g_rope_tail_inplace_pair_pipeline;
static id<MTLComputePipelineState> g_rope_tail_inplace_pair_shared4_pipeline;
static id<MTLComputePipelineState> g_rope_tail_inplace_pair_affine_pipeline;
static id<MTLComputePipelineState> g_core_head_rms_norm_rope_tail_pipeline;

static int ds4_core_rope_init(id<MTLLibrary> library) {
    NSError *error = nil;
    id<MTLFunction> fn = nil;
    fn = [library newFunctionWithName:@"kernel_core_rope_tail_f32"];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_core_rope_tail_f32 function not found\n");
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_rope_tail_batch_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_rope_tail_batch_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_core_rope_tail_f32 pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    error = nil;
    fn = [library newFunctionWithName:@"kernel_core_rope_tail_f32_inplace_pair"];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_core_rope_tail_f32_inplace_pair function not found\n");
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_rope_tail_inplace_pair_pipeline =
        [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_rope_tail_inplace_pair_pipeline) {
        fprintf(stderr,
                "ds4: Metal kernel_core_rope_tail_f32_inplace_pair pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    error = nil;
    fn = [library newFunctionWithName:@"kernel_core_rope_tail_f32_inplace_pair_shared4"];
    if (!fn) {
        fprintf(stderr,
                "ds4: optional Metal shared-head RoPE kernel unavailable; using per-head path\n");
    } else {
        g_rope_tail_inplace_pair_shared4_pipeline =
            [g_device newComputePipelineStateWithFunction:fn error:&error];
        if (!g_rope_tail_inplace_pair_shared4_pipeline) {
            fprintf(stderr,
                    "ds4: optional Metal shared-head RoPE pipeline unavailable; using per-head path: %s\n",
                    [[error localizedDescription] UTF8String]);
        }
    }

    error = nil;
    fn = [library newFunctionWithName:@"kernel_core_rope_tail_f32_inplace_pair_affine"];
    if (fn) {
        g_rope_tail_inplace_pair_affine_pipeline =
            [g_device newComputePipelineStateWithFunction:fn error:&error];
        if (!g_rope_tail_inplace_pair_affine_pipeline) {
            fprintf(stderr,
                    "ds4: optional Metal affine-position RoPE pair pipeline unavailable: %s\n",
                    [[error localizedDescription] UTF8String]);
        }
    } else {
        fprintf(stderr,
                "ds4: optional Metal affine-position RoPE pair kernel unavailable\n");
    }
    fn = [library newFunctionWithName:@"kernel_core_head_rms_norm_rope_tail_f32"];
    if (!fn) {
        fprintf(stderr,
                "ds4: Metal kernel_core_head_rms_norm_rope_tail_f32 function not found\n");
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    error = nil;
    g_core_head_rms_norm_rope_tail_pipeline =
        [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_core_head_rms_norm_rope_tail_pipeline) {
        fprintf(stderr,
                "ds4: Metal kernel_core_head_rms_norm_rope_tail_f32 pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_use_core_head_rms_norm_rope_tail_pipeline =
        ds4_gpu_device_is_pre_m5_apple_silicon() &&
        getenv("DS4_METAL_DISABLE_PRE_M5_HEAD_RMS_ROPE_PIPELINE_STATIC") == NULL;

    (void)error; (void)fn;
    return 1;
}

static void ds4_core_rope_cleanup(void) {
    g_rope_tail_batch_pipeline = nil;
    g_rope_tail_inplace_pair_pipeline = nil;
    g_rope_tail_inplace_pair_shared4_pipeline = nil;
    g_rope_tail_inplace_pair_affine_pipeline = nil;
    g_core_head_rms_norm_rope_tail_pipeline = nil;
}

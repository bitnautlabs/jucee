static id<MTLComputePipelineState> g_rms_norm_pipeline;
static id<MTLComputePipelineState> g_rms_norm_plain_pipeline;
static id<MTLComputePipelineState> g_add_rms_norm_pipeline;
static id<MTLComputePipelineState> g_core_qkv_rms_norm_pipeline;
static id<MTLComputePipelineState> g_rms_norm_scale_pipeline;
static ds4_gpu_tensor *g_core_norm_residual_inv;

static int ds4_core_norm_init(id<MTLLibrary> library) {
    NSError *error = nil;
    id<MTLFunction> fn = nil;
    fn = [library newFunctionWithName:@"kernel_rms_norm_mul_f32_4"];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_rms_norm_mul_f32_4 function not found\n");
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_rms_norm_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_rms_norm_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_rms_norm_mul_f32_4 pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    fn = [library newFunctionWithName:@"kernel_rms_norm_f32_4"];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_rms_norm_f32_4 function not found\n");
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_rms_norm_plain_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_rms_norm_plain_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_rms_norm_f32_4 pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    fn = [library newFunctionWithName:@"kernel_add_rms_norm_mul_f32_4"];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_add_rms_norm_mul_f32_4 function not found\n");
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_add_rms_norm_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_add_rms_norm_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_add_rms_norm_mul_f32_4 pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    fn = [library newFunctionWithName:@"kernel_core_qkv_rms_norm_f32_4"];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_core_qkv_rms_norm_f32_4 function not found\n");
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_core_qkv_rms_norm_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_core_qkv_rms_norm_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_core_qkv_rms_norm_f32_4 pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_rms_norm_scale_pipeline =
        ds4_gpu_get_pipeline("kernel_rms_norm_scale_f32_4");
    (void)error; (void)fn;
    return 1;
}

static void ds4_core_norm_cleanup(void) {
    ds4_gpu_tensor_free(g_core_norm_residual_inv);
    g_core_norm_residual_inv = NULL;
    g_rms_norm_pipeline = nil;
    g_rms_norm_plain_pipeline = nil;
    g_add_rms_norm_pipeline = nil;
    g_core_qkv_rms_norm_pipeline = nil;
    g_rms_norm_scale_pipeline = nil;
}

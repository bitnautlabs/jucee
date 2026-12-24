static id<MTLComputePipelineState> g_hc_split_sinkhorn_pipeline;
static id<MTLComputePipelineState> g_hc_split_weighted_sum_pipeline;
static id<MTLComputePipelineState> g_hc_split_weighted_sum_norm_pipeline;
static id<MTLComputePipelineState> g_hc_weighted_sum_pipeline;
static id<MTLComputePipelineState> g_hc_expand_pipeline;
static id<MTLComputePipelineState> g_core_hc_expand4_pipeline;
static id<MTLComputePipelineState> g_output_hc_weights4_pipeline;

static int ds4_core_hc_pipelines_init(id<MTLLibrary> library) {
    NSError *error = nil;
    id<MTLFunction> fn = nil;
    fn = [library newFunctionWithName:@"kernel_core_hc_split_sinkhorn"];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_core_hc_split_sinkhorn function not found\n");
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_hc_split_sinkhorn_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_hc_split_sinkhorn_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_core_hc_split_sinkhorn pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    fn = [library newFunctionWithName:@"kernel_core_hc_split_weighted_sum"];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_core_hc_split_weighted_sum function not found\n");
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_hc_split_weighted_sum_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_hc_split_weighted_sum_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_core_hc_split_weighted_sum pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    fn = [library newFunctionWithName:@"kernel_core_hc_split_weighted_sum_norm4"];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_core_hc_split_weighted_sum_norm4 function not found\n");
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_hc_split_weighted_sum_norm_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_hc_split_weighted_sum_norm_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_core_hc_split_weighted_sum_norm4 pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    fn = [library newFunctionWithName:@"kernel_core_hc_weighted_sum"];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_core_hc_weighted_sum function not found\n");
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_hc_weighted_sum_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_hc_weighted_sum_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_core_hc_weighted_sum pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    fn = [library newFunctionWithName:@"kernel_core_hc_expand"];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_core_hc_expand function not found\n");
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_hc_expand_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_hc_expand_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_core_hc_expand pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    g_core_hc_expand4_pipeline =
        ds4_gpu_get_pipeline("kernel_core_hc_expand4");
    if (!g_core_hc_expand4_pipeline) {
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    error = nil;
    fn = [library newFunctionWithName:@"kernel_core_output_hc_weights4"];
    if (fn) {
        g_output_hc_weights4_pipeline =
            [g_device newComputePipelineStateWithFunction:fn error:&error];
        if (!g_output_hc_weights4_pipeline) {
            fprintf(stderr,
                    "ds4: optional Metal output HC weights4 pipeline unavailable: %s\n",
                    [[error localizedDescription] UTF8String]);
        }
    } else {
        fprintf(stderr,
                "ds4: optional Metal output HC weights4 kernel unavailable\n");
    }

    (void)error; (void)fn; (void)library;
    return 1;
}

static void ds4_core_hc_pipelines_cleanup(void) {
    g_hc_split_sinkhorn_pipeline = nil;
    g_hc_split_weighted_sum_pipeline = nil;
    g_hc_split_weighted_sum_norm_pipeline = nil;
    g_hc_weighted_sum_pipeline = nil;
    g_hc_expand_pipeline = nil;
    g_core_hc_expand4_pipeline = nil;
    g_output_hc_weights4_pipeline = nil;
}

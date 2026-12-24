static id<MTLComputePipelineState> g_dsv4_fp8_kv_quantize_pipeline;
static id<MTLComputePipelineState> g_dsv4_kv_fp8_store_pipeline;
static id<MTLComputePipelineState> g_dsv4_kv_rope_fp8_store_pipeline;
static id<MTLComputePipelineState> g_dsv4_ratio4_shift_pipeline;
static id<MTLComputePipelineState> g_dsv4_compressor_pack_ratio4_pipeline;
static id<MTLComputePipelineState> g_dsv4_compressor_pack_ratio4_decode_ggml_pipeline;
static id<MTLComputePipelineState> g_dsv4_compressor_exact_softmax_product_pipeline;
static id<MTLComputePipelineState> g_dsv4_compressor_exact_pool_ratio4_pipeline;
static id<MTLComputePipelineState> g_dsv4_softmax_pool_ratio4_direct_pipeline;
static id<MTLComputePipelineState> g_dsv4_softmax_pool_pipeline;
static id<MTLComputePipelineState> g_dsv4_indexer_weighted_sum_pipeline;
static id<MTLComputePipelineState> g_dsv4_indexer_score_one_direct_pipeline;
static id<MTLComputePipelineState> g_dsv4_compressor_store_one_pipeline;

static int ds4_metal_dsv4_pipelines_init(id<MTLLibrary> library) {
    NSError *error = nil;
    id<MTLFunction> fn = nil;
    fn = [library newFunctionWithName:@"kernel_dsv4_fp8_kv_quantize_f32"];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_dsv4_fp8_kv_quantize_f32 function not found\n");
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_dsv4_fp8_kv_quantize_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_dsv4_fp8_kv_quantize_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_dsv4_fp8_kv_quantize_f32 pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    fn = [library newFunctionWithName:@"kernel_dsv4_kv_fp8_store_f32"];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_dsv4_kv_fp8_store_f32 function not found\n");
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_dsv4_kv_fp8_store_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_dsv4_kv_fp8_store_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_dsv4_kv_fp8_store_f32 pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    fn = [library newFunctionWithName:@"kernel_dsv4_kv_rope_fp8_store_f32"];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_dsv4_kv_rope_fp8_store_f32 function not found\n");
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    error = nil;
    g_dsv4_kv_rope_fp8_store_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_dsv4_kv_rope_fp8_store_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_dsv4_kv_rope_fp8_store_f32 pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    fn = [library newFunctionWithName:@"kernel_dsv4_ratio4_shift_f32"];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_dsv4_ratio4_shift_f32 function not found\n");
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_dsv4_ratio4_shift_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_dsv4_ratio4_shift_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_dsv4_ratio4_shift_f32 pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    error = nil;
    fn = [library newFunctionWithName:@"kernel_dsv4_softmax_pool"];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_dsv4_softmax_pool function not found\n");
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_dsv4_softmax_pool_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_dsv4_softmax_pool_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_dsv4_softmax_pool pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    fn = [library newFunctionWithName:@"kernel_dsv4_indexer_weighted_sum"];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_dsv4_indexer_weighted_sum function not found\n");
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_dsv4_indexer_weighted_sum_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_dsv4_indexer_weighted_sum_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_dsv4_indexer_weighted_sum pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    g_dsv4_indexer_score_one_direct_pipeline =
        ds4_gpu_get_pipeline("kernel_dsv4_indexer_score_one_direct");

    g_dsv4_compressor_store_one_pipeline =
        ds4_gpu_get_pipeline("kernel_dsv4_compressor_store_one");

    g_dsv4_compressor_pack_ratio4_pipeline =
        ds4_gpu_get_pipeline("kernel_dsv4_compressor_pack_ratio4");

    g_dsv4_compressor_pack_ratio4_decode_ggml_pipeline =
        ds4_gpu_get_pipeline(
            "kernel_dsv4_compressor_pack_ratio4_decode_ggml");

    g_dsv4_compressor_exact_softmax_product_pipeline =
        ds4_gpu_get_pipeline(
            "kernel_dsv4_compressor_exact_softmax_product_ratio4");

    g_dsv4_compressor_exact_pool_ratio4_pipeline =
        ds4_gpu_get_pipeline(
            "kernel_dsv4_compressor_exact_pool_ratio4_decode_ggml");

    g_dsv4_softmax_pool_ratio4_direct_pipeline =
        ds4_gpu_get_pipeline("kernel_dsv4_softmax_pool_ratio4_direct");
    if (!g_dsv4_indexer_score_one_direct_pipeline ||
        !g_dsv4_compressor_store_one_pipeline) {
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    (void)error; (void)fn; (void)library;
    return 1;
}

static void ds4_metal_dsv4_pipelines_cleanup(void) {
    g_dsv4_fp8_kv_quantize_pipeline = nil;
    g_dsv4_kv_fp8_store_pipeline = nil;
    g_dsv4_kv_rope_fp8_store_pipeline = nil;
    g_dsv4_ratio4_shift_pipeline = nil;
    g_dsv4_compressor_pack_ratio4_pipeline = nil;
    g_dsv4_compressor_pack_ratio4_decode_ggml_pipeline = nil;
    g_dsv4_compressor_exact_softmax_product_pipeline = nil;
    g_dsv4_compressor_exact_pool_ratio4_pipeline = nil;
    g_dsv4_softmax_pool_ratio4_direct_pipeline = nil;
    g_dsv4_softmax_pool_pipeline = nil;
    g_dsv4_indexer_weighted_sum_pipeline = nil;
    g_dsv4_indexer_score_one_direct_pipeline = nil;
    g_dsv4_compressor_store_one_pipeline = nil;
}

static id<MTLComputePipelineState> g_moe_sum6_pipeline;
static id<MTLComputePipelineState> g_core_router_sigmoid_select_pipeline;
static id<MTLComputePipelineState> g_moe_sum8_pipeline;
static id<MTLComputePipelineState> g_bin_div_row_pipeline;
static id<MTLComputePipelineState> g_moe_mul_mv_id_iq2_xxs_pipeline;
static id<MTLComputePipelineState> g_moe_mul_mv_id_iq2_xxs_pair_pipeline;
static id<MTLComputePipelineState> g_moe_mul_mv_id_iq2_xxs_pair_swiglu_pipeline;
static id<MTLComputePipelineState> g_moe_mul_mv_id_iq2_xxs_pair_swiglu_pack2_pipeline;
static id<MTLComputePipelineState> g_moe_mul_mv_id_q2_k_pipeline;
static id<MTLComputePipelineState> g_moe_mul_mv_id_q2_k_sum6_pipeline;
static id<MTLComputePipelineState> g_moe_mul_mv_id_q2_k_pair_swiglu_pipeline;
static id<MTLComputePipelineState> g_moe_mul_mv_id_iq2_xxs_sum6_pipeline;
static id<MTLComputePipelineState> g_moe_mul_mv_id_q4_k_pipeline;
static id<MTLComputePipelineState> g_moe_mul_mv_id_q4_k_pair_pipeline;
static id<MTLComputePipelineState> g_moe_mul_mv_id_q4_k_pair_swiglu_pipeline;
static id<MTLComputePipelineState> g_moe_mul_mv_id_q4_k_sum6_pipeline;
static id<MTLComputePipelineState> g_moe_mul_mv_group_q4_k_pair_swiglu_pipeline;
static id<MTLComputePipelineState> g_moe_mul_mv_group_q4_k_sum6_pipeline;
static id<MTLComputePipelineState> g_moe_mul_mv_group6_q4_k_pair_swiglu_pipeline;
static id<MTLComputePipelineState> g_moe_mul_mv_group6_q4_k_sum6_pipeline;
static id<MTLComputePipelineState> g_moe_mul_mv_group8_q4_k_pair_swiglu_pipeline;
static id<MTLComputePipelineState> g_moe_mul_mv_group8_q4_k_sum6_pipeline;
static id<MTLComputePipelineState> g_moe_mul_mv_group24_q4_k_id_pipeline;
static id<MTLComputePipelineState> g_moe_mul_mv_group24_q4_k_sum6_pipeline;
static id<MTLComputePipelineState> g_moe_mul_mv_slots6_iq2_xxs_pair_swiglu_pipeline;
static id<MTLComputePipelineState> g_moe_mul_mv_slots6_q2_k_sum6_pipeline;
static id<MTLComputePipelineState> g_moe_mul_mv_slots6_q4_k_pair_swiglu_pipeline;
static id<MTLComputePipelineState> g_moe_mul_mv_slots6_q4_k_sum6_pipeline;
static id<MTLComputePipelineState> g_moe_mul_mv_id_mxfp4_pipeline;
static id<MTLComputePipelineState> g_moe_mul_mv_id_mxfp4_pair_swiglu_pipeline;
static id<MTLComputePipelineState> g_moe_mul_mv_id_mxfp4_sum6_pipeline;
static id<MTLComputePipelineState> g_moe_mul_mv_id_mxfp4_pair_swiglu_pipeline_nsg1;
static id<MTLComputePipelineState> g_moe_mul_mv_id_mxfp4_sum6_pipeline_nsg1;
static id<MTLComputePipelineState> g_moe_mul_mv_id_mxfp4_pair_swiglu_pipeline_nsg1_tg_multiple;
static id<MTLComputePipelineState> g_moe_mul_mv_id_mxfp4_sum6_pipeline_nsg1_tg_multiple;
static id<MTLComputePipelineState> g_moe_mul_mv_id_mxfp4_pair_swiglu_fixed_route_pipeline_nsg1;
static id<MTLComputePipelineState> g_moe_mul_mv_id_mxfp4_sum6_fixed_route_pipeline_nsg1;
static id<MTLComputePipelineState> g_moe_mul_mv_id_mxfp4_sum6_fixed_route_full_rows_pipeline_nsg1;
static id<MTLComputePipelineState> g_moe_mul_mv_id_mxfp4_pair_swiglu_fixed_route_static_pipeline_nsg1;
static id<MTLComputePipelineState> g_moe_mul_mv_id_mxfp4_sum6_fixed_route_full_rows_static_pipeline_nsg1;
static id<MTLComputePipelineState> g_moe_mul_mv_id_mxfp4_pair_swiglu_tp_static_pipeline_nsg1;
static id<MTLComputePipelineState> g_moe_mul_mv_id_mxfp4_sum6_tp_full_rows_static_pipeline_nsg1;
static id<MTLComputePipelineState> g_moe_mul_mv_slots6_mxfp4_pair_swiglu_pipeline;
static id<MTLComputePipelineState> g_moe_mul_mv_slots6_mxfp4_sum6_pipeline;
static id<MTLComputePipelineState> g_moe_mul_mv_addr_iq2_xxs_pair_swiglu_pipeline;
static id<MTLComputePipelineState> g_moe_mul_mv_addr_iq2_xxs_pipeline;
static id<MTLComputePipelineState> g_moe_mul_mv_addr_q2_k_sum6_pipeline;
static id<MTLComputePipelineState> g_moe_mul_mv_addr_iq2_xxs_pair_swiglu_masked_pipeline;
static id<MTLComputePipelineState> g_moe_mul_mv_addr_q2_k_sum6_masked_pipeline;
static id<MTLComputePipelineState> g_moe_stream_expert_cache_validate_pipeline;
static id<MTLComputePipelineState> g_moe_q4_gather_slots6_pipeline;
static id<MTLComputePipelineState> g_moe_mul_mv_table_q4_k_pair_swiglu_pipeline;
static id<MTLComputePipelineState> g_moe_mul_mv_table_q4_k_sum6_pipeline;
static id<MTLComputePipelineState> g_moe_mul_mv_addr_q4_k_pair_swiglu_pipeline;
static id<MTLComputePipelineState> g_moe_mul_mv_addr_q4_k_sum6_pipeline;
static id<MTLArgumentEncoder> g_moe_table_q4_pair_gate_encoder;
static id<MTLArgumentEncoder> g_moe_table_q4_sum_down_encoder;
static id<MTLComputePipelineState> g_core_softplus_sqrt_pipeline;
static id<MTLComputePipelineState> g_core_router_finalize_one_pipeline;
static id<MTLComputePipelineState> g_core_router_finalize_one_simd_pipeline;
static id<MTLComputePipelineState> g_core_router_finalize_weights_one_simd_pipeline;
static id<MTLComputePipelineState> g_core_router_transform_finalize_weights_one_simd_pipeline;
static id<MTLComputePipelineState> g_core_router_select_visual_batch_pipeline;
static id<MTLComputePipelineState> g_core_router_weights_one_pipeline;
static id<MTLComputePipelineState> g_core_router_weights_batch_pipeline;

static int ds4_core_moe_pipelines_init(id<MTLLibrary> library) {
    NSError *error = nil;
    id<MTLFunction> fn = nil;
    fn = [library newFunctionWithName:@"kernel_core_moe_sum6_f32"];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_core_moe_sum6_f32 function not found\n");
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    g_moe_sum6_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_moe_sum6_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_core_moe_sum6_f32 pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    fn = [library newFunctionWithName:@"kernel_core_moe_sum8_f32"];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_core_moe_sum8_f32 function not found\n");
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    g_moe_sum8_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_moe_sum8_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_core_moe_sum8_f32 pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    MTLFunctionConstantValues *bin_div_row_constants = [[MTLFunctionConstantValues alloc] init];
    int16_t bin_div_op = 3;
    int16_t bin_div_f = 1;
    bool bin_div_rb = false;
    bool bin_div_cb = true;
    [bin_div_row_constants setConstantValue:&bin_div_op type:MTLDataTypeShort atIndex:1300];
    [bin_div_row_constants setConstantValue:&bin_div_f  type:MTLDataTypeShort atIndex:1301];
    [bin_div_row_constants setConstantValue:&bin_div_rb type:MTLDataTypeBool  atIndex:1302];
    [bin_div_row_constants setConstantValue:&bin_div_cb type:MTLDataTypeBool  atIndex:1303];

    error = nil;
    fn = [library newFunctionWithName:@"kernel_bin_fuse_f32_f32_f32"
                       constantValues:bin_div_row_constants
                                error:&error];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_bin_fuse_f32_f32_f32 div-row function not found: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    g_bin_div_row_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_bin_div_row_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_bin_fuse_f32_f32_f32 div-row pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    MTLFunctionConstantValues *moe_mv_id_constants = [[MTLFunctionConstantValues alloc] init];
    int16_t moe_mv_id_nsg = 2;
    [moe_mv_id_constants setConstantValue:&moe_mv_id_nsg type:MTLDataTypeShort atIndex:600];

    error = nil;
    fn = [library newFunctionWithName:@"kernel_mul_mv_id_iq2_xxs_f32"
                       constantValues:moe_mv_id_constants
                                error:&error];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_mul_mv_id_iq2_xxs_f32 function not found: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_moe_mul_mv_id_iq2_xxs_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_moe_mul_mv_id_iq2_xxs_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_mul_mv_id_iq2_xxs_f32 pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    error = nil;
    fn = [library newFunctionWithName:@"kernel_mul_mv_id_iq2_xxs_pair_f32"
                       constantValues:moe_mv_id_constants
                                error:&error];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_mul_mv_id_iq2_xxs_pair_f32 function not found: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_moe_mul_mv_id_iq2_xxs_pair_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_moe_mul_mv_id_iq2_xxs_pair_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_mul_mv_id_iq2_xxs_pair_f32 pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    error = nil;
    fn = [library newFunctionWithName:@"kernel_mul_mv_id_iq2_xxs_pair_swiglu_f32"
                       constantValues:moe_mv_id_constants
                                error:&error];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_mul_mv_id_iq2_xxs_pair_swiglu_f32 function not found: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_moe_mul_mv_id_iq2_xxs_pair_swiglu_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_moe_mul_mv_id_iq2_xxs_pair_swiglu_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_mul_mv_id_iq2_xxs_pair_swiglu_f32 pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    error = nil;
    fn = [library newFunctionWithName:@"kernel_mul_mv_id_iq2_xxs_pair_swiglu_pack2_overlap_f32"
                       constantValues:moe_mv_id_constants
                                error:&error];
    if (fn) {
        g_moe_mul_mv_id_iq2_xxs_pair_swiglu_pack2_pipeline =
            [g_device newComputePipelineStateWithFunction:fn error:&error];
    }
    if (!g_moe_mul_mv_id_iq2_xxs_pair_swiglu_pack2_pipeline) {
        fprintf(stderr,
                "ds4: optional Metal IQ2 pair pack2 pipeline unavailable: %s\n",
                error ? [[error localizedDescription] UTF8String] :
                        "function not found");
    }

    error = nil;
    fn = [library newFunctionWithName:@"kernel_mul_mv_id_q2_K_f32"
                       constantValues:moe_mv_id_constants
                                error:&error];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_mul_mv_id_q2_K_f32 function not found: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_moe_mul_mv_id_q2_k_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_moe_mul_mv_id_q2_k_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_mul_mv_id_q2_K_f32 pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    error = nil;
    fn = [library newFunctionWithName:@"kernel_mul_mv_id_q2_K_sum6_f32"
                       constantValues:moe_mv_id_constants
                                error:&error];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_mul_mv_id_q2_K_sum6_f32 function not found: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_moe_mul_mv_id_q2_k_sum6_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_moe_mul_mv_id_q2_k_sum6_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_mul_mv_id_q2_K_sum6_f32 pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    error = nil;
    fn = [library newFunctionWithName:@"kernel_mul_mv_id_q2_K_pair_swiglu_f32"
                       constantValues:moe_mv_id_constants
                                error:&error];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_mul_mv_id_q2_K_pair_swiglu_f32 function not found: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_moe_mul_mv_id_q2_k_pair_swiglu_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_moe_mul_mv_id_q2_k_pair_swiglu_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_mul_mv_id_q2_K_pair_swiglu_f32 pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    error = nil;
    fn = [library newFunctionWithName:@"kernel_mul_mv_id_iq2_xxs_sum6_f32"
                       constantValues:moe_mv_id_constants
                                error:&error];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_mul_mv_id_iq2_xxs_sum6_f32 function not found: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_moe_mul_mv_id_iq2_xxs_sum6_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_moe_mul_mv_id_iq2_xxs_sum6_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_mul_mv_id_iq2_xxs_sum6_f32 pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    error = nil;
    fn = [library newFunctionWithName:@"kernel_mul_mv_slots6_iq2_xxs_pair_swiglu_f32"
                       constantValues:moe_mv_id_constants
                                error:&error];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_mul_mv_slots6_iq2_xxs_pair_swiglu_f32 function not found: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_moe_mul_mv_slots6_iq2_xxs_pair_swiglu_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_moe_mul_mv_slots6_iq2_xxs_pair_swiglu_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_mul_mv_slots6_iq2_xxs_pair_swiglu_f32 pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    error = nil;
    fn = [library newFunctionWithName:@"kernel_mul_mv_slots6_q2_K_sum6_f32"
                       constantValues:moe_mv_id_constants
                                error:&error];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_mul_mv_slots6_q2_K_sum6_f32 function not found: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_moe_mul_mv_slots6_q2_k_sum6_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_moe_mul_mv_slots6_q2_k_sum6_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_mul_mv_slots6_q2_K_sum6_f32 pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    error = nil;
    fn = [library newFunctionWithName:@"kernel_mul_mv_addr_iq2_xxs_pair_swiglu_f32"
                       constantValues:moe_mv_id_constants
                                error:&error];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_mul_mv_addr_iq2_xxs_pair_swiglu_f32 function not found: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_moe_mul_mv_addr_iq2_xxs_pair_swiglu_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_moe_mul_mv_addr_iq2_xxs_pair_swiglu_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_mul_mv_addr_iq2_xxs_pair_swiglu_f32 pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    error = nil;
    fn = [library newFunctionWithName:@"kernel_mul_mv_addr_iq2_xxs_f32"
                       constantValues:moe_mv_id_constants
                                error:&error];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_mul_mv_addr_iq2_xxs_f32 function not found: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_moe_mul_mv_addr_iq2_xxs_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_moe_mul_mv_addr_iq2_xxs_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_mul_mv_addr_iq2_xxs_f32 pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    error = nil;
    fn = [library newFunctionWithName:@"kernel_mul_mv_addr_q2_K_sum6_f32"
                       constantValues:moe_mv_id_constants
                                error:&error];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_mul_mv_addr_q2_K_sum6_f32 function not found: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_moe_mul_mv_addr_q2_k_sum6_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_moe_mul_mv_addr_q2_k_sum6_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_mul_mv_addr_q2_K_sum6_f32 pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    error = nil;
    fn = [library newFunctionWithName:@"kernel_mul_mv_addr_iq2_xxs_pair_swiglu_masked_f32"
                       constantValues:moe_mv_id_constants
                                error:&error];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_mul_mv_addr_iq2_xxs_pair_swiglu_masked_f32 function not found: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_moe_mul_mv_addr_iq2_xxs_pair_swiglu_masked_pipeline =
        [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_moe_mul_mv_addr_iq2_xxs_pair_swiglu_masked_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_mul_mv_addr_iq2_xxs_pair_swiglu_masked_f32 pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    error = nil;
    fn = [library newFunctionWithName:@"kernel_mul_mv_addr_q2_K_sum6_masked_f32"
                       constantValues:moe_mv_id_constants
                                error:&error];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_mul_mv_addr_q2_K_sum6_masked_f32 function not found: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_moe_mul_mv_addr_q2_k_sum6_masked_pipeline =
        [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_moe_mul_mv_addr_q2_k_sum6_masked_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_mul_mv_addr_q2_K_sum6_masked_f32 pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    error = nil;
    fn = [library newFunctionWithName:@"kernel_stream_expert_cache_validate"];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_stream_expert_cache_validate function not found\n");
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_moe_stream_expert_cache_validate_pipeline =
        [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_moe_stream_expert_cache_validate_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_stream_expert_cache_validate pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    error = nil;
    fn = [library newFunctionWithName:@"kernel_mul_mv_id_q4_K_f32"
                       constantValues:moe_mv_id_constants
                                error:&error];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_mul_mv_id_q4_K_f32 function not found: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_moe_mul_mv_id_q4_k_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_moe_mul_mv_id_q4_k_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_mul_mv_id_q4_K_f32 pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    error = nil;
    fn = [library newFunctionWithName:@"kernel_mul_mv_id_q4_K_pair_f32"
                       constantValues:moe_mv_id_constants
                                error:&error];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_mul_mv_id_q4_K_pair_f32 function not found: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_moe_mul_mv_id_q4_k_pair_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_moe_mul_mv_id_q4_k_pair_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_mul_mv_id_q4_K_pair_f32 pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    error = nil;
    fn = [library newFunctionWithName:@"kernel_mul_mv_id_q4_K_pair_swiglu_f32"
                       constantValues:moe_mv_id_constants
                                error:&error];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_mul_mv_id_q4_K_pair_swiglu_f32 function not found: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_moe_mul_mv_id_q4_k_pair_swiglu_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_moe_mul_mv_id_q4_k_pair_swiglu_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_mul_mv_id_q4_K_pair_swiglu_f32 pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    error = nil;
    fn = [library newFunctionWithName:@"kernel_mul_mv_id_q4_K_sum6_f32"
                       constantValues:moe_mv_id_constants
                                error:&error];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_mul_mv_id_q4_K_sum6_f32 function not found: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_moe_mul_mv_id_q4_k_sum6_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_moe_mul_mv_id_q4_k_sum6_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_mul_mv_id_q4_K_sum6_f32 pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    error = nil;
    fn = [library newFunctionWithName:@"kernel_mul_mv_group_q4_K_pair_swiglu_f32"
                       constantValues:moe_mv_id_constants
                                error:&error];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_mul_mv_group_q4_K_pair_swiglu_f32 function not found: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_moe_mul_mv_group_q4_k_pair_swiglu_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_moe_mul_mv_group_q4_k_pair_swiglu_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_mul_mv_group_q4_K_pair_swiglu_f32 pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    error = nil;
    fn = [library newFunctionWithName:@"kernel_mul_mv_group_q4_K_sum6_f32"
                       constantValues:moe_mv_id_constants
                                error:&error];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_mul_mv_group_q4_K_sum6_f32 function not found: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_moe_mul_mv_group_q4_k_sum6_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_moe_mul_mv_group_q4_k_sum6_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_mul_mv_group_q4_K_sum6_f32 pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    error = nil;
    fn = [library newFunctionWithName:@"kernel_mul_mv_group6_q4_K_pair_swiglu_f32"
                       constantValues:moe_mv_id_constants
                                error:&error];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_mul_mv_group6_q4_K_pair_swiglu_f32 function not found: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_moe_mul_mv_group6_q4_k_pair_swiglu_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_moe_mul_mv_group6_q4_k_pair_swiglu_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_mul_mv_group6_q4_K_pair_swiglu_f32 pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    error = nil;
    fn = [library newFunctionWithName:@"kernel_mul_mv_group6_q4_K_sum6_f32"
                       constantValues:moe_mv_id_constants
                                error:&error];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_mul_mv_group6_q4_K_sum6_f32 function not found: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_moe_mul_mv_group6_q4_k_sum6_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_moe_mul_mv_group6_q4_k_sum6_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_mul_mv_group6_q4_K_sum6_f32 pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    error = nil;
    fn = [library newFunctionWithName:@"kernel_mul_mv_group8_q4_K_pair_swiglu_f32"
                       constantValues:moe_mv_id_constants
                                error:&error];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_mul_mv_group8_q4_K_pair_swiglu_f32 function not found: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_moe_mul_mv_group8_q4_k_pair_swiglu_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_moe_mul_mv_group8_q4_k_pair_swiglu_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_mul_mv_group8_q4_K_pair_swiglu_f32 pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    error = nil;
    fn = [library newFunctionWithName:@"kernel_mul_mv_group8_q4_K_sum6_f32"
                       constantValues:moe_mv_id_constants
                                error:&error];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_mul_mv_group8_q4_K_sum6_f32 function not found: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_moe_mul_mv_group8_q4_k_sum6_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_moe_mul_mv_group8_q4_k_sum6_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_mul_mv_group8_q4_K_sum6_f32 pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    error = nil;
    fn = [library newFunctionWithName:@"kernel_mul_mv_group24_q4_K_id_f32"
                       constantValues:moe_mv_id_constants
                                error:&error];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_mul_mv_group24_q4_K_id_f32 function not found: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_moe_mul_mv_group24_q4_k_id_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_moe_mul_mv_group24_q4_k_id_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_mul_mv_group24_q4_K_id_f32 pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    error = nil;
    fn = [library newFunctionWithName:@"kernel_mul_mv_group24_q4_K_sum6_f32"
                       constantValues:moe_mv_id_constants
                                error:&error];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_mul_mv_group24_q4_K_sum6_f32 function not found: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_moe_mul_mv_group24_q4_k_sum6_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_moe_mul_mv_group24_q4_k_sum6_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_mul_mv_group24_q4_K_sum6_f32 pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    error = nil;
    fn = [library newFunctionWithName:@"kernel_mul_mv_slots6_q4_K_pair_swiglu_f32"
                       constantValues:moe_mv_id_constants
                                error:&error];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_mul_mv_slots6_q4_K_pair_swiglu_f32 function not found: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_moe_mul_mv_slots6_q4_k_pair_swiglu_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_moe_mul_mv_slots6_q4_k_pair_swiglu_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_mul_mv_slots6_q4_K_pair_swiglu_f32 pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    error = nil;
    fn = [library newFunctionWithName:@"kernel_mul_mv_slots6_q4_K_sum6_f32"
                       constantValues:moe_mv_id_constants
                                error:&error];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_mul_mv_slots6_q4_K_sum6_f32 function not found: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_moe_mul_mv_slots6_q4_k_sum6_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_moe_mul_mv_slots6_q4_k_sum6_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_mul_mv_slots6_q4_K_sum6_f32 pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    g_moe_mul_mv_id_mxfp4_pipeline =
        ds4_gpu_get_mul_mv_pipeline("kernel_mul_mv_id_mxfp4_f32", 2);

    g_moe_mul_mv_id_mxfp4_pair_swiglu_pipeline =
        ds4_gpu_get_mul_mv_pipeline("kernel_mul_mv_id_mxfp4_pair_swiglu_f32", 2);

    g_moe_mul_mv_id_mxfp4_sum6_pipeline =
        ds4_gpu_get_mul_mv_pipeline("kernel_mul_mv_id_mxfp4_sum6_f32", 2);

    g_moe_mul_mv_id_mxfp4_pair_swiglu_pipeline_nsg1 =
        ds4_gpu_get_mul_mv_pipeline("kernel_mul_mv_id_mxfp4_pair_swiglu_f32", 1);

    g_moe_mul_mv_id_mxfp4_sum6_pipeline_nsg1 =
        ds4_gpu_get_mul_mv_pipeline("kernel_mul_mv_id_mxfp4_sum6_f32", 1);

    g_moe_mul_mv_id_mxfp4_pair_swiglu_pipeline_nsg1_tg_multiple =
        ds4_gpu_new_mul_mv_tg_multiple_pipeline(
            "kernel_mul_mv_id_mxfp4_pair_swiglu_f32", 1);

    g_moe_mul_mv_id_mxfp4_sum6_pipeline_nsg1_tg_multiple =
        ds4_gpu_new_mul_mv_tg_multiple_pipeline(
            "kernel_mul_mv_id_mxfp4_sum6_f32", 1);

    g_moe_mul_mv_id_mxfp4_pair_swiglu_fixed_route_pipeline_nsg1 =
        ds4_gpu_new_mul_mv_tg_multiple_pipeline(
            "kernel_mul_mv_id_mxfp4_pair_swiglu_fixed_route_f32", 1);

    g_moe_mul_mv_id_mxfp4_sum6_fixed_route_pipeline_nsg1 =
        ds4_gpu_new_mul_mv_tg_multiple_pipeline(
            "kernel_mul_mv_id_mxfp4_sum6_fixed_route_f32", 1);

    g_moe_mul_mv_id_mxfp4_sum6_fixed_route_full_rows_pipeline_nsg1 =
        ds4_gpu_new_mul_mv_tg_multiple_pipeline(
            "kernel_mul_mv_id_mxfp4_sum6_fixed_route_full_rows_f32", 1);

    g_moe_mul_mv_id_mxfp4_pair_swiglu_fixed_route_static_pipeline_nsg1 =
        ds4_gpu_new_mul_mv_tg_multiple_pipeline(
            "kernel_mul_mv_id_mxfp4_pair_swiglu_fixed_route_static_f32", 1);

    g_moe_mul_mv_id_mxfp4_sum6_fixed_route_full_rows_static_pipeline_nsg1 =
        ds4_gpu_new_mul_mv_tg_multiple_pipeline(
            "kernel_mul_mv_id_mxfp4_sum6_fixed_route_full_rows_static_f32", 1);

    g_moe_mul_mv_id_mxfp4_pair_swiglu_tp_static_pipeline_nsg1 =
        ds4_gpu_new_mul_mv_tg_multiple_pipeline(
            "kernel_mul_mv_id_mxfp4_pair_swiglu_tp_static_f32", 1);

    g_moe_mul_mv_id_mxfp4_sum6_tp_full_rows_static_pipeline_nsg1 =
        ds4_gpu_new_mul_mv_tg_multiple_pipeline(
            "kernel_mul_mv_id_mxfp4_sum6_tp_full_rows_static_f32", 1);

    g_moe_mul_mv_slots6_mxfp4_pair_swiglu_pipeline =
        ds4_gpu_get_mul_mv_pipeline("kernel_mul_mv_slots6_mxfp4_pair_swiglu_f32", 2);

    g_moe_mul_mv_slots6_mxfp4_sum6_pipeline =
        ds4_gpu_get_mul_mv_pipeline("kernel_mul_mv_slots6_mxfp4_sum6_f32", 2);

    error = nil;
    fn = [library newFunctionWithName:@"kernel_q4_gather_slots6"];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_q4_gather_slots6 function not found\n");
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_moe_q4_gather_slots6_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_moe_q4_gather_slots6_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_q4_gather_slots6 pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    error = nil;
    fn = [library newFunctionWithName:@"kernel_mul_mv_table_q4_K_pair_swiglu_f32"
                       constantValues:moe_mv_id_constants
                                error:&error];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_mul_mv_table_q4_K_pair_swiglu_f32 function not found: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_moe_table_q4_pair_gate_encoder = [fn newArgumentEncoderWithBufferIndex:2];
    g_moe_table_q4_pair_up_encoder = [fn newArgumentEncoderWithBufferIndex:3];
    if (!g_moe_table_q4_pair_gate_encoder || !g_moe_table_q4_pair_up_encoder) {
        fprintf(stderr, "ds4: Metal Q4 expert-table pair argument encoder creation failed\n");
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_moe_mul_mv_table_q4_k_pair_swiglu_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_moe_mul_mv_table_q4_k_pair_swiglu_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_mul_mv_table_q4_K_pair_swiglu_f32 pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    error = nil;
    fn = [library newFunctionWithName:@"kernel_mul_mv_table_q4_K_sum6_f32"
                       constantValues:moe_mv_id_constants
                                error:&error];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_mul_mv_table_q4_K_sum6_f32 function not found: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_moe_table_q4_sum_down_encoder = [fn newArgumentEncoderWithBufferIndex:1];
    if (!g_moe_table_q4_sum_down_encoder) {
        fprintf(stderr, "ds4: Metal Q4 expert-table down argument encoder creation failed\n");
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_moe_mul_mv_table_q4_k_sum6_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_moe_mul_mv_table_q4_k_sum6_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_mul_mv_table_q4_K_sum6_f32 pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    error = nil;
    fn = [library newFunctionWithName:@"kernel_mul_mv_addr_q4_K_pair_swiglu_f32"
                       constantValues:moe_mv_id_constants
                                error:&error];
    if (fn) {
        g_moe_mul_mv_addr_q4_k_pair_swiglu_pipeline =
            [g_device newComputePipelineStateWithFunction:fn error:&error];
        if (!g_moe_mul_mv_addr_q4_k_pair_swiglu_pipeline) {
            fprintf(stderr, "ds4: Metal kernel_mul_mv_addr_q4_K_pair_swiglu_f32 pipeline unavailable: %s\n",
                    [[error localizedDescription] UTF8String]);
        }
    } else {
        fprintf(stderr, "ds4: Metal kernel_mul_mv_addr_q4_K_pair_swiglu_f32 function unavailable: %s\n",
                [[error localizedDescription] UTF8String]);
    }

    error = nil;
    fn = [library newFunctionWithName:@"kernel_mul_mv_addr_q4_K_sum6_f32"
                       constantValues:moe_mv_id_constants
                                error:&error];
    if (fn) {
        g_moe_mul_mv_addr_q4_k_sum6_pipeline =
            [g_device newComputePipelineStateWithFunction:fn error:&error];
        if (!g_moe_mul_mv_addr_q4_k_sum6_pipeline) {
            fprintf(stderr, "ds4: Metal kernel_mul_mv_addr_q4_K_sum6_f32 pipeline unavailable: %s\n",
                    [[error localizedDescription] UTF8String]);
        }
    } else {
        fprintf(stderr, "ds4: Metal kernel_mul_mv_addr_q4_K_sum6_f32 function unavailable: %s\n",
                [[error localizedDescription] UTF8String]);
    }

    g_core_softplus_sqrt_pipeline =
        ds4_gpu_get_pipeline("kernel_core_softplus_sqrt_f32_4");

    g_core_router_finalize_one_pipeline =
        ds4_gpu_get_pipeline("kernel_core_router_finalize_one");

    g_core_router_finalize_one_simd_pipeline =
        ds4_gpu_get_pipeline("kernel_core_router_finalize_one_simd");

    g_core_router_finalize_weights_one_simd_pipeline =
        ds4_gpu_get_pipeline("kernel_core_router_finalize_weights_one_simd");

    g_core_router_transform_finalize_weights_one_simd_pipeline =
        ds4_gpu_get_pipeline(
            "kernel_core_router_transform_finalize_weights_one_simd");

    g_core_router_select_visual_batch_pipeline =
        ds4_gpu_get_pipeline("kernel_core_router_select_visual_batch");

    g_core_router_weights_one_pipeline =
        ds4_gpu_get_pipeline("kernel_core_router_weights_one");

    g_core_router_weights_batch_pipeline =
        ds4_gpu_get_pipeline("kernel_core_router_weights_batch");
    g_core_router_sigmoid_select_pipeline =
        ds4_gpu_get_pipeline("kernel_core_router_sigmoid_select");
    if (!g_moe_mul_mv_id_mxfp4_pair_swiglu_pipeline_nsg1 ||
        !g_moe_mul_mv_id_mxfp4_sum6_pipeline_nsg1 ||
        !g_moe_mul_mv_id_mxfp4_pair_swiglu_pipeline_nsg1_tg_multiple ||
        !g_moe_mul_mv_id_mxfp4_sum6_pipeline_nsg1_tg_multiple ||
        !g_moe_mul_mv_id_mxfp4_pair_swiglu_fixed_route_pipeline_nsg1 ||
        !g_moe_mul_mv_id_mxfp4_sum6_fixed_route_pipeline_nsg1 ||
        !g_moe_mul_mv_id_mxfp4_sum6_fixed_route_full_rows_pipeline_nsg1 ||
        !g_moe_mul_mv_id_mxfp4_pair_swiglu_fixed_route_static_pipeline_nsg1 ||
        !g_moe_mul_mv_id_mxfp4_sum6_fixed_route_full_rows_static_pipeline_nsg1 ||
        !g_moe_mul_mv_id_mxfp4_pair_swiglu_tp_static_pipeline_nsg1 ||
        !g_moe_mul_mv_id_mxfp4_sum6_tp_full_rows_static_pipeline_nsg1 ||
        !g_moe_mul_mv_id_mxfp4_pipeline ||
        !g_moe_mul_mv_id_mxfp4_pair_swiglu_pipeline ||
        !g_moe_mul_mv_id_mxfp4_sum6_pipeline ||
        !g_moe_mul_mv_slots6_mxfp4_pair_swiglu_pipeline ||
        !g_moe_mul_mv_slots6_mxfp4_sum6_pipeline ||
        !g_core_softplus_sqrt_pipeline ||
        !g_core_router_finalize_one_pipeline ||
        !g_core_router_select_visual_batch_pipeline ||
        !g_core_router_weights_one_pipeline ||
        !g_core_router_sigmoid_select_pipeline) {
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    (void)error; (void)fn; (void)library;
    return 1;
}

static void ds4_core_moe_pipelines_cleanup(void) {
    g_moe_sum6_pipeline = nil;
    g_core_router_sigmoid_select_pipeline = nil;
    g_moe_sum8_pipeline = nil;
    g_bin_div_row_pipeline = nil;
    g_moe_mul_mv_id_iq2_xxs_pipeline = nil;
    g_moe_mul_mv_id_iq2_xxs_pair_pipeline = nil;
    g_moe_mul_mv_id_iq2_xxs_pair_swiglu_pipeline = nil;
    g_moe_mul_mv_id_iq2_xxs_pair_swiglu_pack2_pipeline = nil;
    g_moe_mul_mv_id_q2_k_pipeline = nil;
    g_moe_mul_mv_id_q2_k_sum6_pipeline = nil;
    g_moe_mul_mv_id_q2_k_pair_swiglu_pipeline = nil;
    g_moe_mul_mv_id_iq2_xxs_sum6_pipeline = nil;
    g_moe_mul_mv_id_q4_k_pipeline = nil;
    g_moe_mul_mv_id_q4_k_pair_pipeline = nil;
    g_moe_mul_mv_id_q4_k_pair_swiglu_pipeline = nil;
    g_moe_mul_mv_id_q4_k_sum6_pipeline = nil;
    g_moe_mul_mv_group_q4_k_pair_swiglu_pipeline = nil;
    g_moe_mul_mv_group_q4_k_sum6_pipeline = nil;
    g_moe_mul_mv_group6_q4_k_pair_swiglu_pipeline = nil;
    g_moe_mul_mv_group6_q4_k_sum6_pipeline = nil;
    g_moe_mul_mv_group8_q4_k_pair_swiglu_pipeline = nil;
    g_moe_mul_mv_group8_q4_k_sum6_pipeline = nil;
    g_moe_mul_mv_group24_q4_k_id_pipeline = nil;
    g_moe_mul_mv_group24_q4_k_sum6_pipeline = nil;
    g_moe_mul_mv_slots6_iq2_xxs_pair_swiglu_pipeline = nil;
    g_moe_mul_mv_slots6_q2_k_sum6_pipeline = nil;
    g_moe_mul_mv_slots6_q4_k_pair_swiglu_pipeline = nil;
    g_moe_mul_mv_slots6_q4_k_sum6_pipeline = nil;
    g_moe_mul_mv_id_mxfp4_pipeline = nil;
    g_moe_mul_mv_id_mxfp4_pair_swiglu_pipeline = nil;
    g_moe_mul_mv_id_mxfp4_sum6_pipeline = nil;
    g_moe_mul_mv_id_mxfp4_pair_swiglu_pipeline_nsg1 = nil;
    g_moe_mul_mv_id_mxfp4_sum6_pipeline_nsg1 = nil;
    g_moe_mul_mv_id_mxfp4_pair_swiglu_pipeline_nsg1_tg_multiple = nil;
    g_moe_mul_mv_id_mxfp4_sum6_pipeline_nsg1_tg_multiple = nil;
    g_moe_mul_mv_id_mxfp4_pair_swiglu_fixed_route_pipeline_nsg1 = nil;
    g_moe_mul_mv_id_mxfp4_sum6_fixed_route_pipeline_nsg1 = nil;
    g_moe_mul_mv_id_mxfp4_sum6_fixed_route_full_rows_pipeline_nsg1 = nil;
    g_moe_mul_mv_id_mxfp4_pair_swiglu_fixed_route_static_pipeline_nsg1 = nil;
    g_moe_mul_mv_id_mxfp4_sum6_fixed_route_full_rows_static_pipeline_nsg1 = nil;
    g_moe_mul_mv_id_mxfp4_pair_swiglu_tp_static_pipeline_nsg1 = nil;
    g_moe_mul_mv_id_mxfp4_sum6_tp_full_rows_static_pipeline_nsg1 = nil;
    g_moe_mul_mv_slots6_mxfp4_pair_swiglu_pipeline = nil;
    g_moe_mul_mv_slots6_mxfp4_sum6_pipeline = nil;
    g_moe_mul_mv_addr_iq2_xxs_pair_swiglu_pipeline = nil;
    g_moe_mul_mv_addr_iq2_xxs_pipeline = nil;
    g_moe_mul_mv_addr_q2_k_sum6_pipeline = nil;
    g_moe_mul_mv_addr_iq2_xxs_pair_swiglu_masked_pipeline = nil;
    g_moe_mul_mv_addr_q2_k_sum6_masked_pipeline = nil;
    g_moe_stream_expert_cache_validate_pipeline = nil;
    g_moe_q4_gather_slots6_pipeline = nil;
    g_moe_mul_mv_table_q4_k_pair_swiglu_pipeline = nil;
    g_moe_mul_mv_table_q4_k_sum6_pipeline = nil;
    g_moe_mul_mv_addr_q4_k_pair_swiglu_pipeline = nil;
    g_moe_mul_mv_addr_q4_k_sum6_pipeline = nil;
    g_moe_table_q4_pair_gate_encoder = nil;
    g_moe_table_q4_sum_down_encoder = nil;
    g_core_softplus_sqrt_pipeline = nil;
    g_core_router_finalize_one_pipeline = nil;
    g_core_router_finalize_one_simd_pipeline = nil;
    g_core_router_finalize_weights_one_simd_pipeline = nil;
    g_core_router_transform_finalize_weights_one_simd_pipeline = nil;
    g_core_router_select_visual_batch_pipeline = nil;
    g_core_router_weights_one_pipeline = nil;
    g_core_router_weights_batch_pipeline = nil;
}

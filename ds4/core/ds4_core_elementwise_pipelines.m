static id<MTLComputePipelineState> g_set_rows_f32_i32_pipeline;
static id<MTLComputePipelineState> g_get_rows_i32_pipeline;
static id<MTLComputePipelineState> g_get_rows_q8_0_pipeline;
static id<MTLComputePipelineState> g_get_rows_q4_0_pipeline;
static id<MTLComputePipelineState> g_get_rows_q4_K_pipeline;
static id<MTLComputePipelineState> g_repeat_f32_pipeline;
static id<MTLComputePipelineState> g_concat_pipeline;
static id<MTLComputePipelineState> g_cpy_f32_f32_pipeline;
static id<MTLComputePipelineState> g_cpy_f32_f16_pipeline;
static id<MTLComputePipelineState> g_cpy_f32_bf16_pipeline;
static id<MTLComputePipelineState> g_cpy_bf16_f32_pipeline;
static id<MTLComputePipelineState> g_cpy_f32_bf16_rne_pipeline;
static id<MTLComputePipelineState> g_cpy_contig_f32_f16_pipeline;
static id<MTLComputePipelineState> g_cpy_f16_f32_pipeline;
static id<MTLComputePipelineState> g_cpy_f16_f16_pipeline;
static id<MTLComputePipelineState> g_cpy_contig_f16_f32_pipeline;
static id<MTLComputePipelineState> g_cpy_contig_f16_f16_pipeline;
static id<MTLComputePipelineState> g_flash_kv_stage_f16_pipeline;
static id<MTLComputePipelineState> g_flash_kv_stage_gather_f16_pipeline;
static id<MTLComputePipelineState> g_flash_kv_stage_gather_f16_rows_pipeline;
static id<MTLComputePipelineState> g_add2_pipeline;
static id<MTLComputePipelineState> g_add2_bf16_f32_pipeline;
static id<MTLComputePipelineState> g_add3_pipeline;
static id<MTLComputePipelineState> g_unary_sigmoid_pipeline;
static id<MTLComputePipelineState> g_unary_silu_pipeline;
static id<MTLComputePipelineState> g_unary_softplus_pipeline;
static id<MTLComputePipelineState> g_unary_sqrt_pipeline;
static id<MTLComputePipelineState> g_unary_clamp_pipeline;
static id<MTLComputePipelineState> g_unary_scale_pipeline;
static id<MTLComputePipelineState> g_unary_fill_pipeline;
static id<MTLComputePipelineState> g_unary_fill_f16_pipeline;
static id<MTLComputePipelineState> g_soft_max_f32_pipeline;
static id<MTLComputePipelineState> g_soft_max_f32_4_pipeline;
static id<MTLComputePipelineState> g_argsort_f32_i32_desc_pipeline;
static id<MTLComputePipelineState> g_argsort_merge_f32_i32_desc_pipeline;
static id<MTLComputePipelineState> g_topk_f32_i32_values_pipeline;
static id<MTLComputePipelineState> g_sum_rows_f32_f32_pipeline;
static id<MTLComputePipelineState> g_get_rows_f32_pipeline;
static id<MTLComputePipelineState> g_get_rows_f16_pipeline;
static id<MTLComputePipelineState> g_swiglu_flat_pipeline;
static id<MTLComputePipelineState> g_add_pipeline;
static id<MTLComputePipelineState> g_mul_pipeline;
static id<MTLComputePipelineState> g_bin_mul_scalar_pipeline;

static int ds4_core_elementwise_pipelines_init(id<MTLLibrary> library) {
    NSError *error = nil;
    id<MTLFunction> fn = nil;
    fn = [library newFunctionWithName:@"kernel_get_rows_i32"];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_get_rows_i32 function not found\n");
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    g_get_rows_i32_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_get_rows_i32_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_get_rows_i32 pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    fn = [library newFunctionWithName:@"kernel_get_rows_q8_0_f32"];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_get_rows_q8_0_f32 function not found\n");
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    g_get_rows_q8_0_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_get_rows_q8_0_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_get_rows_q8_0_f32 pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    fn = [library newFunctionWithName:@"kernel_get_rows_q4_0_f32"];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_get_rows_q4_0_f32 function not found\n");
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    g_get_rows_q4_0_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_get_rows_q4_0_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_get_rows_q4_0_f32 pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    fn = [library newFunctionWithName:@"kernel_get_rows_q4_K_f32"];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_get_rows_q4_K_f32 function not found\n");
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    g_get_rows_q4_K_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_get_rows_q4_K_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_get_rows_q4_K_f32 pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    fn = [library newFunctionWithName:@"kernel_repeat_f32"];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_repeat_f32 function not found\n");
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    g_repeat_f32_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_repeat_f32_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_repeat_f32 pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    fn = [library newFunctionWithName:@"kernel_set_rows_f32_i32"];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_set_rows_f32_i32 function not found\n");
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    g_set_rows_f32_i32_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_set_rows_f32_i32_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_set_rows_f32_i32 pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    fn = [library newFunctionWithName:@"kernel_concat"];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_concat function not found\n");
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    g_concat_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_concat_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_concat pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    fn = [library newFunctionWithName:@"kernel_cpy_f32_f32"];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_cpy_f32_f32 function not found\n");
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    g_cpy_f32_f32_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_cpy_f32_f32_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_cpy_f32_f32 pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    fn = [library newFunctionWithName:@"kernel_cpy_f32_f16"];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_cpy_f32_f16 function not found\n");
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    g_cpy_f32_f16_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_cpy_f32_f16_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_cpy_f32_f16 pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    struct { NSString *name; id<MTLComputePipelineState> __strong *out; } bf16_copies[] = {
        { @"kernel_core_f32_high_half", &g_cpy_f32_bf16_pipeline },
        { @"kernel_core_high_half_f32", &g_cpy_bf16_f32_pipeline },
        { @"kernel_core_f32_to_bf16_rne", &g_cpy_f32_bf16_rne_pipeline },
        { @"kernel_add2_bf16_f32", &g_add2_bf16_f32_pipeline },
    };
    for (size_t i = 0; i < sizeof(bf16_copies) / sizeof(bf16_copies[0]); i++) {
        fn = [library newFunctionWithName:bf16_copies[i].name];
        *bf16_copies[i].out = fn ? [g_device newComputePipelineStateWithFunction:fn error:&error] : nil;
        if (!*bf16_copies[i].out) {
            fprintf(stderr, "ds4: Metal %s pipeline failed: %s\n", [bf16_copies[i].name UTF8String],
                    fn ? [[error localizedDescription] UTF8String] : "function not found");
            g_queue = nil;
            g_device = nil;
            return 0;
        }
    }

    fn = [library newFunctionWithName:@"kernel_cpy_contig_f32_f16_4"];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_cpy_contig_f32_f16_4 function not found\n");
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    g_cpy_contig_f32_f16_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_cpy_contig_f32_f16_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_cpy_contig_f32_f16_4 pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    fn = [library newFunctionWithName:@"kernel_cpy_f16_f32"];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_cpy_f16_f32 function not found\n");
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    g_cpy_f16_f32_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_cpy_f16_f32_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_cpy_f16_f32 pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    fn = [library newFunctionWithName:@"kernel_cpy_f16_f16"];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_cpy_f16_f16 function not found\n");
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    g_cpy_f16_f16_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_cpy_f16_f16_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_cpy_f16_f16 pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    fn = [library newFunctionWithName:@"kernel_cpy_contig_f16_f32_4"];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_cpy_contig_f16_f32_4 function not found\n");
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    g_cpy_contig_f16_f32_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_cpy_contig_f16_f32_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_cpy_contig_f16_f32_4 pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    fn = [library newFunctionWithName:@"kernel_cpy_contig_f16_f16_bits_4"];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_cpy_contig_f16_f16_bits_4 function not found\n");
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    g_cpy_contig_f16_f16_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_cpy_contig_f16_f16_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_cpy_contig_f16_f16_bits_4 pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    error = nil;
    fn = [library newFunctionWithName:@"kernel_core_flash_kv_stage_gather_f16"];
    if (fn) {
        g_flash_kv_stage_gather_f16_pipeline =
            [g_device newComputePipelineStateWithFunction:fn error:&error];
        if (!g_flash_kv_stage_gather_f16_pipeline)
            fprintf(stderr, "ds4: optional Metal gathered-rows KV staging pipeline unavailable: %s\n",
                    [[error localizedDescription] UTF8String]);
    }

    error = nil;
    fn = [library newFunctionWithName:@"kernel_core_flash_kv_stage_gather_f16_rows"];
    if (fn) {
        g_flash_kv_stage_gather_f16_rows_pipeline =
            [g_device newComputePipelineStateWithFunction:fn error:&error];
        if (!g_flash_kv_stage_gather_f16_rows_pipeline)
            fprintf(stderr, "ds4: optional Metal gathered-rows KV staging rows pipeline unavailable: %s\n",
                    [[error localizedDescription] UTF8String]);
    }

    error = nil;
    fn = [library newFunctionWithName:@"kernel_core_flash_kv_stage_f16"];
    if (fn) {
        g_flash_kv_stage_f16_pipeline =
            [g_device newComputePipelineStateWithFunction:fn error:&error];
        if (!g_flash_kv_stage_f16_pipeline) {
            fprintf(stderr,
                    "ds4: optional Metal gathered KV staging pipeline unavailable: %s\n",
                    [[error localizedDescription] UTF8String]);
        }
    } else {
        fprintf(stderr,
                "ds4: optional Metal gathered KV staging kernel unavailable\n");
    }

    fn = [library newFunctionWithName:@"kernel_add2_f32"];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_add2_f32 function not found\n");
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    error = nil;
    g_add2_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_add2_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_add2_f32 pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    fn = [library newFunctionWithName:@"kernel_add3_f32"];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_add3_f32 function not found\n");
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    error = nil;
    g_add3_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_add3_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_add3_f32 pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    fn = [library newFunctionWithName:@"kernel_soft_max_f32"];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_soft_max_f32 function not found\n");
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_soft_max_f32_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_soft_max_f32_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_soft_max_f32 pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    fn = [library newFunctionWithName:@"kernel_soft_max_f32_4"];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_soft_max_f32_4 function not found\n");
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_soft_max_f32_4_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_soft_max_f32_4_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_soft_max_f32_4 pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    fn = [library newFunctionWithName:@"kernel_argsort_f32_i32_desc"];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_argsort_f32_i32_desc function not found\n");
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_argsort_f32_i32_desc_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_argsort_f32_i32_desc_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_argsort_f32_i32_desc pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    fn = [library newFunctionWithName:@"kernel_argsort_merge_f32_i32_desc"];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_argsort_merge_f32_i32_desc function not found\n");
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_argsort_merge_f32_i32_desc_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_argsort_merge_f32_i32_desc_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_argsort_merge_f32_i32_desc pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    fn = [library newFunctionWithName:@"kernel_topk_f32_i32_values"];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_topk_f32_i32_values function not found\n");
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_topk_f32_i32_values_pipeline =
        [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_topk_f32_i32_values_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_topk_f32_i32_values pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    MTLFunctionConstantValues *sum_rows_constants = [[MTLFunctionConstantValues alloc] init];
    int16_t sum_rows_op = 10;
    [sum_rows_constants setConstantValue:&sum_rows_op type:MTLDataTypeShort atIndex:1400];

    error = nil;
    fn = [library newFunctionWithName:@"kernel_sum_rows_f32_f32"
                       constantValues:sum_rows_constants
                                error:&error];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_sum_rows_f32_f32 function not found: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_sum_rows_f32_f32_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_sum_rows_f32_f32_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_sum_rows_f32_f32 pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    MTLFunctionConstantValues *unary_sigmoid_constants = [[MTLFunctionConstantValues alloc] init];
    int16_t unary_sigmoid_op = 102;
    bool unary_cnt = false;
    [unary_sigmoid_constants setConstantValue:&unary_sigmoid_op type:MTLDataTypeShort atIndex:1200];
    [unary_sigmoid_constants setConstantValue:&unary_cnt        type:MTLDataTypeBool  atIndex:1201];

    error = nil;
    fn = [library newFunctionWithName:@"kernel_unary_f32_f32_4"
                       constantValues:unary_sigmoid_constants
                                error:&error];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_unary_f32_f32_4 sigmoid function not found: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_unary_sigmoid_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_unary_sigmoid_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_unary_f32_f32_4 sigmoid pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    MTLFunctionConstantValues *unary_silu_constants = [[MTLFunctionConstantValues alloc] init];
    int16_t unary_silu_op = 106;
    [unary_silu_constants setConstantValue:&unary_silu_op type:MTLDataTypeShort atIndex:1200];
    [unary_silu_constants setConstantValue:&unary_cnt     type:MTLDataTypeBool  atIndex:1201];

    error = nil;
    fn = [library newFunctionWithName:@"kernel_unary_f32_f32_4"
                       constantValues:unary_silu_constants
                                error:&error];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_unary_f32_f32_4 silu function not found: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_unary_silu_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_unary_silu_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_unary_f32_f32_4 silu pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    MTLFunctionConstantValues *unary_softplus_constants = [[MTLFunctionConstantValues alloc] init];
    int16_t unary_softplus_op = 115;
    [unary_softplus_constants setConstantValue:&unary_softplus_op type:MTLDataTypeShort atIndex:1200];
    [unary_softplus_constants setConstantValue:&unary_cnt         type:MTLDataTypeBool  atIndex:1201];

    error = nil;
    fn = [library newFunctionWithName:@"kernel_unary_f32_f32_4"
                       constantValues:unary_softplus_constants
                                error:&error];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_unary_f32_f32_4 softplus function not found: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_unary_softplus_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_unary_softplus_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_unary_f32_f32_4 softplus pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    MTLFunctionConstantValues *unary_sqrt_constants = [[MTLFunctionConstantValues alloc] init];
    int16_t unary_sqrt_op = 14;
    [unary_sqrt_constants setConstantValue:&unary_sqrt_op type:MTLDataTypeShort atIndex:1200];
    [unary_sqrt_constants setConstantValue:&unary_cnt     type:MTLDataTypeBool  atIndex:1201];

    error = nil;
    fn = [library newFunctionWithName:@"kernel_unary_f32_f32_4"
                       constantValues:unary_sqrt_constants
                                error:&error];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_unary_f32_f32_4 sqrt function not found: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_unary_sqrt_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_unary_sqrt_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_unary_f32_f32_4 sqrt pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    MTLFunctionConstantValues *unary_clamp_constants = [[MTLFunctionConstantValues alloc] init];
    int16_t unary_clamp_op = 12;
    [unary_clamp_constants setConstantValue:&unary_clamp_op type:MTLDataTypeShort atIndex:1200];
    [unary_clamp_constants setConstantValue:&unary_cnt      type:MTLDataTypeBool  atIndex:1201];

    error = nil;
    fn = [library newFunctionWithName:@"kernel_unary_f32_f32"
                       constantValues:unary_clamp_constants
                                error:&error];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_unary_f32_f32 clamp function not found: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_unary_clamp_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_unary_clamp_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_unary_f32_f32 clamp pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    MTLFunctionConstantValues *unary_scale_constants = [[MTLFunctionConstantValues alloc] init];
    int16_t unary_scale_op = 10;
    [unary_scale_constants setConstantValue:&unary_scale_op type:MTLDataTypeShort atIndex:1200];
    [unary_scale_constants setConstantValue:&unary_cnt      type:MTLDataTypeBool  atIndex:1201];

    error = nil;
    fn = [library newFunctionWithName:@"kernel_unary_f32_f32_4"
                       constantValues:unary_scale_constants
                                error:&error];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_unary_f32_f32_4 scale function not found: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_unary_scale_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_unary_scale_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_unary_f32_f32_4 scale pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    MTLFunctionConstantValues *unary_fill_constants = [[MTLFunctionConstantValues alloc] init];
    int16_t unary_fill_op = 11;
    [unary_fill_constants setConstantValue:&unary_fill_op type:MTLDataTypeShort atIndex:1200];
    [unary_fill_constants setConstantValue:&unary_cnt     type:MTLDataTypeBool  atIndex:1201];

    error = nil;
    fn = [library newFunctionWithName:@"kernel_unary_f32_f32_4"
                       constantValues:unary_fill_constants
                                error:&error];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_unary_f32_f32_4 fill function not found: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_unary_fill_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_unary_fill_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_unary_f32_f32_4 fill pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    error = nil;
    fn = [library newFunctionWithName:@"kernel_unary_f16_f16"
                       constantValues:unary_fill_constants
                                error:&error];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_unary_f16_f16 fill function not found: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_unary_fill_f16_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_unary_fill_f16_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_unary_f16_f16 fill pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    fn = [library newFunctionWithName:@"kernel_get_rows_f32"];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_get_rows_f32 function not found\n");
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    g_get_rows_f32_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_get_rows_f32_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_get_rows_f32 pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    fn = [library newFunctionWithName:@"kernel_get_rows_f16"];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_get_rows_f16 function not found\n");
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    g_get_rows_f16_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_get_rows_f16_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_get_rows_f16 pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    fn = [library newFunctionWithName:@"kernel_swiglu_flat_f32"];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_swiglu_flat_f32 function not found\n");
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    error = nil;
    g_swiglu_flat_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_swiglu_flat_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_swiglu_flat_f32 pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    MTLFunctionConstantValues *bin_constants = [[MTLFunctionConstantValues alloc] init];
    int16_t bin_op = 0;
    int16_t bin_f = 1;
    bool bin_rb = false;
    bool bin_cb = false;
    [bin_constants setConstantValue:&bin_op type:MTLDataTypeShort atIndex:1300];
    [bin_constants setConstantValue:&bin_f  type:MTLDataTypeShort atIndex:1301];
    [bin_constants setConstantValue:&bin_rb type:MTLDataTypeBool  atIndex:1302];
    [bin_constants setConstantValue:&bin_cb type:MTLDataTypeBool  atIndex:1303];

    error = nil;
    fn = [library newFunctionWithName:@"kernel_bin_fuse_f32_f32_f32"
                       constantValues:bin_constants
                                error:&error];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_bin_fuse_f32_f32_f32 function not found: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    g_add_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_add_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_bin_fuse_f32_f32_f32 pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    MTLFunctionConstantValues *bin_mul_constants = [[MTLFunctionConstantValues alloc] init];
    int16_t bin_mul_plain_op = 2;
    int16_t bin_mul_plain_f = 1;
    bool bin_mul_plain_rb = false;
    bool bin_mul_plain_cb = false;
    [bin_mul_constants setConstantValue:&bin_mul_plain_op type:MTLDataTypeShort atIndex:1300];
    [bin_mul_constants setConstantValue:&bin_mul_plain_f  type:MTLDataTypeShort atIndex:1301];
    [bin_mul_constants setConstantValue:&bin_mul_plain_rb type:MTLDataTypeBool  atIndex:1302];
    [bin_mul_constants setConstantValue:&bin_mul_plain_cb type:MTLDataTypeBool  atIndex:1303];

    error = nil;
    fn = [library newFunctionWithName:@"kernel_bin_fuse_f32_f32_f32"
                       constantValues:bin_mul_constants
                                error:&error];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_bin_fuse_f32_f32_f32 mul function not found: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    g_mul_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_mul_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_bin_fuse_f32_f32_f32 mul pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    MTLFunctionConstantValues *bin_mul_scalar_constants = [[MTLFunctionConstantValues alloc] init];
    int16_t bin_mul_op = 2;
    int16_t bin_mul_f = 1;
    bool bin_mul_rb = false;
    bool bin_mul_cb = true;
    [bin_mul_scalar_constants setConstantValue:&bin_mul_op type:MTLDataTypeShort atIndex:1300];
    [bin_mul_scalar_constants setConstantValue:&bin_mul_f  type:MTLDataTypeShort atIndex:1301];
    [bin_mul_scalar_constants setConstantValue:&bin_mul_rb type:MTLDataTypeBool  atIndex:1302];
    [bin_mul_scalar_constants setConstantValue:&bin_mul_cb type:MTLDataTypeBool  atIndex:1303];

    error = nil;
    fn = [library newFunctionWithName:@"kernel_bin_fuse_f32_f32_f32"
                       constantValues:bin_mul_scalar_constants
                                error:&error];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_bin_fuse_f32_f32_f32 mul-scalar function not found: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    g_bin_mul_scalar_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_bin_mul_scalar_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_bin_fuse_f32_f32_f32 mul-scalar pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    (void)error; (void)fn; (void)library;
    return 1;
}

static void ds4_core_elementwise_pipelines_cleanup(void) {
    g_set_rows_f32_i32_pipeline = nil;
    g_get_rows_i32_pipeline = nil;
    g_get_rows_q8_0_pipeline = nil;
    g_get_rows_q4_0_pipeline = nil;
    g_get_rows_q4_K_pipeline = nil;
    g_repeat_f32_pipeline = nil;
    g_concat_pipeline = nil;
    g_cpy_f32_f32_pipeline = nil;
    g_cpy_f32_f16_pipeline = nil;
    g_cpy_f32_bf16_pipeline = nil;
    g_cpy_bf16_f32_pipeline = nil;
    g_cpy_f32_bf16_rne_pipeline = nil;
    g_cpy_contig_f32_f16_pipeline = nil;
    g_cpy_f16_f32_pipeline = nil;
    g_cpy_f16_f16_pipeline = nil;
    g_cpy_contig_f16_f32_pipeline = nil;
    g_cpy_contig_f16_f16_pipeline = nil;
    g_flash_kv_stage_f16_pipeline = nil;
    g_flash_kv_stage_gather_f16_pipeline = nil;
    g_flash_kv_stage_gather_f16_rows_pipeline = nil;
    g_add2_pipeline = nil;
    g_add2_bf16_f32_pipeline = nil;
    g_add3_pipeline = nil;
    g_unary_sigmoid_pipeline = nil;
    g_unary_silu_pipeline = nil;
    g_unary_softplus_pipeline = nil;
    g_unary_sqrt_pipeline = nil;
    g_unary_clamp_pipeline = nil;
    g_unary_scale_pipeline = nil;
    g_unary_fill_pipeline = nil;
    g_unary_fill_f16_pipeline = nil;
    g_soft_max_f32_pipeline = nil;
    g_soft_max_f32_4_pipeline = nil;
    g_argsort_f32_i32_desc_pipeline = nil;
    g_argsort_merge_f32_i32_desc_pipeline = nil;
    g_topk_f32_i32_values_pipeline = nil;
    g_sum_rows_f32_f32_pipeline = nil;
    g_get_rows_f32_pipeline = nil;
    g_get_rows_f16_pipeline = nil;
    g_swiglu_flat_pipeline = nil;
    g_add_pipeline = nil;
    g_mul_pipeline = nil;
    g_bin_mul_scalar_pipeline = nil;
}

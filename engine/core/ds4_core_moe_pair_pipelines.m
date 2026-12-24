static id<MTLComputePipelineState> g_core_moe_q2_k_addr_down_f32_pipeline;
static id<MTLComputePipelineState> g_core_moe_q2_k_addr_pair_swiglu2_f32_pipeline;
static id<MTLComputePipelineState> g_core_moe_q2_k_addr_pair_swiglu2_masked_f32_pipeline;
static id<MTLComputePipelineState> g_core_moe_q2_k_down_f32_pipeline;
static id<MTLComputePipelineState> g_core_moe_q2_k_pair_swiglu_f32_pipeline;
static id<MTLComputePipelineState> g_core_moe_q4_k_addr_down_f32_pipeline;
static id<MTLComputePipelineState> g_core_moe_q4_k_addr_pair_swiglu_f32_pipeline;
static id<MTLComputePipelineState> g_core_moe_q4_k_addr_pair_swiglu_masked_f32_pipeline;
static id<MTLComputePipelineState> g_core_moe_q4_k_down_f32_pipeline;
static id<MTLComputePipelineState> g_core_moe_q4_k_down_simd_tokmajor_f32_pipeline;
static id<MTLComputePipelineState> g_core_moe_q4_k_pair_swiglu2_f32_pipeline;
static id<MTLComputePipelineState> g_core_moe_q4_k_pair_swiglu4_f32_pipeline;
static id<MTLComputePipelineState> g_core_moe_q4_k_pair_swiglu4_pairmajor_f32_pipeline;
static id<MTLComputePipelineState> g_core_moe_q4_k_pair_swiglu_f32_pipeline;
static id<MTLComputePipelineState> g_core_moe_q5_k_down_f32_pipeline;
static id<MTLComputePipelineState> g_core_moe_q5_k_pair_swiglu_f32_pipeline;
static id<MTLComputePipelineState> g_core_moe_q6_k_down_f32_pipeline;
static id<MTLComputePipelineState> g_core_moe_q4_k_down_i64_pipeline;
static id<MTLComputePipelineState> g_core_moe_q6_k_down_i64_pipeline;
static id<MTLComputePipelineState> g_core_moe_q8_0_pair_swiglu_f32_pipeline;
static id<MTLComputePipelineState> g_core_moe_q8_0_down_f32_pipeline;
static id<MTLComputePipelineState> g_core_moe_q8_0_down_i64_pipeline;
static id<MTLComputePipelineState> g_core_moe_q4_k_addr_pair_swiglu4_f32_pipeline;
static id<MTLComputePipelineState> g_core_moe_q8_0_addr_pair_swiglu_f32_pipeline;
static id<MTLComputePipelineState> g_core_moe_q4_k_addr_down_i64_pipeline;
static id<MTLComputePipelineState> g_core_moe_q6_k_addr_down_i64_pipeline;
static id<MTLComputePipelineState> g_core_moe_q8_0_addr_down_i64_pipeline;
static id<MTLComputePipelineState> g_core_moe_q6_k_down_i64_slots_pipeline;
static id<MTLComputePipelineState> g_core_moe_q6_k_addr_down_i64_slots_pipeline;
static id<MTLComputePipelineState> g_core_moe_few_group_pipeline;
static id<MTLComputePipelineState> g_core_moe_q4_k_pair_swiglu1_grouped_f32_pipeline;
static id<MTLComputePipelineState> g_core_moe_q4_k_down_grouped_part_pipeline;
static id<MTLComputePipelineState> g_core_moe_q6_k_down_grouped_part_pipeline;
static id<MTLComputePipelineState> g_core_moe_exact_slot_sum_f32_pipeline;
static id<MTLComputePipelineState> g_core_moe_f32_slot_sum_pipeline;
static id<MTLBuffer> g_moe_few_group_buf;
static NSUInteger g_moe_few_group_bytes;

static int ds4_core_moe_pair_pipelines_init(id<MTLLibrary> library) {
    g_core_moe_q4_k_pair_swiglu_f32_pipeline =
        ds4_gpu_get_pipeline("kernel_core_moe_q4_K_pair_swiglu_f32");

    g_core_moe_q4_k_pair_swiglu2_f32_pipeline =
        ds4_gpu_get_pipeline("kernel_core_moe_q4_K_pair_swiglu2_f32");

    g_core_moe_q4_k_pair_swiglu4_f32_pipeline =
        ds4_gpu_get_pipeline("kernel_core_moe_q4_K_pair_swiglu4_f32");

    g_core_moe_q4_k_pair_swiglu4_pairmajor_f32_pipeline =
        ds4_gpu_get_pipeline("kernel_core_moe_q4_K_pair_swiglu4_pairmajor_f32");

    g_core_moe_q4_k_down_simd_tokmajor_f32_pipeline =
        ds4_gpu_get_pipeline("kernel_core_moe_q4_K_down_simd_tokmajor_f32");

    g_core_moe_q2_k_pair_swiglu_f32_pipeline =
        ds4_gpu_get_pipeline("kernel_core_moe_q2_K_pair_swiglu_f32");

    g_core_moe_q2_k_addr_pair_swiglu2_f32_pipeline =
        ds4_gpu_get_pipeline("kernel_core_moe_q2_K_addr_pair_swiglu2_f32");

    g_core_moe_q2_k_addr_pair_swiglu2_masked_f32_pipeline =
        ds4_gpu_get_pipeline("kernel_core_moe_q2_K_addr_pair_swiglu2_f32_masked");

    g_core_moe_q4_k_addr_pair_swiglu_f32_pipeline =
        ds4_gpu_get_pipeline("kernel_core_moe_q4_K_addr_pair_swiglu_f32");

    g_core_moe_q4_k_addr_pair_swiglu_masked_f32_pipeline =
        ds4_gpu_get_pipeline("kernel_core_moe_q4_K_addr_pair_swiglu_f32_masked");

    g_core_moe_q2_k_down_f32_pipeline =
        ds4_gpu_get_pipeline("kernel_core_moe_q2_K_down_f32");

    g_core_moe_q4_k_down_f32_pipeline =
        ds4_gpu_get_pipeline("kernel_core_moe_q4_K_down_simd_f32");

    g_core_moe_q2_k_addr_down_f32_pipeline =
        ds4_gpu_get_pipeline("kernel_core_moe_q2_K_addr_down_f32");

    g_core_moe_q4_k_addr_down_f32_pipeline =
        ds4_gpu_get_pipeline("kernel_core_moe_q4_K_addr_down_simd_f32");

    g_core_moe_q5_k_pair_swiglu_f32_pipeline =
        ds4_gpu_get_pipeline("kernel_core_moe_q5_K_pair_swiglu_f32");

    g_core_moe_q5_k_down_f32_pipeline =
        ds4_gpu_get_pipeline("kernel_core_moe_q5_K_down_f32");

    g_core_moe_q6_k_down_f32_pipeline =
        ds4_gpu_get_pipeline("kernel_core_moe_q6_K_down_f32");

    g_core_moe_q4_k_down_i64_pipeline =
        ds4_gpu_get_pipeline("kernel_core_moe_q4_K_down_simd_i64");

    g_core_moe_q6_k_down_i64_pipeline =
        ds4_gpu_get_pipeline("kernel_core_moe_q6_K_down_i64");

    g_core_moe_q8_0_pair_swiglu_f32_pipeline =
        ds4_gpu_get_pipeline("kernel_core_moe_q8_0_pair_swiglu_f32");

    g_core_moe_q8_0_down_f32_pipeline =
        ds4_gpu_get_pipeline("kernel_core_moe_q8_0_down_f32");

    g_core_moe_q8_0_down_i64_pipeline =
        ds4_gpu_get_pipeline("kernel_core_moe_q8_0_down_i64");

    g_core_moe_q4_k_addr_pair_swiglu4_f32_pipeline =
        ds4_gpu_get_pipeline("kernel_core_moe_q4_K_addr_pair_swiglu4_f32");

    g_core_moe_q8_0_addr_pair_swiglu_f32_pipeline =
        ds4_gpu_get_pipeline("kernel_core_moe_q8_0_addr_pair_swiglu_f32");

    g_core_moe_q4_k_addr_down_i64_pipeline =
        ds4_gpu_get_pipeline("kernel_core_moe_q4_K_addr_down_simd_i64");

    g_core_moe_q6_k_addr_down_i64_pipeline =
        ds4_gpu_get_pipeline("kernel_core_moe_q6_K_addr_down_i64");

    g_core_moe_q8_0_addr_down_i64_pipeline =
        ds4_gpu_get_pipeline("kernel_core_moe_q8_0_addr_down_i64");

    g_core_moe_q6_k_down_i64_slots_pipeline =
        ds4_gpu_get_pipeline("kernel_core_moe_q6_K_down_i64_slots");

    g_core_moe_q6_k_addr_down_i64_slots_pipeline =
        ds4_gpu_get_pipeline("kernel_core_moe_q6_K_addr_down_i64_slots");

    g_core_moe_few_group_pipeline =
        ds4_gpu_get_pipeline("kernel_core_moe_few_group");

    g_core_moe_q4_k_pair_swiglu1_grouped_f32_pipeline =
        ds4_gpu_get_pipeline("kernel_core_moe_q4_K_pair_swiglu1_grouped_f32");

    g_core_moe_q6_k_down_grouped_part_pipeline =
        ds4_gpu_get_pipeline("kernel_core_moe_q6_K_down_grouped_part");

    g_core_moe_exact_slot_sum_f32_pipeline =
        ds4_gpu_get_pipeline("kernel_core_moe_exact_slot_sum_f32");
    g_core_moe_q4_k_down_grouped_part_pipeline =
        ds4_gpu_get_pipeline("kernel_core_moe_q4_K_down_grouped_part");
    g_core_moe_f32_slot_sum_pipeline =
        ds4_gpu_get_pipeline("kernel_core_moe_f32_slot_sum");
    if (!g_core_moe_q2_k_addr_down_f32_pipeline ||
        !g_core_moe_q2_k_addr_pair_swiglu2_f32_pipeline ||
        !g_core_moe_q2_k_addr_pair_swiglu2_masked_f32_pipeline ||
        !g_core_moe_q2_k_down_f32_pipeline ||
        !g_core_moe_q2_k_pair_swiglu_f32_pipeline ||
        !g_core_moe_q4_k_addr_down_f32_pipeline ||
        !g_core_moe_q4_k_addr_pair_swiglu_f32_pipeline ||
        !g_core_moe_q4_k_addr_pair_swiglu_masked_f32_pipeline ||
        !g_core_moe_q4_k_down_f32_pipeline ||
        !g_core_moe_q4_k_pair_swiglu2_f32_pipeline ||
        !g_core_moe_q4_k_pair_swiglu4_f32_pipeline ||
        !g_core_moe_q4_k_pair_swiglu_f32_pipeline ||
        !g_core_moe_q5_k_down_f32_pipeline ||
        !g_core_moe_q5_k_pair_swiglu_f32_pipeline ||
        !g_core_moe_q6_k_down_f32_pipeline ||
        !g_core_moe_q4_k_down_i64_pipeline ||
        !g_core_moe_q6_k_down_i64_pipeline ||
        !g_core_moe_q8_0_pair_swiglu_f32_pipeline ||
        !g_core_moe_q8_0_down_f32_pipeline ||
        !g_core_moe_q8_0_down_i64_pipeline ||
        !g_core_moe_q4_k_addr_pair_swiglu4_f32_pipeline ||
        !g_core_moe_q8_0_addr_pair_swiglu_f32_pipeline ||
        !g_core_moe_q4_k_addr_down_i64_pipeline ||
        !g_core_moe_q6_k_addr_down_i64_pipeline ||
        !g_core_moe_q8_0_addr_down_i64_pipeline ||
        !g_core_moe_q6_k_down_i64_slots_pipeline ||
        !g_core_moe_q6_k_addr_down_i64_slots_pipeline) {
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    (void)library;
    return 1;
}

static void ds4_core_moe_pair_pipelines_cleanup(void) {
    g_core_moe_q2_k_addr_down_f32_pipeline = nil;
    g_core_moe_q2_k_addr_pair_swiglu2_f32_pipeline = nil;
    g_core_moe_q2_k_addr_pair_swiglu2_masked_f32_pipeline = nil;
    g_core_moe_q2_k_down_f32_pipeline = nil;
    g_core_moe_q2_k_pair_swiglu_f32_pipeline = nil;
    g_core_moe_q4_k_addr_down_f32_pipeline = nil;
    g_core_moe_q4_k_addr_pair_swiglu_f32_pipeline = nil;
    g_core_moe_q4_k_addr_pair_swiglu_masked_f32_pipeline = nil;
    g_core_moe_q4_k_down_f32_pipeline = nil;
    g_core_moe_q4_k_down_simd_tokmajor_f32_pipeline = nil;
    g_core_moe_q4_k_pair_swiglu2_f32_pipeline = nil;
    g_core_moe_q4_k_pair_swiglu4_f32_pipeline = nil;
    g_core_moe_q4_k_pair_swiglu4_pairmajor_f32_pipeline = nil;
    g_core_moe_q4_k_pair_swiglu_f32_pipeline = nil;
    g_core_moe_q5_k_down_f32_pipeline = nil;
    g_core_moe_q5_k_pair_swiglu_f32_pipeline = nil;
    g_core_moe_q6_k_down_f32_pipeline = nil;
    g_core_moe_q4_k_down_i64_pipeline = nil;
    g_core_moe_q6_k_down_i64_pipeline = nil;
    g_core_moe_q8_0_pair_swiglu_f32_pipeline = nil;
    g_core_moe_q8_0_down_f32_pipeline = nil;
    g_core_moe_q8_0_down_i64_pipeline = nil;
    g_core_moe_q4_k_addr_pair_swiglu4_f32_pipeline = nil;
    g_core_moe_q8_0_addr_pair_swiglu_f32_pipeline = nil;
    g_core_moe_q4_k_addr_down_i64_pipeline = nil;
    g_core_moe_q6_k_addr_down_i64_pipeline = nil;
    g_core_moe_q8_0_addr_down_i64_pipeline = nil;
    g_core_moe_q6_k_down_i64_slots_pipeline = nil;
    g_core_moe_q6_k_addr_down_i64_slots_pipeline = nil;
    g_core_moe_few_group_pipeline = nil;
    g_core_moe_q4_k_pair_swiglu1_grouped_f32_pipeline = nil;
    g_core_moe_q4_k_down_grouped_part_pipeline = nil;
    g_core_moe_q6_k_down_grouped_part_pipeline = nil;
    g_core_moe_exact_slot_sum_f32_pipeline = nil;
    g_core_moe_f32_slot_sum_pipeline = nil;
    g_moe_few_group_buf = nil;
    g_moe_few_group_bytes = 0;
}

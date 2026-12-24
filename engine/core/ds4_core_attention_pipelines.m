static id<MTLComputePipelineState> g_core_indexer_qat_pipeline;
static id<MTLComputePipelineState> g_core_topk_mask_pipeline;
static id<MTLComputePipelineState> g_core_topk_mask_scatter_pipeline;
static id<MTLComputePipelineState> g_core_causal_comp_mask_pipeline;
static id<MTLComputePipelineState> g_core_indexed_attention_heads8_pipeline;
static id<MTLComputePipelineState> g_core_indexed_attention_heads8_rb16_pipeline;
static id<MTLComputePipelineState> g_core_indexed_attention_heads16_dual_pipeline;
static id<MTLComputePipelineState> g_core_indexed_attention_nax_pipeline;
static id<MTLComputePipelineState> g_core_indexed_attention_heads8_split_pipeline;
static id<MTLComputePipelineState> g_core_indexed_attention_heads8_split_reduce_pipeline;
static id<MTLComputePipelineState> g_core_indexer_score_one_pipeline;
static id<MTLComputePipelineState> g_core_indexer_score_one_direct_pipeline;
static id<MTLComputePipelineState> g_core_indexer_scores_batch_pipeline;
static id<MTLComputePipelineState> g_core_indexer_scores_tiled_pipeline;
static id<MTLComputePipelineState> g_core_indexer_scores_tiled_f32_pipeline;
static id<MTLComputePipelineState> g_core_sort_i32_rows_asc_pipeline;
static id<MTLComputePipelineState> g_core_indexer_key_store_pipeline;
static id<MTLComputePipelineState> g_core_attention_full_pipeline;

enum {
    CORE_ATTN_P_EXPAND_BLOCK_SELECTION,
    CORE_ATTN_P_BLOCK_SCORES,
    CORE_ATTN_P_BLOCK_SCORES_VEC,
    CORE_ATTN_P_BLOCK_SCORES_MM,
    CORE_ATTN_P_BLOCK_SCORES_NAX,
    CORE_ATTN_P_TOPK_RADIX,
    CORE_ATTN_P_TOPK_RADIX_PRE,
    CORE_ATTN_P_ATTN_PREP,
    CORE_ATTN_P_GQA_DECODE_NPT8,
    CORE_ATTN_P_GQA_DECODE_NPT4,
    CORE_ATTN_P_GQA_DECODE_NPT1,
    CORE_ATTN_P_GQA_DECODE_6X2_NPT8,
    CORE_ATTN_P_GQA_DECODE_6X2_NPT4,
    CORE_ATTN_P_GQA_DECODE_6X2_NPT1,
    CORE_ATTN_P_GQA_DECODE_NPT8_QH6,
    CORE_ATTN_P_GQA_DECODE_NPT8_QH4,
    CORE_ATTN_P_GQA_MERGE_NPT8,
    CORE_ATTN_P_GQA_MERGE_NPT4,
    CORE_ATTN_P_GQA_MERGE_NPT1,
    CORE_ATTN_P_GQA_MERGE_WIDE_NPT8,
    CORE_ATTN_P_GQA_MERGE_WIDE_NPT4,
    CORE_ATTN_P_GQA_MERGE_WIDE_MAX16_NPT8,
    CORE_ATTN_P_GQA_MERGE_WIDE_MAX16_NPT4,
    CORE_ATTN_P_GQA_MM,
    CORE_ATTN_P_GQA_T1,
    CORE_ATTN_P_GQA_DECODE_NPT8_G16,
    CORE_ATTN_P_GQA_DECODE_NPT8_G32,
    CORE_ATTN_P_GQA_DECODE_MTOK1,
    CORE_ATTN_P_GQA_DECODE_MTOK2,
    CORE_ATTN_P_GQA_DECODE_MTOK4,
    CORE_ATTN_P_GQA_DECODE_NAX_M16,
    CORE_ATTN_P_GQA_DECODE_NAX_M64_HQ,
    CORE_ATTN_P_GQA_PACK_Q_HALF,
    CORE_ATTN_P_GQA_DECODE_SEL_NAX,
    CORE_ATTN_P_COUNT
};

static const char *const g_core_attn_lazy_names[CORE_ATTN_P_COUNT] = {
    "kernel_core_expand_block_selection",
    "kernel_core_indexer_block_scores",
    "kernel_core_indexer_block_scores_vec",
    "kernel_core_indexer_block_scores_mm",
    "kernel_core_indexer_block_scores_nax",
    "kernel_core_indexer_topk_radix",
    "kernel_core_indexer_topk_radix_pre",
    "kernel_core_attn_prep",
    "kernel_core_gqa_attn_decode_npt8",
    "kernel_core_gqa_attn_decode_npt4",
    "kernel_core_gqa_attn_decode_npt1",
    "kernel_core_gqa_attn_decode_6x2_npt8",
    "kernel_core_gqa_attn_decode_6x2_npt4",
    "kernel_core_gqa_attn_decode_6x2_npt1",
    "kernel_core_gqa_attn_decode_npt8_qh6",
    "kernel_core_gqa_attn_decode_npt8_qh4",
    "kernel_core_gqa_attn_merge_npt8",
    "kernel_core_gqa_attn_merge_npt4",
    "kernel_core_gqa_attn_merge_npt1",
    "kernel_core_gqa_attn_merge_wide_npt8",
    "kernel_core_gqa_attn_merge_wide_npt4",
    "kernel_core_gqa_attn_merge_wide_max16_npt8",
    "kernel_core_gqa_attn_merge_wide_max16_npt4",
    "kernel_core_gqa_attn_mm",
    "kernel_core_gqa_attn_t1",
    "kernel_core_gqa_attn_decode_npt8_g16",
    "kernel_core_gqa_attn_decode_npt8_g32",
    "kernel_core_gqa_attn_decode_mtok1",
    "kernel_core_gqa_attn_decode_mtok2",
    "kernel_core_gqa_attn_decode_mtok4",
    "kernel_core_gqa_attn_decode_nax_m16",
    "kernel_core_gqa_attn_decode_nax_m64_hq",
    "kernel_core_gqa_pack_q_half",
    "kernel_core_gqa_attn_decode_sel_nax",
};

static id<MTLComputePipelineState> g_core_attn_lazy[CORE_ATTN_P_COUNT];

static id<MTLComputePipelineState> ds4_core_attention_pipeline(int which) {
    if (!g_core_attn_lazy[which]) g_core_attn_lazy[which] = ds4_gpu_get_pipeline(g_core_attn_lazy_names[which]);
    return g_core_attn_lazy[which];
}

static int ds4_core_attention_pipelines_init(id<MTLLibrary> library) {
    NSError *error = nil;
    id<MTLFunction> fn = nil;
    fn = [library newFunctionWithName:@"kernel_core_indexer_hadamard_fp4_f32"];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_core_indexer_hadamard_fp4_f32 function not found\n");
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_core_indexer_qat_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_core_indexer_qat_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_core_indexer_hadamard_fp4_f32 pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    fn = [library newFunctionWithName:@"kernel_core_topk_mask"];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_core_topk_mask function not found\n");
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_core_topk_mask_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_core_topk_mask_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_core_topk_mask pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    fn = [library newFunctionWithName:@"kernel_core_topk_mask_scatter"];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_core_topk_mask_scatter function not found\n");
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_core_topk_mask_scatter_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_core_topk_mask_scatter_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_core_topk_mask_scatter pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    fn = [library newFunctionWithName:@"kernel_core_causal_comp_mask"];
    if (!fn) {
        fprintf(stderr, "ds4: Metal kernel_core_causal_comp_mask function not found\n");
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    g_core_causal_comp_mask_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&error];
    if (!g_core_causal_comp_mask_pipeline) {
        fprintf(stderr, "ds4: Metal kernel_core_causal_comp_mask pipeline failed: %s\n",
                [[error localizedDescription] UTF8String]);
        g_queue = nil;
        g_device = nil;
        return 0;
    }

    g_core_indexed_attention_heads8_pipeline =
        ds4_gpu_get_pipeline("kernel_core_indexed_mixed_attention_heads8");

    g_core_indexed_attention_heads8_rb16_pipeline =
        ds4_gpu_get_pipeline("kernel_core_indexed_mixed_attention_heads8_rb16");

    g_core_indexed_attention_heads16_dual_pipeline =
        ds4_gpu_get_pipeline("kernel_core_indexed_mixed_attention_heads16_dual");

    g_core_indexed_attention_nax_pipeline = g_metal4_tensor_api_enabled ?
        ds4_gpu_get_pipeline("kernel_core_indexed_mixed_attention_nax") : nil;

    g_core_indexed_attention_heads8_split_pipeline =
        ds4_gpu_get_pipeline("kernel_core_indexed_mixed_attention_heads8_split");

    g_core_indexed_attention_heads8_split_reduce_pipeline =
        ds4_gpu_get_pipeline("kernel_core_indexed_mixed_attention_heads8_split_reduce");

    g_core_indexer_score_one_pipeline =
        ds4_gpu_get_pipeline("kernel_core_indexer_score_one");

    g_core_indexer_score_one_direct_pipeline =
        ds4_gpu_get_pipeline("kernel_core_indexer_score_one_direct");

    g_core_indexer_scores_batch_pipeline =
        ds4_gpu_get_pipeline("kernel_core_indexer_scores_batch");

    g_core_indexer_scores_tiled_pipeline =
        ds4_gpu_get_pipeline("kernel_core_indexer_scores_tiled");

    g_core_indexer_scores_tiled_f32_pipeline =
        ds4_gpu_get_pipeline("kernel_core_indexer_scores_tiled_f32");
    g_core_sort_i32_rows_asc_pipeline =
        ds4_gpu_get_pipeline("kernel_core_sort_i32_rows_asc");
    g_core_indexer_key_store_pipeline =
        ds4_gpu_get_pipeline("kernel_core_indexer_key_store");
    g_core_attention_full_pipeline =
        ds4_gpu_get_pipeline("kernel_core_attention_full");
    if (!g_core_sort_i32_rows_asc_pipeline ||
        !g_core_indexer_key_store_pipeline ||
        !g_core_attention_full_pipeline ||
        !g_core_indexed_attention_heads8_pipeline ||
        !g_core_indexed_attention_heads8_rb16_pipeline ||
        !g_core_indexed_attention_heads16_dual_pipeline ||
        !g_core_indexed_attention_heads8_split_pipeline ||
        !g_core_indexed_attention_heads8_split_reduce_pipeline ||
        !g_core_indexer_score_one_pipeline ||
        !g_core_indexer_score_one_direct_pipeline ||
        !g_core_indexer_scores_batch_pipeline ||
        !g_core_indexer_scores_tiled_pipeline ||
        !g_core_indexer_scores_tiled_f32_pipeline) {
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    (void)error; (void)fn; (void)library;
    return 1;
}

static void ds4_core_attention_pipelines_cleanup(void) {
    g_core_indexer_qat_pipeline = nil;
    g_core_topk_mask_pipeline = nil;
    g_core_topk_mask_scatter_pipeline = nil;
    g_core_causal_comp_mask_pipeline = nil;
    g_core_indexed_attention_heads8_pipeline = nil;
    g_core_indexed_attention_heads8_rb16_pipeline = nil;
    g_core_indexed_attention_heads16_dual_pipeline = nil;
    g_core_indexed_attention_nax_pipeline = nil;
    g_core_indexed_attention_heads8_split_pipeline = nil;
    g_core_indexed_attention_heads8_split_reduce_pipeline = nil;
    g_core_indexer_score_one_pipeline = nil;
    g_core_indexer_score_one_direct_pipeline = nil;
    g_core_indexer_scores_batch_pipeline = nil;
    g_core_indexer_scores_tiled_pipeline = nil;
    g_core_indexer_scores_tiled_f32_pipeline = nil;
    g_core_sort_i32_rows_asc_pipeline = nil;
    g_core_indexer_key_store_pipeline = nil;
    g_core_attention_full_pipeline = nil;
    for (int i = 0; i < CORE_ATTN_P_COUNT; i++) g_core_attn_lazy[i] = nil;
}

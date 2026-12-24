static id<MTLComputePipelineState> g_glm_kv_lora_rms_norm_pipeline;
static id<MTLComputePipelineState> g_glm_k_b_project_pipeline;
static id<MTLComputePipelineState> g_glm_store_compact_kv_pipeline;
static id<MTLComputePipelineState> g_glm_qkv_norm_store_compact_kv_pipeline;
static id<MTLComputePipelineState> g_glm53_indexer_pool_update_pipeline;
static id<MTLComputePipelineState> g_glm_build_kv_cache_pipeline;
static id<MTLComputePipelineState> g_glm_build_kv_cache_decode_group4_pipeline;
static id<MTLComputePipelineState> g_glm_build_kv_cache_flash_pipeline;
static id<MTLComputePipelineState> g_glm_fill_selected_range_pipeline;
static id<MTLComputePipelineState> g_glm_qk_lowrank_pipeline;
static id<MTLComputePipelineState> g_glm_qk_lowrank_rows_pipeline;
static id<MTLComputePipelineState> g_glm_qk_lowrank_glm52_pipeline;
static id<MTLComputePipelineState> g_glm_qk_lowrank_glm52_sg_pipeline;
static id<MTLComputePipelineState> g_glm_qk_lowrank_batch_pipeline;
static id<MTLComputePipelineState> g_glm_qk_lowrank_batch_glm52_t4_pipeline;
static id<MTLComputePipelineState> g_glm_value_project_q8_0_batch_heads_pipeline;
static id<MTLComputePipelineState> g_glm_value_project_q8_0_batch_heads_mma_pipeline;
static id<MTLComputePipelineState> g_glm_value_project_q8_0_batch_heads_mma_half_pipeline;
static id<MTLComputePipelineState> g_glm_value_project_q8_0_batch_heads_nax_bm32_pipeline;
static id<MTLComputePipelineState> g_glm_value_project_q8_0_batch_heads_nax_bm32_half_pipeline;
static id<MTLComputePipelineState> g_glm_value_project_q8_0_batch_heads_nax_bm64_pipeline;
static id<MTLComputePipelineState> g_glm_value_project_q8_0_batch_heads_nax_bm64_half_pipeline;
static id<MTLComputePipelineState> g_glm53_swiglu_f32_f16_pipeline;
static id<MTLComputePipelineState> g_glm_attention_indexed_decode_pipeline;
static id<MTLComputePipelineState> g_glm_attention_indexed_decode_lora_pipeline;
static id<MTLComputePipelineState> g_glm_attention_indexed_decode_split_group8_partial_pipeline;
static id<MTLComputePipelineState> g_glm_attention_indexed_decode_split_group8_partial_valid_fullheads_pipeline;
static id<MTLComputePipelineState> g_glm_attention_indexed_decode_split_group16_partial_nax_pipeline;
static id<MTLComputePipelineState> g_glm_attention_indexed_decode_split_group8_partial_nax_pipeline;
static id<MTLComputePipelineState> g_glm_attention_indexed_decode_split_group8_reduce_pipeline;
static id<MTLComputePipelineState> g_glm_attention_indexed_decode_split_group8_reduce_lora_pipeline;
static id<MTLComputePipelineState> g_glm_attention_indexed_decode_split_group8_reduce16_pipeline;
static id<MTLComputePipelineState> g_glm_attention_indexed_decode_split_group8_reduce16_lora_pipeline;
static id<MTLComputePipelineState> g_glm_attention_indexed_decode_split_group8_reduce_mtok_pipeline;
static id<MTLComputePipelineState> g_glm_attention_indexed_decode_split_group8_reduce16_mtok_pipeline;
static id<MTLComputePipelineState> g_glm_attention_value_rows_pipeline;
static id<MTLComputePipelineState> g_glm_attention_value_tile_pipelines[9];
static id<MTLComputePipelineState> g_glm_attention_indexed_batch_pipeline;
static id<MTLComputePipelineState> g_glm_attention_indexed_batch_group2_pipeline;
static id<MTLComputePipelineState> g_glm_attention_indexed_batch_q2_group4_pipeline;
static id<MTLComputePipelineState> g_glm_attention_indexed_batch_group8_pipeline;
static id<MTLComputePipelineState> g_glm_attention_indexed_batch_lora_group8_vec_pipeline;
static id<MTLComputePipelineState> g_glm_attention_indexed_batch_lora_group8_vec_valid_pipeline;
static id<MTLComputePipelineState> g_glm_attention_indexed_batch_lora_group8_vec_valid_fullheads_pipeline;
static id<MTLComputePipelineState> g_glm_attention_indexed_batch_lora_group8_vec_causal_pipeline;
static id<MTLComputePipelineState> g_glm_attention_indexed_batch_lora_group8_vec_causal_fullheads_pipeline;
static id<MTLComputePipelineState> g_glm53_dfly_acorr_block_add_pipeline;
static id<MTLComputePipelineState> g_glm53_hc_expand_pre_bf16_p1_pipeline;
static id<MTLComputePipelineState> g_glm53_hc_expand_pre_bf16_p2_pipeline;
static id<MTLComputePipelineState> g_glm53_moe_q4k_pair_grouped_nr2_pipeline;
static id<MTLComputePipelineState> g_glm53_moe_q4k_down_grouped_nr4_pipeline;
static id<MTLComputePipelineState> g_glm53_dfly_build_indexed_keys_pipeline;

static int ds4_metal_glm53_pipelines_init(id<MTLLibrary> library) {
    NSError *error = nil;
    id<MTLFunction> fn = nil;
    g_glm_kv_lora_rms_norm_pipeline =
        ds4_gpu_get_pipeline("kernel_glm_kv_lora_rms_norm");

    g_glm_k_b_project_pipeline =
        ds4_gpu_get_pipeline("kernel_glm_k_b_project_q8_0");

    g_glm_store_compact_kv_pipeline =
        ds4_gpu_get_pipeline("kernel_glm_store_compact_kv");

    g_glm_qkv_norm_store_compact_kv_pipeline =
        ds4_gpu_get_pipeline("kernel_glm_qkv_norm_store_compact_kv");

    g_glm53_indexer_pool_update_pipeline =
        ds4_gpu_get_pipeline("kernel_glm53_indexer_pool_update");

    g_glm_build_kv_cache_pipeline =
        ds4_gpu_get_pipeline("kernel_glm_build_kv_cache");

    g_glm_build_kv_cache_decode_group4_pipeline =
        ds4_gpu_get_pipeline("kernel_glm_build_kv_cache_decode_group4");

    g_glm_build_kv_cache_flash_pipeline =
        ds4_gpu_get_pipeline("kernel_glm_build_kv_cache_flash");

    g_glm_fill_selected_range_pipeline =
        ds4_gpu_get_pipeline("kernel_glm_fill_selected_range");

    g_glm_qk_lowrank_pipeline =
        ds4_gpu_get_pipeline("kernel_glm_qk_lowrank_q8_0");

    g_glm_qk_lowrank_rows_pipeline =
        ds4_gpu_get_pipeline("kernel_core_head_rowdot_rows");

    g_glm_qk_lowrank_glm52_pipeline =
        ds4_gpu_get_pipeline("kernel_glm_qk_lowrank_q8_0_glm52");

    g_glm_qk_lowrank_glm52_sg_pipeline =
        ds4_gpu_get_pipeline("kernel_glm_qk_lowrank_q8_0_glm52_sg");

    g_glm_qk_lowrank_batch_pipeline =
        ds4_gpu_get_pipeline("kernel_glm_qk_lowrank_q8_0_batch");

    g_glm_qk_lowrank_batch_glm52_t4_pipeline =
        ds4_gpu_get_pipeline("kernel_glm_qk_lowrank_q8_0_batch_glm52_t4");

    g_glm_value_project_q8_0_batch_heads_pipeline =
        ds4_gpu_get_pipeline("kernel_glm_value_project_q8_0_batch_heads");

    g_glm_value_project_q8_0_batch_heads_mma_pipeline =
        ds4_gpu_get_pipeline("kernel_glm_value_project_q8_0_batch_heads_mma");

    g_glm_value_project_q8_0_batch_heads_mma_half_pipeline =
        ds4_gpu_get_pipeline("kernel_glm_value_project_q8_0_batch_heads_mma_half");

    g_glm53_swiglu_f32_f16_pipeline =
        ds4_gpu_get_pipeline("kernel_glm53_swiglu_f32_f16");

    g_glm_attention_indexed_decode_pipeline =
        ds4_gpu_get_pipeline("kernel_glm_attention_indexed_decode");

    g_glm_attention_indexed_decode_lora_pipeline =
        ds4_gpu_get_pipeline("kernel_glm_attention_indexed_decode_lora");

    g_glm_attention_indexed_decode_split_group8_partial_pipeline =
        ds4_gpu_get_pipeline("kernel_glm_attention_indexed_decode_split_group8_partial");

    g_glm_attention_indexed_decode_split_group8_partial_valid_fullheads_pipeline =
        ds4_gpu_get_pipeline("kernel_glm_attention_indexed_decode_split_group8_partial_valid_fullheads");

    g_glm_attention_indexed_decode_split_group8_reduce_pipeline =
        ds4_gpu_get_pipeline("kernel_glm_attention_indexed_decode_split_group8_reduce");

    g_glm_attention_indexed_decode_split_group8_reduce_lora_pipeline =
        ds4_gpu_get_pipeline("kernel_glm_attention_indexed_decode_split_group8_reduce_lora");

    g_glm_attention_indexed_decode_split_group8_reduce16_pipeline =
        ds4_gpu_get_pipeline("kernel_glm_attention_indexed_decode_split_group8_reduce16");

    g_glm_attention_indexed_decode_split_group8_reduce16_lora_pipeline =
        ds4_gpu_get_pipeline("kernel_glm_attention_indexed_decode_split_group8_reduce16_lora");

    g_glm_attention_indexed_decode_split_group8_reduce_mtok_pipeline =
        ds4_gpu_get_pipeline("kernel_glm_attention_indexed_decode_split_group8_reduce_mtok");

    g_glm_attention_indexed_decode_split_group8_reduce16_mtok_pipeline =
        ds4_gpu_get_pipeline("kernel_glm_attention_indexed_decode_split_group8_reduce16_mtok");

    g_glm_attention_value_rows_pipeline =
        ds4_gpu_get_pipeline("kernel_glm_attention_value_rows");

    g_glm_attention_indexed_batch_pipeline =
        ds4_gpu_get_pipeline("kernel_glm_attention_indexed_batch");

    g_glm_attention_indexed_batch_group2_pipeline =
        ds4_gpu_get_pipeline("kernel_glm_attention_indexed_batch_group2");

    g_glm_attention_indexed_batch_q2_group4_pipeline =
        ds4_gpu_get_pipeline("kernel_glm_attention_indexed_batch_q2_group4");

    g_glm_attention_indexed_batch_group8_pipeline =
        ds4_gpu_get_pipeline("kernel_glm_attention_indexed_batch_group8");

    g_glm_attention_indexed_batch_lora_group8_vec_pipeline =
        ds4_gpu_get_pipeline("kernel_glm_attention_indexed_batch_lora_group8_vec");

    g_glm_attention_indexed_batch_lora_group8_vec_valid_pipeline =
        ds4_gpu_get_pipeline("kernel_glm_attention_indexed_batch_lora_group8_vec_valid");

    g_glm_attention_indexed_batch_lora_group8_vec_valid_fullheads_pipeline =
        ds4_gpu_get_pipeline("kernel_glm_attention_indexed_batch_lora_group8_vec_valid_fullheads");

    g_glm_attention_indexed_batch_lora_group8_vec_causal_pipeline =
        ds4_gpu_get_pipeline("kernel_glm_attention_indexed_batch_lora_group8_vec_causal");

    g_glm_attention_indexed_batch_lora_group8_vec_causal_fullheads_pipeline =
        ds4_gpu_get_pipeline("kernel_glm_attention_indexed_batch_lora_group8_vec_causal_fullheads");

    g_glm53_dfly_acorr_block_add_pipeline =
        ds4_gpu_get_pipeline("kernel_glm53_dfly_acorr_block_add");

    g_glm53_hc_expand_pre_bf16_p1_pipeline =
        ds4_gpu_get_pipeline("kernel_glm53_hc_expand_pre_bf16_p1");

    g_glm53_hc_expand_pre_bf16_p2_pipeline =
        ds4_gpu_get_pipeline("kernel_glm53_hc_expand_pre_bf16_p2");

    g_glm53_moe_q4k_pair_grouped_nr2_pipeline =
        ds4_gpu_get_pipeline("kernel_glm53_moe_q4k_pair_grouped_nr2");

    g_glm53_moe_q4k_down_grouped_nr4_pipeline =
        ds4_gpu_get_pipeline("kernel_glm53_moe_q4k_down_grouped_nr4");

    g_glm53_dfly_build_indexed_keys_pipeline =
        ds4_gpu_get_pipeline("kernel_glm53_dfly_build_indexed_keys");

    if (!g_glm_kv_lora_rms_norm_pipeline ||
        !g_glm_k_b_project_pipeline ||
        !g_glm_store_compact_kv_pipeline ||
        !g_glm_qkv_norm_store_compact_kv_pipeline ||
        !g_glm53_indexer_pool_update_pipeline ||
        !g_glm_build_kv_cache_pipeline ||
        !g_glm_build_kv_cache_decode_group4_pipeline ||
        !g_glm_build_kv_cache_flash_pipeline ||
        !g_glm_fill_selected_range_pipeline ||
        !g_rope_tail_inplace_pair_affine_pipeline ||
        !g_glm_qk_lowrank_pipeline ||
        !g_glm_qk_lowrank_rows_pipeline ||
        !g_glm_qk_lowrank_glm52_pipeline ||
        !g_glm_qk_lowrank_glm52_sg_pipeline ||
        !g_glm_qk_lowrank_batch_pipeline ||
        !g_glm_qk_lowrank_batch_glm52_t4_pipeline ||
        !g_glm_value_project_q8_0_batch_heads_pipeline ||
        !g_glm_value_project_q8_0_batch_heads_mma_pipeline ||
        !g_glm_value_project_q8_0_batch_heads_mma_half_pipeline ||
        !g_glm53_swiglu_f32_f16_pipeline ||
        !g_glm_attention_indexed_decode_pipeline ||
        !g_glm_attention_indexed_decode_lora_pipeline ||
        !g_glm_attention_indexed_decode_split_group8_partial_pipeline ||
        !g_glm_attention_indexed_decode_split_group8_partial_valid_fullheads_pipeline ||
        !g_glm_attention_indexed_decode_split_group8_reduce_pipeline ||
        !g_glm_attention_indexed_decode_split_group8_reduce_lora_pipeline ||
        !g_glm_attention_indexed_decode_split_group8_reduce16_pipeline ||
        !g_glm_attention_indexed_decode_split_group8_reduce16_lora_pipeline ||
        !g_glm_attention_indexed_decode_split_group8_reduce_mtok_pipeline ||
        !g_glm_attention_indexed_decode_split_group8_reduce16_mtok_pipeline ||
        !g_glm_attention_value_rows_pipeline ||
        !g_glm_attention_indexed_batch_pipeline ||
        !g_glm_attention_indexed_batch_group2_pipeline ||
        !g_glm_attention_indexed_batch_q2_group4_pipeline ||
        !g_glm_attention_indexed_batch_group8_pipeline ||
        !g_glm_attention_indexed_batch_lora_group8_vec_pipeline ||
        !g_glm_attention_indexed_batch_lora_group8_vec_valid_pipeline ||
        !g_glm_attention_indexed_batch_lora_group8_vec_valid_fullheads_pipeline ||
        !g_glm_attention_indexed_batch_lora_group8_vec_causal_pipeline ||
        !g_glm_attention_indexed_batch_lora_group8_vec_causal_fullheads_pipeline ||
        !g_glm53_dfly_acorr_block_add_pipeline ||
        !g_glm53_hc_expand_pre_bf16_p1_pipeline ||
        !g_glm53_hc_expand_pre_bf16_p2_pipeline ||
        !g_glm53_moe_q4k_pair_grouped_nr2_pipeline ||
        !g_glm53_moe_q4k_down_grouped_nr4_pipeline ||
        !g_glm53_dfly_build_indexed_keys_pipeline) {
        g_queue = nil;
        g_device = nil;
        return 0;
    }
    (void)error; (void)fn; (void)library;
    return 1;
}

static void ds4_metal_glm53_pipelines_cleanup(void) {
    g_glm_kv_lora_rms_norm_pipeline = nil;
    g_glm_k_b_project_pipeline = nil;
    g_glm_store_compact_kv_pipeline = nil;
    g_glm_qkv_norm_store_compact_kv_pipeline = nil;
    g_glm53_indexer_pool_update_pipeline = nil;
    g_glm_build_kv_cache_pipeline = nil;
    g_glm_build_kv_cache_decode_group4_pipeline = nil;
    g_glm_build_kv_cache_flash_pipeline = nil;
    g_glm_fill_selected_range_pipeline = nil;
    g_glm_qk_lowrank_pipeline = nil;
    g_glm_qk_lowrank_rows_pipeline = nil;
    g_glm_qk_lowrank_glm52_pipeline = nil;
    g_glm_qk_lowrank_glm52_sg_pipeline = nil;
    g_glm_qk_lowrank_batch_pipeline = nil;
    g_glm_qk_lowrank_batch_glm52_t4_pipeline = nil;
    g_glm_value_project_q8_0_batch_heads_pipeline = nil;
    g_glm_value_project_q8_0_batch_heads_mma_pipeline = nil;
    g_glm_value_project_q8_0_batch_heads_mma_half_pipeline = nil;
    g_glm_value_project_q8_0_batch_heads_nax_bm32_pipeline = nil;
    g_glm_value_project_q8_0_batch_heads_nax_bm32_half_pipeline = nil;
    g_glm_value_project_q8_0_batch_heads_nax_bm64_pipeline = nil;
    g_glm_value_project_q8_0_batch_heads_nax_bm64_half_pipeline = nil;
    g_glm53_swiglu_f32_f16_pipeline = nil;
    g_glm_attention_indexed_decode_pipeline = nil;
    g_glm_attention_indexed_decode_lora_pipeline = nil;
    g_glm_attention_indexed_decode_split_group8_partial_pipeline = nil;
    g_glm_attention_indexed_decode_split_group8_partial_valid_fullheads_pipeline = nil;
    g_glm_attention_indexed_decode_split_group16_partial_nax_pipeline = nil;
    g_glm_attention_indexed_decode_split_group8_partial_nax_pipeline = nil;
    g_glm_attention_indexed_decode_split_group8_reduce_pipeline = nil;
    g_glm_attention_indexed_decode_split_group8_reduce_lora_pipeline = nil;
    g_glm_attention_indexed_decode_split_group8_reduce16_pipeline = nil;
    g_glm_attention_indexed_decode_split_group8_reduce16_lora_pipeline = nil;
    g_glm_attention_indexed_decode_split_group8_reduce_mtok_pipeline = nil;
    g_glm_attention_indexed_decode_split_group8_reduce16_mtok_pipeline = nil;
    g_glm_attention_value_rows_pipeline = nil;
    for (int i = 0; i < 9; i++) g_glm_attention_value_tile_pipelines[i] = nil;
    g_glm_attention_indexed_batch_pipeline = nil;
    g_glm_attention_indexed_batch_group2_pipeline = nil;
    g_glm_attention_indexed_batch_q2_group4_pipeline = nil;
    g_glm_attention_indexed_batch_group8_pipeline = nil;
    g_glm_attention_indexed_batch_lora_group8_vec_pipeline = nil;
    g_glm_attention_indexed_batch_lora_group8_vec_valid_pipeline = nil;
    g_glm_attention_indexed_batch_lora_group8_vec_valid_fullheads_pipeline = nil;
    g_glm_attention_indexed_batch_lora_group8_vec_causal_pipeline = nil;
    g_glm_attention_indexed_batch_lora_group8_vec_causal_fullheads_pipeline = nil;
    g_glm53_dfly_acorr_block_add_pipeline = nil;
    g_glm53_hc_expand_pre_bf16_p1_pipeline = nil;
    g_glm53_hc_expand_pre_bf16_p2_pipeline = nil;
    g_glm53_moe_q4k_pair_grouped_nr2_pipeline = nil;
    g_glm53_moe_q4k_down_grouped_nr4_pipeline = nil;
    g_glm53_dfly_build_indexed_keys_pipeline = nil;
}

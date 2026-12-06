#include "../ds4_unity.c"
#include "model_header.h"

static void ergo_load_production_shape(void) {
    memset(&g_ds4_shape, 0, sizeof(g_ds4_shape));
    g_ds4_shape.name = "Amazon Ergo";
    g_ds4_shape.family = DS4_MODEL_FAMILY_ERGO;
    g_ds4_shape.variant = DS4_VARIANT_ERGO;
    g_ds4_shape.n_layer = 64u;
    g_ds4_shape.n_embd = 8192u;
    g_ds4_shape.n_head = 64u;
    g_ds4_shape.n_head_kv = 8u;
    g_ds4_shape.n_head_dim = 128u;
    g_ds4_shape.n_value_dim = 128u;
    g_ds4_shape.n_rot = 128u;
    g_ds4_shape.n_swa = 512u;
    g_ds4_shape.n_full_attn_interval = 4u;
    g_ds4_shape.n_leading_dense = 1u;
    g_ds4_shape.n_ff_dense = 32768u;
    g_ds4_shape.n_ff_shared = 8192u;
    g_ds4_shape.n_expert = 256u;
    g_ds4_shape.n_expert_used = 8u;
    g_ds4_shape.n_expert_shared = 1u;
    g_ds4_shape.n_ff_exp = 4096u;
    g_ds4_shape.n_hc = 1u;
    g_ds4_shape.n_vocab = 262144u;
    g_ds4_shape.rms_eps = 1e-12f;
    g_ds4_shape.expert_weight_scale = 2.8284271247461903f;
    g_ds4_shape.rope_freq_base = 1000000.0f;
    g_ds4_shape.rope_scale_factor = 1.0f;
}

int main(int argc, char **argv) {
    const bool prod = argc == 2 && strcmp(argv[1], "--production") == 0;
    if (!prod && argc != 2 && argc != 3) {
        fprintf(stderr, "usage: %s MODEL_OR_HEADER_COPY [ORIGINAL_FILE_BYTES]\n", argv[0]);
        fprintf(stderr, "       %s --production\n", argv[0]);
        return 2;
    }
    printf("{");
    if (prod) {
        ergo_load_production_shape();
        printf("\"shape\":{\"block_count\":64,\"context_length\":1048576,\"embedding_length\":8192,"
               "\"feed_forward_length\":32768,\"leading_dense_block_count\":1,\"expert_count\":256,"
               "\"expert_used_count\":8,\"expert_feed_forward_length\":4096,"
               "\"expert_shared_feed_forward_length\":8192,\"attention.head_count\":64,"
               "\"attention.head_count_kv\":8,\"attention.key_length\":128,"
               "\"attention.sliding_window\":512,\"attention.global_period\":4,\"tokens\":262144}");
    } else {
        ds4_model m;
        model_open_header(&m, argv[1], argc == 3 ? strtoull(argv[2], NULL, 10) : 0);
        config_validate_ergo_model(&m);
        print_shape(&m);
    }
    printf(",\"dims\":{\"EMBD\":%u,\"HEAD\":%u,\"HEAD_KV\":%u,\"HEAD_DIM\":%u,"
           "\"FF_DENSE\":%u,\"FF_SHARED\":%u,\"FF_EXP\":%u,\"EXPERT\":%u,\"USED\":%u,"
           "\"VOCAB\":%u,\"LAYERS\":%u,\"WINDOW\":%u,\"GLOBAL_PERIOD\":%u,\"PREFILL_CAP\":%u,"
           "\"SLIDING\":[",
           (unsigned)DS4_N_EMBD, (unsigned)DS4_N_HEAD, (unsigned)DS4_N_HEAD_KV,
           (unsigned)DS4_N_HEAD_DIM, (unsigned)DS4_N_FF_DENSE, (unsigned)g_ds4_shape.n_ff_shared,
           (unsigned)DS4_N_FF_EXP, (unsigned)DS4_N_EXPERT, (unsigned)DS4_N_EXPERT_USED,
           (unsigned)DS4_N_VOCAB, (unsigned)DS4_N_LAYER, (unsigned)DS4_N_SWA,
           (unsigned)g_ds4_shape.n_full_attn_interval, (unsigned)ERGO_DEFAULT_PREFILL_CAP);
    for (uint32_t il = 0; il < DS4_N_LAYER; il++)
        printf("%s%d", il ? "," : "", ergo_layer_is_sliding(il) ? 1 : 0);
    printf("]},\"grid\":[");
    const uint32_t ctxs[] = {256, 512, 2047, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576};
    const uint32_t ranges[][2] = {{0,63},{0,42},{43,63},{0,31},{32,63},{0,0},{1,1},{0,3},{4,63},{20,45},
                                  {63,63},{0,15},{16,63}};
    int first = 1;
    for (size_t c = 0; c < sizeof(ctxs) / sizeof(*ctxs); c++)
        for (size_t r = 0; r < sizeof(ranges) / sizeof(*ranges); r++) {
            const ds4_context_memory mem = ergo_layers_context(ctxs[c], 0u, ranges[r][0], ranges[r][1]);
            printf("%s[%u,%u,%u,%llu,%llu]", first ? "" : ",", ctxs[c], ranges[r][0], ranges[r][1],
                   (unsigned long long)mem.total_bytes, (unsigned long long)mem.shared_scratch_bytes);
            first = 0;
        }
    printf("]}\n");
    return 0;
}

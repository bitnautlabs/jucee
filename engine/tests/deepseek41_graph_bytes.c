#include "../ds4_unity.c"
#include "model_header.h"
int main(int argc, char **argv) {
    if (argc != 2 && argc != 3) {
        fprintf(stderr, "usage: %s MODEL_OR_HEADER_COPY [ORIGINAL_FILE_BYTES]\n", argv[0]);
        return 2;
    }
    ds4_model m;
    model_open_header(&m, argv[1], argc == 3 ? strtoull(argv[2], NULL, 10) : 0);
    config_validate_model(&m);
    printf("{");
    print_shape(&m);
    printf(",\"dims\":{\"HC\":%u,\"EMBD\":%u,\"TOPK\":%u,\"USED\":%u,\"LORA_Q\":%u,"
           "\"HEAD\":%u,\"HEAD_DIM\":%u,\"IDX_HEAD_DIM\":%u,\"IDX_HEAD\":%u,"
           "\"OUT_GROUP\":%u,\"LORA_O\":%u,\"EXPERT\":%u,\"FF_EXP\":%u,"
           "\"ENGRAM_COLS\":%u,\"ENGRAM_DIM\":%u,\"VOCAB\":%u,\"LAYERS\":%u,"
           "\"GRAPH_STRUCT\":%zu},\"grid\":[",
           (unsigned)DS4_N_HC, (unsigned)DS4_N_EMBD, (unsigned)DS4_N_INDEXER_TOP_K,
           (unsigned)DS4_N_EXPERT_USED, (unsigned)DS4_N_LORA_Q, (unsigned)DS4_N_HEAD,
           (unsigned)DS4_N_HEAD_DIM, (unsigned)DS4_N_INDEXER_HEAD_DIM,
           (unsigned)DS4_N_INDEXER_HEAD, (unsigned)DS4_N_OUT_GROUP, (unsigned)DS4_N_LORA_O,
           (unsigned)DS4_N_EXPERT, (unsigned)DS4_N_FF_EXP, (unsigned)DS4_ENGRAM_COLS,
           (unsigned)DS4_ENGRAM_DIM, (unsigned)DS4_N_VOCAB, (unsigned)DS4_N_LAYER,
           sizeof(ds41_gpu_graph));
    const uint32_t ctxs[] = {256, 4096, 8191, 8192, 16383, 16384, 32768, 65536,
                             131072, 262144, 524288, 1048576};
    const uint32_t ranges[][2] = {{0,39},{0,13},{14,39},{0,1},{2,13},{20,39},{0,19},
                                  {8,19},{1,7},{0,0},{2,7},{8,13},{14,19},{0,20}};
    int first = 1;
    for (size_t c = 0; c < sizeof(ctxs) / sizeof(*ctxs); c++)
        for (size_t r = 0; r < sizeof(ranges) / sizeof(*ranges); r++) {
            printf("%s[%u,%u,%u,%llu,%llu,%llu]", first ? "" : ",", ctxs[c], ranges[r][0], ranges[r][1],
                   (unsigned long long)ds41_graph_slice_bytes(ctxs[c], ranges[r][0], ranges[r][1]),
                   (unsigned long long)ds41_e4m3_bytes(ranges[r][0], ranges[r][1]),
                   (unsigned long long)ds41_workspace_slice_bytes(ctxs[c], ranges[r][0], ranges[r][1]));
            first = 0;
        }
    printf("]}\n");
    return 0;
}

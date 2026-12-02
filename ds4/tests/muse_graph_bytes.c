#include "../ds4_unity.c"
#include "model_header.h"
int main(int argc, char **argv) {
    if (argc != 2 && argc != 3) {
        fprintf(stderr, "usage: %s MODEL_OR_HEADER_COPY [ORIGINAL_FILE_BYTES]\n", argv[0]);
        return 2;
    }
    ds4_model m;
    model_open_header(&m, argv[1], argc == 3 ? strtoull(argv[2], NULL, 10) : 0);
    config_validate_muse_model(&m);
    printf("{");
    print_shape(&m);
    printf(",\"dims\":{\"EMBD\":%u,\"HEAD\":%u,\"HEAD_KV\":%u,\"HEAD_DIM\":%u,\"LATENT\":%u,"
           "\"FF_EXP\":%u,\"EXPERT\":%u,\"USED\":%u,\"VOCAB\":%u,\"LAYERS\":%u,\"WINDOW\":%u,"
           "\"PREFILL_CAP\":%u,\"SLIDING\":[",
           (unsigned)DS4_N_EMBD, (unsigned)DS4_N_HEAD, (unsigned)DS4_N_HEAD_KV, (unsigned)DS4_N_HEAD_DIM,
           (unsigned)DS4_N_MOE_LATENT, (unsigned)DS4_N_FF_EXP, (unsigned)DS4_N_EXPERT,
           (unsigned)DS4_N_EXPERT_USED, (unsigned)DS4_N_VOCAB, (unsigned)DS4_N_LAYER, (unsigned)DS4_N_SWA,
           (unsigned)MUSE_PREFILL_CAP);
    for (uint32_t il = 0; il < DS4_N_LAYER; il++)
        printf("%s%d", il ? "," : "", ds4_muse_layer_is_sliding(il) ? 1 : 0);
    printf("]},\"grid\":[");
    const uint32_t ctxs[] = {256, 2047, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576};
    const uint32_t ranges[][2] = {{0,61},{0,40},{41,61},{0,30},{31,61},{0,0},{1,1},{0,3},{4,61},{20,45},
                                  {61,61},{0,15},{16,61}};
    int first = 1;
    for (size_t c = 0; c < sizeof(ctxs) / sizeof(*ctxs); c++)
        for (size_t r = 0; r < sizeof(ranges) / sizeof(*ranges); r++) {
            const ds4_context_memory mem = muse_layers_context(ctxs[c], ranges[r][0], ranges[r][1]);
            printf("%s[%u,%u,%u,%llu,%llu]", first ? "" : ",", ctxs[c], ranges[r][0], ranges[r][1],
                   (unsigned long long)mem.total_bytes, (unsigned long long)mem.shared_scratch_bytes);
            first = 0;
        }
    printf("]}\n");
    return 0;
}

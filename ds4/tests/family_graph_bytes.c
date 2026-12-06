#include "../ds4_unity.c"
#include "model_header.h"

int main(int argc, char **argv) {
    if (argc < 2 || argc > 5 || argc == 4) {
        fprintf(stderr, "usage: %s MODEL_OR_HEADER_COPY [ORIGINAL_FILE_BYTES "
                        "[DFLASH_DRAFTER_HEADER_COPY DRAFTER_FILE_BYTES]]\n", argv[0]);
        return 2;
    }
    ds4_model m;
    model_open_header(&m, argv[1], argc >= 3 ? strtoull(argv[2], NULL, 10) : 0);
    config_validate_model(&m);
    ds4_str as = {0};
    char arch[64] = "";
    if (model_get_string(&m, "general.architecture", &as))
        snprintf(arch, sizeof(arch), "%.*s", (int)as.len, as.ptr);
    const bool glm = DS4_MODEL_FAMILY == DS4_MODEL_FAMILY_GLM_DSA;
    if (!glm && DS4_MODEL_FAMILY != DS4_MODEL_FAMILY_DEEPSEEK4 && DS4_MODEL_FAMILY != DS4_MODEL_FAMILY_QWEN4_EXP) {
        fprintf(stderr, "%s: %s has its own grid program (deepseek41_graph_bytes, muse_graph_bytes, ergo_graph_bytes)\n", argv[0], arch);
        return 2;
    }
    const uint32_t trunk = DS4_N_LAYER - DS4_N_NEXTN_PREDICT;
    printf("{\"arch\":\"%s\",\"blocks\":%u,", arch, trunk);
    print_shape(&m);
    ds4_model dm;
    ds4_dflash_weights dw;
    memset(&dw, 0, sizeof(dw));
    if (argc == 5) {
        char err[256] = "";
        model_open_header(&dm, argv[3], strtoull(argv[4], NULL, 10));
        if (!glm || !dflash_weights_bind(&dw, &dm, err, sizeof(err))) {
            fprintf(stderr, "%s: %s is no DFlash drafter for this model: %s\n", argv[0], argv[3], err);
            return 2;
        }
        printf(",\"drafter\":{");
        print_shape(&dm);
        printf("}");
    }
#ifdef DS4_HAS_QWEN4_METAL
    const bool qwen = DS4_MODEL_FAMILY == DS4_MODEL_FAMILY_QWEN4_EXP;
    if (qwen) {
        uint64_t sizes[QWEN4_BATCH_SCRATCH_SLOTS], batch = 0;
        qwen4_batch_scratch_sizes(sizes, true, true);
        for (size_t i = 0; i < QWEN4_BATCH_SCRATCH_SLOTS; i++) batch += sizes[i];
        const ds4_tensor *head = model_find_tensor(&m, "output.weight");
        uint64_t base = 0, resident = 0, peak = 0;
        if (head && head->ndim == 2u) {
            const uint64_t V = head->dim[1];
            ds4_vocab v;
            vocab_load(&v, &m);
            const int named[] = { v.im_start_id, v.im_end_id, v.endoftext_id, v.think_start_id,
                                  v.think_end_id, v.tool_call_start_id, v.tool_call_end_id,
                                  v.tool_response_start_id, v.tool_response_end_id };
            base = V < 65536u ? V : 65536u;
            for (size_t i = 0; i < sizeof(named) / sizeof(*named); i++)
                base += named[i] >= 65536 && (uint64_t)named[i] < V;
            vocab_free(&v);
            if (base == V) base = 0;
            if (head->type == DS4_TENSOR_Q8_0 && head->dim[0] % 32u == 0) {
                const uint64_t weight_bytes = base * (head->dim[0] / 32u) * 18u;
                resident = weight_bytes + 2u * base * sizeof(int32_t);
                peak = 2u * weight_bytes + base * sizeof(int32_t);
            }
            printf(",\"qwenDraftHead\":[%u,%" PRIu64 ",%" PRIu64 ",%" PRIu64 "]",
                   head->type, head->dim[0], V, base);
        }
        printf(",\"wideBatch\":%" PRIu64 ",\"wideBatchTables\":[%" PRIu64 ",%" PRIu64 "]"
               ",\"wideShortlist\":[%" PRIu64 ",%" PRIu64 "]",
               batch, sizes[2], sizes[3] + sizes[4], resident, peak);
    }
#endif
    printf(",\"grid\":[");
    const uint32_t ctxs[] = {256, 4095, 4096, 4097, 8192, 16384, 65536, 131072, 262144, 1048576};
    const uint32_t half = trunk / 2;
    const uint32_t ranges[][2] = {{0, trunk - 1}, {0, half - 1}, {half, trunk - 1}, {0, 0}, {3, 7},
                                  {trunk - 5, trunk - 1}, {1, trunk - 2}};
    int first = 1;
    for (size_t c = 0; c < sizeof(ctxs) / sizeof(*ctxs); c++)
        for (size_t r = 0; r < sizeof(ranges) / sizeof(*ranges); r++) {
            const uint32_t ctx = ctxs[c], a = ranges[r][0], b = ranges[r][1];
            ds4_context_memory mem;
            if (glm) {
                const uint32_t work = glm_graph_full_attention_cap(ctx, false);
                mem = glm_graph_context_memory_estimate_for_compact_cap_slice(
                    ctx, work, glm_graph_compact_cache_initial_cap(ctx, work), false, a, b);
            } else {
                mem = g_ds4_family->memory.graph_context(ctx, 0, false);
            }
            const uint64_t mtp = ds4_model_is_glm53() && a == 0 && b == trunk - 1 ?
                glm_engine_mtp_session_bytes(&mem) + glm_engine_mtp_prime_rows_bytes() : 0;
            const uint64_t dflash = dw.ready && b == trunk - 1 ? glm_dflash_stage_bytes(&dw, a, b) : 0;
            printf("%s[%u,%u,%u,%llu,%llu,%llu,%llu,%llu", first ? "" : ",", ctx, a, b,
                   (unsigned long long)(mem.raw_bytes + mem.compressed_bytes),
                   (unsigned long long)mem.scratch_bytes,
                   (unsigned long long)mem.shared_scratch_bytes,
                   (unsigned long long)mtp,
                   (unsigned long long)dflash);
#ifdef DS4_HAS_QWEN4_METAL
            if (qwen) {
                const uint64_t frontier = a == 0 && b == trunk - 1 ? qwen4_mtp_frontier_bytes() *
                    (1u + DS4_QWEN4_MTP_REWIND_ROWS +
                     (ctx >= DS4_QWEN4_PREFILL_SNAP_MIN_POS ? DS4_QWEN4_PREFILL_SNAP_RING_MAX : 0u)) : 0;
                const ds4_qwen4_gpu_graph cold = { .cap_tokens = mem.prefill_cap };
                const uint64_t prime = frontier ? qwen4_graph_mtp_prime_one_bytes(&cold) : 0;
                printf(",%" PRIu64 ",%" PRIu64, frontier, prime);
            }
#endif
            putchar(']');
            first = 0;
        }
    printf("]}\n");
    return 0;
}

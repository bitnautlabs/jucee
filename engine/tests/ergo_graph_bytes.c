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

static int ergo_stream_cache_check(void) {
    const uint32_t NE = DS4_N_EXPERT;
    const uint32_t exp_count = 4u, nslots = 12u, main_cap = 4u, bank_slots = 8u;
    const uint32_t il = 1u, first = nslots - 2u * exp_count + (il % 2u) * exp_count;
    const uint64_t up_bytes = 4u, down_bytes = 8u;
    ds4_ergo_workspace ws;
    memset(&ws, 0, sizeof(ws));
    ergo_io *io = &ws.io;
    ws.streaming = true;
    ws.nslots = nslots;
    ws.main_cap = main_cap;
    ws.bank_slots = bank_slots;
    ws.epoch = 10u;
    ws.directory = malloc((size_t)DS4_N_LAYER * NE * sizeof(*ws.directory));
    io->slots = calloc(nslots, sizeof(*io->slots));
    io->jobs = calloc(NE, sizeof(*io->jobs));
    io->done = calloc(NE, sizeof(*io->done));
    uint8_t *main_up = calloc(main_cap, up_bytes);
    uint8_t *main_down = calloc(main_cap, down_bytes);
    uint8_t *bank_up = calloc(exp_count, up_bytes);
    uint8_t *bank_down = calloc(exp_count, down_bytes);
    bool ok = ws.directory && io->slots && io->jobs && io->done && main_up && main_down &&
              bank_up && bank_down;
    if (ok) {
        memset(ws.directory, -1, (size_t)DS4_N_LAYER * NE * sizeof(*ws.directory));
        pthread_mutex_init(&io->lock, NULL);
        pthread_cond_init(&io->work, NULL);
        pthread_cond_init(&io->finished, NULL);
        io->up_bytes = up_bytes;
        io->down_bytes = down_bytes;
        for (uint32_t k = 0; k < main_cap; k++) {
            ergo_slot *s = &io->slots[k];
            s->key = -1;
            s->up = (ds4_gpu_tensor *)(void *)(uintptr_t)(k + 1u);
            s->down = s->up;
            s->up_ptr = main_up + (size_t)k * up_bytes;
            s->down_ptr = main_down + (size_t)k * down_bytes;
        }
        for (uint32_t i = 0; i < exp_count; i++) {
            ergo_slot *s = &io->slots[first + i];
            s->key = -1;
            s->up_ptr = bank_up + (size_t)i * up_bytes;
            s->down_ptr = bank_down + (size_t)i * down_bytes;
        }
        const uint32_t key0 = il * NE, key2 = il * NE + 2u;
        for (uint32_t i = 0; i < exp_count; i++) {
            memset(main_up + (size_t)i * up_bytes, 0xa0u + i, up_bytes);
            memset(main_down + (size_t)i * down_bytes, 0xb0u + i, down_bytes);
        }
        io->slots[0].key = (int)key0;
        ws.directory[key0] = 0;
        io->slots[2].key = (int)key2;
        ws.directory[key2] = 2;
        ds4_tensor up = { .abs_offset = 10000u }, down = { .abs_offset = 20000u };
        ds4_layer_weights lw;
        memset(&lw, 0, sizeof(lw));
        lw.ffn_up_exps = &up;
        lw.ffn_down_exps = &down;
        ok = ergo_stage_layer(&ws, &lw, il, 0u, exp_count) &&
             ws.stage_hits == 2u && ws.stage_misses == 2u &&
             io->end == 2u && io->jobs[0].pairs == 1u && io->jobs[1].pairs == 1u &&
             io->jobs[0].up_off == up.abs_offset + (uint64_t)1u * up_bytes &&
             io->jobs[1].up_off == up.abs_offset + (uint64_t)3u * up_bytes &&
             ws.read_bytes == 2u * (up_bytes + down_bytes) && ws.staged_reads == 2u &&
             io->slots[0].key == (int)key0 && io->slots[2].key == (int)key2 &&
             ws.directory[key0] == 0 && ws.directory[key2] == 2 &&
             ws.directory[il * NE + 1u] == -1 && ws.directory[il * NE + 3u] == -1 &&
             io->slots[first].key == -1 && io->slots[first + 2u].key == -1 &&
             io->slots[first + 1u].key == (int)(il * NE + 1u) &&
             io->slots[first + 3u].key == (int)(il * NE + 3u) &&
             memcmp(io->slots[first].up_ptr, main_up, up_bytes) == 0 &&
             memcmp(io->slots[first + 2u].down_ptr, main_down + 2u * down_bytes, down_bytes) == 0 &&
             io->slots[0].age == 11u && io->slots[2].age == 11u;
        if (ok) ok = ergo_promote_staged(&ws, il, exp_count) &&
                     ws.directory[il * NE + 1u] >= 0 && ws.directory[il * NE + 3u] >= 0 &&
                     io->slots[first + 1u].key == -1 && io->slots[first + 3u].key == -1 &&
                     memcmp(io->slots[ws.directory[il * NE + 1u]].up_ptr,
                            bank_up + up_bytes, up_bytes) == 0;
        const uint64_t reads_after = ws.read_bytes;
        if (ok) ok = ergo_stage_layer(&ws, &lw, il, 0u, exp_count) &&
                     ws.stage_hits == 4u && ws.stage_misses == 0u && io->end == 0u &&
                     ws.read_bytes == reads_after;
        if (ok) {
            const uint32_t extra = il * NE + 5u;
            io->slots[first].key = (int)extra;
            ws.epoch = 12u;
            ok = ergo_promote_staged(&ws, il, exp_count) &&
                 ws.directory[extra] == -1 && io->slots[first].key == (int)extra;
        }
        pthread_cond_destroy(&io->finished);
        pthread_cond_destroy(&io->work);
        pthread_mutex_destroy(&io->lock);
    }
    free(main_up); free(main_down); free(bank_up); free(bank_down);
    free(ws.directory); free(io->slots); free(io->jobs); free(io->done);
    if (!ok) fprintf(stderr, "ergo stream cache unit check failed\n");
    return ok;
}

int main(int argc, char **argv) {
    if (argc == 2 && strcmp(argv[1], "--stream-cache") == 0) {
        ergo_load_production_shape();
        return ergo_stream_cache_check() ? 0 : 1;
    }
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

#include "../ds4_unity.c"
#include "model_header.h"
#include <sys/wait.h>

static const char *const hy4_dfly2_unread[] = { "confidence_head.weight", "confidence_head.bias" };

static int same_dims(const ds4_tensor *a, const ds4_tensor *b) {
    if (a->ndim != b->ndim) return 0;
    for (uint32_t i = 0; i < a->ndim; i++)
        if (a->dim[i] != b->dim[i]) return 0;
    return 1;
}

static int check_like_target(const ds4_model *target, uint32_t il, const char *suffix, const ds4_tensor *draft) {
    char name[96];
    snprintf(name, sizeof(name), "blk.%u.%s", il, suffix);
    const ds4_tensor *t = model_find_tensor(target, name);
    if (t && same_dims(t, draft)) return 0;
    fprintf(stderr, "FAIL %s: the drafter's tensor is not shaped like target layer %u's %s\n",
            suffix, il, t ? "tensor" : "missing tensor");
    return 1;
}

static int check_head_projection_rows(void) {
    ds4_tensor k = {
        .name = {.ptr = "attn_k_b.weight", .len = sizeof("attn_k_b.weight") - 1},
        .ndim = 3, .dim = {HY4_N_KEY_MLA, HY4_N_KV_LORA, HY4_N_HEAD},
    };
    ds4_tensor v = {
        .name = {.ptr = "attn_v_b.weight", .len = sizeof("attn_v_b.weight") - 1},
        .ndim = 3, .dim = {HY4_N_KV_LORA, HY4_N_VALUE_MLA, HY4_N_HEAD},
    };
    const uint32_t short_row_types[] = {DS4_TENSOR_Q8_0, DS4_TENSOR_F16, DS4_TENSOR_BF16, DS4_TENSOR_F32};
    for (size_t i = 0; i < sizeof(short_row_types) / sizeof(short_row_types[0]); i++) {
        k.type = v.type = short_row_types[i];
        hy4_expect_head_projection(&k, HY4_N_KEY_MLA, HY4_N_KV_LORA, HY4_N_HEAD);
        hy4_expect_head_projection(&v, HY4_N_KV_LORA, HY4_N_VALUE_MLA, HY4_N_HEAD);
    }
    const uint32_t k_block_types[] = {DS4_TENSOR_Q4_K, DS4_TENSOR_Q5_K, DS4_TENSOR_Q6_K};
    for (size_t i = 0; i < sizeof(k_block_types) / sizeof(k_block_types[0]); i++) {
        k.type = v.type = k_block_types[i];
        hy4_expect_head_projection(&v, HY4_N_KV_LORA, HY4_N_VALUE_MLA, HY4_N_HEAD);
        pid_t pid = fork();
        if (pid == 0) {
            hy4_expect_head_projection(&k, HY4_N_KEY_MLA, HY4_N_KV_LORA, HY4_N_HEAD);
            _exit(0);
        }
        int status;
        if (pid < 0 || waitpid(pid, &status, 0) != pid || !WIFEXITED(status) || WEXITSTATUS(status) != 1) {
            fprintf(stderr, "FAIL head layout: expected rejection for a %s key row\n", tensor_type_name(k.type));
            return 1;
        }
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 3 && argc != 4) {
        fprintf(stderr, "usage: %s HY4_MODEL_OR_HEADER_COPY DFLY2_GGUF [ORIGINAL_MODEL_BYTES]\n", argv[0]);
        return 2;
    }
    if (check_head_projection_rows()) return 1;
    ds4_engine *e = calloc(1, sizeof(*e));
    if (!e) return 1;
    model_open_header(&e->model, argv[1], argc == 4 ? strtoull(argv[3], NULL, 10) : 0);
    config_validate_model(&e->model);
    if (g_ds4_family != &ds4_family_hy4) {
        fprintf(stderr, "FAIL target: %s is not an HY4-Flash model\n", argv[1]);
        return 1;
    }
    model_open_header(&e->mtp_model, argv[2], 0);
    e->backend = DS4_BACKEND_METAL;
    char what[256] = "";
    if (!g_ds4_family->drafter.bind(e, what, sizeof(what))) {
        fprintf(stderr, "FAIL bind: %s\n", what);
        return 1;
    }
    const hy4_dfly_weights *w = &g_hy4_dfly;
    const ds4_tensor *bound[HY4_DFLY_LAYERS * 16u + 9u];
    uint32_t n = 0, failures = 0;
    for (uint32_t i = 0; i < HY4_DFLY_LAYERS; i++) {
        const hy4_dfly_layer *l = &w->layer[i];
        const ds4_tensor *layer[] = {
            l->attn_norm, l->q_a, l->q_a_norm, l->q_b, l->kv_a, l->kv_a_norm, l->k_b, l->v_b, l->sinks, l->gate,
            l->out, l->post_norm, l->ffn_norm, l->ffn_gate, l->ffn_up, l->ffn_down,
        };
        for (size_t k = 0; k < sizeof(layer) / sizeof(layer[0]); k++) bound[n++] = layer[k];
        const uint32_t il = w->kv_layer[i];
        failures += check_like_target(&e->model, il, "attn_q_a.weight", l->q_a);
        failures += check_like_target(&e->model, il, "attn_q_b.weight", l->q_b);
        failures += check_like_target(&e->model, il, "attn_kv_a_mqa.weight", l->kv_a);
        failures += check_like_target(&e->model, il, "attn_k_b.weight", l->k_b);
        failures += check_like_target(&e->model, il, "attn_v_b.weight", l->v_b);
        failures += check_like_target(&e->model, il, "attn_sinks.weight", l->sinks);
        failures += check_like_target(&e->model, il, "attn_gate.weight", l->gate);
        failures += check_like_target(&e->model, il, "attn_output.weight", l->out);
    }
    const ds4_tensor *globals[] = {
        w->output_norm, w->fuse_enorm, w->fuse_hnorm, w->fuse_proj,
        w->fix_hnorm, w->fix_enorm, w->fix_gate, w->fix_up, w->fix_down,
    };
    for (size_t k = 0; k < sizeof(globals) / sizeof(globals[0]); k++) bound[n++] = globals[k];
    for (uint32_t a = 0; a < n; a++)
        for (uint32_t b = a + 1u; b < n; b++)
            if (bound[a] == bound[b]) {
                fprintf(stderr, "FAIL bind: %.*s is bound twice\n", (int)bound[a]->name.len, bound[a]->name.ptr);
                failures++;
            }
    uint32_t unread = 0;
    for (uint64_t t = 0; t < e->mtp_model.n_tensors; t++) {
        const ds4_tensor *x = &e->mtp_model.tensors[t];
        bool read = false;
        for (uint32_t k = 0; k < n && !read; k++) read = bound[k] == x;
        for (size_t k = 0; k < sizeof(hy4_dfly2_unread) / sizeof(hy4_dfly2_unread[0]) && !read; k++)
            if (ds4_streq(x->name, hy4_dfly2_unread[k])) {
                read = true;
                unread++;
            }
        if (!read) {
            fprintf(stderr, "FAIL file: %.*s is in the drafter but the engine does not bind it\n",
                    (int)x->name.len, x->name.ptr);
            failures++;
        }
    }
    if (e->mtp_model.n_tensors != (uint64_t)n + unread) {
        fprintf(stderr, "FAIL file: %llu tensors, the engine binds %u and leaves %u\n",
                (unsigned long long)e->mtp_model.n_tensors, n, unread);
        failures++;
    }
    printf("{\"drafter\":\"%s\",\"bound\":%u,\"unread\":%u,\"tensors\":%llu,\"block\":%u,\"mask\":%u,"
           "\"index_layers\":[%u,%u,%u,%u,%u],\"failures\":%u}\n",
           what, n, unread, (unsigned long long)e->mtp_model.n_tensors, w->block, w->mask,
           w->index_layer[0], w->index_layer[1], w->index_layer[2], w->index_layer[3], w->index_layer[4], failures);
    fflush(stdout);
    return failures ? 1 : 0;
}

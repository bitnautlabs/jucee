#include "ds4_unity.c"

#include <stdio.h>
#include <stdlib.h>

static int g_failures = 0;

static void check(bool ok, const char *family, const char *what) {
    if (!ok) {
        fprintf(stderr, "FAIL test_family_contract: %s: %s\n", family, what);
        g_failures++;
    }
}

static bool is_active_arch(const char *arch) {
    return strcmp(arch, "deepseek4") != 0
        && strcmp(arch, "glm-dsa") != 0
        && strcmp(arch, "qwen35") != 0
        && strcmp(arch, "qwen35moe") != 0;
}

static bool is_promoted_release_arch(const char *arch) {
    return strcmp(arch, "deepseek41") == 0
        || strcmp(arch, "glm5-next") == 0
        || strcmp(arch, "qwen4exp") == 0
        || strcmp(arch, "muse-spark") == 0
        || strcmp(arch, "hy_v4_flash") == 0
        || strcmp(arch, "mistral5") == 0;
}

static void check_family(const char *arch, const ds4_family_ops *ops) {
    const char *label = (ops && ops->name) ? ops->name : arch;
    check(ops != NULL, arch, "family ops table is non-NULL");
    if (!ops) return;
    check(ops->name != NULL && ops->name[0] != '\0', arch, "ops->name is non-empty");
    check(ops->load.validate_config != NULL, label, "load.validate_config is set");
    if (ops->load.draft_only) return;

    check(ops->decode != NULL, label, "decode hook is set");
    check(ops->prefill != NULL, label, "prefill hook is set");
    check(ops->release != NULL, label, "release hook is set");
    check(ops->weights.bind_layer != NULL, label, "weights.bind_layer is set");
    check(ops->weights.layer_has_required != NULL, label, "weights.layer_has_required is set");
    check(ops->weights.validate_layout != NULL, label, "weights.validate_layout is set");

    const bool has_stage_save = ops->stage.save_payload != NULL;
    const bool has_stage_load = ops->stage.load_payload != NULL;
    check(has_stage_save == has_stage_load, label, "stage.save_payload paired with stage.load_payload");
    if (has_stage_save) {
        check(ops->stage.payload_bytes != NULL, label, "stage.payload_bytes paired with save_payload");
    }
    if (ops->stage.payload_shape != NULL) {
        check(ops->stage.payload_shape->tag != 0, label, "stage.payload_shape->tag is non-zero");
        check(ops->stage.payload_shape->layers_bytes != NULL, label, "stage.payload_shape->layers_bytes is set");
        check(ops->stage.payload_shape->header != NULL, label, "stage.payload_shape->header is set");
        check(ops->stage.payload_shape->header_ok != NULL, label, "stage.payload_shape->header_ok is set");
    }

    const bool has_sess_save = ops->session.save_payload != NULL;
    const bool has_sess_load = ops->session.load_payload != NULL;
    check(has_sess_save == has_sess_load, label, "session.save_payload paired with session.load_payload");
    if (has_sess_save) {
        check(ops->session.payload_bytes != NULL, label, "session.payload_bytes paired with save_payload");
    }
    if (ops->session.rewinds) {
        check(ops->session.rewind_state != NULL, label, "session.rewinds requires session.rewind_state");
    }

    if (is_active_arch(arch)) {
        check(ops->tp.coherent_gates, label, "active family sets tp.coherent_gates = true");
        check(ops->tp.bind != NULL, label, "active family implements tp.bind for distributed TP (N >= 2)");
        check(ops->batch.encode != NULL, label, "active family implements batch.encode for native batching");
        check(ops->batch.read_logits != NULL, label, "active family implements batch.read_logits for native batching");
        check(ops->verify != NULL, label, "active family implements verify hook for speculative decoding");
        check(ops->spec.argmax_cycle != NULL, label, "active family implements spec.argmax_cycle");
        check(ops->memory.graph_context != NULL, label, "active family implements memory.graph_context for planner sizing");
        check(ops->stage.eval != NULL, label, "active family implements stage.eval for pipeline/co-prefill");
        check(has_stage_save && has_stage_load, label, "active family implements pipeline stage checkpoint save/load");
        check(has_sess_save && has_sess_load, label, "active family implements session checkpoint save/load");
    }
    if (is_promoted_release_arch(arch)) {
        check(ops->tp.lockstep_min_rows != NULL, label, "release family implements tp.lockstep_min_rows");
    }
}

int main(void) {
    const size_t n = sizeof(ds4_families) / sizeof(ds4_families[0]);
    uint32_t seen_tags[32];
    const ds4_family_ops *seen_ops[32];
    size_t n_tags = 0;

    check_family("deepseek4", &ds4_family_deepseek4);
    for (size_t i = 0; i < n; i++) {
        const ds4_family_ops *ops = ds4_families[i].ops;
        check_family(ds4_families[i].architecture, ops);
        if (ops && ops->stage.payload_shape) {
            bool same_ops = false;
            for (size_t j = 0; j < n_tags; j++) {
                if (seen_ops[j] == ops) {
                    same_ops = true;
                    break;
                }
                if (seen_tags[j] == ops->stage.payload_shape->tag) {
                    check(false, ops->name, "stage.payload_shape->tag collides with another family");
                }
            }
            if (!same_ops && n_tags < 32) {
                seen_tags[n_tags] = ops->stage.payload_shape->tag;
                seen_ops[n_tags] = ops;
                n_tags++;
            }
        }
    }

    if (g_failures) {
        fprintf(stderr, "test_family_contract: %d failure(s)\n", g_failures);
        return 1;
    }
    printf("test_family_contract: ok (%zu registered architectures + default)\n", n);
    return 0;
}

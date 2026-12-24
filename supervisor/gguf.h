#ifndef DS4_SUPERVISOR_GGUF_H
#define DS4_SUPERVISOR_GGUF_H

#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#define GGUF_HY4_ARCH "hy4"
#define GGUF_HY4_LEGACY_ARCH "hy_v4_flash"

static inline const char *gguf_arch_family(const char *arch) {
    return arch && strcmp(arch, GGUF_HY4_ARCH) == 0 ? GGUF_HY4_LEGACY_ARCH : arch;
}

static inline bool gguf_arch_is_hy4(const char *arch) {
    return arch && strcmp(gguf_arch_family(arch), GGUF_HY4_LEGACY_ARCH) == 0;
}

static inline bool gguf_arch_supported(const char *arch) {
    if (!arch || !arch[0]) return false;
    return strcmp(arch, "deepseek4") == 0
        || strcmp(arch, "deepseek41") == 0
        || strcmp(arch, "glm-dsa") == 0
        || strcmp(arch, "glm5-next") == 0
        || strcmp(arch, "qwen4exp") == 0
        || strcmp(arch, "muse-spark") == 0
        || strcmp(arch, "qwen35") == 0
        || strcmp(arch, "ergo") == 0
        || strcmp(arch, "mistral5") == 0
        || gguf_arch_is_hy4(arch);
}

typedef struct {
    bool readable;
    char arch[64];
    char name[128];
    uint32_t block_count;
    uint32_t context_length;
    uint64_t tensor_count;
    uint64_t file_bytes;
    uint64_t data_start;
    uint64_t resident_bytes;
    uint64_t disk_only_bytes;
    uint64_t expert_bytes;
    uint64_t ergo_attn_bytes, ergo_ffn_dense_bytes, ergo_ffn_shared_bytes;
    uint32_t expert_count;
    uint32_t expert_used_count;
    uint32_t expert_type;
    uint64_t parameter_count;
    uint64_t active_parameter_count;
    uint32_t dspark_stages, dspark_block, dspark_markov, dspark_targets;
#define GGUF_DSPARK_MAX_TARGETS 8
    uint32_t dspark_capture[GGUF_DSPARK_MAX_TARGETS];
    float dflash_rms_epsilon, dflash_rope_base;
#define GGUF_STREAM_EMBED (-1)
#define GGUF_STREAM_HEAD (-2)
#define GGUF_STREAM_NEXTN (-4)
#define GGUF_MAX_STREAM_SHARED_PAGES 512
#define GGUF_MAX_STREAM_PAGE_GROUPS 8
#define GGUF_MAX_LAYERS 256
    uint32_t expert_slot_layers;
    uint64_t expert_slot_bytes[GGUF_MAX_LAYERS];
    uint32_t expert_resident_layers;
    bool expert_resident[GGUF_MAX_LAYERS];
    bool layers_measured;
    uint64_t layer_bytes[GGUF_MAX_LAYERS];
    uint64_t embed_bytes;
    uint64_t head_bytes;
    uint64_t embed_head_overlap_bytes;
    bool embed_head_overlap_known;
    uint64_t layer_payload_min[GGUF_MAX_LAYERS];
    bool stream_measured;
    bool stream_tied_head;
    uint16_t stream_shared_pages;
    struct { uint8_t count; int16_t group[GGUF_MAX_STREAM_PAGE_GROUPS]; } stream_shared[GGUF_MAX_STREAM_SHARED_PAGES];
    uint64_t layer_stream_bytes[GGUF_MAX_LAYERS];
    uint64_t layer_narrow_bytes[GGUF_MAX_LAYERS];
    uint64_t layer_expert_bytes[GGUF_MAX_LAYERS];
    uint64_t stream_embed_bytes, stream_head_bytes, stream_nextn_bytes;
    uint64_t embed_payload_bytes, head_payload_min;
    uint64_t qwen_output_dims[2];
    uint32_t qwen_output_type, qwen_base_rows;
    bool ds4_family;
    int8_t vision_sidecar;
    bool hy4_shape_preferred;
#define GGUF_SHAPE_KEYS 192
#define GGUF_SHAPE_ARRAYS 16
    uint32_t shape_count;
    struct { char key[96]; int64_t value; } shape[GGUF_SHAPE_KEYS];
    uint32_t shape_array_count;
    struct { char key[96]; uint32_t count; int64_t value[GGUF_MAX_LAYERS]; } shape_array[GGUF_SHAPE_ARRAYS];
    uint64_t token_count;
    char detail[128];
} gguf_header;

void gguf_read(const char *path, gguf_header *out);
const char *gguf_hy4_shape_name(const gguf_header *g, const char *key);
void gguf_proof_read(int fd, gguf_header *out);

#endif

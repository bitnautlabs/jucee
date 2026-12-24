#ifndef DS4_INTERNAL_H
#define DS4_INTERNAL_H

#include <errno.h>
#include <fcntl.h>
#include <float.h>
#include <inttypes.h>
#include <ctype.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <signal.h>
#include <stdbool.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <limits.h>
#include <string.h>
#include <strings.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#if defined(__APPLE__)
#include <dispatch/dispatch.h>
#include <sys/sysctl.h>
#endif
#include <stdarg.h>
#include <time.h>
#include <unistd.h>

#include "ds4.h"
#include "ds4_model_access.h"
#include "ds4_qwen_config.h"

#define DS4_SESSION_BATCH_ROWS 16u
#include "ds4_tool_text.h"
#include "ds4_distributed.h"
#include "ds4_image.h"
#include "ds4_engram.h"
#include "ds4_status.h"
#include "ds4_tp.h"
#include "core/ds4_core_rows_follow.h"
#include "core/ds4_core_decode_follow.h"
#if !defined(DS4_NO_GPU) && !defined(DS4_ROCM_BUILD)
#define DS4_HAS_DEEPSEEK41_GPU 1
#define DS4_HAS_QWEN4_GPU 1
#define DS4_HAS_MISTRAL5_GPU 1
#ifdef __APPLE__
#define DS4_HAS_QWEN4_METAL 1
#endif
#endif
#include "ds4_layer_pack.h"
#include "ds4_gpu_mgpu.h"

#define DS4_CUDA_TP_PEER_TMP_BYTES \
    ((uint64_t)DS4_N_EXPERT_USED * DS4_N_EMBD * sizeof(float) + 128u)
#ifndef DS4_NO_GPU
#include "ds4_gpu.h"
#endif
#if defined(__ARM_NEON)
#include <arm_neon.h>
#include "core/ds4_core_commit.h"
#endif
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
typedef struct {
    ds4_gpu_tensor *dirs;
    float attn_scale, ffn_scale;
} ds4_steering;
#define DS4_NEG_INF (-1.0e30f)
#define DS4_POS_INF ( 1.0e30f)
#define DS4_DEFAULT_RMS_EPS ( 1.0e-6f)
#define DS4_DEFAULT_HC_EPS  ( 1.0e-6f)
#define DS4_DEFAULT_SWIGLU_CLAMP_EXP    (10.0f)
#define DS4_DEFAULT_ROPE_FREQ_BASE      (10000.0f)
#define DS4_DEFAULT_ROPE_SCALE_FACTOR   (16.0f)
#define DS4_DEFAULT_ROPE_YARN_BETA_FAST (32.0f)
#define DS4_DEFAULT_ROPE_YARN_BETA_SLOW (1.0f)
#define DS4_DEFAULT_COMPRESS_ROPE_FREQ_BASE (160000.0f)
#define DS4_DEFAULT_ROPE_ORIG_CTX       UINT64_C(65536)

#define DS4_THINK_MAX_MIN_CONTEXT 393216u

enum {
    DS4_MAX_LAYER            = 79,
    DS4_MAX_EMBD             = 8192,
    DS4_MAX_VOCAB            = 262144,
    DS4_MAX_HEAD             = 128,
    DS4_MAX_HEAD_KV          = 16,
    DS4_MAX_HEAD_DIM         = 576,
    DS4_MAX_VALUE_DIM        = 512,
    DS4_MAX_ROT              = 64,
    DS4_MAX_OUT_GROUP        = 16,
    DS4_MAX_LORA_Q           = 2048,
    DS4_MAX_LORA_O           = 1024,
    DS4_MAX_EXPERT           = 512,
    DS4_MAX_EXPERT_USED      = 16,
    DS4_MAX_EXPERT_SHARED    = 1,
    DS4_MAX_FF_EXP           = 4096,
    DS4_MAX_HASH_LAYER       = 3,
    DS4_MAX_SWA              = 2048,
    DS4_MAX_INDEXER_HEAD     = 64,
    DS4_MAX_INDEXER_HEAD_DIM = 128,
    DS4_MAX_INDEXER_TOP_K    = 2048,
    DS4_MAX_HC               = 4,
    DS4_MAX_HC_SINKHORN_ITER = 20,
    DS4_MAX_KDA_HEAD         = 64,
    DS4_MAX_KDA_HEAD_DIM     = 128,
    DS4_MAX_KDA_CONV         = 4,
    DS4_MAX_PLE_NGRAM        = 8,
    DS4_MAX_PLE_HEADS        = 64,
};

typedef enum {
    DS4_MODEL_FAMILY_DEEPSEEK4 = 0,
    DS4_MODEL_FAMILY_GLM_DSA   = 1,
    DS4_MODEL_FAMILY_DEEPSEEK41 = 2,
    DS4_MODEL_FAMILY_QWEN4_EXP = 3,
    DS4_MODEL_FAMILY_MUSE_SPARK = 4,
    DS4_MODEL_FAMILY_HY4 = 5,
    DS4_MODEL_FAMILY_ERGO = 6,
    DS4_MODEL_FAMILY_MISTRAL5 = 7,
} ds4_model_family;

typedef enum {
    DS4_VARIANT_FLASH = 0,
    DS4_VARIANT_PRO   = 1,
    DS4_VARIANT_GLM52 = 2,
    DS4_VARIANT_GLM53 = 3,
    DS4_VARIANT_FLASH41 = 4,
    DS4_VARIANT_QWEN4_EXP = 5,
    DS4_VARIANT_QWEN4_MINI = 6,
    DS4_VARIANT_MUSE_SPARK_OPEN = 7,
    DS4_VARIANT_HY4 = 8,
    DS4_VARIANT_ERGO = 9,
    DS4_VARIANT_MISTRAL5 = 10,
} ds4_variant;

typedef struct {
    const char *name;
    ds4_model_family family;
    ds4_variant variant;
    uint32_t n_layer;
    uint32_t n_embd;
    uint32_t n_vocab;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t n_head_dim;
    uint32_t n_value_dim;
    uint32_t n_rot;
    uint32_t n_out_group;
    uint32_t n_lora_q;
    uint32_t n_lora_o;
    uint32_t n_expert;
    uint32_t n_expert_used;
    uint32_t n_expert_shared;
    uint32_t n_ff_exp;
    uint32_t n_ff_dense;
    uint32_t n_ff_shared;
    uint32_t n_hash_layer;
    uint32_t n_swa;
    uint32_t n_indexer_head;
    uint32_t n_indexer_head_dim;
    uint32_t n_indexer_top_k;
    uint32_t n_hc;
    uint32_t n_hc_sinkhorn_iter;
    uint32_t n_nextn_predict;
    uint32_t n_leading_dense;
    uint32_t n_kv_lora;
    uint32_t n_key_mla;
    uint32_t n_value_mla;
    uint32_t n_kda_head;
    uint32_t n_kda_head_dim;
    uint32_t n_kda_conv;
    uint32_t n_hc_lowrank;
    uint32_t n_lin_k_head;
    uint32_t n_lin_v_head;
    uint32_t n_lin_head_dim;
    uint32_t n_lin_conv;
    uint32_t n_full_attn_interval;
    uint32_t n_ple_layer;
    uint32_t n_ple_ngram;
    uint32_t n_ple_heads_per_ngram;
    uint32_t n_ple_conv;
    uint32_t n_ple_head_dim;
    int32_t ple_eos_id;
    float rms_eps;
    float hc_eps;
    float expert_weight_scale;
    float swiglu_clamp_exp;
    float rope_freq_base;
    float rope_scale_factor;
    float rope_yarn_beta_fast;
    float rope_yarn_beta_slow;
    float compress_rope_freq_base;
    float kda_gate_lower_bound;
    uint64_t rope_orig_ctx;
    uint32_t n_moe_latent;
    float post_norm_eps;
    float logit_scale;
    float logit_softcap;
} ds4_shape;

#define DS4_MODEL_SHAPE_NAME          (g_ds4_shape.name)
#define DS4_MODEL_FAMILY              (g_ds4_shape.family)
#define DS4_MODEL_VARIANT             (g_ds4_shape.variant)
#define DS4_N_LAYER                   (g_ds4_shape.n_layer)
#define DS4_N_EMBD                    (g_ds4_shape.n_embd)
#define DS4_N_VOCAB                   (g_ds4_shape.n_vocab)
#define DS4_N_HEAD                    (g_ds4_shape.n_head)
#define DS4_N_HEAD_KV                 (g_ds4_shape.n_head_kv)
#define DS4_N_HEAD_DIM                (g_ds4_shape.n_head_dim)
#define DS4_N_VALUE_DIM               (g_ds4_shape.n_value_dim)
#define DS4_N_ROT                     (g_ds4_shape.n_rot)
#define DS4_N_OUT_GROUP               (g_ds4_shape.n_out_group)
#define DS4_N_LORA_Q                  (g_ds4_shape.n_lora_q)
#define DS4_N_LORA_O                  (g_ds4_shape.n_lora_o)
#define DS4_N_EXPERT                  (g_ds4_shape.n_expert)
#define DS4_N_EXPERT_USED             (g_ds4_shape.n_expert_used)
#define DS4_N_EXPERT_SHARED           (g_ds4_shape.n_expert_shared)
#define DS4_N_FF_EXP                  (g_ds4_shape.n_ff_exp)
#define DS4_N_FF_DENSE                (g_ds4_shape.n_ff_dense)
#define DS4_N_HASH_LAYER              (g_ds4_shape.n_hash_layer)
#define DS4_N_SWA                     (g_ds4_shape.n_swa)
#define DS4_N_MOE_LATENT              (g_ds4_shape.n_moe_latent)
#define DS4_N_INDEXER_HEAD            (g_ds4_shape.n_indexer_head)
#define DS4_N_INDEXER_HEAD_DIM        (g_ds4_shape.n_indexer_head_dim)
#define DS4_N_INDEXER_TOP_K           (g_ds4_shape.n_indexer_top_k)
#define DS4_N_HC                      (g_ds4_shape.n_hc)
#define DS4_N_HC_SINKHORN_ITER        (g_ds4_shape.n_hc_sinkhorn_iter)
#define DS4_N_NEXTN_PREDICT           (g_ds4_shape.n_nextn_predict)
#define DS4_N_LEADING_DENSE           (g_ds4_shape.n_leading_dense)
#define DS4_N_KV_LORA                 (g_ds4_shape.n_kv_lora)
#define DS4_N_KEY_MLA                 (g_ds4_shape.n_key_mla)
#define DS4_N_VALUE_MLA               (g_ds4_shape.n_value_mla)
#define DS4_N_KDA_HEAD                (g_ds4_shape.n_kda_head)
#define DS4_N_KDA_HEAD_DIM            (g_ds4_shape.n_kda_head_dim)
#define DS4_N_KDA_CONV                (g_ds4_shape.n_kda_conv)
#define DS4_RMS_EPS                   (g_ds4_shape.rms_eps)
#define DS4_HC_EPS                    (g_ds4_shape.hc_eps)
#define DS4_EXPERT_WEIGHT_SCALE       (g_ds4_shape.expert_weight_scale)
#define DS4_SWIGLU_CLAMP_EXP          (g_ds4_shape.swiglu_clamp_exp)
#define DS4_ROPE_FREQ_BASE            (g_ds4_shape.rope_freq_base)
#define DS4_ROPE_SCALE_FACTOR         (g_ds4_shape.rope_scale_factor)
#define DS4_ROPE_YARN_BETA_FAST       (g_ds4_shape.rope_yarn_beta_fast)
#define DS4_ROPE_YARN_BETA_SLOW       (g_ds4_shape.rope_yarn_beta_slow)
#define DS4_COMPRESS_ROPE_FREQ_BASE   (g_ds4_shape.compress_rope_freq_base)
#define DS4_KDA_GATE_LOWER_BOUND       (g_ds4_shape.kda_gate_lower_bound)
#define DS4_ROPE_ORIG_CTX             (g_ds4_shape.rope_orig_ctx)
#define DS4_N_HC_LOWRANK              (g_ds4_shape.n_hc_lowrank)
#define DS4_N_LIN_K_HEAD              (g_ds4_shape.n_lin_k_head)
#define DS4_N_LIN_V_HEAD              (g_ds4_shape.n_lin_v_head)
#define DS4_N_LIN_HEAD_DIM            (g_ds4_shape.n_lin_head_dim)
#define DS4_N_LIN_CONV                (g_ds4_shape.n_lin_conv)
#define DS4_N_FULL_ATTN_INTERVAL      (g_ds4_shape.n_full_attn_interval)
#define DS4_N_PLE_LAYER               (g_ds4_shape.n_ple_layer)
#define DS4_N_PLE_NGRAM               (g_ds4_shape.n_ple_ngram)
#define DS4_N_PLE_HEADS_PER_NGRAM     (g_ds4_shape.n_ple_heads_per_ngram)
#define DS4_N_PLE_CONV                (g_ds4_shape.n_ple_conv)
#define DS4_N_PLE_HEAD_DIM            (g_ds4_shape.n_ple_head_dim)
#define DS4_PLE_EOS_ID                (g_ds4_shape.ple_eos_id)
#define DS4_N_PLE_HEADS               ((DS4_N_PLE_NGRAM - 1u) * DS4_N_PLE_HEADS_PER_NGRAM)
#define DS4_N_LIN_CONV_DIM            (2u * DS4_N_LIN_K_HEAD * DS4_N_LIN_HEAD_DIM + DS4_N_LIN_V_HEAD * DS4_N_LIN_HEAD_DIM)

typedef struct {
    uint32_t n_heads;
    uint64_t multiplier[DS4_MAX_PLE_NGRAM];
    uint32_t head_offset[DS4_MAX_PLE_HEADS];
    uint32_t head_vocab[DS4_MAX_PLE_HEADS];
    uint64_t n_rows;
} ds4_qwen4_ple_hash;
#if defined(__GNUC__) || defined(__clang__)
#define DS4_MAYBE_UNUSED __attribute__((unused))
#endif
#if defined(__GNUC__) || defined(__clang__)
#else
#define DS4_MAYBE_UNUSED
#endif
#define QK_K 256
#define QK_MXFP4 32

typedef struct {
    uint8_t  scales[QK_K / 16];
    uint8_t  qs[QK_K / 4];
    uint16_t d;
    uint16_t dmin;
} block_q2_K;

typedef struct {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qs[QK_K / 2];
} block_q4_K;

typedef struct {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qh[QK_K / 8];
    uint8_t  qs[QK_K / 2];
} block_q5_K;

typedef struct {
    uint8_t ql[QK_K / 2];
    uint8_t qh[QK_K / 4];
    int8_t  scales[QK_K / 16];
    uint16_t d;
} block_q6_K;

typedef struct {
    float   d;
    int8_t  qs[QK_K];
    int16_t bsums[QK_K / 16];
} block_q8_K;

typedef struct {
    uint16_t d;
    uint16_t qs[QK_K / 8];
} block_iq2_xxs;

typedef struct {
    uint8_t e;
    uint8_t qs[QK_MXFP4 / 2];
} block_mxfp4;

#define DS4_STATIC_ASSERT(name, cond) typedef char name[(cond) ? 1 : -1]

DS4_STATIC_ASSERT(ds4_block_q2_k_size, sizeof(block_q2_K) == 84);

DS4_STATIC_ASSERT(ds4_block_q4_k_size, sizeof(block_q4_K) == 144);

DS4_STATIC_ASSERT(ds4_block_q5_k_size, sizeof(block_q5_K) == 176);

DS4_STATIC_ASSERT(ds4_block_q6_k_size, sizeof(block_q6_K) == 210);

DS4_STATIC_ASSERT(ds4_block_q8_k_size, sizeof(block_q8_K) == 292);

DS4_STATIC_ASSERT(ds4_block_iq2_xxs_size, sizeof(block_iq2_xxs) == 66);

DS4_STATIC_ASSERT(ds4_block_mxfp4_size, sizeof(block_mxfp4) == 17);

typedef struct {
    uint32_t ctx_size;
    uint32_t comp_cap;
    uint32_t attn_score_cap;
    uint32_t q8_cap;

    float *plain;
    float *cur;
    float *next;

    float *attn_cur;
    float *attn_norm;
    float *attn_residual;
    float *q;
    float *qr;
    float *qr_norm;
    float *kv_raw;
    float *kv;
    float *heads;
    float *attn_low;
    float *attn_out;
    float *after_attn_hc;
    float *attn_score;

    float *comp;
    float *index_comp;
    float *comp_kv_cur;
    float *comp_sc_cur;
    float *comp_pooled;

    bool *index_allowed;
    float *index_q;
    float *index_weights;
    float *index_scores;

    float *ffn_cur;
    float *ffn_norm;
    float *ffn_moe;
    float *ffn_shared;
    float *ffn_out;
    float *shared_gate;
    float *shared_up;
    float *shared_mid;
    float *routed_mid_all;
    block_q8_K *routed_xq;
    block_q8_K *routed_midq;
    int8_t *routed_q8_xq;
    float *routed_q8_xscale;
    int8_t *routed_q8_midq;
    float *routed_q8_midscale;

    int8_t *q8_xq;
    float *q8_xscale;

    float *hc_flat;
    float *output_flat;
    float *output_pre;
    float *output_weights;
    float *output_embd;
    float *output_norm;
} ds4_cpu_decode_scratch;

#define DS4_GGUF_MAGIC 0x46554747u
#define DS4_MAX_DIMS   8

typedef struct {
    const char *ptr;
    uint64_t len;
} ds4_str;

typedef ds4_tokens token_vec;

typedef struct {
    const uint8_t *base;
    uint64_t size;
    uint64_t pos;
    char error[256];
} ds4_cursor;

enum { DS4_EXPERT_PROFILE_MAX_CAPS = 10 };

typedef struct {
    int      expert_id;
    uint64_t count;
    double   weight;
} ds4_expert_profile_sort_entry;

typedef struct {
    bool active;
    char *path;
    char *hotlist_path;
    char model_name[64];
    uint32_t n_layer;
    uint32_t n_expert;
    uint32_t n_expert_used;
    uint32_t n_caps;
    uint32_t caps[DS4_EXPERT_PROFILE_MAX_CAPS];
    uint64_t layer_records[DS4_MAX_LAYER];
    uint64_t hist[DS4_MAX_LAYER][DS4_MAX_EXPERT];
    double weight_hist[DS4_MAX_LAYER][DS4_MAX_EXPERT];
    uint64_t cache_hits[DS4_EXPERT_PROFILE_MAX_CAPS][DS4_MAX_LAYER];
    double cache_weight_hits[DS4_EXPERT_PROFILE_MAX_CAPS][DS4_MAX_LAYER];
    int cache_entries[DS4_EXPERT_PROFILE_MAX_CAPS][DS4_MAX_LAYER][DS4_MAX_EXPERT];
    uint32_t cache_count[DS4_EXPERT_PROFILE_MAX_CAPS][DS4_MAX_LAYER];
    bool prev_valid[DS4_MAX_LAYER];
    uint32_t prev_pos[DS4_MAX_LAYER];
    int prev_selected[DS4_MAX_LAYER][DS4_MAX_EXPERT_USED];
    uint64_t adjacent_pairs[DS4_MAX_LAYER];
    double adjacent_overlap_sum[DS4_MAX_LAYER];
    double adjacent_jaccard_sum[DS4_MAX_LAYER];
    bool layer_is_hash[DS4_MAX_LAYER];
    uint64_t total_records;
    uint64_t total_selections;
    double total_weight;
} ds4_expert_profile;

typedef struct {
    uint32_t layer;
    uint32_t expert;
    uint64_t count;
    double weight;
} ds4_expert_hotlist_entry;

#include "ds4_streaming_hotlist.inc"
#include "ds4_streaming_hotlist_glm52.inc"

typedef void (*ds4_parallel_fn)(void *ctx, uint64_t row0, uint64_t row1);

#define DS4_MAX_THREADS 32

typedef struct {
    pthread_t threads[DS4_MAX_THREADS];
    pthread_mutex_t mutex;
    pthread_cond_t work_cond;
    pthread_cond_t done_cond;
    uint32_t n_threads;
    uint32_t n_workers;
    uint32_t generation;
    uint32_t done;
    bool initialized;
    bool shutdown;
    ds4_parallel_fn fn;
    void *ctx;
    uint64_t n_rows;
} ds4_thread_pool;

enum {
    GGUF_VALUE_UINT8   = 0,
    GGUF_VALUE_INT8    = 1,
    GGUF_VALUE_UINT16  = 2,
    GGUF_VALUE_INT16   = 3,
    GGUF_VALUE_UINT32  = 4,
    GGUF_VALUE_INT32   = 5,
    GGUF_VALUE_FLOAT32 = 6,
    GGUF_VALUE_BOOL    = 7,
    GGUF_VALUE_STRING  = 8,
    GGUF_VALUE_ARRAY   = 9,
    GGUF_VALUE_UINT64  = 10,
    GGUF_VALUE_INT64   = 11,
    GGUF_VALUE_FLOAT64 = 12,
};

typedef struct {
    const char *name;
    uint32_t block_elems;
    uint32_t block_bytes;
} gguf_type_info;

enum {
    DS4_TENSOR_F32      = 0,
    DS4_TENSOR_F16      = 1,
    DS4_TENSOR_Q4_0     = 2,
    DS4_TENSOR_Q4_1     = 3,
    DS4_TENSOR_Q8_0     = 8,
    DS4_TENSOR_Q2_K     = 10,
    DS4_TENSOR_Q4_K     = 12,
    DS4_TENSOR_Q5_K     = 13,
    DS4_TENSOR_Q6_K     = 14,
    DS4_TENSOR_Q8_K     = 15,
    DS4_TENSOR_IQ2_XXS  = 16,
    DS4_TENSOR_I8       = 24,
    DS4_TENSOR_I32      = 26,
    DS4_TENSOR_BF16     = 30,
    DS4_TENSOR_MXFP4    = 39,
    DS4_TENSOR_F8_E4M3  = 43,
};

typedef struct {
    ds4_str key;
    uint32_t type;
    uint64_t value_pos;
} ds4_kv;

typedef struct {
    ds4_str name;
    uint32_t ndim;
    uint64_t dim[DS4_MAX_DIMS];
    uint32_t type;
    uint64_t rel_offset;
    uint64_t abs_offset;
    uint64_t elements;
    uint64_t bytes;
} ds4_tensor;

typedef struct ds4_model {
    int fd;
    const uint8_t *map;
    uint64_t size;
    uint64_t file_size;

    uint32_t version;
    uint64_t n_kv;
    uint64_t n_tensors;
    uint64_t alignment;
    uint64_t tensor_data_pos;
    uint64_t max_tensor_bytes;

    ds4_kv *kv;
    ds4_tensor *tensors;

    int ngram_fd;
    const ds4_tensor *ngram_tensor;
    const uint8_t *ngram_map;
    uint64_t ngram_map_bytes;
    uint32_t ngram_map_delta;
    bool ngram_configured;
    bool ngram_warm_wanted;
} ds4_model;

typedef struct {
    uint32_t type;
    uint64_t len;
    uint64_t data_pos;
} ds4_array_ref;

#define DS4_DSPARK_MAX_TARGET_LAYERS 8
#define DS4_DSPARK_MAX_STAGES 8
#define DS4_DSPARK_MAX_BLOCK_SIZE 16
#if defined(__APPLE__) || (!defined(DS4_ROCM_BUILD) && !defined(DS4_NO_GPU))
#define DS4_SPEC_PREFIX_SLOTS 5
#endif
#if defined(__APPLE__) || (!defined(DS4_ROCM_BUILD) && !defined(DS4_NO_GPU))
#else
#define DS4_SPEC_PREFIX_SLOTS 4
#endif
typedef struct {
    uint32_t stages;
    uint32_t block_size;
    uint32_t markov_rank;
    uint32_t noise_token_id;
    uint32_t target_layer_count;
    uint32_t target_layers[DS4_DSPARK_MAX_TARGET_LAYERS];
    bool has_metadata;
    bool has_main_proj;
    bool has_main_norm;
    bool has_markov_head;
    bool has_confidence_head;
    bool has_final_head;
    bool has_block_size;
    bool has_markov_rank;
    bool has_noise_token_id;
    bool has_target_layers;
} ds4_dspark_summary;

typedef enum {
    DS4_SUPPORT_NONE = 0,
    DS4_SUPPORT_MTP_LEGACY,
    DS4_SUPPORT_DSPARK,
    DS4_SUPPORT_DFLASH,
} ds4_support_kind;

#define DS4_DFLASH_MAX_LAYERS 8u
#define DS4_DFLASH_MAX_TARGETS 8u
#define DS4_DFLASH_MAX_BLOCK 16u
#define DS4_DFLASH_DEFAULT_BLOCK 4
#define DS4_DFLASH_MAX_TOPK 16u
#define DS4_GLM_MTP_CHAIN_MAX 7u
#define DS4_SPEC_WINDOW_MAX 16u
#define DS4_SPEC_WINDOW_CHUNK 8u

typedef struct {
    int drafts[DS4_SPEC_WINDOW_MAX - 1u];
    uint32_t n;
    int parent;
    int block[DS4_SPEC_WINDOW_MAX - 1u];
    uint32_t block_n, block_offered;
    uint64_t reused;
    bool copies;
    bool draw_drafts;
    double rate;
    uint32_t depth;
    double p[DS4_SPEC_WINDOW_MAX - 1u];
    double p_seen[DS4_SPEC_WINDOW_MAX - 1u], p_held[DS4_SPEC_WINDOW_MAX - 1u];
    double ms[DS4_SPEC_WINDOW_MAX];
    double copy_rate;
    double pending_draft_ms;
    uint64_t cost_cycles;
    bool cost_ready;
    uint32_t cost_pos;
    bool cost_pos_set;
    double plain_ms, plain_avg, pass_ms, out_ms, last_end;
    uint32_t skip_run, draft_run, probe_gap;
    bool probing;
    int shadow[DS4_SPEC_WINDOW_MAX - 1u];
    uint32_t shadow_n, shadow_j, shadow_pos;
    bool shadow_live, shadow_due;
    uint32_t shadow_ask, shadow_at, shadow_made, shadow_hits, shadow_steps, shadow_streak;
    double shadow_ms, shadow_acc;
    uint64_t shadows;
    double guard_ms[DS4_SPEC_WINDOW_MAX];
    double guard_tok[DS4_SPEC_WINDOW_MAX], guard_kept[DS4_SPEC_WINDOW_MAX];
    uint32_t guard_n, guard_at, guard_wait, guard_backoff, guard_left, after_depth;
    double guard_epoch_ms;
    double guard_epoch_tok;
    bool guard_closed, guard_judge, guard_after, guard_last_epoch, guard_routed;
    uint32_t pause_left;
    uint64_t guard_epochs, guard_closes;
    uint64_t skipped;
    uint64_t cycles, plain, forwards, drafted, kept, full;
    uint64_t copy_cycles, copy_drafted, copy_kept;
    uint64_t hist[DS4_SPEC_WINDOW_MAX];
    double verify_s, draft_s;
} ds4_spec_window;

typedef struct {
    uint32_t chunk;
    bool pair;
    bool holds;
    bool steps_alone;
    bool by_cost;
    bool full_depth;
    bool block_drafts;
    bool pipeline;
    bool guard;
    bool ranks;
    bool (*plain)(void *ctx, int token, uint32_t pos, int *next, char *err, size_t errlen);
    bool (*begin)(void *ctx, uint32_t pos, uint32_t rows);
    bool (*forward)(void *ctx, const int *tokens, uint32_t pos, uint32_t row0, uint32_t n, int32_t *argmax);
    bool (*keep)(void *ctx, uint32_t pos, uint32_t kept, uint32_t ran, int next);
    uint32_t (*draft)(void *ctx, const int *next_tokens, uint32_t n, uint32_t pos, int *drafts, uint32_t max);
    bool (*logits)(void *ctx, uint32_t row, float *out);
} ds4_spec_window_ops;

typedef struct {
    int tokens[DS4_SPEC_WINDOW_MAX];
    uint32_t pos, ctx_cap, width, rows, forwards;
    double started, drafts_ms;
    bool limited, copies, probe;
} ds4_spec_greedy_round;

#define DS4_SPEC_HELD_ALSO 3u

typedef struct {
    void *state;
    void *before;
    void *after;
    size_t bytes;
} ds4_spec_held_region;

typedef struct {
    struct ds4_gpu_held *cb;
    const void *owner;
    void *before;
    void *after;
    size_t bytes;
    ds4_spec_held_region also[DS4_SPEC_HELD_ALSO];
    uint32_t n_also;
    uint32_t pos;
    uint32_t rows;
    int first_token;
    uint64_t taken, refused, dropped_match, dropped_commits, dropped_state, dropped_other;
} ds4_spec_held;

typedef struct {
    const ds4_tensor *attn_norm;
    const ds4_tensor *ffn_norm;
    const ds4_tensor *q;
    const ds4_tensor *k;
    const ds4_tensor *v;
    const ds4_tensor *o;
    const ds4_tensor *q_norm;
    const ds4_tensor *k_norm;
    const ds4_tensor *gate;
    const ds4_tensor *up;
    const ds4_tensor *down;
    const ds4_tensor *attn_conv_base;
    const ds4_tensor *attn_conv_proj;
    const ds4_tensor *ffn_conv_base;
    const ds4_tensor *ffn_conv_proj;
} ds4_dflash_layer_weights;

typedef struct {
    bool ready;
    bool is_dspark;
    bool causal;
    bool sample_from_anchor;
    bool has_conv;
    bool conf_with_markov;
    uint32_t n_layer;
    uint32_t n_embd;
    uint32_t n_ff;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t head_dim;
    uint32_t window;
    uint32_t vocab;
    uint32_t block_size;
    uint32_t mask_token;
    uint32_t n_target;
    uint32_t target_layers[DS4_DFLASH_MAX_TARGETS];
    uint32_t target_layer_count;
    uint32_t target_embd;
    uint32_t sel_rank;
    uint32_t sel_top_k;
    uint32_t conv_group;
    uint32_t markov_rank;
    float eps;
    float rope_theta;
    float out_scale;
    float out_softcap;
    float conf_bias_val;
    const ds4_tensor *fc;
    const ds4_tensor *hidden_norm;
    const ds4_tensor *output_norm;
    const ds4_tensor *sel_hidden;
    const ds4_tensor *sel_pred;
    const ds4_tensor *sel_succ;
    const ds4_tensor *markov_w1;
    const ds4_tensor *markov_w2;
    const ds4_tensor *conf_proj;
    const ds4_tensor *conf_bias;
    ds4_dflash_layer_weights layer[DS4_DFLASH_MAX_LAYERS];
} ds4_dflash_weights;

typedef struct {
    const ds4_dflash_weights *dw;
    const ds4_model *dm;
    ds4_gpu_tensor *feat;
    uint32_t feat_cap;
    uint32_t feat_width;
    uint32_t first_target, n_target;
    ds4_gpu_tensor *ring_k[DS4_DFLASH_MAX_LAYERS];
    ds4_gpu_tensor *ring_v[DS4_DFLASH_MAX_LAYERS];
    uint32_t ring_cap;
    uint32_t ctx_start;
    uint32_t ctx_end;
    uint32_t layer_start;
    uint32_t layer_end;
    int defer_commit;
    bool use_flash;
    bool kv_bf16;
    uint32_t capture_row;
    uint32_t held, held_pos;
    ds4_gpu_tensor *ctx_h, *ctx_hn, *ctx_k, *ctx_v;
    ds4_gpu_tensor *tokens, *x, *xn, *xc, *dyn, *q, *bk, *bv, *attn, *sub;
    ds4_gpu_tensor *gate, *up, *mid, *scores, *logits, *topv, *topi, *sel;
    ds4_gpu_tensor *dspark_state, *dspark_partials;
} ds4_dflash_draft;

static inline uint32_t ds4_dflash_context_start(const ds4_dflash_draft *d, uint32_t pos) {
    const uint32_t window = d->dw->window;
    return window && pos > window - 1u && d->ctx_start < pos - (window - 1u) ?
           pos - (window - 1u) : d->ctx_start;
}

struct ds4_draft_head;

typedef struct {
    void *ctx;
    bool (*embed)(void *ctx, ds4_gpu_tensor *x, const ds4_gpu_tensor *tokens, uint32_t n);
    bool (*head)(void *ctx, ds4_gpu_tensor *logits, const ds4_gpu_tensor *rows, uint32_t n);
    const struct ds4_draft_head *draft_head;
} ds4_dflash_target;

ds4_gpu_tensor *ds4_dflash_rows(ds4_gpu_tensor *t, uint64_t row0, uint64_t rows, uint64_t width);
uint64_t ds4_dflash_capture_bytes(const ds4_dflash_weights *dw, uint32_t feat_cap);
uint64_t ds4_dflash_capture_slice_bytes(const ds4_dflash_weights *dw, uint32_t feat_cap,
                                        uint32_t layer_start, uint32_t layer_end);
bool ds4_dflash_capture_attach(ds4_dflash_draft *d, const ds4_dflash_weights *dw,
                               uint32_t feat_cap, uint32_t layer_start, uint32_t layer_end);
uint64_t ds4_dflash_draft_bytes(const ds4_dflash_weights *dw, uint32_t feat_cap);
uint64_t ds4_dflash_draft_bytes_ring(const ds4_dflash_weights *dw, uint32_t feat_cap, uint32_t ring_cap);
bool ds4_dflash_draft_attach(ds4_dflash_draft *d, const ds4_dflash_weights *dw, const ds4_model *dm,
                             uint32_t feat_cap, uint32_t layer_start, uint32_t layer_end,
                             const char **failed, uint64_t *failed_bytes);
bool ds4_dflash_draft_attach_ring(ds4_dflash_draft *d, const ds4_dflash_weights *dw, const ds4_model *dm,
                                  uint32_t feat_cap, uint32_t ring_cap,
                                  uint32_t layer_start, uint32_t layer_end,
                                  const char **failed, uint64_t *failed_bytes);
void ds4_dflash_draft_free(ds4_dflash_draft *d);
bool ds4_dflash_draft_capture(ds4_dflash_draft *d, uint32_t il, const ds4_gpu_tensor *hidden,
                              uint32_t streams, uint32_t row0, uint32_t rows);
bool ds4_dflash_draft_commit(ds4_dflash_draft *d, uint32_t pos0, uint32_t row0, uint32_t rows);
uint32_t ds4_dflash_draft_row(const ds4_dflash_draft *d, uint32_t pos);
bool ds4_dflash_draft_holds(const ds4_dflash_draft *d, uint32_t row0, uint32_t rows);
bool ds4_dflash_draft_hold(ds4_dflash_draft *d, uint32_t pos);
bool ds4_dflash_draft_settle(ds4_dflash_draft *d);
bool ds4_dflash_draft_pass(ds4_dflash_draft *d, const ds4_dflash_target *target, int first_token,
                           uint32_t pos, uint32_t n, float *topv, int32_t *topi, float *sel);
bool ds4_dspark_draft_pass(ds4_dflash_draft *d, const ds4_dflash_target *target, int first_token,
                           uint32_t pos, uint32_t n_draft, float conf_min, uint32_t min_len,
                           int *out_tokens, uint32_t *out_n);
void ds4_dflash_draft_select(const ds4_dflash_draft *d, int first_token, uint32_t positions,
                             const float *topv, const int32_t *topi, const float *sel,
                             int *out, float *conf);
void ds4_dflash_dump_picks(uint32_t pos, const int *drafts, uint32_t n);

struct ds4_engine;
#ifndef DS4_NO_GPU
#ifndef __APPLE__
typedef struct {
    uint64_t off;
    uint64_t end;
} accelerator_tensor_span;
#endif
#endif
typedef struct {
    ds4_tensor *hc_attn_fn;
    ds4_tensor *hc_attn_scale;
    ds4_tensor *hc_attn_base;
    ds4_tensor *attn_norm;
    ds4_tensor *attn_q_a;
    ds4_tensor *attn_q_a_norm;
    ds4_tensor *attn_q_b;
    ds4_tensor *attn_kv;
    ds4_tensor *attn_kv_a_mqa;
    ds4_tensor *attn_kv_a_norm;
    ds4_tensor *attn_k_b;
    ds4_tensor *attn_v_b;
    ds4_tensor *attn_sinks;
    ds4_tensor *attn_output;
    ds4_tensor *attn_output_a;
    ds4_tensor *attn_output_b;
    ds4_tensor *kda_q;
    ds4_tensor *kda_k;
    ds4_tensor *kda_v;
    ds4_tensor *kda_q_conv;
    ds4_tensor *kda_k_conv;
    ds4_tensor *kda_v_conv;
    ds4_tensor *kda_f_a;
    ds4_tensor *kda_f_b;
    ds4_tensor *kda_dt_bias;
    ds4_tensor *kda_a_log;
    ds4_tensor *kda_beta;
    ds4_tensor *kda_g_a;
    ds4_tensor *kda_g_b;
    ds4_tensor *kda_o_norm;
    ds4_tensor *kda_output;
    ds4_tensor *attn_compressor_ape;
    ds4_tensor *attn_compressor_kv;
    ds4_tensor *attn_compressor_gate;
    ds4_tensor *attn_compressor_norm;
    ds4_tensor *indexer_attn_q_b;
    ds4_tensor *indexer_attn_k;
    ds4_tensor *indexer_k_norm;
    ds4_tensor *indexer_k_norm_b;
    ds4_tensor *indexer_proj;
    ds4_tensor *indexer_compressor_ape;
    ds4_tensor *indexer_compressor_kv;
    ds4_tensor *indexer_compressor_gate;
    ds4_tensor *indexer_compressor_norm;
    ds4_tensor *hc_ffn_fn;
    ds4_tensor *hc_ffn_scale;
    ds4_tensor *hc_ffn_base;
    ds4_tensor *ffn_norm;
    ds4_tensor *ffn_gate_tid2eid;
    ds4_tensor *ffn_gate;
    ds4_tensor *ffn_up;
    ds4_tensor *ffn_down;
    ds4_tensor *ffn_gate_inp;
    ds4_tensor *ffn_exp_probs_b;
    ds4_tensor *ffn_exp_probs_vl;
    ds4_tensor *ffn_gate_exps;
    ds4_tensor *ffn_up_exps;
    ds4_tensor *ffn_down_exps;
    ds4_tensor *ffn_gate_shexp;
    ds4_tensor *ffn_up_shexp;
    ds4_tensor *ffn_down_shexp;
    ds4_tensor *nextn_eh_proj;
    ds4_tensor *nextn_enorm;
    ds4_tensor *nextn_hnorm;
    ds4_tensor *nextn_shared_head_norm;
    ds4_tensor *engram_kv;
    ds4_tensor *engram_q_norm;
    ds4_tensor *engram_k_norm;
    ds4_tensor *hc_attn_norm;
    ds4_tensor *hc_attn_down;
    ds4_tensor *hc_attn_up;
    ds4_tensor *hc_attn_inject;
    ds4_tensor *hc_ffn_norm;
    ds4_tensor *hc_ffn_down;
    ds4_tensor *hc_ffn_up;
    ds4_tensor *hc_ffn_inject;
    ds4_tensor *attn_q;
    ds4_tensor *attn_k;
    ds4_tensor *attn_v;
    ds4_tensor *attn_q_norm;
    ds4_tensor *attn_k_norm;
    ds4_tensor *indexer_q_proj;
    ds4_tensor *indexer_k_proj;
    ds4_tensor *indexer_q_norm;
    ds4_tensor *lin_qkv;
    ds4_tensor *lin_gate;
    ds4_tensor *lin_conv;
    ds4_tensor *lin_dt_bias;
    ds4_tensor *lin_a;
    ds4_tensor *lin_beta;
    ds4_tensor *lin_alpha;
    ds4_tensor *lin_norm;
    ds4_tensor *lin_out;
    ds4_tensor *ple_key;
    ds4_tensor *ple_value;
    ds4_tensor *ple_norm_key;
    ds4_tensor *ple_norm_query;
    ds4_tensor *ple_norm_conv;
    ds4_tensor *ple_conv;
    ds4_tensor *ffn_gate_inp_shexp;
    ds4_tensor *nextn_hc_head_norm;
    ds4_tensor *nextn_hc_head_down;
    ds4_tensor *nextn_hc_head_up;
    ds4_tensor *attn_gate;
    ds4_tensor *attn_resid_alpha;
    ds4_tensor *attn_resid_beta;
    ds4_tensor *ffn_resid_alpha;
    ds4_tensor *ffn_resid_beta;
    ds4_tensor *ffn_latent_down;
    ds4_tensor *ffn_latent_up;
    ds4_tensor *ffn_pre_exp_norm;
    ds4_tensor *ffn_post_exp_norm;
    ds4_tensor *post_ffw_norm;
    ds4_tensor *post_attention_norm;
    ds4_tensor *engram_kv_b;
    ds4_tensor *engram_gate;
    ds4_tensor *engram_lookup_norm;
    ds4_tensor *engram_pre_gamma;
    ds4_tensor *engram_hc_scale;
    ds4_tensor *attn_qkv;
    ds4_tensor *attn_residual;
    ds4_tensor *ffn_residual;
    ds4_tensor *ffn_exp_norm;
    ds4_tensor *ffn_shexp_norm;
    ds4_tensor *m5_attn_wide_read;
    ds4_tensor *m5_attn_wide_write;
    ds4_tensor *m5_attn_wide_retention;
    ds4_tensor *m5_ffn_wide_read;
    ds4_tensor *m5_ffn_wide_write;
    ds4_tensor *m5_ffn_wide_retention;
    ds4_tensor *m5_shortcut_read;
    ds4_tensor *m5_gdp_wq;
    ds4_tensor *m5_gdp_wk;
    ds4_tensor *m5_gdp_wv;
    ds4_tensor *m5_gdp_w_beta;
    ds4_tensor *m5_gdp_w_decay;
    ds4_tensor *m5_gdp_wo_gate;
    ds4_tensor *m5_gdp_wo;
    ds4_tensor *m5_gdp_q_conv;
    ds4_tensor *m5_gdp_k_conv;
    ds4_tensor *m5_gdp_v_conv;
    ds4_tensor *m5_gdp_a_log;
    ds4_tensor *m5_gdp_dt_bias;
    ds4_tensor *m5_gdp_o_norm;
    ds4_tensor *m5_indexer_wq_b;
    ds4_tensor *m5_indexer_wk;
    ds4_tensor *m5_indexer_weights_proj;
    ds4_tensor *m5_indexer_q_input_norm;
    ds4_tensor *m5_indexer_q_input_norm_b;
    ds4_tensor *m5_ffn_w1;
    ds4_tensor *m5_ffn_w2;
    ds4_tensor *m5_moe_gate;
    ds4_tensor *m5_moe_router_biases;
    ds4_tensor *m5_moe_routed_down;
    ds4_tensor *m5_moe_routed_up;
    ds4_tensor *m5_moe_routed_norm;
    ds4_tensor *m5_moe_shortcut_norm;
    ds4_tensor *m5_moe_shared_w1;
    ds4_tensor *m5_moe_shared_w2;
    ds4_tensor *m5_moe_experts_w1;
    ds4_tensor *m5_moe_experts_w2;
} ds4_layer_weights;

#define DS41_DSPARK_TARGETS 3u
#define DS41_DSPARK_VERIFY_MAX 8u
typedef struct ds41_dspark_state {
    ds4_gpu_tensor *win_save, *pair_save, *verify_logits, *verify_argmax;
    bool verifying;
    uint32_t verify_pos, save_rows;
    uint32_t stage_rows;
    ds4_engram_history verify_history;
    int verify_tokens[DS41_DSPARK_VERIFY_MAX];
    uint64_t cycles, drafted, kept;
} ds41_dspark_state;

#define DS41_DFLY_LAYERS 3u
#define DS41_DFLY_MAX_SLOTS 16u
typedef struct {
    bool ready;
    uint32_t n_block, block_size, n_expert, n_expert_used, mask_token, topk, max_slots;
    uint32_t target_layers[DS41_DFLY_LAYERS];
    float expert_scale, clamp;
    ds4_layer_weights block[DS41_DFLY_LAYERS];
    const ds4_tensor *output_norm;
    const ds4_tensor *fuse_enorm, *fuse_hnorm, *fuse_eh_proj;
    const ds4_tensor *fix_hnorm, *fix_enorm, *fix_gate, *fix_up, *fix_down;
    const ds4_tensor *ac_q_in, *ac_q_norm, *ac_q_b, *ac_sinks, *ac_out_a, *ac_out_b;
    const ds4_tensor *ac_kv_in, *ac_kv_norm, *ac_block_sink, *ac_block_rel_bias;
    const ds4_tensor *ac_block_gate, *ac_block_gate_bias;
} ds41_dfly_weights;

typedef struct ds41_dfly_state {
    const ds41_dfly_weights *dw;
    const ds4_model *dm;
    uint32_t block;
    uint32_t hid_pos0, hid_rows;
    uint32_t sel_pos0[DS41_DFLY_LAYERS], sel_rows[DS41_DFLY_LAYERS], sel_top[DS41_DFLY_LAYERS];
    ds4_gpu_tensor *prev_hidden;
    ds4_gpu_tensor *sel[DS41_DFLY_LAYERS];
    ds4_gpu_tensor *ctx_kv_f16, *ac_block_kv, *h_final;
    ds4_gpu_tensor *cat, *ac_emb, *ac_mlp_gate, *ac_mlp_up, *ac_mlp_mid, *ac_mlp_out;
    ds4_gpu_tensor *ac_q_a, *ac_q, *ac_heads, *ac_low, *ac_attn_out, *ac_gate;
    ds4_gpu_tensor *ac_chain, *ac_probs, *ac_stop, *argmax_tmp, *logits_one;
    struct ds41_gpu_graph *draft_rows;
    struct ds41_prefill_row *draft_batch;
    bool keep_pending;
    uint32_t last_draft_rows;
    uint32_t adapt_hist[4];
    uint32_t adapt_at;
} ds41_dfly_state;

typedef struct {
    ds4_tensor *token_embd;
    ds4_tensor *output_hc_base;
    ds4_tensor *output_hc_fn;
    ds4_tensor *output_hc_scale;
    ds4_tensor *output_norm;
    ds4_tensor *output;
    ds4_tensor *output_hc_norm;
    ds4_tensor *output_hc_down;
    ds4_tensor *output_hc_up;
    ds4_tensor *ple_embd;
    ds4_tensor *m5_output_wide_read;
    ds4_tensor *m5_mtp_eh_proj;
    ds4_tensor *m5_mtp_enorm;
    ds4_tensor *m5_mtp_hnorm;
    ds4_tensor *m5_mtp_norm;
    uint32_t bound_layer_start;
    uint32_t bound_layer_end;
    bool bound_nextn;
    bool map_token_embd;
    ds4_layer_weights layer[DS4_MAX_LAYER];
} ds4_weights;

typedef enum {
    DS4_BATCH_LOGITS_FAMILY,
    DS4_BATCH_LOGITS_HOST,
    DS4_BATCH_LOGITS_MISSING,
} ds4_batch_logits;

typedef struct ds4_disk_table_spec {
    uint32_t tensor_type;
    bool require_page_align;
    const char *layout_error;
    const char *resident_error;
    const char *align_error;
    const char *changed_error;
} ds4_disk_table_spec;

typedef struct ds4_batch_paths {
    bool native_rows;
    bool skip_dspark_capture_note;
    bool decode_gpu_argmax;
    ds4_batch_logits decode_logits, prefill_logits;
    uint8_t tp_exec;
    uint32_t indexed_rows;
} ds4_batch_paths;

typedef struct ds4_family_load {
    bool slice;
    uint32_t layer_start;
    uint32_t layer_end;
    bool output;
    bool output_optional;
} ds4_family_load;

struct ds4_vocab;

typedef struct {
    uint32_t tag;
    uint32_t ctx;
    uint32_t prefill_cap;
    uint32_t graph_ctx;
    uint32_t rows;
    uint32_t layer_start;
    uint32_t layer_end;
} ds4_stage_shard_header;

int ds4_stage_shard_write(FILE *fp, const ds4_stage_shard_header *h, char *err, size_t errlen);
int ds4_stage_shard_read(FILE *fp, ds4_stage_shard_header *h, uint64_t *remaining, char *err, size_t errlen);

static inline bool ds4_stage_shard_matches(const ds4_stage_shard_header *h, uint32_t tag, uint32_t rows,
                                           uint32_t layer_start, uint32_t layer_end) {
    return h->tag == tag && h->rows == rows && h->layer_start == layer_start && h->layer_end == layer_end;
}

typedef struct ds4_stage_payload_shape {
    uint32_t tag;
    uint64_t state_bytes;
    uint64_t (*layers_bytes)(uint32_t layer_start, uint32_t layer_end, uint32_t rows);
    void (*header)(uint32_t *h, uint32_t ctx, uint32_t prefill_cap, uint32_t graph_ctx, uint32_t rows,
                   uint32_t vocab);
    bool (*header_ok)(const uint32_t *h, uint32_t vocab);
} ds4_stage_payload_shape;
typedef int (*ds4_session_payload_reader)(ds4_session *s, FILE *fp, uint32_t *h, uint64_t remaining,
                                          char *err, size_t errlen);

struct ds4_model_map_span_vec;

typedef struct ds4_family_ops {
    const char *name;
    struct {
        void (*validate_config)(const ds4_model *m);
        bool draft_only;
        bool (*check)(ds4_engine *e, const ds4_engine_options *opt,
                      const ds4_gpu_config *gpu_cfg, const ds4_family_load *load);
        bool (*vision_supported)(void);
        void (*vision_bind)(ds4_engine *e);
        bool vision_placeholders;
        int (*vision_patches)(ds4_deepseek4_image_patches *out, const ds4_image *image,
                              char *error, size_t error_cap);
        int (*vision_encode)(ds4_engine *e, float *out, const float *patches,
                             uint32_t grid_h, uint32_t grid_w);
        int (*vision_encode_image)(ds4_engine *e, const ds4_image *image, float **embedding,
                                   uint32_t *token_count, uint32_t *content_w, uint32_t *content_h,
                                   uint32_t *grid_w, uint32_t *grid_h, char *error, size_t error_cap);
        bool (*check_weights)(const ds4_engine *e);
        int (*prepare)(ds4_engine *e, const ds4_engine_options *opt,
                       const ds4_family_load *load);
        bool (*gpu_admit)(ds4_engine *e, const ds4_engine_options *opt);
        bool warm_after_admit;
        bool cuda_tensor_parallel;
        bool embedded_mtp;
        bool gpu_q4_selected_paths_off;
        const char *(*display_name)(const ds4_engine *e);
        bool no_cuda_derived_artifacts;
        bool ssd_static_decode_spans;
        bool disk_token_embd;
        void (*unmap_engram)(ds4_model *m);
        const ds4_disk_table_spec *disk_table;
        void (*configure_disk_table)(ds4_model *m, const char *path);
        void (*narrow_each)(const ds4_engine *e, void (*fn)(const ds4_tensor *t, void *ud), void *ud);
    } load;
    struct {
        void (*bind_output)(ds4_weights *w, const ds4_model *m, bool required, bool optional);
        void (*bind_layer)(ds4_layer_weights *l, const ds4_model *m, uint32_t il);
        bool (*layer_has_required)(const ds4_layer_weights *l, uint32_t il);
        void (*validate_layout)(const ds4_weights *w, uint32_t layer_start, uint32_t layer_end,
                                bool require_token_embd, bool require_output);
        bool (*output_head)(const ds4_weights *w);
        bool (*partial_output_head)(const ds4_weights *w);
        bool nextn_apart;
        bool nextn_on_last_stage;
        bool nextn_head_embeds;
        bool compress_ratios;
    } weights;
    struct {
        void (*tokenize)(const struct ds4_vocab *vocab, const char *text, uint64_t base,
                         token_vec *out);
        void (*tokenize_rendered)(const struct ds4_vocab *vocab, const char *text, size_t len,
                                  uint64_t base, token_vec *out);
        void (*markers)(struct ds4_vocab *vocab, const ds4_model *model);
        void (*think_prefix)(const struct ds4_vocab *vocab, ds4_think_mode think_mode,
                             token_vec *out);
        void (*encode_prompt)(const struct ds4_vocab *vocab, const char *system,
                              const char *prompt, ds4_think_mode think_mode, token_vec *out);
        void (*append_message)(struct ds4_vocab *vocab, token_vec *tokens, const char *role,
                               const char *content);
        void (*append_assistant_prefix)(const struct ds4_vocab *vocab,
                                        ds4_think_mode think_mode, token_vec *out);
        void (*vision_turn_open)(const struct ds4_vocab *vocab, bool tool, token_vec *out);
        void (*vision_turn_text)(const struct ds4_vocab *vocab, const char *text, bool tool, token_vec *out);
        void (*vision_turn_close)(const struct ds4_vocab *vocab, bool tool, token_vec *out);
        void (*append_system_rendered)(const struct ds4_vocab *vocab, token_vec *tokens,
                                       const char *rendered, bool with_think_mode,
                                       ds4_think_mode think_mode);
        bool sop_after_bos;
        bool image_messages;
        bool observation_tools;
        bool role_markers_stop;
        bool fullwidth_system;
        bool think_levels;
        bool think_max_any_context;
        bool joyai_split_arm;
    } chat;
    struct {
        bool cuda_auto_cache;
        bool slice_without_experts;
        bool wide_margin;
        bool full_layers;
        bool context_fit;
        ds4_support_kind drafter_kind;
        ds4_support_kind drafter_kind_alt;
        bool (*drafter_weights_here)(const ds4_engine *e);
        bool (*drafter_compatible)(const ds4_engine *e);
        uint64_t (*target_extra_bytes)(const ds4_engine *e);
        uint32_t (*min_cache_experts)(const ds4_engine *e, const ds4_context_memory *mem);
        void (*fit_budget)(ds4_engine *e, bool load_slice, uint32_t load_layer_start,
                           uint32_t load_layer_end, bool load_output, int ctx_size);
        bool (*memory_guard)(const ds4_engine *e, bool load_slice, uint32_t load_layer_start,
                             uint32_t load_layer_end, bool load_output, int ctx_size,
                             const char *phase);
        bool (*decode_experts_streamed)(const ds4_weights *w, const ds4_layer_weights *l,
                                        uint32_t il);
        bool (*static_map_supported)(const ds4_weights *w);
        bool (*bypass_cache)(void);
        uint64_t (*slot_bytes)(uint64_t triplet_bytes);
        uint64_t (*expert_peak_bytes)(const ds4_engine *e, int ctx_size, uint64_t cache_bytes);
        uint64_t (*prefill_headroom_bytes)(const ds4_engine *e);
        bool largest_slot;
    } streaming;
    struct {
        ds4_context_memory (*graph_context)(uint32_t ctx, uint32_t prefill_chunk,
                                            bool ssd_streaming);
        bool (*slice_context)(const ds4_engine *e, int ctx_size, ds4_context_memory *mem);
        size_t (*tier_overhead)(const ds4_engine *e);
        bool (*shares_workspace)(const ds4_engine *e);
        void (*free_workspace)(void *workspace);
        uint64_t (*streamed_workspace)(const ds4_engine *e, int ctx_size, bool *borrow);
        void (*session_context)(const ds4_engine *e, ds4_context_memory *mem);
        void (*placement_caches)(const ds4_engine *e, size_t *out);
        size_t (*layer_kv_bytes)(uint32_t il, int ctx_size, uint32_t prefill_chunk);
        uint64_t (*gpu_table_bytes)(const ds4_engine *e);
        bool caches_per_session;
    } memory;
    struct {
        bool one_residual;
        bool rows_halves;
        bool mixer_weights;
        bool image_spans;
        int (*reset)(ds4_session *s, char *err, size_t errlen);
        int (*set_position)(ds4_session *s, uint32_t pos);
        int (*output_head)(ds4_session *s, const float *last_hc, uint64_t hidden_dim,
                           float *logits, char *err, size_t errlen);
        int (*eval)(ds4_session *s, const int *tokens, uint32_t n_tokens, uint32_t pos0,
                    uint32_t layer_start, uint32_t layer_end, const float *input_hc,
                    float *output_hc, bool output_logits, float *logits,
                    char *err, size_t errlen);
        uint64_t (*payload_bytes)(ds4_session *s, uint32_t layer_start, uint32_t layer_end);
        int (*save_payload)(ds4_session *s, FILE *fp, uint32_t layer_start, uint32_t layer_end,
                            char *err, size_t errlen);
        int (*load_payload)(ds4_session *s, FILE *fp, uint64_t payload_bytes,
                            const int *tokens, uint32_t n_tokens,
                            uint32_t layer_start, uint32_t layer_end, bool *changed,
                            char *err, size_t errlen);
        const ds4_stage_payload_shape *payload_shape;
        uint64_t (*lower_bytes)(ds4_session *s, uint32_t first, uint32_t pos0, uint32_t rows);
        int (*export_lower)(ds4_session *s, uint32_t first, uint32_t pos0, uint32_t rows, uint8_t *out,
                            char *err, size_t errlen);
        int (*import_lower)(ds4_session *s, uint32_t first, uint32_t pos0, uint32_t rows, const uint8_t *in,
                            char *err, size_t errlen);
        uint64_t (*range_bytes)(ds4_session *s, uint32_t layer_start, uint32_t first, uint32_t pos0, uint32_t rows);
        int (*export_range)(ds4_session *s, uint32_t layer_start, uint32_t first, uint32_t pos0, uint32_t rows,
                            uint8_t *out, char *err, size_t errlen);
        int (*import_range)(ds4_session *s, uint32_t layer_start, uint32_t first, uint32_t pos0, uint32_t rows,
                            const uint8_t *in, char *err, size_t errlen);
        uint64_t (*sync_range_bytes)(ds4_session *s, uint32_t layer_start, uint32_t first, uint32_t pos0,
                                     uint32_t rows);
        int (*export_sync_range)(ds4_session *s, uint32_t layer_start, uint32_t first, uint32_t pos0, uint32_t rows,
                                 uint8_t *out, char *err, size_t errlen);
        int (*import_sync_range)(ds4_session *s, uint32_t layer_start, uint32_t first, uint32_t pos0, uint32_t rows,
                                 const uint8_t *in, char *err, size_t errlen);
        uint64_t (*seat_bytes)(ds4_session *s, uint32_t from, uint32_t pos0);
        int (*export_seat)(ds4_session *s, uint32_t from, uint32_t pos0, uint8_t *out, char *err, size_t errlen);
        int (*seat)(ds4_session *s, uint32_t from, uint32_t pos0, const uint8_t *in, char *err, size_t errlen);
        void (*read_ahead)(ds4_session *s, uint32_t pos0, const int *tokens, uint32_t rows, uint32_t next_rows);
        uint32_t (*helper_rows)(ds4_session *s, uint32_t pos, uint32_t upto);
        void (*helper_shape)(ds4_session *s, uint32_t pos, uint32_t rows, uint32_t *piece, bool *wide,
                             bool *suffix_all);
        uint32_t (*helper_max_rows)(ds4_session *s);
        int (*helped_pass_end)(ds4_session *s, uint32_t pos0, uint32_t rows, char *err, size_t errlen);
        void (*carry_pass)(ds4_session *s, uint32_t pass_pos, uint32_t pass_rows, uint32_t piece);
        uint32_t (*helper_fingerprint)(uint32_t *words, uint32_t cap);
        void (*carry_mask)(ds4_session *s, uint32_t positions);
        uint32_t (*helper_env)(uint32_t *hashes, uint32_t cap);
        const char *const *(*helper_env_names)(uint32_t *count);
        void (*carry)(ds4_session *s, uint32_t pos0, uint32_t rows, uint32_t first, const float *hidden,
                      bool halves, const uint8_t *lower);
        bool carries;
        bool helps_images;
        uint32_t (*seat_ring)(ds4_session *s);
        bool (*spec_ready)(const ds4_session *s);
        bool (*spec_drafts)(const ds4_session *s);
        int (*spec_judge)(ds4_session *s, const int *toks, uint32_t rows, uint32_t *keep, int *parent,
                          float *rows_buf, int vocab, char *err, size_t errlen);
        int (*spec_commit)(ds4_session *s, uint32_t pos, const int *toks, uint32_t keep, uint32_t rows,
                           char *err, size_t errlen);
        int (*spec_draft)(ds4_session *s, uint32_t pos, const int *toks, uint32_t keep, int parent,
                          int *drafts, uint32_t *n_drafts, char *err, size_t errlen);
        ds4_dflash_draft *(*dflash)(const ds4_session *s);
        int (*dflash_commit)(ds4_session *s, uint32_t pos, const int *toks, uint32_t keep, uint32_t rows,
                             char *err, size_t errlen);
        int (*verify)(ds4_session *s, const int *tokens, uint32_t n_tokens, uint32_t pos0, uint32_t layer_start,
                      uint32_t layer_end, const float *input_hc, float *output_hc, bool output_logits,
                      float *logits, char *err, size_t errlen);
    } stage;
    struct {
        const char *cpu_refusal;
        int (*create)(ds4_session **out, ds4_session *s, ds4_engine *e, int ctx_size);
        int (*set_power)(ds4_session *s, int power_percent);
        float (*steering_ffn)(ds4_session *s);
        bool (*steering_loaded)(ds4_session *s);
        void (*set_steering_ffn)(ds4_session *s, float scale);
        ds4_steering *(*steering)(ds4_session *s);
        void (*gpu_warmup)(ds4_session *s);
        bool (*checkpoint_current)(const ds4_session *s);
        void (*draft_counts)(const ds4_session *s, uint64_t *cycles, uint64_t *proposed);
        void (*sync_images)(ds4_session *s, const ds4_vision_span *images, size_t image_count);
        int (*device_logits)(ds4_session *s, float *row);
        bool rewinds;
        bool (*can_rewind_to)(const ds4_session *s, int pos);
        bool (*rewind_state)(ds4_session *s, int pos);
        bool (*drafts_rewind_in_place)(const ds4_session *s);
        int (*prefill_frontier)(ds4_session *s, int start, int end);
        int (*cold_store_len)(ds4_session *s, int prompt_len, int store_len);
        uint64_t (*payload_bytes)(ds4_session *s);
        int (*save_payload)(ds4_session *s, FILE *fp, char *err, size_t errlen);
        ds4_session_payload_reader load_payload;
        bool packed_records;
        int (*tp_local_state)(ds4_session *s, FILE *fp, char *err, size_t errlen);
        ds4_session_payload_reader tp_alone_load_payload;
        bool (*tp_state_split)(const ds4_session *s);
    } session;
    struct {
        int (*draft_tokens)(ds4_engine *e);
        uint32_t (*dflash_layers)(void);
        bool dflash_every_stage;
        bool dflash_capture_rows;
        uint32_t (*prefill_draft_tail)(const ds4_session *s);
        int (*argmax_cycle)(ds4_session *s, int first_token, int max_tokens, int eos_token,
                            bool ignore_eos, ds4_think_mode think_mode,
                            int *accepted, int accepted_cap, char *err, size_t errlen);
        bool argmax_by_eval;
        uint32_t (*shadow_draft)(ds4_session *s, int parent, uint32_t at, int *drafts, uint32_t max);
    } spec;
    struct {
        bool (*supported)(ds4_decode_item *items, int count, const ds4_engine *e);
        uint32_t (*checked_descriptor)(ds4_decode_item *items, int count, const ds4_engine *e);
        bool (*session_ok)(ds4_session *s, const ds4_engine *e);
        bool (*support_ok)(const ds4_engine *e);
        bool (*encode)(ds4_decode_item *items, int count, ds4_engine *e, ds4_session *prefill,
                       const ds4_tokens *prefill_prompt, uint32_t prefill_rows,
                       ds4_batch_paths *paths);
        bool (*read_logits)(ds4_decode_item *items, int count, ds4_engine *e,
                            ds4_session *prefill, const ds4_batch_paths *paths);
        bool (*dense_update)(ds4_session *s, uint32_t pos);
        void (*committed)(ds4_session *s, uint32_t pos, bool dense_updated,
                          const ds4_batch_paths *paths);
        const char *log_family;
        int group_width;
        bool no_mixed_prefill;
        int (*mixed)(ds4_decode_item *items, int count, ds4_session *prefill,
                     const ds4_tokens *prefill_prompt, char *err, size_t errlen);
        int (*spec_argmax)(ds4_decode_item *items, int count, ds4_engine *e, int *accepted,
                           int stride, int *n_accepted, char *err, size_t errlen);
        int (*spec_wide)(ds4_decode_item *items, const ds4_decode_mask *masks, int count, ds4_engine *e,
                         int *accepted, int stride, int *n_accepted, char *err, size_t errlen);
        bool cuda;
        bool (*cuda_supported)(ds4_decode_item *items, int count, const ds4_engine *e);
        bool count_native_eval_hooks;
    } batch;
    struct {
        int (*first_token_test)(const ds4_model *model, const struct ds4_vocab *vocab,
                                const ds4_weights *weights, const ds4_tokens *prompt, bool graph);
        bool no_legacy_graph_tests;
        int (*graph_test)(ds4_engine *e, const ds4_tokens *prompt);
        int (*collect_imatrix)(ds4_engine *e, char *dataset, size_t dataset_len,
                               const char *dataset_path, const char *output_path,
                               int ctx_size, int max_prompts, int max_tokens,
                               int min_expert_samples);
        int (*generate)(const ds4_model *model, const struct ds4_vocab *vocab,
                        const ds4_weights *weights, const token_vec *prompt,
                        int n_predict, int ctx_size, bool quality, bool ssd_streaming,
                        bool ssd_streaming_cold, uint32_t ssd_streaming_preload_experts,
                        uint64_t ssd_streaming_cache_bytes,
                        uint64_t ssd_streaming_prefill_headroom_bytes, int power_percent,
                        uint32_t prefill_chunk, const char *directional_steering_file,
                        float directional_steering_attn, float directional_steering_ffn,
                        ds4_token_emit_fn emit, ds4_generation_done_fn done, void *emit_ud,
                        ds4_session_progress_fn progress, void *progress_ud);
        bool generate_by_session;
    } tools;
    int (*decode)(ds4_session *s, int token, bool probe_mtp, char *err, size_t errlen);
    int (*prefill)(ds4_session *s, const ds4_tokens *prompt, char *err, size_t errlen);
    void (*release)(ds4_session *s);
    int (*verify)(ds4_session *s, int first_token, int max_tokens, int eos_token,
                  float temperature, int top_k, float top_p, float min_p, uint64_t *rng,
                  int *accepted, int accepted_cap, char *err, size_t errlen);
    struct {
        bool (*open)(ds4_engine *e, const ds4_engine_options *opt, bool tp_shard);
        uint32_t (*own_shard)(const ds4_engine *e, const ds4_engine_options *opt,
                              uint32_t planned_rank, uint32_t *rank);
        bool (*shard_spans)(const ds4_weights *w, const ds4_model *m, int rank, uint32_t world,
                            struct ds4_model_map_span_vec *spans);
        uint64_t (*packed_bytes)(const ds4_engine *e, int rank, uint32_t world);
        bool (*pack)(ds4_engine *e, int rank, uint32_t world);
        void (*free_pack)(ds4_engine *e);
        int (*prepare)(ds4_engine *e, struct ds4_tp *tp, char *err, size_t errlen);
        int (*bind)(ds4_engine *e, struct ds4_tp *tp, char *splits, size_t splits_cap,
                    char *err, size_t errlen);
        bool (*disk_tables)(ds4_engine *e, ds4_disk_rows_server *server);
        bool (*auto_leader_tables)(const ds4_engine *e, bool is_worker);
        void (*unbind)(void);
        void (*gate_schedule)(ds4_engine *e, uint32_t *start, uint32_t *step,
                              uint32_t *per_token, uint64_t mask[DS4_TP_GATE_MASK_WORDS]);
        bool (*vocab_split_now)(const ds4_session *s);
        bool (*residual_hash)(ds4_session *s, uint64_t *hash);
        int (*worker_cycle)(ds4_session *s, int token, int limit, char *err, size_t errlen);
        int (*worker_verify)(ds4_session *s, const int *tokens, int n, char *err, size_t errlen);
        bool coherent_gates;
        bool select_is_allreduce;
        bool vocab_split;
        bool worker_head_unread;
        bool cuda;
        const char *prefill_expert_shares_unused;
        bool prefill_expert_zero;
        bool prefill_rows_home;
        const char *prefill_dense_shares_unused;
        const char *prefill_dense_shares_note;
        const char *prefill_rows_shares_unused;
        const char *prefill_rows_switch;
        bool prefill_rows_default;
        const char *expert_slots_unused;
        bool (*attention_cut)(const ds4_engine *e, uint32_t rank, uint32_t world,
                              uint32_t *head0, uint32_t *n_heads, uint32_t *total,
                              uint32_t *block);
        bool decode_follow_experts;
        bool decode_follow_heads;
        void (*decode_heads_moved)(ds4_session *s);
        bool (*leader_alone)(ds4_session *s, bool on);
        const char *(*leader_alone_refused)(const ds4_session *s);
        const char *leader_alone_name;
        bool (*rank_slice)(ds4_session *s);
        uint32_t (*lockstep_min_rows)(void);
        uint32_t (*alone_pass_rows)(ds4_session *s, uint32_t from, uint32_t remaining);
    } tp;
    struct {
        bool (*bind)(ds4_engine *e, char *what, size_t whatlen);
        bool head_embeds;
    } drafter;
} ds4_family_ops;

typedef struct {
    ds4_tensor *e_proj;
    ds4_tensor *h_proj;
    ds4_tensor *enorm;
    ds4_tensor *hnorm;
    ds4_tensor *norm;
    ds4_tensor *hc_head_base;
    ds4_tensor *hc_head_fn;
    ds4_tensor *hc_head_scale;
    ds4_layer_weights block;
} ds4_mtp_weights;

typedef struct {
    ds4_tensor *main_proj;
    ds4_tensor *main_norm;
    ds4_tensor *norm;
    ds4_tensor *hc_head_base;
    ds4_tensor *hc_head_fn;
    ds4_tensor *hc_head_scale;
    ds4_tensor *markov_w1;
    ds4_tensor *markov_w2;
    ds4_tensor *confidence_proj;
    ds4_layer_weights block;
} ds4_dspark_stage_weights;

typedef struct {
    uint32_t n_stages;
    uint32_t block_size;
    uint32_t markov_rank;
    uint32_t noise_token_id;
    uint32_t target_layer_count;
    uint32_t target_layers[DS4_DSPARK_MAX_TARGET_LAYERS];
    uint32_t present_tensors;
    uint32_t missing_tensors;
    uint32_t invalid_tensors;
    uint32_t metadata_errors;
    bool has_block_size;
    bool has_markov_rank;
    bool has_noise_token_id;
    bool has_target_layers;
    ds4_dspark_stage_weights stage[DS4_DSPARK_MAX_STAGES];
} ds4_dspark_weights;

enum { DS4_STREAMING_PREFILL_HEADROOM_LAYERS = 2 };

typedef enum {
    DS4_DSPARK_LAYOUT_F32,
    DS4_DSPARK_LAYOUT_PLAIN,
    DS4_DSPARK_LAYOUT_DENSE,
    DS4_DSPARK_LAYOUT_ROUTED,
} ds4_dspark_layout_kind;

struct ds4_aux_model {
    ds4_model model;
};

typedef struct {
    uint64_t off;
    uint64_t end;
    bool isolate;
} ds4_model_map_span;

typedef struct ds4_model_map_span_vec {
    ds4_model_map_span *v;
    uint32_t len;
    uint32_t cap;
    uint64_t max_tensor_bytes;
} ds4_model_map_span_vec;

typedef struct { uint64_t lo, hi; } qwen4_cut;

typedef struct {
    float *out;
    const uint16_t *data;
    const float *x;
    uint64_t in_dim;
} matvec_f16_ctx;

typedef struct {
    float *out;
    const uint8_t *data;
    const int8_t *xq;
    const float *xscale;
    uint64_t in_dim;
    uint64_t row0;
    uint64_t blocks;
} matvec_q8_0_ctx;

typedef struct {
    float *out0;
    float *out1;
    const uint8_t *data0;
    const uint8_t *data1;
    const int8_t *xq;
    const float *xscale;
    uint64_t in_dim;
    uint64_t blocks;
} matvec_q8_0_pair_ctx;

typedef struct {
    float *out;
    const uint8_t *data;
    const int8_t *xq;
    const float *xscale;
    uint64_t in_dim;
    uint64_t blocks;
    uint64_t rank;
} matvec_q8_0_grouped_ctx;

typedef struct {
    float *out;
    const uint8_t *data;
    const int8_t *xq;
    const float *xscale;
    uint64_t n_tok;
    uint64_t n_groups;
    uint64_t group_dim;
    uint64_t blocks;
    uint64_t rank;
} matmul_q8_0_grouped_batch_ctx;

typedef struct {
    float *out;
    const uint8_t *data;
    const int8_t *xq;
    const float *xscale;
    uint64_t n_tok;
    uint64_t in_dim;
    uint64_t out_dim;
    uint64_t blocks;
} matmul_q8_0_batch_ctx;

typedef struct {
    float *out0;
    float *out1;
    const uint8_t *data0;
    const uint8_t *data1;
    const int8_t *xq;
    const float *xscale;
    uint64_t n_tok;
    uint64_t in_dim;
    uint64_t out_dim;
    uint64_t blocks;
} matmul_q8_0_pair_batch_ctx;

typedef struct {
    const float *x;
    int8_t *xq;
    float *xscale;
    uint64_t in_dim;
    uint64_t blocks;
} quantize_q8_0_batch_ctx;

typedef struct {
    float *out;
    const uint8_t *data;
    const float *x;
    uint64_t in_dim;
    uint64_t blocks;
} matvec_q8_0_f32_ref_ctx;

typedef struct {
    float *out;
    const float *data;
    const float *x;
    uint64_t in_dim;
} matvec_f32_ctx;

typedef struct {
    float *out0;
    float *out1;
    const uint8_t *base0;
    const uint8_t *base1;
    const block_q8_K *xq;
    uint64_t in_dim;
    uint64_t row_bytes0;
    uint64_t row_bytes1;
} matvec_iq2_xxs_pair_ctx;

typedef struct {
    float *mid;
    const uint8_t *gate_base[DS4_MAX_EXPERT_USED];
    const uint8_t *up_base[DS4_MAX_EXPERT_USED];
    const block_q8_K *xq;
    float expert_weight[DS4_MAX_EXPERT_USED];
    float clamp;
    uint64_t in_dim;
    uint64_t out_dim;
    uint64_t gate_row_bytes[DS4_MAX_EXPERT_USED];
    uint64_t up_row_bytes[DS4_MAX_EXPERT_USED];
    int n_expert;
} matvec_iq2_xxs_mid_ctx;

typedef struct {
    float *mid;
    const uint8_t *gate_base[DS4_MAX_EXPERT_USED];
    const uint8_t *up_base[DS4_MAX_EXPERT_USED];
    const int8_t *xq;
    const float *xscale;
    float expert_weight[DS4_MAX_EXPERT_USED];
    float clamp;
    uint64_t in_dim;
    uint64_t out_dim;
    uint64_t blocks;
    uint64_t gate_row_bytes[DS4_MAX_EXPERT_USED];
    uint64_t up_row_bytes[DS4_MAX_EXPERT_USED];
    int n_expert;
} matvec_q8_0_mid_ctx;

typedef struct {
    float *mid;
    const uint8_t *gate_base[DS4_MAX_EXPERT_USED];
    const uint8_t *up_base[DS4_MAX_EXPERT_USED];
    const block_q8_K *xq;
    float expert_weight[DS4_MAX_EXPERT_USED];
    float clamp;
    uint64_t in_dim;
    uint64_t out_dim;
    uint64_t gate_row_bytes[DS4_MAX_EXPERT_USED];
    uint64_t up_row_bytes[DS4_MAX_EXPERT_USED];
    int n_expert;
} matvec_q8_k_mid_ctx;

typedef struct {
    float *out;
    const uint8_t *base;
    const block_q8_K *xq;
    uint64_t in_dim;
    uint64_t row_bytes;
} matvec_q2_k_ctx;

typedef struct {
    float *out;
    const uint8_t *base[DS4_MAX_EXPERT_USED];
    const block_q8_K *xq[DS4_MAX_EXPERT_USED];
    uint64_t in_dim;
    uint64_t row_bytes[DS4_MAX_EXPERT_USED];
    int n_expert;
} matvec_q2_k_accum_ctx;

typedef struct {
    float *mid;
    const uint8_t *gate_base[DS4_MAX_EXPERT_USED];
    const uint8_t *up_base[DS4_MAX_EXPERT_USED];
    const block_q8_K *xq;
    float expert_weight[DS4_MAX_EXPERT_USED];
    float clamp;
    uint64_t in_dim;
    uint64_t out_dim;
    uint64_t gate_row_bytes[DS4_MAX_EXPERT_USED];
    uint64_t up_row_bytes[DS4_MAX_EXPERT_USED];
    int n_expert;
} matvec_q2_k_mid_ctx;

typedef struct {
    float *out;
    const uint8_t *base[DS4_MAX_EXPERT_USED];
    const int8_t *xq[DS4_MAX_EXPERT_USED];
    const float *xscale[DS4_MAX_EXPERT_USED];
    uint64_t in_dim;
    uint64_t row_bytes[DS4_MAX_EXPERT_USED];
    uint64_t blocks;
    int n_expert;
} matvec_q8_0_accum_ctx;

typedef struct {
    float *out;
    const uint8_t *base[DS4_MAX_EXPERT_USED];
    const block_q8_K *xq[DS4_MAX_EXPERT_USED];
    uint64_t in_dim;
    uint64_t row_bytes[DS4_MAX_EXPERT_USED];
    int n_expert;
} matvec_q8_k_accum_ctx;

typedef struct {
    float *out;
    const uint8_t *base[DS4_MAX_EXPERT_USED];
    const block_q8_K *xq[DS4_MAX_EXPERT_USED];
    uint64_t in_dim;
    uint64_t row_bytes[DS4_MAX_EXPERT_USED];
    int n_expert;
} matvec_iq2_xxs_accum_ctx;

typedef struct {
    uint32_t token;
    uint32_t slot;
} ds4_expert_pair;

typedef struct {
    float *mid;
    const uint8_t *gate_base[DS4_MAX_EXPERT];
    const uint8_t *up_base[DS4_MAX_EXPERT];
    const block_q8_K *xq;
    const ds4_expert_pair *pairs;
    const uint32_t *pair_ids;
    const uint32_t *expert_offset;
    const uint32_t *active_expert;
    const float *pair_weight;
    float clamp;
    uint64_t in_dim;
    uint64_t out_dim;
    uint64_t gate_row_bytes[DS4_MAX_EXPERT];
    uint64_t up_row_bytes[DS4_MAX_EXPERT];
    uint64_t xq_blocks;
} matvec_q2_k_batch_mid_ctx;

typedef struct {
    float *mid;
    const uint8_t *gate_base[DS4_MAX_EXPERT];
    const uint8_t *up_base[DS4_MAX_EXPERT];
    const block_q8_K *xq;
    const ds4_expert_pair *pairs;
    const uint32_t *pair_ids;
    const uint32_t *expert_offset;
    const uint32_t *active_expert;
    const float *pair_weight;
    float clamp;
    uint64_t in_dim;
    uint64_t out_dim;
    uint64_t gate_row_bytes[DS4_MAX_EXPERT];
    uint64_t up_row_bytes[DS4_MAX_EXPERT];
    uint64_t xq_blocks;
} matvec_iq2_xxs_batch_mid_ctx;

typedef struct {
    float *mid;
    const uint8_t *gate_base[DS4_MAX_EXPERT];
    const uint8_t *up_base[DS4_MAX_EXPERT];
    const block_q8_K *xq;
    const ds4_expert_pair *pairs;
    const uint32_t *pair_ids;
    const uint32_t *expert_offset;
    const uint32_t *active_expert;
    const float *pair_weight;
    float clamp;
    uint64_t in_dim;
    uint64_t out_dim;
    uint64_t xq_blocks;
    uint64_t gate_row_bytes[DS4_MAX_EXPERT];
    uint64_t up_row_bytes[DS4_MAX_EXPERT];
} matvec_q8_k_batch_mid_ctx;

typedef struct {
    float *mid;
    const uint8_t *gate_base[DS4_MAX_EXPERT];
    const uint8_t *up_base[DS4_MAX_EXPERT];
    const int8_t *xq;
    const float *xscale;
    const ds4_expert_pair *pairs;
    const uint32_t *pair_ids;
    const uint32_t *expert_offset;
    const uint32_t *active_expert;
    const float *pair_weight;
    float clamp;
    uint64_t in_dim;
    uint64_t out_dim;
    uint64_t blocks;
    uint64_t gate_row_bytes[DS4_MAX_EXPERT];
    uint64_t up_row_bytes[DS4_MAX_EXPERT];
} matvec_q8_0_batch_mid_ctx;

typedef struct {
    const float *mid;
    block_q8_K *midq;
    uint64_t down_in_dim;
    uint64_t down_blocks;
} quantize_mid_pairs_ctx;

typedef struct {
    float *down_pair;
    const uint8_t *base[DS4_MAX_EXPERT];
    const block_q8_K *midq;
    const uint32_t *pair_ids;
    const uint32_t *expert_offset;
    const uint32_t *active_expert;
    uint64_t in_dim;
    uint64_t out_dim;
    uint64_t row_bytes[DS4_MAX_EXPERT];
    uint64_t midq_blocks;
} matvec_q2_k_batch_down_ctx;

typedef struct {
    float *moe;
    const uint8_t *base[DS4_MAX_EXPERT];
    const block_q8_K *midq;
    const ds4_expert_pair *pairs;
    const uint32_t *pair_ids;
    const uint32_t *expert_offset;
    const uint32_t *active_expert;
    uint32_t n_active;
    uint32_t n_tok;
    uint64_t in_dim;
    uint64_t out_dim;
    uint64_t row_bytes[DS4_MAX_EXPERT];
    uint64_t midq_blocks;
} matvec_q2_k_batch_accum_rows_ctx;

typedef struct {
    float *mid;
    const uint8_t *gate_base[DS4_MAX_EXPERT_USED];
    const uint8_t *up_base[DS4_MAX_EXPERT_USED];
    const block_q8_K *xq;
    float expert_weight[DS4_MAX_EXPERT_USED];
    float clamp;
    uint64_t in_dim;
    uint64_t out_dim;
    uint64_t gate_row_bytes[DS4_MAX_EXPERT_USED];
    uint64_t up_row_bytes[DS4_MAX_EXPERT_USED];
    int n_expert;
} matvec_q4_k_mid_ctx;

typedef struct {
    float *out;
    const uint8_t *base[DS4_MAX_EXPERT_USED];
    const block_q8_K *xq[DS4_MAX_EXPERT_USED];
    uint64_t in_dim;
    uint64_t row_bytes[DS4_MAX_EXPERT_USED];
    int n_expert;
} matvec_q4_k_accum_ctx;

typedef struct {
    float *out;
    const uint8_t *base;
    const block_q8_K *xq;
    uint64_t in_dim;
    uint64_t row_bytes;
    uint32_t type;
} matvec_q5_q6_k_ctx;

typedef struct {
    float *mid;
    const uint8_t *gate_base[DS4_MAX_EXPERT_USED];
    const uint8_t *up_base[DS4_MAX_EXPERT_USED];
    const block_q8_K *xq;
    float expert_weight[DS4_MAX_EXPERT_USED];
    float clamp;
    uint64_t in_dim;
    uint64_t out_dim;
    uint64_t gate_row_bytes[DS4_MAX_EXPERT_USED];
    uint64_t up_row_bytes[DS4_MAX_EXPERT_USED];
    uint32_t gate_type;
    uint32_t up_type;
    int n_expert;
} matvec_q5_q6_k_mid_ctx;

typedef struct {
    float *out;
    const uint8_t *base[DS4_MAX_EXPERT_USED];
    const block_q8_K *xq[DS4_MAX_EXPERT_USED];
    uint64_t in_dim;
    uint64_t row_bytes[DS4_MAX_EXPERT_USED];
    uint32_t type;
    int n_expert;
} matvec_q5_q6_k_accum_ctx;

typedef struct {
    float *mid;
    const uint8_t *gate_base[DS4_MAX_EXPERT];
    const uint8_t *up_base[DS4_MAX_EXPERT];
    const block_q8_K *xq;
    const ds4_expert_pair *pairs;
    const uint32_t *pair_ids;
    const uint32_t *expert_offset;
    const uint32_t *active_expert;
    const float *pair_weight;
    float clamp;
    uint64_t in_dim;
    uint64_t out_dim;
    uint64_t gate_row_bytes[DS4_MAX_EXPERT];
    uint64_t up_row_bytes[DS4_MAX_EXPERT];
    uint64_t xq_blocks;
} matvec_q4_k_batch_mid_ctx;

typedef struct {
    float *moe;
    const uint8_t *base[DS4_MAX_EXPERT];
    const block_q8_K *midq;
    const ds4_expert_pair *pairs;
    const uint32_t *pair_ids;
    const uint32_t *expert_offset;
    const uint32_t *active_expert;
    uint32_t n_active;
    uint32_t n_tok;
    uint64_t in_dim;
    uint64_t out_dim;
    uint64_t row_bytes[DS4_MAX_EXPERT];
    uint64_t midq_blocks;
} matvec_q4_k_batch_accum_rows_ctx;

typedef struct {
    float *moe;
    const uint8_t *base[DS4_MAX_EXPERT];
    const block_q8_K *midq;
    const ds4_expert_pair *pairs;
    const uint32_t *pair_ids;
    const uint32_t *expert_offset;
    const uint32_t *active_expert;
    uint32_t n_active;
    uint32_t n_tok;
    uint64_t in_dim;
    uint64_t out_dim;
    uint64_t row_bytes[DS4_MAX_EXPERT];
    uint64_t midq_blocks;
} matvec_iq2_xxs_batch_accum_rows_ctx;

typedef struct {
    float *moe;
    const uint8_t *base[DS4_MAX_EXPERT];
    const block_q8_K *midq;
    const ds4_expert_pair *pairs;
    const uint32_t *pair_ids;
    const uint32_t *expert_offset;
    const uint32_t *active_expert;
    uint32_t n_active;
    uint32_t n_tok;
    uint64_t in_dim;
    uint64_t out_dim;
    uint64_t row_bytes[DS4_MAX_EXPERT];
    uint64_t midq_blocks;
} matvec_q8_k_batch_accum_rows_ctx;

typedef struct {
    float *moe;
    const uint8_t *base[DS4_MAX_EXPERT];
    const int8_t *midq;
    const float *midscale;
    const ds4_expert_pair *pairs;
    const uint32_t *pair_ids;
    const uint32_t *expert_offset;
    const uint32_t *active_expert;
    uint32_t n_active;
    uint32_t n_tok;
    uint64_t in_dim;
    uint64_t out_dim;
    uint64_t row_bytes[DS4_MAX_EXPERT];
    uint64_t blocks;
} matvec_q8_0_batch_accum_rows_ctx;

typedef struct {
    float *moe;
    const float *down_pair;
    uint32_t n_tok;
    uint64_t out_dim;
} sum_down_pairs_ctx;

typedef struct {
    float       *out_hc;
    const float *block_out;
    const float *residual_hc;
    const float *post;
    const float *comb;
    uint64_t     hc_dim;
    uint32_t     n_embd;
    uint32_t     n_hc;
} hc_post_batch_ctx;

typedef struct {
    float       *out_hc;
    const float *moe;
    const float *shared;
    const float *residual_hc;
    const float *post;
    const float *comb;
    uint64_t     hc_dim;
    uint32_t     n_embd;
    uint32_t     n_hc;
} hc_post_sum_batch_ctx;

typedef struct {
    const ds4_model *model;
    const ds4_tensor *fn;
    const ds4_tensor *scale;
    const ds4_tensor *base;
    const ds4_tensor *norm_w;
    const float *inp_hc;
    float *residual_hc;
    float *cur;
    float *norm;
    float *post;
    float *comb;
    uint64_t hc_dim;
    uint32_t n_hc;
} hc_pre_norm_batch_ctx;

typedef struct {
    float            *x;
    uint64_t          stride;
    uint32_t          n_head;
    uint32_t          head_dim;
    uint32_t          n_rot;
    uint32_t          pos0;
    uint32_t          il;
    bool              inverse;
} rope_tail_batch_ctx;

typedef struct {
    float *mid;
    const float *gate;
    const float *up;
    uint64_t n;
    float clamp;
} swiglu_batch_ctx;

typedef struct {
    float *moe;
    const ds4_model *model;
    const ds4_layer_weights *layer;
    const float *norm;
    const int *token_ids;
    uint64_t expert_in_dim;
    uint64_t down_in_dim;
    uint32_t il;
    bool routed_q8_0;
} routed_moe_tokens_ctx;

typedef struct {
    float *out_hc;
    const ds4_model *model;
    const ds4_layer_weights *layer;
    const float *inp_hc;
    const int *token_ids;
    const float *steering_dirs;
    float steering_scale;
    uint64_t hc_dim;
    uint32_t il;
} layer_ffn_tokens_ctx;

typedef struct {
    float *raw_kv;
    uint32_t n_raw;
    uint32_t cap_raw;

    uint32_t compress_ratio;
    uint32_t comp_cap;
    uint32_t n_comp;
    float *attn_comp_kv;
    float *attn_state_kv;
    float *attn_state_score;

    uint32_t n_index_comp;
    float *index_comp_kv;
    float *index_state_kv;
    float *index_state_score;
} ds4_layer_cache;

typedef struct {
    ds4_layer_cache layer[DS4_MAX_LAYER];
    uint32_t head_dim;
} ds4_kv_cache;

#define DS4_CUDA_TP_DEFAULT_PREFILL_CHUNK 2048u

typedef struct {
    float             * out_heads;
    const ds4_model   * model;
    const ds4_layer_weights * layer;
    const float       * q;
    const float       * raw_kv;
    const float       * comp_kv;
    const uint32_t    * comp_counts;
    const uint8_t     * allowed_mask;
    const uint8_t     * allowed_bits;
    uint64_t            allowed_stride;
    uint32_t            n_tok;
    uint32_t            raw_cap;
} layer_attention_prefix_batch_ctx;

typedef struct {
    float *mid;
    const float *x;
    const uint8_t *gate_base[DS4_MAX_EXPERT_USED];
    const uint8_t *up_base[DS4_MAX_EXPERT_USED];
    float expert_weight[DS4_MAX_EXPERT_USED];
    uint64_t in_dim;
    uint64_t out_dim;
    uint64_t gate_row_bytes[DS4_MAX_EXPERT_USED];
    uint64_t up_row_bytes[DS4_MAX_EXPERT_USED];
    uint32_t gate_type;
    uint32_t up_type;
    uint32_t n_expert;
    float clamp;
} glm_routed_moe_f32_mid_ctx;

typedef struct {
    float *out;
    const float *mid;
    const uint8_t *down_base[DS4_MAX_EXPERT_USED];
    uint64_t in_dim;
    uint64_t out_dim;
    uint64_t down_row_bytes[DS4_MAX_EXPERT_USED];
    uint32_t down_type;
    uint32_t n_expert;
} glm_routed_moe_f32_down_ctx;
#ifndef DS4_NO_GPU
#if defined(__APPLE__)
#define DS4_GPU_ATTN_COMP_CACHE_F16 1
#endif
#if defined(__APPLE__)
#else
#define DS4_GPU_ATTN_COMP_CACHE_F16 0
#endif
#define DS4_GPU_GLM_COMPACT_CACHE_F16 1

enum { DS4_STREAMING_PREFILL_CACHE_SEED_MAX_TOKENS = 64 };

typedef struct {
    ds4_gpu_tensor *cur_hc_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *flat_hc_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *hc_mix_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *hc_split_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *hc_pre_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *hc_post_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *hc_comb_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *attn_cur_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *attn_norm_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *qr_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *qr_norm_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *q_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *kv_raw_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *kv_by_tier[DS4_MAX_GPUS];
    int active_tier;
    const int *placement;

    ds4_gpu_tensor *layer_raw_cache[DS4_MAX_LAYER];
    ds4_gpu_tensor *layer_attn_comp_cache[DS4_MAX_LAYER];
    ds4_gpu_tensor *layer_attn_state_kv[DS4_MAX_LAYER];
    ds4_gpu_tensor *layer_attn_state_score[DS4_MAX_LAYER];
    ds4_gpu_tensor *layer_index_comp_cache[DS4_MAX_LAYER];
    ds4_gpu_tensor *layer_index_state_kv[DS4_MAX_LAYER];
    ds4_gpu_tensor *layer_index_state_score[DS4_MAX_LAYER];
    ds4_gpu_tensor *layer_raw_cache_tp[DS4_MAX_LAYER];
    ds4_gpu_tensor *layer_attn_comp_cache_tp[DS4_MAX_LAYER];

    ds4_gpu_tensor *spec_attn_state_kv[DS4_MAX_LAYER];
    ds4_gpu_tensor *spec_attn_state_score[DS4_MAX_LAYER];
    ds4_gpu_tensor *spec_index_state_kv[DS4_MAX_LAYER];
    ds4_gpu_tensor *spec_index_state_score[DS4_MAX_LAYER];
    ds4_gpu_tensor *spec_prefix1_attn_state_kv[DS4_MAX_LAYER];
    ds4_gpu_tensor *spec_prefix1_attn_state_score[DS4_MAX_LAYER];
    ds4_gpu_tensor *spec_prefix1_index_state_kv[DS4_MAX_LAYER];
    ds4_gpu_tensor *spec_prefix1_index_state_score[DS4_MAX_LAYER];
    ds4_gpu_tensor *spec_logits;
    uint32_t layer_n_comp[DS4_MAX_LAYER];
    uint32_t layer_n_index_comp[DS4_MAX_LAYER];
    uint32_t spec_prefix_n_comp[DS4_SPEC_PREFIX_SLOTS][DS4_MAX_LAYER];
    uint32_t spec_prefix_n_index_comp[DS4_SPEC_PREFIX_SLOTS][DS4_MAX_LAYER];
    bool spec_capture_prefixes;
    bool spec_prefix_lazy;
    bool spec_prefix_state_valid[DS4_SPEC_PREFIX_SLOTS][DS4_MAX_LAYER];
    uint32_t stage_verify_pos;
    uint32_t stage_verify_rows;
    uint32_t raw_cap;
    uint32_t comp_cap;
    uint32_t layer_comp_cap[DS4_MAX_LAYER];
    uint32_t attn_comp_stage_cap;

    ds4_gpu_tensor *comp_kv_cur_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *comp_sc_cur_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *index_comp_kv_cur_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *index_comp_sc_cur_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *attn_comp_stage_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *indexer_q_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *indexer_weights_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *indexer_scores_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *comp_mask_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *comp_selected_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *heads_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *attn_low_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *attn_out_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *after_attn_hc_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *ffn_cur_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *ffn_norm_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *shared_gate_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *shared_up_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *shared_mid_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *shared_out_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *router_logits_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *router_probs_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *router_selected_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *router_weights_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *routed_gate_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *routed_up_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *routed_mid_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *routed_down_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *routed_out_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *ffn_out_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *after_ffn_hc_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *output_pre_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *output_weights_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *output_embd_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *output_norm_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *logits_by_tier[DS4_MAX_GPUS];
    int head_tier;

    ds4_gpu_tensor *dspark_hc_mean_weights;
    ds4_gpu_tensor *dspark_hc_mean_rows;
    ds4_gpu_tensor *dspark_target_hidden;
    ds4_gpu_tensor *dspark_target_hidden_batch;
    ds4_gpu_tensor *dspark_stage0_packed;
    ds4_gpu_tensor *dspark_stage0_proj;
    ds4_gpu_tensor *dspark_main_x;
    ds4_gpu_tensor *dspark_draft_tokens;
    ds4_gpu_tensor *dspark_mk_state;
    ds4_gpu_tensor *dspark_mk_partials;
    ds4_gpu_tensor *dspark_draft_hc;
    ds4_gpu_tensor *dspark_target_hc;
    ds4_gpu_tensor *dspark_stage_input_hc;
    ds4_gpu_tensor *dspark_stage_output_hc;
    ds4_gpu_tensor *dspark_position_ids;
    ds4_gpu_tensor *dspark_raw_cache[DS4_DSPARK_MAX_STAGES];
    uint32_t dspark_cache_cap;
    uint32_t dspark_cache_start;
    uint32_t dspark_cache_token_start;
    uint32_t dspark_cache_len;
    uint32_t dspark_target_layer_count;
    uint32_t dspark_block_size;
    uint32_t dspark_target_layers[DS4_DSPARK_MAX_TARGET_LAYERS];
    uint32_t dspark_capture_mask;
    uint32_t dspark_capture_checkpoint_len;
    uint32_t dspark_capture_batch_mask;
    uint32_t dspark_capture_batch_start;
    uint32_t dspark_capture_batch_tokens;
    bool dspark_capture_valid;
    bool dspark_capture_batch_valid;
    int dspark_exec_tier;
    bool dspark_capture_enabled;
    bool verify_small_batch_tp;
    uint32_t pipeline_capture_chunk_start;
    uint32_t pipeline_capture_chunk_len;
    bool ssd_streaming;

    ds4_gpu_tensor *mtp_embed;
    ds4_gpu_tensor *mtp_enorm;
    ds4_gpu_tensor *mtp_eproj;
    ds4_gpu_tensor *mtp_eproj_hc;
    ds4_gpu_tensor *mtp_hnorm_hc;
    ds4_gpu_tensor *mtp_hproj_hc;
    ds4_gpu_tensor *mtp_input_hc;
    ds4_gpu_tensor *mtp_state_hc;
    ds4_gpu_tensor *mtp_next_hc;
    ds4_gpu_tensor *mtp_raw_cache;
    uint32_t mtp_n_raw;
    uint32_t prefill_cap;
    uint32_t raw_window;
    uint32_t batch_token_offset;

    ds4_gpu_tensor *prefill_tokens_by_tier[DS4_MAX_GPUS];
    int emb_tier;
    ds4_gpu_tensor *batch_cur_hc_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *batch_next_hc_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *batch_flat_hc_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *batch_hc_mix_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *batch_hc_split_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *batch_attn_cur_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *batch_attn_norm_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *batch_qr_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *batch_qr_norm_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *batch_q_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *batch_kv_raw_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *batch_kv_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *batch_comp_kv_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *batch_comp_sc_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *batch_indexer_q_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *batch_indexer_weights_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *batch_heads_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *batch_attn_low_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *batch_attn_out_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *batch_group_tmp_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *batch_low_tmp_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *batch_after_attn_hc_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *batch_ffn_cur_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *batch_ffn_norm_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *batch_shared_gate_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *batch_shared_up_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *batch_shared_mid_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *batch_shared_out_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *batch_router_logits_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *batch_router_probs_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *batch_router_selected_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *batch_router_weights_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *batch_routed_gate_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *batch_routed_up_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *batch_routed_mid_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *batch_routed_down_by_tier[DS4_MAX_GPUS];
    ds4_gpu_tensor *batch_routed_out_by_tier[DS4_MAX_GPUS];
    bool batch_routed_mid_is_f16;
    ds4_gpu_tensor *batch_ffn_out_by_tier[DS4_MAX_GPUS];
    bool owns_prefill_workspace;
    bool materialize_ffn_out;
    ds4_gpu_tensor *directional_steering_dirs_by_tier[DS4_MAX_GPUS];
    float directional_steering_attn_scale;
    float directional_steering_ffn_scale;
    bool directional_steering_drafting;
    bool cuda_tp_decode;
    bool cuda_tp_attn;
    bool cuda_tp_attn_peer_read;
    bool cuda_tp_attn_heads;
    bool cuda_tp_attn_cache_dup;
    bool cuda_tp_moe;
    bool cuda_tp_ep;
    bool cuda_tp_ep_pack_exact;
    bool cuda_tp_moe_delay_reduce;
    bool cuda_tp_moe_copy3_handoff;
    bool cuda_tp_moe_pack_handoff;
    bool cuda_tp_moe_peer_read;
    bool cuda_tp_moe_peer_router;
    bool cuda_tp_shared;
    bool cuda_tp_shared_fold;
    bool cuda_tp_q;
    bool cuda_tp_output;
    bool cuda_tp_prefill_ffn;
    bool cuda_tp_prefill_attn_output;
    bool cuda_q_norm_rope_fuse;
    bool cuda_qkv_kv_rope_fuse;
    bool cuda_qkv_pair;
    bool cuda_tp_attn_out_hc_fuse;
    bool shared_gate_up_swiglu_fuse;
    bool decode_stage_profile;
    bool decode_index_stage_profile;
    bool output_stage_profile;
    ds4_gpu_tensor *tp_peer_tmp_by_tier[DS4_MAX_GPUS];
    uint32_t power_percent;
    double prefill_layer_avg_sec[DS4_MAX_LAYER];
    double decode_token_avg_sec;
    bool quality;
    bool mtp_enabled;
    ds4_gpu_tensor *batch_q_half_by_tier[DS4_MAX_GPUS];
    bool tp_half_attn_f16[DS4_MAX_GPUS];
    bool tp_half_shared_f16[DS4_MAX_GPUS];
    bool tp_half_row_split_ffn[DS4_MAX_GPUS];
    ds4_gpu_tensor *prefill_seed_router_selected;
    uint32_t prefill_seed_tokens;
    uint64_t prefill_selected_profile_rows;
    uint64_t prefill_selected_profile_unique;
    uint64_t prefill_selected_profile_selected_bytes;
    uint64_t prefill_selected_profile_full_bytes;
    uint32_t prefill_selected_profile_layers;
    uint32_t prefill_selected_profile_min_unique;
    uint32_t prefill_selected_profile_max_unique;
    uint32_t streaming_preload_experts;
    bool ssd_streaming_cold;
    bool streaming_static_decode_map_current;
    float *cpu_router_norm;

    uint32_t tp_world;
    uint32_t tp_rank;
    ds4_gpu_tensor **tp_out;
    ds4_gpu_tensor **tp_in;
    ds4_gpu_tensor ***tp_in_peer;
    ds4_gpu_tensor ***tp_batch_in_peer;
    ds4_gpu_tensor **tp_batch_out;
    ds4_gpu_tensor **tp_batch_in;
    uint32_t tp_batch_rows;
    uint32_t tp_bound_world, tp_bound_batch_rows;
    ds4_gpu_tensor *tp_zero;
    ds4_gpu_tensor *tp_logits_half;
    uint32_t tp_vocab_v0, tp_vocab_nv;
    ds4_gpu_tensor *tp_bounce_out;
    ds4_gpu_tensor *tp_bounce_in;

    const void *vision_model_map;
    uint64_t vision_model_size;
    const ds4_deepseek4_vision_weights *deepseek4_vision_weights;
    const int32_t *prefill_host_tokens;
    uint32_t prefill_host_pos0;
    uint32_t prefill_host_count;
    bool prefill_has_visual;
    const ds4_vision_span *prefill_vision_spans;
    size_t prefill_vision_span_count;

    bool hc_expand_pending;
    ds4_gpu_tensor *hc_expand_out;
    const ds4_gpu_tensor *hc_expand_block_out;
    const ds4_gpu_tensor *hc_expand_block_add;
    const ds4_gpu_tensor *hc_expand_residual;
    const ds4_gpu_tensor *hc_expand_post;
    const ds4_gpu_tensor *hc_expand_comb;

    bool vrow_carry_kv_rope_fused;
    bool vrow_carry_indexed;
    bool vrow_comp_projected;
    bool vrow_index_q_projected;
    bool vrow_defer_q_rope;
    bool vtp_ffn_unfold;
    ds4_gpu_tensor *vrow_force_selected;
    bool vrow_comp_stored;
    bool vrow_defer_indexer;
    bool vrow_carry_index_deferred;
    uint32_t vrow_carry_index_n;
    ds4_gpu_tensor *spec_argmax;
    ds4_gpu_tensor *rows_logits;
    uint32_t vrow_carry_n_comp;
    uint32_t vrow_carry_n_selected;
    bool vrow_carry_kv_norm_store_fused;
    ds4_gpu_tensor *vrow_buf[48];
    ds4_gpu_tensor *vrow_view[48][16];
    uint32_t vrow_rows;
} ds4_gpu_graph;

#define DS4_GPU_PREFILL_WORKSPACE_FIELDS(X) \
    X(prefill_tokens)                       \
    X(batch_ffn_out)                        \
    X(batch_routed_out)                     \
    X(batch_routed_down)                    \
    X(batch_routed_mid)                     \
    X(batch_routed_up)                      \
    X(batch_routed_gate)                    \
    X(batch_router_weights)                 \
    X(batch_router_selected)                \
    X(batch_router_probs)                   \
    X(batch_router_logits)                  \
    X(batch_shared_out)                     \
    X(batch_shared_mid)                     \
    X(batch_shared_up)                      \
    X(batch_shared_gate)                    \
    X(batch_ffn_norm)                       \
    X(batch_ffn_cur)                        \
    X(batch_after_attn_hc)                  \
    X(batch_low_tmp)                        \
    X(batch_group_tmp)                      \
    X(batch_attn_out)                       \
    X(batch_attn_low)                       \
    X(batch_heads)                          \
    X(batch_indexer_weights)                \
    X(batch_indexer_q)                      \
    X(batch_comp_sc)                        \
    X(batch_comp_kv)                        \
    X(batch_kv)                             \
    X(batch_kv_raw)                         \
    X(batch_q)                              \
    X(batch_qr_norm)                        \
    X(batch_qr)                             \
    X(batch_attn_norm)                      \
    X(batch_attn_cur)                       \
    X(batch_hc_split)                       \
    X(batch_hc_mix)                         \
    X(batch_flat_hc)                        \
    X(batch_next_hc)                        \
    X(batch_cur_hc)

#define DS4_GPU_GRAPH_CLASS_P_ACCESSOR(name) \
static inline ds4_gpu_tensor *metal_graph_##name(const ds4_gpu_graph *g) { \
    return g->name##_by_tier[g->active_tier]; \
}

DS4_GPU_GRAPH_CLASS_P_ACCESSOR(cur_hc)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(batch_q_half)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(flat_hc)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(hc_mix)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(hc_split)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(hc_pre)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(hc_post)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(hc_comb)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(attn_cur)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(attn_norm)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(qr)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(qr_norm)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(q)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(kv_raw)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(kv)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(comp_kv_cur)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(comp_sc_cur)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(index_comp_kv_cur)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(index_comp_sc_cur)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(attn_comp_stage)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(indexer_q)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(indexer_weights)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(indexer_scores)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(comp_mask)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(comp_selected)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(heads)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(attn_low)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(attn_out)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(after_attn_hc)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(ffn_cur)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(ffn_norm)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(shared_gate)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(shared_up)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(shared_mid)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(shared_out)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(router_logits)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(router_probs)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(router_selected)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(router_weights)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(routed_gate)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(routed_up)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(routed_mid)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(routed_down)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(routed_out)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(ffn_out)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(after_ffn_hc)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(batch_cur_hc)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(batch_next_hc)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(batch_flat_hc)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(batch_hc_mix)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(batch_hc_split)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(batch_attn_cur)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(batch_attn_norm)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(batch_qr)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(batch_qr_norm)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(batch_q)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(batch_kv_raw)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(batch_kv)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(batch_comp_kv)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(batch_comp_sc)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(batch_indexer_q)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(batch_indexer_weights)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(batch_heads)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(batch_attn_low)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(batch_attn_out)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(batch_group_tmp)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(batch_low_tmp)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(batch_after_attn_hc)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(batch_ffn_cur)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(batch_ffn_norm)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(batch_shared_gate)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(batch_shared_up)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(batch_shared_mid)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(batch_shared_out)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(batch_router_logits)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(batch_router_probs)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(batch_router_selected)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(batch_router_weights)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(batch_routed_gate)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(batch_routed_up)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(batch_routed_mid)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(batch_routed_down)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(batch_routed_out)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(batch_ffn_out)
DS4_GPU_GRAPH_CLASS_P_ACCESSOR(directional_steering_dirs)
#ifdef DS4_NO_GPU
typedef struct ds4_decode_graph_key {
    uint32_t il;
    uint32_t island;
    uint32_t variant;
    uint32_t _pad;
    void    *cur_hc;
    void    *after_attn_hc;
    void    *after_ffn_hc;
    void    *attn_norm;
} ds4_decode_graph_key;
#endif

typedef struct {
    int init;
    const char *prefix;
    const char *name;
    int layer_set;
    uint32_t layer;
    int pos_set;
    uint32_t pos;
} metal_graph_debug_config;

typedef struct {
    uint64_t off;
    uint64_t size;
} metal_graph_stream_pagein_range;

typedef struct {
    pthread_t thread;
    const ds4_model *model;
    metal_graph_stream_pagein_range *ranges;
    pthread_t *threads;
    struct metal_graph_stream_pagein_worker *workers;
    uint32_t n_ranges;
    uint32_t n_threads;
    uint32_t layer;
    uint32_t n_tokens;
    uint32_t unique;
    uint64_t bytes;
    uint64_t touched;
    double read_ms;
    double thread_ms;
    bool profile;
    bool madvise_only;
    bool pread_only;
    bool readahead_only;
    bool started;
    bool ok;
    uint8_t sink;
} metal_graph_stream_pagein_job;

typedef struct metal_graph_stream_pagein_worker {
    metal_graph_stream_pagein_job *job;
    uint32_t first;
    uint32_t stride;
    uint64_t touched;
    double thread_ms;
    bool ok;
    uint8_t sink;
} metal_graph_stream_pagein_worker;
#ifdef DS4_ROCM_BUILD
enum { DS4_ROCM_STREAM_PREFILL_FULL_LAYER_MIN_TOKENS = 1024 };
enum { DS4_ROCM_STREAM_PREFILL_FULL_LAYER_MAX_SEED_TOKENS = 8 };

typedef struct rocm_graph_stream_layer_expert_load {
    pthread_t                 thread;
    bool                      active;
    bool                      ok;
    const ds4_model          *model;
    const ds4_layer_weights  *layer;
    uint32_t                  il;
    uint64_t                  gate_expert_bytes;
    uint64_t                  down_expert_bytes;
} rocm_graph_stream_layer_expert_load;
#endif
enum { DS4_STREAM_PREFILL_MAX_PREPARE_AHEAD = 4 };

typedef struct {
    metal_graph_stream_pagein_job job;
    uint32_t layer;
    bool active;
} metal_graph_stream_prepare_slot;

extern int ds4_gpu_kv_rope_fp8_fuse_available(void);

extern int ds4_gpu_decode_attn_rope_fuse_available(void);

extern int ds4_gpu_decode_attn_rope_fuse_used(void);

extern void ds4_gpu_set_decode_attn_rope_fuse(
        uint32_t head_dim, uint32_t n_rot, uint32_t pos0, uint32_t n_ctx_orig,
        bool inverse, float freq_base, float freq_scale, float ext_factor,
        float attn_factor, float beta_fast, float beta_slow);

extern int ds4_gpu_kv_rope_fp8_store_raw_tensor(
        ds4_gpu_tensor *kv, ds4_gpu_tensor *raw_cache, uint32_t raw_cap,
        uint32_t row, uint32_t head_dim, uint32_t n_rot, uint32_t pos0,
        uint32_t n_ctx_orig, bool inverse, float freq_base, float freq_scale,
        float ext_factor, float attn_factor, float beta_fast, float beta_slow);

typedef struct metal_graph_selected_async_load {
    bool                      active;
    bool                      ok;
    bool                      ids_ok;
    ds4_gpu_tensor           *router_selected;
    const ds4_model          *model;
    const ds4_layer_weights  *layer;
    uint32_t                  il;
    uint64_t                  event_value;
    uint64_t                  gate_expert_bytes;
    uint64_t                  down_expert_bytes;
    int32_t                   selected_ids[DS4_MAX_EXPERT_USED];
} metal_graph_selected_async_load;
#ifdef DS4_ROCM_BUILD
typedef struct rocm_graph_batch_selected_async_load {
    bool                      active;
    bool                      ok;
    const ds4_gpu_tensor     *selected;
    const ds4_model          *model;
    const ds4_layer_weights  *layer;
    uint32_t                  il;
    uint32_t                  n_tokens;
    uint64_t                  event_value;
    uint64_t                  gate_expert_bytes;
    uint64_t                  down_expert_bytes;
    int32_t                  *selected_ids;
} rocm_graph_batch_selected_async_load;
#endif
typedef enum {
    METAL_DECODE_LAYER_FULL = 0,
    METAL_DECODE_LAYER_TO_FFN,
    METAL_DECODE_LAYER_FROM_ATTN_PRE_TO_FFN,
    METAL_DECODE_LAYER_FROM_ATTN_PRE_TO_ATTN,
    METAL_DECODE_LAYER_TO_QKV,
    METAL_DECODE_LAYER_FROM_QKV_TO_ATTN,
    METAL_DECODE_LAYER_FROM_QA_KV_RAW_TO_SHARED_MID,
    METAL_DECODE_LAYER_FROM_KV_STORE_TO_ATTN,
    METAL_DECODE_LAYER_FROM_QA_KV_RAW_TO_QB,
    METAL_DECODE_LAYER_FROM_QB_TO_ATTN_OUT,
    METAL_DECODE_LAYER_FROM_ATTN_OUT_TO_SHARED_MID,
    METAL_DECODE_LAYER_FROM_QB_TO_ATTN,
    METAL_DECODE_LAYER_FROM_ATTN_TO_ATTN_OUT,
    METAL_DECODE_LAYER_FROM_ATTN_TO_FFN,
    METAL_DECODE_LAYER_TO_ROUTER,
    METAL_DECODE_LAYER_TO_SHARED_MID,
    METAL_DECODE_LAYER_FROM_ROUTER,
    METAL_DECODE_LAYER_FROM_ATTN_OUT_TO_ROUTER,
    METAL_DECODE_LAYER_FROM_ROUTER_TO_SHARED_MID,
    METAL_DECODE_LAYER_FROM_ATTN_OUT_TO_FFN_GATE,
    METAL_DECODE_LAYER_FROM_ROUTER_TO_FFN_GATE,
} metal_decode_layer_phase;

#define DS4_V4_FUSED_QKV_NSG 4
#define DS4_V4_ROW_DUMP_SLOTS (3u * (uint32_t)DS4_N_LAYER + 1u)
#define DS4_V4_ROW_DUMP_PARTIAL(il) ((uint32_t)DS4_N_LAYER + 1u + (uint32_t)(il))
#define DS4_V4_ROW_DUMP_AFTER_ATTN(il) (2u * (uint32_t)DS4_N_LAYER + 1u + (uint32_t)(il))

#define DS4_V4_ROW_DUMP_ROWS 16u
#define DS4_V4_ROW_DUMP_SLOTS_MAX (3u * 64u + 1u)

typedef struct {
    uint64_t row_seq[2];
    uint64_t reduce_seq[2];
    uint32_t pos[2];
    uint32_t rows[2];
    uint32_t start;
} metal_graph_halves_state;

typedef struct {
    int id0;
    int id1;
    float value0;
    float value1;
    bool valid;
    bool fast_attention;
} metal_graph_top2_result;

#define DS4_HG_N 10

typedef struct {
    const uint8_t *data;
    const int8_t *xq;
    const float *xscale;
    const float *logits;
    uint64_t in_dim;
    uint64_t blocks;
    uint64_t rows_per_slot;
    uint32_t best_idx[DS4_MAX_THREADS];
    float best_val[DS4_MAX_THREADS];
} dspark_markov_q8_0_argmax_ctx;

typedef struct {
    int32_t  prev;
    uint32_t stopped;
    uint32_t produced;
    float    conf0;
    uint32_t stop_next;
    int32_t  tokens[15];
} ds4_dspark_draft_state_head;

typedef struct {
    float *gate_up_sum2;
    float *down_sum2;
    uint32_t gate_up_count[DS4_MAX_LAYER][DS4_MAX_EXPERT];
    uint32_t down_count[DS4_MAX_LAYER][DS4_MAX_EXPERT];
    float *ffn_norm_buf;
    float *routed_mid_buf;
    uint16_t *routed_mid_f16_buf;
    int   *selected_buf;
    float *sq_tmp;
    uint32_t cap_tokens;
    uint64_t observed_tokens;
    uint64_t observed_routes;
    uint32_t chunks;
    const char *dataset_path;
} ds4_imatrix_collector;

struct ds4_glm_gpu_graph;

typedef struct {
    int tier;
    uint32_t first_layer;
    uint32_t end_layer;
} metal_graph_prefill_stage;

typedef struct ds4_verify_suffix_timing {
    double upload_ms;
    double layer_ms;
    double head_ms;
    double read_ms;
    bool fused_head;
} ds4_verify_suffix_timing;

#define DS4_VROW_FIELDS(X) \
    X(flat_hc) X(hc_mix) X(hc_split) X(attn_cur) X(attn_norm) X(qr) \
    X(qr_norm) X(q) X(kv_raw) X(kv) X(comp_kv_cur) X(comp_sc_cur) \
    X(index_comp_kv_cur) X(index_comp_sc_cur) X(attn_comp_stage) \
    X(indexer_q) X(indexer_weights) X(indexer_scores) X(comp_mask) \
    X(comp_selected) X(heads) X(attn_low) X(attn_out) X(after_attn_hc) \
    X(ffn_cur) X(ffn_norm) X(shared_gate) X(shared_up) X(shared_mid) \
    X(shared_out) X(router_logits) X(router_probs) X(router_selected) \
    X(router_weights) X(routed_gate) X(routed_up) X(routed_mid) \
    X(routed_down) X(routed_out) X(ffn_out) \
    X(output_pre) X(output_weights) X(output_embd) X(output_norm)
enum {
#define DS4_VROW_ENUM(name) DS4_VROW_##name,
    DS4_VROW_FIELDS(DS4_VROW_ENUM)
#undef DS4_VROW_ENUM
    DS4_VROW_COUNT
};
#define DS4_VROW_MAX 16u

typedef struct {
#define DS4_VROW_SAVED(name) ds4_gpu_tensor *name;
    DS4_VROW_FIELDS(DS4_VROW_SAVED)
#undef DS4_VROW_SAVED
    ds4_gpu_tensor *hc_pre, *hc_post, *hc_comb;
    ds4_gpu_tensor *row_hc_pre, *row_hc_post, *row_hc_comb;
    int tier;
} ds4_vrow_saved;

#define DS4_GLM_METAL_FULL_ATTN_DEFAULT_CONTEXT 4096u
#define DS4_GLM_METAL_STREAMING_FULL_ATTN_CONTEXT 8192u
#define DS4_GLM_METAL_FULL_ATTN_LAYER_FLUSH_CONTEXT 2048u
#define DS4_GLM_METAL_DISPLAY_PROGRESS_LAYER_TOKENS 32u
#define DS4_GLM_METAL_SMALL_PREFILL_STAGE_SYNC_TOKENS 0u
#define DS4_GLM_METAL_LONG_CONTEXT_THRESHOLD 65536u
#define DS4_GLM_METAL_LONG_CONTEXT_FULL_ATTN_CONTEXT 4096u
#define DS4_GLM_METAL_INDEXED_PREFILL_CHUNK_TOKENS 4096u
#define DS4_GLM_METAL_INDEXED_PREFILL_SCORE_SCRATCH_MB 256u
#define DS4_GLM53_INDEX_POOL_SIZE 4u
#define DS4_GLM53_PREFILL_CHUNK_TOKENS 8192u
#endif
typedef struct ds4_vocab ds4_vocab;

typedef struct {
    ds4_str key;
    int value;
    bool used;
} str_i32_entry;

typedef struct {
    str_i32_entry *entry;
    uint64_t cap;
    uint64_t used;
} str_i32_table;
enum { DS4_ROWS_MAX_WORLD = DS4_ROWS_PLAN_RANKS, DS4_ROWS_TRAIL_CAP = 3 * DS4_ROWS_MAX_WORLD * DS4_MAX_LAYER };
typedef struct {
    struct { uint64_t seq; uint32_t il, peer, kind; } item[DS4_ROWS_TRAIL_CAP];
    uint32_t n;
} ds4_rows_trail;
typedef enum { DS4_ROWS_FFN_RANK_ORDER, DS4_ROWS_FFN_PEERS_FIRST } ds4_rows_ffn_order;
typedef struct {
    void *ctx;
    uint32_t world, me;
    ds4_rows_ffn_order order;
    bool one_pass, own_partial_without_experts, rows_home;
    uint64_t input_row_bytes, partial_row_bytes, partial_elem_bytes;
    uint32_t tail_min_rows, rank_min_rows;
    bool (*runs_experts)(void *ctx, uint32_t rank);
    uint32_t (*rows_of)(void *ctx, uint32_t rank);
    uint32_t (*gate_rows)(void *ctx, uint32_t peer, bool partial);
    ds4_gpu_tensor *(*input_view)(void *ctx, uint32_t rank);
    bool (*input_ready)(void *ctx);
    bool (*own_early)(void *ctx);
    bool (*input_arrived)(void *ctx, uint32_t rank);
    bool (*experts)(void *ctx, uint32_t rank);
    ds4_gpu_tensor *(*partial_out)(void *ctx, uint32_t rank);
    ds4_gpu_tensor *(*partial_in)(void *ctx, uint32_t rank);
    bool (*partial_ready)(void *ctx, uint32_t peer);
    bool (*partial_arrived)(void *ctx, uint32_t rank);
    ds4_gpu_tensor *(*partial_sum)(void *ctx, uint32_t rank);
    bool (*partial_add)(void *ctx, ds4_gpu_tensor *dst, const ds4_gpu_tensor *a, const ds4_gpu_tensor *b,
                        uint32_t elems);
} ds4_rows_ffn_ops;

#ifdef DS4_HAS_DEEPSEEK41_GPU
#define DS41_PREFILL_CAP 8192u
#define DS41_INDEX_BATCH 32u
#define DS41_PREFILL_STORAGE(X) \
    X(residual, DS4_N_HC * DS4_N_EMBD) \
    X(pre, DS4_N_HC) X(selected_comp, DS4_N_INDEXER_TOP_K) \
    X(selected, DS4_N_EXPERT_USED) \
    X(after_attn, DS4_N_HC * DS4_N_EMBD) X(ffn_split, 24) \
    X(attn_split, 24) X(qr, DS4_N_LORA_Q) \
    X(q, DS4_N_HEAD * DS4_N_HEAD_DIM) X(kv, DS4_N_HEAD_DIM) \
    X(latent, DS4_N_HEAD_DIM) X(index_k, DS4_N_INDEXER_HEAD_DIM) \
    X(pool_kv, DS4_N_HEAD_DIM) X(pool_score, DS4_N_HEAD_DIM) \
    X(index_q, DS4_N_INDEXER_HEAD * DS4_N_INDEXER_HEAD_DIM) \
    X(index_weights, DS4_N_INDEXER_HEAD) \
    X(heads, DS4_N_HEAD * DS4_N_HEAD_DIM) X(low, DS4_N_OUT_GROUP * DS4_N_LORA_O) \
    X(block, DS4_N_EMBD) \
    X(mix, 24) X(x, DS4_N_EMBD) \
    X(norm, DS4_N_EMBD) X(route_logits, DS4_N_EXPERT) \
    X(route_probs, DS4_N_EXPERT) X(route_weights, DS4_N_EXPERT_USED) \
    X(mid, DS4_N_EXPERT_USED * DS4_N_FF_EXP) \
    X(block_mask, g->layer_end >= 20u ? (g->ctx + 7u) / 8u : 1u) \
    X(engram_rows, DS4_ENGRAM_COLS * DS4_ENGRAM_DIM)
#define DS41_PREFILL_ALIASES(X) \
    X(engram_kv, (DS4_N_HC + 1u) * DS4_N_EMBD) \
    X(flat_norm, DS4_N_HC * DS4_N_EMBD) \
    X(experts, DS4_N_EXPERT_USED * DS4_N_EMBD) \
    X(gate, DS4_N_EXPERT_USED * DS4_N_FF_EXP) \
    X(up, DS4_N_EXPERT_USED * DS4_N_FF_EXP) \
    X(shared_gate, DS4_N_FF_EXP) X(shared_up, DS4_N_FF_EXP) \
    X(shared_mid, DS4_N_FF_EXP) X(shared, DS4_N_EMBD) X(routed, DS4_N_EMBD)
#define DS41_PREFILL_ROWS(X) DS41_PREFILL_STORAGE(X) DS41_PREFILL_ALIASES(X)

typedef struct ds41_prefill_row {
#define DS41_ROW_FIELD(name, count) ds4_gpu_tensor *name;
    DS41_PREFILL_ROWS(DS41_ROW_FIELD)
#undef DS41_ROW_FIELD
} ds41_prefill_row;

#define DS41_COMP_F16_ROWS 16384u
#define DS41_COMP_F16_UNPACK_NS_A_CACHE_ROW 7u
#define DS41_COMP_F16_SAVED_NS_A_CHUNK_ROW 900u
#define DS41_SCRATCH(X) \
    X(image_text_mask, (g->prefill_cap + 3u) / 4u) \
    X(residual, DS4_N_HC * DS4_N_EMBD) \
    X(after_attn, DS4_N_HC * DS4_N_EMBD) \
    X(flat_norm, DS4_N_HC * DS4_N_EMBD) \
    X(mix, 24) X(attn_split, 24) X(ffn_split, 24) X(pre, 4) \
    X(x, DS4_N_EMBD) X(norm, DS4_N_EMBD) X(block, DS4_N_EMBD) \
    X(qr, DS4_N_LORA_Q) X(q, DS4_N_HEAD * DS4_N_HEAD_DIM) \
    X(kv, DS4_N_HEAD_DIM) X(latent, DS4_N_HEAD_DIM) \
    X(raw_prefill, (g->prefill_cap + 128u) * DS4_N_HEAD_DIM) \
    X(pool_kv, DS4_N_HEAD_DIM) X(pool_score, DS4_N_HEAD_DIM) \
    X(index_q, DS4_N_INDEXER_HEAD * DS4_N_INDEXER_HEAD_DIM) \
    X(index_k, DS4_N_INDEXER_HEAD_DIM) X(index_weights, DS4_N_INDEXER_HEAD) \
    X(index_scores, DS41_INDEX_BATCH * g->ctx) X(selected_comp, DS4_N_INDEXER_TOP_K) \
    X(index_packed, ds4_gpu_dsv41_indexer_packed_bytes(g->ctx, g->prefill_cap) / 4u) \
    X(selected_kv, DS4_N_INDEXER_TOP_K * DS4_N_HEAD_DIM) \
    X(block_scores, DS41_INDEX_BATCH * ((g->ctx + 7u) / 8u)) X(block_selected, DS41_INDEX_BATCH * 2048) \
    X(block_mask, (g->ctx + 7u) / 8u) \
    X(heads, DS4_N_HEAD * DS4_N_HEAD_DIM) X(low, DS4_N_OUT_GROUP * DS4_N_LORA_O) \
    X(route_logits, DS4_N_EXPERT) X(route_probs, DS4_N_EXPERT) \
    X(selected, DS4_N_EXPERT_USED) X(route_weights, DS4_N_EXPERT_USED) \
    X(gate, DS4_N_EXPERT_USED * DS4_N_FF_EXP) \
    X(up, DS4_N_EXPERT_USED * DS4_N_FF_EXP) X(mid, DS4_N_EXPERT_USED * DS4_N_FF_EXP) \
    X(experts, DS4_N_EXPERT_USED * DS4_N_EMBD) X(routed, DS4_N_EMBD) \
    X(shared_gate, DS4_N_FF_EXP) X(shared_up, DS4_N_FF_EXP) \
    X(shared_mid, DS4_N_FF_EXP) X(shared, DS4_N_EMBD) \
    \
    X(engram_rows, 2u * DS4_ENGRAM_COLS * DS4_ENGRAM_DIM) \
    X(engram_prefetch, (g->carry_cap ? g->carry_cap : g->prefill_cap) * DS4_ENGRAM_COLS * DS4_ENGRAM_DIM) \
    X(engram_inv, g->carry_cap ? g->carry_cap : g->prefill_cap) \
    X(engram_kv, (DS4_N_HC + 1u) * DS4_N_EMBD) X(logits, DS4_N_VOCAB) \
    X(comp_f16, ds41_comp_f16_rows(g) * (DS4_N_HEAD_DIM / 2u))

typedef struct {
    ds4_rows_ahead ahead;
    const ds4_engram_table *table;
    const uint32_t *ids;
    float *out;
    uint32_t *inv, *row_base;
    uint32_t piece;
    bool dedup;
} ds41_engram_prefetch;

typedef struct ds41_gpu_graph {
    uint32_t ctx, pos, prefill_cap, carry_cap;
    uint32_t layer_start, layer_end;
    uint64_t allocation_bytes;
    uint64_t prefill_prefetch_headroom_bytes;
    bool valid, streaming, encoder_resident, compact_carry, prefill_alias, quality, workspace_borrowed;
    uint32_t tp_world, tp_rank;
    uint32_t tp_head0, tp_heads;
    ds4_gpu_tensor *engram_table_rows[2];
    const ds4_gpu_tensor *engram_in;
    ds4_steering steer;
    bool attn_expanded, shared_down_deferred, moe_block_done, expand_pending;
    const ds4_gpu_tensor *attn_sum[2], *ffn_sum[2], *expand_sum[2];
    uint32_t plan_rows, carry_mask_cols, norm_h_rows;
    ds4_gpu_tensor *norm_h, *qr_h;
    const ds4_gpu_tensor *pre_in;
    bool defer_pre, rows_projected, front_done, heads_rows, publish_done;
    ds4_gpu_tensor *tp_logits_half;
    bool tp_head_unread;
    uint32_t tp_bound_world, tp_bound_rank, tp_bound_head0, tp_bound_heads;
    ds4_gpu_tensor *tp_bound_logits_half;
    bool tp_bound_head_unread;
    bool decoder_owed;
    ds4_gpu_tensor *tp_bounce_in;
    ds4_gpu_tensor **tp_out, **tp_in;
    ds4_gpu_tensor **tp_batch_out, **tp_batch_in;
    ds4_imatrix_collector *imatrix;
    const ds4_vision_span *images;
    size_t image_count;
    ds4_engram_layout engram;
    ds4_engram_history history;
    ds4_engram_history history_before_step, history_after_step;
    uint32_t *token_map;
    uint32_t (*prefill_ids)[2][DS4_ENGRAM_COLS];
    uint32_t (*prefill_ids_next)[2][DS4_ENGRAM_COLS];
    ds41_engram_prefetch engram_read;
    const int *engram_next;
    uint32_t engram_next_count;
    uint32_t engram_carry_pos, engram_carry_total, engram_carry_row0, engram_carry_count, engram_carries;
    ds4_engram_table table[2];
    ds4_engram_reader *engram_reader;
    float rows[2][DS4_ENGRAM_COLS * DS4_ENGRAM_DIM];
    ds4_gpu_tensor *window[40];
    ds4_gpu_tensor *compressed[4], *index_cache[4];
    ds4_gpu_tensor *previous_kv[4], *previous_score[4];
    ds4_gpu_tensor *engram_q_norm[2], *engram_k_norm[2];
    ds41_prefill_row batch, *rows_view;
    ds41_prefill_row carry;
    ds4_gpu_tensor *prefill_tokens;
    struct ds41_dspark_state *dspark;
    struct ds41_dfly_state *dfly;
    const ds4_layer_weights *seam_mix_pending;
    bool seam_mix_ffn;
    bool seam_fold;
    bool held_encode;
    uint32_t seam_fold_il;
    uint32_t carried_pass_pos, carried_pass_n, carried_piece;
    bool selection_imported;
#define DS41_FIELD(name, count) ds4_gpu_tensor *name;
    DS41_SCRATCH(DS41_FIELD)
#undef DS41_FIELD
    ds4_gpu_tensor *rows_raw_in, *rows_kv, *rows_end, *rows_cache_out[4], *rows_cache_in[4];
    ds4_gpu_tensor *rows_gather_out, *rows_gather_in, *rows_partial_in, *rows_wire_out, *rows_wire_in;
    ds4_rows_trail *rows_trail;
    uint32_t rows_row0[DS4_ROWS_MAX_WORLD], rows_n[DS4_ROWS_MAX_WORLD];
    uint32_t rows_start, rows_tail;
    uint64_t rows_raw_seq;
    bool rows_ready, rows_cache_now, rows_publish_done, rows_kv_done;
} ds41_gpu_graph;

#define DS41_HIDDEN_FLOATS ((uint64_t)DS4_N_HC * DS4_N_EMBD + DS4_N_HC)

typedef struct {
    uint32_t cache_budget;
    struct { uint64_t off, bytes, locked; } span[60];
} ds41_encoder_residency;
#endif
struct ds4_vocab {
    ds4_str *token;
    int n_vocab;
    ds4_str pre;
    int bos_id;
    int eos_id;
    int system_id;
    int user_id;
    int assistant_id;
    int observation_id;
    int sop_id;
    int think_start_id;
    int think_end_id;
    int tool_call_start_id;
    int tool_call_end_id;
    int tool_response_start_id;
    int tool_response_end_id;
    int arg_key_start_id;
    int arg_key_end_id;
    int arg_value_start_id;
    int arg_value_end_id;
    int dsml_id;
    int im_start_id;
    int im_end_id;
    int endoftext_id;
    int start_id;
    int message_id;
    int eom_id;
    int eot_id;
    int *extra_special_id;
    int n_extra_special;
    uint64_t extra_special_first[4];
    int *extra_special_len;
    int n_extra_special_len;
    ds4_marker_list markers;
    str_i32_table token_to_id;
    str_i32_table merge_rank;
    int ergo_added_count;
    int ergo_byte_id[256];
    int ergo_added_start[256];
};

void vocab_build_marker_list(ds4_vocab *vocab);
const ds4_marker_list *vocab_marker_list(const ds4_vocab *vocab);

#ifdef DS4_HAS_QWEN4_GPU
typedef struct {
    uint32_t kind, rows;
} ds4_qwen4_draft_choice;
#endif

enum {
    DS4_TP_LEADER_BATCH_CAP = 33,
    DS4_TP_LEADER_BATCH_WARMUP = 2,
    DS4_TP_LEADER_BATCH_SAMPLES = 4,
};

typedef enum {
    DS4_TP_LEADER_BATCH_AUTO = 0,
    DS4_TP_LEADER_BATCH_ALONE = 1,
    DS4_TP_LEADER_BATCH_RANKS = 2,
} ds4_tp_leader_batch_mode;

typedef enum {
    DS4_TP_LB_PROBE_INIT = 0,
    DS4_TP_LB_PROBE_RANKS_WARM = 1,
    DS4_TP_LB_PROBE_RANKS_TIME = 2,
    DS4_TP_LB_PROBE_ALONE_WARM = 3,
    DS4_TP_LB_PROBE_ALONE_TIME = 4,
    DS4_TP_LB_DECIDED_RANKS = 5,
    DS4_TP_LB_DECIDED_ALONE = 6,
} ds4_tp_leader_batch_phase;

typedef struct {
    uint8_t phase;
    uint8_t steps;
    uint16_t since_spec_ranks;
    bool spec_ranks_ok;
    double ranks_samples_ns[DS4_TP_LEADER_BATCH_SAMPLES];
    double alone_samples_ns[DS4_TP_LEADER_BATCH_SAMPLES];
    double ranks_ns;
    double alone_ns;
} ds4_tp_leader_batch_probe;

typedef struct {
    struct ds4_tp *ctx;
    ds4_disk_rows_client *disk_rows_leader;
    ds4_disk_rows_client *disk_rows_peer;
    ds4_disk_rows_client *disk_rows_peers[DS4_DISK_ROWS_TABLES];
    ds4_gpu_tensor *slab;
    void *host_slab;
    ds4_gpu_tensor **out_views;
    ds4_gpu_tensor **in_views;
    ds4_gpu_tensor **batch_out_views;
    ds4_gpu_tensor **batch_in_views;
    ds4_gpu_tensor ***peer_in_views;
    ds4_gpu_tensor ***peer_batch_in_views;
    uint32_t peer_count;
    ds4_gpu_tensor *zero_vec;
    uint64_t eval_seq;
    uint64_t next_session_id;
    ds4_session *sessions;
    int rank;
    bool vocab_split;
    bool vocab_reduced;
    uint32_t vocab_first[DS4_TP_SHARE_SLOTS];
    uint32_t vocab_count[DS4_TP_SHARE_SLOTS];
    bool shard_warm_pending;
    uint32_t preshard_world;
    int preshard_rank;
    uint32_t planned_world;
    bool planned_worker;
    uint32_t qwen4_shard_world;
    uint32_t qwen4_shard_rank;
    uint64_t packed_bytes;
    void *pack;
#ifdef DS4_HAS_QWEN4_GPU
    ds4_qwen4_draft_choice qwen4_draft_heads[2];
    uint64_t qwen4_draft_ids_hash;
#endif
    bool active;
    bool bound;
    bool lost;
    int in_step;
    bool at_checkpoint;
    uint64_t alone_row_ns;
    uint32_t alone_rows;
    uint64_t prefill_drop_rest_until_ms;
    ds4_tp_leader_batch_probe leader_batch[DS4_TP_LEADER_BATCH_CAP];
} ds4_engine_tp_state;

typedef enum {
    DS4_VISION_NONE = 0,
    DS4_VISION_GLM53,
    DS4_VISION_DEEPSEEK4,
    DS4_VISION_QWEN4,
    DS4_VISION_MUSE,
    DS4_VISION_HY4,
} ds4_vision_kind;

typedef struct ds4_draft_head {
    ds4_gpu_tensor *rows;
    int32_t *ids;
    ds4_gpu_tensor *ids_gpu;
    uint32_t n_rows;
    bool q4;
    bool tried;
} ds4_draft_head;

#ifdef DS4_HAS_QWEN4_GPU
typedef struct {
    ds4_draft_head gathered;
    ds4_gpu_tensor *full_q4;
    atomic_bool gathered_ready;
    atomic_bool full_q4_ready;
} ds4_qwen4_draft;
#endif

struct ds4_engine {
    char *model_path;
    ds4_prefill_helper_fn prefill_helper;
    void *prefill_helper_ud;
    uint64_t ds41_session_bytes;
    ds4_model model;
    ds4_model mtp_model;
    ds4_model vision_model;
    ds4_vocab vocab;
    ds4_weights weights;
    ds4_mtp_weights mtp_weights;
    ds4_dspark_weights dspark_weights;
    ds4_dflash_weights dflash_weights;
    ds41_dfly_weights ds41_dfly;
#ifndef DS4_NO_GPU
    ds4_glm53_vision_weights vision_weights;
    ds4_deepseek4_vision_weights deepseek4_vision_weights;
    ds4_qwen4_vision_weights qwen4_vision_weights;
    ds4_gpu_core_vit_weights muse_vision_weights;
    ds4_gpu_core_vit_weights hy4_vision_weights;
#endif
    ds4_vision_kind vision_kind;
    int vision_image_token;
    int vision_start_token;
    int vision_end_token;
    ds4_backend backend;
    ds4_support_kind support_kind;
    int dspark_exec_tier;
    uint32_t support_stages;
    int mtp_draft_tokens;
    float mtp_margin;
    float dspark_confidence_threshold;
    bool dspark_confidence_threshold_set;
    char *directional_steering_file;
    float *directional_steering_dirs;
    float directional_steering_attn_scale;
    float directional_steering_ffn_scale;
    int power_percent;
    uint32_t prefill_chunk;
    uint32_t ssd_streaming_cache_experts;
    uint64_t ssd_streaming_cache_bytes;
    uint64_t ssd_streaming_prefill_headroom_bytes;
    uint64_t ssd_streaming_full_layer_bytes;
    uint64_t ssd_streaming_decode_map_bytes;
    uint64_t ssd_streaming_decode_map_extra_bytes;
    uint64_t ssd_drafter_weight_bytes;
    uint64_t ssd_drafter_fixed_bytes;
    uint64_t ssd_drafter_budget_bytes;
    uint64_t ssd_drafter_live_bytes;
    uint64_t ssd_drafter_static_bytes;
    uint32_t ssd_drafter_sessions;
    uint32_t ssd_streaming_full_layers;
    uint32_t ssd_streaming_preload_experts;
    uint64_t startup_model_span_bytes;
    uint64_t companion_bytes;
    uint64_t draft_bytes;
    uint64_t launch_session_bytes;
    bool gpu_table_refused;
    uint32_t gpu_table_refused_sessions;
    uint32_t spec_draft_capacity;
    uint64_t vision_cache_bytes;
    ds4_ssd_memory_lock simulated_memory;
    bool quality;
    bool glm_mtp;
    bool glm_mtp_timing;
    bool dspark;
    bool dspark_strict;
    bool dspark_exact_sampling;
    bool dflash;
    bool cuda_tensor_parallel;
    bool glm_tp_token_prefill;
    bool ssd_streaming;
    bool ssd_streaming_cold;
    bool ssd_streaming_full_layers_set;
    bool ssd_streaming_budget_finalized;
    bool ssd_streaming_static_decode_map;
    bool tp_engram_local_mask_set;
    uint32_t tp_engram_local_mask;
    ds4_distributed_options distributed;
    ds4_engine_tp_state tp;
    bool metal_ready;
    bool mtp_ready;
    bool vision_ready;
    bool vision_map_ready;
    bool share_session_prefill_workspace;
    void *session_workspace;
    uint32_t session_workspace_users;
#ifndef DS4_NO_GPU
    bool shared_prefill_workspace_ready;
    uint64_t shared_prefill_workspace_bytes;
    ds4_gpu_graph shared_prefill_workspace;
    struct ds4_qwen4_gpu_graph *qwen4_shared_workspace;
#ifdef DS4_HAS_QWEN4_GPU
    ds4_qwen4_draft qwen4_draft;
#endif
    ds4_gpu_tensor *hy4_draft_q4;
    atomic_bool hy4_draft_q4_ready;
    ds4_gpu_tensor *hy4_dfly_ac_q4[3];
    atomic_bool hy4_dfly_ac_q4_ready;
    ds4_draft_head muse_draft_head;
    atomic_bool muse_draft_head_ready;
    ds4_gpu_tensor *glm_draft_q4;
    atomic_bool glm_draft_q4_ready;
    ds4_gpu_tensor *ds41_draft_q4;
    atomic_bool ds41_draft_q4_ready;
    ds4_draft_head ds41_draft_head;
    atomic_bool ds41_draft_head_ready;
    ds4_gpu_tensor *ds41_dfly_ac_q4[8];
    atomic_bool ds41_dfly_ac_q4_ready;
    uint32_t qwen4_arena_users;
    struct ds4_glm_gpu_graph *glm_shared_workspace;
    uint32_t glm_workspace_users;
#ifdef DS4_HAS_DEEPSEEK41_GPU
    ds41_gpu_graph *ds41_shared_workspace;
    uint32_t ds41_workspace_users;
    uint64_t ds41_shared_bytes;
#endif
    float qwen4_batch_p, qwen4_batch_ms[2];
    uint32_t qwen4_batch_cycles, qwen4_batch_spec_cycles, qwen4_batch_width;
    ds4_gpu_tensor *qwen4_lin_state_pool[DS4_MAX_LAYER];
    ds4_gpu_tensor *qwen4_lin_hist_pool[DS4_MAX_LAYER];
    uint32_t qwen4_pool_slots;
    uint64_t qwen4_pool_used;
#endif

    ds4_gpu_config gpu_cfg;
    int            placement[DS4_MAX_LAYER + 2];
    int            n_placement_entries;
    int            multi_tier;

    int            placement_ctx_hint;
    int            placement_session_count_hint;
    uint32_t       glm_session_count;
    uint64_t       glm_session_graph_bytes;
};

typedef struct {
    char *ptr;
    uint64_t len;
} owned_str;

typedef struct {
    uint32_t cp;
    uint64_t next;
    bool valid;
    bool is_letter;
    bool is_number;
    bool is_whitespace;
} glm4_char_info;

typedef struct {
    uint32_t cp;
    uint64_t next;
    bool letter_or_mark;
    bool number;
    bool whitespace;
    bool newline;
    bool punct_like;
    bool alt2_optional;
} qwen_char_info;

#include "models/qwen4/ds4_qwen4_unicode.inc"

#define DS4_QWEN4_CLASS(name_, cp_) \
    qwen4_urange_has(ds4_qwen4_##name_##_ranges, \
                     sizeof(ds4_qwen4_##name_##_ranges) / sizeof(ds4_qwen4_##name_##_ranges[0]), (cp_))

typedef struct {
    uint32_t cp;
    uint64_t next;
    bool valid;
    bool letter;
    bool mark;
    bool number;
    bool space;
} qwen4_char_info;

typedef struct {
    char *p;
    size_t len;
    size_t cap;
} qwen_sb;

typedef struct {
    int id;
    float logit;
    float prob;
} sample_candidate;

#define DS4_COMPACT_SAMPLE_TOP_K 1024u
#define DS4_COMPACT_SAMPLE_EXCLUSIONS 8u
#define DS4_COMPACT_SAMPLE_CAP \
    (DS4_COMPACT_SAMPLE_TOP_K + DS4_COMPACT_SAMPLE_EXCLUSIONS)

#ifndef DS4_NO_GPU
typedef struct ds4_glm_gpu_graph {
    const ds4_weights *weights;
    uint32_t ctx_size;
    uint32_t ctx_cap;
    uint32_t normal_layers;
    uint32_t layer_start;
    uint32_t layer_end;
    uint32_t layer_count;
    uint64_t q_dim;
    uint64_t q_nope;
    uint64_t heads_dim;
    uint64_t kv_raw_dim;
    uint64_t dense_hidden_max;
    uint64_t ffn_mid_elems;

    ds4_gpu_tensor *cur;
    ds4_gpu_tensor *next;
    ds4_gpu_tensor *hc_cur;
    ds4_gpu_tensor *hc_next;
    ds4_gpu_tensor *hc_flat;
    ds4_gpu_tensor *hc_mix;
    ds4_gpu_tensor *hc_split;
    uint32_t hc_attn_pre_ready;
    ds4_gpu_tensor *hc_post;
    ds4_gpu_tensor *hc_comb;
    ds4_gpu_tensor *hc_after_attn;
    ds4_gpu_tensor *hc_output;
    ds4_gpu_tensor *hc_mean_weights;
    ds4_gpu_tensor *attn_norm;
    ds4_gpu_tensor *q_rank;
    ds4_gpu_tensor *q_rank_norm;
    ds4_gpu_tensor *q;
    ds4_gpu_tensor *kv_raw;
    ds4_gpu_tensor *kv_norm;
    ds4_gpu_tensor *k_nope;
    ds4_gpu_tensor *value;
    ds4_gpu_tensor *heads;
    ds4_gpu_tensor *attn_out;
    ds4_gpu_tensor *after_attn;
    ds4_gpu_tensor *ffn_norm;
    ds4_gpu_tensor *ffn_gate;
    ds4_gpu_tensor *ffn_up;
    ds4_gpu_tensor *ffn_mid;
    ds4_gpu_tensor *shared_mid;
    ds4_gpu_tensor *routed_gate;
    ds4_gpu_tensor *routed_up;
    ds4_gpu_tensor *routed_down;
    ds4_gpu_tensor *ffn_out;
    ds4_gpu_tensor *ffn_sum;
    ds4_gpu_tensor *kda_q;
    ds4_gpu_tensor *kda_k;
    ds4_gpu_tensor *kda_v;
    ds4_gpu_tensor *kda_lowrank;
    ds4_gpu_tensor *kda_lowrank2;
    ds4_gpu_tensor *kda_raw_gate;
    ds4_gpu_tensor *kda_raw_beta;
    ds4_gpu_tensor *kda_output_gate;
    ds4_gpu_tensor *kda_out;
    ds4_gpu_tensor *layer_kda_conv_state[DS4_MAX_LAYER];
    ds4_gpu_tensor *layer_kda_recurrent_state[DS4_MAX_LAYER];
    uint32_t kda_h0;
    uint32_t kda_nh;
    ds4_gpu_tensor *router_logits;
    ds4_gpu_tensor *router_probs;
    ds4_gpu_tensor *router_selected;
    ds4_gpu_tensor *router_weights;
    ds4_gpu_tensor *output_norm;
    ds4_gpu_tensor *logits;
    uint32_t tp_vocab_v0;
    uint32_t tp_vocab_nv;
    ds4_gpu_tensor *tp_logits_slice;
    bool tp_vocab_slice;
    ds4_gpu_tensor *batch_router_logits;
    ds4_gpu_tensor *batch_router_probs;
    ds4_gpu_tensor *batch_router_selected;
    ds4_gpu_tensor *batch_router_weights;
    ds4_gpu_tensor *prefill_seed_router_selected;
    uint32_t prefill_seed_tokens;
    bool prefill_seed_layer_captured[DS4_MAX_LAYER];

    ds4_gpu_tensor *prefill_tokens;
    ds4_gpu_tensor *batch_cur;
    ds4_gpu_tensor *batch_next;
    ds4_gpu_tensor *batch_attn_norm;
    ds4_gpu_tensor *batch_q_rank;
    ds4_gpu_tensor *batch_q_rank_norm;
    ds4_gpu_tensor *batch_q;
    ds4_gpu_tensor *batch_kv_raw;
    ds4_gpu_tensor *batch_kv_norm;
    ds4_gpu_tensor *batch_k_nope;
    ds4_gpu_tensor *batch_value;
    ds4_gpu_tensor *batch_heads;
    ds4_gpu_tensor *batch_heads_h;
    ds4_gpu_tensor *batch_attn_out;
    ds4_gpu_tensor *batch_after_attn;
    ds4_gpu_tensor *batch_ffn_norm;
    ds4_gpu_tensor *batch_attn_norm_h;
    ds4_gpu_tensor *batch_ffn_norm_h;
    const ds4_gpu_tensor *batch_attn_norm_h_of;
    const ds4_gpu_tensor *batch_ffn_norm_h_of;
    uint32_t batch_attn_norm_h_rows;
    uint32_t batch_ffn_norm_h_rows;
    ds4_gpu_tensor *batch_ffn_gate;
    ds4_gpu_tensor *batch_ffn_up;
    ds4_gpu_tensor *batch_shared_mid;
    ds4_gpu_tensor *batch_ffn_mid;
    ds4_gpu_tensor *batch_routed_gate;
    ds4_gpu_tensor *batch_routed_up;
    ds4_gpu_tensor *batch_routed_down;
    ds4_gpu_tensor *batch_ffn_out;
    bool batch_routed_mid_is_f16;
    uint32_t batch_cap;

    uint32_t glm53_prefill_cap;
    bool owns_prefill_workspace;
    struct ds4_glm_gpu_graph *prefill_workspace_holder;
    ds4_gpu_tensor *batch_hc_cur;
    ds4_gpu_tensor *batch_hc_next;
    ds4_gpu_tensor *batch_hc_flat;
    ds4_gpu_tensor *batch_hc_mix;
    ds4_gpu_tensor *batch_hc_split;
    ds4_gpu_tensor *batch_hc_split_ffn;
    ds4_gpu_tensor *batch_hc_after_attn;
    ds4_gpu_tensor *batch_kda_q;
    ds4_gpu_tensor *batch_kda_k;
    ds4_gpu_tensor *batch_kda_v;
    ds4_gpu_tensor *batch_kda_lowrank;
    ds4_gpu_tensor *batch_kda_lowrank2;
    ds4_gpu_tensor *batch_kda_raw_gate;
    ds4_gpu_tensor *batch_kda_raw_beta;
    ds4_gpu_tensor *batch_kda_output_gate;
    ds4_gpu_tensor *batch_kda_out;
    ds4_gpu_tensor *batch_kda_out_h;
    ds4_gpu_tensor *session_batch_logits;
    uint32_t session_batch_logits_cap;

    uint32_t compact_cache_cap;
    uint32_t indexed_prefill_cap;
    uint32_t indexed_prefill_score_cap;
    uint32_t indexer_full_layers;
    ds4_gpu_tensor *indexer_k;
    ds4_gpu_tensor *indexer_gate;
    ds4_gpu_tensor *indexer_q;
    ds4_gpu_tensor *indexer_weights;
    ds4_gpu_tensor *indexer_scores;
    ds4_gpu_tensor *indexer_pool_selected;
    ds4_gpu_tensor *indexer_selected;
    ds4_gpu_tensor *qk_low;
    ds4_gpu_tensor *attn_partial_lora;
    ds4_gpu_tensor *attn_partial_ms;
    ds4_gpu_tensor *attn_rows_partial_lora;
    ds4_gpu_tensor *attn_rows_partial_ms;
    ds4_gpu_tensor *batch_indexer_k;
    ds4_gpu_tensor *batch_indexer_gate;
    ds4_gpu_tensor *batch_indexer_q;
    ds4_gpu_tensor *batch_indexer_weights;
    ds4_gpu_tensor *batch_indexer_scores;
    ds4_gpu_tensor *batch_indexer_pool_selected;
    ds4_gpu_tensor *batch_indexer_selected;
    ds4_gpu_tensor *batch_qk_low;
    ds4_gpu_tensor *batch_attn_lora;
    ds4_gpu_tensor *layer_kv_lora_cache[DS4_MAX_LAYER];
    ds4_gpu_tensor *layer_k_rope_cache[DS4_MAX_LAYER];
    ds4_gpu_tensor *mtp_kv_lora_cache;
    ds4_gpu_tensor *mtp_k_rope_cache;
    ds4_gpu_tensor *mtp_concat;
    ds4_gpu_tensor *mtp_selected;
    ds4_gpu_tensor *mtp_indexer_key_cache;
    ds4_gpu_tensor *mtp_indexer_tail_k;
    ds4_gpu_tensor *mtp_indexer_tail_gate;
    ds4_gpu_tensor *mtp_indexer_slot_save;
    ds4_gpu_tensor *mtp_state_backup;
    ds4_gpu_tensor *mtp_spec_prefix;
    uint32_t        mtp_snapshot_rows;
    uint32_t        mtp_snapshot_saved;
    ds4_gpu_tensor *mtp_hc_rows;
    ds4_gpu_tensor *mtp_tok;
    ds4_gpu_tensor *mtp_logits0;
    ds4_gpu_tensor *mtp_draft_logits;
    ds4_gpu_tensor *mtp_head_rows;
    ds4_gpu_tensor *mtp_head_norm;
    ds4_gpu_tensor *mtp_head_logits;
    ds4_gpu_tensor *mtp_kv_slot_save;
    ds4_gpu_tensor *mtp_argmax_partials;
    ds4_draft_head draft;
    const ds4_vocab *vocab;
    ds4_gpu_tensor *mtp_chain_tok;
    ds4_gpu_tensor *mtp_chain_h;
    uint32_t        mtp_chain_rows;
    uint32_t        mtp_cache_start;
    uint32_t        mtp_cache_end;
    int             mtp_prime;
    int32_t         mtp_prime_next;
    uint32_t        mtp_prime_cap;
    uint32_t        mtp_prime_last_pos;
    int             mtp_prime_last_valid;
    uint64_t        mtp_prime_rows_total;
    ds4_gpu_tensor *mtp_prime_tok;
    ds4_gpu_tensor *mtp_prime_w;
    ds4_gpu_tensor *mtp_prime_a;
    ds4_gpu_tensor *mtp_prime_b;
    ds4_gpu_tensor *mtp_prime_c;
    ds4_gpu_tensor *mtp_prime_cat;
    ds4_gpu_tensor *mtp_prime_kvraw;
    ds4_gpu_tensor *mtp_prime_kvnorm;
    ds4_gpu_tensor *mtp_prime_last_hc;
    int             mtp_fused_tail;
    bool            held_encode;
    float          *mtp_logits_host;
    int             mtp_ready;
    ds4_gpu_tensor *layer_indexer_key_cache[DS4_MAX_LAYER];
    ds4_gpu_tensor *layer_indexer_tail_k[DS4_MAX_LAYER];
    ds4_gpu_tensor *layer_indexer_tail_gate[DS4_MAX_LAYER];
    ds4_gpu_tensor *layer_key_cache[DS4_MAX_LAYER];
    ds4_gpu_tensor *layer_value_cache[DS4_MAX_LAYER];
    bool full_kv_cache;
    bool has_token_embd;
    bool has_output_head;
    bool quality;
    bool ssd_streaming;
    bool ssd_streaming_cold;
    bool generic_routed_moe;
    bool glm53;
    ds4_imatrix_collector *imatrix;
    ds4_gpu_tensor *directional_steering_dirs_by_tier[DS4_MAX_GPUS];
    float directional_steering_attn_scale;
    float directional_steering_ffn_scale;
    bool streaming_static_decode_map_current;
    uint32_t tp_world;
    uint32_t tp_rank;
    ds4_gpu_tensor **tp_out;
    ds4_gpu_tensor **tp_in;
    ds4_gpu_tensor ***tp_in_peer;
    ds4_gpu_tensor **tp_batch_out;
    ds4_gpu_tensor **tp_batch_in;
    uint32_t tp_bound_world, tp_bound_rank;
    ds4_gpu_tensor **tp_bound_out;
    ds4_gpu_tensor **tp_bound_in;
    ds4_gpu_tensor ***tp_bound_in_peer;
    ds4_gpu_tensor **tp_bound_batch_out;
    ds4_gpu_tensor **tp_bound_batch_in;
    uint32_t tp_bound_kda_h0, tp_bound_kda_nh;
    uint32_t tp_bound_vocab_v0, tp_bound_vocab_nv;
    ds4_gpu_tensor *tp_bound_logits_slice;
    bool tp_bound_vocab_slice;
    ds4_gpu_tensor *tp_whole_kda_conv[DS4_MAX_LAYER];
    ds4_gpu_tensor *tp_whole_kda_rec[DS4_MAX_LAYER];
    ds4_gpu_tensor *tp_slice_kda_conv[DS4_MAX_LAYER];
    ds4_gpu_tensor *tp_slice_kda_rec[DS4_MAX_LAYER];
    bool tp_whole_kda_ready;
    ds4_gpu_tensor *tp_bounce_out;
    ds4_gpu_tensor *tp_bounce_in;
    uint32_t rows_cap;
    ds4_gpu_tensor *rows_kda_full[DS4_MAX_LAYER];
    ds4_gpu_tensor *rows_kda_conv[DS4_MAX_LAYER];
    ds4_gpu_tensor *rows_kda_rec[DS4_MAX_LAYER];
    ds4_gpu_tensor *rows_kda_saved_conv[DS4_MAX_LAYER];
    ds4_gpu_tensor *rows_kda_saved_rec[DS4_MAX_LAYER];
    uint32_t rows_kda_saved_h0, rows_kda_saved_nh;
    ds4_gpu_tensor *rows_kda_pack;
    ds4_gpu_tensor *rows_kda_pack_in;
    ds4_gpu_tensor *rows_dsa_out[DS4_MAX_LAYER];
    ds4_gpu_tensor *rows_dsa_in[DS4_MAX_LAYER];
    ds4_gpu_tensor *rows_tail_in[DS4_MAX_LAYER];
    ds4_gpu_tensor *rows_mixed;
    ds4_gpu_tensor *rows_part;
    ds4_gpu_tensor *rows_part_in;
    ds4_gpu_tensor *rows_last;
    ds4_gpu_tensor *rows_scratch;
    ds4_gpu_tensor *rows_bin;
    uint64_t rows_kda_wait;
    bool rows_kda_send;
    int rows_partial_only;
    int session_batch_rows;
    ds4_rows_trail rows_trail;
    const int *placement;
#define DS4_GLM_WS_SLOTS 29
    ds4_gpu_tensor *ws_mirror[DS4_MAX_GPUS][DS4_GLM_WS_SLOTS];
    ds4_gpu_tensor *ws_orig[DS4_GLM_WS_SLOTS];
    int ws_ready;
    int ws_tier;
#define DS4_GLM_VERIFY_WS_SLOTS 28
    ds4_gpu_tensor *verify_ws_mirror[DS4_MAX_GPUS][DS4_GLM_VERIFY_WS_SLOTS];
    ds4_gpu_tensor *verify_ws_orig[DS4_GLM_VERIFY_WS_SLOTS];
    int verify_ws_ready;
    int verify_ws_tier;
    ds4_dflash_draft df;
    struct glm_dfly_state *dfly;
    int             dflash_verify;
    int             dflash_tp_defer;
    uint32_t        dflash_stash_rows;
    ds4_gpu_tensor *dflash_stash[DS4_MAX_LAYER];
    ds4_gpu_tensor *dflash_state_backup;
    ds4_gpu_tensor *dflash_kda_spare_conv[DS4_MAX_LAYER];
    ds4_gpu_tensor *dflash_kda_spare_state[DS4_MAX_LAYER];
    ds4_gpu_tensor *dflash_kda_parked_conv[DS4_MAX_LAYER];
    ds4_gpu_tensor *dflash_kda_parked_state[DS4_MAX_LAYER];
    bool            dflash_kda_held[DS4_MAX_LAYER];
    uint8_t         dflash_swap;
    bool            dflash_swapped;
    ds4_gpu_tensor *dflash_hc_rows;
    ds4_gpu_tensor *dflash_head_w;
    ds4_gpu_tensor *dflash_head_rows;
    ds4_gpu_tensor *dflash_head_norm;
    ds4_gpu_tensor *dflash_head_logits;
    ds4_gpu_tensor *dflash_head_tok;
    ds4_gpu_tensor *dflash_argmax_partials;
} ds4_glm_gpu_graph;
#ifdef DS4_ROCM_BUILD
enum { DS4_GLM_STREAM_PREFILL_FULL_LAYER_MIN_TOKENS = 1024 };
#endif
#ifdef DS4_ROCM_BUILD
#else
enum { DS4_GLM_STREAM_PREFILL_FULL_LAYER_MIN_TOKENS = 64 };
#endif
#define DS4_GLM_WS_FIELDS(X) \
    X(cur) X(next) X(attn_norm) X(q_rank) X(q_rank_norm) X(q) X(kv_raw) \
    X(kv_norm) X(k_nope) X(value) X(heads) X(attn_out) X(after_attn) \
    X(ffn_norm) X(ffn_gate) X(ffn_up) X(ffn_mid) X(ffn_out) X(ffn_sum) \
    X(router_logits) X(router_probs) X(router_selected) X(router_weights) \
    X(indexer_k) X(indexer_q) X(indexer_weights) X(indexer_scores) \
    X(indexer_selected) X(qk_low)

typedef struct {
    uint64_t q_conv, k_conv, v_conv, a_log, dt_bias;
    uint32_t heads;
} glm53_kda_kernel_weights;
#define DS4_GLM_ABLATE_KDA (1u << 7)

typedef struct glm_graph_streaming_async_profile {
    uint64_t async_calls;
    uint64_t sync_calls;
    double async_total_ms;
    double sync_total_ms;
    double async_signal_start_ms;
    double async_flush_router_ms;
    double async_shared_ms;
    double async_flush_shared_ms;
    double async_finish_ms;
    double async_routed_ms;
    double async_post_ms;
    double sync_early_load_ms;
    double sync_shared_ms;
    double sync_routed_ms;
    double sync_post_ms;
} glm_graph_streaming_async_profile;

#define DS4_GLM_ABLATE_ATTN_OUT  (1u << 0)
#define DS4_GLM_ABLATE_ATTN_CORE (1u << 1)
#define DS4_GLM_ABLATE_QPATH     (1u << 2)
#define DS4_GLM_ABLATE_INDEXER   (1u << 3)
#define DS4_GLM_ABLATE_ROUTED    (1u << 4)
#define DS4_GLM_ABLATE_SHARED    (1u << 5)
#define DS4_GLM_ABLATE_QKLOW     (1u << 6)

typedef struct {
    uint32_t dst_row;
    uint32_t src_row;
    uint32_t rows;
} glm_vision_overlay_segment;

typedef struct {
    ds4_gpu_tensor *tensor;
    glm_vision_overlay_segment *segments;
    size_t count;
} glm_vision_overlay;

enum { GLM_ROWS_TRAIL_KDA = 1, GLM_ROWS_TRAIL_DSA = 2, GLM_ROWS_TRAIL_TAIL = 3, GLM_ROWS_TRAIL_DONE = 4 };

enum { DS4_GLM_STREAM_PREFILL_TOKEN_MAJOR_MAX_TOKENS = 64 };
#endif
#define QWEN4_NGRAM_READERS 32
#ifdef DS4_HAS_QWEN4_GPU
#define DS4_QWEN4_SCRATCH_FIELDS(X) \
    X(R) X(xn) X(lo) X(inj) X(inj_alt) X(mixed) X(blk) X(qkv) X(z) X(ga) \
    X(gb) X(lin_o) X(ple_emb) X(ple_key) X(ple_val) X(ple_gated) X(ple_normed) \
    X(qg) X(kp) X(vp) X(iq) X(ik) X(q) X(gate) X(iqn) X(attn_o) \
    X(score) X(tile_max) X(sel_blocks) X(sel_tokens) X(n_sel) X(attn_part) \
    X(router) X(selected) X(weights) X(mid) X(part) X(sh_gate_logit) \
    X(moe_lists) X(moe_counts) X(sh_gate) X(sh_up) X(sh_mid) X(sh_out) \
    X(hc_u) X(hc_lo_act) X(xn_h) X(mixed_h) X(out_h) X(tok_ids)

#define DS4_QWEN4_PREFILL_SNAP_RING_MAX 8u
#define DS4_QWEN4_PREFILL_SNAP_MIN_POS  2048u
#define DS4_QWEN4_MTP_REWIND_ROWS      4u

typedef struct {
    ds4_gpu_tensor *lin_state[DS4_MAX_LAYER];
    ds4_gpu_tensor *lin_hist[DS4_MAX_LAYER];
    ds4_gpu_tensor *ple_hist;
    ds4_gpu_tensor *mtp_frontier;
    float *logits;
    int ple_prev[DS4_MAX_PLE_NGRAM];
    int32_t mrope_delta;
    uint32_t pos;
    bool valid;
} qwen4_prefill_snap_entry;

typedef struct ds4_qwen4_gpu_graph {
    uint32_t ctx_cap;
    uint32_t pos;
    uint32_t cap_tokens;
    uint32_t k_blocks;
    uint32_t n_block_cap;
    uint32_t sel_stride;
    uint32_t sel_dump_sp0, sel_dump_rows;
    uint32_t layer_start;
    uint32_t layer_end;
    bool owns_ple;
    bool owns_scratch;
    ds4_gpu_tensor *R, *xn, *lo, *inj, *mixed, *blk;
    ds4_gpu_tensor *tok_ids;
    ds4_gpu_tensor *xn_h, *mixed_h, *out_h;
    const ds4_gpu_tensor *mixed_h_for;
    uint32_t mixed_h_rows;
    ds4_gpu_tensor *qkv, *z, *ga, *gb, *lin_o;
    ds4_gpu_tensor *ple_emb, *ple_key, *ple_val, *ple_gated, *ple_normed, *ple_hist;
    int ple_prev[DS4_MAX_PLE_NGRAM];
    const float *prefetched_ngrams;
    uint32_t prefetched_ngram_tokens;
    struct qwen4_slice_ahead *slice_ahead;
    bool rows_in_halves, rows_out_halves_ok, rows_out_halves;
    bool decode_fusions;
    ds4_gpu_tensor *qg, *kp, *vp, *iq, *ik, *q, *gate, *iqn, *attn_o;
    ds4_gpu_tensor *score, *tile_max, *sel_blocks, *sel_tokens, *n_sel, *attn_part;
    ds4_gpu_tensor *router, *selected, *weights, *mid, *part, *sh_gate_logit;
    ds4_gpu_tensor *moe_lists, *moe_counts, *sh_gate, *sh_up, *sh_mid, *sh_out, *hc_u, *hc_lo_act;
    ds4_gpu_tensor *logits;
    ds4_gpu_tensor *batch_logits, *batch_attn_rows, *batch_attn_part, *batch_head_x, *batch_gdn_rows;
    ds4_gpu_tensor *layer_lin_state[DS4_MAX_LAYER];
    ds4_gpu_tensor *layer_lin_hist[DS4_MAX_LAYER];
    ds4_gpu_tensor *layer_k_cache[DS4_MAX_LAYER];
    ds4_gpu_tensor *layer_v_cache[DS4_MAX_LAYER];
    ds4_gpu_tensor *layer_ik_cache[DS4_MAX_LAYER];
    ds4_gpu_tensor *layer_block_key[DS4_MAX_LAYER];
    ds4_gpu_tensor *inj_alt;
    ds4_gpu_tensor *mtp_e, *mtp_cat, *mtp_proj, *mtp_R, *mtp_argmax, *mtp_argmax_tmp;
    ds4_gpu_tensor *verify_argmax, *snap_logits;
    ds4_gpu_tensor *sample_ids, *sample_values;
    uint32_t snap_logit_rows;
    bool snap_logits_valid;
    struct ds4_qwen4_gpu_graph *wide_logit_arena;
    uint64_t wide_logits_epoch;
    uint32_t wide_logit_span;
    uint32_t wide_logit_owner_count;
    struct ds4_session *wide_logit_owners[DS4_SESSION_BATCH_ROWS];
    ds4_engine *draft_engine;
    ds4_gpu_tensor *snap_lin_state[DS4_MAX_LAYER];
    ds4_gpu_tensor *snap_lin_hist[DS4_MAX_LAYER];
    ds4_gpu_tensor *snap_ple_hist;
    int snap_ple_prev[DS4_MAX_PLE_NGRAM];
    uint32_t snap_pos;
    ds4_gpu_tensor *snap2_lin_state[DS4_MAX_LAYER];
    ds4_gpu_tensor *snap2_lin_hist[DS4_MAX_LAYER];
    ds4_gpu_tensor *snap2_ple_hist;
    int snap2_ple_prev[DS4_MAX_PLE_NGRAM];
    uint32_t snap2_pos;
    int32_t snap2_mrope_delta;
    bool snap2_valid;
    ds4_gpu_tensor *snap3_lin_state[DS4_MAX_LAYER];
    ds4_gpu_tensor *snap3_lin_hist[DS4_MAX_LAYER];
    ds4_gpu_tensor *snap3_ple_hist;
    int snap3_ple_prev[DS4_MAX_PLE_NGRAM];
    uint32_t snap3_pos;
    int32_t snap3_mrope_delta;
    bool snap3_valid;
    ds4_gpu_tensor *snap0_lin_state[DS4_MAX_LAYER];
    ds4_gpu_tensor *snap0_lin_hist[DS4_MAX_LAYER];
    ds4_gpu_tensor *snap0_ple_hist;
    int snap0_ple_prev[DS4_MAX_PLE_NGRAM];
    uint32_t snap0_pos;
    int32_t snap0_mrope_delta;
    bool snap0_valid;
    ds4_gpu_tensor *snap0_logits;
    bool snap0_logits_gpu;
    uint32_t mtp_pos;
    uint32_t n_logit_rows;
    bool snap_after_first;
    bool snap_after_second;
    bool snap_after_third;
    uint32_t verify_rows_exact;
    uint32_t win_rows, win_row0;
    bool win_ready;
    void *seg_ws;
    ds4_gpu_tensor *win_lin[DS4_MAX_LAYER];
    ds4_gpu_tensor *win_ple, *win_R;
    ds4_gpu_tensor *mtp_chain_tok;
    ds4_gpu_tensor *round_tok, *round_pos3;
    bool win_R_pending;
    bool held_encode;
    bool round_inputs;
    int win_ple_prev[DS4_SPEC_WINDOW_MAX][DS4_MAX_PLE_NGRAM];
    int32_t win_mrope_delta[DS4_SPEC_WINDOW_MAX];
    uint32_t snap_logit_cap;
    uint64_t route_profile_layers[5];
    uint64_t route_profile_choices[5];
    uint64_t route_profile_unique[5];
    uint64_t route_profile_pair_overlap[5];
    bool snap_valid;
    ds4_gpu_tensor *pos3;
    uint32_t *host_pos3;
    int32_t mrope_delta;
    int32_t snap_mrope_delta;
    const ds4_vision_span *vis_spans;
    uint32_t mtp_last_rows;
    ds4_gpu_tensor *mtp_prime_e, *mtp_prime_cat, *mtp_prime_proj, *mtp_prime_R, *mtp_prime_last_R, *mtp_prime_tok;
    float *mtp_prime_host;
    uint32_t mtp_prime_rows_cap, mtp_prime_sub;
    uint32_t mtp_prime_last_pos;
    int mtp_prime_last_token;
    bool mtp_prime_last_valid;
    bool mtp_wide_memory_refused;
    bool mtp_prefix_unverified;
    bool mtp_tp_restore_pending;
    bool mtp_tp_workers_unverified;
    ds4_gpu_tensor *mtp_rewind_R[DS4_QWEN4_MTP_REWIND_ROWS];
    uint32_t mtp_rewind_pos[DS4_QWEN4_MTP_REWIND_ROWS];
    uint64_t mtp_prime_rows;
    size_t vis_span_count;
    float *host_row;
    uint32_t *host_ple_ids;
    float *host_logits;
    ds4_gpu_tensor *steer_dirs;
    float steer_attn_scale;
    float steer_ffn_scale;
    bool dump_prompt_rows;
    uint32_t hash_pos0;
    bool out_combine;
    qwen4_prefill_snap_entry prefill_snaps[DS4_QWEN4_PREFILL_SNAP_RING_MAX];
    uint32_t prefill_snap_count;
    uint32_t prefill_snap_next_mark;
    uint32_t prefill_snap_next_down;
    uint32_t prefill_snap_prompt_len;
    uint32_t tp_rank, tp_world, tp_bound_world;
    uint32_t tp_bound_rank, tp_bound_head0, tp_bound_heads;
    uint32_t tp_bound_vh0, tp_bound_vheads, tp_bound_vocab_v0, tp_bound_vocab_nv;
    bool tp_bound_attn_split, tp_bound_delta_split;
    uint32_t tp_expert_first, tp_expert_count;
    bool tp_rows_experts, tp_prefill_chunk;
    bool tp_stream_whole, tp_rows_home_chunk;
    ds4_gpu_tensor *const *tp_out;
    ds4_gpu_tensor *const *tp_in;
    ds4_gpu_tensor *const *tp_batch_out;
    ds4_gpu_tensor *const *tp_batch_in;
    ds4_gpu_tensor *tp_bounce_out, *tp_bounce_in;
    ds4_gpu_tensor *tp_rows_state_out[DS4_MAX_LAYER], *tp_rows_state_down[DS4_MAX_LAYER],
                   *tp_rows_state_up[DS4_MAX_LAYER];
    ds4_gpu_tensor *tp_rows_attn_out[DS4_MAX_LAYER], *tp_rows_attn_in[DS4_MAX_LAYER];
    ds4_rows_trail tp_rows_trail;
    bool tp_rows_ready;
    bool tp_attn_split;
    bool tp_delta_split;
    uint32_t tp_vh0;
    uint32_t tp_vheads;
    ds4_gpu_tensor *tp_whole_state[DS4_MAX_LAYER], *tp_whole_hist[DS4_MAX_LAYER];
    ds4_gpu_tensor *tp_slice_state[DS4_MAX_LAYER], *tp_slice_hist[DS4_MAX_LAYER];
    bool tp_whole_ready;
    bool tp_whole_active;
    uint32_t tp_head0, tp_heads;
    uint32_t tp_vocab_v0, tp_vocab_nv;
    bool tp_vocab_slice;
} ds4_qwen4_gpu_graph;

typedef struct {
    ds4_gpu_tensor *R, *inj, *blk, *bounce_out, *bounce_in, *ple_emb, *mixed;
    ds4_gpu_tensor *vR, *vinj, *vblk, *vout, *vin, *vple, *vmixed;
} qwen4_half_views;
#ifdef DS4_HAS_QWEN4_METAL
enum { QWEN4_ROWS_TRAIL_STATE = 1, QWEN4_ROWS_TRAIL_ATTN = 2, QWEN4_ROWS_TRAIL_PLE = 3 };

typedef struct {
    ds4_gpu_tensor *mixed, *blk, *vmixed, *vblk;
} qwen4_rows_views;
#endif
#define DS4_QWEN4_PREFILL_SNAP_UP_STEPS 5u

#define DS4_QWEN4_PREFILL_SNAP_DOWN_STEPS 2u
#endif
#if defined(__APPLE__)
#define DS4_PLANNER_ATTN_COMP_CACHE_F16 1
#endif
#if defined(__APPLE__)
#else
#define DS4_PLANNER_ATTN_COMP_CACHE_F16 0
#endif
#ifndef DS4_NO_GPU
typedef struct {
    uint32_t n_comp[DS4_MAX_LAYER];
    uint32_t n_index_comp[DS4_MAX_LAYER];
    uint32_t mtp_n_raw;
    uint32_t dspark_cache_start;
    uint32_t dspark_cache_token_start;
    uint32_t dspark_cache_len;
    bool light;
} ds4_spec_frontier;

typedef struct ds4_dspark_spec_stats {
    uint64_t cycles;
    uint64_t first_tokens;
    uint64_t seed_batches;
    uint64_t proposed_tokens;
    uint64_t accepted_draft_tokens;
    uint64_t full_accepts;
    uint64_t partial_accepts;
    uint64_t direct_full_commits;
    uint64_t direct_partial_commits;
    uint64_t replay_fallbacks;
    uint64_t first_misses;
    uint64_t no_draft;
    uint64_t no_room;
    uint64_t invalid_draft;
    uint64_t draft_len_hist[DS4_DSPARK_MAX_BLOCK_SIZE + 1u];
    uint64_t accepted_len_hist[DS4_DSPARK_MAX_BLOCK_SIZE + 1u];
    uint64_t scheduler_skips;
    uint64_t tail_skips;
    uint64_t verifier_unavailable;
    uint64_t verifier_errors;
    double target_ms;
    double saved_ms;
    double propose_ms;
    double propose_stage0_ms;
    double propose_setup_ms;
    double propose_cache_ms;
    double propose_chain_ms;
    double propose_hidden_ms;
    double propose_conf0_ms;
    double propose_logits_ms;
    double propose_markov_ms;
    double propose_confidence_ms;
    double snapshot_ms;
    double verify_ms;
    double verify_upload_ms;
    double verify_layer_ms;
    double verify_head_ms;
    double verify_read_ms;
    uint64_t verifier_fused_head;
    double replay_ms;
    double total_ms;
} ds4_dspark_spec_stats;
#endif

typedef struct {
    uint64_t cycles, gaps, waits, commits;
    double wall_ms, busy_ms, idle_ms, wake_ms;
} ds4_qwen4_cycle_split;

typedef struct {
    const float *rows;
    const uint8_t *lower;
    uint32_t pos, n, layer_start, first;
    bool halves;
} ds4_helper_carried;

struct ds4_session {
    ds4_engine *engine;
    ds4_dist_session *distributed;
    uint64_t tp_session_id;
    ds4_session *tp_next;
    uint8_t *tp_peer_state[DS4_TP_SHARE_SLOTS];
    uint64_t tp_peer_state_bytes[DS4_TP_SHARE_SLOTS];
    uint64_t tp_cycle_ack_id;
    bool tp_cycle_acked;
    bool tp_vocab_deferred;
    ds4_tp_vocab_top tp_vocab_tops[DS4_TP_SHARE_SLOTS];
    bool tp_vocab_whole;
    bool tp_plain_eval;
    bool tp_workers_behind;
    bool tp_alone_whole;
    bool tp_drop_resume;
    bool tp_leader_judges;
    bool tp_start_snapshot;
    uint64_t glm_reserved_graph_bytes;
    uint64_t ssd_drafter_session_bytes;
    bool ssd_drafter_workspace_borrowed;
#ifndef DS4_NO_GPU
#ifdef DS4_HAS_DEEPSEEK41_GPU
    ds41_gpu_graph ds41_graph;
    bool ds41_graph_ready;
#endif
    struct ds4_muse_graph *muse_graph;
    struct ds4_hy4_graph *hy4_graph;
    struct ds4_ergo_graph *ergo_graph;
    ds4_gpu_graph graph;
    ds4_glm_gpu_graph glm_graph;
    bool glm_graph_ready;
#ifdef DS4_HAS_QWEN4_GPU
    ds4_qwen4_gpu_graph qwen4_graph;
    bool qwen4_graph_ready;
    int qwen4_slot;
    bool qwen4_rewound;
    float *qwen4_verify_logits;
    uint64_t qwen4_spec_cycles;
    uint64_t qwen4_spec_accepted;
    uint64_t qwen4_spec_gpu_select_cycles;
    uint64_t qwen4_spec_gpu_select_rows;
    bool qwen4_device_logits_valid;
    uint32_t qwen4_device_logits_row;
    int qwen4_device_logits_argmax;
    uint64_t qwen4_device_logits_deferred;
    uint64_t qwen4_device_logits_materialized;
    uint64_t qwen4_compact_samples;
    uint64_t qwen4_compact_candidates;
    uint64_t qwen4_round_cycles, qwen4_round_drafter_commits;
    ds4_qwen4_cycle_split qwen4_cycle_split[2];
#endif
#ifdef DS4_HAS_MISTRAL5_GPU
    struct ds4_mistral5_gpu_graph *m5_graph;
    bool m5_graph_ready;
#endif
    uint32_t glm_dense_cache_len;
    int glm_mtp_draft;
    int glm_mtp_draft2;
    int glm_mtp_draft3;
    bool glm_mtp_have2;
    bool glm_mtp_have3;
    int glm_mtp_parent;
    int glm_mtp_have;
    int glm_mtp_chain[DS4_GLM_MTP_CHAIN_MAX];
    uint32_t glm_mtp_chain_n;
    uint64_t glm_chain_cycles;
    uint64_t glm_chain_drafted;
    uint64_t glm_chain_accepted;
    uint64_t glm_chain_full;
    uint64_t glm_chain_plain;
    uint64_t glm_chain_hist[DS4_GLM_MTP_CHAIN_MAX + 1];
    double glm_chain_verify_s;
    double glm_chain_draft_s;
    ds4_spec_window spec_window;
    ds4_spec_held spec_held;
    uint32_t qwen4_depth_window;
    uint32_t qwen4_depth_accepted;
    uint32_t qwen4_depth_cycles;
    uint32_t qwen4_second_window;
    uint32_t qwen4_second_samples;
    uint32_t qwen4_legacy_reject2_streak;
    uint32_t qwen4_depth_cooldown;
    uint64_t qwen4_depth2_cycles;
    uint64_t qwen4_depth3_cycles;
    uint64_t qwen4_depth3_accept2;
    uint64_t qwen4_depth4_cycles;
    uint64_t qwen4_depth4_accept2;
    uint64_t qwen4_depth4_accept3;
    uint64_t qwen4_depth3_engages;
    uint64_t qwen4_depth3_disengages;
    uint64_t qwen4_copy_cycles;
    uint64_t qwen4_copy_proposed;
    uint64_t qwen4_copy_accepted;
    uint64_t qwen4_copy_full;
    bool qwen4_depth3_engaged;
    bool glm_mtp_rollback_valid;
    uint32_t glm_mtp_rollback_pos;
    uint32_t glm_mtp_rollback_dense_len;
    int glm_mtp_rollback_first_token;
    int glm_spec_inside;
    uint32_t glm_mtp_min_pos;
    bool glm_mtp_window_primed;
    uint32_t glm_mtp_sched_window;
    uint32_t glm_mtp_sched_samples;
    uint32_t glm_mtp_sched_reject_streak;
    uint32_t glm_mtp_sched_cooldown;
    uint64_t glm_mtp_sched_verify_cycles;
    uint64_t glm_mtp_sched_accepted;
    uint64_t glm_mtp_sched_skipped;
    uint64_t glm_mtp_sched_seed_cycles;
    uint64_t glm_mtp_fused_cycles;
    uint64_t glm_mtp_sched_disengages;
    uint64_t dflash_cycles;
    uint64_t dflash_drafted;
    uint64_t dflash_accepted;
    uint64_t dflash_full;
    uint64_t dflash_plain;
    uint64_t dflash_hist[DS4_DFLASH_MAX_BLOCK + 1];
    double dflash_draft_s;
    double dflash_verify_s;
    double dflash_finish_s;
    float *dflash_sel_host;
    uint32_t dist_verify_rows;
    bool dist_verify_sampled;
    struct {
        int drafts[DS4_SPEC_PIPE_MAX_DRAFTS];
        uint32_t n;
        int parent;
        uint32_t pos;
    } spec_pipe;
    uint32_t qwen4_dist_verify_rows;
    int32_t qwen4_verify_argmax[4];
    bool qwen4_verify_argmax_valid;
    float *glm_mtp_hc;
    float *glm_mtp_logits0;
    float *glm_judge_rows;
    uint32_t glm_chain_tail_row;
    uint32_t glm_chain_tail_pos;
    bool glm_stage_verify_hc;
    uint32_t glm_stage_verify_pos;
    ds4_spec_frontier greedy_splitkv_anchor;
#endif
    ds4_kv_cache cpu_cache;
    ds4_cpu_decode_scratch cpu_scratch;
    token_vec checkpoint;
    ds4_vision_identity *checkpoint_images;
    size_t checkpoint_image_count;
    int test_rewind_floor;
    const ds4_vision_span *sync_images;
    size_t sync_image_count;
    ds4_vision_replay_fn vision_replay;
    void *vision_replay_ud;
    token_vec greedy_splitkv_segment;
    float *logits;
    float *sample_probs;
    float *mtp_logits;
    int greedy_splitkv_anchor_len;
#ifndef DS4_NO_GPU
    float *spec_row_logits;
    float *dspark_markov_bias;
    float *dspark_conf_features;
    size_t dspark_conf_features_cap;
#endif
    int mtp_draft_token;
#ifndef DS4_NO_GPU
    int dspark_draft_tokens[DS4_DSPARK_MAX_BLOCK_SIZE];
    uint32_t dspark_draft_len;
    uint32_t dspark_sched_cycles;
    uint32_t dspark_sched_accepted;
    uint32_t dspark_sched_no_draft;
    uint32_t dspark_sched_skip;
    uint32_t dspark_sched_lifetime_accepted;
    double dspark_sched_life_extra_ms;
    double dspark_sched_life_saved_ms;
    double dspark_sched_extra_ms;
    double dspark_sched_saved_ms;
    double dspark_last_target_eval_ms;
    double dspark_last_propose_ms;
    float dspark_last_confidence0;
    float dspark_sample_temperature;
    uint64_t *dspark_sample_rng;
    bool dspark_draft_valid;
    bool dspark_stochastic_draft;
    bool dspark_sampling;
#endif
    const struct ds4_spec_sampling *spec_sampling;
    ds4_block_limit_fn block_limit;
    void *block_limit_ud;
    bool spec_greedy_request;
    bool batch_gpu_argmax_allow;
    bool batch_gpu_argmax_exclude_stop;
    ds4_think_mode batch_gpu_argmax_think_mode;
    bool batch_argmax_valid;
    bool batch_argmax_prev;
    int batch_argmax_token;
    bool spec_exclude_stop;
    ds4_think_mode spec_think_mode;
    bool spec_next_held;
    int spec_next_token;
    int spec_next_pos;
#ifndef DS4_NO_GPU
    bool dspark_sched_skipped_cycle;
    bool dspark_sched_long_accept_seen;
    bool dspark_sched_bypass;
    bool dspark_last_confidence0_valid;
    ds4_dspark_spec_stats dspark_stats;
#endif
    uint64_t mtp_probe_total;
    uint64_t mtp_probe_hit;
    ds4_session_progress_fn progress;
    void *progress_ud;
    ds4_session_progress_fn display_progress;
    void *display_progress_ud;
    ds4_session_cancel_fn cancel;
    void *cancel_ud;
    uint32_t prefill_cap;
    int ctx_size;
    int sync_start;
    uint32_t helper_generation;
    uint32_t helper_piece, helper_pass_pos;
    bool helper_wide, helper_suffix_all, helper_shape_valid;
    ds4_helper_carried helper_carried;
    bool checkpoint_valid;
    bool logits_behind;
    bool layer_slice_started;
    bool mtp_draft_valid;
    bool slice_in_halves, slice_out_halves_ok, slice_out_halves;
    bool slice_next_known;
    int slice_next_token;
    bool greedy_splitkv_anchor_valid;
};

#define DS4_SESSION_IO_CHUNK (8u * 1024u * 1024u)
#ifdef DS4_HAS_DEEPSEEK41_GPU
typedef struct {
    ds4_gpu_tensor *tensor;
    uint64_t bytes;
    int format;
    uint32_t width;
    bool packed;
} ds41_state_span;
#endif
#ifdef DS4_HAS_QWEN4_GPU
#endif
typedef struct {
    uint32_t cap;
    float *lin_state;
    float *lin_hist;
    float *ple_hist;
    int    ple_prev[DS4_MAX_PLE_NGRAM];
    float *attn_k;
    float *attn_v;
    float *idx_k;
    uint32_t *pos3;
    int32_t mrope_delta;
} qwen4_ref_state;
#ifdef DS4_TEST_HOOKS
typedef struct {
    const char *name;
    uint64_t bytes;
} ds4_test_fake_tensor;
#endif
#define DS4_VISION_LAYOUT_DEEPSEEK4_NATURAL 1u

#define DS4_TP_HASH_SEED UINT64_C(1469598103934665603)
#ifndef DS4_NO_GPU
#define DS4_GLM_MTP_LONG_CONTEXT_DEFAULT 32768u
#ifdef DS4_HAS_QWEN4_GPU
#define DS4_QWEN4_TP_SPEC_CAP 4
#endif
typedef struct {
    ds4_session *session;
    const ds4_tokens *prompt;
    ds4_session_progress_fn user;
    void *user_ud;
} ds4_sync_progress;
#endif
typedef struct {
    ds4_session *session;
    ds4_session_progress_fn progress, display;
    void *progress_ud, *display_ud;
    ds4_session_cancel_fn cancel;
    void *cancel_ud;
    bool cancelled, dropped, failed;
    uint64_t chunk_ns;
    uint32_t chunk_current;
    uint32_t chunks;
    bool chunk_seen;
} ds4_tp_sync_progress;
#ifndef DS4_NO_GPU
#ifdef DS4_HAS_QWEN4_METAL

enum { QWEN4_BATCH_MAX_ROWS = 64 };

typedef struct {
    ds4_gpu_tensor *R, *ple_gated, *ple_normed;
    ds4_gpu_tensor *qkv, *ga, *gb, *lin_o;
    ds4_gpu_tensor *qg, *kp, *vp, *iq, *ik, *q, *gate, *iqn, *attn_o;
    ds4_gpu_tensor *mixed;
} qwen4_batch_row;

typedef struct {
    ds4_session *session;
    int tokens[2];
    uint32_t n;
    uint32_t row0;
} qwen4_batch_member;
#endif
typedef struct {
    int tier;
    bool active;
    bool full_attention_rows;
    ds4_gpu_tensor attn_norm;
    ds4_gpu_tensor hc_split;
    ds4_gpu_tensor hc_pre;
    ds4_gpu_tensor hc_post;
    ds4_gpu_tensor hc_comb;
    ds4_gpu_tensor qr;
    ds4_gpu_tensor qr_norm;
    ds4_gpu_tensor q;
    ds4_gpu_tensor kv_raw;
    ds4_gpu_tensor kv;
    ds4_gpu_tensor comp_kv_cur;
    ds4_gpu_tensor comp_sc_cur;
    ds4_gpu_tensor indexer_q;
    ds4_gpu_tensor indexer_weights;
    ds4_gpu_tensor heads;
    ds4_gpu_tensor attn_low;
    ds4_gpu_tensor attn_out;
    ds4_gpu_tensor after_attn_hc;
    ds4_gpu_tensor *saved_attn_norm;
    ds4_gpu_tensor *saved_hc_split;
    ds4_gpu_tensor *saved_hc_pre;
    ds4_gpu_tensor *saved_hc_post;
    ds4_gpu_tensor *saved_hc_comb;
    ds4_gpu_tensor *saved_qr;
    ds4_gpu_tensor *saved_qr_norm;
    ds4_gpu_tensor *saved_q;
    ds4_gpu_tensor *saved_kv_raw;
    ds4_gpu_tensor *saved_kv;
    ds4_gpu_tensor *saved_comp_kv_cur;
    ds4_gpu_tensor *saved_comp_sc_cur;
    ds4_gpu_tensor *saved_indexer_q;
    ds4_gpu_tensor *saved_indexer_weights;
    ds4_gpu_tensor *saved_heads;
    ds4_gpu_tensor *saved_attn_low;
    ds4_gpu_tensor *saved_attn_out;
    ds4_gpu_tensor *saved_after_attn_hc;
} metal_graph_attn_pre_alias;
#endif
#ifdef DS4_NO_GPU
#define DS4_FAMILY_DECODE(fn) NULL
#define DS4_FAMILY_PREFILL(fn) ds4_no_gpu_family_prefill
#define DS4_FAMILY_RELEASE(fn) NULL
#define DS4_FAMILY_VERIFY(fn) ds4_no_gpu_family_verify
#endif
#ifdef DS4_NO_GPU
#else
#define DS4_FAMILY_DECODE(fn) fn
#define DS4_FAMILY_PREFILL(fn) fn
#define DS4_FAMILY_RELEASE(fn) fn
#define DS4_FAMILY_VERIFY(fn) fn
#endif
#if !defined(DS4_NO_GPU) && defined(__APPLE__)
extern ds4_tp *g_tp_block_ctx;
#endif
uint32_t metal_graph_cuda_tp_output_tiers_for_head(
        int   head_tier,
        bool  cuda_tp_output,
        int   n_gpus,
        int   tiers[DS4_MAX_GPUS]);
#if defined(__APPLE__) && !defined(DS4_NO_GPU)
int ds4_gpu_decode_graphs_supported(void);
int ds4_gpu_decode_graph_begin(const ds4_decode_graph_key *key);
int ds4_gpu_decode_graph_end(const ds4_decode_graph_key *key);
void ds4_gpu_decode_graph_abort(const ds4_decode_graph_key *key);
void ds4_gpu_decode_graphs_invalidate(void);
int ds4_gpu_set_current_device(int logical_tier);
int ds4_gpu_set_current_device_fenced(int logical_tier);
void ds4_gpu_enable_q8_dequant_gemm(void);
int ds4_gpu_tensor_copy_async(ds4_gpu_tensor *dst, const ds4_gpu_tensor *src, uint64_t bytes);
int ds4_gpu_tensor_copy_xdev_default(ds4_gpu_tensor *dst,
                                     const ds4_gpu_tensor *src,
                                     uint64_t bytes);
int ds4_gpu_register_support_map(const void *map, uint64_t size, uint64_t bias);
int ds4_gpu_device_cache_support_tensors(int device_id,
                                          int exec_device_id,
                                          const ds4_tensor_range *ranges,
                                          int n_ranges,
                                          int main_model);
uint64_t ds4_gpu_tier_free_vram(int logical_tier);
ds4_gpu_tensor *ds4_gpu_tensor_alloc_ptr_on(int tier, uint64_t bytes);
ds4_gpu_tensor *ds4_gpu_tensor_alloc_managed_on(int tier, uint64_t bytes);
int ds4_gpu_tensor_copy_xdev(ds4_gpu_tensor *dst,
                              const ds4_gpu_tensor *src,
                              uint64_t bytes);
int ds4_gpu_tensor_copy_xdev3(ds4_gpu_tensor       *dst0,
                              const ds4_gpu_tensor *src0,
                              uint64_t              bytes0,
                              ds4_gpu_tensor       *dst1,
                              const ds4_gpu_tensor *src1,
                              uint64_t              bytes1,
                              ds4_gpu_tensor       *dst2,
                              const ds4_gpu_tensor *src2,
                              uint64_t              bytes2);
int ds4_gpu_tensor_copy_xdev_ordered(ds4_gpu_tensor *dst,
                                      const ds4_gpu_tensor *src,
                                      uint64_t bytes);
int ds4_gpu_tensor_wait_xdev(const ds4_gpu_tensor *src, int dst_tier);
int ds4_gpu_moe_handoff_pack_tensor(
        ds4_gpu_tensor       *packed,
        const ds4_gpu_tensor *ffn_norm,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *weights,
        uint32_t              n_embd,
        uint32_t              n_expert);
int ds4_gpu_q8_cache_suppressed(void);
void ds4_gpu_set_q8_cache_suppressed(int suppressed);
int ds4_gpu_set_decode_fast_attention(int enabled);
int ds4_gpu_matmul_q8_0_top1_tensor(
        ds4_gpu_tensor       *selected,
        ds4_gpu_tensor       *values,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint32_t                index_offset);
int ds4_gpu_dsv4_qkv_rms_norm_rows_kv_rope_tensor(
        ds4_gpu_tensor       *q_out,
        const ds4_gpu_tensor *q,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                q_weight_offset,
        uint32_t                q_n,
        ds4_gpu_tensor       *kv_out,
        const ds4_gpu_tensor *kv,
        uint64_t                kv_weight_offset,
        uint32_t                kv_n,
        uint32_t                rows,
        uint32_t                kv_n_head,
        uint32_t                kv_head_dim,
        uint32_t                n_rot,
        uint32_t                pos0,
        uint32_t                n_ctx_orig,
        bool                    inverse,
        float                   freq_base,
        float                   freq_scale,
        float                   ext_factor,
        float                   attn_factor,
        float                   beta_fast,
        float                   beta_slow,
        float                   eps);
extern ds4_gpu_ctx g_gpu[DS4_MAX_GPUS];
extern int         g_n_gpus;
extern int         g_gpu_peer_ok[DS4_MAX_GPUS][DS4_MAX_GPUS];
#endif
#if defined(DS4_NO_GPU)
extern ds4_gpu_ctx g_gpu[DS4_MAX_GPUS];
extern int         g_n_gpus;
extern int         g_gpu_peer_ok[DS4_MAX_GPUS][DS4_MAX_GPUS];
#endif
extern const char DS4_REASONING_EFFORT_MAX_PREFIX[];
bool ds4_backend_uses_graph(ds4_backend backend);
bool glm_graph_env_present(const char *rocm_name, const char *metal_name);
const char *glm_graph_env_value(const char *rocm_name,
                                       const char *metal_name);
extern const ds4_shape DS4_SHAPE_FLASH41;
extern const ds4_shape DS4_SHAPE_GLM52;
extern const ds4_shape DS4_SHAPE_GLM53;
extern const ds4_shape DS4_SHAPE_QWEN4_EXP;
extern const ds4_shape DS4_SHAPE_QWEN4_MINI;
extern ds4_shape g_ds4_shape;
extern bool g_ds4_flash_vision_exp;
extern uint32_t g_ds4_compress_ratios[DS4_MAX_LAYER];
extern ds4_qwen4_ple_hash g_ds4_qwen4_ple;
bool ds4_model_is_glm53(void);
uint32_t directional_steering_layer_count(void);
#ifndef DS4_NO_GPU
ds4_gpu_tensor *directional_steering_dirs_load(const char *path);
int ds4_steering_load(ds4_steering *st, const ds4_engine *e, const char *family);
bool ds4_steering_on(const ds4_steering *st, bool attn);
bool ds4_steering_apply(const ds4_steering *st, ds4_gpu_tensor *x, uint32_t il, uint32_t rows,
                        bool attn, bool bf16_round);
bool ds4_steering_session_loaded(ds4_session *s);
float ds4_steering_session_ffn(ds4_session *s);
void ds4_steering_session_set_ffn(ds4_session *s, float scale);
#endif
bool ds4_glm53_layer_is_kda(uint32_t il);
bool ds4_model_is_qwen4(void);
bool ds4_model_is_muse(void);
bool ds4_muse_layer_is_sliding(uint32_t il);
void ds4_muse_set_vocab_slice(ds4_session *s, bool on);
void ds4_ergo_set_vocab_slice(ds4_session *s, bool on);
void ds4_mistral5_set_vocab_slice(ds4_session *s, bool on);
extern int g_tp_dense_phase_prefill;
__attribute__((unused)) void ds4_tp_dense_split(uint32_t rank, uint32_t world,
                                                       uint32_t units, uint32_t align,
                                                      uint32_t *first, uint32_t *count);
void ds4_tp_dense_split_every_rank(uint32_t rank, uint32_t world, uint32_t units, uint32_t align,
                                   uint32_t *first, uint32_t *count);
void ds4_tp_dense_split_by_shares(uint32_t rank, uint32_t world, uint32_t units, uint32_t align,
                                  uint32_t *first, uint32_t *count);
bool ds4_tp_decode_heads(uint32_t rank, uint32_t world, uint32_t *head0, uint32_t *n_heads);
bool ds4_tp_decode_experts(uint32_t rank, uint32_t world, uint32_t *first, uint32_t *count);
void ds4_tp_expert_range(uint32_t rank, uint32_t world, uint32_t n_expert,
                                uint32_t *first, uint32_t *count);
__attribute__((unused)) void ds4_tp_expert_prefill_range(uint32_t rank, uint32_t world, uint32_t n_expert,
                                                                uint32_t *first, uint32_t *count);
bool ds4_tp_prefill_rows_home(void);
bool ds4_tp_decode_leader(void);
bool ds4_tp_prefill_drop(void);
uint32_t ds4_tp_prefill_drop_at(void);
void ds4_tp_expert_map_range(uint32_t rank, uint32_t world, uint32_t n_expert,
                             uint32_t *first, uint32_t *count);
const char *ds4_tp_leader_expert_window_refused(uint32_t world);
void qwen4_tp_expert_range(uint32_t rank, uint32_t world, uint32_t n_expert,
                                  uint32_t *first, uint32_t *count);
extern uint32_t g_qwen4_tp_plan_world __attribute__((unused));
extern bool g_qwen4_tp_split_attn;
extern bool g_qwen4_tp_split_shared __attribute__((unused));
extern bool g_qwen4_tp_split_delta __attribute__((unused));
extern bool g_glm53_tp_split_kda;
extern int g_glm53_kda_intent __attribute__((unused));
extern bool g_glm53_kda_possible __attribute__((unused));
extern uint32_t g_glm53_kda_h0 __attribute__((unused)), g_glm53_kda_nh __attribute__((unused));
extern bool g_glm53_tp_split_dense;
extern bool g_glm_tp_split_vocab __attribute__((unused));
extern bool g_qwen4_tp_split_vocab __attribute__((unused));
uint32_t ds4_tp_window_slots(uint32_t first, uint32_t n,
                                    uint32_t (*layer_gates)(uint32_t il),
                                    uint32_t *slots);
uint32_t ds4_tp_gate_mask(uint32_t n_layers, uint32_t (*layer_gates)(uint32_t il),
                          uint64_t mask[DS4_TP_GATE_MASK_WORDS]);
extern const uint8_t ksigns_iq2xs[128];
extern const uint64_t iq2xxs_grid[256];
void ds4_die(const char *msg);
uint32_t ds4_expected_layer_compress_ratio(uint32_t il);
bool ds41_kv_source(uint32_t il);
bool ds41_index_source(uint32_t il);
bool ds41_engram_layer(uint32_t il);
bool ds41_stage_boundary(uint32_t il);
void ds4_die_errno(const char *what, const char *path);
bool ds4_streq(ds4_str s, const char *z);
bool ds4_str_contains(ds4_str s, const char *needle);
void *xcalloc(size_t n, size_t size);
void *xmalloc(size_t size);
void *xrealloc(void *ptr, size_t size);
double now_sec(void);
bool ds4_env_flag(const char *name, bool dflt);
uint32_t ds4_spec_window_rows(void);
int ds4_spec_window_cycle(ds4_session *s, ds4_spec_window *win, const ds4_spec_window_ops *ops, void *ctx,
                          int first_token, uint32_t pos, uint32_t ctx_cap, uint32_t rows,
                          int *accepted, int accepted_cap, char *err, size_t errlen);
void ds4_spec_greedy_prepare(ds4_session *s, const ds4_spec_window_ops *ops, void *ctx, int first,
                             uint32_t pos, uint32_t ctx_cap, uint32_t rows, int accepted_cap,
                             ds4_spec_greedy_round *round);
int ds4_spec_greedy_finish(ds4_session *s, const ds4_spec_window_ops *ops, void *ctx,
                           const ds4_spec_greedy_round *round, const int32_t *argmax,
                           const ds4_decode_mask *mask, int *accepted, char *err, size_t errlen);
bool ds4_spec_greedy_stop(const ds4_session *s, const ds4_decode_mask *mask, int token);
uint32_t ds4_spec_greedy_prefix(const ds4_session *s, const ds4_decode_mask *mask, const int *tokens,
                                const int32_t *winners, uint32_t rows);
int ds4_spec_pipeline_cycle(ds4_session *s, int first_token, uint32_t ctx_cap, int *accepted, int accepted_cap,
                            char *err, size_t errlen);
bool ds4_glm_pipe_mtp_prefer(void);
bool ds4_glm_dfly_path_prefer(const char *path);
int ds4_spec_dflash_pipeline_cycle(ds4_session *s, ds4_spec_window *win, const ds4_spec_window_ops *ops, void *ctx,
                                   int first_token, uint32_t ctx_cap, uint32_t rows, int *accepted, int accepted_cap,
                                   char *err, size_t errlen);
void ds4_spec_window_shadow_drop(ds4_spec_window *win);
bool ds4_session_spec_shadow_due(const ds4_session *s);
void ds4_session_spec_shadow(ds4_session *s, int token, uint32_t pos);
void *ds4_spec_held_begin(ds4_spec_held *h, const void *owner, const void *state, size_t bytes);
bool ds4_spec_held_also(ds4_spec_held *h, void *state, size_t bytes);
bool ds4_spec_held_end(ds4_spec_held *h, bool ok, uint32_t pos, uint32_t rows, int first_token);
bool ds4_spec_held_take(ds4_spec_held *h, const void *owner, void *state, uint32_t pos, uint32_t rows,
                        int first_token);
bool ds4_spec_held_commit(ds4_spec_held *h);
void ds4_spec_held_drop(ds4_spec_held *h);
void ds4_spec_held_free(ds4_spec_held *h);
int ds4_session_eval_speculative_argmax_support(ds4_session *s, int first_token, int max_tokens, int eos_token,
                                                bool ignore_eos, ds4_think_mode think_mode,
                                                int *accepted, int accepted_cap, char *err, size_t errlen);
bool ds4_engine_dspark_stage(const ds4_engine *e);
int ds4_engine_support_draft_tokens(ds4_engine *e);
uint32_t ds4_spec_block_rows(const ds4_session *s, const int *toks, uint32_t n);
uint32_t ds4_session_prefill_draft_tail(const ds4_session *s);
bool ds4_spec_block_takes(const ds4_session *s, const int *toks, uint32_t kept, int token);
int ds4_spec_check_steps(ds4_session *s, const int *toks, uint32_t rows,
                         int *accepted, char *err, size_t errlen);
int ds4_session_eval_speculative_masked(ds4_session *s, int first_token, int max_tokens,
                                       const ds4_decode_mask *mask, float temperature, int top_k,
                                       float top_p, float min_p, uint64_t *rng,
                                       int *accepted, int accepted_cap, char *err, size_t errlen);
int ds4_spec_tp_verdict(ds4_session *s, const float *rows, size_t row_stride, const int *toks, uint32_t rows_n,
                        uint32_t *kept, int *replacement, char *err, size_t errlen);
int ds4_spec_judge_rows(ds4_session *s, const float *rows, size_t row_stride, const int *toks, uint32_t rows_n,
                        uint32_t *kept, int *replacement, char *err, size_t errlen);
static inline void ds4_spec_hold_next(ds4_session *s, int token) {
    s->spec_next_held = true;
    s->spec_next_token = token;
    s->spec_next_pos = s->checkpoint.len;
}
static inline bool ds4_spec_take_next(ds4_session *s, int *token) {
    if (!s->spec_next_held) return false;
    s->spec_next_held = false;
    if (s->spec_next_pos != s->checkpoint.len) return false;
    *token = s->spec_next_token;
    return true;
}
void ds4_spec_window_print(const ds4_spec_window *win, const char *who);
void ds4_spec_held_print(const ds4_spec_held *h, const char *who);
typedef struct {
    void *ctx;
    bool (*wait_pre)(void *ctx, uint32_t layer);
    bool (*enter)(void *ctx, uint32_t k, uint32_t row0, uint32_t rows);
    void (*leave)(void *ctx, uint32_t k);
    bool (*pre)(void *ctx, uint32_t k, uint32_t layer);
    bool (*mixer)(void *ctx, uint32_t k, uint32_t layer);
    bool (*post)(void *ctx, uint32_t k, uint32_t layer);
    bool (*flush_after)(void *ctx, uint32_t layer);
} ds4_segments_ops;
uint32_t ds4_segments_wanted(uint32_t rows);
bool ds4_rows_table(uint32_t world, uint32_t total, uint32_t align, uint32_t min_rows,
                    uint32_t *row0, uint32_t *rows);
uint64_t ds4_rows_peer_gate(uint32_t il, uint32_t peer, uint32_t rows,
                            const ds4_gpu_tensor *out, uint64_t out_bytes,
                            ds4_gpu_tensor *in, uint64_t in_bytes);
bool ds4_rows_gather(uint32_t il, uint32_t world, uint32_t me, uint32_t to, const uint32_t *first,
                     const uint32_t *count, ds4_gpu_tensor *t, uint64_t row_bytes);
bool ds4_rows_trail_push(ds4_rows_trail *t, uint64_t seq, uint32_t il, uint32_t peer, uint32_t kind);
bool ds4_rows_chain_receive(uint32_t il, uint32_t me, ds4_gpu_tensor *in, uint64_t bytes, uint64_t *seq);
bool ds4_rows_chain_send(uint32_t il, uint32_t world, uint32_t me, const ds4_gpu_tensor *out, ds4_gpu_tensor *final_in,
                         uint64_t bytes, ds4_rows_trail *trail, uint32_t kind);
bool ds4_rows_ffn(uint32_t il, const ds4_rows_ffn_ops *o, uint64_t *part_seq);
bool ds4_rows_ffn_sum(const ds4_rows_ffn_ops *o, ds4_gpu_tensor *own, uint32_t elems, uint64_t *part_seq);
bool ds4_rows_table_tail(uint32_t world, uint32_t total, uint32_t align, uint32_t min_rows,
                         const ds4_rows_plan *plan, uint32_t *tail, uint32_t *row0, uint32_t *rows);
#define DS4_ROWS_TAPED_MAX 16u
typedef enum {
    DS4_ROWS_TAPED_REPLAYED,
    DS4_ROWS_TAPED_UNRECORDED,
    DS4_ROWS_TAPED_ROW_FAILED,
    DS4_ROWS_TAPED_REPLAY_FAILED,
} ds4_rows_taped_result;
typedef bool (*ds4_rows_tape_row_fn)(void *ctx, uint32_t row);
ds4_rows_taped_result ds4_rows_taped(uint32_t n, ds4_rows_tape_row_fn encode_row, void *ctx);
ds4_gpu_tensor *metal_graph_tensor_row_view(const ds4_gpu_tensor *base, uint32_t row, uint64_t row_values);
void ds4_rows_views_free(ds4_gpu_tensor **const *slots, size_t n);
bool ds4_rows_views_make(ds4_gpu_tensor **const *slots, ds4_gpu_tensor *const *bases, const uint64_t *row_values,
                         size_t n, uint32_t row);
bool ds4_rows_logits_copy(ds4_gpu_tensor *const *logits, const ds4_gpu_tensor *batch_logits, uint32_t n);
bool ds4_session_batch_read_logits(ds4_decode_item *items, int count, ds4_gpu_tensor *(*logits)(const ds4_session *s));
#define DS4_HAS_BATCH_GPU_ARGMAX 1
bool ds4_batch_gpu_argmax_env_enabled(void);
bool ds4_session_batch_gpu_argmax_wanted(const ds4_session *s);
bool ds4_batch_gpu_argmax_wanted(const ds4_decode_item *items, int count, const ds4_engine *e);
bool ds4_session_publish_batch_argmax(ds4_session *s, int token);
void ds4_session_publish_batch_host_logits(ds4_session *s);
void ds4_session_finish_batch_logits(ds4_session *s, const ds4_batch_paths *paths);
void ds4_session_release_batch_argmax_behind(ds4_session *s, bool had_batch_argmax,
                                             const ds4_batch_paths *paths);
void ds4_session_apply_restored_logits(ds4_session *s, const float *logits, int pos);
bool ds4_tp_batch_coherent_gates_wanted(ds4_decode_item *items, int count,
                                        const ds4_engine *e, const ds4_session *prefill,
                                        uint32_t exec);
void ds4_session_batch_say_once(bool *said, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
#define DS4_ROWS_DROP_REST_MS 600000u
typedef struct {
    uint32_t world, rank, n_expert, tail_rank, rank_floor_rows, tail_floor_rows;
} ds4_rows_follow_family;
bool ds4_rows_follow_on(void);
void ds4_rows_follow_bind(void);
bool ds4_rows_follow_chunk(const ds4_rows_follow_family *family, uint32_t *agreed);
const ds4_rows_plan *ds4_rows_follow_plan(bool next_chunk);
void ds4_rows_follow_experts(uint32_t rank, uint32_t world, uint32_t n_expert, uint32_t *first, uint32_t *count);
void ds4_rows_follow_cut_by_launch(uint32_t world, uint32_t rows, const ds4_rows_plan *plan, const char *why);
#if defined(__APPLE__) && !defined(DS4_NO_GPU)
typedef struct {
    uint64_t offset[DS4_TP_PREFETCH_MAX];
    uint64_t bytes[DS4_TP_PREFETCH_MAX];
    uint32_t n;
} ds4_gate_prefetch;
void ds4_gate_prefetch_rows(ds4_gate_prefetch *p, const ds4_tensor *t, uint64_t row0, uint64_t rows);
void ds4_gate_prefetch_tensor(ds4_gate_prefetch *p, const ds4_tensor *t);
void ds4_gate_prefetch_set(const ds4_gate_prefetch *p, uint32_t gate, const ds4_model *m,
                           const char *family, bool verify_rows);
#endif
void ds4_segments_span(uint32_t n, uint32_t parts, uint32_t align, uint32_t k, uint32_t *row0, uint32_t *rows);
int ds4_segments_drive(uint32_t n, uint32_t parts, uint32_t align, uint32_t layer0, uint32_t layer_end,
                       const ds4_segments_ops *ops);
bool ds4_verify_expert_overlap_on(void);
void ds4_verify_expert_overlap_note(const int32_t *selected, uint32_t rows, uint32_t slots, const char *who);
ds4_gpu_tensor *ds4_draft_head_q4(const ds4_model *m, const ds4_tensor *w, const char *who);
const char *ds4_draft_vocab_spec(void);
bool ds4_draft_head_load(ds4_draft_head *h, const ds4_model *m, const ds4_tensor *w, const ds4_vocab *vocab,
                         const char *gather_path, const char *who, bool (*fits)(uint64_t));
void ds4_draft_head_free(ds4_draft_head *h);
bool ds4_draft_head_argmax(const ds4_draft_head *h, ds4_gpu_tensor *out_token, ds4_gpu_tensor *scores,
                           ds4_gpu_tensor *partials, uint32_t in_dim, const ds4_gpu_tensor *x);
bool ds4_draft_head_argmax_prob(const ds4_draft_head *h, ds4_gpu_tensor *out_token, ds4_gpu_tensor *out_prob,
                                ds4_gpu_tensor *scores, ds4_gpu_tensor *partials, uint32_t in_dim,
                                const ds4_gpu_tensor *x, const ds4_gpu_tensor *stop_flag);
extern ds4_expert_profile g_expert_profile;
void ds4_expert_profile_record(
        uint32_t      il,
        uint32_t      pos,
        const int32_t selected[DS4_MAX_EXPERT_USED],
        const float   weights[DS4_MAX_EXPERT_USED],
        bool          is_hash);
void sleep_sec(double sec);
void power_sleep(double work_sec, uint32_t power_percent);
void ds4_log(FILE *fp, ds4_log_type type, const char *fmt, ...);
bool write_f32_binary_file(const char *path, const float *data, uint64_t n);
bool read_f32_binary_file(const char *path, float *data, uint64_t n);
float *directional_steering_dirs_read(const char *path, uint64_t *n);
extern ds4_thread_pool g_pool;
void ds4_threads_init(void);
void ds4_parallel_for(uint64_t n_rows, ds4_parallel_fn fn, void *ctx);
bool cursor_read(ds4_cursor *c, void *dst, uint64_t n);
bool cursor_u32(ds4_cursor *c, uint32_t *v);
uint64_t align_up(uint64_t value, uint64_t alignment);
const gguf_type_info *tensor_type(uint32_t type);
const char *tensor_type_name(uint32_t type);
bool tensor_nbytes(uint32_t type, uint64_t elements, uint64_t *bytes);
ds4_cursor cursor_at(const ds4_model *m, uint64_t pos);
bool model_get_string(const ds4_model *m, const char *key, ds4_str *out);
bool model_get_u32(const ds4_model *m, const char *key, uint32_t *out);
bool model_get_token_id(const ds4_model *m, const char *key, int *out);
bool model_get_u64_compat(const ds4_model *m, const char *key, uint64_t *out);
bool model_get_f32_compat(const ds4_model *m, const char *key, float *out);
bool model_get_bool(const ds4_model *m, const char *key, bool *out);
bool model_get_array(const ds4_model *m, const char *key, ds4_array_ref *out);
void model_open(ds4_model *m, const char *path, bool metal_mapping,
                       bool prefetch_cpu);
void ds4_model_configure_disk_table_common(ds4_model *m, const char *path, const char *what);
bool ds4_model_ngram_disk_tables(ds4_engine *e, ds4_disk_rows_server *server);
bool model_get_u32_any(const ds4_model *m, const char *const *keys,
                              size_t nkeys, uint32_t *out);
bool model_get_u32_array_any(const ds4_model *m, const char *const *keys,
                                    size_t nkeys, uint32_t *out,
                                    uint32_t cap, uint32_t *n_out);
bool ds4_tensor_mtp_stage(ds4_str name, uint32_t *stage);
ds4_dspark_summary model_dspark_summary(const ds4_model *m);
void model_print_dspark_summary(const ds4_model *m);
ds4_tensor *model_find_tensor(const ds4_model *m, const char *name);
bool dflash_weights_bind(ds4_dflash_weights *dw, const ds4_model *m,
                                char *err, size_t errlen);
#ifndef DS4_NO_GPU
#ifndef __APPLE__
bool accelerator_cache_model_tensors(ds4_backend backend,
                                            const ds4_model *m,
                                            const uint64_t *span_offsets,
                                            const uint64_t *span_sizes,
                                            uint32_t span_count);
#endif
#ifndef __APPLE__
#else
bool accelerator_cache_model_tensors(ds4_backend backend,
                                            const ds4_model *m,
                                            const uint64_t *span_offsets,
                                            const uint64_t *span_sizes,
                                            uint32_t span_count);
#endif
#endif
const void *tensor_data(const ds4_model *m, const ds4_tensor *t);
void model_warm_weights(const ds4_model *m);
void f16_round_inplace_cpu(float *x, uint32_t n);
void dsv4_fp8_kv_quantize_row_inplace_cpu(float *x, uint32_t head_dim, uint32_t n_rot);
float ds4_vec_dot_q2_K_f32(int n, const block_q2_K *x, const float *y);
float ds4_vec_dot_q4_K_f32(int n, const block_q4_K *x, const float *y);
extern const float ds4_mxfp4_values[16];
float ds4_vec_dot_mxfp4_f32(int n, const block_mxfp4 *x, const float *y);
float ds4_vec_dot_q5_K_f32(int n, const block_q5_K *x, const float *y);
float ds4_vec_dot_q6_K_f32(int n, const block_q6_K *x, const float *y);
float ds4_vec_dot_iq2_xxs_f32(int n, const block_iq2_xxs *x, const float *y);
extern const ds4_family_ops ds4_family_deepseek4;
extern const ds4_family_ops *g_ds4_family;
extern const ds4_family_ops ds4_family_deepseek41, ds4_family_glm52, ds4_family_glm53,
    ds4_family_qwen4, ds4_family_muse, ds4_family_mistral5;
uint32_t ds4_layer_compress_ratio(uint32_t il);
uint32_t required_u32(const ds4_model *m, const char *key);
uint64_t required_u64_compat(const ds4_model *m, const char *key);
float required_f32(const ds4_model *m, const char *key);
bool required_bool(const ds4_model *m, const char *key);
ds4_tensor *required_tensor(const ds4_model *m, const char *name);
ds4_tensor *tensor_by_namef(const ds4_model *m, const char *fmt, uint32_t layer);
ds4_tensor *required_tensorf(const ds4_model *m, const char *fmt, uint32_t layer);
ds4_tensor *tensor_by_mtp_stage_suffix(
        const ds4_model *m,
        uint32_t         stage,
        const char      *suffix);
void family_limit(const char *family, const char *what, uint64_t got, uint64_t max);
void tensor_expect_shape(const ds4_tensor *t, uint32_t ndim, uint64_t d0, uint64_t d1, uint64_t d2);
void tensor_expect_types(const ds4_tensor *t, uint32_t ndim, uint64_t d0, uint64_t d1, uint64_t d2,
                         const uint32_t *types, size_t n_types, const char *refusal, const char *role);
void tensor_expect_layout(
        const ds4_tensor *t,
        uint32_t          type,
        uint32_t          ndim,
        uint64_t          d0,
        uint64_t          d1,
        uint64_t          d2);
bool tensor_type_is_glm_dense_quant(uint32_t type);
bool tensor_type_is_dense_quant(uint32_t type);
void tensor_expect_glm_dense_quant_layout(
        const ds4_tensor *t,
        uint32_t          ndim,
        uint64_t          d0,
        uint64_t          d1,
        uint64_t          d2);
void tensor_expect_dense_quant_layout(
        const ds4_tensor *t,
        uint32_t          ndim,
        uint64_t          d0,
        uint64_t          d1,
        uint64_t          d2);
void tensor_expect_optional(
        const ds4_tensor *t,
        uint32_t          type,
        uint32_t          ndim,
        uint64_t          d0,
        uint64_t          d1,
        uint64_t          d2);
bool tensor_type_is_f16_or_q8_0(uint32_t type);
void tensor_expect_f16_or_q8_0_layout(
        const ds4_tensor *t,
        uint32_t          ndim,
        uint64_t          d0,
        uint64_t          d1,
        uint64_t          d2);
bool tensor_is_routed_expert_type(uint32_t type);
DS4_MAYBE_UNUSED uint64_t routed_expert_row_bytes(const ds4_tensor *t);
bool streaming_layer_routed_expert_bytes(
        const ds4_layer_weights *layer,
        uint64_t               *per_expert_bytes_out);
DS4_MAYBE_UNUSED bool streaming_layer_gate_down_expert_bytes(
        const ds4_layer_weights *layer,
        uint64_t               *gate_expert_bytes,
        uint64_t               *down_expert_bytes);
bool ds4_streaming_routed_expert_bytes(
        const ds4_weights *weights,
        uint64_t          *per_expert_bytes_out);
DS4_MAYBE_UNUSED bool weights_streaming_layer_experts_uniform(
        const ds4_weights *w,
        uint32_t           il);
uint32_t ds4_streaming_cache_experts_for_byte_budget(
        const ds4_weights *weights,
        uint64_t           bytes,
        uint64_t          *per_expert_bytes_out);
#ifndef DS4_NO_GPU
ds4_gpu_stream_expert_table graph_stream_expert_table_make(
        const ds4_model         *model,
        const ds4_layer_weights *layer,
        uint32_t                 il,
        uint64_t                 gate_expert_bytes,
        uint64_t                 down_expert_bytes);
#endif
uint64_t ds4_add_sat_u64(uint64_t a, uint64_t b);
uint64_t ds4_mul_sat_u64(uint64_t a, uint64_t b);
double ds4_bytes_to_gib(uint64_t bytes);
void tensor_expect_routed_expert(
        const ds4_tensor *t,
        uint32_t          ndim,
        uint64_t          d0,
        uint64_t          d1,
        uint64_t          d2);
bool weights_norm_output_head(const ds4_weights *w);
bool weights_have_output_head(const ds4_weights *w);
bool weights_norm_partial_output_head(const ds4_weights *w);
bool weights_have_partial_output_head(const ds4_weights *w);
void tensor_expect_qwen4_dense_layout(
        const ds4_tensor *t, uint32_t ndim, uint64_t d0, uint64_t d1, uint64_t d2);
void tensor_expect_qwen4_expert_layout(
        const ds4_tensor *t, uint64_t d0, uint64_t d1, uint64_t d2);
bool weights_deepseek4_layer_has_required(const ds4_layer_weights *l, uint32_t il);
bool weights_layer_has_required(const ds4_layer_weights *l, uint32_t il);
bool weights_layers_bound(const ds4_weights *w, uint32_t layer_start, uint32_t layer_end);
const ds4_layer_weights *weights_first_bound_layer(const ds4_weights *w);
void weights_validate_deepseek4_layout(
        const ds4_weights *w,
        uint32_t           layer_start,
        uint32_t           layer_end,
        bool               require_token_embd,
        bool               require_output);
void ds4_select_shape_from_metadata(
        uint32_t n_layer,
        uint32_t n_embd,
        uint32_t n_vocab,
        uint32_t n_head,
        uint32_t n_head_kv,
        uint32_t n_head_dim,
        uint32_t n_value_dim,
        uint32_t n_rot,
        uint32_t n_lora_q,
        uint32_t n_lora_o,
        uint32_t n_out_group,
        uint32_t n_expert,
        uint32_t n_expert_used,
        uint32_t n_ff_exp,
        uint32_t n_expert_shared,
        uint32_t n_hash_layer,
        uint32_t n_swa,
        uint32_t n_indexer_head,
        uint32_t n_indexer_head_dim,
        uint32_t n_indexer_top_k,
        uint32_t n_hc,
        uint32_t n_hc_sinkhorn_iter);
void validate_compress_ratio_metadata(const ds4_model *m);
void validate_swiglu_clamp_metadata(const ds4_model *m);
void config_expect_u32(const char *name, uint32_t got, uint32_t expected);
void config_expect_u64(const char *name, uint64_t got, uint64_t expected);
void config_expect_f32(const char *name, float got, float expected);
void config_expect_epsilon(const char *name, float got, float expected);
void config_expect_bool(const char *name, bool got, bool expected);
void config_validate_fixed_shape(uint32_t n_layer);
void config_validate_glm53_layer_types(const ds4_model *m);
void config_validate_qwen35_layer_types(const ds4_model *m,
                                               uint32_t block_count);
void config_validate_qwen35_model(const ds4_model *m);
void config_expect_u32_array(const ds4_model *m, const char *key,
                                    const uint32_t *expected, uint32_t count);
void config_read_u64_array(const ds4_model *m, const char *key, const char *alt, uint64_t *out, uint32_t max,
                           uint32_t *n_out);
uint64_t config_engram_buckets(const char *what, const uint64_t *offsets64, const uint64_t *sizes64, uint32_t count,
                               uint32_t *offsets, uint32_t *sizes);
extern float g_qwen4_rope_freq[32];
extern float g_qwen4_rope_mscale;
extern uint32_t g_qwen4_native_ctx;
extern bool g_qwen4_rope_yarn;
int ds4_qwen_config_read(const ds4_aux_model *model, ds4_qwen_config *cfg);
#ifndef DS4_NO_GPU
void vision_weights_bind(
        ds4_glm53_vision_weights *w,
        const ds4_model           *m);
uint64_t deepseek4_vision_required_offset(
        const ds4_model *m,
        const char *name,
        uint32_t type,
        uint32_t ndim,
        const uint64_t *dims);
#ifdef DS4_HAS_QWEN4_GPU
uint32_t qwen4_vision_max_tokens(void);
int qwen4_vision_encode_image(const ds4_model *vm, const ds4_qwen4_vision_weights *w, const ds4_image *image,
                                     uint32_t min_tokens, uint32_t max_tokens, float **out, ds4_image_patches *patches,
                                     char *error, size_t error_cap);
#endif
#endif
void weights_bind_norm_output(
        ds4_weights     *w,
        const ds4_model *m,
        bool             required,
        bool             optional);
void weights_bind_deepseek4_layer(ds4_layer_weights *l, const ds4_model *m, uint32_t il);
void model_map_span_vec_append(ds4_model_map_span_vec *spans, uint64_t lo, uint64_t hi, bool isolate);
bool glm_stream_resident_decode_layer_supported(
        const ds4_layer_weights *l,
        uint32_t                 il);
extern uint32_t g_glm_streaming_full_resident_start;
extern uint32_t g_glm_streaming_full_resident_layers;
extern bool g_glm_streaming_runtime_static_map_enabled;
bool glm_stream_resident_decode_layer_enabled(
        const ds4_layer_weights *l,
        uint32_t                 il);
bool glm_stream_expert_cache_addr_layout_supported(
        const ds4_weights       *w,
        const ds4_layer_weights *l,
        uint32_t                 il);
bool glm_stream_selected_expert_cache_supported(
        const ds4_layer_weights *l,
        uint32_t                 il);
bool weights_model_map_decode_static_supported(const ds4_weights *w);
bool model_map_span_vec_finish(ds4_model_map_span_vec *spans);
DS4_MAYBE_UNUSED bool weights_model_map_spans(
        const ds4_weights *w,
        uint32_t layer_start,
        uint32_t layer_end,
        bool include_output,
        ds4_model_map_span_vec *spans);
DS4_MAYBE_UNUSED bool weights_model_map_qwen4_sharded_spans(
        const ds4_weights *w,
        const ds4_model   *m,
        uint32_t           first,
        uint32_t           count,
        ds4_model_map_span_vec *spans);
DS4_MAYBE_UNUSED bool weights_model_map_decode_layer_spans(
        const ds4_weights *w,
        uint32_t il,
        ds4_model_map_span_vec *spans);
DS4_MAYBE_UNUSED bool weights_model_map_decode_static_slice_spans(
        const ds4_weights *w,
        uint32_t layer_start,
        uint32_t layer_end,
        bool include_token,
        bool include_output,
        ds4_model_map_span_vec *spans);
DS4_MAYBE_UNUSED bool weights_model_map_decode_runtime_spans(
        const ds4_weights *w,
        bool include_token,
        bool include_output,
        ds4_model_map_span_vec *spans);
DS4_MAYBE_UNUSED uint64_t model_map_span_vec_total_bytes(
        const ds4_model_map_span_vec *spans);
uint64_t model_map_span_vec_page_bytes(const ds4_model_map_span_vec *spans);
DS4_MAYBE_UNUSED bool weights_streaming_non_routed_bytes(
        const ds4_weights *w,
        uint64_t          *bytes_out);
DS4_MAYBE_UNUSED bool weights_model_map_token_spans(
        const ds4_weights *w,
        ds4_model_map_span_vec *spans);
DS4_MAYBE_UNUSED bool weights_model_map_output_spans(
        const ds4_weights *w,
        ds4_model_map_span_vec *spans);
void dspark_weights_bind_optional(
        ds4_dspark_weights        *dw,
        const ds4_model           *m,
        const ds4_dspark_summary  *summary);
void embed_token_f16(const ds4_model *m, const ds4_weights *w, int token, float *out);
void embed_token_any(const ds4_model *m, const ds4_weights *w, int token, float *out);
void rms_norm_weight(float *out, const float *x, const float *weight, uint64_t n, float eps);
void quantize_q8_0_activation(const float *x, int8_t *xq, float *scale, uint64_t n);
void matvec_q8_0_pair_prequant(
        float           * out0,
        float           * out1,
        const ds4_model * m,
        const ds4_tensor * w0,
        const ds4_tensor * w1,
        const int8_t    * xq,
        const float     * xscale);
void matvec_q8_0(float *out, const ds4_model *m, const ds4_tensor *w, const float *x);
void matvec_q8_0_f32_ref(
        float            *out,
        const ds4_model  *m,
        const ds4_tensor *w,
        const float      *x);
void matvec_any(float *out, const ds4_model *m, const ds4_tensor *w, const float *x);
const uint8_t *tensor_expert_bytes(
        const ds4_model  *m,
        const ds4_tensor *w,
        uint32_t          expert,
        uint64_t         *in_dim,
        uint64_t         *out_dim,
        uint64_t         *row_bytes);
void hc_pre_from_state_one(
        const ds4_model   * model,
        const ds4_tensor  * fn,
        const ds4_tensor  * scale_tensor,
        const ds4_tensor  * base_tensor,
        const float       * residual_hc,
        float             * out,
        float             * post,
        float             * comb);
void hc_from_plain_embedding(float *out_hc, const float *x, uint32_t n_embd, uint32_t n_hc);
void hc_post_one(
        float       * out_hc,
        const float * block_out,
        const float * residual_hc,
        const float * post,
        const float * comb,
        uint32_t      n_embd,
        uint32_t      n_hc);
void layer_attn_norm_one(
        float             * out,
        const ds4_model   * model,
        const ds4_layer_weights * layer,
        const float       * x);
void layer_q_projection_with_lora_one(
        const ds4_model   * model,
        const ds4_layer_weights * layer,
        const float       * norm,
        float             * q,
        float             * qr_norm);
void layer_kv_projection_normed_one(
        const ds4_model   * model,
        const ds4_layer_weights * layer,
        const float       * normed,
        float             * kv);
float layer_rope_freq_base(uint32_t il);
float layer_rope_freq_scale(uint32_t il);
void rope_tail_layer_inplace(
        float            * x,
        uint32_t           n_head,
        uint32_t           head_dim,
        uint32_t           n_rot,
        uint32_t           pos,
        uint32_t           il,
        bool               inverse);
float sigmoid_stable(float x);
void layer_attention_rows_one(
        float             * out_heads,
        const ds4_model   * model,
        const ds4_layer_weights * layer,
        const float       * q,
        const float       * kv_rows,
        uint32_t            n_kv);
void layer_attention_one(
        float             * out_heads,
        const ds4_model   * model,
        const ds4_layer_weights * layer,
        const float       * q,
        const float       * kv);
void layer_grouped_out_one(
        float             * out,
        const ds4_model   * model,
        const ds4_layer_weights * layer,
        const float       * heads);
float silu(float x);
float softplus_stable(float x);
void swiglu(float *out, const float *gate, const float *up, uint64_t n, float clamp);
void layer_shared_ffn_one(
        float             * out,
        const ds4_model   * model,
        const ds4_layer_weights * layer,
        const float       * x);
void layer_hash_selected_experts(
        int                    selected[DS4_MAX_EXPERT_USED],
        const ds4_model       *model,
        const ds4_layer_weights *layer,
        int                    token);
void layer_hash_router_weights_from_probs(
        float             weights_out[DS4_MAX_EXPERT_USED],
        const float       probs[DS4_MAX_EXPERT],
        const int          selected[DS4_MAX_EXPERT_USED]);
void layer_hash_router_weights_one(
        float             weights_out[DS4_MAX_EXPERT_USED],
        const ds4_model   * model,
        const ds4_layer_weights * layer,
        const float       * x,
        const int          selected[DS4_MAX_EXPERT_USED]);
void layer_topk_selected_experts(
        int                    selected[DS4_MAX_EXPERT_USED],
        float                  expert_weight[DS4_MAX_EXPERT_USED],
        const ds4_model       *model,
        const ds4_layer_weights *layer,
        const float           *x);
void layer_topk_selected_experts_from_probs(
        int                    selected[DS4_MAX_EXPERT_USED],
        float                  expert_weight[DS4_MAX_EXPERT_USED],
        const ds4_model       *model,
        const ds4_layer_weights *layer,
        const float           probs[DS4_MAX_EXPERT]);
void layer_routed_moe_one_prealloc(
        float             * out,
        const ds4_model   * model,
        const ds4_layer_weights * layer,
        const float       * x,
        uint32_t            il,
        int                 token,
        float               clamp,
        float              * mid_all,
        block_q8_K         * xq,
        block_q8_K         * midq,
        int8_t             * q8_xq,
        float              * q8_xscale,
        int8_t             * q8_midq,
        float              * q8_midscale);
uint32_t ds4_default_raw_cap(uint32_t ctx_size);
uint32_t ds4_prefill_cap_for_prompt(int prompt_len,
                                           uint32_t requested_chunk);
void kv_cache_init(ds4_kv_cache *cache, uint32_t ctx_size, uint32_t raw_cap);
void kv_cache_free(ds4_kv_cache *cache);
#ifndef DS4_NO_GPU
void forward_token_raw_swa_cpu(
        float             * logits,
        const ds4_model   * model,
        const ds4_weights * weights,
        ds4_kv_cache      * cache,
        int                 token,
        uint32_t            pos);
#endif
void layer_forward_self_one(
        float                   * out_hc,
        const ds4_model         * model,
        const ds4_layer_weights * layer,
        const float             * inp_hc,
        uint32_t                  il,
        uint32_t                  pos,
        int                       token);
void forward_first_token_cpu(
        float             * out_hc,
        const ds4_model   * model,
        const ds4_weights * weights,
        int                 token);
void output_logits_one(
        float             * logits,
        const ds4_model   * model,
        const ds4_weights * weights,
        const float       * inp_hc);
void layer_glm_first_token_attention_one(
        float                   * out,
        const ds4_model         * model,
        const ds4_layer_weights * layer,
        const float             * x);
void glm_k_b_project_f32_ref(
        float            * out,
        const ds4_model  * model,
        const ds4_tensor * w,
        const float      * kv_norm);
void layer_glm_attention_prefill_f32_ref(
        float                   * out,
        const ds4_model         * model,
        const ds4_layer_weights * layer,
        const float             * x,
        uint32_t                  n_tok,
        uint32_t                  pos0,
        uint32_t                  il);
void layer_glm_router_selected_experts(
        int                    selected[DS4_MAX_EXPERT_USED],
        float                  expert_weight[DS4_MAX_EXPERT_USED],
        const ds4_model       *model,
        const ds4_layer_weights *layer,
        const float           *x);
bool glm_graph_gate_pair_type_supported(uint32_t gate_type, uint32_t up_type);
bool glm_graph_down_type_supported(uint32_t down_type);
void glm_routed_moe_f32_mid_worker(void *vctx, uint64_t row0, uint64_t row1);
void glm_routed_moe_f32_down_worker(void *vctx, uint64_t row0, uint64_t row1);
void layer_glm_routed_moe_one_f32_ref(
        float                   *out,
        float                   *mid_all,
        const ds4_model         *model,
        const ds4_layer_weights *layer,
        const float             *x,
        const int               *selected,
        const float             *expert_weight);
void layer_glm_shared_ffn_one_f32_ref(
        float                   *out,
        const ds4_model         *model,
        const ds4_layer_weights *layer,
        const float             *x);
void layer_glm_first_token_one_f32_ref(
        float                   *out,
        const ds4_model         *model,
        const ds4_layer_weights *layer,
        const float             *x,
        uint32_t                  il);
void layer_glm_first_token_one(
        float                   * out,
        const ds4_model         * model,
        const ds4_layer_weights * layer,
        const float             * x,
        uint32_t                  il);
#ifndef DS4_NO_GPU
float max_abs_diff(const float *a, const float *b, uint64_t n);
float rms_abs_diff(const float *a, const float *b, uint64_t n);
uint64_t argmax_f32(const float *x, uint64_t n);
#endif
void print_vec_stats(const char *name, const float *x, uint64_t n);
#ifndef DS4_NO_GPU
bool metal_graph_set_active_tier_decode(ds4_gpu_graph *g, int tier);
bool metal_graph_set_active_tier_batch(ds4_gpu_graph *g, int tier, uint32_t chunk_tokens);
bool metal_graph_set_active_tier_no_copy(ds4_gpu_graph *g, int tier);
void metal_graph_free_prefill_workspace(ds4_gpu_graph *g);
void metal_graph_free(ds4_gpu_graph *g);
bool metal_graph_load_directional_steering(
        ds4_gpu_graph *g,
        const char      *path,
        float            attn_scale,
        float            ffn_scale);
bool metal_graph_directional_steering_attn_enabled(const ds4_gpu_graph *g);
bool metal_graph_directional_steering_ffn_enabled(const ds4_gpu_graph *g);
ds4_gpu_tensor *metal_graph_alloc_kv_cache_tensor_on(
        bool managed,
        int tier,
        uint64_t bytes);
const metal_graph_debug_config *metal_graph_debug_get_config(void);
const char *metal_graph_debug_prefix_for(const char *name, uint32_t il, uint32_t pos);
bool metal_graph_debug_wants(const char *name, uint32_t il, uint32_t pos);
bool metal_graph_debug_hash_mode(void);
bool metal_graph_debug_any(void);
void metal_graph_debug_hash_line(const char *prefix, const char *name, const float *values,
                                 uint64_t n_f32, uint32_t rows, uint32_t il, uint32_t pos);
void metal_graph_debug_dump_tensor(
        const char       *name,
        ds4_gpu_tensor *t,
        uint64_t          n_f32,
        uint32_t          il,
        uint32_t          pos);
void metal_graph_debug_dump_f16_tensor(
        const char       *name,
        ds4_gpu_tensor *t,
        uint64_t          n_f16,
        uint32_t          il,
        uint32_t          pos);
void metal_graph_debug_dump_i32_tensor(
        const char       *name,
        ds4_gpu_tensor *t,
        uint64_t          n_i32,
        uint32_t          il,
        uint32_t          pos);
bool metal_graph_needs_ffn_out(const ds4_gpu_graph *g, uint32_t il, uint32_t pos);
bool metal_graph_ensure_batch_ffn_out_on(ds4_gpu_graph *g, int t);
bool metal_graph_cuda_tp_moe_requested(void);
bool metal_graph_cuda_tp_output_requested(void);
bool metal_graph_cuda_greedy_vec4_requested(void);
bool metal_graph_cuda_splitkv_spec_requested(void);
bool metal_graph_cuda_splitkv_spec_toponly_row0_requested(void);
bool metal_graph_cuda_splitkv_spec_batch_verify_requested(void);
float metal_graph_cuda_greedy_vec4_margin_threshold(void);
bool metal_graph_cuda_greedy_vec4_fallback_requested(void);
float metal_graph_cuda_greedy_splitkv_margin_threshold(void);
bool metal_graph_cuda_greedy_splitkv_fallback_requested(void);
bool metal_graph_cuda_greedy_splitkv_top2_requested(void);
bool metal_graph_cuda_greedy_splitkv_trust_replay_requested(void);
bool metal_graph_cuda_greedy_splitkv_pair_replay_requested(void);
uint32_t metal_graph_cuda_greedy_splitkv_max_segment(void);
uint32_t metal_graph_cuda_greedy_vec4_max_segment(void);
bool metal_graph_cuda_tp_prefill_ffn_requested(void);
int metal_graph_cuda_tp_partner_tier(int tier);
bool metal_graph_alloc_raw_cap(
        ds4_gpu_graph *g,
        const ds4_weights     *weights,
        const ds4_layer_weights *layer,
        uint32_t                raw_cap,
        uint32_t                ctx_size,
        uint32_t                prefill_cap,
        bool                    enable_mtp,
        const int              *placement,
        bool                    cuda_tensor_parallel,
        const ds4_gpu_graph    *shared_prefill_workspace);
bool metal_graph_stream_decode_static_map_enabled(void);
bool metal_graph_stream_decode_static_map_state_cache_enabled(void);
#ifdef DS4_ROCM_BUILD
bool rocm_graph_stream_layer_expert_bytes(
        const ds4_layer_weights  *layer,
        uint64_t                 *gate_expert_bytes,
        uint64_t                 *down_expert_bytes);
bool rocm_graph_stream_layer_expert_load_sync(
        const ds4_model          *model,
        const ds4_layer_weights  *layer,
        uint32_t                  il,
        uint64_t                  gate_expert_bytes,
        uint64_t                  down_expert_bytes);
bool rocm_graph_stream_layer_expert_load_join(
        rocm_graph_stream_layer_expert_load *job);
bool rocm_graph_stream_layer_expert_load_start(
        rocm_graph_stream_layer_expert_load *job,
        const ds4_model                     *model,
        const ds4_layer_weights             *layer,
        uint32_t                             il,
        uint64_t                             gate_expert_bytes,
        uint64_t                             down_expert_bytes);
#endif
bool metal_graph_stream_prefill_layer_pagein_overlap_enabled(void);
uint32_t metal_graph_stream_prefill_layer_prepare_ahead(void);
bool metal_graph_stream_prepare_start_if_needed(
        const ds4_gpu_graph          *g,
        const ds4_model              *model,
        const ds4_weights            *weights,
        uint32_t                      layer,
        uint32_t                      n_tokens,
        bool                          madvise_only,
        bool                          pread_only,
        bool                          readahead_only,
        bool                          decode_only,
        metal_graph_stream_prepare_slot *slots,
        uint32_t                      n_slots);
bool metal_graph_stream_prepare_join_layer(
        const ds4_gpu_graph          *g,
        const ds4_model              *model,
        const ds4_weights            *weights,
        uint32_t                      layer,
        uint32_t                      n_tokens,
        bool                          madvise_only,
        bool                          pread_only,
        bool                          readahead_only,
        bool                          decode_only,
        metal_graph_stream_prepare_slot *slots,
        uint32_t                      n_slots);
bool metal_graph_stream_prepare_join_all(
        metal_graph_stream_prepare_slot *slots,
        uint32_t                         n_slots);
void metal_graph_stream_readahead_output(
        const ds4_model   *model,
        const ds4_weights *weights);
bool metal_graph_stream_map_token(
        const ds4_model   *model,
        const ds4_weights *weights);
bool metal_graph_stream_map_decode_static_all(
        const ds4_model   *model,
        const ds4_weights *weights);
bool metal_graph_stream_map_layer(
        const ds4_model   *model,
        const ds4_weights *weights,
        uint32_t           il);
bool metal_graph_stream_map_layer_decode(
        const ds4_model   *model,
        const ds4_weights *weights,
        uint32_t           il);
bool metal_graph_stream_map_output(
        const ds4_model   *model,
        const ds4_weights *weights);
uint32_t metal_graph_raw_span_for_batch(
        const ds4_gpu_graph *g,
        uint32_t               pos0,
        uint32_t               n_tokens);
uint32_t metal_graph_raw_start_for_span(
        const ds4_gpu_graph *g,
        uint32_t               last_pos,
        uint32_t               n_raw);
bool metal_graph_cuda_splitkv_score_may_engage(
        const ds4_gpu_graph *g,
        uint32_t               pos);
bool metal_graph_cuda_greedy_splitkv_may_engage(
        const ds4_gpu_graph *g,
        uint32_t               pos);
bool metal_graph_capture_prefix_lazy(
        ds4_gpu_graph *g,
        uint32_t       il,
        uint32_t       slot,
        uint32_t       start);
uint32_t metal_graph_decode_indexer_sparse_threshold(const ds4_gpu_graph *g);
bool metal_graph_use_reference_hc_decode(void);
bool metal_graph_use_reference_kv_decode(void);
bool metal_graph_use_reference_qkv_norm(void);
bool metal_graph_use_reference_hc_norm_decode(void);
bool metal_graph_use_reference_shared_down_hc(void);
bool metal_graph_use_reference_attn_out_hc(void);
bool metal_graph_decode_hc_pre(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *split,
        const ds4_gpu_tensor *mix,
        const ds4_gpu_tensor *residual_hc,
        const ds4_model        *model,
        uint64_t                scale_offset,
        uint64_t                base_offset);
uint32_t metal_graph_attn_comp_cache_is_f16(void);
bool metal_graph_cuda_tp_attn_cache_sync_all(ds4_gpu_graph *g);
bool metal_graph_use_pro_q4_cpu_router(void);
bool metal_graph_use_q4_selected_shared_overlap(
        const ds4_gpu_graph *g);
bool metal_graph_q4_non_streaming_opt_in_enabled(void);
uint32_t metal_graph_streaming_builtin_hotness(uint32_t remaining,
                                                     uint32_t total);
DS4_MAYBE_UNUSED bool metal_graph_selected_async_load_start_tensor(
        metal_graph_selected_async_load *job,
        ds4_gpu_tensor                  *router_selected,
        const ds4_model                 *model,
        const ds4_layer_weights         *layer,
        uint32_t                         il,
        uint64_t                         event_value,
        uint64_t                         gate_expert_bytes,
        uint64_t                         down_expert_bytes);
bool metal_graph_selected_async_load_finish(
        metal_graph_selected_async_load *job);
#ifdef DS4_ROCM_BUILD
bool rocm_graph_batch_selected_async_load_start(
        rocm_graph_batch_selected_async_load *job,
        const ds4_gpu_tensor                 *selected,
        const ds4_model                      *model,
        const ds4_layer_weights              *layer,
        uint32_t                              il,
        uint32_t                              n_tokens,
        uint64_t                              event_value,
        uint64_t                              gate_expert_bytes,
        uint64_t                              down_expert_bytes);
bool rocm_graph_batch_selected_async_load_finish(
        rocm_graph_batch_selected_async_load *job);
#endif
bool metal_graph_borrow_tensor_view(
        ds4_gpu_tensor       *view,
        const ds4_gpu_tensor *base,
        uint64_t              offset,
        uint64_t              bytes);
bool metal_graph_flush_hc_expand(ds4_gpu_graph *g);
bool ds4_tp_slot_copy(ds4_gpu_tensor *dst, const ds4_gpu_tensor *src, uint64_t bytes);
bool metal_graph_encode_decode_layer_phase(
        ds4_gpu_graph  *g,
        const ds4_model        *model,
        const ds4_layer_weights *layer,
        uint32_t                il,
        uint32_t                pos,
        ds4_gpu_tensor       *raw_cache,
        uint32_t                raw_cap,
        uint32_t                raw_row,
        uint32_t                n_raw,
        int                     token,
        metal_decode_layer_phase phase);
bool metal_graph_encode_decode_layer(
        ds4_gpu_graph  *g,
        const ds4_model        *model,
        const ds4_layer_weights *layer,
        uint32_t                il,
        uint32_t                pos,
        ds4_gpu_tensor       *raw_cache,
        uint32_t                raw_cap,
        uint32_t                raw_row,
        uint32_t                n_raw,
        int                     token);
bool metal_graph_encode_output_head(
        ds4_gpu_graph *g,
        const ds4_model       *model,
        const ds4_weights     *weights,
        uint64_t               vocab_dim);
bool metal_graph_matmul_plain_tensor(
        ds4_gpu_tensor       *out,
        const ds4_model        *model,
        const ds4_tensor       *w,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok);
bool metal_graph_matmul_dense_quant_kslice(
        ds4_gpu_tensor       *out,
        const ds4_model        *model,
        const ds4_tensor       *w,
        uint64_t                full_in_dim,
        uint64_t                k_off,
        uint64_t                k_cnt,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                x_elem_off);
int metal_graph_first_token_full_test(
        const ds4_model   *model,
        const ds4_weights *weights,
        const token_vec   *prompt,
        bool               quality);
bool metal_graph_dspark_cache_window_valid(
        const ds4_gpu_graph *g,
        uint32_t             token_start,
        uint32_t             raw_start,
        uint32_t             len);
bool metal_graph_dspark_cache_current_window_valid(
        const ds4_gpu_graph *g);
bool metal_graph_dspark_cache_set_window(ds4_gpu_graph *g,
                                                uint32_t       token_start,
                                                uint32_t       len);
void metal_graph_dspark_capture_begin(ds4_gpu_graph *g);
void metal_graph_dspark_capture_begin_prefill(ds4_gpu_graph *g);
bool metal_graph_dspark_capture_decode_layer(
        ds4_gpu_graph *g,
        uint32_t       il);
bool metal_graph_dspark_capture_prefill_layer(
        ds4_gpu_graph *g,
        uint32_t       il,
        uint32_t       start,
        uint32_t       n_tokens);
bool metal_graph_encode_token_raw_swa(
        ds4_gpu_graph *g,
        const ds4_model       *model,
        const ds4_weights     *weights,
        int                    token,
        uint32_t               pos,
        bool                   need_logits,
        bool                   allow_split_flush);
bool metal_graph_upload_prompt_tokens(
        ds4_gpu_tensor *out_tokens,
        const token_vec  *prompt,
        uint32_t          pos0,
        uint32_t          n_tokens);
bool metal_graph_upload_prompt_embeddings_hc(
        ds4_gpu_tensor   *out_hc,
        ds4_gpu_tensor   *tokens,
        const ds4_model    *model,
        const ds4_weights  *weights,
        const token_vec    *prompt,
        uint32_t            pos0,
        uint32_t            n_tokens);
bool metal_graph_warmup_prefill_kernels(
        ds4_gpu_graph   *g,
        const ds4_model   *model,
        const ds4_weights *weights,
        uint32_t           n_tokens);
bool metal_graph_layer_stage_profile_enabled(uint32_t il);
bool metal_graph_decode_stage_profile_enabled(uint32_t il);
bool metal_graph_layer_stage_profile_start(uint32_t il);
bool metal_graph_layer_stage_profile_boundary(
        const char *part,
        const char *stage,
        uint32_t    il,
        uint32_t    pos0,
        uint32_t    n_tokens,
        double     *stage_t0);
bool metal_graph_encode_layer_attention_batch(
        ds4_gpu_graph  *g,
        const ds4_model        *model,
        const ds4_layer_weights *layer,
        uint32_t                il,
        uint32_t                pos0,
        uint32_t                n_tokens,
        uint64_t               *tp_row_seq_out);
bool metal_graph_encode_layer_ffn_batch(
        ds4_gpu_graph  *g,
        const ds4_model        *model,
        const ds4_layer_weights *layer,
        uint32_t                il,
        uint32_t                pos0,
        uint32_t                n_tokens,
        ds4_decode_item         *decode_items,
        int                     decode_count,
        uint64_t               *tp_reduce_seq_out);
bool metal_graph_encode_layer_batch(
        ds4_gpu_graph  *g,
        const ds4_model        *model,
        const ds4_layer_weights *layer,
        uint32_t                il,
        uint32_t                pos0,
        uint32_t                n_tokens);
bool metal_graph_eval_token_raw_swa(
        ds4_gpu_graph *g,
        const ds4_model       *model,
        const ds4_weights     *weights,
        int                    token,
        uint32_t               pos,
        float                 *logits);
bool metal_graph_seed_streaming_expert_cache_from_hotlist(
        ds4_gpu_graph     *g,
        const ds4_model   *model,
        const ds4_weights *weights);
bool metal_graph_eval_token_raw_swa_top(
        ds4_gpu_graph *g,
        const ds4_model       *model,
        const ds4_weights     *weights,
        int                    token,
        uint32_t               pos,
        int                   *top_id,
        float                 *logits,
        bool                   allow_split_top1,
        metal_graph_top2_result *top2,
        bool                   force_fast_attention);
extern double g_hg_last, g_hg_sum[DS4_HG_N][DS4_HG_N];
extern uint64_t g_hg_cnt[DS4_HG_N][DS4_HG_N];
extern const char *g_hg_names[DS4_HG_N];
void ds4_hg_mark(int i);
bool metal_graph_eval_mtp_draft_from_hc(
        ds4_gpu_graph       *g,
        const ds4_model       *base_model,
        const ds4_weights     *base_weights,
        const ds4_model       *mtp_model,
        const ds4_mtp_weights *mtp,
        ds4_gpu_tensor      *prev_hc,
        ds4_gpu_tensor      *out_hc,
        int                    token,
        uint32_t               pos,
        float                 *logits,
        int                   *top_id);
bool metal_graph_eval_mtp_draft(
        ds4_gpu_graph       *g,
        const ds4_model       *base_model,
        const ds4_weights     *base_weights,
        const ds4_model       *mtp_model,
        const ds4_mtp_weights *mtp,
        int                    token,
        uint32_t               pos,
        float                 *logits,
        int                   *top_id);
bool imatrix_collect_tensor_batch(
        ds4_imatrix_collector *c,
        ds4_gpu_tensor        *ffn_norm,
        ds4_gpu_tensor        *routed_mid,
        ds4_gpu_tensor        *router_selected,
        bool                   routed_mid_is_f16,
        uint32_t               il,
        uint32_t               n_tokens);
bool metal_graph_reset_prefill_state(ds4_gpu_graph *g);
bool metal_graph_prefill_layer_major(
        ds4_gpu_graph *g,
        const ds4_model       *model,
        const ds4_weights     *weights,
        const token_vec       *prompt,
        uint32_t               start,
        uint32_t               n_tokens,
        float                 *logits,
        bool                   show_progress,
        ds4_imatrix_collector *imatrix,
        ds4_session_progress_fn display_progress,
        void                  *display_progress_ud);
bool metal_graph_prefill_raw_swa(
        ds4_gpu_graph *g,
        const ds4_model       *model,
        const ds4_weights     *weights,
        const token_vec       *prompt,
        int                    n_tokens,
        float                 *logits,
        bool                   show_progress,
        ds4_session_progress_fn display_progress,
        void                  *display_progress_ud,
        ds4_session_cancel_fn  cancel,
        void                  *cancel_ud,
        bool                  *cancelled);
bool metal_graph_prefill_chunked_range(
        ds4_gpu_graph *g,
        const ds4_model       *model,
        const ds4_weights     *weights,
        const token_vec       *prompt,
        uint32_t               start,
        uint32_t               n_tokens,
        float                 *logits,
        bool                   show_progress,
        ds4_session_progress_fn progress,
        void                  *progress_ud,
        ds4_session_progress_fn display_progress,
        void                  *display_progress_ud,
        ds4_imatrix_collector *imatrix,
        ds4_session_cancel_fn  cancel,
        void                  *cancel_ud,
        bool                  *cancelled);
bool metal_graph_prefill_chunked(
        ds4_gpu_graph *g,
        const ds4_model       *model,
        const ds4_weights     *weights,
        const token_vec       *prompt,
        int                    n_tokens,
        float                 *logits,
        bool                   show_progress,
        ds4_session_progress_fn progress,
        void                  *progress_ud,
        ds4_session_progress_fn display_progress,
        void                  *display_progress_ud,
        ds4_session_cancel_fn  cancel,
        void                  *cancel_ud,
        bool                  *cancelled);
bool metal_graph_verify_suffix_tops(
        ds4_gpu_graph *g,
        const ds4_model       *model,
        const ds4_weights     *weights,
        const token_vec       *prompt,
        uint32_t               start,
        uint32_t               n_tokens,
        bool                   capture_prefix1,
        bool                   capture_dspark_hidden,
        int                   *row_tops,
        float                 *row_logits,
        ds4_verify_suffix_timing *timing);
bool metal_graph_read_spec_logits_row(ds4_gpu_graph *g, uint32_t row, float *logits);
bool metal_graph_verify_decode2_exact(
        ds4_gpu_graph *g,
        const ds4_model       *model,
        const ds4_weights     *weights,
        int                    token0,
        int                    token1,
        uint32_t               start,
        int                   *top0,
        int                   *top1,
        float                 *logits0,
        float                 *logits1);
bool metal_graph_verify_rows_steps(
        ds4_gpu_graph     *g,
        const ds4_model   *model,
        const ds4_weights *weights,
        const int         *tokens,
        uint32_t           n,
        uint32_t           start,
        bool               logits);
#if defined(__APPLE__)
bool metal_graph_verify_rows_phased(
        ds4_gpu_graph     *g,
        const ds4_model   *model,
        const ds4_weights *weights,
        const int         *tokens,
        uint32_t           n,
        uint32_t           start,
        uint32_t           layer_start,
        uint32_t           layer_end,
        const float       *input_hc,
        float             *output_hc,
        bool               head);
#endif
#if defined(__APPLE__)
#else
bool metal_graph_verify_rows_phased(
        ds4_gpu_graph     *g,
        const ds4_model   *model,
        const ds4_weights *weights,
        const int         *tokens,
        uint32_t           n,
        uint32_t           start,
        uint32_t           layer_start,
        uint32_t           layer_end,
        const float       *input_hc,
        float             *output_hc,
        bool               head);
#endif
#if defined(__APPLE__)
bool metal_graph_verify_rows_tp_ready(ds4_gpu_graph *g, uint32_t n);
bool metal_graph_verify_rows_tp(
        ds4_gpu_graph     *g,
        const ds4_model   *model,
        const ds4_weights *weights,
        const int         *tokens,
        uint32_t           n,
        uint32_t           start,
        bool               logits);
#endif
#if defined(__APPLE__)
#else
bool metal_graph_verify_rows_tp_ready(ds4_gpu_graph *g, uint32_t n);
bool metal_graph_verify_rows_tp(
        ds4_gpu_graph *g, const ds4_model *model, const ds4_weights *weights,
        const int *tokens, uint32_t n, uint32_t start, bool logits);
#endif
uint32_t metal_graph_raw_cap_for_context(int ctx_size, uint32_t prefill_cap);
uint32_t metal_graph_prefill_cap_for_prompt(int prompt_len,
                                                   uint32_t prefill_chunk);
uint32_t metal_graph_resume_prefill_min_tokens(void);
int metal_graph_prompt_logits_test(
        const ds4_model   *model,
        const ds4_weights *weights,
        const token_vec   *prompt,
        int                ctx_size);
void ds4_hg_print(void);
uint64_t glm_graph_compact_cache_elem_bytes(void);
uint32_t glm_graph_compact_cache_is_f16(void);
uint32_t glm_graph_normal_layer_count(void);
void glm_debug_dump_prefill_logits(const float *logits);
uint32_t glm_graph_compact_cache_initial_cap(
        uint32_t ctx_size,
        uint32_t full_attention_cap);
ds4_context_memory glm_graph_context_memory_estimate_for_compact_cap_slice(
        uint32_t ctx,
        uint32_t work_ctx,
        uint32_t compact_cap,
        bool     ssd_streaming,
        uint32_t layer_start,
        uint32_t layer_end);
ds4_context_memory glm_graph_context_memory_estimate_for_compact_cap(
        uint32_t ctx,
        uint32_t work_ctx,
        uint32_t compact_cap,
        bool     ssd_streaming);
ds4_context_memory v4_family_graph_context(uint32_t ctx, uint32_t prefill_chunk,
                                                  bool ssd_streaming);
ds4_context_memory ds4_context_memory_estimate_with_prefill(
        ds4_backend backend,
        int         ctx_size,
        uint32_t    prefill_chunk);
#endif
void token_vec_push(token_vec *tv, int token);
void token_vec_push_off(token_vec *tv, int token, uint64_t start, uint64_t end);
bool table_get(const str_i32_table *t, const char *ptr, uint64_t len, int *value);
int utf8_len_from_first_byte(uint8_t c);
int bpe_rank(const ds4_vocab *vocab, const owned_str *a, const owned_str *b);
void token_vec_free(token_vec *tv);
void ds4_tokens_push(ds4_tokens *tv, int token);
void ds4_tokens_free(ds4_tokens *tv);
void ds4_tokens_copy(ds4_tokens *dst, const ds4_tokens *src);
bool ds4_tokens_starts_with(const ds4_tokens *tokens, const ds4_tokens *prefix);
#ifdef DS4_HAS_DEEPSEEK41_GPU
void ds41_graph_free(ds41_gpu_graph *g);
uint64_t ds41_graph_bytes(uint32_t ctx);
void ds41_graph_reset(ds41_gpu_graph *g);
DS4_MAYBE_UNUSED bool ds41_graph_alloc(ds41_gpu_graph *g, const ds4_model *m,
                                              const ds4_weights *w, const char *path,
                                              uint32_t ctx, bool streaming,
                                              uint32_t layer_start, uint32_t layer_end);
DS4_MAYBE_UNUSED bool ds41_graph_step(ds41_gpu_graph *g, const ds4_model *m,
                                             const ds4_weights *w, int token, float *logits);
#endif
bool dflash_weights_match_target(const ds4_dflash_weights *dw,
                                        const struct ds4_engine *e,
                                        const ds4_engine_options *opt,
                                        char *err, size_t errlen);
bool dflash_target_matches(const struct ds4_engine *e, uint32_t trunk, uint32_t target_embd, uint32_t vocab,
                           uint32_t layer_count, const uint32_t *layers, uint32_t n_layers,
                           char *err, size_t errlen);
const ds4_tensor *dflash_bind(const ds4_model *m, const char *name, uint32_t type_a, uint32_t type_b,
                              uint64_t d0, uint64_t d1, uint64_t d2, char *err, size_t errlen);
bool glm_engine_shares_prefill_workspace(const ds4_engine *e);
void glm_engine_session_context(const ds4_engine *e, ds4_context_memory *mem);
DS4_MAYBE_UNUSED uint64_t ds4_engine_glm_graph_budget(
        const ds4_engine *e, const ds4_context_memory *mem);
uint64_t ds4_engine_streaming_transient_guard_bytes(
        const ds4_engine *e);
void bpe_emit_piece(const ds4_vocab *vocab, ds4_str raw_piece, uint64_t piece_abs, token_vec *out);
uint64_t next_utf8_char(const char *s, uint64_t len, uint64_t pos);
bool ascii_alpha(uint8_t c);
bool ascii_digit(uint8_t c);
bool ascii_space(uint8_t c);
bool ascii_newline(uint8_t c);
bool joyai_ascii_punct_symbol(uint8_t c);
uint32_t utf8_peek_one(const char *s, uint64_t len, uint64_t pos, uint64_t *next);
bool joyai_letter_like_at(const char *s, uint64_t len, uint64_t pos);
uint64_t joyai_consume_letters(const char *s, uint64_t len, uint64_t pos);
bool joyai_cjk_at(const char *s, uint64_t len, uint64_t pos);
bool glm4_unicode_whitespace(uint32_t cp);
bool glm4_unicode_number(uint32_t cp);
uint32_t ascii_tolower_cp(uint32_t cp);
bool qwen4_urange_has(const ds4_qwen4_urange *r, size_t n, uint32_t cp);
qwen4_char_info qwen4_char_at(const char *s, uint64_t len, uint64_t pos);
void bpe_tokenize_text_qwen35(const ds4_vocab *vocab, const char *text,
                                       uint64_t base, token_vec *out);
void bpe_tokenize_text_deepseek4(const ds4_vocab *vocab, const char *text, uint64_t base, token_vec *out);
void bpe_tokenize_text_joyai(const ds4_vocab *vocab, const char *text, uint64_t base, token_vec *out);
void ds4_family_tokenize(const ds4_family_ops *family, const ds4_vocab *vocab, const char *text,
                         uint64_t base, token_vec *out);
const char *ds4_family_tokenizer_split(const ds4_family_ops *family);
void bpe_tokenize_text(const ds4_vocab *vocab, const char *text, token_vec *out);
int vocab_lookup(const ds4_vocab *vocab, const char *text);
int vocab_lookup_optional(const ds4_vocab *vocab, const char *text);
void vocab_index_extra_specials(ds4_vocab *vocab);
bool vocab_pre_tokenizer(ds4_vocab *vocab, const ds4_model *model);
void vocab_deepseek4_markers(ds4_vocab *vocab, const ds4_model *model);
void vocab_load(ds4_vocab *vocab, const ds4_model *model);
void chat_push_bos_sequence(const ds4_vocab *vocab, token_vec *out);
void deepseek4_chat_think_prefix(const ds4_vocab *vocab,
                                        ds4_think_mode   think_mode,
                                        token_vec       *out);
void chat_push_think_prefix(const ds4_vocab *vocab,
                                   ds4_think_mode   think_mode,
                                   token_vec       *out);
extern const char *DS4_QWEN4_REASONING_XHIGH;
extern const char *DS4_QWEN4_REASONING_LOW;
void deepseek4_encode_chat_prompt(
        const ds4_vocab *vocab,
        const char      *system,
        const char      *prompt,
        ds4_think_mode   think_mode,
        token_vec       *out);
void tokenize_rendered_chat_vocab(const ds4_vocab *vocab, const char *text,
                                         token_vec *out);
void ds41_chat_system_marker(const ds4_vocab *vocab, ds4_tokens *tokens);
void bpe_tokenize_tool_result_text(ds4_vocab *vocab, const char *content, token_vec *out);
void bpe_tokenize_tool_response_text(ds4_vocab *vocab, const char *content, token_vec *out);
void bpe_tokenize_marker_escaped(const ds4_vocab *vocab, const char *text,
                                 const ds4_marker_list *markers, const char *end, token_vec *out);
void deepseek4_chat_append_message(ds4_vocab *vocab, token_vec *tokens, const char *role,
                                          const char *content);
void deepseek4_chat_assistant_prefix(const ds4_vocab *vocab, ds4_think_mode think_mode,
                                            token_vec *tokens);
char *ds4_token_text(ds4_engine *e, int token, size_t *len);
bool vocab_token_is_generation_stop(const ds4_vocab *vocab, int token);
bool ds4_token_is_stop_for_think_mode(
        ds4_engine      *e,
        int              token,
        ds4_think_mode   mode);
int sample_argmax(const float *logits, uint32_t n_vocab);
bool sample_build_probabilities(
        const float *logits,
        uint32_t     n_vocab,
        float        temperature,
        int          top_k,
        float        top_p,
        float        min_p,
        float       *probs);
uint32_t qwen4_accept_prefix(uint32_t verify_rows, uint32_t match_mask);
int context_copy_proposal(const int *history, int history_len,
                                 int first_token, int min_match,
                                 int *drafts, int draft_cap);
void print_top_logits(
        FILE          * fp,
        const char    * label,
        const ds4_vocab * vocab,
        const float   * logits,
        uint32_t        n_vocab,
        int             k);
#ifndef DS4_NO_GPU
bool ds4_tp_rows_take_flag_gate(uint32_t n_tokens);
uint32_t ds4_tp_batch_rows_descriptor(ds4_decode_item *items, int count, const ds4_engine *e);
bool vision_synthetic_token_is_covered(
        const int *tokens,
        uint32_t token_index,
        const ds4_vision_span *images,
        size_t image_count,
        uint32_t pos0);
#endif
#if !defined(DS4_NO_GPU) || defined(DS4_TEST_HOOKS)
double glm_graph_bytes_to_gib(uint64_t bytes);
#if defined(DS4_ROCM_BUILD) && !defined(DS4_NO_GPU)
extern uint64_t g_glm_rocm_guard_available_baseline;
#endif
bool glm_graph_memory_guard_disabled(void);
double glm_graph_memory_guard_default_reserve_gib(
        uint64_t budget_base,
        uint64_t model_bytes,
        bool     glm53);
uint64_t glm_graph_memory_guard_budget_bytes(
        uint64_t budget_base,
        uint64_t wired_limit,
        double   fraction,
        double   reserve_gib);
#endif
uint64_t glm_graph_host_memory_bytes(void);
#ifndef DS4_NO_GPU
bool glm_graph_reset_kda_state(ds4_glm_gpu_graph *g);
uint64_t glm_graph_saturating_add_u64(uint64_t a, uint64_t b);
double glm_graph_env_double(
        const char *name,
        double      fallback,
        double      min_value,
        double      max_value);
uint64_t glm_graph_streaming_active_model_bytes(
        const ds4_weights *weights);
extern uint64_t g_tp_shard_model_bytes;
uint64_t glm_graph_wired_limit_bytes(void);
bool glm_graph_memory_guard_budget(
        uint64_t  model_bytes,
        bool      load_slice,
        bool      ssd_streaming,
        uint64_t *budget_base_out,
        uint64_t *budget_out,
        double   *fraction_out,
        double   *reserve_gib_out);
uint64_t glm_graph_model_bytes_for_guard(
        const ds4_model   *model,
        const ds4_weights *weights,
        bool               ssd_streaming,
        bool               load_slice,
        uint32_t           layer_start,
        uint32_t           layer_end,
        bool               include_token,
        bool               include_output);
uint32_t glm_graph_full_attention_cap(uint32_t ctx_size,
                                             bool     ssd_streaming);
bool glm_graph_context_request(int ctx_size, uint32_t *ctx_out);
void glm_graph_free_prefill_workspace(ds4_glm_gpu_graph *g);
bool ds4_engine_session_workspace_allowed(const ds4_engine *e);
void ds4_engine_session_workspace_free(ds4_engine *e);
void *ds4_engine_session_workspace_lend(ds4_engine *e, bool fits, const char *family, const char *held);
void ds4_engine_session_workspace_leave(ds4_engine *e);
void glm_graph_free(ds4_glm_gpu_graph *g);
bool glm_graph_alloc(
        ds4_glm_gpu_graph *g,
        const ds4_model   *model,
        const ds4_weights *weights,
        int                ctx_size,
        bool               ssd_streaming,
        bool               ssd_streaming_cold);
extern const int32_t *g_glm_tp_debug_ids DS4_MAYBE_UNUSED;
bool glm_graph_tp_batch_ffn_combine(
        ds4_glm_gpu_graph *g,
        uint32_t           il,
        ds4_gpu_tensor    *ffn_out,
        uint32_t           n_tokens);
bool glm_mtp_fused_enabled(void);
bool glm_graph_forward_indexed_tokens(
        ds4_glm_gpu_graph *g,
        const ds4_model   *model,
        const ds4_weights *weights,
        const int         *tokens,
        const float       *input_hc,
        const ds4_vision_span *images,
        size_t             image_count,
        uint32_t           pos0,
        uint32_t           n_tokens,
        float             *output_hc,
        float             *logits_out,
        ds4_session_progress_fn display_progress,
        void              *display_progress_ud,
        uint32_t           display_absolute_base,
        uint32_t           work_done_base,
        uint32_t           work_total);
bool glm_graph_begin_commands_if_needed(void);
bool glm_graph_forward_token(
        ds4_glm_gpu_graph *g,
        const ds4_model   *model,
        const ds4_weights *weights,
        int                token,
        const float       *input_hc,
        uint32_t           pos,
        float             *output_hc,
        float             *logits_out,
        bool               defer_completion);
#endif
#ifdef DS4_HAS_QWEN4_GPU
void qwen4_graph_free(ds4_qwen4_gpu_graph *g);
void qwen4_state_pool_free(ds4_engine *e);
#ifdef DS4_HAS_QWEN4_METAL
bool qwen4_graph_layer_rows(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_weights *w,
                                   uint32_t il, uint32_t pos0,
                                   const uint32_t *row0, const uint32_t *rows, uint64_t *part_seq);
#endif
#ifdef DS4_HAS_QWEN4_METAL
#else
bool qwen4_graph_layer_rows(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_weights *w,
                                   uint32_t il, uint32_t pos0,
                                   const uint32_t *row0, const uint32_t *rows, uint64_t *part_seq);
#endif
bool qwen4_graph_read_saved_logit_row(ds4_qwen4_gpu_graph *g,
                                             uint32_t row, float *logits_out);
bool qwen4_graph_read_saved_topk(ds4_qwen4_gpu_graph *g,
                                        uint32_t row,
                                        uint32_t k,
                                        int32_t *ids,
                                        float *values);
uint32_t qwen4_graph_prefill_snap_best(ds4_session *s, uint32_t max_pos);
bool qwen4_graph_prefill_snap_restore(ds4_session *s, qwen4_prefill_snap_entry *e);
qwen4_prefill_snap_entry *qwen4_graph_prefill_snap_entry_at(
        ds4_qwen4_gpu_graph *g, uint32_t pos);
#endif
#ifdef DS4_NO_GPU
ds4_context_memory ds4_context_memory_estimate_with_prefill(
        ds4_backend backend,
        int         ctx_size,
        uint32_t    prefill_chunk);
#endif
uint32_t engine_placement_session_count(const ds4_engine *e);
size_t engine_size_mul_sat(size_t bytes, uint32_t count);
size_t engine_glm_per_layer_kv_bytes_planner(uint32_t il,
                                                    int      ctx_size);
const char *ds4_backend_name(ds4_backend backend);
bool ds4_think_mode_enabled(ds4_think_mode mode);
int ds4_think_mode_level(ds4_think_mode mode);
bool ds4_session_materialize_logits(ds4_session *s);
void ds4_session_discard_deferred_logits(ds4_session *s);
bool ds4_session_tp_vocab_exchange(ds4_session *s, char *err, size_t errlen);
#ifndef DS4_NO_GPU
void ds4_dspark_stats_note_len(
        uint64_t hist[DS4_DSPARK_MAX_BLOCK_SIZE + 1u],
        uint32_t len);
bool ds4_session_dspark_rocm_gfx1151_reference_alignment(
        const ds4_session *s);
bool ds4_session_dspark_metal_tp_steps(const ds4_session *s);
bool ds4_session_dspark_metal_tp_rows(const ds4_session *s);
bool ds4_session_dspark_steered_wide_tp(const ds4_session *s);
bool ds4_session_dspark_exact_verifier(const ds4_session *s);
bool ds4_session_dspark_seed_batch_enabled(
        const ds4_session *s);
bool ds4_session_dspark_seed_batch_short_fallback(const ds4_session *s);
bool ds4_dspark_scheduler_enabled(const ds4_session *s);
uint32_t ds4_dspark_scheduler_tail_min_tokens(void);
void ds4_session_dspark_scheduler_begin_request(ds4_session *s);
void ds4_session_dspark_scheduler_note(
        ds4_session *s,
        uint32_t     accepted_drafts,
        bool         no_draft,
        double       extra_ms);
#endif
void payload_set_err(char *err, size_t errlen, const char *msg);
int payload_write_bytes(FILE *fp, const void *ptr, uint64_t bytes, char *err, size_t errlen);
DS4_MAYBE_UNUSED int payload_read_bytes(FILE *fp, void *ptr, uint64_t bytes, uint64_t *remaining, char *err, size_t errlen);
void ds4_payload_mark_missing_logits(void *buffer, size_t count);
bool ds4_payload_logits_missing(const float *logits, size_t count);
int ds4_session_payload_write_logits(ds4_session *s, FILE *fp, char *err, size_t errlen);
int ds4_session_payload_read_logits(ds4_session *s, FILE *fp, uint64_t *remaining, char *err, size_t errlen);
DS4_MAYBE_UNUSED int payload_write_u32(FILE *fp, uint32_t v, char *err, size_t errlen);
DS4_MAYBE_UNUSED int payload_read_u32(FILE *fp, uint32_t *v, uint64_t *remaining, char *err, size_t errlen);
int payload_skip_bytes(FILE *fp, uint64_t bytes, uint8_t *buf, size_t cap, uint64_t *remaining,
                       char *err, size_t errlen);
DS4_MAYBE_UNUSED uint64_t layer_attn_state_bytes(uint32_t ratio);
DS4_MAYBE_UNUSED uint64_t layer_index_state_bytes(uint32_t ratio);
#ifndef DS4_NO_GPU
uint32_t session_raw_live_rows(const ds4_gpu_graph *g, uint32_t checkpoint_len);
uint64_t session_payload_live_tensor_bytes(const ds4_gpu_graph *g, uint32_t checkpoint_len, bool packed);
bool payload_u64_add(uint64_t *acc, uint64_t value);
bool payload_u64_add_tensor_bytes(uint64_t *acc, uint64_t rows, uint64_t cols);
int payload_write_tensor_span(FILE *fp, const ds4_gpu_tensor *tensor,
                                     uint64_t offset, uint64_t bytes,
                                     uint8_t *buf, size_t cap, char *err, size_t errlen);
int payload_read_tensor_span(FILE *fp, ds4_gpu_tensor *tensor,
                                    uint64_t offset, uint64_t bytes,
                                    uint8_t *buf, size_t cap, uint64_t *remaining,
                                    char *err, size_t errlen);
DS4_MAYBE_UNUSED int payload_write_tensor_span_f16_as_f32(FILE *fp, const ds4_gpu_tensor *tensor,
                                                                 uint64_t offset_f16, uint64_t count,
                                                                 uint8_t *buf, size_t cap, char *err, size_t errlen);
DS4_MAYBE_UNUSED int payload_read_tensor_span_f32_as_f16(FILE *fp, ds4_gpu_tensor *tensor,
                                                                uint64_t offset_f16, uint64_t count,
                                                                uint8_t *buf, size_t cap, uint64_t *remaining,
                                                                char *err, size_t errlen);
#define DS4_KVPACK_F16 16
#define DS4_KVPACK_E4M3_64_F16 17
typedef struct { int format; uint32_t width; } ds4_kvpack_seg;
uint64_t ds4_kvpack_segs_row_bytes(const ds4_kvpack_seg *segs, int nsegs);
bool ds4_kvpack_rows_segs(const ds4_kvpack_seg *segs, int nsegs, uint64_t rows, float *f, uint8_t *p,
                          bool unpack);
int payload_write_tensor_rows_packed(FILE *fp, const ds4_gpu_tensor *tensor, uint64_t offset, uint64_t rows,
                                     bool f16, const ds4_kvpack_seg *segs, int nsegs,
                                     uint8_t *buf, size_t cap, char *err, size_t errlen);
int payload_read_tensor_rows_packed(FILE *fp, ds4_gpu_tensor *tensor, uint64_t offset, uint64_t rows,
                                    bool f16, const ds4_kvpack_seg *segs, int nsegs,
                                    uint8_t *buf, size_t cap, uint64_t *remaining, char *err, size_t errlen);
uint64_t ds4_kvpack_row_bytes(int format, uint32_t width);
bool ds4_payload_packed(void);
void session_v4_kv_segs(ds4_kvpack_seg segs[2]);
uint64_t session_v4_kv_row_bytes(bool packed);
uint64_t session_v4_index_row_bytes(bool packed);
bool ds4_kvpack_row(int format, const float *v, uint32_t width, uint8_t *out);
void ds4_kvpack_unpack_row(int format, const uint8_t *in, uint32_t width, float *v);
bool ds4_kvpack_rows(int format, uint32_t width, uint64_t rows, float *f, uint8_t *p, bool unpack);
int payload_write_tensor_span_packed(FILE *fp, const ds4_gpu_tensor *tensor,
                                     uint64_t offset, uint64_t rows, uint32_t width, int format,
                                     uint8_t *buf, size_t cap, char *err, size_t errlen);
int payload_read_tensor_span_packed(FILE *fp, ds4_gpu_tensor *tensor,
                                    uint64_t offset, uint64_t rows, uint32_t width, int format,
                                    uint8_t *buf, size_t cap, uint64_t *remaining,
                                    char *err, size_t errlen);
int payload_write_packed_tensor_rows_f32(FILE *fp, const ds4_gpu_tensor *tensor,
                                         uint64_t offset, uint64_t rows, uint32_t width, int format,
                                         uint8_t *buf, size_t cap, char *err, size_t errlen);
int payload_read_f32_into_packed_tensor_rows(FILE *fp, ds4_gpu_tensor *tensor,
                                             uint64_t offset, uint64_t rows, uint32_t width, int format,
                                             uint8_t *buf, size_t cap, uint64_t *remaining,
                                             char *err, size_t errlen);
int payload_write_glm_compact_span(FILE *fp, bool packed, const ds4_gpu_tensor *tensor,
                                          uint64_t count, uint8_t *buf, size_t cap,
                                          char *err, size_t errlen);
int payload_read_glm_compact_span(FILE *fp, bool packed, ds4_gpu_tensor *tensor,
                                         uint64_t count, uint8_t *buf, size_t cap,
                                         uint64_t *remaining, char *err, size_t errlen);
int payload_write_glm_full_kv_span(FILE *fp, bool packed,
                                          const ds4_gpu_tensor *tensor,
                                          uint64_t count,
                                          uint8_t *buf, size_t cap,
                                          char *err, size_t errlen);
int payload_read_or_skip_glm_full_kv_span(FILE *fp, bool packed,
                                                 ds4_gpu_tensor *tensor,
                                                 uint64_t count,
                                                 uint8_t *buf, size_t cap,
                                                 uint64_t *remaining,
                                                 char *err, size_t errlen);
#endif
bool ds4_session_is_cpu(const ds4_session *s);
void ds4_session_sync_images_bind(ds4_session *s, const ds4_vision_span *images, size_t count);
int ds4_session_replay_images_bind(ds4_session *s, int rows, ds4_vision_span **spans, size_t *count,
                                   char *err, size_t errlen);
bool ds4_session_replay_images_unbind(ds4_session *s, ds4_vision_span *spans, size_t count, bool kept);
bool ds4_stage_takes_images(void);
size_t ds4_session_stage_images(const ds4_session *s, const ds4_vision_span **spans);
size_t ds4_session_helper_images(const ds4_session *s, const ds4_vision_span **spans);
int ds4_session_helper_restart(ds4_session *s, char *err, size_t errlen);
bool ds4_session_helper_take_carried(ds4_session *s, uint32_t pos, uint32_t count, uint32_t layer_start,
                                     uint32_t layer_end, bool halves_ok, ds4_helper_carried *out);
void ds4_session_dspark_capture_invalidate(ds4_session *s);
void ds4_session_dspark_capture_note_checkpoint(ds4_session *s);
bool ds4_session_is_glm(const ds4_session *s);
bool ds4_session_is_qwen4(const ds4_session *s);
#if !defined(DS4_NO_GPU) && defined(DS4_HAS_QWEN4_GPU)
int ds4_qwen4_tp_prepare_restore(ds4_session *s, char *err, size_t errlen);
#endif
#ifndef DS4_NO_GPU
void ds4_session_glm_reset_dense_cache(ds4_session *s);
void ds4_session_glm_cap_dense_cache(ds4_session *s);
#endif
uint32_t ds4_model_normal_layer_count(void);
bool ds4_engine_layer_slice(const ds4_engine *e, uint32_t n_layers, uint32_t *start, uint32_t *end, char *why,
                            size_t whylen);
uint32_t session_cpu_raw_live_rows(const ds4_session *s);
uint32_t session_cpu_comp_cap(const ds4_session *s);
uint64_t session_cpu_payload_live_tensor_bytes(const ds4_session *s);
void session_cpu_reset_cache(ds4_session *s);
uint64_t v4_family_stage_payload_bytes(ds4_session *s, uint32_t layer_start, uint32_t layer_end);
int v4_family_stage_save_payload(ds4_session *s, FILE *fp, uint32_t layer_start, uint32_t layer_end,
        char *err, size_t errlen);
int v4_family_stage_load_payload(ds4_session *s, FILE *fp, uint64_t payload_bytes,
        const int *tokens, uint32_t n_tokens, uint32_t layer_start, uint32_t layer_end,
        bool *changed, char *err, size_t errlen);
int ds4_session_restore_layer_payload(ds4_session *s, FILE *fp, uint64_t payload_bytes,
                                      const int *tokens, uint32_t n_tokens,
                                      uint32_t layer_start, uint32_t layer_end,
                                      bool *changed, char *err, size_t errlen);
enum { DS4_SHARD_SHA256_HEX_SIZE = 65 };
int ds4_dist_restore_layer_payload(ds4_session *s, FILE *fp, uint64_t bytes,
                                  const int *tokens, uint32_t rows, uint32_t first, uint32_t last,
                                  bool *changed, char *sha256, char *err, size_t errlen);
#ifndef DS4_NO_GPU
void spec_frontier_free(ds4_spec_frontier *f);
bool spec_frontier_snapshot(ds4_spec_frontier *f, ds4_session *s);
bool spec_frontier_restore(ds4_spec_frontier *f, ds4_session *s);
bool spec_frontier_commit_prefix(ds4_session *s, uint32_t prefix_len);
void session_greedy_splitkv_reset(ds4_session *s);
#endif
uint64_t v4_family_payload_bytes(ds4_session *s);
int v4_family_save_payload(ds4_session *s, FILE *fp, char *err, size_t errlen);
int v4_family_load_payload(ds4_session *s, FILE *fp, uint32_t *h, uint64_t remaining,
                                    char *err, size_t errlen);
#ifndef DS4_NO_GPU
bool ds4_imatrix_collector_begin(ds4_imatrix_collector *c, uint32_t cap_tokens, const char *dataset_path);
void ds4_imatrix_collector_end(ds4_imatrix_collector *c);
bool ds4_imatrix_collector_write(const ds4_imatrix_collector *c, const ds4_weights *weights, const char *path);
uint32_t ds4_imatrix_collector_minimum(const ds4_imatrix_collector *c, const ds4_weights *weights,
                                      uint32_t layer_limit);
void ds4_imatrix_collector_coverage(const ds4_imatrix_collector *c, const ds4_weights *weights,
                                   uint32_t layer_limit);
int ds4_engine_collect_sequential_imatrix(
        ds4_engine *e,
        char       *dataset,
        size_t      dataset_len,
        const char *dataset_path,
        const char *output_path,
        int         ctx_size,
        int         max_prompts,
        int         max_tokens,
        int         min_expert_samples,
        bool        v41);
int v4_family_graph_test(ds4_engine *e, const ds4_tokens *prompt);
#endif
int v4_family_first_token_test(const ds4_model *model, const ds4_vocab *vocab,
                                      const ds4_weights *weights, const ds4_tokens *prompt,
                                      bool graph);
uint32_t ds4_glm_streaming_supported_resident_prefix_layers(
        const ds4_weights *weights,
        uint32_t          *layer_start_out);
bool ds4_glm_streaming_resident_prefix_bytes(
        const ds4_weights *weights,
        uint32_t           layer_start,
        uint32_t           layers,
        uint64_t          *bytes_out);
bool ds4_glm_streaming_runtime_decode_map_bytes(
        const ds4_weights *weights,
        uint64_t          *bytes_out);
void ds4_engine_fit_glm_streaming_budget(
        ds4_engine *e,
        bool        load_slice,
        uint32_t    load_layer_start,
        uint32_t    load_layer_end,
        bool        load_output,
        int         ctx_size);
int tensor_to_entry(const ds4_tensor *t, int n_layer);
int engine_compute_entry_bytes(const ds4_engine *e, size_t *out);
#ifndef DS4_NO_GPU
int engine_install_dspark_support_cache(ds4_engine *e);
#endif
bool engine_warm_full_model(const ds4_engine_options *opt);
#ifdef DS4_HAS_DEEPSEEK41_GPU
bool ds41_memory_admit(ds4_engine *e, uint64_t graph_bytes, bool fit_cache);
void ds41_shared_workspace_free(ds4_engine *e);
void ds41_engram_gpu_reset(void);
#endif
uint64_t ds4_engine_hidden_f32_values(ds4_engine *e);
void ds4_engine_tp_gate_schedule(ds4_engine *e,
                                 uint32_t *start,
                                 uint32_t *step,
                                 uint32_t *per_token,
                                 uint64_t mask[DS4_TP_GATE_MASK_WORDS]);
#ifndef DS4_NO_GPU
float ds4_vision_bf16_to_f32(uint16_t value);
int ds4_prompt_append_deepseek4_vision(
        ds4_engine *e,
        ds4_tokens *tokens,
        ds4_vision_span *span,
        ds4_vision_embedding *embedding,
        char *error,
        size_t error_cap);
#endif
#ifndef DS4_NO_GPU
#else
int ds4_prompt_append_deepseek4_vision(
        ds4_engine *e,
        ds4_tokens *tokens,
        ds4_vision_span *span,
        ds4_vision_embedding *embedding,
        char *error,
        size_t error_cap);
#endif
int ds4_prompt_append_vision(
        ds4_engine *e,
        ds4_tokens *tokens,
        ds4_vision_span *span,
        ds4_vision_embedding *embedding,
        char *error,
        size_t error_cap);
const ds4_vision_span *ds4_vision_span_at(const ds4_vision_span *spans, size_t n_spans, uint32_t p);
void ds4_vision_mrope_pos(const ds4_vision_span *spans, size_t n_spans, uint32_t p,
                          int32_t *delta, uint32_t out[3]);
#ifndef DS4_NO_GPU
bool ds4_vision_place_rows(const ds4_vision_span *spans, size_t n_spans, uint32_t pos0, uint32_t rows,
                           uint32_t n_embd, bool rms_rescale, ds4_gpu_tensor *dst, const char *family);
uint64_t ds4_vision_bind_tensor(const ds4_tensor *t, uint32_t in, uint32_t out, uint32_t *type);
void ds4_vision_bind_vit_layer(const ds4_model *m, uint32_t il, ds4_gpu_core_vit_layer *l, uint32_t E, uint32_t FF);
#endif
bool ds4_merge_vocab_logits(ds4_tp *tp, float *logits);
bool ds4_engine_tp_head_read(const ds4_engine *e);
int ds4_tp_test_diverge_token(const ds4_session *s, int pos, int token);
#ifndef DS4_NO_GPU
bool ds4_session_tp_hash_tensor(ds4_gpu_tensor *t, uint64_t offset,
                                       uint64_t bytes, uint64_t *hash);
bool v4_family_residual_hash(ds4_session *s, uint64_t *hash);
#endif
int ds4_session_tp_cycle_check_hash(ds4_session *s, int kept, char *err, size_t errlen);
bool ds4_session_tp_verify_rows_hash(ds4_session *s, uint32_t rows,
                                            uint64_t *hash);
int ds4_session_tp_verify_check_hash(ds4_session *s, int start, int kept,
                                            bool have_hash, uint64_t hash,
                                            char *err, size_t errlen);
#ifdef DS4_HAS_DEEPSEEK41_GPU
int ds4_engine_tp_batch_exchange(void *ud, uint32_t layer, uint32_t row0,
                                        uint32_t rows, uint64_t seq);
void ds4_tp_splits_add(char *on, size_t cap, const char *name);
#endif
int ds4_engine_tp_bind(ds4_engine *e, struct ds4_tp *tp, char *err, size_t errlen);
#ifndef DS4_NO_GPU
bool ds4_dspark_stats_enabled(void);
void ds4_format_len_hist(
        char           *buf,
        size_t          buflen,
        const uint64_t *hist);
void ds4_session_print_dspark_stats(const ds4_session *s);
#endif
bool ds4_session_tp_leader(const ds4_session *s);
int ds4_session_tp_register(ds4_session *s);
int ds4_session_create_graph(ds4_session **out, ds4_engine *e, int ctx_size);
ds4_dist_session *ds4_session_test_hy4_coordinator(const ds4_distributed_options *opt, ds4_engine **engine);
#ifndef DS4_NO_GPU
int v4_family_session_create(ds4_session **out, ds4_session *s, ds4_engine *e, int ctx_size);
#endif
int ds4_session_create(ds4_session **out, ds4_engine *e, int ctx_size);
#ifndef DS4_NO_GPU
void v4_family_release(ds4_session *s);
#endif
void ds4_session_free(ds4_session *s);
int v4_family_set_power(ds4_session *s, int power_percent);
#ifndef DS4_NO_GPU
bool v4_family_steering_loaded(ds4_session *s);
void v4_family_set_steering_ffn(ds4_session *s, float scale);
#endif
bool ds4_session_cancelled(ds4_session *s);
bool ds4_session_cancelled_cb(void *ud);
#ifndef DS4_NO_GPU
int v4_family_stage_reset(ds4_session *s, char *err, size_t errlen);
int v4_family_output_head(ds4_session *s, const float *last_hc, uint64_t hidden_dim,
                                    float *logits, char *err, size_t errlen);
bool ds4_dflash_stats_enabled(const ds4_session *s);
#endif
void ds4_session_set_dist_verify_rows(ds4_session *s, uint32_t n);
#ifndef DS4_NO_GPU
int ds4_session_glm_dflash_cycle_dist(ds4_session *s, int first_token,
                                             int *accepted, int accepted_cap,
                                             char *err, size_t errlen);
#endif
#ifdef DS4_HAS_QWEN4_GPU
int ds4_session_qwen4_verify_commit(ds4_session *s, uint32_t pos, const int *toks,
                                    uint32_t keep, uint32_t rows, char *err, size_t errlen);
int ds4_session_qwen4_verify_judge(ds4_session *s, const int *toks, uint32_t rows,
                                   uint32_t *keep, int *parent, float *rows_buf, int vocab,
                                   char *err, size_t errlen);
int ds4_session_qwen4_stage_draft(ds4_session *s, uint32_t pos, const int *toks, uint32_t keep,
                                  int parent, int *drafts, uint32_t *n_drafts,
                                  char *err, size_t errlen);
#endif
#ifdef DS4_HAS_QWEN4_GPU
#else
int ds4_session_qwen4_verify_commit(ds4_session *s, uint32_t pos, const int *toks,
                                    uint32_t keep, uint32_t rows, char *err, size_t errlen);
int ds4_session_qwen4_verify_judge(ds4_session *s, const int *toks, uint32_t rows,
                                   uint32_t *keep, int *parent, float *rows_buf, int vocab,
                                   char *err, size_t errlen);
int ds4_session_qwen4_stage_draft(ds4_session *s, uint32_t pos, const int *toks, uint32_t keep,
                                  int parent, int *drafts, uint32_t *n_drafts,
                                  char *err, size_t errlen);
#endif
#ifndef DS4_NO_GPU
int ds4_session_glm_tp_leader_confirm(ds4_session *s, int rc, const char *op,
                                             char *err, size_t errlen);
#endif
DS4_MAYBE_UNUSED void ds4_session_slice_commit_timeline(ds4_session *s, const int *tokens, uint32_t n_tokens);
#ifndef DS4_NO_GPU
bool ds4_session_stage_verifies(const ds4_session *s, uint32_t n_tokens);
int ds4_session_stage_verify(ds4_session *s, const int *tokens, uint32_t n_tokens, uint32_t pos0,
                             uint32_t layer_start, uint32_t layer_end, const float *input_hc, float *output_hc,
                             bool output_logits, float *logits, char *err, size_t errlen);
int v4_family_stage_eval(ds4_session *s, const int *tokens, uint32_t n_tokens,
        uint32_t pos0, uint32_t layer_start, uint32_t layer_end, const float *input_hc,
        float *output_hc, bool output_logits, float *logits, char *err, size_t errlen);
void ds4_session_note_prefill_progress(void *ud, const char *event, int current, int total);
#endif
bool ds4_session_vision_replay_needs_rows(const ds4_session *s, uint32_t checkpoint_tokens);
bool ds4_session_vision_range_overlaps(
        const ds4_session *s,
        uint32_t           token_start,
        uint32_t           token_count);
int ds4_session_sync(ds4_session *s, const ds4_tokens *prompt, char *err, size_t errlen);
int ds4_session_prefill_cpu(ds4_session *s, const ds4_tokens *prompt, char *err, size_t errlen);
#ifdef DS4_NO_GPU
int ds4_no_gpu_family_prefill(ds4_session *s, const ds4_tokens *prompt, char *err, size_t errlen);
#endif
#ifdef DS4_NO_GPU
#else
int v4_family_prefill(ds4_session *s, const ds4_tokens *prompt, char *err, size_t errlen);
#endif
int ds4_session_argmax(ds4_session *s);
#ifndef DS4_NO_GPU
void ds4_session_note_legacy_mtp_probe(ds4_session *s,
                                              int token,
                                              bool mtp_probe_log);
bool ds4_session_prepare_dspark_draft(ds4_session *s,
                                             int token,
                                             uint32_t pos);
void ds4_session_prepare_support_draft(ds4_session *s,
                                              int token,
                                              uint32_t pos,
                                              bool probe_mtp,
                                              bool mtp_probe_log);
int v4_family_decode(ds4_session *s, int token, bool probe_mtp, char *err, size_t errlen);
#endif
bool ds4_family_takes_vision(void);
#ifndef DS4_NO_GPU
void v4_family_vision_bind(ds4_engine *e);
#endif
extern const char ds4_tp_prefill_keeps_decode_dense[];
int ds4_session_eval_internal(ds4_session *s, int token, bool probe_mtp,
                                     char *err, size_t errlen);
int ds4_session_eval_probe_tp(ds4_session *s, int token, bool probe_mtp,
                                     char *err, size_t errlen);
int ds4_session_eval(ds4_session *s, int token, char *err, size_t errlen);
#ifndef DS4_NO_GPU
bool v4_family_batch_session_ok(ds4_session *s, const ds4_engine *e);
void ds4_session_batch_refused(const char *why);
bool ds4_sessions_eval_batch_metal_supported(
        ds4_decode_item *items,
        int count,
        ds4_engine *e);
bool v4_family_batch_encode(ds4_decode_item *items, int count, ds4_engine *e,
        ds4_session *prefill, const ds4_tokens *prefill_prompt, uint32_t prefill_rows,
        ds4_batch_paths *paths);
bool v4_family_batch_read_logits(ds4_decode_item *items, int count, ds4_engine *e,
        ds4_session *prefill, const ds4_batch_paths *paths);
void v4_family_batch_committed(ds4_session *s, uint32_t pos, bool dense_updated,
                                      const ds4_batch_paths *paths);
int ds4_sessions_eval_batch_native(
        ds4_decode_item *items,
        int count,
        ds4_engine *e,
        ds4_session *prefill,
        const ds4_tokens *prefill_prompt,
        char *err,
        size_t errlen);
int ds4_session_eval_dspark_speculative_argmax(
        ds4_session *s,
        int          n_accept,
        int          max_tokens,
        int          eos_token,
        bool         ignore_eos,
        ds4_think_mode think_mode,
        int         *accepted,
        int          accepted_cap,
        char        *err,
        size_t       errlen);
bool speculative_point_accept(float target_p, float draft_p,
                                     uint64_t *rng);
int speculative_point_replacement(
        ds4_session *s,
        int draft_token,
        uint64_t *rng);
float ds4_sample_uniform(uint64_t *rng);

#define DS4_SPEC_KEEP_MAX 32u

typedef struct {
    float temperature;
    int top_k;
    float top_p;
    float min_p;
    uint32_t n;
    float u[DS4_SPEC_KEEP_MAX + 1u];
} ds4_spec_draws;

void ds4_spec_draws_fill(ds4_spec_draws *d, const ds4_spec_sampling *sp, uint32_t drafts);
int ds4_spec_keep_sampled(const ds4_spec_draws *d, uint32_t u0, const float *rows, size_t row_stride,
                          const int *drafts, uint32_t n, float *probs, int *replacement);
int ds4_spec_window_step(ds4_session *s, const ds4_spec_window_ops *ops, void *ctx, uint32_t pos, uint32_t ctx_cap,
                         uint32_t rows, const ds4_spec_sampling *sp, int first_token, int *accepted,
                         int accepted_cap, char *err, size_t errlen);
void ds4_spec_window_draft_counts(const ds4_session *s, uint64_t *cycles, uint64_t *proposed);
void ds4_context_memory_add_scratch(ds4_context_memory *mem, uint64_t own, uint64_t shared);
int ds4_spec_tp_worker_verify(ds4_session *s, const int *tokens, int n, uint32_t pos, uint32_t ctx_cap,
                              uint32_t max_rows, const char *who,
                              bool (*run)(ds4_session *s, const int *tokens, uint32_t pos, uint32_t n),
                              bool (*keep)(ds4_session *s, uint32_t pos, uint32_t kept, uint32_t ran),
                              char *err, size_t errlen);
bool metal_graph_encode_mixed_routed_rows(
        ds4_gpu_graph *g,
        ds4_decode_item *decode_items,
        int decode_count,
        const ds4_model *model,
        const ds4_layer_weights *layer,
        uint32_t il,
        uint32_t prefill_rows);
#endif
int ds4_session_eval_speculative_argmax(ds4_session *s, int first_token,
                                        int max_tokens, int eos_token,
                                        int *accepted, int accepted_cap,
                                        char *err, size_t errlen);
#ifdef DS4_NO_GPU
int ds4_no_gpu_family_verify(ds4_session *s, int first_token,
                              int max_tokens, int eos_token,
                              float temperature, int top_k,
                              float top_p, float min_p, uint64_t *rng,
                              int *accepted, int accepted_cap,
                              char *err, size_t errlen);
#endif
#ifdef DS4_NO_GPU
#else
int v4_family_verify(ds4_session *s, int first_token,
                              int max_tokens, int eos_token,
                              float temperature, int top_k,
                              float top_p, float min_p, uint64_t *rng,
                              int *accepted, int accepted_cap,
                              char *err, size_t errlen);
#endif
void ds4_session_invalidate(ds4_session *s);
extern const ds4_family_ops ds4_family_deepseek4;
extern const ds4_family_ops ds4_family_deepseek41;
extern const ds4_family_ops ds4_family_glm52;
extern const ds4_family_ops ds4_family_glm53;
extern const ds4_family_ops ds4_family_qwen4;
extern const ds4_family_ops ds4_family_qwen35;
extern const ds4_family_ops ds4_family_muse;
extern const ds4_family_ops ds4_family_hy4;
extern const ds4_family_ops ds4_family_ergo;
extern const ds4_family_ops ds4_family_mistral5;
bool ds4_model_is_ergo(void);
bool ds4_model_is_mistral5(void);

static inline float f16_to_f32(uint16_t h) {
#if defined(__ARM_NEON)
    const float16x4_t hv = vreinterpret_f16_u16(vdup_n_u16(h));
    return vgetq_lane_f32(vcvt_f32_f16(hv), 0);
#else
    uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    uint32_t exp  = (h >> 10) & 0x1f;
    uint32_t mant = h & 0x03ff;
    uint32_t bits;

    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03ff;
            bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }

    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
#endif
}

static inline uint16_t f32_to_f16(float f) {
#if defined(__ARM_NEON)
    const float32x4_t fv = vdupq_n_f32(f);
    const float16x4_t hv = vcvt_f16_f32(fv);
    return vget_lane_u16(vreinterpret_u16_f16(hv), 0);
#else
    uint32_t bits;
    memcpy(&bits, &f, sizeof(bits));

    const uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = (int32_t)((bits >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = bits & 0x7fffffu;

    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x800000u;
        const uint32_t shift = (uint32_t)(14 - exp);
        uint32_t half_mant = mant >> shift;
        const uint32_t round_bit = (mant >> (shift - 1)) & 1u;
        const uint32_t sticky = mant & ((1u << (shift - 1)) - 1u);
        if (round_bit && (sticky || (half_mant & 1u))) half_mant++;
        return (uint16_t)(sign | half_mant);
    }

    if (exp >= 31) {
        if (((bits >> 23) & 0xffu) == 0xffu && mant != 0) {
            return (uint16_t)(sign | 0x7e00u);
        }
        return (uint16_t)(sign | 0x7c00u);
    }

    uint32_t half = sign | ((uint32_t)exp << 10) | (mant >> 13);
    const uint32_t round = mant & 0x1fffu;
    if (round > 0x1000u || (round == 0x1000u && (half & 1u))) half++;
    return (uint16_t)half;
#endif
}

static inline float q2_k_value_f32(const block_q2_K *blocks, uint32_t k) {
    const uint32_t block = k / QK_K;
    const uint32_t idx = k - block * QK_K;
    const block_q2_K *xb = blocks + block;
    const uint32_t group = idx / 16u;
    const uint32_t l = idx - group * 16u;
    const uint32_t q_base = 32u * (group / 8u) + 16u * (group & 1u);
    const uint32_t shift = ((group / 2u) & 3u) * 2u;
    const uint32_t q = ((uint32_t)xb->qs[q_base + l] >> shift) & 0x03u;
    const uint32_t sc = xb->scales[group];
    return f16_to_f32(xb->d) * (float)(sc & 0x0fu) * (float)q -
           f16_to_f32(xb->dmin) * (float)(sc >> 4u);
}

static inline float ds4_e8m0_to_f32(uint8_t e) {
    const uint32_t bits = e == 0 ? 0x00400000u : (uint32_t)e << 23;
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static inline float ds4_vec_dot_q5_q6_K_f32(uint32_t type, int n, const uint8_t *x, const float *y) {
    if (type == DS4_TENSOR_Q5_K) {
        return ds4_vec_dot_q5_K_f32(n, (const block_q5_K *)x, y);
    } else if (type == DS4_TENSOR_Q6_K) {
        return ds4_vec_dot_q6_K_f32(n, (const block_q6_K *)x, y);
    } else {
        ds4_die("expected a Q5_K or Q6_K tensor");
    }
    return 0.0f;
}

static inline int32_t dot_i8_32(const int8_t *a, const int8_t *b, uint64_t n) {
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
    if (n == 32) {
        int32x4_t acc = vdupq_n_s32(0);
        acc = vdotq_s32(acc, vld1q_s8(a),      vld1q_s8(b));
        acc = vdotq_s32(acc, vld1q_s8(a + 16), vld1q_s8(b + 16));
        return vaddvq_s32(acc);
    }
#endif
    int32_t sum = 0;
    for (uint64_t i = 0; i < n; i++) sum += (int32_t)a[i] * (int32_t)b[i];
    return sum;
}

static inline float dot_q8_0_row(
        const uint8_t *row,
        const int8_t  *xq,
        const float   *xscale,
        uint64_t       in_dim,
        uint64_t       blocks) {
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
    if ((in_dim & 31u) == 0) {
        float32x4_t accv0 = vdupq_n_f32(0.0f);
        float32x4_t accv1 = vdupq_n_f32(0.0f);

        uint64_t b = 0;
        for (; b + 1 < blocks; b += 2) {
            uint16_t scale_bits0;
            uint16_t scale_bits1;
            memcpy(&scale_bits0, row + b * 34, sizeof(scale_bits0));
            memcpy(&scale_bits1, row + (b + 1) * 34, sizeof(scale_bits1));

            const int8_t *qs0 = (const int8_t *)(row + b * 34 + 2);
            const int8_t *qs1 = (const int8_t *)(row + (b + 1) * 34 + 2);
            const int8_t *xq0 = xq + b * 32;
            const int8_t *xq1 = xq + (b + 1) * 32;

            int32x4_t dot0 = vdupq_n_s32(0);
            dot0 = vdotq_s32(dot0, vld1q_s8(qs0),      vld1q_s8(xq0));
            dot0 = vdotq_s32(dot0, vld1q_s8(qs0 + 16), vld1q_s8(xq0 + 16));

            int32x4_t dot1 = vdupq_n_s32(0);
            dot1 = vdotq_s32(dot1, vld1q_s8(qs1),      vld1q_s8(xq1));
            dot1 = vdotq_s32(dot1, vld1q_s8(qs1 + 16), vld1q_s8(xq1 + 16));

            accv0 = vfmaq_n_f32(accv0, vcvtq_f32_s32(dot0), f16_to_f32(scale_bits0) * xscale[b]);
            accv1 = vfmaq_n_f32(accv1, vcvtq_f32_s32(dot1), f16_to_f32(scale_bits1) * xscale[b + 1]);
        }

        if (b < blocks) {
            uint16_t scale_bits;
            memcpy(&scale_bits, row + b * 34, sizeof(scale_bits));
            const int8_t *qs = (const int8_t *)(row + b * 34 + 2);
            const int8_t *xqb = xq + b * 32;
            int32x4_t dot = vdupq_n_s32(0);
            dot = vdotq_s32(dot, vld1q_s8(qs),      vld1q_s8(xqb));
            dot = vdotq_s32(dot, vld1q_s8(qs + 16), vld1q_s8(xqb + 16));
            accv0 = vfmaq_n_f32(accv0, vcvtq_f32_s32(dot), f16_to_f32(scale_bits) * xscale[b]);
        }

        return vaddvq_f32(vaddq_f32(accv0, accv1));
    }
#endif

    float acc = 0.0f;
    for (uint64_t b = 0; b < blocks; b++) {
        uint16_t scale_bits;
        memcpy(&scale_bits, row + b * 34, sizeof(scale_bits));
        const int8_t *qs = (const int8_t *)(row + b * 34 + 2);

        const uint64_t i0 = b * 32;
        const uint64_t n = in_dim - i0 < 32 ? in_dim - i0 : 32;
        acc += f16_to_f32(scale_bits) * xscale[b] * (float)dot_i8_32(qs, xq + i0, n);
    }
    return acc;
}
#ifndef DS4_NO_GPU
static inline ds4_gpu_tensor *metal_graph_logits(const ds4_gpu_graph *g) {
    return g->logits_by_tier[g->head_tier];
}

static inline ds4_gpu_tensor *metal_graph_prefill_tokens(const ds4_gpu_graph *g) {
    return g->prefill_tokens_by_tier[g->emb_tier];
}
#ifdef DS4_NO_GPU
static inline int ds4_gpu_decode_graphs_supported(void) { return 0; }

static inline int ds4_gpu_decode_graph_begin(const ds4_decode_graph_key *key) { (void)key; return -1; }

static inline int ds4_gpu_decode_graph_end(const ds4_decode_graph_key *key) { (void)key; return -1; }

static inline void ds4_gpu_decode_graph_abort(const ds4_decode_graph_key *key) { (void)key; }

static inline void ds4_gpu_decode_graphs_invalidate(void) {}

static inline int ds4_gpu_set_current_device(int tier) { (void)tier; return 0; }

static inline int ds4_gpu_tensor_copy_xdev(ds4_gpu_tensor *dst,
                                            const ds4_gpu_tensor *src,
                                            uint64_t bytes) {
    (void)dst; (void)src; (void)bytes; return 1;
}

static inline int ds4_gpu_tensor_copy_xdev3(ds4_gpu_tensor       *dst0,
                                             const ds4_gpu_tensor *src0,
                                             uint64_t              bytes0,
                                             ds4_gpu_tensor       *dst1,
                                             const ds4_gpu_tensor *src1,
                                             uint64_t              bytes1,
                                             ds4_gpu_tensor       *dst2,
                                             const ds4_gpu_tensor *src2,
                                             uint64_t              bytes2) {
    (void)dst0; (void)src0; (void)bytes0;
    (void)dst1; (void)src1; (void)bytes1;
    (void)dst2; (void)src2; (void)bytes2;
    return 1;
}

static inline int ds4_gpu_tensor_copy_xdev_ordered(ds4_gpu_tensor *dst,
                                                    const ds4_gpu_tensor *src,
                                                    uint64_t bytes) {
    (void)dst; (void)src; (void)bytes; return 1;
}

static inline int ds4_gpu_tensor_wait_xdev(const ds4_gpu_tensor *src, int dst_tier) {
    (void)src; (void)dst_tier; return 1;
}

static inline int ds4_gpu_moe_handoff_pack_tensor(
        ds4_gpu_tensor       *packed,
        const ds4_gpu_tensor *ffn_norm,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *weights,
        uint32_t              n_embd,
        uint32_t              n_expert) {
    (void)packed; (void)ffn_norm; (void)selected; (void)weights;
    (void)n_embd; (void)n_expert; return 1;
}

static inline int ds4_gpu_q8_cache_suppressed(void) { return 0; }

static inline void ds4_gpu_set_q8_cache_suppressed(int suppressed) { (void)suppressed; }

static inline int ds4_gpu_set_decode_fast_attention(int enabled) {
    (void)enabled;
    return 0;
}

static inline int ds4_gpu_dsv4_qkv_rms_norm_rows_kv_rope_tensor(
        ds4_gpu_tensor       *q_out,
        const ds4_gpu_tensor *q,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                q_weight_offset,
        uint32_t                q_n,
        ds4_gpu_tensor       *kv_out,
        const ds4_gpu_tensor *kv,
        uint64_t                kv_weight_offset,
        uint32_t                kv_n,
        uint32_t                rows,
        uint32_t                kv_n_head,
        uint32_t                kv_head_dim,
        uint32_t                n_rot,
        uint32_t                pos0,
        uint32_t                n_ctx_orig,
        bool                    inverse,
        float                   freq_base,
        float                   freq_scale,
        float                   ext_factor,
        float                   attn_factor,
        float                   beta_fast,
        float                   beta_slow,
        float                   eps) {
    (void)q_out; (void)q; (void)model_map; (void)model_size;
    (void)q_weight_offset; (void)q_n; (void)kv_out; (void)kv;
    (void)kv_weight_offset; (void)kv_n; (void)rows; (void)kv_n_head;
    (void)kv_head_dim; (void)n_rot; (void)pos0; (void)n_ctx_orig;
    (void)inverse; (void)freq_base; (void)freq_scale; (void)ext_factor;
    (void)attn_factor; (void)beta_fast; (void)beta_slow; (void)eps;
    return 0;
}
#endif
#endif

#define DS4_DIST_MAGIC 0x44533444u
#define DS4_DIST_MSG_HELLO 1u
#define DS4_DIST_MSG_ERROR 2u
#define DS4_DIST_MSG_WORK 3u
#define DS4_DIST_MSG_RESULT 4u
#define DS4_DIST_MSG_SNAPSHOT_SAVE_REQ 5u
#define DS4_DIST_MSG_SNAPSHOT_BEGIN 6u
#define DS4_DIST_MSG_SNAPSHOT_CHUNK 7u
#define DS4_DIST_MSG_SNAPSHOT_DONE 8u
#define DS4_DIST_MSG_SNAPSHOT_LOAD_BEGIN 9u
#define DS4_DIST_MSG_BULK_ASK 10u
#define DS4_DIST_MSG_BULK_OFFER 11u
#define DS4_DIST_MSG_BULK_STATE 12u
#define DS4_DIST_MSG_HELPER_HELLO 13u
#define DS4_DIST_MSG_HELPER_SYNC 14u
#define DS4_DIST_MSG_HELPER_CHUNK 15u
#define DS4_DIST_MSG_HELPER_DONE 16u
#define DS4_DIST_MSG_HELPER_IMAGES 17u
#define DS4_DIST_MSG_HY4_HELLO_V2 18u
#define DS4_DIST_MSG_HELPER_PING 19u
#define DS4_DIST_MSG_ADDRS_ASK 20u
#define DS4_DIST_MSG_ADDRS_OFFER 21u

typedef struct {
    ds4_tp *tp;
    void *slab;
    pthread_mutex_t mu;
    uint32_t cables;
    uint32_t refs;
    uint64_t seq;
    void *wire;
    uint64_t wire_cap;
    bool rdma;
} ds4_dist_bulk;

ds4_dist_bulk *dist_bulk_create(ds4_tp_role role, const char *host, int port, int listener,
                                ds4_tp_transport transport,
                                const char *rdma_device, int gid_index, bool gid_set,
                                char *err, size_t errlen);
int dist_bulk_dial(int fd, ds4_tp_transport transport,
                   const char *rdma_device, int gid_index, bool gid_set,
                   uint32_t up_start, uint32_t up_end,
                   uint32_t down_start, uint32_t down_end,
                   ds4_dist_bulk **out, char *err, size_t errlen);
int dist_bulk_listen(int fd, char *host, size_t hostlen, int *listener, char *err, size_t errlen);
int dist_bulk_read_words(int fd, uint32_t want, uint32_t *words, uint32_t n, char *err, size_t errlen);
int dist_bulk_settle(ds4_dist_bulk *bulk, uint32_t mine, uint32_t theirs, const char *why,
                     ds4_tp_transport transport,
                     uint32_t up_start, uint32_t up_end,
                     uint32_t down_start, uint32_t down_end,
                     ds4_dist_bulk **out, char *err, size_t errlen);
void dist_bulk_unref(ds4_dist_bulk *bulk);
int dist_bulk_write_words(int fd, uint32_t type, const uint32_t *words, uint32_t n);
int dist_connect_endpoint_once(const char *host, int port, int *last_errno, char *err, size_t errlen);
int dist_connect_host_list(const char *hosts, int port, bool try_after_refused,
                           int *last_errno, char *err, size_t errlen);
bool dist_connect_errno_retryable(int e);
double dist_now_sec(void);
int dist_open_listener(const char *host, int port, char *err, size_t errlen);
int dist_read_frame_header(int fd, uint32_t *type, uint32_t *bytes, char *err, size_t errlen);
int dist_read_full(int fd, void *buf, size_t len);
int dist_send_error(int fd, const char *msg);
int dist_write_frame_header(int fd, uint32_t type, uint32_t bytes);
int dist_write_full(int fd, const void *buf, size_t len);

#endif

#include "settings.h"

#include <string.h>

static const package_meta package_metadata[] = {
    {"ds4f-q2", "DeepSeek V4 Flash", "Q2", "96 / 128 GB", "", "ds4f-dspark", "", 0, 0, 1, "", 0, 0, 0, 0, "", ""},
    {"ds4f-q2-q4", "DeepSeek V4 Flash", "Q2 / Q4", "128 GB", "", "ds4f-dspark", "", 0, 0, 1, "", 0, 0, 0, 0, "", ""},
    {"ds4f-q4", "DeepSeek V4 Flash", "Q4", "256 GB or more", "", "ds4f-dspark", "", 0, 0, 1, "", 0, 0, 0, 0, "", ""},
    {"ds4f-mxfp4", "DeepSeek V4 Flash", "MXFP4", "", "", "ds4f-dspark",
     "The released MXFP4 experts are kept as they are, not requantized.", 0, 0, 1, "", 0, 0, 0, 0, "", ""},
    {"ds4f-vision-q2", "DeepSeek V4 Flash Vision", "Q2", "96 / 128 GB", "ds4f-vision-encoder",
     "ds4f-vision-dspark", "", 0, 0, 1, "", 0, 0, 0, 0, "", ""},
    {"ds4f-vision-q2-q4", "DeepSeek V4 Flash Vision", "Q2 / Q4", "", "ds4f-vision-encoder",
     "ds4f-vision-dspark", "", 0, 0, 1, "", 0, 0, 0, 0, "", ""},
    {"ds4f-vision-mxfp4", "DeepSeek V4 Flash Vision", "MXFP4", "2 \u00d7 128 GB", "ds4f-vision-encoder",
     "ds4f-vision-dspark", "Intended for two 128 GB Macs using tensor parallelism, or a larger Mac.", 0, 0, 1, "", 0, 0, 0, 0, "", ""},
    {"ds41f-q2", "DeepSeek V4.1 Flash", "Q2", "256 GB, or 128 GB + SSD streaming", "ds41f-vision", "ds41f-dfly2",
     "Use SSD streaming on one 128 GB Mac, tensor parallelism on two, "
     "or a larger resident Mac.", 0, 0, 0, "", 4, 151.76, 340.60, 0, "N-grams on SSD", "755B \u00b7 16.8B active"},
    {"ds41f-mxfp4", "DeepSeek V4.1 Flash", "MXFP4", "384 GB+ total, or 512 GB Mac", "ds41f-vision", "ds41f-dfly2",
     "The released MXFP4 experts are kept as they are, not requantized. Runs on a 256 GB + 128 GB "
     "pair with tensor parallelism or as a pipeline, or resident on a 512 GB Mac. Downloads nine "
     "shards and joins them into one GGUF; "
     "allow another 95 GiB of free disk space while joining.", 0, 0, 0, "", 2, 278.32, 467.15, 95, "N-grams on SSD", "755B \u00b7 16.8B active"},
    {"pro-q2-imatrix", "DeepSeek V4 Pro", "Q2 imatrix", "512 GB", "", "", "", 0, 0, 0, "", 0, 0, 0, 0, "", ""},
    {"glm-unsloth-q4", "GLM 5.2", "UD-Q4_K_XL", "", "", "", "", 0, 1, 0, "", 0, 0, 0, 0, "", ""},
    {"glm-antirez-iq2xxs", "GLM 5.2", "IQ2_XXS", "", "", "",
     "Includes Q2_K block 78 and is intended for reduced-memory testing.", 0, 1, 0, "", 0, 0, 0, 0, "", ""},
    {"glm-antirez-q2", "GLM 5.2", "Q2_K", "", "", "", "", 0, 1, 0, "", 0, 0, 0, 0, "", ""},
    {"glm-antirez-q4", "GLM 5.2", "Q4_K", "", "", "", "", 0, 1, 0, "", 0, 0, 0, 0, "", ""},
    {"glm53-full-q2", "GLM 5.3", "IQ2_XXS / Q2_K", "256 GB or SSD streaming", "", "glm53full-dflash2", "", 0, 1, 0, "", 0, 0, 0, 0, "", ""},
    {"glm53-full-q2-q4", "GLM 5.3", "Q2_K / Q4_K", "", "", "glm53full-dflash2",
     "Intended for a resident two-machine pipeline, for example 256 GB + 128 GB Macs; "
     "too large for one machine to hold resident.", 0, 1, 0, "", 0, 0, 0, 0, "", ""},
    {"glm53-q2", "GLM 5.3 Flash", "Q2", "128 GB", "glm53-vision", "glm53-dfly2", "", 0, 1, 0, "", 5, 89.88, 89.88, 0, "", "313B \u00b7 17.4B active"},
    {"glm53-q4", "GLM 5.3 Flash", "Q4_K", "256 GB, or 128 GB + SSD streaming", "glm53-vision", "glm53-dfly2",
     "Intended for two-Mac tensor parallelism or single-Mac SSD streaming.", 0, 1, 0, "", 5, 173.2, 173.2, 0, "", "313B \u00b7 17.4B active"},
    {"qwen38-q2", "Qwen3.8 Flash Next", "Q2", "64 GB + n-grams on SSD", "qwen38-vision", "",
     "Smaller option for 64 GB Macs: start with --ctx 8192 and --prefill-chunk 1024. "
     "Context buffers need additional RAM. Keep the file on a local SSD. "
     "Main/MTP weights occupy 41.73 GiB; original BF16 n-grams stay on disk.",
     8192, 1, 0, "--prefill-chunk 1024", 7, 41.73, 137.10, 0, "", "177B \u00b7 7.3B active"},
    {"qwen38-q4k", "Qwen3.8 Flash Next", "Q4", "128 GB + n-grams on SSD", "qwen38-vision", "",
     "Fits 128 GB Macs with room for context buffers. "
     "Main/MTP weights occupy 69.74 GiB; original BF16 n-grams stay on disk.", 0, 1, 0, "", 7, 69.74, 165.11, 0, "", "177B \u00b7 7.3B active"},
    {"muse-spark-iq2xxs", "Muse Spark Open", "UD-IQ2_XXS", "256 GB", "muse-spark-vision", "muse-spark-dflash2",
     "Fits a 256 GB Mac resident with room for its caches, runs on 128 GB with SSD "
     "streaming, or runs across two Macs as a pipeline or tensor world. Downloads six "
     "shards and joins them into one GGUF; "
     "allow another 47 GiB of free disk space while joining.", 0, 0, 0, "", 8, 210.08, 210.08, 47, "", "816B \u00b7 42B active"},
    {"muse-spark-mxfp4", "Muse Spark Open", "MXFP4", "512 GB, or 128 GB + SSD streaming", "muse-spark-vision", "muse-spark-dflash2",
     "Muse Spark Open MXFP4 routed experts (layers 1 to 60) with Q8_0 edge layers (0, 61) and Q8_0 dense projections. "
     "Fits a 512 GB Mac resident, runs across Macs with tensor parallelism or as a pipeline, "
     "or on 128 GB+ Macs with SSD streaming. Downloads ten shards and joins them into one GGUF; "
     "allow another 45 GiB of free disk space while joining.", 0, 0, 0, "", 8, 429.29, 429.29, 45, "", "816B \u00b7 42B active"},
    {"hy4-flash-q4km", "HY4-Flash", "Q4_K_M", "128 / 256 GB", "hy4-vision", "hy4-dfly2",
     "Fits a 256 GB Mac resident. On a 128 GB Mac, check whether the model and caches fit "
     "before choosing one machine, a pipeline or tensor parallelism. Its Engram tables stay "
     "on disk. Downloads two shards and joins them; allow another 98 GiB of free disk space.",
     0, 0, 0, "", 6, 97.78, 156.8, 98, "Engram tables on SSD", "219B \u00b7 11.6B active"},
    {"hy4-flash-q8", "HY4-Flash", "Q8_0", "256 GB", "hy4-vision", "hy4-dfly2",
     "Fits a 256 GB Mac resident or two 128 GB Macs as a pipeline or tensor world. "
     "Its Engram tables stay on disk. Downloads two shards and joins them; allow "
     "another 155 GiB of free disk space.",
     0, 0, 0, "", 6, 154.13, 213.14, 155, "Engram tables on SSD", "219B \u00b7 11.6B active"},
    {"ergo-q2", "Amazon Ergo", "IQ2_XXS / Q2_K", "512 GB, or 64 GB + SSD streaming", "", "ergo-dspark",
     "Amazon Ergo with IQ2_XXS up and Q2_K down routed experts and Q8_0 dense projections. "
     "Token embeddings stay on disk. Runs resident on a 512 GB Mac, across 384 GB+ of Macs with tensor parallelism "
     "or as a pipeline, or on 64 GB+ Macs with SSD streaming. Downloads eight shards and joins them into one GGUF; "
     "allow another 43 GiB of free disk space while joining.",
     0, 0, 1, "", 3, 318.54, 326.54, 43, "Token embeddings on SSD", "1.1T \u00b7 55B active"},
    {"ergo-iq2-mxfp4", "Amazon Ergo", "IQ2_XXS / MXFP4", "512 GB, or 128 GB + SSD streaming", "", "ergo-dspark",
     "Amazon Ergo with IQ2_XXS up and lossless native MXFP4 down routed experts and Q8_0 dense projections. "
     "Token embeddings stay on disk. Runs resident on a 512 GB Mac, across 512 GB+ of Macs with tensor parallelism "
     "or as a pipeline, or on 128 GB+ Macs with SSD streaming. Downloads ten shards and joins them into one GGUF; "
     "allow another 45 GiB of free disk space while joining.",
     0, 0, 1, "", 3, 420.92, 428.92, 45, "Token embeddings on SSD", "1.1T \u00b7 55B active"},
    {"ergo-mxfp4", "Amazon Ergo", "MXFP4", "768 GB+ total, or 128 GB + SSD streaming", "", "ergo-dspark",
     "Amazon Ergo native MXFP4 experts losslessly repacked from Amazon-FMR/Ergo. Token embeddings stay on disk. "
     "Runs resident across 768 GB+ of Macs with tensor parallelism or as a pipeline, "
     "or on 128 GB+ Macs with SSD streaming. Downloads fifteen shards and joins them into one GGUF; "
     "allow another 43 GiB of free disk space while joining.",
     0, 0, 1, "", 1, 575.00, 583.00, 43, "Token embeddings on SSD", "1.1T \u00b7 55B active"}
};

typedef struct { const char *id; int macs; int gb; } sup_package_memory;

static const sup_package_memory package_memory[] = {
    {"ds4f-q2", 1, 96},
    {"ds4f-q2-q4", 1, 128},
    {"ds4f-q4", 1, 256},
    {"ds4f-vision-q2", 1, 96},
    {"ds4f-vision-mxfp4", 2, 128},
    {"ds41f-q2", 1, 128},
    {"pro-q2-imatrix", 1, 512},
    {"glm53-full-q2", 1, 256},
    {"glm53-q2", 1, 128},
    {"qwen38-q2", 1, 64},
    {"qwen38-q4k", 1, 128},
    {"muse-spark-iq2xxs", 1, 256},
    {"muse-spark-mxfp4", 1, 512},
    {"hy4-flash-q4km", 1, 128},
    {"hy4-flash-q8", 1, 256},
    {"ergo-q2", 1, 512},
    {"ergo-iq2-mxfp4", 1, 512},
};

bool package_memory_for(const char *id, int *macs, int *gb) {
    for (size_t i = 0; i < sizeof(package_memory) / sizeof(package_memory[0]); i++) {
        if (strcmp(id, package_memory[i].id) != 0) continue;
        *macs = package_memory[i].macs;
        *gb = package_memory[i].gb;
        return true;
    }
    return false;
}

const package_meta *package_for(const char *id) {
    for (size_t i = 0; i < sizeof(package_metadata) / sizeof(package_metadata[0]); i++)
        if (!strcmp(id, package_metadata[i].id)) return &package_metadata[i];
    return NULL;
}

const package_meta *package_at(size_t i) {
    return i < sizeof(package_metadata) / sizeof(package_metadata[0]) ? &package_metadata[i] : NULL;
}

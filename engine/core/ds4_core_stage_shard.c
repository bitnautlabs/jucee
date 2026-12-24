#include "ds4_internal.h"

int ds4_stage_shard_write(FILE *fp, const ds4_stage_shard_header *h, char *err, size_t errlen) {
    const uint32_t words[DS4_STAGE_PAYLOAD_U32_FIELDS] = {
        DS4_SESSION_LAYER_PAYLOAD_MAGIC, DS4_SESSION_LAYER_PAYLOAD_VERSION,
        h->tag, h->ctx, h->prefill_cap, h->graph_ctx, h->rows, h->layer_start, h->layer_end,
    };
    for (uint32_t i = 0; i < DS4_STAGE_PAYLOAD_U32_FIELDS; i++)
        if (payload_write_u32(fp, words[i], err, errlen) != 0) return 1;
    return 0;
}

int ds4_stage_shard_read(FILE *fp, ds4_stage_shard_header *h, uint64_t *remaining, char *err, size_t errlen) {
    uint32_t words[DS4_STAGE_PAYLOAD_U32_FIELDS];
    for (uint32_t i = 0; i < DS4_STAGE_PAYLOAD_U32_FIELDS; i++)
        if (payload_read_u32(fp, &words[i], remaining, err, errlen) != 0) return 1;
    if (words[0] != DS4_SESSION_LAYER_PAYLOAD_MAGIC || words[1] != DS4_SESSION_LAYER_PAYLOAD_VERSION) {
        payload_set_err(err, errlen, "unrecognized KV shard header");
        return 1;
    }
    *h = (ds4_stage_shard_header){
        .tag = words[2], .ctx = words[3], .prefill_cap = words[4], .graph_ctx = words[5],
        .rows = words[6], .layer_start = words[7], .layer_end = words[8],
    };
    return 0;
}

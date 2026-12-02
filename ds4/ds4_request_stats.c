#include "ds4_request_stats.h"

#include <stdio.h>
#include <string.h>
#include <time.h>

#include "ds4_status.h"

void ds4_request_stats_begin(ds4_request_stats *st, const char *kind, const char *id) {
    memset(st, 0, sizeof(*st));
    st->drafts.proposed = -1;
    st->drafts.cycles = -1;
    st->kind = kind ? kind : "chat";
    if (id && id[0]) snprintf(st->id, sizeof(st->id), "%s", id);
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    st->started_at = (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

static void put_id(char *out, size_t cap, const char *id) {
    size_t used = 0;
    for (const char *p = id; p && *p && used + 2 < cap; p++) {
        if (*p == '"' || *p == '\\') out[used++] = '\\';
        out[used++] = *p;
    }
    out[used] = '\0';
}

static void put_seconds(char *out, size_t cap, double v) {
    snprintf(out, cap, "%.6f", v);
}

void ds4_request_stats_json(const ds4_request_stats *st, char *out, size_t cap) {
    char id[192];
    char prefill[128];
    char decode[128];
    char drafts[256];
    char spec[160];
    char batch[192];
    char helper[192];
    char checkpoint[128];
    char gates[96];
    put_id(id, sizeof id, st->id);
    put_seconds(prefill, sizeof prefill, st->prefill.seconds);
    put_seconds(decode, sizeof decode, st->decode.seconds);
    put_seconds(spec, sizeof spec, st->spec_prefill.seconds);
    size_t du = (size_t)snprintf(drafts, sizeof drafts,
                                 "\"drafts\":{\"kind\":\"%s\",\"steps\":%lld,\"accepted\":%lld",
                                 st->drafts.kind ? st->drafts.kind : "none",
                                 st->drafts.steps, st->drafts.accepted);
    if (st->drafts.proposed >= 0 && du < sizeof drafts)
        du += (size_t)snprintf(drafts + du, sizeof drafts - du, ",\"proposed\":%lld", st->drafts.proposed);
    if (st->drafts.cycles >= 0 && du < sizeof drafts)
        du += (size_t)snprintf(drafts + du, sizeof drafts - du, ",\"cycles\":%lld", st->drafts.cycles);
    if (du < sizeof drafts) snprintf(drafts + du, sizeof drafts - du, "}");
    snprintf(batch, sizeof batch,
             "\"batch\":{\"rows\":%lld,\"count\":%lld,\"path\":\"%s\"}",
             st->batch.rows, st->batch.count, st->batch.path ? st->batch.path : "none");
    snprintf(helper, sizeof helper,
             "\"helper\":{\"layers\":%lld,\"msPerChunk\":%.3f,\"leaderLayers\":%lld,\"leaderMs\":%.3f}",
             st->helper.layers, st->helper.ms_per_chunk, st->helper.leader_layers, st->helper.leader_ms);
    snprintf(checkpoint, sizeof checkpoint,
             "\"checkpoint\":{\"result\":\"%s\",\"tokens\":%lld}",
             st->checkpoint.result ? st->checkpoint.result : "none", st->checkpoint.tokens);
    snprintf(gates, sizeof gates, "\"gateWaits\":{\"count\":%lld,\"seconds\":%.6f}",
             st->gate_waits.count, st->gate_waits.seconds);
    snprintf(out, cap,
             "{\"v\":1,\"kind\":\"%s\",\"id\":\"%s\","
             "\"prompt\":{\"raw\":%lld,\"cached\":%lld,\"evaluated\":%lld},"
             "\"ttftSeconds\":%.6f,"
             "\"prefill\":{\"tokens\":%lld,\"seconds\":%s,\"tps\":%.3f},"
             "\"decode\":{\"tokens\":%lld,\"seconds\":%s,\"tps\":%.3f,\"stepMs\":%.3f},"
             "%s,%s,%s,"
             "\"specPrefill\":{\"scope\":\"%s\",\"tokens\":%lld,\"seconds\":%s,\"tps\":%.3f},"
             "\"diskRowsWaitSeconds\":%.6f,%s,%s,"
             "\"finish\":\"%s\"}",
             st->kind, id, st->prompt.raw, st->prompt.cached, st->prompt.evaluated,
             st->ttft_s, st->prefill.tokens, prefill, st->prefill.tps,
             st->decode.tokens, decode, st->decode.tps, st->decode.step_ms,
             drafts, batch, helper,
             st->spec_prefill.scope ? st->spec_prefill.scope : "none", st->spec_prefill.tokens,
             spec, st->spec_prefill.tps,
             st->disk_rows_wait_s, checkpoint, gates,
             st->finish ? st->finish : "");
}

void ds4_request_stats_send(const ds4_request_stats *st, const char *phase) {
    char record[3072];
    char json[3200];
    ds4_request_stats_json(st, record, sizeof record);
    snprintf(json, sizeof json, "{\"v\":1,\"t\":\"request\",\"phase\":\"%s\",\"record\":%s}",
             phase ? phase : "close", record);
    ds4_status_event(json);
}

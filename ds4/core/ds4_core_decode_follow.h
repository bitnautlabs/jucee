#ifndef DS4_CORE_DECODE_FOLLOW_H
#define DS4_CORE_DECODE_FOLLOW_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "ds4_gpu_tp.h"

enum {
    DS4_DECODE_FOLLOW_RANKS = 8,
    DS4_DECODE_FOLLOW_WINDOW_PASSES = DS4_TP_DECODE_WINDOW_PASSES,
    DS4_DECODE_FOLLOW_PASSES_A_MOVE = 64,
    DS4_DECODE_FOLLOW_EXPERTS_STEP_DIV = 64,
    DS4_DECODE_FOLLOW_EXPERTS_DEAD_BAND_PCT = 12,
    DS4_DECODE_FOLLOW_HEADS_DEAD_BAND_DIV = 2,
};

typedef struct ds4_decode_tables {
    uint32_t epoch;
    uint16_t experts[DS4_DECODE_FOLLOW_RANKS];
    uint8_t heads[DS4_DECODE_FOLLOW_RANKS];
} ds4_decode_tables;

typedef struct ds4_decode_move {
    ds4_decode_tables tables;
    uint32_t head_block_us;
    uint64_t passes;
    uint32_t attention_us[DS4_DECODE_FOLLOW_RANKS], ffn_us[DS4_DECODE_FOLLOW_RANKS];
} ds4_decode_move;

typedef struct {
    uint32_t world, n_expert, n_head, head_block;
    uint32_t window_first[DS4_DECODE_FOLLOW_RANKS], window_count[DS4_DECODE_FOLLOW_RANKS];
} ds4_decode_limits;

bool ds4_decode_tables_fit(const ds4_decode_tables *tables, const ds4_decode_limits *limits, char *why, size_t cap);
bool ds4_decode_follow_next(const ds4_decode_tables *held, const ds4_tp_decode_figure *figures,
                            const ds4_decode_limits *limits, uint64_t moved_at, ds4_decode_move *move);
void ds4_decode_tables_experts_said(const ds4_decode_tables *tables, uint32_t world, char *out, size_t cap);
void ds4_decode_tables_heads_said(const ds4_decode_tables *tables, uint32_t world, char *out, size_t cap);
void ds4_decode_move_said(const ds4_decode_move *move, const ds4_decode_tables *was, uint32_t rank, uint32_t world,
                          uint32_t head_block, char *out, size_t cap);

#endif

#ifndef DS4_CORE_ROWS_FOLLOW_H
#define DS4_CORE_ROWS_FOLLOW_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "ds4_gpu_tp.h"

enum {
    DS4_ROWS_PLAN_RANKS = 8,
    DS4_ROWS_PLAN_WEIGHTS = 64,
    DS4_ROWS_FOLLOW_ROWS_STEP = 4,
    DS4_ROWS_FOLLOW_ROWS_DEAD_BAND = 2,
    DS4_ROWS_FOLLOW_EXPERTS_STEP_DIV = 32,
    DS4_ROWS_FOLLOW_EXPERTS_DEAD_BAND_DIV = 64,
    DS4_ROWS_FOLLOW_MIN_LAYERS = 8,
    DS4_ROWS_FOLLOW_CHUNKS_BEFORE_A_PLAN = 2,
    DS4_ROWS_FOLLOW_LINES_A_PROMPT = 8,
    DS4_ROWS_FOLLOW_ROWS_SPEED_SHIFT = 20,
    DS4_ROWS_FOLLOW_EXPERTS_SPEED_SHIFT = 12,
    DS4_ROWS_FOLLOW_SPEED_BITS = 40,
    DS4_TP_DROP_LINE_PERMILLE = 2000,
};

typedef struct {
    uint32_t epoch;
    uint16_t experts[DS4_ROWS_PLAN_RANKS];
    uint8_t weight[DS4_ROWS_PLAN_RANKS];
} ds4_rows_plan;

typedef struct {
    ds4_tp_rows_figures figures;
    uint32_t limits;
    ds4_rows_plan plan;
} ds4_rows_carry;

typedef struct {
    uint32_t world, n_expert;
    uint32_t floor_rows[DS4_ROWS_PLAN_RANKS];
    uint32_t window_first[DS4_ROWS_PLAN_RANKS], window_count[DS4_ROWS_PLAN_RANKS];
} ds4_rows_limits;

typedef struct {
    uint64_t row_ns[DS4_ROWS_PLAN_RANKS], expert_ns[DS4_ROWS_PLAN_RANKS];
} ds4_rows_costs;

void ds4_rows_plan_launch(uint32_t world, const uint32_t *weight, const uint32_t *experts, ds4_rows_plan *plan);
bool ds4_rows_plan_next(const ds4_rows_plan *held, const ds4_tp_rows_figures *figures, const ds4_rows_limits *limits,
                        ds4_rows_plan *next, ds4_rows_costs *costs);
bool ds4_tp_drop_due(uint64_t chunk_ns, uint32_t rows, uint64_t alone_row_ns, uint32_t alone_rows,
                     uint32_t line_permille, uint32_t *permille);
bool ds4_rows_carry_agrees(const ds4_rows_carry *by_rank, uint32_t world, uint32_t me, char *said, size_t cap);
uint32_t ds4_rows_limits_word(const ds4_rows_limits *limits);
bool ds4_rows_limits_agree(const ds4_rows_carry *by_rank, uint32_t world, uint32_t me, uint32_t *other);
void ds4_rows_plan_weights_said(const ds4_rows_plan *plan, uint32_t world, char *out, size_t cap);
void ds4_rows_plan_experts_said(const ds4_rows_plan *plan, uint32_t world, char *out, size_t cap);

#endif

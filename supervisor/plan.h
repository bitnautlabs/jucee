#ifndef SUP_PLAN_H

#define SUP_PLAN_H

#include "shared.h"
#include "planner.h"

extern __thread plan_reads * t_plan_reads;

char *plan_for(const char *body, bool *bad);
char *plan_run_internal(const char *body);
bool plan_launch_stage_budget(const char *model_id, const char *layers, const char *role,
                              double ctx, bool streamed, planner_launch_budget *out);
void answer_plan(int fd, const char *body);
void answer_setup_pick(int fd, const char *method, const char *body);
bool plan_runs(const jv *a);
void plan_why(const jv *a, char *out, size_t cap);

#endif

#ifndef SUP_PLAN_H

#define SUP_PLAN_H

#include "shared.h"

extern __thread plan_reads * t_plan_reads;

char *plan_for(const char *body, bool *bad);
char *plan_run_internal(const char *body);
void answer_plan(int fd, const char *body);
void answer_setup_pick(int fd, const char *method, const char *body);
bool plan_runs(const jv *a);
void plan_why(const jv *a, char *out, size_t cap);

#endif

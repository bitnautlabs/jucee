#ifndef SUP_METRICS_H

#define SUP_METRICS_H

#include "shared.h"

void node_load(void);
void chip_hw_estimate(const char *chip, int cores_in, int *cores_out, double *bw_out);
double cpu_usage_percent(void);
double gpu_usage_percent(void);
void sensors_read(sensor_readings *out);
bool gpu_clamped_read(double *clock_mhz, double *max_mhz, double *temp_c);
void metrics_note_engine_record(const char *json);
unsigned metrics_begin_session(void);
unsigned metrics_session_now(void);
void answer_begins(void);
void answer_ends(void);
void sends_move(int by);
unsigned long long client_arrive(void);
void client_leave(unsigned long long seq);
void metrics_engine_gone(unsigned session);
void metrics_note(const engine_line *ev, unsigned session);
void metrics_note_engine_progress(uint64_t work, uint64_t prefill, uint64_t decode);
int metrics_open_requests(void);
int metrics_ctx_size(void);
unsigned long long metrics_resident_bytes(void);
void metrics_record_json(buf *b, const request_record *r);
void metrics_json(buf *b);
bool clients_enter(void);
void clients_leave(void);
void clients_refresh(void);

#endif

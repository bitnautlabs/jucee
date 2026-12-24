#ifndef SUP_LAUNCH_H

#define SUP_LAUNCH_H

#include <stdatomic.h>

#include "shared.h"

extern node g_node;
extern uint64_t g_system_wired;
extern uint64_t g_system_app;
extern uint64_t g_system_compressor;
extern instance g_instance;
extern pthread_mutex_t g_instance_mu;
extern bench_state g_bench;
extern extra_rank g_extra[EXTRA_RANK_MAX];
extern pid_t g_child_pid;
extern char g_engine_last_line[512];
extern pthread_mutex_t g_engine_line_mu;
extern char g_engine[MAX_PATH_LEN];
extern char g_engine_cli[MAX_PATH_LEN];
extern char g_child_pid_path[MAX_PATH_LEN];
extern char g_extra_pids_path[MAX_PATH_LEN];
extern volatile bool g_engine_persisting;
extern sup_g_tp_link g_tp_link;
extern sup_g_pipe_link g_pipe_link;
extern sup_g_dl g_dl;
extern volatile double g_engine_line_at;
extern sup_g_metrics g_metrics;
extern pthread_mutex_t g_serving_mu;
extern char g_serving_ids[RELOAD_SERVED_MAX][RELOAD_SERVED_ID];
extern int g_serving_count;
extern pid_t g_serving_pid;

void sysctl_str(const char *name, char *out, size_t cap);
uint64_t metal_working_set_bytes(void);
uint64_t memory_ceiling_bytes(const host_metrics *m);
uint64_t streaming_memory_budget_bytes(const host_metrics *m);
void memory_ceilings_bytes(const host_metrics *m, uint64_t *gpu_out, uint64_t *ram_out);
uint64_t memory_guard_available_bytes(const host_metrics *m);
const char *run_state_name(run_state state);
run_state run_state_from_name(const char *name);
bool run_state_up(run_state state);
void run_state_once_stopped(void);
bool run_move(run_state to);
int extra_ranks_live(void);
void on_signal(int sig);
void instance_clear_wait(void);
void host_read_cached(host_metrics *m);
uint64_t memory_guard_available_now(void);
uint64_t memory_wired_now(void);
uint64_t memory_physical_now(void);
const char *restore_thermal_state(void);
bool engine_activity_begin(void);
void engine_activity_end(const bool *held);
bool engine_proof_claim(void);
void engine_proof_release(void);
char **engine_envp_build(const char **set_names, const char **set_values, int set_n);
void engine_envp_free(char **envp);
_Noreturn void engine_exec_child(const char *program, argv_list *cmd, char **envp,
                                 int output_fd, int status_fd);
_Noreturn void engine_exec_proof_child(const char *program, argv_list *cmd, char **envp,
                                       int output_fd, int status_fd, const int weights[2]);
void gguf_read_cached(const char *path, gguf_header *out);
bool memory_guard_aggressive(void);
uint64_t rank_memory_ceiling(int ranks_here, int ceiling_permille);
uint64_t rank_streaming_budget(int ranks_here, int ceiling_permille);
void rank_memory_ceilings(int ranks_here, int ceiling_permille,
                          uint64_t *gpu_out, uint64_t *ram_out);
const char *partial_suffix(const char *name, char *base, size_t cap);
bool partial_catalog_id(const char *base, char *id, size_t cap);
bool partial_writing(const char *base, const char *partial_path);
int partial_remove(const char *name, char *why, size_t why_cap);
const char *machine_holds_install(void);
bool machine_is_idle(void);
long long partial_file_bytes(const catalog_item *it);
long long download_package_bytes(const catalog_item *items, int count, const catalog_item *it, long long *total_out);
long long process_phys_footprint(pid_t pid);
double metrics_worker_quiet_limit_locked(void);
bool child_serving(int port);
typedef struct {
    char model_id[128];
    char layers[64];
    char role[32];
    int ctx;
    bool tensor;
    bool streamed;
} stopped_run_info;
void stopped_run_info_capture(int slot, stopped_run_info *out);
void model_stopped_sentence(run_state was, int slot, int code, const stopped_run_info *info, char *out, size_t cap);
void extra_ranks_stop(void);
void extra_ranks_json(buf *b);
int launch(const char *model_id, const char *model_path, const char *ctx,
                  const placement *pl, const char *replaces, char *why, size_t why_cap);
void *pump_download(void *arg);
void stop_launched_workers(const char hosts[][128], const int *ports, int count);
void stop_model(const char *reason);
bool stop_model_run(const char *only_run, const char *reason);
bool ttl_digits(const char *s);
void *ttl_loop(void *arg);
bool serving_name_matches(const char *asked, const char *loaded);
bool machine_instance(const char *node, machine_inst *mi);
void machine_name(const char *node, char *out, size_t cap);
void reload_restore_last(const char *model_id);
bool reload_superseded(uint64_t generation, const char *model_id, const char *by);
void reload_arm(void);
void reload_freeze(bool test_round);
bool reload_name_matches(const char *asked);
bool reload_worker_busy(const char *body, const char *reserved_run, char *why, size_t cap);
void reload_record_write(void);
void reload_record_load(void);
int instance_launch(const char *body_in, const char *from_ip, buf *reply,
                           char *why, size_t why_cap);
int instance_launch_automatic(const char *body, uint64_t replay_owner, buf *reply, char *why, size_t why_cap);
typedef struct {
    const char *key;
    char *path;
    struct stat identity;
} launch_file_snapshot;
typedef struct {
    const char *id;
    launch_file_snapshot files[1 + ENGINE_COMPANION_COUNT];
    size_t count;
    unsigned companions;
    bool sliced;
    bool extra;
    const char *leader;
    int leader_port;
    char reserved_run[48];
    bool respect_load_hold;
    uint64_t replay_owner;
    time_t deadline;
} launch_settings_snapshot;
void launch_reserve_companions_locked(launch_settings_snapshot *expected, const placement *pl, const char *failover);
int instance_launch_deferred(const char *body, const char *from_ip, const atomic_bool *cancelled,
                             const launch_settings_snapshot *expected, char *why, size_t why_cap);
int instance_launch_recovered(const char *body, const char *from_ip, bool respect_load_hold,
                              uint64_t replay_owner, char *why, size_t why_cap);
void slice_manifest_path(const char *model_path, char *out, size_t cap);
bool slice_present(const char *model_path);
bool slice_identity_is_content(const char *id);
bool slice_identity_is_pinned(const char *id);
bool slice_content_identity(const char *const *hashes, int count, unsigned long long joined_size,
                            char out[SLICE_IDENTITY_SIZE]);
bool slice_range_covered(const slice_manifest *m, unsigned long long off, unsigned long long end);
bool slice_load(const char *model_path, slice_manifest *m);
bool slice_save(const char *model_path, slice_manifest *m);
int slice_placement_spans(const char *model_id, const char *model_path, const placement *pl,
                          slice_range *out, int cap, char *why, size_t why_cap);
int slice_fetch_range(const char *host, int port, unsigned ifindex, const char *url_path,
                      int file_fd, unsigned long long off, unsigned long long end,
                      unsigned long long size, long long *have, bool compare);
int slice_fetch_range_ex(const char *host, int port, unsigned ifindex, const char *url_path,
                         int file_fd, unsigned long long off, unsigned long long end,
                         unsigned long long size, long long *have, bool compare, bool track_pull);
unsigned long long slice_disk_floor(const struct statfs *fs);
int slice_reads_in_flight_for(const char *path);
int slice_reads_in_flight_enter(const char *path);
void slice_reads_in_flight_leave(int slot);
bool slice_in_use(const char *model_path);
long long slice_punch(const char *model_path, unsigned long long off,
                             unsigned long long end);
unsigned long long slice_reclaimable_bytes(const char *keep_path,
                                           const slice_range *keep, int nkeep);
long long slice_make_room(unsigned long long want, const char *keep_path,
                          const slice_range *keep, int nkeep);
void slice_remove_whole(const char *model_path);
void *slice_pull_worker(void *arg);
void slice_layers_text(const slice_manifest *m, buf *b);
void stop_request_reason(int fd, const char *body, char *out, size_t cap);
bool cli_is_program(const char *path);
void stop_stale_engines(void);

#endif

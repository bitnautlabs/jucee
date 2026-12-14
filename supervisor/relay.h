#ifndef SUP_RELAY_H

#define SUP_RELAY_H

#include "shared.h"

extern char g_leader_hosts[256];
extern int g_leader_port;
extern pthread_mutex_t g_load_hold_mu;
extern time_t g_load_hold_until;
extern char g_load_hold_by[128];
extern pthread_mutex_t g_reload_mu;
extern bool g_reload_armed;
extern uint64_t g_reload_generation;
extern uint64_t g_reload_owner;
void reload_finish(uint64_t owner, bool retry);
extern char g_reload_body[16384];
extern char g_reload_model[128];
extern double g_reload_at;
extern char g_reload_served[RELOAD_SERVED_MAX][RELOAD_SERVED_ID];
extern int g_reload_served_count;

time_t load_hold_until(char *by, size_t by_cap);
int load_hold_waiting_idle(void);
void load_hold_load(void);
const char *models_root(void);
void payload_no_model(buf *b);
void relay_page_body(int cfd, int fd, const char *head);
int models_ids(const char *body, char ids[][RELOAD_SERVED_ID], int max);
void relay_or_reload(int cfd, const char *method, const char *path,
                            const char *ctype, const char *body, size_t blen,
                            bool routed);
void relay(int cfd, const char *method, const char *path,
                  const char *ctype, const char *body, size_t blen,
                  int no_model_status);
void relay_proof_engine(int cfd, int fd, int port, const char *path, const char *body, size_t len);
void relay_peer(int cfd, const char *method, const char *path, const char *ctype,
                       const char *body, size_t blen, const char *host, int port);
int load_hold_put(const char *body, time_t *until, char *why, size_t why_cap);
int load_hold_clear(char *why, size_t why_cap);
void v1_label(const char *id, const char *header_name, char *out, size_t cap);
bool models_own_fetch(char *body, size_t cap);
bool v1_component_arch(const char *arch);
bool v1_running_model(const char *model, char *mode, size_t mode_cap);
void answer_v1_models(int fd, const char *query);
char *strip_top_keys(const char *json, const char *const *keys, size_t nkeys);

#endif

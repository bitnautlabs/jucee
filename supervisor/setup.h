#ifndef SUP_SETUP_H

#define SUP_SETUP_H

#include "shared.h"

extern pthread_mutex_t g_account_mu;
extern int g_tb_ready;

void *thunderbolt_check_loop(void *arg);
void ssh_browse_reply(DNSServiceRef sd, DNSServiceFlags flags, uint32_t iface,
                             DNSServiceErrorType err, const char *name, const char *regtype,
                             const char *domain, void *context);
void lan_browse_reply(DNSServiceRef sd, DNSServiceFlags flags, uint32_t iface,
                             DNSServiceErrorType err, const char *name, const char *regtype,
                             const char *domain, void *context);
void cluster_leave_here(void);
int wizard_run(char *const argv[], char *const extra_env[], const char *in, buf *out, double timeout_s);
void wizard_last_line(const buf *out, char *line, size_t cap);
bool wizard_own_key(char hex[65], bool *made);
bool wizard_route(int fd, const char *method, const char *path, const char *query, const char *body);
void remote_ip(int fd, char *out, size_t cap);
bool join_route(int fd, const char *method, const char *path, const char *body);
int wizard_askpass_main(void);

#endif

#ifndef SUP_CLUSTER_H

#define SUP_CLUSTER_H

#include "shared.h"

extern volatile double g_tp_world_failed_at;
extern volatile double g_tp_carry_on_at;
extern volatile double g_peer_link_broken_at;
extern volatile bool g_worker_connected;
extern volatile bool g_route_reported;
extern volatile bool g_route_complete;
extern sup_g_expected g_expected;
extern sup_g_tp_workers g_tp_workers;
extern sup_g_helper g_helper;
extern sup_g_pull g_pull;
extern __thread char t_sign_nonce[33];
extern __thread bool t_get_proven;
extern char g_rdma_status[32];
extern int g_rdma_devices;
extern int g_local_net_blocked;
extern int g_firewall_blocked;
extern peer g_peers[PEER_MAX];
extern int g_peer_count;
extern pthread_mutex_t g_peers_mu;

const char *iface_media_kind(int fd, const char *name);
void iface_driver_facts(const char *bsd, unsigned long long *rate, bool *thunderbolt);
unsigned long long iface_speed_bps(unsigned int ifindex);
void rdma_read(void);
void put_cables(buf *b, const peer_cable *c, int n);
bool host_is_local(const char *host);
void peers_load(void);
peer *peers_snapshot(int *count);
void socket_watch_peer(int fd);
bool mdns_resolve(const char *name, const char *regtype, const char *domain,
                         uint32_t iface, found_service *found);
bool mdns_is_mac(const char *name, char model[48]);
void mdns_start(void);
bool cluster_host_normalize(const char *raw, char *out, size_t cap);
void cluster_host_load(void);
void cluster_host_status(char *host, size_t host_cap, long *epoch, bool *active, bool *conflict);
bool cluster_host_set(const char *raw, long epoch, bool from_peer, char *host_out, size_t host_cap,
                      char *why, size_t why_cap);
void cluster_host_refresh(void);
bool local_address_is_ours(const char *ip);
bool resolve_v4(const char *host, char *out, size_t cap);
int peer_build_epoch(const peer *p);
bool peer_can_serve_build(const peer *p);
void *probe_loop(void *arg);
void peers_wake_probe(void);
void peers_probe_sync(double timeout_s);
void link_add(link_fact *links, int *count, const char *a, const char *b,
                     const char *from, bool answered, bool offline,
                     bool has_rtt, double rtt_ms, const peer_cable *cables, int cable_count);
bool peer_node_for_host(const char *host, char *out, size_t cap);
void peer_label_for(const char *host, int port, char *out, size_t cap);
void failover_store(const char *run_id, const char *table, int count,
                           const char hosts[][128], const int *ports, const char nodes[][64]);
char *failover_replan(const char *model_id, const placement *pl, const char *ctx);
char *failover_leader_entry_raw(const char *run_id);
void run_refused(const char *run_id, const char *reason);
void worker_refusal(const char *host, int port, int status, const char *answer, char *out, size_t cap);
void leader_watch_start(const char *run_id, const char *watch_raw, const char *from_ip);
void *await_ready(void *arg);
void placement_read(const char *body, placement *pl);
bool placement_asked(const char *body);
int connect_within(const char *host, int port, int timeout_ms);
int connect_raw(const char *host, int port, unsigned ifindex, int timeout_ms);
int connect_peer_lan(const char *host, int port, int timeout_ms);
int connect_last_error(void);
int connect_last_tried(void);
double connect_last_elapsed(void);
int route_candidate_add(route_candidate *c, int n, int cap, const char *addr, bool known);
bool peer_route_choose(const route_candidate *c, int n, int port,
                              const peer_route *skip, peer_route *out);
bool peer_named_by(const peer *p, const char *host, bool ours);
bool peer_route_now(const char *host, int port, const peer_route *skip,
                           peer_route *out);
void route_describe(const peer_route *r, char *out, size_t cap);
int connect_on(const char *host, int port, unsigned ifindex, int timeout_ms);
bool cluster_key(uint8_t key[32]);
bool cluster_mac_hex(const char *label, const char *data, char hex[65]);
bool cluster_run_token(const char *run_id, char hex[65]);
bool cluster_build_mac(const char *sha_hex, char mac_hex[65]);
void cluster_sign(buf *req, const char *method, const char *target, const void *body, size_t blen);
int cluster_verify(const char *method, const char *target, const void *body, size_t blen,
                          char *why, size_t cap);
bool peer_is_loopback(int fd);
void cluster_epoch_path(char *out, size_t cap);
long cluster_epoch(void);
bool cluster_epoch_write(long n);
void with_epoch(const char *data, char *out, size_t cap);
bool cluster_api_key(char hex[65]);
bool cluster_api_key_short(char out[20]);
int peer_send(const char *method, const char *host, int port,
                     const char *path, const char *body, buf *reply);
int peer_post(const char *host, int port, const char *path, const char *body,
                     buf *reply);
int peer_post_loopback_instance(const char *ip, int port, const char *body, buf *reply);
void cluster_tell_all(const char *path, const char *body, int *told, int *others);
void cluster_tell_members(const char *path, const char *body, int *told, int *others);
bool peer_ip(const char *host, int port, char *out, size_t cap);
bool peer_log_address(const char *host, int port, char *out, size_t cap);
bool peer_address_query(const char *query, char *host, size_t cap, int *port);
bool local_peer_name(char *out, size_t cap);
int peer_get_whole(const char *host, int port, const char *path, buf *reply, size_t cap);
bool peer_auto_rank_allowed(const char *host, int port, bool required, bool *guarded,
                            char loopback[INET_ADDRSTRLEN], char *why, size_t why_cap);
bool launch_refusal_proven(const char *answer);
bool send_model_then_start(buf *b, const char *host, int port, const char *ip,
                                  const char *id, const char *model_path,
                                  const char *launch_body, const char *answer, bool slice, bool allow_topup,
                                  unsigned long stop_epoch, char *refused, size_t refused_cap);
typedef struct companion_main_pin {
    struct companion_main_pin *next;
    const char *path;
    const struct stat *identity;
    unsigned long stop_epoch;
    bool sliced;
} companion_main_pin;

int launch_main_stat(const char *path, struct stat *identity, companion_main_pin *pin,
                     unsigned long stop_epoch, buf *reply, char *why, size_t why_cap);
bool companion_main_matches(const companion_main_pin *pin);
void companion_main_unpin(companion_main_pin *pin);
int recover_launch_companions(const reg_entry *entry, const char *model, const struct stat *initial,
                              const companion_main_pin *preflight, unsigned files,
                              const placement *pl, bool admit_extra, const char *body, const char *source,
                              const char *from_ip, bool trusted_local, unsigned long stop_epoch,
                              bool respect_load_hold, uint64_t replay_owner,
                              buf *reply, char *why, size_t why_cap);
int recover_launch_slice(const reg_entry *entry, const char *model_path, const placement *pl,
                         const char *body_in, const char *from_ip, bool allow_topup,
                         unsigned long stop_epoch, bool respect_load_hold, uint64_t replay_owner,
                         buf *reply, char *why, size_t why_cap);
void cancel_launch_companions(void);
void cancel_inbound_transfer(void);
bool model_transfer_pending(const char *path);
bool model_mutation_lock(const char *path);
void model_mutation_unlock(void);
void cancel_transfer_watches(void);
unsigned long transfer_epoch(void);
bool model_export_readable(const char *name, char path[MAX_PATH_LEN]);
enum { COMPANION_SOURCE_ID_SIZE = 65 };
bool peer_has_model_file(const char *host, int port, const char *file, const char *id, const char *main,
                         const char *key, char identity[COMPANION_SOURCE_ID_SIZE]);
bool model_file_pin(buf *url, const char *id, const char *name, const char *key, const char *identity);
bool companion_run_current(const char *leader, int port, const char *run_id);
void cluster_launch_via(int fd, const char *body, const char *via_host, int via_port);
bool cluster_launch_send(int fd, const char *host, int port, const char *ip,
                                const char *body, const char *answer, unsigned long stop_epoch);
uint64_t kv_mem_size_bytes(const char *raw);
void body_with_self_worker(buf *out, const char *body, const char *leader_ip,
                                  int leader_port);
bool peer_supervisor_read(const char *host, int port, char *body);
bool placement_shares_a_machine(const placement *pl);
unsigned placement_companion_files(const placement *pl, const reg_entry *entry, const char *arch);
void placement_engine_launch(engine_launch *el, const char *model_path, const char *ctx,
                                    const placement *pl, const char *arch, char *port_text);
int probe_serving_page(int port, const char *path, char *head, size_t head_cap);
bool peer_serving(const char *asked, char *node_id, size_t node_cap,
                         char *name, size_t name_cap,
                         char *host, size_t host_cap, int *port_out);
bool peer_remembering(const char *asked, char *node_id, size_t node_cap,
                             char *name, size_t name_cap,
                             char *host, size_t host_cap, int *port_out, double *at_out);
bool machine_address(const char *node, char *host, size_t hcap, int *port, bool *self);
void peers_supervisor_now(void);
bool peer_endpoint(const char *node_id, char *host, size_t host_cap, int *port_out);
bool peer_member_endpoint(const char *node_id, char *host, size_t host_cap, int *port_out);
int peer_member_addresses(const char *node_id, char hosts[][128], int *ports, int cap);
void peer_endpoint_adopt(const char *node_id, const char *addr, int port);
int local_ipv4_list(char out[][64], int cap);
void hardware_port_name(const char *ifname, char *out, size_t cap);
void serve_model_file(int cfd, const char *query);
void serve_model_metadata(int cfd, const char *query);
bool cluster_key_write(const uint8_t key[32]);
void resolve_engine(void);

#endif

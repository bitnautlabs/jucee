#ifndef VERBS_STUB_H_
#define VERBS_STUB_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum ibv_qp_type { IBV_QPT_RC = 2, IBV_QPT_UC = 5, IBV_QPT_UD = 6, IBV_QPT_XRC = 8 };

enum ibv_wr_opcode {
    IBV_WR_RDMA_WRITE = 1,
    IBV_WR_SEND = 3,
    IBV_WR_RDMA_READ = 4,
};

enum ibv_send_flags {
    IBV_SEND_SIGNALED = 1 << 0,
    IBV_SEND_INLINE = 1 << 3,
    IBV_SEND_FENCE = 1 << 4,
};

enum ibv_access_flags {
    IBV_ACCESS_LOCAL_WRITE = 1 << 0,
    IBV_ACCESS_REMOTE_WRITE = 1 << 1,
    IBV_ACCESS_REMOTE_READ = 1 << 2,
};

enum ibv_qp_state {
    IBV_QPS_RESET = 0,
    IBV_QPS_INIT = 1,
    IBV_QPS_RTR = 2,
    IBV_QPS_RTS = 3,
    IBV_QPS_ERR = 4,
    IBV_QPS_SQD = 5,
    IBV_QPS_SQ_ER = 6,
};

enum ibv_qp_attr_mask {
    IBV_QP_STATE = 1 << 0,
    IBV_QP_PKEY_INDEX = 1 << 8,
    IBV_QP_PORT = 1 << 9,
    IBV_QP_ACCESS_FLAGS = 1 << 11,
    IBV_QP_AV = 1 << 12,
    IBV_QP_PATH_MTU = 1 << 13,
    IBV_QP_TIMEOUT = 1 << 21,
    IBV_QP_MAX_DEST_RD_ATOMIC = 1 << 22,
    IBV_QP_MIN_RNR_TIMER = 1 << 23,
    IBV_QP_RETRY_CNT = 1 << 25,
    IBV_QP_RNR_RETRY = 1 << 26,
    IBV_QP_MAX_RD_ATOMIC = 1 << 28,
    IBV_QP_MAX_QP_RD_ATOMIC = 1 << 29,
    IBV_QP_SQ_PSN = 1 << 30,
    IBV_QP_DEST_QPN = 1 << 17,
    IBV_QP_RQ_PSN = 1 << 19,
};

enum ibv_mtu {
    IBV_MTU_256 = 1,
    IBV_MTU_512 = 2,
    IBV_MTU_1024 = 3,
    IBV_MTU_2048 = 4,
    IBV_MTU_4096 = 5,
};

enum ibv_port_state {
    IBV_PORT_DOWN = 1,
    IBV_PORT_INIT = 2,
    IBV_PORT_ARMED = 3,
    IBV_PORT_ACTIVE = 4,
    IBV_PORT_ACTIVE_DEFERRED = 5,
};

enum ibv_link_layer {
    IBV_LINK_LAYER_INFINIBAND = 0,
    IBV_LINK_LAYER_ETHERNET = 1,
    IBV_LINK_LAYER_THUNDERBOLT = 100,
};

enum ibv_wc_status {
    IBV_WC_SUCCESS = 0,
    IBV_WC_LOC_LEN_ERR = 1,
    IBV_WC_LOC_PROT_ERR = 4,
    IBV_WC_LOC_OPER_ERR = 5,
    IBV_WC_GENERAL_ERR = 9,
    IBV_WR_FLUSH_ERR = 99,
};

enum ibv_wc_opcode {
    IBV_WC_RECV = 1 << 4,
    IBV_WC_SEND = 1 << 5,
    IBV_WC_RDMA_READ = 1 << 6,
    IBV_WC_RDMA_WRITE = 1 << 7,
};

enum ibv_gid_type {
    IBV_GID_TYPE_ROCE_V1 = 0,
    IBV_GID_TYPE_ROCE_V2 = 1,
    IBV_GID_TYPE_IB_GID = 2,
};

union ibv_gid {
    uint8_t raw[16];
    struct {
        uint8_t subnet_prefix[8];
        uint8_t interface_id[8];
    } global;
};

struct ibv_gid_entry {
    union ibv_gid gid;
    enum ibv_gid_type gid_type;
    struct ibv_device *device;
    uint32_t port_num;
};

struct ibv_wc {
    uint64_t wr_id;
    enum ibv_wc_status status;
    enum ibv_wc_opcode opcode;
    uint32_t byte_len;
    uint32_t vendor_err;
};

struct ibv_device {
    const char *name;
    struct ibv_context *context;
};

struct ibv_device_attr {
    uint16_t vendor_id;
    uint16_t device_id;
    int max_qp_wr;
    int max_sge;
    int max_cqe;
    unsigned long long max_mr_size;
};

struct ibv_port_attr {
    enum ibv_port_state state;
    enum ibv_mtu active_mtu;
    enum ibv_mtu mtu;
    uint8_t gid_tbl_len;
    uint16_t lid;
    enum ibv_link_layer link_layer;
    uint8_t active_width;
    uint8_t active_speed;
};

struct ibv_cq;
struct ibv_qp;
struct ibv_send_wr;
struct ibv_recv_wr;
struct ibv_pd;
struct ibv_comp_channel;
struct ibv_context_ops {
    int (*post_recv)(struct ibv_qp *qp, struct ibv_recv_wr *wr,
                     struct ibv_recv_wr **bad);
    int (*post_send)(struct ibv_qp *qp, struct ibv_send_wr *wr,
                     struct ibv_send_wr **bad);
    int (*poll_cq)(struct ibv_cq *cq, int num_entries, struct ibv_wc *wc);
    void *reserved[8];
};

struct ibv_context {
    struct ibv_device *device;
    struct ibv_context_ops ops;
    void *reserved[8];
};

struct ibv_cq {
    struct ibv_context *context;
    void *cq_context;
    int cqe;
    void *reserved[4];
};

struct ibv_qp {
    struct ibv_context *context;
    void *qp_context;
    uint32_t qp_num;
    void *reserved[4];
};

struct ibv_mr {
    uint32_t lkey;
    uint32_t rkey;
    void *addr;
    size_t length;
};

struct ibv_qp_cap {
    uint32_t max_send_wr;
    uint32_t max_recv_wr;
    uint32_t max_send_sge;
    uint32_t max_recv_sge;
    uint32_t max_inline_data;
};

struct ibv_qp_init_attr {
    void *qp_context;
    enum ibv_qp_type qp_type;
    struct ibv_cq *send_cq;
    struct ibv_cq *recv_cq;
    struct ibv_qp_cap cap;
};

struct ibv_global_route {
    union ibv_gid dgid;
    uint32_t flow_label;
    uint8_t sgid_index;
    uint8_t hop_limit;
    uint8_t traffic_class;
};

struct ibv_ah_attr {
    uint16_t dlid;
    uint8_t port_num;
    uint8_t is_global;
    struct ibv_global_route grh;
};

struct ibv_qp_attr {
    enum ibv_qp_state qp_state;
    uint8_t pkey_index;
    uint8_t port_num;
    int qp_access_flags;
    enum ibv_mtu path_mtu;
    uint8_t max_dest_rd_atomic;
    uint8_t min_rnr_timer;
    uint32_t dest_qp_num;
    uint32_t rq_psn;
    uint32_t sq_psn;
    uint8_t timeout;
    uint8_t retry_cnt;
    uint8_t rnr_retry;
    uint8_t max_rd_atomic;
    struct ibv_ah_attr ah_attr;
};

struct ibv_sge {
    uintptr_t addr;
    uint32_t length;
    uint32_t lkey;
};

struct ibv_recv_wr {
    uint64_t wr_id;
    struct ibv_sge *sg_list;
    int num_sge;
    struct ibv_recv_wr *next;
};

struct ibv_send_wr {
    uint64_t wr_id;
    struct ibv_sge *sg_list;
    int num_sge;
    enum ibv_wr_opcode opcode;
    enum ibv_send_flags send_flags;
    struct ibv_send_wr *next;
};

static inline int ibv_post_recv(struct ibv_qp *qp, struct ibv_recv_wr *wr,
                                struct ibv_recv_wr **bad)
{
    return qp->context->ops.post_recv(qp, wr, bad);
}

static inline int ibv_post_send(struct ibv_qp *qp, struct ibv_send_wr *wr,
                                struct ibv_send_wr **bad)
{
    return qp->context->ops.post_send(qp, wr, bad);
}

static inline int ibv_poll_cq(struct ibv_cq *cq, int num_entries,
                              struct ibv_wc *wc)
{
    return cq->context->ops.poll_cq(cq, num_entries, wc);
}

#ifdef __cplusplus
}
#endif

#endif

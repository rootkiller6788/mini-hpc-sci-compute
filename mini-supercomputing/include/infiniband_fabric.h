#ifndef INFINIBAND_FABRIC_H
#define INFINIBAND_FABRIC_H

#include <stdint.h>
#include <stdbool.h>

#define IB_MAX_DEVICES        8
#define IB_MAX_PORTS          4
#define IB_MAX_QPS         1024
#define IB_MAX_CQS          256
#define IB_MAX_MRS          512
#define IB_MAX_SGE            8
#define IB_MAX_WR_SIZE      256
#define IB_LID_MASK       0xFFFF
#define IB_GID_LEN           16
#define IB_MAX_GUIDS        128

typedef enum {
    IB_SPEED_SDR =    2,
    IB_SPEED_DDR =    5,
    IB_SPEED_QDR =   10,
    IB_SPEED_FDR =   14,
    IB_SPEED_EDR =   25,
    IB_SPEED_HDR =   50,
    IB_SPEED_NDR =  100,
    IB_SPEED_XDR =  200,
    IB_SPEED_GDR =  400
} ib_speed_t;

typedef enum {
    IB_PORT_DOWN,
    IB_PORT_INIT,
    IB_PORT_ARMED,
    IB_PORT_ACTIVE,
    IB_PORT_ACTIVE_DEFER
} ib_port_state_t;

typedef enum {
    IB_QPS_RESET,
    IB_QPS_INIT,
    IB_QPS_RTR,
    IB_QPS_RTS,
    IB_QPS_SQD,
    IB_QPS_SQE,
    IB_QPS_ERR
} ib_qp_state_t;

typedef enum {
    IB_QPT_RC,
    IB_QPT_UC,
    IB_QPT_UD,
    IB_QPT_RAW_PACKET,
    IB_QPT_XRC_SEND,
    IB_QPT_XRC_RECV
} ib_qp_type_t;

typedef enum {
    IB_MTU_256  =  256,
    IB_MTU_512  =  512,
    IB_MTU_1024 = 1024,
    IB_MTU_2048 = 2048,
    IB_MTU_4096 = 4096
} ib_mtu_t;

typedef enum {
    IBV_WR_SEND,
    IBV_WR_SEND_WITH_IMM,
    IBV_WR_RDMA_WRITE,
    IBV_WR_RDMA_WRITE_WITH_IMM,
    IBV_WR_RDMA_READ,
    IBV_WR_ATOMIC_CMP_AND_SWP,
    IBV_WR_ATOMIC_FETCH_AND_ADD,
    IBV_WR_BIND_MW,
    IBV_WR_SEND_WITH_INV,
    IBV_WR_SHARP_REDUCE
} ibv_wr_opcode_t;

typedef enum {
    IBV_CQ_OK,
    IBV_CQ_EMPTY,
    IBV_CQ_ERROR
} ibv_cq_status_t;

typedef enum {
    IBV_ACCESS_LOCAL_WRITE   = 1 << 0,
    IBV_ACCESS_REMOTE_WRITE  = 1 << 1,
    IBV_ACCESS_REMOTE_READ   = 1 << 2,
    IBV_ACCESS_REMOTE_ATOMIC = 1 << 3,
    IBV_ACCESS_MW_BIND       = 1 << 4,
    IBV_ACCESS_ZERO_BASED    = 1 << 5,
    IBV_ACCESS_ON_DEMAND     = 1 << 6,
    IBV_ACCESS_RELAXED       = 1 << 7
} ibv_access_flags_t;

typedef struct {
    uint64_t    addr;
    uint32_t    length;
    uint32_t    lkey;
} ibv_sge_t;

typedef struct {
    uint64_t        wr_id;
    ibv_sge_t       sg_list[IB_MAX_SGE];
    uint32_t        num_sge;
    ibv_wr_opcode_t opcode;
    uint32_t        send_flags;
    union {
        struct {
            uint64_t remote_addr;
            uint32_t rkey;
            uint32_t immediate_data;
        } rdma;
        struct {
            uint64_t remote_addr;
            uint64_t compare_add;
            uint64_t swap;
            uint32_t rkey;
        } atomic;
    } wr;
    uint32_t        imm_data;
    uint32_t        inval_rkey;
    uint64_t        sharp_tree_id;
} ibv_send_wr_t;

typedef struct {
    uint64_t    wr_id;
    ibv_sge_t   sg_list[IB_MAX_SGE];
    uint32_t    num_sge;
    uint64_t    sharp_tree_id;
} ibv_recv_wr_t;

typedef struct {
    uint64_t        wr_id;
    uint64_t        vendor_err;
    uint32_t        byte_len;
    uint32_t        imm_data;
    uint32_t        qp_num;
    uint32_t        src_qp;
    uint32_t        wc_flags;
    uint16_t        slid;
    uint16_t        dlid_path_bits;
    uint8_t         sl;
    uint8_t         port_num;
} ibv_wc_t;

typedef struct {
    uint64_t addr;
    uint32_t length;
    uint32_t lkey;
    uint32_t rkey;
    void    *buf;
    bool     is_registered;
} ibv_mr_t;

typedef struct {
    uint32_t                qp_num;
    ib_qp_state_t           state;
    ib_qp_type_t            type;
    uint32_t                send_queue_size;
    uint32_t                recv_queue_size;
    uint32_t                max_send_wr;
    uint32_t                max_recv_wr;
    uint32_t                max_send_sge;
    uint32_t                max_recv_sge;
    ibv_send_wr_t           send_queue[1024];
    uint32_t                send_head;
    uint32_t                send_tail;
    ibv_recv_wr_t           recv_queue[1024];
    uint32_t                recv_head;
    uint32_t                recv_tail;
    uint32_t                cq_handle;
    uint32_t                port_num;
    uint16_t                pkey_index;
    uint32_t                dest_qp_num;
    uint16_t                dest_lid;
    uint8_t                 dest_gid[IB_GID_LEN];
    uint32_t                path_mtu;
    uint32_t                rq_psn;
    uint32_t                sq_psn;
    uint32_t                timeout;
    uint32_t                retry_cnt;
    uint32_t                rnr_retry;
    uint32_t                min_rnr_timer;
    bool                    connected;
} ibv_qp_t;

typedef struct {
    uint32_t    cq_handle;
    uint32_t    cqe_count;
    ibv_wc_t    completion_queue[4096];
    uint32_t    head;
    uint32_t    tail;
    uint32_t    count;
} ibv_cq_t;

typedef struct {
    uint64_t        device_id;
    char            name[32];
    char            firmware[32];
    uint64_t        guid;
    uint16_t        lid;
    uint16_t        sm_lid;
    ib_port_state_t port_state;
    ib_speed_t      active_speed;
    uint32_t        active_width;
    ib_mtu_t        active_mtu;
    bool            port_active;
    uint32_t        max_qp;
    uint32_t        max_cq;
    uint32_t        max_mr;
    uint32_t        max_pd;
    bool            sharp_capable;
} ibv_device_t;

typedef enum {
    SHARP_OP_SUM,
    SHARP_OP_MIN,
    SHARP_OP_MAX,
    SHARP_OP_PROD,
    SHARP_OP_LOR,
    SHARP_OP_LAND,
    SHARP_OP_BOR,
    SHARP_OP_BAND
} sharp_reduce_op_t;

typedef struct {
    uint64_t            tree_id;
    sharp_reduce_op_t   op;
    uint64_t            data_type;
    uint64_t            data_count;
    uint32_t            agg_node_count;
    bool                active;
    double              reduce_time_us;
} sharp_tree_t;

typedef struct {
    ibv_device_t    devices[IB_MAX_DEVICES];
    uint32_t        device_count;
    ibv_qp_t        qps[IB_MAX_QPS];
    uint32_t        qp_count;
    ibv_cq_t        cqs[IB_MAX_CQS];
    uint32_t        cq_count;
    ibv_mr_t        mrs[IB_MAX_MRS];
    uint32_t        mr_count;
    sharp_tree_t    sharp_trees[64];
    uint32_t        sharp_tree_count;
    uint16_t        subnet_prefix;
    bool            sm_active;
} ib_fabric_t;

void    ib_fabric_init(ib_fabric_t *fabric);
bool    ib_device_open(ib_fabric_t *fabric, uint32_t idx);
bool    ib_port_up(ibv_device_t *dev, uint8_t port);
bool    ib_create_qp(ib_fabric_t *fabric, uint32_t dev_idx, ib_qp_type_t type,
                     uint32_t send_wr, uint32_t recv_wr, uint32_t *qp_idx);
bool    ib_modify_qp_to_init(ibv_qp_t *qp, uint32_t port);
bool    ib_modify_qp_to_rtr(ibv_qp_t *qp, uint32_t dest_qp, uint16_t dest_lid,
                            uint32_t path_mtu, uint32_t rq_psn);
bool    ib_modify_qp_to_rts(ibv_qp_t *qp, uint32_t sq_psn);
bool    ib_connect_rc(ib_fabric_t *fabric, uint32_t qp_idx, uint32_t dest_qp_idx);
bool    ib_create_cq(ib_fabric_t *fabric, uint32_t cqe, uint32_t *cq_idx);
bool    ib_reg_mr(ib_fabric_t *fabric, void *buf, uint64_t length,
                  uint32_t access, uint32_t *mr_idx);
bool    ib_post_send(ib_fabric_t *fabric, uint32_t qp_idx, ibv_send_wr_t *wr);
bool    ib_post_recv(ib_fabric_t *fabric, uint32_t qp_idx, ibv_recv_wr_t *wr);
bool    ib_poll_cq(ib_fabric_t *fabric, uint32_t cq_idx, ibv_wc_t *wc);
void    ib_subnet_scan(ib_fabric_t *fabric);
bool    ib_sharp_create_tree(ib_fabric_t *fabric, sharp_reduce_op_t op,
                             uint32_t agg_count, uint64_t *tree_id);
bool    ib_sharp_reduce(ib_fabric_t *fabric, uint64_t tree_id,
                        const void *input, void *output, uint64_t count);
void    ib_print_device_info(const ibv_device_t *dev);
void    ib_print_qp_info(const ibv_qp_t *qp);
void    ib_print_fabric_summary(const ib_fabric_t *fabric);
double  ib_bandwidth_gbps(ib_speed_t speed, uint32_t width);
void    ib_simulate_rdma_transfer(const ib_fabric_t *fabric, uint64_t bytes,
                                  double *latency_us, double *bw_gbps);

#endif

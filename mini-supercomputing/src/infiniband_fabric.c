#include "infiniband_fabric.h"
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>

void ib_fabric_init(ib_fabric_t *fabric)
{
    if (!fabric) return;
    memset(fabric, 0, sizeof(ib_fabric_t));
    fabric->subnet_prefix = 0xFE80;
    for (uint32_t i = 0; i < IB_MAX_DEVICES; i++) {
        snprintf(fabric->devices[i].name, sizeof(fabric->devices[i].name),
                 "mlx5_%u", i);
        snprintf(fabric->devices[i].firmware, sizeof(fabric->devices[i].firmware),
                 "20.32.1010");
        fabric->devices[i].guid = 0x0002C90300000001ULL + i;
        fabric->devices[i].lid = (uint16_t)(1 + i);
        fabric->devices[i].max_qp = IB_MAX_QPS;
        fabric->devices[i].max_cq = IB_MAX_CQS;
        fabric->devices[i].max_mr = IB_MAX_MRS;
        fabric->devices[i].max_pd = 16;
        fabric->devices[i].sharp_capable = (i == 0);
    }
    fabric->device_count = 1;
}

bool ib_device_open(ib_fabric_t *fabric, uint32_t idx)
{
    if (!fabric || idx >= fabric->device_count || idx >= IB_MAX_DEVICES)
        return false;
    ibv_device_t *dev = &fabric->devices[idx];
    dev->port_state = IB_PORT_DOWN;
    dev->device_id = 0x4119;
    printf("[ib] Opened device %s (guid=0x%llX)\n", dev->name,
           (unsigned long long)dev->guid);
    return true;
}

bool ib_port_up(ibv_device_t *dev, uint8_t port)
{
    if (!dev || port >= IB_MAX_PORTS) return false;
    dev->port_state = IB_PORT_ACTIVE;
    dev->active_speed = IB_SPEED_HDR;
    dev->active_width = 4;
    dev->active_mtu = IB_MTU_4096;
    dev->port_active = true;
    dev->lid = 0x0001;
    dev->sm_lid = 0x0000;
    (void)port;
    printf("[ib] Port up: speed=%d Gbps width=%dx mtu=%d\n",
           (int)dev->active_speed, (int)dev->active_width, (int)dev->active_mtu);
    return true;
}

bool ib_create_qp(ib_fabric_t *fabric, uint32_t dev_idx, ib_qp_type_t type,
                  uint32_t send_wr, uint32_t recv_wr, uint32_t *qp_idx)
{
    if (!fabric || dev_idx >= fabric->device_count ||
        fabric->qp_count >= IB_MAX_QPS) return false;
    ibv_qp_t *qp = &fabric->qps[fabric->qp_count];
    memset(qp, 0, sizeof(ibv_qp_t));
    qp->qp_num = fabric->qp_count + 1;
    qp->state = IB_QPS_RESET;
    qp->type = type;
    qp->send_queue_size = send_wr;
    qp->recv_queue_size = recv_wr;
    qp->max_send_wr = send_wr;
    qp->max_recv_wr = recv_wr;
    qp->max_send_sge = IB_MAX_SGE;
    qp->max_recv_sge = IB_MAX_SGE;
    qp->port_num = 1;
    qp->pkey_index = 0;
    qp->path_mtu = IB_MTU_4096;
    qp->rq_psn = 0;
    qp->sq_psn = 0;
    qp->timeout = 14;
    qp->retry_cnt = 7;
    qp->rnr_retry = 7;
    qp->min_rnr_timer = 12;
    qp->connected = false;
    if (qp_idx) *qp_idx = fabric->qp_count;
    fabric->qp_count++;
    printf("[ib] Created QP #%u (type=%d sq=%u rq=%u)\n",
           qp->qp_num, (int)type, send_wr, recv_wr);
    return true;
}

bool ib_modify_qp_to_init(ibv_qp_t *qp, uint32_t port)
{
    if (!qp || qp->state != IB_QPS_RESET) return false;
    qp->state = IB_QPS_INIT;
    qp->port_num = port;
    printf("[ib] QP #%u -> INIT (port %u)\n", qp->qp_num, port);
    return true;
}

bool ib_modify_qp_to_rtr(ibv_qp_t *qp, uint32_t dest_qp, uint16_t dest_lid,
                          uint32_t path_mtu, uint32_t rq_psn)
{
    if (!qp || qp->state != IB_QPS_INIT) return false;
    qp->state = IB_QPS_RTR;
    qp->dest_qp_num = dest_qp;
    qp->dest_lid = dest_lid;
    qp->path_mtu = path_mtu;
    qp->rq_psn = rq_psn;
    printf("[ib] QP #%u -> RTR (dest_qp=%u, dest_lid=0x%04X)\n",
           qp->qp_num, dest_qp, dest_lid);
    return true;
}

bool ib_modify_qp_to_rts(ibv_qp_t *qp, uint32_t sq_psn)
{
    if (!qp || qp->state != IB_QPS_RTR) return false;
    qp->state = IB_QPS_RTS;
    qp->sq_psn = sq_psn;
    printf("[ib] QP #%u -> RTS\n", qp->qp_num);
    return true;
}

bool ib_connect_rc(ib_fabric_t *fabric, uint32_t qp_idx, uint32_t dest_qp_idx)
{
    if (!fabric || qp_idx >= fabric->qp_count ||
        dest_qp_idx >= fabric->qp_count) return false;
    ibv_qp_t *local = &fabric->qps[qp_idx];
    ibv_qp_t *remote = &fabric->qps[dest_qp_idx];
    if (local->state != IB_QPS_RESET || remote->state != IB_QPS_RESET)
        return false;
    ib_modify_qp_to_init(local, 1);
    ib_modify_qp_to_init(remote, 1);
    ib_modify_qp_to_rtr(local, remote->qp_num, remote->dest_lid ? remote->dest_lid : 1,
                         IB_MTU_4096, 0x1000);
    ib_modify_qp_to_rtr(remote, local->qp_num, local->dest_lid ? local->dest_lid : 1,
                         IB_MTU_4096, 0x2000);
    ib_modify_qp_to_rts(local, 0x1000);
    ib_modify_qp_to_rts(remote, 0x2000);
    local->connected = true;
    remote->connected = true;
    printf("[ib] RC connected: QP#%u <-> QP#%u\n",
           local->qp_num, remote->qp_num);
    return true;
}

bool ib_create_cq(ib_fabric_t *fabric, uint32_t cqe, uint32_t *cq_idx)
{
    if (!fabric || fabric->cq_count >= IB_MAX_CQS) return false;
    ibv_cq_t *cq = &fabric->cqs[fabric->cq_count];
    memset(cq, 0, sizeof(ibv_cq_t));
    cq->cq_handle = fabric->cq_count + 1;
    cq->cqe_count = cqe > 4096 ? 4096 : cqe;
    if (cq_idx) *cq_idx = fabric->cq_count;
    fabric->cq_count++;
    return true;
}

bool ib_reg_mr(ib_fabric_t *fabric, void *buf, uint64_t length,
               uint32_t access, uint32_t *mr_idx)
{
    if (!fabric || !buf || fabric->mr_count >= IB_MAX_MRS) return false;
    ibv_mr_t *mr = &fabric->mrs[fabric->mr_count];
    mr->addr = (uint64_t)(uintptr_t)buf;
    mr->length = (uint32_t)(length > 0xFFFFFFFF ? 0xFFFFFFFF : length);
    mr->lkey = (uint32_t)(fabric->mr_count + 0x1000);
    mr->rkey = mr->lkey;
    mr->buf = buf;
    mr->is_registered = true;
    if (mr_idx) *mr_idx = fabric->mr_count;
    fabric->mr_count++;
    (void)access;
    return true;
}

bool ib_post_send(ib_fabric_t *fabric, uint32_t qp_idx, ibv_send_wr_t *wr)
{
    if (!fabric || !wr || qp_idx >= fabric->qp_count) return false;
    ibv_qp_t *qp = &fabric->qps[qp_idx];
    if (qp->state != IB_QPS_RTS) return false;
    qp->send_queue[qp->send_tail % qp->send_queue_size] = *wr;
    qp->send_tail++;
    return true;
}

bool ib_post_recv(ib_fabric_t *fabric, uint32_t qp_idx, ibv_recv_wr_t *wr)
{
    if (!fabric || !wr || qp_idx >= fabric->qp_count) return false;
    ibv_qp_t *qp = &fabric->qps[qp_idx];
    qp->recv_queue[qp->recv_tail % qp->recv_queue_size] = *wr;
    qp->recv_tail++;
    return true;
}

bool ib_poll_cq(ib_fabric_t *fabric, uint32_t cq_idx, ibv_wc_t *wc)
{
    if (!fabric || !wc || cq_idx >= fabric->cq_count) return false;
    ibv_cq_t *cq = &fabric->cqs[cq_idx];
    if (cq->count == 0) return false;
    *wc = cq->completion_queue[cq->head % cq->cqe_count];
    cq->head++;
    cq->count--;
    return true;
}

void ib_subnet_scan(ib_fabric_t *fabric)
{
    if (!fabric) return;
    printf("=== IB Subnet Scan ===\n");
    printf("  Subnet prefix: 0x%04X\n", fabric->subnet_prefix);
    for (uint32_t i = 0; i < fabric->device_count; i++) {
        ibv_device_t *dev = &fabric->devices[i];
        printf("  %s: LID=0x%04X GUID=0x%016llX state=%s speed=%dG\n",
               dev->name, dev->lid, (unsigned long long)dev->guid,
               dev->port_active ? "ACTIVE" : "DOWN",
               (int)dev->active_speed);
    }
    if (fabric->sm_active) printf("  SM: ACTIVE\n");
    else printf("  SM: INACTIVE\n");
}

bool ib_sharp_create_tree(ib_fabric_t *fabric, sharp_reduce_op_t op,
                           uint32_t agg_count, uint64_t *tree_id)
{
    if (!fabric || fabric->sharp_tree_count >= 64) return false;
    sharp_tree_t *tree = &fabric->sharp_trees[fabric->sharp_tree_count];
    tree->tree_id = fabric->sharp_tree_count;
    tree->op = op;
    tree->agg_node_count = agg_count;
    tree->active = true;
    tree->reduce_time_us = agg_count * 0.05;
    if (tree_id) *tree_id = tree->tree_id;
    fabric->sharp_tree_count++;
    printf("[sharp] Created tree #%llu (agg=%u)\n",
           (unsigned long long)tree->tree_id, agg_count);
    return true;
}

bool ib_sharp_reduce(ib_fabric_t *fabric, uint64_t tree_id,
                      const void *input, void *output, uint64_t count)
{
    if (!fabric || !input || !output || tree_id >= fabric->sharp_tree_count)
        return false;
    sharp_tree_t *tree = &fabric->sharp_trees[tree_id];
    if (!tree->active) return false;
    double *d_out = (double *)output;
    const double *d_in = (const double *)input;
    double acc = 0.0;
    for (uint64_t i = 0; i < count && i < tree->data_count; i++)
        acc += d_in[i];
    *d_out = acc;
    printf("[sharp] Tree #%llu reduce complete (time=%.1f us)\n",
           (unsigned long long)tree_id, tree->reduce_time_us);
    return true;
}

void ib_print_device_info(const ibv_device_t *dev)
{
    if (!dev) return;
    printf("Device: %s  Firmware: %s\n", dev->name, dev->firmware);
    printf("  GUID: 0x%016llX  LID: 0x%04X\n",
           (unsigned long long)dev->guid, dev->lid);
    printf("  Speed: %d Gbps x%d  MTU: %d\n",
           (int)dev->active_speed, (int)dev->active_width,
           (int)dev->active_mtu);
    printf("  SHARP: %s  Port: %s\n",
           dev->sharp_capable ? "yes" : "no",
           dev->port_active ? "ACTIVE" : "DOWN");
}

void ib_print_qp_info(const ibv_qp_t *qp)
{
    if (!qp) return;
    const char *qp_type_names[] = {"RC","UC","UD","RAW","XRC_SEND","XRC_RECV"};
    const char *qp_state_names[] = {"RESET","INIT","RTR","RTS","SQD","SQE","ERR"};
    printf("QP #%u: type=%s state=%s connected=%s\n",
           qp->qp_num,
           qp_type_names[qp->type < 6 ? qp->type : 0],
           qp_state_names[qp->state < 7 ? qp->state : 6],
           qp->connected ? "yes" : "no");
    printf("  SQ: %u/%u  RQ: %u/%u  MTU: %u\n",
           qp->send_queue_size, qp->max_send_wr,
           qp->recv_queue_size, qp->max_recv_wr,
           (unsigned int)qp->path_mtu);
}

void ib_print_fabric_summary(const ib_fabric_t *fabric)
{
    if (!fabric) return;
    printf("=== IB Fabric Summary ===\n");
    printf("  Devices: %u  QPs: %u  CQs: %u  MRs: %u\n",
           fabric->device_count, fabric->qp_count,
           fabric->cq_count, fabric->mr_count);
    printf("  SHARP Trees: %u\n", fabric->sharp_tree_count);
}

double ib_bandwidth_gbps(ib_speed_t speed, uint32_t width)
{
    double base = 0.0;
    switch (speed) {
    case IB_SPEED_SDR: base = 2.5;  break;
    case IB_SPEED_DDR: base = 5.0;  break;
    case IB_SPEED_QDR: base = 10.0; break;
    case IB_SPEED_FDR: base = 14.0625; break;
    case IB_SPEED_EDR: base = 25.78125; break;
    case IB_SPEED_HDR: base = 50.0; break;
    case IB_SPEED_NDR: base = 100.0; break;
    case IB_SPEED_XDR: base = 200.0; break;
    case IB_SPEED_GDR: base = 400.0; break;
    default: base = 1.0; break;
    }
    return base * (double)(width > 0 ? width : 1);
}

void ib_simulate_rdma_transfer(const ib_fabric_t *fabric, uint64_t bytes,
                                double *latency_us, double *bw_gbps)
{
    if (!fabric) return;
    double speed = IB_SPEED_HDR;
    if (fabric->device_count > 0)
        speed = (double)fabric->devices[0].active_speed;
    double effective_bw = speed * 4.0 * 0.90;
    double wire_time_us = ((double)bytes * 8.0) / (effective_bw * 1e9) * 1e6;
    double base_latency = 1.2;
    double total_latency = base_latency + wire_time_us;
    if (latency_us) *latency_us = total_latency;
    if (bw_gbps) *bw_gbps = effective_bw;
}

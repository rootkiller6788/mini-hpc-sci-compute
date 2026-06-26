#include "infiniband_fabric.h"
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>

static void demo_rc_connection(ib_fabric_t *fabric);
static void demo_rdma_operations(ib_fabric_t *fabric);
static void demo_device_scan(ib_fabric_t *fabric);
static void demo_sharp_reduction(ib_fabric_t *fabric);
static void demo_bandwidth_analysis(void);
static void demo_fabric_scaling(void);

#define RDMA_BUFFER_SIZE (1024 * 1024)
#define ALIGN_UP(x, a) (((uint64_t)(x) + (a) - 1) & ~((a) - 1))

static char source_buf[RDMA_BUFFER_SIZE + 4096];
static char dest_buf[RDMA_BUFFER_SIZE + 4096];

int main(void)
{
    printf("\n");
    printf("  mini-supercomputing -- InfiniBand Fabric Demo\n");
    printf("  ===============================================\n\n");

    ib_fabric_t fabric;
    ib_fabric_init(&fabric);
    fabric.device_count = 3;

    for (uint32_t i = 1; i < 3; i++) {
        snprintf(fabric.devices[i].name, sizeof(fabric.devices[i].name),
                 "mlx5_%u", i);
        fabric.devices[i].guid = 0x0002C90300000002ULL + i;
        fabric.devices[i].lid = (uint16_t)(2 + i);
    }

    demo_device_scan(&fabric);

    demo_rc_connection(&fabric);

    demo_rdma_operations(&fabric);

    demo_sharp_reduction(&fabric);

    demo_bandwidth_analysis();

    demo_fabric_scaling();

    printf("\n  InfiniBand fabric demo complete.\n\n");
    return 0;
}

static void demo_device_scan(ib_fabric_t *fabric)
{
    printf("--- IB Device Discovery ---\n\n");
    for (uint32_t i = 0; i < fabric->device_count; i++) {
        ib_device_open(fabric, i);
        ib_port_up(&fabric->devices[i], 1);
        ib_print_device_info(&fabric->devices[i]);
        printf("\n");
    }
    fabric->sm_active = true;
    ib_subnet_scan(fabric);
    printf("\n");
}

static void demo_rc_connection(ib_fabric_t *fabric)
{
    printf("--- RC Connection Setup ---\n\n");

    uint32_t qp_a, qp_b;
    ib_create_qp(fabric, 0, IB_QPT_RC, 256, 256, &qp_a);
    ib_create_qp(fabric, 0, IB_QPT_RC, 256, 256, &qp_b);

    ibv_qp_t *local = &fabric->qps[qp_a];
    ibv_qp_t *remote = &fabric->qps[qp_b];

    ib_modify_qp_to_init(local, 1);
    ib_modify_qp_to_init(remote, 1);

    ib_modify_qp_to_rtr(local, remote->qp_num, 0x0001, IB_MTU_4096, 0x1000);
    ib_modify_qp_to_rtr(remote, local->qp_num, 0x0002, IB_MTU_4096, 0x2000);

    ib_modify_qp_to_rts(local, 0x1000);
    ib_modify_qp_to_rts(remote, 0x2000);
    local->connected = true;
    remote->connected = true;

    printf("  RC connected: QP#%u (LID=0x0001) <--> QP#%u (LID=0x0002)\n",
           local->qp_num, remote->qp_num);
    ib_print_qp_info(local);
    ib_print_qp_info(remote);

    uint32_t cq_idx;
    ib_create_cq(fabric, 256, &cq_idx);
    local->cq_handle = cq_idx;
    remote->cq_handle = cq_idx;
    printf("\n  Created CQ #%u (256 entries)\n\n", cq_idx + 1);
}

static void demo_rdma_operations(ib_fabric_t *fabric)
{
    printf("--- RDMA Operations Simulation ---\n\n");

    void *aligned_src = (void *)ALIGN_UP((uintptr_t)source_buf, 4096);
    void *aligned_dst = (void *)ALIGN_UP((uintptr_t)dest_buf, 4096);
    memset(aligned_src, 0xAB, RDMA_BUFFER_SIZE);
    memset(aligned_dst, 0x00, RDMA_BUFFER_SIZE);

    uint32_t mr_src, mr_dst;
    ib_reg_mr(fabric, aligned_src, RDMA_BUFFER_SIZE,
              IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ, &mr_src);
    ib_reg_mr(fabric, aligned_dst, RDMA_BUFFER_SIZE,
              IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE, &mr_dst);

    ibv_mr_t *src_mr = &fabric->mrs[mr_src];
    ibv_mr_t *dst_mr = &fabric->mrs[mr_dst];
    printf("  Registered MR src (lkey=0x%08X) dst (lkey=0x%08X)\n",
           src_mr->lkey, dst_mr->lkey);

    uint32_t qp0 = 0, qp1 = 1;
    if (fabric->qp_count >= 2) {
        ibv_send_wr_t wr;
        memset(&wr, 0, sizeof(wr));

        wr.wr_id = 0x100;
        wr.opcode = IBV_WR_RDMA_WRITE;
        wr.sg_list[0].addr = src_mr->addr;
        wr.sg_list[0].length = 65536;
        wr.sg_list[0].lkey = src_mr->lkey;
        wr.num_sge = 1;
        wr.wr.rdma.remote_addr = dst_mr->addr;
        wr.wr.rdma.rkey = dst_mr->rkey;
        wr.send_flags = 1;
        ib_post_send(fabric, qp0, &wr);

        wr.wr_id = 0x101;
        wr.opcode = IBV_WR_RDMA_READ;
        wr.sg_list[0].addr = src_mr->addr + 65536;
        wr.sg_list[0].length = 32768;
        wr.sg_list[0].lkey = src_mr->lkey;
        wr.num_sge = 1;
        wr.wr.rdma.remote_addr = dst_mr->addr + 65536;
        wr.wr.rdma.rkey = dst_mr->rkey;
        ib_post_send(fabric, qp0, &wr);

        wr.wr_id = 0x102;
        wr.opcode = IBV_WR_SEND;
        wr.sg_list[0].addr = src_mr->addr + 65536;
        wr.sg_list[0].length = 4096;
        wr.sg_list[0].lkey = src_mr->lkey;
        wr.num_sge = 1;
        wr.imm_data = 0xFFEE;
        wr.send_flags = 1;
        ib_post_send(fabric, qp1, &wr);

        printf("\n  Posted 3 work requests:\n");
        printf("    WR#0x100: RDMA_WRITE 64 KiB (one-sided)\n");
        printf("    WR#0x101: RDMA_READ  32 KiB (one-sided)\n");
        printf("    WR#0x102: SEND        4 KiB (two-sided, imm=0x%04X)\n\n", 0xFFEE);
    }

    printf("--- Simulated I/O Transfer Benchmark ---\n\n");
    struct {
        uint64_t size;
        const char *label;
    } transfers[] = {
        {        4096, "4 KiB message"    },
        {      131072, "128 KiB message"  },
        {     1048576, "1 MiB transfer"   },
        {    16777216, "16 MiB transfer"  },
        {   134217728, "128 MiB RDMA"     },
        {  1073741824, "1 GiB bulk"       },
        {         0, NULL }
    };

    for (int t = 0; transfers[t].label; t++) {
        double lat, bw;
        ib_simulate_rdma_transfer(fabric, transfers[t].size, &lat, &bw);
        printf("  %-18s  latency=%8.2f us  BW=%.1f Gbps  effective=%.1f GiB/s\n",
               transfers[t].label, lat, bw, bw / 8.0);
    }
    printf("\n");
}

static void demo_sharp_reduction(ib_fabric_t *fabric)
{
    printf("--- SHARP In-Network Reduction ---\n\n");

    uint64_t tree_ids[3];
    sharp_reduce_op_t ops[] = { SHARP_OP_SUM, SHARP_OP_MAX, SHARP_OP_MIN };
    const char *op_names[] = { "SUM", "MAX", "MIN" };

    for (int i = 0; i < 3; i++) {
        ib_sharp_create_tree(fabric, ops[i], 16, &tree_ids[i]);
        printf("  Created SHARP tree #%llu (op=%s, agg=16)\n",
               (unsigned long long)tree_ids[i], op_names[i]);

        double input_data[16], output = 0.0;
        for (int j = 0; j < 16; j++) input_data[j] = (double)(j + 1);
        ib_sharp_reduce(fabric, tree_ids[i], input_data, &output, 16);
        printf("  Result: %s of [1..16] = %.1f\n\n", op_names[i], output);
    }

    uint64_t scaling_tree;
    ib_sharp_create_tree(fabric, SHARP_OP_SUM, 32, &scaling_tree);

    printf("--- Allreduce Scaling Estimate (SHARP) ---\n\n");
    printf("  Nodes  |  Data Size    |  Latency (us)  |  Description\n");
    printf("  ------ |  -----------  |  ------------  |  -----------\n");
    double data_sizes[] = { 1e3, 1e6, 1e9 };
    const char *ds_labels[] = { "1 KB", "1 MB", "1 GB" };
    int node_counts[] = { 8, 64, 512, 4096 };
    for (int nc = 0; nc < 4; nc++) {
        for (int ds = 0; ds < 3; ds++) {
            double tree_lat = log2((double)node_counts[nc]) * 0.05;
            double data_lat = data_sizes[ds] / (200.0 * 1e9) * 1e6;
            double total = tree_lat + data_lat;
            printf("  %-6d |  %-12s |  %-14.2f |  %s allreduce\n",
                   node_counts[nc], ds_labels[ds], total,
                   ds == 2 ? "large" : ds == 1 ? "medium" : "small");
        }
    }
    printf("\n");
}

static void demo_bandwidth_analysis(void)
{
    printf("--- InfiniBand Speed Grades ---\n\n");
    ib_speed_t speeds[] = {
        IB_SPEED_SDR, IB_SPEED_DDR, IB_SPEED_QDR, IB_SPEED_FDR,
        IB_SPEED_EDR, IB_SPEED_HDR, IB_SPEED_NDR, IB_SPEED_XDR, IB_SPEED_GDR
    };
    const char *labels[] = {
        "SDR (2.5G)", "DDR (5G)", "QDR (10G)", "FDR (14G)",
        "EDR (25G)", "HDR (50G)", "NDR (100G)", "XDR (200G)", "GDR (400G)"
    };
    uint32_t widths[] = { 1, 4, 12 };

    printf("  %-14s |  x1 (Gbps) |  x4 (Gbps) | x12 (Gbps)\n", "Speed Grade");
    printf("  %-14s-+-%s-%s-%s\n", "--------------", "-----------", "----------", "-----------");
    for (int s = 0; s < 9; s++) {
        printf("  %-14s |", labels[s]);
        for (int w = 0; w < 3; w++) {
            double bw = ib_bandwidth_gbps(speeds[s], widths[w]);
            printf("  %10.1f", bw);
            if (w < 2) printf(" |");
        }
        printf("\n");
    }
    printf("\n");
}

static void demo_fabric_scaling(void)
{
    printf("--- Fabric Topology Bandwidth Scaling ---\n\n");
    printf("  Nodes  |  Injection BW  |  Bisection BW |  Latency\n");
    printf("  ------ |  ------------  |  ------------ |  -------\n");

    uint64_t node_scales[] = { 32, 128, 512, 2048, 8192, 32768 };
    for (int i = 0; i < 6; i++) {
        uint64_t n = node_scales[i];
        double inj_bw = 200.0;
        double bi_bw = (double)n * 100.0;
        double oversub = n > 2048 ? 2.0 : 1.0;
        double eff_bi = bi_bw / oversub;
        double latency = 1.0 + log2((double)n) * 0.3;
        printf("  %-6lu |  %4.0f Gbps/node |  %7.1f Tbps |  %5.1f us\n",
               (unsigned long)n, inj_bw, eff_bi / 1000.0, latency);
    }
    printf("\n");
}

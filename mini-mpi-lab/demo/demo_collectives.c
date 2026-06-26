#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "mpi_point_to_point.h"
#include "mpi_collectives.h"

static void print_separator(const char *title)
{
    printf("\n============================================================\n");
    printf("  %s\n", title);
    printf("============================================================\n");
}

static int get_rank(void) { int r; mpi_comm_rank(MPI_COMM_WORLD, &r); return r; }
static int get_size(void) { int s; mpi_comm_size(MPI_COMM_WORLD, &s); return s; }

/* ──────────────────────────────────────────────────────────────────────── */
static void demo_1_barrier(void)
{
    print_separator("Demo 1: Barrier — All Processes Synchronize");

    int rank = get_rank();
    int size = get_size();

    printf("  [Rank %d] entering barrier (linear)...\n", rank);
    mpi_barrier_with_algo(MPI_COMM_WORLD, MPI_BARRIER_LINEAR);
    printf("  [Rank %d] passed barrier\n", rank);

    if (rank == 0) {
        printf("\n  Algorithm comparison (P=%d):\n", size);
        printf("    Linear:        O(P) messages — simple, high latency\n");
        printf("    Tree:          O(log P) steps — fan-in/fan-out\n");
        printf("    Dissemination: O(log P) steps — butterfly pattern\n");
        printf("    Ring:          O(P) steps — token passes around\n");
    }
}

/* ──────────────────────────────────────────────────────────────────────── */
static void demo_2_broadcast(void)
{
    print_separator("Demo 2: Broadcast — Root to All");

    int rank = get_rank();
    int size = get_size();

    const int N = 12;
    int data[N];

    if (rank == 0) {
        for (int i = 0; i < N; i++) data[i] = i * i;
        printf("  Root (rank 0) broadcasting: ");
        for (int i = 0; i < N; i++) printf("%d ", data[i]);
        printf("\n");
    }

    mpi_bcast(data, N, MPI_INT, 0, MPI_COMM_WORLD);

    printf("  [Rank %d] received: [0]=%d [N-1]=%d\n", rank, data[0], data[N-1]);

    if (rank == 0) {
        double t_flat  = mpi_collective_cost(0, size, N, 1e-6, 1e-9);
        double t_binom = mpi_collective_cost(0, size, N, 1e-7, 1e-9);
        printf("\n  Cost model (broadcast, P=%d, n=%d):\n", size, N);
        printf("    log(P)*alpha + n*beta = %.6f s (binomial)\n", t_flat);
        printf("    Flat tree variant:       %.6f s\n", t_binom);
    }
}

/* ──────────────────────────────────────────────────────────────────────── */
static void demo_3_reduce(void)
{
    print_separator("Demo 3: Reduce — All to Root");

    int rank = get_rank();
    int size = get_size();

    const int N = 8;
    int sendbuf[N], recvbuf[N];

    for (int i = 0; i < N; i++) sendbuf[i] = rank * 10 + i;
    memset(recvbuf, 0, (size_t)(N * (int)sizeof(int)));

    mpi_reduce(sendbuf, recvbuf, N, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        printf("  Reduce SUM to root:\n");
        for (int i = 0; i < N; i++) {
            int expected = 0;
            for (int r = 0; r < size; r++) expected += r * 10 + i;
            printf("    idx %d: %d (expected %d) %s\n", i, recvbuf[i],
                   expected, recvbuf[i] == expected ? "OK" : "FAIL");
        }
    }

    memset(recvbuf, 0, (size_t)(N * (int)sizeof(int)));
    mpi_reduce_with_algo(sendbuf, recvbuf, N, MPI_INT, MPI_MAX, 0,
                         MPI_COMM_WORLD, MPI_REDUCE_RING);
    if (rank == 0) {
        printf("  Reduce MAX (ring algo): max = %d\n",
               recvbuf[N - 1]);
    }
}

/* ──────────────────────────────────────────────────────────────────────── */
static void demo_4_allreduce(void)
{
    print_separator("Demo 4: Allreduce — All to All Reduce");

    int rank = get_rank();
    int size = get_size();

    const int N = 6;
    int sendbuf[N], recvbuf[N];

    for (int i = 0; i < N; i++) sendbuf[i] = rank * 5 + i;
    memset(recvbuf, 0, (size_t)(N * (int)sizeof(int)));

    mpi_allreduce_with_algo(sendbuf, recvbuf, N, MPI_INT, MPI_SUM,
                            MPI_COMM_WORLD, MPI_ALLREDUCE_RING);

    printf("  [Rank %d] Allreduce SUM (ring): [0]=%d [N-1]=%d\n",
           rank, recvbuf[0], recvbuf[N - 1]);

    memset(recvbuf, 0, (size_t)(N * (int)sizeof(int)));
    mpi_allreduce_with_algo(sendbuf, recvbuf, N, MPI_INT, MPI_PROD,
                            MPI_COMM_WORLD, MPI_ALLREDUCE_RECURSIVE_DOUBLING);

    printf("  [Rank %d] Allreduce PROD (recursive doubling): [0]=%d\n",
           rank, recvbuf[0]);

    if (rank == 0) {
        printf("\n  Algorithm comparison (Allreduce):\n");
        printf("    Recursive doubling:  O(log P) — each step doubles reach\n");
        printf("    Ring:               O(P) — passes data in a ring\n");
        printf("    Rabenseifner:       O(log P) — reduce-scatter + allgather\n");
        printf("    Reduce+Bcast:       O(log P) — two-phase approach\n");
    }
}

/* ──────────────────────────────────────────────────────────────────────── */
static void demo_5_scatter_gather(void)
{
    print_separator("Demo 5: Scatter / Gather");

    int rank = get_rank();
    int size = get_size();

    const int SENDCOUNT = 4;
    int *sendbuf = NULL;
    int recvbuf[SENDCOUNT];

    if (rank == 0) {
        sendbuf = malloc((size_t)(size * SENDCOUNT) * sizeof(int));
        for (int i = 0; i < size * SENDCOUNT; i++) sendbuf[i] = i;
        printf("  Root data: ");
        for (int i = 0; i < size * SENDCOUNT; i++) printf("%d ", sendbuf[i]);
        printf("\n");
    }

    memset(recvbuf, 0, sizeof(recvbuf));
    mpi_scatter(sendbuf, SENDCOUNT, MPI_INT, recvbuf, SENDCOUNT, MPI_INT,
                0, MPI_COMM_WORLD);

    printf("  [Rank %d] scatter recv'd:", rank);
    for (int i = 0; i < SENDCOUNT; i++) printf(" %d", recvbuf[i]);
    printf("\n");

    for (int i = 0; i < SENDCOUNT; i++) recvbuf[i] *= 2;

    int *gatherbuf = NULL;
    if (rank == 0) {
        gatherbuf = malloc((size_t)(size * SENDCOUNT) * sizeof(int));
    }

    mpi_gather(recvbuf, SENDCOUNT, MPI_INT,
               gatherbuf, SENDCOUNT, MPI_INT, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        printf("  Root gather result (x2): ");
        for (int i = 0; i < size * SENDCOUNT; i++) printf("%d ", gatherbuf[i]);
        printf("\n");
        free(gatherbuf);
    }

    free(sendbuf);
}

/* ──────────────────────────────────────────────────────────────────────── */
static void demo_6_allgather(void)
{
    print_separator("Demo 6: Allgather — Each Collects All");

    int rank = get_rank();
    int size = get_size();

    const int N = 3;
    int sendbuf[N], recvbuf[64];

    for (int i = 0; i < N; i++) sendbuf[i] = rank * 100 + i;
    memset(recvbuf, 0, sizeof(recvbuf));

    mpi_allgather(sendbuf, N, MPI_INT, recvbuf, N, MPI_INT, MPI_COMM_WORLD);

    printf("  [Rank %d] allgather:", rank);
    for (int i = 0; i < size * N; i++) printf(" %d", recvbuf[i]);
    printf("\n");
}

/* ──────────────────────────────────────────────────────────────────────── */
static void demo_7_reduce_scatter(void)
{
    print_separator("Demo 7: Reduce-Scatter — Reduce then Scatter Blocks");

    int rank = get_rank();
    int size = get_size();

    const int BLOCK = 4;
    int *sendbuf = malloc((size_t)(size * BLOCK) * sizeof(int));
    int recvbuf[BLOCK];

    for (int i = 0; i < size * BLOCK; i++) sendbuf[i] = rank + i;
    memset(recvbuf, 0, sizeof(recvbuf));

    int *recvcounts = malloc((size_t)size * sizeof(int));
    for (int i = 0; i < size; i++) recvcounts[i] = BLOCK;

    mpi_reduce_scatter(sendbuf, recvbuf, recvcounts, MPI_INT, MPI_SUM,
                       MPI_COMM_WORLD);

    printf("  [Rank %d] reduce-scatter block:", rank);
    for (int i = 0; i < BLOCK; i++) printf(" %d", recvbuf[i]);
    printf("\n");

    free(sendbuf);
    free(recvcounts);
}

/* ──────────────────────────────────────────────────────────────────────── */
static void demo_8_alltoall(void)
{
    print_separator("Demo 8: All-to-All — Personalized Exchange");

    int rank = get_rank();
    int size = get_size();

    const int N = 2;
    int sendbuf[16], recvbuf[16];

    for (int i = 0; i < size * N; i++) sendbuf[i] = rank * 100 + i;
    memset(recvbuf, 0, sizeof(recvbuf));

    mpi_alltoall(sendbuf, N, MPI_INT, recvbuf, N, MPI_INT, MPI_COMM_WORLD);

    printf("  [Rank %d] alltoall recv:", rank);
    for (int i = 0; i < size * N; i++) printf(" %d", recvbuf[i]);
    printf("\n");

    if (rank == 0) {
        printf("\n  Alltoall is the most communication-intensive collective.\n");
        printf("  Each process sends a distinct message to every other process.\n");
        printf("  Total message count: P*(P-1) distinct messages.\n");
        printf("  Useful for: FFT transpose, matrix transpose, sorting.\n");
    }
}

/* ──────────────────────────────────────────────────────────────────────── */
static void demo_9_scan_exscan(void)
{
    print_separator("Demo 9: Scan (Prefix Sum) / Exscan");

    int rank = get_rank();
    int size = get_size();

    const int N = 1;
    int sendbuf = rank + 1;
    int recvbuf = 0;

    mpi_scan(&sendbuf, &recvbuf, N, MPI_INT, MPI_SUM, MPI_COMM_WORLD);

    printf("  [Rank %d] scan(prefix sum of 0..rank) = %d (expected %d)\n",
           rank, recvbuf, (rank + 1) * (rank + 2) / 2);

    mpi_exscan(&sendbuf, &recvbuf, N, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    if (rank == 0) {
        printf("  [Rank 0] exscan = undefined (gets 0 in this sim)\n");
    }
}

/* ──────────────────────────────────────────────────────────────────────── */
static void demo_10_barrier_algorithms(void)
{
    print_separator("Demo 10: Barrier — All Algorithms");

    int rank = get_rank();
    int size = get_size();

    const char *names[] = {
        "Linear", "Tree", "Dissemination", "Ring"
    };
    int algos[] = {
        MPI_BARRIER_LINEAR, MPI_BARRIER_TREE,
        MPI_BARRIER_DISSEMINATION, MPI_BARRIER_RING
    };

    for (int a = 0; a < 4; a++) {
        double t0 = mpi_wtime();
        mpi_barrier_with_algo(MPI_COMM_WORLD, algos[a]);
        double t1 = mpi_wtime();
        if (rank == 0) {
            printf("  %-16s: %.6f s\n", names[a], t1 - t0);
        }
    }

    if (rank == 0) {
        double c_lin  = mpi_collective_cost(0, size, 1, 1e-6, 1e-9);
        double c_tree = mpi_collective_cost(0, size, 1, 1e-7, 1e-9);
        printf("\n  Cost: linear=%.4e s, tree=%.4e s\n", c_lin, c_tree);
    }
}

/* ──────────────────────────────────────────────────────────────────────── */
static void demo_11_cost_model_analysis(void)
{
    print_separator("Demo 11: Collective Cost Model Analysis");

    int rank = get_rank();
    int size = get_size();

    if (rank != 0) return;

    const double alpha = 1e-6;   /* latency per message (s) */
    const double beta  = 1e-9;   /* bandwidth per byte (s/B) */

    struct { const char *name; int id; } ops[] = {
        {"Broadcast",    0}, {"Reduce",       1},
        {"Allreduce",    2}, {"Allgather",    3},
        {"Scatter",      4}, {"Gather",       5},
        {"Barrier (tree)", 6},
    };
    int num_ops = (int)(sizeof(ops) / sizeof(ops[0]));

    printf("  Model: T = alpha * f(P) + beta * n * g(P)\n");
    printf("  alpha = %.0f us, beta = %.3f ns/B\n", alpha * 1e6, beta * 1e9);
    printf("\n  %-16s %8s %8s %8s %8s %8s\n",
           "Operation", "P=2", "P=4", "P=8", "P=16", "P=64");
    printf("  %s\n", "--------------------------------------------------------");

    int ps[] = { 2, 4, 8, 16, 64 };
    int num_ps = 5;
    for (int i = 0; i < num_ops; i++) {
        printf("  %-16s", ops[i].name);
        for (int j = 0; j < num_ps; j++) {
            int p = ps[j];
            double cost = mpi_collective_cost(ops[i].id, p, 1048576,
                                              alpha, beta);
            printf(" %8.4f", cost * 1e3);
        }
        printf(" ms\n");
    }
}

/* ──────────────────────────────────────────────────────────────────────── */
static void demo_12_gatherv_scatterv(void)
{
    print_separator("Demo 12: Gatherv / Scatterv — Variable Count");

    int rank = get_rank();
    int size = get_size();

    int sendcount = rank + 1;
    int *sendbuf = malloc((size_t)sendcount * sizeof(int));
    for (int i = 0; i < sendcount; i++) sendbuf[i] = rank * 10 + i;

    int *recvcounts = NULL;
    int *displs = NULL;
    int total = 0;
    int *recvbuf = NULL;

    if (rank == 0) {
        recvcounts = malloc((size_t)size * sizeof(int));
        displs = malloc((size_t)size * sizeof(int));
        for (int i = 0; i < size; i++) {
            recvcounts[i] = i + 1;
            displs[i] = total;
            total += recvcounts[i];
        }
        recvbuf = malloc((size_t)total * sizeof(int));
    }

    mpi_gatherv(sendbuf, sendcount, MPI_INT, recvbuf, recvcounts, displs,
                MPI_INT, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        printf("  Gatherv result: ");
        for (int i = 0; i < total; i++) printf("%d ", recvbuf[i]);
        printf("\n");
        free(recvcounts); free(displs); free(recvbuf);
    }
    free(sendbuf);
}

/* ──────────────────────────────────────────────────────────────────────── */
int main(int argc, char *argv[])
{
    mpi_init(&argc, &argv);

    int rank = get_rank();
    int size = get_size();

    printf(">>> mini-mpi-lab Demo: Collective Communication <<<\n");
    printf("    Process %d / %d\n", rank, size);

    demo_1_barrier();
    demo_2_broadcast();
    demo_3_reduce();
    demo_4_allreduce();
    demo_5_scatter_gather();
    demo_6_allgather();
    demo_7_reduce_scatter();
    demo_8_alltoall();
    demo_9_scan_exscan();
    demo_10_barrier_algorithms();
    demo_11_cost_model_analysis();
    demo_12_gatherv_scatterv();

    print_separator("All Collective Communication Demos Complete");

    mpi_finalize();
    return 0;
}

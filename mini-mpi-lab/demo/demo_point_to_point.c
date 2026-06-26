#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "mpi_point_to_point.h"

static void print_separator(const char *title)
{
    printf("\n============================================================\n");
    printf("  %s\n", title);
    printf("============================================================\n");
}

static void demo_1_basic_send_recv(void)
{
    print_separator("Demo 1: Basic Blocking Send / Recv");
    printf("  MPI_Send(buf, count, dtype, dest, tag, comm)\n");
    printf("  MPI_Recv(buf, count, dtype, src, tag, comm, status)\n\n");

    int rank = 0, size = 0;
    mpi_comm_rank(MPI_COMM_WORLD, &rank);
    mpi_comm_size(MPI_COMM_WORLD, &size);

    int data = rank * 100 + 42;

    if (rank == 0) {
        int partner = (size > 1) ? 1 : 0;
        mpi_send(&data, 1, MPI_INT, partner, 10, MPI_COMM_WORLD);
        printf("  [Rank 0] sent %d to rank %d\n", data, partner);

        int received = -1;
        mpi_recv(&received, 1, MPI_INT, partner, 11, MPI_COMM_WORLD,
                 MPI_STATUS_IGNORE);
        printf("  [Rank 0] received %d from rank %d\n", received, partner);
    } else if (rank == 1) {
        int received = -1;
        mpi_recv(&received, 1, MPI_INT, 0, 10, MPI_COMM_WORLD,
                 MPI_STATUS_IGNORE);
        printf("  [Rank 1] received %d from rank 0\n", received);

        mpi_send(&data, 1, MPI_INT, 0, 11, MPI_COMM_WORLD);
        printf("  [Rank 1] sent %d to rank 0\n", data);
    } else {
        printf("  [Rank %d] idle in this example\n", rank);
    }
}

static void demo_2_non_blocking(void)
{
    print_separator("Demo 2: Non-Blocking Isend / Irecv / Wait");

    int rank = 0, size = 0;
    mpi_comm_rank(MPI_COMM_WORLD, &rank);
    mpi_comm_size(MPI_COMM_WORLD, &size);

    if (size < 2) {
        printf("  Need at least 2 ranks for non-blocking demo\n");
        return;
    }

    int sendbuf[8], recvbuf[8];
    for (int i = 0; i < 8; i++) {
        sendbuf[i] = rank * 1000 + i;
        recvbuf[i] = 0;
    }

    MpiRequest sreq, rreq;
    MpiStatus  sstat, rstat;

    int partner = (rank == 0) ? 1 : 0;
    if (rank == 0) {
        mpi_isend(sendbuf, 8, MPI_INT, partner, 20, MPI_COMM_WORLD, &sreq);
        mpi_irecv(recvbuf, 8, MPI_INT, partner, 21, MPI_COMM_WORLD, &rreq);

        int flag = 0;
        while (!flag) {
            mpi_test(&rreq, &flag, &rstat);
        }
        printf("  [Rank 0] Irecv completed after polling: [0]=%d\n",
               recvbuf[0]);

        mpi_wait(&sreq, &sstat);
        printf("  [Rank 0] Isend completed\n");
    } else {
        mpi_irecv(recvbuf, 8, MPI_INT, partner, 20, MPI_COMM_WORLD, &rreq);
        mpi_wait(&rreq, &rstat);
        printf("  [Rank 1] Irecv done: [0]=%d, count=%d, tag=%d, src=%d\n",
               recvbuf[0], rstat.count, rstat.tag, rstat.source);

        mpi_isend(sendbuf, 8, MPI_INT, partner, 21, MPI_COMM_WORLD, &sreq);
        mpi_wait(&sreq, &sstat);
        printf("  [Rank 1] Isend done\n");
    }
}

static void demo_3_waitall(void)
{
    print_separator("Demo 3: Waitall — Multiple Outstanding Requests");

    int rank = 0, size = 0;
    mpi_comm_rank(MPI_COMM_WORLD, &rank);
    mpi_comm_size(MPI_COMM_WORLD, &size);

    const int NREQ = 4;
    int sendbuf[NREQ];
    int recvbuf[NREQ];
    MpiRequest sreqs[NREQ], rreqs[NREQ];
    MpiStatus  sstats[NREQ], rstats[NREQ];

    for (int i = 0; i < NREQ; i++) {
        sendbuf[i] = rank * 100 + i;
        recvbuf[i] = 0;
    }

    int partner = (rank == 0) ? 1 : 0;

    for (int i = 0; i < NREQ; i++) {
        mpi_isend(&sendbuf[i], 1, MPI_INT, partner, 30 + i,
                  MPI_COMM_WORLD, &sreqs[i]);
        mpi_irecv(&recvbuf[i], 1, MPI_INT, partner, 40 + i,
                  MPI_COMM_WORLD, &rreqs[i]);
    }

    mpi_waitall(NREQ, rreqs, rstats);
    printf("  [Rank %d] all receives done:", rank);
    for (int i = 0; i < NREQ; i++) printf(" %d", recvbuf[i]);
    printf("\n");

    mpi_waitall(NREQ, sreqs, sstats);
    printf("  [Rank %d] all sends done\n", rank);
}

static void demo_4_send_modes(void)
{
    print_separator("Demo 4: Buffered / Synchronous / Ready Send Modes");

    int rank = 0, size = 0;
    mpi_comm_rank(MPI_COMM_WORLD, &rank);
    mpi_comm_size(MPI_COMM_WORLD, &size);

    printf("  Standard:   MPI_Send   — may buffer or block\n");
    printf("  Buffered:   MPI_Bsend  — uses user-attached buffer\n");
    printf("  Synchronous: MPI_Ssend — waits for matching recv to post\n");
    printf("  Ready:      MPI_Rsend  — assumes recv already posted\n\n");

    int data = rank * 200;

    if (rank == 0 && size > 1) {
        int rbuf = -1;
        mpi_recv(&rbuf, 1, MPI_INT, 1, 50, MPI_COMM_WORLD,
                 MPI_STATUS_IGNORE);
        printf("  [Rank 0] recv'd: %d (synchronous reply from rank 1)\n", rbuf);
    } else if (rank == 1) {
        mpi_ssend(&data, 1, MPI_INT, 0, 50, MPI_COMM_WORLD);
        printf("  [Rank 1] synchronous send of %d to rank 0\n", data);
    }

    if (rank == 0 && size > 1) {
        static char bbuf[4096];
        mpi_buffer_attach(bbuf, sizeof(bbuf));
        int bdata = 777;
        mpi_bsend(&bdata, 1, MPI_INT, 1, 51, MPI_COMM_WORLD);
        printf("  [Rank 0] buffered send of %d to rank 1\n", bdata);
    } else if (rank == 1) {
        int bdata = -1;
        mpi_recv(&bdata, 1, MPI_INT, 0, 51, MPI_COMM_WORLD,
                 MPI_STATUS_IGNORE);
        printf("  [Rank 1] recv'd buffered: %d\n", bdata);
    }
}

static void demo_5_probe_and_status(void)
{
    print_separator("Demo 5: Probe and MPI_Status");

    int rank = 0, size = 0;
    mpi_comm_rank(MPI_COMM_WORLD, &rank);
    mpi_comm_size(MPI_COMM_WORLD, &size);

    if (size < 2) {
        printf("  Need at least 2 ranks\n");
        return;
    }

    if (rank == 0) {
        double payload[3] = { 3.14, 2.71, 1.41 };
        mpi_send(payload, 3, MPI_DOUBLE, 1, 60, MPI_COMM_WORLD);
        printf("  [Rank 0] sent { %.2f, %.2f, %.2f } to rank 1 (tag=60)\n",
               payload[0], payload[1], payload[2]);
    } else if (rank == 1) {
        MpiStatus status;
        int flag = 0;
        while (!flag) {
            mpi_iprobe(MPI_ANY_SOURCE, MPI_ANY_TAG, MPI_COMM_WORLD,
                        &flag, &status);
        }
        printf("  [Rank 1] probed: src=%d, tag=%d, count=%d, err=%d\n",
               status.source, status.tag, status.count, status.error);

        double received[3] = { 0 };
        mpi_recv(received, 3, MPI_DOUBLE, status.source, status.tag,
                 MPI_COMM_WORLD, &status);
        printf("  [Rank 1] recv'd: { %.2f, %.2f, %.2f }\n",
               received[0], received[1], received[2]);
    }
}

static void demo_6_deadlock_simulation(void)
{
    print_separator("Demo 6: Deadlock Detection Simulation");

    int rank = 0, size = 0;
    mpi_comm_rank(MPI_COMM_WORLD, &rank);
    mpi_comm_size(MPI_COMM_WORLD, &size);

    int deadlocked[64];
    int num_dead = 0;
    mpi_deadlock_detect_sim(MPI_COMM_WORLD, deadlocked, &num_dead);

    printf("  Wait-For Graph Deadlock Detection:\n");
    printf("  Number of deadlocked processes: %d\n", num_dead);
    for (int i = 0; i < num_dead; i++) {
        printf("    Deadlocked rank: %d\n", deadlocked[i]);
    }
    if (num_dead == 0) {
        printf("  No deadlock detected — all message queues clear.\n");
    }

    if (rank == 0 && size > 1) {
        int a = 0;
        mpi_send(&a, 1, MPI_INT, 1, 70, MPI_COMM_WORLD);
        printf("  [Rank 0] deliberately creating deadlock: send to 1 (tag=70) "
               "then recv from 1 (tag=71)\n");
        printf("  WARNING: this recv will never be matched.\n");
    }
}

static void demo_7_tag_matching(void)
{
    print_separator("Demo 7: Tag Matching — Envelope Ordering");

    int rank = 0, size = 0;
    mpi_comm_rank(MPI_COMM_WORLD, &rank);
    mpi_comm_size(MPI_COMM_WORLD, &size);

    if (size < 2) {
        printf("  Need at least 2 ranks\n");
        return;
    }

    if (rank == 0) {
        for (int t = 0; t < 5; t++) {
            int msg = t * 10;
            mpi_send(&msg, 1, MPI_INT, 1, 80 + t, MPI_COMM_WORLD);
        }
        printf("  [Rank 0] sent 5 messages (tags 80..84)\n");
    } else if (rank == 1) {
        for (int t = 4; t >= 0; t--) {
            int msg = -1;
            MpiStatus st;
            mpi_recv(&msg, 1, MPI_INT, 0, 80 + t, MPI_COMM_WORLD, &st);
            printf("  [Rank 1] recv'd tag=%d: value=%d, src=%d\n",
                   st.tag, msg, st.source);
        }
    }
}

static void demo_8_timing_subsection(void)
{
    print_separator("Demo 8: MPI_Wtime / MPI_Wtick — Timing");

    double t0 = mpi_wtime();
    double tick = mpi_wtick();
    double t1 = mpi_wtime();

    int rank = 0;
    mpi_comm_rank(MPI_COMM_WORLD, &rank);
    printf("  Tick resolution: %.9f s\n", tick);
    printf("  Time for two wtime() calls: %.9f s\n", t1 - t0);

    const int N = 100000;
    volatile double sum = 0.0;
    t0 = mpi_wtime();
    for (int i = 0; i < N; i++) sum += (double)i;
    t1 = mpi_wtime();
    printf("  [Rank %d] %d iterations: %.6f s\n", rank, N, t1 - t0);
}

static void demo_9_any_source_tag(void)
{
    print_separator("Demo 9: MPI_ANY_SOURCE / MPI_ANY_TAG Wildcards");

    int rank = 0, size = 0;
    mpi_comm_rank(MPI_COMM_WORLD, &rank);
    mpi_comm_size(MPI_COMM_WORLD, &size);

    if (size < 2) {
        printf("  Need at least 2 ranks\n");
        return;
    }

    if (rank == 0) {
        MpiStatus st;
        int msg = -1;
        printf("  [Rank 0] waiting for ANY source, ANY tag...\n");
        mpi_recv(&msg, 1, MPI_INT, MPI_ANY_SOURCE, MPI_ANY_TAG,
                 MPI_COMM_WORLD, &st);
        printf("  [Rank 0] got %d from rank %d, tag=%d\n",
               msg, st.source, st.tag);
    } else {
        int val = rank * 777;
        mpi_send(&val, 1, MPI_INT, 0, 90 + rank, MPI_COMM_WORLD);
        printf("  [Rank %d] sent %d (tag=%d) to rank 0\n",
               rank, val, 90 + rank);
    }
}

int main(int argc, char *argv[])
{
    mpi_init(&argc, &argv);

    int rank, size;
    mpi_comm_rank(MPI_COMM_WORLD, &rank);
    mpi_comm_size(MPI_COMM_WORLD, &size);

    printf(">>> mini-mpi-lab Demo: Point-to-Point Communication <<<\n");
    printf("    Process %d / %d\n", rank, size);

    demo_1_basic_send_recv();
    demo_2_non_blocking();
    demo_3_waitall();
    demo_4_send_modes();
    demo_5_probe_and_status();
    demo_7_tag_matching();
    demo_8_timing_subsection();
    demo_9_any_source_tag();
    demo_6_deadlock_simulation();

    print_separator("All Point-to-Point Demos Complete");
    mpi_finalize();
    return 0;
}

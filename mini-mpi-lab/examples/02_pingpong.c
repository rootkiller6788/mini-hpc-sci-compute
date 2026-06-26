#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "mpi_point_to_point.h"

int main(int argc, char *argv[])
{
    int rank, size;

    mpi_init(&argc, &argv);
    mpi_comm_rank(MPI_COMM_WORLD, &rank);
    mpi_comm_size(MPI_COMM_WORLD, &size);

    if (size < 2) {
        fprintf(stderr, "Need at least 2 processes for ping-pong\n");
        mpi_finalize();
        return 1;
    }

    const int num_iterations = 10;
    const int msg_size = 1024;
    char *sendbuf = malloc((size_t)msg_size);
    char *recvbuf = malloc((size_t)msg_size);
    if (!sendbuf || !recvbuf) {
        free(sendbuf); free(recvbuf);
        mpi_finalize();
        return 1;
    }

    memset(sendbuf, (int)(rank + 'A'), (size_t)msg_size);
    memset(recvbuf, 0, (size_t)msg_size);

    int partner = (rank == 0) ? 1 : 0;
    double t_start = mpi_wtime();

    for (int i = 0; i < num_iterations; i++) {
        if (rank == 0) {
            mpi_send(sendbuf, msg_size, MPI_CHAR, partner, 100 + i,
                     MPI_COMM_WORLD);
            mpi_recv(recvbuf, msg_size, MPI_CHAR, partner, 200 + i,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        } else {
            mpi_recv(recvbuf, msg_size, MPI_CHAR, partner, 100 + i,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            mpi_send(sendbuf, msg_size, MPI_CHAR, partner, 200 + i,
                     MPI_COMM_WORLD);
        }
    }

    double t_end = mpi_wtime();
    double elapsed = t_end - t_start;
    double latency = elapsed / (2.0 * num_iterations);

    if (rank == 0) {
        printf("=== Ping-Pong Test ===\n");
        printf("  Iterations: %d\n", num_iterations);
        printf("  Message size: %d bytes\n", msg_size);
        printf("  Total time: %.6f s\n", elapsed);
        printf("  One-way latency: %.6f s (%.3f us)\n",
               latency, latency * 1e6);
        printf("  Bandwidth: %.3f MB/s\n",
               (double)msg_size / latency / 1048576.0);
    }

    free(sendbuf);
    free(recvbuf);
    mpi_finalize();
    return 0;
}

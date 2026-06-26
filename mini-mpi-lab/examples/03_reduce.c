#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "mpi_point_to_point.h"
#include "mpi_collectives.h"

int main(int argc, char *argv[])
{
    int rank, size;

    mpi_init(&argc, &argv);
    mpi_comm_rank(MPI_COMM_WORLD, &rank);
    mpi_comm_size(MPI_COMM_WORLD, &size);

    const int N = 16;
    int *data = malloc((size_t)N * sizeof(int));
    int *result = malloc((size_t)N * sizeof(int));
    int *sum_all = malloc((size_t)N * sizeof(int));

    for (int i = 0; i < N; i++) {
        data[i] = rank * 100 + i;
    }

    memset(result, 0, (size_t)(N * (int)sizeof(int)));
    mpi_reduce(data, result, N, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        printf("=== Reduce (Sum) Test ===\n");
        printf("  N = %d, P = %d\n", N, size);
        for (int i = 0; i < N; i++) {
            int expected = 0;
            for (int r = 0; r < size; r++) {
                expected += r * 100 + i;
            }
            printf("  result[%2d] = %d (expected %d) %s\n",
                   i, result[i], expected,
                   result[i] == expected ? "OK" : "FAIL");
        }
    }

    memset(sum_all, 0, (size_t)(N * (int)sizeof(int)));
    mpi_allreduce(data, sum_all, N, MPI_INT, MPI_MAX, MPI_COMM_WORLD);

    if (rank == 0) {
        printf("\n=== Allreduce (Max) Test ===\n");
        int expected_max = (size - 1) * 100 + (N - 1);
        for (int i = 0; i < N; i++) {
            int expected = (size - 1) * 100 + i;
            printf("  allreduce_max[%2d] = %d (expected %d) %s\n",
                   i, sum_all[i], expected,
                   sum_all[i] == expected ? "OK" : "FAIL");
        }
        printf("  (Global max expected: %d)\n", expected_max);
    }

    double cost_vanilla   = mpi_collective_cost(0, size, N, 1e-6, 1e-9);
    double cost_allreduce = mpi_collective_cost(2, size, N, 1e-6, 1e-9);
    if (rank == 0) {
        printf("\n=== Cost Model (P=%d, n=%d) ===\n", size, N);
        printf("  Broadcast cost:       %.6f s\n", cost_vanilla);
        printf("  Allreduce cost:       %.6f s\n", cost_allreduce);
    }

    mpi_barrier(MPI_COMM_WORLD);
    if (rank == 0) printf("Done.\n");

    free(data);
    free(result);
    free(sum_all);
    mpi_finalize();
    return 0;
}

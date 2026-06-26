#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include "mpi_point_to_point.h"

int main(int argc, char *argv[])
{
    int rank = 0, size = 0;
    int flag = 0;

    mpi_init(&argc, &argv);
    mpi_initialized(&flag);
    if (!flag) {
        fprintf(stderr, "MPI init failed\n");
        return 1;
    }

    mpi_comm_rank(MPI_COMM_WORLD, &rank);
    mpi_comm_size(MPI_COMM_WORLD, &size);

    printf("Hello from rank %d of %d — MPI version %d.%d\n",
           rank, size, MPI_VERSION, MPI_SUBVERSION);

    if (rank == 0) {
        printf("=== mini-mpi-lab / C99 ===\n");
        printf("MPI_COMM_WORLD size: %d\n", size);
        printf("sizeof(MpiStatus)  = %zu\n", sizeof(MpiStatus));
        printf("sizeof(MpiTypeInfo)= %zu\n", sizeof(MpiTypeInfo));
    }

    mpi_barrier(MPI_COMM_WORLD);

    if (rank == 0) printf("Barrier passed — all %d ranks synchronized.\n", size);

    mpi_finalize();
    return 0;
}

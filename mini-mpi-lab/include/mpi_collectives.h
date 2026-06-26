#ifndef MPI_COLLECTIVES_H
#define MPI_COLLECTIVES_H

#include <stdbool.h>
#include <stddef.h>
#include "mpi_point_to_point.h"

/* ── Reduction operators ────────────────────────────────────────────────── */
enum MpiOpKind {
    MPI_OP_NULL  = 0,
    MPI_MAX      = 1,
    MPI_MIN      = 2,
    MPI_SUM      = 3,
    MPI_PROD     = 4,
    MPI_LAND     = 5,
    MPI_BAND     = 6,
    MPI_LOR      = 7,
    MPI_BOR      = 8,
    MPI_LXOR     = 9,
    MPI_BXOR     = 10,
    MPI_MAXLOC   = 11,
    MPI_MINLOC   = 12,
    MPI_REPLACE  = 13,
    MPI_NO_OP    = 14
};

/* ── Broadcast algorithms ───────────────────────────────────────────────── */
enum MpiBcastAlgo {
    MPI_BCAST_FLAT_TREE        = 0,
    MPI_BCAST_BINOMIAL         = 1,
    MPI_BCAST_SCATTER_ALLGATHER = 2,
    MPI_BCAST_PIPELINE         = 3
};

/* ── Reduce algorithms ──────────────────────────────────────────────────── */
enum MpiReduceAlgo {
    MPI_REDUCE_LINEAR       = 0,
    MPI_REDUCE_BINOMIAL     = 1,
    MPI_REDUCE_RABENSEIFNER = 2,
    MPI_REDUCE_RING         = 3
};

/* ── Allreduce algorithms ───────────────────────────────────────────────── */
enum MpiAllreduceAlgo {
    MPI_ALLREDUCE_RECURSIVE_DOUBLING = 0,
    MPI_ALLREDUCE_RING               = 1,
    MPI_ALLREDUCE_RABENSEIFNER       = 2,
    MPI_ALLREDUCE_REDUCE_BCAST       = 3
};

/* ── Barrier algorithms ─────────────────────────────────────────────────── */
enum MpiBarrierAlgo {
    MPI_BARRIER_LINEAR        = 0,
    MPI_BARRIER_TREE          = 1,
    MPI_BARRIER_DISSEMINATION = 2,
    MPI_BARRIER_RING          = 3,
    MPI_BARRIER_BRUCK         = 4
};

/* ── Gather / Allgather algorithms ──────────────────────────────────────── */
enum MpiGatherAlgo {
    MPI_GATHER_LINEAR       = 0,
    MPI_GATHER_BINOMIAL     = 1,
    MPI_GATHER_BRUCK        = 2,
    MPI_GATHER_RING         = 3
};

/* ── Barrier ────────────────────────────────────────────────────────────── */
int mpi_barrier(MpiComm comm);
int mpi_barrier_with_algo(MpiComm comm, int algo);

/* ── Broadcast ──────────────────────────────────────────────────────────── */
int mpi_bcast(void *buf, int count, MpiDatatype dtype, int root,
              MpiComm comm);
int mpi_bcast_with_algo(void *buf, int count, MpiDatatype dtype,
                        int root, MpiComm comm, int algo);

/* ── Reduce ─────────────────────────────────────────────────────────────── */
int mpi_reduce(const void *sendbuf, void *recvbuf, int count,
               MpiDatatype dtype, int op, int root, MpiComm comm);
int mpi_reduce_with_algo(const void *sendbuf, void *recvbuf, int count,
                         MpiDatatype dtype, int op, int root,
                         MpiComm comm, int algo);

/* ── Allreduce ──────────────────────────────────────────────────────────── */
int mpi_allreduce(const void *sendbuf, void *recvbuf, int count,
                  MpiDatatype dtype, int op, MpiComm comm);
int mpi_allreduce_with_algo(const void *sendbuf, void *recvbuf, int count,
                            MpiDatatype dtype, int op,
                            MpiComm comm, int algo);

/* ── Allgather ──────────────────────────────────────────────────────────── */
int mpi_allgather(const void *sendbuf, int sendcount, MpiDatatype sendtype,
                  void *recvbuf, int recvcount, MpiDatatype recvtype,
                  MpiComm comm);

/* ── Scatter / Gather ───────────────────────────────────────────────────── */
int mpi_scatter(const void *sendbuf, int sendcount, MpiDatatype sendtype,
                void *recvbuf, int recvcount, MpiDatatype recvtype,
                int root, MpiComm comm);
int mpi_gather(const void *sendbuf, int sendcount, MpiDatatype sendtype,
               void *recvbuf, int recvcount, MpiDatatype recvtype,
               int root, MpiComm comm);

/* ── Variable-count gather/scatter ──────────────────────────────────────── */
int mpi_gatherv(const void *sendbuf, int sendcount, MpiDatatype sendtype,
                void *recvbuf, const int recvcounts[], const int displs[],
                MpiDatatype recvtype, int root, MpiComm comm);
int mpi_scatterv(const void *sendbuf, const int sendcounts[],
                 const int displs[], MpiDatatype sendtype,
                 void *recvbuf, int recvcount, MpiDatatype recvtype,
                 int root, MpiComm comm);

/* ── Reduce-Scatter ─────────────────────────────────────────────────────── */
int mpi_reduce_scatter(const void *sendbuf, void *recvbuf,
                       const int recvcounts[], MpiDatatype dtype,
                       int op, MpiComm comm);
int mpi_reduce_scatter_block(const void *sendbuf, void *recvbuf,
                             int recvcount, MpiDatatype dtype,
                             int op, MpiComm comm);

/* ── All-to-all ─────────────────────────────────────────────────────────── */
int mpi_alltoall(const void *sendbuf, int sendcount, MpiDatatype sendtype,
                 void *recvbuf, int recvcount, MpiDatatype recvtype,
                 MpiComm comm);
int mpi_alltoallv(const void *sendbuf, const int sendcounts[],
                  const int sdispls[], MpiDatatype sendtype,
                  void *recvbuf, const int recvcounts[],
                  const int rdispls[], MpiDatatype recvtype,
                  MpiComm comm);
int mpi_alltoallw(const void *sendbuf, const int sendcounts[],
                  const int sdispls[], const MpiDatatype sendtypes[],
                  void *recvbuf, const int recvcounts[],
                  const int rdispls[], const MpiDatatype recvtypes[],
                  MpiComm comm);

/* ── Scan / Exscan ──────────────────────────────────────────────────────── */
int mpi_scan(const void *sendbuf, void *recvbuf, int count,
             MpiDatatype dtype, int op, MpiComm comm);
int mpi_exscan(const void *sendbuf, void *recvbuf, int count,
               MpiDatatype dtype, int op, MpiComm comm);

/* ── User-defined reduction operation ───────────────────────────────────── */
typedef void (*MpiUserFunction)(void *invec, void *inoutvec, int *len,
                                MpiDatatype *dtype);
int mpi_op_create(MpiUserFunction function, int commute, MpiOp *op);
int mpi_op_free(MpiOp *op);
void mpi_op_reduce(void *invec, void *inoutvec, int *len, MpiDatatype *dtype,
                   int op);

/* ── Cost model analysis ────────────────────────────────────────────────── */
double mpi_collective_cost(int operation_id, int p, int n,
                           double alpha, double beta);

/* ── Internal algorithmic implementations ───────────────────────────────── */
void mpi_bcast_flat_tree_impl(void *buf, int count, MpiDatatype dtype,
                              int root, MpiComm comm);
void mpi_bcast_binomial_impl(void *buf, int count, MpiDatatype dtype,
                              int root, MpiComm comm);
void mpi_bcast_ring_impl(void *buf, int count, MpiDatatype dtype,
                         int root, MpiComm comm);
void mpi_reduce_linear_impl(const void *sendbuf, void *recvbuf, int count,
                            MpiDatatype dtype, int op, int root,
                            MpiComm comm);
void mpi_reduce_binomial_impl(const void *sendbuf, void *recvbuf, int count,
                              MpiDatatype dtype, int op, int root,
                              MpiComm comm);
void mpi_reduce_ring_impl(const void *sendbuf, void *recvbuf, int count,
                          MpiDatatype dtype, int op, int root,
                          MpiComm comm);
void mpi_allreduce_ring_impl(const void *sendbuf, void *recvbuf, int count,
                              MpiDatatype dtype, int op, MpiComm comm);
void mpi_allreduce_rabenseifner_impl(const void *sendbuf, void *recvbuf,
                                      int count, MpiDatatype dtype, int op,
                                      MpiComm comm);
void mpi_barrier_tree_impl(MpiComm comm);
void mpi_barrier_dissemination_impl(MpiComm comm);

#endif /* MPI_COLLECTIVES_H */

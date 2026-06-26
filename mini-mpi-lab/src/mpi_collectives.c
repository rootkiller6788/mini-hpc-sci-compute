#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "mpi_collectives.h"
#include "mpi_point_to_point.h"

/* ── Forward declarations from point-to-point module ────────────────────── */
extern double mpi_wtime(void);
extern int mpi_internal_send_enqueue(MpiComm comm, int src, int dest, int tag,
                                      const void *buf, int count,
                                      MpiDatatype dtype);
extern int mpi_internal_recv_dequeue(MpiComm comm, int src, int tag,
                                      void *buf, int count,
                                      MpiDatatype dtype, MpiStatus *status);

/* ── Apply a reduction operator to two buffers ──────────────────────────── */
static void apply_op(int op, MpiDatatype dtype, const void *a, void *b,
                     int count)
{
    (void)dtype;
    switch (op) {
    case MPI_SUM:
        for (int i = 0; i < count; i++)
            ((int *)b)[i] += ((const int *)a)[i];
        break;
    case MPI_PROD:
        for (int i = 0; i < count; i++)
            ((int *)b)[i] *= ((const int *)a)[i];
        break;
    case MPI_MAX:
        for (int i = 0; i < count; i++)
            if (((const int *)a)[i] > ((int *)b)[i])
                ((int *)b)[i] = ((const int *)a)[i];
        break;
    case MPI_MIN:
        for (int i = 0; i < count; i++)
            if (((const int *)a)[i] < ((int *)b)[i])
                ((int *)b)[i] = ((const int *)a)[i];
        break;
    case MPI_LAND:
        for (int i = 0; i < count; i++)
            ((int *)b)[i] = ((int *)b)[i] && ((const int *)a)[i];
        break;
    case MPI_LOR:
        for (int i = 0; i < count; i++)
            ((int *)b)[i] = ((int *)b)[i] || ((const int *)a)[i];
        break;
    case MPI_BAND:
        for (int i = 0; i < count; i++)
            ((int *)b)[i] &= ((const int *)a)[i];
        break;
    case MPI_BOR:
        for (int i = 0; i < count; i++)
            ((int *)b)[i] |= ((const int *)a)[i];
        break;
    case MPI_BXOR:
        for (int i = 0; i < count; i++)
            ((int *)b)[i] ^= ((const int *)a)[i];
        break;
    case MPI_LXOR:
        for (int i = 0; i < count; i++)
            ((int *)b)[i] = ((int *)b)[i] != ((const int *)a)[i];
        break;
    case MPI_REPLACE:
        memcpy(b, a, (size_t)(count * (int)sizeof(int)));
        break;
    default:
        break;
    }
}

/* ── Helper: find rank and size ─────────────────────────────────────────── */
static int get_rank(MpiComm comm)
{
    int rank; mpi_comm_rank(comm, &rank); return rank;
}

static int get_size(MpiComm comm)
{
    int size; mpi_comm_size(comm, &size); return size;
}

/* ── Barrier implementations ────────────────────────────────────────────── */
int mpi_barrier(MpiComm comm)
{
    return mpi_barrier_with_algo(comm, MPI_BARRIER_TREE);
}

int mpi_barrier_with_algo(MpiComm comm, int algo)
{
    int rank = get_rank(comm);
    int size = get_size(comm);

    if (size <= 1) return MPI_SUCCESS;

    switch (algo) {
    case MPI_BARRIER_LINEAR:
        if (rank == 0) {
            for (int i = 1; i < size; i++) {
                char dummy = 0;
                mpi_internal_recv_dequeue(comm, i, 9999, &dummy, 1,
                                          MPI_CHAR, MPI_STATUS_IGNORE);
            }
            for (int i = 1; i < size; i++) {
                char dummy = 0;
                mpi_internal_send_enqueue(comm, 0, i, 9998, &dummy, 1,
                                          MPI_CHAR);
            }
        } else {
            char dummy = 0;
            mpi_internal_send_enqueue(comm, rank, 0, 9999, &dummy, 1,
                                      MPI_CHAR);
            mpi_internal_recv_dequeue(comm, 0, 9998, &dummy, 1,
                                      MPI_CHAR, MPI_STATUS_IGNORE);
        }
        break;
    case MPI_BARRIER_TREE:
        mpi_barrier_tree_impl(comm);
        break;
    case MPI_BARRIER_DISSEMINATION:
        mpi_barrier_dissemination_impl(comm);
        break;
    case MPI_BARRIER_RING: {
        int next = (rank + 1) % size;
        int prev = (rank - 1 + size) % size;
        char token = (char)rank;
        if (rank == 0) {
            mpi_internal_send_enqueue(comm, 0, next, 7000, &token, 1,
                                      MPI_CHAR);
            mpi_internal_recv_dequeue(comm, prev, 7000, &token, 1,
                                      MPI_CHAR, MPI_STATUS_IGNORE);
            mpi_internal_send_enqueue(comm, 0, next, 7001, &token, 1,
                                      MPI_CHAR);
            mpi_internal_recv_dequeue(comm, prev, 7001, &token, 1,
                                      MPI_CHAR, MPI_STATUS_IGNORE);
        } else {
            mpi_internal_recv_dequeue(comm, prev, 7000, &token, 1,
                                      MPI_CHAR, MPI_STATUS_IGNORE);
            mpi_internal_send_enqueue(comm, rank, next, 7000, &token, 1,
                                      MPI_CHAR);
            mpi_internal_recv_dequeue(comm, prev, 7001, &token, 1,
                                      MPI_CHAR, MPI_STATUS_IGNORE);
            mpi_internal_send_enqueue(comm, rank, next, 7001, &token, 1,
                                      MPI_CHAR);
        }
        break;
    }
    default:
        break;
    }
    return MPI_SUCCESS;
}

/* ── Broadcast ──────────────────────────────────────────────────────────── */
int mpi_bcast(void *buf, int count, MpiDatatype dtype, int root,
              MpiComm comm)
{
    return mpi_bcast_with_algo(buf, count, dtype, root, comm,
                               MPI_BCAST_BINOMIAL);
}

int mpi_bcast_with_algo(void *buf, int count, MpiDatatype dtype,
                        int root, MpiComm comm, int algo)
{
    int rank = get_rank(comm);
    int size = get_size(comm);
    int type_size = (int)mpi_type_get_basic_size(dtype);
    if (type_size <= 0) type_size = 4;
    int total = count * type_size;

    if (size <= 1) return MPI_SUCCESS;

    switch (algo) {
    case MPI_BCAST_FLAT_TREE:
        mpi_bcast_flat_tree_impl(buf, count, dtype, root, comm);
        break;
    case MPI_BCAST_BINOMIAL:
        mpi_bcast_binomial_impl(buf, count, dtype, root, comm);
        break;
    case MPI_BCAST_SCATTER_ALLGATHER: {
        int chunk = count / size;
        void *scatter_buf = malloc((size_t)(count * type_size));
        if (scatter_buf) {
            memset(scatter_buf, 0, (size_t)(count * type_size));
            if (rank == root) memcpy(scatter_buf, buf, (size_t)total);
            for (int i = 0; i < size; i++) {
                mpi_internal_send_enqueue(comm, root, i, 6000,
                    (char *)scatter_buf + i * chunk * type_size,
                    chunk, dtype);
            }
            mpi_internal_recv_dequeue(comm, root, 6000,
                (char *)buf, chunk, dtype, MPI_STATUS_IGNORE);
            for (int i = 0; i < count; i++) {
                mpi_internal_recv_dequeue(comm, i, 6001,
                    (char *)buf + i * chunk * type_size,
                    chunk, dtype, MPI_STATUS_IGNORE);
            }
            free(scatter_buf);
        }
        break;
    }
    default:
        mpi_bcast_binomial_impl(buf, count, dtype, root, comm);
        break;
    }
    return MPI_SUCCESS;
}

/* ── Reduce ─────────────────────────────────────────────────────────────── */
int mpi_reduce(const void *sendbuf, void *recvbuf, int count,
               MpiDatatype dtype, int op, int root, MpiComm comm)
{
    return mpi_reduce_with_algo(sendbuf, recvbuf, count, dtype, op, root,
                                comm, MPI_REDUCE_BINOMIAL);
}

int mpi_reduce_with_algo(const void *sendbuf, void *recvbuf, int count,
                          MpiDatatype dtype, int op, int root,
                          MpiComm comm, int algo)
{
    int rank = get_rank(comm);
    int size = get_size(comm);
    int type_size = (int)mpi_type_get_basic_size(dtype);
    if (type_size <= 0) type_size = 4;

    if (size <= 1) {
        if (rank == root && sendbuf != recvbuf) {
            memcpy(recvbuf, sendbuf, (size_t)(count * type_size));
        }
        return MPI_SUCCESS;
    }

    void *tmp = malloc((size_t)(count * type_size));
    if (!tmp) return MPI_ERR_BUFFER;

    memcpy(tmp, sendbuf, (size_t)(count * type_size));

    switch (algo) {
    case MPI_REDUCE_LINEAR:
        if (rank == root) {
            if (recvbuf != sendbuf)
                memcpy(recvbuf, sendbuf, (size_t)(count * type_size));
            for (int i = 0; i < size; i++) {
                if (i == root) continue;
                mpi_internal_recv_dequeue(comm, i, 5000, tmp, count,
                                          dtype, MPI_STATUS_IGNORE);
                apply_op(op, dtype, tmp, recvbuf, count);
            }
        } else {
            mpi_internal_send_enqueue(comm, rank, root, 5000, sendbuf,
                                      count, dtype);
        }
        break;
    case MPI_REDUCE_BINOMIAL:
        mpi_reduce_binomial_impl(sendbuf, recvbuf, count, dtype, op, root,
                                 comm);
        break;
    case MPI_REDUCE_RING:
        mpi_reduce_ring_impl(sendbuf, recvbuf, count, dtype, op, root, comm);
        break;
    default:
        mpi_reduce_binomial_impl(sendbuf, recvbuf, count, dtype, op, root,
                                 comm);
        break;
    }

    free(tmp);
    return MPI_SUCCESS;
}

/* ── Allreduce ──────────────────────────────────────────────────────────── */
int mpi_allreduce(const void *sendbuf, void *recvbuf, int count,
                  MpiDatatype dtype, int op, MpiComm comm)
{
    return mpi_allreduce_with_algo(sendbuf, recvbuf, count, dtype, op, comm,
                                   MPI_ALLREDUCE_RING);
}

int mpi_allreduce_with_algo(const void *sendbuf, void *recvbuf, int count,
                             MpiDatatype dtype, int op,
                             MpiComm comm, int algo)
{
    int rank = get_rank(comm);
    int size = get_size(comm);
    int type_size = (int)mpi_type_get_basic_size(dtype);
    if (type_size <= 0) type_size = 4;
    int total = count * type_size;

    if (size <= 1) {
        memcpy(recvbuf, sendbuf, (size_t)total);
        return MPI_SUCCESS;
    }

    switch (algo) {
    case MPI_ALLREDUCE_REDUCE_BCAST:
        mpi_reduce(sendbuf, recvbuf, count, dtype, op, 0, comm);
        mpi_bcast(recvbuf, count, dtype, 0, comm);
        break;
    case MPI_ALLREDUCE_RING:
        mpi_allreduce_ring_impl(sendbuf, recvbuf, count, dtype, op, comm);
        break;
    case MPI_ALLREDUCE_RABENSEIFNER:
        mpi_allreduce_rabenseifner_impl(sendbuf, recvbuf, count, dtype,
                                         op, comm);
        break;
    case MPI_ALLREDUCE_RECURSIVE_DOUBLING: {
        memcpy(recvbuf, sendbuf, (size_t)total);
        for (int d = 0; (1 << d) < size; d++) {
            int partner = rank ^ (1 << d);
            if (partner < size) {
                void *tmp = malloc((size_t)total);
                if (tmp) {
                    mpi_internal_send_enqueue(comm, rank, partner, 5500,
                                              recvbuf, count, dtype);
                    mpi_internal_recv_dequeue(comm, partner, 5500, tmp,
                                              count, dtype,
                                              MPI_STATUS_IGNORE);
                    apply_op(op, dtype, tmp, recvbuf, count);
                    free(tmp);
                }
            }
        }
        break;
    }
    default:
        mpi_allreduce_ring_impl(sendbuf, recvbuf, count, dtype, op, comm);
        break;
    }
    return MPI_SUCCESS;
}

/* ── Allgather ──────────────────────────────────────────────────────────── */
int mpi_allgather(const void *sendbuf, int sendcount, MpiDatatype sendtype,
                  void *recvbuf, int recvcount, MpiDatatype recvtype,
                  MpiComm comm)
{
    int rank = get_rank(comm);
    int size = get_size(comm);
    int stype_size = (int)mpi_type_get_basic_size(sendtype);
    int rtype_size = (int)mpi_type_get_basic_size(recvtype);
    if (stype_size <= 0) stype_size = 4;
    if (rtype_size <= 0) rtype_size = 4;

    memcpy((char *)recvbuf + rank * recvcount * rtype_size, sendbuf,
           (size_t)(sendcount * stype_size));

    for (int i = 0; i < size; i++) {
        mpi_internal_send_enqueue(comm, rank, i, 5100, sendbuf, sendcount,
                                  sendtype);
    }
    for (int i = 0; i < size; i++) {
        mpi_internal_recv_dequeue(comm, i, 5100,
            (char *)recvbuf + i * recvcount * rtype_size,
            recvcount, recvtype, MPI_STATUS_IGNORE);
    }
    return MPI_SUCCESS;
}

/* ── Scatter ────────────────────────────────────────────────────────────── */
int mpi_scatter(const void *sendbuf, int sendcount, MpiDatatype sendtype,
                void *recvbuf, int recvcount, MpiDatatype recvtype,
                int root, MpiComm comm)
{
    int rank = get_rank(comm);
    int size = get_size(comm);
    int stype_size = (int)mpi_type_get_basic_size(sendtype);
    int rtype_size = (int)mpi_type_get_basic_size(recvtype);
    if (stype_size <= 0) stype_size = 4;
    if (rtype_size <= 0) rtype_size = 4;

    if (rank == root) {
        for (int i = 0; i < size; i++) {
            mpi_internal_send_enqueue(comm, root, i, 5200,
                (const char *)sendbuf + i * sendcount * stype_size,
                sendcount, sendtype);
        }
    }
    mpi_internal_recv_dequeue(comm, root, 5200, recvbuf, recvcount,
                              recvtype, MPI_STATUS_IGNORE);
    return MPI_SUCCESS;
}

/* ── Gather ─────────────────────────────────────────────────────────────── */
int mpi_gather(const void *sendbuf, int sendcount, MpiDatatype sendtype,
               void *recvbuf, int recvcount, MpiDatatype recvtype,
               int root, MpiComm comm)
{
    int rank = get_rank(comm);
    int rtype_size = (int)mpi_type_get_basic_size(recvtype);
    if (rtype_size <= 0) rtype_size = 4;

    mpi_internal_send_enqueue(comm, rank, root, 5300, sendbuf, sendcount,
                              sendtype);
    if (rank == root) {
        for (int i = 0; i < get_size(comm); i++) {
            mpi_internal_recv_dequeue(comm, i, 5300,
                (char *)recvbuf + i * recvcount * rtype_size,
                recvcount, recvtype, MPI_STATUS_IGNORE);
        }
    }
    return MPI_SUCCESS;
}

/* ── Reduce-Scatter ─────────────────────────────────────────────────────── */
int mpi_reduce_scatter(const void *sendbuf, void *recvbuf,
                       const int recvcounts[], MpiDatatype dtype,
                       int op, MpiComm comm)
{
    int rank = get_rank(comm);
    int size = get_size(comm);
    int type_size = (int)mpi_type_get_basic_size(dtype);
    if (type_size <= 0) type_size = 4;

    void *allreduce_buf = malloc((size_t)(size * sizeof(int) * type_size));
    if (!allreduce_buf) return MPI_ERR_BUFFER;

    int total = 0;
    for (int i = 0; i < size; i++) total += recvcounts[i];
    mpi_allreduce(sendbuf, allreduce_buf, total, dtype, op, comm);

    int offset = 0;
    for (int i = 0; i < rank; i++) offset += recvcounts[i];
    memcpy(recvbuf, (char *)allreduce_buf + offset * type_size,
           (size_t)(recvcounts[rank] * type_size));

    free(allreduce_buf);
    return MPI_SUCCESS;
}

int mpi_reduce_scatter_block(const void *sendbuf, void *recvbuf,
                              int recvcount, MpiDatatype dtype,
                              int op, MpiComm comm)
{
    int size = get_size(comm);
    int *recvcounts = malloc((size_t)size * sizeof(int));
    if (!recvcounts) return MPI_ERR_BUFFER;
    for (int i = 0; i < size; i++) recvcounts[i] = recvcount;
    int rc = mpi_reduce_scatter(sendbuf, recvbuf, recvcounts, dtype, op, comm);
    free(recvcounts);
    return rc;
}

/* ── All-to-all ─────────────────────────────────────────────────────────── */
int mpi_alltoall(const void *sendbuf, int sendcount, MpiDatatype sendtype,
                 void *recvbuf, int recvcount, MpiDatatype recvtype,
                 MpiComm comm)
{
    int rank = get_rank(comm);
    int size = get_size(comm);
    int stype_size = (int)mpi_type_get_basic_size(sendtype);
    int rtype_size = (int)mpi_type_get_basic_size(recvtype);
    if (stype_size <= 0) stype_size = 4;
    if (rtype_size <= 0) rtype_size = 4;

    for (int i = 0; i < size; i++) {
        mpi_internal_send_enqueue(comm, rank, i, 5400 + i,
            (const char *)sendbuf + i * sendcount * stype_size,
            sendcount, sendtype);
    }
    for (int i = 0; i < size; i++) {
        mpi_internal_recv_dequeue(comm, i, 5400 + rank,
            (char *)recvbuf + i * recvcount * rtype_size,
            recvcount, recvtype, MPI_STATUS_IGNORE);
    }
    return MPI_SUCCESS;
}

int mpi_alltoallv(const void *sendbuf, const int sendcounts[],
                  const int sdispls[], MpiDatatype sendtype,
                  void *recvbuf, const int recvcounts[],
                  const int rdispls[], MpiDatatype recvtype,
                  MpiComm comm)
{
    int rank = get_rank(comm);
    int size = get_size(comm);
    int stype_size = (int)mpi_type_get_basic_size(sendtype);
    int rtype_size = (int)mpi_type_get_basic_size(recvtype);
    if (stype_size <= 0) stype_size = 4;
    if (rtype_size <= 0) rtype_size = 4;

    for (int i = 0; i < size; i++) {
        mpi_internal_send_enqueue(comm, rank, i, 5400 + i,
            (const char *)sendbuf + sdispls[i] * stype_size,
            sendcounts[i], sendtype);
    }
    for (int i = 0; i < size; i++) {
        mpi_internal_recv_dequeue(comm, i, 5400 + rank,
            (char *)recvbuf + rdispls[i] * rtype_size,
            recvcounts[i], recvtype, MPI_STATUS_IGNORE);
    }
    return MPI_SUCCESS;
}

int mpi_alltoallw(const void *sendbuf, const int sendcounts[],
                  const int sdispls[], const MpiDatatype sendtypes[],
                  void *recvbuf, const int recvcounts[],
                  const int rdispls[], const MpiDatatype recvtypes[],
                  MpiComm comm)
{
    int rank = get_rank(comm);
    int size = get_size(comm);

    for (int i = 0; i < size; i++) {
        int ssize = (int)mpi_type_get_basic_size(sendtypes[i]);
        if (ssize <= 0) ssize = 4;
        mpi_internal_send_enqueue(comm, rank, i, 5400 + i,
            (const char *)sendbuf + sdispls[i] * ssize,
            sendcounts[i], sendtypes[i]);
    }
    for (int i = 0; i < size; i++) {
        int rsize = (int)mpi_type_get_basic_size(recvtypes[i]);
        if (rsize <= 0) rsize = 4;
        mpi_internal_recv_dequeue(comm, i, 5400 + rank,
            (char *)recvbuf + rdispls[i] * rsize,
            recvcounts[i], recvtypes[i], MPI_STATUS_IGNORE);
    }
    return MPI_SUCCESS;
}

/* ── Gatherv / Scatterv ─────────────────────────────────────────────────── */
int mpi_gatherv(const void *sendbuf, int sendcount, MpiDatatype sendtype,
                void *recvbuf, const int recvcounts[], const int displs[],
                MpiDatatype recvtype, int root, MpiComm comm)
{
    int rank = get_rank(comm);
    int rtype_size = (int)mpi_type_get_basic_size(recvtype);
    if (rtype_size <= 0) rtype_size = 4;
    mpi_internal_send_enqueue(comm, rank, root, 5301, sendbuf, sendcount,
                              sendtype);
    if (rank == root) {
        for (int i = 0; i < get_size(comm); i++) {
            mpi_internal_recv_dequeue(comm, i, 5301,
                (char *)recvbuf + displs[i] * rtype_size,
                recvcounts[i], recvtype, MPI_STATUS_IGNORE);
        }
    }
    return MPI_SUCCESS;
}

int mpi_scatterv(const void *sendbuf, const int sendcounts[],
                 const int displs[], MpiDatatype sendtype,
                 void *recvbuf, int recvcount, MpiDatatype recvtype,
                 int root, MpiComm comm)
{
    int rank = get_rank(comm);
    int size = get_size(comm);
    int stype_size = (int)mpi_type_get_basic_size(sendtype);
    if (stype_size <= 0) stype_size = 4;

    if (rank == root) {
        for (int i = 0; i < size; i++) {
            mpi_internal_send_enqueue(comm, root, i, 5201,
                (const char *)sendbuf + displs[i] * stype_size,
                sendcounts[i], sendtype);
        }
    }
    mpi_internal_recv_dequeue(comm, root, 5201, recvbuf, recvcount,
                              recvtype, MPI_STATUS_IGNORE);
    return MPI_SUCCESS;
}

/* ── Scan / Exscan ──────────────────────────────────────────────────────── */
int mpi_scan(const void *sendbuf, void *recvbuf, int count,
             MpiDatatype dtype, int op, MpiComm comm)
{
    int rank = get_rank(comm);
    int type_size = (int)mpi_type_get_basic_size(dtype);
    if (type_size <= 0) type_size = 4;
    memcpy(recvbuf, sendbuf, (size_t)(count * type_size));
    for (int i = 0; i < rank; i++) {
        void *tmp = malloc((size_t)(count * type_size));
        if (tmp) {
            mpi_internal_recv_dequeue(comm, i, 5600, tmp, count, dtype,
                                      MPI_STATUS_IGNORE);
            apply_op(op, dtype, tmp, recvbuf, count);
            free(tmp);
        }
    }
    if (rank < get_size(comm) - 1) {
        mpi_internal_send_enqueue(comm, rank, rank + 1, 5600, recvbuf,
                                   count, dtype);
    }
    return MPI_SUCCESS;
}

int mpi_exscan(const void *sendbuf, void *recvbuf, int count,
               MpiDatatype dtype, int op, MpiComm comm)
{
    int rank = get_rank(comm);
    int type_size = (int)mpi_type_get_basic_size(dtype);
    if (type_size <= 0) type_size = 4;

    if (rank == 0) {
        memset(recvbuf, 0, (size_t)(count * type_size));
    } else {
        memcpy(recvbuf, sendbuf, (size_t)(count * type_size));
        for (int i = 0; i < rank - 1; i++) {
            int r; mpi_internal_recv_dequeue(comm, i, 5601, &r, 1,
                                             MPI_INT, MPI_STATUS_IGNORE);
        }
    }
    if (rank < get_size(comm) - 1) {
        mpi_internal_send_enqueue(comm, rank, rank + 1, 5601, recvbuf,
                                   1, MPI_INT);
    }
    return MPI_SUCCESS;
}

/* ── User-defined operations ────────────────────────────────────────────── */
static MpiUserFunction g_user_ops[8];
static int g_user_op_count = 0;

int mpi_op_create(MpiUserFunction function, int commute, MpiOp *op)
{
    (void)commute;
    if (g_user_op_count >= 8) return MPI_ERR_OTHER;
    *op = (MpiOp)(100 + g_user_op_count);
    g_user_ops[g_user_op_count++] = function;
    return MPI_SUCCESS;
}

int mpi_op_free(MpiOp *op)
{
    (void)op;
    return MPI_SUCCESS;
}

void mpi_op_reduce(void *invec, void *inoutvec, int *len, MpiDatatype *dtype,
                    int op)
{
    if (op < 100) {
        apply_op(op, *dtype, invec, inoutvec, *len);
    }
}

/* ── Cost model analysis ────────────────────────────────────────────────── */
double mpi_collective_cost(int operation_id, int p, int n,
                            double alpha, double beta)
{
    double cost = 0.0;
    switch (operation_id) {
    case 0: cost = alpha * log2((double)p) + beta * (double)n; break;
    case 1: cost = alpha * log2((double)p) + beta * (double)n * (double)(p - 1) / (double)p; break;
    case 2: cost = 2.0 * alpha * log2((double)p) + 2.0 * beta * (double)n * (double)(p - 1) / (double)p; break;
    case 3: cost = alpha * log2((double)p) + beta * (double)n * (double)(p - 1) / (double)p; break;
    case 4: cost = alpha * (double)(p - 1) + beta * (double)n * (double)(p - 1) / (double)p; break;
    case 5: cost = alpha * (double)(p - 1) + beta * (double)n * (double)(p - 1) / (double)p; break;
    case 6: cost = 2.0 * alpha * log2((double)p) + 2.0 * beta * (double)n; break;
    default: cost = alpha * (double)p + beta * (double)n; break;
    }
    return cost;
}

/* ── Algorithmic implementations ────────────────────────────────────────── */
void mpi_bcast_flat_tree_impl(void *buf, int count, MpiDatatype dtype,
                               int root, MpiComm comm)
{
    int rank = get_rank(comm);
    int size = get_size(comm);
    if (rank == root) {
        for (int i = 0; i < size; i++) {
            if (i == root) continue;
            mpi_internal_send_enqueue(comm, root, i, 4000, buf, count, dtype);
        }
    } else {
        mpi_internal_recv_dequeue(comm, root, 4000, buf, count, dtype,
                                  MPI_STATUS_IGNORE);
    }
}

void mpi_bcast_binomial_impl(void *buf, int count, MpiDatatype dtype,
                              int root, MpiComm comm)
{
    int rank = get_rank(comm);
    int size = get_size(comm);
    int relative_rank = (rank - root + size) % size;
    int mask = 1;

    while (mask < size) {
        if (relative_rank & mask) {
            int src = (rank - mask + size) % size;
            mpi_internal_recv_dequeue(comm, src, 4001, buf, count, dtype,
                                      MPI_STATUS_IGNORE);
            break;
        }
        mask <<= 1;
    }

    mask >>= 1;
    while (mask > 0) {
        if (relative_rank + mask < size) {
            int dest = (rank + mask) % size;
            mpi_internal_send_enqueue(comm, rank, dest, 4001, buf, count,
                                      dtype);
        }
        mask >>= 1;
    }
}

void mpi_bcast_ring_impl(void *buf, int count, MpiDatatype dtype,
                          int root, MpiComm comm)
{
    int rank = get_rank(comm);
    int size = get_size(comm);
    int prev = (rank - 1 + size) % size;
    int next = (rank + 1) % size;

    if (rank == root) {
        mpi_internal_send_enqueue(comm, root, next, 4002, buf, count, dtype);
        mpi_internal_recv_dequeue(comm, prev, 4002, buf, count, dtype,
                                  MPI_STATUS_IGNORE);
    } else {
        mpi_internal_recv_dequeue(comm, prev, 4002, buf, count, dtype,
                                  MPI_STATUS_IGNORE);
        mpi_internal_send_enqueue(comm, rank, next, 4002, buf, count, dtype);
    }
}

void mpi_reduce_linear_impl(const void *sendbuf, void *recvbuf, int count,
                             MpiDatatype dtype, int op, int root,
                             MpiComm comm)
{
    int rank = get_rank(comm);
    int size = get_size(comm);
    int type_size = (int)mpi_type_get_basic_size(dtype);
    if (type_size <= 0) type_size = 4;

    if (rank == root) {
        memcpy(recvbuf, sendbuf, (size_t)(count * type_size));
        void *tmp = malloc((size_t)(count * type_size));
        if (tmp) {
            for (int i = 0; i < size; i++) {
                if (i == root) continue;
                mpi_internal_recv_dequeue(comm, i, 5001, tmp, count, dtype,
                                          MPI_STATUS_IGNORE);
                apply_op(op, dtype, tmp, recvbuf, count);
            }
            free(tmp);
        }
    } else {
        mpi_internal_send_enqueue(comm, rank, root, 5001, sendbuf, count,
                                  dtype);
    }
}

void mpi_reduce_binomial_impl(const void *sendbuf, void *recvbuf, int count,
                               MpiDatatype dtype, int op, int root,
                               MpiComm comm)
{
    int rank = get_rank(comm);
    int size = get_size(comm);
    int type_size = (int)mpi_type_get_basic_size(dtype);
    if (type_size <= 0) type_size = 4;

    memcpy(recvbuf, sendbuf, (size_t)(count * type_size));
    int mask = 1;
    while (mask < size) {
        int partner = rank ^ mask;
        if (partner < size && partner > rank) {
            void *tmp = malloc((size_t)(count * type_size));
            if (tmp) {
                mpi_internal_send_enqueue(comm, rank, partner, 5002, recvbuf,
                                          count, dtype);
                mpi_internal_recv_dequeue(comm, partner, 5002, tmp, count,
                                          dtype, MPI_STATUS_IGNORE);
                apply_op(op, dtype, tmp, recvbuf, count);
                free(tmp);
            }
        } else if (partner < size && partner < rank) {
            void *tmp = malloc((size_t)(count * type_size));
            if (tmp) {
                mpi_internal_recv_dequeue(comm, partner, 5002, tmp, count,
                                          dtype, MPI_STATUS_IGNORE);
                mpi_internal_send_enqueue(comm, rank, partner, 5002, recvbuf,
                                          count, dtype);
                apply_op(op, dtype, tmp, recvbuf, count);
                free(tmp);
            }
        }
        mask <<= 1;
    }
}

void mpi_reduce_ring_impl(const void *sendbuf, void *recvbuf, int count,
                           MpiDatatype dtype, int op, int root,
                           MpiComm comm)
{
    int rank = get_rank(comm);
    int size = get_size(comm);
    int type_size = (int)mpi_type_get_basic_size(dtype);
    if (type_size <= 0) type_size = 4;

    memcpy(recvbuf, sendbuf, (size_t)(count * type_size));
    int prev = (rank - 1 + size) % size;
    int next = (rank + 1) % size;
    void *tmp = malloc((size_t)(count * type_size));

    if (tmp) {
        for (int step = 0; step < size - 1; step++) {
            mpi_internal_send_enqueue(comm, rank, next, 5003, recvbuf, count,
                                      dtype);
            mpi_internal_recv_dequeue(comm, prev, 5003, tmp, count, dtype,
                                      MPI_STATUS_IGNORE);
            apply_op(op, dtype, tmp, recvbuf, count);
        }
        free(tmp);
    }
}

void mpi_allreduce_ring_impl(const void *sendbuf, void *recvbuf, int count,
                              MpiDatatype dtype, int op, MpiComm comm)
{
    mpi_reduce_ring_impl(sendbuf, recvbuf, count, dtype, op, 0, comm);
    mpi_bcast_ring_impl(recvbuf, count, dtype, 0, comm);
}

void mpi_allreduce_rabenseifner_impl(const void *sendbuf, void *recvbuf,
                                      int count, MpiDatatype dtype, int op,
                                      MpiComm comm)
{
    int size = get_size(comm);
    int type_size = (int)mpi_type_get_basic_size(dtype);
    if (type_size <= 0) type_size = 4;

    mpi_reduce_scatter_block(sendbuf, recvbuf, count / size, dtype, op, comm);
    void *tmp = malloc((size_t)(count * type_size));
    if (tmp) {
        memcpy(tmp, recvbuf, (size_t)((count / size) * type_size));
        mpi_allgather(tmp, count / size, dtype, recvbuf, count / size, dtype,
                      comm);
        free(tmp);
    }
}

void mpi_barrier_tree_impl(MpiComm comm)
{
    int rank = get_rank(comm);
    int size = get_size(comm);
    char dummy = 0;

    int d = 0;
    while ((1 << d) < size) {
        int child = rank + (1 << d);
        if (child < size) {
            mpi_internal_recv_dequeue(comm, child, 7002, &dummy, 1, MPI_CHAR,
                                      MPI_STATUS_IGNORE);
        }
        d++;
    }

    if (rank > 0) {
        int parent = rank - (rank & (1 << (31 - __builtin_clz(rank))));
        if (parent < 0) parent = 0;
        mpi_internal_send_enqueue(comm, rank, parent, 7002, &dummy, 1,
                                  MPI_CHAR);
    }

    d = 0;
    while ((1 << d) < size) {
        int child = rank + (1 << d);
        if (child < size) {
            mpi_internal_send_enqueue(comm, rank, child, 7003, &dummy, 1,
                                      MPI_CHAR);
        }
        d++;
    }

    if (rank > 0) {
        int parent = rank - (rank & (1 << (31 - __builtin_clz(rank))));
        if (parent < 0) parent = 0;
        mpi_internal_recv_dequeue(comm, parent, 7003, &dummy, 1, MPI_CHAR,
                                  MPI_STATUS_IGNORE);
    }
}

void mpi_barrier_dissemination_impl(MpiComm comm)
{
    int rank = get_rank(comm);
    int size = get_size(comm);
    char dummy = 0;

    for (int k = 0; (1 << k) < size; k++) {
        int src = (rank - (1 << k) + size) % size;
        int dst = (rank + (1 << k)) % size;
        mpi_internal_send_enqueue(comm, rank, dst, 7004, &dummy, 1, MPI_CHAR);
        mpi_internal_recv_dequeue(comm, src, 7004, &dummy, 1, MPI_CHAR,
                                  MPI_STATUS_IGNORE);
    }
}

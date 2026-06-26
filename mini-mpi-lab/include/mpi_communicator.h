#ifndef MPI_COMMUNICATOR_H
#define MPI_COMMUNICATOR_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "mpi_point_to_point.h"

/* ── Predefined communicator constants ──────────────────────────────────── */
#define MPI_COMM_WORLD   ((MpiComm)0)
#define MPI_COMM_SELF    ((MpiComm)1)
#define MPI_COMM_NULL    ((MpiComm)(-1))

/* ── Group constants ────────────────────────────────────────────────────── */
#define MPI_GROUP_NULL   ((MpiGroup)(-1))
#define MPI_GROUP_EMPTY  ((MpiGroup)0)

/* ── Compare results ────────────────────────────────────────────────────── */
#define MPI_IDENT      0
#define MPI_CONGRUENT  1
#define MPI_SIMILAR    2
#define MPI_UNEQUAL    3

/* ── Topology flags ─────────────────────────────────────────────────────── */
#define MPI_CART  1
#define MPI_GRAPH 2

#define MPI_CART_MAX_DIMS     7
#define MPI_CART_NO_PERIODIC  0
#define MPI_CART_PERIODIC     1

#define MPI_MAX_DIMS          16

/* ── Undefined sentinel ─────────────────────────────────────────────────── */
#define MPI_UNDEFINED    (-32766)
#define MPI_PROC_NULL    (-1)
#define MPI_ROOT         0

/* ── Cartesian topology descriptor ──────────────────────────────────────── */
typedef struct MpiCartTopology {
    int   num_dims;
    int   dims[MPI_CART_MAX_DIMS];
    int   periods[MPI_CART_MAX_DIMS];
    int   coords[MPI_CART_MAX_DIMS];
    bool  reorder;
} MpiCartTopology;

/* ── Graph topology descriptor ──────────────────────────────────────────── */
typedef struct MpiGraphTopology {
    int   num_nodes;
    int   num_edges;
    int  *index;
    int  *edges;
} MpiGraphTopology;

/* ── Neighbor info (for graph neighbor collectives) ─────────────────────── */
typedef struct MpiNeighborInfo {
    int   source;
    int   dest;
    int   weight;
} MpiNeighborInfo;

/* ── Distributed graph topology ─────────────────────────────────────────── */
typedef struct MpiDistGraphTopology {
    int   indegree;
    int   outdegree;
    int   total_indegree;
    int   total_outdegree;
    int  *in_sources;
    int  *in_weights;
    int  *out_dests;
    int  *out_weights;
} MpiDistGraphTopology;

/* ── Communicator management ────────────────────────────────────────────── */
int mpi_comm_dup(MpiComm comm, MpiComm *newcomm);
int mpi_comm_dup_with_info(MpiComm comm, void *info, MpiComm *newcomm);
int mpi_comm_free(MpiComm *comm);
int mpi_comm_split(MpiComm comm, int color, int key, MpiComm *newcomm);
int mpi_comm_split_type(MpiComm comm, int split_type, int key, void *info,
                        MpiComm *newcomm);
int mpi_comm_create(MpiComm comm, MpiGroup group, MpiComm *newcomm);
int mpi_comm_create_group(MpiComm comm, MpiGroup group, int tag,
                          MpiComm *newcomm);
int mpi_comm_compare(MpiComm comm1, MpiComm comm2, int *result);
int mpi_comm_test_inter(MpiComm comm, int *flag);
int mpi_comm_remote_size(MpiComm comm, int *size);
int mpi_comm_remote_group(MpiComm comm, MpiGroup *group);

/* ── Group management ───────────────────────────────────────────────────── */
int mpi_comm_group(MpiComm comm, MpiGroup *group);
int mpi_group_incl(MpiGroup group, int n, const int ranks[], MpiGroup *newgroup);
int mpi_group_excl(MpiGroup group, int n, const int ranks[], MpiGroup *newgroup);
int mpi_group_range_incl(MpiGroup group, int n, int ranges[][3],
                         MpiGroup *newgroup);
int mpi_group_range_excl(MpiGroup group, int n, int ranges[][3],
                         MpiGroup *newgroup);
int mpi_group_free(MpiGroup *group);
int mpi_group_size(MpiGroup group, int *size);
int mpi_group_rank(MpiGroup group, int *rank);
int mpi_group_translate_ranks(MpiGroup group1, int n, const int ranks1[],
                              MpiGroup group2, int ranks2[]);
int mpi_group_union(MpiGroup group1, MpiGroup group2, MpiGroup *newgroup);
int mpi_group_intersection(MpiGroup group1, MpiGroup group2, MpiGroup *newgroup);
int mpi_group_difference(MpiGroup group1, MpiGroup group2, MpiGroup *newgroup);
int mpi_group_compare(MpiGroup group1, MpiGroup group2, int *result);

/* ── Intercommunicator ──────────────────────────────────────────────────── */
int mpi_intercomm_create(MpiComm local_comm, int local_leader,
                         MpiComm peer_comm, int remote_leader, int tag,
                         MpiComm *newintercomm);
int mpi_intercomm_merge(MpiComm intercomm, int high, MpiComm *newintracomm);

/* ── Cartesian topology ─────────────────────────────────────────────────── */
int mpi_cart_create(MpiComm comm_old, int ndims, const int dims[],
                    const int periods[], int reorder, MpiComm *comm_cart);
int mpi_cart_get(MpiComm comm, int maxdims, int dims[], int periods[],
                 int coords[]);
int mpi_cart_rank(MpiComm comm, const int coords[], int *rank);
int mpi_cart_coords(MpiComm comm, int rank, int maxdims, int coords[]);
int mpi_cart_shift(MpiComm comm, int direction, int disp,
                   int *rank_source, int *rank_dest);
int mpi_cart_sub(MpiComm comm, const int remain_dims[], MpiComm *newcomm);
int mpi_cart_map(MpiComm comm, int ndims, const int dims[],
                 const int periods[], int *newrank);
int mpi_cartdim_get(MpiComm comm, int *ndims);
int mpi_dims_create(int nnodes, int ndims, int dims[]);

/* ── Graph topology ─────────────────────────────────────────────────────── */
int mpi_graph_create(MpiComm comm_old, int nnodes, const int index[],
                     const int edges[], int reorder, MpiComm *comm_graph);
int mpi_graph_get(MpiComm comm, int maxindex, int maxedges,
                  int index[], int edges[]);
int mpi_graph_neighbors_count(MpiComm comm, int rank, int *nneighbors);
int mpi_graph_neighbors(MpiComm comm, int rank, int maxneighbors,
                        int neighbors[]);
int mpi_graph_map(MpiComm comm, int nnodes, const int index[],
                  const int edges[], int *newrank);

/* ── Distributed graph topology ─────────────────────────────────────────── */
int mpi_dist_graph_create(MpiComm comm_old, int n_sources,
                          const int sources[], const int degrees[],
                          int n_dests, const int destinations[],
                          const int dest_weights[], void *info, int reorder,
                          MpiComm *comm_dist_graph);
int mpi_dist_graph_neighbors_count(MpiComm comm, int *indegree,
                                   int *outdegree, int *weighted);
int mpi_dist_graph_neighbors(MpiComm comm, int maxindegree, int sources[],
                              int sourceweights[], int maxoutdegree,
                              int destinations[], int destweights[]);

/* ── Neighbor collectives (topology-aware) ──────────────────────────────── */
int mpi_neighbor_allgather(const void *sendbuf, int sendcount,
                            MpiDatatype sendtype, void *recvbuf,
                            int recvcount, MpiDatatype recvtype,
                            MpiComm comm);
int mpi_neighbor_alltoall(const void *sendbuf, int sendcount,
                           MpiDatatype sendtype, void *recvbuf,
                           int recvcount, MpiDatatype recvtype,
                           MpiComm comm);
int mpi_neighbor_alltoallv(const void *sendbuf, const int sendcounts[],
                            const int sdispls[], MpiDatatype sendtype,
                            void *recvbuf, const int recvcounts[],
                            const int rdispls[], MpiDatatype recvtype,
                            MpiComm comm);
int mpi_neighbor_alltoallw(const void *sendbuf, const int sendcounts[],
                            const void *sdispls, const MpiDatatype sendtypes[],
                            void *recvbuf, const int recvcounts[],
                            const void *rdispls, const MpiDatatype recvtypes[],
                            MpiComm comm);

/* ── Additional communicator utilities ──────────────────────────────────── */
int mpi_comm_set_name(MpiComm comm, const char *name);
int mpi_comm_get_name(MpiComm comm, char *name, int *len);
int mpi_comm_get_attr(MpiComm comm, int keyval, void *attr_val, int *flag);
int mpi_comm_set_attr(MpiComm comm, int keyval, void *attr_val);

#endif /* MPI_COMMUNICATOR_H */

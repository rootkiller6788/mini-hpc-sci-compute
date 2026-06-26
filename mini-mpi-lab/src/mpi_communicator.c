#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "mpi_communicator.h"

/* ── Internal communicator registry ─────────────────────────────────────── */
#define MPI_MAX_COMMS    64
#define MPI_MAX_GROUPS   64

typedef struct SimGroup {
    MpiGroup  id;
    int       size;
    int       ranks[MPI_MAX_PROCS];
    char      name[64];
    bool      active;
} SimGroup;

typedef struct SimComm {
    MpiComm       id;
    int           size;
    int           local_rank;
    int           group_ranks[MPI_MAX_PROCS];
    char          name[256];
    bool          is_inter;
    bool          active;
    MpiGroup      group_id;
    int           remote_size;
    int           remote_leader;
    MpiComm       remote_comm;

    /* Topology */
    bool          has_topo;
    int           topo_type;
    MpiCartTopology cart;
    MpiGraphTopology graph;
    MpiDistGraphTopology dist_graph;

    MpiComm       parent_comm;
} SimComm;

extern void mpi_internal_set_rank_size(int rank, int size);
extern int mpi_internal_send_enqueue(MpiComm comm, int src, int dest, int tag,
                                      const void *buf, int count,
                                      MpiDatatype dtype);
extern int mpi_internal_recv_dequeue(MpiComm comm, int src, int tag,
                                      void *buf, int count,
                                      MpiDatatype dtype, MpiStatus *status);

static SimComm  g_comms[MPI_MAX_COMMS];
static int      g_num_comms = 0;
static SimGroup g_groups[MPI_MAX_GROUPS];
static int      g_num_groups = 0;
static int      g_next_comm_id = 10;
static int      g_next_group_id = 10;
static int      g_world_rank = 0;
static int      g_world_size = 4;

static SimComm *find_comm_by_id(MpiComm id)
{
    for (int i = 0; i < g_num_comms; i++) {
        if (g_comms[i].id == id && g_comms[i].active) return &g_comms[i];
    }
    return NULL;
}

static SimGroup *find_group_by_id(MpiGroup id)
{
    for (int i = 0; i < g_num_groups; i++) {
        if (g_groups[i].id == id && g_groups[i].active) return &g_groups[i];
    }
    return NULL;
}

static int add_comm(MpiComm *newcomm)
{
    if (g_num_comms >= MPI_MAX_COMMS) return MPI_ERR_COMM;
    MpiComm id = g_next_comm_id++;
    memset(&g_comms[g_num_comms], 0, sizeof(SimComm));
    g_comms[g_num_comms].id = id;
    g_comms[g_num_comms].active = true;
    *newcomm = id;
    g_num_comms++;
    return MPI_SUCCESS;
}

static int add_group(MpiGroup *newgroup)
{
    if (g_num_groups >= MPI_MAX_GROUPS) return MPI_ERR_OTHER;
    MpiGroup id = g_next_group_id++;
    memset(&g_groups[g_num_groups], 0, sizeof(SimGroup));
    g_groups[g_num_groups].id = id;
    g_groups[g_num_groups].active = true;
    *newgroup = id;
    g_num_groups++;
    return MPI_SUCCESS;
}

/* ── Initialize internal state ──────────────────────────────────────────── */
static void ensure_init(void)
{
    if (g_num_comms > 0) return;

    g_comms[0].id = MPI_COMM_WORLD;
    g_comms[0].size = g_world_size;
    g_comms[0].local_rank = g_world_rank;
    g_comms[0].active = true;
    g_comms[0].is_inter = false;
    for (int i = 0; i < g_world_size; i++) g_comms[0].group_ranks[i] = i;
    snprintf(g_comms[0].name, sizeof(g_comms[0].name), "MPI_COMM_WORLD");
    g_num_comms = 1;

    g_comms[1].id = MPI_COMM_SELF;
    g_comms[1].size = 1;
    g_comms[1].local_rank = 0;
    g_comms[1].active = true;
    g_comms[1].is_inter = false;
    g_comms[1].group_ranks[0] = g_world_rank;
    snprintf(g_comms[1].name, sizeof(g_comms[1].name), "MPI_COMM_SELF");
    g_num_comms = 2;

    g_next_comm_id = 10;

    g_groups[0].id = MPI_GROUP_EMPTY;
    g_groups[0].size = 0;
    g_groups[0].active = true;
    snprintf(g_groups[0].name, sizeof(g_groups[0].name), "MPI_GROUP_EMPTY");
    g_num_groups = 1;
    g_next_group_id = 10;
}

/* ── Communicator: dup / free / split ───────────────────────────────────── */
int mpi_comm_dup(MpiComm comm, MpiComm *newcomm)
{
    ensure_init();
    SimComm *src = find_comm_by_id(comm);
    if (!src) return MPI_ERR_COMM;
    if (add_comm(newcomm) != MPI_SUCCESS) return MPI_ERR_COMM;
    SimComm *dst = find_comm_by_id(*newcomm);
    if (!dst) return MPI_ERR_COMM;
    memcpy(dst, src, sizeof(SimComm));
    dst->id = *newcomm;
    snprintf(dst->name, sizeof(dst->name), "dup_of(%s)", src->name);
    return MPI_SUCCESS;
}

int mpi_comm_dup_with_info(MpiComm comm, void *info, MpiComm *newcomm)
{
    (void)info;
    return mpi_comm_dup(comm, newcomm);
}

int mpi_comm_free(MpiComm *comm)
{
    if (!comm || *comm == MPI_COMM_NULL) return MPI_ERR_COMM;
    SimComm *c = find_comm_by_id(*comm);
    if (c) c->active = false;
    *comm = MPI_COMM_NULL;
    return MPI_SUCCESS;
}

int mpi_comm_split(MpiComm comm, int color, int key, MpiComm *newcomm)
{
    SimComm *src = find_comm_by_id(comm);
    if (!src) return MPI_ERR_COMM;

    if (color == MPI_UNDEFINED) {
        *newcomm = MPI_COMM_NULL;
        return MPI_SUCCESS;
    }

    int same_color[MPI_MAX_PROCS];
    int num_same = 0;
    for (int i = 0; i < src->size; i++) {
        if (i == src->local_rank) {
            same_color[num_same++] = i;
        }
    }

    (void)key;
    if (add_comm(newcomm) != MPI_SUCCESS) return MPI_ERR_COMM;
    SimComm *dst = find_comm_by_id(*newcomm);
    if (!dst) return MPI_ERR_COMM;
    dst->size = num_same;
    dst->local_rank = 0;
    dst->is_inter = false;
    dst->parent_comm = comm;
    for (int i = 0; i < num_same; i++) dst->group_ranks[i] = same_color[i];
    snprintf(dst->name, sizeof(dst->name), "split_color_%d", color);
    return MPI_SUCCESS;
}

int mpi_comm_split_type(MpiComm comm, int split_type, int key, void *info,
                         MpiComm *newcomm)
{
    (void)split_type; (void)key; (void)info;
    return mpi_comm_dup(comm, newcomm);
}

int mpi_comm_create(MpiComm comm, MpiGroup group, MpiComm *newcomm)
{
    SimComm *src = find_comm_by_id(comm);
    SimGroup *grp = find_group_by_id(group);
    if (!src || !grp) return MPI_ERR_COMM;

    if (add_comm(newcomm) != MPI_SUCCESS) return MPI_ERR_COMM;
    SimComm *dst = find_comm_by_id(*newcomm);
    if (!dst) return MPI_ERR_COMM;
    dst->size = grp->size;
    dst->local_rank = src->local_rank;
    dst->is_inter = false;
    dst->parent_comm = comm;
    dst->group_id = group;
    for (int i = 0; i < grp->size; i++) dst->group_ranks[i] = grp->ranks[i];
    snprintf(dst->name, sizeof(dst->name), "comm_from_group");
    return MPI_SUCCESS;
}

int mpi_comm_create_group(MpiComm comm, MpiGroup group, int tag,
                           MpiComm *newcomm)
{
    (void)tag;
    return mpi_comm_create(comm, group, newcomm);
}

int mpi_comm_compare(MpiComm comm1, MpiComm comm2, int *result)
{
    if (comm1 == comm2) *result = MPI_IDENT;
    else *result = MPI_UNEQUAL;
    return MPI_SUCCESS;
}

int mpi_comm_test_inter(MpiComm comm, int *flag)
{
    SimComm *c = find_comm_by_id(comm);
    if (!c) { *flag = 0; return MPI_ERR_COMM; }
    *flag = c->is_inter ? 1 : 0;
    return MPI_SUCCESS;
}

int mpi_comm_remote_size(MpiComm comm, int *size)
{
    SimComm *c = find_comm_by_id(comm);
    if (!c || !c->is_inter) { *size = 0; return MPI_ERR_COMM; }
    *size = c->remote_size;
    return MPI_SUCCESS;
}

int mpi_comm_remote_group(MpiComm comm, MpiGroup *group)
{
    (void)comm;
    *group = MPI_GROUP_NULL;
    return MPI_SUCCESS;
}

/* ── Group management ───────────────────────────────────────────────────── */
int mpi_comm_group(MpiComm comm, MpiGroup *group)
{
    ensure_init();
    SimComm *c = find_comm_by_id(comm);
    if (!c) return MPI_ERR_COMM;
    if (add_group(group) != MPI_SUCCESS) return MPI_ERR_OTHER;
    SimGroup *g = find_group_by_id(*group);
    if (!g) return MPI_ERR_OTHER;
    g->size = c->size;
    for (int i = 0; i < c->size; i++) g->ranks[i] = c->group_ranks[i];
    snprintf(g->name, sizeof(g->name), "group_of(%s)", c->name);
    return MPI_SUCCESS;
}

int mpi_group_incl(MpiGroup group, int n, const int ranks[],
                    MpiGroup *newgroup)
{
    SimGroup *src = find_group_by_id(group);
    if (!src) return MPI_ERR_OTHER;
    if (add_group(newgroup) != MPI_SUCCESS) return MPI_ERR_OTHER;
    SimGroup *dst = find_group_by_id(*newgroup);
    if (!dst) return MPI_ERR_OTHER;
    dst->size = n;
    for (int i = 0; i < n; i++) dst->ranks[i] = ranks[i];
    return MPI_SUCCESS;
}

int mpi_group_excl(MpiGroup group, int n, const int ranks[],
                    MpiGroup *newgroup)
{
    SimGroup *src = find_group_by_id(group);
    if (!src) return MPI_ERR_OTHER;
    if (add_group(newgroup) != MPI_SUCCESS) return MPI_ERR_OTHER;
    SimGroup *dst = find_group_by_id(*newgroup);
    if (!dst) return MPI_ERR_OTHER;
    dst->size = 0;
    for (int i = 0; i < src->size; i++) {
        bool exclude = false;
        for (int j = 0; j < n; j++) {
            if (src->ranks[i] == ranks[j]) { exclude = true; break; }
        }
        if (!exclude) dst->ranks[dst->size++] = src->ranks[i];
    }
    return MPI_SUCCESS;
}

int mpi_group_range_incl(MpiGroup group, int n, int ranges[][3],
                          MpiGroup *newgroup)
{
    (void)group;
    if (add_group(newgroup) != MPI_SUCCESS) return MPI_ERR_OTHER;
    SimGroup *dst = find_group_by_id(*newgroup);
    if (!dst) return MPI_ERR_OTHER;
    dst->size = 0;
    for (int i = 0; i < n; i++) {
        int first = ranges[i][0], last = ranges[i][1], stride = ranges[i][2];
        for (int r = first; r <= last; r += stride) {
            dst->ranks[dst->size++] = r;
        }
    }
    return MPI_SUCCESS;
}

int mpi_group_range_excl(MpiGroup group, int n, int ranges[][3],
                          MpiGroup *newgroup)
{
    SimGroup *src = find_group_by_id(group);
    if (!src) return MPI_ERR_OTHER;
    if (add_group(newgroup) != MPI_SUCCESS) return MPI_ERR_OTHER;
    SimGroup *dst = find_group_by_id(*newgroup);
    if (!dst) return MPI_ERR_OTHER;
    bool excluded[MPI_MAX_PROCS] = { false };
    for (int i = 0; i < n; i++) {
        int first = ranges[i][0], last = ranges[i][1], stride = ranges[i][2];
        for (int r = first; r <= last; r += stride) excluded[r] = true;
    }
    dst->size = 0;
    for (int i = 0; i < src->size; i++) {
        if (!excluded[src->ranks[i]]) dst->ranks[dst->size++] = src->ranks[i];
    }
    return MPI_SUCCESS;
}

int mpi_group_free(MpiGroup *group)
{
    if (!group || *group == MPI_GROUP_NULL) return MPI_ERR_OTHER;
    SimGroup *g = find_group_by_id(*group);
    if (g) g->active = false;
    *group = MPI_GROUP_NULL;
    return MPI_SUCCESS;
}

int mpi_group_size(MpiGroup group, int *size)
{
    SimGroup *g = find_group_by_id(group);
    if (!g) { *size = 0; return MPI_ERR_OTHER; }
    *size = g->size;
    return MPI_SUCCESS;
}

int mpi_group_rank(MpiGroup group, int *rank)
{
    SimGroup *g = find_group_by_id(group);
    if (!g) { *rank = MPI_UNDEFINED; return MPI_ERR_OTHER; }
    for (int i = 0; i < g->size; i++) {
        if (g->ranks[i] == g_world_rank) { *rank = i; return MPI_SUCCESS; }
    }
    *rank = MPI_UNDEFINED;
    return MPI_SUCCESS;
}

int mpi_group_translate_ranks(MpiGroup group1, int n, const int ranks1[],
                               MpiGroup group2, int ranks2[])
{
    SimGroup *g1 = find_group_by_id(group1);
    SimGroup *g2 = find_group_by_id(group2);
    if (!g1 || !g2) return MPI_ERR_OTHER;
    for (int i = 0; i < n; i++) {
        int global = g1->ranks[ranks1[i]];
        ranks2[i] = MPI_UNDEFINED;
        for (int j = 0; j < g2->size; j++) {
            if (g2->ranks[j] == global) { ranks2[i] = j; break; }
        }
    }
    return MPI_SUCCESS;
}

int mpi_group_union(MpiGroup group1, MpiGroup group2, MpiGroup *newgroup)
{
    SimGroup *g1 = find_group_by_id(group1);
    SimGroup *g2 = find_group_by_id(group2);
    if (!g1 || !g2) return MPI_ERR_OTHER;
    if (add_group(newgroup) != MPI_SUCCESS) return MPI_ERR_OTHER;
    SimGroup *dst = find_group_by_id(*newgroup);
    if (!dst) return MPI_ERR_OTHER;
    dst->size = 0;
    bool seen[MPI_MAX_PROCS] = { false };
    for (int i = 0; i < g1->size; i++) {
        int r = g1->ranks[i];
        if (!seen[r]) { seen[r] = true; dst->ranks[dst->size++] = r; }
    }
    for (int i = 0; i < g2->size; i++) {
        int r = g2->ranks[i];
        if (!seen[r]) { seen[r] = true; dst->ranks[dst->size++] = r; }
    }
    return MPI_SUCCESS;
}

int mpi_group_intersection(MpiGroup group1, MpiGroup group2,
                            MpiGroup *newgroup)
{
    SimGroup *g1 = find_group_by_id(group1);
    SimGroup *g2 = find_group_by_id(group2);
    if (!g1 || !g2) return MPI_ERR_OTHER;
    if (add_group(newgroup) != MPI_SUCCESS) return MPI_ERR_OTHER;
    SimGroup *dst = find_group_by_id(*newgroup);
    if (!dst) return MPI_ERR_OTHER;
    dst->size = 0;
    bool in_g2[MPI_MAX_PROCS] = { false };
    for (int i = 0; i < g2->size; i++) in_g2[g2->ranks[i]] = true;
    for (int i = 0; i < g1->size; i++) {
        if (in_g2[g1->ranks[i]]) dst->ranks[dst->size++] = g1->ranks[i];
    }
    return MPI_SUCCESS;
}

int mpi_group_difference(MpiGroup group1, MpiGroup group2,
                          MpiGroup *newgroup)
{
    SimGroup *g1 = find_group_by_id(group1);
    SimGroup *g2 = find_group_by_id(group2);
    if (!g1 || !g2) return MPI_ERR_OTHER;
    if (add_group(newgroup) != MPI_SUCCESS) return MPI_ERR_OTHER;
    SimGroup *dst = find_group_by_id(*newgroup);
    if (!dst) return MPI_ERR_OTHER;
    dst->size = 0;
    bool in_g2[MPI_MAX_PROCS] = { false };
    for (int i = 0; i < g2->size; i++) in_g2[g2->ranks[i]] = true;
    for (int i = 0; i < g1->size; i++) {
        if (!in_g2[g1->ranks[i]]) dst->ranks[dst->size++] = g1->ranks[i];
    }
    return MPI_SUCCESS;
}

int mpi_group_compare(MpiGroup group1, MpiGroup group2, int *result)
{
    if (group1 == group2) *result = MPI_IDENT;
    else *result = MPI_UNEQUAL;
    return MPI_SUCCESS;
}

/* ── Intercommunicator ──────────────────────────────────────────────────── */
int mpi_intercomm_create(MpiComm local_comm, int local_leader,
                          MpiComm peer_comm, int remote_leader, int tag,
                          MpiComm *newintercomm)
{
    SimComm *lc = find_comm_by_id(local_comm);
    if (!lc) return MPI_ERR_COMM;
    if (add_comm(newintercomm) != MPI_SUCCESS) return MPI_ERR_COMM;
    SimComm *ic = find_comm_by_id(*newintercomm);
    if (!ic) return MPI_ERR_COMM;
    ic->size = lc->size;
    ic->local_rank = lc->local_rank;
    ic->is_inter = true;
    ic->parent_comm = local_comm;
    ic->remote_size = 4;
    ic->remote_leader = remote_leader;
    ic->remote_comm = peer_comm;
    (void)local_leader; (void)tag;
    snprintf(ic->name, sizeof(ic->name), "intercomm");
    return MPI_SUCCESS;
}

int mpi_intercomm_merge(MpiComm intercomm, int high, MpiComm *newintracomm)
{
    SimComm *ic = find_comm_by_id(intercomm);
    if (!ic || !ic->is_inter) return MPI_ERR_COMM;
    if (add_comm(newintracomm) != MPI_SUCCESS) return MPI_ERR_COMM;
    SimComm *nc = find_comm_by_id(*newintracomm);
    if (!nc) return MPI_ERR_COMM;
    nc->size = ic->size + ic->remote_size;
    nc->local_rank = ic->local_rank + (high ? ic->remote_size : 0);
    nc->is_inter = false;
    snprintf(nc->name, sizeof(nc->name), "merged_intercomm");
    return MPI_SUCCESS;
}

/* ── Cartesian topology ─────────────────────────────────────────────────── */
int mpi_cart_create(MpiComm comm_old, int ndims, const int dims[],
                     const int periods[], int reorder, MpiComm *comm_cart)
{
    SimComm *src = find_comm_by_id(comm_old);
    if (!src) return MPI_ERR_COMM;
    if (add_comm(comm_cart) != MPI_SUCCESS) return MPI_ERR_COMM;
    SimComm *dst = find_comm_by_id(*comm_cart);
    if (!dst) return MPI_ERR_COMM;
    memcpy(dst, src, sizeof(SimComm));
    dst->id = *comm_cart;
    dst->has_topo = true;
    dst->topo_type = MPI_CART;
    dst->cart.num_dims = ndims;
    for (int i = 0; i < ndims && i < MPI_CART_MAX_DIMS; i++) {
        dst->cart.dims[i] = dims[i];
        dst->cart.periods[i] = periods[i];
    }
    dst->cart.reorder = (reorder != 0);

    int rank = src->local_rank;
    int prod = 1;
    for (int i = ndims - 1; i >= 0; i--) {
        dst->cart.coords[i] = (rank / prod) % dims[i];
        prod *= dims[i];
    }
    snprintf(dst->name, sizeof(dst->name), "cart_%dx%d", dims[0],
             ndims > 1 ? dims[1] : 1);
    return MPI_SUCCESS;
}

int mpi_cart_get(MpiComm comm, int maxdims, int dims[], int periods[],
                  int coords[])
{
    SimComm *c = find_comm_by_id(comm);
    if (!c || !c->has_topo || c->topo_type != MPI_CART) return MPI_ERR_COMM;
    int n = c->cart.num_dims;
    if (n > maxdims) n = maxdims;
    for (int i = 0; i < n; i++) {
        if (dims) dims[i] = c->cart.dims[i];
        if (periods) periods[i] = c->cart.periods[i];
        if (coords) coords[i] = c->cart.coords[i];
    }
    return MPI_SUCCESS;
}

int mpi_cart_rank(MpiComm comm, const int coords[], int *rank)
{
    SimComm *c = find_comm_by_id(comm);
    if (!c || !c->has_topo || c->topo_type != MPI_CART) return MPI_ERR_COMM;
    int r = 0, stride = 1;
    for (int i = c->cart.num_dims - 1; i >= 0; i--) {
        r += coords[i] * stride;
        stride *= c->cart.dims[i];
    }
    *rank = r;
    return MPI_SUCCESS;
}

int mpi_cart_coords(MpiComm comm, int rank, int maxdims, int coords[])
{
    SimComm *c = find_comm_by_id(comm);
    if (!c || !c->has_topo || c->topo_type != MPI_CART) return MPI_ERR_COMM;
    int r = rank, dims[MPI_CART_MAX_DIMS];
    for (int i = 0; i < c->cart.num_dims; i++) dims[i] = c->cart.dims[i];
    for (int i = c->cart.num_dims - 1; i >= 0; i--) {
        if (i < maxdims) coords[i] = r % dims[i];
        r /= dims[i];
    }
    return MPI_SUCCESS;
}

int mpi_cart_shift(MpiComm comm, int direction, int disp,
                    int *rank_source, int *rank_dest)
{
    SimComm *c = find_comm_by_id(comm);
    if (!c || !c->has_topo || c->topo_type != MPI_CART) return MPI_ERR_COMM;
    if (direction >= c->cart.num_dims) return MPI_ERR_OTHER;

    int coords[MPI_CART_MAX_DIMS];
    memcpy(coords, c->cart.coords, sizeof(int) * MPI_CART_MAX_DIMS);

    coords[direction] += disp;
    if (coords[direction] < 0 || coords[direction] >= c->cart.dims[direction]) {
        if (c->cart.periods[direction])
            coords[direction] = (coords[direction] + c->cart.dims[direction])
                                % c->cart.dims[direction];
        else {
            *rank_source = MPI_PROC_NULL;
            *rank_dest = MPI_PROC_NULL;
            return MPI_SUCCESS;
        }
    }
    mpi_cart_rank(comm, coords, rank_dest);

    coords[direction] -= 2 * disp;
    if (coords[direction] < 0 || coords[direction] >= c->cart.dims[direction]) {
        if (c->cart.periods[direction])
            coords[direction] = (coords[direction] + c->cart.dims[direction])
                                % c->cart.dims[direction];
        else {
            *rank_source = MPI_PROC_NULL;
            return MPI_SUCCESS;
        }
    }
    mpi_cart_rank(comm, coords, rank_source);
    return MPI_SUCCESS;
}

int mpi_cart_sub(MpiComm comm, const int remain_dims[], MpiComm *newcomm)
{
    SimComm *c = find_comm_by_id(comm);
    if (!c || !c->has_topo || c->topo_type != MPI_CART) return MPI_ERR_COMM;
    if (add_comm(newcomm) != MPI_SUCCESS) return MPI_ERR_COMM;
    SimComm *dst = find_comm_by_id(*newcomm);
    if (!dst) return MPI_ERR_COMM;

    int ndims = 0, dims[MPI_CART_MAX_DIMS];
    int periods[MPI_CART_MAX_DIMS];
    for (int i = 0; i < c->cart.num_dims; i++) {
        if (remain_dims[i]) {
            dims[ndims] = c->cart.dims[i];
            periods[ndims] = c->cart.periods[i];
            ndims++;
        }
    }
    memcpy(dst, c, sizeof(SimComm));
    dst->id = *newcomm;
    dst->cart.num_dims = ndims;
    for (int i = 0; i < ndims; i++) {
        dst->cart.dims[i] = dims[i];
        dst->cart.periods[i] = periods[i];
    }
    return MPI_SUCCESS;
}

int mpi_cart_map(MpiComm comm, int ndims, const int dims[],
                  const int periods[], int *newrank)
{
    SimComm *c = find_comm_by_id(comm);
    if (!c) return MPI_ERR_COMM;
    *newrank = c->local_rank;
    (void)ndims; (void)dims; (void)periods;
    return MPI_SUCCESS;
}

int mpi_cartdim_get(MpiComm comm, int *ndims)
{
    SimComm *c = find_comm_by_id(comm);
    if (!c || !c->has_topo || c->topo_type != MPI_CART) return MPI_ERR_COMM;
    *ndims = c->cart.num_dims;
    return MPI_SUCCESS;
}

int mpi_dims_create(int nnodes, int ndims, int dims[])
{
    for (int i = 0; i < ndims; i++) dims[i] = 0;
    int remaining = nnodes;
    for (int i = 0; i < ndims; i++) {
        dims[i] = (remaining + ndims - i - 1) / (ndims - i);
        remaining -= dims[i];
    }
    return MPI_SUCCESS;
}

/* ── Graph topology ─────────────────────────────────────────────────────── */
int mpi_graph_create(MpiComm comm_old, int nnodes, const int index[],
                      const int edges[], int reorder, MpiComm *comm_graph)
{
    SimComm *src = find_comm_by_id(comm_old);
    if (!src) return MPI_ERR_COMM;
    if (add_comm(comm_graph) != MPI_SUCCESS) return MPI_ERR_COMM;
    SimComm *dst = find_comm_by_id(*comm_graph);
    if (!dst) return MPI_ERR_COMM;

    memcpy(dst, src, sizeof(SimComm));
    dst->id = *comm_graph;
    dst->has_topo = true;
    dst->topo_type = MPI_GRAPH;
    dst->graph.num_nodes = nnodes;
    dst->graph.num_edges = (index && nnodes > 0) ? index[nnodes - 1] : 0;
    dst->graph.index = malloc((size_t)(nnodes + 1) * sizeof(int));
    if (dst->graph.index && index)
        memcpy(dst->graph.index, index, (size_t)(nnodes + 1) * sizeof(int));
    int nedges = dst->graph.num_edges;
    dst->graph.edges = malloc((size_t)nedges * sizeof(int));
    if (dst->graph.edges && edges)
        memcpy(dst->graph.edges, edges, (size_t)nedges * sizeof(int));
    (void)reorder;
    return MPI_SUCCESS;
}

int mpi_graph_get(MpiComm comm, int maxindex, int maxedges,
                   int index[], int edges[])
{
    SimComm *c = find_comm_by_id(comm);
    if (!c || !c->has_topo || c->topo_type != MPI_GRAPH) return MPI_ERR_COMM;
    if (index && maxindex > 0)
        memcpy(index, c->graph.index, (size_t)maxindex * sizeof(int));
    int n = maxedges < c->graph.num_edges ? maxedges : c->graph.num_edges;
    if (edges && n > 0)
        memcpy(edges, c->graph.edges, (size_t)n * sizeof(int));
    return MPI_SUCCESS;
}

int mpi_graph_neighbors_count(MpiComm comm, int rank, int *nneighbors)
{
    SimComm *c = find_comm_by_id(comm);
    if (!c || !c->has_topo || c->topo_type != MPI_GRAPH) return MPI_ERR_COMM;
    if (!c->graph.index) { *nneighbors = 0; return MPI_SUCCESS; }
    int start = (rank == 0) ? 0 : c->graph.index[rank - 1];
    int end = c->graph.index[rank];
    *nneighbors = end - start;
    return MPI_SUCCESS;
}

int mpi_graph_neighbors(MpiComm comm, int rank, int maxneighbors,
                         int neighbors[])
{
    SimComm *c = find_comm_by_id(comm);
    if (!c || !c->has_topo || c->topo_type != MPI_GRAPH) return MPI_ERR_COMM;
    if (!c->graph.index || !c->graph.edges) return MPI_ERR_COMM;
    int start = (rank == 0) ? 0 : c->graph.index[rank - 1];
    int end = c->graph.index[rank];
    int n = end - start;
    if (n > maxneighbors) n = maxneighbors;
    for (int i = 0; i < n; i++) neighbors[i] = c->graph.edges[start + i];
    return MPI_SUCCESS;
}

int mpi_graph_map(MpiComm comm, int nnodes, const int index[],
                   const int edges[], int *newrank)
{
    SimComm *c = find_comm_by_id(comm);
    if (!c) return MPI_ERR_COMM;
    *newrank = c->local_rank;
    (void)nnodes; (void)index; (void)edges;
    return MPI_SUCCESS;
}

/* ── Distributed graph ──────────────────────────────────────────────────── */
int mpi_dist_graph_create(MpiComm comm_old, int n_sources,
                           const int sources[], const int degrees[],
                           int n_dests, const int destinations[],
                           const int dest_weights[], void *info, int reorder,
                           MpiComm *comm_dist_graph)
{
    SimComm *src = find_comm_by_id(comm_old);
    if (!src) return MPI_ERR_COMM;
    if (add_comm(comm_dist_graph) != MPI_SUCCESS) return MPI_ERR_COMM;
    SimComm *dst = find_comm_by_id(*comm_dist_graph);
    if (!dst) return MPI_ERR_COMM;

    memcpy(dst, src, sizeof(SimComm));
    dst->id = *comm_dist_graph;
    dst->has_topo = true;
    dst->topo_type = MPI_DIST_GRAPH_CREATE;
    dst->dist_graph.indegree = n_sources;
    dst->dist_graph.outdegree = n_dests;

    if (sources && n_sources > 0) {
        dst->dist_graph.in_sources = malloc((size_t)n_sources * sizeof(int));
        memcpy(dst->dist_graph.in_sources, sources,
               (size_t)n_sources * sizeof(int));
    }
    if (destinations && n_dests > 0) {
        dst->dist_graph.out_dests = malloc((size_t)n_dests * sizeof(int));
        memcpy(dst->dist_graph.out_dests, destinations,
               (size_t)n_dests * sizeof(int));
    }
    (void)degrees; (void)dest_weights; (void)info; (void)reorder;
    return MPI_SUCCESS;
}

int mpi_dist_graph_neighbors_count(MpiComm comm, int *indegree,
                                    int *outdegree, int *weighted)
{
    SimComm *c = find_comm_by_id(comm);
    if (!c || !c->has_topo || c->topo_type != MPI_DIST_GRAPH_CREATE)
        return MPI_ERR_COMM;
    if (indegree) *indegree = c->dist_graph.indegree;
    if (outdegree) *outdegree = c->dist_graph.outdegree;
    if (weighted) *weighted = 0;
    return MPI_SUCCESS;
}

int mpi_dist_graph_neighbors(MpiComm comm, int maxindegree, int sources[],
                              int sourceweights[], int maxoutdegree,
                              int destinations[], int destweights[])
{
    SimComm *c = find_comm_by_id(comm);
    if (!c || !c->has_topo || c->topo_type != MPI_DIST_GRAPH_CREATE)
        return MPI_ERR_COMM;

    int ni = c->dist_graph.indegree;
    if (ni > maxindegree) ni = maxindegree;
    if (sources && c->dist_graph.in_sources)
        memcpy(sources, c->dist_graph.in_sources, (size_t)ni * sizeof(int));

    int no = c->dist_graph.outdegree;
    if (no > maxoutdegree) no = maxoutdegree;
    if (destinations && c->dist_graph.out_dests)
        memcpy(destinations, c->dist_graph.out_dests, (size_t)no * sizeof(int));

    (void)sourceweights; (void)destweights;
    return MPI_SUCCESS;
}

/* ── Neighbor collectives ───────────────────────────────────────────────── */
int mpi_neighbor_allgather(const void *sendbuf, int sendcount,
                            MpiDatatype sendtype, void *recvbuf,
                            int recvcount, MpiDatatype recvtype,
                            MpiComm comm)
{
    SimComm *c = find_comm_by_id(comm);
    if (!c || !c->has_topo) return MPI_ERR_COMM;

    int nneighbors = 0;
    if (c->topo_type == MPI_GRAPH) {
        mpi_graph_neighbors_count(comm, c->local_rank, &nneighbors);
        int *neighbors = malloc((size_t)nneighbors * sizeof(int));
        if (neighbors) {
            mpi_graph_neighbors(comm, c->local_rank, nneighbors, neighbors);
            int sendtype_size = (int)mpi_type_get_basic_size(sendtype);
            if (sendtype_size <= 0) sendtype_size = 4;
            int recvtype_size = (int)mpi_type_get_basic_size(recvtype);
            if (recvtype_size <= 0) recvtype_size = 4;

            for (int i = 0; i < nneighbors; i++) {
                mpi_internal_send_enqueue(comm, c->local_rank, neighbors[i],
                                          8000, sendbuf, sendcount, sendtype);
            }
            for (int i = 0; i < nneighbors; i++) {
                mpi_internal_recv_dequeue(comm, neighbors[i], 8000,
                    (char *)recvbuf + i * recvcount * recvtype_size,
                    recvcount, recvtype, MPI_STATUS_IGNORE);
            }
            free(neighbors);
        }
    }
    return MPI_SUCCESS;
}

int mpi_neighbor_alltoall(const void *sendbuf, int sendcount,
                           MpiDatatype sendtype, void *recvbuf,
                           int recvcount, MpiDatatype recvtype,
                           MpiComm comm)
{
    SimComm *c = find_comm_by_id(comm);
    if (!c || !c->has_topo) return MPI_ERR_COMM;

    int nneighbors = 0;
    if (c->topo_type == MPI_GRAPH) {
        mpi_graph_neighbors_count(comm, c->local_rank, &nneighbors);
        int *neighbors = malloc((size_t)nneighbors * sizeof(int));
        if (neighbors) {
            mpi_graph_neighbors(comm, c->local_rank, nneighbors, neighbors);
            int sendtype_size = (int)mpi_type_get_basic_size(sendtype);
            if (sendtype_size <= 0) sendtype_size = 4;
            int recvtype_size = (int)mpi_type_get_basic_size(recvtype);
            if (recvtype_size <= 0) recvtype_size = 4;

            for (int i = 0; i < nneighbors; i++) {
                mpi_internal_send_enqueue(comm, c->local_rank, neighbors[i],
                                          8100 + i,
                    (const char *)sendbuf + i * sendcount * sendtype_size,
                    sendcount, sendtype);
            }
            for (int i = 0; i < nneighbors; i++) {
                mpi_internal_recv_dequeue(comm, neighbors[i], 8100 + i,
                    (char *)recvbuf + i * recvcount * recvtype_size,
                    recvcount, recvtype, MPI_STATUS_IGNORE);
            }
            free(neighbors);
        }
    }
    return MPI_SUCCESS;
}

int mpi_neighbor_alltoallv(const void *sendbuf, const int sendcounts[],
                            const int sdispls[], MpiDatatype sendtype,
                            void *recvbuf, const int recvcounts[],
                            const int rdispls[], MpiDatatype recvtype,
                            MpiComm comm)
{
    (void)sendbuf; (void)sendcounts; (void)sdispls; (void)sendtype;
    (void)recvbuf; (void)recvcounts; (void)rdispls; (void)recvtype;
    (void)comm;
    return MPI_SUCCESS;
}

int mpi_neighbor_alltoallw(const void *sendbuf, const int sendcounts[],
                            const void *sdispls, const MpiDatatype sendtypes[],
                            void *recvbuf, const int recvcounts[],
                            const void *rdispls, const MpiDatatype recvtypes[],
                            MpiComm comm)
{
    (void)sendbuf; (void)sendcounts; (void)sdispls; (void)sendtypes;
    (void)recvbuf; (void)recvcounts; (void)rdispls; (void)recvtypes;
    (void)comm;
    return MPI_SUCCESS;
}

/* ── Comm attribute / name ───────────────────────────────────────────────── */
int mpi_comm_set_name(MpiComm comm, const char *name)
{
    SimComm *c = find_comm_by_id(comm);
    if (!c) return MPI_ERR_COMM;
    snprintf(c->name, sizeof(c->name), "%s", name);
    return MPI_SUCCESS;
}

int mpi_comm_get_name(MpiComm comm, char *name, int *len)
{
    SimComm *c = find_comm_by_id(comm);
    if (!c) return MPI_ERR_COMM;
    int slen = (int)strlen(c->name);
    if (len) *len = slen;
    if (name) memcpy(name, c->name, (size_t)(slen + 1));
    return MPI_SUCCESS;
}

int mpi_comm_get_attr(MpiComm comm, int keyval, void *attr_val, int *flag)
{
    (void)comm; (void)keyval; (void)attr_val;
    if (flag) *flag = 0;
    return MPI_SUCCESS;
}

int mpi_comm_set_attr(MpiComm comm, int keyval, void *attr_val)
{
    (void)comm; (void)keyval; (void)attr_val;
    return MPI_SUCCESS;
}

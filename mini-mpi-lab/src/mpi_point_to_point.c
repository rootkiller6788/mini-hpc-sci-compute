#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "mpi_point_to_point.h"

/* ── Internal simulation state ──────────────────────────────────────────── */
#define MPI_MAX_PROCS        64
#define MPI_MAX_MSG_QUEUE     256
#define MPI_INTERNAL_BUF_SIZE (1024 * 1024 * 16)

typedef struct SimMessage {
    void        *data;
    int          count;
    MpiDatatype  dtype;
    int          src;
    int          dest;
    int          tag;
    int          data_size;
    bool         matched;
    int          send_mode;
} SimMessage;

typedef struct PendingRequest {
    MpiRequest   id;
    void        *buf;
    int          count;
    MpiDatatype  dtype;
    int          dest;
    int          src;
    int          tag;
    MpiComm      comm;
    bool         is_send;
    bool         completed;
    MpiStatus    status;
    int          send_mode;
    SimMessage   attached_msg;
} PendingRequest;

typedef struct SimCommunicator {
    MpiComm  id;
    int      num_procs;
    int      local_rank;
    int      group_ranks[MPI_MAX_PROCS];
    char     name[256];
    bool     is_inter;
    bool     active;
} SimCommunicator;

typedef struct {
    bool             initialized;
    bool             finalized;
    int              world_size;
    int              world_rank;

    SimCommunicator  comms[16];
    int              num_comms;

    SimMessage       msg_queue[MPI_MAX_MSG_QUEUE];
    int              msg_queue_len;

    PendingRequest   requests[MPI_MAX_PROCS * 4];
    int              request_next_id;

    void            *attach_buffer;
    int              attach_size;
} MpiSimState;

static MpiSimState g_sim;

/* ── Init / Finalize ────────────────────────────────────────────────────── */
int mpi_init(int *argc, char ***argv)
{
    (void)argc; (void)argv;
    if (g_sim.initialized) return MPI_ERR_OTHER;
    memset(&g_sim, 0, sizeof(g_sim));
    g_sim.initialized = true;
    g_sim.world_size = 4;
    g_sim.world_rank = 0;
    g_sim.num_comms = 0;

    g_sim.comms[0].id = MPI_COMM_WORLD;
    g_sim.comms[0].num_procs = g_sim.world_size;
    g_sim.comms[0].local_rank = 0;
    g_sim.comms[0].active = true;
    for (int i = 0; i < g_sim.world_size; i++) {
        g_sim.comms[0].group_ranks[i] = i;
    }
    snprintf(g_sim.comms[0].name, sizeof(g_sim.comms[0].name),
             "MPI_COMM_WORLD");
    g_sim.comms[0].is_inter = false;
    g_sim.num_comms = 1;

    g_sim.comms[1].id = MPI_COMM_SELF;
    g_sim.comms[1].num_procs = 1;
    g_sim.comms[1].local_rank = 0;
    g_sim.comms[1].active = true;
    g_sim.comms[1].group_ranks[0] = 0;
    g_sim.comms[1].is_inter = false;
    snprintf(g_sim.comms[1].name, sizeof(g_sim.comms[1].name),
             "MPI_COMM_SELF");
    g_sim.num_comms = 2;

    g_sim.request_next_id = 1;
    g_sim.attach_buffer = NULL;
    g_sim.attach_size = 0;

    return MPI_SUCCESS;
}

int mpi_finalize(void)
{
    if (!g_sim.initialized || g_sim.finalized) return MPI_ERR_OTHER;
    for (int i = 0; i < g_sim.msg_queue_len; i++) {
        free(g_sim.msg_queue[i].data);
    }
    g_sim.finalized = true;
    g_sim.initialized = false;
    return MPI_SUCCESS;
}

int mpi_initialized(int *flag)
{
    if (flag) *flag = g_sim.initialized ? 1 : 0;
    return MPI_SUCCESS;
}

int mpi_finalized(int *flag)
{
    if (flag) *flag = g_sim.finalized ? 1 : 0;
    return MPI_SUCCESS;
}

/* ── Communicator introspection ─────────────────────────────────────────── */
int mpi_comm_rank(MpiComm comm, int *rank)
{
    for (int i = 0; i < g_sim.num_comms; i++) {
        if (g_sim.comms[i].id == comm && g_sim.comms[i].active) {
            *rank = g_sim.comms[i].local_rank;
            return MPI_SUCCESS;
        }
    }
    *rank = MPI_UNDEFINED;
    return MPI_ERR_COMM;
}

int mpi_comm_size(MpiComm comm, int *size)
{
    for (int i = 0; i < g_sim.num_comms; i++) {
        if (g_sim.comms[i].id == comm && g_sim.comms[i].active) {
            *size = g_sim.comms[i].num_procs;
            return MPI_SUCCESS;
        }
    }
    *size = 0;
    return MPI_ERR_COMM;
}

/* ── Internal: find communicator and resolve rank ───────────────────────── */
static SimCommunicator *find_comm(MpiComm comm)
{
    for (int i = 0; i < g_sim.num_comms; i++) {
        if (g_sim.comms[i].id == comm && g_sim.comms[i].active) {
            return &g_sim.comms[i];
        }
    }
    return NULL;
}

static void fill_status(MpiStatus *status, int src, int tag, int count,
                        int err)
{
    if (status) {
        status->source = src;
        status->tag = tag;
        status->error = err;
        status->count = count;
        status->cancelled = false;
    }
}

static int enqueue_msg(MpiComm comm, int src, int dest, int tag,
                       const void *buf, int count, MpiDatatype dtype,
                       int send_mode)
{
    if (g_sim.msg_queue_len >= MPI_MAX_MSG_QUEUE) return MPI_ERR_BUFFER;
    int elem_size = (int)mpi_type_get_basic_size(dtype);
    if (elem_size <= 0) elem_size = 4;
    int total_size = count * elem_size;
    void *copy = malloc((size_t)total_size);
    if (!copy) return MPI_ERR_BUFFER;
    if (buf) memcpy(copy, buf, (size_t)total_size);

    SimMessage *m = &g_sim.msg_queue[g_sim.msg_queue_len];
    m->data = copy;
    m->count = count;
    m->dtype = dtype;
    m->src = src;
    m->dest = dest;
    m->tag = tag;
    m->data_size = total_size;
    m->matched = false;
    m->send_mode = send_mode;
    g_sim.msg_queue_len++;
    return MPI_SUCCESS;
}

/* ── Internal probe ─────────────────────────────────────────────────────── */
static int dequeue_msg(MpiComm comm, int src, int tag,
                       void *buf, int count, MpiDatatype dtype,
                       MpiStatus *status)
{
    for (int i = 0; i < g_sim.msg_queue_len; i++) {
        SimMessage *m = &g_sim.msg_queue[i];
        if (m->matched) continue;
        bool src_ok = (src == MPI_ANY_SOURCE) || (m->src == src);
        bool tag_ok = (tag == MPI_ANY_TAG) || (m->tag == tag);
        if (src_ok && tag_ok && m->dest == g_sim.world_rank) {
            int elem_size = (int)mpi_type_get_basic_size(dtype);
            if (elem_size <= 0) elem_size = 4;
            int copy_bytes = count * elem_size;
            if (copy_bytes > m->data_size) copy_bytes = m->data_size;
            if (buf && m->data) memcpy(buf, m->data, (size_t)copy_bytes);
            m->matched = true;
            fill_status(status, m->src, m->tag, m->count, MPI_SUCCESS);
            return MPI_SUCCESS;
        }
    }
    fill_status(status, MPI_ANY_SOURCE, MPI_ANY_TAG, 0, MPI_ERR_OTHER);
    return MPI_ERR_OTHER;
}

/* ── Blocking send ──────────────────────────────────────────────────────── */
int mpi_send(const void *buf, int count, MpiDatatype dtype,
             int dest, int tag, MpiComm comm)
{
    (void)comm;
    if (!buf || count <= 0) return MPI_ERR_BUFFER;
    return enqueue_msg(comm, g_sim.world_rank, dest, tag, buf, count, dtype,
                       MPI_MODE_STANDARD);
}

int mpi_recv(void *buf, int count, MpiDatatype dtype,
             int src, int tag, MpiComm comm, MpiStatus *status)
{
    (void)comm;
    if (!buf || count <= 0) return MPI_ERR_BUFFER;
    return dequeue_msg(comm, src, tag, buf, count, dtype, status);
}

/* ── Buffered / Synchronous / Ready send ────────────────────────────────── */
int mpi_bsend(const void *buf, int count, MpiDatatype dtype,
              int dest, int tag, MpiComm comm)
{
    if (!g_sim.attach_buffer) return MPI_ERR_BUFFER;
    int elem_size = (int)mpi_type_get_basic_size(dtype);
    if (elem_size <= 0) elem_size = 4;
    int total = count * elem_size;
    if (total > g_sim.attach_size) return MPI_ERR_BUFFER;
    memcpy(g_sim.attach_buffer, buf, (size_t)total);
    return enqueue_msg(comm, g_sim.world_rank, dest, tag,
                       g_sim.attach_buffer, count, dtype, MPI_MODE_BUFFERED);
}

int mpi_ssend(const void *buf, int count, MpiDatatype dtype,
              int dest, int tag, MpiComm comm)
{
    return enqueue_msg(comm, g_sim.world_rank, dest, tag, buf, count, dtype,
                       MPI_MODE_SYNCHRONOUS);
}

int mpi_rsend(const void *buf, int count, MpiDatatype dtype,
              int dest, int tag, MpiComm comm)
{
    return enqueue_msg(comm, g_sim.world_rank, dest, tag, buf, count, dtype,
                       MPI_MODE_READY);
}

int mpi_buffer_attach(void *buffer, int size)
{
    g_sim.attach_buffer = buffer;
    g_sim.attach_size = size;
    return MPI_SUCCESS;
}

int mpi_buffer_detach(void *buffer, int *size)
{
    (void)buffer;
    if (size) *size = g_sim.attach_size;
    g_sim.attach_buffer = NULL;
    g_sim.attach_size = 0;
    return MPI_SUCCESS;
}

/* ── Non-blocking operations ────────────────────────────────────────────── */
int mpi_isend(const void *buf, int count, MpiDatatype dtype,
              int dest, int tag, MpiComm comm, MpiRequest *request)
{
    if (!buf || !request) return MPI_ERR_BUFFER;
    int rid = g_sim.request_next_id++;
    int idx = rid % (MPI_MAX_PROCS * 4);

    g_sim.requests[idx].id = rid;
    g_sim.requests[idx].is_send = true;
    g_sim.requests[idx].completed = true; /* immediate in our sim */
    g_sim.requests[idx].dest = dest;
    g_sim.requests[idx].tag = tag;
    g_sim.requests[idx].comm = comm;
    g_sim.requests[idx].send_mode = MPI_MODE_STANDARD;

    enqueue_msg(comm, g_sim.world_rank, dest, tag, buf, count, dtype,
                MPI_MODE_STANDARD);
    *request = rid;
    return MPI_SUCCESS;
}

int mpi_irecv(void *buf, int count, MpiDatatype dtype,
              int src, int tag, MpiComm comm, MpiRequest *request)
{
    if (!buf || !request) return MPI_ERR_BUFFER;
    int rid = g_sim.request_next_id++;
    int idx = rid % (MPI_MAX_PROCS * 4);

    g_sim.requests[idx].id = rid;
    g_sim.requests[idx].buf = buf;
    g_sim.requests[idx].count = count;
    g_sim.requests[idx].dtype = dtype;
    g_sim.requests[idx].src = src;
    g_sim.requests[idx].tag = tag;
    g_sim.requests[idx].comm = comm;
    g_sim.requests[idx].is_send = false;
    g_sim.requests[idx].completed = false;

    *request = rid;
    return MPI_SUCCESS;
}

int mpi_wait(MpiRequest *request, MpiStatus *status)
{
    if (!request || *request == MPI_REQUEST_NULL) return MPI_ERR_REQUEST;
    int idx = (*request) % (MPI_MAX_PROCS * 4);
    if (!g_sim.requests[idx].is_send) {
        PendingRequest *pr = &g_sim.requests[idx];
        dequeue_msg(pr->comm, pr->src, pr->tag, pr->buf, pr->count,
                    pr->dtype, status);
        pr->completed = true;
    } else {
        fill_status(status, g_sim.world_rank, g_sim.requests[idx].tag,
                    0, MPI_SUCCESS);
    }
    return MPI_SUCCESS;
}

int mpi_waitall(int count, MpiRequest requests[], MpiStatus statuses[])
{
    for (int i = 0; i < count; i++) {
        mpi_wait(&requests[i], statuses ? &statuses[i] : MPI_STATUS_IGNORE);
    }
    return MPI_SUCCESS;
}

int mpi_waitany(int count, MpiRequest requests[], int *index,
                MpiStatus *status)
{
    for (int i = 0; i < count; i++) {
        if (requests[i] != MPI_REQUEST_NULL) {
            mpi_wait(&requests[i], status);
            *index = i;
            return MPI_SUCCESS;
        }
    }
    *index = MPI_UNDEFINED;
    return MPI_ERR_REQUEST;
}

int mpi_waitsome(int incount, MpiRequest requests[], int *outcount,
                 int indices[], MpiStatus statuses[])
{
    *outcount = 0;
    for (int i = 0; i < incount; i++) {
        if (requests[i] != MPI_REQUEST_NULL) {
            mpi_wait(&requests[i], statuses ? &statuses[*outcount]
                                             : MPI_STATUS_IGNORE);
            indices[(*outcount)++] = i;
            if (*outcount >= incount) break;
        }
    }
    return MPI_SUCCESS;
}

int mpi_test(MpiRequest *request, int *flag, MpiStatus *status)
{
    if (!request || *request == MPI_REQUEST_NULL) {
        *flag = 1;
        return MPI_SUCCESS;
    }
    int idx = (*request) % (MPI_MAX_PROCS * 4);
    if (!g_sim.requests[idx].is_send) {
        PendingRequest *pr = &g_sim.requests[idx];
        int probed = dequeue_msg(pr->comm, pr->src, pr->tag, pr->buf,
                                 pr->count, pr->dtype, status);
        if (probed == MPI_SUCCESS) {
            pr->completed = true;
            *flag = 1;
        } else {
            *flag = 0;
        }
    } else {
        *flag = 1;
        fill_status(status, g_sim.world_rank, g_sim.requests[idx].tag,
                    0, MPI_SUCCESS);
    }
    return MPI_SUCCESS;
}

int mpi_testall(int count, MpiRequest requests[], int *flag,
                MpiStatus statuses[])
{
    *flag = 1;
    for (int i = 0; i < count; i++) {
        int f = 0;
        mpi_test(&requests[i], &f, statuses ? &statuses[i] : NULL);
        if (!f) *flag = 0;
    }
    return MPI_SUCCESS;
}

int mpi_testany(int count, MpiRequest requests[], int *index, int *flag,
                MpiStatus *status)
{
    *flag = 0;
    *index = MPI_UNDEFINED;
    for (int i = 0; i < count; i++) {
        int f = 0;
        mpi_test(&requests[i], &f, status);
        if (f) {
            *flag = 1;
            *index = i;
            return MPI_SUCCESS;
        }
    }
    return MPI_SUCCESS;
}

int mpi_testsome(int incount, MpiRequest requests[], int *outcount,
                 int indices[], MpiStatus statuses[])
{
    *outcount = 0;
    for (int i = 0; i < incount; i++) {
        int f = 0;
        mpi_test(&requests[i], &f, statuses ? &statuses[*outcount]
                                             : MPI_STATUS_IGNORE);
        if (f) {
            indices[(*outcount)++] = i;
        }
    }
    return MPI_SUCCESS;
}

int mpi_request_free(MpiRequest *request)
{
    if (request) *request = MPI_REQUEST_NULL;
    return MPI_SUCCESS;
}

int mpi_cancel(MpiRequest *request)
{
    (void)request;
    return MPI_SUCCESS;
}

int mpi_get_count(const MpiStatus *status, MpiDatatype dtype, int *count)
{
    if (!status || !count) return MPI_ERR_OTHER;
    *count = status->count;
    (void)dtype;
    return MPI_SUCCESS;
}

/* ── Probe ──────────────────────────────────────────────────────────────── */
int mpi_probe(int src, int tag, MpiComm comm, MpiStatus *status)
{
    return mpi_internal_probe_queue(comm, src, tag, status);
}

int mpi_iprobe(int src, int tag, MpiComm comm, int *flag, MpiStatus *status)
{
    int rc = mpi_internal_probe_queue(comm, src, tag, status);
    *flag = (rc == MPI_SUCCESS) ? 1 : 0;
    return MPI_SUCCESS;
}

/* ── Deadlock detection simulation: Wait-For Graph analysis ─────────────── */
int mpi_deadlock_detect_sim(MpiComm comm, int *deadlocked_ranks,
                            int *num_deadlocked)
{
    int size = 0;
    mpi_comm_size(comm, &size);
    bool wait_for[MPI_MAX_PROCS][MPI_MAX_PROCS];
    memset(wait_for, 0, sizeof(wait_for));

    for (int i = 0; i < g_sim.msg_queue_len; i++) {
        if (!g_sim.msg_queue[i].matched) {
            int s = g_sim.msg_queue[i].src;
            int d = g_sim.msg_queue[i].dest;
            if (s < size && d < size) {
                wait_for[s][d] = true;
            }
        }
    }

    for (int i = 0; i < (int)(sizeof(g_sim.requests) /
                              sizeof(g_sim.requests[0])); i++) {
        PendingRequest *pr = &g_sim.requests[i];
        if (pr->id <= 0 || pr->completed) continue;
        if (!pr->is_send) {
            int s = g_sim.world_rank;
            int taget_src = (pr->src == MPI_ANY_SOURCE) ? 0 : pr->src;
            if (s < size && taget_src < size) {
                wait_for[s][taget_src] = true;
            }
        }
    }

    bool visited[MPI_MAX_PROCS];
    bool rec_stack[MPI_MAX_PROCS];
    memset(visited, 0, sizeof(visited));
    memset(rec_stack, 0, sizeof(rec_stack));
    bool deadlocked[MPI_MAX_PROCS];
    memset(deadlocked, 0, sizeof(deadlocked));
    int cycle[MPI_MAX_PROCS];
    int cycle_len = 0;

    int detect_cycle(int v, int p) {
        visited[v] = true;
        rec_stack[v] = true;
        for (int u = 0; u < size; u++) {
            if (wait_for[v][u]) {
                if (!visited[u]) {
                    int res = detect_cycle(u, p + 1);
                    if (res >= 0) {
                        cycle[cycle_len++] = v;
                        if (res == v) return -1;
                        return res;
                    }
                } else if (rec_stack[u]) {
                    cycle[cycle_len++] = v;
                    return u;
                }
            }
        }
        rec_stack[v] = false;
        return -1;
    }

    for (int i = 0; i < size; i++) {
        if (!visited[i]) {
            cycle_len = 0;
            int start = detect_cycle(i, 0);
            if (start >= 0) {
                for (int j = 0; j < cycle_len; j++) {
                    deadlocked[cycle[j]] = true;
                }
            }
        }
    }

    *num_deadlocked = 0;
    for (int i = 0; i < size; i++) {
        if (deadlocked[i]) {
            deadlocked_ranks[(*num_deadlocked)++] = i;
        }
    }
    return MPI_SUCCESS;
}

/* ── Timing ─────────────────────────────────────────────────────────────── */
double mpi_wtime(void)
{
    return (double)clock() / (double)CLOCKS_PER_SEC;
}

double mpi_wtick(void)
{
    return 1.0 / (double)CLOCKS_PER_SEC;
}

/* ── Internal helpers ───────────────────────────────────────────────────── */
int mpi_internal_send_enqueue(MpiComm comm, int src, int dest, int tag,
                               const void *buf, int count, MpiDatatype dtype)
{
    return enqueue_msg(comm, src, dest, tag, buf, count, dtype,
                       MPI_MODE_STANDARD);
}

int mpi_internal_recv_dequeue(MpiComm comm, int src, int tag,
                               void *buf, int count, MpiDatatype dtype,
                               MpiStatus *status)
{
    return dequeue_msg(comm, src, tag, buf, count, dtype, status);
}

int mpi_internal_probe_queue(MpiComm comm, int src, int tag,
                              MpiStatus *status)
{
    for (int i = 0; i < g_sim.msg_queue_len; i++) {
        SimMessage *m = &g_sim.msg_queue[i];
        if (m->matched) continue;
        bool src_ok = (src == MPI_ANY_SOURCE) || (m->src == src);
        bool tag_ok = (tag == MPI_ANY_TAG) || (m->tag == tag);
        if (src_ok && tag_ok && m->dest == g_sim.world_rank) {
            fill_status(status, m->src, m->tag, m->count, MPI_SUCCESS);
            return MPI_SUCCESS;
        }
    }
    fill_status(status, MPI_ANY_SOURCE, MPI_ANY_TAG, 0, MPI_ERR_OTHER);
    return MPI_ERR_OTHER;
}

void mpi_internal_set_rank_size(int rank, int size)
{
    g_sim.world_rank = rank;
    g_sim.world_size = size;
    if (g_sim.num_comms > 0) {
        g_sim.comms[0].num_procs = size;
        g_sim.comms[0].local_rank = rank;
    }
}

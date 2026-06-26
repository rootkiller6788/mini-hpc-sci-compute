#ifndef MPI_POINT_TO_POINT_H
#define MPI_POINT_TO_POINT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* ── Constants ──────────────────────────────────────────────────────────── */
#define MPI_ANY_SOURCE  (-1)
#define MPI_ANY_TAG     (-1)
#define MPI_SUCCESS      0
#define MPI_ERR_OTHER    1
#define MPI_ERR_COUNT    2
#define MPI_ERR_TYPE     3
#define MPI_ERR_TAG      4
#define MPI_ERR_RANK     5
#define MPI_ERR_COMM     6
#define MPI_ERR_TRUNCATE 7
#define MPI_ERR_BUFFER   8
#define MPI_ERR_REQUEST  9
#define MPI_ERR_INTERN   10

#define MPI_TAG_UB        INT32_MAX
#define MPI_MAX_PROCESSOR_NAME 256
#define MPI_MAX_ERROR_STRING    256
#define MPI_VERSION       3
#define MPI_SUBVERSION    1

#define MPI_REQUEST_NULL (-1)
#define MPI_STATUS_IGNORE NULL
#define MPI_STATUSES_IGNORE NULL

/* ── Type aliases ───────────────────────────────────────────────────────── */
typedef int32_t MpiDatatype;
typedef int32_t MpiComm;
typedef int32_t MpiGroup;
typedef int32_t MpiRequest;
typedef int32_t MpiTag;
typedef int32_t MpiErrhandler;
typedef int32_t MpiOp;

/* ── MPI_Status ─────────────────────────────────────────────────────────── */
typedef struct MpiStatus {
    int   source;
    int   tag;
    int   error;
    int   count;
    bool  cancelled;
    int   internal;
} MpiStatus;

/* ── Internal message envelope (user-visible for debugging) ─────────────── */
typedef struct MpiMessageEnvelope {
    int   source;
    int   dest;
    int   tag;
    int   count;
    MpiDatatype dtype;
    const void *data_ptr;
    bool  matched;
} MpiMessageEnvelope;

/* ── Send mode enumeration ──────────────────────────────────────────────── */
enum MpiSendMode {
    MPI_MODE_STANDARD    = 0,
    MPI_MODE_BUFFERED    = 1,
    MPI_MODE_SYNCHRONOUS = 2,
    MPI_MODE_READY       = 3
};

/* ── Lifecycle ──────────────────────────────────────────────────────────── */
int  mpi_init(int *argc, char ***argv);
int  mpi_finalize(void);
int  mpi_initialized(int *flag);
int  mpi_finalized(int *flag);
int  mpi_abort(MpiComm comm, int errorcode);

/* ── Communicator introspection ─────────────────────────────────────────── */
int  mpi_comm_rank(MpiComm comm, int *rank);
int  mpi_comm_size(MpiComm comm, int *size);
int  mpi_comm_get_name(MpiComm comm, char *name, int *len);

/* ── Blocking point-to-point ────────────────────────────────────────────── */
int  mpi_send(const void *buf, int count, MpiDatatype dtype,
              int dest, int tag, MpiComm comm);
int  mpi_recv(void *buf, int count, MpiDatatype dtype,
              int src, int tag, MpiComm comm, MpiStatus *status);

int  mpi_bsend(const void *buf, int count, MpiDatatype dtype,
               int dest, int tag, MpiComm comm);
int  mpi_ssend(const void *buf, int count, MpiDatatype dtype,
               int dest, int tag, MpiComm comm);
int  mpi_rsend(const void *buf, int count, MpiDatatype dtype,
               int dest, int tag, MpiComm comm);

int  mpi_buffer_attach(void *buffer, int size);
int  mpi_buffer_detach(void *buffer, int *size);

/* ── Non-blocking point-to-point ────────────────────────────────────────── */
int  mpi_isend(const void *buf, int count, MpiDatatype dtype,
               int dest, int tag, MpiComm comm, MpiRequest *request);
int  mpi_irecv(void *buf, int count, MpiDatatype dtype,
               int src, int tag, MpiComm comm, MpiRequest *request);

int  mpi_wait(MpiRequest *request, MpiStatus *status);
int  mpi_waitall(int count, MpiRequest requests[], MpiStatus statuses[]);
int  mpi_waitany(int count, MpiRequest requests[], int *index, MpiStatus *status);
int  mpi_waitsome(int incount, MpiRequest requests[], int *outcount,
                  int indices[], MpiStatus statuses[]);
int  mpi_test(MpiRequest *request, int *flag, MpiStatus *status);
int  mpi_testall(int count, MpiRequest requests[], int *flag, MpiStatus statuses[]);
int  mpi_testany(int count, MpiRequest requests[], int *index, int *flag,
                 MpiStatus *status);
int  mpi_testsome(int incount, MpiRequest requests[], int *outcount,
                  int indices[], MpiStatus statuses[]);

int  mpi_request_free(MpiRequest *request);
int  mpi_cancel(MpiRequest *request);
int  mpi_get_count(const MpiStatus *status, MpiDatatype dtype, int *count);

/* ── Probe ──────────────────────────────────────────────────────────────── */
int  mpi_probe(int src, int tag, MpiComm comm, MpiStatus *status);
int  mpi_iprobe(int src, int tag, MpiComm comm, int *flag, MpiStatus *status);

/* ── Deadlock detection simulation ──────────────────────────────────────── */
int  mpi_deadlock_detect_sim(MpiComm comm, int *deadlocked_ranks,
                             int *num_deadlocked);

/* ── Timing ─────────────────────────────────────────────────────────────── */
double mpi_wtime(void);
double mpi_wtick(void);

/* ── Internal helpers (exposed for implementation files) ────────────────── */
int  mpi_internal_send_enqueue(MpiComm comm, int src, int dest, int tag,
                               const void *buf, int count, MpiDatatype dtype);
int  mpi_internal_recv_dequeue(MpiComm comm, int src, int tag,
                               void *buf, int count, MpiDatatype dtype,
                               MpiStatus *status);
int  mpi_internal_probe_queue(MpiComm comm, int src, int tag,
                              MpiStatus *status);
void mpi_internal_set_rank_size(int rank, int size);

#endif /* MPI_POINT_TO_POINT_H */

#ifndef MPI_PARALLEL_IO_H
#define MPI_PARALLEL_IO_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include "mpi_point_to_point.h"
#include "mpi_datatype.h"

/* ── File handle ────────────────────────────────────────────────────────── */
typedef struct MpiFile MpiFile;

/* ── File open modes ────────────────────────────────────────────────────── */
#define MPI_MODE_RDONLY           0x001
#define MPI_MODE_RDWR             0x002
#define MPI_MODE_WRONLY           0x004
#define MPI_MODE_CREATE           0x008
#define MPI_MODE_EXCL             0x010
#define MPI_MODE_DELETE_ON_CLOSE  0x020
#define MPI_MODE_UNIQUE_OPEN      0x040
#define MPI_MODE_APPEND           0x080
#define MPI_MODE_SEQUENTIAL       0x100

#define MPI_FILE_NULL  ((MpiFile *)NULL)

#define MPI_DISPLACEMENT_CURRENT  ((int64_t)(-1))
#define MPI_MAX_INFO_KEY          256
#define MPI_MAX_INFO_VAL          1024

/* ── File access disposition ────────────────────────────────────────────── */
enum MpiFileAmode {
    MPI_AMODE_NONE      = 0,
    MPI_AMODE_FIXED     = 1,
    MPI_AMODE_SEQUENTIAL = 2
};

/* ── Seek whence ────────────────────────────────────────────────────────── */
#define MPI_SEEK_SET  0
#define MPI_SEEK_CUR  1
#define MPI_SEEK_END  2

/* ── Error codes ────────────────────────────────────────────────────────── */
#define MPI_ERR_FILE      50
#define MPI_ERR_NOT_SAME  51
#define MPI_ERR_AMODE     52
#define MPI_ERR_NO_SUCH_FILE 53
#define MPI_ERR_FILE_EXISTS   54
#define MPI_ERR_BAD_FILE      55
#define MPI_ERR_ACCESS        56
#define MPI_ERR_NO_SPACE      57
#define MPI_ERR_QUOTA         58
#define MPI_ERR_READ_ONLY     59
#define MPI_ERR_FILE_IN_USE   60
#define MPI_ERR_IO            61
#define MPI_ERR_CONVERSION    62

/* ── Info object (for hints) ────────────────────────────────────────────── */
typedef struct MpiInfo {
    int   num_keys;
    char  keys[32][MPI_MAX_INFO_KEY];
    char  values[32][MPI_MAX_INFO_VAL];
} MpiInfo;

/* ── File info hints keys ───────────────────────────────────────────────── */
#define MPI_INFO_NULL  ((MpiInfo *)NULL)

/* ── File I/O operation flags ───────────────────────────────────────────── */
#define MPI_IO_INDEPENDENT  0
#define MPI_IO_COLLECTIVE   1

/* ── POSIX I/O performance reference ────────────────────────────────────── */
typedef struct MpiIoBenchmark {
    double  posix_read_time;
    double  posix_write_time;
    double  mpi_collective_read_time;
    double  mpi_collective_write_time;
    double  mpi_independent_read_time;
    double  mpi_independent_write_time;
    int64_t bytes_transferred;
    int     num_procs;
} MpiIoBenchmark;

/* ── Internal file structure ────────────────────────────────────────────── */
struct MpiFile {
    FILE       *fh;
    int         amode;
    MpiComm     comm;
    char        filename[512];
    int64_t     shared_fp;
    bool        is_open;
    MpiInfo    *info;

    /* File view */
    MpiDatatype etype;
    MpiDatatype filetype;
    char        datarep[32];
    int64_t     disp;
    bool        view_set;

    /* Hints */
    int         striping_unit;
    int         striping_factor;
    bool        collective_buffering;
    int         cb_buffer_size;
    int         cb_nodes;

    MpiIoBenchmark bench;
};

/* ── Info object management ─────────────────────────────────────────────── */
int mpi_info_create(MpiInfo **info);
int mpi_info_set(MpiInfo *info, const char *key, const char *value);
int mpi_info_get(MpiInfo *info, const char *key, int valuelen,
                 char *value, int *flag);
int mpi_info_delete(MpiInfo *info, const char *key);
int mpi_info_free(MpiInfo **info);
int mpi_info_dup(MpiInfo *info, MpiInfo **newinfo);
int mpi_info_get_nkeys(MpiInfo *info, int *nkeys);
int mpi_info_get_nthkey(MpiInfo *info, int n, char *key);

/* ── File open / close ──────────────────────────────────────────────────── */
int mpi_file_open(MpiComm comm, const char *filename, int amode,
                  MpiInfo *info, MpiFile **fh);
int mpi_file_close(MpiFile **fh);
int mpi_file_delete(const char *filename, MpiInfo *info);

/* ── Explicit offset I/O ────────────────────────────────────────────────── */
int mpi_file_read_at(MpiFile *fh, int64_t offset, void *buf,
                     int count, MpiDatatype dtype, MpiStatus *status);
int mpi_file_write_at(MpiFile *fh, int64_t offset, const void *buf,
                      int count, MpiDatatype dtype, MpiStatus *status);

int mpi_file_read_at_all(MpiFile *fh, int64_t offset, void *buf,
                         int count, MpiDatatype dtype, MpiStatus *status);
int mpi_file_write_at_all(MpiFile *fh, int64_t offset, const void *buf,
                          int count, MpiDatatype dtype, MpiStatus *status);

int mpi_file_iread_at(MpiFile *fh, int64_t offset, void *buf,
                      int count, MpiDatatype dtype, MpiRequest *request);
int mpi_file_iwrite_at(MpiFile *fh, int64_t offset, const void *buf,
                       int count, MpiDatatype dtype, MpiRequest *request);

/* ── Individual file pointer I/O ────────────────────────────────────────── */
int mpi_file_read(MpiFile *fh, void *buf, int count,
                  MpiDatatype dtype, MpiStatus *status);
int mpi_file_write(MpiFile *fh, const void *buf, int count,
                   MpiDatatype dtype, MpiStatus *status);

int mpi_file_read_all(MpiFile *fh, void *buf, int count,
                      MpiDatatype dtype, MpiStatus *status);
int mpi_file_write_all(MpiFile *fh, const void *buf, int count,
                       MpiDatatype dtype, MpiStatus *status);

/* ── Shared file pointer I/O ────────────────────────────────────────────── */
int mpi_file_read_shared(MpiFile *fh, void *buf, int count,
                         MpiDatatype dtype, MpiStatus *status);
int mpi_file_write_shared(MpiFile *fh, const void *buf, int count,
                          MpiDatatype dtype, MpiStatus *status);
int mpi_file_seek_shared(MpiFile *fh, int64_t offset, int whence);
int mpi_file_get_position_shared(MpiFile *fh, int64_t *offset);

/* ── File view ──────────────────────────────────────────────────────────── */
int mpi_file_set_view(MpiFile *fh, int64_t disp, MpiDatatype etype,
                      MpiDatatype filetype, const char *datarep,
                      MpiInfo *info);
int mpi_file_get_view(MpiFile *fh, int64_t *disp, MpiDatatype *etype,
                      MpiDatatype *filetype, char *datarep);

/* ── File query / sync ──────────────────────────────────────────────────── */
int mpi_file_get_size(MpiFile *fh, int64_t *size);
int mpi_file_get_position(MpiFile *fh, int64_t *offset);
int mpi_file_seek(MpiFile *fh, int64_t offset, int whence);
int mpi_file_sync(MpiFile *fh);
int mpi_file_set_size(MpiFile *fh, int64_t size);
int mpi_file_preallocate(MpiFile *fh, int64_t size);
int mpi_file_get_group(MpiFile *fh, MpiGroup *group);
int mpi_file_get_amode(MpiFile *fh, int *amode);
int mpi_file_set_info(MpiFile *fh, MpiInfo *info);
int mpi_file_get_info(MpiFile *fh, MpiInfo **info_used);

/* ── Benchmarking: MPI-IO vs POSIX I/O ──────────────────────────────────── */
void mpi_io_benchmark_init(MpiIoBenchmark *bench);
void mpi_io_benchmark_run_posix(const char *filename, int64_t total_bytes,
                                int block_size, MpiIoBenchmark *bench);
void mpi_io_benchmark_run_mpi_collective(MpiFile *fh, int64_t total_bytes,
                                          int block_size,
                                          MpiIoBenchmark *bench);
void mpi_io_benchmark_run_mpi_independent(MpiFile *fh, int64_t total_bytes,
                                           int block_size,
                                           MpiIoBenchmark *bench);
void mpi_io_benchmark_report(const MpiIoBenchmark *bench);
void mpi_io_benchmark_compare(const MpiIoBenchmark *mpi,
                              const MpiIoBenchmark *posix);

/* ── Hints: striping configuration ──────────────────────────────────────── */
int  mpi_file_set_striping_hint(MpiFile *fh, int unit, int factor);
int  mpi_file_get_striping_hint(MpiFile *fh, int *unit, int *factor);
void mpi_file_set_cb_config_hint(MpiFile *fh, int buffer_size, int num_nodes);

/* ── Regular file simulation ────────────────────────────────────────────── */
int  mpi_file_sim_read_all(const char *filename, void *buf, int count,
                           MpiDatatype dtype, int num_procs, int rank);
int  mpi_file_sim_write_all(const char *filename, const void *buf, int count,
                            MpiDatatype dtype, int num_procs, int rank);

#endif /* MPI_PARALLEL_IO_H */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "mpi_parallel_io.h"

extern size_t mpi_type_get_basic_size(MpiDatatype dtype);

static void io_fill_status(MpiStatus *status, int count)
{
    if (status) {
        status->source = 0;
        status->tag = 0;
        status->error = MPI_SUCCESS;
        status->count = count;
        status->cancelled = false;
    }
}

/* ── Info object management ─────────────────────────────────────────────── */
int mpi_info_create(MpiInfo **info)
{
    if (!info) return MPI_ERR_OTHER;
    *info = calloc(1, sizeof(MpiInfo));
    return *info ? MPI_SUCCESS : MPI_ERR_OTHER;
}

int mpi_info_set(MpiInfo *info, const char *key, const char *value)
{
    if (!info || !key || info->num_keys >= 32) return MPI_ERR_OTHER;
    snprintf(info->keys[info->num_keys], MPI_MAX_INFO_KEY, "%s", key);
    snprintf(info->values[info->num_keys], MPI_MAX_INFO_VAL, "%s",
             value ? value : "");
    info->num_keys++;
    return MPI_SUCCESS;
}

int mpi_info_get(MpiInfo *info, const char *key, int valuelen,
                 char *value, int *flag)
{
    if (!info || !key) { if (flag) *flag = 0; return MPI_ERR_OTHER; }
    for (int i = 0; i < info->num_keys; i++) {
        if (strcmp(info->keys[i], key) == 0) {
            if (flag) *flag = 1;
            if (value && valuelen > 0)
                snprintf(value, (size_t)valuelen, "%s", info->values[i]);
            return MPI_SUCCESS;
        }
    }
    if (flag) *flag = 0;
    return MPI_SUCCESS;
}

int mpi_info_delete(MpiInfo *info, const char *key)
{
    if (!info || !key) return MPI_ERR_OTHER;
    for (int i = 0; i < info->num_keys; i++) {
        if (strcmp(info->keys[i], key) == 0) {
            for (int j = i; j < info->num_keys - 1; j++) {
                strcpy(info->keys[j], info->keys[j + 1]);
                strcpy(info->values[j], info->values[j + 1]);
            }
            info->num_keys--;
            return MPI_SUCCESS;
        }
    }
    return MPI_SUCCESS;
}

int mpi_info_free(MpiInfo **info)
{
    if (info && *info) { free(*info); *info = NULL; }
    return MPI_SUCCESS;
}

int mpi_info_dup(MpiInfo *info, MpiInfo **newinfo)
{
    if (!info || !newinfo) return MPI_ERR_OTHER;
    *newinfo = malloc(sizeof(MpiInfo));
    if (!*newinfo) return MPI_ERR_OTHER;
    memcpy(*newinfo, info, sizeof(MpiInfo));
    return MPI_SUCCESS;
}

int mpi_info_get_nkeys(MpiInfo *info, int *nkeys)
{
    if (!info) { *nkeys = 0; return MPI_ERR_OTHER; }
    *nkeys = info->num_keys;
    return MPI_SUCCESS;
}

int mpi_info_get_nthkey(MpiInfo *info, int n, char *key)
{
    if (!info || n < 0 || n >= info->num_keys) return MPI_ERR_OTHER;
    if (key) snprintf(key, MPI_MAX_INFO_KEY, "%s", info->keys[n]);
    return MPI_SUCCESS;
}

/* ── File open / close ──────────────────────────────────────────────────── */
int mpi_file_open(MpiComm comm, const char *filename, int amode,
                  MpiInfo *info, MpiFile **fh)
{
    if (!filename || !fh) return MPI_ERR_FILE;
    *fh = calloc(1, sizeof(MpiFile));
    if (!*fh) return MPI_ERR_NO_SPACE;

    const char *mode = "r";
    if (amode & MPI_MODE_RDWR)      mode = "r+b";
    else if (amode & MPI_MODE_WRONLY) mode = "wb";
    if (amode & MPI_MODE_CREATE)    mode = (amode & MPI_MODE_RDWR) ? "w+b":"wb";
    if (amode & MPI_MODE_APPEND)    mode = "ab";

    (*fh)->fh = fopen(filename, mode);
    if (!(*fh)->fh && (amode & MPI_MODE_CREATE)) {
        (*fh)->fh = fopen(filename, "w+b");
        if ((*fh)->fh) { fclose((*fh)->fh); (*fh)->fh = fopen(filename, mode); }
    }
    if (!(*fh)->fh) {
        int old = (*fh)->fh ? 0 : MPI_ERR_NO_SUCH_FILE;
        free(*fh);
        *fh = MPI_FILE_NULL;
        return old;
    }
    (*fh)->amode = amode;
    (*fh)->comm = comm;
    snprintf((*fh)->filename, sizeof((*fh)->filename), "%s", filename);
    (*fh)->is_open = true;
    (*fh)->shared_fp = 0;
    (*fh)->etype = MPI_BYTE;
    (*fh)->filetype = MPI_BYTE;
    (*fh)->disp = 0;
    (*fh)->view_set = false;
    (*fh)->striping_unit = 65536;
    (*fh)->striping_factor = 1;
    (*fh)->collective_buffering = false;
    (*fh)->cb_buffer_size = 1048576;
    (*fh)->cb_nodes = 1;

    if (info) {
        char val[MPI_MAX_INFO_VAL];
        int flg = 0;
        mpi_info_get(info, "striping_unit", MPI_MAX_INFO_VAL, val, &flg);
        if (flg) (*fh)->striping_unit = atoi(val);
        flg = 0;
        mpi_info_get(info, "striping_factor", MPI_MAX_INFO_VAL, val, &flg);
        if (flg) (*fh)->striping_factor = atoi(val);
    }
    return MPI_SUCCESS;
}

int mpi_file_close(MpiFile **fh)
{
    if (!fh || !*fh || *fh == MPI_FILE_NULL) return MPI_ERR_FILE;
    if ((*fh)->fh) fclose((*fh)->fh);
    free(*fh);
    *fh = MPI_FILE_NULL;
    return MPI_SUCCESS;
}

int mpi_file_delete(const char *filename, MpiInfo *info)
{
    (void)info;
    if (!filename) return MPI_ERR_FILE;
    return remove(filename) == 0 ? MPI_SUCCESS : MPI_ERR_NO_SUCH_FILE;
}

/* ── Explicit offset I/O ────────────────────────────────────────────────── */
int mpi_file_read_at(MpiFile *fh, int64_t offset, void *buf,
                     int count, MpiDatatype dtype, MpiStatus *status)
{
    if (!fh || !fh->is_open || !buf) return MPI_ERR_FILE;
    int esize = (int)mpi_type_get_basic_size(dtype);
    if (esize <= 0) esize = 4;
    fseek(fh->fh, (long)(offset + fh->disp), SEEK_SET);
    size_t items = fread(buf, (size_t)esize, (size_t)count, fh->fh);
    io_fill_status(status, (int)items);
    return MPI_SUCCESS;
}

int mpi_file_write_at(MpiFile *fh, int64_t offset, const void *buf,
                      int count, MpiDatatype dtype, MpiStatus *status)
{
    if (!fh || !fh->is_open || !buf) return MPI_ERR_FILE;
    int esize = (int)mpi_type_get_basic_size(dtype);
    if (esize <= 0) esize = 4;
    fseek(fh->fh, (long)(offset + fh->disp), SEEK_SET);
    size_t items = fwrite(buf, (size_t)esize, (size_t)count, fh->fh);
    io_fill_status(status, (int)items);
    return MPI_SUCCESS;
}

int mpi_file_read_at_all(MpiFile *fh, int64_t offset, void *buf,
                         int count, MpiDatatype dtype, MpiStatus *status)
{
    return mpi_file_read_at(fh, offset, buf, count, dtype, status);
}

int mpi_file_write_at_all(MpiFile *fh, int64_t offset, const void *buf,
                          int count, MpiDatatype dtype, MpiStatus *status)
{
    return mpi_file_write_at(fh, offset, buf, count, dtype, status);
}

int mpi_file_iread_at(MpiFile *fh, int64_t offset, void *buf,
                      int count, MpiDatatype dtype, MpiRequest *request)
{
    if (!fh || !request) return MPI_ERR_FILE;
    mpi_file_read_at(fh, offset, buf, count, dtype, NULL);
    *request = 9999;
    return MPI_SUCCESS;
}

int mpi_file_iwrite_at(MpiFile *fh, int64_t offset, const void *buf,
                       int count, MpiDatatype dtype, MpiRequest *request)
{
    if (!fh || !request) return MPI_ERR_FILE;
    mpi_file_write_at(fh, offset, buf, count, dtype, NULL);
    *request = 9999;
    return MPI_SUCCESS;
}

/* ── Individual file pointer I/O ────────────────────────────────────────── */
int mpi_file_read(MpiFile *fh, void *buf, int count,
                  MpiDatatype dtype, MpiStatus *status)
{
    if (!fh || !fh->is_open || !buf) return MPI_ERR_FILE;
    int esize = (int)mpi_type_get_basic_size(dtype);
    if (esize <= 0) esize = 4;
    size_t items = fread(buf, (size_t)esize, (size_t)count, fh->fh);
    io_fill_status(status, (int)items);
    return MPI_SUCCESS;
}

int mpi_file_write(MpiFile *fh, const void *buf, int count,
                   MpiDatatype dtype, MpiStatus *status)
{
    if (!fh || !fh->is_open || !buf) return MPI_ERR_FILE;
    int esize = (int)mpi_type_get_basic_size(dtype);
    if (esize <= 0) esize = 4;
    size_t items = fwrite(buf, (size_t)esize, (size_t)count, fh->fh);
    io_fill_status(status, (int)items);
    return MPI_SUCCESS;
}

int mpi_file_read_all(MpiFile *fh, void *buf, int count,
                      MpiDatatype dtype, MpiStatus *status)
{
    return mpi_file_read(fh, buf, count, dtype, status);
}

int mpi_file_write_all(MpiFile *fh, const void *buf, int count,
                       MpiDatatype dtype, MpiStatus *status)
{
    return mpi_file_write(fh, buf, count, dtype, status);
}

/* ── Shared file pointer I/O ────────────────────────────────────────────── */
int mpi_file_read_shared(MpiFile *fh, void *buf, int count,
                         MpiDatatype dtype, MpiStatus *status)
{
    if (!fh || !fh->is_open || !buf) return MPI_ERR_FILE;
    int esize = (int)mpi_type_get_basic_size(dtype);
    if (esize <= 0) esize = 4;
    fseek(fh->fh, (long)(fh->shared_fp + fh->disp), SEEK_SET);
    size_t items = fread(buf, (size_t)esize, (size_t)count, fh->fh);
    fh->shared_fp += (int64_t)(items * (size_t)esize);
    io_fill_status(status, (int)items);
    return MPI_SUCCESS;
}

int mpi_file_write_shared(MpiFile *fh, const void *buf, int count,
                          MpiDatatype dtype, MpiStatus *status)
{
    if (!fh || !fh->is_open || !buf) return MPI_ERR_FILE;
    int esize = (int)mpi_type_get_basic_size(dtype);
    if (esize <= 0) esize = 4;
    fseek(fh->fh, (long)(fh->shared_fp + fh->disp), SEEK_SET);
    size_t items = fwrite(buf, (size_t)esize, (size_t)count, fh->fh);
    fh->shared_fp += (int64_t)(items * (size_t)esize);
    io_fill_status(status, (int)items);
    return MPI_SUCCESS;
}

int mpi_file_seek_shared(MpiFile *fh, int64_t offset, int whence)
{
    if (!fh || !fh->is_open) return MPI_ERR_FILE;
    switch (whence) {
    case MPI_SEEK_SET: fh->shared_fp = offset; break;
    case MPI_SEEK_CUR: fh->shared_fp += offset; break;
    case MPI_SEEK_END:
        fseek(fh->fh, 0, SEEK_END);
        fh->shared_fp = (int64_t)ftell(fh->fh) + offset;
        break;
    default: return MPI_ERR_OTHER;
    }
    return MPI_SUCCESS;
}

int mpi_file_get_position_shared(MpiFile *fh, int64_t *offset)
{
    if (!fh || !offset) return MPI_ERR_FILE;
    *offset = fh->shared_fp;
    return MPI_SUCCESS;
}

/* ── File view ──────────────────────────────────────────────────────────── */
int mpi_file_set_view(MpiFile *fh, int64_t disp, MpiDatatype etype,
                      MpiDatatype filetype, const char *datarep,
                      MpiInfo *info)
{
    if (!fh || !fh->is_open) return MPI_ERR_FILE;
    fh->disp = disp;
    fh->etype = etype;
    fh->filetype = filetype;
    if (datarep) snprintf(fh->datarep, sizeof(fh->datarep), "%s", datarep);
    fh->view_set = true;
    (void)info;
    return MPI_SUCCESS;
}

int mpi_file_get_view(MpiFile *fh, int64_t *disp, MpiDatatype *etype,
                      MpiDatatype *filetype, char *datarep)
{
    if (!fh) return MPI_ERR_FILE;
    if (disp) *disp = fh->disp;
    if (etype) *etype = fh->etype;
    if (filetype) *filetype = fh->filetype;
    if (datarep) snprintf(datarep, 32, "%s", fh->datarep);
    return MPI_SUCCESS;
}

/* ── File query / sync ──────────────────────────────────────────────────── */
int mpi_file_get_size(MpiFile *fh, int64_t *size)
{
    if (!fh || !fh->is_open || !size) return MPI_ERR_FILE;
    long pos = ftell(fh->fh);
    fseek(fh->fh, 0, SEEK_END);
    *size = (int64_t)ftell(fh->fh);
    fseek(fh->fh, pos, SEEK_SET);
    return MPI_SUCCESS;
}

int mpi_file_get_position(MpiFile *fh, int64_t *offset)
{
    if (!fh || !fh->is_open || !offset) return MPI_ERR_FILE;
    *offset = (int64_t)ftell(fh->fh);
    return MPI_SUCCESS;
}

int mpi_file_seek(MpiFile *fh, int64_t offset, int whence)
{
    if (!fh || !fh->is_open) return MPI_ERR_FILE;
    fseek(fh->fh, (long)offset, whence);
    return MPI_SUCCESS;
}

int mpi_file_sync(MpiFile *fh)
{
    if (!fh || !fh->is_open) return MPI_ERR_FILE;
    fflush(fh->fh);
    return MPI_SUCCESS;
}

int mpi_file_set_size(MpiFile *fh, int64_t size)
{
    if (!fh || !fh->is_open) return MPI_ERR_FILE;
    long pos = ftell(fh->fh);
    fseek(fh->fh, (long)(size - 1), SEEK_SET);
    char z = 0;
    fwrite(&z, 1, 1, fh->fh);
    fflush(fh->fh);
    fseek(fh->fh, pos, SEEK_SET);
    return MPI_SUCCESS;
}

int mpi_file_preallocate(MpiFile *fh, int64_t size)
{
    return mpi_file_set_size(fh, size);
}

int mpi_file_get_group(MpiFile *fh, MpiGroup *group)
{
    (void)fh; *group = MPI_GROUP_NULL;
    return MPI_SUCCESS;
}

int mpi_file_get_amode(MpiFile *fh, int *amode)
{
    if (!fh || !amode) return MPI_ERR_FILE;
    *amode = fh->amode; return MPI_SUCCESS;
}

int mpi_file_set_info(MpiFile *fh, MpiInfo *info)
{
    if (!fh) return MPI_ERR_FILE;
    if (fh->info) mpi_info_free(&fh->info);
    mpi_info_dup(info, &fh->info);
    return MPI_SUCCESS;
}

int mpi_file_get_info(MpiFile *fh, MpiInfo **info_used)
{
    if (!fh || !info_used) return MPI_ERR_FILE;
    if (fh->info) mpi_info_dup(fh->info, info_used);
    else *info_used = NULL;
    return MPI_SUCCESS;
}

/* ── Benchmarking ───────────────────────────────────────────────────────── */
void mpi_io_benchmark_init(MpiIoBenchmark *bench)
{
    memset(bench, 0, sizeof(MpiIoBenchmark));
}

void mpi_io_benchmark_run_posix(const char *filename, int64_t total_bytes,
                                int block_size, MpiIoBenchmark *bench)
{
    if (!bench || !filename) return;
    char *buf = malloc((size_t)block_size);
    if (!buf) return;
    memset(buf, 0xAB, (size_t)block_size);

    clock_t t0 = clock();
    FILE *wf = fopen(filename, "wb");
    if (wf) {
        int64_t remaining = total_bytes;
        while (remaining > 0) {
            int chunk = (remaining < block_size) ? (int)remaining : block_size;
            fwrite(buf, (size_t)chunk, 1, wf);
            remaining -= chunk;
        }
        fclose(wf);
    }
    clock_t t1 = clock();
    bench->posix_write_time = (double)(t1 - t0) / CLOCKS_PER_SEC;

    t0 = clock();
    FILE *rf = fopen(filename, "rb");
    if (rf) {
        int64_t remaining = total_bytes;
        while (remaining > 0) {
            int chunk = (remaining < block_size) ? (int)remaining : block_size;
            fread(buf, (size_t)chunk, 1, rf);
            remaining -= chunk;
        }
        fclose(rf);
    }
    t1 = clock();
    bench->posix_read_time = (double)(t1 - t0) / CLOCKS_PER_SEC;

    bench->bytes_transferred = total_bytes;
    bench->num_procs = 1;
    free(buf);
}

void mpi_io_benchmark_run_mpi_collective(MpiFile *fh, int64_t total_bytes,
                                          int block_size,
                                          MpiIoBenchmark *bench)
{
    if (!fh || !bench) return;
    char *buf = malloc((size_t)block_size);
    if (!buf) return;
    memset(buf, 0xCD, (size_t)block_size);

    int dtype = MPI_BYTE;
    clock_t t0 = clock();
    int64_t remaining = total_bytes;
    int64_t offset = 0;
    while (remaining > 0) {
        int chunk = (remaining < block_size) ? (int)remaining : block_size;
        mpi_file_write_at_all(fh, offset, buf, chunk, dtype, NULL);
        remaining -= chunk;
        offset += chunk;
    }
    clock_t t1 = clock();
    bench->mpi_collective_write_time = (double)(t1 - t0) / CLOCKS_PER_SEC;

    t0 = clock();
    remaining = total_bytes;
    offset = 0;
    while (remaining > 0) {
        int chunk = (remaining < block_size) ? (int)remaining : block_size;
        mpi_file_read_at_all(fh, offset, buf, chunk, dtype, NULL);
        remaining -= chunk;
        offset += chunk;
    }
    t1 = clock();
    bench->mpi_collective_read_time = (double)(t1 - t0) / CLOCKS_PER_SEC;

    bench->bytes_transferred = total_bytes;
    bench->num_procs = 4;
    free(buf);
}

void mpi_io_benchmark_run_mpi_independent(MpiFile *fh, int64_t total_bytes,
                                           int block_size,
                                           MpiIoBenchmark *bench)
{
    if (!fh || !bench) return;
    char *buf = malloc((size_t)block_size);
    if (!buf) return;
    memset(buf, 0xEF, (size_t)block_size);

    int dtype = MPI_BYTE;
    clock_t t0 = clock();
    int64_t remaining = total_bytes;
    int64_t offset = 0;
    while (remaining > 0) {
        int chunk = (remaining < block_size) ? (int)remaining : block_size;
        mpi_file_write_at(fh, offset, buf, chunk, dtype, NULL);
        remaining -= chunk;
        offset += chunk;
    }
    clock_t t1 = clock();
    bench->mpi_independent_write_time = (double)(t1 - t0) / CLOCKS_PER_SEC;

    t0 = clock();
    remaining = total_bytes;
    offset = 0;
    while (remaining > 0) {
        int chunk = (remaining < block_size) ? (int)remaining : block_size;
        mpi_file_read_at(fh, offset, buf, chunk, dtype, NULL);
        remaining -= chunk;
        offset += chunk;
    }
    t1 = clock();
    bench->mpi_independent_read_time = (double)(t1 - t0) / CLOCKS_PER_SEC;

    bench->bytes_transferred = total_bytes;
    bench->num_procs = 4;
    free(buf);
}

void mpi_io_benchmark_report(const MpiIoBenchmark *bench)
{
    if (!bench) return;
    printf("=== MPI-IO Benchmark Report ===\n");
    printf("  Bytes transferred: %lld\n", (long long)bench->bytes_transferred);
    printf("  Procs: %d\n", bench->num_procs);
    printf("  POSIX write: %.4f s  (%.2f MB/s)\n",
           bench->posix_write_time,
           (double)bench->bytes_transferred / bench->posix_write_time
           / 1048576.0);
    printf("  POSIX read:  %.4f s  (%.2f MB/s)\n",
           bench->posix_read_time,
           (double)bench->bytes_transferred / bench->posix_read_time
           / 1048576.0);
    printf("  MPI-coll write: %.4f s  (%.2f MB/s)\n",
           bench->mpi_collective_write_time,
           (double)bench->bytes_transferred
           / bench->mpi_collective_write_time / 1048576.0);
    printf("  MPI-coll read:  %.4f s  (%.2f MB/s)\n",
           bench->mpi_collective_read_time,
           (double)bench->bytes_transferred
           / bench->mpi_collective_read_time / 1048576.0);
    printf("  MPI-indep write: %.4f s  (%.2f MB/s)\n",
           bench->mpi_independent_write_time,
           (double)bench->bytes_transferred
           / bench->mpi_independent_write_time / 1048576.0);
    printf("  MPI-indep read:  %.4f s  (%.2f MB/s)\n",
           bench->mpi_independent_read_time,
           (double)bench->bytes_transferred
           / bench->mpi_independent_read_time / 1048576.0);
}

void mpi_io_benchmark_compare(const MpiIoBenchmark *mpi,
                              const MpiIoBenchmark *posix)
{
    if (!mpi || !posix) return;
    printf("=== MPI-IO vs POSIX I/O Comparison ===\n");
    double pw = posix->posix_write_time;
    double cw = mpi->mpi_collective_write_time;
    double iw = mpi->mpi_independent_write_time;
    printf("  Write speedup (collective):   %.2fx\n", pw > 0 ? pw / cw : 0);
    printf("  Write speedup (independent): %.2fx\n", pw > 0 ? pw / iw : 0);
    double pr = posix->posix_read_time;
    double cr = mpi->mpi_collective_read_time;
    double ir = mpi->mpi_independent_read_time;
    printf("  Read speedup (collective):    %.2fx\n", pr > 0 ? pr / cr : 0);
    printf("  Read speedup (independent):   %.2fx\n", pr > 0 ? pr / ir : 0);
}

/* ── Striping hints ─────────────────────────────────────────────────────── */
int mpi_file_set_striping_hint(MpiFile *fh, int unit, int factor)
{
    if (!fh) return MPI_ERR_FILE;
    fh->striping_unit = unit;
    fh->striping_factor = factor;
    return MPI_SUCCESS;
}

int mpi_file_get_striping_hint(MpiFile *fh, int *unit, int *factor)
{
    if (!fh) return MPI_ERR_FILE;
    if (unit) *unit = fh->striping_unit;
    if (factor) *factor = fh->striping_factor;
    return MPI_SUCCESS;
}

void mpi_file_set_cb_config_hint(MpiFile *fh, int buffer_size, int num_nodes)
{
    if (!fh) return;
    fh->cb_buffer_size = buffer_size;
    fh->cb_nodes = num_nodes;
}

/* ── Regular file simulation (for non-MPI contexts) ─────────────────────── */
int mpi_file_sim_read_all(const char *filename, void *buf, int count,
                          MpiDatatype dtype, int num_procs, int rank)
{
    (void)num_procs;
    int esize = (int)mpi_type_get_basic_size(dtype);
    if (esize <= 0) esize = 4;
    FILE *f = fopen(filename, "rb");
    if (!f) return MPI_ERR_NO_SUCH_FILE;
    fseek(f, (long)(rank * count * esize), SEEK_SET);
    size_t items = fread(buf, (size_t)esize, (size_t)count, f);
    fclose(f);
    return (int)items == count ? MPI_SUCCESS : MPI_ERR_IO;
}

int mpi_file_sim_write_all(const char *filename, const void *buf, int count,
                           MpiDatatype dtype, int num_procs, int rank)
{
    (void)num_procs;
    int esize = (int)mpi_type_get_basic_size(dtype);
    if (esize <= 0) esize = 4;
    FILE *f = fopen(filename, "r+b");
    if (!f) f = fopen(filename, "w+b");
    if (!f) return MPI_ERR_NO_SUCH_FILE;
    fseek(f, (long)(rank * count * esize), SEEK_SET);
    size_t items = fwrite(buf, (size_t)esize, (size_t)count, f);
    fclose(f);
    return (int)items == count ? MPI_SUCCESS : MPI_ERR_IO;
}

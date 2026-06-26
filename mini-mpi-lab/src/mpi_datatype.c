#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "mpi_datatype.h"

/* ── Internal type registry ─────────────────────────────────────────────── */
#define MPI_MAX_TYPES 256

static MpiTypeInfo g_types[MPI_MAX_TYPES];
static int         g_num_types = 0;
static bool        g_type_init = false;

/* ── Basic type descriptor table ────────────────────────────────────────── */
typedef struct {
    MpiDatatype id;
    int         size;
    const char *name;
} BasicTypeDesc;

static const BasicTypeDesc g_basic_types[] = {
    { MPI_DATATYPE_NULL,         0,  "MPI_DATATYPE_NULL" },
    { MPI_CHAR,                  1,  "MPI_CHAR" },
    { MPI_SHORT,                 2,  "MPI_SHORT" },
    { MPI_INT,                   4,  "MPI_INT" },
    { MPI_LONG,                  4,  "MPI_LONG" },
    { MPI_LONG_LONG,             8,  "MPI_LONG_LONG" },
    { MPI_FLOAT,                 4,  "MPI_FLOAT" },
    { MPI_DOUBLE,                8,  "MPI_DOUBLE" },
    { MPI_LONG_DOUBLE,           16, "MPI_LONG_DOUBLE" },
    { MPI_UNSIGNED_CHAR,         1,  "MPI_UNSIGNED_CHAR" },
    { MPI_UNSIGNED_SHORT,        2,  "MPI_UNSIGNED_SHORT" },
    { MPI_UNSIGNED,              4,  "MPI_UNSIGNED" },
    { MPI_UNSIGNED_LONG,         4,  "MPI_UNSIGNED_LONG" },
    { MPI_UNSIGNED_LONG_LONG,    8,  "MPI_UNSIGNED_LONG_LONG" },
    { MPI_BYTE,                  1,  "MPI_BYTE" },
    { MPI_WCHAR,                 2,  "MPI_WCHAR" },
    { MPI_PACKED,                1,  "MPI_PACKED" },
    { MPI_INT8_T,                1,  "MPI_INT8_T" },
    { MPI_INT16_T,               2,  "MPI_INT16_T" },
    { MPI_INT32_T,               4,  "MPI_INT32_T" },
    { MPI_INT64_T,               8,  "MPI_INT64_T" },
    { MPI_UINT8_T,               1,  "MPI_UINT8_T" },
    { MPI_UINT16_T,              2,  "MPI_UINT16_T" },
    { MPI_UINT32_T,              4,  "MPI_UINT32_T" },
    { MPI_UINT64_T,              8,  "MPI_UINT64_T" },
    { MPI_C_BOOL,                1,  "MPI_C_BOOL" },
    { MPI_C_FLOAT_COMPLEX,       8,  "MPI_C_FLOAT_COMPLEX" },
    { MPI_C_DOUBLE_COMPLEX,      16, "MPI_C_DOUBLE_COMPLEX" },
    { MPI_C_LONG_DOUBLE_COMPLEX, 32, "MPI_C_LONG_DOUBLE_COMPLEX" },
    { MPI_AINT,                  8,  "MPI_AINT" },
    { MPI_OFFSET,                8,  "MPI_OFFSET" },
    { 0, 0, NULL }
};

/* ── Init types table ───────────────────────────────────────────────────── */
static void init_types_table(void)
{
    if (g_type_init) return;
    g_type_init = true;
    for (int i = 0; g_basic_types[i].name != NULL; i++) {
        if (g_num_types >= MPI_MAX_TYPES) break;
        g_types[g_num_types].id = g_basic_types[i].id;
        g_types[g_num_types].size = g_basic_types[i].size;
        g_types[g_num_types].extent = g_basic_types[i].size;
        g_types[g_num_types].lb = 0;
        g_types[g_num_types].ub = g_basic_types[i].size;
        g_types[g_num_types].is_committed = true;
        g_types[g_num_types].constructor_kind = 0;
        g_types[g_num_types].alignment = g_basic_types[i].size;
        snprintf(g_types[g_num_types].name, sizeof(g_types[0].name),
                 "%s", g_basic_types[i].name);
        g_num_types++;
    }
}

static MpiTypeInfo *find_type(MpiDatatype id)
{
    init_types_table();
    for (int i = 0; i < g_num_types; i++) {
        if (g_types[i].id == id) return &g_types[i];
    }
    return NULL;
}

static int register_type(MpiDatatype *newtype)
{
    if (g_num_types >= MPI_MAX_TYPES) return MPI_ERR_TYPE;
    memset(&g_types[g_num_types], 0, sizeof(MpiTypeInfo));
    MpiDatatype id = (MpiDatatype)(MPI_FIRST_USER_DTYPE + g_num_types -
                                   30);
    g_types[g_num_types].id = id;
    *newtype = id;
    g_num_types++;
    return MPI_SUCCESS;
}

/* ── Basic type queries ─────────────────────────────────────────────────── */
int mpi_type_size(MpiDatatype dtype, int *size)
{
    MpiTypeInfo *t = find_type(dtype);
    if (!t) { *size = 0; return MPI_ERR_TYPE; }
    *size = t->size;
    return MPI_SUCCESS;
}

int mpi_type_extent(MpiDatatype dtype, int *extent)
{
    MpiTypeInfo *t = find_type(dtype);
    if (!t) { *extent = 0; return MPI_ERR_TYPE; }
    *extent = t->extent;
    return MPI_SUCCESS;
}

int mpi_type_lb(MpiDatatype dtype, int *lb)
{
    MpiTypeInfo *t = find_type(dtype);
    if (!t) { *lb = 0; return MPI_ERR_TYPE; }
    *lb = t->lb;
    return MPI_SUCCESS;
}

int mpi_type_ub(MpiDatatype dtype, int *ub)
{
    MpiTypeInfo *t = find_type(dtype);
    if (!t) { *ub = 0; return MPI_ERR_TYPE; }
    *ub = t->ub;
    return MPI_SUCCESS;
}

bool mpi_type_is_basic(MpiDatatype dtype)
{
    for (int i = 0; g_basic_types[i].name != NULL; i++) {
        if (g_basic_types[i].id == dtype) return true;
    }
    return false;
}

int mpi_type_get_true_extent(MpiDatatype dtype, int *true_lb,
                              int *true_extent)
{
    MpiTypeInfo *t = find_type(dtype);
    if (!t) return MPI_ERR_TYPE;
    if (true_lb) *true_lb = t->lb;
    if (true_extent) *true_extent = t->extent;
    return MPI_SUCCESS;
}

/* ── Contiguous type ────────────────────────────────────────────────────── */
int mpi_type_contiguous(int count, MpiDatatype oldtype,
                         MpiDatatype *newtype)
{
    init_types_table();
    MpiTypeInfo *old = find_type(oldtype);
    if (!old || count <= 0) return MPI_ERR_TYPE;
    if (register_type(newtype) != MPI_SUCCESS) return MPI_ERR_TYPE;
    MpiTypeInfo *t = find_type(*newtype);
    if (!t) return MPI_ERR_TYPE;
    t->constructor_kind = MPI_TYPE_CONTIGUOUS;
    t->contig_count = count;
    t->contig_oldtype = oldtype;
    t->size = count * old->size;
    t->extent = count * old->size;
    t->lb = 0;
    t->ub = count * old->size;
    t->is_committed = false;
    t->alignment = old->alignment;
    snprintf(t->name, sizeof(t->name), "contiguous(%d,%s)",
             count, old->name);
    return MPI_SUCCESS;
}

/* ── Vector type ────────────────────────────────────────────────────────── */
int mpi_type_vector(int count, int blocklength, int stride,
                     MpiDatatype oldtype, MpiDatatype *newtype)
{
    init_types_table();
    MpiTypeInfo *old = find_type(oldtype);
    if (!old || count <= 0 || blocklength <= 0) return MPI_ERR_TYPE;
    if (register_type(newtype) != MPI_SUCCESS) return MPI_ERR_TYPE;
    MpiTypeInfo *t = find_type(*newtype);
    if (!t) return MPI_ERR_TYPE;
    t->constructor_kind = MPI_TYPE_VECTOR;
    t->vec_count = count;
    t->vec_blocklength = blocklength;
    t->vec_stride = stride;
    t->vec_oldtype = oldtype;
    t->vec_in_bytes = false;
    t->size = count * blocklength * old->size;
    t->extent = ((count - 1) * stride + blocklength) * old->size;
    if (t->extent < t->size) t->extent = t->size;
    t->lb = 0;
    t->ub = t->extent;
    t->alignment = old->alignment;
    snprintf(t->name, sizeof(t->name), "vector(%d,%d,%d,%s)",
             count, blocklength, stride, old->name);
    return MPI_SUCCESS;
}

/* ── Hvector type (stride in bytes) ─────────────────────────────────────── */
int mpi_type_hvector(int count, int blocklength, int stride,
                      MpiDatatype oldtype, MpiDatatype *newtype)
{
    init_types_table();
    MpiTypeInfo *old = find_type(oldtype);
    if (!old || count <= 0 || blocklength <= 0) return MPI_ERR_TYPE;
    if (register_type(newtype) != MPI_SUCCESS) return MPI_ERR_TYPE;
    MpiTypeInfo *t = find_type(*newtype);
    if (!t) return MPI_ERR_TYPE;
    t->constructor_kind = MPI_TYPE_HVECTOR;
    t->vec_count = count;
    t->vec_blocklength = blocklength;
    t->vec_stride = stride;
    t->vec_oldtype = oldtype;
    t->vec_in_bytes = true;
    t->size = count * blocklength * old->size;
    t->extent = (count - 1) * stride + blocklength * old->size;
    if (t->extent < t->size) t->extent = t->size;
    t->lb = 0;
    t->ub = t->extent;
    t->alignment = old->alignment;
    snprintf(t->name, sizeof(t->name), "hvector(%d,%d,%d,%s)",
             count, blocklength, stride, old->name);
    return MPI_SUCCESS;
}

/* ── Indexed type ───────────────────────────────────────────────────────── */
int mpi_type_indexed(int count, const int blocklengths[],
                      const int displacements[], MpiDatatype oldtype,
                      MpiDatatype *newtype)
{
    init_types_table();
    MpiTypeInfo *old = find_type(oldtype);
    if (!old || count <= 0) return MPI_ERR_TYPE;
    if (register_type(newtype) != MPI_SUCCESS) return MPI_ERR_TYPE;
    MpiTypeInfo *t = find_type(*newtype);
    if (!t) return MPI_ERR_TYPE;
    t->constructor_kind = MPI_TYPE_INDEXED;
    t->idx_count = count;
    t->idx_blocklengths = malloc((size_t)count * sizeof(int));
    t->idx_displacements = malloc((size_t)count * sizeof(int));
    if (t->idx_blocklengths && blocklengths)
        memcpy(t->idx_blocklengths, blocklengths,
               (size_t)count * sizeof(int));
    if (t->idx_displacements && displacements)
        memcpy(t->idx_displacements, displacements,
               (size_t)count * sizeof(int));
    t->idx_oldtype = oldtype;
    t->idx_in_bytes = false;

    int total_size = 0;
    int max_end = 0;
    for (int i = 0; i < count; i++) {
        int blk = blocklengths ? blocklengths[i] : 1;
        int disp = displacements ? displacements[i] : 0;
        total_size += blk * old->size;
        int end = (disp + blk) * old->size;
        if (end > max_end) max_end = end;
    }
    t->size = total_size;
    t->extent = max_end;
    if (t->extent < total_size) t->extent = total_size;
    t->lb = 0;
    t->ub = t->extent;
    snprintf(t->name, sizeof(t->name), "indexed(%d,...)", count);
    return MPI_SUCCESS;
}

/* ── Hindexed type (displacements in bytes) ─────────────────────────────── */
int mpi_type_hindexed(int count, const int blocklengths[],
                       const int displacements[], MpiDatatype oldtype,
                       MpiDatatype *newtype)
{
    init_types_table();
    MpiTypeInfo *old = find_type(oldtype);
    if (!old || count <= 0) return MPI_ERR_TYPE;
    if (register_type(newtype) != MPI_SUCCESS) return MPI_ERR_TYPE;
    MpiTypeInfo *t = find_type(*newtype);
    if (!t) return MPI_ERR_TYPE;
    t->constructor_kind = MPI_TYPE_HINDEXED;
    t->idx_count = count;
    t->idx_blocklengths = malloc((size_t)count * sizeof(int));
    t->idx_displacements = malloc((size_t)count * sizeof(int));
    if (t->idx_blocklengths && blocklengths)
        memcpy(t->idx_blocklengths, blocklengths,
               (size_t)count * sizeof(int));
    if (t->idx_displacements && displacements)
        memcpy(t->idx_displacements, displacements,
               (size_t)count * sizeof(int));
    t->idx_oldtype = oldtype;
    t->idx_in_bytes = true;

    int total_size = 0, max_end = 0;
    for (int i = 0; i < count; i++) {
        int blk = blocklengths ? blocklengths[i] : 1;
        int disp = displacements ? displacements[i] : 0;
        total_size += blk * old->size;
        int end = disp + blk * old->size;
        if (end > max_end) max_end = end;
    }
    t->size = total_size;
    t->extent = max_end;
    if (t->extent < total_size) t->extent = total_size;
    t->lb = 0;
    t->ub = t->extent;
    snprintf(t->name, sizeof(t->name), "hindexed(%d,...)", count);
    return MPI_SUCCESS;
}

/* ── Struct type ────────────────────────────────────────────────────────── */
int mpi_type_create_struct(int count, const int blocklengths[],
                            const int displacements[],
                            const MpiDatatype types[],
                            MpiDatatype *newtype)
{
    init_types_table();
    if (count <= 0 || !newtype) return MPI_ERR_TYPE;
    if (register_type(newtype) != MPI_SUCCESS) return MPI_ERR_TYPE;
    MpiTypeInfo *t = find_type(*newtype);
    if (!t) return MPI_ERR_TYPE;
    t->constructor_kind = MPI_TYPE_STRUCT;
    t->struct_count = count;
    t->struct_blocklengths = malloc((size_t)count * sizeof(int));
    t->struct_displacements = malloc((size_t)count * sizeof(int));
    t->struct_types = malloc((size_t)count * sizeof(MpiDatatype));
    if (t->struct_blocklengths && blocklengths)
        memcpy(t->struct_blocklengths, blocklengths,
               (size_t)count * sizeof(int));
    if (t->struct_displacements && displacements)
        memcpy(t->struct_displacements, displacements,
               (size_t)count * sizeof(int));
    if (t->struct_types && types)
        memcpy(t->struct_types, types, (size_t)count * sizeof(MpiDatatype));

    int total_size = 0, max_end = 0;
    for (int i = 0; i < count; i++) {
        MpiTypeInfo *elem = find_type(types ? types[i] : MPI_INT);
        int esize = elem ? elem->size : 4;
        int blk = blocklengths ? blocklengths[i] : 1;
        int disp = displacements ? displacements[i] : 0;
        total_size += blk * esize;
        int end = disp + blk * esize;
        if (end > max_end) max_end = end;
    }
    t->size = total_size;
    t->extent = max_end;
    if (t->extent < total_size) t->extent = total_size;
    t->lb = 0;
    t->ub = t->extent;
    snprintf(t->name, sizeof(t->name), "struct(%d)", count);
    return MPI_SUCCESS;
}

/* ── Subarray type ──────────────────────────────────────────────────────── */
int mpi_type_create_subarray(int ndims, const int sizes[],
                              const int subsizes[], const int starts[],
                              int order, MpiDatatype oldtype,
                              MpiDatatype *newtype)
{
    init_types_table();
    MpiTypeInfo *old = find_type(oldtype);
    if (!old || ndims <= 0 || ndims > 4) return MPI_ERR_TYPE;
    if (register_type(newtype) != MPI_SUCCESS) return MPI_ERR_TYPE;
    MpiTypeInfo *t = find_type(*newtype);
    if (!t) return MPI_ERR_TYPE;
    t->constructor_kind = MPI_TYPE_SUBARRAY;
    t->sub_ndims = ndims;
    for (int i = 0; i < ndims; i++) {
        t->sub_sizes[i] = sizes[i];
        t->sub_subsizes[i] = subsizes[i];
        t->sub_starts[i] = starts[i];
    }
    t->sub_oldtype = oldtype;
    t->sub_order = order;

    int total_elements = 1;
    for (int i = 0; i < ndims; i++) total_elements *= subsizes[i];
    t->size = total_elements * old->size;
    t->extent = t->size;
    int stride = old->size;
    if (order == MPI_ORDER_FORTRAN) {
        for (int i = 0; i < ndims; i++) stride *= sizes[i];
    } else {
        for (int i = 0; i < ndims; i++) stride *= sizes[i];
    }
    t->extent = stride;
    if (t->extent < t->size) t->extent = t->size;
    t->lb = 0;
    t->ub = t->extent;
    snprintf(t->name, sizeof(t->name), "subarray(%dd)", ndims);
    return MPI_SUCCESS;
}

/* ── Darray type ────────────────────────────────────────────────────────── */
int mpi_type_create_darray(int size, int rank, int ndims,
                            const int gsizes[], const int distribs[],
                            const int dargs[], const int psizes[],
                            int order, MpiDatatype oldtype,
                            MpiDatatype *newtype)
{
    (void)size; (void)rank; (void)ndims; (void)gsizes; (void)distribs;
    (void)dargs; (void)psizes; (void)order;
    return mpi_type_contiguous(1, oldtype, newtype);
}

/* ── Create resized ─────────────────────────────────────────────────────── */
int mpi_type_create_resized(MpiDatatype oldtype, int lb, int extent,
                             MpiDatatype *newtype)
{
    init_types_table();
    MpiTypeInfo *old = find_type(oldtype);
    if (!old) return MPI_ERR_TYPE;
    if (register_type(newtype) != MPI_SUCCESS) return MPI_ERR_TYPE;
    MpiTypeInfo *t = find_type(*newtype);
    if (!t) return MPI_ERR_TYPE;
    memcpy(t, old, sizeof(MpiTypeInfo));
    t->id = *newtype;
    t->lb = lb;
    t->extent = extent;
    snprintf(t->name, sizeof(t->name), "resized(%s)", old->name);
    return MPI_SUCCESS;
}

/* ── Commit / Free ──────────────────────────────────────────────────────── */
int mpi_type_commit(MpiDatatype *dtype)
{
    if (!dtype || *dtype == MPI_DATATYPE_NULL) return MPI_ERR_TYPE;
    MpiTypeInfo *t = find_type(*dtype);
    if (!t) return MPI_ERR_TYPE;
    t->is_committed = true;
    return MPI_SUCCESS;
}

int mpi_type_free(MpiDatatype *dtype)
{
    if (!dtype || *dtype == MPI_DATATYPE_NULL) return MPI_ERR_TYPE;
    MpiTypeInfo *t = find_type(*dtype);
    if (t) {
        free(t->idx_blocklengths);
        free(t->idx_displacements);
        free(t->struct_blocklengths);
        free(t->struct_displacements);
        free(t->struct_types);
        memset(t, 0, sizeof(MpiTypeInfo));
        t->id = MPI_DATATYPE_NULL;
    }
    *dtype = MPI_DATATYPE_NULL;
    return MPI_SUCCESS;
}

int mpi_type_dup(MpiDatatype oldtype, MpiDatatype *newtype)
{
    MpiTypeInfo *old = find_type(oldtype);
    if (!old) return MPI_ERR_TYPE;
    if (register_type(newtype) != MPI_SUCCESS) return MPI_ERR_TYPE;
    MpiTypeInfo *t = find_type(*newtype);
    if (!t) return MPI_ERR_TYPE;
    memcpy(t, old, sizeof(MpiTypeInfo));
    t->id = *newtype;
    return MPI_SUCCESS;
}

int mpi_type_get_contents(MpiDatatype dtype, MpiTypeInfo *info)
{
    MpiTypeInfo *t = find_type(dtype);
    if (!t) return MPI_ERR_TYPE;
    memcpy(info, t, sizeof(MpiTypeInfo));
    return MPI_SUCCESS;
}

int mpi_type_get_envelope(MpiDatatype dtype, int *num_integers,
                           int *num_addresses, int *num_datatypes,
                           int *combiner)
{
    MpiTypeInfo *t = find_type(dtype);
    if (!t) return MPI_ERR_TYPE;
    if (num_integers) *num_integers = 4;
    if (num_addresses) *num_addresses = 0;
    if (num_datatypes) *num_datatypes = 1;
    if (combiner) *combiner = t->constructor_kind;
    return MPI_SUCCESS;
}

/* ── Pack / Unpack ──────────────────────────────────────────────────────── */
int mpi_pack(const void *inbuf, int incount, MpiDatatype dtype,
             void *outbuf, int outsize, int *position, MpiComm comm)
{
    (void)comm;
    MpiTypeInfo *t = find_type(dtype);
    int elem_size = t ? t->size : (int)mpi_type_get_basic_size(dtype);
    if (elem_size <= 0) elem_size = 4;
    int total = incount * elem_size;
    if (!position) return MPI_ERR_BUFFER;
    if (*position + total > outsize) return MPI_ERR_BUFFER;
    if (inbuf && outbuf) {
        memcpy((char *)outbuf + *position, inbuf, (size_t)total);
    }
    *position += total;
    return MPI_SUCCESS;
}

int mpi_unpack(const void *inbuf, int insize, int *position,
               void *outbuf, int outcount, MpiDatatype dtype,
               MpiComm comm)
{
    (void)comm;
    MpiTypeInfo *t = find_type(dtype);
    int elem_size = t ? t->size : (int)mpi_type_get_basic_size(dtype);
    if (elem_size <= 0) elem_size = 4;
    int total = outcount * elem_size;
    if (!position) return MPI_ERR_BUFFER;
    if (*position + total > insize) return MPI_ERR_BUFFER;
    if (inbuf && outbuf) {
        memcpy(outbuf, (const char *)inbuf + *position, (size_t)total);
    }
    *position += total;
    return MPI_SUCCESS;
}

int mpi_pack_size(int incount, MpiDatatype dtype, MpiComm comm, int *size)
{
    (void)comm;
    MpiTypeInfo *t = find_type(dtype);
    int elem_size = t ? t->size : (int)mpi_type_get_basic_size(dtype);
    if (elem_size <= 0) elem_size = 4;
    *size = incount * elem_size;
    return MPI_SUCCESS;
}

int mpi_pack_external(const char datarep[], const void *inbuf,
                       int incount, MpiDatatype dtype,
                       void *outbuf, int outsize, int *position)
{
    (void)datarep; /* "external32" or "native" */
    return mpi_pack(inbuf, incount, dtype, outbuf, outsize, position, 0);
}

int mpi_unpack_external(const char datarep[], const void *inbuf,
                         int insize, int *position,
                         void *outbuf, int outcount, MpiDatatype dtype)
{
    (void)datarep;
    return mpi_unpack(inbuf, insize, position, outbuf, outcount, dtype, 0);
}

int mpi_pack_external_size(const char datarep[], int incount,
                            MpiDatatype dtype, int *size)
{
    (void)datarep;
    return mpi_pack_size(incount, dtype, 0, size);
}

/* ── Utility: get basic size ────────────────────────────────────────────── */
size_t mpi_type_get_basic_size(MpiDatatype dtype)
{
    MpiTypeInfo *t = find_type(dtype);
    if (t) return (size_t)t->size;
    for (int i = 0; g_basic_types[i].name != NULL; i++) {
        if (g_basic_types[i].id == dtype)
            return (size_t)g_basic_types[i].size;
    }
    return 4;
}

/* ── Apply type to memory (pack_mode=true: pack; false: unpack) ────────── */
int mpi_type_apply(const MpiTypeInfo *info, const void *base, void *buf,
                    size_t buf_len, bool pack_mode)
{
    (void)info; (void)base; (void)buf; (void)buf_len; (void)pack_mode;
    return MPI_SUCCESS;
}

/* ── Address / Hvector / Hindexed with MpiAint ──────────────────────────── */
int mpi_get_address(const void *location, MpiAint *address)
{
    if (address) *address = (MpiAint)(uintptr_t)location;
    return MPI_SUCCESS;
}

int mpi_type_create_hvector(int count, int blocklength, MpiAint stride,
                             MpiDatatype oldtype, MpiDatatype *newtype)
{
    return mpi_type_hvector(count, blocklength, (int)stride, oldtype,
                            newtype);
}

int mpi_type_create_hindexed(int count, const int blocklengths[],
                              const MpiAint displacements[],
                              MpiDatatype oldtype, MpiDatatype *newtype)
{
    int *disps_int = malloc((size_t)count * sizeof(int));
    if (disps_int) {
        for (int i = 0; i < count; i++)
            disps_int[i] = (int)displacements[i];
    }
    int rc = mpi_type_hindexed(count, blocklengths, disps_int, oldtype,
                               newtype);
    free(disps_int);
    return rc;
}

int mpi_type_create_hindexed_block(int count, int blocklength,
                                    const MpiAint displacements[],
                                    MpiDatatype oldtype,
                                    MpiDatatype *newtype)
{
    int *blks = malloc((size_t)count * sizeof(int));
    int *disps_int = malloc((size_t)count * sizeof(int));
    if (!blks || !disps_int) {
        free(blks); free(disps_int);
        return MPI_ERR_BUFFER;
    }
    for (int i = 0; i < count; i++) {
        blks[i] = blocklength;
        disps_int[i] = (int)displacements[i];
    }
    int rc = mpi_type_hindexed(count, blks, disps_int, oldtype, newtype);
    free(blks); free(disps_int);
    return rc;
}

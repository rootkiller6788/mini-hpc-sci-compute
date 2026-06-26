#ifndef MPI_DATATYPE_H
#define MPI_DATATYPE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "mpi_point_to_point.h"

/* ── Basic datatype constants ───────────────────────────────────────────── */
#define MPI_DATATYPE_NULL          ((MpiDatatype)0)
#define MPI_CHAR                   ((MpiDatatype)1)
#define MPI_SHORT                  ((MpiDatatype)2)
#define MPI_INT                    ((MpiDatatype)3)
#define MPI_LONG                   ((MpiDatatype)4)
#define MPI_LONG_LONG              ((MpiDatatype)5)
#define MPI_FLOAT                  ((MpiDatatype)6)
#define MPI_DOUBLE                 ((MpiDatatype)7)
#define MPI_LONG_DOUBLE            ((MpiDatatype)8)
#define MPI_UNSIGNED_CHAR          ((MpiDatatype)9)
#define MPI_UNSIGNED_SHORT         ((MpiDatatype)10)
#define MPI_UNSIGNED               ((MpiDatatype)11)
#define MPI_UNSIGNED_LONG          ((MpiDatatype)12)
#define MPI_UNSIGNED_LONG_LONG     ((MpiDatatype)13)
#define MPI_BYTE                   ((MpiDatatype)14)
#define MPI_WCHAR                  ((MpiDatatype)15)
#define MPI_PACKED                 ((MpiDatatype)16)
#define MPI_INT8_T                 ((MpiDatatype)17)
#define MPI_INT16_T                ((MpiDatatype)18)
#define MPI_INT32_T                ((MpiDatatype)19)
#define MPI_INT64_T                ((MpiDatatype)20)
#define MPI_UINT8_T                ((MpiDatatype)21)
#define MPI_UINT16_T               ((MpiDatatype)22)
#define MPI_UINT32_T               ((MpiDatatype)23)
#define MPI_UINT64_T               ((MpiDatatype)24)
#define MPI_C_BOOL                 ((MpiDatatype)25)
#define MPI_C_FLOAT_COMPLEX        ((MpiDatatype)26)
#define MPI_C_DOUBLE_COMPLEX       ((MpiDatatype)27)
#define MPI_C_LONG_DOUBLE_COMPLEX  ((MpiDatatype)28)
#define MPI_AINT                   ((MpiDatatype)29)
#define MPI_OFFSET                 ((MpiDatatype)30)

#define MPI_FIRST_USER_DTYPE       64
#define MPI_MAX_TYPE_SIZE          65536

/* ── Type constructor kinds ─────────────────────────────────────────────── */
#define MPI_TYPE_CONTIGUOUS  100
#define MPI_TYPE_VECTOR      101
#define MPI_TYPE_HVECTOR     102
#define MPI_TYPE_INDEXED     103
#define MPI_TYPE_HINDEXED    104
#define MPI_TYPE_STRUCT      105
#define MPI_TYPE_SUBARRAY    106
#define MPI_TYPE_DARRAY      107

/* ── Subarray ordering ──────────────────────────────────────────────────── */
#define MPI_ORDER_C        0
#define MPI_ORDER_FORTRAN  1

/* ── Distribution ordering for darray ───────────────────────────────────── */
#define MPI_DISTRIBUTE_BLOCK       0
#define MPI_DISTRIBUTE_CYCLIC      1
#define MPI_DISTRIBUTE_DFLT_DARG   (-1)

/* ── Type info structure ────────────────────────────────────────────────── */
typedef struct MpiTypeInfo {
    MpiDatatype   id;
    int           size;
    int           extent;
    int           lb;
    int           ub;
    bool          is_committed;
    int           constructor_kind;

    /* Contiguous */
    int           contig_count;
    MpiDatatype   contig_oldtype;

    /* Vector / Hvector */
    int           vec_count;
    int           vec_blocklength;
    int           vec_stride;
    MpiDatatype   vec_oldtype;
    bool          vec_in_bytes;

    /* Indexed / Hindexed */
    int           idx_count;
    int          *idx_blocklengths;
    int          *idx_displacements;
    MpiDatatype   idx_oldtype;
    bool          idx_in_bytes;

    /* Struct */
    int           struct_count;
    int          *struct_blocklengths;
    int          *struct_displacements;
    MpiDatatype  *struct_types;

    /* Subarray */
    int           sub_ndims;
    int           sub_sizes[4];
    int           sub_subsizes[4];
    int           sub_starts[4];
    MpiDatatype   sub_oldtype;
    int           sub_order;

    /* Darray */
    int           darray_ndims;
    int           darray_gsizes[4];
    int           darray_distribs[4];
    int           darray_dargs[4];
    int           darray_psizes[4];
    MpiDatatype   darray_oldtype;
    int           darray_order;

    /* Metadata */
    int           alignment;
    char          name[64];
} MpiTypeInfo;

/* ── Data representation string for pack/unpack external ────────────────── */
#define MPI_DATAREP_EXTERNAL32  "external32"
#define MPI_DATAREP_NATIVE      "native"

/* ── Basic type queries ─────────────────────────────────────────────────── */
int  mpi_type_size(MpiDatatype dtype, int *size);
int  mpi_type_extent(MpiDatatype dtype, int *extent);
int  mpi_type_lb(MpiDatatype dtype, int *lb);
int  mpi_type_ub(MpiDatatype dtype, int *ub);
bool mpi_type_is_basic(MpiDatatype dtype);
int  mpi_type_get_true_extent(MpiDatatype dtype, int *true_lb,
                              int *true_extent);

/* ── Derived datatype constructors ──────────────────────────────────────── */
int  mpi_type_contiguous(int count, MpiDatatype oldtype, MpiDatatype *newtype);
int  mpi_type_vector(int count, int blocklength, int stride,
                     MpiDatatype oldtype, MpiDatatype *newtype);
int  mpi_type_hvector(int count, int blocklength, int stride,
                      MpiDatatype oldtype, MpiDatatype *newtype);
int  mpi_type_indexed(int count, const int blocklengths[],
                      const int displacements[], MpiDatatype oldtype,
                      MpiDatatype *newtype);
int  mpi_type_hindexed(int count, const int blocklengths[],
                       const int displacements[], MpiDatatype oldtype,
                       MpiDatatype *newtype);
int  mpi_type_create_struct(int count, const int blocklengths[],
                            const int displacements[],
                            const MpiDatatype types[],
                            MpiDatatype *newtype);
int  mpi_type_create_subarray(int ndims, const int sizes[],
                              const int subsizes[], const int starts[],
                              int order, MpiDatatype oldtype,
                              MpiDatatype *newtype);
int  mpi_type_create_darray(int size, int rank, int ndims,
                            const int gsizes[], const int distribs[],
                            const int dargs[], const int psizes[],
                            int order, MpiDatatype oldtype,
                            MpiDatatype *newtype);
int  mpi_type_create_resized(MpiDatatype oldtype, int lb, int extent,
                             MpiDatatype *newtype);

/* ── Type lifecycle ─────────────────────────────────────────────────────── */
int  mpi_type_commit(MpiDatatype *dtype);
int  mpi_type_free(MpiDatatype *dtype);
int  mpi_type_dup(MpiDatatype oldtype, MpiDatatype *newtype);
int  mpi_type_get_contents(MpiDatatype dtype, MpiTypeInfo *info);
int  mpi_type_get_envelope(MpiDatatype dtype, int *num_integers,
                            int *num_addresses, int *num_datatypes,
                            int *combiner);

/* ── Pack / Unpack ──────────────────────────────────────────────────────── */
int  mpi_pack(const void *inbuf, int incount, MpiDatatype dtype,
              void *outbuf, int outsize, int *position, MpiComm comm);
int  mpi_unpack(const void *inbuf, int insize, int *position,
                void *outbuf, int outcount, MpiDatatype dtype,
                MpiComm comm);
int  mpi_pack_size(int incount, MpiDatatype dtype, MpiComm comm, int *size);
int  mpi_pack_external(const char datarep[], const void *inbuf,
                        int incount, MpiDatatype dtype,
                        void *outbuf, int outsize, int *position);
int  mpi_unpack_external(const char datarep[], const void *inbuf,
                          int insize, int *position,
                          void *outbuf, int outcount, MpiDatatype dtype);
int  mpi_pack_external_size(const char datarep[], int incount,
                             MpiDatatype dtype, int *size);

/* ── Utility helpers ────────────────────────────────────────────────────── */
size_t mpi_type_get_basic_size(MpiDatatype dtype);
int    mpi_type_apply(const MpiTypeInfo *info, const void *base, void *buf,
                      size_t buf_len, bool pack_mode);

/* ── Address handling ───────────────────────────────────────────────────── */
typedef int64_t MpiAint;
int  mpi_get_address(const void *location, MpiAint *address);
int  mpi_type_create_hvector(int count, int blocklength, MpiAint stride,
                              MpiDatatype oldtype, MpiDatatype *newtype);
int  mpi_type_create_hindexed(int count, const int blocklengths[],
                               const MpiAint displacements[],
                               MpiDatatype oldtype, MpiDatatype *newtype);
int  mpi_type_create_hindexed_block(int count, int blocklength,
                                     const MpiAint displacements[],
                                     MpiDatatype oldtype,
                                     MpiDatatype *newtype);

#endif /* MPI_DATATYPE_H */

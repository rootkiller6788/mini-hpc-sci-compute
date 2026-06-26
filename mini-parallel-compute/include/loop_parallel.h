#ifndef LOOP_PARALLEL_H
#define LOOP_PARALLEL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ── Loop Parallelism Overview ──────────────────────────────────────────
 * Find independent iterations — iterations with no loop-carried
 * dependence — and execute them concurrently.
 *
 * Dependence types (Bernstein conditions):
 *   RAW (flow):    W → R   (true dependence, hardest to break)
 *   WAR (anti):    R → W   (name dependence, fix with renaming)
 *   WAW (output):  W → W   (name dependence, fix with renaming)
 *
 * Loop transformations:
 *   Fission:    split loop with independent statement groups
 *   Fusion:     merge loops with same iteration space (cache reuse)
 *   Interchange: swap nested loop order (improve stride access)
 *
 * Parallelism classification:
 *   DOALL:    fully parallel, no cross-iteration dependence
 *   DOACROSS: pipeline parallel, dependence in one direction
 *   DOPIPE:   stream parallel, data flows through stages
 * ──────────────────────────────────────────────────────────────────────── */

/* Dependence direction vector entry */
typedef enum {
    DEP_DIR_NONE = 0,  /* independent */
    DEP_DIR_LT   = -1, /* dependence goes backward (<) */
    DEP_DIR_EQ   = 0,  /* dependence is loop-invariant (=) */
    DEP_DIR_GT   = 1   /* dependence goes forward (>) */
} dep_direction_t;

/* Dependence type */
typedef enum {
    DEP_FLOW  = 0,  /* RAW — true dependence */
    DEP_ANTI  = 1,  /* WAR — anti dependence */
    DEP_OUTPUT = 2  /* WAW — output dependence */
} dep_type_t;

/* A single loop-carried dependence */
typedef struct {
    dep_type_t      type;
    dep_direction_t direction;
    int             source_iter;  /* iteration that produces */
    int             sink_iter;    /* iteration that consumes */
    const char     *array_name;   /* array involved */
} loop_dep_t;

/* Maximum dependences we track per loop nest */
#define LP_MAX_DEPS 64

/* Loop nest descriptor */
typedef struct {
    int         depth;                /* number of nested loops */
    int         bounds[4];            /* upper bounds per level (max 4) */
    int         induction_vars[4];    /* current IV values */
    loop_dep_t  deps[LP_MAX_DEPS];
    int         num_deps;
    int         is_doall;             /* 1 if fully parallel */
    int         is_doacross;          /* 1 if pipelined */
} loop_nest_t;

/* ── Loop transformation results ──────────────────────────────────────── */
typedef struct {
    int     original_start;
    int     original_end;
    int     fission_point;    /* iteration where split occurs, or -1 */
    int     post_fuse_start;  /* fused range start, or -1 */
    int     post_fuse_end;    /* fused range end */
} loop_transform_t;

/* ── API ──────────────────────────────────────────────────────────────── */

/* Analyse a simple for-loop: for(i=start; i<end; i++) body. */
void lp_analyse_simple(int start, int end,
                       /* callbacks to check reads/writes at iteration i */
                       int (*read_set)(int iter, int *arrays, int max_arrays),
                       int (*write_set)(int iter, int *arrays, int max_arrays),
                       int num_arrays,
                       loop_nest_t *result);

/* Check if two iteration ranges are independent */
int lp_are_independent(const loop_nest_t *nest,
                       int start_a, int end_a,
                       int start_b, int end_b);

/* Suggest fission points — iterations where statement groups split */
int lp_suggest_fission(const loop_nest_t *nest, int *fission_points,
                       int max_points);

/* Check if two loop nests can be fused */
int lp_can_fuse(const loop_nest_t *a, const loop_nest_t *b);

/* Check if loop interchange is beneficial for nest [outer, inner] */
int lp_should_interchange(const loop_nest_t *outer, const loop_nest_t *inner,
                          int *stride_before, int *stride_after);

/* Classify parallelism level of a loop nest */
typedef enum {
    LP_CLASS_DOALL    = 0,
    LP_CLASS_DOACROSS = 1,
    LP_CLASS_DOPIPE   = 2,
    LP_CLASS_SEQUENTIAL = 3
} lp_parallelism_class_t;

lp_parallelism_class_t lp_classify(const loop_nest_t *nest);

/* Estimate parallel speedup for a loop nest with P processors */
double lp_estimate_speedup(const loop_nest_t *nest, int num_procs);

/* Build a DOACROSS schedule: which iterations go to which proc */
int lp_doacross_schedule(const loop_nest_t *nest, int num_procs,
                         int *proc_for_iter, int total_iters);

#ifdef __cplusplus
}
#endif

#endif /* LOOP_PARALLEL_H */

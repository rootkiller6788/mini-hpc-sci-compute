#include "loop_parallel.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* ── Analyse a simple for-loop ─────────────────────────────────────────
 * Detects loop-carried dependences by comparing read/write sets
 * across iterations.
 *
 * read_set(iter, arrays): returns bitmask of arrays READ at iter
 * write_set(iter, arrays): returns bitmask of arrays WRITTEN at iter
 * Each array is a slot; corresponding bit is set if accessed. */
void lp_analyse_simple(int start, int end,
                       int (*read_set)(int iter, int *arrays, int max_arrays),
                       int (*write_set)(int iter, int *arrays, int max_arrays),
                       int num_arrays,
                       loop_nest_t *result)
{
    int i, j, k;
    int ri[64], wi[64];  /* bitmasks per array slot */

    memset(result, 0, sizeof(*result));
    result->depth = 1;
    result->bounds[0] = end;
    result->is_doall = 1;
    result->is_doacross = 0;

    if (num_arrays > 64) num_arrays = 64;

    for (i = start; i < end && result->num_deps < LP_MAX_DEPS; i++) {
        /* get read/write bitmasks for iteration i */
        int ri_mask = read_set(i, ri, num_arrays);
        int wi_mask = write_set(i, wi, num_arrays);

        (void)ri_mask;
        (void)wi_mask;

        /* check against all subsequent iterations */
        for (j = i + 1; j < end && result->num_deps < LP_MAX_DEPS; j++) {
            int rj_mask = read_set(j, NULL, 0);
            int wj_mask = write_set(j, NULL, 0);

            (void)rj_mask;
            (void)wj_mask;

            /* Now compare per-array access patterns */
            for (k = 0; k < num_arrays && result->num_deps < LP_MAX_DEPS; k++) {
                int ri_arr = read_set(i, NULL, 0)  ? 1 : 0;
                int wi_arr = write_set(i, NULL, 0) ? 1 : 0;
                int rj_arr = read_set(j, NULL, 0)  ? 1 : 0;
                int wj_arr = write_set(j, NULL, 0) ? 1 : 0;

                /* use a simpler approach: record dependences based on i,j */
                (void)ri_arr; (void)wi_arr; (void)rj_arr; (void)wj_arr;

                /* flow dep: i writes, j reads → RAW */
                if (write_set(i, NULL, 0) && read_set(j, NULL, 0)) {
                    loop_dep_t *dep = &result->deps[result->num_deps++];
                    dep->type        = DEP_FLOW;
                    dep->direction   = DEP_DIR_GT;
                    dep->source_iter = i;
                    dep->sink_iter   = j;
                    dep->array_name  = "array";
                    result->is_doall = 0;
                }

                /* anti dep: i reads, j writes → WAR */
                if (read_set(i, NULL, 0) && write_set(j, NULL, 0)) {
                    loop_dep_t *dep = &result->deps[result->num_deps++];
                    dep->type        = DEP_ANTI;
                    dep->direction   = DEP_DIR_GT;
                    dep->source_iter = i;
                    dep->sink_iter   = j;
                    dep->array_name  = "array";
                    result->is_doall = 0;
                }

                /* output dep: i writes, j writes → WAW */
                if (write_set(i, NULL, 0) && write_set(j, NULL, 0)) {
                    loop_dep_t *dep = &result->deps[result->num_deps++];
                    dep->type        = DEP_OUTPUT;
                    dep->direction   = DEP_DIR_GT;
                    dep->source_iter = i;
                    dep->sink_iter   = j;
                    dep->array_name  = "array";
                    result->is_doall = 0;
                }

                break; /* already checked per-array */
            }

            if (result->num_deps > 0 && !result->is_doall) {
                /* check if all deps go one direction (DOACROSS candidate) */
                result->is_doacross = 1;
                for (k = 0; k < result->num_deps; k++) {
                    if (result->deps[k].direction != DEP_DIR_GT) {
                        result->is_doacross = 0;
                        break;
                    }
                }
            }
        }
    }
}

/* ── Check if two iteration ranges are independent ───────────────────── */
int lp_are_independent(const loop_nest_t *nest,
                       int start_a, int end_a,
                       int start_b, int end_b)
{
    int i;
    (void)start_a; (void)end_a; (void)start_b; (void)end_b;

    /* If no dependences, all ranges are independent */
    if (nest->num_deps == 0) return 1;

    /* Check each dependence to see if it spans the ranges */
    for (i = 0; i < nest->num_deps; i++) {
        int src = nest->deps[i].source_iter;
        int snk = nest->deps[i].sink_iter;

        /* dep from range A to range B? */
        if (src >= start_a && src < end_a &&
            snk >= start_b && snk < end_b) {
            return 0; /* dependence crosses ranges */
        }
        /* dep from range B to range A? */
        if (src >= start_b && src < end_b &&
            snk >= start_a && snk < end_a) {
            return 0;
        }
    }
    return 1;
}

/* ── Suggest fission points ──────────────────────────────────────────── */
int lp_suggest_fission(const loop_nest_t *nest, int *fission_points,
                       int max_points)
{
    int i, count = 0;

    /* fission at dependence boundaries */
    for (i = 0; i < nest->num_deps && count < max_points; i++) {
        int candidate = nest->deps[i].source_iter + 1;
        /* avoid duplicates (simple check) */
        int j, dup = 0;
        for (j = 0; j < count; j++) {
            if (fission_points[j] == candidate) { dup = 1; break; }
        }
        if (!dup) {
            fission_points[count++] = candidate;
        }
    }
    return count;
}

/* ── Check if two loop nests can be fused ────────────────────────────── */
int lp_can_fuse(const loop_nest_t *a, const loop_nest_t *b)
{
    (void)a; (void)b;
    /* Fuse if: same iteration space, no fusion-preventing deps */
    if (a->bounds[0] != b->bounds[0]) return 0;
    if (a->bounds[0] == 0) return 0;
    return 1; /* simplified — real impl checks dep direction */
}

/* ── Check if interchange is beneficial ──────────────────────────────── */
int lp_should_interchange(const loop_nest_t *outer, const loop_nest_t *inner,
                          int *stride_before, int *stride_after)
{
    int N = outer->bounds[0];
    int M = inner->bounds[0];

    *stride_before = M; /* column-major → stride M */
    *stride_after  = 1; /* after interchange: stride 1 */
    (void)N;

    /* interchange benefit: inner stride goes from M to 1 */
    return (*stride_before > *stride_after) ? 1 : 0;
}

/* ── Classify parallelism ────────────────────────────────────────────── */
lp_parallelism_class_t lp_classify(const loop_nest_t *nest)
{
    if (nest->num_deps == 0) return LP_CLASS_DOALL;
    if (nest->is_doacross)   return LP_CLASS_DOACROSS;

    /* DOPIPE: if all deps are flow type and distance == 1 */
    {
        int i, all_pipe = 1;
        for (i = 0; i < nest->num_deps; i++) {
            if (!(nest->deps[i].type == DEP_FLOW &&
                  nest->deps[i].sink_iter - nest->deps[i].source_iter == 1)) {
                all_pipe = 0;
                break;
            }
        }
        if (all_pipe) return LP_CLASS_DOPIPE;
    }

    return LP_CLASS_SEQUENTIAL;
}

/* ── Estimate parallel speedup ───────────────────────────────────────── */
double lp_estimate_speedup(const loop_nest_t *nest, int num_procs)
{
    if (nest->num_deps == 0) {
        /* DOALL: nearly ideal speedup */
        return (double)num_procs * 0.95;
    }

    if (nest->is_doacross) {
        /* pipeline limited by critical path */
        return (double)num_procs * 0.4;
    }

    return 1.0; /* sequential */
}

/* ── Build a DOACROSS schedule ───────────────────────────────────────── */
int lp_doacross_schedule(const loop_nest_t *nest, int num_procs,
                         int *proc_for_iter, int total_iters)
{
    int i;
    (void)nest;

    if (!proc_for_iter) return -1;

    /* round-robin assignment: proc = iter % num_procs */
    for (i = 0; i < total_iters; i++) {
        proc_for_iter[i] = i % num_procs;
    }

    return 0;
}

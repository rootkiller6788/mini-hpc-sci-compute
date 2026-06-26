#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "loop_parallel.h"

/* ── Example read/write sets ─────────────────────────────────────────── */

/* Case 1: Pure parallel (no dependences)
 *   for i in [0, N): A[i] = B[i] + C[i]
 *   each iteration is independent */
static int doall_read(int iter, int *arrays, int max_arrays)
{
    (void)iter; (void)arrays; (void)max_arrays;
    return 1; /* reads B, C */
}
static int doall_write(int iter, int *arrays, int max_arrays)
{
    (void)iter; (void)arrays; (void)max_arrays;
    return 1; /* writes A */
}

/* Case 2: Reduction pattern
 *   for i in [0, N): sum += A[i]
 *   WAW on sum, RAW on sum — sequential */
static int reduction_read(int iter, int *arrays, int max_arrays)
{
    (void)iter; (void)arrays; (void)max_arrays;
    return 1; /* reads sum, A[i] */
}
static int reduction_write(int iter, int *arrays, int max_arrays)
{
    (void)iter; (void)arrays; (void)max_arrays;
    return 1; /* writes sum */
}

/* Case 3: Forward dependence (DOACROSS candidate)
 *   for i in [1, N): A[i] = A[i-1] + B[i]
 *   RAW on A from i-1 to i */
static int forward_read(int iter, int *arrays, int max_arrays)
{
    (void)iter; (void)arrays; (void)max_arrays;
    return 1; /* reads A[i-1], B[i] */
}
static int forward_write(int iter, int *arrays, int max_arrays)
{
    (void)iter; (void)arrays; (void)max_arrays;
    return 1; /* writes A[i] */
}

int main(void)
{
    int fission_points[16];
    int num_fission, i;

    printf("=== mini-parallel-compute: Loop Parallelism ===\n\n");

    /* ── 1. Analyse DOALL loop ─────────────────────────────────────── */
    printf("1. DOALL loop: for(i=0; i<16; i++) A[i] = B[i] + C[i]\n");
    {
        loop_nest_t nest;
        lp_analyse_simple(0, 16,
                          doall_read, doall_write, 3, &nest);
        printf("   Dependences found: %d\n", nest.num_deps);
        printf("   DOALL: %s\n", nest.is_doall ? "YES" : "NO");
        printf("   Classification: ");
        switch (lp_classify(&nest)) {
            case LP_CLASS_DOALL:    printf("DOALL\n");    break;
            case LP_CLASS_DOACROSS: printf("DOACROSS\n"); break;
            case LP_CLASS_DOPIPE:   printf("DOPIPE\n");   break;
            case LP_CLASS_SEQUENTIAL: printf("SEQUENTIAL\n"); break;
        }
        printf("   Est. speedup with P=8: %.2f\n", lp_estimate_speedup(&nest, 8));
    }

    /* ── 2. Analyse reduction loop ──────────────────────────────────── */
    printf("\n2. Reduction loop: for(i=0; i<16; i++) sum += A[i]\n");
    {
        loop_nest_t nest;
        lp_analyse_simple(0, 16,
                          reduction_read, reduction_write, 2, &nest);
        printf("   Dependences found: %d\n", nest.num_deps);
        printf("   DOALL: %s\n", nest.is_doall ? "YES" : "NO");
        printf("   Classification: ");
        switch (lp_classify(&nest)) {
            case LP_CLASS_DOALL:    printf("DOALL\n");    break;
            case LP_CLASS_DOACROSS: printf("DOACROSS\n"); break;
            case LP_CLASS_DOPIPE:   printf("DOPIPE\n");   break;
            default:                printf("SEQUENTIAL\n"); break;
        }
    }

    /* ── 3. Analyse forward-dependence loop ────────────────────────── */
    printf("\n3. Forward-dep: for(i=1; i<16; i++) A[i] = A[i-1] + B[i]\n");
    {
        loop_nest_t nest;
        lp_analyse_simple(1, 16,
                          forward_read, forward_write, 2, &nest);
        printf("   Dependences found: %d\n", nest.num_deps);
        for (i = 0; i < nest.num_deps; i++) {
            const char *tname;
            switch (nest.deps[i].type) {
                case DEP_FLOW:   tname = "RAW(flow)"; break;
                case DEP_ANTI:   tname = "WAR(anti)"; break;
                case DEP_OUTPUT: tname = "WAW(output)"; break;
                default:         tname = "?"; break;
            }
            printf("   Dep %d: %s  iter %d→%d  %s\n",
                   i, tname,
                   nest.deps[i].source_iter, nest.deps[i].sink_iter,
                   nest.deps[i].array_name);
        }
        printf("   DOACROSS: %s\n", nest.is_doacross ? "YES" : "NO");
        printf("   Classification: ");
        switch (lp_classify(&nest)) {
            case LP_CLASS_DOALL:    printf("DOALL\n");    break;
            case LP_CLASS_DOACROSS: printf("DOACROSS\n"); break;
            case LP_CLASS_DOPIPE:   printf("DOPIPE\n");   break;
            default:                printf("SEQUENTIAL\n"); break;
        }
    }

    /* ── 4. Dependence Type Overview ────────────────────────────────── */
    printf("\n4. Dependence Types:\n");
    printf("   RAW (flow):     W[j] → R[i]    true dep   — hardest\n");
    printf("   WAR (anti):     R[j] → W[i]    name dep   — renaming fixes\n");
    printf("   WAW (output):   W[j] → W[i]    name dep   — renaming fixes\n");

    /* ── 5. Loop Transformations ────────────────────────────────────── */
    printf("\n5. Loop Transformations:\n");
    printf("   Fission:       split independent statement groups\n");
    printf("   Fusion:        merge same-iteration-space loops\n");
    printf("   Interchange:   swap nested loops for better stride\n");

    {
        loop_nest_t outer = {{1}, {0}}, inner = {{1}, {0}};
        outer.bounds[0] = 1024;
        inner.bounds[0] = 1024;
        {
            int sb, sa;
            int benefit = lp_should_interchange(&outer, &inner, &sb, &sa);
            printf("   Interchange: stride %d→%d  benefit=%s\n",
                   sb, sa, benefit ? "YES" : "NO");
        }
    }

    /* ── 6. Fission points ──────────────────────────────────────────── */
    printf("\n6. Suggest Fission:\n");
    {
        loop_nest_t nest;
        lp_analyse_simple(1, 16, forward_read, forward_write, 2, &nest);
        num_fission = lp_suggest_fission(&nest, fission_points, 16);
        printf("   Fission points: %d (", num_fission);
        for (i = 0; i < num_fission; i++) {
            printf("%d%s", fission_points[i],
                   i < num_fission - 1 ? ", " : "");
        }
        printf(")\n");
    }

    /* ── 7. DOACROSS schedule ───────────────────────────────────────── */
    printf("\n7. DOACROSS Schedule (P=4, 16 iterations):\n");
    {
        loop_nest_t nest;
        int proc_for_iter[16];
        lp_analyse_simple(1, 16, forward_read, forward_write, 2, &nest);
        lp_doacross_schedule(&nest, 4, proc_for_iter, 16);
        printf("   Iter → Proc: ");
        for (i = 0; i < 16; i++) {
            printf("i%02d:P%d ", i, proc_for_iter[i]);
            if ((i + 1) % 8 == 0) printf("\n                ");
        }
        printf("\n");
    }

    /* ── 8. Parallelism Classification Summary ──────────────────────── */
    printf("\n8. Summary:\n");
    printf("   DOALL:      fully parallel, all iterations independent\n");
    printf("   DOACROSS:   pipeline parallel, dependences go forward\n");
    printf("   DOPIPE:     stream parallel, data flows stage to stage\n");
    printf("   SEQUENTIAL: must run serially\n");

    printf("\nDone.\n");
    return 0;
}

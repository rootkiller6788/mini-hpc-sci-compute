#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "amdahl_gustafson.h"

/* ── Helper: print a separator ───────────────────────────────────────── */
static void print_sep(const char *title)
{
    printf("\n%s\n", title);
    printf("────────────────────────────────────────────────────────\n");
}

/* ── Helper: print scaling curve as text ─────────────────────────────── */
static void print_curve(const scaling_curve_t *curve)
{
    int i;
    printf(" %-4s | %-10s | %-12s | %-10s | %-10s | %-8s\n",
           "P", "Amdahl", "Gustafson", "Effic(%)", "Time/proc", "K-F e");
    printf("──────┼────────────┼──────────────┼────────────┼────────────┼─────────\n");
    for (i = 0; i < curve->num_points; i++) {
        const scaling_point_t *pt = &curve->points[i];
        printf(" %4d | %10.4f | %12.4f | %9.1f%% | %10.4f | %7.4f\n",
               pt->num_procs,
               pt->amdahl_speedup,
               pt->gustafson_speedup,
               pt->efficiency * 100.0,
               pt->time_per_proc,
               pt->overhead);
    }
}

/* ── Main demo ───────────────────────────────────────────────────────── */
int main(void)
{
    int i;

    printf("═══════════════════════════════════════════════════════════\n");
    printf("  mini-parallel-compute: Amdahl & Gustafson Analysis Demo\n");
    printf("═══════════════════════════════════════════════════════════\n");

    /* ── Part 1: Basic Scaling Laws ──────────────────────────────────── */
    print_sep("Part 1: Amdahl vs Gustafson — Basic Comparison");

    {
        double p_vals[] = {0.50, 0.75, 0.90, 0.95, 0.99};
        int    n_vals[] = {1, 2, 4, 8, 16, 32, 64};
        size_t p_count = sizeof(p_vals) / sizeof(p_vals[0]);
        size_t n_count = sizeof(n_vals) / sizeof(n_vals[0]);
        size_t pi, ni;

        for (pi = 0; pi < p_count; pi++) {
            double p = p_vals[pi];
            printf("\n  Parallel fraction = %.0f%%\n", p * 100.0);
            printf("  %-4s %-10s %-12s %-10s\n",
                   "P", "Amdahl", "Gustafson", "Efficiency");
            printf("  ────────────────────────────────────────\n");
            for (ni = 0; ni < n_count; ni++) {
                int n = n_vals[ni];
                double a = amdahl_speedup(p, n);
                double g = gustafson_speedup(p, n);
                double e = (n > 1) ? a / (double)n : 1.0;
                printf("  %4d %10.3f %12.3f %10.1f%%\n", n, a, g, e * 100.0);
            }
        }
    }

    /* ── Part 2: Scaling Curves ───────────────────────────────────────── */
    print_sep("Part 2: Scaling Curves (p=0.95, P=1..64)");

    {
        scaling_curve_t curve;
        ag_build_curve(&curve, 0.95, 64, "Strong Scaling (p=0.95)");
        print_curve(&curve);
    }

    /* Diminishing returns */
    {
        scaling_curve_t curve;
        ag_build_curve(&curve, 0.95, 64, "p=0.95");
        int dr = ag_diminishing_returns(&curve);
        printf("\n  Diminishing returns start at P ≈ %d\n", dr);
    }

    /* ── Part 3: Scalability Analysis ─────────────────────────────────── */
    print_sep("Part 3: Strong vs Weak Scaling");

    printf("\n  Strong Scaling (fixed problem size):\n");
    printf("    As P increases, serial fraction dominates.\n");
    printf("    Speedup bounded by 1/(1-p).\n");

    {
        double p_vals[] = {0.9, 0.95, 0.99};
        int    procs[]  = {1, 4, 16, 64};
        size_t pi, ni;

        for (pi = 0; pi < 3; pi++) {
            double p = p_vals[pi];
            printf("\n    p=%.0f%%:  limit = %.1f\n",
                   p * 100.0, 1.0 / (1.0 - p));
            printf("    P=1: speedup=1.00\n");
            for (ni = 1; ni < 4; ni++) {
                int n = procs[ni];
                double s = amdahl_speedup(p, n);
                printf("    P=%d: speedup=%.2f  (%.0f%% of ideal)\n",
                       n, s, s / (double)n * 100.0);
            }
        }
    }

    printf("\n  Weak Scaling (problem size ∝ P):\n");
    printf("    Gustafson's Law shows that with larger problems,\n");
    printf("    scaling can approach linear.\n");

    {
        double p = 0.95;
        int procs[] = {1, 2, 4, 8, 16, 32, 64, 128, 256};
        int num = 9;
        printf("\n    p=%.0f%%:\n", p * 100.0);
        printf("    %-6s %-12s %-14s\n", "P", "Gustafson S", "vs Linear");
        for (i = 0; i < num; i++) {
            int n = procs[i];
            double g = gustafson_speedup(p, n);
            printf("    %-6d %-12.3f %-14.3f\n", n, g, (double)n - g);
        }
    }

    /* ── Part 4: Karp-Flatt Metric ────────────────────────────────────── */
    print_sep("Part 4: Karp-Flatt Serial Fraction Analysis");

    printf("\n  Karp-Flatt metric reveals if overhead (not just serial\n");
    printf("  code) is limiting scalability.\n");
    printf("  e = (1/S - 1/P) / (1 - 1/P)\n\n");

    {
        double p = 0.95;
        int procs[] = {2, 4, 8, 16, 32, 64, 128};
        int num = 7;
        printf("  p=%.0f%%:\n", p * 100.0);
        printf("  %-6s %-10s %-10s\n", "P", "Speedup", "e (K-F)");
        for (i = 0; i < num; i++) {
            scaling_point_t pt = ag_compute_point(p, procs[i]);
            printf("  %-6d %-10.4f %-10.6f\n",
                   procs[i], pt.amdahl_speedup, pt.overhead);
        }
        printf("\n  Note: Increasing e with P indicates overhead growth.\n");
    }

    /* ── Part 5: Load Imbalance ───────────────────────────────────────── */
    print_sep("Part 5: Load Imbalance Analysis");

    {
        printf("\n  5.1 Well-balanced workload:\n");
        double balanced_times[] = {1.0, 1.02, 0.98, 1.01, 0.99, 1.0};
        load_balance_t lb = ag_analyse_load(balanced_times, 6);
        printf("      min=%.3f  max=%.3f  avg=%.3f\n",
               lb.min_time, lb.max_time, lb.avg_time);
        printf("      imbalance ratio=%.3f  wasted=%.1f%%\n",
               lb.imbalance_ratio, lb.wasted_fraction * 100.0);

        printf("\n  5.2 Poorly-balanced workload:\n");
        double imbal_times[] = {1.0, 1.5, 2.0, 3.0, 1.2, 1.0};
        lb = ag_analyse_load(imbal_times, 6);
        printf("      min=%.3f  max=%.3f  avg=%.3f\n",
               lb.min_time, lb.max_time, lb.avg_time);
        printf("      imbalance ratio=%.3f  wasted=%.1f%%\n",
               lb.imbalance_ratio, lb.wasted_fraction * 100.0);

        printf("\n  5.3 Extremely imbalanced workload:\n");
        double bad_times[] = {0.5, 0.6, 0.55, 10.0, 0.5, 0.55};
        lb = ag_analyse_load(bad_times, 6);
        printf("      min=%.3f  max=%.3f  avg=%.3f\n",
               lb.min_time, lb.max_time, lb.avg_time);
        printf("      imbalance ratio=%.3f  wasted=%.1f%%\n",
               lb.imbalance_ratio, lb.wasted_fraction * 100.0);
    }

    /* ── Part 6: Communication Overhead ───────────────────────────────── */
    print_sep("Part 6: Speedup with Communication Overhead");

    {
        double p = 0.95;
        double overheads[] = {0.0, 0.001, 0.005, 0.01, 0.05};
        int    procs[]    = {1, 4, 16, 64, 256};
        size_t oi, pi;
        int num_procs = 5;

        printf("\n  Effect of per-processor communication overhead:\n");
        printf("  %-8s", "Overhead");
        for (pi = 0; pi < (size_t)num_procs; pi++) {
            printf(" P=%-3d ", procs[pi]);
        }
        printf("\n  ─────────────────────────────────────────────────\n");
        for (oi = 0; oi < 5; oi++) {
            double oh = overheads[oi];
            printf("  %-8.3f", oh);
            for (pi = 0; pi < (size_t)num_procs; pi++) {
                double s = ag_speedup_with_overhead(p, procs[pi], oh);
                printf(" %5.2f", s);
            }
            printf("\n");
        }
    }

    /* ── Part 7: Isoefficiency ────────────────────────────────────────── */
    print_sep("Part 7: Isoefficiency Analysis");

    {
        int procs[] = {2, 4, 8, 16, 32, 64};
        int num = 6;

        printf("\n  Problem size needed to maintain 50%% efficiency:\n");
        printf("  %-6s %-14s (low comm)  %-14s (high comm)\n",
               "P", "W(iso)", "W(iso)");
        printf("  ──────────────────────────────────────────────────\n");
        for (i = 0; i < num; i++) {
            double w_low  = ag_isoefficiency(0.95, procs[i], 0.1, 0.001);
            double w_high = ag_isoefficiency(0.95, procs[i], 0.1, 0.01);
            printf("  %-6d %-14.3f %-14.3f\n", procs[i], w_low, w_high);
        }
    }

    /* ── Part 8: Runtime Prediction ───────────────────────────────────── */
    print_sep("Part 8: Runtime Prediction Model");

    {
        int procs[] = {1, 2, 4, 8, 16, 32};
        int num = 6;
        double serial = 100.0;   /* ms */
        double parallel = 900.0; /* ms */

        printf("\n  Problem: T_serial=100ms, T_parallel=900ms\n");
        printf("  %-6s %-14s (no comm)  %-14s (low comm)  %-14s (high comm)\n",
               "P", "T_total", "T_total", "T_total");
        printf("  ────────────────────────────────────────────────────────────────\n");
        for (i = 0; i < num; i++) {
            double t0 = ag_predict_runtime(serial, parallel, procs[i], 0.0);
            double t1 = ag_predict_runtime(serial, parallel, procs[i], 0.5);
            double t2 = ag_predict_runtime(serial, parallel, procs[i], 2.0);
            printf("  %-6d %-14.2f %-14.2f %-14.2f\n",
                   procs[i], t0, t1, t2);
        }
    }

    /* ── Part 9: Ideal vs Realistic ───────────────────────────────────── */
    print_sep("Part 9: Ideal vs Realistic Speedup Summary");

    {
        double p = 0.95;
        int procs[] = {1, 2, 4, 8, 16, 32, 64, 128};
        int num = 8;

        printf("\n  Parallel fraction = %.0f%%\n", p * 100.0);
        printf("  %-6s %-10s %-10s %-10s %-10s\n",
               "P", "Ideal", "Amdahl", "Gustafson", "w/overhead");
        printf("  ──────────────────────────────────────────────────\n");
        for (i = 0; i < num; i++) {
            int n = procs[i];
            double ideal = ag_ideal_speedup(n);
            double amd   = amdahl_speedup(p, n);
            double gus   = gustafson_speedup(p, n);
            double real  = ag_speedup_with_overhead(p, n, 0.002);
            printf("  %-6d %-10.1f %-10.2f %-10.2f %-10.2f\n",
                   n, ideal, amd, gus, real);
        }
    }

    printf("\n═══════════════════════════════════════════════════════════\n");
    printf("  Demo complete.\n");
    printf("═══════════════════════════════════════════════════════════\n");

    return 0;
}

#include "amdahl_gustafson.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdio.h>

/* ── Compute a single scaling point ──────────────────────────────────── */
scaling_point_t ag_compute_point(double parallel_fraction, int num_procs)
{
    scaling_point_t pt;
    double n;

    memset(&pt, 0, sizeof(pt));
    pt.parallel_fraction = parallel_fraction;
    pt.num_procs = num_procs;
    n = (double)num_procs;

    if (num_procs <= 0) return pt;
    if (num_procs == 1) {
        pt.amdahl_speedup     = 1.0;
        pt.gustafson_speedup  = 1.0;
        pt.efficiency         = 1.0;
        pt.serial_fraction    = 1.0 - parallel_fraction;
        pt.overhead           = 0.0;
        pt.time_per_proc      = 1.0;
        return pt;
    }

    /* Amdahl */
    pt.amdahl_speedup = 1.0 / ((1.0 - parallel_fraction) +
                                parallel_fraction / n);

    /* Gustafson: S = n - alpha*(n-1) = 1 + p*(n-1) where alpha=1-p */
    pt.gustafson_speedup = 1.0 + parallel_fraction * (n - 1.0);

    /* Efficiency: speedup / N */
    pt.efficiency = pt.amdahl_speedup / n;

    /* Karp-Flatt serial fraction */
    if (pt.amdahl_speedup > 0.0 && n > 1.0) {
        pt.serial_fraction = ((1.0 / pt.amdahl_speedup) - (1.0 / n)) /
                             (1.0 - (1.0 / n));
    } else {
        pt.serial_fraction = 1.0;
    }

    /* Karp-Flatt overhead metric */
    pt.overhead = pt.serial_fraction;

    /* Normalised time per processor */
    pt.time_per_proc = (1.0 - parallel_fraction) + parallel_fraction / n;

    return pt;
}

/* ── Build a full scaling curve ──────────────────────────────────────── */
void ag_build_curve(scaling_curve_t *curve, double parallel_fraction,
                    int max_procs, const char *label)
{
    int i;

    memset(curve, 0, sizeof(*curve));
    curve->parallel_fraction = parallel_fraction;
    curve->label = label;

    if (max_procs > AG_MAX_POINTS) max_procs = AG_MAX_POINTS;

    for (i = 0; i < max_procs; i++) {
        curve->points[i] = ag_compute_point(parallel_fraction, i + 1);
    }
    curve->num_points = max_procs;
}

/* ── Find diminishing returns point ──────────────────────────────────── */
int ag_diminishing_returns(const scaling_curve_t *curve)
{
    int i;
    for (i = 1; i < curve->num_points - 1; i++) {
        double gain = curve->points[i + 1].amdahl_speedup -
                      curve->points[i].amdahl_speedup;
        double prev_gain = (i > 0)
            ? curve->points[i].amdahl_speedup - curve->points[i - 1].amdahl_speedup
            : gain;

        /* Relative improvement < 5% indicates diminishing returns */
        if (prev_gain > 0.0 && gain / prev_gain < 0.05) {
            return curve->points[i].num_procs;
        }
    }
    return curve->num_points > 0 ? curve->points[curve->num_points - 1].num_procs : 1;
}

/* ── Ideal speedup ───────────────────────────────────────────────────── */
double ag_ideal_speedup(int num_procs)
{
    return (double)num_procs;
}

/* ── Load balance analysis ───────────────────────────────────────────── */
load_balance_t ag_analyse_load(const double *worker_times, int num_workers)
{
    load_balance_t lb;
    int i;
    double sum;

    memset(&lb, 0, sizeof(lb));
    if (num_workers <= 0 || !worker_times) return lb;

    lb.min_time = worker_times[0];
    lb.max_time = worker_times[0];
    sum = 0.0;

    for (i = 0; i < num_workers; i++) {
        if (worker_times[i] < lb.min_time) lb.min_time = worker_times[i];
        if (worker_times[i] > lb.max_time) lb.max_time = worker_times[i];
        sum += worker_times[i];
    }

    lb.avg_time = sum / (double)num_workers;

    if (lb.min_time > 0.0) {
        lb.imbalance_ratio = lb.max_time / lb.min_time;
    } else {
        lb.imbalance_ratio = 1.0;
    }

    if (lb.max_time > 0.0) {
        lb.wasted_fraction = 1.0 - lb.avg_time / lb.max_time;
    } else {
        lb.wasted_fraction = 0.0;
    }

    return lb;
}

/* ── Speedup with communication overhead ─────────────────────────────── */
double ag_speedup_with_overhead(double parallel_fraction, int num_procs,
                                double overhead_per_proc)
{
    double n = (double)num_procs;
    double serial = 1.0 - parallel_fraction;
    double parallel_portion = parallel_fraction / n;
    double comm_cost = overhead_per_proc * n;

    if (num_procs <= 0) return 0.0;

    return 1.0 / (serial + parallel_portion + comm_cost);
}

/* ── Isoefficiency ─────────────────────────────────────────────────────
 * W = K * (P * To) / (1 - E)
 * where To = serial_work + comm_overhead
 * This computes the problem size W needed to maintain efficiency E */
double ag_isoefficiency(double parallel_fraction, int num_procs,
                        double serial_work, double comm_overhead)
{
    double p = (double)num_procs;
    double to = serial_work + comm_overhead * p;

    (void)parallel_fraction;

    if (num_procs <= 1) return 1.0;

    /* W = K * (P * To) / (1 - E_target), where E_target = 0.5 as default */
    return p * to / 0.5;
}

/* ── Predict runtime ─────────────────────────────────────────────────── */
double ag_predict_runtime(double serial_time, double parallel_time,
                          int num_procs, double comm_cost)
{
    double n = (double)num_procs;

    if (num_procs <= 0) return serial_time + parallel_time;

    return serial_time + parallel_time / n + comm_cost * n;
}

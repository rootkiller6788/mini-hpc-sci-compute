#ifndef AMDAHL_GUSTAFSON_H
#define AMDAHL_GUSTAFSON_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ── Scaling Models ─────────────────────────────────────────────────────
 *
 * Strong Scaling:
 *   Fixed problem size, increase processor count P.
 *   Amdahl's Law gives the upper bound.
 *   Speedup(N) = 1 / ((1-P_parallel) + P_parallel/N)
 *   As N→∞, Speedup → 1/(1-P_parallel) ← serial fraction dominates.
 *
 * Weak Scaling:
 *   Problem size grows proportionally with processor count.
 *   Gustafson's Law: S(N) = N - P_parallel*(N-1)
 *   Or equivalently: S = N + (1-N)*P_parallel
 *   Shows that large problems can scale well.
 *
 * Karp-Flatt Metric:
 *   Serial fraction e = (1/S - 1/N) / (1 - 1/N)
 *   If e increases with N, there is overhead (not just serial code).
 *
 * Efficiency:
 *   E = Speedup / N   (ideally 1.0, i.e. 100%)
 * ──────────────────────────────────────────────────────────────────────── */

/* ── Scaling result ───────────────────────────────────────────────────── */
typedef struct {
    int     num_procs;       /* number of processors */
    double  parallel_fraction; /* fraction of work that is parallel [0,1] */
    double  amdahl_speedup;   /* upper bound per Amdahl */
    double  gustafson_speedup; /* scaled speedup per Gustafson */
    double  efficiency;       /* speedup / num_procs */
    double  serial_fraction;  /* Karp-Flatt: serial fraction */
    double  overhead;         /* (1/S - 1/N) / (1 - 1/N) — K-F metric */
    double  time_per_proc;    /* normalised execution time */
} scaling_point_t;

/* ── Scaling curve ────────────────────────────────────────────────────── */
#define AG_MAX_POINTS 128

typedef struct {
    scaling_point_t points[AG_MAX_POINTS];
    int             num_points;
    double          parallel_fraction;
    const char     *label;
} scaling_curve_t;

/* ── API ──────────────────────────────────────────────────────────────── */

/* Compute a single scaling point */
scaling_point_t ag_compute_point(double parallel_fraction, int num_procs);

/* Build a full scaling curve from 1 to max_procs processors */
void ag_build_curve(scaling_curve_t *curve, double parallel_fraction,
                    int max_procs, const char *label);

/* Find the point of diminishing returns (where next proc adds < 5%) */
int ag_diminishing_returns(const scaling_curve_t *curve);

/* Compute ideal speedup for comparison */
double ag_ideal_speedup(int num_procs);

/* Load imbalance analysis */
typedef struct {
    double  min_time;
    double  max_time;
    double  avg_time;
    double  imbalance_ratio;   /* max/min */
    double  wasted_fraction;   /* 1 - avg/max */
} load_balance_t;

/* Given per-worker execution times, compute load balance metrics */
load_balance_t ag_analyse_load(const double *worker_times, int num_workers);

/* ── Extended scaling models ──────────────────────────────────────────── */

/* Model with communication overhead: speedup limited by bandwidth */
double ag_speedup_with_overhead(double parallel_fraction, int num_procs,
                                double overhead_per_proc);

/* Isoefficiency: find rate at which problem size must grow to
 * maintain efficiency E as P increases. Returns isoefficiency function
 * value: W = f(P).  Smaller is better. */
double ag_isoefficiency(double parallel_fraction, int num_procs,
                        double serial_work, double comm_overhead);

/* Predict runtime given problem size and processor count */
double ag_predict_runtime(double serial_time, double parallel_time,
                          int num_procs, double comm_cost);

/* ── Core speedup formulas (also in data_task_parallel.h) ──────────────── */

/* Amdahl's Law: speedup = 1 / ((1-p) + p/n) */
double amdahl_speedup(double parallel_fraction, int num_proc);

/* Gustafson's Law: speedup = n + (1-n)*p */
double gustafson_speedup(double parallel_fraction, int num_proc);

#ifdef __cplusplus
}
#endif

#endif /* AMDAHL_GUSTAFSON_H */

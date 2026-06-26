#include "perf_model.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>
#include <time.h>

perf_counter_set_t perf_counters_init(void)
{
    perf_counter_set_t cs;
    memset(&cs, 0, sizeof(cs));
    cs.valid = 0;
    return cs;
}

perf_counter_set_t perf_counters_read(void)
{
    perf_counter_set_t cs;
    memset(&cs, 0, sizeof(cs));
    cs.elapsed_sec = (double)clock() / (double)CLOCKS_PER_SEC;
    cs.valid = 1;
    return cs;
}

perf_metrics_t perf_metrics_compute(const perf_counter_set_t *cs)
{
    perf_metrics_t m;
    memset(&m, 0, sizeof(m));
    if (!cs || !cs->valid) return m;
    uint64_t cycles = cs->values[PERF_EVENT_CYCLES];
    uint64_t instrs = cs->values[PERF_EVENT_INSTRUCTIONS];
    if (cycles > 0) {
        m.ipc = (double)instrs / (double)cycles;
        m.cpi = (double)cycles / (double)instrs;
    }
    if (cs->elapsed_sec > 0.0) {
        m.gflops = (double)cs->values[PERF_EVENT_FLOPS_DP] / (cs->elapsed_sec * 1e9);
        double total_bytes = (double)(cs->values[PERF_EVENT_BYTES_READ] +
                                       cs->values[PERF_EVENT_BYTES_WRITE]);
        m.bandwidth_gbs = total_bytes / (cs->elapsed_sec * 1e9);
        if (total_bytes > 0.0)
            m.arithmetic_intensity = (double)cs->values[PERF_EVENT_FLOPS_DP] / total_bytes;
    }
    return m;
}

double perf_elapsed_sec(const perf_counter_set_t *start,
                        const perf_counter_set_t *end)
{
    if (!start || !end) return 0.0;
    return end->elapsed_sec - start->elapsed_sec;
}

void perf_metrics_print(const perf_metrics_t *m)
{
    if (!m) return;
    printf("=== Performance Metrics ===\n");
    printf("IPC:                %.3f\n", m->ipc);
    printf("CPI:                %.3f\n", m->cpi);
    printf("GFLOPS:             %.3f\n", m->gflops);
    printf("Bandwidth (GB/s):   %.3f\n", m->bandwidth_gbs);
    printf("Arith Intensity:    %.4f FLOP/byte\n", m->arithmetic_intensity);
    printf("L1 Miss Rate:       %.2f%%\n", m->l1_miss_rate * 100.0);
    printf("L2 Miss Rate:       %.2f%%\n", m->l2_miss_rate * 100.0);
    printf("L3 Miss Rate:       %.2f%%\n", m->l3_miss_rate * 100.0);
    printf("Branch Miss Rate:   %.2f%%\n", m->branch_miss_rate * 100.0);
}

double perf_estimate_peak_gflops(void) { return 32.0; }
double perf_estimate_peak_bandwidth_gbs(void) { return 51.2; }

typedef struct {
    void (*body_fn)(void *ctx, int iter);
    void *ctx;
    int iters;
} microbench_ctx_t;

static void microbench_runner(void *vctx, int outer_iter)
{
    microbench_ctx_t *mc = (microbench_ctx_t *)vctx;
    for (int i = 0; i < mc->iters; i++)
        mc->body_fn(mc->ctx, outer_iter * mc->iters + i);
}

double perf_microbenchmark(size_t n, size_t iters,
                           void (*body_fn)(void *ctx, int iter),
                           void *ctx)
{
    if (!body_fn || n == 0) return 0.0;
    microbench_ctx_t mc;
    mc.body_fn = body_fn;
    mc.ctx = ctx;
    mc.iters = (int)iters;
    clock_t start = clock();
    for (size_t i = 0; i < n; i++)
        microbench_runner(&mc, (int)i);
    clock_t end = clock();
    double total_sec = (double)(end - start) / (double)CLOCKS_PER_SEC;
    return total_sec / (double)(n * iters);
}

double amdahl_speedup(double serial_fraction, int num_processors)
{
    if (num_processors <= 0) return 0.0;
    if (serial_fraction <= 0.0) return (double)num_processors;
    if (serial_fraction >= 1.0) return 1.0;
    double f = serial_fraction;
    double p = (double)num_processors;
    return 1.0 / (f + (1.0 - f) / p);
}

double amdahl_efficiency(double serial_fraction, int num_processors)
{
    double s = amdahl_speedup(serial_fraction, num_processors);
    if (num_processors <= 0) return 0.0;
    return s / (double)num_processors;
}

void amdahl_model_compute(amdahl_model_t *m)
{
    if (!m) return;
    if (m->num_processors <= 0) m->num_processors = 1;
    m->parallel_fraction = 1.0 - m->serial_fraction;
    m->speedup = amdahl_speedup(m->serial_fraction, m->num_processors);
    m->efficiency = amdahl_efficiency(m->serial_fraction, m->num_processors);
}

double gustafson_speedup(double serial_fraction, int num_processors)
{
    if (num_processors <= 0) return 0.0;
    double p = (double)num_processors;
    double s = serial_fraction;
    return p + (1.0 - p) * s;
}

void gustafson_model_compute(gustafson_model_t *m)
{
    if (!m) return;
    if (m->num_processors <= 0) m->num_processors = 1;
    m->scaled_speedup = gustafson_speedup(m->serial_fraction, m->num_processors);
}

double karp_flatt_serial(double speedup, int num_processors)
{
    if (num_processors <= 1 || speedup <= 0.0) return 1.0;
    double inv_s = 1.0 / speedup;
    double inv_p = 1.0 / (double)num_processors;
    double e = (inv_s - inv_p) / (1.0 - inv_p);
    if (e < 0.0) e = 0.0;
    if (e > 1.0) e = 1.0;
    return e;
}

double isoefficiency_factor(double work, double overhead, int p)
{
    if (p <= 1 || work <= 0.0) return 1.0;
    return overhead / work;
}

void scaling_speedup_table(double *result, double serial_fraction,
                           int max_p, scaling_type_t type)
{
    if (!result || max_p <= 0) return;
    for (int p = 1; p <= max_p; p++) {
        if (type == SCALING_STRONG)
            result[p - 1] = amdahl_speedup(serial_fraction, p);
        else
            result[p - 1] = gustafson_speedup(serial_fraction, p);
    }
}

scaling_analysis_t scaling_analyze(const scaling_point_t *points,
                                   int n, scaling_type_t type)
{
    scaling_analysis_t a;
    memset(&a, 0, sizeof(a));
    a.type = type;
    a.num_points = n;
    a.points = NULL;
    if (!points || n <= 0) return a;

    a.points = (scaling_point_t *)malloc((size_t)n * sizeof(scaling_point_t));
    if (!a.points) return a;
    memcpy(a.points, points, (size_t)n * sizeof(scaling_point_t));

    if (n >= 2) {
        double sum_x = 0.0, sum_y = 0.0, sum_xy = 0.0, sum_x2 = 0.0;
        int count = 0;
        for (int i = 0; i < n; i++) {
            if (points[i].num_processors > 1 && points[i].speedup > 1.0) {
                double x = 1.0 / (double)points[i].num_processors;
                double y = 1.0 / points[i].speedup;
                sum_x += x; sum_y += y;
                sum_xy += x * y; sum_x2 += x * x;
                count++;
            }
        }
        if (count >= 2) {
            double denom = (double)count * sum_x2 - sum_x * sum_x;
            if (fabs(denom) > 1e-15) {
                double f_fit = ((double)count * sum_xy - sum_x * sum_y) / denom;
                if (f_fit < 0.0) f_fit = 0.0;
                if (f_fit > 1.0) f_fit = 1.0;
                a.amdahl_serial_frac = f_fit;
            }
        }
    }

    if (n > 0) {
        a.max_processors = points[n - 1].num_processors;
        a.karp_flatt_serial = karp_flatt_serial(
            points[n - 1].speedup, points[n - 1].num_processors);
    }

    if (n >= 2) {
        double t1 = points[0].time_sec;
        double tp = points[n - 1].time_sec;
        double p = (double)points[n - 1].num_processors;
        double ideal_tp = t1 / p;
        double overhead = tp - ideal_tp;
        if (t1 > 0.0) a.isoefficiency_ratio = overhead / t1;
    }
    return a;
}

void scaling_analysis_free(scaling_analysis_t *a)
{
    if (a && a->points) { free(a->points); a->points = NULL; }
}

void scaling_analysis_print(const scaling_analysis_t *a)
{
    if (!a) return;
    printf("=== Scaling Analysis (%s) ===\n",
           a->type == SCALING_STRONG ? "Strong" : "Weak");
    printf("Max Processors:       %d\n", a->max_processors);
    printf("Fitted Serial Frac:   %.4f\n", a->amdahl_serial_frac);
    printf("Karp-Flatt Serial:    %.4f\n", a->karp_flatt_serial);
    printf("Isoefficiency Ratio:  %.4f\n", a->isoefficiency_ratio);

    if (a->points && a->num_points > 0) {
        printf("\n%4s %12s %12s %12s\n", "P", "Time(s)", "Speedup", "Efficiency");
        for (int i = 0; i < a->num_points; i++)
            printf("%4d %12.6f %12.4f %12.4f\n",
                   a->points[i].num_processors, a->points[i].time_sec,
                   a->points[i].speedup, a->points[i].efficiency);
    }
}

double critical_path_speedup(int total_tasks, int serial_tasks, int p)
{
    if (total_tasks <= 0 || p <= 0) return 0.0;
    if (serial_tasks >= total_tasks) return 1.0;
    if (serial_tasks <= 0) return (double)p;
    int pt = total_tasks - serial_tasks;
    if (pt < 0) pt = 0;
    return (double)total_tasks /
           ((double)serial_tasks + (double)pt / (double)p);
}

double littles_law_memory_bytes(double arrival_rate_gb,
                                double avg_latency_ns)
{
    return arrival_rate_gb * avg_latency_ns;
}

double memory_level_parallelism(double miss_rate,
                                double avg_miss_latency_ns,
                                double frequency_ghz)
{
    if (miss_rate <= 0.0 || frequency_ghz <= 0.0) return 0.0;
    double cycles_per_miss = avg_miss_latency_ns * frequency_ghz;
    return miss_rate * cycles_per_miss;
}

double md1_queueing_delay(double utilization, double service_time_ns)
{
    if (utilization >= 1.0) return 1e9;
    if (utilization <= 0.0) return 0.0;
    return (utilization / (1.0 - utilization)) * service_time_ns / 2.0;
}

int roofline_optimization_priority(double ai, double ridge_point)
{
    if (ai < 0.0 || ridge_point <= 0.0) return -1;
    if (ai < ridge_point) return 0;
    return 1;
}

double ai_improvement_estimate(double current_ai,
                               double cache_hit_improvement)
{
    if (cache_hit_improvement <= 0.0) return current_ai;
    if (cache_hit_improvement >= 1.0) return current_ai * 10.0;
    return current_ai / (1.0 - cache_hit_improvement);
}

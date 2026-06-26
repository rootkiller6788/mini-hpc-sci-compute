#ifndef PERF_MODEL_H
#define PERF_MODEL_H

#include <stddef.h>
#include <stdint.h>

#define PERF_MAX_EVENTS 64
#define PERF_MAX_COUNTERS 16

typedef enum {
    PERF_EVENT_CYCLES,
    PERF_EVENT_INSTRUCTIONS,
    PERF_EVENT_L1_MISS,
    PERF_EVENT_L2_MISS,
    PERF_EVENT_L3_MISS,
    PERF_EVENT_BRANCH_MISS,
    PERF_EVENT_FLOPS_SP,
    PERF_EVENT_FLOPS_DP,
    PERF_EVENT_BYTES_READ,
    PERF_EVENT_BYTES_WRITE,
    PERF_EVENT_COUNT
} perf_event_t;

typedef enum {
    SCALING_STRONG,
    SCALING_WEAK
} scaling_type_t;

typedef struct {
    perf_event_t event;
    const char *name;
    const char *unit;
} perf_counter_desc_t;

typedef struct {
    uint64_t values[PERF_EVENT_COUNT];
    double elapsed_sec;
    int valid;
} perf_counter_set_t;

typedef struct {
    double ipc;
    double cpi;
    double gflops;
    double bandwidth_gbs;
    double arithmetic_intensity;
    double l1_miss_rate;
    double l2_miss_rate;
    double l3_miss_rate;
    double branch_miss_rate;
} perf_metrics_t;

typedef struct {
    double serial_fraction;
    double parallel_fraction;
    int num_processors;
    double speedup;
    double efficiency;
} amdahl_model_t;

typedef struct {
    double serial_fraction;
    int num_processors;
    double scaled_speedup;
} gustafson_model_t;

typedef struct {
    int num_processors;
    double time_sec;
    double speedup;
    double efficiency;
    double problem_size;
} scaling_point_t;

typedef struct {
    scaling_type_t type;
    int max_processors;
    int num_points;
    scaling_point_t *points;
    double amdahl_serial_frac;
    double karp_flatt_serial;
    double isoefficiency_ratio;
} scaling_analysis_t;

perf_counter_set_t perf_counters_init(void);
perf_counter_set_t perf_counters_read(void);
perf_metrics_t perf_metrics_compute(const perf_counter_set_t *cs);
double perf_elapsed_sec(const perf_counter_set_t *start,
                        const perf_counter_set_t *end);
void perf_metrics_print(const perf_metrics_t *m);
double perf_estimate_peak_gflops(void);
double perf_estimate_peak_bandwidth_gbs(void);
double perf_microbenchmark(size_t n, size_t iters,
                           void (*body_fn)(void *ctx, int iter),
                           void *ctx);

double amdahl_speedup(double serial_fraction, int num_processors);
double amdahl_efficiency(double serial_fraction, int num_processors);
void amdahl_model_compute(amdahl_model_t *m);
double gustafson_speedup(double serial_fraction, int num_processors);
void gustafson_model_compute(gustafson_model_t *m);
double karp_flatt_serial(double speedup, int num_processors);
double isoefficiency_factor(double work, double overhead, int p);
void scaling_speedup_table(double *result, double serial_fraction,
                           int max_p, scaling_type_t type);
scaling_analysis_t scaling_analyze(const scaling_point_t *points,
                                   int n, scaling_type_t type);
void scaling_analysis_free(scaling_analysis_t *a);
void scaling_analysis_print(const scaling_analysis_t *a);
double critical_path_speedup(int total_tasks, int serial_tasks, int p);

double littles_law_memory_bytes(double arrival_rate_gb,
                                double avg_latency_ns);
double memory_level_parallelism(double miss_rate,
                                double avg_miss_latency_ns,
                                double frequency_ghz);
double md1_queueing_delay(double utilization, double service_time_ns);
int roofline_optimization_priority(double ai, double ridge_point);
double ai_improvement_estimate(double current_ai,
                               double cache_hit_improvement);

#endif

#ifndef ROOFLINE_MODEL_H
#define ROOFLINE_MODEL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ?? Roofline Performance Model ????????????????????????????????????????????
 *
 * The Roofline Model (Williams, Waterman, Patterson 2009, CACM 52(4))
 * bounds achievable performance by two hardware ceilings:
 *
 *   1. Peak Compute (compute roof):   maximum FLOPS the processor can
 *      deliver, limited by functional units and clock frequency.
 *   2. Peak Memory Bandwidth (memory roof): maximum bytes/sec from DRAM,
 *      limited by memory channels, frequency, and bus width.
 *
 * Arithmetic Intensity (AI):
 *   AI = Total FLOPs / Total Bytes Moved
 *   Measured in FLOPS/byte.
 *
 * Attainable Performance:
 *   GFLOP/s = min(Peak Compute, AI x Peak Bandwidth)
 *
 * Bottleneck Classification:
 *   If AI < Peak Compute / Peak Bandwidth:  MEMORY-BOUND
 *   If AI >= Peak Compute / Peak Bandwidth: COMPUTE-BOUND
 *
 * Ridge Point:
 *   The AI value at which the compute roof and memory roof intersect:
 *   AI_ridge = Peak_Compute / Peak_Bandwidth
 *
 * Cache-Aware Refinement:
 *   Different memory levels have different bandwidths. Multi-level
 *   roofline adds ceilings for L1, L2, L3 cache bandwidths.
 *
 * SIMD Vector Lane Utilization:
 *   Ratio of actual SIMD lane usage to theoretical peak. Influences
 *   the effective compute ceiling.
 *
 * Operational Intensity vs Arithmetic Intensity:
 *   Operational intensity (OI) is the measured FLOPs/byte of a specific
 *   kernel. If OI is below AI_ridge, the kernel is memory-bound.
 * ???????????????????????????????????????????????????????????????????????? */

/* Performance metrics with units */
typedef struct {
    double peak_gflops;          /* peak compute in GFLOP/s */
    double peak_bandwidth_gbs;   /* peak DRAM bandwidth in GB/s */
    double l1_bandwidth_gbs;     /* L1 cache bandwidth */
    double l2_bandwidth_gbs;     /* L2 cache bandwidth */
    double l3_bandwidth_gbs;     /* L3 cache bandwidth */
    double simd_width_bits;      /* SIMD register width (e.g., 256 for AVX2) */
    double clock_ghz;            /* processor clock speed */
} hw_spec_t;

/* Result of roofline analysis for a kernel */
typedef struct {
    double arithmetic_intensity;  /* FLOPs/byte */
    double achievable_gflops;     /* estimated performance */
    double ridge_point;           /* AI at compute/memory balance */
    int    is_compute_bound;      /* 1 if compute-bound, 0 if memory-bound */
    double compute_roof_gflops;   /* effective compute ceiling */
    double memory_roof_gflops;    /* bandwidth x AI = max memory-bound perf */
    double simd_efficiency;       /* fraction of peak SIMD used [0,1] */
    const char *bottleneck;       /* human-readable bottleneck description */
} roofline_result_t;

/* ?? Hardware Specification ??????????????????????????????????????????????? */

/**
 * hw_spec_default ? return a default hardware spec (typical x86 server).
 * Intel Xeon Gold 6258R (Cascade Lake, circa 2020):
 *   - 28 cores, 2.7 GHz base, AVX-512
 *   - Peak DP FLOP/s = 28 cores x 2.7 GHz x 32 DP/cycle (AVX-512 FMA)
 *                    = 2419.2 GFLOP/s theoretical
 *   - DRAM bandwidth: 6 channels x 2933 MT/s x 8 bytes = ~140 GB/s
 */
hw_spec_t hw_spec_default(void);

/**
 * hw_spec_custom ? create a custom hardware specification.
 */
hw_spec_t hw_spec_custom(double peak_gflops, double peak_bw_gbs,
                         double clock_ghz, double simd_bits);

/* ?? Roofline Analysis ???????????????????????????????????????????????????? */

/**
 * roofline_analyze ? perform full roofline analysis for a kernel.
 *
 * @param hw          hardware specification
 * @param total_flops total floating-point operations performed by kernel
 * @param total_bytes total bytes read+written by kernel
 * @param simd_lanes_used average number of SIMD lanes actually used [1, simd_width/32]
 * @return roofline analysis result
 */
roofline_result_t roofline_analyze(const hw_spec_t *hw,
                                   double total_flops,
                                   double total_bytes,
                                   double simd_lanes_used);

/**
 * roofline_arithmetic_intensity ? compute AI = FLOPs / Bytes.
 * @return FLOPs per byte; returns HUGE_VAL if bytes == 0.
 */
double roofline_arithmetic_intensity(double total_flops, double total_bytes);

/**
 * roofline_ridge_point ? compute AI where compute meets memory bound.
 * AI_ridge = Peak_Compute / Peak_Bandwidth.
 */
double roofline_ridge_point(double peak_gflops, double peak_bandwidth_gbs);

/**
 * roofline_bottleneck_name ? get human-readable bottleneck description.
 */
const char *roofline_bottleneck_name(const roofline_result_t *result);

/* ?? Micro-Benchmark Estimators ??????????????????????????????????????????? */

/**
 * estimate_stream_triad ? estimate STREAM Triad benchmark performance.
 * STREAM Triad: a[i] = b[i] + q * c[i]
 *   - 2 FLOPs per element (multiply + add)
 *   - 3 reads + 1 write = 4 x 8 bytes = 32 bytes per element (DP)
 *   - AI = 2 / 32 = 0.0625 FLOPs/byte (heavily memory-bound)
 *
 * @param hw          hardware spec
 * @param array_size  number of elements per array
 * @return estimated bandwidth in GB/s
 */
double estimate_stream_triad(const hw_spec_t *hw, int64_t array_size);

/**
 * estimate_dgemm ? estimate dense matrix-matrix multiply performance.
 * DGEMM: C = alpha * A * B + beta * C
 *   - 2*M*N*K FLOPs
 *   - Bytes read ~ M*K + K*N (A and B), minimal write-back
 *   - AI ~ N (for square matrices), typically high ? compute-bound
 *
 * @param hw  hardware spec
 * @param M   rows of A and C
 * @param N   cols of B and C
 * @param K   inner dimension
 * @return estimated GFLOP/s
 */
double estimate_dgemm(const hw_spec_t *hw, int M, int N, int K);

/**
 * estimate_spmv ? estimate sparse matrix-vector multiply performance.
 * SPMV: y = A * x
 *   - 2*nnz FLOPs
 *   - Bytes: nnz*(sizeof(idx)+sizeof(val)) + 2*N*sizeof(val)
 *   - AI ~ 0.25 FLOPs/byte ? typically memory-bound
 *
 * @param hw         hardware spec
 * @param nnz        number of non-zeros
 * @param N          matrix dimension (N x N)
 * @return estimated GFLOP/s
 */
double estimate_spmv(const hw_spec_t *hw, int64_t nnz, int N);

/**
 * estimate_stencil_2d ? estimate 2D stencil performance (5-point).
 * 5-point stencil: out[i][j] = in[i][j] + in[i-1][j] + in[i+1][j] + in[i][j-1] + in[i][j+1]
 *   - 5 FLOPs per grid point
 *   - Bytes read ~ 5 * 8 (ideal cache) or ~ 8 (if L1-resident)
 *   - AI ~ 0.625 (L1-resident) or ~ 0.125 (DRAM)
 *
 * @param hw            hardware spec
 * @param nx            grid x-dimension
 * @param ny            grid y-dimension
 * @param cache_fit     1 if grid fits in L2/L3 cache, 0 if DRAM-bound
 * @return estimated GFLOP/s
 */
double estimate_stencil_2d(const hw_spec_t *hw, int nx, int ny, int cache_fit);

/* ?? Performance/Portability Trade-off ???????????????????????????????????? */

typedef enum {
    TECH_SCALAR      = 0,  /* plain C, compiler auto-vectorization */
    TECH_SSE         = 1,  /* x86 SSE (128-bit, 4x float) */
    TECH_AVX2        = 2,  /* x86 AVX2 (256-bit, 8x float) */
    TECH_AVX512      = 3,  /* x86 AVX-512 (512-bit, 16x float) */
    TECH_NEON        = 4,  /* ARM NEON (128-bit, 4x float) */
    TECH_SVE         = 5   /* ARM SVE (scalable, up to 2048-bit) */
} simd_tech_t;

/**
 * simd_tech_info ? return peak FLOPs/cycle and width for a SIMD technology.
 * @param tech          SIMD technology
 * @param width_bits    output: register width in bits
 * @param flops_per_cycle output: DP FLOPs per cycle per core
 */
void simd_tech_info(simd_tech_t tech, double *width_bits, double *flops_per_cycle);

/**
 * simd_tech_name ? human-readable name.
 */
const char *simd_tech_name(simd_tech_t tech);

#ifdef __cplusplus
}
#endif

#endif /* ROOFLINE_MODEL_H */

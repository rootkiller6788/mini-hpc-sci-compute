#include "roofline_model.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdio.h>

/* ?? Hardware Specification Defaults ?????????????????????????????????????
 *
 * Intel Xeon Gold 6258R (Cascade Lake-SP, Q1 2020):
 *   28 cores, 2.7 GHz base / 4.0 GHz turbo
 *   AVX-512 with 2x FMA units ? 32 DP FLOP/cycle/core
 *   Theoretical peak: 28 x 2.7e9 x 32 = 2419.2 GFLOP/s
 *   DDR4-2933, 6 channels ? 6 x 2933e6 x 8 = 140.8 GB/s
 *
 * Reference: Intel specification update 6258R.
 * ???????????????????????????????????????????????????????????????????????? */

hw_spec_t hw_spec_default(void)
{
    hw_spec_t hw;

    memset(&hw, 0, sizeof(hw));
    hw.peak_gflops        = 2419.2;
    hw.peak_bandwidth_gbs = 140.8;
    hw.l1_bandwidth_gbs   = 4200.0;  /* L1: ~4.2 TB/s aggregate */
    hw.l2_bandwidth_gbs   = 1800.0;  /* L2: ~1.8 TB/s aggregate */
    hw.l3_bandwidth_gbs   = 600.0;   /* L3: ~600 GB/s aggregate */
    hw.simd_width_bits    = 512.0;   /* AVX-512 */
    hw.clock_ghz          = 2.7;

    return hw;
}

hw_spec_t hw_spec_custom(double peak_gflops, double peak_bw_gbs,
                         double clock_ghz, double simd_bits)
{
    hw_spec_t hw;

    memset(&hw, 0, sizeof(hw));
    hw.peak_gflops        = peak_gflops;
    hw.peak_bandwidth_gbs = peak_bw_gbs;
    hw.l1_bandwidth_gbs   = peak_bw_gbs * 30.0;  /* rough heuristic: L1 ~30x DRAM */
    hw.l2_bandwidth_gbs   = peak_bw_gbs * 12.0;
    hw.l3_bandwidth_gbs   = peak_bw_gbs * 4.0;
    hw.simd_width_bits    = simd_bits;
    hw.clock_ghz          = clock_ghz;

    return hw;
}

/* ?? Roofline Analysis ???????????????????????????????????????????????????
 *
 * The Roofline Model (Williams, Waterman, Patterson 2009):
 *
 *   Attainable GFLOP/s = min(Peak_Compute, AI x Peak_Bandwidth)
 *
 * Where:
 *   AI = Arithmetic Intensity = FLOPs / Bytes
 *
 * The "ridge point" is the AI at which a kernel transitions from
 * memory-bound to compute-bound:
 *
 *   AI_ridge = Peak_Compute / Peak_Bandwidth
 *
 * For the default Xeon spec:
 *   AI_ridge = 2419.2 / 140.8 = 17.18 FLOPs/byte
 *
 * A kernel must achieve > 17.18 FLOPs per byte of DRAM traffic to
 * become compute-bound on this hardware.
 *
 * Cache-aware roofline adds additional bandwidth ceilings for each
 * cache level. A kernel that fits in L1 has a much higher effective
 * bandwidth ceiling, reducing AI_ridge.
 * ???????????????????????????????????????????????????????????????????????? */

double roofline_arithmetic_intensity(double total_flops, double total_bytes)
{
    if (total_bytes <= 0.0) return HUGE_VAL;
    return total_flops / total_bytes;
}

double roofline_ridge_point(double peak_gflops, double peak_bandwidth_gbs)
{
    if (peak_bandwidth_gbs <= 0.0) return HUGE_VAL;
    return peak_gflops / peak_bandwidth_gbs;
}

roofline_result_t roofline_analyze(const hw_spec_t *hw,
                                   double total_flops,
                                   double total_bytes,
                                   double simd_lanes_used)
{
    roofline_result_t result;
    double ai, ridge;
    double simd_max_lanes;

    memset(&result, 0, sizeof(result));

    if (!hw) return result;

    ai    = roofline_arithmetic_intensity(total_flops, total_bytes);
    ridge = roofline_ridge_point(hw->peak_gflops, hw->peak_bandwidth_gbs);

    result.arithmetic_intensity = ai;
    result.ridge_point          = ridge;

    /* Compute effective ceilings */
    result.compute_roof_gflops = hw->peak_gflops;
    result.memory_roof_gflops  = ai * hw->peak_bandwidth_gbs;

    /* SIMD efficiency: fraction of peak lanes actually used */
    simd_max_lanes = hw->simd_width_bits / 32.0; /* 32 bits per float (SP) */
    if (simd_max_lanes <= 0.0) simd_max_lanes = 1.0;
    result.simd_efficiency = simd_lanes_used / simd_max_lanes;

    /* Effective compute ceiling with SIMD efficiency */
    result.compute_roof_gflops *= result.simd_efficiency;

    /* Determine bottleneck */
    if (ai >= ridge) {
        result.is_compute_bound     = 1;
        result.achievable_gflops    = result.compute_roof_gflops;
        result.bottleneck           = "compute-bound";
    } else {
        result.is_compute_bound     = 0;
        result.achievable_gflops    = result.memory_roof_gflops;
        result.bottleneck           = "memory-bound";
    }

    /* Cap achievable at compute ceiling */
    if (result.achievable_gflops > result.compute_roof_gflops) {
        result.achievable_gflops = result.compute_roof_gflops;
    }

    return result;
}

const char *roofline_bottleneck_name(const roofline_result_t *result)
{
    if (!result) return "unknown";
    return result->bottleneck;
}

/* ?? Micro-Benchmark Estimators ??????????????????????????????????????????? */

double estimate_stream_triad(const hw_spec_t *hw, int64_t array_size)
{
    double total_flops, total_bytes, ai;
    double peak_bw;
    (void)array_size;

    if (!hw) return 0.0;

    /* STREAM Triad: a[i] = b[i] + q * c[i]
     *   FLOPs: 2 per element (1 mul + 1 add)
     *   Bytes: 3 reads (b, c, q_scalar) + 1 write (a) ? actually q is
     *          in register, so: read b, read c, write a = 3 x 8 = 24 bytes
     *          (plus read a for write-allocate, total ~32 bytes)
     *   Per element: AI = 2 / 32 = 0.0625 FLOPs/byte
     *
     *   If array doesn't fit in cache, bound by DRAM bandwidth.
     *   Achievable GB/s ~ 0.85 * peak_bandwidth (realistic fraction for STREAM). */

    total_flops = 2.0;
    total_bytes = 32.0;  /* conservative: 4 x 8-byte accesses per element */
    ai = total_flops / total_bytes;

    peak_bw = hw->peak_bandwidth_gbs * 0.85; /* realistic STREAM efficiency */

    return ai * peak_bw; /* memory-bound, return achievable GFLOP/s */
}

double estimate_dgemm(const hw_spec_t *hw, int M, int N, int K)
{
    double flops, bytes, ai;
    double ridge;

    if (!hw || M <= 0 || N <= 0 || K <= 0) return 0.0;

    /* DGEMM: C = alpha*A*B + beta*C
     *   FLOPs: 2*M*N*K (multiply-add counted as 2 FLOPs)
     *   Data movement (ideal, with tiling):
     *     Read A: M*K elements, Read B: K*N elements
     *     Read C: M*N, Write C: M*N
     *     Total: 2*M*N + M*K + K*N  x 8 bytes (double precision)
     *
     *   Arithmetic Intensity for square NxN matrices:
     *     FLOPs = 2*N^3
     *     Bytes = 4*N^2 (for large N, lower-order terms dominate)
     *     AI = (2*N^3) / (4*8*N^2) = N / 16
     *   For N=1000: AI = 62.5 ? heavily compute-bound */

    flops = 2.0 * (double)M * (double)N * (double)K;
    bytes = (2.0 * M * N + (double)M * K + (double)K * N) * sizeof(double);

    ai = roofline_arithmetic_intensity(flops, bytes);
    ridge = roofline_ridge_point(hw->peak_gflops, hw->peak_bandwidth_gbs);

    if (ai >= ridge) {
        /* compute-bound: can achieve ~85% of peak (MKL-level efficiency) */
        return hw->peak_gflops * 0.85;
    } else {
        /* memory-bound */
        return ai * hw->peak_bandwidth_gbs;
    }
}

double estimate_spmv(const hw_spec_t *hw, int64_t nnz, int N)
{
    double flops, bytes, ai;

    if (!hw || nnz <= 0 || N <= 0) return 0.0;

    /* Sparse Matrix-Vector Multiply: y = A * x
     *   FLOPs: 2 * nnz (1 mul + 1 add per nonzero)
     *   Bytes (CSR format):
     *     Read val[nnz] + col_idx[nnz] + row_ptr[N+1] + x[N] + read/write y[N]
     *     = nnz*(8+4) + (N+1)*4 + N*8 + N*8  ? 12*nnz + 20*N
     *   For large nnz >> N: AI ? 2*nnz / (12*nnz) = 0.167 FLOPs/byte
     *
     *   SPMV is strongly memory-bound. */

    flops = 2.0 * (double)nnz;
    bytes = 12.0 * (double)nnz + 20.0 * (double)N;

    ai = flops / bytes;

    /* SPMV achieves only ~15-30% of peak bandwidth due to irregular access */
    return ai * hw->peak_bandwidth_gbs * 0.25;
}

double estimate_stencil_2d(const hw_spec_t *hw, int nx, int ny, int cache_fit)
{
    double flops, bytes, ai;
    double effective_bw;
    int total_points;

    if (!hw || nx <= 0 || ny <= 0) return 0.0;

    total_points = nx * ny;

    /* 5-point stencil: out[i][j] = center + N + S + E + W
     *   FLOPs per point: 4 additions = 4 FLOPs
     *   Bytes per point (ideal, when in L1):
     *     Read: center + N + S + E + W = 5 reads
     *     Write: out = 1 write
     *     Total: 6 x 8 = 48 bytes (but cache reduces traffic)
     *
     *   If cache_fit: L1/L2 bandwidth is much higher ? compute bound
     *   If not cache_fit: DRAM bandwidth limited */

    flops = 4.0 * (double)total_points;
    bytes = 48.0 * (double)total_points;

    ai = flops / bytes;

    if (cache_fit) {
        effective_bw = hw->l2_bandwidth_gbs;
    } else {
        effective_bw = hw->peak_bandwidth_gbs;
    }

    return ai * effective_bw;
}

/* ?? SIMD Technology Info ?????????????????????????????????????????????????
 *
 * Peak DP FLOP/cycle per core for common SIMD ISAs:
 *
 *   Scalar (x87/SSE scalar):   1 mul + 1 add = 2 FLOP/cycle (if pipelined)
 *   SSE (128-bit):  2 DP x 2 FMA = 4 FLOP/cycle
 *   AVX (256-bit):  4 DP x 2 FMA = 8 FLOP/cycle (Sandy Bridge)
 *   AVX2 (256-bit): 4 DP x 2 FMA = 8 FLOP/cycle (Haswell+, with FMA3)
 *   AVX-512:        8 DP x 2 FMA = 16 FLOP/cycle (Skylake-X, one FMA unit)
 *                   16 DP x 2 FMA = 32 FLOP/cycle (Knights Landing, two units)
 *   NEON (128-bit): 2 DP x 2 FMA = 4 FLOP/cycle (ARMv8-A)
 *   SVE (256-bit):  4 DP x 2 FMA = 8 FLOP/cycle (Fujitsu A64FX)
 *
 * Note: Actual FLOP/cycle depends on number of FMA units. The numbers
 * above assume one FMA unit that can issue 2 ops/cycle (mul+add fused).
 * ???????????????????????????????????????????????????????????????????????? */

void simd_tech_info(simd_tech_t tech, double *width_bits, double *flops_per_cycle)
{
    if (!width_bits || !flops_per_cycle) return;

    switch (tech) {
    case TECH_SCALAR:
        *width_bits      = 64.0;
        *flops_per_cycle = 2.0;  /* 1 mul + 1 add in FPU pipeline */
        break;
    case TECH_SSE:
        *width_bits      = 128.0;
        *flops_per_cycle = 4.0;  /* 2 DP packed x 2 ops (mul+add) */
        break;
    case TECH_AVX2:
        *width_bits      = 256.0;
        *flops_per_cycle = 16.0; /* 4 DP packed x 2 ops x 2 FMA units (Haswell+) */
        break;
    case TECH_AVX512:
        *width_bits      = 512.0;
        *flops_per_cycle = 32.0; /* 8 DP packed x 2 ops x 2 FMA units */
        break;
    case TECH_NEON:
        *width_bits      = 128.0;
        *flops_per_cycle = 4.0;
        break;
    case TECH_SVE:
        *width_bits      = 512.0;  /* SVE can be 128-2048; 512 is common */
        *flops_per_cycle = 32.0;
        break;
    default:
        *width_bits      = 0.0;
        *flops_per_cycle = 0.0;
        break;
    }
}

const char *simd_tech_name(simd_tech_t tech)
{
    switch (tech) {
    case TECH_SCALAR: return "Scalar (x87/compiler auto-vec)";
    case TECH_SSE:    return "SSE (128-bit, x86)";
    case TECH_AVX2:   return "AVX2 (256-bit, x86)";
    case TECH_AVX512: return "AVX-512 (512-bit, x86)";
    case TECH_NEON:   return "ARM NEON (128-bit)";
    case TECH_SVE:    return "ARM SVE (scalable vector)";
    default:          return "Unknown SIMD ISA";
    }
}

# mini-performance-eng — 性能工程 (C 语言实现)

A portable C99 library for high-performance computing: roofline analysis, cache optimization, SIMD vectorization, loop transformations, and memory prefetching.

## Features

- **Roofline Model**: Classify compute-bound vs memory-bound kernels, multi-level cache roofline, arch-specific ceilings (A100, H100, Skylake, Zen4)
- **Cache Blocking**: Tiling/blocking, loop ordering, cache-oblivious recursive blocking, Morton/Z-order layout, software/hardware prefetch, streaming stores, NUMA-aware allocation
- **Vectorization**: SIMD intrinsics (AVX-512, AVX2, NEON), auto-vectorization helpers, gather/scatter, strip mining, alignment utilities, FMA
- **Loop Transform**: Unrolling, fusion/distribution, interchange, invariant code motion, strength reduction, peeling, unswitching, tiling
- **Memory Prefetch**: Software prefetch injection, distance calibration, stream/scatter/tiled prefetch, pointer chasing analysis, software pipelining

## Build

```
make
```

## API Overview

| Module | Header | Key Functions |
|--------|--------|---------------|
| Roofline | `roofline_model.h` | `roofline_init`, `roofline_classify`, `roofline_attainable_gflops` |
| Cache | `cache_blocking.h` | `gemm_blocked_auto`, `gemm_loop_order`, `matmul_cache_oblivious` |
| Vector | `vectorization_opt.h` | `vec_daxpy_auto`, `vec_dot_auto`, `vec_scale_auto` |
| Loop | `loop_transform.h` | `loop_unroll_daxpy`, `loop_fusion_demo`, `loop_interchange_matmul` |
| Prefetch | `memory_prefetch.h` | `prefetch_stream_read`, `prefetch_calibrate`, `prefetch_loop_tiled` |

## Demos

- `demo_roofline`: Full roofline analysis with classification and optimization strategy
- `demo_optimization`: End-to-end optimization pipeline combining all modules

## License

MIT

# Roofline Model 文档

## 概述

Roofline 模型是一种直观的性能分析工具，用于识别计算内核的瓶颈类型，并指导优化方向。

## 核心概念

### 算术强度 (Arithmetic Intensity, AI)

```
AI = FLOPs / Bytes
```

单位：FLOP/byte。表示每个字节数据传输平均可执行多少次浮点运算。

### 带宽上限 (Bandwidth Ceiling)

```
Attainable GFLOPS = Peak Memory BW (GB/s) * AI (FLOP/byte)
```

斜线段的性能上限，由内存带宽限制。

### 计算上限 (Compute Ceiling)

由处理器峰值浮点性能 (Peak GFLOPS) 决定的水平线。无论 AI 多高，无法超越此上限。

### 脊点 (Ridge Point)

```
Ridge Point (AI) = Peak GFLOPS / Peak Memory BW (GB/s)
```

带宽上限与计算上限的交点。脊点左侧是 memory-bound，右侧是 compute-bound。

## 使用示例

```c
#include "roofline_model.h"

roofline_model_t model;
roofline_init(&model, ROOFLINE_ARCH_GPU_A100);

// 添加缓存层级 roofline
roofline_add_cache_level(&model, 19000.0, "L1");
roofline_add_cache_level(&model, 4000.0,  "L2");

// 分析内核
roofline_kernel_t kernel;
roofline_analyze_kernel(&kernel, &model,
    1.5,    // AI = 1.5 FLOP/byte
    1200.0  // 实际达到的 GFLOPS
);

roofline_print_kernel(&kernel);
// 输出分类 (memory-bound / compute-bound) 及优化策略
```

## 典型架构参数

| 架构 | Peak GFLOPS | Peak BW (GB/s) | Ridge Point (AI) |
|------|-------------|----------------|-------------------|
| A100 | ~19,500 | 1555 (HBM2e) | ~12.5 |
| H100 | ~34,000 | 2039 (HBM3) | ~16.7 |
| Zen4 | ~1,500 | 70 (DDR5) | ~21.4 |
| Skylake | ~1,000 | 80 (DDR4) | ~12.5 |

## 优化策略

### Memory-Bound 内核 (AI < Ridge Point)

- 提升数据局部性 (blocking/tiling)
- 循环融合减少内存访问
- 使用非临时存储 (streaming stores)
- 压缩数据结构
- 软件预取

### Compute-Bound 内核 (AI > Ridge Point)

- 向量化 (SIMD/AVX-512)
- 循环展开增加 ILP
- FMA 指令融合
- 减少指令开销
- 使用多累加器

## 参考

- Williams, Waterman, Patterson. "Roofline: An Insightful Visual Performance Model for Multicore Architectures." CACM, 2009.

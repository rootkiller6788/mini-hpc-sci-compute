# 性能工程优化指南

## 优化流程

```
[Baseline] -> [Roofline Classify] -> [Profile Hotspots] -> [Apply Transforms] -> [Verify] -> [Iterate]
```

## 1. Cache 优化

### 分块 (Blocking/Tiling)

将数据分割为适合缓存的块，利用时间局部性。

```
[ L1 Tile: 32x32 ]  ->  最佳重用距离
[ L2 Tile: 128x128 ] ->  更大块, 更高BW
[ L3 Tile: 512x512 ] ->  最大块, 全局访问
```

块大小公式：

```
tile_size = sqrt(cache_size * fill_fraction / (num_arrays * elem_size))
```

### 循环顺序

矩阵乘 inner loop:
- **ijk**: C 非连续写，最差
- **ikj**: B 行连续读，C 部分重用，好
- **jik**: C 元素完全重用，可用寄存器，最佳之一

### 缓存无关算法

递归分块，Z-order/Morton 布局，对任意缓存层级自适应。

### 软件预取

```c
__builtin_prefetch(addr, 0, 3);  // 读, 高局部性
__builtin_prefetch(addr, 1, 0);  // 写, 非临时
```

### 流式存储

非临时存储绕过缓存，避免污染缓存：

```c
_mm_stream_pd(dst, val);  // x86
```

### NUMA 感知

- **first-touch**: 首次触碰时分配页面到当前 NUMA 节点
- **interleave**: 轮询分配页面到所有节点

## 2. 向量化优化

### SIMD ISA 层次

```
SSE2 (128-bit) -> AVX (256-bit) -> AVX2 (256+FMA) -> AVX-512 (512-bit)
ARM: NEON (128-bit) -> SVE (variable)
```

### 向量化障碍

| 障碍 | 解决方案 |
|------|---------|
| 函数调用 | 内联或使用 `__attribute__((always_inline))` |
| 指针别名 | `restrict` 关键字 |
| 间接寻址 | gather/scatter 指令 |
| 循环依赖 | 重写算法消除依赖 |
| 类型转换 | 统一数据类型 |

### 数据对齐

```c
double *data __attribute__((aligned(64)));
// 对齐访问使用 load/store 而非 loadu/storeu
```

### Strip Mining

```c
// 向量部分
for (i = 0; i < n - n%VL; i += VL)
    // SIMD 操作

// 标量余数部分
for (; i < n; i++)
    // 标量操作
```

## 3. 循环变换

### 循环展开

```c
// 展开 4 倍 + 多累加器
for (i = 0; i < n - n%4; i += 4) {
    acc0 += x[i+0] * y[i+0];
    acc1 += x[i+1] * y[i+1];
    acc2 += x[i+2] * y[i+2];
    acc3 += x[i+3] * y[i+3];
}
```

### 循环融合

```c
// 融合前: 两个独立循环
for (i) c[i] = a[i] + b[i];
for (i) d[i] = a[i] - b[i];

// 融合后: 一次遍历
for (i) { c[i] = a[i] + b[i]; d[i] = a[i] - b[i]; }
```

优势：减少内存带宽，提高 AI

### 循环分布

将大循环拆分为独立循环，利于并行化。

### 循环交换

```c
// 交换前: stride != 1 内层
for (i) for (j) A[j][i] = B[i][j];

// 交换后: stride-1 内层
for (j) for (i) A[j][i] = B[i][j];
```

### 循环不变代码外提

```c
// 优化前
for (i) x[i] = sin(alpha) * y[i] + cos(beta);

// 优化后
double s = sin(alpha), c2 = cos(beta);
for (i) x[i] = s * y[i] + c2;
```

### 强度削弱

将高价运算替换为低价运算：
- `i*4` -> `i << 2`
- 循环中递增乘法 -> 累加

### 循环剥离

移除首/尾迭代以处理对齐或边界条件。

### 循环不变量外提 (Unswitching)

```c
if (flag) for (i) y[i] = x[i]*2;
else      for (i) y[i] = x[i]*3;
```

## 4. 预取优化

### 预取距离

```
distance = memory_latency_ns / bytes_per_cycle / cache_line_size
```

- 太早: 数据在使用前被逐出
- 太晚: 数据到达时 CPU 已在等待

### 预取模式

| 模式 | 场景 | 示例 |
|------|------|------|
| 步长预取 | 顺序访问 | `prefetch_stream_read` |
| 2D 预取 | 矩阵行遍历 | `prefetch_2d_forward` |
| 瓦片预取 | 分块矩阵乘 | `prefetch_loop_tiled` |
| Gather 预取 | 间接索引 | `prefetch_gather` |

### 硬件预取器训练

硬件预取器检测步长模式，需要足够的连续迭代来训练。

## 5. Roofline 驱动优化

1. **测量基线**: 测量当前内核的 AI 和 GFLOPS
2. **定位瓶颈**: 在 Roofline 图上标出位置
3. **Memory-bound 路径**: 提升 AI -> 融合、分块、压缩
4. **Compute-bound 路径**: 提升 GFLOPS -> SIMD、展开、ILP
5. **验证**: 重新测量，确保正确性
6. **迭代**: 重复直到满意

## 常见性能模式

| Kernel | AI 范围 | 典型瓶颈 | 优化方向 |
|--------|---------|---------|---------|
| DAXPY (y=ax+y) | <0.2 | Memory | 流式存储 |
| Dot Product | ~0.25 | Memory | 展开+多累加器 |
| Stencil (7-pt) | ~0.5-2 | Memory | 分块+预取 |
| SpMV | <0.25 | Memory (irregular) | 格式优化 |
| GEMM | >4 | Compute | SIMD+分块 |
| FFT | ~5-10 | Compute/Memory | 分治+SIMD |
| Convolution | 0.5-2 | Memory | im2col+GEMM |

# mini-cuda-hpc — CUDA高性能计算 (C 语言实现)

## Overview

mini-cuda-hpc 是一个纯 C99 实现的 CUDA 高性能计算库，涵盖从底层 GPU 执行模型到多 GPU 互联的核心概念。分为五大模块：

| 模块 | 头文件 | 源码 | 功能 |
|------|--------|------|------|
| 内核执行 | `cuda_kernel_exec.h` | `cuda_kernel_exec.c` | kernel launch、线程索引、warp 模型、occupancy |
| 内存模型 | `cuda_mem_model.h` | `cuda_mem_model.c` | 全局/共享/常量/纹理内存、统一内存、零拷贝 |
| 流与事件 | `cuda_stream_event.h` | `cuda_stream_event.c` | stream 并发、event 计时、拷贝计算重叠 |
| 协作组 | `cuda_coop_group.h` | `cuda_coop_group.c` | cooperative groups、warp 级操作、WMMA |
| 多 GPU | `nvlink_mpi.h` | `nvlink_mpi.c` | GPU-aware MPI、NVLink、GPUDirect、MIG |

## 构建

```bash
make all        # 构建库和所有示例/演示
make lib        # 仅构建静态库 libminicuda.a
make examples   # 构建示例程序
make demos      # 构建演示程序
make clean      # 清理
```

需要 CUDA Toolkit 11.0+ 和 Compute Capability 6.0+ (Pascal) 的 GPU。

## 文件结构

```
mini-cuda-hpc/
├── README.md
├── Makefile
├── cuda_kernel_exec.h      / .c
├── cuda_mem_model.h        / .c
├── cuda_stream_event.h     / .c
├── cuda_coop_group.h       / .c
├── nvlink_mpi.h            / .c
├── example_vec_add.c
├── example_mat_mul.c
├── example_stream_overlap.c
├── demo_nbody.c
├── demo_reduction.c
├── doc_api_reference.md
└── doc_optimization_guide.md
```

## 许可

MIT License

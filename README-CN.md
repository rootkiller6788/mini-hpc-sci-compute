# Mini HPC Sci Compute（迷你高性能科学与数值计算）

**从零开始、零依赖的 C 语言实现**，涵盖高性能计算、科学计算、并行编程和数值方法。每个模块覆盖从 MPI/OpenMP 并行编程到 GPU 计算、线性代数库和物理仿真 — 将 HPC 理论桥接到可运行的 C 代码。

## 模块总览

| 模块 | 主题 | 参考标准 |
|--------|--------|----------------|
| [mini-mpi-lab](mini-mpi-lab/) | MPI：点对点通信（Send/Recv）、集合通信（Bcast/Reduce/Allreduce/Scatter）、通信子、拓扑 | MPI 4.0 Standard |
| [mini-openmp-lab](mini-openmp-lab/) | OpenMP：Parallel For、Sections、Reduction、Critical/Atomic、Task、调度策略、线程亲和性 | OpenMP 5.2 Spec |
| [mini-cuda-hpc](mini-cuda-hpc/) | CUDA Kernel、Grid/Block/Thread、共享内存、Cooperative Groups、流/事件、NVLink、GPU 感知 MPI | CUDA C++ Programming Guide |
| [mini-parallel-compute](mini-parallel-compute/) | 数据并行 vs 任务并行、循环并行化、Fork-Join 模型、Work-Stealing 调度器、Amdahl/Gustafson 定律 | MIT 6.172, Cilk |
| [mini-linear-algebra-lib](mini-linear-algebra-lib/) | BLAS（GEMM、GEMV）、LAPACK（LU/QR/SVD）、稀疏矩阵（CSR/SpMV）、迭代求解器（CG、GMRES）、特征值 | Reference BLAS, LAPACK |
| [mini-numerical-compute](mini-numerical-compute/) | ODE（RK4、Verlet）、PDE（FDM：Jacobi/Gauss-Seidel/SOR）、FFT、蒙特卡洛方法、求根、最优化 | Numerical Recipes, MIT 18.330 |
| [mini-dist-training-infra](mini-dist-training-infra/) | 数据并行（DDP）、模型/流水线并行、FSDP/ZeRO、梯度压缩、All-Reduce 优化 | Megatron-LM, DeepSpeed ZeRO |
| [mini-supercomputing](mini-supercomputing/) | Top500 指标（Linpack）、HPC 集群架构（登录/计算/存储节点）、Slurm 作业调度器、InfiniBand 网络 | Top500, Slurm Docs |
| [mini-performance-eng](mini-performance-eng/) | Roofline 模型、FLOPs/Byte 分析、Cache Blocking/Tiling、循环优化、向量化、预取 | Williams "Roofline", Agner Fog |
| [mini-physics-simulation](mini-physics-simulation/) | N 体问题（Barnes-Hut、PM）、CFD 计算流体力学（Lattice Boltzmann）、分子动力学（Lennard-Jones、恒温器）、SPH 光滑粒子流体动力学 | Frenkel "Understanding MD" |
| [mini-scientific-workflow](mini-scientific-workflow/) | DAG 工作流（类 Dask）、容器（Singularity）、HPC I/O（HDF5 仿真）、检查点、来源追踪 | Dask, Singularity, HDF5 |

## 设计理念

- **零外部依赖** — 纯 C（C99/C11），仅使用 `libc` 和 `libm`
- **模块自包含** — 每个目录自带 `Makefile`、`include/`、`src/`、`examples/`、`demos/`、`tests/`
- **用户态 HPC 仿真** — 对 MPI 通信、GPU Kernel 和物理仿真的教学级建模
- **理论到代码的映射** — 每个模块包含 `docs/` 目录，内有论文/标准对齐说明
- **实用演示程序** — MPI 集合通信仿真器、CUDA Kernel 仿真器、GEMM 优化器、N 体仿真器等

## 构建方式

每个模块相互独立。进入模块目录后运行：

```bash
cd mini-mpi-lab
make all    # 构建全部
make test   # 运行测试
```

需要 **GCC** 和 **GNU Make**。

## 项目结构

```
mini-hpc-sci-compute/
├── mini-mpi-lab/                # MPI 并行编程
├── mini-openmp-lab/             # OpenMP 共享内存编程
├── mini-cuda-hpc/               # CUDA GPU 计算
├── mini-parallel-compute/       # 并行计算基础
├── mini-linear-algebra-lib/     # 线性代数库
├── mini-numerical-compute/      # 数值计算
├── mini-dist-training-infra/    # 分布式训练基础设施
├── mini-supercomputing/         # 超级计算
├── mini-performance-eng/        # 性能工程
├── mini-physics-simulation/     # 物理仿真
└── mini-scientific-workflow/    # 科学工作流
```

## 许可证

MIT

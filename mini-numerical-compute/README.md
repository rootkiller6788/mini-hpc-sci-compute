# mini-numerical-compute — 数值计算 (C 语言实现)

C99 数值计算库，涵盖常微分方程 / 偏微分方程 / 快速傅里叶变换 / 蒙特卡罗方法 / 最优化与求根。

## 目录

```
mini-numerical-compute/
├── README.md
├── Makefile
├── ode_solver.h / .c       # ODE 求解器
├── pde_solver.h / .c       # PDE 求解器 (有限差分)
├── fft_core.h  / .c       # FFT / 谱方法
├── monte_carlo_mc.h / .c   # 蒙特卡罗 & MCMC
├── opt_root.h   / .c       # 最优化 & 求根
├── example_ode.c            # ODE 示例
├── example_fft.c            # FFT 示例
├── example_monte_carlo.c    # 蒙特卡罗示例
├── demo_pde_poisson.c       # PDE Poisson 演示
├── demo_opt.c               # 优化演示
├── doc_ode_pde.txt          # ODE/PDE 文档
└── doc_fft_mc_opt.txt       # FFT/MC/Opt 文档
```

## 构建

```sh
make          # 编译所有示例与演示
make run      # 构建并运行所有示例
make clean
```

## 依赖

- C99 编译器 (gcc / clang / MSVC)
- `<math.h>`, `<stdlib.h>`, `<stdio.h>`, `<string.h>`

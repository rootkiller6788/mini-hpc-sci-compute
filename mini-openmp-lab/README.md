# mini-openmp-lab — OpenMP实验室 (C 语言实现)

OpenMP 并行编程教学实验库，涵盖五大核心模块。

## 模块

| 头文件               | 模块       | 内容                                           |
|----------------------|------------|------------------------------------------------|
| `parallel_for.h`      | 并行区/工作共享 | fork-join, omp for, schedule, nested, data scope |
| `reduction_critical.h`| 归约/同步   | reduction, critical, atomic, barrier            |
| `omp_task.h`          | 任务并行   | task, taskwait, taskgroup, depend, taskloop      |
| `thread_affinity.h`   | 线程亲和性 | OMP_PLACES, OMP_PROC_BIND, NUMA                 |
| `simd_vector.h`       | 向量化     | omp simd, declare simd, safelen, gather/scatter  |

## 构建

```bash
make          # 构建全部目标
make examples # 仅构建示例
make demos    # 仅构建演示
make clean
```

需要支持 OpenMP 4.0+ 的编译器 (GCC 6+, Clang 3.8+, ICC 17+, MSVC 2019+)。

## 文件清单

- `include/` — 5 个头文件 (API 声明 + 内联教学函数)
- `src/`     — 5 个源文件 (核心实现, 130+ 行)
- `examples/` — 3 个示例程序 (独立可运行)
- `demos/`    — 2 个综合演示 (250+ 行)
- `docs/`     — 设计文档 + API 参考

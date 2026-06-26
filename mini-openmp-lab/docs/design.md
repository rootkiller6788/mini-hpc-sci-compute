# mini-openmp-lab 设计文档

## 总体架构

```
mini-openmp-lab/
├── include/           # 5 个头文件 (API 声明 + 内联函数)
├── src/               # 5 个源文件 (核心实现)
├── examples/          # 3 个独立示例
├── demos/             # 2 个综合演示
├── docs/              # 文档
├── Makefile           # 构建系统
└── README.md          # 项目说明
```

## 模块设计

### 1. parallel_for (并行区与工作共享)

**职责**: 演示 OpenMP 最基础的并行模型——fork-join 模式。

**核心概念**:
- `#pragma omp parallel` — 创建并行区，主线程 fork 出子线程
- `#pragma omp for` — 将 for 循环的迭代分配到各线程 (工作共享)
- `schedule(static|dynamic|guided|auto[, chunk])` — 调度策略
- `if(condition)` — 条件并行
- 数据作用域: `shared`, `private`, `firstprivate`, `lastprivate`
- `reduction(op:vars)` — 内建归约操作
- `omp_set_nested()` / `OMP_NESTED` — 嵌套并行

**调度策略对比**:
- static: 编译时将迭代块均匀分配给线程 (开销最小)
- dynamic: 运行时按需分配给空闲线程 (负载均衡好)
- guided: 初始块大, 逐渐减小 (兼顾两者)
- auto: 委托运行时/编译器选择

### 2. reduction_critical (归约与同步)

**职责**: 演示数据竞争防护和线程间同步。

**核心概念**:
- `reduction(operator:list)` — 支持 + * - & | ^ && || max min
- `critical` — 互斥区, 全局或具名锁
- `atomic` — 轻量级原子操作 (inc, read, write, capture, update)
- `master` — 仅主线程执行 (无隐式 barrier)
- `single` — 任一线程执行一次 (有隐式 barrier)
- `barrier` — 显式同步点
- `nowait` — 跳过工作共享末尾的隐式 barrier

**性能层次** (快 → 慢):
1. `reduction` (编译器优化, 树形归约)
2. `atomic` (硬件原子指令, 无锁)
3. `critical` (互斥锁, 有竞争)
4. 显式 `lock` (最灵活但最慢)

### 3. omp_task (任务并行)

**职责**: 演示不规则并行模式 (递归、while 循环等)。

**核心概念**:
- `task` — 创建任务, 由线程池异步执行
- `taskwait` — 等待当前任务的所有直接子任务
- `taskgroup` — 结构化等待区域内的所有后代任务
- `depend(in|out|inout:list)` — 任务依赖关系 (数据流)
- `taskloop` — 将循环迭代分割为任务
- `taskyield` — 挂起当前任务, 允许执行其他任务
- `untied` — 任务可在线程间迁移

**依赖类型**:
- `in` — 读取: 后续 write 等待
- `out` — 写入: 后续 read/write 等待
- `inout` — 读写: 等同于 in + out

### 4. thread_affinity (线程亲和性)

**职责**: 演示线程与硬件拓扑的绑定。

**核心概念**:
- `OMP_PLACES` — 定义 "位置" (cores, sockets, threads, NUMA nodes)
- `OMP_PROC_BIND` — 绑定策略 (spread, close, master, false, true)
- `omp_get_place_num()` — 获取当前线程的位置编号
- `omp_get_num_places()` — 获取位置总数
- First-touch 策略 — NUMA 系统中数据分配到首次访问的线程所在 NUMA 节点
- `OMP_DISPLAY_ENV` — 打印 OpenMP 运行时配置 (TRUE/FALSE/VERBOSE)
- `OMP_WAIT_POLICY` — active (忙等, 低延迟) / passive (让出 CPU, 低功耗)

### 5. simd_vector (向量化)

**职责**: 演示显式 SIMD 向量化指令。

**核心概念**:
- `#pragma omp simd` — 强制编译器对循环进行 SIMD 向量化
- `reduction` — SIMD 循环中的归约
- `aligned(ptr:n)` — 告知编译器指针对齐
- `safelen(n)` — 最大向量长度 (解决循环携带依赖)
- `declare simd` — 标记函数为 SIMD 可用版本
- `simdlen(n)` — 指定 SIMD 宽度
- `inbranch` / `notinbranch` — 是否在条件分支内调用
- Gather/Scatter — 非连续内存访问的向量化

**与自动向量化的关系**:
- 自动向量化: 编译器自动检测可向量化循环 (-O2/-O3 默认)
- `omp simd`: 显式告知编译器强制向量化 (忽略成本模型)
- `omp parallel for simd`: 结合线程级+指令级并行

## 编译要求

| 编译器  | 最低版本 | 标志              |
|---------|----------|-------------------|
| GCC     | 4.9      | `-fopenmp`        |
| Clang   | 3.8      | `-fopenmp`        |
| ICC     | 15.0     | `-qopenmp`        |
| MSVC    | 2019     | `/openmp`         |

OpenMP 4.0 特性 (task depend, taskgroup, simd, proc_bind) 需要较新编译器。
OpenMP 4.5 特性 (taskloop, taskloop simd) 需要 GCC 6+ / Clang 3.9+。

## 测试方法

```bash
# 控制线程数
export OMP_NUM_THREADS=4

# 设置亲和性 (Linux)
export OMP_PLACES=cores
export OMP_PROC_BIND=spread

# 显示环境
export OMP_DISPLAY_ENV=VERBOSE

# 运行
build/example1_parallel_for_ex
build/example2_reduction_ex
build/example3_tasks_ex
build/demo1_comprehensive_demo
build/demo2_advanced_demo
```

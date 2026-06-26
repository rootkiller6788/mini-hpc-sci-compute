# mini-openmp-lab API 参考

## parallel_for.h

| 函数                      | 说明                                              |
|---------------------------|---------------------------------------------------|
| `pf_demo_parallel_region` | fork-join 并行区, 每个线程打印 ID                   |
| `pf_demo_for_static`      | static 调度, 迭代块均匀预分配                       |
| `pf_demo_for_dynamic`     | dynamic 调度, 线程按需获取 chunk                    |
| `pf_demo_for_guided`      | guided 调度, 块大小递减                            |
| `pf_demo_for_auto`        | auto 调度, 委托运行时                              |
| `pf_demo_nested`          | 嵌套并行, 外层和内层分别为 outer/inner 线程        |
| `pf_demo_conditional`     | if(n > 256) 条件并行                               |
| `pf_demo_data_scope`      | shared / private / firstprivate / lastprivate 示例 |
| `pf_demo_reduction_loop`  | reduction(+:sum) + reduction(max:max_val)          |

## reduction_critical.h

| 函数                      | 说明                                              |
|---------------------------|---------------------------------------------------|
| `rc_demo_reduction_ops`   | 四合一 reduction: + * max min                     |
| `rc_demo_reduction_logical` | && 和 \|\| 逻辑归约                              |
| `rc_demo_custom_reduction` | 使用 critical 手动归约                            |
| `rc_demo_critical`        | `#pragma omp critical` 一次一线程                 |
| `rc_demo_atomic_inc`      | `#pragma omp atomic` 原子自增                     |
| `rc_demo_atomic_cas`      | atomic read + capture 实现 CAS                   |
| `rc_demo_master_single`   | master: 仅主线; single: 任一线程一次              |
| `rc_demo_barrier`         | 3 阶段 barrier 同步示例                           |
| `rc_demo_nowait`          | nowait 跳过隐式 barrier, 两个 for 交错执行        |

## omp_task.h

| 函数                 | 说明                                               |
|----------------------|----------------------------------------------------|
| `tk_demo_task_basic` | 创建 n 个 task, single 包装, 随机线程执行          |
| `tk_demo_taskwait`   | taskwait 分隔两阶段 tasks                          |
| `tk_demo_taskgroup`  | taskgroup 结构化等待后代                           |
| `tk_demo_depend_inout` | 依赖链: out → in → inout → in (生产者-消费者)     |
| `tk_demo_taskloop`   | taskloop 循环切片为任务, grainsize 控制粒度         |
| `tk_demo_taskyield`  | taskyield 挂起任务, 观察跨线程调度                  |
| `tk_demo_untied`     | untied 任务可能迁移, 观察 t1 vs t2 线程 ID 变化     |

## thread_affinity.h

| 函数                      | 说明                                              |
|---------------------------|---------------------------------------------------|
| `ta_demo_places`          | 读取 OMP_PLACES, 打印每个线程的 place_num         |
| `ta_demo_proc_bind`       | spread / close / master 三种绑定策略对比          |
| `ta_demo_thread_pinning`  | 检查线程亲和性 (num_procs, num_places)            |
| `ta_demo_numa_first_touch` | NUMA first-touch 分配策略示例                     |
| `ta_demo_display_env`     | 打印所有 OMP_* 环境变量                           |
| `ta_demo_sched_policy`    | 线程调度策略 (OMP_WAIT_POLICY: active/passive)    |
| `ta_demo_nested_affinity` | 嵌套并行中每层线程的 place_num 追踪               |

## simd_vector.h

| 函数                     | 说明                                                  |
|--------------------------|-------------------------------------------------------|
| `sv_demo_simd_basic`     | `#pragma omp simd` 基本向量化加乘                       |
| `sv_demo_simd_reduction` | SIMD 循环 + `reduction(+:sum)`                         |
| `sv_demo_simd_aligned`   | 64 字节对齐 + `aligned(a,b,c:64)`                     |
| `sv_demo_simd_safelen`   | `safelen(8)` 控制最大向量长度                          |
| `sv_simd_func`           | `#pragma omp declare simd` 可向量化函数                 |
| `sv_demo_gather_scatter` | 间接索引 (gather): dst[i] = src[idx[i]]               |
| `sv_demo_divergence`     | SIMD 循环内的分支 (if) 处理                            |
| `sv_demo_auto_vectorize` | omp simd vs 编译器自动向量化性能对比                    |

## 常用 OpenMP 运行时函数

| 函数                     | 说明                                |
|--------------------------|-------------------------------------|
| `omp_get_thread_num()`   | 当前线程 ID (0..n-1)               |
| `omp_get_num_threads()`  | 当前并行区线程总数                  |
| `omp_get_max_threads()`  | 最大可用线程数                      |
| `omp_get_num_procs()`    | 系统处理器数量                      |
| `omp_set_num_threads(n)` | 设置下一并行区线程数                |
| `omp_get_wtime()`        | 墙上时钟时间 (秒), 用于性能计时     |
| `omp_get_wtick()`        | 计时器精度                          |
| `omp_in_parallel()`      | 是否在并行区内                      |
| `omp_get_nested()`       | 是否启用嵌套并行                    |
| `omp_set_nested(n)`      | 启用/禁用嵌套并行                   |
| `omp_get_place_num()`    | 当前线程的位置编号                  |
| `omp_get_num_places()`   | 位置总数                            |
| `omp_get_active_level()` | 当前嵌套层级                        |
| `omp_get_thread_limit()` | 线程数上限                          |
| `omp_get_dynamic()`      | 动态调整线程数是否启用              |

## 环境变量

| 变量                  | 说明                                         | 示例                    |
|-----------------------|----------------------------------------------|-------------------------|
| `OMP_NUM_THREADS`     | 线程数                                       | `export OMP_NUM_THREADS=8` |
| `OMP_PLACES`          | 位置定义 (threads/cores/sockets)             | `export OMP_PLACES=cores`  |
| `OMP_PROC_BIND`       | 绑定策略 (spread/close/master)              | `export OMP_PROC_BIND=spread` |
| `OMP_DYNAMIC`         | 动态调整线程数 (TRUE/FALSE)                  | `export OMP_DYNAMIC=FALSE`  |
| `OMP_NESTED`          | 嵌套并行 (TRUE/FALSE)                       | `export OMP_NESTED=TRUE`    |
| `OMP_SCHEDULE`        | 默认调度 (static/dynamic/guided[,chunk])    | `export OMP_SCHEDULE=guided` |
| `OMP_MAX_ACTIVE_LEVELS` | 最大嵌套层级                              | `export OMP_MAX_ACTIVE_LEVELS=2` |
| `OMP_WAIT_POLICY`     | 等待策略 (ACTIVE/PASSIVE)                   | `export OMP_WAIT_POLICY=ACTIVE` |
| `OMP_DISPLAY_ENV`     | 打印运行时配置 (TRUE/FALSE/VERBOSE)          | `export OMP_DISPLAY_ENV=VERBOSE` |
| `OMP_STACKSIZE`       | 线程栈大小                                    | `export OMP_STACKSIZE=16M`  |

# DDP: Distributed Data Parallel -- 详细使用说明

## 目录

1. [概述](#概述)
2. [核心概念](#核心概念)
3. [数据结构详解](#数据结构详解)
4. [API 使用指南](#api-使用指南)
5. [Ring AllReduce 详解](#ring-allreduce-详解)
6. [Gradient Bucketing](#gradient-bucketing)
7. [通信计算重叠](#通信计算重叠)
8. [参数广播](#参数广播)
9. [完整训练循环](#完整训练循环)
10. [性能分析与调优](#性能分析与调优)
11. [常见问题](#常见问题)

---

## 概述

DDP (Distributed Data Parallel) 是深度学习中最基础、最广泛使用的分布式训练策略。
其核心思想是：**每个 GPU 持有完整的模型副本**，独立进行前向传播，各 GPU 处理
不同 batch 的数据。反向传播计算局部梯度后，通过 **AllReduce** 操作将所有 GPU
的梯度进行平均（或求和），使得每个 GPU 最终获得相同的更新梯度。

### 与其他方案的对比

| 方案 | 模型存储 | 通信开销 | 可扩展性 | 内存效率 |
|------|---------|---------|---------|---------|
| DDP | 每 GPU 完整副本 | 同步梯度 (2*(N-1)/N * M) | 中 | 低 |
| 模型并行 | 分片到各 GPU | 传激活值 | 中 | 高 |
| ZeRO-3 | 分片参数 | 按需获取 | 高 | 很高 |
| 流水线 | 分阶段到 GPU | 传微批次 | 高 | 高 |

### DDP 的数学原理

设全局 batch 大小为 B，DP 度为 N。每个 GPU 处理 B/N 个样本。局部梯度：

```
g_i = ∇L_i(θ),  i = 0, 1, ..., N-1
```

通过 AllReduce 获得平均梯度：

```
ḡ = (1/N) * Σ_i g_i
```

所有 GPU 执行相同的参数更新：

```
θ' = θ - η * ḡ
```

由于所有 GPU 的 θ 和 ḡ 相同，训练保持确定性同步。

---

## 核心概念

### 1. Rank 和 World Size

- **rank**: 当前 GPU 在通信组中的编号 (0 到 world_size-1)
- **world_size**: 参与训练的 GPU 总数
- **local_rank**: 在单节点内的 GPU 编号
- **local_size**: 单节点内的 GPU 数量
- **master**: rank=0 的 GPU 负责参数初始化广播、日志输出、checkpoint 保存

### 2. AllReduce 通信原语

DDP 使用 AllReduce 进行梯度同步。支持的算法：

- **Ring AllReduce**: 将数据分成 Nchunks 块，在 p2p 环中 reduce-scatter 后再 all-gather
- **Tree AllReduce**: 在树结构中 reduce 到根节点再 broadcast 回来
- **Halving-Doubling**: 递归减半翻倍，适合小数据量

### 3. Forward/Backward 流程

```
Time
  |
  | GPU0          GPU1          GPU2          GPU3
  |
  | F(B0)         F(B1)         F(B2)         F(B3)        # 独立前向
  | B(B0)         B(B1)         B(B2)         B(B3)        # 独立反向
  |    [-------- AllReduce Gradients --------]              # 同步梯度
  | opt_step(B0)  opt_step(B1)  opt_step(B2)  opt_step(B3) # 相同更新
  v
```

### 4. Typical Communication Volume

| 模型规模 | 参数量 | AllReduce 数据量 | 带宽需求 |
|---------|-------|-----------------|---------|
| ResNet-50 | 25.5M | 51 MB/step | 6.4 GB/s (1000步) |
| BERT-Base | 110M | 220 MB/step | 27.5 GB/s |
| GPT-2 | 1.5B | 3 GB/step | 375 GB/s |
| Llama-7B | 7B | 14 GB/step | 1.75 TB/s |

---

## 数据结构详解

### DdpConfig -- 通信配置

配置通信后端、进程拓扑和连接信息：

```c
DdpConfig cfg = {
    .rank = 0,                    // 当前进程编号
    .world_size = 8,              // 总 GPU 数量
    .is_master = true,             // 是否为 master 进程
    .master_addr = "10.0.0.1",   // master 节点 IP
    .master_port = 29500,         // 通信端口
    .local_rank = 0,              // 节点内 GPU 编号
    .local_size = 8,              // 节点内 GPU 数量
    .backend = "nccl",            // 通信后端 (nccl/mpi/gloo)
};
```

### DdpContext -- 训练上下文

维护模型参数、梯度、bucket manager、ring 通信状态：

```c
DdpContext ctx;
ddp_init(&ctx, &cfg, num_params);       // 初始化
ddp_broadcast_parameters(&ctx);          // 广播初始参数
// ... 训练循环 ...
ddp_free(&ctx);                          // 释放资源
```

### BucketManager -- 梯度桶管理

将多个小梯度张量合并成大桶，减少 AllReduce 次数、利用大带宽：

```c
// 注册梯度张量到桶管理器
ddp_register_gradient_tensor(&ctx, TENSOR_W1, w1_grad, W1_SIZE);
ddp_register_gradient_tensor(&ctx, TENSOR_B1, b1_grad, B1_SIZE);
ddp_register_gradient_tensor(&ctx, TENSOR_W2, w2_grad, W2_SIZE);
ddp_finalize_buckets(&ctx);              // 完成桶构建
ddp_prepare_buckets_for_allreduce(&ctx); // 准备异步 allreduce
```

### RingCommState -- Ring 通信状态

管理环形通信的上下文：

```c
RingCommState ring;
ring.chunk_size = 4 * 1024 * 1024;       // 每块 4MB
ring.ring_rank_next = (rank + 1) % world_size;
ring.ring_rank_prev = (rank - 1 + world_size) % world_size;
```

---

## API 使用指南

### 初始化

```c
#include "ddp_data_parallel.h"

int main() {
    DdpContext ctx;
    DdpConfig cfg = {
        .rank = 0,
        .world_size = 4,
        .is_master = true,
        .master_addr = "localhost",
        .master_port = 29500,
        .backend = "nccl",
    };

    int num_params = 10000000; // 10M 参数量
    if (!ddp_init(&ctx, &cfg, num_params)) {
        fprintf(stderr, "DDP init failed!\n");
        return 1;
    }
    printf("DDP initialized: rank=%d/%d\n", cfg.rank, cfg.world_size);
    // ...
}
```

### 参数广播

在训练开始时调用一次，将 master 的初始参数广播到所有 GPU：

```c
// Master (rank 0) 初始化参数
if (cfg.is_master) {
    for (int i = 0; i < num_params; i++) {
        ctx.model.params[i] = random_normal(0.0f, 0.02f);
    }
}

// 广播到所有 worker
ddp_broadcast_parameters(&ctx);
// 现在所有 GPU 的 params 完全相同
```

### 训练步骤

```c
for (int step = 0; step < max_steps; step++) {
    ddp_zero_grad(&ctx);                          // 清空梯度

    // 前向传播
    ddp_forward(&ctx, input, output, batch_size, in_dim, out_dim);

    // 计算损失
    float loss = compute_loss(output, target, batch_size);

    // 反向传播
    float* output_grad = compute_output_grad(output, target, batch_size);
    ddp_backward(&ctx, output_grad);

    // 梯度同步 (AllReduce)
    ddp_allreduce_gradients(&ctx);

    // 优化器更新
    ddp_optimizer_step(&ctx, learning_rate);

    if (rank == 0 && step % print_freq == 0) {
        printf("Step %d | Loss: %.4f\n", step, loss);
    }
}
```

### 异步梯度同步

```c
int request_id;
ddp_allreduce_gradients_async(&ctx, &request_id);

// 此时可以执行与梯度无关的计算 (如下一层的 forward)
compute_something_else();

// 等待 allreduce 完成
ddp_wait_allreduce(&ctx, request_id);
```

### 清理

```c
ddp_free(&ctx);  // 释放所有分配的内存
```

---

## Ring AllReduce 详解

### 算法流程

以 4 GPU 为例，梯度张量被划分为 4 个 chunk (c0, c1, c2, c3)：

**阶段 1: Reduce-Scatter (3 步)**

| Step | GPU0 发送 | GPU1 发送 | GPU2 发送 | GPU3 发送 |
|------|----------|----------|----------|----------|
| 0 | c0 -> GPU1 | c1 -> GPU2 | c2 -> GPU3 | c3 -> GPU0 |
| 1 | c3+c0 -> GPU1 | c0+c1 -> GPU2 | c1+c2 -> GPU3 | c2+c3 -> GPU0 |
| 2 | c2+c3+c0 -> GPU1 | c3+c0+c1 -> GPU2 | c0+c1+c2 -> GPU3 | c1+c2+c3 -> GPU0 |

此时 GPU0 持有完整 reduced c3+c2+c1+c0 (部分结果)

**阶段 2: All-Gather (3 步)**

对所有 GPU 广播 chunk，使每个 GPU 获得所有 reduced chunks。

### 通信量分析

- 每个 GPU 每次传输 `M/N` 个元素
- 总步数: `2*(N-1)`
- 每个 GPU 通信量: `2 * M * (N-1) / N` ≈ 2M (N 较大时)
- 总跨节点通信量: `2 * M * (N-1)`

### 延迟与带宽

Ring AllReduce 延迟 (latency):

```
T_ring = 2*(N-1) * (α + M/N / β)
```

其中:
- α: 每步通信的固定延迟
- β: 网络带宽
- M/N: 每步传输的数据量

对于大 M，`M/N / β` 主导；对于小 M，`α` 主导。

---

## Gradient Bucketing

### 问题

反向传播计算出的梯度张量数量多、大小不一。一个 Transformer 模型可能有
100+ 个梯度张量，从小到 bias (几百个元素) 到大到 embedding (数千万元素)。
如果每个都单独 AllReduce，会有大量小消息通信开销。

### 解决方案

将相近大小的梯度张量放入同一个"桶"中，对每个桶执行一次 AllReduce：

```c
// 梯度桶构建策略
#define SMALL_TENSOR_THRESHOLD  65536    // 64K 以下为小张量
#define BUCKET_SIZE_MB          25       // 每个桶 25MB

// 构建桶
ddp_bucket_gradients(&ctx);

// 桶构建规则:
// 1. 收集所有参数的梯度张量
// 2. 按大小分组
// 3. 每个桶累积到 ~25MB 时关闭
// 4. 每个桶独立执行 AllReduce
```

### Bucket 重构

当模型结构变化 (如混合精度训练、层冻结) 时需重构桶：

```c
ddp_prepare_buckets_for_allreduce(&ctx);  // 重新分配桶
```

### 自适应桶大小

基于通信带宽自动选择桶大小：

```c
// 经验公式
optimal_bucket_size = min(25MB, max(1MB, bandwidth_MBps * 0.01));
```

---

## 通信计算重叠

### Overlap 策略

| 策略 | 描述 | 加速比 |
|------|-----|--------|
| 无重叠 | 等待全部 backward 完成，再 allreduce | 1.0x |
| Hook 回调 | 每个参数梯度计算完成后立即入桶 | 1.2x |
| 流重叠 | 使用单独通信流，与计算流并行 | 1.4x |
| 桶级重叠 | 桶满即启动 allreduce (不需要等所有 backward) | 1.5x |

### 实现钩子

```c
// 梯度钩子函数模板
void gradient_hook(int tensor_id, float* grad, int size) {
    ddp_register_gradient_tensor(&ctx, tensor_id, grad, size);

    // 如果桶已满，启动异步 allreduce
    if (bucket_is_full(tensor_id)) {
        ddp_prepare_buckets_for_allreduce(&ctx);
        int req_id;
        ddp_allreduce_gradients_async(&ctx, &req_id);
    }
}
```

### 时间线示例 (有 overlap)

```
Time |------->

GPU0 Stream:
  FWD | [Backward layer1] [Backward layer2] [Backward layer3]
                        \                    \
Comm Stream:             [AllReduce B1]      [AllReduce B2] [AllReduce B3]
```

B1 的 AllReduce 与 layer2 的 backward 并行，重叠时间有效减少总等待。

---

## 参数广播

### Broadcast 算法

DDP 使用 MPI_Bcast 风格的广播从 rank 0 发送初始参数：

```c
// 内部实现：
if (rank == 0) {
    // 发送参数到 rank 1
    send(params, size, 1);
} else {
    // 接收来自 rank-1 的参数
    recv(params, size, rank - 1);
    if (rank < world_size - 1) {
        // 转发给 rank+1
        send(params, size, rank + 1);
    }
}
```

这是一个链式广播 (chain broadcast): 参数从 rank0 -> rank1 -> rank2 -> ...

### 链式 vs 树形广播

| 算法 | 并行度 | 总步数 | 适合场景 |
|------|-------|--------|---------|
| 链式 | 1 | N-1 | 节点数少，参数少 |
| 二叉树 | log2(N) | log2(N) | 大规模节点 |

当前实现使用链式 (简单可靠)，可以通过 AllReduce 原语进行树形广播。

---

## 完整训练循环

### 单节点多 GPU 训练

```c
int main(int argc, char* argv[]) {
    int rank = atoi(argv[1]);
    int world_size = atoi(argv[2]);

    DdpContext ctx;
    DdpConfig cfg = {
        .rank = rank,
        .world_size = world_size,
        .is_master = (rank == 0),
        .master_addr = "127.0.0.1",
        .master_port = 29500,
        .local_rank = rank,
        .local_size = world_size,
        .backend = "nccl",
    };

    // 每个 worker 的本地 batch size
    int local_batch = global_batch / world_size;

    ddp_init(&ctx, &cfg, model.total_params);
    if (rank == 0) init_weights(model);
    ddp_broadcast_parameters(&ctx);

    for (int epoch = 0; epoch < epochs; epoch++) {
        for (int batch = 0; batch < steps_per_epoch; batch++) {
            ddp_zero_grad(&ctx);

            float loss = 0.0f;
            for (int mb = 0; mb < micro_batches; mb++) {
                // 前向
                float* output = model.forward(input_data);
                loss += compute_loss(output, target);

                // 反向
                float* grad = compute_grad(output, target);
                ddp_backward(&ctx, grad);
            }
            loss /= micro_batches;

            // 同步梯度
            ddp_allreduce_gradients(&ctx);

            // 更新参数
            ddp_optimizer_step(&ctx, learning_rate);

            if (rank == 0) {
                printf("Epoch %d Batch %d Loss: %.4f\n", epoch, batch, loss);
            }
        }
    }

    ddp_free(&ctx);
    return 0;
}
```

---

## 性能分析与调优

### 1. Profile Communication

```c
// 获取通信量
int comm_vol = ddp_get_comm_volume(num_params, world_size);
printf("Communication volume per step: %d elements\n", comm_vol);

// Bubble overhead (理论同步开销)
float bubble = ddp_get_bubble_overhead(world_size);
printf("Bubble overhead: %.2f%%\n", bubble * 100.0f);
```

### 2. Scaling Efficiency

理论扩展效率公式:

```
E(N) = 1 / (1 + T_comm / T_comp * (N-1)/N)
```

其中:
- T_comm: 每 GPU 通信时间
- T_comp: 每 GPU 计算时间
- N: GPU 数量

### 3. 调优建议

| 问题 | 症状 | 解决方案 |
|------|-----|---------|
| 通信瓶颈 | GPU 利用率低 | 增大 batch size，减小 world size |
| 显存不足 | OOM | 使用梯度累积，减小模型 |
| Bucket 太小 | 大量小消息 | 增加 BUCKET_SIZE_MB |
| 不均匀 batch | 某 GPU 等待 | 确保数据均分 |

---

## 常见问题

### Q: DDP vs DP 有什么区别？

DP (DataParallel) 是 PyTorch 的单进程多线程方案，使用参数服务器风格。
DDP 使用 AllReduce，每个 GPU 持有完整模型。
DDP 效率更高，因为每个 GPU 只与相邻 GPU 通信，避免参数服务器瓶颈。

### Q: AllReduce 用哪个算法好？

| 数据大小 | 推荐算法 | 原因 |
|---------|---------|-----|
| < 1KB | Tree | 低延迟，log 步数 |
| 1KB - 1MB | Halving-Doubling | 带宽利用率高 |
| 1MB - 256MB | Ring | 管道化，带宽最大 |
| > 256MB | Hierarchical + Ring | 分层次减少跨节点通信 |

### Q: Bucket 应该多大？

经验值通常为 `25MB`。太小会导致过多 AllReduce 调用，太大会延迟通信开始时间。
建议在 `16MB - 64MB` 之间选择，可根据 GPU 内存带宽调整。

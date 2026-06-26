# FSDP / ZeRO: 详细使用说明

## 目录

1. [概述](#概述)
2. [ZeRO 优化级别](#zero-优化级别)
3. [FSDP vs ZeRO](#fsdp-vs-zero)
4. [数据结构详解](#数据结构详解)
5. [ZeRO Stage 1: 优化器状态分区](#zero-stage-1-优化器状态分区)
6. [ZeRO Stage 2: 梯度分区](#zero-stage-2-梯度分区)
7. [ZeRO Stage 3: 参数分区](#zero-stage-3-参数分区)
8. [FSDP Unit 设计](#fsdp-unit-设计)
9. [通信计算重叠](#通信计算重叠)
10. [CPU Offload](#cpu-offload)
11. [Checkpoint](#checkpoint)
12. [内存分析](#内存分析)
13. [性能调优](#性能调优)
14. [完整示例](#完整示例)

---

## 概述

FSDP (Fully Sharded Data Parallel) 和 ZeRO (Zero Redundancy Optimizer) 是解决
大模型训练内存瓶颈的核心技术。传统 DDP 在每个 GPU 上保存完整的模型副本
(参数、梯度、优化器状态)，当模型过大时单个 GPU 显存无法容纳。ZeRO 通过
**分片 (sharding)** 将这些数据分布到所有 GPU 上，每张卡只保存一部分。

### 核心思想

```
传统 DDP (每 GPU 显存占用):
  |-------- Parameters --------|    100% * N 份
  |-------- Gradients ---------|    100% * N 份
  |-------- Optimizer State ---|    100% * N 份
  总计: 300% * N 份 = 大量冗余

ZeRO 优化:
  ZeRO-1: Optimizer State 分片 -> 节省 ~4x (Adam)
  ZeRO-2: Optimizer + Grads 分片 -> 节省 ~8x
  ZeRO-3: Optimizer + Grads + Params 分片 -> 节省与 GPU 数量正比
```

### 当前支持的 ZeRO Level

| Stage | 分片内容 | 通信 Volume | 内存节省 | 实现复杂度 |
|-------|---------|------------|---------|-----------|
| ZeRO-0 | 无 (baseline) | 无 | 0% | 最简单 |
| ZeRO-1 | Optimizer state (M+V) | 与 DDP 相同 | ~75% of opt | 简单 |
| ZeRO-2 | Gradients + Optimizer | 增加 reduce-scatter | ~50% total | 中等 |
| ZeRO-3 | Parameters + Grads + Opt | 增加 all-gather | ~75% total | 复杂 |

---

## ZeRO 优化级别

### 数学模型

设模型参数量 P = 10B (约 40GB in FP32)，Adam 优化器状态 M+V = 80GB，
总需求 = 120GB。在 8 GPU 上：

**ZeRO-0 (Baseline):**
- 每 GPU 显存: 40GB (Params) + 40GB (Grads) + 80GB (Opt) = **160GB**
- 单卡无法容纳，OOM

**ZeRO-1 (Optimizer State Partition):**
- Params: 40GB (full)
- Grads: 40GB (full)
- Opt: 80GB / 8 = **10GB** (partitioned)
- 合计: 90GB → 显著降低

**ZeRO-2 (Gradient Partition):**
- Params: 40GB (full)
- Grads: 40GB / 8 = **5GB** (partitioned via reduce-scatter)
- Opt: 80GB / 8 = **10GB** (partitioned)
- 合计: 55GB

**ZeRO-3 (Parameter Partition):**
- Params: 40GB / 8 = **5GB** (partitioned, fetch on demand)
- Grads: 40GB / 8 = **5GB**
- Opt: 80GB / 8 = **10GB**
- 合计: 20GB → 8 卡可训练 80B 模型

---

## FSDP vs ZeRO

### FSDP (Fully Sharded Data Parallel)

- 源自 Meta (PyTorch 实现)
- 以 **FSDP Unit** 为单位 (一个 module/layer 集合)
- `wrap()` 接口将 module 包装成 FSDP unit
- 主要使用 ZeRO-3 策略

### ZeRO (DeepSpeed)

- 源自 Microsoft (DeepSpeed 实现)
- 三个 stage 循序渐进
- 每个 stage 可以独立启用
- 提供更细粒度的控制

### 本项目实现

本项目在 C 中融合了两者的概念：
- **FsdpUnit**: 类似 FSDP 的 unit 概念，包装一组参数
- **ZeROStage**: 支持 ZeRO-0/1/2/3 四个 level
- **FsdpContext**: 统一管理参数、梯度、优化器状态
- **Parameter life cycle**: fetch/release 在 ZeRO-3 中管理

---

## 数据结构详解

### FsdpConfig -- 配置

```c
FsdpConfig cfg = {
    .stage = ZERO_STAGE_3,                // ZeRO level
    .world_size = 8,                       // 总 GPU 数
    .rank = 0,                             // 本 GPU 编号
    .local_rank = 0,                       // 节点内编号
    .local_size = 8,                       // 节点内 GPU 数
    .overlap_comm_compute = true,          // 通信计算重叠
    .use_cpu_offload = true,               // CPU offload
    .prefetch_params = true,               // 预取参数
    .prefetch_depth = FSDP_PREFETCH_DEPTH, // 预取队列深度
    .sync_module_states = true,            // 同步模块状态
    .param_fetch_buffer_size = 16 * 1024 * 1024,  // 16MB
    .comm_bucket_size = 25 * 1024 * 1024,          // 25MB
};
```

### FsdpUnit -- 模块包装

```c
FsdpUnit unit = {
    .unit_id = 0,
    .start_param_id = 0,
    .end_param_id = 99,               // 包含 100 个参数
    .flatten_parameters = true,       // 展平参数到连续缓冲区
    .reshard_after_forward = true,    // ZeRO-3: forward 后释放非分片参数
    .move_grads_to_cpu = false,       // CPU offload 时启用
    .wrap_trainable = true,
};
```

### FsdpParameter -- 参数生命周期

```c
typedef struct {
    float   *data;        // 参数数据 (ZeRO-3 为分片数据)
    float   *grad;        // 梯度 (ZeRO-2 为分片)
    float   *momentum;    // Adam m_t (ZeRO-1 为分片)
    float   *velocity;    // Adam v_t (ZeRO-1 为分片)
    int32_t  num_elements; // 参数元素数
    int32_t  param_id;    // 全局参数 ID
    FsdpParamState state; // 当前状态 (FREE/READY/FETCHING/IN_USE/RELEASED)
    bool     requires_grad;
    bool     is_sharded;  // 是否已分片
} FsdpParameter;
```

### ZeROOptimizerState -- Adam 优化器

```c
ZeROOptimizerState opt = {
    .step = 0,
    .beta1 = 0.9f,
    .beta2 = 0.999f,
    .epsilon = 1e-8f,
    .weight_decay = 0.01f,
    .partition_start = 0,   // 当前 GPU 负责的 optimizer state 范围
    .partition_end = 1000,
    .amsgrad = false,
};
```

---

## ZeRO Stage 1: 优化器状态分区

### 工作原理

**不分区**:
- Parameters (全副本)
- Gradients (全副本)
- **Optimizer State 分区** (Adam M+V 分布到各 GPU)

每个 GPU 更新自己负责的那部分参数后，通过 AllGather 同步。

**通信模式**:
- 前向: 无额外通信 (参数完整)
- 反向: 无额外通信 (梯度完整)
- 更新: ReduceScatter 梯度 + AllGather 更新后参数

### 代码流程

```c
// 1. 初始化
FsdpContext ctx;
FsdpConfig cfg = { .stage = ZERO_STAGE_1, .world_size = 8 };
fsdp_init(&ctx, &cfg);

// 2. 注册参数
for (int i = 0; i < num_params; i++) {
    fsdp_alloc_parameter(&ctx, i, param_sizes[i]);
    init_random(&ctx.params[i].data[0], param_sizes[i]);
}

// 3. 分区 optimizer state (每个 GPU 负责 1/8)
fsdp_partition_optimizer_state_zero1(&ctx);
//   partition_start = rank * (total / world_size)
//   partition_end   = partition_start + chunk

// 4. 训练步骤
fsdp_zero_grad(&ctx);
fsdp_forward(&ctx, 0, input, output, batch_size);
fsdp_backward(&ctx, 0, output_grad);
fsdp_optimizer_step_zero1(&ctx, learning_rate);
//   仅更新自己 partition 内的 optimizer state
```

### 内存分析

```
内存分布 (8 GPU, 10B 模型):
  +-------+---------+---------+---------+
  | GPU   | Params  | Grads   | Opt     |
  +-------+---------+---------+---------+
  | GPU0  | 40 GB   | 40 GB   | 10 GB   |
  | GPU1  | 40 GB   | 40 GB   | 10 GB   |
  | ...   | ...     | ...     | ...     |
  | GPU7  | 40 GB   | 40 GB   | 10 GB   |
  +-------+---------+---------+---------+
  每个 GPU 总计: 90 GB
  节省: (80-10)/80 = 87.5% optimizer memory
```

---

## ZeRO Stage 2: 梯度分区

### 工作原理

在 ZeRO-1 基础上，对梯度也进行分区:

**通信原语**:
1. 反向传播计算局部梯度 (完整)
2. **Reduce-Scatter**: 每个 GPU 获得自己 partition 的 summed 梯度
3. 每个 GPU 仅更新自己 partition 的参数
4. **All-Gather**: 收集所有 partition 的更新后参数

**通信流程**:
```
      GPU0              GPU1              GPU2              GPU3
  [g0|g1|g2|g3]    [g0|g1|g2|g3]    [g0|g1|g2|g3]    [g0|g1|g2|g3]
       \_________________|_________________|_________________/
                         Reduce-Scatter
       [G0|  |  |  ]    [  |G1|  |  ]    [  |  |G2|  ]    [  |  |  |G3]
                         ↓
       [P0|  |  |  ]    [  |P1|  |  ]    [  |  |P2|  ]    [  |  |  |P3]
                         ↓  (optimizer update)
       [P0'|  |  | ]    [  |P1'|  | ]    [  |  |P2'| ]    [  |  |  |P3']
                         ↓
       [_________________|_________________|_________________/
                         All-Gather
       [P0|P1|P2|P3]       (完整参数)
```

### 实现

```c
bool fsdp_sync_gradients_zero2(FsdpContext *ctx) {
    // Reduce-Scatter: 梯度从 [full] 变成 [partition]
    return fsdp_reduce_scatter(ctx, grad_buffer, num_elements);
}

bool fsdp_update_parameters_zero2(FsdpContext *ctx) {
    // 更新 local partition 的参数
    fsdp_optimizer_step_zero2(ctx, lr);
    // All-Gather: 收集所有 partition 的更新后参数
    return fsdp_all_gather(ctx, param_buffer, num_elements);
}
```

### Reduce-Scatter 分析

对于 N GPU，梯度 M 元素：
- 每个 GPU 发送: `M/N * (N-1)` 元素
- 每个 GPU 接收: `M/N * (N-1)` 元素
- 总通信量: `2 * M * (N-1) / N`

通信量与 ring allreduce 的 reduce-scatter 阶段相同。

---

## ZeRO Stage 3: 参数分区

### 工作原理

**最激进的优化** -- 参数也被分片到各 GPU。前向/反向传播时按需获取。

**参数生命周期**:
```
FREE → FETCHING → IN_USE → RELEASED → FREE → ...
```

1. **Fetch**: 在计算需要时，通过 AllGather 获取完整参数
2. **Use**: 使用完整参数进行 forward/backward 计算
3. **Release**: 计算完成后释放非分片部分 (仅保留自己 partition)

**代码示例**:
```c
// ZeRO-3 forward
for (int layer = 0; layer < num_layers; layer++) {
    // 预取下一层参数
    if (layer + FSDP_PREFETCH_DEPTH < num_layers) {
        fsdp_prefetch_parameter(&ctx, layer + FSDP_PREFETCH_DEPTH);
    }

    // 获取当前层完整参数
    fsdp_fetch_parameter(&ctx, layer);

    // 执行计算
    forward_layer(ctx.params[layer].data, input, output);

    // 释放参数 (仅保留分片)
    fsdp_release_parameter(&ctx, layer);
}
```

### 通信分析

- Fetch: AllGather (每个参数获取 `(N-1)/N` 部分)
- Release: 无通信 (本地释放非分片)
- 总通信量 (per layer): `(N-1)/N * params_size`

对于 8 GPU, 每层通信为 `7/8 = 87.5%` 参数大小。

### Prefetch 优化

通过预取来隐藏 AllGather 延迟:

```c
// 预取队列
ctx.prefetch_queue = [layer+1, layer+2, layer+3];  // depth=3

// 时间线 (有 prefetch):
// Layer 0 计算 | AllGather Layer1 | AllGather Layer2 | AllGather Layer3
//               | Layer 1 计算     |                   |
//                                  | Layer 2 计算      |
//                                                      | Layer 3 计算
// 有效隐藏了 AllGather 延迟
```

---

## FSDP Unit 设计

### Unit 概念

FSDP Unit 是一个逻辑分组，包含连续的多层网络参数:

```c
// 典型的 Transformer Block 包装
// Embedding (unit 0)
fsdp_wrap_module(&ctx, 0, 0, emb_params_end, false);

// Transformer Layer 0..11 (unit 1)
fsdp_wrap_module(&ctx, 1, first_transformer_param, last_transformer_param, true);

// LM Head (unit 2)
fsdp_wrap_module(&ctx, 2, lm_head_start, lm_head_end, false);
```

### Flatten 参数

当 `flatten_parameters = true` 时:

```c
// 将多个参数张量展平到连续缓冲区
unit->flat_params = malloc(total_param_size);
int offset = 0;
for (int p = start_param; p <= end_param; p++) {
    memcpy(unit->flat_params + offset, params[p].data, param_size[p]);
    offset += param_size[p];
}
unit->flat_size = offset;

// 优点: 减少通信次数 (一次 AllGather 获取所有参数)
// 缺点: 内存不灵活
```

### Reshard 策略

```c
if (ctx.config.reshard_after_forward) {
    // ZeRO-3: forward 后释放完整参数
    fsdp_release_parameter(ctx, param_id);
} else {
    // ZeRO-2: 保留完整参数，仅 forward 前同步
}
```

---

## 通信计算重叠

### Stream 机制

使用两个逻辑流 (compute stream + comm stream) 实现重叠:

```c
// begin overlap: 启动通信流
fsdp_overlap_comm_compute_begin(&ctx);
// 在此之后，通信和计算可以并行进行

for (int layer = 0; layer < num_layers; layer++) {
    // comm stream: AllGather layer+1 参数
    if (prefetch_layer >= 0) {
        // 异步 allgather next layer
    }

    // compute stream: 使用当前 layer 参数计算
    fsdp_fetch_parameter(&ctx, layer);
    forward_layer(...);
    fsdp_release_parameter(&ctx, layer);
}

// 等待通信完成
fsdp_overlap_comm_compute_end(&ctx);
```

### 时间线视图

```
时间 ---->
Compute Stream: | L0  FWD |  L0 BWD  | L1  FWD |  L1 BWD  | L2 FWD | L2 BWD |
Comm Stream:    |   AG L1 | RS L0 | AG L2 | RS L1 |          |        |
```

其中 AG = AllGather, RS = ReduceScatter

最佳 overlap 发生在 compute 和 comm 完美交错时:
```
T_overlap = T_compute (因为通信被隐藏)
T_no_overlap = T_compute + T_comm
加速比 = (T_compute + T_comm) / T_compute
```

---

## CPU Offload

### 工作原理

在 ZeRO-3 中，可以将不活跃的参数卸载到 CPU:

```c
FsdpConfig cfg = {
    .stage = ZERO_STAGE_3,
    .use_cpu_offload = true,        // 启用 CPU offload
    // ...
};
```

当 `use_cpu_offload = true`:
1. 参数在 GPU 使用时驻留在 GPU
2. 释放后立即拷贝到 CPU 内存
3. 再次需要时拷贝回 GPU

**适用场景**: 模型太大无法完全放入 GPU (如 100B+ 模型)

### 性能影响

- 额外 CPU-GPU 拷贝延迟 (~6-12 GB/s PCIe 4.0)
- 但允许训练原本无法训练的模型
- 使用 prefetch 可以有效隐藏拷贝延迟

---

## Checkpoint

### 保存

```c
const char* ckpt_path = "/path/to/checkpoint/step_1000";

// 保存分片 checkpoint
fsdp_checkpoint_save(&ctx, ckpt_path);

// 文件布局:
// step_1000/
//   rank_0/
//     params_shard_0.bin
//     optimizer_state.bin
//     metadata.json
//   rank_1/
//     params_shard_1.bin
//     optimizer_state.bin
//     metadata.json
//   ...
```

### 加载

```c
FsdpContext ctx;
FsdpConfig cfg = { .stage = ZERO_STAGE_3, .world_size = 8 };
fsdp_init(&ctx, &cfg);

// 从 checkpoint 恢复训练
fsdp_checkpoint_load(&ctx, "/path/to/checkpoint/step_1000");
// ctx.params[...] 现在加载了 step_1000 的参数
```

### 合并分片 Checkpoint (推理用)

```c
// 将分片 checkpoint 合并成完整模型 (用于推理)
void merge_sharded_checkpoint(const char* ckpt_dir, const char* output_path) {
    // 1. 读取所有 rank 的分片
    // 2. 按 partition 拼接
    // 3. 写入完整模型文件
}
```

---

## 内存分析

### 显存计算公式

对于 N GPU, P 参数, Adam 优化器:

```
Memory = P * sizeof(float) * (params_factor + grads_factor + opt_factor * 2)
```

其中:
| Stage | params_factor | grads_factor | opt_factor |
|-------|--------------|-------------|-----------|
| Zero-0 | 1.0 | 1.0 | 1.0 |
| Zero-1 | 1.0 | 1.0 | 1/N |
| Zero-2 | 1.0 | 1/N | 1/N |
| Zero-3 | 1/N | 1/N | 1/N |

### 示例计算

GPT-3 175B (FP16): P=175B, sizeof=2 bytes

```
N=8  GPU, 每 GPU 80GB:

ZeRO-0: params=350GB + grads=350GB + opt=700GB = 1400GB / 8 = 175GB → OOM!
ZeRO-1: params=350GB + grads=350GB + opt=87.5GB = 787.5GB / 8 = 98.4GB → OOM!
ZeRO-2: params=350GB + grads=43.75GB + opt=87.5GB = 481.25GB / 8 = 60.2GB → OK!
ZeRO-3: params=43.75GB + grads=43.75GB + opt=87.5GB = 175GB / 8 = 21.9GB → 轻松!
```

实际还需加上激活值内存 (与 batch size 成正比)。

### 获取内存节省

```c
float savings = fsdp_get_memory_savings(&ctx);
printf("Memory savings: %.0f%%\n", savings * 100.0f);
// ZeRO-3: 75% savings
```

---

## 性能调优

### 1. Stage 选择指南

| 模型大小 | GPU 数 | 推荐 Stage | 原因 |
|---------|--------|-----------|-----|
| < 1B | 1-8 | ZeRO-0/1 | 通信开销最小 |
| 1B - 10B | 8-32 | ZeRO-2 | 平衡内存和通信 |
| 10B - 100B | 32-256 | ZeRO-3 | 内存受限，必须分片参数 |
| > 100B | 256+ | ZeRO-3 + CPU Offload | 需要卸载到 CPU |

### 2. Bucket Size 调优

```c
// 小 bucket: 更早启动通信，更多次调用
cfg.comm_bucket_size = 10 * 1024 * 1024;  // 10MB

// 大 bucket: 更少调用，延迟启动
cfg.comm_bucket_size = 50 * 1024 * 1024;  // 50MB
```

### 3. Prefetch Depth

```c
cfg.prefetch_depth = FSDP_PREFETCH_DEPTH;  // default=3

// 增大: 更好的 overlap，但更多 GPU 内存
// 减小: 更低的内存占用，但更多通信延迟
```

### 4. Communication Volume

```c
float comm_vol = fsdp_get_comm_volume(&ctx);
printf("Comm volume: %.2f MB per step\n", comm_vol / (1024*1024));

// ZeRO-2: 约 1.5 * params
// ZeRO-3: 约 1.5 * params (with prefetch)
```

### 5. 梯度裁剪

```c
// ZeRO-3 梯度裁剪需要先 AllGather 梯度
float max_norm = 1.0f;
fsdp_clip_grad_norm(&ctx, max_norm);
```

---

## 完整示例

### 使用 ZeRO-2 训练

```c
#include "fsdp_zeRO.h"

int main() {
    // 1. 初始化
    FsdpContext ctx;
    FsdpConfig cfg = {
        .stage = ZERO_STAGE_2,
        .world_size = 8,
        .rank = 0,
        .local_size = 8,
        .overlap_comm_compute = true,
        .prefetch_params = true,
    };
    fsdp_init(&ctx, &cfg);

    // 2. 构建模型
    fsdp_wrap_module(&ctx, 0, 0, 99, true);    // Embedding
    fsdp_wrap_module(&ctx, 1, 100, 199, true);  // Transformer Block 0
    fsdp_wrap_module(&ctx, 2, 200, 299, true);  // Transformer Block 1
    fsdp_wrap_module(&ctx, 3, 300, 399, true);  // LM Head

    // 3. 训练循环
    for (int step = 0; step < max_steps; step++) {
        fsdp_zero_grad(&ctx);

        // 前向
        float* input = get_batch_data(step);
        float* output = malloc(output_size);
        fsdp_forward(&ctx, 0, input, output, batch_size);

        // 反向
        float* grad = compute_loss_grad(output, target, batch_size);
        fsdp_backward(&ctx, 0, grad);

        // 梯度同步 (Reduce-Scatter)
        fsdp_sync_gradients_zero2(&ctx);

        // 更新参数
        fsdp_optimizer_step_zero2(&ctx, learning_rate);

        // All-Gather 更新后参数
        fsdp_update_parameters_zero2(&ctx);

        // 日志
        if (rank == 0 && step % log_interval == 0) {
            printf("Step %d: loss=%.4f\n", step, compute_loss(output, target, bsz));
        }
    }

    // 4. 保存 checkpoint
    fsdp_checkpoint_save(&ctx, "./checkpoint_final");

    // 5. 清理
    fsdp_free(&ctx);
    return 0;
}
```

### 使用 ZeRO-3 训练

```c
// ZeRO-3 训练示例 (参数按需获取)
int zero3_train() {
    FsdpContext ctx;
    FsdpConfig cfg = {
        .stage = ZERO_STAGE_3,
        .world_size = 32,
        .rank = my_rank,
        .overlap_comm_compute = true,
        .prefetch_params = true,
        .prefetch_depth = 3,
        .reshard_after_forward = true,
    };
    fsdp_init(&ctx, &cfg);

    for (int step = 0; step < max_steps; step++) {
        fsdp_zero_grad(&ctx);

        // 预取初始参数
        for (int p = 0; p < FSDP_PREFETCH_DEPTH && p < num_params; p++) {
            fsdp_prefetch_parameter(&ctx, p);
        }

        // Forward + 按需 fetch/release
        for (int unit = 0; unit < num_units; unit++) {
            // 获取参数
            fsdp_fetch_parameter(&ctx, unit);
            // 前向计算
            fsdp_forward(&ctx, unit, prev_out, next_out, batch_size);
            // 释放参数
            fsdp_release_parameter(&ctx, unit);
        }

        // Backward (类似流程)
        for (int unit = num_units - 1; unit >= 0; unit--) {
            fsdp_fetch_parameter(&ctx, unit);
            fsdp_backward(&ctx, unit, next_grad);
            fsdp_release_parameter(&ctx, unit);
        }

        // 更新 (自己 partition 的参数)
        fsdp_optimizer_step_zero3(&ctx, learning_rate);
    }

    fsdp_free(&ctx);
    return 0;
}
```

---

## 性能对比

| 方案 | 最大模型 (8x80GB) | 训练吞吐 | 实现难度 |
|------|-----------------|---------|---------|
| DDP | ~3B | 100% (baseline) | 简单 |
| ZeRO-1 | ~10B | 98% | 简单 |
| ZeRO-2 | ~30B | 92% | 中等 |
| ZeRO-3 | ~100B | 75% | 复杂 |
| ZeRO-3 + Offload | ~1T | 40% | 很复杂 |

---

## 参考

- ZeRO: Memory Optimizations Toward Training Trillion Parameter Models (S. Rajbhandari et al., 2020)
- PyTorch FSDP Documentation: https://pytorch.org/docs/stable/fsdp.html
- DeepSpeed Documentation: https://www.deepspeed.ai/

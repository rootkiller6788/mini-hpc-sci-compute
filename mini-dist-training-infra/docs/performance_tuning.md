# Performance Tuning Guide -- 性能调优指南

## 目录

1. [性能分析方法](#性能分析方法)
2. [DDP 调优](#ddp-调优)
3. [Pipeline 调优](#pipeline-调优)
4. [FSDP/ZeRO 调优](#fsdpzero-调优)
5. [梯度压缩调优](#梯度压缩调优)
6. [AllReduce 调优](#allreduce-调优)
7. [硬件拓扑优化](#硬件拓扑优化)
8. [批处理参数调优](#批处理参数调优)
9. [检查清单](#检查清单)

---

## 性能分析方法

### 1. 通信计算比 (C/C Ratio)

定义: `通信时间 / 计算时间`

```
理想情况: C/C ratio << 1 (计算主导)
边界情况: C/C ratio ≈ 1 (通信瓶颈)
恶化情况: C/C ratio >> 1 (严重通信瓶颈)
```

**计算公式**:

```
T_comp = 2 * params_MACs / GPU_TFLOPS          # 前向+反向
T_comm = 2 * params_bytes * (N-1)/(N) / bandwidth  # AllReduce

C/C = T_comm / T_comp
```

**示例** (GPT-3 175B, A100 80GB, N=64):

```
T_comp = 2 * 175e9 * 2 / 312e12 = 2.24ms  (FP16 MAC=2 FLOPS)
T_comm = 2 * 175e9 * 2 * 63/64 / 600e9 = 11.5ms

C/C = 5.1 → 严重通信瓶颈！
```

解决方案: 增大 batch size, 使用梯度压缩 (TopK 1000x), 或使用 ZeRO-3。

### 2. GPU 利用率分析

观察指标:

| 指标 | 健康值 | 问题指示 |
|------|-------|---------|
| GPU SM 利用率 | > 90% | 计算饱和 |
| GPU 内存带宽利用率 | > 80% | 内存 saturate |
| NVLink 带宽利用率 | > 60% | 高效通信 |
| GPU 空闲时间 | < 5% | 无浪费 |
| CPU 等待时间 | < 10% | 数据加载 OK |

### 3. 通信时间线分析

用 `Nsight Systems` 或 `torch.profiler` 可视化:

```
完整时间线:
|-- Forward --|-- Backward --|-- AllReduce --|-- Optimizer --|
     ^              ^              ^               ^
   通常最大      同样大          可能瓶颈         可忽略
```

### 4. 代码插桩

```c
#include <time.h>

double get_time_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

// 使用:
double t_start = get_time_ms();
ddp_forward(&ctx, input, output, bsz, in_dim, out_dim);
double t_forward = get_time_ms() - t_start;

t_start = get_time_ms();
ddp_allreduce_gradients(&ctx);
double t_allreduce = get_time_ms() - t_start;

printf("Forward: %.2f ms, AllReduce: %.2f ms, Ratio: %.2f\n",
       t_forward, t_allreduce, t_allreduce / t_forward);
```

---

## DDP 调优

### 1. Bucket Size 优化

Bucket 大小影响通信启动时机:

```c
// 小 bucket: 快启动，多次调用
// 适合: 网络延迟高，大参数量模型
#define BUCKET_SIZE_MB 10

// 大 bucket: 少调用，晚启动
// 适合: 网络延迟低，小参数量模型
#define BUCKET_SIZE_MB 50
```

**实验指导**:
```
1. 从 25MB 开始
2. 减半/加倍测试
3. 监控: AllReduce 调用次数 / 总通信量
4. 优化目标: 最小化 backward 结束到 Optimizer 开始的时间
```

### 2. Gradient Accumulation

用多个 micro-batch 的梯度求和替代大 batch size:

```
Actual batch_size = micro_batch_size * accumulation_steps

for step in range(accumulation_steps):
    output = model(micro_batch[step])
    loss = criterion(output, target)
    loss.backward()  # 梯度累积到 .grad 中

# accumulation_steps 后做一次 allreduce
allreduce_gradients()
optimizer.step()
```

优点: 模拟大 batch size 而不增加 GPU 内存。
缺点: 增加计算时间，不改变通信量。

### 3. SyncBN 调优

同步 BatchNorm 需要额外的 allreduce:

```c
// 如果不需要 cross-GPU BN statistics，禁用
// 如果必须使用，确保 BN 通信与 backward 梯度重叠
ddp_sync_batch_norm(&ctx);
```

建议: 在大 batch size 时考虑使用 GroupNorm/LayerNorm 替代。

### 4. Mixed Precision

FP16/BF16 混合精度可将通信量减半:

```c
// FP32 梯度: 4 bytes/element → AllReduce 4B/elem
// FP16 梯度: 2 bytes/element → AllReduce 2B/elem (通信量减半)

// 注意: 需要 loss scaling 来处理 FP16 的数值范围
float scale = 65536.0f;  // 初始 loss scale
loss = loss * scale;
loss.backward();
for (p in params): p.grad /= scale;  // unscaled
```

### 5. 通信重叠最大化

确保 `ddp_overlap_comm_compute` 为 true:

```c
ctx.overlap_comm_compute = true;
```

Overlap 效果:

| 重叠策略 | 有效通信时间 | 加速比 |
|---------|------------|--------|
| 无重叠 | T_comm | 1.0x |
| 部分重叠 | max(0, T_comm - T_comp_after) | 1.2-1.3x |
| 完全重叠 | 0 (隐藏所有通信) | 1.5x+ |

---

## Pipeline 调优

### 1. 微批次数量优化

气泡随微批次数量增加而减小:

```
P=4 (4 stages):
  m=1:  bubble = 3/4 = 75.0%
  m=2:  bubble = 3/5 = 60.0%
  m=4:  bubble = 3/7 = 42.9%
  m=8:  bubble = 3/11 = 27.3%
  m=16: bubble = 3/19 = 15.8%
  m=32: bubble = 3/35 = 8.6%
  m=64: bubble = 3/67 = 4.5%
```

建议: m >= 4 * P 以保持气泡 < 20%。

### 2. 阶段均衡

不平衡的 stage 导致流水线"木桶效应":

```
Good balance:
  Stage 0: 1.0s, Stage 1: 1.0s, Stage 2: 1.0s, Stage 3: 1.0s
  → 无等待

Bad balance:
  Stage 0: 0.8s, Stage 1: 1.5s, Stage 2: 0.9s, Stage 3: 1.2s
  → Stage 1 是关键路径，其他 stages 等待
```

**均衡算法** (贪心分配层到 stage):

```
每层计算负载: [c0, c1, ..., cN-1]
目标: minimize max(stage_sum)

Algorithm:
  cumulative_load = 0
  threshold = total_load / num_stages
  for layer in layers:
    cumulative_load += layer.load
    if cumulative_load >= threshold:
      close stage, reset cumulative_load
```

### 3. 1F1B vs GPipe 选择

| 维度 | GPipe | 1F1B |
|------|-------|------|
| 激活内存 | O(m * A) per stage | O(P * A) per stage |
| 气泡比例 | 相同 | 相同 |
| 实现复杂度 | 简单 | 中等 |
| 大 m 时 | 内存可能 OOM | 内存可控 |

选择 GPipe 当 m 小 (< P); 选择 1F1B 当 m 大。

### 4. Interleaved 调度参数

使用 Interleaved 调度的关键参数:

```c
cfg.interleaved_chunks = 4;  // 虚拟阶段数
```

- `interleaved_chunks = 1`: 等价于标准 1F1B
- `interleaved_chunks = 2`: 气泡减半
- `interleaved_chunks = 4`: 气泡 ≈ 1/4
- `interleaved_chunks > 8`: 边际收益递减

代价: 更多微批次切换 → 更多内核启动延迟。

### 5. Activation Checkpointing 策略

决定在哪一层保存/重计算:

```c
// 仅在 stage boundary checkpoint
cfg.checkpoint_mode = PIPELINE_CHECKPOINT_MODE_STAGE_BOUNDARY;

// 有选择地 checkpoint (节省更多内存)
cfg.checkpoint_mode = PIPELINE_CHECKPOINT_MODE_SELECTIVE;
```

内存节省: stage boundary ≈ 减少 50% 激活内存。
性能影响: 重计算 1 次 forward (每个 checkpoint 段)。

---

## FSDP/ZeRO 调优

### 1. Stage 选择流程

```
Model Size → GPU Memory → Choose Stage

if model_params * 4 > gpu_memory:     # 标准 DDP 内存 = 4*params
    use ZeRO-1
if model_params * 3 > gpu_memory:     # ZeRO-1 内存 = 3*params
    use ZeRO-2
if model_params * 2 > gpu_memory:     # ZeRO-2 内存 = 2*params
    use ZeRO-3
if model_params > gpu_memory:         # ZeRO-3 内存 = params
    use ZeRO-3 + CPU offload
```

### 2. Prefetch Depth

```c
cfg.prefetch_depth = 3;  // 默认
```

- `depth=1`: 无预取
- `depth=2`: 隐藏 1 层通信延迟
- `depth=3`: 隐藏 2 层通信延迟
- `depth=4+`: 边际收益递减，占用更多内存

### 3. Reshard After Forward

```c
cfg.reshard_after_forward = true;   // ZeRO-3
cfg.reshard_after_forward = false;  // ZeRO-2
```

True (ZeRO-3): 更少显存，更快 forward。需要 backward fetch。
False: 更多显存，但避免 backward 时的 all-gather。

### 4. Flat Parameter Buffer

```c
unit->flatten_parameters = true;
```

`true` 时:
- 多个参数张量被拷贝到连续缓冲区
- 一次 AllGather 获取所有参数 (减少通信调用)
- 但需要连续内存块

`false` 时:
- 每个参数独立通信 (更灵活)
- 更多通信调用 (延迟增加)

建议大模型 (>1B) 使用 flatten。

### 5. CPU Offload 的 NUMA 感知

在 NUMA 系统上的 CPU offload:

```c
// 将 CPU buffer 分配在与 GPU 最近的 NUMA node 上
void* cpu_buffer = numa_alloc_onnode(buffer_size, nearest_numa_node());
```

避免跨 NUMA 内存访问延迟。

---

## 梯度压缩调优

### 1. Top-K 的 K 选择

```c
topk_cfg.k = num_params * 0.001;  // 0.1% sparse
```

| K 比例 | 压缩率 | 精度影响 | 推荐场景 |
|--------|-------|---------|---------|
| 10% | 10x | < 0.1% 精度损失 | 通信轻度瓶颈 |
| 1% | 100x | < 0.5% 精度损失 | 通信中度瓶颈 |
| 0.1% | 1000x | < 2% 精度损失 | 通信重度瓶颈 |
| 0.01% | 10000x | 可能无法收敛 | 极端情况 |

### 2. Error Feedback 的必要性

有 error feedback → 收敛性保证 (biased compression 也可收敛)
无 error feedback → 可能发散 (仅 unbiased compression 有效)

```c
ctx.use_error_feedback = true;  // 强烈建议开启
```

### 3. QSGD 量化级别

```c
qsgd_cfg.num_levels = 256;  // 8-bit
```

| Levels | Bits/element | 压缩率 | 精度 |
|--------|-------------|--------|-----|
| 1 | 2 | 16x | 高偏差 |
| 255 (8-bit) | 9 | 3.6x | 基本无损 |
| 15 | 5 | 6.4x | 轻微损失 |
| 7 | 4 | 8x | 可接受 |

### 4. PowerSGD Rank

```c
powersgd_cfg.rank = 4;   // 低秩 rank
```

| Rank | 压缩率 (1K×1K) | GPU 利用率 |
|------|----------------|----------|
| 1 | 512x | 可能不稳定 |
| 2 | 256x | 轻微不稳定 |
| 4 | 128x | 稳定 |
| 8 | 64x | 稳定 |
| 16 | 32x | 稳定 |

推荐 rank=4 作为起点。

### 5. DGC Warmup

```c
dgc_cfg.warmup_steps = 400;  // 400 步 warmup
```

Warmup 策略:
1. 前 25% 的 warmup steps: 0% 压缩 (完整 AllReduce)
2. 25%-50% warmup: 25% 压缩率
3. 50%-75% warmup: 50% 压缩率
4. 75%-100% warmup: 75% 压缩率
5. After warmup: 目标压缩率

这确保训练初期梯度足够精确。

---

## AllReduce 调优

### 1. Algorithm Selection

基于数据大小自动选择:

```c
// 默认算法表
switch (num_bytes) {
    case <= 4096:    return TREE;
    case <= 131072:  return HALVING_DOUBLING;
    case <= 1048576: return RING;
    case > 1048576:
        return intra_node ? NCCL_RING : RING;
}
return HIERARCHICAL;
```

### 2. Fusion Threshold

小张量融合可减少大量小消息通信:

```c
ctx.hier_ctx.enable_fusion = true;
ctx.hier_ctx.fusion_threshold_bytes = 65536;  // 64KB
```

只有当 `tensor_size < fusion_threshold_bytes` 时才入队融合。

**融合效果**:
- 100 个 1KB 张量: 100 次 allreduce → 1 次 100KB allreduce
- 延迟降低: ~100x (小消息延迟主导)
- 带宽利用率: 显著提升

### 3. Hierarchical AllReduce

层次化 AllReduce 适合跨节点训练:

```c
// 配置节点内和节点间
allreduce_init_hierarchical(&ctx, node_id, gpu_ranks, num_gpus);

// 两阶段:
// 1. intra_node_allreduce (NVLink/PCIe) → 每个节点一个结果
// 2. inter_node_allreduce (IB/ethernet) → 跨节点同步
```

**通信量减少**:
纯 Ring: 2M * (N_total-1)/N_total
层次化: 2M * (N_local-1)/N_local + 2M * (N_nodes-1)/N_nodes

对于 N_total=64, N_local=8, N_nodes=8:
```
Ring:     2M * 63/64 = 1.97M
Hierarchical: 2M * 7/8 + 2M * 7/8 = 1.75M + 1.75M = 3.5M (但分两部分)
            但 intra-node (NVLink) 极快，inter-node 慢但数据量少
```

### 4. NCCL 环境变量

NCCL 的内核调优:

```bash
export NCCL_IB_DISABLE=0           # 不禁用 IB (启用 RoCE)
export NCCL_NET_GDR_LEVEL=5        # GPU Direct RDMA (最大级别)
export NCCL_IB_GID_INDEX=3         # RoCEv2 模式
export NCCL_SOCKET_IFNAME=eth0     # 指定网络接口
export NCCL_DEBUG=INFO             # 调试信息
export NCCL_MIN_NCHANNELS=4        # 最小通道数
export NCCL_NSOCKS_PERTHREAD=4     # 每线程 socket 数
```

---

## 硬件拓扑优化

### 1. NVLink 拓扑感知

A100 8-GPU 节点 NVLink 拓扑:

```
GPU0 ↔ GPU1 ↔ GPU2 ↔ GPU3
 ↕     ↕     ↕     ↕
GPU4 ↔ GPU5 ↔ GPU6 ↔ GPU7
```

优化: 将相邻 GPU 配对在同一 allreduce group 中。

### 2. NUMA 亲和性

```c
// 绑定进程到与 GPU 最近的 NUMA node
// Linux:
//   numactl --cpunodebind=0 --membind=0 ./train
```

NUMA 错误配置:
- 跨 NUMA CPU 访问 GPU: +20-40% 延迟
- 跨 NUMA 分配 CPU memory: +20-50% 延迟

### 3. PCIe 拓扑

```
GPU0 --- PCIe Switch --- PCIe Switch --- GPU1
  |                        |
CPU0                      CPU1
  |                        |
NIC0                      NIC1
```

避免 NIC 和 GPU 不在同一 PCIe switch 上 (增加延迟)。

### 4. NVSwitch 拓扑

DGX A100 (NVSwitch):

```
GPU0—GPU7 ↔ NVSwitch0 (完全互联)
           ↔ NVSwitch1 (冗余路径)
所有 GPU 间 600 GB/s 双向 NVLink
```

优点: 不需要考虑 NVLink 拓扑，所有 GPU 等距通信。

---

## 批处理参数调优

### 1. Global Batch Size 选择

根据模型和硬件选择 global batch size:

```
计算: total_batch = micro_batch * accumulation_steps * world_size

GPT-3 175B 的经验值:
  micro_batch = 1 (受限于 GPU 内存)
  accumulation_steps = 1024
  world_size = 512
  total_batch = 1 * 1024 * 512 = 524K samples

LLaMA 7B:
  micro_batch = 4
  accumulation_steps = 1
  world_size = 1024
  total_batch = 4096 samples
```

### 2. Learning Rate Scaling

批量增大时应相应调整学习率:

**Linear Scaling Rule**:
```
lr_new = lr_base * (global_batch_size_new / global_batch_size_base)
```

**Square Root Scaling** (更保守):
```
lr_new = lr_base * sqrt(global_batch_size_new / global_batch_size_base)
```

### 3. 梯度累积与 AllReduce

梯度累积重排 AllReduce 时机:

```c
for (int acc_step = 0; acc_step < accumulation_steps; acc_step++) {
    forward();
    backward();          // 仅累积梯度，不通信
}
// accumulation_steps 结束后才 allreduce
allreduce_gradients();
optimizer_step();
```

优点: 通信次数减少 `accumulation_steps` 倍。
缺点: 延迟 allreduce，可能错过与 forward 重叠的机会。

---

## 检查清单

### 训练前检查

- [ ] 确认 world_size 和 local_size 配置正确
- [ ] 验证 master_addr/master_port 可连接
- [ ] 确认所有 GPU 时钟频率一致 (避免 straggler)
- [ ] 检查网络带宽 (iperf3 测试)
- [ ] 验证 GPU 拓扑 (nvidia-smi topo -m)
- [ ] CPU 内存足够 (至少 2x GPU 显存)
- [ ] 磁盘 I/O 充足 (checkpoint 快照)

### 训练中监控

- [ ] 每 N 步记录 GPU 利用率
- [ ] 监控 AllReduce 完成时间
- [ ] 跟踪 pipeline bubble 比例
- [ ] 检查内存使用 (无 OOM 风险)
- [ ] 验证压缩 error 在累积 (有 error feedback)
- [ ] 检查损失曲线是否正常下降
- [ ] 確認各 GPU 的吞吐量相近

### 收敛性验证

- [ ] 基线 (无压缩/无分片): 损失达到 L_base
- [ ] DDP: 损失与 baseline 偏差 < 0.1%
- [ ] ZeRO: 损失与 baseline 偏差 < 0.1%
- [ ] Pipeline: 损失与 baseline 偏差 < 0.5%
- [ ] Compression: 损失与 baseline 偏差 < 2.0%

### 性能目标

| 指标 | 良好 | 可接受 | 需优化 |
|------|------|--------|-------|
| 扩展效率 (8→64 GPU) | > 90% | > 80% | < 80% |
| GPU 利用率 | > 95% | > 85% | < 85% |
| 通信占比 | < 5% | < 15% | > 15% |
| 内存使用率 | 70-85% | 60-90% | > 90% 或 < 50% |
| 吞吐量 (samples/s) | + | stable | 下降 > 5% per GPU add |

---

## 快速调优脚本

```bash
#!/bin/bash
# 快速性能测试脚本

echo "=== Mini-DTI Performance Test ==="
echo "World Size: $WORLD_SIZE"
echo "GPU Model: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"

# Warmup
./bin/example_ddp 0 &
for i in {1..3}; do ./bin/example_ddp $i & done; wait

# Measure
for i in {1..5}; do
  echo "--- Run $i ---"
  time ./bin/example_pipeline
done

# Bandwidth test (if NCCL available)
# nccl-tests/build/all_reduce_perf -b 1M -e 256M -f 2 -g 8

echo "=== Test Complete ==="
```

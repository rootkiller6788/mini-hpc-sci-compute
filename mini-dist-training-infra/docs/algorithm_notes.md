# Algorithm Notes -- 分布式训练算法详解

## 目录

1. [Ring AllReduce 算法](#ring-allreduce-算法)
2. [Pipeline 调度算法](#pipeline-调度算法)
3. [ZeRO 通信原语](#zero-通信原语)
4. [梯度压缩算法](#梯度压缩算法)
5. [AllReduce 算法选择策略](#allreduce-算法选择策略)
6. [通信量分析](#通信量分析)
7. [时间复杂度对比](#时间复杂度对比)

---

## Ring AllReduce 算法

### 算法描述

Ring AllReduce 是使用最广泛的分布式梯度同步算法。将 N 个 GPU 组织成逻辑环，
数据被分成 N 个等大小的 chunk。

### 伪代码

```
def ring_allreduce(data, world_size, rank):
    chunk_size = len(data) / world_size
    N = world_size

    # Phase 1: Reduce-Scatter
    for step in range(N - 1):
        send_chunk = (rank - step) % N
        recv_chunk = (rank - step - 1) % N
        send(data[chunk_start:chunk_end], next_rank)
        recv(tmp, prev_rank)
        data[recv_start:recv_end] += tmp

    # Phase 2: All-Gather
    for step in range(N - 1):
        send_chunk = (rank - step + 1) % N
        recv_chunk = (rank - step) % N
        send(data[chunk_start:chunk_end], next_rank)
        recv(tmp, prev_rank)
        data[recv_start:recv_end] = tmp
```

### 正确性证明

在 Reduce-Scatter 第 k 步后，GPU i 的 chunk (i - k - 1) mod N 包含
来自 GPU (i-k-1)...i 的 partial sum。经过 N-1 步后，每个 GPU 的指定 chunk
包含了所有 GPU 的贡献。

### 变体

**1. NCCL Ring (GPU-Direct)**

使用 GPU 间点对点写入，每个 chunk 在发送完成后由接收 GPU 直接 reduce:

```
for chunk in chunks:
    # 发送 chunk 到下一 GPU
    NCCL_Send(chunk, next_gpu)
    # 接收上一 GPU 的 chunk 并 reduce
    NCCL_Recv(tmp_chunk, prev_gpu)
    chunk += tmp_chunk
```

优点: 发送和 reduce 重叠，减少延迟。

**2. 分段 Ring (Segmented Ring)**

将数据按多个 segment 分块，流水线化发送:

```
Segment 0: 发送 -> 接收+reduce -> 发送 -> 接收+reduce -> ...
Segment 1:       发送 -> 接收+reduce -> 发送 -> 接收+reduce -> ...
```

---

## Pipeline 调度算法

### GPipe (Fill-Drain)

最简单的流水线调度。分为两个阶段:

**Fill 阶段 (前向)**:
```
Step 0: S0 F0
Step 1: S0 F1  | S1 F0
Step 2: S0 F2  | S1 F1  | S2 F0
Step 3: S0 F3  | S1 F2  | S2 F1  | S3 F0
```

**Drain 阶段 (反向)**:
```
Step 4: B0 S3  | B1 S2  | B2 S1  | B3 S0
Step 5:        | B0 S2  | B1 S1  | B2 S0
Step 6:        |        | B0 S1  | B1 S0
Step 7:        |        |        | B0 S0
```

气泡计算:
```
total slots = P + m - 1
idle slots  = P - 1 (warmup) + P - 1 (cooldown) - (P - 1) = P - 1
bubble = (P - 1) / (P + m - 1)
```

当 m >> P 时，bubble -> 0.

### 1F1B (One Forward, One Backward)

解决 GPipe 大量激活内存占用问题。在 warmup 后交替执行 F 和 B:

```
Step 0: S0 F0
Step 1: S0 F1  | S1 F0
Step 2: S0 F2  | S1 F1  | S2 F0
Step 3: S0 F3  | S1 F2  | S2 F1  | S3 F0        (warmup 结束)
Step 4: S0 B0  | S1 F3  | S2 F2  | S3 F1         1B+1F
Step 5: S0 B1  | S1 B0  | S2 F3  | S3 F2         1B+1F
Step 6: S0 B2  | S1 B1  | S2 B0  | S3 F3         1B+1F
Step 7: S0 B3  | S1 B2  | S2 B1  | S3 B0         1B+1F
Step 8:          S1 B3  | S2 B2  | S3 B1          drain
Step 9:                  | S2 B3  | S3 B2
Step 10:                         | S3 B3
```

激活值内存: 最多保持 m 个 in-flight 微批次，因此内存 = m * (单批次激活大小)

### Interleaved 1F1B

将每个物理阶段细分为多个虚拟阶段，交替调度不同微批次:

```
物理 GPU0: [Stage0 Chunk0] [Stage0 Chunk1]
物理 GPU1: [Stage1 Chunk0] [Stage1 Chunk1]
```

调度:
```
Step 0: V0 F0
Step 1: V1 F0 | V0 F1
Step 2: V2 F0 | V1 F1 | V0 F2
Step 3: V3 F0 | V2 F1 | V1 F2 | V0 F3
...
```

更多虚拟阶段 = 更小气泡 = 更高 GPU 利用率
代价 = 更多微批次切换开销

### Chimera 调度

双向流水线，从两端同时注入微批次:

```
Forward: → F0 F1 F2 F3 →
                      ← F0 F1 F2 F3 ← (Backward on same path)
```

减少气泡但增加实现复杂度。

### 气泡对比

| 调度 | 气泡公式 | P=4,m=8 气泡 | P=8,m=64 气泡 |
|------|---------|------------|-------------|
| GPipe | (P-1)/(P+m-1) | 27.3% | 9.9% |
| 1F1B | (P-1)/(P+m-1) | 27.3% | 9.9% |
| Interleaved(v=2) | (P/v-1)/(P/v+m-1) | 12.5% | 4.8% |
| Interleaved(v=4) | (P/v-1)/(P/v+m-1) | 0.0% | 2.4% |

注意: Interleaved 气泡随虚拟阶段数 v 减小，接近 GPipe 的 1/v。

---

## ZeRO 通信原语

### Reduce-Scatter

将 distributed reduce 和 scatter 合并为单一操作:

输入: 每个 GPU 有完整梯度 G_i
输出: GPU j 有 partition j 的全局总梯度 ΣG_i

```
def reduce_scatter(data, world_size, rank):
    chunk = len(data) / world_size
    for step in range(world_size - 1):
        partner = (rank + step + 1) % world_size
        send_chunk = (rank - step + world_size) % world_size
        recv_chunk = (rank - step - 1 + world_size) % world_size
        send(data[send_start:send_end], partner)
        recv(tmp, partner)
        reduce(data[recv_start:recv_end], tmp)
    # 现在 GPU rank 拥有 partition rank 的完整 reduce 结果
    return data[rank * chunk : (rank+1) * chunk]
```

通信量: `M * (N-1)/N`

### All-Gather

将分片数据收集到每个 GPU:

输入: GPU j 有数据分片 D_j
输出: 每个 GPU 有完整数据 [D_0, D_1, ..., D_{N-1}]

```
def all_gather(data, world_size, rank):
    chunk = len(data_partition)
    for step in range(world_size - 1):
        send_idx = (rank - step + world_size) % world_size
        recv_idx = (rank - step - 1 + world_size) % world_size
        send(local_data, partner)
        recv(remote_data, partner)
        stored_data[recv_idx * chunk : (recv_idx+1) * chunk] = remote_data
    return stored_data  # 完整数据
```

通信量: `M * (N-1)`

### 组合使用 (ZeRO-2 例子)

```
# 1. Reduce-Scatter 梯度
local_grads = reduce_scatter(gradients, world_size, rank)

# 2. 更新本地 partition 的参数
params[local_partition] = optimizer_update(params[local_partition], local_grads)

# 3. All-Gather 更新后参数 (使所有 GPU 持有完整参数)
params = all_gather(params[local_partition], world_size, rank)
```

---

## 梯度压缩算法

### Top-K Sparsification

只传输幅值最大的 K 个梯度元素:

```
Algorithm:
  1. Sort |g_i| in descending order
  2. Select top K indices and values
  3. Send: {indices[0..K-1], values[0..K-1]}
  4. Accumulate non-communicated gradients locally (error feedback)
```

**错误反馈 (Error Feedback)**:

确保压缩不破坏收敛性:

```
v_t = momentum * v_{t-1} + g_t       # 加入动量
compress(v_t) -> sparse             # 选择 Top-K
e_t = v_t - decompress(sparse)      # 计算压缩误差
v_{t+1} = v_{t+1} + e_t            # 误差累积到下一步
```

误差反馈保证 $\mathbb{E}[\text{compressed}(g)] = g$ (无偏性).

**压缩率**:
```
compression_ratio = grad_size / (K * (sizeof(float) + sizeof(int)))
```

对于 `K/grad_size = 0.001` (0.1%), 压缩率约为 `~1000x`.

### Count-Sketch

将梯度哈希到低维 sketch 向量:

```
Algorithm:
  Sketch[w][d] = 0 for all w,d
  for each (i, g_i):
    for d in 0..depth-1:
      h = hash_d(i) % width
      sign = sign_hash_d(i)  # +/- 1
      Sketch[h][d] += sign * g_i

  Decompress:
    for each i:
      g_hat_i = median_d(Sketch[hash_d(i) % width][d] * sign_hash_d(i))
```

空间复杂度: O(width * depth)，与原始维度无关。

### 1-bit SGD

最简单的极端压缩:

```
压缩:
  scale = mean(|g_i|)           # 标量缩放因子
  bit_i = sign(g_i)              # 1 bit per element (0 或 1)

解压:
  g_hat_i = scale * (2*bit_i - 1)

压缩比: 32x (FP32 -> 1 bit + float scale)
```

需要错误反馈来保证收敛:
```
e_t += g_t - scale_t * sign(g_t + e_{t-1})
```

### QSGD (Quantized SGD)

随机量化到有限 level 集:

```
Algorithm:
  ||g|| = norm(g)
  for each i:
    # 映射 [0, s] 到 level 0..s
    q_i = quantize_stochastic(|g_i| / ||g||)
    sign_i = sign(g_i)

  发送: ||g|| (float), {q_i, sign_i} (uint8 each)

  Decompress:
    g_hat_i = sign_i * ||g|| * q_i / s
```

**层级数选择**:

| s | bits/element | 压缩比 | 近似误差 |
|---|-------------|--------|---------|
| 1 | 2 (sign+{0,1}) | 16x | O(1/s) |
| 15 | 5 | 6.4x | O(1/s) |
| 255 | 9 (uint8+sign) | 3.6x | O(1/s) |

误差界: `E[||g_hat - g||^2] <= min(d/s, sqrt(d)/s) * ||g||^2`

### PowerSGD

将梯度矩阵分解为低秩近似 `P @ Q`:

```
Algorithm:
  G is m×n gradient matrix
  1. Initialize Q randomly (n×r)
  2. for iter in 1..T:
     P = G @ Q    (m×r)
     Q = G^T @ P  (n×r)
     Orthogonalize(Q)
  # 只传输 P 和 Q
  3. Compressed gradient = P @ Q^T

  Compression ratio: mn / (r(m+n))
  For m=n=1024, r=4: ratio ≈ 1024²/(4*2048) = 128x
```

**Memory required**: O(r * (m + n)) instead of O(mn).

**Error Feedback for PowerSGD**:

```
e_t = G_t - decompress(compress(G_t + e_{t-1}))
G_compressed_t = compress(G_t + e_{t-1})
```

### Deep Gradient Compression (DGC)

结合多种技术:

1. **Momentum correction**: 动量更新 `v_t = β*v_{t-1} + g_t`
2. **Local gradient clipping**: 在压缩前 clip 本地梯度
3. **Momentum factor masking**: 只对 `|v_i| > threshold` 的元素压缩
4. **Warm-up training**: 前 W 步不压缩 (4, 8, 12, 16 轮)

```
组合流程:
  g_t = compute_gradient()
  v_t = momentum * v_{t-1} + g_t       # 动量

  if step < warmup_steps:
    allreduce(v_t)                      # 不压缩，warmup
  else:
    mask = |v_t| > threshold            # 掩码屏蔽
    v_masked = v_t * mask               # 仅保留大梯度
    sparse = topk(v_masked)             # Top-K
    sparse_indices = compress(sparse)   # 索引编码
    allreduce(sparse_indices)           # 通信压缩后数据
```

实验显示 DGC 在 ImageNet 上获得 600x 压缩率，精度损失 <0.1%。

---

## AllReduce 算法选择策略

### 决策树

```
                  [tensor_size_bytes]
                        |
          +-------------+-------------+
          |             |             |
    size <= 4KB    4KB < size     size > 1MB
          |        <= 1MB             |
        TREE      HALVING-       [intra_node?]
                  DOUBLING       /           \
                               YES          NO
                                |            |
                           NCCL RING      RING +
                                          HIERARCHICAL
```

### 各算法复杂度

| 算法 | 延迟步数 | 每步数据量 | 总通信量 | 适合大小 |
|------|--------|----------|---------|---------|
| Tree | 2*log2(N) | M | 2M*log2(N) | < 4KB |
| Halving-Doubling | 2*log2(N) | varies | 2M | 4KB-128KB |
| Ring | 2*(N-1) | M/N | 2M*(N-1)/N | 128KB-256MB |
| NCCL Ring | 2*(N-1) | segmented | 2M*(N-1)/N | > 1MB (intra) |
| Hierarchical | varies | varies | optimized | > 128MB |

### Auto-tuning 实现

```c
AllReduceAlgorithm allreduce_select_by_size(int num_bytes, bool intra_node) {
    if (num_bytes <= 4096)     return ALLREDUCE_ALGO_TREE;
    if (num_bytes <= 131072)  return ALLREDUCE_ALGO_HALVING_DOUBLING;
    if (num_bytes <= 1048576) return ALLREDUCE_ALGO_RING;
    if (intra_node)            return ALLREDUCE_ALGO_NCCL_RING;
    return ALLREDUCE_ALGO_HIERARCHICAL;
}
```

---

## 通信量分析

### DDP

每个 GPU 全量梯度 AllReduce:
- Reduce-Scatter: M * (N-1)/N elements
- All-Gather: M * (N-1)/N elements
- Total: 2M * (N-1)/N elements per GPU

### Pipeline Parallel

每个 stage 之间的 point-to-point 通信:
- Forward: 传递激活值 (A × micro_batch_size / stage)
- Backward: 传递梯度 (与激活值大小相同)
- Total: 2 × activations × num_micro_batches

### ZeRO-2

- Reduce-Scatter: M * (N-1)/N
- All-Gather (参数): M * (N-1)/N
- Total: 2M * (N-1)/N ≈ 同 DDP

### ZeRO-3

- All-Gather (参数获取): M * (N-1)/N
- Reduce-Scatter (梯度): M * (N-1)/N
- 额外 All-Gather (更新): M * (N-1)/N
- Total: 3M * (N-1)/N ≈ 1.5× DDP

---

## 时间复杂度对比

设模型大小 M，GPU 数 N，网络带宽 β，延迟 α，MAC 算力 C:

| 方案 | 计算时间 | 通信时间 | 通信/计算比 |
|------|---------|---------|-----------|
| DDP | M/C | 2M*(N-1)/Nβ | 2C*(N-1)/Nβ |
| Pipeline | M/NC | 2A/β (per stage) | 2AC/Nβ |
| ZeRO-2 | M/C | 2M*(N-1)/Nβ | 2C*(N-1)/Nβ |
| ZeRO-3 | M/C | 3M*(N-1)/Nβ | 3C*(N-1)/Nβ |

**扩展效率**:
```
E(N) = T_1 / (N * T_N)
     = 1 / (1 + T_comm * N / T_comp)
```

当 `T_comm << T_comp/N` 时，扩展效率接近 100%。

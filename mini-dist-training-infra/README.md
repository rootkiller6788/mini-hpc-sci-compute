# mini-dist-training-infra -- 分布式训练基础设施 (C 语言实现)

A portable C99 implementation of modern distributed training infrastructure
for deep learning. Implements DDP, pipeline parallelism, FSDP/ZeRO, gradient
compression, and AllReduce optimizations in pure C.

## Overview

This project provides the core communication and scheduling primitives used
in large-scale distributed training without external dependencies.
Each module can be studied, tested, and integrated independently.

### Directory Structure

```
mini-dist-training-infra/
├── include/                  # Header files
│   ├── ddp_data_parallel.h   # Distributed Data Parallel
│   ├── model_pipeline.h      # Model/Pipeline Parallel
│   ├── fsdp_zeRO.h           # FSDP / ZeRO (Stages 0-3)
│   ├── gradient_compression.h # Gradient Compression
│   └── allreduce_opt.h       # AllReduce Optimization
├── src/                      # Implementation sources
│   ├── ddp_data_parallel.c
│   ├── model_pipeline.c
│   ├── fsdp_zeRO.c
│   ├── gradient_compression.c
│   └── allreduce_opt.c
├── examples/                 # Runnable examples
│   ├── example_ddp.c
│   ├── example_pipeline.c
│   └── example_fsdp.c
├── demo/                     # Detailed demo READMEs
│   ├── README_ddp.md
│   └── README_fsdp.md
├── docs/                     # Technical documentation
│   ├── algorithm_notes.md
│   └── performance_tuning.md
├── Makefile
└── README.md
```

## Modules

### 1. DDP -- Distributed Data Parallel (`ddp_data_parallel.h`)

Each GPU holds a full model replica. Forward pass runs independently on each
GPU. Backward pass computes local gradients, then an AllReduce operation
(ring-based) averages gradients across all workers. After AllReduce, every
GPU has identical averaged gradients and can perform an identical optimizer
step (SGD, Adam, etc.).

**Key features:**
- Ring AllReduce for gradient averaging
- Gradient bucketing to overlap communication and computation
- Parameter broadcast at initialization
- Bucket manager with deferred allreduce scheduling
- Bubble overhead estimation

**API:**
- `ddp_init()` -- Initialize DDP context
- `ddp_broadcast_parameters()` -- Sync initial params from master
- `ddp_forward()` / `ddp_backward()` -- Forward/backward pass
- `ddp_allreduce_gradients()` -- Synchronous gradient allreduce
- `ddp_optimizer_step()` -- Apply SGD update
- `ddp_get_bubble_overhead()` -- Theoretical bubble

### 2. Model/Pipeline Parallel (`model_pipeline.h`)

The model is split across GPUs with each GPU owning consecutive layers.
Micro-batches flow through the pipeline using various scheduling strategies
to minimize pipeline bubble.

**Key features:**
- GPipe schedule: fill phase (forward injection) followed by drain phase
  (backward flow)
- 1F1B schedule: alternates one forward / one backward after warmup
- Interleaved 1F1B: virtual stages interleave different micro-batches
- Pipeline bubble formula: `bubble = (P-1)/(P+m-1)`
- Activation checkpointing at stage boundaries
- Send/recv primitives for activation and gradient passing

**API:**
- `pipeline_init()` -- Initialize pipeline context
- `pipeline_gpipe_schedule()` -- Execute GPipe fill-drain
- `pipeline_1f1b_schedule()` -- Execute 1F1B schedule
- `pipeline_interleaved_schedule()` -- Execute interleaved schedule
- `pipeline_calculate_bubble_overhead()` -- Theoretical bubble
- `pipeline_checkpoint_activation()` / `pipeline_recompute_activation()`

### 3. FSDP / ZeRO (`fsdp_zeRO.h`)

Implements the ZeRO optimization levels 0-3:

| Stage | Description | Memory Saved |
|-------|-------------|-------------|
| ZeRO-0 | Baseline: no partitioning | 0% |
| ZeRO-1 | Optimizer state partition (Adam M+V per partition) | ~75% of optimizer memory |
| ZeRO-2 | Gradient partition (reduce-scatter -> update -> all-gather) | + gradient memory |
| ZeRO-3 | Parameter partition (fetch on demand, release after use) | + parameter memory |

**Key features:**
- FSDP unit: wraps a set of layers, flattens parameters
- Reduce-scatter / All-gather primitives
- Parameter fetch/release life cycle for ZeRO-3
- Communication-computation overlap with CUDA-style streams
- Prefetch queue with configurable depth
- Gradient norm clipping across partitions
- Checkpoint save/load

### 4. Gradient Compression (`gradient_compression.h`)

Reduces communication volume by compressing gradients before transmission.

**Algorithms implemented:**
- **Top-K sparsification**: Send K largest gradients (by magnitude),
  accumulate small gradients locally with error feedback
- **Random sketch (Count-Sketch)**: Hash-based low-dimensional projection
- **1-bit SGD**: Sign-based compression
- **QSGD**: Randomized quantization with optimal level selection
- **PowerSGD**: Low-rank approximation (P * Q decomposition)
- **Deep Gradient Compression (DGC)**: Momentum correction, local gradient
  clipping, momentum factor masking, warm-up training

### 5. AllReduce Optimization (`allreduce_opt.h`)

Multiple AllReduce algorithms with auto-tuning selection by tensor size.

**Algorithms:**
- **Ring**: Point-to-point ring, scales well with large data
- **Recursive Halving-Doubling**: Logarithmic steps for medium data
- **Tree**: Binary tree reduce + broadcast for small data
- **NCCL Ring**: GPU-direct ring using NVLink/PCIe, chunked reduce
- **Hierarchical**: Intra-node (NVLink/SHM) + inter-node (IB/ethernet)
- **Fusion**: Batching small tensors into a single large allreduce

**Auto-tuning:**
- `<= 4KB`: Tree algorithm
- `4KB - 128KB`: Halving-doubling
- `128KB - 1MB`: Ring
- `1MB - 128MB`: NCCL ring (intra-node) / Ring (inter-node)
- `> 128MB`: Hierarchical

## Building

```bash
# Build library and all examples
make all

# Build only the static library
make build_lib

# Build only examples
make examples

# Clean build artifacts
make clean
```

Outputs are placed in the `bin/` directory:
- `bin/libmini_dti.a` -- Static library
- `bin/example_ddp` -- DDP training example
- `bin/example_pipeline` -- Pipeline parallel example
- `bin/example_fsdp` -- FSDP/ZeRO example

## Running Examples

```bash
# DDP example (requires MPI or simulated world)
./bin/example_ddp [rank]

# Pipeline parallel demo
./bin/example_pipeline

# FSDP/ZeRO multi-stage demo
./bin/example_fsdp
```

## Code Conventions

- **C99 standard** with `<stdbool.h>` included in all headers
- **`#ifndef` include guards**: `MINI_MODULE_NAME_H` pattern
- **snake_case** for functions and variables
- **PascalCase** for struct and enum type names
- **UPPER_SNAKE_CASE** for macros and enum values
- No external dependencies beyond the C standard library and `libm`
- All modules use `bool` return types with error handling via return values
- `_init()`, `_free()` lifecycle for every context struct

## Implementation Notes

This is a conceptual reference implementation. Communication primitives
(send/recv) are stubbed for study and prototyping. For production use:

1. Replace stubbed send/recv with MPI or NCCL
2. Add CUDA kernel launches for GPU computation
3. Implement proper stream synchronization for overlap
4. Add error checking with return codes
5. Use RDMA-capable transports for inter-node communication

## License

MIT License -- See LICENSE file for details. (Educational reference implementation)

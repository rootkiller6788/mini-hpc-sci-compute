# mini-mpi-lab — MPI实验室 (C 语言实现)

A C99 educational framework that simulates MPI (Message Passing Interface)
concepts within a single OS process. Designed for learning and experimentation
with distributed-memory parallel programming patterns.

## Features

- **Point-to-Point Communication**: blocking (Send/Recv), non-blocking
  (Isend/Irecv/Wait), buffered/synchronous/ready modes, probe, deadlock
  detection via Wait-For Graph analysis
- **Collective Communication**: Barrier (linear/tree/dissemination/ring),
  Broadcast (flat/binomial/scatter+allgather), Reduce, Allreduce
  (recursive-doubling/ring/Rabenseifner), Allgather, Scatter, Gather,
  ReduceScatter, Alltoall, Scan, Exscan
- **Communicator Management**: groups, splits, Cartesian topologies (2D grid),
  graph topologies, intercommunicators, neighbor collectives
- **Datatype System**: basic types, contiguous/vector/indexed/struct derived
  types, subarray, pack/unpack serialization, type commit/free
- **Parallel I/O**: file open/close, explicit offset I/O, shared file pointer,
  file views, collective vs independent I/O, striping hints, benchmarking
  framework (MPI-IO vs POSIX)
- **Cost Model Analysis**: alpha-beta model with f(P) and g(P) functions for
  each collective algorithm

## Directory Structure

```
mini-mpi-lab/
├── include/
│   ├── mpi_point_to_point.h   # P2P communication API
│   ├── mpi_collectives.h      # Collective operations API
│   ├── mpi_communicator.h     # Communicator & topology API
│   ├── mpi_datatype.h         # Datatype system API
│   └── mpi_parallel_io.h      # Parallel I/O API
├── src/
│   ├── mpi_point_to_point.c   # (400+ lines) P2P implementation
│   ├── mpi_collectives.c      # (550+ lines) Collectives implementation
│   ├── mpi_communicator.c     # (550+ lines) Communicator implementation
│   ├── mpi_datatype.c         # (350+ lines) Datatype implementation
│   └── mpi_parallel_io.c      # (300+ lines) Parallel I/O implementation
├── examples/
│   ├── 01_hello_mpi.c         # Hello World
│   ├── 02_pingpong.c          # Ping-pong latency/bandwidth test
│   └── 03_reduce.c            # Reduce + Allreduce + cost model
├── demo/
│   ├── demo_point_to_point.c  # (250+ lines) 9 P2P demos
│   └── demo_collectives.c     # (250+ lines) 12 collective demos
├── docs/
│   ├── mpi_core_guide.txt     # Core MPI concepts guide
│   └── mpi_io_guide.txt       # Parallel I/O concepts guide
├── Makefile
└── README.md
```

## Build

```
make          # build library + examples + demos
make lib      # build static library (bin/libmpi.a)
make examples # build example programs
make demo     # build demo programs
make clean    # remove build artifacts
make help     # show targets and variables
```

## Run

```
./bin/01_hello_mpi
./bin/02_pingpong
./bin/03_reduce
./bin/demo_demo_point_to_point
./bin/demo_demo_collectives
```

## Quick Start

```c
#include "mpi_point_to_point.h"

int main(int argc, char *argv[]) {
    mpi_init(&argc, &argv);
    int rank, size;
    mpi_comm_rank(MPI_COMM_WORLD, &rank);
    mpi_comm_size(MPI_COMM_WORLD, &size);
    printf("Rank %d of %d\n", rank, size);
    mpi_barrier(MPI_COMM_WORLD);
    mpi_finalize();
    return 0;
}
```

## Conventions

- **C99** standard
- `snake_case` for functions and variables
- `PascalCase` for type/struct names (MpiStatus, MpiFile, MpiTypeInfo)
- `UPPER_SNAKE_CASE` for macros and constants
- `#ifndef` header guards with `_H` suffix
- `#include <stdbool.h>` throughout

## License

Educational use. MIT.

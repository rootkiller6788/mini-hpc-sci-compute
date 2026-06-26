CC      = gcc
CFLAGS  = -std=c99 -O3 -Wall -Wextra -pedantic -march=native -fopenmp
AR      = ar
ARFLAGS = rcs

SRCS = blas_ops.c lapack_decomp.c sparse_matrix.c iterative_solvers.c eigen_solver.c
OBJS = $(SRCS:.c=.o)

EXAMPLES = example01_basic_ops example02_linear_system example03_sparse_iterative
DEMOS    = demo01_performance demo02_eigen_svd

LIB = libminila.a
INC = -I.

.PHONY: all clean examples demos

all: $(LIB)

$(LIB): $(OBJS)
	$(AR) $(ARFLAGS) $@ $^

%.o: %.c
	$(CC) $(CFLAGS) $(INC) -c $< -o $@

examples: $(LIB) $(EXAMPLES)

demos: $(LIB) $(DEMOS)

example01_basic_ops: example01_basic_ops.c $(LIB)
	$(CC) $(CFLAGS) $(INC) $< -L. -lminila -o $@

example02_linear_system: example02_linear_system.c $(LIB)
	$(CC) $(CFLAGS) $(INC) $< -L. -lminila -o $@

example03_sparse_iterative: example03_sparse_iterative.c $(LIB)
	$(CC) $(CFLAGS) $(INC) $< -L. -lminila -o $@

demo01_performance: demo01_performance.c $(LIB)
	$(CC) $(CFLAGS) $(INC) $< -L. -lminila -o $@

demo02_eigen_svd: demo02_eigen_svd.c $(LIB)
	$(CC) $(CFLAGS) $(INC) $< -L. -lminila -o $@

clean:
	del /f $(OBJS) $(LIB) $(EXAMPLES:=.exe) $(DEMOS:=.exe) 2>nul || rm -f $(OBJS) $(LIB) $(EXAMPLES) $(DEMOS)

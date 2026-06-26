CC       = nvcc
CFLAGS   = -std=c99 -O3 -arch=sm_60 -Xcompiler -Wall -Xcompiler -Wextra -Iinclude
LDFLAGS  = -lcudart -lcuda
AR       = ar
ARFLAGS  = rcs

SRCDIR   = src
INCDIR   = include
LIBNAME  = libminicuda.a

HEADERS  = $(INCDIR)/cuda_kernel_exec.h $(INCDIR)/cuda_mem_model.h \
           $(INCDIR)/cuda_stream_event.h $(INCDIR)/cuda_coop_group.h \
           $(INCDIR)/nvlink_mpi.h

SOURCES  = $(SRCDIR)/cuda_kernel_exec.c $(SRCDIR)/cuda_mem_model.c \
           $(SRCDIR)/cuda_stream_event.c $(SRCDIR)/cuda_coop_group.c \
           $(SRCDIR)/nvlink_mpi.c

OBJS     = cuda_kernel_exec.o cuda_mem_model.o cuda_stream_event.o \
           cuda_coop_group.o nvlink_mpi.o

EXAMPLES = example_vec_add example_mat_mul example_stream_overlap
DEMOS    = demo_nbody demo_reduction
TESTPROG = test_all

.PHONY: all lib examples demos test clean

all: lib examples demos test

lib: $(LIBNAME)

$(LIBNAME): $(OBJS)
	$(AR) $(ARFLAGS) $@ $^

cuda_kernel_exec.o: $(SRCDIR)/cuda_kernel_exec.c $(HEADERS)
	$(CC) $(CFLAGS) -c $< -o $@

cuda_mem_model.o: $(SRCDIR)/cuda_mem_model.c $(HEADERS)
	$(CC) $(CFLAGS) -c $< -o $@

cuda_stream_event.o: $(SRCDIR)/cuda_stream_event.c $(HEADERS)
	$(CC) $(CFLAGS) -c $< -o $@

cuda_coop_group.o: $(SRCDIR)/cuda_coop_group.c $(HEADERS)
	$(CC) $(CFLAGS) -c $< -o $@

nvlink_mpi.o: $(SRCDIR)/nvlink_mpi.c $(HEADERS)
	$(CC) $(CFLAGS) -c $< -o $@

examples: $(EXAMPLES)

demos: $(DEMOS)

test: $(TESTPROG)
	./$(TESTPROG)

$(TESTPROG): tests/test_all.c $(LIBNAME) $(HEADERS)
	$(CC) $(CFLAGS) $< -L. -lminicuda $(LDFLAGS) -o $@

example_vec_add: examples/example_vec_add.c $(LIBNAME) $(HEADERS)
	$(CC) $(CFLAGS) $< -L. -lminicuda $(LDFLAGS) -o $@

example_mat_mul: examples/example_mat_mul.c $(LIBNAME) $(HEADERS)
	$(CC) $(CFLAGS) $< -L. -lminicuda $(LDFLAGS) -o $@

example_stream_overlap: examples/example_stream_overlap.c $(LIBNAME) $(HEADERS)
	$(CC) $(CFLAGS) $< -L. -lminicuda $(LDFLAGS) -o $@

demo_nbody: examples/demo_nbody.c $(LIBNAME) $(HEADERS)
	$(CC) $(CFLAGS) $< -L. -lminicuda $(LDFLAGS) -o $@

demo_reduction: examples/demo_reduction.c $(LIBNAME) $(HEADERS)
	$(CC) $(CFLAGS) $< -L. -lminicuda $(LDFLAGS) -o $@

clean:
	del /Q $(OBJS) $(LIBNAME) $(EXAMPLES:=-=.exe) $(DEMOS:=-=.exe) $(TESTPROG:=.exe) 2>nul || rm -f $(OBJS) $(LIBNAME) $(EXAMPLES) $(DEMOS) $(TESTPROG)

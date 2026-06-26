CC       = nvcc
CFLAGS   = -std=c99 -O3 -arch=sm_60 -Xcompiler -Wall -Xcompiler -Wextra
LDFLAGS  = -lcudart -lcuda
AR       = ar
ARFLAGS  = rcs

SRCDIR   = .
LIBNAME  = libminicuda.a

HEADERS  = cuda_kernel_exec.h cuda_mem_model.h cuda_stream_event.h \
           cuda_coop_group.h nvlink_mpi.h

SOURCES  = cuda_kernel_exec.c cuda_mem_model.c cuda_stream_event.c \
           cuda_coop_group.c nvlink_mpi.c

EXAMPLES = example_vec_add example_mat_mul example_stream_overlap
DEMOS    = demo_nbody demo_reduction

OBJS     = $(SOURCES:.c=.o)

.PHONY: all lib examples demos clean

all: lib examples demos

lib: $(LIBNAME)

$(LIBNAME): $(OBJS)
	$(AR) $(ARFLAGS) $@ $^

%.o: %.c $(HEADERS)
	$(CC) $(CFLAGS) -c $< -o $@

examples: $(EXAMPLES)

demos: $(DEMOS)

example_vec_add: example_vec_add.c $(LIBNAME) $(HEADERS)
	$(CC) $(CFLAGS) $< -L. -lminicuda $(LDFLAGS) -o $@

example_mat_mul: example_mat_mul.c $(LIBNAME) $(HEADERS)
	$(CC) $(CFLAGS) $< -L. -lminicuda $(LDFLAGS) -o $@

example_stream_overlap: example_stream_overlap.c $(LIBNAME) $(HEADERS)
	$(CC) $(CFLAGS) $< -L. -lminicuda $(LDFLAGS) -o $@

demo_nbody: demo_nbody.c $(LIBNAME) $(HEADERS)
	$(CC) $(CFLAGS) $< -L. -lminicuda $(LDFLAGS) -o $@

demo_reduction: demo_reduction.c $(LIBNAME) $(HEADERS)
	$(CC) $(CFLAGS) $< -L. -lminicuda $(LDFLAGS) -o $@

clean:
	del /Q $(OBJS) $(LIBNAME) $(EXAMPLES:=-=.exe) $(DEMOS:=-=.exe) 2>nul || rm -f $(OBJS) $(LIBNAME) $(EXAMPLES) $(DEMOS)

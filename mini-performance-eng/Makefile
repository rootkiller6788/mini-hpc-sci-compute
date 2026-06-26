CC       = gcc
CFLAGS   = -std=c99 -O3 -march=native -Wall -Wextra -pedantic -fopenmp -I include
LDFLAGS  = -lm

SRCDIR   = src
INCDIR   = include
TESTDIR  = tests
EXDIR    = examples

SRCS     = $(SRCDIR)/roofline_model.c $(SRCDIR)/cache_blocking.c \
           $(SRCDIR)/vectorization_opt.c $(SRCDIR)/loop_transform.c \
           $(SRCDIR)/memory_prefetch.c $(SRCDIR)/perf_model.c \
           $(SRCDIR)/stencil_compute.c $(SRCDIR)/sparse_ops.c
OBJS     = $(SRCS:.c=.o)

EXAMPLES = example_roofline example_cache example_vectorize \
           example_stencil example_sparse
DEMOS    = demo_roofline demo_optimization

TESTS    = test_all

.PHONY: all clean examples demos test

all: examples demos

examples: $(EXAMPLES)

demos: $(DEMOS)

test: $(TESTS)
	@echo "Running tests..."
	./$(TESTS)
	@echo "All tests passed!"

$(OBJS): $(SRCDIR)/%.o: $(SRCDIR)/%.c $(INCDIR)/%.h
	$(CC) $(CFLAGS) -c $< -o $@

# --- Examples ---

example_roofline: $(EXDIR)/example_roofline.c $(SRCDIR)/roofline_model.o
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

example_cache: $(EXDIR)/example_cache.c $(SRCDIR)/cache_blocking.o $(SRCDIR)/vectorization_opt.o
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

example_vectorize: $(EXDIR)/example_vectorize.c $(SRCDIR)/vectorization_opt.o $(SRCDIR)/loop_transform.o
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

example_stencil: $(EXDIR)/example_stencil.c $(SRCDIR)/stencil_compute.o
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

example_sparse: $(EXDIR)/example_sparse.c $(SRCDIR)/sparse_ops.o
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

# --- Demos ---

demo_roofline: $(EXDIR)/demo_roofline.c $(SRCDIR)/roofline_model.o $(SRCDIR)/cache_blocking.o \
               $(SRCDIR)/vectorization_opt.o $(SRCDIR)/loop_transform.o $(SRCDIR)/memory_prefetch.o \
               $(SRCDIR)/perf_model.o $(SRCDIR)/stencil_compute.o $(SRCDIR)/sparse_ops.o
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

demo_optimization: $(EXDIR)/demo_optimization.c $(SRCDIR)/roofline_model.o $(SRCDIR)/cache_blocking.o \
                   $(SRCDIR)/vectorization_opt.o $(SRCDIR)/loop_transform.o $(SRCDIR)/memory_prefetch.o \
                   $(SRCDIR)/perf_model.o $(SRCDIR)/stencil_compute.o $(SRCDIR)/sparse_ops.o
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

# --- Tests ---

test_all: $(TESTDIR)/test_all.c $(OBJS)
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

# --- Clean ---

clean:
	rm -f src/*.o
	rm -f *.exe
	rm -f test_all.exe

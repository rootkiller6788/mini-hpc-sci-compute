CC       = gcc
CFLAGS   = -std=c99 -O3 -march=native -Wall -Wextra -pedantic -fopenmp
LDFLAGS  = -lm

SRCS     = roofline_model.c cache_blocking.c vectorization_opt.c loop_transform.c memory_prefetch.c
OBJS     = $(SRCS:.c=.o)

EXAMPLES = example_roofline example_cache example_vectorize
DEMOS    = demo_roofline demo_optimization

.PHONY: all clean examples demos

all: examples demos

examples: $(EXAMPLES)

demos: $(DEMOS)

$(OBJS): %.o: %.c %.h
	$(CC) $(CFLAGS) -c $< -o $@

example_roofline: example_roofline.c roofline_model.o
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

example_cache: example_cache.c cache_blocking.o vectorization_opt.o
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

example_vectorize: example_vectorize.c vectorization_opt.o loop_transform.o
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

demo_roofline: demo_roofline.c roofline_model.o cache_blocking.o vectorization_opt.o loop_transform.o memory_prefetch.o
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

demo_optimization: demo_optimization.c roofline_model.o cache_blocking.o vectorization_opt.o loop_transform.o memory_prefetch.o
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

clean:
	del /f /q *.o 2>nul
	del /f /q example_roofline.exe example_cache.exe example_vectorize.exe 2>nul
	del /f /q demo_roofline.exe demo_optimization.exe 2>nul

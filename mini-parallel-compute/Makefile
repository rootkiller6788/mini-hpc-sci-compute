CC       = gcc
CFLAGS   = -std=c99 -Wall -Wextra -O2 -fno-strict-aliasing -pthread
LDFLAGS  = -pthread -lm
AR       = ar

VPATH    = src:include

SRCS     = data_task_parallel.c loop_parallel.c fork_join_model.c \
           amdahl_gustafson.c c10k_patterns.c barrier_sync.c \
           lock_free_ds.c coherence_model.c roofline_model.c
HDRS     = data_task_parallel.h loop_parallel.h fork_join_model.h \
           amdahl_gustafson.h c10k_patterns.h barrier_sync.h \
           lock_free_ds.h coherence_model.h roofline_model.h
OBJS     = $(SRCS:.c=.o)

EXAMPLES = example_data_parallel example_loop_parallel example_fork_join
DEMOS    = demo_amdahl demo_c10k
TESTS    = test_all

.PHONY: all clean test examples demos

all: libparallel.a examples demos

libparallel.a: $(OBJS)
	$(AR) rcs $@ $^

%.o: %.c
	$(CC) $(CFLAGS) -Iinclude -c -o $@ $<

test: $(TESTS)
	./test_all

test_all: tests/test_all.c libparallel.a
	$(CC) $(CFLAGS) -Iinclude -o $@ $< -L. -lparallel $(LDFLAGS)

example_data_parallel: examples/example_data_parallel.c libparallel.a
	$(CC) $(CFLAGS) -Iinclude -o $@ $< -L. -lparallel $(LDFLAGS)

example_loop_parallel: examples/example_loop_parallel.c libparallel.a
	$(CC) $(CFLAGS) -Iinclude -o $@ $< -L. -lparallel $(LDFLAGS)

example_fork_join: examples/example_fork_join.c libparallel.a
	$(CC) $(CFLAGS) -Iinclude -o $@ $< -L. -lparallel $(LDFLAGS)

demo_amdahl: examples/demo_amdahl.c libparallel.a
	$(CC) $(CFLAGS) -Iinclude -o $@ $< -L. -lparallel $(LDFLAGS)

demo_c10k: examples/demo_c10k.c libparallel.a
	$(CC) $(CFLAGS) -Iinclude -o $@ $< -L. -lparallel $(LDFLAGS)

examples: $(EXAMPLES)

demos: $(DEMOS)

clean:
	del /f *.o *.a *.exe test_all.exe 2>nul || rm -f *.o *.a $(EXAMPLES) $(DEMOS) test_all

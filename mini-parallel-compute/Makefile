CC       = gcc
CFLAGS   = -std=c99 -Wall -Wextra -O2 -pthread
LDFLAGS  = -pthread -lm

SRCS     = data_task_parallel.c loop_parallel.c fork_join_model.c amdahl_gustafson.c c10k_patterns.c
HDRS     = data_task_parallel.h loop_parallel.h fork_join_model.h amdahl_gustafson.h c10k_patterns.h
OBJS     = $(SRCS:.c=.o)

EXAMPLES = example_data_parallel example_loop_parallel example_fork_join
DEMOS    = demo_amdahl demo_c10k

.PHONY: all clean examples demos

all: libparallel.a examples demos

libparallel.a: $(OBJS)
	$(AR) rcs $@ $^

%.o: %.c $(HDRS)
	$(CC) $(CFLAGS) -c -o $@ $<

example_data_parallel: example_data_parallel.c libparallel.a
	$(CC) $(CFLAGS) -o $@ $< -L. -lparallel $(LDFLAGS)

example_loop_parallel: example_loop_parallel.c libparallel.a
	$(CC) $(CFLAGS) -o $@ $< -L. -lparallel $(LDFLAGS)

example_fork_join: example_fork_join.c libparallel.a
	$(CC) $(CFLAGS) -o $@ $< -L. -lparallel $(LDFLAGS)

demo_amdahl: demo_amdahl.c libparallel.a
	$(CC) $(CFLAGS) -o $@ $< -L. -lparallel $(LDFLAGS)

demo_c10k: demo_c10k.c libparallel.a
	$(CC) $(CFLAGS) -o $@ $< -L. -lparallel $(LDFLAGS)

examples: $(EXAMPLES)

demos: $(DEMOS)

clean:
	del /f *.o *.a *.exe 2>nul || rm -f *.o *.a $(EXAMPLES) $(DEMOS)

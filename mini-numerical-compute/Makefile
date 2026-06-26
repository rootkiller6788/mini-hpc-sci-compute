CC      = gcc
CFLAGS  = -std=c99 -O2 -Wall -Wextra -pedantic -Iinclude
LDFLAGS = -lm

SRCS = src/ode_solver.c src/pde_solver.c src/fft_core.c src/monte_carlo_mc.c src/opt_root.c src/linalg.c src/num_integrate.c src/interp_approx.c
OBJS = $(SRCS:.c=.o)

EXAMPLES = example_ode example_fft example_monte_carlo
DEMOS    = demo_pde_poisson demo_opt

TEST_SRC = tests/test_all.c
TEST_BIN = test_all

all: $(EXAMPLES) $(DEMOS)

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

example_ode: examples/example_ode.c src/ode_solver.o
	$(CC) $(CFLAGS) -Iinclude $^ $(LDFLAGS) -o $@

example_fft: examples/example_fft.c src/fft_core.o
	$(CC) $(CFLAGS) -Iinclude $^ $(LDFLAGS) -o $@

example_monte_carlo: examples/example_monte_carlo.c src/monte_carlo_mc.o
	$(CC) $(CFLAGS) -Iinclude $^ $(LDFLAGS) -o $@

demo_pde_poisson: examples/demo_pde_poisson.c src/pde_solver.o
	$(CC) $(CFLAGS) -Iinclude $^ $(LDFLAGS) -o $@

demo_opt: examples/demo_opt.c src/opt_root.o src/linalg.o
	$(CC) $(CFLAGS) -Iinclude $^ $(LDFLAGS) -o $@

test: $(OBJS)
	$(CC) $(CFLAGS) -Iinclude $(TEST_SRC) $(OBJS) $(LDFLAGS) -o $(TEST_BIN)
	./$(TEST_BIN)

test-compile: $(OBJS)
	$(CC) $(CFLAGS) -Iinclude $(TEST_SRC) $(OBJS) $(LDFLAGS) -o $(TEST_BIN)
	@echo "Test binary compiled successfully."

run: all
	@echo "=== ODE Example ===" && ./example_ode
	@echo "=== FFT Example ===" && ./example_fft
	@echo "=== Monte Carlo Example ===" && ./example_monte_carlo
	@echo "=== PDE Poisson Demo ===" && ./demo_pde_poisson
	@echo "=== Optimization Demo ===" && ./demo_opt

clean:
	rm -f $(OBJS) $(EXAMPLES) $(DEMOS) $(TEST_BIN)
	rm -f src/*.o

.PHONY: all run clean test test-compile

CC      = gcc
CFLAGS  = -std=c99 -O2 -Wall -Wextra -pedantic
LDFLAGS = -lm

SRCS = ode_solver.c pde_solver.c fft_core.c monte_carlo_mc.c opt_root.c
OBJS = $(SRCS:.c=.o)

EXAMPLES = example_ode example_fft example_monte_carlo
DEMOS    = demo_pde_poisson demo_opt

all: $(EXAMPLES) $(DEMOS)

$(OBJS): %.o: %.c %.h
	$(CC) $(CFLAGS) -c $< -o $@

example_ode: example_ode.c ode_solver.o
	$(CC) $(CFLAGS) $^ $(LDFLAGS) -o $@

example_fft: example_fft.c fft_core.o
	$(CC) $(CFLAGS) $^ $(LDFLAGS) -o $@

example_monte_carlo: example_monte_carlo.c monte_carlo_mc.o
	$(CC) $(CFLAGS) $^ $(LDFLAGS) -o $@

demo_pde_poisson: demo_pde_poisson.c pde_solver.o
	$(CC) $(CFLAGS) $^ $(LDFLAGS) -o $@

demo_opt: demo_opt.c opt_root.o
	$(CC) $(CFLAGS) $^ $(LDFLAGS) -o $@

run: all
	@echo "=== ODE Example ===" && ./example_ode
	@echo "=== FFT Example ===" && ./example_fft
	@echo "=== Monte Carlo Example ===" && ./example_monte_carlo
	@echo "=== PDE Poisson Demo ===" && ./demo_pde_poisson
	@echo "=== Optimization Demo ===" && ./demo_opt

clean:
	rm -f $(OBJS) $(EXAMPLES) $(DEMOS)

.PHONY: all run clean

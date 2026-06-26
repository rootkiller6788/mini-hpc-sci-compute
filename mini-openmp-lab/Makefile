CC       = gcc
CFLAGS   = -std=c11 -Wall -Wextra -pedantic -O2
OMPFLAGS = -fopenmp
LDFLAGS  = -lm

INCDIR   = include
SRCDIR   = src
TSTDIR   = tests
EXADIR   = examples
DEMDIR   = demos
BENDIR   = benches
BLDDIR   = build

INC      = -I$(INCDIR)

SOURCES  = $(wildcard $(SRCDIR)/*.c)
OBJECTS  = $(patsubst $(SRCDIR)/%.c, $(BLDDIR)/%.o, $(SOURCES))

TESTS    = $(patsubst $(TSTDIR)/%.c, $(BLDDIR)/test_%, $(wildcard $(TSTDIR)/*.c))
EXAMPLES = $(patsubst $(EXADIR)/%.c, $(BLDDIR)/ex_%, $(wildcard $(EXADIR)/*.c))
DEMOS    = $(patsubst $(DEMDIR)/%.c, $(BLDDIR)/demo_%, $(wildcard $(DEMDIR)/*.c))
BENCHES  = $(patsubst $(BENDIR)/%.c, $(BLDDIR)/bench_%, $(wildcard $(BENDIR)/*.c))

.PHONY: all test examples demos bench clean

all: $(BLDDIR) $(OBJECTS) examples demos

test: $(BLDDIR) $(OBJECTS) $(TESTS)
	@echo "=== Running tests ==="
	@passed=0; failed=0; \
	for t in $(TESTS); do \
		if $$t; then \
			echo "PASS: $$t"; \
			passed=$$((passed+1)); \
		else \
			echo "FAIL: $$t"; \
			failed=$$((failed+1)); \
		fi; \
	done; \
	echo "=== $$((passed+failed)) run: $$passed passed, $$failed failed ==="; \
	[ $$failed -eq 0 ]

$(BLDDIR):
	mkdir -p $(BLDDIR)

$(BLDDIR)/%.o: $(SRCDIR)/%.c
	$(CC) $(CFLAGS) $(OMPFLAGS) $(INC) -c $< -o $@

$(BLDDIR)/test_%: $(TSTDIR)/%.c $(OBJECTS)
	$(CC) $(CFLAGS) $(OMPFLAGS) $(INC) $< $(OBJECTS) $(LDFLAGS) -o $@

$(BLDDIR)/ex_%: $(EXADIR)/%.c $(OBJECTS)
	$(CC) $(CFLAGS) $(OMPFLAGS) $(INC) $< $(OBJECTS) $(LDFLAGS) -o $@

$(BLDDIR)/demo_%: $(DEMDIR)/%.c $(OBJECTS)
	$(CC) $(CFLAGS) $(OMPFLAGS) $(INC) $< $(OBJECTS) $(LDFLAGS) -o $@

$(BLDDIR)/bench_%: $(BENDIR)/%.c $(OBJECTS)
	$(CC) $(CFLAGS) $(OMPFLAGS) $(INC) $< $(OBJECTS) $(LDFLAGS) -o $@

examples: $(BLDDIR) $(OBJECTS) $(EXAMPLES)

demos: $(BLDDIR) $(OBJECTS) $(DEMOS)

bench: $(BLDDIR) $(OBJECTS) $(BENCHES)

clean:
	rm -rf $(BLDDIR)

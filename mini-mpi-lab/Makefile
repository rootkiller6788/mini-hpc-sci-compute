# mini-mpi-lab — Makefile
# A C99 simulation framework for MPI concepts
# ============================================================================

CC       := gcc
CFLAGS   := -Wall -Wextra -O2 -I include -std=c99
LDFLAGS  := -lm
OUTDIR   := bin

SRCDIR   := src
INCDIR   := include
EXADIR   := examples
DEMODIR  := demo

# ── Source files ───────────────────────────────────────────────────────────
SRC := $(wildcard $(SRCDIR)/*.c)
OBJ := $(patsubst $(SRCDIR)/%.c,$(OUTDIR)/%.o,$(SRC))

EXA := $(wildcard $(EXADIR)/*.c)
EXE := $(patsubst $(EXADIR)/%.c,$(OUTDIR)/%,$(EXA))

DEM := $(wildcard $(DEMODIR)/*.c)
DEMEXE := $(patsubst $(DEMODIR)/%.c,$(OUTDIR)/demo_%,$(DEM))

# ── Targets ────────────────────────────────────────────────────────────────
.PHONY: all lib examples demo clean help

all: lib examples demo

lib: $(OUTDIR)/libmpi.a

examples: $(EXE)

demo: $(DEMEXE)

# ── Static library ─────────────────────────────────────────────────────────
$(OUTDIR)/libmpi.a: $(OBJ)
	@mkdir -p $(OUTDIR)
	ar rcs $@ $^

$(OUTDIR)/%.o: $(SRCDIR)/%.c $(INCDIR)/*.h
	@mkdir -p $(OUTDIR)
	$(CC) $(CFLAGS) -c -o $@ $<

# ── Example programs ───────────────────────────────────────────────────────
$(OUTDIR)/%: $(EXADIR)/%.c $(OUTDIR)/libmpi.a
	@mkdir -p $(OUTDIR)
	$(CC) $(CFLAGS) -o $@ $< -L$(OUTDIR) -lmpi $(LDFLAGS)

# ── Demo programs ──────────────────────────────────────────────────────────
$(OUTDIR)/demo_%: $(DEMODIR)/%.c $(OUTDIR)/libmpi.a
	@mkdir -p $(OUTDIR)
	$(CC) $(CFLAGS) -o $@ $< -L$(OUTDIR) -lmpi $(LDFLAGS)

# ── Help ───────────────────────────────────────────────────────────────────
help:
	@echo "mini-mpi-lab — available targets:"
	@echo "  make          build library, examples, and demos"
	@echo "  make lib      build static library (libmpi.a)"
	@echo "  make examples build example programs"
	@echo "  make demo     build demo programs"
	@echo "  make clean    remove build artifacts"
	@echo ""
	@echo "  CC       = $(CC)"
	@echo "  CFLAGS   = $(CFLAGS)"
	@echo "  LDFLAGS  = $(LDFLAGS)"
	@echo "  OUTDIR   = $(OUTDIR)"

# ── Clean ──────────────────────────────────────────────────────────────────
clean:
	@if exist "$(OUTDIR)" rmdir /s /q "$(OUTDIR)"

# ── Run examples (requires make and bin/ to exist) ─────────────────────────
run-hello: $(OUTDIR)/01_hello_mpi
	$<

run-pingpong: $(OUTDIR)/02_pingpong
	$<

run-reduce: $(OUTDIR)/03_reduce
	$<

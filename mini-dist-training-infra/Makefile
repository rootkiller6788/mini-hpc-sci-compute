CC      := gcc
CFLAGS  := -Wall -Wextra -O2 -I include
LDFLAGS := -lm
OUTDIR  := bin

SRCDIR  := src
EXAMPLEDIR := examples

SOURCES := $(wildcard $(SRCDIR)/*.c)
OBJECTS := $(patsubst $(SRCDIR)/%.c, $(OUTDIR)/%.o, $(SOURCES))

EXAMPLE_SOURCES := $(wildcard $(EXAMPLEDIR)/*.c)
EXAMPLE_BINS    := $(patsubst $(EXAMPLEDIR)/%.c, $(OUTDIR)/%, $(EXAMPLE_SOURCES))

.PHONY: all clean examples build_lib

all: build_lib examples

build_lib: $(OUTDIR) $(OBJECTS)
	ar rcs $(OUTDIR)/libmini_dti.a $(OBJECTS)

$(OUTDIR):
	if not exist "$(OUTDIR)" mkdir "$(OUTDIR)"

$(OUTDIR)/%.o: $(SRCDIR)/%.c include/%.h | $(OUTDIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(OUTDIR)/example_ddp: $(EXAMPLEDIR)/example_ddp.c $(OUTDIR)/libmini_dti.a | $(OUTDIR)
	$(CC) $(CFLAGS) $< -L$(OUTDIR) -lmini_dti $(LDFLAGS) -o $@

$(OUTDIR)/example_pipeline: $(EXAMPLEDIR)/example_pipeline.c $(OUTDIR)/libmini_dti.a | $(OUTDIR)
	$(CC) $(CFLAGS) $< -L$(OUTDIR) -lmini_dti $(LDFLAGS) -o $@

$(OUTDIR)/example_fsdp: $(EXAMPLEDIR)/example_fsdp.c $(OUTDIR)/libmini_dti.a | $(OUTDIR)
	$(CC) $(CFLAGS) $< -L$(OUTDIR) -lmini_dti $(LDFLAGS) -o $@

examples: $(EXAMPLE_BINS)

clean:
	if exist "$(OUTDIR)" rmdir /s /q "$(OUTDIR)"

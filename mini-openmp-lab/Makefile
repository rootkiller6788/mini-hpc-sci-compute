CC       = gcc
CFLAGS   = -std=c99 -Wall -Wextra -pedantic -O2
OMPFLAGS = -fopenmp
LDFLAGS  = -lm

INCDIR   = include
SRCDIR   = src
EXADIR   = examples
DEMDIR   = demos
BLDDIR   = build

INC      = -I$(INCDIR)

SOURCES  = $(wildcard $(SRCDIR)/*.c)
OBJECTS  = $(patsubst $(SRCDIR)/%.c, $(BLDDIR)/%.o, $(SOURCES))

EXAMPLES = $(patsubst $(EXADIR)/%.c, $(BLDDIR)/%, $(wildcard $(EXADIR)/*.c))
DEMOS    = $(patsubst $(DEMDIR)/%.c, $(BLDDIR)/%, $(wildcard $(DEMDIR)/*.c))

.PHONY: all examples demos clean

all: $(BLDDIR) $(OBJECTS) examples demos

$(BLDDIR):
	mkdir -p $(BLDDIR)

$(BLDDIR)/%.o: $(SRCDIR)/%.c
	$(CC) $(CFLAGS) $(OMPFLAGS) $(INC) -c $< -o $@

$(BLDDIR)/%_ex: $(EXADIR)/%.c $(OBJECTS)
	$(CC) $(CFLAGS) $(OMPFLAGS) $(INC) $< $(OBJECTS) $(LDFLAGS) -o $@

$(BLDDIR)/%_demo: $(DEMDIR)/%.c $(OBJECTS)
	$(CC) $(CFLAGS) $(OMPFLAGS) $(INC) $< $(OBJECTS) $(LDFLAGS) -o $@

examples: $(BLDDIR) $(OBJECTS) $(EXAMPLES)

demos: $(BLDDIR) $(OBJECTS) $(DEMOS)

clean:
	rm -rf $(BLDDIR)

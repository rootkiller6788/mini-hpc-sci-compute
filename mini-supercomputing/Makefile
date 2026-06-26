CC       = clang
CFLAGS   = -std=c99 -Wall -Wextra -O2 -g -Wno-deprecated-declarations
INCLUDES = -Iinclude
LDFLAGS  =

SRCDIR      = src
OBJDIR      = obj
BINDIR      = bin
LIBDIR      = lib
EXAMPLEDIR  = examples
DEMODIR     = demo

SOURCES = $(wildcard $(SRCDIR)/*.c)
OBJECTS = $(patsubst $(SRCDIR)/%.c, $(OBJDIR)/%.o, $(SOURCES))
HEADERS = $(wildcard include/*.h)

EXAMPLES = $(patsubst $(EXAMPLEDIR)/%.c, $(BINDIR)/%, $(wildcard $(EXAMPLEDIR)/*.c))
DEMOS    = $(patsubst $(DEMODIR)/%.c, $(BINDIR)/%, $(wildcard $(DEMODIR)/*.c))

LIB = $(LIBDIR)/libhpc.a

.PHONY: all clean examples demos run-examples run-demos

all: $(LIB) $(EXAMPLES) $(DEMOS)

$(LIB): $(OBJECTS)
	@mkdir -p $(LIBDIR)
	ar rcs $@ $^

$(OBJDIR)/%.o: $(SRCDIR)/%.c $(HEADERS)
	@mkdir -p $(OBJDIR)
	$(CC) $(CFLAGS) $(INCLUDES) -c $< -o $@

$(BINDIR)/%: $(EXAMPLEDIR)/%.c $(LIB) $(HEADERS)
	@mkdir -p $(BINDIR)
	$(CC) $(CFLAGS) $(INCLUDES) $< $(LIB) $(LDFLAGS) -o $@

$(BINDIR)/%: $(DEMODIR)/%.c $(LIB) $(HEADERS)
	@mkdir -p $(BINDIR)
	$(CC) $(CFLAGS) $(INCLUDES) $< $(LIB) $(LDFLAGS) -o $@

examples: $(EXAMPLES)

demos: $(DEMOS)

run-examples: $(EXAMPLES)
	@for f in $(EXAMPLES); do echo "=== $$f ===" && $$f && echo; done

run-demos: $(DEMOS)
	@for f in $(DEMOS); do echo "=== $$f ===" && $$f && echo; done

clean:
	rm -rf $(OBJDIR) $(BINDIR) $(LIBDIR)

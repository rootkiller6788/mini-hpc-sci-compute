CC       = gcc
CFLAGS   = -std=c99 -Wall -Wextra -O2 -g
LDFLAGS  = -lpthread -lm

HDF5_CFLAGS  = $(shell pkg-config --cflags hdf5 2>/dev/null || echo)
HDF5_LDFLAGS = $(shell pkg-config --libs hdf5 2>/dev/null || echo -lhdf5)
NETCDF_CFLAGS  = $(shell pkg-config --cflags netcdf 2>/dev/null || echo)
NETCDF_LDFLAGS = $(shell pkg-config --libs netcdf 2>/dev/null || echo -lnetcdf)

LIBSRC = dag_workflow.c container_singularity.c hpc_io_hdf5.c \
         checkpoint_strategy.c provenance_repro.c
LIBOBJ = $(LIBSRC:.c=.o)
LIB    = libsciflows.a

EXAMPLES = example_dag_workflow example_checkpoint example_hdf5
DEMOS    = demo_workflow_simulation demo_checkpoint_restart
DOCS     = doc_dag_workflow.h doc_hpc_io.h

.PHONY: all lib examples demos clean

all: lib examples demos

lib: $(LIB)

$(LIB): $(LIBOBJ)
	$(AR) rcs $@ $^

%.o: %.c dag_workflow.h container_singularity.h hpc_io_hdf5.h \
        checkpoint_strategy.h provenance_repro.h
	$(CC) $(CFLAGS) $(HDF5_CFLAGS) $(NETCDF_CFLAGS) -c $< -o $@

example_dag_workflow: example_dag_workflow.c $(LIB)
	$(CC) $(CFLAGS) -o $@ $< -L. -lsciflows $(LDFLAGS)

example_checkpoint: example_checkpoint.c $(LIB)
	$(CC) $(CFLAGS) -o $@ $< -L. -lsciflows $(LDFLAGS)

example_hdf5: example_hdf5.c $(LIB)
	$(CC) $(CFLAGS) $(HDF5_CFLAGS) -o $@ $< -L. -lsciflows $(HDF5_LDFLAGS) $(LDFLAGS)

demo_workflow_simulation: demo_workflow_simulation.c $(LIB)
	$(CC) $(CFLAGS) -o $@ $< -L. -lsciflows $(LDFLAGS)

demo_checkpoint_restart: demo_checkpoint_restart.c $(LIB)
	$(CC) $(CFLAGS) -o $@ $< -L. -lsciflows $(LDFLAGS)

examples: $(EXAMPLES)

demos: $(DEMOS)

clean:
	$(RM) *.o $(LIB) $(EXAMPLES) $(DEMOS)

CC       = gcc
CFLAGS   = -std=c99 -O3 -Wall -Wextra -march=native
LDFLAGS  = -lm

HEADERS  = nbody_sim.h cfd_sim.h md_sim.h sph_method.h climate_model.h
SOURCES  = nbody_sim.c cfd_sim.c md_sim.c sph_method.c climate_model.c
OBJECTS  = nbody_sim.o cfd_sim.o md_sim.o sph_method.o climate_model.o

EXAMPLES = example_nbody example_cfd example_md
DEMOS    = demo_galaxy demo_water_drop

.PHONY: all clean examples demos

all: $(EXAMPLES) $(DEMOS)

examples: $(EXAMPLES)
demos: $(DEMOS)

%.o: %.c $(HEADERS)
	$(CC) $(CFLAGS) -c $< -o $@

example_nbody: example_nbody.c nbody_sim.o
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

example_cfd: example_cfd.c cfd_sim.o
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

example_md: example_md.c md_sim.o
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

demo_galaxy: demo_galaxy.c nbody_sim.o
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

demo_water_drop: demo_water_drop.c sph_method.o
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

clean:
	del /q *.o $(EXAMPLES:+=.exe) $(DEMOS:+=.exe) 2>nul || rm -f *.o $(EXAMPLES) $(DEMOS)
	del /q galaxy_*.vtk waterdrop_*.vtk cfd_*.vtk *.csv *.xyz *.ply 2>nul || rm -f galaxy_*.vtk waterdrop_*.vtk cfd_*.vtk *.csv *.xyz *.ply

run_nbody: example_nbody
	./example_nbody

run_cfd: example_cfd
	./example_cfd

run_md: example_md
	./example_md

run_galaxy: demo_galaxy
	./demo_galaxy

run_water: demo_water_drop
	./demo_water_drop

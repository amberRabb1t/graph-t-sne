# One source file (a unity build), four programs, one per parallel model:
#
#   make                 all four
#   make seq omp pthreads cilk
#   make CILKCC=/opt/opencilk-3.0.0/bin/clang cilk     (if OpenCilk's clang is not first on PATH)
#
#   ./graph-t-sne [graph] [leaf capacity] [run direct sum: 0/1] [theta] [threads] [subset]
#   OMP_WAIT_POLICY=passive ./graph-t-sne-omp data/coPapersDBLP 16 0 0.5 8    (idle OpenMP threads sleep, not spin)
#   CILK_NWORKERS=8 ./graph-t-sne-cilk data/coPapersDBLP      (OpenCilk takes its worker count from the environment)

CC      = gcc
CILKCC ?= clang
OPT    ?= -O3 -march=native
CFLAGS ?= $(OPT) -Wall
MATIO_CFLAGS := $(shell pkg-config --cflags matio 2>/dev/null)
MATIO_LIBS   := $(shell pkg-config --libs matio 2>/dev/null || echo -lmatio)

SRC  = graph-t-sne.c
DEPS = $(SRC) helper/parallel.c helper/parallel.h helper/quadtree.c helper/quadtree.h starter/data.c starter/data.h

all: seq omp pthreads cilk
seq: graph-t-sne
omp: graph-t-sne-omp
pthreads: graph-t-sne-pthreads
cilk: graph-t-sne-cilk

graph-t-sne: $(DEPS)
	$(CC) $(CFLAGS) $(MATIO_CFLAGS) -o $@ $(SRC) $(MATIO_LIBS) -lm

graph-t-sne-omp: $(DEPS)
	$(CC) $(CFLAGS) -fopenmp -DUSE_OPENMP $(MATIO_CFLAGS) -o $@ $(SRC) $(MATIO_LIBS) -lm

graph-t-sne-pthreads: $(DEPS)
	$(CC) $(CFLAGS) -pthread -DUSE_PTHREADS $(MATIO_CFLAGS) -o $@ $(SRC) $(MATIO_LIBS) -lm

graph-t-sne-cilk: $(DEPS)
	$(CILKCC) $(CFLAGS) -fopencilk -DUSE_CILK $(MATIO_CFLAGS) -o $@ $(SRC) $(MATIO_LIBS) -lm

clean:
	rm -f graph-t-sne graph-t-sne-omp graph-t-sne-pthreads graph-t-sne-cilk

.PHONY: all seq omp pthreads cilk clean


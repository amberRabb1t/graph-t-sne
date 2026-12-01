/*
    A parallel for loop with four interchangeable implementations, chosen when compiling: sequential (the default),
    -DUSE_OPENMP, -DUSE_PTHREADS or -DUSE_CILK. Everything else in the program is written once, on top of it.
*/

// The body of a parallel loop over 0 .. n-1. One call runs iterations Lo .. Hi-1, which are chunk number Chunk of the
// loop. Calls for different chunks may run at the same time, so a body writes only to its own iterations' data, or to
// a per-chunk slot indexed by Chunk (partial sums, minima, histograms) that the caller combines afterwards.
typedef void (*range_kernel)(void *Context, int64_t Chunk, int64_t Lo, int64_t Hi);

// Start the threads (RequestedThreads <= 0: the model's default) and return how many there are. Call it once, first.
int ParallelSetup(int RequestedThreads);
void ParallelTeardown(void);
int NumWorkers(void);
const char *ParallelModel(void);

// Chunk c of a loop over 0 .. n-1 is iterations c*ChunkSize(n, Grain) .. min(n, (c+1)*ChunkSize(n, Grain))-1. The
// parallel builds use chunks of Grain iterations; the sequential build runs every loop as one chunk.
int64_t ChunkSize(int64_t n, int64_t Grain);
int64_t NumChunks(int64_t n, int64_t Grain);

// Run Kernel over all chunks of 0 .. n-1 and return when all are done. Chunks are handed out dynamically, so uneven
// chunks balance out. Parallel loops must not be nested.
void ParallelFor(int64_t n, int64_t Grain, range_kernel Kernel, void *Context);

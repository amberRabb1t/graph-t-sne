/* parallel.c -- see parallel.h. */

#include "parallel.h"

#if defined(USE_OPENMP)
    #include <omp.h>
#elif defined(USE_PTHREADS)
    #include <pthread.h>
    #include <stdatomic.h>
    #include <unistd.h>
#elif defined(USE_CILK)
    #include <cilk/cilk.h>
    #include <cilk/cilk_api.h>
#endif

int64_t ChunkSize(int64_t n, int64_t Grain) {
#if defined(USE_OPENMP) || defined(USE_PTHREADS) || defined(USE_CILK)
    (void)n;
    return Grain < 1 ? 1 : Grain;
#else
    (void)Grain;
    return n < 1 ? 1 : n;
#endif
}

int64_t NumChunks(int64_t n, int64_t Grain) {
    int64_t Size = ChunkSize(n, Grain);
    return (n + Size - 1) / Size;
}

static inline void RunChunk(range_kernel Kernel, void *Context, int64_t n, int64_t Size, int64_t Chunk) {
    int64_t Lo = Chunk * Size;
    int64_t Hi = Lo + Size < n ? Lo + Size : n;
    Kernel(Context, Chunk, Lo, Hi);
}

#if defined(USE_OPENMP)

    // GCC's OpenMP reads OMP_WAIT_POLICY once, before main, so it cannot be set here. Unset, idle threads busy-wait
    // for about 3 ms after every parallel region; when every hardware thread is in use, any other program then has to
    // preempt one of them, and the next region waits for it by whole milliseconds.
    int ParallelSetup(int RequestedThreads) {
        if (!getenv("OMP_WAIT_POLICY")) {
            fprintf(stderr, "Note: OMP_WAIT_POLICY is not set, so idle OpenMP threads busy-wait; with every hardware "
                            "thread in use this can stall each parallel region by milliseconds. Run with "
                            "OMP_WAIT_POLICY=passive.\n");
        }
        if (RequestedThreads > 0) {
            omp_set_num_threads(RequestedThreads);
        }
        return omp_get_max_threads();
    }

    void ParallelTeardown(void) {
    }

    int NumWorkers(void) {
        return omp_get_max_threads();
    }

    const char *ParallelModel(void) {
        return "OpenMP";
    }

    void ParallelFor(int64_t n, int64_t Grain, range_kernel Kernel, void *Context) {
        const int64_t Size = ChunkSize(n, Grain), Chunks = NumChunks(n, Grain);
        #pragma omp parallel for schedule(dynamic, 1) if(Chunks > 1)
        for (int64_t c = 0; c < Chunks; ++c) {
            RunChunk(Kernel, Context, n, Size, c);
        }
    }

#elif defined(USE_PTHREADS)

    // A pool of threads, started once and reused by every loop. The calling thread works too, so there are
    // NumThreads-1 extra threads. A loop is published in the pool, every thread meets at the Start barrier, they take
    // chunks from an atomic counter (dynamic scheduling) until none are left, and meet again at the Done barrier.
    // The barriers also make the published loop visible to the workers, and the workers' results to the caller.
    static struct {
        int NumThreads;
        pthread_t *Thread;
        pthread_barrier_t Start, Done;
        int Quit;
        range_kernel Kernel;
        void *Context;
        int64_t n, Size, Chunks;
        _Atomic int64_t NextChunk;
    } Pool = {.NumThreads = 1};

    static void RunPoolChunks(void) {
        while (1) {
            int64_t c = atomic_fetch_add(&Pool.NextChunk, 1);
            if (c >= Pool.Chunks) {
                return;
            }
            RunChunk(Pool.Kernel, Pool.Context, Pool.n, Pool.Size, c);
        }
    }

    static void *PoolWorker(void *Argument) {
        (void)Argument;
        while (1) {
            pthread_barrier_wait(&Pool.Start);
            if (Pool.Quit) {
                return 0;
            }
            RunPoolChunks();
            pthread_barrier_wait(&Pool.Done);
        }
    }

    int ParallelSetup(int RequestedThreads) {
        int Threads = RequestedThreads > 0 ? RequestedThreads : (int)sysconf(_SC_NPROCESSORS_ONLN);
        Pool.NumThreads = Threads > 1 ? Threads : 1;
        if (Pool.NumThreads > 1) {
            pthread_barrier_init(&Pool.Start, 0, Pool.NumThreads);
            pthread_barrier_init(&Pool.Done, 0, Pool.NumThreads);
            Pool.Thread = malloc((Pool.NumThreads - 1) * sizeof(pthread_t));
            for (int t = 0; t < Pool.NumThreads - 1; ++t) {
                pthread_create(&Pool.Thread[t], 0, PoolWorker, 0);
            }
        }
        return Pool.NumThreads;
    }

    void ParallelTeardown(void) {
        if (Pool.NumThreads > 1) {
            Pool.Quit = 1;
            pthread_barrier_wait(&Pool.Start);
            for (int t = 0; t < Pool.NumThreads - 1; ++t) {
                pthread_join(Pool.Thread[t], 0);
            }
            pthread_barrier_destroy(&Pool.Start);
            pthread_barrier_destroy(&Pool.Done);
            free(Pool.Thread);
        }
        Pool.NumThreads = 1;
    }

    int NumWorkers(void) {
        return Pool.NumThreads;
    }

    const char *ParallelModel(void) {
        return "Pthreads";
    }

    void ParallelFor(int64_t n, int64_t Grain, range_kernel Kernel, void *Context) {
        const int64_t Size = ChunkSize(n, Grain), Chunks = NumChunks(n, Grain);
        if (Pool.NumThreads <= 1 || Chunks <= 1) {
            for (int64_t c = 0; c < Chunks; ++c) {
                RunChunk(Kernel, Context, n, Size, c);
            }
            return;
        }
        Pool.Kernel = Kernel;
        Pool.Context = Context;
        Pool.n = n;
        Pool.Size = Size;
        Pool.Chunks = Chunks;
        atomic_store(&Pool.NextChunk, 0);
        pthread_barrier_wait(&Pool.Start);
        RunPoolChunks();
        pthread_barrier_wait(&Pool.Done);
    }

#elif defined(USE_CILK)

    // OpenCilk reads its number of workers from CILK_NWORKERS when the program starts, so it cannot be changed here
    int ParallelSetup(int RequestedThreads) {
        int Workers = __cilkrts_get_nworkers();
        if (RequestedThreads > 0 && RequestedThreads != Workers) {
            fprintf(stderr, "OpenCilk is running %d workers; set CILK_NWORKERS=%d to get %d\n", Workers, RequestedThreads, RequestedThreads);
        }
        return Workers;
    }

    void ParallelTeardown(void) {
    }

    int NumWorkers(void) {
        return __cilkrts_get_nworkers();
    }

    const char *ParallelModel(void) {
        return "OpenCilk";
    }

    void ParallelFor(int64_t n, int64_t Grain, range_kernel Kernel, void *Context) {
        const int64_t Size = ChunkSize(n, Grain), Chunks = NumChunks(n, Grain);
        if (Chunks <= 1) {
            if (Chunks == 1) {
                RunChunk(Kernel, Context, n, Size, 0);
            }
            return;
        }
        // One chunk per iteration of the cilk_for, so its own grain is 1; work stealing balances the chunks
        #pragma cilk grainsize 1
        cilk_for (int64_t c = 0; c < Chunks; ++c) {
            RunChunk(Kernel, Context, n, Size, c);
        }
    }

#else

    int ParallelSetup(int RequestedThreads) {
        (void)RequestedThreads;
        return 1;
    }

    void ParallelTeardown(void) {
    }

    int NumWorkers(void) {
        return 1;
    }

    const char *ParallelModel(void) {
        return "sequential";
    }

    // One chunk: the whole loop, run directly
    void ParallelFor(int64_t n, int64_t Grain, range_kernel Kernel, void *Context) {
        (void)Grain;
        if (n > 0) {
            Kernel(Context, 0, 0, n);
        }
    }

#endif

#include <time.h>

#include "starter/data.c"
#include "helper/parallel.c"
#include "helper/quadtree.c"

// Iterations per chunk of the parallel loops (the sequential build runs each loop as one chunk)
#define GRAIN_ROWS 64       // Rows of W or P: their cost varies with the degree and the number of bisection steps
#define GRAIN_WALK 128      // Sorted points per chunk of the Barnes-Hut walk: dense regions cost more
#define GRAIN_DIRECT 16     // Points per chunk of the direct sum: each costs n
#define GRAIN_SIMPLE 16384  // Cheap, uniform loops

// What the parallel loops of each phase share
typedef struct {
    graph_t W, P;
    double *beta, *wmax, *ScaledWeightSum;
    int64_t u;
    double AccuracyThreshold;
} affinity_job;

typedef struct {
    graph_t P;
    const double *Y;
    double *Fattr;
} attraction_job;

typedef struct {
    const quad_tree *Tree; // Barnes-Hut
    const double *Y;         // Direct sum
    int64_t n;
    double Theta2;
    double *Frep, *ZChunk;   // ZChunk: the part of Z from each chunk's points
} repulsion_job;

typedef struct {
    double *x;
    double Divisor;
} divide_job;

typedef struct {
    double *Fattr, *Frep, *Gradient;
} gradient_job;

double Now(void);
void KeepFirstNodes(graph_t *W, int64_t N);

double LocalScaleByBisection(graph_t Graph, int64_t Index, double MaxAffinity, const int64_t Perplexity, const double OptimTolerance);
void LocalScaleKernel(void *Context, int64_t Chunk, int64_t Lo, int64_t Hi);

void JointProbabilityKernel(void *Context, int64_t Chunk, int64_t Lo, int64_t Hi);
void AttractionKernel(void *Context, int64_t Chunk, int64_t Lo, int64_t Hi);

void WalkKernel(void *Context, int64_t Chunk, int64_t Lo, int64_t Hi);
void DivideKernel(void *Context, int64_t Chunk, int64_t Lo, int64_t Hi);
double SumChunks(const double *ZChunk, int64_t Chunks);
double RepulsionBarnesHut(const quad_tree *Tree, double Theta, double *Frep);

void DirectKernel(void *Context, int64_t Chunk, int64_t Lo, int64_t Hi);
double RepulsionDirect(const double *Y, int64_t n, double *Frep);
void GradientKernel(void *Context, int64_t Chunk, int64_t Lo, int64_t Hi);

void PrintRepulsionError(const char *Name, const double *Frep, double Z, const ref_t *R, FILE *ErrorFile);
int SaveResults(const char *Graph, double Theta, int64_t n, double *beta, double *Fattr, double *Frep, double Z);

int main(int argc, char **argv) {
    // Set parameters: ./graph-t-sne [graph] [leaf capacity] [run direct sum: 0/1] [theta] [threads] [subset]
    const char *G = argc > 1 ? argv[1] : "data/k49_norm_10NN";
    const int64_t LeafCapacity = argc > 2 ? atoll(argv[2]) : 16;
    const double theta = argc > 4 ? atof(argv[4]) : 0.5;
    const int Threads = ParallelSetup(argc > 5 ? atoi(argv[5]) : 0);
    const int64_t Subset = argc > 6 ? atoll(argv[6]) : 0; // 0: the whole graph

    const int64_t u = 10; // Target perplexity
    const double AccuracyThreshold = 0.00001;

    // Load the graph itself, its state and the results to compare against
    graph_t W;
    if (read_graph(G, &W) != 0) {
        return 1;
    }
    state_t S;
    if (read_state(G, &S) != 0) {
        return 1;
    }
    ref_t R;
    if (read_ref(G, &R) != 0) {
        return 1;
    }

    // Optionally keep only the first Subset nodes, the edges among them and their points in Y0, to time a smaller
    // problem (the nodes of k49_norm_10NN are in random order, so they are a random sample). The reference is for the
    // whole graph, so a subset is not compared against it.
    const int HaveReference = !(Subset > 0 && Subset < W.n);
    if (!HaveReference) {
        KeepFirstNodes(&W, Subset);
        S.n = Subset;
    }

    // The direct sum is O(n^2): by default only run it on the small graph
    const int RunDirect = argc > 3 ? atoi(argv[3]) : W.n <= 50000;

    // Calculate probability matrix P
    double TimeStart = Now();
    graph_t P = {
        .n = W.n,
        .nnz = W.nnz,
        .colptr = malloc((W.n+1) * sizeof(int64_t)),
        .row = malloc(W.nnz * sizeof(int64_t)),
        .val = malloc(W.nnz * sizeof(double)),
        .label = 0
    };
    double *beta = malloc(W.n * sizeof(double));
    double *wmax = malloc(W.n * sizeof(double));
    double *ScaledWeightSum = malloc(W.n * sizeof(double));
    affinity_job AffinityJob = {
        .W = W,
        .P = P,
        .beta = beta,
        .wmax = wmax,
        .ScaledWeightSum = ScaledWeightSum,
        .u = u,
        .AccuracyThreshold = AccuracyThreshold
    };
    // Every row's beta and sum must be ready before any P value, since P values read both of their rows
    ParallelFor(W.n, GRAIN_ROWS, LocalScaleKernel, &AffinityJob);
    memcpy(P.colptr, W.colptr, (W.n+1) * sizeof(int64_t));
    ParallelFor(W.n, GRAIN_ROWS, JointProbabilityKernel, &AffinityJob);
    double TimeP = Now() - TimeStart;

    // Calculate attraction force Fattr
    TimeStart = Now();
    double *Fattr = malloc(2 * P.n * sizeof(double));
    attraction_job AttractionJob = {.P = P, .Y = S.Y0, .Fattr = Fattr};
    ParallelFor(P.n, GRAIN_ROWS, AttractionKernel, &AttractionJob);
    double TimeAttr = Now() - TimeStart;

    // Calculate repulsion force Frep and Z with a quadtree and Barnes-Hut
    TimeStart = Now();
    quad_tree Tree = BuildQuadTree(S.Y0, P.n, LeafCapacity);
    double TimeTree = Now() - TimeStart;

    TimeStart = Now();
    ComputeCentersOfMass(&Tree);
    double TimeCenters = Now() - TimeStart;

    TimeStart = Now();
    double *Frep = malloc(2 * P.n * sizeof(double));
    double Z = RepulsionBarnesHut(&Tree, theta, Frep);
    double TimeWalk = Now() - TimeStart;

    // Calculate repulsion force directly, for comparison
    double *FrepDirect = 0, ZDirect = 0, TimeDirect = 0;
    if (RunDirect) {
        TimeStart = Now();
        FrepDirect = malloc(2 * P.n * sizeof(double));
        ZDirect = RepulsionDirect(S.Y0, P.n, FrepDirect);
        TimeDirect = Now() - TimeStart;
    }

    // Calculate gradient
    TimeStart = Now();
    double *Gradient = malloc(2 * P.n * sizeof(double));
    gradient_job GradientJob = {.Fattr = Fattr, .Frep = Frep, .Gradient = Gradient};
    ParallelFor(P.n, GRAIN_SIMPLE, GradientKernel, &GradientJob);
    double TimeGradient = Now() - TimeStart;

    // Read the gradient back. Nothing else uses it, so without this a compiler may drop its computation altogether
    // (clang does, in the OpenCilk build), and the gradient phase would time nothing.
    double GradientMax = 0;
    for (int64_t j = 0; j < 2*P.n; ++j) {
        GradientMax = fmax(GradientMax, fabs(Gradient[j]));
    }
    printf("The largest component of the gradient is %g.\n", GradientMax);
    free(Gradient);

    // Error printing and saving (only if running a full graph, since a subset has no reference to compare against)
    FILE *File;
    if (HaveReference) {
        File = fopen("output/errors.txt", "a");
        fprintf(File, "beta,Fattr,Frep,Z\n");

        double MaxError = 0, SSE = 0;
        for (int64_t j = 0; j < P.n; ++j) {
            double Error = fabs(beta[j] - R.beta[j]);
            if (Error > MaxError) {
                MaxError = Error;
            }
            SSE += Error*Error;
        }
        printf("The maximum observed error for beta was %g. The MSE was %g.\n", MaxError, SSE / W.n);
        fprintf(File, "%g,", MaxError);

        MaxError = 0, SSE = 0;
        for (int64_t j = 0; j < P.n; ++j) {
            for (int64_t e = 0; e < 2; ++e) {
                double Error = fabs(Fattr[2*j+e] - R.Fattr[2*j+e]);
                if (Error > MaxError) {
                    MaxError = Error;
                }
                SSE += Error*Error;
            }
        }
        printf("The maximum observed error for Fattr was %g. The MSE was %g.\n", MaxError, SSE / (2*P.n));
        fprintf(File, "%g,", MaxError);

        PrintRepulsionError("Barnes-Hut", Frep, Z, &R, File);
        if (RunDirect) {
            PrintRepulsionError("Direct", FrepDirect, ZDirect, &R, 0);
        }
        fclose(File);
    }
    else {
        printf("Subset of %ld nodes and %ld edges: no reference to compare against\n", W.n, W.nnz / 2);
    }
    free(FrepDirect);

    // Save beta, Fattr, Frep and Z of the whole graph, laid out like its reference
    if (HaveReference) {
        SaveResults(G, theta, P.n, beta, Fattr, Frep, Z);
    }

    // Timing printing and saving
    File = fopen("output/timings.txt", "a");
    fprintf(File, "P,Fattr,quadtree,centersofmass,walk,totalbarneshut,gradient\n");

    printf("\n%s, %d thread%s\n", ParallelModel(), Threads, Threads == 1 ? "" : "s");
    printf("n = %ld, nnz = %ld, theta = %g, leaf capacity = %ld, %ld tree nodes\n", P.n, P.nnz, theta, LeafCapacity, Tree.NumNodes);
    printf("Times (s): P %.4f | Fattr %.4f | quadtree %.4f | centers of mass %.4f | walk %.4f | Barnes-Hut total %.4f | Gradient %.4f\n",
            TimeP, TimeAttr, TimeTree, TimeCenters, TimeWalk, TimeTree + TimeCenters + TimeWalk, TimeGradient);
    fprintf(File, "%g,%g,%g,%g,%g,%g,%g\n", TimeP, TimeAttr, TimeTree, TimeCenters, TimeWalk, TimeTree + TimeCenters + TimeWalk, TimeGradient);

    fclose(File);

    if (RunDirect) {
        File = fopen("output/timings_direct_repulsion.txt", "a");
        fprintf(File, "timing,XslowerVSbarneshut\n");

        printf("Direct repulsion %.4f s, %.1fx slower than Barnes-Hut\n", TimeDirect, TimeDirect / (TimeTree + TimeCenters + TimeWalk));
        fprintf(File, "%g,%g\n", TimeDirect, TimeDirect / (TimeTree + TimeCenters + TimeWalk));

        fclose(File);
    }

    free(Frep);
    FreeQuadTree(&Tree);
    free(Fattr);

    free(ScaledWeightSum);
    free(wmax);
    free(beta);

    free_graph(&P);
    free_graph(&W);
    ParallelTeardown();

    return 0;
}

double Now(void) {
    struct timespec Time;
    clock_gettime(CLOCK_MONOTONIC, &Time);
    return Time.tv_sec + 1e-9 * Time.tv_nsec;
}

// Keep only nodes 0 .. N-1 and the edges among them (the induced subgraph), in place. Column j's kept entries move
// to the front of the arrays, which never overtakes the entries still to be read.
void KeepFirstNodes(graph_t *W, int64_t N) {
    int64_t Kept = 0;
    for (int64_t j = 0; j < N; ++j) {
        const int64_t Start = W->colptr[j], End = W->colptr[j+1];
        W->colptr[j] = Kept;
        for (int64_t k = Start; k < End; ++k) {
            if (W->row[k] < N) {
                W->row[Kept] = W->row[k];
                W->val[Kept] = W->val[k];
                ++Kept;
            }
        }
    }
    W->colptr[N] = Kept;
    W->n = N;
    W->nnz = Kept;
}

double LocalScaleByBisection(graph_t Graph, int64_t Index, double MaxAffinity, const int64_t Perplexity, const double OptimTolerance) {
    double H, a = 0, b = 1, m, logu = log(Perplexity);
    do {
        m = (a+b)/2;
        double psum = 0;
        for (int64_t k = Graph.colptr[Index]; k < Graph.colptr[Index+1]; ++k) {
            psum += pow(Graph.val[k] / MaxAffinity, m);
        }
        H = 0;
        for (int64_t k = Graph.colptr[Index]; k < Graph.colptr[Index+1]; ++k) {
            double p = pow(Graph.val[k] / MaxAffinity, m) / psum;
            H -= p*log(p);
        }
        b *= 2;
    } while (H > logu);

    while (fabs(H-logu) >= OptimTolerance) {
        m = (a+b)/2;
        double psum = 0;
        for (int64_t k = Graph.colptr[Index]; k < Graph.colptr[Index+1]; ++k) {
            psum += pow(Graph.val[k] / MaxAffinity, m);
        }
        H = 0;
        for (int64_t k = Graph.colptr[Index]; k < Graph.colptr[Index+1]; ++k) {
            double p = pow(Graph.val[k] / MaxAffinity, m) / psum;
            H -= p*log(p);
        }
        if (H > logu) {
            a = m;
        }
        else {
            b = m;
        }
    }
    return m;
}

// Each row's scale beta, the largest weight and the sum of scaled weights
void LocalScaleKernel(void *Context, int64_t Chunk, int64_t Lo, int64_t Hi) {
    (void)Chunk;
    affinity_job *Job = Context;
    const graph_t W = Job->W;
    double *beta = Job->beta, *wmax = Job->wmax, *ScaledWeightSum = Job->ScaledWeightSum;
    for (int64_t j = Lo; j < Hi; ++j) {
        wmax[j] = 0;
        int Uniform = 1;
        for (int64_t k = W.colptr[j]; k < W.colptr[j+1]; ++k) {
            if (fabs(W.val[k]) > fabs(wmax[j])) {
                wmax[j] = W.val[k];
            }
            if (fabs(W.val[k] - W.val[W.colptr[j]]) > Job->AccuracyThreshold) {
                Uniform = 0;
            }
        }
        if (Job->u >= W.colptr[j+1] - W.colptr[j] || Uniform == 1) {
            beta[j] = 0;
        }
        else {
            beta[j] = LocalScaleByBisection(W, j, wmax[j], Job->u, Job->AccuracyThreshold);
        }
        ScaledWeightSum[j] = 0;
        for (int64_t k = W.colptr[j]; k < W.colptr[j+1]; ++k) {
            ScaledWeightSum[j] += pow(W.val[k] / wmax[j], beta[j]);
        }
    }
}

// The symmetric P values of each column (P has the same pattern as W, so each column writes only its own entries)
void JointProbabilityKernel(void *Context, int64_t Chunk, int64_t Lo, int64_t Hi) {
    (void)Chunk;
    affinity_job *Job = Context;
    const graph_t W = Job->W, P = Job->P;
    const double *beta = Job->beta, *wmax = Job->wmax, *ScaledWeightSum = Job->ScaledWeightSum;
    for (int64_t j = Lo; j < Hi; ++j) {
        for (int64_t k = W.colptr[j]; k < W.colptr[j+1]; ++k) {
            P.val[k] = (pow(W.val[k] / wmax[W.row[k]], beta[W.row[k]]) / ScaledWeightSum[W.row[k]] + pow(W.val[k] / wmax[j], beta[j]) / ScaledWeightSum[j]) / (2*W.n);
            P.row[k] = W.row[k];
        }
    }
}

// P is symmetric, so column j holds row j: each point sums its own forces and writes only its own entries
void AttractionKernel(void *Context, int64_t Chunk, int64_t Lo, int64_t Hi) {
    (void)Chunk;
    attraction_job *Job = Context;
    const graph_t P = Job->P;
    const double *Y = Job->Y;
    double *Fattr = Job->Fattr;
    for (int64_t j = Lo; j < Hi; ++j) {
        double Fx = 0, Fy = 0;
        for (int64_t k = P.colptr[j]; k < P.colptr[j+1]; ++k) {
            double dx = Y[2*j] - Y[2*P.row[k]];
            double dy = Y[2*j+1] - Y[2*P.row[k]+1];
            double A = P.val[k] * (1 / (1 + dx*dx + dy*dy));
            Fx += A * dx;
            Fy += A * dy;
        }
        Fattr[2*j] = Fx;
        Fattr[2*j+1] = Fy;
    }
}

// The walk for the sorted points Lo .. Hi-1. Consecutive sorted points are close and visit nearly the same cells, so
// chunks are contiguous ranges of them.
void WalkKernel(void *Context, int64_t Chunk, int64_t Lo, int64_t Hi) {
    repulsion_job *Job = Context;
    const quad_tree *Tree = Job->Tree;
    const quad_node *Node = Tree->Node;
    const double *SortedY = Tree->SortedY;
    const double Theta2 = Job->Theta2;
    double *Frep = Job->Frep;
    double Z = 0;

    for (int64_t s = Lo; s < Hi; ++s) {
        const double x = SortedY[2*s], y = SortedY[2*s+1];
        double Fx = 0, Fy = 0, ZPoint = 0;
        int64_t i = 0;
        while (i < Tree->NumNodes) {
            const quad_node *Cell = &Node[i];
            double dx = x - Cell->Cx;
            double dy = y - Cell->Cy;
            double d2 = dx*dx + dy*dy;
            int Inside = s >= Cell->Start && s < Cell->End;
            if (!Inside && Cell->Diag2 < Theta2 * d2) {
                // r_cell / d < theta: the whole cell acts as one point at its centre of mass
                double Count = (double)(Cell->End - Cell->Start);
                double q = 1 / (1 + d2);
                ZPoint += Count * q;
                Fx += Count * q*q * dx;
                Fy += Count * q*q * dy;
                i = Cell->Next;
            }
            else if (Cell->IsLeaf) {
                for (int64_t t = Cell->Start; t < Cell->End; ++t) {
                    if (t != s) {
                        double ex = x - SortedY[2*t];
                        double ey = y - SortedY[2*t+1];
                        double q = 1 / (1 + ex*ex + ey*ey);
                        ZPoint += q;
                        Fx += q*q * ex;
                        Fy += q*q * ey;
                    }
                }
                i = Cell->Next;
            }
            else {
                ++i;
            }
        }
        Frep[2*Tree->Index[s]] = Fx;
        Frep[2*Tree->Index[s]+1] = Fy;
        Z += ZPoint;
    }
    Job->ZChunk[Chunk] = Z;
}

void DivideKernel(void *Context, int64_t Chunk, int64_t Lo, int64_t Hi) {
    (void)Chunk;
    divide_job *Job = Context;
    for (int64_t j = Lo; j < Hi; ++j) {
        Job->x[j] /= Job->Divisor;
    }
}

// Add up the chunks' parts of Z, in chunk order
double SumChunks(const double *ZChunk, int64_t Chunks) {
    double Z = 0;
    for (int64_t c = 0; c < Chunks; ++c) {
        Z += ZChunk[c];
    }
    return Z;
}

double RepulsionBarnesHut(const quad_tree *Tree, double Theta, double *Frep) {
    const int64_t Chunks = NumChunks(Tree->n, GRAIN_WALK);
    repulsion_job Job = {
        .Tree = Tree,
        .n = Tree->n,
        .Theta2 = Theta * Theta,
        .Frep = Frep,
        .ZChunk = malloc(Chunks * sizeof(double))
    };
    ParallelFor(Tree->n, GRAIN_WALK, WalkKernel, &Job);
    double Z = SumChunks(Job.ZChunk, Chunks);
    free(Job.ZChunk);

    divide_job Divide = {.x = Frep, .Divisor = Z};
    ParallelFor(2*Tree->n, GRAIN_SIMPLE, DivideKernel, &Divide);
    return Z;
}

void DirectKernel(void *Context, int64_t Chunk, int64_t Lo, int64_t Hi) {
    repulsion_job *Job = Context;
    const double *Y = Job->Y;
    const int64_t n = Job->n;
    double *Frep = Job->Frep;
    double Z = 0;
    for (int64_t j = Lo; j < Hi; ++j) {
        double Fx = 0, Fy = 0;
        for (int64_t k = 0; k < n; ++k) {
            if (j != k) {
                double dx = Y[2*j] - Y[2*k];
                double dy = Y[2*j+1] - Y[2*k+1];
                double d = 1 / (1 + dx*dx + dy*dy);
                Z += d;
                Fx += d*d * dx;
                Fy += d*d * dy;
            }
        }
        Frep[2*j] = Fx;
        Frep[2*j+1] = Fy;
    }
    Job->ZChunk[Chunk] = Z;
}

double RepulsionDirect(const double *Y, int64_t n, double *Frep) {
    const int64_t Chunks = NumChunks(n, GRAIN_DIRECT);
    repulsion_job Job = {
        .Y = Y,
        .n = n,
        .Frep = Frep,
        .ZChunk = malloc(Chunks * sizeof(double))
    };
    ParallelFor(n, GRAIN_DIRECT, DirectKernel, &Job);
    double Z = SumChunks(Job.ZChunk, Chunks);
    free(Job.ZChunk);

    divide_job Divide = {.x = Frep, .Divisor = Z};
    ParallelFor(2*n, GRAIN_SIMPLE, DivideKernel, &Divide);
    return Z;
}

void GradientKernel(void *Context, int64_t Chunk, int64_t Lo, int64_t Hi) {
    (void)Chunk;
    gradient_job *Job = Context;
    double *Fattr = Job->Fattr;
    double *Frep = Job->Frep;
    double *Gradient = Job->Gradient;
    for (int64_t j = Lo; j < Hi; ++j) {
        Gradient[2*j] = 4 * (Fattr[2*j] - Frep[2*j]);
        Gradient[2*j+1] = 4 * (Fattr[2*j+1] - Frep[2*j+1]);
    }
}

void PrintRepulsionError(const char *Name, const double *Frep, double Z, const ref_t *R, FILE *ErrorFile) {
    double MaxRef = 0, MaxError = 0, MSE = 0;
    for (int64_t j = 0; j < R->n; ++j) {
        for (int64_t e = 0; e < 2; ++e) {
            double Error = fabs(Frep[2*j+e] - R->Frep[2*j+e]);
            if (Error > MaxError) {
                MaxError = Error;
            }
            if (fabs(R->Frep[2*j+e]) > MaxRef) {
                MaxRef = fabs(R->Frep[2*j+e]);
            }
            MSE += Error*Error;
        }
    }
    printf("[%s] The maximum normalized observed error for Frep was %g. The MSE was %g.\n", Name, MaxError / MaxRef, MSE / (2*R->n));
    printf("[%s] The relative error for Z was %g.\n", Name, fabs(Z - R->Z) / R->Z);

    if (ErrorFile) {
        fprintf(ErrorFile, "%g,%g\n", MaxError / MaxRef, fabs(Z - R->Z) / R->Z);
    }
}

// Write beta (n x 1), Fattr and Frep (2 x n: point i is column i), Z and theta to output/<graph>-out.mat, in the same
// layout as the reference <graph>-ref.mat (MAT 7.3, compressed, the same variable names), so the two can be compared
// variable by variable. Returns 0 on success.
int SaveResults(const char *Graph, double Theta, int64_t n, double *beta, double *Fattr, double *Frep, double Z) {
    const char *Name = strrchr(Graph, '/');
    Name = Name ? Name + 1 : Graph;
    char Path[4096];
    snprintf(Path, sizeof Path, "output/%s-out.mat", Name);

    mat_t *File = Mat_CreateVer(Path, NULL, MAT_FT_MAT73);
    if (!File) {
        fprintf(stderr, "Cannot create %s (does the output directory exist?)\n", Path);
        return -1;
    }
    size_t VectorDims[2] = {(size_t)n, 1}, PointDims[2] = {2, (size_t)n}, ScalarDims[2] = {1, 1};
    struct {
        const char *Name;
        size_t *Dims;
        double *Data;
    } Variable[] = {
        {"beta", VectorDims, beta},
        {"Fattr", PointDims, Fattr},
        {"Frep", PointDims, Frep},
        {"Z", ScalarDims, &Z},
        {"theta", ScalarDims, &Theta}
    };
    int Failed = 0;
    for (size_t v = 0; v < sizeof Variable / sizeof Variable[0]; ++v) {
        matvar_t *Var = Mat_VarCreate(Variable[v].Name, MAT_C_DOUBLE, MAT_T_DOUBLE, 2, Variable[v].Dims, Variable[v].Data,
                                      MAT_F_DONT_COPY_DATA);
        if (!Var || Mat_VarWrite(File, Var, MAT_COMPRESSION_ZLIB) != 0) {
            Failed = 1;
        }
        Mat_VarFree(Var);
    }
    Mat_Close(File);

    if (Failed) {
        fprintf(stderr, "Could not write every variable to %s\n", Path);
        return -1;
    }
    printf("Saved beta, Fattr, Frep and Z to %s\n", Path);
    return 0;
}

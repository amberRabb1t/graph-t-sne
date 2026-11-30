#include <time.h>

#include "starter/data.c"
#include "helper/quadtree.c"

double Now(void);
double LocalScaleByBisection(graph_t Graph, int64_t Index, double MaxAffinity, const int64_t Perplexity, const double OptimTolerance);

double RepulsionBarnesHut(const quad_tree_t *Tree, double Theta, double *Frep);
double RepulsionDirect(const double *Y, int64_t n, double *Frep);
void PrintRepulsionError(const char *Name, const double *Frep, double Z, const ref_t *R);

int main(int argc, char **argv) {
    // Set parameters: ./graph-t-sne [graph] [leaf capacity] [run direct sum: 0/1] [theta]
    const int64_t u = 10;
    const double AccuracyThreshold = 0.00001;
    const char *G = argc > 1 ? argv[1] : "data/k49_norm_10NN";
    const int64_t LeafCapacity = argc > 2 ? atoll(argv[2]) : 16;
    const double theta = argc > 4 ? atof(argv[4]) : 0.5;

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
    for (int64_t j = 0; j < W.n; ++j) {
        wmax[j] = 0;
        int Uniform = 1;
        for (int64_t k = W.colptr[j]; k < W.colptr[j+1]; ++k) {
            if (fabs(W.val[k]) > fabs(wmax[j])) {
                wmax[j] = W.val[k];
            }
            if (fabs(W.val[k] - W.val[W.colptr[j]]) > AccuracyThreshold) {
                Uniform = 0;
            }
        }
        if (u >= W.colptr[j+1] - W.colptr[j] || Uniform == 1) {
            beta[j] = 0;
        }
        else {
            beta[j] = LocalScaleByBisection(W, j, wmax[j], u, AccuracyThreshold);
        }
        ScaledWeightSum[j] = 0;
        for (int64_t k = W.colptr[j]; k < W.colptr[j+1]; ++k) {
            ScaledWeightSum[j] += pow(W.val[k] / wmax[j], beta[j]);
        }
    }
    for (int64_t j = 0; j < W.n; ++j) {
        P.colptr[j] = W.colptr[j];
        int64_t k;
        for (k = W.colptr[j]; k < W.colptr[j+1]; ++k) {
            P.val[k] = (pow(W.val[k] / wmax[W.row[k]], beta[W.row[k]]) / ScaledWeightSum[W.row[k]] + pow(W.val[k] / wmax[j], beta[j]) / ScaledWeightSum[j]) / (2*W.n);
            P.row[k] = W.row[k];
        }
        P.colptr[j+1] = k;
    }
    double TimeP = Now() - TimeStart;

    // Calculate attraction force Fattr
    TimeStart = Now();
    double *Fattr = malloc(2 * P.n * sizeof(double));
    for (int64_t j = 0; j < P.n; ++j) {
        Fattr[2*j] = 0;
        Fattr[2*j+1] = 0;
        for (int64_t k = P.colptr[j]; k < P.colptr[j+1]; ++k) {
            double dx = S.Y0[2*j] - S.Y0[2*P.row[k]];
            double dy = S.Y0[2*j+1] - S.Y0[2*P.row[k]+1];
            double A = P.val[k] * (1 / (1 + dx*dx + dy*dy));
            Fattr[2*j] += A * dx;
            Fattr[2*j+1] += A * dy;
        }
    }
    double TimeAttr = Now() - TimeStart;

    // Calculate repulsion force Frep and Z with a quadtree and Barnes-Hut
    TimeStart = Now();
    quad_tree_t Tree = BuildQuadTree(S.Y0, P.n, LeafCapacity);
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

    // Rudimentary error metric printing
    int64_t MaxErrorIndex1 = 0;
    double MaxError = 0, MSE = 0;
    for (int64_t j = 0; j < P.n; ++j) {
        double Error = fabs(beta[j] - R.beta[j]);
        if (Error > MaxError) {
            MaxError = Error;
            MaxErrorIndex1 = j;
        }
        MSE += Error*Error;
    }
    printf("The maximum observed error for beta was %g for index %ld. The two values are %g and %g.\nThe MSE was %g.\n",
            MaxError, MaxErrorIndex1, beta[MaxErrorIndex1], R.beta[MaxErrorIndex1], MSE / W.n);

    int64_t MaxErrorIndex2 = 0;
    MaxError = 0, MSE = 0;
    for (int64_t j = 0; j < P.n; ++j) {
        for (int64_t e = 0; e < 2; ++e) {
            double Error = fabs(Fattr[2*j+e] - R.Fattr[2*j+e]);
            if (Error > MaxError) {
                MaxError = Error;
                MaxErrorIndex1 = j;
                MaxErrorIndex2 = e;
            }
            MSE += Error*Error;
        }
    }
    printf("The maximum observed error for Fattr was %g for index pair (%ld, %ld). The two values are %g and %g.\nThe MSE was %g.\n",
            MaxError, MaxErrorIndex1, MaxErrorIndex2, Fattr[2*MaxErrorIndex1+MaxErrorIndex2], R.Fattr[2*MaxErrorIndex1+MaxErrorIndex2], MSE / (2*P.n));

    PrintRepulsionError("Barnes-Hut", Frep, Z, &R);
    if (RunDirect) {
        PrintRepulsionError("Direct", FrepDirect, ZDirect, &R);
    }

    printf("\nn = %ld, nnz = %ld, theta = %g, leaf capacity = %ld, %ld tree nodes\n", P.n, P.nnz, theta, LeafCapacity, Tree.NumNodes);
    printf("Times (s): P %.4f | Fattr %.4f | quadtree %.4f | centres of mass %.4f | walk %.4f | Barnes-Hut total %.4f\n",
            TimeP, TimeAttr, TimeTree, TimeCenters, TimeWalk, TimeTree + TimeCenters + TimeWalk);
    if (RunDirect) {
        printf("Direct repulsion %.4f s, %.1fx slower than Barnes-Hut\n", TimeDirect, TimeDirect / (TimeTree + TimeCenters + TimeWalk));
    }

    FreeQuadTree(&Tree);
    return 0;
}

double Now(void) {
    struct timespec Time;
    clock_gettime(CLOCK_MONOTONIC, &Time);
    return Time.tv_sec + 1e-9 * Time.tv_nsec;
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

double RepulsionBarnesHut(const quad_tree_t *Tree, double Theta, double *Frep) {
    const quad_node_t *Node = Tree->Node;
    const double *SortedY = Tree->SortedY;
    const double Theta2 = Theta * Theta;
    double Z = 0;

    // Walk the points in sorted order: consecutive points are close and visit nearly the same cells
    for (int64_t s = 0; s < Tree->n; ++s) {
        const double x = SortedY[2*s], y = SortedY[2*s+1];
        double Fx = 0, Fy = 0, ZPoint = 0;
        int64_t i = 0;
        while (i < Tree->NumNodes) {
            const quad_node_t *Cell = &Node[i];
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

    for (int64_t j = 0; j < 2*Tree->n; ++j) {
        Frep[j] /= Z;
    }
    return Z;
}

double RepulsionDirect(const double *Y, int64_t n, double *Frep) {
    double Z = 0;
    for (int64_t j = 0; j < n; ++j) {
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
    for (int64_t j = 0; j < n; ++j) {
        Frep[2*j] /= Z;
        Frep[2*j+1] /= Z;
    }
    return Z;
}

void PrintRepulsionError(const char *Name, const double *Frep, double Z, const ref_t *R) {
    int64_t MaxErrorIndex1 = 0, MaxErrorIndex2 = 0;
    double MaxRef = 0, MaxError = 0, MSE = 0;
    for (int64_t j = 0; j < R->n; ++j) {
        for (int64_t e = 0; e < 2; ++e) {
            double Error = fabs(Frep[2*j+e] - R->Frep[2*j+e]);
            if (Error > MaxError) {
                MaxError = Error;
                MaxErrorIndex1 = j;
                MaxErrorIndex2 = e;
            }
            if (fabs(R->Frep[2*j+e]) > MaxRef) {
                MaxRef = fabs(R->Frep[2*j+e]);
            }
            MSE += Error*Error;
        }
    }
    printf("[%s] The maximum normalized observed error for Frep was %g for index pair (%ld, %ld). The two values are %g and %g.\nThe MSE was %g.\n",
            Name, MaxError / MaxRef, MaxErrorIndex1, MaxErrorIndex2, Frep[2*MaxErrorIndex1+MaxErrorIndex2], R->Frep[2*MaxErrorIndex1+MaxErrorIndex2], MSE / (2*R->n));
    printf("[%s] The relative error for Z was %g. The two values are %g and %g.\n", Name, fabs(Z - R->Z) / R->Z, Z, R->Z);
}

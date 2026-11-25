#include <math.h>

#include "starter/data.c"

double LocalScaleByBisection(graph_t Graph, int64_t Index, double MaxAffinity, const int64_t Perplexity, const double OptimTolerance);

int main(void) {
    // Set parameters
    const int64_t u = 10;
    const double theta = 0.5, AccuracyThreshold = 0.00001;
    const char *G = "data/k49_norm_10NN";

    // Load the graph itself, its state and the results to compare against
    graph_t W;
    read_graph(G, &W);

    state_t S;
    read_state(G, &S);

    ref_t R;
    read_ref(G, &R);

    // Calculate probability matrix P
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

    // Calculate attraction force Fattr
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

    // Calculate repulsion force Frep directly
    double *Frep = malloc(2 * P.n * sizeof(double));
    double Z = 0;
    for (int64_t j = 0; j < P.n; ++j) {
        Frep[2*j] = 0;
        Frep[2*j+1] = 0;
        for (int64_t k = 0; k < P.n; ++k) {
            if (j != k) {
                double dx = S.Y0[2*j] - S.Y0[2*k];
                double dy = S.Y0[2*j+1] - S.Y0[2*k+1];
                double d = 1 / (1 + dx*dx + dy*dy);
                Z += d;
                Frep[2*j] += d*d * dx;
                Frep[2*j+1] += d*d * dy;
            }
        }
    }
    for (int64_t j = 0; j < P.n; ++j) {
        Frep[2*j] /= Z;
        Frep[2*j+1] /= Z;
    }

    // Rudimentary error metric printing
    int64_t MaxErrorIndex1;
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

    int64_t MaxErrorIndex2;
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

    double MaxAbsRef = 0;
    MaxError = 0, MSE = 0;
    for (int64_t j = 0; j < P.n; ++j) {
        for (int64_t e = 0; e < 2; ++e) {
            double Error = fabs(Frep[2*j+e] - R.Frep[2*j+e]);
            if (Error > MaxError) {
                MaxError = Error;
                MaxErrorIndex1 = j;
                MaxErrorIndex2 = e;
            }
            double AbsRef = fabs(R.Frep[2*j+e]);
            if (AbsRef > MaxAbsRef) {
                MaxAbsRef = AbsRef;
            }
            MSE += Error*Error;
        }
    }
    printf("The maximum normalized observed error for Frep was %g for index pair (%ld, %ld). The two values are %g and %g.\nThe MSE was %g.\n",
            MaxError / MaxAbsRef, MaxErrorIndex1, MaxErrorIndex2, Frep[2*MaxErrorIndex1+MaxErrorIndex2], R.Frep[2*MaxErrorIndex1+MaxErrorIndex2], MSE / (2*P.n));

    printf("The relative error for Z was %g. The two values are %g and %g.\n", fabs(Z - R.Z) / R.Z, Z, R.Z);

    return 0;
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

/* quadtree.c -- see quadtree.h. */

#include <math.h>

#include "quadtree.h"

#define QUAD_MAX_DEPTH 32 // 32 bits per coordinate, 64-bit Morton codes

// Iterations per chunk of the parallel loops (the sequential build runs each loop as one chunk)
#define QUAD_GRAIN_POINTS 16384 // Cheap, uniform loops over the points
#define QUAD_GRAIN_BUILD 2048   // Points per chunk while finding the nodes: the searches cost a little more
#define QUAD_GRAIN_NODES 32     // Nodes per chunk for the centres of mass: a node costs as much as its points

// What the parallel loops of BuildQuadTree share
typedef struct {
    quad_tree *Tree;
    const double *Y;
    double *ChunkBox; // Bounding box of each chunk: min x, max x, min y, max y
    double Scale, MaxQ;
} quad_build_job;

// One pass of the radix sort: per chunk, the count of each byte value, which then becomes the first output slot of
// that byte value for that chunk
typedef struct {
    const uint64_t *Code;
    const int64_t *Index;
    uint64_t *CodeOut;
    int64_t *IndexOut;
    int64_t (*Count)[256];
    int Shift;
} radix_pass;

// The node-finding loops: per point, the nodes starting there (then their offsets), and per chunk, its total
typedef struct {
    quad_tree *Tree;
    int64_t *Offset, *ChunkTotal;
} node_job;

// Interleave the bits of x with zeros: bit b of x goes to bit 2b
static uint64_t SpreadBits(uint32_t x) {
    uint64_t v = x;
    v = (v | (v << 16)) & 0x0000FFFF0000FFFFull;
    v = (v | (v << 8))  & 0x00FF00FF00FF00FFull;
    v = (v | (v << 4))  & 0x0F0F0F0F0F0F0F0Full;
    v = (v | (v << 2))  & 0x3333333333333333ull;
    v = (v | (v << 1))  & 0x5555555555555555ull;
    return v;
}

// Bits of a Morton code below the first Depth quadrants
static inline uint64_t BelowDepth(int Depth) {
    return Depth >= QUAD_MAX_DEPTH ? 0 : ~0ull >> (2*Depth);
}

// Depth of the smallest grid cell that holds both codes
static inline int CommonDepth(uint64_t a, uint64_t b) {
    return a == b ? QUAD_MAX_DEPTH : __builtin_clzll(a ^ b) / 2;
}

static void RadixCountKernel(void *Context, int64_t Chunk, int64_t Lo, int64_t Hi) {
    radix_pass *Pass = Context;
    int64_t *Count = Pass->Count[Chunk];
    memset(Count, 0, 256 * sizeof(int64_t));
    for (int64_t i = Lo; i < Hi; ++i) {
        ++Count[(Pass->Code[i] >> Pass->Shift) & 0xFF];
    }
}

static void RadixScatterKernel(void *Context, int64_t Chunk, int64_t Lo, int64_t Hi) {
    radix_pass *Pass = Context;
    int64_t *Slot = Pass->Count[Chunk];
    for (int64_t i = Lo; i < Hi; ++i) {
        int64_t Dest = Slot[(Pass->Code[i] >> Pass->Shift) & 0xFF]++;
        Pass->CodeOut[Dest] = Pass->Code[i];
        Pass->IndexOut[Dest] = Pass->Index[i];
    }
}

// Stable LSD radix sort of (Code, Index) pairs by Code, one byte per pass. Passes where every key has the same byte are
// skipped. Each pass counts the byte values per chunk, turns the counts into output slots in (byte value, chunk)
// order, which keeps the sort stable, and lets every chunk scatter its own pairs. The passes alternate between two
// pairs of buffers, so *Code and *Index may come back as the other buffers (the old ones are freed).
static void RadixSortByCode(uint64_t **Code, int64_t **Index, int64_t n) {
    uint64_t *CodeTemp = malloc(n * sizeof(uint64_t));
    int64_t *IndexTemp = malloc(n * sizeof(int64_t));

    // One chunk per worker: the work per point is the same everywhere
    const int64_t Grain = (n + NumWorkers() - 1) / NumWorkers();
    const int64_t Chunks = NumChunks(n, Grain);
    radix_pass Pass = {.Count = malloc(Chunks * sizeof(*Pass.Count))};

    for (int Shift = 0; Shift < 64; Shift += 8) {
        Pass.Code = *Code;
        Pass.Index = *Index;
        Pass.CodeOut = CodeTemp;
        Pass.IndexOut = IndexTemp;
        Pass.Shift = Shift;
        ParallelFor(n, Grain, RadixCountKernel, &Pass);

        const int First = ((*Code)[0] >> Shift) & 0xFF;
        int64_t FirstCount = 0;
        for (int64_t c = 0; c < Chunks; ++c) {
            FirstCount += Pass.Count[c][First];
        }
        if (FirstCount == n) {
            continue;
        }

        int64_t Offset = 0;
        for (int d = 0; d < 256; ++d) {
            for (int64_t c = 0; c < Chunks; ++c) {
                int64_t Count = Pass.Count[c][d];
                Pass.Count[c][d] = Offset;
                Offset += Count;
            }
        }
        ParallelFor(n, Grain, RadixScatterKernel, &Pass);

        // The sorted pairs are now in the temporary buffers: swap the roles instead of copying back
        uint64_t *CodeSwap = *Code;
        int64_t *IndexSwap = *Index;
        *Code = CodeTemp;
        *Index = IndexTemp;
        CodeTemp = CodeSwap;
        IndexTemp = IndexSwap;
    }
    free(Pass.Count);
    free(CodeTemp);
    free(IndexTemp);
}

// First sorted position after s whose code is greater than Limit, given Code[s] <= Limit. An exponential search from s,
// so the cost grows with the distance found, not with n.
static int64_t FirstAbove(const uint64_t *Code, int64_t n, int64_t s, uint64_t Limit) {
    int64_t Bound = 1;
    while (s + Bound < n && Code[s + Bound] <= Limit) {
        Bound *= 2;
    }
    int64_t Low = s + Bound/2 + 1, High = s + Bound < n ? s + Bound : n;
    while (Low < High) {
        int64_t Mid = Low + (High - Low) / 2;
        if (Code[Mid] <= Limit) {
            Low = Mid + 1;
        }
        else {
            High = Mid;
        }
    }
    return Low;
}

// First sorted position at or before s whose code is at least Limit, given Code[s] >= Limit (the mirror image)
static int64_t FirstAtLeast(const uint64_t *Code, int64_t s, uint64_t Limit) {
    int64_t Bound = 1;
    while (s - Bound >= 0 && Code[s - Bound] >= Limit) {
        Bound *= 2;
    }
    int64_t Low = s - Bound >= 0 ? s - Bound + 1 : 0, High = s - Bound/2;
    while (Low < High) {
        int64_t Mid = Low + (High - Low) / 2;
        if (Code[Mid] >= Limit) {
            High = Mid;
        }
        else {
            Low = Mid + 1;
        }
    }
    return Low;
}

// The nodes whose first point is sorted point s, outermost first; returns how many there are. If Node is not null,
// they are also written to Node[Offset[s]], Node[Offset[s]+1], ..., with Next = Offset[End].
static int64_t NodesStartingAt(const quad_tree *Tree, int64_t s, const int64_t *Offset, quad_node *Node) {
    const uint64_t *Code = Tree->Code;
    const int64_t n = Tree->n;
    int64_t End;

    if (s == 0) {
        End = n; // The root
    }
    else {
        // Points with equal codes are never separated, so no node starts between them
        if (Code[s-1] == Code[s]) {
            return 0;
        }
        // Points s-1 and s share their first D quadrants and differ in the next, so the depth-D cell holding both has
        // points in two of its quadrants. Only that cell's node can have split s-1 from s, and it exists and is split
        // exactly when the cell holds more than LeafCapacity points. Then its child starting at s is a node: the
        // depth-(D+1) cell holding s.
        int D = CommonDepth(Code[s-1], Code[s]);
        uint64_t Prefix = Code[s] & ~BelowDepth(D);
        int64_t CellStart = FirstAtLeast(Code, s, Prefix);
        int64_t CellEnd = FirstAbove(Code, n, s, Prefix | BelowDepth(D));
        if (CellEnd - CellStart <= Tree->LeafCapacity) {
            return 0;
        }
        End = FirstAbove(Code, n, s, Code[s] | BelowDepth(D + 1));
    }

    // Walk down the chain of first children: each starts at s, so each is the next-deeper cell holding s
    int64_t Count = 0;
    while (1) {
        int Depth = CommonDepth(Code[s], Code[End-1]);
        int IsLeaf = End - s <= Tree->LeafCapacity || Depth == QUAD_MAX_DEPTH;
        if (Node) {
            double CellSide = ldexp(Tree->Side, -Depth);
            quad_node *Cell = &Node[Offset[s] + Count];
            Cell->Start = s;
            Cell->End = End;
            Cell->Diag2 = 2 * CellSide*CellSide;
            Cell->IsLeaf = IsLeaf;
            Cell->Next = Offset[End];
        }
        ++Count;
        if (IsLeaf) {
            return Count;
        }
        End = FirstAbove(Code, n, s, Code[s] | BelowDepth(Depth + 1));
    }
}

// Count the nodes starting at each point of the chunk, and turn the counts into an exclusive prefix sum within the chunk
static void CountNodesKernel(void *Context, int64_t Chunk, int64_t Lo, int64_t Hi) {
    node_job *Job = Context;
    int64_t Total = 0;
    for (int64_t s = Lo; s < Hi; ++s) {
        int64_t Count = NodesStartingAt(Job->Tree, s, 0, 0);
        Job->Offset[s] = Total;
        Total += Count;
    }
    Job->ChunkTotal[Chunk] = Total;
}

// Add the number of nodes starting in earlier chunks (ChunkTotal now holds each chunk's start)
static void AddChunkStartKernel(void *Context, int64_t Chunk, int64_t Lo, int64_t Hi) {
    node_job *Job = Context;
    const int64_t Start = Job->ChunkTotal[Chunk];
    for (int64_t s = Lo; s < Hi; ++s) {
        Job->Offset[s] += Start;
    }
}

static void WriteNodesKernel(void *Context, int64_t Chunk, int64_t Lo, int64_t Hi) {
    (void)Chunk;
    node_job *Job = Context;
    for (int64_t s = Lo; s < Hi; ++s) {
        NodesStartingAt(Job->Tree, s, Job->Offset, Job->Tree->Node);
    }
}

// Build all nodes at once. Preorder lists nodes by their first point, and nodes sharing a first point outermost first,
// so a node's index is the number of nodes starting before its first point, plus its place in its chain; and the
// first node after its subtree is the first one starting at or after its End. Both loops are independent per point
// (parallel fors), with one prefix sum between them, done in blocks: within each chunk, over the chunk totals, and
// adding each chunk's start.
static void BuildNodes(quad_tree *Tree) {
    const int64_t n = Tree->n;
    const int64_t Chunks = NumChunks(n, QUAD_GRAIN_BUILD);
    node_job Job = {
        .Tree = Tree,
        .Offset = malloc((n + 1) * sizeof(int64_t)),
        .ChunkTotal = malloc(Chunks * sizeof(int64_t))
    };

    ParallelFor(n, QUAD_GRAIN_BUILD, CountNodesKernel, &Job);

    // Exclusive prefix sum over the chunk totals: ChunkTotal[c] becomes the number of nodes starting before chunk c
    int64_t Total = 0;
    for (int64_t c = 0; c < Chunks; ++c) {
        int64_t Count = Job.ChunkTotal[c];
        Job.ChunkTotal[c] = Total;
        Total += Count;
    }
    if (Chunks > 1) {
        ParallelFor(n, QUAD_GRAIN_BUILD, AddChunkStartKernel, &Job);
    }
    Job.Offset[n] = Total;

    ParallelFor(n, QUAD_GRAIN_BUILD, WriteNodesKernel, &Job);
    Tree->NumNodes = Total;
    free(Job.Offset);
    free(Job.ChunkTotal);
}

static void BoundingBoxKernel(void *Context, int64_t Chunk, int64_t Lo, int64_t Hi) {
    quad_build_job *Job = Context;
    const double *Y = Job->Y;
    double MinX = Y[2*Lo], MaxX = Y[2*Lo], MinY = Y[2*Lo+1], MaxY = Y[2*Lo+1];
    for (int64_t i = Lo + 1; i < Hi; ++i) {
        MinX = fmin(MinX, Y[2*i]);
        MaxX = fmax(MaxX, Y[2*i]);
        MinY = fmin(MinY, Y[2*i+1]);
        MaxY = fmax(MaxY, Y[2*i+1]);
    }
    double *Box = &Job->ChunkBox[4*Chunk];
    Box[0] = MinX;
    Box[1] = MaxX;
    Box[2] = MinY;
    Box[3] = MaxY;
}

static void MortonCodeKernel(void *Context, int64_t Chunk, int64_t Lo, int64_t Hi) {
    (void)Chunk;
    quad_build_job *Job = Context;
    quad_tree *Tree = Job->Tree;
    const double *Y = Job->Y;
    for (int64_t i = Lo; i < Hi; ++i) {
        double Qx = fmin((Y[2*i] - Tree->MinX) * Job->Scale, Job->MaxQ);
        double Qy = fmin((Y[2*i+1] - Tree->MinY) * Job->Scale, Job->MaxQ);
        Tree->Code[i] = SpreadBits((uint32_t)Qx) | (SpreadBits((uint32_t)Qy) << 1);
        Tree->Index[i] = i;
    }
}

static void GatherSortedKernel(void *Context, int64_t Chunk, int64_t Lo, int64_t Hi) {
    (void)Chunk;
    quad_build_job *Job = Context;
    quad_tree *Tree = Job->Tree;
    const double *Y = Job->Y;
    for (int64_t s = Lo; s < Hi; ++s) {
        Tree->SortedY[2*s] = Y[2*Tree->Index[s]];
        Tree->SortedY[2*s+1] = Y[2*Tree->Index[s]+1];
    }
}

quad_tree BuildQuadTree(const double *Y, int64_t n, int64_t LeafCapacity) {
    quad_tree Tree = {
        .n = n,
        .NumNodes = 0,
        .LeafCapacity = LeafCapacity < 1 ? 1 : LeafCapacity,
        .Code = malloc(n * sizeof(uint64_t)),
        .Index = malloc(n * sizeof(int64_t)),
        .SortedY = malloc(2*n * sizeof(double)),
        .Node = malloc((2*n > 1 ? 2*n : 1) * sizeof(quad_node))
    };
    if (n == 0) {
        return Tree;
    }
    quad_build_job Job = {.Tree = &Tree, .Y = Y};

    // Bounding square: a box per chunk, then the box around those
    const int64_t Chunks = NumChunks(n, QUAD_GRAIN_POINTS);
    Job.ChunkBox = malloc(4 * Chunks * sizeof(double));
    ParallelFor(n, QUAD_GRAIN_POINTS, BoundingBoxKernel, &Job);
    double MinX = Y[0], MaxX = Y[0], MinY = Y[1], MaxY = Y[1];
    for (int64_t c = 0; c < Chunks; ++c) {
        MinX = fmin(MinX, Job.ChunkBox[4*c]);
        MaxX = fmax(MaxX, Job.ChunkBox[4*c+1]);
        MinY = fmin(MinY, Job.ChunkBox[4*c+2]);
        MaxY = fmax(MaxY, Job.ChunkBox[4*c+3]);
    }
    free(Job.ChunkBox);
    Tree.MinX = MinX;
    Tree.MinY = MinY;
    Tree.Side = fmax(MaxX - MinX, MaxY - MinY);
    if (!(Tree.Side > 0)) {
        Tree.Side = 1;
    }

    // Quantize each coordinate to 32 bits and interleave them into a Morton code
    Job.Scale = 4294967296.0 / Tree.Side;
    Job.MaxQ = 4294967295.0;
    ParallelFor(n, QUAD_GRAIN_POINTS, MortonCodeKernel, &Job);

    RadixSortByCode(&Tree.Code, &Tree.Index, n);
    ParallelFor(n, QUAD_GRAIN_POINTS, GatherSortedKernel, &Job);

    BuildNodes(&Tree);
    return Tree;
}

#if defined(USE_OPENMP) || defined(USE_PTHREADS) || defined(USE_CILK)

    // Every node sums its own points, independently of the others. The chunks near the start of the preorder hold the
    // biggest nodes (the root sums all n points), so the chunks are small and handed out dynamically.
    static void CenterOfMassKernel(void *Context, int64_t Chunk, int64_t Lo, int64_t Hi) {
        (void)Chunk;
        quad_tree *Tree = Context;
        quad_node *Node = Tree->Node;
        for (int64_t i = Lo; i < Hi; ++i) {
            double SumX = 0, SumY = 0;
            for (int64_t s = Node[i].Start; s < Node[i].End; ++s) {
                SumX += Tree->SortedY[2*s];
                SumY += Tree->SortedY[2*s+1];
            }
            double Count = (double)(Node[i].End - Node[i].Start);
            Node[i].Cx = SumX / Count;
            Node[i].Cy = SumY / Count;
        }
    }

    void ComputeCentersOfMass(quad_tree *Tree) {
        ParallelFor(Tree->NumNodes, QUAD_GRAIN_NODES, CenterOfMassKernel, Tree);
    }

#else

    void ComputeCentersOfMass(quad_tree *Tree) {
        quad_node *Node = Tree->Node;
        // Reverse preorder visits children before their parent: first accumulate coordinate sums
        for (int64_t i = Tree->NumNodes - 1; i >= 0; --i) {
            double SumX = 0, SumY = 0;
            if (Node[i].IsLeaf) {
                for (int64_t s = Node[i].Start; s < Node[i].End; ++s) {
                    SumX += Tree->SortedY[2*s];
                    SumY += Tree->SortedY[2*s+1];
                }
            }
            else {
                for (int64_t c = i + 1; c < Node[i].Next; c = Node[c].Next) {
                    SumX += Node[c].Cx;
                    SumY += Node[c].Cy;
                }
            }
            Node[i].Cx = SumX;
            Node[i].Cy = SumY;
        }
        // Then turn the sums into means
        for (int64_t i = 0; i < Tree->NumNodes; ++i) {
            double Count = (double)(Node[i].End - Node[i].Start);
            Node[i].Cx /= Count;
            Node[i].Cy /= Count;
        }
    }

#endif

void FreeQuadTree(quad_tree *Tree) {
    free(Tree->Code);
    free(Tree->Index);
    free(Tree->SortedY);
    free(Tree->Node);
}

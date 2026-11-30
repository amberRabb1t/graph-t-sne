/* quadtree.c -- see quadtree.h. */

#include <math.h>

#include "quadtree.h"

#define QUAD_MAX_DEPTH 32 // 32 bits per coordinate, 64-bit Morton codes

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

// Stable LSD radix sort of (Code, Index) pairs by Code, one byte per pass. Passes where every key has the same byte are skipped.
static void RadixSortByCode(uint64_t *Code, int64_t *Index, int64_t n) {
    uint64_t *CodeTemp = malloc(n * sizeof(uint64_t));
    int64_t *IndexTemp = malloc(n * sizeof(int64_t));
    for (int Shift = 0; Shift < 64; Shift += 8) {
        int64_t Count[256] = {0};
        for (int64_t i = 0; i < n; ++i) {
            ++Count[(Code[i] >> Shift) & 0xFF];
        }
        if (Count[(Code[0] >> Shift) & 0xFF] == n) {
            continue;
        }
        int64_t Offset = 0;
        for (int d = 0; d < 256; ++d) {
            int64_t c = Count[d];
            Count[d] = Offset;
            Offset += c;
        }
        for (int64_t i = 0; i < n; ++i) {
            int64_t Dest = Count[(Code[i] >> Shift) & 0xFF]++;
            CodeTemp[Dest] = Code[i];
            IndexTemp[Dest] = Index[i];
        }
        memcpy(Code, CodeTemp, n * sizeof(uint64_t));
        memcpy(Index, IndexTemp, n * sizeof(int64_t));
    }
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
static int64_t NodesStartingAt(const quad_tree_t *Tree, int64_t s, const int64_t *Offset, quad_node_t *Node) {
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
            quad_node_t *Cell = &Node[Offset[s] + Count];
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

// Build all nodes at once. Preorder lists nodes by their first point, and nodes sharing a first point outermost first,
// so a node's index is the number of nodes starting before its first point, plus its place in its chain; and the
// first node after its subtree is the first one starting at or after its End. Both loops are independent per point
// (parallel fors), with one prefix sum between them.
static void BuildNodes(quad_tree_t *Tree) {
    const int64_t n = Tree->n;
    int64_t *Offset = malloc((n + 1) * sizeof(int64_t));

    for (int64_t s = 0; s < n; ++s) {
        Offset[s] = NodesStartingAt(Tree, s, 0, 0);
    }

    // Exclusive prefix sum: Offset[s] becomes the number of nodes starting before point s
    int64_t Total = 0;
    for (int64_t s = 0; s < n; ++s) {
        int64_t Count = Offset[s];
        Offset[s] = Total;
        Total += Count;
    }
    Offset[n] = Total;

    for (int64_t s = 0; s < n; ++s) {
        NodesStartingAt(Tree, s, Offset, Tree->Node);
    }
    Tree->NumNodes = Total;
    free(Offset);
}

quad_tree_t BuildQuadTree(const double *Y, int64_t n, int64_t LeafCapacity) {
    quad_tree_t Tree = {
        .n = n,
        .NumNodes = 0,
        .LeafCapacity = LeafCapacity < 1 ? 1 : LeafCapacity,
        .Code = malloc(n * sizeof(uint64_t)),
        .Index = malloc(n * sizeof(int64_t)),
        .SortedY = malloc(2*n * sizeof(double)),
        .Node = malloc((2*n > 1 ? 2*n : 1) * sizeof(quad_node_t))
    };
    if (n == 0) {
        return Tree;
    }

    // Bounding square
    double MinX = Y[0], MaxX = Y[0], MinY = Y[1], MaxY = Y[1];
    for (int64_t i = 1; i < n; ++i) {
        MinX = fmin(MinX, Y[2*i]);
        MaxX = fmax(MaxX, Y[2*i]);
        MinY = fmin(MinY, Y[2*i+1]);
        MaxY = fmax(MaxY, Y[2*i+1]);
    }
    Tree.MinX = MinX;
    Tree.MinY = MinY;
    Tree.Side = fmax(MaxX-MinX, MaxY-MinY);
    if (!(Tree.Side > 0)) {
        Tree.Side = 1;
    }

    // Quantize each coordinate to 32 bits and interleave them into a Morton code
    const double Scale = 4294967296.0 / Tree.Side, MaxQ = 4294967295.0;
    for (int64_t i = 0; i < n; ++i) {
        double Qx = fmin((Y[2*i] - MinX) * Scale, MaxQ);
        double Qy = fmin((Y[2*i+1] - MinY) * Scale, MaxQ);
        Tree.Code[i] = SpreadBits((uint32_t)Qx) | (SpreadBits((uint32_t)Qy) << 1);
        Tree.Index[i] = i;
    }

    RadixSortByCode(Tree.Code, Tree.Index, n);
    for (int64_t s = 0; s < n; ++s) {
        Tree.SortedY[2*s] = Y[2*Tree.Index[s]];
        Tree.SortedY[2*s+1] = Y[2*Tree.Index[s]+1];
    }

    BuildNodes(&Tree);
    return Tree;
}

#if defined(USE_OPENMP) || defined(USE_PTHREADS) || defined(USE_CILK)

    void ComputeCentersOfMass(quad_tree_t *Tree) {
        quad_node_t *Node = Tree->Node;
        for (int64_t i = 0; i < Tree->NumNodes; ++i) {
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

#else

    void ComputeCentersOfMass(quad_tree_t *Tree) {
        quad_node_t *Node = Tree->Node;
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

void FreeQuadTree(quad_tree_t *Tree) {
    free(Tree->Code);
    free(Tree->Index);
    free(Tree->SortedY);
    free(Tree->Node);
}

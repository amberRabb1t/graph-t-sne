/*
    Adaptive quadtree utilizing Morton codes
*/

// One cell of the quadtree. The tree is stored in preorder (a node is followed by its children's subtrees), so a
// walk needs no stack: to descend go to i+1, to skip the whole subtree go to Next.
typedef struct {
    double Cx, Cy;      // Centre of mass
    double Diag2;       // Squared length of the cell's diagonal
    int64_t Start, End; // The cell's points are the sorted points Start .. End-1
    int64_t Next;       // Index of the first node after this subtree
    int IsLeaf;
} quad_node;

// Adaptive quadtree over points sorted by Morton (Z-order) code. Every cell, at any depth, is a contiguous range of
// the sorted points. A node is the smallest grid cell that holds its range (so there are no single-child chains), and
// it is split while it holds more than LeafCapacity points.
typedef struct {
    int64_t n, NumNodes, LeafCapacity;
    double MinX, MinY, Side; // The bounding square
    uint64_t *Code;          // n, Morton codes, sorted
    int64_t *Index;          // n, original index of each sorted point
    double *SortedY;         // 2n, coordinates of the sorted points
    quad_node *Node;       // At most 2n-1 nodes, preorder
} quad_tree;

static uint64_t SpreadBits(uint32_t x);
static inline uint64_t BelowDepth(int Depth);
static inline int CommonDepth(uint64_t a, uint64_t b);

static void RadixCountKernel(void *Context, int64_t Chunk, int64_t Lo, int64_t Hi);
static void RadixScatterKernel(void *Context, int64_t Chunk, int64_t Lo, int64_t Hi);
static void RadixSortByCode(uint64_t **Code, int64_t **Index, int64_t n);

static int64_t FirstAbove(const uint64_t *Code, int64_t n, int64_t s, uint64_t Limit);
static int64_t FirstAtLeast(const uint64_t *Code, int64_t s, uint64_t Limit);
static int64_t NodesStartingAt(const quad_tree *Tree, int64_t s, const int64_t *Offset, quad_node *Node);

static void CountNodesKernel(void *Context, int64_t Chunk, int64_t Lo, int64_t Hi);
static void AddChunkStartKernel(void *Context, int64_t Chunk, int64_t Lo, int64_t Hi);
static void WriteNodesKernel(void *Context, int64_t Chunk, int64_t Lo, int64_t Hi);
static void BuildNodes(quad_tree *Tree);

static void BoundingBoxKernel(void *Context, int64_t Chunk, int64_t Lo, int64_t Hi);
static void MortonCodeKernel(void *Context, int64_t Chunk, int64_t Lo, int64_t Hi);
static void GatherSortedKernel(void *Context, int64_t Chunk, int64_t Lo, int64_t Hi);

quad_tree BuildQuadTree(const double *Y, int64_t n, int64_t LeafCapacity);
void ComputeCentersOfMass(quad_tree *Tree);
void FreeQuadTree(quad_tree *Tree);

#include "csr.hpp"
#include <algorithm>
#include <vector>

#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <cmath>
#include <thrust/sort.h>
#include <thrust/execution_policy.h>
#include <iostream>
#include <iomanip>
#include <stdexcept>
#include <memory>

using U = unsigned long long;
constexpr int BS = 256, CBITS = 24;
constexpr U CMASK = (1ull << CBITS) - 1;
void ck(cudaError_t e) {
    if (e != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(e));
}
// Reuse the sort and grid buffers across the warm-up and timed passes.
struct Workspace {
    cudaMemPool_t pool;
    U previous;
    Workspace() {
        int device;
        ck(cudaGetDevice(&device));
        ck(cudaDeviceGetMemPool(&pool, device));
        ck(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &previous));
        U cap = std::max(previous, 3ull << 30);
        ck(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &cap));
    }
    ~Workspace() { cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &previous); }
};

struct Pool {
    std::vector<void *> allocated;
    template <class T> T *alloc(size_t n) {
        T *p = nullptr;
        ck(cudaMallocAsync((void **)&p, std::max(size_t(1), n) * sizeof(T), 0));
        allocated.push_back(p);
        return p;
    }
    ~Pool() {
        for (auto p : allocated)
            cudaFreeAsync(p, 0);
    }
};
struct Matrix {
    int rows, cols, z, cutoff;
    int *ptr, *col;
    int *delta = nullptr;
};

Matrix upload(Pool &pool, const Csr &src) {
    if (src.cols > CMASK || src.rows > CMASK)
        throw std::runtime_error("Feature extraction needs 24-bit coordinates");
    auto ptr = pool.alloc<int>(src.rows + 1), col = pool.alloc<int>(src.nnz);
    ck(cudaMemcpy(ptr, src.ptr.data(), sizeof(int) * (src.rows + 1), cudaMemcpyHostToDevice));
    ck(cudaMemcpy(col, src.idx.data(), sizeof(int) * src.nnz, cudaMemcpyHostToDevice));
    return {src.rows, src.cols, src.nnz, src.rows, ptr, col};
}

// The 16 windows start on 32-row boundaries for all three tile sizes.
__global__ void pack(Matrix src, Matrix dst) {
    int j = blockIdx.x;
    int groups = dst.rows / 32;
    int lo = groups * j / 16 * 32, hi = j == 15 ? dst.rows : groups * (j + 1) / 16 * 32;
    int gap = (src.rows - dst.rows) / 32;
    int shift = gap * j / 15 * 32, offset = 0;
    for (int k = 0; k < j; k++) {
        int d = gap * k / 15 * 32;
        offset += src.ptr[groups * (k + 1) / 16 * 32 + d] - src.ptr[groups * k / 16 * 32 + d];
    }
    int begin = src.ptr[lo + shift], end = src.ptr[hi + shift];
    for (int i = lo + threadIdx.x; i < hi; i += blockDim.x) {
        dst.ptr[i] = offset + (src.ptr[i + shift] - begin);
        if (i % 32 == 0)
            dst.delta[(i + shift) / 32] = shift / 32;
    }
    for (int i = begin + threadIdx.x; i < end; i += blockDim.x)
        dst.col[offset + (i - begin)] = src.col[i];
    if (j == 15 && threadIdx.x == 0)
        dst.ptr[hi] = offset + (end - begin);
}

Matrix sample(Pool &pool, Matrix src) {
    int r = std::max(10000, (src.rows + 9) / 10);
    if (r >= src.rows)
        return src;
    int groups = (src.rows + 31) / 32;
    Matrix a{r,
             src.cols,
             0,
             r + (src.rows - r) / 32 * 32,
             pool.alloc<int>(r + 1),
             pool.alloc<int>(src.z),
             pool.alloc<int>(groups)};
    ck(cudaMemsetAsync(a.delta, 0xff, groups * sizeof(int)));
    pack<<<16, BS>>>(src, a);
    // CUB needs the packed item count to size its sort.
    ck(cudaMemcpy(&a.z, a.ptr + r, sizeof(int), cudaMemcpyDeviceToHost));
    return a;
}

struct Stats {
    U row[3], col[3], hist[9][8];
    U tiles[9], pairs[9];
    unsigned max_pairs[9];
};
struct Grid {
    int *ptr, *col;
    int ntiles;
};

__device__ void addwarp(U x, U *p) {
    for (int d = 16; d; d >>= 1)
        x += __shfl_down_sync(~0u, x, d);
    if (!(threadIdx.x % 32) && x)
        atomicAdd(p, x);
}
__global__ void make_keys(int h, int rows, const int *ptr, const int *idx, U *key, int *last, Stats *s) {
    int r = blockIdx.x, lo = ptr[r], hi = ptr[r + 1], tr = r >> (h + 3);
    U sq = 0;
    for (int i = lo + threadIdx.x; i < hi; i += blockDim.x) {
        int c = idx[i];
        key[i] = (U(tr) << CBITS) | c;
        // Record which partial 8/16/32-wide K tiles touch the last window.
        // A's own input statistics still include columns past the row cutoff.
        if (c < rows && (c >> 5) == (rows >> 5)) {
            int bits = 4 | (int((c >> 4) == (rows >> 4)) << 1) | int((c >> 3) == (rows >> 3));
            atomicOr(last + tr, bits);
        }
        int j = h + 3;
        if (i == lo || (idx[i - 1] >> j) != (c >> j)) {
            int e = i + 1;
            while (e < hi && (idx[e] >> j) == (c >> j))
                ++e;
            sq += U(e - i) * (e - i);
        }
    }
    addwarp(sq, s->row + h);
}
__global__ void sorted_moments(int h, int z, const U *x, Stats *s) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    U sq = 0;
    if (i < z && (!i || x[i] != x[i - 1])) {
        int e = i + 1;
        while (e < z && x[e] == x[i])
            ++e;
        sq = U(e - i) * (e - i);
    }
    addwarp(sq, s->col + h);
}
__global__ void shift_keys(int z, int shift, const U *keys, U *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < z)
        out[i] = keys[i] >> shift;
}
__global__ void unpack(int q, int shift, int nr, const U *unique, const int *run, Grid g, Stats *s) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    __shared__ unsigned hist[8];
    if (threadIdx.x < 8)
        hist[threadIdx.x] = 0;
    __syncthreads();
    if (i < g.ntiles) {
        unsigned mask = (1u << (CBITS - shift)) - 1;
        g.col[i] = unique[i] & mask;
        int a = i ? int(unique[i - 1] >> (CBITS - shift)) : -1;
        int b = int(unique[i] >> (CBITS - shift));
        for (int r = a + 1; r <= b; r++)
            g.ptr[r] = i;
        if (i + 1 == g.ntiles)
            for (int r = b + 1; r <= nr; r++)
                g.ptr[r] = i + 1;
        int bin = min(7, 31 - __clz(run[i]));
        atomicAdd(hist + bin, 1u);
    }
    __syncthreads();
    if (threadIdx.x < 8)
        atomicAdd(s->hist[q] + threadIdx.x, U(hist[threadIdx.x]));
}
// A warp walks a row of the right grid. Accumulators never leave the sampled k range.
__global__ void matched(int q, int nr, int nc, int cutoff, Grid a, Grid b, const int *last,
                        const int *delta, Stats *s, unsigned *scratch, unsigned *indices) {
    extern __shared__ unsigned local[];
    unsigned *counter = scratch ? scratch + size_t(blockIdx.x) * nc : local;
    __shared__ unsigned used;
    unsigned *touched = indices ? indices + size_t(blockIdx.x) * nc : nullptr;
    int w = q % 3, shift = 3 + w, nk = (cutoff + (1 << shift) - 1) >> shift;
    U nonempty = 0, pairs = 0;
    unsigned mx = 0;
    for (int r = blockIdx.x; r < nr; r += gridDim.x) {
        if (touched) {
            if (threadIdx.x == 0)
                used = 0;
        } else {
            for (int c = threadIdx.x; c < nc; c += blockDim.x)
                counter[c] = 0;
        }
        __syncthreads();
        for (int j = a.ptr[r] + threadIdx.x / 32; j < a.ptr[r + 1]; j += blockDim.x / 32) {
            int k = a.col[j];
            if (k >= nk || (k == (cutoff >> shift) && !(last[r] & (1 << w))))
                continue;
            if (delta) {
                int displacement = delta[k >> (2 - w)];
                if (displacement < 0)
                    continue;
                k -= displacement << (2 - w);
            }
            for (int p = b.ptr[k] + threadIdx.x % 32; p < b.ptr[k + 1]; p += 32) {
                unsigned x = atomicAdd(counter + b.col[p], 1u);
                if (touched && x == 0)
                    touched[atomicAdd(&used, 1u)] = b.col[p];
                nonempty += (x == 0);
                pairs++;
                mx = max(mx, x + 1);
            }
        }
        __syncthreads();
        // Wide matrices can have >1M tile columns. Reset distinct hits only.
        if (touched) {
            for (unsigned j = threadIdx.x; j < used; j += blockDim.x)
                counter[touched[j]] = 0;
            __syncthreads();
        }
    }
    addwarp(nonempty, s->tiles + q);
    addwarp(pairs, s->pairs + q);
    for (int d = 16; d; d >>= 1)
        mx = max(mx, __shfl_down_sync(~0u, mx, d));
    if (threadIdx.x % 32 == 0)
        atomicMax(s->max_pairs + q, mx);
}

// SVM and Qwen use the full square matrix and the same checkpoint feature order.
struct Moments {
    U squares, zeros;
    int low, high;
};
struct Product {
    U bins[3], tiles, flops, matches;
    int max_matches;
    unsigned max_work;
};

__device__ void observe(Moments &s, int v) {
    atomicAdd(&s.squares, U(v) * v);
    if (!v)
        atomicAdd(&s.zeros, 1ull);
    atomicMin(&s.low, v);
    atomicMax(&s.high, v);
}

__global__ void degrees(Grid g, const int *length, int *columns, Moments *stats) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < g.ntiles) {
        observe(stats[0], length[i]);
        atomicAdd(columns + g.col[i], 1);
    }
}

__device__ double rounded(double v, double scale) {
    return nearbyint(v * scale) / scale;
}

__device__ void describe(double *out, const Moments &s, double mean, int n) {
    double sd = sqrt(fmax(0., double(s.squares) / n - __dmul_rn(mean, mean)));
    out[0] = rounded(mean, 1e4);
    out[1] = s.high;
    out[2] = s.low;
    out[3] = rounded(sd, 1e4);
    out[4] = rounded(sd / mean, 1e4);
}

__global__ void summarize(Grid g, int nr, int nc, const int *columns, Moments *stats) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nr)
        observe(stats[1], g.ptr[i + 1] - g.ptr[i]);
    if (i < nc)
        observe(stats[2], columns[i]);
}

__global__ void write_tiles(Grid g, int nr, int nc, int z, int q, const Moments *stats, const Stats *s,
                            double *out) {
    constexpr int order[] = {0, 2, 7, 1, 3, 4, 8, 5, 6};
    int h = q / 3, w = q % 3, cap = (8 << h) * (8 << w);
    double mean = double(z) / g.ntiles;
    for (int t = 0; t < 2; t++) {
        int rows = t ? nc : nr;
        double *f = out + 5 + 23 * (t ? 9 + order[w * 3 + h] : order[q]);
        f[0] = g.ntiles;
        f[1] = rounded(g.ntiles / (double(nr) * nc), 1e6);
        describe(f + 2, stats[0], mean, g.ntiles);
        f[7] = rounded(mean / cap, 1e6);
        f[8] = rounded(double(stats[0].high) / cap, 1e6);
        describe(f + 9, stats[1 + t], double(g.ntiles) / rows, rows);
        f[14] = rounded(double(stats[1 + t].zeros) / rows, 1e6);
        for (int i = 0; i < 8; i++)
            f[15 + i] = s->hist[q][i];
    }
}

// Preserve the probe's first-encounter order for FP32 accumulation.
__global__ void first_entry(Matrix a, Grid g, int m, int *first, int2 *tiles, const int *length) {
    int r = blockIdx.x;
    for (int j = g.ptr[r] + threadIdx.x; j < g.ptr[r + 1]; j += blockDim.x) {
        tiles[j] = make_int2(g.col[j], length[j]);
        for (int k = r * m; k < min((r + 1) * m, a.rows); k++) {
            int lo = a.ptr[k], hi = a.ptr[k + 1];
            while (lo < hi) {
                int mid = lo + (hi - lo) / 2;
                if (a.col[mid] < g.col[j] * m)
                    lo = mid + 1;
                else
                    hi = mid;
            }
            if (lo < a.ptr[k + 1] && a.col[lo] / m == g.col[j]) {
                first[j] = lo;
                break;
            }
        }
    }
}

// Each tile row contains distinct columns. Finish one inner tile before the next.
struct Accumulator {
    int count;
    float work;
};
__global__ void square_stats(int rows, int m, const int *ptr, const int2 *tiles, Accumulator *scratch,
                             int *indices, Product *s) {
    auto row = scratch + size_t(blockIdx.x) * rows;
    auto touched = indices + size_t(blockIdx.x) * rows;
    __shared__ int used;
    U total = 0;
    for (int r = blockIdx.x; r < rows; r += gridDim.x) {
        if (!threadIdx.x)
            used = 0;
        __syncthreads();
        for (int j = ptr[r]; j < ptr[r + 1]; j++) {
            auto a = tiles[j];
            for (int p = ptr[a.x] + threadIdx.x; p < ptr[a.x + 1]; p += blockDim.x) {
                auto b = tiles[p];
                auto &v = row[b.x];
                if (v.count == 0)
                    touched[atomicAdd(&used, 1)] = b.x;
                ++v.count;
                v.work += a.y * b.y;
                total += a.y * b.y;
            }
            __syncthreads();
        }
        if (!threadIdx.x)
            atomicAdd(&s->tiles, U(used));
        for (int j = threadIdx.x; j < used; j += blockDim.x) {
            auto &v = row[touched[j]];
            float empty = expf(-v.work / (m * m * m));
            if (empty < 0.875f)
                atomicAdd(s->bins + (empty < 0.0625f ? 2 : empty < 0.125f ? 1 : 0), 1ull);
            atomicAdd(&s->matches, U(v.count));
            atomicMax(&s->max_matches, v.count);
            atomicMax(&s->max_work, __float_as_uint(v.work));
            v = {};
        }
        __syncthreads();
    }
    addwarp(total, &s->flops);
}

__global__ void write_product(Product *p, int h, double *out) {
    double *f = out + 419 + h * 9;
    f[0] = 0;
    for (int i = 0; i < 3; i++)
        f[i + 1] = p->bins[i];
    f[4] = p->tiles;
    f[5] = p->flops;
    f[6] = rounded(float(double(p->matches) / p->tiles), 100);
    f[7] = p->max_matches;
    f[8] = __uint_as_float(p->max_work);
}

void full_stats(Matrix a, Grid g, int nr, int nc, int q, int *length, Stats *stat, double *out) {
    Pool pool;
    int *columns = pool.alloc<int>(nc);
    auto stats = pool.alloc<Moments>(3);
    ck(cudaMemsetAsync(columns, 0, nc * sizeof(int)));
    ck(cudaMemsetAsync(stats, 0, 3 * sizeof(Moments)));
    for (int i = 0; i < 3; i++)
        ck(cudaMemsetAsync(&stats[i].low, 0x7f, sizeof(int)));
    degrees<<<(g.ntiles + BS - 1) / BS, BS>>>(g, length, columns, stats);
    summarize<<<(std::max(nr, nc) + BS - 1) / BS, BS>>>(g, nr, nc, columns, stats);
    write_tiles<<<1, 1>>>(g, nr, nc, a.z, q, stats, stat, out);
    if (q % 4)
        return;
    int *first = pool.alloc<int>(g.ntiles);
    auto tiles = pool.alloc<int2>(g.ntiles);
    int h = q / 4, m = 8 << h;
    first_entry<<<nr, BS>>>(a, g, m, first, tiles, length);
    thrust::sort_by_key(thrust::device, first, first + g.ntiles, tiles);
    int blocks = std::min({nr, 1024, int((512ull << 20) / (12ull * nr))});
    size_t slots = size_t(blocks) * nr;
    auto scratch = pool.alloc<Accumulator>(slots);
    auto p = pool.alloc<Product>(1);
    ck(cudaMemsetAsync(p, 0, sizeof(Product)));
    ck(cudaMemsetAsync(scratch, 0, slots * sizeof(Accumulator)));
    square_stats<<<blocks, 128>>>(nr, m, g.ptr, tiles, scratch, pool.alloc<int>(slots), p);
    write_product<<<1, 1>>>(p, h, out);
}

struct TileStats {
    Grid g[9]{};
    int *last[3]{};
    int R[3], C[3];
    Stats *stat;
    TileStats(Pool &pool, Matrix a, int cutoff, double *full = nullptr) {
        int z = a.z, blocks = (z + BS - 1) / BS;
        stat = pool.alloc<Stats>(1);
        ck(cudaMemset(stat, 0, sizeof(Stats)));
        U *x = pool.alloc<U>(z), *sorted = pool.alloc<U>(z), *uni = pool.alloc<U>(z);
        int *length = pool.alloc<int>(z), *groups = pool.alloc<int>(1);
        // Each key packs a tile-row ID above the raw 24-bit column.
        int key_bits = CBITS;
        for (int v = (a.rows - 1) / 8; v; v >>= 1)
            ++key_bits;
        size_t sort_size = 0, rle_size = 0;
        ck(cub::DeviceRadixSort::SortKeys(nullptr, sort_size, x, sorted, z, 0, key_bits));
        ck(cub::DeviceRunLengthEncode::Encode(nullptr, rle_size, x, uni, length, groups, z));
        auto scratch = pool.alloc<char>(std::max(sort_size, rle_size));
        for (int w = 0; w < 3; ++w)
            C[w] = (a.cols + (8 << w) - 1) / (8 << w);
        for (int h = 0; h < 3; h++) {
            int side = 8 << h;
            R[h] = (a.rows + side - 1) / side;
            last[h] = pool.alloc<int>(R[h]);
            ck(cudaMemset(last[h], 0, 4 * R[h]));
            make_keys<<<a.rows, BS>>>(h, cutoff, a.ptr, a.col, x, last[h], stat);
            ck(cub::DeviceRadixSort::SortKeys(scratch, sort_size, x, sorted, z, 0, key_bits));
            if (!full)
                sorted_moments<<<blocks, BS>>>(h, z, sorted, stat);
            for (int w = 0; w < 3; w++) {
                int q = h * 3 + w;
                shift_keys<<<blocks, BS>>>(z, 3 + w, sorted, x);
                ck(cub::DeviceRunLengthEncode::Encode(scratch, rle_size, x, uni, length, groups, z));
                // Read only the allocation size for this grid.
                ck(cudaMemcpy(&g[q].ntiles, groups, 4, cudaMemcpyDeviceToHost));
                Pool temporary;
                Pool &storage = full ? temporary : pool;
                g[q].ptr = storage.alloc<int>(R[h] + 1);
                g[q].col = storage.alloc<int>(g[q].ntiles);
                unpack<<<(g[q].ntiles + BS - 1) / BS, BS>>>(q, 3 + w, R[h], uni, length, g[q], stat);
                if (full)
                    full_stats(a, g[q], R[h], C[w], q, length, stat, full);
            }
        }
    }
};

__global__ void basic_features(Matrix a, double *out) {
    double density = a.z / (double(a.rows) * a.cols);
    out[0] = a.rows;
    out[1] = a.cols;
    out[2] = a.z;
    out[3] = rounded(density, pow(10., 6 - floor(log10(density))));
    out[4] = rounded(double(a.z) / a.rows, 100);
}

void full_features(const char *path, double *out) {
    Workspace workspace;
    Pool pool;
    auto a = upload(pool, Csr(path));
    if (a.rows != a.cols || !a.z)
        throw std::runtime_error("Expected a nonempty square matrix");
    basic_features<<<1, 1>>>(a, out);
    TileStats tiles(pool, a, a.rows, out);
    ck(cudaGetLastError());
}

__device__ void input_features(double *f, const Stats *s, int z, int h, int w) {
    int q = 3 * h + w;
    U n = 0;
    for (auto count : s->hist[q])
        n += count;
    f[0] = n;
    f[1] = n ? 1. - double(z) / (n * (8 << h) * (8 << w)) : 1.;
    for (int i = 0; i < 2; i++) {
        U size = n * (8 << (i ? w : h)), sq = i ? s->col[h] : s->row[w];
        double mean = size ? double(z) / size : 0.;
        f[2 + i * 2] = mean;
        f[3 + i * 2] = size ? sqrt(fmax(0., fma(-mean, mean, double(sq) / size))) : 0.;
    }
    for (int i = 0; i < 8; i++)
        f[6 + i] = s->hist[q][i];
}

__global__ void finish(double *out, const Stats *a, const Stats *b, int za, int zb) {
    int q = threadIdx.x, h = q / 3, w = q % 3;
    double *f = out + 31 * q;
    input_features(f, a, za, h, w);
    input_features(f + 14, b, zb, w, h);
    f[28] = a->tiles[q];
    f[29] = a->tiles[q] ? double(a->pairs[q]) / a->tiles[q] : 0.;
    f[30] = a->max_pairs[q];
}

void extract(Matrix src, Matrix other, double *out) {
    Pool pool;
    Matrix a = sample(pool, src), b = src.ptr == other.ptr ? a : sample(pool, other);
    if (a.z && b.z) {
        TileStats left(pool, a, b.cutoff);
        std::unique_ptr<TileStats> rhs;
        if (a.ptr != b.ptr)
            rhs.reset(new TileStats(pool, b, b.cutoff));
        auto &right = rhs ? *rhs : left;
        int *C = right.C, *R = left.R;
        Stats *stat = left.stat;
        // Fixed budget for the two 32-bit arrays, independent of matrix width.
        constexpr size_t max_slots = (512ull << 20) / (2 * sizeof(unsigned));
        const int large_blocks = std::min(128, int(max_slots / C[0]));
        const size_t slots = C[0] > 8192 ? size_t(large_blocks) * C[0] : 0;
        unsigned *counter = slots ? pool.alloc<unsigned>(slots) : nullptr;
        unsigned *indices = slots ? pool.alloc<unsigned>(slots) : nullptr;
        if (slots)
            ck(cudaMemset(counter, 0, slots * sizeof(unsigned)));
        for (int h = 0; h < 3; h++)
            for (int w = 0; w < 3; w++) {
                int q = h * 3 + w;
                bool broad = C[h] > 8192;
                int num_blocks = std::min(broad ? large_blocks : 1250, R[h]);
                matched<<<num_blocks, BS, broad ? 0 : 4 * C[h]>>>(
                    q, R[h], C[h], b.cutoff, left.g[q], right.g[3 * w + h], left.last[h], b.delta, stat,
                    broad ? counter : nullptr, broad ? indices : nullptr);
            }
        finish<<<1, 9>>>(out, stat, right.stat, a.z, b.z);
    } else {
        auto zero = pool.alloc<Stats>(1);
        ck(cudaMemsetAsync(zero, 0, sizeof(Stats)));
        finish<<<1, 9>>>(out, zero, zero, 0, 0);
    }
    ck(cudaGetLastError());
}

void extract_device(const char *path, const char *right, int passes, double *out, int *info, float *times) {
    Workspace workspace;
    Pool pool;
    auto a = upload(pool, Csr(path)), b = right ? upload(pool, Csr(right)) : a;
    if (a.cols != b.rows)
        throw std::runtime_error("Incompatible input shapes");
    info[0] = a.rows;
    info[1] = a.z;
    extract(a, b, out);
    if (!passes)
        return;
    cudaEvent_t start, stop;
    ck(cudaEventCreate(&start));
    ck(cudaEventCreate(&stop));
    for (int i = 0; i < passes; ++i) {
        ck(cudaEventRecord(start));
        extract(a, b, out);
        ck(cudaEventRecord(stop));
        ck(cudaEventSynchronize(stop));
        ck(cudaEventElapsedTime(times + i, start, stop));
    }
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
}

int extract_features(int passes) try {
    ck(cudaSetDevice(0));
    Pool pool;
    double *out = pool.alloc<double>(279);
    std::string path;
    while (std::getline(std::cin, path)) {
        auto split = path.find('\t');
        int info[2];
        std::vector<float> times(passes);
        extract_device(path.substr(0, split).c_str(),
                       split == std::string::npos ? nullptr : path.c_str() + split + 1, passes, out, info,
                       times.data());
        double features[279];
        ck(cudaMemcpy(features, out, sizeof(features), cudaMemcpyDeviceToHost));
        std::sort(times.begin(), times.end());
        std::cout << info[0] << " " << info[1] << " " << std::setprecision(17)
                  << (times[(passes - 1) / 2] + times[passes / 2]) / 2;
        for (double x : features)
            std::cout << " " << x;
        std::cout << std::endl;
    }
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    return 1;
}

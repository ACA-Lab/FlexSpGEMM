#include "csr.hpp"
#include <algorithm>
#include <vector>

// Original rows [begin, end) map to compact rows starting at packed.
// All shifts are multiples of 32 to preserve the original 8/16/32 tile boundaries.
struct Window {
    int begin, end, packed;
};

constexpr int sample_rows(int n) { return std::min(n, std::max(10000, n / 10 + (n % 10 != 0))); }

inline std::vector<Window> windows(int n) {
    const int r = sample_rows(n);
    constexpr int segments = 16;
    std::vector<Window> spans;
    if (n == r)
        return {{0, n, 0}};
    for (int j = 0; j < segments; ++j) {
        const int lo = (r / 32 * j / segments) * 32;
        const int hi = j + 1 == segments ? r : (r / 32 * (j + 1) / segments) * 32;
        const int shift = ((n - r) / 32 * j / (segments - 1)) * 32;
        if (!spans.empty() && spans.back().end == lo + shift)
            spans.back().end = hi + shift;
        else
            spans.push_back({lo + shift, hi + shift, lo});
    }
    return spans;
}

#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <cstdint>
#include <cmath>
#include <chrono>
#include <iostream>
#include <iomanip>
#include <stdexcept>
#include <array>
#include <memory>

using U = unsigned long long;
constexpr int BS = 256, CBITS = 24;
constexpr U CMASK = (1ull << CBITS) - 1;
void ck(cudaError_t e) {
    if (e != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(e));
}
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
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}
struct Layout {
    Window ranges[16];
};

// Stage only the requested row-pointer ranges and their original indices.
// Host staging and packing are measured separately from GPU feature extraction.
struct Source {
    int rows, cols, z = 0, nranges, cutoff;
    Layout layout{};
    std::vector<int> ptr, col;
    struct Chunk {
        std::vector<int> ptr, col;
    };
    std::vector<Chunk> chunks;

    int full_rows, full_nnz;
    explicit Source(const std::string &path){
        Csr src(path);
        if(src.cols>CMASK || src.rows>CMASK) throw std::runtime_error("Feature extraction needs 24-bit coordinates");
        cols=src.cols;
        full_rows=src.rows;
        full_nnz=src.idx.size();
        rows=sample_rows(src.rows);
        const auto spans=windows(src.rows);
        nranges=int(spans.size());
        std::copy(spans.begin(),spans.end(),layout.ranges);
        cutoff=spans.back().end;
        for(auto w:spans){
            auto start=src.ptr[w.begin], end=src.ptr[w.end];
            chunks.push_back({{src.ptr.begin()+w.begin,src.ptr.begin()+w.end+1},
                              {src.idx.begin()+start,src.idx.begin()+end}});
            z+=end-start;
        }
        ptr.resize(rows+1);col.resize(z);
    }
    void pack() {
        int offset = 0;
        for (int j = 0; j < nranges; ++j) {
            auto w = layout.ranges[j];
            const auto &part = chunks[j];
            for (int i = 0; i < w.end - w.begin; ++i)
                ptr[w.packed + i] = offset + (part.ptr[i] - part.ptr.front());
            std::copy(part.col.begin(), part.col.end(), col.begin() + offset);
            offset += int(part.col.size());
        }
        ptr[rows] = offset;
    }
};

// Each selected window starts on an original 32-row boundary. One displacement
// per original 32-row group is enough for all 8-, 16- and 32-wide K tiles.
__global__ void displacements(int *delta, Layout layout) {
    const auto w = layout.ranges[blockIdx.x];
    for (int group = w.begin / 32 + threadIdx.x; group < (w.end + 31) / 32; group += blockDim.x)
        delta[group] = (w.begin - w.packed) / 32;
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

struct TileStats {
    Grid g[9]{};
    int *last[3]{};
    int R[3], C[3];
    Stats *stat;
    TileStats(Pool& pool, const Source& a,int cutoff) {
        int z = a.z, blocks = (z + BS - 1) / BS;
        int *ptr = pool.alloc<int>(a.rows + 1), *idx = pool.alloc<int>(z);
        ck(cudaMemcpy(ptr, a.ptr.data(), 4 * (a.rows + 1), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(idx, a.col.data(), 4LL * z, cudaMemcpyHostToDevice));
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
        for (int h = 0; h < 3; h++) {
            int side = 8 << h;
            R[h] = (a.rows + side - 1) / side;
            C[h] = (a.cols + side - 1) / side;
            last[h] = pool.alloc<int>(R[h]);
            ck(cudaMemset(last[h], 0, 4 * R[h]));
            make_keys<<<a.rows, BS>>>(h, cutoff, ptr, idx, x, last[h], stat);
            ck(cub::DeviceRadixSort::SortKeys(scratch, sort_size, x, sorted, z, 0, key_bits));
            sorted_moments<<<blocks, BS>>>(h, z, sorted, stat);
            for (int w = 0; w < 3; w++) {
                int q = h * 3 + w;
                shift_keys<<<blocks, BS>>>(z, 3 + w, sorted, x);
                ck(cub::DeviceRunLengthEncode::Encode(scratch, rle_size, x, uni, length, groups, z));
                ck(cudaMemcpy(&g[q].ntiles, groups, 4, cudaMemcpyDeviceToHost));
                g[q].ptr = pool.alloc<int>(R[h] + 1);
                g[q].col = pool.alloc<int>(g[q].ntiles);
                unpack<<<(g[q].ntiles + BS - 1) / BS, BS>>>(q, 3 + w, R[h], uni, length, g[q], stat);
            }
        }

    }
};

std::vector<double> extract(const Source &a,const Source &b) {
    Stats host{},other{};
    if (a.z && b.z) {
        Pool pool;
        TileStats left(pool,a,b.cutoff);
        std::unique_ptr<TileStats> rhs;
        if(&a!=&b)rhs.reset(new TileStats(pool,b,b.cutoff));
        auto& right=rhs?*rhs:left;
        int *C=right.C, *R=left.R;
        Stats *stat=left.stat;
        int *delta = nullptr;
        if (b.nranges > 1) {
            int blocks32 = (a.cols + 31) / 32;
            delta = pool.alloc<int>(blocks32);
            ck(cudaMemset(delta, 0xff, 4LL * blocks32));
            displacements<<<b.nranges, BS>>>(delta, b.layout);
        }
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
                    q, R[h], C[h], b.cutoff, left.g[q], right.g[3 * w + h], left.last[h], delta, stat,
                    broad ? counter : nullptr, broad ? indices : nullptr);
            }
        ck(cudaMemcpy(&other,right.stat,sizeof(Stats),cudaMemcpyDeviceToHost));
        ck(cudaGetLastError());
        ck(cudaMemcpy(&host, stat, sizeof(Stats), cudaMemcpyDeviceToHost));
    }
    ck(cudaDeviceSynchronize());
    std::vector<double> f;
    f.reserve(279);
    auto input = [&](const Source &a,const Stats &host,int h, int w) {
        int q = 3 * h + w;
        U n = 0;
        for (auto z : host.hist[q])
            n += z;
        f.push_back(n);
        f.push_back(n ? 1. - double(a.z) / (n * (8 << h) * (8 << w)) : 1.);
        auto moments = [&](U sq, U size) {
            double mean = size ? double(a.z) / size : 0.;
            f.push_back(mean);
            f.push_back(size ? std::sqrt(std::max(0., double(sq) / size - mean * mean)) : 0.);
        };
        moments(host.row[w], n * (8 << h));
        moments(host.col[h], n * (8 << w));
        for (auto z : host.hist[q])
            f.push_back(z);
    };
    for (int h = 0; h < 3; h++)
        for (int w = 0; w < 3; w++) {
            int q = 3 * h + w;
            input(a,host,h, w);
            input(b,other,w, h);
            f.push_back(host.tiles[q]);
            f.push_back(host.tiles[q] ? double(host.pairs[q]) / host.tiles[q] : 0.);
            f.push_back(host.max_pairs[q]);
        }
    return f;
}

int extract_features(int passes) {
    try {
        ck(cudaSetDevice(0));
        cudaMemPool_t pool;
        ck(cudaDeviceGetDefaultMemPool(&pool, 0));
        U cap = 3ull << 30;
        ck(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &cap));
        std::string path;
        while (std::getline(std::cin, path)) {
            auto split=path.find('\t');
            Source input(path.substr(0,split));
            std::unique_ptr<Source> rhs;
            if(split!=std::string::npos)rhs.reset(new Source(path.substr(split+1)));
            auto& right=rhs?*rhs:input;
            if(input.cols!=right.full_rows)throw std::runtime_error("Incompatible input shapes");
            input.pack();
            if(rhs)rhs->pack();
            auto features = extract(input,right);
            std::vector<double> times(passes);
            for (int i = 0; i < passes; ++i) {
                auto start = Clock::now();
                input.pack();
                if(rhs)rhs->pack();
                extract(input,right);
                times[i] = elapsed(start);
            }
            std::sort(times.begin(), times.end());
            std::cout << input.full_rows << " " << input.full_nnz << " "
                      << std::setprecision(17) << (times[(passes - 1) / 2] + times[passes / 2]) / 2;
            for (double x : features)
                std::cout << " " << x;
            std::cout << std::endl;
        }
    } catch (const std::exception &e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }
    return 0;
}

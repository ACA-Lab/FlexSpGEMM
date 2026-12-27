#include <cuda_runtime.h>
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#include <thrust/device_vector.h>
#include <stdexcept>
#include <string>

void extract_device(const char *, const char *, int, double *, int *, float *);
void full_features(const char *, double *);

namespace {
void check(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

struct Event {
    cudaEvent_t event;
    Event() { check(cudaEventCreate(&event)); }
    ~Event() { cudaEventDestroy(event); }
};

// Both selectors return an index in the same 9 shapes x 9 thresholds grid.
template <class T> __global__ void select_best(const T *scores, int n, const int *labels, int *out) {
    int winner = 0;
    for (int i = 1; i < n; ++i)
        if (scores[i] > scores[winner])
            winner = i;
    *out = labels ? labels[winner] : winner;
}

template <class Predict> void measure(Predict predict, int passes, float *ms, int *label) {
    thrust::device_vector<int> result(1);
    int *out = result.data().get();
    predict(out);
    if (passes) {
        Event start, stop;
        for (int i = 0; i < passes; ++i) {
            check(cudaEventRecord(start.event));
            predict(out);
            check(cudaEventRecord(stop.event));
            check(cudaEventSynchronize(stop.event));
            check(cudaEventElapsedTime(ms + i, start.event, stop.event));
        }
    }
    check(cudaMemcpy(label, out, sizeof(int), cudaMemcpyDeviceToHost));
}

// C_62 input: matrix features, hardware, candidate, tile features, relative statistics.
__global__ void candidates(const double *input, float *rows) {
    constexpr int relative[] = {0, 1, 2, 4, 14, 15, 16, 18, 28, 29, 30};
    int id = blockIdx.x, tile = id / 9, k = threadIdx.x;
    float *x = rows + id * 330;
    if (k < 284)
        x[k] = input[k];
    if (k == 0) {
        int m = 8 << (tile / 3);
        x[284] = m;
        x[285] = 8 << (tile % 3);
        x[286] = id % 9;
        x[287] = m * m * (id % 9) / 8;
    }
    if (k < 31)
        x[288 + k] = input[tile * 31 + k];
    if (k < 11) {
        int f = relative[k];
        float sum = 0;
        for (int i = 0; i < 9; ++i)
            sum += float(input[i * 31 + f]);
        x[319 + k] = float(input[tile * 31 + f]) / fmaxf(1e-12f, sum / 9);
    }
}

__global__ void rank_trees(const float *rows, const int *roots, int trees, const int3 *nodes,
                           const double *values, double *scores) {
    using Reduce = cub::BlockReduce<double, 256>;
    __shared__ typename Reduce::TempStorage storage;
    const float *x = rows + blockIdx.x * 330;
    double sum = 0;
    for (int t = threadIdx.x; t < trees; t += blockDim.x) {
        int p = roots[t];
        while (nodes[p].x >= 0) {
            int3 node = nodes[p];
            p = x[node.x] <= values[p] ? node.y : node.z;
        }
        sum += values[p];
    }
    double score = Reduce(storage).Sum(sum);
    if (threadIdx.x == 0)
        scores[blockIdx.x] = score;
}

__global__ void standardize(const double *input, const int *order, const double *mean, const double *scale,
                            int n, double *x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        x[i] = (input[order[i]] - mean[i]) / scale[i];
}

// One warp per support vector.
__global__ void rbf(const double *x, const double *sv, int width, int count, double gamma,
                    double *similarity) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= count)
        return;
    int lane = threadIdx.x % 32;
    double sum = 0;
    for (int i = lane; i < width; i += 32) {
        double d = x[i] - sv[row * width + i];
        sum += d * d;
    }
    for (int d = 16; d; d /= 2)
        sum += __shfl_down_sync(0xffffffff, sum, d);
    if (!lane)
        similarity[row] = exp(-gamma * sum);
}

// libsvm stores the two classes' coefficients in rows b-1 and a.
__global__ void vote(const int2 *pairs, int n, const int *offset, const double *coefficient, int count,
                     const double *bias, const double *similarity, int *votes) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n)
        return;
    int a = pairs[p].x, b = pairs[p].y;
    double s = bias[p];
    for (int i = offset[a]; i < offset[a + 1]; ++i)
        s += coefficient[(b - 1) * count + i] * similarity[i];
    for (int i = offset[b]; i < offset[b + 1]; ++i)
        s += coefficient[a * count + i] * similarity[i];
    atomicAdd(votes + (s > 0 ? a : b), 1);
}

thread_local std::string error;
} // namespace

extern "C" const char *lightgbm(int gpu, int *label, int passes, float *ms, int trees, int size,
                                const char *left, const char *right, int *info, float *times,
                                const int *roots, const int3 *nodes, const double *values,
                                const double *hardware) try {
    check(cudaSetDevice(gpu));
    thrust::device_vector<int> root(roots, roots + trees);
    thrust::device_vector<int3> node(nodes, nodes + size);
    thrust::device_vector<double> value(values, values + size), scores(81);
    thrust::device_vector<float> rows(81 * 330);
    thrust::device_vector<double> input(284);
    check(cudaMemcpy(input.data().get() + 279, hardware, 5 * sizeof(double), cudaMemcpyHostToDevice));
    extract_device(left, right, passes, input.data().get(), info, times);
    measure(
        [&](int *out) {
            candidates<<<81, 288>>>(input.data().get(), rows.data().get());
            rank_trees<<<81, 256>>>(rows.data().get(), root.data().get(), trees, node.data().get(),
                                    value.data().get(), scores.data().get());
            select_best<<<1, 1>>>(scores.data().get(), 81, nullptr, out);
        },
        passes, ms, label);
    return nullptr;
} catch (const std::exception &e) {
    error = e.what();
    return error.c_str();
}

extern "C" const char *svm(int gpu, int *labels, int samples, int count, int width, int classes,
                           double gamma, const char **paths, const int *columns, const double *hardware,
                           const double *mean, const double *scale, const double *sv, const double *coef,
                           const double *bias, const int *ids, const int *offsets, const int2 *pairs) try {
    check(cudaSetDevice(gpu));
    int n = classes * (classes - 1) / 2;
    thrust::device_vector<double> avg(mean, mean + width), stddev(scale, scale + width);
    thrust::device_vector<double> vectors(sv, sv + count * width), similarity(count);
    thrust::device_vector<double> weights(coef, coef + (classes - 1) * count), intercept(bias, bias + n);
    thrust::device_vector<int> id(ids, ids + classes), offset(offsets, offsets + classes + 1),
        votes(classes), results(samples);
    thrust::device_vector<int2> pair(pairs, pairs + n);
    thrust::device_vector<double> x(width), input(451);
    thrust::device_vector<int> order(columns, columns + width);
    check(cudaMemcpy(input.data().get() + 446, hardware, 5 * sizeof(double), cudaMemcpyHostToDevice));
    for (int i = 0; i < samples; ++i) {
        full_features(paths[i], input.data().get());
        check(cudaMemsetAsync(votes.data().get(), 0, classes * sizeof(int)));
        standardize<<<(width + 255) / 256, 256>>>(input.data().get(), order.data().get(), avg.data().get(),
                                                  stddev.data().get(), width, x.data().get());
        rbf<<<(count + 7) / 8, 256>>>(x.data().get(), vectors.data().get(), width, count, gamma,
                                      similarity.data().get());
        vote<<<(n + 255) / 256, 256>>>(pair.data().get(), n, offset.data().get(), weights.data().get(),
                                       count, intercept.data().get(), similarity.data().get(),
                                       votes.data().get());
        select_best<<<1, 1>>>(votes.data().get(), classes, id.data().get(), results.data().get() + i);
    }
    check(cudaMemcpy(labels, results.data().get(), samples * sizeof(int), cudaMemcpyDeviceToHost));
    return nullptr;
} catch (const std::exception &e) {
    error = e.what();
    return error.c_str();
}

// Qwen encodes digits individually. Match the checkpoint's decimal formatting,
// including scientific notation below 1e-4 and the .0 suffix on float counts.
__device__ int number_tokens(int index, double x, const int *alphabet, int *out) {
    int exponent = x > 0 ? int(floor(log10(x))) : 0;
    bool scientific = exponent < -4;
    int places = index < 3 ? 0 : index == 3 ? 6 - exponent : 6;
    if (scientific)
        places += exponent;
    if (scientific)
        x *= pow(10., -exponent);
    if (x == floor(x))
        places = 0;
    auto digits = __double2ull_rn(x * pow(10., places));
    while (places && digits % 10 == 0) {
        digits /= 10;
        --places;
    }
    int n = 0;
    do {
        if (places && n == places)
            out[n++] = alphabet[10];
        out[n++] = alphabet[digits % 10];
        digits /= 10;
    } while (digits || n <= places);
    for (int j = 0; j < n / 2; j++) {
        int v = out[j];
        out[j] = out[n - 1 - j];
        out[n - 1 - j] = v;
    }
    if (scientific) {
        out[n++] = alphabet[11];
        out[n++] = alphabet[12];
        out[n++] = alphabet[-exponent / 10];
        out[n++] = alphabet[-exponent % 10];
    } else if (!places && index >= 3) {
        out[n++] = alphabet[10];
        out[n++] = alphabet[0];
    }
    return n;
}

__global__ void encode(const double *features, const int *text, const int *offsets, const int *alphabet,
                       long long *tokens, int *length) {
    using Scan = cub::BlockScan<int, 512>;
    __shared__ Scan::TempStorage storage;
    int i = threadIdx.x, number[32], start;
    int count = i < 446 ? number_tokens(i, features[i], alphabet, number) : 0;
    int fixed = i <= 446 ? offsets[i + 1] - offsets[i] : 0;
    Scan(storage).ExclusiveSum(count + fixed, start);
    if (i > 446)
        return;
    for (int j = 0; j < fixed; j++)
        tokens[start++] = text[offsets[i] + j];
    for (int j = 0; j < count; j++)
        tokens[start++] = number[j];
    if (i == 446)
        *length = start;
}

extern "C" const char *prompt(int gpu, const char *path, const int *text, const int *offsets,
                              const int *alphabet, long long *tokens, int *length) try {
    check(cudaSetDevice(gpu));
    thrust::device_vector<double> features(446);
    thrust::device_vector<int> size(1);
    full_features(path, features.data().get());
    encode<<<1, 512>>>(features.data().get(), text, offsets, alphabet, tokens, size.data().get());
    check(cudaMemcpy(length, size.data().get(), sizeof(int), cudaMemcpyDeviceToHost));
    return nullptr;
} catch (const std::exception &e) {
    error = e.what();
    return error.c_str();
}

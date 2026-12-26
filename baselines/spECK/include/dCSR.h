#pragma once

#include <cstddef>
#include <algorithm>

#include <cuda_runtime.h>

template <typename T> struct dCSR {
    size_t rows, cols, nnz;

    T *data;
    unsigned int *row_offsets;
    unsigned int *col_ids;

    dCSR() : rows(0), cols(0), nnz(0), data(nullptr), row_offsets(nullptr), col_ids(nullptr) {}
    void alloc(size_t r, size_t c, size_t n, bool allocOffsets = true) {
        rows = r;
        cols = c;
        nnz = n;
        cudaMalloc(&data, sizeof(T) * n);
        cudaMalloc(&col_ids, sizeof(unsigned int) * n);
        if (allocOffsets)
            cudaMalloc(&row_offsets, sizeof(unsigned int) * (r + 1));
    }
    ~dCSR() {
        cudaFree(data);
        cudaFree(col_ids);
        cudaFree(row_offsets);
    }
};

template <typename T> struct dCSRNoDealloc {
    size_t rows, cols, nnz;

    T *data;
    unsigned int *row_offsets;
    unsigned int *col_ids;

    dCSRNoDealloc(const dCSR<T> &a)
        : rows(a.rows), cols(a.cols), data(a.data), nnz(a.nnz), row_offsets(a.row_offsets),
          col_ids(a.col_ids) {}
    dCSRNoDealloc() = default;
};

// Each compiled tile and execution mode owns its CUDA kernels and tile-dependent types.
#include "csr.hpp"
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <numeric>
#include <omp.h>
#include <sys/time.h>
#include <x86intrin.h>
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cusparse.h>
#include <mma.h>
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cooperative_groups/scan.h>
#include <cub/block/block_scan.cuh>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/iterator/constant_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>
#include <thrust/sort.h>

namespace FLEX_VARIANT {
#include "common.h"
#include "utils_cuda_scan.h"
#include "spgemm_nsparse_kernel.h"
#include "csr2tile.h"
#include "gpu_csr2tile.h"
static void check_cuda(cudaError_t err) {
    if (err != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(err));
}

#include "reference.h"
#include "flexspgemm-cuda.h"

using Clock = std::chrono::steady_clock;

static unsigned long long product_count(const Csr &a, const Csr &b) {
    if (a.cols != b.rows)
        throw std::runtime_error("A.cols != B.rows");
    unsigned long long products = 0;
    for (int c : a.idx)
        products += b.ptr[c + 1] - b.ptr[c];
    return products;
}

void selected(const std::string &left, const std::string &right, int tau8, bool warmup) {
    Csr a(left), b(right);
    const auto products = product_count(a, b);
    unsigned long long nnz = 0;
    SMatrixA A{};
    SMatrixB B{}, C{};
    // For AB, warm up with five conversions before the final device inputs.
    const int warmups = warmup ? 5 : 0;
    for (int i = 0; i <= warmups; ++i) {
        a.bind(A);
        b.bind(B);
        gpu_csr2tile::gpu_csr2tile_row_major_device(&A, TILE_SIZE_M, TILE_SIZE_N);
        gpu_csr2tile::gpu_csr2tile_col_major_device(&B, TILE_SIZE_M, TILE_SIZE_N);
        check_cuda(cudaDeviceSynchronize());
        if (i < warmups) {
            matrix_destroy(&A);
            matrix_destroy(&B);
            A = {};
            B = {};
        }
    }
    double dA = A.numtile / (double(A.tilem) * A.tilen), dB = B.numtile / (double(B.tilem) * B.tilen);
    double cr = 0, time = 0, gflops = 0, sym = 0, num = 0, alloc = 0;
    const int cut = std::max(1, TILE_SIZE_M * TILE_SIZE_M * tau8 / 8);
    flexspgemm(&A, &B, &C, nullptr, nullptr, (A.tilen + 31) / 32, dA, dB, products, &nnz, &cr, &time,
               &gflops, false, &sym, &num, &alloc, cut);
    check_cuda(cudaGetLastError());
    check_cuda(cudaDeviceSynchronize());
    matrix_destroy(&A);
    matrix_destroy(&B);
    matrix_destroy(&C);
    printf("RESULT %llu %llu %.12g\n", products, nnz, time);
    fflush(stdout);
}

#ifdef FLEX_HYBRID
static int standalone(int argc, char **argv) {
    if ((argc != 8 && argc != 10) || strcmp(argv[1], "-d") || strcmp(argv[3], "-aat") ||
        strcmp(argv[5], "-tau") ||
        (argc == 10 &&
         (strcmp(argv[7], "-csr2tile") || (strcmp(argv[8], "gpu") && strcmp(argv[8], "cpu"))))) {
        fprintf(stderr, "Usage: bin/flexspgemm [--tile M N] -d <gpu> -aat <0|1> -tau <0..1> [-csr2tile gpu|cpu] <matrix.mtx>\n");
        return 1;
    }
    char *end;
    const long device_id = strtol(argv[2], &end, 10);
    if (end == argv[2] || *end || device_id < 0 || device_id > INT_MAX ||
        cudaSetDevice(device_id) != cudaSuccess) {
        fprintf(stderr, "Invalid GPU: %s\n", argv[2]);
        return 1;
    }
    const bool aat = !strcmp(argv[4], "1");
    const double tau = strtod(argv[6], &end);
    if ((!aat && strcmp(argv[4], "0")) || end == argv[6] || *end || !(tau >= 0 && tau <= 1)) {
        fprintf(stderr, "Invalid -aat or -tau value\n");
        return 1;
    }
    const bool use_gpu = argc == 8 || !strcmp(argv[8], "gpu");
    char *filename = argv[argc - 1];
    cudaDeviceProp deviceProp;
    cudaGetDeviceProperties(&deviceProp, device_id);

#ifndef FLEX_DISABLE_PERSISTING_L2
    // Set aside 80% of L2 cache for persisting accesses
    size_t size = min(int(deviceProp.l2CacheSize * 0.80), deviceProp.persistingL2CacheMaxSize);
    cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, size);
#endif
    int clock_rate_khz = 0;
    cudaDeviceGetAttribute(&clock_rate_khz, cudaDevAttrClockRate, device_id);

    printf("\n");
    printf("================================================================================\n");
    printf("  FlexSpGEMM Performance Evaluation\n");
    printf("================================================================================\n");
    printf("\n");
    printf("[Device]\n");
    printf("  Device ID   : %ld\n", device_id);
    printf("  Device Name : %s\n", deviceProp.name);
    printf("  Clock Rate  : %.2f MHz\n", clock_rate_khz * 1e-3f);
    printf("\n");
    printf("--------------------------------------------------------------------------------\n");

    int tc_threshold = (tau == 0.0) ? 1 : (int)(tau * TILE_SIZE_M * TILE_SIZE_M);
    printf("  tc_threshold : %d (ratio=%.3f)\n", tc_threshold, tau);
    printf("\n");
    printf("--------------------------------------------------------------------------------\n");

    struct timeval t1, t2;
    SMatrixA a{};
    SMatrixB b{}, c{};
    auto *matrixA = &a;
    auto *matrixB = &b;
    auto *matrixC = &c;

    gettimeofday(&t1, NULL);
    Csr input(filename);
    matrixA->m = input.rows;
    matrixA->n = input.cols;
    matrixA->nnz = input.nnz;
    matrixA->isSymmetric = input.symmetric;
    matrixA->rowpointer = input.ptr.data();
    matrixA->columnindex = input.idx.data();
    std::vector<MAT_VAL_TYPE> values(input.nnz);
    matrixA->value = values.data();
    gettimeofday(&t2, NULL);
    double time_loadmat = (t2.tv_sec - t1.tv_sec) * 1000.0 + (t2.tv_usec - t1.tv_usec) / 1000.0;

    printf("\n[Input Matrix]\n");
    char *base = strrchr(filename, '/');
    char *fname = base ? base + 1 : filename;
    printf("  File        : %s\n", fname);
    printf("  Path        : %s\n", filename);
    printf("  Dimension   : %d x %d\n", matrixA->m, matrixA->n);
    printf("  NNZ (A)     : %d\n", matrixA->nnz);
    printf("  Load Time   : %.5f sec\n", time_loadmat / 1000.0);
    printf("\n");
    printf("--------------------------------------------------------------------------------\n");

    printf("\n[Tiling Configuration]\n");
    printf("  Tile Size   : %d x %d  (TILE_SIZE_M x TILE_SIZE_N)\n", TILE_SIZE_M, TILE_SIZE_N);
    printf("\n");
    printf("--------------------------------------------------------------------------------\n");

    if (!aat && matrixA->m != matrixA->n) {
        printf("[ERROR] Matrix squaring requires rowA == colA. Exiting.\n");
        return 1;
    }

    for (int i = 0; i < matrixA->nnz; i++)
        matrixA->value[i] = i % 10;

    if (aat) {
        MAT_PTR_TYPE *cscColPtrA;
        int *cscRowIdxA;
        MAT_VAL_TYPE *cscValA;

        if (matrixA->m == matrixA->n && matrixA->isSymmetric) {
            printf("Matrix AAT does not do symmetric matrix. Exit.\n");
            return 1;
        }

        matrixB->m = matrixA->n;
        matrixB->n = matrixA->m;
        matrixB->nnz = matrixA->nnz;

        cscColPtrA = (MAT_PTR_TYPE *)malloc((matrixA->n + 1) * sizeof(MAT_PTR_TYPE));
        cscRowIdxA = (int *)malloc(matrixA->nnz * sizeof(int));
        cscValA = (MAT_VAL_TYPE *)malloc(matrixA->nnz * sizeof(MAT_VAL_TYPE));

        // transpose A from csr to csc
        matrix_transposition(matrixA->m, matrixA->n, matrixA->nnz, matrixA->rowpointer,
                             matrixA->columnindex, matrixA->value, cscRowIdxA, cscColPtrA, cscValA);

        matrixB->rowpointer = cscColPtrA;
        matrixB->columnindex = cscRowIdxA;
        matrixB->value = cscValA;

    } else {
        matrixB->m = matrixA->m;
        matrixB->n = matrixA->n;
        matrixB->nnz = matrixA->nnz;

        matrixB->rowpointer = matrixA->rowpointer;
        matrixB->columnindex = matrixA->columnindex;
        matrixB->value = matrixA->value;
    }

    // calculate bytes and flops consumed
    unsigned long long int nnzCub = 0;
    for (int i = 0; i < matrixA->nnz; i++) {
        int rowidx = matrixA->columnindex[i];
        nnzCub += matrixB->rowpointer[rowidx + 1] - matrixB->rowpointer[rowidx];
    }

    printf("\n[Preprocessing]\n");
    printf("  NNZ Upper Bound (nnzCub) : %lld\n", nnzCub);
    const char *csr2tile_backend_name = use_gpu ? "GPU" : "CPU";
    printf("  CSR2Tile Backend         : %s\n", csr2tile_backend_name);

#if TIMING
    double time_conversion_h2d = 0.0;
    double *time_conversion_h2d_ptr = &time_conversion_h2d;
    gettimeofday(&t1, NULL);
#else
    double *time_conversion_h2d_ptr = NULL;
#endif

    if (use_gpu) {
        gpu_csr2tile::gpu_csr2tile_row_major_device(matrixA, TILE_SIZE_M, TILE_SIZE_N,
                                                    time_conversion_h2d_ptr);
    } else {
        csr2tile_row_major(matrixA, TILE_SIZE_M, TILE_SIZE_N);
    }

#if TIMING
    gettimeofday(&t2, NULL);
    double time_conversion_total = (t2.tv_sec - t1.tv_sec) * 1000.0 + (t2.tv_usec - t1.tv_usec) / 1000.0;
    double time_conversion = time_conversion_total;
    if (use_gpu) {
        time_conversion -= time_conversion_h2d;
        if (time_conversion < 0.0) {
            time_conversion = 0.0;
        }
    }
    printf("  Format Conversion        : %.2f ms\n", time_conversion);
#endif

#if SPACE

    double tile_bytes = (matrixA->tilem + 1) * sizeof(int) + matrixA->numtile * sizeof(int) +
                        (matrixA->numtile + 1) * sizeof(int) + matrixA->nnz * sizeof(MAT_VAL_TYPE) +
                        matrixA->nnz * sizeof(TILE_CSR_COL_TYPE_A) +
                        matrixA->numtile * TILE_SIZE_M * sizeof(TILE_CSR_PTR_TYPE) +
                        matrixA->numtile * TILE_SIZE_M * sizeof(TILE_MASK_TYPE_A);

    double mem = tile_bytes / 1024 / 1024;

    double CSR_bytes =
        (matrixA->m + 1) * sizeof(int) + (matrixA->nnz) * sizeof(int) + matrixA->nnz * sizeof(MAT_VAL_TYPE);
    double csr_mem = CSR_bytes / 1024 / 1024;

    double dense_bytes =
        (long long int)matrixA->dense_tile_count * TILE_SIZE_M * TILE_SIZE_N * sizeof(MAT_VAL_TYPE) +
        (long long int)matrixA->dense_tile_count * sizeof(int);
    double dense_mem = dense_bytes / 1024 / 1024;

    double all_dense_bytes = matrixA->numtile * TILE_SIZE_M * TILE_SIZE_N * sizeof(MAT_VAL_TYPE);
    double all_dense_mem = all_dense_bytes / 1024 / 1024;

    printf("\n  Memory Overhead:\n");
    printf("    CSR Memory Cost        : %.2f MB\n", csr_mem);
    printf("    Dense Memory Cost      : %.2f MB\n", all_dense_mem);
    printf("    FlexSpGEMM Sparse Only : %.2f MB\n", mem);
    printf("    FlexSpGEMM Memory Cost : %.2f MB  (DNS_THRESHOLD = %.2f)\n", dense_mem + mem,
           float(TILE_DENSE_THRESHOLD) / 10);
    printf("\n");
    printf("--------------------------------------------------------------------------------\n");

#endif

    if (use_gpu) {
        gpu_csr2tile::gpu_csr2tile_col_major_device(matrixB, TILE_SIZE_M, TILE_SIZE_N);
    } else {
        csr2tile_col_major(matrixB, TILE_SIZE_M, TILE_SIZE_N);
    }

    // how much unsigned int to store the row-wise tile bitmask
    int blk_intersec_bitmask_len = ceil((double)matrixA->tilen / 32.0);
    double densityA = (double)matrixA->numtile / ((double)matrixA->tilem * (double)matrixA->tilen);
    double densityB = (double)matrixB->numtile / ((double)matrixB->tilem * (double)matrixB->tilen);

    std::vector<unsigned> maskA, maskB;
#if USE_DENSE
    if (!use_gpu) {
        auto build_mask = [&](int rows, const int *ptr, const int *idx) {
            std::vector<unsigned> mask(size_t(rows) * blk_intersec_bitmask_len);
            for (int i=0; i<rows; ++i)
                for (int j=ptr[i]; j<ptr[i+1]; ++j)
                    mask[size_t(i)*blk_intersec_bitmask_len + idx[j]/32] |= 1u << (31 - idx[j]%32);
            return mask;
        };
        maskA = build_mask(matrixA->tilem, matrixA->tile_ptr, matrixA->tile_columnidx);
        maskB = build_mask(matrixB->tilen, matrixB->csc_tile_ptr, matrixB->csc_tile_rowidx);
    }
#endif

    unsigned long long int nnzC_computed;
    double compression_rate = 0;
    double time_flexspgemm = 0;
    double gflops_flexspgemm = 0;
    double time_symbolic = 0;
    double time_numeric = 0;
    double time_malloc = 0;

    flexspgemm(matrixA, matrixB, matrixC, maskA.data(), maskB.data(),
               blk_intersec_bitmask_len, densityA, densityB, nnzCub, &nnzC_computed, &compression_rate,
               &time_flexspgemm, &gflops_flexspgemm, true, &time_symbolic, &time_numeric, &time_malloc,
               tc_threshold);

#if CHECK_RESULT
    unsigned long long int nnzC = 0;
    double compression_rate1 = 0;
    double time_cusparse = 0;
    double gflops_cusparse = 0;

    int mC = matrixA->m;
    int nC = matrixB->n;
    int nnzC_golden = matrixC->nnz;
    bool check_result = CHECK_RESULT;

    MAT_PTR_TYPE *d_csrRowPtrC_golden = matrixC->d_rowpointer;
    int *d_csrColIdxC_golden = matrixC->d_columnindex;
    MAT_VAL_TYPE *d_csrValC_golden = matrixC->d_value;

    printf("\n[Baseline: cuSPARSE SpGEMM]\n");
    int cusparse_ret = spgemm_cusparse_device_compare(
        matrixA->m, matrixA->n, matrixA->nnz, matrixA->rowpointer, matrixA->columnindex, matrixA->value,
        matrixB->m, matrixB->n, matrixB->nnz, matrixB->rowpointer, matrixB->columnindex, matrixB->value, mC,
        nC, nnzC_golden, d_csrRowPtrC_golden, d_csrColIdxC_golden, d_csrValC_golden, check_result, nnzCub,
        &nnzC, &compression_rate1, &time_cusparse, &gflops_cusparse);

    printf("[Speedup]\n");
    if (cusparse_ret != 0 || time_cusparse <= 0.0) {
        printf("  FlexSpGEMM vs. cuSPARSE  : Comparison failed\n");
    } else {
        printf("  FlexSpGEMM vs. cuSPARSE  : %.2fx\n", time_cusparse / time_flexspgemm);
    }
    printf("--------------------------------------------------------------------------------\n");

#endif
    matrix_destroy(matrixC);
    matrix_destroy(matrixA);
    matrix_destroy(matrixB);

    if (aat) {
        free(matrixB->rowpointer);
        free(matrixB->columnindex);
        free(matrixB->value);
    }
#if CHECK_RESULT
    return cusparse_ret != 0;
#else
    return 0;
#endif
}

static void measure(const std::string &left, const std::string &right) {
    Csr a(left), b(right);
    const auto products = product_count(a, b);
    SMatrixA A{};
    SMatrixB B{};
    a.bind(A);
    b.bind(B);
    gpu_csr2tile::gpu_csr2tile_row_major_device(&A, TILE_SIZE_M, TILE_SIZE_N);
    gpu_csr2tile::gpu_csr2tile_col_major_device(&B, TILE_SIZE_M, TILE_SIZE_N);
    const double dA = A.numtile / (double(A.tilem) * A.tilen);
    const double dB = B.numtile / (double(B.tilem) * B.tilen);
    std::array<double, 9> times{};
    for (int t = 0; t <= 8; ++t) {
        SMatrixB C{};
        unsigned long long count = 0;
        double compression, gflops, symbolic, numeric, allocation;
        const int threshold = t ? (TILE_SIZE_M * TILE_SIZE_M * t) / 8 : 1;
        flexspgemm(&A, &B, &C, nullptr, nullptr, (A.tilen + 31) / 32, dA, dB, products, &count,
                   &compression, &times[t], &gflops, false, &symbolic, &numeric, &allocation, threshold);
        check_cuda(cudaGetLastError());
        check_cuda(cudaDeviceSynchronize());
        matrix_destroy(&C);
    }
    matrix_destroy(&A);
    matrix_destroy(&B);
    printf("AB_RESULT");
    for (auto elapsed : times)
        printf(" %.9g", elapsed);
    printf("\n");
    fflush(stdout);
}

static void convert() {
    check_cuda(cudaSetDevice(0));
    std::string path;
    while (std::cin >> path) {
        Csr input(path);
        std::array<double, 5> conversion{};
        for (int i = -1; i < 5; ++i) {
            SMatrixA A{};
            input.bind(A);
            double copy_ms = 0;
            check_cuda(cudaDeviceSynchronize());
            auto begin = Clock::now();
            gpu_csr2tile::gpu_csr2tile_row_major_device(&A, TILE_SIZE_M, TILE_SIZE_N, &copy_ms);
            check_cuda(cudaDeviceSynchronize());
            auto end = Clock::now();
            if (i >= 0) {
                conversion[i] = std::chrono::duration<double, std::milli>(end - begin).count() - copy_ms;
            }
            matrix_destroy(&A);
        }
        std::cout << "CONVERT";
        for (double t : conversion)
            std::cout << ' ' << t;
        std::cout << std::endl;
    }
}

static int reference() {
    check_cuda(cudaSetDevice(0));
    std::string left, right;
    while (std::cin >> left >> right) {
        Csr a(left), b(right);
        const auto products = product_count(a, b);
        unsigned long long nnz = 0;
        double ratio, ms, gflops;
        int ret = spgemm_cusparse_device_compare(
            a.rows, a.cols, a.nnz, a.ptr.data(), a.idx.data(), a.val.data(), b.rows, b.cols, b.nnz,
            b.ptr.data(), b.idx.data(), b.val.data(), a.rows, b.cols, 0, nullptr, nullptr, nullptr, false,
            products, &nnz, &ratio, &ms, &gflops);
        if (ret)
            return ret;
        printf("BASELINE %llu %.9f\n", nnz, ms);
    }
    return 0;
}
#endif

int run(int argc, char **argv) {
    std::string left, right;
#ifdef FLEX_HYBRID
    const std::string mode = argc > 1 ? argv[1] : "";
    if (mode == "--cusparse") return reference();
    if (mode == "--convert") {
        convert();
        return 0;
    }
    if (mode == "--grid") {
        while (std::cin >> left >> right) measure(left, right);
        return 0;
    }
    if (mode != "--run") return standalone(argc, argv);
#endif
    int tau8;
    while (std::cin >> left >> right >> tau8) selected(left, right, tau8, argc > 2 && std::string(argv[2]) == "--warmup");
    return 0;
}
} // namespace FLEX_VARIANT

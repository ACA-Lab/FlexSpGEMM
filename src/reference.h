#include <algorithm>
#ifndef _SPGEMM_CUDA_CUSPARSE_
#define _SPGEMM_CUDA_CUSPARSE_

#include "common.h"
#include "utils.h"
#include <cuda_runtime.h>
#include <cusparse.h>
#include <type_traits>

template <typename T>
struct flex_false_type : std::false_type {};

template <typename T>
static inline cudaDataType flex_cuda_data_type()
{
    if constexpr (std::is_same<T, double>::value)
    {
        return CUDA_R_64F;
    }
    else if constexpr (std::is_same<T, float>::value)
    {
        return CUDA_R_32F;
    }
    else if constexpr (std::is_same<T, __half>::value)
    {
        return CUDA_R_16F;
    }
    else
    {
        static_assert(flex_false_type<T>::value, "Unsupported FlexSpGEMM value type for cuSPARSE.");
    }
}

template <typename T>
struct flex_cusparse_compute_type
{
    using type = T;
};

template <>
struct flex_cusparse_compute_type<__half>
{
    using type = float;
};

template <typename T>
struct flex_cusparse_storage_type
{
    using type = T;
};

template <>
struct flex_cusparse_storage_type<__half>
{
    using type = float;
};

using FlexCusparseValueType = typename flex_cusparse_storage_type<VALUE_TYPE>::type;

template <typename DstT, typename SrcT>
static inline DstT flex_value_cast(SrcT value)
{
    return static_cast<DstT>(value);
}

template <>
inline float flex_value_cast<float, __half>(__half value)
{
    return __half2float(value);
}

template <typename SrcT, typename DstT>
static inline void flex_copy_host_values_to_device(DstT **d_values,
                                                   const SrcT *h_values,
                                                   int n)
{
    check_cuda(cudaMalloc((void **)d_values, n * sizeof(DstT)));
    if (n <= 0 || h_values == NULL)
    {
        return;
    }

    if constexpr (std::is_same<SrcT, DstT>::value)
    {
        check_cuda(cudaMemcpy(*d_values, h_values, n * sizeof(DstT), cudaMemcpyHostToDevice));
    }
    else
    {
        DstT *h_converted = (DstT *)malloc(n * sizeof(DstT));
        for (int i = 0; i < n; ++i)
        {
            h_converted[i] = flex_value_cast<DstT>(h_values[i]);
        }
        check_cuda(cudaMemcpy(*d_values, h_converted, n * sizeof(DstT), cudaMemcpyHostToDevice));
        free(h_converted);
    }
}

template <typename T, typename U>
__global__ void compare_device_arrays_kernel(const T *actual, const U *expected, int n, int *errors)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && static_cast<double>(actual[i]) != static_cast<double>(expected[i]))
        atomicAdd(errors, 1);
}

template <typename T, typename U>
static int count_device_array_errors(const T *actual, const U *expected, int n)
{
    if (n == 0) return 0;
    int *counter = nullptr, errors = -1;
    if (!actual || !expected || cudaMalloc(&counter, sizeof(int)) != cudaSuccess) return -1;
    if (cudaMemset(counter, 0, sizeof(int)) == cudaSuccess) {
        compare_device_arrays_kernel<<<1+(n-1)/256, 256>>>(actual, expected, n, counter);
        if (cudaGetLastError() != cudaSuccess ||
            cudaMemcpy(&errors, counter, sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess)
            errors = -1;
    }
    cudaFree(counter);
    return errors;
}

static void check_cusparse(cusparseStatus_t status) {
    if (status != CUSPARSE_STATUS_SUCCESS)
        throw std::runtime_error(cusparseGetErrorString(status));
}

void spgemm_cusparse_executor(cusparseHandle_t handle, cusparseSpMatDescr_t matA,
                             const int mA,
                             const int nA,
                             const int nnzA,
                             const int *d_csrRowPtrA,
                             const int *d_csrColIdxA,
                             const FlexCusparseValueType *d_csrValA,
                             cusparseSpMatDescr_t matB,
                             const int mB,
                             const int nB,
                             const int nnzB,
                             const int *d_csrRowPtrB,
                             const int *d_csrColIdxB,
                             const FlexCusparseValueType *d_csrValB,
                             cusparseSpMatDescr_t matC,
                             const int mC,
                             const int nC,
                             unsigned long long int *nnzC,
                             int **d_csrRowPtrC,
                             int **d_csrColIdxC,
                             FlexCusparseValueType **d_csrValC)
{
    cusparseOperation_t opA = CUSPARSE_OPERATION_NON_TRANSPOSE;
    cusparseOperation_t opB = CUSPARSE_OPERATION_NON_TRANSPOSE;
    using ComputeType = typename flex_cusparse_compute_type<VALUE_TYPE>::type;
    cudaDataType computeType = flex_cuda_data_type<ComputeType>();
    void *dBuffer1 = NULL, *dBuffer2 = NULL;
    size_t bufferSize1 = 0, bufferSize2 = 0;

    ComputeType alpha = static_cast<ComputeType>(1.0);
    ComputeType beta = static_cast<ComputeType>(0.0);

    check_cuda(cudaMalloc((void **)d_csrRowPtrC, (mC + 1) * sizeof(int)));

    //--------------------------------------------------------------------------
    // SpGEMM Computation
    cusparseSpGEMMDescr_t spgemmDesc;
    check_cusparse(cusparseSpGEMM_createDescr(&spgemmDesc));

    // ask bufferSize1 bytes for external memory
    check_cusparse(cusparseSpGEMM_workEstimation(handle, opA, opB,
                                  &alpha, matA, matB, &beta, matC,
                                  computeType, CUSPARSE_SPGEMM_DEFAULT,
                                  spgemmDesc, &bufferSize1, NULL));
    check_cuda(cudaMalloc((void **)&dBuffer1, bufferSize1));
    // inspect the matrices A and B to understand the memory requiremnent for
    // the next step
    check_cusparse(cusparseSpGEMM_workEstimation(handle, opA, opB,
                                  &alpha, matA, matB, &beta, matC,
                                  computeType, CUSPARSE_SPGEMM_DEFAULT,
                                  spgemmDesc, &bufferSize1, dBuffer1));

    // ask bufferSize2 bytes for external memory
    check_cusparse(cusparseSpGEMM_compute(handle, opA, opB,
                           &alpha, matA, matB, &beta, matC,
                           computeType, CUSPARSE_SPGEMM_DEFAULT,
                           spgemmDesc, &bufferSize2, NULL));
    check_cuda(cudaMalloc((void **)&dBuffer2, bufferSize2));

    // compute the intermediate product of A * B
    check_cusparse(cusparseSpGEMM_compute(handle, opA, opB,
                           &alpha, matA, matB, &beta, matC,
                           computeType, CUSPARSE_SPGEMM_DEFAULT,
                           spgemmDesc, &bufferSize2, dBuffer2));
    // get matrix C non-zero entries C_num_nnz1
    int64_t C_num_rows1, C_num_cols1, C_num_nnz1;
    check_cusparse(cusparseSpMatGetSize(matC, &C_num_rows1, &C_num_cols1, &C_num_nnz1));
    // allocate matrix C
    check_cuda(cudaMalloc((void **)d_csrColIdxC, C_num_nnz1 * sizeof(int)));
    check_cuda(cudaMalloc((void **)d_csrValC, C_num_nnz1 * sizeof(FlexCusparseValueType)));
    // update matC with the new pointers
    check_cusparse(cusparseCsrSetPointers(matC, *d_csrRowPtrC, *d_csrColIdxC, *d_csrValC));

    // copy the final products to the matrix C
    check_cusparse(cusparseSpGEMM_copy(handle, opA, opB,
                        &alpha, matA, matB, &beta, matC,
                        computeType, CUSPARSE_SPGEMM_DEFAULT, spgemmDesc));

    *nnzC = C_num_nnz1;

    check_cusparse(cusparseSpGEMM_destroyDescr(spgemmDesc));
    cudaFree(dBuffer1);
    cudaFree(dBuffer2);

}

int spgemm_cusparse_device_compare(const int mA,
	                               const int nA,
	                               const int nnzA,
	                               const int *h_csrRowPtrA,
	                               const int *h_csrColIdxA,
	                               const VALUE_TYPE *h_csrValA,
	                               const int mB,
	                               const int nB,
	                               const int nnzB,
	                               const int *h_csrRowPtrB,
	                               const int *h_csrColIdxB,
	                               const VALUE_TYPE *h_csrValB,
	                               const int mC,
	                               const int nC,
	                               const int nnzC_golden,
	                               const int *d_csrRowPtrC_golden,
	                               const int *d_csrColIdxC_golden,
	                               const VALUE_TYPE *d_csrValC_golden,
	                               const bool check_result,
	                               unsigned long long int nnzCub,
	                               unsigned long long int *nnzC,
	                               double *compression_rate,
	                               double *time_segmerge,
	                               double *gflops_segmerge)
{


    int ret = 0;
    int *d_csrRowPtrA = NULL;
    int *d_csrColIdxA = NULL;
    FlexCusparseValueType *d_csrValA = NULL;
    int *d_csrRowPtrB = NULL;
    int *d_csrColIdxB = NULL;
    FlexCusparseValueType *d_csrValB = NULL;
    int *d_csrRowPtrC = NULL;
    int *d_csrColIdxC = NULL;
    FlexCusparseValueType *d_csrValC = NULL;
    cusparseHandle_t handle = NULL;
    cusparseSpMatDescr_t matA = NULL;
    cusparseSpMatDescr_t matB = NULL;
    cusparseSpMatDescr_t matC = NULL;
    const cudaDataType valueType = flex_cuda_data_type<FlexCusparseValueType>();

    check_cuda(cudaMalloc((void **)&d_csrRowPtrA, (mA + 1) * sizeof(int)));
    check_cuda(cudaMalloc((void **)&d_csrColIdxA, nnzA * sizeof(int)));
    check_cuda(cudaMemcpy(d_csrRowPtrA, h_csrRowPtrA, (mA + 1) * sizeof(int), cudaMemcpyHostToDevice));
    check_cuda(cudaMemcpy(d_csrColIdxA, h_csrColIdxA, nnzA * sizeof(int), cudaMemcpyHostToDevice));
    flex_copy_host_values_to_device(&d_csrValA, h_csrValA, nnzA);

    check_cuda(cudaMalloc((void **)&d_csrRowPtrB, (mB + 1) * sizeof(int)));
    check_cuda(cudaMalloc((void **)&d_csrColIdxB, nnzB * sizeof(int)));
    check_cuda(cudaMemcpy(d_csrRowPtrB, h_csrRowPtrB, (mB + 1) * sizeof(int), cudaMemcpyHostToDevice));
    check_cuda(cudaMemcpy(d_csrColIdxB, h_csrColIdxB, nnzB * sizeof(int), cudaMemcpyHostToDevice));
    flex_copy_host_values_to_device(&d_csrValB, h_csrValB, nnzB);

    check_cusparse(cusparseCreate(&handle));
    check_cusparse(cusparseCreateCsr(&matA, mA, nA, nnzA,
                      d_csrRowPtrA, d_csrColIdxA, d_csrValA,
                      CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                      CUSPARSE_INDEX_BASE_ZERO,
                      valueType));
    check_cusparse(cusparseCreateCsr(&matB, mB, nB, nnzB,
                      d_csrRowPtrB, d_csrColIdxB, d_csrValB,
                      CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                      CUSPARSE_INDEX_BASE_ZERO,
                      valueType));
    struct timeval t1, t2;
    for (int pass = 0; pass < 2; ++pass) {
        check_cusparse(cusparseCreateCsr(&matC, mA, nB, 0, nullptr, nullptr, nullptr,
                          CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, valueType));
        check_cuda(cudaDeviceSynchronize());
        gettimeofday(&t1, NULL);
        spgemm_cusparse_executor(handle, matA, mA, nA, nnzA, d_csrRowPtrA, d_csrColIdxA, d_csrValA,
                                 matB, mB, nB, nnzB, d_csrRowPtrB, d_csrColIdxB, d_csrValB,
                                 matC, mC, nC, nnzC, &d_csrRowPtrC, &d_csrColIdxC, &d_csrValC);
        check_cuda(cudaDeviceSynchronize());
        gettimeofday(&t2, NULL);
        if (pass == 0) {
            cusparseDestroySpMat(matC);
            cudaFree(d_csrRowPtrC);
            cudaFree(d_csrColIdxC);
            cudaFree(d_csrValC);
        }
    }
    printf("  Status                   : Completed.\n");
    double time_cuda_spgemm = (t2.tv_sec - t1.tv_sec) * 1000.0 + (t2.tv_usec - t1.tv_usec) / 1000.0;
    *time_segmerge = time_cuda_spgemm;
    if (!*nnzC && nnzCub) ret = -1;
    *compression_rate = *nnzC ? (double)nnzCub / (double)*nnzC : 0;
    *gflops_segmerge = (!ret && time_cuda_spgemm > 0) ? 2 * (double)nnzCub / (1e6 * time_cuda_spgemm) : 0;
    printf("  Total Runtime            : %.4f ms\n", time_cuda_spgemm);
    printf("  Throughput               : %.4f GFlops\n", *gflops_segmerge);
    printf("  NNZ (C)                  : %lld\n", *nnzC);
    printf("  NNZ Upper Bound          : %lld\n", nnzCub);
    printf("  Compression Rate         : %.2f\n", *compression_rate);
    printf("\n");
    printf("--------------------------------------------------------------------------------\n");

    if (check_result)
    {
        if (*nnzC <= 0)
        {
            printf("cuSPARSE failed!\n");
            ret = -1;
        }
        else if (d_csrRowPtrC_golden == NULL || (nnzC_golden > 0 && (!d_csrColIdxC_golden || !d_csrValC_golden)))
        {
            printf("FlexSpGEMM GPU CSR golden output is missing.\n");
            ret = -1;
        }
        else
        {
            printf("\n[Correctness Validation]\n");
            const int n = static_cast<int>(std::min(*nnzC, static_cast<unsigned long long>(nnzC_golden)));
            auto report = [&](const char *name, int errors) {
                printf("  %-22s : %s", name, errors == 0 ? "PASSED" : "FAILED");
                if (errors < 0) printf(" (CUDA comparison error)");
                if (errors > 0) printf(" (%d mismatches)", errors);
                printf("\n");
                if (errors != 0) ret = -1;
            };
            report("NNZ count", *nnzC != static_cast<unsigned long long>(nnzC_golden));
            report("Row pointers", count_device_array_errors(d_csrRowPtrC, d_csrRowPtrC_golden, mC+1));
            report("Column indices", count_device_array_errors(d_csrColIdxC, d_csrColIdxC_golden, n));
            report("Values", count_device_array_errors(d_csrValC, d_csrValC_golden, n));
        }
    }

    cudaFree(d_csrRowPtrA);
    cudaFree(d_csrColIdxA);
    cudaFree(d_csrValA);
    cudaFree(d_csrRowPtrB);
    cudaFree(d_csrColIdxB);
    cudaFree(d_csrValB);
    if (d_csrRowPtrC != NULL)
    {
        cudaFree(d_csrRowPtrC);
    }
    if (d_csrColIdxC != NULL)
    {
        cudaFree(d_csrColIdxC);
    }
    if (d_csrValC != NULL)
    {
        cudaFree(d_csrValC);
    }
    if (matA != NULL)
    {
        cusparseDestroySpMat(matA);
    }
    if (matB != NULL)
    {
        cusparseDestroySpMat(matB);
    }
    if (matC != NULL)
    {
        cusparseDestroySpMat(matC);
    }
    if (handle != NULL)
    {
        cusparseDestroy(handle);
    }

    return ret;
}

	#endif

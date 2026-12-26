#pragma once
#include <cuda_runtime.h>
#include <thrust/execution_policy.h>
#include <thrust/scan.h>

// inclusive scan
__forceinline__ __device__ int scan_32_shfl(int x, const int lane_id) {
    int y = __shfl_up_sync(0xffffffff, x, 1);
    x = lane_id >= 1 ? x + y : x;
    y = __shfl_up_sync(0xffffffff, x, 2);
    x = lane_id >= 2 ? x + y : x;
    y = __shfl_up_sync(0xffffffff, x, 4);
    x = lane_id >= 4 ? x + y : x;
    y = __shfl_up_sync(0xffffffff, x, 8);
    x = lane_id >= 8 ? x + y : x;
    y = __shfl_up_sync(0xffffffff, x, 16);
    x = lane_id >= 16 ? x + y : x;

    return x;
}

template <typename T> void exclusive_scan_device_cuda_thrust(T *data, int length) {
    thrust::exclusive_scan(thrust::device, data, data + length, data);
}

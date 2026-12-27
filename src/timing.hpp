#pragma once
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <cuda_runtime.h>

// Warm up with the same product for at least 100 ms. Keep stage times
// from the sample whose total time is the median.
class ProductTimer {
    using Clock = std::chrono::steady_clock;
    Clock::time_point start;
    double warmup_ms = 0;
    int count = 0;
    static constexpr int repeats = 5;
    std::array<std::array<double, 5>, repeats> samples{};

    static void sync() {
        auto status = cudaDeviceSynchronize();
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    }

public:
    bool done() const { return count == repeats; }

    void begin() {
        sync();
        start = Clock::now();
    }

    void end(double a = 0, double b = 0, double c = 0, double d = 0) {
        sync();
        double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        if (warmup_ms < 100)
            warmup_ms += ms;
        else
            samples[count++] = {ms, a, b, c, d};
    }

    double median(std::initializer_list<double *> stages = {}) {
        printf("SAMPLES_MS");
        for (const auto &sample : samples) printf(" %.9g", sample[0]);
        printf("\n");
        std::sort(samples.begin(), samples.end());
        const auto &middle = samples[repeats / 2];
        int i = 1;
        for (auto stage : stages) *stage = middle[i++];
        return middle[0];
    }
};

#include "../../src/timing.hpp"
#include <cuda_runtime.h>
#include "Multiply.h"
#include "../../src/csr.hpp"

void upload(const char *path, dCSR<double> &out) {
    Csr a(path);
    out.alloc(a.rows, a.cols, a.nnz);
    cudaMemcpy(out.data, a.val.data(), a.nnz * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(out.col_ids, a.idx.data(), a.nnz * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(out.row_offsets, a.ptr.data(), (a.rows + 1) * sizeof(int), cudaMemcpyHostToDevice);
}

int main(int argc, char **argv) {
    dCSR<double> a, b;
    upload(argv[1], a);
    upload(argc == 2 ? argv[1] : argv[2], b);
    auto config = spECK::spECKConfig::initialize(0);
    ProductTimer timer;
    while (!timer.done()) {
        Timings timings{};
        timings.measureAll = timings.measureCompleteTime = false;
        dCSR<double> c;
        timer.begin();
        spECK::MultiplyspECK<double, 4, 1024, spECK_DYNAMIC_MEM_PER_BLOCK, spECK_STATIC_MEM_PER_BLOCK>(
            a, b, c, config, timings);
        timer.end();
        if (timer.done())
            printf("BASELINE %zu %.9g\n", c.nnz, timer.median());
    }
}

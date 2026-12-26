#include <cstdio>
#include <exception>
#include <string>

int extract_features(int passes);
using Runner = int(int, char **);

// The linker resolves these entry points from the specialized CUDA objects.
#define SHAPES(X) X(8,8) X(8,16) X(8,32) X(16,8) X(16,16) X(16,32) X(32,8) X(32,16) X(32,32)
#define DECLARE(M,N) \
    namespace kernel_##M##_##N { Runner run; } \
    namespace cuda_##M##_##N { Runner run; } \
    namespace tensor_##M##_##N { Runner run; }
SHAPES(DECLARE)

struct Tile {
    int m, n;
    Runner *hybrid, *cuda, *tensor;
};
#define ENTRY(M,N) {M,N,kernel_##M##_##N::run,cuda_##M##_##N::run,tensor_##M##_##N::run},
static const Tile tiles[] = { SHAPES(ENTRY) };

int main(int argc, char **argv) try {
    if (argc >= 2 && std::string(argv[1]) == "--features")
        return extract_features(argc > 2 ? std::stoi(argv[2]) : 5);
    int m = 16, n = 16;
    if (argc >= 4 && std::string(argv[1]) == "--tile") {
        m = std::stoi(argv[2]);
        n = std::stoi(argv[3]);
        argc -= 3;
        argv += 3;
    }
    const std::string mode = argc > 1 ? argv[1] : "";
    for (const auto &tile : tiles) {
        if (tile.m != m || tile.n != n) continue;
        if (mode == "--cuda") return tile.cuda(argc, argv);
        if (mode == "--tensor") return tile.tensor(argc, argv);
        return tile.hybrid(argc, argv);
    }
    std::fprintf(stderr, "Tile dimensions must be 8, 16 or 32.\n");
    return 1;
} catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n",e.what());
    return 1;
}

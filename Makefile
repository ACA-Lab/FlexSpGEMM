NVCC ?= nvcc
CUDA_ARCH ?= sm_80
NVFLAGS = -O3 -w -std=c++17 -Xcompiler=-fopenmp,-mfma
CUDAFLAGS = $(NVFLAGS) -arch=$(CUDA_ARCH)
CHECK_RESULT ?= 1

SIZES = 8 16 32
SHAPES = $(foreach m,$(SIZES),$(foreach n,$(SIZES),$(m)_$(n)))
KERNELS = $(foreach mode,kernel cuda tensor,$(addprefix build/$(mode)_,$(addsuffix .o,$(SHAPES))))
TILE = baselines/TileSpGEMM
SPECK = baselines/spECK

.PHONY: all clean FORCE
.DELETE_ON_ERROR:
all: bin/flexspgemm bin/TileSpGEMM bin/spECK build/inference.so

bin build:
	mkdir -p $@

build/config: FORCE | build
	@printf '%s\n' '$(NVCC) $(CUDAFLAGS) $(NVCC_PREPEND_FLAGS) $(NVCC_APPEND_FLAGS) $(CHECK_RESULT)' > $@.tmp
	@cmp -s $@.tmp $@ && rm $@.tmp || mv $@.tmp $@

build/%.o: src/%.cu Makefile build/config | build
	$(NVCC) $(CUDAFLAGS) -c $< -o $@

build/features.o build/inference.o: private CUDAFLAGS += -Xcompiler=-fPIC
build/features.o: src/csr.hpp
build/inference.so: build/inference.o build/features.o
	$(NVCC) $(CUDAFLAGS) --shared $^ -o $@

# Keep the tiling and execution mode compile-time constants within each object.
kernel_FLAGS = -DFLEX_HYBRID -DCHECK_RESULT=$(CHECK_RESULT)
cuda_FLAGS = -DFLEX_USE_FP64_WMMA=0 -DCHECK_RESULT=0
tensor_FLAGS = -DFLEX_TENSOR_ONLY=1 -DCHECK_RESULT=0
$(KERNELS): build/%.o: src/benchmark.cu $(wildcard src/*.h src/*.hpp) Makefile build/config | build
	$(NVCC) $(CUDAFLAGS) -DFLEX_VARIANT=$* $($(word 1,$(subst _, ,$*))_FLAGS) \
	    -DTILE_SIZE_M=$(word 2,$(subst _, ,$*)) -DTILE_SIZE_N=$(word 3,$(subst _, ,$*)) -c $< -o $@

bin/flexspgemm: build/main.o build/features.o $(KERNELS) | bin
	$(NVCC) $(CUDAFLAGS) $^ -lcusparse -o $@

# Preserve TileSpGEMM's warp-synchronous code generation.
build/TileSpGEMM.o: $(TILE)/main.cu $(wildcard $(TILE)/*.h) src/csr.hpp src/timing.hpp src/utils_cuda_scan.h Makefile build/config | build
	$(NVCC) $(NVFLAGS) -arch=compute_61 -code=$(CUDA_ARCH) -DCHECK_RESULT=1 -DVALUE_TYPE=double -c $< -o $@

bin/TileSpGEMM: build/TileSpGEMM.o | bin
	$(NVCC) $(CUDAFLAGS) $^ -lcusparse -o $@

build/spECK.o: $(SPECK)/main.cu src/csr.hpp src/timing.hpp
build/Multiply.o: $(SPECK)/source/GPU/Multiply.cu
build/memory.o: $(SPECK)/source/GPU/memory.cpp
SPECK_OBJS = build/spECK.o build/Multiply.o build/memory.o
$(SPECK_OBJS): $(wildcard $(SPECK)/include/*.* $(SPECK)/include/*/*.*) Makefile build/config | build
	$(NVCC) $(CUDAFLAGS) -I$(SPECK)/include -c $(filter %.cu %.cpp,$^) -o $@

bin/spECK: $(SPECK_OBJS) | bin
	$(NVCC) $(CUDAFLAGS) $^ -o $@

clean:
	rm -f build/config build/*.o build/inference.so bin/flexspgemm bin/TileSpGEMM bin/spECK

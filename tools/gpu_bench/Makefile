# tools/gpu_bench -- CUDA micro-benchmark for the route-C dense kernels
#
#   make            build both binaries (needs nvcc + cuBLAS + g++/OpenMP)
#   make bench      CUDA benchmark          (run on the GPU machine)
#   make cpu_ref    CPU reference           (run on the same machine)
#   make run        build and run both
#
# The GPU machine used for the reported numbers: supertang, 2 x RTX 3090
# (sm_86), CUDA 12.2, cuBLAS 12.2.5.6.

NVCC      ?= /usr/bin/nvcc
CXX       ?= g++
ARCH      ?= sm_86
NVCCFLAGS ?= -O3 -arch=$(ARCH) -std=c++17 --expt-relaxed-constexpr
CXXFLAGS  ?= -O3 -march=native -fopenmp -std=c++17
LIBS      ?= -lcublas

all: bench cpu_ref

bench: bench.cu ref_kernels.h fill_model.h
	$(NVCC) $(NVCCFLAGS) -o $@ bench.cu $(LIBS)

cpu_ref: cpu_ref.cc ref_kernels.h fill_model.h
	$(CXX) $(CXXFLAGS) -o $@ cpu_ref.cc

run: all
	./bench
	./cpu_ref

clean:
	rm -f bench cpu_ref

.PHONY: all run clean

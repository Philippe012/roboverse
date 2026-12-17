# Makefile - type `make` to build everything, `make run` to build and run.
# -O3        : full optimization
# -arch=sm_86: generate code for YOUR GPU (RTX 3050 Ti = compute capability 8.6)
# -lineinfo  : lets the profiler (ncu) point at the exact source lines
NVCC  := nvcc
FLAGS := -O3 -std=c++17 -arch=sm_86 -lineinfo

all: 00_check_device 01_vector_add 02_gemm

00_check_device: 00_check_device.cu common.h
	$(NVCC) $(FLAGS) $< -o $@

01_vector_add: 01_vector_add.cu common.h
	$(NVCC) $(FLAGS) $< -o $@

02_gemm: 02_gemm.cu common.h
	$(NVCC) $(FLAGS) $< -o $@ -lcublas

run: all
	./00_check_device
	./01_vector_add
	./02_gemm

# Profile only our two GEMM kernels. "SpeedOfLight" shows how close each one
# gets to the GPU's peak compute and peak memory throughput.
profile: 02_gemm
	ncu --section SpeedOfLight -k regex:gemm_ ./02_gemm 2048 1

clean:
	rm -f 00_check_device 01_vector_add 02_gemm *.ncu-rep

.PHONY: all run profile clean

NVCC := nvcc
FLAGS := -O3 -std=c++17 -arch=sm_86 -lineinfo -Iinclude -Ikernels
KERNELS := $(wildcard kernels/*/*.cu)
HEADERS := $(wildcard include/roboverse/*.h kernels/*/*.h bench/*.h)
TARGETS := build/check_device build/vector_add build/roboverse_bench

all: $(TARGETS)

build/check_device: tools/check_device.cu $(HEADERS) | build
	$(NVCC) $(FLAGS) $< -o $@

build/vector_add: tools/vector_add.cu $(KERNELS) $(HEADERS) | build
	$(NVCC) $(FLAGS) $< kernels/vector_add/vector_add.cu -o $@

build/roboverse_bench: $(wildcard bench/*.cpp) $(KERNELS) $(HEADERS) | build
	$(NVCC) $(FLAGS) $(filter %.cpp %.cu,$^) -o $@ -lcublas

build:
	mkdir -p $@

clean:
	rm -rf build

.PHONY: all clean

# GEMM in WebGPU and GLSL

The tiled matrix multiply written for two portable GPU APIs, to compare with the CUDA versions.

## WebGPU

`web/src/webgpu/gemm.wgsl` runs in the browser from the dashboard's WebGPU page. Each 16 x 16
workgroup computes a 64 x 64 tile, and each thread a 4 x 4 block, from 16-wide slices of A and B
in workgroup memory. A is stored transposed so a thread's four rows are consecutive.

The page checks the result against a float64 product computed in JavaScript, every element up to
N = 512 and 512 sampled positions above that, with tolerance `2 * N * epsilon`. It reports the
median wall-clock time per dispatch over five batches of ten, so it includes browser scheduling.
Results depend on the browser and GPU that open the page, so they are shown live and not stored
in `results/`.

To run it: start the dashboard (`npm run dev` in `web/`, or the Docker stack), open the WebGPU
page in Chrome or Edge, and press **Run benchmark**.

## GLSL

`kernels/gemm/glsl/gemm_tiled.comp` is the 16 x 16 shared-memory version, compiled to SPIR-V with
`glslangValidator` when CMake finds Vulkan. `build/vulkan_gemm build/gemm_tiled.spv 512` runs it,
times the dispatches with Vulkan timestamp queries and checks every element against a float64 CPU
product.

Under WSL2 the only Vulkan device is Mesa's CPU renderer (llvmpipe): NVIDIA does not ship a
Vulkan driver for WSL, and Ubuntu's Mesa does not include the D3D12-backed driver. The program
runs and passes there, which confirms the shader is correct, but the timings describe a CPU. On
native Linux or Windows with the NVIDIA driver it runs on the GPU unchanged:

```bash
sudo apt install libvulkan-dev glslang-tools
cmake -S . -B build -G Ninja && cmake --build build --target vulkan_gemm
./build/vulkan_gemm build/gemm_tiled.spv 2048
```

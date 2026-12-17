# Getting started notes

The original tutorial for this repository. Paths and commands in Parts 2 to 4 refer to commit `9e0aafd`.

| File | What it teaches |
|---|---|
| `common.h` | Error checking: why you check every CUDA call |
| `00_check_device.cu` | Your GPU's real limits (SMs, shared memory, bandwidth, FP32 peak) |
| `01_vector_add.cu` | The 5 steps of every CUDA program + a **memory-bound** kernel |
| `02_gemm.cu` | Matrix multiply: naive vs. tiled (shared memory) vs. cuBLAS, timed fairly and verified |
| `Makefile` | One command to build, run and profile |

---

## Part 1: Set up the environment (about 1 hour, done once)

### Step 1. Update the NVIDIA driver (on Windows)
Download the latest Game Ready or Studio driver from nvidia.com or the NVIDIA app.
Then in PowerShell:
```powershell
nvidia-smi
```
You should see your RTX 3050 Ti.
**Why:** WSL2 uses the Windows driver. You never install a GPU driver inside Linux.

### Step 2. Install WSL2 + Ubuntu
PowerShell **as Administrator**:
```powershell
wsl --install -d Ubuntu-22.04
```
Restart the PC, open "Ubuntu" from the Start menu, and create a Linux username and password.
**Why:** real AI infrastructure runs on Linux, and so do most coding tests.

### Step 3. Check the GPU is visible inside Ubuntu
In the Ubuntu terminal:
```bash
nvidia-smi
```
Look at **"CUDA Version"** in the top right. That's the newest CUDA your driver supports.

### Step 4. Install build tools
```bash
sudo apt update && sudo apt upgrade -y
sudo apt install -y build-essential cmake git wget
```
**Why:** `g++` compiles the CPU side of your code, `make` runs the build, and `git` is for your GitHub portfolio.

### Step 5. Install the CUDA Toolkit (WSL version)
```bash
wget https://developer.download.nvidia.com/compute/cuda/repos/wsl-ubuntu/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt update
sudo apt install -y cuda-toolkit
```
⚠️ Install `cuda-toolkit`, **not** `cuda` or any `nvidia-driver` package. Those would try to install a Linux driver and break WSL GPU access.

If NVIDIA's site shows a newer keyring version, use that one. The toolkit version must be **≤** the "CUDA Version" from Step 3. If it isn't, update the Windows driver.

### Step 6. Add CUDA to your PATH
```bash
echo 'export PATH=/usr/local/cuda/bin:$PATH' >> ~/.bashrc
echo 'export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH' >> ~/.bashrc
source ~/.bashrc
nvcc --version
```
**Why:** `nvcc` is the CUDA compiler. It splits your `.cu` file into GPU code (compiled for sm_86) and CPU code (passed to g++).

### Step 7. Allow the profiler to read GPU counters (on Windows)
Without this, `ncu` fails with `ERR_NVGPUCTRPERM`.
- Open **NVIDIA Control Panel** → menu **Desktop** → tick **Enable Developer Settings**
- Go to **Developer → Manage GPU Performance Counters** → choose **"Allow access to the GPU performance counters to all users"** → Apply

(In the newer NVIDIA app this setting may be in a different place. Look for "GPU performance counters".)

### Step 8. Editor: VS Code + WSL
Install VS Code on Windows and add the **WSL** extension plus the **Nsight Visual Studio Code Edition** extension (for CUDA syntax highlighting). Then from Ubuntu:
```bash
code .
```
VS Code opens on Windows but edits and builds inside Linux.

### Laptop tips
- **Plug in the charger.** On battery the GPU slows down and your numbers become meaningless.
- Keep your projects in the Linux home folder (`~/`), not in `/mnt/c/...`. File access is much faster there.

---

## Part 2: Build and run

Put this folder in your Linux home (for example `~/cuda-starter`), then:
```bash
cd ~/cuda-starter
make          # build all three programs
make run      # run them in order
```

Or one at a time:
```bash
./00_check_device
./01_vector_add
./02_gemm              # N=2048, 10 runs
./02_gemm 4096 5       # bigger matrix, 5 runs
```

---

## Part 3: What to look for (this is where the learning happens)

**00_check_device.** Write down two numbers: **peak bandwidth** (about 192 GB/s) and **peak FP32** (several thousand GFLOP/s). Every kernel you ever write is limited by one of these two.

**01_vector_add.** Your bandwidth should land somewhere around 70–90% of peak. The kernel does almost no math. It's waiting on memory. This is called **memory-bound**, and it's why "kernel fusion" matters in LLM inference.

**02_gemm.** Compare the three rows:
- **naive** uses only a small fraction of peak. Threads keep re-reading the same data from VRAM.
- **tiled** should be clearly faster. Each block loads a tile into shared memory once, and the threads reuse it 16 times.
- **cuBLAS** is far ahead. The gap between tiled and cuBLAS is your learning roadmap.

Your exact numbers will vary with your laptop's heat and power. Run each program 2–3 times.

### Profile it
```bash
make profile
```
For each kernel, look at **Compute (SM) Throughput %** and **Memory Throughput %**.
- Naive: memory high, compute low → limited by memory traffic.
- Tiled: compute should go up. That's the effect of reuse.

---

## Part 4: Exercises (do them in order, and commit each to GitHub)

1. **Change `TILE` to 32** in `02_gemm.cu`. Faster or slower? Why? (Hint: threads per block, shared memory per block, occupancy.)
2. **Break it on purpose.** Delete the second `__syncthreads()` in `gemm_tiled`. Does the check still PASS every time? This is a race condition.
3. **Odd sizes.** Run `./02_gemm 1000`. It should still PASS. Find the lines that make that work.
4. **Each thread computes 4 outputs instead of 1** (register tiling). This is the first big jump toward cuBLAS speed.
5. **Vectorized loads.** Load `float4` (16 bytes) instead of `float` (4 bytes).
6. **Write a softmax kernel** using warp shuffles (`__shfl_down_sync`). This is your first LLM building block.

**Reading alongside:** Simon Boehm's blog post *"How to Optimize a CUDA Matmul Kernel"* walks from naive to near-cuBLAS one step at a time. Exercises 4–5 follow that path.

For each exercise, add a line to a results table in this README (kernel, time, GFLOP/s, % of cuBLAS). That table of real measurements is what makes the repo convincing to a reviewer.

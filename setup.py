import os
from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.6")

kernel_sources = sorted(str(p.relative_to(ROOT)) for p in (ROOT / "kernels").glob("*/*.cu"))

setup(
    ext_modules=[
        CUDAExtension(
            "roboverse._C",
            ["python/roboverse/csrc/bindings.cpp", *kernel_sources],
            include_dirs=[str(ROOT / "include"), str(ROOT / "kernels")],
            extra_compile_args={"cxx": ["-O3"], "nvcc": ["-O3", "-lineinfo"]},
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)

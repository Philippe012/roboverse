"""Triton versions of the GEMM, softmax, RMSNorm and INT4 GEMV kernels."""

import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({"BM": 128, "BN": 128, "BK": 16}, num_warps=8, num_stages=3),
        triton.Config({"BM": 128, "BN": 64, "BK": 32}, num_warps=4, num_stages=3),
        triton.Config({"BM": 64, "BN": 128, "BK": 32}, num_warps=4, num_stages=3),
        triton.Config({"BM": 64, "BN": 64, "BK": 32}, num_warps=4, num_stages=4),
    ],
    key=["n"],
)
@triton.jit
def _matmul_kernel(a, b, c, n, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, n, BK):
        ks = k0 + tl.arange(0, BK)
        a_tile = tl.load(
            a + rows[:, None] * n + ks[None, :],
            mask=(rows[:, None] < n) & (ks[None, :] < n),
            other=0.0,
        )
        b_tile = tl.load(
            b + ks[:, None] * n + cols[None, :],
            mask=(ks[:, None] < n) & (cols[None, :] < n),
            other=0.0,
        )
        acc = tl.dot(a_tile, b_tile, acc, input_precision="ieee")
    tl.store(
        c + rows[:, None] * n + cols[None, :], acc, mask=(rows[:, None] < n) & (cols[None, :] < n)
    )


def matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Square GEMM with FP32 output. FP32 inputs use full FP32 FMA, not TF32."""
    n = a.shape[0]
    c = torch.empty((n, n), device=a.device, dtype=torch.float32)
    grid = lambda meta: (triton.cdiv(n, meta["BM"]), triton.cdiv(n, meta["BN"]))  # noqa: E731
    _matmul_kernel[grid](a, b, c, n)
    return c


@triton.jit
def _softmax_kernel(x, y, cols, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64) * cols
    offsets = tl.arange(0, BLOCK)
    running_max = tl.full((BLOCK,), float("-inf"), tl.float32)
    running_sum = tl.zeros((BLOCK,), tl.float32)
    for start in range(0, cols, BLOCK):
        values = tl.load(
            x + row + start + offsets, mask=start + offsets < cols, other=float("-inf")
        )
        new_max = tl.maximum(running_max, values)
        scale = tl.where(new_max == float("-inf"), 0.0, tl.exp(running_max - new_max))
        running_sum = running_sum * scale + tl.where(
            values == float("-inf"), 0.0, tl.exp(values - new_max)
        )
        running_max = new_max
    row_max = tl.max(running_max, 0)
    total = tl.sum(running_sum * tl.exp(running_max - row_max), 0)
    for start in range(0, cols, BLOCK):
        mask = start + offsets < cols
        values = tl.load(x + row + start + offsets, mask=mask)
        tl.store(y + row + start + offsets, tl.exp(values - row_max) / total, mask=mask)


def softmax(x: torch.Tensor) -> torch.Tensor:
    rows, cols = x.shape
    y = torch.empty_like(x)
    _softmax_kernel[(rows,)](x, y, cols, BLOCK=min(triton.next_power_of_2(cols), 4096))
    return y


@triton.jit
def _rmsnorm_kernel(x, weight, y, cols, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64) * cols
    offsets = tl.arange(0, BLOCK)
    squares = tl.zeros((BLOCK,), tl.float32)
    for start in range(0, cols, BLOCK):
        values = tl.load(x + row + start + offsets, mask=start + offsets < cols, other=0.0)
        squares += values * values
    inv_rms = tl.rsqrt(tl.sum(squares, 0) / cols + eps)
    for start in range(0, cols, BLOCK):
        mask = start + offsets < cols
        values = tl.load(x + row + start + offsets, mask=mask)
        w = tl.load(weight + start + offsets, mask=mask)
        tl.store(y + row + start + offsets, values * inv_rms * w, mask=mask)


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    rows, cols = x.shape
    y = torch.empty_like(x)
    _rmsnorm_kernel[(rows,)](x, weight, y, cols, eps, BLOCK=min(triton.next_power_of_2(cols), 4096))
    return y


@triton.jit
def _gemv_int4_kernel(
    weights,
    scales,
    x,
    y,
    rows,
    words,
    groups,
    GROUP: tl.constexpr,
    ROWS: tl.constexpr,
    WORDS: tl.constexpr,
):
    row_ids = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    row_mask = row_ids < rows
    shifts = tl.arange(0, 8) * 4
    acc = tl.zeros((ROWS,), tl.float32)
    for w0 in range(0, words, WORDS):
        word_ids = w0 + tl.arange(0, WORDS)
        packed = tl.load(
            weights + row_ids[:, None].to(tl.int64) * words + word_ids[None, :],
            mask=row_mask[:, None],
            other=0,
        )
        q = ((packed[:, :, None] >> shifts[None, None, :]) & 0xF) - 8
        group_ids = word_ids * 8 // GROUP
        scale = tl.load(
            scales + row_ids[:, None].to(tl.int64) * groups + group_ids[None, :],
            mask=row_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        xs = tl.load(x + word_ids[:, None] * 8 + shifts[None, :] // 4)
        acc += tl.sum(tl.sum(q.to(tl.float32) * xs[None, :, :], 2) * scale, 1)
    tl.store(y + row_ids, acc, mask=row_mask)


def gemv_int4(
    weights: torch.Tensor, scales: torch.Tensor, x: torch.Tensor, group_size: int
) -> torch.Tensor:
    rows, words = weights.shape
    y = torch.empty(rows, device=x.device, dtype=torch.float32)
    block_words = 32
    if words % block_words:
        raise ValueError(f"columns must be a multiple of {block_words * 8}")
    grid = (triton.cdiv(rows, 4),)
    _gemv_int4_kernel[grid](
        weights,
        scales,
        x,
        y,
        rows,
        words,
        scales.shape[1],
        GROUP=group_size,
        ROWS=4,
        WORDS=block_words,
    )
    return y

"""Symmetric INT4 weight packing in the layout `gemv_int4` reads."""

import torch


def quantize_int4(weight: torch.Tensor, group_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (packed int32 of shape (rows, cols / 8), fp16 scales of shape (rows, groups))."""
    rows, cols = weight.shape
    groups = weight.float().reshape(rows, cols // group_size, group_size)
    scales = (groups.abs().amax(dim=-1) / 7).clamp(min=1e-8).half()
    q = torch.round(groups / scales.float().unsqueeze(-1)).clamp(-8, 7).to(torch.int32) + 8
    nibbles = q.reshape(rows, cols // 8, 8)
    shifts = torch.arange(0, 32, 4, device=weight.device, dtype=torch.int32)
    packed = (nibbles << shifts).sum(dim=-1, dtype=torch.int64)
    packed = torch.where(packed >= 2**31, packed - 2**32, packed).to(torch.int32)
    return packed, scales


def dequantize_int4(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    rows, words = packed.shape
    shifts = torch.arange(0, 32, 4, device=packed.device, dtype=torch.int32)
    q = ((packed.unsqueeze(-1) >> shifts) & 0xF) - 8
    group_size = words * 8 // scales.shape[1]
    values = q.reshape(rows, scales.shape[1], group_size).float() * scales.float().unsqueeze(-1)
    return values.reshape(rows, words * 8)

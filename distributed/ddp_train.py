"""Train a small causal transformer on synthetic data with DistributedDataParallel."""

import argparse
import os
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.nn.parallel import DistributedDataParallel

VOCAB = 256


class TinyLM(nn.Module):
    def __init__(self, width: int, layers: int, heads: int, context: int) -> None:
        super().__init__()
        self.embed = nn.Embedding(VOCAB, width)
        self.position = nn.Parameter(torch.zeros(context, width))
        layer = nn.TransformerEncoderLayer(width, heads, 4 * width, batch_first=True,
                                           norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, layers)
        self.head = nn.Linear(width, VOCAB)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        mask = nn.Transformer.generate_square_subsequent_mask(tokens.shape[1], device=tokens.device)
        x = self.embed(tokens) + self.position[: tokens.shape[1]]
        return self.head(self.blocks(x, mask=mask, is_causal=True))


def batch(size: int, context: int, generator: torch.Generator) -> torch.Tensor:
    """Repeating sequences, so the loss falls as the model learns the pattern."""
    start = torch.randint(0, VOCAB, (size, 1), generator=generator)
    step = torch.randint(1, 8, (size, 1), generator=generator)
    return ((start + step * torch.arange(context + 1)) % VOCAB).cuda()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--context", type=int, default=128)
    args = parser.parse_args()

    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    torch.manual_seed(0)

    model = DistributedDataParallel(TinyLM(256, 4, 4, args.context).cuda())
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    generator = torch.Generator().manual_seed(rank)

    first_loss = None
    start = time.perf_counter()
    for step in range(args.steps):
        tokens = batch(args.batch, args.context, generator)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(tokens[:, :-1])
            loss = F.cross_entropy(logits.reshape(-1, VOCAB).float(), tokens[:, 1:].reshape(-1))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        first_loss = first_loss or loss.item()
        if rank == 0 and step % 50 == 0:
            print(f"step {step:4}  loss {loss.item():.3f}")
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    if rank == 0:
        tokens_per_s = args.steps * args.batch * args.context * world / elapsed
        print(f"world {world}: loss {first_loss:.3f} -> {loss.item():.3f}, "
              f"{tokens_per_s:,.0f} tokens/s")
        if loss.item() >= first_loss:
            raise SystemExit("loss did not decrease")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

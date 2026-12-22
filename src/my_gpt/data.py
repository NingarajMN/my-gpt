"""Memory-mapped binary token dataset for fast, low-RAM GPT pre-training."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch


class TokenDataset:
    """Random contiguous window sampler over a uint16 memmap token file."""

    def __init__(self, bin_path: str | Path, ctx_len: int) -> None:
        self.bin_path = Path(bin_path)
        if not self.bin_path.exists():
            raise FileNotFoundError(f"Token binary file not found: {self.bin_path}")
        self.ctx_len = ctx_len
        self.data = np.memmap(self.bin_path, dtype=np.uint16, mode="r")
        if len(self.data) <= ctx_len:
            raise ValueError(
                f"Dataset {self.bin_path} has only {len(self.data)} tokens, "
                f"need more than ctx_len ({ctx_len})."
            )

    def __len__(self) -> int:
        return len(self.data)

    def get_batch(
        self,
        batch_size: int,
        device: torch.device | str = "cpu",
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample a batch of (x, y) where y is x shifted right by 1 token."""
        max_start = len(self.data) - self.ctx_len - 1
        starts = torch.randint(
            low=0,
            high=max_start + 1,
            size=(batch_size,),
            generator=generator,
        ).tolist()

        x = torch.stack(
            [
                torch.from_numpy(
                    np.array(self.data[s : s + self.ctx_len], dtype=np.int64)
                )
                for s in starts
            ]
        )
        y = torch.stack(
            [
                torch.from_numpy(
                    np.array(self.data[s + 1 : s + 1 + self.ctx_len], dtype=np.int64)
                )
                for s in starts
            ]
        )

        device_obj = torch.device(device)
        if device_obj.type == "cuda":
            x = x.pin_memory().to(device_obj, non_blocking=True)
            y = y.pin_memory().to(device_obj, non_blocking=True)
        else:
            x = x.to(device_obj)
            y = y.to(device_obj)

        return x, y

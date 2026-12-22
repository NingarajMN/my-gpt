"""Unit tests for the memory-mapped TokenDataset."""

from pathlib import Path

import numpy as np
import torch

from my_gpt.data import TokenDataset


def test_token_dataset_shapes_shift_and_determinism(tmp_path: Path) -> None:
    bin_path = tmp_path / "train.bin"
    arr = np.arange(0, 500, dtype=np.uint16)
    arr.tofile(bin_path)

    ds = TokenDataset(bin_path, ctx_len=16)
    assert len(ds) == 500

    g1 = torch.Generator().manual_seed(99)
    x1, y1 = ds.get_batch(batch_size=4, device="cpu", generator=g1)
    assert x1.shape == (4, 16)
    assert y1.shape == (4, 16)
    assert x1.dtype == torch.int64
    assert torch.equal(y1[:, :-1], x1[:, 1:])

    g2 = torch.Generator().manual_seed(99)
    x2, y2 = ds.get_batch(batch_size=4, device="cpu", generator=g2)
    assert torch.equal(x1, x2)
    assert torch.equal(y1, y2)

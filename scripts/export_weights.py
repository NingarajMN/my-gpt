"""Export a lightweight inference-only checkpoint (strips AdamW optimizer state).

Typical size reduction:
- small_30m : ~404 MB (full) -> ~67 MB  (fp16 weights-only)
- medium_88m: ~1.05 GB (full) -> ~176 MB (fp16 weights-only)

Example:
    python scripts/export_weights.py --in-ckpt runs/code_88m/best.pt --out-ckpt runs/code_88m/model_fp16.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


def export_checkpoint(in_path: Path, out_path: Path, dtype: str = "float16") -> tuple[int, int]:
    ckpt = torch.load(in_path, map_location="cpu", weights_only=False)
    state = ckpt["model"]

    if dtype == "float16":
        cast_state = {
            k: (v.half() if torch.is_floating_point(v) else v)
            for k, v in state.items()
        }
    elif dtype == "bfloat16":
        cast_state = {
            k: (v.bfloat16() if torch.is_floating_point(v) else v)
            for k, v in state.items()
        }
    else:
        cast_state = {
            k: (v.float() if torch.is_floating_point(v) else v)
            for k, v in state.items()
        }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": cast_state,
            "config": ckpt["config"],
            "step": ckpt.get("step"),
            "best_val_loss": ckpt.get("best_val_loss"),
            "weights_only_export": True,
            "dtype": dtype,
        },
        out_path,
    )
    return in_path.stat().st_size, out_path.stat().st_size


def main() -> None:
    parser = argparse.ArgumentParser(description="Export lightweight inference-only MyGPT weights.")
    parser.add_argument("--in-ckpt", type=Path, required=True, help="Input training checkpoint (e.g. best.pt)")
    parser.add_argument("--out-ckpt", type=Path, required=True, help="Output weights-only path (e.g. model_fp16.pt)")
    parser.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default="float16")
    args = parser.parse_args()

    before_bytes, after_bytes = export_checkpoint(args.in_ckpt, args.out_ckpt, dtype=args.dtype)
    ratio = before_bytes / max(1, after_bytes)
    print(f"Exported lightweight checkpoint to {args.out_ckpt}")
    print(f"  before: {before_bytes / 1e6:.1f} MB")
    print(f"  after : {after_bytes / 1e6:.1f} MB ({ratio:.1f}x smaller, dtype={args.dtype})")


if __name__ == "__main__":
    main()

"""Text generation CLI for a trained MyGPT checkpoint.

Includes a --no-kv-cache flag so you can benchmark KV-cache speedup firsthand.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from .config import GPTConfig
from .model import MyGPT
from .tokenizer import BPETokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate text from a MyGPT checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--prompt", type=str, default="Once upon a time")
    parser.add_argument("--max-new-tokens", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--no-kv-cache", action="store_true", help="Disable KV-cache for speed comparison.")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    tokenizer = BPETokenizer.load(args.tokenizer)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config = GPTConfig(**ckpt["config"])

    model = MyGPT(config).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    prompt_ids = tokenizer.encode(args.prompt)
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    use_cache = not args.no_kv_cache
    t0 = time.perf_counter()
    out_ids = model.generate(
        idx,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k if args.top_k > 0 else None,
        top_p=args.top_p if 0.0 < args.top_p < 1.0 else None,
        eos_id=tokenizer.eos_id,
        use_kv_cache=use_cache,
    )[0].tolist()
    elapsed = max(1e-6, time.perf_counter() - t0)
    generated_tokens = len(out_ids) - len(prompt_ids)

    print(tokenizer.decode(out_ids))
    print("-" * 60)
    print(
        f"Generated {generated_tokens} tokens in {elapsed:.2f}s "
        f"({generated_tokens / elapsed:.1f} tok/s | kv_cache={use_cache} | device={device})"
    )


if __name__ == "__main__":
    main()

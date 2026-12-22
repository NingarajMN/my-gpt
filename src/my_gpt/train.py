"""Pre-training loop for MyGPT with AdamW, cosine LR, AMP, MFU, and checkpointing.

Example (local CPU smoke test):
    python -m my_gpt.train --preset tiny_cpu --data-dir data/tiny_smoke --out-dir runs/smoke --max-steps 200 --eval-interval 50 --device cpu

Example (Colab Pro L4/A100):
    python -m my_gpt.train --preset medium_88m --data-dir data/fineweb_500m --out-dir /content/drive/MyDrive/my_gpt/medium_88m --max-steps 10000 --batch-size 16 --grad-accum 8 --compile
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, Optional

import torch

from .config import GPTConfig, PRESETS, get_preset
from .data import TokenDataset
from .model import MyGPT
from .tokenizer import BPETokenizer

# Approximate fp16/bf16 tensor-core peak FLOPs for common Colab GPUs (used for MFU).
GPU_PEAK_FLOPS: Dict[str, float] = {
    "H100": 989e12,
    "A100": 312e12,
    "L4": 121e12,
    "V100": 125e12,
    "T4": 65e12,
}


def detect_gpu_peak_flops(device: torch.device) -> Optional[float]:
    if device.type != "cuda":
        return None
    name = torch.cuda.get_device_name(device).upper()
    for key, flops in GPU_PEAK_FLOPS.items():
        if key in name:
            return flops
    return None


def get_lr(step: int, max_steps: int, lr: float, min_lr: float, warmup_steps: int) -> float:
    """Linear warmup followed by cosine decay down to min_lr."""
    if step < warmup_steps:
        return lr * (step + 1) / max(1, warmup_steps)
    if step >= max_steps:
        return min_lr
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (lr - min_lr)


def configure_optimizer(
    model: MyGPT,
    lr: float,
    weight_decay: float,
    betas: tuple[float, float],
    device: torch.device,
) -> torch.optim.AdamW:
    """Apply weight decay only to 2D+ tensors (linear weights & embeddings)."""
    decay_params = []
    nodecay_params = []
    for _, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.dim() >= 2:
            decay_params.append(param)
        else:
            nodecay_params.append(param)

    groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]
    use_fused = (
        device.type == "cuda"
        and "fused" in inspect.signature(torch.optim.AdamW).parameters
    )
    return torch.optim.AdamW(groups, lr=lr, betas=betas, fused=use_fused)


@torch.no_grad()
def estimate_loss(
    model: MyGPT,
    train_ds: TokenDataset,
    val_ds: TokenDataset,
    eval_iters: int,
    batch_size: int,
    device: torch.device,
    autocast_ctx,
) -> Dict[str, float]:
    model.eval()
    out: Dict[str, float] = {}
    for split, ds in (("train", train_ds), ("val", val_ds)):
        losses = torch.zeros(eval_iters)
        for i in range(eval_iters):
            x, y = ds.get_batch(batch_size, device=device)
            with autocast_ctx:
                _, loss, _ = model(x, targets=y)
            losses[i] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def save_checkpoint(
    path: Path,
    model: MyGPT,
    optimizer: torch.optim.AdamW,
    config: GPTConfig,
    step: int,
    best_val_loss: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model
    torch.save(
        {
            "model": raw_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": config.to_dict(),
            "step": step,
            "best_val_loss": best_val_loss,
        },
        path,
    )


def default_lr_for_preset(preset: str) -> float:
    return {
        "tiny_cpu": 1e-3,
        "small_30m": 6e-4,
        "medium_88m": 5e-4,
        "large_126m": 3e-4,
    }.get(preset, 5e-4)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MyGPT from scratch.")
    parser.add_argument("--preset", choices=sorted(PRESETS), default="tiny_cpu")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/exp"))
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--eval-iters", type=int, default=20)
    parser.add_argument("--save-interval", type=int, default=200)
    parser.add_argument("--sample-prompt", type=str, default="Once upon a time")
    parser.add_argument("--sample-tokens", type=int, default=64)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile (GPU recommended).")
    parser.add_argument("--resume", type=Path, default=None, help="Path to checkpoint to resume from.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    if device.type == "cuda":
        torch.cuda.manual_seed(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    config = get_preset(args.preset)
    tok_path = args.data_dir / "tokenizer.json"
    tokenizer = BPETokenizer.load(tok_path) if tok_path.exists() else None
    if tokenizer is not None and tokenizer.vocab_size != config.vocab_size:
        print(
            f"[info] Updating config.vocab_size {config.vocab_size} -> "
            f"{tokenizer.vocab_size} to match {tok_path.name}"
        )
        config.vocab_size = tokenizer.vocab_size

    lr = args.lr if args.lr is not None else default_lr_for_preset(args.preset)
    min_lr = lr * args.min_lr_ratio
    warmup_steps = (
        args.warmup_steps if args.warmup_steps is not None else max(10, int(0.05 * args.max_steps))
    )

    train_ds = TokenDataset(args.data_dir / "train.bin", ctx_len=config.ctx_len)
    val_ds = TokenDataset(args.data_dir / "val.bin", ctx_len=config.ctx_len)

    model = MyGPT(config).to(device)
    optimizer = configure_optimizer(model, lr=lr, weight_decay=args.weight_decay, betas=(0.9, 0.95), device=device)

    start_step = 0
    best_val_loss = float("inf")

    if args.resume is not None:
        print(f"Resuming from checkpoint: {args.resume}")
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = int(ckpt["step"]) + 1
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        print(f"  resumed at step {start_step}, best_val_loss={best_val_loss:.4f}")

    if args.compile and device.type == "cuda":
        print("Compiling model with torch.compile...")
        model = torch.compile(model)

    # Mixed precision setup: only use bfloat16 on Ampere+ (sm_80+) with native
    # Tensor Core support; Turing/Volta GPUs (e.g. Tesla T4) run much faster in float16.
    if device.type == "cuda":
        major, _ = torch.cuda.get_device_capability(device)
        use_bf16 = major >= 8 and torch.cuda.is_bf16_supported()
        amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
        autocast_ctx = torch.amp.autocast(device_type="cuda", dtype=amp_dtype)
        scaler = torch.amp.GradScaler("cuda", enabled=not use_bf16)
        dtype_name = "bfloat16" if use_bf16 else "float16"
    else:
        autocast_ctx = nullcontext()
        scaler = None
        dtype_name = "float32"

    peak_flops = detect_gpu_peak_flops(device)
    tokens_per_step = args.batch_size * config.ctx_len * args.grad_accum

    args.out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.out_dir / "metrics.jsonl"
    if args.resume is None and metrics_path.exists():
        # Start a clean metrics log for fresh runs so plots never jump back to step 0
        metrics_path.unlink()

    raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model
    print("=" * 68)
    print(f"MyGPT Training | preset={args.preset} | params={raw_model.num_params():,}")
    print(f"  device={device} | dtype={dtype_name} | ctx_len={config.ctx_len}")
    print(f"  batch={args.batch_size} x grad_accum={args.grad_accum} => {tokens_per_step:,} tok/step")
    print(f"  lr={lr:.2e} -> {min_lr:.2e} | warmup={warmup_steps} | max_steps={args.max_steps}")
    print(f"  train_tokens={len(train_ds):,} | val_tokens={len(val_ds):,}")
    print("=" * 68)

    model.train()
    t0 = time.perf_counter()
    tokens_since_log = 0

    for step in range(start_step, args.max_steps):
        cur_lr = get_lr(step, args.max_steps, lr, min_lr, warmup_steps)
        for group in optimizer.param_groups:
            group["lr"] = cur_lr

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0

        for _ in range(args.grad_accum):
            x, y = train_ds.get_batch(args.batch_size, device=device)
            with autocast_ctx:
                _, loss, _ = model(x, targets=y)
                scaled_loss = loss / args.grad_accum

            if scaler is not None and scaler.is_enabled():
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()
            step_loss += scaled_loss.item()

        if args.grad_clip > 0.0:
            if scaler is not None and scaler.is_enabled():
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

        if scaler is not None and scaler.is_enabled():
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        tokens_since_log += tokens_per_step

        is_eval = (step % args.eval_interval == 0) or (step == args.max_steps - 1)
        is_log = is_eval or (step % max(1, args.eval_interval // 5) == 0)

        if is_log:
            elapsed = max(1e-6, time.perf_counter() - t0)
            tok_per_sec = tokens_since_log / elapsed
            mfu = (
                raw_model.estimate_mfu(tok_per_sec, peak_flops)
                if peak_flops is not None
                else None
            )
            mfu_str = f" | mfu={mfu * 100:.1f}%" if mfu is not None else ""
            print(
                f"step {step:6d}/{args.max_steps} | loss={step_loss:.4f} | "
                f"lr={cur_lr:.2e} | {tok_per_sec:,.0f} tok/s{mfu_str}"
            )
            record = {
                "step": step,
                "train_step_loss": round(step_loss, 5),
                "lr": cur_lr,
                "tok_per_sec": round(tok_per_sec, 1),
                "mfu": round(mfu, 4) if mfu is not None else None,
            }

            if is_eval:
                losses = estimate_loss(
                    model, train_ds, val_ds, args.eval_iters, args.batch_size, device, autocast_ctx
                )
                print(
                    f"  --> eval | train_loss={losses['train']:.4f} | "
                    f"val_loss={losses['val']:.4f}"
                )
                record["train_loss"] = round(losses["train"], 5)
                record["val_loss"] = round(losses["val"], 5)

                if losses["val"] < best_val_loss:
                    best_val_loss = losses["val"]
                    save_checkpoint(args.out_dir / "best.pt", model, optimizer, config, step, best_val_loss)
                    print(f"  --> saved new best.pt (val_loss={best_val_loss:.4f})")

                if tokenizer is not None and args.sample_tokens > 0:
                    prompt_ids = tokenizer.encode(args.sample_prompt, add_bos=False)
                    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
                    out_ids = raw_model.generate(
                        idx,
                        max_new_tokens=args.sample_tokens,
                        temperature=0.8,
                        top_k=40,
                        eos_id=tokenizer.eos_id,
                    )[0].tolist()
                    sample_text = tokenizer.decode(out_ids)
                    is_code_prompt = (
                        "\n" in args.sample_prompt
                        or args.sample_prompt.lstrip().startswith(("def ", "class ", "import ", "#"))
                    )
                    if is_code_prompt:
                        print(f"  --> sample:\n{sample_text}\n")
                    else:
                        print(f"  --> sample: {sample_text.replace(chr(10), ' ')}")

            with open(metrics_path, "a", encoding="utf-8") as mf:
                mf.write(json.dumps(record) + "\n")

            t0 = time.perf_counter()
            tokens_since_log = 0

        if (step > 0 and step % args.save_interval == 0) or (step == args.max_steps - 1):
            save_checkpoint(args.out_dir / "latest.pt", model, optimizer, config, step, best_val_loss)

    print(f"\nTraining complete! Best val_loss: {best_val_loss:.4f}")
    print(f"Checkpoints and metrics saved to: {args.out_dir}")


if __name__ == "__main__":
    main()

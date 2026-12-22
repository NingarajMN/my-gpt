"""Supervised Instruction Fine-Tuning (SFT) for MyGPT.

Turns a pre-trained base MyGPT checkpoint into a chat / coding assistant by
training on `<|user|> ... <|assistant|> ... <|eos|>` pairs with assistant-only
loss masking (prompt tokens are masked with ignore_index=-100).

Example:
    python -m my_gpt.sft \
      --base-checkpoint /content/drive/MyDrive/my_gpt_runs/code_30m/best.pt \
      --tokenizer data/python_codes_16k/tokenizer.json \
      --out-dir /content/drive/MyDrive/my_gpt_runs/code_30m_sft \
      --epochs 2 --batch-size 16 --grad-accum 2 --lr 5e-5
"""

from __future__ import annotations

import argparse
import json
import random
import time
from contextlib import nullcontext
from pathlib import Path
from typing import List, Tuple

import torch
from datasets import load_dataset

from .config import GPTConfig
from .model import MyGPT
from .tokenizer import BPETokenizer
from .train import configure_optimizer, get_lr, save_checkpoint


def encode_sft_example(
    tokenizer: BPETokenizer,
    instruction: str,
    response: str,
    ctx_len: int,
    input_text: str = "",
) -> Tuple[List[int], List[int]]:
    """Build (x, y) token lists with prompt tokens masked to -100 in y."""
    user_msg = instruction.strip()
    if input_text.strip():
        user_msg = f"{user_msg}\n\nInput:\n{input_text.strip()}"

    prompt_str = f"<|user|>\n{user_msg}\n<|assistant|>\n"
    prompt_ids = tokenizer.encode(prompt_str)
    resp_ids = tokenizer.encode(response.strip(), add_eos=True)

    full = (prompt_ids + resp_ids)[: ctx_len + 1]
    if len(full) < 2:
        return [], []

    x = full[:-1]
    y = full[1:]

    # Mask every target position that belongs to the user prompt
    prompt_target_cutoff = max(0, len(prompt_ids) - 1)
    y = [(-100 if i < prompt_target_cutoff else tid) for i, tid in enumerate(y)]
    return x, y


def collate_sft_batch(
    examples: List[Tuple[List[int], List[int]]],
    pad_id: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    max_len = max(len(x) for x, _ in examples)
    xs = [x + [pad_id] * (max_len - len(x)) for x, _ in examples]
    ys = [y + [-100] * (max_len - len(y)) for _, y in examples]
    x_t = torch.tensor(xs, dtype=torch.long, device=device)
    y_t = torch.tensor(ys, dtype=torch.long, device=device)
    return x_t, y_t


@torch.no_grad()
def eval_sft(
    model: MyGPT,
    val_examples: List[Tuple[List[int], List[int]]],
    batch_size: int,
    pad_id: int,
    device: torch.device,
    autocast_ctx,
) -> float:
    model.eval()
    losses = []
    for i in range(0, len(val_examples), batch_size):
        batch = val_examples[i : i + batch_size]
        x, y = collate_sft_batch(batch, pad_id=pad_id, device=device)
        with autocast_ctx:
            _, loss, _ = model(x, targets=y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / max(1, len(losses))


def main() -> None:
    parser = argparse.ArgumentParser(description="Instruction fine-tune (SFT) a MyGPT checkpoint.")
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument(
        "--dataset",
        type=str,
        default="iamtarun/python_code_instructions_18k_alpaca",
        help="Hugging Face instruction dataset with instruction/input/output fields.",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("runs/sft"))
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--max-examples", type=int, default=None)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--sample-prompt", type=str, default="Write a Python function to reverse a string.")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile (GPU recommended).")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    tokenizer = BPETokenizer.load(args.tokenizer)
    pad_id = tokenizer.pad_id if tokenizer.pad_id is not None else 0

    ckpt = torch.load(args.base_checkpoint, map_location=device, weights_only=False)
    config = GPTConfig(**ckpt["config"])
    model = MyGPT(config).to(device)
    model.load_state_dict(ckpt["model"])

    print(f"Loading SFT dataset: {args.dataset}...")
    ds = load_dataset(args.dataset, split="train")
    examples: List[Tuple[List[int], List[int]]] = []
    for i, row in enumerate(ds):
        if args.max_examples is not None and i >= args.max_examples:
            break
        x, y = encode_sft_example(
            tokenizer,
            instruction=row.get("instruction", ""),
            input_text=row.get("input", ""),
            response=row.get("output", ""),
            ctx_len=config.ctx_len,
        )
        if x and any(t != -100 for t in y):
            examples.append((x, y))

    random.shuffle(examples)
    val_size = max(50, min(500, int(0.05 * len(examples))))
    val_examples = examples[:val_size]
    train_examples = examples[val_size:]

    steps_per_epoch = max(1, len(train_examples) // (args.batch_size * args.grad_accum))
    max_steps = steps_per_epoch * args.epochs
    warmup_steps = max(5, int(0.05 * max_steps))
    min_lr = args.lr * 0.1

    optimizer = configure_optimizer(
        model, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95), device=device
    )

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

    args.out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.out_dir / "metrics.jsonl"
    if metrics_path.exists():
        metrics_path.unlink()

    if args.compile and device.type == "cuda":
        print("Compiling SFT model with torch.compile...")
        model = torch.compile(model)
    raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model

    print("=" * 68)
    print(f"MyGPT SFT | params={raw_model.num_params():,} | device={device} | dtype={dtype_name}")
    print(f"  train_examples={len(train_examples):,} | val_examples={len(val_examples):,}")
    print(f"  epochs={args.epochs} | max_steps={max_steps} | lr={args.lr:.2e}")
    print("=" * 68)

    best_val = float("inf")
    global_step = 0
    model.train()

    for epoch in range(args.epochs):
        random.shuffle(train_examples)
        cursor = 0
        for _ in range(steps_per_epoch):
            cur_lr = get_lr(global_step, max_steps, args.lr, min_lr, warmup_steps)
            for group in optimizer.param_groups:
                group["lr"] = cur_lr

            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            t0 = time.perf_counter()

            for _ in range(args.grad_accum):
                batch = train_examples[cursor : cursor + args.batch_size]
                cursor += args.batch_size
                if not batch:
                    break
                x, y = collate_sft_batch(batch, pad_id=pad_id, device=device)
                with autocast_ctx:
                    _, loss, _ = model(x, targets=y)
                    scaled = loss / args.grad_accum
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(scaled).backward()
                else:
                    scaled.backward()
                step_loss += scaled.item()

            if args.grad_clip > 0:
                if scaler is not None and scaler.is_enabled():
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

            if scaler is not None and scaler.is_enabled():
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            is_eval = (global_step % args.eval_interval == 0) or (global_step == max_steps - 1)
            if is_eval or global_step % 25 == 0:
                dt = max(1e-6, time.perf_counter() - t0)
                print(
                    f"epoch {epoch + 1}/{args.epochs} | step {global_step:4d}/{max_steps} | "
                    f"loss={step_loss:.4f} | lr={cur_lr:.2e} | {dt:.2f}s/step"
                )
                rec = {"step": global_step, "train_step_loss": round(step_loss, 5), "lr": cur_lr, "tok_per_sec": 0.0}
                if is_eval:
                    val_loss = eval_sft(model, val_examples, args.batch_size, pad_id, device, autocast_ctx)
                    print(f"  --> sft eval | val_loss={val_loss:.4f}")
                    rec["val_loss"] = round(val_loss, 5)
                    if val_loss < best_val:
                        best_val = val_loss
                        save_checkpoint(args.out_dir / "best.pt", model, optimizer, config, global_step, best_val)
                        print(f"  --> saved new sft best.pt (val_loss={best_val:.4f})")

                    prompt_str = f"<|user|>\n{args.sample_prompt}\n<|assistant|>\n"
                    idx = torch.tensor([tokenizer.encode(prompt_str)], dtype=torch.long, device=device)
                    out_ids = raw_model.generate(
                        idx, max_new_tokens=96, temperature=0.3, top_k=40, eos_id=tokenizer.eos_id
                    )[0].tolist()
                    reply = tokenizer.decode(out_ids[idx.shape[1] :])
                    print(f"  --> sample reply:\n{reply}\n")

                with open(metrics_path, "a", encoding="utf-8") as mf:
                    mf.write(json.dumps(rec) + "\n")

            global_step += 1

    save_checkpoint(args.out_dir / "latest.pt", model, optimizer, config, global_step, best_val)
    print(f"\nSFT complete! Best val_loss: {best_val:.4f} | Saved to: {args.out_dir}")


if __name__ == "__main__":
    main()

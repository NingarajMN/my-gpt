"""Download, tokenize, and write uint16 memmap bins for TinyStories, FineWeb-Edu, or Tiny-Codes.

Examples:
    # Fast local CPU subset (2,000 TinyStories, vocab 2048):
    python scripts/prepare_data.py --dataset tinystories --max-stories 2000 --vocab-size 2048 --out-dir data/tiny_smoke

    # Full TinyStories for Stage 1 GPU run (small_30m):
    python scripts/prepare_data.py --dataset tinystories --vocab-size 8192 --out-dir data/tinystories_8k

    # Streaming FineWeb-Edu for general English (medium_88m / large_126m):
    python scripts/prepare_data.py --dataset fineweb-edu --max-tokens 500000000 --vocab-size 16384 --out-dir data/fineweb_500m

    # Streaming Python Code-GPT dataset with Fill-in-the-Middle (FIM):
    python scripts/prepare_data.py --dataset tiny-codes --language Python --fim-rate 0.5 --max-tokens 200000000 --vocab-size 16384 --out-dir data/python_codes_16k
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
from typing import Iterable, List, Optional

import numpy as np
from datasets import load_dataset
from tqdm import tqdm

# Allow running directly without `pip install -e .`
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from my_gpt.tokenizer import BPETokenizer, CODE_SPECIAL_TOKENS


def apply_fim_transform(text: str, rng: random.Random) -> str:
    """Convert a code snippet into Fill-in-the-Middle (PSM) format.

    Format: <|fim_prefix|>{prefix}<|fim_suffix|>{suffix}<|fim_middle|>{middle}
    """
    lines = text.splitlines(keepends=True)
    if len(lines) < 4:
        return text
    start = rng.randint(1, len(lines) - 2)
    end = rng.randint(start + 1, min(len(lines) - 1, start + max(2, len(lines) // 2)))
    prefix = "".join(lines[:start])
    middle = "".join(lines[start:end])
    suffix = "".join(lines[end:])
    return f"<|fim_prefix|>{prefix}<|fim_suffix|>{suffix}<|fim_middle|>{middle}"


def format_tiny_codes_row(row: dict) -> str:
    """Combine prompt + response from nampdn-ai/tiny-codes cleanly."""
    prompt = (row.get("prompt") or "").strip()
    response = (row.get("response") or "").strip()
    if not response:
        return ""
    if prompt:
        return f"# Task: {prompt}\n{response}\n"
    return f"{response}\n"


def iter_tiny_codes(language: str) -> Iterable[str]:
    ds = load_dataset("nampdn-ai/tiny-codes", split="train", streaming=True)
    target_lang = language.lower()
    for row in ds:
        if target_lang != "all":
            row_lang = (row.get("programming_language") or "").strip().lower()
            if row_lang != target_lang:
                continue
        text = format_tiny_codes_row(row)
        if text:
            yield text


def collect_tinystories(max_stories: Optional[int]) -> tuple[List[str], List[str]]:
    print("Loading roneneldan/TinyStories from Hugging Face...")
    ds = load_dataset("roneneldan/TinyStories")
    train_texts = [row["text"] for row in ds["train"]]
    val_texts = [row["text"] for row in ds["validation"]]
    if max_stories is not None:
        train_texts = train_texts[:max_stories]
        val_cap = max(50, max_stories // 10)
        val_texts = val_texts[:val_cap]
    return train_texts, val_texts


def stream_docs_to_bins(
    doc_stream_factory,
    dataset_label: str,
    out_dir: Path,
    vocab_size: int,
    max_tokens: int,
    val_ratio: float,
    tokenizer_sample_docs: int,
    extra_special_tokens: Optional[List[str]] = None,
    fim_rate: float = 0.0,
    batch_size: int = 512,
    reuse_tokenizer: Optional[Path] = None,
    seed: int = 42,
) -> None:
    print(f"Streaming {dataset_label}...")
    tok_path = out_dir / "tokenizer.json"

    if reuse_tokenizer is not None:
        print(f"Loading existing tokenizer from {reuse_tokenizer}")
        tok = BPETokenizer.load(reuse_tokenizer)
        tok.save(tok_path)
    else:
        print(f"Sampling {tokenizer_sample_docs:,} docs to train BPE tokenizer (vocab={vocab_size})...")
        sample_texts: List[str] = []
        for i, text in enumerate(doc_stream_factory()):
            if i >= tokenizer_sample_docs:
                break
            sample_texts.append(text)
        tok = BPETokenizer.train_from_iterator(
            sample_texts,
            vocab_size=vocab_size,
            extra_special_tokens=extra_special_tokens,
            save_path=tok_path,
        )

    train_path = out_dir / "train.bin"
    val_path = out_dir / "val.bin"
    val_target = max(100_000, int(max_tokens * val_ratio))

    rng = random.Random(seed)
    total_written = 0
    val_written = 0
    train_written = 0
    fim_applied = 0
    docs_seen = 0
    buffer: List[str] = []
    total_chars = 0

    with open(train_path, "wb") as f_train, open(val_path, "wb") as f_val:
        pbar = tqdm(total=max_tokens, unit="tok", desc=f"Encoding {dataset_label}")
        for text in doc_stream_factory():
            if total_written >= max_tokens:
                break
            docs_seen += 1
            if fim_rate > 0.0 and rng.random() < fim_rate:
                transformed = apply_fim_transform(text, rng)
                if transformed != text:
                    fim_applied += 1
                    text = transformed
            buffer.append(text)
            total_chars += len(text)
            if len(buffer) >= batch_size:
                encoded = tok.encode_batch(buffer, add_eos=True)
                buffer.clear()
                flat = np.fromiter(
                    (tid for seq in encoded for tid in seq), dtype=np.uint16
                )
                if val_written < val_target:
                    f_val.write(flat.tobytes())
                    val_written += len(flat)
                else:
                    f_train.write(flat.tobytes())
                    train_written += len(flat)
                total_written += len(flat)
                pbar.update(len(flat))

        if buffer and total_written < max_tokens:
            encoded = tok.encode_batch(buffer, add_eos=True)
            flat = np.fromiter((tid for seq in encoded for tid in seq), dtype=np.uint16)
            f_train.write(flat.tobytes())
            train_written += len(flat)
            total_written += len(flat)
            pbar.update(len(flat))
        pbar.close()

    print(f"\nDone! Saved to {out_dir}")
    print(f"  vocab_size : {tok.vocab_size:,}")
    print(f"  docs_seen  : {docs_seen:,}" + (f" (FIM applied: {fim_applied:,})" if fim_rate > 0 else ""))
    print(f"  train.bin  : {train_written:,} tokens")
    print(f"  val.bin    : {val_written:,} tokens")
    if total_written:
        print(f"  compression: {total_chars / total_written:.2f} chars/token")


def write_split_bin(
    tok: BPETokenizer,
    texts: List[str],
    out_path: Path,
    batch_size: int = 1024,
) -> tuple[int, int]:
    total_tokens = 0
    total_chars = 0
    with open(out_path, "wb") as f:
        for i in tqdm(range(0, len(texts), batch_size), desc=f"Writing {out_path.name}"):
            chunk = texts[i : i + batch_size]
            total_chars += sum(len(t) for t in chunk)
            encoded = tok.encode_batch(chunk, add_eos=True)
            flat = np.fromiter((tid for seq in encoded for tid in seq), dtype=np.uint16)
            f.write(flat.tobytes())
            total_tokens += len(flat)
    return total_tokens, total_chars


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare tokenized .bin dataset files.")
    parser.add_argument(
        "--dataset",
        choices=["tinystories", "fineweb-edu", "tiny-codes"],
        default="tinystories",
        help="Dataset to prepare.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/tinystories_8k"),
        help="Output directory for tokenizer.json, train.bin, and val.bin.",
    )
    parser.add_argument("--vocab-size", type=int, default=8192, help="BPE vocabulary size.")
    parser.add_argument(
        "--max-stories",
        type=int,
        default=None,
        help="Cap number of training stories (TinyStories only).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=200_000_000,
        help="Target total tokens when streaming FineWeb-Edu or tiny-codes.",
    )
    parser.add_argument(
        "--language",
        type=str,
        default="Python",
        help="Programming language filter for tiny-codes (e.g. Python, JavaScript, or 'all').",
    )
    parser.add_argument(
        "--fim-rate",
        type=float,
        default=0.5,
        help="Fraction of tiny-codes documents converted to Fill-in-the-Middle format (0.0 to disable).",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.01,
        help="Fraction of streamed tokens reserved for validation.",
    )
    parser.add_argument(
        "--tokenizer-sample-docs",
        type=int,
        default=25_000,
        help="Number of streamed docs used to train the BPE tokenizer.",
    )
    parser.add_argument(
        "--reuse-tokenizer",
        type=Path,
        default=None,
        help="Path to an existing tokenizer.json to reuse instead of retraining.",
    )
    args = parser.parse_args()

    if args.vocab_size > 65535:
        raise ValueError("vocab_size must be <= 65535 for uint16 binary storage.")

    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.dataset == "fineweb-edu":
        def fineweb_factory():
            ds = load_dataset(
                "HuggingFaceFW/fineweb-edu",
                name="sample-10BT",
                split="train",
                streaming=True,
            )
            for row in ds:
                text = row.get("text", "")
                if text:
                    yield text

        stream_docs_to_bins(
            doc_stream_factory=fineweb_factory,
            dataset_label="FineWeb-Edu (sample-10BT)",
            out_dir=args.out_dir,
            vocab_size=args.vocab_size,
            max_tokens=args.max_tokens,
            val_ratio=args.val_ratio,
            tokenizer_sample_docs=args.tokenizer_sample_docs,
            reuse_tokenizer=args.reuse_tokenizer,
        )
        return

    if args.dataset == "tiny-codes":
        stream_docs_to_bins(
            doc_stream_factory=lambda: iter_tiny_codes(args.language),
            dataset_label=f"tiny-codes ({args.language})",
            out_dir=args.out_dir,
            vocab_size=args.vocab_size,
            max_tokens=args.max_tokens,
            val_ratio=args.val_ratio,
            tokenizer_sample_docs=args.tokenizer_sample_docs,
            extra_special_tokens=CODE_SPECIAL_TOKENS,
            fim_rate=args.fim_rate,
            reuse_tokenizer=args.reuse_tokenizer,
        )
        return

    train_texts, val_texts = collect_tinystories(args.max_stories)
    print(f"Loaded {len(train_texts):,} train stories and {len(val_texts):,} val stories.")

    tok_path = args.out_dir / "tokenizer.json"
    if args.reuse_tokenizer is not None:
        print(f"Loading existing tokenizer from {args.reuse_tokenizer}")
        tok = BPETokenizer.load(args.reuse_tokenizer)
        tok.save(tok_path)
    else:
        print(f"Training Byte-Level BPE tokenizer (vocab_size={args.vocab_size})...")
        sample = train_texts[:50_000]
        tok = BPETokenizer.train_from_iterator(
            sample,
            vocab_size=args.vocab_size,
            save_path=tok_path,
        )

    train_toks, train_chars = write_split_bin(tok, train_texts, args.out_dir / "train.bin")
    val_toks, _ = write_split_bin(tok, val_texts, args.out_dir / "val.bin")

    print(f"\nDone! Saved to {args.out_dir}")
    print(f"  vocab_size : {tok.vocab_size:,}")
    print(f"  train.bin  : {train_toks:,} tokens")
    print(f"  val.bin    : {val_toks:,} tokens")
    if train_toks:
        print(f"  compression: {train_chars / train_toks:.2f} chars/token")

    sample_str = "Once upon a time, a curious robot built a tiny star."
    ids = tok.encode(sample_str)
    print(f"  round-trip : {sample_str!r} -> {len(ids)} tokens -> {tok.decode(ids)!r}")


if __name__ == "__main__":
    main()

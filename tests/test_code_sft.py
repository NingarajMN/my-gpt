"""Unit tests for Fill-in-the-Middle (FIM) formatting and SFT assistant-only loss masking."""

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from prepare_data import apply_fim_transform
from my_gpt.sft import encode_sft_example
from my_gpt.tokenizer import BPETokenizer, CODE_SPECIAL_TOKENS


def test_fim_transform_preserves_code_segments() -> None:
    code = "def add(a, b):\n    total = a + b\n    print(total)\n    return total\n"
    out = apply_fim_transform(code, random.Random(7))
    assert "<|fim_prefix|>" in out
    assert "<|fim_suffix|>" in out
    assert "<|fim_middle|>" in out

    # Reassembling prefix + middle + suffix must reconstruct the original code
    prefix, rest = out.split("<|fim_prefix|>", 1)[1].split("<|fim_suffix|>", 1)
    suffix, middle = rest.split("<|fim_middle|>", 1)
    assert prefix + middle + suffix == code


def test_sft_masks_user_prompt_with_minus_100() -> None:
    corpus = [
        "def reverse_str(s):\n    return s[::-1]\n",
        "Write a Python function to reverse a string.\n",
    ] * 10
    tok = BPETokenizer.train_from_iterator(
        corpus,
        vocab_size=320,
        extra_special_tokens=CODE_SPECIAL_TOKENS,
    )
    assert tok.token_to_id("<|user|>") is not None
    assert tok.token_to_id("<|assistant|>") is not None
    assert tok.token_to_id("<|fim_middle|>") is not None

    x, y = encode_sft_example(
        tok,
        instruction="Write a Python function to reverse a string.",
        response="def reverse_str(s):\n    return s[::-1]",
        ctx_len=128,
    )
    assert len(x) == len(y)
    # Prompt portion is masked to -100, assistant response has valid token IDs ending in eos
    assert y[0] == -100
    assert any(t != -100 for t in y)
    assert y[-1] == tok.eos_id

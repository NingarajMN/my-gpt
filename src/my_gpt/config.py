"""Model configuration dataclass and curated scaling presets."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict


@dataclass
class GPTConfig:
    """Configuration for a modern decoder-only Transformer (Llama/GPT-style)."""

    vocab_size: int = 8192
    ctx_len: int = 512
    n_layer: int = 10
    n_head: int = 8
    n_kv_head: int = 4
    d_model: int = 512
    d_ff: int = 1408
    dropout: float = 0.0
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    tie_weights: bool = True

    def __post_init__(self) -> None:
        if self.d_model % self.n_head != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_head ({self.n_head})"
            )
        if self.n_head % self.n_kv_head != 0:
            raise ValueError(
                f"n_head ({self.n_head}) must be divisible by n_kv_head ({self.n_kv_head})"
            )
        if self.head_dim % 2 != 0:
            raise ValueError(
                f"head_dim ({self.head_dim}) must be even for RoPE"
            )
        if self.vocab_size > 65535:
            raise ValueError(
                f"vocab_size ({self.vocab_size}) exceeds uint16 memmap limit (65535)"
            )

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_head

    @property
    def n_rep(self) -> int:
        """Number of query heads per key/value head (for GQA)."""
        return self.n_head // self.n_kv_head

    def estimate_params(self) -> int:
        """Exact parameter count matching MyGPT without instantiating tensors."""
        tok_emb = self.vocab_size * self.d_model
        lm_head = 0 if self.tie_weights else self.vocab_size * self.d_model

        kv_dim = self.n_kv_head * self.head_dim
        attn = (
            self.d_model * self.d_model  # wq
            + self.d_model * kv_dim  # wk
            + self.d_model * kv_dim  # wv
            + self.d_model * self.d_model  # wo
        )
        # SwiGLU uses 3 bias-free projections: w_gate, w_up, w_down
        mlp = 3 * self.d_model * self.d_ff
        norms_per_block = 2 * self.d_model
        per_block = attn + mlp + norms_per_block

        final_norm = self.d_model
        return tok_emb + self.n_layer * per_block + final_norm + lm_head

    def to_dict(self) -> dict:
        return asdict(self)


PRESETS: Dict[str, GPTConfig] = {
    # ~1.05M params: instant local CPU unit tests & smoke tests
    "tiny_cpu": GPTConfig(
        vocab_size=2048,
        ctx_len=128,
        n_layer=4,
        n_head=4,
        n_kv_head=2,
        d_model=128,
        d_ff=384,
        dropout=0.0,
    ),
    # ~33.7M params: Stage 1 warm-up on TinyStories (Colab T4 / L4)
    "small_30m": GPTConfig(
        vocab_size=8192,
        ctx_len=512,
        n_layer=10,
        n_head=8,
        n_kv_head=4,
        d_model=512,
        d_ff=1408,
        dropout=0.0,
    ),
    # ~88.1M params: sweet spot for learning on Colab Pro L4 / A100
    "medium_88m": GPTConfig(
        vocab_size=16384,
        ctx_len=1024,
        n_layer=12,
        n_head=12,
        n_kv_head=4,
        d_model=768,
        d_ff=2048,
        dropout=0.0,
    ),
    # ~125.9M params: GPT-2 Small scale with modern Llama architecture (Colab A100)
    "large_126m": GPTConfig(
        vocab_size=32768,
        ctx_len=1024,
        n_layer=16,
        n_head=12,
        n_kv_head=4,
        d_model=768,
        d_ff=2048,
        dropout=0.0,
    ),
}


def get_preset(name: str) -> GPTConfig:
    """Return a fresh copy of a named GPTConfig preset."""
    if name not in PRESETS:
        available = ", ".join(sorted(PRESETS))
        raise KeyError(f"Unknown preset '{name}'. Available: {available}")
    return GPTConfig(**PRESETS[name].to_dict())

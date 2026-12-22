"""Modern decoder-only GPT model implemented from scratch in PyTorch.

Architecture highlights:
- Pre-norm RMSNorm (simpler & faster than LayerNorm)
- Rotary Positional Embeddings (RoPE) on Query/Key heads
- Grouped-Query Attention (GQA) with PyTorch SDPA (auto FlashAttention on GPU)
- SwiGLU feed-forward network (bias-free)
- Weight-tied token embedding and language-modeling head
- Optional KV-cache for fast autoregressive generation
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import GPTConfig

KVCache = Tuple[torch.Tensor, torch.Tensor]


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (Zhang & Sennrich, 2019)."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute variance in float32 for numerical stability under fp16/bf16
        normed = x.float() * torch.rsqrt(
            x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps
        )
        return (normed.type_as(x)) * self.weight


def precompute_rope_cache(
    seq_len: int,
    head_dim: int,
    theta: float = 10000.0,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Precompute cosine and sine tables for Rotary Positional Embeddings (RoPE)."""
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
    )
    positions = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)  # (seq_len, head_dim // 2)
    # Repeat each frequency for the paired even/odd dimensions: (seq_len, head_dim)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Split last dimension in two halves and rotate: [-x2, x1]."""
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply RoPE rotation to q and k tensors of shape (B, n_head, T, head_dim)."""
    # cos/sin have shape (T, head_dim) -> broadcast to (1, 1, T, head_dim)
    cos = cos.unsqueeze(0).unsqueeze(0).type_as(q)
    sin = sin.unsqueeze(0).unsqueeze(0).type_as(q)
    q_rot = (q * cos) + (_rotate_half(q) * sin)
    k_rot = (k * cos) + (_rotate_half(k) * sin)
    return q_rot, k_rot


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Expand K/V heads from (B, n_kv_head, T, D) to (B, n_kv_head * n_rep, T, D)."""
    if n_rep == 1:
        return x
    bsz, n_kv_head, seq_len, head_dim = x.shape
    return (
        x[:, :, None, :, :]
        .expand(bsz, n_kv_head, n_rep, seq_len, head_dim)
        .reshape(bsz, n_kv_head * n_rep, seq_len, head_dim)
    )


class CausalSelfAttention(nn.Module):
    """Multi-head Causal Self-Attention with GQA, RoPE, and optional KV-cache."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.n_rep = config.n_rep
        self.head_dim = config.head_dim
        self.dropout = config.dropout

        self.wq = nn.Linear(config.d_model, config.n_head * self.head_dim, bias=False)
        self.wk = nn.Linear(config.d_model, config.n_kv_head * self.head_dim, bias=False)
        self.wv = nn.Linear(config.d_model, config.n_kv_head * self.head_dim, bias=False)
        self.wo = nn.Linear(config.n_head * self.head_dim, config.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: Optional[KVCache] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[KVCache]]:
        bsz, seq_len, _ = x.shape

        q = self.wq(x).view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(bsz, seq_len, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(bsz, seq_len, self.n_kv_head, self.head_dim).transpose(1, 2)

        q, k = apply_rope(q, k, cos, sin)

        if past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat((past_k, k), dim=2)
            v = torch.cat((past_v, v), dim=2)

        next_cache = (k, v) if use_cache else None

        # Repeat K/V heads for Grouped-Query Attention
        k_exp = repeat_kv(k, self.n_rep)
        v_exp = repeat_kv(v, self.n_rep)

        # When decoding 1 token with a KV cache, all cached keys are in the past,
        # so causal masking is already satisfied (is_causal=False).
        is_causal = past_kv is None or seq_len > 1
        attn_out = F.scaled_dot_product_attention(
            q,
            k_exp,
            v_exp,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=is_causal,
        )

        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_head * self.head_dim)
        return self.wo(attn_out), next_cache


class SwiGLU(nn.Module):
    """SwiGLU gated feed-forward network (Shazeer, 2020)."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.w_gate = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.w_up = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.w_down = nn.Linear(config.d_ff, config.d_model, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class TransformerBlock(nn.Module):
    """Single pre-norm Transformer decoder block."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.attn = CausalSelfAttention(config)
        self.mlp_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.mlp = SwiGLU(config)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: Optional[KVCache] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[KVCache]]:
        attn_out, next_cache = self.attn(
            self.attn_norm(x), cos, sin, past_kv=past_kv, use_cache=use_cache
        )
        x = x + attn_out
        x = x + self.mlp(self.mlp_norm(x))
        return x, next_cache


class MyGPT(nn.Module):
    """Modern decoder-only GPT language model."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config

        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layer)])
        self.final_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        if config.tie_weights:
            self.lm_head.weight = self.tok_emb.weight

        # Register RoPE tables as non-persistent buffers (rebuilt cheaply if needed)
        cos, sin = precompute_rope_cache(
            config.ctx_len, config.head_dim, theta=config.rope_theta
        )
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        # Initialize weights following GPT-2 / Llama conventions
        self.apply(self._init_weights)
        # Scaled init on residual output projections to keep variance stable with depth
        residual_std = 0.02 / math.sqrt(2 * config.n_layer)
        for name, param in self.named_parameters():
            if name.endswith("wo.weight") or name.endswith("w_down.weight"):
                nn.init.normal_(param, mean=0.0, std=residual_std)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_params(self) -> int:
        """Return exact number of trainable parameters (unique tensors)."""
        return sum(p.numel() for p in self.parameters())

    def estimate_mfu(self, tokens_per_sec: float, gpu_peak_flops: float) -> float:
        """Estimate Model FLOPs Utilization (MFU) using the 6 * N * tokens approximation."""
        flops_per_token = 6.0 * self.num_params()
        achieved_flops = flops_per_token * tokens_per_sec
        return achieved_flops / gpu_peak_flops

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        past_kvs: Optional[List[KVCache]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[List[KVCache]]]:
        """Forward pass.

        Args:
            idx: Token indices of shape (B, T).
            targets: Optional target token indices of shape (B, T).
            past_kvs: Optional list of per-layer (K, V) caches for decoding.
            use_cache: If True, return updated KV caches.

        Returns:
            (logits, loss, next_kvs)
        """
        _, seq_len = idx.shape
        start_pos = past_kvs[0][0].shape[2] if past_kvs is not None else 0
        end_pos = start_pos + seq_len
        if end_pos > self.config.ctx_len:
            raise ValueError(
                f"Sequence position {end_pos} exceeds ctx_len ({self.config.ctx_len})"
            )

        cos = self.rope_cos[start_pos:end_pos]
        sin = self.rope_sin[start_pos:end_pos]

        x = self.drop(self.tok_emb(idx))
        next_kvs: Optional[List[KVCache]] = [] if use_cache else None

        for i, block in enumerate(self.blocks):
            layer_past = past_kvs[i] if past_kvs is not None else None
            x, layer_cache = block(x, cos, sin, past_kv=layer_past, use_cache=use_cache)
            if use_cache and next_kvs is not None and layer_cache is not None:
                next_kvs.append(layer_cache)

        x = self.final_norm(x)

        if targets is not None:
            logits = self.lm_head(x)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-100,
            )
        else:
            # During inference without targets, projecting only the last token saves compute
            logits = self.lm_head(x)
            loss = None

        return logits, loss, next_kvs

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.8,
        top_k: Optional[int] = 50,
        top_p: Optional[float] = 0.95,
        eos_id: Optional[int] = None,
        use_kv_cache: bool = True,
    ) -> torch.Tensor:
        """Autoregressively sample new tokens from a prompt tensor (B, T)."""
        was_training = self.training
        self.eval()

        try:
            past_kvs: Optional[List[KVCache]] = None
            out = idx

            for _ in range(max_new_tokens):
                # Crop context window if sequence hits ctx_len
                if out.shape[1] >= self.config.ctx_len:
                    past_kvs = None
                    model_in = out[:, -(self.config.ctx_len - 1) :]
                elif use_kv_cache and past_kvs is not None:
                    model_in = out[:, -1:]
                else:
                    model_in = out

                logits, _, past_kvs = self(
                    model_in,
                    past_kvs=past_kvs if use_kv_cache else None,
                    use_cache=use_kv_cache,
                )
                logits = logits[:, -1, :]

                if temperature <= 0.0:
                    next_tok = torch.argmax(logits, dim=-1, keepdim=True)
                else:
                    logits = logits / temperature

                    if top_k is not None and top_k > 0:
                        k = min(top_k, logits.size(-1))
                        thresh = torch.topk(logits, k).values[:, -1, None]
                        logits = logits.masked_fill(logits < thresh, float("-inf"))

                    if top_p is not None and 0.0 < top_p < 1.0:
                        sorted_logits, sorted_idx = torch.sort(logits, descending=True)
                        cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                        # Remove tokens with cumulative probability above top_p
                        sorted_mask = cum_probs > top_p
                        # Keep at least the first token above threshold
                        sorted_mask[:, 1:] = sorted_mask[:, :-1].clone()
                        sorted_mask[:, 0] = False
                        mask = torch.zeros_like(logits, dtype=torch.bool).scatter(
                            1, sorted_idx, sorted_mask
                        )
                        logits = logits.masked_fill(mask, float("-inf"))

                    probs = F.softmax(logits, dim=-1)
                    next_tok = torch.multinomial(probs, num_samples=1)

                out = torch.cat((out, next_tok), dim=1)

                if eos_id is not None and (next_tok == eos_id).all():
                    break

            return out
        finally:
            if was_training:
                self.train()

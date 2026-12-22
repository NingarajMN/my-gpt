"""Unit tests for MyGPT architecture, RoPE, causal masking, KV-cache, and training sanity."""

import torch

from my_gpt.config import GPTConfig, PRESETS, get_preset
from my_gpt.model import MyGPT, apply_rope, precompute_rope_cache


def _micro_config() -> GPTConfig:
    return GPTConfig(
        vocab_size=128,
        ctx_len=32,
        n_layer=2,
        n_head=4,
        n_kv_head=2,
        d_model=64,
        d_ff=128,
        dropout=0.0,
    )


def test_preset_param_estimates_match_actual() -> None:
    # Verify exact formula for tiny_cpu (fast on CPU) and sanity check all presets
    cfg = get_preset("tiny_cpu")
    model = MyGPT(cfg)
    assert model.num_params() == cfg.estimate_params()
    assert PRESETS["small_30m"].estimate_params() == 33_696_256
    assert PRESETS["medium_88m"].estimate_params() == 88_099_584
    assert PRESETS["large_126m"].estimate_params() == 125_854_464


def test_forward_shapes_and_finite_loss() -> None:
    cfg = _micro_config()
    model = MyGPT(cfg)
    idx = torch.randint(0, cfg.vocab_size, (2, 16))
    targets = torch.randint(0, cfg.vocab_size, (2, 16))

    logits, loss, kvs = model(idx, targets=targets)
    assert logits.shape == (2, 16, cfg.vocab_size)
    assert loss is not None and torch.isfinite(loss)
    assert kvs is None


def test_weight_tying() -> None:
    cfg = _micro_config()
    model = MyGPT(cfg)
    assert model.tok_emb.weight is model.lm_head.weight


def test_causal_masking_invariance() -> None:
    """Changing a future token must never change logits for earlier positions."""
    cfg = _micro_config()
    model = MyGPT(cfg)
    model.eval()

    x1 = torch.randint(0, cfg.vocab_size, (1, 12))
    x2 = x1.clone()
    x2[0, 6:] = (x2[0, 6:] + 7) % cfg.vocab_size

    with torch.no_grad():
        logits1, _, _ = model(x1)
        logits2, _, _ = model(x2)

    assert torch.allclose(logits1[:, :6, :], logits2[:, :6, :], atol=1e-5)
    assert not torch.allclose(logits1[:, 6:, :], logits2[:, 6:, :])


def test_rope_preserves_norm() -> None:
    cos, sin = precompute_rope_cache(seq_len=16, head_dim=16)
    q = torch.randn(2, 4, 16, 16)
    k = torch.randn(2, 4, 16, 16)
    q_rot, k_rot = apply_rope(q, k, cos, sin)
    assert torch.allclose(q.norm(dim=-1), q_rot.norm(dim=-1), atol=1e-5)
    assert torch.allclose(k.norm(dim=-1), k_rot.norm(dim=-1), atol=1e-5)


def test_kv_cache_matches_full_forward() -> None:
    cfg = _micro_config()
    model = MyGPT(cfg)
    model.eval()

    prompt = torch.randint(0, cfg.vocab_size, (1, 10))
    with torch.no_grad():
        full_logits, _, _ = model(prompt)

        # Prefill first 9 tokens, then decode token 10 with KV-cache
        _, _, kvs = model(prompt[:, :9], use_cache=True)
        cached_logits, _, _ = model(prompt[:, 9:], past_kvs=kvs, use_cache=True)

    assert torch.allclose(full_logits[:, -1:, :], cached_logits, atol=1e-4)


def test_overfit_one_batch() -> None:
    torch.manual_seed(0)
    cfg = _micro_config()
    model = MyGPT(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)

    x = torch.randint(0, cfg.vocab_size, (4, 16))
    y = torch.roll(x, shifts=-1, dims=1)

    losses = []
    for _ in range(35):
        opt.zero_grad()
        _, loss, _ = model(x, targets=y)
        loss.backward()
        opt.step()
        losses.append(loss.item())

    assert losses[-1] < losses[0] * 0.25


def test_generate_length_and_determinism() -> None:
    cfg = _micro_config()
    model = MyGPT(cfg)
    prompt = torch.randint(0, cfg.vocab_size, (1, 5))

    torch.manual_seed(123)
    out_cached = model.generate(prompt, max_new_tokens=8, temperature=0.0, use_kv_cache=True)
    torch.manual_seed(123)
    out_uncached = model.generate(prompt, max_new_tokens=8, temperature=0.0, use_kv_cache=False)

    assert out_cached.shape == (1, 13)
    assert torch.equal(out_cached, out_uncached)

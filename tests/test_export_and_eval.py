"""Unit tests for lightweight fp16 weight export and the 20-task Python code benchmark."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import torch

from eval_code import check_syntax, evaluate_reference_suite, extract_python_code, run_unit_tests
from export_weights import export_checkpoint
from my_gpt.config import GPTConfig
from my_gpt.model import MyGPT


def test_reference_code_benchmark_passes_100_percent() -> None:
    res = evaluate_reference_suite()
    assert res["total"] == 20
    assert res["syntax_valid_pct"] == 100.0
    assert res["pass_at_1_pct"] == 100.0


def test_eval_code_catches_syntax_and_timeout() -> None:
    assert check_syntax("def f(x):\n    return x + 1\n") is True
    assert check_syntax("def f(x)\n    return x\n") is False
    ok, err = run_unit_tests("while True:\n    pass\n", "", timeout_sec=0.3)
    assert ok is False
    assert err == "timeout"

    extracted = extract_python_code("```python\ndef foo(x):\n    return x * 2\n```\nDone!")
    assert "def foo(x):" in extracted
    assert "Done!" not in extracted


def test_export_weights_strips_optimizer_and_matches_logits(tmp_path: Path) -> None:
    cfg = GPTConfig(vocab_size=128, ctx_len=32, n_layer=2, n_head=4, n_kv_head=2, d_model=64, d_ff=128)
    model = MyGPT(cfg)
    model.eval()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    in_ckpt = tmp_path / "best.pt"
    out_ckpt = tmp_path / "model_fp16.pt"
    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "config": cfg.to_dict()}, in_ckpt)

    before_sz, after_sz = export_checkpoint(in_ckpt, out_ckpt, dtype="float16")
    assert after_sz < before_sz

    loaded = torch.load(out_ckpt, map_location="cpu", weights_only=False)
    assert "optimizer" not in loaded
    assert loaded["weights_only_export"] is True

    reloaded = MyGPT(GPTConfig(**loaded["config"]))
    reloaded.load_state_dict({k: v.float() for k, v in loaded["model"].items()})
    reloaded.eval()

    x = torch.randint(0, cfg.vocab_size, (1, 10))
    with torch.no_grad():
        l1, _, _ = model(x)
        l2, _, _ = reloaded(x)
    assert torch.allclose(l1, l2, atol=1e-2)

# `my-gpt` — Modern GPT From Scratch in PyTorch

[![Open Story-GPT In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NingarajMN/my-gpt/blob/main/notebooks/train_colab.ipynb)
[![Open Code-GPT In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NingarajMN/my-gpt/blob/main/notebooks/train_code_colab.ipynb)

A clean, readable, modern decoder-only Transformer built **from scratch** for learning every piece of a modern LLM end-to-end — including **Fill-in-the-Middle (FIM)** code pre-training and **Instruction Fine-Tuning (SFT)**.

## Architecture Highlights
- **Pre-norm `RMSNorm`** (`src/my_gpt/model.py`): Faster and simpler than LayerNorm, normalized in `float32` for stability.
- **Rotary Positional Embeddings (`RoPE`)**: Relative position encoding rotated directly onto Query/Key heads.
- **Grouped-Query Attention (`GQA`)**: Fewer K/V heads than Q heads for smaller KV-cache and faster decoding.
- **PyTorch SDPA**: Automatically dispatches FlashAttention / memory-efficient kernels on GPU.
- **`SwiGLU` MLP**: Bias-free gated feed-forward network used in modern Llama-family models.
- **Weight-tied embeddings**: Shares weights between token embeddings and output `lm_head`.
- **Optional KV-cache**: Compare cached vs non-cached generation speed right from the CLI.

## Model Presets (`src/my_gpt/config.py`)

| Preset | Params | Context | Vocab | Layers | `d_model` | Heads (Q/KV) | Recommended Setup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `tiny_cpu` | **1.05M** | 128 | 2,048 | 4 | 128 | 4 / 2 | Local CPU tests |
| `small_30m` | **33.7M** | 512 | 8,192 | 10 | 512 | 8 / 4 | Colab T4/L4 • TinyStories |
| `medium_88m` | **88.1M** | 1,024 | 16,384 | 12 | 768 | 12 / 4 | Colab L4/A100 • TinyStories / FineWeb-Edu |
| `large_126m` | **125.9M** | 1,024 | 32,768 | 16 | 768 | 12 / 4 | Colab A100 • FineWeb-Edu |

## Local Quickstart (Windows CPU)
Use Python **3.10–3.13** (3.12 recommended) for prebuilt PyTorch wheels:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .

# Run unit tests
pytest -v

# Tiny CPU smoke test (2,000 TinyStories)
python scripts/prepare_data.py --dataset tinystories --max-stories 2000 --vocab-size 2048 --out-dir data/tiny_smoke
python -m my_gpt.train --preset tiny_cpu --data-dir data/tiny_smoke --out-dir runs/smoke --max-steps 200 --eval-interval 50 --device cpu
python -m my_gpt.generate --checkpoint runs/smoke/best.pt --tokenizer data/tiny_smoke/tokenizer.json --prompt "Once upon a time" --max-new-tokens 80
python scripts/plot_run.py --metrics runs/smoke/metrics.jsonl
```

## Full GPU Training (Google Colab Pro)
Open `notebooks/train_colab.ipynb` in Google Colab, select an **L4** or **A100** GPU, mount Google Drive for persistent checkpoints, and run Stage 1 (`small_30m` on TinyStories) before scaling up to Stage 2 (`medium_88m` / `large_126m` on streaming FineWeb-Edu).

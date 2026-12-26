# `my-gpt` — Modern GPT From Scratch in PyTorch

[![Try Live Playground](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NingarajMN/my-gpt/blob/main/notebooks/try_my_gpt.ipynb)
[![Train Story-GPT](https://img.shields.io/badge/Colab-Train%20Story--GPT-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/NingarajMN/my-gpt/blob/main/notebooks/train_colab.ipynb)
[![Train Code-GPT](https://img.shields.io/badge/Colab-Train%2088M%20Code--GPT-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/NingarajMN/my-gpt/blob/main/notebooks/train_code_colab.ipynb)
[![QLoRA pytest Bug-Fix](https://img.shields.io/badge/Colab-QLoRA%20pytest%20Bug--Fix-00B4AB?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/NingarajMN/my-gpt/blob/main/notebooks/finetune_pytest_qlora.ipynb)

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
Open `notebooks/train_colab.ipynb` in Google Colab, select a **T4 / L4 / A100** GPU, mount Google Drive for persistent checkpoints, and run Stage 1 (`small_30m` on TinyStories) before scaling up to Stage 2 (`medium_88m` / `large_126m` on streaming FineWeb-Edu) or **Python Code-GPT** (`notebooks/train_code_colab.ipynb`).

---

## Training Results — `small_30m` on TinyStories (From Scratch)

Pre-trained **33.7M parameters** from random initialization for **4,000 steps** (**131.1M tokens**, `ctx_len=512`, custom `8,192` Byte-Level BPE tokenizer) on a single **Google Colab Tesla T4 GPU** in **~42 minutes**.

![Small 30M Training Curves](assets/small_30m_training_curves.png)

### Final Metrics
- **Best Validation Loss:** `1.5013` (perplexity **4.49**, down from `9.0628` / perplexity **8,630** at step 0)
- **Final Train Loss:** `1.4930` (virtually zero overfitting)
- **Weights & Tokenizer Download:** Available under the [`v0.1-tinystories-30m`](https://github.com/NingarajMN/my-gpt/releases/tag/v0.1-tinystories-30m) GitHub Release (`best.pt`, `tokenizer.json`, `metrics.jsonl`).

### Engineering Highlight: 5.9× Speedup & 50% Less VRAM on Tesla T4
During training, PyTorch's `torch.cuda.is_bf16_supported()` returned `True` on Tesla T4 (`sm_75`), triggering slow software-emulated `bfloat16` and causing `torch.compile` to skip kernel fusion. Checking `torch.cuda.get_device_capability()[0] >= 8` switched T4 to native Tensor Core **`float16` + `GradScaler`** with full `torch.compile` fusion:

| Metric | Before (`bfloat16` emulated) | After (`float16` Tensor Cores) | Improvement |
| :--- | :---: | :---: | :---: |
| **Throughput** | `~8,900 tok/s` | **`~51,500 tok/s`** | **5.9× faster** |
| **MFU** | `2.8%` | **`16.3%`** | **5.8× higher** |
| **Peak GPU VRAM** | `9.5 / 15.0 GB` | **`4.7 / 15.0 GB`** | **50% less VRAM** |
| **Step 400 `val_loss`** | `2.3273` | **`2.3273`** | Identical accuracy |

### Sample Generated Stories (`best.pt`, `temp=0.8`, `top_k=40`)

> **Prompt:** `Once upon a time, a curious little robot`
>
> Once upon a time, a curious little robot named Pete was walking through the forest when he saw a big hill. He wanted to climb to the top of the hill, but he was scared.
>
> Then he heard a voice from the top of the hill. It said, "Don't be scared, little robot. You can do it!"
>
> Pete was so excited to try, he climbed up the hill. When he got to the top, he saw a beautiful view of the top. He felt so happy!
>
> He climbed down the hill and ran home, feeling proud of himself. From then on, Pete knew that he could do anything if he just tried.

> **Prompt:** `Mina had a tiny dragon that was afraid of flying.`
>
> Mina had a tiny dragon that was afraid of flying. The dragon could not reach its wings. It wanted to fly, but it could not. Mina saw the dragon and said, "Don't be afraid, dragon. I will help you." ... The dragon flew up and soon it was soaring in the sky. The dragon was so happy. Mina said, "Thank you, dragon. You are a good friend."

---

## Host Free 24/7 Web Demo on Streamlit Community Cloud
`streamlit_app.py` hosts both **Story-GPT (33.7M)** and **Python Code-GPT (88.1M)** and auto-downloads weights from your GitHub Releases:
1. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
2. Click **New app**, pick `NingarajMN/my-gpt`, branch `main`, main file `streamlit_app.py` → **Deploy!**
3. *(Tip: use `scripts/export_weights.py` to upload compact `model_fp16.pt` weights so both models fit comfortably inside Streamlit's free 1 GB RAM tier.)*

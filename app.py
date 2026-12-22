"""Interactive Gradio web app for MyGPT (ready for free Hugging Face CPU Spaces).

Automatically downloads `best.pt` and `tokenizer.json` from the GitHub Release
`v0.1-tinystories-30m` on first startup and caches them locally.
"""

from __future__ import annotations

import sys
import time
import urllib.request
from pathlib import Path

import gradio as gr
import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from my_gpt.config import GPTConfig
from my_gpt.model import MyGPT
from my_gpt.tokenizer import BPETokenizer

RELEASE_BASE = "https://github.com/NingarajMN/my-gpt/releases/download/v0.1-tinystories-30m"
CACHE_DIR = ROOT / "checkpoints" / "small_30m"
CKPT_PATH = CACHE_DIR / "best.pt"
TOK_PATH = CACHE_DIR / "tokenizer.json"


def ensure_artifacts() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for filename, dest in (("tokenizer.json", TOK_PATH), ("best.pt", CKPT_PATH)):
        if not dest.exists():
            url = f"{RELEASE_BASE}/{filename}"
            print(f"Downloading {url} -> {dest} ...")
            urllib.request.urlretrieve(url, dest)


ensure_artifacts()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TOKENIZER = BPETokenizer.load(TOK_PATH)
CKPT = torch.load(CKPT_PATH, map_location=DEVICE, weights_only=False)
CONFIG = GPTConfig(**CKPT["config"])
MODEL = MyGPT(CONFIG).to(DEVICE)
MODEL.load_state_dict(CKPT["model"])
MODEL.eval()


def generate_story(
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    use_kv_cache: bool,
) -> tuple[str, str]:
    prompt = (prompt or "").strip()
    if not prompt:
        return "Please enter a story beginning!", ""

    prompt_ids = TOKENIZER.encode(prompt)
    if not prompt_ids:
        return "Could not tokenize prompt.", ""

    idx = torch.tensor([prompt_ids], dtype=torch.long, device=DEVICE)
    t0 = time.perf_counter()
    with torch.no_grad():
        out_ids = MODEL.generate(
            idx,
            max_new_tokens=int(max_new_tokens),
            temperature=float(temperature),
            top_k=int(top_k) if top_k > 0 else None,
            top_p=0.95,
            eos_id=TOKENIZER.eos_id,
            use_kv_cache=bool(use_kv_cache),
        )[0].tolist()
    elapsed = max(1e-6, time.perf_counter() - t0)
    new_tokens = len(out_ids) - len(prompt_ids)
    text = TOKENIZER.decode(out_ids)
    stats = (
        f"Generated **{new_tokens} tokens** in **{elapsed:.2f}s** "
        f"(**{new_tokens / elapsed:.1f} tok/s** | `kv_cache={use_kv_cache}` | `device={DEVICE.type}`)"
    )
    return text, stats


DESCRIPTION = """
### Modern 33.7M GPT Built & Trained From Scratch in PyTorch
**Architecture:** `RMSNorm` + `RoPE` + `Grouped-Query Attention (GQA)` + `SwiGLU` + `Weight Tying` + `KV-Cache`  
**Training:** 4,000 steps (131.1M tokens) on TinyStories • Best validation loss: **`1.5013`** (perplexity **`4.49`**)  
**Source Code:** [github.com/NingarajMN/my-gpt](https://github.com/NingarajMN/my-gpt)
"""

EXAMPLES = [
    ["Once upon a time, a curious little robot", 160, 0.8, 40, True],
    ["Mina had a tiny dragon that was afraid of flying.", 180, 0.7, 40, True],
    ["One sunny morning, Ben found a glowing key in the garden.", 180, 0.8, 40, True],
    ["Lily and her dog Max wanted to build a spaceship.", 160, 0.6, 40, True],
]

with gr.Blocks(title="MyGPT (33.7M) — From Scratch") as demo:
    gr.Markdown("# MyGPT (33.7M) — Story Generator")
    gr.Markdown(DESCRIPTION)

    with gr.Row():
        with gr.Column(scale=1):
            prompt_in = gr.Textbox(
                label="Story Beginning (Prompt)",
                placeholder="Once upon a time, a curious little robot...",
                lines=3,
            )
            max_tokens_in = gr.Slider(30, 300, value=160, step=10, label="Max New Tokens")
            temp_in = gr.Slider(0.1, 1.3, value=0.8, step=0.05, label="Temperature (creativity)")
            topk_in = gr.Slider(1, 100, value=40, step=1, label="Top-K")
            kv_cache_in = gr.Checkbox(value=True, label="Use KV-Cache (uncheck to see speed difference!)")
            run_btn = gr.Button("Generate Story", variant="primary")

        with gr.Column(scale=1):
            story_out = gr.Textbox(label="Generated Story", lines=12)
            stats_out = gr.Markdown()

    gr.Examples(
        examples=EXAMPLES,
        inputs=[prompt_in, max_tokens_in, temp_in, topk_in, kv_cache_in],
    )

    run_btn.click(
        fn=generate_story,
        inputs=[prompt_in, max_tokens_in, temp_in, topk_in, kv_cache_in],
        outputs=[story_out, stats_out],
    )
    prompt_in.submit(
        fn=generate_story,
        inputs=[prompt_in, max_tokens_in, temp_in, topk_in, kv_cache_in],
        outputs=[story_out, stats_out],
    )

if __name__ == "__main__":
    demo.launch()

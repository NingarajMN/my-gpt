"""Free 24/7 Streamlit Community Cloud web app for MyGPT (Story-GPT & Python Code-GPT).

Deploy for free at https://share.streamlit.io pointing to this file (`streamlit_app.py`).
Automatically downloads model weights & tokenizer from GitHub Releases and caches them.
"""

from __future__ import annotations

import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import streamlit as st
import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from my_gpt.config import GPTConfig
from my_gpt.model import MyGPT
from my_gpt.tokenizer import BPETokenizer

MODELS = {
    "Story-GPT (33.7M • TinyStories)": {
        "release": "https://github.com/NingarajMN/my-gpt/releases/download/v0.1-tinystories-30m",
        "cache_dir": ROOT / "checkpoints" / "small_30m",
        "candidates": ("model_fp16.pt", "best.pt"),
        "modes": ["Story Completion"],
        "default_prompt": "Once upon a time, a curious little robot",
        "description": "33.7M modern GPT pre-trained from scratch on TinyStories (val_loss 1.5013, perplexity 4.49).",
    },
    "Python Code-GPT (88.1M • FIM + SFT)": {
        "release": "https://github.com/NingarajMN/my-gpt/releases/download/v0.2-code-88m",
        "cache_dir": ROOT / "checkpoints" / "code_88m",
        "candidates": ("model_fp16.pt", "best.pt"),
        "modes": ["Python Autocomplete", "Fill-in-the-Middle (FIM)", "Python Q&A Chat (SFT)"],
        "default_prompt": "def is_prime(n):\n    ",
        "description": "88.1M modern GPT pre-trained on Python tiny-codes with 50% FIM + 18k Python SFT.",
    },
}


def download_if_needed(release_url: str, cache_dir: Path, candidates: tuple[str, ...]) -> tuple[Path, Path]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    tok_path = cache_dir / "tokenizer.json"
    if not tok_path.exists():
        urllib.request.urlretrieve(f"{release_url}/tokenizer.json", tok_path)

    for fname in candidates:
        local = cache_dir / fname
        if local.exists():
            return local, tok_path

    last_err: Exception | None = None
    for fname in candidates:
        local = cache_dir / fname
        try:
            urllib.request.urlretrieve(f"{release_url}/{fname}", local)
            return local, tok_path
        except urllib.error.HTTPError as err:
            last_err = err
    raise RuntimeError(
        f"Could not download weights from {release_url}. "
        "Make sure the GitHub Release exists and has model_fp16.pt or best.pt uploaded."
    ) from last_err


@st.cache_resource(show_spinner="Loading MyGPT weights...")
def load_model(model_key: str) -> tuple[MyGPT, BPETokenizer, torch.device]:
    spec = MODELS[model_key]
    ckpt_path, tok_path = download_if_needed(spec["release"], spec["cache_dir"], spec["candidates"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = BPETokenizer.load(tok_path)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = {
        k: (v.float() if device.type == "cpu" and torch.is_floating_point(v) else v)
        for k, v in ckpt["model"].items()
    }
    model = MyGPT(GPTConfig(**ckpt["config"])).to(device)
    model.load_state_dict(state)
    model.eval()
    return model, tokenizer, device


st.set_page_config(page_title="MyGPT — From Scratch", page_icon="🤖", layout="centered")
st.title("MyGPT — Built From Scratch in PyTorch")
st.caption("RMSNorm • RoPE • Grouped-Query Attention (GQA) • SwiGLU • Weight Tying • KV-Cache")

with st.sidebar:
    st.header("Model & Sampling")
    model_choice = st.selectbox("Model", list(MODELS.keys()))
    spec = MODELS[model_choice]
    st.info(spec["description"])

    mode = st.selectbox("Mode", spec["modes"])
    max_tokens = st.slider("Max New Tokens", 30, 300, 150, 10)
    temperature = st.slider("Temperature", 0.1, 1.3, 0.7 if "Story" in model_choice else 0.3, 0.05)
    top_k = st.slider("Top-K", 1, 100, 40, 1)
    use_kv_cache = st.checkbox("Use KV-Cache", value=True)
    st.markdown("[View Source on GitHub](https://github.com/NingarajMN/my-gpt)")

prompt = st.text_area("Prompt", value=spec["default_prompt"], height=120)
fim_suffix = ""
if mode == "Fill-in-the-Middle (FIM)":
    fim_suffix = st.text_area("Code Suffix (after cursor)", value="\nprint(is_prime(17))", height=80)

if st.button("Generate", type="primary"):
    try:
        model, tokenizer, device = load_model(model_choice)
    except Exception as exc:
        st.error(str(exc))
        st.stop()

    if mode == "Fill-in-the-Middle (FIM)":
        formatted = f"<|fim_prefix|>{prompt}<|fim_suffix|>{fim_suffix}<|fim_middle|>"
    elif mode == "Python Q&A Chat (SFT)":
        formatted = f"<|user|>\n{prompt.strip()}\n<|assistant|>\n"
    else:
        formatted = prompt

    prompt_ids = tokenizer.encode(formatted)
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    t0 = time.perf_counter()
    with torch.no_grad():
        out_ids = model.generate(
            idx,
            max_new_tokens=max_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=0.95,
            eos_id=tokenizer.eos_id,
            use_kv_cache=use_kv_cache,
        )[0].tolist()
    elapsed = max(1e-6, time.perf_counter() - t0)
    gen_ids = out_ids[len(prompt_ids) :]
    new_toks = len(gen_ids)

    st.subheader("Output")
    if mode == "Fill-in-the-Middle (FIM)":
        middle = tokenizer.decode(gen_ids)
        st.code(f"{prompt}{middle}{fim_suffix}", language="python")
    elif mode in ("Python Autocomplete", "Python Q&A Chat (SFT)"):
        text = tokenizer.decode(gen_ids if mode == "Python Q&A Chat (SFT)" else out_ids)
        st.code(text, language="python")
    else:
        st.write(tokenizer.decode(out_ids))

    st.caption(
        f"Generated {new_toks} tokens in {elapsed:.2f}s "
        f"({new_toks / elapsed:.1f} tok/s | kv_cache={use_kv_cache} | device={device.type})"
    )

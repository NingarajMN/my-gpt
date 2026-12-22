"""Modern decoder-only GPT language model built from scratch in PyTorch."""

from .config import GPTConfig, PRESETS, get_preset

__all__ = ["GPTConfig", "PRESETS", "get_preset", "MyGPT"]


def __getattr__(name: str):
    if name == "MyGPT":
        from .model import MyGPT

        return MyGPT
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

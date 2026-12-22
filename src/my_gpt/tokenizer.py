"""Custom Byte-Level BPE tokenizer wrapper built on Hugging Face `tokenizers`."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional, Sequence

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SPECIAL_TOKENS = ["<|pad|>", "<|bos|>", "<|eos|>", "<|unk|>"]
CODE_SPECIAL_TOKENS = [
    "<|fim_prefix|>",
    "<|fim_suffix|>",
    "<|fim_middle|>",
    "<|user|>",
    "<|assistant|>",
]


class BPETokenizer:
    """Thin wrapper around a trained Byte-Level BPE `tokenizers.Tokenizer`."""

    def __init__(self, tokenizer: Tokenizer) -> None:
        self._tok = tokenizer
        self.pad_id = self._tok.token_to_id("<|pad|>")
        self.bos_id = self._tok.token_to_id("<|bos|>")
        self.eos_id = self._tok.token_to_id("<|eos|>")
        self.unk_id = self._tok.token_to_id("<|unk|>")

    @property
    def vocab_size(self) -> int:
        return self._tok.get_vocab_size()

    def token_to_id(self, token: str) -> Optional[int]:
        return self._tok.token_to_id(token)

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> List[int]:
        ids = self._tok.encode(text).ids
        if add_bos and self.bos_id is not None:
            ids = [self.bos_id] + ids
        if add_eos and self.eos_id is not None:
            ids = ids + [self.eos_id]
        return ids

    def encode_batch(self, texts: Sequence[str], add_eos: bool = False) -> List[List[int]]:
        encoded = [enc.ids for enc in self._tok.encode_batch(list(texts))]
        if add_eos and self.eos_id is not None:
            encoded = [ids + [self.eos_id] for ids in encoded]
        return encoded

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        return self._tok.decode(list(ids), skip_special_tokens=skip_special_tokens)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._tok.save(str(path))

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        return cls(Tokenizer.from_file(str(path)))

    @classmethod
    def train_from_iterator(
        cls,
        iterator: Iterable[str],
        vocab_size: int = 8192,
        min_frequency: int = 2,
        extra_special_tokens: Optional[Sequence[str]] = None,
        save_path: Optional[str | Path] = None,
    ) -> "BPETokenizer":
        """Train a fresh Byte-Level BPE tokenizer from a text iterator."""
        specials = list(SPECIAL_TOKENS)
        if extra_special_tokens:
            for tok_str in extra_special_tokens:
                if tok_str not in specials:
                    specials.append(tok_str)

        tok = Tokenizer(models.BPE(unk_token="<|unk|>"))
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()

        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=specials,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=True,
        )
        tok.train_from_iterator(iterator, trainer=trainer)

        wrapped = cls(tok)
        if save_path is not None:
            wrapped.save(save_path)
        return wrapped

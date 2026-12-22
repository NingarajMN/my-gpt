"""Unit tests for the custom Byte-Level BPE tokenizer wrapper."""

from pathlib import Path

from my_gpt.tokenizer import BPETokenizer, SPECIAL_TOKENS


def test_tokenizer_train_roundtrip_and_save(tmp_path: Path) -> None:
    corpus = [
        "Once upon a time, there was a brave little robot.",
        "The little robot loved to read books about stars and planets.",
        "One day, the robot built a shiny telescope to see the moon.",
    ] * 10

    save_path = tmp_path / "tokenizer.json"
    tok = BPETokenizer.train_from_iterator(corpus, vocab_size=320, save_path=save_path)
    assert save_path.exists()
    assert tok.vocab_size <= 320
    assert len(SPECIAL_TOKENS) == 4
    assert tok.pad_id is not None
    assert tok.bos_id is not None
    assert tok.eos_id is not None
    assert tok.unk_id is not None

    reloaded = BPETokenizer.load(save_path)
    sample = "Once upon a time, the robot saw the moon."
    ids = reloaded.encode(sample, add_bos=True, add_eos=True)
    assert ids[0] == reloaded.bos_id
    assert ids[-1] == reloaded.eos_id
    assert reloaded.decode(ids, skip_special_tokens=True) == sample

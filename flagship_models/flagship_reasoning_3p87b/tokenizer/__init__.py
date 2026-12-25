"""Unified tokenizer loader supporting both C++ SentencePiece (.model, 65,536 vocab) and JSON fallback."""
from .build_digit_locked_adabpe import DigitLockedAdaBPE


def load_tokenizer(path: str):
    if path.endswith(".model"):
        from .sp_digit_locked import SPDigitLockedTokenizer
        return SPDigitLockedTokenizer(path)
    return DigitLockedAdaBPE.load(path)

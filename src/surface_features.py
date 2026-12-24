"""
Поверхностные (типографские) признаки: считаются регулярками, spaCy не нужен.
Длина текста (n_chars / n_words) в этот набор намеренно НЕ входит.
"""
import re

import pandas as pd

SURFACE_VERSION = "s1"

_DIGIT = re.compile(r"\d")
_NUMS = re.compile(r"\d+")
_YEAR = re.compile(r"\b(?:1\d{3}|20\d{2})\b")
_LAT = re.compile(r"[A-Za-z]")
_CYR = re.compile(r"[А-Яа-яЁё]")
_ALPHA = re.compile(r"[^\W\d_]")
_UPPER = re.compile(r"[A-ZА-ЯЁ]")
_CAPWORD = re.compile(r"\b[A-ZА-ЯЁ][a-zа-яё]+")
_ALLCAPS = re.compile(r"\b[A-ZА-ЯЁ]{2,}\b")
_LATWORD = re.compile(r"\b[A-Za-z][A-Za-z'\-]*\b")
_YO = re.compile(r"[ёЁ]")
_SPACE_BEFORE_PUNCT = re.compile(r"\s[,.;:!?]")
_INNER_SENT = re.compile(r"[.!?…]\s+[A-ZА-ЯЁ]")

SURFACE_FEATURES = [
    "digit_ratio", "numbers_per_word", "year_count", "latin_ratio", "latin_words_per_word",
    "upper_ratio", "capword_ratio", "allcaps_per_word", "starts_upper", "ends_terminal",
    "ends_period", "guillemets_per_word", "dquote_per_word", "squote_per_word",
    "paren_per_word", "comma_per_word", "colon_per_word", "semicolon_per_word",
    "excl_per_word", "quest_per_word", "emdash_per_word", "endash_per_word",
    "spaced_hyphen", "ellipsis", "nonalnum_ratio", "max_word_len", "mean_ws_word_len",
    "yo_per_word", "space_before_punct", "double_space", "nbsp", "inner_sentences",
]


def surface_features(text: str) -> dict:
    n_chars = max(len(text), 1)
    words = text.split()
    nw = max(len(words), 1)
    n_alpha = max(len(_ALPHA.findall(text)), 1)
    n_lat = len(_LAT.findall(text))
    n_cyr = len(_CYR.findall(text))
    stripped = text.strip()
    first_alpha = next((c for c in stripped if c.isalpha()), "")
    last = stripped[-1:] if stripped else ""
    return {
        "digit_ratio": len(_DIGIT.findall(text)) / n_chars,
        "numbers_per_word": len(_NUMS.findall(text)) / nw,
        "year_count": len(_YEAR.findall(text)),
        "latin_ratio": n_lat / max(n_lat + n_cyr, 1),
        "latin_words_per_word": len(_LATWORD.findall(text)) / nw,
        "upper_ratio": len(_UPPER.findall(text)) / n_alpha,
        "capword_ratio": len(_CAPWORD.findall(text)) / nw,
        "allcaps_per_word": len(_ALLCAPS.findall(text)) / nw,
        "starts_upper": float(first_alpha.isupper()),
        "ends_terminal": float(last in ".!?…»\")"),
        "ends_period": float(last == "."),
        "guillemets_per_word": (text.count("«") + text.count("»")) / nw,
        "dquote_per_word": text.count('"') / nw,
        "squote_per_word": text.count("'") / nw,
        "paren_per_word": (text.count("(") + text.count(")")) / nw,
        "comma_per_word": text.count(",") / nw,
        "colon_per_word": text.count(":") / nw,
        "semicolon_per_word": text.count(";") / nw,
        "excl_per_word": text.count("!") / nw,
        "quest_per_word": text.count("?") / nw,
        "emdash_per_word": text.count("—") / nw,
        "endash_per_word": text.count("–") / nw,
        "spaced_hyphen": text.count(" - "),
        "ellipsis": text.count("…") + text.count("..."),
        "nonalnum_ratio": sum(1 for c in text if not (c.isalnum() or c.isspace())) / n_chars,
        "max_word_len": max((len(w) for w in words), default=0),
        "mean_ws_word_len": sum(len(w) for w in words) / nw,
        "yo_per_word": len(_YO.findall(text)) / nw,
        "space_before_punct": len(_SPACE_BEFORE_PUNCT.findall(text)),
        "double_space": text.count("  "),
        "nbsp": text.count("\u00a0"),
        "inner_sentences": len(_INNER_SENT.findall(text)),
    }


def surface_frame(texts) -> pd.DataFrame:
    return pd.DataFrame([surface_features(t) for t in texts], columns=SURFACE_FEATURES)

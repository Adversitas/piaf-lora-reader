"""French-aware answer normalisation and SQuAD-style metrics."""

from __future__ import annotations

import re
import string
import unicodedata
from collections import Counter
from collections.abc import Iterable

_ARTICLES = re.compile(r"\b(le|la|les|l|un|une|des|du|de|d|au|aux)\b")
_PUNCT = set(string.punctuation) | {"«", "»", "’", "–", "—", "…"}


def strip_accents(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def normalize_answer(text: str) -> str:
    """Lower-case, drop accents, punctuation, French/English articles and extra spaces."""
    text = strip_accents(text.lower())
    text = "".join(" " if c in _PUNCT else c for c in text)
    text = _ARTICLES.sub(" ", text)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def exact_match(prediction: str, references: Iterable[str]) -> float:
    p = normalize_answer(prediction)
    return float(any(p == normalize_answer(r) for r in references))


def _f1(pred: list[str], ref: list[str]) -> float:
    if not pred or not ref:
        return float(pred == ref)
    common = Counter(pred) & Counter(ref)
    same = sum(common.values())
    if same == 0:
        return 0.0
    precision, recall = same / len(pred), same / len(ref)
    return 2 * precision * recall / (precision + recall)


def token_f1(prediction: str, references: Iterable[str]) -> float:
    p = normalize_answer(prediction).split()
    return max((_f1(p, normalize_answer(r).split()) for r in references), default=0.0)


def in_context(answer: str, context: str) -> bool:
    """True when the normalised answer appears verbatim in the normalised context (extractive)."""
    a = normalize_answer(answer)
    return bool(a) and f" {a} " in f" {normalize_answer(context)} "

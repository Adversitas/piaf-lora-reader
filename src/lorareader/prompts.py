"""Prompt construction and answer post-processing shared by prompting and fine-tuning."""

from __future__ import annotations

import re
from collections.abc import Sequence

from .data import ABSTAIN, Example

SYSTEM = (
    "Tu réponds à une question en t'appuyant uniquement sur le paragraphe fourni. "
    "Réponds par le plus court extrait du paragraphe qui répond, copié mot pour mot, sans phrase. "
    f"Si la réponse n'est pas dans le paragraphe, réponds exactement : {ABSTAIN}"
)


def user_turn(context: str, question: str) -> str:
    return f"Paragraphe :\n{context}\n\nQuestion : {question}\nRéponse :"


def build_messages(ex: Example, shots: Sequence[Example] = ()) -> list[dict]:
    """Chat messages for one example, with optional few-shot demonstrations before it."""
    msgs: list[dict] = [{"role": "system", "content": SYSTEM}]
    for s in shots:
        msgs.append({"role": "user", "content": user_turn(s.context, s.question)})
        msgs.append({"role": "assistant", "content": s.target()})
    msgs.append({"role": "user", "content": user_turn(ex.context, ex.question)})
    return msgs


def clean(text: str) -> str:
    """First line, without a 'Réponse :' prefix, quotes or a final full stop."""
    text = text.strip().split("\n")[0]
    text = re.sub(r"^(réponse|answer)\s*:\s*", "", text, flags=re.I)
    return text.strip().rstrip(".").strip("\"'«» ").rstrip(".").strip()


def is_abstention(answer: str) -> bool:
    a = answer.strip().upper()
    return a.startswith(ABSTAIN) or a in {"", "UNKNOWN", "JE NE SAIS PAS"}


def pick_shots(pool: Sequence[Example], k: int = 2) -> list[Example]:
    """Deterministic demonstrations: one short answerable example and, if k>1, one abstention."""
    answerable = sorted((e for e in pool if e.answerable), key=lambda e: (len(e.context), e.id))
    unanswerable = sorted(
        (e for e in pool if not e.answerable), key=lambda e: (len(e.context), e.id)
    )
    shots = answerable[:1]
    if k > 1 and unanswerable:
        shots.append(unanswerable[0])
    shots.extend(answerable[1 : 1 + max(0, k - len(shots))])
    return shots[:k]

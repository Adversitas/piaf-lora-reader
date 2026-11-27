"""PIAF loading, a leakage-free split by article, and unanswerable examples.

PIAF (AgentPublic/piaf) is a French SQuAD-style dataset: Wikipedia paragraphs, questions written
by volunteers and the answer span. We split by article title so that no paragraph (and no
article) of the test set is seen during fine-tuning. A share of each split is turned into
unanswerable examples by pairing the question with a paragraph from a different article; the
expected answer is then the abstention token.
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass

ABSTAIN = "INCONNU"


@dataclass(frozen=True)
class Example:
    id: str
    title: str
    context: str
    question: str
    answers: tuple[str, ...]  # empty tuple means unanswerable (expected: ABSTAIN)

    @property
    def answerable(self) -> bool:
        return bool(self.answers)

    def target(self) -> str:
        return self.answers[0] if self.answers else ABSTAIN

    def to_dict(self) -> dict:
        d = asdict(self)
        d["answers"] = list(self.answers)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> Example:
        return cls(d["id"], d["title"], d["context"], d["question"], tuple(d["answers"]))


def load_piaf(parquet_path: str) -> list[Example]:
    import pandas as pd

    df = pd.read_parquet(parquet_path)
    out = []
    for r in df.itertuples(index=False):
        answers = tuple(str(a) for a in r.answers["text"] if str(a).strip())
        if answers:
            out.append(Example(str(r.id), str(r.title), str(r.context), str(r.question), answers))
    return out


def split_by_title(
    examples: list[Example], test_frac: float = 0.25, dev_frac: float = 0.05, seed: int = 0
) -> dict[str, list[Example]]:
    """Assign whole articles to train / dev / test so no paragraph leaks across splits."""
    titles = sorted({e.title for e in examples})
    random.Random(seed).shuffle(titles)
    n_test = round(len(titles) * test_frac)
    n_dev = round(len(titles) * dev_frac)
    test_t, dev_t = set(titles[:n_test]), set(titles[n_test : n_test + n_dev])
    splits: dict[str, list[Example]] = {"train": [], "dev": [], "test": []}
    for e in examples:
        key = "test" if e.title in test_t else "dev" if e.title in dev_t else "train"
        splits[key].append(e)
    return splits


def add_unanswerable(examples: list[Example], frac: float = 0.2, seed: int = 0) -> list[Example]:
    """Replace the context of a fraction of examples by a paragraph from another article.

    The swapped paragraph always comes from a different title, so the answer cannot be in it
    (we also check that no reference answer string occurs in the new paragraph).
    """
    rng = random.Random(seed)
    contexts = sorted({(e.title, e.context) for e in examples})
    out = []
    for e in examples:
        if rng.random() >= frac:
            out.append(e)
            continue
        for _ in range(50):
            title, ctx = contexts[rng.randrange(len(contexts))]
            if title != e.title and not any(a.lower() in ctx.lower() for a in e.answers):
                out.append(Example(e.id + "-neg", e.title, ctx, e.question, ()))
                break
        else:  # pragma: no cover - only with a degenerate one-article corpus
            out.append(e)
    return out

from lorareader.data import ABSTAIN, Example, add_unanswerable, split_by_title
from lorareader.prompts import build_messages, clean, is_abstention, pick_shots


def _corpus(n_titles: int = 20, per_title: int = 5) -> list[Example]:
    out = []
    for t in range(n_titles):
        ctx = f"Paragraphe numéro {t} sur le sujet {t}, avec la réponse réponse{t}."
        for q in range(per_title):
            out.append(
                Example(f"{t}-{q}", f"T{t}", ctx, f"Question {q} sur {t} ?", (f"réponse{t}",))
            )
    return out


def test_split_by_title_has_no_article_leak():
    splits = split_by_title(_corpus(), test_frac=0.25, dev_frac=0.1, seed=3)
    titles = {k: {e.title for e in v} for k, v in splits.items()}
    assert not titles["train"] & titles["test"]
    assert not titles["train"] & titles["dev"]
    assert not titles["dev"] & titles["test"]
    assert sum(len(v) for v in splits.values()) == 100


def test_split_is_deterministic():
    a = split_by_title(_corpus(), seed=1)
    b = split_by_title(_corpus(), seed=1)
    assert [e.id for e in a["test"]] == [e.id for e in b["test"]]


def test_unanswerable_examples_use_another_article():
    rows = add_unanswerable(_corpus(), frac=0.5, seed=0)
    negs = [e for e in rows if not e.answerable]
    assert 20 <= len(negs) <= 80
    for e in negs:
        assert e.id.endswith("-neg")
        assert f"sujet {e.title[1:]}," not in e.context  # paragraph of another title
        assert e.target() == ABSTAIN


def test_example_roundtrip():
    e = Example("x", "T", "ctx", "q ?", ("a", "b"))
    assert Example.from_dict(e.to_dict()) == e


def test_build_messages_with_shots():
    pool = add_unanswerable(_corpus(), frac=0.3, seed=0)
    shots = pick_shots(pool, k=2)
    assert len(shots) == 2
    assert shots[0].answerable and not shots[1].answerable
    msgs = build_messages(pool[0], shots)
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert msgs[4]["content"] == ABSTAIN
    assert pool[0].question in msgs[-1]["content"]


def test_clean_and_abstention():
    assert clean("Réponse : « Gustave Eiffel ».\nautre") == "Gustave Eiffel"
    assert is_abstention("INCONNU.")
    assert is_abstention("")
    assert not is_abstention("1889")

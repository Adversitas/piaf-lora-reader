import pytest

from lorareader.cli import main
from lorareader.data import Example
from lorareader.evaluate import paired_bootstrap, per_question, score
from lorareader.report import render
from lorareader.text import exact_match, in_context, normalize_answer, token_f1
from lorareader.train import IGNORE, answer_positions, collate, lr_at, mask_prompt

CTX = "La tour Eiffel a été inaugurée en 1889 à Paris par Gustave Eiffel."


def test_normalisation_and_squad_metrics():
    assert (
        normalize_answer("L'Été  à Paris !") == "ete paris"
    )  # the English article "a" also drops French "à"
    assert exact_match("la Tour Eiffel", ["Tour Eiffel"]) == 1.0
    assert token_f1("en 1889 à Paris", ["1889"]) == pytest.approx(2 * (1 / 3) / (1 + 1 / 3))
    assert token_f1("", ["1889"]) == 0.0
    assert in_context("Gustave Eiffel", CTX)
    assert not in_context("Eiffel Gustave", CTX)


def test_score_splits_answerable_and_unanswerable():
    exs = [
        Example("1", "T", CTX, "Quand ?", ("1889",)),
        Example("2", "T", CTX, "Qui ?", ("Gustave Eiffel",)),
        Example("3", "U", "Autre paragraphe.", "Qui ?", ()),
        Example("4", "U", "Encore un autre.", "Quand ?", ()),
    ]
    m = score(exs, ["1889", "INCONNU", "INCONNU", "Paris"])
    assert m["em"] == 0.5
    assert m["false_abstain"] == 0.5
    assert m["abstain_recall"] == 0.5
    assert m["abstain_precision"] == 0.5
    assert m["verbatim"] == 0.5  # "1889" is in its paragraph, "Paris" is not in "Encore un autre."
    assert m["overall"] == pytest.approx((1 + 0 + 1 + 0) / 4)
    assert per_question(exs, ["1889", "INCONNU", "INCONNU", "Paris"]) == [1.0, 0.0, 1.0, 0.0]
    with pytest.raises(ValueError):
        score(exs, ["x"])


def test_paired_bootstrap_detects_a_clear_gain():
    a = [0.0] * 50 + [1.0] * 50
    b = [1.0] * 100
    diff, lo, hi = paired_bootstrap(a, b, n=500)
    assert diff == pytest.approx(0.5)
    assert 0.3 < lo <= diff <= hi < 0.7


def test_mask_prompt_learns_only_the_answer():
    labels = mask_prompt([5, 6, 7], [5, 6, 7, 42, 2])
    assert labels == [IGNORE, IGNORE, IGNORE, 42, 2]
    with pytest.raises(ValueError):
        mask_prompt([1, 2], [2, 1, 3])


def test_collate_right_pads_and_ignores_padding():
    b = collate(
        [{"input_ids": [1, 2, 3], "labels": [IGNORE, 2, 3]}, {"input_ids": [4], "labels": [4]}],
        pad_id=0,
    )
    assert b["input_ids"] == [[1, 2, 3], [4, 0, 0]]
    assert b["labels"][1] == [4, IGNORE, IGNORE]
    assert b["attention_mask"] == [[1, 1, 1], [1, 0, 0]]


def test_lr_schedule_warms_up_then_decays():
    lrs = [lr_at(s, 100, 10, 1.0) for s in range(100)]
    assert lrs[0] < lrs[9] == pytest.approx(1.0)
    assert lrs[-1] < 0.2 and min(lrs) >= 0.1 - 1e-9
    assert all(x >= y - 1e-12 for x, y in zip(lrs[10:-1], lrs[11:], strict=True))


def test_render_report():
    m = {"em": 0.5, "f1": 0.6, "verbatim": 0.9, "words": 2.0, "false_abstain": 0.1}
    m |= {"abstain_recall": 0.8, "abstain_precision": 0.7, "overall": 0.65, "sec_per_q": 0.05}
    md = render({"0.5b_lora": m, "0.5b_zeroshot": m}, {"x vs y": (0.1, 0.05, 0.15)}, {})
    assert md.index("zero-shot") < md.index("LoRA")
    assert "+10.0" in md


def test_demo_runs(capsys):
    main(["demo"])
    out = capsys.readouterr().out
    assert "fine-tuned extractive reader" in out and "| 1.00 |" in out


def test_answer_positions_point_at_tokens_before_each_label():
    labels = [[IGNORE, IGNORE, 7, 8], [IGNORE, 9, IGNORE, IGNORE]]
    assert answer_positions(labels) == [(0, 1), (0, 2), (1, 0)]

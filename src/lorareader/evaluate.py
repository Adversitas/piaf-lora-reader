"""Batched greedy generation and the metrics that compare readers."""

from __future__ import annotations

import time
from collections.abc import Sequence

from .data import Example
from .prompts import build_messages, clean, is_abstention
from .text import exact_match, in_context, normalize_answer, token_f1


class Generator:
    """A Hugging Face causal LM, optionally with a LoRA adapter merged in (left padding)."""

    def __init__(
        self, model_name: str, adapter: str | None = None, batch_size: int = 16, max_new: int = 32
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_name, padding_side="left")
        model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=torch.bfloat16, device_map="cuda"
        )
        if adapter:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
        self.model = model.eval()
        self.batch_size = batch_size
        self.max_new = max_new

    def run(self, examples: Sequence[Example], shots: Sequence[Example] = ()) -> tuple[list, float]:
        """Answers for ``examples`` and the mean wall-clock seconds per question."""
        out: list[str] = []
        t0 = time.time()
        for s in range(0, len(examples), self.batch_size):
            chunk = examples[s : s + self.batch_size]
            prompts = [
                self.tok.apply_chat_template(
                    build_messages(e, shots), tokenize=False, add_generation_prompt=True
                )
                for e in chunk
            ]
            enc = self.tok(prompts, return_tensors="pt", padding=True).to("cuda")
            with self.torch.inference_mode():
                gen = self.model.generate(
                    **enc,
                    max_new_tokens=self.max_new,
                    do_sample=False,
                    pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id,
                )
            new = gen[:, enc["input_ids"].shape[1] :]
            out.extend(clean(t) for t in self.tok.batch_decode(new, skip_special_tokens=True))
        return out, (time.time() - t0) / max(1, len(examples))

    def close(self) -> None:
        del self.model
        self.torch.cuda.empty_cache()


def score(examples: Sequence[Example], predictions: Sequence[str]) -> dict[str, float]:
    """Reader metrics, split between answerable and unanswerable questions.

    - em / f1: SQuAD-style, on answerable questions (an abstention scores 0).
    - verbatim: share of non-abstaining answers found word for word in the paragraph.
    - words: mean answer length in words (non-abstaining answers).
    - false_abstain: abstentions on answerable questions.
    - abstain_recall: abstentions on unanswerable questions (higher is better).
    - abstain_precision: share of abstentions that were on unanswerable questions.
    - overall: per-question score where answerable counts F1 and unanswerable counts 1 if the
      model abstained, averaged over every question.
    """
    if len(examples) != len(predictions):
        raise ValueError("examples and predictions differ in length")
    ans = [(e, p) for e, p in zip(examples, predictions, strict=True) if e.answerable]
    una = [(e, p) for e, p in zip(examples, predictions, strict=True) if not e.answerable]
    answered = [(e, p) for e, p in zip(examples, predictions, strict=True) if not is_abstention(p)]
    abstained = [(e, p) for e, p in zip(examples, predictions, strict=True) if is_abstention(p)]

    def mean(xs: list[float]) -> float:
        return float(sum(xs) / len(xs)) if xs else 0.0

    f1s = [0.0 if is_abstention(p) else token_f1(p, e.answers) for e, p in ans]
    overall = f1s + [1.0 if is_abstention(p) else 0.0 for _, p in una]
    return {
        "n": float(len(examples)),
        "n_answerable": float(len(ans)),
        "em": mean([0.0 if is_abstention(p) else exact_match(p, e.answers) for e, p in ans]),
        "f1": mean(f1s),
        "verbatim": mean([float(in_context(p, e.context)) for e, p in answered]),
        "words": mean([float(len(normalize_answer(p).split()) or 0) for _, p in answered]),
        "false_abstain": mean([float(is_abstention(p)) for _, p in ans]),
        "abstain_recall": mean([float(is_abstention(p)) for _, p in una]),
        "abstain_precision": mean([float(not e.answerable) for e, _ in abstained]),
        "overall": mean(overall),
    }


def paired_bootstrap(a: Sequence[float], b: Sequence[float], n: int = 2000, seed: int = 0):
    """Mean difference b - a and a 95 % percentile interval from a paired bootstrap."""
    import numpy as np

    a_arr, b_arr = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a_arr), size=(n, len(a_arr)))
    diffs = (b_arr[idx] - a_arr[idx]).mean(axis=1)
    return (
        float((b_arr - a_arr).mean()),
        float(np.percentile(diffs, 2.5)),
        float(np.percentile(diffs, 97.5)),
    )


def per_question(examples: Sequence[Example], predictions: Sequence[str]) -> list[float]:
    """The per-question 'overall' score used for paired comparisons."""
    out = []
    for e, p in zip(examples, predictions, strict=True):
        if e.answerable:
            out.append(0.0 if is_abstention(p) else token_f1(p, e.answers))
        else:
            out.append(1.0 if is_abstention(p) else 0.0)
    return out

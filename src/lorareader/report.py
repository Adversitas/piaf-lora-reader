"""Markdown rendering of the evaluation results."""

from __future__ import annotations

LABELS = {
    "zeroshot": "zero-shot prompt",
    "fewshot": "2-shot prompt",
    "lora": "LoRA fine-tuned",
}


def _name(key: str) -> str:
    size, mode = key.split("_")
    return f"Qwen2.5-{size.upper()} {LABELS.get(mode, mode)}"


def render(metrics: dict, comparisons: dict, training: dict) -> str:
    order = sorted(metrics, key=lambda k: (k.split("_")[0], list(LABELS).index(k.split("_")[1])))
    lines = [
        "| reader | EM | F1 | verbatim | words | false abstain | abstain recall "
        "| abstain precision | overall | s / question |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for k in order:
        m = metrics[k]
        lines.append(
            f"| {_name(k)} | {100 * m['em']:.1f} | {100 * m['f1']:.1f} | "
            f"{100 * m['verbatim']:.1f} | {m['words']:.1f} | {100 * m['false_abstain']:.1f} | "
            f"{100 * m['abstain_recall']:.1f} | {100 * m['abstain_precision']:.1f} | "
            f"{100 * m['overall']:.1f} | {m['sec_per_q']:.3f} |"
        )
    if comparisons:
        lines += [
            "",
            "| paired comparison (overall score) | difference | 95 % CI |",
            "|---|---|---|",
        ]
        for name, (diff, lo, hi) in comparisons.items():
            lines.append(f"| {name} | {100 * diff:+.1f} | [{100 * lo:+.1f}, {100 * hi:+.1f}] |")
    if training:
        lines += [
            "",
            "| adapter | train examples | steps | trainable params | % of model | minutes "
            "| peak GPU MB | loss first → last |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for name, t in training.items():
            first, last = t["loss_first_last"]
            lines.append(
                f"| {name} | {t['train_examples']} | {t['optimizer_steps']} | "
                f"{t['trainable_params'] / 1e6:.2f} M | {t['trainable_pct']:.2f} | "
                f"{t['train_seconds'] / 60:.1f} | {t['peak_gpu_mb']} | {first:.3f} → {last:.3f} |"
            )
    return "\n".join(lines) + "\n"

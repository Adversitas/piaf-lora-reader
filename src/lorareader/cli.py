"""Command line: prepare the splits, fine-tune, evaluate, report, or run a model-free demo."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .data import Example, add_unanswerable, load_piaf, split_by_title
from .evaluate import paired_bootstrap, per_question, score
from .prompts import pick_shots
from .report import render

MODELS = {"0.5b": "Qwen/Qwen2.5-0.5B-Instruct", "1.5b": "Qwen/Qwen2.5-1.5B-Instruct"}


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _read_split(data_dir: Path, name: str) -> list[Example]:
    with (data_dir / f"{name}.jsonl").open(encoding="utf-8") as f:
        return [Example.from_dict(json.loads(line)) for line in f]


def cmd_prepare(a: argparse.Namespace) -> None:
    splits = split_by_title(load_piaf(a.parquet), seed=a.seed)
    out = Path(a.data_dir)
    stats = {}
    for name, rows in splits.items():
        rows = add_unanswerable(rows, frac=a.neg_frac, seed=a.seed + len(name))
        _write_jsonl(out / f"{name}.jsonl", [r.to_dict() for r in rows])
        stats[name] = {
            "examples": len(rows),
            "unanswerable": sum(not r.answerable for r in rows),
            "articles": len({r.title for r in rows}),
        }
    (out / "splits.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


def cmd_train(a: argparse.Namespace) -> None:
    from .train import TrainConfig, train

    cfg = TrainConfig(model=MODELS[a.model], epochs=a.epochs, rank=a.rank, lr=a.lr)
    rows = _read_split(Path(a.data_dir), "train")
    summary = train(cfg, rows, Path(a.adapters) / a.model)
    print(json.dumps({k: v for k, v in summary.items() if k != "loss_log"}, indent=2))


def cmd_eval(a: argparse.Namespace) -> None:
    from .evaluate import Generator

    data_dir, res = Path(a.data_dir), Path(a.results)
    test = _read_split(data_dir, a.split)
    if a.limit:
        test = test[: a.limit]
    shots = pick_shots(_read_split(data_dir, "train"), k=2)
    for spec in a.configs:
        size, mode = spec.split(":")
        adapter = str(Path(a.adapters) / size) if mode == "lora" else None
        gen = Generator(MODELS[size], adapter=adapter, batch_size=a.batch_size)
        preds, latency = gen.run(test, shots if mode == "fewshot" else ())
        gen.close()
        metrics = score(test, preds) | {"sec_per_q": latency}
        _write_jsonl(
            res / f"pred_{size}_{mode}.jsonl",
            [
                {"id": e.id, "pred": p, "answers": list(e.answers)}
                for e, p in zip(test, preds, strict=True)
            ],
        )
        (res / f"metrics_{size}_{mode}.json").write_text(json.dumps(metrics, indent=2))
        print(spec, json.dumps({k: round(v, 4) for k, v in metrics.items()}), flush=True)


def cmd_report(a: argparse.Namespace) -> None:
    res, data_dir = Path(a.results), Path(a.data_dir)
    test = {e.id: e for e in _read_split(data_dir, a.split)}
    metrics, preds = {}, {}
    for f in sorted(res.glob("metrics_*.json")):
        key = f.stem.removeprefix("metrics_")
        metrics[key] = json.loads(f.read_text())
        with (res / f"pred_{key}.jsonl").open(encoding="utf-8") as fh:
            rows = [json.loads(line) for line in fh]
        exs = [test[r["id"]] for r in rows]
        preds[key] = per_question(exs, [r["pred"] for r in rows])
    comparisons = {}
    for size in ("0.5b", "1.5b"):
        for base in ("zeroshot", "fewshot"):
            a_key, b_key = f"{size}_{base}", f"{size}_lora"
            if a_key in preds and b_key in preds:
                comparisons[f"{b_key} vs {a_key}"] = paired_bootstrap(preds[a_key], preds[b_key])
    if "0.5b_lora" in preds and "1.5b_fewshot" in preds:
        comparisons["0.5b_lora vs 1.5b_fewshot"] = paired_bootstrap(
            preds["1.5b_fewshot"], preds["0.5b_lora"]
        )
    trains = {}
    for d in sorted(Path(a.adapters).glob("*/train_summary.json")):
        s = json.loads(d.read_text())
        trains[d.parent.name] = {k: v for k, v in s.items() if k not in ("loss_log", "config")}
        trains[d.parent.name]["loss_first_last"] = [
            s["loss_log"][0]["loss"],
            s["loss_log"][-1]["loss"],
        ]
    (res / "summary.json").write_text(
        json.dumps({"metrics": metrics, "comparisons": comparisons, "training": trains}, indent=2)
    )
    md = render(metrics, comparisons, trains)
    (res / "REPORT.md").write_text(md, encoding="utf-8")
    print(md)


def cmd_demo(_: argparse.Namespace) -> None:
    """Scores a few hand-written predictions: shows the metrics without any model or data."""
    ctx = "La tour Eiffel, construite par Gustave Eiffel, a été inaugurée en 1889 à Paris."
    other = "Le Rhône prend sa source en Suisse et se jette dans la Méditerranée."
    exs = [
        Example("1", "Tour", ctx, "Quand la tour Eiffel a-t-elle été inaugurée ?", ("1889",)),
        Example("2", "Tour", ctx, "Qui a construit la tour Eiffel ?", ("Gustave Eiffel",)),
        Example("3", "Tour", other, "Qui a construit la tour Eiffel ?", ()),
    ]
    readers = {
        "verbose prompted reader": [
            "La tour a été inaugurée en 1889",
            "Elle a été construite par Gustave Eiffel",
            "Gustave Eiffel",
        ],
        "fine-tuned extractive reader": ["1889", "Gustave Eiffel", "INCONNU"],
    }
    print("| reader | EM | F1 | verbatim | words | abstain recall | overall |")
    print("|---|---|---|---|---|---|---|")
    for name, preds in readers.items():
        m = score(exs, preds)
        print(
            f"| {name} | {m['em']:.2f} | {m['f1']:.2f} | {m['verbatim']:.2f} | {m['words']:.1f} "
            f"| {m['abstain_recall']:.2f} | {m['overall']:.2f} |"
        )


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="lorareader", description=__doc__)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--results", default="results")
    p.add_argument("--adapters", default="adapters")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("prepare", help="split PIAF by article and add unanswerable examples")
    s.add_argument("parquet", help="path to the PIAF train parquet file")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--neg-frac", type=float, default=0.2)
    s.set_defaults(func=cmd_prepare)

    s = sub.add_parser("train", help="LoRA fine-tune a reader on the train split")
    s.add_argument("--model", choices=sorted(MODELS), default="0.5b")
    s.add_argument("--epochs", type=int, default=1)
    s.add_argument("--rank", type=int, default=16)
    s.add_argument("--lr", type=float, default=2e-4)
    s.set_defaults(func=cmd_train)

    s = sub.add_parser("eval", help="evaluate readers, e.g. 0.5b:zeroshot 0.5b:fewshot 0.5b:lora")
    s.add_argument("configs", nargs="+")
    s.add_argument("--split", default="test")
    s.add_argument("--limit", type=int, default=0)
    s.add_argument("--batch-size", type=int, default=16)
    s.set_defaults(func=cmd_eval)

    s = sub.add_parser("report", help="tables and paired bootstrap comparisons")
    s.add_argument("--split", default="test")
    s.set_defaults(func=cmd_report)

    s = sub.add_parser("demo", help="model-free demo of the metrics")
    s.set_defaults(func=cmd_demo)

    a = p.parse_args(argv)
    a.func(a)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())

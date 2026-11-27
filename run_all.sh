#!/usr/bin/env bash
# Full experiment as run for the README (RTX 4060 8 GB, Windows, .venv-llm).
set -e
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONPATH=src PYTHONIOENCODING=utf-8
PY=${PY:-python}
$PY -m lorareader.cli train --model 0.5b
$PY -m lorareader.cli train --model 1.5b
$PY -m lorareader.cli eval 0.5b:zeroshot 0.5b:fewshot 0.5b:lora 1.5b:zeroshot 1.5b:fewshot 1.5b:lora
$PY -m lorareader.cli report

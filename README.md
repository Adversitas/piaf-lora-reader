# piaf-lora-reader: does LoRA fine-tuning make a small local LLM a better French QA reader?

[![CI](https://github.com/Adversitas/piaf-lora-reader/actions/workflows/ci.yml/badge.svg)](https://github.com/Adversitas/piaf-lora-reader/actions/workflows/ci.yml)

In a RAG assistant, the *reader* is the LLM that turns the retrieved paragraph into an answer. In
an earlier project ([rag-failure-triage](https://github.com/Adversitas/rag-failure-triage)) the
reader, not retrieval, was the bottleneck: a prompted Qwen2.5-1.5B had the right paragraph in
context for 72 % of questions but answered only 18 % of them correctly, mostly because it
restated the question instead of copying the short answer span.

This project measures the obvious fix: **fine-tune the reader with LoRA** on French extractive
QA and compare it, on articles it never saw, with zero-shot and few-shot prompting of the same
models. It also tests **abstention**: 20 % of the questions are paired with a paragraph from
another article, and the reader must answer `INCONNU` instead of inventing something.

`lorareader` is a small Python package with a CLI that prepares the data, trains LoRA adapters
(Hugging Face Transformers + PEFT, plain PyTorch training loop), evaluates readers and writes a
report with paired bootstrap confidence intervals.

## Results

Test split: 908 questions on 48 articles never seen in training (725 answerable, 183
unanswerable). Qwen2.5 Instruct models, greedy decoding, one RTX 4060 (8 GB). All numbers are
in % except words and seconds; produced by `run_all.sh`, raw values in `results/summary.json`.

| reader | EM | F1 | verbatim | words | false abstain | abstain recall | abstain precision | overall | s / question |
|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B zero-shot prompt | 22.5 | 37.9 | 72.4 | 2.4 | 12.0 | 84.7 | 64.0 | 47.3 | 0.126 |
| Qwen2.5-0.5B 2-shot prompt | 28.4 | 45.6 | 65.9 | 4.0 | 5.4 | 46.4 | 68.5 | 45.8 | 0.205 |
| Qwen2.5-0.5B LoRA fine-tuned | 35.9 | 52.8 | 87.9 | 3.1 | 3.6 | 97.8 | 87.3 | 61.9 | 0.138 |
| Qwen2.5-1.5B zero-shot prompt | 36.3 | 56.3 | 80.8 | 4.5 | 9.4 | 97.3 | 72.4 | 64.6 | 0.251 |
| Qwen2.5-1.5B 2-shot prompt | 40.6 | 61.4 | 82.6 | 4.0 | 2.3 | 79.2 | 89.5 | 65.0 | 0.303 |
| Qwen2.5-1.5B LoRA fine-tuned | 43.4 | 65.0 | 93.2 | 3.3 | 2.5 | 97.8 | 90.9 | 71.6 | 0.215 |

| paired comparison (overall score) | difference | 95 % CI |
|---|---|---|
| 0.5b_lora vs 0.5b_zeroshot | +14.6 | [+11.9, +17.3] |
| 0.5b_lora vs 0.5b_fewshot | +16.1 | [+13.2, +19.3] |
| 1.5b_lora vs 1.5b_zeroshot | +7.1 | [+4.9, +9.2] |
| 1.5b_lora vs 1.5b_fewshot | +6.6 | [+4.3, +8.9] |
| 0.5b_lora vs 1.5b_fewshot | -3.1 | [-6.0, -0.1] |

| adapter | train examples | steps | trainable params | % of model | minutes | peak GPU MB | loss first → last |
|---|---|---|---|---|---|---|---|
| 0.5b | 2768 | 173 | 2.16 M | 0.44 | 4.9 | 1438 | 0.711 → 0.465 |
| 1.5b | 2768 | 173 | 4.36 M | 0.28 | 7.6 | 3857 | 0.524 → 0.332 |

What the numbers say:

- **LoRA fixes the reader's habits, not just its accuracy.** On the 0.5B model, F1 goes from
  37.9 (zero-shot) and 45.6 (2-shot) to 52.8, the share of answers copied verbatim from the
  paragraph from 72 % to 88 %, and abstention on unanswerable paragraphs from 85 % (and only
  46 % with the 2-shot prompt) to 98 %, while false abstentions drop from 12 % to 3.6 %.
- **Few-shot prompting trades one failure for another.** The demonstrations make both models
  answer more (fewer false abstentions) but they also answer when they should not: abstention
  recall falls from 85 % to 46 % (0.5B) and from 97 % to 79 % (1.5B). Its overall score is no
  better than zero-shot.
- **The gain holds on the larger model**: LoRA on 1.5B gives the best reader (F1 65.0,
  verbatim 93 %, abstain recall 98 %, overall 71.6), +6.6 points over the 2-shot prompt with a
  95 % CI of [+4.3, +8.9].
- **A fine-tuned 0.5B does not replace a prompted 1.5B**: it is 3.1 points behind the 2-shot
  1.5B on the overall score (CI [-6.0, -0.1]), but it answers in 0.14 s instead of 0.30 s per
  question and its abstentions are far more reliable (98 % vs 79 % recall).
- **Cost**: 2.2 M (0.5B) and 4.4 M (1.5B) trainable parameters, under 0.5 % of each model;
  5 and 8 minutes of training on 2,768 examples; adapter files of 8 MB and 17 MB. LoRA adds no latency
  after merging (the fine-tuned readers are faster than the few-shot ones because their prompts
  are shorter).

## Data

- **PIAF** (`AgentPublic/piaf`, Etalab): 3,835 French questions written on 761 Wikipedia
  paragraphs from 191 articles, SQuAD format.
- **Split by article** (seed 0): 133 articles for training, 10 for dev, 48 for test. No paragraph
  and no article of the test set is seen during fine-tuning.
- **Unanswerable questions**: in every split, 20 % of the questions get a paragraph from a
  different article (checked not to contain the answer string). Expected answer: `INCONNU`.
- Resulting sizes: train 2,768 (571 unanswerable), dev 159 (29), test 908 (183).

## Method

```mermaid
flowchart LR
    P[PIAF parquet] --> S[split by article<br/>+ 20 % unanswerable]
    S --> TR[train split]
    S --> TE[test split<br/>48 unseen articles]
    TR --> L[LoRA training<br/>loss on answer tokens only]
    TR --> F[2 demonstrations<br/>for few-shot prompts]
    L --> A[adapters 0.5B / 1.5B]
    TE --> E{readers}
    A --> E
    F --> E
    E --> Z[zero-shot / 2-shot / LoRA<br/>Qwen2.5-0.5B and 1.5B]
    Z --> M[EM, F1, verbatim rate,<br/>answer length, abstention]
    M --> B[paired bootstrap<br/>95 % CI]
```

- **Prompt** (identical for every reader): a French system prompt asking for the shortest span
  copied from the paragraph, or `INCONNU`; the paragraph; the question.
- **LoRA**: rank 16, alpha 32, dropout 0.05 on `q/k/v/o_proj`; base weights frozen in bf16,
  adapter weights in fp32; AdamW, lr 2e-4 with warm-up and cosine decay, effective batch 16,
  one epoch, gradient checkpointing. The loss is computed **only on the answer tokens** (the
  prompt is masked with -100), so the model learns what to output, not to reproduce paragraphs.
- **Few-shot**: two fixed demonstrations from the training split (one answerable, one
  unanswerable) as previous chat turns.
- **Decoding**: greedy, at most 32 new tokens, first line kept.
- **Metrics** (`lorareader.evaluate.score`):
  - EM and token F1 (SQuAD style, French normalisation) on answerable questions; an abstention
    scores 0;
  - verbatim: share of given answers that appear word for word in the paragraph;
  - words: mean answer length;
  - false abstain (on answerable), abstain recall (on unanswerable), abstain precision;
  - overall: F1 on answerable questions and 1/0 for abstaining on unanswerable ones, averaged
    over all 908 questions. Paired bootstrap (2,000 resamples) on this per-question score gives
    the confidence intervals.

## How to run

```bash
pip install -e ".[models,dev]"          # torch with CUDA, transformers, peft
lorareader demo                         # metrics on three hand-written examples, no model

# PIAF parquet from the Hugging Face hub (AgentPublic/piaf, plain_text/train)
lorareader prepare path/to/piaf/train-00000-of-00001.parquet
lorareader train --model 0.5b           # writes adapters/0.5b
lorareader train --model 1.5b
lorareader eval 0.5b:zeroshot 0.5b:fewshot 0.5b:lora 1.5b:zeroshot 1.5b:fewshot 1.5b:lora
lorareader report                       # results/REPORT.md and results/summary.json
```

Per-question predictions (`results/pred_*.jsonl`) contain PIAF answers and are not committed;
`lorareader eval` recreates them. `run_all.sh` is the exact sequence used for the numbers above (Windows, RTX 4060 8 GB,
`HF_HUB_OFFLINE=1` with the models already cached). Tests and lint:
`pytest -q`, `ruff check .`, `ruff format --check .`. CI runs them on Python 3.10 and 3.12 and
prints the model-free demo in the job summary.

```
src/lorareader/
  data.py      PIAF loading, split by article, unanswerable examples
  prompts.py   shared prompt, few-shot demonstrations, answer cleaning
  train.py     label masking, collation, LR schedule, LoRA training loop
  evaluate.py  batched generation (with merged adapter), metrics, paired bootstrap
  report.py    markdown tables
  cli.py       prepare / train / eval / report / demo
```

## Limitations

- **One dataset, one split, one seed.** 48 test articles is enough for the confidence
  intervals above, but the gains are not averaged over several splits or training seeds.
- **Synthetic unanswerable questions.** Swapping in a paragraph from another article is an easy
  kind of "not in the context": real RAG failures (a related paragraph from the same document
  that almost answers) are harder. The 98 % abstention recall should not be read as "never
  hallucinates".
- **No hyper-parameter search**: rank 16, one epoch and lr 2e-4 were chosen once, before
  looking at the test set; the dev split was not used for tuning.
- **EM / F1 under-count correct answers** that are phrased differently from the reference
  (e.g. "1889" vs "en 1889"); no human or LLM judging was done.
- **Small models only** (0.5B, 1.5B). A 7B model with good prompting may already behave like
  the fine-tuned readers; this repo does not test that.
- Training-time numbers come from a single consumer GPU under Windows.

## En bref (FR)

Ce projet mesure si un **fine-tuning LoRA** rend un petit LLM local (Qwen2.5 0.5B et 1.5B)
meilleur pour répondre à des questions en français à partir d'un paragraphe, l'étape de
« lecture » d'un système RAG. Données : PIAF (Etalab), découpé par article pour que le test
ne contienne que des articles jamais vus, avec 20 % de questions sans réponse dans le
paragraphe (le modèle doit répondre `INCONNU`).

Résultats sur 908 questions de test : le LoRA (moins de 0,5 % des paramètres entraînés, 5 à
8 minutes sur une RTX 4060) fait passer le F1 du 0.5B de 37,9 à 52,8 et celui du 1.5B de 56,3
à 65,0. Les réponses deviennent des extraits copiés du texte (93 % pour le 1.5B) et le modèle
s'abstient correctement dans 98 % des cas sans réponse. Le prompt few-shot, lui, améliore
l'exactitude mais fait chuter l'abstention (79 % pour le 1.5B, 46 % pour le 0.5B). Gain du
LoRA 1.5B sur le meilleur prompt : +6,6 points (IC 95 % [+4,3 ; +8,9]). Limites : un seul
jeu de données, un seul découpage, questions sans réponse synthétiques.

## License

MIT. PIAF is published by Etalab under its own licence (see the dataset card); it is not
redistributed here, `lorareader prepare` reads the original parquet file.

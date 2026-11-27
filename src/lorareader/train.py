"""LoRA fine-tuning of a causal LM as an extractive reader (loss on answer tokens only)."""

from __future__ import annotations

import json
import math
import random
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from .data import Example
from .prompts import build_messages

IGNORE = -100


@dataclass
class TrainConfig:
    model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    rank: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
    lr: float = 2e-4
    epochs: int = 1
    batch_size: int = 8
    grad_accum: int = 2
    warmup_frac: float = 0.06
    max_len: int = 512
    seed: int = 0


def mask_prompt(prompt_ids: Sequence[int], full_ids: Sequence[int]) -> list[int]:
    """Labels for causal-LM training: ignore the prompt, learn only the answer tokens.

    ``full_ids`` must start with ``prompt_ids`` (prompt followed by the answer and end token).
    """
    n = len(prompt_ids)
    if list(full_ids[:n]) != list(prompt_ids):
        raise ValueError("full sequence does not start with the prompt")
    return [IGNORE] * n + list(full_ids[n:])


def encode(tok, ex: Example, max_len: int = 512) -> dict[str, list[int]]:
    """Token ids and masked labels for one example, using the model's chat template."""
    msgs = build_messages(ex)
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    full = prompt + ex.target() + tok.eos_token
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    f_ids = tok(full, add_special_tokens=False)["input_ids"]
    labels = mask_prompt(p_ids, f_ids)
    return {"input_ids": f_ids[-max_len:], "labels": labels[-max_len:]}


def collate(batch: list[dict[str, list[int]]], pad_id: int) -> dict[str, list[list[int]]]:
    """Right-pad a batch; padded label positions are ignored by the loss."""
    width = max(len(b["input_ids"]) for b in batch)
    ids, labels, attn = [], [], []
    for b in batch:
        pad = width - len(b["input_ids"])
        ids.append(b["input_ids"] + [pad_id] * pad)
        labels.append(b["labels"] + [IGNORE] * pad)
        attn.append([1] * len(b["input_ids"]) + [0] * pad)
    return {"input_ids": ids, "labels": labels, "attention_mask": attn}


def lr_at(step: int, total: int, warmup: int, base: float) -> float:
    """Linear warm-up then cosine decay to 10 % of the base rate."""
    if step < warmup:
        return base * (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    return base * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, progress))))


def answer_positions(labels: Sequence[Sequence[int]]) -> list[tuple[int, int]]:
    """(row, position) pairs whose hidden state predicts a supervised next token.

    Position ``t`` predicts token ``t + 1``, so we keep ``t`` where ``labels[t + 1]`` is not
    ignored. Only these few positions need the vocabulary projection.
    """
    return [
        (r, t) for r, row in enumerate(labels) for t in range(len(row) - 1) if row[t + 1] != IGNORE
    ]


def answer_loss(model, batch: dict):
    """Cross-entropy on answer tokens, projecting only those positions through the LM head.

    ``model(**batch).loss`` would build full-vocabulary logits (151k entries) for every prompt
    token, several GB for a batch of 8 paragraphs, although the prompt is masked anyway.
    """
    import torch

    peft_inner = model.get_base_model()  # Qwen2ForCausalLM with LoRA layers injected
    hidden = peft_inner.model(
        input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]
    ).last_hidden_state
    labels = batch["labels"]
    rows, cols = (labels[:, 1:] != IGNORE).nonzero(as_tuple=True)
    logits = peft_inner.lm_head(hidden[rows, cols]).float()
    return torch.nn.functional.cross_entropy(logits, labels[rows, cols + 1])


def train(cfg: TrainConfig, examples: list[Example], out_dir: str | Path) -> dict:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    tok = AutoTokenizer.from_pretrained(cfg.model)
    model = AutoModelForCausalLM.from_pretrained(cfg.model, dtype=torch.bfloat16, device_map="cuda")
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    lora = LoraConfig(
        r=cfg.rank,
        lora_alpha=cfg.alpha,
        lora_dropout=cfg.dropout,
        target_modules=list(cfg.target_modules),
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())

    data = [encode(tok, e, cfg.max_len) for e in examples]
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.lr)
    steps_per_epoch = math.ceil(len(data) / (cfg.batch_size * cfg.grad_accum))
    total_steps = steps_per_epoch * cfg.epochs
    warmup = max(1, int(total_steps * cfg.warmup_frac))

    model.train()
    log, step, t0 = [], 0, time.time()
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(cfg.epochs):
        order = list(range(len(data)))
        random.Random(cfg.seed + epoch).shuffle(order)
        batches = [order[i : i + cfg.batch_size] for i in range(0, len(order), cfg.batch_size)]
        running = []
        for bi, idx in enumerate(batches):
            b = collate([data[i] for i in idx], pad_id)
            t = {k: torch.tensor(v, device="cuda") for k, v in b.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = answer_loss(model, t) / cfg.grad_accum
            loss.backward()
            running.append(loss.item() * cfg.grad_accum)
            if (bi + 1) % cfg.grad_accum == 0 or bi == len(batches) - 1:
                for g in opt.param_groups:
                    g["lr"] = lr_at(step, total_steps, warmup, cfg.lr)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0
                )
                opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % 10 == 0 or step == total_steps:
                    entry = {"step": step, "loss": sum(running) / len(running)}
                    log.append(entry)
                    print(json.dumps(entry), flush=True)
                    running = []

    model.save_pretrained(out_dir)
    summary = {
        "config": asdict(cfg),
        "train_examples": len(data),
        "optimizer_steps": step,
        "trainable_params": trainable,
        "total_params": total_params,
        "trainable_pct": round(100 * trainable / total_params, 3),
        "train_seconds": round(time.time() - t0, 1),
        "peak_gpu_mb": round(torch.cuda.max_memory_allocated() / 2**20),
        "loss_log": log,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    del model
    torch.cuda.empty_cache()
    return summary

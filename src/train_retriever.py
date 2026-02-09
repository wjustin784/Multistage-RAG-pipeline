#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Train a bi-encoder retriever on JSONL data with fields:
  {"query": "...", "positive": "...", "negatives": ["...", "...", ...]}

Two modes:
  - pairs  (default): MultipleNegativesRankingLoss on (query, positive) pairs.
  - triplet: TripletLoss on (query, positive, sampled_negative).

The script automatically prefixes texts as required by E5:
  query  -> "query: {text}"
  passage-> "passage: {text}"

Usage (baseline):
  python code/train_retriever.py \
    --train_jsonl data/retriever_train.jsonl \
    --model_name intfloat/multilingual-e5-small \
    --output_dir models/retriever \
    --epochs 2 --batch_size 64 --max_seq_len 256

Optional (triplet mode):
  python code/train_retriever.py \
    --train_jsonl data/retriever_train.jsonl \
    --loss triplet \
    --epochs 2 --batch_size 32

With a small dev split + evaluator:
  python code/train_retriever.py \
    --train_jsonl data/retriever_train.jsonl \
    --dev_ratio 0.02

This version also logs and plots training loss:
  - loss_log.jsonl  (all batches)
  - loss_curve.csv  (sampled)
  - loss_curve.png  (plot)
"""

import os
import json
import math
import random
import argparse
from typing import List, Dict

from sentence_transformers import SentenceTransformer, InputExample, losses, util, models
from sentence_transformers.evaluation import EmbeddingSimilarityEvaluator
from torch.utils.data import DataLoader

# ---- Loss recorder (version-agnostic; no callbacks required) ----
import csv
import matplotlib
matplotlib.use("Agg")  # headless plotting
import matplotlib.pyplot as plt
import torch.nn as nn


class LossRecorder(nn.Module):
    """
    Wrap an existing Sentence-Transformers loss module and record per-batch losses.
    Saves: loss_log.jsonl (all batches), loss_curve.csv (sampled), loss_curve.png (plot).
    - Ensures >= 5 points in the plot by adaptive sampling.
    """
    def __init__(self, base_loss: nn.Module, output_dir: str, total_steps: int, target_points: int = 10):
        super().__init__()
        self.base_loss = base_loss
        self.output_dir = output_dir
        self.step = 0

        target_points = max(5, int(target_points))
        self.every_n = max(1, int(total_steps) // target_points) if int(total_steps) > 0 else 1

        self.raw_steps, self.raw_losses = [], []
        self.steps, self.losses = [], []

        os.makedirs(self.output_dir, exist_ok=True)

    def forward(self, *args, **kwargs):
        loss = self.base_loss(*args, **kwargs)
        self.step += 1
        try:
            v = float(loss.detach().item())
        except Exception:
            v = None

        if v is not None:
            # record all batches
            self.raw_steps.append(self.step)
            self.raw_losses.append(v)
            # sampled series for plotting
            if (len(self.steps) == 0) or (self.step - self.steps[-1] >= self.every_n):
                self.steps.append(self.step)
                self.losses.append(v)
        return loss

    def save_plots(self):
        # ensure >= 5 points if possible
        if len(self.steps) < 5 and len(self.raw_steps) >= 5:
            want = min(max(5, len(self.raw_steps)//5), 12)  # 5~12 points
            stride = max(1, len(self.raw_steps)//want)
            idxs = list(range(0, len(self.raw_steps), stride))[:want]
            self.steps  = [self.raw_steps[i] for i in idxs]
            self.losses = [self.raw_losses[i] for i in idxs]

        # JSONL (all batches)
        jsonl_path = os.path.join(self.output_dir, "loss_log.jsonl")
        with open(jsonl_path, "w", encoding="utf-8") as f:
            for s, l in zip(self.raw_steps, self.raw_losses):
                f.write(json.dumps({"step": s, "loss": l}, ensure_ascii=False) + "\n")

        # CSV (sampled)
        csv_path = os.path.join(self.output_dir, "loss_curve.csv")
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["step", "loss"])
            for s, l in zip(self.steps, self.losses):
                w.writerow([s, l])

        # PNG (sampled)
        if len(self.steps) >= 2:
            png_path = os.path.join(self.output_dir, "loss_curve.png")
            plt.figure()
            plt.plot(self.steps, self.losses, marker="o")
            plt.xlabel("Step"); plt.ylabel("Training Loss"); plt.title("Training Loss Curve")
            plt.grid(True, linestyle="--", alpha=0.4)
            plt.tight_layout()
            plt.savefig(png_path, dpi=150)
            plt.close()
            print(f"[OK] loss curve saved to: {png_path}")
        else:
            print("[WARN] Not enough points to plot loss curve; logs saved only.")


# -------------------------------
# Helpers
# -------------------------------

def read_jsonl(path: str) -> List[Dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            rows.append(json.loads(s))
    return rows


def with_prefix(q: str, p: str):
    """Apply E5-style prefixes."""
    return f"query: {q.strip()}", f"passage: {p.strip()}"


def build_pairs_examples(rows: List[Dict]) -> List[InputExample]:
    """(query, positive) pairs for MultipleNegativesRankingLoss."""
    out = []
    for r in rows:
        q = r.get("query", "").strip()
        pos = r.get("positive", "").strip()
        if not q or not pos:
            continue
        qf, pf = with_prefix(q, pos)
        out.append(InputExample(texts=[qf, pf]))
    return out


def build_triplet_examples(rows: List[Dict], seed: int = 42) -> List[InputExample]:
    """(query, positive, negative) for TripletLoss (sample one negative per record)."""
    rng = random.Random(seed)
    out = []
    for r in rows:
        q = r.get("query", "").strip()
        pos = r.get("positive", "").strip()
        negs = r.get("negatives") or []
        negs = [n.strip() for n in negs if isinstance(n, str) and n.strip()]
        if not q or not pos or not negs:
            continue
        neg = rng.choice(negs)
        qf, pf = with_prefix(q, pos)
        nf = f"passage: {neg}"
        out.append(InputExample(texts=[qf, pf, nf]))
    return out


def build_dev_evaluator(rows: List[Dict], sample_size: int = 100, seed: int = 13):
    """
    Build a tiny EmbeddingSimilarityEvaluator:
      - positive pairs: (query, positive) with score 1.0
      - negative pairs: (query, sampled_negative) with score 0.0
    Only for sanity checks; not a leaderboard metric.
    """
    rng = random.Random(seed)
    queries, passages, scores = [], [], []

    sampled = rows[: sample_size] if sample_size > 0 else rows
    for r in sampled:
        q = r.get("query", "").strip()
        pos = r.get("positive", "").strip()
        negs = r.get("negatives") or []

        if q and pos:
            qf, pf = with_prefix(q, pos)
            queries.append(qf); passages.append(pf); scores.append(1.0)

        # add one negative pair if available
        negs = [n.strip() for n in negs if isinstance(n, str) and n.strip()]
        if q and negs:
            qf = f"query: {q}"
            nf = f"passage: {rng.choice(negs)}"
            queries.append(qf); passages.append(nf); scores.append(0.0)

    if not queries:
        return None

    return EmbeddingSimilarityEvaluator(queries, passages, scores, name="dev-sim")


# -------------------------------
# Main
# -------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_jsonl", required=True, help="Path to retriever_train.jsonl")
    ap.add_argument("--model_name", default="intfloat/multilingual-e5-small")
    ap.add_argument("--output_dir", default="models/retriever")
    ap.add_argument("--loss", choices=["pairs", "triplet"], default="pairs",
                    help="pairs: MultipleNegativesRankingLoss; triplet: TripletLoss")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--max_seq_len", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dev_ratio", type=float, default=0.0, help="Fraction of train used for dev evaluator (e.g., 0.02)")
    ap.add_argument("--warmup_ratio", type=float, default=0.1)
    ap.add_argument("--num_workers", type=int, default=2)
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # 1) Load data
    rows = read_jsonl(args.train_jsonl)
    if not rows:
        raise SystemExit("[ERR] training file is empty")

    random.Random(args.seed).shuffle(rows)

    # Optional tiny dev split for a sanity-check evaluator
    dev_eval = None
    if 0.0 < args.dev_ratio < 0.5:
        cut = max(1, int(len(rows) * args.dev_ratio))
        dev_rows = rows[:cut]
        train_rows = rows[cut:]
        dev_eval = build_dev_evaluator(dev_rows, sample_size=min(200, len(dev_rows)))
    else:
        train_rows = rows

    # 2) Build training examples + dataloader
    if args.loss == "pairs":
        train_examples = build_pairs_examples(train_rows)
        if not train_examples:
            raise SystemExit("[ERR] no (query, positive) pairs built")
        train_dataloader = DataLoader(train_examples, shuffle=True,
                                      batch_size=args.batch_size, num_workers=args.num_workers)
    else:
        train_examples = build_triplet_examples(train_rows, seed=args.seed)
        if not train_examples:
            raise SystemExit("[ERR] no (query, positive, negative) triplets built")
        train_dataloader = DataLoader(train_examples, shuffle=True,
                                      batch_size=args.batch_size, num_workers=args.num_workers)

    # 3) Create model (SentenceTransformer) with truncation length
    model = SentenceTransformer(args.model_name)
    # find the first transformer module to set max sequence length
    for m in model.modules():
        if isinstance(m, models.Transformer):
            m.max_seq_length = args.max_seq_len
            break

    # 4) Define base loss
    if args.loss == "pairs":
        base_train_loss = losses.MultipleNegativesRankingLoss(model)
    else:
        base_train_loss = losses.TripletLoss(
            model=model,
            distance_metric=losses.TripletDistanceMetric.COSINE,
            triplet_margin=0.2
        )

    # 5) Warmup steps & total steps (for plotting)
    steps_per_epoch = math.ceil(len(train_dataloader))
    warmup_steps = int(steps_per_epoch * args.epochs * args.warmup_ratio)
    total_steps = steps_per_epoch * args.epochs

    # 5.1) Wrap loss with recorder
    train_loss = LossRecorder(base_train_loss, output_dir=args.output_dir, total_steps=total_steps)

    # 6) Fit
    fit_kwargs = dict(
        train_objectives=[(train_dataloader, train_loss)],
        epochs=args.epochs,
        warmup_steps=warmup_steps,
        optimizer_params={"lr": args.lr},
        output_path=args.output_dir,
        use_amp=True
    )
    # Only enable evaluation when we have a dev evaluator
    if dev_eval is not None:
        fit_kwargs.update(
            evaluator=dev_eval,
            evaluation_steps=steps_per_epoch  # eval once per epoch
        )

    model.fit(**fit_kwargs)

    # 6.1) Save loss plots/logs
    train_loss.save_plots()

    # 7) Save model
    model.save(args.output_dir)
    print(f"[OK] retriever saved to: {args.output_dir}")


if __name__ == "__main__":
    main()

#!/bin/bash

python build_datasets.py \
  --train_path ./data/train.txt \
  --output_path ./data/retriever_train.jsonl \
  --easy_negatives 7 \
  --seed 42


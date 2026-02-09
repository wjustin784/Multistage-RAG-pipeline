python train_retriever.py \
  --train_jsonl data/retriever_train.jsonl \
  --model_name intfloat/multilingual-e5-small \
  --output_dir models/retriever \
  --loss triplet \
  --epochs 3 \
  --batch_size 32 \
  --lr 2e-5 \
  --max_seq_len 384 \
  --warmup_ratio 0.1



#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse, json, random, sys
from typing import List, Dict, Iterable

def read_jsonl(path: str) -> Iterable[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                print(f"[WARN] Skip bad line {ln} in {path}: {e}", file=sys.stderr)

def write_jsonl(path: str, rows: Iterable[Dict]):
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    print(f"[Done] Wrote {n} pairs -> {path}")

def to_pairs(
    triples_path: str,
    max_negs_per_query: int = 0,
    dedup_within_query: bool = True,
    shuffle_negs: bool = False,
    seed: int = 1337,
) -> Iterable[Dict]:
    """
    將 retriever triples JSONL 轉為 reranker pair JSONL。
    輸入每行: {"query": str, "positive": str, "negatives": [str, ...]}
    產出多行: {"query": str, "passage": str, "label": 1/0}
    """
    if shuffle_negs:
        random.seed(seed)

    for ex in read_jsonl(triples_path):
        query = ex.get("query", "")
        pos = ex.get("positive", "")
        negs = ex.get("negatives", []) or []

        if not query or not isinstance(query, str):
            continue

        # positive
        if isinstance(pos, str) and pos.strip():
            yield {"query": query, "passage": pos, "label": 1}

        # negatives
        # 去重：避免與 positive 重複或 negatives 互相重複
        seen = set()
        if dedup_within_query:
            if isinstance(pos, str) and pos:
                seen.add(pos)

        clean_negs: List[str] = []
        for n in negs:
            if not isinstance(n, str):
                continue
            n = n.strip()
            if not n:
                continue
            if dedup_within_query:
                if n in seen:
                    continue
                seen.add(n)
            clean_negs.append(n)

        if shuffle_negs:
            random.shuffle(clean_negs)

        if max_negs_per_query > 0:
            clean_negs = clean_negs[:max_negs_per_query]

        for n in clean_negs:
            yield {"query": query, "passage": n, "label": 0}

def main():
    ap = argparse.ArgumentParser(
        description="Expand retriever triples JSONL into reranker pair JSONL."
    )
    ap.add_argument("--input_triples", type=str, default="data/train_triples.jsonl",
                    help="由 build_data 產生的 JSONL（每行含 query/positive/negatives）")
    ap.add_argument("--output_pairs", type=str, default="data/reranker_train.jsonl",
                    help="輸出的 reranker 訓練資料 JSONL")
    ap.add_argument("--max_negs_per_query", type=int, default=0,
                    help="每筆最多輸出多少個 negatives；0 表示不限制")
    ap.add_argument("--dedup_within_query", action="store_true",
                    help="開啟：同一 query 內對 positive/negatives 去重（預設關閉）")
    ap.add_argument("--shuffle_negs", action="store_true",
                    help="開啟：對 negatives 先打亂再截斷")
    ap.add_argument("--seed", type=int, default=1337, help="隨機種子（打亂時才有用）")
    args = ap.parse_args()

    rows = to_pairs(
        triples_path=args.input_triples,
        max_negs_per_query=args.max_negs_per_query,
        dedup_within_query=args.dedup_within_query,
        shuffle_negs=args.shuffle_negs,
        seed=args.seed,
    )
    write_jsonl(args.output_pairs, rows)

if __name__ == "__main__":
    main()

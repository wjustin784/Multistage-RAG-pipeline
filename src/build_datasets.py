#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse, json, random, sys
from typing import List, Dict

def load_train_jsonl(path: str) -> List[Dict]:
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                data.append(obj)
            except json.JSONDecodeError:
                # 跳過壞行，或你也可選擇 raise
                continue
    return data

def collect_easy_pool(examples: List[Dict]) -> List[str]:
    """
    彙整所有樣本中 label=1 的 evidences，作為 easy negative 候選池。
    """
    pool = []
    for ex in examples:
        evs = ex.get("evidences", []) or []
        labs = ex.get("retrieval_labels", []) or []
        n = min(len(evs), len(labs))
        for i in range(n):
            if int(labs[i]) == 1:
                pool.append(evs[i])
    return pool

def build_records(
    examples: List[Dict],
    easy_pool: List[str],
    easy_k: int,
    drop_if_no_positive: bool = True,
) -> List[Dict]:
    """
    將 train JSONL 轉換成目標格式的紀錄。
    """
    records = []
    for ex in examples:
        query = ex.get("rewrite") or ex.get("question") or ex.get("qid") or ""
        evs = ex.get("evidences", []) or []
        labs = ex.get("retrieval_labels", []) or []

        if not evs or not labs:
            # 缺欄位就跳過
            continue

        n = min(len(evs), len(labs))
        evs = evs[:n]
        labs = [int(x) for x in labs[:n]]

        pos_idxs = [i for i, lab in enumerate(labs) if lab == 1]
        if not pos_idxs:
            if drop_if_no_positive:
                # 沒有 positive 的樣本（在你給的 train_ex.txt 似乎都有），預設跳過
                continue
            else:
                # 若不丟棄，則無法建立正例，跳過
                continue

        # 取第一個正例作為 positive
        positive = evs[pos_idxs[0]]

        # hard negatives：同一樣本中 label=0 的 evidences
        hard_negs = [evs[i] for i, lab in enumerate(labs) if lab == 0]

        # easy negatives：從其他樣本的正例池中抽樣 easy_k 個，避免抽到本樣本內容
        exclude_set = set([positive] + hard_negs)
        candidates = [t for t in easy_pool if t not in exclude_set]
        # 可能候選比 easy_k 少，做安全處理
        k = min(easy_k, len(candidates))
        sampled_easy = random.sample(candidates, k) if k > 0 else []

        negatives = hard_negs + sampled_easy

        rec = {
            "query": query,
            "positive": positive,
            "negatives": negatives,
        }
        records.append(rec)

    return records

def main():
    parser = argparse.ArgumentParser(description="Build training triples from train.jsonl")
    parser.add_argument("--train_path", type=str, default="./data/train.txt",
                        help="輸入的訓練檔（JSONL），例如 /mnt/data/train_ex.txt")
    parser.add_argument("--output_path", type=str, default="./data/train_triples.jsonl",
                        help="輸出的 JSONL 路徑")
    parser.add_argument("--easy_negatives", type=int, default=5,
                        help="每筆樣本要加入幾個 easy negatives（從其他樣本的正例抽樣）")
    parser.add_argument("--seed", type=int, default=1337, help="亂數種子")
    parser.add_argument("--keep_no_positive", action="store_true",
                        help="若設定，遇到沒有 positive 的樣本也會保留（實務上仍無法產生正例，預設為丟棄）")
    args = parser.parse_args()

    random.seed(args.seed)

    examples = load_train_jsonl(args.train_path)
    if not examples:
        print(f"[Error] 無法讀取任何樣本：{args.train_path}", file=sys.stderr)
        sys.exit(1)

    easy_pool = collect_easy_pool(examples)

    records = build_records(
        examples,
        easy_pool,
        easy_k=args.easy_negatives,
        drop_if_no_positive=(not args.keep_no_positive),
    )

    if not records:
        print("[Warn] 沒有產生任何輸出紀錄。", file=sys.stderr)

    with open(args.output_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"[Done] 輸出 {len(records)} 筆到 {args.output_path}")

if __name__ == "__main__":
    main()

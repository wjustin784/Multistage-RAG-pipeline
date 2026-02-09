#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# Analysis and plotting utility for ADL HW3 inference outputs.
#
# Usage:
#   python analyze_results.py --input results.json
#   python analyze_results.py --input results_with_reranker.json --compare results_without_reranker.json
#   python analyze_results.py --input results.json --outdir analysis --k 10
#
# Outputs (default to ./analysis):
#   - report.md: key metrics and brief commentary
#   - plots/*.png:
#       * gold_rank_hist.png
#       * cos_sim_hist.png
#       * gold_found_vs_missing_f1_box.png
#       * gold_found_vs_missing_jaccard_box.png
#       * gold_found_ratio_bar.png
#       * metrics_bar_compare.png          (only when --compare is given)
#       * gold_rank_hist_compare.png       (only when --compare is given)
#
# Notes:
#   - The script expects a JSON dict with fields:
#       data_size, recall@10, mrr@10, Bi-Encoder_CosSim, records:[...]
#     Each record should contain: qid, query, retrieved:[{pid,text,score}?], generated, gold_answer,
#     faiss_distances (len K), faiss_rowids (len K), gold_pids (list).
#   - If your file name is different, pass it via --input.
#   - If you have two runs (e.g., with and without reranker), pass the second via --compare
#     to produce side-by-side comparisons.
#
import json, os, math, statistics
from typing import List, Dict, Any, Tuple
from collections import Counter, defaultdict

import matplotlib.pyplot as plt

try:
    import pandas as pd  # optional; not strictly required
except Exception:
    pd = None

def safe_load(path: str) -> Dict[str, Any]:
    with open(path, 'r', encoding='utf-8') as f:
        s = f.read().strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError as e:
        raise SystemExit(f'[ERROR] Cannot parse JSON at {path}: {e}')

def normalize_text(s: str) -> List[str]:
    # Lowercase, strip punctuation-ish, whitespace split. Light-weight to avoid external deps.
    if s is None:
        return []
    import re
    t = s.lower()
    t = re.sub(r"[^a-z0-9\u4e00-\u9fff\s]", ' ', t)  # keep CJK chars & alnum
    t = re.sub(r"\s+", ' ', t).strip()
    return t.split()

def lcs_length(a: List[str], b: List[str]) -> int:
    # Simple LCS for ROUGE-L-like insight (token-level). O(nm) but typical lengths are short.
    n, m = len(a), len(b)
    dp = [[0]*(m+1) for _ in range(n+1)]
    for i in range(1, n+1):
        ai = a[i-1]
        for j in range(1, m+1):
            if ai == b[j-1]:
                dp[i][j] = dp[i-1][j-1] + 1
            else:
                dp[i][j] = max(dp[i-1][j], dp[i][j-1])
    return dp[n][m]

def token_f1(pred: List[str], gold: List[str]) -> float:
    if not pred and not gold:
        return 1.0
    if not pred or not gold:
        return 0.0
    pc = Counter(pred)
    gc = Counter(gold)
    common = sum((pc & gc).values())
    if common == 0:
        return 0.0
    precision = common / max(1, len(pred))
    recall = common / max(1, len(gold))
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)

def jaccard(pred: List[str], gold: List[str]) -> float:
    if not pred and not gold:
        return 1.0
    ps, gs = set(pred), set(gold)
    if not ps or not gs:
        return 0.0
    inter = len(ps & gs)
    union = len(ps | gs)
    return inter / union if union else 0.0

def exact_match(pred: str, gold: str) -> bool:
    return (pred or '').strip().lower() == (gold or '').strip().lower()

def find_gold_rank_reranked(record: Dict[str, Any]) -> int:
    # Return 1-based rank of the first gold pid in the 'retrieved' list (assumed reranked order).
    # Return 0 if not found in top-K.
    gold_pids = set(record.get('gold_pids', []))
    retrieved = record.get('retrieved', [])
    for i, it in enumerate(retrieved, 1):
        if it.get('pid') in gold_pids:
            return i
    return 0

def compute_recall_mrr_at_k(gold_ranks: List[int], k: int) -> Tuple[float, float]:
    # gold_ranks are 1-based; 0 means not found in top-K list.
    hits = [1 if (r > 0 and r <= k) else 0 for r in gold_ranks]
    recall = sum(hits) / len(gold_ranks) if gold_ranks else 0.0
    mrr = sum((1.0 / r) if (r > 0 and r <= k) else 0.0 for r in gold_ranks)
    mrr = mrr / len(gold_ranks) if gold_ranks else 0.0
    return recall, mrr

def flatten_records(data: Dict[str, Any], k: int = 10) -> Dict[str, Any]:
    recs = data.get('records', [])
    rows = []
    gold_ranks = []
    for r in recs:
        gold_rank = find_gold_rank_reranked(r)  # 1..K or 0
        gold_ranks.append(gold_rank)

        pred = r.get('generated', '') or ''
        gold = r.get('gold_answer', '') or ''
        pred_t = normalize_text(pred)
        gold_t = normalize_text(gold)
        f1 = token_f1(pred_t, gold_t)
        jac = jaccard(pred_t, gold_t)
        lcs = lcs_length(pred_t, gold_t)
        em = exact_match(pred, gold)

        # dataset-level cosine might exist, but try per-record if available:
        rec_level_cos = r.get('cos_sim', r.get('bi_encoder_cos_sim', None))

        rows.append({
            'qid': r.get('qid'),
            'gold_rank': gold_rank,
            'gold_found': int(gold_rank > 0 and gold_rank <= k),
            'pred': pred,
            'gold': gold,
            'token_f1': f1,
            'jaccard': jac,
            'lcs_tokens': lcs,
            'exact_match': int(em),
            'cos_sim': rec_level_cos,
        })

    recall_k, mrr_k = compute_recall_mrr_at_k(gold_ranks, k)
    return {
        'rows': rows,
        'recall@k': recall_k,
        'mrr@k': mrr_k,
        'gold_ranks': gold_ranks,
        'n': len(recs),
    }

def plot_hist(data_list: List[int], title: str, xlabel: str, out_path: str, bins=None):
    if not data_list:
        return
    import numpy as np
    filtered = [d for d in data_list if d>0]
    if not filtered:
        return
    if bins is None:
        bins = np.arange(0.5, max(filtered)+1.5, 1.0)
    plt.figure(figsize=(6,4))
    plt.hist(filtered, bins=bins, edgecolor='black')
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel('Count')
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()

def plot_hist_float(values: List[float], title: str, xlabel: str, out_path: str, bins=30):
    if not values:
        return
    plt.figure(figsize=(6,4))
    plt.hist(values, bins=bins, edgecolor='black')
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel('Count')
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()

def plot_box_by_group(values_a: List[float], values_b: List[float], labels: Tuple[str,str], title: str, ylabel: str, out_path: str):
    plt.figure(figsize=(6,4))
    plt.boxplot([values_a, values_b], labels=list(labels), showfliers=False)
    plt.title(title)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()

def plot_bar_compare(names: List[str], v1: List[float], v2: List[float], legend: Tuple[str,str], title: str, out_path: str):
    import numpy as np
    x = np.arange(len(names))
    width = 0.35
    plt.figure(figsize=(7,4))
    plt.bar(x - width/2, v1, width, label=legend[0])
    plt.bar(x + width/2, v2, width, label=legend[1])
    plt.xticks(x, names, rotation=0)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()

def summarize_group(vals: List[float]) -> str:
    if not vals:
        return 'n=0'
    try:
        q = statistics.quantiles(vals, n=4)
        p25, p75 = q[0], q[2]
    except Exception:
        p25 = p75 = float('nan')
    return f'n={len(vals)}, mean={statistics.mean(vals):.3f}, median={statistics.median(vals):.3f}, p25={p25:.3f}, p75={p75:.3f}'

def write_report(path: str, content: str):
    with open(path, 'w', encoding='utf-8') as f:
        f.write(content)

def analyze_single(file_path: str, outdir: str, k: int = 10):
    os.makedirs(outdir, exist_ok=True)
    os.makedirs(os.path.join(outdir, 'plots'), exist_ok=True)

    data = safe_load(file_path)
    flat = flatten_records(data, k=k)

    # Gold rank hist
    plot_hist(flat['gold_ranks'], f'Gold Passage Rank (Top-{k})', 'Rank position (1=best)', os.path.join(outdir, 'plots', 'gold_rank_hist.png'))

    # CosSim: per-record if available
    cos_values = [row['cos_sim'] for row in flat['rows'] if row['cos_sim'] is not None]
    if cos_values:
        plot_hist_float(cos_values, 'Bi-Encoder Cosine Similarity (per record)', 'cosine', os.path.join(outdir, 'plots', 'cos_sim_hist.png'))

    # Group by gold_found and compare token F1, Jaccard
    found_f1  = [row['token_f1'] for row in flat['rows'] if row['gold_found'] == 1]
    miss_f1   = [row['token_f1'] for row in flat['rows'] if row['gold_found'] == 0]
    found_jac = [row['jaccard']  for row in flat['rows'] if row['gold_found'] == 1]
    miss_jac  = [row['jaccard']  for row in flat['rows'] if row['gold_found'] == 0]

    plot_box_by_group(found_f1, miss_f1, ('Gold in TopK', 'Gold missing'),
                      f'Answer Token-F1 vs. Retrieval Success (Top-{k})', 'Token-F1',
                      os.path.join(outdir, 'plots', 'gold_found_vs_missing_f1_box.png'))
    plot_box_by_group(found_jac, miss_jac, ('Gold in TopK', 'Gold missing'),
                      f'Answer Jaccard vs. Retrieval Success (Top-{k})', 'Jaccard',
                      os.path.join(outdir, 'plots', 'gold_found_vs_missing_jaccard_box.png'))

    # Bar for fraction found vs missing
    found_ratio = sum(1 for r in flat['rows'] if r['gold_found'] == 1) / max(1, flat['n'])
    plt.figure(figsize=(4,4))
    plt.bar(['Gold in TopK', 'Gold missing'], [found_ratio, 1 - found_ratio], edgecolor='black')
    plt.title(f'Gold Passage Presence (Top-{k})')
    plt.ylim(0,1)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, 'plots', 'gold_found_ratio_bar.png'), dpi=160)
    plt.close()

    # Prepare textual report
    reported_recall = data.get(f'recall@{k}', data.get('recall@10', None))
    reported_mrr    = data.get(f'mrr@{k}', data.get('mrr@10', None))
    header = f"# Analysis Report (single run)\n\n**Input:** `{os.path.basename(file_path)}`\n\n"
    metrics = [
        f"- Reported Recall@{k}: {reported_recall:.6f}" if isinstance(reported_recall, (int,float)) else f"- Reported Recall@{k}: (not provided)",
        f"- Reported MRR@{k}: {reported_mrr:.6f}"       if isinstance(reported_mrr, (int,float)) else f"- Reported MRR@{k}: (not provided)",
        f"- Recomputed Recall@{k}: {flat['recall@k']:.6f}",
        f"- Recomputed MRR@{k}: {flat['mrr@k']:.6f}",
        f"- Dataset size (records): {flat['n']}",
    ]

    def summarize(vals):
        return summarize_group(vals)

    f1_found_summary = summarize(found_f1)
    f1_miss_summary  = summarize(miss_f1)
    jac_found_summary = summarize(found_jac)
    jac_miss_summary  = summarize(miss_jac)

    body = f"""
## Key Metrics
{os.linesep.join(metrics)}

## Retrieval → Generation Coupling
- Token-F1 when gold is found: {f1_found_summary}
- Token-F1 when gold is missing: {f1_miss_summary}
- Jaccard when gold is found: {jac_found_summary}
- Jaccard when gold is missing: {jac_miss_summary}

### Plots (saved under `plots/`)
- `gold_rank_hist.png`: Rank distribution of the first gold passage in Top-{k}.
- `gold_found_vs_missing_f1_box.png`: Answer Token-F1 conditioned on whether gold passage is in Top-{k}.
- `gold_found_vs_missing_jaccard_box.png`: Answer Jaccard conditioned on whether gold passage is in Top-{k}.
- `gold_found_ratio_bar.png`: Overall proportion of samples with gold passage present in Top-{k}.
"""
    write_report(os.path.join(outdir, 'report.md'), header + body)
    return {'outdir': outdir, 'n': flat['n']}

def analyze_compare(file_a: str, file_b: str, outdir: str, k: int = 10):
    os.makedirs(outdir, exist_ok=True)
    os.makedirs(os.path.join(outdir, 'plots'), exist_ok=True)

    data_a = safe_load(file_a)
    data_b = safe_load(file_b)
    flat_a = flatten_records(data_a, k=k)
    flat_b = flatten_records(data_b, k=k)

    # Metrics bar compare
    names = [f'Recall@{k}', f'MRR@{k}']
    v1 = [flat_a['recall@k'], flat_a['mrr@k']]
    v2 = [flat_b['recall@k'], flat_b['mrr@k']]
    plot_bar_compare(names, v1, v2, (os.path.basename(file_a), os.path.basename(file_b)),
                     f'Top-{k} Metrics Comparison', os.path.join(outdir, 'plots', 'metrics_bar_compare.png'))

    # Gold rank hist compare
    import numpy as np
    plt.figure(figsize=(6,4))
    bins = np.arange(0.5, k+1.5, 1.0)
    plt.hist([[r for r in flat_a['gold_ranks'] if r>0], [r for r in flat_b['gold_ranks'] if r>0]],
             bins=bins, label=[os.path.basename(file_a), os.path.basename(file_b)], edgecolor='black')
    plt.title(f'Gold Rank Distribution (Top-{k})')
    plt.xlabel('Rank (1=best)')
    plt.ylabel('Count')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, 'plots', 'gold_rank_hist_compare.png'), dpi=160)
    plt.close()

    # Report
    header = f"# Analysis Report (comparison)\n\n**A:** `{os.path.basename(file_a)}` vs **B:** `{os.path.basename(file_b)}`\n\n"
    body = f"""
## Metrics
- A Recall@{k}: {flat_a['recall@k']:.6f} | B Recall@{k}: {flat_b['recall@k']:.6f}
- A MRR@{k}: {flat_a['mrr@k']:.6f} | B MRR@{k}: {flat_b['mrr@k']:.6f}

### Plots
- `metrics_bar_compare.png`: Side-by-side metrics.
- `gold_rank_hist_compare.png`: Gold rank distributions.
"""
    write_report(os.path.join(outdir, 'report.md'), header + body)

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True, help='Path to results.json for the main run')
    ap.add_argument('--compare', default=None, help='Optional: second results.json to compare against')
    ap.add_argument('--outdir', default='analysis', help='Output directory')
    ap.add_argument('--k', type=int, default=10, help='Top-K cutoff (default=10)')
    args = ap.parse_args()

    if args.compare:
        analyze_compare(args.input, args.compare, args.outdir, k=args.k)
    else:
        analyze_single(args.input, args.outdir, k=args.k)

if __name__ == '__main__':
    main()
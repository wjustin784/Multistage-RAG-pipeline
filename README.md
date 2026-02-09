# Full RAG Pipeline (Retriever → Reranker → Generator) 

This repository implements the full Retrieval-Augmented Generation (RAG) pipeline. 
It includes scripts to **build training data**, **train a bi-encoder retriever**, **build a FAISS index**, and **run inference** with retriever → reranker → generator.

---
## 1. Overview
The pipeline follows a standard multi-stage RAG architecture:
```
Query
↓
Bi-Encoder Retriever (E5)
↓ (Top-K passages)
Cross-Encoder Reranker (MiniLM)
↓ (Top-3 passages)
LLM Generator (Qwen3-1.7B)
↓
Final Answer
```
Key characteristics:

- Explicit retriever / reranker separation

- Triplet-loss–trained bi-encoder retriever

- FAISS GPU indexing for scalable retrieval

- Prompt-constrained generation to enforce faithfulness

- Detailed experimental analysis of retrieval–generation coupling

---

##  2. Environment Setup

**System & Hardware**

- **OS:** Ubuntu 24.04  
- **Python:** 3.12  
- **GPU:** NVIDIA RTX 5070 (12 GB)

**Dependencies**

`requirements.txt`:

```
transformers==4.56.1
torch==2.8.0 --index-url https://download.pytorch.org/whl/cu124
datasets==4.0.0
tqdm==4.67.1
faiss-gpu-cu12==1.12.0
sentence-transformers==5.1.0
python-dotenv==1.1.1
accelerate==1.10.1
gdown
```

**Installation**

```bash
python3 -m venv .venv_ADL
source .venv_ADL/bin/activate
pip install -r requirements.txt
```

**Hugging Face Token**

Create a `.env` file in the project root:

```bash
echo "hf_token=YOUR_HF_TOKEN" > .env
```

---

##  3. Project Structure

| File | Purpose |
|------|--------|
| `build_datasets.py` | Converts `data/train.txt` (JSONL) into retriever training JSONL with positives / hard / easy negatives. |
| `train_retriever.py` | Trains the **bi-encoder retriever** (`intfloat/multilingual-e5-small`). |
| `save_embeddings.py` | Encodes passages, builds FAISS index + optional SQLite passage store. |
| `inference_batch.py` | Runs full pipeline: retriever → reranker → generator (Qwen3-1.7B). |
| `utils.py` | System/user prompts and the answer parser for generation. |
| `*.sh` | Shell wrappers: `build_datasets.sh`, `train_retriever.sh`, `inference_batch.sh`. |

> Place data files in `./data/`: `train.txt`, `corpus.txt`, `qrels.txt`, `test_open.txt`.

---

## 4. Step-by-Step Usage
###  Step 1 — Build Training Data

```bash
bash build_datasets.sh
```

Equivalent command:

```bash
python build_datasets.py \
  --train_path ./data/train.txt \
  --output_path ./data/retriever_train.jsonl \
  --easy_negatives 7 \
  --seed 42

```

Each output line:

```json
{"query": "...", "positive": "...", "negatives": ["...", "...", ...]}
```

---

###  Step 2 — Train the Retriever

```bash
bash train_retriever.sh
```

Equivalent command:

```bash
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

```

- **Loss:** `triplet` (TripletLoss with cosine distance, margin=0.2 inside ST)  
- **Epochs:** 3  
- **Batch size:** 32  
- **Learning rate:** 2e-5  
- **Max seq len:** 384  
- **Warmup ratio:** 0.1  
- **Output:** `./models/retriever/`

---

### Step 3 — Train the Reranker
A cross-encoder reranker is trained on query–positive–negative triples derived from retriever outputs.
```bash
python train_reranker.py \
  --train_jsonl data/reranker_train_v3.jsonl \
  --output_dir models/reranker_v3 \
  --model_name cross-encoder/ms-marco-MiniLM-L-12-v2 \
  --epochs 3 \
  --batch_size 16 \
  --lr 1e-5 \
  --max_seq_len 384 \
  --warmup_ratio 0.1 \
  --dev_ratio 0.05
```
**Reranker setup:**

- Model: Cross-Encoder MiniLM-L-12-v2

- Loss: Binary cross-entropy

- Optimizer: AdamW

- Validation split: 5%

During inference, the reranker rescored the top-10 retrieved passages.

---

###  Step 4 — Build FAISS Index (+ SQLite)

```bash
python save_embeddings.py --retriever_model_path ./models/retriever --build_db
```

Creates:

```
vector_database/passage_index.faiss
vector_database/passage_store.db
```

---

###  Step 5 — Inference (Retrieve → Rerank → Generate)

```bash
bash inference_batch.sh
```

Equivalent command:

```bash
python inference_batch.py \
  --test_data_path ./data/test_open.txt \
  --retriever_model_path ./models/retriever \
  --reranker_model_path ./models/reranker \
  --result_file_name results.json
```

**Notes**

- **Reranker:** *not trained* — uses **`cross-encoder/ms-marco-MiniLM-L-12-v2`** (pretrained base).  
- **Generator:** **Qwen/Qwen3-1.7B**. Top-3 reranked passages are sent to the LLM with prompts from `utils.py`.  
- Outputs:
  - Console metrics (Recall@10, MRR@10, Bi-Encoder CosSim)
  - `results/result.json` (predictions + metadata)

---

## 6. Experimental Results
## Retriever & Reranker Tuning

### 1 Retriever Training

#### Training Data Construction

Training data is generated from `train.txt` using `build_datasets.py`.

Each record contains:

* **Query (anchor)**: original or rewritten question
* **Positive**: passage labeled `1` in `retrieval_labels`
* **Hard negatives**: passages labeled `0` within the same sample
* **Easy negatives**: positives sampled from other samples (7 per query)

This design mixes **in-context hard negatives** and **out-of-context easy negatives**, enabling stable triplet learning.

#### Training Setup

| Setting        | Value                              |
| -------------- | ---------------------------------- |
| Base model     | intfloat/multilingual-e5-small     |
| Loss           | TripletLoss (cosine, margin = 0.2) |
| Epochs         | 3                                  |
| Batch size     | 32                                 |
| Learning rate  | 2e-5                               |
| Max seq length | 384                                |
| Warmup ratio   | 0.1                                |

The training loss drops rapidly from ~0.16 to <0.01 and remains stable, indicating fast convergence.

<img src = "img/loss.jpg" width="400">

---

### 2 Reranker Training

A cross-encoder reranker is trained to rescore retrieved passages.

#### Training Setup

```bash
python train_reranker.py \
  --train_jsonl data/reranker_train_v3.jsonl \
  --output_dir models/reranker_v3 \
  --model_name cross-encoder/ms-marco-MiniLM-L-12-v2 \
  --epochs 3 \
  --batch_size 16 \
  --lr 1e-5 \
  --max_seq_len 384 \
  --warmup_ratio 0.1 \
  --dev_ratio 0.05
```

* Model: Cross-Encoder MiniLM-L-12-v2
* Loss: Binary cross-entropy
* Optimizer: AdamW
* Validation split: 5%

The reranker rescored the **top-10 retrieved passages** during inference.

#### Results and Decision

| Metric            | Retriever | + Reranker |
| ----------------- | --------: | ---------: |
| Recall@10         |    0.8163 |     0.8097 |
| MRR@10            |    0.7232 |     0.7197 |
| Bi-Encoder CosSim |    0.3810 |     0.3021 |

Despite reranking, performance did not surpass the base retriever.
Given the higher inference cost and limited gains, the **final submission uses the retriever-only setup**.

---

## Prompt Optimization

### Goal

Design prompts such that the generator:

* Answers **only using retrieved passages**
* Produces **short, extractive answers**
* Refuses when evidence is missing

### Shared Constraints

* Only provided passages are allowed
* Output format: single line `ANSWER: ...`
* Hard refusal token: `ANSWER: CANNOTANSWER`
* Parser-based post-processing to avoid verbosity

### Prompt Variants

| Prompt                | Description                               |
| --------------------- | ----------------------------------------- |
| v1 – Concise span     | ≤10 words, allows minimal paraphrase      |
| v2 – Ultra-extractive | Verbatim contiguous span only             |
| v3 – Yes/No mode      | Explicit Yes/No branch for binary queries |

### Prompt Comparison

| Prompt | Recall@10 |     MRR@10 |     CosSim |
| ------ | --------: | ---------: | ---------: |
| v1     |    0.8163 | **0.7232** | **0.3810** |
| v2     |    0.8166 |     0.7227 |     0.3798 |
| v3     |    0.8166 |     0.7227 |     0.3802 |

**Final choice:** v1, which best balances faithfulness and coverage.

---

## Additional Analysis

### Gold Passage Presence

* **81.6%** of queries retrieve the gold passage within top-10
* **18.4%** fail to retrieve the gold passage

<img src="img/gold_passage_presence.jpg" width="400">

### Effect on Answer Quality

When the gold passage is retrieved:

* Token-F1: **0.233** (vs 0.122 when missing)
* Jaccard: **0.165** (vs 0.084 when missing)

<img src="img/jaccard_retrieval.jpg" width="400"> <img src="img/tokenF1_retrieval.jpg" width="400"> 

### Rank Distribution

Most gold passages appear at **rank 1 or 2**, explaining the strong MRR@10 = 0.7232.

<img src="img/gold_possage_rank.jpg" width="400"> 

---

##  7. Reproduction Checklist

1. Create and activate venv; `pip install -r requirements.txt`  
2. Put all data files under `./data/`  
3. `bash build_datasets.sh`  
4. `bash train_retriever.sh`  
5. `python save_embeddings.py --retriever_model_path ./models/retriever --build_db`  
6. `bash inference_batch.sh`  
7. Check `results/result.json` and console metrics.

---

##  8. Acknowledgment

Thanks to open-source projects: **Sentence-Transformers**, **FAISS**, and **Qwen**.
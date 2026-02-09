# 產生 SQLite + FAISS（只需做一次；之後 retriever 更新就重跑）
python save_embeddings.py --retriever_model_path ./models/retriever --build_db

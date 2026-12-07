# Project Structure

```text
Vietnamese-Product-Text-Clustering/
├── README.md
├── PROJECT_STRUCTURE.md
├── requirements.txt
├── .gitignore
├── docs/
│   ├── DATA_DICTIONARY.md
│   ├── EXPERIMENT_PROTOCOL.md
│   └── INTERFACE_CONTRACT.md
├── data/
│   ├── raw/
│   ├── interim/
│   └── processed/
├── src/
│   ├── config.py
│   ├── utils/io.py
│   ├── data/{collect.py, validate.py, split.py}
│   ├── text/{cleaning.py, tokenization.py}
│   ├── analysis/eda.py
│   ├── vectorization/{tfidf.py, word2vec.py, phobert_encoder.py}
│   ├── clustering/{kmeans.py, agglomerative.py, kmedoids.py}
│   ├── retrieval/search.py
│   ├── topics/{keywords.py, caption.py, wordcloud.py, representatives.py}
│   └── evaluation/{clustering_metrics.py, experiment_comparison.py}
├── scripts/
│   ├── collect_data.py
│   ├── preprocess_data.py
│   ├── run_eda.py
│   ├── run_vectorization.py
│   ├── run_clustering.py
│   ├── evaluate.py
│   └── generate_topics.py
├── app/app.py
├── artifacts/{eda, vectorizers, models, vectors, cluster_labels, topics, evaluation, figures}/
└── tests/
```

## Ownership
- TV1 – Diệu Oanh: data, text, EDA, TF-IDF, shared config/I/O, data/EDA/vectorization scripts, Streamlit.
- TV2 – Xuân Huy: Word2Vec, K-Means, Retrieval.
- TV3 – Lê Nguyên: PhoBERT, Agglomerative, Clustering Evaluation, clustering/evaluation scripts.
- TV4 – Ngọc Minh: K-Medoids, Topic Modeling, topic script.

## Quy tắc
- `src/` chứa logic chính; `scripts/` chỉ điều phối bằng cách import từ `src/`.
- Vector và Cluster Labels phải đối chiếu được bằng `listing_id`.
- Không tạo `reference_labels.csv`, `label_comparison.py` hoặc module gán nhãn.
- Không tạo `retrieval_metrics.py`; Retrieval phụ trách tìm kiếm Top 5.

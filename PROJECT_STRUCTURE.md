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
│   ├── __init__.py
│   ├── config.py
│   ├── utils/
│   │   ├── __init__.py
│   │   └── io.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── collect.py
│   │   ├── validate.py
│   │   └── split.py
│   ├── text/
│   │   ├── __init__.py
│   │   ├── cleaning.py
│   │   └── tokenization.py
│   ├── vectorization/
│   │   ├── __init__.py
│   │   ├── tfidf.py
│   │   ├── word2vec.py
│   │   └── phobert_encoder.py
│   ├── clustering/
│   │   ├── __init__.py
│   │   ├── kmeans.py
│   │   ├── agglomerative.py
│   │   └── kmedoids.py
│   ├── retrieval/
│   │   ├── __init__.py
│   │   └── search.py
│   ├── topics/
│   │   ├── __init__.py
│   │   ├── keywords.py
│   │   ├── caption.py
│   │   ├── wordcloud.py
│   │   └── representatives.py
│   └── evaluation/
│       ├── __init__.py
│       ├── clustering_metrics.py
│       ├── experiment_comparison.py
│       └── retrieval_metrics.py
├── scripts/
│   ├── collect_data.py
│   ├── preprocess_data.py
│   ├── run_vectorization.py
│   ├── run_clustering.py
│   ├── evaluate.py
│   └── generate_topics.py
├── app/
│   ├── __init__.py
│   └── app.py
├── artifacts/
│   ├── vectorizers/
│   ├── models/
│   ├── vectors/
│   ├── cluster_labels/
│   ├── topics/
│   ├── evaluation/
│   └── figures/
└── tests/
    ├── test_data.py
    ├── test_text.py
    ├── test_vectorization.py
    ├── test_clustering.py
    ├── test_retrieval.py
    ├── test_topics.py
    └── test_evaluation.py
```

## Ownership

| Thành viên | File/module chính |
|---|---|
| TV1 – Diệu Oanh | `src/data/`, `src/text/`, `src/vectorization/tfidf.py`, `src/config.py`, `src/utils/io.py`, `app/` |
| TV2 – Xuân Huy | `src/vectorization/word2vec.py`, `src/clustering/kmeans.py`, `src/retrieval/`, `src/evaluation/retrieval_metrics.py` |
| TV3 – Lê Nguyên | `src/vectorization/phobert_encoder.py`, `src/clustering/agglomerative.py`, `src/evaluation/clustering_metrics.py`, `src/evaluation/experiment_comparison.py` |
| TV4 – Ngọc Minh | `src/clustering/kmedoids.py`, toàn bộ `src/topics/` |
| Cả nhóm | `scripts/`, `artifacts/`, `tests/` theo module được phụ trách; thống nhất thay đổi qua trao đổi trước khi sửa file dùng chung |

`label_comparison.py`, `annotate.py` và `reference_labels.csv` không nằm trong cấu trúc này vì phiên bản cấu trúc hiện tại không sử dụng nhãn tham chiếu.

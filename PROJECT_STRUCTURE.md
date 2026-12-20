# Project Structure

```text
Vietnamese-Product-Text-Clustering/
├── README.md
├── PROJECT_STRUCTURE.md
├── requirements.txt
├── requirements-app.txt
├── Chay_VietCluster.bat
├── .gitignore
├── docs/
│   ├── APP_GUIDE.md
│   ├── DATA_DICTIONARY.md
│   ├── EXPERIMENT_PROTOCOL.md
│   └── INTERFACE_CONTRACT.md
├── data/
│   ├── raw/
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
│   ├── topics/{keywords.py, caption.py, title_captions.py, wordcloud.py, representatives.py}
│   └── evaluation/{clustering_metrics.py, experiment_comparison.py, dev_details.py}
├── scripts/
│   ├── collect_data.py
│   ├── preprocess_data.py
│   ├── run_eda.py
│   ├── run_vectorization.py
│   ├── run_clustering.py
│   ├── evaluate.py
│   ├── generate_topics.py
│   ├── check_data_splits.py
│   ├── check_retrieval_dev.py
│   └── build_app_data.py         # dựng bảng giao diện từ kết quả đã xuất
├── app/
│   ├── app.py                    # HTTP server, routes
│   ├── frozen_index.py           # đọc Train đã lưu, dùng RetrievalIndex.search
│   ├── catalog_data.py           # lọc danh mục
│   ├── dashboard.py              # khám phá cụm và bài đại diện
│   ├── rankings.py               # ghép hai danh sách Top 5 theo listing_id
│   ├── dev_data.py               # kiểm tra đúng dữ liệu Dev, chọn và lọc bài
│   ├── negative_chart.py         # cột nhóm T1–T9 tại cùng K và seed
│   ├── boundaries.py             # đọc hai cụm của từng bài Dev
│   ├── topic_report.py           # tên gốc, gợi ý và minh chứng Train
│   ├── reports.py                # trang thực nghiệm, EDA và phương pháp
│   ├── search_views.py           # truy vấn tên, mô tả và kết quả Top 5
│   ├── views.py                  # trang ứng dụng
│   ├── presenters.py             # HTML helpers
│   ├── explore.py                # dữ liệu biểu đồ Dev
│   └── static/                   # CSS, JS, font, icons
├── artifacts/{eda, vectorizers, vectors, clustering_core_retest, topics_core_retest, evaluation_core_retest, app_dev}/
└── tests/
```

## Ownership
- TV1 – Diệu Oanh: data, text, EDA, TF-IDF, shared config/I/O, data/EDA/vectorization scripts, giao diện web.
- TV2 – Xuân Huy: Word2Vec, K-Means, Retrieval.
- TV3 – Lê Nguyên: PhoBERT, Agglomerative, Clustering Evaluation, clustering/evaluation scripts.
- TV4 – Ngọc Minh: K-Medoids, Topic Modeling, topic script.

## Quy tắc
- `src/` chứa logic chính; `scripts/` chỉ điều phối bằng cách import từ `src/`.
- Vector và Cluster Labels phải đối chiếu được bằng `listing_id`.
- Không tạo `reference_labels.csv`, `label_comparison.py` hoặc module gán nhãn.
- Không tạo `retrieval_metrics.py`; Retrieval phụ trách tìm kiếm Top 5.

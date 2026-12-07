# Interface Contract – Quy ước kết nối giữa các thành viên

## 1. Khóa dữ liệu chung
- Mỗi bài đăng có một `listing_id` duy nhất.
- Không tự ý đổi, xóa hoặc sắp xếp lại thứ tự dữ liệu sau khi đã tạo mapping chính thức.
- `artifacts/vectors/vector_index.csv` phải có tối thiểu: `row_index`, `listing_id`.
- Dòng thứ i trong mọi ma trận vector phải ứng với `listing_id` ở dòng thứ i trong mapping.

## 2. Đầu vào văn bản chung
Dataset sau tiền xử lý tối thiểu có:
- `listing_id`
- `text_raw`
- `text_clean`
- `tokens` (nếu lưu dưới dạng chuỗi đã tách từ)

Tên cột chính thức phải được thống nhất trước khi chạy thực nghiệm.

## 3. Quy ước vector
- TF-IDF: `artifacts/vectors/X_tfidf.npz`
- Word2Vec: `artifacts/vectors/X_word2vec.npy`
- PhoBERT: `artifacts/vectors/X_phobert.npy`
- Mapping chung: `artifacts/vectors/vector_index.csv`

Mỗi phương pháp phải dùng cùng tập `listing_id` và cùng thứ tự dòng. Nếu một văn bản không tạo được vector, phải có quy tắc xử lý thống nhất; không được âm thầm bỏ dòng làm lệch mapping.

## 4. Quy ước Cluster Labels
Mỗi file nhãn cụm phải có:
- `listing_id`
- `vectorization`
- `algorithm`
- `n_clusters`
- `random_state` (nếu thuật toán có dùng)
- `cluster_id`

Tên file gợi ý:
- `artifacts/cluster_labels/kmeans_labels.csv`
- `artifacts/cluster_labels/agglomerative_labels.csv`
- `artifacts/cluster_labels/kmedoids_labels.csv`

## 5. Quy ước hàm
Các hàm chính nên nhận dữ liệu qua tham số, không hard-code đường dẫn hoặc dữ liệu mẫu trong thân hàm.

Ví dụ quy ước:
- `fit_transform_tfidf(train_texts, texts_to_transform=None)`
- `train_word2vec(tokenized_train, vector_size, window, min_count, seed)`
- `encode_texts(texts, batch_size, device)`
- `run_kmeans(X, n_clusters, random_state)`
- `run_agglomerative(X, n_clusters, metric="cosine", linkage="average")`
- `run_kmedoids(X, n_clusters, metric="cosine", random_state)`
- `search_top5(query_vector, product_vectors, product_ids, ...)`
- `generate_topics(texts, cluster_labels, listing_ids, ...)`

Tên hàm có thể điều chỉnh khi triển khai, nhưng phải thông báo và cập nhật tài liệu trước khi thành viên khác Import.

## 6. Quy tắc Import
- Code thuật toán đặt trong `src/`.
- `scripts/` và `app/` chỉ gọi các hàm trong `src/`, không cài đặt lại thuật toán.
- Không tạo bản sao thuật toán ở nhiều file.

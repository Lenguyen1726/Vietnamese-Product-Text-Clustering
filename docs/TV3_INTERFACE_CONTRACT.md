# TV3 – Interface Contract (bắt buộc thống nhất trước khi tích hợp)

Tài liệu này là hợp đồng I/O giữa Nguyên (TV3) và TV2/TV4. Không thay đổi tên cột hoặc thứ tự ID tùy tiện.

## 1. Dataset và split

`splits.csv` phải có:

| Column | Required | Meaning |
|---|---:|---|
| `listing_id` | Yes | ID duy nhất của bài đăng |
| `split` | Yes | `train`, `dev` hoặc `test` |

`listing_id` phải được lưu dạng chuỗi để không mất số 0 ở đầu. Mỗi ID chỉ xuất hiện một lần. `splits.csv` của TV1 có thể có thêm `category_group`; TV3 chỉ sử dụng `listing_id` và `split`.

## 2. Vector matrix và mapping

Mỗi ma trận phải có mapping riêng:

| Vectorization | Matrix | Mapping |
|---|---|---|
| TF-IDF | `X_tfidf.npz` | `vector_index.csv` |
| Word2Vec | `X_word2vec.npy` | `word2vec_mapping.csv` |
| PhoBERT | `X_phobert.npy` | `phobert_mapping.csv` |

Mapping cần có `listing_id` và cột vị trí hàng (`row_index`; bộ đọc TV3 cũng chấp nhận tên `row` hiện đang được TV1 xuất trong `vector_index.csv`). `is_valid` được khuyến nghị; nếu không có, TV3 tự kiểm tra vector có hữu hạn và khác vector 0 hay không. `True` nghĩa là vector hợp lệ; `False` nghĩa là vector rỗng/không tạo được.

Các cột bổ sung như `split`, `category_group`, `product_group_id`, `invalid_reason` được phép. Số hàng ma trận phải bằng số dòng mapping. Không được tự sort ma trận mà không cập nhật mapping.

## 2.1. Quy ước văn bản cho PhoBERT

Trong Dataset hiện tại của TV1, dùng `clean_text` (tiêu đề + mô tả đã làm sạch) làm đầu vào PhoBERT. Encoder tự word-segment bằng PyVi trước khi gọi BKAI Vietnamese Bi-Encoder. Không dùng `tokens` của TV1 cho PhoBERT nếu cột này đã loại stopwords; `tokens` phù hợp hơn cho TF-IDF/Word2Vec theo pipeline hiện tại.

## 3. API của thuật toán Clustering

TV2 cần cung cấp trong `src/clustering/kmeans.py`:

```python
def fit_predict(X, n_clusters: int, random_state: int = 0):
    """Return one cluster label per row of X."""
```

TV4 cần cung cấp trong `src/clustering/kmedoids.py`:

```python
def fit_predict(X, n_clusters: int, random_state: int = 0, metric: str = "cosine"):
    """Return one cluster label per row of X."""
```

TV3 cung cấp trong `src/clustering/agglomerative.py`:

```python
def fit_predict(X, n_clusters: int, metric: str = "cosine", linkage: str = "average"):
    """Return one cluster label per row of X."""
```

Các hàm phải:
- Nhận ma trận `X` có shape `(n_samples, n_features)`.
- Trả về mảng labels 1 chiều, độ dài `n_samples`.
- Không trả `listing_id` thay cho labels; mapping được giữ riêng.
- Không tự chia lại train/dev/test.
- Không đọc/fit trên test.
- Không tự ý thay cosine bằng Euclidean đối với Agglomerative/K-Medoids.

`run_clustering.py` gọi module của TV2 và TV4, không viết lại thuật toán của hai bạn đó.

## 4. Quy tắc gán Dev/Test vào cụm train

Các thuật toán fit trên Train. Mẫu mới được gán theo đúng cách mô tả trong đề cương:

- K-Means: centroid train gần nhất theo Euclidean distance.
- Agglomerative: cụm có cosine distance trung bình đến các thành viên train nhỏ nhất.
- K-Medoids: medoid train gần nhất theo cosine distance.

## 5. Quy tắc so sánh công bằng

- Chỉ so sánh trên các `listing_id` có vector hợp lệ ở cả ba cách biểu diễn (common valid IDs).
- Dùng chung thứ tự ID và split.
- L2-normalize theo hàng cho cả ba ma trận trước khi clustering/evaluation.
- K khảo sát từ 2 đến 10, nếu số mẫu train cho phép.
- K-Means/K-Medoids dùng seeds 0, 1, 2.
- Agglomerative là xác định trên cùng đầu vào nên chạy một lần (seed 0 để thống nhất tên file).
- Evaluation chọn cấu hình trên Dev. Test chỉ được mở sau khi đã khóa lựa chọn.

## 6. Output chính

`run_clustering.py` tạo:
- `clustering_labels_all.csv`
- `kmeans_labels.csv`
- `agglomerative_labels.csv`
- `kmedoids_labels.csv`
- `clustering_run_log.csv`
- `vector_coverage.csv`
- `run_manifest.json`

Mỗi dòng labels có `listing_id`, `split`, `vectorization`, `algorithm`, `k`, `seed`, `cluster_id`.

`evaluate.py` tạo:
- `clustering_metrics.csv`
- `experiment_comparison.csv`
- `selected_configuration.json`
- `negative_silhouette_cases.csv`

Các bảng phải giữ lại số mẫu, số cụm, singleton, số bài có Silhouette âm và trạng thái lỗi/không tính được.

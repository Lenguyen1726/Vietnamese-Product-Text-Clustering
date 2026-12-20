# TV3 – Hướng dẫn chạy theo deadline 08–10/12

## 0. Cài môi trường

Tại thư mục gốc repo:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements-tv3.txt
```

Không ghi đè `requirements.txt` chung của nhóm; gửi các dependency trong `requirements-tv3.txt` cho TV1 để hợp nhất.

## 1. Ngày 08–10/12: kiểm thử code trước Dataset thật

```bash
python -m pytest tests/test_tv3_pipeline.py -q
```

Bộ test không tải model PhoBERT. Encoder được test bằng fake model 768 chiều để kiểm tra mapping, vector rỗng và chuẩn hóa. Đây là kiểm thử logic, không phải kết quả thực nghiệm của đồ án. `data/sample/listings_sample.csv` là dữ liệu minh họa tổng hợp để thử tải model/encode; tuyệt đối không dùng để báo cáo kết quả thực nghiệm.

Giai đoạn này chỉ cần chạy bộ test logic với Fake SentenceTransformer. Gói code bàn giao không kèm Dataset cũ hoặc dữ liệu mẫu; không cần tải model thật trước khi TV1 chốt Dataset. Việc encode bằng pretrained model sẽ thực hiện ở ngày 11–12/12 trên Dataset chính thức.

## 1.1. Khớp với Dataset của TV1

TV1 hiện tạo `listings_clean.csv` với các cột `listing_id`, `product_name`, `description`, `clean_text` và `tokens`; `splits.csv` có `listing_id` và `split` (có thể có thêm `category_group`). Với PhoBERT, dùng `clean_text` vì đây là văn bản đã làm sạch gồm tiêu đề + mô tả. Encoder sẽ gọi PyVi để word-segment trước khi encode. Không dùng `tokens` cho PhoBERT nếu cột này đã loại stopwords.

## 2. Ngày 11–12/12: chạy PhoBERT trên Dataset thật

Sau khi TV1 bàn giao `listings_clean.csv` và `splits.csv`:

```bash
python -m src.vectorization.phobert_encoder \
  --input-csv data/processed/listings_clean.csv \
  --splits-csv data/processed/splits.csv \
  --output-dir artifacts/vectors \
  --text-column clean_text \
  --batch-size 16
```

Nếu TV1 đã cung cấp văn bản tách từ, đổi `--text-column text_segmented --already-segmented`.

Output:
- `artifacts/vectors/X_phobert.npy`
- `artifacts/vectors/phobert_mapping.csv`
- `artifacts/vectors/phobert_encoder_config.json`

Kiểm tra `is_valid`, `invalid_reason`, shape `(N, 768)` và số dòng mapping.

## 3. Ngày 13–14/12: chạy 9 tổ hợp Clustering

Chỉ chạy khi đã có đủ ba ma trận, mapping và module K-Means/K-Medoids từ TV2/TV4:

```bash
python -m scripts.run_clustering \
  --tfidf-matrix artifacts/vectors/X_tfidf.npz \
  --tfidf-mapping artifacts/vectors/vector_index.csv \
  --word2vec-matrix artifacts/vectors/X_word2vec.npy \
  --word2vec-mapping artifacts/vectors/word2vec_mapping.csv \
  --phobert-matrix artifacts/vectors/X_phobert.npy \
  --phobert-mapping artifacts/vectors/phobert_mapping.csv \
  --splits data/processed/splits.csv \
  --output-dir artifacts/clustering \
  --k-min 2 --k-max 10 \
  --seeds 0,1,2
```

Smoke test riêng Agglomerative trên PhoBERT (không thay cho 9 tổ hợp):

```bash
python -m scripts.run_clustering \
  --vectorizations phobert \
  --algorithms agglomerative \
  --phobert-matrix artifacts/vectors/X_phobert.npy \
  --phobert-mapping artifacts/vectors/phobert_mapping.csv \
  --splits data/processed/splits.csv \
  --output-dir artifacts/clustering_smoke \
  --k-values 2,3
```

## 4. Ngày 15–16/12: Evaluation trên Dev

```bash
python -m scripts.evaluate \
  --labels-file artifacts/clustering/clustering_labels_all.csv \
  --splits data/processed/splits.csv \
  --output-dir artifacts/evaluation \
  --split dev
```

Kết quả:
- `clustering_metrics.csv`
- `experiment_comparison.csv`
- `selected_configuration.json`
- `negative_silhouette_cases.csv`

Ứng viên trong `selected_configuration.json` được xếp theo mean cosine Silhouette trên Dev, tie-break bằng K nhỏ hơn. Đây chưa phải quyết định cuối cùng cho đến khi nhóm kiểm tra thêm kích thước cụm, caption/keywords và Retrieval.

## 5. Khi đã khóa cấu hình: đánh giá Test (không dùng để chọn K)

Chỉ sau khi chốt cấu hình trên Dev, chạy lại clustering với `--include-test`, sau đó:

```bash
python -m scripts.evaluate \
  --labels-file artifacts/clustering/clustering_labels_all.csv \
  --splits data/processed/splits.csv \
  --output-dir artifacts/evaluation \
  --split test \
  --allow-test \
  --dev-comparison artifacts/evaluation/experiment_comparison.csv
```

Mã gốc của lệnh này dùng K tốt nhất riêng cho từng tổ hợp trên Dev. Mục 3.2.4 yêu cầu cùng K cho bảng so sánh, vì vậy không dùng đầu ra có nhiều K làm Bảng 3.4. Thống nhất quy trình trước khi mở Test. Không dùng kết quả Test để quay lại thay đổi K hoặc cấu hình đã khóa.

## 6. Lưu ý tài nguyên

Agglomerative average-linkage cosine cần ma trận khoảng cách N x N. Script ước lượng RAM trước khi tạo ma trận và dừng nếu vượt `--max-distance-matrix-gb`. Không tự ý giảm số mẫu riêng cho PhoBERT hoặc Agglomerative. Nếu cần sampling vì giới hạn máy, cả 9 tổ hợp phải dùng cùng danh sách `listing_id` và ghi rõ trong báo cáo.

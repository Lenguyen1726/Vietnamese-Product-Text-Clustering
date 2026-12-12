# TV3 – Hướng dẫn ghép code vào main

## 1. Mục đích

Gói này chỉ chứa các MODULE do TV3 (Lê Nguyên) phụ trách và tài liệu giao tiếp. Đây không phải bản sao toàn bộ Repository. Hãy giải nén vào thư mục gốc của Repository `Vietnamese-Product-Text-Clustering` để các file nằm đúng đường dẫn.

## 2. File cần thay thế trên main

Các file dưới đây hiện là file khung `TODO` trong bản main TV1 gửi:

- `src/vectorization/phobert_encoder.py`
- `src/clustering/agglomerative.py`
- `src/evaluation/clustering_metrics.py`
- `src/evaluation/experiment_comparison.py`
- `scripts/run_clustering.py`
- `scripts/evaluate.py`

Hãy thay nội dung file khung bằng file tương ứng trong gói TV3.

## 3. File mới cần thêm vào main

- `src/utils/experiment_io.py` – đọc và căn chỉnh ma trận vector theo `listing_id`.
- `tests/test_tv3_pipeline.py` – kiểm thử MODULE TV3 và giao tiếp với schema hiện tại của TV1.
- `docs/TV3_INTERFACE_CONTRACT.md` – hợp đồng Input/Output với TV2, TV4.
- `docs/TV3_RUN_GUIDE.md` – hướng dẫn chạy theo deadline.
- `docs/TEACHER_NOTES_TO_CONFIRM.md` – các điểm trong ghi chú đề cương cần hỏi giảng viên.
- `README_TV3.md` – mô tả MODULE TV3.
- `requirements-tv3.txt` – dependency bổ sung của TV3.

Không ghi đè `src/utils/io.py` của TV1; `experiment_io.py` là file mới, tồn tại song song.

## 4. Không đưa các file sau lên GitHub

Không sao chép hoặc commit các nội dung này từ thư mục máy cá nhân:

- `.venv/`, `venv/`
- `.pytest_cache/`
- `__pycache__/`, `*.pyc`
- Dataset cũ trong `data/`
- Vector/model/kết quả kiểm thử trong `artifacts/tv3_test/`
- Các file output thực nghiệm lớn; nhóm bàn giao qua Google Drive theo quy định.

## 5. Cài dependency

Tại thư mục gốc main:

```powershell
pip install -r requirements.txt -r requirements-tv3.txt
```

`requirements.txt` chung của nhóm hiện chưa có `sentence-transformers`, `transformers`, `torch`. TV1 cần hợp nhất các dependency này vào file chung trước khi các thành viên cài môi trường thống nhất. Không xóa các dependency hiện có của TV1.

## 6. Kiểm thử sau khi ghép

```powershell
python -m compileall -q src scripts tests
python -m pytest tests/test_tv3_pipeline.py -q
python -m src.vectorization.phobert_encoder --help
python -m scripts.run_clustering --help
python -m scripts.evaluate --help
```

Bộ test của TV3 không tải model thật; dùng fake encoder để kiểm tra logic, mapping, vector rỗng và quy tắc căn chỉnh ID. Vì vậy, test pass không thay thế cho lần encode Dataset thật.

## 7. Chạy PhoBERT trên Dataset thật của TV1

Code TV1 hiện tạo các cột `listing_id`, `product_name`, `description`, `clean_text`, `tokens` trong `listings_clean.csv`.

Dùng `clean_text` cho PhoBERT:

```powershell
python -m src.vectorization.phobert_encoder `
  --input-csv data/processed/listings_clean.csv `
  --splits-csv data/processed/splits.csv `
  --output-dir artifacts/vectors `
  --text-column clean_text `
  --batch-size 8 `
  --max-seq-length 256
```

- `clean_text` là tiêu đề + mô tả đã làm sạch; encoder tự word-segment bằng PyVi trước khi encode.
- Không dùng `tokens` cho PhoBERT nếu đó là cột token đã loại stopwords trong pipeline TV1.
- CPU: bắt đầu với `--batch-size 4` hoặc `8`. GPU đủ VRAM có thể thử `16`.
- Không dùng Dataset cũ trong ZIP làm kết quả thực nghiệm. Chỉ chạy sau khi TV1 xác nhận phiên bản Dataset chính thức.

### Output phải có

- `artifacts/vectors/X_phobert.npy`
- `artifacts/vectors/phobert_mapping.csv`
- `artifacts/vectors/phobert_encoder_config.json`

Kiểm tra:

- Shape của vector là `(N, 768)`.
- Số dòng mapping bằng N.
- `listing_id` không rỗng, không trùng và giữ được số 0 đầu mã.
- `row_index` chạy từ 0 đến N-1.
- `is_valid` và `invalid_reason` phản ánh đúng vector hợp lệ/không hợp lệ.
- Không có NaN/Inf; vector rỗng được đánh dấu invalid, không tự xóa dòng khỏi ma trận.
- Mapping phải được upload cùng ma trận lên Google Drive.

## 8. Chạy Clustering ngày 13–14/12

Chỉ chạy sau khi đã có đủ ba ma trận, ba mapping, `splits.csv`, và TV2/TV4 đã Push `kmeans.py`, `kmedoids.py` có hàm `fit_predict` theo hợp đồng.

```powershell
python -m scripts.run_clustering `
  --tfidf-matrix artifacts/vectors/X_tfidf.npz `
  --tfidf-mapping artifacts/vectors/vector_index.csv `
  --word2vec-matrix artifacts/vectors/X_word2vec.npy `
  --word2vec-mapping artifacts/vectors/word2vec_mapping.csv `
  --phobert-matrix artifacts/vectors/X_phobert.npy `
  --phobert-mapping artifacts/vectors/phobert_mapping.csv `
  --splits data/processed/splits.csv `
  --output-dir artifacts/clustering `
  --k-min 2 --k-max 10 `
  --seeds 0,1,2
```

Trước khi chạy:
1. `git pull origin main` để nhận MODULE K-Means và K-Medoids đã Push.
2. Tải ba ma trận vector và mapping từ Google Drive.
3. Kiểm tra số dòng, `listing_id`, mapping, split và vector hợp lệ.
4. Chạy đủ 9 tổ hợp; không dùng ma trận hoặc thứ tự ID khác nhau giữa các thuật toán.

Output chính:
- `clustering_labels_all.csv`
- `kmeans_labels.csv`
- `agglomerative_labels.csv`
- `kmedoids_labels.csv`
- `clustering_run_log.csv`
- `vector_coverage.csv`
- `run_manifest.json`

## 9. Evaluation ngày 15–16/12

Sau khi có `clustering_labels_all.csv`, chạy:

```powershell
python -m scripts.evaluate `
  --labels-file artifacts/clustering/clustering_labels_all.csv `
  --splits data/processed/splits.csv `
  --output-dir artifacts/evaluation `
  --split dev
```

Output:
- `clustering_metrics.csv`
- `experiment_comparison.csv`
- `selected_configuration.json`
- `negative_silhouette_cases.csv`

Chọn cấu hình trên Dev. Chỉ mở Test sau khi cấu hình đã được khóa; không dùng kết quả Test để quay lại điều chỉnh K.

## 10. Điểm cần phối hợp với TV1

1. `scripts/run_vectorization.py` hiện tại trên main chỉ gọi TF-IDF. Sau khi TV2 và TV3 Push code Vectorization, TV1 cần bổ sung bước gọi Word2Vec và PhoBERT, hoặc thống nhất chạy từng MODULE bằng Script riêng.
2. `requirements.txt` hiện tại chưa có `sentence-transformers`, `transformers`, `torch`. TV1 cần hợp nhất các dependency TV3 gửi.
3. Bản main TV1 gửi chưa có `.gitignore`. Cần thêm `.gitignore` ở thư mục gốc để tránh commit môi trường và dữ liệu.

Nội dung `.gitignore` khuyến nghị:

```gitignore
.venv/
venv/
__pycache__/
*.py[cod]
.pytest_cache/
.mypy_cache/
.ruff_cache/
.env
data/raw/*
data/processed/*
artifacts/*
reports/*
!data/raw/.gitkeep
!data/processed/.gitkeep
```

Nếu `.venv/` hoặc dữ liệu đã được Git track từ trước, thêm `.gitignore` không tự gỡ chúng khỏi Git; cần kiểm tra `git status` và chỉ untrack nếu nhóm đã thống nhất.

## 11. Quy tắc Git

Trước khi Push:

```powershell
git status
git pull origin main
```

Sau đó chỉ stage đúng các file TV3 phụ trách, ví dụ:

```powershell
git add src/vectorization/phobert_encoder.py
git commit -m "Add TV3 PhoBERT encoder"
git push origin main
```

Không dùng `git add .` khi thư mục còn `.venv`, cache hoặc Dataset cũ. Với các đợt Push sau, thay danh sách file trong `git add` theo đúng MODULE hoàn thành ở giai đoạn đó.

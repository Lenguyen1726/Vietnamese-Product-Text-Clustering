# TV3 – Lê Nguyên: PhoBERT + Agglomerative + Evaluation

Bộ code này triển khai phần việc của TV3 theo đề cương NLP phân cụm bài đăng sản phẩm tiếng Việt.

## Phạm vi

1. `src/vectorization/phobert_encoder.py`
   - BKAI Vietnamese Bi-Encoder: `bkai-foundation-models/vietnamese-bi-encoder`.
   - Backbone PhoBERT-base-v2, vector 768 chiều.
   - Word segmentation bằng PyVi trước khi encode.
   - Dùng pooling có sẵn của SentenceTransformer (masked mean pooling).
   - Giữ pretrained weights, không fine-tune.
   - Xuất `X_phobert.npy`, `phobert_mapping.csv`, `phobert_encoder_config.json`.

2. `src/clustering/agglomerative.py`
   - Average Linkage + Cosine Distance.
   - Fit trên train.
   - Gán mẫu mới vào cụm có average cosine distance nhỏ nhất đến thành viên train.

3. `scripts/run_clustering.py`
   - Điều phối K-Means (TV2), Agglomerative (TV3), K-Medoids (TV4).
   - Không viết lại K-Means/K-Medoids.
   - Khảo sát K=2..10.
   - K-Means/K-Medoids chạy seeds 0,1,2; Agglomerative chạy một lần.
   - Dùng common valid listing IDs, giữ mapping và L2-normalize cùng quy tắc.
   - Xuất labels train/dev và tùy chọn test sau khi khóa mô hình.

4. `src/evaluation/clustering_metrics.py`
   - Compactness cosine (singleton cluster loại khỏi trung bình a(i)).
   - Separation cosine.
   - Silhouette cosine (singleton sample có s(i)=0).
   - Số lượng/tỷ lệ Silhouette âm.

5. `src/evaluation/experiment_comparison.py` và `scripts/evaluate.py`
   - Tổng hợp các tổ hợp.
   - Chọn ứng viên theo mean Silhouette trên Dev; tie-break K nhỏ hơn.
   - Ghi rõ cần rà soát chất lượng caption và Retrieval trước khi khóa cấu hình cuối.

## Cấu trúc

```text
src/
├── utils/
│   └── experiment_io.py
├── vectorization/
│   └── phobert_encoder.py
├── clustering/
│   └── agglomerative.py
└── evaluation/
    ├── clustering_metrics.py
    └── experiment_comparison.py

scripts/
├── run_clustering.py
└── evaluate.py

tests/
└── test_tv3_pipeline.py

docs/
├── TV3_INTERFACE_CONTRACT.md
└── TV3_RUN_GUIDE.md
```

## Bắt đầu

```bash
pip install -r requirements-tv3.txt
python -m pytest tests/test_tv3_pipeline.py -q
```

Gói TV3 bàn giao không kèm Dataset cũ, dữ liệu mẫu, vector hay kết quả thực nghiệm. Bộ test sử dụng Fake SentenceTransformer để kiểm tra logic mà không cần tải pretrained model. Chỉ chạy encode thực tế sau khi TV1 bàn giao Dataset chính thức.

Đọc `TV3_MERGE_GUIDE.md` để ghép code vào main; đọc `docs/TV3_INTERFACE_CONTRACT.md` trước khi tích hợp với TV2 và TV4. Đọc `docs/TV3_RUN_GUIDE.md` để chạy theo deadline. Đọc `docs/TEACHER_NOTES_TO_CONFIRM.md` để không bỏ sót các ghi chú đầu đề cương cần hỏi lại giảng viên.

## Nguồn kỹ thuật

- BKAI Vietnamese Bi-Encoder model card: https://huggingface.co/bkai-foundation-models/vietnamese-bi-encoder
- Model card yêu cầu word-segmented input và mô tả vector 768 chiều với mean pooling.
- Đề cương nhóm: mục 2.1.1, 2.1.2, 2.1.3, 2.3.3, 2.3.4, 3.1.4, 3.2.1, 3.2.4 và 3.3.1.

## Lưu ý

Bộ code không chứa số liệu thực nghiệm giả. Các bảng CSV và cấu hình lựa chọn chính thức chỉ được tạo sau khi chạy trên Dataset thật của nhóm.

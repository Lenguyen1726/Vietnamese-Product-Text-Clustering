# Vietnamese Product Text Clustering

Đồ án phân cụm văn bản sản phẩm tiếng Việt.

## Phạm vi
- Thu thập và tiền xử lý văn bản sản phẩm tiếng Việt.
- Vectorization: TF-IDF, Word2Vec Skip-gram, PhoBERT-based Vietnamese Bi-Encoder.
- Clustering: K-Means, Agglomerative Clustering, K-Medoids.
- Evaluation: Compactness, Separation, Silhouette với cosine distance.
- Topic Modeling: c-TF-IDF, Keywords, Caption, WordCloud, sản phẩm đại diện.
- Retrieval: tìm kiếm sản phẩm tương đồng Top 5.
- Ứng dụng: Streamlit.

## Thành viên phụ trách
- TV1 – Diệu Oanh: Data, Text Preprocessing, TF-IDF, Streamlit Integration.
- TV2 – Xuân Huy: Word2Vec, K-Means, Retrieval.
- TV3 – Lê Nguyên: PhoBERT Encoder, Agglomerative, Clustering Evaluation.
- TV4 – Ngọc Minh: K-Medoids, Topic Modeling.

## Cài đặt
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

## Chạy ứng dụng
```bash
streamlit run app/app.py
```

## Quy tắc dữ liệu và tích hợp
- `listing_id` là khóa định danh duy nhất cho mỗi bài đăng.
- Tất cả ma trận vector phải giữ cùng thứ tự `listing_id`.
- Lưu mapping tại `artifacts/vectors/vector_index.csv`.
- Không đưa `cluster_id` hoặc kết quả clustering vào bước Vectorization.
- Các file trong `src/` chứa logic chính; `scripts/` chỉ gọi các hàm trong `src/`.
- Không commit dữ liệu cá nhân, dữ liệu lớn, model weights hoặc artifacts lớn nếu chưa thống nhất với nhóm. Có thể bàn giao qua Google Drive và ghi rõ phiên bản trong báo cáo.

## Lưu ý về đánh giá
Đây là bài toán không giám sát. Các chỉ số nội tại như Compactness, Separation và Silhouette được tính dựa trên cosine distance. Precision@5 chỉ có ý nghĩa khi có định nghĩa relevance/ground truth độc lập; nếu không có, cần báo cáo rõ chỉ số thay thế như Coverage@5 hoặc Cluster-consistency@5, không gọi đó là Precision@5 chuẩn.

# Vietnamese Product Text Clustering

Đồ án phân cụm văn bản bài đăng sản phẩm tiếng Việt.

## Phạm vi
- Data Collection, Validation, Text Preprocessing và EDA
- Vectorization: TF-IDF, Word2Vec Skip-gram, PhoBERT-based Vietnamese Bi-Encoder
- Clustering: K-Means, Agglomerative Clustering, K-Medoids
- Evaluation: Compactness, Separation, Silhouette với Cosine Distance
- Topic Modeling: c-TF-IDF, Keywords, Caption, WordCloud, sản phẩm đại diện
- Retrieval: tìm kiếm sản phẩm tương đồng Top 5
- Ứng dụng Streamlit

## Thành viên
- TV1 – Diệu Oanh: Data, Text Preprocessing, EDA, TF-IDF, Streamlit
- TV2 – Xuân Huy: Word2Vec, K-Means, Retrieval
- TV3 – Lê Nguyên: PhoBERT, Agglomerative, Clustering Evaluation
- TV4 – Ngọc Minh: K-Medoids, Topic Modeling

## Cài đặt
```bash
pip install -r requirements.txt
```

## Chạy ứng dụng
```bash
streamlit run app/app.py
```

## Quy ước
- `listing_id` là khóa định danh để đối chiếu dữ liệu, vectors và cluster labels.
- `src/` chứa code xử lý và thuật toán chính.
- `scripts/` chỉ import và gọi hàm từ `src/`, không viết lại thuật toán.
- `app/` chứa giao diện Streamlit.
- Đây là bài toán clustering không giám sát; không có `reference_labels.csv` hay module gán nhãn.
- File dữ liệu lớn, pretrained weights và artifacts lớn được bàn giao qua Google Drive theo thống nhất của nhóm.

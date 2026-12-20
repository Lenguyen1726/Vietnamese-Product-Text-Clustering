# Vietnamese Product Text Clustering

Đồ án phân cụm văn bản bài đăng sản phẩm tiếng Việt. Ứng dụng hỗ trợ duyệt danh mục, đọc bằng chứng tạo chủ đề và tìm sản phẩm tương đồng.

## So sánh 9 tổ hợp trên Dev

| Biểu diễn | K-Means | Agglomerative | K-Medoids |
|---|---|---|---|
| TF-IDF | T1 | T2 | T7 |
| Word2Vec | T3 | T4 | T8 |
| PhoBERT | T5 | T6 | T9 |

T1–T9 có vai trò ngang nhau. K từ 2 đến 10 tạo thành 81 cấu hình. K-Means và K-Medoids có ba seed, Agglomerative có một lần chạy cho mỗi K. Tổng cộng 189 lượt đã lưu. Cấu hình ứng dụng là T3, K = 6, seed 0. Không dùng kết quả Test để xếp hạng.

## Phạm vi
- Data Collection, Validation, Text Preprocessing và EDA
- Vectorization: TF-IDF, Word2Vec Skip-gram, PhoBERT-based Vietnamese Bi-Encoder
- Clustering: K-Means, Agglomerative Clustering, K-Medoids
- Evaluation: Compactness, Separation, Silhouette với Cosine Distance
- Topic Modeling: c-TF-IDF, Keywords, Caption, WordCloud, sản phẩm đại diện
- Retrieval: tìm kiếm sản phẩm tương đồng Top 5
- Ứng dụng web cục bộ Python + HTML/CSS/JavaScript (VietCluster 2.2)

## Thành viên
- TV1 – Diệu Oanh: Data, Text Preprocessing, EDA, TF-IDF, giao diện ứng dụng
- TV2 – Xuân Huy: Word2Vec, K-Means, Retrieval
- TV3 – Lê Nguyên: PhoBERT, Agglomerative, Clustering Evaluation
- TV4 – Ngọc Minh: K-Medoids, Topic Modeling

## Chạy VietCluster 2.2

Giải nén bản đầy đủ rồi mở PowerShell tại thư mục có `requirements-app.txt`. Dùng Python 3.10 hoặc 3.12 đã kiểm thử.

```powershell
python -m pip install -r requirements-app.txt
python app/app.py --port 8501 --open
```

Ứng dụng mở tại http://127.0.0.1:8501. Trên Windows, sau khi cài thư viện có thể nhấp đúp `Chay_VietCluster.bat`. Dừng bằng Ctrl+C. Nếu cổng bận, chạy lệnh trên với `--port 8502`.

Trong **Tìm tương đồng**, chọn **iPhone 15 Pro Max** để so sánh hai danh sách Top 5. Vào **Thực nghiệm** để đọc biểu đồ theo K. Xem [hướng dẫn chạy và ghép app](docs/APP_GUIDE.md).

## Môi trường huấn luyện

Để tạo lại ba bảng app từ các vector và nhãn đã lưu, chạy `python scripts/build_app_data.py` sau khi giải nén gói Full. Có thể thử riêng trong thư mục khác với `--output-dir reports/verify`. Không cần tạo lại khi chỉ mở giao diện.

Chạy bộ kiểm thử bằng `python -m pip install -r requirements.txt` rồi `python -m pytest -q`. Cài theo `requirements.txt` và hướng dẫn tương ứng của từng thành viên khi cần chạy lại các bước tạo mô hình. App dùng kết quả CORE-VERIFIED đã xuất. Nếu clone GitHub thiếu dữ liệu hoặc tệp mô hình, xem danh sách trong hướng dẫn ở trên.

## Quy ước
- `listing_id` là khóa định danh để đối chiếu dữ liệu, vectors và cluster labels.
- `src/` chứa code xử lý và thuật toán chính.
- `scripts/` chỉ import và gọi hàm từ `src/`, không viết lại thuật toán.
- `app/` chứa giao diện web, chỉ đọc kết quả CORE-VERIFIED và các bảng bổ sung trong `artifacts/app_dev/`. Truy hồi dùng module gốc.
- Đây là bài toán clustering không giám sát; không có `reference_labels.csv` hay module gán nhãn.
- File dữ liệu lớn, pretrained weights và artifacts lớn được bàn giao qua Google Drive theo thống nhất của nhóm.

## Bàn giao GitHub

Gói này giữ đầy đủ CSV, vector, mô hình và kết quả cần chạy app. `.gitignore` loại artifacts sinh ra, checkpoint và Excel xuất lại; lưu các artifacts đúng phiên bản trên Drive. Không dùng `git add -f` hàng loạt. Các báo cáo đối chiếu cũ và checkpoint/Excel được lưu riêng trong ZIP gốc 2.2. Retrieval đánh giá Dev/Test chỉ lấy ứng viên Train. Test chưa mở.

# Experiment Protocol

## 1. So sánh công bằng
Chạy đủ 9 tổ hợp:
- Vectorization: TF-IDF, Word2Vec, PhoBERT.
- Clustering: K-Means, Agglomerative, K-Medoids.

Mọi tổ hợp phải sử dụng cùng tập bài đăng và cùng thứ tự `listing_id`.

## 2. Vectorization
- TF-IDF: học vocabulary và IDF trên train; dùng transform cho các văn bản cần vector hóa.
- Word2Vec: huấn luyện Skip-gram trên token của train; dùng vocabulary đã học để tạo vector cho các bài đăng.
- PhoBERT-based encoder: dùng cùng một checkpoint/pretrained weights và cùng quy trình word segmentation cho toàn bộ dữ liệu.
- Ghi lại tham số, seed, phiên bản thư viện và checkpoint sử dụng.

## 3. Clustering
- Khảo sát cùng danh sách giá trị K cho cả ba thuật toán.
- Lưu Cluster Labels kèm `listing_id`, phương pháp Vectorization, thuật toán, K và seed.
- K-Means có thể tối ưu theo Euclidean objective; tuy nhiên khi so sánh chất lượng cụm, báo cáo các chỉ số cosine theo yêu cầu của đề.
- Agglomerative dùng average linkage và cosine distance.
- K-Medoids dùng cosine distance.

## 4. Evaluation không giám sát
- Tính Compactness, Separation và Silhouette với cosine distance.
- Có thể bổ sung minimum edit distance (Levenshtein) nếu phù hợp và có giải thích.
- Không sử dụng `reference_label` hoặc nhãn tự tạo làm đầu vào của thuật toán clustering.
- `experiment_comparison.py` tổng hợp và so sánh kết quả của đủ 9 tổ hợp.

## 5. Retrieval
Precision@5 chuẩn cần có tập sản phẩm liên quan (relevance ground truth) độc lập. Nếu nhóm không tạo hoặc không có relevance labels, không được diễn giải Cluster-consistency@5 như Precision@5 chuẩn. Khi đó báo cáo rõ chỉ số thay thế, ví dụ Coverage@5 hoặc Cluster-consistency@5.

## 6. Train/dev/test trong bài toán clustering
Việc chia 70/15/15 không tự tạo ra ground truth cho clustering. Nhóm cần mô tả rõ mục đích của split. Nếu dùng train để fit TF-IDF/Word2Vec thì phải ghi rõ; các ma trận dùng để so sánh clustering phải có cùng danh sách và thứ tự `listing_id`.
